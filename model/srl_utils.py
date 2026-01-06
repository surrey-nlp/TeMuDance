# srl_utils.py
# -*- coding: utf-8 -*-
from typing import Dict, List, Tuple, Optional, Any

# 统一后的目标格式（供参考）：
# {
#   "V": [ {"words": ["walked"]}, {"words": ["raise"]}, ... ],
#   "entities": [ {"role":"ARG0","words":["a","person"]}, {"role":"ARGM-MNR","words":["slowly"]}, ... ],
#   "links": [ {"verb_id":0,"ent_id":0}, {"verb_id":0,"ent_id":1}, {"verb_id":1,"ent_id":2}, ... ]
# }

def normalize_srl_any(srl_raw: Dict, flavor: Optional[str] = None) -> Dict:
    """把任意来源的 SRL 结果规约成 {V, entities, links} 三元组."""
    if flavor is None or flavor == "auto":
        flavor = _detect_flavor(srl_raw)

    if flavor == "graphmotion":
        return _normalize_graphmotion(srl_raw)
    if flavor in ("allennlp", "allen"):
        return _normalize_allennlp(srl_raw)
    # 兜底：返回空图（只给 motion，后续会走规则构图）
    return {"V": [], "entities": [], "links": []}

# -------------------------
# 1) flavor 识别
# -------------------------
def _detect_flavor(s: Dict) -> str:
    # GraphMotion 常见：键里直接有 "V","entities"（列表或id->obj dict），或 "_flavor":"graphmotion"
    if s.get("_flavor") == "graphmotion":
        return "graphmotion"
    if ("V" in s and "entities" in s) or ("verbs" not in s and "words" not in s and "V" in s):
        return "graphmotion"
    # AllenNLP: {"words":[...], "verbs":[{"verb": "...", "tags":[BIO...]} , ...]}
    if "verbs" in s and "words" in s:
        return "allennlp"
    return "graphmotion"

# -------------------------
# 2) GraphMotion 风格规约
# -------------------------
def _normalize_graphmotion(s: Dict) -> Dict:
    # 兼容两种写法：list 或 {id: obj}
    V_raw = s.get("V", {})
    E_raw = s.get("entities", {})
    L_raw = s.get("links", [])
    V_list = _values_as_list(V_raw)
    E_list = _values_as_list(E_raw)

    out_V = []
    for v in V_list:
        words = v.get("words") or _maybe_from_span(v)
        out_V.append({"words": _ensure_tokens(words)})

    out_E = []
    for e in E_list:
        role = e.get("role", "ARG")
        words = e.get("words") or _maybe_from_span(e)
        out_E.append({"role": role, "words": _ensure_tokens(words)})

    out_L = []
    for l in L_raw:
        try:
            out_L.append({"verb_id": int(l["verb_id"]), "ent_id": int(l["ent_id"])})
        except Exception:
            # 有些版本写成 {"v":id,"e":id}
            if "v" in l and "e" in l:
                out_L.append({"verb_id": int(l["v"]), "ent_id": int(l["e"])})
    return {"V": out_V, "entities": out_E, "links": out_L}

def _values_as_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        # 假设是 id->obj
        # 注意：保持 key 的自然序（id 升序）
        return [x[k] for k in sorted(x.keys(), key=lambda z: int(z) if str(z).isdigit() else z)]
    return []

def _maybe_from_span(obj):
    # 有些结构只给了 "span":{"start":i,"end":j} 和全句 token "words"
    span = obj.get("span")
    sent_words = obj.get("sentence_words") or obj.get("words_full")
    if span and sent_words:
        i, j = int(span["start"]), int(span["end"])  # [i, j) 半开区间
        return sent_words[i:j]
    return None

def _ensure_tokens(words):
    if words is None:
        return []
    if isinstance(words, str):
        return words.split()
    return list(words)

# -------------------------
# 3) AllenNLP 规约
# -------------------------
def _normalize_allennlp(s: Dict) -> Dict:
    """
    AllenNLP 输入示例：
    {
      "words": ["A","person","slowly","walked","forward","."],
      "verbs": [
         {"verb":"walk","tags":["O","O","B-ARGM-MNR","B-V","B-ARGM-DIR","O"]},
         {"verb":"person","tags":["B-ARG0","I-ARG0","O","O","O","O"]}
      ]
    }
    """
    words: List[str] = s.get("words", [])
    verbs: List[Dict] = s.get("verbs", [])

    # 1) 抽取每个 frame 的 V 与 role spans
    frames = []
    for f in verbs:
        tags = f.get("tags", [])
        spans = _bio_spans(tags)  # -> List[(role, start, end)]    end 为开区间
        # verb 可能标为 V 或者没有 BIO（AllenNLP 标的是 B-V / I-V）
        v_spans = [(r, i, j) for (r, i, j) in spans if r == "V"]
        if not v_spans:
            # 如果没标 V，就用 f["verb"] 在 words 中的首次出现作为 V（保底）
            v_text = f.get("verb", "")
            try:
                vidx = words.index(v_text)
                v_spans = [("V", vidx, vidx + 1)]
            except ValueError:
                pass
        arg_spans = [(r, i, j) for (r, i, j) in spans if r != "V"]
        frames.append({"v_spans": v_spans, "arg_spans": arg_spans})

    # 2) 构造 V 列表（允许一个 frame 多个 V-span，通常 1 个）
    out_V = []
    for fr in frames:
        if fr["v_spans"]:
            i, j = fr["v_spans"][0][1], fr["v_spans"][0][2]
            out_V.append({"words": words[i:j]})
        else:
            out_V.append({"words": []})  # 保底

    # 3) 聚合 entities（跨 frame 去重：同 role & 同 span 认为同一 entity）
    ent_index: Dict[Tuple[str, int, int], int] = {}
    out_E: List[Dict] = []
    out_L: List[Dict] = []

    for v_id, fr in enumerate(frames):
        for (role, i, j) in fr["arg_spans"]:
            key = (role, i, j)
            if key not in ent_index:
                ent_index[key] = len(out_E)
                out_E.append({"role": role, "words": words[i:j]})
            e_id = ent_index[key]
            out_L.append({"verb_id": v_id, "ent_id": e_id})

    return {"V": out_V, "entities": out_E, "links": out_L}

def _bio_spans(tags: List[str]) -> List[Tuple[str, int, int]]:
    """
    把 BIO 序列（如 B-ARG0/I-ARG0/O/B-V）解析成 (role, start, end) 的半开区间。
    """
    spans = []
    cur_role, start = None, None
    for idx, tag in enumerate(tags + ["O"]):  # 末尾补 O 触发收尾
        if tag == "O" or tag is None:
            if cur_role is not None:
                spans.append((cur_role, start, idx))
                cur_role, start = None, None
            continue
        # 规范化：可能是 "B-ARG0" / "I-ARG0" / "B-V"
        if "-" in tag:
            bio, role = tag.split("-", 1)
        else:
            # 非法值直接跳过
            continue
        if bio == "B":
            if cur_role is not None:
                spans.append((cur_role, start, idx))
            cur_role, start = role, idx
        elif bio == "I":
            # 继续当前 span；如果 I* 但没有开始，补个开始
            if cur_role is None:
                cur_role, start = role, idx
            # 若 role 切换，先收旧再开新
            elif role != cur_role:
                spans.append((cur_role, start, idx))
                cur_role, start = role, idx
        else:
            # 其他前缀（例如 S/E）很少见，当作 B 处理
            if cur_role is not None:
                spans.append((cur_role, start, idx))
            cur_role, start = role, idx
    return spans
