# -*- coding: utf-8 -*-
"""
graph_cache.py
- 批处理 HumanML3D 文本，生成分层语义图（HSG）
- POS 驱动解析（无 AllenNLP 依赖）
- Specific 节点输出 joint_group 名称（不输出 mask）
- 硬编码路径，无命令行参数
"""
import os, re, json, string, sys, traceback
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Any
from multiprocessing import Pool
from functools import partial

# ============ 硬编码路径 ============
INPUT_DIR  = "/mnt/fast/nobackup/scratch4weeks/xl01315/dataset/HumanML3D/texts"
OUTPUT_DIR = "/mnt/fast/nobackup/scratch4weeks/xd00101/xl01/Version_II/cache_dir"
NUM_WORKERS = 0
MAX_FILES   = None   # 调试时可设小数字；正式请设为 None

# ============ 映射表 ============
NODE2ID = {"Motion": 0, "Action": 1, "Specific": 2}
EDGE2ID = {
    "ARG0": 0, "ARG1": 1, "ARG2": 2, "ARG3": 3, "ARG4": 4,
    "ARGM-LOC": 5, "ARGM-MNR": 6, "ARGM-TMP": 7, "ARGM-DIR": 8,
    "ARGM-ADV": 9, "ARGM-MA": 10, "OTHERS": 11, "TEMP-NEXT": 12
}
DIRECTION2ID = {"LEFT": 0, "RIGHT": 1, "FORWARD": 2, "BACK": 3, "UP": 4, "DOWN": 5, "NONE": 6}

# ============ 数据结构 ============
@dataclass
class HSGNode:
    id: int
    ntype: int
    text: str
    lemma: Optional[str] = None
    role: Optional[str] = None
    direction_id: int = DIRECTION2ID["NONE"]
    joint_group: Optional[str] = None

@dataclass
class HSGEdge:
    src: int
    dst: int
    etype: int

@dataclass
class HSGGraph:
    nodes: List[HSGNode]
    edges: List[HSGEdge]
    meta: Dict[str, Any]

# ============ 工具 ============
def _simple_lemmatize(w: str) -> str:
    w = w.lower()
    for suf in ("ing","ed","es","s"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[:-len(suf)]
    return w

def clean_span_txt(txt: str) -> str:
    txt = txt.strip()
    while len(txt) > 0 and txt[-1] in string.punctuation:
        txt = txt[:-1].strip()
    while len(txt) > 0 and txt[0] in string.punctuation:
        txt = txt[1:].strip()
    return re.sub(r"\s+", " ", txt)

def parse_pos_seq(pos_seq: str):
    toks = []
    for seg in pos_seq.split():
        if "/" not in seg: continue
        w, p = seg.rsplit("/", 1)
        toks.append((w, p))
    return toks

def _join_tokens(tokens, i, j):
    return " ".join(t for t, _ in tokens[i:j])

def detect_direction(phrase: str) -> str:
    t = phrase.lower().strip()
    # 身体部位短语不当作方向
    if re.search(r"\b(left|right)\b\s+\b(hand|arm|leg|foot|feet|elbow|knee|shoulder|wrist|ankle|thigh|shin|palm|heel|toe)\b", t):
        return "NONE"
    if re.search(r"\b(to|towards?|into|onto)\s+(the\s+)?left\b", t):   return "LEFT"
    if re.search(r"\b(to|towards?|into|onto)\s+(the\s+)?right\b", t):  return "RIGHT"
    if re.search(r"\bforward(s)?\b|\b(to|towards?)\s+(the\s+)?front\b", t): return "FORWARD"
    if re.search(r"\bbackward(s)?\b|\b(to|towards?)\s+(the\s+)?back\b", t):  return "BACK"
    if re.search(r"\bdownward(s)?\b|\bdown\b", t): return "DOWN"
    if re.search(r"\bupward(s)?\b|\bup\b", t):     return "UP"
    return "NONE"

def detect_joint_group(phrase: str) -> Optional[str]:
    """
    命中具体部位 → 返回 L_ARM/R_LEG/…；只命中 left/right（无部位词）→ 返回 LEFT_SIDE/RIGHT_SIDE；
    都没命中 → None
    """
    text = phrase.lower()
    side_left = bool(re.search(r"\bleft\b", text))
    side_right = bool(re.search(r"\bright\b", text))

    BODY_TOKEN_ROUTER = {
        "hand":"L_ARM|R_ARM","arm":"L_ARM|R_ARM","elbow":"L_ARM|R_ARM","wrist":"L_ARM|R_ARM","finger":"L_ARM|R_ARM","palm":"L_ARM|R_ARM",
        "leg":"L_LEG|R_LEG","knee":"L_LEG|R_LEG","foot":"L_LEG|R_LEG","feet":"L_LEG|R_LEG",
        "ankle":"L_LEG|R_LEG","toe":"L_LEG|R_LEG","thigh":"L_LEG|R_LEG","shin":"L_LEG|R_LEG",
        "hip":"TORSO","spine":"TORSO","chest":"TORSO","torso":"TORSO","head":"HEAD",
    }
    for tok, key in BODY_TOKEN_ROUTER.items():
        if re.search(rf"\b{tok}\b", text):
            groups = key.split("|")
            if len(groups) == 2:
                return "R_" + groups[0][2:] if side_right else "L_" + groups[0][2:]
            else:
                return groups[0]

    if side_left and not side_right:
        return "LEFT_SIDE"
    if side_right and not side_left:
        return "RIGHT_SIDE"
    return None

# ============ POS→帧解析 ============
def frames_from_pos(raw_sentence: str, pos_seq: str):
    tokens = parse_pos_seq(pos_seq)
    frames = []
    if not tokens: return frames

    # 施事 ARG0（句首附近）
    agent_span = None
    for i in range(min(8, len(tokens))):
        w, p = tokens[i]
        if p.startswith("DET") and i+1 < len(tokens):
            w2, p2 = tokens[i+1]
            if p2.startswith("NOUN") and w2.lower() in {"person","man","woman","boy","girl","dancer","people","woman"}:
                agent_span = _join_tokens(tokens, i, i+2); break
        if p.startswith("PRON") and w.lower() in {"he","she","they"}:
            agent_span = w; break
    if agent_span is None:
        for i in range(min(5, len(tokens))):
            w,p = tokens[i]
            if p.startswith("NOUN"): agent_span = w; break

    # 动词（谓词）
    verb_idx = [i for i,(w,p) in enumerate(tokens) if p.startswith("VERB")]
    if not verb_idx:
        for i,(w,p) in enumerate(tokens):
            if p == "AUX" and i+1 < len(tokens) and tokens[i+1][1].startswith("VERB"):
                verb_idx.append(i+1)
    if not verb_idx: return frames

    for vi in verb_idx:
        vlemma = _simple_lemmatize(tokens[vi][0])
        args = []
        if agent_span: args.append({"role":"ARG0","text":agent_span})

        # 动词右侧窗口：抽 ARGS/ARGM
        R = min(len(tokens), vi + 16)
        j = vi + 1
        while j < R:
            wj, pj = tokens[j]

            # ARG2：with his/her left/right hand/leg/foot ...
            if wj.lower() == "with" and pj.startswith("ADP"):
                k = j + 1; KMAX = min(R, j + 12); phrase_end = k
                while phrase_end < KMAX and not tokens[phrase_end][1].startswith("VERB") and tokens[phrase_end][1] != "PUNCT":
                    phrase_end += 1
                span = clean_span_txt(_join_tokens(tokens, j, phrase_end))
                args.append({"role":"ARG2","text":span})
                j = phrase_end; continue

            # ARGM-LOC：on/at his|the left/right
            if wj.lower() in {"on","at"} and pj.startswith("ADP"):
                k = j + 1; KMAX = min(R, j + 10); phrase_end = k
                while phrase_end < KMAX and not tokens[phrase_end][1].startswith("VERB") and tokens[phrase_end][1] != "PUNCT":
                    phrase_end += 1
                span_raw = _join_tokens(tokens, j, phrase_end)
                if re.search(r"\b(the|his|her|their)\b\s+(left|right)\b", span_raw, flags=re.I):
                    args.append({"role":"ARGM-LOC","text": clean_span_txt(span_raw)})
                    j = phrase_end; continue

            # ARGM-DIR：forward/back/backward(s)/up/down...
            if pj.startswith("ADV"):
                low = wj.lower()
                if low in {"forward","forwards","back","backward","backwards","up","down","upward","upwards","downward","downwards"}:
                    args.append({"role":"ARGM-DIR","text":wj})
                    j += 1; continue
                elif low in {"straight","slowly","quickly","fast","hard","softly","gently","sharply","smoothly"}:
                    args.append({"role":"ARGM-MNR","text":wj})
                    j += 1; continue

            # ARG1：合并 "something or someone" / "it or them" 等
            if pj.startswith("PRON") and wj.lower() in {"something","someone","it","them","this","that"}:
                k = j + 1
                if k + 1 < R and tokens[k][1].startswith("CCONJ") and tokens[k+1][1].startswith("PRON"):
                    args.append({"role":"ARG1","text": clean_span_txt(_join_tokens(tokens, j, k + 2))})
                    j = k + 2; continue
                else:
                    args.append({"role":"ARG1","text": clean_span_txt(wj)})
                    j += 1; continue

            if pj == "PUNCT":
                break
            j += 1

        frames.append({"verb": vlemma, "args": args, "tmp_markers": []})
    return frames

# ============ 构图 ============
def build_hsg_from_sentence(sentence: str, pos_seq: str) -> HSGGraph:
    nodes: List[HSGNode] = []
    edges: List[HSGEdge] = []

    # Motion
    mid = 0
    nodes.append(HSGNode(id=mid, ntype=NODE2ID["Motion"], text=sentence))

    frames = frames_from_pos(sentence, pos_seq)

    spec_cache: Dict[Tuple[str,str], int] = {}
    action_ids: List[int] = []

    # 指代复用（上一条 ARG1）
    last_arg1_text: Optional[str] = None
    last_arg1_sid: Optional[int] = None

    for f in frames:
        verb = f.get("verb","")
        aid = len(nodes)
        nodes.append(HSGNode(id=aid, ntype=NODE2ID["Action"], text=verb, lemma=verb))
        action_ids.append(aid)
        edges.append(HSGEdge(src=mid, dst=aid, etype=EDGE2ID["ARGM-MA"]))

        for arg in f.get("args", []):
            role = arg.get("role","OTHERS")
            span = clean_span_txt(arg.get("text",""))
            if not span:
                continue

            # 保险：with+部位 → ARG2
            if role.startswith("ARGM") and re.search(
                r"\bwith\b.*\b(left|right)?\s*(hand|arm|leg|foot|feet|elbow|knee|shoulder|wrist|ankle|thigh|shin|palm|heel|toe)\b",
                span, flags=re.I
            ):
                role = "ARG2"

            # 保险：on/at his|the left/right → ARGM-LOC
            if role.startswith("ARGM") and re.search(
                r"\b(on|at)\b\s+(the|his|her|their)\s+(left|right)\b", span, flags=re.I
            ):
                role = "ARGM-LOC"

            # 指代归一：it/this/that/them 复用上一条 ARG1
            if role == "ARG1" and span.lower() in {"it","this","that","them"} and last_arg1_text:
                span = last_arg1_text

            key = (role, span.lower())
            if key in spec_cache:
                sid = spec_cache[key]
            else:
                direction = detect_direction(span)
                joint_group = detect_joint_group(span)
                sid = len(nodes)
                nodes.append(HSGNode(
                    id=sid, ntype=NODE2ID["Specific"], text=span, role=role,
                    lemma=None,
                    direction_id=DIRECTION2ID.get(direction, DIRECTION2ID["NONE"]),
                    joint_group=joint_group
                ))
                spec_cache[key] = sid

            if role == "ARG1":
                last_arg1_text = span
                last_arg1_sid = sid

            etype = EDGE2ID.get(role, EDGE2ID["OTHERS"])
            edges.append(HSGEdge(src=aid, dst=sid, etype=etype))

    # 并列动词默认顺序连接
    for i in range(len(action_ids) - 1):
        edges.append(HSGEdge(src=action_ids[i], dst=action_ids[i+1], etype=EDGE2ID["TEMP-NEXT"]))

    meta = {
        "node_type_map": NODE2ID,
        "edge_type_map": EDGE2ID,
        "direction_map": DIRECTION2ID
    }
    return HSGGraph(nodes=nodes, edges=edges, meta=meta)

# ============ IO ============
def read_first_line_both(path: str):
    """返回 (raw_text, pos_seq) —— 只读取首个非空行，用 '#' 分段。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split("#")
                raw = parts[0].strip()
                pos = parts[1].strip() if len(parts) > 1 else ""
                return raw, pos
    except Exception:
        traceback.print_exc()
    return None, ""

def save_graph_json(graph: HSGGraph, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    obj = {"nodes":[asdict(n) for n in graph.nodes],
           "edges":[asdict(e) for e in graph.edges],
           "meta": graph.meta}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)

# ============ 批处理 ============
def process_one_file(fpath: str, in_root: str, out_root: str) -> Optional[Dict]:
    rel = os.path.relpath(fpath, in_root)
    base_noext = os.path.splitext(rel)[0]
    out_path = os.path.join(out_root, "graphs", base_noext + ".hsg.json")
    try:
        raw, pos = read_first_line_both(fpath)
        if not raw or not pos:
            return None
        g = build_hsg_from_sentence(raw, pos)
        import pdb
        pdb.set_trace()
        save_graph_json(g, out_path)
        return {
            "input": fpath,
            "output": out_path,
            "sentence": raw,
            "num_nodes": len(g.nodes),
            "num_edges": len(g.edges)
        }
    except Exception as e:
        sys.stderr.write(f"[ERROR] {fpath}: {e}\n")
        return None

def main():
    os.makedirs(os.path.join(OUTPUT_DIR, "graphs"), exist_ok=True)

    # 收集文件
    fpaths = []
    for root, _, files in os.walk(INPUT_DIR):
        for fn in files:
            if fn.endswith(".txt"):
                fpaths.append(os.path.join(root, fn))
    fpaths.sort()
    if MAX_FILES is not None:
        fpaths = fpaths[:MAX_FILES]

    worker = partial(process_one_file, in_root=INPUT_DIR, out_root=OUTPUT_DIR)

    results = []
    if NUM_WORKERS and NUM_WORKERS > 1:
        with Pool(NUM_WORKERS) as pool:
            for r in pool.imap_unordered(worker, fpaths, chunksize=32):
                if r: results.append(r)
    else:
        for fp in fpaths:
            r = worker(fp)
            if r: results.append(r)

    # 写 index
    index_path = os.path.join(OUTPUT_DIR, "index.jsonl")
    with open(index_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[DONE] {len(results)} graphs written to {os.path.join(OUTPUT_DIR, 'graphs')}")
    print(f"Index: {index_path}")

if __name__ == "__main__":
    main()
