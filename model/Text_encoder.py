# hgte_text_encoder.py
# -*- coding: utf-8 -*-
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.text_backbones import BasePhraseEncoder, HfClipPhraseEncoder
from model.srl_utils import normalize_srl_any
import pdb


# === 图与节点定义（与之前版本一致） ===
NODE_MOTION = 0
NODE_ACTION = 1
NODE_SPECIF = 2

@dataclass
class Node:
    text: str
    ntype: int
    depth: int
    parent: Optional[int]
    sibling_idx: int

@dataclass
class Graph:
    nodes: List[Node]
    edges: List[Tuple[int, int]]

# === 规则兜底图构建（与之前基本一致，略去不必要重复） ===
def _tokenize_words(s: str):
    import re
    return re.findall(r"[A-Za-z]+", s.lower())

def block_diag_bool(mats: List[torch.Tensor]) -> torch.Tensor:
    # mats: list of [Ni, Ni] bool
    n = sum(m.shape[0] for m in mats)
    out = torch.zeros(n, n, dtype=torch.bool, device=mats[0].device)
    cur = 0
    for m in mats:
        k = m.shape[0]
        out[cur:cur+k, cur:cur+k] = m
        cur += k
    return out

def block_diag_float(mats: List[torch.Tensor]) -> torch.Tensor:
    # mats: list of [Ni, Ni] float
    n = sum(m.shape[0] for m in mats)
    out = torch.zeros(n, n, dtype=mats[0].dtype, device=mats[0].device)
    cur = 0
    for m in mats:
        k = m.shape[0]
        out[cur:cur+k, cur:cur+k] = m
        cur += k
    return out


_ACTION = {"walk","run","jump","leap","step","kick","turn","spin","twist","bend","reach","raise",
           "punch","jab","hook","swing","wave","clap","snap","lunge","squat","shuffle","sit","stand"}
_SPEC_DIR = {"forward","backward","back","left","right","sideways","diagonal","clockwise","counterclockwise","upward","downward"}
_SPEC_MNR = {"slowly","quickly","gently","sharply","gradually","suddenly","softly","smoothly","explosively"}
_SPEC_BODY = {"hand","hands","arm","arms","wrist","finger","fingers","thumb","chest","torso","waist","head","neck",
              "knee","knees","heel","toe","toes","leg","legs","hip","hips","shoulder","shoulders"}

def build_graph_by_rules(sentence: str) -> Graph:
    words = _tokenize_words(sentence)
    actions, i = [], 0
    while i < len(words):
        if words[i] in _ACTION:
            phrase = words[i]
            if i+1 < len(words) and words[i+1] in _SPEC_DIR:
                phrase = f"{words[i]} {words[i+1]}"; i += 1
            actions.append(phrase)
        i += 1
    specs = [w for w in words if w in _SPEC_DIR or w in _SPEC_MNR] + [f"using {w}" for w in words if w in _SPEC_BODY]

    nodes = [Node(sentence, NODE_MOTION, 0, None, 0)]
    edges = []
    for ai, a in enumerate(actions):
        nodes.append(Node(a, NODE_ACTION, 1, 0, ai)); edges.append((0, len(nodes)-1))
    parent_for_spec = 1 if len(actions)>0 else 0
    sib = 0
    for sp in specs:
        nodes.append(Node(sp, NODE_SPECIF, 2, parent_for_spec, sib)); edges.append((parent_for_spec, len(nodes)-1)); sib += 1
    return Graph(nodes, edges)

def parse_srl_graph(sentence: str, srl_norm: Dict) -> Graph:
    nodes = [Node(sentence, NODE_MOTION, 0, None, 0)]
    edges: List[Tuple[int,int]] = []

    V = srl_norm.get("V", [])
    E = srl_norm.get("entities", [])
    links = srl_norm.get("links", [])

    # 动作（挂 root=0）
    for ai, v in enumerate(V):
        words = v.get("words", [])
        txt = " ".join([w for w in words if w]) or "action"
        nodes.append(Node(txt, NODE_ACTION, 1, 0, ai))
        edges.append((0, len(nodes)-1))

    # 细节（用 links 挂到指定动词；无 links 则全部挂第一个动词或 root）
    default_parent = 1 if len(V)>0 else 0
    # 构建 ent_id -> parent 动词索引
    ent_parent = { l["ent_id"]: (1 + l["verb_id"]) for l in links } if links else {}
    spec_sib_counter: Dict[int,int] = {}
    for ei, ent in enumerate(E):
        txt = " ".join([w for w in ent.get("words", []) if w]) or ent.get("role","specific")
        parent = ent_parent.get(ei, default_parent)
        key = (parent,)
        sib = spec_sib_counter.get(key, 0); spec_sib_counter[key] = sib + 1
        nodes.append(Node(txt, NODE_SPECIF, 2, parent, sib))
        edges.append((parent, len(nodes)-1))
    return Graph(nodes, edges)

# === GAT / HPE / 结构化 Transformer（与前版相同，略有命名微调） ===
class TinyGATLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        h, dh = n_heads, d_model // n_heads
        self.h, self.dh = h, dh
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.O  = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model*4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model*4, d_model))

    def forward(self, X: torch.Tensor, A: torch.Tensor):
        N, D = X.shape
        q = self.Wq(X).view(N, self.h, self.dh).transpose(0,1)
        k = self.Wk(X).view(N, self.h, self.dh).transpose(0,1)
        v = self.Wv(X).view(N, self.h, self.dh).transpose(0,1)
        scores = torch.matmul(q, k.transpose(1,2)) / math.sqrt(self.dh)
        mask = (A == 0).unsqueeze(0).expand_as(scores)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(0,1).contiguous().view(N, D)
        out = self.O(out)
        X2 = self.ln(X + out)
        X3 = self.ln(X2 + self.ffn(X2))
        return X3

class HierPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_depth: int = 4, max_siblings: int = 16, dropout: float = 0.0):
        super().__init__()
        self.depth_emb   = nn.Embedding(max_depth, d_model)
        self.sibling_emb = nn.Embedding(max_siblings, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, depths: torch.LongTensor, sib_idx: torch.LongTensor):
        d = self.depth_emb(depths.clamp(min=0, max=self.depth_emb.num_embeddings-1))
        s = self.sibling_emb(sib_idx.clamp(min=0, max=self.sibling_emb.num_embeddings-1))
        return self.dropout(d + s)

def _adjacency(graph: Graph, self_loop=True):
    N = len(graph.nodes)
    A = torch.zeros(N, N, dtype=torch.bool)
    if self_loop: A |= torch.eye(N, dtype=torch.bool)
    for s, t in graph.edges:
        A[t, s] = True; A[s, t] = True
    return A

def _mask_from_allow(allow: torch.Tensor):
    m = torch.zeros_like(allow, dtype=torch.float); m[~allow] = float("-inf"); return m

def build_structured_masks(graph: Graph, n_layers: int, device):
    N = len(graph.nodes)
    types  = [n.ntype for n in graph.nodes]
    parent = [(-1 if n.parent is None else n.parent) for n in graph.nodes]
    root = 0

    allow_early = torch.zeros(N, N, dtype=torch.bool)
    for i in range(N):
        if i == root:
            allow_early[i, :] = True
        elif types[i] == NODE_ACTION:
            allow_early[i, i] = True
            allow_early[i, [j for j,p in enumerate(parent) if p == i]] = True   # children
            p = parent[i]
            if p >= 0:
                sibs = [j for j in range(N) if parent[j]==p and types[j]==NODE_ACTION]
                allow_early[i, sibs] = True
            allow_early[i, root] = True
        else:
            allow_early[i, i] = True
            p = parent[i]
            if p >= 0: allow_early[i, p] = True

    allow_mid = allow_early.clone()
    for i in range(N):
        if types[i] == NODE_SPECIF:
            p = parent[i]
            if p >= 0:
                sib_specs = [j for j in range(N) if parent[j]==p and types[j]==NODE_SPECIF]
                allow_mid[i, sib_specs] = True
        if types[i] == NODE_ACTION:
            allow_mid[i, [j for j,t in enumerate(types) if t==NODE_ACTION]] = True
        if i == root:
            allow_mid[i, :] = True

    allow_late = torch.ones(N, N, dtype=torch.bool)

    L = n_layers
    masks = []
    for l in range(L):
        if l < L * 0.5:   masks.append(_mask_from_allow(allow_early).to(device))
        elif l < L * 0.83: masks.append(_mask_from_allow(allow_mid).to(device))
        else:              masks.append(_mask_from_allow(allow_late).to(device))
    return masks

class _TFBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1  = nn.LayerNorm(d_model)
        self.ffn  = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d_model))
        self.ln2  = nn.LayerNorm(d_model)
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        y, _ = self.attn(x, x, x, attn_mask=attn_mask)
        x = self.ln1(x + y)
        y = self.ffn(x)
        x = self.ln2(x + y)
        return x

class StructuredTransformer(nn.Module):
    def __init__(self, d_model: int, n_layers: int, n_heads: int, ff: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([_TFBlock(d_model, n_heads, ff, dropout) for _ in range(n_layers)])
    def forward(self, x: torch.Tensor, masks: List[torch.Tensor]):
        x = x.unsqueeze(0)
        for l, blk in enumerate(self.layers):
            x = blk(x, attn_mask=masks[l])
        return x.squeeze(0)

# === HGTE 主体 ===
class HGTETextEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        phrase_encoder: Optional[BasePhraseEncoder] = None,  # 可注入文本塔
        n_gat_layers: int = 1,
        gat_heads: int = 4,
        tf_layers: int = 6,
        tf_heads: int = 8,
        ff_size: int = 2048,
        dropout: float = 0.1,
        max_depth: int = 4,
        max_siblings: int = 16,
        use_srl: bool = True,
    ):
        super().__init__()
        # 文本塔
        self.phrase_enc = phrase_encoder or HfClipPhraseEncoder("openai/clip-vit-large-patch14", freeze=True)
        self.d_txt = self.phrase_enc.out_dim

        self.in_proj = nn.Linear(self.d_txt, d_model)

        self.gats = nn.ModuleList([TinyGATLayer(d_model, n_heads=gat_heads, dropout=dropout) for _ in range(n_gat_layers)])
        self.hpe  = HierPositionalEncoding(d_model, max_depth=max_depth, max_siblings=max_siblings, dropout=dropout)
        self.stru_tf = StructuredTransformer(d_model, n_layers=tf_layers, n_heads=tf_heads, ff=ff_size, dropout=dropout)

        self.read_motion   = nn.Linear(d_model, d_model)
        self.read_actions  = nn.Linear(d_model, d_model)
        self.read_specific = nn.Linear(d_model, d_model)
        self.type_emb = nn.Embedding(3, d_model)
        self.use_srl = use_srl

    def _graph_from_sentence(self, sent: str, srl_raw: Optional[Dict]) -> Graph:
        if self.use_srl and srl_raw is not None:
            # 统一到规范：支持 GraphMotion / AllenNLP / 自定义
            flavor = srl_raw.get("_flavor", "graphmotion")
            srl_norm = normalize_srl_any(srl_raw, flavor=flavor)
            return parse_srl_graph(sent, srl_norm)
        else:
            return build_graph_by_rules(sent)

    def _encode_graph(self, graph: Graph, device):
        phrases = [n.text for n in graph.nodes]
        Z = self.phrase_enc.encode(phrases, device=device)     # [N, d_txt]
        X = self.in_proj(Z)                                    # [N, D]

        A = _adjacency(graph, self_loop=True).to(device)
        for gat in self.gats:
            X = gat(X, A.float())

        depth = torch.tensor([n.depth for n in graph.nodes], dtype=torch.long, device=device)
        sib   = torch.tensor([n.sibling_idx for n in graph.nodes], dtype=torch.long, device=device)
        types = torch.tensor([n.ntype for n in graph.nodes], dtype=torch.long, device=device)
        X = X + self.hpe(depth, sib) + self.type_emb(types)

        masks = build_structured_masks(graph, n_layers=len(self.stru_tf.layers), device=device)
        X = self.stru_tf(X, masks)  # [N, D]
        return X

    def forward(
        self,
        sentences: Tuple[str],
        srl_batch: Optional[List[Optional[Dict]]] = None,
        device: Optional[torch.device] = None
    ):
        """
        批量化实现：把整批图拼成一个“大图”（块对角），一次跑完。
        返回与原版一致：
        - text_tokens: [B, Lmax, D]
        - text_mask:   [B, Lmax] (True=PAD)
        - c_motion / c_actions / c_specifics: [B, D]
        - debug_graphs: List[Graph]
        """
        device = device or next(self.parameters()).device
        B = len(sentences)
        # -------- 1) 构图（CPU），统计每条的节点数与偏移 --------
        graphs: List[Graph] = []
        sizes, phrases, depths, sibs, types = [], [], [], [], []
        for i in range(B):
            g = self._graph_from_sentence(sentences[i], None if srl_batch is None else srl_batch[i])
            graphs.append(g)
            sizes.append(len(g.nodes))
            for n in g.nodes:
                phrases.append(n.text)
                depths.append(n.depth)
                sibs.append(n.sibling_idx)
                types.append(n.ntype)

        offsets = [0]
        for k in sizes[:-1]:
            offsets.append(offsets[-1] + k)
        Ntot = sum(sizes)
        depths_t = torch.tensor(depths, dtype=torch.long, device=device)      # [Ntot]
        sibs_t   = torch.tensor(sibs,   dtype=torch.long, device=device)      # [Ntot]
        types_t  = torch.tensor(types,  dtype=torch.long, device=device)      # [Ntot]

        # -------- 2) 文本塔一次跑完（CLIP/OpenCLIP/SigLIP 都可以） --------
        Z = self.phrase_enc.encode(phrases, device=device)     # [Ntot, d_txt]
        X = self.in_proj(Z)                                    # [Ntot, D]

        # -------- 3) GAT：块对角邻接，整批一次 --------
        A_blocks = [ _adjacency(g, self_loop=True).to(device) for g in graphs ]  # bool
        # TinyGATLayer 里用的是 float mask
        A_big = block_diag_bool(A_blocks).float()  # [Ntot, Ntot]
        for gat in self.gats:
            X = gat(X, A_big)                      # [Ntot, D]

        # -------- 4) HPE + 类型嵌入（一次性加在拼接后的序列上） --------
        X = X + self.hpe(depths_t, sibs_t) + self.type_emb(types_t)

        # -------- 5) 结构化 Transformer：每层的掩码也做块对角拼接 --------
        # 先为每个样本生成它自己的层掩码列表
        per_graph_masks = [ build_structured_masks(g, n_layers=len(self.stru_tf.layers), device=device)
                            for g in graphs ]   # List[B] of List[L] of [Ni,Ni]
        # 然后对同一层的各图掩码做块对角拼接，得到 L 个 [Ntot,Ntot] 掩码
        layer_masks_big = []
        L = len(self.stru_tf.layers)
        for l in range(L):
            mats_l = [ per_graph_masks[b][l] for b in range(B) ]  # float additive mask
            layer_masks_big.append( block_diag_float(mats_l) )    # [Ntot,Ntot]

        # 一次性跑完全部层
        X = self.stru_tf(X, layer_masks_big)  # [Ntot, D]

        # -------- 6) 切回每样本，pad 到 [B, Lmax, D] 并生成 mask --------
        Lmax = max(sizes)
        D = X.size(1)
        tokens = torch.zeros(B, Lmax, D, device=device)
        padmask = torch.ones(B, Lmax, dtype=torch.bool, device=device)
        cm_list, ca_list, cs_list = [], [], []

        for b in range(B):
            s, e = offsets[b], offsets[b] + sizes[b]
            Xi = X[s:e]  # [Nb, D]
            tokens[b, :Xi.size(0)] = Xi
            padmask[b, :Xi.size(0)] = False

            # 读出：motion 是该样本的第 0 节点；actions/specifics 做均值池化
            cm = self.read_motion(Xi[0:1]).squeeze(0)
            # 找到该样本内的类型索引（注意 types_t 是拼接后的全局索引）
            types_i = types_t[s:e]
            idx_a = (types_i == NODE_ACTION).nonzero(as_tuple=False).squeeze(-1)
            idx_s = (types_i == NODE_SPECIF).nonzero(as_tuple=False).squeeze(-1)
            if idx_a.numel() > 0:
                ca = self.read_actions(Xi.index_select(0, idx_a).mean(0, keepdim=True)).squeeze(0)
            else:
                ca = torch.zeros(D, device=device)
            if idx_s.numel() > 0:
                cs = self.read_specific(Xi.index_select(0, idx_s).mean(0, keepdim=True)).squeeze(0)
            else:
                cs = torch.zeros(D, device=device)
            cm_list.append(cm); ca_list.append(ca); cs_list.append(cs)

        return {
            "text_tokens": tokens,        # [B, Lmax, D]
            "text_mask":   padmask,       # [B, Lmax]  True=PAD
            "c_motion":    torch.stack(cm_list, 0),
            "c_actions":   torch.stack(ca_list, 0),
            "c_specifics": torch.stack(cs_list, 0),
            "debug_graphs": graphs
        }


    def encode_for_decoder(self, sentences: Tuple[str], srl_batch: Optional[List[Optional[Dict]]] = None, device: Optional[torch.device] = None):
        out = self.forward(sentences, srl_batch, device)
        return out["text_tokens"], out["text_mask"], {
            "c_motion": out["c_motion"], "c_actions": out["c_actions"], "c_specifics": out["c_specifics"], "graphs": out["debug_graphs"]
        }

if __name__ == "__main__":
    torch.set_printoptions(sci_mode=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    # 1) 实例化编码器（保持和你训练时一致的宽度/层数）
    enc = HGTETextEncoder(
        d_model=512, tf_layers=4, tf_heads=8, ff_size=2048, n_gat_layers=1, gat_heads=4,
        use_srl=True
    ).to(device).eval()

    # 2) 构造三种输入：无 SRL / AllenNLP / GraphMotion
    sents = [
        "A person slowly walks forward, raising the left hand.",
        "a man performs a squat while lifting his arms to shoulder height and hands above his head."
    ]

    # AllenNLP 风格（_flavor 指明来源即可）
    srl_allennlp = {
        "words": ["A","person","slowly","walked","forward","while","raising","the","left","hand","."],
        "verbs": [
            {"verb":"walk", "tags":["O","O","B-ARGM-MNR","B-V","B-ARGM-DIR","O","O","O","O","O","O"]},
            {"verb":"raising", "tags":["O","O","O","O","O","O","B-V","O","B-ARG1","I-ARG1","O"]},
        ],
        "_flavor": "allennlp"
    }

    # GraphMotion 风格
    srl_graphmotion = {
        "V": [{"words":["walked"]}, {"words":["raising"]}],
        "entities": [
            {"role":"ARGM-MNR","words":["slowly"]},
            {"role":"ARGM-DIR","words":["forward"]},
            {"role":"ARG1","words":["left","hand"]},
        ],
        "links": [
            {"verb_id":0,"ent_id":0},
            {"verb_id":0,"ent_id":1},
            {"verb_id":1,"ent_id":2},
        ],
        "_flavor": "graphmotion"
    }

    # 3) 分别测试三种批次
    batches = [
        ("no_srl (rules fallback)", [None, None]),
        ("AllenNLP SRL", [srl_allennlp, None]),
        ("GraphMotion SRL", [None, srl_graphmotion]),
    ]

    for title, srl_batch in batches:
        print("\n====", title, "====")
        out = enc(sents, srl_batch=srl_batch, device=device)

        tt, mm = out["text_tokens"], out["text_mask"]
        cm, ca, cs = out["c_motion"], out["c_actions"], out["c_specifics"]
        graphs = out["debug_graphs"]

        print("text_tokens.shape:", tuple(tt.shape))  # [B,]()_
