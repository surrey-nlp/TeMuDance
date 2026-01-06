# contrastive_eval.py
# -*- coding: utf-8 -*-
"""
对比检索评测（Text↔Motion, Music↔Motion, DanceMotion↔ActionMotion）
+ CSLS 相似度（可开关）
+ 可选音乐特征 z-score 标准化（训练统计）
+ 可选 Motion 投影白化（whiten+L2）
+ 可视化（散点/热力图/CKA/MNN）与诊断打印
"""

import os, json, argparse, random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm
import matplotlib.pyplot as plt

# ==== 你的工程内模块 ====
from args import FineDance_parse_train_opt
from dataset.humanml3d_dataset import HumanML3D
from dataset.FineDance_dataset import FineDanceTestLoader
from vis import SMPLX_Skeleton, SMPLSkeleton
from model.model import DanceDecoder
from model.diffusion import GaussianDiffusion


# ========== 通用函数 ==========
def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    return default_collate(batch) if batch else None


# ---------------- util: ckpt 加载 ----------------
def _has_module_prefix(sd): 
    return any(k.startswith("module.") for k in sd.keys())

def _add_module_prefix(sd):
    return {f"module.{k}": v for k, v in sd.items()}

def _strip_module_prefix(sd):
    return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}

def load_ckpt_to_student_teacher(diffusion, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        ema_sd  = ckpt.get("ema_state_dict", None)
        raw_sd  = ckpt.get("raw_state_dict", None)
        merged  = ckpt.get("model_state_dict", None)
    else:
        raise TypeError(f"Unknown checkpoint type: {type(ckpt)}")

    stu, tea = diffusion.model, diffusion.teacher
    tgt_has_module = next(iter(stu.state_dict().keys())).startswith("module.")

    def _maybe_fix_prefix(sd):
        if sd is None: return None
        has_mod = _has_module_prefix(sd)
        if tgt_has_module and not has_mod:
            return _add_module_prefix(sd)
        if (not tgt_has_module) and has_mod:
            return _strip_module_prefix(sd)
        return sd

    if merged is not None and raw_sd is None:
        raw_sd = merged
    raw_sd = _maybe_fix_prefix(raw_sd)
    ema_sd = _maybe_fix_prefix(ema_sd)

    if raw_sd is not None:
        stu.load_state_dict(raw_sd, strict=False)
    if ema_sd is not None:
        tea.load_state_dict(ema_sd, strict=False)
    else:
        tea.load_state_dict(stu.state_dict(), strict=False)
        print("[Info] ema_state_dict not found, copied student weights to teacher.")
    if hasattr(diffusion, "master_model"):
        try:
            diffusion.master_model.load_state_dict(ema_sd or raw_sd, strict=False)
        except Exception:
            pass


# ---------------- util: 指标计算（仅用于 B×B 成对评测） ----------------
def retrieval_metrics_from_sims(sims: torch.Tensor):
    B = sims.size(0)
    ranks = sims.argsort(dim=-1, descending=True)
    gt = torch.arange(B, device=sims.device)
    pos = (ranks == gt[:, None]).nonzero()[:, 1] + 1
    R1, R5, R10 = (pos <= 1).float().mean().item(), (pos <= 5).float().mean().item(), (pos <= 10).float().mean().item()
    MRR, MedR = (1.0 / pos.float()).mean().item(), pos.median().item()
    mask = ~torch.eye(B, dtype=torch.bool, device=sims.device)
    diag, offd = sims.diag().mean().item(), sims[mask].view(B, B - 1).mean().item()
    return dict(R1=R1, R5=R5, R10=R10, MRR=MRR, MedR=MedR, diag=diag, offdiag=offd, margin=diag - offd)

def mean_dict(ds):
    if not ds: return {}
    keys = ds[0].keys()
    return {k: float(np.mean([d[k] for d in ds])) for k in keys}


# ---------------- 相似度：Cos / CSLS ----------------
def csls_scores(Q: torch.Tensor, K: torch.Tensor, k: int = 10) -> torch.Tensor:
    """
    CSLS = 2 * cos(Q,K) - r_k(Q) - r_k(K)
    Q: [Bq, D], K: [Bk, D]（均应已 L2 归一化）
    """
    sim = Q @ K.t()                          # [Bq, Bk]
    rk_q = torch.topk(sim, k, dim=1).values.mean(dim=1)      # [Bq]
    rk_k = torch.topk(sim.t(), k, dim=1).values.mean(dim=1)  # [Bk]
    return 2 * sim - rk_q[:, None] - rk_k[None, :]

def choose_sim(Q: torch.Tensor, K: torch.Tensor, sim_type: str = "csls", csls_k: int = 10, tau: float = 1.0):
    """
    Q,K 需已 L2 归一化；返回相似度矩阵
    sim_type ∈ {"cos","csls"}
    """
    if sim_type == "cos":
        return (Q @ K.t()) / max(tau, 1e-8)
    else:
        return csls_scores(Q, K, k=csls_k)


# ---------------- 诊断打印 ----------------
@torch.no_grad()
def diag_embed(name: str, Z: torch.Tensor):
    """
    打印嵌入维度方差均值 & 批内两两余弦分布（去对角）
    Z: [B,D] 需已 L2
    """
    var_dim = Z.var(dim=0).mean().item()
    S = Z @ Z.t()
    mask = ~torch.eye(S.size(0), dtype=torch.bool, device=S.device)
    off = S[mask]
    print(f"[{name}] feat_dim_var_mean={var_dim:.4f} | pairwise_cos(mean={off.mean().item():.4f}, std={off.std().item():.4f})")


# ---------------- 音乐特征标准化 & Motion 白化 ----------------
def load_music_stats(npz_path: str):
    """
    期待 keys: mean_w2c(512), std_w2c(512), mean_stft(193), std_stft(193)
    """
    stats = np.load(npz_path)
    needed = ["mean_w2c","std_w2c","mean_stft","std_stft"]
    for k in needed:
        if k not in stats: 
            raise ValueError(f"[music_stats] key '{k}' not found in {npz_path}")
    mw, sw = stats["mean_w2c"].astype(np.float32), stats["std_w2c"].astype(np.float32)
    ms, ss = stats["mean_stft"].astype(np.float32), stats["std_stft"].astype(np.float32)
    return dict(mean_w2c=mw, std_w2c=sw, mean_stft=ms, std_stft=ss)

def normalize_music_inplace(cond: torch.Tensor, stats: dict):
    """
    cond: [B,T,705]（前 512 为 wav2clip，后 193 为 stft）
    """
    B, T, D = cond.shape
    assert D >= 512 + 193, f"[music_norm] D={D} < 705?"
    device = cond.device
    mw = torch.tensor(stats["mean_w2c"], device=device).view(1,1,512)
    sw = torch.tensor(stats["std_w2c"],  device=device).view(1,1,512).clamp_min(1e-6)
    ms = torch.tensor(stats["mean_stft"], device=device).view(1,1,193)
    ss = torch.tensor(stats["std_stft"],  device=device).view(1,1,193).clamp_min(1e-6)
    cond[..., :512]  = (cond[..., :512]  - mw) / sw
    cond[..., 512:705] = (cond[..., 512:705] - ms) / ss
    return cond

def load_whiten_npz(npz_path: str):
    """
    期待 keys: mean(D), std(D) —— 用于 motion 投影的白化
    """
    d = np.load(npz_path)
    if "mean" not in d or "std" not in d:
        raise ValueError(f"[whiten] expect keys 'mean' and 'std' in {npz_path}")
    return dict(mean=d["mean"].astype(np.float32), std=d["std"].astype(np.float32))

def whiten_then_l2(X: torch.Tensor, ws: dict):
    """
    X: [B,D]；ws: {'mean':(D,), 'std':(D,)}
    """
    m = torch.tensor(ws["mean"], device=X.device).view(1, -1)
    s = torch.tensor(ws["std"],  device=X.device).view(1, -1).clamp_min(1e-6)
    X = (X - m) / s
    return F.normalize(X, dim=-1)


# ========== 核心评测函数 ==========
@torch.no_grad()
def eval_txt_mot(diffusion: GaussianDiffusion, loader, device, n_batches=10,
                 sim_type="csls", csls_k=10, diag=False, whiten_mot=None):
    """
    q = _l2norm(model.proj_txt(_text_global(model, hd_text)))
    k = _l2norm(teacher.proj_mot(_motion_global(teacher, x_hml)))
    """
    stats, stats_shuf, all_sims = [], [], []
    text_list, motion_names = [], []
    it = iter(loader)
    for _ in range(n_batches):
        try:
            x_hml, fnames, hd_text = next(it)
        except StopIteration:
            break
        x_hml = x_hml.to(device, non_blocking=True)

        g_txt = diffusion._text_global(diffusion.model, hd_text)
        q = diffusion._l2norm(diffusion.model.proj_txt(g_txt))  # 不对白化
        g_mot = diffusion._motion_global(diffusion.teacher, x_hml)
        k = diffusion._l2norm(diffusion.teacher.proj_mot(g_mot))
        if whiten_mot is not None:
            k = whiten_then_l2(k, whiten_mot)

        if diag:
            diag_embed("TXT(q)", q)
            diag_embed("MOT(k)_teacher", k)

        sims = choose_sim(q, k, sim_type=sim_type, csls_k=csls_k)
        stats.append(retrieval_metrics_from_sims(sims))
        perm = torch.randperm(sims.size(0), device=device)
        stats_shuf.append(retrieval_metrics_from_sims(sims[:, perm]))
        all_sims.append(sims.cpu())
        text_list.extend(hd_text)
        motion_names.extend(fnames)
    sim_txt_mot = torch.cat(all_sims, dim=0) if all_sims else torch.zeros(1)
    return mean_dict(stats), mean_dict(stats_shuf), sim_txt_mot, text_list, motion_names


@torch.no_grad()
def eval_mus_mot(diffusion: GaussianDiffusion, loader, device, n_batches=10,
                 sim_type="csls", csls_k=10, diag=False, music_stats=None, whiten_mot=None):
    """
    q = _l2norm(model.proj_mus(_music_global(model, cond)))
    k = _l2norm(teacher.proj_mot(_motion_global(teacher, motion_fd)))
    """
    stats, stats_shuf, all_sims = [], [], []
    music_names, motion_names = [], []
    it = iter(loader)
    running_idx = 0
    for _ in range(n_batches):
        try:
            motion_fd, cond, mus_name, _ = next(it)
        except StopIteration:
            break
        motion_fd, cond = motion_fd.to(device, non_blocking=True), cond.to(device, non_blocking=True)

        # 可选：对 cond 做 z-score（用训练统计）
        if music_stats is not None:
            cond = normalize_music_inplace(cond, music_stats)

        g_mus = diffusion._music_global(diffusion.model, cond)
        q = diffusion._l2norm(diffusion.model.proj_mus(g_mus))  # 音乐侧不做白化
        g_mot = diffusion._motion_global(diffusion.teacher, motion_fd)
        k = diffusion._l2norm(diffusion.teacher.proj_mot(g_mot))
        if whiten_mot is not None:
            k = whiten_then_l2(k, whiten_mot)

        if diag:
            diag_embed("MUS(q)", q)
            diag_embed("MOT(k)_teacher", k)

        sims = choose_sim(q, k, sim_type=sim_type, csls_k=csls_k)
        stats.append(retrieval_metrics_from_sims(sims))
        perm = torch.randperm(sims.size(0), device=device)
        stats_shuf.append(retrieval_metrics_from_sims(sims[:, perm]))
        all_sims.append(sims.cpu())
        music_names.extend(mus_name)
        bs = sims.size(1)
        motion_names.extend([f"fd_motion_{running_idx + j}" for j in range(bs)])
        running_idx += bs
    sim_mus_mot = torch.cat(all_sims, dim=0) if all_sims else torch.zeros(1)
    return mean_dict(stats), mean_dict(stats_shuf), sim_mus_mot, music_names, motion_names


@torch.no_grad()
def eval_dance2action_mot(diffusion: GaussianDiffusion, fd_loader, hml_loader, device, n_batches=10,
                          sim_type="csls", csls_k=10, diag=False, whiten_mot=None):
    """
    两边都走 teacher 的 motion：
      q = _l2norm(teacher.proj_mot(_motion_global(teacher, fd_motion)))
      k = _l2norm(teacher.proj_mot(_motion_global(teacher, hml_motion)))
    """
    stats, stats_shuf, all_sims = [], [], []
    fd_motion_names, hml_motion_names, hml_texts = [], [], []

    fd_it, hml_it = iter(fd_loader), iter(hml_loader)
    for _ in range(n_batches):
        try:
            fd_motion, _, fd_names, _ = next(fd_it)
            hml_motion, hml_names, hml_text = next(hml_it)
        except StopIteration:
            break

        fd_motion  = fd_motion.to(device, non_blocking=True)
        hml_motion = hml_motion.to(device, non_blocking=True)

        q = diffusion._l2norm(diffusion.teacher.proj_mot(
            diffusion._motion_global(diffusion.teacher, fd_motion)))
        k = diffusion._l2norm(diffusion.teacher.proj_mot(
            diffusion._motion_global(diffusion.teacher, hml_motion)))
        if whiten_mot is not None:
            q = whiten_then_l2(q, whiten_mot)
            k = whiten_then_l2(k, whiten_mot)

        if diag:
            diag_embed("Dance-MOT(q)_teacher", q)
            diag_embed("Action-MOT(k)_teacher", k)

        sims = choose_sim(q, k, sim_type=sim_type, csls_k=csls_k)  # [B_fd, B_hml]

        B = min(sims.size(0), sims.size(1))
        sims_sq = sims[:B, :B]
        stats.append(retrieval_metrics_from_sims(sims_sq))
        perm = torch.randperm(B, device=device)
        stats_shuf.append(retrieval_metrics_from_sims(sims_sq[:, perm]))
        all_sims.append(sims.cpu())

        fd_bs = sims.size(0)
        if isinstance(fd_names, (list, tuple)) and len(fd_names) == fd_bs and all(isinstance(n, str) for n in fd_names):
            fd_motion_names.extend([f"{n}__as_motion_q" for n in fd_names])
        else:
            start = len(fd_motion_names)
            fd_motion_names.extend([f"fin_dance_motion_{start + i}" for i in range(fd_bs)])

        hml_motion_names.extend(hml_names if isinstance(hml_names, (list, tuple)) 
                                 else [f"hml_motion_{len(hml_motion_names)+i}" for i in range(sims.size(1))])
        if isinstance(hml_text, (list, tuple)):
            hml_texts.extend(hml_text)
        else:
            hml_texts.extend([hml_text for _ in range(sims.size(1))])

    if len(all_sims) == 0:
        sim_fd2hml = torch.zeros(1)
    elif len(all_sims) == 1:
        sim_fd2hml = all_sims[0]
    else:
        sim_fd2hml = torch.block_diag(*all_sims)

    return mean_dict(stats), mean_dict(stats_shuf), sim_fd2hml, fd_motion_names, hml_motion_names, hml_texts


# ======== 可视化与调试（保持与原逻辑一致，新增可选 CSLS） ========
def reduce_2d(embeds, method="auto", random_state=42):
    names = list(embeds.keys())
    mats  = [embeds[n] for n in names]
    N = [m.shape[0] for m in mats]
    if sum(N) == 0:
        return {n: np.zeros((0,2)) for n in names}

    X = np.concatenate(mats, axis=0)

    use_umap = False
    if method in ("umap", "auto"):
        try:
            import umap.umap_ as umap
            reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=random_state)
            Z = reducer.fit_transform(X)
            use_umap = True
        except Exception:
            use_umap = False

    if not use_umap:
        from sklearn.decomposition import PCA
        Z = PCA(n_components=2, random_state=random_state).fit_transform(X)

    outs, s = {}, 0
    for n, k in zip(names, N):
        outs[n] = Z[s:s+k]
        s += k
    return outs


def plot_triplet_scatter(emb2d, save_path="viz_triplet_scatter.png", title="Triplet Alignment (Text/Music/Motion)"):
    plt.figure(figsize=(7.5,6))
    order = ["Text", "Music", "Motion-Action", "Motion-Dance"]
    markers = {"Text":"o", "Music":"^", "Motion-Action":"s", "Motion-Dance":"D"}
    alphas  = {"Text":0.8, "Music":0.8, "Motion-Action":0.5, "Motion-Dance":0.5}

    for name in order:
        if emb2d[name].shape[0] == 0: continue
        plt.scatter(emb2d[name][:,0], emb2d[name][:,1],
                    label=name, marker=markers[name], alpha=alphas[name], s=24)

    plt.legend(frameon=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"📈 Saved: {save_path}")
    plt.close()


def make_sorted_heatmap(sim, row_names, col_names, save_path, title):
    if sim.size == 0:
        return
    S = sim.copy()
    row_argmax = np.argmax(S, axis=1)
    row_order  = np.argsort(row_argmax)
    S = S[row_order]
    row_names = [row_names[i] for i in row_order]

    col_max   = np.max(S, axis=0)
    col_order = np.argsort(-col_max)
    S = S[:, col_order]
    col_names = [col_names[j] for j in col_order]

    plt.figure(figsize=(7,6))
    plt.imshow(S, aspect='auto', interpolation='nearest')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(title)
    plt.xlabel("Motion (sorted)")
    plt.ylabel("Query (sorted)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"🟦 Saved heatmap: {save_path}")
    plt.close()


def linear_cka(X, Y, eps=1e-8):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    K = X @ X.T
    L = Y @ Y.T
    HSIC = np.sum(K * L)
    normK = np.sqrt(np.sum(K * K))
    normL = np.sqrt(np.sum(L * L))
    return float(HSIC / (normK*normL + eps))

def plot_cka_grid(embeds, save_path="viz_cka_3x3.png", title="CKA across Text / Music / Motion(merged)"):
    M_all = np.concatenate([embeds["Motion-Action"], embeds["Motion-Dance"]], axis=0) if embeds["Motion-Action"].size and embeds["Motion-Dance"].size \
            else (embeds["Motion-Action"] if embeds["Motion-Action"].size else embeds["Motion-Dance"])
    E = {"Text": embeds["Text"], "Music": embeds["Music"], "Motion": M_all}
    keys = ["Text", "Music", "Motion"]
    K = len(keys)
    M = np.zeros((K,K))
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            if E[ki].size==0 or E[kj].size==0:
                M[i,j] = 0.0
            else:
                n = min(E[ki].shape[0], E[kj].shape[0], 2000)
                Xi = E[ki][:n]
                Yj = E[kj][:n]
                M[i,j] = linear_cka(Xi, Yj)
    plt.figure(figsize=(4.8,4.2))
    im = plt.imshow(M, vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(K), keys)
    plt.yticks(range(K), keys)
    plt.title(title)
    for i in range(K):
        for j in range(K):
            plt.text(j, i, f"{M[i,j]:.2f}", ha='center', va='center',
                     color='white' if M[i,j]<0.5 else 'black', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    print(f"🧩 Saved CKA 3×3: {save_path}")
    plt.close()


def plot_cka_grid_4x4(embeds, save_path="viz_cka_4x4.png", title="CKA: Text / Music / Motion-Action / Motion-Dance"):
    E = {
        "Text": embeds["Text"],
        "Music": embeds["Music"],
        "Motion-Action": embeds["Motion-Action"],
        "Motion-Dance": embeds["Motion-Dance"],
    }
    keys = ["Text", "Music", "Motion-Action", "Motion-Dance"]
    K = len(keys)
    M = np.zeros((K, K))
    n_common = min([E[k].shape[0] for k in keys if E[k].size > 0] + [2000])
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            if E[ki].size == 0 or E[kj].size == 0 or n_common == 0:
                M[i, j] = 0.0
            else:
                M[i, j] = linear_cka(E[ki][:n_common], E[kj][:n_common])
    plt.figure(figsize=(6,5.2))
    im = plt.imshow(M, vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(K), keys, rotation=15)
    plt.yticks(range(K), keys)
    plt.title(title)
    for i in range(K):
        for j in range(K):
            plt.text(j, i, f"{M[i,j]:.2f}", ha='center', va='center',
                     color='white' if M[i,j] < 0.5 else 'black', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    print(f"🧩 Saved CKA 4×4: {save_path}")
    plt.close()


def plot_cka_per_domain(embeds, save_prefix="viz_cka_per_domain"):
    def _plot(E, title, path):
        keys = ["Text", "Music", "Motion"]
        mats = [E["Text"], E["Music"], E["Motion"]]
        if any(m.size == 0 for m in mats):
            print(f"[CKA] skip {title}: some modality empty")
            return
        n = min(m.shape[0] for m in mats + [np.zeros((2000,))])
        M = np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                M[i,j] = linear_cka(mats[i][:n], mats[j][:n])
        plt.figure(figsize=(4.8,4.2))
        im = plt.imshow(M, vmin=0, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.xticks(range(3), keys); plt.yticks(range(3), keys)
        plt.title(title)
        for i in range(3):
            for j in range(3):
                plt.text(j, i, f"{M[i,j]:.2f}", ha='center', va='center',
                         color='white' if M[i,j]<0.5 else 'black', fontsize=10)
        plt.tight_layout(); plt.savefig(path, dpi=220); plt.close()
        print("🧩 Saved:", path)

    _plot(
        {"Text": embeds["Text"], "Music": embeds["Music"], "Motion": embeds["Motion-Action"]},
        "CKA: Text / Music / Motion-Action",
        f"{save_prefix}_action.png"
    )
    _plot(
        {"Text": embeds["Text"], "Music": embeds["Music"], "Motion": embeds["Motion-Dance"]},
        "CKA: Text / Music / Motion-Dance",
        f"{save_prefix}_dance.png"
    )


# ======== 辅助打印（Top-k 检索） ========
def export_dance2action_json(sim_fd2hml, fd_motion_names, hml_motion_names, hml_texts,
                             topk=3, out_path="inspect_dance2action.json"):
    sim = sim_fd2hml.detach().cpu().numpy()
    if sim.ndim != 2 or min(sim.shape) == 0:
        print("[export] empty or invalid sim matrix, skip export.")
        return
    K = max(1, int(topk))
    topk_idx = np.argsort(-sim, axis=1)[:, :K]
    results = []
    for i in range(sim.shape[0]):
        q_name = fd_motion_names[i] if i < len(fd_motion_names) else f"FD_{i}"
        matches = []
        for j in topk_idx[i]:
            if j >= sim.shape[1]:
                continue
            entry = {
                "action_motion": hml_motion_names[j] if j < len(hml_motion_names) else f"Action_{j}",
                "sim": float(sim[i, j]),
                "texts": hml_texts[j] if (j < len(hml_texts)) else ""
            }
            if isinstance(entry["texts"], str):
                entry["texts"] = [entry["texts"]]
            elif not isinstance(entry["texts"], (list, tuple)):
                entry["texts"] = [str(entry["texts"])]
            matches.append(entry)
        results.append({"dance_motion": q_name, "matches": matches})
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved dance→action retrieval with texts → {out_path}")

def inspect_txt2mot(sim_txt_mot, text_list, motion_names, topk=3):
    sim = sim_txt_mot.cpu().numpy()
    topk_idx = np.argsort(-sim, axis=1)[:, :topk]
    print(f"\n🔍 [Inspect] Top-{topk} motions matched for each text:")
    max_q = min(10, sim.shape[0])
    for i in range(max_q):
        txt = text_list[i] if i < len(text_list) else f"text_{i}"
        if isinstance(txt, (list, tuple)):
            txt = txt[0]
        print(f"\n📝 Text {i}: {txt}")
        for rank, j in enumerate(topk_idx[i]):
            if j >= sim.shape[1]: continue
            name = motion_names[j] if j < len(motion_names) else f"motion_{j}"
            print(f"  Top{rank+1}: Motion {j} ({name}) | Sim={sim[i, j]:.3f}")

def inspect_mus2mot(sim_mus_mot, music_names, motion_names, topk=3):
    sim = sim_mus_mot.cpu().numpy()
    topk_idx = np.argsort(-sim, axis=1)[:, :topk]
    print(f"\n🎵 [Inspect] Top-{topk} motions matched for each music sample:")
    max_q = min(10, sim.shape[0])
    for i in range(max_q):
        mus = music_names[i] if i < len(music_names) else f"music_{i}"
        print(f"\n🎶 Music {i}: {mus}")
        for rank, j in enumerate(topk_idx[i]):
            if j >= sim.shape[1]: continue
            mname = motion_names[j] if j < len(motion_names) else f"motion_{j}"
            print(f"  Top{rank+1}: Motion {j} ({mname}) | Sim={sim[i, j]:.3f}")

def inspect_dance2action(sim_fd2hml, fd_motion_names, hml_motion_names, hml_texts, topk=3):
    sim = sim_fd2hml.cpu().numpy()
    topk_idx = np.argsort(-sim, axis=1)[:, :topk]
    print(f"\n🕺→🏃 [Inspect] 用舞蹈 motion 检索动作 motion（并带出文本）Top-{topk}:")
    max_q = min(10, sim.shape[0])
    for i in range(max_q):
        q_name = fd_motion_names[i] if i < len(fd_motion_names) else f"FD_{i}"
        print(f"\nQuery Dance Motion {i}: {q_name}")
        for rank, j in enumerate(topk_idx[i]):
            if j >= sim.shape[1]: continue
            s = sim[i, j]
            act_name = hml_motion_names[j] if j < len(hml_motion_names) else f"Action_{j}"
            print(f"  Top{rank+1}: Action Motion {j} ({act_name}) | Sim={s:.3f}")
            if j < len(hml_texts):
                txt = hml_texts[j]
                if isinstance(txt, (list, tuple)):
                    txt = txt[0]
                print(f"     ↳ Text: {txt}")


# ======== 全矩阵调试 + MNN（支持 cos/csls） ========
@torch.no_grad()
def debug_txt2mot_full(diffusion: GaussianDiffusion, hml_loader, device, n_batches=5, 
                       sim_type="cos", csls_k=10, tau=0.07, out_prefix="dbg_txt2mot_full"):
    Q_txt, K_mot_s, K_mot_t = [], [], []
    it = iter(hml_loader)
    for _ in range(n_batches):
        try:
            x_hml, fnames, hd_text = next(it)
        except StopIteration:
            break
        x_hml = x_hml.to(device, non_blocking=True)

        g_txt = diffusion._text_global(diffusion.model, hd_text)
        q = F.normalize(diffusion.model.proj_txt(g_txt), dim=-1)
        Q_txt.append(q.detach().cpu())

        g_ms = diffusion._motion_global(diffusion.model, x_hml)
        ks = F.normalize(diffusion.model.proj_mot(g_ms), dim=-1)
        g_mt = diffusion._motion_global(diffusion.teacher, x_hml)
        kt = F.normalize(diffusion.teacher.proj_mot(g_mt), dim=-1)
        K_mot_s.append(ks.detach().cpu()); K_mot_t.append(kt.detach().cpu())

    if not Q_txt:
        print("[debug] no batches collected."); 
        return

    Q  = torch.cat(Q_txt,  dim=0)
    Ks = torch.cat(K_mot_s, dim=0)
    Kt = torch.cat(K_mot_t, dim=0)

    def _sim(A,B):
        return choose_sim(A, B, sim_type=sim_type, csls_k=csls_k, tau=tau).cpu().numpy()

    S_tt = _sim(Q, Ks)
    S_ts = _sim(Q, Kt)

    def _heat(S, path, title):
        vmin = np.percentile(S, 2.0); vmax = np.percentile(S, 98.0)
        plt.figure(figsize=(7.2,6))
        plt.imshow(S, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(title); plt.tight_layout()
        plt.savefig(path, dpi=200); plt.close(); print("Saved:", path)

    tag = f"{sim_type.upper()}" if sim_type!="cos" else f"cos/τ={tau}"
    _heat(S_tt, f"{out_prefix}_heat_text_s_to_mot_s.png", f"Text(s) → Motion(s), {tag}")
    _heat(S_ts, f"{out_prefix}_heat_text_s_to_mot_t.png", f"Text(s) → Motion(t), {tag}")

    def viz_sorted_by_mnn(S, save_path, title):
        Nt, Nm = S.shape
        r_top = np.argmax(S, axis=1)
        c_top = np.argmax(S, axis=0)
        mnn_pairs = [(i, r_top[i]) for i in range(Nt) if c_top[r_top[i]] == i]
        print(f"[MNN] found {len(mnn_pairs)} pairs out of {min(Nt, Nm)}")

        mnn_scores = [S[i, j] for i, j in mnn_pairs]
        order = np.argsort(-np.array(mnn_scores))
        anchors = [mnn_pairs[k] for k in order]

        used_r = set([i for i, _ in anchors]); used_c = set([j for _, j in anchors])
        rest_r = [i for i in range(Nt) if i not in used_r]
        rest_c = [j for j in range(Nm) if j not in used_c]

        row_order, col_order = [i for i, _ in anchors], [j for _, j in anchors]
        if len(rest_r):
            attach_r_scores = np.max(S[np.ix_(rest_r, col_order)], axis=1) if len(col_order) else np.max(S[rest_r], axis=1)
            row_order += [r for _, r in sorted(zip(-attach_r_scores, rest_r))]
        if len(rest_c):
            attach_c_scores = np.max(S[np.ix_(row_order, rest_c)], axis=0) if len(row_order) else np.max(S[:, rest_c], axis=0)
            col_order += [c for _, c in sorted(zip(-attach_c_scores, rest_c))]

        S_sorted = S[np.ix_(row_order, col_order)]
        vmin = np.percentile(S_sorted, 2.0); vmax = np.percentile(S_sorted, 98.0)
        plt.figure(figsize=(7.2,6))
        plt.imshow(S_sorted, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(f"{title}\nMNN pairs: {len(mnn_pairs)}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=200); plt.close()
        print("🟪 Saved MNN-sorted heatmap:", save_path)
        return len(mnn_pairs), mnn_pairs

    def mnn_metrics(S, Ks=(1,5,10)):
        Nt, Nm = S.shape
        r_top = np.argmax(S, axis=1)
        c_top = np.argmax(S, axis=0)
        mnn = np.array([int(c_top[r_top[i]] == i) for i in range(Nt)])
        has_mnn = np.where(mnn == 1)[0]
        recalls = {}
        if len(has_mnn):
            idx = has_mnn
            topk = np.argsort(-S[idx], axis=1)[:, :max(Ks)]
            true = r_top[idx][:, None]
            for K in Ks:
                hit = (topk[:, :K] == true).any(axis=1).mean()
                recalls[f"R@{K}(MNN)"] = float(hit)
        else:
            for K in Ks: recalls[f"R@{K}(MNN)"] = 0.0

        top1 = S.max(axis=1)
        mean_others = (S.sum(axis=1) - top1) / (S.shape[1]-1 + 1e-8)
        margin = top1 - mean_others
        S_shuf = S[:, np.random.permutation(Nm)]
        top1_s = S_shuf.max(axis=1)
        mean_others_s = (S_shuf.sum(axis=1) - top1_s) / (Nm-1 + 1e-8)
        margin_s = top1_s - mean_others_s
        out = {
            **recalls,
            "NN-Margin": float(margin.mean()),
            "NN-Margin(shuf)": float(margin_s.mean()),
            "MNN-count": int(len(has_mnn)),
            "MNN-ratio": float(len(has_mnn) / max(1, Nt)),
        }
        with open(f"{out_prefix}_mnn_metrics.json", "w") as f:
            json.dump(out, f, indent=2)
        print("📊 MNN metrics:", out)
        return out

    viz_sorted_by_mnn(S_tt, save_path=f"{out_prefix}_mnn_sorted_tt.png", title=f"Text(s)→Motion(s) [{tag}]")
    viz_sorted_by_mnn(S_ts, save_path=f"{out_prefix}_mnn_sorted_ts.png", title=f"Text(s)→Motion(t) [{tag}]")
    mnn_metrics(S_tt);  mnn_metrics(S_ts)


@torch.no_grad()
def debug_mus2mot_full(diffusion: GaussianDiffusion, fd_loader, device, n_batches=5, 
                       sim_type="cos", csls_k=10, tau=0.07, out_prefix="dbg_mus2mot_full"):
    Q_mus, K_mot_s, K_mot_t = [], [], []
    it = iter(fd_loader)
    for _ in range(n_batches):
        try:
            motion_fd, cond, mus_name, _ = next(it)
        except StopIteration:
            break

        motion_fd, cond = motion_fd.to(device, non_blocking=True), cond.to(device, non_blocking=True)

        g_mus = diffusion._music_global(diffusion.model, cond)
        q = F.normalize(diffusion.model.proj_mus(g_mus), dim=-1)
        Q_mus.append(q.detach().cpu())

        g_ms = diffusion._motion_global(diffusion.model, motion_fd)
        ks = F.normalize(diffusion.model.proj_mot(g_ms), dim=-1)
        g_mt = diffusion._motion_global(diffusion.teacher, motion_fd)
        kt = F.normalize(diffusion.teacher.proj_mot(g_mt), dim=-1)
        K_mot_s.append(ks.detach().cpu()); K_mot_t.append(kt.detach().cpu())

    if not Q_mus:
        print("[debug mus] no batches collected.")
        return

    Q  = torch.cat(Q_mus,  dim=0)
    Ks = torch.cat(K_mot_s, dim=0)
    Kt = torch.cat(K_mot_t, dim=0)

    def _sim(A,B):
        return choose_sim(A, B, sim_type=sim_type, csls_k=csls_k, tau=tau).cpu().numpy()

    S_ss = _sim(Q, Ks)
    S_st = _sim(Q, Kt)

    def _heat(S, path, title):
        vmin = np.percentile(S, 2.0); vmax = np.percentile(S, 98.0)
        plt.figure(figsize=(7.2,6))
        plt.imshow(S, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(title); plt.tight_layout()
        plt.savefig(path, dpi=200); plt.close(); print("Saved:", path)

    tag = f"{sim_type.upper()}" if sim_type!="cos" else f"cos/τ={tau}"
    _heat(S_ss, f"{out_prefix}_heat_music_s_to_mot_s.png", f"Music(s) → DanceMotion(s), {tag}")
    _heat(S_st, f"{out_prefix}_heat_music_s_to_mot_t.png", f"Music(s) → DanceMotion(t), {tag}")

    # MNN & metrics（同上）
    def viz_sorted_by_mnn(S, save_path, title):
        Nt, Nm = S.shape
        r_top = np.argmax(S, axis=1)
        c_top = np.argmax(S, axis=0)
        mnn_pairs = [(i, r_top[i]) for i in range(Nt) if c_top[r_top[i]] == i]
        print(f"[MNN] found {len(mnn_pairs)} pairs out of {min(Nt, Nm)}")

        mnn_scores = [S[i, j] for i, j in mnn_pairs]
        order = np.argsort(-np.array(mnn_scores))
        anchors = [mnn_pairs[k] for k in order]

        used_r = set([i for i, _ in anchors]); used_c = set([j for _, j in anchors])
        rest_r = [i for i in range(Nt) if i not in used_r]
        rest_c = [j for j in range(Nm) if j not in used_c]

        row_order, col_order = [i for i, _ in anchors], [j for _, j in anchors]
        if len(rest_r):
            attach_r_scores = np.max(S[np.ix_(rest_r, col_order)], axis=1) if len(col_order) else np.max(S[rest_r], axis=1)
            row_order += [r for _, r in sorted(zip(-attach_r_scores, rest_r))]
        if len(rest_c):
            attach_c_scores = np.max(S[np.ix_(row_order, rest_c)], axis=0) if len(row_order) else np.max(S[:, rest_c], axis=0)
            col_order += [c for _, c in sorted(zip(-attach_c_scores, rest_c))]

        S_sorted = S[np.ix_(row_order, col_order)]
        vmin = np.percentile(S_sorted, 2.0); vmax = np.percentile(S_sorted, 98.0)
        plt.figure(figsize=(7.2,6))
        plt.imshow(S_sorted, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(f"{title}\nMNN pairs: {len(mnn_pairs)}")
        plt.tight_layout()
        plt.savefig(save_path, dpi=200); plt.close()
        print("🟪 Saved MNN-sorted heatmap:", save_path)
        return len(mnn_pairs), mnn_pairs

    def mnn_metrics(S, Ks=(1,5,10)):
        Nt, Nm = S.shape
        r_top = np.argmax(S, axis=1)
        c_top = np.argmax(S, axis=0)
        mnn = np.array([int(c_top[r_top[i]] == i) for i in range(Nt)])
        has_mnn = np.where(mnn == 1)[0]
        recalls = {}
        if len(has_mnn):
            idx = has_mnn
            topk = np.argsort(-S[idx], axis=1)[:, :max(Ks)]
            true = r_top[idx][:, None]
            for K in Ks:
                hit = (topk[:, :K] == true).any(axis=1).mean()
                recalls[f"R@{K}(MNN)"] = float(hit)
        else:
            for K in Ks: recalls[f"R@{K}(MNN)"] = 0.0

        top1 = S.max(axis=1)
        mean_others = (S.sum(axis=1) - top1) / (S.shape[1]-1 + 1e-8)
        margin = top1 - mean_others
        S_shuf = S[:, np.random.permutation(Nm)]
        top1_s = S_shuf.max(axis=1)
        mean_others_s = (S_shuf.sum(axis=1) - top1_s) / (Nm-1 + 1e-8)
        margin_s = top1_s - mean_others_s
        out = {
            **recalls,
            "NN-Margin": float(margin.mean()),
            "NN-Margin(shuf)": float(margin_s.mean()),
            "MNN-count": int(len(has_mnn)),
            "MNN-ratio": float(len(has_mnn) / max(1, Nt)),
        }
        with open(f"{out_prefix}_mnn_metrics.json", "w") as f:
            json.dump(out, f, indent=2)
        print("📊 MNN metrics:", out)
        return out

    viz_sorted_by_mnn(S_ss, save_path=f"{out_prefix}_mnn_sorted_ss.png", title=f"Music(s)→DanceMotion(s) [{tag}]")
    viz_sorted_by_mnn(S_st, save_path=f"{out_prefix}_mnn_sorted_st.png", title=f"Music(s)→DanceMotion(t) [{tag}]")
    mnn_metrics(S_ss);  mnn_metrics(S_st)


# ======== 嵌入收集（用于散点/CKA） ========
@torch.no_grad()
def collect_triplet_embeddings(diffusion: GaussianDiffusion, hml_loader, fd_loader, device, max_batches=5):
    txt_embeds, act_mot_embeds, mus_embeds, dance_mot_embeds = [], [], [], []
    txt_labels, act_labels, mus_labels, dance_labels = [], [], [], []

    # HumanML3D: (text, motion)
    it_h = iter(hml_loader)
    for _ in range(max_batches):
        try:
            x_hml, fnames, hd_text = next(it_h)
        except StopIteration:
            break
        x_hml = x_hml.to(device, non_blocking=True)

        g_mot = diffusion._motion_global(diffusion.teacher, x_hml)
        k = F.normalize(diffusion.teacher.proj_mot(g_mot), dim=-1)
        act_mot_embeds.append(k.detach().cpu().numpy())
        act_labels += [f"HML:{n}" for n in fnames]

        g_txt = diffusion._text_global(diffusion.model, hd_text)
        qtxt = F.normalize(diffusion.model.proj_txt(g_txt), dim=-1)
        txt_embeds.append(qtxt.detach().cpu().numpy())
        if isinstance(hd_text, (list, tuple)):
            txt_labels += [f"TXT:{(t[0] if isinstance(t,(list,tuple)) else t)[:32]}" for t in hd_text]
        else:
            txt_labels += [f"TXT:{str(hd_text)[:32]}"] * qtxt.shape[0]

    # FineDance: (music, motion)
    it_f = iter(fd_loader)
    for _ in range(max_batches):
        try:
            motion_fd, cond, mus_name, _ = next(it_f)
        except StopIteration:
            break
        motion_fd, cond = motion_fd.to(device, non_blocking=True), cond.to(device, non_blocking=True)

        g_mus = diffusion._music_global(diffusion.model, cond)
        qmus = F.normalize(diffusion.model.proj_mus(g_mus), dim=-1)
        mus_embeds.append(qmus.detach().cpu().numpy())
        mus_labels += [f"MUS:{n}" for n in mus_name]

        g_dm = diffusion._motion_global(diffusion.teacher, motion_fd)
        kdm = F.normalize(diffusion.teacher.proj_mot(g_dm), dim=-1)
        dance_mot_embeds.append(kdm.detach().cpu().numpy())
        bs = kdm.shape[0]
        dance_labels += [f"FD:motion_{len(dance_labels)+i}" for i in range(bs)]

    def _cat_or_empty(xs):
        return np.concatenate(xs, axis=0) if len(xs) else np.zeros((0, 128))

    E_txt   = _cat_or_empty(txt_embeds)
    E_actM  = _cat_or_empty(act_mot_embeds)
    E_mus   = _cat_or_empty(mus_embeds)
    E_danM  = _cat_or_empty(dance_mot_embeds)

    embeds = {
        "Text": E_txt,
        "Music": E_mus,
        "Motion-Action": E_actM,
        "Motion-Dance": E_danM,
    }
    labels = {
        "Text": txt_labels,
        "Music": mus_labels,
        "Motion-Action": act_labels,
        "Motion-Dance": dance_labels,
    }
    return embeds, labels


# ========== 构建模型 ==========
def build_model_and_diffusion(opt, device):
    repr_dim, feature_dim, horizon = opt.nfeats, 512 + 193, opt.full_seq_len
    model = DanceDecoder(
        nfeats=repr_dim, seq_len=horizon, latent_dim=512, ff_size=1024, num_layers=8,
        num_heads=8, dropout=0.1, cond_feature_dim=feature_dim, activation=F.gelu,
        use_rotary=True, finetune=opt.finetune, contrastive=True,
    )
    smplx_fk = SMPLSkeleton(device=device) if opt.nfeats in [135, 139] \
        else SMPLX_Skeleton(device=device, batch=512000)
    diffusion = GaussianDiffusion(
        model, opt, horizon, repr_dim, smplx_model=smplx_fk, schedule="cosine",
        n_timestep=1000, predict_epsilon=False, loss_type="l2", use_p2=False,
        cond_drop_prob=0.25, guidance_weight=3, do_normalize=getattr(opt, "do_normalize", False),
        lambda_prior_preserv=1, lora_finetune=opt.finetune,
    ).to(device)
    model.eval(); diffusion.eval()
    return model, diffusion


# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser("Contrastive retrieval eval + visualizations + CKA + MNN (with CSLS / z-score / whitening options)")
    parser.add_argument("--ckpt", type=str, default="/mnt/fast/nobackup/scratch4weeks/xl01315/VS_II/Version_II/checkpoint/GC_cont_I3/weights/train-1650.pt", help="checkpoint path")
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--eval_batches", type=int, default=10)
    parser.add_argument("--split_hml", type=str, default="test", choices=["train","val","test"])
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    # 相似度
    parser.add_argument("--sim", type=str, default="csls", choices=["cos","csls"], help="similarity for retrieval")
    parser.add_argument("--csls_k", type=int, default=10, help="k for CSLS")
    # 诊断与可视化
    parser.add_argument("--diag", action="store_true", help="print embedding variance & pairwise cosine stats")
    parser.add_argument("--tau", type=float, default=0.07, help="temperature for debug viz if sim=cos")
    parser.add_argument("--debug_sim", type=str, default="cos", choices=["cos","csls"], help="similarity in debug full-matrix")
    # 标准化/白化
    parser.add_argument("--music_stats_npz", type=str, default="", help="npz with mean/std for wav2clip(512) & stft(193): keys {mean_w2c,std_w2c,mean_stft,std_stft}")
    parser.add_argument("--whiten_mot_npz", type=str, default="", help="npz with 'mean','std' for motion projection whitening")
    args = parser.parse_args()

    # 固定随机种子
    opt = FineDance_parse_train_opt()
    opt.contrastive, opt.finetune, opt.batch_size, opt.eval_batches = True, args.finetune, args.batch_size, args.eval_batches
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 构建/加载
    student, diffusion = build_model_and_diffusion(opt, device)
    load_ckpt_to_student_teacher(diffusion, args.ckpt)
    student.eval(); diffusion.teacher.eval()

    # 数据
    hml_ds = HumanML3D(args=opt, split=args.split_hml)
    fd_ds  = FineDanceTestLoader(opt=opt)
    hml_loader = DataLoader(hml_ds, batch_size=opt.batch_size, shuffle=True,
                            num_workers=2, pin_memory=(device.type=='cuda'), drop_last=True, collate_fn=collate_skip_none)
    fd_loader  = DataLoader(fd_ds,  batch_size=opt.batch_size, shuffle=True,
                            num_workers=2, pin_memory=(device.type=='cuda'), drop_last=True)

    # 载入可选统计
    music_stats = load_music_stats(args.music_stats_npz) if args.music_stats_npz else None
    whiten_mot  = load_whiten_npz(args.whiten_mot_npz)   if args.whiten_mot_npz  else None
    if music_stats:
        print(f"[music_norm] Enabled with stats: {args.music_stats_npz}")
    if whiten_mot:
        print(f"[whiten_mot] Enabled with stats: {args.whiten_mot_npz}")

    # ===== TXT↔MOT =====
    print("\n[Eval] TXT↔MOT retrieval ...")
    txt_stats, txt_stats_shuf, sim_txt_mot, text_list, motion_names = eval_txt_mot(
        diffusion, hml_loader, device, n_batches=opt.eval_batches,
        sim_type=args.sim, csls_k=args.csls_k, diag=args.diag, whiten_mot=whiten_mot
    )
    print("[TXT→MOT]    " + "  ".join([f"{k}={v:.3f}" for k,v in txt_stats.items()]))
    print("[TXT→MOT]*S  " + "  ".join([f"{k}={v:.3f}" for k,v in txt_stats_shuf.items()]))
    inspect_txt2mot(sim_txt_mot, text_list, motion_names, topk=3)

    # ===== MUS↔MOT =====
    print("\n[Eval] MUS↔MOT retrieval ...")
    mus_stats, mus_stats_shuf, sim_mus_mot, music_names, mot_names = eval_mus_mot(
        diffusion, fd_loader, device, n_batches=opt.eval_batches,
        sim_type=args.sim, csls_k=args.csls_k, diag=args.diag, music_stats=music_stats, whiten_mot=whiten_mot
    )
    print("[MUS→MOT]    " + "  ".join([f"{k}={v:.3f}" for k,v in mus_stats.items()]))
    print("[MUS→MOT]*S  " + "  ".join([f"{k}={v:.3f}" for k,v in mus_stats_shuf.items()]))
    inspect_mus2mot(sim_mus_mot, music_names, mot_names, topk=3)

    # ===== DANCE(MOT) → ACTION(MOT) =====
    print("\n[Eval] Dance(MOT) → Action(MOT) retrieval ...")
    mot_stats, mot_stats_shuf, sim_fd2hml, fd_names, hml_names, hml_texts = eval_dance2action_mot(
        diffusion, fd_loader, hml_loader, device, n_batches=opt.eval_batches,
        sim_type=args.sim, csls_k=args.csls_k, diag=args.diag, whiten_mot=whiten_mot
    )
    print("[DANCE→ACTION]    " + "  ".join([f"{k}={v:.3f}" for k,v in mot_stats.items()]))
    print("[DANCE→ACTION]*S  " + "  ".join([f"{k}={v:.3f}" for k,v in mot_stats_shuf.items()]))
    inspect_dance2action(sim_fd2hml, fd_names, hml_names, hml_texts, topk=3)
    export_dance2action_json(sim_fd2hml, fd_names, hml_names, hml_texts, topk=3, out_path="inspect_dance2action.json")

    # ===== 可视化：三模态/两域对齐 =====
    print("\n[Viz] Building triplet alignment visuals ...")
    embeds, labels = collect_triplet_embeddings(diffusion, hml_loader, fd_loader, device, max_batches=opt.eval_batches)

    # 1) UMAP/PCA 散点
    emb2d = reduce_2d(embeds, method="auto", random_state=42)
    plot_triplet_scatter(emb2d, save_path="viz_triplet_scatter.png",
                         title="Triplet Alignment (Text / Music / Motion-HML / Motion-FD)")

    # 2) 相似度热力图（排序后的近对角块）
    if embeds["Text"].size and embeds["Motion-Action"].size:
        T = embeds["Text"]; MA = embeds["Motion-Action"]
        S_tm = T @ MA.T
        make_sorted_heatmap(S_tm, labels["Text"], labels["Motion-Action"],
                            save_path="viz_heatmap_text2action.png",
                            title="Similarity Heatmap (Text → Motion-Action, sorted)")
    if embeds["Music"].size and embeds["Motion-Dance"].size:
        U = embeds["Music"]; MD = embeds["Motion-Dance"]
        S_um = U @ MD.T
        make_sorted_heatmap(S_um, labels["Music"], labels["Motion-Dance"],
                            save_path="viz_heatmap_music2dance.png",
                            title="Similarity Heatmap (Music → Motion-Dance, sorted)")

    # 3) CKA：3×3（合并 Motion）、4×4（区分两域）、逐域 3×3
    plot_cka_grid(embeds, save_path="viz_cka_3x3.png", title="CKA across Text / Music / Motion(merged)")
    plot_cka_grid_4x4(embeds, save_path="viz_cka_4x4.png", title="CKA: Text / Music / Motion-Action / Motion-Dance")
    plot_cka_per_domain(embeds, save_prefix="viz_cka_per_domain")

    # ===== 全矩阵调试 + MNN（支持 cos/csls） =====
    debug_txt2mot_full(diffusion, hml_loader, device, n_batches=opt.eval_batches,
                       sim_type=args.debug_sim, csls_k=args.csls_k, tau=args.tau)
    debug_mus2mot_full(diffusion, fd_loader, device, n_batches=opt.eval_batches,
                       sim_type=args.debug_sim, csls_k=args.csls_k, tau=args.tau)

if __name__ == "__main__":
    main()
