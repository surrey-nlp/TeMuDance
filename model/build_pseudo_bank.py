"""Build the bidirectional Motion Bank or inspect a match with the lookup subcommand."""
if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["lookup"]:
        from dance_pipeline.training.lookup import main
        sys.argv.pop(1)
        main()
        raise SystemExit
    if not any(flag in sys.argv[1:] for flag in ("--legacy", "--finetune", "--contrastive")):
        from dance_pipeline.training.motion_bank import main
        main()
        raise SystemExit
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")

# Original checkpoint and cache interface for existing training scripts.
import os
import random
import multiprocessing
from typing import Any, Optional, Tuple, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

# ===== 你的工程内模块 =====
from args import FineDance_parse_train_opt
from model.model import DanceDecoder
from model.diffusion import GaussianDiffusion
from vis import SMPLSkeleton, SMPLX_Skeleton
from dataset.humanml3d_dataset import HumanML3D
from dataset.FineDance_dataset import FineDance_Smpl


# ===================== 全局配置 =====================
CKPT_PATH = "/mnt/fast/nobackup/scratch4weeks/xl01315/VS_II/Version_II/checkpoint/GC_cont_I3/weights/train-1650.pt"
SAVE_PATH = "/mnt/fast/nobackup/scratch4weeks/xl01315/VS_II/Version_II/checkpoint/pseudo_env_cache.pt"
# 抽样导出目录（与 SAVE_PATH 同目录下新建一个文件夹）
SAMPLE_DIR = os.path.splitext(SAVE_PATH)[0] + "_samples"
HML_SPLIT = "train"          # "train" / "val" / "test"
BATCH_SIZE = 12
MAX_BATCHES_HML = None       # None 扫完整；整数用于子集调试
MAX_BATCHES_FD  = None

# 相似度设置（与 contrastive_eval 保持一致）
SIM_TYPE = "csls"            # "csls" 或 "cos"
CSLS_K   = 10
THRESH_SIM = 0.01            # 过滤阈值（CSLS 下取 0.01 合理）
N_RANDOM_EXPORT = 100        # 随机导出数量上限

# DataLoader 工人
NUM_WORKERS_MAX = 8

# 小护栏：TF32 / cuDNN
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ================= 工具函数 =================
def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    return default_collate(batch) if batch else None

@torch.no_grad()
def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)

def _unwrap_diffusion(diffusion: torch.nn.Module):
    d = diffusion.module if hasattr(diffusion, "module") else diffusion
    model = d.model if hasattr(d, "model") else d
    teacher = d.teacher if hasattr(d, "teacher") else model
    return d, model, teacher


# ================= 模型/权重 =================
def build_model_and_diffusion(opt, device) -> GaussianDiffusion:
    """构建 DanceDecoder + GaussianDiffusion（仅用到 motion encoder/proj）"""
    repr_dim   = opt.nfeats
    feature_dim = 512 + 193
    horizon    = opt.full_seq_len

    model = DanceDecoder(
        nfeats=repr_dim, seq_len=horizon, latent_dim=512, ff_size=1024, num_layers=8,
        num_heads=8, dropout=0.1, cond_feature_dim=feature_dim, activation=torch.nn.GELU(),
        use_rotary=True, finetune=getattr(opt, "finetune", False), contrastive=True
    ).to(device)

    if opt.nfeats in (135, 139):
        smplx_fk = SMPLSkeleton(device=device)
    else:
        smplx_fk = SMPLX_Skeleton(device=device, batch=512000)

    diffusion = GaussianDiffusion(
        model, opt, horizon, repr_dim, smplx_model=smplx_fk, schedule="cosine",
        n_timestep=1000, predict_epsilon=False, loss_type="l2", use_p2=False,
        cond_drop_prob=0.25, guidance_weight=2.5, do_normalize=getattr(opt, "do_normalize", False),
        lambda_prior_preserv=1, lora_finetune=getattr(opt, "finetune", False),
    ).to(device)

    diffusion.eval()
    if hasattr(diffusion, "teacher"): diffusion.teacher.eval()
    if hasattr(diffusion, "model"):   diffusion.model.eval()
    return diffusion


def restore_from_checkpoint(
    diffusion: GaussianDiffusion,
    checkpoint_path: str,
    clamp_logit_scale: bool = True,
) -> Optional[int]:
    """恢复 student(raw) / teacher(ema) / master_model（若存在）"""
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        print(f"[load] checkpoint not found, skip: {checkpoint_path}")
        return None

    try:
        resume_num = int(os.path.basename(checkpoint_path).split("-")[1].split(".")[0])
    except Exception:
        resume_num = None

    ckpt = torch.load(checkpoint_path, map_location="cpu")

    def _has_module_prefix(sd): 
        return any(k.startswith("module.") for k in sd.keys())

    def _strip_prefixes(sd, prefixes=("module.", "teacher.", "master_model.")):
        if sd is None:
            return None
        out = {}
        for k, v in sd.items():
            for p in prefixes:
                if k.startswith(p):
                    k = k[len(p):]
            out[k] = v
        return out

    def _align_prefix_to_target(sd, target_module):
        if sd is None:
            return None
        sd = _strip_prefixes(sd)
        tkeys = list(target_module.state_dict().keys())
        if not tkeys:
            return sd
        tgt_has_module = tkeys[0].startswith("module.")
        src_has_module = _has_module_prefix(sd)
        if tgt_has_module and not src_has_module:
            return {f"module.{k}": v for k, v in sd.items()}
        if (not tgt_has_module) and src_has_module:
            return {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
        return sd

    raw_sd = ckpt.get("raw_state_dict")
    ema_sd = ckpt.get("ema_state_dict")
    merged = ckpt.get("model_state_dict")

    if raw_sd is None and merged is not None:
        raw_sd = merged
    if raw_sd is None and ema_sd is None and isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        raw_sd = ckpt

    base_sd_student = raw_sd if raw_sd is not None else (ema_sd if ema_sd is not None else merged)
    base_sd_student = _align_prefix_to_target(base_sd_student, diffusion.model)
    diffusion.model.load_state_dict(base_sd_student or {}, strict=False)

    if hasattr(diffusion, "teacher") and isinstance(diffusion.teacher, torch.nn.Module):
        base_sd_teacher = ema_sd if ema_sd is not None else base_sd_student
        base_sd_teacher = _align_prefix_to_target(base_sd_teacher, diffusion.teacher)
        diffusion.teacher.load_state_dict(base_sd_teacher or {}, strict=False)
        diffusion.teacher.eval()
        for p in diffusion.teacher.parameters():
            p.requires_grad_(False)

    if hasattr(diffusion, "master_model") and isinstance(diffusion.master_model, torch.nn.Module):
        mm_sd = ema_sd if ema_sd is not None else base_sd_student
        mm_sd = _align_prefix_to_target(mm_sd, diffusion.master_model)
        diffusion.master_model.load_state_dict(mm_sd or {}, strict=False)

    if clamp_logit_scale:
        for name in ("logit_scale_txt", "logit_scale_mus", "logit_scale_mot"):
            p = getattr(diffusion.model, name, None)
            if isinstance(p, torch.nn.Parameter):
                with torch.no_grad():
                    p.data = p.data.float().clamp(min=-10.0, max=10.0)

    print("[load] checkpoint restored (student/raw, teacher/ema, master synced).")
    return resume_num


# ================= 数据集/加载器 =================
def build_dataloaders(opt, device) -> Tuple[DataLoader, DataLoader]:
    num_cpus = multiprocessing.cpu_count()
    num_workers = min(int(num_cpus * 0.5), NUM_WORKERS_MAX)

    hml_set = HumanML3D(args=opt, split=HML_SPLIT)
    hml_loader = DataLoader(
        hml_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(device.type == "cuda"), drop_last=False,
        collate_fn=collate_skip_none
    )

    fd_set = FineDance_Smpl(args=opt, istrain=True)
    fd_loader = DataLoader(
        fd_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(device.type == "cuda"), drop_last=False
    )

    print("Dataloaders initialized.")
    return hml_loader, fd_loader


# ================= 迭代器（包含 HML 文本、FD cond/text_raw） =================
@torch.no_grad()
def _iter_hml(hml_loader: DataLoader, device):
    # HumanML3D: (x_hml, fnames, hd_text)
    for batch in hml_loader:
        if batch is None:
            continue
        x_hml, fnames, hd_text = batch
        yield x_hml.to(device, non_blocking=True), list(fnames), list(hd_text)

@torch.no_grad()
def _iter_fd(fd_loader: DataLoader, device):
    # FineDance: (motion_fd, cond, mus_name, fd_text, text_raw)
    for batch in fd_loader:
        if batch is None:
            continue
        motion_fd, cond, mus_name, *rest = batch
        text_raw = rest[-1] if len(rest) >= 1 else None
        yield motion_fd.to(device, non_blocking=True), cond, list(mus_name), text_raw


# ================= 嵌入提取（含文本/条件抓取） =================
@torch.no_grad()
def _collect_hml_motion_embeds_and_texts(
    diffusion: GaussianDiffusion, hml_loader: DataLoader, device, max_batches=None
):
    d, _, teacher = _unwrap_diffusion(diffusion)
    teacher.eval()

    names: List[str] = []
    texts: List[str] = []
    feats: List[torch.Tensor] = []
    n = 0
    for mot, fnames, hd_text in tqdm(_iter_hml(hml_loader, device), desc="Embed HML motions + texts"):
        with torch.autocast(device_type="cuda", enabled=False):
            tok = d._motion_global(teacher, mot)     # [B, D]
            z   = _l2norm(teacher.proj_mot(tok))     # [B, D]
        feats.append(z.detach().cpu().to(torch.float32))
        names.extend(fnames)
        for t in hd_text:
            if isinstance(t, (list, tuple)) and len(t) > 0:
                texts.append(str(t[0]))
            else:
                texts.append(str(t))
        n += 1
        if (max_batches is not None) and (n >= max_batches):
            break

    if len(feats) == 0:
        return names, torch.empty(0, 128, dtype=torch.float32), texts
    return names, torch.cat(feats, dim=0), texts


@torch.no_grad()
def _collect_fd_motion_embeds_feats_text(
    diffusion: GaussianDiffusion, fd_loader: DataLoader, device, max_batches=None
):
    d, _, teacher = _unwrap_diffusion(diffusion)
    teacher.eval()

    names: List[str] = []
    feats: List[torch.Tensor] = []
    music_feats_list: List[torch.Tensor] = []
    text_raw_list: List[Any] = []

    n = 0
    for mot, cond, mus_name, text_raw in tqdm(_iter_fd(fd_loader, device), desc="Embed FD motions + grab cond/text_raw"):
        with torch.autocast(device_type="cuda", enabled=False):
            tok = d._motion_global(teacher, mot)     # [B, D]
            z   = _l2norm(teacher.proj_mot(tok))     # [B, D]
        feats.append(z.detach().cpu().to(torch.float32))
        names.extend(mus_name)

        # cond 拆 batch 存每条
        if isinstance(cond, torch.Tensor):
            cond_cpu = cond.detach().cpu().to(torch.float32)
            for i in range(cond_cpu.size(0)):
                music_feats_list.append(cond_cpu[i])
        else:
            try:
                arr = torch.as_tensor(cond, dtype=torch.float32)
                for i in range(arr.size(0)):
                    music_feats_list.append(arr[i])
            except Exception:
                music_feats_list += [None] * z.size(0)

        if isinstance(text_raw, (list, tuple)):
            text_raw_list.extend(list(text_raw))
        else:
            text_raw_list += [text_raw for _ in range(z.size(0))]

        n += 1
        if (max_batches is not None) and (n >= max_batches):
            break

    if len(feats) == 0:
        return names, torch.empty(0, 128, dtype=torch.float32), [], []
    # 若 text_raw 数量和 names 不一致，做对齐（填空串）
    if len(text_raw_list) < len(names):
        text_raw_list += [""] * (len(names) - len(text_raw_list))
    return names, torch.cat(feats, dim=0), music_feats_list, text_raw_list


# ================== 相似度（Cos / CSLS，流式） ==================
@torch.no_grad()
def _compute_csls_rk_means(query: torch.Tensor, base: torch.Tensor, device, k: int = 10,
                           q_chunk=4096, b_chunk=32768):
    """
    流式计算 CSLS 的 r_k(Q) 与 r_k(K)（两侧 top-k 均值）。
    query/base: [Nq, D]/[Nb, D] —— CPU float32、已 L2 归一化
    返回：r_q [Nq]、r_k [Nb]
    """
    use_gpu = (device.type == "cuda")
    Nq, Nb = query.shape[0], base.shape[0]
    q_topk = torch.full((Nq, k), -1e9, dtype=torch.float32)
    b_topk = torch.full((Nb, k), -1e9, dtype=torch.float32)

    for qs in range(0, Nq, q_chunk):
        qe = min(qs + q_chunk, Nq)
        q = query[qs:qe]
        if use_gpu: q = q.to(device, non_blocking=True)

        q_local = torch.full((qe - qs, k), -1e9, device=q.device if use_gpu else torch.device("cpu"))
        for bs in range(0, Nb, b_chunk):
            be = min(bs + b_chunk, Nb)
            kbase = base[bs:be]
            if use_gpu: kbase = kbase.to(device, non_blocking=True)

            S = q @ kbase.t()  # [q_chunk, b_chunk]

            # —— 更新 query 侧 top-k
            vals_q = torch.topk(S, k=min(k, S.size(1)), dim=1).values  # [q_chunk, k]
            if q_local.size(1) != vals_q.size(1):
                pad = k - vals_q.size(1)
                vals_q = torch.cat([vals_q, torch.full((vals_q.size(0), pad), -1e9, device=vals_q.device)], dim=1)
            merged = torch.cat([q_local, vals_q], dim=1)
            q_local = torch.topk(merged, k=k, dim=1).values

            # —— 更新 base 侧 top-k（按列）
            vals_b = torch.topk(S, k=min(k, S.size(0)), dim=0).values  # [k, b_chunk]
            cur_b = b_topk[bs:be].to(vals_b.device)
            if cur_b.size(1) != vals_b.size(0):
                pad = k - vals_b.size(0)
                if pad > 0:
                    vals_b = torch.cat([vals_b, torch.full((pad, vals_b.size(1)), -1e9, device=vals_b.device)], dim=0)
            merged_b = torch.cat([cur_b.t(), vals_b], dim=0)   # [(k+k'), b_chunk]
            new_b = torch.topk(merged_b, k=k, dim=0).values.t()  # [b_chunk, k]
            b_topk[bs:be] = new_b.detach().cpu()

        if use_gpu:
            q_local = q_local.float().cpu()
        merged_q_global = torch.cat([q_topk[qs:qe], q_local], dim=1)
        q_topk[qs:qe] = torch.topk(merged_q_global, k=k, dim=1).values

    r_q = q_topk.mean(dim=1)   # [Nq]
    r_k = b_topk.mean(dim=1)   # [Nb]
    return r_q, r_k


@torch.no_grad()
def _top1_nn_streaming(query: torch.Tensor, base: torch.Tensor, device,
                       sim_type: str = "csls", csls_k: int = 10,
                       q_chunk=4096, b_chunk=32768):
    """
    计算单向 Top-1 最近邻（支持 'cos' 或 'csls'）。
    输入需为 CPU float32、已 L2 归一化。
    返回：best_idx [Nq]、best_sim [Nq]
    """
    use_gpu = (device.type == "cuda")
    Nq, Nb = query.shape[0], base.shape[0]
    best_sim = torch.full((Nq,), -1e9, dtype=torch.float32)
    best_idx = torch.full((Nq,), -1,   dtype=torch.long)

    # 预备 L2
    query = _l2norm(query)
    base  = _l2norm(base)

    if sim_type == "csls":
        r_q, r_k = _compute_csls_rk_means(query, base, device, k=csls_k,
                                          q_chunk=q_chunk, b_chunk=b_chunk)

    for qs in range(0, Nq, q_chunk):
        qe = min(qs + q_chunk, Nq)
        q = query[qs:qe]
        if use_gpu: q = q.to(device, non_blocking=True)

        local_sim = torch.full((qe - qs,), -1e9, device=q.device if use_gpu else torch.device("cpu"))
        local_idx = torch.full((qe - qs,), -1,   dtype=torch.long, device=q.device if use_gpu else torch.device("cpu"))

        for bs in range(0, Nb, b_chunk):
            be = min(bs + b_chunk, Nb)
            kbase = base[bs:be]
            if use_gpu: kbase = kbase.to(device, non_blocking=True)

            S = q @ kbase.t()  # [q_chunk, b_chunk]
            if sim_type == "csls":
                rq = r_q[qs:qe].to(S.device).view(-1, 1)
                rk = r_k[bs:be].to(S.device).view(1, -1)
                S = 2 * S - rq - rk

            vals, idx = S.max(dim=1)
            mask = vals > local_sim
            local_sim[mask] = vals[mask]
            local_idx[mask] = idx[mask] + bs

        if use_gpu:
            local_sim = local_sim.float().cpu()
            local_idx = local_idx.long().cpu()

        best_sim[qs:qe] = local_sim
        best_idx[qs:qe] = local_idx

    return best_idx, best_sim


# ================= 构建两向 Top-1 + 文本/条件缓存 =================
@torch.no_grad()
def build_motion2motion_top1(
    diffusion: GaussianDiffusion,
    hml_loader: DataLoader,
    fd_loader: DataLoader,
    device,
    save_path: str,
    max_batches_hml=None,
    max_batches_fd=None,
):
    # 1) 提取嵌入 + HML 文本 + FD 条件/文本
    hml_names, hml_emb, hml_texts = _collect_hml_motion_embeds_and_texts(
        diffusion, hml_loader, device, max_batches_hml
    )
    fd_names,  fd_emb, fd_music_feats_list, fd_text_raw_list = _collect_fd_motion_embeds_feats_text(
        diffusion, fd_loader,  device, max_batches_fd
    )

    print(f"[emb] HML: {hml_emb.shape} names={len(hml_names)} texts={len(hml_texts)}")
    print(f"[emb] FD : {fd_emb.shape} names={len(fd_names)} music_feats={len(fd_music_feats_list)} text_raw={len(fd_text_raw_list)}")
    if hml_emb.numel() == 0 or fd_emb.numel() == 0:
        raise RuntimeError("No embeddings collected. Check loaders / max_batches.")

    # 2) 两向 Top-1（SIM_TYPE: 'csls' 或 'cos'）
    fd_to_hml_index, fd_to_hml_sim = _top1_nn_streaming(
        fd_emb, hml_emb, device, sim_type=SIM_TYPE, csls_k=CSLS_K
    )  # dance → action
    hml_to_fd_index, hml_to_fd_sim = _top1_nn_streaming(
        hml_emb, fd_emb, device, sim_type=SIM_TYPE, csls_k=CSLS_K
    )  # action → dance

    # —— 打印一些统计辅助确认分布
    def _stat(name, s: torch.Tensor):
        s = s.view(-1)
        q = torch.quantile(s, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))
        print(f"[stats] {name}: min={q[0]:.3f} p10={q[1]:.3f} med={q[2]:.3f} p90={q[3]:.3f} max={q[4]:.3f} mean={s.mean():.3f}")
    _stat("FD→HML", fd_to_hml_sim)
    _stat("HML→FD", hml_to_fd_sim)


    # 3) 组织配对（保留旧的 pairs = FD→HML），并把 FD 的 music_feats / text_raw 存进去
    pairs_fd2hml = []
    for i_fd, j_h in enumerate(fd_to_hml_index.tolist()):
        sim = float(fd_to_hml_sim[i_fd].item())
        entry = {
            "fd_name":     fd_names[i_fd],
            "hml_name":    hml_names[j_h],
            "hml_index":   int(j_h),
            "sim":         sim,
            "hml_text":    hml_texts[j_h] if j_h < len(hml_texts) else "",
            "music_feats": fd_music_feats_list[i_fd] if i_fd < len(fd_music_feats_list) else None,
            "text_raw":    fd_text_raw_list[i_fd]    if i_fd < len(fd_text_raw_list)    else None,
        }
        pairs_fd2hml.append(entry)

    # 4) 反向（HML → FD）：附带 FD 的 music_feats / text_raw
    pairs_hml2fd = []
    for i_h, j_f in enumerate(hml_to_fd_index.tolist()):
        sim = float(hml_to_fd_sim[i_h].item())
        entry = {
            "hml_name":    hml_names[i_h],
            "fd_name":     fd_names[j_f],
            "fd_index":    int(j_f),
            "sim":         sim,
            "music_feats": fd_music_feats_list[j_f] if j_f < len(fd_music_feats_list) else None,
            "text_raw":    fd_text_raw_list[j_f]    if j_f < len(fd_text_raw_list)    else None,
            "hml_text":    hml_texts[i_h] if i_h < len(hml_texts) else "",
        }
        pairs_hml2fd.append(entry)

    # 5) 文本映射（name → text）
    hml_text_map = { str(hml_names[i]): str(hml_texts[i]) for i in range(min(len(hml_names), len(hml_texts))) }

    # 6) 落盘（兼容旧键 + 新键）
    out = {
        # 名录
        "fd_names": fd_names,
        "hml_names": hml_names,

        # 旧键（FD→HML）
        "pairs": pairs_fd2hml,                 # 兼容旧训练脚本（如有用到）
        "pairs_fd2hml": pairs_fd2hml,
        "fd_to_hml_index": fd_to_hml_index,    # LongTensor [N_fd]
        "fd_to_hml_sim":   fd_to_hml_sim,      # FloatTensor [N_fd]

        # 新键（HML→FD）
        "pairs_hml2fd": pairs_hml2fd,
        "hml_to_fd_index": hml_to_fd_index,    # LongTensor [N_hml]
        "hml_to_fd_sim":   hml_to_fd_sim,      # FloatTensor [N_hml]

        # 文本与附件
        "hml_texts": hml_texts,                # List[str]（与 hml_names 对齐）
        "hml_text_map": hml_text_map,          # name → text

        # 便于后续 name 查附件（可选）
        "fd_text_raw_map":   {fd_names[i]: (fd_text_raw_list[i] if i < len(fd_text_raw_list) else "") for i in range(len(fd_names))},
        # "fd_music_feats_map": {fd_names[i]: fd_music_feats_list[i] for i in range(len(fd_names))},  # 大对象可按需启用

        # 元信息
        "meta": {
            "version": "fd_hml_top1_v4_csls_export",
            "hml_split": HML_SPLIT,
            "sim_type": SIM_TYPE,
            "csls_k": CSLS_K,
        },
    }
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(out, save_path)
    print(f"✅ Saved FD↔HML Top-1 maps → {save_path} | FD={len(fd_names)} | HML={len(hml_names)} | HML texts={len(hml_texts)}")

    # 7) —— 新增：随机导出 100 组（dance→action）pair（CSLS > 0.01）原始 motion + 清单
    export_random_pairs(
        hml_loader=hml_loader,
        fd_loader=fd_loader,
        device=device,
        pairs_fd2hml=pairs_fd2hml,
        thresh=THRESH_SIM,
        out_dir=SAMPLE_DIR,
        n_max=N_RANDOM_EXPORT
    )

    return out


# ================ 随机抽样 + 导出原始 motion (.npy) =================
@torch.no_grad()
def export_random_pairs(
    hml_loader: DataLoader,
    fd_loader: DataLoader,
    device: torch.device,
    pairs_fd2hml: List[Dict[str, Any]],
    thresh: float,
    out_dir: str,
    n_max: int = 100,
    seed: int = 42,
):
    """
    从 FD→HML 的配对中，随机抽取最多 n_max 对，要求 sim >= thresh，
    二次遍历 DataLoader（不做任何投影/归一化）直接保存“原始输入的 motion”（float32，.npy），
    并生成清单 sampled_pairs.tsv
    """
    # 过滤 + 随机抽样
    cand = [p for p in pairs_fd2hml if float(p["sim"]) >= float(thresh)]
    total = len(cand)
    if total == 0:
        print(f"[export] No FD→HML pairs satisfy sim >= {thresh}. Skip export.")
        return

    random.seed(seed)
    if total > n_max:
        cand = random.sample(cand, n_max)
    print(f"[export] Randomly selected {len(cand)} / {total} pairs with sim >= {thresh}")

    # 需要抓取原始 motion 的名字集合
    need_fd = set(p["fd_name"]  for p in cand)
    need_hm = set(p["hml_name"] for p in cand)

    # 二次遍历：收集 name → raw_motion (不做任何处理)
    fd_raw: Dict[str, np.ndarray] = {}
    hm_raw: Dict[str, np.ndarray] = {}

    # —— 抓 FD 原始 motion
    for batch in tqdm(fd_loader, desc="[export] collect FD raw"):
        mot, _, mus_name, *rest = batch
        mot = mot.detach().cpu().to(torch.float32).numpy()  # [B, T, D]（原始输入格式）
        for i, nm in enumerate(mus_name):
            if nm in need_fd and nm not in fd_raw:
                fd_raw[nm] = mot[i]

        if len(fd_raw) == len(need_fd):
            break

    # —— 抓 HML 原始 motion
    for batch in tqdm(hml_loader, desc="[export] collect HML raw"):
        mot, fnames, _ = batch
        mot = mot.detach().cpu().to(torch.float32).numpy()
        for i, nm in enumerate(fnames):
            if nm in need_hm and nm not in hm_raw:
                hm_raw[nm] = mot[i]

        if len(hm_raw) == len(need_hm):
            break

    # 落盘
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, "sampled_pairs.tsv")
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("idx\tfd_name\thml_name\tsim\taction_text\tfd_npy\thml_npy\n")
        for idx, p in enumerate(cand):
            fd_name  = p["fd_name"]
            hml_name = p["hml_name"]
            sim      = float(p["sim"])
            text     = str(p.get("hml_text", ""))

            fd_arr = fd_raw.get(fd_name, None)
            hm_arr = hm_raw.get(hml_name, None)

            # 保存 .npy（如果缺失就跳过这一对）
            if fd_arr is None or hm_arr is None:
                print(f"[export][warn] raw motion missing: fd='{fd_name}' found={fd_arr is not None}, hml='{hml_name}' found={hm_arr is not None}. Skip.")
                continue

            # 统一文件名
            fd_npy  = f"{idx:03d}__FD__{fd_name}.npy"
            hml_npy = f"{idx:03d}__HML__{hml_name}.npy"
            np.save(os.path.join(out_dir, fd_npy),  fd_arr.astype(np.float32))
            np.save(os.path.join(out_dir, hml_npy), hm_arr.astype(np.float32))

            # 写清单
            # 注意：TSV 中不转义 tab/newline；若 text 可能含制表符，可替换之
            safe_text = text.replace("\t", " ").replace("\n", " ")
            f.write(f"{idx}\t{fd_name}\t{hml_name}\t{sim:.6f}\t{safe_text}\t{fd_npy}\t{hml_npy}\n")

    print(f"📦 Exported raw motions & manifest to: {out_dir}")
    print(f"   └─ sampled_pairs.tsv (共 {len(cand)} 行，已过滤缺失样本)")


# ================= 主流程 =================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 固定随机种子，便于复现实验
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)

    # 解析/构造 opt（无需命令行参数）
    opt = FineDance_parse_train_opt()
    opt.contrastive = True
    opt.finetune = getattr(opt, "finetune", False)
    opt.batch_size = BATCH_SIZE

    # 模型 + Diffusion
    diffusion = build_model_and_diffusion(opt, device)
    _ = restore_from_checkpoint(diffusion, CKPT_PATH)

    # DataLoaders
    hml_loader, fd_loader = build_dataloaders(opt, device)

    # 构建两向最近邻配对 + 文本/附件缓存 + 随机导出样本
    build_motion2motion_top1(
        diffusion=diffusion,
        hml_loader=hml_loader,
        fd_loader=fd_loader,
        device=device,
        save_path=SAVE_PATH,
        max_batches_hml=MAX_BATCHES_HML,
        max_batches_fd=MAX_BATCHES_FD,
    )

    print("Done.")


if __name__ == "__main__":
    main()
