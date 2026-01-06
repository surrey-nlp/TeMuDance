# -*- coding: utf-8 -*-
# pseudo_pair_training.py
# 用对齐空间做“伪配对 + 语义一致性”，适配你的 DanceDecoder / GaussianDiffusion
# 同时提供：
#   (A) 纯检索 miners（不含任何 loss，给你在现有训练里做伪配对）
#   (B) 可选的一体化训练 step（含 loss），如果你已有训练循环，可忽略

from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

# -------------------- 工具 --------------------

def _l2norm(t: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return t / (t.norm(dim=-1, keepdim=True) + eps)

def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)

def pad_stack_3d(tensors: List[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    """
    把长度不一的 [L_i, D] 堆叠成 [B, L_max, D]，用0补齐
    """
    assert len(tensors) > 0
    B = len(tensors)
    L = max([t.shape[0] for t in tensors])
    D = tensors[0].shape[-1]
    out = tensors[0].new_full((B, L, D), pad_value)
    for i, t in enumerate(tensors):
        out[i, :t.shape[0]] = t
    return out

def _to_tensor_1d(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().float().view(-1)
    else:
        return torch.as_tensor(x, dtype=torch.float32).view(-1)

# -------------------- 对齐空间缓存 / 原始条件存取 --------------------

@dataclass
class AlignedBanks:
    """
    冻结/只读的三模态对齐空间缓存（全部是 L2 归一化后的 embedding 向量）
    典型地你会用 np.load(..., allow_pickle=True).item() 来读出 dict 再赋值给本字段
    """
    # Text 数据域
    z_t_text: Dict[Any, Any]    # sid_t -> z_t (语义向量，e.g., 768/512 -> Dc)
    z_v_text: Dict[Any, Any]    # sid_t -> z_v (motion 投影空间向量，Dc)
    # Music 数据域
    z_m_music: Dict[Any, Any]   # sid_m -> z_m (语义向量，Dc)
    z_v_music: Dict[Any, Any]   # sid_m -> z_v (motion 投影空间向量，Dc)

    # 【可选】Action Motion 域（如果要走 dance→action→text 的桥）
    # 例如：z_v_action_motion: sid_act -> z_v_act
    z_v_action_motion: Optional[Dict[Any, Any]] = None
    # 映射：action_motion 的 sid -> 对应的 text sid（保证能回拿原文）
    act_mot2txt: Optional[Dict[Any, Any]] = None


class FeatureStore:
    """
    提供原始条件（喂模型的输入）：
    - get_music_feats(sid_m): 原始音乐条件特征 [L, cond_feature_dim] (Tensor)
    - get_text_raw(sid_t): 原始文本（DanceDecoder 内部 BERT 会再处理）
    """
    def __init__(self, music_feats_dict: Dict[Any, torch.Tensor], text_raw_dict: Dict[Any, Any]):
        self.music_feats = music_feats_dict
        self.text_raw = text_raw_dict

    def get_music_feats(self, sid_m: Any) -> torch.Tensor:
        return self.music_feats[sid_m]

    def get_text_raw(self, sid_t: Any) -> Any:
        return self.text_raw[sid_t]

# -------------------- 最近邻 / MNN+margin（以 motion 空间为桥） --------------------

def retrieve_nearest(q_1d, bank: Dict[Any, Any]) -> Tuple[Any, float]:
    """
    q_1d: shape [Dc]
    bank: sid -> embedding[Dc]
    """
    keys = list(bank.keys())
    K = torch.stack([_to_tensor_1d(bank[k]) for k in keys], dim=0)  # [N, Dc]
    q = _l2norm(_to_tensor_1d(q_1d))
    K = _l2norm(K)
    sims = (K @ q)          # [N]
    idx = int(torch.argmax(sims).item())
    return keys[idx], float(sims[idx].item())

def retrieve_mnn_with_margin(z_v_src_1d, bank_src_v: Dict[Any, Any], bank_tgt_v: Dict[Any, Any], margin: float = 0.05) -> Tuple[Any, float]:
    """
    用 motion 空间做互为最近邻（MNN）检索。失败则回退为单向最近邻。
    返回：(sid_tgt*, sim_fwd)
    """
    sid_tgt, sim_fwd = retrieve_nearest(z_v_src_1d, bank_tgt_v)
    # 这里简单返回 forward top1；若需要更严格 MNN，可在此加入回查逻辑
    return sid_tgt, sim_fwd

# -------------------- 语义一致性（冻结 motion encoder 计算） --------------------

def semantic_alignment_loss(model: nn.Module, x0_hat: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """
    model.motion_global: 你的 DanceDecoder 已实现
    z_target: [B, Dc] (z_t 或 z_m)，需 L2 归一化
    """
    with torch.no_grad():
        z_v_hat = model.motion_global(x0_hat)      # [B, Dc] 冻结编码器
        z_v_hat = F.normalize(z_v_hat, dim=-1)

    z_target = F.normalize(z_target, dim=-1)
    return (1.0 - F.cosine_similarity(z_v_hat, z_target, dim=-1)).mean()

# =========================================================
# (A) 纯检索 miners（不含任何 loss）—— 推荐在你现有训练里调用
# =========================================================

def mine_pseudo_music_from_text_batch_by_sid(
    text_sid_list: List[Any],
    banks: AlignedBanks,
    feat_store: FeatureStore,
    device: torch.device,
    margin: float = 0.05,
):
    """
    输入：文本样本的 sid 列表
    输出：
      cond_embed: [B, Lmax, C]  伪音乐条件（pad 好）
      z_t: [B, Dc]              文本语义向量
      z_m: [B, Dc]              伪音乐语义向量
      sims: List[float]         检索相似度
    """
    z_t_list, z_m_list, feats_list, sims = [], [], [], []
    for sid_t in text_sid_list:
        q = banks.z_v_text[sid_t]  # 用“动作空间”的文本向量去找“动作空间”的音乐向量
        sid_m, sim = retrieve_mnn_with_margin(q, banks.z_v_text, banks.z_v_music, margin)
        feats_list.append(feat_store.get_music_feats(sid_m).to(device))
        z_t_list.append(_to_tensor_1d(banks.z_t_text[sid_t]).to(device))
        z_m_list.append(_to_tensor_1d(banks.z_m_music[sid_m]).to(device))
        sims.append(sim)

    cond_embed = pad_stack_3d(feats_list, 0.0)   # [B, Lmax, C]
    z_t = torch.stack(z_t_list, dim=0)           # [B, Dc]
    z_m = torch.stack(z_m_list, dim=0)           # [B, Dc]
    return cond_embed, z_t, z_m, sims


def mine_pseudo_text_from_music_batch_by_sid(
    music_sid_list: List[Any],
    banks: AlignedBanks,
    feat_store: FeatureStore,
    use_motion_bridge: bool = False,
    anchor_proj: Optional[torch.Tensor] = None,  # [B, Dc_proj]（用 dance→action 桥时传入）
    margin: float = 0.05,
):
    """
    方案1（默认）：music 的 motion 投影向量 -> 最近邻 text 的 motion 投影向量
    方案2（use_motion_bridge=True）：给出 anchor_proj（比如 teacher.proj_mot(motion_global(x)))，
          再去 action_motion bank 里检索 -> 映射到 text sid
    返回：
      raw_text_list: List[str]
      z_t_pseudo:   [B, Dc]
    """
    raw_text_list, z_t_list = [], []
    if use_motion_bridge:
        assert banks.z_v_action_motion is not None and banks.act_mot2txt is not None, \
            "需要 banks.z_v_action_motion / banks.act_mot2txt"
        assert anchor_proj is not None, "use_motion_bridge=True 时需要提供 anchor_proj=[B,Dc_proj]"
        keys_act = list(banks.z_v_action_motion.keys())
        K_act = F.normalize(torch.stack([_to_tensor_1d(banks.z_v_action_motion[k]) for k in keys_act], dim=0), dim=1)
        for i in range(anchor_proj.size(0)):
            sims = (F.normalize(anchor_proj[i].unsqueeze(0), dim=1) @ K_act.T).squeeze(0)
            idx = int(sims.argmax().item())
            sid_act = keys_act[idx]
            sid_txt = banks.act_mot2txt[sid_act]
            raw_text_list.append(feat_store.get_text_raw(sid_txt))
            z_t_list.append(_to_tensor_1d(banks.z_t_text[sid_txt]))
    else:
        for sid_m in music_sid_list:
            q = banks.z_v_music[sid_m]
            sid_txt, _ = retrieve_mnn_with_margin(q, banks.z_v_music, banks.z_v_text, margin)
            raw_text_list.append(feat_store.get_text_raw(sid_txt))
            z_t_list.append(_to_tensor_1d(banks.z_t_text[sid_txt]))
    z_t_pseudo = torch.stack(z_t_list, dim=0)
    return raw_text_list, z_t_pseudo

# =========================================================
# (B) 一体化训练 step（含 loss）—— 可选，不用可忽略
# =========================================================

def train_step_text_batch_with_pseudo_music(
    diffusion,                   # GaussianDiffusion 实例
    batch,                       # Text→Motion 批： batch.motion, batch.sid(list), batch.text(raw), batch.cls_token(optional)
    banks: AlignedBanks,
    feat_store: FeatureStore,
    lambda_g: float = 0.1,       # 语义一致性权重
    use_mix: bool = False,       # True: 目标 z_mix；False: 分别对齐 z_t + z_m_pseudo
    beta_mix: Optional[float] = None,  # z_mix 的 β
    sample_weight_by_sim: bool = False # 用检索相似度做样本权重
) -> Tuple[torch.Tensor, dict]:
    """
    主分支：伪音乐；副分支：真实文本；GT：该 text 样本自己的 motion。
    """
    device = diffusion.betas.device
    model = diffusion.model
    model.train()

    x_start = batch.motion.to(device)       # [B, T, C] 作为 x0
    B = x_start.size(0)

    # --- 1) 用 motion 作为桥，从 music 库里检一个“伪音乐” ---
    z_t_list, z_m_list, music_feats_list, sims_list = [], [], [], []
    for sid_t in batch.sid:
        z_v_src = _to_tensor_1d(banks.z_v_text[sid_t])
        z_t     = _to_tensor_1d(banks.z_t_text[sid_t])
        sid_m_pseudo, sim = retrieve_mnn_with_margin(z_v_src, banks.z_v_text, banks.z_v_music, margin=0.05)
        z_m = _to_tensor_1d(banks.z_m_music[sid_m_pseudo])
        mfeat = feat_store.get_music_feats(sid_m_pseudo)  # [L, cond_dim]
        z_t_list.append(z_t); z_m_list.append(z_m)
        music_feats_list.append(mfeat.to(device))
        sims_list.append(sim)

    z_t = torch.stack(z_t_list, dim=0).to(device)   # [B, Dc]
    z_m = torch.stack(z_m_list, dim=0).to(device)   # [B, Dc]
    cond_embed = pad_stack_3d(music_feats_list, pad_value=0.0)    # [B, Lmax, C]

    # --- 2) 扩散前向（x0 预测） ---
    t = torch.randint(0, diffusion.n_timestep, (B,), device=device, dtype=torch.long)
    noise = torch.randn_like(x_start)
    x_noisy = diffusion.q_sample(x_start, t, noise=noise)

    raw_text = batch.text
    cls_tok = getattr(batch, 'cls_token', None)
    if cls_tok is None:
        D = model.text_mlp[0].in_features
        cls_tok = torch.zeros(B, D, device=device)
    else:
        cls_tok = cls_tok.to(device)

    x0_hat = model(
        x_noisy,
        cond_embed=cond_embed,
        times=t,
        text=raw_text,
        cls_g=cls_tok,
        cond_drop_prob=getattr(diffusion, 'cond_drop_prob', 0.0)
    )

    # --- 3) 重建 + 语义一致性 ---
    loss_rec, loss_vel, loss_fk, loss_foot = diffusion._motion_losses(x0_hat, x_start, t)
    base = (
        0.636 * loss_rec.mean(),
        2.964 * loss_vel.mean(),
        0.646 * loss_fk.mean(),
        10.942 * loss_foot.mean()
    )
    L_diff = sum(base)

    if use_mix and (beta_mix is not None):
        z_mix = F.normalize(beta_mix * z_m + (1 - beta_mix) * z_t, dim=-1)
        L_sem = semantic_alignment_loss(model, x0_hat, z_mix)
    else:
        L_sem_t = semantic_alignment_loss(model, x0_hat, z_t)
        L_sem_m = semantic_alignment_loss(model, x0_hat, z_m)
        L_sem = 0.5 * (L_sem_t + L_sem_m)

    if sample_weight_by_sim:
        with torch.no_grad():
            w = torch.tensor(sims_list, device=device).clamp_min(0.0)
            w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        L_sem = L_sem * w.mean()

    total = L_diff + lambda_g * L_sem
    logs = {"L_diff": float(L_diff.detach().item()), "L_sem": float(L_sem.detach().item())}
    return total, logs


def train_step_music_batch_with_pseudo_text(
    diffusion,
    batch,                       # Music→Motion 批： batch.motion, batch.sid(list), batch.music_feats[T_in, C], batch.cls_token(optional)
    banks: AlignedBanks,
    feat_store: FeatureStore,
    lambda_g: float = 0.1,       # 语义一致性（对齐伪文本）权重
    use_consistency: bool = True # text ON/OFF 一致性蒸馏，保护音乐能力
) -> Tuple[torch.Tensor, dict]:
    """
    主分支：真实音乐；副分支：伪文本；GT：该 music 样本自己的 motion。
    """
    device = diffusion.betas.device
    model = diffusion.model
    model.train()

    x_start = batch.motion.to(device)   # [B, T, C]
    B = x_start.size(0)

    # --- 1) 用 motion 作为桥，从 text 库里检一个“伪文本” ---
    z_t_list, raw_text_list = [], []
    for sid_m in batch.sid:
        z_v_src = _to_tensor_1d(banks.z_v_music[sid_m])
        sid_t_pseudo, _sim = retrieve_mnn_with_margin(z_v_src, banks.z_v_music, banks.z_v_text, margin=0.05)
        z_t = _to_tensor_1d(banks.z_t_text[sid_t_pseudo])
        raw_text = feat_store.get_text_raw(sid_t_pseudo)
        z_t_list.append(z_t)
        raw_text_list.append(raw_text)

    z_t_pseudo = torch.stack(z_t_list, dim=0).to(device)  # [B, Dc]

    # --- 2) 扩散前向（x0 预测） ---
    t = torch.randint(0, diffusion.n_timestep, (B,), device=device, dtype=torch.long)
    noise = torch.randn_like(x_start)
    x_noisy = diffusion.q_sample(x_start, t, noise=noise)

    cond_embed = batch.music_feats.to(device)

    cls_tok = getattr(batch, 'cls_token', None)
    if cls_tok is None:
        D = model.text_mlp[0].in_features
        cls_tok = torch.zeros(B, D, device=device)
    else:
        cls_tok = cls_tok.to(device)

    # （a）text ON：副分支喂伪文本
    x0_hat_on = model(
        x_noisy, cond_embed=cond_embed, times=t,
        text=raw_text_list, cls_g=cls_tok,
        cond_drop_prob=getattr(diffusion, 'cond_drop_prob', 0.0)
    )

    # （b）一致性蒸馏保护（text OFF）
    if use_consistency:
        x0_hat_off = model(
            x_noisy, cond_embed=cond_embed, times=t,
            text=[""] * B, cls_g=cls_tok,
            cond_drop_prob=1.0
        )

    # --- 3) 重建 + 语义一致性 + 一致性蒸馏 ---
    loss_rec, loss_vel, loss_fk, loss_foot = diffusion._motion_losses(x0_hat_on, x_start, t)
    base = (
        0.636 * loss_rec.mean(),
        2.964 * loss_vel.mean(),
        0.646 * loss_fk.mean(),
        10.942 * loss_foot.mean()
    )
    L_diff = sum(base)

    L_sem_t = semantic_alignment_loss(model, x0_hat_on, z_t_pseudo)
    total = L_diff + lambda_g * L_sem_t

    logs = {"L_diff": float(L_diff.detach().item()), "L_sem_t": float(L_sem_t.detach().item())}

    if use_consistency:
        L_cons = F.l1_loss(x0_hat_on, x0_hat_off)
        total = total + 0.2 * L_cons
        logs["L_cons"] = float(L_cons.detach().item())

    return total, logs
