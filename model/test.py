from typing import Any, Callable, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
from torch import Tensor
from torch.nn import functional as F

from model.rotary_embedding_torch import RotaryEmbedding
from model.utils import PositionalEncoding, SinusoidalPosEmb, prob_mask_like
import pdb
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from copy import deepcopy
from model.Text_encoder import HGTETextEncoder  # 确保类名/路径一致






SMPLX_JOINTS_52 = [
    'pelvis',
    'left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3',
    'left_foot','right_foot','neck','left_collar','right_collar','head',
    'left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist',
    # left hand
    'left_index1','left_index2','left_index3','left_middle1','left_middle2','left_middle3',
    'left_pinky1','left_pinky2','left_pinky3','left_ring1','left_ring2','left_ring3',
    'left_thumb1','left_thumb2','left_thumb3',
    # right hand
    'right_index1','right_index2','right_index3','right_middle1','right_middle2','right_middle3',
    'right_pinky1','right_pinky2','right_pinky3','right_ring1','right_ring2','right_ring3',
    'right_thumb1','right_thumb2','right_thumb3'
]

def build_indexer(joint_names, groups, dof_per_joint=6, device=None):
    """
    返回：每个分组对应的 joints 维度上的 index（最后一维）。
    输入 joints 的布局假定为拼接的 [j0(6), j1(6), ..., j51(6)]。
    """
    name2idx = {n: i for i, n in enumerate(joint_names)}
    out = {}
    for g, names in groups.items():
        idxs = []
        for n in names:
            if n not in name2idx:
                continue
            base = name2idx[n] * dof_per_joint
            idxs.extend(list(range(base, base + dof_per_joint)))
        if len(idxs) == 0:
            out[g] = None  # 该分组在当前joint列表中不存在
        else:
            out[g] = torch.as_tensor(idxs, dtype=torch.long, device=device)  # [n_dims_in_group]
    return out



class HierarchicalMotionEncoder(nn.Module):
    """
    输入: x [B, T, F],  F = 4(contact) + 3(root_pos) + 52*6
    输出: latent [B, T, latent_dim]
    分组: trunk / L_leg / R_leg / L_arm / R_arm / L_hand / R_hand
    - contact[0:2] -> left_leg；contact[2:4] -> right_leg
    - contact[0:4] & root_pos[0:3] 也喂给 trunk
    """
    def __init__(self,
                 nfeats: int,
                 latent_dim: int,
                 num_heads: int,
                 ff_size: int,
                 dropout: float,
                 activation: str,
                 use_rotary: bool):
        super().__init__()

        # ---------- 维度与断言 ----------
        self.n_contacts = 4
        self.n_rootpos = 3
        self.n_joints = 52
        self.dof_per_joint = 6
        expected = self.n_contacts + self.n_rootpos + self.n_joints * self.dof_per_joint
        assert nfeats == expected, f"nfeats mismatch: expected {expected}, got {nfeats}"

        # ---------- 分组定义 ----------
        GROUPS = {
            "trunk": [
                "pelvis", "spine1", "spine2", "spine3",
                "neck", "head", "left_collar", "right_collar"
            ],
            "left_leg":  ["left_hip", "left_knee", "left_ankle", "left_foot"],
            "right_leg": ["right_hip","right_knee","right_ankle","right_foot"],
            "left_arm":  ["left_shoulder","left_elbow","left_wrist"],
            "right_arm": ["right_shoulder","right_elbow","right_wrist"],
            "left_hand": [
                "left_thumb1","left_thumb2","left_thumb3",
                "left_index1","left_index2","left_index3",
                "left_middle1","left_middle2","left_middle3",
                "left_ring1","left_ring2","left_ring3",
                "left_pinky1","left_pinky2","left_pinky3",
            ],
            "right_hand": [
                "right_thumb1","right_thumb2","right_thumb3",
                "right_index1","right_index2","right_index3",
                "right_middle1","right_middle2","right_middle3",
                "right_ring1","right_ring2","right_ring3",
                "right_pinky1","right_pinky2","right_pinky3",
            ],
        }
        self.groups = GROUPS
        
        # joints 索引（在 52*6 块内的列索引）
        self.register_buffer("group_joint_indices_trunk",    build_indexer(SMPLX_JOINTS_52, {"trunk": GROUPS["trunk"]})["trunk"].to(torch.long))
        self.register_buffer("group_joint_indices_left_leg", build_indexer(SMPLX_JOINTS_52, {"left_leg": GROUPS["left_leg"]})["left_leg"].to(torch.long))
        self.register_buffer("group_joint_indices_right_leg",build_indexer(SMPLX_JOINTS_52, {"right_leg": GROUPS["right_leg"]})["right_leg"].to(torch.long))
        self.register_buffer("group_joint_indices_left_arm", build_indexer(SMPLX_JOINTS_52, {"left_arm": GROUPS["left_arm"]})["left_arm"].to(torch.long))
        self.register_buffer("group_joint_indices_right_arm",build_indexer(SMPLX_JOINTS_52, {"right_arm": GROUPS["right_arm"]})["right_arm"].to(torch.long))
        self.register_buffer("group_joint_indices_left_hand",build_indexer(SMPLX_JOINTS_52, {"left_hand": GROUPS["left_hand"]})["left_hand"].to(torch.long))
        self.register_buffer("group_joint_indices_right_hand",build_indexer(SMPLX_JOINTS_52, {"right_hand": GROUPS["right_hand"]})["right_hand"].to(torch.long))

        # ---------- 每个分支的输入维度 ----------
        in_trunk_j = self.group_joint_indices_trunk.numel() if self.group_joint_indices_trunk is not None else 0
        in_left_leg_j = self.group_joint_indices_left_leg.numel() if self.group_joint_indices_left_leg is not None else 0
        in_right_leg_j = self.group_joint_indices_right_leg.numel() if self.group_joint_indices_right_leg is not None else 0
        in_left_arm_j = self.group_joint_indices_left_arm.numel() if self.group_joint_indices_left_arm is not None else 0
        in_right_arm_j = self.group_joint_indices_right_arm.numel() if self.group_joint_indices_right_arm is not None else 0
        in_left_hand_j = self.group_joint_indices_left_hand.numel() if self.group_joint_indices_left_hand is not None else 0
        in_right_hand_j = self.group_joint_indices_right_hand.numel() if self.group_joint_indices_right_hand is not None else 0

        # trunk 额外拼接 root_pos(3) + contact(4)
        self.in_trunk  = in_trunk_j + self.n_rootpos + self.n_contacts
        # leg 额外拼接各自 contact(2)
        self.in_left_leg  = in_left_leg_j + 2
        self.in_right_leg = in_right_leg_j + 2
        self.in_left_arm  = in_left_arm_j
        self.in_right_arm = in_right_arm_j
        self.in_left_hand = in_left_hand_j
        self.in_right_hand= in_right_hand_j

        # ---------- 为每个分支分配通道（可按需要调整） ----------
        DIMS = {
            "trunk": 128,
            "left_leg": 160, "right_leg": 160,
            "left_arm": 128, "right_arm": 128,
            "left_hand": 256, "right_hand": 256,
        }
        self.dims = DIMS

        # ---------- RoPE ----------
        self.use_rotary = use_rotary
        def mk_rope(d_model):
            if not use_rotary:
                return None
            assert d_model % num_heads == 0, f"head_dim must divide for RoPE: {d_model}/{num_heads}"
            return RotaryEmbedding(dim=d_model // num_heads)

        self.rot_trunk     = mk_rope(DIMS["trunk"])
        self.rot_left_leg  = mk_rope(DIMS["left_leg"])
        self.rot_right_leg = mk_rope(DIMS["right_leg"])
        self.rot_left_arm  = mk_rope(DIMS["left_arm"])
        self.rot_right_arm = mk_rope(DIMS["right_arm"])
        self.rot_left_hand = mk_rope(DIMS["left_hand"])
        self.rot_right_hand= mk_rope(DIMS["right_hand"])

        # ---------- 线性投影 ----------
        self.proj_trunk     = nn.Linear(self.in_trunk,  DIMS["trunk"])
        self.proj_left_leg  = nn.Linear(self.in_left_leg,  DIMS["left_leg"])
        self.proj_right_leg = nn.Linear(self.in_right_leg, DIMS["right_leg"])
        self.proj_left_arm  = nn.Linear(self.in_left_arm,  DIMS["left_arm"])
        self.proj_right_arm = nn.Linear(self.in_right_arm, DIMS["right_arm"])
        self.proj_left_hand = nn.Linear(self.in_left_hand, DIMS["left_hand"])
        self.proj_right_hand= nn.Linear(self.in_right_hand,DIMS["right_hand"])

        # ---------- 局部分支 encoder stacks ----------
        def build_stack(n_layers, d_model, nhead, ff, drop, act, rotary):
            return nn.ModuleList([
                TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=ff,
                    dropout=drop, activation=act, rotary=rotary,
                    batch_first=True
                ) for _ in range(n_layers)
            ])

        self.enc_trunk     = build_stack(2, DIMS["trunk"],     num_heads, ff_size, dropout, activation, self.rot_trunk)
        self.enc_left_leg  = build_stack(2, DIMS["left_leg"],  num_heads, ff_size, dropout, activation, self.rot_left_leg)
        self.enc_right_leg = build_stack(2, DIMS["right_leg"], num_heads, ff_size, dropout, activation, self.rot_right_leg)
        self.enc_left_arm  = build_stack(2, DIMS["left_arm"],  num_heads, ff_size, dropout, activation, self.rot_left_arm)
        self.enc_right_arm = build_stack(2, DIMS["right_arm"], num_heads, ff_size, dropout, activation, self.rot_right_arm)
        self.enc_left_hand = build_stack(2, DIMS["left_hand"], num_heads, ff_size, dropout, activation, self.rot_left_hand)
        self.enc_right_hand= build_stack(2, DIMS["right_hand"],num_heads, ff_size, dropout, activation, self.rot_right_hand)

        # ---------- 全局编码 ----------
        self.global_dim = sum(DIMS.values())
        if use_rotary:
            assert self.global_dim % num_heads == 0
            self.rot_global = RotaryEmbedding(dim=self.global_dim // num_heads)
        else:
            self.rot_global = None
        self.global_encoder = build_stack(2, self.global_dim, num_heads, ff_size, dropout, activation, self.rot_global)

        self.final_projection = nn.Linear(self.global_dim, latent_dim)

    def _slice_inputs(self, x):
        """
        x: [B, T, F]  (F=4+3+52*6)
        返回：
          contact [B,T,4], root_pos [B,T,3], joints [B,T,52*6]
        """
        contact = x[..., 0:4]
        root_pos = x[..., 4:7]
        joints = x[..., 7:]
        return contact, root_pos, joints

    def _gather(self, joints, idx):
        # 从 joints 的最后一维按 idx 选取，保持 [B,T,D]
        if idx is None:
            return None
        return joints.index_select(-1, idx)
    
    @staticmethod
    def _run_stack(stack: nn.ModuleList, x, **kwargs):
        """顺序执行一个 ModuleList；支持把 kwargs 透传给兼容的层。"""
        for m in stack:
            try:
                x = m(x, **kwargs)
            except TypeError:
                x = m(x)
        return x

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        """
        x: [B, T, F]
        """
        B, T, F = x.shape
        contact, root_pos, joints = self._slice_inputs(x)
        
        # ---- 每个分支的输入拼接 ----
        j_trunk  = self._gather(joints, self.group_joint_indices_trunk)     # [B,T,Dt]
        j_lleg   = self._gather(joints, self.group_joint_indices_left_leg)  # [B,T,Dl]
        j_rleg   = self._gather(joints, self.group_joint_indices_right_leg) # [B,T,Dr]
        j_larm   = self._gather(joints, self.group_joint_indices_left_arm)
        j_rarm   = self._gather(joints, self.group_joint_indices_right_arm)
        j_lhand  = self._gather(joints, self.group_joint_indices_left_hand)
        j_rhand  = self._gather(joints, self.group_joint_indices_right_hand)
        # trunk: joints + root_pos(3) + contact(4)
        trunk_in = torch.cat([j_trunk, root_pos, contact], dim=-1)

        # legs: joints + side contact(2)
        lleg_in  = torch.cat([j_lleg,  contact[..., 0:2]], dim=-1)
        rleg_in  = torch.cat([j_rleg,  contact[..., 2:4]], dim=-1)

        # arms / hands
        larm_in  = j_larm
        rarm_in  = j_rarm
        lhand_in = j_lhand
        rhand_in = j_rhand

        # ---- 线性投影 ----
        trunk = self.proj_trunk(trunk_in)
        lleg  = self.proj_left_leg(lleg_in)
        rleg  = self.proj_right_leg(rleg_in)
        larm  = self.proj_left_arm(larm_in)
        rarm  = self.proj_right_arm(rarm_in)
        lhand = self.proj_left_hand(lhand_in)
        rhand = self.proj_right_hand(rhand_in)

        # ---- 局部编码（保持 [B,T,C]，时间为序列维）----
        kwargs = dict(src_mask=attn_mask, src_key_padding_mask=key_padding_mask)

        trunk = self._run_stack(self.enc_trunk,     trunk, **kwargs)
        lleg  = self._run_stack(self.enc_left_leg,  lleg,  **kwargs)
        rleg  = self._run_stack(self.enc_right_leg, rleg,  **kwargs)
        larm  = self._run_stack(self.enc_left_arm,  larm,  **kwargs)
        rarm  = self._run_stack(self.enc_right_arm, rarm,  **kwargs)
        lhand = self._run_stack(self.enc_left_hand, lhand, **kwargs)
        rhand = self._run_stack(self.enc_right_hand,rhand, **kwargs)

        global_feat = torch.cat([trunk, lleg, rleg, larm, rarm, lhand, rhand], dim=-1)  # [B,T, sumC]
        global_feat = self._run_stack(self.global_encoder, global_feat, **kwargs)

        # ---- 输出到 latent ----
        out = self.final_projection(global_feat)  # [B,T,latent_dim]
        return out
    

class GatedUnits(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sigmoid()
        
    def forward(self, t, text):
        gated_t = self.gate(t)
        gated_text = self.gate(text)
        combined = gated_t * t + gated_text * text
        return combined
    
class ZeroLinear(nn.Linear):
    """Linear layer initialised to *exactly* zero weights & bias."""
    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class RoPEAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        rotary: RotaryEmbedding = None
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.rotary = rotary

        self.to_q = nn.Linear(d_model, d_model)
        self.to_k = nn.Linear(d_model, d_model)
        self.to_v = nn.Linear(d_model, d_model)

        self.to_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _maybe_apply_rope(self, t: torch.Tensor) -> torch.Tensor:
        if self.rotary is None:
            return t
        return self.rotary.rotate_queries_or_keys(t)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if memory is None:
            memory = x

        q = self.to_q(x)
        k = self.to_k(memory)
        v = self.to_v(memory)

        q = rearrange(q, 'b n (h d) -> b h n d', h=self.nhead)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.nhead)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.nhead)

        q = self._maybe_apply_rope(q)
        k = self._maybe_apply_rope(k)
        
        if key_padding_mask is not None and key_padding_mask.dtype != torch.bool:
             key_padding_mask = key_padding_mask.bool()

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask, # Should be None for self-attention in encoder
            dropout_p=self.dropout.p if self.training else 0.0,
        )

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


            
class DecoderControlNet(nn.Module):
    def __init__(
        self, 
        base_stack: nn.ModuleList, 
        k_first: int = 2
        ):
        super().__init__()
        self.k_first = k_first
        N = len(base_stack)
        self.adaptor = nn.ModuleList([deepcopy(base_stack[i]) for i in range(k_first)])
        d_model = base_stack[0].norm3.normalized_shape[0]  
        self.zero_convs = nn.ModuleList([ZeroLinear(d_model, d_model) for _ in range(N)])
        for p in base_stack.parameters():
            p.requires_grad_(False)
        for p in self.adaptor.parameters():
            p.requires_grad_(True)
        for i, zc in enumerate(self.zero_convs):
            trainable = i < k_first            
            for p in zc.parameters():
                p.requires_grad_(trainable)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        t: Tensor,
        cls_g: Tensor,
        memory_key_padding_mask: Optional[Tensor] = None
    ) -> List[Tensor]:
        """Return residual list len == #layers (zeros for untouched layers)."""
        N = len(self.zero_convs)
        control = [torch.zeros_like(x) for _ in range(N)]
        h = x
        for i, blk in enumerate(self.adaptor):
            control[i] = self.zero_convs[i](h)
            h = blk(
                h, cond, t, cls_g,
                layer_idx=i, control=None,  # 适配器自身不叠加 residual
                memory_key_padding_mask=memory_key_padding_mask
            )
        return control

class EncoderControlNet(nn.Module):
    def __init__(
        self, 
        base_stack: nn.ModuleList,
        k_first: int = 2
        ):
        super().__init__()
        self.k_first = k_first
        N = len(base_stack)
        self.adaptor = nn.ModuleList([deepcopy(base_stack[i]) for i in range(k_first)])
        d_model = base_stack[0].norm2.normalized_shape[0]  
        self.zero_convs = nn.ModuleList([ZeroLinear(d_model, d_model) for _ in range(N)])
        for p in base_stack.parameters():
            p.requires_grad_(False)
        for p in self.adaptor.parameters():
            p.requires_grad_(True)
        for i, zc in enumerate(self.zero_convs):
            trainable = i < k_first            
            for p in zc.parameters():
                p.requires_grad_(trainable)

    def forward(self, x: Tensor) -> List[Tensor]:
        N = len(self.zero_convs)
        control = [torch.zeros_like(x) for _ in range(N)]
        for i, blk in enumerate(self.adaptor):
            x = blk(x) 
            control[i] = self.zero_convs[i](x)
        return control
    
class DenseFiLM(nn.Module):
    """Feature-wise linear modulation (FiLM) generator."""

    def __init__(self, embed_channels):
        super().__init__()
        self.embed_channels = embed_channels
        self.block = nn.Sequential(
            nn.Mish(), nn.Linear(embed_channels, embed_channels * 2)
        )

    def forward(self, position):
        pos_encoding = self.block(position)
        pos_encoding = rearrange(pos_encoding, "b c -> b 1 c")
        scale_shift = pos_encoding.chunk(2, dim=-1)
        return scale_shift


def featurewise_affine(x, scale_shift):
    scale, shift = scale_shift
    return (scale + 1) * x + shift


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,  # 统一 batch_first
        norm_first: bool = True,
        device=None,
        dtype=None,
        rotary=None,
        finetune = False
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        # Implementation of Feedforward model
        self.finetune = finetune
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation

        self.rotary = rotary
        self.use_rotary = rotary is not None

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        layer_idx: int = 0, 
        control: Optional[List[Tensor]] = None,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + self._ff_block(self.norm2(x))
            if self.finetune and control is not None:
                x = x + control[layer_idx]
        else:
            raise NotImplementedError
            
        return x

    # self-attention block
    def _sa_block(
        self, x: Tensor, attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor]
    ) -> Tensor:
        qk = self.rotary.rotate_queries_or_keys(x) if self.use_rotary else x
        x = self.self_attn(
            qk,
            qk,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class FiLMTransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward=2048,
        dropout=0.1,
        activation=F.relu,
        layer_norm_eps=1e-5,
        batch_first=True,
        norm_first=True,
        device=None,
        dtype=None,
        rotary=None,
        finetune = False
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        self.finetune = finetune
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = activation
        self.film1 = DenseFiLM(d_model)
        self.film2 = DenseFiLM(d_model)
        self.film3 = DenseFiLM(d_model)
        self.gated_units = GatedUnits(d_model)
        
        self.rotary = rotary
        self.use_rotary = rotary is not None

    # x, cond, t
    def forward(
        self,
        tgt,
        memory,
        t,
        cls_token, 
        layer_idx: int = 0, 
        control: Optional[List[Tensor]] = None,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        x = tgt
        if self.norm_first:
            # self-attention -> film -> residual
            combined_condition = self.gated_units(t, cls_token)
            x1 = self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask)
            x = x + featurewise_affine(x1, self.film1(t))
            x2 = self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + featurewise_affine(x2, self.film2(t))
            x3 = self._ff_block(self.norm3(x))
            x = x + featurewise_affine(x3, self.film3(combined_condition))
            if self.finetune and control is not None:
                x = x + control[layer_idx]
        else:
            raise NotImplementedError
        return x

    def _sa_block(self, x, attn_mask, key_padding_mask):
        qk = self.rotary.rotate_queries_or_keys(x) if self.use_rotary else x
        x = self.self_attn(
            qk,
            qk,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout1(x)

    def _mha_block(self, x, mem, attn_mask, key_padding_mask):
        q = self.rotary.rotate_queries_or_keys(x) if self.use_rotary else x
        k = self.rotary.rotate_queries_or_keys(mem) if self.use_rotary else mem
        x = self.multihead_attn(
            q,
            k,
            mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,  # True=PAD
            need_weights=False,
        )[0]
        return self.dropout2(x)

    # feed forward block
    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


class DecoderLayerStack(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.stack = stack

    def forward(self, x, cond, t, cls_token, control: Optional[List[Tensor]] = None):
        for idx, layer in enumerate(self.stack):
            x = layer(x, cond, t, cls_token, layer_idx=idx, control=control)
        return x
    
class MotionEncoderWithControl(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.stack = stack  # 与原Sequential结构一致，支持 load_state_dict

    def forward(self, x, control: Optional[List[Tensor]] = None):
        for idx, layer in enumerate(self.stack):
            x = layer(x, layer_idx=idx, control=control)
        return x



class DanceDecoder(nn.Module):
    def __init__(
        self, 
        nfeats: int, 
        seq_len: int = 150, 
        latent_dim: int = 512,
        ff_size: int = 1024, 
        num_layers: int = 4, 
        num_heads: int = 4,
        dropout: float = 0.1, 
        cond_feature_dim: int = 193,
        activation: Callable[[Tensor], Tensor] = F.gelu, 
        use_rotary=True, 
        finetune=False, 
        **kwargs
    ) -> None:
        super().__init__()
        output_feats = nfeats
        self.finetune = finetune
        
        # --- CRITICAL FIX for RoPE dimension ---
        if use_rotary:
            assert latent_dim % num_heads == 0
            head_dim = latent_dim // num_heads
            self.decoder_rotary = RotaryEmbedding(dim=head_dim)
        else:
            self.decoder_rotary = None
        
        self.cond_mlp_basic = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))
        self.cond_basic = nn.Linear(cond_feature_dim, latent_dim)
        self.text_mlp = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))
        
        self.abs_pos_encoding = PositionalEncoding(latent_dim, dropout, batch_first=True) if not use_rotary else nn.Identity()
        
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(latent_dim), nn.Linear(latent_dim, latent_dim * 4), nn.Mish())
        self.to_time_cond = nn.Sequential(nn.Linear(latent_dim * 4, latent_dim))
        self.to_time_tokens = nn.Sequential(nn.Linear(latent_dim * 4, latent_dim * 2), Rearrange("b (r d) -> b r d", r=2))

        self.null_cond_embed = nn.Parameter(torch.randn(1, seq_len, latent_dim))
        self.null_cond_hidden = nn.Parameter(torch.randn(1, latent_dim))
        self.norm_cond = nn.LayerNorm(latent_dim)

        self.hierarchical_motion_encoder = HierarchicalMotionEncoder(
            nfeats=nfeats, latent_dim=latent_dim, num_heads=num_heads, ff_size=ff_size,
            dropout=dropout, activation=activation, use_rotary=use_rotary
        )

        self.non_attn_cond_projection = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        
        decoderstack = nn.ModuleList([
            FiLMTransformerDecoderLayer(
                latent_dim, num_heads, dim_feedforward=ff_size,
                dropout=dropout, activation=activation, rotary=self.decoder_rotary
            ) for _ in range(num_layers)
        ])
        self.seqTransDecoder = DecoderLayerStack(decoderstack)
        self.final_layer = nn.Linear(latent_dim, output_feats)
        
        if self.finetune:
            self.text_encoder = HGTETextEncoder(
                d_model=512,            
                tf_layers=4,
                tf_heads=8,
                ff_size=2048,
                n_gat_layers=1,
                gat_heads=4,
                use_srl=True
            )
            text_out_dim = getattr(self.text_encoder, "out_token_dim", latent_dim)
            self.text_proj = nn.Linear(text_out_dim, latent_dim)
            self.text_vec_proj = nn.Linear(text_out_dim, latent_dim)

            self.de_control_net = DecoderControlNet(self.seqTransDecoder.stack, k_first=2)

            for n, p in self.named_parameters():
                if ('de_control_net' in n) or ('text_' in n) or (n.startswith('text_encoder')):
                    p.requires_grad_(True)
                else:
                    p.requires_grad_(False)

    def guided_forward(self, x, cond_embed, times, text, guidance_weight):
        unc = self.forward(x, cond_embed, times, text, cond_drop_prob=1)
        conditioned = self.forward(x, cond_embed, times, text, cond_drop_prob=0)
        return unc + (conditioned - unc) * guidance_weight

    def forward(
        self, x: Tensor, cond_embed: Tensor, times: Tensor,  text: Union[List[str], tuple], cls_g:Tensor,
        cond_drop_prob: float = 0.0, 
        srl_batch: Optional[list[Optional[dict]]] = None
    ):
        batch_size, device = x.shape[0], x.device

        # project to latent space
        x_encoded = self.hierarchical_motion_encoder(x)
        x_encoded = self.abs_pos_encoding(x_encoded)
        
        # create music conditional embedding with conditional dropout
        keep_mask = prob_mask_like((batch_size,), 1 - cond_drop_prob, device=device)
        keep_mask_embed = rearrange(keep_mask, "b -> b 1 1")
        keep_mask_hidden = rearrange(keep_mask, "b -> b 1")

        # Corrected conditional logic
        cond_tokens = self.cond_basic(cond_embed)
        cond_tokens = self.cond_mlp_basic(cond_tokens)
        null_cond_embed = self.null_cond_embed.to(cond_tokens.dtype)
        cond_tokens = torch.where(keep_mask_embed, cond_tokens, null_cond_embed)  # ✅ 保留一次

        cls_tokens = self.text_mlp(cls_g)

        mean_pooled_cond_tokens = cond_tokens.mean(dim=-2)
        cond_hidden = self.non_attn_cond_projection(mean_pooled_cond_tokens)
        
        t_hidden = self.time_mlp(times)
        t = self.to_time_cond(t_hidden)
        t_tokens = self.to_time_tokens(t_hidden)
        
        null_cond_hidden = self.null_cond_hidden.to(t.dtype)    
        cond_hidden = torch.where(keep_mask_hidden, cond_hidden, null_cond_hidden)
        t += cond_hidden

        # cross-attention conditioning (music + cls + time)
        cls_tokens = cls_tokens.unsqueeze(1)        # [B,1,D]
        c = torch.cat((cond_tokens, cls_tokens, t_tokens), dim=-2)  # [B, L_music+1+2, D]
        cond_tokens = self.norm_cond(c)

        if self.finetune:
            text_tokens_raw, text_mask, aux = self.text_encoder.encode_for_decoder(
                sentences = list(text) if isinstance(text, tuple) else text,
                srl_batch=srl_batch, 
                device=device
            )
            text_tokens = self.text_proj(text_tokens_raw)      # [B, L_txt, D]
            text_tokens = self.text_mlp(text_tokens)           # [B, L_txt, D]
            cls_g_text = self.text_vec_proj(aux.get("c_motion"))  # [B, D]
            de_control = self.de_control_net(
                x_encoded, text_tokens, t, cls_g_text, memory_key_padding_mask=text_mask
            )
            y = self.seqTransDecoder(x_encoded, cond_tokens, t, cls_g_text, control=de_control)
            output = self.final_layer(y)
        else:
            y = self.seqTransDecoder(x_encoded, cond_tokens, t, cls_g)
            output = self.final_layer(y)

        return output
