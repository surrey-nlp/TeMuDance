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
from model.BERT.BERT_encoder import load_bert


class GatedUnits(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sigmoid()
    def forward(self, t, text):
        gated_t = self.gate(t)
        gated_text = self.gate(text)
        combined = gated_t * t + gated_text * text
        return combined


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
        self.last_attn_map = None

    def _maybe_apply_rope(self, t: torch.Tensor) -> torch.Tensor:
        if self.rotary is None:
            return t
        return self.rotary.rotate_queries_or_keys(t)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        get_attn_map: bool = False
    ):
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
        
        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                key_padding_mask = key_padding_mask.bool()
            b, h, nq, d = q.shape
            mk = key_padding_mask[:, None, None, :].expand(b, 1, nq, -1)
            if attn_mask is None:
                attn_mask = mk
            else:
                if attn_mask.dtype == torch.bool:
                    attn_mask = attn_mask | mk
                else:
                    attn_mask = attn_mask + mk.masked_fill(mk, float('-inf')).float()
        
        scale = self.head_dim ** -0.5
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_scores.masked_fill_(attn_mask, float('-inf'))
            else:
                attn_scores += attn_mask

        attn_map = F.softmax(attn_scores, dim=-1)
        attn_probs = F.dropout(attn_map, p=self.dropout.p, training=self.training)
        out = torch.matmul(attn_probs, v)

        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        
        if get_attn_map:
            self.last_attn_map = attn_map
        else:
            self.last_attn_map = None

        return out


class DenseFiLM(nn.Module):
    def __init__(self, embed_channels):
        super().__init__()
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
        norm_first: bool = True,
        rotary=None,
    ) -> None:
        super().__init__()
        self.self_attn = RoPEAttention(d_model, nhead, dropout=dropout, rotary=rotary)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = activation

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask))
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(self, x, attn_mask, key_padding_mask):
        x = self.self_attn(x=x, memory=None, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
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
        rotary=None,
        finetune = False
    ):
        super().__init__()
        self.self_attn = RoPEAttention(d_model, nhead, dropout=dropout, rotary=rotary)
        self.multihead_attn = RoPEAttention(d_model, nhead, dropout=dropout, rotary=rotary)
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
        parent_model: Optional[nn.Module] = None
    ):
        x = tgt
        if self.norm_first:
            
            x1 = self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask)
            x = x + featurewise_affine(x1, self.film1(t))
            x2 = self._mha_block(
                self.norm2(x), memory, memory_mask, memory_key_padding_mask,
                parent_model=parent_model, layer_idx=layer_idx, control=control
                )
            x = x + featurewise_affine(x2, self.film2(t))
            x3 = self._ff_block(self.norm3(x))
            if self.finetune and control is None:
                x = x + featurewise_affine(x3, self.film3(t))
            else:
                combined_condition = self.gated_units(t, cls_token)
                x = x + featurewise_affine(x3, self.film3(combined_condition))
            if self.finetune and control is not None:
                x = x + control[layer_idx]
        else:
            raise NotImplementedError
        return x

    def _sa_block(self, x, attn_mask, key_padding_mask):
        x = self.self_attn(x=x, memory=None, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return self.dropout1(x)

    def _mha_block(self, x, mem, attn_mask, key_padding_mask, parent_model, layer_idx, control):
        should_save_map = (parent_model is not None and hasattr(parent_model, 'save_attn_maps') and parent_model.save_attn_maps)
        output = self.multihead_attn(x=x, memory=mem, attn_mask=attn_mask, key_padding_mask=key_padding_mask, get_attn_map=True)
        if should_save_map and control is None:
            attn_map = self.multihead_attn.last_attn_map
            if attn_map is not None:
                
                save_path = parent_model.attn_save_path
                step = parent_model.attn_map_counter
                map_to_save = attn_map[0].detach().cpu()
                filename = os.path.join(save_path, f"step_{step}_layer_{layer_idx}.pt")
                torch.save(map_to_save, filename)
        return self.dropout2(output)

    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

class DecoderLayerStack(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.stack = stack
    def forward(self, x, cond, t, cls_token, control: Optional[List[Tensor]] = None, parent_model: Optional[nn.Module] = None):
        for idx, layer in enumerate(self.stack):
            x = layer(x, cond, t, cls_token, layer_idx=idx, control=control, parent_model=parent_model)
        return x

SMPLX_JOINTS_52 = [
    'pelvis', 'left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3', 'left_foot','right_foot','neck','left_collar','right_collar','head', 'left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist', 'left_index1','left_index2','left_index3','left_middle1','left_middle2','left_middle3', 'left_pinky1','left_pinky2','left_pinky3','left_ring1','left_ring2','left_ring3', 'left_thumb1','left_thumb2','left_thumb3', 'right_index1','right_index2','right_index3','right_middle1','right_middle2','right_middle3', 'right_pinky1','right_pinky2','right_pinky3','right_ring1','right_ring2','right_ring3', 'right_thumb1','right_thumb2','right_thumb3'
]

def build_indexer(joint_names, groups, dof_per_joint=6, device=None):
    name2idx = {n: i for i, n in enumerate(joint_names)}
    out = {}
    for g, names in groups.items():
        idxs = []
        for n in names:
            if n not in name2idx: continue
            base = name2idx[n] * dof_per_joint
            idxs.extend(list(range(base, base + dof_per_joint)))
        if len(idxs) == 0: out[g] = None
        else: out[g] = torch.as_tensor(idxs, dtype=torch.long, device=device)
    return out

class HierarchicalMotionEncoder(nn.Module):
    def __init__(self, nfeats: int, latent_dim: int, num_heads: int, ff_size: int, dropout: float, activation: str, use_rotary: bool):
        super().__init__()
        self.n_contacts, self.n_rootpos, self.n_joints, self.dof_per_joint = 4, 3, 52, 6
        expected = self.n_contacts + self.n_rootpos + self.n_joints * self.dof_per_joint
        assert nfeats == expected, f"nfeats mismatch: expected {expected}, got {nfeats}"
        GROUPS = { "trunk": ["pelvis", "spine1", "spine2", "spine3", "neck", "head", "left_collar", "right_collar"], "left_leg":  ["left_hip", "left_knee", "left_ankle", "left_foot"], "right_leg": ["right_hip","right_knee","right_ankle","right_foot"], "left_arm":  ["left_shoulder","left_elbow","left_wrist"], "right_arm": ["right_shoulder","right_elbow","right_wrist"], "left_hand": ["left_thumb1","left_thumb2","left_thumb3", "left_index1","left_index2","left_index3", "left_middle1","left_middle2","left_middle3", "left_ring1","left_ring2","left_ring3", "left_pinky1","left_pinky2","left_pinky3"], "right_hand": ["right_thumb1","right_thumb2","right_thumb3", "right_index1","right_index2","right_index3", "right_middle1","right_middle2","right_middle3", "right_ring1","right_ring2","right_ring3", "right_pinky1","right_pinky2","right_pinky3"],}
        self.groups = GROUPS
        self.register_buffer("group_joint_indices_trunk",    build_indexer(SMPLX_JOINTS_52, {"trunk": GROUPS["trunk"]})["trunk"].to(torch.long))
        self.register_buffer("group_joint_indices_left_leg", build_indexer(SMPLX_JOINTS_52, {"left_leg": GROUPS["left_leg"]})["left_leg"].to(torch.long))
        self.register_buffer("group_joint_indices_right_leg",build_indexer(SMPLX_JOINTS_52, {"right_leg": GROUPS["right_leg"]})["right_leg"].to(torch.long))
        self.register_buffer("group_joint_indices_left_arm", build_indexer(SMPLX_JOINTS_52, {"left_arm": GROUPS["left_arm"]})["left_arm"].to(torch.long))
        self.register_buffer("group_joint_indices_right_arm",build_indexer(SMPLX_JOINTS_52, {"right_arm": GROUPS["right_arm"]})["right_arm"].to(torch.long))
        self.register_buffer("group_joint_indices_left_hand",build_indexer(SMPLX_JOINTS_52, {"left_hand": GROUPS["left_hand"]})["left_hand"].to(torch.long))
        self.register_buffer("group_joint_indices_right_hand",build_indexer(SMPLX_JOINTS_52, {"right_hand": GROUPS["right_hand"]})["right_hand"].to(torch.long))
        
        # input dims per part
        in_trunk_j = self.group_joint_indices_trunk.numel() if self.group_joint_indices_trunk is not None else 0
        in_left_leg_j = self.group_joint_indices_left_leg.numel() if self.group_joint_indices_left_leg is not None else 0
        in_right_leg_j = self.group_joint_indices_right_leg.numel() if self.group_joint_indices_right_leg is not None else 0
        in_left_arm_j = self.group_joint_indices_left_arm.numel() if self.group_joint_indices_left_arm is not None else 0
        in_right_arm_j = self.group_joint_indices_right_arm.numel() if self.group_joint_indices_right_arm is not None else 0
        in_left_hand_j = self.group_joint_indices_left_hand.numel() if self.group_joint_indices_left_hand is not None else 0
        in_right_hand_j = self.group_joint_indices_right_hand.numel() if self.group_joint_indices_right_hand is not None else 0
        self.in_trunk  = in_trunk_j + self.n_rootpos + self.n_contacts
        self.in_left_leg  = in_left_leg_j + 2
        self.in_right_leg = in_right_leg_j + 2
        self.in_left_arm  = in_left_arm_j
        self.in_right_arm = in_right_arm_j
        self.in_left_hand = in_left_hand_j
        self.in_right_hand= in_right_hand_j

        DIMS = {"trunk": 128, "left_leg": 160, "right_leg": 160, "left_arm": 128, "right_arm": 128, "left_hand": 256, "right_hand": 256}
        self.dims = DIMS
        self.use_rotary = use_rotary
        def mk_rope(d_model):
            if not use_rotary: return None
            assert d_model % num_heads == 0
            return RotaryEmbedding(dim=d_model // num_heads)
        self.rot_trunk, self.rot_left_leg, self.rot_right_leg, self.rot_left_arm, self.rot_right_arm, self.rot_left_hand, self.rot_right_hand = (mk_rope(DIMS[k]) for k in DIMS)
        
        # projections to part dims
        self.proj_trunk     = nn.Linear(self.in_trunk,  DIMS["trunk"])
        self.proj_left_leg  = nn.Linear(self.in_left_leg,  DIMS["left_leg"])
        self.proj_right_leg = nn.Linear(self.in_right_leg, DIMS["right_leg"])
        self.proj_left_arm  = nn.Linear(self.in_left_arm,  DIMS["left_arm"])
        self.proj_right_arm = nn.Linear(self.in_right_arm, DIMS["right_arm"])
        self.proj_left_hand = nn.Linear(self.in_left_hand, DIMS["left_hand"])
        self.proj_right_hand= nn.Linear(self.in_right_hand,DIMS["right_hand"])

        def build_stack(n_layers, d_model, nhead, ff, drop, act, rotary):
            return nn.ModuleList([
                TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=drop, activation=act, rotary=rotary)
                for _ in range(n_layers)
            ])
        self.enc_trunk, self.enc_left_leg, self.enc_right_leg, self.enc_left_arm, self.enc_right_arm, self.enc_left_hand, self.enc_right_hand = (build_stack(2, DIMS[k], num_heads, ff_size, dropout, activation, getattr(self, f"rot_{k}")) for k in ["trunk", "left_leg", "right_leg", "left_arm", "right_arm", "left_hand", "right_hand"])
        self.global_dim = sum(DIMS.values())
        if use_rotary:
            assert self.global_dim % num_heads == 0
            self.rot_global = RotaryEmbedding(dim=self.global_dim // num_heads)
        else:
            self.rot_global = None
        self.global_encoder = build_stack(2, self.global_dim, num_heads, ff_size, dropout, activation, self.rot_global)
        self.final_projection = nn.Linear(self.global_dim, latent_dim)

    def _slice_inputs(self, x): return x[..., 0:4], x[..., 4:7], x[..., 7:]
    def _gather(self, joints, idx): return joints.index_select(-1, idx) if idx is not None else None
    @staticmethod
    def _run_stack(stack: nn.ModuleList, x, control: Optional[List[Tensor]] = None, **kwargs):
        for i, m in enumerate(stack):
            x = m(x, **kwargs) if 'src_mask' in kwargs or 'src_key_padding_mask' in kwargs else m(x)
            if control is not None and control[i] is not None: x = x + control[i]
        return x
    
    def forward(self, x, attn_mask=None, key_padding_mask=None, global_control_fn: Optional[Callable] = None):
        contact, root_pos, joints = self._slice_inputs(x)
        parts_data = [self._gather(joints, getattr(self, f"group_joint_indices_{p}")) for p in ["trunk", "left_leg", "right_leg", "left_arm", "right_arm", "left_hand", "right_hand"]]
        j_trunk, j_lleg, j_rleg, j_larm, j_rarm, j_lhand, j_rhand = parts_data
        trunk_in = torch.cat([j_trunk, root_pos, contact], dim=-1)
        lleg_in  = torch.cat([j_lleg,  contact[..., 0:2]], dim=-1)
        rleg_in  = torch.cat([j_rleg,  contact[..., 2:4]], dim=-1)
        parts_in = [trunk_in, lleg_in, rleg_in, j_larm, j_rarm, j_lhand, j_rhand]
        parts_proj = [getattr(self, f"proj_{p}")(d) for p, d in zip(["trunk", "left_leg", "right_leg", "left_arm", "right_arm", "left_hand", "right_hand"], parts_in)]
        kwargs = dict(src_mask=attn_mask, src_key_padding_mask=key_padding_mask)
        parts_encoded = [self._run_stack(getattr(self, f"enc_{p}"), d, **kwargs) for p, d in zip(["trunk", "left_leg", "right_leg", "left_arm", "right_arm", "left_hand", "right_hand"], parts_proj)]
        global_feat = torch.cat(parts_encoded, dim=-1)
        global_control = global_control_fn(global_feat, attn_mask, key_padding_mask) if global_control_fn else None
        global_feat = self._run_stack(self.global_encoder, global_feat, control=global_control, **kwargs)
        return self.final_projection(global_feat)

class ZeroLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None: nn.init.zeros_(self.bias)

class EncoderControlNetGlobal(nn.Module):
    def __init__(self, d_model: int, nhead: int, ff_size: int, num_layers_out: int, dropout: float = 0.1, activation: Callable[[Tensor], Tensor] = F.relu, k_first: int = 2, rotary: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.k_first, self.num_layers_out = k_first, num_layers_out
        self.adaptor = nn.ModuleList([TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff_size, dropout=dropout, activation=activation, rotary=rotary) for _ in range(k_first)])
        self.zero_convs = nn.ModuleList([ZeroLinear(d_model, d_model) for _ in range(num_layers_out)])
        for i, zc in enumerate(self.zero_convs):
            for p in zc.parameters(): p.requires_grad_(i < k_first)
    def forward(self, x_latent: Tensor, attn_mask: Optional[Tensor] = None, key_padding_mask: Optional[Tensor] = None) -> List[Tensor]:
        control = [torch.zeros_like(x_latent) for _ in range(self.num_layers_out)]
        h = x_latent
        for i, blk in enumerate(self.adaptor):
            h = blk(h, src_mask=attn_mask, src_key_padding_mask=key_padding_mask)
            control[i] = self.zero_convs[i](h)
        return control
     
class DecoderControlNet(nn.Module):
    def __init__(self, base_stack: nn.ModuleList, k_first: int = 2):
        super().__init__()
        self.k_first = k_first
        N = len(base_stack)
        self.adaptor = nn.ModuleList([deepcopy(base_stack[i]) for i in range(k_first)])
        
        d_model = base_stack[0].norm3.normalized_shape[0]
        self.zero_convs = nn.ModuleList([ZeroLinear(d_model, d_model) for _ in range(N)])
        for p in base_stack.parameters(): p.requires_grad_(False)
        for p in self.adaptor.parameters(): p.requires_grad_(True)
        for i, zc in enumerate(self.zero_convs):
            for p in zc.parameters(): p.requires_grad_(i < k_first)
    def forward(
            self, 
            x: Tensor, 
            cond: Tensor, 
            t: Tensor, 
            cls_g: Tensor,
            memory_key_padding_mask: Optional[Tensor] = None) -> List[Tensor]:
        
        N = len(self.zero_convs)
        control = [torch.zeros_like(x) for _ in range(N)]
        h = x
        for i, blk in enumerate(self.adaptor):
            
            h = blk(h, cond, t , cls_g, layer_idx=i, control=None, memory_key_padding_mask=memory_key_padding_mask)
            control[i] = self.zero_convs[i](h)
        return control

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
        contrastive= False,
        **kwargs
    ) -> None:
        super().__init__()
        self.finetune = finetune
        self.contrastive = contrastive
        self.text_rotary = RotaryEmbedding(dim=latent_dim // num_heads) if use_rotary else None
        if use_rotary:
            assert latent_dim % num_heads == 0
            head_dim = latent_dim // num_heads
            self.decoder_rotary = RotaryEmbedding(dim=head_dim)
        else:
            self.decoder_rotary = None
        
        bert_model_path = 'distilbert/distilbert-base-uncased'
        self.save_attn_maps = False
        self.attn_save_path = "./attn_maps"
        self.attn_map_counterss = 0
        
        self.encode_text = self.bert_encode_text
        self.clip_model = load_bert(bert_model_path,extend_tokens=False)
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
        self.text_projection = nn.Linear(768, latent_dim)
        self.null_text_embed = nn.Parameter(torch.randn(1, 1, latent_dim)) 
        
        self.hierarchical_motion_encoder = HierarchicalMotionEncoder(
            nfeats=nfeats, latent_dim=latent_dim, num_heads=num_heads, ff_size=ff_size,
            dropout=dropout, activation=activation, use_rotary=use_rotary
        )
        self.non_attn_cond_projection = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim)
        )
        decoderstack = nn.ModuleList([
            FiLMTransformerDecoderLayer(
                latent_dim, 
                num_heads, 
                dim_feedforward=ff_size, 
                dropout=dropout, 
                activation=activation, 
                rotary=self.decoder_rotary,
                finetune=self.finetune
                )
            for _ in range(num_layers)
        ])
        self.seqTransDecoder = DecoderLayerStack(decoderstack)
        self.final_layer = nn.Linear(latent_dim, nfeats)
        self.save_attn_maps = False
        self.attn_save_path = "attn_maps_output"
        self.attn_map_counter = 0
        
        # ==== Contrastive heads (inside model; Teacher copies these weights) ====
        self.contrastive_proj_dim = kwargs.get('contrastive_proj_dim', 256)
        self.contrastive_temperature = kwargs.get('contrastive_temperature', 0.07)
        # ★ 新增: 分别的温度
        self.contrastive_temperature_music = kwargs.get('contrastive_temperature_music', 0.05)
        self.contrastive_temperature_text  = kwargs.get('contrastive_temperature_text',  0.07)
        self.contrastive_w_music = kwargs.get('contrastive_w_music', 0.1)
        self.contrastive_w_text  = kwargs.get('contrastive_w_text',  0.1)
        self.proj_mus = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(),
            nn.Linear(latent_dim, self.contrastive_proj_dim)
        )
        self.proj_txt = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(),
            nn.Linear(latent_dim, self.contrastive_proj_dim)
        )
        self.proj_mot = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(),
            nn.Linear(latent_dim, self.contrastive_proj_dim)
        )
        # ★ 新增：仅用于“对比分支”的音乐适配器，生成 forward 不使用
        self.cond_norm = nn.LayerNorm(cond_feature_dim)
        self.music_attn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.Tanh(),
            nn.Linear(latent_dim, 1)
        )
        self.music_adapter = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 16, bias=False),
            nn.GELU(),
            nn.Linear(16, latent_dim, bias=False)
        )
        nn.init.zeros_(self.music_adapter[-1].weight)        # 零初始化最后一层
        self.music_adapter_scale = nn.Parameter(torch.tensor(0.1))
        
        self.text_encoder = nn.ModuleList([
                TransformerEncoderLayer(d_model=latent_dim, nhead=num_heads, dim_feedforward=ff_size, dropout=dropout, activation=activation, rotary=self.text_rotary, norm_first=True)
                for _ in range(2)
            ])
        
        if self.contrastive:
        
            self.contrastive_proj_dim = kwargs.get('contrastive_proj_dim', 256)
            self.proj_mus = nn.Sequential(
                nn.Linear(latent_dim, latent_dim), nn.ReLU(inplace=True),
                nn.Linear(latent_dim, self.contrastive_proj_dim)
            )
            self.proj_txt = nn.Sequential(
                nn.Linear(latent_dim, latent_dim), nn.ReLU(inplace=True),
                nn.Linear(latent_dim, self.contrastive_proj_dim)
            )
            self.proj_mot = nn.Sequential(
                nn.Linear(latent_dim, latent_dim), nn.ReLU(inplace=True),
                nn.Linear(latent_dim, self.contrastive_proj_dim)
            )

            # 2) 可学习温度
            self.logit_scale_mus = nn.Parameter(torch.tensor(np.log(1/0.07), dtype=torch.float32))
            self.logit_scale_txt = nn.Parameter(torch.tensor(np.log(1/0.07), dtype=torch.float32))

            # 3) 多尺度池化融合与注意力向量
            self.pool_fuse_mus = nn.Linear(latent_dim * 3, latent_dim)
            self.pool_fuse_txt = nn.Linear(latent_dim * 3, latent_dim)
            self.pool_fuse_mot = nn.Linear(latent_dim * 3, latent_dim)
            self.attn_vec_mus = nn.Parameter(torch.randn(latent_dim))
            self.attn_vec_txt = nn.Parameter(torch.randn(latent_dim))
            self.attn_vec_mot = nn.Parameter(torch.randn(latent_dim))

            # 4) 负样本队列（只维护 motion 队列）
            K = kwargs.get('contrastive_queue_size', 65536)
            D = self.contrastive_proj_dim
            self.register_buffer('queue_mot', F.normalize(torch.randn(D, K), dim=0))
            self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

            # 5) EMA teacher（深拷贝自身并冻结）
            from copy import deepcopy
            self.teacher = deepcopy(self).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            # EMA 动量
            self.ema_momentum = kwargs.get('ema_momentum', 0.999)
        
            self._apply_train_freeze()
            
        elif (self.finetune and self.contrastive is False):
            #self.en_control_net = EncoderControlNetGlobal(d_model=self.hierarchical_motion_encoder.global_dim, nhead=num_heads, ff_size=ff_size, num_layers_out=len(self.hierarchical_motion_encoder.global_encoder), dropout=dropout, activation=activation, k_first=2, rotary=self.hierarchical_motion_encoder.rot_global)
            self.de_control_net = DecoderControlNet(self.seqTransDecoder.stack, k_first=8)
            self.text_cls_mlp = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, latent_dim))
            for n, p in self.named_parameters():
                p.requires_grad_(False)
            for p in self.text_cls_mlp.parameters(): p.requires_grad_(True)
            #for p in self.en_control_net.parameters(): p.requires_grad_(True)
            for p in self.de_control_net.parameters(): p.requires_grad_(True)
            
    def _apply_train_freeze(self):
        for _, p in self.named_parameters():
            p.requires_grad_(False)
        allow_prefixes = [
            "hierarchical_motion_encoder",
            "text_encoder",
            "text_projection",
            "proj_mus", "proj_txt", "proj_mot",
            "cond_norm",
            "music_attn",
            "music_adapter",
            "music_adapter_scale",
        ]

        # 再按前缀解冻
        for n, p in self.named_parameters():
            if any(n.startswith(pref) for pref in allow_prefixes):
                p.requires_grad_(True)
        
    def guided_forward(self, x, cond_embed, times, text, cls_token, guidance_weight):
        unc = self.forward(x, cond_embed, times, text, cls_token, cond_drop_prob=1)
        conditioned = self.forward(x, cond_embed, times, text, cls_token, cond_drop_prob=0)
        return unc + (conditioned - unc) * guidance_weight

    def text_mask_cond(self, cond, force_mask=False):
        self.text_mask_prob = 0.1
        if force_mask: return torch.zeros_like(cond)
        elif self.training and self.text_mask_prob > 0:
            mask = torch.bernoulli(torch.ones_like(cond[..., 0]) * self.text_mask_prob)
            mask = rearrange(mask, "b l -> b l 1")
            return cond * (1. - mask)
        else: return cond

    def bert_encode_text(self, raw_text):
        enc_text, mask = self.clip_model(raw_text)
        mask = ~mask
        return enc_text, mask
    
    def _prepare_text(self, text, device):
        if text is None or (isinstance(text, str) and len(text.strip()) == 0):
            return self.null_text_embed.to(device), torch.ones(1, 1, dtype=torch.bool, device=device)
        tokens, mask = text
        tokens = self.text_projection(tokens)
        tokens = self.abs_pos_encoding(tokens)
        return tokens, mask

    def forward(
        self, x: Tensor, 
        cond_embed: Tensor, 
        times: Tensor,  
        text: Tensor, 
        cls_g:Tensor,
        cond_drop_prob: float = 0.0
    ):
        if self.save_attn_maps and self.training:
            print("Warning: save_attn_maps is True during training mode. Disabling to avoid saving excessive files.")
            self.save_attn_maps = False
        
        batch_size, device = x.shape[0], x.device
        keep_mask = prob_mask_like((batch_size,), 1 - cond_drop_prob, device=device)
        keep_mask_embed = rearrange(keep_mask, "b -> b 1 1")
        keep_mask_hidden = rearrange(keep_mask, "b -> b 1")
        cond_tokens = self.cond_basic(cond_embed)
        cond_tokens = self.cond_mlp_basic(cond_tokens)
        null_cond_embed = self.null_cond_embed.to(cond_tokens.dtype)
        cond_tokens = torch.where(keep_mask_embed, cond_tokens, null_cond_embed)
        cls_tokens = self.text_mlp(cls_g)
        mean_pooled_cond_tokens = cond_tokens.mean(dim=-2)
        cond_hidden = self.non_attn_cond_projection(mean_pooled_cond_tokens)
        t_hidden = self.time_mlp(times)
        t, t_tokens = self.to_time_cond(t_hidden), self.to_time_tokens(t_hidden)
        null_cond_hidden = self.null_cond_hidden.to(t.dtype)
        cond_hidden = torch.where(keep_mask_hidden, cond_hidden, null_cond_hidden)
        t += cond_hidden
        cls_tokens = cls_tokens.unsqueeze(1)
        c = torch.cat((cond_tokens, cls_tokens, t_tokens), dim=-2)
        cond_tokens = self.norm_cond(c)
        #global_control_fn = self.en_control_net if self.finetune else None
        x_encoded = self.hierarchical_motion_encoder(x, global_control_fn=None)
        x_encoded = self.abs_pos_encoding(x_encoded)
        
        if self.finetune:
            enc_text = self.bert_encode_text(text)
            text_tokens, text_mask = self._prepare_text(enc_text, device)
            for layer in self.text_encoder:
                text_tokens = layer(text_tokens, src_key_padding_mask=text_mask)
            text_tokens = self.text_mask_cond(text_tokens)

            de_control = self.de_control_net(x_encoded, text_tokens, t, cls_g = None, memory_key_padding_mask=text_mask)
            y = self.seqTransDecoder(x_encoded, cond_tokens, t, cls_g, control=de_control, parent_model=self)
        else:
            y = self.seqTransDecoder(x_encoded, cond_tokens, t, cls_g, parent_model=self)
        
        if self.save_attn_maps and not self.training:
             self.attn_map_counter += 1
        
        output = self.final_layer(y)
        return output
