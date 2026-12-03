"""TeMuDance hierarchical motion encoder, extracted from Git_TeMu/TeMuDance.

Parameter names and default body-part widths preserve the original encoder layout.
The optional part_dims argument is used for small CPU verification models.
"""
from typing import Callable, List, Optional, Union
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from einops import rearrange
from .rotary import RotaryEmbedding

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
    def __init__(self, nfeats: int, latent_dim: int, num_heads: int, ff_size: int, dropout: float, activation: Callable, use_rotary: bool, part_dims=None):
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
        DIMS = dict(part_dims) if part_dims is not None else DIMS
        if set(DIMS) != set(GROUPS):
            raise ValueError("part_dims must specify exactly the seven body groups")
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
