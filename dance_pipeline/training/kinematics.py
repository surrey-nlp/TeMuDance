"""Differentiable 319-D SMPL-X FK, without PyTorch3D or licensed body models."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PARENTS = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    15,
    15,
    15,
    20,
    25,
    26,
    20,
    28,
    29,
    20,
    31,
    32,
    20,
    34,
    35,
    20,
    37,
    38,
    21,
    40,
    41,
    21,
    43,
    44,
    21,
    46,
    47,
    21,
    49,
    50,
    21,
    52,
    53,
]


def rotation_matrix(d6):
    a, b = d6[..., :3], d6[..., 3:]
    a = F.normalize(a, dim=-1, eps=1e-6)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1, eps=1e-6)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), dim=-2)


class ForwardKinematics(nn.Module):
    def __init__(self, skeleton):
        super().__init__()
        if Path(skeleton).suffix == ".npz":
            with np.load(skeleton, allow_pickle=False) as model:
                joints = model["J_regressor"] @ model["v_template"]
        else:
            joints = np.load(skeleton, allow_pickle=False)
        rest = torch.as_tensor(joints, dtype=torch.float32).reshape(55, 3)
        offsets = rest.clone()
        offsets[1:] -= rest[torch.tensor(PARENTS[1:])]
        self.register_buffer("offsets", offsets)

    def forward(self, motion):
        shape = motion.shape[:-1]
        local = rotation_matrix(motion[..., 7:].reshape(*shape, 52, 6))
        eye = torch.eye(3, device=motion.device, dtype=motion.dtype).expand(*shape, 3, 3, 3)
        local = torch.cat((local[..., :22, :, :], eye, local[..., 22:, :, :]), dim=-3)
        rotations, positions = [], []
        for j, parent in enumerate(PARENTS):
            if parent == -1:
                rotations.append(local[..., j, :, :])
                positions.append(motion[..., 4:7] + self.offsets[j])
            else:
                rotations.append(rotations[parent] @ local[..., j, :, :])
                positions.append(
                    positions[parent] + (rotations[parent] @ self.offsets[j, :, None]).squeeze(-1)
                )
        return torch.stack(positions, dim=-2)
