from torch import nn
from .alignment import AlignmentEncoders
import torch

class TemporalAlignment(AlignmentEncoders):
    def __init__(self, config, text_backbone=None):
        super().__init__(config, text_backbone)
        width = config.get("latent_dim", 512)
        self.temporal_music = nn.Sequential(nn.LayerNorm(width))
        self.time_conv = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2, groups=width),
            nn.GELU(), nn.Conv1d(width, width, 3, padding=2, dilation=2, groups=width),
            nn.GELU(), nn.Conv1d(width, width, 1))
        nn.init.normal_(self.time_conv[-1].weight, std=0.002)
        nn.init.zeros_(self.time_conv[-1].bias)

    def music(self, inputs, padding_mask):
        tokens = self.cond_mlp_basic(self.cond_basic(inputs))
        masked = self.temporal_music(tokens).masked_fill(padding_mask[..., None], 0)
        temporal = self.time_conv(masked.transpose(1, 2)).transpose(1, 2)
        return self._pool(tokens + temporal, padding_mask, "mus")

    def motion(self, inputs, padding_mask):
        # The inherited leg encoders consume two contiguous channels per side.
        # Source order is L ankle, R ankle, L foot, R foot.
        inputs = torch.cat((inputs[..., [0, 2, 1, 3]], inputs[..., 4:]), dim=-1)
        return super().motion(inputs, padding_mask)
