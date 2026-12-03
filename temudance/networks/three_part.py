import torch
from torch import nn
from torch.nn import functional as F
from .network import TransformerEncoderLayer
from .rotary import RotaryEmbedding

class ThreePartMotionEncoder(nn.Module):
    """Original 576-wide root/body/hand encoder, for base3 checkpoints only."""
    def __init__(self, latent=512, heads=8, ff=1024, drop=.1):
        super().__init__()
        self.rotary_part=RotaryEmbedding(dim=192//heads)
        self.rotary_global=RotaryEmbedding(dim=576//heads)
        self.root_projection=nn.Linear(7,192)
        self.body_projection=nn.Linear(132,192)
        self.hand_projection=nn.Linear(180,192)
        def stack(dim,rope):
            return nn.Sequential(*[TransformerEncoderLayer(dim,heads,ff,drop,F.gelu,rotary=rope) for _ in range(2)])
        self.part_encoders=nn.ModuleDict({k:stack(192,self.rotary_part) for k in ['root','body','hand']})
        self.global_encoder=stack(576,self.rotary_global)
        self.final_projection=nn.Linear(576,latent)

    def forward(self,x,global_control_fn=None):
        if global_control_fn is not None:raise ValueError('Three-part legacy prior has no encoder control hook')
        parts=[self.part_encoders['root'](self.root_projection(x[...,:7])),
               self.part_encoders['body'](self.body_projection(x[...,7:139])),
               self.part_encoders['hand'](self.hand_projection(x[...,139:]))]
        return self.final_projection(self.global_encoder(torch.cat(parts,dim=-1)))
