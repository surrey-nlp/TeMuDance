from typing import Any, Callable, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
from torch import Tensor
from torch.nn import functional as F

# 假设这些模块已经存在于您的项目中
from .rotary import RotaryEmbedding
from .utils import PositionalEncoding, SinusoidalPosEmb, prob_mask_like
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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

        # PyTorch > 2.0's F.scaled_dot_product_attention is highly optimized
        # It handles masks internally. key_padding_mask needs to be a boolean tensor.
        if key_padding_mask is not None and key_padding_mask.dtype != torch.bool:
             # Assuming True means padding, which should be masked
             key_padding_mask = key_padding_mask.bool()

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask, # Should be None for self-attention in encoder
            dropout_p=self.dropout.p if self.training else 0.0,
        )

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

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
        # Correctly call the custom attention module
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
        norm_first=True,
        rotary=None,
    ):
        super().__init__()
        # Correctly initialize RoPEAttention without the 'batch_first' argument
        self.self_attn = RoPEAttention(d_model, nhead, dropout=dropout, rotary=rotary)
        self.multihead_attn = RoPEAttention(d_model, nhead, dropout=dropout, rotary=rotary)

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
        self, tgt, memory, t, text,
        tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None,
    ):
        x = tgt
        if self.norm_first:
            combined_condition = self.gated_units(t, text)
            x_1 = self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask)
            x = x + featurewise_affine(x_1, self.film1(t))
            x_2 = self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + featurewise_affine(x_2, self.film2(t))
            x_3 = self._ff_block(self.norm3(x))
            x = x + featurewise_affine(x_3, self.film3(combined_condition))
        else:
            # (Implementation for norm_first=False omitted for brevity)
            pass
        return x

    def _sa_block(self, x, attn_mask, key_padding_mask):
        x = self.self_attn(x=x, memory=None, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return self.dropout1(x)

    def _mha_block(self, x, mem, attn_mask, key_padding_mask):
        x = self.multihead_attn(x=x, memory=mem, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return self.dropout2(x)

    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

class DecoderLayerStack(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.stack = stack

    def forward(self, x, cond, t, text):
        for layer in self.stack:
            x = layer(x, cond, t, text)
        return x

class HierarchicalMotionEncoder(nn.Module):
    def __init__(self, nfeats, latent_dim, num_heads, ff_size, dropout, activation, use_rotary):
        super().__init__()
        self.root_feats_dim = 4 + 3
        self.body_feats_dim = 22 * 6
        self.hand_feats_dim = 30 * 6
        assert nfeats == self.root_feats_dim + self.body_feats_dim + self.hand_feats_dim

        part_latent_dim = 192
        global_input_dim = part_latent_dim * 3

        # --- CRITICAL FIX for RoPE dimension ---
        if use_rotary:
            assert part_latent_dim % num_heads == 0 and global_input_dim % num_heads == 0
            part_head_dim = part_latent_dim // num_heads
            global_head_dim = global_input_dim // num_heads
            self.rotary_part = RotaryEmbedding(dim=part_head_dim)
            self.rotary_global = RotaryEmbedding(dim=global_head_dim)
        else:
            self.rotary_part = None
            self.rotary_global = None

        self.root_projection = nn.Linear(self.root_feats_dim, part_latent_dim)
        self.body_projection = nn.Linear(self.body_feats_dim, part_latent_dim)
        self.hand_projection = nn.Linear(self.hand_feats_dim, part_latent_dim)

        self.part_encoders = nn.ModuleDict({
            'root': self._build_encoder_stack(2, part_latent_dim, num_heads, ff_size, dropout, activation, self.rotary_part),
            'body': self._build_encoder_stack(2, part_latent_dim, num_heads, ff_size, dropout, activation, self.rotary_part),
            'hand': self._build_encoder_stack(2, part_latent_dim, num_heads, ff_size, dropout, activation, self.rotary_part)
        })
        self.global_encoder = self._build_encoder_stack(2, global_input_dim, num_heads, ff_size, dropout, activation, self.rotary_global)
        self.final_projection = nn.Linear(global_input_dim, latent_dim)

    def _build_encoder_stack(self, num_layers, d_model, nhead, ff_size, dropout, activation, rotary):
        layers = [
            TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=ff_size,
                dropout=dropout, activation=activation, rotary=rotary
            ) for _ in range(num_layers)
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x_root = x[..., :self.root_feats_dim]
        x_body = x[..., self.root_feats_dim : self.root_feats_dim + self.body_feats_dim]
        x_hand = x[..., self.root_feats_dim + self.body_feats_dim :]

        h_root = self.root_projection(x_root)
        h_body = self.body_projection(x_body)
        h_hand = self.hand_projection(x_hand)

        h_root_enc = self.part_encoders['root'](h_root)
        h_body_enc = self.part_encoders['body'](h_body)
        h_hand_enc = self.part_encoders['hand'](h_hand)

        h_combined = torch.cat([h_root_enc, h_body_enc, h_hand_enc], dim=-1)
        h_global = self.global_encoder(h_combined)
        output = self.final_projection(h_global)
        return output

class DanceDecoder(nn.Module):
    def __init__(
        self, nfeats: int, seq_len: int = 150, latent_dim: int = 512,
        ff_size: int = 1024, num_layers: int = 4, num_heads: int = 4,
        dropout: float = 0.1, cond_feature_dim: int = 193,
        activation: Callable[[Tensor], Tensor] = F.gelu, use_rotary=True, **kwargs
    ) -> None:
        super().__init__()
        output_feats = nfeats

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

    def guided_forward(self, x, cond_embed, times, text, guidance_weight):
        unc = self.forward(x, cond_embed, times, text, cond_drop_prob=1)
        conditioned = self.forward(x, cond_embed, times, text, cond_drop_prob=0)
        return unc + (conditioned - unc) * guidance_weight


    def forward(
        self, x: Tensor, cond_embed: Tensor, times: Tensor, text: Tensor, cond_drop_prob: float = 0.0
    ):
        batch_size = x.shape[0]
        device = x.device

        x_encoded = self.hierarchical_motion_encoder(x)
        x_encoded = self.abs_pos_encoding(x_encoded)

        keep_mask = prob_mask_like((batch_size,), 1 - cond_drop_prob, device=device)
        keep_mask_embed = rearrange(keep_mask, "b -> b 1 1")
        keep_mask_hidden = rearrange(keep_mask, "b -> b 1")

        # Corrected conditional logic
        cond_tokens = self.cond_basic(cond_embed)
        cond_tokens = self.cond_mlp_basic(cond_tokens)

        null_cond_embed = self.null_cond_embed.to(cond_tokens.dtype)
        cond_tokens = torch.where(keep_mask_embed, cond_tokens, null_cond_embed)

        text_tokens = self.text_mlp(text)

        mean_pooled_cond_tokens = cond_tokens.mean(dim=-2)
        cond_hidden = self.non_attn_cond_projection(mean_pooled_cond_tokens)

        t_hidden = self.time_mlp(times)
        t = self.to_time_cond(t_hidden)
        t_tokens = self.to_time_tokens(t_hidden)

        null_cond_hidden = self.null_cond_hidden.to(t.dtype)
        cond_hidden = torch.where(keep_mask_hidden, cond_hidden, null_cond_hidden)
        t += cond_hidden

        text_tokens = text_tokens.unsqueeze(1)
        c = torch.cat((cond_tokens, text_tokens, t_tokens), dim=-2)
        cond_tokens = self.norm_cond(c)

        output = self.seqTransDecoder(x_encoded, cond_tokens, t, text)
        output = self.final_layer(output)
        return output
