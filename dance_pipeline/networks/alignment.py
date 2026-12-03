"""Only the encoders used by contrastive learning; no diffusion or SMPL dependency."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .motion import HierarchicalMotionEncoder, TransformerEncoderLayer
from .rotary import RotaryEmbedding


class FrozenTextBackbone(nn.Module):
    def __init__(self, model_name, local_files_only=True, max_length=67):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.text_model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.text_model.requires_grad_(False)
        self.text_model.eval()
        self.max_length = max_length
        self.output_dim = self.text_model.config.hidden_size

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, texts):
        inputs = self.tokenizer(list(texts), padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt")
        device = next(self.text_model.parameters()).device
        inputs = inputs.to(device)
        return self.text_model(**inputs).last_hidden_state, ~inputs.attention_mask.bool()


def multi_pool(tokens, padding_mask, attention_vector, fuser):
    valid = ~padding_mask
    if not valid.any(dim=1).all():
        raise ValueError("Every sequence must contain at least one unpadded token")
    mean = (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
    maximum = tokens.masked_fill(padding_mask.unsqueeze(-1), float("-inf")).amax(1)
    scores = torch.einsum("btd,d->bt", tokens, attention_vector)
    weights = scores.masked_fill(padding_mask, float("-inf")).softmax(1)
    attention = torch.einsum("bt,btd->bd", weights, tokens)
    return fuser(torch.cat([mean, maximum, attention], dim=-1))


class AlignmentEncoders(nn.Module):
    """Original Stage-1 parameter names retained for explicit legacy initialization."""
    def __init__(self, config, text_backbone=None):
        super().__init__()
        dim = config.get("latent_dim", 512)
        heads = config.get("num_heads", 8)
        ff = config.get("ff_size", 1024)
        drop = config.get("dropout", 0.1)
        self.hierarchical_motion_encoder = HierarchicalMotionEncoder(
            nfeats=319, latent_dim=dim, num_heads=heads, ff_size=ff,
            dropout=drop, activation=F.gelu, use_rotary=True,
            part_dims=config.get("part_dims"))
        self.cond_basic = nn.Linear(705, dim)
        self.cond_mlp_basic = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.clip_model = text_backbone if text_backbone is not None else FrozenTextBackbone(
            config.get("text_model", "distilbert/distilbert-base-uncased"),
            config.get("local_files_only", True), config.get("text_max_length", 67))
        self.clip_model.requires_grad_(False)
        self.text_projection = nn.Linear(self.clip_model.output_dim, dim)
        self.text_encoder = nn.ModuleList([
            TransformerEncoderLayer(dim, heads, ff, drop, activation=F.gelu,
                                    rotary=RotaryEmbedding(dim=dim // heads))
            for _ in range(config.get("text_layers", 2))])
        for name in ("mot", "mus", "txt"):
            setattr(self, "proj_" + name, nn.Sequential(
                nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, config.get("projection_dim", 256))))
            setattr(self, "pool_fuse_" + name, nn.Linear(dim * 3, dim))
            setattr(self, "attn_vec_" + name, nn.Parameter(torch.randn(dim)))
        temperature = config.get("temperature", 0.07)
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.logit_scale_mus = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.logit_scale_txt = nn.Parameter(torch.tensor(math.log(1 / temperature)))

    def train(self, mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def _pool(self, tokens, mask, name):
        result = multi_pool(tokens, mask, getattr(self, "attn_vec_" + name),
                            getattr(self, "pool_fuse_" + name))
        return F.normalize(getattr(self, "proj_" + name)(result), dim=-1)

    def motion(self, inputs, padding_mask):
        tokens = self.hierarchical_motion_encoder(inputs, key_padding_mask=padding_mask)
        return self._pool(tokens, padding_mask, "mot")

    def music(self, inputs, padding_mask):
        tokens = self.cond_mlp_basic(self.cond_basic(inputs))
        return self._pool(tokens, padding_mask, "mus")

    def text_tokens(self, texts):
        tokens, mask = self.clip_model(texts)
        tokens = self.text_projection(tokens)
        for layer in self.text_encoder:
            tokens = layer(tokens, src_key_padding_mask=mask)
        return tokens, mask

    def text(self, texts):
        tokens, mask = self.text_tokens(texts)
        return self._pool(tokens, mask, "txt")
