# text_backbones.py
# -*- coding: utf-8 -*-
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTokenizer, CLIPTextModel

class BasePhraseEncoder(nn.Module):
    """
    统一接口：encode(List[str], device) -> [N, D]；属性 out_dim 表示输出维度
    """
    out_dim: int
    def encode(self, phrases: List[str], device) -> torch.Tensor:
        raise NotImplementedError

class HfClipPhraseEncoder(BasePhraseEncoder):
    """
    用 HuggingFace 的 CLIP 文本塔（默认 openai/clip-vit-large-patch14）做短语编码。
    """
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", freeze: bool = True):
        super().__init__()
        self.tok = CLIPTokenizer.from_pretrained(model_name)
        self.txt = CLIPTextModel.from_pretrained(model_name)
        if freeze:
            for p in self.txt.parameters():
                p.requires_grad = False
        self.out_dim = self.txt.config.hidden_size

    @torch.no_grad()
    def encode(self, phrases: List[str], device) -> torch.Tensor:
        if len(phrases) == 0:
            return torch.zeros(0, self.out_dim, device=device)
        batch = self.tok(phrases, padding=True, truncation=True, return_tensors="pt").to(device)
        out = self.txt(**batch)                          # last_hidden_state: [N, L, D]
        h = out.last_hidden_state
        mask = batch.attention_mask.float().unsqueeze(-1)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)  # 有效 token 均值池化
        return F.normalize(pooled, dim=-1)              # [N, D]
