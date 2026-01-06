# ===================== Tri-modal Alignment Head =====================

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
from torch import Tensor
from torch.nn import functional as F

class AttentionPool1D(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)
    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B,T,C]; pad_mask: [B,T] True=PAD
        s = self.score(x).squeeze(-1)
        if pad_mask is not None:
            s = s.masked_fill(pad_mask, float('-inf'))
        w = torch.softmax(s, dim=1)
        return (w.unsqueeze(-1) * x).sum(dim=1)  # [B,C]

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(),
            nn.Linear(in_dim, out_dim)
        )
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)

class MemoryQueue(nn.Module):
    def __init__(self, dim: int, K: int = 8192, device: Optional[torch.device] = None):
        super().__init__()
        device = device or torch.device('cpu')
        self.K = K
        self.register_buffer('queue', F.normalize(torch.randn(K, dim, device=device), dim=-1))
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long, device=device))
    @torch.no_grad()
    def enqueue(self, z: torch.Tensor):
        z = F.normalize(z.detach(), dim=-1)
        B = z.size(0)
        ptr = int(self.ptr.item())
        end = ptr + B
        if end <= self.K:
            self.queue[ptr:end] = z
        else:
            first = self.K - ptr
            self.queue[ptr:] = z[:first]
            self.queue[:end % self.K] = z[first:]
        self.ptr[0] = (ptr + B) % self.K
    def get(self): return self.queue

class InfoNCEWithQueue(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        # τ 可学习：logit_scale = 1/τ
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
    def _one_dir(self, a, b, neg_bank=None):
        a = F.normalize(a, dim=-1); b = F.normalize(b, dim=-1)
        scale = self.logit_scale.exp().clamp(1e-3, 100.0)
        pos = (a * b).sum(dim=-1, keepdim=True)               # [B,1]
        neg = (a @ (neg_bank.t() if neg_bank is not None else b.t()))  # [B,K]或[B,B]
        logits = torch.cat([pos, neg], dim=1) * scale
        labels = torch.zeros(a.size(0), dtype=torch.long, device=a.device)
        return F.cross_entropy(logits, labels)
    def forward(self, a, b, bank_a=None, bank_b=None):
        return 0.5 * (self._one_dir(a, b, bank_b) + self._one_dir(b, a, bank_a))

class TriModalAlignerV2(nn.Module):
    """
    用你的 DanceDecoder 作为 backbone（不改 forward），专门训练三模态对齐：
      - Motion: HierarchicalMotionEncoder(x) -> pool -> proj
      - Music : cond_basic(cond) -> cond_mlp_basic -> pool -> proj
      - Text  : BERT -> text_projection -> (对齐器自带) 2层小Transformer -> (optional gate) -> pool -> proj
    """
    def __init__(
        self,
        backbone: DanceDecoder,          # 传入已构建的 DanceDecoder 实例（finetune=False 即可）
        latent_dim: int = 512,
        out_dim: int = 512,
        nhead: int = 4,
        ff_size: int = 1024,
        dropout: float = 0.1,
        use_text_gate: bool = True,
        queue_size: int = 8192,
        freeze_backbone: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.latent_dim = latent_dim
        self.use_text_gate = use_text_gate

        # 池化与投影
        self.pool_mot = AttentionPool1D(latent_dim)
        self.pool_mus = AttentionPool1D(latent_dim)
        self.pool_txt = AttentionPool1D(latent_dim)

        self.proj_mot = ProjectionHead(latent_dim, out_dim)
        self.proj_mus = ProjectionHead(latent_dim, out_dim)
        self.proj_txt = ProjectionHead(latent_dim, out_dim)

        # 文本的小编码层（对齐器自带，避免动 backbone）
        # 共享 backbone.text_projection 权重；对齐器内部的 Transformer 层是新的可训练参数
        self.text_encoder = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=latent_dim, nhead=nhead,
                dim_feedforward=ff_size, dropout=dropout,
                activation=F.gelu,
                rotary=None,     # 对齐器文本路径可用绝对PE，和 backbone.abs_pos_encoding 一致
                norm_first=True
            ) for _ in range(2)
        ])

        # InfoNCE + 队列
        device = device or next(backbone.parameters()).device
        self.contrast = InfoNCEWithQueue(temperature=0.07)
        self.bank_mus = MemoryQueue(out_dim, queue_size, device=device)
        self.bank_txt = MemoryQueue(out_dim, queue_size, device=device)
        self.bank_mot = MemoryQueue(out_dim, queue_size, device=device)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    # ---------- Encoders → Globals ----------
    @torch.no_grad()
    def motion_tokens(self, motion_full: torch.Tensor,
                      pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # [B,T,latent_dim]
        x_latent = self.backbone.hierarchical_motion_encoder(
            motion_full,
            global_control_fn=None  # 对齐阶段不走 control
        )
        x_latent = self.backbone.abs_pos_encoding(x_latent)
        return x_latent

    def motion_global(self, motion_full: torch.Tensor,
                      pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        zt = self.motion_tokens(motion_full, pad_mask)       # [B,T,C]
        g  = self.pool_mot(zt, pad_mask)                     # [B,C]
        return self.proj_mot(g)                               # [B,D]

    def music_global(self, cond_embed: torch.Tensor,
                     pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 你的新版：cond_embed 维度就是 cond_feature_dim (=193)
        cond_tokens = self.backbone.cond_mlp_basic(self.backbone.cond_basic(cond_embed))  # [B,T,C]
        g = self.pool_mus(cond_tokens, pad_mask)
        return self.proj_mus(g)

    def _text_tokens_from_raw(self, raw_text: List[str], device) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens, mask = self.backbone.bert_encode_text(raw_text)  # (B,L,768), (B,L) bool(False=valid)
        mask = mask.to(device)
        tok  = self.backbone.text_projection(tokens.to(device))  # -> [B,L,C]
        tok  = self.backbone.abs_pos_encoding(tok)
        # 过对齐器自带的2层文本encoder（不动 backbone）
        for layer in self.text_encoder:
            tok = layer(tok, src_key_padding_mask=mask)
        if self.use_text_gate:
            tok = tok * torch.sigmoid(self.backbone.text_gate)
        return tok, mask

    def text_global(self, raw_text: List[str], device, mask_override: Optional[torch.Tensor]=None) -> torch.Tensor:
        tok, mask = self._text_tokens_from_raw(raw_text, device)
        if mask_override is not None: mask = mask_override.to(tok.device)
        g = self.pool_txt(tok, mask)    # [B,C]
        return self.proj_txt(g)         # [B,D]

    # ---------- Losses ----------
    def loss_music_motion(self, cond_embed: torch.Tensor, motion_full: torch.Tensor,
                          mus_mask: Optional[torch.Tensor] = None,
                          mot_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        z_mus = self.music_global(cond_embed, mus_mask)      # [B,D]
        z_mot = self.motion_global(motion_full, mot_mask)    # [B,D]
        loss  = self.contrast(z_mus, z_mot,
                              bank_a=self.bank_mus.get(),
                              bank_b=self.bank_mot.get())
        self.bank_mus.enqueue(z_mus); self.bank_mot.enqueue(z_mot)
        return loss

    def loss_text_motion(self, raw_text: List[str], motion_full: torch.Tensor,
                         mot_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        device = motion_full.device
        z_txt = self.text_global(raw_text, device)           # [B,D]
        z_mot = self.motion_global(motion_full, mot_mask)    # [B,D]
        loss  = self.contrast(z_txt, z_mot,
                              bank_a=self.bank_txt.get(),
                              bank_b=self.bank_mot.get())
        self.bank_txt.enqueue(z_txt); self.bank_mot.enqueue(z_mot)
        return loss

    # ---------- Inference helpers ----------
    @torch.no_grad()
    def encode_motion(self, motion_full: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
        return F.normalize(self.motion_global(motion_full, pad_mask), dim=-1)
    @torch.no_grad()
    def encode_music(self, cond_embed: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
        return F.normalize(self.music_global(cond_embed, pad_mask), dim=-1)
    @torch.no_grad()
    def encode_text(self, raw_text: List[str]):
        device = next(self.parameters()).device
        return F.normalize(self.text_global(raw_text, device), dim=-1)

@torch.no_grad()
def build_motion_index(backbone: DanceDecoder, aligner: TriModalAlignerV2,
                       motions: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
    """
    构建简单的 motion 索引（cos 相似度检索）
    motions: [N,T,319]
    """
    device = next(backbone.parameters()).device
    aligner.eval()
    Z = []
    B = 32
    for i in range(0, motions.size(0), B):
        m = motions[i:i+B].to(device)
        pm = None if pad_mask is None else pad_mask[i:i+B].to(device)
        z = aligner.encode_motion(m, pm)  # [B,D]
        Z.append(z.cpu())
    Z = torch.cat(Z, dim=0)  # [N,D]

    def search_by_text(raw_text: List[str], topk: int = 10):
        zq = aligner.encode_text(raw_text).cpu()   # [1,D] or [B,D]
        sims = (zq @ Z.t()).squeeze(0)
        vals, idx = sims.topk(k=min(topk, Z.size(0)))
        return idx, vals

    def search_by_music(cond_embed_query: torch.Tensor, topk: int = 10):
        zq = aligner.encode_music(cond_embed_query.to(device)).cpu()
        sims = (zq @ Z.t()).squeeze(0)
        vals, idx = sims.topk(k=min(topk, Z.size(0)))
        return idx, vals

    return {'Z_mot': Z, 'search_by_text': search_by_text, 'search_by_music': search_by_music}
