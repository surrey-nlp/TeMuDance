"""Original DecoderControlNet: cloned decoder blocks and per-layer zero projections.

The trainable branch is the original class, not an output-space motion predictor.
Music priors stay frozen; gradients through the controlled decoder remain enabled.
"""
import torch
from torch import nn
from .network import DecoderControlNet


class ControlledDenoiser(nn.Module):
    def __init__(self, base, controller_config=None):
        super().__init__()
        cfg = dict(controller_config or {'type': 'original_controlnet'})
        if cfg.get('type') != 'original_controlnet' or set(cfg) - {'type', 'k_first'}:
            raise ValueError('Use controller={"type":"original_controlnet","k_first":8}. '
                             'The output-residual SemanticController has been removed.')
        self.base = base.requires_grad_(False).eval()
        layers = len(self.base.seqTransDecoder.stack)
        k_first = cfg.get('k_first', layers)
        if k_first != layers:
            raise ValueError('Keep one original ControlNet block for every decoder layer.')
        # Original construction copied layers with finetune=True. Load the music
        # prior first, then copy its pretrained weights and select that same FiLM
        # behavior in ControlNet (time only; text enters cross-attention).
        self.de_control_net = DecoderControlNet(self.base.seqTransDecoder.stack, k_first=k_first)
        for block in self.de_control_net.adaptor:
            block.finetune = True

    @property
    def controller(self):
        """Optimizer/checkpoint alias, without registering duplicate weights."""
        return self.de_control_net

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def prepare(self, x, music, times, genre, music_keep=None):
        if music_keep is None:
            music_keep = torch.ones(len(x), device=x.device, dtype=torch.bool)
        tok = self.base.cond_mlp_basic(self.base.cond_basic(music))
        tok = torch.where(music_keep[:,None,None], tok, self.base.null_cond_embed[:,:x.shape[1]])
        hidden = self.base.non_attn_cond_projection(tok.mean(1))
        hidden = torch.where(music_keep[:,None], hidden, self.base.null_cond_hidden)
        th = self.base.time_mlp(times)
        time = self.base.to_time_cond(th) + hidden
        memory = self.base.norm_cond(torch.cat((tok,self.base.text_mlp(genre)[:,None],
                                                self.base.to_time_tokens(th)),dim=1))
        motion = self.base.abs_pos_encoding(self.base.hierarchical_motion_encoder(x))
        return motion, memory, time

    def layer_controls(self, motion, time, condition):
        b, frames, dim = motion.shape
        slots = condition.tokens.shape[1]
        if condition.tokens.shape[-1] != dim:
            raise ValueError('Aligned text tokens must have the original decoder width.')
        controls = self.de_control_net(
            motion[:,None].expand(-1,slots,-1,-1).reshape(b*slots,frames,dim),
            condition.tokens.flatten(0,1),
            time[:,None].expand(-1,slots,-1).reshape(b*slots,dim),
            cls_g=None, memory_key_padding_mask=condition.padding.flatten(0,1))
        # Temporal gates act on original hidden controls. Body feature masks are
        # enforced by the sampler: hidden channels are not anatomical joints.
        weights = condition.weights.amax(-1,keepdim=True)
        denominator = weights.sum(1).clamp_min(1)
        return [(c.reshape(b,slots,frames,dim)*weights).sum(1)/denominator for c in controls]

    def decode(self, motion, memory, time, genre, controls=None):
        if controls is None:
            with torch.no_grad():
                h = self.base.seqTransDecoder(motion,memory,time,genre,parent_model=self.base)
                return self.base.final_layer(h)
        # Original injection order: SA, music CA, genre/time FiLM FFN, +control[i].
        # finetune=False on the frozen base selects the same FiLM path as the
        # original controlled decoder, without changing flags for null predictions.
        # This path must retain gradients through the frozen decoder to ControlNet.
        h = motion
        for i, block in enumerate(self.base.seqTransDecoder.stack):
            h = block(h,memory,time,genre,layer_idx=i,control=None,parent_model=self.base)
            h = h + controls[i]
        return self.base.final_layer(h)

    def prior(self, x, music, times, genre, music_keep=None):
        motion,memory,time = self.prepare(x,music,times,genre,music_keep)
        return self.decode(motion,memory,time,genre),motion,memory,time

    def forward(self, x, music, times, genre, condition=None, music_keep=None):
        motion,memory,time = self.prepare(x,music,times,genre,music_keep)
        controls = None if condition is None else self.layer_controls(motion,time,condition)
        return self.decode(motion,memory,time,genre,controls)

    def guided(self,x,music,times,genre,condition,music_scale=1.,text_scale=2.):
        motion,memory,time = self.prepare(x,music,times,genre)
        musical = self.decode(motion,memory,time,genre)
        if music_scale == 1:
            result = musical
        else:
            null = self.prior(x,music,times,genre,torch.zeros(len(x),dtype=torch.bool,device=x.device))[0]
            result = null + music_scale*(musical-null)
        if condition is not None and text_scale != 0:
            controlled = self.decode(motion,memory,time,genre,self.layer_controls(motion,time,condition))
            # CFG combines complete denoiser outputs. There is no learned output
            # residual head or replacement motion-generation branch.
            result = result + text_scale*(controlled-musical)
        return result
