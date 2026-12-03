"""x0-DDIM with independent music/text scales and exact observed-feature constraints."""
import math
import torch
from torch import nn


class DiffusionSchedule(nn.Module):
    def __init__(self, steps=1000):
        super().__init__()
        u = torch.arange(steps+1,dtype=torch.float64)/steps
        a = torch.cos((u+.008)/1.008*math.pi*.5).square()
        a = a/a[0]
        beta = (1-a[1:]/a[:-1]).clamp(max=.999)
        self.register_buffer('alpha', (1-beta).cumprod(0).float())

    def q_sample(self, clean, times, noise):
        a = self.alpha[times][:,None,None]
        return a.sqrt()*clean+(1-a).sqrt()*noise


@torch.no_grad()
def sample(model, schedule, music, genre, condition, *, steps=50, seed=1234,
           music_scale=1., text_scale=2., eta=0., known=None, known_mask=None,
           preserve_outside=True, proposal_seed=None, proposal_mask=None):
    if not 1 <= steps <= len(schedule.alpha): raise ValueError('Invalid DDIM step count')
    if not 0 <= eta <= 1 or not math.isfinite(text_scale) or not math.isfinite(music_scale):
        raise ValueError('Invalid guidance or eta')
    shape = (*music.shape[:2],319)
    if (known is None) != (known_mask is None): raise ValueError('Supply known and known_mask together')
    if known is not None:
        if tuple(known.shape)!=shape or tuple(known_mask.shape)!=shape or known_mask.dtype!=torch.bool:
            raise ValueError('known and boolean known_mask must both be [B,T,319]')
        if not torch.isfinite(known).all(): raise ValueError('Nonfinite constraints')
    generator = torch.Generator(device=music.device).manual_seed(seed)
    noise = torch.randn(shape,device=music.device,generator=generator)
    support = condition.weights.sum(1)>0 if condition is not None else None
    if proposal_seed is not None:
        if support is None or eta != 0:
            raise ValueError('Local noise proposals require a text condition and deterministic DDIM')
        mask = support if proposal_mask is None else proposal_mask
        if mask.shape!=noise.shape or mask.dtype!=torch.bool or (mask & ~support).any():
            raise ValueError('Proposal mask must lie within the requested features and time')
        other = torch.Generator(device=music.device).manual_seed(proposal_seed)
        varied = torch.randn(shape,device=music.device,generator=other)
        x = torch.where(mask, varied, noise)
    else:
        if proposal_mask is not None:
            raise ValueError('A proposal mask requires a proposal seed')
        x = noise.clone()
    preserve = preserve_outside and support is not None and not bool(support.all()) and text_scale!=0
    reference = noise.clone() if preserve else None
    times = torch.linspace(-1,len(schedule.alpha)-1,steps+1,device=music.device).long().flip(0)
    for index in range(steps):
        t, nxt = int(times[index]),int(times[index+1])
        ts = torch.full((shape[0],),t,device=x.device,dtype=torch.long)
        if known is not None:
            x = torch.where(known_mask,schedule.q_sample(known,ts,noise),x)
            if preserve: reference = torch.where(known_mask,schedule.q_sample(known,ts,noise),reference)
        x0 = model.guided(x,music,ts,genre,condition,music_scale,text_scale)
        if preserve:
            reference_x0 = model.guided(reference,music,ts,genre,None,music_scale,0)
            if known is not None: reference_x0 = torch.where(known_mask,known,reference_x0)
            x0 = torch.where(support,x0,reference_x0)
        if known is not None: x0 = torch.where(known_mask,known,x0)
        if not torch.isfinite(x0).all(): raise FloatingPointError(f'Nonfinite prediction at t={t}')
        if nxt < 0:
            x = x0; break
        a, an = schedule.alpha[t],schedule.alpha[nxt]
        eps = (x-a.sqrt()*x0)/(1-a).sqrt()
        sigma = eta*torch.sqrt(((1-a/an)*(1-an)/(1-a)).clamp_min(0))
        x = an.sqrt()*x0+(1-an-sigma.square()).clamp_min(0).sqrt()*eps
        if preserve:
            reference_eps = (reference-a.sqrt()*reference_x0)/(1-a).sqrt()
            reference = an.sqrt()*reference_x0+(1-an-sigma.square()).clamp_min(0).sqrt()*reference_eps
        if eta:
            step_noise = torch.randn(shape,device=x.device,generator=generator)
            x = x+sigma*step_noise
            if preserve: reference = reference+sigma*step_noise
        if preserve: x = torch.where(support,x,reference)
    return torch.where(known_mask,known,x) if known is not None else x
