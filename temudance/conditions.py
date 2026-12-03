"""Explicit text schedules. Frames are zero-based, with an exclusive end."""
from dataclasses import dataclass
import math
import torch

JOINT_GROUPS = {
    'left_arm':[13,16,18,20], 'right_arm':[14,17,19,21],
    'left_hand':list(range(22,37)), 'right_hand':list(range(37,52)),
    'left_leg':[1,4,7,10], 'right_leg':[2,5,8,11],
    'trunk':[0,3,6,9,12,15],
}


def feature_mask(parts, device=None):
    result = torch.zeros(319, device=device)
    if not parts or parts == ['all']:
        return torch.ones(319, device=device)
    for part in parts:
        if part == 'root':
            result[4:13] = 1
        elif part in JOINT_GROUPS:
            for joint in JOINT_GROUPS[part]: result[7+joint*6:13+joint*6] = 1
            if part == 'left_leg': result[[0,2]] = 1
            if part == 'right_leg': result[[1,3]] = 1
        else:
            raise ValueError(f'Unknown body part: {part}; use all, root, or {list(JOINT_GROUPS)}')
    return result


@dataclass
class Condition:
    tokens: torch.Tensor             # [B,S,L,D], aligned text tokens, frozen
    padding: torch.Tensor            # [B,S,L], True = pad
    semantic: torch.Tensor           # [B,S,E], same embedding used by alignment
    weights: torch.Tensor            # [B,S,T,319], temporal/body masks
    texts: list

    def dropped(self, keep):
        return Condition(self.tokens, self.padding, self.semantic,
                         self.weights * keep[:,None,None,None], self.texts)


def temporal_weights(start, end, frames, fade, device):
    if not (0 <= start < end <= frames) or fade < 0:
        raise ValueError(f'Invalid interval [{start},{end}) for {frames} frames or negative fade')
    w = torch.zeros(frames, device=device)
    w[start:end] = 1
    fade = min(fade, (end-start)//2)
    if fade:
        ramp = .5 - .5*torch.cos(torch.linspace(0, math.pi, fade+2, device=device)[1:-1])
        w[start:start+fade] = ramp
        w[end-fade:end] = ramp.flip(0)
    return w


@torch.no_grad()
def encode_conditions(aligner, schedules, frames=120, fade=6):
    if not schedules: raise ValueError('Empty batch')
    device = next(aligner.parameters()).device
    slots = max(1, max(map(len,schedules)))
    texts, weights = [], torch.zeros(len(schedules),slots,frames,319,device=device)
    for b, schedule in enumerate(schedules):
        for s in range(slots):
            spec = schedule[s] if s < len(schedule) else {}
            text = spec.get('text','').strip(); texts.append(text)
            if not text: continue
            strength = float(spec.get('strength',1))
            if not math.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError('Per-segment strength must be in [0,1]; use text-guidance for CFG')
            w = temporal_weights(int(spec.get('start',0)),int(spec.get('end',frames)),
                                 frames,int(spec.get('fade',fade)),device)
            weights[b,s] = w[:,None] * feature_mask(spec.get('parts',['all']),device) * strength
    tokens, pad = aligner.text_tokens(texts)
    semantic = aligner._pool(tokens, pad, 'txt')
    return Condition(tokens.reshape(len(schedules),slots,*tokens.shape[1:]),
                     pad.reshape(len(schedules),slots,-1),semantic.reshape(len(schedules),slots,-1),
                     weights, texts)
