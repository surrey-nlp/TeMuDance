import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def gather_keys(value):
    value = value.detach().contiguous()
    if world_size() == 1:
        return value
    gathered = [torch.empty_like(value) for _ in range(world_size())]
    dist.all_gather(gathered, value)
    return torch.cat(gathered)


def gather_queries(value):
    if world_size() == 1:
        return value
    from torch.distributed.nn.functional import all_gather

    return torch.cat(all_gather(value.contiguous()))


def symmetric_contrast(a, b, meta, log_scale, exclude_source=False):
    """Differentiable global-batch keys; skip ambiguous negatives in both directions.

    meta columns: group ID, source ID, start, end, normalized caption ID and optional verified action ID.
    A globally sampled FD batch normally has one window per song. For repeated
    songs we conservatively exclude all sibling windows. Fine within-song time
    discrimination is handled by the synchronization loss.
    """
    keys_a, keys_b = gather_queries(a), gather_queries(b)
    other = gather_keys(meta)
    gold = meta[:, :1] == other[:, 0]
    same_source = meta[:, 1:2] == other[:, 1]
    overlap = (meta[:, 2:3] < other[:, 3]) & (meta[:, 3:4] > other[:, 2])
    same_caption = (meta[:, 4:5] >= 0) & (meta[:, 4:5] == other[:, 4])
    ambiguous = same_source if exclude_source else same_source & overlap
    if meta.shape[1] > 5:
        same_action = (meta[:, 5:6] >= 0) & (meta[:, 5:6] == other[:, 5])
        ambiguous = ambiguous | same_action
    valid = gold | ~(ambiguous | same_caption)

    def direction(query, keys):
        score = (query.float() @ keys.float().T) * log_scale.clamp(max=math.log(100)).exp()
        return (
            score.masked_fill(~valid, -torch.inf).logsumexp(1)
            - score.masked_fill(~gold, -torch.inf).logsumexp(1)
        ).mean()

    return (direction(a, keys_b) + direction(b, keys_a)) / 2


def local_sync(encoder, batch, randomized):
    """Match disjoint crops from *the same* song; independently encode each crop.

    Starting both crop encoders at position zero prevents scoring an absolute
    position shortcut. Pool over short windows to allow a modest beat offset.
    Exclude near-identical/stationary crops using raw inputs, independently of
    current encoder scores. Validation returns a tie-aware correct count.
    """
    motion, music = batch["motion"], batch["music"]
    size, frames = motion.shape[:2]
    if frames < 2:
        return motion.sum() * 0, motion.new_zeros(()), motion.new_zeros(())
    width = min(24, max(1, frames // 3))
    valid = (~(batch["motion_mask"] | batch["music_mask"])).sum(1)
    half = valid // 2
    first = (half - width).clamp_min(0)
    last = (valid - half - width).clamp_min(0)
    if randomized:
        first = (torch.rand_like(first, dtype=torch.float32) * (first + 1)).long()
        last = (torch.rand_like(last, dtype=torch.float32) * (last + 1)).long()
    else:
        first, last = first // 2, last // 2
    idx = torch.stack((first, half + last), dim=1)[..., None] + torch.arange(width, device=motion.device)
    idx = idx.clamp_max(frames - 1)
    row = torch.arange(size, device=motion.device)[:, None, None]
    x, y = motion[row, idx].clone(), music[row, idx]
    if x.shape[-1] >= 7:
        x[..., 4:7] -= x[:, :, :1, 4:7].clone()

    def relative_distance(t):
        flat = t.float().flatten(2)
        return (flat[:, 1] - flat[:, 0]).norm(dim=1) / (
            flat[:, 1].norm(dim=1) + flat[:, 0].norm(dim=1)
        ).clamp_min(1e-8)

    usable = (valid >= 2 * width) & (relative_distance(x) > 0.01) & (relative_distance(y) > 0.01)
    mask = torch.zeros(size * 2, width, dtype=torch.bool, device=x.device)
    m = encoder.motion(x.flatten(0, 1), mask).reshape(size, 2, -1)
    a = encoder.music(y.flatten(0, 1), mask).reshape(size, 2, -1)
    sim = a.float() @ m.float().transpose(1, 2)

    def margin(s):
        return s.diagonal(dim1=1, dim2=2) - s.flip(2).diagonal(dim1=1, dim2=2)

    margins = torch.cat((margin(sim), margin(sim.transpose(1, 2))), dim=1)
    scale = encoder.logit_scale_mus.exp().clamp(max=100)
    sums = F.softplus(-margins * scale).mean(1).masked_fill(~usable, 0).sum()
    correct = ((margins > 1e-6).float() + 0.5 * (margins.abs() <= 1e-6)).mean(1)
    return sums, (correct * usable).sum(), usable.sum()


class AlignmentTraining(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, hml, fd, anchors=None):
        enc = self.encoder

        def text_pair(batch, direct=False):
            text = enc.text(batch["texts"])
            motion = enc.motion(batch["motion"], batch["motion_mask"])
            nce = symmetric_contrast(text, motion, batch["metadata"], enc.logit_scale_txt)
            # Anchors may only contain one verified action. A positive cosine
            # target still connects those two domains when all negatives are ambiguous.
            return nce + 0.25 * (1 - (text * motion).sum(1)).mean() if direct else nce

        text_loss = text_pair(hml)
        music_loss = symmetric_contrast(
            enc.music(fd["music"], fd["music_mask"]),
            enc.motion(fd["motion"], fd["motion_mask"]),
            fd["metadata"],
            enc.logit_scale_mus,
            exclude_source=True,
        )
        sync_sum, _, count = local_sync(enc, fd, randomized=True)
        counts = gather_keys(count.reshape(1))
        sync_loss = sync_sum * len(counts) / counts.sum().clamp_min(1)
        total = text_loss + music_loss + 0.35 * sync_loss
        terms = dict(text=text_loss, music=music_loss, sync=sync_loss)
        if anchors is not None:
            terms["anchor"] = text_pair(anchors, direct=True)
            total = total + 0.5 * terms["anchor"]
        return total, {k: v.detach() for k, v in terms.items()}
