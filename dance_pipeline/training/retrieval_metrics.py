"""Ground-truth full-gallery retrieval. Nearest neighbors never define ground truth."""

import torch
from torch.utils.data import DataLoader
from .data import collate_pairs, to_device
from torch.nn import functional as F


@torch.no_grad()
def embedding_diagnostics(features):
    x = features.float()
    n = len(x)
    z = F.normalize(x, dim=-1)
    mean_cosine = ((z.sum(0).square().sum() - z.square().sum()) / (n * (n - 1))) if n > 1 else None
    return {
        "count": n,
        "dimension": x.shape[1],
        "variance_mean": float(x.var(0, unbiased=False).mean()),
        "mean_pairwise_cosine": float(mean_cosine) if mean_cosine is not None else None,
        "minimum_norm": float(x.norm(dim=-1).min()),
    }


@torch.no_grad()
def retrieval_metrics(query, gallery, query_ids, gallery_ids, chunk_size=256, device="cpu"):
    """Best annotated positive rank; negative ties rank ahead of positives.

    A query can have several relevant captions/motions, all identified by group_id.
    Memory is O(chunk_size * gallery_size), never the full query-gallery matrix.
    """
    if chunk_size <= 0 or len(query) == 0 or len(gallery) == 0:
        raise ValueError("Need positive chunk_size and nonempty query/gallery")
    if query.ndim != 2 or gallery.ndim != 2 or query.shape[1] != gallery.shape[1]:
        raise ValueError("Expected query/gallery matrices with the same embedding dimension")
    if len(query_ids) != len(query) or len(gallery_ids) != len(gallery):
        raise ValueError("Feature and ID counts differ")
    if not torch.isfinite(query).all() or not torch.isfinite(gallery).all():
        raise ValueError("Nonfinite embeddings")
    gallery = F.normalize(gallery.float(), dim=-1).to(device)
    gallery_ids = torch.as_tensor(gallery_ids, dtype=torch.long, device=device)
    query_ids = torch.as_tensor(query_ids, dtype=torch.long)
    ranks, positive_cosines, negative_cosines = [], [], []
    for start in range(0, len(query), chunk_size):
        q = F.normalize(query[start : start + chunk_size].float(), dim=-1).to(device)
        ids = query_ids[start : start + chunk_size].to(device)
        scores = q @ gallery.T
        positive = ids[:, None].eq(gallery_ids[None, :])
        if not positive.any(1).all():
            raise ValueError("A query has no annotated positive in the full gallery")
        best_positive = scores.masked_fill(~positive, float("-inf")).amax(1)
        rank = ((scores >= best_positive[:, None]) & ~positive).sum(1) + 1
        ranks.append(rank.cpu())
        positive_cosines.append((scores * positive).sum().cpu())
        negative_cosines.append((scores * ~positive).sum().cpu())
    ranks = torch.cat(ranks).float()
    # Compute counts without allocating the full mask again.
    unique, counts = torch.unique(gallery_ids.cpu(), return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    n_positive = sum(count_map[int(i)] for i in query_ids)
    n_negative = len(query) * len(gallery) - n_positive
    result = {f"R@{k}": float((ranks <= k).float().mean()) for k in (1, 5, 10)}
    result.update(
        MRR=float(ranks.reciprocal().mean()),
        MedR=float(ranks.quantile(0.5)),
        MeanR=float(ranks.mean()),
        query_count=len(query),
        gallery_count=len(gallery),
        positive_cosine=float(torch.stack(positive_cosines).sum() / n_positive),
        negative_cosine=float(torch.stack(negative_cosines).sum() / n_negative) if n_negative else None,
        tie_policy="all equally scoring negatives rank before the best positive",
    )
    return result


@torch.no_grad()
def encode_dataset(encoders, dataset, batch_size, device):
    features, counterpart, ids, other_ids = [], [], [], []
    for batch in DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_pairs
    ):
        batch = to_device(batch, device)
        motion = encoders.motion(batch["motion"], batch["motion_mask"])
        features.append(motion.cpu())
        ids.append(batch["ids"].cpu())
        if dataset.domain == "fd":
            counterpart.append(encoders.music(batch["music"], batch["music_mask"]).cpu())
            other_ids.append(batch["ids"].cpu())
        else:
            texts, text_ids = [], []
            for sample_id, captions in zip(batch["ids"].cpu().tolist(), batch["captions"]):
                texts.extend(captions)
                text_ids.extend([sample_id] * len(captions))
            for start in range(0, len(texts), batch_size):
                counterpart.append(encoders.text(texts[start : start + batch_size]).cpu())
            other_ids.append(torch.tensor(text_ids, dtype=torch.long))
    return torch.cat(features), torch.cat(counterpart), torch.cat(ids), torch.cat(other_ids)


def evaluate_alignment(encoders, hml, fd, batch_size=32, chunk_size=256, device="cpu", seed=1234):
    if hml.domain != "hml" or fd.domain != "fd":
        raise ValueError("Expected hml and fd datasets")
    was_training = encoders.training
    encoders.eval()
    try:
        hm, txt, hm_ids, txt_ids = encode_dataset(encoders, hml, batch_size, device)
        fm, mus, fm_ids, mus_ids = encode_dataset(encoders, fd, batch_size, device)
        pairs = {
            "text_to_motion": (txt, hm, txt_ids, hm_ids),
            "motion_to_text": (hm, txt, hm_ids, txt_ids),
            "music_to_motion": (mus, fm, mus_ids, fm_ids),
            "motion_to_music": (fm, mus, fm_ids, mus_ids),
        }
        results, shuffled = {}, {}
        generator = torch.Generator().manual_seed(seed)
        for name, (query, gallery, qi, gi) in pairs.items():
            results[name] = retrieval_metrics(query, gallery, qi, gi, chunk_size, device)
            permutation = torch.randperm(len(gallery), generator=generator)
            if len(gallery) > 1 and torch.equal(permutation, torch.arange(len(gallery))):
                permutation = permutation.roll(1)
            # Shuffle feature-to-ID association, leaving the annotated IDs fixed.
            shuffled[name] = retrieval_metrics(query, gallery[permutation], qi, gi, chunk_size, device)
        score = sum(value["R@1"] for value in results.values()) / 4
        return {
            "retrieval": results,
            "shuffled_gallery_control": shuffled,
            "selection_score_mean_R1": score,
            "diagnostics": {
                name: embedding_diagnostics(x)
                for name, x in [("hml_motion", hm), ("text", txt), ("fd_motion", fm), ("music", mus)]
            },
        }
    finally:
        encoders.train(was_training)
