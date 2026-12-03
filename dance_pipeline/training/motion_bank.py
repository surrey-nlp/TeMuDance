"""Bidirectional train-split motion retrieval. Encoding and ranking use motion only."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import read_manifest, load_array, resize_and_pad
from ..files import file_sha256
from .weights import load_encoder, verify_alignment_folds
from .kinematics import ForwardKinematics, PARENTS


FORMAT = "temudance-motion-pairs"
REVISION = 1
DIRECTIONS = ("fd2hml", "hml2fd")


def read_corpus(data, domain, limit, seed):
    """Keep each physical window once. Sample across recordings for limited diagnostics."""
    records = read_manifest(data / f"train_{domain}.jsonl")
    unique = {}
    for row in records:
        if row.get("split") != "train" or row["domain"] != domain or row.get("fps") != 30:
            raise ValueError(f"Expected a 30 fps train/{domain} window: {row['sample_id']}")
        if row["end"] - row["start"] > 120 or row["end"] <= row["start"] or "cache_file" in row:
            raise ValueError(f"Expected a bounded original motion window: {row['sample_id']}")
        identity = (row["motion"], row["start"], row["end"])
        if identity not in unique:
            unique[identity] = row
        elif domain == "hml":
            old = unique[identity]
            if old["source_id"] != row["source_id"]:
                raise ValueError(f"Conflicting source identities for {identity}")
            old["captions"] = list(dict.fromkeys(old["captions"] + row["captions"]))
    rows = list(unique.values())
    if limit and limit < len(rows):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["source_id"]].append(i)
        rng = random.Random(seed)
        buckets = list(groups.values())
        for bucket in buckets:
            rng.shuffle(bucket)
        chosen = []
        while len(chosen) < limit:
            rng.shuffle(buckets)
            for bucket in buckets:
                chosen.append(bucket.pop())
                if len(chosen) == limit:
                    break
            buckets = [g for g in buckets if g]
        rows = [rows[i] for i in sorted(chosen)]
    return rows


class MotionWindows(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        row = self.records[i]
        raw = load_array(row["motion"])[row["start"] : row["end"]]
        if raw.shape != (row["end"] - row["start"], 319):
            raise ValueError(f"Invalid source interval: {row['sample_id']}")
        x, mask = resize_and_pad(raw, 120)
        x[~mask, 4:7] -= x[:1, 4:7].clone()
        return x, mask


def body_coordinates(points, joints):
    hips = joints[..., 2, :] - joints[..., 1, :]
    x_axis = F.normalize(hips * hips.new_tensor([1, 0, 1]), dim=-1)
    up = hips.new_tensor([0, 1, 0]).expand_as(hips)
    z_axis = torch.cross(up, x_axis, dim=-1)
    basis = torch.stack((x_axis, up, z_axis), dim=-1)
    return points @ basis, z_axis


@torch.no_grad()
def phase_descriptor(joints, valid, fk):
    """Body-relative pose, root travel and signed changes across ordered motion phases."""
    joints = joints.float()
    b, frames = joints.shape[:2]
    joints_used = [15, 18, 19, 20, 21, 4, 5, 7, 8, 10, 11]
    rest = fk.offsets.clone()
    for i in range(1, len(PARENTS)):
        rest[i] += rest[PARENTS[i]]
    centered = joints[:, :, joints_used] - joints[:, :, 0:1]
    pose, facing = body_coordinates(centered, joints)
    neutral, _ = body_coordinates(rest[joints_used] - rest[0], rest)
    scale = fk.offsets[[4, 7]].norm(dim=-1).sum().clamp_min(0.01)
    pose = (pose - neutral) / scale
    root_delta = torch.diff(joints[:, :, 0], dim=1, prepend=joints[:, :1, 0])
    travel, _ = body_coordinates(root_delta.unsqueeze(-2), joints)
    travel = travel.squeeze(-2).cumsum(1) / scale
    dot = (facing[:, 1:] * facing[:, :-1]).sum(-1)
    cross = torch.cross(facing[:, :-1], facing[:, 1:], dim=-1)[..., 1]
    turn = F.pad(torch.atan2(cross, dot), (1, 0)).cumsum(1).unsqueeze(-1) / torch.pi
    wrist_distance = (joints[:, :, 20] - joints[:, :, 21]).norm(dim=-1, keepdim=True) / scale
    series = torch.cat((pose.flatten(2), travel, turn, wrist_distance), -1)
    length = valid.sum(1)
    if (length == 0).any():
        raise ValueError("No valid frames for motion descriptor")
    # Average nearby frames at seven evenly spaced phases, without padding leakage.
    centers = torch.linspace(0, 1, 7, device=joints.device)[None] * (length[:, None] - 1)
    taps = torch.arange(-2, 3, device=joints.device)
    idx = (centers.round().long()[..., None] + taps).clamp(min=0)
    idx = torch.minimum(idx, (length - 1)[:, None, None])
    knots = series[torch.arange(b, device=joints.device)[:, None, None], idx].mean(-2)

    def descriptor(t, floor):
        flat = t.flatten(1)
        # Bounded norm near rest: normalize noise only above a finite movement scale.
        scaled = flat / flat.norm(dim=1, keepdim=True).clamp_min(floor)
        inactivity = (1 - scaled.square().sum(1, keepdim=True)).clamp_min(0).sqrt()
        return torch.cat((scaled, inactivity), dim=1)

    posture = descriptor(knots, 0.4)
    delta = torch.cat((knots.diff(dim=1), knots[:, -1:] - knots[:, :1]), dim=1)
    direction = descriptor(delta, 0.35)
    return torch.cat((posture * 0.5, direction * (0.75**0.5)), dim=1)


@torch.inference_mode()
def encode(records, aligner, fk, device, batch_size, workers):
    vectors, phases = [], []
    for x, pad in DataLoader(MotionWindows(records), batch_size=batch_size, num_workers=workers):
        x, pad = x.to(device), pad.to(device)
        vectors.append(aligner.motion(x, pad).float().cpu())
        phases.append(phase_descriptor(fk(x), ~pad, fk).cpu())
    vectors, phases = torch.cat(vectors), torch.cat(phases)
    if not torch.isfinite(vectors).all() or not torch.isfinite(phases).all():
        raise ValueError("Nonfinite motion descriptors")
    return F.normalize(vectors, dim=1), phases


def densities(query, gallery, chunk, neighbors):
    """Exact CSLS neighborhood means on the original cosine, one query block at a time."""
    chunk = min(chunk, max(1, 4_000_000 // len(gallery)))
    kq, kg = min(neighbors, len(gallery)), min(neighbors, len(query))
    gallery_best = query.new_full((len(gallery), kg), -torch.inf)
    query_mean = []
    for x in query.split(chunk):
        s = x @ gallery.T
        query_mean.append(s.topk(kq, dim=1).values.mean(1))
        current = s.T.topk(min(kg, len(x)), dim=1).values
        gallery_best = torch.cat((gallery_best, current), dim=1).topk(kg, dim=1).values
    return torch.cat(query_mean), gallery_best.mean(1)


def group_index(records, device):
    ids = {}
    groups = [ids.setdefault(row["source_id"], len(ids)) for row in records]
    return torch.tensor(groups, device=device), len(ids)


def distinct_top(scores, groups, group_count, k):
    """Top k distinct source recordings, with lowest-index tie break within source."""
    rows, cols = scores.shape
    ids = groups[None].expand(rows, -1)
    best = scores.new_full((rows, group_count), -torch.inf)
    best.scatter_reduce_(1, ids, scores, reduce="amax")
    matches = scores == best.gather(1, ids)
    pos = torch.arange(cols, device=scores.device)[None].expand(rows, -1).masked_fill(~matches, cols)
    first = torch.full((rows, group_count), cols, dtype=torch.long, device=scores.device)
    first.scatter_reduce_(1, ids, pos, reduce="amin")
    # Stable order also makes exact duplicate-score margins deterministic.
    order = best.argsort(dim=1, descending=True, stable=True)[:, : min(k, group_count)]
    return first.gather(1, order)


@torch.no_grad()
def rank_direction(q, g, q_density, g_density, gr, methods, chunk, top_k):
    # Cap scores to ~16 MB per temporary fp32 matrix even in the reverse sweep.
    chunk = min(chunk, max(1, 4_000_000 // len(gr)))
    group, count = group_index(gr, q[0].device)
    out = {m: defaultdict(list) for m in methods}
    ref = defaultdict(list)
    for start in range(0, len(q[0]), chunk):
        cosine = q[0][start : start + chunk] @ g[0].T
        phase = q[1][start : start + chunk] @ g[1].T
        csls = 2 * cosine - q_density[start : start + chunk, None] - g_density[None]
        for name, similarity in (("cosine", cosine), ("csls", csls)):
            values, idx = similarity.max(dim=1)
            ref[name + "_index"].append(idx.cpu())
            ref[name + "_score"].append(values.cpu())
        for method in methods:
            scores = {
                "improved": lambda: 0.60 * csls + 0.15 * cosine + 0.25 * phase,
                "csls": lambda: csls,
                "cosine": lambda: cosine,
            }[method]()
            idx = distinct_top(scores, group, count, top_k)
            # CSLS/cosine top-1 must match unrestricted original top-1 even on exact cross-source ties.
            if method != "improved":
                original = scores.argmax(1)
                same = group[idx] == group[original][:, None]
                different = group[idx[:, 0]] != group[original]
                if different.any():
                    # stable group order can differ from lowest gallery index in a tie
                    has = same.any(1)
                    where = same.long().argmax(1)
                    repl = different & has
                    idx[repl, where[repl]] = idx[repl, 0].clone()
                idx[:, 0] = original
            for key, matrix in (("score", scores), ("csls", csls), ("phase", phase), ("cosine", cosine)):
                out[method][key].append(matrix.gather(1, idx).cpu())
            out[method]["index"].append(idx.cpu())
    return (
        {m: {k: torch.cat(v) for k, v in fields.items()} for m, fields in out.items()},
        {k: torch.cat(v) for k, v in ref.items()},
    )


def cycle_ranks(table, reverse, queries, max_cycle):
    """Count an exact cycle or an overlapping real window of the same motion (>half)."""
    top = table["index"][:, 0]
    reverse_idx = reverse["index"][top, :max_cycle]
    paths = {p: i for i, p in enumerate(dict.fromkeys(row["motion"] for row in queries))}
    source = torch.tensor([paths[row["motion"]] for row in queries])
    start = torch.tensor([row["start"] for row in queries])
    end = torch.tensor([row["end"] for row in queries])
    overlap = (
        end[:, None].minimum(end[reverse_idx]) - start[:, None].maximum(start[reverse_idx])
    ).clamp_min(0)
    shorter = (end - start)[:, None].minimum(end[reverse_idx] - start[reverse_idx])
    same = source[:, None] == source[reverse_idx]
    hit = same & (overlap * 2 >= shorter)
    return torch.where(hit.any(1), hit.long().argmax(1) + 1, 0)


def decide(table, reverse, queries, method, direction, settings):
    rank = cycle_ranks(table, reverse, queries, settings["cycle_k"])
    scores = table["score"]
    margin = scores[:, 0] - scores[:, 1] if scores.shape[1] > 1 else torch.zeros(len(scores))
    cosine = table["cosine"][:, 0]
    phase = table["phase"][:, 0]
    if method == "improved":
        ok = (
            (cosine >= settings["min_cosine"])
            & (phase >= settings["min_phase"])
            & (margin >= settings["margin"])
            & (rank > 0)
            & (scores.shape[1] >= 2)
        )
        strength = ((cosine + 1) / 2).clamp(0, 1) * ((phase + 1) / 2).clamp(0, 1)
        strength *= (margin / 0.05).clamp(0, 1) / rank.clamp_min(1).sqrt()
    else:
        threshold = settings[direction + "_csls"] if method == "csls" else settings["min_cosine"]
        ok = scores[:, 0] >= threshold
        strength = (scores[:, 0] - threshold).clamp(0, 1)
    table.update(
        cycle_rank=rank,
        margin=margin,
        accepted=ok,
        confidence=torch.where(ok, strength.clamp(0.01, 1), torch.zeros_like(strength)),
    )


def pair_rows(table, direction, fd, hml):
    pairs = []
    for query in table["accepted"].nonzero().flatten().tolist():
        match = int(table["index"][query, 0])
        fi, hi = (query, match) if direction == "fd2hml" else (match, query)
        f, h = fd[fi], hml[hi]
        score = float(table["score"][query, 0])
        pairs.append(
            dict(
                fd_name=f["sample_id"],
                hml_name=h["sample_id"],
                fd_index=fi,
                hml_index=hi,
                fd_source=f["source_id"],
                hml_source=h["source_id"],
                hml_text=h["captions"][0],
                sim=score,
                score=score,
                cosine=float(table["cosine"][query, 0]),
                phase=float(table["phase"][query, 0]),
                csls=float(table["csls"][query, 0]),
                confidence=float(table["confidence"][query]),
                margin=float(table["margin"][query]),
                cycle_rank=int(table["cycle_rank"][query]),
            )
        )
    return pairs


def hashes(data, alignment):
    return {
        "alignment": file_sha256(alignment),
        **{d: file_sha256(data / f"train_{d}.jsonl") for d in ("fd", "hml")},
    }


def source_hashes(fd, hml):
    paths = {row[key] for row in fd + hml for key in ("motion", "music", "music_basic") if key in row}
    result = {}
    for p in sorted(paths):
        stat = os.stat(p)
        checksum = file_sha256(p)
        after = os.stat(p)
        if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"File changed while fingerprinting: {p}")
        result[p] = {"sha256": checksum, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def check_source_files(files, verify_content=False):
    for p, expected in files.items():
        st = os.stat(p)
        if verify_content or st.st_size != expected["size"] or st.st_mtime_ns != expected["mtime_ns"]:
            if file_sha256(p) != expected["sha256"]:
                raise ValueError(f"Motion bank source file changed: {p}")


def load_motionbank(path, data, alignment, *, verify_content=False):
    b = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if b.get("format") != FORMAT or b.get("revision") != REVISION or b.get("split") != "train":
        raise ValueError("Expected a training motion bank")
    if b["hashes"] != hashes(Path(data), alignment):
        raise ValueError("Motion bank alignment or training manifests changed")
    check_source_files(b["source_files"], verify_content)
    return b


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
            tmp = Path(f.name)
            torch.save(value, f)
        os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def publish_method(common, rankings, method, path):
    t = rankings[method]
    fd = common["fd_records"]
    hml = common["hml_records"]
    settings = common["recipe"]
    decide(t["fd2hml"], t["hml2fd"], fd, method, "fd2hml", settings)
    decide(t["hml2fd"], t["fd2hml"], hml, method, "hml2fd", settings)
    pairs = {d: pair_rows(t[d], d, fd, hml) for d in DIRECTIONS}
    b = dict(common)
    b.update(
        method=method,
        rankings=rankings,
        candidates=t,
        pairs_fd2hml=pairs["fd2hml"],
        pairs_hml2fd=pairs["hml2fd"],
        pairs=pairs["fd2hml"],
    )
    for d, prefix in (("fd2hml", "fd_to_hml"), ("hml2fd", "hml_to_fd")):
        b[prefix + "_index"] = t[d]["index"][:, 0]
        b[prefix + "_sim"] = t[d]["score"][:, 0]
    publish(path, b)
    print(
        json.dumps(
            {"method": method, "output": str(path), "accepted": {d: len(pairs[d]) for d in DIRECTIONS}}
        ),
        flush=True,
    )


def build(args):
    data, alignment = Path(args.data).resolve(), Path(args.alignment).resolve()
    outputs = {args.method: Path(args.output).resolve()}
    if args.baseline_output:
        if args.method == "csls":
            raise ValueError("--baseline-output already corresponds to --method csls")
        outputs["csls"] = Path(args.baseline_output).resolve()
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Choose distinct bank output files")
    if (
        min(args.top_k, args.chunk_size, args.batch_size, args.csls_k, args.cycle_k) < 1
        or args.cycle_k > args.top_k
    ):
        raise ValueError("Use positive sizes and cycle-k <= top-k")
    if min(args.max_fd, args.max_hml, args.workers) < 0:
        raise ValueError("Limits/workers must be nonnegative; zero limit means all records")
    if not all(
        np.isfinite(v)
        for v in (args.min_cosine, args.min_phase, args.margin, args.fd2hml_csls, args.hml2fd_csls)
    ):
        raise ValueError("Nonfinite thresholds")
    if args.margin < 0 or not -1 <= args.min_cosine <= 1 or not -1 <= args.min_phase <= 1:
        raise ValueError("Invalid margin or similarity cutoff")
    settings = {
        k: v
        for k, v in vars(args).items()
        if k
        in (
            "min_cosine",
            "min_phase",
            "margin",
            "cycle_k",
            "top_k",
            "csls_k",
            "fd2hml_csls",
            "hml2fd_csls",
            "max_fd",
            "max_hml",
            "seed",
        )
    }
    # An interrupted two-output build may leave one complete product. Validate it and
    # publish its missing sibling on retry. An unrelated old output is never overwritten.
    settings["skeleton_sha256"] = file_sha256(args.skeleton)
    existing = set()
    reusable = None
    for method, path in outputs.items():
        if path.exists():
            old = load_motionbank(path, data, alignment)
            if old["method"] != method or old["recipe"] != settings:
                raise ValueError(f"Bank already exists with different settings: {path}")
            existing.add(method)
            if set(outputs) <= set(old.get("rankings", {})):
                reusable = old
    if existing == set(outputs):
        print("All requested motion banks already exist and match inputs.", flush=True)
        return
    if reusable is not None:
        for method, path in outputs.items():
            if method not in existing:
                publish_method(reusable, reusable["rankings"], method, path)
        return
    bound = hashes(data, alignment)
    verify_alignment_folds(data, alignment)
    fd, hml = (
        read_corpus(data, d, n, args.seed + i)
        for i, (d, n) in enumerate((("fd", args.max_fd), ("hml", args.max_hml)))
    )
    print(
        json.dumps({"phase": "encode", "fd": len(fd), "hml": len(hml), "device": args.device}),
        flush=True,
    )
    files = source_hashes(fd, hml)
    aligner = load_encoder(alignment, args.device, args.text_model)
    fk = ForwardKinematics(args.skeleton).to(args.device).eval()
    with torch.inference_mode():
        f, h = [
            tuple(
                t.to(args.device)
                for t in encode(records, aligner, fk, args.device, args.batch_size, args.workers)
            )
            for records in (fd, hml)
        ]
        del aligner
        rq, rg = densities(f[0], h[0], args.chunk_size, args.csls_k)
        tables, refs = {}, {}
        for d, q, g, qr, gr, rows in (("fd2hml", f, h, rq, rg, hml), ("hml2fd", h, f, rg, rq, fd)):
            tables[d], refs[d] = rank_direction(q, g, qr, gr, rows, outputs, args.chunk_size, args.top_k)
    check_source_files(files)
    if bound != hashes(data, alignment):
        raise ValueError("Alignment or motion manifests changed during bank construction")
    common = dict(
        format=FORMAT,
        revision=REVISION,
        split="train",
        training_sources=str(data),
        alignment=str(alignment),
        hashes=bound,
        source_files=files,
        scoring={
            "cosine": "L2-normalized motion embeddings",
            "csls": "2*cos - mean(q top k) - mean(g top k)",
            "improved": "0.60*csls + 0.15*cos + 0.25*phase",
            "phase": "0.25*body-relative pose cosine + 0.75*signed motion-change cosine",
            "confidence": "heuristic reliability weight; uncalibrated",
        },
        recipe=settings,
        fd_names=[r["sample_id"] for r in fd],
        hml_names=[r["sample_id"] for r in hml],
        hml_texts=[r["captions"][0] for r in hml],
        fd_records=fd,
        hml_records=hml,
        reference=refs,
    )
    rankings = {m: {d: tables[d][m] for d in DIRECTIONS} for m in outputs}
    for method, path in outputs.items():
        if method not in existing:
            publish_method(common, rankings, method, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument(
        "--alignment", required=True, help="Alignment.pt or a locally trained alignment checkpoint"
    )
    p.add_argument("--skeleton", required=True, help="Neutral SMPL-X NPZ or 55 rest joints NPY")
    p.add_argument("--text-model", help="Optional local DistilBERT model and tokenizer")
    p.add_argument("--output", required=True)
    p.add_argument("--method", choices=("csls", "cosine", "improved"), default="improved")
    p.add_argument(
        "--baseline-output",
        help="Write original uncentered k=10 CSLS comparator from identical embeddings",
    )
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--cycle-k", type=int, default=3)
    p.add_argument("--csls-k", type=int, default=10)
    p.add_argument("--fd2hml-csls", type=float, default=0.03)
    p.add_argument("--hml2fd-csls", type=float, default=0.01)
    p.add_argument("--min-cosine", type=float, default=0.25)
    p.add_argument("--min-phase", type=float, default=0.05)
    p.add_argument("--margin", type=float, default=0.005)
    p.add_argument("--max-fd", type=int, default=0)
    p.add_argument("--max-hml", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261123)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    build(args)


if __name__ == "__main__":
    main()
