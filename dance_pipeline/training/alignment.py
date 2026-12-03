"""Train temporal three-modal alignment from prepared, song-disjoint manifests."""

import argparse
from collections import defaultdict
from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..files import file_sha256
from ..runtime import RELEASE
from ..networks.temporal import TemporalAlignment
from .data import (
    PairDataset,
    check_split_disjoint,
    collate_pairs,
    load_array,
    numeric_id,
    resize_and_pad,
    to_device,
)
from .retrieval_metrics import encode_dataset, evaluate_alignment, retrieval_metrics
from .state import atomic_save, atomic_text, reset_uncommitted_log, restore_rng, rng_state, seed_everything
from .alignment_objective import AlignmentTraining, local_sync, symmetric_contrast

FORMAT = "temudance-temporal-alignment"


def old_state(path):
    blob = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if blob.get("format") == "temudance-alignment-v1":
        return {n[7:]: v for n, v in blob["model"].items() if n.startswith("online.")}, "online"
    if "raw_state_dict" not in blob:
        raise ValueError(f"Unsupported initialization: {path}")
    state = {n.removeprefix("module."): v for n, v in blob["raw_state_dict"].items()}
    return state, "raw"


def import_old(model, path):
    state, branch = old_state(path)
    target = model.state_dict()
    inherited = {k: v for k, v in state.items() if k in target}
    allowed = {k for k in target if k.startswith(("temporal_music.", "time_conv."))}
    if set(target) - set(inherited) != allowed:
        raise ValueError(f"Incomplete encoder or unexpected temporal layers: {path}")
    if isinstance(model, TemporalAlignment):
        # Keep trunk semantics when reordering the contact inputs for left/right legs.
        key = "hierarchical_motion_encoder.proj_trunk.weight"
        weight = inherited[key].clone()
        weight[:, -4:] = weight[:, [-4, -2, -3, -1]].clone()
        inherited[key] = weight
    model.load_state_dict(inherited, strict=False)  # shape mismatches still raise
    return dict(
        path=str(Path(path).resolve()),
        sha256=file_sha256(path),
        branch=branch,
        inherited=len(inherited),
        new_layers=sorted(allowed),
    )


class AlignmentPairs(PairDataset):
    """Read only the requested FD interval before taking spectral magnitudes."""

    def __getitem__(self, index):
        if self.domain != "fd":
            return super().__getitem__(index)
        row = self.records[index]
        start, end = row["start"], row["end"]
        motion = load_array(row["motion"])
        wav = load_array(row["music"])
        basic = load_array(row["music_basic"])
        if row.get("basic_transpose", True):
            basic = basic.T
        if (motion.shape[1], wav.shape[1], basic.shape[1]) != (319, 512, 193):
            raise ValueError(f"Unexpected feature width in {row['sample_id']}")
        if end > min(len(motion), len(wav), len(basic)) or end - start > self.max_frames:
            raise ValueError(f"Invalid or compressed dance training window: {row['sample_id']}")
        music = [v[start:end] for v in (wav, basic)]
        music = np.concatenate([np.abs(v) if np.iscomplexobj(v) else v for v in music], axis=1)
        x, mask = resize_and_pad(motion[start:end], self.max_frames)
        if self.root_relative:
            x[~mask, 4:7] -= x[0, 4:7].clone()
        y, y_mask = resize_and_pad(music, self.max_frames)
        return dict(
            motion=x,
            motion_mask=mask,
            music=y,
            music_mask=y_mask,
            id=numeric_id(row["group_id"]),
            sample_id=row["sample_id"],
            group_id=row["group_id"],
        )


class SourceBatches:
    """Draw a reproducible global batch of sources, then shard it across ranks."""

    def __init__(self, dataset):
        self.dataset = dataset
        groups = defaultdict(list)
        for i, row in enumerate(dataset.records):
            groups[row.get("song_group", row["source_id"])].append(i)
        self.groups = list(groups.values())

    def batch(self, step, seed, batch_size, rank, world):
        rng = random.Random(seed + 1000003 * step)
        sources = []
        while len(sources) < batch_size:
            sources.extend(
                rng.sample(range(len(self.groups)), min(batch_size - len(sources), len(self.groups)))
            )
        indices = [rng.choice(self.groups[s]) for s in sources]
        local = batch_size // world
        indices = indices[rank * local : (rank + 1) * local]
        samples = [self.dataset[i] for i in indices]
        batch = collate_pairs(samples)
        metadata = []
        for i, sample in zip(indices, samples):
            row = self.dataset.records[i]
            source = str(row.get("song_group", row["source_id"]))
            text = " ".join(sample.get("texts", "").casefold().split())
            action = row.get("action") if row.get("verified") else None
            metadata.append(
                (
                    sample["id"],
                    numeric_id(source),
                    row["start"],
                    row["end"],
                    numeric_id(text) if text else -1,
                    numeric_id(str(action)) if action else -1,
                )
            )
        batch["metadata"] = torch.tensor(metadata, dtype=torch.long)
        return batch


def datasets_at(folder):
    result, digests = {}, {}
    for split in ("train", "val"):
        for tag in ("hml", "fd", "anchors"):
            path = folder / f"{split}_{tag}.jsonl"
            whole_hml = folder / f"{split}_hml_align.jsonl"
            if tag == "hml" and whole_hml.exists():
                # Represent the complete annotated span, using up to 120 frames
                # for semantic retrieval. Only real-time FD windows train sync.
                path = whole_hml
            if tag == "anchors" and (not path.is_file() or not path.read_text().strip()):
                continue
            ds = AlignmentPairs(path, 120, split == "train", root_relative=True)
            if tag != "hml" and any(r["end"] - r["start"] > 120 for r in ds.records):
                raise ValueError(f"Expected duration-preserving windows <= 120 frames at {path}")
            if tag == "anchors":
                tracks = {r["source_id"]: r for r in result[split + "_fd"].records}
                for r in ds.records:
                    if not (
                        r.get("verified") is True
                        and r.get("reviewed") is True
                        and r.get("captions")
                        and r.get("action")
                        and r["source_id"] in tracks
                        and r["motion"] == tracks[r["source_id"]]["motion"]
                    ):
                        raise ValueError(f"Unverified or wrong split source for anchor {r['sample_id']}")
                ds.domain = "hml"  # text-motion pairs, loaded from original FineDance motions
            elif ds.domain != tag:
                raise ValueError(f"Wrong domain in {path}")
            result[split + "_" + tag] = ds
            digests[split + "_" + tag] = file_sha256(path)
    check_split_disjoint(
        {s: result[s + "_fd"].records + result[s + "_hml"].records for s in ("train", "val")}
    )
    songs = [
        {r.get("song_group", r["source_id"]) for r in result[s + "_fd"].records} for s in ("train", "val")
    ]
    if songs[0] & songs[1]:
        raise ValueError("Song groups overlap between training and validation")
    return result, digests


@torch.no_grad()
def anchor_validation(encoder, dataset, device, batch):
    motions, texts, ids, tids = encode_dataset(encoder, dataset, batch, device)
    labels = {
        numeric_id(r["group_id"]): (str(r["action"]), r["source_id"], r["start"], r["end"])
        for r in dataset.records
    }
    m_class = torch.tensor([numeric_id(labels[i][0]) for i in ids.tolist()])
    t_class = torch.tensor([numeric_id(labels[i][0]) for i in tids.tolist()])
    scores = {}
    for action in sorted({r[0] for r in labels.values()}):
        selected = t_class == numeric_id(action)
        scores[action] = retrieval_metrics(
            texts[selected], motions, t_class[selected], m_class, 256, device
        )["R@1"]
    # Multiple captions or recordings of the same action are valid matches.
    # For time discrimination use annotated disjoint windows of different actions
    # in the very same recording; unannotated regions have unknown semantics.
    by_source = defaultdict(list)
    for j, ident in enumerate(ids.tolist()):
        by_source[labels[ident][1]].append((j, labels[ident]))
    index = {ident: j for j, ident in enumerate(ids.tolist())}
    correct = 0.0
    comparisons = 0
    for i, ident in enumerate(tids.tolist()):
        action, source, t0, t1 = labels[ident]
        distractors = [
            j for j, (a, _, start, end) in by_source[source] if a != action and (end <= t0 or start >= t1)
        ]
        if distractors:
            delta = texts[i] @ (motions[index[ident]] - motions[distractors]).T
            correct += ((delta > 1e-6).sum() + 0.5 * (delta.abs() <= 1e-6).sum()).item()
            comparisons += len(distractors)
    return dict(
        per_action_R1=scores,
        macro_R1=sum(scores.values()) / len(scores),
        action_count=len(scores),
        verified_windows=len(dataset),
        within_recording_window_preference=(correct / comparisons if comparisons else None),
        annotated_window_comparisons=comparisons,
    )


@torch.no_grad()
def validate(encoder, data, device, batch, seed):
    encoder.eval()
    result = evaluate_alignment(encoder, data["val_hml"], data["val_fd"], batch, 256, device, seed)
    correct, examples = 0.0, 0
    for item in DataLoader(data["val_fd"], batch_size=batch, collate_fn=collate_pairs):
        _, hits, n = local_sync(encoder, to_device(item, device), randomized=False)
        correct += hits.item()
        examples += int(n)
    accuracy = correct / examples if examples else None
    result["sync_within_clip"] = {"accuracy": accuracy, "eligible": examples, "chance": 0.5}
    components = [result["selection_score_mean_R1"]]
    if examples:
        components.append(accuracy - 0.5)
    if "val_anchors" in data:
        anchors = anchor_validation(encoder, data["val_anchors"], device, batch)
        result["verified_fd_text_to_motion"] = anchors
        if anchors["action_count"] > 1:
            components.append(anchors["macro_R1"])
    result["selection_score"] = sum(components) / len(components)
    return result


def log_json(path, payload):
    with path.open("a") as stream:
        stream.write(json.dumps(payload, allow_nan=False) + "\n")


def initialize_output(output, spec):
    """Claim an empty directory or recover this exact run before its first committed checkpoint."""
    marker = output / "run.json"
    if marker.is_file() and json.loads(marker.read_text()) == spec and not (output / "last.pt").exists():
        return
    if any(p.name != "run.json.part" for p in output.iterdir()):
        raise FileExistsError(f"Output is occupied; resume last.pt or select an empty path: {output}")
    atomic_text(marker, json.dumps(spec, indent=2) + "\n")


def train(args, device, rank, world):
    cfg = RELEASE["alignment_model"].copy()
    if args.text_model:
        cfg.update(text_model=args.text_model, local_files_only=True)
    folder, output = Path(args.data_dir), Path(args.output)
    data, digests = datasets_at(folder)
    semantics = dict(
        model_config=cfg,
        manifests=digests,
        seed=args.seed,
        global_batch=args.batch_size,
        encoder_lr=args.encoder_lr,
        new_lr=args.new_lr,
        world=world,
    )
    seed_everything(args.seed)
    model = TemporalAlignment(cfg)
    initial = "fresh task parameters; frozen pretrained text backbone"
    if args.init:
        path = args.init
        initial = import_old(model, path)
    model.to(device)
    objective = AlignmentTraining(model)
    wrapped = (
        DistributedDataParallel(
            objective, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False
        )
        if world > 1
        else objective
    )
    new, inherited = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (new if name.startswith(("time_conv.", "temporal_music.")) else inherited).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": inherited, "lr": args.encoder_lr}, {"params": new, "lr": args.new_lr}],
        weight_decay=0.01,
    )
    step, best = 0, float("-inf")
    if args.resume:
        p = Path(args.resume).resolve()
        if p != (output / "last.pt").resolve():
            raise ValueError("Resume using this output directory's last.pt")
        blob = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        if blob.get("format") != FORMAT or blob["training_spec"] != semantics:
            raise ValueError("Checkpoint format, manifests or training settings differ")
        model.load_state_dict(blob["encoder"], strict=True)
        optimizer.load_state_dict(blob["optimizer"])
        step, best = blob["step"], blob["best_score"]
        initial = blob["initialization"]
        restore_rng(blob["rng_by_rank"][rank])
        if rank == 0 and blob.get("last_was_best"):
            # Recovery if the job stopped between the last.pt and best.pt renames.
            atomic_save(
                output / "best.pt", {k: v for k, v in blob.items() if k not in ("optimizer", "rng_by_rank")}
            )
        del blob
    else:
        if rank == 0:
            protocol = {
                "training_spec": semantics,
                "initialization": initial,
                "steps": args.steps,
                "validate_every": args.validate_every,
                "eval_batch": args.eval_batch,
                "selection": "mean of mean four-way R@1, sync accuracy minus chance, "
                "and verified FD action macro R@1 when multiple classes exist",
            }
            initialize_output(output, protocol)
        if world > 1:
            dist.barrier()
        seed_everything(args.seed + rank + 1)
    if rank == 0:
        for name in ("training.jsonl", "validation.jsonl"):
            reset_uncommitted_log(output / name, step)
    streams = [SourceBatches(data["train_" + k]) for k in ("hml", "fd", "anchors") if "train_" + k in data]
    for current in range(step + 1, args.steps + 1):
        batches = [
            to_device(s.batch(current, args.seed + i * 131, args.batch_size, rank, world), device)
            for i, s in enumerate(streams)
        ]
        wrapped.train()
        optimizer.zero_grad(set_to_none=True)
        loss, terms = wrapped(*batches)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if current == 1 or current % 50 == 0:
            values = torch.stack([loss.detach(), *terms.values()])
            if world > 1:
                dist.all_reduce(values)
            if rank == 0:
                log = dict(zip(["loss", *terms], (values / world).tolist()))
                log_json(output / "training.jsonl", dict(step=current, **log))
                print(json.dumps(dict(step=current, **log)), flush=True)
        if current % args.validate_every and current != args.steps:
            continue
        states = [rng_state()]
        if world > 1:
            states = [None] * world
            dist.all_gather_object(states, rng_state())
        if rank == 0:
            # Preserve RNG across validation: loaders allocate worker seeds even without subprocesses.
            val = validate(model, data, device, args.eval_batch, args.seed)
            restore_rng(states[0])
            score = val["selection_score"]
            record = dict(
                format=FORMAT,
                model_config=cfg,
                encoder=model.state_dict(),
                initialization=initial,
                step=current,
                training_spec=semantics,
                best_score=max(score, best),
                last_was_best=score > best,
                validation=val,
            )
            atomic_save(
                output / "last.pt", dict(**record, optimizer=optimizer.state_dict(), rng_by_rank=states)
            )
            if score > best:
                atomic_save(output / "best.pt", record)
                best = score
            log_json(output / "validation.jsonl", dict(step=current, validation=val))
            print(json.dumps(dict(step=current, selection_score=score, best_score=best)), flush=True)
        if world > 1:
            dist.barrier()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--text-model", help="Optional local DistilBERT model and tokenizer directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--init", help="Optional initialization from an original raw alignment training checkpoint"
    )
    source.add_argument("--fresh", action="store_true")
    source.add_argument("--resume")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32, help="Global pairs per domain")
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--new-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261122)
    return parser.parse_args()


def check_distributed_gradients(rank, world, device):
    """Check gradients for cross-rank negatives against a global CPU-sized reference."""
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        generator = torch.Generator().manual_seed(3087)
        x, y = torch.randn(2, 2 * world, 5, generator=generator).to(device).unbind(0)
        w = torch.randn(5, 4, generator=generator).to(device).requires_grad_()
        first, last = 2 * rank, 2 * (rank + 1)
        labels = torch.arange(2 * world, device=device)
        meta = torch.stack([labels, labels, labels * 0, labels * 0 + 24, labels * 0 - 1], 1)
        a = torch.nn.functional.normalize(x[first:last] @ w, dim=-1)
        b = torch.nn.functional.normalize(y[first:last] @ w, dim=-1)
        loss = symmetric_contrast(a, b, meta[first:last], w.new_zeros(()), True)
        (grad,) = torch.autograd.grad(loss, w)
        dist.all_reduce(grad)
        grad /= world
        score = (
            torch.nn.functional.normalize(x @ w, dim=-1) @ torch.nn.functional.normalize(y @ w, dim=-1).T
        )
        reference = 0.5 * (
            torch.nn.functional.cross_entropy(score, labels)
            + torch.nn.functional.cross_entropy(score.T, labels)
        )
        (expected,) = torch.autograd.grad(reference, w)
        torch.testing.assert_close(grad, expected, atol=3e-5, rtol=1e-4)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "verified_cross_rank_gradients": world,
                        "max_abs_error": (grad - expected).abs().max().item(),
                    }
                ),
                flush=True,
            )


def main():
    args = parse_args()
    world, rank, local = [
        int(os.environ.get(k, v)) for k, v in (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0))
    ]
    if (
        args.batch_size < 2
        or args.batch_size % world
        or min(args.steps, args.validate_every, args.eval_batch) < 1
    ):
        raise ValueError(
            "Require a global batch >=2 divisible by world size and positive step/eval settings"
        )
    if not all(np.isfinite(v) and v > 0 for v in (args.new_lr, args.encoder_lr)):
        raise ValueError("Learning rates must be finite and positive")
    if args.device == "cuda":
        if not torch.cuda.is_available() or local >= torch.cuda.device_count():
            raise RuntimeError("No usable allocated GPU; use the Slurm submission script")
        torch.cuda.set_device(local)
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=3))
    lock = None
    try:
        if rank == 0:
            output = Path(args.output).resolve()
            output.mkdir(parents=True, exist_ok=True)
            lock = output.with_name("." + output.name + ".lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if world > 1:
            dist.barrier()
            check_distributed_gradients(rank, world, device)
        train(args, device, rank, world)
    finally:
        if lock is not None:
            lock.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
