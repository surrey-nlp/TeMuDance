"""Train the original text-conditioned DecoderControlNet from a bidirectional motion bank."""

import argparse
import fcntl
from collections import defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from ..files import file_sha256
from ..conditions import encode_conditions
from ..sampling import DiffusionSchedule, sample
from ..networks.control import ControlledDenoiser
from .data import load_array, read_manifest
from .kinematics import ForwardKinematics
from .kps import evaluate_primitive
from .motion_bank import load_motionbank
from .state import atomic_save as save, reset_uncommitted_log, restore_rng, rng_state, seed_everything
from .weights import load_encoder, load_control_base, verify_alignment_folds

FORMAT = "temudance-motion-bank-controlnet"
FRAMES = 120
# Fixed validation captions, present in the full prepared validation fold.
VALIDATION_PROMPTS = (
    ("hands_up", "a person stretches arms up together above head."),
    ("clap", "a person claps their hands together."),
    ("kick", "this person is standing straight and kicks his leg out once and then stands normal."),
    ("crouch", "a man stands for a second and then squats down then comes up"),
)


def motion_context(record, contextual):
    """Preserve the complete annotated span at 30fps and optionally add native context."""
    data = load_array(record["motion"])
    a, z = record["start"], record["end"]
    if record.get("fps", 30) != 30 or not 0 <= a < z <= len(data) or z - a > FRAMES:
        raise ValueError(f"Invalid native-time motion span: {record['sample_id']}")
    if contextual and record.get("caption_scope") == "segment":
        left = max(0, min(a - (FRAMES - (z - a)) // 2, len(data) - FRAMES))
        right = min(len(data), left + FRAMES)
    else:
        left, right = a, z
    x = torch.zeros(FRAMES, 319)
    n = right - left
    x[:n] = torch.from_numpy(np.asarray(data[left:right], np.float32).copy())
    x[:n, 4:7] -= x[0, 4:7].clone()
    # The pretrained music generator has no explicit motion padding attention.
    # A final-pose hold gives realistic rotations in unobserved frame slots.
    if n < FRAMES:
        x[n:] = x[n - 1].clone()
    if not x.isfinite().all():
        raise ValueError(f"Nonfinite source motion: {record['sample_id']}")
    return x, a - left, z - left, n


def music_window(fd):
    """Native FineDance segment, using the frozen generator's real-STFT convention."""
    a, z = fd["start"], fd["end"]
    if not 0 <= a < z or z - a > FRAMES:
        raise ValueError(f"Invalid native-time audio span: {fd['sample_id']}")
    wav = load_array(fd["music"])[a:z]
    basic = load_array(fd["music_basic"])
    basic = (basic.T if fd.get("basic_transpose", True) else basic)[a:z]
    if len(wav) != z - a or len(basic) != z - a:
        raise ValueError(f"Truncated audio for {fd['sample_id']}")
    music = torch.zeros(FRAMES, 705)
    music[: z - a] = torch.from_numpy(np.concatenate((wav.real, basic.real), -1).astype(np.float32))
    if not music.isfinite().all():
        raise ValueError(f"Nonfinite audio for {fd['sample_id']}")
    return music


def paired_example(stream, fd, hml, text, confidence, genre):
    """In the reverse direction, borrow the donor clip at native tempo.

    For a short HML span, its offset in the native HML context determines
    which audio frames accompany the supervised frames. Retrieval is at clip
    level; only the FD-target direction supplies observed music/dance timing.
    """
    if stream not in ("fd2hml", "hml2fd", "hml") or not 0 < confidence <= 1:
        raise ValueError("Invalid bank direction or confidence")
    if text not in hml["captions"] or not text.strip():
        raise ValueError(f"Text does not belong to {hml['sample_id']}")
    target = fd if stream == "fd2hml" else hml
    x, a, z, n = motion_context(target, contextual=True)
    if stream == "hml":
        music, style = torch.zeros(FRAMES, 705), torch.zeros(512)
    else:
        music, style = music_window(fd), genre[fd["source_id"]]
        if fd["end"] - fd["start"] < z:
            raise ValueError("Retrieved music is shorter than the supervised range")
    return dict(
        motion=x,
        start=a,
        end=z,
        length=n,
        music=music,
        genre=style,
        text=text,
        confidence=float(confidence),
        target=target["sample_id"],
        fd=fd["sample_id"] if fd else None,
        hml=hml["sample_id"],
    )


def stack(rows, device):
    return {
        k: (
            torch.stack([r[k] for r in rows]).to(device)
            if torch.is_tensor(rows[0][k])
            else (
                torch.tensor([r[k] for r in rows], device=device)
                if k in ("start", "end", "length", "confidence")
                else [r[k] for r in rows]
            )
        )
        for k in rows[0]
    }


class PairedStreams:
    """Sample accepted pairs per query source so overlapping dance windows cannot dominate."""

    def __init__(self, bank, genre):
        self.fd = bank["fd_records"]
        self.hml = bank["hml_records"]
        self.genre = genre
        self.groups = {}
        self.coverage = {}
        for direction in ("fd2hml", "hml2fd"):
            grouped = defaultdict(list)
            for row in bank["pairs_" + direction]:
                fd, hm = self.fd[row["fd_index"]], self.hml[row["hml_index"]]
                if fd["sample_id"] != row["fd_name"] or hm["sample_id"] != row["hml_name"]:
                    raise ValueError("Bank pair points to incorrect source samples")
                if not 0 < row["confidence"] <= 1 or row["hml_text"] not in hm["captions"]:
                    raise ValueError("Invalid confidence or text provenance in motion bank")
                source = fd.get("song_group", fd["source_id"]) if direction == "fd2hml" else hm["source_id"]
                grouped[source].append(row)
            if not grouped:
                raise ValueError(f"No accepted {direction} motion pairs. Inspect motion bank acceptance.")
            self.groups[direction] = list(grouped.values())
            self.coverage[direction] = dict(
                pairs=sum(map(len, grouped.values())), query_sources=len(grouped)
            )
        by_source = defaultdict(list)
        for hm in self.hml:
            by_source[hm["source_id"]].append(hm)
        self.hml_groups = list(by_source.values())

    def draw(self, direction, batch_size, device):
        rows = []
        for _ in range(batch_size):
            if direction == "hml":
                h = random.choice(random.choice(self.hml_groups))
                rows.append(
                    paired_example(direction, None, h, random.choice(h["captions"]), 1.0, self.genre)
                )
                continue
            candidates = random.choice(self.groups[direction])
            row = random.choice(candidates)
            h = self.hml[row["hml_index"]]
            f = self.fd[row["fd_index"]]
            # FD query borrows exactly the caption recorded in its accepted pair.
            # HML query keeps its own annotated paraphrases, with the retrieved
            # donor's native music segment and corresponding genre.
            text = row["hml_text"] if direction == "fd2hml" else random.choice(h["captions"])
            rows.append(paired_example(direction, f, h, text, row["confidence"], self.genre))
        return stack(rows, device)


def generate(model, aligner, music, genre, texts, starts, ends, *, seed, steps=50, text_scale=1.0):
    """Infer from only actual music, natural language and half-open frame intervals."""
    if music.ndim != 3 or music.shape[1:] != (FRAMES, 705) or genre.shape != (len(music), 512):
        raise ValueError("Expected [B,120,705] music and [B,512] genre")
    if len(texts) != len(music) or isinstance(texts, str):
        raise ValueError("One text per batch item")

    def frames(value):
        v = torch.as_tensor(value)
        if v.dtype not in (torch.int32, torch.int64):
            raise ValueError("Time bounds must be integer frame indices")
        return v.expand(len(texts)).tolist()

    duration = list(zip(frames(starts), frames(ends)))
    if any(not 0 <= a < z <= FRAMES for a, z in duration):
        raise ValueError("Requested time interval is outside the clip")
    model.eval()
    specs = [
        [dict(text=t, start=a, end=z, fade=4 if z - a < FRAMES else 0)] if t.strip() else []
        for t, (a, z) in zip(texts, duration)
    ]
    with torch.no_grad():
        cond = encode_conditions(aligner, specs, FRAMES) if any(specs) else None
        return sample(
            model,
            DiffusionSchedule().to(music.device),
            music,
            genre,
            cond,
            seed=seed,
            steps=steps,
            text_scale=text_scale,
        )


def row_mean(value, mask):
    w = mask.expand_as(value).float().flatten(1)
    return (value.flatten(1) * w).sum(1) / w.sum(1).clamp_min(1)


def segment_embeddings(aligner, motion, starts, ends):
    length = ends - starts
    maxlen = int(length.max())
    idx = torch.arange(maxlen, device=motion.device)[None]
    valid = idx < length[:, None]
    frames = (starts[:, None] + idx).clamp_max(motion.shape[1] - 1)
    clipped = motion[torch.arange(len(motion), device=motion.device)[:, None], frames]
    # Stage-1 training uses root translation relative to the beginning of the
    # observed clip. The pose and FK losses above remain in generation space.
    centered = torch.cat((clipped[..., :4], clipped[..., 4:7] - clipped[:, :1, 4:7], clipped[..., 7:]), -1)
    return aligner.motion(centered.masked_fill(~valid[:, :, None], 0), ~valid)


def confidence_mean(per_sample, confidence):
    """An all-low-confidence batch must carry proportionally less gradient."""
    return (per_sample * confidence).mean()


def accepted_weights(confidence, weight_by_confidence=False):
    return confidence if weight_by_confidence else torch.ones_like(confidence)


def objective(model, aligner, fk, diffusion, batch, stream, weight_by_confidence=False):
    x, starts, ends = batch["motion"], batch["start"], batch["end"]
    frame = torch.arange(FRAMES, device=x.device)[None]
    active = (frame >= starts[:, None]) & (frame < ends[:, None])
    valid = frame < batch["length"][:, None]
    conf = batch["confidence"]
    specs = [
        [dict(text=text, start=a, end=z, fade=4 if z - a < FRAMES else 0)]
        for text, a, z in zip(batch["text"], starts.tolist(), ends.tolist())
    ]
    cond = encode_conditions(aligner, specs, FRAMES)
    times = torch.randint(len(diffusion.alpha), (len(x),), device=x.device)
    noisy = diffusion.q_sample(x, times, torch.randn_like(x))
    music_keep = torch.full((len(x),), stream != "hml", device=x.device, dtype=torch.bool)
    pred = model(noisy, batch["music"], times, batch["genre"], cond, music_keep)
    p, q = fk(pred), fk(x)
    paired = active[..., None]
    d = active[:, 1:] & active[:, :-1]
    contacts = (x[:, :-1, :4] > 0.5) & d[..., None]
    # Pose and velocity compare the native target motion to its reconstruction.
    err = {
        "pose": row_mean((pred - x).square(), paired),
        "velocity": row_mean((pred.diff(dim=1) - x.diff(dim=1)).square(), d[..., None]),
        "fk": row_mean((p - q).square(), paired[..., None]),
        "foot": row_mean(p[:, :, [7, 8, 10, 11]].diff(dim=1).square(), contacts[..., None]),
    }
    # Localized HML segments and verified FD events retain native context.
    # Match incoming and outgoing velocities across their interval boundaries.
    boundary = (active[:, 1:] ^ active[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    combined = torch.where(paired[..., None], p, q)
    err["boundary"] = row_mean((combined.diff(dim=1) - q.diff(dim=1)).square(), boundary[..., None, None])
    z = segment_embeddings(aligner, pred, starts, ends)
    err["text_cosine_loss"] = 1 - (z * cond.semantic[:, 0]).sum(-1)
    per_sample = (
        err["pose"]
        + err["velocity"]
        + 0.5 * err["fk"]
        + 2 * err["foot"]
        + 2 * err["boundary"]
        + 0.08 * err["text_cosine_loss"]
    )
    weights = accepted_weights(conf, weight_by_confidence)
    loss = confidence_mean(per_sample, weights)
    report = {k: float(v.detach().mean()) for k, v in err.items()}
    report.update(
        loss=float(loss.detach()),
        stream=stream,
        raw_bank_confidence=float(conf.mean()),
        effective_weight=float(weights.mean()),
        batch=len(x),
        local_context=int(boundary.any(-1).sum()),
    )
    return loss, report


def bank_direction(step, fallback_every=0):
    # Paired streams always take the first two steps even in a short diagnostic.
    if fallback_every:
        if fallback_every < 3:
            raise ValueError("HML fallback interval must leave room for both bank directions")
        if step % fallback_every == 0:
            return "hml"
        step -= step // fallback_every
    return "fd2hml" if step % 2 else "hml2fd"


def validation_cases(data, genre, batch_size):
    fd = read_manifest(data / "val_fd.jsonl")
    hm = read_manifest(data / "val_hml.jsonl")
    captions = {text for row in hm for text in row["captions"]}
    prompts = [(label, text) for label, text in VALIDATION_PROMPTS if text in captions]
    # Small development manifests may lack the canonical four held-out labels.
    # Genuine held-out captions can still test semantic preference there.
    if len(prompts) < 2:
        prompts = [(None, t) for t in sorted(captions)[:4]]
    if not prompts:
        raise ValueError("No validation captions available")
    grouped = defaultdict(list)
    for r in fd:
        grouped[r.get("song_group", r["source_id"])].append(r)
    rng = random.Random(14431)
    songs = sorted(grouped)
    rng.shuffle(songs)
    count = min(len(songs), max(1, batch_size), 4)
    records = [rng.choice(grouped[k]) for k in songs[:count]]
    return (
        records,
        prompts,
        torch.stack([music_window(r) for r in records]),
        torch.stack([genre[r["source_id"]] for r in records]),
    )


@torch.no_grad()
def validate(model, aligner, fk, cases, device, steps):
    """Cross every held-out song with every validation prompt and both half windows.

    For a given song all prompts and windows start from identical noise. Cache
    the next prompt's already generated result for the swapped-instruction test.
    """
    records, prompts, music, genre = cases
    model.eval()
    music, genre = music.to(device), genre.to(device)
    b = len(records)
    labels = [label for label, _ in prompts]
    texts = [text for _, text in prompts]
    targets = aligner.text(texts)
    kwargs = dict(seed=10393, steps=steps, text_scale=1.0)
    prior = generate(model, aligner, music, genre, [""] * b, 0, FRAMES, **kwargs)
    ref_velocity = fk(prior).diff(dim=1)[:, 59]
    own, other, seams, specificity = [], [], [], []
    for start in (0, 60):
        starts = torch.full((b,), start, device=device, dtype=torch.long)
        ends = starts + 60
        embeddings, geometries = [], []
        for text in texts:
            pred = generate(model, aligner, music, genre, [text] * b, starts, ends, **kwargs)
            joints = fk(pred)
            seams.append((joints.diff(dim=1)[:, 59] - ref_velocity).square().flatten(1).mean(1).sqrt())
            embeddings.append(segment_embeddings(aligner, pred, starts, ends))
            geometries.append(joints[:, start : start + 60].cpu().numpy())
        for i, label in enumerate(labels):
            following = (i + 1) % len(labels)
            own.append(embeddings[i] @ targets[i])
            other.append(embeddings[following] @ targets[i])
            if label:
                for matched, swapped in zip(geometries[i], geometries[following]):
                    specificity.append(
                        int(evaluate_primitive(matched, label)) - int(evaluate_primitive(swapped, label))
                    )
    own, other, seam = torch.cat(own), torch.cat(other), torch.cat(seams).mean()
    score = 1 - own.mean() + 0.5 * F.relu(0.05 - own + other).mean() + seam
    if specificity:
        score += 0.2 * (1 - float(np.mean(specificity)))
    if not score.isfinite():
        raise FloatingPointError("Nonfinite validation score")
    model.train()
    return dict(
        protocol="crossed-v1",
        score=float(score),
        prompt_cosine=float(own.mean()),
        swap_gap=float((own - other).mean()),
        boundary_delta_m=float(seam),
        kps_specificity=float(np.mean(specificity)) if specificity else None,
        songs=b,
        samples=b * len(prompts) * 2,
        ddim_steps=steps,
        sample_ids=[r["sample_id"] for r in records],
        prompts=texts,
        windows=[[0, 60], [60, 120]],
        seed=kwargs["seed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "alignment", "bank", "output"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--music", required=True, help="Music.pt or locally trained music checkpoint")
    p.add_argument("--genre", required=True, help="NPZ from the genre preprocessing command")
    p.add_argument("--skeleton", required=True, help="Neutral SMPL-X NPZ or 55 rest joints NPY")
    p.add_argument("--text-model", help="Optional local DistilBERT model and tokenizer")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--val-ddim-steps", type=int, default=12)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument(
        "--hml-fallback-every",
        type=int,
        default=0,
        help="Optional text-only update interval; zero disables",
    )
    p.add_argument(
        "--weight-by-confidence",
        action="store_true",
        help="Ablation: multiply per-row losses by raw motion-bank confidence",
    )
    p.add_argument("--resume", help="Resume this run from its last.pt")
    a = p.parse_args()
    output = Path(a.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name("." + output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a)


def train(a):
    if (
        min(a.steps, a.batch_size, a.save_every, a.val_ddim_steps) < 1
        or a.val_ddim_steps > 1000
        or not 0 < a.learning_rate < 1
    ):
        raise ValueError("Check steps, batch size, LR, validation DDIM steps and save interval")
    if a.hml_fallback_every != 0 and a.hml_fallback_every < 3:
        raise ValueError("Use --hml-fallback-every 0 or >=3")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; submit on GPU or explicitly verify on CPU")
    torch.set_num_threads(4 if a.device == "cpu" else 2)
    seed_everything(a.seed)
    data, align_path, bank_path, out = (
        Path(getattr(a, k)).resolve() for k in ("data", "alignment", "bank", "output")
    )
    if a.resume and Path(a.resume).resolve() != out / "last.pt":
        raise ValueError("Resume from the last.pt of the same output directory")
    if (out / "last.pt").exists() and not a.resume:
        raise FileExistsError(f"Use --resume {out}/last.pt")
    settings = dict(
        alignment=str(align_path),
        base=str(Path(a.music).resolve()),
        seed=a.seed,
        batch_size=a.batch_size,
        learning_rate=a.learning_rate,
        fallback_every=a.hml_fallback_every,
        val_ddim_steps=a.val_ddim_steps,
        accepted_pair_weight="raw_confidence" if a.weight_by_confidence else "uniform",
    )
    verify_alignment_folds(data, align_path)
    bank = load_motionbank(bank_path, data, align_path)
    genre_path = Path(a.genre)
    with np.load(genre_path, allow_pickle=False) as z:
        genre = {str(k): torch.tensor(v) for k, v in zip(z["ids"], z["features"])}
    streams = PairedStreams(bank, genre)
    cases = validation_cases(data, genre, a.batch_size)
    base = load_control_base(a.music, a.device)
    bm = file_sha256(a.music)
    aligner = load_encoder(align_path, a.device, a.text_model)
    model = ControlledDenoiser(base, {"type": "original_controlnet", "k_first": 8}).to(a.device)
    sources = dict(
        base=bm,
        align_sha256=file_sha256(align_path),
        bank_sha256=file_sha256(bank_path),
        bank_method=bank["method"],
        genre_sha256=file_sha256(genre_path),
        val_fd=file_sha256(data / "val_fd.jsonl"),
        val_hml=file_sha256(data / "val_hml.jsonl"),
    )
    sources["skeleton_sha256"] = file_sha256(a.skeleton)
    if bank["recipe"]["skeleton_sha256"] != sources["skeleton_sha256"]:
        raise ValueError("Use the same skeleton as the motion bank")
    opt = torch.optim.AdamW(model.controller.parameters(), lr=a.learning_rate)
    fk, schedule = ForwardKinematics(a.skeleton).to(a.device), DiffusionSchedule().to(a.device)
    initial = {
        "source": "frozen music generation prior cloned into the original eight blocks; zero projection heads"
    }
    start, best = 0, float("inf")
    if a.resume:
        blob = torch.load(out / "last.pt", map_location="cpu", weights_only=True, mmap=True)
        if blob["format"] != FORMAT or blob["settings"] != settings or blob["sources"] != sources:
            raise ValueError("Resume data, bank, model or settings differ")
        model.controller.load_state_dict(blob["controller"], strict=True)
        opt.load_state_dict(blob["optimizer"])
        restore_rng(blob["rng"])
        initial = blob["initialization"]
        start, best = blob["step"], blob["best_score"]
        if start == 1:
            best = float("inf")  # first checkpoint precedes reverse-direction training
        if blob.get("is_best"):
            save(out / "best.pt", {k: v for k, v in blob.items() if k not in ("optimizer", "rng")})
        del blob
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        format=FORMAT,
        sources=sources,
        settings=settings,
        initialization=initial,
        coverage=streams.coverage,
        parameters=sum(p.numel() for p in model.controller.parameters()),
        selection="crossed-v1: all song/prompt/half-window combinations; cosine, swap hinge, boundary delta, available KPS specificity",
    )
    marker = out / "run.json"
    if marker.exists():
        if meta != json.loads(marker.read_text()):
            raise ValueError("Destination belongs to a different run")
    elif not set(v.name for v in out.iterdir()) - {"run.json.part"}:
        tmp = out / "run.json.part"
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        os.replace(tmp, marker)
    else:
        raise FileExistsError(f"Choose an empty output directory: {out}")
    reset_uncommitted_log(out / "metrics.jsonl", start)
    if start >= a.steps:
        print(f"Checkpoint already completed {start} steps")
        return
    print(json.dumps(meta), flush=True)
    model.train()
    for step in range(start + 1, a.steps + 1):
        direction = bank_direction(step, a.hml_fallback_every)
        batch = streams.draw(direction, a.batch_size, a.device)
        opt.zero_grad(set_to_none=True)
        loss, report = objective(model, aligner, fk, schedule, batch, direction, a.weight_by_confidence)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.controller.parameters(), 1.0, error_if_nonfinite=True)
        if norm <= 0:
            raise RuntimeError("No gradient reached ControlNet")
        for group in opt.param_groups:
            group["lr"] = a.learning_rate * min(1.0, step / 100)
        opt.step()
        report.update(step=step, gradient_norm=float(norm), learning_rate=opt.param_groups[0]["lr"])
        if step % a.save_every == 0 or step == a.steps:
            report["validation"] = validate(model, aligner, fk, cases, a.device, a.val_ddim_steps)
            score = report["validation"]["score"]
            improved = step >= 2 and score < best
            if improved:
                best = score
            provisional = step == a.steps == 1
            state = dict(
                format=FORMAT,
                settings=settings,
                sources=sources,
                initialization=initial,
                controller=model.controller.state_dict(),
                step=step,
                best_score=best,
                is_best=improved or provisional,
                trained_both_directions=step >= 2,
                validation=report["validation"],
            )
            save(out / "last.pt", {**state, "rng": rng_state(), "optimizer": opt.state_dict()})
            if improved or provisional:
                save(out / "best.pt", state)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(report, allow_nan=False) + "\n")
        if step == start + 1 or step % 10 == 0 or "validation" in report:
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
