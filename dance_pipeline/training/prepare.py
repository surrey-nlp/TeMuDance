"""Prepare source-grouped, duration-preserving 30 fps pairs for training."""

import argparse
import csv
import fcntl
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from ..files import file_sha256
from ..preprocessing.hml_clock import frame_range
from ..preprocessing import motion_representation_319 as motion_features

SPLITS = ("train", "val", "test")
FPS = 30
MAX_FRAMES = 120


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def caption_groups(path, frames, nominal_frames, measured_fps, stats):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        fields = line.strip().split("#")
        if len(fields) != 4 or not fields[0].strip():
            stats["malformed_caption"] += 1
            continue
        try:
            begin, finish = map(float, fields[-2:])
        except ValueError:
            stats["malformed_caption"] += 1
            continue
        if begin == finish == 0:
            start, end, scope = 0, frames, "sequence"
        elif (
            math.isfinite(begin)
            and math.isfinite(finish)
            and 0 <= begin < finish <= nominal_frames / 20 + 1e-6
        ):
            scale = FPS * 20 / measured_fps
            start = math.ceil(begin * scale - 1e-7)
            end = min(frames, math.ceil(finish * scale - 1e-7))
            scope = "segment"
        else:
            stats["invalid_or_out_of_bounds_caption"] += 1
            continue
        if end - start < 2:
            stats["too_short"] += 1
            continue
        if end - start > MAX_FRAMES:
            stats["caption_over_4s_for_alignment_only"] += 1
        text = fields[0].strip()
        key = (start, end, scope)
        if text not in groups[key]:
            groups[key].append(text)
    return groups


def hml_rows(args, stage, stats):
    root = args.dataset / "HumanML3D"
    doc = root / "HumanML3D"
    texts = root / "texts" if (root / "texts").is_dir() else doc / "texts"
    with (root / "index.csv").open() as handle:
        index = list(csv.DictReader(handle))
    official = {}
    for s in SPLITS:
        for name in (doc / f"{s}.txt").read_text().splitlines():
            clip = name.removeprefix("M")
            if clip in official and official[clip] != s:
                raise ValueError(f"Mirror split leakage for {clip}")
            official[clip] = s
    # Keep only records that belonged to their source recording's winning official split.
    ownership = {}
    for row in index:
        ident = Path(row["new_name"]).stem
        if ident in official:
            source = row["source_path"]
            ownership[source] = max(ownership.get(source, "train"), official[ident], key=SPLITS.index)
    exported = stage / "hml_motion"
    receipts = stage / "progress"
    exported.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    module = motion_features
    fk = module.SMPLXJoints(str(args.smplx), "cpu")
    rows = {s: [] for s in SPLITS}
    accepted = Counter()
    bounded_ids = Counter()
    summaries = Counter()
    for row in index:
        name = Path(row["new_name"]).stem
        split = official.get(name)
        source = row["source_path"]
        if split not in ("train", "val") or ownership[source] != split:
            summaries["outside_split_or_conflicting_source"] += 1
            continue
        if args.limit_per_split and bounded_ids[split] >= args.limit_per_split:
            continue
        amass = root / "amass_data" / Path(source).relative_to("pose_data").with_suffix(".npz")
        canon = doc / "joints" / (name + ".npy")
        if not amass.is_file() or not canon.is_file():
            summaries["missing_amass_or_canonical"] += 1
            continue
        captions = {ident: texts / f"{ident}.txt" for ident in (name, "M" + name)}
        receipt = receipts / f"{name}.json"
        signature = [
            [str(p), p.stat().st_size, p.stat().st_mtime_ns]
            for p in (amass, canon, *captions.values())
            if p.exists()
        ]
        prev = json.loads(receipt.read_text()) if receipt.exists() else {}
        if prev.get("inputs") == signature and all(
            (stage / r["motion"]).is_file() for r in prev.get("rows", [])
        ):
            got, tally = prev["rows"], prev["stats"]
        else:
            got, tally = export_hml(row, split, name, source, amass, canon, captions, exported, module, fk)
            write_json(receipt, {"inputs": signature, "rows": got, "stats": tally})
        stats.update(tally)
        if any(r["end"] - r["start"] <= MAX_FRAMES for r in got):
            bounded_ids[split] += 1
        rows[split].extend(got)
        if got:
            accepted[split] += 1
            if sum(accepted.values()) % 200 == 0:
                print("HML accepted sources:", dict(accepted), flush=True)
    return rows, {
        "accepted_original_ids_for_alignment": dict(accepted),
        "accepted_original_ids_at_most_4s": dict(bounded_ids),
        "excluded": dict(summaries),
    }


@torch.no_grad()
def export_hml(row, split, name, source, amass, canon, captions, exported, module, fk):
    stats = Counter()
    with np.load(amass, allow_pickle=False) as blob:
        raw_fps = float(blob["mocap_framerate"])
        trans = blob["trans"]
        interval = frame_range(row, len(trans), raw_fps)
        canon_frames = len(np.load(canon, mmap_mode="r", allow_pickle=False))
        if len(interval) != canon_frames or len(interval) < 2:
            stats["canonical_length_mismatch_or_short"] += 1
            return [], stats
        sampled_fps = raw_fps / interval.step
        frames = math.floor((len(interval) - 1) * FPS / sampled_fps + 1e-6) + 1
        eligible = {
            ident: caption_groups(p, frames, canon_frames, sampled_fps, stats)
            for ident, p in captions.items()
            if p.is_file()
        }
        if not any(eligible.values()):
            return [], stats
        crop = slice(interval.start, interval.stop, interval.step)
        poses = blob["poses"][crop].astype(np.float32).reshape(-1, 52, 3)
        translation = trans[crop].astype(np.float32)
    if not np.isfinite(poses).all() or not np.isfinite(translation).all():
        stats["nonfinite_raw_motion"] += 1
        return [], stats
    rotation, translation = module.to_model_frame(poses, translation, "cpu")
    # The original slerp utility expresses target rate relative to SRC_FPS=20.
    rotation, translation = module.resample(rotation, translation, FPS * module.SRC_FPS / sampled_fps)
    if len(rotation) != frames:
        raise ValueError(f"{name}: computed resampling length disagrees with exporter")
    got = []
    for ident, groups in eligible.items():
        if not groups:
            continue
        mirrored = ident != name
        pair = module.mirror(rotation, translation) if mirrored else (rotation, translation)
        array = module.motion_feats(*pair, fk, FPS)
        if not np.isfinite(array).all():
            raise ValueError(f"{ident}: nonfinite 319D motion")
        target = exported / f"{ident}.npy"
        tmp = target.with_suffix(".partial.npy")
        np.save(tmp, array, allow_pickle=False)
        os.replace(tmp, target)
        for (a, b, scope), texts in groups.items():
            gid = f"hml:{ident}:{a}:{b}"
            got.append(
                {
                    "domain": "hml",
                    "sample_id": f"{gid}:{scope}",
                    "group_id": gid,
                    "source_id": source,
                    "clip_id": ident,
                    "mirrored": mirrored,
                    "start": a,
                    "end": b,
                    "fps": FPS,
                    "motion": f"hml_motion/{ident}.npy",
                    "captions": texts,
                    "caption_scope": scope,
                    "split": split,
                    "alignment_time_subsampled": (b - a > MAX_FRAMES),
                    "source_raw_fps": raw_fps,
                    "source_stride": interval.step,
                    "source_raw_first_frame": interval.start,
                    "source_total_export_frames": frames,
                }
            )
    return got, stats


def fd_rows(dataset, limit):
    groups = json.loads(Path(__file__).with_name("finedance_splits.json").read_text())
    result = {}
    for split, tracks in groups.items():
        rows = []
        for track in list(tracks)[:limit]:
            name = track + ".npy"
            paths = [
                dataset / folder / name
                for folder in ("train/motion_fea319", "train/wav2clip_fea", "Basic_music_fea/stft")
            ]
            motion, wav, basic = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
            if motion.shape[1] != 319 or wav.shape[1] != 512 or basic.shape[0] != 193:
                raise ValueError(f"Invalid feature dimensions for {track}")
            n = min(len(motion), len(wav), basic.shape[1])
            stride = 12 if split == "train" else MAX_FRAMES
            starts = range(0, n - MAX_FRAMES + 1, stride)
            for start in starts[:8] if limit else starts:
                end = start + MAX_FRAMES
                uid = f"fd:{track}:{start}:{end}"
                rows.append(
                    dict(
                        domain="fd",
                        sample_id=uid,
                        group_id=uid,
                        source_id=track,
                        motion=str(paths[0]),
                        music=str(paths[1]),
                        music_basic=str(paths[2]),
                        basic_transpose=True,
                        start=start,
                        end=end,
                        complex_music_policy="magnitude",
                        fps=FPS,
                        split=split,
                        song_group=tracks[track],
                        absolute_start=start,
                        absolute_end=end,
                    )
                )
        result[split] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description="Prepare source-disjoint training and validation windows.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--smplx", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit-per-split", type=int, help="Prepare a small local subset for a test run")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("Use a positive source count")
    torch.set_num_threads(args.threads)
    args.dataset, args.smplx = args.dataset.resolve(), args.smplx.resolve()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.with_name(out.name + ".preparing")
    recipe = dict(dataset=str(args.dataset), skeleton=file_sha256(args.smplx), limit=args.limit_per_split)
    with out.with_name("." + out.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            raise FileExistsError(f"Choose a fresh output directory. Existing manifests are in {out}.")
        stage.mkdir(exist_ok=True)
        marker = stage / "recipe.json"
        if marker.exists() and json.loads(marker.read_text()) != recipe:
            raise ValueError(f"Different inputs in partial run at {stage}")
        write_json(marker, recipe)
        fd = fd_rows(args.dataset, args.limit_per_split)
        hml, _ = hml_rows(args, stage, Counter())
        for split in ("train", "val"):
            bounded = [r for r in hml[split] if r["end"] - r["start"] <= MAX_FRAMES]
            for tag, records in (("fd", fd[split]), ("hml", bounded), ("hml_align", hml[split])):
                if not records:
                    raise ValueError(f"No usable {split} {tag} clips")
                write_rows(stage / f"{split}_{tag}.jsonl", records)
        stage.rename(out)
    print(f"Training and validation manifests written to {out}")


if __name__ == "__main__":
    main()
