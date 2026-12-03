"""Convert AMASS rotations using the original HumanML3D index and alignment training time base."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .hml_clock import frame_range
from .motion_representation_319 import SMPLXJoints, SRC_FPS, mirror, motion_feats, resample, to_model_frame


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--amass", type=Path, required=True, help="Directory containing the AMASS collections")
    p.add_argument("--index", type=Path, required=True, help="HumanML3D index.csv")
    p.add_argument("--smplx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--canonical-joints", type=Path, help="Check source length against HumanML3D joints/<id>.npy")
    p.add_argument("--id", action="append", help="Optional original clip ID, repeatable")
    args = p.parse_args()
    torch.set_num_threads(4)
    fk = SMPLXJoints(args.smplx, "cpu")
    with args.index.open() as f:
        records = list(csv.DictReader(f))
    selected = set(args.id or ())
    if selected:
        records = [r for r in records if Path(r["new_name"]).stem in selected]
        if {Path(r["new_name"]).stem for r in records} != selected:
            p.error("One or more requested IDs are absent from index.csv")
    args.output.mkdir(parents=True, exist_ok=False)
    written, skipped = [], {}
    for record in records:
        name = Path(record["new_name"]).stem
        rel = Path(record["source_path"]).relative_to("pose_data").with_suffix(".npz")
        source = args.amass / rel
        if not source.is_file():
            skipped[name] = "missing AMASS recording"
            continue
        with np.load(source, allow_pickle=False) as raw:
            fps = float(raw["mocap_framerate"])
            indices = frame_range(record, len(raw["trans"]), fps)
            canonical = args.canonical_joints
            if canonical is not None:
                target = canonical / (name + ".npy")
                if not target.exists() or len(np.load(target, mmap_mode="r")) != len(indices):
                    skipped[name] = "missing or mismatched canonical length"
                    continue
            if len(indices) < 2:
                skipped[name] = "fewer than two source frames"
                continue
            crop = slice(indices.start, indices.stop, indices.step)
            poses = raw["poses"][crop].astype(np.float32).reshape(-1, 52, 3)
            trans = raw["trans"][crop].astype(np.float32)
        rots, trans = to_model_frame(poses, trans, "cpu")
        measured_fps = fps / indices.step
        rots, trans = resample(rots, trans, 30 * SRC_FPS / measured_fps)
        for prefix, pair in (("", (rots, trans)), ("M", mirror(rots, trans))):
            features = motion_feats(*pair, fk, 30)
            if not np.isfinite(features).all():
                raise ValueError(f"Nonfinite features in {prefix}{name}")
            np.save(args.output / (prefix + name + ".npy"), features, allow_pickle=False)
        written.append(dict(id=name, frames=len(rots), source=str(rel), source_fps=fps,
                            first_frame=indices.start, source_stride=indices.step,
                            frames_per_caption_second=30 * SRC_FPS / measured_fps))
    (args.output / "conversion.json").write_text(json.dumps(dict(fps=30, written=written, skipped=skipped), indent=2))
    print(f"Converted {len(written)} clips plus mirrors. Skipped {len(skipped)}; see conversion.json.")
    if not written or (selected and skipped):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
