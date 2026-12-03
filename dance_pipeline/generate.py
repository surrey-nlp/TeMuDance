"""Generate a four-second dance from a music pool, optionally with a timed action."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .conditions import encode_conditions
from .music_ddim import GaussianDiffusion
from .runtime import RELEASE, load_control, load_music
from .sampling import DiffusionSchedule, sample


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("checkpoints"))
    p.add_argument("--trained", action="store_true", help="Read trained.json from an exported local training run")
    p.add_argument("--music-pool", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--text")
    p.add_argument("--start", type=int, help="Optional first controlled frame (inclusive); supply with --end")
    p.add_argument("--end", type=int, help="Optional end frame (exclusive); the default is the whole clip")
    p.add_argument("--text-model", help="Optional local DistilBERT directory, including tokenizer")
    p.add_argument("--smplx", type=Path, help="Optional SMPLX_NEUTRAL.npz to also save 55 joint positions")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.weights / "trained.json").read_text()) if args.trained else RELEASE
    if args.output.exists():
        p.error(f"Output already exists: {args.output}")
    if args.text is None:
        if args.start is not None or args.end is not None:
            p.error("Frame bounds require --text")
    else:
        if not args.text.strip():
            p.error("Supply a nonempty action description for --text")
        if args.start is None and args.end is None:
            args.start, args.end = 0, 120
        elif args.start is None or args.end is None or not 0 <= args.start < args.end <= 120:
            p.error("Supply both frame bounds with 0 <= start < end <= 120, or omit both")
    if args.device == "cpu":
        torch.set_num_threads(4)
    with np.load(args.music_pool, allow_pickle=False) as pool:
        music, genre, names = pool["cond"], pool["cls"], pool["names"]
        if (music.shape != (len(names), 120, 705) or genre.shape != (len(names), 512)
                or not 0 <= args.index < len(names)):
            p.error("Expected a valid pool index, [N,120,705] music and [N,512] genre")
        track = str(names[args.index])
        music, genre = [torch.as_tensor(v[args.index:args.index+1], device=args.device, dtype=torch.float32)
                        for v in (music, genre)]
    if not torch.isfinite(music).all() or not torch.isfinite(genre).all():
        p.error("Music or genre features contain nonfinite values")
    if args.text is None:
        sampler = GaussianDiffusion(load_music(args.weights, args.device, manifest)).to(args.device).eval()
        torch.manual_seed(args.seed)
        motion = sampler.ddim_sample((1, 120, 319), None, music, genre)
        guidance, eta = 2.7, 1
    else:
        model, encoder = load_control(args.weights, args.device, args.text_model, manifest)
        fade = 4 if args.end - args.start < 120 else 0
        condition = encode_conditions(encoder, [[dict(text=args.text, start=args.start, end=args.end, fade=fade)]])
        motion = sample(model, DiffusionSchedule().to(args.device), music, genre, condition,
                        seed=args.seed, steps=50, text_scale=1.)
        guidance, eta = 1., 0
    if not torch.isfinite(motion).all():
        raise FloatingPointError("Nonfinite generated motion")
    output = {"motion": motion[0].cpu().numpy()}
    if args.smplx:
        from pytorch3d.transforms import rotation_6d_to_matrix
        from .preprocessing.motion_representation_319 import SMPLXJoints
        rotations = rotation_6d_to_matrix(motion[0, :, 7:].reshape(120, 52, 6))
        output["joints"] = SMPLXJoints(args.smplx, args.device)(rotations, motion[0, :, 4:7]).cpu().numpy()
    output["metadata"] = json.dumps(dict(track=track, seed=args.seed, text=args.text, start=args.start,
                                        end=args.end, fps=30, steps=50, music_guidance=guidance, eta=eta))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **output)


if __name__ == "__main__":
    main()
