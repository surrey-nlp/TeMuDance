"""Use either the official inference weights or a checkpoint from this training pipeline."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..files import file_sha256
from ..networks.temporal import TemporalAlignment
from ..runtime import RELEASE, control_backbone


def checkpoint(path, role):
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(blob.get("format"), str):
        kind, key = {
            "alignment": ("temudance-temporal-alignment", "encoder"),
            "music": ("temudance-music", "model"),
            "controlnet": ("temudance-motion-bank-controlnet", "controller"),
        }[role]
        if blob["format"] != kind:
            raise ValueError(f"Expected a {role} checkpoint at {path}")
        return blob[key], blob
    if file_sha256(path) != RELEASE["checkpoints"][role]["sha256"]:
        raise ValueError(f"Unknown {role} state dictionary at {path}")
    return blob, {}


def load_encoder(path, device, text_model=None):
    state, meta = checkpoint(path, "alignment")
    cfg = dict(meta.get("model_config", RELEASE["alignment_model"]))
    if text_model:
        cfg.update(text_model=text_model, local_files_only=True)
    model = TemporalAlignment(cfg)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def load_control_base(path, device):
    state, _ = checkpoint(path, "music")
    return control_backbone(state).requires_grad_(False).eval().to(device)


def verify_alignment_folds(data, path):
    _, meta = checkpoint(path, "alignment")
    if not meta:
        return  # Official checkpoint is validated by its published digest.
    for key, expected in meta["training_spec"]["manifests"].items():
        manifest = data / (key + ".jsonl")
        whole = data / (key + "_align.jsonl")
        if key.endswith("_hml") and whole.exists():
            manifest = whole
        if file_sha256(manifest) != expected:
            raise ValueError(f"Different alignment training/validation manifest at {manifest}")


def main():
    p = argparse.ArgumentParser(description="Export trained weights for the generation command.")
    for key in ("alignment", "music", "controlnet", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    _, control = checkpoint(args.controlnet, "controlnet")
    if control:
        deps = control["sources"]
        if deps["base"] != file_sha256(args.music) or deps["align_sha256"] != file_sha256(args.alignment):
            p.error("The selected music and alignment files differ from the ones used to train ControlNet")
    elif any(
        file_sha256(getattr(args, role)) != RELEASE["checkpoints"][role]["sha256"]
        for role in ("music", "alignment")
    ):
        p.error("The released ControlNet belongs with the two official upstream checkpoints")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp) / "weights"
        bundle.mkdir()
        manifest = {"checkpoints": {}, "alignment_model": RELEASE["alignment_model"].copy()}
        for role, entry in RELEASE["checkpoints"].items():
            weights, meta = checkpoint(getattr(args, role), role)
            filename = entry["filename"]
            torch.save(weights, bundle / filename)
            manifest["checkpoints"][role] = {"filename": filename, "sha256": file_sha256(bundle / filename)}
            if role == "alignment" and meta:
                manifest["alignment_model"] = meta["model_config"].copy()
        (bundle / "trained.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(bundle, args.output)


if __name__ == "__main__":
    main()
