"""Load the three pretrained inference state dictionaries."""
import json
from pathlib import Path

import torch

from .files import file_sha256
from .networks.control import ControlledDenoiser
from .networks.network import DanceDecoder as ControlBackbone
from .networks.music_backbone import DanceDecoder as MusicBackbone
from .networks.temporal import TemporalAlignment
from .networks.three_part import ThreePartMotionEncoder

RELEASE = json.loads(Path(__file__).with_name("release.json").read_text())
MODEL = dict(nfeats=319, seq_len=120, latent_dim=512, ff_size=1024, num_layers=8,
             num_heads=8, cond_feature_dim=705, dropout=0.1)


def read_weights(directory, role, manifest=RELEASE):
    entry = manifest["checkpoints"][role]
    path = Path(directory) / entry["filename"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Unexpected {role} checkpoint digest for {path}")
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def load_music(directory, device, manifest=RELEASE):
    net = MusicBackbone(**MODEL)
    net.load_state_dict(read_weights(directory, "music", manifest), strict=True)
    return net.eval().requires_grad_(False).to(device)


def load_alignment(directory, device, text_model=None, manifest=RELEASE):
    cfg = manifest["alignment_model"].copy()
    if text_model:
        cfg.update(text_model=text_model, local_files_only=True)
    encoder = TemporalAlignment(cfg)
    encoder.load_state_dict(read_weights(directory, "alignment", manifest), strict=True)
    return encoder.eval().requires_grad_(False).to(device)


def control_backbone(weights):
    prior = ControlBackbone(**MODEL, finetune=False, contrastive=False, skip_text_backbone=True)
    prior.hierarchical_motion_encoder = ThreePartMotionEncoder()
    result = prior.load_state_dict(weights, strict=False)
    # This constructor also declares text/contrastive layers unused by the frozen music path.
    required = ("hierarchical_motion_encoder.", "cond_basic.", "cond_mlp_basic.", "text_mlp.",
                "time_mlp.", "to_time_cond.", "to_time_tokens.", "null_cond_", "norm_cond.",
                "non_attn_cond_projection.", "seqTransDecoder.", "final_layer.")
    if result.unexpected_keys or any(k.startswith(required) for k in result.missing_keys):
        raise ValueError("The frozen music weights do not match the ControlNet backbone")
    return prior


def load_control(directory, device, text_model=None, manifest=RELEASE):
    model = ControlledDenoiser(control_backbone(read_weights(directory, "music", manifest)))
    model.controller.load_state_dict(read_weights(directory, "controlnet", manifest), strict=True)
    return model.eval().requires_grad_(False).to(device), load_alignment(directory, device, text_model, manifest)
