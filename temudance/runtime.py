"""Load the three pretrained inference state dictionaries."""
import json
from pathlib import Path

import torch

from .files import file_sha256
from .networks.control import ControlledDenoiser
from .networks.network import DanceDecoder as ControlBackbone
from .networks.prior import DanceDecoder as MusicBackbone
from .networks.temporal import TemporalAlignment
from .networks.three_part import ThreePartMotionEncoder

RELEASE = json.loads(Path(__file__).with_name("release.json").read_text())
MODEL = dict(nfeats=319, seq_len=120, latent_dim=512, ff_size=1024, num_layers=8,
             num_heads=8, cond_feature_dim=705, dropout=0.1)


def read_weights(directory, role):
    entry = RELEASE["checkpoints"][role]
    path = Path(directory) / entry["filename"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Unexpected {role} checkpoint digest for {path}")
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def load_music(directory, device):
    net = MusicBackbone(**MODEL)
    net.load_state_dict(read_weights(directory, "music"), strict=True)
    return net.eval().requires_grad_(False).to(device)


def load_control(directory, device, text_model=None):
    prior = ControlBackbone(**MODEL, finetune=False, contrastive=False, skip_text_backbone=True)
    prior.hierarchical_motion_encoder = ThreePartMotionEncoder()
    weights = read_weights(directory, "music")
    result = prior.load_state_dict(weights, strict=False)
    # This constructor also declares text/contrastive layers unused by the frozen music path.
    required = ("hierarchical_motion_encoder.", "cond_basic.", "cond_mlp_basic.", "text_mlp.",
                "time_mlp.", "to_time_cond.", "to_time_tokens.", "null_cond_", "norm_cond.",
                "non_attn_cond_projection.", "seqTransDecoder.", "final_layer.")
    if result.unexpected_keys or any(k.startswith(required) for k in result.missing_keys):
        raise ValueError("The frozen music weights do not match the ControlNet backbone")
    model = ControlledDenoiser(prior)
    model.controller.load_state_dict(read_weights(directory, "controlnet"), strict=True)
    cfg = RELEASE["alignment_model"].copy()
    if text_model:
        cfg.update(text_model=text_model, local_files_only=True)
    encoder = TemporalAlignment(cfg)
    encoder.load_state_dict(read_weights(directory, "alignment"), strict=True)
    return model.eval().requires_grad_(False).to(device), encoder.eval().requires_grad_(False).to(device)
