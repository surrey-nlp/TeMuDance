"""Explicit JSONL pairs, grouped splits, deterministic evaluation and padding masks."""

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def numeric_id(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def read_manifest(path):
    path = Path(path)
    records = []
    seen = set()
    hashes = {}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            required = {"domain", "sample_id", "group_id", "source_id", "start", "end"}
            if not required <= record.keys() or record["domain"] not in ("hml", "fd"):
                raise ValueError(f"{path}:{line_number}: missing fields or invalid domain")
            if record["sample_id"] in seen:
                raise ValueError(f"Duplicate sample_id: {record['sample_id']}")
            seen.add(record["sample_id"])
            if record["domain"] == "hml" and not record.get("captions"):
                raise ValueError("HumanML3D records need annotated captions")
            if "motion" not in record or "cache_file" in record:
                raise ValueError(f"Expected original motion arrays at {path}:{line_number}")
            if record["domain"] == "fd" and not {"music", "music_basic"} <= record.keys():
                raise ValueError("FineDance records need music and music_basic paths")
            if record["start"] < 0 or record["end"] <= record["start"]:
                raise ValueError("Invalid sequence frame range")
            uid = numeric_id(record["group_id"])
            if uid in hashes and hashes[uid] != record["group_id"]:
                raise ValueError("ID hash collision")
            hashes[uid] = record["group_id"]
            for key in ("motion", "music", "music_basic", "cache_file"):
                if key in record:
                    p = Path(record[key])
                    record[key] = str((path.parent / p).resolve() if not p.is_absolute() else p)
            records.append(record)
    if not records:
        raise ValueError(f"Empty manifest: {path}; prepare the data first")
    if len({r["domain"] for r in records}) != 1:
        raise ValueError("A manifest must contain one domain")
    return records


def check_split_disjoint(manifests):
    """Prevent source-track and original/mirrored-HML leakage between splits."""
    seen = {}
    for split, records in manifests.items():
        for record in records:
            key = (record["domain"], record["source_id"])
            if key in seen and seen[key] != split:
                raise ValueError(f"Split leakage: {key} occurs in {seen[key]} and {split}")
            seen[key] = split


@lru_cache(maxsize=8)
def load_array(path):
    # Raw array files only. Legacy pickled datasets must be converted explicitly.
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D feature array: {path}, got {array.shape}")
    return array


def feature_array(path, dim, transpose=False, magnitude=False):
    array = load_array(path)
    if transpose:
        array = array.T
    if array.shape[1] != dim:
        raise ValueError(f"{path}: expected [T,{dim}], got {array.shape}")
    if np.iscomplexobj(array):
        if not magnitude:
            raise ValueError(f"Unexpected complex features: {path}")
        array = np.abs(array)
    return array


def resize_and_pad(array, max_frames):
    length = min(len(array), max_frames)
    if length <= 0:
        raise ValueError("Empty sequence")
    if len(array) > max_frames:
        array = array[np.linspace(0, len(array) - 1, max_frames).astype(np.int64)]
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("NaN or Inf in feature sequence; fix preprocessing before training")
    result = np.zeros((max_frames, array.shape[1]), dtype=np.float32)
    result[:length] = array
    return torch.from_numpy(result), torch.arange(max_frames) >= length


class PairDataset(Dataset):
    def __init__(self, manifest, max_frames=120, training=False, root_relative=False):
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        self.path = Path(manifest)
        self.records = read_manifest(manifest)
        self.max_frames = max_frames
        self.training = training
        self.root_relative = root_relative
        self.domain = self.records[0]["domain"]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        start, end = record["start"], record["end"]
        motion = feature_array(record["motion"], 319)
        if end > len(motion):
            raise ValueError(f"Frame range exceeds motion length: {record['sample_id']}")
        motion = motion[start:end]
        sample = {
            "id": numeric_id(record["group_id"]),
            "sample_id": record["sample_id"],
            "group_id": record["group_id"],
        }
        if self.domain == "fd":
            music = feature_array(record["music"], 512, magnitude=True)
            basic = feature_array(
                record["music_basic"], 193, transpose=record.get("basic_transpose", True), magnitude=True
            )
            if end > min(len(music), len(basic)):
                raise ValueError(f"Frame range exceeds music length: {record['sample_id']}")
            music = np.concatenate([music[start:end], basic[start:end]], axis=1)
            sample["music"], sample["music_mask"] = resize_and_pad(music, self.max_frames)
        else:
            sample["texts"] = random.choice(record["captions"]) if self.training else record["captions"][0]
            sample["captions"] = record["captions"]
        sample["motion"], sample["motion_mask"] = resize_and_pad(motion, self.max_frames)
        if self.root_relative:
            valid = ~sample["motion_mask"]
            sample["motion"][valid, 4:7] -= sample["motion"][0, 4:7].clone()
        return sample


def collate_pairs(samples):
    batch = {
        "ids": torch.tensor([s["id"] for s in samples], dtype=torch.long),
        "sample_ids": [s["sample_id"] for s in samples],
        "group_ids": [s["group_id"] for s in samples],
    }
    for key in ("motion", "motion_mask", "music", "music_mask"):
        if key in samples[0]:
            batch[key] = torch.stack([s[key] for s in samples])
    if "texts" in samples[0]:
        batch["texts"] = [s["texts"] for s in samples]
        batch["captions"] = [s["captions"] for s in samples]
    return batch


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
