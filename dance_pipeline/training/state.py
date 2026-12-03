import json
import os
import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    state["numpy"] = {
        "algorithm": np.random.get_state()[0],
        "keys": torch.from_numpy(np.random.get_state()[1].astype(np.int64)),
        "position": np.random.get_state()[2],
        "has_gauss": np.random.get_state()[3],
        "cached_gaussian": np.random.get_state()[4],
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    value = state["numpy"]
    np.random.set_state(
        (
            value["algorithm"],
            value["keys"].numpy().astype(np.uint32),
            value["position"],
            value["has_gauss"],
            value["cached_gaussian"],
        )
    )
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(path, blob):
    temp = path.with_suffix(".part")
    torch.save(blob, temp)
    os.replace(temp, path)


def reset_uncommitted_log(path, committed_step):
    if path.is_file():
        rows = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial append from interruption
            if row["step"] <= committed_step:
                rows.append(json.dumps(row) + "\n")
        atomic_text(path, "".join(rows))


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(text)
    os.replace(temporary, path)
