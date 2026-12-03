"""Train the FineDance music backbone and save its exponential moving average."""

import argparse
import copy
import fcntl
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix
from smplx.lbs import batch_rigid_transform, batch_rodrigues
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, get_worker_info

from method.balancer import AlignedMTLBalancer
from model.adan import Adan
from ..files import file_sha256
from ..networks.music_backbone import DanceDecoder
from ..networks.utils import make_beta_schedule
from ..runtime import MODEL
from .kinematics import PARENTS
from .state import atomic_save, restore_rng, rng_state, seed_everything


class MusicWindows(Dataset):
    """Cross-genre split, native music/dance timing and the original motion activity filter."""

    held_out = {63, 132, 143, 36, 98, 198, 130, 12, 211, 193, 179, 65, 137, 161, 92, 37, 109, 204, 144}
    ignored = {116, 117, 118, 119, 120, 121, 122, 123, 202, 130}

    def __init__(self, dataset, genre_path, tracks=None):
        train = [f"{i:03d}" for i in range(1, 212) if i not in self.held_out | self.ignored]
        if tracks:
            if not set(tracks) <= set(train) or len(set(tracks)) != len(tracks):
                raise ValueError("Select distinct tracks from the cross-genre training split")
            train = tracks
        with np.load(genre_path, allow_pickle=False) as z:
            self.genres = dict(zip(z["ids"].astype(str), z["features"]))
        self.windows, self.arrays, self.hashes = [], {}, {}
        for track in train:
            paths = [
                dataset / folder / (track + ".npy")
                for folder in ("train/motion_fea319", "train/wav2clip_fea", "Basic_music_fea/stft")
            ]
            motion, wav, spec = [np.load(p, allow_pickle=False, mmap_mode="r") for p in paths]
            if (motion.shape[1], wav.shape[1], spec.shape[0]) != (319, 512, 193):
                raise ValueError(f"Expected 319 motion and 512 + 193 music features for {track}")
            if np.asarray(self.genres[track]).shape != (512,):
                raise ValueError(f"Expected a 512-dimensional genre vector for {track}")
            length = min(len(motion), len(wav), spec.shape[1])
            starts = range(0, length - 119, 12)
            self.windows.extend((track, i) for i in starts if motion[i : i + 120].std(axis=0).mean() > 0.07)
            # The original loader normalizes overlapping crops in worker-local memory.
            self.arrays[track] = (motion[:length].astype(np.float32, copy=True), wav, spec.T)
            self.hashes[track] = [file_sha256(p) for p in paths]
        if not self.windows:
            raise ValueError("No training windows passed the activity filter")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        track, i = self.windows[index]
        motion, wav, spec = self.arrays[track]
        x = motion[i : i + 120]
        if get_worker_info() is None:
            x = x.copy()
        x[:, 4:7] = x[:, 4:7] - x[:1, 4:7]
        music = np.concatenate([wav[i : i + 120].real, spec[i : i + 120].real], axis=1).astype(np.float32)
        # DataLoader may defer collating several views of the same track, as in the archived loader.
        return x, music, self.genres[track]


class MusicObjective(torch.nn.Module):
    def __init__(self, skeleton):
        super().__init__()
        if Path(skeleton).suffix == ".npz":
            with np.load(skeleton, allow_pickle=False) as model:
                rest = model["J_regressor"] @ model["v_template"]
        else:
            rest = np.load(skeleton, allow_pickle=False)
        self.register_buffer("rest", torch.as_tensor(rest, dtype=torch.float32).reshape(55, 3))
        self.register_buffer("parents", torch.tensor(PARENTS))
        betas = torch.tensor(make_beta_schedule(schedule="cosine", n_timestep=1000), dtype=torch.float32)
        cumulative = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("signal", cumulative.sqrt())
        self.register_buffer("noise", (1.0 - cumulative).sqrt())
        self.balancer = AlignedMTLBalancer(scale_mode="min", scale_decoder_grad=False, compute_stats=False)

    def joints(self, motion):
        b, t = motion.shape[:2]
        angles = matrix_to_axis_angle(rotation_6d_to_matrix(motion[..., 7:].reshape(b * t, 52, 6)))
        angles = torch.cat((angles[:, :22], angles.new_zeros(b * t, 3, 3), angles[:, 22:]), dim=1)
        rotations = batch_rodrigues(angles.reshape(-1, 3)).reshape(b * t, 55, 3, 3)
        xyz, _ = batch_rigid_transform(rotations, self.rest.expand(b * t, -1, -1), self.parents)
        return xyz.reshape(b, t, 55, 3) + motion[..., None, 4:7]

    def forward(self, net, motion, music, genre):
        times = torch.randint(0, 1000, (len(motion),), device=motion.device)
        noisy = self.signal[times, None, None] * motion + self.noise[times, None, None] * torch.randn_like(
            motion
        )
        pred = net(noisy, music, times, genre, cond_drop_prob=0.25)
        xyz = self.joints(pred)
        feet = xyz[:, :, [7, 8, 10, 11]]
        foot_velocity = torch.zeros_like(feet)
        foot_velocity[:, :-1] = feet.diff(dim=1)
        foot_velocity = foot_velocity.masked_fill(~(pred[..., :4] > 0.95)[..., None], 0)
        losses = dict(
            reconstruction=F.mse_loss(pred, motion),
            velocity=F.mse_loss(pred[..., 4:].diff(dim=1), motion[..., 4:].diff(dim=1)),
            root_fk=F.mse_loss(xyz[:, :, :1], self.joints(motion)[:, :, :1]),
            foot_skate=foot_velocity.square().mean(),
        )
        weights = self.balancer.step(losses, list(net.parameters()), None)
        return sum(w * loss for w, loss in zip(weights, losses.values()))


def train(a):
    seed_everything(a.seed)
    data = MusicWindows(a.dataset, a.genre, a.tracks)
    if len(data) < a.batch_size:
        raise ValueError(f"{len(data)} windows cannot fill one batch of {a.batch_size}")
    loader = DataLoader(
        data,
        batch_size=a.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=a.workers,
        pin_memory=a.device == "cuda",
    )
    net = DanceDecoder(**MODEL).to(a.device)
    ema = copy.deepcopy(net).requires_grad_(False)
    loss_fn = MusicObjective(a.skeleton).to(a.device)
    opt = Adan(net.parameters(), lr=2e-4, weight_decay=0.02)
    settings = dict(
        tracks=data.hashes,
        genre=file_sha256(a.genre),
        skeleton=file_sha256(a.skeleton),
        batch_size=a.batch_size,
        seed=a.seed,
        workers=a.workers,
        max_batches=a.max_batches,
    )
    last, start = a.output / "last.pt", 0
    if a.resume:
        state = torch.load(last, weights_only=True, map_location="cpu", mmap=True)
        if state["format"] != "temudance-music" or state["settings"] != settings:
            raise ValueError("Resume inputs or training settings differ")
        net.load_state_dict(state["online"])
        ema.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        start = state["epoch"]
        del state
    elif any(a.output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory or use --resume: {a.output}")
    for epoch in range(start + 1, a.epochs + 1):
        total, batches = 0.0, 0
        for motion, music, genre in loader:
            loss = loss_fn(net, motion.to(a.device), music.to(a.device), genre.to(a.device))
            opt.zero_grad()
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite music training loss")
            loss.backward()
            opt.step()
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), net.parameters()):
                    avg.copy_(avg * 0.9999 + param * (1 - 0.9999))
            total, batches = total + loss.item(), batches + 1
            if a.max_batches and batches >= a.max_batches:
                break
        print(f"Epoch {epoch}   loss {total/batches:.6f}", flush=True)
        if epoch % a.save_every == 0 or epoch == a.epochs:
            weights = dict(format="temudance-music", model=ema.state_dict(), epoch=epoch)
            atomic_save(a.output / f"epoch-{epoch}.pt", weights)
            atomic_save(
                last,
                dict(
                    **weights,
                    online=net.state_dict(),
                    optimizer=opt.state_dict(),
                    settings=settings,
                    rng=rng_state(),
                ),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "genre", "skeleton", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=1300)
    p.add_argument("--batch-size", type=int, default=210)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tracks", nargs="+", help="Use a subset of training recordings for a short check")
    p.add_argument("--max-batches", type=int, help="Limit updates per epoch for a short check")
    a = p.parse_args()
    if (
        min(a.epochs, a.batch_size, a.save_every) < 1
        or a.workers < 0
        or (a.max_batches is not None and a.max_batches < 1)
    ):
        p.error(
            "Use positive epochs, batch size, save interval and batch limit, with a nonnegative worker count"
        )
    a.output.mkdir(parents=True, exist_ok=True)
    with a.output.with_name("." + a.output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a)


if __name__ == "__main__":
    main()
