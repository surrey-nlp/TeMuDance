"""Inference-only extraction of the original cosine DDIM sampler (50 steps, eta=1)."""
from functools import partial
import torch
from torch import nn
from tqdm import tqdm
from .networks.utils import extract, make_beta_schedule

def identity(t, *args, **kwargs):
    return t

class GaussianDiffusion(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.n_timestep = 1000
        self.guidance_weight = 2.7
        self.clip_denoised = True
        betas = torch.Tensor(make_beta_schedule(schedule="cosine", n_timestep=1000))
        alphas = 1.0 - betas
        cumulative = torch.cumprod(alphas, axis=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", cumulative)
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0/cumulative))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0/cumulative-1))

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def model_predictions(self, x, cond, t, genre, weight=None, clip_x_start=False):
        weight = weight if weight is not None else self.guidance_weight
        model_output = self.model.guided_forward(x, cond, t, genre, weight)
        maybe_clip = partial(torch.clamp, min=-1.0, max=1.0) if clip_x_start else identity
        x_start = model_output
        x_start = maybe_clip(x_start)
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return (pred_noise, x_start)

    @torch.no_grad()
    def ddim_sample(self, shape, motion, cond, genre, **kwargs):
        batch, device, total_timesteps, sampling_timesteps, eta = (shape[0], self.betas.device, self.n_timestep, 50, 1)
        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        x = torch.randn(shape, device=device)
        cond = cond.to(device)
        genre = genre.to(device)
        x_start = None
        for time, time_next in tqdm(time_pairs, desc='sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start, *_ = self.model_predictions(x, cond, time_cond, genre, clip_x_start=self.clip_denoised)
            if time_next < 0:
                x = x_start
                continue
            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            noise = torch.randn_like(x)
            x = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
        return x
