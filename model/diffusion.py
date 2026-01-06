import copy
import os
import pickle
from pathlib import Path
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from p_tqdm import p_map
from pytorch3d.transforms import (axis_angle_to_quaternion,
                                  quaternion_to_axis_angle)
from tqdm import tqdm
from dataset.quaternion import ax_from_6v, quat_slerp
from vis import skeleton_render, process_dataset
from vis import SMPLX_Skeleton
from dataset.preprocess import My_Normalizer as Normalizer
from .utils import extract, make_beta_schedule
import pdb

from torch.nn.utils.rnn import pad_sequence




def identity(t, *args, **kwargs):
    return t

class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(
            current_model.parameters(), ma_model.parameters()
        ):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        opt,
        horizon,
        repr_dim,
        smplx_model,
        n_timestep=1000,
        schedule="linear",
        loss_type="l1",
        clip_denoised=True,
        predict_epsilon=True,
        guidance_weight=3,
        use_p2=False,
        cond_drop_prob=0.2,
        do_normalize=False,
        lambda_prior_preserv=0.25,
        lora_finetune = False,
        ema_teacher_beta= 0.999,
    ):
        super().__init__()
        self.horizon = horizon
        self.transition_dim = repr_dim
        self.model = model
        self.ema = EMA(0.9999)
        self.master_model = copy.deepcopy(self.model)
        self.normalizer = None
        self.do_normalize = do_normalize
        self.opt = opt
        self.lambda_prior_preserv = lambda_prior_preserv
        self.cond_drop_prob = cond_drop_prob
        self.lora_finetune = lora_finetune
        
        # ==== Contrastive learning (InfoNCE) ====
        # 推出 latent_dim
        try:
            self.latent_dim = getattr(self.model.final_layer, 'in_features', None) or self.model.final_layer.weight.shape[1]
        except Exception:
            self.latent_dim = 512
            
        self.teacher = getattr(self.model, "teacher", None)
        self.enable_contrastive   = bool(getattr(self.model, "contrastive", False))
        self.contrastive_w_music  = float(getattr(self.model, "contrastive_w_music", 0.0))
        self.contrastive_w_text   = float(getattr(self.model, "contrastive_w_text", 0.0))
        



        # make a SMPL instance for FK module
        self.smplx_fk = smplx_model

        betas = torch.Tensor(
            make_beta_schedule(schedule=schedule, n_timestep=n_timestep)
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timestep = int(n_timestep)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        self.guidance_weight = guidance_weight

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1)
        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

        ## log calculation clipped because the posterior variance
        ## is 0 at the beginning of the diffusion chain
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

        # p2 weighting
        self.p2_loss_weight_k = 1
        self.p2_loss_weight_gamma = 0.5 if use_p2 else 0
        self.register_buffer(
            "p2_loss_weight",
            (self.p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod))
            ** -self.p2_loss_weight_gamma,
        )

        ## get loss coefficients and initialize objective
        self.loss_fn = F.mse_loss if loss_type == "l2" else F.l1_loss

        # ---- new-format pseudo env (motion_pair_bank) ----
        self.motion_pair_bank = None
        self._fd2hml = {}
        self._hml2fd = {}
        self._hml_text_map = {}
        self._fd_music_feats_map = {}
        self._fd_text_raw_map = {}

        # misc for contrastive
        self.last_contrastive = {}
        self._pending_queue_update = []
        
    @torch.no_grad()
    def _safe_update_queue(self):
        """在 backward 后安全更新队列"""
        if not hasattr(self, "_pending_queue_update") or len(self._pending_queue_update) == 0:
            return
        for k, domain in self._pending_queue_update:
            self._dequeue_and_enqueue(k, domain=domain)
        self._pending_queue_update.clear()
    # ----------------- new-format pseudo env API ----------------- #
    
    def set_motion_pair_bank(self, motion_bank: dict):
        """
        接收新版本缓存（build_motion2motion_top1 保存的 dict），展开成快捷字段。
        约定字段：
          - fd2hml: dict[fd_name] -> {"hml_name","sim","hml_text",...}
          - hml2fd: dict[hml_name] -> {"fd_name","sim",...}
          - hml_text_map: dict[hml_name] -> text
          - fd_music_feats_map: dict[fd_name] -> [L,C] 的 music 特征
          - fd_text_raw_map: dict[fd_name] -> 原始文本（可选）
        """
        self.motion_pair_bank = motion_bank or {}
        self._fd2hml = dict(self.motion_pair_bank.get("fd2hml", {}))
        self._hml2fd = dict(self.motion_pair_bank.get("hml2fd", {}))
        self._hml_text_map = dict(self.motion_pair_bank.get("hml_text_map", {}))
        self._fd_music_feats_map = dict(self.motion_pair_bank.get("fd_music_feats_map", {}))
        self._fd_text_raw_map = dict(self.motion_pair_bank.get("fd_text_raw_map", {}))

    @torch.no_grad()
    def _pseudo_music_by_hml_names(
        self,
        names_hml,
        fallback_like: torch.Tensor,   # [B, L, C] 仅用于获取 dtype/device/C
        device,
        sim: float = None,
        return_mask: bool = False,
    ):
        """
        给定一批 HML 名字，返回与其 top-1 FD 配对得到的 GT music cond（变长补零对齐）。
        - 若未命中或相似度低于阈值 -> 返回 [1, C] 的全零占位
        - 输出尺寸: [B, Lmax, C]；可选返回命中掩码 [B]

        仅查当前 batch 的名字；不扫描全库。
        """
        assert fallback_like.ndim == 3, "fallback_like 应为 [B, L, C]"
        B, _, C = fallback_like.shape
        dtype = fallback_like.dtype
        dev   = device

        # 阈值
        thr = float(sim) if (sim is not None) else float(getattr(self, "sim_threshold", 0.0))
        
        # 没有 bank 或空 batch：直接返回全零占位
        if not names_hml or not isinstance(names_hml, (list, tuple)) or self.motion_pair_bank is None:
            zeros = torch.zeros((len(names_hml), 1, C), dtype=dtype, device=dev)
            if return_mask:
                mask = torch.zeros((len(names_hml),), dtype=torch.float32, device=dev)
                return zeros, mask
            return zeros

        seqs   = []
        m_hits = []

        for nm in names_hml:
            hit = self._hml2fd.get(str(nm))
            paired  = (hit is not None) and (float(hit.get("sim", 0.0)) >= thr)

            t = None
            if paired:
                
                # 优先取 pair 里自带的 music_feats；否则回退到 fd_name -> map
                t = hit.get("music_feats", None)
                if t is None:
                    fdn = hit.get("fd_name", "")
                    t   = self._fd_music_feats_map.get(fdn, None)
                paired = t is not None

            if paired:
                t = torch.as_tensor(t, dtype=dtype, device=dev)       # [Li, C?] or [C]
                if t.ndim == 1:
                    t = t.unsqueeze(0)                                 # -> [1, C?]
                # 通道对齐（>C 截断，<C 右侧补零）
                if t.size(-1) != C:
                    if t.size(-1) > C:
                        t = t[..., :C]
                    else:
                        pad = (0, C - t.size(-1))                      # 右侧补
                        t = torch.nn.functional.pad(t, pad)
                seqs.append(t)
                m_hits.append(1.0)
            else:
                seqs.append(torch.zeros((1, C), dtype=dtype, device=dev))
                m_hits.append(0.0)

        # 变长 -> [B, Lmax, C]
        cond_tensor = pad_sequence(seqs, batch_first=True)  # [B, Lmax, C]
        if return_mask:
            mask = torch.tensor(m_hits, dtype=torch.float32, device=dev)
            return cond_tensor, mask
        return cond_tensor
    
    @torch.no_grad()
    def _pseudo_text_by_fd_names(
        self,
        names_fd,
        sim: float = None,
        return_mask: bool = False,
    ):
        """
        输入:
        - names_fd: List[str]，FD 文件名（按 batch 顺序）

        输出:
        - hml_texts: List[str]，与每个 FD 配对到的 HML GT 文本；未命中返回 ""
        - (可选) mask: Tensor[B]，命中=1.0，未命中=0.0（CPU；若需放 GPU 再 .to(device)）
        """
        thr = float(sim) if (sim is not None) else float(getattr(self, "sim_threshold", 0.0))

        # 空输入直接返回
        if not names_fd:
            if return_mask:
                return [], torch.empty(0, dtype=torch.float32)
            return []

        out, mask = [], []
        fd2hml = self._fd2hml
        hml_text_map = self._hml_text_map

        for nm in names_fd:
            rec = fd2hml.get(str(nm))
            ok  = (rec is not None) and (float(rec.get("sim", 0.0)) >= thr)

            if ok:
                txt = rec.get("hml_text")
                # 兼容 hml_text 可能是 list/tuple 的情况
                if isinstance(txt, (list, tuple)):
                    txt = txt[0] if len(txt) > 0 else ""
                if not txt:
                    # 回退到总表
                    txt = hml_text_map.get(rec.get("hml_name", ""), "")
                out.append(str(txt) if txt is not None else "")
                mask.append(1.0)
            else:
                out.append("")
                mask.append(0.0)

        if return_mask:
            return out, torch.tensor(mask, dtype=torch.float32)
        return out
    # -------------------------- diffusion core -------------------------- #
    # ------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        """
            if self.predict_epsilon, model output is (scaled) noise;
            otherwise, model predicts x0 directly
        """
        if self.predict_epsilon:
            return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise
    
    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )
    
    def model_predictions(self, x, cond, t, text, cls_t,  weight=None, clip_x_start = False):
        weight = weight if weight is not None else self.guidance_weight
        model_output = self.model.guided_forward(x, cond, t, text, cls_t, weight)
        maybe_clip = partial(torch.clamp, min = -1., max = 1.) if clip_x_start else identity
        
        x_start = model_output
        x_start = maybe_clip(x_start)
        pred_noise = self.predict_noise_from_start(x, t, x_start)

        return pred_noise, x_start

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    @torch.no_grad()
    def p_mean_variance(self, x, cond, t, text, cls_t):
        # guidance clipping
        if t[0] > 1.0 * self.n_timestep:
            weight = min(self.guidance_weight, 0)
        elif t[0] < 0.1 * self.n_timestep:
            weight = min(self.guidance_weight, 1)
        else:
            weight = self.guidance_weight

        x_recon = self.predict_start_from_noise(
            x, t=t, noise=self.model.guided_forward(x, cond, t, text, cls_t, weight)
        )

        if self.clip_denoised:
            x_recon.clamp_(-1.0, 1.0)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance, x_recon

    @torch.no_grad()
    def p_sample(self, x, cond, t, text, cls_t):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(
            x=x, cond=cond, t=t, text = text , cls_t = cls_t
        )
        noise = torch.randn_like(model_mean)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(
            b, *((1,) * (len(noise.shape) - 1))
        )
        x_out = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
        return x_out, x_start

    @torch.no_grad()
    def p_sample_loop(
        self,
        shape,
        cond,
        noise=None,
        constraint=None,
        return_diffusion=False,
        start_point=None,
    ):
        device = self.betas.device

        # default to diffusion over whole timescale
        start_point = self.n_timestep if start_point is None else start_point
        batch_size = shape[0]
        x = torch.randn(shape, device=device) if noise is None else noise.to(device)
        cond = cond.to(device)

        if return_diffusion:
            diffusion = [x]

        for i in tqdm(reversed(range(0, start_point))):
            # fill with i
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x, _ = self.p_sample(x, cond, timesteps, text=None, cls_t=None)

            if return_diffusion:
                diffusion.append(x)

        if return_diffusion:
            return x, diffusion
        else:
            return x
        
    @torch.no_grad()
    def ddim_sample(self, shape, motion, cond,  text, cls_t, **kwargs):
        batch, device, total_timesteps, sampling_timesteps, eta = shape[0], self.betas.device, self.n_timestep, 50, 1

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)   # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:])) # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        x = torch.randn(shape, device = device)
        cond = cond.to(device)
        cls_t = cls_t.to(device)
        x_start = None

        for time, time_next in tqdm(time_pairs, desc = 'sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start, *_ = self.model_predictions(
                x, cond, time_cond,  text, cls_t, clip_x_start = self.clip_denoised)

            if time_next < 0:
                x = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(x)

            x = x_start * alpha_next.sqrt() + \
                  c * pred_noise + \
                  sigma * noise
        return x
    
    @torch.no_grad()
    def long_ddim_sample(self, shape, cond, text, cls_t, **kwargs):
        batch, device, total_timesteps, sampling_timesteps, eta = shape[0], self.betas.device, self.n_timestep, 50, 1
        
        if batch == 1:
            return self.ddim_sample(shape, None, cond, text, cls_t)

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)   # [-1, 0, 1, 2, ..., T-1] when sampling_timesteps == total_timesteps
        times = list(reversed(times.int().tolist()))
        weights = np.clip(np.linspace(0, self.guidance_weight * 2, sampling_timesteps), None, self.guidance_weight)
        time_pairs = list(zip(times[:-1], times[1:], weights)) # [(T-1, T-2), (T-2, T-3), ..., (1, 0), (0, -1)]

        x = torch.randn(shape, device = device)
        cond = cond.to(device)
        text = text.to(device)
        cls_t = cls_t.to(device)
        
        assert batch > 1
        assert x.shape[1] % 2 == 0
        half = x.shape[1] // 2

        x_start = None

        for time, time_next, weight in tqdm(time_pairs, desc = 'sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            pred_noise, x_start, *_ = self.model_predictions(
                x, cond, time_cond, text, cls_t, weight=weight, clip_x_start = self.clip_denoised) 

            if time_next < 0:
                x = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(x)

            x = x_start * alpha_next.sqrt() + \
                  c * pred_noise + \
                  sigma * noise
            
            if time > 0:
                # the first half of each sequence is the second half of the previous one
                x[1:, :half] = x[:-1, half:]
        return x

    @torch.no_grad()
    def inpaint_loop(
        self,
        shape,
        motion,
        cond,
        text,
        cls_t,
        noise=None,
        constraint=None,
        return_diffusion=False,
        start_point=None,
    ):
        device = self.betas.device

        batch_size = shape[0]
        #x: 15 x 120 x 319
        x = torch.randn(shape, device=device) if noise is None else noise.to(device)
        
        #cond: 15, 120, 705]
        cond = cond.to(device)
        #text:[15, 512]
        text = text.to(device)
        cls_t = cls_t.to(device)
        
        
        if return_diffusion:
            diffusion = [x]
        constraint = {}
        # 创建一个 mask，将前 50 个时间步固定
        constraint["mask"] = torch.zeros((x.shape[0], x.shape[1], x.shape[2]))
        constraint["mask"][:, :, :] = 1
        constraint["mask"][:, :, :8] = 0  # 前 50 步设置为 1，表示要固定
        constraint["mask"][:, :, 9*6:11*6] = 0 
        constraint["mask"][:, :, 12*6:14*6] = 0 
        constraint["mask"][:, :, 15*6:17*6] = 0 
        constraint["mask"][:, :, 18*6:20*6] = 0 

        # 定义 value，比如这里我们可以用一个全零张量作为固定的值
        constraint["value"] = motion

        
        mask = constraint["mask"].to(device)  # batch x horizon x channels
        value = constraint["value"].to(device)  # batch x horizon x channels

        start_point = self.n_timestep if start_point is None else start_point
        for i in tqdm(reversed(range(0, start_point))):
            # fill with i
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)

            # sample x from step i to step i-1
            x, _ = self.p_sample(x, cond,timesteps, text, cls_t)
            # enforce constraint between each denoising step
            value_ = self.q_sample(value, timesteps - 1) if (i > 0) else x
            x = value_ * mask + (1.0 - mask) * x

            if return_diffusion:
                diffusion.append(x)

        if return_diffusion:
            return x, diffusion
        else:
            return x

    @torch.no_grad()
    def long_inpaint_loop(
        self,
        shape,
        cond,
        noise=None,
        constraint=None,
        return_diffusion=False,
        start_point=None,
    ):
        device = self.betas.device

        batch_size = shape[0]
        x = torch.randn(shape, device=device) if noise is None else noise.to(device)
        cond = cond.to(device)
        
        if return_diffusion:
            diffusion = [x]

        assert x.shape[1] % 2 == 0
        if batch_size == 1:
            # there's no continuation to do, just do normal
            return self.p_sample_loop(
                shape,
                cond,
                noise=noise,
                constraint=constraint,
                return_diffusion=return_diffusion,
                start_point=start_point,
            )
        assert batch_size > 1
        half = x.shape[1] // 2

        start_point = self.n_timestep if start_point is None else start_point
        for i in tqdm(reversed(range(0, start_point))):
            # fill with i
            timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)

            # sample x from step i to step i-1
            x, _ = self.p_sample(x, cond, timesteps, text=None, cls_t=None)
            # enforce constraint between each denoising step
            if i > 0:
                # the first half of each sequence is the second half of the previous one
                x[1:, :half] = x[:-1, half:] 

            if return_diffusion:
                diffusion.append(x)

        if return_diffusion:
            return x, diffusion
        else:
            return x

    @torch.no_grad()
    def conditional_sample(
        self, shape, cond, constraint=None, *args, horizon=None, **kwargs
    ):
        """
            conditions : [ (time, state), ... ]
        """
        device = self.betas.device
        horizon = horizon or self.horizon

        return self.p_sample_loop(shape, cond, *args, **kwargs)


   
    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sample = (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample
    
    def _motion_losses(self, model_out, target, t, mode=0):
        # full reconstruction loss
        loss = self.loss_fn(model_out, target, reduction="none")            # mse loss
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss * extract(self.p2_loss_weight, t, loss.shape)

        # split off contact from the rest
        _, model_out_ = torch.split(
            model_out, (4, model_out.shape[2] - 4), dim=2               # 前4维是foot contact
        )
        _, target_ = torch.split(target, (4, target.shape[2] - 4), dim=2)

        # velocity loss
        target_v = target_[:, 1:] - target_[:, :-1]
        model_out_v = model_out_[:, 1:] - model_out_[:, :-1]
        v_loss = self.loss_fn(model_out_v, target_v, reduction="none")
        v_loss = reduce(v_loss, "b ... -> b (...)", "mean")
        v_loss = v_loss * extract(self.p2_loss_weight, t, v_loss.shape)

        # FK loss
        b, s, c = model_out.shape
        model_contact, model_out = torch.split(model_out, (4, model_out.shape[2] - 4), dim=2)
        target_contact, target = torch.split(target, (4, target.shape[2] - 4), dim=2)
        model_x = model_out[:, :, :3]
        model_q = ax_from_6v(model_out[:, :, 3:].reshape(b, s, -1, 6))
        target_x = target[:, :, :3]
        target_q = ax_from_6v(target[:, :, 3:].reshape(b, s, -1, 6))
        b, s, nums, c_ = model_q.shape
        
        if self.opt.nfeats == 139 or self.opt.nfeats==135:
            model_xp = self.smplx_fk.forward(model_q, model_x)
            target_xp = self.smplx_fk.forward(target_q, target_x)
        else:
            model_q = model_q.view(b*s, -1)
            target_q = target_q.view(b*s, -1)
            model_x = model_x.view(-1, 3)
            target_x = target_x.view(-1, 3)
            model_xp = self.smplx_fk.forward(model_q, model_x)
            target_xp = self.smplx_fk.forward(target_q, target_x)
            model_xp = model_xp.view(b, s, -1, 3)
            target_xp = target_xp.view(b, s, -1, 3)
        fk_loss = self.loss_fn(model_xp, target_xp, reduction="none")
        fk_loss = reduce(fk_loss, "b ... -> b (...)", "mean")
        fk_loss = fk_loss * extract(self.p2_loss_weight, t, fk_loss.shape)

        # foot skate loss
        foot_idx = [7, 8, 10, 11]
        # find static indices consistent with model's own predictions
        static_idx = model_contact > 0.95  # N x S x 4
        model_feet = model_xp[:, :, foot_idx]  # foot positions (N, S, 4, 3)
        model_foot_v = torch.zeros_like(model_feet)
        model_foot_v[:, :-1] = (
            model_feet[:, 1:, :, :] - model_feet[:, :-1, :, :]
        )  # (N, S-1, 4, 3)
        model_foot_v[~static_idx] = 0
        foot_loss = self.loss_fn(
            model_foot_v, torch.zeros_like(model_foot_v), reduction="none"
        )
        foot_loss = reduce(foot_loss, "b ... -> b (...)", "mean")

        return loss.mean(), v_loss.mean(), fk_loss.mean(), foot_loss.mean()

    @staticmethod
    def _cosine_loss(a, b, mask=None, eps=1e-8):
        # a,b: [B, D]; mask: [B]∈{0,1}
        sim = F.cosine_similarity(a, b, dim=-1)  # [B]
        loss = 1.0 - sim
        if mask is None:
            return loss.mean()
        w = mask.float()
        return (loss * w).sum() / (w.sum() + eps)

    def p_losses(self, x_start, cond, t, text, cls_t, motion_fd, raw_text,
                 names_hml=None, names_fd=None):
        
        device = x_start.device
        if self.enable_contrastive:
            outs = self._contrastive_losses(x_start, cond, motion_fd, text)
            # 线性 warmup（对齐项用，不影响原始 txt/mus 对比）
            step = int(getattr(self, 'global_step', 0))
            warm_steps = int(getattr(self, 'mm_align_warmup_steps', 0))  # 可设 0 代表不 warmup
            if warm_steps > 0:
                warm = float(min(step / max(1, warm_steps), 1.0))
            else:
                warm = 1.0

            # 权重（给默认值，未在外部设置时采用）
            w_mus     = float(getattr(self, 'contrastive_w_music', 1.0))
            w_txt     = float(getattr(self, 'contrastive_w_text',  1.0))
            w_center  = float(getattr(self, 'w_mm_center', 0.05))
            w_coral   = float(getattr(self, 'w_mm_coral',  0.05))
            w_mmd     = float(getattr(self, 'w_mm_mmd',    0.00))  # 默认关
            w_mnn     = float(getattr(self, 'w_mm_mnn',    0.00))  # 默认关

            total = 0.0
            if outs['L_mus'] is not None:
                total = total + w_mus * outs['L_mus']
            if outs['L_txt'] is not None:
                total = total + w_txt * outs['L_txt']

            # 跨域 Motion 的温和对齐（带 warmup）
            if outs['L_mm_center'] is not None:
                total = total + warm * w_center * outs['L_mm_center']
            if outs['L_mm_coral']  is not None:
                total = total + warm * w_coral  * outs['L_mm_coral']
            if outs['L_mm_mmd']    is not None and w_mmd > 0:
                total = total + warm * w_mmd    * outs['L_mm_mmd']
            if outs['L_mm_mnn']    is not None and w_mnn > 0:
                total = total + warm * w_mnn    * outs['L_mm_mnn']

            # 入队（分域/回退）
            for k, domain in getattr(self, "_pending_queue_update", []):
                self._dequeue_and_enqueue(k, domain=domain)

            # Teacher EMA
            self._ema_update_teacher()

            # 按你原接口返回
            return total, (torch.tensor(0., device=device),)*4
        
        elif self.lora_finetune:
            text_hd = text
            bs = len(text_hd)
            # ---------- 采样噪声 ----------
            prior_motion = motion_fd
            noise_sty   = torch.randn_like(x_start)
            x_noise_sty = self.q_sample(x_start, t, noise_sty)
            noise_pr    = torch.randn_like(prior_motion)
            x_noisy_pr  = self.q_sample(prior_motion, t, noise_pr)

            target_sty  = noise_sty if self.predict_epsilon else x_start
            target_pr   = noise_pr  if self.predict_epsilon else prior_motion
            
            music_genre = raw_text[0]
            
            # ====== 用 Bank 查配对（只按当前 batch 的名字） ======
            # HML → FD：取 GT music cond（变长序列 pad 成 [B, Lmax, C]）
            cond_TT = self._pseudo_music_by_hml_names(
                names_hml, fallback_like=cond, device=device, sim=getattr(self, "sim_threshold", 0.01)
                )
            
            # ---- 前向（使用伪条件）----
            eps_TT = self.model(
                x_noise_sty, cond_TT, t, text_hd, cls_t,
                cond_drop_prob=0.25
            )
            
            
            text_for_music = self._pseudo_text_by_fd_names(
                    names_fd, sim=getattr(self, "sim_threshold", 0.03)
                )
            
            fused_text = [
                f"{genre_desc} {action_desc}"
                for genre_desc, action_desc in zip(music_genre, text_for_music)
            ]
            
            eps_MM = self.model(
                x_noisy_pr, cond, t, fused_text, cls_t,
                cond_drop_prob=0.1
            )

            rot_T, vel_T, fk_T, foot_T = self._motion_losses(
                eps_TT, target_sty, t
            )
            rot_M, vel_M, fk_M, foot_M = self._motion_losses(
                eps_MM,  target_pr, t
            )

            λp = self.lambda_prior_preserv
            loss_rot  = 0.636  * ((2-λp) * rot_T  + λp * rot_M)
            loss_vel  = 2.964  * ((2-λp) * vel_T  + λp * vel_M)
            loss_fk   = 0.646  * ((2-λp) * fk_T   + λp * fk_M)
            loss_foot = 10.942 * ((2-λp) * foot_T + λp * foot_M)
            loss_motion = loss_rot + loss_vel + loss_fk + loss_foot
            return loss_motion, (loss_rot, loss_vel, loss_fk, loss_foot)
        
        else:
            noise_sty   = torch.randn_like(x_start)
            x_noisy_sty = self.q_sample(x_start, t, noise_sty)
            x_recon_sty = self.model(x_noisy_sty, cond, t, text,
                                    cond_drop_prob=self.cond_drop_prob)
            target_sty  = noise_sty if self.predict_epsilon else x_start
            loss, v_loss, fk_loss, foot_loss = self._motion_losses(x_recon_sty, target_sty, t, 1)
            base_losses = (
            0.636 * loss.mean(),
            2.964 * v_loss.mean(),
            0.646 * fk_loss.mean(),
            10.942 * foot_loss.mean(),
            )
            total = sum(base_losses)
            return total, base_losses

 
    def loss(self, x, cond, motion_fd, hd_text, fd_text, raw_text,
             names_hml=None, names_fd=None, t_override=None):
        batch_size = len(x)
        if t_override is None:
            t = torch.randint(0, self.n_timestep, (batch_size,), device=x.device).long()
        else:
            t = torch.full((batch_size,), t_override, device=x.device).long()
        return self.p_losses(x, cond, t, hd_text, fd_text, motion_fd, raw_text,
                             names_hml=names_hml, names_fd=names_fd)

    def forward(self, x, cond, motion_fd, hd_text, fd_text, raw_text,
                names_hml=None, names_fd=None, t_override=None):
        return self.loss(x, cond, motion_fd, hd_text, fd_text, raw_text,
                         names_hml=names_hml, names_fd=names_fd, t_override=t_override)

    def noise_to_t(self, x, timestep):
        batch_size = len(x)
        t = torch.full((batch_size,), timestep, device=x.device).long()
        return self.q_sample(x, t) if timestep > 0 else x
    
    def smplxmodel_fk(self, local_q, root_pos):      # input
        b, s, nums, c = local_q.shape
        local_q = local_q.view(b*s, -1)
        full_pose = self.smplx_model(
                    betas = torch.zeros([b*s, 10], device=local_q.device, dtype=torch.float32),
                    transl = root_pos.view(b*s, -1),        # global translation
                    global_orient = local_q[:, :3],
                    body_pose = local_q[:, 3:66],           # 21
                    jaw_pose = torch.zeros([b*s, 3], device=local_q.device, dtype=torch.float32),         # 1
                    leye_pose = torch.zeros([b*s,  3], device=local_q.device, dtype=torch.float32),        # 1
                    reye_pose= torch.zeros([b*s,  3], device=local_q.device, dtype=torch.float32),          # 1
                    left_hand_pose = local_q[:, 66:111],   # 15
                    right_hand_pose = local_q[:, 111:], # 15
                    expression = torch.zeros([b*s, 10], device=local_q.device, dtype=torch.float32),
                    return_verts = False
            )
        full_pose = full_pose.joints.view(b, s, -1, 3)   # b, s, 55, 3
        return full_pose    
        

    def render_sample(
        self,
        shape,
        motion,
        cond,
        text,
        cls_t,
        normalizer,
        epoch,
        render_out,
        fk_out=None,
        name=None,
        sound=True,
        mode="normal",
        noise=None,
        constraint=None,
        sound_folder="ood_sliced",
        start_point=None,
        render=True,
        vis_attn_ma = False,
        # do_normalize=True,
    ):
        if isinstance(shape, tuple):
            if mode == "inpaint":
                func_class = self.inpaint_loop
            elif mode == "normal":
                func_class = self.ddim_sample
            elif mode == "long":
                func_class = self.long_ddim_sample
            else:
                assert False, "Unrecognized inference mode"
            samples = (
                func_class(
                    shape,
                    motion,
                    cond,
                    text,
                    cls_t,
                    noise=noise,
                    constraint=constraint,
                    start_point=start_point,
                )
                .detach()
                .cpu()
            )
        else:
            samples = shape

        if self.do_normalize:
            with torch.no_grad():
                samples = normalizer.unnormalize(samples)

        if samples.shape[2] == 319 or samples.shape[2] == 151 or samples.shape[2] == 139:
            sample_contact, samples = torch.split(
                samples, (4, samples.shape[2] - 4), dim=2
            )
        else:
            sample_contact = None
        # do the FK all at once
        b, s, c = samples.shape
        pos = samples[:, :, :3].to(cond.device) 
        q = samples[:, :, 3:].reshape(b, s, -1, 6)
        # go 6d to ax
        q = ax_from_6v(q).to(cond.device)

        if self.opt.nfeats == 139 or self.opt.nfeats==135:
            reshape_size = 66
        else:
            reshape_size = 156

        if mode == "long":
            b, s, c1, c2 = q.shape
            assert s % 2 == 0
            half = s // 2
            if b > 1:
                # if long mode, stitch position using linear interp
                fade_out = torch.ones((1, s, 1)).to(pos.device)
                fade_in = torch.ones((1, s, 1)).to(pos.device)
                fade_out[:, half:, :] = torch.linspace(1, 0, half)[None, :, None].to(
                    pos.device
                )
                fade_in[:, :half, :] = torch.linspace(0, 1, half)[None, :, None].to(
                    pos.device
                )

                pos[:-1] *= fade_out
                pos[1:] *= fade_in

                full_pos = torch.zeros((s + half * (b - 1), 3)).to(pos.device)
                idx = 0
                for pos_slice in pos:
                    full_pos[idx : idx + s] += pos_slice
                    idx += half

                # stitch joint angles with slerp
                slerp_weight = torch.linspace(0, 1, half)[None, :, None].to(pos.device)

                left, right = q[:-1, half:], q[1:, :half]
                # convert to quat
                left, right = (
                    axis_angle_to_quaternion(left),
                    axis_angle_to_quaternion(right),
                )
                merged = quat_slerp(left, right, slerp_weight)  # (b-1) x half x ...
                # convert back
                merged = quaternion_to_axis_angle(merged)

                full_q = torch.zeros((s + half * (b - 1), c1, c2)).to(pos.device)
                full_q[:half] += q[0, :half]
                idx = half
                for q_slice in merged:
                    full_q[idx : idx + half] += q_slice
                    idx += half
                full_q[idx : idx + half] += q[-1, half:]

                # unsqueeze for fk
                full_pos = full_pos.unsqueeze(0)
                full_q = full_q.unsqueeze(0)
            else:
                full_pos = pos
                full_q = q  
            
            model_q = full_q[0]
            model_x = full_pos[0]
            b,s,_ = model_q.shape
            if self.opt.nfeats == 139 or self.opt.nfeats==135:
                poses = self.smplx_fk.forward(model_q, model_x)
            else:
                model_q = model_q.view(b, -1)
                model_x = model_x.view(-1, 3)
                
                poses = self.smplx_fk.forward(model_q, model_x)
                full_pose = poses.view(b, -1, 3).detach().cpu().numpy()

            if fk_out is not None:
                outname = f'{epoch}_{"_".join(os.path.splitext(os.path.basename(name[0]))[0].split("_")[:-1])}.pkl'
                Path(fk_out).mkdir(parents=True, exist_ok=True)
                pickle.dump(
                    {
                        "smpl_poses": full_q.squeeze(0).reshape((-1, reshape_size)).cpu().numpy(),
                        "smpl_trans": full_pos.squeeze(0).cpu().numpy(),
                        "full_pose": full_pose,                                          # 3d positions
                    },
                    open(os.path.join(fk_out, outname), "wb"),
                )
            return

        model_q = q
        model_x = pos
        if self.opt.nfeats == 139 or self.opt.nfeats==135:
            poses = self.smplx_fk.forward(model_q, model_x)
        else:
            
            model_q = model_q.view(b*s, -1)
            model_x = model_x.view(-1, 3)
            poses = self.smplx_fk.forward(model_q, model_x)
            poses = poses.view(b, s, -1, 3).detach().cpu().numpy()

        sample_contact = (
            sample_contact.detach().cpu().numpy()
            if sample_contact is not None
            else None
        )

        def inner(xx):
            num, pose = xx
            filename = name[num] if name is not None else None
            contact = sample_contact[num] if sample_contact is not None else None
            skeleton_render(
                pose,
                epoch=f"{epoch}_{num}",
                out=render_out,
                name=filename,
                sound=False,
                contact=contact,
            )
        if render:
            p_map(inner, enumerate(poses))

        if fk_out is not None and mode != "long":
            Path(fk_out).mkdir(parents=True, exist_ok=True)
            for num, (qq, pos_, filename, pose) in enumerate(zip(q, pos, name, poses)):
            #for num, (qq, pos_, filename) in enumerate(zip(q, pos, name)):
                filename = os.path.basename(filename).split(".")[0]
                outname = f"{epoch}_{num}_{filename}.pkl"
                if epoch == "test":
                    outname = f"{filename}.pkl"
                pickle.dump(
                    {
                        "smpl_poses": qq.reshape((-1, reshape_size)).cpu().numpy(),
                        "smpl_trans": pos_.cpu().numpy(),
                        "full_pose": pose,
                    },
                    open(f"{fk_out}/{outname}", "wb"),
                )
                
        # ===== Contrastive helpers =====


    @staticmethod
    def _l2norm(x, eps: float = 1e-8):
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    def _info_nce_bidir(self, q, k, temperature: float):
        # q, k: [B, D]
        logits = (q @ k.t()) / temperature
        labels = torch.arange(q.size(0), device=q.device)
        loss_qk = F.cross_entropy(logits, labels)
        loss_kq = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_qk + loss_kq)

    def _proj(self, module: nn.Module, name: str):
        if hasattr(module, name):
            return getattr(module, name)
        return getattr(self, name)
    
    def _multi_pool_fuse(self, tok, pad_mask, attn_vec, fuser):
        # tok: [B, L, D], pad_mask: [B, L] (True=pad)
        B, L, D = tok.shape
        if pad_mask is None:
            pad_mask = tok.new_zeros((B, L), dtype=torch.bool)
        m = (~pad_mask).float().unsqueeze(-1)            # [B,L,1]
        safe = m.sum(dim=1).clamp(min=1e-6)              # [B,1]
        mean = (tok * m).sum(dim=1) / safe               # [B,D]
        mx, _ = (tok - (pad_mask.unsqueeze(-1)*1e9)).max(dim=1)  # [B,D]
        att = torch.einsum('bld,d->bl', tok, attn_vec)   # [B,L]
        att = att.masked_fill(pad_mask, -1e9)
        att = torch.softmax(att, dim=1).unsqueeze(-1)    # [B,L,1]
        attn_pool = (tok * att).sum(dim=1)               # [B,D]
        fused = torch.cat([mean, mx, attn_pool], dim=-1) # [B,3D]
        return fuser(fused)                               # [B,D]


    def _music_global(self, module: nn.Module, cond: torch.Tensor) -> torch.Tensor:
        tok = module.cond_basic(cond)
        tok = module.cond_mlp_basic(tok)               # [B, Lc, D]
        B = tok.size(0)
        dummy_mask = torch.zeros(B, tok.size(1), dtype=torch.bool, device=tok.device)
        # ★ 用 module 的池化参数
        return self._multi_pool_fuse(tok, dummy_mask, module.attn_vec_mus, module.pool_fuse_mus)

    def _text_global(self, module: nn.Module, raw_text):
        # ★ 全都走 module（teacher/student 一致）
        enc_tokens, pad_mask = module.bert_encode_text(raw_text)
        device = enc_tokens.device
        text_tokens, text_mask = module._prepare_text((enc_tokens, pad_mask), device)
        for layer in module.text_encoder:
            text_tokens = layer(text_tokens, src_key_padding_mask=text_mask)
        if (module is self.model) and self.model.training:
            text_tokens = self.model.text_mask_cond(text_tokens)
        return self._multi_pool_fuse(text_tokens, text_mask, module.attn_vec_txt, module.pool_fuse_txt)

    def _motion_global(self, module: nn.Module, motion_seq: torch.Tensor) -> torch.Tensor:
        tok = module.hierarchical_motion_encoder(motion_seq, global_control_fn=None)  # [B, T, D]
        B = tok.size(0)
        dummy_mask = torch.zeros(B, tok.size(1), dtype=torch.bool, device=tok.device)
        return self._multi_pool_fuse(tok, dummy_mask, module.attn_vec_mot, module.pool_fuse_mot)

    def _contrastive_losses(self, x_hml, cond_fd, motion_fd, hd_text):
        out = {'L_mus': None, 'L_txt': None,
            'L_mm_center': None, 'L_mm_coral': None, 'L_mm_mmd': None, 'L_mm_mnn': None}
        pending = []

        q_mus = q_txt = k_fd = k_hml = None

        # 1) student 侧
        if (cond_fd is not None) and (motion_fd is not None):
            g_mus_stu = self._music_global(self.model, cond_fd)
            q_mus = self._l2norm(self.model.proj_mus(g_mus_stu))
        if (hd_text is not None) and (x_hml is not None):
            g_txt_stu = self._text_global(self.model, hd_text)
            q_txt = self._l2norm(self.model.proj_txt(g_txt_stu))

        # 2) teacher 侧（no_grad）
        with torch.no_grad():
            if (cond_fd is not None) and (motion_fd is not None):
                g_fd_tea  = self._motion_global(self.teacher, motion_fd)
                k_fd = self._l2norm(self.teacher.proj_mot(g_fd_tea))
            if (hd_text is not None) and (x_hml is not None):
                g_hml_tea = self._motion_global(self.teacher, x_hml)
                k_hml = self._l2norm(self.teacher.proj_mot(g_hml_tea))

        # 3) 计算 loss
        # 3.1 Music ↔ FD-Motion
        if (q_mus is not None) and (k_fd is not None):
            # —— 小强化：dtype 对齐到队列的 dtype，避免 fp16/fp32 混算占显存
            negQ_fd = self._pick_queue("fd")
            q_mus = q_mus.to(negQ_fd.dtype); k_fd = k_fd.to(negQ_fd.dtype)
            logit_s = self.model.logit_scale_mus.to(q_mus.dtype)
            out['L_mus'] = self._info_nce_queue(q_mus, k_fd, logit_s, domain="fd")
            pending.append((k_fd, "fd"))

        # 3.2 Text ↔ HML-Motion
        if (q_txt is not None) and (k_hml is not None):
            negQ_h = self._pick_queue("hml")
            q_txt = q_txt.to(negQ_h.dtype); k_hml = k_hml.to(negQ_h.dtype)
            logit_s = self.model.logit_scale_txt.to(q_txt.dtype)
            out['L_txt'] = self._info_nce_queue(q_txt, k_hml, logit_s, domain="hml")
            pending.append((k_hml, "hml"))

        # 3.3 Motion ↔ Motion（桥接）
        if (k_fd is not None) and (k_hml is not None):
            # 分布对齐（最稳）
            # —— 若你整体使用 AMP，可在上层用 autocast 包起来；这里 dtype 保持一致即可
            common_dtype = k_fd.dtype if k_fd.dtype == k_hml.dtype else torch.float32
            k_fd_c  = k_fd.detach().to(common_dtype)
            k_hml_c = k_hml.detach().to(common_dtype)

            out['L_mm_center'] = self._center_loss(k_fd_c, k_hml_c)
            out['L_mm_coral']  = self._coral_loss(k_fd_c, k_hml_c)

            if getattr(self, 'use_mm_mmd', False):
                out['L_mm_mmd'] = self._mmd_rbf(k_fd_c, k_hml_c)

            if getattr(self, 'use_mm_mnn', False):
                negQ = self._pick_queue("fd").to(k_fd_c.dtype)
                logit_scale_mot = getattr(self.model, 'logit_scale_mot', self.model.logit_scale_txt)
                logit_scale_mot = logit_scale_mot.to(k_fd_c.dtype)
                out['L_mm_mnn'] = self._info_nce_motion_mnn(k_fd_c, k_hml_c, logit_scale_mot, negQ)

            # （可选）把这两个域的 k 也入队，增强负样本覆盖
            pending.append((k_fd,  "fd"))
            pending.append((k_hml, "hml"))

        self.last_contrastive = out
        self._pending_queue_update = pending
        return out



    @torch.no_grad()
    def _dequeue_and_enqueue(self, k: torch.Tensor):
        """安全更新 DanceDecoder 内部的负样本队列"""
        if not hasattr(self.model, "queue_mot"):
            raise AttributeError("self.model (DanceDecoder) 没有 queue_mot 属性，请确认模型启用了 contrastive=True")

        k = k.detach().clone()
        K = self.model.queue_mot.size(1)
        batch_size = k.size(0)

        # 多卡同步
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            keys = [torch.zeros_like(k) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(keys, k)
            k = torch.cat(keys, dim=0)

        k = k.t().contiguous()
        ptr = int(self.model.queue_ptr.item())
        num_new = k.size(1)
        assert K % num_new == 0, f"Queue size {K} must be divisible by batch size {num_new}"

        # 在 no_grad 下修改 buffer
        self.model.queue_mot[:, ptr:ptr + num_new] = k
        self.model.queue_ptr[0] = (ptr + num_new) % K

    def _info_nce_queue(self, q: torch.Tensor, k: torch.Tensor, logit_scale: torch.Tensor):
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        l_pos = torch.sum(q * k, dim=-1, keepdim=True)
        # ★ 取模型上的队列
        l_neg = torch.matmul(q, self.model.queue_mot.detach())
        logits = torch.cat([l_pos, l_neg], dim=1) * torch.exp(logit_scale)
        labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
        return F.cross_entropy(logits, labels)
    
    @torch.no_grad()
    def _ema_update_teacher(self):
        if not hasattr(self, 'teacher'):
            return
        m = getattr(self, 'ema_momentum', 0.999)
        for p_s, p_t in zip(self.model.parameters(), self.teacher.parameters()):
            if p_t.data.dtype.is_floating_point:
                p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        self.teacher.eval()
        
    # ---------- 分布对齐（跨域 Motion：Center / CORAL / 可选 MMD） ----------
    def _center_loss(self, A, B):
        ca = A.mean(dim=0)
        cb = B.mean(dim=0)
        return F.mse_loss(ca, cb)

    def _coral_loss(self, A, B):
        Ba = A - A.mean(0, keepdim=True)
        Bb = B - B.mean(0, keepdim=True)
        Ca = (Ba.t() @ Ba) / (A.size(0) - 1 + 1e-8)
        Cb = (Bb.t() @ Bb) / (B.size(0) - 1 + 1e-8)
        return F.mse_loss(Ca, Cb)

    def _mmd_rbf(self, A, B, sigma_list=(0.5, 1.0, 2.0)):
        def _k(x, y, s):
            xx = (x*x).sum(1, keepdim=True)
            yy = (y*y).sum(1, keepdim=True)
            dist = xx - 2*x@y.t() + yy.t()
            return torch.exp(-dist / (2*s*s))
        K = 0.0
        for s in sigma_list:
            K += _k(A, A, s).mean() + _k(B, B, s).mean() - 2*_k(A, B, s).mean()
        return K / len(sigma_list)

    # ---------- 可选：跨域 Motion 的 MNN-InfoNCE（默认关闭，后期开启） ----------
    def _info_nce_motion_mnn(self, k_fd: torch.Tensor, k_hml: torch.Tensor, logit_scale: torch.Tensor, neg_queue: torch.Tensor):
        # k_fd, k_hml: [B,D] 已归一化；neg_queue: [D,K]
        S = torch.matmul(k_fd, k_hml.t())             # [B_fd, B_hml]
        r_top = torch.argmax(S, dim=1)                # 每个 FD 最近 HML
        c_top = torch.argmax(S, dim=0)                # 每个 HML 最近 FD
        mnn = [(i, r_top[i].item()) for i in range(S.size(0)) if c_top[r_top[i]] == i]
        if len(mnn) == 0:
            return None
        idx_fd = torch.tensor([i for i,_ in mnn], device=k_fd.device, dtype=torch.long)
        idx_hm = torch.tensor([j for _,j in mnn], device=k_hml.device, dtype=torch.long)
        q_fd = k_fd[idx_fd]           # query
        k_hm = k_hml[idx_hm]          # key
        l_pos = torch.sum(q_fd * k_hm, dim=-1, keepdim=True)
        l_neg = torch.matmul(q_fd, neg_queue.detach())  # [m,K]
        logits = torch.cat([l_pos, l_neg], dim=1) * torch.exp(logit_scale)
        labels = torch.zeros(q_fd.size(0), dtype=torch.long, device=q_fd.device)
        loss_fd_to_hml = F.cross_entropy(logits, labels)

        # 反向
        q_hm = k_hm
        l_pos2 = torch.sum(q_hm * q_fd, dim=-1, keepdim=True)
        l_neg2 = torch.matmul(q_hm, neg_queue.detach())
        logits2 = torch.cat([l_pos2, l_neg2], dim=1) * torch.exp(logit_scale)
        loss_hml_to_fd = F.cross_entropy(logits2, labels)
        return 0.5 * (loss_fd_to_hml + loss_hml_to_fd)

    # ---------- 队列选择（若有分域队列则按域取；否则回退到 queue_mot） ----------
    def _pick_queue(self, domain: str = "fd"):
        # 优先使用分域队列（queue_mot_fd / queue_mot_hml），否则回退到 queue_mot
        q = None
        if domain == "fd" and hasattr(self.model, "queue_mot_fd"):
            q = self.model.queue_mot_fd
        elif domain == "hml" and hasattr(self.model, "queue_mot_hml"):
            q = self.model.queue_mot_hml
        elif hasattr(self.model, "queue_mot"):
            q = self.model.queue_mot
        else:
            raise AttributeError("No negative queue buffer found. Need queue_mot or split queues.")
        return q

    # （保持你原有的多卡收集逻辑不变）
    @torch.no_grad()
    def _dequeue_and_enqueue(self, k: torch.Tensor, domain: str = "fd"):
        """把 keys 入对应域的负样本队列；若无分域队列则入通用 queue_mot"""
        # 选队列
        if domain == "fd" and hasattr(self.model, "queue_mot_fd"):
            queue = self.model.queue_mot_fd
            ptr   = self.model.queue_ptr_fd
        elif domain == "hml" and hasattr(self.model, "queue_mot_hml"):
            queue = self.model.queue_mot_hml
            ptr   = self.model.queue_ptr_hml
        else:
            queue = self.model.queue_mot
            ptr   = self.model.queue_ptr

        k = k.detach().clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            keys = [torch.zeros_like(k) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(keys, k)
            k = torch.cat(keys, dim=0)

        k = k.t().contiguous()  # [D,B]
        K = queue.size(1)
        num_new = k.size(1)
        start = int(ptr.item())
        assert K % num_new == 0, f"Queue size {K} must be divisible by batch size {num_new}"
        queue[:, start:start+num_new] = k
        ptr[0] = (start + num_new) % K

    def _info_nce_queue(self, q: torch.Tensor, k: torch.Tensor, logit_scale: torch.Tensor, domain: str):
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        l_pos = torch.sum(q * k, dim=-1, keepdim=True)
        negQ = self._pick_queue(domain)  # [D,K]
        l_neg = torch.matmul(q, negQ.detach())
        logits = torch.cat([l_pos, l_neg], dim=1) * torch.exp(logit_scale)
        labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
        return F.cross_entropy(logits, labels)
        
