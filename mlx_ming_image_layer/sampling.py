"""Denoising loop for layer decomposition (upstream ImageGenerationPipeline.__call__ semantics).

* latents: N+1 frames (``num_frames = num_layers + 1``) of shape (C, F, h, w), float32.
* reference latent (VAE-encoded input image, scaled) is appended as an extra frame inside the DiT.
* CFG: ``pred = pos + g * (pos - neg)`` with the negative branch = the *same* inputs but zeroed
  condition embeddings (cap_feats * 0, cap_feats_2 * 0). Upstream default g = 2.0, no
  cfg_normalization, cfg_truncation = 1.0 (never triggers).
* model output is negated (flow sign) and the Euler step runs in float32.
"""

from __future__ import annotations

from typing import Callable, Optional

import mlx.core as mx

from .scheduler import FlowMatchSchedule

# dit_fn(x (B, C, F, h, w), t (B,), cap_feats (B, Lc, 2560) | None, cap_feats_2 (B, L2, 3840) | None,
#        ref (B, C, R, h, w) | None) -> (B, C, F + R, h, w)
DiTFn = Callable[[mx.array, mx.array, Optional[mx.array], Optional[mx.array], Optional[mx.array]], mx.array]


def initial_noise(num_frames: int, channels: int, h: int, w: int, seed: int) -> mx.array:
    """Runtime noise: MLX RNG with a fixed seed (not torch-compatible by design). (C, F, h, w) float32."""
    return mx.random.normal((num_frames, channels, h, w), key=mx.random.key(seed)).transpose(1, 0, 2, 3)


def latent_hw(height: int, width: int, vae_scale_factor: int = 8) -> tuple[int, int]:
    return 2 * (height // (vae_scale_factor * 2)), 2 * (width // (vae_scale_factor * 2))


def denoise(
    dit_fn: DiTFn,
    latents: mx.array,
    schedule: FlowMatchSchedule,
    cap_feats: Optional[mx.array],
    cap_feats_2: Optional[mx.array],
    ref_latents: Optional[mx.array],
    guidance_scale: float = 2.0,
    model_dtype=mx.bfloat16,
    skip_zero_dt: bool = True,
    batch_cfg: bool = True,
    callback=None,
) -> mx.array:
    """latents: (C, F, h, w) float32 -> denoised (C, F, h, w) float32.

    cap_feats: (Lc, 2560) | None, cap_feats_2: (L2, 3840) | None, ref_latents: (C, R, h, w) | None.
    ``skip_zero_dt`` skips the final sigma 0 -> 0 call (dt = 0, result bit-identical).
    ``batch_cfg`` runs cond/uncond as one batch of 2 (upstream) or sequentially (less memory).
    """
    num_frames = latents.shape[1]
    latents = latents.astype(mx.float32)
    apply_cfg = guidance_scale > 1.0
    cf = None if cap_feats is None else cap_feats.astype(model_dtype)[None]
    cf2 = None if cap_feats_2 is None else cap_feats_2.astype(model_dtype)[None]
    ref = None if ref_latents is None else ref_latents.astype(model_dtype)[None]
    sig = schedule.sigmas
    for i, t_dit in enumerate(schedule.dit_timesteps):
        dt = float(sig[i + 1] - sig[i])
        if skip_zero_dt and dt == 0.0:
            continue
        x = latents.astype(model_dtype)[None]
        t = mx.array(schedule.dit_timesteps[i : i + 1])
        if apply_cfg:
            ncf = None if cf is None else cf * 0
            ncf2 = None if cf2 is None else cf2 * 0
            if batch_cfg:
                cat = lambda a, b: None if a is None else mx.concatenate([a, b], axis=0)  # noqa: E731
                out = dit_fn(mx.concatenate([x, x]), mx.concatenate([t, t]), cat(cf, ncf), cat(cf2, ncf2),
                             None if ref is None else mx.concatenate([ref, ref]))
                pos, neg = out[0:1], out[1:2]
            else:
                pos = dit_fn(x, t, cf, cf2, ref)
                neg = dit_fn(x, t, ncf, ncf2, ref)
            pos = pos[:, :, :num_frames].astype(mx.float32)
            neg = neg[:, :, :num_frames].astype(mx.float32)
            pred = pos + guidance_scale * (pos - neg)
        else:
            pred = dit_fn(x, t, cf, cf2, ref)[:, :, :num_frames].astype(mx.float32)
        noise_pred = -pred[0]
        latents = latents + dt * noise_pred
        mx.eval(latents)
        if callback is not None:
            callback(i, latents)
    return latents
