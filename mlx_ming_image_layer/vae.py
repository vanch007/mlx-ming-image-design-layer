"""Pure-MLX AutoencoderKLQwenImage (RGBA, input_channels=4) for Ming-Image-0.2-Design-Layer.

Faithful port of the upstream ``diffusion/autoencoder_kl_qwenimage.py``:

* full 3D causal convolutions with the upstream ``feat_cache`` / ``CACHE_T = 2`` streaming
  semantics (encoder: first frame, then chunks of 4; decoder: one latent frame at a time),
* temporal down/up-sampling (``downsample3d`` / ``upsample3d`` incl. the ``"Rep"`` sentinel),
* the single-head spatial attention in the mid blocks,
* native 4-channel RGBA in/out.

Layout: tensors are channels-last ``(B, T, H, W, C)`` internally (MLX conv layout); the public
``encode`` / ``decode`` take and return PyTorch-style ``(B, C, T, H, W)`` arrays so pipeline code
and parity tests can compare directly against the reference.

Parameter names mirror the diffusers state dict, so the loader only has to transpose conv
kernels and flatten RMS-norm ``gamma`` tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

CACHE_T = 2
REP = "Rep"  # upstream sentinel for the first frame of an upsample3d time_conv


@dataclass
class VAEConfig:
    base_dim: int = 96
    z_dim: int = 16
    dim_mult: list[int] = field(default_factory=lambda: [1, 2, 4, 4])
    num_res_blocks: int = 2
    attn_scales: list[float] = field(default_factory=list)
    temperal_downsample: list[bool] = field(default_factory=lambda: [False, True, True])
    input_channels: int = 4
    scaling_factor: float = 8.0064
    shift_factor: float = 0.0

    @classmethod
    def from_json(cls, path: str | Path) -> "VAEConfig":
        raw = json.loads(Path(path).read_text())
        if raw.get("_class_name") != "AutoencoderKLQwenImage":
            raise ValueError(f"unexpected VAE class {raw.get('_class_name')!r}")
        if raw.get("latents_mean") is not None or raw.get("latents_std") is not None:
            raise ValueError("this checkpoint is expected to use scaling_factor, not latents_mean/std")
        kw = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw and raw[k] is not None}
        return cls(**kw)


# --------------------------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------------------------


class _NoParams(nn.Module):
    """Placeholder occupying index 0 of an upstream nn.Sequential (Upsample / ZeroPad2d)."""


def _triple(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v, v)


class CausalConv3d(nn.Module):
    """Conv3d that pads only the past on the time axis; optionally consumes a frame cache."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size, stride=1, padding=0):
        super().__init__()
        k = _triple(kernel_size)
        s = _triple(stride)
        p = _triple(padding)
        self.kernel_size = k
        self.stride = s
        self.pad_t = 2 * p[0]
        self.pad_h = p[1]
        self.pad_w = p[2]
        scale = 1.0 / (in_ch * k[0] * k[1] * k[2]) ** 0.5
        # MLX conv weights are (O, kT, kH, kW, I)
        self.weight = mx.random.uniform(-scale, scale, (out_ch, *k, in_ch))
        self.bias = mx.zeros((out_ch,))

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        # x: (B, T, H, W, C)
        pad_t = self.pad_t
        if cache_x is not None and pad_t > 0:
            x = mx.concatenate([cache_x.astype(x.dtype), x], axis=1)
            pad_t -= cache_x.shape[1]
        if pad_t > 0 or self.pad_h > 0 or self.pad_w > 0:
            x = mx.pad(x, [(0, 0), (max(pad_t, 0), 0), (self.pad_h, self.pad_h), (self.pad_w, self.pad_w), (0, 0)])
        y = mx.conv3d(x, self.weight.astype(x.dtype), stride=self.stride)
        return y + self.bias.astype(y.dtype)


class RMSNormC(nn.Module):
    """Upstream QwenImageRMS_norm: L2-normalise over channels, * sqrt(C) * gamma (bias=False)."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32) if x.dtype in (mx.float16, mx.bfloat16) else x
        norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        normalized = (xf / mx.maximum(norm, 1e-12)).astype(x.dtype)
        return normalized * self.scale * self.gamma.astype(x.dtype)


def _cache_tail(x: mx.array, prev) -> mx.array:
    """Upstream: cache_x = x[:, :, -CACHE_T:]; if <2 frames and a previous cache exists, prepend its last frame."""
    cache_x = x[:, -CACHE_T:]
    if cache_x.shape[1] < 2 and prev is not None and not isinstance(prev, str):
        cache_x = mx.concatenate([prev[:, -1:], cache_x], axis=1)
    return cache_x


def _cached_conv(conv: CausalConv3d, x: mx.array, feat_cache, feat_idx) -> mx.array:
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = _cache_tail(x, feat_cache[idx])
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = [_NoParams(), nn.Conv2d(dim, dim // 2, 3, padding=1)]
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = [_NoParams(), nn.Conv2d(dim, dim, 3, stride=2)]
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=0)
        else:
            raise ValueError(mode)

    def __call__(self, x: mx.array, feat_cache=None, feat_idx=None) -> mx.array:
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            prev = feat_cache[idx]
            if prev is None:
                feat_cache[idx] = REP
                feat_idx[0] += 1
            else:
                cache_x = x[:, -CACHE_T:]
                if cache_x.shape[1] < 2 and not isinstance(prev, str):
                    cache_x = mx.concatenate([prev[:, -1:], cache_x], axis=1)
                if cache_x.shape[1] < 2 and isinstance(prev, str):
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                x = self.time_conv(x) if isinstance(prev, str) else self.time_conv(x, prev)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                # torch: (b, 2c, t, h, w) -> (b, 2, c, t, h, w) -> interleave on t
                x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)
        t = x.shape[1]
        y = x.reshape(b * t, h, w, c)
        if self.mode.startswith("upsample"):
            # nearest-exact x2 == plain repeat for integer factor 2
            y = mx.repeat(mx.repeat(y, 2, axis=1), 2, axis=2)
            y = self.resample[1](y)
        else:
            y = mx.pad(y, [(0, 0), (0, 1), (0, 1), (0, 0)])  # ZeroPad2d((0,1,0,1))
            y = self.resample[1](y)
        x = y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])
        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, -1:]
                x = self.time_conv(mx.concatenate([feat_cache[idx][:, -1:], x], axis=1))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = RMSNormC(in_dim)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNormC(out_dim)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(self, x, feat_cache=None, feat_idx=None):
        h = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        x = nn.silu(self.norm1(x))
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        x = nn.silu(self.norm2(x))
        x = _cached_conv(self.conv2, x, feat_cache, feat_idx)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention applied per frame."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNormC(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def __call__(self, x):
        identity = x
        b, t, h, w, c = x.shape
        y = self.norm(x.reshape(b * t, h, w, c))
        qkv = self.to_qkv(y).reshape(b * t, 1, h * w, 3 * c)
        q, k, v = mx.split(qkv, 3, axis=-1)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=c**-0.5)
        o = self.proj(o.reshape(b * t, h, w, c))
        return o.reshape(b, t, h, w, c) + identity


class MidBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resnets = [ResidualBlock(dim, dim), ResidualBlock(dim, dim)]
        self.attentions = [AttentionBlock(dim)]

    def __call__(self, x, feat_cache=None, feat_idx=None):
        x = self.resnets[0](x, feat_cache, feat_idx)
        x = self.attentions[0](x)
        return self.resnets[1](x, feat_cache, feat_idx)


class Encoder3d(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        dim, dim_mult = cfg.base_dim, cfg.dim_mult
        dims = [dim * u for u in [1] + dim_mult]
        self.conv_in = CausalConv3d(cfg.input_channels, dims[0], 3, padding=1)
        blocks = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(cfg.num_res_blocks):
                blocks.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                blocks.append(Resample(out_dim, "downsample3d" if cfg.temperal_downsample[i] else "downsample2d"))
        if cfg.attn_scales:
            raise NotImplementedError("attn_scales is empty for this checkpoint")
        self.down_blocks = blocks
        self.mid_block = MidBlock(out_dim)
        self.norm_out = RMSNormC(out_dim)
        self.conv_out = CausalConv3d(out_dim, cfg.z_dim * 2, 3, padding=1)

    def __call__(self, x, feat_cache=None, feat_idx=None):
        x = _cached_conv(self.conv_in, x, feat_cache, feat_idx)
        for layer in self.down_blocks:
            x = layer(x, feat_cache, feat_idx)
        x = self.mid_block(x, feat_cache, feat_idx)
        x = nn.silu(self.norm_out(x))
        return _cached_conv(self.conv_out, x, feat_cache, feat_idx)


class UpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, upsample_mode: str | None):
        super().__init__()
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        self.resnets = resnets
        self.upsamplers = [Resample(out_dim, upsample_mode)] if upsample_mode else None

    def __call__(self, x, feat_cache=None, feat_idx=None):
        for r in self.resnets:
            x = r(x, feat_cache, feat_idx)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x, feat_cache, feat_idx)
        return x


class Decoder3d(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        dim, dim_mult = cfg.base_dim, cfg.dim_mult
        temperal_upsample = cfg.temperal_downsample[::-1]
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv_in = CausalConv3d(cfg.z_dim, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0])
        ups = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_dim = in_dim // 2
            mode = None
            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
            ups.append(UpBlock(in_dim, out_dim, cfg.num_res_blocks, mode))
        self.up_blocks = ups
        self.norm_out = RMSNormC(out_dim)
        self.conv_out = CausalConv3d(out_dim, cfg.input_channels, 3, padding=1)

    def __call__(self, x, feat_cache=None, feat_idx=None):
        x = _cached_conv(self.conv_in, x, feat_cache, feat_idx)
        x = self.mid_block(x, feat_cache, feat_idx)
        for up in self.up_blocks:
            x = up(x, feat_cache, feat_idx)
        x = nn.silu(self.norm_out(x))
        return _cached_conv(self.conv_out, x, feat_cache, feat_idx)


def _count_causal(m: nn.Module) -> int:
    n = 0
    for _, mod in m.named_modules():
        if isinstance(mod, CausalConv3d):
            n += 1
    return n


class AutoencoderKLQwenImageRGBA(nn.Module):
    def __init__(self, cfg: VAEConfig | None = None):
        super().__init__()
        self.cfg = cfg or VAEConfig()
        z = self.cfg.z_dim
        self.encoder = Encoder3d(self.cfg)
        self.quant_conv = CausalConv3d(z * 2, z * 2, 1)
        self.post_quant_conv = CausalConv3d(z, z, 1)
        self.decoder = Decoder3d(self.cfg)
        self._n_enc = _count_causal(self.encoder)
        self._n_dec = _count_causal(self.decoder)

    # ---- raw (unscaled) API, channels-last -------------------------------------------------
    def encode_moments(self, x: mx.array) -> mx.array:
        """x: (B, T, H, W, C_in) in [-1, 1] -> (B, T', h, w, 2*z) (mean ++ logvar)."""
        t = x.shape[1]
        cache = [None] * self._n_enc
        outs = []
        for i in range(1 + (t - 1) // 4):
            idx = [0]
            chunk = x[:, :1] if i == 0 else x[:, 1 + 4 * (i - 1) : 1 + 4 * i]
            outs.append(self.encoder(chunk, cache, idx))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return self.quant_conv(out)

    def decode_raw(self, z: mx.array) -> mx.array:
        """z: (B, T, h, w, z_dim) *unscaled* latents -> (B, T', H, W, C_in) clamped to [-1, 1]."""
        x = self.post_quant_conv(z)
        cache = [None] * self._n_dec
        outs = []
        for i in range(x.shape[1]):
            idx = [0]
            outs.append(self.decoder(x[:, i : i + 1], cache, idx))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return mx.clip(out, -1.0, 1.0)

    # ---- pipeline API (torch layout, scaled latents) ---------------------------------------
    def encode(self, x_bcthw: mx.array, sample: bool = False, key=None) -> mx.array:
        """(B, C, T, H, W) pixels in [-1,1] -> scaled latents (B, z, T', h, w).

        Upstream layer-decompose uses vae_sample_mode='argmax' (posterior mode == mean).
        """
        moments = self.encode_moments(x_bcthw.transpose(0, 2, 3, 4, 1))
        mean, logvar = mx.split(moments, 2, axis=-1)
        z = mean
        if sample:
            std = mx.exp(0.5 * mx.clip(logvar, -30.0, 20.0))
            z = mean + std * mx.random.normal(mean.shape, key=key).astype(mean.dtype)
        z = (z - self.cfg.shift_factor) * self.cfg.scaling_factor
        return z.transpose(0, 4, 1, 2, 3)

    def decode(self, z_bcthw: mx.array) -> mx.array:
        """Scaled latents (B, z, T, h, w) -> pixels (B, C, T', H, W) in [-1, 1]."""
        z = z_bcthw.transpose(0, 2, 3, 4, 1) / self.cfg.scaling_factor + self.cfg.shift_factor
        return self.decode_raw(z).transpose(0, 4, 1, 2, 3)

    def decode_layers(self, z_layers: mx.array) -> mx.array:
        """Multi-layer RGBA decode exactly as the upstream pipeline does it.

        z_layers: (C=z, N, h, w) — the DiT output frames (frame 0 + N-1 RGBA layers). Upstream
        chunks the frame axis into the *batch* axis and decodes each layer as an independent
        T=1 clip, so no temporal cache is shared between layers. Returns (N, 4, H, W).
        """
        c, n, h, w = z_layers.shape
        z = z_layers.transpose(1, 0, 2, 3)[:, :, None]  # (N, z, 1, h, w)
        return self.decode(z)[:, :, 0]


def load_vae(model_dir: str | Path, dtype=mx.float32) -> AutoencoderKLQwenImageRGBA:
    from .weights import load_vae_weights

    model_dir = Path(model_dir)
    cfg = VAEConfig.from_json(model_dir / "vae" / "config.json")
    vae = AutoencoderKLQwenImageRGBA(cfg)
    load_vae_weights(vae, model_dir / "vae", dtype=dtype)
    return vae
