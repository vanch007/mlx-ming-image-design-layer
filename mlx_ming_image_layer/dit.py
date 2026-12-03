"""Pure-MLX port of Ming-Image's ``DiffusionTransformer`` (Design-Layer configuration).

Z-Image/Lumina-style single-stream DiT (dim 3840, 30 layers, 30 heads, 2 noise- and 2 context-
refiner blocks, qk RMSNorm, 3-axis complex RoPE) with the two behaviours the Layer checkpoint
needs and the text-to-image ports do not have:

* ``multi_frame_output``: the latent is (C, F, H, W) with F = num_layers + 1 frames, and the
  VAE-encoded reference image is concatenated as extra frame(s) *along the frame axis*; all frames
  share one token sequence with RoPE t-offsets per frame. Output keeps every frame; the sampler
  slices the first F (drops the reference frame) and the CLI skips frame 0 when saving layers.
* ``alignment_padding_mode = "learned"``: image and caption sequences are padded to a multiple of
  32 with the learned ``x_pad_token`` / ``cap_pad_token``; pad tokens are *not* masked — they
  attend and are attended to (image pads use RoPE id (0, 0, 0), caption pads continue the
  caption's t index), exactly as upstream.

Parameter names mirror the upstream state dict.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SEQ_MULTI_OF = 32
ADALN_EMBED_DIM = 256


@dataclass
class DiTConfig:
    all_patch_size: list[int] = field(default_factory=lambda: [2])
    all_f_patch_size: list[int] = field(default_factory=lambda: [1])
    in_channels: int = 16
    dim: int = 3840
    n_layers: int = 30
    n_refiner_layers: int = 2
    n_heads: int = 30
    n_kv_heads: int = 30
    norm_eps: float = 1e-5
    qk_norm: bool = True
    cap_feat_dim: int = 2560
    rope_theta: float = 256.0
    t_scale: float = 1000.0
    axes_dims: list[int] = field(default_factory=lambda: [32, 48, 48])
    axes_lens: list[int] = field(default_factory=lambda: [20480, 512, 512])
    alignment_padding_mode: str = "learned"
    multi_frame_output: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "DiTConfig":
        raw = json.loads(Path(path).read_text())
        if raw.get("_class_name") != "DiffusionTransformer":
            raise ValueError(f"unexpected transformer class {raw.get('_class_name')!r}")
        if raw.get("siglip_feat_dim") is not None:
            raise NotImplementedError("siglip_feat_dim is not used by this checkpoint")
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})


class _NoParams(nn.Module):
    """Occupies a parameter-free nn.Sequential slot (SiLU) so indices match upstream keys."""


# ---------------------------------------------------------------------------------------------
# RoPE (complex, interleaved pairs), computed like upstream: float64 outer product -> float32 angle
# ---------------------------------------------------------------------------------------------


class RopeEmbedder:
    def __init__(self, theta: float, axes_dims: list[int], axes_lens: list[int]):
        self.theta = theta
        self.axes_dims = list(axes_dims)
        self.axes_lens = list(axes_lens)
        self._inv = [1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d)) for d in self.axes_dims]

    def __call__(self, ids: np.ndarray) -> tuple[mx.array, mx.array]:
        """ids: (L, 3) int -> cos, sin of shape (L, head_dim // 2), float32."""
        angles = [(ids[:, i].astype(np.float64)[:, None] * inv).astype(np.float32) for i, inv in enumerate(self._inv)]
        ang = np.concatenate(angles, axis=-1)
        return mx.array(np.cos(ang)), mx.array(np.sin(ang))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: (B, L, H, D) -> rotated, computed in float32, cast back (upstream apply_rotary_emb)."""
    b, l, h, d = x.shape
    xf = x.astype(mx.float32).reshape(b, l, h, d // 2, 2)
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    xr, xi = xf[..., 0], xf[..., 1]
    out = mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1)
    return out.reshape(b, l, h, d).astype(x.dtype)


# ---------------------------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """diffusers RMSNorm: fp32 statistics, weight applied in the weight dtype."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, qk_norm: bool):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = [nn.Linear(dim, dim, bias=False)]
        if qk_norm:
            self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
            self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        else:
            self.norm_q = self.norm_k = None

    def __call__(self, x, cos, sin):
        b, l, _ = x.shape
        if _FAST[0] and self.norm_q is not None:
            if getattr(self, "_wqkv", None) is None or self._wqkv_src is not self.to_q.weight:
                self._fuse_qkv()
            if self._wqkv is not False:
                qkv = x @ self._wqkv.T
                q, k, v = mx.split(qkv.reshape(b, l, 3, self.n_heads, self.head_dim), 3, axis=2)
                q, k, v = q.squeeze(2), k.squeeze(2), v.squeeze(2)
            else:
                q = self.to_q(x).reshape(b, l, self.n_heads, self.head_dim)
                k = self.to_k(x).reshape(b, l, self.n_heads, self.head_dim)
                v = self.to_v(x).reshape(b, l, self.n_heads, self.head_dim)
            q, k = _qk_prep(q, k, self.norm_q.weight, self.norm_k.weight, cos, sin)
            o = mx.fast.scaled_dot_product_attention(q, k, v.transpose(0, 2, 1, 3), scale=self.head_dim**-0.5)
            return self.to_out[0](o.transpose(0, 2, 1, 3).reshape(b, l, -1))
        q = self.to_q(x).reshape(b, l, self.n_heads, self.head_dim)
        k = self.to_k(x).reshape(b, l, self.n_heads, self.head_dim)
        v = self.to_v(x).reshape(b, l, self.n_heads, self.head_dim)
        if self.norm_q is not None:
            q = self.norm_q(q)
            k = self.norm_k(k)
        q = _ROPE[0](q, cos, sin).transpose(0, 2, 1, 3)
        k = _ROPE[0](k, cos, sin).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(q, k, v.transpose(0, 2, 1, 3), scale=self.head_dim**-0.5)
        return self.to_out[0](o.transpose(0, 2, 1, 3).reshape(b, l, -1))

    def _fuse_qkv(self):
        """Concatenate q/k/v weights once (plain Linear only; quantized layers keep separate matmuls)."""
        self._wqkv_src = self.to_q.weight
        if all(type(m) is nn.Linear for m in (self.to_q, self.to_k, self.to_v)):
            self._wqkv = mx.concatenate([self.to_q.weight, self.to_k.weight, self.to_v.weight], 0)
            mx.eval(self._wqkv)
        else:
            self._wqkv = False


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def __call__(self, x):
        if _FAST[0]:
            return self.w2(_swiglu(self.w1(x), self.w3(x)))
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: DiTConfig, modulation: bool):
        super().__init__()
        dim = cfg.dim
        self.attention = Attention(dim, cfg.n_heads, cfg.qk_norm)
        self.feed_forward = FeedForward(dim, int(dim / 3 * 8))
        self.attention_norm1 = RMSNorm(dim, cfg.norm_eps)
        self.ffn_norm1 = RMSNorm(dim, cfg.norm_eps)
        self.attention_norm2 = RMSNorm(dim, cfg.norm_eps)
        self.ffn_norm2 = RMSNorm(dim, cfg.norm_eps)
        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = [nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True)]

    def __call__(self, x, cos, sin, adaln=None):
        if self.modulation:
            mod = self.adaLN_modulation[0](adaln)[:, None]
            scale_msa, gate_msa, scale_mlp, gate_mlp = mx.split(mod, 4, axis=-1)
            if _FAST[0]:
                eps = self.attention_norm1.eps
                a = self.attention(_mod_norm(x, self.attention_norm1.weight, scale_msa, eps), cos, sin)
                x = _gate_res(x, gate_msa, a, self.attention_norm2.weight, eps)
                f = self.feed_forward(_mod_norm(x, self.ffn_norm1.weight, scale_mlp, eps))
                return _gate_res(x, gate_mlp, f, self.ffn_norm2.weight, eps)
            gate_msa, gate_mlp = mx.tanh(gate_msa), mx.tanh(gate_mlp)
            a = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), cos, sin)
            x = x + gate_msa * self.attention_norm2(a)
            return x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp)))
        a = self.attention(self.attention_norm1(x), cos, sin)
        x = x + self.attention_norm2(a)
        return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.linear = nn.Linear(dim, out, bias=True)
        self.adaLN_modulation = [_NoParams(), nn.Linear(min(dim, ADALN_EMBED_DIM), dim, bias=True)]

    def __call__(self, x, c):
        scale = 1.0 + self.adaLN_modulation[1](nn.silu(c))
        x = mx.fast.layer_norm(x, None, None, 1e-6) * scale[:, None]
        return self.linear(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size: int, mid_size: int, freq_size: int = 256):
        super().__init__()
        self.freq_size = freq_size
        self.mlp = [nn.Linear(freq_size, mid_size, bias=True), _NoParams(), nn.Linear(mid_size, out_size, bias=True)]

    def __call__(self, t: mx.array, dtype) -> mx.array:
        half = self.freq_size // 2
        freqs = mx.exp(-math.log(10000) * mx.arange(0, half, dtype=mx.float32) / half)
        args = t.astype(mx.float32)[:, None] * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).astype(dtype)
        return self.mlp[2](nn.silu(self.mlp[0](emb)))


# ---------------------------------------------------------------------------------------------
# full model
# ---------------------------------------------------------------------------------------------


@dataclass
class _Layout:
    F: int
    H: int
    W: int
    img_len: int
    img_pad: int
    cap_len: int
    cap_pad: int


class DiffusionTransformer(nn.Module):
    def __init__(self, cfg: DiTConfig | None = None):
        super().__init__()
        cfg = cfg or DiTConfig()
        self.cfg = cfg
        if cfg.alignment_padding_mode != "learned":
            raise NotImplementedError("Design-Layer uses learned alignment padding")
        self.patch = cfg.all_patch_size[0]
        self.f_patch = cfg.all_f_patch_size[0]
        self.key = f"{self.patch}-{self.f_patch}"
        in_dim = self.f_patch * self.patch * self.patch * cfg.in_channels
        self.all_x_embedder = {self.key: nn.Linear(in_dim, cfg.dim, bias=True)}
        self.all_final_layer = {self.key: FinalLayer(cfg.dim, in_dim)}
        self.noise_refiner = [TransformerBlock(cfg, True) for _ in range(cfg.n_refiner_layers)]
        self.context_refiner = [TransformerBlock(cfg, False) for _ in range(cfg.n_refiner_layers)]
        self.t_embedder = TimestepEmbedder(min(cfg.dim, ADALN_EMBED_DIM), mid_size=1024)
        self.cap_embedder = [RMSNorm(cfg.cap_feat_dim, cfg.norm_eps), nn.Linear(cfg.cap_feat_dim, cfg.dim, bias=True)]
        self.x_pad_token = mx.zeros((1, cfg.dim))
        self.cap_pad_token = mx.zeros((1, cfg.dim))
        self.layers = [TransformerBlock(cfg, True) for _ in range(cfg.n_layers)]
        assert cfg.dim // cfg.n_heads == sum(cfg.axes_dims)
        self.rope = RopeEmbedder(cfg.rope_theta, cfg.axes_dims, cfg.axes_lens)

    # ---- sequence construction ---------------------------------------------------------------
    def layout(self, F: int, H: int, W: int, cap_len: int) -> _Layout:
        img_len = (F // self.f_patch) * (H // self.patch) * (W // self.patch)
        return _Layout(F, H, W, img_len, (-img_len) % SEQ_MULTI_OF, cap_len, (-cap_len) % SEQ_MULTI_OF)

    def position_ids(self, lay: _Layout) -> tuple[np.ndarray, np.ndarray]:
        ft, ht, wt = lay.F // self.f_patch, lay.H // self.patch, lay.W // self.patch
        cap_total = lay.cap_len + lay.cap_pad
        cap_ids = np.stack([np.arange(1, cap_total + 1), np.zeros(cap_total, np.int64), np.zeros(cap_total, np.int64)], -1)
        f, h, w = np.meshgrid(np.arange(ft), np.arange(ht), np.arange(wt), indexing="ij")
        img_ids = np.stack([f.ravel() + cap_total + 1, h.ravel(), w.ravel()], -1)
        if lay.img_pad:
            img_ids = np.concatenate([img_ids, np.zeros((lay.img_pad, 3), np.int64)], 0)
        return img_ids, cap_ids

    def patchify(self, x: mx.array) -> mx.array:
        """(B, C, F, H, W) -> (B, F*Ht*Wt, pF*p*p*C) with upstream's (f h w)(pf ph pw c) order."""
        b, c, f, h, w = x.shape
        p, pf = self.patch, self.f_patch
        x = x.reshape(b, c, f // pf, pf, h // p, p, w // p, p)
        x = x.transpose(0, 2, 4, 6, 3, 5, 7, 1)
        return x.reshape(b, (f // pf) * (h // p) * (w // p), pf * p * p * c)

    def unpatchify(self, x: mx.array, lay: _Layout) -> mx.array:
        b = x.shape[0]
        p, pf, c = self.patch, self.f_patch, self.cfg.in_channels
        x = x[:, : lay.img_len].reshape(b, lay.F // pf, lay.H // p, lay.W // p, pf, p, p, c)
        x = x.transpose(0, 7, 1, 4, 2, 5, 3, 6)
        return x.reshape(b, c, lay.F, lay.H, lay.W)

    def embed_inputs(self, x, t, cap_feats=None, cap_feats_2=None, ref=None):
        """Returns everything the block stack needs (also used by the per-block parity tests)."""
        dtype = self.x_pad_token.dtype
        if ref is not None:
            x = mx.concatenate([x, ref.astype(x.dtype)], axis=2)
        b, c, F, H, W = x.shape
        parts = []
        if cap_feats is not None:
            parts.append(self.cap_embedder[1](self.cap_embedder[0](cap_feats.astype(dtype))))
        if cap_feats_2 is not None:
            parts.append(cap_feats_2.astype(dtype))
        if not parts:
            raise ValueError("need cap_feats and/or cap_feats_2")
        cap = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        lay = self.layout(F, H, W, cap.shape[1])
        if lay.cap_pad:
            cap = mx.concatenate([cap, mx.broadcast_to(self.cap_pad_token, (b, lay.cap_pad, self.cfg.dim))], axis=1)

        img = self.all_x_embedder[self.key](self.patchify(x.astype(dtype)))
        if lay.img_pad:
            img = mx.concatenate([img, mx.broadcast_to(self.x_pad_token, (b, lay.img_pad, self.cfg.dim))], axis=1)

        img_ids, cap_ids = self.position_ids(lay)
        xc, xs = self.rope(img_ids)
        cc, cs = self.rope(cap_ids)
        adaln = self.t_embedder(t * self.cfg.t_scale, dtype)
        return img, cap, (xc, xs), (cc, cs), adaln, lay

    def __call__(self, x, t, cap_feats=None, cap_feats_2=None, ref=None):
        """x: (B, C, F, H, W) noisy latents; t: (B,) in [0, 1] (0 = noise); cap_feats (B, Lc, 2560);
        cap_feats_2 (B, L2, dim); ref: (B, C, R, H, W) reference latents. Returns (B, C, F+R, H, W)."""
        img, cap, (xc, xs), (cc, cs), adaln, lay = self.embed_inputs(x, t, cap_feats, cap_feats_2, ref)
        for blk in self.noise_refiner:
            img = blk(img, xc, xs, adaln)
        for blk in self.context_refiner:
            cap = blk(cap, cc, cs)
        u = mx.concatenate([img, cap], axis=1)
        uc = mx.concatenate([xc, cc], axis=0)
        us = mx.concatenate([xs, cs], axis=0)
        for blk in self.layers:
            u = blk(u, uc, us, adaln)
        out = self.all_final_layer[self.key](u, adaln)
        return self.unpatchify(out, lay)


def load_dit(model_dir: str | Path, dtype=mx.bfloat16, allow_missing: bool = False, n_layers: int | None = None):
    from .weights import load_dit_weights

    cfg = DiTConfig.from_json(Path(model_dir) / "transformer" / "config.json")
    if n_layers is not None:
        cfg.n_layers = n_layers
    model = DiffusionTransformer(cfg)
    report = load_dit_weights(model, Path(model_dir) / "transformer", dtype=dtype, allow_missing=allow_missing)
    return model, report


# ---------------------------------------------------------------------------------------------
# speed options (Phase 3)
# ---------------------------------------------------------------------------------------------

_ROPE = [apply_rope]


def set_compiled_rope(enabled: bool = True):
    """Use an ``mx.compile``-fused RoPE (same math, fewer kernels / fp32 round trips)."""
    _ROPE[0] = mx.compile(apply_rope) if enabled else apply_rope


def quantize_dit(model: "DiffusionTransformer", bits: int = 8, group_size: int = 64, include_refiners: bool = True):
    """Quantize the transformer-block Linear layers (attention q/k/v/out, FFN w1/w2/w3, adaLN) in place.
    Embedders, final layers and pad tokens stay in their original dtype."""
    prefixes = ("layers.",) + (("noise_refiner.", "context_refiner.") if include_refiners else ())

    def pred(path, m):
        return isinstance(m, nn.Linear) and path.startswith(prefixes) and m.weight.shape[-1] % group_size == 0

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=pred)
    return model


# fused elementwise paths (mx.compile); same math as the eager code above
_FAST = [False]


def set_fast_paths(enabled: bool = True):
    """Fused q/k/v matmul + mx.compile'd qk-norm/RoPE, modulated norms, gated residuals and SwiGLU."""
    _FAST[0] = enabled


@mx.compile
def _qk_prep(q, k, wq, wk, cos, sin):
    q = mx.fast.rms_norm(q, wq.astype(q.dtype), 1e-5)
    k = mx.fast.rms_norm(k, wk.astype(k.dtype), 1e-5)
    return apply_rope(q, cos, sin).transpose(0, 2, 1, 3), apply_rope(k, cos, sin).transpose(0, 2, 1, 3)


@mx.compile
def _mod_norm(x, w, scale, eps):
    return mx.fast.rms_norm(x, w.astype(x.dtype), eps) * (1.0 + scale)


@mx.compile
def _gate_res(x, gate, y, w, eps):
    return x + mx.tanh(gate) * mx.fast.rms_norm(y, w.astype(y.dtype), eps)


@mx.compile
def _swiglu(a, b):
    return nn.silu(a) * b
