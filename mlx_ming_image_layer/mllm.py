"""Pure-MLX BailingMoeV2 MLLM (Ling-lite-2 style) as used by Ming-Image for conditioning.

Verified against upstream modeling_bailing_moe_v2.py:

* 20 decoder layers, hidden 2048, 16 q heads / 4 kv heads, head_dim 128, fused ``query_key_value``
  (no bias), per-head ``q_norm`` / ``k_norm`` (RMSNorm eps 1e-6) *before* RoPE, ``dense`` output.
* Partial RoPE: first 64 of 128 dims, rotate-half, theta 6e5, "video_rope" 3-axis layout
  (positions from ``get_t_scale_rope_index``, scale_factor 2.0) - see :func:`rope_cos_sin`.
* Layer 0 is a dense SwiGLU MLP (5120); layers 1..19 are MoE: 256 routed experts (SwiGLU 512),
  top-8, 1 shared expert (512), sigmoid scores + ``expert_bias`` for selection only, group-limited
  top-k (8 groups, top-2 sum per group, keep 4 groups), weights renormalised and scaled by 2.5.
  MultiRouter: tokens under ``image_mask`` (image patch tokens incl. the 256 query tokens) use
  ``image_gate``; all others use ``gate``. ``audio_gate`` is loaded but unused (no audio input).
* Causal attention. ``hidden_states[i]`` follows the HF convention: index 0 = embeddings, index i =
  output of layer i, and the last index (20) is the *final-norm* output.

Routed experts use ``mx.gather_mm`` (BF16) or ``mx.gather_qmm`` (optional 8/4-bit).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class MllmConfig:
    hidden_size: int = 2048
    intermediate_size: int = 5120
    moe_intermediate_size: int = 512
    num_hidden_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 600000.0
    partial_rotary_factor: float = 0.5
    num_experts: int = 256
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5
    first_k_dense_replace: int = 1
    vocab_size: int = 157184
    image_patch_token: int = 157157
    image_start_token: int = 157158
    image_end_token: int = 157159
    video_patch_token: int = 157175
    video_start_token: int = 157160
    spatial_merge_size: int = 2
    mrope_section: list = field(default_factory=lambda: [8, 12, 12])

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "MllmConfig":
        raw = json.loads((Path(model_dir) / "mllm" / "config.json").read_text())["llm_config"]
        if raw.get("rope_scaling", {}).get("type") != "video_rope":
            raise NotImplementedError(f"rope_scaling {raw.get('rope_scaling')}")
        if raw.get("router_type") != "MultiRouter" or raw.get("use_qkv_bias") or raw.get("use_bias"):
            raise NotImplementedError("unexpected router / bias config")
        if not raw.get("norm_topk_prob", True) or raw.get("moe_router_topk_scaling_factor", 2.5) != raw.get("routed_scaling_factor"):
            raise NotImplementedError("unexpected routing normalisation")
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})

    @property
    def rope_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)


# ---------------------------------------------------------------------------------------------
# positions / RoPE (host side, numpy)
# ---------------------------------------------------------------------------------------------


def t_scale_rope_index(cfg: MllmConfig, input_ids: np.ndarray, image_grid_thw: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
    """Port of upstream ``get_t_scale_rope_index`` for one sequence with images only (no padding).

    input_ids: (L,) int; image_grid_thw: (n_images, 3). Returns (3, L) int64 positions.
    """
    ids = list(map(int, input_ids))
    starts = [i for i, t in enumerate(ids) if t == cfg.image_start_token]
    image_nums = sum(1 for s in starts if s + 1 < len(ids) and ids[s + 1] == cfg.image_patch_token)
    chunks: list[np.ndarray] = []
    st = 0
    for img in range(image_nums):
        ed = ids.index(cfg.image_patch_token, st)
        t, h, w = (int(v) for v in image_grid_thw[img])
        gt, gh, gw = t, h // cfg.spatial_merge_size, w // cfg.spatial_merge_size
        text_len = ed - st
        st_idx = int(chunks[-1][0].max()) + 1 if chunks else 0
        chunks.append(np.broadcast_to(np.arange(text_len)[None], (3, text_len)) + st_idx)
        t_index = np.repeat(np.arange(gt), gh * gw)
        h_index = np.tile(np.repeat(np.arange(gh), gw), gt) - (gh - 1) // 2
        w_index = np.tile(np.arange(gw), gt * gh) - (gw - 1) // 2
        t_index = (t_index * scale_factor).astype(np.int64) + text_len + st_idx
        chunks.append(np.stack([t_index, h_index + t_index, w_index + t_index]))
        st = ed + gt * gh * gw
    if st < len(ids):
        st_idx = int(chunks[-1][0].max()) + 1 if chunks else 0
        n = len(ids) - st
        chunks.append(np.broadcast_to(np.arange(n)[None], (3, n)) + st_idx)
    return np.concatenate(chunks, axis=1).astype(np.int64)


def _video_rope_rows(cfg: MllmConfig) -> np.ndarray:
    """Which position axis (0=t, 1=h, 2=w) feeds each of the rope_dim channels (upstream video_rope)."""
    s = list(cfg.mrope_section)
    sec = [s[0], s[1] + s[2]] * 2
    sec = sec[::-1]  # (24, 8, 24, 8): interleaved h/w, then t, twice (cos is cat(freqs, freqs))
    rows = []
    for i, n in enumerate(sec):
        if i % 2 == 0:
            rows += [1 if j % 2 == 0 else 2 for j in range(n)]
        else:
            rows += [0] * n
    assert len(rows) == cfg.rope_dim
    return np.array(rows)


def rope_cos_sin(cfg: MllmConfig, position_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """position_ids (3, L) -> cos, sin (L, rope_dim) float32, matching BailingMoeV2RotaryEmbedding3D +
    apply_3d_rotary_pos_emb(rope_type='video_rope')."""
    d = cfg.rope_dim
    inv_freq = (1.0 / (cfg.rope_theta ** (np.arange(0, d, 2, dtype=np.int64).astype(np.float32) / d))).astype(np.float32)
    freqs = position_ids.astype(np.float32)[:, :, None] * inv_freq[None, None, :]  # (3, L, d/2)
    emb = np.concatenate([freqs, freqs], axis=-1)  # (3, L, d)
    cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
    rows = _video_rope_rows(cfg)
    cols = np.arange(d)
    return cos[rows, :, cols].T.copy(), sin[rows, :, cols].T.copy()


def _rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def apply_partial_rope(x, cos, sin):
    """x (B, H, L, D); cos/sin (L, d) already in x.dtype (upstream casts them to the activation dtype)."""
    d = cos.shape[-1]
    xr, xp = x[..., :d], x[..., d:]
    return mx.concatenate([xr * cos + _rotate_half(xr) * sin, xp], axis=-1)


# ---------------------------------------------------------------------------------------------
# modules
# ---------------------------------------------------------------------------------------------


class BailingRMSNorm(nn.Module):
    """weight * (x_fp32 * rsqrt(mean(x^2)+eps)).to(input dtype)  (upstream BailingMoeV2RMSNorm)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return self.weight * y.astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: MllmConfig):
        super().__init__()
        self.cfg = cfg
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.query_key_value = nn.Linear(cfg.hidden_size, (self.nh + 2 * self.nkv) * self.hd, bias=False)
        self.dense = nn.Linear(self.nh * self.hd, cfg.hidden_size, bias=False)
        self.q_norm = BailingRMSNorm(self.hd, cfg.rms_norm_eps)
        self.k_norm = BailingRMSNorm(self.hd, cfg.rms_norm_eps)

    def __call__(self, x, cos, sin):
        b, l, _ = x.shape
        qkv = self.query_key_value(x).reshape(b, l, self.nh + 2 * self.nkv, self.hd)
        q = qkv[:, :, : self.nh].transpose(0, 2, 1, 3)
        k = qkv[:, :, self.nh : self.nh + self.nkv].transpose(0, 2, 1, 3)
        v = qkv[:, :, self.nh + self.nkv :].transpose(0, 2, 1, 3)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)
        q, k = apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
        return self.dense(o.transpose(0, 2, 1, 3).reshape(b, l, -1))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Gate(nn.Module):
    def __init__(self, cfg: MllmConfig):
        super().__init__()
        self.cfg = cfg
        self.weight = mx.zeros((cfg.num_experts, cfg.hidden_size))
        self.expert_bias = mx.zeros((cfg.num_experts,))

    def __call__(self, x):
        """x (N, D) -> topk_idx (N, k) int32, topk_weight (N, k) float32."""
        c = self.cfg
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        sr = scores + self.expert_bias.astype(mx.float32)
        n = sr.shape[0]
        g = sr.reshape(n, c.n_group, -1)
        group_scores = mx.topk(g, 2, axis=-1).sum(axis=-1)  # (N, n_group)
        keep = mx.argpartition(-group_scores, kth=c.topk_group - 1, axis=-1)[:, : c.topk_group]
        gmask = mx.zeros((n, c.n_group), dtype=mx.bool_)
        gmask = mx.put_along_axis(gmask, keep, mx.array(True), axis=-1)
        smask = mx.repeat(gmask, c.num_experts // c.n_group, axis=-1)
        masked = mx.where(smask, sr, mx.array(-mx.inf, dtype=mx.float32))
        idx = mx.argpartition(-masked, kth=c.num_experts_per_tok - 1, axis=-1)[:, : c.num_experts_per_tok]
        w = mx.take_along_axis(scores, idx, axis=-1)
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-20) * c.routed_scaling_factor
        return idx.astype(mx.int32), w


class SwitchLinear(nn.Module):
    def __init__(self, din: int, dout: int, n: int):
        super().__init__()
        self.weight = mx.zeros((n, dout, din))

    def __call__(self, x, idx, sorted_indices=False):
        return mx.gather_mm(x, self.weight.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices)


class QuantizedSwitchLinear(nn.Module):
    def __init__(self, weight: mx.array, bits: int = 8, group_size: int = 64):
        super().__init__()
        self.weight, self.scales, self.biases = mx.quantize(weight, group_size=group_size, bits=bits)
        self.bits, self.group_size = bits, group_size

    def __call__(self, x, idx, sorted_indices=False):
        return mx.gather_qmm(x, self.weight, self.scales, self.biases, rhs_indices=idx, transpose=True,
                             group_size=self.group_size, bits=self.bits, sorted_indices=sorted_indices)


class SwitchGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, n: int):
        super().__init__()
        self.gate_proj = SwitchLinear(dim, hidden, n)
        self.up_proj = SwitchLinear(dim, hidden, n)
        self.down_proj = SwitchLinear(hidden, dim, n)

    def quantize(self, bits: int = 8, group_size: int = 64):
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(self, name, QuantizedSwitchLinear(getattr(self, name).weight, bits, group_size))

    def __call__(self, x, idx):
        """x (N, D), idx (N, k) -> (N, k, D)."""
        n, k = idx.shape
        flat = idx.flatten()
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        xs = x[order // k][:, None, :]  # (N*k, 1, D) token copies sorted by expert
        si = flat[order]
        up = self.up_proj(xs, si, sorted_indices=True)
        gate = self.gate_proj(xs, si, sorted_indices=True)
        y = self.down_proj(nn.silu(gate) * up, si, sorted_indices=True)
        return y[inv].reshape(n, k, -1)


class SparseMoe(nn.Module):
    def __init__(self, cfg: MllmConfig):
        super().__init__()
        self.cfg = cfg
        self.gate = Gate(cfg)
        self.image_gate = Gate(cfg)
        self.audio_gate = Gate(cfg)  # loaded for completeness; never selected (no audio input)
        self.experts = SwitchGLU(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts)
        self.shared_experts = MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.num_shared_experts)

    def route(self, x, image_mask):
        b, l, d = x.shape
        xf = x.reshape(-1, d)
        idx, w = self.gate(xf)
        if image_mask is not None:
            iidx, iw = self.image_gate(xf)
            m = image_mask.reshape(-1, 1)
            idx, w = mx.where(m, iidx, idx), mx.where(m, iw, w)
        return idx, w

    def __call__(self, x, image_mask=None):
        b, l, d = x.shape
        idx, w = self.route(x, image_mask)
        y = self.experts(x.reshape(-1, d), idx)  # (N, k, D) in x.dtype
        y = (y.astype(mx.float32) * w[..., None]).sum(axis=1).astype(x.dtype)
        return y.reshape(b, l, d) + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: MllmConfig, layer_idx: int):
        super().__init__()
        self.attention = Attention(cfg)
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.mlp = SparseMoe(cfg) if self.is_moe else MLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = BailingRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = BailingRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, x, cos, sin, image_mask=None):
        x = x + self.attention(self.input_layernorm(x), cos, sin)
        h = self.post_attention_layernorm(x)
        return x + (self.mlp(h, image_mask) if self.is_moe else self.mlp(h))


class BailingMoeLLM(nn.Module):
    def __init__(self, cfg: MllmConfig):
        super().__init__()
        self.cfg = cfg
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.norm = BailingRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, inputs_embeds, position_ids: np.ndarray, image_mask=None, keep: tuple[int, ...] | None = None):
        """Returns {index: hidden_state} with HF ``output_hidden_states`` indexing (0=embeddings,
        num_layers = final-norm output). ``keep=None`` returns every index."""
        cos, sin = (mx.array(a) for a in rope_cos_sin(self.cfg, position_ids))
        n = len(self.layers)
        keep = set(range(n + 1)) if keep is None else set(keep)
        out = {}
        h = inputs_embeds
        if 0 in keep:
            out[0] = h
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, image_mask)
            if i + 1 < n and (i + 1) in keep:
                out[i + 1] = h
        if n in keep:
            out[n] = self.norm(h)
        return out

    def quantize_experts(self, bits: int = 8, group_size: int = 64):
        for layer in self.layers:
            if layer.is_moe:
                layer.mlp.experts.quantize(bits, group_size)


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------


class _ShardReader:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir) / "mllm"
        self.index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._cache: dict[str, dict] = {}

    def keys(self, prefix: str):
        return [k for k in self.index if k.startswith(prefix)]

    def get(self, key: str) -> mx.array:
        f = self.index[key]
        if f not in self._cache:
            self._cache.clear()  # keep at most one lazily-mapped shard dict alive
            self._cache[f] = mx.load(str(self.dir / f))
        return self._cache[f][key]


def load_layer_weights(layer: DecoderLayer, reader: _ShardReader, i: int, dtype=mx.bfloat16,
                       expert_bits: int | None = None, group_size: int = 64):
    pre = f"model.model.layers.{i}."
    items = []
    for k in reader.keys(pre):
        name = k[len(pre):]
        if ".experts." in name:
            continue
        v = reader.get(k)
        if name.endswith("gate.weight") or name.endswith("expert_bias"):
            v = v.astype(mx.float32)  # router math is FP32 upstream
        else:
            v = v.astype(dtype)
        items.append((name, v))
    layer.load_weights(items, strict=False)
    if layer.is_moe:
        n = layer.mlp.cfg.num_experts
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = mx.stack([reader.get(f"{pre}mlp.experts.{e}.{proj}.weight") for e in range(n)]).astype(dtype)
            mx.eval(w)
            getattr(layer.mlp.experts, proj).weight = w
        if expert_bits:
            layer.mlp.experts.quantize(expert_bits, group_size)
    mx.eval(layer.parameters())


def load_mllm(model_dir: str | Path, dtype=mx.bfloat16, expert_bits: int | None = None,
              n_layers: int | None = None) -> BailingMoeLLM:
    cfg = MllmConfig.from_model_dir(model_dir)
    if n_layers is not None:
        cfg.num_hidden_layers = n_layers
    model = BailingMoeLLM(cfg)
    reader = _ShardReader(model_dir)
    model.word_embeddings.weight = reader.get("model.model.word_embeddings.weight").astype(dtype)
    model.norm.weight = reader.get("model.model.norm.weight").astype(dtype)
    mx.eval(model.word_embeddings.weight, model.norm.weight)
    for i, layer in enumerate(model.layers):
        load_layer_weights(layer, reader, i, dtype, expert_bits)
    return model
