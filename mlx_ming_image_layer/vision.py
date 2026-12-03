"""Pure-MLX Qwen2.5-VL vision tower + Ming ``linear_proj`` (checkpoint ``mllm/`` keys ``vision.*``,
``linear_proj.*``). Port of upstream qwen2_5_vit.py (same as Qwen2.5-VL):

* patch embed = Conv3d(3, 1280, k=s=(2,14,14), no bias) == Linear over the flattened (C,T,P,P) row
* 32 blocks (RMSNorm eps 1e-6, qkv/proj with bias, SwiGLU 3456 with bias), 16 heads (head_dim 80),
  2-D rotary (h, w) over head_dim/2, window attention (112 px windows) except blocks 7/15/23/31 full
* window reordering by ``get_window_index`` and inverse after the merger
* merger: RMSNorm -> 2x2 merge -> Linear(5120,5120) -> GELU(erf) -> Linear(5120, 8192)
* ``linear_proj``: Linear(8192,2048) -> GELU(erf) -> Linear(2048,2048), then L2-normalise
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class VisionConfig:
    def __init__(self, raw: dict):
        self.depth = raw["depth"]
        self.hidden_size = raw["hidden_size"]
        self.intermediate_size = raw["intermediate_size"]
        self.num_heads = raw["num_heads"]
        self.in_channels = raw.get("in_channels", 3)
        self.patch_size = raw["patch_size"]
        self.temporal_patch_size = raw["temporal_patch_size"]
        self.spatial_merge_size = raw["spatial_merge_size"]
        self.window_size = raw["window_size"]
        self.out_hidden_size = raw["out_hidden_size"]
        self.fullatt_block_indexes = list(raw["fullatt_block_indexes"])
        if raw.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(raw.get("hidden_act"))

    @classmethod
    def from_model_dir(cls, model_dir):
        return cls(json.loads((Path(model_dir) / "mllm" / "config.json").read_text())["vision_config"])


class Qwen2RMSNorm(nn.Module):
    """(weight * x_fp32_normed).to(input dtype) - upstream native fallback (weight applied in fp32)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, -1, keepdims=True) + self.eps)
        return (self.weight.astype(mx.float32) * y).astype(x.dtype)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class VisionAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(self, x, cos, sin, mask):
        L, D = x.shape
        qkv = self.qkv(x).reshape(L, 3, self.num_heads, -1).transpose(1, 2, 0, 3)  # (3, H, L, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dt = q.dtype
        qf, kf = q.astype(mx.float32), k.astype(mx.float32)
        q = (qf * cos + _rotate_half(qf) * sin).astype(dt)
        k = (kf * cos + _rotate_half(kf) * sin).astype(dt)
        hd = q.shape[-1]
        o = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=hd**-0.5, mask=mask)[0]
        return self.proj(o.transpose(1, 0, 2).reshape(L, D))


class VisionMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=True)
        self.up_proj = nn.Linear(dim, hidden, bias=True)
        self.down_proj = nn.Linear(hidden, dim, bias=True)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class VisionBlock(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = Qwen2RMSNorm(cfg.hidden_size)
        self.norm2 = Qwen2RMSNorm(cfg.hidden_size)
        self.attn = VisionAttention(cfg.hidden_size, cfg.num_heads)
        self.mlp = VisionMLP(cfg.hidden_size, cfg.intermediate_size)

    def __call__(self, x, cos, sin, mask):
        x = x + self.attn(self.norm1(x), cos, sin, mask)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.in_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
        self.proj = nn.Linear(self.in_dim, cfg.hidden_size, bias=False)  # weight loaded from Conv3d (flattened)

    def __call__(self, x):
        return self.proj(x.reshape(-1, self.in_dim))


class PatchMerger(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.hidden = cfg.hidden_size * cfg.spatial_merge_size**2
        self.ln_q = Qwen2RMSNorm(cfg.hidden_size)
        self.mlp = [nn.Linear(self.hidden, self.hidden), nn.GELU(), nn.Linear(self.hidden, cfg.out_hidden_size)]

    def __call__(self, x):
        x = self.ln_q(x).reshape(-1, self.hidden)
        for m in self.mlp:
            x = m(x)
        return x


class VisionTower(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.blocks = [VisionBlock(cfg) for _ in range(cfg.depth)]
        self.merger = PatchMerger(cfg)

    # ---- host-side index helpers (numpy, ports of upstream) ----
    def _rot_pos(self, grid_thw):
        m = self.cfg.spatial_merge_size
        pos = []
        for t, h, w in grid_thw:
            hp = np.broadcast_to(np.arange(h)[:, None], (h, w)).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).ravel()
            wp = np.broadcast_to(np.arange(w)[None, :], (h, w)).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).ravel()
            pos.append(np.tile(np.stack([hp, wp], -1), (t, 1)))
        pos = np.concatenate(pos)
        dim = self.cfg.hidden_size // self.cfg.num_heads // 2
        inv_freq = (1.0 / (10000.0 ** (np.arange(0, dim, 2).astype(np.float32) / dim))).astype(np.float32)
        maxg = int(np.max(np.asarray(grid_thw)[:, 1:]))
        table = np.outer(np.arange(maxg, dtype=np.float32), inv_freq).astype(np.float32)
        return table[pos].reshape(len(pos), -1)  # (N, dim)

    def _window_index(self, grid_thw):
        c = self.cfg
        ws = c.window_size // c.spatial_merge_size // c.patch_size
        unit = c.spatial_merge_size**2
        window_index, cu = [], [0]
        base = 0
        for t, h, w in grid_thw:
            gh, gw = h // c.spatial_merge_size, w // c.spatial_merge_size
            idx = np.arange(t * gh * gw).reshape(t, gh, gw)
            ph, pw = ws - gh % ws, ws - gw % ws
            nh, nw = (gh + ph) // ws, (gw + pw) // ws
            pad = np.pad(idx, ((0, 0), (0, ph), (0, pw)), constant_values=-100)
            pad = pad.reshape(t, nh, ws, nw, ws).transpose(0, 1, 3, 2, 4).reshape(t, nh * nw, ws, ws)
            seqlens = (pad != -100).sum((2, 3)).ravel()
            flat = pad.ravel()
            window_index.append(flat[flat != -100] + base)
            cu.extend((np.cumsum(seqlens) * unit + cu[-1]).tolist())
            base += t * gh * gw
        cu = np.array(cu)
        cu = cu[np.concatenate([[True], cu[1:] != cu[:-1]])]  # unique_consecutive
        return np.concatenate(window_index), cu

    @staticmethod
    def _block_mask(cu, n):
        seg = np.zeros(n, dtype=np.int32)
        for i in range(1, len(cu)):
            seg[cu[i - 1]: cu[i]] = i
        return mx.array(seg[:, None] == seg[None, :])

    def __call__(self, pixel_values: mx.array, grid_thw) -> mx.array:
        grid_thw = np.asarray(grid_thw).astype(np.int64)
        unit = self.cfg.spatial_merge_size**2
        x = self.patch_embed(pixel_values.astype(self.patch_embed.proj.weight.dtype))
        n = x.shape[0]
        rot = self._rot_pos(grid_thw)
        widx, cu_win = self._window_index(grid_thw)
        x = x.reshape(n // unit, unit, -1)[mx.array(widx)].reshape(n, -1)
        rot = rot.reshape(n // unit, unit, -1)[widx].reshape(n, -1)
        emb = np.concatenate([rot, rot], -1)
        cos, sin = mx.array(np.cos(emb)[None]), mx.array(np.sin(emb)[None])  # (1, N, hd) fp32
        cu_full = np.concatenate([[0], np.cumsum(np.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]))])
        m_full = None if len(cu_full) == 2 and cu_full[-1] == n else self._block_mask(cu_full, n)
        m_win = self._block_mask(cu_win, n)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, m_full if i in self.cfg.fullatt_block_indexes else m_win)
        x = self.merger(x)
        return x[mx.array(np.argsort(widx))]


class ImageEncoder(nn.Module):
    """vision tower + linear_proj + L2 normalise (upstream extract_image_feature)."""

    def __init__(self, cfg: VisionConfig, llm_hidden: int = 2048, mlp_depth: int = 2):
        super().__init__()
        self.vision = VisionTower(cfg)
        lp = [nn.Linear(cfg.out_hidden_size, llm_hidden)]
        for _ in range(1, mlp_depth):
            lp += [nn.GELU(), nn.Linear(llm_hidden, llm_hidden)]
        self.linear_proj = lp

    def __call__(self, pixel_values, grid_thw, return_raw=False):
        raw = self.vision(pixel_values, grid_thw)
        x = raw
        for m in self.linear_proj:
            x = m(x)
        xf = x.astype(mx.float32)
        x = (xf / mx.maximum(mx.linalg.norm(xf, axis=-1, keepdims=True), 1e-12)).astype(x.dtype)
        return (x, raw) if return_raw else x


def load_image_encoder(model_dir, dtype=mx.float32) -> ImageEncoder:
    """Default FP32: BF16 drifts to cos 0.989 on image_embeds (runs/vision_parity.json); FP32 is ~2.7 GB, <0.5 s."""
    model_dir = Path(model_dir)
    full = json.loads((model_dir / "mllm" / "config.json").read_text())
    enc = ImageEncoder(VisionConfig(full["vision_config"]), full["llm_config"]["hidden_size"], full.get("mlp_depth", 2))
    index = json.loads((model_dir / "mllm" / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(("vision.", "linear_proj."))]
    items = []
    for shard in sorted({index[k] for k in keys}):
        sd = mx.load(str(model_dir / "mllm" / shard))
        for k in keys:
            if k in sd:
                v = sd[k]
                if k == "vision.patch_embed.proj.weight":
                    v = v.reshape(v.shape[0], -1)
                items.append((k, v.astype(dtype)))
        del sd
    enc.load_weights(items, strict=True)
    mx.eval(enc.parameters())
    return enc
