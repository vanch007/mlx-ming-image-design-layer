"""Checkpoint -> MLX weight conversion helpers (pure numpy/safetensors, no torch)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten


def _load_safetensors_dir(folder: Path) -> dict[str, mx.array]:
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors in {folder}")
    out: dict[str, mx.array] = {}
    for f in files:
        out.update(mx.load(str(f)))
    return out


def convert_vae_state_dict(sd: dict[str, mx.array]) -> dict[str, mx.array]:
    """diffusers AutoencoderKLQwenImage keys -> this package's VAE parameter tree.

    * Conv3d (O, I, kT, kH, kW) -> (O, kT, kH, kW, I)
    * Conv2d (O, I, kH, kW)     -> (O, kH, kW, I)
    * RMS-norm gamma (C, 1[, 1, 1]) -> (C,)
    Key names are otherwise identical (the module tree mirrors diffusers).
    """
    out = {}
    for k, v in sd.items():
        if k.endswith(".gamma"):
            v = v.reshape(-1)
        elif k.endswith(".weight") and v.ndim == 5:
            v = v.transpose(0, 2, 3, 4, 1)
        elif k.endswith(".weight") and v.ndim == 4:
            v = v.transpose(0, 2, 3, 1)
        out[k] = v
    return out


def load_vae_weights(vae, vae_dir: str | Path, dtype=mx.float32, strict: bool = True):
    sd = convert_vae_state_dict(_load_safetensors_dir(Path(vae_dir)))
    expected = dict(tree_flatten(vae.parameters()))
    missing = sorted(set(expected) - set(sd))
    unexpected = sorted(set(sd) - set(expected))
    if strict and (missing or unexpected):
        raise ValueError(f"VAE key mismatch: missing={missing[:10]} (n={len(missing)}), unexpected={unexpected[:10]} (n={len(unexpected)})")
    bad = [(k, sd[k].shape, expected[k].shape) for k in expected if k in sd and sd[k].shape != expected[k].shape]
    if bad:
        raise ValueError(f"VAE shape mismatch: {bad[:10]}")
    vae.load_weights([(k, sd[k].astype(dtype)) for k in expected if k in sd], strict=strict)
    mx.eval(vae.parameters())
    return vae
