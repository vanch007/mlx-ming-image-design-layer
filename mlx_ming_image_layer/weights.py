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


def load_dit_weights(model, transformer_dir: str | Path, dtype=mx.bfloat16, allow_missing: bool = False) -> dict:
    """Stream the FP32 DiT shards one at a time, cast to ``dtype`` and load.

    Peak extra memory ~ one FP32 shard (<= 3 GB). Keys are identical to upstream except that
    layers beyond ``model.cfg.n_layers`` are ignored (lets tests build truncated models).
    With ``allow_missing`` (download still in progress) absent shards are skipped and the
    missing parameter names are reported instead of raising.
    """
    import json as _json

    transformer_dir = Path(transformer_dir)
    index = _json.loads((transformer_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    expected = dict(tree_flatten(model.parameters()))
    shards = sorted(set(index.values()))
    loaded: set[str] = set()
    skipped_shards = []
    for shard in shards:
        path = transformer_dir / shard
        if not path.exists():
            if allow_missing:
                skipped_shards.append(shard)
                continue
            raise FileNotFoundError(path)
        sd = mx.load(str(path))
        batch = []
        for k, v in sd.items():
            if k not in expected:
                continue  # e.g. layers beyond a truncated n_layers
            if v.shape != expected[k].shape:
                raise ValueError(f"shape mismatch {k}: ckpt {v.shape} vs model {expected[k].shape}")
            batch.append((k, v.astype(dtype)))
        model.load_weights(batch, strict=False)
        # eval only this shard's tensors: evaluating model.parameters() here would materialise the
        # still-lazy FP32 random init of every not-yet-loaded layer (~23 GB peak for the full DiT)
        mx.eval([v for _, v in batch])
        loaded.update(k for k, _ in batch)
        del sd, batch
    missing = sorted(set(expected) - loaded)
    if missing and not allow_missing:
        raise ValueError(f"missing DiT weights: {missing[:10]} (n={len(missing)})")
    if not missing:
        mx.eval(model.parameters())
    return {"loaded": len(loaded), "expected": len(expected), "missing": missing, "skipped_shards": skipped_shards}
