"""MLX vs upstream PyTorch parity for the Ming RGBA VAE (dev-time only; needs the [parity] extra).

The reference is the upstream ``diffusion/autoencoder_kl_qwenimage.py`` from
github.com/inclusionAI/Ming-Image, imported from a local checkout (``--ref-repo``); nothing from
it is vendored into this package. Both sides load the same BF16 checkpoint and run in float32.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np


def load_ref_vae(ref_repo: Path, model_dir: Path):
    import torch

    spec = importlib.util.spec_from_file_location("ming_ref_vae", ref_repo / "diffusion" / "autoencoder_kl_qwenimage.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ming_ref_vae"] = mod
    spec.loader.exec_module(mod)
    vae = mod.AutoencoderKLQwenImage.from_pretrained(str(model_dir), subfolder="vae", torch_dtype=torch.float32)
    return vae.eval()


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    mse = float(np.mean((a64 - b64) ** 2))
    rng = float(max(np.abs(a64).max(), 1e-12))
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    return {
        "max_abs": float(np.abs(a64 - b64).max()),
        "mean_abs": float(np.abs(a64 - b64).mean()),
        "cos": cos,
        "psnr_db": float("inf") if mse == 0 else 10 * math.log10((2 * rng) ** 2 / mse),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref-repo", default="/tmp/ming-image-ref")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--frames", type=int, default=1, help="1 (image) or 1+4k (temporal path)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--out", default="runs/vae_parity.json")
    args = ap.parse_args()

    import torch
    import mlx.core as mx

    from mlx_ming_image_layer.vae import load_vae

    rng = np.random.default_rng(0)
    # smooth-ish RGBA input in [-1, 1]
    base = rng.standard_normal((1, 4, args.frames, args.size // 8, args.size // 8)).astype(np.float32)
    x = np.repeat(np.repeat(base, 8, axis=3), 8, axis=4)
    x = np.tanh(x + 0.1 * rng.standard_normal(x.shape).astype(np.float32))

    ref = load_ref_vae(Path(args.ref_repo), Path(args.model)).to(args.device)
    scaling = float(ref.config.scaling_factor)
    shift = float(ref.config.shift_factor)
    with torch.no_grad():
        xt = torch.from_numpy(x).to(args.device)
        mode = ref.encode(xt).latent_dist.mode()
        z_ref = ((mode - shift) * scaling).float().cpu().numpy()
        y_ref = ref.decode(torch.from_numpy(z_ref).to(args.device) / scaling + shift).sample.float().cpu().numpy()

    vae = load_vae(args.model, dtype=mx.float32)
    z_mlx = np.array(vae.encode(mx.array(x)))
    y_mlx = np.array(vae.decode(mx.array(z_ref)))  # decode the *same* latents for an isolated decoder check

    res = {
        "size": args.size,
        "frames": args.frames,
        "device": args.device,
        "latent_shape": list(z_ref.shape),
        "encode_latents": stats(z_ref, z_mlx),
        "decode_pixels": stats(y_ref, y_mlx),
        "decode_alpha_only": stats(y_ref[:, 3], y_mlx[:, 3]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
