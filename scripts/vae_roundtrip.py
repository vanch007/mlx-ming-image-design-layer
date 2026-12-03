"""RGBA round-trip smoke test for the pure-MLX Ming VAE (no torch).

Builds an RGBA test card (real artwork from the checkpoint's assets/ with a synthetic, structured
alpha mask so the alpha channel carries information), encodes with the upstream layer-decompose
contract (posterior mode, (z - shift) * scaling_factor), decodes, and reports per-channel PSNR.
Also exercises the multi-layer path (decode_layers) and the true temporal (T>1) path.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw

from mlx_ming_image_layer.vae import load_vae


def make_rgba(model_dir: Path, size: int) -> np.ndarray:
    assets = sorted((model_dir / "assets").glob("*.webp"))
    if assets:
        img = Image.open(assets[0]).convert("RGB")
        s = min(img.size)
        img = img.crop((0, 0, s, s)).resize((size, size), Image.BICUBIC)
    else:
        img = Image.new("RGB", (size, size), (200, 120, 40))
    alpha = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(alpha)
    d.ellipse((size * 0.1, size * 0.1, size * 0.7, size * 0.7), fill=255)
    d.rectangle((size * 0.45, size * 0.5, size * 0.95, size * 0.9), fill=160)
    d.text((size * 0.15, size * 0.8), "MLX RGBA", fill=255)
    rgba = np.concatenate([np.asarray(img), np.asarray(alpha)[..., None]], axis=-1)
    return rgba  # (H, W, 4) uint8


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(4.0 / mse)  # signal range [-1, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", default="runs/vae_roundtrip")
    args = ap.parse_args()
    model_dir = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dtype = getattr(mx, args.dtype)

    vae = load_vae(model_dir, dtype=dtype)
    rgba = make_rgba(model_dir, args.size)
    Image.fromarray(rgba, "RGBA").save(out / "input.png")
    x = mx.array(rgba.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None].astype(dtype)  # (1,4,1,H,W)

    t0 = time.time()
    z = vae.encode(x)
    mx.eval(z)
    t_enc = time.time() - t0
    t0 = time.time()
    y = vae.decode(z)
    mx.eval(y)
    t_dec = time.time() - t0

    xin = np.array(x[0, :, 0].astype(mx.float32))
    yout = np.array(y[0, :, 0].astype(mx.float32))
    res = {
        "dtype": args.dtype,
        "size": args.size,
        "latent_shape": list(z.shape),
        "latent_mean": float(z.astype(mx.float32).mean()),
        "latent_std": float(mx.sqrt(z.astype(mx.float32).var())),
        "encode_s": round(t_enc, 3),
        "decode_s": round(t_dec, 3),
        "psnr_rgba_db": round(psnr(xin, yout), 2),
        "psnr_per_channel_db": {c: round(psnr(xin[i], yout[i]), 2) for i, c in enumerate("RGBA")},
        "peak_mem_gib": round(mx.get_peak_memory() / 2**30, 2),
    }
    rec = ((np.clip(yout, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(rec, "RGBA").save(out / "recon.png")

    # multi-layer path: 3 "layers" = the same latent, its alpha-flipped variant and zeros
    layers = mx.stack([z[0, :, 0], -z[0, :, 0], mx.zeros_like(z[0, :, 0])], axis=1)  # (z, 3, h, w)
    dl = vae.decode_layers(layers)
    mx.eval(dl)
    res["decode_layers_shape"] = list(dl.shape)
    res["decode_layers_frame0_matches_single"] = bool(
        mx.allclose(dl[0].astype(mx.float32), y[0, :, 0].astype(mx.float32), atol=1e-4).item()
    )

    # true temporal path (5 frames -> 2 latent frames -> 5 frames), exercises causal caches
    xv = mx.concatenate([x] * 5, axis=2)
    zv = vae.encode(xv)
    yv = vae.decode(zv)
    mx.eval(yv)
    res["video_latent_shape"] = list(zv.shape)
    res["video_out_shape"] = list(yv.shape)
    res["video_frame0_psnr_db"] = round(psnr(xin, np.array(yv[0, :, 0].astype(mx.float32))), 2)
    res["video_last_frame_psnr_db"] = round(psnr(xin, np.array(yv[0, :, -1].astype(mx.float32))), 2)

    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
