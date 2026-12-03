import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_ming_image_layer.vae import AutoencoderKLQwenImageRGBA, VAEConfig, load_vae

MODEL_DIR = Path(os.environ.get("MING_LAYER_MODEL", "/Users/vanch/models/Ming-Image-0.2-Design-Layer"))
HAS_VAE = (MODEL_DIR / "vae" / "diffusion_pytorch_model.safetensors").exists()


def test_random_init_shapes_image_and_video():
    vae = AutoencoderKLQwenImageRGBA(VAEConfig())
    x = mx.random.uniform(-1, 1, (1, 4, 5, 32, 32))
    z = vae.encode(x)
    assert z.shape == (1, 16, 2, 4, 4)  # causal: 1 + 4 frames -> 2 latent frames, /8 spatial
    y = vae.decode(z)
    assert y.shape == (1, 4, 5, 32, 32)  # 1 + 4 frames back
    assert float(mx.abs(y).max()) <= 1.0


def test_decode_layers_matches_per_frame_decode():
    vae = AutoencoderKLQwenImageRGBA(VAEConfig())
    z = mx.random.normal((16, 3, 4, 4))
    out = vae.decode_layers(z)
    assert out.shape == (3, 4, 32, 32)
    single = vae.decode(z[:, 1:2][None])[0, :, 0]
    assert mx.allclose(out[1], single, atol=1e-5)


@pytest.mark.skipif(not HAS_VAE, reason="VAE weights not downloaded")
def test_real_weights_rgba_roundtrip_opaque():
    vae = load_vae(MODEL_DIR, dtype=mx.float32)
    rng = np.random.default_rng(0)
    base = rng.uniform(-0.8, 0.8, (1, 3, 1, 8, 8)).astype(np.float32)
    rgb = np.repeat(np.repeat(base, 16, axis=3), 16, axis=4)  # smooth blocks
    alpha = np.ones((1, 1, 1, 128, 128), np.float32)  # fully opaque
    x = mx.array(np.concatenate([rgb, alpha], axis=1))
    y = np.array(vae.decode(vae.encode(x)))
    mse = float(np.mean((y - np.array(x)) ** 2))
    psnr = 10 * np.log10(4.0 / mse)
    assert psnr > 28.0, psnr
