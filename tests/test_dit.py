import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_ming_image_layer.dit import DiffusionTransformer, DiTConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("MING_LAYER_MODEL", "/Users/vanch/models/Ming-Image-0.2-Design-Layer"))
HAS_TORCH_REF = importlib.util.find_spec("torch") is not None and Path("/tmp/ming-image-ref/diffusion/transformer.py").exists()
TINY = dict(dim=256, n_layers=2, n_heads=2, n_kv_heads=2, cap_feat_dim=64, axes_lens=[1024, 512, 512])


def test_tiny_forward_shapes_and_ref_frame():
    m = DiffusionTransformer(DiTConfig(**TINY))
    x = mx.random.normal((2, 16, 3, 10, 10))
    ref = mx.random.normal((2, 16, 1, 10, 10))
    out = m(x, mx.array([0.1, 0.1]), mx.random.normal((2, 7, 64)), mx.random.normal((2, 5, 256)), ref)
    assert out.shape == (2, 16, 4, 10, 10)  # noisy frames + reference frame


def test_learned_padding_layout_and_positions():
    m = DiffusionTransformer(DiTConfig(**TINY))
    lay = m.layout(F=4, H=10, W=10, cap_len=53)
    assert (lay.img_len, lay.img_pad, lay.cap_pad) == (100, 28, 11)
    img_ids, cap_ids = m.position_ids(lay)
    assert cap_ids[0].tolist() == [1, 0, 0] and cap_ids[-1].tolist() == [64, 0, 0]
    assert img_ids[0].tolist() == [65, 0, 0]  # t starts after the 32-aligned caption
    assert img_ids[25].tolist() == [66, 0, 0]  # next frame -> next t
    assert (img_ids[100:] == 0).all()  # image pad tokens -> RoPE id (0,0,0)


def test_pad_tokens_change_output():
    m = DiffusionTransformer(DiTConfig(**TINY))
    args = (mx.random.normal((1, 16, 2, 6, 6)), mx.array([0.5]), mx.random.normal((1, 7, 64)), None, None)
    a = m(*args)
    m.cap_pad_token = mx.ones_like(m.cap_pad_token)
    b = m(*args)
    assert not mx.allclose(a, b)  # learned pads are attended to, not masked


@pytest.mark.skipif(not HAS_TORCH_REF, reason="parity extra / reference checkout missing")
def test_tiny_parity_vs_upstream(tmp_path):
    out = tmp_path / "d.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/dit_parity.py"), "--mode", "tiny", "--latent", "10", "--frames", "2",
                        "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    assert res["padding"]["img_pad"] > 0 and res["padding"]["cap_pad"] > 0
    assert res["full_forward"]["max_abs"] < 1e-3
    assert all(v["max_abs"] < 1e-3 for v in res["blocks"].values())


@pytest.mark.skipif(not (MODEL / "transformer/diffusion_pytorch_model-00002-of-00009.safetensors").exists(), reason="DiT shards missing")
def test_loader_streams_and_reports_missing():
    from mlx_ming_image_layer.dit import load_dit

    m, rep = load_dit(MODEL, n_layers=2, allow_missing=True)
    assert rep["loaded"] == rep["expected"] and not rep["missing"]
    assert m.layers[0].attention.to_q.weight.dtype == mx.bfloat16


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fast_paths_match_eager(dtype):
    from mlx_ming_image_layer import dit as D
    mx.random.seed(3)
    m = DiffusionTransformer(DiTConfig(**TINY))
    m.set_dtype(dtype)
    inp = (mx.random.normal((2, 16, 3, 10, 10)).astype(dtype), mx.array([0.3, 0.3]),
           mx.random.normal((2, 7, 64)).astype(dtype), mx.random.normal((2, 5, 256)).astype(dtype),
           mx.random.normal((2, 16, 1, 10, 10)).astype(dtype))
    try:
        D.set_fast_paths(False); a = np.array(m(*inp).astype(mx.float32))
        D.set_fast_paths(True); b = np.array(m(*inp).astype(mx.float32))
    finally:
        D.set_fast_paths(False)
    tol = 1e-5 if dtype == mx.float32 else 3e-2
    assert np.abs(a - b).max() / np.abs(a).max() < tol


def test_quantize_dit_targets_block_linears():
    from mlx_ming_image_layer import dit as D
    import mlx.nn as nn
    m = DiffusionTransformer(DiTConfig(**TINY))
    D.quantize_dit(m, bits=8)
    assert isinstance(m.layers[0].attention.to_q, nn.QuantizedLinear)
    assert isinstance(m.layers[0].feed_forward.w1, nn.QuantizedLinear)  # w2 in=682 here (not %64); 10240 on real weights
    assert type(m.all_x_embedder["2-1"]) is nn.Linear
    assert type(m.cap_embedder[1]) is nn.Linear
