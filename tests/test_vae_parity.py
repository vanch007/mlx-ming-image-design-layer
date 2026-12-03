"""Optional parity test vs the upstream PyTorch VAE (runs only with the [parity] extra + a reference checkout)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REF = Path(os.environ.get("MING_REF_REPO", "/tmp/ming-image-ref"))
MODEL = Path(os.environ.get("MING_LAYER_MODEL", "/Users/vanch/models/Ming-Image-0.2-Design-Layer"))
ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or not (REF / "diffusion" / "autoencoder_kl_qwenimage.py").exists()
    or not (MODEL / "vae" / "diffusion_pytorch_model.safetensors").exists(),
    reason="parity extra, reference checkout or weights missing",
)


@pytest.mark.parametrize("size,frames", [(128, 1), (64, 5)])
def test_vae_matches_upstream_fp32(tmp_path, size, frames):
    out = tmp_path / "p.json"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "vae_parity.py"), "--size", str(size), "--frames", str(frames),
         "--ref-repo", str(REF), "--model", str(MODEL), "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    assert res["encode_latents"]["max_abs"] < 1e-3
    assert res["decode_pixels"]["max_abs"] < 1e-3
    assert res["decode_pixels"]["cos"] > 0.99999
