import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_ming_image_layer.sampling import denoise, initial_noise, latent_hw
from mlx_ming_image_layer.scheduler import flow_match_schedule

ROOT = Path(__file__).resolve().parents[1]
# diffusers 0.36 FlowMatchEulerDiscreteScheduler as configured by upstream (identical for 512/1024/2048)
REF_SIGMAS = [1.0, 0.98361, 0.96429, 0.94118, 0.91304, 0.87805, 0.83333, 0.77419, 0.69231, 0.57143, 0.375, 0.0, 0.0]


def test_schedule_matches_reference_values():
    s = flow_match_schedule(12, shift=6.0)
    assert np.allclose(s.sigmas, REF_SIGMAS, atol=1e-5)
    assert s.timesteps[0] == 1000.0 and s.timesteps[-1] == 0.0
    assert np.allclose(s.dit_timesteps, (1000 - s.timesteps) / 1000)


def test_noise_is_seeded_and_shaped():
    a = initial_noise(4, 16, 8, 8, seed=42)
    b = initial_noise(4, 16, 8, 8, seed=42)
    assert a.shape == (16, 4, 8, 8) and mx.array_equal(a, b)
    assert latent_hw(512, 768) == (64, 96)


def test_cfg_uses_zeroed_negatives_and_skips_ref_frames():
    seen = []

    def fn(x, t, c1, c2, ref):
        seen.append((float(mx.abs(c1).sum()), float(mx.abs(c2).sum()), x.shape, ref.shape))
        return mx.concatenate([x, ref], axis=2) * 0 + c1.mean(axis=(1, 2)).reshape(-1, 1, 1, 1, 1)

    lat = mx.zeros((16, 3, 4, 4))
    out = denoise(fn, lat, flow_match_schedule(12), mx.ones((5, 2560)), mx.ones((2, 3840)),
                  mx.zeros((16, 1, 4, 4)), guidance_scale=2.0, model_dtype=mx.float32, batch_cfg=False)
    assert out.shape == (16, 3, 4, 4)
    assert len(seen) == 22  # 11 non-zero-dt steps x (cond, uncond)
    assert seen[1][0] == 0.0 and seen[1][1] == 0.0  # negative branch has zeroed conditions
    # pos=1, neg=0 -> pred = 1 + 2*(1-0) = 3; noise_pred = -3; integrated over sigma 1 -> 0 gives +3
    assert np.allclose(np.array(out), 3.0, atol=1e-5)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None or not Path("/tmp/ming-image-ref/diffusion/pipeline.py").exists(),
                    reason="parity extra / reference checkout missing")
def test_loop_matches_upstream_pipeline(tmp_path):
    out = tmp_path / "s.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "sampling_parity.py"), "--size", "128", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    assert res["sigmas_max_abs"] < 1e-6
    for k in ("batched_cfg", "sequential_cfg", "keep_zero_dt_step"):
        assert res[k]["max_abs"] < 1e-4
