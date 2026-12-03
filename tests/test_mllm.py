from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_ming_image_layer.mllm import BailingMoeLLM, Gate, MllmConfig, _video_rope_rows, t_scale_rope_index
from mlx_ming_image_layer.pipeline import build_llm_inputs

MODEL = Path("/Users/vanch/models/Ming-Image-0.2-Design-Layer")
REF = Path(__file__).resolve().parents[1] / "runs" / "ref" / "xmas_full.npz"


def tiny_cfg():
    return MllmConfig(hidden_size=64, intermediate_size=96, moe_intermediate_size=16, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=16,
                      num_experts_per_tok=4, n_group=4, topk_group=2, vocab_size=100, mrope_section=[2, 1, 1])


def test_video_rope_rows_layout():
    r = _video_rope_rows(MllmConfig())
    assert len(r) == 64 and list(r[:4]) == [1, 2, 1, 2] and set(r[24:32]) == {0} and set(r[56:]) == {0}


def test_gate_matches_bruteforce():
    cfg = tiny_cfg()
    g = Gate(cfg)
    g.weight = mx.random.normal((cfg.num_experts, cfg.hidden_size), key=mx.random.key(1))
    g.expert_bias = mx.random.normal((cfg.num_experts,), key=mx.random.key(2)) * 0.1
    x = mx.random.normal((32, cfg.hidden_size), key=mx.random.key(3))
    idx, w = g(x)
    s = 1 / (1 + np.exp(-(np.array(x) @ np.array(g.weight).T)))
    sr = s + np.array(g.expert_bias)
    for n in range(32):
        grp = np.sort(sr[n].reshape(cfg.n_group, -1), -1)[:, -2:].sum(-1)
        keep = np.argsort(-grp)[: cfg.topk_group]
        m = np.full_like(sr[n], -np.inf)
        for k in keep:
            m[k * 4:(k + 1) * 4] = sr[n, k * 4:(k + 1) * 4]
        top = np.argsort(-m)[: cfg.num_experts_per_tok]
        assert set(top) == set(np.array(idx[n]).tolist())
        ww = s[n, np.array(idx[n])]
        np.testing.assert_allclose(np.array(w[n]), ww / ww.sum() * cfg.routed_scaling_factor, rtol=1e-5)


def test_tiny_llm_forward_shapes_and_causality():
    cfg = tiny_cfg()
    m = BailingMoeLLM(cfg)
    L = 10
    x = mx.random.normal((1, L, cfg.hidden_size), key=mx.random.key(0))
    pos = np.broadcast_to(np.arange(L)[None], (3, L)).copy()
    hs = m(x, pos, mx.zeros((1, L, 1), dtype=mx.bool_))
    assert sorted(hs) == list(range(cfg.num_hidden_layers + 1)) and hs[3].shape == (1, L, cfg.hidden_size)
    x2 = mx.concatenate([x[:, :-1], x[:, -1:] + 1], axis=1)
    hs2 = m(x2, pos, mx.zeros((1, L, 1), dtype=mx.bool_))
    assert float(mx.abs(hs2[3][:, :-1] - hs[3][:, :-1]).max()) < 1e-5  # causal


@pytest.mark.skipif(not REF.exists(), reason="reference dump not present")
def test_positions_and_query_tokens_match_upstream():
    R = np.load(REF)
    cfg = MllmConfig.from_model_dir(MODEL)
    ids, gen_mask, labels_neg, grid = build_llm_inputs(cfg, R["input_ids"][0], R["image_grid_thw"])
    assert np.array_equal(ids, R["full_input_ids"][0])
    assert np.array_equal(gen_mask, R["gen_mask"][0].astype(bool))
    assert np.array_equal(labels_neg, R["labels"][0] < 0)
    assert np.array_equal(grid, R["full_grid"])
    assert np.array_equal(t_scale_rope_index(cfg, ids, grid), R["position_ids"][:, 0])


@pytest.mark.skipif(not REF.exists(), reason="reference dump not present")
def test_processor_matches_upstream():
    from mlx_ming_image_layer.processor import Processor
    R = np.load(REF)
    d = Path("/tmp/ming-image-ref/assets/layer_samples")
    if not d.exists():
        pytest.skip("upstream assets not present")
    out = Processor(MODEL)(d / "christmas_poster_input.png", (d / "christmas_poster_prompt.txt").read_text(), 512)
    assert np.array_equal(out.input_ids, R["input_ids"][0])
    assert np.array_equal(out.pixel_values, R["pixel_values"])
    assert np.array_equal(out.ref_pixels, R["ref_pixels"][0])
