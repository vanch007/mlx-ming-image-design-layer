import numpy as np
import mlx.core as mx
from pathlib import Path
import pytest

from mlx_ming_image_layer.connector import ConditionHeads, ConnectorConfig, Qwen2Connector, load_heads

MODEL = Path("/Users/vanch/models/Ming-Image-0.2-Design-Layer")


def test_connector_shapes_and_bidirectional():
    cfg = ConnectorConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    m = Qwen2Connector(cfg)
    x = mx.random.normal((1, 10, 64), key=mx.random.key(0))
    y = m(x)
    assert y.shape == (1, 10, 64)
    # bidirectional: changing the last token changes the first token's output
    x2 = mx.concatenate([x[:, :-1], x[:, -1:] + 1.0], axis=1)
    assert float(mx.abs(m(x2)[:, 0] - y[:, 0]).max()) > 1e-4


def test_heads_shapes():
    h = ConditionHeads()
    q = mx.zeros((1, 256, 2048))
    assert h.proj_in(q).shape == (1, 256, 1536)
    assert h.cap_feats_2([mx.zeros((1, 7, 2048))] * 3).shape == (1, 7, 3840)


@pytest.mark.skipif(not (MODEL / "mlp" / "model.safetensors").exists(), reason="weights not present")
def test_load_heads_real():
    h = load_heads(MODEL)
    assert h.query_tokens.dtype == mx.bfloat16 and h.query_tokens.shape == (256, 2048)
