"""Pure-MLX Qwen2-1.5B connector (bidirectional) and the ``mlp/`` condition heads.

Upstream (modeling_bailingmm2.get_condition_embeds_for_image_gen):

* query states = LLM last hidden state at the 256 learned query-token positions (16x16 scale)
* ``cap_feats = proj_out( connector( proj_in(query_states) ).hidden_states[-1] )``
  - the connector is ``Qwen2ForCausalLM`` loaded from ``connector/`` with ``is_causal = False`` on
    every layer and an all-ones 4D mask -> full bidirectional attention; ``hidden_states[-1]`` is the
    final-norm output; default position ids 0..L-1; RoPE theta 1e6; GQA 12 q / 2 kv heads.
  - ``embed_tokens`` is never used (inputs_embeds path) and is not loaded.
* ``cap_feats_2 = proj_directvlm( concat(h[5], h[12], h[20]) )`` over the prompt positions, where
  ``h[i]`` are the LLM's ``output_hidden_states`` (h[0] = embeddings, h[20] = final-norm output);
  ``proj_directvlm = RMSNorm(6144, eps=1e-5) -> Linear(6144, 3840)``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass
class ConnectorConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_json(cls, path: str | Path) -> "ConnectorConfig":
        raw = json.loads(Path(path).read_text())
        if raw.get("model_type") != "qwen2":
            raise ValueError(f"unexpected connector model_type {raw.get('model_type')!r}")
        if raw.get("rope_scaling"):
            raise NotImplementedError("rope_scaling not expected for the connector")
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})


class Qwen2Attention(nn.Module):
    def __init__(self, cfg: ConnectorConfig):
        super().__init__()
        d, h, kv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
        self.n_heads, self.n_kv, self.head_dim = h, kv, d // h
        self.q_proj = nn.Linear(d, h * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d, kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d, kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(h * self.head_dim, d, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x):
        b, l, _ = x.shape
        q = self.q_proj(x).reshape(b, l, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, l, self.n_kv, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, l, self.n_kv, -1).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5)  # no mask: bidirectional
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, l, -1))


class Qwen2MLP(nn.Module):
    def __init__(self, cfg: ConnectorConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2Layer(nn.Module):
    def __init__(self, cfg: ConnectorConfig):
        super().__init__()
        self.self_attn = Qwen2Attention(cfg)
        self.mlp = Qwen2MLP(cfg)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2Connector(nn.Module):
    """``model.*`` of the connector checkpoint (no embeddings, no lm_head)."""

    def __init__(self, cfg: ConnectorConfig | None = None):
        super().__init__()
        self.cfg = cfg or ConnectorConfig()
        self.layers = [Qwen2Layer(self.cfg) for _ in range(self.cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ConditionHeads(nn.Module):
    """The ``mlp/`` checkpoint: learned query tokens + projections around the connector + direct-VLM head."""

    def __init__(self, llm_hidden: int = 2048, connector_hidden: int = 1536, cap_feat_dim: int = 2560,
                 dit_dim: int = 3840, n_directvlm_layers: int = 3, n_query: int = 256):
        super().__init__()
        self.query_tokens = mx.zeros((n_query, llm_hidden))
        self.proj_in = nn.Linear(llm_hidden, connector_hidden, bias=True)
        self.proj_out = nn.Linear(connector_hidden, cap_feat_dim, bias=True)
        d = llm_hidden * n_directvlm_layers
        self.proj_directvlm = [nn.RMSNorm(d, eps=1e-5), nn.Linear(d, dit_dim, bias=True)]

    def cap_feats(self, query_states: mx.array, connector: Qwen2Connector) -> mx.array:
        """query_states: (B, 256, 2048) LLM last hidden at query positions -> (B, 256, 2560)."""
        return self.proj_out(connector(self.proj_in(query_states)))

    def cap_feats_2(self, hidden_layers: list[mx.array]) -> mx.array:
        """hidden_layers: [h5, h12, h20] each (B, L, 2048) over prompt positions -> (B, L, 3840)."""
        x = mx.concatenate(hidden_layers, axis=-1)
        return self.proj_directvlm[1](self.proj_directvlm[0](x))


# ---------------------------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------------------------


def load_connector(model_dir: str | Path, dtype=mx.float32, layer_ids: list[int] | None = None) -> Qwen2Connector:
    """Load ``connector/`` (FP32 on disk) -> ``dtype`` (default FP32: BF16 drifts to cos 0.9915 over 28
    layers, see PORTING_PLAN 8c; FP32 costs ~6 GB and ~0.2 s). ``layer_ids`` builds a truncated stack from
    the given checkpoint layers (in order) — used by parity tests while shards are downloading."""
    d = Path(model_dir) / "connector"
    cfg = ConnectorConfig.from_json(d / "config.json")
    ids = list(range(cfg.num_hidden_layers)) if layer_ids is None else list(layer_ids)
    cfg.num_hidden_layers = len(ids)
    model = Qwen2Connector(cfg)
    remap = {f"model.layers.{src}.": f"layers.{dst}." for dst, src in enumerate(ids)}
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    needed = {k for k in index if k == "model.norm.weight" or any(k.startswith(p) for p in remap)}
    expected = dict(tree_flatten(model.parameters()))
    loaded = []
    for shard in sorted({index[k] for k in needed}):
        sd = mx.load(str(d / shard))
        batch = []
        for k in needed:
            if k not in sd:
                continue
            if k == "model.norm.weight":
                nk = "norm.weight"
            else:
                p = next(p for p in remap if k.startswith(p))
                nk = remap[p] + k[len(p):]
            if sd[k].shape != expected[nk].shape:
                raise ValueError(f"shape mismatch {k}")
            batch.append((nk, sd[k].astype(dtype)))
        model.load_weights(batch, strict=False)
        mx.eval([v for _, v in batch])  # don't materialise the lazy random init of other layers
        loaded += [k for k, _ in batch]
        del sd
    missing = set(expected) - set(loaded)
    if missing:
        raise ValueError(f"missing connector weights: {sorted(missing)[:10]}")
    return model


def load_heads(model_dir: str | Path, dtype=mx.bfloat16) -> ConditionHeads:
    sd = mx.load(str(Path(model_dir) / "mlp" / "model.safetensors"))
    heads = ConditionHeads()
    mapping = {"query_tokens_dict.16x16": "query_tokens"}
    items = [(mapping.get(k, k), v.astype(dtype)) for k, v in sd.items() if not k.startswith("mlp.")]
    heads.load_weights(items, strict=True)
    mx.eval(heads.parameters())
    return heads
