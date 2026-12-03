"""Connector (Qwen2, bidirectional) + mlp/ heads parity vs transformers/diffusers (dev-time only).

Mirrors upstream exactly: Qwen2ForCausalLM from connector/config.json, ``is_causal = False`` on every
layer, ``attention_mask = torch.ones(B, 1, L, L)``, ``output_hidden_states=True`` -> ``hidden_states[-1]``;
proj_in / proj_out as nn.Linear; proj_directvlm = diffusers RMSNorm(6144, 1e-5) + Linear.
``--layers`` selects checkpoint layers (default: all 28; while downloading use e.g. 22-27).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def cmp(a, b):
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return {"max_abs": float(np.abs(a64 - b64).max()), "mean_abs": float(np.abs(a64 - b64).mean()),
            "ref_absmax": float(np.abs(a64).max()),
            "cos": float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--layers", default="all", help="'all' or 'a-b' checkpoint layer range")
    ap.add_argument("--prompt-len", type=int, default=24)
    ap.add_argument("--mlx-dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from diffusers.models.normalization import RMSNorm
    from safetensors.torch import load_file
    from transformers import Qwen2Config, Qwen2ForCausalLM

    import mlx.core as mx
    from mlx_ming_image_layer.connector import load_connector, load_heads

    md = Path(args.model)
    raw = json.loads((md / "connector" / "config.json").read_text())
    ids = list(range(raw["num_hidden_layers"])) if args.layers == "all" else list(range(int(args.layers.split("-")[0]), int(args.layers.split("-")[1]) + 1))
    cfg = Qwen2Config(**{k: v for k, v in raw.items() if k not in ("architectures", "layer_types", "dtype", "transformers_version")})
    cfg.num_hidden_layers = len(ids)
    cfg.vocab_size = 16  # embeddings unused (inputs_embeds path)
    cfg._attn_implementation = "sdpa"
    ref = Qwen2ForCausalLM(cfg).float().eval()
    for layer in ref.model.layers:
        layer.self_attn.is_causal = False
    index = json.loads((md / "connector" / "model.safetensors.index.json").read_text())["weight_map"]
    sd = {}
    for shard in sorted(set(index.values())):
        p = md / "connector" / shard
        keys = [k for k, f in index.items() if f == shard]
        if not any(k == "model.norm.weight" or any(k.startswith(f"model.layers.{i}.") for i in ids) for k in keys):
            continue
        part = load_file(str(p))
        for k, v in part.items():
            if k == "model.norm.weight":
                sd[k] = v
            for dst, src in enumerate(ids):
                pre = f"model.layers.{src}."
                if k.startswith(pre):
                    sd[f"model.layers.{dst}." + k[len(pre):]] = v
        del part
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    assert all(m.startswith(("model.embed_tokens", "lm_head")) for m in missing), missing[:5]
    heads_sd = load_file(str(md / "mlp" / "model.safetensors"))
    proj_in = torch.nn.Linear(2048, 1536); proj_in.load_state_dict({"weight": heads_sd["proj_in.weight"], "bias": heads_sd["proj_in.bias"]})
    proj_out = torch.nn.Linear(1536, 2560); proj_out.load_state_dict({"weight": heads_sd["proj_out.weight"], "bias": heads_sd["proj_out.bias"]})
    pdv = torch.nn.Sequential(RMSNorm(6144, eps=1e-5), torch.nn.Linear(6144, 3840))
    pdv.load_state_dict({"0.weight": heads_sd["proj_directvlm.0.weight"], "1.weight": heads_sd["proj_directvlm.1.weight"],
                         "1.bias": heads_sd["proj_directvlm.1.bias"]})

    rng = np.random.default_rng(0)
    q = (rng.standard_normal((1, 256, 2048)) * 2).astype(np.float32)
    hs = [(rng.standard_normal((1, args.prompt_len, 2048)) * s).astype(np.float32) for s in (3.0, 6.0, 1.0)]
    t0 = time.time()
    with torch.no_grad():
        e = proj_in(torch.from_numpy(q))
        conn = ref(inputs_embeds=e, attention_mask=torch.ones(1, 1, 256, 256), output_hidden_states=True).hidden_states[-1]
        cap_ref = proj_out(conn).numpy()
        cap2_ref = pdv(torch.from_numpy(np.concatenate(hs, -1))).numpy()
        conn_ref = conn.numpy()
    t_ref = time.time() - t0

    dt = getattr(mx, args.mlx_dtype)
    connector = load_connector(md, dtype=dt, layer_ids=ids)
    heads = load_heads(md, dtype=dt)
    t0 = time.time()
    e_m = heads.proj_in(mx.array(q).astype(dt))
    conn_m = connector(e_m)
    cap_m = heads.proj_out(conn_m)
    cap2_m = heads.cap_feats_2([mx.array(h).astype(dt) for h in hs])
    mx.eval(cap_m, cap2_m)
    t_mlx = time.time() - t0
    f = lambda a: np.array(a.astype(mx.float32))  # noqa: E731
    res = {"layers": f"{ids[0]}-{ids[-1]} ({len(ids)})", "mlx_dtype": args.mlx_dtype, "torch_cpu_fp32_s": round(t_ref, 3),
           "mlx_s": round(t_mlx, 3), "connector_hidden": cmp(conn_ref, f(conn_m)), "cap_feats": cmp(cap_ref, f(cap_m)),
           "cap_feats_2": cmp(cap2_ref, f(cap2_m)), "peak_mem_gib": round(mx.get_peak_memory() / 2**30, 2)}
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
