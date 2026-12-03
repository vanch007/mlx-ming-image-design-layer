"""Layer-wise parity of the MLX BailingMoe MLLM vs the upstream FP32 dump (scripts/mllm_reference.py).

* positions: MLX ``t_scale_rope_index`` vs upstream ``get_t_scale_rope_index``
* embeddings: word embeddings + image-embed scatter vs upstream hidden_states[0]
* FP32, layer-streamed: each layer isolated (reference input -> compare reference output) and chained
* routing: top-8 expert-set agreement per MoE layer (isolated FP32)
* BF16 (and optionally 8-bit experts) full model: h5 / h12 / h20 vs reference
No torch needed here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_ming_image_layer.mllm import (BailingMoeLLM, DecoderLayer, MllmConfig, _ShardReader, load_layer_weights,
                                       load_mllm, rope_cos_sin, t_scale_rope_index)


def cmp(ref, x):
    a, b = ref.astype(np.float64).ravel(), np.asarray(x, dtype=np.float64).ravel()
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_absmax": float(np.abs(a).max()),
            "rel_l2": float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-30)),
            "cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))}


def f32(x):
    return np.array(x.astype(mx.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--skip-fp32", action="store_true")
    ap.add_argument("--full-dtypes", default="bfloat16,bfloat16+q8")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R = np.load(args.ref)
    cfg = MllmConfig.from_model_dir(args.model)
    res: dict = {}
    ids = R["full_input_ids"][0]
    L = len(ids)
    pos = t_scale_rope_index(cfg, ids, R["full_grid"])
    res["positions_exact"] = bool(np.array_equal(pos, R["position_ids"][:, 0]))
    image_mask_np = ids == cfg.image_patch_token
    image_mask = mx.array(image_mask_np)[None, :, None]
    reader = _ShardReader(args.model)

    # embeddings
    wte = reader.get("model.model.word_embeddings.weight").astype(mx.float32)
    emb = np.array(wte[mx.array(np.clip(ids, 0, cfg.vocab_size - 1))])
    from mlx_ming_image_layer.connector import load_heads
    heads = load_heads(args.model, dtype=mx.float32)
    emb_img = np.concatenate([R["image_embeds"], np.array(heads.query_tokens)], axis=0)
    emb[image_mask_np] = emb_img
    res["embeddings"] = cmp(R["hidden_0"][0], emb)
    del wte
    print("positions exact:", res["positions_exact"], "emb:", res["embeddings"]["max_abs"], flush=True)

    cos, sin = (mx.array(a) for a in rope_cos_sin(cfg, pos))
    nl = cfg.num_hidden_layers
    norm_w = reader.get("model.model.norm.weight").astype(mx.float32)

    def final_norm(h):
        hf = h.astype(mx.float32)
        return norm_w * (hf * mx.rsqrt(mx.mean(hf * hf, -1, keepdims=True) + cfg.rms_norm_eps))

    if not args.skip_fp32:
        res["fp32_isolated"], res["fp32_chained"], res["routing_agreement"] = {}, {}, {}
        h_chain = mx.array(R["hidden_0"])
        for i in range(nl):
            t0 = time.time()
            layer = DecoderLayer(cfg, i)
            load_layer_weights(layer, reader, i, dtype=mx.float32)
            x_ref = mx.array(R[f"hidden_{i}"])
            y = layer(x_ref, cos, sin, image_mask)
            h_chain = layer(h_chain, cos, sin, image_mask)
            if i == nl - 1:
                y, h_chain = final_norm(y), final_norm(h_chain)
            mx.eval(y, h_chain)
            ref_out = R[f"hidden_{i + 1}"][0]
            res["fp32_isolated"][i] = cmp(ref_out, f32(y)[0])
            res["fp32_chained"][i] = cmp(ref_out, f32(h_chain)[0])
            if layer.is_moe and f"topk_idx_{i}" in R:
                hn = layer.post_attention_layernorm(x_ref + layer.attention(layer.input_layernorm(x_ref), cos, sin))
                idx, _ = layer.mlp.route(hn, image_mask)
                a = np.sort(np.array(idx), -1)
                b = np.sort(R[f"topk_idx_{i}"].reshape(-1, cfg.num_experts_per_tok), -1)
                res["routing_agreement"][i] = float((a == b).all(-1).mean())
            print(f"fp32 layer {i}: iso max {res['fp32_isolated'][i]['max_abs']:.3g} rel {res['fp32_isolated'][i]['rel_l2']:.2e} "
                  f"chain rel {res['fp32_chained'][i]['rel_l2']:.2e} route {res['routing_agreement'].get(i, '-')} "
                  f"{time.time() - t0:.1f}s", flush=True)
            del layer
            mx.clear_cache()

    for spec in [s for s in args.full_dtypes.split(",") if s]:
        dt, _, q = spec.partition("+")
        bits = int(q[1:]) if q else None
        mx.reset_peak_memory()
        t0 = time.time()
        model = load_mllm(args.model, dtype=getattr(mx, dt), expert_bits=bits)
        t_load = time.time() - t0
        x = mx.array(R["hidden_0"]).astype(getattr(mx, dt))
        model(x, pos, image_mask, keep=(5, 12, 20))  # warm-up
        mx.eval(model(x, pos, image_mask, keep=(5,))[5])
        t0 = time.time()
        hs = model(x, pos, image_mask, keep=(5, 12, 20))
        mx.eval(hs)
        t_fwd = time.time() - t0
        r = {j: cmp(R[f"hidden_{j}"][0], f32(hs[j])[0]) for j in (5, 12, 20)}
        r.update(load_s=round(t_load, 1), forward_s=round(t_fwd, 2), tokens=L,
                 peak_gib=round(mx.get_peak_memory() / 2**30, 2), active_gib=round(mx.get_active_memory() / 2**30, 2))
        res[f"full_{spec}"] = r
        print(spec, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 6) for kk, vv in v.items()}) for k, v in r.items()}), flush=True)
        del model, hs
        mx.clear_cache()

    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
