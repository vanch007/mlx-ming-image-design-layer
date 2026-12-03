"""DiT speed / quality variants: bf16 baseline, compiled RoPE, 8-bit and 4-bit block linears.
Per-step = one CFG-batched DiT forward (B=2). Quality = cos / rel-L2 of the variant's output vs the
bf16 baseline output on the same inputs (one forward at t=0.5); with an "fp32" variant listed first,
also cos / rel-L2 vs the FP32 DiT output."""
import argparse, gc, json, time
import mlx.core as mx
import numpy as np
from mlx_ming_image_layer import dit as D

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
ap.add_argument("--px", type=int, nargs="+", default=[512])
ap.add_argument("--frames", type=int, default=4, help="noisy frames (+1 ref)")
ap.add_argument("--variants", default="bf16,rope_compiled,q8,q4")
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def inputs(px):
    hw = 2 * (px // 16)
    k = mx.random.split(mx.random.key(0), 4)
    x = mx.random.normal((2, 16, a.frames, hw, hw), key=k[0]).astype(mx.bfloat16)
    ref = mx.random.normal((2, 16, 1, hw, hw), key=k[1]).astype(mx.bfloat16)
    cf = mx.random.normal((2, 256, 2560), key=k[2]).astype(mx.bfloat16)
    cf2 = mx.random.normal((2, 40, 3840), key=k[3]).astype(mx.bfloat16)
    return x, mx.array([0.5, 0.5]), cf, cf2, ref


res = {}
base_out = {}
fp32_out = {}
for v in a.variants.split(","):
    D.set_compiled_rope(v == "rope_compiled")
    D.set_fast_paths(v.startswith("fast"))
    m, _ = D.load_dit(a.model, dtype=mx.float32 if v == "fp32" else mx.bfloat16)
    qb = v.split("_")[-1]
    if qb in ("q8", "q4"):
        D.quantize_dit(m, bits=int(qb[1:]))
        mx.eval(m.parameters())
    wgib = mx.get_active_memory() / 2**30
    for px in a.px:
        inp = inputs(px)
        mx.reset_peak_memory()
        y = m(*inp); mx.eval(y)  # warm-up
        ts = []
        for _ in range(a.runs):
            t0 = time.time(); y = m(*inp); mx.eval(y); ts.append(time.time() - t0)
        yf = np.array(y.astype(mx.float32))
        r = {"s_per_step": round(min(ts), 2), "all_s": [round(t, 2) for t in ts], "peak_gib": round(mx.get_peak_memory() / 2**30, 1),
             "weights_gib": round(wgib, 1)}
        if v == "fp32":
            fp32_out[px] = yf
        elif px in fp32_out:
            b = fp32_out[px].ravel().astype(np.float64); c = yf.ravel().astype(np.float64)
            r["cos_vs_fp32"] = float(b @ c / np.linalg.norm(b) / np.linalg.norm(c))
            r["rel_l2_vs_fp32"] = float(np.linalg.norm(b - c) / np.linalg.norm(b))
        if v == "bf16":
            base_out[px] = yf
        elif px in base_out:
            b = base_out[px].ravel().astype(np.float64); c = yf.ravel().astype(np.float64)
            r["cos_vs_bf16"] = float(b @ c / np.linalg.norm(b) / np.linalg.norm(c))
            r["rel_l2_vs_bf16"] = float(np.linalg.norm(b - c) / np.linalg.norm(b))
        res[f"{v}@{px}"] = r
        print(v, px, json.dumps(r), flush=True)
    del m; gc.collect(); mx.clear_cache()
open(a.out, "w").write(json.dumps(res, indent=1))
