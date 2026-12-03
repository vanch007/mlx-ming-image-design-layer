"""Vision tower + linear_proj parity vs the upstream FP32 dump (scripts/mllm_reference.py)."""
import argparse, json, time
import mlx.core as mx
import numpy as np
from mlx_ming_image_layer.vision import load_image_encoder


def cmp(ref, x):
    a, b = ref.astype(np.float64).ravel(), np.asarray(x, dtype=np.float64).ravel()
    return {"max_abs": float(np.abs(a - b).max()), "ref_absmax": float(np.abs(a).max()),
            "rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)), "cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))}


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
R = np.load(a.ref)
res = {}
for dt in ("float32", "bfloat16"):
    enc = load_image_encoder(a.model, dtype=getattr(mx, dt))
    pv = mx.array(R["pixel_values"])
    mx.eval(enc(pv, R["image_grid_thw"]))
    t0 = time.time()
    emb, raw = enc(pv, R["image_grid_thw"], return_raw=True)
    mx.eval(emb, raw)
    res[dt] = {"vision_out": cmp(R["vision_out"], np.array(raw.astype(mx.float32))),
               "image_embeds": cmp(R["image_embeds"], np.array(emb.astype(mx.float32))),
               "seconds": round(time.time() - t0, 3), "patches": int(R["pixel_values"].shape[0])}
    print(dt, json.dumps(res[dt]), flush=True)
    del enc
open(a.out, "w").write(json.dumps(res, indent=1))
