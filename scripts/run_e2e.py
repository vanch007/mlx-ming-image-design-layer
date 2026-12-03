"""End-to-end pure-MLX layer decomposition CLI (no torch).

  python scripts/run_e2e.py --image in.png --prompt prompt.txt --resolution 512 --seed 42 --out outputs/run1

Optional dev flags: --ref <npz from mllm_reference.py> compares the conditions with upstream FP32;
--noise <npy (F,16,h,w)> injects a torch noise tensor for parity with an upstream run;
--cond-only stops after conditioning.
"""
import argparse, json, time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_ming_image_layer.pipeline import LayerDecomposePipeline, max_rss_gib, save_layers
from mlx_ming_image_layer.processor import parse_num_layers


def cmp(ref, x):
    a, b = ref.astype(np.float64).ravel(), np.asarray(x, dtype=np.float64).ravel()
    return {"max_abs": float(np.abs(a - b).max()), "ref_absmax": float(np.abs(a).max()),
            "rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)), "cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))}


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
ap.add_argument("--image", required=True)
ap.add_argument("--prompt", required=True)
ap.add_argument("--num-layers", type=int, default=None)
ap.add_argument("--resolution", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--cfg", type=float, default=2.0)
ap.add_argument("--expert-bits", type=int, default=None)
ap.add_argument("--dit-bits", type=int, default=None, help="quantize DiT block linears (8 or 4)")
ap.add_argument("--fast", action="store_true", help="DiT fused fast paths + compiled RoPE (opt-in)")
ap.add_argument("--keep-models", action="store_true", help="do not free each stage's models (old behaviour)")
ap.add_argument("--ref", default=None)
ap.add_argument("--noise", default=None)
ap.add_argument("--cond-only", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
prompt = Path(a.prompt).read_text() if Path(a.prompt).is_file() else a.prompt
n_layers = a.num_layers or parse_num_layers(prompt)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
report = {"image": a.image, "num_layers": n_layers, "resolution": a.resolution, "seed": a.seed, "expert_bits": a.expert_bits, "dit_bits": a.dit_bits, "fast": a.fast, "free": not a.keep_models}
if a.fast:
    from mlx_ming_image_layer import dit as _D
    _D.set_fast_paths(True)
    _D.set_compiled_rope(True)
T_START = time.time()
pipe = LayerDecomposePipeline(a.model, expert_bits=a.expert_bits, dit_bits=a.dit_bits, free=not a.keep_models)
t0 = time.time()
cond = pipe.condition(a.image, prompt, a.resolution)
report["condition"] = dict(cond.timings, total_s=round(time.time() - t0, 2), gen_hw=list(cond.gen_hw))
np.savez(out / "conditions.npz", cap_feats=np.array(cond.cap_feats), cap_feats_2=np.array(cond.cap_feats_2), ref_pixels=cond.ref_pixels)
if a.ref:
    R = np.load(a.ref)
    report["cond_parity"] = {"cap_feats": cmp(R["cap_feats"][0], np.array(cond.cap_feats)),
                             "cap_feats_2": cmp(R["cap_feats_2"][0], np.array(cond.cap_feats_2))}
print(json.dumps(report, indent=1), flush=True)
if not a.cond_only:
    steps_t = []
    last = [time.time()]
    def cb(i, *args):
        now = time.time(); steps_t.append(round(now - last[0], 2)); last[0] = now
        print(f"step {i}: {steps_t[-1]}s", flush=True)
    t0 = time.time()
    noise = np.load(a.noise) if a.noise else None
    try:
        imgs, lat = pipe.generate(cond, n_layers, seed=a.seed, steps=a.steps, cfg=a.cfg, noise=noise, callback=cb)
    except TypeError:
        imgs, lat = pipe.generate(cond, n_layers, seed=a.seed, steps=a.steps, cfg=a.cfg, noise=noise)
    report["diffusion"] = {"total_s": round(time.time() - t0, 1), "step_s": steps_t, "peak_gib": pipe.stage_mem["dit"]["peak_gib"]}
    report["stage_mem"] = pipe.stage_mem
    report["process_max_rss_gib"] = round(max_rss_gib(), 2)
    report["total_wall_s"] = round(time.time() - T_START, 1)
    np.save(out / "latents.npy", lat)
    report["outputs"] = [str(p) for p in save_layers(imgs, out)]
(out / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
