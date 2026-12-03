"""BF16 full-DiT speed/memory per denoise step (CFG batch 2, ref frame). Random inputs."""
import json, sys, time
import mlx.core as mx
from mlx_ming_image_layer.dit import load_dit

m, _ = load_dit("/Users/vanch/models/Ming-Image-0.2-Design-Layer", dtype=mx.bfloat16)
base = mx.get_active_memory()
res = []
for px in [int(a) for a in sys.argv[1:] if a.isdigit()] or [512]:
    hw, F = 2 * (px // 16), 4
    k = mx.random.key(0)
    x = mx.random.normal((2, 16, F, hw, hw), key=k).astype(mx.bfloat16)
    ref = mx.random.normal((2, 16, 1, hw, hw), key=k).astype(mx.bfloat16)
    cf = mx.random.normal((2, 256, 2560), key=k).astype(mx.bfloat16)
    cf2 = mx.random.normal((2, 40, 3840), key=k).astype(mx.bfloat16)
    t = mx.array([0.5, 0.5])
    mx.reset_peak_memory()
    if len(sys.argv) < 3 or sys.argv[-1] != "--once": mx.eval(m(x, t, cf, cf2, ref))
    ts = []
    for _ in range(1 if sys.argv[-1] == "--once" else 2):
        s = time.time(); mx.eval(m(x, t, cf, cf2, ref)); ts.append(time.time() - s)
    r = {"px": px, "frames": f"{F}+1ref", "s_per_step": round(min(ts), 2), "est_11_steps_s": round(11 * min(ts)),
         "peak_gib": round(mx.get_peak_memory() / 2**30, 1), "weights_gib": round(base / 2**30, 1)}
    print(json.dumps(r), flush=True); res.append(r)
