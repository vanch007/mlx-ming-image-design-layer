"""DiT parity vs the upstream PyTorch DiffusionTransformer (dev-time only).

Modes
  --mode tiny   random-init, small width (dim 256, 2 heads -> head_dim 128 so RoPE axes are real),
                full forward incl. reference frame, learned padding on both streams, CFG batch of 2.
  --mode real   real checkpoint weights for everything downloaded: embedders, both refiner stacks,
                the first ``--n-layers`` main blocks and the final layer. Truncated model full
                forward + per-block isolated checks (torch block input -> MLX block -> compare).

Both sides run FP32 (``--mlx-dtype bfloat16`` additionally measures the BF16 MLX path).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def cmp(a: np.ndarray, b: np.ndarray) -> dict:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = np.abs(a64 - b64)
    cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_absmax": float(np.abs(a64).max()), "cos": cos}


def torch_sd_to_mlx(model, sd: dict, dtype):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    exp = dict(tree_flatten(model.parameters()))
    items = [(k, mx.array(v.float().numpy()).astype(dtype)) for k, v in sd.items() if k in exp]
    missing = set(exp) - {k for k, _ in items}
    assert not missing, sorted(missing)[:10]
    model.load_weights(items, strict=True)
    mx.eval(model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tiny", "real"], default="tiny")
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref-repo", default="/tmp/ming-image-ref")
    ap.add_argument("--latent", type=int, default=16, help="latent H=W (pixels / 8)")
    ap.add_argument("--frames", type=int, default=3, help="noisy frames (num_layers + 1)")
    ap.add_argument("--cap-len", type=int, default=40, help="cap_feats tokens (256 in the real pipeline)")
    ap.add_argument("--cap2-len", type=int, default=13)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--mlx-dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.path.insert(0, args.ref_repo)

    import torch
    import mlx.core as mx
    from diffusion.transformer import DiffusionTransformer as RefDiT
    from mlx_ming_image_layer.dit import DiTConfig, DiffusionTransformer

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    mdt = getattr(mx, args.mlx_dtype)
    if args.mode == "tiny":
        kw = dict(all_patch_size=[2], all_f_patch_size=[1], in_channels=16, dim=256, n_layers=2, n_refiner_layers=2,
                  n_heads=2, n_kv_heads=2, norm_eps=1e-5, qk_norm=True, cap_feat_dim=64, rope_theta=256.0, t_scale=1000.0,
                  axes_dims=[32, 48, 48], axes_lens=[1024, 512, 512], alignment_padding_mode="learned", multi_frame_output=True)
        ref = RefDiT(**kw).float().eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.copy_(torch.randn_like(p) * 0.05)
            for n, p in ref.named_parameters():
                if n.endswith("norm_q.weight") or n.endswith("norm_k.weight") or "norm" in n:
                    p.copy_(1.0 + 0.1 * torch.randn_like(p))
        sd = ref.state_dict()
        cfg = DiTConfig(**kw)
    else:
        raw = json.loads((Path(args.model) / "transformer" / "config.json").read_text())
        kw = {k: v for k, v in raw.items() if not k.startswith("_")}
        kw.pop("siglip_feat_dim", None)
        kw["n_layers"] = args.n_layers
        ref = RefDiT(**kw).float().eval()
        from safetensors.torch import load_file

        idx = json.loads((Path(args.model) / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
        want = set(ref.state_dict().keys())
        sd = {}
        for shard in sorted({idx[k] for k in want}):
            p = Path(args.model) / "transformer" / shard
            if not p.exists():
                raise SystemExit(f"shard not downloaded yet: {shard}")
            part = load_file(str(p))
            sd.update({k: v for k, v in part.items() if k in want})
            del part
        missing, unexpected = ref.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        cfg = DiTConfig.from_json(Path(args.model) / "transformer" / "config.json")
        cfg.n_layers = args.n_layers

    mine = DiffusionTransformer(cfg)
    torch_sd_to_mlx(mine, sd, mdt)
    del sd

    C, F, H = 16, args.frames, args.latent
    B = 2  # CFG batch: [cond, uncond(zeros)]
    x = rng.standard_normal((B, C, F, H, H)).astype(np.float32)
    x[1] = x[0]
    refl = rng.standard_normal((B, C, 1, H, H)).astype(np.float32)
    refl[1] = refl[0]
    cap = rng.standard_normal((B, args.cap_len, cfg.cap_feat_dim)).astype(np.float32)
    cap2 = rng.standard_normal((B, args.cap2_len, cfg.dim)).astype(np.float32)
    cap[1] = 0
    cap2[1] = 0
    t = np.array([0.3, 0.3], np.float32)

    # capture every block's input/output in the reference
    caps = {}

    def hook(name):
        def fn(mod, inp, out):
            caps[name] = ([a.detach().clone() if torch.is_tensor(a) else a for a in inp], out.detach().clone())
        return fn

    hooks = []
    for n in ("noise_refiner", "context_refiner", "layers"):
        for i, blk in enumerate(getattr(ref, n)):
            hooks.append(blk.register_forward_hook(hook(f"{n}.{i}")))
    t0 = time.time()
    with torch.no_grad():
        out_ref = ref([torch.from_numpy(x[i]) for i in range(B)], torch.from_numpy(t), [torch.from_numpy(cap[i]) for i in range(B)],
                      ref_x=[torch.from_numpy(refl[i]) for i in range(B)], cap_feats_2=[torch.from_numpy(cap2[i]) for i in range(B)],
                      return_dict=False)[0]
    t_ref = time.time() - t0
    out_ref = np.stack([o.float().numpy() for o in out_ref])

    t0 = time.time()
    out_mine = mine(mx.array(x), mx.array(t), mx.array(cap), mx.array(cap2), mx.array(refl))
    mx.eval(out_mine)
    t_mlx = time.time() - t0
    res = {"mode": args.mode, "mlx_dtype": args.mlx_dtype, "latent": H, "frames_noisy": F, "frames_total": F + 1,
           "cap_tokens": args.cap_len + args.cap2_len, "n_layers": cfg.n_layers,
           "torch_cpu_fp32_s": round(t_ref, 2), "mlx_s": round(t_mlx, 2),
           "full_forward": cmp(out_ref, np.array(out_mine.astype(mx.float32)))}
    lay = mine.layout(F + 1, H, H, args.cap_len + args.cap2_len)
    res["padding"] = {"img_tokens": lay.img_len, "img_pad": lay.img_pad, "cap_tokens": lay.cap_len, "cap_pad": lay.cap_pad}

    # isolated per-block parity: same torch input -> MLX block
    _, _, (xc, xs), (cc, cs), adaln, _ = mine.embed_inputs(mx.array(x), mx.array(t), mx.array(cap), mx.array(cap2), mx.array(refl))
    uc, us = mx.concatenate([xc, cc]), mx.concatenate([xs, cs])
    blocks = {}
    for name, (inp, out) in caps.items():
        stack, i = name.split(".")
        blk = getattr(mine, stack)[int(i)]
        xin = mx.array(inp[0].float().numpy()).astype(mdt)
        if stack == "noise_refiner":
            y = blk(xin, xc, xs, adaln)
        elif stack == "context_refiner":
            y = blk(xin, cc, cs)
        else:
            y = blk(xin, uc, us, adaln)
        blocks[name] = cmp(out.float().numpy(), np.array(y.astype(mx.float32)))
    res["blocks"] = blocks
    res["peak_mem_gib"] = round(mx.get_peak_memory() / 2**30, 2)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
