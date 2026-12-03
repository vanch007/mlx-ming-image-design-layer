"""Scheduler + denoising-loop parity vs the upstream ImageGenerationPipeline (dev-time only).

Runs the real upstream pipeline ``__call__`` (real upstream RGBA VAE for the reference encode,
injected noise, ``output_type='latent'``) with a deterministic stub transformer, and the MLX
``denoise`` loop with the MLX twin of that stub, feeding the identical noise / condition tensors.
This isolates: schedule, timestep normalisation, frame stacking, reference-frame plumbing, CFG
combination with zeroed negatives, sign flip, Euler update, frame slicing.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref-repo", default="/tmp/ming-image-ref")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--out", default="runs/sampling_parity.json")
    args = ap.parse_args()
    sys.path.insert(0, args.ref_repo)

    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusion.pipeline import ImageGenerationPipeline

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from vae_parity import load_ref_vae

    import mlx.core as mx
    from mlx_ming_image_layer.sampling import denoise, latent_hw
    from mlx_ming_image_layer.scheduler import load_schedule
    from mlx_ming_image_layer.vae import load_vae

    F = args.layers + 1
    h, w = latent_hw(args.size, args.size)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((F, 16, h, w)).astype(np.float32)  # what torch randn would give, injected
    cap = (0.5 * rng.standard_normal((1, 256, 2560))).astype(np.float32)
    cap2 = (0.5 * rng.standard_normal((1, 19, 3840))).astype(np.float32)
    pix = np.tanh(rng.standard_normal((1, 4, args.size, args.size))).astype(np.float32)

    class StubDiT(torch.nn.Module):
        in_channels = 16

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(multi_frame_output=True)

        @property
        def dtype(self):
            return torch.float32

        def forward(self, x, t, cap_feats, ref_hidden_states=None, return_dict=False, encoder_hidden_states_2=None):
            outs = []
            for i in range(len(x)):
                xi = torch.cat([x[i], ref_hidden_states[i]], dim=1).float()
                c1 = cap_feats[i].float().mean()
                c2 = encoder_hidden_states_2[i].float().mean()
                m = xi.mean(dim=1, keepdim=True)
                outs.append(torch.tanh(0.7 * xi + 0.2 * m) * (1 + t[i].float()) + c1 - 0.5 * c2)
            return (outs,)

    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    sched.config["use_dynamic_shifting"] = True  # as upstream generator.py does
    ref_vae = load_ref_vae(Path(args.ref_repo), Path(args.model))
    ref_vae.input_channels = 4  # set by upstream generator.py
    pipe = ImageGenerationPipeline(scheduler=sched, vae=ref_vae, text_encoder=None, tokenizer=None, transformer=StubDiT())
    with torch.no_grad():
        out = pipe(
            prompt_embeds=[torch.from_numpy(cap[0])],
            negative_prompt_embeds=[torch.from_numpy(cap[0]) * 0],
            prompt_embeds_2=[torch.from_numpy(cap2[0])],
            negative_prompt_embeds_2=[torch.from_numpy(cap2[0]) * 0],
            guidance_scale=args.cfg,
            num_inference_steps=args.steps,
            height=args.size,
            width=args.size,
            latents=torch.from_numpy(noise),
            ref_hidden_states=torch.from_numpy(pix),
            sample_mode="argmax",
            num_frames_per_prompt=F,
            output_type="latent",
            device="cpu",
        ).images  # (F, C, h, w)
    ref_lat = out.float().numpy()
    ref_t = sched.timesteps.numpy()
    ref_s = sched.sigmas.numpy()

    sch = load_schedule(args.model, args.steps)
    vae = load_vae(args.model, dtype=mx.float32)
    ref_latent_mlx = vae.encode(mx.array(pix)[:, :, None])[0]  # (C, 1, h, w)

    def stub_mlx(x, t, c1, c2, ref):
        xi = mx.concatenate([x, ref], axis=2).astype(mx.float32)
        m = xi.mean(axis=2, keepdims=True)
        c1m = c1.astype(mx.float32).mean(axis=(1, 2)).reshape(-1, 1, 1, 1, 1)
        c2m = c2.astype(mx.float32).mean(axis=(1, 2)).reshape(-1, 1, 1, 1, 1)
        return mx.tanh(0.7 * xi + 0.2 * m) * (1 + t.reshape(-1, 1, 1, 1, 1)) + c1m - 0.5 * c2m

    res = {"size": args.size, "frames": F, "steps": args.steps, "cfg": args.cfg}
    res["timesteps_max_abs"] = float(np.abs(ref_t - sch.timesteps).max())
    res["sigmas_max_abs"] = float(np.abs(ref_s - sch.sigmas).max())
    for name, kw in {"batched_cfg": dict(batch_cfg=True), "sequential_cfg": dict(batch_cfg=False),
                     "keep_zero_dt_step": dict(skip_zero_dt=False)}.items():
        lat = denoise(stub_mlx, mx.array(noise).transpose(1, 0, 2, 3), sch, mx.array(cap[0]), mx.array(cap2[0]),
                      ref_latent_mlx, guidance_scale=args.cfg, model_dtype=mx.float32, **kw)
        mine = np.array(lat.transpose(1, 0, 2, 3))
        d = np.abs(mine - ref_lat)
        res[name] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_absmax": float(np.abs(ref_lat).max())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
