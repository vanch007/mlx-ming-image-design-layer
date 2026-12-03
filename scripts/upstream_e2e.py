"""Upstream diffusion stage reference (dev-time only): the real upstream ImageGenerator (DiT + RGBA VAE +
ImageGenerationPipeline) fed with the upstream FP32 conditions from mllm_reference.py, the processor's
reference pixels and an injected noise tensor, so the MLX e2e run can be compared numerically/visually.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref-repo", default="/tmp/ming-image-ref")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--noise", required=True)
    ap.add_argument("--num-layers", type=int, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.ref_repo)
    import torch
    from PIL import Image
    from diffusion.generator import ImageGenerator
    from inference_profile import load_checkpoint_capabilities

    torch.set_grad_enabled(False)
    dt = getattr(torch, a.dtype)
    R = np.load(a.ref)
    prof = load_checkpoint_capabilities(a.model)
    t0 = time.time()
    gen = ImageGenerator(a.model, torch_dtype=dt, device=a.device, inference_profile=prof,
                         scheduler_path=a.model, vision_dim=2560, mlp_state_dict={}, use_identity_mlp=True,
                         text_encoder_norm=False)  # values from mlp/config.json
    gen = gen.to(a.device)
    print("loaded", round(time.time() - t0, 1), "s; sample_mode", gen.vae_sample_mode, flush=True)
    dev = torch.device(a.device)
    cap = torch.from_numpy(R["cap_feats"]).to(dev, dt)
    cap2 = torch.from_numpy(R["cap_feats_2"]).to(dev, dt)
    ref = torch.from_numpy(R["ref_pixels"]).to(dev, torch.bfloat16 if a.dtype == "bfloat16" else torch.float32)
    noise = torch.from_numpy(np.load(a.noise)).to(dev, torch.float32)
    H, W = ref.shape[-2:]
    F = a.num_layers + 1
    t0 = time.time()
    lat = gen.pipelines(
        prompt_embeds=list(cap.unbind(0)), negative_prompt_embeds=[c * 0 for c in cap.unbind(0)],
        prompt_embeds_2=list(cap2.unbind(0)), negative_prompt_embeds_2=[c * 0 for c in cap2.unbind(0)],
        guidance_scale=a.cfg, generator=torch.manual_seed(0), num_inference_steps=a.steps, height=H, width=W,
        max_sequence_length=512, device=dev, ref_hidden_states=ref, sample_mode=gen.vae_sample_mode,
        num_frames_per_prompt=F, latents=noise, output_type="latent").images
    t_den = time.time() - t0
    lat = lat.float()  # (F, C, h, w)
    pipe = gen.pipelines
    z = lat.to(pipe.vae.dtype)
    if "temperal_downsample" in pipe.vae.config:
        z = z.unsqueeze(2)
    z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z, return_dict=False)[0]
    if img.dim() == 5:
        img = img.squeeze(2)
    pil = pipe.image_processor.postprocess(img, output_type="pil")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", lat.cpu().numpy())
    for i, im in enumerate(pil):
        im.save(out / (f"composite_{i:02d}.png" if i == 0 else f"layer_{i:02d}.png"))
    rep = {"device": a.device, "dtype": a.dtype, "denoise_s": round(t_den, 1), "frames": len(pil), "size": list(pil[0].size)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
