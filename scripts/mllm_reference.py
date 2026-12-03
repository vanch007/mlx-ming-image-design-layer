"""Upstream PyTorch reference for the condition path (dev-time only; CPU, FP32, layer-streamed).

Runs exactly the upstream code objects (processor, Qwen2_5_VisionTransformer, linear_proj,
append_input_ids_with_multiscale_learnable_tokens / appand_learnable_tokens, prompt_wrap_vision,
get_t_scale_rope_index, BailingMoeV2RotaryEmbedding3D, BailingMoeV2DecoderLayer x20 (eager attention),
final norm, connector + proj heads) and dumps every intermediate to an .npz so the MLX port can be
compared layer by layer. Layers are built on the meta device and filled one at a time in FP32, so
peak memory is ~1 MoE layer (3.2 GB) + embeddings, not the whole 16B-parameter MLLM.

Inputs are rounded to BF16 first, like infer.py (it casts every floating input to the model dtype).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/vanch/models/Ming-Image-0.2-Design-Layer")
    ap.add_argument("--ref-repo", default="/tmp/ming-image-ref")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True, help="prompt text or path to a .txt")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=None, help="only run the first N LLM layers")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.ref_repo)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from safetensors import safe_open
    from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

    from configuration_bailing_moe_v2 import BailingMoeV2Config
    from modeling_bailing_moe_v2 import (BailingMoeV2DecoderLayer, BailingMoeV2RMSNorm,
                                         BailingMoeV2RotaryEmbedding3D, get_t_scale_rope_index)
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration as MM
    from processing_bailingmm2 import load_bailingmm2_processor
    from qwen2_5_vit import Qwen2_5_VisionTransformer, Qwen2_5_VLVisionConfig

    torch.set_grad_enabled(False)
    md = Path(args.model)
    prompt = Path(args.prompt).read_text() if Path(args.prompt).is_file() else args.prompt
    full_cfg = json.loads((md / "mllm" / "config.json").read_text())
    out: dict[str, np.ndarray] = {}
    t0 = time.time()

    # ---------------- processor (upstream, exactly as infer.run_generation) ----------------
    proc = load_bailingmm2_processor(md / "mllm")
    messages = [{"role": "HUMAN", "content": [{"type": "image", "image": str(args.image)}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    image_inputs, video_inputs, _ = proc.process_vision_info(messages)
    ref_img = Image.open(args.image).convert("RGBA")
    inputs = proc(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt",
                  image_gen_highres=args.resolution, image_gen_aspect_ratio=None,
                  image_gen_ref_images=ref_img, image_gen_input_channels=4)
    for k, v in inputs.items():  # infer.py: floating inputs -> model dtype (bf16)
        if isinstance(v, torch.Tensor) and torch.is_floating_point(v):
            inputs[k] = v.to(torch.bfloat16).float()
    input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
    pixel_values, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    out.update(text=np.array(text), input_ids=input_ids.numpy(), attention_mask=attention_mask.numpy(),
               pixel_values=pixel_values.numpy(), image_grid_thw=grid.numpy(),
               ref_pixels=inputs["image_gen_pixel_values_reference"].numpy(),
               image_gen_hw=np.array([int(inputs["image_gen_height"][0]), int(inputs["image_gen_width"][0])]))
    print(f"processor: ids {tuple(input_ids.shape)} pixels {tuple(pixel_values.shape)} grid {grid.tolist()} "
          f"ref {tuple(inputs['image_gen_pixel_values_reference'].shape)}", flush=True)

    index = json.loads((md / "mllm" / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, object] = {}

    def get(key):
        f = index[key]
        if f not in handles:
            handles[f] = safe_open(str(md / "mllm" / f), framework="pt")
        return handles[f].get_tensor(key).float()

    def sub_state(prefix):
        return {k[len(prefix):]: get(k) for k in index if k.startswith(prefix)}

    # ---------------- vision tower + linear_proj (FP32) ----------------
    vcfg = Qwen2_5_VLVisionConfig(**{k: v for k, v in full_cfg["vision_config"].items() if k != "_attn_implementation"},
                                  _attn_implementation="sdpa")
    with torch.device("meta"):
        vision = Qwen2_5_VisionTransformer(vcfg)
    vision.load_state_dict(sub_state("vision."), assign=True, strict=True)
    vision = vision.float().eval()
    vision.rotary_pos_emb.reset_parameters() if vision.rotary_pos_emb.inv_freq.is_meta else None
    vision.rotary_pos_emb.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, vision.rotary_pos_emb.dim, 2, dtype=torch.float) / vision.rotary_pos_emb.dim))
    vis = vision(pixel_values, grid_thw=grid)
    lp = torch.nn.Sequential(torch.nn.Linear(8192, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 2048))
    lp.load_state_dict(sub_state("linear_proj."))
    image_embeds = F.normalize(lp(vis), dim=-1)
    out.update(vision_out=vis.numpy(), image_embeds=image_embeds.numpy())
    del vision
    print(f"vision: {tuple(vis.shape)} {time.time()-t0:.1f}s", flush=True)

    # ---------------- query tokens (upstream methods on a stub self) ----------------
    mlp_cfg = json.loads((md / "mlp" / "config.json").read_text())
    from safetensors.torch import load_file
    heads_sd = load_file(str(md / "mlp" / "model.safetensors"))
    stub = types.SimpleNamespace(img_gen_scales=mlp_cfg.get("img_gen_scales", [4, 8, 16]),
                                 query_tokens_dict={"16x16": heads_sd["query_tokens_dict.16x16"].float()})
    llm_cfg = BailingMoeV2Config(**full_cfg["llm_config"])
    llm_cfg._attn_implementation = "eager"
    patch = llm_cfg.image_patch_token
    ids, labels, attn, gen_mask = MM.append_input_ids_with_multiscale_learnable_tokens(
        stub, input_ids, attention_mask, stub.img_gen_scales, patch + 1, patch + 2, patch)
    new_grid, new_embeds = MM.appand_learnable_tokens(stub, ids, gen_mask, image_embeds, grid, patch)
    out.update(full_input_ids=ids.numpy(), labels=labels.numpy(), full_attention_mask=attn.numpy(),
               gen_mask=gen_mask.numpy(), full_grid=new_grid.numpy())

    # ---------------- embeddings + prompt_wrap_vision ----------------
    wte = get("model.model.word_embeddings.weight")
    emb = wte[ids.clip(0, wte.shape[0] - 1)]
    vmask = (ids == patch).unsqueeze(-1)
    emb = emb.masked_scatter(vmask.expand_as(emb), new_embeds)
    image_mask = vmask
    del wte
    pos, _ = get_t_scale_rope_index(llm_cfg, ids, new_grid, None, attn, scale_factor=2.0)
    rot = BailingMoeV2RotaryEmbedding3D(llm_cfg)
    cos, sin = rot(emb, pos)
    L = ids.shape[1]
    mask4d = _prepare_4d_causal_attention_mask(attn, (1, L), emb, 0)
    out.update(position_ids=pos.numpy(), rope_cos=cos.numpy(), rope_sin=sin.numpy())

    # ---------------- 20 decoder layers, streamed ----------------
    hs = [emb]
    h = emb
    n_layers = args.n_layers or llm_cfg.num_hidden_layers
    for i in range(n_layers):
        ti = time.time()
        with torch.device("meta"):
            layer = BailingMoeV2DecoderLayer(llm_cfg, i)
        layer.load_state_dict(sub_state(f"model.model.layers.{i}."), assign=True, strict=True)
        layer = layer.float().eval()
        o = layer(h, attention_mask=mask4d, position_ids=pos, image_mask=image_mask, audio_mask=None,
                  output_router_logits=True, position_embeddings=(cos, sin))
        h = o[0]
        if i >= llm_cfg.first_k_dense_replace and o[-1] is not None and isinstance(o[-1], tuple):
            out[f"topk_idx_{i}"] = o[-1][1].numpy().astype(np.int32)
        hs.append(h)
        del layer
        print(f"layer {i}: {time.time()-ti:.1f}s absmax {h.abs().max():.2f}", flush=True)
    if n_layers == llm_cfg.num_hidden_layers:
        norm = BailingMoeV2RMSNorm(llm_cfg.hidden_size, eps=llm_cfg.rms_norm_eps)
        norm.weight.data = get("model.model.norm.weight")
        hs[-1] = norm(h)  # HF convention: last hidden_states entry is the final-norm output
    for i, x in enumerate(hs):
        out[f"hidden_{i}"] = x.numpy()

    # ---------------- condition embeddings (upstream get_condition_embeds_for_image_gen tail) ----------------
    if n_layers == llm_cfg.num_hidden_layers:
        from diffusers.models.normalization import RMSNorm
        from transformers import AutoModelForCausalLM
        sel = mlp_cfg.get("selected_hidden_states_layers")
        use_input_mask = torch.lt(labels, 0).int().to(attn.dtype) * attn
        mvi = use_input_mask.cumsum(-1).argmax(-1).max().item() + 1
        use_input_mask = use_input_mask[:, :mvi]
        dv = torch.cat([hs[j][:, :mvi, :] * use_input_mask.unsqueeze(-1) for j in sel], dim=-1)
        pdv = torch.nn.Sequential(RMSNorm(dv.shape[-1], eps=1e-5), torch.nn.Linear(dv.shape[-1], 3840))
        pdv.load_state_dict({"0.weight": heads_sd["proj_directvlm.0.weight"], "1.weight": heads_sd["proj_directvlm.1.weight"],
                             "1.bias": heads_sd["proj_directvlm.1.bias"]})
        cap2 = pdv(dv.float())
        gm = gen_mask.unsqueeze(-1).expand(1, L, hs[-1].shape[-1]).bool()
        hgen = torch.masked_select(hs[-1], gm).view(1, -1, hs[-1].shape[-1])
        proj_in = torch.nn.Linear(2048, 1536); proj_in.load_state_dict({"weight": heads_sd["proj_in.weight"], "bias": heads_sd["proj_in.bias"]})
        proj_out = torch.nn.Linear(1536, 2560); proj_out.load_state_dict({"weight": heads_sd["proj_out.weight"], "bias": heads_sd["proj_out.bias"]})
        conn = AutoModelForCausalLM.from_pretrained(str(md / "connector"), torch_dtype=torch.float32, attn_implementation="sdpa")
        for lyr in conn.model.layers:
            lyr.self_attn.is_causal = False
        se = proj_in(hgen)
        se = conn(inputs_embeds=se, attention_mask=torch.ones(1, 1, se.shape[1], se.shape[1]), output_hidden_states=True).hidden_states[-1]
        cap = proj_out(se)
        out.update(query_hidden=hgen.numpy(), cap_feats=cap.numpy(), cap_feats_2=cap2.numpy(),
                   directvlm_len=np.array(mvi))
        print(f"cap_feats {tuple(cap.shape)} cap_feats_2 {tuple(cap2.shape)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"saved {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
