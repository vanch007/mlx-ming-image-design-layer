# PORTING_PLAN — Ming-Image-0.2-Design-Layer → pure MLX

Target: `inclusionAI/Ming-Image-0.2-Design-Layer` (MIT, HF commit `8cee63bf…`), editable RGBA
layer decomposition (`--task layer-decompose`). Reference code: `github.com/inclusionAI/Ming-Image`
(Apache-2.0, studied at commit `041945f5`, 2026-12-02 +08). Runtime: MLX + numpy + safetensors +
tokenizers + Pillow only. `torch` / `diffusers` / `transformers` are **parity-time only**
(`[parity]` extra), never imported by `mlx_ming_image_layer`.

## 1. What the checkpoint actually contains (verified from the downloaded configs / indices)

| folder | class | size on disk | dtype | notes |
|---|---|---|---|---|
| `mllm/` | `BailingMM2NativeForConditionalGeneration` | 34.00 GB (7 shards, 15 283 tensors) | BF16 | BailingMoeV2 LLM (20 layers, hidden 2048, 16 q / 4 kv heads, head_dim 128, partial RoPE 0.5, `video_rope` θ=600000, layer 0 dense (5120), layers 1–19 MoE: 256 experts × 512, top-8, 1 shared expert, sigmoid scores + `expert_bias`, group-limited routing n_group=8/topk_group=4, routed_scaling 2.5, **MultiRouter**: `gate` + `image_gate` + `audio_gate` per layer) + Qwen2.5-ViT vision tower (32 blocks, 1280, window 112, full-attn blocks 7/15/23/31, patch 14, merge 2, out 8192) + `linear_proj` (2-layer MLP, vision→LLM) + `lm_head` |
| `transformer/` | `DiffusionTransformer` | 24.62 GB (9 shards, 521 tensors) | **FP32** (6.15 B params) | Z-Image/Lumina-style single-stream DiT: dim 3840, 30 layers, 30 heads, 2 noise-refiner + 2 context-refiner blocks, qk RMSNorm, 3-axis RoPE (axes 32/48/48, θ=256), `cap_feat_dim` 2560, patch 2 (`all_x_embedder.2-1`), **`alignment_padding_mode: learned`** (`x_pad_token`, `cap_pad_token`), **`multi_frame_output: true`** |
| `connector/` | `Qwen2ForCausalLM` | 6.17 GB (2 shards, 338 tensors) | **FP32** (1.54 B) | Qwen2-1.5B (28 layers, 1536, 12 q / 2 kv heads). Upstream sets `is_causal = False` on every layer → **bidirectional**. `embed_tokens` unused. |
| `mlp/` | (no class) | 125 MB | FP32 | `query_tokens_dict.16x16` (256×2048), `proj_in` 2048→1536, `proj_out` 1536→2560, `proj_directvlm` = RMSNorm(6144)+Linear 6144→3840 (hidden states of LLM layers 5/12/20 concatenated) |
| `vae/` | `AutoencoderKLQwenImage` | 254 MB | BF16 (126.9 M) | base 96, mult [1,2,4,4], z 16, temporal_downsample [F,T,T], **input_channels 4 (RGBA)**, `scaling_factor 8.0064`, `shift 0`, no latents_mean/std |
| `scheduler/` | `FlowMatchEulerDiscreteScheduler` | — | — | shift 6.0, static; pipeline additionally sets `mu` via `calculate_shift` and `sigma_min = 0` |

Total download: 65 192 509 760 bytes (60.72 GiB), 41 files.

## 2. Layer-decompose data flow (upstream, verified in code)

1. Input image → `RGBA`, resized to a bucket (512 or 1024 working res, aspect kept), `(x/255 − 0.5)·2`.
2. **VAE encode** (posterior **mode**, `vae_sample_mode='argmax'`) → `(z − 0) · 8.0064` → reference latent (1 frame).
3. The same image (RGB, 451 584 px fixed by `preprocessor_config`) → Qwen2.5-ViT → `linear_proj` → spliced into the LLM prompt at `<image>` tokens.
4. LLM (BailingMoeV2, image tokens + 256 learned query tokens routed by `image_gate`, text by `gate`) → (a) last-layer states at the query tokens → `proj_in` → bidirectional Qwen2 connector → `proj_out` → `cap_feats` (256×2560); (b) layers 5/12/20 at prompt positions → `proj_directvlm` → `cap_feats_2` (n×3840).
5. DiT, per denoising step (12 steps, CFG 2.0; negative = **zeroed** condition embeds, same reference latent):
   noisy latents for **N+1 frames** (`num_frames_per_prompt = num_layers + 1`) are concatenated with the reference latent **along the frame axis**, patchified (f-patch 1, 2×2), image tokens get RoPE ids starting at `t = cap_len_padded + 1`; caption = `cap_embedder(cap_feats) ++ cap_feats_2`, padded to a multiple of 32 with the **learned** `cap_pad_token` (pad tokens attend; RoPE id (0,0,0) for image pads); output is sliced back to the first N+1 frames and negated (flow sign).
6. Frames are moved to the batch axis and **each frame is VAE-decoded independently as a T=1 clip** (`latents.chunk(num_frames, dim=2) → cat(dim=0)`), then clamped to [−1,1] → RGBA PNGs. Output 0 is skipped by `infer.py` (`skip_first` for layer-decompose); the remaining N are the layers.

## 3. Surprises vs. the brief / prior art

* **The DiT and connector ship in FP32** (24.6 GB + 6.2 GB), not BF16. The 60.7 GiB download is ~44 GiB after a BF16 conversion.
* **Learned alignment padding** (Design-Layer) vs zero-masked padding (Design / 0.1-Design). Pad tokens are real tokens: they carry `x_pad_token`/`cap_pad_token`, are attended to, and change results — the "drop the padding" trick used by existing Design ports is **not exact** here.
* **Reference image enters the DiT as an extra frame**, not via channel concat or a separate stream.
* **Multi-layer RGBA decode is per-frame**: upstream never runs the VAE temporally across layers; each layer is a T=1 clip. We still implement the full causal-3D VAE (feat_cache streaming, temporal down/up-sampling) so encode/decode of T>1 is exact, and expose `decode_layers()` matching upstream's per-frame batching.
* **MultiRouter**: three routers per MoE layer. Text-to-image ports can drop `audio_gate`; we must keep `image_gate` (vision tokens *and* the learned query tokens use it).
* **Vision tower is required** for this task (unlike text-to-image ports which drop it).
* **Prior art on disk**: `~/mflux-pr736/src/mflux/models/ming_image/` (mflux PR #765, Ming-Image-0.1-*Design*, text-to-image) already has MLX `LingMoeEncoder` (video_rope, group routing, SwitchGLU), the Qwen2 connector, `MingHeads`, and the Z-Image-style DiT — but with zero-masked padding semantics, single frame, no vision tower, no reference latent, and a VAE that collapses 3D convs to single-frame. HF also has `amarck/Ming-Image-0.2-Design-MLX` (README only cached locally; text-to-image, Design not Layer, VAE decoder only). Both are useful cross-checks; we port independently, pure MLX, without a runtime dependency on mflux.
* Upstream requires `diffusers==0.36` APIs (`AutoencoderMixin`); the `0.33` installed in other local venvs can't import the reference VAE, so this repo's `.venv` carries its own parity extra.

## 4. Port order

| # | component | reuse | parity gate |
|---|---|---|---|
| 1 | **VAE (done — see §8)**: full encoder + decoder, causal 3D, feat_cache, RGBA | own code (mflux qwen_vae lacks temporal cache) | latents & pixels vs upstream torch FP32, image and 5-frame clips; RGBA round-trip PSNR |
| 2 | Scheduler (FlowMatch Euler, shift 6, dynamic `mu` from `calculate_shift`, `sigma_min=0`) + seeded noise matching `torch.manual_seed` (CPU generator) | numpy port of diffusers formulas | exact sigmas/timesteps; noise |Δ| < 1e-6 (needs a torch-compatible Philox/MT draw, or ship reference noise for tests) |
| 3 | DiT (`transformer/`) with learned padding, multi-frame + reference frame, RoPE 3-axis | mflux `MingTransformer` / z_image blocks as a cross-check | step-0 velocity cos ≥ 0.9995 vs torch FP32 on identical inputs at 512 bucket, N=2 layers |
| 4 | `mlp/` heads + Qwen2 connector (bidirectional) | mlx-lm `qwen2` structure, non-causal mask | cos ≥ 0.9999 |
| 5 | BailingMoeV2 LLM w/ MultiRouter, video_rope, hidden-state taps 5/12/20 | mlx-lm `bailing_moe` (sigmoid + n_group routing, partial rotary, qk-norm), our `SwitchGLU` from `mlx-qwen-audio-jev` | per-layer hidden cos vs torch; routing agreement (expect tie flips on query tokens) |
| 6 | Qwen2.5-ViT + `linear_proj` + BailingMM2 image processor (fixed 451 584 px, CLIP mean/std, 2×2 merge, `<image>` placeholder expansion, 3D rope index) | mlx-vlm `qwen2_5_vl/vision.py` (window attention, full-attn idx) | patch embeds & merged tokens cos ≥ 0.9999 |
| 7 | Tokenizer + chat template + layer prompt (`Decompose this image into N layers.` / rigging / bbox prompts), `parse_num_layers` | `tokenizers` only | token ids exact |
| 8 | Pipeline + CLI (`mlx-ming-layer --input-image … --prompt … --resolution 512|1024 --steps 12 --cfg 2.0 --seed 42`), output N RGBA PNGs | — | end-to-end vs upstream on MPS at 512, visual + alpha IoU |
| 9 | Converter (`convert.py`: FP32→BF16, key remap, optional quant) + HF release staging | jev `stream_convert_hf_repo` pattern | reload & re-run parity |

## 5. Weight-key mapping approach

* Module trees mirror upstream names so most keys pass through; the converter only (a) transposes
  conv kernels to MLX layout (Conv3d `O,I,kT,kH,kW → O,kT,kH,kW,I`, Conv2d `O,I,kH,kW → O,kH,kW,I`),
  (b) flattens RMS `gamma` `(C,1,1[,1]) → (C,)`, (c) strips prefixes (`model.model.` for the LLM,
  `model.` for the connector), (d) stacks per-expert `experts.{e}.{gate,up,down}_proj.weight` into
  `switch_mlp.{gate,up,down}_proj.weight` `(256, out, in)` for `SwitchGLU`, (e) splits the fused
  `query_key_value` only if needed (keep fused for speed), (f) maps `query_tokens_dict.16x16 → query_tokens`,
  (g) drops `audio_gate.*`, `lm_head`, connector `embed_tokens`.
* Loader is strict: every expected parameter must be present with the expected shape (already the
  case for the VAE: 194/194 tensors, zero missing/unexpected).
* Converted layout: `converted/<variant>/{mllm,connector,mlp,transformer,vae}/*.safetensors` + configs,
  sharded ≤ 5 GB, BF16 unless quantized.

## 6. Parity strategy

* Reference = upstream PyTorch modules imported from a local checkout of `inclusionAI/Ming-Image`
  (dev-only, `scripts/*_parity.py --ref-repo /tmp/ming-image-ref`), loaded from the same files.
* Run reference in **FP32 on CPU** for small shapes (exact baseline), **FP32/BF16 on MPS** for 512-bucket
  end-to-end. `transformer-engine` is pinned in upstream `requirements.txt`, but both imports
  (`qwen2_5_vit.py`, `modeling_bailing_moe_v2.py`) are wrapped in `try/except` with a native RMSNorm
  fallback, flash-attn is optional and the CLI default is eager attention — so MPS/CPU is feasible. The full upstream pipeline needs
  ~65 GB in BF16 on MPS (DiT 12 GB + MLLM 34 GB + connector 3 GB + activations) — fits 128 GB, but
  run components one at a time to keep headroom.
* Feed identical inputs per component (dump tensors to `.npz` from the reference, replay in MLX);
  metrics: max/mean abs, cosine, PSNR. Gates listed in §4.
* Regression tests in `tests/` run without torch (zero-torch import guard test) and skip when weights
  are absent.

## 7. Quantization strategy

* **Routed experts** (19 layers × 256 × 3 × 2048×512 ≈ 15.3 B params, ~95 % of the LLM): 8-bit
  affine g64 by default via `QuantizedSwitchLinear` / `mx.gather_qmm`; 4-bit as an option, gated by
  hidden-state cosine and layer-mask quality (text rendering in layers is the sensitive part).
* **Kept BF16**: all routers (`gate`, `image_gate` + `expert_bias` in FP32), RMSNorms, embeddings,
  `query_tokens`, `proj_*` heads, `linear_proj`, vision tower, VAE.
* **Connector**: BF16 (1.3 B without embeddings); 8-bit optional.
* **DiT**: ship BF16 (converted from FP32) as the reference variant; evaluate 8-bit linear layers
  (attention/FFN only; adaLN, embedders, final layer, pad tokens BF16). Prior art on the Design
  model (amarck README) reports no speed-up and quality loss for 8/4-bit DiT on M5 Max; we re-measure on M3 Max
  where bandwidth is lower and multi-frame sequences are 3–8× longer.

## 8. Memory budget (M3 Max, 128 GB unified) — weight sizes are estimates from parameter counts

| component | BF16 | 8-bit experts / 8-bit DiT |
|---|---|---|
| LLM (BailingMoeV2) | ~32.7 GB | ~17.5 GB (experts 8-bit) / ~9.5 GB (4-bit) |
| Vision tower + linear_proj | TBD (measure from shard 1/7) | same |
| Connector (no embeddings) | ~2.6 GB | 2.6 GB / 1.4 GB |
| mlp heads | 0.06 GB | 0.06 GB |
| DiT | 12.3 GB | ~6.6 GB |
| VAE | 0.25 GB | 0.25 GB |

Sequencing: encode condition (MLLM+connector) → free → load DiT; peak ≈ max(LLM stage, DiT stage) +
activations. DiT tokens at the 1024 bucket: 4 096 per frame × (N+1 layers + 1 ref) — e.g. N=6 →
32 768 image tokens (+ caption), doubled by CFG 2.0 batch → plan for chunked CFG (run cond/uncond
sequentially) and `mx.fast.scaled_dot_product_attention`. VAE: measured peak 7.0 GiB FP32 /
3.6 GiB BF16 for a 512² encode+decode (incl. a 5-frame clip).

## 8b. VAE results so far (M3 Max, MLX 0.32.5, torch 2.15.0 + diffusers 0.36.0 reference)

| check | result |
|---|---|
| strict weight load | 194/194 tensors, 0 missing / 0 unexpected, 126.9 M params (BF16 on disk) |
| parity vs upstream torch, FP32, CPU, 256², 1 frame | latents max\|Δ\| 1.1e-5 (cos 1.0000000), pixels max\|Δ\| 2.3e-5 |
| parity, FP32, CPU, 128², **5 frames** (causal cache + temporal down/up-sample) | latents max\|Δ\| 8.3e-6, pixels max\|Δ\| 1.5e-5 |
| parity, FP32, torch on MPS, 512², 1 frame | latents max\|Δ\| 3.4e-5, pixels max\|Δ\| 2.8e-5 |
| RGBA round-trip, 512², FP32 (real artwork + synthetic alpha) | opaque-region RGB 32.6 dB; alpha 24.2 dB; RGB under alpha=0 is not preserved (expected for an RGBA VAE: hidden colour is undefined) |
| speed / memory, 512² encode+decode | FP32 1.34 s + 0.40 s, peak 7.0 GiB; BF16 0.67 s + 0.25 s, peak 3.6 GiB (first-call timings, include compile) |

## 8c. Phase 2 results (verified on M3 Max, 2026-12-03 +07)

**Scheduler / sampling** (`scheduler.py`, `sampling.py`): effective schedule = static shift 6,
`sigma = 6t/(1+5t)`, t = linspace(1,0,12) + trailing 0 (the `use_dynamic_shifting` flag set by upstream
has no effect on the result; identical at 512/1024/2048). Last step dt=0 -> skipped (bit-identical).
CFG `pos + g*(pos-neg)`, negative = zeroed cap_feats & cap_feats_2, same ref latent; Euler in fp32.
Runtime noise: `mx.random` with fixed seed; parity injects torch noise.
Parity vs upstream `ImageGenerationPipeline` (stub DiT, 256px, 4 frames, 12 steps, CFG 2):
timesteps 6.1e-5, sigmas 6e-8, final latents max|d| 1.43e-6 (ref absmax 6.13).

**DiT** (`dit.py`, `weights.load_dit_weights` streaming FP32->BF16):
* tiny random-init, FP32, CFG batch 2 + ref frame, with/without learned padding: max |d| <= 3.1e-5, cos 1.0.
* real weights, first 4 main layers (shards 1-2), 256px, 3+1 frames, 275 caption tokens (pad 13):
  FP32 full forward max 1.03e-4 (ref absmax 46.3); per-block cos 1.0.
  BF16 MLX vs FP32 torch: full cos 0.99998, blocks cos >= 0.99999.
  MLX peak 6.2-6.4 GiB.
* Full 30-layer, real weights (all 9 shards), 256px, 3+1 frames, 275 cap tokens, CFG batch 2:
  FP32 MLX vs FP32 torch: full forward max 1.9e-4 (ref absmax 4.31), cos 0.99999999989; 34 blocks worst max 2.4e-3, min cos 0.9999999999998.
  BF16 MLX vs FP32 torch: full cos 0.99697 (max 0.53), blocks min cos 0.99997.
* BF16 load: 521/521 tensors, 11.5 GiB resident, load peak 13.6 GiB (was 33.8 before the eval fix).
* BF16 DiT memory (CFG batch 2, 4 noisy + 1 ref frame): 512 px peak 13.1 GiB; 1024 px peak 17.4-19.8 GiB.
  (Per-step wall times vary too much between sessions on this machine to cite.)

**Connector + heads** (`connector.py`): Qwen2 bidirectional (no mask == upstream all-ones additive 4D mask
with is_causal=False), embed_tokens not loaded; `ConditionHeads` = query_tokens, proj_in, proj_out,
proj_directvlm (RMSNorm 6144 eps 1e-5 + Linear->3840). Note LLM `hidden_states[20]` is the final-norm output.
Parity vs transformers Qwen2ForCausalLM (real weights, layers 22-27 + final norm; shard 1 still downloading):
* FP32: connector hidden max 4.9e-4 (absmax 23.2), cap_feats max 1.1e-2 (absmax 1346), cap_feats_2 max 2.1e-5; cos 1.0.
* BF16: connector cos 0.99934, cap_feats cos 0.99988, cap_feats_2 cos 0.99999. Connector is only 1.5B
  (~6 GB FP32) - keep an FP32 option if BF16 drift shows in images.
* Full 28 layers (real weights): FP32 connector hidden max 3.4e-3 (absmax 22.3), cap_feats max 0.116
  (absmax 1546), cos 1.0; BF16: connector cos 0.9915, cap_feats cos 0.9972 -> default the connector to FP32
  (~6 GB) unless image tests show BF16 is fine. Upstream on CUDA runs it under bf16 autocast.

## 8d. Phase 3 results (verified on M3 Max 128 GB, MLX, 2026-12-04 +07)

**New pure-MLX parts**: BailingMoeV2 MLLM (`ea76c92`, layer-wise parity vs upstream FP32), Qwen2.5-VL vision
tower + linear_proj (`472adba`), processor (ids / pixels / ref bit-exact vs upstream), end-to-end
`LayerDecomposePipeline` + `scripts/run_e2e.py` (`d4718ad`), `scripts/compare_e2e.py` (`b1a4a02`), DiT speed
options `quantize_dit`, compiled RoPE, fused fast paths (`b76422f`, `7759e13`), CLI flags `--dit-bits`, `--fast`
(`13aa338`). Test suite: 26 passed (`runs/pytest_phase3.log`).

**End-to-end 512 px, pure MLX vs upstream torch MPS BF16** (christmas_poster sample, 6 layers, gen 544x448,
seed 42, 12-step schedule / 11 DiT steps, CFG 2, upstream torch noise injected via `--noise
runs/ref/xmas_noise_F7.npy`; MLX: BF16 DiT, FP32 connector, BF16 LLM, FP32 VAE):
* Conditioning vs upstream FP32 dump: cap_feats cos 0.99543 (rel-L2 0.0955), cap_feats_2 cos 0.99898.
* Final latents, per frame (7 frames): cos min 0.99918 / mean 0.99938 / max 0.99978; rel-L2 0.021-0.041.
* RGBA PNGs: PSNR 47.5-50.8 dB (mean 49.5); mean |d| 0.33-0.47 / 255, max |d| 17-74 / 255 (edge pixels;
  0.05-0.85 % of pixels differ by > 8 / 255).
* Alpha: mask IoU (alpha > 0.5) min 0.940 / mean 0.982; mean |alpha diff| <= 0.0012 (max 74 / 255 on edges).
* Re-run at HEAD gives bit-identical metrics to the 23:14 run (deterministic).
* Side-by-side (top MLX, bottom upstream): `assets/compare_xmas_mlx_vs_upstream.png` (also
  `outputs/compare_xmas_phase3_mlx_vs_upstream.png`).
* Memory, models kept resident (`runs/e2e_phase3_inj.log`, `/usr/bin/time -l`): MLX peak 32.8 GiB
  during conditioning (BF16 LLM), 22.6 GiB during diffusion (VAE + DiT overlap); process peak
  memory footprint 62.4 GiB (66,958,204,536 B); process peak RSS 8.48 GiB (9,103,015,936 B).
  (End-to-end wall times are not cited: they vary too much between sessions on this machine.)

**DiT quality / memory variants at 512 px** (`scripts/bench_dit_variants.py`, one CFG-batched
forward, 4 noisy + 1 ref frame, random inputs; cos vs the FP32 DiT output on the same inputs).
Per-step wall times from this bench are omitted (20-40 % session variance).

| variant | peak GiB | weights GiB | cos vs FP32 | rel-L2 vs FP32 |
|---|---|---|---|---|
| fp32 | 25.6 | 22.9 | 1 (ref) | 0 |
| bf16 (default) | 13.1 | 11.5 | 0.99603 | 0.0895 |
| rope_compiled | 13.1 | 11.5 | 0.99603 | 0.0895 |
| fast (fused paths) | 16.2 | 11.5 | 0.99603 | 0.0895 |
| q8 (block linears) | 7.8 | 6.1 | 0.99509 | 0.0996 |
| fast_q8 | 7.8 | 6.1 | 0.99509 | 0.0996 |
| q4 | 4.9 | 3.4 | 0.84746 | 0.5351 |

1024 px (`runs/bench_variants_1024.json`): bf16 peak 19.8 GiB; q8 peak 14.4 GiB, cos vs bf16 0.99717.
Conclusions: BF16 eager stays the default. rope_compiled / fast are numerically identical to BF16
(fast costs +3 GiB). q8 halves DiT weights (6.1 GiB) at cos 0.9951 vs FP32 (BF16 itself is 0.9960);
use it when memory-bound. q4 is not usable (cos 0.85).

## 8e. Phase 4 memory (stage freeing + 8-bit experts; verified 2026-12-04 +07)

Default is now `free=True`: each stage drops its models, then `gc.collect()` + `mx.clear_cache()`.
The DiT is loaded only after conditioning. `--keep-models` restores the old resident behaviour.
Same 512 px christmas_poster e2e, injected upstream noise, vs upstream torch MPS BF16.
Quality for (a) is bit-identical to Phase 3. Process RSS is `ru_maxrss` (bytes on macOS);
"footprint" is `/usr/bin/time -l` peak memory footprint (includes Metal / unified memory).

| run | LLM | DiT | process RSS | footprint | latent cos min/mean | RGBA PSNR min/mean | alpha IoU min/mean |
|---|---|---|---|---|---|---|---|
| Phase 3 (models kept) | BF16 | BF16 | 8.48 GiB | 62.4 GiB | 0.99918 / 0.99938 | 47.5 / 49.5 dB | 0.940 / 0.982 |
| (a) free, BF16 default | BF16 | BF16 | 5.24 GiB | 34.2 GiB | 0.99918 / 0.99938 | 47.5 / 49.5 dB | 0.940 / 0.982 |
| (b) free, `--expert-bits 8` | 8-bit experts | BF16 | 5.65 GiB | 26.5 GiB | 0.99911 / 0.99937 | 46.95 / 49.44 dB | 0.946 / 0.983 |
| (c) free, experts 8 + `--dit-bits 8` | 8-bit experts | 8-bit | 5.24 GiB | 28.1 GiB | 0.99906 / 0.99926 | 46.97 / 48.86 dB | 0.939 / 0.980 |

Per-stage MLX peak (GiB), with freeing:

| stage | (a) BF16 | (b) experts 8 | (c) experts 8 + DiT 8 |
|---|---|---|---|
| vision | 4.26 | 4.26 | 4.26 |
| llm | 32.79 | 20.93 | 20.93 |
| connector | 5.44 | 5.44 | 5.44 |
| vae_encode | 6.01 | 6.01 | 6.01 |
| dit | 14.16 | 14.16 | 13.61 |
| vae_decode | 11.14 | 11.14 | 11.14 |

After each freed stage, MLX active memory is 0.00-0.14 GiB (conditions only). Conditioning vs
upstream FP32: (a) cap_feats cos 0.99543 / cap_feats_2 0.99898; (b) and (c) 0.99576 / 0.99899.
Recommended default: `free=True`, BF16 LLM + BF16 DiT, FP32 connector. Use `--expert-bits 8` when
memory is tight (LLM peak 32.8 -> 20.9 GiB, footprint 34.2 -> 26.5 GiB, quality nearly unchanged).
`--dit-bits 8` is optional and saves little DiT peak (14.16 -> 13.61 GiB) with a small quality drop.

**Remaining gaps after Phase 4**
* Seeded noise is not torch-compatible: parity runs inject upstream noise; `--seed` alone gives a
  different (valid) sample.
* No e2e quality run yet for FP32 DiT, 1024 px, or the bbox / rigging samples.
* A pre-quantized 8-bit-experts weight pack was not exported (the loader already quantizes experts
  on load with `--expert-bits 8` from the BF16 weights).

## 9. Open questions

1. Seeded-noise parity with `torch.manual_seed` without torch at runtime (implement MT19937→Box–Muller
   like torch CPU `randn`, or accept seed-incompatibility and document it).
2. Is BF16 DiT good enough vs the FP32 checkpoint for alpha edges? (FP32 DiT = 24.6 GB is still
   affordable on 128 GB.)
3. Whether `cfg_truncation` / `cfg_normalization` are non-default for layer-decompose in the CLI
   (profile says steps 12, cfg 2.0; verify `infer.py` passes nothing else).
4. Bbox prompts (`0–999 xyxy`) and rigging prompts need only the tokenizer — confirm no extra
   special tokens beyond the shipped `tokenizer.json`.
5. Prompt-enhancement (PE) uses a separate LLM (Ling-3.2-flash / Qwen3.8-27B) — out of scope; we
   accept pre-written prompts.
6. Release naming (user approved 2026-12-04): GitHub `vanch007/mlx-ming-image-design-layer`,
   HF `vanch007/Ming-Image-0.2-Design-Layer-mlx-bf16`.
