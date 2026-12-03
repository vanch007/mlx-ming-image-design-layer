# mlx-ming-image-design-layer

Pure Apple Silicon [MLX](https://github.com/ml-explore/mlx) port of
[`inclusionAI/Ming-Image-0.2-Design-Layer`](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer)
(MIT, © inclusionAI): editable RGBA layer decomposition for general graphic design, 2D character
rigging, and bounding-box-guided extraction. Runtime is MLX only — no PyTorch, transformers, or
diffusers.

Upstream inference code: [inclusionAI/Ming-Image](https://github.com/inclusionAI/Ming-Image).
This repository is an independent Apple Silicon port, not an official inclusionAI release.

**Weights:** [`vanch007/Ming-Image-0.2-Design-Layer-mlx-bf16`](https://huggingface.co/vanch007/Ming-Image-0.2-Design-Layer-mlx-bf16)
(same folder layout as upstream; DiT pre-cast to BF16). You can also point the CLI at a local
copy of the original `inclusionAI/Ming-Image-0.2-Design-Layer` checkpoint.

![Side-by-side: MLX (top) vs upstream torch MPS BF16 (bottom), christmas poster, 6 layers](assets/compare_xmas_mlx_vs_upstream.png)

## Install

```bash
git clone https://github.com/vanch007/mlx-ming-image-design-layer.git
cd mlx-ming-image-design-layer
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
# optional, parity tests only:
# uv pip install --python .venv/bin/python -e '.[dev]'
# uv pip install --python .venv/bin/python -e '.[parity]'
.venv/bin/pytest -q
```

Runtime dependencies: `mlx`, `numpy`, `safetensors`, `tokenizers`, `huggingface-hub`, `Pillow`.

## CLI

```bash
# download or pass a local checkpoint directory
hf download vanch007/Ming-Image-0.2-Design-Layer-mlx-bf16 --local-dir /path/to/Ming-Image-0.2-Design-Layer-mlx-bf16

.venv/bin/python scripts/run_e2e.py \
  --model /path/to/Ming-Image-0.2-Design-Layer-mlx-bf16 \
  --image poster.png \
  --prompt "Decompose this image into 6 layers: ..." \
  --resolution 512 --seed 42 \
  --out outputs/run1
```

Useful flags:

| flag | default | meaning |
|---|---|---|
| `--resolution` | 512 | bucket 512 or 1024 |
| `--steps` / `--cfg` | 12 / 2.0 | upstream layer-decompose schedule (shift-6, CFG with zeroed negatives) |
| `--seed` | 42 | MLX RNG (not bit-identical to `torch.manual_seed`) |
| `--expert-bits 8` | off | 8-bit MoE experts in the BailingMoe MLLM (lower memory, see below) |
| `--dit-bits 8` | off | 8-bit DiT block linears (optional, small memory win) |
| `--keep-models` | off | do not free each stage's models (old behaviour) |

Outputs: `composite_00.png`, `layer_01.png` … `layer_NN.png`, `contact_sheet.png`, `latents.npy`,
`conditions.npz`, `report.json`. Compare two runs with `scripts/compare_e2e.py a_dir b_dir --out compare.json`.

## Recommended settings

- **Default:** BF16 MLLM + BF16 DiT, FP32 connector, FP32 VAE compute, and **stage freeing**
  (each component is dropped, then `gc` + `mx.clear_cache()`, as soon as that stage finishes;
  the DiT is loaded only after conditioning). This is the configuration used for the parity
  numbers below.
- **Lower memory:** add `--expert-bits 8`. Quality is nearly unchanged; the MLLM peak drops
  from 32.8 GiB to 20.9 GiB (see the table). `--dit-bits 8` is optional and saves little DiT
  peak (14.16 → 13.61 GiB) with a small quality drop.

Verified on an M3 Max (128 GB unified memory), MLX, 2026-12-04 (Asia/Saigon, UTC+7).

## Verified parity (512 px)

Same christmas-poster sample as upstream (6 layers, generated size 544×448, 12-step schedule /
11 DiT steps, CFG 2.0). For a fair comparison, upstream's torch noise was injected
(`--noise`). Metrics are vs upstream **torch MPS BF16** on the same Mac. The BF16 default with
stage freeing is **bit-identical** to the same pipeline without freeing.

| run | process RSS | peak footprint | MLX peak (LLM / DiT) | latent cos min / mean | RGBA PSNR min / mean | alpha IoU min / mean |
|---|---:|---:|---:|---:|---:|---:|
| BF16 default, stages freed | 5.24 GiB | 34.2 GiB | 32.79 / 14.16 GiB | 0.99918 / 0.99938 | 47.5 / 49.5 dB | 0.940 / 0.982 |
| `--expert-bits 8`, freed | 5.65 GiB | 26.5 GiB | 20.93 / 14.16 GiB | 0.99911 / 0.99937 | 46.95 / 49.44 dB | 0.946 / 0.983 |
| experts 8 + `--dit-bits 8`, freed | 5.24 GiB | 28.1 GiB | 20.93 / 13.61 GiB | 0.99906 / 0.99926 | 46.97 / 48.86 dB | 0.939 / 0.980 |
| BF16, models kept resident | 8.48 GiB | 62.4 GiB | 32.79 / 22.6 GiB | 0.99918 / 0.99938 | 47.5 / 49.5 dB | 0.940 / 0.982 |

RSS is macOS `ru_maxrss`. Footprint is `/usr/bin/time -l` peak memory footprint (includes Metal
unified memory). Conditioning vs an upstream FP32 dump: cap_feats cos 0.99543 (8-bit experts:
0.99576), cap_feats_2 cos 0.99898 (8-bit: 0.99899). Per-frame latent rel-L2 is 0.021–0.041;
mean |alpha| difference is ≤ 0.0012. A kept-resident run overlaps VAE + DiT (22.6 GiB diffusion
peak); freeing drops the DiT-stage peak to 14.16 GiB.

DiT block-linear 4-bit is **not** recommended (cos 0.85 vs FP32 DiT). Component-level parity
(VAE, scheduler, DiT, connector, MLLM, vision tower) is recorded in [PORTING_PLAN.md](PORTING_PLAN.md).

End-to-end wall-clock times are not published here: on this machine they vary too much between
sessions to be a fair figure.

## Known gaps

- `--seed` is not bit-identical to `torch.manual_seed`. Parity measurements inject upstream
  noise; a seed-only run is a valid but different sample.
- 1024 px, bbox-guided, and rigging samples have not been measured end-to-end against upstream.
- Prompt enhancement (the separate Ling / Qwen LLM used upstream) is out of scope; pass a
  finished prompt.
- There is no separate pre-quantized 8-bit-experts weight pack. Use `--expert-bits 8` on the
  BF16 weights; experts are quantized at load time.

## License and attribution

- **This port's code:** MIT, see [LICENSE](LICENSE).
- **Model weights:** MIT, © inclusionAI, as shipped with
  [`inclusionAI/Ming-Image-0.2-Design-Layer`](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer).
  Keep that license with any redistributed checkpoint.
- The VAE and connector derive from the Qwen-Image VAE and Qwen2-1.5B (Apache-2.0) as packaged
  upstream.
