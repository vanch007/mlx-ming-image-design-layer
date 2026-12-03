# mlx-ming-image-design-layer

Pure Apple Silicon [MLX](https://github.com/ml-explore/mlx) port (work in progress) of
[`inclusionAI/Ming-Image-0.2-Design-Layer`](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer):
editable RGBA layer decomposition (general design, 2D character rigging, bbox-guided).

Runtime deps: `mlx`, `numpy`, `safetensors`, `tokenizers`, `huggingface-hub`, `Pillow`.
No `torch` / `transformers` / `diffusers` at runtime (`[parity]` extra is dev-only).

## Status

| component | status |
|---|---|
| RGBA VAE (`AutoencoderKLQwenImage`, input_channels=4, full causal-3D encoder + decoder, multi-layer decode) | ✅ implemented, loads checkpoint strictly (194/194 tensors) |
| Scheduler, DiT (multi-frame, learned padding), connector, MLLM (BailingMoeV2 + Qwen2.5-ViT), pipeline, CLI | ⏳ see [PORTING_PLAN.md](PORTING_PLAN.md) |

## Dev setup

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
# parity only (needs a checkout of github.com/inclusionAI/Ming-Image):
uv pip install --python .venv/bin/python -e '.[parity]'

.venv/bin/pytest -q
.venv/bin/python scripts/vae_roundtrip.py --model /Users/vanch/models/Ming-Image-0.2-Design-Layer
.venv/bin/python scripts/vae_parity.py --ref-repo /tmp/ming-image-ref
```

## License

Code: MIT. Model weights: MIT (© inclusionAI). The VAE and connector derive from Qwen-Image VAE and
Qwen2-1.5B (Apache-2.0) as packaged upstream.
