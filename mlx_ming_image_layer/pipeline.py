"""End-to-end pure-MLX layer decomposition: RGB/RGBA image + prompt -> RGBA layers.

Flow (mirrors upstream infer.py -> BailingMM2.generate(image_gen=True, task='layer-decompose')):

1. ``Processor``: chat template + image tokens, Qwen2.5-VL patches, RGBA reference at the 512/1024 bucket
2. ``ImageEncoder`` (FP32): vision tower -> linear_proj -> L2 norm
3. prompt + ``<image>`` + 256 ``<imagePatch>`` + ``</image>`` learned query tokens (grid [1, 2, 512])
4. BailingMoe MLLM (BF16, optional 8-bit experts): hidden states 5 / 12 / 20; query + image tokens use image_gate
5. cap_feats = proj_out(connector(proj_in(h20[query]))) (FP32 connector); cap_feats_2 = proj_directvlm(cat(h5,h12,h20)[prompt])
6. VAE-encode the reference (argmax), DiT denoise (12 steps, CFG 2.0 with zeroed negatives), num_layers+1 frames
7. VAE-decode each frame independently -> RGBA; frame 0 is the reconstructed composite, frames 1..N the layers
"""

from __future__ import annotations

import gc
import resource
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from .processor import Processor, parse_num_layers


@dataclass
class Conditions:
    cap_feats: mx.array      # (256, 2560)
    cap_feats_2: mx.array    # (L_prompt, 3840)
    ref_pixels: np.ndarray   # (4, H, W)
    gen_hw: tuple
    out_hw: tuple
    timings: dict = field(default_factory=dict)


def build_llm_inputs(cfg, prompt_ids: np.ndarray, grid: np.ndarray, n_query: int = 256, scale: int = 16):
    """Upstream append_input_ids_with_multiscale_learnable_tokens + appand_learnable_tokens (no padding, 1 scale)."""
    patch = cfg.image_patch_token
    q = np.array([patch + 1] + [patch] * (scale * scale) + [patch + 2], dtype=np.int64)
    ids = np.concatenate([prompt_ids, q])
    gen_mask = np.concatenate([np.zeros(len(prompt_ids), bool), [False], np.ones(scale * scale, bool), [False]])
    labels_neg = np.concatenate([np.ones(len(prompt_ids), bool), np.zeros(len(q), bool)])  # labels < 0
    full_grid = np.concatenate([grid, [[1, 2, scale * scale * 2]]]).astype(np.int64)
    return ids, gen_mask, labels_neg, full_grid


def max_rss_gib() -> float:
    """Process peak resident set size so far (macOS ru_maxrss is in bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


class LayerDecomposePipeline:
    def __init__(self, model_dir: str | Path, llm_dtype=mx.bfloat16, expert_bits: int | None = None,
                 dit_dtype=mx.bfloat16, low_memory: bool = True, dit_bits: int | None = None,
                 free: bool = True):
        """``free=True`` (default): every stage's models are dropped + gc + mx.clear_cache as soon as the
        stage is done, and the DiT is only loaded after conditioning. ``free=False`` keeps the DiT / VAE cached."""
        self.free = free
        self.stage_mem: dict = {}   # stage -> {peak_gib, end_active_gib, seconds}
        self.model_dir = Path(model_dir)
        self.llm_dtype, self.expert_bits, self.dit_dtype = llm_dtype, expert_bits, dit_dtype
        self.low_memory = low_memory
        self.dit_bits = dit_bits
        self.processor = Processor(self.model_dir)
        self._dit = None
        self._vae = None

    @contextmanager
    def stage(self, name: str):
        """Per-stage MLX peak / end-of-stage active memory + wall time. On exit (if ``free``) runs gc + clear_cache
        so cached buffers of the finished stage are released before the next one starts."""
        gc.collect(); mx.clear_cache(); mx.reset_peak_memory()
        t0 = time.time()
        try:
            yield
        finally:
            rec = {"peak_gib": round(mx.get_peak_memory() / 2**30, 2), "seconds": round(time.time() - t0, 2)}
            if self.free:
                gc.collect(); mx.clear_cache()
            rec["end_active_gib"] = round(mx.get_active_memory() / 2**30, 2)
            rec["rss_peak_so_far_gib"] = round(max_rss_gib(), 2)
            self.stage_mem[name] = rec

    # ------------------------------------------------------------------ conditioning
    def condition(self, image, prompt: str, resolution: int = 512) -> Conditions:
        from .connector import load_connector, load_heads
        from .mllm import load_mllm, t_scale_rope_index
        from .vision import load_image_encoder

        tm = {}
        t0 = time.time()
        with self.stage("vision"):
            inp = self.processor(image, prompt, resolution)
            enc = load_image_encoder(self.model_dir)
            image_embeds = enc(mx.array(inp.pixel_values), inp.image_grid_thw)
            mx.eval(image_embeds)
            del enc
        tm["vision_s"] = round(time.time() - t0, 2)

        t0 = time.time()
        with self.stage("llm"):
            llm = load_mllm(self.model_dir, dtype=self.llm_dtype, expert_bits=self.expert_bits)
            heads = load_heads(self.model_dir, dtype=mx.float32)
            cfg = llm.cfg
            ids, gen_mask, labels_neg, full_grid = build_llm_inputs(cfg, inp.input_ids, inp.image_grid_thw)
            img_tok = ids == cfg.image_patch_token
            emb = llm.word_embeddings(mx.array(np.clip(ids, 0, cfg.vocab_size - 1)))
            vis = mx.concatenate([image_embeds.astype(mx.float32), heads.query_tokens.astype(mx.float32)]).astype(emb.dtype)
            pos_img = np.nonzero(img_tok)[0]
            emb = emb.at[mx.array(pos_img)].add(vis - emb[mx.array(pos_img)])  # masked_scatter
            pos = t_scale_rope_index(cfg, ids, full_grid)
            tm["llm_load_s"] = round(time.time() - t0, 2)
            t0 = time.time()
            hs = llm(emb[None], pos, mx.array(img_tok)[None, :, None], keep=(5, 12, 20))
            mx.eval(hs)
            tm["llm_forward_s"] = round(time.time() - t0, 2)
            tm["llm_peak_gib"] = round(mx.get_peak_memory() / 2**30, 2)
            # keep only what the heads need, then drop the LLM + its activations
            n_prompt = int(np.nonzero(labels_neg)[0].max()) + 1
            h20 = hs[20][0].astype(mx.float32)
            q_states = h20[mx.array(np.nonzero(gen_mask)[0])]
            dv = [hs[j][0, :n_prompt].astype(mx.float32) for j in (5, 12, 20)]
            mx.eval(q_states, *dv)
            del llm, emb, vis, hs, h20, image_embeds
            if self.free:
                gc.collect(); mx.clear_cache()

        t0 = time.time()
        with self.stage("connector"):
            cap2 = heads.cap_feats_2(dv)
            connector = load_connector(self.model_dir)  # FP32 default
            cap = heads.cap_feats(q_states[None], connector)[0]
            mx.eval(cap, cap2)
            del connector, heads, dv, q_states
        tm["connector_s"] = round(time.time() - t0, 2)
        return Conditions(cap, cap2, inp.ref_pixels, tuple(inp.gen_hw), tuple(inp.out_hw), tm)

    # ------------------------------------------------------------------ diffusion
    def dit(self):
        if self._dit is None:
            from .dit import load_dit
            self._dit, _ = load_dit(self.model_dir, dtype=self.dit_dtype)
            if self.dit_bits:
                from .dit import quantize_dit
                quantize_dit(self._dit, bits=self.dit_bits)
                mx.eval(self._dit.parameters())
        return self._dit

    def vae(self):
        if self._vae is None:
            from .vae import load_vae
            self._vae = load_vae(self.model_dir, dtype=mx.float32)
        return self._vae

    def generate(self, cond: Conditions, num_layers: int, seed: int = 42, steps: int = 12, cfg: float = 2.0,
                 noise: np.ndarray | None = None, callback=None):
        """Returns (frames_rgba_uint8 list of PIL, final latents (C, F, h, w) float32 numpy)."""
        from .sampling import denoise, initial_noise, latent_hw
        from .scheduler import load_schedule

        H, W = cond.gen_hw
        lh, lw = latent_hw(H, W)
        F = num_layers + 1
        with self.stage("vae_encode"):
            vae = self.vae()
            ref_lat = vae.encode(mx.array(cond.ref_pixels)[None, :, None])[0]  # (C, 1, h, w)
            mx.eval(ref_lat)
            del vae
            if self.free:
                self._vae = None
        with self.stage("dit"):
            dit = self.dit()  # lazy: loaded only now, after conditioning has freed the LLM
            C = dit.cfg.in_channels if hasattr(dit, "cfg") else 16
            lat = mx.array(noise).transpose(1, 0, 2, 3) if noise is not None else initial_noise(F, C, lh, lw, seed)
            sched = load_schedule(self.model_dir, steps)
            lat = denoise(dit, lat, sched, cond.cap_feats, cond.cap_feats_2, ref_lat, guidance_scale=cfg,
                          model_dtype=self.dit_dtype, callback=callback)
            mx.eval(lat)
            del dit
            if self.free:
                self._dit = None
        with self.stage("vae_decode"):
            vae = self.vae()
            pix = vae.decode_layers(lat.astype(mx.float32))  # (F, 4, H, W) in [-1, 1]
            mx.eval(pix)
            del vae
            if self.free:
                self._vae = None
        arr = np.array(pix)
        imgs = []
        for f in range(arr.shape[0]):
            x = np.clip(arr[f] / 2 + 0.5, 0, 1).transpose(1, 2, 0)
            im = Image.fromarray((x * 255).round().astype(np.uint8), mode="RGBA" if x.shape[-1] == 4 else "RGB")
            if (im.size[1], im.size[0]) != tuple(cond.out_hw):
                im = im.resize((cond.out_hw[1], cond.out_hw[0]), Image.LANCZOS)
            imgs.append(im)
        return imgs, np.array(lat)

    def __call__(self, image, prompt: str, num_layers: int | None = None, resolution: int = 512, seed: int = 42,
                 steps: int = 12, cfg: float = 2.0):
        num_layers = num_layers or parse_num_layers(prompt)
        if not num_layers:
            raise ValueError("num_layers not given and not found in the prompt")
        cond = self.condition(image, prompt, resolution)
        imgs, lat = self.generate(cond, num_layers, seed=seed, steps=steps, cfg=cfg)
        return imgs, cond, lat


def save_layers(imgs, out_dir: str | Path, prefix: str = "layer") -> list[Path]:
    """Upstream naming: frame 0 (composite) is skipped -> layer_01.png ... layer_NN.png; the composite is
    saved separately as composite_00.png for inspection, plus a checkerboard contact sheet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, im in enumerate(imgs):
        p = out_dir / (f"composite_{i:02d}.png" if i == 0 else f"{prefix}_{i:02d}.png")
        im.save(p)
        paths.append(p)
    w, h = imgs[0].size
    sheet = Image.new("RGBA", (w * len(imgs), h))
    checker = np.indices((h, w)).sum(0) // 16 % 2
    bg = Image.fromarray(np.where(checker[..., None], 200, 255).repeat(3, -1).astype(np.uint8)).convert("RGBA")
    for i, im in enumerate(imgs):
        tile = bg.copy()
        tile.alpha_composite(im.convert("RGBA"))
        sheet.paste(tile, (i * w, 0))
    sp = out_dir / "contact_sheet.png"
    sheet.convert("RGB").save(sp)
    paths.append(sp)
    return paths
