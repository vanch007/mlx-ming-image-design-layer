"""Compare two layer-decompose output folders (latents.npy + PNGs): per-frame latent cos / rel-L2,
RGBA PSNR, alpha-mask IoU (alpha > 0.5) and mean |alpha| diff; writes a side-by-side sheet."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out", required=True)
a = ap.parse_args()
A, B = Path(a.a), Path(a.b)
la, lb = np.load(A / "latents.npy"), np.load(B / "latents.npy")
if la.shape != lb.shape:  # MLX (C, F, h, w) vs upstream (F, C, h, w)
    la = la.transpose(1, 0, 2, 3) if la.transpose(1, 0, 2, 3).shape == lb.shape else la
res = {"frames": []}
names = sorted(p.name for p in A.glob("*.png") if p.name.startswith(("composite_", "layer_")))
for f, name in enumerate(names):
    x, y = la[f].ravel().astype(np.float64), lb[f].ravel().astype(np.float64)
    ia = np.asarray(Image.open(A / name).convert("RGBA")).astype(np.float64) / 255
    ib = np.asarray(Image.open(B / name).convert("RGBA")).astype(np.float64) / 255
    mse = ((ia - ib) ** 2).mean()
    ma, mb = ia[..., 3] > 0.5, ib[..., 3] > 0.5
    iou = (ma & mb).sum() / max((ma | mb).sum(), 1)
    res["frames"].append({"name": name, "latent_cos": float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)),
                          "latent_rel_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
                          "rgba_psnr_db": float(10 * np.log10(1 / max(mse, 1e-12))),
                          "alpha_iou": float(iou), "alpha_mean_abs_diff": float(np.abs(ia[..., 3] - ib[..., 3]).mean())})
w, h = Image.open(A / names[0]).size
sheet = Image.new("RGB", (w * len(names), h * 2), "white")
checker = np.indices((h, w)).sum(0) // 16 % 2
bg = Image.fromarray(np.where(checker[..., None], 200, 255).repeat(3, -1).astype(np.uint8)).convert("RGBA")
for r, D in enumerate((A, B)):
    for i, name in enumerate(names):
        t = bg.copy(); t.alpha_composite(Image.open(D / name).convert("RGBA")); sheet.paste(t.convert("RGB"), (i * w, r * h))
sheet.save(Path(a.out).with_suffix(".png"))
Path(a.out).write_text(json.dumps(res, indent=1))
for fr in res["frames"]:
    print(fr)
