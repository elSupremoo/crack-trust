"""Grad-CAM maps for the crack class on clean and degraded test images (figures/gradcam.png).

Shows where a ResNet run looks when it calls an image a crack, and how that changes as haze and low
light remove contrast. The images are fixed test crops so the figure is the same on every run.

Usage:
    python scripts/gradcam.py --run oz_resnet18_s0
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import corruptions, data, models  # noqa: E402
from cracktrust.paths import FIGURES, ROOT, RUNS  # noqa: E402

CONDITIONS = [("clean", 0), ("haze", 3), ("haze", 4), ("haze", 5), ("low_light", 4), ("low_light", 5)]


def gradcam(model, layer, x):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    p_crack = torch.softmax(logits, 1)[:, 1]
    logits[:, 1].sum().backward()
    h1.remove()
    h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return cam[:, 0].detach().cpu().numpy(), p_crack.detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="oz_resnet18_s0")
    ap.add_argument("--n", type=int, default=4, help="number of crack images (rows)")
    args = ap.parse_args()
    rec = json.loads((RUNS / args.run / "record.json").read_text())
    arch = rec["args"]["arch"]
    if not arch.startswith("resnet"):
        sys.exit("Grad-CAM here targets ResNet layer4; pick a ResNet run")
    model = models.build(arch, pretrained=False)
    model.load_state_dict(torch.load(RUNS / args.run / "best.pt", map_location="cpu"))
    model.eval()

    df = data.load_manifest(rec["args"]["dataset"])
    cracks = df[(df["label"] == 1) & (df["split"] == "test")].sample(args.n, random_state=3)
    fig, axes = plt.subplots(args.n, len(CONDITIONS), figsize=(2.2 * len(CONDITIONS), 2.3 * args.n))
    for r, (_, row) in enumerate(cracks.iterrows()):
        base = np.array(Image.open(ROOT / row["path"]).convert("RGB").resize((224, 224)))
        imgs = [corruptions.apply(base, c, s, seed=1) for c, s in CONDITIONS]
        x = torch.stack([torch.from_numpy(((i.astype(np.float32) / 255 - data.IMAGENET_MEAN) /
                                           data.IMAGENET_STD).transpose(2, 0, 1).copy()) for i in imgs])
        cams, probs = gradcam(model, model.layer4, x)
        for c, (img, cam, p) in enumerate(zip(imgs, cams, probs)):
            ax = axes[r, c]
            ax.imshow(img)
            ax.imshow(cam, cmap="jet", alpha=0.35)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                cond, sev = CONDITIONS[c]
                ax.set_title(cond.replace("_", " ") + (f" s{sev}" if sev else ""), fontsize=9)
            ax.set_xlabel(f"p(crack) = {p:.2f}", fontsize=8)
    fig.suptitle(f"Grad-CAM for the crack class ({args.run})", fontsize=10)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "gradcam.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
