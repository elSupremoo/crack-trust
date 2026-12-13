"""Does image contrast alone explain when the model stops seeing cracks?

For every crack image in the test split and every haze, low-light and diagnostic condition, recompute
the degraded image, measure its RMS contrast (std of luminance, 0-255) and pair it with the model's
calibrated p(crack) from the saved logits. If the recall-versus-contrast curves of different
degradations fall on top of each other, contrast is the common cause.

Writes results/<run>/contrast_analysis.csv (per image) and figures/contrast_vs_recall.png.

Usage:
    python scripts/analyze_contrast.py --run oz_resnet18_s0
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import zlib  # noqa: E402

from cracktrust import corruptions, data, selective  # noqa: E402
from cracktrust.paths import FIGURES, RESULTS, ROOT  # noqa: E402

FAMILIES = {  # corruption -> logits file tag
    "haze": "", "low_light": "", "gaussian_noise": "", "gaussian_blur": "",
    "contrast_haze": "_diag", "shift_haze": "_diag", "darken": "_diag", "contrast_dark": "_diag",
    "shift_dark": "_diag",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="oz_resnet18_s0")
    ap.add_argument("--target", default="ozgenel:concrete")
    args = ap.parse_args()
    ds, domain = args.target.split(":")
    res = RESULTS / args.run
    T = float(pd.read_csv(res / "summary.csv")["temperature"].iloc[0])
    test_df = data.select(data.load_manifest(ds), [domain], "test")
    crack_idx = np.nonzero(test_df["label"].to_numpy() == 1)[0]
    bases = {i: np.array(Image.open(ROOT / test_df.loc[i, "path"]).convert("RGB").resize((224, 224),
                                                                                       Image.BILINEAR))
             for i in crack_idx}

    rows = []
    conditions = [("clean", 0, "")] + [(c, s, t) for c, t in FAMILIES.items() for s in corruptions.SEVERITIES]
    for corr, sev, tag in conditions:
        f = res / "logits" / f"{ds}-{domain}__{corr}__s{sev}{tag}.npz"
        if not f.exists():
            print(f"missing {f.name}: skipped")
            continue
        z = np.load(f)
        p = selective.softmax(z["logits"], T)[:, 1]
        for i in crack_idx:
            seed = zlib.crc32(test_df.loc[i, "path"].encode()) & 0xFFFFFFFF
            img = corruptions.apply(bases[i], corr, sev, seed=seed)
            gray = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            rows.append({"corruption": corr, "severity": sev, "index": int(i),
                         "rms_contrast": float(gray.std()), "mean_luminance": float(gray.mean()),
                         "relative_contrast": float(gray.std() / max(gray.mean(), 1.0)),
                         "p_crack": float(p[i]), "detected": bool(p[i] >= 0.5)})
    df = pd.DataFrame(rows)
    df.to_csv(res / "contrast_analysis.csv", index=False)

    # Panel 1 (planned): absolute RMS contrast. Panel 2 (added after seeing panel 1, see docs/LOG.md):
    # contrast relative to mean brightness, std / mean of luminance.
    order = ["haze", "contrast_haze", "low_light", "darken", "contrast_dark", "shift_haze", "shift_dark",
             "gaussian_noise", "gaussian_blur"]
    panels = [("rms_contrast", np.array([0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100]),
               "RMS contrast (std of luminance, 0-255)", "planned"),
              ("relative_contrast", np.array([0, .01, .02, .03, .04, .05, .06, .08, .1, .13, .16, .2, .3, 1]),
               "relative contrast (std / mean of luminance)", "added after panel 1")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (col, bins, xlabel, note) in zip(axes, panels):
        df["bin"] = pd.cut(df[col], bins)
        for corr in order:
            part = df[df["corruption"].isin([corr, "clean"])]
            if part["corruption"].eq(corr).sum() == 0:
                continue
            g = part.groupby("bin", observed=True)["detected"].agg(["mean", "size"])
            g = g[g["size"] >= 20]
            ax.plot([b.mid for b in g.index], g["mean"], marker="o", ms=3, label=corr.replace("_", " "))
        ax.set_xscale("log")
        ax.set_xlabel(xlabel + " (log scale)")
        ax.set_title(f"Crack recall versus {col.replace('_', ' ')} ({note})", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of cracks detected")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle(f"{args.run}, bins with at least 20 crack images", fontsize=9)
    fig.tight_layout()
    out = FIGURES / "contrast_vs_recall.png"
    fig.savefig(out, dpi=120)
    df["bin"] = pd.cut(df["relative_contrast"], panels[1][1])

    summary = df.groupby("bin", observed=True)["detected"].agg(["mean", "size"]).round(3)
    print(summary.to_string())
    print(f"wrote {res / 'contrast_analysis.csv'} and {out}")


if __name__ == "__main__":
    main()
