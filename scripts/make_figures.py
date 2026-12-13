"""Plots from results/all_summaries.csv (run make_tables.py first).

Writes figures/recall_vs_severity.png, figures/review_rate.png, figures/decomposition.png and
figures/fixes.png.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import corruptions  # noqa: E402
from cracktrust.paths import FIGURES, RESULTS  # noqa: E402


def curve(ax, sub, col, label, **kw):
    g = sub.groupby("severity")[col].agg(["mean", "min", "max"]).sort_index()
    ax.plot(g.index, g["mean"], marker="o", ms=3, label=label, **kw)
    if (g["max"] > g["min"]).any():
        ax.fill_between(g.index, g["min"], g["max"], alpha=0.15, **{k: v for k, v in kw.items() if k == "color"})


def main():
    df = pd.read_csv(RESULTS / "all_summaries.csv")
    FIGURES.mkdir(exist_ok=True)
    base = df[(df["tta"] == "none") & (df["train_aug"] == "none") & (df["arch"] == "resnet18") &
              (df["target"] == "ozgenel:concrete")]
    clean = base[base["corruption"] == "clean"]

    for col, fname, ylabel in (("crack_recall", "recall_vs_severity.png", "crack recall"),
                               ("review_at_miss1", "review_rate.png",
                                "share of photos sent to a person\n(missed cracks at or below 1%)")):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for c in corruptions.NAMES:
            sub = pd.concat([clean, base[base["corruption"] == c]])
            curve(ax, sub, col, c.replace("_", " "))
        ax.set_xlabel("severity (0 = clean)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        ax.set_title(f"ResNet-18 on the Özgenel test split, {base['seed'].nunique()} seed(s) (band = min-max)",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(FIGURES / fname, dpi=120)
        plt.close(fig)

    diag = df[(df["run"] == "oz_resnet18_s0") & (df["tta"] == "none")]
    if diag["corruption"].isin(corruptions.DIAGNOSTIC).any():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        c0 = diag[diag["corruption"] == "clean"].iloc[:1]
        for ax, group, title in ((axes[0], ("haze", "contrast_haze", "shift_haze"), "haze and its parts"),
                                 (axes[1], ("low_light", "darken", "contrast_dark", "shift_dark"),
                                  "low light and its parts")):
            for c in group:
                curve(ax, pd.concat([c0, diag[diag["corruption"] == c]]), "crack_recall", c.replace("_", " "))
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("severity")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("crack recall")
        fig.tight_layout()
        fig.savefig(FIGURES / "decomposition.png", dpi=120)
        plt.close(fig)

    fix = df[(df["arch"] == "resnet18") & (df["target"] == "ozgenel:concrete")]
    variants = [("none", "none", "baseline"), ("none", "autocontrast", "test-time autocontrast"),
                ("photometric", "none", "trained with lighting variation")]
    if (fix["tta"] != "none").any() or (fix["train_aug"] != "none").any():
        # Recall alone can hide a model that calls everything a crack, so specificity gets its own row.
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row", sharex=True)
        for col_i, c in enumerate(("haze", "low_light", "gaussian_noise")):
            for row_i, (metric, ylabel) in enumerate((("crack_recall", "crack recall"),
                                                      ("specificity", "specificity\n(uncracked called uncracked)"))):
                ax = axes[row_i, col_i]
                for aug, tta, label in variants:
                    sub = fix[(fix["train_aug"] == aug) & (fix["tta"] == tta)]
                    sub = pd.concat([sub[sub["corruption"] == "clean"], sub[sub["corruption"] == c]])
                    if len(sub) > 1:
                        curve(ax, sub, metric, label)
                ax.grid(alpha=0.3)
                if row_i == 0:
                    ax.set_title(c.replace("_", " "), fontsize=10)
                else:
                    ax.set_xlabel("severity (0 = clean)")
                if col_i == 0:
                    ax.set_ylabel(ylabel)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("ResNet-18, 3 seeds (band = min-max). Test-time autocontrast finds every crack only by calling "
                     "most uncracked surfaces cracked", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIGURES / "fixes.png", dpi=120)
        plt.close(fig)
    print(f"wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
