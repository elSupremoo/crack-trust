"""Save a grid of one crack image under every corruption and severity (figures/corruptions.png)."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import corruptions, data  # noqa: E402
from cracktrust.paths import FIGURES, ROOT  # noqa: E402


def main(dataset="ozgenel", index=0):
    df = data.load_manifest(dataset)
    row = df[(df["label"] == 1) & (df["split"] == "test")].iloc[index]
    img = np.array(Image.open(ROOT / row["path"]).convert("RGB").resize((224, 224)))
    names = corruptions.NAMES
    fig, axes = plt.subplots(len(names), 6, figsize=(12, 2.1 * len(names)))
    for i, name in enumerate(names):
        for j, sev in enumerate((0,) + corruptions.SEVERITIES):
            ax = axes[i, j]
            ax.imshow(corruptions.apply(img, name, sev, seed=1))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title("clean" if sev == 0 else f"severity {sev}", fontsize=9)
            if j == 0:
                ax.set_ylabel(name.replace("_", " "), fontsize=9)
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "corruptions.png", dpi=110)
    print(f"wrote {FIGURES / 'corruptions.png'}")


if __name__ == "__main__":
    main()
