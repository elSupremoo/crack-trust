"""Dataset manifests, splits and the PyTorch dataset.

Manifests live in data/processed/manifest_<dataset>.csv with one row per image:
    path      path relative to the repository root
    label     1 = crack, 0 = no crack
    dataset   ozgenel | sdnet2018
    domain    concrete (Ozgenel) | deck | pavement | wall (SDNET2018 sub-datasets)
    group     id of the source photograph the crop came from, where it can be recovered
    split     train | val | test

Splits are made by group, so crops of one photograph never sit on both sides of a split. Ozgenel's
file names do not identify the source photograph, so its split is per image; see docs/DATA.md.
"""
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import corruptions
from .paths import PROCESSED, ROOT

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

SDNET_FOLDERS = {  # SDNET2018 layout: D/CD, D/UD, P/CP, P/UP, W/CW, W/UW
    "CD": ("deck", 1), "UD": ("deck", 0),
    "CP": ("pavement", 1), "UP": ("pavement", 0),
    "CW": ("wall", 1), "UW": ("wall", 0),
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def _find_dirs(root, names):
    found = {}
    for p in Path(root).rglob("*"):
        if p.is_dir() and p.name in names and p.name not in found:
            found[p.name] = p
    return found


def index_ozgenel(root):
    dirs = _find_dirs(root, {"Positive", "Negative"})
    if set(dirs) != {"Positive", "Negative"}:
        raise FileNotFoundError(f"Positive/ and Negative/ folders not found under {root}")
    rows = []
    for name, label in (("Positive", 1), ("Negative", 0)):
        for p in _images(dirs[name]):
            rows.append({"path": p.relative_to(ROOT).as_posix(), "label": label, "dataset": "ozgenel",
                         "domain": "concrete", "group": f"oz-{name[0]}-{p.stem}"})
    return pd.DataFrame(rows)


_SDNET_GROUP = re.compile(r"^(\d+)-\d+$")


def index_sdnet(root):
    dirs = _find_dirs(root, set(SDNET_FOLDERS))
    missing = set(SDNET_FOLDERS) - set(dirs)
    if missing:
        raise FileNotFoundError(f"SDNET2018 folders {sorted(missing)} not found under {root}")
    rows = []
    for name, (domain, label) in SDNET_FOLDERS.items():
        for p in _images(dirs[name]):
            m = _SDNET_GROUP.match(p.stem)
            group = f"sd-{domain}-{m.group(1)}" if m else f"sd-{name}-{p.stem}"
            rows.append({"path": p.relative_to(ROOT).as_posix(), "label": label, "dataset": "sdnet2018",
                         "domain": domain, "group": group})
    return pd.DataFrame(rows)


def assign_splits(df, frac=(0.70, 0.15, 0.15), seed=0):
    """Group-level split within each (domain, label), stable across runs."""
    df = df.copy()
    df["split"] = ""
    rng = np.random.default_rng(seed)
    for _, part in df.groupby(["domain", "label"]):
        groups = np.array(sorted(part["group"].unique()))
        rng.shuffle(groups)
        n = len(groups)
        n_tr, n_va = int(round(frac[0] * n)), int(round(frac[1] * n))
        split_of = {g: "train" for g in groups[:n_tr]}
        split_of.update({g: "val" for g in groups[n_tr:n_tr + n_va]})
        split_of.update({g: "test" for g in groups[n_tr + n_va:]})
        df.loc[part.index, "split"] = part["group"].map(split_of)
    return df


def load_manifest(dataset):
    path = PROCESSED / f"manifest_{dataset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/prepare_data.py first")
    return pd.read_csv(path)


def select(df, domains=None, split=None, limit=None, seed=0):
    out = df
    if domains:
        out = out[out["domain"].isin(domains)]
    if split:
        out = out[out["split"] == split]
    if limit and len(out) > limit:
        parts = [g.sample(min(len(g), max(1, limit * len(g) // len(out))), random_state=seed)
                 for _, g in out.groupby("label")]
        out = pd.concat(parts)
    return out.reset_index(drop=True)


def photometric_jitter(img, rng):
    """Generic lighting variation for training: contrast scaled by 0.25-1.0 around the image mean,
    brightness shifted by -60 to +60, and mild sensor noise a third of the time. Deliberately not the
    test-time haze or low-light functions."""
    x = img.astype(np.float32)
    m = x.reshape(-1, 3).mean(axis=0)
    x = m + rng.uniform(0.25, 1.0) * (x - m) + rng.uniform(-60, 60)
    if rng.random() < 1 / 3:
        x += rng.normal(0, rng.uniform(0, 10), size=x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


class CrackDataset(Dataset):
    """Images resized to `size`, ImageNet-normalized, with an optional fixed corruption."""

    def __init__(self, frame, size=224, corruption=None, severity=0, augment=False, photometric=False,
                 tta=None):
        self.frame = frame.reset_index(drop=True)
        self.size = size
        self.corruption = corruption
        self.severity = severity
        self.augment = augment
        self.photometric = photometric  # training only: random brightness, contrast and noise
        self.tta = tta                  # test only: "autocontrast" stretches each image before the model

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        img = np.array(Image.open(ROOT / row["path"]).convert("RGB").resize((self.size, self.size),
                                                                             Image.BILINEAR))
        if self.corruption and self.severity:
            seed = zlib.crc32(row["path"].encode()) & 0xFFFFFFFF
            img = corruptions.apply(img, self.corruption, self.severity, seed=seed)
        if self.tta == "autocontrast":
            img = corruptions.autocontrast(img)
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[::-1, :]
            img = np.rot90(img, k=np.random.randint(4))
        if self.photometric and np.random.rand() < 0.8:
            img = photometric_jitter(img, np.random.default_rng())
        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        return x, int(row["label"])
