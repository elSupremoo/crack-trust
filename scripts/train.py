"""Fine-tune an ImageNet backbone for crack / no-crack classification.

Examples:
    python scripts/train.py --dataset ozgenel --arch resnet18 --epochs 5 --name oz_r18_s0
    python scripts/train.py --dataset sdnet2018 --domains deck --arch resnet50 --name deck_r50_s0
    python scripts/train.py --dataset ozgenel --limit 2000 --epochs 1 --name smoke   # quick check

Writes runs/<name>/best.pt (state_dict), last.pt, history.csv and record.json (arguments, data
counts, best validation metrics, timings, environment).
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import data, models, selective  # noqa: E402
from cracktrust.paths import ROOT, RUNS  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ozgenel", choices=["ozgenel", "sdnet2018"])
    ap.add_argument("--domains", nargs="*", default=None, help="SDNET2018: deck pavement wall")
    ap.add_argument("--arch", default="resnet18", choices=models.ARCHS)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--class-weights", action="store_true", help="weight the loss by inverse class frequency")
    ap.add_argument("--photometric", action="store_true", help="random brightness, contrast and noise in training")
    ap.add_argument("--limit", type=int, default=None, help="cap training images (smoke tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    return ap.parse_args()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = data.load_manifest(args.dataset)
    train_df = data.select(df, args.domains, "train", args.limit, args.seed)
    val_df = data.select(df, args.domains, "val", args.limit // 4 if args.limit else None, args.seed)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                     persistent_workers=args.workers > 0)
    train_dl = DataLoader(data.CrackDataset(train_df, args.size, augment=True, photometric=args.photometric),
                          shuffle=True,
                          drop_last=True, **loader_kw)
    val_dl = DataLoader(data.CrackDataset(val_df, args.size), shuffle=False, **loader_kw)

    model = models.build(args.arch).to(device).to(memory_format=torch.channels_last)
    counts = np.bincount(train_df["label"], minlength=2)
    weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device) \
        if args.class_weights else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    print(f"train {len(train_df)} ({counts[1]} crack) | val {len(val_df)} | {args.arch} on {device}")
    history, best, t0 = [], None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(y)
            seen += len(y)
        logits, labels = predict(model, val_dl, device)
        probs = selective.softmax(logits)
        val_loss = float(torch.nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)))
        m = selective.binary_metrics(probs, labels)
        row = {"epoch": epoch, "train_loss": running / max(seen, 1), "val_loss": val_loss, **m,
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch}: train_loss {row['train_loss']:.4f} val_loss {val_loss:.4f} "
              f"acc {m['accuracy']:.4f} crack_recall {m['crack_recall']:.4f}")
        if best is None or val_loss < best["val_loss"]:
            best = row
            torch.save(model.state_dict(), out_dir / "best.pt")
    torch.save(model.state_dict(), out_dir / "last.pt")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    record = {
        "args": vars(args),
        "train_images": len(train_df), "train_cracks": int(counts[1]), "val_images": len(val_df),
        "best": best, "minutes": round((time.time() - t0) / 60, 2),
        "git_commit": git_commit(),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=2))
    print(f"best epoch {best['epoch']} (val_loss {best['val_loss']:.4f}); saved to {out_dir}")


if __name__ == "__main__":
    main()
