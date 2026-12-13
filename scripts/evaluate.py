"""Score a trained run on clean and corrupted test sets, in and out of its training domain.

Example:
    python scripts/evaluate.py --run oz_r18_s0 --targets ozgenel:concrete sdnet2018:deck \
        sdnet2018:pavement sdnet2018:wall --corruptions all

For every (target, corruption, severity) it saves the logits and labels to
results/<run>/logits/<target>__<corruption>__s<severity>.npz, plus the validation logits used for
temperature scaling and conformal calibration, and writes results/<run>/summary.csv with accuracy,
crack recall, AUROC, calibration error, AURC and the review rate needed for a 1% / 5% miss rate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import conformal, corruptions, data, models, selective  # noqa: E402
from cracktrust.paths import RESULTS, RUNS  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--targets", nargs="+", required=True, help="dataset:domain, e.g. sdnet2018:deck")
    ap.add_argument("--corruptions", nargs="*", default=[],
                    help="names from cracktrust.corruptions, 'all' (the seven field corruptions) or 'diag'")
    ap.add_argument("--tta", default=None, choices=[None, "autocontrast"], help="test-time preprocessing")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. diag or tta")
    ap.add_argument("--severities", nargs="*", type=int, default=list(corruptions.SEVERITIES))
    ap.add_argument("--limit", type=int, default=None, help="cap test images per target")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.1, help="conformal miscoverage level")
    return ap.parse_args()


@torch.no_grad()
def predict(model, frame, device, size, corruption=None, severity=0, bs=256, workers=4, tta=None):
    dl = DataLoader(data.CrackDataset(frame, size, corruption, severity, tta=tta), batch_size=bs,
                    num_workers=workers, pin_memory=True)
    out, ys = [], []
    for x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(model(x.to(device).to(memory_format=torch.channels_last)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def score(logits, labels, T, qhat, qhat_cls):
    probs = selective.softmax(logits, T)
    correct = probs.argmax(axis=1) == labels
    conf = selective.confidence(logits, "msp", T)
    row = selective.binary_metrics(probs, labels)
    row["ece"] = selective.ece(probs, labels)
    row["aurc"] = selective.aurc(conf, correct)
    for target in (0.01, 0.05):
        rate, _ = selective.review_rate_for_miss_rate(probs, labels, conf, target)
        row[f"review_at_miss{int(target * 100)}"] = rate
    for tag, q in (("conf", qhat), ("conf_cls", qhat_cls)):
        for k, v in conformal.summarize(conformal.predict_sets(probs, q), labels).items():
            row[f"{tag}_{k}"] = v
    return row


def main():
    args = parse()
    run_dir = RUNS / args.run
    record = json.loads((run_dir / "record.json").read_text())
    targs = record["args"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.build(targs["arch"], pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model = model.to(device).to(memory_format=torch.channels_last).eval()
    size = targs["size"]
    out_dir = RESULTS / args.run
    (out_dir / "logits").mkdir(parents=True, exist_ok=True)

    # Calibration set: the validation split of the training domain(s).
    val_df = data.select(data.load_manifest(targs["dataset"]), targs["domains"], "val")
    v_logits, v_labels = predict(model, val_df, device, size, bs=args.batch_size, workers=args.workers,
                                 tta=args.tta)
    tag = f"_{args.tag}" if args.tag else ""
    np.savez_compressed(out_dir / "logits" / f"calibration{tag}.npz", logits=v_logits, labels=v_labels)
    T = selective.fit_temperature(v_logits, v_labels)
    v_probs = selective.softmax(v_logits, T)
    qhat = conformal.calibrate(v_probs, v_labels, args.alpha)
    qhat_cls = conformal.calibrate(v_probs, v_labels, args.alpha, by_class=True)
    print(f"temperature {T:.3f} | conformal qhat {qhat} | by class {qhat_cls}")

    names = []
    for c in args.corruptions:
        names += list(corruptions.NAMES) if c == "all" else list(corruptions.DIAGNOSTIC) if c == "diag" else [c]
    rows = []
    for target in args.targets:
        ds, domain = target.split(":")
        test_df = data.select(data.load_manifest(ds), [domain], "test", args.limit)
        conditions = [("clean", 0)] + [(c, s) for c in names for s in args.severities]
        for corr, sev in conditions:
            logits, labels = predict(model, test_df, device, size, corr if sev else None, sev,
                                     args.batch_size, args.workers, args.tta)
            np.savez_compressed(out_dir / "logits" / f"{ds}-{domain}__{corr}__s{sev}{tag}.npz",
                                logits=logits, labels=labels)
            row = {"run": args.run, "tag": args.tag or "main", "tta": args.tta or "none",
                   "target": target, "in_domain": ds == targs["dataset"] and
                   (not targs["domains"] or domain in targs["domains"]),
                   "corruption": corr, "severity": sev, "n": len(labels), "cracks": int(labels.sum()),
                   "temperature": T, **score(logits, labels, T, qhat, qhat_cls)}
            rows.append(row)
            print(f"{target:20s} {corr:15s} s{sev}  acc {row['accuracy']:.4f}  recall {row['crack_recall']:.4f}"
                  f"  review@1% {row['review_at_miss1']:.3f}")
    out_csv = out_dir / f"summary{tag}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
