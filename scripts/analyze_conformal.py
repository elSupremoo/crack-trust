"""Do conformal prediction sets warn about the cracks the model misses?

Class-conditional split conformal sets are calibrated on the training domain's clean validation data
(90% target). A set can hold one label, both labels ("unsure") or neither (empty: the photo looks less
like either class than anything seen in calibration). For every missed crack, this counts whether its
set was empty (flagged for review) or held only "no crack" (a confident, silent miss), and how many
photos the empty-set flag sends to review in total.

Usage:
    python scripts/analyze_conformal.py [--runs oz_resnet18_s0 oz_resnet18_s1 oz_resnet18_s2]

Writes results/conformal_flags.csv and prints a summary.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust import conformal, selective  # noqa: E402
from cracktrust.paths import RESULTS  # noqa: E402

NAME = re.compile(r"^(?P<target>.+?)__(?P<corr>[a-z_]+)__s(?P<sev>\d)\.npz$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["oz_resnet18_s0", "oz_resnet18_s1", "oz_resnet18_s2"])
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()
    rows = []
    for run in args.runs:
        logits_dir = RESULTS / run / "logits"
        cal = np.load(logits_dir / "calibration.npz")
        T = selective.fit_temperature(cal["logits"], cal["labels"])
        q = conformal.calibrate(selective.softmax(cal["logits"], T), cal["labels"], args.alpha, by_class=True)
        for f in sorted(logits_dir.glob("*.npz")):
            m = NAME.match(f.name)
            if not m:  # calibration file and tagged variants
                continue
            z = np.load(f)
            p, y = selective.softmax(z["logits"], T), z["labels"]
            sets = conformal.predict_sets(p, q)
            empty = sets.sum(axis=1) == 0
            missed = (y == 1) & (p.argmax(axis=1) == 0)
            false_alarm = (y == 0) & (p.argmax(axis=1) == 1)
            silent = missed & sets[:, 0] & ~sets[:, 1]
            n_missed = int(missed.sum())
            rows.append({
                "run": run, "target": m["target"], "corruption": m["corr"], "severity": int(m["sev"]),
                "cracks": int((y == 1).sum()), "missed": n_missed, "false_alarms": int(false_alarm.sum()),
                "missed_flagged": float(empty[missed].mean()) if n_missed else float("nan"),
                "missed_silent": float(silent[missed].mean()) if n_missed else float("nan"),
                "flag_rate": float(empty.mean()),
                "flag_rate_correct": float(empty[p.argmax(axis=1) == y].mean()),
            })
    df = pd.DataFrame(rows).sort_values(["corruption", "severity", "run"])
    df.to_csv(RESULTS / "conformal_flags.csv", index=False)
    show = df[df["corruption"].isin(["clean", "haze", "low_light"])]
    g = show.groupby(["corruption", "severity"]).agg(
        missed=("missed", "mean"), missed_flagged=("missed_flagged", "mean"),
        missed_silent=("missed_silent", "mean"), flag_rate=("flag_rate", "mean"),
        false_alarms=("false_alarms", "mean"))
    print(g.round(3).to_string())
    print(f"wrote {RESULTS / 'conformal_flags.csv'}")


if __name__ == "__main__":
    main()
