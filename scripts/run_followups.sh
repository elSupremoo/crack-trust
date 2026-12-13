#!/usr/bin/env bash
# Everything that needs only the Ozgenel data, in order:
#   E1-E2  remaining seeds and backbones with the field corruption sweep
#   D1     haze and low light split into contrast, brightness and noise (ResNet-18 seed 0)
#   D2     test-time autocontrast on every corruption (ResNet-18 seeds 0-2)
#   D3     training with lighting variation (ResNet-18 seeds 0-2), full sweep
#   D4     Grad-CAM figure, contrast analysis, tables and figures
# Finished steps are skipped, so the script can be rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-2}"

bash scripts/run_e1_e2.sh

[ -f results/oz_resnet18_s0/summary_diag.csv ] || \
  python scripts/evaluate.py --run oz_resnet18_s0 --targets ozgenel:concrete --corruptions diag --tag diag --workers "$W"

for seed in 0 1 2; do
  [ -f "results/oz_resnet18_s${seed}/summary_tta.csv" ] || \
    python scripts/evaluate.py --run "oz_resnet18_s${seed}" --targets ozgenel:concrete --corruptions all diag \
      --tta autocontrast --tag tta --workers "$W"
done

for seed in 0 1 2; do
  name="oz_resnet18_photo_s${seed}"
  [ -f "runs/${name}/record.json" ] || \
    python scripts/train.py --dataset ozgenel --arch resnet18 --seed "$seed" --epochs 5 --photometric --workers "$W" --name "$name"
  [ -f "results/${name}/summary.csv" ] || \
    python scripts/evaluate.py --run "$name" --targets ozgenel:concrete --corruptions all --workers "$W"
done

python scripts/gradcam.py --run oz_resnet18_s0
python scripts/analyze_contrast.py --run oz_resnet18_s0
python scripts/make_tables.py
python scripts/make_figures.py
