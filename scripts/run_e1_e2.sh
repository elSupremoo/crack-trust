#!/usr/bin/env bash
# E1-E2 on Ozgenel: ResNet-18 seeds 1-2 and the other three backbones (seed 0), each followed by the
# full corruption sweep on the Ozgenel test split. Seed 0 ResNet-18 is run separately. Finished steps
# are skipped, so the script can be rerun after an interruption. WORKERS sets data-loader workers.
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-2}"
runs=("resnet18 1" "resnet18 2" "resnet50 0" "convnext_tiny 0" "efficientnet_b0 0")
for spec in "${runs[@]}"; do
  read -r arch seed <<< "$spec"
  name="oz_${arch}_s${seed}"
  [ -f "runs/${name}/record.json" ] || \
    python scripts/train.py --dataset ozgenel --arch "$arch" --seed "$seed" --epochs 5 --workers "$W" --name "$name"
  [ -f "results/${name}/summary.csv" ] || \
    python scripts/evaluate.py --run "$name" --targets ozgenel:concrete --corruptions all --workers "$W"
done
