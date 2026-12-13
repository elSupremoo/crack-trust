# Experiment plan

## Questions

1. **How fragile is a crack detector under field conditions?** Accuracy and crack recall under seven
   degradations that inspection photos actually meet (out-of-focus blur, motion blur from a drone or
   vehicle, JPEG compression, low light with sensor noise, plain sensor noise, distance or low
   resolution, and haze or glare), each at five severities.
2. **Does it transfer to new structures and new cameras?** Train on one dataset or structure type and
   test on the others, Özgenel building concrete versus SDNET2018 bridge decks, walls and pavements.
3. **Can it tell when to hand a photo to a person?** Calibration (ECE, temperature scaling),
   risk-coverage curves and AURC, and the share of photos a human must review to keep missed cracks at
   or below 1% or 5% of all cracks.
4. **Do conformal prediction sets keep their promise under shift?** Split conformal sets calibrated on
   in-domain validation data, measured on shifted and degraded test data, both on average and for the
   crack class alone (class-conditional calibration).

The emphasis is careful measurement rather than a state-of-the-art crack classifier.

## Protocol

* Backbones: ResNet-18 (main), ResNet-50, ConvNeXt-Tiny, EfficientNet-B0, ImageNet-pretrained
  (torchvision), two-class head, full fine-tuning.
* Training: 224 px, flips and 90-degree rotations, AdamW (lr 3e-4, weight decay 0.05), one-cycle
  schedule, bf16 autocast, batch 128, 5 epochs (more for SDNET if validation loss is still falling),
  best checkpoint by validation loss. Class-weighted loss for SDNET (about 15% cracked).
* Seeds: 3 seeds (0, 1, 2) for the main ResNet-18 runs; 1 seed for the other backbones unless their
  results are close enough to need more.
* Corruptions: applied at 224 px with fixed parameters (`src/cracktrust/corruptions.py`), a per-image
  seed from the file path, test sets only. Parameters were fixed before any model was evaluated.
* Calibration data: the validation split of the training domain only. Nothing about the test domains
  is used for fitting, temperature or conformal thresholds.
* Every run writes `runs/<name>/record.json`. Every evaluation writes `results/<name>/summary.csv` and
  the raw logits, so every table and figure can be regenerated without the GPU.

## Runs

| ID | Train on | Test on | Needs SDNET2018 | Command |
|---|---|---|---|---|
| E1 | Özgenel, 4 backbones (ResNet-18 x 3 seeds) | Özgenel test | no | `train.py --dataset ozgenel --arch <a> --seed <s> --name oz_<a>_s<s>` |
| E2 | E1 models | Özgenel test x 7 corruptions x 5 severities | no | `evaluate.py --run <run> --targets ozgenel:concrete --corruptions all` |
| E3 | Özgenel models | SDNET2018 deck, pavement, wall (clean + corrupted) | yes | `evaluate.py ... --targets sdnet2018:deck sdnet2018:pavement sdnet2018:wall` |
| E4 | SDNET2018, one structure at a time (deck, pavement, wall) | the other two structures and Özgenel | yes | `train.py --dataset sdnet2018 --domains deck --class-weights --name deck_resnet18_s0` |
| E5 | SDNET2018, all three structures | Özgenel (clean + corrupted) | yes | `train.py --dataset sdnet2018 --class-weights --name sdnet_resnet18_s0` |
| E6 | all of the above | selective prediction and conformal analysis from saved logits | - | `make_tables.py`, `make_figures.py` |
| E7 (optional) | Özgenel with random corruptions as training augmentation | as E2-E3 | yes | superseded by D3 |
| D1 | (E1 ResNet-18 seed 0) | haze and low light split into contrast-only, brightness-only and noise-free parts | no | `evaluate.py --corruptions diag --tag diag` |
| D2 | (E1 ResNet-18 seeds 0-2) | every corruption with test-time autocontrast (1st-99th percentile stretch) | no | `evaluate.py --corruptions all diag --tta autocontrast --tag tta` |
| D3 | Özgenel with generic lighting variation (contrast 0.25-1.0, brightness -60 to +60, mild noise), ResNet-18 seeds 0-2 | Özgenel test, all corruptions | no | `train.py --photometric --name oz_resnet18_photo_s<s>` |
| D4 | - | Grad-CAM maps; recall versus RMS contrast across degradations | no | `gradcam.py`, `analyze_contrast.py` |

## Outputs

* `results/tables.md`: every number in the README, generated from `results/*/summary.csv`.
* Figures: accuracy and crack recall versus severity per corruption. Risk-coverage curves clean versus
  shifted. Review rate needed for a 1% miss rate versus severity. A 4 x 4 transfer matrix (train domain
  x test domain). Conformal coverage (all images and cracks only) under each shift. The corruption grid
  (`figures/corruptions.png`, done).
* Released weights: the main models on the Hugging Face Hub with a model card (`docs/RELEASE.md`).
* Diagnostics: `figures/gradcam.png`, `figures/contrast_vs_recall.png`, `figures/decomposition.png`,
  `figures/fixes.png`.

Run `scripts/run_e1_e2.sh` then `scripts/run_followups.sh` (which calls it first).

## Status

| Part | State |
|---|---|
| Data, pipeline, unit tests | done |
| E1-E2 on Özgenel (ResNet-18 x 3 seeds, ResNet-50) | done |
| E1-E2 ConvNeXt-Tiny and EfficientNet-B0; D1-D4 | done |
| E3-E5 (cross-structure and cross-dataset) | waiting for the SDNET2018 download |
| Write-up, model cards, weight release | after E3-E5 |

## Compute

Measured on an RTX 5070 (12 GB), ResNet-18 trains on the 28,000 Özgenel training images in about
2.5 minutes for 5 epochs. Each run's exact time is in its `record.json`. A full corruption sweep on one
test set is 36 passes over 6,000 images.
