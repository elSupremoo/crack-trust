# crack-trust: robust and selective concrete crack detection for infrastructure inspection

A small, fully reproducible study that asks three questions about automated crack detection. **How fast does a standard detector fail under the conditions real inspection photos are taken in, does it
transfer to new structures and cameras, and can it tell when a photo should go to a human inspector?**
Every number below comes from the scripts in this repository (`results/*/summary*.csv`, collected into
`results/tables.md`), and the trained weights will be published.

> **In progress (December 2026).** The results below are on the Özgenel concrete dataset. The
> cross-structure tests on SDNET2018 (bridge decks, walls, pavements) are next. The full plan is in [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md);
> the dated lab notebook, including corrections, is [`docs/LOG.md`](docs/LOG.md).

## At a glance

| Question | Answer so far (ResNet-18, 3 seeds, 6,000 test images) |
|---|---|
| Which field conditions break a crack detector? | Not blur, compression or low resolution, which leave it finding 98-100% of cracks even at the worst severity. **Haze breaks it.** It finds 65 ± 4% of cracks at severity 4 and 13 ± 10% at severity 5. |
| How does it fail? | Silently. Under haze it never raises a false alarm and simply stops seeing cracks. Low light is unstable, with one seed missing cracks and another calling every dark photo a crack. |
| How many photos must a person review to keep missed cracks at or below 1%? | None on clean photos, 51 ± 2% under haze at severity 4 and 78 ± 14% at severity 5. |
| Can the model flag its own mistakes? | Mostly yes. Conformal sets calibrated only on clean photos come out *empty* for 97% of the cracks it misses at haze severity 4, but 3-12% of missed cracks still get a confident, wrong "no crack". |
| Why does haze break it? | Not brightness and not darkness, since brightening or darkening alone costs nothing. It is the loss of contrast *relative to the surface's brightness*. Low light fails differently, through noise against a dim signal. |
| Can it be fixed? | Training with lighting variation brings haze recall back to 99.7% with no loss on clean photos. Stretching contrast at test time does not, because it finds every crack only by calling 71% of uncracked surfaces cracked. |
| Does the architecture matter? | A lot. EfficientNet-B0 misses almost every crack at the mildest noise or darkening. ResNet-50 is the most robust of the four tested. |
| Does it transfer to bridge decks, walls and pavements? | Pending (SDNET2018). |

## Motivation

Bridge, pavement and building inspections increasingly start with photographs from drones, phones and
vehicle-mounted cameras, and crack classifiers routinely report accuracy above 99% on benchmark crops. Those
numbers come from clean, in-focus, well-lit images split at random from a single dataset. Field photos are
blurred by motion, compressed for upload, taken in haze, glare or shade, and come from structures and cameras
the model never saw. An inspection model that misses cracks in those conditions is dangerous if nobody knows
when to stop trusting it.

In an earlier project ([geo-trust](https://github.com/elSupremoo/geo-trust)) I measured how image
degradation breaks a vision model and whether its confidence can decide when to abstain. This study asks the
same questions where the stakes are physical. Which degradations hurt crack detection most, how much of the
benchmark accuracy survives a change of structure or dataset, and what share of photos a human inspector would
have to review to keep missed cracks below a target? The goal is a careful measurement, and no new state of the art is claimed.

## Setup

| | |
|---|---|
| Data | [Özgenel (2019)](https://doi.org/10.17632/5y9wdsg2zt.2) concrete crack images, 40,000 crops from building surfaces, CC BY 4.0; [SDNET2018](https://doi.org/10.15142/T3TD19) (Dorafshan, Thomas and Maguire), about 56,000 crops of bridge decks, walls and pavements, CC BY 4.0. Details, checksums and the leakage caveat in [`docs/DATA.md`](docs/DATA.md). |
| Splits | 70 / 15 / 15 within each structure type and label, seed 0. SDNET2018 is split by source photograph. Özgenel's file names do not identify the source photograph, so its split is per image and its clean in-domain accuracy is optimistic. |
| Models | torchvision ResNet-18 (main, 3 seeds), ResNet-50, ConvNeXt-Tiny, EfficientNet-B0, ImageNet-pretrained, fully fine-tuned with a two-class head; 224 px, flips and rotations, AdamW, one-cycle schedule, bf16, 5 epochs, best checkpoint by validation loss. |
| Corruptions | Seven field degradations at five fixed severities, applied to test images only: out-of-focus blur, motion blur, JPEG compression, low light with shot noise, sensor noise, downscaling (distance), haze or glare. Parameters were fixed before any model was evaluated. See the grid below and `src/cracktrust/corruptions.py`. |
| Uncertainty | Temperature scaling and ECE; risk-coverage curves and AURC; the share of photos a person must review to keep missed cracks at or below 1% and 5% of all cracks; split conformal sets (marginal and class-conditional, 90% target) calibrated on the training domain's clean validation data only. |

![The seven corruptions at five severities on one test crack](figures/corruptions.png)

## Results so far

All results in this section are ResNet-18 on the Özgenel test split (3,000 cracked and 3,000 uncracked
crops), mean ± standard deviation over three training seeds, unless noted.

### 1. Haze, not blur, is what breaks it

Crack recall (% of cracks found).

| Corruption | Severity 3 | Severity 4 | Severity 5 |
|---|---|---|---|
| Out-of-focus blur | 100.0 ± 0.0 | 99.8 ± 0.1 | 99.4 ± 0.3 |
| Motion blur | 99.9 ± 0.1 | 99.5 ± 0.1 | 98.3 ± 0.6 |
| JPEG compression | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.1 |
| Downscaling | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.0 |
| Sensor noise | 99.8 ± 0.2 | 99.1 ± 0.9 | 97.1 ± 2.4 |
| Low light | 98.4 ± 1.1 | 95.3 ± 4.0 | 79.5 ± 21.9 |
| **Haze** | **95.7 ± 0.6** | **65.2 ± 4.3** | **13.4 ± 10.3** |

Clean accuracy is 99.97-99.98% for every seed. Under haze the errors are all missed cracks, and specificity stays at
99.97-100%. Low light is unstable across seeds, hence the large standard deviation. At severity 5 one seed
finds 56% of cracks with no false alarms, while another calls all 3,000 uncracked photos cracked.
ResNet-50 (one seed) holds up better but still fails under haze, with recall of 79.5% at severity 4 and 41.3% at severity 5.

![Crack recall versus severity for each corruption](figures/recall_vs_severity.png)

### 2. The cost in human review

If the model decides the photos it is most confident about and a person reviews the rest, this is the
smallest share of photos the person must review so that missed cracks stay at or below 1% of all cracks.

| | Severity 3 | Severity 4 | Severity 5 |
|---|---|---|---|
| Haze | 7.8 ± 1.8% | 50.7 ± 1.8% | 77.8 ± 13.8% |
| Low light | 1.0 ± 0.9% | 8.4 ± 7.6% | 27.3 ± 24.1% |
| Every other corruption | 0% | 0-0.2% | 0-3.5% |

![Share of photos sent to a person to keep missed cracks at or below 1%](figures/review_rate.png)

### 3. Conformal sets flag most of the misses, by coming out empty

The class-conditional conformal sets never hold both labels, because the validation data is so cleanly separated
that the thresholds are strict, and on clean test photos 9.6% of sets are simply empty, which is how the
90% target is met. Under haze the empty sets grow, and they fall on the photos the model gets wrong
(`scripts/analyze_conformal.py`).

| Condition | Missed cracks (of 3,000) | Missed cracks with an empty set (flagged) | Missed cracks with a confident "no crack" (silent) | Photos flagged |
|---|---|---|---|---|
| Clean | 0 | - | - | 9.6% |
| Haze, severity 3 | 130 | 98.9% | 1.1% | 45.7% |
| Haze, severity 4 | 1,043 | 96.8% | 3.2% | 52.3% |
| Haze, severity 5 | 2,597 | 88.2% | 11.8% | 52.6% |

A threshold set on clean photos alone still catches nearly every miss under moderate haze, at the price of
flagging about half of all photos. The silent misses that remain under heavy haze are the dangerous part.

### 4. What the model looks at

Grad-CAM for the crack class on four fixed test cracks. On clean photos the map covers the whole crack. As
haze rises it shrinks onto the darkest remaining stretch, and once nothing is dark enough the prediction
collapses, even when the crack is still easy to see (third row, haze severity 4, p(crack) = 0.03). A thin,
very dark crack survives haze severity 5 (second row, p = 0.90).

![Grad-CAM maps on clean, hazy and dark versions of four test cracks](figures/gradcam.png)

### 5. Why haze breaks it

Haze and low light were split into their ingredients at the same strengths (ResNet-18 seed 0, crack recall).

| Degradation | Severity 3 | Severity 4 | Severity 5 |
|---|---|---|---|
| Haze | 96.1 | 62.8 | 5.9 |
| Haze's contrast loss only (mean brightness kept) | 98.1 | 83.8 | 42.6 |
| Haze's brightening only (contrast kept) | 100.0 | 100.0 | 100.0 |
| Low light | 97.9 | 92.3 | 56.4 |
| Low light without its noise (plain darkening) | 99.9 | 99.9 | 100.0 |
| Low light's contrast loss with brightness kept | 83.8 | 51.7 | 12.6 |

![Haze and low light split into their parts](figures/decomposition.png)

Brightening alone and darkening alone cost nothing. Losing contrast does, and haze, which loses contrast
*and* brightens, is worse than either part. Plain darkening keeps the crack exactly as dark *relative to its
surroundings*, and the model is fine with it. Plotted against that relative contrast (standard deviation over
mean of luminance), haze and both contrast-only variants fall on one curve, with detection falling off below
about 0.06-0.1. Low light does not follow it. Its failures come from noise against a dim signal. The predictions
for these experiments were written in [`docs/LOG.md`](docs/LOG.md) before the runs. The relative-contrast
explanation came after seeing the first panel below and is labelled as such.

![Crack recall versus absolute and relative contrast](figures/contrast_vs_recall.png)

### 6. Two fixes, one that works

ResNet-18, three seeds.

| | Clean accuracy | Clean specificity | Haze s4 recall | Haze s5 recall | Low light s5 recall |
|---|---|---|---|---|---|
| Baseline | 100.0 | 99.9 | 65.2 | 13.4 | 79.5 |
| Contrast stretched at test time (1st-99th percentile) | 64.7 | **29.4** | 100.0 | 100.0 | 96.5 |
| Trained with lighting variation (contrast 0.25-1.0, brightness ±60, mild noise) | 99.9 | 99.9 | 99.9 | 99.7 | 95.1 |

Stretching contrast at test time finds every crack only because the model now calls most surfaces cracked. Stretching amplifies ordinary concrete texture until it looks like cracking. Training with lighting variation
fixes haze and most of the low-light loss with no cost on clean photos. The caveat is that its contrast range
covers the haze tested here, so this is robustness to a degradation the model saw in training. The SDNET2018
tests will show whether it carries over to new structures and cameras.

![Recall and specificity for the baseline and both fixes](figures/fixes.png)

### 7. Architecture

At severity 5 (seed 0), haze leaves crack recall at 5.9, 41.3, 25.0 and 33.6% for ResNet-18, ResNet-50, ConvNeXt-Tiny and EfficientNet-B0, and low light at 56.4, 100.0, 30.0 and 0.0%. EfficientNet-B0 already misses 99.6% of cracks at
the mildest darkening and 97% at the mildest sensor noise, while staying near-perfect on clean photos. A clean
test score says nothing about which of these behaviours a model has.

## Limitations

* **In-domain only so far.** All results above train and test on Özgenel, whose split cannot be made by
  source photograph, so clean accuracy is optimistic. The cross-structure tests on SDNET2018 are the real
  measure and are pending.
* **Synthetic corruptions.** The degradations are applied to 224 px crops with fixed parameters. Real haze,
  glare and low light differ from these models of them.
* **Classification of crops.** The model labels small crops as cracked or not. It does not locate or measure
  cracks in whole photographs.
* **Seeds and backbones.** Three seeds for ResNet-18 and for the lighting-variation fix. One seed for the
  other backbones and for the decomposition.
* **The working fix was trained on a similar degradation.** The lighting variation used in training covers
  the haze tested. Whether it helps on unseen conditions is what the SDNET2018 tests will show.

## Reproduce

Python 3.13, a CUDA GPU (developed on an RTX 5070, 12 GB), about 5-8 GB of disk.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_data.py      # Özgenel from Mendeley Data, SHA-256 verified
#   SDNET2018: download by hand from https://digitalcommons.usu.edu/all_datasets/48/ to data/raw/SDNET2018.zip
python scripts/download_data.py --verify
python scripts/prepare_data.py       # extract, manifests, group-level splits
python -m pytest                     # 89 unit tests: corruptions, selective prediction, calibration, conformal sets
python scripts/train.py --dataset ozgenel --arch resnet18 --seed 0 --name oz_resnet18_s0
python scripts/evaluate.py --run oz_resnet18_s0 --targets ozgenel:concrete --corruptions all
bash scripts/run_followups.sh        # remaining seeds and backbones, diagnostics, tables and figures
python scripts/analyze_conformal.py  # conformal flag analysis
```

Each training run writes `runs/<name>/record.json` (arguments, data counts, best validation metrics, timing,
environment). Each evaluation writes the raw logits and `results/<name>/summary.csv`, so every table and
figure can be rebuilt without a GPU (`make_tables.py`, `make_figures.py`).

| | |
|---|---|
| Hardware | NVIDIA GeForce RTX 5070 (12 GB), Windows 11 |
| Software | Python 3.13, torch 2.11.0+cu128, torchvision 0.26.0, numpy, pandas, OpenCV 5.0, Pillow, matplotlib |
| Time | ResNet-18 trains in about 2.5 minutes (5 epochs, 28,000 images), and a 36-condition sweep over 6,000 test images takes a few minutes |

## Layout

| Path | Purpose |
|---|---|
| `src/cracktrust/corruptions.py` | the seven field degradations (fixed parameters), diagnostic decompositions, autocontrast |
| `src/cracktrust/data.py` | dataset indexing, group-level splits, the PyTorch dataset, training-time lighting variation |
| `src/cracktrust/models.py` | torchvision backbones with a two-class head |
| `src/cracktrust/selective.py` | temperature scaling, ECE, AUROC, risk-coverage, AURC, review rate for a target miss rate |
| `src/cracktrust/conformal.py` | split conformal sets, marginal and class-conditional |
| `scripts/` | download, prepare, train, evaluate, analyses (Grad-CAM, contrast, conformal flags), tables, figures, weight release |
| `docs/` | data sources and licenses, experiment plan, release plan, lab notebook |
| `results/` | per-run summaries, `tables.md`, `all_summaries.csv`, `conformal_flags.csv` |
| `figures/` | the plots above |
| `MODEL_CARD.md` | template for the released weights |

## License and attribution

The code is MIT licensed, copyright Supreme Dallakoti (see `LICENSE`). Released weights will be CC BY 4.0 (see
[`docs/RELEASE.md`](docs/RELEASE.md)).

Both datasets are CC BY 4.0. No images are redistributed here except the single test crop in
`figures/corruptions.png` and the four in `figures/gradcam.png` (all from Özgenel's dataset), which are
adaptations shared under CC BY 4.0.

```
@misc{ozgenel2019,
  author    = {{\"O}zgenel, {\c{C}}a{\u{g}}lar F{\i}rat},
  title     = {Concrete Crack Images for Classification},
  year      = {2019},
  publisher = {Mendeley Data},
  version   = {2},
  doi       = {10.17632/5y9wdsg2zt.2}
}

@article{sdnet2018,
  author  = {Dorafshan, Sattar and Thomas, Robert J. and Maguire, Marc},
  title   = {{SDNET2018}: An annotated image dataset for non-contact concrete crack detection using deep
             convolutional neural networks},
  journal = {Data in Brief},
  volume  = {21},
  pages   = {1664--1668},
  year    = {2018},
  doi     = {10.1016/j.dib.2018.11.015}
}
```
