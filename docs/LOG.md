# Lab notebook

Dated entries, newest last. What was done, what was decided and why, and anything surprising.

## 2026-12-12

**Goal.** A small study of concrete crack detection under field conditions, asking how fragile a
standard detector is to the degradations inspection photos meet, whether it transfers across
structures and cameras, and when it should hand a photo to a human inspector. Follows the approach of
geo-trust (robustness, selective prediction, conformal sets under shift), applied to infrastructure
inspection.

**Datasets.** Chose two CC BY 4.0 datasets so the trained weights can be published:
Özgenel (2019) for building concrete and SDNET2018 for bridge decks, walls and pavements. Looked at
RDD2022 (road damage, six countries, 13.3 GB) but neither its figshare record nor its repository states
a data license, so it is out for now. CRACK500 and DeepCrack were dropped for the same reason.

**Download.** Özgenel downloaded from Mendeley Data's public file link; SHA-256 matches the value
Mendeley publishes. Extracted with Windows' built-in `tar.exe` (libarchive reads RAR), giving 20,000 Positive
and 20,000 Negative images, 326 MB. SDNET2018's DigitalCommons link refuses scripted downloads, so it is
a manual browser download (`docs/DATA.md`).

**Splits.** Özgenel's file names do not identify the 458 source photographs, so its split is per image
and in-domain numbers will be optimistic. Noted in `docs/DATA.md`. SDNET2018 will be split by source
photograph.

**Pipeline.** Wrote corruptions (7 types x 5 severities, fixed parameters), dataset and manifests,
training, evaluation with temperature scaling, selective prediction (AURC, review rate for a target miss
rate) and split conformal sets (marginal and class-conditional). 59 unit tests pass.

**Smoke test** (not a result, just 2,000 training images, 2 epochs, ResNet-18 and 600 test images). Validation
accuracy 99.6% after one epoch, as expected for Özgenel. Under motion blur at severity 5 accuracy fell
to 97.3% and crack recall to 94.7%. Under low light at severity 5 the model called almost every crack
"no crack" (recall 0.3%), and keeping missed cracks under 1% would require a person to review 55% of
photos. Worth checking in the full runs whether this holds, and whether it is the darkness, the added
noise or both.

## 2026-12-12. First full run, E1-E2 for ResNet-18 seed 0

**Training** (`runs/oz_resnet18_s0`). 28,000 training images, 5 epochs, 2.3 minutes on the RTX 5070.
Best epoch 5, with validation accuracy 99.92% and crack recall 99.93%. The temperature fitted on validation was 1.01
(already calibrated in-domain).

**Corruption sweep** on the 6,000-image Özgenel test split (`results/oz_resnet18_s0/summary.csv`):

* Blur, JPEG and downscaling barely matter, and accuracy stays at or above 99.1% even at severity 5
  (motion blur severity 5 is the worst of these, crack recall 98.5%).
* **Loss of contrast is what breaks it.** Haze at severity 4 gives accuracy 81.4% and crack recall 62.8%, and at severity 5 accuracy 53.0% and crack recall 5.9%. Low light at severity 5 gives accuracy 78.2% and crack recall 56.4%. Sensor noise at severity 5 leaves crack recall at 96.1%.
* **The failures are one-sided.** Specificity stays at 99.97-100% in every condition, so the model never
  raises false alarms, it silently stops seeing cracks. For inspection that is the dangerous direction.
* **Review burden.** To keep missed cracks at or below 1% of all cracks, a person would have to review
  49.6% of photos under haze severity 4, 73.3% under haze severity 5 and 45.8% under low light
  severity 5 (0% on clean images).
* **Calibration breaks with it.** ECE rises from 0.0003 clean to 0.12 (haze 4, low light 5) and 0.44
  (haze 5).
* **Conformal sets.** Class-conditional sets at a 90% target cover 89.8% of cracks on clean test images,
  as promised. Under haze the crack coverage falls to 11.0% (severity 3), 0.1% (4) and 0.0% (5). The
  sets are always singletons (ambiguous rate 0 in every condition), because the near-perfect validation data
  gives a tiny threshold, so the sets never say "unsure", even when they are wrong.

**Smoke test correction.** The smoke run (2,000 images, 2 epochs) showed crack recall of 0.3% under
low light severity 5. The full model reaches 56.4%. The smoke model was undertrained. Only full runs
count.

**Hypothesis to test.** Haze and low light both shrink the contrast between the dark crack line and the
surface, while blur and JPEG keep it. The model may rely on absolute darkness rather than shape. Checks:
(1) the same sweep on SDNET2018, (2) a brightness-only variant of low light without added noise,
(3) contrast normalization at test time, (4) corruption augmentation in training (E7).

**Caveats.** One seed, in-domain only, and Özgenel's per-image split is optimistic. Next are seeds 1 and 2
and the other three backbones (E1-E2), then SDNET2018 once it is downloaded.

## 2026-12-12. Grad-CAM, and predictions before the follow-ups

**Grad-CAM** (`figures/gradcam.png`, ResNet-18 seed 0, four fixed crack test crops). On clean images
the map covers the whole crack. As haze increases the map shrinks onto the darkest remaining stretch of
the crack, and once no stretch is dark enough p(crack) collapses. One crack that is still plainly
visible at haze severity 4 gets p(crack) = 0.03. A thin, very dark crack survives haze severity 5
(p = 0.90). Low light keeps the map on the crack longer, but confidence drops at severity 5.

**Predictions, written before running D1-D3:**

1. D1 (decomposition). Contrast-only degradation (`contrast_haze`, `contrast_dark`) reproduces most of
   the recall loss of haze and low light. Brightness-only shifts (`shift_haze`, `shift_dark`) cost
   little. Noise-free `darken` costs less than `low_light`.
2. D2 (test-time autocontrast) recovers most of the haze loss, since haze is a near-linear contrast
   change that a percentile stretch undoes. Helps less for low light, where the stretch also amplifies
   noise. Costs nothing on clean images.
3. D3 (training with lighting variation) closes much of the haze and low-light gap with little or no
   clean cost, but may lose some robustness to noise.
4. Contrast analysis. Recall-versus-RMS-contrast curves for haze, contrast-only and low light lie close
   together, with recall falling sharply below some contrast level.

The batch is `scripts/run_followups.sh` (remaining E1-E2 seeds and backbones, then D1-D4).

## 2026-12-12. Three seeds and ResNet-50, batch stopped

The follow-up batch was stopped partway by the machine running low on memory (system-wide, not an
error in the scripts). ResNet-18 seeds 1 and 2 and ResNet-50 seed 0 finished, each with the full sweep.
ConvNeXt-Tiny (partial run deleted), EfficientNet-B0 and D1-D4 did not. Batch scripts now use 2
data-loader workers by default (`WORKERS` to change) to use less memory.

**Seeds (ResNet-18, mean ± sd over 3 seeds, crack recall):**

* Haze is consistent across seeds, at 95.7 ± 0.6% at severity 3, 65.2 ± 4.3% at severity 4,
  13.4 ± 10.3% at severity 5. The review rate for a 1% miss rate is 7.8 ± 1.8%, 50.7 ± 1.8%, 77.8 ± 13.8%.
* **Low light is not consistent**, at 79.5 ± 21.9% at severity 5 (seed 0 gave 56.4%. The other two seeds
  are much higher). The seed-0 low-light result was partly luck of the draw. Only haze is a robust
  failure so far. Corrected from the earlier entry.
* Blur, JPEG and downscaling stay at or above 98.3% recall at every severity for all seeds.

**ResNet-50 (seed 0)** is more robust, with haze recall 79.5% at severity 4 and 41.3% at severity 5, and low light 100% at severity 5. Haze still costs it heavily. One seed only.

## 2026-12-12. Two corrections, and what the conformal sets actually do

**Correction 1. Low light does not fail in one direction.** The first entry said specificity stays at
99.97-100% in every condition. That holds for haze in all three ResNet-18 seeds, but not for low light. At severity 5 seed 0 misses cracks (recall 56%, no false alarms), while seed 2 calls every dark photo a
crack (recall 100%, specificity 0%, all 3,000 uncracked photos flagged). Low light pushes the model off
its training distribution and which way it falls depends on the seed. Haze is the consistent,
one-sided failure.

**Correction 2. The conformal sets do warn, by coming out empty.** The earlier entry said the sets
"never say unsure, even when they are wrong". They never hold both labels, but that is the wrong place
to look. Because the validation data is almost perfectly separated, the class-conditional thresholds
are strict, and on clean test photos 9.6% of sets are empty (no label passes), which is how the 90%
target is met. Under shift the empty sets grow, and they land on the right photos.
`scripts/analyze_conformal.py` (`results/conformal_flags.csv`), mean over 3 seeds:

| Condition | Missed cracks (of 3,000) | Missed cracks with an empty set | Missed cracks with a confident "no crack" | Photos flagged |
|---|---|---|---|---|
| clean | 0 | - | - | 9.6% |
| haze s3 | 130 | 98.9% | 1.1% | 45.7% |
| haze s4 | 1,043 | 96.8% | 3.2% | 52.3% |
| haze s5 | 2,597 | 88.2% | 11.8% | 52.6% |
| low light s5 | 616 | 100% | 0% | 70.8% |

So a threshold calibrated only on clean photos still flags nearly every crack the model misses under
haze, at the cost of sending about half the photos to a person, which matches the 51% review rate
from confidence ranking at haze severity 4. The silent misses that remain, 3-12% of missed cracks under
heavy haze, are the real danger. Under low light the picture is muddier, since seed 2 raises 3,000 false alarms at
severity 5, so the flag fires on many photos for a different reason.

## 2026-12-12. Follow-ups D1-D4 against the predictions

Batch finished (`scripts/run_followups.sh`). Results in `results/tables.md`.

**Backbones (seed 0).** ConvNeXt-Tiny reaches 25.0% recall under haze severity 5 and 30.0% under low light severity 5.
EfficientNet-B0 is the outlier. Its crack recall falls to 0.4% at the mildest low light and 2.7% at the
mildest sensor noise, with specificity near 100%, so it calls every slightly dark or noisy crack "no
crack". ResNet-50 remains the most robust. Architecture matters as much as the corruption.

**Prediction 1 (decomposition) was partly right.**
* Brightness alone costs nothing (`shift_haze` and `shift_dark` keep 100% recall at every severity). Right.
* Noise-free darkening costs nothing either (`darken` stays at 100%), less than low light (56.4% at severity 5).
  Right, and more strongly than expected.
* Contrast alone explains part of haze, not most. Contrast-only haze gives 83.8% / 42.6% at severities 4 / 5,
  against haze 62.8% / 5.9%. Brightening, harmless alone, makes reduced contrast worse.
* Contrast-only "low light" (`contrast_dark`) is far worse than low light itself (12.6% vs 56.4% at
  severity 5). My decomposition was wrong for low light, because multiplying an image by p shrinks deviations and
  the mean together, so contrast relative to brightness is unchanged.

**Prediction 2 (test-time autocontrast) was wrong.** Recall becomes 100% under haze, but only because the
model now calls most surfaces cracked. Specificity on clean photos falls from 99.9% to 29.4% (± 21.3
over seeds). Stretching amplifies ordinary concrete texture until it looks like cracking. Not a fix. The
first version of `figures/fixes.png` showed recall only and made autocontrast look perfect. It now has a
specificity row.

**Prediction 3 (training with lighting variation) was right, with a caveat.** Clean accuracy 99.9%,
specificity 99.9%. Haze severity 5 recall 99.7%, low light severity 5 95.1%, noise severity 5 99.6%. The
worry about losing noise robustness was wrong. The caveat is that the training jitter (contrast 0.25-1.0, brightness
-60 to +60) covers the test haze family (haze severity 5 is contrast 0.28 plus brightening), so this is
robustness to a degradation the model was trained on, not to an unseen one. The cross-dataset tests on
SDNET2018 will be the real check.

**Prediction 4 (contrast curve) was wrong as stated.** Against absolute RMS contrast, haze and the
contrast-only variants fall on similar curves, but darkened images keep 100% recall at very low absolute
contrast. **Post-hoc, not predicted.** Plotting recall against *relative* contrast (std / mean of
luminance) puts haze, contrast-only haze and contrast-only darkening on one curve, with detection falling
below a relative contrast of about 0.06-0.1, while darkened images keep high relative contrast and are
detected. Low light does not follow this curve. Its dark, noisy images have high relative contrast but
lower recall, so its failure is noise against a dim signal. So there are two mechanisms, loss of relative contrast (haze) and noise (low light). This explanation was found after seeing the data and is labelled
as such in the figure.
