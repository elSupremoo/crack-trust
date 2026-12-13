---
license: cc-by-4.0
library_name: pytorch
tags:
  - image-classification
  - crack-detection
  - infrastructure-inspection
  - civil-engineering
---

# crack-trust: {MODEL_NAME}

A {ARCH} crack / no-crack classifier for 224 x 224 crops of concrete surfaces, released with the
[crack-trust](https://github.com/elSupremoo/crack-trust) study of robustness and selective prediction
for infrastructure inspection.

## Training

* Data: {TRAINING_DATA} (training split, seed 0; see the repository's `docs/DATA.md`).
* Backbone: torchvision {ARCH}, ImageNet-pretrained, fully fine-tuned with a two-class head.
* Recipe: 224 px, flips and 90-degree rotations, AdamW (lr 3e-4, weight decay 0.05), one-cycle
  schedule, bf16, batch 128, {EPOCHS} epochs, best checkpoint by validation loss. Full arguments in
  `record.json`.

## Evaluation

{RESULTS_TABLE}

Temperature for calibrated probabilities: {TEMPERATURE} (fitted on the training domain's validation
split).

## Intended use and limits

For research and education on automated inspection. Not for safety decisions on real structures
without a qualified inspector. The study's main finding is where this model fails: {MAIN_LIMITATION}.
Inputs are small crops; whole photographs must be tiled first.

## Usage

```python
import torch
from torchvision import models
from safetensors.torch import load_file

model = models.{ARCH}()
# replace the head as in src/cracktrust/models.py, then:
model.load_state_dict(load_file("model.safetensors"))
model.eval()
# input: 224x224 RGB, ImageNet normalization; output logits [no_crack, crack]
```

## Attribution

Trained on:

* Özgenel, Ç. F. (2019). *Concrete Crack Images for Classification* (Version 2). Mendeley Data.
  https://doi.org/10.17632/5y9wdsg2zt.2. CC BY 4.0.
* Dorafshan, S., Thomas, R. J., & Maguire, M. (2018). *SDNET2018: An annotated image dataset for
  non-contact concrete crack detection using deep convolutional neural networks.* Data in Brief, 21,
  1664-1668. Dataset: https://doi.org/10.15142/T3TD19. CC BY 4.0.

Images were resized to 224 px for training; no images are redistributed with the weights. The
ImageNet-pretrained starting weights come from torchvision, whose documentation notes that
pretrained weights may carry terms from their training data.

Weights: CC BY 4.0. Code: MIT. Author: Supreme Dallakoti.
