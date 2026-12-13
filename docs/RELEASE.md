# Releasing the trained weights

The main models will be published on the Hugging Face Hub, one model repository per training setup,
each with a model card (template: `MODEL_CARD.md`), the checkpoint, its `record.json` and the
evaluation summary.

## What gets released

| Model | Trained on | Why |
|---|---|---|
| `crack-trust-resnet18-ozgenel` | Özgenel (seed 0) | main in-domain model |
| `crack-trust-resnet18-sdnet` | SDNET2018, all three structures (seed 0) | main cross-structure model |
| others | if a result in the README depends on them | reproducibility |

Weights are saved as `safetensors` at release time (converted from `best.pt`), with the SHA-256 of
each file listed in the model card.

## Licensing

* Code: MIT.
* Weights: CC BY 4.0, matching the training data. Both datasets are CC BY 4.0, which permits
  publishing models trained on them provided the datasets are credited and changes are indicated. The
  model card credits both, with citations.
* The backbones start from torchvision's ImageNet-pretrained weights. torchvision notes that
  pretrained weights may carry terms from the data they were trained on. The model card says the
  weights are intended for research and education and points to torchvision's note.

## Steps

1. Finish the evaluation for the model, copy `MODEL_CARD.md` to `results/<run>/MODEL_CARD.md`, fill in
   every `{PLACEHOLDER}` from `results/<run>/summary.csv`, and delete the attribution line for the dataset
   the model was not trained on.
2. Create a Hugging Face account and an access token with write scope. Log in with
   `huggingface-cli login` (or set `HF_TOKEN`). The token stays on this machine and is never committed.
3. `python scripts/publish_weights.py --run <run> --repo <hf-username>/<model-name>`
   (uploads `model.safetensors`, `README.md` from the filled model card, `record.json`, `summary.csv`).
4. Add the model links to the repository README.

Nothing is uploaded until step 3 is run by hand.
