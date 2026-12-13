# Data

Two openly licensed concrete-crack datasets. Both are CC BY 4.0, which allows training on them and
publishing the trained weights as long as the datasets are credited and changes are noted.

| | Özgenel (2019) | SDNET2018 |
|---|---|---|
| Full name | Concrete Crack Images for Classification, version 2 | SDNET2018: an annotated image dataset for non-contact concrete crack detection |
| Creators | Çağlar Fırat Özgenel (Middle East Technical University) | Sattar Dorafshan, Robert J. Thomas, Marc Maguire (Utah State University) |
| DOI | [10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2) (Mendeley Data) | [10.15142/T3TD19](https://doi.org/10.15142/T3TD19) (USU DigitalCommons) |
| License | CC BY 4.0 (stated in the Mendeley record) | CC BY 4.0 (stated in the DigitalCommons record) |
| Content | 40,000 RGB crops, 227 x 227 px, from photos of concrete surfaces on METU campus buildings; 20,000 crack, 20,000 no crack | About 56,000 crops, 256 x 256 px, from photos of bridge decks (D), walls (W) and pavements (P), each labelled cracked or uncracked; roughly 15% cracked |
| Archive | `Concrete Crack Images for Classification.rar`, 241.4 MB | `SDNET2018.zip` (size not listed on the record; expected well under 1 GB) |
| How to get it | `python scripts/download_data.py` (verified against Mendeley's SHA-256) | Manual download, see below |

## Getting SDNET2018

USU DigitalCommons serves the archive to browsers but not to scripted downloads, so:

1. Open https://digitalcommons.usu.edu/all_datasets/48/ in a browser and click **Download**.
2. Save the file as `data/raw/SDNET2018.zip` in this repository.
3. Run `python scripts/download_data.py --verify` to record its SHA-256 in `data/checksums.json`,
   then `python scripts/prepare_data.py`.

## Checksums

`data/checksums.json` holds the SHA-256 of every archive used. Özgenel's matches the value Mendeley publishes (`08d7dc505a4f5a0330cee2fa2a1ae4b5b4f98bcffd0549b774caf7959bb1f02f`).

## Layout after preparation

```
data/
  raw/          archives as downloaded (gitignored)
  extracted/    ozgenel/{Positive,Negative}/*.jpg, sdnet2018/{D,P,W}/{C*,U*}/*.jpg (gitignored)
  processed/    manifest_ozgenel.csv, manifest_sdnet2018.csv (path, label, dataset, domain, group, split)
  checksums.json
```

## Splits and leakage

Splits are 70 / 15 / 15 (train / validation / test), drawn separately within each domain and label,
with seed 0.

* **SDNET2018.** Each 256 px crop comes from one of about 230 larger photographs. Crops of the same
  photograph look alike, so a random split would put near-duplicates on both sides. Splits are made by
  source photograph where the file name identifies it (`<photo>-<crop>.jpg`). The group column records
  this, and `prepare_data.py` prints the number of groups.
* **Özgenel.** Its 40,000 crops come from 458 high-resolution photographs, but the file names are plain
  sequence numbers, so the source photograph cannot be recovered and the split is per image. In-domain
  accuracy on Özgenel is therefore likely optimistic. The cross-dataset tests on SDNET2018 are the
  fair measure of generalization, and the README says so wherever Özgenel numbers appear.

## Considered and not used

* **RDD2022** (multi-national road damage detection, 47,420 images from six countries, 13.3 GB on figshare) is the most relevant dataset for pavement work, but neither the figshare record nor the
  project repository states a data license (the repository's MIT license covers its code). Weights
  trained on it could not be published with confidence, so it is left out for now. It is a candidate for
  evaluation-only experiments if its license is confirmed.
* **CRACK500, DeepCrack** (pixel-level crack segmentation) have no clear license.

## Disk use

| Item | Size |
|---|---|
| Özgenel archive + extracted images | 0.24 GB + 0.33 GB (measured) |
| SDNET2018 archive + extracted images | about 1-1.5 GB (estimate) |
| Pretrained backbones cached by torchvision | about 0.3 GB for all four architectures |
| Checkpoints | 45 MB (ResNet-18) to 110 MB (ConvNeXt-Tiny) per file; `best.pt` and `last.pt` per run |
| Logits and summaries | under 0.5 GB for the full plan |
| **Total for the full plan** | **about 5-8 GB** |
