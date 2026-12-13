"""Upload a finished run to the Hugging Face Hub. Run by hand, only after the model card is filled in.

Usage:
    python scripts/publish_weights.py --run oz_resnet18_s0 --repo <hf-username>/crack-trust-resnet18-ozgenel \
        --card results/oz_resnet18_s0/MODEL_CARD.md [--private]

Converts runs/<run>/best.pt to model.safetensors, writes the SHA-256 next to it, and uploads the
weights, the model card (as README.md), record.json and results/<run>/summary.csv. Needs a token with
write scope (huggingface-cli login, or HF_TOKEN in the environment).
"""
import argparse
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust.paths import RESULTS, RUNS  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--card", required=True, help="filled-in model card (Markdown)")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    run_dir, res_dir = RUNS / args.run, RESULTS / args.run
    card = Path(args.card)
    if "{" in card.read_text(encoding="utf-8"):
        sys.exit(f"{card} still has {{PLACEHOLDERS}}; fill it in first")
    out = run_dir / "release"
    out.mkdir(exist_ok=True)
    state = torch.load(run_dir / "best.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    (out / "model.safetensors.sha256").write_text(sha256(out / "model.safetensors") + "\n")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    uploads = [(out / "model.safetensors", "model.safetensors"),
               (out / "model.safetensors.sha256", "model.safetensors.sha256"),
               (card, "README.md"),
               (run_dir / "record.json", "record.json"),
               (res_dir / "summary.csv", "summary.csv")]
    for local, remote in uploads:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=args.repo, repo_type="model")
        print(f"uploaded {remote}")
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
