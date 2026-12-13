"""Extract the archives in data/raw/ and write manifests with group-level splits.

Usage:
    python scripts/prepare_data.py

Writes data/processed/manifest_ozgenel.csv and, if SDNET2018.zip is present,
data/processed/manifest_sdnet2018.csv, then prints image counts per domain, label and split.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cracktrust.data import assign_splits, index_ozgenel, index_sdnet  # noqa: E402
from cracktrust.paths import EXTRACTED, PROCESSED, RAW  # noqa: E402

OZ_RAR = RAW / "Concrete Crack Images for Classification.rar"
SD_ZIP = RAW / "SDNET2018.zip"


def extract_rar(archive, dest):
    """RAR needs libarchive's bsdtar (built into Windows 10+ as tar.exe) or 7-Zip."""
    dest.mkdir(parents=True, exist_ok=True)
    candidates = [Path(r"C:\Windows\System32\tar.exe"), shutil.which("bsdtar"), shutil.which("7z")]
    for tool in candidates:
        if tool and Path(tool).exists():
            cmd = [str(tool), "x", str(archive), f"-o{dest}", "-y"] if Path(tool).stem == "7z" \
                else [str(tool), "-xf", str(archive), "-C", str(dest)]
            subprocess.run(cmd, check=True)
            return
    raise RuntimeError("No RAR extractor found: install 7-Zip or use Windows' built-in tar.exe")


def summarize(df, name):
    print(f"\n{name}: {len(df)} images")
    print(df.pivot_table(index=["domain", "label"], columns="split", values="path", aggfunc="count",
                         fill_value=0).to_string())
    print(f"groups: {df['group'].nunique()}")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    oz_dir = EXTRACTED / "ozgenel"
    if not (oz_dir / "Positive").exists():
        if not OZ_RAR.exists():
            sys.exit(f"{OZ_RAR} missing: run scripts/download_data.py first")
        print("Extracting Ozgenel archive")
        extract_rar(OZ_RAR, oz_dir)
    oz = assign_splits(index_ozgenel(oz_dir), seed=0)
    oz.to_csv(PROCESSED / "manifest_ozgenel.csv", index=False)
    summarize(oz, "Ozgenel (2019) concrete crack images")

    sd_dir = EXTRACTED / "sdnet2018"
    already = sd_dir.exists() and any(sd_dir.rglob("CD"))
    if SD_ZIP.exists() and not already:
        print("\nExtracting SDNET2018 archive")
        sd_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(SD_ZIP) as z:
            z.extractall(sd_dir)
    if sd_dir.exists():
        sd = assign_splits(index_sdnet(sd_dir), seed=0)
        sd.to_csv(PROCESSED / "manifest_sdnet2018.csv", index=False)
        summarize(sd, "SDNET2018")
    else:
        print("\nSDNET2018 not found in data/raw/: skipped (see docs/DATA.md)")


if __name__ == "__main__":
    main()
