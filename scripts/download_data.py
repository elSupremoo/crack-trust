"""Download and verify the datasets used in this study.

Usage:
    python scripts/download_data.py            # download Ozgenel (2019) and verify every archive present
    python scripts/download_data.py --verify   # only verify archives already in data/raw/

Ozgenel's Concrete Crack Images for Classification is fetched from Mendeley Data's public file link
and checked against the SHA-256 that Mendeley publishes for it.

SDNET2018 is distributed through Utah State University's DigitalCommons, which does not serve the
archive to scripted downloads. Download it in a browser (see docs/DATA.md) and save it as
data/raw/SDNET2018.zip; this script then records and checks its SHA-256.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHECKSUMS = ROOT / "data" / "checksums.json"

OZGENEL = {
    "name": "Concrete Crack Images for Classification.rar",
    "url": "https://data.mendeley.com/public-files/datasets/5y9wdsg2zt/files/"
           "8a70d8a5-bce9-4291-bab9-b48cfb3e87c3/file_downloaded",
    "sha256": "08d7dc505a4f5a0330cee2fa2a1ae4b5b4f98bcffd0549b774caf7959bb1f02f",
    "size": 241363336,
}
SDNET_NAME = "SDNET2018.zip"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url, dest, expected_size=None):
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "crack-trust-downloader/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        done = 0
        while block := resp.read(1 << 20):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def load_checksums():
    return json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="only verify archives already downloaded")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    sums = load_checksums()
    ok = True

    oz = RAW / OZGENEL["name"]
    if not oz.exists() and not args.verify:
        print(f"Downloading {OZGENEL['name']} ({OZGENEL['size'] / 1e6:.0f} MB) from Mendeley Data")
        download(OZGENEL["url"], oz, OZGENEL["size"])
    if oz.exists():
        digest = sha256(oz)
        match = digest == OZGENEL["sha256"]
        ok &= match
        print(f"{oz.name}: sha256 {'OK' if match else 'MISMATCH ' + digest}")
        sums[oz.name] = digest
    else:
        print(f"{oz.name}: missing")
        ok = False

    sd = RAW / SDNET_NAME
    if sd.exists():
        digest = sha256(sd)
        if SDNET_NAME in sums and sums[SDNET_NAME] != digest:
            print(f"{sd.name}: sha256 MISMATCH against the recorded value ({digest})")
            ok = False
        else:
            print(f"{sd.name}: sha256 {digest} (recorded)")
            sums[SDNET_NAME] = digest
    else:
        print(f"{sd.name}: not found. Download it in a browser (docs/DATA.md) and save it as {sd}")

    CHECKSUMS.write_text(json.dumps(sums, indent=2) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
