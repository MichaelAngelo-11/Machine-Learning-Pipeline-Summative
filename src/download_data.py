"""Download ESC-50 and build the ESC-10 subset (10 classes) into data/train and data/test.

Folds 1-4 -> data/train/<class>/, fold 5 -> data/test/<class>/.
Run from the project root:
    python src/download_data.py                     # download, then build
    python src/download_data.py path\to\file.zip    # use a zip downloaded manually
"""
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ZIP_PATH = DATA / "esc50.zip"
TMP = DATA / "_esc50_raw"


def download(dest):
    """Stream the zip to disk, printing progress."""
    with requests.get(URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{done / 1e6:7.1f} / {total / 1e6:.1f} MB ({done / total:.0%})",
                          end="", flush=True)
                else:
                    print(f"\r{done / 1e6:7.1f} MB", end="", flush=True)
    print()


def main():
    DATA.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        zip_path = Path(sys.argv[1])
    else:
        zip_path = ZIP_PATH
        print("Downloading ESC-50 (~600 MB) to", zip_path)
        download(zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(TMP)

    base = TMP / "ESC-50-master"
    meta = pd.read_csv(base / "meta" / "esc50.csv")
    meta = meta[meta["esc10"]]  # ESC-10 subset only

    for _, row in meta.iterrows():
        split = "test" if row["fold"] == 5 else "train"
        dest = DATA / split / row["category"]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(base / "audio" / row["filename"], dest / row["filename"])

    (DATA / "new_data").mkdir(exist_ok=True)
    shutil.rmtree(TMP)
    print("Done. Classes:", sorted(meta["category"].unique()))


if __name__ == "__main__":
    main()
