"""Download all 12 public benchmark datasets into ./data/.

- DS1-DS9: 2D synthetic benchmark suite from Lucy Kuncheva's public GitHub repository
  (https://github.com/LucyKuncheva/Synthetic-datasets-for-classification-and-clustering)
- DS10-DS12: UCI Machine Learning Repository
  (Dermatology #33, CNAE-9 #233, Steel Plates Faults #198)

Usage:
    python download_datasets.py
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_kuncheva_synthetic() -> None:
    """Download and extract Kuncheva GeneratedData.zip into ./data/kuncheva_extracted/."""
    target_dir = DATA_DIR / "kuncheva_extracted"
    if (target_dir / "GeneratedData" / "TwoDFixedPoints" / "Data_aggregation_788.csv").exists():
        print("Kuncheva synthetic datasets already present; skipping download.")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    for branch in ("main", "master"):
        url = (
            "https://github.com/LucyKuncheva/"
            f"Synthetic-datasets-for-classification-and-clustering/archive/refs/heads/{branch}.zip"
        )
        try:
            print(f"Downloading Kuncheva repository ({branch})...")
            raw = fetch_bytes(url, timeout=90)
            with zipfile.ZipFile(io.BytesIO(raw)) as outer:
                inner_name = next((n for n in outer.namelist() if n.endswith("GeneratedData.zip")), None)
                if inner_name is None:
                    raise RuntimeError("GeneratedData.zip not found in repository archive.")
                inner_bytes = outer.read(inner_name)
            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                inner.extractall(target_dir)
            print(f"Extracted Kuncheva synthetic datasets to {target_dir}")
            return
        except Exception as exc:
            print(f"  Branch {branch} failed: {exc}")
    raise RuntimeError("Failed to download Kuncheva synthetic datasets.")


def download_uci_benchmarks() -> None:
    """Download DS10 (Dermatology), DS11 (CNAE-9), and DS12 (Steel Plates Faults)."""
    uci_specs = {
        "DS10_dermatology.data": [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/dermatology/dermatology.data",
        ],
        "DS11_cnae9.data": [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00233/CNAE-9.data",
            "https://raw.githubusercontent.com/mikeizbicki/datasets/master/csv/uci/CNAE-9.data",
        ],
        "DS12_faults.data": [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA",
        ],
    }
    for filename, urls in uci_specs.items():
        out_path = DATA_DIR / filename
        if out_path.exists():
            print(f"{filename} already present; skipping download.")
            continue
        saved = False
        for url in urls:
            try:
                print(f"Downloading {filename} from {url} ...")
                raw = fetch_bytes(url, timeout=60)
                out_path.write_bytes(raw)
                print(f"  Saved {out_path} ({len(raw):,} bytes)")
                saved = True
                break
            except Exception as exc:
                print(f"  Failed ({url}): {exc}")
        if not saved:
            raise RuntimeError(f"Could not download {filename}.")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_kuncheva_synthetic()
    download_uci_benchmarks()
    print("All 12 public benchmark datasets are ready in ./data/.")
