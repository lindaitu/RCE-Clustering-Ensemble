"""Portable loader for all 12 benchmark datasets (DS1-DS9 synthetic + DS10-DS12 UCI).

All paths are resolved relative to this script's directory (`./data/`), so the
`experiments/` folder can be copied directly to any Linux/Windows server.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler, normalize

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
KUNCHEVA_DIR = DATA_DIR / "kuncheva_extracted" / "GeneratedData"

SYNTHETIC_SPECS: List[Tuple[str, str, Path]] = [
    ("DS1", "Aggregation", KUNCHEVA_DIR / "TwoDFixedPoints" / "Data_aggregation_788.csv"),
    ("DS2", "Ballsticks", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_balls_and_baguettes_500.csv"),
    ("DS3", "Cigar", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_cigar_500.csv"),
    ("DS4", "Unequal-Gaussians", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_gaussians_5_unequal_500.csv"),
    ("DS5", "Four-Lines", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_four_lines_500.csv"),
    ("DS6", "Gestalt", KUNCHEVA_DIR / "TwoDFixedPoints" / "Data_gestalt_399.csv"),
    ("DS7", "Petals", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_petals_500.csv"),
    ("DS8", "Worms", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_worms_500.csv"),
    ("DS9", "Circle4", KUNCHEVA_DIR / "TwoDAnyPoints_500" / "Data_filled_circle_2_500.csv"),
]


def load_all_benchmarks(scale_synthetic: str = "standard", scale_cnae9: str = "tfidf") -> List[Dict]:
    """Load DS1-DS12 with explicit, reproducible preprocessing.

    - DS1-DS9 (Synthetic 2D): Z-score standardization per feature (`standard`).
    - DS10 (UCI Dermatology #33): drop 8 missing-Age rows (N=358, d=34, K0=6) + Z-score.
    - DS11 (UCI CNAE-9 #233): N=1080, d=856, K0=9 + TF-IDF with L2 row normalization (`tfidf`).
    - DS12 (UCI Steel Plates Faults #198): N=1941, d=27, K0=7 + Z-score.
    """
    datasets: List[Dict] = []
    for ds_id, name, path in SYNTHETIC_SPECS:
        arr = np.loadtxt(path, delimiter=",")
        X_raw = arr[:, :2].astype(np.float64)
        _, y = np.unique(arr[:, 2].astype(int), return_inverse=True)
        if scale_synthetic == "standard":
            X = StandardScaler().fit_transform(X_raw)
        elif scale_synthetic == "isotropic":
            Xc = X_raw - X_raw.mean(axis=0, keepdims=True)
            s = float(np.sqrt(np.mean(np.var(Xc, axis=0))))
            X = Xc / s if s > 0 else Xc
        else:
            X = X_raw.copy()
        datasets.append({
            "id": ds_id, "name": name, "source": "Synthetic",
            "X": X, "X_raw": X_raw, "y": y,
            "N": X.shape[0], "d": X.shape[1], "K0": int(len(np.unique(y))),
        })

    # DS10: Dermatology
    df10 = pd.read_csv(DATA_DIR / "DS10_dermatology.data", header=None, na_values="?").dropna()
    X10_raw = df10.iloc[:, :-1].to_numpy(dtype=np.float64)
    _, y10 = np.unique(df10.iloc[:, -1].to_numpy(dtype=int), return_inverse=True)
    X10 = StandardScaler().fit_transform(X10_raw)
    datasets.append({
        "id": "DS10", "name": "Derma", "source": "UCI",
        "X": X10, "X_raw": X10_raw, "y": y10,
        "N": X10.shape[0], "d": X10.shape[1], "K0": int(len(np.unique(y10))),
    })

    # DS11: CNAE-9
    df11 = pd.read_csv(DATA_DIR / "DS11_cnae9.data", header=None)
    _, y11 = np.unique(df11.iloc[:, 0].to_numpy(dtype=int), return_inverse=True)
    X11_raw = df11.iloc[:, 1:].to_numpy(dtype=np.float64)
    if scale_cnae9 == "tfidf":
        X11 = TfidfTransformer(norm="l2").fit_transform(X11_raw).toarray()
    elif scale_cnae9 == "l2":
        X11 = normalize(X11_raw, norm="l2", axis=1)
    elif scale_cnae9 == "standard":
        X11 = StandardScaler().fit_transform(X11_raw)
    else:
        X11 = X11_raw.copy()
    datasets.append({
        "id": "DS11", "name": "CNAE-9", "source": "UCI",
        "X": X11, "X_raw": X11_raw, "y": y11,
        "N": X11.shape[0], "d": X11.shape[1], "K0": int(len(np.unique(y11))),
    })

    # DS12: Steel Plates Faults
    df12 = pd.read_csv(DATA_DIR / "DS12_faults.data", sep=r"\s+", header=None)
    X12_raw = df12.iloc[:, :-7].to_numpy(dtype=np.float64)
    y12 = np.argmax(df12.iloc[:, -7:].to_numpy(dtype=int), axis=1)
    X12 = StandardScaler().fit_transform(X12_raw)
    datasets.append({
        "id": "DS12", "name": "Faults", "source": "UCI",
        "X": X12, "X_raw": X12_raw, "y": y12,
        "N": X12.shape[0], "d": X12.shape[1], "K0": int(len(np.unique(y12))),
    })

    return datasets
