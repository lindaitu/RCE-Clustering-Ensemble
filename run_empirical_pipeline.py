"""Section 5 Empirical Analysis Pipeline for RCE (Anonymized & Public-Release Ready).

Note on Data Confidentiality:
    The regional enterprise electricity-consumption and work-order dataset analyzed in
    Section 5 is proprietary and subject to confidentiality agreements; raw records are
    therefore not distributed in this repository. This script provides the complete RCE
    analytical pipeline (RCE-SC, RCE-HC, and RCE-NCD) for any anonymized CSV conforming
    to the schema below.

Expected CSV schema (--input <path_to_csv>):
    Option A (raw 5 load indicators -> 1%-99% winsorization, Z-score, and 2D PCA):
        - log_mean_E     : log10(mean monthly electricity consumption + 1)
        - log_mean_C     : log10(mean contract capacity + 1)
        - log_util_proxy : log(1 + mean_E / (mean_C+1))
        - min_max_cal    : annual baseload stability min_tau q_tau / max_tau q_tau
        - summer_share   : June-September electricity share sum_{tau=6}^9 q_tau
    Option B (precomputed PCA coordinates):
        - PC1, PC2       : first two principal components (used directly unless --recompute-pca)
    Reference & external validation columns:
        - stage          : reference supply-chain stage in {"Upstream", "Midstream", "Downstream"}
        - total_wo       : (optional) total service work orders
        - flex_cnt       : (optional) pause and capacity reduction requests
        - expand_cnt     : (optional) capacity expansion requests

Usage:
    python run_empirical_pipeline.py --input path/to/anonymized_enterprises.csv --runs 50
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path
from typing import Dict, List

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import kruskal
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.preprocessing import StandardScaler

from rce_core import (
    build_weighted_coassociation,
    generate_base_ensemble,
    rce_hc_for_k,
    rce_ncd,
    rce_sc_for_k,
)

LOAD_FEATURES = ["log_mean_E", "log_mean_C", "log_util_proxy", "min_max_cal", "summer_share"]
STAGE_MAP = {"Upstream": 0, "Midstream": 1, "Downstream": 2}
MASTER_SEED = 20261130


def extract_pca_features(df: pd.DataFrame, recompute_pca: bool = False) -> np.ndarray:
    """Return 2D PCA coordinates from either precomputed PC1/PC2 or the five load indicators."""
    if not recompute_pca and {"PC1", "PC2"}.issubset(df.columns):
        return df[["PC1", "PC2"]].to_numpy(dtype=np.float64)

    missing = [c for c in LOAD_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV must contain PC1/PC2 or all five load indicators {LOAD_FEATURES}; missing {missing}.")

    X_df = df[LOAD_FEATURES].copy().astype(float)
    for col in LOAD_FEATURES:
        lo, hi = X_df[col].quantile(0.01), X_df[col].quantile(0.99)
        X_df[col] = X_df[col].clip(lo, hi)
    X_std = StandardScaler().fit_transform(X_df.to_numpy(dtype=np.float64))
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X_std)
    if np.corrcoef(coords[:, 0], df["log_mean_E"].to_numpy(dtype=np.float64))[0, 1] < 0:
        coords[:, 0] *= -1.0
    if np.corrcoef(coords[:, 1], df["summer_share"].to_numpy(dtype=np.float64))[0, 1] < 0:
        coords[:, 1] *= -1.0
    print(
        f"PCA variance explained: PC1={pca.explained_variance_ratio_[0]*100:.1f}%, "
        f"PC2={pca.explained_variance_ratio_[1]*100:.1f}% "
        f"(total={pca.explained_variance_ratio_.sum()*100:.1f}%)"
    )
    return coords


def run_empirical_evaluation(df: pd.DataFrame, runs: int = 50, recompute_pca: bool = False) -> Dict[str, object]:
    """Run randomized evaluations of RCE-SC, RCE-HC, and RCE-NCD on the enterprise load manifold."""
    if "stage" not in df.columns:
        raise ValueError("Input CSV must contain a 'stage' column with values in {'Upstream', 'Midstream', 'Downstream'}.")

    X = extract_pca_features(df, recompute_pca=recompute_pca)
    y = df["stage"].map(STAGE_MAP)
    if y.isna().any():
        raise ValueError(f"Unexpected values in 'stage' column; expected keys of {list(STAGE_MAP.keys())}.")
    y_arr = y.to_numpy(dtype=int)

    D = cdist(X, X, metric="euclidean")
    N = X.shape[0]
    k_max = int(math.floor(math.sqrt(N)))

    rep_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(MASTER_SEED).spawn(runs)]
    methods = ["RCE-SC (K=3)", "RCE-HC (K=3)", "RCE-NCD (auto K)"]
    records: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    labels_store: Dict[str, List[np.ndarray]] = {m: [] for m in methods}

    for seed_int in rep_seeds:
        rng = np.random.default_rng(seed_int)
        s_base, s_ncd, s_sc = rng.integers(0, 2**31 - 1, size=3)

        parts = generate_base_ensemble(X, k_min=2, k_max=k_max, seed=int(s_base), n_init=10)
        A = build_weighted_coassociation(X, parts, D=D)["A"]

        lbl_sc = rce_sc_for_k(A, 3, seed=int(s_sc), n_init=10)
        lbl_hc = rce_hc_for_k(A, 3)
        lbl_ncd, _ = rce_ncd(A, seed=int(s_ncd), halve_diag=True)

        for m, lbl in [("RCE-SC (K=3)", lbl_sc), ("RCE-HC (K=3)", lbl_hc), ("RCE-NCD (auto K)", lbl_ncd)]:
            records[m].append({
                "K": int(len(np.unique(lbl))),
                "ARI": float(ari(y_arr, lbl)),
                "NMI": float(nmi(y_arr, lbl, average_method="arithmetic")),
            })
            labels_store[m].append(lbl)

    summary = {}
    rep_labels = {}
    for m in methods:
        df_m = pd.DataFrame(records[m])
        summary[m] = {
            "K_mean": float(df_m["K"].mean()),
            "K_std": float(df_m["K"].std(ddof=1)) if runs > 1 else 0.0,
            "ARI_mean": float(df_m["ARI"].mean()),
            "ARI_std": float(df_m["ARI"].std(ddof=1)) if runs > 1 else 0.0,
            "NMI_mean": float(df_m["NMI"].mean()),
            "NMI_std": float(df_m["NMI"].std(ddof=1)) if runs > 1 else 0.0,
        }
        mode_k = int(df_m["K"].mode().iloc[0])
        sub_idx = df_m.index[df_m["K"] == mode_k]
        med_ari = df_m.loc[sub_idx, "ARI"].median()
        best_i = int((df_m.loc[sub_idx, "ARI"] - med_ari).abs().idxmin())
        rep_labels[m] = labels_store[m][best_i]

    sort_col = "log_mean_E" if "log_mean_E" in df.columns else None
    sc_score = df[sort_col].to_numpy() if sort_col else X[:, 0]

    sc_rep = rep_labels["RCE-SC (K=3)"]
    order_sc = sorted(np.unique(sc_rep), key=lambda c: -float(sc_score[sc_rep == c].mean()))
    sc_aligned = np.array([{old: new for new, old in enumerate(order_sc)}[c] for c in sc_rep])

    ncd_rep = rep_labels["RCE-NCD (auto K)"]
    order_ncd = sorted(np.unique(ncd_rep), key=lambda c: -float(sc_score[ncd_rep == c].mean()))
    ncd_aligned = np.array([{old: new for new, old in enumerate(order_ncd)}[c] for c in ncd_rep])

    val_cols = [c for c in ["log_mean_E", "min_max_cal", "summer_share", "total_wo", "flex_cnt", "expand_cnt"] if c in df.columns]
    kw_sc, kw_ncd = {}, {}
    for col in val_cols:
        groups_sc = [df.loc[sc_aligned == c, col].to_numpy() for c in sorted(np.unique(sc_aligned))]
        if len(groups_sc) >= 2 and all(len(g) > 0 for g in groups_sc):
            kw_sc[col] = float(kruskal(*groups_sc).pvalue)
        groups_ncd = [df.loc[ncd_aligned == c, col].to_numpy() for c in sorted(np.unique(ncd_aligned))]
        if len(groups_ncd) >= 2 and all(len(g) > 0 for g in groups_ncd):
            kw_ncd[col] = float(kruskal(*groups_ncd).pvalue)

    ncd_ks = [int(r["K"]) for r in records["RCE-NCD (auto K)"]]
    ncd_aris_to_rep = [float(ari(ncd_aligned, lbl)) for lbl in labels_store["RCE-NCD (auto K)"]]

    return {
        "n_enterprises": N,
        "runs": runs,
        "summary": summary,
        "ncd_k_counts": {str(k): int(v) for k, v in pd.Series(ncd_ks).value_counts().sort_index().items()},
        "ncd_ari_to_rep_mean": float(np.mean(ncd_aris_to_rep)),
        "ncd_ari_to_rep_min": float(np.min(ncd_aris_to_rep)),
        "kw_sc": kw_sc,
        "kw_ncd": kw_ncd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RCE empirical evaluation on an anonymized enterprise CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Path to anonymized enterprise-level CSV.")
    parser.add_argument("--runs", type=int, default=50, help="Number of randomized runs (default: 50).")
    parser.add_argument("--recompute-pca", action="store_true", help="Recompute 2D PCA from the 5 load indicators.")
    parser.add_argument("--output", type=Path, default=Path("results/empirical_summary.json"), help="Output JSON path.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result = run_empirical_evaluation(df, runs=args.runs, recompute_pca=args.recompute_pca)

    print(f"=== RCE Empirical Evaluation (N={result['n_enterprises']}, runs={result['runs']}) ===")
    for m, s in result["summary"].items():
        print(
            f"{m:18s} | K={s['K_mean']:.2f}+-{s['K_std']:.2f} | "
            f"ARI={s['ARI_mean']:.3f}+-{s['ARI_std']:.3f} | NMI={s['NMI_mean']:.3f}+-{s['NMI_std']:.3f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved summary to {args.output}")


if __name__ == "__main__":
    main()
