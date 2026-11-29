"""Server-ready noise-perturbation experiment on DS1, DS8, and DS10.

Usage (Linux or Windows server):
    python -u run_noise.py --workers 16 --reps 30

Outputs saved to ./results/noise_runs.csv.
"""
from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score as ari

from datasets import load_all_benchmarks
from rce_core import (
    build_weighted_coassociation,
    generate_base_ensemble,
    rce_ncd,
    select_k_hc_modq,
    select_k_sc_modq,
)

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / "results"

MASTER_SEED = 20261129


def _run_noise_setting(args):
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")

    ds_id, X, y, noise_type, eta, param, seeds = args
    N, d = X.shape
    k_max = int(math.floor(math.sqrt(N)))
    m_pert = int(round(eta * N))

    rows = []
    for rep, seed_int in enumerate(seeds):
        rng = np.random.default_rng(seed_int)
        idx = rng.choice(N, size=m_pert, replace=False)
        X_pert = X.copy()
        if noise_type == "Gaussian":
            X_pert[idx] += rng.normal(0.0, param, size=(m_pert, d))
        else:
            X_pert[idx] += rng.poisson(param, size=(m_pert, d)).astype(np.float64)

        D = cdist(X_pert, X_pert, metric="euclidean")
        s_base, s_ncd, s_sc = rng.integers(0, 2**31 - 1, size=3)
        parts = generate_base_ensemble(X_pert, k_min=2, k_max=k_max, seed=int(s_base), n_init=10)
        A = build_weighted_coassociation(X_pert, parts, D=D)["A"]

        km_ari = float(np.mean([ari(y, p) for p in parts]))
        hc_ari = float(ari(y, select_k_hc_modq(A, 2, k_max)[0]))
        ncd_ari = float(ari(y, rce_ncd(A, seed=int(s_ncd), halve_diag=True)[0]))
        sc_ari = float(ari(y, select_k_sc_modq(A, 2, k_max, seed=int(s_sc), n_init=10)[0]))

        for mname, val in [("K-means", km_ari), ("RCE-HC", hc_ari), ("RCE-NCD", ncd_ari), ("RCE-SC", sc_ari)]:
            rows.append({
                "dataset": ds_id, "noise": noise_type, "eta": eta,
                "param": param, "rep": rep, "method": mname, "ARI": val,
            })
    return ds_id, noise_type, eta, param, rows


def main():
    parser = argparse.ArgumentParser(description="Run noise robustness experiments on DS1, DS8, DS10.")
    parser.add_argument("--reps", type=int, default=30, help="Repetitions per setting (default: 30).")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Parallel worker processes.")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dsets = {d["id"]: d for d in load_all_benchmarks(scale_synthetic="standard", scale_cnae9="tfidf")}
    target_ids = ["DS1", "DS8", "DS10"]
    noise_types = ["Gaussian", "Poisson"]
    etas = [0.1, 0.2, 0.3]
    params = [0.1, 0.2, 0.3, 0.4, 0.5]

    combos = [(ds_id, nt, eta, prm) for ds_id in target_ids for nt in noise_types for eta in etas for prm in params]
    ss_list = np.random.SeedSequence(MASTER_SEED).spawn(len(combos))

    tasks = []
    for (ds_id, nt, eta, prm), ss in zip(combos, ss_list):
        ds = dsets[ds_id]
        seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(args.reps)]
        tasks.append((ds_id, ds["X"], ds["y"], nt, eta, prm, seeds))

    print(f"Starting noise suite: {len(tasks)} settings x {args.reps} reps, workers={args.workers}", flush=True)
    all_rows = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_noise_setting, t) for t in tasks]
        for fut in as_completed(futs):
            _, _, _, _, rows = fut.result()
            all_rows.extend(rows)
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(f"Noise progress: {done}/{len(tasks)} settings ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    out_csv = RES_DIR / "noise_runs.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
