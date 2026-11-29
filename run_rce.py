"""Reproducible 50-run evaluation of the proposed RCE framework across DS1-DS12.

Evaluates:
1. Proposed consensus algorithms: RCE-HC, RCE-NCD, and RCE-SC (Algorithms 1-4)
2. Within-cluster similarity variants: CA, CA', CN, and LCN
3. Multi-criterion weighting ablation: entropy-weighted RCE (A), unweighted CA' (A^(1)),
   equal-weight EWCE, and single-criterion variants (I1-I7)

Usage:
    python -u run_rce.py --runs 50 --workers 16

Outputs are saved to ./results/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi

from datasets import load_all_benchmarks
from rce_core import (
    build_similarity_variants,
    build_weighted_coassociation,
    generate_base_ensemble,
    rce_ncd,
    select_k_hc_modq,
    select_k_sc_modq,
)

HERE = Path(__file__).resolve().parent
RES_DIR = HERE / "results"
MASTER_SEED = 20261128


def _eval_pair(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, int]:
    return (
        float(ari(y_true, y_pred)),
        float(nmi(y_true, y_pred, average_method="arithmetic")),
        int(len(np.unique(y_pred))),
    )


def _run_one_replicate(args):
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")

    ds_id, X, y, D, run_idx, seed_int, run_ablation = args
    N = X.shape[0]
    k_max = int(math.floor(math.sqrt(N)))
    rng = np.random.default_rng(seed_int)
    s_base, s_ncd, s_sc, s_sim, s_abl = rng.integers(0, 2**31 - 1, size=5)

    parts = generate_base_ensemble(X, k_min=2, k_max=k_max, seed=int(s_base), n_init=10)
    res = build_weighted_coassociation(X, parts, D=D, return_ablation_matrices=run_ablation)
    A = res["A"]

    hc_l, _ = select_k_hc_modq(A, 2, k_max)
    ncd_l, _ = rce_ncd(A, seed=int(s_ncd), halve_diag=True)
    sc_l, _ = select_k_sc_modq(A, 2, k_max, seed=int(s_sc), n_init=10)

    main_res = {
        "RCE-HC": _eval_pair(y, hc_l),
        "RCE-NCD": _eval_pair(y, ncd_l),
        "RCE-SC": _eval_pair(y, sc_l),
    }

    sim_mats = build_similarity_variants(D, parts)
    sim_rng = np.random.default_rng(int(s_sim))
    sim_res = {}
    for sname in ["CA", "CA_prime", "CN", "LCN"]:
        S_mat = sim_mats[sname]
        sn, ss = sim_rng.integers(0, 2**31 - 1, size=2)
        sim_res[(sname, "HC")] = _eval_pair(y, select_k_hc_modq(S_mat, 2, k_max)[0])
        sim_res[(sname, "NCD")] = _eval_pair(y, rce_ncd(S_mat, seed=int(sn), halve_diag=True)[0])
        sim_res[(sname, "SC")] = _eval_pair(y, select_k_sc_modq(S_mat, 2, k_max, seed=int(ss), n_init=10)[0])

    abl_res = {
        ("RCE", "HC"): main_res["RCE-HC"],
        ("RCE", "NCD"): main_res["RCE-NCD"],
        ("RCE", "SC"): main_res["RCE-SC"],
        ("CA_prime", "HC"): sim_res[("CA_prime", "HC")],
        ("CA_prime", "NCD"): sim_res[("CA_prime", "NCD")],
        ("CA_prime", "SC"): sim_res[("CA_prime", "SC")],
    }
    if run_ablation:
        abl_rng = np.random.default_rng(int(s_abl))
        crit_names = ["I1_Overlap", "I2_Similarity", "I3_Silhouette", "I4_CoFreq", "I5_Variance", "I6_MSR", "I7_Compactness"]
        mats_to_eval = [("EWCE", res["A_ewce"])] + list(zip(crit_names, res["A_single"]))
        for aname, Amat in mats_to_eval:
            sn, ss = abl_rng.integers(0, 2**31 - 1, size=2)
            abl_res[(aname, "HC")] = _eval_pair(y, select_k_hc_modq(Amat, 2, k_max)[0])
            abl_res[(aname, "NCD")] = _eval_pair(y, rce_ncd(Amat, seed=int(sn), halve_diag=True)[0])
            abl_res[(aname, "SC")] = _eval_pair(y, select_k_sc_modq(Amat, 2, k_max, seed=int(ss), n_init=10)[0])

    diag = {
        "run": run_idx,
        "seed": seed_int,
        "neg_i3_count": int(res["neg_i3_count"]),
        "i3_shift": float(res["i3_shift"]),
        "singleton_count": int(res["singleton_count"]),
        "zero_diam_count": int(res["zero_diam_count"]),
        "alpha": [float(v) for v in res["alpha"]],
    }
    return run_idx, main_res, sim_res, abl_res, diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RCE benchmark and ablation experiments on DS1-DS12.")
    parser.add_argument("--runs", type=int, default=50, help="Number of randomized runs per dataset (default: 50).")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Parallel worker processes.")
    parser.add_argument("--skip-single-criteria", action="store_true", help="Skip EWCE and single-criterion ablations.")
    args = parser.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    dsets = load_all_benchmarks(scale_synthetic="standard", scale_cnae9="tfidf")
    ds_seeds = np.random.SeedSequence(MASTER_SEED).spawn(len(dsets))

    main_rows, sim_rows, abl_rows, diag_rows = [], [], [], []
    print(f"Starting RCE evaluation: {len(dsets)} datasets, {args.runs} runs, workers={args.workers}", flush=True)

    for ds, ds_ss in zip(dsets, ds_seeds):
        ds_id = ds["id"]
        t0 = time.time()
        X, y = ds["X"], ds["y"]
        D = cdist(X, X, metric="euclidean")
        rep_seeds = [int(s.generate_state(1)[0]) for s in ds_ss.spawn(args.runs)]
        tasks = [(ds_id, X, y, D, r_i, rep_seeds[r_i], not args.skip_single_criteria) for r_i in range(args.runs)]

        ds_main = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one_replicate, t) for t in tasks]
            for fut in as_completed(futs):
                r_i, mr, sr, ar, dg = fut.result()
                for mname, (a_v, n_v, k_v) in mr.items():
                    row = {"dataset": ds_id, "run": r_i, "method": mname, "ARI": a_v, "NMI": n_v, "K": k_v}
                    ds_main.append(row)
                    main_rows.append(row)
                for (sname, rule), (a_v, n_v, k_v) in sr.items():
                    sim_rows.append({"dataset": ds_id, "run": r_i, "matrix": sname, "rule": rule, "ARI": a_v, "NMI": n_v, "K": k_v})
                for (aname, rule), (a_v, n_v, k_v) in ar.items():
                    abl_rows.append({"dataset": ds_id, "run": r_i, "scheme": aname, "rule": rule, "ARI": a_v, "NMI": n_v, "K": k_v})
                dg["dataset"] = ds_id
                diag_rows.append(dg)

        piv = pd.DataFrame(ds_main).groupby("method")["ARI"].mean()
        print(
            f"[{ds_id:4s} {ds['name']:17s}] N={ds['N']:4d} K0={ds['K0']} done in {time.time()-t0:5.1f}s | "
            f"RCE-HC={piv['RCE-HC']:.3f}  RCE-NCD={piv['RCE-NCD']:.3f}  RCE-SC={piv['RCE-SC']:.3f}",
            flush=True,
        )

        pd.DataFrame(main_rows).to_csv(RES_DIR / "rce_main_runs.csv", index=False)
        pd.DataFrame(sim_rows).to_csv(RES_DIR / "rce_similarity_runs.csv", index=False)
        pd.DataFrame(abl_rows).to_csv(RES_DIR / "rce_ablation_runs.csv", index=False)
        (RES_DIR / "rce_diagnostics.json").write_text(json.dumps(diag_rows, indent=2), encoding="utf-8")

    print(f"\nAll {len(dsets)} datasets finished in {(time.time()-t_all)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
