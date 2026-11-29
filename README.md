# Relation-Based Clustering Ensembles (RCE)

Official Python implementation of the proposed Relation-Based Clustering Ensemble (RCE) framework for the manuscript:

> **Relation-Based Clustering Ensembles with Similarity within Clusters and Weighting by Multiple Criteria**

This repository provides the complete implementation of **Algorithms 1–4**:
- **Algorithm 1**: Diameter-normalized exponential within-cluster similarity and seven-criterion entropy weighting to construct the weighted ensemble matrix $A$.
- **Algorithm 2 (RCE-HC)**: Average-link hierarchical consensus clustering on $A$.
- **Algorithm 3 (RCE-NCD)**: Louvain community detection on $W = A$ with automatic cluster-count inference.
- **Algorithm 4 (RCE-SC)**: Normalized spectral consensus clustering on $L_{\mathrm{sym}} = I_N - D_s^{-1/2} W D_s^{-1/2}$.

## Repository Structure

```text
.
├── rce_core.py                # Core RCE implementation (Algorithms 1–4)
├── datasets.py                # Loader and preprocessing for public datasets DS1–DS12
├── download_datasets.py       # Downloads public benchmark datasets (DS1–DS12) into ./data/
├── run_rce.py                 # 50-run RCE benchmark, similarity-variant, and weighting-ablation suite
├── run_noise.py               # 30-rep Gaussian & Poisson noise-perturbation suite on DS1, DS8, DS10
├── run_empirical_pipeline.py  # Anonymized Section 5 RCE empirical analysis pipeline
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
└── README.md
```

## Installation

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

## Quick Example

```python
import numpy as np
from rce_core import (
    generate_base_ensemble,
    build_weighted_coassociation,
    rce_hc_for_k,
    rce_ncd,
    rce_sc_for_k,
)

# X: standardized feature matrix of shape (N, d)
partitions = generate_base_ensemble(X, k_min=2, seed=42, n_init=10)
A = build_weighted_coassociation(X, partitions)["A"]

labels_hc = rce_hc_for_k(A, K=4)
labels_ncd, modularity = rce_ncd(A, seed=42, halve_diag=True)
labels_sc = rce_sc_for_k(A, K=4, seed=42, n_init=10)
```

## Reproducing Public Experiments (Section 4)

1. **Download public datasets (DS1–DS9 synthetic & DS10–DS12 UCI):**

```bash
python download_datasets.py
```

2. **Run RCE evaluation, similarity variants, and weighting ablations (50 runs):**

```bash
python -u run_rce.py --runs 50 --workers 16
```

3. **Run noise-perturbation experiments on DS1, DS8, and DS10 (30 repetitions):**

```bash
python -u run_noise.py --reps 30 --workers 16
```

## Data Availability & Empirical Pipeline (Section 5)

The regional industrial enterprise electricity-consumption and work-order dataset analyzed in Section 5 is proprietary and subject to strict confidentiality restrictions; therefore, raw enterprise records are **not** distributed in this repository.

The complete RCE empirical pipeline (1%–99% winsorization, Z-score standardization, 2D PCA projection, 50-run evaluation of RCE-SC, RCE-HC, and RCE-NCD, modal-$K$ median-ARI representative selection, and Kruskal–Wallis validation) is provided in `run_empirical_pipeline.py` and can be run on any anonymized CSV conforming to its documented schema:

```bash
python run_empirical_pipeline.py --input path/to/anonymized_enterprises.csv --runs 50
```
