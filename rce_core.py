"""Unified, reproducible core implementation of the Relation-Based Clustering Ensemble (RCE)
framework (Algorithms 1-4) shared identically by Section 4 (Benchmarks) and Section 5 (Empirical Study).

Mathematical specification:
- Within-cluster relative distance: diameter normalization
    D_hat^m_{ij} = D_{ij} / Delta^m_l if x_i, x_j in C^m_l and Delta^m_l > 0, else 0;
    S^m_{ij} = I{c^m(i) = c^m(j)} * exp(-D_hat^m_{ij}).
- Seven cluster-quality criteria I_1..I_7 with explicit boundary conventions:
    * Singleton (n_C = 1): I_2 = 1, I_4 = 1, I_5 = 0; I_3 = 1 if b_i > 0 else 0.
    * Zero-diameter cluster (Delta_C = 0): I_6 set to max valid I_6 across C (or 1.0 if none).
    * Partition with max_b T(C^m_b) = 0: I_7 = 0.
- Normalization and entropy weighting:
    * Benefit I_1, I_2, I_4, I_6: Z_{Ch} = I_h(C) / u_h (if u_h > 0).
    * Modified silhouette I_3: conditional non-negative shift
        l_3^- = min(0, min_C I_3(C)),  Z_{C3} = (I_3(C) - l_3^-) / (u_3 - l_3^-),
      reducing identically to I_3(C)/u_3 whenever all I_3 >= 0.
    * Cost I_5, I_7: Z_{Ch} = 1 - I_h(C) / u_h (if u_h > 0).
    * Constant or zero-sum normalized columns receive alpha_h = 0; 0*log(0) = 0;
      if no informative criterion remains, fallback to uniform weights alpha_h = 1/7.
- Consensus algorithms:
    * RCE-HC: average-link agglomerative clustering on max(A) - A (equivalent to maximizing H(B,C)).
    * RCE-NCD: NetworkX Louvain (resolution=1.0) on W = A with diagonal halved before graph
      construction so vertex strength equals s_i = sum_j A_{ij} strictly matching Eq. (4).
    * RCE-SC: symmetric normalized Laplacian L_sym = I - D_s^{-1/2} A D_s^{-1/2} (zero-degree
      guarded), dense eigh, embedding dimension k = K, no row normalization, KMeans(n_init=10).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def generate_base_ensemble(
    X: np.ndarray,
    k_min: int = 2,
    k_max: Optional[int] = None,
    seed: int = 42,
    n_init: int = 10,
) -> List[np.ndarray]:
    """Generate multi-resolution k-means++ base partitions for k in [k_min, k_max]."""
    N = X.shape[0]
    if k_max is None:
        k_max = int(math.floor(math.sqrt(N)))
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=(k_max - k_min + 1))
    partitions: List[np.ndarray] = []
    for k, s in zip(range(k_min, k_max + 1), seeds):
        km = KMeans(n_clusters=int(k), init="k-means++", n_init=n_init, random_state=int(s))
        labels = km.fit_predict(X)
        _, labels = np.unique(labels, return_inverse=True)
        partitions.append(labels)
    return partitions


def build_similarity_variants(
    D: np.ndarray,
    partitions: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    """Build A0 (CA), A1 (CA'), A_cn (CN), and A_lcn (LCN) on the exact same base partitions."""
    N = D.shape[0]
    M = len(partitions)
    A0 = np.zeros((N, N), dtype=np.float64)
    A1 = np.zeros((N, N), dtype=np.float64)
    A_cn = np.zeros((N, N), dtype=np.float64)
    A_lcn = np.zeros((N, N), dtype=np.float64)

    for labels in partitions:
        same = labels[:, None] == labels[None, :]
        A0 += same.astype(np.float64)

        k_m = int(labels.max()) + 1
        # Partition-level maximum within-cluster distance for CN (minimum including diagonal is 0)
        part_max = 0.0
        c_indices = []
        for l in range(k_m):
            idx = np.flatnonzero(labels == l)
            c_indices.append(idx)
            if len(idx) > 1:
                diam = float(D[np.ix_(idx, idx)].max())
                if diam > part_max:
                    part_max = diam

        Sm = np.zeros((N, N), dtype=np.float64)
        Sm_cn = np.zeros((N, N), dtype=np.float64)
        Sm_lcn = np.zeros((N, N), dtype=np.float64)

        for idx in c_indices:
            sub_D = D[np.ix_(idx, idx)]
            diam = float(sub_D.max())
            if diam > 0.0:
                d_hat = sub_D / diam
                Sm[np.ix_(idx, idx)] = np.exp(-d_hat)
                Sm_lcn[np.ix_(idx, idx)] = 1.0 - d_hat
            else:
                Sm[np.ix_(idx, idx)] = 1.0
                Sm_lcn[np.ix_(idx, idx)] = 1.0

            if part_max > 0.0:
                Sm_cn[np.ix_(idx, idx)] = np.exp(-sub_D / part_max)
            else:
                Sm_cn[np.ix_(idx, idx)] = 1.0

        A1 += Sm
        A_cn += Sm_cn
        A_lcn += Sm_lcn

    A0 /= M
    A1 /= M
    A_cn /= M
    A_lcn /= M
    return {
        "CA": 0.5 * (A0 + A0.T),
        "CA_prime": 0.5 * (A1 + A1.T),
        "CN": 0.5 * (A_cn + A_cn.T),
        "LCN": 0.5 * (A_lcn + A_lcn.T),
    }


def build_weighted_coassociation(
    X: np.ndarray,
    partitions: List[np.ndarray],
    D: Optional[np.ndarray] = None,
    return_ablation_matrices: bool = False,
) -> Dict[str, object]:
    """Algorithm 1: construct A^(0), A^(1), seven criteria I_1..I_7, entropy weights alpha,
    cluster weights omega, and weighted co-association matrix A.
    """
    N = X.shape[0]
    M = len(partitions)
    if D is None:
        D = cdist(X, X, metric="euclidean")

    all_clusters: List[Tuple[int, int, np.ndarray]] = []
    part_clusters: List[List[np.ndarray]] = []
    for m, labels in enumerate(partitions):
        k_m = int(labels.max()) + 1
        c_list = []
        for l in range(k_m):
            idx = np.flatnonzero(labels == l)
            c_list.append(idx)
            all_clusters.append((m, l, idx))
        part_clusters.append(c_list)

    r = len(all_clusters)

    # A^(0)
    A0 = np.zeros((N, N), dtype=np.float64)
    for labels in partitions:
        A0 += (labels[:, None] == labels[None, :]).astype(np.float64)
    A0 /= M

    # S^m with diameter normalization
    S_list: List[np.ndarray] = []
    for m, c_list in enumerate(part_clusters):
        Sm = np.zeros((N, N), dtype=np.float64)
        for idx in c_list:
            sub_D = D[np.ix_(idx, idx)]
            diam = float(sub_D.max())
            if diam > 0.0:
                Sm[np.ix_(idx, idx)] = np.exp(-sub_D / diam)
            else:
                Sm[np.ix_(idx, idx)] = 1.0
        S_list.append(Sm)

    A1 = np.mean(S_list, axis=0)
    V = np.mean([(Sm - A1) ** 2 for Sm in S_list], axis=0)

    # Membership matrix U of shape (r, N)
    U = np.zeros((r, N), dtype=np.float64)
    sizes = np.zeros(r, dtype=np.float64)
    for c_idx, (_, _, idx) in enumerate(all_clusters):
        U[c_idx, idx] = 1.0
        sizes[c_idx] = len(idx)

    # I1: overlap consistency via Jaccard across all base partitions
    inter = U @ U.T
    union = sizes[:, None] + sizes[None, :] - inter
    rho = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    rho_log = np.where(rho > 0, rho * np.log(np.where(rho > 0, rho, 1.0)), 0.0)
    I1 = np.exp(rho_log.sum(axis=1) / M)

    # Precompute partition mean distance matrices D @ U_part.T / sizes for fast I3
    I2 = np.zeros(r, dtype=np.float64)
    I3 = np.zeros(r, dtype=np.float64)
    I4 = np.zeros(r, dtype=np.float64)
    I5 = np.zeros(r, dtype=np.float64)
    I6 = np.full(r, np.nan, dtype=np.float64)
    I7 = np.zeros(r, dtype=np.float64)

    T_vals = np.zeros(r, dtype=np.float64)
    part_T_max = np.zeros(M, dtype=np.float64)
    for c_idx, (m, _, idx) in enumerate(all_clusters):
        n_c = len(idx)
        T_vals[c_idx] = float(D[np.ix_(idx, idx)].sum()) / (2.0 * n_c)
        if T_vals[c_idx] > part_T_max[m]:
            part_T_max[m] = T_vals[c_idx]

    # Precompute mean distance from every point to every cluster in each partition
    part_offsets = []
    pos = 0
    for c_list in part_clusters:
        part_offsets.append((pos, pos + len(c_list)))
        pos += len(c_list)

    singleton_count = 0
    zero_diam_count = 0
    neg_i3_count = 0

    for m, (start, end) in enumerate(part_offsets):
        k_m = end - start
        U_m = U[start:end]  # (k_m, N)
        sz_m = sizes[start:end]  # (k_m,)
        mean_dist_m = (D @ U_m.T) / sz_m[None, :]  # (N, k_m)
        Sm = S_list[m]

        for l in range(k_m):
            c_idx = start + l
            idx = part_clusters[m][l]
            n_c = len(idx)

            if n_c >= 2:
                denom = n_c * (n_c - 1)
                sub_S = Sm[np.ix_(idx, idx)]
                I2[c_idx] = (sub_S.sum() - np.trace(sub_S)) / denom
                sub_A0 = A0[np.ix_(idx, idx)]
                I4[c_idx] = (sub_A0.sum() - np.trace(sub_A0)) / denom
                sub_V = V[np.ix_(idx, idx)]
                I5[c_idx] = (sub_V.sum() - np.trace(sub_V)) / denom
            else:
                singleton_count += 1
                I2[c_idx] = 1.0
                I4[c_idx] = 1.0
                I5[c_idx] = 0.0

            # I3: modified cluster silhouette (a_i includes self-distance 0)
            a_i = mean_dist_m[idx, l]
            if k_m >= 2:
                alt = mean_dist_m[idx].copy()
                alt[:, l] = np.inf
                b_i = alt.min(axis=1)
                max_ab = np.maximum(a_i, b_i)
                s_i = np.divide(b_i - a_i, max_ab, out=np.zeros_like(a_i), where=max_ab > 0)
                I3[c_idx] = float(s_i.mean())
            else:
                I3[c_idx] = 0.0
            if I3[c_idx] < 0.0:
                neg_i3_count += 1

            # I6: min separation ratio
            diam = float(D[np.ix_(idx, idx)].max())
            if diam > 0.0 and n_c < N:
                not_idx = np.ones(N, dtype=bool)
                not_idx[idx] = False
                min_sep = float(D[np.ix_(idx, np.flatnonzero(not_idx))].min())
                I6[c_idx] = min_sep / diam
            else:
                zero_diam_count += 1

            # I7: normalized compactness
            I7[c_idx] = T_vals[c_idx] / part_T_max[m] if part_T_max[m] > 0.0 else 0.0

    # Fill degenerate zero-diameter I6 entries with max valid I6 (or 1.0)
    if np.isnan(I6).any():
        valid_max = float(np.nanmax(I6)) if not np.isnan(I6).all() else 1.0
        I6 = np.where(np.isnan(I6), valid_max, I6)

    I_mat = np.column_stack([I1, I2, I3, I4, I5, I6, I7])  # (r, 7)

    # Normalization (conditional non-negative shift on I3; max-norm on others)
    Z = np.zeros_like(I_mat)
    informative = np.ones(7, dtype=bool)
    i3_shift = 0.0
    for h in range(7):
        col = I_mat[:, h]
        u_h = float(col.max())
        if h == 2:  # I3: conditional shift if any negative values exist
            l3_neg = min(0.0, float(col.min()))
            i3_shift = -l3_neg
            if u_h > l3_neg:
                Z[:, h] = (col - l3_neg) / (u_h - l3_neg)
            else:
                informative[h] = False
        elif h in (0, 1, 3, 5):  # Benefit: I1, I2, I4, I6
            if u_h > 0.0:
                Z[:, h] = col / u_h
            else:
                informative[h] = False
        else:  # Cost: I5, I7
            if u_h > 0.0:
                Z[:, h] = 1.0 - col / u_h
            else:
                informative[h] = False

        if np.ptp(Z[:, h]) <= 1e-15 or Z[:, h].sum() <= 0.0:
            informative[h] = False

    # Entropy weighting over informative columns
    log_r = math.log(r) if r > 1 else 1.0
    d_ent = np.zeros(7, dtype=np.float64)
    for h in range(7):
        if not informative[h]:
            continue
        p = Z[:, h] / Z[:, h].sum()
        mask = p > 0.0
        e_h = -float(np.sum(p[mask] * np.log(p[mask]))) / log_r
        d_ent[h] = max(0.0, 1.0 - e_h)

    if d_ent.sum() > 0.0:
        alpha = d_ent / d_ent.sum()
    else:
        alpha = np.full(7, 1.0 / 7.0)

    omega = Z @ alpha  # (r,)

    def assemble(weights: np.ndarray) -> np.ndarray:
        mat = np.zeros((N, N), dtype=np.float64)
        for c_idx, (m, _, idx) in enumerate(all_clusters):
            mat[np.ix_(idx, idx)] += (weights[c_idx] / M) * S_list[m][np.ix_(idx, idx)]
        return 0.5 * (mat + mat.T)

    A = assemble(omega)

    out: Dict[str, object] = {
        "A0": 0.5 * (A0 + A0.T),
        "A1": 0.5 * (A1 + A1.T),
        "A": A,
        "I_mat": I_mat,
        "Z": Z,
        "alpha": alpha,
        "omega": omega,
        "i3_shift": i3_shift,
        "neg_i3_count": neg_i3_count,
        "singleton_count": singleton_count,
        "zero_diam_count": zero_diam_count,
        "r": r,
        "M": M,
    }

    if return_ablation_matrices:
        out["A_ewce"] = assemble(Z.mean(axis=1))
        out["A_single"] = [assemble(Z[:, h]) for h in range(7)]

    return out


# ---------------------------------------------------------------------------
# Consensus Algorithms (RCE-HC, RCE-NCD, RCE-SC)
# ---------------------------------------------------------------------------
def hc_linkage_from_sim(S: np.ndarray) -> np.ndarray:
    """Compute average-link hierarchy once from a symmetric similarity matrix S."""
    s_max = float(S.max())
    dist = np.maximum(s_max - S, 0.0)
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), method="average")


def hc_linkage_from_dist(D: np.ndarray) -> np.ndarray:
    """Compute average-link hierarchy directly from a precomputed distance matrix D."""
    dist = np.maximum(D.copy(), 0.0)
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), method="average")


def rce_hc_for_k(A: np.ndarray, K: int, Z_link: Optional[np.ndarray] = None) -> np.ndarray:
    if Z_link is None:
        Z_link = hc_linkage_from_sim(A)
    return fcluster(Z_link, t=K, criterion="maxclust") - 1


def rce_ncd(A: np.ndarray, seed: int = 42, halve_diag: bool = True) -> Tuple[np.ndarray, float]:
    """Algorithm 3: Louvain community detection on W = A.
    Halving the diagonal before constructing the NetworkX graph cancels NetworkX's
    double-counting of undirected self-loops, so vertex strength equals s_i = sum_j A_{ij}
    strictly matching Eq. (4).
    """
    W = np.maximum(A.copy(), 0.0)
    if halve_diag:
        np.fill_diagonal(W, W.diagonal() * 0.5)
    G = nx.from_scipy_sparse_array(csr_matrix(W))
    comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=int(seed))
    labels = np.zeros(W.shape[0], dtype=int)
    for cid, nodes in enumerate(sorted(comms, key=min)):
        labels[list(nodes)] = cid
    mod = nx.community.modularity(G, comms, weight="weight") if G.size(weight="weight") > 0 else 0.0
    return labels, float(mod)


def spectral_eigenvectors(W: np.ndarray, k_max: int) -> np.ndarray:
    """Compute the first k_max eigenvectors of L_sym = I - D_s^{-1/2} W D_s^{-1/2} once."""
    N = W.shape[0]
    W_pos = np.maximum(0.5 * (W + W.T), 0.0)
    s = W_pos.sum(axis=1)
    inv_sqrt = np.divide(1.0, np.sqrt(s), out=np.zeros_like(s), where=s > 0.0)
    L_sym = np.diag((s > 0.0).astype(np.float64)) - (inv_sqrt[:, None] * W_pos) * inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    k_eff = min(k_max, N)
    _, eigvecs = eigh(L_sym, subset_by_index=[0, k_eff - 1])
    return eigvecs


def rce_sc_for_k(
    A: np.ndarray,
    K: int,
    seed: int = 42,
    n_init: int = 10,
    eigvecs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Algorithm 4: Normalized spectral clustering with embedding dimension k = K."""
    if eigvecs is None:
        eigvecs = spectral_eigenvectors(A, K)
    F = eigvecs[:, :K]
    km = KMeans(n_clusters=K, init="k-means++", n_init=n_init, random_state=int(seed))
    return km.fit_predict(F)


def modularity_score(W: np.ndarray, labels: np.ndarray) -> float:
    """Exact graph modularity Q(P) matching Eq. (4) on symmetric nonnegative matrix W."""
    s = W.sum(axis=1)
    two_w = float(s.sum())
    if two_w <= 0.0:
        return -1.0
    # Vectorized O(N^2) via cluster sums: Q = sum_c [ (sum_{i,j in c} W_ij)/2w+ - (sum_{i in c} s_i / 2w+)^2 ]
    q = 0.0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        w_in = float(W[np.ix_(idx, idx)].sum())
        s_tot = float(s[idx].sum())
        q += w_in / two_w - (s_tot / two_w) ** 2
    return float(q)


def select_k_hc_modq(S: np.ndarray, k_min: int, k_max: int, W_eval: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """Select K in [k_min, k_max] for average-link HC by maximizing modularity Q on W_eval (default S)."""
    W_q = S if W_eval is None else W_eval
    Z_link = hc_linkage_from_sim(S)
    best_q = -2.0
    best_lbl = None
    best_k = k_min
    for K in range(k_min, k_max + 1):
        lbl = fcluster(Z_link, t=K, criterion="maxclust") - 1
        if len(np.unique(lbl)) < 2:
            continue
        q = modularity_score(W_q, lbl)
        if q > best_q:
            best_q, best_lbl, best_k = q, lbl, K
    return best_lbl, best_k


def select_k_hc_from_dist_modq(
    D_in: np.ndarray, W_eval: np.ndarray, k_min: int, k_max: int
) -> Tuple[np.ndarray, int]:
    """Select K in [k_min, k_max] for precomputed-distance HC by maximizing modularity Q on W_eval."""
    Z_link = hc_linkage_from_dist(D_in)
    best_q = -2.0
    best_lbl = None
    best_k = k_min
    for K in range(k_min, k_max + 1):
        lbl = fcluster(Z_link, t=K, criterion="maxclust") - 1
        if len(np.unique(lbl)) < 2:
            continue
        q = modularity_score(W_eval, lbl)
        if q > best_q:
            best_q, best_lbl, best_k = q, lbl, K
    return best_lbl, best_k


def select_k_sc_modq(
    W: np.ndarray,
    k_min: int,
    k_max: int,
    seed: int = 42,
    n_init: int = 10,
    W_eval: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Select K in [k_min, k_max] for normalized spectral clustering by maximizing modularity Q on W_eval."""
    W_q = W if W_eval is None else W_eval
    eigvecs = spectral_eigenvectors(W, k_max)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=(k_max - k_min + 1))
    best_q = -2.0
    best_lbl = None
    best_k = k_min
    for K, s in zip(range(k_min, k_max + 1), seeds):
        lbl = rce_sc_for_k(W, K, seed=int(s), n_init=n_init, eigvecs=eigvecs)
        if len(np.unique(lbl)) < 2:
            continue
        q = modularity_score(W_q, lbl)
        if q > best_q:
            best_q, best_lbl, best_k = q, lbl, K
    return best_lbl, best_k


def select_k_hc(D_feat: np.ndarray, S: np.ndarray, k_min: int, k_max: int) -> Tuple[np.ndarray, int]:
    """Select K in [k_min, k_max] maximizing conventional Euclidean silhouette on D_feat (ties -> smallest K)."""
    Z_link = hc_linkage_from_sim(S)
    best_sil = -2.0
    best_lbl = None
    best_k = k_min
    for K in range(k_min, k_max + 1):
        lbl = fcluster(Z_link, t=K, criterion="maxclust") - 1
        if len(np.unique(lbl)) < 2:
            continue
        sil = float(silhouette_score(D_feat, lbl, metric="precomputed"))
        if sil > best_sil:
            best_sil, best_lbl, best_k = sil, lbl, K
    return best_lbl, best_k


def select_k_hc_from_dist(D_feat: np.ndarray, D_in: np.ndarray, k_min: int, k_max: int) -> Tuple[np.ndarray, int]:
    Z_link = hc_linkage_from_dist(D_in)
    best_sil = -2.0
    best_lbl = None
    best_k = k_min
    for K in range(k_min, k_max + 1):
        lbl = fcluster(Z_link, t=K, criterion="maxclust") - 1
        if len(np.unique(lbl)) < 2:
            continue
        sil = float(silhouette_score(D_feat, lbl, metric="precomputed"))
        if sil > best_sil:
            best_sil, best_lbl, best_k = sil, lbl, K
    return best_lbl, best_k


def select_k_sc(
    D_feat: np.ndarray,
    W: np.ndarray,
    k_min: int,
    k_max: int,
    seed: int = 42,
    n_init: int = 10,
) -> Tuple[np.ndarray, int]:
    """Select K in [k_min, k_max] for normalized spectral clustering via conventional silhouette."""
    eigvecs = spectral_eigenvectors(W, k_max)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31 - 1, size=(k_max - k_min + 1))
    best_sil = -2.0
    best_lbl = None
    best_k = k_min
    for K, s in zip(range(k_min, k_max + 1), seeds):
        lbl = rce_sc_for_k(W, K, seed=int(s), n_init=n_init, eigvecs=eigvecs)
        if len(np.unique(lbl)) < 2:
            continue
        sil = float(silhouette_score(D_feat, lbl, metric="precomputed"))
        if sil > best_sil:
            best_sil, best_lbl, best_k = sil, lbl, K
    return best_lbl, best_k
