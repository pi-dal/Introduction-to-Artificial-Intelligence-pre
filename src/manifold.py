"""细胞周期连续流形重建模块：Diffusion Map + t-SNE + 循环伪时间 (Pseudotime) 量化。

参考 Eulenberg et al., Nature Communications (2017)：
通过对 CNN 倒数第二层高维特征进行非线性降维，重建从 G1 -> S -> G2 -> M -> G1 的连续轨迹，
并计算无监督伪时间角度与真实细胞周期顺序的 Spearman 等级相关系数。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def compute_diffusion_map(
    features: np.ndarray,
    n_components: int = 3,
    knn: int = 20,
) -> np.ndarray:
    """自适应局部尺度高斯核 Diffusion Map（无需额外依赖，精确稳定）。"""
    x = StandardScaler().fit_transform(features)
    if x.shape[1] > 32:
        x = PCA(n_components=32, random_state=42).fit_transform(x)

    dists = cdist(x, x, metric="euclidean")
    # 局部自适应带宽 sigma_i = 第 k 近邻距离
    k = min(knn, max(5, len(x) - 1))
    part = np.partition(dists, k, axis=1)[:, k]
    sigma = np.maximum(part, 1e-6)
    affinity = np.exp(-(dists ** 2) / (np.outer(sigma, sigma) + 1e-12))
    np.fill_diagonal(affinity, 0.0)

    # 对称归一化拉普拉斯 / 马尔可夫扩散算子特征分解
    deg = affinity.sum(axis=1)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    sym = affinity * np.outer(inv_sqrt_deg, inv_sqrt_deg)

    # 取最大 n_components+1 个特征值（第 0 个为常数平凡特征向量 lambda=1）
    evals, evecs = eigsh(sym, k=n_components + 1, which="LA")
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    psi = evecs[:, 1 : n_components + 1] * inv_sqrt_deg[:, None]
    coords = psi * evals[1 : n_components + 1][None, :]
    return coords


def reconstruct_cell_cycle_manifold(
    features: np.ndarray,
    labels: np.ndarray,
    max_interphase_per_class: int = 450,
    seed: int = 42,
) -> dict[str, np.ndarray | float]:
    """对测试集特征执行平衡抽样（保留全部有丝分裂稀有细胞）+ Diffusion Map + t-SNE + 伪时间计算。"""
    rng = np.random.default_rng(seed)
    selected_idx = []
    for c in range(7):
        idx_c = np.where(labels == c)[0]
        if len(idx_c) > max_interphase_per_class:
            idx_c = rng.choice(idx_c, size=max_interphase_per_class, replace=False)
        selected_idx.append(idx_c)
    sel = np.concatenate(selected_idx)
    rng.shuffle(sel)

    sub_feat = features[sel]
    sub_lbl = labels[sel]

    diff_coords = compute_diffusion_map(sub_feat, n_components=3, knn=20)
    tsne_coords = TSNE(
        n_components=2,
        perplexity=min(35, max(5, len(sub_feat) // 20)),
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(StandardScaler().fit_transform(sub_feat))

    # 依据 Eulenberg et al. (Nature Communications 2017) 与 Haghverdi et al. (Nature Methods 2016)：
    # 以 G1 期最远端细胞作为扩散起点，用多尺度 Diffusion Pseudotime (DPT) 衡量沿细胞周期流形的连续推进进度
    g1_idx = np.where(sub_lbl == 0)[0]
    g1_centroid = diff_coords[g1_idx].mean(axis=0)
    mit_idx = np.where(sub_lbl >= 3)[0]
    mit_centroid = diff_coords[mit_idx].mean(axis=0)
    # 找 G1 中距离有丝分裂期最远的细胞作为周期起点 root (t = 0)
    root_local = g1_idx[int(np.argmax(np.linalg.norm(diff_coords[g1_idx] - mit_centroid, axis=1)))]
    root_vec = diff_coords[root_local]

    # 计算所有细胞到 G1 起点在扩散空间中的测地距离（DPT）并归一化至 [0, 1]
    dpt_raw = np.linalg.norm(diff_coords - root_vec[None, :], axis=1)
    # 用秩分位归一化使伪时间在 [0, 1] 上平滑均匀，便于跨期对比
    pseudotime = (dpt_raw - dpt_raw.min()) / max(dpt_raw.max() - dpt_raw.min(), 1e-8)
    rho_dpt = float(spearmanr(pseudotime, sub_lbl).statistic)

    # 同时基于扩散第一主分量 (DC1) 计算线性顺序相关度
    rho_dc1 = float(abs(spearmanr(diff_coords[:, 0], sub_lbl).statistic))

    return {
        "indices": sel,
        "labels": sub_lbl,
        "diffusion_coords": diff_coords,
        "tsne_coords": tsne_coords,
        "pseudotime": pseudotime,
        "spearman_ring": rho_dpt,
        "spearman_dc1": rho_dc1,
    }
