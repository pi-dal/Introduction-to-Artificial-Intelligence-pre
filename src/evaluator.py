"""全方位模型评估与科研级图表生成模块。

涵盖：
- 分类指标：Accuracy、Balanced Accuracy、Macro-F1、有丝分裂 4 期 Recall、闭环步数误差、Macro/Micro OvR AUC、推理通量(cells/s)
- 7 张科研级中文图表：数据分布与真实显微图谱、学习曲线、四联混淆矩阵、多分类 ROC、光学消融+GradCAM、细胞周期流形圆环、MC-Dropout 不确定性与 Risk-Coverage 曲线
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from .config import (
    CHANNEL_NAMES,
    FIG_DIR,
    PHASE_COLORS,
    PHASE_NAMES,
    PHASE_SHORT_CN,
)
from .data import compose_display_rgb, make_dataloaders
from .gradcam import GradCAM, overlay_cam_on_image
from .losses import build_cyclic_distance_matrix
from .manifold import reconstruct_cell_cycle_manifold
from .models import BaseCellModel, count_parameters


def setup_cn_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 220


@torch.no_grad()
def evaluate_model_full(
    model: BaseCellModel,
    packed: dict[str, np.ndarray],
    modality: str = "full",
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict:
    """在完整测试集上运行推理，返回全部定量指标、概率、特征向量与分类报告。"""
    _, _, test_loader, _ = make_dataloaders(
        packed, modality=modality, batch_size=batch_size, augment=False, balanced_sampling=False
    )
    model.eval()
    all_probs = []
    all_preds = []
    all_targets = []
    all_feats = []

    t0 = time.perf_counter()
    for x, y in test_loader:
        x = x.to(device)
        feat = model.extract_features(x)
        logits = model.classifier(feat)
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(logits.argmax(dim=-1).cpu().numpy())
        all_targets.append(y.numpy())
        all_feats.append(feat.cpu().numpy())
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()
    infer_time = time.perf_counter() - t0

    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    feats = np.concatenate(all_feats, axis=0)

    num_classes = len(PHASE_NAMES)
    acc = float((preds == targets).mean())
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    prec, rec, f1_per_cls, sup = precision_recall_fscore_support(
        targets, preds, labels=list(range(num_classes)), zero_division=0
    )
    # 有丝分裂 4 期（Prophase=3, Metaphase=4, Anaphase=5, Telophase=6）平均召回率
    mitotic_recall = float(rec[3:].mean())

    # 闭环周期误差：预测周期与真实周期在 7 节点环上的平均最短步数（越接近 0 越符合生物学连续性）
    dist_mat = build_cyclic_distance_matrix(num_classes).numpy()
    mean_cyclic_err = float(dist_mat[targets, preds].mean())
    # 有丝分裂期样本的平均闭环步数误差
    mit_mask = targets >= 3
    mit_cyclic_err = float(dist_mat[targets[mit_mask], preds[mit_mask]].mean())

    y_bin = label_binarize(targets, classes=list(range(num_classes)))
    macro_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
    micro_auc = float(roc_auc_score(y_bin, probs, average="micro", multi_class="ovr"))

    cells_per_sec = float(len(targets) / max(infer_time, 1e-6))
    ms_per_cell = float(infer_time * 1000.0 / max(len(targets), 1))

    report_str = classification_report(
        targets, preds, target_names=PHASE_NAMES, digits=4, zero_division=0
    )

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "mitotic_recall": mitotic_recall,
        "mean_cyclic_error": mean_cyclic_err,
        "mitotic_cyclic_error": mit_cyclic_err,
        "macro_auc": macro_auc,
        "micro_auc": micro_auc,
        "params_m": count_parameters(model) / 1e6,
        "cells_per_sec": cells_per_sec,
        "ms_per_cell": ms_per_cell,
        "per_class_precision": prec,
        "per_class_recall": rec,
        "per_class_f1": f1_per_cls,
        "per_class_support": sup,
        "probs": probs,
        "preds": preds,
        "targets": targets,
        "features": feats,
        "confusion_matrix": confusion_matrix(targets, preds, labels=list(range(num_classes))),
        "report_str": report_str,
    }


def evaluate_mc_dropout_uncertainty(
    model: BaseCellModel,
    packed: dict[str, np.ndarray],
    modality: str = "full",
    device: torch.device | str = "cpu",
    n_samples: int = 12,
    max_eval: int = 1500,
    seed: int = 42,
) -> dict:
    """运行 MC-Dropout 不确定性评估，并构造 OOD（高斯噪声/错位图像）对比与 Risk-Coverage 曲线。"""
    _, _, test_loader, _ = make_dataloaders(
        packed, modality=modality, batch_size=128, augment=False, balanced_sampling=False
    )
    rng = np.random.default_rng(seed)

    # 收集测试集子样本（保留全部有丝分裂稀有样本 + 随机间期样本）
    all_x, all_y = [], []
    for x, y in test_loader:
        all_x.append(x)
        all_y.append(y)
    X_test = torch.cat(all_x, dim=0)
    Y_test = torch.cat(all_y, dim=0)

    mit_idx = torch.where(Y_test >= 3)[0].numpy()
    inter_idx = torch.where(Y_test < 3)[0].numpy()
    keep_inter = rng.choice(inter_idx, size=min(max_eval - len(mit_idx), len(inter_idx)), replace=False)
    sel = np.concatenate([mit_idx, keep_inter])
    X_sub = X_test[sel]
    Y_sub = Y_test[sel].numpy()

    probs_list, ent_list = [], []
    for i in range(0, len(X_sub), 128):
        xb = X_sub[i : i + 128].to(device)
        mp, ent = model.predict_with_uncertainty(xb, n_samples=n_samples)
        probs_list.append(mp.cpu().numpy())
        ent_list.append(ent.cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    entropies = np.concatenate(ent_list, axis=0)
    preds = probs.argmax(axis=-1)
    correct = preds == Y_sub

    # 构造 OOD 异常样本（模拟空视野噪点 / 气泡伪影 / 高斯白噪声，共 256 个）
    in_ch = X_sub.shape[1]
    ood_noise = torch.randn(128, in_ch, 66, 66, device=device) * 1.8
    # 局部随机条纹+高反差气泡伪影
    ood_artifact = torch.zeros(128, in_ch, 66, 66, device=device)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 66, device=device), torch.linspace(-1, 1, 66, device=device), indexing="ij")
    for k in range(128):
        cx = float(rng.uniform(-0.5, 0.5))
        cy = float(rng.uniform(-0.5, 0.5))
        rad = float(rng.uniform(0.25, 0.65))
        ring = ((xx - cx) ** 2 + (yy - cy) ** 2 - rad ** 2).abs() < 0.08
        ood_artifact[k] = ring.float().unsqueeze(0) * 3.0 + torch.randn(in_ch, 66, 66, device=device) * 0.5
    X_ood = torch.cat([ood_noise, ood_artifact], dim=0)
    _, ood_ent = model.predict_with_uncertainty(X_ood, n_samples=n_samples)
    ood_entropies = ood_ent.cpu().numpy()

    # Risk-Coverage 曲线：按预测熵从低到高排序，逐步丢弃最不确定的样本
    order = np.argsort(entropies)
    sorted_correct = correct[order]
    coverages = np.linspace(0.40, 1.0, 25)
    accs_at_cov = []
    for cov in coverages:
        k = max(1, int(round(cov * len(sorted_correct))))
        accs_at_cov.append(float(sorted_correct[:k].mean()))

    # OOD 检出 AUROC（仅靠预测熵区分真实细胞 vs 异常噪声/气泡伪影）
    ood_labels = np.concatenate([np.zeros(len(entropies)), np.ones(len(ood_entropies))])
    ood_scores = np.concatenate([entropies, ood_entropies])
    ood_auroc = float(roc_auc_score(ood_labels, ood_scores))

    return {
        "entropies": entropies,
        "correct": correct,
        "ood_entropies": ood_entropies,
        "coverages": coverages,
        "accs_at_cov": np.array(accs_at_cov),
        "ood_auroc": ood_auroc,
        "mean_ent_correct": float(entropies[correct].mean()),
        "mean_ent_wrong": float(entropies[~correct].mean()) if (~correct).any() else 0.0,
        "mean_ent_ood": float(ood_entropies.mean()),
    }


def plot_fig1_dataset_eda(packed: dict[str, np.ndarray], out_path: Path = FIG_DIR / "fig1_dataset_eda.png") -> Path:
    """图 1：BBBC048 955:1 细胞周期长尾分布 + 7 周期 × 4 视图真实显微图谱。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images = packed["images"]
    labels = packed["labels"]
    counts = [int((labels == c).sum()) for c in range(len(PHASE_NAMES))]

    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.38)

    # 上半：对数坐标类别分布（突显 955:1 长尾）
    ax_bar = fig.add_subplot(gs[0])
    bars = ax_bar.bar(PHASE_SHORT_CN, counts, color=PHASE_COLORS, edgecolor="#222222", linewidth=0.8)
    ax_bar.set_yscale("log")
    ax_bar.set_ylabel("细胞样本数量（对数坐标）", fontsize=11)
    ax_bar.set_title(
        f"BBBC048 Jurkat 细胞周期分布（总计 {sum(counts):,} 个细胞，最大/最小类比 {max(counts)//min(counts)}:1 极端长尾）",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_bar.set_ylim(5, max(counts) * 7.0)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, cnt in zip(bars, counts):
        pct = cnt / sum(counts) * 100
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            cnt * 1.18,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # 下半：4 行（Ch3明场 / Ch6暗场 / Ch4核荧光 / 伪彩合成）× 7 列（7 周期）
    sub_gs = gs[1].subgridspec(4, 7, wspace=0.08, hspace=0.10)
    row_titles = ["Ch3 明场\n(无标记)", "Ch6 暗场\n(无标记)", "Ch4 PI核荧光\n(DNA染色)", "多通道\n伪彩合成"]
    rng = np.random.default_rng(7)

    for col in range(7):
        idx_pool = np.where(labels == col)[0]
        # 挑选核荧光动态范围较清晰的代表细胞便于教学展示
        scores = images[idx_pool, 2].std(axis=(1, 2))
        pick = idx_pool[int(np.argsort(scores)[int(len(scores) * 0.75)])]
        img3 = images[pick]

        views = [
            (img3[0], "gray"),
            (img3[1], "inferno"),
            (img3[2], "magma"),
            (compose_display_rgb(img3, "full"), None),
        ]
        for row, (arr, cmap) in enumerate(views):
            ax = fig.add_subplot(sub_gs[row, col])
            if cmap is None:
                ax.imshow(arr)
            else:
                ax.imshow(arr, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(PHASE_COLORS[col] if row == 3 else "#cccccc")
                spine.set_linewidth(1.5 if row == 3 else 0.6)
            if row == 0:
                ax.set_title(PHASE_NAMES[col], fontsize=9.5, fontweight="bold", color=PHASE_COLORS[col])
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=8.5, rotation=0, labelpad=38, va="center")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_training_curves(
    histories: dict[str, dict[str, list[float]]],
    out_path: Path = FIG_DIR / "fig2_training_curves.png",
) -> Path:
    """图 2：5 组 CNN 模型的训练/验证损失与验证 Balanced Accuracy / Macro-F1 曲线对比。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    palette = ["#457B9D", "#2A9D8F", "#E9C46A", "#E76F51", "#7B2CBF"]

    for idx, (name, hist) in enumerate(histories.items()):
        c = palette[idx % len(palette)]
        epochs = np.arange(1, len(hist["val_loss"]) + 1)
        axes[0].plot(epochs, hist["val_loss"], marker="o", markersize=3, linewidth=1.8, color=c, label=name)
        axes[1].plot(epochs, hist["val_bal_acc"], marker="o", markersize=3, linewidth=1.8, color=c, label=name)
        axes[2].plot(epochs, hist["val_macro_f1"], marker="o", markersize=3, linewidth=1.8, color=c, label=name)

    titles = ["验证集损失 (Val Loss)", "验证集平衡准确率 (Balanced Acc)", "验证集宏平均 F1 (Macro-F1)"]
    ylabels = ["Loss", "Balanced Accuracy", "Macro-F1"]
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_title(t, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, frameon=True)

    fig.suptitle("五组 CNN 模型训练与验证收敛曲线对比", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_confusion_matrices(
    eval_results: dict[str, dict],
    selected_names: list[str],
    out_path: Path = FIG_DIR / "fig3_confusion_matrices.png",
) -> Path:
    """图 3：核心对照模型归一化 7×7 混淆矩阵四联图（呈现生物学周期相邻带状特征）。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(selected_names)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.3))
    if n == 1:
        axes = [axes]

    short_labels = ["G1", "S", "G2", "Pro", "Meta", "Ana", "Telo"]
    for ax, name in zip(axes, selected_names):
        res = eval_results[name]
        cm = res["confusion_matrix"].astype(np.float64)
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sum, 1.0))

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            annot_kws={"size": 7.5},
            ax=ax,
        )
        ax.set_title(
            f"{name}\nBalAcc={res['balanced_accuracy']:.3f} | F1={res['macro_f1']:.3f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("预测周期", fontsize=9)
        ax.set_ylabel("真实周期", fontsize=9)

    fig.suptitle("测试集归一化混淆矩阵对比（对角线与次对角线带状结构反映周期连续性）", fontsize=12.5, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_roc_curves(
    eval_full: dict,
    full_name: str,
    eval_lf: dict,
    lf_name: str,
    out_path: Path = FIG_DIR / "fig4_roc_curves.png",
) -> Path:
    """图 4：7 周期多分类 One-vs-Rest ROC 曲线对比（全通道最优模型 vs 无标记模型）。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))

    for ax, res, title in [
        (axes[0], eval_full, f"全通道含荧光最优模型 ({full_name})"),
        (axes[1], eval_lf, f"无标记光学消融模型 ({lf_name}，仅明场+暗场)"),
    ]:
        y_bin = label_binarize(res["targets"], classes=list(range(len(PHASE_NAMES))))
        probs = res["probs"]
        for c, (cname, col) in enumerate(zip(PHASE_NAMES, PHASE_COLORS)):
            fpr, tpr, _ = roc_curve(y_bin[:, c], probs[:, c])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=col, lw=1.9, label=f"{cname} (AUC={roc_auc:.3f})")

        fpr_mic, tpr_mic, _ = roc_curve(y_bin.ravel(), probs.ravel())
        ax.plot(
            fpr_mic,
            tpr_mic,
            color="#111111",
            linestyle="--",
            lw=2.0,
            label=f"Micro-Avg (AUC={res['micro_auc']:.3f}) | Macro={res['macro_auc']:.3f}",
        )
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", lw=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("假阳性率 (FPR)", fontsize=10)
        ax.set_ylabel("真阳性率 (TPR)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle("七类有丝分裂周期多分类 One-vs-Rest ROC 曲线评估", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_optical_ablation_and_gradcam(
    eval_full: dict,
    eval_lf: dict,
    best_model: BaseCellModel,
    packed: dict[str, np.ndarray],
    device: torch.device | str,
    out_path: Path = FIG_DIR / "fig5_optical_ablation_gradcam.png",
) -> Path:
    """图 5：无标记(BF+DF) vs 全通道(+PI荧光)逐周期召回消融 + 7 周期典型细胞 Grad-CAM 可解释性。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.2, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.25], hspace=0.42)

    # 上图：逐周期 Recall 消融柱状图
    ax_bar = fig.add_subplot(gs[0])
    x = np.arange(len(PHASE_NAMES))
    w = 0.36
    rec_full = eval_full["per_class_recall"]
    rec_lf = eval_lf["per_class_recall"]
    b1 = ax_bar.bar(x - w / 2, rec_full, width=w, color="#2E86AB", label="全通道 (明场+暗场+PI核荧光)")
    b2 = ax_bar.bar(x + w / 2, rec_lf, width=w, color="#F4A261", label="无标记 Label-Free (仅明场+暗场)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(PHASE_NAMES, fontsize=10)
    ax_bar.set_ylim(0, 1.28)
    ax_bar.set_ylabel("各类别召回率 (Recall)", fontsize=10.5)
    ax_bar.set_title(
        "光学消融实验：剔除有毒核荧光染色后各细胞周期的召回率保持度（Label-Free vs Full-Channel）",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(fontsize=9.5, loc="upper center", ncol=2, frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=8)

    # 下图：7 周期测试集典型细胞的原图与 Grad-CAM 热力图叠加
    sub_gs = gs[1].subgridspec(2, 7, wspace=0.08, hspace=0.14)
    cam_engine = GradCAM(best_model, best_model.get_cam_target_layer())
    images = packed["images"]
    labels = packed["labels"]
    test_idx = packed["test_idx"]
    ch_mean = torch.tensor(packed["ch_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    ch_std = torch.tensor(packed["ch_std"], dtype=torch.float32).view(1, 3, 1, 1)

    for col in range(7):
        cand = [int(i) for i in test_idx if labels[i] == col]
        # 挑选预测正确的代表样本（若无则取第一个）
        picked = cand[0]
        for idx_i in cand[:40]:
            t_in = (torch.from_numpy(images[idx_i]).float().unsqueeze(0) / 255.0 - ch_mean) / ch_std
            with torch.no_grad():
                pred_c = int(best_model(t_in.to(device)).argmax(dim=-1).item())
            if pred_c == col:
                picked = idx_i
                break

        raw3 = images[picked]
        t_in = ((torch.from_numpy(raw3).float().unsqueeze(0) / 255.0 - ch_mean) / ch_std).to(device)
        cam_map, pred_cls = cam_engine.generate(t_in)
        rgb = compose_display_rgb(raw3, "full")
        ov = overlay_cam_on_image(rgb, cam_map, alpha=0.50)

        ax0 = fig.add_subplot(sub_gs[0, col])
        ax0.imshow(rgb)
        ax0.set_title(f"真:{PHASE_NAMES[col]}\n测:{PHASE_NAMES[pred_cls]}", fontsize=8.5, fontweight="bold", color=PHASE_COLORS[col])
        ax0.set_xticks([])
        ax0.set_yticks([])
        if col == 0:
            ax0.set_ylabel("细胞合成图", fontsize=9, rotation=0, labelpad=34, va="center")

        ax1 = fig.add_subplot(sub_gs[1, col])
        ax1.imshow(ov)
        ax1.set_xticks([])
        ax1.set_yticks([])
        if col == 0:
            ax1.set_ylabel("Grad-CAM\n关注热区", fontsize=9, rotation=0, labelpad=34, va="center")

    cam_engine.remove()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig6_cell_cycle_manifold(
    features: np.ndarray,
    targets: np.ndarray,
    model_title: str,
    out_path: Path = FIG_DIR / "fig6_cell_cycle_manifold.png",
) -> tuple[Path, dict]:
    """图 6：基于 CNN 倒数第二层特征的细胞周期连续流形重建（Diffusion Map + t-SNE + 伪时间单调性）。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mf = reconstruct_cell_cycle_manifold(features, targets)
    sub_lbl = mf["labels"]
    diff = mf["diffusion_coords"]
    tsne = mf["tsne_coords"]
    pt = mf["pseudotime"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # 1. Diffusion Map（突出连续流形轨迹 + 各类质心闭环连线）
    centroids = []
    for c, (cname, col) in enumerate(zip(PHASE_NAMES, PHASE_COLORS)):
        m = sub_lbl == c
        size = 18 if c < 3 else 48
        edge = "none" if c < 3 else "#111111"
        axes[0].scatter(
            diff[m, 0], diff[m, 1], s=size, alpha=0.72 if c < 3 else 0.95,
            color=col, edgecolors=edge, linewidths=0.5, label=cname,
        )
        centroids.append(diff[m, :2].mean(axis=0))
    centroids = np.array(centroids)
    cyc_path = np.vstack([centroids, centroids[0]])
    axes[0].plot(cyc_path[:, 0], cyc_path[:, 1], color="#111111", lw=1.8, linestyle="--", alpha=0.8)
    axes[0].scatter(centroids[:, 0], centroids[:, 1], s=90, color="#111111", marker="*", zorder=6, label="各期流形质心")
    axes[0].set_title(
        f"Diffusion Map 细胞周期流形轨迹\n(DC1 顺序 Spearman ρ={mf['spearman_dc1']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Diffusion Component 1")
    axes[0].set_ylabel("Diffusion Component 2")
    axes[0].legend(fontsize=7.5, loc="best", ncol=2)
    axes[0].grid(True, linestyle="--", alpha=0.25)

    # 2. t-SNE 特征空间聚类分布
    for c, (cname, col) in enumerate(zip(PHASE_NAMES, PHASE_COLORS)):
        m = sub_lbl == c
        axes[1].scatter(
            tsne[m, 0], tsne[m, 1], s=18 if c < 3 else 45, alpha=0.72 if c < 3 else 0.95,
            color=col, edgecolors="none" if c < 3 else "#111111", linewidths=0.5, label=cname,
        )
    axes[1].set_title(f"CNN 倒数第二层特征 t-SNE 嵌入\n({model_title})", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("t-SNE Dim 1")
    axes[1].set_ylabel("t-SNE Dim 2")
    axes[1].grid(True, linestyle="--", alpha=0.25)

    # 3. 无监督伪时间随真实生物学周期推进的箱线图
    data_by_phase = [pt[sub_lbl == c] for c in range(len(PHASE_NAMES))]
    bp = axes[2].boxplot(data_by_phase, patch_artist=True, widths=0.55)
    for patch, col in zip(bp["boxes"], PHASE_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.8)
    axes[2].set_xticklabels(["G1", "S", "G2", "Pro", "Meta", "Ana", "Telo"], fontsize=9.5)
    axes[2].set_ylabel("无监督扩散伪时间 (Diffusion Pseudotime ∈ [0, 1])", fontsize=9.5)
    axes[2].set_title(
        f"扩散伪时间 (DPT) vs 真实生物周期序\n(Spearman 等级相关 ρ={mf['spearman_ring']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("无监督细胞周期连续演化轨迹重建（复现并拓展 Nature Communications 2017）", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path, mf


def plot_fig7_uncertainty_ood(
    unc: dict,
    out_path: Path = FIG_DIR / "fig7_uncertainty_ood.png",
) -> Path:
    """图 7：MC-Dropout 贝叶斯预测熵分布（正确/错误/OOD伪影）与 Risk-Coverage 人机协同曲线。"""
    setup_cn_plot_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    ent = unc["entropies"]
    corr = unc["correct"]
    ood_ent = unc["ood_entropies"]

    axes[0].hist(ent[corr], bins=28, density=True, alpha=0.65, color="#2A9D8F", label=f"预测正确 (均值={unc['mean_ent_correct']:.3f})")
    if (~corr).any():
        axes[0].hist(ent[~corr], bins=24, density=True, alpha=0.65, color="#F4A261", label=f"预测错误 (均值={unc['mean_ent_wrong']:.3f})")
    axes[0].hist(ood_ent, bins=24, density=True, alpha=0.60, color="#C81D25", label=f"OOD 异常/气泡伪影 (均值={unc['mean_ent_ood']:.3f})")
    axes[0].set_title(f"MC-Dropout 预测熵分布（OOD 检出 AUROC={unc['ood_auroc']:.3f}）", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("预测香农熵 H(p)（越高表示模型越不确定）", fontsize=10)
    axes[0].set_ylabel("概率密度", fontsize=10)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    cov = unc["coverages"] * 100
    accs = unc["accs_at_cov"] * 100
    axes[1].plot(cov, accs, marker="o", lw=2.2, color="#2E86AB")
    axes[1].fill_between(cov, accs.min() - 1.5, accs, alpha=0.14, color="#2E86AB")
    axes[1].set_title("人机协同 Risk-Coverage 曲线（丢弃高不确定性细胞交人工复核）", fontsize=10.8, fontweight="bold")
    axes[1].set_xlabel("系统自动判读覆盖率 (%)", fontsize=10)
    axes[1].set_ylabel("自动判读部分准确率 (%)", fontsize=10)
    axes[1].invert_xaxis()
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].annotate(
        f"保留 85% 低熵样本\n准确率→{np.interp(85, cov, accs):.2f}%",
        xy=(85, float(np.interp(85, cov, accs))),
        xytext=(74, float(accs.min()) + (float(accs.max()) - float(accs.min())) * 0.25),
        arrowprops={"arrowstyle": "->", "color": "#C81D25", "lw": 1.4},
        fontsize=9,
        fontweight="bold",
        color="#C81D25",
    )

    fig.suptitle("贝叶斯不确定性量化：异常伪影拒识与人机协同质量控制", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_summary_dataframe(eval_results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, r in eval_results.items():
        rows.append(
            {
                "实验模型": name,
                "准确率 (Acc)": round(r["accuracy"], 4),
                "平衡准确率 (BalAcc)": round(r["balanced_accuracy"], 4),
                "宏平均 F1": round(r["macro_f1"], 4),
                "有丝分裂4期召回": round(r["mitotic_recall"], 4),
                "闭环步数误差": round(r["mean_cyclic_error"], 4),
                "Macro-AUC": round(r["macro_auc"], 4),
                "参数量 (M)": round(r["params_m"], 2),
                "推理通量 (cells/s)": int(round(r["cells_per_sec"])),
            }
        )
    return pd.DataFrame(rows)
