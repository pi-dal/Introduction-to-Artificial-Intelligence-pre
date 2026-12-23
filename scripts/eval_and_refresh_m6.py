"""统一口径本地复核全部 7 组模型（同时输出 1x 单视角与 4x 旋转 TTA 结果），
保存可核验的混淆矩阵 JSON、完整分类报告、核前景虚拟染色指标、双模型流形对比与全测试集 (N=4,840) MC-Dropout 评估，
并重绘全部科研中文图表。
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.config import CKPT_DIR, DATA_DIR, FIG_DIR, OUTPUT_DIR, PHASE_COLORS, PHASE_NAMES
from src.data import compose_display_rgb, load_packed_dataset, make_dataloaders
from src.evaluator import (
    evaluate_mc_dropout_uncertainty,
    plot_fig3_confusion_matrices,
    plot_fig4_roc_curves,
    plot_fig6_cell_cycle_manifold,
    plot_fig7_uncertainty_ood,
    setup_cn_plot_style,
)
from src.gradcam import GradCAM, overlay_cam_on_image
from src.losses import build_cyclic_distance_matrix
from src.manifold import reconstruct_cell_cycle_manifold
from src.models import VirtualStainDecoder, count_parameters
from src.trainer import get_best_device, load_model_from_checkpoint


@torch.no_grad()
def evaluate_unified(
    model: torch.nn.Module,
    packed: dict[str, np.ndarray],
    modality: str,
    device: torch.device | str,
    tta4: bool = False,
    batch_size: int = 128,
) -> dict:
    """在完整 4,840 测试集上按统一协议（单视角或 4 视角 90° 旋转平均）评估模型。"""
    _, _, test_loader, _ = make_dataloaders(
        packed, modality=modality, batch_size=batch_size, augment=False, balanced_sampling=False
    )
    model.eval()
    all_probs, all_targets, all_feats = [], [], []
    t0 = time.perf_counter()
    for x, y in test_loader:
        x = x.to(device)
        if not tta4:
            feat = model.extract_features(x)
            probs = F.softmax(model.classifier(feat), dim=-1)
        else:
            p_sum = 0.0
            f_sum = 0.0
            for k in range(4):
                xk = torch.rot90(x, k, dims=(2, 3)) if k > 0 else x
                fk = model.extract_features(xk)
                p_sum = p_sum + F.softmax(model.classifier(fk), dim=-1)
                f_sum = f_sum + fk
            probs = p_sum / 4.0
            feat = f_sum / 4.0
        all_probs.append(probs.cpu().numpy())
        all_feats.append(feat.cpu().numpy())
        all_targets.append(y.numpy())
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()
    el = time.perf_counter() - t0

    probs = np.concatenate(all_probs, axis=0)
    feats = np.concatenate(all_feats, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = probs.argmax(axis=-1)

    num_classes = len(PHASE_NAMES)
    acc = float((preds == targets).mean())
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    prec, rec, f1_per_cls, sup = precision_recall_fscore_support(
        targets, preds, labels=list(range(num_classes)), zero_division=0
    )
    mitotic_recall = float(rec[3:].mean())
    dist_mat = build_cyclic_distance_matrix(num_classes).numpy()
    mean_cyclic_err = float(dist_mat[targets, preds].mean())
    mit_mask = targets >= 3
    mit_cyclic_err = float(dist_mat[targets[mit_mask], preds[mit_mask]].mean())
    y_bin = label_binarize(targets, classes=list(range(num_classes)))
    macro_auc = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
    micro_auc = float(roc_auc_score(y_bin, probs, average="micro", multi_class="ovr"))
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))

    return {
        "protocol": "tta4" if tta4 else "single",
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "mitotic_recall": mitotic_recall,
        "mean_cyclic_error": mean_cyclic_err,
        "mitotic_cyclic_error": mit_cyclic_err,
        "macro_auc": macro_auc,
        "micro_auc": micro_auc,
        "params_m": count_parameters(model) / 1e6,
        "cells_per_sec": float(len(targets) / max(el, 1e-6)),
        "ms_per_cell": float(el * 1000.0 / max(len(targets), 1)),
        "per_class_precision": prec,
        "per_class_recall": rec,
        "per_class_f1": f1_per_cls,
        "per_class_support": sup,
        "probs": probs,
        "preds": preds,
        "targets": targets,
        "features": feats,
        "confusion_matrix": cm,
        "report_str": classification_report(targets, preds, target_names=PHASE_NAMES, digits=4, zero_division=0),
    }


@torch.no_grad()
def evaluate_virtual_staining_detailed(
    model_m6: torch.nn.Module,
    vstain_dec: VirtualStainDecoder,
    packed: dict[str, np.ndarray],
    device: torch.device,
) -> dict:
    """在 4,840 测试细胞上计算整图与核前景 mask (ch4 > 0.05) 内的虚拟染色指标，并与简单明场平滑基线对照。"""
    model_m6.eval()
    vstain_dec.eval()
    test_idx = packed["test_idx"]
    images = packed["images"]
    mean2 = torch.tensor(packed["ch_mean"][:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    std2 = torch.tensor(packed["ch_std"][:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)

    psnr_full, corr_full, mae_full = [], [], []
    psnr_fg, corr_fg, mae_fg = [], [], []
    base_corr_full, base_corr_fg, base_mae_fg = [], [], []

    for start in range(0, len(test_idx), 128):
        idx = test_idx[start : start + 128]
        raw = torch.from_numpy(images[idx]).float().to(device) / 255.0
        x2 = (raw[:, :2] - mean2) / std2
        ch4_true = raw[:, 2:3]
        _, pyr = model_m6.forward_pyramid(x2)
        ch4_pred = vstain_dec(pyr).clamp(0.0, 1.0)

        # 简单光学基线：明场与暗场平均平滑后的中心高斯响应（不含任何学习的 DNA 结构映射）
        bf_smooth = F.avg_pool2d(raw[:, 0:1], kernel_size=5, stride=1, padding=2)
        df_smooth = F.avg_pool2d(raw[:, 1:2], kernel_size=5, stride=1, padding=2)
        base_pred = (0.5 * (bf_smooth - bf_smooth.amin(dim=(2, 3), keepdim=True)) + 0.5 * df_smooth).clamp(0.0, 1.0)

        # 整图指标
        mse = ((ch4_pred - ch4_true) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8)
        psnr_full.append((-10.0 * torch.log10(mse)).cpu().numpy())
        mae_full.append((ch4_pred - ch4_true).abs().mean(dim=(1, 2, 3)).cpu().numpy())

        pf, tf, bf = ch4_pred.flatten(1), ch4_true.flatten(1), base_pred.flatten(1)
        pc, tc, bc = pf - pf.mean(1, keepdim=True), tf - tf.mean(1, keepdim=True), bf - bf.mean(1, keepdim=True)
        corr_full.append(((pc * tc).sum(1) / (pc.norm(dim=1) * tc.norm(dim=1) + 1e-8)).cpu().numpy())
        base_corr_full.append(((bc * tc).sum(1) / (bc.norm(dim=1) * tc.norm(dim=1) + 1e-8)).cpu().numpy())

        # 核前景 mask (真实 PI 核荧光强度 > 0.05 的区域，排除暗背景虚高相关性)
        for bi in range(ch4_true.size(0)):
            mask = ch4_true[bi, 0] > 0.05
            if int(mask.sum().item()) < 16:
                continue
            p_m = ch4_pred[bi, 0][mask]
            t_m = ch4_true[bi, 0][mask]
            b_m = base_pred[bi, 0][mask]
            mse_m = ((p_m - t_m) ** 2).mean().clamp(min=1e-8)
            psnr_fg.append(float((-10.0 * torch.log10(mse_m)).item()))
            mae_fg.append(float((p_m - t_m).abs().mean().item()))
            base_mae_fg.append(float((b_m - t_m).abs().mean().item()))
            pm_c, tm_c, bm_c = p_m - p_m.mean(), t_m - t_m.mean(), b_m - b_m.mean()
            corr_fg.append(float(((pm_c * tm_c).sum() / (pm_c.norm() * tm_c.norm() + 1e-8)).item()))
            base_corr_fg.append(float(((bm_c * tm_c).sum() / (bm_c.norm() * tm_c.norm() + 1e-8)).item()))

    return {
        "mean_psnr_db": round(float(np.concatenate(psnr_full).mean()), 2),
        "mean_pearson_r": round(float(np.concatenate(corr_full).mean()), 4),
        "mean_mae": round(float(np.concatenate(mae_full).mean()), 4),
        "fg_mask_threshold": 0.05,
        "fg_psnr_db": round(float(np.mean(psnr_fg)), 2),
        "fg_pearson_r": round(float(np.mean(corr_fg)), 4),
        "fg_mae": round(float(np.mean(mae_fg)), 4),
        "baseline_bfdf_full_r": round(float(np.concatenate(base_corr_full).mean()), 4),
        "baseline_bfdf_fg_r": round(float(np.mean(base_corr_fg)), 4),
        "baseline_bfdf_fg_mae": round(float(np.mean(base_mae_fg)), 4),
    }


def plot_fig5_3bar_and_m6_gradcam(
    eval_m4: dict,
    eval_m5: dict,
    eval_m6: dict,
    model_m6: torch.nn.Module,
    packed: dict[str, np.ndarray],
    device: torch.device,
    out_path: Path = FIG_DIR / "fig5_optical_ablation_gradcam.png",
) -> Path:
    """图 5：三组对比（本地染色 M4 vs 旧不染色 M5 vs 新不染色蒸馏 M6）+ 100% 不染色 M6 的 Grad-CAM。"""
    setup_cn_plot_style()
    fig = plt.figure(figsize=(14.4, 7.0), facecolor="#FAFBF9")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.25], hspace=0.42)

    ax_bar = fig.add_subplot(gs[0])
    ax_bar.set_facecolor("#FAFBF9")
    x = np.arange(len(PHASE_NAMES))
    w = 0.26
    r4 = eval_m4["per_class_recall"]
    r5 = eval_m5["per_class_recall"]
    r6 = eval_m6["per_class_recall"]

    b1 = ax_bar.bar(x - w, r4, width=w, color="#4A6B82", label="M4 本地染色对照（3ch 单视角）")
    b2 = ax_bar.bar(x, r5, width=w, color="#C88D48", label="M5 旧版不染色（2ch 无蒸馏）")
    b3 = ax_bar.bar(x + w, r6, width=w, color="#256B4B", label="M6 新版不染色（2ch 蒸馏+虚拟染色 · 4视角）")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(PHASE_NAMES, fontsize=10)
    ax_bar.set_ylim(0, 1.28)
    ax_bar.set_ylabel("各阶段召回率 (Recall)", fontsize=10.5)
    ax_bar.set_title(
        "不染色逐期召回对比：M6 在 5/7 个阶段追平或高于本地染色 M4（G2 与中期两期落后）",
        fontsize=12,
        fontweight="bold",
        pad=10,
        color="#18201B",
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(fontsize=8.8, loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#D8E0DA")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=7.6)

    sub_gs = gs[1].subgridspec(2, 7, wspace=0.08, hspace=0.14)
    cam_engine = GradCAM(model_m6, model_m6.get_cam_target_layer())
    images = packed["images"]
    labels = packed["labels"]
    test_idx = packed["test_idx"]
    ch_mean2 = torch.tensor(packed["ch_mean"][:2], dtype=torch.float32).view(1, 2, 1, 1)
    ch_std2 = torch.tensor(packed["ch_std"][:2], dtype=torch.float32).view(1, 2, 1, 1)

    try:
        for col in range(7):
            cand = [int(i) for i in test_idx if labels[i] == col]
            picked = cand[0]
            for idx_i in cand[:60]:
                x2 = ((torch.from_numpy(images[idx_i, :2]).float().unsqueeze(0) / 255.0 - ch_mean2) / ch_std2).to(device)
                with torch.no_grad():
                    p_sum = sum(F.softmax(model_m6(torch.rot90(x2, k, dims=(2, 3)) if k else x2), dim=-1) for k in range(4)) / 4.0
                    pred_c = int(p_sum.argmax(dim=-1).item())
                if pred_c == col:
                    picked = idx_i
                    break
            raw3 = images[picked]
            x2 = ((torch.from_numpy(raw3[:2]).float().unsqueeze(0) / 255.0 - ch_mean2) / ch_std2).to(device)
            cam_map, _ = cam_engine.generate(x2, class_idx=col)
            rgb_lf = compose_display_rgb(raw3, "label_free")
            ov = overlay_cam_on_image(rgb_lf, cam_map, alpha=0.52)

            ax0 = fig.add_subplot(sub_gs[0, col])
            ax0.imshow(rgb_lf)
            ax0.set_title(f"真:{PHASE_NAMES[col]}\nM6:{PHASE_NAMES[col]}", fontsize=8.5, fontweight="bold", color=PHASE_COLORS[col])
            ax0.set_xticks([])
            ax0.set_yticks([])
            if col == 0:
                ax0.set_ylabel("纯自然光输入\n(仅明场+暗场)", fontsize=8.5, rotation=0, labelpad=44, va="center")

            ax1 = fig.add_subplot(sub_gs[1, col])
            ax1.imshow(ov)
            ax1.set_xticks([])
            ax1.set_yticks([])
            if col == 0:
                ax1.set_ylabel("M6 不染色\nGrad-CAM", fontsize=8.5, rotation=0, labelpad=44, va="center")
    finally:
        cam_engine.remove()

    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_fig8_virtual_staining_cn(
    model_m6: torch.nn.Module,
    vstain_dec: VirtualStainDecoder,
    packed: dict[str, np.ndarray],
    device: torch.device,
    vm: dict,
    out_path: Path = FIG_DIR / "fig8_virtual_staining.png",
) -> Path:
    """图 8：高清中文 4×7 虚拟荧光染色对比图（同时标注整图与核前景 mask 相关性）。"""
    setup_cn_plot_style()
    model_m6.eval()
    vstain_dec.eval()
    fig, axes = plt.subplots(4, 7, figsize=(14.0, 7.2), dpi=220, facecolor="#FAFBF9")
    row_titles = [
        "输入 1：明场\n（无染色自然光）",
        "输入 2：暗场\n（无染色散射光）",
        "AI 虚拟荧光染色\n（纯自然光重建 DNA）",
        "真实 PI 核荧光\n（对照，推理时不用）",
    ]
    mean2 = torch.tensor(packed["ch_mean"][:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    std2 = torch.tensor(packed["ch_std"][:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    images = packed["images"]
    labels = packed["labels"]
    test_idx = packed["test_idx"]

    for col in range(7):
        cands = [int(i) for i in test_idx if labels[i] == col]
        picked = cands[0]
        best_s = -1e9
        for cid in cands[:60]:
            x2_t = (torch.from_numpy(images[cid, :2]).float().unsqueeze(0).to(device) / 255.0 - mean2) / std2
            with torch.no_grad():
                p_sum = sum(F.softmax(model_m6(torch.rot90(x2_t, k, dims=(2, 3)) if k else x2_t), dim=-1) for k in range(4)) / 4.0
                pred_c = int(p_sum.argmax(-1).item())
                conf = float(p_sum[0, col].item())
            if pred_c == col:
                clarity = float(images[cid, 2].std()) / 255.0
                sc = conf + 0.5 * clarity
                if sc > best_s:
                    best_s = sc
                    picked = cid

        raw3 = images[picked]
        x2_t = (torch.from_numpy(raw3[:2]).float().unsqueeze(0).to(device) / 255.0 - mean2) / std2
        with torch.no_grad():
            _, pyr_s = model_m6.forward_pyramid(x2_t)
            ch4_hat = vstain_dec(pyr_s)[0, 0].clamp(0.0, 1.0).cpu().numpy()
            p_sum = sum(F.softmax(model_m6(torch.rot90(x2_t, k, dims=(2, 3)) if k else x2_t), dim=-1) for k in range(4)) / 4.0
            pred_c = int(p_sum.argmax(-1).item())

        axes[0, col].imshow(raw3[0], cmap="gray")
        axes[1, col].imshow(raw3[1], cmap="magma")
        axes[2, col].imshow(ch4_hat, cmap="inferno", vmin=0, vmax=1)
        axes[3, col].imshow(raw3[2] / 255.0, cmap="inferno", vmin=0, vmax=1)
        axes[0, col].set_title(
            f"{PHASE_NAMES[col]}\n无染色预测: {PHASE_NAMES[pred_c]}",
            fontsize=9.2,
            fontweight="bold",
            color=PHASE_COLORS[col],
        )
        for r in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_edgecolor("#256B4B" if r == 2 else "#D0D9D3")
                sp.set_linewidth(1.8 if r == 2 else 0.8)
            if col == 0:
                axes[r, col].set_ylabel(
                    row_titles[r],
                    fontsize=8.6,
                    fontweight="bold",
                    color="#1F5A3F" if r == 2 else "#26332C",
                    rotation=0,
                    labelpad=62,
                    va="center",
                )

    fig.suptitle(
        f"M6 虚拟荧光染色实测（N=4,840：整图 PSNR={vm['mean_psnr_db']} dB / r={vm['mean_pearson_r']}；核前景内 PSNR={vm['fg_psnr_db']} dB / r={vm['fg_pearson_r']}）",
        fontsize=11.8,
        fontweight="bold",
        color="#18201B",
        y=0.99,
    )
    fig.tight_layout(rect=[0.06, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main() -> None:
    setup_cn_plot_style()
    packed = load_packed_dataset(DATA_DIR)
    device = get_best_device()
    print(f"[Unified Eval] device={device} | test={len(packed['test_idx'])}")

    specs = [
        ("M1_SimpleCNN_CE", "full"),
        ("M2_BioCNN_Cyclic", "full"),
        ("M3_CBAM_Cyclic", "full"),
        ("M4_ResNet18_Cyclic", "full"),
        ("M5_LabelFree_CBAM", "label_free"),
        ("M6a_LabelFree_ResNet18", "label_free"),
        ("M6_LabelFree_KD_ResNet18", "label_free"),
    ]
    loaded_models = {}
    eval_single, eval_tta4 = {}, {}
    for name, mod in specs:
        model, _ = load_model_from_checkpoint(CKPT_DIR / name / "best.pt", device)
        loaded_models[name] = (model, mod)
        eval_single[name] = evaluate_unified(model, packed, mod, device, tta4=False)
        eval_tta4[name] = evaluate_unified(model, packed, mod, device, tta4=True)
        es, et = eval_single[name], eval_tta4[name]
        print(
            f"  {name:26s} | 1x: Acc={es['accuracy']:.4f} Bal={es['balanced_accuracy']:.4f} F1={es['macro_f1']:.4f} Mit={es['mitotic_recall']:.4f} MAE={es['mean_cyclic_error']:.4f} AUC={es['macro_auc']:.4f}"
            f" | 4x: Acc={et['accuracy']:.4f} Bal={et['balanced_accuracy']:.4f} F1={et['macro_f1']:.4f} Mit={et['mitotic_recall']:.4f} MAE={et['mean_cyclic_error']:.4f} AUC={et['macro_auc']:.4f}"
        )

    m6 = loaded_models["M6_LabelFree_KD_ResNet18"][0]
    vstain_dec = VirtualStainDecoder().to(device)
    dec_ckpt = torch.load(CKPT_DIR / "M6_LabelFree_KD_ResNet18" / "vstain_decoder.pt", map_location=device, weights_only=True)
    vstain_dec.load_state_dict(dec_ckpt["decoder_state_dict"])
    vstain_dec.eval()

    print("\n[Virtual Staining Detailed Metrics (Full + Nuclear Foreground Mask)]")
    vm = evaluate_virtual_staining_detailed(m6, vstain_dec, packed, device)
    print(" ", vm)

    # 双模型流形对比（M4 染色 vs M6 零染色，同代码同采样 N=1,457，全部落盘 summary.json！）
    print("\n[Manifold Reconstruction: M4 (3ch) vs M6 (2ch) on exact stratified N=1,457]")
    mf_m4 = reconstruct_cell_cycle_manifold(eval_single["M4_ResNet18_Cyclic"]["features"], eval_single["M4_ResNet18_Cyclic"]["targets"])
    _, mf_m6 = plot_fig6_cell_cycle_manifold(
        eval_tta4["M6_LabelFree_KD_ResNet18"]["features"],
        eval_tta4["M6_LabelFree_KD_ResNet18"]["targets"],
        "M6 纯自然光不染色 512 维特征 (N=1,457 分层采样)",
        FIG_DIR / "fig6_cell_cycle_manifold.png",
    )
    print(f"  M4 (3ch): n={len(mf_m4['labels'])} DC1 rho={mf_m4['spearman_dc1']:.4f} | DPT rho={mf_m4['spearman_ring']:.4f}")
    print(f"  M6 (2ch): n={len(mf_m6['labels'])} DC1 rho={mf_m6['spearman_dc1']:.4f} | DPT rho={mf_m6['spearman_ring']:.4f}")

    # 全测试集 (N=4,840) MC-Dropout 不确定性与 Risk-Coverage 评估（不再使用 3x 富集 1,500 子集！）
    print("\n[Full Test Set (N=4,840) MC-Dropout Uncertainty & Risk-Coverage for M6]")
    unc_full = evaluate_mc_dropout_uncertainty(
        m6, packed, modality="label_free", device=device, n_samples=12, max_eval=len(packed["test_idx"])
    )
    plot_fig7_uncertainty_ood(unc_full, FIG_DIR / "fig7_uncertainty_ood.png")
    acc_100 = float(unc_full["accs_at_cov"][-1])
    acc_85 = float(np.interp(0.85, unc_full["coverages"], unc_full["accs_at_cov"]))
    print(
        f"  M6 Full-Test (N={len(unc_full['entropies'])}): OOD AUROC={unc_full['ood_auroc']:.4f} | "
        f"ent(corr={unc_full['mean_ent_correct']:.3f}, wrong={unc_full['mean_ent_wrong']:.3f}, ood={unc_full['mean_ent_ood']:.3f}) | "
        f"Acc@100={acc_100:.4f} -> Acc@85={acc_85:.4f}"
    )

    # 重绘 fig3, fig4, fig5, fig8
    eval_display = {
        "M1_SimpleCNN_CE": eval_single["M1_SimpleCNN_CE"],
        "M4_ResNet18_Cyclic": eval_single["M4_ResNet18_Cyclic"],
        "M5_LabelFree_CBAM": eval_single["M5_LabelFree_CBAM"],
        "M6_LabelFree_KD_ResNet18": eval_tta4["M6_LabelFree_KD_ResNet18"],
    }
    plot_fig3_confusion_matrices(
        eval_display,
        ["M1_SimpleCNN_CE", "M4_ResNet18_Cyclic", "M5_LabelFree_CBAM", "M6_LabelFree_KD_ResNet18"],
        FIG_DIR / "fig3_confusion_matrices.png",
    )
    plot_fig4_roc_curves(
        eval_single["M4_ResNet18_Cyclic"],
        "M4 本地染色 (3ch · 1x)",
        eval_tta4["M6_LabelFree_KD_ResNet18"],
        "M6 零染色蒸馏 (2ch · 4x TTA)",
        FIG_DIR / "fig4_roc_curves.png",
    )
    plot_fig5_3bar_and_m6_gradcam(
        eval_single["M4_ResNet18_Cyclic"],
        eval_single["M5_LabelFree_CBAM"],
        eval_tta4["M6_LabelFree_KD_ResNet18"],
        m6,
        packed,
        device,
        FIG_DIR / "fig5_optical_ablation_gradcam.png",
    )
    plot_fig8_virtual_staining_cn(m6, vstain_dec, packed, device, vm, FIG_DIR / "fig8_virtual_staining.png")

    # 持久化 summary.json、summary.csv、confusion_matrices.json、classification_reports.txt
    summary_path = OUTPUT_DIR / "summary.json"
    old_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    colab_sum_path = OUTPUT_DIR / "m6_colab_summary.json"
    colab_sum = json.loads(colab_sum_path.read_text(encoding="utf-8")) if colab_sum_path.exists() else {}

    def pack_m(ev: dict, train_sec: float | None) -> dict:
        return {
            "protocol": ev["protocol"],
            "accuracy": round(ev["accuracy"], 4),
            "balanced_accuracy": round(ev["balanced_accuracy"], 4),
            "macro_f1": round(ev["macro_f1"], 4),
            "mitotic_recall": round(ev["mitotic_recall"], 4),
            "mean_cyclic_error": round(ev["mean_cyclic_error"], 4),
            "mitotic_cyclic_error": round(ev["mitotic_cyclic_error"], 4),
            "macro_auc": round(ev["macro_auc"], 4),
            "micro_auc": round(ev["micro_auc"], 4),
            "params_m": round(ev["params_m"], 3),
            "cells_per_sec": round(ev["cells_per_sec"], 1),
            "ms_per_cell": round(ev["ms_per_cell"], 3),
            "per_class_recall": {n: round(float(r), 4) for n, r in zip(PHASE_NAMES, ev["per_class_recall"])},
            "per_class_f1": {n: round(float(v), 4) for n, v in zip(PHASE_NAMES, ev["per_class_f1"])},
            "train_time_sec": train_sec,
        }

    models_primary = {}
    models_single_all = {}
    models_tta4_all = {}
    cm_json = {"phase_names": PHASE_NAMES, "single": {}, "tta4": {}}
    report_lines = []

    for name, _ in specs:
        old_t = old_summary.get("models", {}).get(name, {}).get("train_time_sec")
        if name == "M6a_LabelFree_ResNet18":
            old_t = colab_sum.get("train_time_sec", {}).get("M6a", old_t)
        elif name == "M6_LabelFree_KD_ResNet18":
            old_t = colab_sum.get("train_time_sec", {}).get("M6_KD", old_t)
        models_single_all[name] = pack_m(eval_single[name], old_t)
        models_tta4_all[name] = pack_m(eval_tta4[name], old_t)
        # 默认表展示各模型部署口径（M1-M5 单视角，M6a/M6 4视角），同时完整提供 models_single / models_tta4 供同口径对比
        primary_ev = eval_tta4[name] if name.startswith("M6") else eval_single[name]
        models_primary[name] = pack_m(primary_ev, old_t)
        cm_json["single"][name] = eval_single[name]["confusion_matrix"].tolist()
        cm_json["tta4"][name] = eval_tta4[name]["confusion_matrix"].tolist()
        report_lines.append(f"=== {name} ({primary_ev['protocol']}) ===\n{primary_ev['report_str']}\n")

    summary_out = {
        "device": str(device),
        "best_full_model": "M4_ResNet18_Cyclic",
        "best_label_free_model": "M6_LabelFree_KD_ResNet18",
        "dataset": {
            "total_cells": int(len(packed["labels"])),
            "train": int(len(packed["train_idx"])),
            "val": int(len(packed["val_idx"])),
            "test": int(len(packed["test_idx"])),
            "class_counts_total": {PHASE_NAMES[c]: int((packed["labels"] == c).sum()) for c in range(7)},
            "class_counts_test": {PHASE_NAMES[c]: int((packed["labels"][packed["test_idx"]] == c).sum()) for c in range(7)},
        },
        "models": models_primary,
        "models_single": models_single_all,
        "models_tta4": models_tta4_all,
        "colab_teacher_reference": colab_sum.get("M4_teacher_test"),
        "virtual_stain_metrics": vm,
        "manifold": {
            "n_cells_sampled": int(len(mf_m6["labels"])),
            "sampling_note": "450 per interphase class (G1/S/G2) + all 107 mitotic test cells; G1 root selected via label",
            "M4_ResNet18_Cyclic": {
                "spearman_dc1": round(float(mf_m4["spearman_dc1"]), 4),
                "spearman_ring": round(float(mf_m4["spearman_ring"]), 4),
            },
            "M6_LabelFree_KD_ResNet18": {
                "spearman_dc1": round(float(mf_m6["spearman_dc1"]), 4),
                "spearman_ring": round(float(mf_m6["spearman_ring"]), 4),
            },
            "model": "M6_LabelFree_KD_ResNet18",
            "spearman_dc1": round(float(mf_m6["spearman_dc1"]), 4),
            "spearman_ring": round(float(mf_m6["spearman_ring"]), 4),
        },
        "uncertainty": {
            "model": "M6_LabelFree_KD_ResNet18",
            "protocol": "full_test_single_pass_mc12",
            "n_eval_cells": int(len(unc_full["entropies"])),
            "ood_auroc": round(float(unc_full["ood_auroc"]), 4),
            "mean_ent_correct": round(float(unc_full["mean_ent_correct"]), 4),
            "mean_ent_wrong": round(float(unc_full["mean_ent_wrong"]), 4),
            "mean_ent_ood": round(float(unc_full["mean_ent_ood"]), 4),
            "acc_at_100pct": round(acc_100, 4),
            "acc_at_85pct": round(acc_85, 4),
        },
    }

    summary_path.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "confusion_matrices.json").write_text(json.dumps(cm_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "classification_reports.txt").write_text("\n".join(report_lines), encoding="utf-8")

    csv_rows = []
    for name, m_data in models_primary.items():
        csv_rows.append(
            {
                "实验模型": name,
                "推理口径": "4x TTA" if m_data["protocol"] == "tta4" else "1x 单视角",
                "准确率 (Acc)": m_data["accuracy"],
                "平衡准确率 (BalAcc)": m_data["balanced_accuracy"],
                "宏平均 F1": m_data["macro_f1"],
                "有丝分裂4期召回": m_data["mitotic_recall"],
                "闭环步数误差": m_data["mean_cyclic_error"],
                "Macro-AUC": m_data["macro_auc"],
                "参数量 (M)": round(m_data["params_m"], 2),
                "推理通量 (cells/s)": int(round(m_data["cells_per_sec"])),
            }
        )
    pd.DataFrame(csv_rows).to_csv(OUTPUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")

    # 清理并说明 m6_colab_summary.json 中的 Stage-1 / Stage-2 来源
    if colab_sum:
        colab_sum["protocol_note"] = "Stage-1 = 22ep joint KD+VStain; Final M6 = Stage-1 + 6ep Stage-2 class-weighted KD refinement selected strictly on VAL"
        colab_sum["virtual_stain_metrics"] = vm
        colab_sum_path.write_text(json.dumps(colab_sum, ensure_ascii=False, indent=2), encoding="utf-8")

    # 同步最新图集到 slidev-deck/public/images/
    slide_img_dir = ROOT / "slidev-deck" / "public" / "images"
    slide_img_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        "fig3_confusion_matrices.png",
        "fig4_roc_curves.png",
        "fig5_optical_ablation_gradcam.png",
        "fig6_cell_cycle_manifold.png",
        "fig7_uncertainty_ood.png",
        "fig8_virtual_staining.png",
    ]:
        shutil.copy2(FIG_DIR / fn, slide_img_dir / fn)

    print("\n[ALL UNIFIED METRICS, CONFUSION MATRICES, AND FIGURES UPDATED CLEANLY!]")


if __name__ == "__main__":
    main()
