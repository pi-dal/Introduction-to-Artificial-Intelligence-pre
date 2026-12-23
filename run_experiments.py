"""端到端运行 BBBC048 五组 CNN 对比实验、光学消融、细胞周期流形重建与不确定性评估。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import CKPT_DIR, DATA_DIR, FIG_DIR, OUTPUT_DIR, PHASE_NAMES, SAMPLE_DIR
from src.data import compose_display_rgb, load_packed_dataset
from src.evaluator import (
    build_summary_dataframe,
    evaluate_mc_dropout_uncertainty,
    evaluate_model_full,
    plot_fig1_dataset_eda,
    plot_fig2_training_curves,
    plot_fig3_confusion_matrices,
    plot_fig4_roc_curves,
    plot_fig5_optical_ablation_and_gradcam,
    plot_fig6_cell_cycle_manifold,
    plot_fig7_uncertainty_ood,
)
from src.trainer import (
    TrainConfig,
    get_best_device,
    load_model_from_checkpoint,
    train_experiment_sync,
)


def export_demo_samples(packed: dict[str, np.ndarray], sample_dir: Path = SAMPLE_DIR) -> None:
    """导出 7 个细胞周期的真实测试集样图（3 通道合并图 + NPZ 原始三通道），供 Gradio 演示使用。"""
    sample_dir.mkdir(parents=True, exist_ok=True)
    images = packed["images"]
    labels = packed["labels"]
    test_idx = packed["test_idx"]

    for c, name in enumerate(PHASE_NAMES):
        cands = [int(i) for i in test_idx if labels[i] == c]
        # 挑选核荧光对比度较清晰的测试细胞
        stds = [float(images[i, 2].std()) for i in cands]
        pick = cands[int(np.argsort(stds)[int(len(stds) * 0.7)])]
        raw3 = images[pick]
        rgb = compose_display_rgb(raw3, "full")
        Image.fromarray(rgb).save(sample_dir / f"sample_{c}_{name}_rgb.png")
        np.save(sample_dir / f"sample_{c}_{name}_3ch.npy", raw3)


def run_all_experiments(
    epochs_baseline: int = 12,
    epochs_main: int = 16,
    batch_size: int = 128,
    skip_trained: bool = False,
) -> dict:
    t_start = time.perf_counter()
    device = get_best_device()
    print(f"================ BBBC048 细胞周期多架构 CNN 实验启动 | Device={device} ================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    packed = load_packed_dataset(DATA_DIR)
    export_demo_samples(packed, SAMPLE_DIR)

    # 图 1：数据集 EDA 与 7 周期×4 视图真实显微图谱
    plot_fig1_dataset_eda(packed, FIG_DIR / "fig1_dataset_eda.png")
    print("[Plot] 已生成 fig1_dataset_eda.png")

    # 五组严格控制变量实验设计：
    # M1: 教材基线 3层 CNN + 普通交叉熵 + 无平衡采样（暴露 955:1 长尾坍塌）
    # M2: 4层残差 BioCNN + 旋转增强 + 循环序数损失 + 温和平衡采样（架构+损失跃升）
    # M3: CBAM 注意力 CNN + GELU + AdamW + 循环序数损失（注意力与超参优化）
    # M4: ResNet-18 预训练微调 + MC-Dropout + 循环序数损失（深层迁移学习上限）
    # M5: 无标记光学消融（仅明场Ch3 + 暗场Ch6，完全屏蔽有毒 PI 核荧光 Ch4！）
    experiments = [
        TrainConfig(
            exp_name="M1_SimpleCNN_CE",
            model_name="simple_cnn",
            modality="full",
            activation="relu",
            loss_name="ce",
            optimizer="adam",
            lr=1e-3,
            batch_size=batch_size,
            epochs=epochs_baseline,
            augment=False,
            balanced_sampling=False,
            use_cosine_lr=False,
        ),
        TrainConfig(
            exp_name="M2_BioCNN_Cyclic",
            model_name="bio_cnn",
            modality="full",
            activation="relu",
            loss_name="cyclic",
            optimizer="adamw",
            lr=1.2e-3,
            batch_size=batch_size,
            epochs=epochs_main,
            augment=True,
            balanced_sampling=True,
            use_cosine_lr=True,
        ),
        TrainConfig(
            exp_name="M3_CBAM_Cyclic",
            model_name="cbam_cellnet",
            modality="full",
            activation="gelu",
            loss_name="cyclic",
            optimizer="adamw",
            lr=1.2e-3,
            batch_size=batch_size,
            epochs=epochs_main,
            augment=True,
            balanced_sampling=True,
            use_cosine_lr=True,
        ),
        TrainConfig(
            exp_name="M4_ResNet18_Cyclic",
            model_name="resnet18",
            modality="full",
            activation="relu",
            loss_name="cyclic",
            optimizer="adamw",
            lr=6e-4,
            batch_size=batch_size,
            epochs=epochs_main,
            augment=True,
            balanced_sampling=True,
            use_cosine_lr=True,
            pretrained=True,
        ),
        TrainConfig(
            exp_name="M5_LabelFree_CBAM",
            model_name="cbam_cellnet",
            modality="label_free",
            activation="gelu",
            loss_name="cyclic",
            optimizer="adamw",
            lr=1.2e-3,
            batch_size=batch_size,
            epochs=epochs_main,
            augment=True,
            balanced_sampling=True,
            use_cosine_lr=True,
        ),
    ]

    histories: dict[str, dict[str, list[float]]] = {}
    eval_results: dict[str, dict] = {}
    trained_models = {}

    for cfg in experiments:
        best_path = CKPT_DIR / cfg.exp_name / "best.pt"
        print(f"\n--- 运行实验：{cfg.exp_name} ({cfg.model_name}, modality={cfg.modality}, loss={cfg.loss_name}) ---")
        if skip_trained and best_path.exists():
            print(f"[Skip] 加载已有最优断点：{best_path}")
            model, payload = load_model_from_checkpoint(best_path, device)
            histories[cfg.exp_name] = payload["history"]
        else:
            res = train_experiment_sync(packed, cfg, verbose=True)
            histories[cfg.exp_name] = res["history"]
            model, _ = load_model_from_checkpoint(Path(res["best_ckpt"]), device)

        trained_models[cfg.exp_name] = (model, cfg.modality)
        ev = evaluate_model_full(model, packed, modality=cfg.modality, device=device, batch_size=batch_size)
        eval_results[cfg.exp_name] = ev
        print(
            f"[Test] {cfg.exp_name} | Acc={ev['accuracy']:.4f} | BalAcc={ev['balanced_accuracy']:.4f} | "
            f"Macro-F1={ev['macro_f1']:.4f} | MitoticRec={ev['mitotic_recall']:.4f} | "
            f"CycErr={ev['mean_cyclic_error']:.4f} | MacroAUC={ev['macro_auc']:.4f} | "
            f"{ev['cells_per_sec']:.0f} cells/s"
        )

    # 按验证集表现选出全通道综合最优模型（严格杜绝用测试集选模型）
    full_names = [c.exp_name for c in experiments if c.modality == "full"]
    best_full_name = max(
        full_names,
        key=lambda k: 0.5 * max(histories[k].get("val_bal_acc", [0.0]))
        + 0.5 * max(histories[k].get("val_macro_f1", [0.0])),
    )
    lf_name = "M5_LabelFree_CBAM"
    best_model, _ = trained_models[best_full_name]
    print(f"\n[Best Full-Channel Model] {best_full_name}")

    # 生成图 2 - 图 7
    plot_fig2_training_curves(histories, FIG_DIR / "fig2_training_curves.png")
    plot_fig3_confusion_matrices(
        eval_results,
        ["M1_SimpleCNN_CE", "M3_CBAM_Cyclic", "M4_ResNet18_Cyclic", lf_name],
        FIG_DIR / "fig3_confusion_matrices.png",
    )
    plot_fig4_roc_curves(
        eval_results[best_full_name],
        best_full_name,
        eval_results[lf_name],
        lf_name,
        FIG_DIR / "fig4_roc_curves.png",
    )
    plot_fig5_optical_ablation_and_gradcam(
        eval_results[best_full_name],
        eval_results[lf_name],
        best_model,
        packed,
        device,
        FIG_DIR / "fig5_optical_ablation_gradcam.png",
    )
    _, mf_info = plot_fig6_cell_cycle_manifold(
        eval_results[best_full_name]["features"],
        eval_results[best_full_name]["targets"],
        best_full_name,
        FIG_DIR / "fig6_cell_cycle_manifold.png",
    )
    unc_info = evaluate_mc_dropout_uncertainty(
        best_model, packed, modality="full", device=device, n_samples=12
    )
    plot_fig7_uncertainty_ood(unc_info, FIG_DIR / "fig7_uncertainty_ood.png")
    print("[Plot] 已生成全部 7 张科研级评估图表！")

    # 合并已有 summary.json（保留 M6a/M6 及虚拟染色结果，避免重跑 M1-M5 时覆盖丢失）
    summary_path = OUTPUT_DIR / "summary.json"
    existing_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    preserved_models = {
        k: v for k, v in existing_summary.get("models", {}).items() if k not in eval_results
    }

    summary_json = {
        "device": str(device),
        "total_runtime_sec": round(time.perf_counter() - t_start, 1),
        "best_full_model": best_full_name,
        "best_label_free_model": existing_summary.get("best_label_free_model", lf_name),
        "dataset": {
            "total_cells": int(len(packed["labels"])),
            "train": int(len(packed["train_idx"])),
            "val": int(len(packed["val_idx"])),
            "test": int(len(packed["test_idx"])),
            "class_counts_total": {
                PHASE_NAMES[c]: int((packed["labels"] == c).sum()) for c in range(len(PHASE_NAMES))
            },
            "class_counts_test": {
                PHASE_NAMES[c]: int((packed["labels"][packed["test_idx"]] == c).sum())
                for c in range(len(PHASE_NAMES))
            },
        },
        "models": {},
        "manifold": existing_summary.get("manifold") or {
            "model": best_full_name,
            "spearman_ring": round(float(mf_info["spearman_ring"]), 4),
            "spearman_dc1": round(float(mf_info["spearman_dc1"]), 4),
        },
        "uncertainty": existing_summary.get("uncertainty") or {
            "model": best_full_name,
            "ood_auroc": round(float(unc_info["ood_auroc"]), 4),
            "mean_ent_correct": round(float(unc_info["mean_ent_correct"]), 4),
            "mean_ent_wrong": round(float(unc_info["mean_ent_wrong"]), 4),
            "mean_ent_ood": round(float(unc_info["mean_ent_ood"]), 4),
            "acc_at_100pct": round(float(unc_info["accs_at_cov"][-1]), 4),
            "acc_at_85pct": round(
                float(np.interp(0.85, unc_info["coverages"], unc_info["accs_at_cov"])), 4
            ),
        },
    }
    if "virtual_stain_metrics" in existing_summary:
        summary_json["virtual_stain_metrics"] = existing_summary["virtual_stain_metrics"]

    report_lines = []
    for name, ev in eval_results.items():
        summary_json["models"][name] = {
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
            "per_class_recall": {
                PHASE_NAMES[c]: round(float(ev["per_class_recall"][c]), 4) for c in range(len(PHASE_NAMES))
            },
            "per_class_f1": {
                PHASE_NAMES[c]: round(float(ev["per_class_f1"][c]), 4) for c in range(len(PHASE_NAMES))
            },
            "train_time_sec": round(float(sum(histories[name]["epoch_time"])), 1),
        }
        report_lines.append(f"=== {name} ===\n{ev['report_str']}\n")
    summary_json["models"].update(preserved_models)

    summary_path.write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    df_summary = build_summary_dataframe(eval_results)
    df_summary.to_csv(OUTPUT_DIR / "summary.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "classification_reports.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\n================ 五组实验汇总表 ================")
    print(df_summary.to_string(index=False))
    print(
        f"\n流形重建 Spearman ρ (DC1={summary_json['manifold']['spearman_dc1']}, "
        f"Ring={summary_json['manifold']['spearman_ring']}) | "
        f"MC-Dropout OOD AUROC={summary_json['uncertainty']['ood_auroc']} | "
        f"总耗时 {summary_json['total_runtime_sec']}s"
    )
    return summary_json


if __name__ == "__main__":
    run_all_experiments()
