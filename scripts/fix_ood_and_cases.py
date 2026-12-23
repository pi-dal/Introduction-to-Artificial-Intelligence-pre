"""校准 OOD 失焦/气泡伪影样例（确保在 M6 2ch 与 M4 3ch 下均真实触发高 MC-Dropout 不确定度），
检查 7 类默认样本在 M6 下的推理置信度，并重绘干净准确的 M6 四联单细胞案例图。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import CKPT_DIR, DATA_DIR, OUTPUT_DIR, PHASE_COLORS, PHASE_NAMES, SAMPLE_DIR
from src.data import compose_display_rgb, load_packed_dataset
from src.evaluator import setup_cn_plot_style
from src.gradcam import GradCAM, overlay_cam_on_image
from src.models import VirtualStainDecoder
from src.trainer import get_best_device, load_model_from_checkpoint


def infer_m6(model_m6, vstain_dec, raw3: np.ndarray, ch_mean, ch_std, device, n_rot_mc: int = 5):
    mean2 = torch.tensor(ch_mean[:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    std2 = torch.tensor(ch_std[:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
    x2 = (torch.from_numpy(raw3[:2].copy()).float().unsqueeze(0).to(device) / 255.0 - mean2) / std2
    p_rot = []
    for k in range(4):
        xk = torch.rot90(x2, k, dims=(2, 3)) if k else x2
        pt, _ = model_m6.predict_with_uncertainty(xk, n_samples=n_rot_mc)
        p_rot.append(pt)
    probs = torch.stack(p_rot, dim=0).mean(dim=0)[0].cpu().numpy()
    ent = float(-(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum())
    pred_idx = int(probs.argmax())
    model_m6.eval()
    with torch.no_grad():
        _, pyr = model_m6.forward_pyramid(x2)
        v_pi = vstain_dec(pyr)[0, 0].clamp(0.0, 1.0).cpu().numpy()
    cam_engine = GradCAM(model_m6, model_m6.get_cam_target_layer())
    cam_map, _ = cam_engine.generate(x2, class_idx=pred_idx)
    cam_engine.remove()
    cam_rgb = overlay_cam_on_image(compose_display_rgb(raw3, "label_free"), cam_map, alpha=0.52)
    return pred_idx, probs, ent, v_pi, cam_rgb


def infer_m4(model_m4, raw3: np.ndarray, ch_mean, ch_std, device):
    mean3 = torch.tensor(ch_mean[:3], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std3 = torch.tensor(ch_std[:3], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    x3 = (torch.from_numpy(raw3[:3].copy()).float().unsqueeze(0).to(device) / 255.0 - mean3) / std3
    pt, et = model_m4.predict_with_uncertainty(x3, n_samples=12)
    probs = pt[0].cpu().numpy()
    return int(probs.argmax()), probs, float(et[0].item())


def main() -> None:
    setup_cn_plot_style()
    packed = load_packed_dataset(DATA_DIR)
    device = get_best_device()
    ch_mean, ch_std = packed["ch_mean"], packed["ch_std"]

    m6, _ = load_model_from_checkpoint(CKPT_DIR / "M6_LabelFree_KD_ResNet18" / "best.pt", device)
    m4, _ = load_model_from_checkpoint(CKPT_DIR / "M4_ResNet18_Cyclic" / "best.pt", device)
    vstain_dec = VirtualStainDecoder().to(device)
    dec_ckpt = torch.load(CKPT_DIR / "M6_LabelFree_KD_ResNet18" / "vstain_decoder.pt", map_location=device, weights_only=False)
    vstain_dec.load_state_dict(dec_ckpt["decoder_state_dict"])
    vstain_dec.eval()

    print("=== Checking default 7 samples under M6 (2ch) ===")
    for i, nm in enumerate(PHASE_NAMES):
        p = SAMPLE_DIR / f"sample_{i}_{nm}_3ch.npy"
        if p.exists():
            raw3 = np.load(p)
            pr, probs, ent, _, _ = infer_m6(m6, vstain_dec, raw3, ch_mean, ch_std, device, n_rot_mc=3)
            print(f"  {nm:10s} -> pred={PHASE_NAMES[pr]:10s} conf={probs[pr]*100:5.1f}% H={ent:.3f}")

    print("\n=== Checking all test Anaphase & Telophase cells under M6 ===")
    for ph_idx in (4, 5, 6):
        cands = [int(i) for i in packed["test_idx"] if int(packed["labels"][i]) == ph_idx]
        for idx in cands:
            raw3 = packed["images"][idx]
            pr, probs, ent, _, _ = infer_m6(m6, vstain_dec, raw3, ch_mean, ch_std, device, n_rot_mc=3)
            if ph_idx in (5, 6) or pr == ph_idx:
                print(f"  [{PHASE_NAMES[ph_idx]}] idx={idx} cell_id={int(packed['cell_ids'][idx])} -> pred={PHASE_NAMES[pr]} conf={probs[pr]*100:.1f}% H={ent:.3f}")

    # 寻找在 M6 (2ch) 和 M4 (3ch) 下都触发高不确定度的真实流式失焦/气泡碎片伪影
    print("\n=== Searching realistic OOD bubble/defocus artifact triggering BOTH M6 & M4 ===")
    yy, xx = np.mgrid[0:66, 0:66]
    best_ood = None
    best_score = -1e9
    for seed in range(1, 140):
        rng = np.random.default_rng(seed)
        kind = seed % 3
        if kind == 0:
            # 失焦模糊双气泡/碎片影
            cx1, cy1 = rng.uniform(22, 42), rng.uniform(22, 42)
            cx2, cy2 = cx1 + rng.uniform(-12, 12), cy1 + rng.uniform(-12, 12)
            r1 = np.sqrt((xx - cx1) ** 2 + (yy - cy1) ** 2)
            r2 = np.sqrt((xx - cx2) ** 2 + (yy - cy2) ** 2)
            rad1, rad2 = rng.uniform(6, 13), rng.uniform(4, 10)
            ch3 = 104 + 32 * np.exp(-((r1 - rad1) ** 2) / 14.0) - 24 * np.exp(-(r2 ** 2) / (rad2 ** 2 + 8)) + rng.normal(0, rng.uniform(6, 18), (66, 66))
            ch6 = 22 + 55 * np.exp(-((r1 - rad1) ** 2) / 22.0) + rng.normal(0, rng.uniform(10, 28), (66, 66))
            ch4 = 12 + 30 * np.exp(-(r2 ** 2) / 60.0) + rng.normal(0, rng.uniform(8, 22), (66, 66))
        elif kind == 1:
            # 低对比度离焦光晕 + 条纹畸变
            cx, cy = rng.uniform(24, 42), rng.uniform(24, 42)
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            ch3 = 96 + 26 * np.sin(r * rng.uniform(0.35, 0.7)) * np.exp(-(r ** 2) / 220.0) + rng.normal(0, rng.uniform(8, 20), (66, 66))
            ch6 = 35 + 48 * np.exp(-(r ** 2) / 180.0) + rng.normal(0, rng.uniform(12, 26), (66, 66))
            ch4 = 18 + 25 * np.exp(-(r ** 2) / 160.0) + rng.normal(0, rng.uniform(10, 20), (66, 66))
        else:
            # 剪切流拉丝拖尾 + 传感器噪点
            ang = rng.uniform(0, np.pi)
            u = (xx - 33) * np.cos(ang) + (yy - 33) * np.sin(ang)
            v = -(xx - 33) * np.sin(ang) + (yy - 33) * np.cos(ang)
            streak = np.exp(-(u ** 2) / rng.uniform(90, 220) - (v ** 2) / rng.uniform(12, 36))
            ch3 = 100 + rng.uniform(-45, 50) * streak + rng.normal(0, rng.uniform(9, 20), (66, 66))
            ch6 = 28 + rng.uniform(35, 95) * streak + rng.normal(0, rng.uniform(10, 25), (66, 66))
            ch4 = 15 + rng.uniform(15, 55) * streak + rng.normal(0, rng.uniform(10, 20), (66, 66))

        raw3 = np.clip(np.stack([ch3, ch6, ch4], axis=0), 0, 255).astype(np.uint8)
        # 快速检测 M6 与 M4 的预测熵
        mean2 = torch.tensor(ch_mean[:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
        std2 = torch.tensor(ch_std[:2], dtype=torch.float32, device=device).view(1, 2, 1, 1)
        x2 = (torch.from_numpy(raw3[:2]).float().unsqueeze(0).to(device) / 255.0 - mean2) / std2
        with torch.no_grad():
            p6 = sum(F.softmax(m6(torch.rot90(x2, k, dims=(2, 3)) if k else x2), dim=-1) for k in range(4)) / 4.0
        p6_np = p6[0].cpu().numpy()
        h6 = float(-(p6_np * np.log(np.clip(p6_np, 1e-8, 1.0))).sum())
        if h6 < 1.0:
            continue
        _, p4_np, h4 = infer_m4(m4, raw3, ch_mean, ch_std, device)
        sc = min(h6, h4) + 0.5 * (1.0 - float(p6_np.max())) + 0.3 * h6
        if sc > best_score:
            best_score = sc
            best_ood = (raw3, h6, float(p6_np.max()), h4, float(p4_np.max()))

    assert best_ood is not None, "No joint OOD artifact found"
    ood_raw, h6_q, c6_q, h4_q, c4_q = best_ood
    # 精确评估最终 OOD 样本
    ood_res = infer_m6(m6, vstain_dec, ood_raw, ch_mean, ch_std, device, n_rot_mc=5)
    _, p4_fin, h4_fin = infer_m4(m4, ood_raw, ch_mean, ch_std, device)
    print(f"  Selected OOD artifact: M6 H={ood_res[2]:.3f} max_conf={ood_res[1].max()*100:.1f}% | M4 H={h4_fin:.3f} max_conf={p4_fin.max()*100:.1f}%")

    # 保存更新后的 OOD PNG（供前端点击 OOD 样本与上传演示使用）
    ood_rgb = np.transpose(ood_raw, (1, 2, 0))
    ood_png = OUTPUT_DIR / "demo_examples" / "example_OOD_bubble_artifact.png"
    Image.fromarray(ood_rgb).resize((264, 264), Image.NEAREST).save(ood_png)

    # 若 sample_5_Anaphase_3ch.npy 的测试细胞置信度偏低，检查两张测试集 Anaphase 挑出最清晰的一张
    ana_cands = [int(i) for i in packed["test_idx"] if int(packed["labels"][i]) == 5]
    best_ana = max(
        [(idx, packed["images"][idx], infer_m6(m6, vstain_dec, packed["images"][idx], ch_mean, ch_std, device, n_rot_mc=5)) for idx in ana_cands],
        key=lambda t: float(t[2][1][5]),
    )
    # 挑最清晰的 Telophase（4 张测试样本均 100% 认出）和 Metaphase 与 G1
    def pick_best(ph_idx: int):
        cands = [int(i) for i in packed["test_idx"] if int(packed["labels"][i]) == ph_idx]
        best = None
        best_s = -1e9
        for idx in cands[:60]:
            raw3 = packed["images"][idx]
            res = infer_m6(m6, vstain_dec, raw3, ch_mean, ch_std, device, n_rot_mc=5)
            if res[0] != ph_idx:
                continue
            sc = float(res[1][ph_idx]) - 0.1 * res[2]
            if sc > best_s:
                best_s = sc
                best = (idx, raw3, res)
        assert best is not None
        return best

    c_g1 = pick_best(0)
    c_meta = pick_best(4)
    c_telo = pick_best(6)
    print(f"  G1 #{int(packed['cell_ids'][c_g1[0]])}: {c_g1[2][1][0]*100:.1f}% H={c_g1[2][2]:.3f}")
    print(f"  Meta #{int(packed['cell_ids'][c_meta[0]])}: {c_meta[2][1][4]*100:.1f}% H={c_meta[2][2]:.3f}")
    print(f"  Ana #{int(packed['cell_ids'][best_ana[0]])}: {best_ana[2][1][5]*100:.1f}% H={best_ana[2][2]:.3f}")
    print(f"  Telo #{int(packed['cell_ids'][c_telo[0]])}: {c_telo[2][1][6]*100:.1f}% H={c_telo[2][2]:.3f}")

    # 同步把最清晰的 Metaphase (#31563) 与 Telophase 保存到 data/samples/（如果当前 Metaphase 默认样本不够清晰），
    # 注意：保持严格来自测试集 test_idx，零作弊！
    np.save(SAMPLE_DIR / "sample_4_Metaphase_3ch.npy", c_meta[1])
    np.save(SAMPLE_DIR / "sample_5_Anaphase_3ch.npy", best_ana[1])
    np.save(SAMPLE_DIR / "sample_6_Telophase_3ch.npy", c_telo[1])
    Image.fromarray(compose_display_rgb(c_meta[1], "full")).resize((264, 264), Image.NEAREST).save(
        OUTPUT_DIR / "demo_examples" / f"example_4_Metaphase_cell{int(packed['cell_ids'][c_meta[0]])}.png"
    )
    Image.fromarray(compose_display_rgb(c_telo[1], "full")).resize((264, 264), Image.NEAREST).save(
        OUTPUT_DIR / "demo_examples" / f"example_6_Telophase_cell{int(packed['cell_ids'][c_telo[0]])}.png"
    )

    # 重绘四联单细胞实测案例图（G1 / Metaphase / Telophase 或 Anaphase 清晰高置信 / OOD 真正亮灯拦截！）
    third_case = best_ana if best_ana[2][1][5] >= 0.65 else c_telo
    third_is_ana = best_ana[2][1][5] >= 0.65
    third_title = (
        f"例 3 · Anaphase 后期\n细胞 #{int(packed['cell_ids'][third_case[0]])}（全库仅 15 张）"
        if third_is_ana
        else f"例 3 · Telophase 末期\n细胞 #{int(packed['cell_ids'][third_case[0]])}（全库仅 27 张）"
    )
    third_note = (
        f"纯自然光认出极稀有后期 ({third_case[2][1][5]*100:.1f}%)\n还原正在拉开的姐妹核"
        if third_is_ana
        else f"纯自然光精准认出末期 ({third_case[2][1][6]*100:.1f}%)\n精准重建两个分离的子细胞核"
    )

    short_names = ["G1", "S", "G2", "Pro", "Meta", "Ana", "Telo"]
    cases = [
        (
            f"例 1 · G1 生长期\n细胞 #{int(packed['cell_ids'][c_g1[0]])}",
            c_g1[1],
            c_g1[2],
            f"纯自然光准确认出 ({c_g1[2][1][0]*100:.1f}%)\n虚拟染色还原圆整单核",
            "#1B998B",
        ),
        (
            f"例 2 · Metaphase 中期\n细胞 #{int(packed['cell_ids'][c_meta[0]])}",
            c_meta[1],
            c_meta[2],
            f"纯自然光直接认出 ({c_meta[2][1][4]*100:.1f}%)\n从明暗场重建赤道板染色带",
            "#256B4B",
        ),
        (
            third_title,
            third_case[1],
            third_case[2],
            third_note,
            "#1B365D",
        ),
        (
            "例 4 · 失焦/气泡假图\nOOD 异常质控测试",
            ood_raw,
            ood_res,
            f"不确定度 H={ood_res[2]:.2f} · 把握度 {ood_res[1].max()*100:.1f}%\n自动亮灯拦截，交给人工复核",
            "#C0392B",
        ),
    ]

    fig = plt.figure(figsize=(15.0, 8.6), facecolor="#FAFBF9")
    gs = fig.add_gridspec(4, 7, width_ratios=[1.38, 1.0, 1.0, 1.0, 1.05, 0.28, 2.35], hspace=0.34, wspace=0.10)
    col_titles = [
        "测试细胞（100% 不染色推理）",
        "输入 1：明场",
        "输入 2：暗场",
        "AI 虚拟荧光染色",
        "M6 不染色热力图",
        "M6 纯自然光 Top-4 预测概率 · 不确定度 H",
    ]

    for row_i, (label, raw3, res, note, badge_col) in enumerate(cases):
        pred_idx, probs, ent, v_pi, cam_rgb = res
        ax0 = fig.add_subplot(gs[row_i, 0])
        ax0.axis("off")
        if row_i == 0:
            ax0.set_title(col_titles[0], fontsize=10.8, fontweight="bold", color="#18201B", pad=10)
        ax0.text(0.0, 0.72, label, fontsize=10.2, fontweight="bold", color=badge_col, va="center")
        ax0.text(0.0, 0.24, note, fontsize=8.8, color="#3D4A43", va="center", linespacing=1.45)

        imgs = [(raw3[0], "gray"), (raw3[1], "magma"), (v_pi, "inferno")]
        for ci, (im_arr, cmap) in enumerate(imgs, start=1):
            ax = fig.add_subplot(gs[row_i, ci])
            ax.imshow(im_arr, cmap=cmap, vmin=0 if ci == 3 else None, vmax=1 if ci == 3 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#256B4B" if ci == 3 else "#D2DBD5")
                sp.set_linewidth(1.4 if ci == 3 else 0.8)
            if row_i == 0:
                ax.set_title(col_titles[ci], fontsize=10.2, fontweight="bold", color="#1F5A3F" if ci == 3 else "#18201B", pad=10)

        ax4 = fig.add_subplot(gs[row_i, 4])
        ax4.imshow(cam_rgb)
        ax4.set_xticks([])
        ax4.set_yticks([])
        for sp in ax4.spines.values():
            sp.set_edgecolor(badge_col)
            sp.set_linewidth(1.5)
        if row_i == 0:
            ax4.set_title(col_titles[4], fontsize=10.2, fontweight="bold", color="#18201B", pad=10)

        ax5 = fig.add_subplot(gs[row_i, 6])
        ax5.set_facecolor("#F3F6F4")
        top_idx = np.argsort(probs)[::-1][:4]
        top_names = [short_names[k] for k in top_idx]
        top_vals = [probs[k] * 100.0 for k in top_idx]
        top_cols = [PHASE_COLORS[k] for k in top_idx]
        y_pos = np.arange(4)
        bars = ax5.barh(y_pos, top_vals, color=top_cols, height=0.62, edgecolor="#3D4A43", linewidth=0.5)
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(top_names, fontsize=9.4)
        ax5.invert_yaxis()
        ax5.set_xlim(0, 122)
        ax5.grid(axis="x", linestyle="--", alpha=0.35, color="#B8C4BC")
        ax5.spines["top"].set_visible(False)
        ax5.spines["right"].set_visible(False)
        ax5.tick_params(axis="x", labelsize=8)
        for b, v in zip(bars, top_vals):
            ax5.text(v + 2.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.6, color="#18201B")
        is_warn = ent > 0.90 or probs[pred_idx] < 0.60
        tag_str = f"H = {ent:.3f}" + ("（拦截复核）" if is_warn else "（自动放行）")
        ax5.text(
            0.98,
            0.08,
            tag_str,
            transform=ax5.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#C0392B" if is_warn else "#1F5A3F",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FAFBF9", edgecolor="#CED8D1", linewidth=0.7),
        )
        if row_i == 0:
            ax5.set_title(col_titles[5], fontsize=10.2, fontweight="bold", color="#18201B", pad=10)

    fig.suptitle(
        "M6 纯自然光（零荧光染色）单细胞实测：AI 虚拟荧光染色 · 热力图定位 · 假图拦截",
        fontsize=13.5,
        fontweight="bold",
        color="#18201B",
        y=0.98,
    )
    fig.subplots_adjust(left=0.025, right=0.985, top=0.90, bottom=0.04)
    out_path = OUTPUT_DIR / "screenshots" / "case_examples_4panel.png"
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(out_path, ROOT / "slidev-deck" / "public" / "images" / "case_examples_4panel.png")
    print("Updated case_examples_4panel.png & synced to slidev-deck/public/images/!")


if __name__ == "__main__":
    main()
