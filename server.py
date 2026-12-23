"""BBBC048 活细胞有丝分裂周期识别与流形重建系统 — FastAPI 实时后端服务。

直接封装已验证的 PyTorch 模型与训练状态机（零模拟数据），并自动托管构建后的 Vue 3 + UnoCSS + @antfu/design 前端：
- 默认绑定 127.0.0.1（仅本机访问），全路径经 resolve() + is_relative_to() 隔离，权重采用 weights_only=True 安全加载。
- 开发模式：uv run python server.py --port 8000（配合 web/ 下 pnpm dev 代理 /api）
- 生产/演示模式：uv run python server.py --port 8000（浏览器打开 http://127.0.0.1:8000）
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from src.config import (
    CKPT_DIR,
    DATA_DIR,
    FIG_DIR,
    OUTPUT_DIR,
    PHASE_BIOLOGY_CARDS,
    PHASE_CN,
    PHASE_COLORS,
    PHASE_NAMES,
    SAMPLE_DIR,
)
from src.data import compose_display_rgb, load_packed_dataset
from src.gradcam import GradCAM, overlay_cam_on_image
from src.models import VirtualStainDecoder
from src.trainer import (
    TrainConfig,
    TrainingController,
    get_best_device,
    load_model_from_checkpoint,
    safe_exp_dir,
)

ROOT = Path(__file__).resolve().parent
WEB_DIST = (ROOT / "web" / "dist").resolve()
DEMO_DIR = (OUTPUT_DIR / "demo_examples").resolve()
SHOT_DIR = (OUTPUT_DIR / "screenshots").resolve()
BATCH_CSV_DIR = Path(tempfile.gettempdir()) / "bbbc048_batch_csv"
BATCH_CSV_DIR.mkdir(parents=True, exist_ok=True)
TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")

# 全局运行态（惰性缓存已加载模型，线程锁保护共享模型推理状态）
_PACKED: dict[str, np.ndarray] | None = None
_DEVICE: torch.device | None = None
_CONTROLLER: TrainingController | None = None
_MODEL_CACHE: dict[str, tuple[Any, dict, float]] = {}
_VSTAIN_CACHE: dict[str, tuple[VirtualStainDecoder, float]] = {}
_CKPT_META_CACHE: dict[str, tuple[dict[str, Any], float]] = {}
_INFER_LOCK = threading.Lock()
_RUNTIME_LOCK = threading.Lock()


def resolve_within(base_dir: Path, rel_path: str) -> Path:
    """将相对路径解析并严格限制在 base_dir 目录树内，拦截 .. 与编码穿越。"""
    if not rel_path or rel_path.startswith(("/", "\\")) or "\x00" in rel_path:
        raise HTTPException(status_code=400, detail="非法路径参数")
    base = base_dir.resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise HTTPException(status_code=403, detail="禁止访问目标目录之外的文件")
    return target


def sanitize_csv_cell(val: Any) -> Any:
    """防止导出 CSV 时恶意文件名触发电子表格公式注入 (=, +, -, @, tab, cr)。"""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


def get_runtime():
    global _PACKED, _DEVICE, _CONTROLLER
    with _RUNTIME_LOCK:
        if _PACKED is None:
            _PACKED = load_packed_dataset(DATA_DIR)
            _DEVICE = get_best_device()
            _CONTROLLER = TrainingController(_PACKED)
    return _PACKED, _DEVICE, _CONTROLLER


def _inspect_ckpt_config(ckpt_path: Path) -> dict[str, Any]:
    """读取 checkpoint 内真实保存的 config 元数据（带 mtime 缓存），而非靠文件夹名猜测。"""
    key = str(ckpt_path)
    mtime = ckpt_path.stat().st_mtime
    cached = _CKPT_META_CACHE.get(key)
    if cached is not None and cached[1] == mtime:
        return cached[0]
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
    except Exception:
        cfg = {}
    _CKPT_META_CACHE[key] = (cfg, mtime)
    return cfg


def list_checkpoints() -> list[dict[str, Any]]:
    if not CKPT_DIR.exists():
        return []
    priority = {
        "M6_LabelFree_KD_ResNet18/best.pt": 0,
        "M6a_LabelFree_ResNet18/best.pt": 1,
        "M4_ResNet18_Cyclic/best.pt": 2,
        "M5_LabelFree_CBAM/best.pt": 3,
        "M3_CBAM_Cyclic/best.pt": 4,
        "M2_BioCNN_Cyclic/best.pt": 5,
        "M1_SimpleCNN_CE/best.pt": 6,
    }
    found = [
        p
        for p in sorted(CKPT_DIR.glob("*/*.pt"), key=lambda p: str(p.relative_to(CKPT_DIR)))
        if p.name != "vstain_decoder.pt"
    ]
    found.sort(
        key=lambda p: (
            priority.get(str(p.relative_to(CKPT_DIR)), 10),
            0 if p.name == "best.pt" else 1,
            str(p.relative_to(CKPT_DIR)),
        )
    )
    items = []
    for p in found:
        rel = str(p.relative_to(CKPT_DIR))
        exp = p.parent.name
        cfg = _inspect_ckpt_config(p)
        modality = cfg.get("modality") or ("label_free" if "LabelFree" in exp else "full")
        use_tta4 = bool(cfg.get("use_tta4", exp.startswith("M6")))
        items.append(
            {
                "id": rel,
                "exp": exp,
                "file": p.name,
                "modality": modality,
                "use_tta4": use_tta4,
                "size_bytes": p.stat().st_size,
            }
        )
    return items


def get_cached_model(rel_ckpt: str):
    _, device, _ = get_runtime()
    ckpt_path = resolve_within(CKPT_DIR, rel_ckpt)
    if not ckpt_path.exists() or not ckpt_path.is_file() or ckpt_path.name == "vstain_decoder.pt":
        raise HTTPException(status_code=404, detail=f"断点不存在: {rel_ckpt}")
    mtime = ckpt_path.stat().st_mtime
    cached = _MODEL_CACHE.get(str(ckpt_path))
    if cached is None or cached[2] != mtime:
        model, payload = load_model_from_checkpoint(ckpt_path, device)
        _MODEL_CACHE[str(ckpt_path)] = (model, payload, mtime)
    return _MODEL_CACHE[str(ckpt_path)][0], _MODEL_CACHE[str(ckpt_path)][1]


def get_cached_vstain_decoder(rel_ckpt: str) -> VirtualStainDecoder | None:
    _, device, _ = get_runtime()
    ckpt_path = resolve_within(CKPT_DIR, rel_ckpt)
    dec_path = ckpt_path.parent / "vstain_decoder.pt"
    if not dec_path.exists() or not dec_path.is_file():
        return None
    mtime = dec_path.stat().st_mtime
    key = str(dec_path)
    cached = _VSTAIN_CACHE.get(key)
    if cached is None or cached[1] != mtime:
        dec = VirtualStainDecoder().to(device)
        payload = torch.load(dec_path, map_location=device, weights_only=True)
        dec.load_state_dict(payload["decoder_state_dict"])
        dec.eval()
        _VSTAIN_CACHE[key] = (dec, mtime)
    return _VSTAIN_CACHE[key][0]


def array_to_png_data_url(arr: np.ndarray, size: int = 264) -> str:
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    else:
        pil = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if size and (pil.width != size or pil.height != size):
        pil = pil.resize((size, size), Image.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def colorize_channel(ch: np.ndarray, mode: str) -> np.ndarray:
    """将单通道 66x66 显微图像着色为科学伪彩 RGB，保持真实光学语义。"""
    f = ch.astype(np.float32) / 255.0
    if mode == "bf":
        g = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)
    if mode == "df":
        r = np.clip(np.power(f, 1.8) * 230, 0, 255)
        g = np.clip(np.power(f, 0.85) * 245, 0, 255)
        b = np.clip(np.power(f, 0.65) * 210 + 18, 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)
    r = np.clip(np.power(f, 0.6) * 255, 0, 255)
    g = np.clip(np.power(f, 1.4) * 195, 0, 255)
    b = np.clip(np.power(f, 0.9) * 165, 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def preprocess_uploaded_rgb(
    img_np: np.ndarray, ch_mean: np.ndarray, ch_std: np.ndarray, modality: str
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    pil = Image.fromarray(img_np.astype(np.uint8))
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    pil = pil.resize((66, 66), Image.BILINEAR)
    rgb = np.asarray(pil, dtype=np.uint8)
    raw3 = np.transpose(rgb, (2, 0, 1))
    arr = raw3.astype(np.float32) / 255.0
    if modality == "label_free":
        arr = arr[:2]
        mean = ch_mean[:2].reshape(2, 1, 1)
        std = ch_std[:2].reshape(2, 1, 1)
    else:
        mean = ch_mean[:3].reshape(3, 1, 1)
        std = ch_std[:3].reshape(3, 1, 1)
    tensor = torch.from_numpy((arr - mean) / std).unsqueeze(0).float()
    return tensor, rgb, raw3


class TrainStartRequest(BaseModel):
    exp_name: str = Field(default="BioLab_Custom_Run", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    model_name: Literal["simple_cnn", "bio_cnn", "cbam_cellnet", "resnet18"] = "cbam_cellnet"
    modality: Literal["full", "label_free"] = "full"
    activation: Literal["relu", "gelu", "leaky_relu", "silu"] = "gelu"
    loss_name: Literal["ce", "weighted_ce", "cyclic"] = "cyclic"
    optimizer: Literal["adam", "adamw", "sgd"] = "adamw"
    lr: float = Field(default=0.001, gt=1e-6, le=0.2)
    batch_size: int = Field(default=128, ge=16, le=512)
    epochs: int = Field(default=8, ge=1, le=50)
    augment: bool = True
    balanced_sampling: bool = True


app = FastAPI(title="BBBC048 Living Cell Cycle Workbench API", version="2.1.0")
_cors_origins = [
    o.strip()
    for o in os.getenv(
        "AIPRE_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/meta")
def api_meta():
    packed, device, _ = get_runtime()
    summary_json = OUTPUT_DIR / "summary.json"
    summary = json.loads(summary_json.read_text(encoding="utf-8")) if summary_json.exists() else {}
    summary_csv = OUTPUT_DIR / "summary.csv"
    table_rows = pd.read_csv(summary_csv).to_dict(orient="records") if summary_csv.exists() else []
    counts = [int((packed["labels"] == i).sum()) for i in range(len(PHASE_NAMES))]
    test_counts = [int((packed["labels"][packed["test_idx"]] == i).sum()) for i in range(len(PHASE_NAMES))]

    figures = [
        {"id": "fig8_virtual_staining.png", "title": "M6 纯自然光虚拟荧光染色", "tag": "虚拟染色"},
        {"id": "fig5_optical_ablation_gradcam.png", "title": "不染色逐期召回对比与纯自然光热力图", "tag": "核心突破"},
        {"id": "fig3_confusion_matrices.png", "title": "测试集归一化 7x7 混淆矩阵对比", "tag": "误差结构"},
        {"id": "fig6_cell_cycle_manifold.png", "title": "M6 无染色 512 维细胞周期流形轨迹", "tag": "流形轨迹"},
        {"id": "fig7_uncertainty_ood.png", "title": "全测试集 MC-Dropout 预测熵与 Risk-Coverage", "tag": "质控曲线"},
        {"id": "case_examples_4panel.png", "title": "M6 零染色四组单细胞与 OOD 实测", "tag": "单细胞案例"},
        {"id": "fig4_roc_curves.png", "title": "多分类 One-vs-Rest ROC 曲线对比", "tag": "排序能力"},
        {"id": "fig1_dataset_eda.png", "title": "BBBC048 955:1 分布与七期图谱", "tag": "数据集"},
    ]
    avail_figs = [f for f in figures if (FIG_DIR / f["id"]).exists() or (SHOT_DIR / f["id"]).exists()]

    return {
        "device": str(device),
        "total_cells": int(len(packed["labels"])),
        "split": {
            "train": int(len(packed["train_idx"])),
            "val": int(len(packed["val_idx"])),
            "test": int(len(packed["test_idx"])),
        },
        "phases": [
            {
                "index": i,
                "name": nm,
                "cn": PHASE_CN[nm],
                "color": PHASE_COLORS[i],
                "total": counts[i],
                "test": test_counts[i],
                "biology": PHASE_BIOLOGY_CARDS[nm],
                "group": "interphase" if i < 3 else "mitotic",
            }
            for i, nm in enumerate(PHASE_NAMES)
        ],
        "checkpoints": list_checkpoints(),
        "summary": summary,
        "summary_table": table_rows,
        "figures": avail_figs,
    }


@app.get("/api/samples")
def api_samples():
    packed, _, _ = get_runtime()
    samples = []
    for i, nm in enumerate(PHASE_NAMES):
        npy_path = SAMPLE_DIR / f"sample_{i}_{nm}_3ch.npy"
        if npy_path.exists():
            raw3 = np.load(npy_path)
        else:
            cands = [int(k) for k in packed["test_idx"] if int(packed["labels"][k]) == i]
            raw3 = packed["images"][cands[0]]
        samples.append(
            {
                "id": nm,
                "phase_index": i,
                "name": nm,
                "cn": PHASE_CN[nm],
                "is_ood": False,
                "preview": array_to_png_data_url(compose_display_rgb(raw3, "full"), size=132),
            }
        )
    ood_png = DEMO_DIR / "example_OOD_bubble_artifact.png"
    if ood_png.exists():
        ood_arr = np.asarray(Image.open(ood_png).convert("RGB"))
        samples.append(
            {
                "id": "OOD_Artifact",
                "phase_index": -1,
                "name": "OOD_Artifact",
                "cn": "OOD 失焦/气泡伪影",
                "is_ood": True,
                "preview": array_to_png_data_url(ood_arr, size=132),
            }
        )
    return {"samples": samples}


def _run_infer_sync(
    ckpt: str,
    mc_samples: int,
    entropy_thresh: float,
    sample_id: str | None,
    raw_bytes: bytes | None,
    filename: str | None,
) -> dict[str, Any]:
    packed, device, _ = get_runtime()
    ch_mean, ch_std = packed["ch_mean"], packed["ch_std"]

    with _INFER_LOCK:
        model, payload = get_cached_model(ckpt)
        cfg = payload.get("config", {})
        modality = cfg.get("modality", "full")
        use_tta4 = bool(cfg.get("use_tta4", modality == "label_free" and cfg.get("exp_name", "").startswith("M6")))

        ground_truth: str | None = None
        source_label = "自定义上传图像"

        if raw_bytes is not None:
            im = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            x, base_rgb, raw3 = preprocess_uploaded_rgb(im, ch_mean, ch_std, modality)
            x = x.to(device)
            source_label = filename or "uploaded_cell.png"
        elif sample_id == "OOD_Artifact":
            ood_png = DEMO_DIR / "example_OOD_bubble_artifact.png"
            if not ood_png.exists():
                raise HTTPException(status_code=404, detail="OOD 示例图像不存在")
            im = np.asarray(Image.open(ood_png).convert("RGB"))
            x, base_rgb, raw3 = preprocess_uploaded_rgb(im, ch_mean, ch_std, modality)
            x = x.to(device)
            ground_truth = "OOD 伪影"
            source_label = "example_OOD_bubble_artifact.png"
        elif sample_id in PHASE_NAMES:
            c_idx = PHASE_NAMES.index(sample_id)
            npy_path = SAMPLE_DIR / f"sample_{c_idx}_{sample_id}_3ch.npy"
            if npy_path.exists():
                raw3 = np.load(npy_path)
            else:
                cands = [int(k) for k in packed["test_idx"] if int(packed["labels"][k]) == c_idx]
                raw3 = packed["images"][cands[0]]
            ch_sel = [0, 1] if modality == "label_free" else [0, 1, 2]
            arr = raw3[ch_sel].astype(np.float32) / 255.0
            mean = ch_mean[ch_sel].reshape(-1, 1, 1)
            std = ch_std[ch_sel].reshape(-1, 1, 1)
            x = torch.from_numpy((arr - mean) / std).unsqueeze(0).to(device)
            base_rgb = compose_display_rgb(raw3, modality)
            ground_truth = sample_id
            source_label = f"BBBC048 测试集 · {sample_id}"
        else:
            raise HTTPException(status_code=400, detail="请提供 sample_id 或上传细胞图像")

        t0 = time.perf_counter()
        n_mc = max(4, min(int(mc_samples), 30))
        if use_tta4:
            per_rot = max(1, n_mc // 4)
            p_rot = []
            for k in range(4):
                xk = torch.rot90(x, k, dims=(2, 3)) if k > 0 else x
                pt, _ = model.predict_with_uncertainty(xk, n_samples=per_rot)
                p_rot.append(pt)
            probs_t = torch.stack(p_rot, dim=0).mean(dim=0)
            ent_t = -(probs_t * probs_t.clamp(min=1e-8).log()).sum(dim=-1)
        else:
            probs_t, ent_t = model.predict_with_uncertainty(x, n_samples=n_mc)

        vstain_dec = get_cached_vstain_decoder(ckpt) if modality == "label_free" else None
        virtual_pi_u8: np.ndarray | None = None
        if vstain_dec is not None and hasattr(model, "forward_pyramid"):
            model.eval()
            with torch.no_grad():
                _, pyr = model.forward_pyramid(x)
                ch4_hat = vstain_dec(pyr)[0, 0].clamp(0.0, 1.0).cpu().numpy()
                virtual_pi_u8 = (ch4_hat * 255.0).round().astype(np.uint8)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = probs_t[0].cpu().numpy()
        entropy = float(ent_t[0].item())
        pred_idx = int(probs.argmax())
        pred_name = PHASE_NAMES[pred_idx]
        max_conf = float(probs[pred_idx])

        cam_engine = GradCAM(model, model.get_cam_target_layer())
        try:
            cam_map, _ = cam_engine.generate(x, class_idx=pred_idx)
        finally:
            cam_engine.remove()
        cam_rgb = overlay_cam_on_image(base_rgb, cam_map, alpha=0.50)

    warn_flag = entropy > float(entropy_thresh) or max_conf < 0.60
    if virtual_pi_u8 is not None:
        ch4_view = colorize_channel(virtual_pi_u8, "pi")
    elif modality == "label_free":
        ch4_view = np.zeros((66, 66, 3), dtype=np.uint8)
    else:
        ch4_view = colorize_channel(raw3[2], "pi")

    return {
        "source_label": source_label,
        "ground_truth": ground_truth,
        "modality": modality,
        "virtual_stain": virtual_pi_u8 is not None,
        "use_tta4": use_tta4,
        "ckpt": ckpt,
        "pred_idx": pred_idx,
        "pred_name": pred_name,
        "pred_cn": PHASE_CN[pred_name],
        "max_conf": round(max_conf, 4),
        "entropy": round(entropy, 4),
        "entropy_thresh": float(entropy_thresh),
        "warn_flag": bool(warn_flag),
        "elapsed_ms": round(elapsed_ms, 2),
        "mc_samples": int(mc_samples),
        "biology_card": PHASE_BIOLOGY_CARDS[pred_name],
        "probs": [
            {
                "index": i,
                "name": PHASE_NAMES[i],
                "cn": PHASE_CN[PHASE_NAMES[i]],
                "prob": round(float(probs[i]), 4),
                "color": PHASE_COLORS[i],
            }
            for i in range(len(PHASE_NAMES))
        ],
        "views": {
            "composite": array_to_png_data_url(base_rgb, size=264),
            "gradcam": array_to_png_data_url(cam_rgb, size=264),
            "ch3_bf": array_to_png_data_url(colorize_channel(raw3[0], "bf"), size=264),
            "ch6_df": array_to_png_data_url(colorize_channel(raw3[1], "df"), size=264),
            "ch4_pi": array_to_png_data_url(ch4_view, size=264),
        },
    }


@app.post("/api/infer")
async def api_infer(
    ckpt: str = Form(...),
    mc_samples: int = Form(12),
    entropy_thresh: float = Form(0.95),
    sample_id: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    raw_bytes = await file.read() if file is not None else None
    filename = file.filename if file is not None else None
    return await run_in_threadpool(_run_infer_sync, ckpt, mc_samples, entropy_thresh, sample_id, raw_bytes, filename)


def _run_batch_sync(
    ckpt: str,
    sample_count: int,
    uploaded_items: list[tuple[str, bytes]],
) -> dict[str, Any]:
    packed, device, _ = get_runtime()
    ch_mean, ch_std = packed["ch_mean"], packed["ch_std"]

    with _INFER_LOCK:
        model, payload = get_cached_model(ckpt)
        cfg = payload.get("config", {})
        modality = cfg.get("modality", "full")
        use_tta4 = bool(cfg.get("use_tta4", modality == "label_free" and cfg.get("exp_name", "").startswith("M6")))
        ch_sel = [0, 1] if modality == "label_free" else [0, 1, 2]
        mean = ch_mean[ch_sel].reshape(1, -1, 1, 1)
        std = ch_std[ch_sel].reshape(1, -1, 1, 1)
        model.eval()

        def forward_probs(xb: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                if not use_tta4:
                    return torch.softmax(model(xb), dim=-1).cpu().numpy()
                p_sum = sum(torch.softmax(model(torch.rot90(xb, k, dims=(2, 3)) if k else xb), dim=-1) for k in range(4))
                return (p_sum / 4.0).cpu().numpy()

        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        if uploaded_items:
            for fname, raw_bytes in uploaded_items:
                im = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
                x, _, _ = preprocess_uploaded_rgb(im, ch_mean, ch_std, modality)
                p = forward_probs(x.to(device))[0]
                pred = int(p.argmax())
                rows.append(
                    {
                        "cell_id": fname or "upload",
                        "true_phase": "-",
                        "pred_phase": PHASE_NAMES[pred],
                        "confidence": round(float(p[pred]), 4),
                        "match": None,
                    }
                )
        else:
            test_idx = packed["test_idx"]
            rng = np.random.default_rng()
            n_pick = max(20, min(int(sample_count), len(test_idx)))
            pick = rng.choice(test_idx, size=n_pick, replace=False)
            raw = packed["images"][pick][:, ch_sel].astype(np.float32) / 255.0
            norm = (raw - mean) / std
            preds_all, confs_all = [], []
            for i in range(0, len(norm), 128):
                probs = forward_probs(torch.from_numpy(norm[i : i + 128]).to(device))
                preds_all.append(probs.argmax(axis=-1))
                confs_all.append(probs.max(axis=-1))
            preds = np.concatenate(preds_all)
            confs = np.concatenate(confs_all)
            for idx_i, pr, cf in zip(pick, preds, confs):
                tr_nm = PHASE_NAMES[int(packed["labels"][idx_i])]
                pr_nm = PHASE_NAMES[int(pr)]
                rows.append(
                    {
                        "cell_id": str(int(packed["cell_ids"][idx_i])),
                        "true_phase": tr_nm,
                        "pred_phase": pr_nm,
                        "confidence": round(float(cf), 4),
                        "match": tr_nm == pr_nm,
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 独立请求 token 持久化 CSV 并做公式注入消毒，避免并发覆盖
    token = uuid.uuid4().hex
    safe_rows = [{k: sanitize_csv_cell(v) for k, v in r.items()} for r in rows]
    df_csv = pd.DataFrame(safe_rows)
    csv_path = BATCH_CSV_DIR / f"{token}.csv"
    df_csv.to_csv(csv_path, index=False, encoding="utf-8-sig")
    # 清理最旧的临时 CSV，最多保留最近 20 份
    old_csvs = sorted(BATCH_CSV_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in old_csvs[20:]:
        stale.unlink(missing_ok=True)

    df = pd.DataFrame(rows)
    total = max(len(df), 1)
    counts = [int((df["pred_phase"] == nm).sum()) for nm in PHASE_NAMES]
    g1 = counts[0]
    interphase = sum(counts[:3])
    mitotic = sum(counts[3:])
    prolif_idx = (total - g1) / total * 100.0
    mitotic_idx = mitotic / total * 100.0

    return {
        "total": total,
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput": round(total / max(elapsed_ms / 1000.0, 1e-4), 1),
        "modality": modality,
        "use_tta4": use_tta4,
        "proliferation_index": round(prolif_idx, 2),
        "mitotic_index": round(mitotic_idx, 2),
        "interphase_count": interphase,
        "mitotic_count": mitotic,
        "distribution": [
            {
                "index": i,
                "name": PHASE_NAMES[i],
                "cn": PHASE_CN[PHASE_NAMES[i]],
                "count": counts[i],
                "pct": round(counts[i] / total * 100.0, 2),
                "color": PHASE_COLORS[i],
            }
            for i in range(len(PHASE_NAMES))
        ],
        "records": rows[:40],
        "csv_url": f"/api/batch/csv/{token}",
    }


@app.post("/api/batch")
async def api_batch(
    ckpt: str = Form(...),
    sample_count: int = Form(300),
    files: list[UploadFile] | None = File(None),
):
    uploaded_items: list[tuple[str, bytes]] = []
    if files:
        for f in files:
            uploaded_items.append((f.filename or "upload", await f.read()))
    return await run_in_threadpool(_run_batch_sync, ckpt, sample_count, uploaded_items)


@app.get("/api/batch/csv/{token}")
def api_batch_csv(token: str):
    if not TOKEN_RE.match(token):
        raise HTTPException(status_code=400, detail="非法 CSV 令牌")
    csv_path = BATCH_CSV_DIR / f"{token}.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="批量分析 CSV 已过期或不存在")
    return FileResponse(
        csv_path,
        media_type="text/csv; charset=utf-8",
        filename="bbbc048_virtual_flow_report.csv",
    )


@app.get("/api/train/status")
def api_train_status():
    _, device, ctrl = get_runtime()
    st = ctrl.state
    exp_name = ctrl.active_config.exp_name if ctrl.active_config else ""
    exp_dir = safe_exp_dir(CKPT_DIR, exp_name) if exp_name else None
    saved_ckpts = []
    for cname in ["best.pt", "best_loss.pt", "last.pt", "paused.pt"]:
        p = exp_dir / cname if exp_dir else None
        exists = bool(p and p.exists())
        saved_ckpts.append(
            {
                "name": cname,
                "path": f"outputs/checkpoints/{exp_name}/{cname}" if exp_name else f"outputs/checkpoints/<exp>/{cname}",
                "exists": exists,
                "size_bytes": p.stat().st_size if exists and p else 0,
            }
        )
    return {
        "status": st.status,
        "exp_name": exp_name,
        "current_epoch": st.current_epoch,
        "total_epochs": st.total_epochs,
        "best_score": round(max(st.best_score, 0.0), 4),
        "best_val_loss": None if st.best_val_loss == float("inf") else round(st.best_val_loss, 4),
        "device": str(device),
        "history": st.history,
        "logs": st.logs[-40:],
        "saved_checkpoints": saved_ckpts,
        "checkpoints": list_checkpoints(),
    }


def _make_train_cfg(req: TrainStartRequest) -> TrainConfig:
    return TrainConfig(
        exp_name=req.exp_name.strip(),
        model_name=req.model_name,
        modality=req.modality,
        activation=req.activation,
        loss_name=req.loss_name,
        optimizer=req.optimizer,
        lr=float(req.lr),
        batch_size=int(req.batch_size),
        epochs=int(req.epochs),
        augment=bool(req.augment),
        balanced_sampling=bool(req.balanced_sampling),
        use_cosine_lr=True,
    )


@app.post("/api/train/start")
def api_train_start(req: TrainStartRequest):
    _, _, ctrl = get_runtime()
    msg = ctrl.start(_make_train_cfg(req), resume_from=None)
    return {"message": msg, "state": api_train_status()}


@app.post("/api/train/pause")
def api_train_pause():
    _, _, ctrl = get_runtime()
    msg = ctrl.pause()
    return {"message": msg, "state": api_train_status()}


@app.post("/api/train/resume")
def api_train_resume(req: TrainStartRequest):
    _, _, ctrl = get_runtime()
    msg = ctrl.resume(_make_train_cfg(req))
    return {"message": msg, "state": api_train_status()}


@app.post("/api/train/stop")
def api_train_stop():
    _, _, ctrl = get_runtime()
    msg = ctrl.stop()
    return {"message": msg, "state": api_train_status()}


@app.get("/api/figures/{filename}")
def api_figure(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="非法文件名")
    for base in (FIG_DIR, SHOT_DIR):
        p = resolve_within(base, filename)
        if p.exists() and p.is_file():
            return FileResponse(p)
    raise HTTPException(status_code=404, detail="图像不存在")


# 若已构建 Vue 3 前端 dist/，直接在同源根路径提供完整 Web 应用（严格阻止路径穿越与 /api 误匹配）
if WEB_DIST.exists():
    assets_dir = WEB_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if full_path:
            target = resolve_within(WEB_DIST, full_path)
            if target.exists() and target.is_file():
                return FileResponse(target)
        return FileResponse(WEB_DIST / "index.html")
else:

    @app.get("/")
    def root_hint():
        return JSONResponse(
            {
                "service": "BBBC048 Living Cell Cycle Workbench API",
                "hint": "请先在 web/ 目录执行 pnpm build，或运行 pnpm dev 连接本 API。",
            }
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    get_runtime()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
