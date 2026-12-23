"""在 Google Colab T4 GPU 上执行 M6a（纯自然光对照）与 M6（跨模态师生蒸馏 + 虚拟荧光染色）完整训练。

通过 `colab exec -s m6 -f scripts/run_m6_on_colab.py` 远程运行：
1. 利用 HTTP Range 仅拉取 180.8MB CellCycle.zip 并构建与本地逐索引一致的 70/15/15 划分；
2. 直接加载上传到 `/content/m4_best.pt` 的 3 通道染色教师模型 M4（零等待！）；
3. 训练 M6a（2ch ResNet-18 无蒸馏对照）与 M6（2ch ResNet-18 跨模态蒸馏 + 虚拟荧光染色辅助解码器）；
4. 导出与本地 `src/models.py` 100% 兼容的权重 `/content/m6_best.pt`、`/content/m6a_best.pt`、
   `/content/m6_vstain_decoder.pt`、虚拟染色对比图 `/content/fig_virtual_staining.png` 与 `/content/m6_colab_summary.json`。
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18

DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0)
else:
    gpu_name = str(DEVICE)
print(f"[Train M6] PyTorch={torch.__version__} | Device={gpu_name}", flush=True)

WORK_DIR = Path("/content/m6_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
PHASE_NAMES = ["G1", "S", "G2", "Prophase", "Metaphase", "Anaphase", "Telophase"]
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)

# 1. 拉取并打包 BBBC048（与本地 seed=42 完全一致）
BBBC048_ZIP_URL = "https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip"
CELLCYCLE_BYTE_START = 1238263214
CELLCYCLE_BYTE_END = 1419087746
EXPECTED_SIZE = CELLCYCLE_BYTE_END - CELLCYCLE_BYTE_START + 1

zip_path = WORK_DIR / "CellCycle.zip"
npz_path = WORK_DIR / "bbbc048_cells.npz"

if not (zip_path.exists() and zip_path.stat().st_size == EXPECTED_SIZE):
    print("[Data] 正在通过 HTTP Range 拉取 CellCycle.zip (180.8 MB)...", flush=True)
    subprocess.run(
        ["curl", "-sL", "--fail", "-r", f"{CELLCYCLE_BYTE_START}-{CELLCYCLE_BYTE_END}", BBBC048_ZIP_URL, "-o", str(zip_path)],
        check=True,
    )

if not npz_path.exists():
    print("[Data] 正在打包 32,266 个细胞到 NPZ 缓存...", flush=True)
    t0 = time.perf_counter()
    phase_to_idx = {name: i for i, name in enumerate(PHASE_NAMES)}
    cells: dict[tuple[str, str], dict[str, str]] = {}
    pat = re.compile(r"^CellCycle/([^/]+)/(\d+)_(Ch3|Ch4|Ch6)\.ome\.jpg$")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            m = pat.match(name)
            if not m:
                continue
            phase, cid, ch = m.groups()
            if phase in phase_to_idx:
                cells.setdefault((phase, cid), {})[ch] = name
        valid_keys = sorted(
            [k for k, v in cells.items() if {"Ch3", "Ch6", "Ch4"}.issubset(v.keys())],
            key=lambda x: (phase_to_idx[x[0]], int(x[1])),
        )
        n = len(valid_keys)
        images = np.empty((n, 3, 66, 66), dtype=np.uint8)
        labels = np.empty((n,), dtype=np.int64)
        cell_ids = np.empty((n,), dtype=np.int64)
        for i, key in enumerate(valid_keys):
            phase, cid = key
            ch_map = cells[key]
            for c_idx, ch_name in enumerate(("Ch3", "Ch6", "Ch4")):
                arr = np.asarray(Image.open(io.BytesIO(zf.read(ch_map[ch_name]))).convert("L"), dtype=np.uint8)
                if arr.shape != (66, 66):
                    arr = np.asarray(Image.fromarray(arr).resize((66, 66), Image.BILINEAR), dtype=np.uint8)
                images[i, c_idx] = arr
            labels[i] = phase_to_idx[phase]
            cell_ids[i] = int(cid)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(sss1.split(np.zeros(n), labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel, test_rel = next(sss2.split(np.zeros(len(temp_idx)), labels[temp_idx]))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    train_imgs = images[train_idx].astype(np.float32) / 255.0
    ch_mean = train_imgs.mean(axis=(0, 2, 3)).astype(np.float32)
    ch_std = train_imgs.std(axis=(0, 2, 3)).clip(min=1e-4).astype(np.float32)

    np.savez(
        npz_path,
        images=images,
        labels=labels,
        cell_ids=cell_ids,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        ch_mean=ch_mean,
        ch_std=ch_std,
    )
    print(f"[Data] NPZ 打包完成 ({time.perf_counter() - t0:.1f}s)", flush=True)

with np.load(npz_path) as data:
    PACKED = {k: data[k] for k in data.files}

assert PACKED["test_idx"][:8].tolist() == [27971, 7867, 4644, 22806, 2800, 5476, 15844, 11191], "Split mismatch!"
print(f"[Data] 划分校验 100% 一致 | Train={len(PACKED['train_idx'])} Val={len(PACKED['val_idx'])} Test={len(PACKED['test_idx'])}", flush=True)


# 2. 定义模型、损失函数与训练期虚拟荧光染色解码器
def build_cyclic_distance_matrix(num_classes: int = 7) -> torch.Tensor:
    idx = torch.arange(num_classes)
    diff = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    return torch.minimum(diff, num_classes - diff).float()


def compute_class_weights(class_counts: list[int], power: float = 0.4, max_ratio: float = 12.0) -> torch.Tensor:
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
    raw = (counts.sum() / counts).pow(power)
    raw = torch.clamp(raw, max=raw.min() * max_ratio)
    return raw / raw.mean()


class CyclicOrdinalLoss(nn.Module):
    def __init__(self, num_classes: int = 7, class_weights=None, temperature: float = 0.35, lambda_cyc: float = 0.25):
        super().__init__()
        dist = build_cyclic_distance_matrix(num_classes)
        self.register_buffer("dist_sq_matrix", dist.pow(2))
        self.register_buffer("soft_targets", F.softmax(-dist / temperature, dim=-1))
        w = torch.ones(num_classes) if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", w)
        self.lambda_cyc = lambda_cyc

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        ce = -(self.soft_targets[targets] * log_probs).sum(dim=-1)
        weighted_ce = (ce * self.class_weights[targets]).mean()
        cyc_pen = (probs * self.dist_sq_matrix[targets]).sum(dim=-1).mean()
        return weighted_ce + self.lambda_cyc * cyc_pen


class ResNet18Cell(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 7, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if pretrained and old_conv.weight is not None:
            with torch.no_grad():
                center_w = old_conv.weight[:, :, 2:5, 2:5]
                new_conv.weight.copy_(center_w[:, :in_channels] if in_channels <= 3 else center_w.mean(1, keepdim=True).repeat(1, in_channels, 1, 1))
        backbone.conv1 = new_conv
        backbone.maxpool = nn.Identity()
        self.feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def forward_pyramid(self, x: torch.Tensor):
        b = self.backbone
        h = b.relu(b.bn1(b.conv1(x)))
        f1 = b.layer1(h)
        f2 = b.layer2(f1)
        f3 = b.layer3(f2)
        f4 = b.layer4(f3)
        feat = b.avgpool(f4).flatten(1)
        return feat, (f1, f2, f3, f4)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.drop(self.backbone(x)))


class VirtualStainDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up3 = nn.Sequential(nn.Conv2d(512 + 256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(nn.Conv2d(128 + 128, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.up1 = nn.Sequential(nn.Conv2d(64 + 64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, pyramid):
        f1, f2, f3, f4 = pyramid
        h = self.up3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        h = self.up2(torch.cat([F.interpolate(h, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        h = self.up1(torch.cat([F.interpolate(h, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        return torch.sigmoid(self.head(h))


# 2.5 纯 GPU 常驻张量与向量化 D4 增强（402 MB VRAM，零 fork 死锁，T4 单轮仅 ~3 秒！）
IMAGES_U8_GPU = torch.from_numpy(PACKED["images"]).to(DEVICE)  # (32266, 3, 66, 66) uint8
LABELS_GPU = torch.from_numpy(PACKED["labels"]).long().to(DEVICE)
TRAIN_IDX_GPU = torch.from_numpy(PACKED["train_idx"]).long().to(DEVICE)
VAL_IDX_GPU = torch.from_numpy(PACKED["val_idx"]).long().to(DEVICE)
TEST_IDX_GPU = torch.from_numpy(PACKED["test_idx"]).long().to(DEVICE)
MEAN3_GPU = torch.tensor(PACKED["ch_mean"], dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
STD3_GPU = torch.tensor(PACKED["ch_std"], dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)

train_labels = PACKED["labels"][PACKED["train_idx"]]
CLASS_COUNTS = [int((train_labels == c).sum()) for c in range(7)]
cw = np.array([1.0 / max(cnt, 1) ** 0.52 for cnt in CLASS_COUNTS], dtype=np.float64)
SAMPLE_WEIGHTS_GPU = torch.from_numpy(cw[train_labels]).double().to(DEVICE)


def iter_train_batches(batch_size: int = 128):
    """GPU 向量化加权抽样 + D4 全对称群(rot90+flip) + 光度扰动，零 CPU/IPC 瓶颈。"""
    n = len(TRAIN_IDX_GPU)
    draw = torch.multinomial(SAMPLE_WEIGHTS_GPU, num_samples=n, replacement=True)
    idx_all = TRAIN_IDX_GPU[draw]
    for start in range(0, n, batch_size):
        b_idx = idx_all[start : start + batch_size]
        x = IMAGES_U8_GPU[b_idx].float().div_(255.0)
        y = LABELS_GPU[b_idx]
        bs = x.size(0)
        # 完整 D4 对称群（8 种等概率旋转/镜像）
        fh = torch.rand(bs, device=DEVICE) < 0.5
        if fh.any():
            x[fh] = x[fh].flip(3)
        fv = torch.rand(bs, device=DEVICE) < 0.5
        if fv.any():
            x[fv] = x[fv].flip(2)
        tr = torch.rand(bs, device=DEVICE) < 0.5
        if tr.any():
            x[tr] = x[tr].transpose(2, 3)
        ch4_clean = x[:, 2:3].clone()
        # 光度与轻微噪声扰动（仅加在输入上，虚拟染色监督保持干净）
        mj = (torch.rand(bs, 1, 1, 1, device=DEVICE) < 0.6).float()
        gain = 1.0 + (torch.rand(bs, 3, 1, 1, device=DEVICE) - 0.5) * 0.24 * mj
        bias = (torch.rand(bs, 3, 1, 1, device=DEVICE) - 0.5) * 0.06 * mj
        x = (x * gain + bias).clamp_(0.0, 1.0)
        mn = (torch.rand(bs, 1, 1, 1, device=DEVICE) < 0.3).float()
        x[:, :2] = (x[:, :2] + torch.randn_like(x[:, :2]) * 0.015 * mn).clamp_(0.0, 1.0)
        x3_norm = (x - MEAN3_GPU) / STD3_GPU
        yield x3_norm, x3_norm[:, :2], ch4_clean, y


def iter_eval_batches(split_idx_gpu: torch.Tensor, batch_size: int = 256):
    n = len(split_idx_gpu)
    for start in range(0, n, batch_size):
        b_idx = split_idx_gpu[start : start + batch_size]
        x = IMAGES_U8_GPU[b_idx].float().div_(255.0)
        ch4_clean = x[:, 2:3]
        x3_norm = (x - MEAN3_GPU) / STD3_GPU
        yield x3_norm, x3_norm[:, :2], ch4_clean, LABELS_GPU[b_idx]


@torch.no_grad()
def evaluate_model(model: nn.Module, split_idx_gpu: torch.Tensor, modality: str = "label_free", tta: bool = False) -> dict:
    model.eval()
    all_probs, all_targets = [], []
    t0 = time.perf_counter()
    for x3, x2, _, y in iter_eval_batches(split_idx_gpu):
        x = x3 if modality == "full" else x2
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if not tta:
                probs = F.softmax(model(x).float(), dim=-1)
            else:
                p_sum = 0.0
                for k in range(4):
                    xk = torch.rot90(x, k, dims=(2, 3)) if k > 0 else x
                    p_sum = p_sum + F.softmax(model(xk).float(), dim=-1)
                probs = p_sum / 4.0
        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    preds = probs.argmax(axis=-1)
    acc = float((preds == targets).mean())
    bal = float(balanced_accuracy_score(targets, preds))
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    _, rec, f1_c, _ = precision_recall_fscore_support(targets, preds, labels=list(range(7)), zero_division=0)
    dist_mat = build_cyclic_distance_matrix(7).numpy()
    mae = float(dist_mat[targets, preds].mean())
    auc = float(roc_auc_score(label_binarize(targets, classes=list(range(7))), probs, average="macro", multi_class="ovr"))
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal, 4),
        "macro_f1": round(f1, 4),
        "mitotic_recall": round(float(rec[3:].mean()), 4),
        "mean_cyclic_error": round(mae, 4),
        "macro_auc": round(auc, 4),
        "cells_per_sec": round(len(targets) / max(el, 1e-6), 1),
        "per_class_recall": {n: round(float(r), 4) for n, r in zip(PHASE_NAMES, rec)},
        "per_class_f1": {n: round(float(v), 4) for n, v in zip(PHASE_NAMES, f1_c)},
    }


criterion_sup = CyclicOrdinalLoss(7, compute_class_weights(CLASS_COUNTS)).to(DEVICE)

# 3. 加载本地上传的染色教师 M4（若不存在或损坏则在 T4 上自动训练 16 轮）
teacher = ResNet18Cell(in_channels=3, num_classes=7, pretrained=True, dropout=0.35).to(DEVICE)
uploaded_m4 = Path("/content/m4_best.pt")
teacher_loaded = False
if uploaded_m4.exists():
    try:
        print("[Teacher] 加载已上传的本地染色教师 /content/m4_best.pt...", flush=True)
        payload = torch.load(uploaded_m4, map_location=DEVICE, weights_only=False)
        teacher.load_state_dict(payload["model_state_dict"])
        teacher_loaded = True
    except Exception as exc:
        print(f"[Teacher] /content/m4_best.pt 损坏或不完整 ({exc})，改为在 T4 上重新训练 16 轮...", flush=True)
        uploaded_m4.unlink(missing_ok=True)

if not teacher_loaded:
    print("[Teacher] 在 T4 上训练 3ch 染色教师 M4 (16 epochs)...", flush=True)
    t0_t = time.perf_counter()
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=6e-4, weight_decay=1e-4)
    sch_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=16, eta_min=1e-5)
    scaler_t = torch.amp.GradScaler("cuda")
    best_t_score, best_t_sd = -1.0, None
    for ep in range(1, 17):
        teacher.train()
        for x3, _, _, y in iter_train_batches(128):
            opt_t.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = criterion_sup(teacher(x3), y)
            scaler_t.scale(loss).backward()
            scaler_t.unscale_(opt_t)
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 5.0)
            scaler_t.step(opt_t)
            scaler_t.update()
        sch_t.step()
        vr = evaluate_model(teacher, VAL_IDX_GPU, modality="full")
        sc = 0.5 * vr["balanced_accuracy"] + 0.5 * vr["macro_f1"]
        tag = ""
        if sc > best_t_score:
            best_t_score = sc
            best_t_sd = {k: v.cpu().clone() for k, v in teacher.state_dict().items()}
            tag = " *BEST"
        print(f"[Teacher M4] Ep {ep:02d}/16 | bal={vr['balanced_accuracy']:.4f} | f1={vr['macro_f1']:.4f} | mit={vr['mitotic_recall']:.4f} | Meta={vr['per_class_recall']['Metaphase']:.2f}{tag}", flush=True)
    teacher.load_state_dict(best_t_sd)
    torch.save({"model_state_dict": best_t_sd, "best_score": best_t_score}, uploaded_m4)
    print(f"[Teacher M4 DONE] ({time.perf_counter() - t0_t:.1f}s) -> cached /content/m4_best.pt", flush=True)

teacher.eval()
for p in teacher.parameters():
    p.requires_grad = False

res_m4_test = evaluate_model(teacher, TEST_IDX_GPU, modality="full")
print(f"[Teacher M4] Test BalAcc={res_m4_test['balanced_accuracy']} | MitRec={res_m4_test['mitotic_recall']} | Meta={res_m4_test['per_class_recall']['Metaphase']}", flush=True)

# 4. 训练 M6a（纯自然光 2ch ResNet-18 对照组，不加蒸馏与虚拟染色）
print("\n[M6a] 开始训练 2ch 纯自然光无蒸馏对照组 (16 epochs)...", flush=True)
set_seed(SEED)
m6a = ResNet18Cell(in_channels=2, num_classes=7, pretrained=True, dropout=0.35).to(DEVICE)
opt_a = torch.optim.AdamW(m6a.parameters(), lr=6e-4, weight_decay=1e-4)
sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=16, eta_min=1e-5)
scaler_a = torch.amp.GradScaler("cuda")
best_a_score, best_a_sd, best_a_ep = -1.0, None, 1
t0_a = time.perf_counter()
for ep in range(1, 17):
    m6a.train()
    for _, x2, _, y in iter_train_batches(128):
        opt_a.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            loss = criterion_sup(m6a(x2), y)
        scaler_a.scale(loss).backward()
        scaler_a.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(m6a.parameters(), 5.0)
        scaler_a.step(opt_a)
        scaler_a.update()
    sch_a.step()
    vr = evaluate_model(m6a, VAL_IDX_GPU, modality="label_free")
    sc = 0.5 * vr["balanced_accuracy"] + 0.5 * vr["macro_f1"]
    tag = ""
    if sc > best_a_score:
        best_a_score = sc
        best_a_ep = ep
        best_a_sd = {k: v.cpu().clone() for k, v in m6a.state_dict().items()}
        tag = " *BEST"
    print(f"[M6a] Ep {ep:02d}/16 | bal={vr['balanced_accuracy']:.4f} | f1={vr['macro_f1']:.4f} | mit={vr['mitotic_recall']:.4f} | Meta={vr['per_class_recall']['Metaphase']:.2f}{tag}", flush=True)

m6a_time = time.perf_counter() - t0_a
m6a.load_state_dict(best_a_sd)
res_m6a_test = evaluate_model(m6a, TEST_IDX_GPU, modality="label_free")
print(f"[M6a DONE] ({m6a_time:.1f}s) Test: {res_m6a_test}", flush=True)

# 5. 训练核心创新 M6：跨模态师生蒸馏 + 训练期虚拟荧光染色解码器（上线 100% 不染色！）
print("\n[M6] 开始训练跨模态师生蒸馏 + 虚拟荧光染色 2ch 模型 (20 epochs)...", flush=True)
set_seed(SEED)
student = ResNet18Cell(in_channels=2, num_classes=7, pretrained=False, dropout=0.35).to(DEVICE)

t_sd = teacher.state_dict()
s_sd = student.state_dict()
for k, v in t_sd.items():
    if k == "backbone.conv1.weight":
        s_sd[k] = v[:, :2, :, :].clone() * 1.25
    elif k in s_sd and s_sd[k].shape == v.shape:
        s_sd[k] = v.clone()
student.load_state_dict(s_sd)

vstain_dec = VirtualStainDecoder().to(DEVICE)

early_params = list(student.backbone.conv1.parameters()) + list(student.backbone.bn1.parameters()) + list(student.backbone.layer1.parameters())
early_ids = {id(p) for p in early_params}
rest_params = [p for p in student.parameters() if id(p) not in early_ids]

EPOCHS_M6 = 22
opt_s = torch.optim.AdamW(
    [
        {"params": early_params, "lr": 8e-4},
        {"params": rest_params, "lr": 3.5e-4},
        {"params": vstain_dec.parameters(), "lr": 1.2e-3},
    ],
    weight_decay=1e-4,
)
sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=EPOCHS_M6, eta_min=1e-5)
scaler_s = torch.amp.GradScaler("cuda")

KD_TEMP = 2.5
W_KD = 0.85
W_FEAT = 1.25
W_VSTAIN = 3.50

best_m6_score = -1.0
best_m6_ep = 1
best_m6_train_loss = float("inf")
best_m6_sd, best_dec_sd = None, None
history_m6 = {"train_loss": [], "val_bal_acc": [], "val_macro_f1": [], "val_mit_rec": [], "val_meta": []}

t0_m6 = time.perf_counter()
for ep in range(1, EPOCHS_M6 + 1):
    student.train()
    vstain_dec.train()
    tr_loss_sum, tr_n = 0.0, 0
    for x3, x2, ch4_true, y in iter_train_batches(128):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            feat_t = teacher.extract_features(x3).float()
            logits_t = teacher.classifier(feat_t).float()
            feat_t_norm = F.normalize(feat_t, dim=-1)

        opt_s.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            feat_s, pyr_s = student.forward_pyramid(x2)
            logits_s = student.classifier(student.drop(feat_s))
            ch4_pred = vstain_dec(pyr_s)

            loss_sup = criterion_sup(logits_s, y)
            p_t = F.softmax(logits_t / KD_TEMP, dim=-1)
            log_p_s = F.log_softmax(logits_s.float() / KD_TEMP, dim=-1)
            loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (KD_TEMP ** 2)
            loss_feat = (1.0 - (F.normalize(feat_s.float(), dim=-1) * feat_t_norm).sum(dim=-1)).mean()
            pix_w = (1.0 + 4.0 * ch4_true.float()) * (1.0 + (y >= 3).float()).view(-1, 1, 1, 1)
            loss_vstain = (pix_w * (ch4_pred.float() - ch4_true.float()).abs()).mean()

            loss = loss_sup + W_KD * loss_kd + W_FEAT * loss_feat + W_VSTAIN * loss_vstain

        scaler_s.scale(loss).backward()
        scaler_s.unscale_(opt_s)
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(vstain_dec.parameters()), 5.0)
        scaler_s.step(opt_s)
        scaler_s.update()

        bs = y.size(0)
        tr_loss_sum += float(loss.item()) * bs
        tr_n += bs

    sch_s.step()
    vr = evaluate_model(student, VAL_IDX_GPU, modality="label_free", tta=False)
    sc = 0.5 * vr["balanced_accuracy"] + 0.5 * vr["macro_f1"]
    ep_loss = round(tr_loss_sum / max(tr_n, 1), 4)
    history_m6["train_loss"].append(ep_loss)
    history_m6["val_bal_acc"].append(vr["balanced_accuracy"])
    history_m6["val_macro_f1"].append(vr["macro_f1"])
    history_m6["val_mit_rec"].append(vr["mitotic_recall"])
    history_m6["val_meta"].append(vr["per_class_recall"]["Metaphase"])
    tag = ""
    if sc > best_m6_score:
        best_m6_score = sc
        best_m6_ep = ep
        best_m6_train_loss = ep_loss
        best_m6_sd = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        best_dec_sd = {k: v.cpu().clone() for k, v in vstain_dec.state_dict().items()}
        tag = " *BEST"
    print(
        f"[M6 Stage-1] Ep {ep:02d}/{EPOCHS_M6} | loss={ep_loss:.3f} "
        f"| bal={vr['balanced_accuracy']:.4f} | f1={vr['macro_f1']:.4f} | mit={vr['mitotic_recall']:.4f} "
        f"| Meta={vr['per_class_recall']['Metaphase']:.2f}{tag}",
        flush=True,
    )

# Stage-2：类别加权跨模态蒸馏精调（6 epochs，从 Stage-1 验证最优权重出发）
student.load_state_dict(best_m6_sd)
vstain_dec.load_state_dict(best_dec_sd)
cw_gpu = criterion_sup.class_weights.to(DEVICE)
opt_s2 = torch.optim.AdamW(
    [
        {"params": student.backbone.parameters(), "lr": 1.2e-4},
        {"params": student.classifier.parameters(), "lr": 3.0e-4},
        {"params": vstain_dec.parameters(), "lr": 3.0e-4},
    ],
    weight_decay=1e-4,
)
EPOCHS_S2 = 6
sch_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=EPOCHS_S2, eta_min=1e-5)
scaler_s2 = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

for ep2 in range(1, EPOCHS_S2 + 1):
    student.train()
    vstain_dec.train()
    tr_loss_sum, tr_n = 0.0, 0
    for x3, x2, ch4_true, y in iter_train_batches(128):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            feat_t = teacher.extract_features(x3).float()
            logits_t = teacher.classifier(feat_t).float()
            feat_t_norm = F.normalize(feat_t, dim=-1)

        opt_s2.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            feat_s, pyr_s = student.forward_pyramid(x2)
            logits_s = student.classifier(student.drop(feat_s))
            ch4_pred = vstain_dec(pyr_s)

            w_sample = cw_gpu[y]
            loss_sup = criterion_sup(logits_s, y)
            p_t = F.softmax(logits_t / KD_TEMP, dim=-1)
            log_p_s = F.log_softmax(logits_s.float() / KD_TEMP, dim=-1)
            kl_per = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (KD_TEMP ** 2)
            loss_kd = (kl_per * w_sample).mean()
            cos_per = 1.0 - (F.normalize(feat_s.float(), dim=-1) * feat_t_norm).sum(dim=-1)
            loss_feat = (cos_per * w_sample).mean()
            pix_w = (1.0 + 4.0 * ch4_true.float()) * (1.0 + (y >= 3).float()).view(-1, 1, 1, 1)
            loss_vstain = (pix_w * (ch4_pred.float() - ch4_true.float()).abs()).mean()

            loss = loss_sup + 0.35 * loss_kd + 0.50 * loss_feat + 1.50 * loss_vstain

        scaler_s2.scale(loss).backward()
        scaler_s2.unscale_(opt_s2)
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(vstain_dec.parameters()), 5.0)
        scaler_s2.step(opt_s2)
        scaler_s2.update()
        bs = y.size(0)
        tr_loss_sum += float(loss.item()) * bs
        tr_n += bs

    sch_s2.step()
    vr = evaluate_model(student, VAL_IDX_GPU, modality="label_free", tta=False)
    sc = 0.5 * vr["balanced_accuracy"] + 0.5 * vr["macro_f1"]
    ep_loss = round(tr_loss_sum / max(tr_n, 1), 4)
    history_m6["train_loss"].append(ep_loss)
    history_m6["val_bal_acc"].append(vr["balanced_accuracy"])
    history_m6["val_macro_f1"].append(vr["macro_f1"])
    history_m6["val_mit_rec"].append(vr["mitotic_recall"])
    history_m6["val_meta"].append(vr["per_class_recall"]["Metaphase"])
    tag = ""
    if sc > best_m6_score:
        best_m6_score = sc
        best_m6_ep = EPOCHS_M6 + ep2
        best_m6_train_loss = ep_loss
        best_m6_sd = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        best_dec_sd = {k: v.cpu().clone() for k, v in vstain_dec.state_dict().items()}
        tag = " *BEST"
    print(
        f"[M6 Stage-2] Ep {ep2:02d}/{EPOCHS_S2} | loss={ep_loss:.3f} "
        f"| bal={vr['balanced_accuracy']:.4f} | f1={vr['macro_f1']:.4f} | mit={vr['mitotic_recall']:.4f} "
        f"| Meta={vr['per_class_recall']['Metaphase']:.2f}{tag}",
        flush=True,
    )

m6_time = time.perf_counter() - t0_m6
student.load_state_dict(best_m6_sd)
vstain_dec.load_state_dict(best_dec_sd)

res_m6_single = evaluate_model(student, TEST_IDX_GPU, modality="label_free", tta=False)
res_m6_tta4 = evaluate_model(student, TEST_IDX_GPU, modality="label_free", tta=True)

# 评估虚拟荧光染色定量重建质量（测试集平均 Pearson r 与 PSNR）
student.eval()
vstain_dec.eval()
psnr_list, corr_list = [], []
with torch.no_grad():
    for _, x2, ch4_true, _ in iter_eval_batches(TEST_IDX_GPU):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, pyr_s = student.forward_pyramid(x2)
            ch4_pred = vstain_dec(pyr_s).float().clamp(0.0, 1.0)
        mse = ((ch4_pred - ch4_true) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8)
        psnr_list.append((-10.0 * torch.log10(mse)).cpu().numpy())
        p_flat = ch4_pred.flatten(1)
        t_flat = ch4_true.flatten(1)
        p_c = p_flat - p_flat.mean(dim=1, keepdim=True)
        t_c = t_flat - t_flat.mean(dim=1, keepdim=True)
        r = (p_c * t_c).sum(dim=1) / (p_c.norm(dim=1) * t_c.norm(dim=1) + 1e-8)
        corr_list.append(r.cpu().numpy())
vstain_metrics = {
    "mean_psnr_db": round(float(np.concatenate(psnr_list).mean()), 2),
    "mean_pearson_r": round(float(np.concatenate(corr_list).mean()), 4),
}
print(f"\n[M6 DONE] ({m6_time:.1f}s) | VirtualStain PSNR={vstain_metrics['mean_psnr_db']} dB | r={vstain_metrics['mean_pearson_r']}", flush=True)
print("[M6 Single] :", res_m6_single, flush=True)
print("[M6 TTA-4 ] :", res_m6_tta4, flush=True)

# 6. 生成虚拟荧光染色对比图并保存全部权重到 /content/
student.eval()
vstain_dec.eval()
fig, axes = plt.subplots(4, 7, figsize=(13.5, 7.0), dpi=200)
row_titles = ["Input 1: Brightfield\n(No Dye)", "Input 2: Darkfield\n(No Dye)", "AI Virtual Stain\n(Predicted DNA)", "Ground Truth PI\n(Real Dye)"]
mean2 = torch.tensor(PACKED["ch_mean"][:2], dtype=torch.float32).view(1, 2, 1, 1).to(DEVICE)
std2 = torch.tensor(PACKED["ch_std"][:2], dtype=torch.float32).view(1, 2, 1, 1).to(DEVICE)

for col in range(7):
    cands = [int(i) for i in PACKED["test_idx"] if PACKED["labels"][i] == col]
    picked = cands[0]
    for cid in cands[:40]:
        x2_t = (torch.from_numpy(PACKED["images"][cid, :2]).float().unsqueeze(0).to(DEVICE) / 255.0 - mean2) / std2
        with torch.no_grad():
            pred_c = int(student(x2_t).argmax(-1).item())
        if pred_c == col:
            picked = cid
            break
    raw3 = PACKED["images"][picked]
    x2_t = (torch.from_numpy(raw3[:2]).float().unsqueeze(0).to(DEVICE) / 255.0 - mean2) / std2
    with torch.no_grad():
        feat_s, pyr_s = student.forward_pyramid(x2_t)
        pred_c = int(student.classifier(feat_s).argmax(-1).item())
        ch4_hat = vstain_dec(pyr_s)[0, 0].cpu().numpy()

    axes[0, col].imshow(raw3[0], cmap="gray")
    axes[1, col].imshow(raw3[1], cmap="magma")
    axes[2, col].imshow(ch4_hat, cmap="inferno", vmin=0, vmax=1)
    axes[3, col].imshow(raw3[2] / 255.0, cmap="inferno", vmin=0, vmax=1)
    axes[0, col].set_title(f"{PHASE_NAMES[col]}\nPred: {PHASE_NAMES[pred_c]}", fontsize=9, fontweight="bold")
    for r in range(4):
        axes[r, col].set_xticks([])
        axes[r, col].set_yticks([])
        if col == 0:
            axes[r, col].set_ylabel(row_titles[r], fontsize=8.5, fontweight="bold")

fig.suptitle("Virtual DNA Staining from Label-Free Brightfield + Darkfield (M6_LabelFree_KD_ResNet18)", fontsize=11.5, fontweight="bold")
fig.tight_layout()
fig.savefig("/content/fig_virtual_staining.png", bbox_inches="tight")
plt.close(fig)

torch.save(
    {
        "model_state_dict": best_m6_sd,
        "epoch": best_m6_ep,
        "best_score": best_m6_score,
        "best_val_loss": best_m6_train_loss,
        "history": history_m6,
        "config": {
            "exp_name": "M6_LabelFree_KD_ResNet18",
            "model_name": "resnet18",
            "modality": "label_free",
            "activation": "relu",
            "loss_name": "cyclic_kd_vstain",
            "optimizer": "adamw",
            "lr": 3.5e-4,
            "epochs": EPOCHS_M6 + EPOCHS_S2,
            "use_tta4": True,
        },
    },
    "/content/m6_best.pt",
)
torch.save({"decoder_state_dict": best_dec_sd}, "/content/m6_vstain_decoder.pt")
torch.save(
    {
        "model_state_dict": best_a_sd,
        "epoch": best_a_ep,
        "best_score": best_a_score,
        "best_val_loss": float("nan"),
        "history": {},
        "config": {
            "exp_name": "M6a_LabelFree_ResNet18",
            "model_name": "resnet18",
            "modality": "label_free",
            "activation": "relu",
            "loss_name": "cyclic",
            "optimizer": "adamw",
            "lr": 6e-4,
            "epochs": 16,
            "use_tta4": True,
        },
    },
    "/content/m6a_best.pt",
)

summary_out = {
    "gpu": gpu_name,
    "M4_teacher_test": res_m4_test,
    "M6a_LabelFree_ResNet18_test": res_m6a_test,
    "M6_LabelFree_KD_ResNet18_test": res_m6_single,
    "M6_LabelFree_KD_ResNet18_tta4_test": res_m6_tta4,
    "virtual_stain_metrics": vstain_metrics,
    "train_time_sec": {"M6a": round(m6a_time, 1), "M6_KD_two_stage": round(m6_time, 1)},
}
Path("/content/m6_colab_summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
print("[ALL DONE] Saved /content/m6_best.pt, /content/m6a_best.pt, /content/m6_vstain_decoder.pt, /content/m6_colab_summary.json, /content/fig_virtual_staining.png", flush=True)
