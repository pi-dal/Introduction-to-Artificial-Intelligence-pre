"""BBBC048 数据下载、高速 NPZ 打包、防泄露分层划分与无标记/全通道 PyTorch Dataset。"""

from __future__ import annotations

import io
import os
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import (
    BBBC048_GT_URL,
    BBBC048_ZIP_URL,
    CELLCYCLE_BYTE_END,
    CELLCYCLE_BYTE_START,
    DATA_DIR,
    FULL_CHANNEL_INDICES,
    LABEL_FREE_INDICES,
    PHASE_NAMES,
)


def download_bbbc048_cellcycle(data_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """利用 HTTP Range 直接下载 BBBC048 内部的 180.8MB CellCycle.zip 及标签表。

    相比下载 1.5GB 完整压缩包（其中 902MB 为无关 scRNA.tar.gz），节省 88% 流量与时间。
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "CellCycle.zip"
    gt_path = data_dir / "Ground_truth.lst"
    expected_size = CELLCYCLE_BYTE_END - CELLCYCLE_BYTE_START + 1

    if not (zip_path.exists() and zip_path.stat().st_size == expected_size):
        print(f"[Data] 正在通过 HTTP Range 拉取 CellCycle.zip ({expected_size / 1e6:.1f} MB)...")
        tmp_zip = data_dir / "CellCycle.zip.part"
        cmd = [
            "curl",
            "-L",
            "--fail",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-r",
            f"{CELLCYCLE_BYTE_START}-{CELLCYCLE_BYTE_END}",
            BBBC048_ZIP_URL,
            "-o",
            str(tmp_zip),
        ]
        subprocess.run(cmd, check=True)
        # 校验 ZIP 完整性后再原子替换，避免半截损坏文件
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            assert len(zf.namelist()) > 100000, "CellCycle.zip 校验失败"
        os.replace(tmp_zip, zip_path)
        print(f"[Data] 下载完成：{zip_path}")

    if not gt_path.exists() or gt_path.stat().st_size < 10000:
        tmp_gt = data_dir / "Ground_truth.lst.part"
        subprocess.run(
            ["curl", "-sL", "--fail", "--connect-timeout", "15", "--retry", "3", BBBC048_GT_URL, "-o", str(tmp_gt)],
            check=True,
        )
        os.replace(tmp_gt, gt_path)

    return zip_path, gt_path


def build_or_load_npz(
    data_dir: Path = DATA_DIR,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Path:
    """将 CellCycle.zip 中 32,266 个细胞的 3 个光学通道打包为高速缓存 bbbc048_cells.npz。

    通道顺序统一为：
    - channel 0: Ch3 明场 (Brightfield, 无标记)
    - channel 1: Ch6 暗场 (Darkfield/SSC, 无标记)
    - channel 2: Ch4 核荧光 (PI DNA)

    同时生成严格按细胞 ID 分层的 Train(70%) / Val(15%) / Test(15%) 划分索引，杜绝同细胞通道泄露。
    """
    data_dir = Path(data_dir)
    npz_path = data_dir / "bbbc048_cells.npz"
    if npz_path.exists() and not force_rebuild:
        return npz_path

    zip_path, _ = download_bbbc048_cellcycle(data_dir)
    phase_to_idx = {name: i for i, name in enumerate(PHASE_NAMES)}

    print("[Data] 正在解析并打包 32,266 个细胞的 3 通道显微图到 NPZ 缓存（一次性耗时约 15-25s）...")
    # 先收集每个 (phase, cell_id) 对应的三通道路径
    cells: dict[tuple[str, str], dict[str, str]] = {}
    pat = re.compile(r"^CellCycle/([^/]+)/(\d+)_(Ch3|Ch4|Ch6)\.ome\.jpg$")

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            m = pat.match(name)
            if not m:
                continue
            phase, cid, ch = m.groups()
            if phase not in phase_to_idx:
                continue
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
            # 固定通道顺序：[0=Ch3 Brightfield, 1=Ch6 Darkfield, 2=Ch4 PI Fluorescence]
            for c_idx, ch_name in enumerate(("Ch3", "Ch6", "Ch4")):
                raw = zf.read(ch_map[ch_name])
                arr = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)
                if arr.shape != (66, 66):
                    arr = np.asarray(
                        Image.fromarray(arr).resize((66, 66), Image.BILINEAR), dtype=np.uint8
                    )
                images[i, c_idx] = arr
            labels[i] = phase_to_idx[phase]
            cell_ids[i] = int(cid)

    # 严格按细胞分层划分：Train 70% / Val 15% / Test 15%
    # 对极稀有类 Anaphase(15) 亦可得到约 10 / 2 / 3 或 9 / 3 / 3，确保三集均有样本
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(np.zeros(n), labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(temp_idx)), labels[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    # 计算训练集各通道均值与标准差（用于标准化）
    train_imgs = images[train_idx].astype(np.float32) / 255.0
    ch_mean = train_imgs.mean(axis=(0, 2, 3))
    ch_std = train_imgs.std(axis=(0, 2, 3)).clip(min=1e-4)

    np.savez(
        npz_path,
        images=images,
        labels=labels,
        cell_ids=cell_ids,
        train_idx=train_idx.astype(np.int64),
        val_idx=val_idx.astype(np.int64),
        test_idx=test_idx.astype(np.int64),
        ch_mean=ch_mean.astype(np.float32),
        ch_std=ch_std.astype(np.float32),
    )
    print(
        f"[Data] 打包完成：{npz_path} | 总细胞={n}, "
        f"Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}"
    )
    return npz_path


def load_packed_dataset(data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """将 bbbc048_cells.npz 一次性载入内存字典（约 0.4 秒）。"""
    npz_path = build_or_load_npz(data_dir)
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}


def compose_display_rgb(img_3ch: np.ndarray, modality: str = "full") -> np.ndarray:
    """将 [3, H, W] uint8 (Ch3明场, Ch6暗场, Ch4核荧光) 合成为直观的伪彩色 RGB 图 [H, W, 3]。"""
    bf = img_3ch[0].astype(np.float32)
    df = img_3ch[1].astype(np.float32)
    pi = img_3ch[2].astype(np.float32) if img_3ch.shape[0] >= 3 else np.zeros_like(bf)

    if modality == "label_free":
        # 无标记伪彩：明场灰底 + 暗场青色高亮散射颗粒
        r = bf * 0.85
        g = np.clip(bf * 0.85 + df * 0.45, 0, 255)
        b = np.clip(bf * 0.85 + df * 0.65, 0, 255)
    else:
        # 全通道伪彩：明场底图 + 暗场青色 + PI 核荧光品红/高亮绿红融合
        r = np.clip(bf * 0.60 + pi * 0.85, 0, 255)
        g = np.clip(bf * 0.60 + df * 0.50 + pi * 0.15, 0, 255)
        b = np.clip(bf * 0.60 + df * 0.55 + pi * 0.65, 0, 255)

    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


class CellCycleDataset(Dataset):
    """BBBC048 流式显微细胞周期数据集（支持全通道 3ch 与无标记 2ch 光学消融）。"""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        ch_mean: np.ndarray,
        ch_std: np.ndarray,
        modality: str = "full",
        augment: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = indices
        self.modality = modality
        self.augment = augment

        ch_sel = FULL_CHANNEL_INDICES if modality == "full" else LABEL_FREE_INDICES
        self.ch_sel = ch_sel
        self.mean = torch.tensor(ch_mean[ch_sel], dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(ch_std[ch_sel], dtype=torch.float32).view(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = int(self.indices[idx])
        img_np = self.images[real_idx][self.ch_sel]  # [C, 66, 66] uint8
        x = torch.from_numpy(img_np.copy()).float() / 255.0

        if self.augment:
            # 流式细胞在液流中具有天然 360° 旋转与镜像对称不变性
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                x = torch.rot90(x, k, dims=(1, 2))
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=(2,))
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=(1,))
            # 模拟流式成像仪轻微曝光与背景漂移（±12% 增益与微小加性噪声）
            if torch.rand(1).item() < 0.6:
                gain = 1.0 + (torch.rand(x.shape[0], 1, 1) - 0.5) * 0.24
                bias = (torch.rand(x.shape[0], 1, 1) - 0.5) * 0.06
                x = (x * gain + bias).clamp(0.0, 1.0)
            if torch.rand(1).item() < 0.3:
                x = (x + torch.randn_like(x) * 0.015).clamp(0.0, 1.0)

        x = (x - self.mean) / self.std
        y = torch.tensor(int(self.labels[real_idx]), dtype=torch.long)
        return x, y


def make_dataloaders(
    packed: dict[str, np.ndarray],
    modality: str = "full",
    batch_size: int = 128,
    augment: bool = True,
    balanced_sampling: bool = False,
    sampler_power: float = 0.5,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, list[int]]:
    """构造 Train / Val / Test DataLoader 及训练集各类别计数。"""
    images = packed["images"]
    labels = packed["labels"]
    train_idx = packed["train_idx"]
    val_idx = packed["val_idx"]
    test_idx = packed["test_idx"]
    ch_mean = packed["ch_mean"]
    ch_std = packed["ch_std"]

    train_ds = CellCycleDataset(
        images, labels, train_idx, ch_mean, ch_std, modality=modality, augment=augment
    )
    val_ds = CellCycleDataset(
        images, labels, val_idx, ch_mean, ch_std, modality=modality, augment=False
    )
    test_ds = CellCycleDataset(
        images, labels, test_idx, ch_mean, ch_std, modality=modality, augment=False
    )

    train_labels = labels[train_idx]
    class_counts = [int((train_labels == c).sum()) for c in range(len(PHASE_NAMES))]

    if balanced_sampling:
        # 温和过采样（1 / n_c^0.5）：显著提升有丝分裂 4 期曝光率，同时避免 Anaphase 过度重复过拟合
        cw = np.array([1.0 / max(cnt, 1) ** sampler_power for cnt in class_counts], dtype=np.float64)
        sample_weights = cw[train_labels]
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights),
            num_samples=len(train_labels),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, class_counts
