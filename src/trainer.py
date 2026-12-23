"""模型训练引擎与线程安全训练状态机：支持从头训练、暂停自动保存、继续训练、停止及三类 Checkpoint。"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score

from .config import CKPT_DIR, PHASE_NAMES
from .data import make_dataloaders
from .losses import build_criterion
from .models import BaseCellModel, build_model

EXP_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def safe_exp_dir(base_dir: Path | str, exp_name: str) -> Path:
    """校验实验名称并限制目录在 base_dir 之下，杜绝路径穿越。"""
    cleaned = exp_name.strip()
    if not EXP_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid exp_name (must match ^[A-Za-z0-9_-]{{1,64}}$): {exp_name!r}")
    base = Path(base_dir).resolve()
    target = (base / cleaned).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError(f"Unsafe experiment directory: {target}")
    return target


def _to_plain_builtins(obj):
    """递归将 numpy 标量/数组转为纯 Python 内置类型，确保 torch.load(weights_only=True) 安全加载。"""
    if isinstance(obj, dict):
        return {k: _to_plain_builtins(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_builtins(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def get_best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, opt_name: str, lr: float, weight_decay: float = 1e-4) -> torch.optim.Optimizer:
    key = opt_name.lower()
    if key == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if key == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if key == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


@dataclass
class TrainConfig:
    exp_name: str = "M2_BioCNN_Cyclic"
    model_name: str = "bio_cnn"
    modality: str = "full"  # "full" (3ch) or "label_free" (2ch)
    activation: str = "relu"
    loss_name: str = "cyclic"
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    epochs: int = 16
    augment: bool = True
    balanced_sampling: bool = True
    use_cosine_lr: bool = True
    pretrained: bool = True
    seed: int = 42
    ckpt_dir: str = str(CKPT_DIR)


@dataclass
class TrainState:
    status: str = "idle"  # idle / running / paused / stopped / finished
    current_epoch: int = 0
    total_epochs: int = 0
    best_val_loss: float = float("inf")
    best_score: float = -1.0
    history: dict[str, list[float]] = field(
        default_factory=lambda: {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_bal_acc": [],
            "val_macro_f1": [],
            "epoch_time": [],
        }
    )
    logs: list[str] = field(default_factory=list)


def evaluate_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / max(total_n, 1), acc, bal_acc, macro_f1


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
    best_score: float,
    history: dict[str, list[float]],
    config: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss),
            "best_score": float(best_score),
            "history": _to_plain_builtins(history),
            "config": _to_plain_builtins(config.__dict__),
        },
        path,
    )


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device | None = None) -> tuple[BaseCellModel, dict]:
    device = device or get_best_device()
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    in_ch = 3 if cfg.get("modality", "full") == "full" else 2
    model = build_model(
        model_name=cfg["model_name"],
        in_channels=in_ch,
        num_classes=len(PHASE_NAMES),
        activation=cfg.get("activation", "relu"),
        pretrained=False,
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


class TrainingController:
    """线程安全的训练控制器：支撑 Gradio 界面的 开始 / 暂停 / 继续 / 停止 与三类自动断点保存。"""

    def __init__(self, packed_data: dict[str, np.ndarray]) -> None:
        self.packed = packed_data
        self.device = get_best_device()
        self.state = TrainState()
        self._lock = threading.Lock()
        self._pause_flag = threading.Event()
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self.active_config: TrainConfig | None = None

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _log(self, msg: str) -> None:
        with self._lock:
            self.state.logs.append(msg)
            if len(self.state.logs) > 80:
                self.state.logs = self.state.logs[-80:]

    def start(self, config: TrainConfig, resume_from: Path | None = None) -> str:
        safe_exp_dir(config.ckpt_dir, config.exp_name)
        with self._lock:
            if self.is_running():
                return "训练任务正在运行中，请先暂停或停止当前任务。"
            self._pause_flag.clear()
            self._stop_flag.clear()
            self.active_config = config
            self.state.status = "running"
            self._thread = threading.Thread(
                target=self._run_loop_safe, args=(config, resume_from), daemon=True
            )
            self._thread.start()
        return f"已启动训练：{config.exp_name}（设备：{self.device}）"

    def pause(self) -> str:
        if not self.is_running():
            return "当前没有运行中的训练任务。"
        self._pause_flag.set()
        return "已发出暂停信号，将在当前 epoch 结束后自动保存 paused.pt 断点..."

    def stop(self) -> str:
        if not self.is_running():
            with self._lock:
                self.state.status = "stopped"
            return "当前训练已处于停止状态。"
        self._stop_flag.set()
        return "已发出停止信号，正在安全终止并保存最新断点..."

    def resume(self, config: TrainConfig) -> str:
        exp_dir = safe_exp_dir(config.ckpt_dir, config.exp_name)
        paused_ckpt = exp_dir / "paused.pt"
        last_ckpt = exp_dir / "last.pt"
        target = paused_ckpt if paused_ckpt.exists() else (last_ckpt if last_ckpt.exists() else None)
        if target is None:
            return f"未找到 {config.exp_name} 的历史断点（paused.pt / last.pt），请先点击「从头开始训练」。"
        return self.start(config, resume_from=target)

    def _run_loop_safe(self, config: TrainConfig, resume_from: Path | None) -> None:
        try:
            self._run_loop(config, resume_from)
        except Exception as exc:
            with self._lock:
                self.state.status = "error"
            self._log(f"[Error] 训练异常中止：{type(exc).__name__}: {exc}")

    def _run_loop(self, config: TrainConfig, resume_from: Path | None) -> None:
        set_seed(config.seed)
        in_ch = 3 if config.modality == "full" else 2
        train_loader, val_loader, _, class_counts = make_dataloaders(
            self.packed,
            modality=config.modality,
            batch_size=config.batch_size,
            augment=config.augment,
            balanced_sampling=config.balanced_sampling,
        )
        model = build_model(
            model_name=config.model_name,
            in_channels=in_ch,
            num_classes=len(PHASE_NAMES),
            activation=config.activation,
            pretrained=config.pretrained,
        ).to(self.device)
        criterion = build_criterion(config.loss_name, class_counts, len(PHASE_NAMES), self.device)
        optimizer = build_optimizer(model, config.optimizer, config.lr, config.weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
            if config.use_cosine_lr
            else None
        )

        exp_dir = safe_exp_dir(config.ckpt_dir, config.exp_name)
        exp_dir.mkdir(parents=True, exist_ok=True)

        start_epoch = 0
        best_val_loss = float("inf")
        best_score = -1.0
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_bal_acc": [],
            "val_macro_f1": [],
            "epoch_time": [],
        }

        if resume_from is not None and resume_from.exists():
            payload = torch.load(resume_from, map_location=self.device, weights_only=True)
            model.load_state_dict(payload["model_state_dict"])
            optimizer.load_state_dict(payload["optimizer_state_dict"])
            if scheduler is not None and payload.get("scheduler_state_dict"):
                scheduler.load_state_dict(payload["scheduler_state_dict"])
            start_epoch = int(payload["epoch"])
            best_val_loss = float(payload.get("best_val_loss", float("inf")))
            best_score = float(payload.get("best_score", -1.0))
            history = payload.get("history", history)
            self._log(f"[Resume] 从 {resume_from.name} 恢复至 Epoch {start_epoch} 继续训练")
        else:
            self._log(
                f"[Start] {config.exp_name} | model={config.model_name} | modality={config.modality} "
                f"| loss={config.loss_name} | opt={config.optimizer}(lr={config.lr}) | device={self.device}"
            )

        with self._lock:
            self.state.status = "running"
            self.state.current_epoch = start_epoch
            self.state.total_epochs = config.epochs
            self.state.best_val_loss = best_val_loss
            self.state.best_score = best_score
            self.state.history = history

        for epoch in range(start_epoch + 1, config.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tr_loss_sum = 0.0
            tr_correct = 0
            tr_total = 0

            for x, y in train_loader:
                if self._stop_flag.is_set():
                    break
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                bs = y.size(0)
                tr_loss_sum += float(loss.item()) * bs
                tr_correct += int((logits.argmax(dim=-1) == y).sum().item())
                tr_total += bs

            if self._stop_flag.is_set():
                save_checkpoint(
                    exp_dir / "last.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch - 1,
                    best_val_loss,
                    best_score,
                    history,
                    config,
                )
                with self._lock:
                    self.state.status = "stopped"
                self._log(f"[Stop] 训练已在 Epoch {epoch} 中断并保存 last.pt")
                return

            if scheduler is not None:
                scheduler.step()

            train_loss = tr_loss_sum / max(tr_total, 1)
            train_acc = tr_correct / max(tr_total, 1)
            val_loss, val_acc, val_bal_acc, val_macro_f1 = evaluate_epoch(
                model, val_loader, criterion, self.device
            )
            elapsed = time.perf_counter() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_bal_acc"].append(val_bal_acc)
            history["val_macro_f1"].append(val_macro_f1)
            history["epoch_time"].append(elapsed)

            # 1. 每轮保存最新断点 last.pt
            save_checkpoint(
                exp_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                best_score,
                history,
                config,
            )

            # 2. 误差最小 / 综合指标最优保存 best.pt
            score = 0.5 * val_bal_acc + 0.5 * val_macro_f1
            is_best = score > best_score or (abs(score - best_score) < 1e-6 and val_loss < best_val_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    exp_dir / "best_loss.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_val_loss,
                    best_score,
                    history,
                    config,
                )
            if is_best:
                best_score = score
                save_checkpoint(
                    exp_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_val_loss,
                    best_score,
                    history,
                    config,
                )

            with self._lock:
                self.state.current_epoch = epoch
                self.state.best_val_loss = best_val_loss
                self.state.best_score = best_score
                self.state.history = history

            tag = " ★BEST" if is_best else ""
            self._log(
                f"Epoch {epoch:02d}/{config.epochs:02d} ({elapsed:.1f}s) | "
                f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} bal_acc={val_bal_acc:.4f} macro_f1={val_macro_f1:.4f}{tag}"
            )

            # 3. 暂停时自动保存 paused.pt
            if self._pause_flag.is_set():
                save_checkpoint(
                    exp_dir / "paused.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_val_loss,
                    best_score,
                    history,
                    config,
                )
                with self._lock:
                    self.state.status = "paused"
                self._log(f"[Pause] 已在 Epoch {epoch} 暂停并自动保存 paused.pt，可随时继续训练")
                return

        with self._lock:
            self.state.status = "finished"
        self._log(f"[Done] {config.exp_name} 训练完成！最佳综合分={best_score:.4f}，最小验证误差={best_val_loss:.4f}")


def train_experiment_sync(
    packed: dict[str, np.ndarray],
    config: TrainConfig,
    verbose: bool = True,
) -> dict:
    """同步执行单个实验并返回历史与最佳断点路径（用于批跑脚本与 Notebook）。"""
    ctrl = TrainingController(packed)
    ctrl._run_loop(config, resume_from=None)
    if verbose:
        for line in ctrl.state.logs:
            print(line)
    exp_dir = Path(config.ckpt_dir) / config.exp_name
    return {
        "exp_name": config.exp_name,
        "best_ckpt": str(exp_dir / "best.pt"),
        "best_loss_ckpt": str(exp_dir / "best_loss.pt"),
        "last_ckpt": str(exp_dir / "last.pt"),
        "history": ctrl.state.history,
        "config": config.__dict__,
    }
