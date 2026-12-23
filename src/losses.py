"""损失函数模块：标准交叉熵 vs 生物学循环序数损失 (Cyclic Ordinal Loss)。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_cyclic_distance_matrix(num_classes: int = 7) -> torch.Tensor:
    """构建闭环细胞周期距离矩阵 D[i, j] = min(|i-j|, C-|i-j|)。

    细胞周期按 G1(0)->S(1)->G2(2)->Pro(3)->Meta(4)->Ana(5)->Telo(6)->G1(0) 构成闭环。
    """
    idx = torch.arange(num_classes)
    diff = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    return torch.minimum(diff, num_classes - diff).float()


def compute_class_weights(
    class_counts: list[int] | torch.Tensor,
    power: float = 0.4,
    max_ratio: float = 12.0,
) -> torch.Tensor:
    """针对 955:1 极端生物长尾计算温和逆幂次类别权重，避免极小类梯度爆炸。

    w_c ∝ (N / n_c)^power，限制最大/最小权重比 <= max_ratio 并归一化到均值 1。
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
    raw = (counts.sum() / counts).pow(power)
    raw = torch.clamp(raw, max=raw.min() * max_ratio)
    return raw / raw.mean()


class CyclicOrdinalLoss(nn.Module):
    """融合长尾类别加权、循环软标签与闭环期望距离惩罚的细胞周期专用损失。

    L = w_y * KL_CE(q_cyclic(y), p) + lambda_cyc * E_{k~p}[d_cyc(y, k)^2]
    """

    def __init__(
        self,
        num_classes: int = 7,
        class_weights: torch.Tensor | None = None,
        temperature: float = 0.35,
        lambda_cyc: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.lambda_cyc = lambda_cyc

        dist = build_cyclic_distance_matrix(num_classes)
        self.register_buffer("dist_matrix", dist)
        self.register_buffer("dist_sq_matrix", dist.pow(2))

        # 闭环平滑软目标分布 q_y(k) = softmax(-d_cyc(y, k) / tau)
        soft_targets = F.softmax(-dist / temperature, dim=-1)
        self.register_buffer("soft_targets", soft_targets)

        if class_weights is None:
            weights = torch.ones(num_classes, dtype=torch.float32)
        else:
            weights = torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # 1. 加权循环软交叉熵
        soft_y = self.soft_targets[targets]  # [B, C]
        sample_w = self.class_weights[targets]  # [B]
        ce_per_sample = -(soft_y * log_probs).sum(dim=-1)
        weighted_ce = (ce_per_sample * sample_w).mean()

        # 2. 期望闭环距离平方惩罚（重罚跨周期大错，轻罚相邻周期边界误差）
        dist_sq = self.dist_sq_matrix[targets]  # [B, C]
        cyc_penalty = (probs * dist_sq).sum(dim=-1).mean()

        return weighted_ce + self.lambda_cyc * cyc_penalty


def build_criterion(
    loss_name: str,
    class_counts: list[int] | None = None,
    num_classes: int = 7,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """损失函数工厂。"""
    key = loss_name.lower()
    if key in ("ce", "standard_ce", "crossentropy"):
        return nn.CrossEntropyLoss().to(device)
    weights = compute_class_weights(class_counts) if class_counts is not None else None
    if key in ("weighted_ce", "wce"):
        w = weights.to(device) if weights is not None else None
        return nn.CrossEntropyLoss(weight=w).to(device)
    if key in ("cyclic", "cyclic_ordinal"):
        return CyclicOrdinalLoss(
            num_classes=num_classes,
            class_weights=weights,
            temperature=0.35,
            lambda_cyc=0.25,
        ).to(device)
    raise ValueError(f"Unsupported loss_name: {loss_name}")
