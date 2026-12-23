"""轻量级 Grad-CAM 可解释性模块：可视化 CNN 对细胞核/染色体分裂形态的关注区域。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps


class GradCAM:
    """基于前向/反向 Hook 的无额外依赖 Grad-CAM。"""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inp, out: torch.Tensor) -> None:
        self._activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def generate(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """输入单张张量 [1, C, H, W]，返回归一化热力图 [H, W] 及目标类别索引。"""
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x_req = x.detach().clone().requires_grad_(True)
        logits = self.model(x_req)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=-1).item())

        score = logits[0, class_idx]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # [1, K, 1, 1]
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # [1, 1, h, w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_np = cam_np - cam_np.min()
        denom = cam_np.max()
        if denom > 1e-8:
            cam_np = cam_np / denom
        self.model.train(was_training)
        return cam_np.astype(np.float32), class_idx


def overlay_cam_on_image(
    base_rgb_uint8: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.48,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """将 [H, W] 热力图叠加到 [H, W, 3] uint8 图像上。"""
    cmap = colormaps[cmap_name]
    heat_rgb = (cmap(np.clip(cam, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)
    base = base_rgb_uint8.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heat_rgb
    return np.clip(blended, 0, 255).astype(np.uint8)
