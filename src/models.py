"""多架构 CNN 模型工厂：支持 M1 SimpleCNN / M2 BioCNN / M3 CBAMCellNet / M4 ResNet18Cell。

统一接口：
- forward(x) -> logits [B, num_classes]
- extract_features(x) -> penultimate embedding [B, feat_dim]（用于细胞周期流形重建）
- get_cam_target_layer() -> nn.Module（用于 Grad-CAM 染色体注意力可视化）
- predict_with_uncertainty(x, n_samples=15) -> (mean_probs, predictive_entropy)（MC-Dropout）
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def make_activation(name: str = "relu") -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU(inplace=False)
    if key == "gelu":
        return nn.GELU()
    if key in ("leaky_relu", "leakyrelu"):
        return nn.LeakyReLU(0.1, inplace=False)
    if key == "silu":
        return nn.SiLU(inplace=False)
    raise ValueError(f"Unsupported activation: {name}")


class BaseCellModel(nn.Module):
    """所有细胞周期模型的统一基类，提供 MC-Dropout 不确定性估计。"""

    feat_dim: int = 128

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def get_cam_target_layer(self) -> nn.Module:
        raise NotImplementedError

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        n_samples: int = 15,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """利用 MC-Dropout 多次随机前向采样，计算平均预测概率与香农预测熵。"""
        was_training = self.training
        self.eval()
        # 仅打开 Dropout 层以进行贝叶斯近似采样，保持 BatchNorm 处于 eval 态
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

        probs_list = []
        for _ in range(n_samples):
            logits = self.forward(x)
            probs_list.append(F.softmax(logits, dim=-1))

        self.train(was_training)
        mean_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        entropy = -(mean_probs * (mean_probs.clamp(min=1e-8)).log()).sum(dim=-1)
        return mean_probs, entropy


class SimpleCNN(BaseCellModel):
    """M1 基线模型：复刻课程第 10 章 Slide 22 的 3 层 CNN 架构（无 BatchNorm）。"""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        activation: str = "relu",
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.feat_dim = 256
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            make_activation(activation),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            make_activation(activation),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            make_activation(activation),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
        )
        # 兼容任意输入尺寸（64x64 / 66x66）自适应池化到 8x8
        self.adapt = nn.AdaptiveAvgPool2d((8, 8))
        self.fc_embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, self.feat_dim),
            make_activation(activation),
            nn.Dropout(0.5),
        )
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_layers(x)
        h = self.adapt(h)
        return self.fc_embed(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    def get_cam_target_layer(self) -> nn.Module:
        return self.conv_layers[8]  # 最后一层 Conv2d(64, 128)


class ResidualBlock(nn.Module):
    """带可选 CBAM 注意力的轻量化残差卷积块。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        activation: str = "relu",
        use_cbam: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = make_activation(activation)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()
        self.act2 = make_activation(activation)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out = out + self.shortcut(x)
        return self.act2(out)


class CBAM(nn.Module):
    """Convolutional Block Attention Module：通道注意力 + 空间注意力。

    在多通道流式显微成像中，可自适应平衡明场/暗场/核荧光通道并聚焦染色体核心区。
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        ch_att = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool)).view(b, c, 1, 1)
        x = x * ch_att

        avg_sp = x.mean(dim=1, keepdim=True)
        max_sp = x.amax(dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sp_att


class BioCNN(BaseCellModel):
    """M2 改进模型：4 阶段残差卷积 + BatchNorm + Global Average Pooling。"""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        activation: str = "relu",
        use_cbam: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.feat_dim = 256
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            make_activation(activation),
        )
        self.stage1 = ResidualBlock(32, 64, stride=2, activation=activation, use_cbam=use_cbam)
        self.stage2 = ResidualBlock(64, 128, stride=2, activation=activation, use_cbam=use_cbam)
        self.stage3 = ResidualBlock(128, 192, stride=2, activation=activation, use_cbam=use_cbam)
        self.stage4 = ResidualBlock(192, self.feat_dim, stride=2, activation=activation, use_cbam=use_cbam)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        return self.gap(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.classifier(self.drop(feat))

    def get_cam_target_layer(self) -> nn.Module:
        return self.stage4.conv2


class ResNet18Cell(BaseCellModel):
    """M4 迁移学习模型：适配 64x64 细胞显微图的 ResNet-18 + MC-Dropout 头。

    将原生 7x7 stride=2 + MaxPool 改为 3x3 stride=1，避免第一层过度下采样丢失染色体细节。
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except Exception as exc:
            warnings.warn(
                f"Failed to load pretrained ResNet-18 weights ({exc}); falling back to random initialization.",
                RuntimeWarning,
                stacklevel=2,
            )
            backbone = resnet18(weights=None)

        # 适配小分辨率细胞显微图与可变光学通道数（3 通道全模态 / 2 通道无标记）
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if pretrained and old_conv.weight is not None:
            with torch.no_grad():
                # 从 7x7 中心裁剪 3x3 并适配通道数
                center_w = old_conv.weight[:, :, 2:5, 2:5]
                if in_channels == 3:
                    new_conv.weight.copy_(center_w)
                elif in_channels < 3:
                    new_conv.weight.copy_(center_w[:, :in_channels])
                else:
                    mean_w = center_w.mean(dim=1, keepdim=True)
                    new_conv.weight.copy_(mean_w.repeat(1, in_channels, 1, 1))
        backbone.conv1 = new_conv
        backbone.maxpool = nn.Identity()

        self.feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_pyramid(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """返回 512 维全局特征与四尺度特征金字塔，供虚拟荧光染色解码器复用。"""
        b = self.backbone
        h = b.relu(b.bn1(b.conv1(x)))
        f1 = b.layer1(h)
        f2 = b.layer2(f1)
        f3 = b.layer3(f2)
        f4 = b.layer4(f3)
        feat = b.avgpool(f4).flatten(1)
        return feat, (f1, f2, f3, f4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.classifier(self.drop(feat))

    def get_cam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1].bn2


class VirtualStainDecoder(nn.Module):
    """训练期辅助 / 演示期可选的虚拟荧光染色解码器：由纯明场+暗场特征重建 Ch4 PI 核荧光形态。"""

    def __init__(self) -> None:
        super().__init__()
        self.up3 = nn.Sequential(nn.Conv2d(512 + 256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(nn.Conv2d(128 + 128, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.up1 = nn.Sequential(nn.Conv2d(64 + 64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, pyramid: tuple[torch.Tensor, ...]) -> torch.Tensor:
        f1, f2, f3, f4 = pyramid
        h = self.up3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        h = self.up2(torch.cat([F.interpolate(h, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        h = self.up1(torch.cat([F.interpolate(h, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        return torch.sigmoid(self.head(h))


def build_model(
    model_name: str,
    in_channels: int = 3,
    num_classes: int = 7,
    activation: str = "relu",
    pretrained: bool = True,
) -> BaseCellModel:
    """模型工厂：支持按名称一键构建 M1-M4 / 无标记消融模型。"""
    key = model_name.lower()
    if key in ("simple_cnn", "simplecnn", "m1"):
        return SimpleCNN(in_channels=in_channels, num_classes=num_classes, activation=activation)
    if key in ("bio_cnn", "biocnn", "m2"):
        return BioCNN(in_channels=in_channels, num_classes=num_classes, activation=activation, use_cbam=False)
    if key in ("cbam_cellnet", "cbam", "m3", "m5"):
        act = "gelu" if activation == "auto" else activation
        return BioCNN(in_channels=in_channels, num_classes=num_classes, activation=act, use_cbam=True)
    if key in ("resnet18", "resnet18_cell", "m4"):
        return ResNet18Cell(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
