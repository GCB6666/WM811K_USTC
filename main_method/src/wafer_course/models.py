"""Model factory."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models

_TORCHVISION_SWINS = {
    "swin_t": (models.swin_t, models.Swin_T_Weights),
    "swin_s": (models.swin_s, models.Swin_S_Weights),
    "swin_b": (models.swin_b, models.Swin_B_Weights),
    "swin_v2_t": (models.swin_v2_t, models.Swin_V2_T_Weights),
    "swin_v2_s": (models.swin_v2_s, models.Swin_V2_S_Weights),
    "swin_v2_b": (models.swin_v2_b, models.Swin_V2_B_Weights),
}
_CLASSIFIER_PREFIXES = ("head", "fc", "classifier", "last_linear")


class ConvBnAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, drop: float = 0.0) -> None:
        super().__init__()
        hidden = max(16, channels // 4)
        self.conv1 = ConvBnAct(channels, channels)
        self.conv2 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv2(self.conv1(x))
        x = self.drop(x * self.se(x))
        return self.act(x + residual)


class WaferCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_chans: int = 3,
        width: int = 64,
        dropout: float = 0.35,
        block_drop: float = 0.02,
    ) -> None:
        super().__init__()
        channels = [width, width * 2, width * 4, width * 6]
        self.stem = nn.Sequential(ConvBnAct(in_chans, channels[0]), ConvBnAct(channels[0], channels[0]))
        self.stage1 = self._stage(channels[0], channels[0], 2, 1, block_drop)
        self.stage2 = self._stage(channels[0], channels[1], 2, 2, block_drop)
        self.stage3 = self._stage(channels[1], channels[2], 3, 2, block_drop)
        self.stage4 = self._stage(channels[2], channels[3], 2, 2, block_drop)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.LayerNorm(channels[3]), nn.Dropout(dropout), nn.Linear(channels[3], num_classes))

    def _stage(self, in_channels: int, out_channels: int, blocks: int, stride: int, drop: float) -> nn.Sequential:
        layers: list[nn.Module] = []
        if in_channels != out_channels or stride != 1:
            layers.append(ConvBnAct(in_channels, out_channels, stride=stride))
        layers.extend(ResidualBlock(out_channels, drop=drop) for _ in range(blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.classifier(x)


def is_classifier_parameter(name: str) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in _CLASSIFIER_PREFIXES)


def freeze_model_backbone(model: nn.Module) -> None:
    trainable = 0
    for name, param in model.named_parameters():
        param.requires_grad = is_classifier_parameter(name)
        trainable += int(param.requires_grad)
    if trainable == 0:
        raise ValueError("freeze_backbone found no classifier parameters.")


def enable_gradient_checkpointing(model: nn.Module) -> None:
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    elif hasattr(model, "set_grad_checkpointing_enable"):
        model.set_grad_checkpointing_enable(True)


def create_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    head_dropout: float = 0.2,
    freeze_backbone: bool = False,
    grad_checkpointing: bool = False,
    **kwargs: Any,
) -> nn.Module:
    name = str(name).strip()
    if name == "wafer_cnn":
        kwargs = dict(kwargs)
        dropout = float(kwargs.pop("dropout", head_dropout))
        model = WaferCNN(num_classes=num_classes, dropout=dropout, **kwargs)
        if freeze_backbone:
            freeze_model_backbone(model)
        return model
    if name in _TORCHVISION_SWINS:
        fn, weights_enum = _TORCHVISION_SWINS[name]
        model = fn(weights=weights_enum.DEFAULT if pretrained else None, **kwargs)
        in_features = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(in_features, num_classes))
        if freeze_backbone:
            freeze_model_backbone(model)
        return model
    try:
        import timm
    except ImportError as exc:
        available = ", ".join(sorted([*_TORCHVISION_SWINS, "wafer_cnn"]))
        raise ValueError(f"Unknown model '{name}'. Install timm or use one of: {available}.") from exc
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, **kwargs)
    if head_dropout and hasattr(model, "head_drop"):
        model.head_drop.p = head_dropout
    if grad_checkpointing:
        enable_gradient_checkpointing(model)
    if freeze_backbone:
        freeze_model_backbone(model)
    return model
