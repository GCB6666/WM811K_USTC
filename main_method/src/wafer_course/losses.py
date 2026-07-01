"""Loss helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def effective_num_class_weights(targets: np.ndarray, num_classes: int, beta: float = 0.999, max_weight: float = 10.0) -> torch.Tensor:
    counts = np.bincount(targets, minlength=num_classes).astype("float64")
    counts[counts == 0] = 1.0
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.mean()
    return torch.tensor(np.clip(weights, 0.0, max_weight), dtype=torch.float32)


class SoftTargetCrossEntropy(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sum(-target * F.log_softmax(logits, dim=-1), dim=-1).mean()


class LogitAdjustedCrossEntropy(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, label_smoothing: float = 0.0, logit_adjustment: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone() if weight is not None else None)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("logit_adjustment", logit_adjustment.detach().clone() if logit_adjustment is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.logit_adjustment is not None:
            logits = logits + self.logit_adjustment.to(dtype=logits.dtype, device=logits.device)
        weight = self.weight.to(dtype=logits.dtype, device=logits.device) if self.weight is not None else None
        return F.cross_entropy(logits, target, weight=weight, label_smoothing=self.label_smoothing)


class ClassBalancedFocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.0, logit_adjustment: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().clone() if weight is not None else None)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("logit_adjustment", logit_adjustment.detach().clone() if logit_adjustment is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.logit_adjustment is not None:
            logits = logits + self.logit_adjustment.to(dtype=logits.dtype, device=logits.device)
        weight = self.weight.to(dtype=logits.dtype, device=logits.device) if self.weight is not None else None
        ce = F.cross_entropy(logits, target, weight=weight, label_smoothing=self.label_smoothing, reduction="none")
        pt = F.softmax(logits, dim=1).gather(1, target.view(-1, 1)).squeeze(1).clamp_min(1.0e-6)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def mixup_batch(x: torch.Tensor, y: torch.Tensor, num_classes: int, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0:
        return x, F.one_hot(y, num_classes=num_classes).float()
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_onehot = F.one_hot(y, num_classes=num_classes).float()
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[index]
    return mixed_x, mixed_y

