"""Loss helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def effective_num_class_weights(
    targets: np.ndarray,
    num_classes: int,
    beta: float = 0.999,
    max_weight: float = 10.0,
) -> torch.Tensor:
    counts = np.bincount(targets, minlength=num_classes).astype("float64")
    counts[counts == 0] = 1.0
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


class SoftTargetCrossEntropy(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sum(-target * torch.nn.functional.log_softmax(logits, dim=-1), dim=-1).mean()


def mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0:
        return x, torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_onehot = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[index]
    return mixed_x, mixed_y
