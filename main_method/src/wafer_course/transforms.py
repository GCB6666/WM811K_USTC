"""Categorical wafer-map transforms."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from .constants import HALF_MEAN, HALF_STD, IMAGENET_MEAN, IMAGENET_STD

InputMode = Literal["palette", "onehot", "grayscale"]
NormalizeMode = Literal["imagenet", "half", "none"]


def d4_numpy(arr: np.ndarray, op: int) -> np.ndarray:
    op = int(op) % 8
    out = np.rot90(arr, op) if op < 4 else np.fliplr(np.rot90(arr, op - 4))
    return np.ascontiguousarray(out)


def d4_tensor_batch(x: torch.Tensor, op: int) -> torch.Tensor:
    op = int(op) % 8
    if op < 4:
        return torch.rot90(x, op, dims=(-2, -1))
    return torch.flip(torch.rot90(x, op - 4, dims=(-2, -1)), dims=(-1,))


@dataclass
class WaferMapTransform:
    image_size: int = 224
    train: bool = False
    input_mode: InputMode = "palette"
    normalize: NormalizeMode = "imagenet"
    random_d4: bool = True
    random_die_dropout: float = 0.0

    def __call__(self, wafer_map: np.ndarray) -> torch.Tensor:
        arr = np.asarray(wafer_map, dtype=np.uint8)
        arr = np.clip(arr, 0, 2)
        if self.train and self.random_d4:
            arr = d4_numpy(arr, random.randrange(8))
        tensor = self._to_channels(arr)
        tensor = F.interpolate(tensor.unsqueeze(0), size=(self.image_size, self.image_size), mode="nearest").squeeze(0)
        if self.train and self.random_die_dropout > 0:
            tensor = self._die_dropout(tensor)
        return self._normalize(tensor)

    def _to_channels(self, arr: np.ndarray) -> torch.Tensor:
        if self.input_mode == "onehot":
            x = np.stack([(arr == 0), (arr == 1), (arr == 2)], axis=0).astype("float32")
            return torch.from_numpy(x)
        if self.input_mode == "grayscale":
            x = torch.from_numpy(arr.astype("float32"))[None] / 2.0
            return x.repeat(3, 1, 1)
        palette = np.array(
            [[0.02, 0.02, 0.02], [0.18, 0.62, 0.90], [0.96, 0.22, 0.12]],
            dtype="float32",
        )
        return torch.from_numpy(palette[arr]).permute(2, 0, 1).contiguous()

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.normalize == "none":
            return tensor
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if self.normalize == "imagenet" else (HALF_MEAN, HALF_STD)
        mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
        std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
        return (tensor - mean_t) / std_t

    def _die_dropout(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.random_die_dropout:
            return tensor
        _, h, w = tensor.shape
        erase_h = max(1, int(h * random.uniform(0.03, 0.08)))
        erase_w = max(1, int(w * random.uniform(0.03, 0.08)))
        top = random.randint(0, max(0, h - erase_h))
        left = random.randint(0, max(0, w - erase_w))
        tensor = tensor.clone()
        tensor[:, top : top + erase_h, left : left + erase_w] = 0.0
        return tensor

