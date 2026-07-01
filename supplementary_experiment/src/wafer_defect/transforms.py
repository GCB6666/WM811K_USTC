"""Transforms for categorical wafer maps."""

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
ResizeMode = Literal["stretch", "pad"]


def d4_numpy(arr: np.ndarray, op: int) -> np.ndarray:
    """Apply one of the eight square symmetries to a 2D array."""

    op = op % 8
    if op < 4:
        out = np.rot90(arr, op)
    else:
        out = np.fliplr(np.rot90(arr, op - 4))
    return np.ascontiguousarray(out)


def d4_tensor_batch(x: torch.Tensor, op: int) -> torch.Tensor:
    """Apply a D4 test-time augmentation to a BCHW tensor."""

    op = op % 8
    if op < 4:
        return torch.rot90(x, op, dims=(-2, -1))
    return torch.flip(torch.rot90(x, op - 4, dims=(-2, -1)), dims=(-1,))


@dataclass
class WaferMapTransform:
    image_size: int = 224
    train: bool = False
    input_mode: InputMode = "palette"
    normalize: NormalizeMode = "imagenet"
    resize_mode: ResizeMode = "stretch"
    random_d4: bool = True
    random_die_dropout: float = 0.0

    def __call__(self, wafer_map: np.ndarray) -> torch.Tensor:
        arr = np.asarray(wafer_map, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D wafer map, got shape {arr.shape}.")
        arr = np.clip(arr, 0, 2)

        if self.train and self.random_d4:
            arr = d4_numpy(arr, random.randrange(8))

        if self.resize_mode == "pad":
            arr = self._pad_to_square(arr)
        elif self.resize_mode != "stretch":
            raise ValueError(f"Unknown resize_mode '{self.resize_mode}'. Use 'stretch' or 'pad'.")

        tensor = self._to_channels(arr)
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="nearest",
        ).squeeze(0)

        if self.train and self.random_die_dropout > 0:
            tensor = self._die_dropout(tensor)

        tensor = self._normalize(tensor)
        return tensor

    def _to_channels(self, arr: np.ndarray) -> torch.Tensor:
        if self.input_mode == "onehot":
            x = np.stack([(arr == 0), (arr == 1), (arr == 2)], axis=0).astype("float32")
            return torch.from_numpy(x)

        if self.input_mode == "grayscale":
            x = torch.from_numpy(arr.astype("float32"))[None] / 2.0
            return x.repeat(3, 1, 1)

        palette = np.array(
            [
                [0.02, 0.02, 0.02],  # outside wafer
                [0.18, 0.62, 0.90],  # normal die
                [0.96, 0.22, 0.12],  # failed die
            ],
            dtype="float32",
        )
        rgb = palette[arr]
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

    def _pad_to_square(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape
        size = max(h, w)
        pad_h = size - h
        pad_w = size - w
        if pad_h == 0 and pad_w == 0:
            return np.ascontiguousarray(arr)
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return np.pad(
            arr,
            ((top, bottom), (left, right)),
            mode="constant",
            constant_values=0,
        )

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.normalize == "none":
            return tensor
        if self.normalize == "imagenet":
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        else:
            mean, std = HALF_MEAN, HALF_STD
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
