"""Shared constants for the independent course pipeline."""

from __future__ import annotations

from pathlib import Path

CLASS_NAMES = [
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "dataset" / "LSWMD.pkl"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)
EPS = 1.0e-12
