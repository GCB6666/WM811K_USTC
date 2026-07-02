#!/usr/bin/env python
"""Perform lightweight checks before launching expensive training."""

from __future__ import annotations

import importlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "LSWMD.pkl"
MODULES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "yaml",
    "tqdm",
    "timm",
    "lightgbm",
    "joblib",
    "huggingface_hub",
]


def main() -> None:
    print(f"Package root: {ROOT}")
    print(f"Dataset: {'OK' if DATA.is_file() else 'MISSING'} - {DATA}")
    missing: list[str] = []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            missing.append(name)
            print(f"[MISSING] {name}: {exc}")
            continue
        print(f"[OK] {name} {getattr(module, '__version__', '')}")
    if missing:
        raise SystemExit(f"Missing dependencies: {', '.join(missing)}")
    if not DATA.is_file():
        raise SystemExit("Place LSWMD.pkl under dataset/ before training.")
    print("Basic package verification passed.")


if __name__ == "__main__":
    main()
