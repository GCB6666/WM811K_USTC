#!/usr/bin/env python
"""Prefetch large pretrained weights used by the strong wafer ensemble."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, TypeVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import timm
from huggingface_hub import hf_hub_download, snapshot_download


TIMM_MODELS = [
    "vit_giant_patch14_reg4_dinov2.lvd142m",
    "swin_large_patch4_window7_224.ms_in22k_ft_in1k",
]

OFFICIAL_CHECKPOINTS = {
    "swinv2_huge": "simmim_swinv2_finetune_models/finetune_swinv2_huge_22k_500k.pth",
    "swinv2_giant": "simmim_swinv2_finetune_models/finetune_swinv2_giant_22k_500k.pth",
}

T = TypeVar("T")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timm-models", nargs="*", default=TIMM_MODELS)
    parser.add_argument("--official", nargs="*", default=[])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    return parser.parse_args()


def with_retries(fn: Callable[[], T], retries: int, sleep_seconds: float) -> T:
    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - print and retry download failures.
            last_exc = exc
            if attempt >= retries:
                break
            print(f"Retry {attempt}/{retries} after download error: {exc}", flush=True)
            time.sleep(sleep_seconds)
    assert last_exc is not None
    raise last_exc


def prefetch_timm_model(name: str, cache_dir: str | None, retries: int, retry_sleep: float) -> None:
    cfg = timm.models.get_pretrained_cfg(name)
    repo_id = getattr(cfg, "hf_hub_id", None)
    if not repo_id:
        raise ValueError(f"{name} has no hf_hub_id in timm pretrained cfg.")
    print(f"[timm] {name} <- {repo_id}", flush=True)
    with_retries(
        lambda: snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "*.pth"],
        ),
        retries=retries,
        sleep_seconds=retry_sleep,
    )


def prefetch_official(name: str, cache_dir: str | None, retries: int, retry_sleep: float) -> None:
    if name not in OFFICIAL_CHECKPOINTS:
        raise ValueError(f"Unknown official checkpoint '{name}'. Choices: {sorted(OFFICIAL_CHECKPOINTS)}")
    filename = OFFICIAL_CHECKPOINTS[name]
    print(f"[official] {name} <- zdaxie/SimMIM/{filename}", flush=True)
    with_retries(
        lambda: hf_hub_download(repo_id="zdaxie/SimMIM", filename=filename, cache_dir=cache_dir),
        retries=retries,
        sleep_seconds=retry_sleep,
    )


def main() -> None:
    args = parse_args()
    for model_name in args.timm_models:
        prefetch_timm_model(model_name, args.cache_dir, args.retries, args.retry_sleep)
    for name in args.official:
        prefetch_official(name, args.cache_dir, args.retries, args.retry_sleep)


if __name__ == "__main__":
    main()
