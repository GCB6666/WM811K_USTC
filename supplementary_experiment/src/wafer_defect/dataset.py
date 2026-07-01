"""Dataset and split helpers for WM-811K/LSWMD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset, WeightedRandomSampler

from .compat import read_lswmd_pickle, scalar_from_legacy_cell
from .constants import CLASS_NAMES, CLASS_TO_IDX
from .transforms import WaferMapTransform


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    unlabeled: pd.DataFrame
    class_names: list[str]


def load_dataframe(path: str | Path) -> pd.DataFrame:
    df = read_lswmd_pickle(path).copy()
    label_col = "failureType"
    split_col = "trianTestLabel" if "trianTestLabel" in df.columns else "trainTestLabel"

    df["_label"] = [scalar_from_legacy_cell(x) for x in df[label_col].values]
    df["_split"] = [scalar_from_legacy_cell(x) for x in df[split_col].values]
    df["_row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def labeled_mask(df: pd.DataFrame, include_none: bool = True) -> pd.Series:
    valid = df["_label"].isin(CLASS_NAMES)
    if not include_none:
        valid &= df["_label"] != "none"
    return valid


def make_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    seed: int = 42,
    include_none: bool = True,
    train_on_all_labeled: bool = False,
) -> SplitFrames:
    labeled = df[labeled_mask(df, include_none=include_none)].copy()
    unlabeled = df[~labeled_mask(df, include_none=True)].copy()

    if train_on_all_labeled:
        train = labeled.copy()
        val = labeled.iloc[0:0].copy()
        test = labeled[labeled["_split"] == "Test"].copy()
        return SplitFrames(train, val, test, unlabeled, list(CLASS_NAMES))

    trainval = labeled[labeled["_split"] == "Training"].copy()
    test = labeled[labeled["_split"] == "Test"].copy()

    if val_ratio <= 0:
        train = trainval
        val = trainval.iloc[0:0].copy()
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        y = trainval["_label"].to_numpy()
        train_idx, val_idx = next(splitter.split(np.zeros(len(y)), y))
        train = trainval.iloc[train_idx].copy()
        val = trainval.iloc[val_idx].copy()

    return SplitFrames(train, val, test, unlabeled, list(CLASS_NAMES))


class LSWMDDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        transform: WaferMapTransform,
        class_to_idx: dict[str, int] | None = None,
        return_meta: bool = False,
    ) -> None:
        self.maps = frame["waferMap"].to_numpy()
        self.labels = frame["_label"].to_numpy()
        self.row_ids = frame["_row_id"].to_numpy()
        self.lot_names = frame["lotName"].astype(str).to_numpy() if "lotName" in frame else None
        self.wafer_indices = frame["waferIndex"].to_numpy() if "waferIndex" in frame else None
        self.transform = transform
        self.class_to_idx = class_to_idx or CLASS_TO_IDX
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.maps)

    def __getitem__(self, index: int):
        x = self.transform(self.maps[index])
        y = self.class_to_idx[str(self.labels[index])]
        if not self.return_meta:
            return x, y
        meta = {
            "row_id": int(self.row_ids[index]),
            "label": str(self.labels[index]),
        }
        if self.lot_names is not None:
            meta["lotName"] = str(self.lot_names[index])
        if self.wafer_indices is not None:
            meta["waferIndex"] = float(self.wafer_indices[index])
        return x, y, meta

    @property
    def targets(self) -> np.ndarray:
        return np.array([self.class_to_idx[str(label)] for label in self.labels], dtype=np.int64)


class UnlabeledLSWMDDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: WaferMapTransform) -> None:
        self.maps = frame["waferMap"].to_numpy()
        self.row_ids = frame["_row_id"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.maps)

    def __getitem__(self, index: int):
        return self.transform(self.maps[index]), int(self.row_ids[index])


def class_counts(labels: Iterable[str]) -> dict[str, int]:
    series = pd.Series(list(labels), dtype="object")
    counts = series.value_counts().to_dict()
    return {name: int(counts.get(name, 0)) for name in CLASS_NAMES}


def make_weighted_sampler(dataset: LSWMDDataset, power: float = 0.5) -> WeightedRandomSampler:
    targets = dataset.targets
    counts = np.bincount(targets, minlength=len(CLASS_NAMES)).astype("float64")
    counts[counts == 0] = 1.0
    class_weights = (1.0 / counts) ** power
    sample_weights = class_weights[targets]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
