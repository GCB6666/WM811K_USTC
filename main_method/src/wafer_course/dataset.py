"""Dataset, row-id split, and sampler helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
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


def class_counts(labels: Iterable[str]) -> dict[str, int]:
    counts = pd.Series(list(labels), dtype="object").value_counts().to_dict()
    return {name: int(counts.get(name, 0)) for name in CLASS_NAMES}


def split_table(frame: pd.DataFrame, role: str, fold: int | None = None) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "row_id": frame["_row_id"].astype("int64").to_numpy(),
            "label": frame["_label"].astype(str).to_numpy(),
            "source_split": frame["_split"].astype(str).to_numpy(),
            "role": role,
        }
    )
    if fold is not None:
        out["fold"] = int(fold)
    for col in ("lotName", "waferIndex", "dieSize"):
        if col in frame.columns:
            out[col] = frame[col].astype(str).to_numpy()
    return out.sort_values("row_id").reset_index(drop=True)


def row_ids_from_csv(path: str | Path) -> list[int]:
    frame = pd.read_csv(path)
    if "row_id" not in frame.columns:
        raise ValueError(f"{path} must contain a row_id column.")
    return frame["row_id"].astype("int64").tolist()


def frame_from_row_ids(
    df: pd.DataFrame,
    row_ids: Iterable[int],
    *,
    require_labeled: bool = True,
) -> pd.DataFrame:
    row_id_list = [int(x) for x in row_ids]
    if not row_id_list:
        return df.iloc[0:0].copy()
    ids = pd.DataFrame({"_row_id": row_id_list, "_order": np.arange(len(row_id_list), dtype=np.int64)})
    if ids["_row_id"].duplicated().any():
        dupes = ids.loc[ids["_row_id"].duplicated(), "_row_id"].head(10).tolist()
        raise ValueError(f"Duplicate row_id values: {dupes}")
    merged = ids.merge(df, on="_row_id", how="left", sort=False)
    missing = merged[merged["_label"].isna()]["_row_id"].tolist()
    if missing:
        raise ValueError(f"Missing row_id values: {missing[:10]}")
    frame = merged.sort_values("_order").drop(columns=["_order"]).copy()
    if require_labeled and not bool(labeled_mask(frame).all()):
        bad = frame.loc[~labeled_mask(frame), "_row_id"].head(10).tolist()
        raise ValueError(f"Unsupported/unlabeled row_id values: {bad}")
    return frame


def make_splits_from_row_id_csvs(
    df: pd.DataFrame,
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path | None = None,
) -> SplitFrames:
    labeled = df[labeled_mask(df)].copy()
    unlabeled = df[~labeled_mask(df, include_none=True)].copy()
    train = frame_from_row_ids(df, row_ids_from_csv(train_csv), require_labeled=True)
    val = frame_from_row_ids(df, row_ids_from_csv(val_csv), require_labeled=True)
    test = frame_from_row_ids(df, row_ids_from_csv(test_csv), require_labeled=True) if test_csv else labeled.iloc[0:0].copy()
    return SplitFrames(train=train, val=val, test=test, unlabeled=unlabeled, class_names=list(CLASS_NAMES))


class LSWMDDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        transform: WaferMapTransform,
        class_to_idx: dict[str, int] | None = None,
        return_meta: bool = False,
    ) -> None:
        self.maps = frame["waferMap"].to_numpy()
        self.labels = frame["_label"].astype(str).to_numpy()
        self.row_ids = frame["_row_id"].astype("int64").to_numpy()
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
        return x, y, {"row_id": int(self.row_ids[index]), "label": str(self.labels[index])}

    @property
    def targets(self) -> np.ndarray:
        return np.array([self.class_to_idx[str(label)] for label in self.labels], dtype=np.int64)


class UnlabeledLSWMDDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: WaferMapTransform) -> None:
        self.maps = frame["waferMap"].to_numpy()
        self.row_ids = frame["_row_id"].astype("int64").to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.maps)

    def __getitem__(self, index: int):
        return self.transform(self.maps[index]), int(self.row_ids[index])


def make_weighted_sampler(
    dataset: LSWMDDataset,
    power: float = 0.5,
    class_multipliers: dict[str, float] | None = None,
) -> WeightedRandomSampler:
    targets = dataset.targets
    counts = np.bincount(targets, minlength=len(CLASS_NAMES)).astype("float64")
    counts[counts == 0] = 1.0
    class_weights = (1.0 / counts) ** float(power)
    if class_multipliers:
        for name, multiplier in class_multipliers.items():
            class_weights[CLASS_TO_IDX[name]] *= float(multiplier)
    weights = class_weights[targets]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)

