"""Compatibility helpers for the legacy WM-811K pickle."""

from __future__ import annotations

import pickle
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import pandas as pd


def install_pandas_pickle_aliases() -> None:
    """Register old pandas module aliases needed by LSWMD.pkl."""

    pkg = sys.modules.get("pandas.indexes")
    if pkg is None:
        pkg = types.ModuleType("pandas.indexes")
        pkg.__path__ = []
        sys.modules["pandas.indexes"] = pkg

    import pandas.core.indexes.base as base
    import pandas.core.indexes.category as category
    import pandas.core.indexes.datetimes as datetimes
    import pandas.core.indexes.multi as multi
    import pandas.core.indexes.period as period
    import pandas.core.indexes.range as range_mod
    import pandas.core.indexes.timedeltas as timedeltas

    for name, module in {
        "base": base,
        "category": category,
        "datetimes": datetimes,
        "multi": multi,
        "period": period,
        "range": range_mod,
        "timedeltas": timedeltas,
    }.items():
        sys.modules.setdefault(f"pandas.indexes.{name}", module)

    numeric = types.ModuleType("pandas.indexes.numeric")
    numeric.Int64Index = pd.Index
    numeric.UInt64Index = pd.Index
    numeric.Float64Index = pd.Index
    sys.modules.setdefault("pandas.indexes.numeric", numeric)


def read_lswmd_pickle(path: str | Path) -> pd.DataFrame:
    install_pandas_pickle_aliases()
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.read_pickle(path)
        except (ModuleNotFoundError, UnicodeDecodeError, AttributeError):
            pass
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="latin1")


def scalar_from_legacy_cell(value: Any) -> str:
    try:
        import numpy as np

        arr = np.asarray(value)
        if arr.size == 0:
            return ""
        item = arr.reshape(-1)[0]
    except Exception:
        item = value
    return "" if item is None else str(item)

