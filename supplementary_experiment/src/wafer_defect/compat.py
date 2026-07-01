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
    """Install module aliases needed by old pandas pickles.

    The public WM-811K/LSWMD pickle was produced with an old pandas release.
    Modern pandas no longer exposes modules such as ``pandas.indexes.numeric``;
    registering small aliases lets Python unpickle the original file without
    requiring an obsolete pandas environment.
    """

    pkg = sys.modules.get("pandas.indexes")
    if pkg is None:
        pkg = types.ModuleType("pandas.indexes")
        pkg.__path__ = []  # mark as package for nested imports
        sys.modules["pandas.indexes"] = pkg

    import pandas.core.indexes.base as base
    import pandas.core.indexes.category as category
    import pandas.core.indexes.datetimes as datetimes
    import pandas.core.indexes.multi as multi
    import pandas.core.indexes.period as period
    import pandas.core.indexes.range as range_mod
    import pandas.core.indexes.timedeltas as timedeltas

    aliases = {
        "base": base,
        "category": category,
        "datetimes": datetimes,
        "multi": multi,
        "period": period,
        "range": range_mod,
        "timedeltas": timedeltas,
    }
    for name, module in aliases.items():
        sys.modules.setdefault(f"pandas.indexes.{name}", module)

    numeric = types.ModuleType("pandas.indexes.numeric")
    numeric.Int64Index = pd.Index
    numeric.UInt64Index = pd.Index
    numeric.Float64Index = pd.Index
    sys.modules.setdefault("pandas.indexes.numeric", numeric)


def read_lswmd_pickle(path: str | Path) -> pd.DataFrame:
    """Read ``LSWMD.pkl`` across old/new pandas and Python versions."""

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
    """Return the scalar string stored in WM-811K's tiny nested arrays."""

    try:
        import numpy as np

        arr = np.asarray(value)
        if arr.size == 0:
            return ""
        item = arr.reshape(-1)[0]
    except Exception:
        item = value

    if item is None:
        return ""
    return str(item)
