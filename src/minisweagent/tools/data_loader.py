"""Shared data loading helpers for econ replication tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat
from scipy.io import loadmat

from minisweagent.utils.log import logger

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".dta",
    ".sas7bdat",
    ".sav",
    ".mat",
}


def load_data(path: str | Path, **pandas_kwargs) -> pd.DataFrame | dict[str, Any]:
    """Load a dataset into memory."""
    file_path = Path(path)
    if not file_path.exists():
        msg = f"Data file not found: {file_path}"
        raise FileNotFoundError(msg)
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        msg = f"Unsupported data extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        raise ValueError(msg)

    logger.info("Loading data file %s", file_path)
    if ext in {".csv", ".txt"}:
        return pd.read_csv(file_path, **pandas_kwargs)
    if ext == ".tsv":
        return pd.read_csv(file_path, sep="\t", **pandas_kwargs)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, **pandas_kwargs)
    if ext == ".dta":
        return pd.read_stata(file_path, **pandas_kwargs)
    if ext == ".sas7bdat":
        return pyreadstat.read_sas7bdat(file_path, **pandas_kwargs)[0]
    if ext == ".sav":
        return pyreadstat.read_sav(file_path, **pandas_kwargs)[0]
    if ext == ".mat":
        return load_mat_file(file_path)
    msg = f"Extension '{ext}' should have been handled but was not."
    raise RuntimeError(msg)


def load_mat_file(path: str | Path) -> dict[str, Any] | pd.DataFrame:
    """Load Matlab .mat files."""
    file_path = Path(path)
    data = loadmat(file_path)
    clean_data = {key: value for key, value in data.items() if not key.startswith("__")}
    if not clean_data:
        msg = f"No usable variables found inside {file_path}"
        raise ValueError(msg)
    if len(clean_data) == 1:
        key, value = next(iter(clean_data.items()))
        frame = _maybe_convert_array_to_frame(value)
        if frame is not None:
            frame.attrs["source_key"] = key
            return frame
    return clean_data


def inspect_data(path: str | Path) -> dict[str, Any]:
    """Inspect a dataset without overwhelming the agent."""
    data = load_data(path)
    file_path = Path(path)
    if isinstance(data, pd.DataFrame):
        preview = data.head(3).to_dict(orient="records")
        return {
            "path": str(file_path),
            "type": "dataframe",
            "rows": int(data.shape[0]),
            "columns": list(map(str, data.columns)),
            "dtypes": {col: str(dtype) for col, dtype in data.dtypes.items()},
            "preview": preview,
        }
    if isinstance(data, dict):
        details = {key: _describe_array(val) for key, val in data.items()}
        return {
            "path": str(file_path),
            "type": "matlab_dict",
            "keys": list(details.keys()),
            "details": details,
        }
    return {
        "path": str(file_path),
        "type": type(data).__name__,
        "repr": repr(data)[:400],
    }


def _maybe_convert_array_to_frame(array: Any) -> pd.DataFrame | None:
    if not isinstance(array, np.ndarray):
        return None
    if array.ndim != 2:
        return None
    return pd.DataFrame(array)


def _describe_array(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        return {"shape": value.shape, "dtype": str(value.dtype)}
    return {"type": type(value).__name__, "repr": repr(value)[:200]}


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "inspect_data",
    "load_data",
    "load_mat_file",
]
