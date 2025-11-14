"""Validation helpers for standardized replication outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_RESULT_COLUMNS = [
    "TableID",
    "Panel",
    "ColumnID",
    "VariableName",
    "DisplayName",
    "VariableSuffix",
    "Coef",
    "StdErr",
    "tStat",
    "PValue",
    "Significance",
    "FixedEffects",
    "Observations",
    "R2",
]

_NUMERIC_FLOAT_COLUMNS = {"Coef", "StdErr", "tStat", "PValue", "R2"}
_INTEGER_COLUMNS = {"Observations"}
_STRING_COLUMNS = set(REQUIRED_RESULT_COLUMNS) - _NUMERIC_FLOAT_COLUMNS - _INTEGER_COLUMNS


class ResultValidationError(ValueError):
    """Raised when the replication output file is invalid."""


def _load_result_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    msg = f"Unsupported result extension '{suffix}'. Use .csv or .xlsx"
    raise ResultValidationError(msg)


def validate_result(file_path: str | Path, *, raise_on_error: bool = True) -> dict[str, Any]:
    """Validate that the result file exists and follows the schema."""
    path = Path(file_path)
    errors: list[str] = []
    if not path.exists():
        errors.append(f"Result file not found: {path}")
        if raise_on_error:
            raise ResultValidationError("; ".join(errors))
        return {"valid": False, "errors": errors}
    try:
        frame = _load_result_frame(path)
    except Exception as exc:
        errors.append(f"Could not read result file: {exc}")
        if raise_on_error:
            raise ResultValidationError("; ".join(errors))
        return {"valid": False, "errors": errors}

    _validate_columns(frame, errors)
    if not errors:
        _validate_types(frame, errors)

    valid = not errors
    if not valid and raise_on_error:
        raise ResultValidationError("; ".join(errors))
    return {"valid": valid, "errors": errors, "rows": int(frame.shape[0]), "columns": list(frame.columns)}


def _validate_columns(frame: pd.DataFrame, errors: list[str]) -> None:
    actual = list(frame.columns)
    if actual != REQUIRED_RESULT_COLUMNS:
        missing = [col for col in REQUIRED_RESULT_COLUMNS if col not in frame.columns]
        extra = [col for col in frame.columns if col not in REQUIRED_RESULT_COLUMNS]
        errors.append(
            "Result columns mismatch. "
            f"Expected exact order {REQUIRED_RESULT_COLUMNS}. Missing: {missing or 'None'}. Extra: {extra or 'None'}."
        )


def _validate_types(frame: pd.DataFrame, errors: list[str]) -> None:
    for column in _STRING_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].fillna("").astype(str)
    for column in _NUMERIC_FLOAT_COLUMNS:
        if column not in frame.columns:
            continue
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except Exception as exc:
            errors.append(f"Column '{column}' must be numeric/float-like: {exc}")
    for column in _INTEGER_COLUMNS:
        if column not in frame.columns:
            continue
        try:
            frame[column] = pd.to_numeric(frame[column], downcast="integer", errors="raise").astype(int)
        except Exception as exc:
            errors.append(f"Column '{column}' must be integer-like: {exc}")


__all__ = ["REQUIRED_RESULT_COLUMNS", "ResultValidationError", "validate_result"]
