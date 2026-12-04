"""
cleaner.py - Auto-Repair logic for DataSleuth.

Every function works on a COPY of the DataFrame it receives, so the
originally uploaded dataset is never modified.

Repairs offered (and nothing else):
  * remove exact duplicate rows
  * fill numeric missing values with the column median
  * fill categorical missing values with the column mode
  * optionally drop user-selected columns

Outliers and leakage candidates are deliberately NOT touched.
"""

from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from analyzer import categorical_columns, numeric_columns


def auto_repair(df: pd.DataFrame,
                remove_duplicates: bool = True,
                fill_numeric: bool = True,
                fill_categorical: bool = True,
                drop_columns: Iterable[str] | None = None,
                target_column: str | None = None
                ) -> tuple[pd.DataFrame, list[str]]:
    """Return (cleaned_copy, action_log). The input df is left untouched.

    target_column (optional): an ML label column. Missing labels are real
    gaps, not data to guess, so they are NEVER imputed; they stay missing
    and are reported in the log.
    """
    cleaned = df.copy(deep=True)
    log: list[str] = []

    # 1. Drop selected columns first so we do not waste effort imputing them.
    to_drop = [c for c in (drop_columns or []) if c in cleaned.columns]
    if to_drop:
        cleaned = cleaned.drop(columns=to_drop)
        log.append(f"Removed {len(to_drop)} column(s): {', '.join(to_drop)}.")

    # 2. Remove exact duplicate rows (keep the first occurrence).
    if remove_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
        removed = before - len(cleaned)
        log.append(f"Removed {removed} duplicate row(s).")

    # 3. Fill numeric missing values with the median.
    if fill_numeric:
        filled_cols = []
        for col in numeric_columns(cleaned):
            n_missing = int(cleaned[col].isna().sum())
            if n_missing == 0 or col == target_column:
                continue
            median = cleaned[col].median()
            if pd.isna(median):  # column is entirely missing
                log.append(f"Skipped '{col}': all values missing, no median.")
                continue
            cleaned[col] = cleaned[col].fillna(median)
            filled_cols.append(f"{col} ({n_missing})")
        if filled_cols:
            log.append("Filled numeric missing values with median: "
                       + ", ".join(filled_cols) + ".")

    # 4. Fill categorical missing values with the mode.
    if fill_categorical:
        filled_cols = []
        for col in categorical_columns(cleaned):
            n_missing = int(cleaned[col].isna().sum())
            if n_missing == 0 or col == target_column:
                continue
            modes = cleaned[col].mode(dropna=True)
            if modes.empty:  # column is entirely missing
                log.append(f"Skipped '{col}': all values missing, no mode.")
                continue
            cleaned[col] = cleaned[col].fillna(modes.iloc[0])
            filled_cols.append(f"{col} ({n_missing})")
        if filled_cols:
            log.append("Filled categorical missing values with mode: "
                       + ", ".join(filled_cols) + ".")

    # 5. Report target labels that were deliberately left untouched.
    if target_column in cleaned.columns:
        left = int(cleaned[target_column].isna().sum())
        if left:
            log.append(f"Target '{target_column}': {left} missing label(s) "
                       "were NOT imputed (labels must not be guessed). "
                       "Drop or label those rows before training.")

    if not log:
        log.append("No repair actions were selected.")
    return cleaned, log


def dataset_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Headline metrics used for the before/after comparison."""
    cells = max(df.shape[0] * df.shape[1], 1)
    missing = int(df.isna().sum().sum())
    return {
        "Rows": int(df.shape[0]),
        "Columns": int(df.shape[1]),
        "Missing cells": missing,
        "Missing %": round(missing / cells * 100, 2),
        "Duplicate rows": int(df.duplicated().sum()),
    }


def compare_metrics(before: dict[str, Any],
                    after: dict[str, Any],
                    score_before: float,
                    score_after: float) -> pd.DataFrame:
    """Build a before/after table including the health score."""
    rows = []
    for key in before:
        rows.append({"Metric": key, "Before": before[key],
                     "After": after[key],
                     "Change": round(after[key] - before[key], 2)})
    rows.append({"Metric": "Health score", "Before": score_before,
                 "After": score_after,
                 "Change": round(score_after - score_before, 1)})
    return pd.DataFrame(rows)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")
