"""
analyzer.py - read-only analysis logic for DataSleuth.

Nothing in this module modifies the DataFrame it receives. It provides:
  * CSV loading / validation
  * Dataset Explorer helpers (column types, statistics)
  * Data Detective checks (missing, duplicates, IQR outliers, constant
    columns, inconsistent categorical formatting)
  * A transparent Dataset Health Score
  * A heuristic ML Readiness assessment
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

# --------------------------------------------------------------------------
# Tunable thresholds (kept in one place so the logic stays transparent)
# --------------------------------------------------------------------------
IQR_MULTIPLIER = 1.5             # classic Tukey fences
MIN_ROWS_FOR_OUTLIERS = 4        # need a few values for quartiles to make sense
HIGH_CARDINALITY_ABS = 50        # more unique values than this is "high"
HIGH_CARDINALITY_RATIO = 0.5     # ...or unique values / rows above this
CLASSIFICATION_MAX_CLASSES = 20  # numeric targets with <= this many values
LEAKAGE_CORR_THRESHOLD = 0.95    # |correlation| with target
LEAKAGE_PURITY_THRESHOLD = 0.99  # categorical feature almost determines target
MAX_FILE_MB = 200

# Health-score weights (maximum penalty points, total = 100)
W_MISSING = 40
W_DUPLICATES = 20
W_ISSUES = 40


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------
def load_csv(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Read an uploaded CSV (file-like object with .name / .getvalue()).

    Returns (dataframe, None) on success or (None, error_message) on failure.
    """
    name = getattr(uploaded_file, "name", "") or ""
    if not name.lower().endswith(".csv"):
        return None, "Unsupported file type. Please upload a .csv file."

    raw = uploaded_file.getvalue()
    if raw is None or len(raw) == 0:
        return None, "The uploaded file is empty."
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        return None, f"File is larger than {MAX_FILE_MB} MB."

    df = None
    last_error = "unknown error"
    # Try the most common encodings in order.
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            # sep=None lets pandas sniff the delimiter (comma, semicolon, tab)
            df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python",
                             encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = str(exc)
        except pd.errors.EmptyDataError:
            return None, "The file contains no data."
        except (pd.errors.ParserError, csv.Error) as exc:
            return None, f"Could not parse the CSV file: {exc}"
        except Exception as exc:  # defensive: never crash the UI
            return None, f"Could not read the file: {exc}"

    if df is None:
        return None, f"Could not decode the file ({last_error})."
    if df.shape[1] == 0 or df.shape[0] == 0:
        return None, "The CSV has no data rows or no columns."

    # Normalise header names to trimmed strings
    # (pandas already renames repeated headers to "a", "a.1", ... so names
    # stay unique)
    df.columns = [str(c).strip() for c in df.columns]
    return df, None


# --------------------------------------------------------------------------
# Column type helpers
# --------------------------------------------------------------------------
def column_kind(series: pd.Series) -> str:
    """Classify a column as Numeric, Boolean, Datetime or Categorical."""
    if ptypes.is_bool_dtype(series):
        return "Boolean"
    if ptypes.is_numeric_dtype(series):
        return "Numeric"
    if ptypes.is_datetime64_any_dtype(series):
        return "Datetime"
    return "Categorical"


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if column_kind(df[c]) == "Numeric"]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if column_kind(df[c]) == "Categorical"]


# --------------------------------------------------------------------------
# Dataset Explorer
# --------------------------------------------------------------------------
def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, kind, non-null, missing, unique."""
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "Column": col,
            "Pandas dtype": str(s.dtype),
            "Kind": column_kind(s),
            "Non-null": int(s.notna().sum()),
            "Missing": int(s.isna().sum()),
            "Missing %": round(float(s.isna().mean() * 100), 2),
            "Unique": int(s.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def numeric_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric columns (empty frame if none)."""
    cols = numeric_columns(df)
    if not cols:
        return pd.DataFrame()
    return df[cols].describe().T.round(3)


def categorical_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for categorical columns (empty frame if none)."""
    cols = categorical_columns(df)
    if not cols:
        return pd.DataFrame()
    return df[cols].astype("object").describe().T.astype(str)


# --------------------------------------------------------------------------
# Data Detective checks
# --------------------------------------------------------------------------
def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Columns that contain missing values, sorted by missing count."""
    counts = df.isna().sum()
    out = pd.DataFrame({
        "Column": list(counts.index),
        "Missing": counts.values.astype(int),
        "Missing %": (counts.values / max(len(df), 1) * 100).round(2),
    })
    out = out[out["Missing"] > 0].sort_values("Missing", ascending=False)
    return out.reset_index(drop=True)


def duplicate_rows(df: pd.DataFrame) -> dict[str, Any]:
    """Count exact duplicate rows (every repeat after the first occurrence)."""
    count = int(df.duplicated(keep="first").sum())
    return {
        "count": count,
        "percent": round(count / max(len(df), 1) * 100, 2),
        # every row that belongs to a duplicated group, for display
        "rows": df[df.duplicated(keep=False)],
    }


def iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Detect outliers per numeric column with the IQR (Tukey fence) rule."""
    cols = ["Column", "Outliers", "Outlier %", "Lower fence", "Upper fence",
            "Min", "Max"]
    rows = []
    for col in numeric_columns(df):
        s = df[col].dropna()
        if len(s) < MIN_ROWS_FOR_OUTLIERS:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:  # no spread -> fences are meaningless
            continue
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr
        count = int(((s < lower) | (s > upper)).sum())
        if count > 0:
            rows.append({
                "Column": col,
                "Outliers": count,
                "Outlier %": round(count / len(s) * 100, 2),
                "Lower fence": round(float(lower), 3),
                "Upper fence": round(float(upper), 3),
                "Min": round(float(s.min()), 3),
                "Max": round(float(s.max()), 3),
            })
    return pd.DataFrame(rows, columns=cols)


def outlier_mask(series: pd.Series) -> pd.Series:
    """Boolean mask of IQR outliers for plotting (all False if undefined)."""
    s = series.dropna()
    if len(s) < MIN_ROWS_FOR_OUTLIERS:
        return pd.Series(False, index=series.index)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    return (series < q1 - IQR_MULTIPLIER * iqr) | (series > q3 + IQR_MULTIPLIER * iqr)


def constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Columns with at most one distinct non-null value."""
    rows = []
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.nunique() <= 1:
            value = non_null.iloc[0] if len(non_null) else "(all missing)"
            rows.append({"Column": col, "Constant value": str(value)})
    return pd.DataFrame(rows, columns=["Column", "Constant value"])


def _normalise_label(value: Any) -> str:
    """Lower-case, trim and collapse whitespace/underscores/hyphens."""
    return re.sub(r"[\s_\-]+", " ", str(value).strip().lower())


def inconsistent_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Find categorical values that differ only by case/spacing/separators.

    Example: "New York", "new york " and "NEW-YORK" are one real category.
    """
    rows = []
    for col in categorical_columns(df):
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        groups: dict[str, set[str]] = {}
        for v in values.unique():
            groups.setdefault(_normalise_label(v), set()).add(v)
        bad = [v for v in groups.values() if len(v) > 1]
        if bad:
            examples = "; ".join(
                " | ".join(repr(x) for x in sorted(variants))
                for variants in bad[:3])
            rows.append({"Column": col, "Inconsistent groups": len(bad),
                         "Examples": examples})
    return pd.DataFrame(rows, columns=["Column", "Inconsistent groups",
                                       "Examples"])


def run_detective(df: pd.DataFrame) -> dict[str, Any]:
    """Run every Data Detective check and bundle the results."""
    return {
        "missing": missing_values(df),
        "duplicates": duplicate_rows(df),
        "outliers": iqr_outliers(df),
        "constant": constant_columns(df),
        "inconsistent": inconsistent_categories(df),
        "total_missing_cells": int(df.isna().sum().sum()),
    }


ISSUE_COLUMNS = ["Severity", "Issue", "Column", "Details", "Recommendation"]


def issues_table(findings: dict[str, Any]) -> pd.DataFrame:
    """Flatten Data Detective findings into one issue table with advice."""
    rows = []
    for _, r in findings["missing"].iterrows():
        pct = r["Missing %"]
        sev = "High" if pct >= 30 else "Medium" if pct >= 5 else "Low"
        rows.append({
            "Severity": sev, "Issue": "Missing values", "Column": r["Column"],
            "Details": f"{r['Missing']} missing ({pct}%)",
            "Recommendation": "Fill with median (numeric) or mode "
                              "(categorical) in Auto-Repair, or drop the "
                              "column if it is mostly empty."})
    dups = findings["duplicates"]
    if dups["count"] > 0:
        rows.append({
            "Severity": "Medium", "Issue": "Duplicate rows", "Column": "(all)",
            "Details": f"{dups['count']} duplicate rows ({dups['percent']}%)",
            "Recommendation": "Remove duplicates in Auto-Repair."})
    for _, r in findings["outliers"].iterrows():
        rows.append({
            "Severity": "Medium" if r["Outlier %"] >= 5 else "Low",
            "Issue": "IQR outliers", "Column": r["Column"],
            "Details": f"{r['Outliers']} value(s) outside "
                       f"[{r['Lower fence']}, {r['Upper fence']}]",
            "Recommendation": "Review manually - outliers may be valid. "
                              "DataSleuth never removes them automatically."})
    for _, r in findings["constant"].iterrows():
        rows.append({
            "Severity": "Medium", "Issue": "Constant column",
            "Column": r["Column"],
            "Details": f"Only one value: {r['Constant value']}",
            "Recommendation": "Consider removing the column; it carries no "
                              "information."})
    for _, r in findings["inconsistent"].iterrows():
        rows.append({
            "Severity": "Medium", "Issue": "Inconsistent categories",
            "Column": r["Column"],
            "Details": f"{r['Inconsistent groups']} group(s): {r['Examples']}",
            "Recommendation": "Standardise case/spacing at the data source "
                              "(not changed by Auto-Repair)."})
    return pd.DataFrame(rows, columns=ISSUE_COLUMNS)


# --------------------------------------------------------------------------
# Dataset Health Score
# --------------------------------------------------------------------------
def health_score(df: pd.DataFrame,
                 findings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Transparent score out of 100.

    Start at 100 and subtract penalties:
      * Missing values (max 40): 2 points per 1% of missing cells.
      * Duplicate rows (max 20): 2 points per 1% of duplicate rows.
      * Quality issues (max 40): 5 per constant column,
                                 3 per column with inconsistent categories,
                                 2 per column containing outliers.
    """
    if findings is None:
        findings = run_detective(df)

    total_cells = max(df.shape[0] * df.shape[1], 1)
    missing_pct = findings["total_missing_cells"] / total_cells * 100
    dup_pct = findings["duplicates"]["percent"]
    n_const = len(findings["constant"])
    n_incons = len(findings["inconsistent"])
    n_outlier = len(findings["outliers"])

    p_missing = min(W_MISSING, missing_pct * 2)
    p_dups = min(W_DUPLICATES, dup_pct * 2)
    p_issues = min(W_ISSUES, 5 * n_const + 3 * n_incons + 2 * n_outlier)

    score = max(0.0, 100 - p_missing - p_dups - p_issues)
    if score >= 90:
        label = "Excellent"
    elif score >= 75:
        label = "Good"
    elif score >= 50:
        label = "Fair"
    else:
        label = "Poor"

    breakdown = pd.DataFrame([
        {"Component": "Missing values",
         "Measured": f"{missing_pct:.2f}% of cells",
         "Rule": "2 pts per 1%", "Max penalty": W_MISSING,
         "Penalty": round(p_missing, 2)},
        {"Component": "Duplicate rows", "Measured": f"{dup_pct:.2f}% of rows",
         "Rule": "2 pts per 1%", "Max penalty": W_DUPLICATES,
         "Penalty": round(p_dups, 2)},
        {"Component": "Quality issues",
         "Measured": f"{n_const} constant, {n_incons} inconsistent, "
                     f"{n_outlier} outlier column(s)",
         "Rule": "5 / 3 / 2 pts per column", "Max penalty": W_ISSUES,
         "Penalty": round(p_issues, 2)},
    ])
    return {"score": round(score, 1), "label": label, "breakdown": breakdown,
            "missing_pct": round(missing_pct, 2)}


# --------------------------------------------------------------------------
# ML Readiness (heuristic)
# --------------------------------------------------------------------------
ML_COLUMNS = ["Severity", "Check", "Column", "Details", "Recommendation"]


def _is_classification(target: pd.Series) -> bool:
    """Heuristic: treat the task as classification for few discrete values."""
    if column_kind(target) in ("Categorical", "Boolean"):
        return True
    return target.nunique(dropna=True) <= CLASSIFICATION_MAX_CLASSES


def _issue(severity: str, check: str, column: str, details: str,
           recommendation: str) -> dict:
    return {"Severity": severity, "Check": check, "Column": column,
            "Details": details, "Recommendation": recommendation}


def ml_readiness(df: pd.DataFrame, target: str) -> dict[str, Any]:
    """Heuristic ML-readiness assessment for the chosen target column.

    These checks are rules of thumb; they cannot prove a dataset is (or is
    not) suitable for modelling.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    issues: list[dict] = []
    n_rows = len(df)
    y = df[target]
    features = [c for c in df.columns if c != target]
    result: dict[str, Any] = {"target": target, "class_distribution": None,
                              "task_type": "Unknown"}

    # 1. Missing target values
    miss_t = int(y.isna().sum())
    if miss_t > 0:
        issues.append(_issue(
            "High", "Missing target values", target,
            f"{miss_t} rows ({miss_t / max(n_rows, 1) * 100:.2f}%) have no "
            "target value.",
            "Drop or label these rows before training; do not impute the "
            "target."))

    y_valid = y.dropna()
    if y_valid.empty:
        issues.append(_issue("High", "Empty target", target,
                             "Target has no usable values.",
                             "Choose a different target column."))
        result["issues"] = pd.DataFrame(issues, columns=ML_COLUMNS)
        result["verdict"] = "Not ready"
        return result

    # 2. Task type and class imbalance
    if y_valid.nunique() <= 1:
        issues.append(_issue("High", "Single-valued target", target,
                             "Target has only one distinct value.",
                             "A model cannot learn from a constant target."))
    elif _is_classification(y_valid):
        result["task_type"] = "Classification"
        dist = y_valid.astype(str).value_counts()
        result["class_distribution"] = dist
        share = dist / dist.sum() * 100
        minority = float(share.min())
        ratio = float(dist.max() / dist.min())
        detail = (f"Smallest class '{share.idxmin()}' is {minority:.1f}% of "
                  f"labelled rows (majority:minority = {ratio:.1f}:1).")
        if minority < 10:
            issues.append(_issue(
                "High", "Class imbalance", target, detail,
                "Consider stratified splits, class weights, resampling and "
                "metrics such as F1 or PR-AUC instead of accuracy."))
        elif minority < 20 or ratio >= 3:
            issues.append(_issue(
                "Medium", "Class imbalance", target, detail,
                "Use stratified splits and check per-class metrics."))
    else:
        result["task_type"] = "Regression"

    # 3. Constant features
    for col in features:
        if df[col].dropna().nunique() <= 1:
            issues.append(_issue(
                "Medium", "Constant feature", col,
                "Feature has at most one distinct value.",
                "Remove it - it provides no predictive signal."))

    # 4. High-cardinality categorical features
    for col in categorical_columns(df[features]):
        nun = int(df[col].nunique(dropna=True))
        ratio = nun / max(n_rows, 1)
        if nun > HIGH_CARDINALITY_ABS or (nun > 10 and ratio > HIGH_CARDINALITY_RATIO):
            issues.append(_issue(
                "Medium", "High-cardinality categorical", col,
                f"{nun} unique values ({ratio * 100:.1f}% of rows).",
                "One-hot encoding would create many columns; consider "
                "dropping identifiers, grouping rare values or frequency "
                "encoding."))

    # 5. Heuristic leakage warnings (reported only, never auto-removed)
    issues.extend(_leakage_warnings(df, target, features, result["task_type"]))

    result["issues"] = pd.DataFrame(issues, columns=ML_COLUMNS)
    highs = sum(1 for i in issues if i["Severity"] == "High")
    meds = sum(1 for i in issues if i["Severity"] == "Medium")
    result["verdict"] = ("Not ready" if highs
                         else "Needs attention" if meds else "Looks ready")
    return result


def _leakage_warnings(df: pd.DataFrame, target: str, features: list[str],
                      task_type: str) -> list[dict]:
    """Heuristic leakage candidates.

    Flags a feature when (a) its name overlaps the target name, (b) it is
    almost perfectly correlated with the target, or (c) a categorical
    feature nearly determines a categorical target.
    """
    warnings: list[dict] = []
    y = df[target]
    t_name = target.lower()

    # Numeric view of the target (numeric targets, or binary labels)
    y_num = None
    if column_kind(y) == "Numeric":
        y_num = y.astype(float)
    elif y.dropna().nunique() == 2:
        codes, _ = pd.factorize(y)
        y_num = pd.Series(codes, index=y.index).where(y.notna())

    for col in features:
        s = df[col]
        reasons = []

        # a) name overlap (e.g. target "churn" vs feature "churn_score")
        f_name = col.lower()
        if len(f_name) >= 3 and len(t_name) >= 3 and (
                t_name in f_name or f_name in t_name):
            reasons.append("name closely matches the target")

        # b) near-perfect linear relationship with the target
        if y_num is not None and column_kind(s) in ("Numeric", "Boolean"):
            pair = pd.DataFrame({"x": s.astype(float), "y": y_num}).dropna()
            if (len(pair) >= 3 and pair["x"].nunique() > 1
                    and pair["y"].nunique() > 1):
                corr = pair["x"].corr(pair["y"])
                if pd.notna(corr) and abs(corr) >= LEAKAGE_CORR_THRESHOLD:
                    reasons.append(f"correlation with target = {corr:.3f}")

        # c) categorical feature that (almost) determines a class target
        if column_kind(s) == "Categorical" and task_type == "Classification":
            if _determines_target(s, y):
                reasons.append("category values almost fully determine "
                               "the target")

        if reasons:
            warnings.append(_issue(
                "High", "Possible leakage (heuristic)", col,
                "; ".join(reasons).capitalize() + ".",
                "Verify this feature would be available at prediction time. "
                "DataSleuth does not remove it automatically."))
    return warnings


def _determines_target(feature: pd.Series, target: pd.Series) -> bool:
    """True if a categorical feature's values (almost) fix the target class.

    Skipped for near-unique features (e.g. IDs), which trivially "determine"
    anything but are a cardinality problem rather than leakage.
    """
    valid = feature.notna() & target.notna()
    pair = pd.DataFrame({"x": feature[valid].astype(str),
                         "y": target[valid].astype(str)})
    n_unique = pair["x"].nunique()
    if len(pair) < 10 or n_unique <= 1:
        return False
    if n_unique > HIGH_CARDINALITY_ABS or n_unique >= len(pair) * 0.5:
        return False
    # share of rows explained by the most common target within each category
    purity = pair.groupby("x")["y"].agg(
        lambda g: g.value_counts().iloc[0]).sum() / len(pair)
    baseline = pair["y"].value_counts(normalize=True).iloc[0]
    return purity >= LEAKAGE_PURITY_THRESHOLD and baseline < LEAKAGE_PURITY_THRESHOLD
