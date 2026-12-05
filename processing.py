"""Engineering data processing: ingest -> clean -> validate -> summarise."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_results(folder: str | Path, pattern: str = "*.csv") -> pd.DataFrame:
    """Concatenate every result file (CSV or JSON) in `folder`, tagging each row with its source."""
    folder = Path(folder)
    frames = []
    for f in sorted(folder.glob(pattern)):
        df = pd.read_csv(f)
        df["source"] = f.name
        frames.append(df)
    for f in sorted(folder.glob("*.json")):
        df = pd.DataFrame(json.loads(f.read_text()))
        df["source"] = f.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No result files in {folder}")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame, columns: list[str], z_thresh: float = 6.0) -> tuple[pd.DataFrame, dict]:
    """Drop non-finite rows and robust outliers (modified z-score using MAD). Returns (clean_df, log)."""
    n0 = len(df)
    out = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns).drop_duplicates()
    n_nan = n0 - len(out)
    mask = np.ones(len(out), dtype=bool)
    for c in columns:
        x = out[c].to_numpy(float)
        if np.all(x > 0):            # engineering responses are skewed / power-law: test in log space
            x = np.log(x)
        med = np.median(x)
        mad = np.median(np.abs(x - med)) or 1e-30
        mask &= np.abs(0.6745 * (x - med) / mad) < z_thresh
    n_out = int((~mask).sum())
    return out[mask].reset_index(drop=True), {"rows_in": n0, "dropped_nonfinite_or_duplicate": n_nan, "dropped_outliers": n_out,
                                              "rows_out": int(mask.sum())}


def check_limits(df: pd.DataFrame, limits: dict[str, tuple[float | None, float | None]]) -> pd.DataFrame:
    """Boolean pass/fail table against (min, max) limits - e.g. stress <= yield / safety_factor."""
    res = pd.DataFrame(index=df.index)
    for col, (lo, hi) in limits.items():
        ok = pd.Series(True, index=df.index)
        if lo is not None: ok &= df[col] >= lo
        if hi is not None: ok &= df[col] <= hi
        res[f"{col}_ok"] = ok
    res["all_ok"] = res.all(axis=1)
    return res


def summarise(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    s = df[columns].describe(percentiles=[0.05, 0.5, 0.95]).T
    s["cv"] = s["std"] / s["mean"].abs()
    return s


def to_si_check(df: pd.DataFrame, expected_ranges: dict[str, tuple[float, float]]) -> list[str]:
    """Heuristic unit sanity check: warn if a column's median lies outside the expected SI range."""
    warnings = []
    for c, (lo, hi) in expected_ranges.items():
        med = float(df[c].median())
        if not (lo <= med <= hi):
            warnings.append(f"{c}: median {med:.3g} outside expected SI range [{lo:g}, {hi:g}] - check units")
    return warnings
