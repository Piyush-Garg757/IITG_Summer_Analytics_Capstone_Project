"""
data_stream.py — data I/O, validation & caching utilities.

IIT Guwahati Summer Analytics 2025 — NDVI Land Cover Classification

Responsibilities:
    - Resolve project paths reliably (works from any cwd).
    - Validate raw CSVs before the pipeline runs (schema, dtypes, NaN audit).
    - Cache preprocessed dataframes to data/processed/ for fast reruns.
    - Print concise data quality summaries to stdout.
"""

import os
import hashlib
import pandas as pd
from pathlib import Path

from src.utils import load_data, get_ndvi_cols


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

root = Path(__file__).resolve().parent.parent
raw_dir = root / "data" / "raw"
proc_dir = root / "data" / "processed"

train_csv = root / "hacktrain.csv"
test_csv = root / "hacktest.csv"
sub_csv = root / "submission.csv"
mdl_dir = root / "models"


def ensure_dirs() -> None:
    """Create all required output directories."""
    for d in [raw_dir, proc_dir, mdl_dir]:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------

def _file_hash(path: str, chunk: int = 65536) -> str:
    """Compute MD5 hex digest of a file for cache invalidation."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            blk = f.read(chunk)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def validate(df: pd.DataFrame, name: str = "data") -> dict:
    """
    Run quality checks on a raw dataframe.

    Returns a dict with keys: rows, cols, ndvi_cols, nan_total,
    nan_pct, has_id, has_class, ok.
    """
    cols = get_ndvi_cols(df)
    n = len(df)
    nc = len(cols)
    nan_tot = int(df[cols].isnull().sum().sum())
    nan_pct = round(nan_tot / max(n * nc, 1) * 100, 2)
    has_id = "ID" in df.columns
    has_cls = "class" in df.columns

    ok = has_id and nc == 27

    info = {
        "name": name,
        "rows": n,
        "cols": len(df.columns),
        "ndvi_cols": nc,
        "nan_total": nan_tot,
        "nan_pct": nan_pct,
        "has_id": has_id,
        "has_class": has_cls,
        "ok": ok,
    }

    tag = "OK" if ok else "WARN"
    print(f"[{tag}] {name}: {n} rows, {nc} ndvi cols, "
          f"{nan_tot} nan ({nan_pct}%)")

    if not has_id:
        print(f"  ⚠  missing 'ID' column in {name}")
    if nc != 27:
        print(f"  ⚠  expected 27 ndvi columns, found {nc}")

    return info


# ---------------------------------------------------------------------------
# Processed data caching
# ---------------------------------------------------------------------------

def _cache_path(src: str) -> Path:
    """Derive a deterministic cache filename from source CSV path."""
    name = Path(src).stem
    h = _file_hash(src)[:8]
    return proc_dir / f"{name}_processed_{h}.csv"


def load_or_preprocess(path: str, preprocess_fn) -> pd.DataFrame:
    """
    Load preprocessed data from cache if available; otherwise run
    the full preprocessing pipeline and cache the result.

    Parameters
    ----------
    path          : Path to the raw CSV.
    preprocess_fn : callable(df) -> df — the full preprocessing pipeline.

    Returns
    -------
    Preprocessed dataframe.
    """
    ensure_dirs()
    cp = _cache_path(path)

    if cp.exists():
        print(f"[CACHE] loading {cp.name}")
        return pd.read_csv(cp)

    print(f"[PROC] preprocessing {Path(path).name} ...")
    df = load_data(path)
    df = preprocess_fn(df)
    df.to_csv(cp, index=False)
    print(f"[CACHE] saved -> {cp.name}")
    return df


# ---------------------------------------------------------------------------
# Data summary report
# ---------------------------------------------------------------------------

def summarise(df: pd.DataFrame, name: str = "data") -> None:
    """Print a concise data quality report to stdout."""
    cols = get_ndvi_cols(df)
    fcols = [c for c in df.columns if c.startswith("f_")]

    print(f"\n{'=' * 50}")
    print(f" data summary: {name}")
    print(f"{'=' * 50}")
    print(f"  rows           : {len(df)}")
    print(f"  total columns  : {len(df.columns)}")
    print(f"  ndvi columns   : {len(cols)}")
    print(f"  eng. features  : {len(fcols)}")

    if "class" in df.columns:
        vc = df["class"].value_counts()
        print(f"  classes        : {len(vc)}")
        ratio = vc.max() / max(vc.min(), 1)
        print(f"  imbalance      : {ratio:.0f}x (max/min)")
        for cls, cnt in vc.items():
            print(f"    {cls:12s} : {cnt}")

    nan_cnt = int(df[cols].isnull().sum().sum())
    print(f"  remaining nan  : {nan_cnt}")

    if cols:
        vals = df[cols].values
        print(f"  ndvi range     : [{vals.min():.1f}, {vals.max():.1f}]")
        print(f"  ndvi mean      : {vals.mean():.1f}")

    print(f"{'=' * 50}\n")


# ---------------------------------------------------------------------------
# Submission helpers
# ---------------------------------------------------------------------------

def save_submission(ids, labels, path: str = None) -> pd.DataFrame:
    """Create and save the competition submission CSV."""
    if path is None:
        path = str(sub_csv)

    sub = pd.DataFrame({"ID": ids, "class": labels})
    sub.to_csv(path, index=False)

    print(f"\n[SUB] submission saved -> {path}")
    print(f"      rows  : {len(sub)}")
    print(f"      size  : {os.path.getsize(path)} bytes")
    print(f"      dist  :")
    for cls, cnt in sub["class"].value_counts().items():
        print(f"        {cls:12s} : {cnt}")

    return sub
