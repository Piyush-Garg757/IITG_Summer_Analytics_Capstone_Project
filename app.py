"""
app.py — single entry point for the NDVI land cover classification pipeline.

IIT Guwahati Summer Analytics 2025

Usage:
    python app.py
    python app.py --n_iter 120
    python app.py --no-cache
"""

import sys
import os
import argparse
import warnings

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root)

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score
from scipy.stats import uniform

from src.utils import load_data, preprocess
from src.data_stream import (
    validate, load_or_preprocess, summarise,
    save_submission, ensure_dirs,
    train_csv, test_csv, sub_csv, mdl_dir,
)


def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="NDVI Land Cover Classifier — Logistic Regression"
    )
    parser.add_argument(
        "--n_iter", type=int, default=80,
        help="number of randomised search iterations (default: 80)",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="skip preprocessed data cache, force recompute",
    )
    return parser.parse_args()


def run() -> None:
    """Execute the end-to-end training and prediction pipeline."""
    args = _parse_args()
    n_iter: int = args.n_iter
    use_cache = not args.no_cache

    print("=" * 55)
    print(" NDVI Land Cover Classifier — Logistic Regression")
    print(" IIT Guwahati Summer Analytics 2025")
    print("=" * 55)

    ensure_dirs()

    # Step 1 — validate raw data
    print("\n[1/5] validating raw data ...")
    tr_raw = load_data(str(train_csv))
    te_raw = load_data(str(test_csv))
    validate(tr_raw, "hacktrain")
    validate(te_raw, "hacktest")

    # Step 2 — preprocess (impute → denoise → features)
    print("\n[2/5] preprocessing (impute → denoise → features) ...")
    if use_cache:
        tr = load_or_preprocess(str(train_csv), preprocess)
        te = load_or_preprocess(str(test_csv), preprocess)
    else:
        tr = preprocess(load_data(str(train_csv)))
        te = preprocess(load_data(str(test_csv)))

    summarise(tr, "train (processed)")
    summarise(te, "test (processed)")

    fcols = sorted(c for c in tr.columns if c.startswith("f_"))
    le = LabelEncoder()
    y = le.fit_transform(tr["class"])

    scl = StandardScaler()
    x = scl.fit_transform(tr[fcols].values)
    xt = scl.transform(te[fcols].values)
    ids = te["ID"].values

    print(f"  features : {len(fcols)}")
    print(f"  x_train  : {x.shape}")
    print(f"  x_test   : {xt.shape}")

    # Step 3 — hyperparameter search
    print(f"\n[3/5] hyperparameter search ({n_iter} iters × 5 folds) ...")

    mdl = LogisticRegression(
        multi_class="multinomial",
        class_weight="balanced",
        random_state=42,
        max_iter=5000,
        solver="saga",
    )

    params = {
        "penalty": ["l1", "l2"],
        "C": uniform(loc=0.001, scale=999.999),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=mdl,
        param_distributions=params,
        n_iter=n_iter,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=42,
        refit=True,
    )
    search.fit(x, y)
    best = search.best_estimator_
    print(f"\n[OK] best f1_macro (cv): {search.best_score_:.4f}")
    print(f"     best params      : {search.best_params_}")

    # Step 4 — evaluate on training set
    print("\n[4/5] evaluation ...")
    pred = best.predict(x)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    print(f"  accuracy : {acc:.4f}")
    print(f"  f1_macro : {f1:.4f}\n")
    print(classification_report(y, pred, target_names=le.classes_))

    # Step 5 — predict & save
    print("[5/5] generating submission ...")
    pred_te = best.predict(xt)
    labels = le.inverse_transform(pred_te)
    save_submission(ids, labels, str(sub_csv))

    mdl_path = str(mdl_dir)
    os.makedirs(mdl_path, exist_ok=True)
    joblib.dump(best, os.path.join(mdl_path, "logistic_model.pkl"))
    joblib.dump(scl, os.path.join(mdl_path, "scaler.pkl"))
    joblib.dump(le, os.path.join(mdl_path, "label_encoder.pkl"))
    print(f"\n[OK] model artefacts -> {mdl_path}/")
    print(f"     files: {os.listdir(mdl_path)}")
    print("\n" + "=" * 55)
    print(" PIPELINE COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    run()