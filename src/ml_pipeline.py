"""
ml_pipeline.py — model training, tuning & evaluation.

IIT Guwahati Summer Analytics 2025 — NDVI Land Cover Classification

Model   : Multiclass logistic regression (only).
Tuning  : Randomised search over L1/L2 regularisation and C.
Balance : Handled via class_weight='balanced'.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score
from scipy.stats import uniform

from src.utils import load_data, preprocess


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare(train_path: str, test_path: str) -> tuple:
    """
    Load raw CSVs, preprocess, and split into features / labels.

    Returns
    -------
    x_tr  : Training feature matrix (np.ndarray).
    y_tr  : Encoded training labels (np.ndarray).
    x_te  : Test feature matrix (np.ndarray).
    ids   : Test IDs for submission (np.ndarray).
    le    : Fitted LabelEncoder.
    scl   : Fitted StandardScaler.
    fcols : Feature column names used.
    """
    tr = preprocess(load_data(train_path))
    te = preprocess(load_data(test_path))

    fcols = sorted(c for c in tr.columns if c.startswith("f_"))

    le = LabelEncoder()
    y_tr = le.fit_transform(tr["class"])

    scl = StandardScaler()
    x_tr = scl.fit_transform(tr[fcols].values)
    x_te = scl.transform(te[fcols].values)

    ids = te["ID"].values

    return x_tr, y_tr, x_te, ids, le, scl, fcols


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

def tune(x: np.ndarray, y: np.ndarray,
         n_iter: int = 80) -> LogisticRegression:
    """
    Randomised search over logistic regression hyperparameters.

    Search space:
        penalty : L1, L2
        C       : Uniform [1e-3, 1e+3]
        solver  : saga (supports both L1 & L2, scales well)
    """
    mdl = LogisticRegression(
        multi_class="multinomial",
        class_weight="balanced",
        random_state=42,
        max_iter=5000,
    )

    params = {
        "penalty": ["l1", "l2"],
        "C": uniform(loc=0.001, scale=999.999),
        "solver": ["saga"],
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

    print(f"\n[OK] best f1_macro: {search.best_score_:.4f}")
    print(f"     best params : {search.best_params_}")

    return search.best_estimator_


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(mdl, x: np.ndarray, y: np.ndarray, le) -> dict:
    """Print classification report and return a dict of metrics."""
    pred = mdl.predict(x)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")

    print("\n-- train metrics --")
    print(f"accuracy : {acc:.4f}")
    print(f"f1_macro : {f1:.4f}\n")
    print(classification_report(y, pred, target_names=le.classes_))

    return {"acc": acc, "f1": f1}


# ---------------------------------------------------------------------------
# Predict & save submission
# ---------------------------------------------------------------------------

def predict_and_save(mdl, x_te: np.ndarray,
                     ids: np.ndarray, le,
                     out_path: str) -> pd.DataFrame:
    """Generate predictions and write the submission CSV."""
    pred = mdl.predict(x_te)
    labels = le.inverse_transform(pred)

    sub = pd.DataFrame({"ID": ids, "class": labels})
    sub.to_csv(out_path, index=False)
    print(f"\n[OK] submission saved -> {out_path}  ({len(sub)} rows)")
    return sub


# ---------------------------------------------------------------------------
# Save model artefacts
# ---------------------------------------------------------------------------

def save_artefacts(mdl, scl, le, mdl_dir: str) -> None:
    """Persist trained model, scaler, and label encoder to disk."""
    d = Path(mdl_dir)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(mdl, d / "logistic_model.pkl")
    joblib.dump(scl, d / "scaler.pkl")
    joblib.dump(le, d / "label_encoder.pkl")
    print(f"[OK] artefacts saved -> {d}/")
