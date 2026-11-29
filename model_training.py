"""
Historical training & validation for the signal model.
Run manually or on a schedule after enough closed trades are logged.
"""

from __future__ import annotations
import csv
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np

from config import TRADE_LOG_PATH, ML_MODEL_PATH, MIN_SAMPLES_TRAIN, FEATURE_HISTORY_PATH
from ml_engine import FEATURE_KEYS

logger = logging.getLogger("model_training")

try:
    import xgboost as xgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import roc_auc_score, brier_score_loss
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    logger.warning("sklearn / xgboost missing – training disabled")


def load_trade_log(path: Path = TRADE_LOG_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Return X (features), y (1 if profitable trade). Chronological order."""
    if not path.exists():
        return np.empty((0, len(FEATURE_KEYS))), np.empty(0)

    rows = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                feats = [float(row.get(k, 0) or 0) for k in FEATURE_KEYS]
                pnl = float(row.get("pnl", 0) or 0)
                y = 1.0 if pnl > 0 else 0.0
                rows.append((feats, y))
            except Exception:
                continue

    if not rows:
        return np.empty((0, len(FEATURE_KEYS))), np.empty(0)

    X = np.array([r[0] for r in rows], dtype=np.float32)
    y = np.array([r[1] for r in rows], dtype=np.float32)
    return X, y


def train_model(min_samples: int = MIN_SAMPLES_TRAIN) -> Optional[str]:
    if not HAS_SKLEARN:
        return "Dependencies missing"

    X, y = load_trade_log()
    n = len(y)
    if n < min_samples:
        return f"Not enough samples ({n} < {min_samples})"

    # Chronological split – no shuffle
    split = int(n * 0.75)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=FEATURE_KEYS)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=FEATURE_KEYS)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 4,
        "eta": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "lambda": 1.2,
        "verbosity": 0,
    }

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=180,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=25,
        verbose_eval=False,
    )

    # Validation metrics
    proba = model.predict(dval)
    try:
        auc = roc_auc_score(y_val, proba) if len(np.unique(y_val)) > 1 else float("nan")
        brier = brier_score_loss(y_val, proba)
    except Exception:
        auc, brier = float("nan"), float("nan")

    out = Path(ML_MODEL_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out))

    msg = f"Trained on {n} samples | val AUC={auc:.3f} Brier={brier:.3f} → {out}"
    logger.info(msg)
    print(msg)
    return msg


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(train_model())