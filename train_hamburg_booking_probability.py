"""Train a calibrated booking-probability model from Hamburg master data.

The model estimates P(booked = 1) for a billboard/booking decade from data
available at the time of the snapshot.  Fields that reveal the later outcome,
such as ``booked_at``, are deliberately excluded.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from get_data import decade_days


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "datasets" / "hamburg_master.parquet.gzip"
MODEL_FILE = PROJECT_DIR / "models" / "hamburg_booking_probability_model.joblib"
RANDOM_STATE = 42


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create features that are available before the booking outcome is known."""
    features = pd.DataFrame(index=data.index)

    # Commercial and inventory information supplied by the source system.
    features["contacts"] = pd.to_numeric(data["contacts"], errors="coerce")
    features["price"] = pd.to_numeric(data["price"], errors="coerce")
    features["decade"] = pd.to_numeric(data["decade"], errors="coerce")
    # A booking covers the whole decade: 11 days (odd) or 10 days (even), at
    # the same price per day.
    features["decade_days"] = decade_days(features["decade"])
    features["lighting"] = data["lighting"].fillna("unknown").astype(str)
    features["type"] = data["type"].fillna("unknown").astype(str)
    features["town"] = data["town"].fillna("unknown").astype(str)

    # Temporal context: the date of the advertising period and the lead time
    # from the snapshot to that period.  ``booked_at`` is intentionally absent:
    # it would leak the answer into the model.
    termin = pd.to_datetime(data["termin"], errors="coerce")
    checked_at = pd.to_datetime(data["last_checked"], errors="coerce")
    features["lead_days"] = (termin - checked_at).dt.days
    features["termin_month"] = termin.dt.month
    features["termin_day_of_week"] = termin.dt.dayofweek

    # Price per thousand contacts (per decade) is informative even when total
    # reach varies.
    features["price_per_1000_contacts"] = (
        features["price"] * features["decade_days"]
        / features["contacts"].replace(0, np.nan) * 1000
    )
    return features


def make_model(calibration_cv: list[tuple[np.ndarray, np.ndarray]]) -> Pipeline:
    """Build a preprocessing and calibrated random-forest pipeline."""
    numeric_features = [
        "contacts",
        "price",
        "decade",
        "decade_days",
        "lead_days",
        "termin_month",
        "termin_day_of_week",
        "price_per_1000_contacts",
    ]
    categorical_features = ["lighting", "type", "town"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    forest = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=8,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    calibrated_forest = CalibratedClassifierCV(
        estimator=forest,
        method="isotonic",
        cv=calibration_cv,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", calibrated_forest)])


def main() -> None:
    data = pd.read_parquet(DATA_FILE)
    required_columns = {
        "id", "booked", "contacts", "price", "decade", "lighting", "type",
        "town", "termin", "last_checked",
    }
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    X = build_features(data)
    y = data["booked"].eq(1).astype(int)
    groups = data["id"].astype(str)

    if y.nunique() != 2:
        raise ValueError("The target column 'booked' must contain both classes 0 and 1.")

    # A billboard never appears in both sets.  This evaluates whether the model
    # generalizes to new locations instead of memorizing a location's history.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    train_groups = groups.iloc[train_index]

    group_count = train_groups.nunique()
    calibration_splits = min(5, group_count)
    if calibration_splits < 2:
        raise ValueError("At least two distinct billboard IDs are required for calibration.")

    calibration_cv = list(
        GroupKFold(n_splits=calibration_splits).split(X_train, y_train, train_groups)
    )
    model = make_model(calibration_cv)
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]

    print(f"Training rows: {len(X_train):,}; holdout rows: {len(X_test):,}")
    print(f"Booking rate in holdout: {y_test.mean():.2%}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}")
    print(f"PR-AUC: {average_precision_score(y_test, probability):.3f}")
    print(f"Brier score: {brier_score_loss(y_test, probability):.4f} (lower is better)")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns),
            "training_data": str(DATA_FILE),
            "positive_class": "booked = 1",
        },
        MODEL_FILE,
    )
    print(f"Saved calibrated model to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
