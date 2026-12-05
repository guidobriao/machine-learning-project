from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from utils import parse_input_dataframe, transform_feature_matrix


def load_model(model_path: str | Path) -> dict[str, Any]:
    """Return the fitted predictor and plain numerical preprocessing state."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: dict[str, Any], day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    """Return a finite NumPy array of shape (1,) with class label in {0, 1, 2, 3}."""
    if not isinstance(day_and_lag_features_df, pd.DataFrame) or day_and_lag_features_df.empty:
        raise ValueError("day_and_lag_features_df must be a non-empty pandas DataFrame")

    df_copy = day_and_lag_features_df.copy(deep=True)
    if "Date" in df_copy.columns:
        df_copy["Date"] = pd.to_datetime(df_copy["Date"], errors="coerce")
        sort_cols = ["Date", "spatial_cluster"] if "spatial_cluster" in df_copy.columns else ["Date"]
        df_copy = df_copy.sort_values(sort_cols).reset_index(drop=True)

    X = transform_feature_matrix(
        df_copy,
        medians=np.asarray(model["medians"], dtype=float),
        mean=np.asarray(model["scaler_mean"], dtype=float),
        scale=np.asarray(model["scaler_scale"], dtype=float),
        feature_set=str(model.get("feature_set", "fe_focused_windows")),
    )

    estimator = model["estimator"]
    probs = np.asarray(estimator.predict_proba(X), dtype=float)
    class_weights = np.asarray(model.get("class_multipliers", np.ones(probs.shape[1])), dtype=float)
    weighted_probs = probs * class_weights[None, :]

    classes = np.asarray(model.get("classes", [0, 1, 2, 3]), dtype=int)
    pred_idx = int(np.argmax(weighted_probs[-1]))
    pred_label = int(classes[pred_idx])

    out = np.asarray([pred_label], dtype=int)
    if out.shape != (1,) or pred_label not in {0, 1, 2, 3}:
        raise ValueError(f"Invalid prediction output: {out}")
    return out


def predict_from_xlsx(model: dict[str, Any], xlsx_path: str | Path) -> np.ndarray:
    """Helper to parse an .xlsx file (without requiring PN) and run prediction."""
    df = parse_input_dataframe(xlsx_path)
    return predict(model, df)
