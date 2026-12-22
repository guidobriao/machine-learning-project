"""Prediction entry point for Task 2; self-contained, no shared state.

``predict`` accepts the released lag-feature frame for exactly one day and
returns a NumPy array of shape ``(1,)`` whose single element is in {0, 1, 2, 3}.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ``my_model.py`` is imported by the grader from an arbitrary working directory,
# so the sibling helpers must be importable without relying on ``sys.path[0]``.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from utils import parse_input_dataframe, transform_feature_matrix

VALID_LABELS = frozenset({0, 1, 2, 3})


def load_model(model_path: str | Path) -> dict[str, Any]:
    """Load the pickled artifact: estimator + plain preprocessing arrays."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: dict[str, Any], day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    """Return a finite array of shape (1,) with the class label for one day."""
    if not isinstance(day_and_lag_features_df, pd.DataFrame):
        raise TypeError("day_and_lag_features_df must be a pandas DataFrame")
    if day_and_lag_features_df.empty:
        raise ValueError("day_and_lag_features_df must contain exactly one row")
    if len(day_and_lag_features_df) != 1:
        raise ValueError(
            f"predict expects exactly one row, got {len(day_and_lag_features_df)}; "
            "call it once per day"
        )

    frame = day_and_lag_features_df.copy(deep=True)
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")

    X = transform_feature_matrix(
        frame,
        state=model,
        feature_set=str(model["feature_set"]),
    )
    if X.shape[0] != 1:
        raise ValueError(f"expected a single feature row, built {X.shape[0]}")
    if not np.all(np.isfinite(X)):
        raise ValueError("feature matrix contains non-finite values after preprocessing")

    estimator = model["estimator"]
    class_labels = np.asarray(estimator.classes_, dtype=int)
    probabilities = np.asarray(estimator.predict_proba(X), dtype=float)

    # Balanced priors are already encoded as class_weight="balanced" in the
    # estimator, so the decision is a plain arg-max over the class order the
    # estimator was fitted with; map that position back to the real label.
    label = int(class_labels[int(np.argmax(probabilities[0]))])
    if label not in VALID_LABELS:
        raise ValueError(f"invalid class label produced: {label}")

    return np.asarray([label], dtype=int)


def predict_from_xlsx(model: dict[str, Any], xlsx_path: str | Path) -> np.ndarray:
    """Convenience wrapper: read one day from an .xlsx/.csv file and predict it."""
    return predict(model, parse_input_dataframe(xlsx_path))
