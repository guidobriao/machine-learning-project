"""Shared, single-source cross-validation harness for Task 2.

Every experiment script (``task2_eda.py``, ``task2_feature_selection.py``,
``task2_experiments.py``) and ``train.py`` import this module, so the fold
definition, the feature construction, the preprocessing and the metric can
never drift between the exploratory code and the shipped model.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.naive_bayes import GaussianNB

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
TASK2_ROOT = SUBMISSION_ROOT.parent
BEST_MODEL_DIR = SUBMISSION_ROOT / "best_model"
RESULTS_DIR = SUBMISSION_ROOT / "results"

if str(BEST_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BEST_MODEL_DIR))

from utils import (  # noqa: E402  (path juggling must come first)
    FEATURE_SET_NAMES,
    SHIPPED_FEATURE_SET,
    extract_raw_feature_frame,
    fit_feature_matrix,
    parse_input_dataframe,
    transform_feature_matrix,
)

# Expanding chronological folds. Each fold trains strictly on past years and
# validates on the next block, which is the only honest analogue of the
# 2021-2023 test period we have.
FOLDS: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("2017-2018", 2016, (2017, 2018)),
    ("2019", 2018, (2019,)),
    ("2020", 2019, (2020,)),
)

# 2014 contains only class 0 and 2017 only class 0 (see task2_eda.py). Training
# on them teaches the model that a calendar year identifies a prior rather than
# that the measurements do, which is exactly the kind of shortcut that cannot
# transfer to 2021-2023.
SINGLE_CLASS_YEARS: tuple[int, ...] = (2014, 2017)

PRIOR_MODES = ("equal", "proportional", "sqrt_balanced")
MODEL_NAMES = ("logreg", "lda", "gnb", "rf")

SHIPPED_MODEL = "logreg"
SHIPPED_C_PARAM = 0.03
SHIPPED_PRIOR = "equal"
SHIPPED_DROP_SINGLE_YEARS = True
PRIMARY_METRIC = "balanced_accuracy"


def find_data_path() -> Path:
    """Locate the released training table next to this submission."""
    candidates = (
        TASK2_ROOT / "data" / "classification_task2_train.csv",
        TASK2_ROOT / "data" / "classification_task2_train.xlsx",
        SUBMISSION_ROOT / "data" / "classification_task2_train.csv",
        SUBMISSION_ROOT / "data" / "classification_task2_train.xlsx",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "could not locate classification_task2_train.{csv,xlsx}; looked in " + str(TASK2_ROOT / "data")
    )


def load_train_frame() -> pd.DataFrame:
    """Load and Date-sort the training table."""
    return parse_input_dataframe(find_data_path())


@dataclass
class OOFResult:
    """Pooled out-of-fold predictions plus the bookkeeping needed to score them."""

    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray
    years: np.ndarray
    fold_names: np.ndarray
    feature_names: list[str] = field(default_factory=list)
    n_features: int = 0
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def balanced_accuracy(self) -> float:
        return balanced_accuracy_score(self.y_true, self.y_pred)

    @property
    def per_class_recall(self) -> dict[int, float]:
        return per_class_recall(self.y_true, self.y_pred)

    def summary(self) -> dict[str, Any]:
        row: dict[str, Any] = dict(self.config)
        row["n_features"] = self.n_features
        row["n_samples"] = int(self.y_true.size)
        row[PRIMARY_METRIC] = round(self.balanced_accuracy, 6)
        for cls, value in self.per_class_recall.items():
            row[f"recall_class{cls}"] = round(value, 6)
        row["accuracy"] = round(float(np.mean(self.y_true == self.y_pred)), 6)
        return row


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> dict[int, float]:
    """Fraction of each true class that is recovered (zero if the class is absent)."""
    out: dict[int, float] = {}
    for cls in range(n_classes):
        mask = y_true == cls
        out[cls] = float(np.mean(y_pred[mask] == cls)) if np.any(mask) else float("nan")
    return out


def make_estimator(
    model_name: str,
    c_param: float = SHIPPED_C_PARAM,
    prior: str = SHIPPED_PRIOR,
) -> Any:
    """Build an unfitted estimator for a permitted prior mode.

    ``equal`` means equal class priors (each class counts the same, which is what
    Balanced Accuracy rewards); ``proportional`` means the empirical priors, i.e.
    the unweighted estimator; ``sqrt_balanced`` is the intermediate compromise
    between the two.
    """
    if prior not in PRIOR_MODES:
        raise ValueError(f"unknown prior mode {prior!r}; known: {PRIOR_MODES}")

    if model_name == "logreg":
        return LogisticRegression(
            C=c_param,
            max_iter=8000,
            class_weight="balanced" if prior == "equal" else None,
            random_state=42,
        )
    if model_name == "lda":
        # LDA cannot express a custom prior via a class_weight argument, so the
        # prior mode is applied through priors= at fit time in fit_estimator().
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model_name == "gnb":
        return GaussianNB()
    if model_name == "rf":
        if prior == "equal":
            class_weight: Any = "balanced_subsample"
        elif prior == "sqrt_balanced":
            class_weight = "balanced_subsample"  # replaced by an explicit dict in fit_estimator
        else:
            class_weight = None
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"unknown model {model_name!r}; known: {MODEL_NAMES}")


def balanced_priors(y: np.ndarray, mode: str) -> np.ndarray | None:
    """Class prior vector for ``mode``, or None to let the estimator use the data."""
    if mode == "proportional":
        return None
    classes = np.arange(4)
    counts = np.array([np.sum(y == c) for c in classes], dtype=float)
    present = counts > 0
    priors = np.zeros(4, dtype=float)
    if mode == "equal":
        priors[present] = 1.0 / present.sum()
    elif mode == "sqrt_balanced":
        raw = np.zeros(4, dtype=float)
        raw[present] = 1.0 / np.sqrt(counts[present])
        priors[present] = raw[present] / raw[present].sum()
    else:
        raise ValueError(f"unknown prior mode {mode!r}")
    return priors


def fit_estimator(estimator: Any, X: np.ndarray, y: np.ndarray, prior: str) -> Any:
    """Fit while honouring the prior mode for estimators without a class_weight API."""
    if isinstance(estimator, (LinearDiscriminantAnalysis, GaussianNB)):
        estimator.priors = balanced_priors(y, prior)
    if isinstance(estimator, RandomForestClassifier) and prior == "sqrt_balanced":
        counts = {int(c): float(np.sum(y == c)) for c in np.unique(y)}
        estimator.class_weight = {c: 1.0 / np.sqrt(n) for c, n in counts.items()}
    estimator.fit(X, y)
    return estimator


def align_proba(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Predict probabilities and expand them to the fixed class order 0..3."""
    raw = np.asarray(estimator.predict_proba(X), dtype=float)
    out = np.zeros((X.shape[0], 4), dtype=float)
    for j, cls in enumerate(np.asarray(estimator.classes_, dtype=int)):
        out[:, int(cls)] = raw[:, j]
    return out


def expanding_folds(
    df: pd.DataFrame,
    drop_single_years: bool = SHIPPED_DROP_SINGLE_YEARS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Boolean (train, valid) masks for the expanding chronological scheme."""
    year = df["Year"].to_numpy(dtype=int)
    folds = []
    for _, last_train_year, valid_years in FOLDS:
        train = year <= last_train_year
        if drop_single_years:
            train = train & ~np.isin(year, SINGLE_CLASS_YEARS)
        folds.append((train, np.isin(year, valid_years)))
    return folds


def run_oof(
    df: pd.DataFrame,
    feature_set: str = SHIPPED_FEATURE_SET,
    model_name: str = SHIPPED_MODEL,
    c_param: float = SHIPPED_C_PARAM,
    prior: str = SHIPPED_PRIOR,
    drop_single_years: bool = SHIPPED_DROP_SINGLE_YEARS,
    config_extra: dict[str, Any] | None = None,
) -> OOFResult:
    """Fit on every expanding fold and pool the out-of-fold predictions.

    Preprocessing (medians, centre, scale, constant-column drop) is fitted on the
    training rows of each fold only, so no validation information leaks into the
    transforms.
    """
    y = df["PN"].to_numpy(dtype=int)
    years = df["Year"].to_numpy(dtype=int)

    probs: list[np.ndarray] = []
    truths: list[np.ndarray] = []
    year_chunks: list[np.ndarray] = []
    fold_names: list[np.ndarray] = []
    feature_names: list[str] = []

    for (name, _, _), (train_mask, valid_mask) in zip(FOLDS, expanding_folds(df, drop_single_years)):
        df_tr = df.loc[train_mask].reset_index(drop=True)
        df_va = df.loc[valid_mask].reset_index(drop=True)

        X_tr, feature_names, state = fit_feature_matrix(df_tr, feature_set=feature_set)
        X_va = transform_feature_matrix(df_va, state, feature_set=feature_set)

        estimator = make_estimator(model_name, c_param=c_param, prior=prior)
        fit_estimator(estimator, X_tr, df_tr["PN"].to_numpy(dtype=int), prior)

        probs.append(align_proba(estimator, X_va))
        truths.append(df_va["PN"].to_numpy(dtype=int))
        year_chunks.append(df_va["Year"].to_numpy(dtype=int))
        fold_names.append(np.full(len(df_va), name, dtype=object))

    prob_matrix = np.concatenate(probs, axis=0)
    config = {
        "feature_set": feature_set,
        "model": model_name,
        "c_param": c_param,
        "prior": prior,
        "drop_single_years": drop_single_years,
    }
    if config_extra:
        config.update(config_extra)

    return OOFResult(
        y_true=np.concatenate(truths),
        y_pred=np.argmax(prob_matrix, axis=1),
        probs=prob_matrix,
        years=np.concatenate(year_chunks),
        fold_names=np.concatenate(fold_names),
        feature_names=feature_names,
        n_features=len(feature_names),
        config=config,
    )


def multiclass_year_mask(years: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Rows of years that actually contain more than one class (metric is defined there)."""
    keep = np.zeros(years.shape, dtype=bool)
    for year in np.unique(years):
        in_year = years == year
        keep |= in_year & (np.unique(y_true[in_year]).size > 1)
    return keep


def loo_year_scores(
    df: pd.DataFrame,
    feature_set: str = SHIPPED_FEATURE_SET,
    model_name: str = SHIPPED_MODEL,
    c_param: float = SHIPPED_C_PARAM,
    prior: str = SHIPPED_PRIOR,
    drop_single_years: bool = SHIPPED_DROP_SINGLE_YEARS,
) -> list[tuple[int, float, int]]:
    """Leave-one-year-out scores for every multi-class year: (year, bacc, n)."""
    y = df["PN"].to_numpy(dtype=int)
    years = df["Year"].to_numpy(dtype=int)
    rows: list[tuple[int, float, int]] = []
    for held_out in sorted(set(years.tolist())):
        valid_mask = years == held_out
        if np.unique(y[valid_mask]).size < 2:
            continue
        train_mask = ~valid_mask
        if drop_single_years:
            train_mask = train_mask & ~np.isin(years, SINGLE_CLASS_YEARS)

        df_tr = df.loc[train_mask].reset_index(drop=True)
        df_va = df.loc[valid_mask].reset_index(drop=True)
        X_tr, _, state = fit_feature_matrix(df_tr, feature_set=feature_set)
        X_va = transform_feature_matrix(df_va, state, feature_set=feature_set)
        estimator = make_estimator(model_name, c_param=c_param, prior=prior)
        fit_estimator(estimator, X_tr, df_tr["PN"].to_numpy(dtype=int), prior)
        pred = np.argmax(align_proba(estimator, X_va), axis=1)
        rows.append((int(held_out), float(balanced_accuracy_score(df_va["PN"], pred)), int(len(df_va))))
    return rows


def constant_rule_baselines(y: np.ndarray) -> dict[str, float]:
    """Balanced accuracy of every constant prediction rule (the null model)."""
    out: dict[str, float] = {}
    for cls in range(4):
        pred = np.full(y.shape, cls, dtype=int)
        out[f"always_{cls}"] = float(balanced_accuracy_score(y, pred))
    counts = np.array([np.sum(y == c) for c in range(4)], dtype=float)
    out["always_majority"] = out[f"always_{int(np.argmax(counts))}"]
    out["random_uniform_expected"] = 0.25
    return out


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over rows for BalancedAccuracy(a) - BalancedAccuracy(b).

    A single resample index set is used for both predictors, which is what makes
    the interval a *paired* comparison: it removes the between-sample variance
    that both models share.
    """
    rng = np.random.default_rng(seed)
    n = y_true.size
    diff = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.unique(yt).size < 2:
            diff[i] = 0.0
            continue
        diff[i] = balanced_accuracy_score(yt, pred_b[idx]) - balanced_accuracy_score(yt, pred_a[idx])
    return {
        "delta": float(balanced_accuracy_score(y_true, pred_b) - balanced_accuracy_score(y_true, pred_a)),
        "ci_low": float(np.percentile(diff, 2.5)),
        "ci_high": float(np.percentile(diff, 97.5)),
        "p_b_better": float(np.mean(diff > 0)),
        "n_resamples": n_resamples,
    }


class ResultsLog:
    """Append-only CSV writer so every experiment run leaves a durable record."""

    def __init__(self, name: str, results_dir: Path | None = None) -> None:
        self.path = Path(results_dir or RESULTS_DIR) / f"{name}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None

    def append(self, row: dict[str, Any]) -> None:
        if self._fieldnames is None:
            existing = self._read_header()
            self._fieldnames = existing if existing else list(row.keys())
            for key in row:
                if key not in self._fieldnames:
                    self._fieldnames.append(key)
        flat = {key: _flatten(value) for key, value in row.items()}
        for key in self._fieldnames:
            flat.setdefault(key, "")
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(flat)

    def extend(self, rows: Iterable[dict[str, Any]]) -> None:
        """Append many rows, widening the header to the union of their keys first."""
        materialised = list(rows)
        for row in materialised:
            if self._fieldnames is None:
                self._fieldnames = self._read_header() or []
            for key in row:
                if key not in self._fieldnames:
                    self._fieldnames.append(key)
        for row in materialised:
            self.append(row)

    def _read_header(self) -> list[str] | None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        with self.path.open(newline="", encoding="utf-8") as handle:
            return next(csv.reader(handle), None)


def _flatten(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.6g}"
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return " ".join(str(v) for v in value.ravel().tolist())
    return value


def write_text_report(name: str, lines: Sequence[str], results_dir: Path | None = None) -> Path:
    """Write a human-readable report next to the CSV logs."""
    path = Path(results_dir or RESULTS_DIR) / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def confusion_frame(result: OOFResult) -> pd.DataFrame:
    """Confusion matrix of a pooled OOF result, labelled by true/predicted class."""
    matrix = confusion_matrix(result.y_true, result.y_pred, labels=[0, 1, 2, 3])
    return pd.DataFrame(matrix, index=[f"true_{c}" for c in range(4)], columns=[f"pred_{c}" for c in range(4)])


def fold_table(result: OOFResult) -> list[dict[str, Any]]:
    """One row per validation fold with its own Balanced Accuracy and recalls."""
    rows: list[dict[str, Any]] = []
    for name in dict.fromkeys(result.fold_names.tolist()):
        mask = result.fold_names == name
        yt, yp = result.y_true[mask], result.y_pred[mask]
        row: dict[str, Any] = {
            "fold": name,
            "years": " ".join(str(v) for v in sorted(set(result.years[mask].tolist()))),
            "n_samples": int(mask.sum()),
            PRIMARY_METRIC: round(float(balanced_accuracy_score(yt, yp)), 6),
        }
        for cls, value in per_class_recall(yt, yp).items():
            row[f"recall_class{cls}"] = None if np.isnan(value) else round(value, 6)
        row["true_counts"] = " ".join(str(int(np.sum(yt == c))) for c in range(4))
        rows.append(row)
    return rows
