from __future__ import annotations

from pathlib import Path
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
BEST_MODEL_DIR = SUBMISSION_ROOT / "best_model"
if str(BEST_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BEST_MODEL_DIR))

from utils import fit_feature_matrix, parse_input_dataframe, transform_feature_matrix

FEATURE_SETS = ["fe_all22_windows", "fe_focused_windows"]


def build_candidates() -> dict[str, object]:
    return {
        "logreg_c02": LogisticRegression(
            C=0.2, max_iter=1500, class_weight="balanced", random_state=42
        ),
        "logreg_c10": LogisticRegression(
            C=1.0, max_iter=1500, class_weight="balanced", random_state=42
        ),
        "rf_balanced": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "hgb_balanced": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.04,
            max_depth=4,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=42,
        ),
        "mlp_balanced": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.5,
            max_iter=400,
            random_state=42,
        ),
    }


def fit_candidate(name: str, clf: object, X: np.ndarray, y: np.ndarray) -> None:
    if name == "hgb_balanced":
        sw = compute_sample_weight("balanced", y)
        clf.fit(X, y, sample_weight=sw)
    elif name == "mlp_balanced":
        rng = np.random.default_rng(42)
        classes, counts = np.unique(y, return_counts=True)
        target_n = int(counts.max())
        sampled_indices: list[np.ndarray] = []
        for cls in classes:
            cls_idx = np.flatnonzero(y == cls)
            replace = len(cls_idx) < target_n
            sampled_indices.append(rng.choice(cls_idx, size=target_n, replace=replace))
        bal_idx = np.concatenate(sampled_indices)
        rng.shuffle(bal_idx)
        clf.fit(X[bal_idx], y[bal_idx])
    else:
        clf.fit(X, y)


def tune_class_multipliers(y_true: np.ndarray, oof_probs: np.ndarray) -> np.ndarray:
    """Coordinate search over per-class probability multipliers to maximize Balanced Accuracy."""
    best_w = np.ones(4, dtype=float)
    best_score = float(balanced_accuracy_score(y_true, np.argmax(oof_probs * best_w[None, :], axis=1)))

    rng = np.random.default_rng(42)
    grid = np.linspace(0.5, 4.0, 71)

    for _ in range(3):
        order = [1, 2, 3, 0]
        rng.shuffle(order)
        for c in order:
            for cand in grid:
                w_try = best_w.copy()
                w_try[c] = float(cand)
                preds = np.argmax(oof_probs * w_try[None, :], axis=1)
                score = float(balanced_accuracy_score(y_true, preds))
                if score > best_score + 1e-6:
                    best_score = score
                    best_w = w_try

    return best_w


def evaluate_expanding_cv(df: pd.DataFrame) -> tuple[str, str, np.ndarray]:
    folds = [
        (df["Year"] <= 2016, df["Year"].isin([2017, 2018])),
        (df["Year"] <= 2018, df["Year"] == 2019),
        (df["Year"] <= 2019, df["Year"] == 2020),
    ]
    model_names = list(build_candidates().keys())
    tuned_scores: dict[tuple[str, str], float] = {}
    tuned_weights: dict[tuple[str, str], np.ndarray] = {}
    all_oof_probs: dict[tuple[str, str], np.ndarray] = {}
    y_all_va: np.ndarray | None = None

    print("=== Expanding Chronological CV (OOF Balanced Accuracy across 2017-2020) ===")
    for fs in FEATURE_SETS:
        print(f"\n--- Feature Set: {fs} ---")
        oof_probs: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
        oof_targets: list[np.ndarray] = []

        for tr_mask, va_mask in folds:
            df_tr = df.loc[tr_mask].reset_index(drop=True)
            df_va = df.loc[va_mask].reset_index(drop=True)
            y_tr = df_tr["PN"].to_numpy(dtype=int)
            y_va = df_va["PN"].to_numpy(dtype=int)

            X_tr, _, medians, mean, scale = fit_feature_matrix(df_tr, feature_set=fs)
            X_va = transform_feature_matrix(df_va, medians, mean, scale, feature_set=fs)
            oof_targets.append(y_va)

            candidates = build_candidates()
            for name, clf in candidates.items():
                fit_candidate(name, clf, X_tr, y_tr)
                probs = np.asarray(clf.predict_proba(X_va), dtype=float)
                oof_probs[name].append(probs)

        y_cat = np.concatenate(oof_targets)
        if y_all_va is None:
            y_all_va = y_cat

        for name in model_names:
            probs_cat = np.concatenate(oof_probs[name], axis=0)
            all_oof_probs[(name, fs)] = probs_cat

            raw_preds = np.argmax(probs_cat, axis=1)
            raw_bacc = float(balanced_accuracy_score(y_cat, raw_preds))

            w_opt = tune_class_multipliers(y_cat, probs_cat)
            tuned_preds = np.argmax(probs_cat * w_opt[None, :], axis=1)
            tuned_bacc = float(balanced_accuracy_score(y_cat, tuned_preds))

            tuned_scores[(name, fs)] = tuned_bacc
            tuned_weights[(name, fs)] = w_opt

            print(
                f"  {name:16s} -> raw BAcc = {raw_bacc:.4f} | tuned BAcc = {tuned_bacc:.4f} | "
                f"weights = {np.round(w_opt, 2).tolist()}"
            )

    best_key = max(tuned_scores, key=tuned_scores.get)
    best_name, best_fs = best_key
    best_w = tuned_weights[best_key]
    best_preds = np.argmax(all_oof_probs[best_key] * best_w[None, :], axis=1)

    print(
        f"\nSelected best configuration: {best_name} + {best_fs} "
        f"(tuned OOF BAcc = {tuned_scores[best_key]:.4f})"
    )
    print(classification_report(y_all_va, best_preds, digits=4, zero_division=0))
    return best_name, best_fs, best_w


def main() -> None:
    warnings.filterwarnings("ignore")
    task2_dir = SUBMISSION_ROOT.parent
    candidates = [
        task2_dir / "data" / "classification_task2_train.xlsx",
        task2_dir / "data" / "classification_task2_train.csv",
        SUBMISSION_ROOT / "data" / "classification_task2_train.xlsx",
        SUBMISSION_ROOT / "data" / "classification_task2_train.csv",
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("Could not locate classification_task2_train.{xlsx,csv}")

    df = parse_input_dataframe(data_path)
    if "PN" not in df.columns:
        raise ValueError("Training dataset is missing target column 'PN'")

    best_name, best_fs, best_weights = evaluate_expanding_cv(df)

    X_full, feature_names, medians, mean, scale = fit_feature_matrix(df, feature_set=best_fs)
    y_full = df["PN"].to_numpy(dtype=int)

    final_clf = build_candidates()[best_name]
    fit_candidate(best_name, final_clf, X_full, y_full)

    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": best_name,
        "feature_set": best_fs,
        "estimator": final_clf,
        "classes": np.array([0, 1, 2, 3], dtype=int),
        "class_multipliers": best_weights,
        "medians": medians,
        "scaler_mean": mean,
        "scaler_scale": scale,
        "feature_names": feature_names,
    }
    out_path = BEST_MODEL_DIR / "model.pkl"
    with out_path.open("wb") as handle:
        pickle.dump(artifact, handle)
    print(f"Saved Task 2 model artifact to {out_path}")


if __name__ == "__main__":
    main()
