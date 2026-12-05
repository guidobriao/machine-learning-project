from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
BEST_MODEL_DIR = SCRIPT_DIR / "best_model"
if str(BEST_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(BEST_MODEL_DIR))

from utils import (
    ALWAYS_PRESENT_VARS,
    CLUSTER_CATEGORIES,
    CORE_VARS,
    EXTRA_PHYTO_VARS,
    SEASON_CATEGORIES,
    WINDOWS,
    _lag_matrix,
    _window_stats,
    parse_input_dataframe,
)

ALL_22_VARS = list(CORE_VARS) + list(EXTRA_PHYTO_VARS)


def build_raw_feature_frame(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Construct raw Task 2 feature matrix for either 'fe_all22_windows' or 'fe_focused_windows'."""
    n = len(df)
    feats: dict[str, np.ndarray] = {}

    if "Date" in df.columns and df["Date"].notna().any():
        dt = pd.to_datetime(df["Date"], errors="coerce")
        doy = dt.dt.dayofyear.fillna(1).to_numpy(dtype=float)
    else:
        doy = np.ones(n, dtype=float)

    fallback_ydoy = pd.Series(np.cos(2.0 * np.pi * doy / 365.0), index=df.index, dtype=float)
    if "YDOY" in df.columns:
        ydoy = pd.to_numeric(df["YDOY"], errors="coerce").fillna(fallback_ydoy).to_numpy(dtype=float)
    else:
        ydoy = fallback_ydoy.to_numpy(dtype=float)

    feats["YDOY"] = ydoy
    feats["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.0)

    season_s = df["Season"].astype(str) if "Season" in df.columns else pd.Series("", index=df.index)
    for cat in SEASON_CATEGORIES:
        feats[f"season_{cat}"] = (season_s == cat).to_numpy(dtype=float)

    cluster_s = (
        pd.to_numeric(df["spatial_cluster"], errors="coerce").fillna(-1)
        if "spatial_cluster" in df.columns
        else pd.Series(-1, index=df.index)
    )
    for cl in CLUSTER_CATEGORIES:
        feats[f"cluster_{cl}"] = (cluster_s == cl).to_numpy(dtype=float)

    if feature_set == "fe_all22_windows":
        # Iteration 1: Multi-window stats (0..3, 0..7, 0..14, 0..45) + anom7 across all 22 variables
        for var in ALL_22_VARS:
            mat46 = _lag_matrix(df, var, 0, 45)
            lag0 = mat46[:, 0]
            feats[f"{var}_lag0"] = lag0
            if var not in ALWAYS_PRESENT_VARS:
                feats[f"{var}_lag0_isna"] = np.isnan(lag0).astype(float)

            for start, end in WINDOWS:
                sub = mat46[:, start : end + 1]
                w_mean, w_std, w_max = _window_stats(sub)
                feats[f"{var}_w{start}_{end}_mean"] = w_mean
                feats[f"{var}_w{start}_{end}_std"] = w_std
                feats[f"{var}_w{start}_{end}_max"] = w_max
                if var not in ALWAYS_PRESENT_VARS:
                    feats[f"{var}_w{start}_{end}_valid_frac"] = np.mean(~np.isnan(sub), axis=1)

            feats[f"{var}_anom7"] = feats[f"{var}_lag0"] - feats[f"{var}_w0_7_mean"]

    elif feature_set == "fe_focused_windows":
        # Iteration 2: Multi-window stats on 9 CORE_VARS + compact 14-day stats on 13 EXTRA_PHYTO_VARS
        for var in CORE_VARS:
            mat46 = _lag_matrix(df, var, 0, 45)
            lag0 = mat46[:, 0]
            feats[f"{var}_lag0"] = lag0
            if var not in ALWAYS_PRESENT_VARS:
                feats[f"{var}_lag0_isna"] = np.isnan(lag0).astype(float)

            for start, end in WINDOWS:
                sub = mat46[:, start : end + 1]
                w_mean, w_std, w_max = _window_stats(sub)
                feats[f"{var}_w{start}_{end}_mean"] = w_mean
                feats[f"{var}_w{start}_{end}_std"] = w_std
                feats[f"{var}_w{start}_{end}_max"] = w_max
                if var not in ALWAYS_PRESENT_VARS:
                    feats[f"{var}_w{start}_{end}_valid_frac"] = np.mean(~np.isnan(sub), axis=1)

            feats[f"{var}_anom7"] = feats[f"{var}_lag0"] - feats[f"{var}_w0_7_mean"]

        for var in EXTRA_PHYTO_VARS:
            mat15 = _lag_matrix(df, var, 0, 14)
            lag0 = mat15[:, 0]
            w_mean, _, _ = _window_stats(mat15)
            feats[f"{var}_lag0"] = lag0
            feats[f"{var}_lag0_isna"] = np.isnan(lag0).astype(float)
            feats[f"{var}_w0_14_mean"] = w_mean
            feats[f"{var}_w0_14_valid_frac"] = np.mean(~np.isnan(mat15), axis=1)
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    chl0 = np.maximum(feats["CHL_lag0"], 0.0)
    feats["log1p_CHL_lag0"] = np.log1p(chl0)
    feats["CHL_snr_lag0"] = feats["CHL_lag0"] / (np.abs(feats["CHL_uncertainty_lag0"]) + 1e-3)

    return pd.DataFrame(feats, index=df.index)


def impute_and_standardize(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    feature_set: str,
) -> tuple[np.ndarray, np.ndarray]:
    X_tr_raw = build_raw_feature_frame(df_tr, feature_set).to_numpy(dtype=float)
    X_va_raw = build_raw_feature_frame(df_va, feature_set).to_numpy(dtype=float)

    medians = np.nanmedian(X_tr_raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    X_tr_imp = np.where(np.isnan(X_tr_raw), medians[None, :], X_tr_raw)
    X_va_imp = np.where(np.isnan(X_va_raw), medians[None, :], X_va_raw)

    mean = np.mean(X_tr_imp, axis=0)
    scale = np.std(X_tr_imp, axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)

    return (X_tr_imp - mean[None, :]) / scale[None, :], (X_va_imp - mean[None, :]) / scale[None, :]


def get_model_builders() -> dict[str, tuple[str, callable]]:
    """Return candidate configurations tested across Iterations 1 and 2."""
    return {
        "logreg_c02 (C=0.2, balanced)": (
            "standard",
            lambda: LogisticRegression(C=0.2, max_iter=1500, class_weight="balanced", random_state=42),
        ),
        "logreg_c10 (C=1.0, balanced)": (
            "standard",
            lambda: LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=42),
        ),
        "rf_balanced (n=300, max_depth=6, min_samples_leaf=5)": (
            "standard",
            lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "rf_balanced (n=400, max_depth=6, min_samples_leaf=4)": (
            "standard",
            lambda: RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "hgb_balanced (lr=0.04, max_depth=4, min_samples_leaf=15, l2=1.0)": (
            "sample_weight",
            lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.04,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
        "mlp_balanced ((64, 32), alpha=0.5, max_iter=400, oversampled)": (
            "oversample",
            lambda: MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.5,
                max_iter=400,
                random_state=42,
            ),
        ),
    }


def fit_with_strategy(strategy: str, clf: object, X: np.ndarray, y: np.ndarray) -> None:
    if strategy == "sample_weight":
        sw = compute_sample_weight("balanced", y)
        clf.fit(X, y, sample_weight=sw)
    elif strategy == "oversample":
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


def tune_class_multipliers(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Coordinate search over per-class probability multipliers (0.5..4.0, 71 steps) for BAcc."""
    best_w = np.ones(4, dtype=float)
    best_score = float(balanced_accuracy_score(y_true, np.argmax(probs * best_w[None, :], axis=1)))

    rng = np.random.default_rng(42)
    grid = np.linspace(0.5, 4.0, 71)

    for _ in range(3):
        order = [1, 2, 3, 0]
        rng.shuffle(order)
        for c in order:
            for cand in grid:
                w_try = best_w.copy()
                w_try[c] = float(cand)
                preds = np.argmax(probs * w_try[None, :], axis=1)
                score = float(balanced_accuracy_score(y_true, preds))
                if score > best_score + 1e-6:
                    best_score = score
                    best_w = w_try

    return best_w


def main() -> None:
    candidates = [
        SCRIPT_DIR.parent / "data" / "classification_task2_train.xlsx",
        SCRIPT_DIR.parent / "data" / "classification_task2_train.csv",
        SCRIPT_DIR / "data" / "classification_task2_train.xlsx",
        SCRIPT_DIR / "data" / "classification_task2_train.csv",
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("Could not locate classification_task2_train.{xlsx,csv}")

    df = parse_input_dataframe(data_path)
    folds = [
        (df["Year"] <= 2016, df["Year"].isin([2017, 2018])),
        (df["Year"] <= 2018, df["Year"] == 2019),
        (df["Year"] <= 2019, df["Year"] == 2020),
    ]
    feature_sets = ["fe_all22_windows", "fe_focused_windows"]
    builders = get_model_builders()

    print("=== PART A: EXPANDING CHRONOLOGICAL CV (<=2016->2017-2018, <=2018->2019, <=2019->2020) ===")
    for model_label, (strategy, build_fn) in builders.items():
        print(f"\nModel: {model_label}")
        for fs in feature_sets:
            oof_probs: list[np.ndarray] = []
            oof_targets: list[np.ndarray] = []
            for tr_mask, va_mask in folds:
                df_tr = df.loc[tr_mask].reset_index(drop=True)
                df_va = df.loc[va_mask].reset_index(drop=True)
                y_tr = df_tr["PN"].to_numpy(dtype=int)
                y_va = df_va["PN"].to_numpy(dtype=int)

                X_tr, X_va = impute_and_standardize(df_tr, df_va, fs)
                clf = build_fn()
                fit_with_strategy(strategy, clf, X_tr, y_tr)
                oof_probs.append(np.asarray(clf.predict_proba(X_va), dtype=float))
                oof_targets.append(y_va)

            probs_cat = np.concatenate(oof_probs, axis=0)
            y_all_va = np.concatenate(oof_targets)

            raw_preds = np.argmax(probs_cat, axis=1)
            raw_bacc = float(balanced_accuracy_score(y_all_va, raw_preds))

            w_opt = tune_class_multipliers(y_all_va, probs_cat)
            tuned_preds = np.argmax(probs_cat * w_opt[None, :], axis=1)
            tuned_bacc = float(balanced_accuracy_score(y_all_va, tuned_preds))

            print(
                f"  {fs:20s} -> raw BAcc = {raw_bacc:.4f} | tuned BAcc = {tuned_bacc:.4f} "
                f"| weights = {np.round(w_opt, 2).tolist()}"
            )

    df_tr_single = df.loc[df["Year"] <= 2018].reset_index(drop=True)
    df_va_single = df.loc[df["Year"] > 2018].reset_index(drop=True)
    y_tr_single = df_tr_single["PN"].to_numpy(dtype=int)
    y_va_single = df_va_single["PN"].to_numpy(dtype=int)

    print(f"\n=== PART B: SINGLE CHRONOLOGICAL SPLIT (<=2018 -> 2019-2020, n={len(df_va_single)}) ===")
    for model_label, (strategy, build_fn) in builders.items():
        print(f"\nModel: {model_label}")
        for fs in feature_sets:
            X_tr, X_va = impute_and_standardize(df_tr_single, df_va_single, fs)
            clf = build_fn()
            fit_with_strategy(strategy, clf, X_tr, y_tr_single)
            probs = np.asarray(clf.predict_proba(X_va), dtype=float)

            raw_preds = np.argmax(probs, axis=1)
            raw_bacc = float(balanced_accuracy_score(y_va_single, raw_preds))

            w_opt = tune_class_multipliers(y_va_single, probs)
            tuned_preds = np.argmax(probs * w_opt[None, :], axis=1)
            tuned_bacc = float(balanced_accuracy_score(y_va_single, tuned_preds))

            print(
                f"  {fs:20s} -> raw BAcc = {raw_bacc:.4f} | tuned BAcc = {tuned_bacc:.4f} "
                f"| weights = {np.round(w_opt, 2).tolist()}"
            )
            if model_label == "rf_balanced (n=400, max_depth=6, min_samples_leaf=4)" and fs == "fe_focused_windows":
                print(classification_report(y_va_single, tuned_preds, digits=4, zero_division=0))


if __name__ == "__main__":
    main()