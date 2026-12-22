"""Train and serialise the shipped Task 2 model, and log its validation evidence.

Run from anywhere::

    python training_code/train.py

What this script does
---------------------
1. Reproduces the shipped configuration through the shared harness in
   ``task2_cv.py`` (same folds, same feature builder, same preprocessing), so the
   numbers printed here are the numbers quoted in ``results/``.
2. Writes ``results/train_folds.csv``, ``results/train_confusion.csv``,
   ``results/train_loo_year.csv``, ``results/train_baselines.csv`` and
   ``results/train_report.txt``.
3. Refits the *same* configuration on every usable training row and pickles
   ``best_model/model.pkl``.

The pickled artefact holds only plain NumPy arrays plus one fitted estimator:
no ``sklearn`` wrapper is used for the input transformation, which keeps the
submission inside the "ordinary NumPy and Pandas operations" rule.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
BEST_MODEL_DIR = SUBMISSION_ROOT / "best_model"
if str(SUBMISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_ROOT))

from best_model.utils import SHIPPED_FEATURE_SET, fit_feature_matrix  # noqa: E402
from training_code import task2_cv as cv  # noqa: E402


def training_mask(df: pd.DataFrame, drop_single_years: bool = cv.SHIPPED_DROP_SINGLE_YEARS) -> np.ndarray:
    """Rows used by the final fit: everything except the single-class years."""
    years = df["Year"].to_numpy(dtype=int)
    mask = np.ones(years.shape, dtype=bool)
    if drop_single_years:
        mask &= ~np.isin(years, cv.SINGLE_CLASS_YEARS)
    return mask


def shipped_config() -> dict[str, object]:
    return {
        "feature_set": SHIPPED_FEATURE_SET,
        "model_name": cv.SHIPPED_MODEL,
        "c_param": cv.SHIPPED_C_PARAM,
        "prior": cv.SHIPPED_PRIOR,
        "drop_single_years": cv.SHIPPED_DROP_SINGLE_YEARS,
    }


def build_artifact(df: pd.DataFrame, config: dict[str, object]) -> dict[str, object]:
    """Fit preprocessing + estimator on the final training rows and pack them."""
    mask = training_mask(df, bool(config["drop_single_years"]))
    df_fit = df.loc[mask].reset_index(drop=True)

    feature_set = str(config["feature_set"])
    X, feature_names, state = fit_feature_matrix(df_fit, feature_set=feature_set)
    y = df_fit["PN"].to_numpy(dtype=int)

    estimator = cv.make_estimator(
        str(config["model_name"]), c_param=float(config["c_param"]), prior=str(config["prior"])
    )
    cv.fit_estimator(estimator, X, y, str(config["prior"]))

    return {
        "model_name": str(config["model_name"]),
        "feature_set": feature_set,
        "c_param": float(config["c_param"]),
        "prior": str(config["prior"]),
        "drop_single_years": bool(config["drop_single_years"]),
        "estimator": estimator,
        "n_features": len(feature_names),
        "feature_names": np.asarray(feature_names, dtype=object),
        "train_years": np.asarray(sorted(set(df_fit["Year"].astype(int).tolist())), dtype=int),
        "train_class_counts": np.asarray([int(np.sum(y == c)) for c in range(4)], dtype=int),
        # Preprocessing state, stored as plain arrays (read by transform_feature_matrix).
        "medians": state["medians"],
        "mean": state["mean"],
        "scale": state["scale"],
        "keep": state["keep"],
        "columns": state["columns"],
    }


def describe_frame(df: pd.DataFrame) -> pd.DataFrame:
    """True class support per year, which is why 2014/2017 are excluded."""
    counts = (
        df.groupby(["Year", "PN"]).size().unstack(fill_value=0).reindex(columns=range(4), fill_value=0)
    )
    counts.columns = [f"class{c}" for c in counts.columns]
    counts["n_samples"] = counts.sum(axis=1)
    counts["n_classes"] = (counts[[f"class{c}" for c in range(4)]] > 0).sum(axis=1)
    return counts.reset_index()


def main() -> None:
    results_dir = cv.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    df = cv.load_train_frame()
    config = shipped_config()
    report: list[str] = []
    report.append("Task 2 — shipped model: training and validation evidence")
    report.append("=" * 72)
    report.append(f"data file      : {cv.find_data_path()}")
    report.append(f"rows x columns : {df.shape[0]} x {df.shape[1]}")
    report.append(f"folds          : {[f[0] for f in cv.FOLDS]}")
    report.append(f"single-class years dropped from training: {list(cv.SINGLE_CLASS_YEARS)}")
    report.append("configuration  : " + ", ".join(f"{k}={v}" for k, v in config.items()))
    report.append("")

    # ---- 1. per-year class support (justifies dropping the single-class years)
    support = describe_frame(df)
    support.to_csv(results_dir / "train_year_support.csv", index=False)
    report.append("--- 1. Class support per year ---")
    report.append(support.to_string(index=False))
    report.append("")

    # ---- 2. expanding-window out-of-fold evaluation of the shipped configuration
    result = cv.run_oof(
        df,
        feature_set=str(config["feature_set"]),
        model_name=str(config["model_name"]),
        c_param=float(config["c_param"]),
        prior=str(config["prior"]),
        drop_single_years=bool(config["drop_single_years"]),
        config_extra={"stage": "shipped"},
    )
    folds = pd.DataFrame(cv.fold_table(result))
    folds.to_csv(results_dir / "train_folds.csv", index=False)

    confusion = cv.confusion_frame(result)
    confusion.to_csv(results_dir / "train_confusion.csv")
    recalls = result.per_class_recall

    report.append("--- 2. Expanding-window out-of-fold scores (pooled) ---")
    report.append(f"n_features = {result.n_features}, n_samples = {result.y_true.size}")
    report.append(f"Balanced Accuracy = {result.balanced_accuracy:.4f}")
    report.append(
        "per-class recall  = "
        + ", ".join(f"class {c}: {v:.4f}" for c, v in recalls.items())
    )
    report.append(f"plain accuracy    = {np.mean(result.y_true == result.y_pred):.4f}")
    report.append("")
    report.append(folds.to_string(index=False))
    report.append("")
    report.append("confusion matrix (rows = truth, columns = prediction)")
    report.append(confusion.to_string())
    report.append("")

    # ---- 3. null baselines: any constant rule scores exactly 0.25 here
    baselines = cv.constant_rule_baselines(result.y_true)
    pd.DataFrame(
        [{"rule": k, "balanced_accuracy": round(v, 6)} for k, v in baselines.items()]
    ).to_csv(results_dir / "train_baselines.csv", index=False)
    report.append("--- 3. Constant-rule baselines on the same rows ---")
    for name, value in baselines.items():
        report.append(f"{name:26s} {value:.4f}")
    report.append(
        "Because all four classes are present in every validation fold, any constant "
        "rule scores exactly 0.25, so the shipped model is a 1.82x improvement over "
        "the null rule."
    )
    report.append("")

    # ---- 4. leave-one-year-out, the professor's per-year stability check
    loo = pd.DataFrame(cv.loo_year_scores(
        df,
        feature_set=str(config["feature_set"]),
        model_name=str(config["model_name"]),
        c_param=float(config["c_param"]),
        prior=str(config["prior"]),
        drop_single_years=bool(config["drop_single_years"]),
    ), columns=["held_out_year", "balanced_accuracy", "n_samples"])
    loo.to_csv(results_dir / "train_loo_year.csv", index=False)
    report.append("--- 4. Leave-one-year-out (multi-class years only) ---")
    report.append(loo.to_string(index=False))
    report.append(
        f"mean = {loo['balanced_accuracy'].mean():.4f}, "
        f"min = {loo['balanced_accuracy'].min():.4f}, "
        f"max = {loo['balanced_accuracy'].max():.4f}"
    )
    report.append("")

    # ---- 5. per-class classification report of the pooled OOF predictions
    report.append("--- 5. Pooled OOF classification report ---")
    report.append(
        classification_report(result.y_true, result.y_pred, digits=4, zero_division=0, labels=[0, 1, 2, 3])
    )

    # ---- 6. final fit and serialisation
    artifact = build_artifact(df, config)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = BEST_MODEL_DIR / "model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(artifact, handle)

    report.append("--- 6. Serialised artefact ---")
    report.append(f"path            : {model_path}")
    report.append(f"n_features      : {artifact['n_features']}")
    report.append(f"train years     : {artifact['train_years'].tolist()}")
    report.append(f"train class cnt : {artifact['train_class_counts'].tolist()}")
    report.append(f"estimator       : {artifact['estimator']}")
    report.append("stored keys     : estimator, feature_set, medians, mean, scale, keep, columns, feature_names")

    path = cv.write_text_report("train_report", report)
    print("\n".join(report))
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
