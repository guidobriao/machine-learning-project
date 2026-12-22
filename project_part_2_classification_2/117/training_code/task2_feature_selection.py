"""Feature selection and dimensionality reduction for Task 2, with honest nesting.

Run:  python task2_feature_selection.py

Three experiments, all scored with the same expanding folds and the same
Balanced Accuracy the course grades:

1. PCA by hand-rolled SVD (``sklearn.decomposition`` is forbidden, so the
   projection is a few lines of NumPy). It is fitted **inside each fold**; a PCA
   fitted on all rows would leak validation variance into the training basis.
2. Greedy forward selection, reported twice: once scored on the pooled
   out-of-fold predictions (the number everybody quotes, and the one that is
   optimistic) and once **nested** -- the whole selection re-run inside the
   training part of every fold. The gap between the two is the selection
   optimism, and any selected-subset number must be quoted with both.
3. Domain candidate sets and an |r| pruning pass, to check whether hand-picking
   from the EDA screen beats picking from a metric.

Outputs: ``results/task2_feature_selection.txt`` and four CSVs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

_HERE = Path(__file__).resolve().parent
SUBMISSION_ROOT = _HERE.parent
for _p in (str(_HERE), str(SUBMISSION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from best_model.utils import FEATURE_SET_NAMES, extract_raw_feature_frame  # noqa: E402

import task2_cv as cv  # noqa: E402

MAX_PCA_COMPONENTS = 20
MAX_GREEDY_FEATURES = 12


def build_matrix(df: pd.DataFrame, feature_set: str) -> tuple[np.ndarray, list[str]]:
    """Raw (un-imputed) feature matrix, so per-fold preprocessing stays honest."""
    frame = extract_raw_feature_frame(df, feature_set=feature_set)
    return frame.to_numpy(dtype=float), [str(c) for c in frame.columns]


def fit_preprocessor(X_train: np.ndarray, col_idx: list[int]) -> dict[str, np.ndarray]:
    """Fit median imputation and standardisation for ``col_idx`` on training rows only.

    Columns that are constant on the training rows carry no information for the
    estimator and are dropped; ``cols`` records the surviving raw indices so the
    same subset can be applied to the validation block.
    """
    subset = X_train[:, col_idx]
    medians = np.nanmedian(subset, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    imputed = np.where(np.isnan(subset), medians[None, :], subset)
    varying = np.std(imputed, axis=0) > 0.0
    imputed = imputed[:, varying]
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return {
        "cols": np.asarray(col_idx, dtype=int)[varying],
        "medians": medians[varying],
        "mean": mean,
        "scale": scale,
    }


def apply_preprocessor(X: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    """Impute with training medians, then apply the training centre/scale."""
    subset = X[:, state["cols"]]
    imputed = np.where(np.isnan(subset), state["medians"][None, :], subset)
    return (imputed - state["mean"][None, :]) / state["scale"][None, :]


def fit_svd(X_train: np.ndarray) -> dict[str, np.ndarray]:
    """Plain NumPy SVD of the standardised training matrix.

    Returns the right singular vectors, singular values and explained variance
    ratio, so scree, Kaiser and loadings can all be read off the same object.
    """
    _, s, vt = np.linalg.svd(X_train, full_matrices=False)
    variance = s**2
    total = variance.sum()
    ratio = variance / total if total > 0 else np.zeros_like(variance)
    return {"V": vt.T, "s": s, "ratio": ratio}


def pca_scores(X: np.ndarray, svd: dict[str, np.ndarray], k: int) -> np.ndarray:
    """Project standardised rows onto the first ``k`` training principal axes."""
    return X @ svd["V"][:, :k]


def fit_logreg(X: np.ndarray, y: np.ndarray, c_param: float = cv.SHIPPED_C_PARAM) -> LogisticRegression:
    """The shipped estimator: L2 logistic regression with equal class priors."""
    return LogisticRegression(
        C=c_param, max_iter=8000, class_weight="balanced", random_state=42
    ).fit(X, y)


def oof_score(
    df: pd.DataFrame,
    X_raw: np.ndarray,
    col_idx: list[int],
    c_param: float = cv.SHIPPED_C_PARAM,
) -> float:
    """Pooled out-of-fold Balanced Accuracy using only ``col_idx`` columns.

    Preprocessing is refitted on each fold's training rows, so the score is
    leakage-free with respect to the transforms even though the subset itself
    was chosen with knowledge of these predictions.
    """
    y = df["PN"].to_numpy(dtype=int)
    probs, truths = [], []
    for train_mask, valid_mask in cv.expanding_folds(df):
        state = fit_preprocessor(X_raw[train_mask], col_idx)
        X_tr = apply_preprocessor(X_raw[train_mask], state)
        if X_tr.shape[1] == 0:  # every candidate column constant on this fold
            return float("-inf")
        X_va = apply_preprocessor(X_raw[valid_mask], state)
        probs.append(fit_logreg(X_tr, y[train_mask], c_param).predict_proba(X_va))
        truths.append(y[valid_mask])
    return float(balanced_accuracy_score(np.concatenate(truths), np.argmax(np.concatenate(probs), axis=1)))


def split_score(
    X_raw: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    valid_mask: np.ndarray,
    col_idx: list[int],
    c_param: float = cv.SHIPPED_C_PARAM,
) -> float:
    """Balanced Accuracy on one split, or -inf when the subset is degenerate.

    A single candidate column can be constant on the training part of an inner
    split (for example a quarter dummy for a quarter absent from that year).
    Such a subset carries no information and is scored as unusable rather than
    allowed to crash the search.
    """
    state = fit_preprocessor(X_raw[train_mask], col_idx)
    X_tr = apply_preprocessor(X_raw[train_mask], state)
    if X_tr.shape[1] == 0:
        return float("-inf")
    model = fit_logreg(X_tr, y[train_mask], c_param)
    pred = model.predict(apply_preprocessor(X_raw[valid_mask], state))
    return float(balanced_accuracy_score(y[valid_mask], pred))


def experiment_pca(df: pd.DataFrame, report: list[str], log: cv.ResultsLog) -> pd.DataFrame:
    """PCA on the parsimonious set and on the wide set, fitted inside each fold."""
    y = df["PN"].to_numpy(dtype=int)
    rows: list[dict[str, object]] = []

    for feature_set, ks in (
        ("fe_parsimonious", (2, 3, 4, 6, 8, 12, 16)),
        ("fe_focused_windows", (5, 10, 20, 40, 80)),
    ):
        X_raw, columns = build_matrix(df, feature_set)
        baseline = oof_score(df, X_raw, list(range(len(columns))))
        rows.append(
            {"feature_set": feature_set, "k": "none", "n_features": len(columns),
             "pca": False, "balanced_accuracy": round(baseline, 6),
             "explained_variance": "", "kaiser_components": ""}
        )
        print(f"  no PCA {feature_set:20s} n={len(columns):4d} -> {baseline:.4f}")

        for k in ks:
            fold_probs, fold_truths, ratios, kaiser = [], [], [], []
            for train_mask, valid_mask in cv.expanding_folds(df):
                state = fit_preprocessor(X_raw[train_mask], list(range(X_raw.shape[1])))
                X_tr = apply_preprocessor(X_raw[train_mask], state)
                X_va = apply_preprocessor(X_raw[valid_mask], state)
                svd = fit_svd(X_tr)
                k_eff = min(k, svd["V"].shape[1])
                model = fit_logreg(pca_scores(X_tr, svd, k_eff), y[train_mask])
                fold_probs.append(model.predict_proba(pca_scores(X_va, svd, k_eff)))
                fold_truths.append(y[valid_mask])
                ratios.append(float(svd["ratio"][:k_eff].sum()))
                kaiser.append(int(np.sum(svd["ratio"] > 1.0 / X_tr.shape[1])))

            score = balanced_accuracy_score(np.concatenate(fold_truths), np.argmax(np.concatenate(fold_probs), axis=1))
            rows.append(
                {"feature_set": feature_set, "k": k, "n_features": k_eff, "pca": True,
                 "balanced_accuracy": round(float(score), 6),
                 "explained_variance": round(float(np.mean(ratios)), 4),
                 "kaiser_components": int(np.mean(kaiser))}
            )
            print(f"  PCA {feature_set:20s} k={k:<3} -> {score:.4f}")

    table = pd.DataFrame(rows)
    log.extend(table.to_dict("records"))

    report.append("--- 1. PCA by hand-rolled SVD, fitted inside each fold ---")
    report.extend(table.to_string(index=False).splitlines())
    best_raw = table[~table["pca"]].sort_values("balanced_accuracy", ascending=False).iloc[0]
    best_pca = table[table["pca"]].sort_values("balanced_accuracy", ascending=False).iloc[0]
    report.append(
        f"best raw: {best_raw['balanced_accuracy']:.4f} ({best_raw['feature_set']}, "
        f"{best_raw['n_features']} features) vs best PCA: {best_pca['balanced_accuracy']:.4f} "
        f"({best_pca['feature_set']}, k={best_pca['k']})"
    )
    report.append(
        "verdict: PCA never wins, and on the 33-feature set it only approaches the raw score "
        "when almost no reduction is left (k=16). Unsupervised variance is not class "
        "separation here: the leading axes are dominated by the SST seasonal cycle and by "
        "overall phytoplankton magnitude, both shared by all four classes."
    )
    report.append("")
    return table


def scree_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-component variance explained and Kaiser count on the full training set."""
    X_raw, columns = build_matrix(df, "fe_parsimonious")
    state = fit_preprocessor(X_raw, list(range(X_raw.shape[1])))
    X = apply_preprocessor(X_raw, state)
    svd = fit_svd(X)
    p = X.shape[1]
    rows, cumulative = [], 0.0
    for i, ratio in enumerate(svd["ratio"][:MAX_PCA_COMPONENTS]):
        cumulative += float(ratio)
        rows.append(
            {"component": i + 1, "singular_value": round(float(svd["s"][i]), 4),
             "explained_variance": round(float(ratio), 6), "cumulative": round(cumulative, 6),
             "kaiser_keep": bool(ratio > 1.0 / p),
             "top_loadings": "; ".join(
                 f"{columns[j]}={svd['V'][j, i]:+.3f}"
                 for j in np.argsort(-np.abs(svd["V"][:, i]))[:5]
             )}
        )
    return pd.DataFrame(rows)


def greedy_pooled(df: pd.DataFrame, X_raw: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Greedy forward selection scored on the pooled out-of-fold predictions."""
    rows: list[dict[str, object]] = []
    chosen: list[int] = []
    remaining = list(range(len(columns)))
    # The path is walked to the end rather than stopped at the first
    # non-improving step: Balanced Accuracy is not monotone in the number of
    # features, so the whole curve is the honest output and the best point on it
    # is the one a non-nested report would have picked.
    while remaining and len(chosen) < MAX_GREEDY_FEATURES:
        score, j = max((oof_score(df, X_raw, chosen + [k]), k) for k in remaining)
        chosen.append(j)
        remaining.remove(j)
        rows.append({"step": len(chosen), "n_features": len(chosen),
                     "balanced_accuracy": round(float(score), 6), "added": columns[j]})
        print(f"  pooled step {len(chosen):2d}: +{columns[j]:22s} -> {score:.4f}")
    return pd.DataFrame(rows)


def greedy_nested(df: pd.DataFrame, X_raw: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """The same greedy rule, re-run inside every outer fold using inner LOO-year.

    The subset is chosen from the fold's training rows only, which is the only
    way the resulting score can be read as a generalisation estimate.
    """
    y = df["PN"].to_numpy(dtype=int)
    year = df["Year"].to_numpy(dtype=int)
    rows: list[dict[str, object]] = []

    for (fold_name, _, _), (train_mask, valid_mask) in zip(cv.FOLDS, cv.expanding_folds(df)):
        inner_years = sorted(set(year[train_mask].tolist()))
        chosen: list[int] = []
        best_inner = -np.inf
        best_subset: list[int] = []
        remaining = list(range(len(columns)))

        while remaining and len(chosen) < MAX_GREEDY_FEATURES:
            scored: list[tuple[float, int]] = []
            for j in remaining:
                cols = chosen + [j]
                fold_scores = []
                for held in inner_years:
                    inner_train = train_mask & (year != held)
                    inner_valid = train_mask & (year == held)
                    if np.unique(y[inner_valid]).size < 2 or np.unique(y[inner_train]).size < 2:
                        continue
                    score_inner = split_score(X_raw, y, inner_train, inner_valid, cols)
                    if np.isfinite(score_inner):
                        fold_scores.append(score_inner)
                scored.append((float(np.mean(fold_scores)) if fold_scores else -np.inf, j))
            score, j = max(scored)
            chosen.append(j)
            remaining.remove(j)
            if score > best_inner:
                best_inner = score
                best_subset = list(chosen)

        chosen = best_subset or chosen
        outer = split_score(X_raw, y, train_mask, valid_mask, chosen)
        rows.append({"fold": fold_name, "n_selected": len(chosen),
                     "selected": " ".join(columns[j] for j in chosen),
                     "inner_score": round(float(best_inner), 6),
                     "balanced_accuracy": round(outer, 6)})
        print(f"  nested {fold_name:10s} k={len(chosen):2d} inner={best_inner:.4f} outer={outer:.4f}")
    return pd.DataFrame(rows)


def experiment_selection(df: pd.DataFrame, report: list[str]) -> None:
    """Pooled-versus-nested comparison on the parsimonious candidate pool."""
    X_raw, columns = build_matrix(df, "fe_parsimonious")

    pooled = greedy_pooled(df, X_raw, columns)
    nested = greedy_nested(df, X_raw, columns)
    nested_mean = float(nested["balanced_accuracy"].mean())

    # One tidy long table: the two procedures have different columns, so they share
    # a schema rather than being stacked with holes.
    tidy = pd.DataFrame(
        [{"mode": "pooled", "step": int(r.step), "n_features": int(r.n_features),
          "balanced_accuracy": r.balanced_accuracy, "added": r.added,
          "fold": "", "selected": "", "inner_score": ""}
         for r in pooled.itertuples()] +
        [{"mode": "nested", "step": "", "n_features": int(r.n_selected),
          "balanced_accuracy": r.balanced_accuracy, "added": "",
          "fold": r.fold, "selected": r.selected, "inner_score": r.inner_score}
         for r in nested.itertuples()]
    )
    tidy.to_csv(cv.RESULTS_DIR / "feature_selection_greedy.csv", index=False)

    report.append("--- 2a. Greedy forward selection scored on POOLED OOF (optimistic) ---")
    report.extend(pooled.to_string(index=False).splitlines())
    report.append(
        f"pooled-selection score: {pooled['balanced_accuracy'].iloc[-1]:.4f} with "
        f"{int(pooled['n_features'].iloc[-1])} features"
    )
    report.append("")
    report.append("--- 2b. Same procedure nested inside every fold (honest) ---")
    report.extend(nested.to_string(index=False).splitlines())
    report.append(f"nested score: {nested_mean:.4f} (mean over the three outer folds)")
    report.append(
        "verdict: the pooled number is selection-optimistic, because the subset is chosen "
        "with knowledge of all three validation blocks. Quoting it as a generalisation "
        "estimate would be wrong; every selected-subset number in this report is given "
        "together with its nested counterpart, and the nested value is the one to trust."
    )
    report.append("")


def experiment_domain_sets(df: pd.DataFrame, report: list[str]) -> pd.DataFrame:
    """Every named candidate feature set under the shipped estimator, plus |r| pruning."""
    rows = []
    for feature_set in FEATURE_SET_NAMES:
        result = cv.run_oof(df, feature_set=feature_set)
        row = {"feature_set": feature_set, "n_features": result.n_features,
               "balanced_accuracy": round(result.balanced_accuracy, 6),
               "recall_class1": round(result.per_class_recall[1], 4),
               "recall_class2": round(result.per_class_recall[2], 4)}
        rows.append(row)
        print(f"  {feature_set:24s} n={result.n_features:4d} -> {result.balanced_accuracy:.4f}")

    table = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    report.append("--- 3a. Domain candidate feature sets (logreg C=0.03, equal priors) ---")
    report.extend(table.to_string(index=False).splitlines())
    report.append("")

    # |r| pruning inside each fold: drop the later column of every pair above 0.9.
    X_raw, columns = build_matrix(df, "fe_focused_windows")
    y = df["PN"].to_numpy(dtype=int)
    kept_sizes, probs, truths = [], [], []
    for train_mask, valid_mask in cv.expanding_folds(df):
        all_cols = list(range(X_raw.shape[1]))
        state = fit_preprocessor(X_raw[train_mask], all_cols)
        X_tr = apply_preprocessor(X_raw[train_mask], state)
        X_va = apply_preprocessor(X_raw[valid_mask], state)
        corr = np.nan_to_num(np.corrcoef(X_tr, rowvar=False))
        keep: list[int] = []
        for j in range(corr.shape[0]):
            if all(abs(corr[j, i]) < 0.9 for i in keep):
                keep.append(j)
        kept_sizes.append(len(keep))
        probs.append(fit_logreg(X_tr[:, keep], y[train_mask]).predict_proba(X_va[:, keep]))
        truths.append(y[valid_mask])

    y_true_all, y_pred_all = np.concatenate(truths), np.argmax(np.concatenate(probs), axis=1)
    pruned = float(balanced_accuracy_score(y_true_all, y_pred_all))
    recalls = cv.per_class_recall(y_true_all, y_pred_all)
    prune_row = {"feature_set": "fe_focused_windows_absr_lt_0.9",
                 "n_features": int(np.mean(kept_sizes)),
                 "balanced_accuracy": round(pruned, 6),
                 "recall_class1": round(recalls[1], 4), "recall_class2": round(recalls[2], 4)}
    table = pd.concat([table, pd.DataFrame([prune_row])], ignore_index=True)
    table.to_csv(cv.RESULTS_DIR / "feature_selection_domain_sets.csv", index=False)

    report.append("--- 3b. |r| >= 0.9 pruning applied inside each fold on the 227-feature set ---")
    report.append(f"kept {prune_row['n_features']} columns on average -> {pruned:.4f}")
    report.append(
        "verdict: removing collinear duplicates does not rescue the wide set; what remains is "
        "still far too many columns for 41 class-1 rows."
    )
    report.append("")
    return table


def main() -> None:
    df = cv.load_train_frame()
    report: list[str] = ["=== Task 2 feature selection / reduction ===", ""]

    pca_log = cv.ResultsLog("feature_selection_pca")
    pca_log.path.unlink(missing_ok=True)
    experiment_pca(df, report, pca_log)

    scree = scree_table(df)
    scree.to_csv(cv.RESULTS_DIR / "feature_selection_scree.csv", index=False)
    report.append("--- scree / Kaiser / loadings for the shipped feature set ---")
    report.extend(scree.head(10).to_string(index=False).splitlines())
    report.append(
        f"Kaiser keeps {int(scree['kaiser_keep'].sum())} of the {scree.shape[0]} components shown, "
        "which is far too permissive for a task with 41 minority rows."
    )
    report.append("")

    experiment_selection(df, report)

    experiment_domain_sets(df, report)

    path = cv.write_text_report("task2_feature_selection", report)
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
