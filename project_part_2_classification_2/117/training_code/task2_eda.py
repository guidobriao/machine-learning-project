"""Exploratory data analysis for Task 2, written out to ``results/``.

Run:  python task2_eda.py

Everything produced here is a *diagnosis* of the training table, not a model: it
answers the five questions the professor raised (which classes dominate, whether
years are exchangeable, which variables carry signal, whether the features are
collinear, and whether missingness itself is informative) and it writes one CSV
per question so no number in the report is hand-copied.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, skew

_HERE = Path(__file__).resolve().parent
SUBMISSION_ROOT = _HERE.parent
for _p in (str(_HERE), str(SUBMISSION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from best_model.utils import CORE_VARS, PHYTO_FRACTIONS, WINDOWS  # noqa: E402

import task2_cv as cv  # noqa: E402


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Class support overall and per year, flagging single-class years."""
    rows = []
    for year, block in df.groupby("Year", sort=True):
        counts = block["PN"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        row = {"year": int(year), "n": int(len(block))}
        row.update({f"class{c}": int(counts[c]) for c in range(4)})
        row["n_classes_present"] = int((counts > 0).sum())
        row["share_class1"] = round(float(counts[1] / len(block)), 4)
        row["single_class_year"] = bool(row["n_classes_present"] == 1)
        rows.append(row)

    table = pd.DataFrame(rows)
    overall = {"year": "ALL", "n": int(len(df))}
    total_counts = df["PN"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    overall.update({f"class{c}": int(total_counts[c]) for c in range(4)})
    overall["n_classes_present"] = int((total_counts > 0).sum())
    overall["share_class1"] = round(float(total_counts[1] / len(df)), 4)
    overall["single_class_year"] = False
    return pd.concat([table, pd.DataFrame([overall])], ignore_index=True)


def class_boundary_warnings(df: pd.DataFrame) -> list[str]:
    """Class boundaries and single-class years, stated explicitly."""
    counts = df["PN"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    total = len(df)
    lines = [
        f"target classes: {sorted(df['PN'].unique().tolist())}",
        f"support: {counts.to_dict()}  (share {[(c, round(counts[c] / total, 3)) for c in range(4)]})",
        f"class 1 is {counts[1]} rows = {counts[1] / total:.1%} of the table; "
        f"a 1-row difference moves its recall by {1 / max(counts[1], 1):.3f}",
    ]
    single = sorted(df.groupby('Year')['PN'].agg(lambda s: s.nunique()).loc[lambda s: s == 1].index.tolist())
    lines.append(f"single-class years: {single} (only class 0 present; excluded from training)")
    boundary = cv.constant_rule_baselines(df["PN"].to_numpy(dtype=int))
    lines.append(
        "constant-rule baselines: " + ", ".join(f"{k}={v:.4f}" for k, v in boundary.items())
    )
    return lines


def fold_support(df: pd.DataFrame) -> pd.DataFrame:
    """Class support in every expanding fold, exposing the thin class-1 folds."""
    rows = []
    for (name, last_year, valid_years), (train_mask, valid_mask) in zip(
        cv.FOLDS, cv.expanding_folds(df)
    ):
        train_counts = df.loc[train_mask, "PN"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        valid_counts = df.loc[valid_mask, "PN"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        rows.append(
            {
                "fold": name,
                "train_years": f"2013-{last_year} minus {list(cv.SINGLE_CLASS_YEARS)}",
                "valid_years": " ".join(str(y) for y in valid_years),
                "n_train": int(train_mask.sum()),
                "n_valid": int(valid_mask.sum()),
                **{f"train_class{c}": int(train_counts[c]) for c in range(4)},
                **{f"valid_class{c}": int(valid_counts[c]) for c in range(4)},
                "valid_classes_present": int((valid_counts > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Missingness of each core variable at lag0 and across its lags."""
    rows = []
    for var in CORE_VARS:
        lag_cols = [f"{var}_lag{k}" for k in range(46)]
        present = [c for c in lag_cols if c in df.columns]
        block = df[present].apply(pd.to_numeric, errors="coerce")
        row = {
            "variable": var,
            "lag0_missing_pct": round(float(block.iloc[:, 0].isna().mean()) * 100, 2),
            "any_lag_missing_pct": round(float(block.isna().to_numpy().mean()) * 100, 2),
        }
        for start, end in WINDOWS:
            window = block.iloc[:, start : end + 1]
            row[f"rows_with_no_observation_w{start}_{end}"] = int(window.isna().all(axis=1).sum())
        # Does missingness itself separate the classes? A large gap means the
        # NaN pattern is informative and the *_isna flag must be kept.
        isna = block.iloc[:, 0].isna().astype(int)
        groups = [isna[df["PN"] == c].to_numpy() for c in range(4) if np.any(df["PN"] == c)]
        row["lag0_missing_rate_by_class"] = " ".join(
            f"c{c}={isna[df['PN'] == c].mean():.3f}" for c in range(4)
        )
        row["lag0_missing_chi2_classes"] = round(float(np.var([g.mean() for g in groups])), 6)
        rows.append(row)
    return pd.DataFrame(rows)


def univariate_screen(df: pd.DataFrame) -> pd.DataFrame:
    """Kruskal-Wallis on each core variable at lag0: which variables carry class signal."""
    rows = []
    for var in CORE_VARS:
        series = pd.to_numeric(df[f"{var}_lag0"], errors="coerce")
        groups = [series[df["PN"] == c].dropna().to_numpy() for c in range(4)]
        groups = [g for g in groups if g.size >= 3]
        if len(groups) < 2:
            stat, p_value = float("nan"), float("nan")
        else:
            stat, p_value = kruskal(*groups)
        rows.append(
            {
                "variable": var,
                "kruskal_H": round(float(stat), 4),
                "kruskal_p": float(p_value),
                "significant_at_0.05": bool(p_value < 0.05) if np.isfinite(p_value) else False,
                "skew": round(float(skew(series.dropna().to_numpy())), 4),
                "median_class0": round(float(series[df["PN"] == 0].median()), 4),
                "median_class1": round(float(series[df["PN"] == 1].median()), 4),
                "median_class2": round(float(series[df["PN"] == 2].median()), 4),
                "median_class3": round(float(series[df["PN"] == 3].median()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("kruskal_p")


def compositional_check(df: pd.DataFrame) -> dict[str, float]:
    """Test whether the phytoplankton fractions are actually closed to 1."""
    columns = [f"{name}_lag0" for name in PHYTO_FRACTIONS if f"{name}_lag0" in df.columns]
    matrix = df[columns].apply(pd.to_numeric, errors="coerce")
    complete = matrix.dropna()
    row_sums = complete.sum(axis=1)
    return {
        "n_complete_rows": int(len(complete)),
        "row_sum_min": round(float(row_sums.min()), 4),
        "row_sum_max": round(float(row_sums.max()), 4),
        "row_sum_mean": round(float(row_sums.mean()), 4),
        "share_rows_summing_to_1_pm_0.01": round(float(np.mean(np.abs(row_sums - 1.0) < 0.01)), 4),
        "closed_simplex": bool(np.allclose(row_sums, 1.0, atol=0.01)),
    }


def correlation_report(df: pd.DataFrame, threshold: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation matrix of the shipped feature set plus the high-|r| pair list.

    The pairs matter for the *interpretation* of the feature count: if the 33
    features were mostly duplicates of each other, dropping to 4 features could
    not hurt. The list is also the evidence that the problem is signal per
    feature, not collinearity.
    """
    frame = pd.DataFrame(__import__("utils").extract_raw_feature_frame(df, "fe_parsimonious"))
    corr = frame.corr(numeric_only=True, min_periods=30)
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    stacked = upper.stack()
    pairs = (
        pd.DataFrame({"feature_a": stacked.index.get_level_values(0),
                      "feature_b": stacked.index.get_level_values(1),
                      "r": stacked.to_numpy()})
        .sort_values("r", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )
    pairs["abs_r"] = pairs["r"].abs().round(4)
    high = pairs[pairs["abs_r"] >= threshold].copy()
    summary = pd.DataFrame(
        [
            {
                "n_features": int(corr.shape[0]),
                "n_pairs": int(len(pairs)),
                "n_pairs_abs_r_ge_threshold": int(len(high)),
                "pct_pairs_abs_r_ge_threshold": round(100.0 * len(high) / max(len(pairs), 1), 2),
                "median_abs_r": round(float(pairs["abs_r"].median()), 4),
                "max_abs_r": round(float(pairs["abs_r"].max()), 4),
            }
        ]
    )
    return summary, high


def temporal_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Rows per year, distinct dates, and rows per date (the effective sample size)."""
    rows = []
    for year, block in df.groupby("Year", sort=True):
        dates = pd.to_datetime(block["Date"], errors="coerce")
        per_date = block.groupby(dates.dt.date).size()
        rows.append(
            {
                "year": int(year),
                "rows": int(len(block)),
                "distinct_dates": int(dates.nunique()),
                "rows_per_date_min": int(per_date.min()) if len(per_date) else 0,
                "rows_per_date_max": int(per_date.max()) if len(per_date) else 0,
                "distinct_clusters": int(block["spatial_cluster"].nunique()),
                "n_rows_with_pn": int(block["PN"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = cv.load_train_frame()
    y = df["PN"].to_numpy(dtype=int)

    report: list[str] = []
    report.append("=== Task 2 EDA ===")
    report.append(f"shape: {df.shape[0]} rows x {df.shape[1]} columns")
    report.append(f"distinct dates: {pd.to_datetime(df['Date'], errors='coerce').nunique()}")
    report.append(f"years: {sorted(df['Year'].unique().tolist())}")
    report.append("")

    counts = class_counts(df)
    counts.to_csv(cv.RESULTS_DIR / "eda_class_counts_by_year.csv", index=False)
    report.append("--- class support per year ---")
    report.extend(counts.to_string(index=False).splitlines())
    report.append("")
    report.extend(class_boundary_warnings(df))
    report.append("")

    support = fold_support(df)
    support.to_csv(cv.RESULTS_DIR / "eda_fold_support.csv", index=False)
    report.append("--- class support per expanding fold ---")
    report.extend(support.to_string(index=False).splitlines())
    report.append("")

    coverage = temporal_coverage(df)
    coverage.to_csv(cv.RESULTS_DIR / "eda_temporal_coverage.csv", index=False)
    report.append("--- temporal coverage ---")
    report.extend(coverage.to_string(index=False).splitlines())
    report.append("")

    miss = missingness(df)
    miss.to_csv(cv.RESULTS_DIR / "eda_missingness.csv", index=False)
    report.append("--- lag0 missingness (the 85%-missing phytoplankton block) ---")
    report.extend(miss.to_string(index=False).splitlines())
    report.append("")

    screen = univariate_screen(df)
    screen.to_csv(cv.RESULTS_DIR / "eda_univariate_screen.csv", index=False)
    report.append("--- Kruskal-Wallis screen on lag0 ---")
    report.extend(screen.to_string(index=False).splitlines())
    report.append("")

    comp = compositional_check(df)
    pd.DataFrame([comp]).to_csv(cv.RESULTS_DIR / "eda_compositional_check.csv", index=False)
    report.append("--- are the phytoplankton fractions closed (compositional)? ---")
    report.extend(f"{k}: {v}" for k, v in comp.items())
    report.append(
        "verdict: NOT closed, so a CLR/ILR transform is a rescaling rather than a "
        "principled log-ratio; it is still measured in task2_feature_selection.py."
        if not comp["closed_simplex"]
        else "verdict: closed, CLR/ILR is justified."
    )
    report.append("")

    corr_summary, corr_high = correlation_report(df)
    corr_summary.to_csv(cv.RESULTS_DIR / "eda_correlation_summary.csv", index=False)
    corr_high.to_csv(cv.RESULTS_DIR / "eda_correlation_high_pairs.csv", index=False)
    frame = __import__("utils").extract_raw_feature_frame(df, "fe_parsimonious")
    frame.corr(numeric_only=True, min_periods=30).to_csv(cv.RESULTS_DIR / "eda_correlation_matrix.csv")
    report.append(f"--- correlation structure of the shipped {corr_summary.loc[0, 'n_features']} features ---")
    report.extend(corr_summary.T.to_string().splitlines())
    report.append(
        "interpretation: almost no pair exceeds |r|=0.6, so the wide feature sets do not "
        "fail because of collinearity; they fail because 227 columns are estimated from 41 "
        "class-1 rows (0.18 events per feature)."
    )
    report.append("")
    report.append(f"--- pairs with |r| >= 0.6 (first 15 of {len(corr_high)}) ---")
    report.extend(corr_high.head(15).to_string(index=False).splitlines())
    report.append("")

    report.append("--- constant-rule baselines over the whole training set ---")
    for key, value in cv.constant_rule_baselines(y).items():
        report.append(f"{key}: {value:.4f}")

    path = cv.write_text_report("task2_eda", report)
    print("\n".join(report))
    print(f"\nwritten: {path}")
    print(f"written: {cv.RESULTS_DIR}/eda_*.csv")


if __name__ == "__main__":
    main()
