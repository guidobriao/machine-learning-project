"""Explicit feature construction for Task 2 (PN class); no library wrappers.

Everything here is plain NumPy/Pandas: lags are read from the released *_lag{k}
columns, windows are aggregations of those lags, and the preprocessing state
(medians / means / scales / kept columns) is fitted on training rows only and
stored as plain arrays inside ``model.pkl``.

The module is deliberately standalone: it imports with nothing but the three
files in ``best_model/`` and imports no ``sklearn`` symbol at all, which keeps
``my_model.py`` free of any prohibited wrapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

SEASON_CATEGORIES = ("Winter", "Spring", "Summer", "Fall")
CLUSTER_CATEGORIES = (0, 1, 2, 3, 4, 5)

CORE_VARS = ("SST", "UI", "CHL", "CHL_uncertainty", "DIATO", "DINO", "MICRO", "NANO", "PICO")
EXTRA_PHYTO_VARS = (
    "DIATO_uncertainty",
    "DINO_uncertainty",
    "HAPTO",
    "HAPTO_uncertainty",
    "GREEN",
    "GREEN_uncertainty",
    "PROKAR",
    "PROKAR_uncertainty",
    "PROCHLO",
    "PROCHLO_uncertainty",
    "MICRO_uncertainty",
    "NANO_uncertainty",
    "PICO_uncertainty",
)
ALL_22_VARS = CORE_VARS + EXTRA_PHYTO_VARS
ALWAYS_PRESENT_VARS = frozenset({"SST", "UI"})
PHYTO_FRACTIONS = ("DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO")
WINDOWS = ((0, 3), (0, 7), (0, 14), (0, 45))

# Domain screen behind the shipped set. Kruskal-Wallis p-values on lag0 are
# SST 7.7e-08, DIATO 5.1e-04, MICRO 3.9e-04, DINO 2.4e-03, CHL 1.3e-03,
# PICO 2.9e-02, NANO 0.12, CHL_uncertainty 0.055, UI 0.40. NANO is retained as
# the last size class, CHL_uncertainty as the measurement noise of CHL, and UI
# because it is the only always-observed physical driver and its 7-day window is
# the only place where driver dynamics enter.
DOMAIN_VARS = CORE_VARS

FEATURE_SET_NAMES = (
    "fe_parsimonious",
    "fe_parsimonious_noflags",
    "fe_parsimonious_lag0",
    "fe_parsimonious_win45",
    "fe_compositional",
    "fe_all22_lag0",
    "fe_focused_windows",
    "fe_all22_windows",
)

SHIPPED_FEATURE_SET = "fe_parsimonious"


def parse_input_dataframe(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load an .xlsx/.csv file (or copy a DataFrame) and sort explicitly by Date."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        path = Path(source)
        if path.suffix.lower() == ".xlsx":
            xls = pd.ExcelFile(path)
            df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
        else:
            df = pd.read_csv(path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        sort_cols = ["Date", "spatial_cluster"] if "spatial_cluster" in df.columns else ["Date"]
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return df


def _lag_matrix(df: pd.DataFrame, var: str, start: int, end: int) -> np.ndarray:
    n = len(df)
    cols = [f"{var}_lag{k}" for k in range(start, end + 1)]
    out = np.full((n, len(cols)), np.nan, dtype=float)
    for j, col in enumerate(cols):
        if col in df.columns:
            out[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return out


def _window_stats(sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = sub.shape[0]
    valid_counts = np.sum(~np.isnan(sub), axis=1)
    has_any = valid_counts > 0
    w_mean = np.full(n, np.nan, dtype=float)
    w_std = np.zeros(n, dtype=float)
    w_max = np.full(n, np.nan, dtype=float)
    if np.any(has_any):
        w_mean[has_any] = np.nanmean(sub[has_any], axis=1)
        w_max[has_any] = np.nanmax(sub[has_any], axis=1)
    has_two = valid_counts >= 2
    if np.any(has_two):
        w_std[has_two] = np.nanstd(sub[has_two], axis=1)
    return w_mean, w_std, w_max


def _time_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Seasonal position: one continuous harmonic pair plus the four quarters.

    Two harmonics were measured too (0.4010 vs 0.4557 pooled OOF) and are worse:
    with 41 class-1 rows, extra periodic terms only add variance. Dropping the
    quarter dummies entirely costs 2.1 pp, so the seasonal prior is real but the
    smooth harmonic alone does not capture it.
    """
    n = len(df)
    if "Date" in df.columns and df["Date"].notna().any():
        dt = pd.to_datetime(df["Date"], errors="coerce")
        doy = dt.dt.dayofyear.fillna(1).to_numpy(dtype=float)
    else:
        doy = np.ones(n, dtype=float)

    feats: dict[str, np.ndarray] = {
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.0),
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.0),
    }
    season = df["Season"].astype(str) if "Season" in df.columns else pd.Series("", index=df.index)
    for cat in SEASON_CATEGORIES:
        feats[f"season_{cat}"] = (season == cat).to_numpy(dtype=float)
    return feats


def _cluster_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Spatial cluster as six dummies.

    An extra ``cluster_rare`` flag for clusters {1, 3} was measured and is
    harmful (0.4546 vs 0.4557): it throws away which of the two rare clusters a
    row belongs to while adding a seventh collinear column.
    """
    if "spatial_cluster" in df.columns:
        cluster = pd.to_numeric(df["spatial_cluster"], errors="coerce").fillna(-1)
    else:
        cluster = pd.Series(-1, index=df.index)
    return {f"cluster_{c}": (cluster == c).to_numpy(dtype=float) for c in CLUSTER_CATEGORIES}


def _lag0_block(
    df: pd.DataFrame,
    variables: tuple[str, ...],
    with_flags: bool = True,
) -> dict[str, np.ndarray]:
    """Concurrent value of each variable, plus its missingness indicator."""
    feats: dict[str, np.ndarray] = {}
    for var in variables:
        lag0 = _lag_matrix(df, var, 0, 45)[:, 0]
        feats[f"{var}_lag0"] = lag0
        if with_flags and var not in ALWAYS_PRESENT_VARS:
            feats[f"{var}_lag0_isna"] = np.isnan(lag0).astype(float)
    return feats


def _window_block(
    df: pd.DataFrame,
    variables: tuple[str, ...],
    windows: tuple[tuple[int, int], ...],
    with_valid_frac: bool = False,
) -> dict[str, np.ndarray]:
    """Trailing-window mean/std/max of each variable over the given lag spans."""
    feats: dict[str, np.ndarray] = {}
    for var in variables:
        mat = _lag_matrix(df, var, 0, 45)
        for start, end in windows:
            sub = mat[:, start : end + 1]
            w_mean, w_std, w_max = _window_stats(sub)
            feats[f"{var}_w{start}_{end}_mean"] = w_mean
            feats[f"{var}_w{start}_{end}_std"] = w_std
            feats[f"{var}_w{start}_{end}_max"] = w_max
            if with_valid_frac and var not in ALWAYS_PRESENT_VARS:
                feats[f"{var}_w{start}_{end}_valid_frac"] = np.mean(~np.isnan(sub), axis=1)
    return feats


def _clr_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Centred log-ratio of the nine cell counts (compositional alternative).

    The nine fractions are NOT closed to 1 in this dataset: on complete rows the
    row sums range 0.13-23.5, so this is a rescaling rather than a genuine
    isometric log-ratio. It is measured in ``task2_feature_selection.py`` and
    never shipped, which is why the transform survives only as an ablation.
    """
    cols = [f"{name}_lag0" for name in PHYTO_FRACTIONS]
    matrix = np.column_stack(
        [
            pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            if c in df.columns
            else np.full(len(df), np.nan)
            for c in cols
        ]
    )
    present = ~np.isnan(matrix).any(axis=1)
    logs = np.log(np.clip(matrix, 0.0, None) + 1e-6)
    out = np.full((len(df), len(cols)), np.nan, dtype=float)
    if np.any(present):
        out[present] = logs[present] - logs[present].mean(axis=1, keepdims=True)
    feats = {f"clr_{name}": out[:, j] for j, name in enumerate(PHYTO_FRACTIONS)}
    feats["phyto_any"] = present.astype(float)
    return feats


def _focused_window_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Original 227-feature recipe, kept so the ablation is reproducible."""
    feats: dict[str, np.ndarray] = {}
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
        w_mean, _, _ = _window_stats(mat15)
        feats[f"{var}_lag0"] = mat15[:, 0]
        feats[f"{var}_lag0_isna"] = np.isnan(mat15[:, 0]).astype(float)
        feats[f"{var}_w0_14_mean"] = w_mean
        feats[f"{var}_w0_14_valid_frac"] = np.mean(~np.isnan(mat15), axis=1)
    feats["log1p_CHL_lag0"] = np.log1p(np.maximum(feats["CHL_lag0"], 0.0))
    feats["CHL_snr_lag0"] = feats["CHL_lag0"] / (np.abs(feats["CHL_uncertainty_lag0"]) + 1e-3)
    return feats


def _all22_window_block(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Original widest recipe (~400 features), kept so the ablation is reproducible."""
    feats: dict[str, np.ndarray] = {}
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
    return feats


def extract_raw_feature_frame(df: pd.DataFrame, feature_set: str = SHIPPED_FEATURE_SET) -> pd.DataFrame:
    """Build the engineered features for a named feature set (explicit, no wrappers)."""
    feats: dict[str, np.ndarray] = {}
    feats.update(_time_block(df))
    feats.update(_cluster_block(df))

    if feature_set == "fe_parsimonious":
        feats.update(_lag0_block(df, CORE_VARS))
        feats.update(_window_block(df, ("SST", "UI"), ((0, 7),)))
    elif feature_set == "fe_parsimonious_noflags":
        feats.update(_lag0_block(df, CORE_VARS, with_flags=False))
        feats.update(_window_block(df, ("SST", "UI"), ((0, 7),)))
    elif feature_set == "fe_parsimonious_lag0":
        feats.update(_lag0_block(df, CORE_VARS))
    elif feature_set == "fe_parsimonious_win45":
        feats.update(_lag0_block(df, CORE_VARS))
        feats.update(_window_block(df, ("SST", "UI"), ((0, 7), (0, 45))))
    elif feature_set == "fe_compositional":
        feats.update(_lag0_block(df, CORE_VARS))
        feats.update(_window_block(df, ("SST", "UI"), ((0, 7),)))
        feats.update(_clr_block(df))
    elif feature_set == "fe_all22_lag0":
        feats.update(_lag0_block(df, ALL_22_VARS))
        feats.update(_window_block(df, ("SST", "UI"), ((0, 7),)))
    elif feature_set == "fe_focused_windows":
        feats.update(_focused_window_block(df))
    elif feature_set == "fe_all22_windows":
        feats.update(_all22_window_block(df))
    else:
        raise ValueError(f"Unknown feature_set {feature_set!r}; known: {FEATURE_SET_NAMES}")

    return pd.DataFrame(feats, index=df.index)


def fit_feature_matrix(
    df: pd.DataFrame,
    feature_set: str = SHIPPED_FEATURE_SET,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Fit median imputation + standardisation on training rows only.

    Columns that are constant on the training rows after imputation carry no
    information, so they are dropped here. The drop mask is part of the fitted
    state, which guarantees that the shipped matrix and the transform of a new
    row always have identical width.
    """
    raw = extract_raw_feature_frame(df, feature_set=feature_set)
    columns = [str(c) for c in raw.columns]
    values = raw.to_numpy(dtype=float)

    medians = np.nanmedian(values, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    imputed = np.where(np.isnan(values), medians[None, :], values)

    keep = np.flatnonzero(np.nanstd(imputed, axis=0) > 0.0)
    imputed = imputed[:, keep]
    kept_names = [columns[j] for j in keep]

    means = np.mean(imputed, axis=0)
    scales = np.std(imputed, axis=0)
    scales = np.where(scales == 0.0, 1.0, scales)

    scaled = (imputed - means[None, :]) / scales[None, :]
    state: dict[str, Any] = {
        "medians": medians,
        "mean": means,
        "scale": scales,
        "keep": keep,
        "columns": np.asarray(columns, dtype=object),
        "feature_names": np.asarray(kept_names, dtype=object),
    }
    return scaled, kept_names, state


def transform_feature_matrix(
    df: pd.DataFrame,
    state: Mapping[str, Any],
    feature_set: str = SHIPPED_FEATURE_SET,
) -> np.ndarray:
    """Apply the stored training medians / centre / scale to new rows."""
    raw = extract_raw_feature_frame(df, feature_set=feature_set)
    columns = [str(c) for c in raw.columns]
    expected = [str(c) for c in state["columns"]]
    if columns != expected:
        missing = [c for c in expected if c not in columns]
        extra = [c for c in columns if c not in expected]
        raise ValueError(
            f"feature frame does not match the fitted model ({len(columns)} built vs "
            f"{len(expected)} expected); missing={missing[:5]} extra={extra[:5]}"
        )

    values = raw.to_numpy(dtype=float)
    medians = np.asarray(state["medians"], dtype=float)
    means = np.asarray(state["mean"], dtype=float)
    scales = np.asarray(state["scale"], dtype=float)
    keep = np.asarray(state["keep"], dtype=int)

    imputed = np.where(np.isnan(values), medians[None, :], values)
    imputed = imputed[:, keep]
    return (imputed - means[None, :]) / scales[None, :]
