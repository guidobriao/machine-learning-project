from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEASON_CATEGORIES = ["Winter", "Spring", "Summer", "Fall"]
CLUSTER_CATEGORIES = [0, 1, 2, 3, 4, 5]

CORE_VARS = ["SST", "UI", "CHL", "CHL_uncertainty", "DIATO", "DINO", "MICRO", "NANO", "PICO"]
EXTRA_PHYTO_VARS = [
    "DIATO_uncertainty", "DINO_uncertainty",
    "HAPTO", "HAPTO_uncertainty",
    "GREEN", "GREEN_uncertainty",
    "PROKAR", "PROKAR_uncertainty",
    "PROCHLO", "PROCHLO_uncertainty",
    "MICRO_uncertainty", "NANO_uncertainty", "PICO_uncertainty",
]
ALL_22_VARS = CORE_VARS + EXTRA_PHYTO_VARS
ALWAYS_PRESENT_VARS = {"SST", "UI"}
WINDOWS = [(0, 3), (0, 7), (0, 14), (0, 45)]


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
        df = df.sort_values(sort_cols).reset_index(drop=True)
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


def extract_raw_feature_frame(
    df: pd.DataFrame,
    feature_set: str = "fe_focused_windows",
) -> pd.DataFrame:
    """Explicitly build engineered features ('fe_all22_windows' or 'fe_focused_windows')."""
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
        full_window_vars = ALL_22_VARS
        compact_vars: list[str] = []
    elif feature_set == "fe_focused_windows":
        full_window_vars = CORE_VARS
        compact_vars = EXTRA_PHYTO_VARS
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    for var in full_window_vars:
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

    for var in compact_vars:
        mat15 = _lag_matrix(df, var, 0, 14)
        lag0 = mat15[:, 0]
        w_mean, _, _ = _window_stats(mat15)
        feats[f"{var}_lag0"] = lag0
        feats[f"{var}_lag0_isna"] = np.isnan(lag0).astype(float)
        feats[f"{var}_w0_14_mean"] = w_mean
        feats[f"{var}_w0_14_valid_frac"] = np.mean(~np.isnan(mat15), axis=1)

    chl0 = np.maximum(feats["CHL_lag0"], 0.0)
    feats["log1p_CHL_lag0"] = np.log1p(chl0)
    feats["CHL_snr_lag0"] = feats["CHL_lag0"] / (np.abs(feats["CHL_uncertainty_lag0"]) + 1e-3)

    return pd.DataFrame(feats, index=df.index)


def fit_feature_matrix(
    df: pd.DataFrame,
    feature_set: str = "fe_focused_windows",
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation + standardization parameters on training data only."""
    raw_df = extract_raw_feature_frame(df, feature_set=feature_set)
    feature_names = list(raw_df.columns)
    X_raw = raw_df.to_numpy(dtype=float)

    medians = np.nanmedian(X_raw, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    X_imp = np.where(np.isnan(X_raw), medians[None, :], X_raw)

    mean = np.mean(X_imp, axis=0)
    scale = np.std(X_imp, axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)

    X_scaled = (X_imp - mean[None, :]) / scale[None, :]
    return X_scaled, feature_names, medians, mean, scale


def transform_feature_matrix(
    df: pd.DataFrame,
    medians: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    feature_set: str = "fe_focused_windows",
) -> np.ndarray:
    """Apply saved training medians and standardizer to new rows."""
    raw_df = extract_raw_feature_frame(df, feature_set=feature_set)
    X_raw = raw_df.to_numpy(dtype=float)
    X_imp = np.where(np.isnan(X_raw), medians[None, :], X_raw)
    return (X_imp - mean[None, :]) / scale[None, :]
