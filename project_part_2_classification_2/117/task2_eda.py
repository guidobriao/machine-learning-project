from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


def load_task2_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(path)
        print("Sheet names:", xls.sheet_names)
        df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
    else:
        df = pd.read_csv(path)
    return df


def main() -> None:
    candidates = [
        Path("data/classification_task2_train.xlsx"),
        Path("classification_task2_train.xlsx"),
        Path("data/classification_task2_train.csv"),
        Path("classification_task2_train.csv"),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("Could not locate classification_task2_train.{xlsx,csv}")

    df = load_task2_raw(data_path)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    if "Date" in df.columns:
        dt = pd.to_datetime(df["Date"], errors="coerce")
        print(f"Date range: {dt.min()} -> {dt.max()} (unparsed={dt.isna().sum()})")

    if "Year" in df.columns:
        print("\nRows per year:")
        print(df["Year"].value_counts(dropna=False).sort_index())

    if "PN" in df.columns:
        print("\nTarget PN class counts & proportions:")
        counts = df["PN"].value_counts(dropna=False).sort_index()
        props = df["PN"].value_counts(normalize=True, dropna=False).sort_index()
        for k in counts.index:
            print(f"  PN={k}: {counts[k]} ({props[k]:.2%})")
        if "Year" in df.columns:
            print("\nPN by Year:")
            print(pd.crosstab(df["Year"].fillna(-1), df["PN"].fillna(-1), margins=True))

    # Inspect lag column naming and indices (*_lag#)
    lag_cols = [c for c in df.columns if re.search(r"_lag\d+$", c)]
    lag_nums = sorted({int(re.search(r"_lag(\d+)$", c).group(1)) for c in lag_cols})
    non_lag_cols = [c for c in df.columns if c not in lag_cols]
    print(f"\nNon-lag columns ({len(non_lag_cols)}): {non_lag_cols}")
    print(f"Lag columns ({len(lag_cols)}), lag numbers present: {lag_nums[:15]} ... (total distinct lags: {len(lag_nums)})")

    # Missingness summary
    miss = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_n": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print("\nNon-lag columns missingness:")
    print(miss.loc[non_lag_cols].sort_values("missing_pct", ascending=False))

    if lag_cols:
        lag_miss_mean = df[lag_cols].isna().mean().mul(100)
        print("\nLag columns missing % summary (min / median / max):",
              f"{lag_miss_mean.min():.2f}% / {lag_miss_mean.median():.2f}% / {lag_miss_mean.max():.2f}%")

    # Check spatial_cluster and Season values/types
    for col in ["spatial_cluster", "Season"]:
        if col in df.columns:
            print(f"\n{col} ({df[col].dtype}): {df[col].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()