import argparse
import glob
import os
import re
import sys
import zipfile
from pathlib import Path
import kaggle

import numpy as np
import pandas as pd

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except Exception:
    KAGGLE_AVAILABLE = False


try:
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except Exception:
    PLOTTING_AVAILABLE = False


def download_dataset():
    if not KAGGLE_AVAILABLE:
        print("Kaggle API not available. Install the kaggle package and configure kaggle.json if you want automatic download.")
        return False

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        print("Failed to authenticate Kaggle API. Ensure kaggle.json is configured correctly.")
        print(exc)
        return False

    print("Downloading dataset from Kaggle: gokulrajkmv/unemployment-in-india")
    try:
        api.dataset_download_files("gokulrajkmv/unemployment-in-india", path=".", unzip=True)
    except Exception as exc:
        print("Failed to download or unzip dataset from Kaggle.")
        print(exc)
        return False

    return True


def extract_zip_file(zip_path, extract_dir=None):
    extract_dir = Path(extract_dir or ".")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return [str(path) for path in extract_dir.rglob("*.csv")]


def find_csv_files(dataset_path=None):
    if dataset_path:
        dataset_path = Path(dataset_path)
        if dataset_path.is_file():
            if dataset_path.suffix.lower() == ".csv":
                return [str(dataset_path)]
            if dataset_path.suffix.lower() == ".zip":
                print(f"Extracting CSV files from zip: {dataset_path}")
                return extract_zip_file(dataset_path, extract_dir=dataset_path.parent)
            raise ValueError(f"Unsupported dataset file type: {dataset_path.suffix}")
        if dataset_path.is_dir():
            return [str(path) for path in dataset_path.glob("*.csv")]
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    return glob.glob("*.csv")


def load_data(csv_files):
    if not csv_files:
        raise FileNotFoundError("No CSV files found in the current directory.")

    frames = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            print(f"Loaded {csv_file}: shape={df.shape}")
            frames.append(df)
        except Exception as exc:
            print(f"Skipping {csv_file}: failed to read CSV ({exc})")

    if not frames:
        raise ValueError("No CSV files could be loaded.")

    if len(frames) == 1:
        return frames[0]

    return pd.concat(frames, ignore_index=True)


def clean_column_names(df):
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", col.strip()).replace("/", "_").replace("-", "_") for col in df.columns]
    return df


def identify_columns(df):
    lower_cols = {col.lower(): col for col in df.columns}
    year_col = next((col for key, col in lower_cols.items() if key == "year"), None)
    month_col = next((col for key, col in lower_cols.items() if key in {"month", "months"}), None)
    state_col = next((col for key, col in lower_cols.items() if key in {"state", "region", "states", "state_name"}), None)
    rate_col = None

    rate_candidates = [col for col in df.columns if "unemployment" in col.lower() or "rate" in col.lower()]
    if rate_candidates:
        # prefer explicit unemployment rate columns
        rate_candidates = sorted(rate_candidates, key=lambda c: ("unemployment" not in c.lower(), "rate" not in c.lower(), len(c)))
        rate_col = rate_candidates[0]

    if rate_col is None and year_col is not None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        fallback = [col for col in numeric_cols if col not in {year_col, month_col}]
        if fallback:
            rate_col = fallback[0]

    return year_col, month_col, state_col, rate_col


def summarize_data(df):
    print("\n=== Dataset Summary ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(df.columns.tolist())

    print("\nColumn types:")
    print(df.dtypes)

    print("\nMissing values by column:")
    print(df.isna().sum())

    print("\nSample rows:")
    print(df.head(10).to_string(index=False))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        print("\nNumeric summary statistics:")
        print(df[numeric_cols].describe().transpose())

    return numeric_cols


def covid_analysis(df, year_col, rate_col):
    if year_col is None or rate_col is None:
        return

    if not np.issubdtype(df[year_col].dtype, np.number):
        df[year_col] = pd.to_numeric(df[year_col], errors="coerce")

    years = sorted(df[year_col].dropna().unique())
    print(f"\nAvailable year range: {years[0]} to {years[-1]}")

    yearly = df.groupby(year_col)[rate_col].mean().reset_index()
    print("\nYearly average unemployment rate:")
    print(yearly.to_string(index=False))

    if 2019 in yearly[year_col].values and 2020 in yearly[year_col].values and 2021 in yearly[year_col].values:
        pre_covid = yearly.loc[yearly[year_col] == 2019, rate_col].iloc[0]
        covid_peak = yearly.loc[yearly[year_col] == 2020, rate_col].iloc[0]
        post_covid = yearly.loc[yearly[year_col] == 2021, rate_col].iloc[0]
        print("\nCovid impact summary:")
        print(f"  2019 average rate: {pre_covid:.3f}")
        print(f"  2020 average rate: {covid_peak:.3f}")
        print(f"  2021 average rate: {post_covid:.3f}")
        print(f"  Change 2019→2020: {covid_peak - pre_covid:+.3f}")
        print(f"  Change 2020→2021: {post_covid - covid_peak:+.3f}")
    else:
        print("\nCOVID-era years 2019-2021 are not all present in the dataset, so direct Covid comparison is limited.")

    return yearly


def state_analysis(df, state_col, rate_col, year_col=None):
    if state_col is None or rate_col is None:
        return

    state_avg = (
        df.groupby(state_col)[rate_col]
        .mean()
        .reset_index()
        .sort_values(by=rate_col, ascending=False)
    )
    print("\nState / region average unemployment rate:")
    print(state_avg.head(10).to_string(index=False))
    print(state_avg.tail(10).to_string(index=False))

    if year_col is not None:
        pivot = (
            df.groupby([state_col, year_col])[rate_col]
            .mean()
            .reset_index()
            .pivot(index=state_col, columns=year_col, values=rate_col)
        )
        print("\nSample state/year unemployment matrix (top 10 by recent average):")
        print(pivot.head(10).to_string())

    return state_avg


def seasonality_analysis(df, month_col, rate_col):
    if month_col is None or rate_col is None:
        return

    try:
        df[month_col] = df[month_col].astype(str)
        month_order = [str(i) for i in range(1, 13)]
        monthly = (
            df.groupby(month_col)[rate_col]
            .mean()
            .reindex(month_order)
            .dropna()
            .reset_index()
        )
        if not monthly.empty:
            print("\nAverage unemployment rate by month:")
            print(monthly.to_string(index=False))
            return monthly
    except Exception:
        pass

    print("\nNo clear monthly/seasonal pattern could be computed from the month column.")
    return None


def plot_rate_series(yearly, title="Unemployment Rate by Year"):
    if not PLOTTING_AVAILABLE:
        print("\nMatplotlib not installed; skipping plots.")
        return

    plt.figure(figsize=(8, 4))
    plt.plot(yearly.iloc[:, 0], yearly.iloc[:, 1], marker="o", linestyle="-", color="tab:blue")
    plt.title(title)
    plt.xlabel(yearly.columns[0])
    plt.ylabel(yearly.columns[1])
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def analyze_unemployment(df):
    print("\n=== Unemployment Rate Analysis ===")
    df = clean_column_names(df)

    year_col, month_col, state_col, rate_col = identify_columns(df)
    if rate_col is None:
        print("Could not identify an unemployment rate column. Please ensure the dataset contains a rate or unemployment column.")
        return

    print(f"Using rate column: {rate_col}")
    if year_col:
        print(f"Detected year column: {year_col}")
    if month_col:
        print(f"Detected month column: {month_col}")
    if state_col:
        print(f"Detected state/region column: {state_col}")

    if year_col:
        yearly = covid_analysis(df, year_col, rate_col)
        if yearly is not None:
            plot_rate_series(yearly, title="Average Unemployment Rate by Year")

    state_analysis(df, state_col, rate_col, year_col)
    seasonality_analysis(df, month_col, rate_col)

    if len(df.columns) > 5:
        print("\nColumns included in this dataset:")
        print(df.columns.tolist())


def main():
    parser = argparse.ArgumentParser(description="Analyze unemployment rate data from the Kaggle India unemployment dataset.")
    parser.add_argument(
        "--dataset",
        dest="dataset_path",
        default=None,
        help="Path to the CSV file, ZIP archive, or directory containing the dataset.",
    )
    args = parser.parse_args()

    try:
        csv_files = find_csv_files(args.dataset_path)
    except Exception as exc:
        print(f"Error locating dataset files: {exc}")
        sys.exit(1)

    if not csv_files:
        print("No CSV files were found in the current directory.")
        if args.dataset_path is None and download_dataset():
            csv_files = find_csv_files()

    if not csv_files:
        print("\nPlease provide the dataset path or download the Kaggle dataset manually from:")
        print("https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india")
        print("Then place the CSV file(s) in the same folder as Task2.py or pass --dataset <path> and rerun this script.")
        sys.exit(1)

    df = load_data(csv_files)
    summarize_data(df)
    analyze_unemployment(df)


if __name__ == "__main__":
    main()
    