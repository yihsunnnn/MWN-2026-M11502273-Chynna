
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("results/feature_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "cpu_usage",
    "server_temp",
    "power",
    "fan_rpm"
]

LABELS = {
    "cpu_usage": "CPU Usage (%)",
    "server_temp": "System Temperature (°C)",
    "power": "Power (W)",
    "fan_rpm": "Fan Speed (RPM)"
}

FILES = {
    "2026-10-04": INPUT_DIR / "Lavoisier_4metrics_1min.csv",
    "2026-10-27": INPUT_DIR / "Lavoisier_4metrics_20261027_1min.csv"
}

datasets = {}
statistics = []

sns.set_theme(style="whitegrid")

# Load datasets
for date, path in FILES.items():

    df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    ).dt.tz_convert("Asia/Taipei")

    df = df.sort_values("timestamp")

    df["elapsed_min"] = (
        df["timestamp"] - df["timestamp"].iloc[0]
    ).dt.total_seconds() / 60

    datasets[date] = df

    print("\n" + "=" * 60)
    print("Dataset:", date)
    print("Rows:", len(df))
    print("Missing values:")
    print(df[FEATURES].isna().sum())

    # Statistical analysis
    stats = df[FEATURES].agg([
        "count",
        "mean",
        "std",
        "min",
        "median",
        "max"
    ]).T

    stats["date"] = date
    stats["feature"] = stats.index

    statistics.append(stats.reset_index(drop=True))

    print("\nStatistics:")
    print(stats.round(4))

    # Pearson and Spearman correlation
    for method in ["pearson", "spearman"]:

        corr = df[FEATURES].corr(method=method)

        corr.to_csv(
            OUTPUT_DIR / f"{date}_{method}_correlation.csv"
        )

        corr = corr.rename(
            index=LABELS,
            columns=LABELS
        )

        plt.figure(figsize=(8, 7))

        sns.heatmap(
            corr,
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5
        )

        plt.title(
            f"{method.capitalize()} Correlation - {date}"
        )

        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{date}_{method}_heatmap.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

# Time-series comparison
for feature in FEATURES:

    plt.figure(figsize=(12, 4))

    for date, df in datasets.items():

        plt.plot(
            df["elapsed_min"],
            df[feature],
            label=date,
            linewidth=1.5
        )

    plt.xlabel("Elapsed Time (min)")
    plt.ylabel(LABELS[feature])
    plt.title(f"{LABELS[feature]} Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{feature}_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# Save statistical results
summary = pd.concat(statistics, ignore_index=True)

summary.to_csv(
    OUTPUT_DIR / "feature_statistics.csv",
    index=False
)

print("\n" + "=" * 60)
print("Analysis completed.")
print("Results saved to:", OUTPUT_DIR)
