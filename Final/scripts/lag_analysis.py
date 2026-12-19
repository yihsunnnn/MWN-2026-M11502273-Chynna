
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("results/lag_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "2026-10-04": INPUT_DIR / "Lavoisier_4metrics_1min.csv",
    "2026-10-27": INPUT_DIR / "Lavoisier_4metrics_20261027_1min.csv"
}

FEATURES = ["cpu_usage", "power", "fan_rpm"]

LABELS = {
    "cpu_usage": "CPU Usage",
    "power": "Power",
    "fan_rpm": "Fan Speed"
}

LAGS = range(-20, 21)
MIN_PAIRS = 30

sns.set_theme(style="whitegrid")

all_results = []
summary = []

for date, path in FILES.items():

    df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df = (
        df.set_index("timestamp")
        .sort_index()
        .asfreq("1min")
    )

    # Analyze original values and first differences
    for mode in ["original", "difference"]:

        data = df.copy()

        if mode == "difference":
            data = data.diff()

        results = []

        for feature in FEATURES:

            for lag in LAGS:

                pairs = pd.concat(
                    [
                        data[feature],
                        data["server_temp"].shift(-lag)
                    ],
                    axis=1
                ).dropna()

                pairs.columns = ["feature", "temperature"]

                if (
                    len(pairs) >= MIN_PAIRS
                    and pairs["feature"].nunique() > 1
                    and pairs["temperature"].nunique() > 1
                ):
                    corr = pairs["feature"].corr(
                        pairs["temperature"]
                    )
                else:
                    corr = np.nan

                results.append({
                    "date": date,
                    "mode": mode,
                    "feature": feature,
                    "lag_min": lag,
                    "correlation": corr,
                    "valid_pairs": len(pairs)
                })

        result = pd.DataFrame(results)
        all_results.append(result)

        # Plot lag correlation
        plt.figure(figsize=(10, 5))

        for feature in FEATURES:

            sub = result[result["feature"] == feature]

            plt.plot(
                sub["lag_min"],
                sub["correlation"],
                marker="o",
                markersize=3,
                label=LABELS[feature]
            )

            valid = sub.dropna(subset=["correlation"])

            if not valid.empty:

                best = valid.loc[
                    valid["correlation"].abs().idxmax()
                ]

                summary.append(best.to_dict())

        plt.axvline(0, color="gray", linestyle="--")
        plt.axhline(0, color="gray", linestyle="--")

        plt.xlabel("Time Lag (min)")
        plt.ylabel("Pearson Correlation")
        plt.title(f"Lag Analysis - {date} ({mode})")

        plt.ylim(-1.05, 1.05)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{date}_{mode}_lag.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

# Export all correlation results
pd.concat(
    all_results,
    ignore_index=True
).to_csv(
    OUTPUT_DIR / "lag_correlations.csv",
    index=False
)

# Export strongest absolute correlations
summary_df = pd.DataFrame(
    summary,
    columns=[
        "date", "mode", "feature",
        "lag_min", "correlation", "valid_pairs"
    ]
)

summary_df.to_csv(
    OUTPUT_DIR / "best_lag_summary.csv",
    index=False
)

print("\nStrongest absolute correlations:")

print(
    summary_df.round(4).to_string(index=False)
)

print("\nAnalysis completed.")
print("Results saved to:", OUTPUT_DIR)

