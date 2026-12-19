
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from xgboost import XGBRegressor

INPUT_DIR = Path("results/prediction")
MODEL_DIR = Path("models/delta")
OUTPUT_DIR = Path("results/model_comparison")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "server_temp",
    "cpu_usage",
    "power",
    "fan_rpm"
]

DATES = [
    "2026-10-04",
    "2026-10-27"
]

HORIZONS = [10, 20, 30, 40]

MODELS = {
    "persistence": "Persistence",
    "xgboost": "Original XGBoost",
    "delta_xgboost": "Delta XGBoost"
}

COLORS = {
    "Persistence": "#377eb8",
    "Original XGBoost": "#e41a1c",
    "Delta XGBoost": "#4daf4a"
}

sns.set_theme(style="whitegrid")

summary = []


def calculate_metrics(actual, predicted):

    error = (
        np.asarray(predicted)
        - np.asarray(actual)
    )

    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.max(np.abs(error)),
        "Bias": np.mean(error)
    }


for date in DATES:

    for horizon in HORIZONS:

        print("\n" + "=" * 60)
        print("Dataset:", date)
        print("Horizon:", horizon, "min")

        # Reuse identical testing samples
        path = (
            INPUT_DIR /
            f"{date}_{horizon}min_predictions.csv"
        )

        df = pd.read_csv(path)

        df["target_time"] = pd.to_datetime(
            df["target_time"],
            utc=True
        ).dt.tz_convert("Asia/Taipei")

        df = df.sort_values("target_time")

        required = FEATURES + [
            "actual_temp",
            "persistence",
            "xgboost"
        ]

        if not np.isfinite(
            df[required].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Invalid test values: {path}"
            )

        # Load Delta XGBoost model
        model = XGBRegressor()

        model.load_model(
            str(
                MODEL_DIR /
                f"delta_xgboost_{horizon}min.json"
            )
        )

        # Predict temperature change
        df["predicted_delta"] = model.predict(
            df[FEATURES]
        )

        # Restore absolute temperature
        df["delta_xgboost"] = (
            df["server_temp"]
            + df["predicted_delta"]
        )

        if not np.isfinite(df["delta_xgboost"]).all():
            raise ValueError("Invalid Delta prediction")

        # Evaluate three models
        for column, name in MODELS.items():

            metrics = calculate_metrics(
                df["actual_temp"],
                df[column]
            )

            summary.append({
                "date": date,
                "horizon_min": horizon,
                "model": name,
                "test_samples": len(df),
                **metrics
            })

            print(
                name,
                {
                    k: round(v, 4)
                    for k, v in metrics.items()
                }
            )

        # Save prediction data
        df.to_csv(
            OUTPUT_DIR /
            f"{date}_{horizon}min_predictions.csv",
            index=False
        )

        # Plot full model comparison
        # and close-up comparison
        plot_groups = {
            "all_models": list(MODELS.keys()),
            "closeup": [
                "persistence",
                "delta_xgboost"
            ]
        }

        for plot_name, columns in plot_groups.items():

            plt.figure(figsize=(12, 5))

            plt.plot(
                df["target_time"],
                df["actual_temp"],
                color="black",
                marker="o",
                linewidth=2,
                label="Actual Temperature"
            )

            for column in columns:

                name = MODELS[column]

                plt.plot(
                    df["target_time"],
                    df[column],
                    linestyle="--",
                    marker=".",
                    color=COLORS[name],
                    label=name
                )

            plt.xlabel("Target Time")
            plt.ylabel("Temperature (°C)")

            plt.title(
                f"{date} - {horizon}-minute Forecast"
                f" ({plot_name})"
            )

            plt.xticks(rotation=30)
            plt.legend()
            plt.tight_layout()

            plt.savefig(
                OUTPUT_DIR /
                f"{date}_{horizon}min_{plot_name}.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()


# Save complete metrics
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "three_model_metrics.csv",
    index=False
)

print("\n" + "=" * 60)
print("All Prediction Results:")
print(summary_df.round(4).to_string(index=False))


# Error comparison graphs
for date in DATES:

    sub = summary_df[
        summary_df["date"] == date
    ]

    for metric in [
        "MAE",
        "RMSE",
        "Max_Error",
        "Bias"
    ]:

        plt.figure(figsize=(10, 5))

        ax = sns.barplot(
            data=sub,
            x="horizon_min",
            y=metric,
            hue="model",
            hue_order=list(MODELS.values()),
            palette=COLORS,
            errorbar=None
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.3f",
                fontsize=8,
                padding=3
            )

        plt.axhline(
            0,
            color="gray",
            linewidth=0.8
        )

        plt.xlabel("Forecast Horizon (min)")
        plt.ylabel(f"{metric} (°C)")
        plt.title(f"{date} - {metric} Comparison")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{date}_{metric}_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# Close-up error comparison
# Persistence vs Delta XGBoost
for date in DATES:

    sub = summary_df[
        (summary_df["date"] == date)
        & (
            summary_df["model"].isin([
                "Persistence",
                "Delta XGBoost"
            ])
        )
    ]

    for metric in ["MAE", "RMSE"]:

        plt.figure(figsize=(9, 5))

        ax = sns.barplot(
            data=sub,
            x="horizon_min",
            y=metric,
            hue="model",
            palette=COLORS,
            errorbar=None
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.3f",
                padding=3
            )

        plt.xlabel("Forecast Horizon (min)")
        plt.ylabel(f"{metric} (°C)")

        plt.title(
            f"{date} - Persistence vs Delta XGBoost"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{date}_{metric}_closeup.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


print("\n=== MAE Comparison ===")

mae_table = summary_df.pivot(
    index=["date", "horizon_min"],
    columns="model",
    values="MAE"
)

print(mae_table.round(4).to_string())


# MAE improvement percentages
improvement = mae_table.copy()

original = improvement["Original XGBoost"]
persistence = improvement["Persistence"]
delta = improvement["Delta XGBoost"]

improvement["vs_original_improvement_pct"] = (
    (original - delta)
    / original.replace(0, np.nan)
    * 100
)

improvement["vs_persistence_improvement_pct"] = (
    (persistence - delta)
    / persistence.replace(0, np.nan)
    * 100
)

improvement.to_csv(
    OUTPUT_DIR / "mae_improvement.csv"
)

print("\n=== MAE Improvement (%) ===")
print(improvement.round(4).to_string())

print("\nComparison completed.")
print("Results saved to:", OUTPUT_DIR)
