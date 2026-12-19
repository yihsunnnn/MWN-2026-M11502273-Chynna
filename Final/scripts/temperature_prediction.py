
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from xgboost import XGBRegressor

INPUT_DIR = Path("data/processed")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("results/prediction")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "server_temp",
    "cpu_usage",
    "power",
    "fan_rpm"
]

HORIZONS = [10, 20, 30, 40]

FILES = {
    "2026-10-04":
        INPUT_DIR / "Lavoisier_4metrics_10min.csv",

    "2026-10-27":
        INPUT_DIR / "Lavoisier_4metrics_20261027_10min.csv"
}

sns.set_theme(style="whitegrid")

summary = []


def calculate_metrics(actual, predicted):

    error = np.asarray(predicted) - np.asarray(actual)

    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.max(np.abs(error)),
        "Bias": np.mean(error)
    }


for date, path in FILES.items():

    print("\n" + "=" * 60)
    print("Testing dataset:", date)

    df = pd.read_csv(path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    ).dt.tz_convert("Asia/Taipei")

    df = df.set_index("timestamp").sort_index()

    df = df.replace([np.inf, -np.inf], np.nan)

    # Preserve missing time intervals
    df = df.asfreq("10min")

    print("Total rows:", len(df))
    print("Missing values:")
    print(df[FEATURES].isna().sum())

    for horizon in HORIZONS:

        print("\nForecast horizon:", horizon, "min")

        test = df[FEATURES].copy()

        # Exact future target time
        test["target_time"] = (
            test.index
            + pd.Timedelta(minutes=horizon)
        )

        # Obtain actual future temperature
        test["actual_temp"] = df["server_temp"].reindex(
            pd.DatetimeIndex(test["target_time"])
        ).to_numpy()

        # Both models use identical valid samples
        test = test.dropna(
            subset=FEATURES + ["actual_temp"]
        ).copy()

        print("Valid testing samples:", len(test))

        if test.empty:
            print("No valid samples. Skipping.")
            continue

        # Persistence prediction
        test["persistence"] = test["server_temp"]

        # Load trained XGBoost model
        model = XGBRegressor()

        model.load_model(
            str(MODEL_DIR / f"xgboost_{horizon}min.json")
        )

        # XGBoost prediction
        test["xgboost"] = model.predict(
            test[FEATURES]
        )

        # Evaluate both models
        for model_name in ["persistence", "xgboost"]:

            metrics = calculate_metrics(
                test["actual_temp"],
                test[model_name]
            )

            summary.append({
                "date": date,
                "horizon_min": horizon,
                "model": model_name,
                "test_samples": len(test),
                **metrics
            })

            print(model_name, {
                k: round(v, 4)
                for k, v in metrics.items()
            })

        # Save prediction data
        test.index.name = "input_time"

        test.to_csv(
            OUTPUT_DIR /
            f"{date}_{horizon}min_predictions.csv"
        )

        # Plot at the actual target time
        plt.figure(figsize=(11, 5))

        plt.plot(
            test["target_time"],
            test["actual_temp"],
            color="black",
            marker="o",
            label="Actual Temperature"
        )

        plt.plot(
            test["target_time"],
            test["persistence"],
            linestyle="--",
            marker="s",
            label="Persistence"
        )

        plt.plot(
            test["target_time"],
            test["xgboost"],
            linestyle="--",
            marker="^",
            label="XGBoost"
        )

        plt.xlabel("Target Time")
        plt.ylabel("Temperature (°C)")

        plt.title(
            f"{date} - {horizon}-minute Forecast"
        )

        plt.legend()
        plt.xticks(rotation=30)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{date}_{horizon}min_prediction.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# Save all evaluation results
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "prediction_metrics.csv",
    index=False
)

print("\n" + "=" * 60)
print("Prediction Results:")
print(summary_df.round(4).to_string(index=False))


# Compare MAE, RMSE and Max Error
for date in FILES:

    sub = summary_df[
        summary_df["date"] == date
    ]

    if sub.empty:
        continue

    for metric in ["MAE", "RMSE", "Max_Error"]:

        plt.figure(figsize=(9, 5))

        sns.barplot(
            data=sub,
            x="horizon_min",
            y=metric,
            hue="model",
            errorbar=None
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


print("\nPrediction completed.")
print("Results saved to:", OUTPUT_DIR)
