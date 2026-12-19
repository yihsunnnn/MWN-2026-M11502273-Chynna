
import gc
import time
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from xgboost import XGBRegressor

TRAIN_DIR = Path("data/processed/public")
TEST_DIR = Path("results/model_comparison")
MODEL_DIR = Path("models/ablation")
OUTPUT_DIR = Path("results/ablation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "server_temp",
    "cpu_usage",
    "power",
    "fan_rpm"
]

GROUPS = {
    "All Features": FEATURES,
    "Temperature Only": ["server_temp"],
    "Without CPU": [
        "server_temp", "power", "fan_rpm"
    ],
    "Without Power": [
        "server_temp", "cpu_usage", "fan_rpm"
    ],
    "Without Fan": [
        "server_temp", "cpu_usage", "power"
    ]
}

HORIZONS = [10, 20, 30, 40]

DATES = [
    "2026-10-04",
    "2026-10-27"
]

# Reuse previous model parameters
with open(
    "results/delta_training/model_parameters.json"
) as f:
    PARAMS = json.load(f)

sns.set_theme(style="whitegrid")

summary = []
training_summary = []

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print("Horizon:", horizon, "min")

    train = pd.read_csv(
        TRAIN_DIR / f"D1_train_{horizon}min.csv",
        usecols=FEATURES + ["target_temp"],
        dtype=np.float32
    )

    # Use the same training samples for every group
    train = train.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    y_train = (
        train["target_temp"]
        - train["server_temp"]
    )

    for group, columns in GROUPS.items():

        print("\nModel:", group)
        print("Features:", columns)

        if group == "All Features":

            model = XGBRegressor()

            model.load_model(
                str(
                    Path("models/delta")
                    / f"delta_xgboost_{horizon}min.json"
                )
            )

        else:

            model = XGBRegressor(**PARAMS)

            start = time.perf_counter()

            model.fit(
                train[columns],
                y_train
            )

            elapsed = time.perf_counter() - start

            name = group.lower().replace(" ", "_")

            model_path = (
                MODEL_DIR
                / f"{name}_{horizon}min.json"
            )

            model.save_model(str(model_path))

            training_summary.append({
                "horizon_min": horizon,
                "group": group,
                "training_samples": len(train),
                "training_time_sec": elapsed
            })

            print(
                "Training time:",
                round(elapsed, 4),
                "sec"
            )

        for date in DATES:

            # Reuse exactly the same test samples
            test = pd.read_csv(
                TEST_DIR
                / f"{date}_{horizon}min_predictions.csv"
            )

            predicted_delta = model.predict(
                test[columns]
            )

            predicted_temp = (
                test["server_temp"]
                + predicted_delta
            )

            actual = test["actual_temp"]

            error = predicted_temp - actual

            if not np.isfinite(error).all():
                raise ValueError("Invalid prediction")

            summary.append({
                "date": date,
                "horizon_min": horizon,
                "group": group,
                "test_samples": len(test),
                "MAE": np.mean(np.abs(error)),
                "RMSE": np.sqrt(np.mean(error ** 2)),
                "Max_Error": np.max(np.abs(error)),
                "Bias": np.mean(error)
            })

            print(
                date,
                "MAE:",
                round(np.mean(np.abs(error)), 4)
            )

        del model
        gc.collect()

    del train, y_train
    gc.collect()

# Save evaluation results
result = pd.DataFrame(summary)

result.to_csv(
    OUTPUT_DIR / "ablation_metrics.csv",
    index=False
)

pd.DataFrame(training_summary).to_csv(
    OUTPUT_DIR / "training_summary.csv",
    index=False
)

# Calculate MAE changes relative to All Features
baseline = result[
    result["group"] == "All Features"
][["date", "horizon_min", "MAE"]]

baseline = baseline.rename(
    columns={"MAE": "baseline_MAE"}
)

impact = result.merge(
    baseline,
    on=["date", "horizon_min"],
    validate="many_to_one"
)

impact["MAE_change"] = (
    impact["MAE"]
    - impact["baseline_MAE"]
)

impact["MAE_change_pct"] = (
    impact["MAE_change"]
    / impact["baseline_MAE"].replace(0, np.nan)
    * 100
)

impact.to_csv(
    OUTPUT_DIR / "feature_impact.csv",
    index=False
)

# Plot ablation results
for date in DATES:

    sub = impact[impact["date"] == date]

    for metric in ["MAE", "RMSE"]:

        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=sub,
            x="horizon_min",
            y=metric,
            hue="group",
            hue_order=list(GROUPS.keys()),
            errorbar=None
        )

        plt.xlabel("Forecast Horizon (min)")
        plt.ylabel(f"{metric} (°C)")
        plt.title(f"Feature Ablation - {date}")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR
            / f"{date}_{metric}_ablation.png",
            dpi=300
        )

        plt.close()

    # Drop-one feature impact heatmap
    drop_one = sub[
        sub["group"].isin([
            "Without CPU",
            "Without Power",
            "Without Fan"
        ])
    ]

    matrix = drop_one.pivot(
        index="group",
        columns="horizon_min",
        values="MAE_change"
    )

    plt.figure(figsize=(8, 4))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0
    )

    plt.xlabel("Forecast Horizon (min)")
    plt.ylabel("Removed Feature")
    plt.title(f"Feature Impact - {date}")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{date}_feature_impact.png",
        dpi=300
    )

    plt.close()

print("\n=== Ablation MAE Comparison ===")

print(
    result.pivot(
        index=["date", "horizon_min"],
        columns="group",
        values="MAE"
    ).round(4).to_string()
)

print("\n=== Feature Impact ===")

print(
    impact[
        ["date", "horizon_min", "group",
         "MAE", "MAE_change", "MAE_change_pct"]
    ].round(4).to_string(index=False)
)

print("\nFeature ablation completed.")
print("Results saved to:", OUTPUT_DIR)
