"""Stratify existing Lavoisier forecasts by observed temperature change."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(".")
HORIZONS = [10, 20, 30, 40]
MODELS = [
    "Persistence", "LR", "PR", "LaR", "RR", "CNN", "RNN-LSTM",
    "XGB", "LGBM", "RF", "DT", "Delta XGBoost",
]
OUTPUT = ROOT / "results/rapid_temperature_change"


def metrics(actual, predicted, category):
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite prediction error")
    return {
        "samples": len(error),
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.abs(error).max(),
        "Bias": error.mean(),
        "mean_underprediction_magnitude_rising": (
            np.maximum(-error, 0).mean() if category == "Rapid rise" else np.nan
        ),
    }


def prepare(frame, horizon, label):
    frame = frame.copy()
    frame["input_time"] = pd.to_datetime(frame.input_time, utc=True, errors="raise")
    frame["target_time"] = pd.to_datetime(frame.target_time, utc=True, errors="raise")
    if frame.input_time.duplicated().any():
        raise ValueError(f"Duplicate input timestamps in {label}, {horizon}min")
    if not ((frame.target_time - frame.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError(f"Bad horizon in {label}, {horizon}min")
    if not np.isfinite(frame[["server_temp", "actual_temp"]].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite temperature data in {label}, {horizon}min")
    frame["true_delta"] = frame.actual_temp - frame.server_temp
    change = frame.true_delta.abs()
    frame["change_bin"] = np.select(
        [change < 0.5, (change >= 0.5) & (change < 1.0), change >= 1.0],
        ["Stable", "Moderate", "Rapid"],
        default="",
    )
    return frame


def analyze(frame, horizon, period, predictions):
    rows = []
    categories = ["Stable", "Moderate", "Rapid", "Rapid rise", "Rapid fall"]
    for model, column in predictions.items():
        if column not in frame.columns:
            raise ValueError(f"Missing prediction column {column}")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite predictions in {column}")
        for category in categories:
            if category == "Rapid rise":
                mask = frame.true_delta.ge(1.0).to_numpy()
            elif category == "Rapid fall":
                mask = frame.true_delta.le(-1.0).to_numpy()
            else:
                mask = frame.change_bin.eq(category).to_numpy()
            if not mask.any():
                print(f"Omitting empty {category} bin for {period}, {horizon}min")
                continue
            rows.append({
                "period": period,
                "horizon_min": horizon,
                "model": model,
                "category": category,
                **metrics(
                    frame.actual_temp.to_numpy()[mask],
                    frame[column].to_numpy()[mask],
                    category,
                ),
            })
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    matched_counts = []
    for horizon in HORIZONS:
        e1_path = ROOT / f"results/a4_model_comparison/{horizon}min_predictions.csv"
        e2_path = ROOT / f"results/lavoisier_local/{horizon}min_predictions.csv"
        e1 = prepare(pd.read_csv(e1_path), horizon, "E1 full-period")
        e1_holdout = e1[e1.input_time >= pd.Timestamp("2026-10-10 06:30:00+00:00")].copy()
        e2 = prepare(pd.read_csv(e2_path), horizon, "matched E2 holdout")
        left = e1_holdout[["input_time", "target_time", "actual_temp", *MODELS]].sort_values("input_time").reset_index(drop=True)
        right_columns = ["input_time", "target_time", "actual_temp"] + [
            f"D1__{model}" for model in MODELS
        ]
        right = e2[right_columns].sort_values("input_time").reset_index(drop=True)
        if len(left) != len(right):
            raise ValueError(f"E1/E2 matched row count differs at {horizon}min")
        if not left[["input_time", "target_time", "actual_temp"]].equals(
            right[["input_time", "target_time", "actual_temp"]]
        ):
            raise ValueError(f"E1/E2 matched test rows differ at {horizon}min")
        matched_counts.append({"horizon_min": horizon, "matched_rows": len(right)})
        rows.extend(analyze(e1, horizon, "E1 D1-trained full L period", {
            model: model for model in MODELS
        }))
        e2_rows = []
        e2_rows.extend(analyze(e2, horizon, "E2 D1-trained matched L holdout", {
            model: f"D1__{model}" for model in MODELS
        }))
        e2_rows.extend(analyze(e2, horizon, "E2 local-trained matched L holdout", {
            model: f"Lavoisier__{model}" for model in MODELS
        }))
        rows.extend(e2_rows)
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "rapid_change_metrics.csv", index=False)
    pd.DataFrame(matched_counts).to_csv(OUTPUT / "matched_row_counts.csv", index=False)
    sns.set_theme(style="whitegrid")
    for period, frame in result.groupby("period"):
        for category in ("Rapid", "Rapid rise", "Rapid fall"):
            plot_data = frame[frame.category == category]
            if plot_data.empty:
                continue
            fig, ax = plt.subplots(figsize=(16, 7))
            sns.barplot(
                data=plot_data, x="horizon_min", y="MAE", hue="model",
                order=HORIZONS, errorbar=None, ax=ax,
            )
            ax.set_ylabel("MAE (°C)")
            ax.set_xlabel("Forecast horizon (min)")
            ax.set_title(f"{category} temperature changes — {period}")
            ax.legend(ncol=3, fontsize=8)
            fig.tight_layout()
            filename = f"{period.replace(' ', '_').lower()}_{category.replace(' ', '_').lower()}_mae.png"
            fig.savefig(OUTPUT / filename, dpi=180)
            plt.close(fig)
    counts = result.drop_duplicates(["period", "horizon_min", "category"])
    print(counts[["period", "horizon_min", "category", "samples"]].to_string(index=False))
    print(f"Saved rapid-change analysis to {OUTPUT}")


if __name__ == "__main__":
    main()
