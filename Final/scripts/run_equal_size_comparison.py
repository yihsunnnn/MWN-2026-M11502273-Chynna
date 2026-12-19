"""Compare public training sources at matched sample counts on the L holdout."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor


ROOT = Path(".")
PREPARED = ROOT / "results/dataset_comparison/prepared"
LOCAL = ROOT / "results/lavoisier_local"
OUT = ROOT / "results/equal_size_comparison"
CHECKPOINTS = OUT / "checkpoints"
FEATURES = ["server_temp", "cpu_usage", "power"]
HORIZONS = [10, 20, 30, 40]
SOURCES = ["D1_equal_N", "D2_equal_N", "D1_D2_balanced_equal_N"]
MODELS = ["Persistence", "PR", "XGB", "Delta XGBoost"]
SEED = 42
THREADS = 2


def xgb():
    return XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=1.0, objective="reg:squarederror", tree_method="hist",
        n_jobs=THREADS, random_state=SEED, device="cpu",
    )


def metric(actual, prediction):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite equal-size prediction error")
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.abs(error).max(),
        "Bias": error.mean(),
    }


def read_public(dataset, horizon):
    frame = pd.read_csv(PREPARED / f"{dataset}_{horizon}min.csv.gz", usecols=[
        "server_id", "input_time", "target_time", "target_temp", *FEATURES, "partition",
    ])
    train = frame[frame.partition.eq("train")]
    x = train[FEATURES].to_numpy(dtype=np.float32)
    y = train.target_temp.to_numpy(dtype=np.float32)
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid {dataset} training rows for {horizon}min")
    return x, y


def read_local_test(horizon):
    frame = pd.read_csv(LOCAL / f"{horizon}min_predictions.csv", usecols=[
        "input_time", "target_time", "actual_temp", *FEATURES,
    ])
    frame["input_time"] = pd.to_datetime(frame.input_time, utc=True, errors="raise")
    frame["target_time"] = pd.to_datetime(frame.target_time, utc=True, errors="raise")
    if frame.input_time.duplicated().any():
        raise ValueError("Duplicate local test rows")
    if not ((frame.target_time - frame.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError("Incorrect local test horizon")
    x = frame[FEATURES].to_numpy(dtype=np.float32)
    y = frame.actual_temp.to_numpy(dtype=np.float32)
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid local holdout")
    return frame, x, y


def fit_predict(model_name, x, y, test_x):
    if model_name == "Persistence":
        return test_x[:, 0].astype(np.float64), 0.0
    train_y = y
    model = None
    if model_name == "PR":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg", LinearRegression(fit_intercept=True)),
        ])
    elif model_name == "XGB":
        model = xgb()
    else:
        model = xgb()
        train_y = y - x[:, 0]
    started = time.perf_counter()
    model.fit(x, train_y)
    elapsed = time.perf_counter() - started
    prediction = model.predict(test_x)
    if model_name == "Delta XGBoost":
        prediction = prediction + test_x[:, 0]
    return np.asarray(prediction, dtype=np.float64), elapsed


def checkpoint_valid(horizon):
    paths = {
        suffix: CHECKPOINTS / f"{horizon}min_{suffix}.csv"
        for suffix in ("metrics", "predictions", "training_times", "sample_counts")
    }
    if not all(path.exists() for path in paths.values()):
        return False
    result = pd.read_csv(paths["metrics"])
    timing = pd.read_csv(paths["training_times"])
    samples = pd.read_csv(paths["sample_counts"])
    expected = {(source, model) for source in SOURCES for model in MODELS}
    actual = set(zip(result.training_source, result.model))
    return (
        len(result) == len(expected)
        and actual == expected
        and not result.duplicated(["training_source", "model"]).any()
        and np.isfinite(result[["MAE", "RMSE", "Max_Error", "Bias"]].to_numpy(float)).all()
        and result.training_samples.nunique() == 1
        and result.test_samples.gt(0).all()
        and len(timing) == len(expected)
        and len(samples) == len(SOURCES)
        and len(pd.read_csv(paths["predictions"])) > 0
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    results, predictions, timings = [], [], []
    sample_records = []
    sns.set_theme(style="whitegrid")

    for horizon in args.horizons:
        if checkpoint_valid(horizon):
            print(f"Validated S4 checkpoint; skipping {horizon}min", flush=True)
            continue
        for suffix in ("metrics", "predictions", "training_times", "sample_counts"):
            path = CHECKPOINTS / f"{horizon}min_{suffix}.csv"
            if path.exists():
                backup = path.with_name(path.name + ".invalid_" + time.strftime("%Y%m%d_%H%M%S"))
                path.rename(backup)
                print(f"Preserved invalid checkpoint as {backup}", flush=True)
        result_start, prediction_start = len(results), len(predictions)
        timing_start, sample_start = len(timings), len(sample_records)
        d1_x, d1_y = read_public("D1", horizon)
        d2_x, d2_y = read_public("D2", horizon)
        common_n = min(len(d1_y), len(d2_y))
        d1 = pd.DataFrame(d1_x, columns=FEATURES)
        d1["target_temp"] = d1_y
        d2 = pd.DataFrame(d2_x, columns=FEATURES)
        d2["target_temp"] = d2_y
        n_d1 = common_n
        n_d2 = common_n
        pooled_d1 = common_n // 2
        pooled_d2 = common_n - pooled_d1
        sampled = {
            "D1_equal_N": d1.sample(n=n_d1, replace=False, random_state=SEED),
            "D2_equal_N": d2.sample(n=n_d2, replace=False, random_state=SEED),
            "D1_D2_balanced_equal_N": pd.concat([
                d1.sample(n=pooled_d1, replace=False, random_state=SEED),
                d2.sample(n=pooled_d2, replace=False, random_state=SEED),
            ], ignore_index=True),
        }
        test_frame, test_x, test_y = read_local_test(horizon)
        expected_count = {10: 331, 20: 328, 30: 325, 40: 323}[horizon]
        if len(test_y) != expected_count:
            raise ValueError(f"Wrong matched L test count for {horizon}min")
        for source in SOURCES:
            train = sampled[source]
            x = train[FEATURES].to_numpy(dtype=np.float32)
            y = train.target_temp.to_numpy(dtype=np.float32)
            if len(y) != common_n:
                raise ValueError(f"Training sizes are not equal for {source}, {horizon}min")
            source_counts = {
                "D1_equal_N": (common_n, 0),
                "D2_equal_N": (0, common_n),
                "D1_D2_balanced_equal_N": (pooled_d1, pooled_d2),
            }[source]
            sample_records.append({
                "horizon_min": horizon, "training_source": source,
                "training_samples": len(y), "D1_samples": source_counts[0],
                "D2_samples": source_counts[1], "seed": SEED,
            })
            for model_name in MODELS:
                prediction, elapsed = fit_predict(model_name, x, y, test_x)
                results.append({
                    "experiment": "S4", "training_source": source,
                    "test_dataset": "Lavoisier", "scope": "all",
                    "feature_count": 3, "horizon_min": horizon,
                    "model": model_name, "training_samples": len(y),
                    "test_samples": len(test_y), **metric(test_y, prediction),
                })
                timings.append({
                    "training_source": source, "model": model_name,
                    "horizon_min": horizon, "training_samples": len(y),
                    "training_seconds": elapsed,
                })
                predictions.append(pd.DataFrame({
                    "input_time": test_frame.input_time,
                    "target_time": test_frame.target_time,
                    "training_source": source, "model": model_name,
                    "horizon_min": horizon, "actual_temp": test_y,
                    "predicted_temp": prediction,
                }))
            print(f"S4 {horizon}min equal N={common_n} completed", flush=True)
        del d1_x, d1_y, d2_x, d2_y, d1, d2, sampled
        gc.collect()

        pd.DataFrame(results[result_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_metrics.csv", index=False,
        )
        pd.concat(predictions[prediction_start:], ignore_index=True).to_csv(
            CHECKPOINTS / f"{horizon}min_predictions.csv", index=False,
        )
        pd.DataFrame(timings[timing_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_training_times.csv", index=False,
        )
        pd.DataFrame(sample_records[sample_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_sample_counts.csv", index=False,
        )
        if not checkpoint_valid(horizon):
            raise ValueError(f"S4 checkpoint validation failed for {horizon}min")

    completed_horizons = [h for h in args.horizons if checkpoint_valid(h)]
    if len(completed_horizons) != len(args.horizons):
        raise ValueError("One or more requested S4 horizons lack valid checkpoints")
    results = [
        pd.read_csv(CHECKPOINTS / f"{h}min_metrics.csv").to_dict("records")
        for h in completed_horizons
    ]
    predictions = [
        pd.read_csv(CHECKPOINTS / f"{h}min_predictions.csv")
        for h in completed_horizons
    ]
    timings = [
        pd.read_csv(CHECKPOINTS / f"{h}min_training_times.csv").to_dict("records")
        for h in completed_horizons
    ]
    sample_records = [
        pd.read_csv(CHECKPOINTS / f"{h}min_sample_counts.csv").to_dict("records")
        for h in completed_horizons
    ]
    results = [row for rows in results for row in rows]
    timings = [row for rows in timings for row in rows]
    sample_records = [row for rows in sample_records for row in rows]
    result = pd.DataFrame(results)
    result.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(timings).to_csv(OUT / "training_times.csv", index=False)
    pd.DataFrame(sample_records).to_csv(OUT / "sample_counts.csv", index=False)
    (OUT / "experiment_config.json").write_text(json.dumps({
        "features": FEATURES, "horizons_min": completed_horizons,
        "training_sources": SOURCES, "models": MODELS,
        "sample_rule": "N is the smaller eligible public training source per horizon; sample without replacement with random_state 42; pooled sampling is balanced across D1/D2",
        "evaluation": "same matched Lavoisier E2 holdout rows for every source/model/horizon",
        "seed": SEED, "threads": THREADS,
        "model_settings": "PR and XGB/Delta XGBoost use the same fixed primary settings; Persistence predicts current temperature",
        "interpretation": "exploratory sample-size sensitivity; not a causal comparison of source diversity",
    }, indent=2))
    average = result.groupby(["training_source", "model"], as_index=False)[["MAE", "RMSE"]].mean()
    average.to_csv(OUT / "average_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=average, x="model", y="MAE", hue="training_source", errorbar=None, ax=ax)
    ax.set_ylabel("Equal-weight mean MAE across horizons (°C)")
    ax.set_title("Equal-size public training sensitivity on matched L holdout")
    fig.tight_layout()
    fig.savefig(OUT / "equal_size_source_comparison.png", dpi=180)
    plt.close(fig)
    print(average.round(4).to_string(index=False))
    print("S4 outputs saved to", OUT)


if __name__ == "__main__":
    main()
