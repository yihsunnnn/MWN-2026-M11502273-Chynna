"""Compare short temperature-feature histories for local and D1-to-L prediction."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor


ROOT = Path(".")
PREPARED = ROOT / "results/dataset_comparison/prepared"
FULL_L = ROOT / "results/a4_model_comparison"
LOCAL = ROOT / "results/lavoisier_local"
OUT = ROOT / "results/history_window_comparison"
CHECKPOINTS = OUT / "checkpoints"
FEATURES = ["server_temp", "cpu_usage", "power"]
HORIZONS = [10, 20, 30, 40]
WINDOWS = [1, 3, 6]
MODELS = ["Persistence", "PR", "Delta XGBoost", "CNN", "RNN-LSTM"]
SEED = 42
THREADS = 2
EPOCHS = 5
BATCH_SIZE = 4096
D1_MAX_TRAIN_WINDOWS = 100_000


class CNN(nn.Module):
    def __init__(self, feature_count, window):
        super().__init__()
        kernel = 1 if window == 1 else 3
        padding = 0 if window == 1 else 1
        self.net = nn.Sequential(
            nn.Conv1d(feature_count, 32, kernel_size=kernel, padding=padding),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=kernel, padding=padding),
            nn.ReLU(), nn.Flatten(), nn.Linear(16 * window, 1),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.rnn = nn.LSTM(feature_count, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        values, _ = self.rnn(x)
        return self.head(values[:, -1, :]).squeeze(-1)


def xgb():
    return XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=1.0, objective="reg:squarederror", tree_method="hist",
        n_jobs=THREADS, random_state=SEED, device="cpu",
    )


def paired_frame(dataset, horizon, cutoff):
    if dataset == "D1":
        frame = pd.read_csv(PREPARED / f"D1_{horizon}min.csv.gz", usecols=[
            "server_id", "input_time", "target_time", "target_temp", *FEATURES,
        ])
        frame["partition"] = "train"
    else:
        frame = pd.read_csv(FULL_L / f"{horizon}min_predictions.csv", usecols=[
            "input_time", "target_time", "actual_temp", *FEATURES,
        ])
        frame["server_id"] = "Lavoisier"
        frame = frame.rename(columns={"actual_temp": "target_temp"})
        frame["input_time"] = pd.to_datetime(frame.input_time, utc=True, errors="raise")
        frame["target_time"] = pd.to_datetime(frame.target_time, utc=True, errors="raise")
        frame["partition"] = np.where(
            frame.target_time < cutoff, "train",
            np.where(frame.input_time >= cutoff, "test", "boundary"),
        )
    frame["input_time"] = pd.to_datetime(frame.input_time, utc=True, errors="raise")
    frame["target_time"] = pd.to_datetime(frame.target_time, utc=True, errors="raise")
    if frame.duplicated(["server_id", "input_time"]).any():
        raise ValueError(f"Duplicate observation key in {dataset}, {horizon}min")
    if not ((frame.target_time - frame.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError(f"Incorrect horizon in {dataset}, {horizon}min")
    if not np.isfinite(frame[["target_temp", *FEATURES]].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite paired observations in {dataset}, {horizon}min")
    return frame


def windows_for(frame, max_window):
    frame = frame.sort_values(["server_id", "input_time"]).reset_index(drop=True)
    sequences, targets, metadata = [], [], []
    interval = pd.Timedelta(minutes=10)
    for _, server in frame.groupby("server_id", sort=False):
        server = server.reset_index(drop=True)
        times = server.input_time
        partition = server.partition.to_numpy()
        starts = np.ones(len(server), dtype=bool)
        if len(server) > 1:
            starts[1:] = (
                (times.diff().iloc[1:].to_numpy() != interval)
                | (partition[1:] != partition[:-1])
            )
        run_ids = np.cumsum(starts)
        for _, run in server.groupby(run_ids, sort=False):
            if len(run) < max_window:
                continue
            features = run[FEATURES].to_numpy(dtype=np.float32)
            targets_for_run = run.target_temp.to_numpy(dtype=np.float32)
            view = np.lib.stride_tricks.sliding_window_view(
                features, max_window, axis=0,
            ).transpose(0, 2, 1).astype(np.float32, copy=False)
            sequences.append(view)
            targets.append(targets_for_run[max_window - 1:])
            meta = run.iloc[max_window - 1:][
                ["server_id", "input_time", "target_time", "target_temp", "partition"]
            ].copy()
            metadata.append(meta)
    if not sequences:
        raise ValueError("No complete history windows")
    return (
        np.concatenate(sequences, axis=0),
        np.concatenate(targets, axis=0),
        pd.concat(metadata, ignore_index=True),
    )


def metric(actual, predicted):
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite history-window prediction error")
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.abs(error).max(),
        "Bias": error.mean(),
    }


def train_neural(name, train_x, train_y, test_x, window, horizon):
    torch.manual_seed(SEED)
    feature_count = train_x.shape[2]
    sx, sy = StandardScaler(), StandardScaler()
    xs = sx.fit_transform(train_x.reshape(-1, feature_count)).reshape(train_x.shape).astype(np.float32)
    ys = sy.fit_transform(train_y.reshape(-1, 1)).ravel().astype(np.float32)
    net = CNN(feature_count, window) if name == "CNN" else LSTM(feature_count)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    losses = []
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        net.train()
        total, count, updates = 0.0, 0, 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
            count += len(batch_x)
            updates += 1
        losses.append({
            "model": name, "horizon_min": horizon, "window_length": window,
            "epoch": epoch + 1, "optimizer_updates": updates,
            "train_standardized_mse": total / count,
        })
    elapsed = time.perf_counter() - started
    test_scaled = sx.transform(test_x.reshape(-1, feature_count)).reshape(test_x.shape).astype(np.float32)
    net.eval()
    with torch.no_grad():
        prediction = sy.inverse_transform(
            net(torch.from_numpy(test_scaled)).numpy().reshape(-1, 1)
        ).ravel()
    return prediction, elapsed, losses


def fit_predict(model_name, train_x, train_y, test_x, window, horizon):
    current = test_x[:, -1, 0]
    if model_name == "Persistence":
        return current.astype(np.float64), 0.0, []
    flatten_train = train_x.reshape(len(train_x), -1)
    flatten_test = test_x.reshape(len(test_x), -1)
    if model_name == "PR":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg", LinearRegression(fit_intercept=True)),
        ])
        y = train_y
        started = time.perf_counter()
        model.fit(flatten_train, y)
        elapsed = time.perf_counter() - started
        prediction = model.predict(flatten_test)
        return prediction, elapsed, []
    if model_name == "Delta XGBoost":
        model = xgb()
        started = time.perf_counter()
        model.fit(flatten_train, train_y - train_x[:, -1, 0])
        elapsed = time.perf_counter() - started
        prediction = model.predict(flatten_test) + current
        return prediction, elapsed, []
    return train_neural(model_name, train_x, train_y, test_x, window, horizon)


def checkpoint_valid(horizon):
    paths = {
        suffix: CHECKPOINTS / f"{horizon}min_{suffix}.csv"
        for suffix in ("metrics", "predictions", "training_times", "neural_training_loss")
    }
    if not all(path.exists() for path in paths.values()):
        return False
    result = pd.read_csv(paths["metrics"])
    timing = pd.read_csv(paths["training_times"])
    losses = pd.read_csv(paths["neural_training_loss"])
    expected = {
        (source, window, model)
        for source in ("Lavoisier_train", "D1_full")
        for window in WINDOWS
        for model in MODELS
    }
    keys = set(zip(result.training_source, result.window_length, result.model))
    return (
        len(result) == len(expected)
        and keys == expected
        and not result.duplicated(["training_source", "window_length", "model"]).any()
        and np.isfinite(result[["MAE", "RMSE", "Max_Error", "Bias"]].to_numpy(float)).all()
        and result.test_samples.gt(0).all()
        and len(timing) == len(expected)
        and len(pd.read_csv(paths["predictions"])) > 0
        and len(losses) == 60
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    cutoff = pd.Timestamp(json.loads((LOCAL / "split_config.json").read_text())["cutoff_utc"])
    result_rows, prediction_frames, loss_frames, timing_rows = [], [], [], []

    for horizon in args.horizons:
        if checkpoint_valid(horizon):
            print(f"Validated S3 checkpoint; skipping {horizon}min", flush=True)
            continue
        for suffix in ("metrics", "predictions", "training_times", "neural_training_loss"):
            old_path = CHECKPOINTS / f"{horizon}min_{suffix}.csv"
            if old_path.exists():
                backup = old_path.with_name(
                    old_path.name + ".invalid_" + time.strftime("%Y%m%d_%H%M%S")
                )
                old_path.rename(backup)
                print(f"Preserved invalid checkpoint as {backup}", flush=True)
        metric_start, prediction_start = len(result_rows), len(prediction_frames)
        timing_start, loss_start = len(timing_rows), len(loss_frames)
        local_frame = paired_frame("Lavoisier", horizon, cutoff)
        local_x, local_y, local_meta = windows_for(local_frame, max(WINDOWS))
        local_train_mask = local_meta.partition.eq("train").to_numpy()
        local_test_mask = local_meta.partition.eq("test").to_numpy()
        if not local_train_mask.any() or not local_test_mask.any():
            raise ValueError(f"Empty common local windows at {horizon}min")
        test_meta = local_meta[local_test_mask].reset_index(drop=True)
        test_x_max = local_x[local_test_mask]
        test_y = local_y[local_test_mask]
        if not (test_meta.input_time >= cutoff).all():
            raise ValueError("S3 test histories cross the local cutoff")

        for source in ("Lavoisier_train", "D1_full"):
            if source == "Lavoisier_train":
                train_x_max = local_x[local_train_mask]
                train_y = local_y[local_train_mask]
            else:
                public_frame = paired_frame("D1", horizon, cutoff)
                public_x, public_y, public_meta = windows_for(public_frame, max(WINDOWS))
                train_x_max, train_y = public_x, public_y
                if len(train_y) > D1_MAX_TRAIN_WINDOWS:
                    rng = np.random.default_rng(SEED)
                    selected = np.sort(rng.choice(len(train_y), D1_MAX_TRAIN_WINDOWS, replace=False))
                    train_x_max, train_y = train_x_max[selected], train_y[selected]
                del public_frame, public_x, public_y, public_meta
                gc.collect()

            for window in WINDOWS:
                train_x = train_x_max[:, -window:, :]
                test_x = test_x_max[:, -window:, :]
                for model_name in MODELS:
                    print(
                        f"S3 {source} {horizon}min window={window} {model_name} "
                        f"train={len(train_y)} test={len(test_y)}",
                        flush=True,
                    )
                    prediction, elapsed, losses = fit_predict(
                        model_name, train_x, train_y, test_x, window, horizon,
                    )
                    result_rows.append({
                        "experiment": "S3", "training_source": source,
                        "test_dataset": "Lavoisier", "scope": "all",
                        "horizon_min": horizon,
                        "window_length": window, "model": model_name,
                        "training_samples": len(train_y), "test_samples": len(test_y),
                        **metric(test_y, prediction),
                    })
                    timing_rows.append({
                        "experiment": "S3", "training_source": source,
                        "horizon_min": horizon, "window_length": window,
                        "model": model_name, "training_samples": len(train_y),
                        "training_seconds": elapsed,
                    })
                    loss_frames.extend(losses)
                    prediction_frames.append(pd.DataFrame({
                        "experiment": "S3", "training_source": source,
                        "input_time": test_meta.input_time.to_numpy(),
                        "target_time": test_meta.target_time.to_numpy(),
                        "horizon_min": horizon, "window_length": window,
                        "model": model_name, "actual_temp": test_y,
                        "predicted_temp": prediction,
                    }))
                    del prediction
                    gc.collect()
            del train_x_max, train_y
            gc.collect()

        pd.DataFrame(result_rows[metric_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_metrics.csv", index=False,
        )
        pd.concat(prediction_frames[prediction_start:], ignore_index=True).to_csv(
            CHECKPOINTS / f"{horizon}min_predictions.csv", index=False,
        )
        pd.DataFrame(timing_rows[timing_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_training_times.csv", index=False,
        )
        pd.DataFrame(loss_frames[loss_start:]).to_csv(
            CHECKPOINTS / f"{horizon}min_neural_training_loss.csv", index=False,
        )
        if not checkpoint_valid(horizon):
            raise ValueError(f"S3 checkpoint validation failed for {horizon}min")

    completed_horizons = [h for h in args.horizons if checkpoint_valid(h)]
    if len(completed_horizons) != len(args.horizons):
        raise ValueError("One or more requested S3 horizons lack valid checkpoints")
    result_rows = [
        pd.read_csv(CHECKPOINTS / f"{h}min_metrics.csv").to_dict("records")
        for h in completed_horizons
    ]
    prediction_frames = [
        pd.read_csv(CHECKPOINTS / f"{h}min_predictions.csv")
        for h in completed_horizons
    ]
    timing_rows = [
        pd.read_csv(CHECKPOINTS / f"{h}min_training_times.csv").to_dict("records")
        for h in completed_horizons
    ]
    loss_frames = [
        pd.read_csv(CHECKPOINTS / f"{h}min_neural_training_loss.csv")
        for h in completed_horizons
    ]
    result_rows = [row for rows in result_rows for row in rows]
    timing_rows = [row for rows in timing_rows for row in rows]
    loss_frames = [frame for frame in loss_frames if not frame.empty]
    pd.DataFrame(result_rows).to_csv(OUT / "metrics.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(OUT / "training_times.csv", index=False)
    if loss_frames:
        pd.concat(loss_frames, ignore_index=True).to_csv(OUT / "neural_training_loss.csv", index=False)
    average = pd.DataFrame(result_rows).groupby(
        ["training_source", "window_length", "model"], as_index=False,
    )[["MAE", "RMSE"]].mean()
    average.to_csv(OUT / "average_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(
        data=average, x="window_length", y="MAE", hue="model",
        style="training_source", markers=True, dashes=False, ax=ax,
    )
    ax.set_xticks(WINDOWS)
    ax.set_ylabel("Equal-weight mean MAE across horizons (°C)")
    ax.set_xlabel("Input history length (10-minute observations)")
    ax.set_title("S3 historical window comparison")
    fig.tight_layout()
    fig.savefig(OUT / "window_mae.png", dpi=180)
    plt.close(fig)
    (OUT / "experiment_config.json").write_text(json.dumps({
        "features": FEATURES, "horizons_min": completed_horizons, "history_lengths": WINDOWS,
        "history_observation_interval": "10 min",
        "training_sources": ["Lavoisier chronological first 70%", "D1 full public pairs"],
        "test": "Lavoisier exact matched holdout; each length uses the common length-6 test intersection, all history observations remain within the test partition",
        "models": MODELS, "sequence_length_one_architecture": "baseline one-step input",
        "CNN": "Conv1d with kernel 1 for length 1 and kernel 3/padding 1 for lengths 3 and 6; two convolution layers 32/16 channels; flattened linear readout",
        "RNN-LSTM": "LSTM(input_size=3, hidden_size=32, num_layers=1, batch_first=True) + linear readout",
        "PR": "Flatten window, StandardScaler, degree-2 PolynomialFeatures, LinearRegression",
        "Delta XGBoost": "Flatten window, predict target_temp - current_temp, add current_temp at inference; same fixed XGB parameters as primary",
        "neural_training": {
            "batch_size": BATCH_SIZE, "epochs": EPOCHS,
            "optimizer": "Adam(lr=0.001, betas=(0.9,0.999), eps=1e-8, weight_decay=0)",
            "scalers": "fit on training rows only", "seed": SEED, "threads": THREADS,
        },
        "D1 training cap": D1_MAX_TRAIN_WINDOWS,
        "D1 sampling": "deterministic without replacement, seed 42, due resource limits; this sequence experiment is exploratory",
    }, indent=2))
    print(pd.DataFrame(result_rows).groupby(["training_source", "window_length", "model"], as_index=False).MAE.mean().to_string(index=False))
    print("S3 outputs saved to", OUT)


if __name__ == "__main__":
    main()
