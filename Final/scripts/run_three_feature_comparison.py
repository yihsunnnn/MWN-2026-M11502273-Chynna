"""Run the A5 three-feature benchmark (E3-E10) from the project root."""
import argparse
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
import lightgbm as lgb


ROOT = Path(".")
PREPARED = ROOT / "results/dataset_comparison/prepared"
PREDICTIONS = ROOT / "results/a4_model_comparison"
OUT = ROOT / "results/three_feature_comparison"
CHECKPOINTS = OUT / "checkpoints"
FEATURES = ["server_temp", "cpu_usage", "power"]
HORIZONS = [10, 20, 30, 40]
SOURCES = ["D1_full", "D2_full", "D1_D2_full", "D1_train", "D2_train", "Lavoisier_train"]
MODELS = ["Persistence", "LR", "PR", "LaR", "RR", "CNN", "RNN-LSTM", "XGB", "LGBM", "RF", "DT", "Delta XGBoost"]
THREADS = 2
SEED = 42
BATCH_SIZE = 4096
EPOCHS = 5


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, 1), nn.ReLU(), nn.Conv1d(32, 16, 1),
            nn.ReLU(), nn.Flatten(), nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(-1)).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(3, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        values, _ = self.rnn(x.unsqueeze(1))
        return self.head(values[:, -1, :]).squeeze(-1)


def estimators():
    return {
        "LR": Pipeline([
            ("scale", StandardScaler()),
            ("reg", LinearRegression(fit_intercept=True)),
        ]),
        "PR": Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg", LinearRegression(fit_intercept=True)),
        ]),
        "LaR": Pipeline([
            ("scale", StandardScaler()),
            ("reg", Lasso(alpha=0.01, max_iter=5000, tol=1e-4, selection="cyclic")),
        ]),
        "RR": Pipeline([
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=1.0, solver="auto", tol=1e-4)),
        ]),
        "LGBM": lgb.LGBMRegressor(
            objective="regression", n_estimators=200, learning_rate=0.05,
            num_leaves=31, max_depth=-1, min_child_samples=20, subsample=0.8,
            subsample_freq=1, colsample_bytree=1.0, random_state=SEED,
            n_jobs=THREADS, verbosity=-1, deterministic=True, force_col_wise=True,
        ),
        "RF": RandomForestRegressor(
            n_estimators=50, max_depth=12, min_samples_leaf=5, max_features=1.0,
            bootstrap=True, max_samples=0.5, criterion="squared_error",
            n_jobs=THREADS, random_state=SEED,
        ),
        "DT": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=5, criterion="squared_error",
            splitter="best", random_state=SEED,
        ),
    }


def xgb():
    return XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=1.0, objective="reg:squarederror", tree_method="hist",
        n_jobs=THREADS, random_state=SEED, device="cpu",
    )


def neural(name, x, y, tests, horizon):
    torch.manual_seed(SEED)
    sx, sy = StandardScaler(), StandardScaler()
    xs = sx.fit_transform(x).astype(np.float32)
    ys = sy.fit_transform(y.reshape(-1, 1)).ravel().astype(np.float32)
    net = CNN() if name == "CNN" else LSTM()
    optimizer = torch.optim.Adam(
        net.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
    )
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    logs = []
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        net.train()
        total_loss, total_rows, updates = 0.0, 0, 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            rows = len(batch_x)
            total_loss += loss.item() * rows
            total_rows += rows
            updates += 1
        logs.append({
            "model": name, "horizon_min": horizon, "epoch": epoch + 1,
            "train_standardized_mse": total_loss / total_rows,
            "optimizer_updates": updates,
        })
        print(f"{name} {horizon}min epoch {epoch + 1}/{EPOCHS} loss={total_loss / total_rows:.6g}", flush=True)
    train_seconds = time.perf_counter() - started
    net.eval()
    predictions = {}
    with torch.no_grad():
        for dataset, (test_x, _) in tests.items():
            scaled = sx.transform(test_x).astype(np.float32)
            predictions[dataset] = sy.inverse_transform(
                net(torch.from_numpy(scaled)).numpy().reshape(-1, 1)
            ).ravel()
    return predictions, train_seconds, logs


def metric(actual, prediction):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite prediction error")
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Max_Error": np.abs(error).max(),
        "Bias": error.mean(),
    }


def read_public(name, horizon):
    path = PREPARED / f"{name}_{horizon}min.csv.gz"
    frame = pd.read_csv(path, usecols=[
        "server_id", "input_time", "target_time", "target_temp",
        *FEATURES, "partition",
    ])
    required = ["target_temp", *FEATURES]
    values = frame[required].to_numpy(dtype=np.float32)
    if len(frame) == 0 or not np.isfinite(values).all():
        raise ValueError(f"Empty or nonfinite prepared rows: {path}")
    delta = pd.to_datetime(frame["target_time"]) - pd.to_datetime(frame["input_time"])
    if not (delta == pd.Timedelta(minutes=horizon)).all():
        raise ValueError(f"Invalid timestamps in {path}")
    return {
        "x": values[:, 1:],
        "y": values[:, 0],
        "partition": frame["partition"].to_numpy(),
        "count": len(frame),
    }


def read_lavoisier(horizon, cutoff):
    path = PREDICTIONS / f"{horizon}min_predictions.csv"
    frame = pd.read_csv(path, usecols=[
        "input_time", "target_time", "actual_temp", *FEATURES, "scope", "same_segment",
    ])
    frame["input_time"] = pd.to_datetime(frame["input_time"], utc=True, errors="raise")
    frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True, errors="raise")
    if frame["input_time"].duplicated().any():
        raise ValueError(f"Duplicate local prediction timestamps: {path}")
    if not ((frame.target_time - frame.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError(f"Invalid local horizon: {path}")
    if not np.isfinite(frame[["actual_temp", *FEATURES]].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite local rows: {path}")
    training = frame[frame.target_time < cutoff]
    test = frame[frame.input_time >= cutoff].copy()
    if len(training) == 0 or len(test) == 0:
        raise ValueError(f"Empty local split for horizon {horizon}")
    if not (training.target_time.max() < test.input_time.min()):
        raise ValueError("Local training targets cross the held-out input boundary")
    matched_path = ROOT / f"results/lavoisier_local/{horizon}min_predictions.csv"
    matched = pd.read_csv(matched_path, usecols=[
        "input_time", "target_time", "actual_temp", *FEATURES, "scope", "same_segment",
    ])
    matched["input_time"] = pd.to_datetime(matched.input_time, utc=True, errors="raise")
    matched["target_time"] = pd.to_datetime(matched.target_time, utc=True, errors="raise")
    comparison_columns = ["input_time", "target_time", "actual_temp", *FEATURES, "scope", "same_segment"]
    actual_test = test[comparison_columns].sort_values("input_time").reset_index(drop=True)
    expected_test = matched[comparison_columns].sort_values("input_time").reset_index(drop=True)
    if not actual_test.equals(expected_test):
        raise ValueError(f"Three-feature L test rows do not exactly match E2 for {horizon}min")
    expected_counts = {10: (776, 331), 20: (771, 328), 30: (768, 325), 40: (765, 323)}
    if (len(training), len(test)) != expected_counts[horizon]:
        raise ValueError(
            f"Unexpected local split counts for {horizon}min: "
            f"{len(training)} training, {len(test)} test"
        )
    scope = test["scope"].astype(str).str.lower()
    same = test["same_segment"].astype(str).str.lower().map({"true": True, "false": False})
    if same.isna().any():
        raise ValueError("Invalid same_segment values in local rows")
    return (
        training[FEATURES].to_numpy(dtype=np.float32),
        training.actual_temp.to_numpy(dtype=np.float32),
        {"Lavoisier": (
            test[FEATURES].to_numpy(dtype=np.float32),
            test.actual_temp.to_numpy(dtype=np.float32),
            scope.to_numpy(),
            same.to_numpy(),
        )},
    )


def source_training(source, public, local):
    if source == "Lavoisier_train":
        return local[0], local[1]
    datasets = ["D1", "D2"] if source == "D1_D2_full" else [source.split("_")[0]]
    inputs, targets = [], []
    for dataset in datasets:
        rows = public[dataset]
        selected = np.ones(rows["count"], dtype=bool) if source.endswith("_full") else rows["partition"] == "train"
        inputs.append(rows["x"][selected])
        targets.append(rows["y"][selected])
    return np.concatenate(inputs, axis=0), np.concatenate(targets, axis=0)


def tests_for_source(source, public, local):
    if source in ("D1_full", "D2_full", "D1_D2_full", "Lavoisier_train"):
        return {"Lavoisier": local[2]["Lavoisier"]}
    if source == "D1_train":
        return {"D1": public["D1"], "D2": public["D2"]}
    return {"D2": public["D2"], "D1": public["D1"]}


def scope_metrics(dataset, actual, prediction, rows):
    scopes = [("all", np.ones(len(actual), dtype=bool))]
    if dataset == "Lavoisier":
        categories, same = rows[2], rows[3]
        for label in ("higher", "lower"):
            scopes.append((label, (categories == label) & same))
    result = []
    for scope, mask in scopes:
        if not mask.any():
            print(f"Omitting empty scope {scope} for {dataset}", flush=True)
            continue
        result.append((scope, int(mask.sum()), mask))
    return result


def configuration():
    params = {
        "features": FEATURES, "horizons": HORIZONS, "seed": SEED, "threads": THREADS,
        "estimators": {
            name: str(est.get_params(deep=True)) for name, est in estimators().items()
        },
        "xgb": str(xgb().get_params()),
        "neural": {
            "CNN": str(CNN()), "RNN-LSTM": str(LSTM()),
            "sequence_length": 1, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "optimizer": "Adam(lr=0.001, betas=(0.9,0.999), eps=1e-8, weight_decay=0)",
            "target": "StandardScaler fit on training rows only",
        },
    }
    canonical = json.dumps(params, sort_keys=True, default=str)
    return params, hashlib.sha256(canonical.encode()).hexdigest()


def valid_checkpoint(path, source, horizon, digest):
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return False
    metadata = json.loads(meta.read_text())
    if any(metadata.get(key) != value for key, value in {
        "source": source, "horizon_min": horizon, "config_sha256": digest,
    }.items()):
        return False
    data = pd.read_csv(path)
    if not {"test_dataset", "scope", "model", "MAE", "RMSE", "Max_Error", "Bias", "test_samples"}.issubset(data.columns):
        return False
    expected_targets = {"Lavoisier"} if source in ("D1_full", "D2_full", "D1_D2_full", "Lavoisier_train") else {"D1", "D2"}
    expected_rows = set()
    for target in expected_targets:
        expected_rows.add((target, "all"))
        if target == "Lavoisier":
            expected_rows.update({(target, "higher"), (target, "lower")})
    expected = {(target, scope, model) for target, scope in expected_rows for model in MODELS}
    actual = set(zip(data.test_dataset, data.scope, data.model))
    needed = ["MAE", "RMSE", "Max_Error", "Bias", "test_samples"]
    return (
        actual == expected
        and len(data) == len(expected)
        and not data.duplicated(["test_dataset", "scope", "model"]).any()
        and np.isfinite(data[needed].to_numpy(dtype=float)).all()
        and (data.test_samples > 0).all()
    )


def move_invalid(path):
    if not path.exists():
        return
    suffix = time.strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(path.name + f".invalid_{suffix}")
    path.rename(backup)
    print(f"Preserved invalid checkpoint as {backup}", flush=True)


def run_one(source, horizon, digest):
    checkpoint = CHECKPOINTS / f"{source}_{horizon}min.csv"
    if valid_checkpoint(checkpoint, source, horizon, digest):
        print(f"Validated checkpoint; skipping {source} {horizon}min", flush=True)
        return
    move_invalid(checkpoint)
    move_invalid(checkpoint.with_suffix(".json"))
    move_invalid(CHECKPOINTS / f"{source}_{horizon}min_loss.csv")
    print(f"Loading {source} {horizon}min inputs", flush=True)
    if source in ("D1_D2_full", "D1_train", "D2_train"):
        public_names = ("D1", "D2")
    elif source == "D1_full":
        public_names = ("D1",)
    elif source == "D2_full":
        public_names = ("D2",)
    else:
        public_names = ()
    public = {name: read_public(name, horizon) for name in public_names}
    cutoff = pd.Timestamp(json.loads(
        (ROOT / "results/lavoisier_local/split_config.json").read_text()
    )["cutoff_utc"])
    local = read_lavoisier(horizon, cutoff)
    x, y = source_training(source, public, local)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid training arrays for {source} {horizon}min")
    target_data = tests_for_source(source, public, local)
    tests = {
        name: (rows["x"][rows["partition"] == "test"], rows["y"][rows["partition"] == "test"])
        if name != "Lavoisier" else (rows[0], rows[1])
        for name, rows in target_data.items()
    }
    if any(not len(tx) or not np.isfinite(tx).all() or not np.isfinite(ty).all() for tx, ty in tests.values()):
        raise ValueError(f"Invalid test arrays for {source} {horizon}min")
    predictions = {name: {"Persistence": tx[:, 0].astype(np.float64)} for name, (tx, _) in tests.items()}
    timing_rows, losses = [], []
    constructors = estimators()
    constructors.update({"XGB": xgb(), "Delta XGBoost": xgb()})
    for name, model in constructors.items():
        print(f"Training {source} {horizon}min {name} ({len(x)} rows)", flush=True)
        started = time.perf_counter()
        train_y = y - x[:, 0] if name == "Delta XGBoost" else y
        model.fit(x, train_y)
        elapsed = time.perf_counter() - started
        for dataset, (tx, _) in tests.items():
            prediction = model.predict(tx)
            if name == "Delta XGBoost":
                prediction = prediction + tx[:, 0]
            predictions[dataset][name] = np.asarray(prediction, dtype=np.float64)
        timing_rows.append({
            "model": name, "horizon_min": horizon, "training_source": source,
            "training_samples": len(x), "training_seconds": elapsed,
        })
        del model
        gc.collect()
    for name in ("CNN", "RNN-LSTM"):
        predicted, elapsed, logs = neural(name, x, y, tests, horizon)
        for dataset, values in predicted.items():
            predictions[dataset][name] = values
        timing_rows.append({
            "model": name, "horizon_min": horizon, "training_source": source,
            "training_samples": len(x), "training_seconds": elapsed,
        })
        losses.extend(logs)
        gc.collect()
    rows_out = []
    for dataset, (_, actual) in tests.items():
        for scope, samples, mask in scope_metrics(dataset, actual, None, target_data[dataset]):
            for name in MODELS:
                rows_out.append({
                    "experiment": {
                        "D1_full": "E3", "D2_full": "E4", "D1_D2_full": "E5",
                        "D1_train": {"D1": "E6", "D2": "E8"},
                        "D2_train": {"D1": "E9", "D2": "E7"},
                        "Lavoisier_train": "E10",
                    }[source] if source not in ("D1_train", "D2_train") else {
                        "D1_train": {"D1": "E6", "D2": "E8"},
                        "D2_train": {"D1": "E9", "D2": "E7"},
                    }[source][dataset],
                    "training_source": source, "test_dataset": dataset,
                    "scope": scope, "horizon_min": horizon, "model": name,
                    "test_samples": samples,
                    **metric(actual[mask], predictions[dataset][name][mask]),
                })
    pd.DataFrame(rows_out).to_csv(checkpoint, index=False)
    pd.DataFrame(losses).to_csv(CHECKPOINTS / f"{source}_{horizon}min_loss.csv", index=False)
    (CHECKPOINTS / f"{source}_{horizon}min.json").write_text(json.dumps({
        "source": source, "horizon_min": horizon, "config_sha256": digest,
        "training_samples": len(x), "training_seconds": timing_rows,
    }, indent=2))
    del public, local, x, y, target_data, tests, predictions
    gc.collect()
    if not valid_checkpoint(checkpoint, source, horizon, digest):
        raise ValueError(f"Checkpoint failed validation immediately after writing: {checkpoint}")
    print(f"Saved validated checkpoint {checkpoint}", flush=True)


def write_config(params, digest):
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    params["config_sha256"] = digest
    (OUT / "model_parameters.json").write_text(json.dumps(params, indent=2, default=str))
    (OUT / "experiment_config.json").write_text(json.dumps({
        "experiments": {
            "E3": {"train": "D1 full", "test": "Lavoisier last 30%"},
            "E4": {"train": "D2 full", "test": "Lavoisier last 30%"},
            "E5": {"train": "D1+D2 full", "test": "Lavoisier last 30%"},
            "E6": {"train": "D1 first 70% per server", "test": "D1 last 30% per server"},
            "E7": {"train": "D2 first 70% per server", "test": "D2 last 30% per server"},
            "E8": {"train": "D1 first 70% per server", "test": "D2 last 30% per server"},
            "E9": {"train": "D2 first 70% per server", "test": "D1 last 30% per server"},
            "E10": {"train": "Lavoisier first 70%", "test": "Lavoisier last 30%"},
        },
        "features": FEATURES, "horizons_min": HORIZONS, "seed": SEED,
        "threads": THREADS, "configuration_sha256": digest,
        "checkpoint_policy": "Reuse only schema-complete checkpoints matching this configuration hash",
    }, indent=2))


def aggregate():
    paths = sorted(CHECKPOINTS.glob("*min.csv"))
    if len(paths) != 24:
        raise ValueError(f"Expected 24 source/horizon checkpoints; found {len(paths)}")
    combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    all_scope = combined[combined.scope == "all"]
    if len(all_scope) != 384:
        raise ValueError(f"Expected 384 all-scope model rows; found {len(all_scope)}")
    if combined.duplicated(["experiment", "scope", "horizon_min", "model"]).any():
        raise ValueError("Duplicate experiment metrics")
    if not np.isfinite(combined[["MAE", "RMSE", "Max_Error", "Bias"]].to_numpy(float)).all():
        raise ValueError("Nonfinite output metrics")
    combined.to_csv(OUT / "model_metrics.csv", index=False)
    average = combined.groupby(
        ["experiment", "training_source", "test_dataset", "scope", "model"],
        as_index=False,
    )[["MAE", "RMSE", "Max_Error", "Bias"]].mean()
    average.to_csv(OUT / "average_metrics.csv", index=False)
    params, digest = configuration()
    timing, losses = [], []
    for path in paths:
        metadata = json.loads(path.with_suffix(".json").read_text())
        timing.extend(metadata["training_seconds"])
        loss_path = CHECKPOINTS / f"{path.stem}_loss.csv"
        if loss_path.exists():
            loss_frame = pd.read_csv(loss_path)
            loss_frame["training_source"] = metadata["source"]
            losses.append(loss_frame)
    pd.DataFrame(timing).to_csv(OUT / "training_summary.csv", index=False)
    if losses:
        pd.concat(losses, ignore_index=True).to_csv(OUT / "neural_training_loss.csv", index=False)
    sns.set_theme(style="whitegrid")
    for dataset in ("Lavoisier", "D1", "D2"):
        view = average[(average.test_dataset == dataset) & (average.scope == "all")]
        if view.empty:
            continue
        order = ["E3", "E4", "E5", "E10"] if dataset == "Lavoisier" else (["E6", "E9"] if dataset == "D1" else ["E7", "E8"])
        matrix = view.pivot(index="model", columns="experiment", values="MAE").reindex(index=MODELS, columns=order)
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(matrix, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
        ax.set_title(f"{dataset} test — mean MAE across horizons (°C)")
        fig.tight_layout()
        fig.savefig(OUT / f"{dataset}_mae_heatmap.png", dpi=180)
        plt.close(fig)
    print(f"Validated {len(paths)} checkpoints and {len(all_scope)} all-scope rows", flush=True)
    print("All-scope experiment coverage:", all_scope.groupby(["experiment", "horizon_min"]).size().to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    params, digest = configuration()
    write_config(params, digest)
    for horizon in args.horizons:
        for source in args.sources:
            run_one(source, horizon, digest)
    if set(args.horizons) == set(HORIZONS) and set(args.sources) == set(SOURCES):
        aggregate()


if __name__ == "__main__":
    main()
