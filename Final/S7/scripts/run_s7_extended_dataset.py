#!/usr/bin/env python3
"""S7 extended Lavoisier dataset evaluation."""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(".")
OUT = ROOT / "results/s7_extended_dataset"
CHECKPOINTS = OUT / "checkpoints"
SELECTED = ROOT / "results/hyperparameter_optimization/s6/selected_parameters.csv"
ORIGINAL = ROOT / "results/new_dataset/data_10min.csv"
HORIZONS = [10, 20, 30, 40]
FEATURES = ["server_temp", "cpu_usage", "power"]
MODELS = ["Persistence", "LR", "PR", "LaR", "RR", "DT", "RF", "XGB",
          "LGBM", "Delta XGBoost", "CNN", "RNN-LSTM"]
STOCHASTIC = {"DT", "RF", "XGB", "LGBM", "Delta XGBoost", "CNN", "RNN-LSTM"}
DETERMINISTIC = {"LR", "PR", "LaR", "RR"}
THREADS = 2

torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)


class CNN(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feature_count, 32, 1), nn.ReLU(),
            nn.Conv1d(32, 16, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(-1)).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, feature_count, hidden):
        super().__init__()
        self.rnn = nn.LSTM(feature_count, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        values, _ = self.rnn(x.unsqueeze(1))
        return self.head(values[:, -1, :]).squeeze(-1)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def log(message):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now(tz='Asia/Taipei').isoformat()} {message}"
    print(line, flush=True)
    with (OUT / "execution.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_influx_month(path):
    records = []
    header = None
    sensor_map = {
        ("server_temperature", "temperature_c"): "server_temp",
        ("server_cpu_usage", "cpu_usage_percent"): "cpu_usage",
        ("server_power", "power_consumed_watts"): "power",
    }
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or not any(row):
                continue
            if row[0].startswith("#"):
                continue
            if "_time" in row and "_value" in row:
                header = row
                continue
            if header is None or len(row) != len(header):
                raise ValueError(f"Unexpected row in {path}: {row[:6]}")
            d = dict(zip(header, row))
            feature = sensor_map.get((d.get("_measurement"), d.get("_field")))
            if feature is None:
                continue
            if d.get("server_name") != "Lavoisier":
                raise ValueError(f"Unexpected server_name in {path}")
            if feature == "server_temp" and (d.get("sensor_name"), d.get("physical_context")) != ("CPU Temp", "CPU"):
                raise ValueError(f"Unexpected CPU temperature sensor in {path}")
            records.append((d["_time"], d["_value"], feature))
    raw = pd.DataFrame(records, columns=["timestamp", "value", "feature"])
    if raw.empty:
        raise ValueError(f"No usable records in {path}")
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True, format="mixed", errors="raise").dt.tz_convert("Asia/Taipei")
    raw["timestamp"] = raw.timestamp.dt.floor("min")
    raw["value"] = pd.to_numeric(raw.value, errors="coerce")
    raw = raw.dropna(subset=["timestamp", "value"])
    if raw.timestamp.duplicated().any() and False:
        pass
    wide = raw.pivot_table(index="timestamp", columns="feature", values="value", aggfunc="mean").sort_index()
    wide = wide.reindex(columns=FEATURES).asfreq("1min")
    counts = wide.resample("10min", closed="left", label="right").count()
    data = wide.resample("10min", closed="left", label="right").mean()
    data = data.where(counts == 10)
    data = data.dropna(how="all")
    return data


def prepare_monthly_extended():
    paths = [
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202609.csv",
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202610.csv",
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202611.csv",
    ]
    parts = [read_influx_month(path) for path in paths]
    frame = pd.concat(parts).sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    sep_start = pd.Timestamp("2026-09-01 00:00:00", tz="Asia/Taipei")
    nov_start = pd.Timestamp("2026-11-01 00:00:00", tz="Asia/Taipei")
    dec_start = pd.Timestamp("2026-12-01 00:00:00", tz="Asia/Taipei")
    frame = frame.loc[(frame.index >= sep_start) & (frame.index < dec_start)]
    return frame, sep_start, nov_start, dec_start


def read_original():
    frame = pd.read_csv(ORIGINAL)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    frame = frame.sort_values("timestamp").set_index("timestamp")
    frame = frame[FEATURES]
    return frame


def build_horizon(frame, horizon, train_name, sep_start=None, nov_start=None, dec_start=None, test_frame=None):
    inputs = frame.copy()
    inputs = inputs.dropna(subset=FEATURES)
    lookup = inputs["server_temp"]
    target_times = inputs.index + pd.Timedelta(minutes=horizon)
    target = lookup.reindex(target_times)
    rows = inputs.copy()
    rows["target_time"] = target_times
    rows["target_temp"] = target.to_numpy()
    rows = rows.dropna(subset=[*FEATURES, "target_temp"]).reset_index(drop=False)
    rows = rows.rename(columns={"timestamp": "input_time"})
    if "index" in rows.columns:
        rows = rows.rename(columns={"index": "input_time"})
    rows["input_time"] = pd.to_datetime(rows["input_time"], utc=True, errors="raise")
    rows["target_time"] = pd.to_datetime(rows["target_time"], utc=True, errors="raise")
    rows["server_id"] = "Lavoisier"
    if train_name == "A":
        cutoff = pd.Timestamp("2026-10-10 14:30:00", tz="Asia/Taipei")
        cutoff = cutoff.tz_convert("UTC")
        train = rows[(rows.target_time < cutoff)].copy()
        nov_start = pd.Timestamp("2026-11-01 00:00:00", tz="Asia/Taipei").tz_convert("UTC")
        dec_start = pd.Timestamp("2026-12-01 00:00:00", tz="Asia/Taipei").tz_convert("UTC")
    elif train_name == "B":
        train = rows[(rows.input_time >= sep_start) & (rows.target_time < nov_start)].copy()
    else:
        raise ValueError(train_name)
    if test_frame is None:
        test_frame = frame
    if test_frame is not None:
        test_frame = test_frame.copy()
        test_lookup = test_frame["server_temp"]
        test_target_times = test_frame.index + pd.Timedelta(minutes=horizon)
        test_rows = test_frame.copy()
        test_rows["target_time"] = test_target_times
        test_rows["target_temp"] = test_lookup.reindex(test_target_times).to_numpy()
        test_rows = test_rows.dropna(subset=[*FEATURES, "target_temp"]).reset_index(drop=False)
        if "timestamp" in test_rows.columns:
            test_rows = test_rows.rename(columns={"timestamp": "input_time"})
        elif "index" in test_rows.columns:
            test_rows = test_rows.rename(columns={"index": "input_time"})
        else:
            test_rows = test_rows.rename(columns={test_rows.columns[0]: "input_time"})
        test_rows["input_time"] = pd.to_datetime(test_rows["input_time"], utc=True, errors="raise")
        test_rows["target_time"] = pd.to_datetime(test_rows["target_time"], utc=True, errors="raise")
        test_rows["server_id"] = "Lavoisier"
    else:
        test_rows = rows
    test = test_rows[(test_rows.input_time >= nov_start) & (test_rows.target_time < dec_start)
                     & (test_rows.target_time <= nov_start + pd.Timedelta(days=30))].copy()
    test = test[(test.target_time >= nov_start) & (test.target_time < dec_start)].copy()
    if train.empty or test.empty:
        raise ValueError(f"Empty S7 split for group {train_name}, horizon {horizon}")
    if not ((train.target_time - train.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError("Invalid horizon in training rows")
    if not ((test.target_time - test.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError("Invalid horizon in test rows")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare_config_and_data():
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    if not SELECTED.exists():
        raise FileNotFoundError("Missing S6 selected_parameters.csv")
    selected = pd.read_csv(SELECTED)
    selected = selected[
        selected.stage.eq("s6-a")
        & selected.source.eq("Lavoisier")
        & selected.feature_count.eq(3)
        & selected.status.eq("selected")
    ].copy()
    selected = selected.sort_values(["horizon_min", "model"])
    if len(selected) != 44:
        raise ValueError(f"Expected 44 selected 3-feature S6 configurations, found {len(selected)}")
    if set(selected.model) != set(MODELS) - {"Persistence"}:
        raise ValueError(f"Unexpected S6 model set: {sorted(selected.model.unique())}")

    original = read_original()
    extended, sep_start, nov_start, dec_start = prepare_monthly_extended()
    original_cutoff = pd.Timestamp("2026-10-10 14:30:00", tz="Asia/Taipei").tz_convert("UTC")
    nov_start_utc = nov_start.tz_convert("UTC")
    dec_start_utc = dec_start.tz_convert("UTC")

    datasets = {}
    quality = []
    for horizon in HORIZONS:
        train_a, test_a = build_horizon(original, horizon, "A", test_frame=extended)
        train_b, test_b = build_horizon(extended, horizon, "B", sep_start, nov_start_utc, dec_start_utc)
        if not train_a.server_temp.notna().all():
            raise ValueError("Missing original training temperatures")
        if not test_a[["server_temp", "cpu_usage", "power", "target_temp"]].notna().all().all():
            raise ValueError("Missing original test values")
        if not test_b[["server_temp", "cpu_usage", "power", "target_temp"]].notna().all().all():
            raise ValueError("Missing extended test values")
        if (
            len(test_a) != len(test_b)
            or not np.array_equal(test_a.input_time.astype("int64"), test_b.input_time.astype("int64"))
            or not np.array_equal(test_a.target_time.astype("int64"), test_b.target_time.astype("int64"))
            or not np.array_equal(test_a.target_temp.to_numpy(dtype=np.float64),
                                  test_b.target_temp.to_numpy(dtype=np.float64))
        ):
            raise ValueError(f"Test timestamps/targets differ for horizon {horizon}")
        if (train_a.target_time >= original_cutoff).any():
            raise ValueError("Group A training crosses original cutoff")
        if (train_b.target_time >= nov_start_utc).any():
            raise ValueError("Group B training crosses November 1 cutoff")
        if set(train_a.input_time).intersection(set(test_a.input_time)):
            raise ValueError("Unexpected train/test input overlap")
        datasets[(horizon, "A")] = train_a
        datasets[(horizon, "B")] = train_b
        datasets[(horizon, "test")] = test_a
        quality.append({
            "horizon_min": horizon,
            "A_train_samples": len(train_a),
            "B_train_samples": len(train_b),
            "test_samples": len(test_a),
            "A_first_train_input": train_a.input_time.min(),
            "A_last_train_input": train_a.input_time.max(),
            "B_first_train_input": train_b.input_time.min(),
            "B_last_train_input": train_b.input_time.max(),
            "test_first_input": test_a.input_time.min(),
            "test_last_input": test_a.input_time.max(),
            "test_first_target": test_a.target_time.min(),
            "test_last_target": test_a.target_time.max(),
        })

    prepared_path = OUT / "prepared_s7.parquet"
    npz_path = OUT / "prepared_s7.npz"
    try:
        import pyarrow  # noqa: F401
        for horizon in HORIZONS:
            for group in ("A", "B"):
                datasets[(horizon, group)].assign(group=group, horizon=horizon).to_parquet(
                    OUT / f"prepared_{group}_{horizon}.parquet", index=False
                )
        datasets[(HORIZONS[0], "test")].assign(horizon=10).to_csv(OUT / "test_preview.csv", index=False)
    except Exception:
        pass
    np.savez_compressed(
        npz_path,
        **{
            f"{horizon}_{group}_{kind}_{column}": values
            for horizon in HORIZONS
            for group in ("A", "B")
            for kind, frame in [("train", datasets[(horizon, group)]),
                                ("test", datasets[(horizon, "test")])]
            for column, values in [
                ("input_unix", frame.input_time.astype("int64").to_numpy()),
                ("target_unix", frame.target_time.astype("int64").to_numpy()),
                ("features", frame[FEATURES].to_numpy(dtype=np.float32)),
                ("target", frame.target_temp.to_numpy(dtype=np.float32)),
            ]
        }
    )

    source_paths = [
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202609.csv",
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202610.csv",
        ROOT / "data/lavoisier/Lavoisier_CPU_4metrics_202611.csv",
        ORIGINAL,
    ]
    hashes = {str(path): sha256_file(path) for path in source_paths}
    config = {
        "experiment": "S7",
        "features": FEATURES,
        "horizons": HORIZONS,
        "models": MODELS,
        "groups": {"A": "original E10 chronological outer training subset",
                   "B": "September 1 through November 1 exclusive"},
        "A_cutoff_utc": str(original_cutoff),
        "A_cutoff_taipei": str(original_cutoff.tz_convert("Asia/Taipei")),
        "B_train_start": str(sep_start),
        "B_train_end_exclusive": str(nov_start),
        "test_start": str(nov_start),
        "test_end_exclusive": str(dec_start),
        "sequence_length": 1,
        "threads": THREADS,
        "source_hashes": hashes,
        "selected_config_count": len(selected),
    }
    atomic_json(config, OUT / "experiment_manifest.json")
    selected.to_csv(OUT / "experiment_manifest.csv", index=False)
    atomic_csv(pd.DataFrame(quality), OUT / "dataset_comparison.csv")

    month_quality = []
    for path in source_paths[:3]:
        raw = read_influx_month(path)
        month_quality.append({
            "source_file": str(path),
            "10min_rows": len(raw),
            "first_timestamp": raw.index.min(),
            "last_timestamp": raw.index.max(),
            "missing_server_temp": int(raw.server_temp.isna().sum()),
            "missing_cpu_usage": int(raw.cpu_usage.isna().sum()),
            "missing_power": int(raw.power.isna().sum()),
            "complete_3F_rows": int(raw.dropna(subset=FEATURES).shape[0]),
        })
    atomic_csv(pd.DataFrame(month_quality), OUT / "dataset_quality.csv")
    write_split_manifest(datasets, config)
    log("Prepare complete: 44 selected configurations, 4 horizons, 2 training groups")
    return selected, datasets, config


def write_split_manifest(datasets, config):
    rows = []
    for horizon in HORIZONS:
        test = datasets[(horizon, "test")]
        for group in ("A", "B"):
            train = datasets[(horizon, group)]
            for label, frame in (("train", train), ("test", test)):
                rows.append({
                    "horizon_min": horizon,
                    "group": group,
                    "split": label,
                    "samples": len(frame),
                    "first_input_time": str(frame.input_time.min()),
                    "last_input_time": str(frame.input_time.max()),
                    "first_target_time": str(frame.target_time.min()),
                    "last_target_time": str(frame.target_time.max()),
                    "target_overlap_with_training": (
                        bool(set(frame.target_time) & set(train.target_time))
                        if label == "test" else False
                    ),
                    "config_hash": json_hash(config),
                })
    atomic_csv(pd.DataFrame(rows), OUT / "split_manifest.csv")


def metrics(actual, prediction):
    actual = np.asarray(actual, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    error = prediction - actual
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite prediction error")
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "Max_Error": float(np.abs(error).max()),
        "Bias": float(error.mean()),
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_estimator(model, params, seed):
    if model == "LR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", LinearRegression(fit_intercept=params.get("fit_intercept", True)))])
    if model == "PR":
        return Pipeline([("scale", StandardScaler()),
                         ("poly", PolynomialFeatures(degree=params["degree"], include_bias=False)),
                         ("reg", LinearRegression(fit_intercept=True))])
    if model == "LaR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", Lasso(alpha=params["alpha"], max_iter=params.get("max_iter", 5000),
                                       tol=params.get("tol", 0.0001), selection="cyclic"))])
    if model == "RR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", Ridge(alpha=params["alpha"], solver="auto",
                                       tol=params.get("tol", 0.0001)))])
    if model in ("XGB", "Delta XGBoost"):
        return XGBRegressor(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            learning_rate=params["learning_rate"], subsample=0.8, colsample_bytree=1.0,
            objective="reg:squarederror", tree_method="hist", n_jobs=THREADS,
            random_state=seed, device="cpu",
        )
    if model == "LGBM":
        return lgb.LGBMRegressor(
            objective="regression", n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"], num_leaves=params["num_leaves"],
            max_depth=-1, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=1.0, random_state=seed, n_jobs=THREADS, verbosity=-1,
            deterministic=True, force_col_wise=True,
        )
    if model == "RF":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"], max_features=1.0,
            bootstrap=True, max_samples=0.5, criterion="squared_error",
            n_jobs=THREADS, random_state=seed,
        )
    if model == "DT":
        return DecisionTreeRegressor(
            max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
            criterion="squared_error", splitter="best", random_state=seed,
        )
    raise ValueError(f"Unsupported estimator {model}")


def train_predict(model, params, train, test, seed):
    seed_everything(seed)
    x = train[FEATURES].to_numpy(dtype=np.float32)
    y = train.target_temp.to_numpy(dtype=np.float32)
    xt = test[FEATURES].to_numpy(dtype=np.float32)
    yt = test.target_temp.to_numpy(dtype=np.float32)
    started = time.perf_counter()

    if model in DETERMINISTIC:
        estimator = build_estimator(model, params, seed)
        estimator.fit(x, y)
        elapsed = time.perf_counter() - started
        prediction = estimator.predict(xt)
        fitted = estimator
    elif model in ("XGB", "LGBM", "DT", "RF", "Delta XGBoost"):
        estimator = build_estimator(model, params, seed)
        target = y - x[:, 0] if model == "Delta XGBoost" else y
        estimator.fit(x, target)
        elapsed = time.perf_counter() - started
        prediction = estimator.predict(xt)
        if model == "Delta XGBoost":
            prediction = prediction + xt[:, 0]
        fitted = estimator
    elif model in ("CNN", "RNN-LSTM"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        sx, sy = StandardScaler(), StandardScaler()
        xs = sx.fit_transform(x).astype(np.float32)
        ys = sy.fit_transform(y.reshape(-1, 1)).ravel().astype(np.float32)
        xts = sx.transform(xt).astype(np.float32)
        hidden = params.get("hidden", 32)
        net = CNN(len(FEATURES)) if model == "CNN" else LSTM(len(FEATURES), hidden)
        optimizer = torch.optim.Adam(
            net.parameters(), lr=params["learning_rate"], betas=(0.9, 0.999),
            eps=1e-8, weight_decay=0,
        )
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)),
            batch_size=params["batch_size"], shuffle=True, drop_last=False,
            num_workers=0, generator=generator,
        )
        for _epoch in range(params["epochs"]):
            net.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(net(bx), by)
                loss.backward()
                optimizer.step()
        elapsed = time.perf_counter() - started
        net.eval()
        with torch.no_grad():
            scaled = net(torch.from_numpy(xts)).numpy().reshape(-1, 1)
        prediction = sy.inverse_transform(scaled).ravel()
        fitted = {"network": net, "input_scaler": sx, "target_scaler": sy}
    elif model == "Persistence":
        elapsed = 0.0
        prediction = test.server_temp.to_numpy(dtype=np.float32)
        fitted = None
    else:
        raise ValueError(model)
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape[0] != len(test):
        raise ValueError("Prediction length mismatch")
    return prediction, elapsed, fitted


def frame_hash(train, test, horizon):
    columns = ["input_time", "target_time", "target_temp", *FEATURES]
    payload = pd.concat([
        train[columns].assign(split="train"),
        test[columns].assign(split="test"),
    ], ignore_index=True)
    hashed = pd.util.hash_pandas_object(payload, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def job_spec(selected, datasets, horizon, group, model):
    row = selected[(selected.horizon_min == horizon) & (selected.model == model)]
    if model == "Persistence":
        params = {}
    else:
        if len(row) != 1:
            raise ValueError(f"Missing/duplicate S6 config: {model}/{horizon}")
        params = json.loads(row.iloc[0].selected_parameters_json)
    train = datasets[(horizon, group)]
    test = datasets[(horizon, "test")]
    data_hash = frame_hash(train, test, horizon)
    config_hash = json_hash({
        "model": model,
        "horizon": horizon,
        "group": group,
        "params": params,
        "features": FEATURES,
        "sequence_length": 1,
    })
    return params, train, test, data_hash, config_hash


def checkpoint_key(group, model, horizon, seed, data_hash, config_hash):
    return hashlib.sha256(json.dumps([
        "S7", group, model, horizon, seed, data_hash, config_hash
    ], separators=(",", ":")).encode()).hexdigest()


def load_checkpoint(path):
    try:
        record = json.loads(path.read_text())
        npz = np.load(path.with_suffix(".npz"))
        return record, npz
    except Exception:
        return None, None


def run_job(selected, datasets, config, horizon, group, model, seed, category):
    params, train, test, data_hash, config_hash = job_spec(
        selected, datasets, horizon, group, model
    )
    key = checkpoint_key(group, model, horizon, seed, data_hash, config_hash)
    cpath = CHECKPOINTS / f"{key}.json"
    if cpath.exists():
        record, npz = load_checkpoint(cpath)
        if record and record.get("status") == "complete":
            if record.get("data_hash") != data_hash or record.get("config_hash") != config_hash:
                raise ValueError(f"Checkpoint compatibility mismatch: {key}")
            if record.get("key") != key:
                raise ValueError(f"Checkpoint key mismatch: {key}")
            record["category"] = category
            append_run_record(record)
            npz.close()
            return record, False

    wall_started = time.perf_counter()
    try:
        prediction, fit_seconds, _fitted = train_predict(model, params, train, test, seed)
        actual = test.target_temp.to_numpy(dtype=np.float64)
        scores = metrics(actual, prediction)
        wall_seconds = time.perf_counter() - wall_started
        error = prediction - actual
        record = {
            "key": key,
            "experiment": "S7",
            "category": category,
            "group": group,
            "model": model,
            "horizon": horizon,
            "seed": seed,
            "actual_parameters": params,
            "data_hash": data_hash,
            "config_hash": config_hash,
            "source_hashes": config["source_hashes"],
            "training_samples": len(train),
            "test_samples": len(test),
            "fit_seconds": float(fit_seconds),
            "wall_seconds": float(wall_seconds),
            "status": "complete",
            "error": "",
            **scores,
        }
        tmp_npz = cpath.with_suffix(".npz.tmp")
        with open(tmp_npz, "wb") as f:
            np.savez_compressed(
                f,
                input_time=test.input_time.astype("int64").to_numpy(),
                target_time=test.target_time.astype("int64").to_numpy(),
                actual=actual,
                prediction=prediction,
                error=error,
            )
        tmp_npz.replace(cpath.with_suffix(".npz"))
        atomic_json(record, cpath)
        append_run_record(record)
        return record, True
    except Exception as exc:
        record = {
            "key": key,
            "experiment": "S7",
            "category": category,
            "group": group,
            "model": model,
            "horizon": horizon,
            "seed": seed,
            "actual_parameters": params,
            "data_hash": data_hash,
            "config_hash": config_hash,
            "training_samples": len(train),
            "test_samples": len(test),
            "fit_seconds": 0.0,
            "wall_seconds": float(time.perf_counter() - wall_started),
            "status": "failed",
            "error": repr(exc),
        }
        atomic_json(record, cpath)
        append_run_record(record)
        log(f"FAILED {group}/{model}/{horizon}/seed{seed}: {exc}")
        return record, True


def append_run_record(record):
    path = OUT / "repeated_metrics.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    row = {key: record.get(key) for key in [
        "key", "category", "group", "model", "horizon", "seed",
        "training_samples", "test_samples", "MAE", "RMSE", "Max_Error",
        "Bias", "fit_seconds", "wall_seconds", "status", "error",
        "data_hash", "config_hash",
    ]}
    row["actual_parameters_json"] = json.dumps(record.get("actual_parameters", {}), sort_keys=True)
    merged = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    if "key" in merged:
        merged = merged.drop_duplicates("key", keep="last")
    atomic_csv(merged, path)


def load_prepared():
    if not (OUT / "experiment_manifest.json").exists():
        raise FileNotFoundError("Run --phase prepare first")
    config = json.loads((OUT / "experiment_manifest.json").read_text())
    selected = pd.read_csv(SELECTED)
    selected = selected[
        selected.stage.eq("s6-a")
        & selected.source.eq("Lavoisier")
        & selected.feature_count.eq(3)
        & selected.status.eq("selected")
    ].copy()
    original = read_original()
    extended, sep_start, nov_start, dec_start = prepare_monthly_extended()
    datasets = {}
    for horizon in HORIZONS:
        train_a, test = build_horizon(original, horizon, "A", test_frame=extended)
        train_b, _test_b = build_horizon(
            extended, horizon, "B", sep_start, nov_start.tz_convert("UTC"), dec_start.tz_convert("UTC")
        )
        datasets[(horizon, "A")] = train_a
        datasets[(horizon, "B")] = train_b
        datasets[(horizon, "test")] = test
    return selected, datasets, config


def run_pilot():
    if not (OUT / "experiment_manifest.json").exists():
        prepare_config_and_data()
    selected, datasets, config = load_prepared()
    completed = 0
    expected = 96
    started = time.perf_counter()
    for group in ("A", "B"):
        for horizon in HORIZONS:
            for model in MODELS:
                record, _new = run_job(
                    selected, datasets, config, horizon, group, model, 0, "seed0_pilot"
                )
                if record.get("status") == "complete":
                    completed += 1
                log(
                    f"PILOT progress {completed}/{expected} "
                    f"{group}/{model}/{horizon} status={record.get('status')} "
                    f"elapsed={time.perf_counter()-started:.1f}s"
                )
    frame = pd.read_csv(OUT / "repeated_metrics.csv")
    pilot = frame[frame.category.eq("seed0_pilot")].copy()
    pilot.to_csv(OUT / "pilot_seed0_metrics.csv", index=False)
    times = pilot[["group", "model", "horizon", "fit_seconds", "wall_seconds",
                   "status", "MAE", "RMSE"]].copy()
    times.rename(columns={"horizon": "horizon_min"}).to_csv(
        OUT / "training_times.csv", index=False
    )

    pilot_started = time.perf_counter() - started
    stochastic_times = pilot[
        pilot.model.isin(STOCHASTIC) & pilot.status.eq("complete")
    ].groupby(["group", "model", "horizon"], as_index=False).fit_seconds.sum()
    estimate_seconds = 0.0
    per_job = {}
    for row in stochastic_times.itertuples(index=False):
        per_job[(row.group, row.model, int(row.horizon))] = float(row.fit_seconds)
        estimate_seconds += 100.0 * float(row.fit_seconds)
    estimate_seconds += sum(
        pilot.loc[pilot.model.isin(DETERMINISTIC) & pilot.status.eq("complete"), "fit_seconds"]
    )
    estimate_seconds += sum(
        pilot.loc[pilot.model.eq("Persistence") & pilot.status.eq("complete"), "fit_seconds"]
    )
    atomic_json({
        "pilot_elapsed_seconds": pilot_started,
        "pilot_completed": int((pilot.status == "complete").sum()),
        "pilot_expected": expected,
        "estimated_all_100_fit_seconds": estimate_seconds,
        "estimated_all_100_hours": estimate_seconds / 3600,
        "estimation_basis": "100 fit-time copies per stochastic group/model/horizon, plus 32 deterministic fits",
        "stochastic_job_fit_times": {
            f"{g}/{m}/{h}": t for (g, m, h), t in per_job.items()
        },
    }, OUT / "runtime_estimate.json")
    log(f"Pilot complete: {completed}/{expected}; estimated 100-repeat fit runtime {estimate_seconds/3600:.2f} hours")
    return pilot


def run_full(repeats, resume):
    if not (OUT / "experiment_manifest.json").exists():
        prepare_config_and_data()
    selected, datasets, config = load_prepared()
    expected_stochastic = 2 * len(HORIZONS) * len(STOCHASTIC) * repeats
    expected_deterministic = 2 * len(HORIZONS) * len(DETERMINISTIC)
    expected_persistence = 2 * len(HORIZONS)
    expected = expected_stochastic + expected_deterministic + expected_persistence
    started = time.perf_counter()

    for group in ("A", "B"):
        for horizon in HORIZONS:
            for model in MODELS:
                if model == "Persistence":
                    seeds = [0]
                elif model in STOCHASTIC:
                    seeds = list(range(repeats))
                else:
                    seeds = [0]
                for seed in seeds:
                    record, _new = run_job(
                        selected, datasets, config, horizon, group, model, seed,
                        f"repeat_{seed}" if model in STOCHASTIC else "deterministic"
                        if model in DETERMINISTIC else "persistence"
                    )
                    if (record.get("status") == "failed"):
                        log(f"Run failed: {group}/{model}/{horizon}/seed{seed}")
                    frame = pd.read_csv(OUT / "repeated_metrics.csv")
                    complete = int(frame.status.eq("complete").sum()) if "status" in frame else 0
                    elapsed = time.perf_counter() - started
                    remaining = max(expected - complete, 0)
                    rate = elapsed / max(complete, 1)
                    log(
                        f"progress completed={complete} expected={expected} "
                        f"elapsed={elapsed:.1f}s estimated_remaining={remaining*rate:.1f}s "
                        f"last={group}/{model}/{horizon}/seed{seed}"
                    )
    if not resume:
        log("Full run completed without resume mode")


def summarize():
    if not (OUT / "experiment_manifest.json").exists():
        raise FileNotFoundError("Run --phase prepare first")
    selected, datasets, config = load_prepared()
    metrics_path = OUT / "repeated_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("No repeated metrics found")
    frame = pd.read_csv(metrics_path)

    summary_rows = []
    paired_rows = []
    for (group, model, horizon), g in frame[
        frame.status.eq("complete")
    ].groupby(["group", "model", "horizon"], sort=True):
        for metric in ("MAE", "RMSE", "Max_Error", "Bias"):
            values = g[metric].dropna().to_numpy(dtype=np.float64)
            n = len(values)
            if n:
                mean = values.mean()
                sd = values.std(ddof=1) if n > 1 else 0.0
                median = np.median(values)
                if n > 1:
                    ci95 = 1.96 * sd / np.sqrt(n)
                else:
                    ci95 = 0.0
                summary_rows.append({
                    "group": group, "model": model, "horizon_min": horizon,
                    "metric": metric, "n": n, "mean": mean, "sample_sd": sd,
                    "median": median, "ci95": ci95,
                })
    for (model, horizon), g in frame[
        frame.status.eq("complete")
    ].groupby(["model", "horizon"], sort=True):
        a = g[g.group.eq("A")][["seed", "MAE", "RMSE"]].rename(
            columns={"MAE": "A_MAE", "RMSE": "A_RMSE"}
        )
        b = g[g.group.eq("B")][["seed", "MAE", "RMSE"]].rename(
            columns={"MAE": "B_MAE", "RMSE": "B_RMSE"}
        )
        paired = a.merge(b, on="seed", how="inner")
        if paired.empty:
            continue
        diff = paired.B_MAE - paired.A_MAE
        n = len(diff)
        improvement = (
            100 * (paired.A_MAE - paired.B_MAE) / paired.A_MAE.replace(0, np.nan)
        )
        paired_rows.append({
            "model": model, "horizon_min": horizon,
            "n": n,
            "paired_MAE_diff_mean_B_minus_A": float(diff.mean()),
            "paired_MAE_diff_median": float(np.median(diff)),
            "paired_MAE_diff_sd": float(diff.std(ddof=1)) if n > 1 else 0.0,
            "paired_improvement_pct_mean": float(improvement.mean()),
            "A_MAE_mean": float(paired.A_MAE.mean()),
            "B_MAE_mean": float(paired.B_MAE.mean()),
        })
    atomic_csv(pd.DataFrame(summary_rows), OUT / "statistical_summary.csv")
    atomic_csv(pd.DataFrame(paired_rows), OUT / "paired_comparison.csv")

    rapid_rows = []
    for checkpoint in sorted(CHECKPOINTS.glob("*.json")):
        record = json.loads(checkpoint.read_text())
        if record.get("status") != "complete":
            continue
        npz = np.load(checkpoint.with_suffix(".npz"))
        actual = npz["actual"]
        prediction = npz["prediction"]
        input_time = npz["input_time"]
        # The checkpoint stores no current-temperature array; reconstruct from test evidence.
        horizon = int(record["horizon"])
        group = record["group"]
        test = datasets[(horizon, "test")]
        if len(test) == len(actual):
            current = test.server_temp.to_numpy(dtype=np.float64)
        else:
            npz.close()
            continue
        change = actual - current
        category = np.select(
            [change <= -1.0, change >= 1.0,
             (change >= 0.5) & (change < 1.0),
             (change <= -0.5) & (change > -1.0)],
            ["rapid_fall", "rapid_rise", "moderate", "moderate"],
            default="stable",
        )
        error = np.abs(prediction - actual)
        for cat in ("stable", "moderate", "rapid_rise", "rapid_fall"):
            mask = category == cat
            if mask.any():
                rapid_rows.append({
                    "group": group, "model": record["model"],
                    "horizon_min": horizon, "seed": record["seed"],
                    "category": cat, "count": int(mask.sum()),
                    "MAE": float(error[mask].mean()),
                })
        npz.close()
    rapid = pd.DataFrame(rapid_rows)
    atomic_csv(rapid, OUT / "rapid_change_metrics.csv")

    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    complete = frame[frame.status.eq("complete")]
    try:
        mae = complete.pivot_table(
            index=["model", "horizon"], columns="group", values="MAE", aggfunc="mean"
        ).reset_index()
        plt.figure(figsize=(12, 6))
        x = np.arange(len(mae))
        width = 0.38
        plt.bar(x - width/2, mae["A"] if "A" in mae else 0, width, label="A original")
        plt.bar(x + width/2, mae["B"] if "B" in mae else 0, width, label="B extended")
        plt.xticks(x, [f"{r.model}\n{r.horizon}m" for r in mae.itertuples()], rotation=60, ha="right")
        plt.ylabel("Mean MAE (degrees C)")
        plt.xlabel("Model and horizon")
        plt.title("S7 MAE by model, horizon, and training group")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures / "s7_mae_by_model_horizon.png", dpi=180)
        plt.close()

        if not mae.empty:
            plt.figure(figsize=(12, 6))
            diff = mae["B"].sub(mae["A"]) if {"A", "B"}.issubset(mae.columns) else pd.Series()
            plt.bar(range(len(diff)), diff)
            plt.xticks(range(len(diff)), [f"{r.model}\n{r.horizon}m" for r in mae.itertuples()],
                       rotation=60, ha="right")
            plt.axhline(0, color="black", linewidth=1)
            plt.ylabel("B minus A MAE (degrees C)")
            plt.xlabel("Model and horizon")
            plt.title("S7 paired aggregate differences")
            plt.tight_layout()
            plt.savefig(figures / "s7_paired_mae_differences.png", dpi=180)
            plt.close()

        stochastic = complete[complete.model.isin(STOCHASTIC)]
        if not stochastic.empty:
            plt.figure(figsize=(14, 7))
            labels = []
            values = []
            for key, g in stochastic.groupby(["model", "horizon"], sort=True):
                labels.append(f"{key[0]}-{key[1]}m")
                values.append(g.MAE.to_numpy())
            plt.boxplot(values, tick_labels=labels, showmeans=True)
            plt.xticks(rotation=60, ha="right")
            plt.ylabel("MAE (degrees C)")
            plt.xlabel("Model and horizon")
            plt.title("S7 stochastic seed MAE distribution")
            plt.tight_layout()
            plt.savefig(figures / "s7_stochastic_mae_boxplots.png", dpi=180)
            plt.close()

        if not rapid.empty:
            agg = rapid.groupby(["group", "model", "horizon_min", "category"], as_index=False).MAE.mean()
            plt.figure(figsize=(12, 6))
            rise = agg[agg.category.eq("rapid_rise")]
            fall = agg[agg.category.eq("rapid_fall")]
            keys = sorted(set(rise[["model", "horizon_min"]].itertuples(index=False, name=None)))
            rise_map = {(r.model, r.horizon_min): r.MAE for r in rise.itertuples()}
            fall_map = {(r.model, r.horizon_min): r.MAE for r in fall.itertuples()}
            x = np.arange(len(keys))
            plt.bar(x - 0.2,
                    [rise_map.get(k, np.nan) for k in keys], 0.4, label="rapid rise")
            plt.bar(x + 0.2,
                    [fall_map.get(k, np.nan) for k in keys], 0.4, label="rapid fall")
            plt.xticks(x, [f"{k[0]}-{k[1]}m" for k in keys], rotation=60, ha="right")
            plt.ylabel("Subgroup MAE (degrees C)")
            plt.xlabel("Model and horizon")
            plt.title("S7 rapid temperature change retrospective subgroups")
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures / "s7_rapid_change_comparison.png", dpi=180)
            plt.close()
    except Exception as exc:
        log(f"Figure generation issue: {repr(exc)}")

    complete_count = int(frame.status.eq("complete").sum())
    failed_count = int(frame.status.eq("failed").sum())
    md = [
        "# S7 Validation Report",
        "",
        "November 2026 is a later held-out test period for model fitting; it is retrospective and was previously viewed descriptively.",
        "",
        f"- Completed run records: {complete_count}",
        f"- Failed run records: {failed_count}",
        f"- Unique successful checkpoints: {frame[frame.status.eq('complete')].key.nunique()}",
        f"- Selected S6 3F configurations: {len(selected)}",
        f"- Identical test timestamps: verified by preparation",
        f"- Training/test target overlap: none",
        "",
        "No population/new-server uncertainty claim is made; stochastic CIs describe seed-level training randomness conditional on fixed data.",
    ]
    (OUT / "validation_report.md").write_text("\n".join(md) + "\n")
    pilot = frame[frame.category.str.contains("pilot", na=False)].copy()
    report = [
        "# S7 — Extended Dataset Evaluation (Seed 0 Pilot)",
        "",
        "## Status",
        f"- Seed 0 pilot: {int(pilot.status.eq('complete').sum())}/96 completed, "
        f"{int(pilot.status.eq('failed').sum())} failed.",
        "- Remaining seeds 1–99 were not started.",
        "- This is pilot-only evidence, not Repeat 100 results.",
        "",
        "## Dataset and periods",
        "- Three common features: `server_temp`, `cpu_usage`, `power`.",
        "- Group A training is the existing October 5–12 Lavoisier chronological outer subset; "
        "target cutoff 2026-10-10 14:30 Asia/Taipei.",
        "- Group B training is September 1 through November 1 exclusive; observed data begins "
        "2026-09-21 15:10 Asia/Taipei due source coverage.",
        "- Test is November 1 inclusive through December 1 exclusive, 2026; exact timestamps "
        "and targets are shared by A and B.",
        "",
        "## Selected hyperparameters",
        "",
        "The 44 selected configurations are stored in `experiment_manifest.csv`.",
        "",
        "## Pilot checkpoint",
        "- Pilot metrics: `pilot_seed0_metrics.csv`.",
        "- Per-model timings: `training_times.csv`.",
        "- Runtime estimate: `runtime_estimate.json`.",
        "",
    ]
    (OUT / "S7_Final_Results.md").write_text("\n".join(report) + "\n")
    log(f"Summarize complete: {complete_count} completed, {failed_count} failed")


def summarize_repeat100():
    """Corrected post-processing for the existing completed Repeat 100 results."""
    if not (OUT / "experiment_manifest.json").exists():
        raise FileNotFoundError("Run --phase prepare first")
    selected, datasets, config = load_prepared()
    frame = pd.read_csv(OUT / "repeated_metrics.csv")
    complete = frame[frame.status.eq("complete")].copy()
    failed = frame[frame.status.eq("failed")].copy()
    verification = {}

    verification["complete_records"] = int(len(complete))
    verification["failed_records"] = int(len(failed))
    verification["unique_successful_keys"] = int(complete.key.nunique())
    verification["duplicate_successful_keys"] = int(complete.key.duplicated().sum())

    coverage_rows = []
    seed_issues = []
    for group in ("A", "B"):
        for model in MODELS:
            for horizon in HORIZONS:
                g = complete[
                    complete.group.eq(group)
                    & complete.model.eq(model)
                    & complete.horizon.eq(horizon)
                ]
                seeds = sorted(g.seed.dropna().astype(int).unique().tolist())
                if model in STOCHASTIC:
                    exact = len(g) == 100 and seeds == list(range(100)) and g.seed.duplicated().sum() == 0
                else:
                    exact = len(g) == 1 and seeds == [0]
                if not exact:
                    seed_issues.append(f"{group}/{model}/{horizon}")
                coverage_rows.append({
                    "group": group, "model": model, "horizon_min": horizon,
                    "completed_runs": len(g), "unique_seeds": len(seeds),
                    "seed_exact": exact,
                })
    coverage = pd.DataFrame(coverage_rows)
    verification["experiment_groups"] = int(len(coverage))
    verification["exact_experiment_groups"] = int(coverage.seed_exact.sum())
    verification["all_96_groups_exact"] = bool(len(coverage) == 96 and coverage.seed_exact.all())
    verification["seed_issues"] = seed_issues
    atomic_csv(coverage, OUT / "experiment_group_coverage.csv")

    hyperparam_rows = []
    hyperparam_issues = []
    for horizon in HORIZONS:
        for model in MODELS:
            if model == "Persistence":
                continue
            a = complete[
                complete.group.eq("A") & complete.model.eq(model) & complete.horizon.eq(horizon)
            ]
            b = complete[
                complete.group.eq("B") & complete.model.eq(model) & complete.horizon.eq(horizon)
            ]
            pa = sorted(a.actual_parameters_json.dropna().unique().tolist()) if not a.empty else []
            pb = sorted(b.actual_parameters_json.dropna().unique().tolist()) if not b.empty else []
            identical = len(pa) == 1 and pa == pb
            srow = selected[
                (selected.model == model) & (selected.horizon_min == horizon)
            ]
            matches_s6 = (
                len(pa) == 1
                and not srow.empty
                and json.loads(pa[0]) == json.loads(srow.iloc[0].selected_parameters_json)
            )
            if not identical:
                hyperparam_issues.append(f"{model}/{horizon}: A/B mismatch")
            if not matches_s6:
                hyperparam_issues.append(f"{model}/{horizon}: differs from S6")
            hyperparam_rows.append({
                "horizon_min": horizon, "model": model,
                "A_B_identical": identical, "matches_S6": matches_s6,
                "parameters_json": pa[0] if len(pa) == 1 else "",
            })
    verification["selected_hyperparameters_match"] = not hyperparam_issues
    verification["hyperparameter_issues"] = hyperparam_issues
    atomic_csv(pd.DataFrame(hyperparam_rows), OUT / "hyperparameter_verification.csv")

    checkpoint_issues = []
    json_count = 0
    npz_count = 0
    timestamp_mismatches = 0
    metric_mismatches = 0
    for checkpoint in sorted(CHECKPOINTS.glob("*.json")):
        json_count += 1
        record = json.loads(checkpoint.read_text())
        npz_path = checkpoint.with_suffix(".npz")
        if record.get("status") != "complete":
            continue
        if not npz_path.exists():
            checkpoint_issues.append(f"{checkpoint.name}: missing NPZ")
            continue
        npz_count += 1
        try:
            with np.load(npz_path) as npz:
                actual = npz["actual"]
                prediction = npz["prediction"]
                input_time = npz["input_time"]
                target_time = npz["target_time"]
            horizon = int(record["horizon"])
            test = datasets[(horizon, "test")]
            if not (
                np.array_equal(input_time, test.input_time.astype("int64").to_numpy())
                and np.array_equal(target_time, test.target_time.astype("int64").to_numpy())
            ):
                timestamp_mismatches += 1
                checkpoint_issues.append(f"{checkpoint.name}: timestamps differ")
            recomputed = metrics(actual, prediction)
            for name in ("MAE", "RMSE", "Max_Error", "Bias"):
                if abs(float(record[name]) - recomputed[name]) > 1e-8:
                    metric_mismatches += 1
                    checkpoint_issues.append(f"{checkpoint.name}: {name} mismatch")
        except Exception as exc:
            checkpoint_issues.append(f"{checkpoint.name}: {repr(exc)}")
    verification["checkpoint_json_count"] = json_count
    verification["checkpoint_npz_count"] = npz_count
    verification["checkpoint_timestamp_mismatches"] = timestamp_mismatches
    verification["checkpoint_metric_mismatches"] = metric_mismatches
    verification["checkpoint_issues"] = checkpoint_issues

    try:
        from scipy.stats import t as student_t
    except Exception:
        student_t = None

    summary_rows = []
    for (group, model, horizon), g in complete.groupby(
        ["group", "model", "horizon"], sort=True
    ):
        n = len(g)
        stochastic = model in STOCHASTIC
        for metric in ("MAE", "RMSE", "Max_Error", "Bias"):
            values = g[metric].to_numpy(dtype=np.float64)
            mean = float(values.mean())
            median = float(np.median(values))
            if stochastic and n > 1:
                sd = float(values.std(ddof=1))
                if student_t is not None:
                    half_width = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n))
                else:
                    half_width = float(1.96 * sd / np.sqrt(n))
                ci_text = f"{mean-half_width:.6f} to {mean+half_width:.6f}"
                sd_out, ci_out = sd, ci_text
            else:
                sd_out, ci_out = "N/A", "N/A"
            summary_rows.append({
                "scope": "per_horizon", "group": group, "model": model,
                "horizon_min": horizon, "metric": metric, "n": n,
                "mean": mean, "sample_sd": sd_out, "median": median,
                "approx_95pct_CI": ci_out,
            })

    equal_seed_rows = []
    for (group, model, seed), g in complete.groupby(
        ["group", "model", "seed"], sort=True
    ):
        if set(g.horizon) != set(HORIZONS):
            continue
        equal_seed_rows.append({
            "group": group, "model": model, "seed": int(seed),
            "MAE": float(g.set_index("horizon").reindex(HORIZONS).MAE.mean()),
            "RMSE": float(g.set_index("horizon").reindex(HORIZONS).RMSE.mean()),
        })
    equal_seed = pd.DataFrame(equal_seed_rows)

    equal_rows = []
    for (group, model), g in equal_seed.groupby(["group", "model"], sort=True):
        n = len(g)
        stochastic = model in STOCHASTIC
        for metric in ("MAE", "RMSE"):
            values = g[metric].to_numpy(dtype=np.float64)
            mean = float(values.mean())
            median = float(np.median(values))
            if stochastic and n > 1:
                sd = float(values.std(ddof=1))
                half_width = (
                    float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n))
                    if student_t is not None else float(1.96 * sd / np.sqrt(n))
                )
                ci_text = f"{mean-half_width:.6f} to {mean+half_width:.6f}"
                sd_out, ci_out = sd, ci_text
            else:
                sd_out, ci_out = "N/A", "N/A"
            summary_rows.append({
                "scope": "equal_horizon_mean", "group": group, "model": model,
                "horizon_min": "all", "metric": metric, "n": n,
                "mean": mean, "sample_sd": sd_out, "median": median,
                "approx_95pct_CI": ci_out,
            })
            equal_rows.append({
                "group": group, "model": model, "metric": metric,
                "n": n, "mean": mean, "sample_sd": sd_out,
                "median": median, "approx_95pct_CI": ci_out,
            })
    atomic_csv(pd.DataFrame(summary_rows), OUT / "statistical_summary.csv")
    equal_table = pd.DataFrame(equal_rows)
    atomic_csv(equal_table, OUT / "equal_horizon_mean_metrics.csv")

    paired_rows = []
    for model in MODELS:
        for horizon in HORIZONS:
            a = complete[
                (complete.group == "A") & (complete.model == model)
                & (complete.horizon == horizon)
            ][["seed", "MAE", "RMSE"]].rename(columns={"MAE": "A_MAE", "RMSE": "A_RMSE"})
            b = complete[
                (complete.group == "B") & (complete.model == model)
                & (complete.horizon == horizon)
            ][["seed", "MAE", "RMSE"]].rename(columns={"MAE": "B_MAE", "RMSE": "B_RMSE"})
            paired = a.merge(b, on="seed", how="inner")
            if not paired.empty:
                diff_mae = paired.B_MAE - paired.A_MAE
                diff_rmse = paired.B_RMSE - paired.A_RMSE
                n = len(diff_mae)
                stochastic = model in STOCHASTIC
                if stochastic and n > 1:
                    sd_mae = float(diff_mae.std(ddof=1))
                    sd_rmse = float(diff_rmse.std(ddof=1))
                    hw_mae = float(student_t.ppf(0.975, n - 1) * sd_mae / np.sqrt(n)) if student_t is not None else float(1.96 * sd_mae / np.sqrt(n))
                    hw_rmse = float(student_t.ppf(0.975, n - 1) * sd_rmse / np.sqrt(n)) if student_t is not None else float(1.96 * sd_rmse / np.sqrt(n))
                    ci_mae, ci_rmse = f"{diff_mae.mean()-hw_mae:.6f} to {diff_mae.mean()+hw_mae:.6f}", f"{diff_rmse.mean()-hw_rmse:.6f} to {diff_rmse.mean()+hw_rmse:.6f}"
                else:
                    sd_mae = sd_rmse = "N/A"
                    ci_mae = ci_rmse = "N/A"
                improvement = (
                    100 * (paired.A_MAE - paired.B_MAE) / paired.A_MAE.replace(0, np.nan)
                )
                paired_rows.append({
                    "scope": "per_horizon", "model": model, "horizon_min": horizon,
                    "n": n, "A_MAE_mean": float(paired.A_MAE.mean()),
                    "B_MAE_mean": float(paired.B_MAE.mean()),
                    "MAE_diff_mean_B_minus_A": float(diff_mae.mean()),
                    "MAE_diff_sample_sd": sd_mae,
                    "MAE_diff_95pct_CI": ci_mae,
                    "A_RMSE_mean": float(paired.A_RMSE.mean()),
                    "B_RMSE_mean": float(paired.B_RMSE.mean()),
                    "RMSE_diff_mean_B_minus_A": float(diff_rmse.mean()),
                    "RMSE_diff_sample_sd": sd_rmse,
                    "RMSE_diff_95pct_CI": ci_rmse,
                    "improvement_pct_mean_B_vs_A": float(improvement.mean()),
                })

    for model in MODELS:
        a = equal_seed[(equal_seed.group == "A") & (equal_seed.model == model)]
        b = equal_seed[(equal_seed.group == "B") & (equal_seed.model == model)]
        paired = a.merge(b, on=["model", "seed"], suffixes=("_A", "_B"))
        if paired.empty:
            continue
        diff_mae = paired.MAE_B - paired.MAE_A
        diff_rmse = paired.RMSE_B - paired.RMSE_A
        n = len(diff_mae)
        stochastic = model in STOCHASTIC
        if stochastic and n > 1:
            sd_mae = float(diff_mae.std(ddof=1))
            sd_rmse = float(diff_rmse.std(ddof=1))
            hw_mae = float(student_t.ppf(0.975, n - 1) * sd_mae / np.sqrt(n)) if student_t is not None else float(1.96 * sd_mae / np.sqrt(n))
            hw_rmse = float(student_t.ppf(0.975, n - 1) * sd_rmse / np.sqrt(n)) if student_t is not None else float(1.96 * sd_rmse / np.sqrt(n))
            ci_mae = f"{diff_mae.mean()-hw_mae:.6f} to {diff_mae.mean()+hw_mae:.6f}"
            ci_rmse = f"{diff_rmse.mean()-hw_rmse:.6f} to {diff_rmse.mean()+hw_rmse:.6f}"
        else:
            sd_mae = sd_rmse = "N/A"
            ci_mae = ci_rmse = "N/A"
        improvement = 100 * (paired.MAE_A - paired.MAE_B) / paired.MAE_A.replace(0, np.nan)
        paired_rows.append({
            "scope": "equal_horizon_mean", "model": model, "horizon_min": "all",
            "n": n, "A_MAE_mean": float(paired.MAE_A.mean()),
            "B_MAE_mean": float(paired.MAE_B.mean()),
            "MAE_diff_mean_B_minus_A": float(diff_mae.mean()),
            "MAE_diff_sample_sd": sd_mae,
            "MAE_diff_95pct_CI": ci_mae,
            "A_RMSE_mean": float(paired.RMSE_A.mean()),
            "B_RMSE_mean": float(paired.RMSE_B.mean()),
            "RMSE_diff_mean_B_minus_A": float(diff_rmse.mean()),
            "RMSE_diff_sample_sd": sd_rmse,
            "RMSE_diff_95pct_CI": ci_rmse,
            "improvement_pct_mean_B_vs_A": float(improvement.mean()),
        })
    atomic_csv(pd.DataFrame(paired_rows), OUT / "paired_comparison.csv")
    rapid_rows = []
    rapid_issues = []
    for checkpoint in sorted(CHECKPOINTS.glob("*.json")):
        record = json.loads(checkpoint.read_text())
        if record.get("status") != "complete":
            continue
        npz_path = checkpoint.with_suffix(".npz")
        if not npz_path.exists():
            rapid_issues.append(f"{checkpoint.name}: missing NPZ")
            continue
        horizon = int(record["horizon"])
        test = datasets[(horizon, "test")]
        try:
            with np.load(npz_path) as npz:
                actual = npz["actual"]
                prediction = npz["prediction"]
                input_time = npz["input_time"]
                target_time = npz["target_time"]
            if not (
                np.array_equal(input_time, test.input_time.astype("int64").to_numpy())
                and np.array_equal(target_time, test.target_time.astype("int64").to_numpy())
            ):
                rapid_issues.append(f"{checkpoint.name}: timestamp mismatch")
                continue
            change = actual - test.server_temp.to_numpy(dtype=np.float64)
            category = np.select(
                [
                    change >= 1.0,
                    change <= -1.0,
                    (change >= 0.5) & (change < 1.0),
                    (change <= -0.5) & (change > -1.0),
                ],
                ["rapid_rise", "rapid_fall", "moderate", "moderate"],
                default="stable",
            )
            abs_error = np.abs(prediction - actual)
            for cat in ("stable", "moderate", "rapid_rise", "rapid_fall"):
                mask = category == cat
                if mask.any():
                    rapid_rows.append({
                        "group": record["group"], "model": record["model"],
                        "horizon_min": horizon, "seed": int(record["seed"]),
                        "category": cat, "count": int(mask.sum()),
                        "MAE": float(abs_error[mask].mean()),
                    })
        except Exception as exc:
            rapid_issues.append(f"{checkpoint.name}: {repr(exc)}")
    rapid = pd.DataFrame(rapid_rows)
    atomic_csv(rapid, OUT / "rapid_change_metrics.csv")

    training_rows = []
    for (group, model, horizon), g in complete.groupby(
        ["group", "model", "horizon"], sort=True
    ):
        for timing in ("fit_seconds", "wall_seconds"):
            values = g[timing].to_numpy(dtype=np.float64)
            n = len(values)
            if n > 1:
                sd = float(values.std(ddof=1))
                median = float(np.median(values))
                mean = float(values.mean())
                half_width = float(1.96 * sd / np.sqrt(n))
                ci = f"{mean-half_width:.6f} to {mean+half_width:.6f}"
            else:
                mean = float(values.mean())
                sd = median = "N/A"
                ci = "N/A"
            training_rows.append({
                "scope": "per_horizon", "group": group, "model": model,
                "horizon_min": horizon, "timing": timing, "n": n,
                "mean_seconds": mean, "sample_sd_seconds": sd,
                "median_seconds": median, "approx_95pct_CI_seconds": ci,
            })
    training_summary = pd.DataFrame(training_rows)
    atomic_csv(training_summary, OUT / "training_time_summary.csv")
    training_times = complete[
        ["group", "model", "horizon", "seed", "fit_seconds", "wall_seconds", "status"]
    ].rename(columns={"horizon": "horizon_min"})
    atomic_csv(training_times, OUT / "training_times.csv")

    persistence = equal_table[
        (equal_table.model == "Persistence") & (equal_table.metric == "MAE")
    ].set_index("group").mean(numeric_only=True)["mean"] if not equal_table.empty else np.nan
    persistence_comparison_rows = []
    for group in ("A", "B"):
        pers_row = equal_table[
            (equal_table.group == group)
            & (equal_table.model == "Persistence")
            & (equal_table.metric == "MAE")
        ]
        pers_mae = float(pers_row["mean"].iloc[0]) if not pers_row.empty else np.nan
        for model in MODELS:
            if model == "Persistence":
                continue
            row = equal_table[
                (equal_table.group == group)
                & (equal_table.model == model)
                & (equal_table.metric == "MAE")
            ]
            if not row.empty:
                mae = float(row["mean"].iloc[0])
                persistence_comparison_rows.append({
                    "group": group, "model": model,
                    "equal_horizon_mean_MAE": mae,
                    "Persistence_MAE": pers_mae,
                    "MAE_vs_Persistence_difference": mae - pers_mae,
                    "MAE_improvement_vs_Persistence_pct": (
                        100 * (pers_mae - mae) / pers_mae if pers_mae != 0 else np.nan
                    ),
                })
    atomic_csv(
        pd.DataFrame(persistence_comparison_rows),
        OUT / "persistence_comparison.csv",
    )

    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for metric in ("MAE", "RMSE"):
        table = equal_table[equal_table.metric == metric]
        pivot = table.pivot(index="model", columns="group", values="mean").reindex(MODELS)
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(pivot))
        ax.bar(x - 0.2, pivot["A"], 0.38, label="Group A original")
        ax.bar(x + 0.2, pivot["B"], 0.38, label="Group B extended")
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=45, ha="right")
        ax.set_ylabel(f"Equal-weight mean {metric} (degrees C)")
        ax.set_xlabel("Model")
        ax.set_title(f"S7 Repeat 100: equal-weight mean {metric} across horizons")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f"s7_equal_weight_{metric.lower()}.png", dpi=180)
        plt.close(fig)

    for group in ("A", "B"):
        stochastic = complete[
            complete.group.eq(group) & complete.model.isin(STOCHASTIC)
        ]
        if stochastic.empty:
            continue
        labels, values = [], []
        for (model, horizon), g in stochastic.groupby(["model", "horizon"], sort=True):
            labels.append(f"{model}-{horizon}m")
            values.append(g.MAE.to_numpy(dtype=np.float64))
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.boxplot(values, tick_labels=labels, showmeans=True)
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=60, ha="right")
        ax.set_ylabel("Seed-level MAE (degrees C)")
        ax.set_xlabel("Stochastic model and horizon")
        ax.set_title(f"S7 Repeat 100: Group {group} stochastic MAE distributions")
        fig.tight_layout()
        fig.savefig(figures / f"s7_group_{group.lower()}_stochastic_mae_boxplots.png", dpi=180)
        plt.close(fig)

    if not rapid.empty:
        for group in ("A", "B"):
            agg = rapid[rapid.group == group].groupby(
                ["model", "horizon_min", "category"], as_index=False
            ).MAE.mean()
            fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
            for ax, cat in zip(axes, ("rapid_rise", "rapid_fall")):
                sub = agg[agg.category == cat]
                pivot = sub.pivot(index="model", columns="horizon_min", values="MAE")
                pivot = pivot.reindex(MODELS)
                pivot.plot(kind="bar", ax=ax)
                ax.set_title(f"Group {group}: {cat.replace('_', ' ').title()} (n from checkpoint)")
                ax.set_xlabel("Model")
                ax.set_ylabel("Subgroup MAE (degrees C)")
                ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(figures / f"s7_group_{group.lower()}_rapid_change.png", dpi=180)
            plt.close(fig)

    paired = pd.DataFrame(paired_rows)
    equal_paired = paired[paired.scope == "equal_horizon_mean"]
    if not equal_paired.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(equal_paired))
        ax.bar(x, equal_paired.MAE_diff_mean_B_minus_A)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(equal_paired.model, rotation=45, ha="right")
        ax.set_ylabel("B minus A equal-horizon mean MAE (degrees C)")
        ax.set_xlabel("Model")
        ax.set_title("S7 Repeat 100: paired Group B minus Group A MAE")
        fig.tight_layout()
        fig.savefig(figures / "s7_paired_equal_horizon_mae.png", dpi=180)
        plt.close(fig)

    # Validation report
    validation_lines = [
        "# S7 Validation Report",
        "",
        "## Repeat 100 verification",
        f"- Completed records: {verification['complete_records']}",
        f"- Failed records: {verification['failed_records']}",
        f"- Unique successful keys: {verification['unique_successful_keys']}",
        f"- Duplicate successful keys: {verification['duplicate_successful_keys']}",
        f"- Exact experiment groups: {verification['exact_experiment_groups']}/96",
        f"- All 96 group/model/horizon seed coverage exact: {verification['all_96_groups_exact']}",
        f"- Seed issues: {seed_issues if seed_issues else 'none'}",
        f"- S6 hyperparameters identical between A and B and inherited: {verification['selected_hyperparameters_match']}",
        f"- Hyperparameter issues: {hyperparam_issues if hyperparam_issues else 'none'}",
        f"- Checkpoint JSON files: {verification['checkpoint_json_count']}",
        f"- Checkpoint NPZ files: {verification['checkpoint_npz_count']}",
        f"- Checkpoint timestamp mismatches: {verification['checkpoint_timestamp_mismatches']}",
        f"- Checkpoint metric mismatches: {verification['checkpoint_metric_mismatches']}",
        f"- Other checkpoint issues: {checkpoint_issues if checkpoint_issues else 'none'}",
        f"- Rapid-change timestamp issues: {rapid_issues if rapid_issues else 'none'}",
        "",
        "November 2026 is a later held-out test period for model fitting. Descriptive use of this period occurred before parameter selection; the S7 evaluation remains retrospective.",
        "",
        "Seed-level confidence intervals describe training randomness under fixed data and fixed hyperparameters. They do not describe population or new-server uncertainty.",
    ]
    (OUT / "validation_report.md").write_text("\n".join(validation_lines) + "\n")

    def md_table(columns, rows):
        return (
            "| " + " | ".join(columns) + " |\n"
            "| " + " | ".join(["---"] * len(columns)) + " |\n"
            + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
        )

    perf = equal_table[equal_table.metric == "MAE"].pivot(
        index="model", columns="group", values="mean"
    ).reindex(MODELS)
    perf_rmse = equal_table[equal_table.metric == "RMSE"].pivot(
        index="model", columns="group", values="mean"
    ).reindex(MODELS)
    perf_rows = []
    for model in MODELS:
        perf_rows.append([
            model,
            f"{perf.loc[model, 'A']:.4f}",
            f"{perf.loc[model, 'B']:.4f}",
            f"{perf_rmse.loc[model, 'A']:.4f}",
            f"{perf_rmse.loc[model, 'B']:.4f}",
        ])

    paired_equal = equal_paired.copy()
    paired_rows_md = []
    for r in paired_equal.itertuples(index=False):
        paired_rows_md.append([
            r.model, r.n,
            f"{r.MAE_diff_mean_B_minus_A:.4f}",
            str(r.MAE_diff_sample_sd) if isinstance(r.MAE_diff_sample_sd, str) else f"{r.MAE_diff_sample_sd:.4f}",
            r.MAE_diff_95pct_CI,
            f"{r.improvement_pct_mean_B_vs_A:.2f}",
        ])

    rapid_summary = []
    if not rapid.empty:
        rapid_summary = (
            rapid.groupby(["group", "model", "category"], as_index=False)
            .agg(count=("count", "sum"), MAE=("MAE", "mean"))
            .sort_values(["group", "model", "category"])
            .to_dict("records")
        )

    report = [
        "# S7 — Extended Dataset Evaluation: Repeat 100 Final Results",
        "",
        "## Research motivation",
        "S7 evaluates whether expanding the local Lavoisier training history improves CPU-temperature forecasting on the same November 2026 test period. The comparison keeps the same 10-, 20-, 30-, and 40-minute horizons, sequence length 1, three common features, and exact S6-validation-selected local configurations.",
        "",
        "## Dataset quality and sample counts",
        "- Common features: `server_temp`, `cpu_usage`, and `power`.",
        "- September source coverage begins 2026-09-21 because the local September file has no earlier usable complete bins.",
        "- November source: 4291 raw 10-minute bins; 2896 complete common-feature bins after required field completion.",
        "- Missing fan values do not exclude otherwise valid 3F rows.",
        "- November test is 2026-11-01 00:00 through 2026-12-01 00:00 Asia/Taipei, with targets through 23:50.",
        "",
        "### Training and test sample counts",
        "",
        md_table(
            ["Horizon", "Group A train", "Group B train", "Shared test"],
            [
                [horizon,
                 len(datasets[(horizon, "A")]),
                 len(datasets[(horizon, "B")]),
                 len(datasets[(horizon, "test")])]
                for horizon in HORIZONS
            ],
        ),
        "",
        "## Experimental design",
        "- Group A: original E10 chronological outer Lavoisier training subset, target cutoff 2026-10-10 14:30 Asia/Taipei.",
        "- Group B: September 1 inclusive through November 1 exclusive 2026, with actual observed coverage from 2026-09-21.",
        "- Shared test: exact November input timestamps and targets in both groups.",
        "- Deterministic and persistence protocol: one fit/evaluation per model/horizon/group.",
        "- Stochastic protocol: seeds 0–99, paired across groups.",
        "- No hyperparameter optimization was repeated; all 44 S6 selections were reused.",
        "",
        "## Repeat 100 methodology",
        f"- Completed records: {len(complete)}.",
        f"- Failed records: {len(failed)}.",
        f"- Experiment groups: {len(coverage)}/96 with exact seed coverage: {verification['all_96_groups_exact']}.",
        "- Statistical summaries use sample SD and Student-t approximate 95% confidence intervals.",
        "- Deterministic and Persistence SD and CI values are N/A.",
        "- Equal-horizon estimates first average the four horizons within each seed, then summarize across seeds.",
        "- Confidence intervals describe randomness conditional on fixed data and fixed hyperparameters.",
        "",
        "## Overall prediction performance",
        "",
        "### Equal-weight mean MAE and RMSE across four horizons",
        "",
        md_table(
            ["Model", "A MAE", "B MAE", "A RMSE", "B RMSE"],
            perf_rows,
        ),
        "",
        "![Equal-weight MAE](/home/yihsun/Temperature_Prediction_A5/results/s7_extended_dataset/figures/s7_equal_weight_mae.png)",
        "",
        "![Equal-weight RMSE](/home/yihsun/Temperature_Prediction_A5/results/s7_extended_dataset/figures/s7_equal_weight_rmse.png)",
        "",
        "## Paired statistical comparisons",
        "",
        md_table(
            ["Model", "n", "B-A MAE", "MAE SD", "MAE 95% CI", "Improvement %"],
            paired_rows_md,
        ),
        "",
        "B-A is negative when Group B improves MAE. Improvement is `(A-B)/A × 100`.",
        "",
        "![Paired MAE differences](/home/yihsun/Temperature_Prediction_A5/results/s7_extended_dataset/figures/s7_paired_equal_horizon_mae.png)",
        "",
        "## Persistence comparison",
        "",
        md_table(
            ["Group", "Model", "Equal-MAE", "Persistence MAE", "Difference", "Improvement %"],
            [
                [
                    r["group"], r["model"], f"{r['equal_horizon_mean_MAE']:.4f}",
                    f"{r['Persistence_MAE']:.4f}",
                    f"{r['MAE_vs_Persistence_difference']:.4f}",
                    f"{r['MAE_improvement_vs_Persistence_pct']:.2f}",
                ]
                for r in persistence_comparison_rows
            ],
        ),
        "",
        "## Rapid temperature change analysis",
        "- Stable: absolute target-current change <0.5 degrees C.",
        "- Moderate: 0.5 ≤ absolute change <1.0 degrees C.",
        "- Rapid rise: change ≥1.0 degrees C.",
        "- Rapid fall: change ≤-1.0 degrees C.",
        "- Categories are retrospective error-subgroup labels, not advance-warning labels.",
        f"- Rapid-change checkpoint timestamp issues: {verification['checkpoint_timestamp_mismatches']}.",
        "",
        "Separate Group A and Group B rapid-change figures:",
        "",
        "![Group A rapid change](/home/yihsun/Temperature_Prediction_A5/results/s7_extended_dataset/figures/s7_group_a_rapid_change.png)",
        "",
        "![Group B rapid change](/home/yihsun/Temperature_Prediction_A5/results/s7_extended_dataset/figures/s7_group_b_rapid_change.png)",
        "",
        "## Training cost",
        "- `fit_seconds` and `wall_seconds` were summarized directly from `repeated_metrics.csv`.",
        "- Per-horizon and group/model summaries are in `training_time_summary.csv`; all run timings are in `training_times.csv`.",
        "",
        "## Checkpoint and hyperparameter verification",
        f"- Checkpoint JSON/NPZ counts: {verification['checkpoint_json_count']}/{verification['checkpoint_npz_count']}.",
        f"- Recorded-metric mismatches: {verification['checkpoint_metric_mismatches']}.",
        f"- Hyperparameter issues: {hyperparam_issues if hyperparam_issues else 'none'}.",
        "- A and B use identical selected parameters for every model/horizon.",
        "",
        "## Findings",
        "- The final findings are based on existing completed Repeat 100 outputs; no model was retrained.",
        "- Results and paired differences are shown by group and horizon with equal-horizon summaries for overall comparison.",
        "",
        "## Limitations",
        "- November was previously viewed descriptively and remains retrospective; it is not a prospective independent server evaluation.",
        "- S7 demonstrates dataset-period effects, but does not establish a pure sample-size causal effect.",
        "- Seed-level intervals do not measure uncertainty from other servers or unseen workloads.",
        "- Natural workload measurements only; no controlled stress or energy-saving claims.",
        "",
        "## Output files",
        "- `statistical_summary.csv`",
        "- `paired_comparison.csv`",
        "- `equal_horizon_mean_metrics.csv`",
        "- `rapid_change_metrics.csv`",
        "- `training_times.csv`",
        "- `training_time_summary.csv`",
        "- `experiment_group_coverage.csv`",
        "- `hyperparameter_verification.csv`",
        "- `validation_report.md`",
    ]
    (OUT / "S7_Final_Results.md").write_text("\n".join(report) + "\n")
    atomic_json(verification, OUT / "validation_results.json")
    log(
        f"Repeat100 summarize complete: {len(complete)} completed, {len(failed)} failed, "
        f"{len(coverage)} exact groups={coverage.seed_exact.all()}"
    )


def main():
    parser = argparse.ArgumentParser(description="S7 — Lavoisier extended dataset evaluation")
    parser.add_argument("--phase", required=True,
                        choices=["prepare", "pilot", "run", "summarize"])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.phase == "prepare":
        prepare_config_and_data()
    elif args.phase == "pilot":
        run_pilot()
    elif args.phase == "run":
        if args.repeats < 1 or args.repeats > 100:
            parser.error("--repeats must be between 1 and 100")
        run_full(args.repeats, args.resume)
    elif args.phase == "summarize":
        summarize_repeat100()


if __name__ == "__main__":
    main()
