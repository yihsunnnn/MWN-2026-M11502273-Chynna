"""Leakage-safe S5/S6 hyperparameter experiments; run from the project root."""
import argparse
import gc
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import random
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor
import lightgbm as lgb


ROOT = Path(".")
PREPARED = ROOT / "results/dataset_comparison/prepared"
NEW_DATA = ROOT / "results/new_dataset/data_10min.csv"
OUT = ROOT / "results/hyperparameter_optimization"
S5 = OUT / "s5"
S6 = OUT / "s6"
HORIZONS = [10, 20, 30, 40]
FEATURES = {3: ["server_temp", "cpu_usage", "power"],
            4: ["server_temp", "cpu_usage", "power", "fan_rpm"]}
MODELS = ["LR", "PR", "LaR", "RR", "XGB", "Delta XGBoost", "LGBM",
          "RF", "DT", "CNN", "RNN-LSTM"]
SEED = 42
THREADS = 2
SCHEDULES = {
    "A_original": (4096, 5),
    "B_batch_only": (32, 5),
    "C_epoch_only": (4096, 100),
    "D_joint": (32, 100),
    "E_epoch_50": (32, 50),
    "F_epoch_200": (32, 200),
}
LOCAL_CUTOFF = pd.Timestamp("2026-10-10 06:30:00", tz="UTC")
EXPECTED_LOCAL = {10: (776, 331), 20: (771, 328), 30: (768, 325), 40: (765, 323)}
EXPECTED_PUBLIC = {
    ("D1", 10): (1922741, 824127), ("D1", 20): (1922439, 823983),
    ("D1", 30): (1922155, 823839), ("D1", 40): (1921888, 823695),
    ("D2", 10): (771350, 330716), ("D2", 20): (771130, 330632),
    ("D2", 30): (770855, 330550), ("D2", 40): (770581, 330468),
}
RUN_HORIZONS = HORIZONS
RUN_FEATURE_COUNTS = [3, 4]
RUN_SOURCES = ["Lavoisier", "D1", "D2", "D1_D2"]
RESUME = True

torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)


class CNN(nn.Module):
    def __init__(self, feature_count, channels=(32, 16)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feature_count, channels[0], 1), nn.ReLU(),
            nn.Conv1d(channels[0], channels[1], 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(channels[1], 1),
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


def json_dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def digest(value):
    return hashlib.sha256(value if isinstance(value, bytes) else str(value).encode()).hexdigest()


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_gzip_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(path)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def metrics(actual, prediction):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite prediction error")
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "Max_Error": float(np.abs(error).max()),
        "Bias": float(error.mean()),
    }


def metrics_by_dataset(frame, prediction):
    if "dataset_id" not in frame:
        return {}
    values = np.asarray(prediction)
    if len(frame) != len(values):
        raise ValueError("Prediction count differs from validation rows")
    result = {}
    for dataset_id, indexes in frame.groupby("dataset_id", sort=True).indices.items():
        mask = np.asarray(indexes, dtype=int)
        result[str(dataset_id)] = {
            "samples": len(mask),
            **metrics(frame.iloc[mask].target_temp, values[mask]),
        }
    return result


def _row_hash(frame, features, key_cols):
    columns = key_cols + features + ["target_temp"]
    values = frame[columns].copy()
    hashed = pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _read_local_all():
    frame = pd.read_csv(NEW_DATA)
    if "timestamp" not in frame or not set(FEATURES[4]).issubset(frame.columns):
        raise ValueError("Unexpected Lavoisier source schema")
    frame["input_time"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.dropna(subset=["server_temp"]).sort_values("input_time").reset_index(drop=True)
    if frame.input_time.duplicated().any():
        raise ValueError("Duplicate Lavoisier observation timestamps")
    return frame[["input_time", *FEATURES[4]]]


def _local_horizon(frame, horizon):
    lookup = frame.set_index("input_time")
    target_times = frame.input_time + pd.Timedelta(minutes=horizon)
    targets = lookup["server_temp"].reindex(target_times)
    rows = frame.copy()
    rows["target_time"] = target_times.to_numpy()
    rows["target_temp"] = targets.to_numpy()
    rows["server_id"] = "Lavoisier"
    rows = rows.dropna(subset=[*FEATURES[4], "target_temp"]).reset_index(drop=True)
    if not ((rows.target_time - rows.input_time) == pd.Timedelta(minutes=horizon)).all():
        raise ValueError("Invalid Lavoisier horizon alignment")
    rows["partition"] = np.where(rows.input_time >= LOCAL_CUTOFF, "test", "train")
    return rows


def _public_inner_cutoffs(dataset):
    path = PREPARED / f"{dataset}_10min.csv.gz"
    frame = pd.read_csv(path, usecols=["server_id", "input_time", "partition"])
    frame["input_time"] = pd.to_datetime(frame.input_time, errors="raise")
    cutoffs = {}
    outer = {}
    for server, part in frame.groupby("server_id", sort=True):
        train_times = np.sort(part.loc[part.partition.eq("train"), "input_time"].unique())
        test_times = part.loc[part.partition.eq("test"), "input_time"]
        if not len(train_times) or test_times.empty:
            raise ValueError(f"Empty public partition for {server}")
        inner_index = int(len(train_times) * 5 / 7)
        if inner_index >= len(train_times):
            raise ValueError(f"Invalid inner split for {server}")
        cutoffs[server] = pd.Timestamp(train_times[inner_index])
        outer[server] = pd.Timestamp(test_times.min())
    return cutoffs, outer


_PUBLIC_CUTOFFS = {}
_LOCAL_ROWS = None


def load_group(source, feature_count, horizon):
    """Return original outer train/test and leakage-safe inner train/validation."""
    features = FEATURES[feature_count]
    if source == "Lavoisier":
        global _LOCAL_ROWS
        if _LOCAL_ROWS is None:
            _LOCAL_ROWS = _read_local_all()
        frame = _local_horizon(_LOCAL_ROWS, horizon)
        outer_train = frame[frame.target_time < LOCAL_CUTOFF].copy()
        test = frame[frame.input_time >= LOCAL_CUTOFF].copy()
        expected = EXPECTED_LOCAL[horizon]
        if (len(outer_train), len(test)) != expected:
            raise ValueError(
                f"Local split mismatch at {horizon}: {(len(outer_train), len(test))} != {expected}"
            )
        reference = pd.read_csv(
            ROOT / f"results/lavoisier_local/{horizon}min_predictions.csv",
            usecols=["input_time", "target_time", "actual_temp", *FEATURES[4]],
        )
        reference["input_time"] = pd.to_datetime(reference.input_time, utc=True, errors="raise")
        reference["target_time"] = pd.to_datetime(reference.target_time, utc=True, errors="raise")
        actual_test = test[["input_time", "target_time", "target_temp", *FEATURES[4]]].sort_values(
            "input_time"
        ).reset_index(drop=True)
        expected_test = reference.rename(columns={"actual_temp": "target_temp"}).sort_values(
            "input_time"
        ).reset_index(drop=True)
        if not actual_test[["input_time", "target_time"]].equals(
            expected_test[["input_time", "target_time"]]
        ):
            raise ValueError(f"Local test sample identities differ from saved E2 at {horizon} min")
        if not np.allclose(
            actual_test[["target_temp", *FEATURES[4]]].to_numpy(dtype=np.float64),
            expected_test[["target_temp", *FEATURES[4]]].to_numpy(dtype=np.float64),
            atol=1e-6, rtol=0,
        ):
            raise ValueError(f"Local test values differ from saved E2 at {horizon} min")
        base_times = np.sort(_LOCAL_ROWS.input_time[_LOCAL_ROWS.input_time < LOCAL_CUTOFF].unique())
        inner_cut = pd.Timestamp(base_times[int(len(base_times) * 5 / 7)])
        inner_train = outer_train[outer_train.target_time < inner_cut].copy()
        validation = outer_train[
            (outer_train.input_time >= inner_cut) & (outer_train.target_time < LOCAL_CUTOFF)
        ].copy()
        if not inner_train.empty and not validation.empty:
            if not (inner_train.target_time.max() < inner_cut):
                raise ValueError("Local inner training target crossed cutoff")
            if not ((validation.input_time >= inner_cut) &
                    (validation.target_time < LOCAL_CUTOFF)).all():
                raise ValueError("Invalid local validation time boundary")
        else:
            raise ValueError("Empty local inner split")
        tests = {"Lavoisier": test}
        full_source_train = outer_train
        cut_desc = {"Lavoisier": str(inner_cut)}
        outer_desc = {"Lavoisier": str(LOCAL_CUTOFF)}
        keys = ["server_id", "input_time", "target_time"]
    elif feature_count == 4:
        if source != "D1":
            raise ValueError("The four-feature public source is D1 only")
        path = ROOT / f"data/processed/public/D1_train_{horizon}min.csv"
        frame = pd.read_csv(
            path, usecols=["server_id", "timestamp", *features, "target_temp"],
            dtype={name: "float32" for name in [*features, "target_temp"]},
        )
        frame["input_time"] = pd.to_datetime(frame.pop("timestamp"), utc=True, errors="raise")
        frame["target_time"] = frame.input_time + pd.Timedelta(minutes=horizon)
        frame["dataset_id"] = "D1"
        if frame.duplicated(["server_id", "input_time", "target_time"]).any():
            raise ValueError(f"Duplicate D1 four-feature sample keys: {path}")
        if not np.isfinite(frame[["target_temp", *features]].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Nonfinite D1 four-feature values: {path}")
        full_source_train = frame.copy()
        outer_train = frame.copy()
        expected_full = {
            int(r.horizon_min): int(r.training_samples)
            for r in pd.read_csv(ROOT / "results/a4_model_comparison/training_summary.csv")
            .groupby("horizon_min").training_samples.first().reset_index().itertuples(index=False)
        }
        if len(outer_train) != expected_full[horizon]:
            raise ValueError(
                f"D1 4-feature source count mismatch at {horizon}: "
                f"{len(outer_train)} != {expected_full[horizon]}"
            )
        inner_cuts = {}
        outer_cuts = {}
        train_mask = np.zeros(len(frame), dtype=bool)
        validation_mask = np.zeros(len(frame), dtype=bool)
        for server, group in frame.groupby("server_id", sort=True):
            unique_times = np.sort(group.input_time.unique())
            cut = pd.Timestamp(unique_times[int(len(unique_times) * 5 / 7)])
            outer = group.target_time.max() + pd.Timedelta(nanoseconds=1)
            inner_cuts[server] = cut
            outer_cuts[server] = outer
            positions = frame.index.get_indexer(group.index)
            train_mask[positions] = group.target_time.to_numpy() < cut
            validation_mask[positions] = (
                (group.input_time.to_numpy() >= cut)
                & (group.target_time.to_numpy() < outer)
            )
        inner_train = frame.iloc[np.flatnonzero(train_mask)].copy()
        validation = frame.iloc[np.flatnonzero(validation_mask)].copy()
        if inner_train.empty or validation.empty:
            raise ValueError("Empty D1 four-feature inner split")
        for server, group in inner_train.groupby("server_id"):
            cut = inner_cuts[server]
            if not (group.target_time.max() < cut):
                raise ValueError(f"D1 four-feature training targets cross {server} cutoff")
            valid = validation[validation.server_id.eq(server)]
            if not valid.empty and not (
                (valid.input_time >= cut) & (valid.target_time < outer_cuts[server])
            ).all():
                raise ValueError(f"Invalid D1 four-feature validation boundary for {server}")
        local = load_group("Lavoisier", 4, horizon)
        local_test = local["tests"]["Lavoisier"].copy()
        local_test["dataset_id"] = "Lavoisier"
        tests = {"Lavoisier": local_test}
        cut_desc = {f"D1:{k}": str(v) for k, v in inner_cuts.items()}
        outer_desc = {f"D1:{k}": str(v) for k, v in outer_cuts.items()}
        keys = ["dataset_id", "server_id", "input_time", "target_time"]
        del local
    else:
        training_datasets = ["D1", "D2"] if source == "D1_D2" else [source]
        datasets = ["D1", "D2"] if feature_count == 3 else ["D1"]
        pieces = []
        full_pieces = []
        test_pieces = {d: [] for d in ["D1", "D2"]}
        cut_desc, outer_desc = {}, {}
        for dataset in datasets:
            if dataset not in _PUBLIC_CUTOFFS:
                _PUBLIC_CUTOFFS[dataset] = _public_inner_cutoffs(dataset)
            inner_cuts, outer_cuts = _PUBLIC_CUTOFFS[dataset]
            cut_desc.update({f"{dataset}:{k}": str(v) for k, v in inner_cuts.items()})
            outer_desc.update({f"{dataset}:{k}": str(v) for k, v in outer_cuts.items()})
            path = PREPARED / f"{dataset}_{horizon}min.csv.gz"
            needed = ["server_id", "input_time", "target_time", "target_temp",
                      *features, "partition"]
            frame = pd.read_csv(
                path, usecols=needed,
                dtype={name: "float32" for name in ["target_temp", *features]},
            )
            if not set(needed).issubset(frame.columns):
                raise ValueError(f"Unexpected public schema: {path}")
            frame["input_time"] = pd.to_datetime(frame.input_time, errors="raise")
            frame["target_time"] = pd.to_datetime(frame.target_time, errors="raise")
            if frame.duplicated(["server_id", "input_time", "target_time"]).any():
                raise ValueError(f"Duplicate sample keys: {path}")
            if not ((frame.target_time - frame.input_time) ==
                    pd.Timedelta(minutes=horizon)).all():
                raise ValueError(f"Invalid target offset: {path}")
            if not np.isfinite(frame[["target_temp", *features]].to_numpy(dtype=np.float64)).all():
                raise ValueError(f"Nonfinite samples: {path}")
            train = frame[frame.partition.eq("train")].copy()
            test_part = frame[frame.partition.eq("test")].copy()
            actual_counts = (len(train), len(test_part))
            if actual_counts != EXPECTED_PUBLIC[(dataset, horizon)]:
                raise ValueError(
                    f"{dataset}/{horizon} split mismatch {actual_counts} "
                    f"!= {EXPECTED_PUBLIC[(dataset, horizon)]}"
                )
            train["dataset_id"] = dataset
            test_part["dataset_id"] = dataset
            if dataset in training_datasets:
                pieces.append(train)
                # The full-source external refit is intentionally distinct from
                # the outer-train refit used for internal held-out tests.
                full_frame = pd.read_csv(
                    path, usecols=needed,
                    dtype={name: "float32" for name in ["target_temp", *features]},
                )
                full_frame["input_time"] = pd.to_datetime(full_frame.input_time, errors="raise")
                full_frame["target_time"] = pd.to_datetime(full_frame.target_time, errors="raise")
                full_frame["dataset_id"] = dataset
                full_pieces.append(full_frame)
            test_pieces[dataset].append(test_part)
        outer_train = pd.concat(pieces, ignore_index=True)
        full_source_train = pd.concat(full_pieces, ignore_index=True)
        inner_masks = []
        valid_masks = []
        for row in outer_train.itertuples(index=False):
            src = row.dataset_id
            cut = pd.Timestamp(_PUBLIC_CUTOFFS[src][0][row.server_id])
            outer = pd.Timestamp(_PUBLIC_CUTOFFS[src][1][row.server_id])
            inner_masks.append(row.target_time < cut)
            valid_masks.append(row.input_time >= cut and row.target_time < outer)
        inner_train = outer_train.loc[np.asarray(inner_masks)].copy()
        validation = outer_train.loc[np.asarray(valid_masks)].copy()
        if inner_train.empty or validation.empty:
            raise ValueError("Empty public inner split")
        # Per-server timelines can overlap across servers, so assert the cutoff
        # independently for every server rather than comparing global maxima.
        for server, group in inner_train.groupby(["dataset_id", "server_id"]):
            valid_group = validation[
                (validation.dataset_id == server[0]) & (validation.server_id == server[1])
            ]
            cut = pd.Timestamp(_PUBLIC_CUTOFFS[server[0]][0][server[1]])
            if not group.empty and not (group.target_time.max() < cut):
                raise ValueError(f"Public inner targets cross cutoff for {server}")
            if not valid_group.empty and not (valid_group.input_time.min() >= cut):
                raise ValueError(f"Public validation before cutoff for {server}")
            outer = pd.Timestamp(_PUBLIC_CUTOFFS[server[0]][1][server[1]])
            if not valid_group.empty and not (valid_group.target_time.max() < outer):
                raise ValueError(f"Public validation targets cross outer cutoff for {server}")
        tests = {d: pd.concat(parts, ignore_index=True) for d, parts in test_pieces.items()
                 if parts and len(parts[0])}
        if feature_count == 4:
            local = load_group("Lavoisier", 4, horizon)
            local_test = local["tests"]["Lavoisier"].copy()
            local_test["dataset_id"] = "Lavoisier"
            tests = {"Lavoisier": local_test}
            del local
        keys = ["dataset_id", "server_id", "input_time", "target_time"]
    for label, group in [("inner_train", inner_train), ("validation", validation),
                         ("outer_train", outer_train)]:
        if group.duplicated(keys).any():
            raise ValueError(f"Duplicate {label} keys for {source}/{horizon}")
    for label, group in tests.items():
        if group.duplicated(keys).any():
            raise ValueError(f"Duplicate test keys for {source}/{label}/{horizon}")
    return {
        "source": source, "feature_count": feature_count, "horizon": horizon,
        "features": features, "inner_train": inner_train, "validation": validation,
        "outer_train": outer_train, "tests": tests, "keys": keys,
        "full_source_train": full_source_train,
        "cutoffs": cut_desc, "outer_cutoffs": outer_desc,
    }


def arrays(frame, features):
    return (frame[features].to_numpy(dtype=np.float32),
            frame.target_temp.to_numpy(dtype=np.float32))


def _params_for_model(model):
    base = {
        "LR": {"fit_intercept": True},
        "PR": {"degree": 2},
        "LaR": {"alpha": 0.01, "max_iter": 5000, "tol": 1e-4},
        "RR": {"alpha": 1.0},
        "XGB": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
        "Delta XGBoost": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
        "LGBM": {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.05},
        "RF": {"n_estimators": 50, "max_depth": 12, "min_samples_leaf": 5},
        "DT": {"max_depth": 12, "min_samples_leaf": 5},
        "CNN": {"batch_size": 4096, "epochs": 5, "learning_rate": 0.001},
        "RNN-LSTM": {"batch_size": 4096, "epochs": 5, "learning_rate": 0.001, "hidden": 32},
    }
    return base[model].copy()


def _candidate_pool(model, public=False):
    if model == "LR":
        return [{"fit_intercept": v} for v in [True, False]]
    if model == "PR":
        return [{"degree": v} for v in [1, 2, 3]]
    if model == "LaR":
        return [{"alpha": a, "max_iter": 5000, "tol": 1e-4}
                for a in [0.0001, 0.001, 0.01, 0.1, 1]]
    if model == "RR":
        return [{"alpha": a} for a in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]]
    if model == "DT":
        return [{"max_depth": depth, "min_samples_leaf": leaf}
                for depth in [2, 4, 6, 8, 12] for leaf in [1, 5, 10, 20]]
    if model == "XGB" or model == "Delta XGBoost":
        return [{"n_estimators": n, "max_depth": d, "learning_rate": lr}
                for n in [50, 100, 200, 500] for d in [2, 3, 4, 6, 8]
                for lr in [0.01, 0.05, 0.1]]
    if model == "LGBM":
        return [{"num_leaves": leaves, "learning_rate": lr, "n_estimators": n}
                for leaves in [7, 15, 31, 63] for lr in [0.01, 0.05, 0.1]
                for n in [100, 200, 500]]
    if model == "RF":
        return [{"n_estimators": n, "max_depth": depth, "min_samples_leaf": leaf}
                for n in [50, 100, 200] for depth in [3, 6, 12, 20]
                for leaf in [5, 10, 20]]
    if model in ("CNN", "RNN-LSTM"):
        if public:
            candidates = [
                {"batch_size": batch, "epochs": epochs, "learning_rate": 0.001}
                for batch in [256, 1024, 4096] for epochs in [5, 10, 20]
            ]
            if model == "RNN-LSTM":
                candidates = [
                    {**c, "hidden": hidden} for c in candidates
                    for hidden in [16, 32, 64]
                ]
            return candidates
        candidates = [
            {"batch_size": batch, "epochs": epochs, "learning_rate": lr}
            for batch in [16, 32, 64, 128] for epochs in [20, 50, 100, 200]
            for lr in [0.0001, 0.001, 0.005]
        ]
        if model == "RNN-LSTM":
            candidates = [{**c, "hidden": hidden} for c in candidates
                          for hidden in [16, 32, 64, 128]]
        return candidates
    raise ValueError(f"Unsupported model: {model}")


def candidate_configs(model, source, phase):
    base = _params_for_model(model)
    public = source != "Lavoisier"
    pool = _candidate_pool(model, public=public)
    unique = {json_dump(p): p for p in pool}
    if json_dump(base) not in unique:
        unique[json_dump(base)] = base
    if model == "DT":
        chosen = list(unique.values())
    elif model in ("LR", "PR", "LaR", "RR"):
        chosen = list(unique.values())
    else:
        extra_count = 8 if phase == "s6-b" else 12
        extras = [p for k, p in unique.items() if k != json_dump(base)]
        rng = random.Random(SEED + int(digest(f"{source}/{phase}/{model}")[:8], 16))
        chosen = [base] + rng.sample(extras, min(extra_count, len(extras)))
        if not public and model in ("CNN", "RNN-LSTM"):
            for batch, epochs in [SCHEDULES[k] for k in SCHEDULES]:
                extra = {"batch_size": batch, "epochs": epochs, "learning_rate": 0.001}
                if model == "RNN-LSTM":
                    extra["hidden"] = 32
                if json_dump(extra) not in {json_dump(p) for p in chosen}:
                    chosen.append(extra)
    result = []
    seen = set()
    for config in chosen:
        encoded = json_dump(config)
        if encoded in seen:
            continue
        seen.add(encoded)
        result.append(config)
    return result


def build_estimator(model, params, seed=SEED):
    if model == "LR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", LinearRegression(fit_intercept=params["fit_intercept"]))])
    if model == "PR":
        return Pipeline([("scale", StandardScaler()),
                         ("poly", PolynomialFeatures(degree=params["degree"], include_bias=False)),
                         ("reg", LinearRegression(fit_intercept=True))])
    if model == "LaR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", Lasso(alpha=params["alpha"], max_iter=5000, tol=1e-4,
                                       selection="cyclic"))])
    if model == "RR":
        return Pipeline([("scale", StandardScaler()),
                         ("reg", Ridge(alpha=params["alpha"], solver="auto", tol=1e-4))])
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
    raise ValueError(f"Not a sklearn estimator: {model}")


def train_predict(model, params, x, y, xv, feature_count, return_logs=False):
    started = time.perf_counter()
    if model not in ("CNN", "RNN-LSTM"):
        estimator = build_estimator(model, params)
        target = y - x[:, 0] if model == "Delta XGBoost" else y
        estimator.fit(x, target)
        fit_seconds = time.perf_counter() - started
        prediction = estimator.predict(xv)
        if model == "Delta XGBoost":
            prediction = prediction + xv[:, 0]
        return np.asarray(prediction), fit_seconds, [], estimator

    torch.manual_seed(SEED)
    sx, sy = StandardScaler(), StandardScaler()
    xs = sx.fit_transform(x).astype(np.float32)
    ys = sy.fit_transform(y.reshape(-1, 1)).ravel().astype(np.float32)
    xv_scaled = sx.transform(xv).astype(np.float32)
    hidden = params.get("hidden", 32)
    net = CNN(feature_count) if model == "CNN" else LSTM(feature_count, hidden)
    optimizer = torch.optim.Adam(
        net.parameters(), lr=params["learning_rate"], betas=(0.9, 0.999),
        eps=1e-8, weight_decay=0,
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys)),
        batch_size=params["batch_size"], shuffle=True, drop_last=False, num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    logs = []
    for epoch in range(params["epochs"]):
        net.train()
        total, rows, updates = 0.0, 0, 0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(bx), by)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(bx)
            rows += len(bx)
            updates += 1
        logs.append({
            "epoch": epoch + 1, "train_standardized_mse": total / rows,
            "optimizer_updates": updates,
        })
    elapsed = time.perf_counter() - started
    net.eval()
    with torch.no_grad():
        standardized = net(torch.from_numpy(xv_scaled)).numpy().reshape(-1, 1)
    prediction = sy.inverse_transform(standardized).ravel()
    fitted = {"network": net, "input_scaler": sx, "target_scaler": sy,
              "feature_count": feature_count, "params": params}
    return prediction, elapsed, logs, fitted


def _predict_fitted(model, fitted, x, feature_count):
    if model not in ("CNN", "RNN-LSTM"):
        prediction = fitted.predict(x)
        return prediction + x[:, 0] if model == "Delta XGBoost" else prediction
    sx, sy, net = fitted["input_scaler"], fitted["target_scaler"], fitted["network"]
    net.eval()
    with torch.no_grad():
        standardized = net(torch.from_numpy(sx.transform(x).astype(np.float32))).numpy().reshape(-1, 1)
    return sy.inverse_transform(standardized).ravel()


def _sample_frame(frame, features, key_cols, cap, seed):
    if len(frame) <= cap:
        return frame
    rng = np.random.default_rng(seed)
    if "server_id" not in frame or frame.server_id.nunique() == 1:
        indices = np.sort(rng.choice(len(frame), cap, replace=False))
        return frame.iloc[indices].copy()
    groups = list(frame.groupby("server_id", sort=True).indices.items())
    allocations = {name: max(1, int(cap * len(indexes) / len(frame)))
                   for name, indexes in groups}
    while sum(allocations.values()) > cap:
        name = max(allocations, key=allocations.get)
        if allocations[name] > 1:
            allocations[name] -= 1
        else:
            break
    while sum(allocations.values()) < cap:
        name = max(groups, key=lambda x: len(x[1]) - allocations[x[0]])[0]
        allocations[name] += 1
    selected = []
    for name, indexes in groups:
        k = min(allocations[name], len(indexes))
        selected.extend(rng.choice(indexes, k, replace=False).tolist())
    return frame.iloc[np.sort(selected)].copy()


def _candidate_id(stage, source, feature_count, horizon, model, config, split_hash):
    body = json_dump([stage, source, feature_count, horizon, model, config, split_hash, SEED])
    return digest(body)[:20]


def _manifest_row(data, phase, label, frame, features):
    return {
        "phase": phase, "source": data["source"], "feature_count": data["feature_count"],
        "horizon_min": data["horizon"], "split": label, "samples": len(frame),
        "first_input_time": str(frame.input_time.min()),
        "last_input_time": str(frame.input_time.max()),
        "first_target_time": str(frame.target_time.min()),
        "last_target_time": str(frame.target_time.max()),
        "cutoff_json": json_dump(data["cutoffs"]),
        "outer_cutoff_json": json_dump(data["outer_cutoffs"]),
        "row_hash": _row_hash(frame, features, data["keys"]) if len(frame) else digest("empty"),
    }


def _append_rows(path, rows):
    if not rows:
        return
    old = pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    merged = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    merged = merged.drop_duplicates(keep="last")
    atomic_csv(merged, path)


def _upsert_csv_row(path, row, key_columns):
    path = Path(path)
    if path.exists():
        existing = pd.read_csv(path)
        mask = pd.Series(True, index=existing.index)
        for column in key_columns:
            mask &= existing[column].astype(str).eq(str(row[column]))
        existing = existing.loc[~mask]
        frame = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        frame = pd.DataFrame([row])
    atomic_csv(frame, path)


def _record_manifest(data, phase):
    rows = []
    for name in ("inner_train", "validation", "outer_train"):
        rows.append(_manifest_row(data, phase, name, data[name], data["features"]))
    for name, frame in data["tests"].items():
        rows.append(_manifest_row(data, phase, f"test:{name}", frame, data["features"]))
    if data["source"] != "Lavoisier":
        rows.append(_manifest_row(
            data, phase, "full_source_refit", data["full_source_train"], data["features"],
        ))
    _append_rows(OUT / "split_manifest.csv", rows)


def _existing_candidate(candidate_id):
    if not RESUME:
        return None
    path = S6 / "checkpoints" / f"{candidate_id}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("candidate_id") != candidate_id or record.get("status") != "complete":
        return None
    return record


def _save_candidate(record):
    atomic_json(record, S6 / "checkpoints" / f"{record['candidate_id']}.json")


def _candidate_registry_rows(groups, phase):
    rows = []
    for data in groups:
        public = data["source"] != "Lavoisier"
        for model in MODELS:
            configs = candidate_configs(model, data["source"], phase)
            split_hash = digest(data["source"] + str(data["horizon"]) +
                                _row_hash(data["inner_train"], data["features"], data["keys"]) +
                                _row_hash(data["validation"], data["features"], data["keys"]))
            screen_seed = SEED + int(digest(
                f"{phase}/{data['source']}/{data['feature_count']}/{data['horizon']}/screen"
            )[:8], 16)
            for config in configs:
                cid = _candidate_id(phase, data["source"], data["feature_count"],
                                    data["horizon"], model, config, split_hash)
                rows.append({
                    "candidate_id": cid, "stage": phase, "source": data["source"],
                    "feature_count": data["feature_count"], "horizon_min": data["horizon"],
                    "model": model, "candidate_config_json": json_dump(config),
                    "baseline_candidate": json_dump(config) == json_dump(_params_for_model(model)),
                    "search_design": (
                        "all_grid" if model in ("LR", "PR", "LaR", "RR", "DT")
                        else "deterministic_random_or_s5_schedule"
                    ),
                    "train_cap": 100000 if public and model not in ("LR", "PR", "LaR", "RR") else None,
                    "validation_cap": 100000 if public and model not in ("LR", "PR", "LaR", "RR") else None,
                    "screen_sampling_seed": (
                        screen_seed
                        if public and model not in ("LR", "PR", "LaR", "RR") else None
                    ),
                    "screen_sampling_policy": (
                        "same deterministic per-server subsample for all candidates"
                        if public and model not in ("LR", "PR", "LaR", "RR") else "full inner rows"
                    ),
                    "split_hash": split_hash,
                })
    return rows


def run_s5():
    S5.mkdir(parents=True, exist_ok=True)
    metric_path = S5 / "schedule_metrics.csv"
    pred_path = S5 / "validation_predictions.csv.gz"
    loss_path = S5 / "training_loss.csv"
    existing = pd.read_csv(metric_path) if metric_path.exists() else pd.DataFrame()
    completed = set()
    if RESUME and not existing.empty:
        completed = set(existing.loc[existing.status.eq("complete"), "fit_key"].astype(str))
    metric_rows = existing.to_dict("records") if not existing.empty else []
    loss_rows = pd.read_csv(loss_path).to_dict("records") if loss_path.exists() else []
    pred_frames = [pd.read_csv(pred_path, compression="gzip")] if pred_path.exists() else []
    for feature_count in RUN_FEATURE_COUNTS:
        for horizon in RUN_HORIZONS:
            data = load_group("Lavoisier", feature_count, horizon)
            _record_manifest(data, "S5")
            x, y = arrays(data["inner_train"], data["features"])
            xv, yv = arrays(data["validation"], data["features"])
            sample_meta = data["validation"][["input_time", "target_time"]].reset_index(drop=True)
            split_hash = digest(_row_hash(data["inner_train"], data["features"], data["keys"]) +
                                _row_hash(data["validation"], data["features"], data["keys"]))
            for model in ("CNN", "RNN-LSTM"):
                for schedule, (batch, epochs) in SCHEDULES.items():
                    fit_key = f"{feature_count}/{horizon}/{model}/{schedule}/{split_hash}"
                    if fit_key in completed:
                        continue
                    params = {"batch_size": batch, "epochs": epochs,
                              "learning_rate": 0.001, "hidden": 32}
                    try:
                        prediction, elapsed, logs, _ = train_predict(
                            model, params, x, y, xv, feature_count,
                        )
                        updates = int(sum(row["optimizer_updates"] for row in logs))
                        metric_rows.append({
                            "fit_key": fit_key, "feature_count": feature_count,
                            "horizon_min": horizon, "model": model, "schedule": schedule,
                            "batch_size": batch, "epochs": epochs,
                            "learning_rate": 0.001, "training_samples": len(x),
                            "validation_samples": len(xv), "optimizer_updates_total": updates,
                            "updates_per_epoch": logs[0]["optimizer_updates"],
                            "fit_seconds": elapsed, **metrics(yv, prediction),
                            "status": "complete", "error": "",
                        })
                        for item in logs:
                            loss_rows.append({
                                "fit_key": fit_key, "feature_count": feature_count,
                                "horizon_min": horizon, "model": model,
                                "schedule": schedule, **item,
                            })
                        vals = sample_meta.copy()
                        vals["feature_count"] = feature_count
                        vals["horizon_min"] = horizon
                        vals["model"] = model
                        vals["schedule"] = schedule
                        vals["actual_temp"] = yv
                        vals["prediction"] = prediction
                        pred_frames.append(vals)
                    except Exception as exc:
                        metric_rows.append({
                            "fit_key": fit_key, "feature_count": feature_count,
                            "horizon_min": horizon, "model": model, "schedule": schedule,
                            "batch_size": batch, "epochs": epochs,
                            "training_samples": len(x), "validation_samples": len(xv),
                            "status": "failed", "error": repr(exc),
                        })
                    atomic_csv(pd.DataFrame(metric_rows), metric_path)
                    atomic_csv(pd.DataFrame(loss_rows), loss_path)
                    if pred_frames:
                        atomic_gzip_csv(pd.concat(pred_frames, ignore_index=True), pred_path)
                    completed.add(fit_key)
                    print(f"S5 {feature_count}F {horizon} {model} {schedule} "
                          f"{metric_rows[-1].get('status')}", flush=True)
            del data, x, y, xv, yv
            gc.collect()
    scores = pd.DataFrame(metric_rows)
    complete = scores[scores.status.eq("complete")].copy()
    effects = []
    for (feature_count, horizon, model), group in complete.groupby(
            ["feature_count", "horizon_min", "model"]):
        values = group.set_index("schedule").MAE
        if set(SCHEDULES).issubset(values.index):
            a, b, c, d = (values[k] for k in
                          ["A_original", "B_batch_only", "C_epoch_only", "D_joint"])
            effects.append({
                "feature_count": feature_count, "horizon_min": horizon, "model": model,
                "B_minus_A_MAE": b-a, "C_minus_A_MAE": c-a,
                "D_minus_B_MAE": d-b, "D_minus_C_MAE": d-c,
                "interaction_D_minus_B_minus_C_plus_A_MAE": d-b-c+a,
            })
    atomic_csv(pd.DataFrame(effects), S5 / "schedule_effects.csv")
    selected_rows = []
    test_rows = []
    test_prediction_rows = []
    for (feature_count, horizon, model), group in complete.groupby(
            ["feature_count", "horizon_min", "model"]):
        winner = group.sort_values(["MAE", "RMSE", "schedule"]).iloc[0]
        selected_rows.append({
            "feature_count": feature_count, "horizon_min": horizon, "model": model,
            "selected_schedule": winner.schedule, "batch_size": int(winner.batch_size),
            "epochs": int(winner.epochs), "validation_MAE": winner.MAE,
            "validation_RMSE": winner.RMSE, "selection_metric": "validation MAE, then RMSE, then schedule",
            "fit_key": winner.fit_key,
            "selection_rule": "validation MAE, then RMSE, then deterministic fit_key",
        })
        data = load_group("Lavoisier", feature_count, horizon)
        xt, yt = arrays(data["tests"]["Lavoisier"], data["features"])
        xo, yo = arrays(data["outer_train"], data["features"])
        params = {"batch_size": int(winner.batch_size), "epochs": int(winner.epochs),
                  "learning_rate": 0.001, "hidden": 32}
        pred, elapsed, logs, fitted = train_predict(model, params, xo, yo, xt, feature_count)
        test_rows.append({
            "feature_count": feature_count, "source": "Lavoisier", "horizon_min": horizon,
            "model": model, "schedule": winner.schedule, "training_samples": len(xo),
            "test_samples": len(yt), "fit_seconds": elapsed,
            "optimizer_updates_total": sum(v["optimizer_updates"] for v in logs),
            **metrics(yt, pred),
        })
        vals = data["tests"]["Lavoisier"][["input_time", "target_time"]].reset_index(drop=True)
        vals["feature_count"] = feature_count
        vals["horizon_min"] = horizon
        vals["model"] = model
        vals["schedule"] = winner.schedule
        vals["actual_temp"] = yt
        vals["prediction"] = pred
        test_prediction_rows.append(vals)
        del data, xo, yo, xt, yt, pred
        gc.collect()
    atomic_csv(pd.DataFrame(selected_rows), S5 / "selected_schedules.csv")
    atomic_csv(pd.DataFrame(test_rows), S5 / "test_metrics.csv")
    if test_prediction_rows:
        pd.concat(test_prediction_rows, ignore_index=True).to_csv(
            S5 / "test_predictions.csv.gz", index=False, compression="gzip",
        )


def run_s6(phase):
    S6.mkdir(parents=True, exist_ok=True)
    if phase == "s6-a":
        groups_spec = [("Lavoisier", f) for f in (3, 4)]
    elif phase == "s6-b":
        groups_spec = [("D1", 3), ("D2", 3), ("D1_D2", 3), ("D1", 4)]
    else:
        raise ValueError(phase)
    groups_spec = [
        (source, feature_count) for source, feature_count in groups_spec
        if source in RUN_SOURCES and feature_count in RUN_FEATURE_COUNTS
    ]
    registry_path = S6 / "candidate_registry.csv"
    old_registry = pd.read_csv(registry_path) if registry_path.exists() else pd.DataFrame()
    registry_rows = []
    # Materialize the complete candidate list before running the first candidate,
    # while loading one horizon at a time to bound memory use.
    for source, feature_count in groups_spec:
        for horizon in RUN_HORIZONS:
            data = load_group(source, feature_count, horizon)
            _record_manifest(data, phase.upper())
            registry_rows.extend(_candidate_registry_rows([data], phase))
            del data
            gc.collect()
    registry = pd.concat([old_registry, pd.DataFrame(registry_rows)], ignore_index=True)
    registry = registry.drop_duplicates("candidate_id", keep="last")
    atomic_csv(registry, registry_path)

    metrics_path = S6 / "search_metrics.csv"
    metric_frame = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    for source, feature_count in groups_spec:
      for horizon in RUN_HORIZONS:
        data = load_group(source, feature_count, horizon)
        _record_manifest(data, phase.upper())
        source, feature_count, horizon = data["source"], data["feature_count"], data["horizon"]
        expensive = source != "Lavoisier"
        xfull, yfull = arrays(data["inner_train"], data["features"])
        xvfull, yvfull = arrays(data["validation"], data["features"])
        train_frame, val_frame = data["inner_train"], data["validation"]
        group_reg = registry[
            (registry.stage == phase) & (registry.source == source)
            & (registry.feature_count == feature_count)
            & (registry.horizon_min == horizon)
        ]
        for model in MODELS:
            candidates = group_reg[group_reg.model.eq(model)]
            candidate_records = []
            screen_seed = SEED + int(digest(
                f"{phase}/{source}/{feature_count}/{horizon}/screen"
            )[:8], 16)
            for candidate in candidates.itertuples(index=False):
                cid = candidate.candidate_id
                cached = _existing_candidate(cid)
                if cached:
                    candidate_records.append(cached)
                    continue
                config = json.loads(candidate.candidate_config_json)
                screen = expensive and model not in ("LR", "PR", "LaR", "RR")
                x, y, xv, yv = xfull, yfull, xvfull, yvfull
                train_rows, val_rows = len(train_frame), len(val_frame)
                if screen:
                    train_sample = _sample_frame(
                        train_frame, data["features"], data["keys"], 100000,
                        screen_seed,
                    )
                    val_sample = _sample_frame(
                        val_frame, data["features"], data["keys"], 100000,
                        screen_seed + 1,
                    )
                    x, y = arrays(train_sample, data["features"])
                    xv, yv = arrays(val_sample, data["features"])
                    train_rows, val_rows = len(train_sample), len(val_sample)
                pred, logs = None, []
                caught_warnings = []
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        pred, elapsed, logs, _ = train_predict(
                            model, config, x, y, xv, feature_count,
                        )
                    caught_warnings = [str(w.message) for w in caught]
                    record = {
                        "candidate_id": cid, "status": "complete", "stage": phase,
                        "source": source, "feature_count": feature_count,
                        "horizon_min": horizon, "model": model,
                        "candidate_config_json": json_dump(config),
                        "evaluation_tier": "screen" if screen else "full_inner",
                        "training_samples": train_rows, "validation_samples": val_rows,
                        "full_inner_training_samples": len(train_frame),
                        "full_validation_samples": len(val_frame),
                        "fit_seconds": elapsed, "optimizer_updates": sum(
                            row.get("optimizer_updates", 0) for row in logs
                        ),
                        "warnings_json": json_dump(caught_warnings),
                        "validation_metrics_by_dataset_json": json_dump(
                            metrics_by_dataset(val_sample if screen else val_frame, pred)
                        ),
                        **metrics(yv, pred), "error": "",
                    }
                except Exception as exc:
                    record = {
                        "candidate_id": cid, "status": "failed", "stage": phase,
                        "source": source, "feature_count": feature_count,
                        "horizon_min": horizon, "model": model,
                        "candidate_config_json": json_dump(config),
                        "evaluation_tier": "screen" if screen else "full_inner",
                        "training_samples": train_rows, "validation_samples": val_rows,
                        "full_inner_training_samples": len(train_frame),
                        "full_validation_samples": len(val_frame),
                        "fit_seconds": None, "error": repr(exc),
                        "warnings_json": json_dump(caught_warnings),
                        "validation_metrics_by_dataset_json": "{}",
                    }
                _save_candidate(record)
                candidate_records.append(record)
                metric_frame = pd.concat(
                    [metric_frame, pd.DataFrame([record])], ignore_index=True,
                ).drop_duplicates("candidate_id", keep="last")
                atomic_csv(metric_frame, metrics_path)
                print(f"{phase} {source} {feature_count}F {horizon} {model} "
                      f"{cid} {record['status']} {record.get('evaluation_tier')}", flush=True)
                del pred, logs
                gc.collect()

            model_frame = pd.DataFrame(candidate_records)
            good = model_frame[model_frame.status.eq("complete")]
            if good.empty:
                continue
            if expensive and model not in ("LR", "PR", "LaR", "RR"):
                screen_good = metric_frame[
                    (metric_frame.stage == phase)
                    & (metric_frame.source == source)
                    & (metric_frame.feature_count == feature_count)
                    & (metric_frame.horizon_min == horizon)
                    & (metric_frame.model == model)
                    & (metric_frame.evaluation_tier == "screen")
                    & (metric_frame.status == "complete")
                ]
                full_candidates = screen_good.sort_values(
                    ["MAE", "RMSE", "candidate_id"]
                ).head(2).candidate_id.tolist()
                base_id = candidates[candidates.baseline_candidate].candidate_id.tolist()
                promoted = list(dict.fromkeys(full_candidates + base_id))
                for cid in promoted:
                    if any((metric_frame.candidate_id == cid) &
                           (metric_frame.evaluation_tier == "full_inner")):
                        continue
                    record = json.loads(
                        (S6 / "checkpoints" / f"{cid}.json").read_text()
                    )
                    config = json.loads(record["candidate_config_json"])
                    pred, logs = None, []
                    caught_warnings = []
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            pred, elapsed, logs, _ = train_predict(
                                model, config, xfull, yfull, xvfull, feature_count,
                            )
                        caught_warnings = [str(w.message) for w in caught]
                        full_record = {
                            **record, "evaluation_tier": "full_inner",
                            "training_samples": len(train_frame),
                            "validation_samples": len(val_frame),
                            "fit_seconds": elapsed, "optimizer_updates": sum(
                                row.get("optimizer_updates", 0) for row in logs
                            ),
                            "warnings_json": json_dump(caught_warnings),
                            "validation_metrics_by_dataset_json": json_dump(
                                metrics_by_dataset(val_frame, pred)
                            ),
                            **metrics(yvfull, pred), "error": "",
                        }
                    except Exception as exc:
                        full_record = {
                            **record, "evaluation_tier": "full_inner",
                            "training_samples": len(train_frame),
                            "validation_samples": len(val_frame),
                            "status": "failed", "fit_seconds": None, "error": repr(exc),
                            "warnings_json": json_dump(caught_warnings),
                            "validation_metrics_by_dataset_json": "{}",
                        }
                    _save_candidate(full_record)
                    metric_frame = pd.concat(
                        [metric_frame, pd.DataFrame([full_record])], ignore_index=True,
                    ).drop_duplicates(["candidate_id", "evaluation_tier"], keep="last")
                    atomic_csv(metric_frame, metrics_path)
                    print(f"{phase} promoted full-data {source} {horizon} {model} {cid} "
                          f"{full_record['status']}", flush=True)
                    gc.collect()
        del xfull, yfull, xvfull, yvfull, data
        gc.collect()
    # Selection is by full inner validation only; the final holdout is not read here.
    select_final_parameters(phase)


def select_final_parameters(phase):
    metrics_path = S6 / "search_metrics.csv"
    scores = pd.read_csv(metrics_path)
    scores = scores[(scores.stage == phase) & scores.status.eq("complete")]
    selections = []
    for (source, feature_count, horizon, model), group in scores.groupby(
            ["source", "feature_count", "horizon_min", "model"]):
        full = group[group.evaluation_tier.eq("full_inner")]
        if full.empty:
            # Cheap exhaustive families already ran on full data.
            full = group[group.evaluation_tier.eq("screen")]
        if full.empty:
            selections.append({
                "stage": phase, "source": source, "feature_count": feature_count,
                "horizon_min": horizon, "model": model, "status": "no_successful_candidate",
            })
            continue
        winner = full.sort_values(["MAE", "RMSE", "candidate_id"]).iloc[0]
        selections.append({
            "stage": phase, "source": source, "feature_count": feature_count,
            "horizon_min": horizon, "model": model, "status": "selected",
            "candidate_id": winner.candidate_id,
            "selected_parameters_json": winner.candidate_config_json,
            "validation_MAE": winner.MAE, "validation_RMSE": winner.RMSE,
            "validation_samples": winner.validation_samples,
            "validation_metrics_by_dataset_json": getattr(
                winner, "validation_metrics_by_dataset_json", "{}"
            ),
            "selection_tier": winner.evaluation_tier,
            "selection_rule": "validation MAE, then RMSE, then candidate_id",
        })
    all_selections = pd.DataFrame(selections)
    target = S6 / "selected_parameters.csv"
    previous = pd.read_csv(target) if target.exists() else pd.DataFrame()
    previous = previous[previous.stage != phase] if not previous.empty else previous
    all_selections = pd.concat([previous, all_selections], ignore_index=True)
    atomic_csv(all_selections, target)
    selected = all_selections[all_selections.stage.eq(phase)]
    atomic_json(selected.to_dict("records"), S6 / f"selected_parameters_{phase}.json")
    atomic_json(all_selections.to_dict("records"), S6 / "selected_parameters.json")


def _save_final_model(model, fitted, source, feature_count, horizon, refit_scope):
    base = S6 / "models" / source / f"{feature_count}feature"
    base.mkdir(parents=True, exist_ok=True)
    stem = f"{model.replace(' ', '_')}_{horizon}min_{refit_scope}"
    if model in ("CNN", "RNN-LSTM"):
        torch.save(fitted["network"].state_dict(), base / f"{stem}.pt")
        joblib.dump(
            {"input_scaler": fitted["input_scaler"],
             "target_scaler": fitted["target_scaler"],
             "feature_count": feature_count, "params": fitted["params"]},
            base / f"{stem}_scalers.joblib",
        )
    else:
        joblib.dump(fitted, base / f"{stem}.joblib")
    return str(base / stem)


def run_final_tests():
    persistence_rows = []
    selected_path = S6 / "selected_parameters.csv"
    if not selected_path.exists():
        raise FileNotFoundError("Run S6 Stage A and B before final tests")
    selected = pd.read_csv(selected_path)
    selected = selected[
        selected.horizon_min.isin(RUN_HORIZONS)
        & selected.feature_count.isin(RUN_FEATURE_COUNTS)
        & selected.source.isin(RUN_SOURCES)
    ].sort_values(["stage", "source", "feature_count", "horizon_min", "model"])
    out_path = S6 / "final_test_metrics.csv"
    time_path = S6 / "training_times.csv"
    persistence_path = S6 / "persistence_comparison.csv"
    pred_dir = S6 / "predictions"
    cached_key = None
    cached_data = None
    for row in selected.itertuples(index=False):
        if row.status != "selected":
            continue
        stage = row.stage
        source, feature_count, horizon, model = (
            row.source, int(row.feature_count), int(row.horizon_min), row.model
        )
        if source == "Lavoisier":
            phase = "S6-A"
        elif stage == "s6-b":
            phase = "S6-B"
        else:
            continue
        group_key = (source, feature_count, horizon)
        if group_key != cached_key:
            cached_data = load_group(source, feature_count, horizon)
            cached_key = group_key
        data = cached_data
        config = json.loads(row.selected_parameters_json)
        if model == "Persistence":
            del data
            continue
        if source == "Lavoisier":
            refit_sets = [("outer_train_local", data["outer_train"], {"Lavoisier": data["tests"]["Lavoisier"]})]
        elif feature_count == 4:
            refit_sets = [("full_source_external", data["full_source_train"],
                           {"Lavoisier": data["tests"]["Lavoisier"]})]
        else:
            internal_tests = {name: data["tests"][name] for name in ("D1", "D2")}
            refit_sets = [
                ("outer_train_internal", data["outer_train"], internal_tests),
                ("full_source_external", data["full_source_train"],
                 {"Lavoisier": load_group("Lavoisier", 3, horizon)["tests"]["Lavoisier"]}),
            ]
        for refit_scope, train, targets in refit_sets:
            persistence_rows = []
            x, y = arrays(train, data["features"])
            fitted = None
            elapsed = None
            logs = []
            model_path = ""
            fixed_fitted = None
            fixed_elapsed = None
            for test_name, test in targets.items():
                xt, yt = arrays(test, data["features"])
                if fitted is None:
                    pred, elapsed, logs, fitted = train_predict(
                        model, config, x, y, xt, feature_count,
                    )
                    model_path = _save_final_model(
                        model, fitted, source, feature_count, horizon, refit_scope,
                    )
                else:
                    pred = _predict_fitted(model, fitted, xt, feature_count)
                if fixed_fitted is None:
                    fixed_pred, fixed_elapsed, fixed_logs, fixed_fitted = train_predict(
                        model, _params_for_model(model), x, y, xt, feature_count,
                    )
                else:
                    fixed_pred = _predict_fitted(model, fixed_fitted, xt, feature_count)
                fixed_metrics = metrics(yt, fixed_pred)
                result_row = {
                    "stage": stage, "training_source": source,
                    "feature_count": feature_count, "test_source": test_name,
                    "refit_scope": refit_scope, "horizon_min": horizon, "model": model,
                    "candidate_id": row.candidate_id,
                    "selected_parameters_json": json_dump(config),
                    "selection_validation_MAE": row.validation_MAE,
                    "selection_validation_RMSE": row.validation_RMSE,
                    "training_samples": len(train), "test_samples": len(test),
                    "fit_seconds": elapsed, "optimizer_updates": sum(
                        v.get("optimizer_updates", 0) for v in logs
                    ), "model_path": model_path,
                    "fixed_parameters_json": json_dump(_params_for_model(model)),
                    "fixed_fit_seconds": fixed_elapsed, **{
                        f"fixed_{key}": value for key, value in fixed_metrics.items()
                    },
                    **metrics(yt, pred),
                }
                _upsert_csv_row(
                    out_path, result_row,
                    ["stage", "training_source", "feature_count", "test_source",
                     "refit_scope", "horizon_min", "model"],
                )
                if test_name == next(iter(targets)):
                    timing_row = {
                        "stage": stage, "training_source": source,
                        "feature_count": feature_count, "horizon_min": horizon,
                        "model": model, "refit_scope": refit_scope,
                        "training_samples": len(train), "fit_seconds": elapsed,
                    }
                    _upsert_csv_row(
                        time_path, timing_row,
                        ["stage", "training_source", "feature_count",
                         "horizon_min", "model", "refit_scope"],
                    )
                keys = [k for k in data["keys"] if k in test.columns]
                p = test[keys + data["features"] + ["target_temp"]].copy().reset_index(drop=True)
                p["model"] = model
                p["training_source"] = source
                p["feature_count"] = feature_count
                p["horizon_min"] = horizon
                p["refit_scope"] = refit_scope
                p["selected_parameters_json"] = json_dump(config)
                p["prediction"] = pred
                path = pred_dir / str(source) / f"{feature_count}feature"
                path.mkdir(parents=True, exist_ok=True)
                prediction_path = path / (
                    f"{model.replace(' ', '_')}_{horizon}min_{refit_scope}_"
                    f"{test_name}_{source}_test.csv.gz"
                )
                atomic_gzip_csv(p, prediction_path)
                del pred, xt, yt
                gc.collect()
            # Persistence is computed once per exact test set, independently of
            # the training source and selected estimator.
            for test_name, test in targets.items():
                yt = test.target_temp.to_numpy(dtype=np.float32)
                persistence_rows.append({
                    "training_source": source, "feature_count": feature_count,
                    "test_source": test_name, "refit_scope": refit_scope,
                    "horizon_min": horizon, "test_samples": len(test),
                    "model": "Persistence",
                    **metrics(yt, test.server_temp.to_numpy(dtype=np.float32)),
                })
            if persistence_rows:
                _append_rows(persistence_path, persistence_rows)
            del x, y
            gc.collect()
        gc.collect()


def run_pooled_validation_breakdown():
    selected_path = S6 / "selected_parameters.csv"
    if not selected_path.exists():
        raise FileNotFoundError("Run S6 Stage B before pooled validation reporting")
    selected = pd.read_csv(selected_path)
    chosen = selected[
        (selected.stage == "s6-b") & (selected.source == "D1_D2")
        & (selected.status == "selected")
    ]
    rows = []
    for horizon, group in chosen.groupby("horizon_min", sort=True):
        data = load_group("D1_D2", 3, int(horizon))
        x, y = arrays(data["inner_train"], data["features"])
        xv, yv = arrays(data["validation"], data["features"])
        for item in group.itertuples(index=False):
            config = json.loads(item.selected_parameters_json)
            pred, elapsed, logs, _ = train_predict(
                item.model, config, x, y, xv, 3,
            )
            breakdown = metrics_by_dataset(data["validation"], pred)
            overall = metrics(yv, pred)
            if (
                abs(overall["MAE"] - float(item.validation_MAE)) > 1e-5
                or abs(overall["RMSE"] - float(item.validation_RMSE)) > 1e-5
            ):
                raise ValueError(
                    f"Pooled validation breakdown does not reproduce selection score for "
                    f"{item.model}/{horizon}"
                )
            rows.append({
                "source": "D1_D2", "feature_count": 3, "horizon_min": int(horizon),
                "model": item.model, "candidate_id": item.candidate_id,
                "training_samples": len(data["inner_train"]),
                "validation_samples": len(data["validation"]),
                "fit_seconds": elapsed,
                "validation_MAE_sample_weighted": overall["MAE"],
                "validation_RMSE_sample_weighted": overall["RMSE"],
                "validation_metrics_by_dataset_json": json_dump(breakdown),
                "optimizer_updates": sum(v.get("optimizer_updates", 0) for v in logs),
            })
        del x, y, xv, yv, data
        gc.collect()
    breakdown = pd.DataFrame(rows)
    atomic_csv(breakdown, S6 / "pooled_validation_breakdown.csv")

    lookup = {
        row.candidate_id: row.validation_metrics_by_dataset_json
        for row in breakdown.itertuples(index=False)
    }
    if "validation_metrics_by_dataset_json" not in selected.columns:
        selected["validation_metrics_by_dataset_json"] = "{}"
    selected.loc[
        selected.candidate_id.isin(lookup), "validation_metrics_by_dataset_json"
    ] = selected.loc[
        selected.candidate_id.isin(lookup), "candidate_id"
    ].map(lookup)
    atomic_csv(selected, selected_path)
    atomic_json(selected.to_dict("records"), S6 / "selected_parameters.json")
    atomic_json(
        selected[selected.stage.eq("s6-b")].to_dict("records"),
        S6 / "selected_parameters_s6-b.json",
    )


def write_environment():
    import sys
    lines = [
        f"python={platform.python_version()}",
        f"executable={sys.executable}",
        f"platform={platform.platform()}",
        f"numpy={np.__version__}", f"pandas={pd.__version__}",
        f"scikit_learn={sklearn.__version__}", f"torch={torch.__version__}",
        f"xgboost={importlib.metadata.version('xgboost')}",
        f"lightgbm={importlib.metadata.version('lightgbm')}",
        f"threads={THREADS}", f"seed={SEED}", "device=cpu",
    ]
    (OUT / "environment.txt").write_text("\n".join(lines) + "\n")


def write_parameter_defaults():
    parameters = {
        "common": {
            "seed": SEED, "threads": THREADS, "device": "cpu",
            "training_rule": "fit preprocessing and estimators on inner-train rows only",
        },
        "LR": {"pipeline": ["StandardScaler", "LinearRegression"],
               "default": {"fit_intercept": True}},
        "PR": {"pipeline": ["StandardScaler", "PolynomialFeatures", "LinearRegression"],
               "default": {"degree": 2, "include_bias": False, "fit_intercept": True}},
        "LaR": {"pipeline": ["StandardScaler", "Lasso"],
                "default": {"alpha": 0.01, "max_iter": 5000, "tol": 0.0001,
                            "selection": "cyclic"}},
        "RR": {"pipeline": ["StandardScaler", "Ridge"],
               "default": {"alpha": 1.0, "solver": "auto", "tol": 0.0001}},
        "XGB": {
            "default": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
                        "subsample": 0.8, "colsample_bytree": 1.0,
                        "objective": "reg:squarederror", "tree_method": "hist",
                        "n_jobs": THREADS, "random_state": SEED, "device": "cpu"},
        },
        "Delta XGBoost": {
            "default": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
                        "subsample": 0.8, "colsample_bytree": 1.0,
                        "objective": "reg:squarederror", "tree_method": "hist",
                        "n_jobs": THREADS, "random_state": SEED, "device": "cpu"},
            "target": "target_temp - server_temp; add current server_temp at inference",
        },
        "LGBM": {
            "default": {"objective": "regression", "n_estimators": 200,
                        "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1,
                        "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
                        "colsample_bytree": 1.0, "random_state": SEED,
                        "n_jobs": THREADS, "verbosity": -1, "deterministic": True,
                        "force_col_wise": True},
        },
        "RF": {
            "default": {"n_estimators": 50, "max_depth": 12, "min_samples_leaf": 5,
                        "max_features": 1.0, "bootstrap": True, "max_samples": 0.5,
                        "criterion": "squared_error", "n_jobs": THREADS,
                        "random_state": SEED},
        },
        "DT": {
            "default": {"max_depth": 12, "min_samples_leaf": 5,
                        "criterion": "squared_error", "splitter": "best",
                        "random_state": SEED},
        },
        "CNN": {
            "architecture": "Conv1d(F,32,1)-ReLU-Conv1d(32,16,1)-ReLU-Flatten-Linear(16,1)",
            "sequence_length": 1, "batch_size": 4096, "epochs": 5,
            "learning_rate": 0.001, "optimizer": "Adam", "loss": "MSE",
            "scalers": "StandardScaler on inputs and targets, fit on training rows only",
        },
        "RNN-LSTM": {
            "architecture": "LSTM(input=F,hidden=32,layers=1)-Linear(32,1)",
            "sequence_length": 1, "batch_size": 4096, "epochs": 5,
            "learning_rate": 0.001, "optimizer": "Adam", "loss": "MSE",
            "scalers": "StandardScaler on inputs and targets, fit on training rows only",
        },
        "search_inheritance": (
            "Candidate JSON contains tuned parameters only; all omitted settings retain "
            "the model default documented above."
        ),
    }
    atomic_json(parameters, S6 / "model_parameter_defaults.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True,
                        choices=["s5", "s6-a", "s6-b", "pooled-breakdown", "final-tests"])
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    parser.add_argument("--sources", nargs="+",
                        choices=["Lavoisier", "D1", "D2", "D1_D2"],
                        default=["Lavoisier", "D1", "D2", "D1_D2"])
    parser.add_argument("--feature-counts", nargs="+", type=int, choices=[3, 4], default=[3, 4])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    global RUN_HORIZONS, RUN_FEATURE_COUNTS, RUN_SOURCES, RESUME
    RUN_HORIZONS = args.horizons
    RUN_FEATURE_COUNTS = args.feature_counts
    RUN_SOURCES = args.sources
    RESUME = args.resume
    OUT.mkdir(parents=True, exist_ok=True)
    write_environment()
    write_parameter_defaults()
    if args.phase == "s5":
        run_s5()
    elif args.phase in ("s6-a", "s6-b"):
        run_s6(args.phase)
    elif args.phase == "pooled-breakdown":
        run_pooled_validation_breakdown()
    elif args.phase == "final-tests":
        run_final_tests()


if __name__ == "__main__":
    main()
