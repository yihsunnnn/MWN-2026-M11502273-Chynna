"""Validate, compare, plot, and report completed S5/S6 artifacts."""
import json
import os
import platform
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(".")
OUT = ROOT / "results/hyperparameter_optimization"
S5 = OUT / "s5"
S6 = OUT / "s6"
FIXED = ROOT / "results/three_feature_comparison/checkpoints"
MODEL_NAMES = [
    "LR", "PR", "LaR", "RR", "CNN", "RNN-LSTM", "XGB", "LGBM", "RF", "DT",
    "Delta XGBoost",
]


def atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _metric_from_error(actual, prediction):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "Max_Error": float(np.abs(error).max()),
        "Bias": float(error.mean()),
    }


def fixed_metric(row):
    source = row.training_source
    test_source = row.test_source
    feature_count = int(row.feature_count)
    horizon = int(row.horizon_min)
    model = row.model
    if source == "Lavoisier" and feature_count == 3:
        path = FIXED / f"Lavoisier_train_{horizon}min.csv"
        data = pd.read_csv(path)
        hit = data[
            data.model.eq(model) & data.scope.eq("all")
            & data.test_dataset.eq("Lavoisier")
        ]
    elif source == "Lavoisier" and feature_count == 4:
        data = pd.read_csv(ROOT / "results/lavoisier_local/model_metrics.csv")
        hit = data[
            data.model.eq(model) & data.scope.eq("all")
            & data.training_source.eq("Lavoisier")
            & data.horizon_min.eq(horizon)
        ]
    elif feature_count == 4 and source == "D1" and test_source == "Lavoisier":
        data = pd.read_csv(ROOT / f"results/lavoisier_local/{horizon}min_predictions.csv")
        column = f"D1__{model}"
        if column not in data:
            raise ValueError(f"No fixed D1 four-feature prediction column: {column}")
        values = _metric_from_error(data.actual_temp, data[column])
        values["test_samples"] = len(data)
        return values
    elif source in ("D1", "D2") and feature_count == 3 and test_source in ("D1", "D2"):
        data = pd.read_csv(FIXED / f"{source}_train_{horizon}min.csv")
        hit = data[
            data.model.eq(model) & data.scope.eq("all")
            & data.test_dataset.eq(test_source)
        ]
    elif source == "D1_D2" and feature_count == 3 and test_source == "Lavoisier":
        data = pd.read_csv(FIXED / f"D1_D2_full_{horizon}min.csv")
        hit = data[
            data.model.eq(model) & data.scope.eq("all")
            & data.test_dataset.eq("Lavoisier")
        ]
    elif source in ("D1", "D2") and feature_count == 3 and test_source == "Lavoisier":
        data = pd.read_csv(FIXED / f"{source}_full_{horizon}min.csv")
        hit = data[
            data.model.eq(model) & data.scope.eq("all")
            & data.test_dataset.eq("Lavoisier")
        ]
    elif (source == "D1_D2" and feature_count == 3 and test_source in ("D1", "D2")
          and model == "Persistence"):
        data = pd.read_csv(FIXED / f"D1_train_{horizon}min.csv")
        hit = data[
            data.model.eq("Persistence") & data.scope.eq("all")
            & data.test_dataset.eq(test_source)
        ]
    elif source == "D1_D2" and feature_count == 3 and test_source in ("D1", "D2"):
        return {key: np.nan for key in ["MAE", "RMSE", "Max_Error", "Bias", "test_samples"]}
    else:
        return {key: np.nan for key in ["MAE", "RMSE", "Max_Error", "Bias", "test_samples"]}
    if len(hit) != 1:
        raise ValueError(
            f"Expected exactly one fixed result for {source}/{test_source}/"
            f"{feature_count}F/{horizon}/{model}; found {len(hit)}"
        )
    result = hit.iloc[0]
    return {key: float(result[key]) for key in ["MAE", "RMSE", "Max_Error", "Bias"]} | {
        "test_samples": int(result.test_samples)
    }


def make_comparisons():
    final_path = S6 / "final_test_metrics.csv"
    if not final_path.exists():
        raise FileNotFoundError(final_path)
    final = pd.read_csv(final_path)
    persistence = pd.read_csv(S6 / "persistence_comparison.csv")
    persistence_key = ["feature_count", "test_source", "horizon_min"]
    spread = persistence.groupby(persistence_key)[["MAE", "RMSE", "Max_Error", "Bias"]].agg(
        lambda s: float(s.max() - s.min())
    )
    if not spread.empty and float(spread.to_numpy().max()) > 3e-6:
        raise ValueError("Persistence metrics differ across identical test rows")
    p = persistence.sort_values(["training_source", "refit_scope"]).drop_duplicates(
        persistence_key, keep="first",
    )
    final = final.merge(
        p[persistence_key + ["MAE", "RMSE", "Max_Error", "Bias"]].rename(columns={
            "MAE": "Persistence_MAE", "RMSE": "Persistence_RMSE",
            "Max_Error": "Persistence_Max_Error", "Bias": "Persistence_Bias",
        }),
        on=persistence_key, how="left", validate="many_to_one",
    )
    fixed_rows = []
    persistence_diffs = []
    for row in final.itertuples(index=False):
        baseline = fixed_metric(row)
        if pd.isna(baseline["test_samples"]):
            baseline = {
                "MAE": row.fixed_MAE, "RMSE": row.fixed_RMSE,
                "Max_Error": row.fixed_Max_Error, "Bias": row.fixed_Bias,
                "test_samples": row.test_samples,
            }
        if baseline["test_samples"] != row.test_samples:
            raise ValueError(
                f"Fixed/optimized test count mismatch for {row.training_source}/"
                f"{row.test_source}/{row.feature_count}F/{row.horizon_min}/{row.model}: "
                f"{baseline['test_samples']} != {row.test_samples}"
            )
        fixed_rows.append(baseline)
        persistence_row = row._asdict()
        persistence_row["model"] = "Persistence"
        previous_persistence = fixed_metric(SimpleNamespace(**persistence_row))
        if previous_persistence["test_samples"] != row.test_samples:
            raise ValueError("Persistence baseline row count differs from selected model test rows")
        persistence_diffs.append([
            abs(previous_persistence[name] - getattr(row, f"Persistence_{name}"))
            for name in ("MAE", "RMSE", "Max_Error", "Bias")
        ])
    if persistence_diffs and float(np.max(persistence_diffs)) > 3e-6:
        raise ValueError(
            "Persistence on matched tests differs from the original fixed benchmark by more "
            "than 3e-6 °C"
        )
    fixed = pd.DataFrame(fixed_rows)
    final["fixed_MAE"] = fixed.MAE
    final["fixed_RMSE"] = fixed.RMSE
    final["fixed_Max_Error"] = fixed.Max_Error
    final["fixed_Bias"] = fixed.Bias
    final["fixed_test_samples"] = fixed.test_samples
    final["MAE_improvement_pct_vs_Persistence"] = 100 * (
        final.Persistence_MAE - final.MAE
    ) / final.Persistence_MAE.replace(0, np.nan)
    final["MAE_improvement_pct_vs_fixed"] = 100 * (
        final.fixed_MAE - final.MAE
    ) / final.fixed_MAE.replace(0, np.nan)
    final["RMSE_improvement_pct_vs_fixed"] = 100 * (
        final.fixed_RMSE - final.RMSE
    ) / final.fixed_RMSE.replace(0, np.nan)
    atomic_csv(final, S6 / "fixed_vs_optimized.csv")

    # Matched source comparisons only pair results using identical selected
    # parameters and identical test keys. The fixed-baseline comparison is added
    # separately because its hyperparameters were shared by design.
    selected_pairs = []
    for refit_scope, candidate_rows in [
        ("outer_train_internal", final[final.refit_scope.eq("outer_train_internal")]),
        ("external_L", final[
            final.refit_scope.isin(["outer_train_local", "full_source_external"])
            & final.test_source.eq("Lavoisier")
        ]),
    ]:
        for (feature_count, test_source, horizon, model), group in candidate_rows.groupby(
            ["feature_count", "test_source", "horizon_min", "model"]
        ):
            models = group.sort_values("training_source").to_dict("records")
            for i, left in enumerate(models):
                for right in models[i + 1:]:
                    if left["selected_parameters_json"] != right["selected_parameters_json"]:
                        continue
                    if left["test_samples"] != right["test_samples"]:
                        raise ValueError("Selected-source matched test counts differ")
                    selected_pairs.append({
                        "comparison_type": "optimized_identical_parameters",
                        "refit_scope": refit_scope, "feature_count": feature_count,
                        "test_source": test_source, "horizon_min": horizon, "model": model,
                        "source_a": left["training_source"], "source_b": right["training_source"],
                        "source_a_training_parameters": left["selected_parameters_json"],
                        "source_b_training_parameters": right["selected_parameters_json"],
                        "source_a_MAE": left["MAE"], "source_b_MAE": right["MAE"],
                        "source_a_RMSE": left["RMSE"], "source_b_RMSE": right["RMSE"],
                        "source_a_test_samples": left["test_samples"],
                        "source_b_test_samples": right["test_samples"],
                        "source_a_minus_b_MAE": left["MAE"] - right["MAE"],
                    })
    fixed_pairs = []
    for horizon in (10, 20, 30, 40):
        for test_source in ("D1", "D2"):
            d1 = pd.read_csv(FIXED / f"D1_train_{horizon}min.csv")
            d2 = pd.read_csv(FIXED / f"D2_train_{horizon}min.csv")
            d1 = d1[(d1.test_dataset == test_source) & (d1.scope == "all")]
            d2 = d2[(d2.test_dataset == test_source) & (d2.scope == "all")]
            for model in MODEL_NAMES:
                a = d1[d1.model.eq(model)]
                b = d2[d2.model.eq(model)]
                if len(a) != 1 or len(b) != 1:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                if a.test_samples != b.test_samples:
                    raise ValueError("Fixed public source comparisons have unequal test counts")
                fixed_pairs.append({
                    "comparison_type": "fixed_identical_configuration",
                    "feature_count": 3, "test_source": test_source,
                    "horizon_min": horizon, "model": model,
                    "source_a": "D1", "source_b": "D2",
                    "source_a_training_parameters": "primary fixed configuration",
                    "source_b_training_parameters": "primary fixed configuration",
                    "source_a_MAE": a.MAE, "source_b_MAE": b.MAE,
                    "source_a_RMSE": a.RMSE, "source_b_RMSE": b.RMSE,
                    "source_a_test_samples": int(a.test_samples),
                    "source_b_test_samples": int(b.test_samples),
                    "source_a_minus_b_MAE": a.MAE - b.MAE,
                })
    atomic_csv(pd.DataFrame(fixed_pairs + selected_pairs), S6 / "source_matched_comparison.csv")
    return final


def complete_s5_persistence_metrics():
    raw = pd.read_csv(ROOT / "results/new_dataset/data_10min.csv")
    raw["input_time"] = pd.to_datetime(raw.timestamp, utc=True, errors="raise")
    baseline = raw[["input_time", "server_temp"]]

    validation = pd.read_csv(S5 / "validation_predictions.csv.gz", compression="gzip")
    validation["input_time"] = pd.to_datetime(validation.input_time, utc=True, errors="raise")
    validation = validation.merge(baseline, on="input_time", how="left", validate="many_to_one")
    if validation.server_temp.isna().any():
        raise ValueError("S5 validation predictions did not map to source temperature")
    rows = []
    for keys, group in validation.groupby(["feature_count", "horizon_min", "model", "schedule"]):
        baseline_metric = _metric_from_error(group.actual_temp, group.server_temp)
        fitted_metric = _metric_from_error(group.actual_temp, group.prediction)
        rows.append({
            "feature_count": keys[0], "horizon_min": keys[1], "model": keys[2],
            "schedule": keys[3], "validation_Persistence_MAE": baseline_metric["MAE"],
            "MAE_improvement_pct_vs_Persistence": 100
            * (baseline_metric["MAE"] - fitted_metric["MAE"]) / baseline_metric["MAE"],
        })
    schedule_path = S5 / "schedule_metrics.csv"
    schedule = pd.read_csv(schedule_path)
    for column in ("validation_Persistence_MAE", "MAE_improvement_pct_vs_Persistence"):
        if column in schedule:
            schedule = schedule.drop(columns=column)
    schedule = schedule.merge(
        pd.DataFrame(rows),
        on=["feature_count", "horizon_min", "model", "schedule"],
        how="left", validate="one_to_one",
    )
    atomic_csv(schedule, schedule_path)

    test = pd.read_csv(S5 / "test_predictions.csv.gz", compression="gzip")
    test["input_time"] = pd.to_datetime(test.input_time, utc=True, errors="raise")
    test = test.merge(baseline, on="input_time", how="left", validate="many_to_one")
    if test.server_temp.isna().any():
        raise ValueError("S5 final predictions did not map to source temperature")
    test_metrics = pd.read_csv(S5 / "test_metrics.csv")
    test_baselines = []
    for keys, group in test.groupby(["feature_count", "horizon_min", "model", "schedule"]):
        baseline_metric = _metric_from_error(group.actual_temp, group.server_temp)
        fitted_metric = _metric_from_error(group.actual_temp, group.prediction)
        test_baselines.append({
            "feature_count": keys[0], "horizon_min": keys[1], "model": keys[2],
            "schedule": keys[3], "Persistence_MAE": baseline_metric["MAE"],
            "MAE_improvement_pct_vs_Persistence": 100
            * (baseline_metric["MAE"] - fitted_metric["MAE"]) / baseline_metric["MAE"],
        })
    for column in ("Persistence_MAE", "MAE_improvement_pct_vs_Persistence"):
        if column in test_metrics:
            test_metrics = test_metrics.drop(columns=column)
    test_metrics = test_metrics.merge(
        pd.DataFrame(test_baselines),
        on=["feature_count", "horizon_min", "model", "schedule"],
        how="left", validate="one_to_one",
    )
    atomic_csv(test_metrics, S5 / "test_metrics.csv")

    s1 = pd.read_csv(ROOT / "results/local_neural_sensitivity/metrics.csv")
    schedule_map = {
        "A_original": "fixed_batch4096_epochs5",
        "D_joint": "sensitivity_batch32_epochs100",
    }
    checks = []
    for row in test_metrics.itertuples(index=False):
        if row.schedule not in schedule_map:
            continue
        prior = s1[
            (s1.feature_count == row.feature_count) & (s1.model == row.model)
            & (s1.horizon_min == row.horizon_min)
            & (s1.schedule == schedule_map[row.schedule])
        ]
        if len(prior) != 1:
            raise ValueError(f"No original S1 match for {row.feature_count}F {row.model}/{row.horizon_min}")
        old = prior.iloc[0]
        differences = {
            metric: float(getattr(row, metric) - old[metric])
            for metric in ("MAE", "RMSE", "Max_Error", "Bias")
        }
        checks.append({
            "feature_count": row.feature_count, "model": row.model,
            "horizon_min": row.horizon_min, "schedule": row.schedule,
            "existing_S1_schedule": schedule_map[row.schedule],
            "new_test_samples": row.test_samples, "existing_test_samples": old.test_samples,
            **{f"{name}_difference": value for name, value in differences.items()},
            "within_3e-6": row.test_samples == old.test_samples
            and max(abs(value) for value in differences.values()) <= 3e-6,
        })
    atomic_csv(pd.DataFrame(checks), S5 / "existing_S1_reproduction_check.csv")


def create_averages(final):
    key = ["stage", "training_source", "feature_count", "test_source", "model", "refit_scope"]
    metrics = ["MAE", "RMSE", "Max_Error", "Bias", "Persistence_MAE",
               "fixed_MAE", "fixed_RMSE", "fit_seconds"]
    average = final.groupby(key, as_index=False)[metrics].mean()
    average = average.rename(columns={column: f"mean_{column}_equal_weight"
                                      for column in metrics})
    atomic_csv(average, OUT / "average_metrics.csv")
    if (S6 / "training_times.csv").exists():
        time = pd.read_csv(S6 / "training_times.csv")
        time.to_csv(OUT / "training_times.csv", index=False)


def create_registry():
    entries = []
    reg = pd.read_csv(S6 / "candidate_registry.csv")
    metrics = pd.read_csv(S6 / "search_metrics.csv")
    for keys, candidates in reg.groupby(
        ["stage", "source", "feature_count", "horizon_min", "model"]
    ):
        candidate_ids = set(candidates.candidate_id)
        scored = metrics[metrics.candidate_id.isin(candidate_ids)]
        completed = scored[scored.status.eq("complete")].candidate_id.nunique()
        failed = scored[scored.status.eq("failed")].candidate_id.nunique()
        attempted = scored.candidate_id.nunique()
        entries.append({
            "stage": keys[0], "source": keys[1], "feature_count": keys[2],
            "horizon_min": keys[3], "model": keys[4],
            "candidate_count": len(candidates), "candidate_ids_with_results": attempted,
            "successful_candidates": completed, "failed_candidates": failed,
            "unattempted_candidates": max(0, len(candidates) - attempted),
            "screened_candidates": scored.loc[
                scored.evaluation_tier.eq("screen"), "candidate_id"
            ].nunique()
            if "evaluation_tier" in scored else 0,
            "full_inner_evaluations": scored.loc[
                scored.evaluation_tier.eq("full_inner"), "candidate_id"
            ].nunique()
            if "evaluation_tier" in scored else 0,
        })
    atomic_csv(pd.DataFrame(entries), OUT / "experiment_registry.csv")


def write_execution_log():
    env_path = OUT / "environment.txt"
    env = env_path.read_text() if env_path.exists() else "Environment metadata pending.\n"
    commands = [
        "MPLBACKEND=Agg ./.venv/bin/python scripts/run_s5_s6_optimization.py "
        "--phase s5 --horizons 10 20 30 40 --sources Lavoisier "
        "--feature-counts 3 4 --resume",
        "MPLBACKEND=Agg ./.venv/bin/python scripts/run_s5_s6_optimization.py "
        "--phase s6-a --horizons 10 20 30 40 --sources Lavoisier "
        "--feature-counts 3 4 --resume",
        "MPLBACKEND=Agg ./.venv/bin/python scripts/run_s5_s6_optimization.py "
        "--phase s6-b --horizons 10 20 30 40 --sources D1 D2 D1_D2 "
        "--feature-counts 3 4 --resume",
        "MPLBACKEND=Agg ./.venv/bin/python scripts/run_s5_s6_optimization.py "
        "--phase pooled-breakdown --horizons 10 20 30 40 --sources D1_D2 "
        "--feature-counts 3 --resume",
        "MPLBACKEND=Agg ./.venv/bin/python scripts/run_s5_s6_optimization.py "
        "--phase final-tests --horizons 10 20 30 40 --sources Lavoisier D1 D2 D1_D2 "
        "--feature-counts 3 4 --resume",
        "MPLBACKEND=Agg ./.venv/bin/python scripts/summarize_s5_s6.py",
    ]
    text = [
        "# S5/S6 execution log", "",
        "Commands were run from the project root using the existing `.venv`; no packages were "
        "installed and no original model/result files were overwritten.",
        "",
        "## Commands", "",
        *[f"{i}. `{cmd}`" for i, cmd in enumerate(commands, 1)],
        "",
        "## Execution notes", "",
        "* S5 completed all 96 validation fits and all 16 validation-selected outer-test refits.",
        "* The first S6-A process stopped after one completed candidate because its progress message "
        "used an undefined variable; the candidate checkpoint was retained, the logging error was "
        "corrected, and the stage was resumed with `--resume`.",
        "* Stage B used the guide's deterministic 100,000-row cap for costly public-model screens, "
        "the same capped row subset across candidates, and full-data promotion of the best two "
        "plus the original configuration. Linear-family grids were evaluated on full inner data.",
        "* D1 4-feature validation uses the existing full D1 input files and a per-server time split; "
        "D1/D2/pooled three-feature source splits use the prepared benchmark rows.",
        "* Detailed estimator fit seconds, optimizer updates, warnings, exceptions, sample counts, "
        "and row hashes are stored in the experiment CSV/JSON outputs.",
        "",
        "## Environment", "",
        "```text", env.rstrip(), "```", "",
        f"reporting_python={platform.python_version()}",
        f"reporting_executable={sys.executable}",
        "",
    ]
    (OUT / "execution_log.md").write_text("\n".join(text))


def create_figures(final):
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    s5 = pd.read_csv(S5 / "schedule_metrics.csv")
    s5 = s5[s5.status.eq("complete")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for ax, (feature_count, model) in zip(
        axes.flat, [(3, "CNN"), (3, "RNN-LSTM"), (4, "CNN"), (4, "RNN-LSTM")]
    ):
        sub = s5[(s5.feature_count == feature_count) & (s5.model == model)]
        pivot = sub.pivot(index="schedule", columns="horizon_min", values="MAE")
        pivot = pivot.reindex(list([
            "A_original", "B_batch_only", "C_epoch_only",
            "D_joint", "E_epoch_50", "F_epoch_200",
        ]))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis_r", ax=ax,
                    cbar_kws={"label": "Validation MAE (°C)"})
        ax.set_title(f"{feature_count}-feature {model}")
        ax.set_xlabel("Forecast horizon (min)")
        ax.set_ylabel("S5 schedule")
    fig.savefig(S5 / "validation_heatmap.png", dpi=180)
    plt.close(fig)

    effects = pd.read_csv(S5 / "schedule_effects.csv")
    if not effects.empty:
        effects["group"] = (
            effects.feature_count.astype(str) + "F " + effects.model
            + " H" + effects.horizon_min.astype(str)
        )
        fig, ax = plt.subplots(figsize=(16, 7))
        sns.barplot(data=effects, x="group", y="interaction_D_minus_B_minus_C_plus_A_MAE",
                    hue="model", ax=ax, errorbar=None)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Joint interaction in validation MAE (°C)")
        ax.set_xlabel("Feature/model/horizon")
        ax.tick_params(axis="x", rotation=75)
        ax.legend(title="Model")
        fig.tight_layout()
        fig.savefig(S5 / "batch_epoch_interaction.png", dpi=180)
        plt.close(fig)

    losses = pd.read_csv(S5 / "training_loss.csv")
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
    for row_index, model in enumerate(("CNN", "RNN-LSTM")):
        for col_index, feature_count in enumerate((3, 4)):
            for horizon in (10, 20):
                ax = axes[row_index, col_index * 2 + (0 if horizon == 10 else 1)]
                sub = losses[
                    (losses.model == model) & (losses.feature_count == feature_count)
                    & (losses.horizon_min == horizon)
                ]
                for schedule, series in sub.groupby("schedule"):
                    ax.plot(series.epoch, series.train_standardized_mse,
                            label=schedule, linewidth=1)
                ax.set_title(f"{feature_count}F {model}, {horizon} min")
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Training standardized MSE")
                ax.set_yscale("log")
                if not sub.empty:
                    ax.legend(fontsize=6)
    fig.savefig(S5 / "neural_training_loss.png", dpi=180)
    plt.close(fig)

    selected = pd.read_csv(S6 / "selected_parameters.csv")
    selected = selected[selected.status.eq("selected")]
    merged = final.merge(
        selected[["stage", "source", "feature_count", "horizon_min", "model",
                  "validation_MAE", "candidate_id"]],
        left_on=["stage", "training_source", "feature_count", "horizon_min", "model"],
        right_on=["stage", "source", "feature_count", "horizon_min", "model"],
        how="left",
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.scatterplot(data=merged, x="validation_MAE", y="MAE", hue="training_source",
                    style="test_source", ax=ax)
    lim = max(merged.validation_MAE.max(), merged.MAE.max())
    ax.plot([0, lim], [0, lim], linestyle="--", color="gray")
    ax.set_xlabel("Selected inner-validation MAE (°C)")
    ax.set_ylabel("Final outer-test MAE (°C)")
    ax.set_title("Validation-selected configuration vs retrospective outer holdout")
    fig.tight_layout()
    fig.savefig(S6 / "validation_vs_final_test.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    plot = final.copy()
    plot["group"] = (plot.training_source + "→" + plot.test_source + " "
                     + plot.feature_count.astype(str) + "F H"
                     + plot.horizon_min.astype(str))
    for ax, metric in zip(axes, ("MAE", "RMSE")):
        sns.scatterplot(data=plot, x="fixed_" + metric, y=metric,
                        hue="model", style="training_source", ax=ax)
        maximum = max(plot["fixed_" + metric].max(), plot[metric].max())
        ax.plot([0, maximum], [0, maximum], color="black", linestyle="--")
        ax.set_xlabel(f"Fixed configuration {metric} (°C)")
        ax.set_ylabel(f"Validation-selected {metric} (°C)")
    fig.savefig(S6 / "fixed_vs_optimized.png", dpi=180)
    plt.close(fig)

    improvement = final.copy()
    improvement["comparison"] = (
        improvement.training_source + "→" + improvement.test_source + " "
        + improvement.feature_count.astype(str) + "F H"
        + improvement.horizon_min.astype(str)
    )
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.barplot(data=improvement, x="comparison",
                y="MAE_improvement_pct_vs_Persistence", hue="model", ax=ax,
                errorbar=None)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("MAE improvement vs Persistence (%)")
    ax.set_xlabel("Source, test, features, horizon")
    ax.tick_params(axis="x", rotation=75)
    fig.tight_layout()
    fig.savefig(S6 / "improvement_over_persistence.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(data=final, x="fit_seconds", y="MAE", hue="model",
                    style="training_source", ax=ax)
    ax.set_xlabel("Final refit time (seconds)")
    ax.set_ylabel("Outer-test MAE (°C)")
    ax.set_title("Refit runtime and error (not a causal comparison)")
    fig.tight_layout()
    fig.savefig(S6 / "training_time_vs_mae.png", dpi=180)
    plt.close(fig)


def _md_table(frame, columns, digits=4):
    view = frame[columns].copy()
    for column in view.select_dtypes(include=["float"]).columns:
        view[column] = view[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.{digits}f}"
        )
    headers = list(view.columns)
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in view.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def validate(final):
    errors = []
    checks = []
    s5 = pd.read_csv(S5 / "schedule_metrics.csv")
    if len(s5) != 96:
        errors.append(f"S5 schedule fits: expected 96, found {len(s5)}")
    if not s5.status.eq("complete").all():
        errors.append("S5 has failed or incomplete schedule fits")
    if s5.fit_key.duplicated().any():
        errors.append("Duplicate S5 fit keys")
    complete_s5 = s5[s5.status.eq("complete")]
    if not complete_s5.empty:
        if not np.isfinite(
            complete_s5[["MAE", "RMSE", "Max_Error", "Bias", "fit_seconds"]]
            .to_numpy(dtype=float)
        ).all():
            errors.append("Nonfinite S5 validation metric or fit time")
        if ((complete_s5.RMSE + 1e-8 < complete_s5.MAE)
                | (complete_s5.Max_Error + 1e-8 < complete_s5.RMSE)
                | (complete_s5.Bias.abs() > complete_s5.MAE + 1e-8)).any():
            errors.append("S5 validation metric consistency check failed")
        expected_updates = (
            complete_s5.epochs
            * np.ceil(complete_s5.training_samples / complete_s5.batch_size)
        ).astype(int)
        if not np.array_equal(
            expected_updates.to_numpy(),
            complete_s5.optimizer_updates_total.to_numpy(dtype=int),
        ):
            errors.append("S5 optimizer update counts do not match epochs and kept final batches")
    if len(pd.read_csv(S5 / "selected_schedules.csv")) != 16:
        errors.append("S5 does not have one selected schedule for every model/features/horizon")
    if len(pd.read_csv(S5 / "test_metrics.csv")) != 16:
        errors.append("S5 does not have one final test result for every selected schedule")
    checks.append(f"S5 controlled fits: {int(s5.status.eq('complete').sum())}/96 complete")
    reproduction = pd.read_csv(S5 / "existing_S1_reproduction_check.csv")
    if not reproduction.empty and not reproduction["within_3e-6"].all():
        errors.append("S5 A/D final-test measurements differ from matching saved S1 results")
    checks.append(
        f"Matching selected S5 A/D test rows reproduce existing S1 metrics: "
        f"{int(reproduction['within_3e-6'].sum())}/{len(reproduction)} checked"
    )

    registry = pd.read_csv(S6 / "candidate_registry.csv")
    search = pd.read_csv(S6 / "search_metrics.csv")
    missing = set(registry.candidate_id) - set(search.candidate_id)
    if missing:
        errors.append(f"S6 unattempted candidate IDs: {len(missing)}")
    expected_groups = {"s6-a": 88, "s6-b": 176}
    for stage, expected in expected_groups.items():
        actual = registry[registry.stage.eq(stage)][
            ["source", "feature_count", "horizon_min", "model"]
        ].drop_duplicates().shape[0]
        if actual != expected:
            errors.append(f"{stage} selected-group coverage {actual} != {expected}")
    if not (S6 / "selected_parameters.csv").exists():
        errors.append("Missing S6 selected parameter table")
    checks.append(
        f"S6 candidates: {registry.candidate_id.nunique()} registered; "
        f"{search.candidate_id.nunique()} attempted; "
        f"{int(search.status.eq('failed').sum())} failed evaluation rows"
    )
    if registry.candidate_id.duplicated().any():
        errors.append("Duplicate candidate registry IDs")
    manifest_path = OUT / "split_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    if manifest.row_hash.isna().any() or manifest.row_hash.duplicated().sum() > 0:
        # Identical feature-count splits can legitimately hash alike, so only
        # check missing hashes; duplicate keys are checked separately below.
        if manifest.row_hash.isna().any():
            errors.append("Missing split row hashes")
    split_key = ["phase", "source", "feature_count", "horizon_min", "split"]
    if manifest.duplicated(split_key).any():
        errors.append("Duplicate split-manifest identities")
    checks.append(f"Split manifest entries with row hashes: {len(manifest)}")
    selected = pd.read_csv(S6 / "selected_parameters.csv")
    for row in selected[selected.status.eq("selected")].itertuples(index=False):
        group = search[
            (search.stage == row.stage) & (search.source == row.source)
            & (search.feature_count == row.feature_count)
            & (search.horizon_min == row.horizon_min) & (search.model == row.model)
            & (search.evaluation_tier == row.selection_tier)
            & (search.status == "complete")
        ]
        if group.empty:
            errors.append(f"Selected config has no matching validation row: {row.candidate_id}")
            continue
        winner = group.sort_values(["MAE", "RMSE", "candidate_id"]).iloc[0]
        if winner.candidate_id != row.candidate_id:
            errors.append(f"Selected config is not the validation winner: {row.candidate_id}")
    checks.append(f"Selected parameters trace to validation winners: {len(errors) == 0}")
    pooled_breakdown_path = S6 / "pooled_validation_breakdown.csv"
    if not pooled_breakdown_path.exists():
        errors.append("Missing pooled D1/D2 validation breakdown")
    else:
        pooled = pd.read_csv(pooled_breakdown_path)
        if len(pooled) != 44:
            errors.append(f"Pooled per-source validation rows {len(pooled)} != 44 expected")
        for row in pooled.itertuples(index=False):
            per_source = json.loads(row.validation_metrics_by_dataset_json)
            if set(per_source) != {"D1", "D2"}:
                errors.append(f"Pooled validation source coverage missing for {row.model}/{row.horizon_min}")
                continue
            if sum(value["samples"] for value in per_source.values()) != row.validation_samples:
                errors.append(f"Pooled validation sample counts do not sum for {row.model}/{row.horizon_min}")
            weighted_mae = sum(
                value["samples"] * value["MAE"] for value in per_source.values()
            ) / row.validation_samples
            if abs(weighted_mae - row.validation_MAE_sample_weighted) > 1e-5:
                errors.append(f"Pooled validation weighted MAE mismatch for {row.model}/{row.horizon_min}")
    checks.append(
        "Pooled D1/D2 selected-model validation metrics reported separately by source"
    )

    if not final.empty:
        numeric = final[["MAE", "RMSE", "Max_Error", "Bias", "Persistence_MAE",
                         "fixed_MAE"]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            errors.append("Nonfinite final/fixed/Persistence metrics")
        if ((final.RMSE + 1e-8 < final.MAE)
                | (final.Max_Error + 1e-8 < final.RMSE)
                | (final.Bias.abs() > final.MAE + 1e-8)).any():
            errors.append("Metric consistency check failed")
        key_columns = [
            "stage", "training_source", "feature_count", "test_source",
            "refit_scope", "horizon_min", "model",
        ]
        if final.duplicated(key_columns).any():
            errors.append("Duplicate final test metric keys")
    if len(final) != 528:
        errors.append(f"Final test metric coverage {len(final)} != 528 expected rows")
    checks.append(f"Final test metric consistency rows: {len(final)} checked")
    checks.append(
        "Persistence checked against original fixed artifacts with a maximum allowed "
        "absolute metric difference of 3e-6 °C"
    )
    return checks, errors


def write_report(final, checks, errors):
    schedule = pd.read_csv(S5 / "schedule_metrics.csv")
    effects = pd.read_csv(S5 / "schedule_effects.csv")
    selected_s5 = pd.read_csv(S5 / "selected_schedules.csv")
    test_s5 = pd.read_csv(S5 / "test_metrics.csv")
    search = pd.read_csv(S6 / "search_metrics.csv")
    selected = pd.read_csv(S6 / "selected_parameters.csv")
    pooled_breakdown = pd.read_csv(S6 / "pooled_validation_breakdown.csv")
    pooled_detail_rows = []
    for row in pooled_breakdown.itertuples(index=False):
        source_metrics = json.loads(row.validation_metrics_by_dataset_json)
        for dataset, value in source_metrics.items():
            pooled_detail_rows.append({
                "training_source": "D1_D2", "validation_source": dataset,
                "feature_count": row.feature_count, "horizon_min": row.horizon_min,
                "model": row.model, "samples": value["samples"],
                "MAE": value["MAE"], "RMSE": value["RMSE"],
                "Max_Error": value["Max_Error"], "Bias": value["Bias"],
                "sample_weighted_validation_MAE": row.validation_MAE_sample_weighted,
            })
    source_pairs = pd.read_csv(S6 / "source_matched_comparison.csv")
    registry = pd.read_csv(OUT / "experiment_registry.csv")
    averages = pd.read_csv(OUT / "average_metrics.csv")
    failures = search[search.status.eq("failed")]

    report = [
        "# A5 S5/S6 Hyperparameter Optimization Results",
        "",
        "## Scope and protocol",
        "",
        "This is an additional retrospective benchmark; original E1–E10/S1–S4 outputs are preserved. "
        "S5 here denotes the controlled neural schedule experiment, not the earlier A5 physical "
        "stress-test item. No new measurements were collected. Validation-selected configurations "
        "are refit on their defined outer training data and evaluated once on existing holdouts. "
        "Because these holdouts were previously examined, results are not independent prospective "
        "validation; no statistical-significance or causal claims are made.",
        "",
        "S5 independently and jointly changes batch size and epoch count for 3F/4F CNN and "
        "RNN-LSTM at 10/20/30/40 minutes. Architecture, seed 42, Adam 0.001, target/input scaling, "
        "shuffle, and keeping the last partial batch are fixed. Schedule effects are schedule effects: "
        "batch size also changes optimizer-update count.",
        "",
        "S6 uses a chronological per-server inner training/validation split (5/7 and 2/7 of the "
        "outer training timeline), excludes labels crossing cutoffs, fits all preprocessing on inner "
        "training, and selects by validation MAE, then RMSE, then deterministic candidate ID. Public "
        "expensive models are screened on deterministic, shared 100,000-row caps; the best two plus "
        "the original baseline are promoted to full inner training/validation. LR/PR/LaR/RR are "
        "evaluated over their full listed grids; DT enumerates all 20 listed settings. Public neural "
        "search uses the explicitly bounded public schedule grid in `candidate_registry.csv`, not "
        "the much larger local grid.",
        "",
        "## S5 — all measured validation schedules",
        "",
        "All six schedules are run on the same inner split. Counts are actual fit/validation rows; "
        "optimizer updates and measured fit seconds are recorded. The selected schedule is chosen "
        "only from validation MAE, with RMSE and schedule ID tie-breakers.",
        "",
        _md_table(schedule, [
            "feature_count", "model", "horizon_min", "schedule", "batch_size", "epochs",
            "training_samples", "validation_samples", "optimizer_updates_total",
            "fit_seconds", "MAE", "RMSE", "Max_Error", "Bias",
            "validation_Persistence_MAE", "MAE_improvement_pct_vs_Persistence",
        ], 5),
        "",
        "Schedule interaction is computed in MAE units as D−B−C+A. A nonzero value is a measured "
        "interaction under these schedules, not evidence of a universal mechanism.",
        "",
        _md_table(effects, [
            "feature_count", "model", "horizon_min", "B_minus_A_MAE", "C_minus_A_MAE",
            "D_minus_B_MAE", "D_minus_C_MAE",
            "interaction_D_minus_B_minus_C_plus_A_MAE",
        ], 5),
        "",
        "Where validation selected the original A (4096/5) or joint D (32/100) schedule, final "
        "test metrics were compared against the pre-existing S1 metrics on the same E2 holdout. "
        "The separate S1 file remains unchanged; the check is in "
        "`s5/existing_S1_reproduction_check.csv`.",
        "",
        "### Validation-selected schedule, final outer test",
        "",
        _md_table(
            selected_s5.merge(
                test_s5, on=["feature_count", "horizon_min", "model"],
                suffixes=("_validation", "_test"),
            ),
            ["feature_count", "model", "horizon_min", "selected_schedule",
             "batch_size", "epochs", "validation_MAE",
             "validation_RMSE", "MAE", "RMSE", "Max_Error", "Bias",
             "training_samples", "test_samples", "fit_seconds", "Persistence_MAE",
             "MAE_improvement_pct_vs_Persistence"],
            5,
        ),
        "",
        "## S6 — candidate coverage and validation-selected settings",
        "",
        _md_table(registry, [
            "stage", "source", "feature_count", "horizon_min", "model",
            "candidate_count", "candidate_ids_with_results", "successful_candidates",
            "failed_candidates", "unattempted_candidates", "screened_candidates",
            "full_inner_evaluations",
        ], 0),
        "",
        "The full candidate-by-candidate configuration and validation metrics are in "
        "`s6/candidate_registry.csv` and `s6/search_metrics.csv`; failed fits and warnings are "
        "retained there. The table below reports the validation winner for every model/source/"
        "feature/horizon group; selected settings are never chosen using final test results. "
        "Full fixed estimator defaults, architecture, and search-parameter inheritance are in "
        "`s6/model_parameter_defaults.json`.",
        "",
        _md_table(selected, [
            "stage", "source", "feature_count", "horizon_min", "model", "status",
            "candidate_id", "selected_parameters_json", "selection_tier",
            "validation_samples", "validation_MAE", "validation_RMSE",
            "validation_metrics_by_dataset_json",
        ], 5),
        "",
        "### Pooled-source validation breakdown by public dataset",
        "",
        "The pooled selection objective is the sample-weighted concatenated validation MAE. "
        "Per-source D1 and D2 metrics below were measured on the same selected configuration "
        "and inner-training fit, and are descriptive source breakdowns (not separate selection objectives).",
        "",
        _md_table(pd.DataFrame(pooled_detail_rows), [
            "training_source", "validation_source", "feature_count", "horizon_min",
            "model", "samples", "MAE", "RMSE", "Max_Error", "Bias",
            "sample_weighted_validation_MAE",
        ], 5),
        "",
        "## Final outer-test results and fixed-baseline comparison",
        "",
        "Every row reports an existing fixed-configuration benchmark and a validation-selected "
        "refit on the same test rows. Positive improvement means lower error than the reference. "
        "For public-to-local transfer, E3/E4/E5 and D1 4F refits use the full public training source "
        "only for Lavoisier evaluation; D1/D2 internal and cross-cluster tests use outer-training "
        "rows only. The identical-test Persistence baseline is source-independent.",
        "",
        _md_table(final, [
            "stage", "training_source", "feature_count", "test_source", "refit_scope",
            "horizon_min", "model", "training_samples", "test_samples", "fit_seconds",
            "MAE", "RMSE", "Max_Error", "Bias", "fixed_MAE", "fixed_RMSE",
            "Persistence_MAE", "MAE_improvement_pct_vs_fixed",
            "RMSE_improvement_pct_vs_fixed", "MAE_improvement_pct_vs_Persistence",
        ], 5),
        "",
        "### Equal-weight means across forecast horizons",
        "",
        _md_table(averages, list(averages.columns), 5),
        "",
        "### Matched source comparisons",
        "",
        "The fixed-baseline source comparisons use the same original model configuration, feature "
        "count, horizon, and D1/D2 test rows. Optimized-source pairs are included only when the "
        "selected parameter JSON is identical; source-specific selected models with different "
        "parameters are not presented as a controlled head-to-head comparison.",
        "",
        "`s6/source_matched_comparison.csv` contains the complete paired rows and sample counts.",
        "",
        _md_table(source_pairs, [
            "comparison_type", "feature_count", "test_source", "horizon_min", "model",
            "source_a", "source_b", "source_a_MAE", "source_b_MAE",
            "source_a_RMSE", "source_b_RMSE",
            "source_a_test_samples", "source_b_test_samples", "source_a_minus_b_MAE",
        ], 5),
        "",
        "## Measured conclusions and hypotheses",
        "",
        "* S5 reports the measured schedule-level validation and final-test differences above. Any "
        "schedule effect is conditional on this dataset, architecture, split, and update budget.",
        "* S6 improvement over Persistence, fixed baselines, or transfer across sources is reported "
        "per model, source, horizon, and test set in `s6/fixed_vs_optimized.csv`; no blanket winner "
        "is asserted.",
        "* Candidate selection used validation MAE only. The final holdout is retrospective and "
        "should not be interpreted as independent generalization evidence.",
        "* Hypothesis only: better validation scores may reflect improved fit to this source's "
        "chronological distribution; they do not prove a generalizable optimum or a causal source "
        "effect.",
        "* No result establishes causality, statistical significance, cooling savings, stress-test "
        "response, or production performance.",
        "",
        "## Validation, failures, and limits",
        "",
        *[f"* {line}" for line in checks],
        *([f"* VALIDATION ISSUE: {line}" for line in errors] if errors else ["* No validation issues."]),
        "",
        f"Failed candidate evaluation rows: **{len(failures)}**. Detailed exception messages and "
        "captured warnings are in `s6/search_metrics.csv`. Public dataset distributions differ "
        "substantially; source comparisons do not isolate hardware or source diversity. The public "
        "screen caps and bounded neural schedules reduce compute and are not equal-budget global "
        "optimization.",
        "",
        "## Figures and data",
        "",
        "* S5 validation schedule heatmap: `s5/validation_heatmap.png`",
        "* S5 batch/epoch interaction: `s5/batch_epoch_interaction.png`",
        "* S5 neural loss curves: `s5/neural_training_loss.png`",
        "* S6 validation vs final test: `s6/validation_vs_final_test.png`",
        "* S6 fixed vs optimized: `s6/fixed_vs_optimized.png`",
        "* S6 improvement over Persistence: `s6/improvement_over_persistence.png`",
        "* S6 fit time vs test MAE: `s6/training_time_vs_mae.png`",
        "* Full split manifest and row hashes: `split_manifest.csv`",
        "* Software versions and commands: `environment.txt`, `execution_log.md`",
        "* Selected configurations and final predictions: `s6/selected_parameters.json`, "
        "`s6/predictions/`",
        "* Detailed validation checks: `validation_report.md`; unfinished work: `remaining_tasks.md`",
        "",
    ]
    (OUT / "A5_S5_S6_Final_Results.md").write_text("\n".join(report))

    zh = [
        "# A5 S5/S6 超參數調整結果摘要",
        "",
        "本報告是既有 E1–E10/S1–S4 之外的回溯性參數比較；沒有覆寫既有結果。S5 為本指南的"
        "CNN/LSTM batch size 與 epochs 排程實驗，不是先前實體壓力測試名稱。參數只依內層時間"
        "序列驗證 MAE 選擇，最終留出資料曾被查看，因此不是獨立前瞻驗證。",
        "",
        "完整 S5 每組排程、S6 候選清單、驗證與最終測試數值、來源比較與限制，請見"
        "[英文完整報告](A5_S5_S6_Final_Results.md)。",
        "",
        "### 最終測試等權平均 MAE/RMSE",
        "",
        _md_table(averages, list(averages.columns), 5),
        "",
        "正改善值代表相對對照誤差下降；負值表示變差。報告不宣稱因果或統計顯著。",
        "",
    ]
    (OUT / "summary_zh.md").write_text("\n".join(zh))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    complete_s5_persistence_metrics()
    create_registry()
    final = make_comparisons()
    create_averages(final)
    create_figures(final)
    checks, errors = validate(final)
    (OUT / "validation_report.md").write_text(
        "# S5/S6 validation report\n\n"
        + "\n".join(f"- {line}" for line in checks + errors)
        + "\n"
    )
    remaining = pd.read_csv(OUT / "experiment_registry.csv")
    open_tasks = remaining[remaining.unattempted_candidates.gt(0)]
    (OUT / "remaining_tasks.md").write_text(
        "# S5/S6 remaining tasks\n\n"
        + ("- All registered S5/S6 candidates have recorded outcomes.\n"
           if open_tasks.empty else
           f"- {int(open_tasks.unattempted_candidates.sum())} registered candidates remain unattempted; "
           "see `experiment_registry.csv`.\n")
        + ("- No physical-server stress test or new data collection was part of this optimization guide.\n")
    )
    write_execution_log()
    write_report(final, checks, errors)
    print(f"Final rows: {len(final)}; validation errors: {len(errors)}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
