"""Aggregate verified A5 experiment outputs into tables, figures, and reports."""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
import xgboost
import lightgbm


ROOT = Path(".")
FINAL = ROOT / "results/final_a5"
PRIMARY = ROOT / "results/three_feature_comparison"
HORIZONS = [10, 20, 30, 40]
MODELS = [
    "Persistence", "LR", "PR", "LaR", "RR", "CNN", "RNN-LSTM",
    "XGB", "LGBM", "RF", "DT", "Delta XGBoost",
]
MAIN_EXPERIMENTS = [
    "E1 full", "E1 matched", "E2 local", "E3", "E4", "E5",
    "E6", "E7", "E8", "E9", "E10",
]


def s3_source_name(source):
    return {
        "Lavoisier_train": "Lavoisier_train_sequence",
        "D1_full": "D1_full_sequence_sampled100k",
    }[source]


def existing_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


def markdown_table(frame, columns=None, digits=4):
    if columns is not None:
        frame = frame[columns]
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("—")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.{digits}f}")
            elif isinstance(value, (int, np.integer)):
                values.append(str(value))
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def metric_records():
    rows = []
    e1 = pd.read_csv(ROOT / "results/a4_model_comparison/model_metrics.csv")
    for r in e1.itertuples(index=False):
        rows.append({
            "experiment": "E1 full", "training_source": "D1_full", "test_dataset": "Lavoisier",
            "feature_count": 4, "scope": r.scope, "horizon_min": r.horizon_min,
            "model": r.model, "test_samples": r.test_samples,
            "MAE": r.MAE, "RMSE": r.RMSE, "Max_Error": r.Max_Error, "Bias": r.Bias,
        })
    local = pd.read_csv(ROOT / "results/lavoisier_local/model_metrics.csv")
    for r in local.itertuples(index=False):
        experiment = "E1 matched" if r.training_source == "D1" else "E2 local"
        training_source = "D1_full" if r.training_source == "D1" else "Lavoisier_train"
        rows.append({
            "experiment": experiment, "training_source": training_source,
            "test_dataset": "Lavoisier", "feature_count": 4, "scope": r.scope,
            "horizon_min": r.horizon_min, "model": r.model, "test_samples": r.test_samples,
            "MAE": r.MAE, "RMSE": r.RMSE, "Max_Error": r.Max_Error, "Bias": r.Bias,
        })
    primary = pd.read_csv(PRIMARY / "model_metrics.csv")
    for r in primary.itertuples(index=False):
        rows.append({
            "experiment": r.experiment, "training_source": r.training_source,
            "test_dataset": r.test_dataset, "feature_count": 3, "scope": r.scope,
            "horizon_min": r.horizon_min, "model": r.model, "test_samples": r.test_samples,
            "MAE": r.MAE, "RMSE": r.RMSE, "Max_Error": r.Max_Error, "Bias": r.Bias,
        })
    for path, experiment in [
        (ROOT / "results/history_window_comparison/metrics.csv", "S3"),
        (ROOT / "results/equal_size_comparison/metrics.csv", "S4"),
    ]:
        frame = existing_csv(path)
        for r in frame.itertuples(index=False):
            source = s3_source_name(r.training_source) if experiment == "S3" else r.training_source
            row = {
                "experiment": experiment, "training_source": source,
                "test_dataset": r.test_dataset, "feature_count": 3,
                "scope": getattr(r, "scope", "all"),
                "horizon_min": r.horizon_min,
                "model": r.model, "test_samples": r.test_samples,
                "window_length": getattr(r, "window_length", np.nan),
                "MAE": r.MAE, "RMSE": r.RMSE,
                "Max_Error": r.Max_Error, "Bias": r.Bias,
            }
            rows.append(row)
    result = pd.DataFrame(rows)
    if "window_length" not in result:
        result["window_length"] = np.nan
    if result.duplicated([
        "experiment", "training_source", "test_dataset", "scope",
        "horizon_min", "model", "window_length",
    ]).any():
        raise ValueError("Duplicate rows while aggregating metric sources")
    return result


def timing_records():
    items = []
    for path, source, feature_count in [
        (ROOT / "results/a4_model_comparison/training_summary.csv", "D1_full", 4),
        (ROOT / "results/lavoisier_local/training_summary.csv", "Lavoisier_train", 4),
        (PRIMARY / "training_summary.csv", None, 3),
    ]:
        frame = existing_csv(path)
        if frame.empty:
            continue
        if source is not None:
            frame["training_source"] = source
            frame["experiment"] = "existing E1/E2"
        else:
            frame["experiment"] = "E3-E10 primary"
        frame["feature_count"] = feature_count
        if "window_length" not in frame:
            frame["window_length"] = np.nan
        items.append(frame)
    for path, source_map in [
        (
            ROOT / "results/history_window_comparison/training_times.csv",
            s3_source_name,
        ),
        (
            ROOT / "results/equal_size_comparison/training_times.csv",
            lambda value: value,
        ),
    ]:
        frame = existing_csv(path)
        if frame.empty:
            continue
        frame["training_source"] = frame.training_source.map(source_map)
        frame["feature_count"] = 3
        if "window_length" not in frame:
            frame["window_length"] = np.nan
        items.append(frame)
    timing = pd.concat(items, ignore_index=True, sort=False) if items else pd.DataFrame()
    return timing


def matched_lavoisier(metrics):
    selected = metrics[
        metrics.scope.eq("all")
        & metrics.experiment.isin(["E1 matched", "E2 local", "E3", "E4", "E5", "E10"])
    ].copy()
    keys = ["feature_count", "horizon_min"]
    baseline = selected[selected.model.eq("Persistence")].groupby(keys).MAE.mean()
    d1_reference = selected[
        selected.experiment.isin(["E1 matched", "E3"])
    ].set_index(["feature_count", "horizon_min", "model"]).MAE
    selected["persistence_MAE"] = [
        baseline.get((r.feature_count, r.horizon_min), np.nan)
        for r in selected.itertuples()
    ]
    selected["D1_reference_MAE"] = [
        d1_reference.get((r.feature_count, r.horizon_min, r.model), np.nan)
        for r in selected.itertuples()
    ]
    selected["improvement_vs_persistence_pct"] = (
        100 * (selected.persistence_MAE - selected.MAE) / selected.persistence_MAE.replace(0, np.nan)
    )
    selected["improvement_vs_D1_pct"] = (
        100 * (selected.D1_reference_MAE - selected.MAE) / selected.D1_reference_MAE.replace(0, np.nan)
    )
    means = selected.groupby(
        ["experiment", "training_source", "test_dataset", "feature_count", "model"],
        as_index=False,
    )[[
        "test_samples", "MAE", "RMSE", "Max_Error", "Bias", "persistence_MAE",
        "D1_reference_MAE", "improvement_vs_persistence_pct", "improvement_vs_D1_pct",
    ]].mean()
    means["horizon_min"] = "mean_equal_weight_across_horizons"
    return pd.concat([selected, means], ignore_index=True, sort=False)


def generalization_matrix(primary):
    data = primary[
        primary.scope.eq("all")
        & primary.experiment.isin(["E6", "E7", "E8", "E9"])
    ]
    pairs = [
        ("D1", "E6", "E9", "D1_train", "D2_train"),
        ("D2", "E7", "E8", "D2_train", "D1_train"),
    ]
    output = []
    for test_dataset, same_experiment, cross_experiment, same_source, cross_source in pairs:
        subset = data[data.test_dataset.eq(test_dataset)]
        for horizon in HORIZONS:
            for model in MODELS:
                row = {"test_dataset": test_dataset, "horizon_min": horizon, "model": model}
                for experiment, label in ((same_experiment, "same_cluster"), (cross_experiment, "cross_cluster")):
                    found = subset[
                        subset.experiment.eq(experiment)
                        & subset.horizon_min.eq(horizon)
                        & subset.model.eq(model)
                    ]
                    if len(found) != 1:
                        raise ValueError(f"Missing generalization row {experiment} {horizon} {model}")
                    for column in ("MAE", "RMSE", "Max_Error", "Bias"):
                        row[f"{label}_{column}"] = found[column].iloc[0]
                row["same_cluster_training_source"] = same_source
                row["cross_cluster_training_source"] = cross_source
                row["cross_minus_same_MAE"] = row["cross_cluster_MAE"] - row["same_cluster_MAE"]
                output.append(row)
    result = pd.DataFrame(output)
    mean = result.groupby(["test_dataset", "model"], as_index=False).mean(numeric_only=True)
    mean["horizon_min"] = "mean_equal_weight_across_horizons"
    return pd.concat([result, mean], ignore_index=True, sort=False)


def make_plots(metrics, matched, generalization, timing):
    sns.set_theme(style="whitegrid")
    primary = metrics[
        metrics.scope.eq("all") & metrics.experiment.isin(MAIN_EXPERIMENTS)
    ]
    lavoisier = primary[
        primary.experiment.isin(["E1 matched", "E2 local", "E3", "E4", "E5", "E10"])
    ]
    if not lavoisier.empty:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=False)
        for ax, feature_count in zip(axes, (3, 4)):
            subset = lavoisier[lavoisier.feature_count.eq(feature_count)]
            experiment_order = (
                ["E3", "E4", "E5", "E10"] if feature_count == 3
                else ["E1 matched", "E2 local"]
            )
            sns.barplot(
                data=subset, x="experiment", y="MAE", hue="model",
                order=[x for x in experiment_order if x in subset.experiment.unique()],
                errorbar=None, ax=ax,
            )
            ax.set_title(f"{feature_count} features — matched L holdout")
            ax.set_ylabel("MAE (°C)")
            ax.legend(ncol=2, fontsize=7)
        fig.tight_layout()
        fig.savefig(FINAL / "matched_lavoisier_source_mae.png", dpi=180)
        plt.close(fig)

    only_horizon = matched[matched.horizon_min.isin(HORIZONS)]
    if not only_horizon.empty:
        for value in ("MAE", "RMSE"):
            fig, ax = plt.subplots(figsize=(13, 7))
            sns.lineplot(
                data=only_horizon, x="horizon_min", y=value, hue="model",
                style="experiment", markers=True, dashes=False, errorbar=None, ax=ax,
            )
            ax.set_ylabel(f"{value} (°C)")
            ax.set_title(f"Matched L holdout — {value} by horizon and training source")
            fig.tight_layout()
            fig.savefig(FINAL / f"matched_lavoisier_{value.lower()}_by_horizon.png", dpi=180)
            plt.close(fig)

    if not generalization.empty:
        for dataset in ("D1", "D2"):
            subset = generalization[
                generalization.test_dataset.eq(dataset)
                & generalization.horizon_min.eq("mean_equal_weight_across_horizons")
            ]
            if subset.empty:
                continue
            matrix = subset.set_index("model")[["same_cluster_MAE", "cross_cluster_MAE"]].reindex(MODELS)
            fig, ax = plt.subplots(figsize=(7, 7))
            sns.heatmap(matrix, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
            ax.set_title(f"{dataset} test — same vs cross source mean MAE (°C)")
            fig.tight_layout()
            fig.savefig(FINAL / f"{dataset}_cross_cluster_matrix.png", dpi=180)
            plt.close(fig)

    ranking = primary[primary.scope.eq("all")].copy()
    ranking["rank"] = ranking.groupby(
        ["experiment", "training_source", "test_dataset", "horizon_min", "window_length"],
        dropna=False,
    ).MAE.rank(method="min")
    best = ranking[ranking["rank"] <= 5]
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=best, x="experiment", y="MAE", hue="model", errorbar=None, ax=ax)
    ax.set_ylabel("MAE (°C)")
    ax.set_title("Top-five MAE model ranks by experiment (all horizons)")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FINAL / "model_ranking_top5.png", dpi=180)
    plt.close(fig)

    workload = primary[
        primary.scope.isin(["higher", "lower"])
        & primary.test_dataset.eq("Lavoisier")
        & primary.experiment.isin(["E3", "E4", "E5", "E10"])
    ]
    if not workload.empty:
        workload_avg = workload.groupby(
            ["scope", "model"], as_index=False
        ).MAE.mean()
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(
            data=workload_avg, x="model", y="MAE", hue="scope",
            order=MODELS, errorbar=None, ax=ax,
        )
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylabel("Equal-weight mean MAE across horizons (°C)")
        ax.set_title("Observed L workload scopes — matched holdout")
        fig.tight_layout()
        fig.savefig(FINAL / "workload_comparison.png", dpi=180)
        plt.close(fig)

    ablation = pd.read_csv(ROOT / "results/new_dataset/ablation_metrics.csv")
    if not ablation.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.barplot(
            data=ablation[ablation.scope.eq("all")], x="horizon_min", y="MAE",
            hue="group", errorbar=None, ax=ax,
        )
        ax.set_ylabel("MAE (°C)")
        ax.set_title("Existing four-feature L ablation (all period)")
        fig.tight_layout()
        fig.savefig(FINAL / "ablation_summary.png", dpi=180)
        plt.close(fig)

    loss_path = PRIMARY / "neural_training_loss.csv"
    if loss_path.exists():
        loss = pd.read_csv(loss_path)
        fig, ax = plt.subplots(figsize=(10, 6))
        subset = loss[loss.horizon_min.eq(10)]
        if not subset.empty:
            sns.lineplot(
                data=subset, x="epoch", y="train_standardized_mse",
                hue="training_source", style="model", markers=True, ax=ax,
            )
            ax.set_title("Three-feature neural train loss — 10 min")
            fig.tight_layout()
            fig.savefig(FINAL / "neural_training_loss.png", dpi=180)
        plt.close(fig)

    sensitivity_path = ROOT / "results/local_neural_sensitivity/metrics.csv"
    if sensitivity_path.exists():
        sensitivity = pd.read_csv(sensitivity_path)
        if not sensitivity.empty:
            grid = sns.catplot(
                data=sensitivity, x="horizon_min", y="MAE", hue="schedule",
                col="model", row="feature_count", kind="bar", errorbar=None,
                height=4, aspect=1.2,
            )
            grid.set_axis_labels("Forecast horizon (min)", "MAE (°C)")
            grid.fig.suptitle("Local neural schedule sensitivity", y=1.02)
            grid.savefig(FINAL / "neural_schedule_sensitivity.png", dpi=180)
            plt.close(grid.fig)

    for original in (
        "server_temp_cdf.png", "server_temp_boxplot.png",
        "cpu_usage_cdf.png", "cpu_usage_boxplot.png",
        "power_cdf.png", "power_boxplot.png",
    ):
        if (ROOT / "results/dataset_comparison" / original).exists():
            # The original domain-shift figures are retained in their source directory.
            continue


def make_registry():
    rows = [
        ("E1 full", 4, "D1 full", "Lavoisier full period", "all,higher,lower", "verified", "results/a4_model_comparison/"),
        ("E1 matched", 4, "D1 full", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/lavoisier_local/"),
        ("E2 local", 4, "Lavoisier first 70%", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/lavoisier_local/"),
        ("E3", 3, "D1 full", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/three_feature_comparison/"),
        ("E4", 3, "D2 full", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/three_feature_comparison/"),
        ("E5", 3, "D1+D2 full", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/three_feature_comparison/"),
        ("E6", 3, "D1 first 70% per server", "D1 last 30% per server", "all", "verified", "results/three_feature_comparison/"),
        ("E7", 3, "D2 first 70% per server", "D2 last 30% per server", "all", "verified", "results/three_feature_comparison/"),
        ("E8", 3, "D1 first 70% per server", "D2 last 30% per server", "all", "verified", "results/three_feature_comparison/"),
        ("E9", 3, "D2 first 70% per server", "D1 last 30% per server", "all", "verified", "results/three_feature_comparison/"),
        ("E10", 3, "Lavoisier first 70%", "Lavoisier matched holdout", "all,higher,lower", "verified", "results/three_feature_comparison/"),
    ]
    return pd.DataFrame(rows, columns=[
        "experiment", "feature_count", "training_source", "test_source_scope",
        "scopes", "status", "paths",
    ]).assign(horizons="10,20,30,40")


def final_report(metrics, matched, generalization, timing):
    primary = metrics[
        (metrics.scope == "all")
        & metrics.experiment.isin(["E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"])
    ]
    means = primary.groupby(["experiment", "test_dataset", "model"], as_index=False).MAE.mean()
    best_l = means[means.test_dataset.eq("Lavoisier")].sort_values("MAE")
    best_3f = best_l[best_l.experiment.isin(["E3", "E4", "E5", "E10"])].head(1)
    best_public = means[means.test_dataset.isin(["D1", "D2"])].sort_values("MAE").groupby("test_dataset").head(1)
    matched_mean = matched[
        matched.horizon_min.eq("mean_equal_weight_across_horizons")
        & matched.model.eq("Persistence")
    ]
    domain = pd.read_csv(ROOT / "results/dataset_comparison/dataset_statistics.csv")
    temperature_means = domain[domain.feature.eq("server_temp")].set_index("dataset")["mean"]
    power_means = domain[domain.feature.eq("power")].set_index("dataset")["mean"]
    power_min = domain[domain.feature.eq("power")].set_index("dataset")["minimum"]
    power_max = domain[domain.feature.eq("power")].set_index("dataset")["maximum"]
    s1path = ROOT / "results/local_neural_sensitivity/metrics.csv"
    s2path = ROOT / "results/rapid_temperature_change/rapid_change_metrics.csv"
    s3path = ROOT / "results/history_window_comparison/metrics.csv"
    s4path = ROOT / "results/equal_size_comparison/metrics.csv"
    s1_note = "completed; see sensitivity table and prediction-level output" if s1path.exists() else "not completed"
    s2_note = "completed; stratifies observed future temperature changes" if s2path.exists() else "not completed"
    s3_note = (
        "completed; D1 sequence training was deterministically capped at 100,000 windows per horizon"
        if s3path.exists() else "not completed"
    )
    s4_note = "completed at matched sample counts; exploratory only" if s4path.exists() else "not completed"
    pearson_path = ROOT / "results/new_dataset/all_pearson_correlation.csv"
    spearman_path = ROOT / "results/new_dataset/all_spearman_correlation.csv"
    pearson = pd.read_csv(pearson_path, index_col=0)
    spearman = pd.read_csv(spearman_path, index_col=0)
    lag_summary = pd.read_csv(ROOT / "results/new_dataset/best_lag_summary.csv")
    corr_rows = []
    for feature in ("cpu_usage", "power", "fan_rpm"):
        corr_rows.append(
            f"| {feature} | {pearson.loc['server_temp', feature]:.3f} | "
            f"{spearman.loc['server_temp', feature]:.3f} |"
        )
    lag_rows = lag_summary[lag_summary.scope.eq("all")]
    lag_detail = ", ".join(
        f"{r.feature} ({r.mode}: {r.lag_min} min, r={r.correlation:.3f})"
        for r in lag_rows.itertuples()
    )
    ablation = pd.read_csv(ROOT / "results/new_dataset/ablation_metrics.csv")
    ablation_means = ablation[ablation.scope.eq("all")].groupby("group").MAE.mean()
    temp_only_mae = ablation_means.get("Temperature Only", np.nan)
    all_features_mae = ablation_means.get("All Features", np.nan)
    rq1_table = "\n".join(corr_rows)
    s1_summary = "No schedule sensitivity metrics were generated."
    s1_summary_zh = "未產生神經訓練排程敏感度指標。"
    if s1path.exists():
        s1 = pd.read_csv(s1path)
        means_s1 = s1.groupby(["feature_count", "model", "schedule"]).MAE.mean().unstack("schedule")
        if {"fixed_batch4096_epochs5", "sensitivity_batch32_epochs100"}.issubset(means_s1.columns):
            means_s1["delta_mae"] = means_s1["sensitivity_batch32_epochs100"] - means_s1["fixed_batch4096_epochs5"]
            lower_count = int((means_s1.delta_mae < 0).sum())
            s1_summary = (
                "The 32/100 schedule's mean MAE was lower for "
                f"{lower_count} of {len(means_s1)} "
                "feature-count/model combinations; this is a fixed-schedule sensitivity comparison, not test-set tuning."
            )
            s1_summary_zh = (
                f"32/100 訓練排程在 {lower_count}/{len(means_s1)} "
                "個特徵數／模型組合中降低了平均 MAE；這是固定排程敏感度比較，並非使用測試集調參。"
            )
    s1_note_zh = "已完成；敏感度表與逐筆預測已輸出。" if s1path.exists() else "尚未完成。"
    s2_note_zh = "已完成；依據觀察到的未來溫度變化分組。" if s2path.exists() else "尚未完成。"
    s3_note_zh = (
        "已完成；受資源限制，D1 每個預測時距最多抽樣 100,000 個序列視窗。"
        if s3path.exists() else "尚未完成。"
    )
    s4_note_zh = (
        "已完成並採用相同訓練樣本數；僅作探索性敏感度分析。"
        if s4path.exists() else "尚未完成。"
    )
    primary_timing = (
        timing[timing.experiment.eq("E3-E10 primary")]
        if "experiment" in timing else pd.DataFrame()
    )
    fit_seconds = (
        float(primary_timing.training_seconds.sum())
        if not primary_timing.empty else np.nan
    )
    best_line = (
        f"- Best three-feature mean MAE on matched L holdout: **{best_3f.iloc[0].model} "
        f"({best_3f.iloc[0].experiment}), {best_3f.iloc[0].MAE:.4f} °C**."
        if len(best_3f) else "- Three-feature matched L ranking is unavailable."
    )
    public_lines = "\n".join(
        f"- {r.test_dataset} temporal test: {r.model} ({r.experiment}) had the lowest mean MAE among tested models ({r.MAE:.4f} °C)."
        for r in best_public.itertuples()
    )
    zh_best_line = (
        f"- 相同 Lavoisier 留出集的三特徵模型中，平均 MAE 最低者為 {best_3f.iloc[0].model} "
        f"（{best_3f.iloc[0].experiment}，{best_3f.iloc[0].MAE:.4f} °C）。"
        if len(best_3f) else "- 三特徵 Lavoisier 排名資料尚不可用。"
    )
    zh_public_lines = "\n".join(
        f"- {r.test_dataset} 時間切分測試集：{r.experiment} 的 {r.model} 在已測模型中平均 MAE 最低（{r.MAE:.4f} °C）。"
        for r in best_public.itertuples()
    )
    averaged_all = metrics[
        metrics.scope.eq("all") & metrics.experiment.isin(MAIN_EXPERIMENTS)
    ].groupby(
        ["experiment", "test_dataset", "model"], as_index=False,
    )[["MAE", "RMSE"]].mean()
    result_lines = []
    for (experiment, test_dataset), frame in averaged_all.groupby(["experiment", "test_dataset"]):
        baseline = frame[frame.model.eq("Persistence")].MAE
        candidates = frame[~frame.model.eq("Persistence")].sort_values("MAE")
        if not candidates.empty:
            baseline_value = baseline.iloc[0] if not baseline.empty else np.nan
            result_lines.append(
                f"| {experiment} | {test_dataset} | {candidates.iloc[0].model} | "
                f"{candidates.iloc[0].MAE:.4f} | {baseline_value:.4f} |"
            )
    result_table = "\n".join(result_lines)
    hyperparameters = """| Model family | Fixed configuration |
|---|---|
| LR | StandardScaler + LinearRegression(fit_intercept=True) |
| PR | StandardScaler + degree-2 PolynomialFeatures(include_bias=False) + LinearRegression |
| LaR / RR | StandardScaler + Lasso(alpha=0.01,max_iter=5000,tol=1e-4,cyclic) / Ridge(alpha=1,solver=auto,tol=1e-4) |
| XGB / Delta XGBoost | 200 trees, depth 6, learning_rate 0.05, subsample 0.8, colsample_bytree 1, squared-error objective, hist, CPU, 2 jobs, seed 42 |
| LGBM | 200 trees, learning_rate 0.05, 31 leaves, min_child_samples 20, subsample 0.8, subsample_freq 1, colsample 1, deterministic, 2 jobs, seed 42 |
| RF / DT | RF: 50 trees, depth 12, leaf minimum 5, max_features 1, bootstrap max_samples 0.5; DT: depth 12, leaf minimum 5; seed 42 |
| CNN / RNN-LSTM | Sequence length 1; CNN Conv1d(3,32,1)-Conv1d(32,16,1)-Linear(16,1); LSTM(input=3,hidden=32)-Linear(32,1); Adam 0.001, MSE, batch 4096, 5 epochs, standardized train-only inputs/targets |
| Shared | CPU, two threads, seed 42; Persistence predicts current temperature |
"""
    text = f"""# A5 final results

## Scope and relationship to A4

This study extends the A4 model-family comparison from CPU load/power prediction to CPU temperature forecasting. D1 and D2 are separate public server clusters; they are not described as independently verified physical data centers. Lavoisier is one laboratory server. No O-RAN integration, cooling control, causal claim, or energy-saving claim is made.

Forecasts use 10-minute observations and horizons of 10, 20, 30, and 40 minutes. Public and local three-feature models use current server temperature, CPU usage, and power. The four-feature E1/E2 models additionally use fan RPM. Absolute-temperature XGBoost and Delta XGBoost (forecast change added to current temperature) are separate methods. Neural inputs have sequence length one and therefore do not use multi-step temporal history.

## Results

{best_line}
{public_lines}

Best non-persistence model per evaluation (mean MAE across the four horizons; °C):

| Experiment | Test set | Best model | Mean MAE | Persistence mean MAE |
|---|---|---|---:|---:|
{result_table}

## Research-question findings

- **RQ1 — thermal relationships and lags:** On the new Lavoisier CPU-temperature dataset (2026-10-05 through 2026-10-12), Pearson/Spearman correlations with CPU temperature were:

| Feature | Pearson r | Spearman ρ |
|---|---:|---:|
{rq1_table}

These are descriptive associations from the new CPU-temperature sensor dataset, not the older 2026-10-27 system-board analysis. The lag analysis reports its strongest absolute Pearson correlation within the tested ±20-minute range as: {lag_detail}. Differenced series are used for first-difference correlations; all lag results are exploratory and do not imply causality or statistical significance.
- **RQ2 — public-to-local transfer and delta targets:** E1/E3-E5 are evaluated on Lavoisier; the matched tables distinguish four-feature E1/E2 from the three-feature E3-E5/E10 comparisons. Source mismatch is substantial; results do not establish universal transfer.
- **RQ3 — model families:** The per-experiment ranking table above reports the measured best non-persistence model beside Persistence; complete results for all 12 methods and all horizons are in `all_metrics_long.csv`.
- **RQ4 — feature removal:** In the existing all-period four-feature L ablation, mean MAE across horizons was **{all_features_mae:.4f} °C** with all features and **{temp_only_mae:.4f} °C** with temperature only. This retrospective ablation is not evidence that the removed variables are causally unhelpful.
- **RQ5 — training source:** `matched_lavoisier_mae.csv` compares D1, D2, pooled, and local training on the same L holdout where available, including improvement over Persistence and the same-feature D1 model.
- **RQ6 — within/cross cluster, schedule and rapid changes:** `public_generalization_matrix.csv` compares same- and cross-cluster training on identical D1 or D2 test samples. {s1_summary} The rapid-change outputs stratify E1 full-period and matched E2 forecasts by retrospective temperature-change bins; they are not alarm evaluations.

Persistence is the shared reference on each identical test set. The matched-holdout tables include measured MAE, RMSE, maximum absolute error, bias, sample counts, and improvement percentages; these are not pooled across different test distributions. Mean across horizons is an equal-weight average of the four per-horizon metrics.

Observed full-dataset means: CPU temperature D1 **{temperature_means.get('D1', np.nan):.4f} °C**, D2 **{temperature_means.get('D2', np.nan):.4f} °C**, Lavoisier **{temperature_means.get('Lavoisier', np.nan):.4f} °C**; power D1 **{power_means.get('D1', np.nan):.4f} W**, D2 **{power_means.get('D2', np.nan):.4f} W**, Lavoisier **{power_means.get('Lavoisier', np.nan):.4f} W**. D2's observed minimum power was **{power_min.get('D2', np.nan):.1f} W**, above Lavoisier's observed maximum **{power_max.get('Lavoisier', np.nan):.1f} W**. This distribution shift is descriptive, not a causal explanation for model error.

The fixed local neural schedule trains five epochs with batch size 4096; for the local training split this yields very few optimizer updates. Neural results should be read as schedule-sensitive, not as evidence that neural methods are inherently unsuitable. The supplemental local schedule comparison is {s1_note}. Rapid-change stratification is {s2_note}; it uses future truth only to define retrospective evaluation groups, never as an input.

## Methods and reproducibility

The primary benchmark holds model hyperparameters fixed across sources, uses CPU with two threads and seed 42, and fits preprocessing only on training rows. Public temporal splits are per server; target labels crossing the cutoff are excluded in split experiments. The local E3-E5/E10 holdout matches E2 by timestamp, horizon, target, and features. Checkpoints were schema- and configuration-validated before reuse.

The fixed primary hyperparameters are:

{hyperparameters}

The machine-readable estimator configuration is in `results/three_feature_comparison/model_parameters.json`.

The primary benchmark records {fit_seconds:.1f} cumulative model-fit seconds across fitted models (sum of per-fit training times; excludes preprocessing, data loading, inference, and report generation). Commands, dependency versions, validation checks, and output paths are in `execution_log.md`, `environment.txt`, and `validation_report.md`.

## Interpretation and limitations

Public-to-L predictions are affected by strong source/target distribution differences. Public temporal test partitions are not unseen-server holdouts; the external local test represents only one server and previously examined historical data. Workload groups are observational categories, not confirmed controlled stress trials. High correlation does not guarantee predictive usefulness. Small metric differences are descriptive; no paired time-block bootstrap was run. No independent prospective validation set was available.

S3 historical-window experiments and S4 equal-size public-source sensitivity were not part of the primary benchmark. S3 status: {s3_note}. S4 status: {s4_note}. Their detailed results remain separate from the primary comparison.

## Tables and figures

- `experiment_registry.csv`, `all_metrics_long.csv`
- `matched_lavoisier_mae.csv`, `public_generalization_matrix.csv`
- `model_ranking.csv`, `training_cost.csv`, `ablation_summary.csv`
- `dataset_distribution_summary.csv`, `supplemental_status.csv`
- `matched_lavoisier_source_mae.png`, `matched_lavoisier_mae_by_horizon.png`, `matched_lavoisier_rmse_by_horizon.png`
- `D1_cross_cluster_matrix.png`, `D2_cross_cluster_matrix.png`, `model_ranking_top5.png`
- `workload_comparison.png`, `ablation_summary.png`, `neural_training_loss.png`
- `results/history_window_comparison/` (S3 metrics, predictions, sequence-window figure)
- `results/equal_size_comparison/` (S4 metrics, predictions, equal-size figure)
- `results/local_neural_sensitivity/metrics.csv`, `results/rapid_temperature_change/rapid_change_metrics.csv` and their prediction-level outputs/figures
- Existing domain-shift plots remain under `results/dataset_comparison/`.

All temperature errors are in °C. Training time includes fit only as recorded by the benchmark; earlier E1/E2 timing provenance is retained from the existing result tables.
"""
    (FINAL / "final_results.md").write_text(text)

    zh = f"""# A5 最終結果摘要

## 範圍與方法

本研究將 A4 的模型比較延伸至 CPU 溫度預測。D1 與 D2 是不同的公開伺服器叢集；沒有證據時，不將其稱為獨立的實體資料中心。Lavoisier 是單一實驗室伺服器。本研究不包含 O-RAN 整合、冷卻控制或節能因果主張。

使用 10 分鐘資料間隔，預測 10、20、30、40 分鐘後的溫度。三特徵模型使用當前 CPU 溫度、CPU 使用率與功率；E1/E2 四特徵模型另加入風扇轉速。Delta XGBoost 預測溫度變化，再加回目前溫度。神經模型輸入序列長度為 1，未使用多步歷史序列。

## 實際結果

{zh_best_line}
{zh_public_lines}

RQ1：主要分析使用 2026-10-05 至 2026-10-12 的 Lavoisier CPU 溫度資料；以下 Pearson／Spearman 為新 CPU 溫度資料的同期相關，而非舊有 2026-10-27 system-board 分析：

| 特徵 | Pearson r | Spearman ρ |
|---|---:|---:|
{rq1_table}

新資料中 ±20 分鐘範圍內絕對 Pearson 相關最大的時差結果：{lag_detail}。一階差分結果亦列於新完整報告；所有相關與時差結果均為描述性探索，不代表因果或統計顯著。

Persistence 為相同測試樣本的共同基準。跨來源比較限於相同 Lavoisier 留出樣本；不同測試分布不合併。跨預測時距平均採四個時距指標的等權平均。

資料分布平均值：CPU 溫度 D1 **{temperature_means.get('D1', np.nan):.4f} °C**、D2 **{temperature_means.get('D2', np.nan):.4f} °C**、Lavoisier **{temperature_means.get('Lavoisier', np.nan):.4f} °C**；功率 D1 **{power_means.get('D1', np.nan):.4f} W**、D2 **{power_means.get('D2', np.nan):.4f} W**、Lavoisier **{power_means.get('Lavoisier', np.nan):.4f} W**。這些差異僅描述資料分布，不構成模型誤差的因果解釋。

D2 觀察到的最低功率為 **{power_min.get('D2', np.nan):.1f} W**，高於 Lavoisier 觀察到的最高功率 **{power_max.get('Lavoisier', np.nan):.1f} W**。這是資料分布差異，不是誤差機制的因果證據。

固定神經訓練設定為 batch=4096、5 epochs；對本地訓練資料而言，更新步數很少。神經模型結果受訓練排程影響，不能據此推論神經模型本質上不適用。本地神經排程敏感度實驗：{s1_note_zh}快速溫變分析：{s2_note_zh}其未來真值只用於回溯分組，並未作為模型輸入。

RQ4：既有四特徵本地全期間消融中，跨四個時距的平均 MAE 為全特徵 **{all_features_mae:.4f} °C**、僅溫度特徵 **{temp_only_mae:.4f} °C**；這是回溯性結果，不代表其他特徵沒有因果效益。RQ5 同樣測試樣本的訓練來源比較與 RQ6 公開叢集內／跨叢集比較，詳見對應 CSV；{s1_summary_zh}

## 限制

公開資料到 Lavoisier 的預測受來源與目標分布差異影響。公開資料採伺服器內時間切分，並非未見伺服器測試；Lavoisier 測試僅來自一台伺服器，且歷史結果已被檢視。工作負載分類為觀察性群組，非經確認的控制式壓力測試。相關性高不代表具預測效益；小幅度指標差異僅作描述，未進行時間區塊配對 bootstrap。沒有獨立前瞻驗證集。

S3 歷史序列比較：{s3_note_zh}S4 等樣本數公開資料比較：{s4_note_zh}兩者皆為補充探索，不併入主要基準排名。S5 前瞻性壓力測試／新伺服器資料收集仍受阻，需有可用的實體伺服器與受控測試條件；本次未執行任何壓力負載。

完整表格、圖表、驗證報告、環境與執行紀錄請參閱本資料夾其他檔案。

主要模型固定超參數與完整配置詳列於 `results/three_feature_comparison/model_parameters.json`。
"""
    (FINAL / "final_summary_zh.md").write_text(zh)


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    metrics = metric_records()
    timing = timing_records()
    primary = pd.read_csv(PRIMARY / "model_metrics.csv")
    if not timing.empty:
        time_columns = [
            "training_source", "feature_count", "model", "horizon_min",
            "window_length", "training_samples", "training_seconds",
        ]
        time_data = timing[time_columns].drop_duplicates(
            ["training_source", "feature_count", "model", "horizon_min", "window_length"],
        )
        metrics = metrics.merge(
            time_data, on=[
                "training_source", "feature_count", "model", "horizon_min", "window_length",
            ],
            how="left", validate="many_to_one",
        )
    else:
        metrics["training_samples"] = np.nan
        metrics["training_seconds"] = np.nan
    matched = matched_lavoisier(metrics)
    generalization = generalization_matrix(primary)
    registry = make_registry()
    metrics.to_csv(FINAL / "all_metrics_long.csv", index=False)
    matched.to_csv(FINAL / "matched_lavoisier_mae.csv", index=False)
    generalization.to_csv(FINAL / "public_generalization_matrix.csv", index=False)
    registry.to_csv(FINAL / "experiment_registry.csv", index=False)
    ranking = metrics[metrics.scope.eq("all")].copy()
    ranking["rank_by_MAE"] = ranking.groupby(
        ["experiment", "training_source", "test_dataset", "horizon_min", "window_length"],
        dropna=False,
    ).MAE.rank(method="min")
    ranking.to_csv(FINAL / "model_ranking.csv", index=False)

    if timing.empty:
        timing = pd.DataFrame(columns=["model", "horizon_min", "training_samples", "training_seconds", "training_source", "feature_count"])
    timing.to_csv(FINAL / "training_cost.csv", index=False)
    ablation = pd.read_csv(ROOT / "results/new_dataset/ablation_metrics.csv")
    ablation.to_csv(FINAL / "ablation_summary.csv", index=False)
    pd.read_csv(ROOT / "results/dataset_comparison/dataset_statistics.csv").to_csv(
        FINAL / "dataset_distribution_summary.csv", index=False,
    )
    s3_done = (ROOT / "results/history_window_comparison/metrics.csv").exists()
    s4_done = (ROOT / "results/equal_size_comparison/metrics.csv").exists()
    supplemental = pd.DataFrame([
        {"task": "S1 local neural schedule sensitivity", "status": "completed" if (ROOT / "results/local_neural_sensitivity/metrics.csv").exists() else "pending", "output": "results/local_neural_sensitivity/"},
        {"task": "S2 rapid temperature change", "status": "completed" if (ROOT / "results/rapid_temperature_change/rapid_change_metrics.csv").exists() else "pending", "output": "results/rapid_temperature_change/"},
        {"task": "S3 historical sequence experiment", "status": "completed" if s3_done else "pending", "output": "results/history_window_comparison/ (D1 sampled to at most 100,000 windows per horizon)"},
        {"task": "S4 equal-size public training sensitivity", "status": "completed" if s4_done else "pending", "output": "results/equal_size_comparison/"},
        {"task": "S5 prospective stress-ng/new-server data", "status": "blocked", "output": "Requires an accessible physical server and controlled data collection; no stress workload launched."},
    ])
    supplemental.to_csv(FINAL / "supplemental_status.csv", index=False)
    make_plots(metrics, matched, generalization, timing)
    final_report(metrics, matched, generalization, timing)

    environment = subprocess.check_output(
        [str(ROOT / ".venv/bin/python"), "-m", "pip", "freeze"], text=True,
    )
    versions = (
        f"Python: {__import__('sys').version.split()[0]}\n"
        f"NumPy: {np.__version__}\nPandas: {pd.__version__}\n"
        f"scikit-learn: {sklearn.__version__}\nXGBoost: {xgboost.__version__}\n"
        f"LightGBM: {lightgbm.__version__}\nPyTorch: {torch.__version__}\n\n"
    )
    (FINAL / "environment.txt").write_text(versions + "pip freeze:\n" + environment)

    log = """# A5 execution log

## Commands executed

- `python -m py_compile scripts/run_three_feature_comparison.py scripts/analyze_rapid_change.py scripts/run_local_neural_sensitivity.py scripts/validate_a5.py`
- `MPLBACKEND=Agg python -u scripts/run_three_feature_comparison.py --horizons 10 --sources Lavoisier_train`
- Full primary benchmark: `MPLBACKEND=Agg python -u scripts/run_three_feature_comparison.py`
- `MPLBACKEND=Agg python -u scripts/run_local_neural_sensitivity.py`
- `MPLBACKEND=Agg python -u scripts/analyze_rapid_change.py`
- `MPLBACKEND=Agg python -u scripts/run_history_window_comparison.py`
- `MPLBACKEND=Agg python -u scripts/run_equal_size_comparison.py`
- Validation: `MPLBACKEND=Agg python scripts/validate_a5.py`
- Aggregation: `MPLBACKEND=Agg python scripts/summarize_a5_final.py`

## Runtime and errors

Per-model fit durations are recorded in `training_cost.csv`; complete run logs are in `results/final_a5/logs/`. A transient S3 array-lifetime error and an E1/E2 validation merge-column error were corrected before successful completion; no incomplete outputs from those attempts were accepted. The cumulative primary fit time excludes reading/preparing data, inference, and report generation. S3 D1 sequence training used a deterministic 100,000-window cap per horizon for resource limits. S5 remains blocked on a separate physical server and controlled prospective collection.

## Outputs

- Primary metrics/checkpoints: `results/three_feature_comparison/`
- Final reports, tables, plots, environment and validation: `results/final_a5/`
- Supplemental outputs: `results/local_neural_sensitivity/`, `results/rapid_temperature_change/`, `results/history_window_comparison/`, `results/equal_size_comparison/`
"""
    (FINAL / "execution_log.md").write_text(log)
    (FINAL / "remaining_tasks.md").write_text(
        "# Remaining work and scope notes\n\n"
        + ("- S3 historical sequence experiment completed with the documented deterministic 100,000-window cap for D1 training.\n" if s3_done else "- S3 historical sequence experiment is incomplete; see per-horizon checkpoints in `results/history_window_comparison/checkpoints/`.\n")
        + ("- S4 equal-size public training sensitivity completed; it is exploratory and does not change primary conclusions.\n" if s4_done else "- S4 equal-size public training sensitivity is incomplete; see per-horizon checkpoints in `results/equal_size_comparison/checkpoints/`.\n")
        + "- S5 prospective stress-ng/new-server collection requires an accessible physical server and controlled data collection; no workload was launched.\n"
        "- No independent prospective validation set or paired time-block bootstrap was available.\n"
        "- Check `supplemental_status.csv` for each supplementary experiment's current status.\n"
    )
    print("Final A5 tables, figures, and reports saved to", FINAL)


if __name__ == "__main__":
    main()
