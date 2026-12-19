# S7 — Extended Dataset Evaluation: Repeat 100 Final Results

## Research motivation
S7 evaluates whether expanding the local Lavoisier training history improves CPU-temperature forecasting on the same November 2026 test period. The comparison keeps the same 10-, 20-, 30-, and 40-minute horizons, sequence length 1, three common features, and exact S6-validation-selected local configurations.

## Dataset quality and sample counts
- Common features: `server_temp`, `cpu_usage`, and `power`.
- September source coverage begins 2026-09-21 because the local September file has no earlier usable complete bins.
- November source: 4291 raw 10-minute bins; 2896 complete common-feature bins after required field completion.
- Missing fan values do not exclude otherwise valid 3F rows.
- November test is 2026-11-01 00:00 through 2026-12-01 00:00 Asia/Taipei, with targets through 23:50.

### Training and test sample counts

| Horizon | Group A train | Group B train | Shared test |
| --- | --- | --- | --- |
| 10 | 771 | 5558 | 2858 |
| 20 | 765 | 5528 | 2837 |
| 30 | 761 | 5505 | 2827 |
| 40 | 758 | 5497 | 2810 |

## Experimental design
- Group A: original E10 chronological outer Lavoisier training subset, target cutoff 2026-10-10 14:30 Asia/Taipei.
- Group B: September 1 inclusive through November 1 exclusive 2026, with actual observed coverage from 2026-09-21.
- Shared test: exact November input timestamps and targets in both groups.
- Deterministic and persistence protocol: one fit/evaluation per model/horizon/group.
- Stochastic protocol: seeds 0–99, paired across groups.
- No hyperparameter optimization was repeated; all 44 S6 selections were reused.

## Repeat 100 methodology
- Completed records: 5640.
- Failed records: 0.
- Experiment groups: 96/96 with exact seed coverage: True.
- Statistical summaries use sample SD and Student-t approximate 95% confidence intervals.
- Deterministic and Persistence SD and CI values are N/A.
- Equal-horizon estimates first average the four horizons within each seed, then summarize across seeds.
- Confidence intervals describe randomness conditional on fixed data and fixed hyperparameters.

## Overall prediction performance

### Equal-weight mean MAE and RMSE across four horizons

| Model | A MAE | B MAE | A RMSE | B RMSE |
| --- | --- | --- | --- | --- |
| Persistence | 0.5653 | 0.5653 | 0.9975 | 0.9975 |
| LR | 0.5780 | 0.5993 | 1.0033 | 1.0220 |
| PR | 0.7511 | 0.6855 | 1.3480 | 1.1116 |
| LaR | 0.5774 | 0.5993 | 1.0022 | 1.0212 |
| RR | 0.5789 | 0.5994 | 1.0032 | 1.0219 |
| DT | 0.8009 | 0.8023 | 1.3038 | 1.1900 |
| RF | 0.6806 | 0.6189 | 1.2158 | 1.0245 |
| XGB | 0.9114 | 0.6748 | 1.4013 | 1.0891 |
| LGBM | 0.8192 | 0.6676 | 1.3166 | 1.0790 |
| Delta XGBoost | 0.5970 | 0.6216 | 1.0032 | 1.0290 |
| CNN | 0.6600 | 0.6404 | 1.0732 | 1.0605 |
| RNN-LSTM | 0.6215 | 0.6194 | 1.0498 | 1.0265 |

![Equal-weight MAE](figures/s7_equal_weight_mae.png)

![Equal-weight RMSE](figures/s7_equal_weight_rmse.png)

## Paired statistical comparisons

| Model | n | B-A MAE | MAE SD | MAE 95% CI | Improvement % |
| --- | --- | --- | --- | --- | --- |
| Persistence | 1 | 0.0000 | N/A | N/A | 0.00 |
| LR | 1 | 0.0213 | N/A | N/A | -3.68 |
| PR | 1 | -0.0656 | N/A | N/A | 8.73 |
| LaR | 1 | 0.0219 | N/A | N/A | -3.79 |
| RR | 1 | 0.0205 | N/A | N/A | -3.53 |
| DT | 100 | 0.0014 | 0.0002 | 0.001353 to 0.001430 | -0.17 |
| RF | 100 | -0.0616 | 0.0062 | -0.062885 to -0.060410 | 9.06 |
| XGB | 100 | -0.2365 | 0.0221 | -0.240929 to -0.232167 | 25.92 |
| LGBM | 100 | -0.1516 | 0.0081 | -0.153248 to -0.150023 | 18.51 |
| Delta XGBoost | 100 | 0.0246 | 0.0035 | 0.023912 to 0.025315 | -4.12 |
| CNN | 100 | -0.0196 | 0.0298 | -0.025487 to -0.013644 | 2.88 |
| RNN-LSTM | 100 | -0.0021 | 0.0093 | -0.003906 to -0.000216 | 0.32 |

B-A is negative when Group B improves MAE. Improvement is `(A-B)/A × 100`.

![Paired MAE differences](figures/s7_paired_equal_horizon_mae.png)

## Persistence comparison

| Group | Model | Equal-MAE | Persistence MAE | Difference | Improvement % |
| --- | --- | --- | --- | --- | --- |
| A | LR | 0.5780 | 0.5653 | 0.0128 | -2.26 |
| A | PR | 0.7511 | 0.5653 | 0.1859 | -32.88 |
| A | LaR | 0.5774 | 0.5653 | 0.0122 | -2.16 |
| A | RR | 0.5789 | 0.5653 | 0.0137 | -2.42 |
| A | DT | 0.8009 | 0.5653 | 0.2357 | -41.70 |
| A | RF | 0.6806 | 0.5653 | 0.1153 | -20.40 |
| A | XGB | 0.9114 | 0.5653 | 0.3461 | -61.23 |
| A | LGBM | 0.8192 | 0.5653 | 0.2539 | -44.92 |
| A | Delta XGBoost | 0.5970 | 0.5653 | 0.0317 | -5.61 |
| A | CNN | 0.6600 | 0.5653 | 0.0947 | -16.76 |
| A | RNN-LSTM | 0.6215 | 0.5653 | 0.0562 | -9.95 |
| B | LR | 0.5993 | 0.5653 | 0.0340 | -6.02 |
| B | PR | 0.6855 | 0.5653 | 0.1202 | -21.27 |
| B | LaR | 0.5993 | 0.5653 | 0.0340 | -6.02 |
| B | RR | 0.5994 | 0.5653 | 0.0341 | -6.04 |
| B | DT | 0.8023 | 0.5653 | 0.2371 | -41.94 |
| B | RF | 0.6189 | 0.5653 | 0.0537 | -9.49 |
| B | XGB | 0.6748 | 0.5653 | 0.1096 | -19.38 |
| B | LGBM | 0.6676 | 0.5653 | 0.1023 | -18.10 |
| B | Delta XGBoost | 0.6216 | 0.5653 | 0.0563 | -9.96 |
| B | CNN | 0.6404 | 0.5653 | 0.0752 | -13.30 |
| B | RNN-LSTM | 0.6194 | 0.5653 | 0.0542 | -9.58 |

## Rapid temperature change analysis
- Stable: absolute target-current change <0.5 degrees C.
- Moderate: 0.5 ≤ absolute change <1.0 degrees C.
- Rapid rise: change ≥1.0 degrees C.
- Rapid fall: change ≤-1.0 degrees C.
- Categories are retrospective error-subgroup labels, not advance-warning labels.
- Rapid-change checkpoint timestamp issues: 0.

Separate Group A and Group B rapid-change figures:

![Group A rapid change](figures/s7_group_a_rapid_change.png)

![Group B rapid change](figures/s7_group_b_rapid_change.png)

## Training cost
- `fit_seconds` and `wall_seconds` were summarized directly from `repeated_metrics.csv`.
- Per-horizon and group/model summaries are in `training_time_summary.csv`; all run timings are in `training_times.csv`.

## Checkpoint and hyperparameter verification
- Checkpoint JSON/NPZ counts: 5640/5639.
- Recorded-metric mismatches: 0.
- Hyperparameter issues: none.
- A and B use identical selected parameters for every model/horizon.

## Findings
- The final findings are based on existing completed Repeat 100 outputs; no model was retrained.
- Results and paired differences are shown by group and horizon with equal-horizon summaries for overall comparison.

## Limitations
- November was previously viewed descriptively and remains retrospective; it is not a prospective independent server evaluation.
- S7 demonstrates dataset-period effects, but does not establish a pure sample-size causal effect.
- Seed-level intervals do not measure uncertainty from other servers or unseen workloads.
- Natural workload measurements only; no controlled stress or energy-saving claims.

## Output files
- `statistical_summary.csv`
- `paired_comparison.csv`
- `equal_horizon_mean_metrics.csv`
- `rapid_change_metrics.csv`
- `training_times.csv`
- `training_time_summary.csv`
- `experiment_group_coverage.csv`
- `hyperparameter_verification.csv`
- `validation_report.md`
