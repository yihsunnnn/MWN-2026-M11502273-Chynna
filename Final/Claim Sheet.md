# Claim Sheet: Temperature Prediction and Data Analysis

**Name:** Chynna
**Student ID:** M11502273
**Path:** Advanced

## CLAIM
Under the same dataset test conditions, changing from a small training dataset with fixed parameters to a large training dataset with optimized parameters moves the average MAE from 0.946°C to 0.651°C (31.2% lower), because both changes reduce the average prediction error.

## PROBLEM
The original paper predicts CPU load and power using public datasets. It does not evaluate CPU temperature prediction on Lavoisier or how training data size and hyperparameter optimization affect prediction accuracy.

## METRIC

MAE = (1/N) × Σ |Tᵢ − T̂ᵢ|

- Tᵢ: Actual CPU temperature
- T̂ᵢ: Predicted CPU temperature
- N: Number of test samples
- Unit: °C
- Prediction horizons: 10, 20, 30, and 40 minutes

Results are averaged across 10 models and four prediction horizons after averaging seeds.

## BASELINE
- Paper: Ilager, Shashikant, et al. "A data-driven analysis of a cloud data center: statistical characterization of workload, energy and temperature." Proceedings of the IEEE/ACM 16th International Conference on Utility and Cloud Computing. 2023.
- Figure: Figure 14(a), CPU load prediction.
- A4 commit: `7151f0d5e3a2c0d346baf938a7e7eab2f1ae2012`

A1 is used as the experimental reference for comparing CPU temperature prediction accuracy.

## CHANGE
- Replaced public datasets with measured data from the Lavoisier server.
- Changed the prediction target from CPU load and power to CPU temperature.
- Kept the same 10 machine learning model families.
- Optimized hyperparameters using validation MAE.
- Increased the training dataset from 771 to 5,558 samples for 10-minute prediction.

Files and lines:
- `run_s8_factorial_comparison.py`: Lines 41–97, 99–143, and 145–179 (four-condition comparison).
- Original dataset and prediction target modification: file and line numbers pending verification.

## EVIDENCE

| Group | Training Dataset | Parameters | Mean MAE (°C) |
|---|---|---|---:|
| A1 | Small | Fixed | 0.946 |
| A2 | Small | Optimized | 0.698 |
| B1 | Large | Fixed | 0.831 |
| B2 | Large | Optimized | 0.651 |

- Figures: Slides 6, 7, and backup B2.
- Script: `evidence/scripts/replot_results.py`, lines 22–76.
- Seeds: 0–99 for six stochastic models.
- Deterministic models: One run with seed 0.
- Test dataset: Same for all four groups.
- Final project commit: Pending verification.

## LIMIT
Some simpler models, such as Ridge Regression, show little or no improvement.

The results are limited to the tested Lavoisier data. Other servers and different CPU workloads have not been verified.

## AI USE

| Task | I did | AI did | How I checked |
|---|---|---|---|
| Idea | Proposed research ideas and designed experiments. | Suggested methods and improvements. | Compared with the original paper. |
| Code | Planned the main steps and ran experiments. | Wrote, modified, and debugged code. | Checked results, sample counts, and seeds. |
| Figures and text | Defined the format and selected results. | Created figures and improved English text. | Compared figures and values with raw CSV files. |

AI tools: ChatGPT and Codex.
