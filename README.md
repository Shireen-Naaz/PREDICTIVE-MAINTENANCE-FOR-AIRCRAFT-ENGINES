# Predictive maintenance for aircraft engines (NASA C-MAPSS FD001)

Machine-learning study of turbofan engine degradation. Two questions are answered from the sensor history of each engine:

1. **How many cycles are left?** (Remaining Useful Life, RUL regression)
2. **Will it fail within the next 50 cycles?** (binary classification, plus a 3-class healthy / warning / critical version)

Data: the FD001 subset of the NASA C-MAPSS turbofan dataset (Saxena & Goebel, 2008): 100 training engines run to failure, 100 test engines stopped at a random point, and the true remaining life of each test engine (`data/RUL_FD001.txt`).

## Results

All numbers are on the **100 official test engines**, scored once, with models chosen on validation engines only. The test set is small, so each headline metric has a bootstrap 95% interval in brackets. **Differences smaller than those intervals are not meaningful.** Every number is from a single training run (seed 42).

### RUL regression (lower is better)

| Model | RMSE, cycles (95% CI) | MAE | NASA score |
|---|---|---|---|
| LSTM (2×100) | 17.0 (14.4–19.5) | 12.6 | 480 |
| Random forest (current cycle only) | 18.5 (15.4–21.3) | 13.7 | 891 |
| Linear regression (current cycle only) | 22.1 (19.2–24.9) | 17.8 | 1339 |
| Similarity-based, k = 5 | 23.0 (19.1–26.9) | 16.8 | 3377 |
| Exponential degradation | 31.8 (26.5–37.1) | 22.8 | 26427 |
| Similarity-based, k = 50 | 37.1 (32.0–42.3) | 29.9 | 12434 |

The neural model is trained on RUL capped at 125 cycles (standard practice) and scored against the raw official RUL.

### Failure within 50 cycles (higher is better)

30% of the test engines are positives, so always predicting “healthy” already gets 70% accuracy.

| Model | Accuracy | Precision | Recall | F1 (95% CI) | ROC AUC |
|---|---|---|---|---|---|
| LSTM (model 3, chosen on validation) | 0.98 | 0.94 | 1.00 | 0.968 (0.92–1.00) | 0.998 |
| CNN + RBF-SVM | 0.96 | 0.88 | 1.00 | 0.938 (0.87–0.99) | 0.997 |
| RNN | 0.96 | 0.88 | 1.00 | 0.938 (0.87–0.99) | 0.998 |
| CNN + hinge loss | 0.96 | 0.91 | 0.97 | 0.935 (0.86–0.99) | 0.981 |
| 1D CNN | 0.95 | 0.90 | 0.93 | 0.918 (0.84–0.98) | 0.996 |
| Random forest (current cycle only) | 0.92 | 0.79 | 1.00 | 0.882 (0.79–0.95) | 0.986 |
| Logistic regression (current cycle only) | 0.89 | 0.76 | 0.93 | 0.836 (0.74–0.92) | 0.982 |
| Always predict “healthy” | 0.70 | 0.00 | 0.00 | 0.000 (0.00–0.00) | – |

### 3-class (healthy / warning < 50 cycles / critical < 25 cycles)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 (95% CI) | |
|---|---|---|---|---|---|
| 1D CNN | 0.93 | 0.87 | 0.90 | 0.875 (0.77–0.95) | – |
| RNN | 0.87 | 0.80 | 0.87 | 0.809 (0.71–0.89) | – |

Every model beats the trivial “always healthy” baseline by a wide margin. Among the rest the intervals overlap heavily: the LSTM has the best point estimate on both tasks, but the random forest on RUL and the CNN/RNN variants on classification are within noise of it. Only the gap to logistic regression and linear regression is reasonably clear. The NASA score is the asymmetric PHM08 metric, which penalises late predictions more than early ones (lower is better).

## Repository layout

```
data/        raw C-MAPSS FD001 files
src/         cmapss.py (loading, scaling, windows, splits, metrics), nn.py (Keras helpers)
notebooks/   01 wrangling / EDA        05 LSTM failure classifier
             02 similarity-based RUL    06 RNN, 1D CNN, CNN-SVM classifiers
             03 exponential degradation 07 feature importance
             04 LSTM RUL                08 simple baselines, 09 model comparison
results/     one JSON of test metrics per model (written by the notebooks)
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter lab        # run 01-08 in any order, then 09 to build the comparison tables
```

Paths are relative, so no setup is needed beyond installing the requirements.

## Evaluation protocol

- The scaler is fitted on training engines only and merely applied to the test engines.
- Validation data is held out **by whole engine**. Sliding windows from the same engine overlap in 49 of 50 rows, so splitting windows would leak.
- Model selection (for example choosing among four LSTM variants) uses validation engines. The test set is scored once, with the chosen model.
- Class weights handle the imbalance, and simple baselines are reported next to the deep models.

## Changes from the first version

- Fixed a bug where the LSTM RUL notebook re-fitted the scaler on the test set. After that fix, plus capping the RUL target at 125 and removing a redundant activation, its test RMSE went from about 33.6 (the original MSE of 1127) to 17.0.
- Replaced `validation_split` (which cuts through engines) with an engine-wise split.
- Stopped picking the best LSTM variant by test score.
- Added the two cells the similarity notebook needed to run top to bottom (`result_df_50`, `y_true_50` were never defined).
- Removed constant sensor channels from the feature-importance notebook, which removes the odd “OpSet3 is important” result. The SHAP `DeepExplainer` section was dropped because it does not work with current TensorFlow.
- Updated code for current pandas / TensorFlow, replaced absolute `C:/` paths, and added baselines, bootstrap intervals, `requirements.txt` and this README.

## Limitations

- FD001 only: one operating condition and one fault mode. Results will not transfer directly to the harder FD002–FD004 subsets.
- 100 test engines and one seed per model, so rankings among the top models are not reliable.
- RUL-window cut-offs (50 and 25 cycles) are modelling choices, not safety thresholds.
- Hyper-parameters were not tuned beyond the architectures in the notebooks.
