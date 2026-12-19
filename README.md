# City Hotel (H2) Booking — ML Project

CSE382 Introduction to Machine Learning — Fall 2026

Machine learning system for City Hotel (H2) bookings with three tasks:

- **Regression:** predict `ADR` (average daily rate)
- **Classification:** predict `IsCanceled`
- **Clustering:** segment bookings without using labels

**Prediction point:** all supervised predictions are made at the moment the
booking is created. See [`reports/leakage_audit.md`](reports/leakage_audit.md).

## Team

| Name            | GitHub account                                                     | Contribution                                                                                                                                                                                                                                             |
| --------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mohamed Hussein | [@mohamed-hussein21](https://github.com/mohamed-hussein21)         | Repository structure, config, CLI (`main.py`), Random Forest regression and classification (baseline and tuning), model saving and inference, final model selection (`finalize`), one-time test evaluation (`evaluate`), README, code review and merging |
| Mark Ezzat      | [@Markezzat](https://github.com/Markezzat)                         | Cleaning rules, preprocessing transformer, stratified split, feature selection (Set A), Linear/Ridge and Logistic Regression (baseline and tuning)                                                                                                       |
| Reem            | [@reemelgahawy088-cyber](https://github.com/reemelgahawy088-cyber) | Data loading, data-cleaning audit, EDA and figures, K-Means clustering (K = 6) and cluster profiles                                                                                                                                                      |
| Youssef         | [@mdlvkopwefvmwkop](https://github.com/mdlvkopwefvmwkop)           | XGBoost regression and classification (baseline and tuning), feature-set experiments (Sets A–D), shared tuning protocol and metrics utilities                                                                                                            |
| Fatma Osama     | [@fatma-osama11](https://github.com/fatma-osama11)                 | Shared clustering features and evaluation, GMM clustering, Streamlit app, leakage audit and leakage checks                                                                                                                                               |
| Omar Elhosiny   | [@OmarElhosiny](https://github.com/OmarElhosiny)                   | PCA and LDA dimensionality reduction, Agglomerative clustering, dendrogram, and cluster plots                                                                                                                                                            |

## Setup

Tested with **Python 3.14** on Windows (PowerShell). All results were produced
with the exact package versions pinned in `requirements.txt`.

1. Clone the repository and enter the folder:
   ```
   git clone https://github.com/OmarElhosiny/ML-Project.git
   cd ML-Project
   ```
2. Place the dataset at `data/raw/rawdata.csv` (it is not committed to the repository).
3. Create a virtual environment and install the requirements:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

All experiments use `random_state = 42` (set in `config.yaml`). Trained models are
saved in `artifacts/` and are not committed to the repository.

## How to run

Run the commands from the project root, in this order.

### 1. Data

| Step                                              | Command                             | Output                         |
| ------------------------------------------------- | ----------------------------------- | ------------------------------ |
| Check the dataset exists                          | `python main.py check-data`         | Console message                |
| Clean the data per task                           | `python main.py preprocess`         | `data/processed/cleaned_*.csv` |
| Data audit (missing values, duplicates, outliers) | `python -m src.data.clean`          | Console report                 |
| EDA                                               | `python main.py analyze`            | Figures in `outputs/figures/`  |
| Leakage evidence                                  | `python -m src.data.leakage_checks` | Console report                 |

### 2. Supervised models

| Step                                                | Command                                                                                                                                                                                                                                                                                                                                                     | Output                                                                                               |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Baselines (Linear/Logistic, Random Forest, XGBoost) | `python main.py train --task all`                                                                                                                                                                                                                                                                                                                           | Baseline tables in `outputs/tables/`, models in `artifacts/`                                         |
| Random Forest tuning                                | `python -m src.models.regression.random_forest_model --tune`<br>`python -m src.models.classification.random_forest_model --tune`                                                                                                                                                                                                                            | `rf_*_tuning.csv`, `rf_*_baseline_vs_tuned.csv`                                                      |
| XGBoost tuning                                      | `python -c "from src.utils.config import load_config; from src.models.regression.xgb_model import tune_xgb_regression; tune_xgb_regression(load_config())"`<br>`python -c "from src.utils.config import load_config; from src.models.classification.xgb_model import tune_xgb_classification; tune_xgb_classification(load_config())"`                      | `xgb_*_tuning.csv`, `xgb_*_baseline_vs_tuned*.csv`                                                   |
| Ridge and Logistic tuning                           | `python -c "from src.utils.config import load_config; from src.models.regression.ridge_model import tune_ridge_regression; tune_ridge_regression(load_config())"`<br>`python -c "from src.utils.config import load_config; from src.models.classification.logistic_model import tune_logistic_classification; tune_logistic_classification(load_config())"` | `ridge_regression_*.csv`, `logistic_classification_*.csv`                                            |
| Select the final models                             | `python main.py finalize`                                                                                                                                                                                                                                                                                                                                   | `final_regressor` and `final_classifier` in `artifacts/`, `outputs/tables/final_model_selection.csv` |
| Test-set evaluation (**run once only**)             | `python main.py evaluate --confirm`                                                                                                                                                                                                                                                                                                                         | `outputs/tables/final_test_results.csv`, `final_test_confusion_matrix.csv`                           |

All tuning uses the shared protocol `dev_cv5`: RandomizedSearchCV with 40 candidates
(or the full grid when it is smaller), 5-fold cross-validation on the development
set only (stratified for classification), RMSE for regression and F1 for
classification. The test set was used once, after model selection; its results are
already committed, so `evaluate --confirm` does not need to be run again.

### 3. Clustering and dimensionality reduction

| Step                           | Command                  | Output                                                                             |
| ------------------------------ | ------------------------ | ---------------------------------------------------------------------------------- |
| K-Means, Agglomerative and GMM | `python main.py cluster` | Tables in `outputs/tables/`, figures in `outputs/figures/`, models in `artifacts/` |
| PCA and LDA experiments        | `python main.py dimred`  | `pca_*.csv`, `original_pca_lda_comparison.csv`, figures                            |

### 4. Prediction and app

| Step                                 | Command                                                                      |
| ------------------------------------ | ---------------------------------------------------------------------------- |
| Predict ADR for one booking          | `python main.py predict --task regression --input examples/booking.json`     |
| Predict cancellation for one booking | `python main.py predict --task classification --input examples/booking.json` |
| Use another saved model              | add `--model rf`, `--model xgb` or `--model linear` (default: `final`)       |
| Streamlit app                        | `streamlit run app/app.py`                                                   |

The app and the `predict` command load the saved final models; they never retrain.

## Results

### Final models

| Task                          | Final model           | CV (development set) | Test set                                                               |
| ----------------------------- | --------------------- | -------------------- | ---------------------------------------------------------------------- |
| Regression (`ADR`)            | XGBoost (tuned)       | RMSE 13.84 ± 0.53    | RMSE 14.08, MAE 8.04, R² 0.875                                         |
| Classification (`IsCanceled`) | Random Forest (tuned) | F1 0.656 ± 0.005     | F1 0.666, Accuracy 0.752, Precision 0.561, Recall 0.819, ROC-AUC 0.853 |

Test scores are close to the CV scores, so the models generalise to unseen bookings.

### Model selection (tuned models, 5-fold CV, protocol `dev_cv5`)

| Task                                  | XGBoost   | Random Forest | Ridge / Logistic |
| ------------------------------------- | --------- | ------------- | ---------------- |
| Regression (RMSE, lower is better)    | **13.84** | 14.74         | 20.36            |
| Classification (F1, higher is better) | 0.653     | **0.656**     | 0.602            |

Full ranking: [`outputs/tables/final_model_selection.csv`](outputs/tables/final_model_selection.csv).

### Clustering

| Algorithm     | Selected configuration                      | Silhouette | Davies-Bouldin |
| ------------- | ------------------------------------------- | ---------- | -------------- |
| K-Means       | K = 6                                       | 0.301      | 1.139          |
| GMM           | 4 components, diagonal covariance           | 0.301      | 1.281          |
| Agglomerative | 6 clusters, Ward linkage (5,000-row sample) | 0.305      | 1.094          |

Clusters use only `LeadTime`, `ADR`, `Adults`, `Children` and `TotalNights`;
`IsCanceled` is used only afterwards to describe the clusters.

### Dimensionality reduction

PCA with 95% explained variance keeps 36 of 406 preprocessed features but lowers
classification F1 for every model tested; LDA gives a single component (binary
target). The final models use the original features. Details:
[`outputs/tables/original_pca_lda_comparison.csv`](outputs/tables/original_pca_lda_comparison.csv).

### Leakage

The leakage audit, including why `TotalOfSpecialRequests` and
`RequiredCarParkingSpaces` were removed (feature Sets B–D), is in
[`reports/leakage_audit.md`](reports/leakage_audit.md).

## Project structure

- `main.py` — command-line interface
- `config.yaml` — paths and shared settings
- `src/data/` — loading, data audit, EDA, leakage checks
- `src/preprocessing/` — cleaning rules, preprocessing transformer, train/test split
- `src/features/` — supervised feature set (Set A)
- `src/models/` — regression, classification and clustering models
- `src/evaluation/` — shared tuning protocol, metrics, clustering metrics, cluster plots
- `src/dimred/` — PCA and LDA
- `src/inference/` — model saving/loading, prediction, final model selection, test evaluation
- `app/` — Streamlit application
- `examples/booking.json` — example booking for `predict`
- `outputs/` — generated tables and figures
- `reports/` — leakage audit and final report
- `artifacts/` — saved models (not committed)

## Submission

- GitHub: https://github.com/OmarElhosiny/ML-Project
- Milestone 1 commit SHA: `4640d0ff3d67d02c3983d5e5bcf1934d51a42f8a`
- Final commit SHA: `31b9e7d40e65af98cf8bcbbcf0a2e8476e00b467`
