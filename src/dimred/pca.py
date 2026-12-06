"""PCA dimensionality reduction analysis and supervised model comparison.

Covers CSE382 Section 9 (PCA):
- Fits PCA strictly on training data inside a scikit-learn Pipeline (no leakage).
- Reports explained variance, cumulative variance, and component-count thresholds
  (80%, 90%, 95%, 99%) with plots to justify retaining 95% variance.
- Compares three supervised classification models (Logistic Regression, Random
  Forest, XGBoost) with and without PCA on the shared Set A validation split.
- Saves the fitted PCA transformation pipeline as a reusable artifact.

Run from project root:
    python -m src.dimred.pca
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load import load_raw_data
from src.features.feature_selection import SET_A_FEATURES
from src.inference.predict import save_model
from src.models.classification.random_forest_model import create_rf_classifier
from src.models.classification.xgb_model import create_xgb_classifier
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config

PCA_VARIANCE_THRESHOLD = 0.95
VARIANCE_LEVELS = [0.80, 0.90, 0.95, 0.99]


def create_dense_preprocessor(X):
    """Reuse the shared preprocessor but output a dense array for PCA / LDA."""
    preprocessor = create_preprocessor(X)
    preprocessor.set_params(sparse_threshold=0.0)
    return preprocessor


def load_classification_splits(config):
    """Load Set A classification data with the exact shared dev/val/test split.

    The 20% test set stays untouched for the final evaluation.
    """
    df = clean_data(load_raw_data(), task="classification")
    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    X_dev, X_test, y_dev, y_test = split_data(X, y, stratify=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=config["random_state"],
        stratify=y_dev,
    )
    return X_train, X_val, y_train, y_val


def build_original_pipeline(X_train, estimator):
    """Standard supervised pipeline without dimensionality reduction."""
    return Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", estimator),
    ])


def build_pca_pipeline(
    X_train,
    estimator,
    n_components=PCA_VARIANCE_THRESHOLD,
    random_state=42,
):
    """Leakage-free supervised pipeline with PCA fitted on training data only."""
    return Pipeline([
        ("preprocessor", create_dense_preprocessor(X_train)),
        ("pca", PCA(n_components=n_components, random_state=random_state)),
        ("classifier", estimator),
    ])


def get_classification_models(config):
    """Model factories so each experiment receives a fresh unfitted estimator."""
    return {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000,
            random_state=config["random_state"],
        ),
        "Random Forest": lambda: create_rf_classifier(config),
        "XGBoost": lambda: create_xgb_classifier(config),
    }


def evaluate_classifier(
    pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
    model_name,
    representation,
):
    """Fit pipeline on X_train, evaluate on X_val, and record metrics + runtime."""
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    if "pca" in pipeline.named_steps:
        n_transformed = int(pipeline.named_steps["pca"].n_components_)
    elif "lda" in pipeline.named_steps:
        n_transformed = int(pipeline.named_steps["lda"].transform(
            pipeline.named_steps["preprocessor"].transform(X_train.iloc[:1])
        ).shape[1])
    else:
        n_transformed = int(
            len(pipeline.named_steps["preprocessor"].get_feature_names_out())
        )

    metrics = {
        "model": model_name,
        "feature_representation": representation,
        "n_raw_features": X_train.shape[1],
        "n_transformed_features": n_transformed,
        "evaluation_set": "validation",
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1": f1_score(y_val, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_val, y_prob),
        "training_time_sec": round(elapsed, 3),
    }
    return pipeline, metrics


def analyze_explained_variance(X_train, config):
    """Fit full PCA on X_train only, report variance thresholds, and save plots."""
    tables_dir = PROJECT_ROOT / config["tables_dir"]
    figures_dir = PROJECT_ROOT / config["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    full_pca_pipe = Pipeline([
        ("preprocessor", create_dense_preprocessor(X_train)),
        ("pca", PCA(random_state=config["random_state"])),
    ])
    full_pca_pipe.fit(X_train)

    pca = full_pca_pipe.named_steps["pca"]
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    total_features = len(evr)

    evr_df = pd.DataFrame({
        "component": np.arange(1, total_features + 1),
        "explained_variance_ratio": evr,
        "cumulative_explained_variance": cum_evr,
    })
    evr_df.to_csv(tables_dir / "pca_explained_variance.csv", index=False)

    threshold_rows = []
    for level in VARIANCE_LEVELS:
        n_comp = int(np.searchsorted(cum_evr, level) + 1)
        threshold_rows.append({
            "variance_threshold": level,
            "n_components": n_comp,
            "total_preprocessed_features": total_features,
            "reduction_pct": round((1 - n_comp / total_features) * 100, 2),
        })
    thresholds_df = pd.DataFrame(threshold_rows)
    thresholds_df.to_csv(tables_dir / "pca_variance_thresholds.csv", index=False)

    n_95 = int(np.searchsorted(cum_evr, PCA_VARIANCE_THRESHOLD) + 1)

    # Scree plot (top 30) + cumulative explained variance curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    top_k = min(30, total_features)
    axes[0].bar(range(1, top_k + 1), evr[:top_k] * 100, color="#4C72B0")
    axes[0].set_title(f"Scree Plot (Top {top_k} Principal Components)")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance (%)")

    axes[1].plot(range(1, total_features + 1), cum_evr * 100, linewidth=2, color="#2E5B88")
    for level, color in [(0.80, "gray"), (0.90, "orange"), (0.95, "crimson")]:
        axes[1].axhline(level * 100, linestyle="--", linewidth=1, color=color,
                        label=f"{int(level * 100)}% variance")
    axes[1].axvline(n_95, linestyle=":", linewidth=1.5, color="crimson",
                    label=f"Chosen cutoff: {n_95} PCs")
    axes[1].set_title("Cumulative Explained Variance (Training Set Only)")
    axes[1].set_xlabel("Number of Principal Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_xlim(1, min(total_features, max(60, n_95 * 2)))
    axes[1].set_ylim(0, 102)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(figures_dir / "pca_explained_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return evr_df, thresholds_df, n_95, total_features


def plot_pca_comparison(results_df, figures_dir):
    """Grouped bar chart comparing F1 and ROC-AUC with and without PCA."""
    models = results_df["model"].unique().tolist()
    reps = results_df["feature_representation"].unique().tolist()
    x = np.arange(len(models))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric in zip(axes, ["F1", "ROC_AUC"]):
        for i, rep in enumerate(reps):
            vals = [
                results_df[
                    (results_df["model"] == m)
                    & (results_df["feature_representation"] == rep)
                ][metric].values[0]
                for m in models
            ]
            bars = ax.bar(x + (i - 0.5) * width, vals, width, label=rep)
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        ax.set_title(f"{metric}: Original vs PCA")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=10)
        ax.set_ylim(0, 1.05)
        ax.legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "pca_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pca_experiments(config=None):
    """Run full PCA analysis, compare models with/without PCA, and save outputs."""
    config = config or load_config()
    tables_dir = PROJECT_ROOT / config["tables_dir"]
    figures_dir = PROJECT_ROOT / config["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_train, y_val = load_classification_splits(config)
    print(f"Training rows: {len(X_train):,} | Validation rows: {len(X_val):,}\n")

    print("=== 1. PCA Explained Variance Analysis (Training Set Only) ===")
    _, thresholds_df, n_95, total_features = analyze_explained_variance(X_train, config)
    print(thresholds_df.to_string(index=False))
    print(
        f"\nSelected cutoff: {int(PCA_VARIANCE_THRESHOLD * 100)}% explained variance "
        f"-> retains {n_95} of {total_features} preprocessed features.\n"
    )

    # Fit and save reusable PCA transformation pipeline artifact
    pca_transformer = Pipeline([
        ("preprocessor", create_dense_preprocessor(X_train)),
        ("pca", PCA(n_components=PCA_VARIANCE_THRESHOLD,
                    random_state=config["random_state"])),
    ])
    pca_transformer.fit(X_train)
    save_model(pca_transformer, "pca_transformer", config)

    print("\n=== 2. Supervised Model Comparison: Without PCA vs With PCA ===")
    rows = []
    pca_label = f"PCA ({int(PCA_VARIANCE_THRESHOLD * 100)}% var)"
    for model_name, make_estimator in get_classification_models(config).items():
        print(f"Evaluating {model_name} (Original)...")
        orig_pipe = build_original_pipeline(X_train, make_estimator())
        _, orig_metrics = evaluate_classifier(
            orig_pipe, X_train, y_train, X_val, y_val, model_name, "Original"
        )
        rows.append(orig_metrics)

        print(f"Evaluating {model_name} ({pca_label})...")
        pca_pipe = build_pca_pipeline(
            X_train,
            make_estimator(),
            n_components=PCA_VARIANCE_THRESHOLD,
            random_state=config["random_state"],
        )
        _, pca_metrics = evaluate_classifier(
            pca_pipe, X_train, y_train, X_val, y_val, model_name, pca_label
        )
        rows.append(pca_metrics)

    results_df = pd.DataFrame(rows)
    results_path = tables_dir / "pca_model_comparison.csv"
    results_df.to_csv(results_path, index=False)
    plot_pca_comparison(results_df, figures_dir)

    print("\nPCA Comparison Results (Validation Set):")
    cols = [
        "model", "feature_representation", "n_transformed_features",
        "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "training_time_sec",
    ]
    print(results_df[cols].round(4).to_string(index=False))
    print(f"\nSaved table:  {results_path}")
    print(f"Saved plots:  {figures_dir / 'pca_explained_variance.png'}")
    print(f"              {figures_dir / 'pca_model_comparison.png'}")

    return results_df


if __name__ == "__main__":
    run_pca_experiments()