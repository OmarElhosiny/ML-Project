"""LDA dimensionality reduction and Original vs PCA vs LDA comparison.

Covers CSE382 Section 9 (LDA):
- Applies Linear Discriminant Analysis (LDA) to the binary classification task
  (IsCanceled), fitted strictly on training data inside a scikit-learn Pipeline.
- Because IsCanceled has 2 classes, LDA yields min(n_classes - 1, d) = 1
  linear discriminant axis (LD1) maximizing between-class separation.
- Compares Original features, PCA features (95% variance), and LDA features
  (1 component) across Logistic Regression, Random Forest, and XGBoost.
- Plots validation class separation along LD1 and saves the fitted LDA
  transformation pipeline as a reusable artifact.

Run from project root:
    python -m src.dimred.lda
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.dimred.pca import (
    PCA_VARIANCE_THRESHOLD,
    build_original_pipeline,
    build_pca_pipeline,
    create_dense_preprocessor,
    evaluate_classifier,
    get_classification_models,
    load_classification_splits,
)
from src.inference.predict import save_model
from src.utils.config import PROJECT_ROOT, load_config


def build_lda_pipeline(X_train, estimator):
    """Leakage-free supervised pipeline with LDA fitted on training data only."""
    return Pipeline([
        ("preprocessor", create_dense_preprocessor(X_train)),
        ("lda", LinearDiscriminantAnalysis(n_components=1, solver="svd")),
        ("classifier", estimator),
    ])


def plot_lda_separation(lda_transformer, X_val, y_val, figures_dir):
    """Plot validation-set class distributions along the single LDA axis (LD1)."""
    ld1_val = lda_transformer.transform(X_val).ravel()
    not_canceled = ld1_val[y_val.values == 0]
    canceled = ld1_val[y_val.values == 1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(not_canceled, bins=50, density=True, alpha=0.55,
            color="#4C72B0", label=f"Not Canceled (mean={not_canceled.mean():.2f})")
    ax.hist(canceled, bins=50, density=True, alpha=0.55,
            color="#DD8452", label=f"Canceled (mean={canceled.mean():.2f})")
    ax.axvline(not_canceled.mean(), color="#2B4C7E", linestyle="--", linewidth=1.5)
    ax.axvline(canceled.mean(), color="#B55A2A", linestyle="--", linewidth=1.5)

    ax.set_title("LDA Projection (LD1) Class Separation on Validation Set")
    ax.set_xlabel("Linear Discriminant 1 (LD1)")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "lda_class_separation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_representation_comparison(results_df, figures_dir):
    """Grouped bar chart comparing Original vs PCA vs LDA across models."""
    models = results_df["model"].unique().tolist()
    reps = results_df["feature_representation"].unique().tolist()
    x = np.arange(len(models))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric in zip(axes, ["Accuracy", "F1", "ROC_AUC"]):
        for i, rep in enumerate(reps):
            vals = [
                results_df[
                    (results_df["model"] == m)
                    & (results_df["feature_representation"] == rep)
                ][metric].values[0]
                for m in models
            ]
            offset = (i - (len(reps) - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=rep)
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7.5)
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=12)
        ax.set_ylim(0, 1.08)
        ax.legend(fontsize=8)

    fig.suptitle("Classification Comparison: Original vs PCA vs LDA (Validation Set)", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "original_vs_pca_vs_lda.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_lda_experiments(config=None):
    """Fit LDA transformer and compare Original, PCA, and LDA representations."""
    config = config or load_config()
    tables_dir = PROJECT_ROOT / config["tables_dir"]
    figures_dir = PROJECT_ROOT / config["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, y_train, y_val = load_classification_splits(config)
    print(f"Training rows: {len(X_train):,} | Validation rows: {len(X_val):,}\n")

    print("=== 1. Fitting LDA Transformer (Training Set Only) ===")
    lda_transformer = Pipeline([
        ("preprocessor", create_dense_preprocessor(X_train)),
        ("lda", LinearDiscriminantAnalysis(n_components=1, solver="svd")),
    ])
    lda_transformer.fit(X_train, y_train)
    save_model(lda_transformer, "lda_transformer", config)

    lda_step = lda_transformer.named_steps["lda"]
    print(
        f"Binary target (IsCanceled): max LDA components = min(2 - 1, d) = 1 | "
        f"Explained discriminative variance ratio = {lda_step.explained_variance_ratio_[0]:.4f}"
    )
    plot_lda_separation(lda_transformer, X_val, y_val, figures_dir)

    print("\n=== 2. Comparing Original vs PCA vs LDA on Classification Models ===")
    pca_label = f"PCA ({int(PCA_VARIANCE_THRESHOLD * 100)}% var)"
    lda_label = "LDA (1 component)"
    rows = []

    for model_name, make_estimator in get_classification_models(config).items():
        print(f"Evaluating {model_name} — Original...")
        orig_pipe = build_original_pipeline(X_train, make_estimator())
        _, orig_metrics = evaluate_classifier(
            orig_pipe, X_train, y_train, X_val, y_val, model_name, "Original"
        )
        rows.append(orig_metrics)

        print(f"Evaluating {model_name} — {pca_label}...")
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

        print(f"Evaluating {model_name} — {lda_label}...")
        lda_pipe = build_lda_pipeline(X_train, make_estimator())
        _, lda_metrics = evaluate_classifier(
            lda_pipe, X_train, y_train, X_val, y_val, model_name, lda_label
        )
        rows.append(lda_metrics)

    results_df = pd.DataFrame(rows)
    results_path = tables_dir / "original_pca_lda_comparison.csv"
    results_df.to_csv(results_path, index=False)
    plot_representation_comparison(results_df, figures_dir)

    print("\nOriginal vs PCA vs LDA Results (Validation Set):")
    cols = [
        "model", "feature_representation", "n_transformed_features",
        "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "training_time_sec",
    ]
    print(results_df[cols].round(4).to_string(index=False))
    print(f"\nSaved table:  {results_path}")
    print(f"Saved plots:  {figures_dir / 'lda_class_separation.png'}")
    print(f"              {figures_dir / 'original_vs_pca_vs_lda.png'}")

    return results_df


if __name__ == "__main__":
    run_lda_experiments()