import time


import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering

from src.evaluation.cluster_plots import plot_clusters_pca
from src.evaluation.clustering_metrics import (
    build_comparison_table,
    evaluate_clustering,
)
from src.models.clustering.features import (
    CLUSTERING_FEATURES,
    prepare_clustering_matrix,
)
from src.utils.config import PROJECT_ROOT, load_config

RANDOM_STATE = 42
SAMPLE_SIZE = 5000

# Baseline configuration chosen before tuning (matches GMM baseline k = 3)
BASELINE_PARAMS = {
    "n_clusters": 3,
    "linkage": "ward", #Ward minimizes within-cluster variance (Sum of Squared Errors, SSE)
    "metric": "euclidean",
}

# Search space: ward strictly requires Euclidean distance
N_CLUSTERS_RANGE = range(2, 9)
LINKAGE_METRIC_PAIRS = [
    ("ward", "euclidean"),
    ("complete", "euclidean"),
    ("complete", "manhattan"),
    ("average", "euclidean"),
    ("average", "manhattan"),
]

# Map scikit-learn metric names to SciPy linkage metric names
SCIPY_METRIC_MAP = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",
    "cosine": "cosine",
}

# Selection rules (consistent with GMM):
# - k = 2 mostly separates bookings with vs without children
# - reject degenerate outlier-isolation clusters (< 1% of sample)
MIN_CLUSTERS = 3
MIN_CLUSTER_SHARE = 0.01

# Purpose: Pick 5,000 random rows, reproducibly and without using any labels.
# Input: X (scaled NumPy array, 53,042 × 5), df (original DataFrame), sample_size, random_state.
# Output: (X_sample, df_sample, indices).
def draw_representative_sample(X, df, sample_size=SAMPLE_SIZE, random_state=RANDOM_STATE):
    """Draw a reproducible, unsupervised random sample of rows."""
    n_total = len(X)
    n_draw = min(sample_size, n_total)
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(n_total, size=n_draw, replace=False))
    return X[indices], df.iloc[indices].reset_index(drop=True), indices

# Purpose: Prove that the sample looks like the full data.

# Input: df_full, df_sample, tables_dir.
# Output: a DataFrame, also saved to agglomerative_sample_representativeness.csv.
def verify_sample_representativeness(df_full, df_sample, tables_dir):
    """Compare feature distributions between full cleaned data and the sample."""
    rows = []
    for col in CLUSTERING_FEATURES:
        full_mean = df_full[col].mean()
        full_std = df_full[col].std()
        sample_mean = df_sample[col].mean()
        sample_std = df_sample[col].std()
        std_diff = abs(sample_mean - full_mean) / full_std if full_std > 0 else 0.0
        rows.append({
            "feature": col,
            "full_mean": round(full_mean, 3),
            "sample_mean": round(sample_mean, 3),
            "full_std": round(full_std, 3),
            "sample_std": round(sample_std, 3),
            "abs_std_mean_diff": round(std_diff, 4),
        })
    check_df = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    check_df.to_csv(
        tables_dir / "agglomerative_sample_representativeness.csv", index=False
    )
    return check_df

# Purpose: Train one configuration and time it.

# Input: X_sample, n_clusters, linkage, metric.
# Output: (model, labels, elapsed). labels is an array of 5,000 cluster IDs.
def fit_agglomerative(X_sample, n_clusters, linkage, metric):
    """Fit one AgglomerativeClustering model and return (model, labels, elapsed_sec)."""
    start = time.perf_counter()
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
    )
    labels = model.fit_predict(X_sample)
    elapsed = time.perf_counter() - start
    return model, labels, elapsed

# Purpose: Score a clustering using only internal metrics (no labels).

# Input: X_sample, labels, elapsed_sec.
# Output: a dictionary with silhouette, davies_bouldin, min_cluster_share, training_time_sec, n_clusters, n_rows and noise_points.
def score_config(X_sample, labels, elapsed_sec):
    """Evaluate one clustering result with internal metrics only."""
    metrics = evaluate_clustering(X_sample, labels)
    sizes = np.bincount(labels)
    metrics["min_cluster_share"] = float(sizes.min() / len(labels))
    metrics["training_time_sec"] = round(elapsed_sec, 3)
    return metrics

# Purpose: Get the untuned score so we can show that tuning improved it (the PDF requires baseline vs tuned).

# Input: X_sample.
# Output: a dictionary of settings plus scores (Silhouette = 0.279, DBI = 1.230).
def run_baseline(X_sample):
    """Run untuned baseline Agglomerative clustering."""
    _, labels, elapsed = fit_agglomerative(X_sample, **BASELINE_PARAMS)
    return {**BASELINE_PARAMS, **score_config(X_sample, labels, elapsed)}

# Purpose: Grid search over all 35 configurations.

# Input: X_sample, tables_dir.
# Output: a DataFrame of 35 rows, also saved to agglomerative_tuning_results.csv
def tune_agglomerative(X_sample, tables_dir):
    """Grid-search (linkage, metric, n_clusters) using unsupervised metrics only."""
    rows = []
    for linkage_method, metric in LINKAGE_METRIC_PAIRS:
        for n_clusters in N_CLUSTERS_RANGE:
            _, labels, elapsed = fit_agglomerative(
                X_sample, n_clusters, linkage_method, metric
            )
            row = {
                "n_clusters": n_clusters,
                "linkage": linkage_method,
                "metric": metric,
            }
            row.update(score_config(X_sample, labels, elapsed))
            rows.append(row)
            print(
                f"{linkage_method:>8} ({metric:>9})  k={n_clusters}  "
                f"Silhouette={row['silhouette']:.3f}  "
                f"Davies-Bouldin={row['davies_bouldin']:.3f}  "
                f"MinShare={row['min_cluster_share']:.3f}"
            )

    results = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(tables_dir / "agglomerative_tuning_results.csv", index=False)
    return results

# Purpose: Pick the winner objectively. This is the most important function to understand.

# Input: results (the 35-row DataFrame).
# Output: {'n_clusters': 6, 'linkage': 'ward', 'metric': 'euclidean'}.
def select_best_config(results):
    """Select the best configuration using Silhouette and Davies-Bouldin equally."""
    eligible = results[
        (results["n_clusters"] >= MIN_CLUSTERS)
        & (results["min_cluster_share"] >= MIN_CLUSTER_SHARE)
    ].copy()

    if eligible.empty:
        eligible = results[results["n_clusters"] >= MIN_CLUSTERS].copy()
    if eligible.empty:
        eligible = results.copy()

    eligible["silhouette_rank"] = eligible["silhouette"].rank(ascending=False)
    eligible["davies_bouldin_rank"] = eligible["davies_bouldin"].rank(ascending=True)
    eligible["combined_rank"] = (
        eligible["silhouette_rank"] + eligible["davies_bouldin_rank"]
    )

    best = eligible.sort_values(
        ["combined_rank", "silhouette"], ascending=[True, False]
    ).iloc[0]

    return {
        "n_clusters": int(best["n_clusters"]),
        "linkage": str(best["linkage"]),
        "metric": str(best["metric"]),
    }

# Purpose: Draw the tuning curves.

# Input: results, figures_dir.
# Output: agglomerative_silhouette_dbi.png.
def plot_metrics(results, figures_dir):
    """Plot Silhouette and Davies-Bouldin across k for every (linkage, metric)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for (linkage_method, metric), group in results.groupby(["linkage", "metric"]):
        label = f"{linkage_method} ({metric})"
        axes[0].plot(group["n_clusters"], group["silhouette"], marker="o", label=label)
        axes[1].plot(group["n_clusters"], group["davies_bouldin"], marker="o", label=label)

    axes[0].set_title("Agglomerative: Silhouette (higher is better)")
    axes[1].set_title("Agglomerative: Davies-Bouldin (lower is better)")
    for ax in axes:
        ax.set_xlabel("Number of clusters (k)")
        ax.legend(fontsize=8)

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "agglomerative_silhouette_dbi.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

# Purpose: Draw the merge tree and the cut line for the chosen k.

# Input: X_sample, linkage_method, metric, n_clusters, figures_dir.
# Output: agglomerative_dendrogram.png.
def plot_dendrogram(X_sample, linkage_method, metric, n_clusters, figures_dir):
    """Plot a truncated hierarchical dendrogram with the cut threshold for k clusters."""
    scipy_metric = SCIPY_METRIC_MAP[metric]
    Z = scipy_linkage(X_sample, method=linkage_method, metric=scipy_metric)

    # Midpoint merge distance that yields exactly n_clusters groups
    cut_height = float(0.5 * (Z[-n_clusters, 2] + Z[-(n_clusters - 1), 2]))

    fig, ax = plt.subplots(figsize=(13, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=8.5,
        show_contracted=True,
        color_threshold=cut_height,
        ax=ax,
    )
    ax.axhline(
        y=cut_height,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Cut for k = {n_clusters} (distance = {cut_height:.2f})",
    )
    ax.set_title(
        f"Agglomerative Dendrogram (Sample n={len(X_sample):,}, "
        f"linkage={linkage_method}, metric={metric}, top 30 merges)"
    )
    ax.set_xlabel("Cluster / Sample Count (in parentheses)")
    ax.set_ylabel("Merge Distance")
    ax.legend(loc="upper right")

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "agglomerative_dendrogram.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

# Purpose: Turn cluster numbers into business meaning.

# Input: df_sample (original values, not scaled), labels, tables_dir.
# Output: a 6-row profile table, also saved to agglomerative_cluster_profiles.csv.
def profile_clusters(df_sample, labels, tables_dir):
    """Compute interpretable cluster profiles.

    IsCanceled is summarized only AFTER clustering to interpret segments;
    it is never used as a clustering input or selection metric.
    """
    profiled = df_sample.assign(Cluster=labels)
    profile = profiled.groupby("Cluster")[CLUSTERING_FEATURES].mean()
    profile["Bookings"] = profiled.groupby("Cluster").size()
    profile["Share_%"] = profile["Bookings"] / len(profiled) * 100
    profile["CancelRate_%"] = profiled.groupby("Cluster")["IsCanceled"].mean() * 100

    tables_dir.mkdir(parents=True, exist_ok=True)
    profile.round(2).to_csv(tables_dir / "agglomerative_cluster_profiles.csv")
    return profile.round(2)

# Purpose: Save the results so the app can load them without retraining (a PDF requirement).

# Input: model, scaler, best_params, sample_indices, artifacts_dir.
# Output: 4 .joblib files in artifacts/, which are not pushed to Git.
def save_final_agglomerative(model, scaler, best_params, sample_indices, artifacts_dir):
    """Save the fitted agglomerative model, scaler, and sample metadata."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifacts_dir / "agglomerative_model.joblib")
    joblib.dump(scaler, artifacts_dir / "agglomerative_scaler.joblib")
    joblib.dump(CLUSTERING_FEATURES, artifacts_dir / "agglomerative_features.joblib")
    joblib.dump(
        {
            "best_params": best_params,
            "sample_size": len(sample_indices),
            "random_state": RANDOM_STATE,
        },
        artifacts_dir / "agglomerative_metadata.joblib",
    )


def main():
    config = load_config()
    tables_dir = PROJECT_ROOT / config["tables_dir"]
    figures_dir = PROJECT_ROOT / config["figures_dir"]
    artifacts_dir = PROJECT_ROOT / config["artifacts_dir"]

    X_full, scaler, df_full = prepare_clustering_matrix()
    X_sample, df_sample, sample_indices = draw_representative_sample(X_full, df_full)
    print(
        f"Full cleaned dataset: {len(X_full):,} rows | "
        f"Representative sample: {len(X_sample):,} rows on {X_sample.shape[1]} features\n"
    )

    print("Sample representativeness check (Full vs Sample):")
    rep_check = verify_sample_representativeness(df_full, df_sample, tables_dir)
    print(rep_check.to_string(index=False))

    print("\nBaseline Agglomerative:", BASELINE_PARAMS)
    baseline = run_baseline(X_sample)
    print(
        f"  Silhouette={baseline['silhouette']:.3f}  "
        f"Davies-Bouldin={baseline['davies_bouldin']:.3f}\n"
    )

    print("Tuning Agglomerative Clustering (linkage, metric, k)...")
    results = tune_agglomerative(X_sample, tables_dir)
    plot_metrics(results, figures_dir)

    best_params = select_best_config(results)
    print(f"\nSelected configuration: {best_params}")

    final_model, final_labels, elapsed = fit_agglomerative(X_sample, **best_params)
    optimized = {**best_params, **score_config(X_sample, final_labels, elapsed)}

    comparison = build_comparison_table(
        [
            {"algorithm": "Agglomerative", "configuration": "baseline", **baseline},
            {"algorithm": "Agglomerative", "configuration": "optimized", **optimized},
        ],
        save_path=tables_dir / "agglomerative_baseline_vs_optimized.csv",
    )
    print("\nBaseline vs Optimized:")
    print(
        comparison[
            ["configuration", "n_clusters", "linkage", "metric", "silhouette", "davies_bouldin"]
        ].round(3).to_string(index=False)
    )

    plot_dendrogram(
        X_sample,
        best_params["linkage"],
        best_params["metric"],
        best_params["n_clusters"],
        figures_dir,
    )
    plot_clusters_pca(
        X_sample,
        final_labels,
        f"Agglomerative clusters (k={best_params['n_clusters']}, "
        f"{best_params['linkage']}, {best_params['metric']}) in PCA space",
        "agglomerative_clusters_pca.png",
        figures_dir=figures_dir,
        point_size=10,
        alpha=0.6,
    )

    print("\nCluster profiles (sample):")
    print(profile_clusters(df_sample, final_labels, tables_dir).to_string())

    save_final_agglomerative(
        final_model, scaler, best_params, sample_indices, artifacts_dir
    )
    print("\nSaved model to artifacts/ and results to outputs/")


if __name__ == "__main__":
    main()