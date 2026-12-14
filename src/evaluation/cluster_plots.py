"""Shared 2D PCA cluster visualization used across clustering algorithms."""
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_clusters_pca(
    X,
    labels,
    title,
    filename,
    figures_dir=None,
    random_state=42,
    point_size=8,
    alpha=0.55,
):
    """Plot clusters projected onto the first two principal components."""
    X_2d = PCA(n_components=2, random_state=random_state).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=point_size, alpha=alpha
    )
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(*scatter.legend_elements(), title="Cluster")

    out_dir = Path(figures_dir) if figures_dir is not None else Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)