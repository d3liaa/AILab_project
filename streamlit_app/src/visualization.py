"""
src/visualization.py
--------------------
Reusable Matplotlib / Seaborn helpers.

All functions return (fig, ax) or fig so the caller can call
st.pyplot(fig) and plt.close(fig).  Always closing figures prevents
memory accumulation across reruns (PDF slide 24 guideline).
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

matplotlib.rcParams["figure.dpi"] = 100


# ── Prediction confidence bar ─────────────────────────────────────────────────

def plot_confidence_bars(
    proba: np.ndarray,
    class_names,
    title: str = "Class Probabilities",
    top_k: int = 8,
):
    """Horizontal bar chart of top-k class probabilities."""
    idx    = np.argsort(proba)[::-1][:top_k]
    labels = [class_names[i] for i in idx]
    vals   = proba[idx]

    fig, ax = plt.subplots(figsize=(5, max(3, top_k * 0.45)))
    colors  = ["#4c78a8" if i == 0 else "#aec7e8" for i in range(len(vals))]
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="none")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_title(title, fontsize=11)
    ax.axvline(x=0.5, color="red", ls="--", lw=0.8, alpha=0.5)
    for i, (v, lbl) in enumerate(zip(vals[::-1], labels[::-1])):
        ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm_data,
    class_names,
    title: str = "Confusion Matrix",
    normalise: bool = True,
):
    """Seaborn heatmap of a confusion matrix."""
    cm_arr = np.array(cm_data, dtype=float)
    if normalise:
        cm_arr = cm_arr / cm_arr.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_arr, annot=False, cmap="Blues", vmin=0, vmax=1 if normalise else None,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.3, ax=ax,
    )
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0,  labelsize=7)
    plt.tight_layout()
    return fig


# ── PCA scree plot ────────────────────────────────────────────────────────────

def plot_pca_scree(cumvar: list[float]) -> plt.Figure:
    """Cumulative explained variance vs number of PCA components."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(1, len(cumvar) + 1), [v * 100 for v in cumvar],
            marker=".", ms=4, color="steelblue")
    ax.axhline(cumvar[-1] * 100, color="red", ls="--", alpha=0.7,
               label=f"{cumvar[-1]*100:.1f}% at {len(cumvar)} PCs")
    ax.set_title("PCA — Cumulative Explained Variance", fontsize=13)
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Variance (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── PCA components (eigensketches) ────────────────────────────────────────────

def plot_pca_components(
    pca,
    n_components: int = 16,
    img_shape: tuple = (64, 64),
) -> plt.Figure:
    """Visualise the first N principal components.
    Raw-pixel features: shown as 64x64 images.
    HOG features (1764-dim): shown as 7x7 spatial importance maps.
    """
    n_features = pca.components_.shape[1]
    n_cols = 8
    n_rows = (n_components + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.6))
    axes = axes.flatten()

    if n_features == img_shape[0] * img_shape[1]:
        # Raw-pixel mode
        for i in range(n_components):
            component = pca.components_[i].reshape(img_shape)
            axes[i].imshow(component, cmap="RdBu_r", aspect="auto")
            axes[i].set_title(f"PC {i+1}", fontsize=7)
            axes[i].axis("off")
        fig.suptitle("PCA Principal Components (Eigensketches)", fontsize=12)
    else:
        # HOG mode: 1764 = 7 x 7 x 36 — show as spatial importance map
        for i in range(n_components):
            spatial = np.abs(pca.components_[i]).reshape(7, 7, 36).sum(axis=-1)
            axes[i].imshow(spatial, cmap="hot", aspect="auto")
            axes[i].set_title(f"PC {i+1}", fontsize=7)
            axes[i].axis("off")
        fig.suptitle("PCA Components — Spatial HOG Importance (7x7 map)", fontsize=12)

    for j in range(n_components, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    return fig


# ── LR class-weight images (class activation maps) ───────────────────────────

def plot_lr_class_weights(
    lr,
    pca,
    class_names: list[str],
    img_shape: tuple = (64, 64),
) -> plt.Figure:
    """
    Project LR weight vectors from PCA space back to feature space.
    Raw-pixel features: shows pixel-space activation maps.
    HOG features: shows 7x7 spatial importance maps.
    """
    weight_images = lr.coef_ @ pca.components_   # (n_classes, n_features)
    n_features = weight_images.shape[1]

    n_classes = len(class_names)
    n_cols = 5
    n_rows = (n_classes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.4))
    axes = axes.flatten()

    if n_features == img_shape[0] * img_shape[1]:
        # Raw-pixel mode
        for i, name in enumerate(class_names):
            img = weight_images[i].reshape(img_shape)
            vmax = np.abs(img).max()
            axes[i].imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            axes[i].set_title(name, fontsize=8)
            axes[i].axis("off")
        fig.suptitle("Logistic Regression — Class Weight Images\n"
                     "(Blue = suppresses class, Red = activates class)", fontsize=11)
    else:
        # HOG mode: 1764 = 7x7x36 — show spatial importance map per class
        for i, name in enumerate(class_names):
            spatial = np.abs(weight_images[i]).reshape(7, 7, 36).sum(axis=-1)
            axes[i].imshow(spatial, cmap="hot", aspect="auto")
            axes[i].set_title(name, fontsize=8)
            axes[i].axis("off")
        fig.suptitle("Logistic Regression — Spatial Activation Maps\n"
                     "(Bright regions = HOG features most influential for each class)",
                     fontsize=11)

    for j in range(n_classes, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    return fig


# ── Decision-tree feature importances ─────────────────────────────────────────

def plot_dt_importances(dt, top_k: int = 20) -> plt.Figure:
    """Bar chart of the top-k most-used PCA components by the DT."""
    importances = dt.feature_importances_
    idx         = np.argsort(importances)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar([f"PC {i+1}" for i in idx], importances[idx],
           color="coral", edgecolor="none")
    ax.set_title(f"Decision Tree — Top {top_k} PCA Feature Importances", fontsize=12)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Importance")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


# ── PCA 2-D scatter ───────────────────────────────────────────────────────────

def plot_pca_scatter(
    X_2d: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    highlight_point=None,
):
    """2-D scatter of training data in PCA space, coloured by class."""
    n_classes = len(class_names)
    cmap      = cm.get_cmap("tab20", n_classes)
    fig, ax   = plt.subplots(figsize=(8, 6))
    for c in range(n_classes):
        mask = y == c
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   s=4, alpha=0.35, color=cmap(c), label=class_names[c])
    if highlight_point is not None:
        ax.scatter(highlight_point[0, 0], highlight_point[0, 1],
                   s=200, color="red", marker="*", zorder=10, label="Your sketch")
    ax.set_title("PCA 2-D — Training Data Distribution", fontsize=12)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(fontsize=6, ncol=2, markerscale=3)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    return fig


# ── KNN nearest-neighbour grid ────────────────────────────────────────────────

def plot_knn_neighbours(
    neighbour_images: np.ndarray,
    neighbour_labels: np.ndarray,
    class_names: list[str],
    distances: np.ndarray,
    img_shape: tuple = (64, 64),
) -> plt.Figure:
    """Show k nearest-neighbour images as a grid."""
    k    = len(neighbour_images)
    fig, axes = plt.subplots(1, k, figsize=(k * 2, 2.4))
    if k == 1:
        axes = [axes]
    for ax, img, lbl, dist in zip(axes, neighbour_images, neighbour_labels, distances):
        ax.imshow(img.reshape(img_shape), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{class_names[lbl]}\n d={dist:.2f}", fontsize=7)
        ax.axis("off")
    fig.suptitle("KNN — Nearest Neighbours from Training Set", fontsize=10)
    plt.tight_layout()
    return fig


# ── Sample grid ──────────────────────────────────────────────────────────────

def plot_class_samples(
    X_raw: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    n_per_class: int = 5,
    img_shape: tuple = (64, 64),
) -> plt.Figure:
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, n_per_class,
                             figsize=(n_per_class * 1.5, n_classes * 1.6))
    for c in range(n_classes):
        mask = np.where(y == c)[0][:n_per_class]
        for j, idx in enumerate(mask):
            axes[c, j].imshow(X_raw[idx].reshape(img_shape),
                              cmap="gray", vmin=0, vmax=1)
            if j == 0:
                axes[c, j].set_ylabel(class_names[c], fontsize=7, rotation=0,
                                      ha="right", va="center")
            axes[c, j].axis("off")
    fig.suptitle("Sample Images per Class", fontsize=13)
    plt.tight_layout()
    return fig


# ── Model accuracy comparison bar ─────────────────────────────────────────────

def plot_accuracy_comparison(accuracies: dict) -> plt.Figure:
    """Simple bar chart comparing model test accuracies."""
    names = list(accuracies.keys())
    accs  = [v * 100 for v in accuracies.values()]
    palette = ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, accs, color=palette[:len(names)],
                  edgecolor="black", linewidth=0.6)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, min(100, max(accs) + 8))
    ax.set_title("Test Accuracy Comparison", fontsize=13)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig
