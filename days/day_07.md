# Day 7 — Tuesday 3 June · App Utilities (src/)

**Delia:** Branch `feature/app-utilities` — all three `src/` modules
**Sara:** Branch `feature/dataset-explorer-page` — starts Dataset Explorer page

---

## DELIA — Branch: `feature/app-utilities`

```bash
git switch main && git pull
git branch feature/app-utilities && git switch feature/app-utilities
```

### Commit 1 — ~09:18 — `feat: implement model_loader.py with st.cache_resource loaders`

**Create file: `streamlit_app/src/model_loader.py`** — full content:

```python
"""
src/model_loader.py
-------------------
Cached loaders for all model artefacts.

All functions use @st.cache_resource so objects are loaded once per
server process and shared across reruns — avoiding expensive repeated
deserialisation on every widget interaction.
"""

import os
import numpy as np
import joblib
import streamlit as st

_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _path(filename: str) -> str:
    return os.path.join(_MODELS_DIR, filename)


def models_exist() -> bool:
    required = ["scaler.pkl", "pca.pkl", "knn.pkl", "lr.pkl",
                "svm.pkl", "dt.pkl", "rf.pkl", "xgb.pkl", "metadata.pkl"]
    return all(os.path.exists(_path(f)) for f in required)


@st.cache_resource(show_spinner="Loading scaler …")
def load_scaler():
    return joblib.load(_path("scaler.pkl"))


@st.cache_resource(show_spinner="Loading PCA …")
def load_pca():
    return joblib.load(_path("pca.pkl"))


@st.cache_resource(show_spinner="Loading PCA-2D …")
def load_pca2d():
    return joblib.load(_path("pca2d.pkl"))


@st.cache_resource(show_spinner="Loading KNN …")
def load_knn():
    return joblib.load(_path("knn.pkl"))


@st.cache_resource(show_spinner="Loading Logistic Regression …")
def load_lr():
    return joblib.load(_path("lr.pkl"))


@st.cache_resource(show_spinner="Loading SVM …")
def load_svm():
    return joblib.load(_path("svm.pkl"))


@st.cache_resource(show_spinner="Loading Decision Tree ...")
def load_dt():
    return joblib.load(_path("dt.pkl"))


@st.cache_resource(show_spinner="Loading Random Forest ...")
def load_rf():
    return joblib.load(_path("rf.pkl"))


@st.cache_resource(show_spinner="Loading XGBoost ...")
def load_xgb():
    return joblib.load(_path("xgb.pkl"))


@st.cache_resource(show_spinner="Loading metadata …")
def load_metadata():
    return joblib.load(_path("metadata.pkl"))


@st.cache_resource(show_spinner="Loading accuracies …")
def load_accuracies():
    return joblib.load(_path("accuracies.pkl"))


@st.cache_resource(show_spinner="Loading confusion matrices …")
def load_conf_matrices():
    return joblib.load(_path("conf_matrices.pkl"))


@st.cache_resource(show_spinner="Loading KNN support arrays …")
def load_knn_arrays():
    """Returns (X_knn_pca, X_knn_raw, y_knn)."""
    return (
        np.load(_path("X_knn_pca.npy")),
        np.load(_path("X_knn_raw.npy")),
        np.load(_path("y_knn.npy")),
    )


@st.cache_resource(show_spinner="Loading 2-D scatter data …")
def load_scatter_data():
    """Returns (X_2d, y) — small subset for the PCA scatter plot."""
    return (
        np.load(_path("X_train_2d.npy")),
        np.load(_path("y_train_2d.npy")),
    )


def load_all_models():
    """Convenience: return dict mapping display name → model object."""
    return {
        "KNN (k=5)":           load_knn(),
        "Logistic Regression": load_lr(),
        "SVM (LinearSVC)":     load_svm(),
        "Decision Tree":       load_dt(),
        "Random Forest":       load_rf(),
        "XGBoost":             load_xgb(),
    }
```

```bash
git add streamlit_app/src/model_loader.py
git commit -m "feat: implement model_loader.py with st.cache_resource loaders"
```

---

### Commit 2 — ~10:15 — `refactor: upgrade train_models.py — add HOG feature extraction`

Looking at the day-6 results, raw pixel values are a weak signal for sketches — edges and gradients matter far more. Refactor `train_models.py` to insert a HOG extraction step between data loading and the scaler.

**At the top of `train_models.py`**, add the import alongside the existing ones:

```python
from skimage.feature import hog
```

**After the imports block**, add the HOG config and helper:

```python
# HOG parameters (must match streamlit_app/src/preprocessing.py exactly)
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), visualize=False)


def extract_hog_batch(X_flat, img_shape=(64, 64)):
    """Extract HOG features from a batch of flattened images."""
    feats = []
    for x in X_flat:
        fd = hog(x.reshape(img_shape), **HOG_PARAMS)
        feats.append(fd)
    return np.array(feats, dtype=np.float32)
```

**After the `# ── 1. Load data` block**, insert the new extraction step:

```python
# ── 1b. HOG feature extraction ───────────────────────────────────────────────
print("\nExtracting HOG features ...")
t0 = time.time()
X_train_hog = extract_hog_batch(X_train)
X_test_hog  = extract_hog_batch(X_test)
n_hog = X_train_hog.shape[1]
print(f"  HOG features per image: {n_hog}  ({time.time()-t0:.1f}s)")
```

**Update the `# ── 2. StandardScaler` block** — fit on HOG features instead of raw pixels:

```python
# ── 2. StandardScaler ─────────────────────────────────────────────────────────
print("\nFitting StandardScaler on HOG features ...")
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_hog)   # was X_train
X_test_scaled  = scaler.transform(X_test_hog)         # was X_test
```

**Update the metadata dict** — replace `"feature_type": "raw_pixels"` with HOG info:

```python
metadata = {
    "class_names":                   class_names,
    "n_classes":                     len(class_names),
    "pca_explained_variance_ratio":  pca.explained_variance_ratio_.tolist(),
    "pca_cumulative_variance":       pca.explained_variance_ratio_.cumsum().tolist(),
    "img_size":                      (64, 64),
    "n_pca_components":              100,
    "feature_type":                  "hog",
    "hog_params":                    {k: v for k, v in HOG_PARAMS.items()
                                      if k != "visualize"},
    "n_hog_features":                n_hog,
}
```

Re-run the script to regenerate all model artefacts with the new pipeline:

```bash
python train_models.py
```

```bash
git add train_models.py
git commit -m "refactor: upgrade train_models.py — add HOG feature extraction"
```

---

### Commit 3 — ~11:30 — `feat: implement preprocessing.py — canvas image to PCA feature vector`

**Create file: `streamlit_app/src/preprocessing.py`** — full content:

```python
"""
src/preprocessing.py
--------------------
Convert a raw canvas RGBA array into a model-ready feature vector,
following exactly the same pipeline used during training:

    PIL image (64×64, grayscale, float32 [0,1])
    → StandardScaler
    → PCA (100 components)
    → 1-D feature vector of shape (1, 100)
"""

import numpy as np
from PIL import Image


def canvas_to_feature_vector(
    image_data: np.ndarray,
    scaler,
    pca,
    invert: bool = False,
):
    """
    Parameters
    ----------
    image_data : np.ndarray of shape (H, W, 4)  — RGBA from st_canvas
    scaler     : fitted StandardScaler
    pca        : fitted PCA
    invert     : flip pixel values (255 - x) before scaling

    Returns
    -------
    x_pca  : np.ndarray of shape (1, 100)  — model input
    img_64 : np.ndarray of shape (64, 64)  — resized grayscale image [0,1]
    """
    # 1. RGBA → grayscale
    rgba = image_data.astype(np.uint8)
    pil  = Image.fromarray(rgba, mode="RGBA").convert("L")

    # 2. Resize to 64 × 64
    pil_64 = pil.resize((64, 64), resample=Image.LANCZOS)
    img_64 = np.array(pil_64, dtype=np.float32)     # uint8 [0, 255]

    # 3. Optionally invert (match dataset background convention)
    if invert:
        img_64 = 255.0 - img_64

    # 4. Normalise to [0, 1]  (same as training preprocessing)
    img_norm = img_64 / 255.0                        # float32 [0, 1]

    # 5. HOG features → scaler → PCA (matches training pipeline)
    from skimage.feature import hog as _hog
    hog_feat = _hog(img_norm, orientations=9, pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2), visualize=False)
    x_hog    = hog_feat.reshape(1, -1)               # (1, 1764)
    x_scaled = scaler.transform(x_hog)               # (1, 1764)
    x_pca    = pca.transform(x_scaled)               # (1, 100)

    return x_pca, img_norm


def is_blank(image_data: np.ndarray) -> bool:
    """
    Return True if the canvas has no meaningful content.
    Uses pixel std-dev: a blank canvas is uniform, a drawn canvas is not.
    """
    gray = image_data[:, :, :3].mean(axis=2).astype(np.float32)
    return float(gray.std()) < 4.0


def predict_all(x_pca: np.ndarray, models: dict) -> dict:
    """
    Run prediction + probability for each model.

    Returns
    -------
    dict mapping model_name → {'label': int, 'proba': np.ndarray(n_classes,)}
    """
    results = {}
    for name, model in models.items():
        label = int(model.predict(x_pca)[0])
        proba = model.predict_proba(x_pca)[0]
        results[name] = {"label": label, "proba": proba}
    return results
```

```bash
git add streamlit_app/src/preprocessing.py
git commit -m "feat: implement preprocessing.py — canvas image to PCA feature vector"
```

---

### Commit 4 — ~13:00 — `feat: add plot helpers in visualization.py`

**Create file: `streamlit_app/src/visualization.py`** — full content:

```python
"""
src/visualization.py
--------------------
Reusable Matplotlib / Seaborn helpers.

All functions return (fig, ax) or fig so the caller can call
st.pyplot(fig) and plt.close(fig).  Always closing figures prevents
memory accumulation across reruns.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

matplotlib.rcParams["figure.dpi"] = 100


def plot_confidence_bars(proba, class_names, title="Class Probabilities", top_k=8):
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


def plot_confusion_matrix(cm_data, class_names, title="Confusion Matrix", normalise=True):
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


def plot_pca_scree(cumvar):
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


def plot_pca_components(pca, n_components=16, img_shape=(64, 64)):
    """Visualise the first N principal components."""
    n_features = pca.components_.shape[1]
    n_cols = 8
    n_rows = (n_components + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.6))
    axes = axes.flatten()

    if n_features == img_shape[0] * img_shape[1]:
        for i in range(n_components):
            component = pca.components_[i].reshape(img_shape)
            axes[i].imshow(component, cmap="RdBu_r", aspect="auto")
            axes[i].set_title(f"PC {i+1}", fontsize=7)
            axes[i].axis("off")
        fig.suptitle("PCA Principal Components (Eigensketches)", fontsize=12)
    else:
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


def plot_lr_class_weights(lr, pca, class_names, img_shape=(64, 64)):
    """Project LR weight vectors from PCA space back to feature space."""
    weight_images = lr.coef_ @ pca.components_
    n_features = weight_images.shape[1]
    n_classes = len(class_names)
    n_cols = 5
    n_rows = (n_classes + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.4))
    axes = axes.flatten()

    if n_features == img_shape[0] * img_shape[1]:
        for i, name in enumerate(class_names):
            img = weight_images[i].reshape(img_shape)
            vmax = np.abs(img).max()
            axes[i].imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            axes[i].set_title(name, fontsize=8)
            axes[i].axis("off")
        fig.suptitle("Logistic Regression — Class Weight Images", fontsize=11)
    else:
        for i, name in enumerate(class_names):
            spatial = np.abs(weight_images[i]).reshape(7, 7, 36).sum(axis=-1)
            axes[i].imshow(spatial, cmap="hot", aspect="auto")
            axes[i].set_title(name, fontsize=8)
            axes[i].axis("off")
        fig.suptitle("Logistic Regression — Spatial Activation Maps", fontsize=11)

    for j in range(n_classes, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    return fig


def plot_dt_importances(dt, top_k=20):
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


def plot_pca_scatter(X_2d, y, class_names, highlight_point=None):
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


def plot_knn_neighbours(neighbour_images, neighbour_labels, class_names,
                        distances, img_shape=(64, 64)):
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


def plot_class_samples(X_raw, y, class_names, n_per_class=5, img_shape=(64, 64)):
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


def plot_accuracy_comparison(accuracies):
    """Simple bar chart comparing model test accuracies."""
    names = list(accuracies.keys())
    accs  = [v * 100 for v in accuracies.values()]
    palette = ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b", "#b279a2"]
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
```

```bash
git add streamlit_app/src/visualization.py
git commit -m "feat: add plot helpers in visualization.py"
git push -u origin feature/app-utilities
```

Sara opens MR #10:
- Title: `feat: app utilities — model_loader, preprocessing, visualization modules`
- Description: `Closes #13`
- Assign Delia as reviewer. Delia approves (~1h). **Sara merges**.

```bash
git switch main && git pull
git branch -d feature/app-utilities
```

---

## SARA — Branch: `feature/dataset-explorer-page`

```bash
git switch main && git pull
git branch feature/dataset-explorer-page && git switch feature/dataset-explorer-page
```

### Commit 1 — ~14:25 — `feat: add class distribution bar chart to Dataset Explorer`

**Create `streamlit_app/pages/3_Dataset_Explorer.py`** — paste the first section:

```python
"""
pages/3_Dataset_Explorer.py
----------------------------
Exploratory Data Analysis of the QuickDraw-MNIST dataset.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.model_loader import (
    models_exist, load_metadata, load_knn_arrays, load_scatter_data,
)
from src.visualization import plot_pca_scatter, plot_class_samples

st.set_page_config(
    page_title="Dataset Explorer — QuickDraw Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

if not models_exist():
    st.error("Models not found. Run `python3 train_models.py` first.")
    st.stop()

meta        = load_metadata()
CLASS_NAMES = meta["class_names"]
X_knn_pca, X_knn_raw, y_knn = load_knn_arrays()
X_2d, y_2d                  = load_scatter_data()

st.sidebar.header("Dataset Explorer")
st.sidebar.info(
    "All visualisations use a **10k stratified subset** of the training data "
    "to keep rendering fast."
)

st.title("Dataset Explorer")
st.markdown(
    """
    Exploratory analysis of the
    [QuickDraw-MNIST](https://huggingface.co/datasets/oriyonay/quickdraw-mnist)
    dataset — 100,000 grayscale 64 × 64 sketches, 20 classes.
    """
)

# SECTION 1 · Dataset overview
st.header("1 · Dataset Overview")

ov_cols = st.columns(4)
ov_cols[0].metric("Total samples",  "100,000")
ov_cols[1].metric("Classes",        "20")
ov_cols[2].metric("Image size",     "64 × 64 px")
ov_cols[3].metric("Pixel values",   "[0, 1] float32")

st.markdown(
    """
    | Split | Samples |
    |---|---|
    | Training   | 80,000 (80 %) |
    | Test       | 20,000 (20 %) |
    """
)

# SECTION 2 · Class distribution
st.header("2 · Class Distribution")
st.caption("Counts from the 10 k KNN training subset (stratified, 500 per class).")

counts = np.bincount(y_knn, minlength=len(CLASS_NAMES))
df_dist = pd.DataFrame({"Class": CLASS_NAMES, "Count": counts})

fig_dist, ax_dist = plt.subplots(figsize=(12, 4))
palette = plt.cm.tab20(np.linspace(0, 1, len(CLASS_NAMES)))
ax_dist.bar(CLASS_NAMES, counts, color=palette, edgecolor="none")
ax_dist.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
ax_dist.set_title("Samples per Class (10 k subset)", fontsize=13)
ax_dist.set_ylabel("Count")
ax_dist.axhline(counts.mean(), color="red", ls="--", lw=1.2,
                label=f"Mean = {counts.mean():.0f}")
ax_dist.legend()
ax_dist.grid(axis="y", alpha=0.3)
plt.tight_layout()
st.pyplot(fig_dist)
plt.close(fig_dist)
```

```bash
git add streamlit_app/pages/3_Dataset_Explorer.py
git commit -m "feat: add class distribution bar chart to Dataset Explorer"
```

---

### Commit 2 — ~15:58 — `feat: add configurable sample image grid per class`

Append to `3_Dataset_Explorer.py`:

```python
# SECTION 3 · Sample images
st.header("3 · Sample Images per Class")

n_per_class = st.slider("Samples per class to display", 3, 8, 5, key="n_samples")

fig_samples = plot_class_samples(X_knn_raw, y_knn, CLASS_NAMES,
                                 n_per_class=n_per_class)
st.pyplot(fig_samples)
plt.close(fig_samples)
```

```bash
git add streamlit_app/pages/3_Dataset_Explorer.py
git commit -m "feat: add configurable sample image grid per class"
```

---

### Commit 3 — ~17:32 — `feat: add PCA 2D scatter with per-class colour coding and class filter`

Append to `3_Dataset_Explorer.py`:

```python
# SECTION 4 · PCA 2-D scatter
st.header("4 · PCA 2-D Scatter — Training Data Distribution")
st.markdown(
    "Each point is a training sketch projected onto the first two principal "
    "components. Clusters indicate classes that are visually similar in the "
    "reduced PCA space."
)

selected_classes = st.multiselect(
    "Filter classes (empty = show all)",
    options=CLASS_NAMES,
    default=[],
    key="scatter_classes",
)

X_plot = X_2d
y_plot = y_2d

if selected_classes:
    class_ids = [CLASS_NAMES.index(c) for c in selected_classes]
    mask      = np.isin(y_plot, class_ids)
    X_plot    = X_plot[mask]
    y_plot    = y_plot[mask]

fig_scatter = plot_pca_scatter(X_plot, y_plot, CLASS_NAMES)
st.pyplot(fig_scatter)
plt.close(fig_scatter)
```

```bash
git add streamlit_app/pages/3_Dataset_Explorer.py
git commit -m "feat: add PCA 2D scatter with per-class colour coding and class filter"
git push -u origin feature/dataset-explorer-page
```

> Sara will continue this branch tomorrow with pixel stats and mean images.
> Do NOT open MR yet.
