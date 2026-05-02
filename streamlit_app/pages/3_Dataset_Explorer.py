"""
pages/3_Dataset_Explorer.py
----------------------------
Exploratory Data Analysis of the QuickDraw-MNIST dataset:
  - Class distribution
  - Sample images per class
  - PCA 2-D scatter (colour-coded by class)
  - Pixel intensity statistics

Data is loaded from the training artefacts saved by train_models.py
(a 5 k-sample subset for performance) and from preprocessed_data.npz.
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
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not models_exist():
    st.error("Models not found. Run `python3 train_models.py` first.")
    st.stop()

# ── Load data (cached) ────────────────────────────────────────────────────────
meta        = load_metadata()
CLASS_NAMES = meta["class_names"]

# We use the KNN training subset (10 k samples) for EDA — it's already in memory
X_knn_pca, X_knn_raw, y_knn = load_knn_arrays()
X_2d, y_2d                  = load_scatter_data()

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("📊 Dataset Explorer")
st.sidebar.info(
    "All visualisations use a **10 k stratified subset** of the training data "
    "to keep rendering fast."
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Dataset Explorer")
st.markdown(
    """
    Exploratory analysis of the
    [QuickDraw-MNIST](https://huggingface.co/datasets/oriyonay/quickdraw-mnist)
    dataset — 100,000 grayscale 64 × 64 sketches, 20 classes.
    """
)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 · Dataset overview
# ═══════════════════════════════════════════════════════════════════════════════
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

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 · Class distribution
# ═══════════════════════════════════════════════════════════════════════════════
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

with st.expander("Distribution table"):
    st.dataframe(
        df_dist.assign(**{"% of total": (df_dist["Count"] / df_dist["Count"].sum() * 100)
                         .round(1)}),
        use_container_width=True,
        hide_index=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 · Sample images
# ═══════════════════════════════════════════════════════════════════════════════
st.header("3 · Sample Images per Class")

n_per_class = st.slider("Samples per class to display", 3, 8, 5, key="n_samples")

fig_samples = plot_class_samples(X_knn_raw, y_knn, CLASS_NAMES,
                                 n_per_class=n_per_class)
st.pyplot(fig_samples)
plt.close(fig_samples)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 · PCA 2-D scatter
# ═══════════════════════════════════════════════════════════════════════════════
st.header("4 · PCA 2-D Scatter — Training Data Distribution")
st.markdown(
    "Each point is a training sketch projected onto the first two principal "
    "components. Clusters indicate classes that are visually similar in the "
    "reduced PCA space."
)

# Class filter multiselect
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

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 · Pixel statistics per class
# ═══════════════════════════════════════════════════════════════════════════════
st.header("5 · Pixel Intensity Statistics per Class")
st.caption(
    "Mean pixel intensity per class (10 k subset). Higher values mean "
    "more white area (more ink on the sketch)."
)

mean_per_class = [X_knn_raw[y_knn == c].mean() for c in range(len(CLASS_NAMES))]
std_per_class  = [X_knn_raw[y_knn == c].std()  for c in range(len(CLASS_NAMES))]

fig_stats, ax_stats = plt.subplots(figsize=(12, 4))
x_pos = np.arange(len(CLASS_NAMES))
ax_stats.bar(x_pos, mean_per_class, yerr=std_per_class, capsize=3,
             color="steelblue", alpha=0.8, edgecolor="none")
ax_stats.set_xticks(x_pos)
ax_stats.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
ax_stats.set_title("Mean ± Std Pixel Intensity per Class", fontsize=12)
ax_stats.set_ylabel("Mean pixel value [0, 1]")
ax_stats.grid(axis="y", alpha=0.3)
plt.tight_layout()
st.pyplot(fig_stats)
plt.close(fig_stats)

# ── Mean class images ─────────────────────────────────────────────────────────
st.subheader("Average Sketch per Class")
st.caption(
    "Pixel-wise average over all training images in each class — "
    "a 'prototype' of what a typical sketch looks like."
)

fig_avg, axes = plt.subplots(4, 5, figsize=(12, 10))
for c, ax in enumerate(axes.flatten()):
    mask     = y_knn == c
    avg_img  = X_knn_raw[mask].mean(axis=0).reshape(64, 64)
    ax.imshow(avg_img, cmap="gray", vmin=0, vmax=1)
    ax.set_title(CLASS_NAMES[c], fontsize=8)
    ax.axis("off")
fig_avg.suptitle("Mean Image per Class", fontsize=13)
plt.tight_layout()
st.pyplot(fig_avg)
plt.close(fig_avg)
