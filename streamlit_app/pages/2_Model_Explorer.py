"""
pages/2_Model_Explorer.py
--------------------------
Deep-dive into each model's internals:
  - Test accuracy comparison
  - Confusion matrices (interactive toggle per model)
  - Logistic Regression class-weight images (pixel-space projections)
  - Decision Tree: feature importances + tree statistics
  - PCA: scree plot + eigencomponent gallery
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.model_loader import (
    models_exist, load_metadata, load_accuracies, load_conf_matrices,
    load_pca, load_lr, load_dt, load_rf, load_xgb,
)
from src.visualization import (
    plot_accuracy_comparison,
    plot_confusion_matrix,
    plot_lr_class_weights,
    plot_dt_importances,
    plot_pca_scree,
    plot_pca_components,
)

st.set_page_config(
    page_title="Model Explorer — QuickDraw Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

if not models_exist():
    st.error("Models not found. Run `python3 train_models.py` first.")
    st.stop()

# ── Load (all cached) ────────────────────────────────────────────────────────
meta        = load_metadata()
accuracies  = load_accuracies()
conf_mats   = load_conf_matrices()
pca         = load_pca()
CLASS_NAMES = meta["class_names"]
cumvar      = meta["pca_cumulative_variance"]

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("Model Explorer")
st.sidebar.info(
    "This page visualises the internals of each trained model — "
    "no retraining happens here."
)

# ── Page header ────────────────────────────────────────────────────────────
st.title("Model Explorer")
st.markdown(
    "Detailed analysis of all classifiers trained on the "
    "QuickDraw-MNIST dataset."
)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 · Accuracy overview
# ═══════════════════════════════════════════════════════════════════════════════
st.header("1 · Test Accuracy Comparison")

metric_cols = st.columns(len(accuracies))
palette     = ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
for col, (name, acc), color in zip(metric_cols, accuracies.items(), palette):
    col.metric(label=name, value=f"{acc*100:.2f}%")

fig_acc = plot_accuracy_comparison(accuracies)
st.pyplot(fig_acc)
plt.close(fig_acc)

# Table
df_acc = pd.DataFrame(
    [(k, f"{v*100:.2f}%") for k, v in accuracies.items()],
    columns=["Model", "Test Accuracy"],
).sort_values("Test Accuracy", ascending=False)
st.dataframe(df_acc, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 · Confusion matrices
# ═══════════════════════════════════════════════════════════════════════════════
st.header("2 · Confusion Matrices")

norm_toggle = st.checkbox("Normalise by true class (show recall per class)",
                          value=True, key="cm_norm")

cm_tabs = st.tabs(list(conf_mats.keys()))
for tab, (model_name, cm_data) in zip(cm_tabs, conf_mats.items()):
    with tab:
        acc_pct = accuracies.get(model_name, 0) * 100
        fig_cm = plot_confusion_matrix(
            cm_data, CLASS_NAMES,
            title=f"{model_name} — Accuracy {acc_pct:.2f}%",
            normalise=norm_toggle,
        )
        st.pyplot(fig_cm)
        plt.close(fig_cm)

        # Per-class recall
        cm_arr  = np.array(cm_data, dtype=float)
        recall  = cm_arr.diagonal() / cm_arr.sum(axis=1).clip(min=1)
        df_cls  = pd.DataFrame({"Class": CLASS_NAMES, "Recall": (recall * 100).round(1)})
        df_cls  = df_cls.sort_values("Recall", ascending=False).reset_index(drop=True)
        with st.expander("Per-class recall table"):
            st.dataframe(df_cls, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 · PCA internals
# ═══════════════════════════════════════════════════════════════════════════════
st.header("3 · PCA — Dimensionality Reduction")

col_scree, col_info = st.columns([3, 1])
with col_scree:
    fig_scree = plot_pca_scree(cumvar)
    st.pyplot(fig_scree)
    plt.close(fig_scree)

with col_info:
    n_hog = meta.get("n_hog_features", 4096)
    st.metric("Components used",   meta["n_pca_components"])
    st.metric("Variance retained", f"{cumvar[-1]*100:.1f}%")
    st.metric("HOG features in",   f"{n_hog:,}")
    st.metric("Compression ratio", f"{n_hog / meta['n_pca_components']:.0f} x")

n_components_slider = st.slider(
    "Principal components to display",
    min_value=4, max_value=32, value=16, step=4,
    key="pca_n_comps",
)
st.caption(
    "Each subplot shows a principal component. "
    "With HOG features, the maps represent the spatial regions of highest variance "
    "in the HOG descriptor space (7x7 grid over the 64x64 image)."
)
fig_comps = plot_pca_components(pca, n_components=n_components_slider)
st.pyplot(fig_comps)
plt.close(fig_comps)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 · Logistic Regression — class weight images
# ═══════════════════════════════════════════════════════════════════════════════
st.header("4 · Logistic Regression — Spatial Activation Maps")
st.markdown(
    """
    Each image below shows which spatial regions of the sketch the model
    focuses on for each class, projected from PCA space back to HOG feature space
    ( $W_{\\text{HOG}} = W_{\\text{PCA}} \\cdot V^T$ ).

    Brighter regions indicate HOG features that strongly activate that class.
    """
)
lr  = load_lr()
fig_lr = plot_lr_class_weights(lr, pca, CLASS_NAMES)
st.pyplot(fig_lr)
plt.close(fig_lr)

# LR coefficient heatmap (PCA space)
with st.expander("Raw coefficient heatmap (PCA space)"):
    fig_coef, ax_coef = plt.subplots(figsize=(12, 5))
    import matplotlib.pyplot as mpl
    im = ax_coef.imshow(lr.coef_, cmap="RdBu_r", aspect="auto")
    ax_coef.set_xlabel("PCA Component")
    ax_coef.set_ylabel("Class")
    ax_coef.set_yticks(range(len(CLASS_NAMES)))
    ax_coef.set_yticklabels(CLASS_NAMES, fontsize=7)
    ax_coef.set_title("Logistic Regression Weights in PCA Space", fontsize=12)
    plt.colorbar(im, ax=ax_coef, shrink=0.8)
    plt.tight_layout()
    st.pyplot(fig_coef)
    plt.close(fig_coef)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 · Decision Tree internals
# ═══════════════════════════════════════════════════════════════════════════════
st.header("5 · Decision Tree — Feature Importances & Statistics")

dt = load_dt()

stat_cols = st.columns(4)
stat_cols[0].metric("Max depth allowed",   dt.max_depth)
stat_cols[1].metric("Actual depth",        dt.get_depth())
stat_cols[2].metric("Number of leaves",    dt.get_n_leaves())
stat_cols[3].metric("Total tree nodes",    dt.tree_.node_count)

top_k_dt = st.slider("Top PCA features to show", 5, 50, 20, key="dt_topk")
fig_imp = plot_dt_importances(dt, top_k=top_k_dt)
st.pyplot(fig_imp)
plt.close(fig_imp)

# Sparsity info
importances   = dt.feature_importances_
nonzero_feats = (importances > 0).sum()
st.info(
    f"The Decision Tree uses only **{nonzero_feats} / {len(importances)}** "
    f"PCA components (the rest have zero importance)."
)

# Depth distribution
with st.expander("Decision path statistics"):
    st.markdown(
        f"""
        | Statistic | Value |
        |---|---|
        | `max_depth` (set)   | {dt.max_depth} |
        | Actual depth        | {dt.get_depth()} |
        | Leaf nodes          | {dt.get_n_leaves()} |
        | Internal nodes      | {dt.tree_.node_count - dt.get_n_leaves()} |
        | `min_samples_split` | {dt.min_samples_split} |
        | `min_samples_leaf`  | {dt.min_samples_leaf} |
        """
    )

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 · KNN statistics
# ═══════════════════════════════════════════════════════════════════════════════
st.header("6 · K-Nearest Neighbours — Configuration")

knn_cols = st.columns(3)
knn_cols[0].metric("k (neighbours)", 5)
knn_cols[1].metric("Distance metric", "Euclidean")
knn_cols[2].metric("Training subset size", "10,000")

st.info(
    "KNN is a **lazy learner** — it stores the entire training set and searches "
    "it at inference time.  We use a stratified 10k subset (500 samples/class) "
    "to keep inference latency acceptable (O(N·d) per query in PCA space)."
)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 · Random Forest
# ═══════════════════════════════════════════════════════════════════════════════
st.header("7 · Random Forest — Feature Importances")

rf = load_rf()

rf_stat_cols = st.columns(3)
rf_stat_cols[0].metric("Estimators", rf.n_estimators)
rf_stat_cols[1].metric("Max features", "sqrt")
rf_stat_cols[2].metric("OOB score", "not computed")

top_k_rf = st.slider("Top PCA features to show", 5, 50, 20, key="rf_topk")
fig_rf_imp = plot_dt_importances(rf, top_k=top_k_rf)
st.pyplot(fig_rf_imp)
plt.close(fig_rf_imp)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 · XGBoost
# ═══════════════════════════════════════════════════════════════════════════════
st.header("8 · XGBoost — Feature Importances")

xgb_model = load_xgb()

xgb_stat_cols = st.columns(3)
xgb_stat_cols[0].metric("Estimators", xgb_model.n_estimators)
xgb_stat_cols[1].metric("Max depth", xgb_model.max_depth)
xgb_stat_cols[2].metric("Learning rate", xgb_model.learning_rate)

top_k_xgb = st.slider("Top PCA features to show", 5, 50, 20, key="xgb_topk")
fig_xgb_imp = plot_dt_importances(xgb_model, top_k=top_k_xgb)
st.pyplot(fig_xgb_imp)
plt.close(fig_xgb_imp)
