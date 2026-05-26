# Day 8 — Wednesday 4 June · Dataset Explorer finish + Model Explorer

**Sara:** Finishes `feature/dataset-explorer-page`, opens MR, then starts `feature/model-explorer-page`
**Delia:** Branch `feature/draw-predict-page` — starts the Draw & Predict page

---

## SARA — Branch: `feature/dataset-explorer-page` (final commits)

```bash
git switch feature/dataset-explorer-page
```

### Commit 1 — ~14:02 — `feat: add per-class mean sketch visualisation`

Append to `streamlit_app/pages/3_Dataset_Explorer.py`:

```python
# SECTION 5 · Pixel statistics per class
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

# Mean class images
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
```

```bash
git add streamlit_app/pages/3_Dataset_Explorer.py
git commit -m "feat: add per-class mean sketch visualisation (pixel-wise average)"
```

---

### Commit 2 — ~14:58 — `feat: add pixel intensity mean and std bar chart`

> The pixel stats chart was added in the previous commit. This commit adds the distribution table expander.

Append to `3_Dataset_Explorer.py` (right after the class distribution chart from Day 7):

```python
# (insert this right after the class distribution chart in Section 2)
with st.expander("Distribution table"):
    st.dataframe(
        df_dist.assign(**{"% of total": (df_dist["Count"] / df_dist["Count"].sum() * 100)
                         .round(1)}),
        use_container_width=True,
        hide_index=True,
    )
```

> **How to insert it:** In the file, find the `st.pyplot(fig_dist)` / `plt.close(fig_dist)` lines and paste the expander block immediately after.

```bash
git add streamlit_app/pages/3_Dataset_Explorer.py
git commit -m "feat: add pixel intensity mean and std per class chart"
```

```bash
git push origin feature/dataset-explorer-page
```

**Delia opens MR #11**:
- Title: `feat: Dataset Explorer page — class distribution, sample images, PCA scatter, pixel statistics`
- Description: `Closes #12`
- Assign Sara as reviewer. Sara approves. **Delia merges**.

```bash
git switch main && git pull
git branch -d feature/dataset-explorer-page
```

---

## SARA — Branch: `feature/model-explorer-page`

```bash
git switch main && git pull
git branch feature/model-explorer-page && git switch feature/model-explorer-page
```

### Commit 1 — ~15:44 — `feat: add test accuracy comparison chart to Model Explorer`

**Create `streamlit_app/pages/2_Model_Explorer.py`** with:

```python
"""
pages/2_Model_Explorer.py
--------------------------
Deep-dive into each model's internals:
  - Test accuracy comparison
  - Confusion matrices (interactive toggle per model)
  - Logistic Regression class-weight images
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

meta        = load_metadata()
accuracies  = load_accuracies()
conf_mats   = load_conf_matrices()
pca         = load_pca()
CLASS_NAMES = meta["class_names"]
cumvar      = meta["pca_cumulative_variance"]

st.sidebar.header("Model Explorer")
st.sidebar.info(
    "This page visualises the internals of each trained model — "
    "no retraining happens here."
)

st.title("Model Explorer")
st.markdown(
    "Detailed analysis of all classifiers trained on the "
    "QuickDraw-MNIST dataset."
)

# SECTION 1 · Accuracy overview
st.header("1 · Test Accuracy Comparison")

metric_cols = st.columns(len(accuracies))
palette     = ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b", "#b279a2"]
for col, (name, acc), color in zip(metric_cols, accuracies.items(), palette):
    col.metric(label=name, value=f"{acc*100:.2f}%")

fig_acc = plot_accuracy_comparison(accuracies)
st.pyplot(fig_acc)
plt.close(fig_acc)

df_acc = pd.DataFrame(
    [(k, f"{v*100:.2f}%") for k, v in accuracies.items()],
    columns=["Model", "Test Accuracy"],
).sort_values("Test Accuracy", ascending=False)
st.dataframe(df_acc, use_container_width=True, hide_index=True)
```

```bash
git add streamlit_app/pages/2_Model_Explorer.py
git commit -m "feat: add test accuracy comparison chart to Model Explorer"
```

---

### Commit 2 — ~16:40 — `feat: add tabbed confusion matrices with normalise toggle`

Append to `2_Model_Explorer.py`:

```python
# SECTION 2 · Confusion matrices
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

        cm_arr  = np.array(cm_data, dtype=float)
        recall  = cm_arr.diagonal() / cm_arr.sum(axis=1).clip(min=1)
        df_cls  = pd.DataFrame({"Class": CLASS_NAMES, "Recall": (recall * 100).round(1)})
        df_cls  = df_cls.sort_values("Recall", ascending=False).reset_index(drop=True)
        with st.expander("Per-class recall table"):
            st.dataframe(df_cls, use_container_width=True, hide_index=True)
```

```bash
git add streamlit_app/pages/2_Model_Explorer.py
git commit -m "feat: add tabbed confusion matrices with normalise toggle"
```

---

### Commit 3 — ~17:55 — `feat: add LR class weight images and PCA eigensketches gallery`

Append to `2_Model_Explorer.py`:

```python
# SECTION 3 · PCA internals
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
fig_comps = plot_pca_components(pca, n_components=n_components_slider)
st.pyplot(fig_comps)
plt.close(fig_comps)

# SECTION 4 · LR class weight images
st.header("4 · Logistic Regression — Spatial Activation Maps")
st.markdown(
    r"""
    Each image shows which spatial regions the model focuses on for each class,
    projected from PCA space back to HOG feature space
    ( $W_{\text{HOG}} = W_{\text{PCA}} \cdot V^T$ ).
    """
)
lr  = load_lr()
fig_lr = plot_lr_class_weights(lr, pca, CLASS_NAMES)
st.pyplot(fig_lr)
plt.close(fig_lr)

with st.expander("Raw coefficient heatmap (PCA space)"):
    fig_coef, ax_coef = plt.subplots(figsize=(12, 5))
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
```

```bash
git add streamlit_app/pages/2_Model_Explorer.py
git commit -m "feat: add LR class weight images and PCA eigensketches gallery"
```

---

### Commit 4 — ~18:22 — `feat: add DT feature importances, KNN stats, RF and XGBoost sections`

Append to `2_Model_Explorer.py`:

```python
# SECTION 5 · Decision Tree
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

importances   = dt.feature_importances_
nonzero_feats = (importances > 0).sum()
st.info(
    f"The Decision Tree uses only **{nonzero_feats} / {len(importances)}** "
    f"PCA components (the rest have zero importance)."
)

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

# SECTION 6 · KNN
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

# SECTION 7 · Random Forest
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

# SECTION 8 · XGBoost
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
```

```bash
git add streamlit_app/pages/2_Model_Explorer.py
git commit -m "feat: add DT feature importances, KNN stats, RF and XGBoost sections"
git push -u origin feature/model-explorer-page
```

**Delia opens MR #12**:
- Title: `feat: Model Explorer page — accuracy comparison, confusion matrices, model internals`
- Description: `Closes #11`
- Assign Sara as reviewer. Sara approves (~1h). **Delia merges**.

```bash
git switch main && git pull
git branch -d feature/model-explorer-page
```

---

## DELIA — Branch: `feature/draw-predict-page`

```bash
git switch main && git pull
git branch feature/draw-predict-page && git switch feature/draw-predict-page
```

### Commit 1 — ~09:30 — `feat: add st-canvas drawing widget with white-on-black brush`

**Create `streamlit_app/pages/1_Draw_and_Predict.py`** — paste only the first part:

```python
"""
pages/1_Draw_and_Predict.py
----------------------------
Main interaction page: draw a sketch on a canvas, run it through
multiple classifiers simultaneously, and visualise predictions.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.model_loader import (
    models_exist, load_scaler, load_pca, load_metadata,
    load_knn, load_knn_arrays,
)
from src.preprocessing import canvas_to_feature_vector, is_blank, predict_all
from src.visualization import (
    plot_confidence_bars, plot_knn_neighbours, plot_pca_scatter,
)

st.set_page_config(
    page_title="Draw and Predict — QuickDraw Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

if not models_exist():
    st.error("Models not found. Run `python3 train_models.py` from the project root first.")
    st.stop()

scaler = load_scaler()
pca    = load_pca()
meta   = load_metadata()
CLASS_NAMES = meta["class_names"]

for key, default in [
    ("predictions", None),
    ("img_64", None),
    ("x_pca", None),
    ("pca2d_point", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

st.sidebar.header("Controls")

MODEL_KEYS = {
    "KNN (k=5)":           "knn",
    "Logistic Regression": "lr",
    "SVM (LinearSVC)":     "svm",
    "Decision Tree":       "dt",
    "Random Forest":       "rf",
    "XGBoost":             "xgb",
}
selected_models = st.sidebar.multiselect(
    "Models to run",
    options=list(MODEL_KEYS.keys()),
    default=list(MODEL_KEYS.keys()),
    key="selected_models",
)

stroke_width = st.sidebar.slider("Brush size", 4, 30, 14, key="brush")
top_k = st.sidebar.slider("Confidence bars to show", 5, 20, 8, key="top_k")

st.sidebar.divider()
st.sidebar.info(
    "**Drawing tips:**\n"
    "- Use bold, single-stroke lines\n"
    "- Keep it simple — Quick Draw style\n"
    "- Centre your sketch on the canvas\n"
    "- White strokes on black matches the training data"
)

st.title("Draw and Predict")
st.markdown(
    "Draw a sketch on the canvas below, then click **Classify Sketch** "
    "to run all selected models simultaneously."
)

with st.expander("Drawable classes (20 total) — click to expand", expanded=False):
    cls_cols = st.columns(10)
    for i, name in enumerate(CLASS_NAMES):
        cls_cols[i % 10].caption(f"**{i}** {name}")

try:
    from streamlit_drawable_canvas import st_canvas
except ImportError:
    st.error("`streamlit-drawable-canvas` is not installed.")
    st.stop()

canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 0)",
    stroke_width=stroke_width,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=380,
    width=380,
    drawing_mode="freedraw",
    update_streamlit=True,
    key="canvas",
)
```

```bash
git add streamlit_app/pages/1_Draw_and_Predict.py
git commit -m "feat: add st-canvas drawing widget with white-on-black brush style"
```

Continue this branch tomorrow (Day 9).

```bash
git push -u origin feature/draw-predict-page
```
