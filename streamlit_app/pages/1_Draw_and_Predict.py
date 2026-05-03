"""
pages/1_Draw_and_Predict.py
----------------------------
Main interaction page: draw a sketch on a canvas, run it through
multiple classifiers simultaneously, and visualise predictions.

Architecture (per PDF guidelines):
 - UI Layer  : canvas, sidebar controls, output layout
 - Logic     : src/preprocessing.py, src/model_loader.py
 - State     : st.session_state persists predictions across canvas reruns
 - Caching   : @st.cache_resource in model_loader; no retraining on rerun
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

# ── Guard: models must exist ──────────────────────────────────────────────────
if not models_exist():
    st.error("Models not found. Run `python3 train_models.py` from the project root first.")
    st.stop()

# ── Load artefacts (cached) ───────────────────────────────────────────────────
scaler = load_scaler()
pca    = load_pca()
meta   = load_metadata()
CLASS_NAMES = meta["class_names"]

# ── Session state initialisation ─────────────────────────────────────────────
# Never overwrite user state on rerun
for key, default in [
    ("predictions", None),
    ("img_64", None),
    ("x_pca", None),
    ("pca2d_point", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar controls ──────────────────────────────────────────────────────────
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

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Draw and Predict")
st.markdown(
    "Draw a sketch on the canvas below, then click **Classify Sketch** "
    "to run all selected models simultaneously."
)

# ── Horizontal class list ─────────────────────────────────────────────────────
with st.expander("Drawable classes (20 total) — click to expand", expanded=False):
    cls_cols = st.columns(10)
    for i, name in enumerate(CLASS_NAMES):
        cls_cols[i % 10].caption(f"**{i}** {name}")

# ── Canvas ────────────────────────────────────────────────────────────────────
try:
    from streamlit_drawable_canvas import st_canvas
except ImportError:
    st.error(
        "`streamlit-drawable-canvas` is not installed. "
        "Run: `pip install streamlit-drawable-canvas`"
    )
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

# ── Action buttons ────────────────────────────────────────────────────────────
btn_col1, btn_col2, btn_col3 = st.columns([2, 2, 6])

with btn_col1:
    classify_clicked = st.button("Classify Sketch", type="primary",
                                 use_container_width=True)
with btn_col2:
    if st.button("Clear Results", use_container_width=True):
        st.session_state["predictions"] = None
        st.session_state["img_64"]      = None
        st.session_state["x_pca"]       = None
        st.session_state["pca2d_point"] = None
        st.rerun()

# ── Inference block ───────────────────────────────────────────────────────────
if classify_clicked:
    if canvas_result.image_data is None:
        st.warning("Nothing drawn yet — please draw a sketch first.")
    elif is_blank(canvas_result.image_data):
        st.warning("The canvas appears to be empty. Please draw something.")
    elif not selected_models:
        st.warning("Select at least one model in the sidebar.")
    else:
        with st.spinner("Preprocessing and running inference ..."):
            # Load only the selected models (still cached by model_loader)
            from src.model_loader import load_lr, load_svm, load_dt, load_rf, load_xgb
            loader_map = {
                "KNN (k=5)":           load_knn(),
                "Logistic Regression": load_lr(),
                "SVM (LinearSVC)":     load_svm(),
                "Decision Tree":       load_dt(),
                "Random Forest":       load_rf(),
                "XGBoost":             load_xgb(),
            }
            active_models = {k: loader_map[k] for k in selected_models}

            x_pca, img_64 = canvas_to_feature_vector(
                canvas_result.image_data, scaler, pca, invert=False
            )
            predictions = predict_all(x_pca, active_models)

            # Project input into 2-D PCA space for scatter overlay
            from src.model_loader import load_pca2d
            from skimage.feature import hog as _hog
            pca2d = load_pca2d()
            hog_feat_2d   = _hog(img_64, orientations=9, pixels_per_cell=(8, 8),
                                  cells_per_block=(2, 2), visualize=False)
            scaler_scaled = scaler.transform(hog_feat_2d.reshape(1, -1))
            pca2d_point   = pca2d.transform(scaler_scaled)

            # Persist in session state
            st.session_state["predictions"]  = predictions
            st.session_state["img_64"]       = img_64
            st.session_state["x_pca"]        = x_pca
            st.session_state["pca2d_point"]  = pca2d_point

# ── Display results ───────────────────────────────────────────────────────────
if st.session_state["predictions"] is not None:
    predictions = st.session_state["predictions"]
    img_64      = st.session_state["img_64"]
    x_pca       = st.session_state["x_pca"]

    st.divider()
    st.header("Classification Results")

    # ── Always-visible: what the model received ───────────────────────────────
    pre_col1, pre_col2, pre_col3 = st.columns([1, 2, 3])

    with pre_col1:
        st.markdown("**Model input (64 × 64)**")
        st.caption("This is exactly what was fed to the models after resizing.")
        fig_pre, ax_pre = plt.subplots(figsize=(2, 2))
        ax_pre.imshow(img_64, cmap="gray", vmin=0, vmax=1)
        ax_pre.axis("off")
        st.pyplot(fig_pre)
        plt.close(fig_pre)

    with pre_col2:
        st.markdown("**PCA activations (first 20 PCs)**")
        fig_pca, ax_pca = plt.subplots(figsize=(5, 2))
        ax_pca.bar(range(20), x_pca[0, :20], color="steelblue", edgecolor="none")
        ax_pca.set_xlabel("PC index")
        ax_pca.set_ylabel("Score")
        ax_pca.set_title("PCA Activations", fontsize=9)
        ax_pca.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with pre_col3:
        st.markdown("**Position in training-data PCA space**")
        from src.model_loader import load_scatter_data
        X_2d, y_2d = load_scatter_data()
        from src.visualization import plot_pca_scatter
        pca2d_pt = st.session_state.get("pca2d_point")
        fig_sc = plot_pca_scatter(X_2d, y_2d, CLASS_NAMES,
                                  highlight_point=pca2d_pt)
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    # ── Per-model result columns ──────────────────────────────────────────────
    n_models = len(predictions)
    result_cols = st.columns(n_models)

    for col, (model_name, result) in zip(result_cols, predictions.items()):
        pred_label = result["label"]
        proba      = result["proba"]
        top_class  = CLASS_NAMES[pred_label]
        top_conf   = proba[pred_label]

        with col:
            st.subheader(model_name)
            st.markdown(
                f"<div style='font-size:1.4em; font-weight:bold; color:#4c78a8;'>"
                f"{top_class}</div>"
                f"<div style='color:gray; font-size:0.9em;'>confidence "
                f"{top_conf*100:.1f}%</div>",
                unsafe_allow_html=True,
            )

            fig_bar = plot_confidence_bars(
                proba, CLASS_NAMES,
                title=f"Top {top_k} Probabilities",
                top_k=top_k,
            )
            st.pyplot(fig_bar)
            plt.close(fig_bar)

    # ── KNN-specific: nearest neighbours (behind expander) ───────────────────
    if "KNN (k=5)" in predictions:
        st.divider()
        with st.expander("KNN — Show nearest neighbours from training set", expanded=False):
            with st.spinner("Finding nearest neighbours ..."):
                X_knn_pca, X_knn_raw, y_knn = load_knn_arrays()
                knn_model = load_knn()
                distances, indices = knn_model.kneighbors(x_pca, n_neighbors=5)
                neighbour_imgs  = X_knn_raw[indices[0]]
                neighbour_lbls  = y_knn[indices[0]]
                neighbour_dists = distances[0]

            fig_knn = plot_knn_neighbours(
                neighbour_imgs, neighbour_lbls, CLASS_NAMES, neighbour_dists
            )
            st.pyplot(fig_knn)
            plt.close(fig_knn)

            st.caption(
                "The 5 most similar training sketches in PCA space. "
                "Their majority label gives the KNN prediction."
            )

    # ── Agreement summary ─────────────────────────────────────────────────────
    if len(predictions) > 1:
        st.divider()
        st.subheader("Model Agreement")

        votes = [CLASS_NAMES[r["label"]] for r in predictions.values()]
        unique_votes = set(votes)

        if len(unique_votes) == 1:
            st.success(f"All models agree: **{votes[0]}**")
        else:
            from collections import Counter
            vote_counts = Counter(votes)
            majority    = vote_counts.most_common(1)[0][0]
            st.warning(
                f"Models disagree. Majority vote: **{majority}**. "
                f"Individual votes: {dict(zip(predictions.keys(), votes))}",
            )
