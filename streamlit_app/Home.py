"""
app.py — Entry point for the QuickDraw Sketch Classifier demo.

Run with:
    streamlit run streamlit_app/app.py
"""

import streamlit as st

# ── Page config: MUST be first Streamlit call ─────────────────────────────────
st.set_page_config(
    page_title="Home — QuickDraw Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("QuickDraw Classifier")
st.sidebar.markdown(
    """
    **Navigate using the pages above.**

    | Page | Description |
    |---|---|
    | Draw and Predict | Draw a sketch, get predictions |
    | Model Explorer | Compare models, see internals |
    | Dataset Explorer | Explore training data and PCA |
    """
)

# ── Home content ──────────────────────────────────────────────────────────────
st.title("QuickDraw Sketch Classifier")
st.markdown(
    """
    **Menniti Delia, Napolitano Sara — AI Lab Project**

    Multi-class sketch classification on the
    [QuickDraw-MNIST dataset](https://huggingface.co/datasets/oriyonay/quickdraw-mnist)
    — 100,000 grayscale 64x64 drawings across **20 classes**.

    The classification pipeline:
    ```
    Raw sketch (64x64)  ->  HOG features (1,764)  ->  StandardScaler  ->  PCA (100 PCs)  ->  Classifier
    ```
    Six classifiers are compared side-by-side:

    | Model | Key detail |
    |---|---|
    | **KNN (k=5)** | Lazy learner; 10k stratified training subset |
    | **Logistic Regression** | `saga` solver; OvR multi-class |
    | **SVM (LinearSVC)** | Platt-calibrated for probability output |
    | **Decision Tree** | CART; max_depth=25 |
    | **Random Forest** | 200 trees; sqrt feature subsampling |
    | **XGBoost** | Gradient boosting; 200 rounds, max_depth=6 |
    """
)

st.divider()

# ── Setup check ──────────────────────────────────────────────────────────────
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
required = ["scaler.pkl", "pca.pkl", "knn.pkl", "lr.pkl", "svm.pkl", "dt.pkl",
            "rf.pkl", "xgb.pkl", "metadata.pkl"]
missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]

if missing:
    st.warning(
        "**Models not found.** Run the training script once before using the app:",
    )
    st.code("python3 train_models.py", language="bash")
    st.info(
        "Make sure you have run `01_data_cleaning_preprocessing_eda.ipynb` first "
        "to generate `preprocessed_data.npz`."
    )
else:
    import joblib
    meta = joblib.load(os.path.join(MODELS_DIR, "metadata.pkl"))
    accs = joblib.load(os.path.join(MODELS_DIR, "accuracies.pkl"))

    st.success("All models loaded and ready. Use the sidebar to navigate.")

    st.subheader("Model Performance")
    cols = st.columns(len(accs))
    for col, (name, acc) in zip(cols, accs.items()):
        col.metric(label=name, value=f"{acc*100:.1f}%")

    st.subheader("Classes in the Dataset")
    cn = meta["class_names"]
    grid_cols = st.columns(10)
    for i, name in enumerate(cn):
        grid_cols[i % 10].markdown(f"**{i}** {name}")
