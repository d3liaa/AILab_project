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
