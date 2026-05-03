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
    # ── 1. RGBA → grayscale ──────────────────────────────────────────────────
    rgba = image_data.astype(np.uint8)
    pil  = Image.fromarray(rgba, mode="RGBA").convert("L")

    # ── 2. Resize to 64 × 64 ─────────────────────────────────────────────────
    pil_64 = pil.resize((64, 64), resample=Image.LANCZOS)
    img_64 = np.array(pil_64, dtype=np.float32)     # uint8 [0, 255]

    # ── 3. Optionally invert (match dataset background convention) ────────────
    if invert:
        img_64 = 255.0 - img_64

    # ── 4. Normalise to [0, 1]  (same as training preprocessing) ─────────────
    img_norm = img_64 / 255.0                        # float32 [0, 1]

    # ── 5. HOG features → scaler → PCA (matches training pipeline) ──────────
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
    Works for both black-background (white strokes) and white-background canvases.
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
        proba = model.predict_proba(x_pca)[0]   # all models have predict_proba
        results[name] = {"label": label, "proba": proba}
    return results
