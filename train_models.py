"""
train_models.py
---------------
Train and persist all classification models used by the Streamlit demo app.

Run once from the project root (after 01_data_cleaning_preprocessing_eda.ipynb):
    python train_models.py

Outputs are saved to streamlit_app/models/.
"""

import os
import time
import warnings
import numpy as np
import joblib
from skimage.feature import hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "preprocessed_data.npz")
MODELS_DIR = os.path.join(ROOT, "streamlit_app", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# HOG parameters (must match src/preprocessing.py exactly)
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), visualize=False)


def extract_hog_batch(X_flat, img_shape=(64, 64)):
    """Extract HOG features from a batch of flattened images."""
    feats = []
    for x in X_flat:
        fd = hog(x.reshape(img_shape), **HOG_PARAMS)
        feats.append(fd)
    return np.array(feats, dtype=np.float32)

# ── 1. Load data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading preprocessed data …")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"'{DATA_PATH}' not found.\n"
        "Please run 01_data_cleaning_preprocessing_eda.ipynb first."
    )

data = np.load(DATA_PATH, allow_pickle=True)
X_train = data["X_train"]          # float32, shape (80000, 4096), range [0,1]
X_test  = data["X_test"]           # float32, shape (20000, 4096)
y_train = data["y_train"]
y_test  = data["y_test"]
class_names = list(data["class_names"])

print(f"  X_train : {X_train.shape}  X_test : {X_test.shape}")
print(f"  Classes : {class_names}")

# ── 2. HOG feature extraction ─────────────────────────────────────────────────
print("\nExtracting HOG features ...")
t0 = time.time()
X_train_hog = extract_hog_batch(X_train)
X_test_hog  = extract_hog_batch(X_test)
n_hog = X_train_hog.shape[1]
print(f"  HOG features per image: {n_hog}  ({time.time()-t0:.1f}s)")

# ── 3. StandardScaler ─────────────────────────────────────────────────────────
print("\nFitting StandardScaler on HOG features ...")
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_hog)
X_test_scaled  = scaler.transform(X_test_hog)
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
print("  Saved scaler.pkl")

# ── 4. PCA ────────────────────────────────────────────────────────────────────
print("\nFitting PCA (100 components) ...")
pca          = PCA(n_components=100, random_state=RANDOM_STATE)
X_train_pca  = pca.fit_transform(X_train_scaled)
X_test_pca   = pca.transform(X_test_scaled)
cumvar        = float(pca.explained_variance_ratio_.cumsum()[-1])
print(f"  Cumulative explained variance: {cumvar*100:.1f}%")
joblib.dump(pca, os.path.join(MODELS_DIR, "pca.pkl"))
print("  Saved pca.pkl")

# 2-D PCA for scatter visualisation (fit fresh to avoid leaking 100-PC fit)
pca2d = PCA(n_components=2, random_state=RANDOM_STATE)
X_train_2d = pca2d.fit_transform(X_train_scaled)
np.save(os.path.join(MODELS_DIR, "X_train_2d.npy"), X_train_2d[:5000])
np.save(os.path.join(MODELS_DIR, "y_train_2d.npy"), y_train[:5000])
joblib.dump(pca2d, os.path.join(MODELS_DIR, "pca2d.pkl"))

# ── 5. KNN — stratified 10 k subset ──────────────────────────────────────────
print("\nTraining KNN (k=5, stratified 10 k subset) ...")
sss = StratifiedShuffleSplit(n_splits=1, train_size=10_000, random_state=RANDOM_STATE)
knn_idx, _ = next(sss.split(X_train_pca, y_train))

X_knn_pca = X_train_pca[knn_idx]
X_knn_raw = X_train[knn_idx]          # original images, kept for neighbour display
y_knn     = y_train[knn_idx]

t0 = time.time()
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1)
knn.fit(X_knn_pca, y_knn)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_knn = accuracy_score(y_test, knn.predict(X_test_pca))
print(f"  Test accuracy: {acc_knn*100:.2f}%")

joblib.dump(knn,  os.path.join(MODELS_DIR, "knn.pkl"))
np.save(os.path.join(MODELS_DIR, "X_knn_pca.npy"), X_knn_pca)
np.save(os.path.join(MODELS_DIR, "X_knn_raw.npy"), X_knn_raw)
np.save(os.path.join(MODELS_DIR, "y_knn.npy"),     y_knn)
print("  Saved knn.pkl + KNN support arrays")

# ── 6. Logistic Regression ───────────────────────────────────────────────────
print("\nTraining Logistic Regression ...")
t0 = time.time()
lr = LogisticRegression(max_iter=1000, solver="saga", C=1.0,
                        random_state=RANDOM_STATE, n_jobs=-1)
lr.fit(X_train_pca, y_train)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_lr = accuracy_score(y_test, lr.predict(X_test_pca))
print(f"  Test accuracy: {acc_lr*100:.2f}%")
joblib.dump(lr, os.path.join(MODELS_DIR, "lr.pkl"))
print("  Saved lr.pkl")

# ── 7. LinearSVC (calibrated for probabilities) ───────────────────────────────
print("\nTraining LinearSVC (with Platt calibration) ...")
t0 = time.time()
raw_svm = LinearSVC(C=1.0, max_iter=2000, random_state=RANDOM_STATE)
svm = CalibratedClassifierCV(raw_svm, cv=3, method="sigmoid")
svm.fit(X_train_pca, y_train)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_svm = accuracy_score(y_test, svm.predict(X_test_pca))
print(f"  Test accuracy: {acc_svm*100:.2f}%")
joblib.dump(svm, os.path.join(MODELS_DIR, "svm.pkl"))
print("  Saved svm.pkl")

# ── 8. Decision Tree ──────────────────────────────────────────────────────────
print("\nTraining Decision Tree ...")
t0 = time.time()
dt = DecisionTreeClassifier(max_depth=25, min_samples_split=10,
                             min_samples_leaf=5, random_state=RANDOM_STATE)
dt.fit(X_train_pca, y_train)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_dt = accuracy_score(y_test, dt.predict(X_test_pca))
print(f"  Test accuracy: {acc_dt*100:.2f}%")
joblib.dump(dt, os.path.join(MODELS_DIR, "dt.pkl"))
print("  Saved dt.pkl")

# ── 9. Random Forest ─────────────────────────────────────────────────────────
print("\nTraining Random Forest ...")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                             random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train_pca, y_train)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_rf = accuracy_score(y_test, rf.predict(X_test_pca))
print(f"  Test accuracy: {acc_rf*100:.2f}%")
joblib.dump(rf, os.path.join(MODELS_DIR, "rf.pkl"))
print("  Saved rf.pkl")

# ── 10. XGBoost ───────────────────────────────────────────────────────────────
print("\nTraining XGBoost ...")
t0 = time.time()
xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                     eval_metric="mlogloss", random_state=RANDOM_STATE,
                     n_jobs=-1, verbosity=0)
xgb.fit(X_train_pca, y_train)
print(f"  Train time: {time.time()-t0:.1f}s")

acc_xgb = accuracy_score(y_test, xgb.predict(X_test_pca))
print(f"  Test accuracy: {acc_xgb*100:.2f}%")
joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb.pkl"))
print("  Saved xgb.pkl")

# ── 11. Confusion matrices & metrics ─────────────────────────────────────────
print("\nComputing test-set metrics ...")
models_dict = {
    "KNN (k=5)":            knn,
    "Logistic Regression":  lr,
    "SVM (LinearSVC)":      svm,
    "Decision Tree":        dt,
    "Random Forest":        rf,
    "XGBoost":              xgb,
}
accuracies = {}
conf_matrices = {}
for name, model in models_dict.items():
    y_pred = model.predict(X_test_pca)
    accuracies[name]    = float(accuracy_score(y_test, y_pred))
    conf_matrices[name] = confusion_matrix(y_test, y_pred).tolist()

joblib.dump(accuracies,    os.path.join(MODELS_DIR, "accuracies.pkl"))
joblib.dump(conf_matrices, os.path.join(MODELS_DIR, "conf_matrices.pkl"))

# ── 12. Metadata ──────────────────────────────────────────────────────────────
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
joblib.dump(metadata, os.path.join(MODELS_DIR, "metadata.pkl"))

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("All models saved to:", MODELS_DIR)
print("=" * 60)
for name, acc in accuracies.items():
    print(f"  {name:<25} {acc*100:.2f}%")
print("\nDone. You can now run: streamlit run streamlit_app/Home.py")
print("  (install deps first: pip3 install -r streamlit_app/requirements.txt)")
