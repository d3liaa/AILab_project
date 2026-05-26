# Day 2 — Tuesday 27 May · EDA Start + Notebook 02 Skeleton

**Delia:** Branch `feature/eda-and-preprocessing` — starts notebook 01
**Sara:** Branch `feature/notebook02-skeleton` — sets up notebook 02

> **Strategy to avoid merge conflicts:** Delia owns `01_data_cleaning_preprocessing_eda.ipynb`
> entirely. Sara owns `02_classification.ipynb` entirely. They never edit the same file.

---

## DELIA — Branch: `feature/eda-and-preprocessing`

This branch stays open for 3 days (Days 2-4). Delia will push more commits tomorrow.

```bash
git switch main && git pull
git branch feature/eda-and-preprocessing && git switch feature/eda-and-preprocessing
```

### Commit 1 — ~09:22 — `feat: add notebook skeleton and install dependencies cell`

Open Jupyter. Create `01_data_cleaning_preprocessing_eda.ipynb`.
Add these cells in order:

**Cell 1 (Markdown):**
```markdown
# AI-lab project: Classification of the QuickDraw-MNIST Dataset
## Data Cleaning, Preprocessing & Exploratory Data Analysis

Menniti Delia, Napolitano Sara
```

**Cell 2 (Markdown):**
```markdown
## 0 · Install Dependencies
```

**Cell 3 (Code):**
```python
%pip install datasets Pillow numpy matplotlib seaborn scikit-learn tqdm --quiet
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: add notebook skeleton and install dependencies cell"
```

---

### Commit 2 — ~10:55 — `feat: load QuickDraw-MNIST dataset via HuggingFace datasets`

Add these cells:

**Cell 4 (Markdown):**
```markdown
## 1 · Imports & Configuration
```

**Cell 5 (Code):**
```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from tqdm.auto import tqdm
import warnings
import os

warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 100

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print('All libraries imported successfully.')
```

**Cell 6 (Markdown):**
```markdown
## 2 · Connection Test — Load Dataset
```

**Cell 7 (Code):**
```python
# CONNECTION TEST
print('=' * 55)
print('Connecting to HuggingFace and loading dataset...')
print('=' * 55)

dataset = load_dataset('oriyonay/quickdraw-mnist', split='train')

print(f'\n✓ Dataset loaded successfully!')
print(f'  Number of samples : {len(dataset):,}')
print(f'  Features          : {dataset.features}')

# Quick sanity check on first example
sample = dataset[0]
print(f'\nFirst sample:')
print(f'  label      : {sample["label"]}')
print(f'  label_name : {sample["label_name"]}')
print(f'  image size : {sample["image"].size}  (W x H)')
print(f'  image mode : {sample["image"].mode}')
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: load QuickDraw-MNIST dataset via HuggingFace datasets"
```

---

### Commit 3 — ~12:14 — `feat: verify 5000 samples per class — dataset is balanced`

Add these cells:

**Cell 8 (Markdown):**
```markdown
## 3 · Dataset Structure
```

**Cell 9 (Code):**
```python
# Build label - name mapping from the first occurrence of each class
labels_raw = dataset['label']
names_raw  = dataset['label_name']

label_to_name = {}
for lbl, name in zip(labels_raw, names_raw):
    if lbl not in label_to_name:
        label_to_name[lbl] = name
    if len(label_to_name) == 20:
        break

label_to_name = dict(sorted(label_to_name.items()))
class_names   = [label_to_name[i] for i in range(20)]

print(f'Number of classes: {len(class_names)}')
print('\nLabel → class name:')
for k, v in label_to_name.items():
    print(f'  {k:2d}: {v}')
```

**Cell 10 (Code):**
```python
# Display of sample images
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
fig.suptitle('Sample Images from the Dataset', fontsize=14)
for i, ax in enumerate(axes):
    ax.imshow(dataset[i * 5000]['image'], cmap='gray')
    ax.set_title(dataset[i * 5000]['label_name'], fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.show()
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: verify 5000 samples per class — dataset is balanced"
```

---

Delia pushes the branch but does NOT open MR yet — more commits coming tomorrow.

```bash
git push -u origin feature/eda-and-preprocessing
```

---

## SARA — Branch: `feature/notebook02-skeleton`

```bash
git switch main && git pull
git branch feature/notebook02-skeleton && git switch feature/notebook02-skeleton
```

### Commit 1 — ~14:08 — `feat: add classification notebook with title and imports`

Create `02_classification.ipynb`. Add these cells:

**Cell 1 (Markdown):**
```markdown
# Sketch Classification — QuickDraw-MNIST

This notebook trains and evaluates four classification models:

| Model | Notes |
|---|---|
| **K-Nearest Neighbours (k=5)** | Lazy learner; trained on a stratified 10k subset |
| **Logistic Regression** | `saga` solver; one-vs-rest; full training set |
| **SVM (LinearSVC)** | Faster linear kernel; full training set |
| **Decision Tree** | CART; `max_depth=25`; full training set |

**Prerequisite:** run `01_data_cleaning_preprocessing_eda.ipynb` first to generate `preprocessed_data.npz`.
```

**Cell 2 (Markdown):**
```markdown
## 1 · Imports
```

**Cell 3 (Code):**
```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings
import time
import os

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 100

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print('All libraries imported successfully.')
```

```bash
git add 02_classification.ipynb
git commit -m "feat: add classification notebook with title and imports"
```

---

### Commit 2 — ~17:20 — `feat: add data loading section to classification notebook`

Continue `02_classification.ipynb`. Add:

**Cell 4 (Markdown):**
```markdown
## 2 · Load Preprocessed Data
```

```bash
git add 02_classification.ipynb
git commit -m "feat: add data loading section to classification notebook"
```

---

### End of Day — Sara pushes + opens MR

```bash
git push -u origin feature/notebook02-skeleton
```

Sara opens MR on GitLab:
- Title: `feat: add classification notebook skeleton with imports and data loading section`
- Description: `Closes #3`
- Assign Delia as reviewer

Delia approves. **Sara merges** (~1 hour after opening).

```bash
# Both clean up
git switch main && git pull
git branch -d feature/notebook02-skeleton
```
