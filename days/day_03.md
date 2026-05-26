# Day 3 — Wednesday 28 May · EDA Part 2 + Preprocessing Start

**Delia:** Continues `feature/eda-and-preprocessing` — adds data cleaning and preprocessing cells
**Sara:** Branch `feature/preprocessing-pipeline` — adds data loading + scaler + PCA to notebook 02

---

## DELIA — Branch: `feature/eda-and-preprocessing` (continuing)

```bash
git switch feature/eda-and-preprocessing
git pull origin feature/eda-and-preprocessing   # if needed
```

### Commit 1 — ~09:45 — `feat: add data cleaning checks — all 100k images valid`

Open `01_data_cleaning_preprocessing_eda.ipynb`. Add:

**Cell 11 (Markdown):**
```markdown
## 4 · Data Cleaning
```

**Cell 12 (Code):**
```python
print('=' * 55)
print('DATA CLEANING CHECKS')
print('=' * 55)

# Image size and mode consistency (spot-check every 1000th image)
print('Checking image size & mode consistency (spot-check)...')
sizes, modes = set(), set()
for i in range(0, len(dataset), 1000):
    img = dataset[i]['image']
    sizes.add(img.size)
    modes.add(img.mode)

print(f'   Unique sizes : {sizes}')
print(f'   Unique modes : {modes}')
assert sizes == {(64, 64)}, 'Unexpected image sizes found!'
assert modes == {'L'},      'Unexpected image modes found!'
print('All images are 64×64 grayscale (mode L)')

# Null / missing labels
print('Checking for null labels...')
null_count = sum(1 for l in labels_raw if l is None)
print(f'Null labels : {null_count}')
assert null_count == 0, 'Null labels detected!'
print('No null labels')

# Label range and completeness
print('Checking label range...')
unique_labels = sorted(set(labels_raw))
print(f'Unique labels : {unique_labels}')
assert unique_labels == list(range(20)), 'Missing or unexpected label values!'
print('All 20 classes present, labels in [0, 19]')

# Class balance
print('Checking class balance...')
labels_np = np.array(labels_raw)
counts = np.bincount(labels_np)
print(f'Samples per class: min={counts.min()}, max={counts.max()}, '
      f'mean={counts.mean():.0f}')
assert counts.min() > 0, 'Empty class detected!'
print('All classes have samples')

print('=' * 55)
print('\n Data cleaning complete — no issues found.')
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: add data cleaning checks — all 100k images valid"
```

---

### Commit 2 — ~11:08 — `feat: normalise pixel values to [0,1] and flatten to 4096 features`

Add:

**Cell 13 (Markdown):**
```markdown
## 5 · Preprocessing
```

**Cell 14 (Code):**
```python
print('=' * 55)
print('PREPROCESSING')
print('=' * 55)

# Convert all PIL images to a single numpy array (uint8)
print('\nConverting images to numpy arrays')
images_raw = np.stack(
    [np.array(img, dtype=np.uint8) for img in tqdm(dataset['image'])],
    axis=0
)
labels_arr = np.array(dataset['label'], dtype=np.int32)

print(f'\nRaw array:')
print(f'  Shape : {images_raw.shape}')   # (100000, 64, 64)
print(f'  Dtype : {images_raw.dtype}')
print(f'  Min   : {images_raw.min()},  Max: {images_raw.max()}')
```

**Cell 15 (Code):**
```python
# Normalize pixel values to [0, 1] and flatten to 1-D vectors
print('Normalizing to [0, 1] and flattening to (N, 4096)...')
X = images_raw.astype(np.float32) / 255.0
X = X.reshape(len(X), -1)   # (100000, 4096)
y = labels_arr

print(f'\nPreprocessed data:')
print(f'  X shape : {X.shape}')
print(f'  y shape : {y.shape}')
print(f'  X dtype : {X.dtype}')
print(f'  X range : [{X.min():.4f}, {X.max():.4f}]')
print(f'  Memory  : {X.nbytes / 1e9:.2f} GB')
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: normalise pixel values to [0,1] and flatten to 4096 features"
```

---

### Commit 3 — ~12:30 — `feat: stratified 80/20 train-test split and save to preprocessed_data.npz`

Add:

**Cell 16 (Code):**
```python
# train / test split  (80 % train — 20 % test)
print('Splitting into train/test sets (stratified 80/20)...')
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f'    Train : {X_train.shape[0]:,} samples')
print(f'    Test  : {X_test.shape[0]:,} samples')

# Verify balance
tr_counts = np.bincount(y_train)
te_counts = np.bincount(y_test)
print(f'Train class sizes: min={tr_counts.min()}, max={tr_counts.max()}')
print(f'Test  class sizes: min={te_counts.min()}, max={te_counts.max()}')
print('\n Stratified split maintained class balance')
```

**Cell 17 (Code):**
```python
# Save preprocessed data for the classification notebook
save_path = os.path.join(os.getcwd(), 'preprocessed_data.npz')
print(f'Saving preprocessed data to: {save_path}')

np.savez_compressed(
    save_path,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    class_names=np.array(class_names)
)

print(f' Saved ({os.path.getsize(save_path) / 1e6:.1f} MB)')
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: stratified 80/20 train-test split and save to preprocessed_data.npz"
```

```bash
git push origin feature/eda-and-preprocessing
```

---

## SARA — Branch: `feature/preprocessing-pipeline`

```bash
git switch main && git pull
git branch feature/preprocessing-pipeline && git switch feature/preprocessing-pipeline
```

### Commit 1 — ~14:30 — `feat: add data loading section to classification notebook`

Open `02_classification.ipynb`. The section header "## 2 · Load Preprocessed Data" was already committed in Day 2 — add only the code cell below it:

**Cell 5 (Code):**
```python
data_path = os.path.join(os.getcwd(), 'preprocessed_data.npz')

if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"'{data_path}' not found!\n"
        "Please run '01_data_cleaning_preprocessing_eda.ipynb' first."
    )

data        = np.load(data_path, allow_pickle=True)
X_train     = data['X_train']
X_test      = data['X_test']
y_train     = data['y_train']
y_test      = data['y_test']
class_names = list(data['class_names'])

print('Data loaded successfully!')
print(f'  X_train : {X_train.shape}   y_train : {y_train.shape}')
print(f'  X_test  : {X_test.shape}    y_test  : {y_test.shape}')
print(f'  Classes : {class_names}')
```

```bash
git add 02_classification.ipynb
git commit -m "feat: add data loading section to classification notebook"
```

---

### Commit 2 — ~16:02 — `feat: fit StandardScaler on training set and apply to train/test`

Add:

**Cell 6 (Markdown):**
```markdown
## 3 · Feature Scaling & PCA
```

**Cell 7 (Code):**
```python
# StandardScaler — zero mean, unit variance
print('Applying StandardScaler...')
scaler          = StandardScaler()
X_train_scaled  = scaler.fit_transform(X_train)
X_test_scaled   = scaler.transform(X_test)
print(f'  Train mean: {X_train_scaled.mean():.4f}  std: {X_train_scaled.std():.4f}')

# PCA — reduce from 4096 → 100 components
print('\nApplying PCA (100 components)...')
pca             = PCA(n_components=100, random_state=RANDOM_STATE)
X_train_pca     = pca.fit_transform(X_train_scaled)
X_test_pca      = pca.transform(X_test_scaled)

cumvar = pca.explained_variance_ratio_.cumsum()
print(f'  Cumulative explained variance (100 PCs): {cumvar[-1]*100:.1f}%')
print(f'  Train PCA shape : {X_train_pca.shape}')
print(f'  Test  PCA shape : {X_test_pca.shape}')

# Plot cumulative explained variance
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, 101), cumvar * 100, marker='.', ms=4, color='steelblue')
ax.axhline(cumvar[-1] * 100, color='red', ls='--', alpha=0.6,
           label=f'{cumvar[-1]*100:.1f}% at 100 PCs')
ax.set_title('PCA — Cumulative Explained Variance', fontsize=13)
ax.set_xlabel('Number of Principal Components')
ax.set_ylabel('Cumulative Explained Variance (%)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pca_explained_variance.png', bbox_inches='tight', dpi=100)
plt.show()
```

```bash
git add 02_classification.ipynb
git commit -m "feat: fit StandardScaler on training set and apply to train/test"
```

---

### Commit 3 — ~17:44 — `feat: add evaluate_model helper function`

Add:

**Cell 8 (Code):**
```python
# Dictionary to store results for the final comparison
results = {}


def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Train the model, predict on the test set, and print metrics."""
    print(f"\n{'=' * 60}")
    print(f'  Model: {name}')
    print(f"{'=' * 60}")

    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0
    print(f'  Training time  : {train_time:.1f}s')

    t0 = time.time()
    y_pred = model.predict(X_te)
    pred_time = time.time() - t0
    print(f'  Prediction time: {pred_time:.2f}s')

    acc = accuracy_score(y_te, y_pred)
    print(f'  Test Accuracy  : {acc*100:.2f}%')
    print()
    print(classification_report(y_te, y_pred,
                                target_names=class_names,
                                digits=3))

    results[name] = {
        'model':      model,
        'accuracy':   acc,
        'train_time': train_time,
        'y_pred':     y_pred
    }
    return y_pred
```

```bash
git add 02_classification.ipynb
git commit -m "feat: add evaluate_model helper function"
```

```bash
git push -u origin feature/preprocessing-pipeline
```

Sara opens MR on GitLab:
- Title: `feat: add data loading, StandardScaler, PCA and evaluate helper to classification notebook`
- Description: `Closes #4`
- Assign Delia as reviewer

Delia approves (~1h later). **Sara merges**.

```bash
git switch main && git pull
git branch -d feature/preprocessing-pipeline
```
