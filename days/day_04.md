# Day 4 — Thursday 29 May · EDA Visualisations + KNN Training

**Delia:** Finishes `feature/eda-and-preprocessing` — all EDA plots, then opens MR
**Sara:** Branch `feature/knn-model` — trains and evaluates KNN in notebook 02

---

## DELIA — Branch: `feature/eda-and-preprocessing` (final commits)

```bash
git switch feature/eda-and-preprocessing
```

### Commit 1 — ~09:28 — `feat: add class distribution bar chart for train and test splits`

Open `01_data_cleaning_preprocessing_eda.ipynb`. Add after the save cell:

**Cell 18 (Markdown):**
```markdown
## 6 · Exploratory Data Analysis (EDA)

In this section we explore:
- Class distribution in train and test sets
- Sample sketches per class
- Average image per class
- Pixel intensity statistics
- PCA 2-D projection
```

**Cell 19 (Code):**
```python
# Class distribution
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
colors = ['steelblue', 'coral']
splits = [('Training Set', y_train), ('Test Set', y_test)]

for ax, color, (title, y_split) in zip(axes, colors, splits):
    cnts = np.bincount(y_split)
    bars = ax.bar(range(20), cnts, color=color, edgecolor='black', linewidth=0.5)
    for bar, c in zip(bars, cnts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(c), ha='center', fontsize=6.5)
    ax.set_title(f'Class Distribution — {title}', fontsize=13)
    ax.set_xlabel('Class')
    ax.set_ylabel('Number of Samples')
    ax.set_xticks(range(20))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)

plt.tight_layout()
plt.savefig('class_distribution.png', bbox_inches='tight', dpi=100)
plt.show()
print('Dataset is balanced: 4,000 train / 1,000 test samples per class.')
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: add class distribution bar chart for train and test splits"
```

---

### Commit 2 — ~10:52 — `feat: add sample sketches grid and per-class average images`

Add:

**Cell 20 (Code):**
```python
# Sample sketches (3 per class)
fig, axes = plt.subplots(20, 3, figsize=(7, 65))
fig.suptitle('Sample Sketches — 3 per Class', fontsize=14, y=1.001)

for class_id in range(20):
    idxs = np.where(y == class_id)[0][:3]
    for col, idx in enumerate(idxs):
        ax = axes[class_id][col]
        ax.imshow(images_raw[idx], cmap='gray', vmin=0, vmax=255)
        if col == 0:
            ax.set_ylabel(class_names[class_id], fontsize=8, rotation=0,
                         labelpad=55, va='center')
        ax.axis('off')

plt.tight_layout()
plt.savefig('sample_sketches.png', bbox_inches='tight', dpi=80)
plt.show()
```

**Cell 21 (Code):**
```python
#  Average image per class
fig, axes = plt.subplots(4, 5, figsize=(15, 13))
fig.suptitle('Average Image per Class', fontsize=16)

for class_id in range(20):
    row, col = divmod(class_id, 5)
    mask = (y == class_id)
    avg  = images_raw[mask].astype(np.float32).mean(axis=0)
    ax   = axes[row][col]
    ax.imshow(avg, cmap='gray', vmin=0, vmax=255)
    ax.set_title(class_names[class_id], fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig('average_images.png', bbox_inches='tight', dpi=100)
plt.show()
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: add sample sketches grid and per-class average images"
```

---

### Commit 3 — ~12:07 — `feat: add pixel intensity statistics and PCA 2D scatter`

Add:

**Cell 22 (Code):**
```python
# Pixel intensity statistics per class
means, stds = [], []
for class_id in range(20):
    pixels = images_raw[y == class_id].astype(np.float32).flatten()
    means.append(pixels.mean())
    stds.append(pixels.std())

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(range(20), means, yerr=stds, capsize=4, color='mediumpurple',
       edgecolor='black', linewidth=0.5, alpha=0.85)
ax.set_title('Mean Pixel Intensity per Class (±1 std)', fontsize=13)
ax.set_xlabel('Class')
ax.set_ylabel('Mean Pixel Value (0–255)')
ax.set_xticks(range(20))
ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('pixel_intensity.png', bbox_inches='tight', dpi=100)
plt.show()

print(f"{'Class':<20} {'Mean':>6}  {'Std':>6}")
print('-' * 36)
for i, (m, s) in enumerate(zip(means, stds)):
    print(f'{class_names[i]:<20} {m:6.1f}  {s:6.1f}')
```

**Cell 23 (Code):**
```python
# PCA 2-D projection (10,000 sample subset)
print('Computing PCA 2-D projection on 10,000 samples...')

subset_idx = np.random.choice(len(X), 10000, replace=False)
X_sub = X[subset_idx]
y_sub = y[subset_idx]

pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
X_2d   = pca_2d.fit_transform(X_sub)

ev = pca_2d.explained_variance_ratio_
print(f'Explained variance — PC1: {ev[0]*100:.1f}%,  PC2: {ev[1]*100:.1f}%')

fig, ax = plt.subplots(figsize=(12, 9))
scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1],
                     c=y_sub, cmap='tab20', alpha=0.35, s=6)

handles = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=plt.cm.tab20(i / 20),
               markersize=8, label=class_names[i])
    for i in range(20)
]
ax.legend(handles=handles, loc='upper right', fontsize=7,
          ncol=2, framealpha=0.85)
ax.set_title('PCA — 2-D Projection (10,000 samples)', fontsize=13)
ax.set_xlabel(f'PC1 ({ev[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({ev[1]*100:.1f}% variance)')
plt.tight_layout()
plt.savefig('pca_2d_projection.png', bbox_inches='tight', dpi=100)
plt.show()
```

```bash
git add 01_data_cleaning_preprocessing_eda.ipynb
git commit -m "feat: add pixel intensity statistics and PCA 2D scatter"
git push origin feature/eda-and-preprocessing
```

**Sara opens MR #3** for Delia's branch:
- Title: `feat: EDA notebook — data loading, cleaning, preprocessing, visualisations`
- Description: `Closes #2`
- Assign Sara as reviewer. Sara approves. **Delia merges**.

```bash
git switch main && git pull
git branch -d feature/eda-and-preprocessing
```

> ⚠️ Do NOT tag v0.1.0 yet — wait until KNN is also done (end of Day 5).

---

## SARA — Branch: `feature/knn-model`

```bash
git switch main && git pull
git branch feature/knn-model && git switch feature/knn-model
```

### Commit 1 — ~14:10 — `feat: train KNN classifier (k=5) on stratified 10k subset`

Open `02_classification.ipynb`. Add:

**Cell 9 (Markdown):**
```markdown
## 4 · K-Nearest Neighbours (KNN)

KNN is a lazy learner with O(N·d) query cost.  
To keep inference time reasonable, we train on a **stratified 10,000-sample subset** of the training data.
```

**Cell 10 (Code):**
```python
# Stratified 10k subset for KNN
X_tr_knn, _, y_tr_knn, _ = train_test_split(
    X_train_pca, y_train,
    train_size=10000,
    stratify=y_train,
    random_state=RANDOM_STATE
)
print(f'KNN training subset: {X_tr_knn.shape[0]:,} samples (stratified, 500 per class)')

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric='euclidean',
    n_jobs=-1
)
y_pred_knn = evaluate_model(
    'K-Nearest Neighbours (k=5)',
    knn, X_tr_knn, y_tr_knn, X_test_pca, y_test
)
```

```bash
git add 02_classification.ipynb
git commit -m "feat: train KNN classifier (k=5) on stratified 10k subset"
git push -u origin feature/knn-model
```

Delia opens MR #5 for Sara's branch:
- Title: `feat: KNN classifier training and evaluation`
- Description: `Closes #5`
- Assign Sara as reviewer. Sara approves. **Delia merges**.

```bash
git switch main && git pull
git branch -d feature/knn-model
```
