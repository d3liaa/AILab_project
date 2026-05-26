# Day 5 — Friday 30 May · LR + SVM + Decision Tree + v0.1.0 + v0.2.0

**Delia:** Morning: tag v0.1.0. Late afternoon: `feature/decision-tree-model` (starts AFTER Sara's MR merges to avoid notebook conflict).
**Sara:** Afternoon: `feature/logreg-svm-model` — Logistic Regression and SVM.

> ⚠️ **Sequencing rule:** Delia does NOT start the DT branch until Sara's LR+SVM MR is merged.
> This prevents a JSON merge conflict in the notebook file.

---

## Start of Day — Tag v0.1.0

After the KNN MR merged yesterday, Delia adds the milestone tag on `main`:

```bash
# Delia runs this (~09:00, right after pulling main)
git switch main && git pull
git tag -a v0.1.0 -m "Data pipeline complete: EDA, cleaning, preprocessing, KNN baseline"
git push origin v0.1.0
```

---

## SARA — Branch: `feature/logreg-svm-model`

```bash
git switch main && git pull
git branch feature/logreg-svm-model && git switch feature/logreg-svm-model
```

### Commit 1 — ~14:15 — `feat: train Logistic Regression with saga solver, OvR, full training set`

Open `02_classification.ipynb`. Add after KNN section:

**Cell 11 (Markdown):**
```markdown
## 5 · Logistic Regression

One-vs-rest multi-class logistic regression with the `saga` solver
(efficient for large datasets). Trained on the **full** training set.
```

**Cell 12 (Code):**
```python
lr = LogisticRegression(
    max_iter=1000,
    solver='saga',
    C=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
y_pred_lr = evaluate_model(
    'Logistic Regression',
    lr, X_train_pca, y_train, X_test_pca, y_test
)
```

```bash
git add 02_classification.ipynb
git commit -m "feat: train Logistic Regression with saga solver, OvR, full training set"
```

---

### Commit 2 — ~15:50 — `feat: train LinearSVC on full training set`

Add:

**Cell 13 (Markdown):**
```markdown
## 6 · Support Vector Machine (LinearSVC)

`LinearSVC` uses a linear kernel with a primal `liblinear`-style solver —  
much faster than `SVC(kernel='rbf')` for large datasets.  
Trained on the **full** training set.
```

**Cell 14 (Code):**
```python
svm = LinearSVC(
    C=1.0,
    max_iter=2000,
    random_state=RANDOM_STATE
)
y_pred_svm = evaluate_model(
    'SVM — LinearSVC',
    svm, X_train_pca, y_train, X_test_pca, y_test
)
```

```bash
git add 02_classification.ipynb
git commit -m "feat: train LinearSVC on full training set"
git push -u origin feature/logreg-svm-model
```

Delia opens MR #6:
- Title: `feat: Logistic Regression and LinearSVC training and evaluation`
- Description: `Closes #6`
- Assign Sara as reviewer. Sara approves. **Delia merges**.

```bash
git switch main && git pull
git branch -d feature/logreg-svm-model
```

---

## DELIA — Branch: `feature/decision-tree-model`

> Start this branch ONLY after Sara's `feature/logreg-svm-model` MR is merged (i.e., after ~17:00).
> Pull main first so Delia's branch already contains Sara's LR+SVM cells (11-14).

```bash
git switch main && git pull   # ← main now has cells 1-14
git branch feature/decision-tree-model && git switch feature/decision-tree-model
```

### Commit 1 — ~17:20 — `feat: train Decision Tree with CART algorithm, max_depth=25`

Open `02_classification.ipynb`. Add:

**Cell 15 (Markdown):**
```markdown
## 7 · Decision Tree

A single CART decision tree with bounded depth to prevent overfitting.
Trained on the **full** training set.
```

**Cell 16 (Code):**
```python
dt = DecisionTreeClassifier(
    max_depth=25,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=RANDOM_STATE
)
y_pred_dt = evaluate_model(
    'Decision Tree',
    dt, X_train_pca, y_train, X_test_pca, y_test
)
```

```bash
git add 02_classification.ipynb
git commit -m "feat: train Decision Tree with CART algorithm, max_depth=25"
```

---

### Commit 2 — ~18:40 — `feat: add model comparison table and accuracy bar chart`

Add:

**Cell 17 (Markdown):**
```markdown
## 8 · Model Comparison
```

**Cell 18 (Code):**
```python
rows = []
for name, info in results.items():
    rows.append({
        'Model':          name,
        'Accuracy (%)':   round(info['accuracy'] * 100, 2),
        'Train Time (s)': round(info['train_time'], 1)
    })

df_results = pd.DataFrame(rows).sort_values('Accuracy (%)', ascending=False)
df_results = df_results.reset_index(drop=True)
print(df_results.to_string(index=False))

# Bar chart
fig, ax = plt.subplots(figsize=(10, 5))
model_labels = df_results['Model'].tolist()
accs         = df_results['Accuracy (%)'].tolist()
palette      = ['steelblue', 'coral', 'seagreen', 'darkorange']
bars         = ax.bar(model_labels, accs, color=palette[:len(accs)],
                      edgecolor='black', linewidth=0.8)
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f'{acc:.2f}%', ha='center', fontsize=10, fontweight='bold')
ax.set_title('Model Comparison — Test Accuracy', fontsize=14)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 105)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('model_comparison.png', bbox_inches='tight', dpi=100)
plt.show()
```

```bash
git add 02_classification.ipynb
git commit -m "feat: add model comparison table and accuracy bar chart"
```

---

### Commit 3 — ~19:30 — `feat: add confusion matrix grid for all four models`

Add:

**Cell 19 (Markdown):**
```markdown
## 9 · Confusion Matrices
```

**Cell 20 (Code):**
```python
model_preds = [
    ('K-Nearest Neighbours (k=5)', y_pred_knn),
    ('Logistic Regression',         y_pred_lr),
    ('SVM — LinearSVC',             y_pred_svm),
    ('Decision Tree',               y_pred_dt),
]

fig, axes = plt.subplots(2, 2, figsize=(22, 18))
fig.suptitle('Confusion Matrices (normalised by true class)', fontsize=16)

for ax, (name, y_pred) in zip(axes.flat, model_preds):
    cm      = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    sns.heatmap(
        cm_norm, annot=False, cmap='Blues', vmin=0, vmax=1,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.3, ax=ax
    )
    acc = results[name]['accuracy'] * 100
    ax.set_title(f'{name}\nAccuracy: {acc:.2f}%', fontsize=10)
    ax.set_xlabel('Predicted label', fontsize=9)
    ax.set_ylabel('True label', fontsize=9)
    ax.tick_params(axis='x', rotation=45, labelsize=7)
    ax.tick_params(axis='y', rotation=0,  labelsize=7)

plt.tight_layout()
plt.savefig('confusion_matrices.png', bbox_inches='tight', dpi=100)
plt.show()
```

**Cell 21 (Code):** (empty trailing cell — leave it blank)

```bash
git add 02_classification.ipynb
git commit -m "feat: add confusion matrix grid for all four models"
git push -u origin feature/decision-tree-model
```

Sara opens MR #7:
- Title: `feat: Decision Tree, model comparison, and all confusion matrices`
- Description: `Closes #7`
- Assign Delia as reviewer. Delia approves (~30 min). **Sara merges**.

```bash
git switch main && git pull
git branch -d feature/decision-tree-model

# Tag v0.2.0 — all models complete
git tag -a v0.2.0 -m "Model training complete: KNN 73.4%, LR 72.4%, SVM 69.5%, DT 66.9%"
git push origin v0.2.0
```
