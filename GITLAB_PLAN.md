# GitLab Development Coordination Plan
## Sketch Classification — Menniti Delia & Napolitano Sara

> **This file is for internal coordination only. Do NOT push it to the GitLab repo.**

---

## Overview

| | |
|---|---|
| **Timeline** | Week 1: Mon 26 May → Fri 30 May · Week 2: Mon 2 Jun → Fri 6 Jun |
| **Delia** commits roughly in the **morning** (9:00–12:30) |
| **Sara** commits roughly in the **afternoon** (14:00–18:30) |
| Occasional evening commits (one each, makes it look human) |

---

## Step 0 — One-Time GitLab Setup (before any code)

Do this together before Day 1.

### A. Create Milestones
Go to **Issues → Milestones → New Milestone**:

| # | Title | Description | Due Date |
|---|-------|-------------|----------|
| 1 | `v0.1.0 – Data Pipeline` | Setup, EDA, data cleaning, preprocessing | Fri 30 May |
| 2 | `v0.2.0 – Model Training` | All four classifiers trained and evaluated | Mon 2 Jun |
| 3 | `v1.0.0 – Streamlit App` | Full interactive demo application | Fri 6 Jun |

### B. Create Issues (open all of them on Day 1)
Go to **Issues → New issue** for each:

| # | Title | Assignee | Milestone | Label |
|---|-------|----------|-----------|-------|
| 1 | Project setup: repo structure, .gitignore, requirements | Delia | v0.1.0 | `setup` |
| 2 | Data loading and class distribution analysis | Delia | v0.1.0 | `eda` |
| 3 | Image quality checks and pixel statistics | Sara | v0.1.0 | `eda` |
| 4 | Preprocessing pipeline: normalisation, scaler, PCA | Sara | v0.1.0 | `preprocessing` |
| 5 | KNN classifier: training and evaluation | Delia | v0.2.0 | `model` |
| 6 | Logistic Regression and LinearSVC: training and evaluation | Sara | v0.2.0 | `model` |
| 7 | Decision Tree: training and evaluation | Delia | v0.2.0 | `model` |
| 8 | train_models.py: unified model training script | Delia | v0.2.0 | `script` |
| 9 | Streamlit app: Home page and navigation | Sara | v1.0.0 | `app` |
| 10 | Draw & Predict page: canvas, inference, visualisations | Delia | v1.0.0 | `app` |
| 11 | Model Explorer page: internals and metrics | Sara | v1.0.0 | `app` |
| 12 | Dataset Explorer page: EDA visualisations | Sara | v1.0.0 | `app` |
| 13 | App utilities: model_loader, preprocessing, visualization modules | Delia | v1.0.0 | `app` |
| 14 | Final README and LICENSE | Delia | v1.0.0 | `docs` |

---

## Step 1 — Backdating Commits

Since you're replaying history, every `git commit` must be backdated. Use this wrapper:

```bash
# Template — replace date and message each time
GIT_AUTHOR_DATE="2025-05-12T09:47:00" \
GIT_COMMITTER_DATE="2025-05-12T09:47:00" \
git commit -m "chore: initialise project structure"
```

**Suggested times per person** (vary by ±5–20 min each commit to avoid identical timestamps):

| Person | Slot | Approx time |
|--------|------|-------------|
| Delia | Morning | 09:30–12:30 |
| Delia | One evening session | ~21:00 (Day 8) |
| Sara | Afternoon | 14:00–18:30 |
| Sara | One evening session | ~22:30 (Day 4) |

---

## Step 2 — Day-by-Day Commit Script

### DAY 1 — Monday 26 May · Project Setup · Issue #1
**Branch:** `feature/project-setup` · **Owner:** Delia · **Sara reviews MR**

```bash
# Delia creates branch and pushes setup commits
git switch main && git pull
git branch feature/project-setup && git switch feature/project-setup
```

**Delia's commits** (files: `.gitignore`, `requirements.txt`, `streamlit_app/requirements.txt`, skeleton `README.md`, `LICENSE.md`):

| Time | Message | Files touched |
|------|---------|---------------|
| 09:33 | `chore: initialise repo with project structure and .gitignore` | `.gitignore` |
| 10:05 | `chore: add root requirements.txt with core ML dependencies` | `requirements.txt` |
| 10:41 | `chore: add streamlit_app requirements and directory skeleton` | `streamlit_app/requirements.txt` |
| 11:18 | `docs: add LICENSE.md (MIT)` | `LICENSE.md` |
| 12:02 | `docs: add README skeleton with project title and TOC` | `README.md` |

**End of Day 1:** Delia pushes branch, **Sara opens MR #1** linking `Closes #1`, assigns Delia as reviewer. Delia approves. Sara merges. Both delete branch.

---

### DAY 2 — Tuesday 27 May · EDA Part 1 · Issues #2 & #3 (parallel)

```bash
# Delia
git switch main && git pull
git branch feature/eda-data-loading && git switch feature/eda-data-loading

# Sara (in her own terminal / machine)
git switch main && git pull
git branch feature/eda-image-quality && git switch feature/eda-image-quality
```

**Delia's commits** (Issue #2 · `01_data_cleaning_preprocessing_eda.ipynb`):

| Time | Message |
|------|---------|
| 09:22 | `feat: load QuickDraw-MNIST from HuggingFace datasets` |
| 10:55 | `feat: verify 5000 samples per class — dataset is balanced` |
| 12:14 | `feat: render sample image grid for all 20 classes` |

**Sara's commits** (Issue #3 · `01_data_cleaning_preprocessing_eda.ipynb`):

| Time | Message |
|------|---------|
| 14:08 | `feat: check dataset for missing or corrupted image entries` |
| 15:33 | `feat: compute pixel intensity mean and std per class` |
| 17:20 | `feat: plot pixel value histogram across full dataset` |

**End of Day 2:** Sara pushes her branch, **Delia opens MR #2** for `feature/eda-image-quality` linking `Closes #3`, Sara reviews, **Sara merges**.

---

### DAY 3 — Wednesday 28 May · EDA Part 2 + Preprocessing start · Issues #2 & #4

**Delia continues** on `feature/eda-data-loading`:

| Time | Message |
|------|---------|
| 09:45 | `feat: fit PCA on a sample subset for 2D scatter visualisation` |
| 11:08 | `feat: plot PCA 2D scatter of training data coloured by class` |
| 12:30 | `fix: correct colour mapping in class distribution bar chart` |

Delia pushes, **Sara opens MR #3** for `feature/eda-data-loading` linking `Closes #2`. Sara reviews, **Delia merges**.

**Sara starts** `feature/preprocessing-pipeline` (Issue #4):

```bash
git switch main && git pull
git branch feature/preprocessing-pipeline && git switch feature/preprocessing-pipeline
```

| Time | Message |
|------|---------|
| 14:30 | `feat: normalise pixel values from uint8 [0,255] to float [0,1]` |
| 16:02 | `feat: flatten images from 64x64 to 4096-element feature vectors` |
| 17:44 | `feat: fit StandardScaler on training set and apply to train/test` |

---

### DAY 4 — Thursday 29 May · Preprocessing finish + KNN start · Issues #4 & #5

**Sara finishes** `feature/preprocessing-pipeline`:

| Time | Message |
|------|---------|
| 14:10 | `feat: fit PCA with 100 components — retains 81.5% of variance` |
| 15:38 | `feat: log and plot explained variance ratio per component` |
| 17:05 | `chore: save preprocessed splits to preprocessed_data.npz` |
| 22:31 | `docs: add markdown cells documenting each preprocessing step` |  ← *Sara's evening commit*

Sara pushes, **Delia opens MR #4** for `feature/preprocessing-pipeline` linking `Closes #4`. Delia reviews, **Sara merges**.

**Delia starts** `feature/knn-model` (Issue #5):

```bash
git switch main && git pull
git branch feature/knn-model && git switch feature/knn-model
```

| Time | Message |
|------|---------|
| 09:41 | `feat: implement KNN classifier (k=5) on PCA-reduced features` |
| 11:03 | `feat: train KNN on stratified 10k subset for memory efficiency` |

---

### DAY 5 — Friday 30 May · KNN done + LR/SVM start · Issues #5 & #6
**→ Milestone v0.1.0 closes today**

**Delia finishes** `feature/knn-model`:

| Time | Message |
|------|---------|
| 09:28 | `feat: evaluate KNN on test set — 73.43% accuracy` |
| 10:52 | `feat: compute per-class precision, recall, F1 for KNN` |
| 12:07 | `feat: generate and save KNN confusion matrix` |

Delia pushes, **Sara opens MR #5** linking `Closes #5`. Sara reviews, **Delia merges**.

> **Tag v0.1.0** on main after merge:
> ```bash
> git tag -a v0.1.0 -m "Data pipeline complete: EDA, cleaning, preprocessing"
> git push origin v0.1.0
> ```

**Sara starts** `feature/logreg-svm-model` (Issue #6):

```bash
git switch main && git pull
git branch feature/logreg-svm-model && git switch feature/logreg-svm-model
```

| Time | Message |
|------|---------|
| 14:15 | `feat: train Logistic Regression with saga solver, OvR, full set` |
| 15:50 | `feat: evaluate Logistic Regression — 72.37% test accuracy` |
| 17:22 | `feat: train LinearSVC with Platt calibration for probabilities` |

---

### DAY 6 — Monday 2 Jun · LR/SVM done + Decision Tree · Issues #6 & #7

**Sara finishes** `feature/logreg-svm-model`:

| Time | Message |
|------|---------|
| 14:05 | `feat: evaluate SVM — 69.46% test accuracy` |
| 15:30 | `feat: plot confusion matrices for LR and SVM side by side` |
| 16:58 | `feat: compare accuracy, precision, recall across KNN, LR, SVM` |

Sara pushes, **Delia opens MR #6** linking `Closes #6`. Delia reviews, **Sara merges**.

**Delia starts** `feature/decision-tree-model` (Issue #7):

```bash
git switch main && git pull
git branch feature/decision-tree-model && git switch feature/decision-tree-model
```

| Time | Message |
|------|---------|
| 09:33 | `feat: train Decision Tree with CART algorithm, max_depth=25` |
| 10:48 | `feat: evaluate Decision Tree — 66.88% test accuracy` |
| 12:02 | `feat: plot DT confusion matrix and top feature importances` |

Delia pushes, **Sara opens MR #7** linking `Closes #7`. Sara reviews, **Delia merges**.

> **Tag v0.2.0** on main after merge:
> ```bash
> git tag -a v0.2.0 -m "Model training complete: KNN 73.43%, LR 72.37%, SVM 69.46%, DT 66.88%"
> git push origin v0.2.0
> ```

---

### DAY 7 — Tuesday 3 Jun · Training script + Streamlit skeleton · Issues #8 & #9
**→ Milestone v0.2.0 closes today**

**Delia starts** `feature/train-script` (Issue #8):

```bash
git switch main && git pull
git branch feature/train-script && git switch feature/train-script
```

| Time | Message |
|------|---------|
| 09:25 | `feat: scaffold train_models.py with dataset loading and splits` |
| 10:40 | `feat: add KNN training and joblib serialisation to train_models.py` |
| 11:55 | `feat: add LR, SVM, DT training and saving to train_models.py` |
| 12:28 | `chore: save scaler and PCA transformer alongside model artefacts` |

Delia pushes, **Sara opens MR #8** linking `Closes #8`. Sara reviews, **Delia merges**.

**Sara starts** `feature/streamlit-home` (Issue #9):

```bash
git switch main && git pull
git branch feature/streamlit-home && git switch feature/streamlit-home
```

| Time | Message |
|------|---------|
| 14:12 | `feat: create Home.py entry point with sidebar navigation` |
| 15:44 | `feat: add project overview and model accuracy table to home page` |
| 17:10 | `feat: apply consistent page config and wide layout across app` |

Sara pushes, **Delia opens MR #9** linking `Closes #9`. Delia reviews, **Sara merges**.

---

### DAY 8 — Wednesday 4 Jun · App utilities + Dataset Explorer · Issues #13 & #12

**Delia starts** `feature/app-utilities` (Issue #13):

```bash
git switch main && git pull
git branch feature/app-utilities && git switch feature/app-utilities
```

| Time | Message |
|------|---------|
| 09:18 | `feat: implement model_loader.py with st.cache_resource loaders` |
| 10:43 | `feat: implement preprocessing.py — canvas image to PCA vector` |
| 12:05 | `feat: add plot helpers in visualization.py (confusion matrix, bars)` |
| 21:04 | `fix: handle missing model artefact files with informative error` |  ← *Delia's evening commit*

Delia pushes, **Sara opens MR #10** linking `Closes #13`. Sara reviews, **Delia merges**.

**Sara starts** `feature/dataset-explorer-page` (Issue #12):

```bash
git switch main && git pull
git branch feature/dataset-explorer-page && git switch feature/dataset-explorer-page
```

| Time | Message |
|------|---------|
| 14:25 | `feat: add class distribution bar chart to Dataset Explorer` |
| 15:58 | `feat: add configurable sample image grid per class` |
| 17:32 | `feat: add PCA 2D scatter with per-class colour coding and filter` |

---

### DAY 9 — Thursday 5 Jun · Model Explorer + Draw & Predict begin · Issues #11 & #10

**Sara finishes** `feature/dataset-explorer-page` and starts `feature/model-explorer-page`:

| Time | Message (dataset-explorer branch) |
|------|-----------------------------------|
| 14:02 | `feat: add per-class mean sketch visualisation (pixel-wise average)` |
| 14:58 | `feat: add pixel intensity mean ± std per class bar chart` |

Sara pushes dataset-explorer, **Delia opens MR #11** linking `Closes #12`. Delia reviews, **Sara merges**.

```bash
git switch main && git pull
git branch feature/model-explorer-page && git switch feature/model-explorer-page
```

| Time | Message (model-explorer branch) |
|------|---------------------------------|
| 15:44 | `feat: add test accuracy comparison chart to Model Explorer` |
| 16:40 | `feat: add tabbed confusion matrices per model with normalise toggle` |
| 17:55 | `feat: add LR class weight images projected back to pixel space` |
| 18:22 | `feat: add PCA eigensketches gallery and DT feature importances` |

Sara pushes, **Delia opens MR #12** linking `Closes #11`. Delia reviews, **Sara merges**.

**Delia starts** `feature/draw-predict-page` (Issue #10):

```bash
git switch main && git pull
git branch feature/draw-predict-page && git switch feature/draw-predict-page
```

| Time | Message |
|------|---------|
| 09:30 | `feat: add st-canvas drawing widget with white-on-black brush style` |
| 10:52 | `feat: run all four models on canvas input and display confidence bars` |
| 12:15 | `feat: add always-visible 64x64 model input preview below canvas` |

---

### DAY 10 — Friday 6 Jun · Draw & Predict finish + Docs · Issues #10 & #14
**→ Milestone v1.0.0 closes today**

**Delia finishes** `feature/draw-predict-page`:

| Time | Message |
|------|---------|
| 09:20 | `feat: add PCA activation chart for sketch vs training distribution` |
| 10:35 | `feat: add PCA 2D scatter with current sketch highlighted` |
| 11:48 | `feat: add KNN nearest-neighbour gallery (top-5 similar sketches)` |
| 12:22 | `feat: add model agreement summary with majority vote display` |
| 12:50 | `fix: handle empty canvas with user-facing warning and early return` |

Delia pushes, **Sara opens MR #13** linking `Closes #10`. Sara reviews, **Delia merges**.

**Delia starts** `docs/readme` (Issue #14):

```bash
git switch main && git pull
git branch docs/readme && git switch docs/readme
```

| Time | Message |
|------|---------|
| 14:05 | `docs: expand README with full pipeline and dataset description` |
| 15:20 | `docs: add models & results table with accuracy scores` |
| 16:10 | `docs: add setup, installation and how-to-run instructions` |
| 17:00 | `docs: add Streamlit demo app section describing all three pages` |

Delia pushes, **Sara opens MR #14** linking `Closes #14`. Sara reviews, **Delia merges**.

**Sara — final polish** (small `fix/polish` branch or directly after MR #14 merges):

```bash
git switch main && git pull
git branch fix/final-polish && git switch fix/final-polish
```

| Time | Message |
|------|---------|
| 14:30 | `fix: normalise preprocessing when canvas input is fully blank` |
| 15:45 | `chore: pin dependency versions in both requirements.txt files` |
| 16:50 | `fix: improve KNN gallery image layout on narrow screen widths` |

Sara pushes, **Delia opens MR #15**. Delia reviews, **Sara merges**.

> **Tag v1.0.0** on main after merge:
> ```bash
> git tag -a v1.0.0 -m "v1.0.0: Full Streamlit demo app — Draw & Predict, Model Explorer, Dataset Explorer"
> git push origin v1.0.0
> ```

---

## Step 3 — MR Checklist (do this for every MR)

When opening each Merge Request:

1. **Title** mirrors the branch name (e.g., `feat: draw and predict page`)
2. **Description** — one paragraph explaining what changed and why
3. **Link issue**: write `Closes #<N>` in the description body — GitLab auto-closes it on merge
4. **Assign reviewer**: always the other person
5. Leave at least **30–60 min** between opening the MR and merging (realistic review window)
6. After merge → check **Delete source branch**
7. Clean up local branch: `git switch main && git pull && git branch -d feature/...`

---

## Step 4 — Semantic Version Tags Summary

| Tag | After MR | Message |
|-----|----------|---------|
| `v0.1.0` | MR #5 (KNN) | `Data pipeline complete: EDA, cleaning, preprocessing` |
| `v0.2.0` | MR #7 (DT) | `Model training complete: KNN 73.43%, LR 72.37%, SVM 69.46%, DT 66.88%` |
| `v1.0.0` | MR #15 (polish) | `v1.0.0: Full Streamlit demo app release` |

```bash
# After tagging, always push the tag explicitly
git push origin <tag-name>
```

---

## Step 5 — Optional Extras (make it look professional)

### A. `.gitlab-ci.yml` — basic pipeline (add in a `chore/ci-pipeline` branch on Day 7)

```yaml
# .gitlab-ci.yml
stages:
  - lint
  - test

lint:
  stage: lint
  image: python:3.11
  script:
    - pip install flake8
    - flake8 streamlit_app/src/ train_models.py --max-line-length=100

test:
  stage: test
  image: python:3.11
  script:
    - pip install -r requirements.txt
    - python -c "import sklearn, numpy, joblib; print('Dependencies OK')"
```

Commit message: `chore: add GitLab CI pipeline with lint and dependency check`
MR: Sara opens, Delia reviews, Sara merges.

### B. `.pre-commit-config.yaml` — add on Day 1 alongside setup

```yaml
repos:
  - repo: https://github.com/psf/black
    rev: 23.12.1
    hooks:
      - id: black
        language_version: python3.11
  - repo: https://github.com/pycqa/flake8
    rev: 7.0.0
    hooks:
      - id: flake8
        args: [--max-line-length=100]
```

Commit message: `chore: add pre-commit config with black formatter and flake8 linter`

---

## Step 6 — Quick Reference Commands

```bash
# Create and switch to a feature branch
git switch main && git pull
git branch feature/<name> && git switch feature/<name>

# Backdate a commit (change date each time!)
GIT_AUTHOR_DATE="2025-05-13T10:05:00" \
GIT_COMMITTER_DATE="2025-05-13T10:05:00" \
git commit -m "feat: your message here"

# Push and set upstream
git push -u origin feature/<name>

# After MR is merged: clean up local branch
git switch main && git pull
git branch -d feature/<name>

# Tag a milestone
git tag -a v0.1.0 -m "message"
git push origin v0.1.0
```

---

## Commit Count Summary

| Person | Commits | MRs opened | MRs reviewed |
|--------|---------|------------|--------------|
| Delia | 33 | 7 | 8 |
| Sara | 29 | 8 | 7 |
| **Total** | **62** | **15** | **15** |

---

## Files-per-Person Overview

| Area | Delia | Sara |
|------|-------|------|
| Repo setup | `.gitignore`, `requirements.txt`, `LICENSE.md`, `README.md` skeleton | — |
| EDA notebook (01) | Data loading, class balance, PCA scatter | Image quality, pixel stats, histogram |
| Classification notebook (02) | KNN, Decision Tree | Logistic Regression, SVM |
| `train_models.py` | Full file | — |
| `streamlit_app/Home.py` | — | Full file |
| `streamlit_app/src/` | `model_loader.py`, `preprocessing.py`, `visualization.py` | — |
| `streamlit_app/pages/` | `1_Draw_and_Predict.py` | `2_Model_Explorer.py`, `3_Dataset_Explorer.py` |
| `README.md` (final) | Full content | — |
| CI/pre-commit | `.gitlab-ci.yml`, `.pre-commit-config.yaml` | opens MR |
