# Day 1 — Monday 26 May · Project Setup

**Branch:** `feature/project-setup` · **Owner: Delia** · Sara opens MR and merges

---

## Git Setup

```bash
# In the NEW GitLab repo (already cloned locally)
git switch main && git pull
git branch feature/project-setup && git switch feature/project-setup
```

---

## Commit 1 — ~09:33 — `chore: initialise repo with project structure and .gitignore`

**Create file: `.gitignore`**

```
# ── Virtual environments ───────────────────────────────────────────────────────
venv/
.venv/
env/
.env/

# ── Large data & model artefacts (regenerate with scripts) ────────────────────
preprocessed_data.npz
streamlit_app/models/

# ── Generated plot outputs ────────────────────────────────────────────────────
*.png
*.jpg
*.jpeg

# ── Python cache ──────────────────────────────────────────────────────────────
__pycache__/
*.py[cod]
*.pyo
*.pyd
.Python

# ── Jupyter checkpoints ───────────────────────────────────────────────────────
.ipynb_checkpoints/

# ── macOS metadata ────────────────────────────────────────────────────────────
.DS_Store
**/.DS_Store

# ── IDE ───────────────────────────────────────────────────────────────────────
.vscode/
.idea/

# ── Misc ──────────────────────────────────────────────────────────────────────
*.log
*.tmp
```

```bash
git add .gitignore
git commit -m "chore: initialise repo with project structure and .gitignore"
```

---

## Commit 2 — ~10:05 — `chore: add root requirements.txt with core ML dependencies`

**Create file: `requirements.txt`**

```
numpy>=1.24.0
scikit-learn>=1.4.0
scikit-image>=0.21.0
joblib>=1.3.0
pandas>=2.0.0
Pillow>=10.0.0
xgboost>=2.0.0
```

```bash
git add requirements.txt
git commit -m "chore: add root requirements.txt with core ML dependencies"
```

---

## Commit 3 — ~10:40 — `chore: add streamlit_app requirements and directory skeleton`

**Create file: `streamlit_app/requirements.txt`**

```
streamlit>=1.35.0
streamlit-drawable-canvas>=0.9.3
numpy>=1.24.0
scikit-learn>=1.4.0
scikit-image>=0.21.0
matplotlib>=3.8.0
seaborn>=0.13.0
pandas>=2.0.0
Pillow>=10.0.0
joblib>=1.3.0
xgboost>=2.0.0
```

**Create file: `streamlit_app/src/__init__.py`**

```python
# src/__init__.py
```

```bash
git add streamlit_app/requirements.txt streamlit_app/src/__init__.py
git commit -m "chore: add streamlit_app requirements and directory skeleton"
```

---

## Commit 4 — ~11:18 — `docs: add MIT LICENSE`

**Create file: `LICENSE.md`** ← already created, just copy it

```bash
git add LICENSE.md
git commit -m "docs: add MIT LICENSE"
```

---

## Commit 5 — ~12:00 — `docs: add README skeleton with project title and TOC`

**Create file: `README.md`** — paste this MINIMAL version (the full README comes on Day 10):

```markdown
# Sketch Classification on QuickDraw-MNIST

**AI Lab Project — Menniti Delia, Napolitano Sara**

Multi-class sketch classification using traditional machine learning models on the
[QuickDraw-MNIST](https://huggingface.co/datasets/oriyonay/quickdraw-mnist) dataset,
paired with an interactive Streamlit demo application.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Pipeline](#pipeline)
4. [Models & Results](#models--results)
5. [Project Structure](#project-structure)
6. [Setup & Installation](#setup--installation)
7. [How to Run](#how-to-run)
8. [Streamlit Demo App](#streamlit-demo-app)

---

## Project Overview

> *Work in progress — see notebooks for current state.*

---

## Dataset

> *Coming soon.*

---

## Pipeline

> *Coming soon.*

---

## Models & Results

> *Coming soon.*

---

## Project Structure

> *Coming soon.*

---

## Setup & Installation

**Requirements:** Python 3.10 or 3.11+

```bash
git clone <repo-url>
cd AILab_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r streamlit_app/requirements.txt
```

---

## How to Run

> *Coming soon.*

---

## Streamlit Demo App

> *Coming soon.*
```

```bash
git add README.md
git commit -m "docs: add README skeleton with project title and TOC"
```

---

## Commit 6 — ~12:25 — `chore: add pre-commit hooks with black formatter and flake8 linter`

**Create file: `.pre-commit-config.yaml`** ← already created, just copy it

```bash
git add .pre-commit-config.yaml
git commit -m "chore: add pre-commit hooks with black formatter and flake8 linter"
```

---

## End of Day — Push & MR

```bash
git push -u origin feature/project-setup
```

**Sara** goes to GitLab → New Merge Request → `feature/project-setup` → `main`
- Title: `chore: project setup — structure, config files, LICENSE, README skeleton`
- Description: `Closes #1`
- Assign Delia as reviewer

**Delia** reviews and approves (~45 min after MR is opened).
**Sara** clicks Merge → check "Delete source branch".

```bash
# Both clean up locally
git switch main && git pull
git branch -d feature/project-setup
```
