# Day 9 — Thursday 5 June · Draw & Predict page complete

**Delia:** Finishes `feature/draw-predict-page` — inference block, results, KNN gallery, agreement summary
**Sara:** Fix commits on same branch (invited to push evening fixes before MR)

---

## DELIA — Branch: `feature/draw-predict-page`

```bash
git switch feature/draw-predict-page && git pull
```

### Commit 1 — ~09:15 — `feat: add inference block — classify button runs all selected models`

Append to `streamlit_app/pages/1_Draw_and_Predict.py`:

```python
# ── INFERENCE ──────────────────────────────────────────────────────────────

classify_clicked = st.button("Classify Sketch", type="primary", use_container_width=True)

if classify_clicked:
    if canvas_result.image_data is None:
        st.warning("Nothing to classify — draw something first!")
    elif is_blank(canvas_result.image_data):
        st.warning("Canvas looks blank — try drawing a more prominent sketch.")
    else:
        from src.model_loader import load_pca, load_all_models

        scaler = load_scaler()
        pca_model = load_pca()

        with st.spinner("Extracting features …"):
            x_pca, img_64 = canvas_to_feature_vector(
                canvas_result.image_data, scaler, pca_model, invert=False
            )

        models_to_run = {}
        for name in selected_models:
            key = MODEL_KEYS[name]
            mod_loader = {
                "knn": "load_knn",
                "lr":  "load_lr",
                "svm": "load_svm",
                "dt":  "load_dt",
                "rf":  "load_rf",
                "xgb": "load_xgb",
            }[key]
            from src import model_loader as _ml
            models_to_run[name] = getattr(_ml, mod_loader)()

        with st.spinner("Running classifiers …"):
            predictions = predict_all(x_pca, models_to_run)

        from src.model_loader import load_pca2d
        pca2d_model = load_pca2d()
        pca2d_point = pca2d_model.transform(x_pca)

        st.session_state["predictions"] = predictions
        st.session_state["img_64"]      = img_64
        st.session_state["x_pca"]       = x_pca
        st.session_state["pca2d_point"] = pca2d_point
```

```bash
git add streamlit_app/pages/1_Draw_and_Predict.py
git commit -m "feat: add inference block — classify button runs all selected models"
```

---

### Commit 2 — ~10:48 — `feat: display per-model confidence bars and 64px preview`

Append to `1_Draw_and_Predict.py`:

```python
# ── RESULTS ────────────────────────────────────────────────────────────────

if st.session_state["predictions"] is not None:
    predictions  = st.session_state["predictions"]
    img_64       = st.session_state["img_64"]
    x_pca        = st.session_state["x_pca"]
    pca2d_point  = st.session_state["pca2d_point"]

    st.divider()
    st.subheader("Results")

    # Row 1: thumbnail + PCA component bars + PCA 2D scatter
    res_col1, res_col2, res_col3 = st.columns([1, 2, 3])

    with res_col1:
        st.caption("Your sketch (64 × 64)")
        st.image(img_64, width=180, clamp=True, channels="GRAY")

    with res_col2:
        st.caption("PCA Component Activations (top 20)")
        fig_pca_bar, ax_pca = plt.subplots(figsize=(4, 3.5))
        ax_pca.bar(range(1, 21), x_pca[0, :20],
                   color="steelblue", edgecolor="none")
        ax_pca.set_xlabel("PC index")
        ax_pca.set_ylabel("Activation")
        ax_pca.set_title("PCA Activations", fontsize=10)
        ax_pca.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_pca_bar)
        plt.close(fig_pca_bar)

    with res_col3:
        from src.model_loader import load_scatter_data
        X_2d, y_2d = load_scatter_data()
        st.caption("Your sketch in PCA 2-D space")
        fig_scatter = plot_pca_scatter(X_2d, y_2d, CLASS_NAMES,
                                       highlight_point=pca2d_point)
        st.pyplot(fig_scatter)
        plt.close(fig_scatter)

    # Row 2: confidence bars per model
    st.markdown("---")
    st.subheader("Confidence Bars per Model")
    conf_cols = st.columns(min(len(predictions), 3))
    for i, (model_name, result) in enumerate(predictions.items()):
        col = conf_cols[i % len(conf_cols)]
        with col:
            label_idx = result["label"]
            label_str = CLASS_NAMES[label_idx]
            st.markdown(f"**{model_name}** → `{label_str}` ({result['proba'].max()*100:.1f}%)")
            fig_conf = plot_confidence_bars(
                result["proba"], CLASS_NAMES,
                title=model_name, top_k=top_k,
            )
            st.pyplot(fig_conf)
            plt.close(fig_conf)
```

```bash
git add streamlit_app/pages/1_Draw_and_Predict.py
git commit -m "feat: display per-model confidence bars and 64px sketch preview"
```

---

### Commit 3 — ~11:52 — `feat: add KNN nearest-neighbour gallery and model agreement summary`

Append to `1_Draw_and_Predict.py`:

```python
    # ── KNN nearest-neighbour gallery ──────────────────────────────────────
    from src.model_loader import load_knn_arrays
    from src.visualization import plot_knn_neighbours

    if "KNN (k=5)" in predictions:
        X_knn_pca, X_knn_raw, y_knn = load_knn_arrays()
        knn_model   = load_knn()
        distances, indices = knn_model.kneighbors(x_pca, n_neighbors=5)
        neighbour_images   = X_knn_raw[indices[0]]
        neighbour_labels   = y_knn[indices[0]]

        with st.expander("KNN — 5 nearest neighbours from training set", expanded=False):
            fig_knn = plot_knn_neighbours(
                neighbour_images, neighbour_labels, CLASS_NAMES, distances[0],
                img_shape=(64, 64),
            )
            st.pyplot(fig_knn)
            plt.close(fig_knn)

    # ── Model agreement summary ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Model Agreement Summary")

    votes   = [CLASS_NAMES[v["label"]] for v in predictions.values()]
    n_votes = {cls: votes.count(cls) for cls in set(votes)}
    majority = max(n_votes, key=n_votes.get)

    agree_cols = st.columns([1, 2])
    with agree_cols[0]:
        st.metric("Majority Vote", majority, delta=f"{n_votes[majority]}/{len(votes)} models")
    with agree_cols[1]:
        vote_df = (
            {"Model": k, "Prediction": CLASS_NAMES[v["label"]],
             "Confidence": f"{v['proba'].max()*100:.1f}%"}
            for k, v in predictions.items()
        )
        import pandas as pd
        st.dataframe(pd.DataFrame(vote_df), use_container_width=True, hide_index=True)

    if len(set(votes)) == 1:
        st.success(f"All {len(votes)} models agree: **{majority}**!")
    elif n_votes[majority] > len(votes) / 2:
        st.info(f"Majority ({n_votes[majority]} models) predict **{majority}**.")
    else:
        st.warning(
            f"Models disagree. Most common: **{majority}** "
            f"({n_votes[majority]}/{len(votes)} models)."
        )
```

```bash
git add streamlit_app/pages/1_Draw_and_Predict.py
git commit -m "feat: add KNN nearest-neighbour gallery and model agreement summary"
git push origin feature/draw-predict-page
```

---

## SARA — Evening fix commits on same branch `feature/draw-predict-page`

```bash
git switch feature/draw-predict-page && git pull
```

### Fix commit — ~20:15 — `fix: guard against blank canvas before feature extraction`

In `streamlit_app/pages/1_Draw_and_Predict.py`, find the inference block and improve the blank-canvas guard.

The existing check is:
```python
elif is_blank(canvas_result.image_data):
    st.warning("Canvas looks blank — try drawing a more prominent sketch.")
```

Replace `is_blank` logic guard — also add a visual hint. Find and replace:

```python
    elif is_blank(canvas_result.image_data):
        st.warning("Canvas looks blank — try drawing a more prominent sketch.")
```

with:

```python
    elif is_blank(canvas_result.image_data):
        st.warning(
            "Canvas looks blank or the sketch is too faint.  "
            "Draw with **bold, thick strokes** and make sure the brush size "
            "is set to at least 10 px in the sidebar."
        )
```

```bash
git add streamlit_app/pages/1_Draw_and_Predict.py
git commit -m "fix: improve blank-canvas warning message with actionable hint"
git push origin feature/draw-predict-page
```

**Sara opens MR #13**:
- Title: `feat: Draw and Predict page — full interactive classification UI`
- Description: `Closes #10`
- Assign Delia as reviewer. Delia approves. **Sara merges**.

```bash
git switch main && git pull
git branch -d feature/draw-predict-page
```
