# ML Model Comparison and Improvement

Data Science & Machine Learning drill, on the Breast Cancer Wisconsin dataset (built into scikit-learn, no download needed). Malignant is treated as the positive class, so the focus metrics are **recall** and **F1**, not accuracy alone.

## Level 2: compare three algorithms (`model_comparison.ipynb`)
Logistic Regression, Random Forest and SVM, all trained and tested on the **same split** (80/20, stratified, `random_state=42`).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.976 | 0.976 | 0.976 |
| SVM (RBF) | 0.982 | 0.976 | 0.976 | 0.976 |
| Random Forest | 0.956 | 0.951 | 0.929 | 0.940 |

## Level 3: improve a model (`model_improvement.ipynb`)
Improves the weakest model (Random Forest) with engineered features and a hyperparameter search. Scoring uses **repeated cross-validation** (not a single split), and the search is scored with **nested cross-validation** so tuning does not inflate the result.

- **Engineered features (5):** perimeter²/area, worst/mean radius, worst/mean area, concavity × concave points, radius × texture
- **Search:** grid over `max_depth`, `min_samples_leaf`, `max_features`

| Random Forest | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Before (baseline) | 0.954 | 0.947 | 0.932 | 0.938 |
| + engineered features | 0.968 | 0.965 | 0.948 | 0.956 |
| + features + tuned | 0.967 | 0.963 | 0.948 | 0.955 |

Engineered features gave the improvement (about +1.8 F1). Tuning added essentially nothing because the search picked settings equal to the defaults; this is reported honestly in the notebook.

## How to run
```bash
pip install -r requirements.txt
python -m notebook model_improvement.ipynb
```
Then choose **Kernel -> Restart & Run All**. The Level 3 notebook takes a couple of minutes to run (cross-validation plus a grid search).

## Files
- `model_comparison.ipynb` - Level 2
- `model_improvement.ipynb` - Level 3
- `requirements.txt`, `README.md`, `.gitignore`
