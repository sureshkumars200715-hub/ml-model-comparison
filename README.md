# Comparing Three ML Algorithms on the Same Problem

Level 2 Drill - Data Science & Machine Learning.

## What this does
Trains three different classifiers on the **same train/test split** of the Breast Cancer Wisconsin dataset (built into scikit-learn) and compares them honestly.

- **Models:** Logistic Regression, Random Forest, SVM (RBF)
- **Split:** 80/20, stratified, `random_state=42`, shared by every model
- **Metric:** Malignant is treated as the positive class. Because missing a malignant tumour is the costly error, the main metrics are **recall** and **F1**, not accuracy alone.
- **Extras:** confusion matrices and a 5-fold cross-validation check

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.976 | 0.976 | 0.976 |
| SVM (RBF) | 0.982 | 0.976 | 0.976 | 0.976 |
| Random Forest | 0.956 | 0.951 | 0.929 | 0.940 |

Logistic Regression and SVM tie on the main metric. Differences are small on a 114-sample test set, so Logistic Regression is preferred for being the simplest. Full discussion is in the notebook.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook model_comparison.ipynb
```
Then choose **Kernel -> Restart & Run All**. No dataset download is needed.

## Files
- `model_comparison.ipynb` - the full comparison
- `requirements.txt` - dependencies
- `README.md` - this file
