# Final Project 02 · Identifying Wine Cultivars with a Kernel SVM

**Student:** Raven Mitchell · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

## Problem
A vineyard cooperative needs to verify which of three Italian grape cultivars a wine belongs to based on 13 chemical measurements (such as alcohol, flavanoids, proline, and color intensity). Accurately authenticating wine origin prevents mislabeling, protects regional quality standards, and ensures fair pricing across producers.

## Dataset
Wine dataset, UCI Machine Learning Repository - M. Forina et al., PARVUS. Shipped with scikit-learn as `load_wine()` (178 samples, 13 features, 3 classes).

## Method
RBF support vector machine in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation, `gamma` tuned with a validation curve, and final evaluation on a held-out 25% test set.

## Results

| Metric | Value |
|---|---|
| project | 02 |
| model | RBF support vector machine |
| gamma | 0.1 |
| cv_accuracy_mean | 0.993 |
| cv_accuracy_std | 0.015 |
| test_accuracy | 0.978 |
| test_balanced_accuracy | 0.972 |
| test_macro_f1 | 0.976 |
| test_roc_auc | 0.998 |

### Baseline Comparison (5-Fold CV Accuracy)
| Model | Mean CV Accuracy |
|---|---|
| Majority class (dummy) | 39.9% |
| Gaussian naive Bayes | 97.0% |
| Logistic regression | 97.7% |
| **RBF support vector machine** | **99.3%** |

## Key figures
![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)
![Grid search heatmap](figures/fig11_C_gamma_heatmap.png)

## Technical insights
1. **Feature standardization is essential for RBF SVMs:** Figure 2 shows that without scaling, a single high-magnitude feature (`proline`) captures over 90% of raw variance in 1 principal component (versus 8 components after standardization), and scaling boosts 5-fold CV Accuracy by 33.1 percentage points (from 66.2% to 99.3%).
2. **The model is well-fit with low variance and has already saturated sample efficiency:** Figure 6 shows training Accuracy (99.8%) and CV Accuracy (99.3%) converging within a 0.6% gap and remaining completely flat from 67 to 106 training samples, indicating neither underfitting nor overfitting.
3. **Hyperparameter performance forms a broad, robust plateau:** Figure 7 and Figure 11 show that CV Accuracy peaks at 99.3% (`C = 1, gamma = 0.1`, tied across `C = 1` to `1000` at `gamma = 0.1`) across a wide plateau of `(C, gamma)` pairs ($\ge 97.0\%$), whereas `C = 0.01` underfits (39.9%) and `gamma = 1` sharply overfits (56.4%–60.2%).

## Limitations and next steps
- **Small, single-region dataset:** With 178 samples from a single Italian wine-growing region, model performance may not generalize across different vintages, climates, or grape varieties without retraining.
- **Laboratory feature dependency:** The 13 chemical features require laboratory wet-chemistry or spectroscopy measurements rather than rapid inline sensors.
- **Next steps:** Run nested cross-validation and simulate multi-vintage sensor noise/drift on NRP to verify calibration stability before deployment.

## How to reproduce
Open `Project_02_wine_cultivar_classification.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).

