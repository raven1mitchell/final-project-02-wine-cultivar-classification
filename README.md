**Student:** Raven Mitchell **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub
A vineyard cooperative needs to verify which of three Italian grape cultivars a wine belongs to based on 13 chemical measurements (such as alcohol, flavanoids, proline, and color intensity). Accurately authenticating wine origin prevents mislabeling, protects regional quality standards, and ensures fair pricing across producers.
Wine dataset, UCI Machine Learning Repository - M. Forina et al., PARVUS. Shipped with scikit-learn as `load_wine()`.
RBF support vector machine in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation, `gamma` tuned with a validation curve, final evaluation on a held-out 25% test set.

![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)
1.
2.
3.

Open `Project_02_wine_cultivar_classification.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
^O
^R

