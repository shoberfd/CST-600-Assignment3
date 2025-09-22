# CST-600-Assignment3

# GBM Disease Diagnosis Model

This project uses a Gradient Boosting Machine (GBM) classifier, implemented with scikit-learn, to build a predictive model for breast cancer diagnosis. The entire project is developed in Python scripts using VS Code and GitHub for version control.

## Dataset

* **Source:** `sklearn.datasets.load_breast_cancer()`
* **Description:** This is a built-in scikit-learn dataset. It contains 569 samples with 30 numeric features (such as mean radius, mean texture, etc.) describing characteristics of cell nuclei.
* **Target:** Binary (0 = Malignant, 1 = Benign).
* **EDA Note:** The dataset is well-balanced (approx. 63% Benign, 37% Malignant) and contains no missing values.

## Environment Setup (Windows 11)

1.  Clone this repository.
2.  Create and activate a Python virtual environment:
    ```bash
    # For Windows
    py -3 -m venv .venv
    .venv\Scripts\activate
    ```
3.  Install the required libraries:
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

With the virtual environment activated, run the main script from the root directory:

```bash
python src/main.py
```

This single command will execute the entire pipeline:
1.  Load the dataset.
2.  Perform a 5-fold stratified cross-validation on the training data and print the mean stability.
3.  Train the final GBM model on the full training set.
4.  Evaluate the model on the 20% hold-out test set and print all metrics.
5.  Save an ROC curve to the `figures/` directory.
6.  Print the top 10 most important features for model interpretation.

## Summary of Decisions & Results

1.  **Preprocessing:**
    * The data was split 80/20 into training and test sets, using `stratify=y` to maintain class balance.
    * **No feature scaling (e.g., StandardScaler) was applied.** Tree-based models like Gradient Boosting are not sensitive to the magnitude of features, so this step is unnecessary and was omitted as per best practice.
    * The dataset is complete, so no imputation was needed.
    * All features are numeric, so no categorical encoding was needed.
2.  **Model:** A `GradientBoostingClassifier` was chosen. Key hyperparameters:
    * `n_estimators=100`: A good balance of performance and speed.
    * `max_depth=3`: Keeps trees simple to prevent overfitting.
    * `subsample=0.8`: Implements Stochastic Gradient Boosting for better generalization.
3.  **Validation:**
    * **Cross-Validation:** A 5-fold stratified CV on the training set showed a very stable mean ROC-AUC (e.g., ~0.99), confirming the model is robust.
    * **Test Set Evaluation:** The final model performed extremely well on the unseen test data, achieving an **Accuracy > 97%** and a **ROC-AUC > 0.99**.
4.  **Interpretation:** Model `feature_importances_` were extracted. The top predictors were consistently related to the "worst" (most extreme) measurements of tumors, such as `worst concave points` and `worst perimeter`.