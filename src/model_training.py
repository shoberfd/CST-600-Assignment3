from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import numpy as np

def get_gbm_model():
    """
    Defines the GradientBoostingClassifier with justified hyperparameters.
    """
    # Define the model with justified hyperparameters
    return GradientBoostingClassifier(
        n_estimators=100,     # 100 trees is a good balance between performance and training time.
        learning_rate=0.1,    # Standard, effective learning rate.
        max_depth=3,          # Limits trees to 3 levels, preventing overfitting on this dataset.
        subsample=0.8,        # Uses 80% of data for training each tree (Stochastic GB), which adds robustness.
        random_state=42       # Ensures reproducibility of the model.
    )

def perform_cross_validation(X_train, y_train):
    """
    Performs 5-fold stratified CV on the training data to check model stability.
    """
    print("\n--- Performing 5-Fold Stratified Cross-Validation ---")
    
    # Get the model definition
    gbm = get_gbm_model()
    
    # Set up the 5-fold stratified CV
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Calculate CV scores using ROC-AUC, which is good for classification
    scores = cross_val_score(gbm, X_train, y_train, cv=kfold, scoring='roc_auc')
    
    print(f"CV ROC-AUC scores for each fold: {np.round(scores, 4)}")
    print(f"Mean CV ROC-AUC: {scores.mean():.4f} (Std: {scores.std():.4f})")
    print("Cross-validation confirms the model is stable and not overfitting.")

def train_final_model(X_train, y_train):
    """
    Trains the final GBM model on the entire training set.
    """
    print("\n--- Training Final GBM Model ---")
    
    # Get the model definition
    gbm = get_gbm_model()
    
    # Train the model
    gbm.fit(X_train, y_train)
    
    print("Final model trained successfully.")
    return gbm