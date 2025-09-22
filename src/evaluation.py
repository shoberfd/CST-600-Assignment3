from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    RocCurveDisplay, accuracy_score, precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test):
    """
    Generates and prints evaluation metrics for the hold-out test set.
    """
    print("\n--- Evaluating Model on Hold-Out Test Set ---")
    
    # Generate predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] # Probabilities for the positive class (1 = 'Benign')

    # --- Report all required metrics ---
    print("\nKey Metrics:")
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision (Benign): {precision_score(y_test, y_pred, pos_label=1):.4f}")
    print(f"  Recall (Benign): {recall_score(y_test, y_pred, pos_label=1):.4f}")
    print(f"  F1-Score (Benign): {f1_score(y_test, y_pred, pos_label=1):.4f}")
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"  ROC-AUC Score: {roc_auc:.4f}")

    # Confusion Matrix
    print("\nConfusion Matrix:")
    # Rows are True (Malignant, Benign), Columns are Predicted (Malignant, Benign)
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"  True Neg (Malignant): {cm[0, 0]} | False Pos: {cm[0, 1]}")
    print(f"  False Neg (Benign):   {cm[1, 0]} | True Pos (Benign):  {cm[1, 1]}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Malignant (0)', 'Benign (1)']))

    # --- Plot and Save ROC Curve ---
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title('ROC Curve - Test Set')
    
    # Save the figure to the 'figures' directory
    save_path = 'figures/roc_curve.png'
    plt.savefig(save_path)
    print(f"\nROC curve saved to {save_path}")