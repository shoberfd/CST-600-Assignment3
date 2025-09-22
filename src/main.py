from sklearn.model_selection import train_test_split
import os

# Import all our custom modules
from data_loader import load_data
from model_training import perform_cross_validation, train_final_model
from evaluation import evaluate_model
from interpretation import explain_model

def main_pipeline():
    """
    Runs the full data science pipeline for disease diagnosis.
    """
    print("Starting the GBM Disease Diagnosis Pipeline...")
    
    # Ensure the 'figures' directory exists
    if not os.path.exists('figures'):
        os.makedirs('figures')
        
    # 1. Load Data
    X, y = load_data()
    
    # 2. Split Data (80% train, 20% test)
    # We stratify on 'y' to ensure both train and test sets have a similar
    # proportion of malignant and benign samples.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,    # 20% hold-out test set
        random_state=42,  # For reproducibility
        stratify=y        # Maintain class balance in splits
    )
    print(f"\nData split into {len(X_train)} train samples and {len(X_test)} test samples.")

    # 3. Perform Cross-Validation (on the training set)
    perform_cross_validation(X_train, y_train)

    # 4. Train Final Model (on the full training set)
    model = train_final_model(X_train, y_train)

    # 5. Evaluate Model (on the hold-out test set)
    evaluate_model(model, X_test, y_test)

    # 6. Interpret Model
    explain_model(model, X.columns)
    
    print("\nGBM Disease Diagnosis Pipeline finished successfully. 🩺")

# Standard Python entry point
if __name__ == "__main__":
    main_pipeline()