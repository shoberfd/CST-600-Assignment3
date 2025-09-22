import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_data():
    """
    Loads the scikit-learn breast cancer dataset into pandas DataFrames.
    """
    print("Loading breast cancer dataset...")
    # Load the dataset object
    data = load_breast_cancer()
    
    # Create DataFrame for features, using the provided feature names
    X = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Create Series for the target variable
    y = pd.Series(data.target, name="target")
    
    print("Dataset loaded successfully.")
    
    # Perform a quick EDA check for class balance, as required
    print("\n--- Initial EDA: Class Balance ---")
    # 0 = malignant, 1 = benign
    class_balance = y.value_counts(normalize=True)
    print(f"Benign (1):   {class_balance[1]:.2%}")
    print(f"Malignant (0): {class_balance[0]:.2%}")
    
    return X, y