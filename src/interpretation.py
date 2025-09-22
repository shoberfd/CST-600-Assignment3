import pandas as pd

def explain_model(model, feature_names):
    """
    Extracts and explains the feature importances from the GBM model.
    """
    print("\n--- Model Interpretation: Feature Importances ---")
    
    # Get the feature importances from the trained model
    importances = model.feature_importances_
    
    # Create a DataFrame for easy sorting and viewing
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort by importance in descending order
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
    
    print("Top 10 most important features:")
    print(feature_importance_df.head(10).to_string())
    
    # --- Stakeholder-Friendly Explanation ---
    top_feature_1 = feature_importance_df.iloc[0]['Feature']
    top_feature_2 = feature_importance_df.iloc[1]['Feature']
    
    print("\n--- Stakeholder Explanation ---")
    print(f"To make its diagnosis, the model relies most heavily on '{top_feature_1}' and '{top_feature_2}'.")
    print("In simple terms, these features relate to the 'worst' (most extreme) measurements of the")
    print("tumor's shape and size. This suggests the model learned to identify malignancy")
    print("by focusing on the most irregular characteristics of the cell nuclei.")