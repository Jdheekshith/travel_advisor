import joblib
import pandas as pd

# Load the saved model and preprocessors
model = joblib.load('saved/random_forest_model.joblib')
scaler = joblib.load('saved/scaler.joblib')
imputer = joblib.load('saved/imputer.joblib')
feature_names = joblib.load('saved/feature_names.joblib')

# Example of how to use the model on new data
def predict_safety(new_data):
    # Ensure the data has the correct features in the correct order
    X = new_data[feature_names]
    
    # Apply the same preprocessing steps
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    
    return predictions, probabilities
