import pandas as pd
import joblib

# Load the trained model
model = joblib.load("models/random_forest_model.pkl")

# Example: New sensor readings for a single machine
# Replace these values with real-time or test data
new_data = {
    "temperature": [75.0],
    "vibration": [2.5],
    "pressure": [1.2],
    "temperature_mean_5": [74.5],  # You can compute rolling mean if available
    "temperature_std_5": [0.3],
    "temperature_delta": [0.5],
    "vibration_mean_5": [2.3],
    "vibration_std_5": [0.2],
    "vibration_delta": [0.2],
    "pressure_mean_5": [1.1],
    "pressure_std_5": [0.1],
    "pressure_delta": [0.1]
}

# Convert to DataFrame
X_new = pd.DataFrame(new_data)

# Predict failure
prediction = model.predict(X_new)
prediction_proba = model.predict_proba(X_new)

print(f"Predicted Failure: {prediction[0]}")  # 0 = healthy, 1 = failure
print(f"Prediction Probability: {prediction_proba[0]}")
