import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/random_forest_model.pkl")

# Load features
df = pd.read_csv("data/processed/features.csv")
X = df.drop(columns=["failure", "machine_id", "time"])

# Feature importance
importances = model.feature_importances_
feat_names = X.columns
feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)

# Print top 10 important features
print("Top 10 Important Features:")
print(feat_imp.head(10))

# Plot
plt.figure(figsize=(10,6))
feat_imp.head(10).plot(kind="barh")
plt.title("Top 10 Feature Importances")
plt.gca().invert_yaxis()
plt.show()
