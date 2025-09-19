import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import os

def main():
    # Paths
    features_path = "data/processed/features.csv"
    model_path = "models/random_forest_model.pkl"

    # Create models folder if not exists
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    # Load features
    df = pd.read_csv(features_path)
    print("✅ Features loaded:", df.shape)

    # Define target and features
    target = "failure"  # your label column
    X = df.drop(columns=[target, "machine_id", "time"])  # drop ID and time
    y = df[target]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    print("✅ Model trained")

    # Predict & evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Save the trained model
    joblib.dump(clf, model_path)
    print(f"✅ Model saved to {model_path}")

if __name__ == "__main__":
    main()
