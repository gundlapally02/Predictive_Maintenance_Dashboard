import pandas as pd
import os

def load_data(path="data/raw/sensor_data.csv"):
    df = pd.read_csv(path)
    return df

def create_features(df):
    # Example rolling features for each sensor
    for col in ["temperature", "vibration", "pressure"]:
        df[f"{col}_mean_5"] = df[col].rolling(5, min_periods=1).mean()
        df[f"{col}_std_5"] = df[col].rolling(5, min_periods=1).std().fillna(0)
        df[f"{col}_delta"] = df[col].diff().fillna(0)
    return df

def save_features(df, path="data/processed/features.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Features saved at {path}")

def main():
    df = load_data()
    df = create_features(df)
    save_features(df)

if __name__ == "__main__":
    main()
