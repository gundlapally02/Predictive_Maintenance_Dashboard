import pandas as pd
import os

def create_features(df):
    """
    Create rolling statistics and delta features for predictive maintenance.
    """
    # List of sensor columns
    sensor_cols = ["temperature", "vibration", "pressure"]

    for col in sensor_cols:
        # Rolling mean (window=5)
        df[f"{col}_mean_5"] = df.groupby("machine_id")[col].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        # Rolling std (window=5)
        df[f"{col}_std_5"] = df.groupby("machine_id")[col].transform(
            lambda x: x.rolling(5, min_periods=1).std()
        )
        # Delta (difference with previous time step)
        df[f"{col}_delta"] = df.groupby("machine_id")[col].transform(lambda x: x.diff())

    return df

def main():
    # Paths
    raw_data_path = "data/raw/sensor_data.csv"
    processed_data_path = "data/processed/features.csv"

    # Create processed folder if it does not exist
    os.makedirs(os.path.dirname(processed_data_path), exist_ok=True)

    # Load raw sensor data
    df = pd.read_csv(raw_data_path)
    print("✅ Raw data loaded:", df.shape)
    print("Columns:", df.columns)

    # Create features
    df = create_features(df)
    print("✅ Features created:", df.shape)

    # Save processed features
    df.to_csv(processed_data_path, index=False)
    print("✅ Features saved to", processed_data_path)

if __name__ == "__main__":
    main()
