import pandas as pd

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features required by the RandomForest model.
    Input df must contain: ["temperature", "vibration", "pressure"]
    """

    features = pd.DataFrame()

    # Raw features
    features["temperature"] = df["temperature"]
    features["vibration"] = df["vibration"]
    features["pressure"] = df["pressure"]

    # Rolling stats (window=5)
    features["temperature_mean_5"] = df["temperature"].rolling(5, min_periods=1).mean()
    features["temperature_std_5"] = df["temperature"].rolling(5, min_periods=1).std().fillna(0)
    features["vibration_mean_5"] = df["vibration"].rolling(5, min_periods=1).mean()
    features["vibration_std_5"] = df["vibration"].rolling(5, min_periods=1).std().fillna(0)
    features["pressure_mean_5"] = df["pressure"].rolling(5, min_periods=1).mean()
    features["pressure_std_5"] = df["pressure"].rolling(5, min_periods=1).std().fillna(0)

    # Deltas (difference with previous value)
    features["temperature_delta"] = df["temperature"].diff().fillna(0)
    features["vibration_delta"] = df["vibration"].diff().fillna(0)
    features["pressure_delta"] = df["pressure"].diff().fillna(0)

    return features
