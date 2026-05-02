"""
NeuralShield AI - Data Preprocessor
Feature engineering and data transformation for time-series ML models.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os


class TimeSeriesPreprocessor:
    """
    Preprocesses raw time-series data for anomaly detection and forecasting.
    Handles scaling, feature engineering, and train/test splitting.
    """

    def __init__(self, n_lags: int = 12, rolling_windows: list = None):
        self.n_lags = n_lags
        self.rolling_windows = rolling_windows or [3, 6, 12]
        self.scaler = StandardScaler()
        self.is_fitted = False

    def engineer_features(self, values: np.ndarray) -> pd.DataFrame:
        """
        Engineer features from raw time-series values.

        Creates:
        - Lag features (t-1, t-2, ..., t-n)
        - Rolling statistics (mean, std, min, max)
        - Rate of change
        - Z-score
        """
        df = pd.DataFrame({"value": values})

        # Lag features
        for lag in range(1, self.n_lags + 1):
            df[f"lag_{lag}"] = df["value"].shift(lag)

        # Rolling statistics
        for window in self.rolling_windows:
            df[f"rolling_mean_{window}"] = (
                df["value"].rolling(window=window).mean()
            )
            df[f"rolling_std_{window}"] = (
                df["value"].rolling(window=window).std()
            )
            df[f"rolling_min_{window}"] = (
                df["value"].rolling(window=window).min()
            )
            df[f"rolling_max_{window}"] = (
                df["value"].rolling(window=window).max()
            )

        # Rate of change
        df["rate_of_change"] = df["value"].pct_change()
        df["rate_of_change_2"] = df["value"].pct_change(periods=2)

        # Absolute deviation from rolling mean
        df["abs_deviation"] = abs(
            df["value"] - df["rolling_mean_6"]
        )

        # Z-score (how many standard deviations from mean)
        rolling_mean = df["value"].rolling(window=12).mean()
        rolling_std = df["value"].rolling(window=12).std()
        df["z_score"] = (df["value"] - rolling_mean) / (rolling_std + 1e-8)

        # Drop NaN rows created by lag/rolling features
        df = df.dropna().reset_index(drop=True)

        return df

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        """Fit the scaler and transform the feature-engineered data."""
        df = self.engineer_features(values)
        features = df.drop(columns=["value"]).values
        scaled = self.scaler.fit_transform(features)
        self.is_fitted = True
        return scaled, df["value"].values

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Transform new data using the fitted scaler."""
        if not self.is_fitted:
            raise ValueError(
                "Preprocessor not fitted. Call fit_transform() first."
            )
        df = self.engineer_features(values)
        features = df.drop(columns=["value"]).values
        scaled = self.scaler.transform(features)
        return scaled, df["value"].values

    def prepare_sequences(
        self, values: np.ndarray, sequence_length: int = 10
    ) -> np.ndarray:
        """
        Prepare sequences for the LSTM Autoencoder.
        Returns shape (n_samples, sequence_length, 1).
        """
        sequences = []
        for i in range(len(values) - sequence_length):
            sequences.append(values[i: i + sequence_length])
        return np.array(sequences).reshape(-1, sequence_length, 1)

    def save(self, path: str):
        """Save the preprocessor to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "n_lags": self.n_lags,
                "rolling_windows": self.rolling_windows,
                "is_fitted": self.is_fitted,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "TimeSeriesPreprocessor":
        """Load a preprocessor from disk."""
        data = joblib.load(path)
        preprocessor = cls(
            n_lags=data["n_lags"],
            rolling_windows=data["rolling_windows"],
        )
        preprocessor.scaler = data["scaler"]
        preprocessor.is_fitted = data["is_fitted"]
        return preprocessor
