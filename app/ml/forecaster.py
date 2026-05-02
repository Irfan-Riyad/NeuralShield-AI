"""
NeuralShield AI - Time-Series Forecaster
XGBoost-based forecasting with auto feature engineering.
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
from datetime import datetime

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


class TimeSeriesForecaster:
    """
    Time-series forecaster using XGBoost (or GradientBoosting fallback).
    Auto-engineers features from raw time-series and predicts future values.
    """

    def __init__(self, n_lags: int = 12, forecast_horizon: int = 24):
        self.n_lags = n_lags
        self.forecast_horizon = forecast_horizon
        self.model = None
        self.is_trained = False
        self.training_date = None
        self.metrics = {}
        self.feature_names = []

    def _create_features(self, values: np.ndarray) -> tuple:
        """
        Create supervised learning features from time-series.
        Returns (X, y) where X has lag features and y is the target.
        """
        df = pd.DataFrame({"value": values})

        # Lag features
        for lag in range(1, self.n_lags + 1):
            df[f"lag_{lag}"] = df["value"].shift(lag)

        # Rolling statistics
        for window in [3, 6, 12]:
            df[f"rolling_mean_{window}"] = (
                df["value"].rolling(window=window).mean()
            )
            df[f"rolling_std_{window}"] = (
                df["value"].rolling(window=window).std()
            )

        # Momentum features
        df["momentum_3"] = df["value"] - df["value"].shift(3)
        df["momentum_6"] = df["value"] - df["value"].shift(6)

        # Exponential moving average
        df["ema_6"] = df["value"].ewm(span=6).mean()
        df["ema_12"] = df["value"].ewm(span=12).mean()

        # Drop NaN
        df = df.dropna().reset_index(drop=True)

        self.feature_names = [
            col for col in df.columns if col != "value"
        ]

        X = df[self.feature_names].values
        y = df["value"].values

        return X, y

    def train(self, values: np.ndarray):
        """
        Train the forecaster on time-series values.

        Args:
            values: 1D numpy array of time-series values
        """
        X, y = self._create_features(values)

        # Train/test split (last 20% for validation)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Build model
        if HAS_XGBOOST:
            self.model = XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=0,
            )
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )

        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        self.is_trained = True
        self.training_date = datetime.utcnow().isoformat()
        self.metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "training_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "training_date": self.training_date,
        }

        return self.metrics

    def predict(
        self, values: np.ndarray, horizon: int = None
    ) -> dict:
        """
        Forecast future values.

        Args:
            values: Recent time-series values (need at least n_lags points)
            horizon: Number of steps to forecast

        Returns:
            dict with forecasted values, confidence intervals
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        horizon = horizon or self.forecast_horizon
        current_values = list(values.copy())
        predictions = []

        for _ in range(horizon):
            # Build features for the last point
            recent = np.array(current_values)
            X, _ = self._create_features(recent)
            if len(X) == 0:
                break

            # Predict next value
            next_val = float(self.model.predict(X[-1:, :])[0])
            predictions.append(next_val)
            current_values.append(next_val)

        # Calculate confidence intervals (using training RMSE)
        rmse = self.metrics.get("rmse", 0.1)
        predictions = np.array(predictions)
        ci_multipliers = np.sqrt(np.arange(1, len(predictions) + 1))

        upper_bound = predictions + 1.96 * rmse * ci_multipliers
        lower_bound = predictions - 1.96 * rmse * ci_multipliers

        return {
            "predictions": predictions.tolist(),
            "upper_bound": upper_bound.tolist(),
            "lower_bound": lower_bound.tolist(),
            "horizon": len(predictions),
            "confidence_level": 0.95,
            "model_metrics": self.metrics,
        }

    def get_feature_importance(self) -> dict:
        """Get feature importance ranking."""
        if not self.is_trained:
            return {}

        if HAS_XGBOOST:
            importances = self.model.feature_importances_
        else:
            importances = self.model.feature_importances_

        importance_dict = dict(
            zip(self.feature_names, importances.tolist())
        )
        # Sort by importance
        sorted_importance = dict(
            sorted(
                importance_dict.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        )
        return sorted_importance

    def save(self, directory: str):
        """Save the forecaster to disk."""
        os.makedirs(directory, exist_ok=True)

        joblib.dump(self.model, os.path.join(directory, "forecaster.joblib"))

        meta = {
            "n_lags": self.n_lags,
            "forecast_horizon": self.forecast_horizon,
            "is_trained": self.is_trained,
            "training_date": self.training_date,
            "metrics": self.metrics,
            "feature_names": self.feature_names,
            "has_xgboost": HAS_XGBOOST,
        }
        with open(os.path.join(directory, "forecaster_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "TimeSeriesForecaster":
        """Load a forecaster from disk."""
        with open(
            os.path.join(directory, "forecaster_meta.json")
        ) as f:
            meta = json.load(f)

        forecaster = cls(
            n_lags=meta["n_lags"],
            forecast_horizon=meta["forecast_horizon"],
        )
        forecaster.model = joblib.load(
            os.path.join(directory, "forecaster.joblib")
        )
        forecaster.is_trained = meta["is_trained"]
        forecaster.training_date = meta["training_date"]
        forecaster.metrics = meta["metrics"]
        forecaster.feature_names = meta["feature_names"]

        return forecaster
