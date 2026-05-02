"""
NeuralShield AI - Training Pipeline
Generates synthetic data, trains all models, and saves to registry.
"""

import numpy as np
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.ml.preprocessor import TimeSeriesPreprocessor
from app.ml.anomaly_detector import EnsembleAnomalyDetector
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.model_registry import ModelRegistry


def generate_synthetic_data(
    n_samples: int = 5000,
    anomaly_ratio: float = 0.05,
    seed: int = 42,
) -> tuple:
    """
    Generate synthetic time-series data simulating server/network metrics.

    Creates realistic patterns with:
    - Daily cyclic patterns (sinusoidal)
    - Trend component
    - Random noise
    - Injected anomalies (spikes, drops, level shifts)

    Returns:
        (data, labels) where labels[i] = 1 if anomaly, 0 if normal
    """
    np.random.seed(seed)

    t = np.arange(n_samples)

    # Base signal: daily cycle (period ~100 points)
    daily_cycle = 10 * np.sin(2 * np.pi * t / 100)

    # Weekly pattern (period ~700 points)
    weekly_cycle = 5 * np.sin(2 * np.pi * t / 700)

    # Slight upward trend
    trend = 0.002 * t

    # Random noise
    noise = np.random.normal(0, 1.5, n_samples)

    # Base signal
    data = 50 + daily_cycle + weekly_cycle + trend + noise

    # Labels (0 = normal, 1 = anomaly)
    labels = np.zeros(n_samples, dtype=int)

    # Inject anomalies
    n_anomalies = int(n_samples * anomaly_ratio)

    # Type 1: Sudden spikes
    spike_count = max(n_anomalies // 3, 0)
    spike_range = list(range(min(100, n_samples // 5), max(n_samples - 100, n_samples // 2)))
    if spike_count > 0 and len(spike_range) > 0:
        spike_indices = np.random.choice(
            spike_range, size=min(spike_count, len(spike_range)), replace=False
        )
        for idx in spike_indices:
            magnitude = np.random.uniform(15, 30)
            direction = np.random.choice([-1, 1])
            data[idx] += direction * magnitude
            labels[idx] = 1

    # Type 2: Level shifts (sustained anomalies)
    n_shifts = max(n_anomalies // 6, 0)
    if n_shifts > 0 and n_samples > 60:
        for _ in range(n_shifts):
            start = np.random.randint(min(200, n_samples // 3), n_samples - 10)
            length = np.random.randint(3, min(20, n_samples - start))
            shift = np.random.uniform(10, 20) * np.random.choice([-1, 1])
            data[start:start + length] += shift
            labels[start:start + length] = 1

    # Type 3: Frequency anomalies (sudden oscillation)
    n_freq = max(n_anomalies // 6, 0)
    if n_freq > 0 and n_samples > 40:
        for _ in range(n_freq):
            start = np.random.randint(min(200, n_samples // 3), n_samples - 10)
            length = np.random.randint(5, min(30, n_samples - start))
            freq_anomaly = 8 * np.sin(
                np.linspace(0, 10 * np.pi, length)
            )
            data[start:start + length] += freq_anomaly
            labels[start:start + length] = 1

    return data, labels


def train_all_models(
    model_dir: str = "models",
    version: str = "v1.0.0",
):
    """
    Full training pipeline:
    1. Generate synthetic data
    2. Preprocess and engineer features
    3. Train anomaly detector
    4. Train forecaster
    5. Save everything to model registry
    """
    print("=" * 60)
    print("  NeuralShield AI - Model Training Pipeline")
    print("=" * 60)

    # Initialize registry
    registry = ModelRegistry(base_dir=model_dir)

    # Step 1: Generate synthetic data
    print("\n[1/5] Generating synthetic training data...")
    data, labels = generate_synthetic_data(n_samples=5000)
    print(f"  -> Generated {len(data)} samples")
    print(f"  -> Anomaly ratio: {labels.sum() / len(labels):.2%}")

    # Step 2: Preprocess
    print("\n[2/5] Preprocessing and feature engineering...")
    preprocessor = TimeSeriesPreprocessor(n_lags=12)
    features, aligned_values = preprocessor.fit_transform(data)
    print(f"  -> Engineered {features.shape[1]} features")
    print(f"  -> Usable samples: {features.shape[0]}")

    # Step 3: Train anomaly detector
    print("\n[3/5] Training Ensemble Anomaly Detector...")
    detector = EnsembleAnomalyDetector(
        contamination=0.05,
        weight_iforest=0.6,
        weight_autoencoder=0.4,
        sequence_length=10,
        threshold=0.65,
    )
    detector.train(features, aligned_values)
    print(f"  -> Isolation Forest: trained on {len(features)} samples")
    print(f"  -> LSTM Autoencoder: trained on sequences")
    print(f"  -> Threshold: {detector.threshold}")

    # Validate detector
    results = detector.predict(features[:200], aligned_values[:200])
    n_detected = sum(results["is_anomaly"])
    print(f"  -> Validation: {n_detected}/{200} flagged as anomalies")

    # Step 4: Train forecaster
    print("\n[4/5] Training Time-Series Forecaster...")
    forecaster = TimeSeriesForecaster(n_lags=12, forecast_horizon=24)
    forecast_metrics = forecaster.train(data)
    print(f"  -> MAE: {forecast_metrics['mae']:.4f}")
    print(f"  -> RMSE: {forecast_metrics['rmse']:.4f}")

    # Validate forecaster
    forecast = forecaster.predict(data[-100:], horizon=12)
    print(f"  -> Test forecast: {len(forecast['predictions'])} steps predicted")

    # Step 5: Save everything
    print("\n[5/5] Saving models to registry...")
    version_dir = registry.register_model(
        version=version,
        model_type="ensemble",
        metrics={
            "anomaly_detector": detector.metrics,
            "forecaster": forecast_metrics,
        },
        description="Initial production model with synthetic training data",
    )

    # Save individual models
    detector_dir = os.path.join(version_dir, "anomaly_detector")
    detector.save(detector_dir)
    print(f"  -> Anomaly detector saved to {detector_dir}")

    forecaster_dir = os.path.join(version_dir, "forecaster")
    forecaster.save(forecaster_dir)
    print(f"  -> Forecaster saved to {forecaster_dir}")

    preprocessor_path = os.path.join(version_dir, "preprocessor.joblib")
    preprocessor.save(preprocessor_path)
    print(f"  -> Preprocessor saved to {preprocessor_path}")

    print("\n" + "=" * 60)
    print("  [OK] Training complete!")
    print(f"  Model version: {version}")
    print(f"  Saved to: {version_dir}")
    print("=" * 60)

    return {
        "version": version,
        "path": version_dir,
        "anomaly_metrics": detector.metrics,
        "forecast_metrics": forecast_metrics,
    }


if __name__ == "__main__":
    train_all_models()
