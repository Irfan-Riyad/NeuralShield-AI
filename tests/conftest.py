"""
NeuralShield AI - Test Fixtures
Shared pytest fixtures for API and model tests.
"""

import os
import sys
import pytest
import numpy as np
from fastapi.testclient import TestClient

# Add project root to path
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


@pytest.fixture(scope="session")
def trained_models():
    """Train models once for the entire test session."""
    from app.ml.train_pipeline import generate_synthetic_data
    from app.ml.preprocessor import TimeSeriesPreprocessor
    from app.ml.anomaly_detector import EnsembleAnomalyDetector
    from app.ml.forecaster import TimeSeriesForecaster

    # Generate small dataset for testing
    data, labels = generate_synthetic_data(n_samples=500)

    # Preprocessor
    preprocessor = TimeSeriesPreprocessor(n_lags=12)
    features, aligned = preprocessor.fit_transform(data)

    # Anomaly detector
    detector = EnsembleAnomalyDetector(
        contamination=0.05,
        sequence_length=10,
        threshold=0.65,
    )
    detector.train(features, aligned)

    # Forecaster
    forecaster = TimeSeriesForecaster(n_lags=12, forecast_horizon=12)
    forecaster.train(data)

    return {
        "preprocessor": preprocessor,
        "detector": detector,
        "forecaster": forecaster,
        "data": data,
        "labels": labels,
        "features": features,
        "aligned": aligned,
    }


@pytest.fixture
def sample_values():
    """Generate sample time-series values for testing."""
    np.random.seed(42)
    t = np.arange(100)
    values = 50 + 10 * np.sin(2 * np.pi * t / 50) + np.random.normal(0, 1, 100)
    # Inject an anomaly
    values[75] = 100.0
    return values.tolist()


@pytest.fixture
def api_key():
    """Default API key for testing."""
    return "neuralshield-dev-key-2024"


@pytest.fixture
def client(trained_models, api_key):
    """Create a test client with loaded models."""
    from app.main import app
    from app.api.routes import set_models
    from app.ml.model_registry import ModelRegistry

    registry = ModelRegistry(base_dir="models")

    set_models(
        trained_models["detector"],
        trained_models["forecaster"],
        trained_models["preprocessor"],
        registry,
    )

    with TestClient(app) as c:
        yield c
