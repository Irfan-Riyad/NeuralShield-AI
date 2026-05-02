"""
NeuralShield AI - Model Tests
Unit tests for ML models.
"""

import pytest
import numpy as np
import tempfile
import os


class TestPreprocessor:
    """Tests for the TimeSeriesPreprocessor."""

    def test_feature_engineering(self, trained_models):
        """Feature engineering should produce expected columns."""
        preprocessor = trained_models["preprocessor"]
        values = np.random.randn(100) + 50
        df = preprocessor.engineer_features(values)
        assert "value" in df.columns
        assert "lag_1" in df.columns
        assert "rolling_mean_3" in df.columns
        assert "z_score" in df.columns

    def test_transform_shape(self, trained_models):
        """Transform should return features and aligned values."""
        preprocessor = trained_models["preprocessor"]
        values = np.random.randn(100) + 50
        features, aligned = preprocessor.transform(values)
        assert features.shape[0] == aligned.shape[0]
        assert features.shape[1] > 0

    def test_save_load(self, trained_models):
        """Preprocessor should survive save/load cycle."""
        from app.ml.preprocessor import TimeSeriesPreprocessor

        preprocessor = trained_models["preprocessor"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "preprocessor.joblib")
            preprocessor.save(path)
            loaded = TimeSeriesPreprocessor.load(path)
            assert loaded.is_fitted
            assert loaded.n_lags == preprocessor.n_lags


class TestAnomalyDetector:
    """Tests for the EnsembleAnomalyDetector."""

    def test_predict_returns_expected_keys(self, trained_models):
        """Prediction should return all expected keys."""
        detector = trained_models["detector"]
        features = trained_models["features"][:50]
        aligned = trained_models["aligned"][:50]

        result = detector.predict(features, aligned)
        assert "anomaly_scores" in result
        assert "is_anomaly" in result
        assert "confidence" in result
        assert "details" in result

    def test_scores_in_range(self, trained_models):
        """Anomaly scores should be between 0 and 1."""
        detector = trained_models["detector"]
        features = trained_models["features"][:50]
        aligned = trained_models["aligned"][:50]

        result = detector.predict(features, aligned)
        scores = result["anomaly_scores"]
        assert all(0 <= s <= 1 for s in scores)

    def test_is_anomaly_is_boolean(self, trained_models):
        """is_anomaly flags should be boolean."""
        detector = trained_models["detector"]
        features = trained_models["features"][:50]
        aligned = trained_models["aligned"][:50]

        result = detector.predict(features, aligned)
        assert all(isinstance(v, bool) for v in result["is_anomaly"])

    def test_save_load(self, trained_models):
        """Detector should survive save/load cycle."""
        from app.ml.anomaly_detector import EnsembleAnomalyDetector

        detector = trained_models["detector"]
        with tempfile.TemporaryDirectory() as tmp:
            detector.save(tmp)
            loaded = EnsembleAnomalyDetector.load(tmp)
            assert loaded.is_trained
            assert loaded.threshold == detector.threshold

    def test_severity_levels(self):
        """Severity classification should work correctly."""
        from app.ml.anomaly_detector import EnsembleAnomalyDetector

        assert EnsembleAnomalyDetector._get_severity(0.1) == "normal"
        assert EnsembleAnomalyDetector._get_severity(0.5) == "low"
        assert EnsembleAnomalyDetector._get_severity(0.7) == "medium"
        assert EnsembleAnomalyDetector._get_severity(0.85) == "high"
        assert EnsembleAnomalyDetector._get_severity(0.95) == "critical"


class TestForecaster:
    """Tests for the TimeSeriesForecaster."""

    def test_train_returns_metrics(self, trained_models):
        """Training should produce metrics."""
        forecaster = trained_models["forecaster"]
        assert forecaster.is_trained
        assert "mae" in forecaster.metrics
        assert "rmse" in forecaster.metrics

    def test_predict_returns_expected_keys(self, trained_models):
        """Forecast should return predictions with confidence intervals."""
        forecaster = trained_models["forecaster"]
        data = trained_models["data"]

        result = forecaster.predict(data[-100:], horizon=10)
        assert "predictions" in result
        assert "upper_bound" in result
        assert "lower_bound" in result
        assert len(result["predictions"]) == 10

    def test_confidence_intervals(self, trained_models):
        """Upper bound should be above predictions, lower below."""
        forecaster = trained_models["forecaster"]
        data = trained_models["data"]

        result = forecaster.predict(data[-100:], horizon=10)
        for i in range(len(result["predictions"])):
            assert result["upper_bound"][i] >= result["predictions"][i]
            assert result["lower_bound"][i] <= result["predictions"][i]

    def test_feature_importance(self, trained_models):
        """Feature importance should return non-empty dict."""
        forecaster = trained_models["forecaster"]
        importance = forecaster.get_feature_importance()
        assert len(importance) > 0

    def test_save_load(self, trained_models):
        """Forecaster should survive save/load cycle."""
        from app.ml.forecaster import TimeSeriesForecaster

        forecaster = trained_models["forecaster"]
        with tempfile.TemporaryDirectory() as tmp:
            forecaster.save(tmp)
            loaded = TimeSeriesForecaster.load(tmp)
            assert loaded.is_trained
            assert loaded.n_lags == forecaster.n_lags


class TestSyntheticDataGenerator:
    """Tests for the synthetic data generator."""

    def test_generate_data_shape(self):
        """Generated data should have correct shape."""
        from app.ml.train_pipeline import generate_synthetic_data

        data, labels = generate_synthetic_data(n_samples=100)
        assert len(data) == 100
        assert len(labels) == 100

    def test_generate_data_has_anomalies(self):
        """Generated data should contain anomalies."""
        from app.ml.train_pipeline import generate_synthetic_data

        data, labels = generate_synthetic_data(
            n_samples=1000, anomaly_ratio=0.1
        )
        assert labels.sum() > 0

    def test_generate_data_reproducible(self):
        """Same seed should produce same data."""
        from app.ml.train_pipeline import generate_synthetic_data

        d1, l1 = generate_synthetic_data(n_samples=100, seed=42)
        d2, l2 = generate_synthetic_data(n_samples=100, seed=42)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(l1, l2)
