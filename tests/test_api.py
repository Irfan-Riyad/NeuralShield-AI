"""
NeuralShield AI - API Tests
Integration tests for all API endpoints.
"""

import pytest


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check(self, client):
        """Health endpoint should return 200 with status info."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["app_name"] == "NeuralShield AI"
        assert "version" in data
        assert "timestamp" in data

    def test_health_model_loaded(self, client):
        """Health endpoint should report model_loaded status."""
        response = client.get("/health")
        data = response.json()
        assert "model_loaded" in data


class TestAnomalyDetection:
    """Tests for the /api/v1/detect endpoint."""

    def test_detect_anomalies_success(self, client, sample_values, api_key):
        """Should successfully detect anomalies in valid data."""
        response = client.post(
            "/api/v1/detect",
            json={"values": sample_values},
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total_points" in data
        assert "anomalies_detected" in data
        assert "results" in data
        assert isinstance(data["results"], list)
        assert data["processing_time_ms"] > 0

    def test_detect_anomalies_no_api_key(self, client, sample_values):
        """Should return 401 without API key."""
        response = client.post(
            "/api/v1/detect",
            json={"values": sample_values},
        )
        assert response.status_code == 401

    def test_detect_anomalies_invalid_key(self, client, sample_values):
        """Should return 403 with invalid API key."""
        response = client.post(
            "/api/v1/detect",
            json={"values": sample_values},
            headers={"X-API-Key": "wrong-key"},
        )
        assert response.status_code == 403

    def test_detect_anomalies_too_few_values(self, client, api_key):
        """Should return 422 with too few data points."""
        response = client.post(
            "/api/v1/detect",
            json={"values": [1.0, 2.0]},
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 422

    def test_anomaly_result_structure(self, client, sample_values, api_key):
        """Each result should have the expected fields."""
        response = client.post(
            "/api/v1/detect",
            json={"values": sample_values},
            headers={"X-API-Key": api_key},
        )
        data = response.json()
        if data["results"]:
            result = data["results"][0]
            assert "index" in result
            assert "value" in result
            assert "anomaly_score" in result
            assert "is_anomaly" in result
            assert "severity" in result
            assert "confidence" in result


class TestForecasting:
    """Tests for the /api/v1/forecast endpoint."""

    def test_forecast_success(self, client, sample_values, api_key):
        """Should successfully forecast future values."""
        response = client.post(
            "/api/v1/forecast",
            json={"values": sample_values, "horizon": 12},
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) == 12
        assert len(data["upper_bound"]) == 12
        assert len(data["lower_bound"]) == 12
        assert data["confidence_level"] == 0.95

    def test_forecast_default_horizon(self, client, sample_values, api_key):
        """Should use default horizon when not specified."""
        response = client.post(
            "/api/v1/forecast",
            json={"values": sample_values},
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["horizon"] == 12

    def test_forecast_too_few_values(self, client, api_key):
        """Should return 422 with insufficient data."""
        response = client.post(
            "/api/v1/forecast",
            json={"values": [1.0, 2.0, 3.0], "horizon": 5},
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 422


class TestFullAnalysis:
    """Tests for the /api/v1/analyze endpoint."""

    def test_analyze_success(self, client, sample_values, api_key):
        """Should return complete analysis results."""
        response = client.post(
            "/api/v1/analyze",
            json={
                "values": sample_values,
                "forecast_horizon": 10,
            },
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert "anomaly_detection" in data
        assert "forecast" in data
        assert "insights" in data
        assert "model_version" in data

    def test_analyze_insights_structure(
        self, client, sample_values, api_key
    ):
        """Insights should contain expected fields."""
        response = client.post(
            "/api/v1/analyze",
            json={"values": sample_values, "forecast_horizon": 5},
            headers={"X-API-Key": api_key},
        )
        data = response.json()
        insights = data["insights"]
        assert "data_quality" in insights
        assert "risk_level" in insights
        assert "recommendation" in insights


class TestModelHealth:
    """Tests for the /api/v1/model/health endpoint."""

    def test_model_health(self, client, api_key):
        """Should return model health info."""
        response = client.get(
            "/api/v1/model/health",
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "uptime_seconds" in data
        assert data["uptime_seconds"] >= 0
