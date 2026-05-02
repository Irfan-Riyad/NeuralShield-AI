"""
NeuralShield AI - Pydantic Schemas
Request/Response models for the API.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ── Request Schemas ─────────────────────────────────────────

class TimeSeriesInput(BaseModel):
    """Input schema for anomaly detection."""

    values: list[float] = Field(
        ...,
        min_length=5,
        description="Time-series values to analyze (minimum 5 data points)",
        examples=[[1.2, 1.3, 1.1, 1.4, 1.2, 8.9, 1.3, 1.1]],
    )
    timestamps: Optional[list[str]] = Field(
        default=None,
        description="Optional ISO format timestamps for each value",
    )


class ForecastRequest(BaseModel):
    """Input schema for time-series forecasting."""

    values: list[float] = Field(
        ...,
        min_length=20,
        description="Historical time-series values (minimum 20 data points)",
    )
    horizon: int = Field(
        default=12,
        ge=1,
        le=100,
        description="Number of future steps to forecast",
    )


class AnalyzeRequest(BaseModel):
    """Input schema for full analysis pipeline."""

    values: list[float] = Field(
        ...,
        min_length=20,
        description="Time-series values for full analysis",
    )
    forecast_horizon: int = Field(
        default=12,
        ge=1,
        le=100,
        description="Number of future steps to forecast",
    )


class DiagnosticRequest(BaseModel):
    """Input schema for AI auto-diagnostics."""
    
    anomaly_score: float = Field(..., description="The score of the detected anomaly")
    severity: str = Field(..., description="The severity level")
    recent_values: list[float] = Field(..., description="The recent time-series values")


# ── Response Schemas ────────────────────────────────────────

class AnomalyResult(BaseModel):
    """Single anomaly detection result."""

    index: int
    value: float
    anomaly_score: float
    is_anomaly: bool
    severity: str
    confidence: float


class AnomalyResponse(BaseModel):
    """Response schema for anomaly detection."""

    total_points: int
    anomalies_detected: int
    anomaly_ratio: float
    results: list[AnomalyResult]
    model_version: str
    processing_time_ms: float


class ForecastResponse(BaseModel):
    """Response schema for forecasting."""

    predictions: list[float]
    upper_bound: list[float]
    lower_bound: list[float]
    horizon: int
    confidence_level: float
    model_version: str
    processing_time_ms: float


class AnalyzeResponse(BaseModel):
    """Response schema for full analysis."""

    anomaly_detection: AnomalyResponse
    forecast: ForecastResponse
    insights: dict
    model_version: str
    processing_time_ms: float


class ModelHealthResponse(BaseModel):
    """Response schema for model health check."""

    status: str
    active_version: Optional[str]
    model_type: Optional[str]
    metrics: dict
    registered_at: Optional[str]
    total_versions: int
    uptime_seconds: float


class DiagnosticResponse(BaseModel):
    """Response schema for AI diagnostics."""
    
    diagnosis: str
    remediation_script: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Response schema for system health check."""

    status: str
    app_name: str
    version: str
    timestamp: str
    model_loaded: bool
