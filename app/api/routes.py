"""
NeuralShield AI - API Routes
All API endpoints for anomaly detection, forecasting, and model management.
"""

import time
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from app.api.schemas import (
    TimeSeriesInput,
    ForecastRequest,
    AnalyzeRequest,
    AnomalyResponse,
    AnomalyResult,
    ForecastResponse,
    AnalyzeResponse,
    ModelHealthResponse,
    DiagnosticRequest,
    DiagnosticResponse,
)
from app.core.security import verify_api_key
from app.core.config import get_settings
from app.ml.llm_agent import AIOpsAgent

router = APIRouter(prefix="/api/v1", tags=["NeuralShield AI"])

# These will be set by main.py on startup
_anomaly_detector = None
_forecaster = None
_preprocessor = None
_model_registry = None
_ai_agent = None
_start_time = time.time()


def set_models(detector, forecaster, preprocessor, registry):
    """Set model references from main.py startup."""
    global _anomaly_detector, _forecaster, _preprocessor, _model_registry, _ai_agent
    _anomaly_detector = detector
    _forecaster = forecaster
    _preprocessor = preprocessor
    _model_registry = registry
    
    settings = get_settings()
    _ai_agent = AIOpsAgent(api_key=settings.gemini_api_key)


def _get_severity(score: float) -> str:
    """Get severity level from anomaly score."""
    if score < 0.4:
        return "normal"
    elif score < 0.65:
        return "low"
    elif score < 0.8:
        return "medium"
    elif score < 0.9:
        return "high"
    else:
        return "critical"


@router.post(
    "/detect",
    response_model=AnomalyResponse,
    summary="Detect Anomalies",
    description="Analyze time-series data and detect anomalies using ensemble ML models.",
)
async def detect_anomalies(
    data: TimeSeriesInput,
    api_key: str = Depends(verify_api_key),
):
    """
    Detect anomalies in time-series data.

    Uses an ensemble of Isolation Forest and LSTM Autoencoder
    to identify unusual patterns in the input data.
    """
    start = time.time()
    settings = get_settings()

    if _anomaly_detector is None or _preprocessor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        values = np.array(data.values)

        # Preprocess
        features, aligned = _preprocessor.transform(values)

        # Predict
        prediction = _anomaly_detector.predict(features, aligned)

        # Build results
        results = []
        scores = prediction["anomaly_scores"]
        is_anomaly = prediction["is_anomaly"]
        confidence = prediction["confidence"]

        # Map back to original values (accounting for feature engineering offset)
        offset = len(values) - len(scores)
        for i in range(len(scores)):
            original_idx = i + offset
            results.append(
                AnomalyResult(
                    index=original_idx,
                    value=float(values[original_idx]),
                    anomaly_score=round(scores[i], 4),
                    is_anomaly=is_anomaly[i],
                    severity=_get_severity(scores[i]),
                    confidence=round(confidence[i], 4),
                )
            )

        anomalies_count = sum(1 for r in results if r.is_anomaly)
        processing_time = (time.time() - start) * 1000

        return AnomalyResponse(
            total_points=len(results),
            anomalies_detected=anomalies_count,
            anomaly_ratio=round(
                anomalies_count / max(len(results), 1), 4
            ),
            results=results,
            model_version=settings.model_version,
            processing_time_ms=round(processing_time, 2),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.post(
    "/forecast",
    response_model=ForecastResponse,
    summary="Forecast Future Values",
    description="Predict future time-series values with confidence intervals.",
)
async def forecast(
    data: ForecastRequest,
    api_key: str = Depends(verify_api_key),
):
    """
    Forecast future time-series values.

    Uses XGBoost with engineered features to predict
    future values and provide confidence intervals.
    """
    start = time.time()
    settings = get_settings()

    if _forecaster is None:
        raise HTTPException(status_code=503, detail="Forecaster not loaded")

    try:
        values = np.array(data.values)
        result = _forecaster.predict(values, horizon=data.horizon)
        processing_time = (time.time() - start) * 1000

        return ForecastResponse(
            predictions=result["predictions"],
            upper_bound=result["upper_bound"],
            lower_bound=result["lower_bound"],
            horizon=result["horizon"],
            confidence_level=result["confidence_level"],
            model_version=settings.model_version,
            processing_time_ms=round(processing_time, 2),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Full Analysis Pipeline",
    description="Run complete anomaly detection + forecasting + insights.",
)
async def full_analysis(
    data: AnalyzeRequest,
    api_key: str = Depends(verify_api_key),
):
    """
    Run the full analysis pipeline:
    1. Anomaly detection on input data
    2. Time-series forecasting
    3. Generate insights
    """
    start = time.time()
    settings = get_settings()

    if _anomaly_detector is None or _forecaster is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        values = np.array(data.values)

        # Anomaly detection
        features, aligned = _preprocessor.transform(values)
        prediction = _anomaly_detector.predict(features, aligned)

        offset = len(values) - len(prediction["anomaly_scores"])
        anomaly_results = []
        for i in range(len(prediction["anomaly_scores"])):
            idx = i + offset
            anomaly_results.append(
                AnomalyResult(
                    index=idx,
                    value=float(values[idx]),
                    anomaly_score=round(
                        prediction["anomaly_scores"][i], 4
                    ),
                    is_anomaly=prediction["is_anomaly"][i],
                    severity=_get_severity(
                        prediction["anomaly_scores"][i]
                    ),
                    confidence=round(prediction["confidence"][i], 4),
                )
            )

        anomalies_count = sum(
            1 for r in anomaly_results if r.is_anomaly
        )

        anomaly_response = AnomalyResponse(
            total_points=len(anomaly_results),
            anomalies_detected=anomalies_count,
            anomaly_ratio=round(
                anomalies_count / max(len(anomaly_results), 1), 4
            ),
            results=anomaly_results,
            model_version=settings.model_version,
            processing_time_ms=0,
        )

        # Forecasting
        forecast_result = _forecaster.predict(
            values, horizon=data.forecast_horizon
        )
        forecast_response = ForecastResponse(
            predictions=forecast_result["predictions"],
            upper_bound=forecast_result["upper_bound"],
            lower_bound=forecast_result["lower_bound"],
            horizon=forecast_result["horizon"],
            confidence_level=forecast_result["confidence_level"],
            model_version=settings.model_version,
            processing_time_ms=0,
        )

        # Generate insights
        scores = prediction["anomaly_scores"]
        insights = {
            "data_quality": "good" if anomalies_count / max(len(anomaly_results), 1) < 0.1 else "concerning",
            "anomaly_trend": "stable" if np.std(scores) < 0.2 else "volatile",
            "mean_anomaly_score": round(float(np.mean(scores)), 4),
            "max_anomaly_score": round(float(np.max(scores)), 4),
            "forecast_trend": "increasing" if forecast_result["predictions"][-1] > forecast_result["predictions"][0] else "decreasing",
            "risk_level": "low" if anomalies_count < 3 else "medium" if anomalies_count < 10 else "high",
            "recommendation": _generate_recommendation(
                anomalies_count, len(anomaly_results), float(np.max(scores))
            ),
        }

        processing_time = (time.time() - start) * 1000

        return AnalyzeResponse(
            anomaly_detection=anomaly_response,
            forecast=forecast_response,
            insights=insights,
            model_version=settings.model_version,
            processing_time_ms=round(processing_time, 2),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis error: {str(e)}",
        )


@router.get(
    "/model/health",
    response_model=ModelHealthResponse,
    summary="Model Health Check",
    description="Get model version, metrics, and health status.",
)
async def model_health(api_key: str = Depends(verify_api_key)):
    """Get the current model health and metrics."""
    if _model_registry is None:
        raise HTTPException(
            status_code=503, detail="Model registry not available"
        )

    report = _model_registry.get_health_report()
    uptime = time.time() - _start_time

    return ModelHealthResponse(
        status=report.get("status", "unknown"),
        active_version=report.get("active_version"),
        model_type=report.get("model_type"),
        metrics=report.get("metrics", {}),
        registered_at=report.get("registered_at"),
        total_versions=report.get("total_versions", 0),
        uptime_seconds=round(uptime, 2),
    )


def _generate_recommendation(
    anomaly_count: int, total: int, max_score: float
) -> str:
    """Generate actionable recommendation based on analysis."""
    ratio = anomaly_count / max(total, 1)

    if ratio < 0.02:
        return "System operating normally. No immediate action required."
    elif ratio < 0.05:
        return (
            "Minor anomalies detected. Monitor closely over the next hour."
        )
    elif ratio < 0.1:
        return (
            "Elevated anomaly rate. Investigate recent system changes "
            "and check for resource constraints."
        )
    elif max_score > 0.9:
        return (
            "CRITICAL: High-severity anomalies detected. "
            "Immediate investigation recommended. "
            "Check system logs and resource utilization."
        )
    else:
        return (
            "Significant anomaly activity. Review infrastructure health "
            "and consider scaling resources."
        )


@router.post(
    "/diagnose",
    response_model=DiagnosticResponse,
    summary="AI Auto-Diagnostics",
    description="Uses an LLM agent to diagnose anomalies and suggest remediation scripts.",
)
async def diagnose_anomaly(
    data: DiagnosticRequest,
    api_key: str = Depends(verify_api_key),
):
    """Diagnose an anomaly using Generative AI."""
    start = time.time()
    
    if _ai_agent is None:
        raise HTTPException(
            status_code=503, detail="AI Agent not initialized"
        )
        
    context = {
        "anomaly_score": data.anomaly_score,
        "severity": data.severity,
        "recent_values": data.recent_values
    }
    
    result = _ai_agent.analyze_anomaly(context)
    processing_time = (time.time() - start) * 1000
    
    return DiagnosticResponse(
        diagnosis=result["diagnosis"],
        remediation_script=result["remediation_script"],
        processing_time_ms=round(processing_time, 2)
    )
