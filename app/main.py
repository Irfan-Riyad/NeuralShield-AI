"""
NeuralShield AI - Main Application
FastAPI application with model loading, CORS, and static file serving.
"""

import os
import time
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.api.routes import router as api_router, set_models
from app.api.schemas import HealthResponse
from app.ml.anomaly_detector import EnsembleAnomalyDetector
from app.ml.forecaster import TimeSeriesForecaster
from app.ml.preprocessor import TimeSeriesPreprocessor
from app.ml.model_registry import ModelRegistry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("neuralshield")

# Track startup time
START_TIME = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load models on startup, cleanup on shutdown."""
    settings = get_settings()

    logger.info("=" * 50)
    logger.info("  NeuralShield AI - Starting Up")
    logger.info("=" * 50)

    # Initialize model registry
    registry = ModelRegistry(base_dir=settings.model_path)
    version = registry.get_active_version()

    detector = None
    forecaster = None
    preprocessor = None

    if version:
        model_path = registry.get_model_path(version)
        logger.info(f"Loading model version: {version}")

        try:
            # Load anomaly detector
            detector_path = os.path.join(model_path, "anomaly_detector")
            if os.path.exists(detector_path):
                detector = EnsembleAnomalyDetector.load(detector_path)
                logger.info("  ✓ Anomaly detector loaded")

            # Load forecaster
            forecaster_path = os.path.join(model_path, "forecaster")
            if os.path.exists(forecaster_path):
                forecaster = TimeSeriesForecaster.load(forecaster_path)
                logger.info("  ✓ Forecaster loaded")

            # Load preprocessor
            preprocessor_path = os.path.join(
                model_path, "preprocessor.joblib"
            )
            if os.path.exists(preprocessor_path):
                preprocessor = TimeSeriesPreprocessor.load(
                    preprocessor_path
                )
                logger.info("  ✓ Preprocessor loaded")

        except Exception as e:
            logger.error(f"Error loading models: {e}")
    else:
        logger.warning("No trained models found. Run training pipeline first.")
        logger.warning("  python -m app.ml.train_pipeline")

    # Set models on router
    set_models(detector, forecaster, preprocessor, registry)

    logger.info("NeuralShield AI is ready! 🛡️")
    logger.info(f"  Dashboard: http://{settings.host}:{settings.port}")
    logger.info(f"  API Docs:  http://{settings.host}:{settings.port}/docs")

    yield

    # Shutdown
    logger.info("NeuralShield AI shutting down...")


# Create FastAPI app
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {
            "name": "NeuralShield AI",
            "description": "Anomaly detection & predictive analytics endpoints",
        },
        {
            "name": "System",
            "description": "Health checks and system status",
        },
    ],
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# Mount static files (frontend dashboard)
frontend_dir = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "frontend"
)
if os.path.exists(frontend_dir):
    app.mount(
        "/static",
        StaticFiles(directory=frontend_dir),
        name="static",
    )


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve the frontend dashboard."""
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "NeuralShield AI API", "docs": "/docs"}


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="System Health Check",
)
async def health_check():
    """Check if the application and models are healthy."""
    from app.api.routes import _anomaly_detector

    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version=settings.app_version,
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_loaded=_anomaly_detector is not None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level,
    )
