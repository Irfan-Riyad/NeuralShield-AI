"""
NeuralShield AI - Application Configuration
Manages environment variables and application settings using Pydantic Settings.
"""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API
    app_name: str = "NeuralShield AI"
    app_version: str = "1.0.0"
    app_description: str = (
        "Intelligent Real-Time Anomaly Detection & Predictive Analytics Platform"
    )
    debug: bool = False

    # Security
    api_key: str = Field(default="neuralshield-dev-key-2024", alias="API_KEY")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="info", alias="LOG_LEVEL")

    # CORS
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    # Model
    model_version: str = Field(default="v1.0.0", alias="MODEL_VERSION")
    model_dir: str = Field(default="models", alias="MODEL_DIR")

    # Anomaly Detection
    anomaly_threshold: float = 0.65
    ensemble_weight_iforest: float = 0.5
    ensemble_weight_autoencoder: float = 0.5

    # Forecasting
    forecast_horizon: int = 24
    n_lags: int = 12

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse CORS origins from comma-separated string."""
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def model_path(self) -> str:
        """Get absolute model directory path."""
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        return os.path.join(base_dir, self.model_dir)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()
