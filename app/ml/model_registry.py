"""
NeuralShield AI - Model Registry
Simple model versioning system for tracking and managing ML model versions.
"""

import os
import json
import shutil
from datetime import datetime


class ModelRegistry:
    """
    Manages model versions, metrics tracking, and model lifecycle.
    Stores versioned models in a structured directory layout.
    """

    def __init__(self, base_dir: str = "models"):
        self.base_dir = base_dir
        self.registry_file = os.path.join(base_dir, "registry.json")
        self._ensure_directory()

    def _ensure_directory(self):
        """Ensure the model directory exists."""
        os.makedirs(self.base_dir, exist_ok=True)
        if not os.path.exists(self.registry_file):
            self._save_registry({
                "models": {},
                "active_version": None,
                "created_at": datetime.utcnow().isoformat(),
            })

    def _load_registry(self) -> dict:
        """Load the registry file."""
        with open(self.registry_file) as f:
            return json.load(f)

    def _save_registry(self, data: dict):
        """Save the registry file."""
        with open(self.registry_file, "w") as f:
            json.dump(data, f, indent=2)

    def register_model(
        self,
        version: str,
        model_type: str,
        metrics: dict,
        description: str = "",
    ) -> str:
        """
        Register a new model version.

        Args:
            version: Version string (e.g., 'v1.0.0')
            model_type: Type of model ('anomaly_detector' or 'forecaster')
            metrics: Training metrics dictionary
            description: Optional description

        Returns:
            Path to the model version directory
        """
        registry = self._load_registry()

        version_dir = os.path.join(self.base_dir, version)
        os.makedirs(version_dir, exist_ok=True)

        model_info = {
            "version": version,
            "model_type": model_type,
            "metrics": metrics,
            "description": description,
            "registered_at": datetime.utcnow().isoformat(),
            "status": "active",
        }

        registry["models"][version] = model_info
        registry["active_version"] = version
        self._save_registry(registry)

        return version_dir

    def get_active_version(self) -> str:
        """Get the currently active model version."""
        registry = self._load_registry()
        return registry.get("active_version")

    def get_model_info(self, version: str = None) -> dict:
        """Get information about a specific model version."""
        registry = self._load_registry()
        if version is None:
            version = registry.get("active_version")
        return registry["models"].get(version, {})

    def get_model_path(self, version: str = None) -> str:
        """Get the directory path for a model version."""
        if version is None:
            version = self.get_active_version()
        if version is None:
            return None
        return os.path.join(self.base_dir, version)

    def list_versions(self) -> list:
        """List all registered model versions."""
        registry = self._load_registry()
        return list(registry["models"].keys())

    def get_health_report(self) -> dict:
        """Generate a model health report."""
        registry = self._load_registry()
        active = registry.get("active_version")

        if not active or active not in registry["models"]:
            return {
                "status": "no_model",
                "message": "No active model found",
            }

        model_info = registry["models"][active]
        return {
            "status": "healthy",
            "active_version": active,
            "model_type": model_info.get("model_type"),
            "metrics": model_info.get("metrics", {}),
            "registered_at": model_info.get("registered_at"),
            "total_versions": len(registry["models"]),
            "all_versions": list(registry["models"].keys()),
        }
