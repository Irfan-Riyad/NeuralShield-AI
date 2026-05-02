"""
NeuralShield AI - Anomaly Detector
Ensemble anomaly detection using Isolation Forest + LSTM Autoencoder.
"""

import numpy as np
import joblib
import os
import json
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class LSTMAutoencoder:
    """
    Lightweight Autoencoder for sequence anomaly detection.
    Uses reconstruction error as anomaly score.
    Falls back to statistical method if TensorFlow is unavailable.
    """

    def __init__(self, sequence_length: int = 10, encoding_dim: int = 4):
        self.sequence_length = sequence_length
        self.encoding_dim = encoding_dim
        self.model = None
        self.threshold = None
        self.scaler = StandardScaler()
        self._use_tf = False

        try:
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            self._use_tf = True
        except ImportError:
            self._use_tf = False

    def _build_model(self):
        """Build the LSTM Autoencoder model."""
        if not self._use_tf:
            return None

        import tensorflow as tf
        from tensorflow import keras

        model = keras.Sequential([
            keras.layers.Input(shape=(self.sequence_length, 1)),
            keras.layers.LSTM(
                32, activation="relu", return_sequences=True
            ),
            keras.layers.LSTM(
                self.encoding_dim, activation="relu",
                return_sequences=False
            ),
            keras.layers.RepeatVector(self.sequence_length),
            keras.layers.LSTM(
                self.encoding_dim, activation="relu",
                return_sequences=True
            ),
            keras.layers.LSTM(
                32, activation="relu", return_sequences=True
            ),
            keras.layers.TimeDistributed(keras.layers.Dense(1)),
        ])
        model.compile(optimizer="adam", loss="mse")
        return model

    def train(self, sequences: np.ndarray, epochs: int = 20):
        """
        Train the autoencoder on normal sequences.
        Sets the reconstruction error threshold at 95th percentile.
        """
        if self._use_tf and len(sequences) > 0:
            self.model = self._build_model()
            self.model.fit(
                sequences, sequences,
                epochs=epochs, batch_size=32,
                validation_split=0.1,
                verbose=0,
            )
            # Calculate threshold from reconstruction errors
            reconstructions = self.model.predict(sequences, verbose=0)
            mse = np.mean(np.power(sequences - reconstructions, 2), axis=(1, 2))
            self.threshold = np.percentile(mse, 95)
        else:
            # Fallback: fit scaler on flattened sequences
            flat = sequences.reshape(len(sequences), -1)
            self.scaler.fit(flat)
            scaled = self.scaler.transform(flat)
            norms = np.linalg.norm(scaled, axis=1)
            self.threshold = np.percentile(norms, 95)

    def get_anomaly_scores(self, sequences: np.ndarray) -> np.ndarray:
        """Get reconstruction-error-based anomaly scores (0 to 1)."""
        if self._use_tf and self.model is not None:
            reconstructions = self.model.predict(sequences, verbose=0)
            mse = np.mean(np.power(sequences - reconstructions, 2), axis=(1, 2))
            # Normalize to 0-1 range using threshold
            scores = np.clip(mse / (self.threshold * 2 + 1e-8), 0, 1)
        else:
            flat = sequences.reshape(len(sequences), -1)
            scaled = self.scaler.transform(flat)
            norms = np.linalg.norm(scaled, axis=1)
            scores = np.clip(norms / (self.threshold * 2 + 1e-8), 0, 1)
        return scores


class EnsembleAnomalyDetector:
    """
    Production-grade anomaly detector combining:
    1. Isolation Forest — tree-based anomaly scoring
    2. LSTM Autoencoder — reconstruction error detection

    The ensemble score is a weighted average of both models.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        weight_iforest: float = 0.5,
        weight_autoencoder: float = 0.5,
        sequence_length: int = 10,
        threshold: float = 0.65,
    ):
        self.contamination = contamination
        self.weight_iforest = weight_iforest
        self.weight_autoencoder = weight_autoencoder
        self.sequence_length = sequence_length
        self.threshold = threshold

        # Models
        self.iforest = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
        self.autoencoder = LSTMAutoencoder(
            sequence_length=sequence_length
        )
        self.scaler = StandardScaler()

        # Metadata
        self.is_trained = False
        self.training_date = None
        self.training_samples = 0
        self.metrics = {}

    def train(self, features: np.ndarray, raw_values: np.ndarray):
        """
        Train both models on feature-engineered data.

        Args:
            features: Preprocessed feature matrix (n_samples, n_features)
            raw_values: Raw time-series values for autoencoder sequences
        """
        # Train Isolation Forest
        self.scaler.fit(features)
        scaled_features = self.scaler.transform(features)
        self.iforest.fit(scaled_features)

        # Prepare sequences for autoencoder
        sequences = self._prepare_sequences(raw_values)
        if len(sequences) > 10:
            self.autoencoder.train(sequences, epochs=20)

        # Record metadata
        self.is_trained = True
        self.training_date = datetime.utcnow().isoformat()
        self.training_samples = len(features)

        # Calculate training metrics
        iforest_scores = self._get_iforest_scores(scaled_features)
        self.metrics = {
            "training_samples": int(self.training_samples),
            "contamination": self.contamination,
            "threshold": self.threshold,
            "mean_anomaly_score": float(np.mean(iforest_scores)),
            "std_anomaly_score": float(np.std(iforest_scores)),
            "training_date": self.training_date,
        }

    def predict(self, features: np.ndarray, raw_values: np.ndarray = None):
        """
        Predict anomalies on new data.

        Returns:
            dict with keys: anomaly_scores, is_anomaly, confidence, details
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        scaled_features = self.scaler.transform(features)

        # Isolation Forest scores
        iforest_scores = self._get_iforest_scores(scaled_features)

        # Autoencoder scores
        if raw_values is not None and len(raw_values) >= self.sequence_length:
            sequences = self._prepare_sequences(raw_values)
            if len(sequences) > 0:
                ae_scores = self.autoencoder.get_anomaly_scores(sequences)
                # Pad to match iforest scores length
                pad_size = len(iforest_scores) - len(ae_scores)
                if pad_size > 0:
                    ae_scores = np.concatenate([
                        np.zeros(pad_size), ae_scores
                    ])
                elif pad_size < 0:
                    ae_scores = ae_scores[-len(iforest_scores):]
            else:
                ae_scores = np.zeros_like(iforest_scores)
        else:
            ae_scores = np.zeros_like(iforest_scores)

        # Ensemble score (weighted average)
        ensemble_scores = (
            self.weight_iforest * iforest_scores
            + self.weight_autoencoder * ae_scores
        )
        ensemble_scores = np.clip(ensemble_scores, 0, 1)

        # Binary classification
        is_anomaly = ensemble_scores > self.threshold

        # Confidence (distance from threshold)
        confidence = np.abs(ensemble_scores - self.threshold)
        confidence = np.clip(confidence / self.threshold, 0, 1)

        return {
            "anomaly_scores": ensemble_scores.tolist(),
            "is_anomaly": is_anomaly.tolist(),
            "confidence": confidence.tolist(),
            "details": {
                "iforest_scores": iforest_scores.tolist(),
                "autoencoder_scores": ae_scores.tolist(),
                "threshold": self.threshold,
                "model_weights": {
                    "isolation_forest": self.weight_iforest,
                    "autoencoder": self.weight_autoencoder,
                },
            },
        }

    def predict_single(self, features: np.ndarray) -> dict:
        """Predict anomaly for a single feature vector."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        scaled = self.scaler.transform(features.reshape(1, -1))
        score = self._get_iforest_scores(scaled)[0]
        is_anomaly = score > self.threshold
        confidence = min(abs(score - self.threshold) / self.threshold, 1.0)

        return {
            "anomaly_score": float(score),
            "is_anomaly": bool(is_anomaly),
            "confidence": float(confidence),
            "severity": self._get_severity(score),
        }

    def _get_iforest_scores(self, scaled_features: np.ndarray) -> np.ndarray:
        """Get normalized anomaly scores from Isolation Forest (0 to 1)."""
        # decision_function returns negative scores for anomalies
        raw_scores = -self.iforest.decision_function(scaled_features)
        # Normalize to 0-1 range
        min_score = raw_scores.min()
        max_score = raw_scores.max()
        if max_score - min_score > 0:
            normalized = (raw_scores - min_score) / (max_score - min_score)
        else:
            normalized = np.zeros_like(raw_scores)
        return normalized

    def _prepare_sequences(self, values: np.ndarray) -> np.ndarray:
        """Prepare sequences for the autoencoder."""
        sequences = []
        for i in range(len(values) - self.sequence_length):
            sequences.append(values[i: i + self.sequence_length])
        if not sequences:
            return np.array([]).reshape(0, self.sequence_length, 1)
        return np.array(sequences).reshape(-1, self.sequence_length, 1)

    @staticmethod
    def _get_severity(score: float) -> str:
        """Classify anomaly severity based on score."""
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

    def save(self, directory: str):
        """Save all model components to directory."""
        os.makedirs(directory, exist_ok=True)

        joblib.dump(self.iforest, os.path.join(directory, "iforest.joblib"))
        joblib.dump(self.scaler, os.path.join(directory, "scaler.joblib"))

        # Save autoencoder
        if self.autoencoder._use_tf and self.autoencoder.model is not None:
            self.autoencoder.model.save(
                os.path.join(directory, "autoencoder.keras")
            )
        joblib.dump(
            {
                "threshold": self.autoencoder.threshold,
                "scaler": self.autoencoder.scaler,
                "sequence_length": self.autoencoder.sequence_length,
                "use_tf": self.autoencoder._use_tf,
            },
            os.path.join(directory, "autoencoder_meta.joblib"),
        )

        # Save metadata
        meta = {
            "contamination": self.contamination,
            "weight_iforest": self.weight_iforest,
            "weight_autoencoder": self.weight_autoencoder,
            "sequence_length": self.sequence_length,
            "threshold": self.threshold,
            "is_trained": self.is_trained,
            "training_date": self.training_date,
            "training_samples": self.training_samples,
            "metrics": self.metrics,
        }
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "EnsembleAnomalyDetector":
        """Load model from directory."""
        with open(os.path.join(directory, "metadata.json")) as f:
            meta = json.load(f)

        detector = cls(
            contamination=meta["contamination"],
            weight_iforest=meta["weight_iforest"],
            weight_autoencoder=meta["weight_autoencoder"],
            sequence_length=meta["sequence_length"],
            threshold=meta["threshold"],
        )

        detector.iforest = joblib.load(
            os.path.join(directory, "iforest.joblib")
        )
        detector.scaler = joblib.load(
            os.path.join(directory, "scaler.joblib")
        )

        # Load autoencoder metadata
        ae_meta = joblib.load(
            os.path.join(directory, "autoencoder_meta.joblib")
        )
        detector.autoencoder.threshold = ae_meta["threshold"]
        detector.autoencoder.scaler = ae_meta["scaler"]
        detector.autoencoder.sequence_length = ae_meta["sequence_length"]

        # Try loading TF model
        ae_path = os.path.join(directory, "autoencoder.keras")
        if os.path.exists(ae_path) and ae_meta.get("use_tf", False):
            try:
                import tensorflow as tf
                tf.get_logger().setLevel("ERROR")
                detector.autoencoder.model = tf.keras.models.load_model(
                    ae_path
                )
                detector.autoencoder._use_tf = True
            except (ImportError, Exception):
                detector.autoencoder._use_tf = False

        detector.is_trained = meta["is_trained"]
        detector.training_date = meta["training_date"]
        detector.training_samples = meta["training_samples"]
        detector.metrics = meta["metrics"]

        return detector
