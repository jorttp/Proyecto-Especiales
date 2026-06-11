"""Clasificación de instrumentos musicales."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from .constants import (
    INSTRUMENT_FAMILIES_DISPLAY,
    NSYNTH_SAMPLE_RATE,
)
from .features import extract_features, extract_features_from_file, features_to_dict


@dataclass
class ClassificationResult:
    predicted_family: str
    predicted_family_display: str
    confidence: float
    top_predictions: list[tuple[str, str, float]]
    feature_vector: np.ndarray
    feature_summary: dict[str, float]


class InstrumentClassifier:
    """Clasificador de familias de instrumentos entrenado con NSynth."""

    def __init__(self, model_path: str | Path):
        data = joblib.load(model_path)
        self.pipeline = data["pipeline"]
        self.families: list[str] = data["families"]
        self.model_type: str = data.get("model_type", "unknown")
        self.model_path = Path(model_path)

    @classmethod
    def from_default(cls, models_dir: str | Path = "models") -> "InstrumentClassifier":
        path = Path(models_dir) / "instrument_classifier.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {path}. "
                "Primero entrena con: python main.py train"
            )
        return cls(path)

    def classify_array(
        self,
        y: np.ndarray,
        sr: int = NSYNTH_SAMPLE_RATE,
    ) -> ClassificationResult:
        """Clasifica una señal de audio en memoria."""
        features = extract_features(y, sr=sr)
        return self._classify_features(features)

    def classify_file(self, audio_path: str | Path) -> ClassificationResult:
        """Clasifica un archivo de audio."""
        features = extract_features_from_file(str(audio_path))
        return self._classify_features(features)

    def _classify_features(self, features: np.ndarray) -> ClassificationResult:
        proba = self.pipeline.predict_proba(features.reshape(1, -1))[0]
        pred_idx = int(np.argmax(proba))
        predicted_family = self.families[pred_idx]

        top_indices = np.argsort(proba)[::-1][:5]
        top_predictions = [
            (
                self.families[i],
                INSTRUMENT_FAMILIES_DISPLAY.get(self.families[i], self.families[i]),
                float(proba[i]),
            )
            for i in top_indices
        ]

        feat_dict = features_to_dict(features)
        summary_keys = [
            "spectral_centroid_mean",
            "spectral_bandwidth_mean",
            "spectral_rolloff_mean",
            "spectral_flatness_mean",
            "zero_crossing_rate_mean",
            "rms_mean",
        ] + [f"mfcc_{i}_mean" for i in range(5)]
        feature_summary = {k: feat_dict[k] for k in summary_keys if k in feat_dict}

        return ClassificationResult(
            predicted_family=predicted_family,
            predicted_family_display=INSTRUMENT_FAMILIES_DISPLAY.get(
                predicted_family, predicted_family
            ),
            confidence=float(proba[pred_idx]),
            top_predictions=top_predictions,
            feature_vector=features,
            feature_summary=feature_summary,
        )


def format_analysis_report(result: ClassificationResult) -> str:
    """Genera un informe legible del análisis."""
    lines = [
        "=" * 60,
        "  ANÁLISIS DE INSTRUMENTO MUSICAL",
        "=" * 60,
        "",
        f"  Instrumento detectado : {result.predicted_family_display}",
        f"  Familia (NSynth)      : {result.predicted_family}",
        f"  Confianza             : {result.confidence:.1%}",
        "",
        "-" * 60,
        "  Top 5 predicciones:",
    ]

    for i, (family, display, prob) in enumerate(result.top_predictions, 1):
        bar = "#" * int(prob * 30)
        lines.append(f"    {i}. {display:<30} {prob:6.1%} {bar}")

    lines.extend([
        "",
        "-" * 60,
        "  Características espectrales extraídas:",
        "",
    ])

    for name, value in result.feature_summary.items():
        lines.append(f"    {name:<30} {value:>12.4f}")

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)
