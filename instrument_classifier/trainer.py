"""Entrenamiento del clasificador de instrumentos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .constants import DEFAULT_NSYNTH_DIR, INSTRUMENT_FAMILIES, INSTRUMENT_FAMILIES_DISPLAY
from .nsynth_loader import (
    build_feature_dataset,
    count_nsynth_samples,
    split_available,
)


@dataclass
class TrainingResult:
    accuracy: float
    report: str
    n_train: int
    n_test: int
    model_path: Path


def _build_pipeline(model_type: str = "random_forest") -> Pipeline:
    if model_type == "svm":
        classifier = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
        )
    else:
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier),
    ])


def train_model(
    data_dir: str | Path = DEFAULT_NSYNTH_DIR,
    output_dir: str | Path = "models",
    model_type: str = "random_forest",
    max_train_samples: int | None = None,
    max_valid_samples: int | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> TrainingResult:
    """
    Entrena un clasificador con datos de NSynth y guarda el modelo.

    Por defecto usa todas las muestras disponibles del split train.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_samples = count_nsynth_samples(data_dir, split="train")
    if total_samples == 0:
        raise RuntimeError(f"No hay muestras de entrenamiento en {data_dir}")

    using = max_train_samples if max_train_samples is not None else total_samples
    print(f"Cargando datos de entrenamiento desde NSynth ({using} de {total_samples} muestras)...")

    X_train_full, y_train_full, _ = build_feature_dataset(
        data_dir, split="train", max_samples=max_train_samples, seed=seed
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_train_full,
        y_train_full,
        test_size=test_size,
        random_state=seed,
        stratify=y_train_full,
    )

    X_valid, y_valid = None, None
    if split_available(data_dir, "valid") and max_valid_samples != 0:
        try:
            X_valid, y_valid, _ = build_feature_dataset(
                data_dir,
                split="valid",
                max_samples=max_valid_samples,
                seed=seed,
            )
        except RuntimeError:
            pass

    print(f"Entrenando modelo ({model_type}) con {len(X_train)} muestras...")
    pipeline = _build_pipeline(model_type)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    target_names = [
        f"{INSTRUMENT_FAMILIES[i]} ({INSTRUMENT_FAMILIES_DISPLAY[INSTRUMENT_FAMILIES[i]]})"
        for i in range(len(INSTRUMENT_FAMILIES))
    ]
    report = classification_report(
        y_test, y_pred, target_names=target_names, zero_division=0
    )

    if X_valid is not None and y_valid is not None:
        y_valid_pred = pipeline.predict(X_valid)
        valid_acc = accuracy_score(y_valid, y_valid_pred)
        report += f"\n\nPrecision en split 'valid' de NSynth: {valid_acc:.2%}"

    model_path = output_dir / "instrument_classifier.joblib"

    joblib.dump(
        {
            "pipeline": pipeline,
            "model_type": model_type,
            "families": INSTRUMENT_FAMILIES,
            "data_dir": str(data_dir),
        },
        model_path,
    )

    print(f"\nPrecision en test: {accuracy:.2%}")
    print(report)
    print(f"Modelo guardado en: {model_path}")

    return TrainingResult(
        accuracy=accuracy,
        report=report,
        n_train=len(X_train),
        n_test=len(X_test),
        model_path=model_path,
    )
