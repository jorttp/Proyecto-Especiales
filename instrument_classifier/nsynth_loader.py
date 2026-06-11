"""Carga de muestras del dataset NSynth (archivos locales JSON + WAV)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from .constants import DEFAULT_NSYNTH_DIR, FAMILY_TO_INDEX, NSYNTH_SAMPLE_RATE
from .features import extract_features, load_audio


@dataclass
class NsynthSample:
    note_id: str
    audio_path: Path
    family: str
    family_index: int
    pitch: int
    velocity: int
    instrument: str
    source: str


@dataclass
class SplitPaths:
    json_file: Path
    audio_dir: Path
    split_dir: Path


def _normalize_family(family_str: str) -> str:
    """Normaliza el nombre de familia al formato estándar de NSynth."""
    key = family_str.strip().lower().replace(" ", "_").replace("-", "_")
    if key in FAMILY_TO_INDEX:
        return key
    aliases = {
        "synthlead": "synth_lead",
        "synth_pad": "synth_lead",
    }
    return aliases.get(key, key)


def resolve_split_paths(data_dir: str | Path, split: str) -> SplitPaths:
    """
    Resuelve las rutas al JSON y al directorio de audio de un split de NSynth.

    Soporta estas estructuras:

    Directorio raíz (recomendado):
        C:/Users/joser/nsynth/
          nsynth-train/
            examples.json
            audio/<note_id>.wav

    Directorio de split directo:
        C:/Users/joser/nsynth/nsynth-train/
          examples.json
          audio/<note_id>.wav

    Formato alternativo con JSON en la raíz:
        C:/Users/joser/nsynth/
          nsynth-train.json
          nsynth-train/audio/<note_id>.wav
    """
    data_dir = Path(data_dir)
    split_name = f"nsynth-{split}"

    if data_dir.name == split_name:
        split_dir = data_dir
        parent_dir = data_dir.parent
    else:
        split_dir = data_dir / split_name
        parent_dir = data_dir

    json_candidates = [
        parent_dir / f"{split_name}.json",
        split_dir / "examples.json",
        split_dir / f"{split_name}.json",
    ]
    json_file = next((path for path in json_candidates if path.exists()), None)

    audio_candidates = [
        split_dir / "audio",
        data_dir / "audio",
    ]
    audio_dir = next((path for path in audio_candidates if path.is_dir()), None)

    if json_file is None or audio_dir is None:
        raise FileNotFoundError(
            f"No se encontró el split '{split}' en {data_dir}.\n"
            f"  JSON buscado en: {[str(p) for p in json_candidates]}\n"
            f"  Audio buscado en: {[str(p) for p in audio_candidates]}"
        )

    return SplitPaths(json_file=json_file, audio_dir=audio_dir, split_dir=split_dir)


def split_available(data_dir: str | Path, split: str) -> bool:
    """Indica si un split de NSynth está disponible en el directorio dado."""
    try:
        resolve_split_paths(data_dir, split)
        return True
    except FileNotFoundError:
        return False


def load_nsynth_metadata(json_path: str | Path) -> dict:
    """Carga el archivo JSON de metadatos de NSynth."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def count_nsynth_samples(data_dir: str | Path, split: str = "train") -> int:
    """Cuenta las muestras disponibles sin cargarlas todas en memoria."""
    return len(_collect_nsynth_samples(data_dir, split))


def _collect_nsynth_samples(data_dir: str | Path, split: str) -> list[NsynthSample]:
    paths = resolve_split_paths(data_dir, split)
    print(f"Cargando metadatos: {paths.json_file}")
    metadata = load_nsynth_metadata(paths.json_file)
    samples: list[NsynthSample] = []

    for note_id, info in metadata.items():
        family = _normalize_family(info.get("instrument_family_str", ""))
        if family not in FAMILY_TO_INDEX:
            continue

        samples.append(
            NsynthSample(
                note_id=note_id,
                audio_path=paths.audio_dir / f"{note_id}.wav",
                family=family,
                family_index=FAMILY_TO_INDEX[family],
                pitch=int(info.get("pitch", 0)),
                velocity=int(info.get("velocity", 0)),
                instrument=info.get("instrument_str", ""),
                source=info.get("instrument_source_str", ""),
            )
        )

    return samples


def iter_nsynth_samples(
    data_dir: str | Path = DEFAULT_NSYNTH_DIR,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
) -> list[NsynthSample]:
    """Recorre el directorio de NSynth y devuelve muestras con metadatos."""
    samples = _collect_nsynth_samples(data_dir, split)

    if max_samples is not None and len(samples) > max_samples:
        rng = random.Random(seed)
        samples = rng.sample(samples, max_samples)

    return samples


def _feature_cache_path(
    cache_dir: str | Path,
    split: str,
    max_samples: int | None,
    seed: int,
) -> Path:
    tag = "all" if max_samples is None else str(max_samples)
    return Path(cache_dir) / f"features_{split}_{tag}_s{seed}.npz"


def _extract_one_sample(sample: NsynthSample) -> tuple[np.ndarray, int, str] | None:
    try:
        y, _ = load_audio(str(sample.audio_path), sr=NSYNTH_SAMPLE_RATE)
        feat = extract_features(y, sr=NSYNTH_SAMPLE_RATE)
        return feat, sample.family_index, sample.note_id
    except Exception:
        return None


def build_feature_dataset(
    data_dir: str | Path = DEFAULT_NSYNTH_DIR,
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
    show_progress: bool = True,
    cache_dir: str | Path = "models",
    use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Construye matrices X (características) e y (etiquetas) desde NSynth.

    Returns:
        X: array (n_samples, n_features)
        y: array (n_samples,) con índices de familia
        note_ids: lista de IDs de nota procesados
    """
    cache_path = _feature_cache_path(cache_dir, split, max_samples, seed)
    if use_cache and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return data["X"], data["y"], list(data["note_ids"])

    samples = iter_nsynth_samples(
        data_dir, split=split, max_samples=max_samples, seed=seed
    )

    if not samples:
        raise RuntimeError(
            f"No se encontraron muestras válidas en {data_dir} para el split '{split}'."
        )

    n_jobs = max(1, (os.cpu_count() or 4) - 1)
    chunk_size = 4000
    print(f"Extrayendo caracteristicas ({split}): {len(samples)} muestras, {n_jobs} workers")

    features_list: list[np.ndarray] = []
    labels: list[int] = []
    note_ids: list[str] = []

    chunks = range(0, len(samples), chunk_size)
    iterator = tqdm(chunks, desc=f"Extrayendo ({split})", disable=not show_progress)

    for start in iterator:
        chunk = samples[start : start + chunk_size]
        chunk_results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_extract_one_sample)(sample) for sample in chunk
        )
        for result in chunk_results:
            if result is None:
                continue
            feat, label, note_id = result
            features_list.append(feat)
            labels.append(label)
            note_ids.append(note_id)

    if not features_list:
        raise RuntimeError("No se pudieron extraer características de ninguna muestra.")

    X = np.vstack(features_list)
    y_arr = np.array(labels, dtype=np.int64)

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y_arr, note_ids=np.array(note_ids, dtype=object))
        print(f"Caracteristicas guardadas en cache: {cache_path}")

    return X, y_arr, note_ids
