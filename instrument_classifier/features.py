"""Extracción matemática de características de audio."""

from __future__ import annotations

import numpy as np
import librosa

from .constants import (
    FEATURE_NAMES,
    NSYNTH_SAMPLE_RATE,
    STFT_CENTER,
    STFT_HOP_LENGTH,
    STFT_N_FFT,
    STFT_WINDOW,
    STFT_WIN_LENGTH,
)

# Parámetros compartidos por todas las funciones basadas en STFT
STFT_KWARGS = {
    "n_fft": STFT_N_FFT,
    "hop_length": STFT_HOP_LENGTH,
    "win_length": STFT_WIN_LENGTH,
    "window": STFT_WINDOW,
    "center": STFT_CENTER,
}


def load_audio(path: str, sr: int = NSYNTH_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Carga y normaliza un archivo de audio a la frecuencia de muestreo de NSynth."""
    y, loaded_sr = librosa.load(path, sr=sr, mono=True)
    return y, loaded_sr


def _stats(x: np.ndarray) -> tuple[float, float]:
    return float(np.mean(x)), float(np.std(x))


def extract_features(
    y: np.ndarray,
    sr: int = NSYNTH_SAMPLE_RATE,
) -> np.ndarray:
    """
    Extrae un vector de características numéricas a partir de una señal de audio.

    Las características espectrales usan STFT con ventana Hann (ver STFT_KWARGS).
    ZCR y RMS operan directamente sobre la señal temporal.
    """
    if len(y) == 0:
        raise ValueError("La señal de audio está vacía.")

    features: list[float] = []

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, **STFT_KWARGS)
    for row in mfcc:
        m, s = _stats(row)
        features.extend([m, s])

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, **STFT_KWARGS)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, **STFT_KWARGS)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, **STFT_KWARGS)[0]
    flatness = librosa.feature.spectral_flatness(y=y, **STFT_KWARGS)[0]

    for arr in (centroid, bandwidth, rolloff, flatness):
        features.extend(_stats(arr))

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    features.extend(_stats(zcr))
    features.extend(_stats(rms))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr, **STFT_KWARGS)
    features.extend(float(np.mean(row)) for row in chroma)

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, **STFT_KWARGS)
    features.extend(float(np.mean(row)) for row in contrast)

    return np.array(features, dtype=np.float64)


def extract_features_from_file(path: str, sr: int = NSYNTH_SAMPLE_RATE) -> np.ndarray:
    """Carga un archivo y extrae sus características."""
    y, _ = load_audio(path, sr=sr)
    return extract_features(y, sr=sr)


def features_to_dict(vector: np.ndarray) -> dict[str, float]:
    """Convierte el vector de características en un diccionario legible."""
    if len(vector) != len(FEATURE_NAMES):
        raise ValueError(
            f"Se esperaban {len(FEATURE_NAMES)} características, se recibieron {len(vector)}."
        )
    return dict(zip(FEATURE_NAMES, vector.tolist()))


def compute_mel_spectrogram(
    y: np.ndarray,
    sr: int = NSYNTH_SAMPLE_RATE,
    n_mels: int = 128,
) -> np.ndarray:
    """Calcula el espectrograma Mel (útil para visualización)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, **STFT_KWARGS)
    return librosa.power_to_db(mel, ref=np.max)
