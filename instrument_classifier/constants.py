"""Constantes del dataset NSynth y familias de instrumentos."""

from pathlib import Path

NSYNTH_SAMPLE_RATE = 16000
NSYNTH_DURATION_SEC = 4.0

# Parámetros STFT para extracción de características (librosa)
STFT_N_FFT = 2048
STFT_HOP_LENGTH = 512
STFT_WIN_LENGTH = 2048
STFT_WINDOW = "hann"
STFT_CENTER = True

# Ruta por defecto al dataset NSynth descargado
DEFAULT_NSYNTH_DIR = Path(r"C:\Users\joser\nsynth")

# Familias de instrumentos NSynth (11 clases, orden oficial del dataset)
INSTRUMENT_FAMILIES = [
    "bass",
    "brass",
    "flute",
    "guitar",
    "keyboard",
    "mallet",
    "organ",
    "reed",
    "string",
    "synth_lead",
    "vocal",
]

INSTRUMENT_FAMILIES_DISPLAY = {
    "bass": "Bajo",
    "brass": "Metales / Viento metal",
    "flute": "Flauta",
    "guitar": "Guitarra",
    "keyboard": "Teclado",
    "mallet": "Percusión melódica (mallet)",
    "organ": "Órgano",
    "reed": "Viento de caña (reed)",
    "string": "Cuerda (arco)",
    "synth_lead": "Sintetizador lead",
    "vocal": "Voz",
}

# Mapeo inverso: nombre legible -> índice
FAMILY_TO_INDEX = {name: i for i, name in enumerate(INSTRUMENT_FAMILIES)}

# Nombres de columnas de características extraídas
FEATURE_NAMES = (
    [f"mfcc_{i}_mean" for i in range(13)]
    + [f"mfcc_{i}_std" for i in range(13)]
    + [
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "spectral_bandwidth_mean",
        "spectral_bandwidth_std",
        "spectral_rolloff_mean",
        "spectral_rolloff_std",
        "spectral_flatness_mean",
        "spectral_flatness_std",
        "zero_crossing_rate_mean",
        "zero_crossing_rate_std",
        "rms_mean",
        "rms_std",
    ]
    + [f"chroma_{i}" for i in range(12)]
    + [f"spectral_contrast_{i}" for i in range(7)]
)
