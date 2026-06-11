#!/usr/bin/env python3
"""
Clasificador de instrumentos musicales basado en NSynth.

Uso:
  python main.py train
  python main.py classify --audio <archivo.wav>
  python main.py analyze --audio <archivo.wav> --plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from instrument_classifier.classifier import InstrumentClassifier, format_analysis_report
from instrument_classifier.constants import DEFAULT_NSYNTH_DIR, NSYNTH_SAMPLE_RATE
from instrument_classifier.features import compute_mel_spectrogram, load_audio
from instrument_classifier.nsynth_loader import count_nsynth_samples, resolve_split_paths, split_available
from instrument_classifier.trainer import train_model


def cmd_train(args: argparse.Namespace) -> None:
    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_type=args.model,
        max_train_samples=args.max_samples,
        max_valid_samples=args.max_valid,
    )


def cmd_classify(args: argparse.Namespace) -> None:
    classifier = InstrumentClassifier.from_default(args.model_dir)
    result = classifier.classify_file(args.audio)
    print(format_analysis_report(result))


def cmd_analyze(args: argparse.Namespace) -> None:
    classifier = InstrumentClassifier.from_default(args.model_dir)
    result = classifier.classify_file(args.audio)
    print(format_analysis_report(result))

    if args.plot:
        y, sr = load_audio(args.audio, sr=NSYNTH_SAMPLE_RATE)
        mel = compute_mel_spectrogram(y, sr=sr)

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        times = np.linspace(0, len(y) / sr, len(y))
        axes[0].plot(times, y, color="#2196F3", linewidth=0.5)
        axes[0].set_title("Forma de onda")
        axes[0].set_xlabel("Tiempo (s)")
        axes[0].set_ylabel("Amplitud")
        axes[0].grid(True, alpha=0.3)

        img = axes[1].imshow(
            mel,
            aspect="auto",
            origin="lower",
            cmap="magma",
            extent=[0, len(y) / sr, 0, sr / 2],
        )
        axes[1].set_title(f"Espectrograma Mel - {result.predicted_family_display}")
        axes[1].set_xlabel("Tiempo (s)")
        axes[1].set_ylabel("Frecuencia (Hz)")
        plt.colorbar(img, ax=axes[1], label="dB")

        plt.tight_layout()
        out_path = Path(args.output_plot) if args.output_plot else Path("analisis_espectro.png")
        plt.savefig(out_path, dpi=150)
        print(f"\nEspectrograma guardado en: {out_path}")
        plt.close()


def cmd_info(args: argparse.Namespace) -> None:
    from instrument_classifier.constants import INSTRUMENT_FAMILIES, INSTRUMENT_FAMILIES_DISPLAY

    data_dir = Path(args.data_dir)

    print("Familias de instrumentos NSynth (11 clases):")
    print("-" * 50)
    for i, family in enumerate(INSTRUMENT_FAMILIES):
        print(f"  {i:2d}. {family:<15} -> {INSTRUMENT_FAMILIES_DISPLAY[family]}")
    print()
    print(f"Directorio del dataset: {data_dir}")
    print()

    for split in ("train", "valid", "test"):
        if split_available(data_dir, split):
            paths = resolve_split_paths(data_dir, split)
            count = count_nsynth_samples(data_dir, split=split)
            print(f"  [{split}]")
            print(f"    JSON : {paths.json_file}")
            print(f"    Audio: {paths.audio_dir}")
            print(f"    Muestras disponibles: {count}")
        else:
            print(f"  [{split}] no disponible")

    print()
    print("Dataset: https://magenta.tensorflow.org/datasets/nsynth")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clasificador de instrumentos musicales con analisis matematico (NSynth)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Entrenar modelo con dataset NSynth")
    p_train.add_argument(
        "--data-dir",
        default=str(DEFAULT_NSYNTH_DIR),
        help=f"Directorio raiz de NSynth (por defecto: {DEFAULT_NSYNTH_DIR})",
    )
    p_train.add_argument("--output-dir", default="models", help="Directorio de salida del modelo")
    p_train.add_argument(
        "--model", choices=["random_forest", "svm"], default="random_forest",
        help="Algoritmo de clasificacion",
    )
    p_train.add_argument(
        "--max-samples", type=int, default=None,
        help="Limite de muestras de entrenamiento (por defecto: todas)",
    )
    p_train.add_argument(
        "--max-valid", type=int, default=None,
        help="Limite de muestras de validacion (por defecto: todas si existe valid)",
    )
    p_train.set_defaults(func=cmd_train)

    p_classify = subparsers.add_parser("classify", help="Clasificar un archivo de audio")
    p_classify.add_argument("--audio", required=True, help="Ruta al archivo de audio (.wav, .mp3, ...)")
    p_classify.add_argument("--model-dir", default="models", help="Directorio del modelo entrenado")
    p_classify.set_defaults(func=cmd_classify)

    p_analyze = subparsers.add_parser(
        "analyze", help="Analisis completo con informe y espectrograma",
    )
    p_analyze.add_argument("--audio", required=True, help="Ruta al archivo de audio")
    p_analyze.add_argument("--model-dir", default="models", help="Directorio del modelo entrenado")
    p_analyze.add_argument("--plot", action="store_true", help="Generar grafico del espectrograma Mel")
    p_analyze.add_argument("--output-plot", default=None, help="Ruta de salida del grafico")
    p_analyze.set_defaults(func=cmd_analyze)

    p_info = subparsers.add_parser("info", help="Informacion sobre el dataset y familias NSynth")
    p_info.add_argument(
        "--data-dir",
        default=str(DEFAULT_NSYNTH_DIR),
        help=f"Directorio raiz de NSynth (por defecto: {DEFAULT_NSYNTH_DIR})",
    )
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args()
    try:
        args.func(args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
