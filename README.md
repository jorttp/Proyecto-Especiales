# Clasificador de Instrumentos Musicales (NSynth)

Programa que analiza el audio de una nota musical, extrae características matemáticas del espectro y clasifica el instrumento comparándolo con el dataset [NSynth de Google](https://magenta.tensorflow.org/datasets/nsynth).

## Dataset configurado

Ruta por defecto: `C:\Users\joser\nsynth`

```
C:\Users\joser\nsynth\
  nsynth-train\
    examples.json
    audio\
      bass_acoustic_000-024-025.wav
      guitar_acoustic_001-082-050.wav
      ...
```

## Cómo funciona

1. **Extracción de características** — MFCC, centroide espectral, chroma, contraste espectral, RMS, etc.
2. **Entrenamiento con NSynth** — Random Forest o SVM con las 289.205 notas del split train.
3. **Clasificación** — Predice una de las 11 familias de instrumentos.

## Instalación

```powershell
.\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Uso

### Verificar el dataset

```powershell
python main.py info
```

### Entrenar el modelo

Con todas las muestras (289k, tarda varias horas):

```powershell
python main.py train
```

Para una prueba más rápida:

```powershell
python main.py train --max-samples 10000
```

### Clasificar una nota

```powershell
python main.py classify --audio C:\Users\joser\nsynth\nsynth-train\audio\guitar_acoustic_001-082-050.wav
```

### Análisis completo con espectrograma

```powershell
python main.py analyze --audio mi_nota.wav --plot
```

## Familias de instrumentos (11 clases)

| ID | Familia NSynth | Descripción |
|----|----------------|-------------|
| 0  | bass           | Bajo |
| 1  | brass          | Metales |
| 2  | flute          | Flauta |
| 3  | guitar         | Guitarra |
| 4  | keyboard       | Teclado |
| 5  | mallet         | Percusión melódica |
| 6  | organ          | Órgano |
| 7  | reed           | Viento de caña |
| 8  | string         | Cuerda (arco) |
| 9  | synth_lead     | Sintetizador |
| 10 | vocal          | Voz |

## Estructura del proyecto

```
instrument_classifier/
  constants.py      # Ruta NSynth y familias de instrumentos
  features.py       # Extracción matemática (MFCC, espectro, chroma)
  nsynth_loader.py  # Carga del dataset NSynth
  trainer.py        # Entrenamiento del clasificador
  classifier.py     # Clasificación de instrumentos
main.py             # Interfaz de línea de comandos
models/             # Modelo entrenado (generado al entrenar)
```
