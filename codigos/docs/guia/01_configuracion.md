# 01 - Configuracion del Entorno

[Volver al indice](README.md) | [Siguiente: Forma Canonica](02_forma_canonica.md)

## Requisitos del Sistema

- Python 3.9+
- PyTorch (con soporte CUDA si se dispone de GPU NVIDIA)
- OpenCV (`cv2`)
- scipy, scikit-learn, numpy
- typer (CLI framework)

## Instalacion

### 1. Clonar el repositorio

```bash
git clone <repo-url>
cd LungAlignment
```

### 2. Crear entorno virtual

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
```

### 3. Instalar dependencias

```bash
# Dependencias base
pip install -r requirements.txt

# Para desarrollo con tests (recomendado)
pip install -e ".[dev]"
```

### 4. Verificar instalacion

```bash
# CLI disponible
python -m src_v2 --help

# Tests pasan
python -m pytest tests/ -v
```

## Estructura de Directorios

```
LungAlignment/
├── src_v2/                  # Codigo fuente principal
│   ├── __main__.py          # Entry point CLI
│   ├── cli.py               # Definicion de comandos (Typer)
│   ├── constants.py         # Constantes centralizadas
│   ├── data/                # Dataset y transformaciones
│   ├── models/              # Arquitecturas de modelos
│   ├── processing/          # GPA y warping
│   ├── training/            # Trainer y callbacks
│   ├── evaluation/          # Metricas
│   ├── visualization/       # Visualizacion y analisis
│   ├── utils/               # Utilidades geometricas
│   └── gui/                 # Interfaz grafica (Gradio)
├── configs/                 # Archivos de configuracion JSON
│   ├── ensemble_best.json   # Ensemble de 4 modelos (3.61 px)
│   ├── warping_best.json    # Parametros optimos de warping
│   ├── classifier_warped_base.json  # Clasificador base
│   └── landmarks_train_base.json    # Entrenamiento landmarks
├── scripts/                 # Scripts auxiliares
│   ├── predict_landmarks_dataset.py  # Prediccion batch + cache
│   ├── evaluate_ensemble_from_config.py  # Evaluacion ensemble
│   ├── quickstart_warping.sh  # Pipeline automatizado
│   └── quickstart_landmarks.sh
├── data/                    # Datos (no en repo)
│   ├── dataset/COVID-19_Radiography_Dataset/
│   │   ├── COVID/images/
│   │   ├── Normal/images/
│   │   └── Viral Pneumonia/images/
│   └── coordenadas/
│       └── coordenadas_maestro.csv  # Ground truth landmarks (957 imgs)
├── checkpoints/             # Modelos entrenados (~630 MB)
│   ├── ensemble_seed123/final_model.pt
│   ├── ensemble_seed321/final_model.pt
│   ├── ensemble_seed111/final_model.pt
│   └── ensemble_seed666/final_model.pt
├── outputs/                 # Artefactos generados (no en repo)
│   ├── shape_analysis/      # Forma canonica + triangulacion
│   ├── landmark_predictions/  # Cache de predicciones (.npz)
│   ├── warped_lung_best/    # Dataset warped
│   └── classifier_warped_lung_best/  # Clasificador entrenado
├── tests/                   # Tests unitarios
├── docs/                    # Documentacion
├── GROUND_TRUTH.json        # Fuente de verdad de metricas
└── CLAUDE.md                # Instrucciones para asistente AI
```

## Organizacion de Datos

### Dataset Original

El COVID-19 Radiography Dataset contiene ~15,153 imagenes en 3 clases:

```
data/dataset/COVID-19_Radiography_Dataset/
├── COVID/images/           # Radiografias COVID-19
├── Normal/images/          # Radiografias normales
└── Viral Pneumonia/images/ # Neumonia viral
```

Las imagenes son de 299x299 pixeles en escala de grises (formato PNG).

### Ground Truth de Landmarks

```
data/coordenadas/coordenadas_maestro.csv
```

Contiene coordenadas (x, y) de 15 landmarks para 957 imagenes etiquetadas manualmente. Las coordenadas estan en el espacio de la imagen original (299x299). Este archivo es el input para GPA (Paso 1) y para evaluar la precision de los modelos de landmarks.

### Checkpoints del Ensemble

Los 4 modelos del ensemble validado (3.61 px):

| Archivo | Seed | Origen |
|---------|------|--------|
| `checkpoints/ensemble_seed123/final_model.pt` | 123 | Session 10 |
| `checkpoints/ensemble_seed321/final_model.pt` | 321 | Session 13 |
| `checkpoints/ensemble_seed111/final_model.pt` | 111 | Session 14 |
| `checkpoints/ensemble_seed666/final_model.pt` | 666 | Session 16 |

Referenciados en `configs/ensemble_best.json`.

## Variables de Entorno

| Variable | Proposito | Valor |
|----------|-----------|-------|
| `FORCE_NUM_WORKERS_ZERO` | Forzar `num_workers=0` en DataLoader (testing determinista) | `1` |

Esta variable esta configurada en `pyproject.toml` para que los tests siempre usen `num_workers=0`, evitando problemas de multiprocessing en CI.

## Sistema de Configuracion

El proyecto usa archivos JSON en `configs/` para parametrizar los comandos, evitando proliferacion de flags CLI. Cada config tiene:

- **Valores por defecto** definidos en `src_v2/constants.py`
- **Override** via flags CLI (los flags tienen prioridad sobre el JSON)
- **Reproducibilidad** garantizada por seeds fijos

Documentacion detallada en `docs/CONFIGS.md`.

### Configs principales

| Archivo | Proposito | Paso |
|---------|-----------|------|
| `landmarks_train_base.json` | Entrenamiento de modelos de landmarks | 2 |
| `ensemble_best.json` | Definicion del ensemble (4 modelos) | 3 |
| `warping_best.json` | Parametros de warping optimos | 4 |
| `classifier_warped_base.json` | Entrenamiento del clasificador | 5 |

[Siguiente: Forma Canonica (GPA) ->](02_forma_canonica.md)
