# Guia Completa del Pipeline LungAlignment

Deteccion de COVID-19 desde radiografias de torax mediante normalizacion geometrica con landmarks anatomicos.

## Vision General

Este proyecto implementa un pipeline de clasificacion de imagenes de rayos X de torax en tres categorias (COVID-19, Normal, Neumonia Viral) utilizando una tecnica de normalizacion geometrica basada en landmarks anatomicos. El enfoque clave es el **warping piecewise affine**: se detectan 15 puntos de contorno pulmonar en cada imagen, y luego se deforma la imagen para alinear esos puntos con una forma canonica, eliminando variabilidad anatomica antes de la clasificacion.

## Diagrama del Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE COMPLETO (5 PASOS)                         │
└─────────────────────────────────────────────────────────────────────────────┘

  Paso 1                Paso 2               Paso 3
  FORMA CANONICA        ENTRENAMIENTO        PREDICCION
  (GPA)                 LANDMARKS            + CACHE
  ┌──────────┐          ┌──────────┐         ┌──────────┐
  │ coords   │          │ ResNet18 │         │ Ensemble │
  │ maestro  │──►GPA──►│ Landmarks│──►x4──►│ 4 modelos│
  │ .csv     │   │      │ +CoordAtt│  seeds  │ +TTA     │
  └──────────┘   │      └──────────┘         └────┬─────┘
                 │                                 │
                 ▼                                 ▼
           canonical_shape               predictions.npz
           + triangles                   (15,153 imagenes)

  Paso 4                                     Paso 5
  WARPING                                    CLASIFICACION
  ┌──────────────────┐                       ┌──────────────┐
  │ Piecewise Affine │                       │  ResNet-18   │
  │ Warp por         │                       │  Classifier  │
  │ triangulo        │──►warped dataset──►│  3 clases    │
  │ Delaunay         │   96x96 ImageFolder   │              │
  │ margin=1.05      │                       └──────────────┘
  └──────────────────┘
```

## Resultados Validados

Fuente: `GROUND_TRUTH.json` v2.1.0

| Metrica | Valor | Clave GROUND_TRUTH |
|---------|-------|--------------------|
| Error ensemble landmarks | **3.61 px** (224x224) | `landmarks.ensemble_4_models_tta_best_20260111` |
| Accuracy clasificacion | **98.05%** | `classification.datasets.warped_lung_best` |
| F1-macro clasificacion | **97.12%** | `classification.datasets.warped_lung_best` |
| Cross-validation 5-fold | **98.60% +/- 0.26%** | `classification.cross_validation` |
| Mejor modelo individual | 4.04 px | `landmarks.best_individual_tta` |

### Modelos del Ensemble

| Modelo | Seed | Checkpoint |
|--------|------|------------|
| 1 | 123 | `checkpoints/ensemble_seed123/final_model.pt` |
| 2 | 321 | `checkpoints/ensemble_seed321/final_model.pt` |
| 3 | 111 | `checkpoints/ensemble_seed111/final_model.pt` |
| 4 | 666 | `checkpoints/ensemble_seed666/final_model.pt` |

## Indice de la Guia

| # | Archivo | Contenido |
|---|---------|-----------|
| 1 | [01_configuracion.md](01_configuracion.md) | Configuracion del entorno, instalacion, estructura de datos |
| 2 | [02_forma_canonica.md](02_forma_canonica.md) | Paso 1: GPA y forma canonica de 15 landmarks |
| 3 | [03_entrenamiento_landmarks.md](03_entrenamiento_landmarks.md) | Paso 2: Entrenamiento de modelos de landmarks |
| 4 | [04_prediccion_landmarks.md](04_prediccion_landmarks.md) | Paso 3: Prediccion ensemble + cache NPZ |
| 5 | [05_warping.md](05_warping.md) | Paso 4: Normalizacion geometrica (warping) |
| 6 | [06_clasificacion.md](06_clasificacion.md) | Paso 5: Clasificador COVID-19 |
| 7 | [07_arquitectura.md](07_arquitectura.md) | Referencia completa del codigo fuente |
| 8 | [08_referencia_rapida.md](08_referencia_rapida.md) | Quick reference: comandos, configs, rutas |

## Requisitos de Hardware

- **GPU**: Recomendada para entrenamiento (NVIDIA con CUDA). CPU funciona para inferencia.
- **RAM**: 8 GB minimo, 16 GB recomendado
- **Disco**: ~10 GB para dataset + checkpoints + outputs
  - Dataset original: ~1.5 GB (COVID-19 Radiography Dataset)
  - Checkpoints: ~630 MB (4 modelos del ensemble)
  - Cache de predicciones: ~50 MB
  - Dataset warped: ~500 MB
- **Python**: 3.9+

## Referencia Rapida

```bash
# Pipeline completo en 5 comandos:
python -m src_v2 compute-canonical data/coordenadas/coordenadas_maestro.csv
python scripts/predict_landmarks_dataset.py --ensemble-config configs/ensemble_best.json ...
python -m src_v2 generate-dataset --config configs/warping_best.json
python -m src_v2 train-classifier --config configs/classifier_warped_base.json
python -m src_v2 evaluate-classifier outputs/classifier_warped_lung_best/best_classifier.pt ...
```

Ver [08_referencia_rapida.md](08_referencia_rapida.md) para comandos completos copy-paste.
