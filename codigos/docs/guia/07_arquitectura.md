# 07 - Referencia de Arquitectura y Codigo

[Volver al indice](README.md) | [Anterior: Clasificacion](06_clasificacion.md) | [Siguiente: Referencia Rapida](08_referencia_rapida.md)

## Arbol Completo de `src_v2/`

```
src_v2/
├── __init__.py                # Version del paquete
├── __main__.py                # Entry point: python -m src_v2
├── cli.py                     # CLI principal (Typer) - todos los comandos
├── constants.py               # Constantes centralizadas del proyecto
│
├── data/                      # Carga de datos y transformaciones
│   ├── __init__.py
│   ├── dataset.py             # LandmarkDataset, create_dataloaders
│   ├── transforms.py          # CLAHE, TrainTransform, ValTransform, TTA
│   └── utils.py               # Splits, normalizacion
│
├── models/                    # Arquitecturas de modelos
│   ├── __init__.py            # create_model() factory
│   ├── resnet_landmark.py     # ResNet18Landmarks, CoordinateAttention
│   ├── classifier.py          # ImageClassifier, get_classifier_transforms
│   ├── hierarchical.py        # HierarchicalLandmarkModel (alternativo)
│   └── losses.py              # WingLoss, CombinedLandmarkLoss, SoftSymmetryLoss
│
├── processing/                # Procesamiento geometrico
│   ├── __init__.py
│   ├── gpa.py                 # GPA iterativo, triangulacion Delaunay
│   └── warp.py                # Warping piecewise affine
│
├── training/                  # Entrenamiento
│   ├── __init__.py
│   ├── trainer.py             # LandmarkTrainer (two-phase)
│   └── callbacks.py           # EarlyStopping, ModelCheckpoint, LRScheduler
│
├── evaluation/                # Evaluacion y metricas
│   ├── __init__.py
│   ├── metrics.py             # compute_pixel_error, evaluate_model, predict_with_tta
│   └── ensemble.py            # Evaluacion de ensemble
│
├── visualization/             # Visualizacion y analisis
│   ├── __init__.py
│   ├── utils.py               # draw_scientific_crosses_on_image
│   ├── comparison_viz.py      # Comparacion predicciones vs ground truth
│   ├── scientific_viz.py      # Visualizaciones cientificas
│   ├── diagramming.py         # Generacion de diagramas
│   ├── error_analysis.py      # Analisis de errores
│   ├── gradcam.py             # Grad-CAM
│   ├── pfs_analysis.py        # Pulmonary Focus Score
│   ├── feature_extractor.py   # Extraccion de features
│   ├── feature_visualizer.py  # Visualizacion de features
│   ├── plot_failure_cases.py  # Casos de fallo
│   └── plot_roc_curves.py     # Curvas ROC
│
├── utils/                     # Utilidades
│   ├── __init__.py
│   └── geometry.py            # compute_perpendicular_vector
│
└── gui/                       # Interfaz grafica (Gradio)
    ├── __init__.py
    ├── app.py                 # Aplicacion Gradio principal
    ├── config.py              # Configuracion de la GUI
    ├── inference_pipeline.py  # Pipeline de inferencia end-to-end
    ├── model_manager.py       # Gestion de modelos
    ├── visualizer.py          # Visualizacion para GUI
    └── gradcam_utils.py       # Utilidades Grad-CAM para GUI
```

## Funciones Publicas Clave

### Modelos (`src_v2/models/`)

| Funcion / Clase | Archivo | Descripcion |
|-----------------|---------|-------------|
| `ResNet18Landmarks` | `resnet_landmark.py` | Modelo de deteccion de landmarks. Params: `pretrained`, `use_coord_attention`, `deep_head`, `hidden_dim`, `dropout` |
| `CoordinateAttention` | `resnet_landmark.py` | Modulo de atencion espacial por coordenadas |
| `create_model()` | `__init__.py` | Factory para crear ResNet18Landmarks |
| `ImageClassifier` | `classifier.py` | Clasificador multi-clase. Params: `backbone`, `num_classes`, `pretrained` |
| `get_classifier_transforms()` | `classifier.py` | Retorna transforms para train y val/test |
| `HierarchicalLandmarkModel` | `hierarchical.py` | Modelo jerarquico (predice eje primero, luego landmarks relativos) |
| `WeightedWingLoss` | `losses.py` | Wing Loss con pesos por landmark. Params: `omega`, `epsilon`, `weights` |
| `CombinedLandmarkLoss` | `losses.py` | Loss combinado: wing + central_alignment + soft_symmetry |
| `CentralAlignmentLoss` | `losses.py` | Penaliza L9,L10,L11 fuera del eje L1-L2 |
| `SoftSymmetryLoss` | `losses.py` | Penaliza asimetrias grandes (> margen) |
| `get_landmark_weights()` | `losses.py` | Genera pesos por landmark: 'uniform', 'inverse_variance', 'custom' |

### Procesamiento (`src_v2/processing/`)

| Funcion | Archivo | Descripcion |
|---------|---------|-------------|
| `gpa_iterative(shapes, max_iter, tol)` | `gpa.py` | GPA iterativo sobre array (N, 15, 2). Retorna media alineada |
| `compute_delaunay_triangulation(points)` | `gpa.py` | Triangulacion de Delaunay. Retorna lista de tripletas |
| `align_shape_to_reference(shape, ref)` | `gpa.py` | Alinea forma a referencia via SVD |
| `center_shape(shape)` | `gpa.py` | Centra forma en el origen |
| `scale_shape(shape)` | `gpa.py` | Normaliza a norma unitaria |
| `piecewise_affine_warp(img, src, dst, tri, size)` | `warp.py` | Warping principal. 1 afin por triangulo |
| `scale_landmarks_from_centroid(lm, scale)` | `warp.py` | Expansion de landmarks desde centroide |
| `compute_fill_rate(image)` | `warp.py` | Porcentaje de pixeles no-negros |

### Datos (`src_v2/data/`)

| Funcion / Clase | Archivo | Descripcion |
|-----------------|---------|-------------|
| `LandmarkDataset` | `dataset.py` | Dataset PyTorch. Carga imagen + landmarks desde CSV |
| `create_dataloaders(csv, img_dir, splits, seed, ...)` | `dataset.py` | Crea DataLoaders train/val/test con splits estratificados |
| `TrainTransform` | `transforms.py` | Transforms de entrenamiento: CLAHE + flip + rotation + normalize |
| `ValTransform` | `transforms.py` | Transforms de validacion: CLAHE + normalize |
| `apply_clahe(image, clip, tile)` | `transforms.py` | Aplica CLAHE a imagen grayscale |

### Entrenamiento (`src_v2/training/`)

| Funcion / Clase | Archivo | Descripcion |
|-----------------|---------|-------------|
| `LandmarkTrainer` | `trainer.py` | Trainer two-phase. Metodos: `train()`, `train_phase1()`, `train_phase2()` |
| `EarlyStopping` | `callbacks.py` | Detiene si metrica no mejora por `patience` epochs |
| `ModelCheckpoint` | `callbacks.py` | Guarda mejor modelo. Params: `save_dir`, `monitor`, `mode` |
| `LRSchedulerCallback` | `callbacks.py` | Wrapper para LR schedulers |

### Evaluacion (`src_v2/evaluation/`)

| Funcion | Archivo | Descripcion |
|---------|---------|-------------|
| `compute_pixel_error(pred, target, image_size)` | `metrics.py` | Error euclidiano en pixeles. Retorna (B, 15) |
| `compute_error_per_landmark(pred, target, size)` | `metrics.py` | Error medio por landmark. Retorna dict L1→float |
| `evaluate_model(model, loader, device, size)` | `metrics.py` | Evaluacion completa: overall, per_landmark, per_category |
| `evaluate_model_with_tta(model, loader, device)` | `metrics.py` | Evaluacion con TTA (flip horizontal) |
| `predict_with_tta(model, images, device)` | `metrics.py` | Prediccion con TTA. Retorna (B, 30) |
| `_flip_landmarks_horizontal(landmarks)` | `metrics.py` | Flip X + swap pares simetricos |
| `generate_evaluation_report(metrics)` | `metrics.py` | Genera reporte texto formateado |
| `compute_success_rate(errors, thresholds)` | `metrics.py` | % de predicciones bajo cada umbral |

## Mapa de Constantes (`src_v2/constants.py`)

### Landmarks

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `NUM_LANDMARKS` | 15 | Numero de landmarks |
| `NUM_COORDINATES` | 30 | 15 * 2 (x, y) |
| `LANDMARK_NAMES` | ['L1'...'L15'] | Nombres de landmarks |
| `SYMMETRIC_PAIRS` | [(2,3),(4,5),...] | 5 pares simetricos |
| `CENTRAL_LANDMARKS` | [8, 9, 10] | L9, L10, L11 |
| `AXIS_LANDMARKS` | [0, 1] | L1, L2 |
| `BILATERAL_T_POSITIONS` | [0.25, 0.50, ...] | Posiciones t de pares bilaterales |

### Dimensiones

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `DEFAULT_IMAGE_SIZE` | 224 | Input del modelo |
| `ORIGINAL_IMAGE_SIZE` | 299 | Imagen original del dataset |

### Modelo

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `BACKBONE_FEATURE_DIM` | 512 | Features de ResNet-18 |
| `DEFAULT_HIDDEN_DIM` | 768 | Dim oculta de la cabeza |
| `DEFAULT_DROPOUT_RATE` | 0.3 | Dropout |

### Entrenamiento

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `DEFAULT_BATCH_SIZE` | 16 | Batch size |
| `DEFAULT_PHASE1_LR` | 1e-3 | LR phase 1 |
| `DEFAULT_PHASE2_BACKBONE_LR` | 2e-5 | LR backbone phase 2 |
| `DEFAULT_PHASE2_HEAD_LR` | 2e-4 | LR head phase 2 |
| `DEFAULT_PHASE1_EPOCHS` | 15 | Epochs phase 1 |
| `DEFAULT_PHASE2_EPOCHS` | 100 | Epochs phase 2 |

### Loss

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `DEFAULT_WING_OMEGA` | 10.0 | Wing Loss omega |
| `DEFAULT_WING_EPSILON` | 2.0 | Wing Loss epsilon |
| `DEFAULT_SYMMETRY_MARGIN` | 6.0 px | Margen de asimetria |
| `DEFAULT_CENTRAL_WEIGHT` | 1.0 | Peso central alignment |
| `DEFAULT_SYMMETRY_WEIGHT` | 0.5 | Peso symmetry loss |

### CLAHE y Augmentation

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `DEFAULT_CLAHE_CLIP_LIMIT` | 2.0 | CLAHE clip |
| `DEFAULT_CLAHE_TILE_SIZE` | 4 | CLAHE tile (mejor que 8) |
| `DEFAULT_FLIP_PROB` | 0.5 | Probabilidad de flip |
| `DEFAULT_ROTATION_DEGREES` | 10.0 | Rotacion maxima |

### Warping

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `OPTIMAL_MARGIN_SCALE` | 1.05 | Margen optimo (grid search) |
| `DEFAULT_MARGIN_SCALE` | 1.25 | Margen legacy |

### Clasificador

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `CATEGORIES` | ['COVID', 'Normal', 'Viral_Pneumonia'] | 3 clases |
| `NUM_CLASSES` | 3 | |
| `DEFAULT_CATEGORY_WEIGHTS` | {COVID:2.0, Normal:1.0, VP:1.2} | Pesos de balanceo |
| `DEFAULT_CLASSIFIER_BACKBONE` | "resnet18" | Backbone |

### Normalizacion

| Constante | Valor | Descripcion |
|-----------|-------|-------------|
| `IMAGENET_MEAN` | (0.485, 0.456, 0.406) | Media ImageNet |
| `IMAGENET_STD` | (0.229, 0.224, 0.225) | Desviacion ImageNet |

## Comandos CLI Completos

Todos definidos en `src_v2/cli.py` via Typer:

### Pipeline Principal

| Comando | Descripcion | Paso |
|---------|-------------|------|
| `compute-canonical` | Calcula forma canonica via GPA | 1 |
| `train` | Entrena modelo de landmarks | 2 |
| `evaluate` | Evalua modelo de landmarks | 2 |
| `evaluate-ensemble` | Evalua ensemble de landmarks | 3 |
| `generate-dataset` | Genera dataset warped | 4 |
| `train-classifier` | Entrena clasificador | 5 |
| `evaluate-classifier` | Evalua clasificador | 5 |
| `cross-validate-classifier` | Cross-validation 5-fold | 5 |

### Evaluacion Avanzada

| Comando | Descripcion |
|---------|-------------|
| `evaluate-classifier-ensemble` | Ensemble de clasificadores CV |
| `cross-evaluate` | Evaluacion cruzada entre datasets |
| `evaluate-external` | Evaluacion en dataset externo |
| `test-robustness` | Test de robustez (JPEG, blur) |

### Utilidades

| Comando | Descripcion |
|---------|-------------|
| `predict` | Prediccion individual de landmarks |
| `warp` | Warping de imagen individual |
| `classify` | Clasificacion de imagen individual |
| `version` | Mostrar version del paquete |

### Generacion de Datasets Auxiliares

| Comando | Descripcion |
|---------|-------------|
| `generate-cropped-dataset` | Dataset recortado sin warping |
| `apply-contrast-dataset` | Aplicar contraste a dataset |
| `crop-dataset` | Recortar dataset |

### Visualizacion

| Comando | Descripcion |
|---------|-------------|
| `generate-landmark-visualization-dataset` | Landmarks sobre imagenes originales |
| `generate-delaunay-mesh-dataset` | Malla Delaunay sobre imagenes |
| `generate-landmark-comparison-dataset` | Comparacion pred vs GT |
| `generate-landmark-comparison-dataset-aligned` | Comparacion alineada con warped |
| `generate-viz-dataset` | Dataset de visualizacion general |
| `gradcam` | Grad-CAM de clasificador |
| `analyze-errors` | Analisis de errores de landmarks |
| `pfs-analysis` | Pulmonary Focus Score |
| `generate-lung-masks` | Mascaras de pulmon |

### Optimizacion

| Comando | Descripcion |
|---------|-------------|
| `optimize-margin` | Grid search de margin scale |
| `compare-architectures` | Comparar arquitecturas de clasificador |

### Otros

| Comando | Descripcion |
|---------|-------------|
| `extract-dataset-splits` | Extraer splits para GUI |

## Scripts en `scripts/`

| Script | Descripcion | Paso |
|--------|-------------|------|
| `predict_landmarks_dataset.py` | Prediccion batch + cache NPZ | 3 |
| `evaluate_ensemble_from_config.py` | Evaluar ensemble desde config | 3 |
| `quickstart_warping.sh` | Pipeline automatizado (canonical + predict + warp) | 1-4 |
| `quickstart_landmarks.sh` | Pipeline de landmarks (train + eval + extract) | 2-3 |
| `verify_landmark_viz_dataset.py` | Verificar alineacion del dataset de visualizacion | - |
| `analyze_data.py` | Analisis exploratorio del dataset | - |
| `benchmark_inference.py` | Benchmark de velocidad de inferencia | - |
| `run_benchmark.sh` | Script de benchmark | - |
| `create_reference_image.py` | Crear imagen de referencia | - |
| `extract_dataset_splits.py` | Extraer splits del dataset | - |
| `extract_predictions.py` | Extraer predicciones | - |
| `generate_all_landmarks_npz.py` | Generar NPZ de todos los landmarks | - |
| `compute_cv_test_aggregated_metrics.py` | Metricas agregadas de CV | - |
| `generate_confusion_matrix_cv.py` | Matriz de confusion para CV | - |
| `generate_confusion_matrix_sahs.py` | Matriz de confusion SAHS | - |
| `generate_cropped_sahs_dataset.py` | Dataset SAHS recortado | - |
| `generate_F5_8_comparison_improved_v2.py` | Comparacion figuras F5-F8 | - |
| `run_demo.py` | Demo interactiva | - |
| `verify_gui_setup.py` | Verificar setup de GUI | - |
| `verify_gui.sh` | Verificar GUI | - |

## Configs en `configs/`

| Archivo | Proposito | Paso |
|---------|-----------|------|
| `landmarks_train_base.json` | Entrenamiento de landmarks (two-phase, CLAHE, CoordAtt) | 2 |
| `ensemble_best.json` | Definicion del ensemble (4 modelos, TTA, CLAHE) | 3 |
| `warping_best.json` | Warping optimo (margin=1.05, output=96, full_coverage=false) | 4 |
| `classifier_warped_base.json` | Clasificador warped (ResNet-18, lr=1e-4, epochs=50) | 5 |
| `ensemble_classifier.json` | Ensemble de clasificadores CV | 5 |
| `classifier_original_base.json` | Clasificador sobre imagenes originales (referencia) | - |
| `classifier_warped_sahs_masked.json` | Clasificador SAHS con mascaras | - |
| `cropping_10.json` | Parametros de recorte | - |
| `hierarchical_train_base.json` | Modelo jerarquico (alternativo) | - |
| `landmark_viz_best.json` | Visualizacion de landmarks | - |
| `final_config.json` | Configuracion final | - |

[Siguiente: Referencia Rapida ->](08_referencia_rapida.md)
