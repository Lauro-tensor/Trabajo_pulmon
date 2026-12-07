# 08 - Referencia Rapida

[Volver al indice](README.md) | [Anterior: Arquitectura](07_arquitectura.md)

## Pipeline Completo: Comandos Copy-Paste

### Paso 0: Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
python -m src_v2 --help
```

### Paso 1: Forma Canonica (GPA)

```bash
python -m src_v2 compute-canonical \
  data/coordenadas/coordenadas_maestro.csv \
  --output-dir outputs/shape_analysis \
  --visualize
```

Output: `outputs/shape_analysis/canonical_shape_gpa.json`, `canonical_delaunay_triangles.json`

### Paso 2: Entrenamiento de Landmarks (x4 seeds)

```bash
# Seed 123
python -m src_v2 train \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --output-dir checkpoints/ensemble_seed123 \
  --config configs/landmarks_train_base.json \
  --seed 123

# Seed 321
python -m src_v2 train \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --output-dir checkpoints/ensemble_seed321 \
  --config configs/landmarks_train_base.json \
  --seed 321

# Seed 111
python -m src_v2 train \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --output-dir checkpoints/ensemble_seed111 \
  --config configs/landmarks_train_base.json \
  --seed 111

# Seed 666
python -m src_v2 train \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --output-dir checkpoints/ensemble_seed666 \
  --config configs/landmarks_train_base.json \
  --seed 666
```

### Paso 3: Prediccion Ensemble + Cache

```bash
python scripts/predict_landmarks_dataset.py \
  --input-dir data/dataset/COVID-19_Radiography_Dataset \
  --output outputs/landmark_predictions/session_warping/predictions.npz \
  --ensemble-config configs/ensemble_best.json \
  --tta \
  --clahe \
  --clahe-clip 2.0 \
  --clahe-tile 4
```

Output: `outputs/landmark_predictions/session_warping/predictions.npz`

### Paso 4: Warping

```bash
python -m src_v2 generate-dataset --config configs/warping_best.json
```

Output: `outputs/warped_lung_best/session_warping/` (dataset ImageFolder 96x96)

### Paso 5: Clasificacion

```bash
# Entrenar
python -m src_v2 train-classifier --config configs/classifier_warped_base.json

# Evaluar
python -m src_v2 evaluate-classifier \
  outputs/classifier_warped_lung_best/best_classifier.pt \
  --data-dir outputs/warped_lung_best/session_warping \
  --split test

# Cross-validation
python -m src_v2 cross-validate-classifier \
  --data-dir outputs/warped_lung_best/session_warping \
  --backbone resnet18 \
  --folds 5 \
  --seed 42 \
  --output-dir outputs/classifier_cv
```

### Evaluacion del Ensemble de Landmarks

```bash
python scripts/evaluate_ensemble_from_config.py \
  --config configs/ensemble_best.json
```

### Pipeline Automatizado

```bash
# Pasos 1 + 3 + 4 automatizados
nohup bash scripts/quickstart_warping.sh > outputs/warping_quickstart.log 2>&1 &
```

## Tabla de Configuraciones Clave

| Parametro | Valor | Archivo | Constante |
|-----------|-------|---------|-----------|
| Image size (modelo) | 224 | - | `DEFAULT_IMAGE_SIZE` |
| Image size (original) | 299 | - | `ORIGINAL_IMAGE_SIZE` |
| Output size (warped) | 96 | `warping_best.json` | - |
| Num landmarks | 15 | - | `NUM_LANDMARKS` |
| Margin scale | 1.05 | `warping_best.json` | `OPTIMAL_MARGIN_SCALE` |
| use_full_coverage | false | `warping_best.json` | - |
| CLAHE clip | 2.0 | Todos los configs | `DEFAULT_CLAHE_CLIP_LIMIT` |
| CLAHE tile | 4 | Todos los configs | `DEFAULT_CLAHE_TILE_SIZE` |
| Phase 1 LR | 1e-3 | `landmarks_train_base.json` | `DEFAULT_PHASE1_LR` |
| Phase 2 backbone LR | 2e-5 | `landmarks_train_base.json` | `DEFAULT_PHASE2_BACKBONE_LR` |
| Phase 2 head LR | 2e-4 | `landmarks_train_base.json` | `DEFAULT_PHASE2_HEAD_LR` |
| Phase 1 epochs | 15 | `landmarks_train_base.json` | `DEFAULT_PHASE1_EPOCHS` |
| Phase 2 epochs | 100 | `landmarks_train_base.json` | `DEFAULT_PHASE2_EPOCHS` |
| Hidden dim | 768 | `landmarks_train_base.json` | `DEFAULT_HIDDEN_DIM` |
| Dropout | 0.3 | `landmarks_train_base.json` | `DEFAULT_DROPOUT_RATE` |
| Classifier LR | 1e-4 | `classifier_warped_base.json` | - |
| Classifier epochs | 50 | `classifier_warped_base.json` | - |
| Classifier batch | 32 | `classifier_warped_base.json` | - |
| Classifier patience | 10 | `classifier_warped_base.json` | - |
| Wing omega | 10.0 | - | `DEFAULT_WING_OMEGA` |
| Wing epsilon | 2.0 | - | `DEFAULT_WING_EPSILON` |
| Split ratios | 0.75/0.125/0.125 | `warping_best.json` | - |
| Split seed | 42 | Todos | - |
| Ensemble seeds | 123, 321, 111, 666 | `ensemble_best.json` | - |

## Tabla de Resultados Validados

Fuente: `GROUND_TRUTH.json` v2.1.0

### Landmarks

| Metrica | Valor | Clave |
|---------|-------|-------|
| Ensemble (4 modelos + TTA) | **3.61 px** | `landmarks.ensemble_4_models_tta_best_20260111.mean_error_px` |
| Desviacion estandar | 2.48 px | `landmarks.ensemble_4_models_tta_best_20260111.std_px` |
| Mediana | 3.07 px | `landmarks.ensemble_4_models_tta_best_20260111.median_px` |
| Mejor individual (seed456) | 4.04 px | `landmarks.best_individual_tta.mean_error_px` |
| Minimo teorico | 1.3 px | `landmarks.theoretical_minimum_px` |

### Error por Categoria (Ensemble Best)

| Categoria | Error | Clave |
|-----------|-------|-------|
| Normal | 3.22 px | `per_category_landmarks.ensemble_4_tta_best_20260111.Normal` |
| COVID | 3.93 px | `per_category_landmarks.ensemble_4_tta_best_20260111.COVID` |
| Viral Pneumonia | 4.11 px | `per_category_landmarks.ensemble_4_tta_best_20260111.Viral_Pneumonia` |

### Clasificacion

| Metrica | Valor | Clave |
|---------|-------|-------|
| Accuracy (warped_lung_best) | **98.05%** | `classification.datasets.warped_lung_best.accuracy` |
| F1-macro | **97.12%** | `classification.datasets.warped_lung_best.f1_macro` |
| F1-weighted | 98.04% | `classification.datasets.warped_lung_best.f1_weighted` |
| CV 5-fold accuracy | **98.60% +/- 0.26%** | `classification.cross_validation.metrics_percent` |
| CV F1-macro | 98.00% +/- 0.36% | `classification.cross_validation.metrics_percent` |
| Ensemble CV (sin TTA) | 98.10% | `classification.classifier_ensemble_cv.baseline_no_tta.accuracy` |
| Ensemble CV (con TTA) | 98.26% | `classification.classifier_ensemble_cv.with_tta.accuracy` |

## Rutas de Archivos Criticos

### Checkpoints

| Archivo | Descripcion |
|---------|-------------|
| `checkpoints/ensemble_seed123/final_model.pt` | Modelo seed 123 |
| `checkpoints/ensemble_seed321/final_model.pt` | Modelo seed 321 |
| `checkpoints/ensemble_seed111/final_model.pt` | Modelo seed 111 |
| `checkpoints/ensemble_seed666/final_model.pt` | Modelo seed 666 |

### Configuraciones

| Archivo | Descripcion |
|---------|-------------|
| `configs/ensemble_best.json` | Ensemble de landmarks |
| `configs/warping_best.json` | Warping optimo |
| `configs/classifier_warped_base.json` | Clasificador |
| `configs/landmarks_train_base.json` | Entrenamiento landmarks |

### Datos

| Archivo | Descripcion |
|---------|-------------|
| `data/dataset/COVID-19_Radiography_Dataset/` | Dataset original (~15,153 imgs) |
| `data/coordenadas/coordenadas_maestro.csv` | Ground truth landmarks (957 imgs) |

### Outputs Intermedios

| Archivo | Descripcion | Paso |
|---------|-------------|------|
| `outputs/shape_analysis/canonical_shape_gpa.json` | Forma canonica | 1 |
| `outputs/shape_analysis/canonical_delaunay_triangles.json` | Triangulacion | 1 |
| `outputs/landmark_predictions/session_warping/predictions.npz` | Cache de predicciones | 3 |
| `outputs/warped_lung_best/session_warping/` | Dataset warped | 4 |
| `outputs/classifier_warped_lung_best/best_classifier.pt` | Clasificador | 5 |

### Referencia

| Archivo | Descripcion |
|---------|-------------|
| `GROUND_TRUTH.json` | Fuente de verdad para metricas |
| `CLAUDE.md` | Instrucciones del proyecto |
| `docs/REPRO_FULL_PIPELINE.md` | Guia de reproduccion |

## Troubleshooting

### Error: "CUDA out of memory"

Reducir batch size en el config o CLI:
```bash
python -m src_v2 train --batch-size 8 ...
python scripts/predict_landmarks_dataset.py --batch-size 8 ...
```

### Error: "No module named 'src_v2'"

Asegurarse de estar en el directorio raiz del proyecto y con el venv activado:
```bash
cd /path/to/LungAlignment
source .venv/bin/activate
pip install -e .
```

### Error: "Checkpoint no existe"

Verificar que las rutas en `configs/ensemble_best.json` coinciden con la ubicacion real de los checkpoints:
```bash
ls checkpoints/ensemble_seed*/final_model.pt
```

### Error: "predictions.npz not found" en warping

Ejecutar primero el Paso 3 (prediccion):
```bash
python scripts/predict_landmarks_dataset.py \
  --output outputs/landmark_predictions/session_warping/predictions.npz \
  --ensemble-config configs/ensemble_best.json --tta --clahe
```

### Error: "canonical_shape_gpa.json not found"

Ejecutar primero el Paso 1 (GPA):
```bash
python -m src_v2 compute-canonical data/coordenadas/coordenadas_maestro.csv
```

Verificar la ruta en `configs/warping_best.json` (campo `canonical`).

### Tests fallan con "too many open files" o hang

Configurar variable de entorno:
```bash
export FORCE_NUM_WORKERS_ZERO=1
python -m pytest tests/ -v
```

### Imagenes warped son completamente negras

Posibles causas:
1. Landmarks predichos fuera de rango → Verificar que el NPZ tiene coordenadas validas
2. Triangulacion incorrecta → Regenerar con `compute-canonical`
3. Margin scale demasiado grande → Usar `margin=1.05`

### Accuracy del clasificador es baja

Verificar:
1. Que el dataset warped se genero correctamente (imagenes no vacias)
2. Que `use_class_weights: true` esta activado
3. Que el split seed es 42 (consistente entre warping y clasificacion)

## Tests

```bash
# Todos los tests
python -m pytest tests/ -v

# Con coverage
python -m pytest tests/ -v --cov=src_v2 --cov-report=html

# Solo tests de warping
python -m pytest tests/ -k "test_warp" -v

# Solo tests de procesamiento
python -m pytest tests/test_processing.py -v
```
