# 04 - Prediccion de Landmarks (Ensemble + Cache)

[Volver al indice](README.md) | [Anterior: Entrenamiento Landmarks](03_entrenamiento_landmarks.md) | [Siguiente: Warping](05_warping.md)

## Objetivo

Generar predicciones de landmarks para las ~15,153 imagenes del dataset completo usando el ensemble de 4 modelos con TTA, y guardarlas en cache (.npz) para evitar re-inferencia durante el warping.

## Ensemble Averaging

El ensemble combina las predicciones de 4 modelos entrenados con seeds distintas:

```
pred_ensemble = (pred_seed123 + pred_seed321 + pred_seed111 + pred_seed666) / 4
```

Cada modelo individual tiene ~4 px de error. Al promediar, los errores individuales tienden a cancelarse, resultando en **3.61 px** de error medio.

### Configuracion del Ensemble

**Archivo**: `configs/ensemble_best.json`

```json
{
  "name": "ensemble_best_20260111",
  "models": [
    "checkpoints/ensemble_seed123/final_model.pt",
    "checkpoints/ensemble_seed321/final_model.pt",
    "checkpoints/ensemble_seed111/final_model.pt",
    "checkpoints/ensemble_seed666/final_model.pt"
  ],
  "tta": true,
  "clahe": true
}
```

## Test-Time Augmentation (TTA)

TTA aplica flip horizontal en inferencia y promedia con la prediccion original:

```
1. pred_original = modelo(imagen)
2. pred_flip = modelo(flip_horizontal(imagen))
3. Revertir flip en pred_flip:
   a. Reflejar X: x' = 1 - x
   b. Intercambiar pares simetricos: L3<->L4, L5<->L6, L7<->L8, L12<->L13, L14<->L15
4. pred_tta = (pred_original + pred_flip_revertida) / 2
```

**CRITICO**: El paso 3b es esencial. Si no se intercambian los pares simetricos, las predicciones TTA son incorrectas. Los pares estan definidos en `src_v2/constants.py::SYMMETRIC_PAIRS`.

### Implementacion TTA

La logica TTA esta en dos lugares:

1. **`src_v2/evaluation/metrics.py`**: Funciones `predict_with_tta()` y `_flip_landmarks_horizontal()` - usadas en evaluacion.
2. **`scripts/predict_landmarks_dataset.py`**: Funcion `predict_ensemble()` inline - usada en prediccion batch.

```python
# En predict_landmarks_dataset.py, funcion predict_ensemble():
if use_tta:
    pred1 = model(images)
    images_flip = torch.flip(images, dims=[3])
    pred2 = model(images_flip)
    pred2 = pred2.view(-1, NUM_LANDMARKS, 2)
    pred2[:, :, 0] = 1 - pred2[:, :, 0]  # Reflejar X
    for left, right in SYMMETRIC_PAIRS:   # Swap pares
        pred2[:, [left, right]] = pred2[:, [right, left]]
    pred2 = pred2.view(-1, NUM_LANDMARKS * 2)
    pred = (pred1 + pred2) / 2
```

## CLAHE en Inferencia

Se aplica CLAHE (Contrast Limited Adaptive Histogram Equalization) como preprocesamiento:

| Parametro | Valor | Constante |
|-----------|-------|-----------|
| clip_limit | 2.0 | `DEFAULT_CLAHE_CLIP_LIMIT` |
| tile_size | 4 | `DEFAULT_CLAHE_TILE_SIZE` |

**Nota**: `tile_size=4` (grid 4x4) es mejor que 8 (validado experimentalmente).

## Script Principal

**Archivo**: `scripts/predict_landmarks_dataset.py`

### Comando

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

### Parametros

| Parametro | Descripcion | Default |
|-----------|-------------|---------|
| `--input-dir` | Dataset original con imagenes | `data/dataset/COVID-19_Radiography_Dataset` |
| `--output` | Ruta de salida (.npz o .json) | Requerido |
| `--ensemble-config` | JSON con lista de modelos | `configs/ensemble_best.json` |
| `--tta` / `--no-tta` | TTA flip horizontal | Del config |
| `--clahe` / `--no-clahe` | CLAHE preprocessing | Del config |
| `--clahe-clip` | CLAHE clip limit | 2.0 |
| `--clahe-tile` | CLAHE tile size | 4 |
| `--batch-size` | Batch size para inferencia | 16 |
| `--seed` | Seed para reproducibilidad | 42 |
| `--device` | auto / cuda / cpu / mps | auto |
| `--limit` | Limitar imagenes (debug) | None |

## Flujo Interno

```
1. Cargar config del ensemble (4 rutas de checkpoints)
2. Para cada checkpoint:
   a. Detectar arquitectura desde state_dict
   b. Crear modelo ResNet18Landmarks con parametros correctos
   c. Cargar pesos y poner en modo eval
3. Recolectar imagenes (COVID, Normal, Viral Pneumonia)
4. Para cada batch:
   a. Preprocesar: grayscale → resize 224 → CLAHE → RGB → normalize
   b. Para cada modelo:
      - Predecir imagen original
      - Si TTA: predecir flip → revertir → promediar
   c. Promediar predicciones de los 4 modelos
   d. Desnormalizar: multiplicar por 224 para obtener coordenadas en pixeles
5. Guardar en .npz
```

## Formato del Cache NPZ

**Archivo de salida**: `outputs/landmark_predictions/session_warping/predictions.npz`

```python
data = np.load('predictions.npz', allow_pickle=True)

data['landmarks']     # (N, 15, 2) float32 - coordenadas en pixeles (224x224)
data['image_paths']   # (N,) object - rutas relativas al input_dir
data['image_names']   # (N,) object - nombres de archivo (sin extension)
data['categories']    # (N,) object - clase de cada imagen
data['metadata_json'] # str - JSON con metadata completa
```

### Metadata del NPZ

```json
{
  "schema_version": "v1",
  "generated_at": "2026-01-11T...",
  "input_dir": "data/dataset/COVID-19_Radiography_Dataset",
  "classes": ["COVID", "Normal", "Viral_Pneumonia"],
  "models": ["checkpoints/ensemble_seed123/...", ...],
  "tta": true,
  "clahe": true,
  "clahe_clip": 2.0,
  "clahe_tile": 4,
  "image_size": 224,
  "seed": 42,
  "total_images": 15153,
  "processed_images": 15153,
  "failed_images": []
}
```

## Evaluacion del Ensemble

**Script**: `scripts/evaluate_ensemble_from_config.py`

```bash
python scripts/evaluate_ensemble_from_config.py \
  --config configs/ensemble_best.json
```

Este script evalua el ensemble contra el ground truth (957 imagenes con landmarks manuales) y reporta error medio en pixeles.

### Resultado Validado

Fuente: `GROUND_TRUTH.json`, clave `landmarks.ensemble_4_models_tta_best_20260111`

| Metrica | Valor |
|---------|-------|
| Error medio | **3.61 px** |
| Desviacion estandar | 2.48 px |
| Mediana | 3.07 px |

### Error por Categoria

| Categoria | Error medio |
|-----------|-------------|
| Normal | 3.22 px |
| COVID | 3.93 px |
| Viral Pneumonia | 4.11 px |

### Mejores y Peores Landmarks

| Mejores | Error | Peores | Error |
|---------|-------|--------|-------|
| L10 (centro medio) | 2.44 px | L12 (borde sup izq) | 5.43 px |
| L9 (cuarto superior) | 2.76 px | L13 (borde sup der) | 5.35 px |
| L5 (contorno medio izq) | 2.88 px | L14 (esquina inf izq) | 4.39 px |

Los landmarks centrales (sobre el eje) son mas faciles de predecir. Los landmarks de los extremos superiores e inferiores (L12, L13, L14, L15) tienen mayor error por la variabilidad anatomica.

## Importancia del Cache

El cache `.npz` es critico para la eficiencia del pipeline:

1. **Prediccion**: ~15,153 imagenes * 4 modelos * TTA = ~120,000 inferencias → ~20 min en GPU
2. **Warping**: Usa el cache directamente, sin re-inferencia
3. **Experimentacion**: Permite variar parametros de warping sin recalcular landmarks

[Siguiente: Warping (Normalizacion Geometrica) ->](05_warping.md)
