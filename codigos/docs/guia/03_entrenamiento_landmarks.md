# 03 - Entrenamiento de Modelos de Landmarks

[Volver al indice](README.md) | [Anterior: Forma Canonica](02_forma_canonica.md) | [Siguiente: Prediccion Landmarks](04_prediccion_landmarks.md)

## Objetivo

Entrenar modelos ResNet-18 que predigan las coordenadas (x, y) de 15 landmarks pulmonares a partir de una radiografia de torax. Se entrenan 4 modelos con seeds distintas para formar el ensemble del Paso 3.

## Arquitectura: ResNet18Landmarks

**Archivo**: `src_v2/models/resnet_landmark.py`

```
Input: Imagen 224x224x3 (grayscale convertida a RGB + ImageNet normalization)
        │
        ▼
  ResNet-18 Backbone (pretrained ImageNet)
  ├── conv1 → bn1 → relu → maxpool
  ├── layer1 (64 canales)
  ├── layer2 (128 canales)
  ├── layer3 (256 canales) ← Coordinate Attention insertada aqui
  └── layer4 (512 canales) ← Coordinate Attention insertada aqui
        │
        ▼
  Average Pooling → vector 512-dim
        │
        ▼
  Deep Head (cabeza de regresion profunda)
  ├── Linear(512 → 768) → BatchNorm → ReLU → Dropout(0.3)
  ├── Linear(768 → 768) → BatchNorm → ReLU → Dropout(0.3)
  └── Linear(768 → 30) → Sigmoid
        │
        ▼
  Output: 30 valores en [0, 1] = 15 landmarks * 2 coordenadas (x, y)
```

### Coordinate Attention

**Clase**: `CoordinateAttention` en `src_v2/models/resnet_landmark.py`

Mecanismo de atencion que captura dependencias espaciales a lo largo de los ejes horizontal y vertical por separado, luego las combina. Esto es especialmente util para landmarks porque la posicion espacial es critica.

```python
# Insercion en ResNet-18:
coord_attention=True  # Activar
# Se inserta despues de layer3 y layer4
```

### Parametros del Modelo

Definidos en `src_v2/constants.py` y `configs/landmarks_train_base.json`:

| Parametro | Valor | Constante |
|-----------|-------|-----------|
| Backbone | ResNet-18 (ImageNet pretrained) | - |
| Coordinate Attention | `True` | - |
| Deep Head | `True` | - |
| Hidden dimension | 768 | `DEFAULT_HIDDEN_DIM` |
| Dropout | 0.3 | `DEFAULT_DROPOUT_RATE` |
| Salida | 30 (15 landmarks * 2) | `NUM_COORDINATES` |

## Loss Function: Wing Loss

**Archivo**: `src_v2/models/losses.py`

Wing Loss es una funcion de perdida disenada para regresion de landmarks faciales, adaptada aqui para landmarks pulmonares. Combina comportamiento logaritmico para errores pequenos (precision fina) y lineal para errores grandes (robustez):

```
Wing(x) = {
  omega * ln(1 + |x| / epsilon)    si |x| < omega
  |x| - C                           si |x| >= omega
}

donde C = omega - omega * ln(1 + omega / epsilon)
```

### Clases de Loss

| Clase | Descripcion |
|-------|-------------|
| `WeightedWingLoss` | Wing Loss con pesos por landmark. Opera en espacio normalizado [0,1] |
| `CentralAlignmentLoss` | Penaliza que L9, L10, L11 no esten sobre el eje L1-L2 |
| `SoftSymmetryLoss` | Penaliza asimetrias grandes (> margen) entre pares simetricos |
| `CombinedLandmarkLoss` | Combina las tres: `total = wing + alpha*central + beta*symmetry` |

### Parametros de Loss

| Parametro | Valor | Constante |
|-----------|-------|-----------|
| Wing omega | 10.0 px | `DEFAULT_WING_OMEGA` |
| Wing epsilon | 2.0 px | `DEFAULT_WING_EPSILON` |
| Symmetry margin | 6.0 px | `DEFAULT_SYMMETRY_MARGIN` |
| Central weight (alpha) | 1.0 | `DEFAULT_CENTRAL_WEIGHT` |
| Symmetry weight (beta) | 0.5 | `DEFAULT_SYMMETRY_WEIGHT` |

## Two-Phase Training

**Archivo**: `src_v2/training/trainer.py` - Clase `LandmarkTrainer`

El entrenamiento se divide en dos fases para aprovechar las features pretrained de ImageNet:

### Phase 1: Cabeza congelada

Solo se entrena la cabeza de regresion (head). El backbone ResNet-18 permanece congelado.

| Parametro | Valor | Constante |
|-----------|-------|-----------|
| Epochs | 15 | `DEFAULT_PHASE1_EPOCHS` |
| Learning rate | 1e-3 | `DEFAULT_PHASE1_LR` |
| Patience (early stopping) | 5 | Config |
| Optimizer | Adam | - |

### Phase 2: Fine-tuning completo

Se descongelan todas las capas. El backbone usa un learning rate menor que la cabeza.

| Parametro | Valor | Constante |
|-----------|-------|-----------|
| Epochs | 100 | `DEFAULT_PHASE2_EPOCHS` |
| Backbone LR | 2e-5 | `DEFAULT_PHASE2_BACKBONE_LR` |
| Head LR | 2e-4 | `DEFAULT_PHASE2_HEAD_LR` |
| Patience (early stopping) | 15 | Config |
| Optimizer | Adam con parameter groups diferenciados |

```python
# Differential learning rates (trainer.py):
param_groups = [
    {'params': backbone_params, 'lr': 2e-5},   # Backbone (conservador)
    {'params': head_params, 'lr': 2e-4},        # Head (agresivo)
]
```

## Data Augmentation

**Archivo**: `src_v2/data/transforms.py`

### Transformaciones de Entrenamiento (`TrainTransform`)

| Transformacion | Parametro | Valor | Constante |
|----------------|-----------|-------|-----------|
| CLAHE | clip_limit | 2.0 | `DEFAULT_CLAHE_CLIP_LIMIT` |
| CLAHE | tile_size | **4** | `DEFAULT_CLAHE_TILE_SIZE` |
| Horizontal flip | probabilidad | 0.5 | `DEFAULT_FLIP_PROB` |
| Rotacion | grados max | +-10 | `DEFAULT_ROTATION_DEGREES` |
| Normalizacion | mean, std | ImageNet | `IMAGENET_MEAN`, `IMAGENET_STD` |

**Nota critica sobre flip**: Cuando se aplica flip horizontal, los landmarks se reflejan en X (`x' = 1 - x`) y los pares simetricos se intercambian (L3<->L4, L5<->L6, etc.). Esto es implementado en `TrainTransform` y es esencial para que el modelo aprenda correctamente.

**Nota sobre CLAHE**: `tile_size=4` produce mejores resultados que `tile_size=8` (validado experimentalmente). CLAHE mejora el contraste local de la radiografia.

### Transformaciones de Validacion (`ValTransform`)

Solo aplica CLAHE (si esta habilitado) y normalizacion ImageNet. Sin augmentation.

## Dataset

**Archivo**: `src_v2/data/dataset.py`

### `LandmarkDataset`

Carga radiografias con sus landmarks ground truth desde el CSV:

- Lee imagen en grayscale desde disco
- Redimensiona a 224x224 (desde 299x299 original)
- Aplica transformaciones (CLAHE, augmentations)
- Normaliza landmarks a [0, 1] dividiendo por 224
- Retorna `(imagen_tensor, landmarks_tensor, metadata_dict)`

### `create_dataloaders()`

Crea DataLoaders para train/val/test con splits estratificados por clase:

```python
create_dataloaders(
    csv_path="data/coordenadas/coordenadas_maestro.csv",
    image_dir="data/dataset/COVID-19_Radiography_Dataset",
    split_ratios=(0.75, 0.125, 0.125),  # train/val/test
    split_seed=42,  # Reproducibilidad
    batch_size=16,
    ...
)
```

## Callbacks

**Archivo**: `src_v2/training/callbacks.py`

| Callback | Descripcion |
|----------|-------------|
| `EarlyStopping` | Detiene entrenamiento si `val_loss` no mejora por `patience` epochs |
| `ModelCheckpoint` | Guarda el mejor modelo basado en `val_loss` |
| `LRSchedulerCallback` | Wrapper para learning rate schedulers |

## Comando de Entrenamiento

```bash
python -m src_v2 train \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --output-dir checkpoints/mi_modelo \
  --config configs/landmarks_train_base.json \
  --seed 123
```

### Config: `configs/landmarks_train_base.json`

```json
{
  "batch_size": 16,
  "phase1_epochs": 15,
  "phase2_epochs": 100,
  "phase1_lr": 0.001,
  "phase2_backbone_lr": 0.00002,
  "phase2_head_lr": 0.0002,
  "phase1_patience": 5,
  "phase2_patience": 15,
  "flip_prob": 0.5,
  "rotation": 10.0,
  "clahe": true,
  "clahe_clip": 2.0,
  "clahe_tile": 4,
  "loss": "wing",
  "coord_attention": true,
  "deep_head": true,
  "hidden_dim": 768,
  "dropout": 0.3,
  "tta": true,
  "num_workers": 4
}
```

## Los 4 Modelos del Ensemble

Se entrenan 4 modelos identicos variando unicamente la seed:

| Modelo | Seed | Checkpoint final |
|--------|------|-----------------|
| 1 | 123 | `checkpoints/ensemble_seed123/final_model.pt` |
| 2 | 321 | `checkpoints/ensemble_seed321/final_model.pt` |
| 3 | 111 | `checkpoints/ensemble_seed111/final_model.pt` |
| 4 | 666 | `checkpoints/ensemble_seed666/final_model.pt` |

La seed afecta: inicializacion de pesos, orden de datos, augmentations aleatorias. Al promediar los 4 modelos, se reduce la varianza de las predicciones.

## Evaluacion Individual

```bash
python -m src_v2 evaluate \
  --checkpoint checkpoints/ensemble_seed123/final_model.pt \
  --csv data/coordenadas/coordenadas_maestro.csv \
  --image-dir data/dataset/COVID-19_Radiography_Dataset \
  --tta
```

Resultado tipico de un modelo individual: ~4.04 px (mejor individual, seed456).

## Normalizacion de Coordenadas

**Importante**: Durante el entrenamiento, los landmarks se normalizan a [0, 1] dividiendo por el tamano de imagen (224). Durante la evaluacion, se desnormalizan multiplicando por 224 para obtener error en pixeles. La funcion `compute_pixel_error()` en `src_v2/evaluation/metrics.py` maneja esta desnormalizacion.

## Formato del Checkpoint

Cada `final_model.pt` contiene:

```python
{
    'model_state_dict': ...,       # Pesos del modelo
    'optimizer_state_dict': ...,   # Estado del optimizador
    'epoch': int,                  # Epoca del mejor modelo
    'metrics': {                   # Metricas en val
        'val_loss': float,
        'val_error_px': float,
    },
    'best_score': float,
}
```

La funcion `detect_architecture_from_checkpoint()` en `scripts/predict_landmarks_dataset.py` puede inferir la arquitectura (coord_attention, deep_head, hidden_dim) directamente de los pesos del checkpoint.

[Siguiente: Prediccion de Landmarks (Ensemble) ->](04_prediccion_landmarks.md)
