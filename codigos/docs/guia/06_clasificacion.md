# 06 - Clasificacion COVID-19

[Volver al indice](README.md) | [Anterior: Warping](05_warping.md) | [Siguiente: Arquitectura](07_arquitectura.md)

## Objetivo

Entrenar y evaluar un clasificador ResNet-18 sobre las imagenes warped (normalizadas geometricamente) para clasificar radiografias en 3 categorias: COVID-19, Normal y Neumonia Viral.

## Arquitectura: ImageClassifier

**Archivo**: `src_v2/models/classifier.py`

```
Input: Imagen warped 96x96 (grayscale → RGB)
        │
        ▼
  ResNet-18 Backbone (pretrained ImageNet)
  ├── conv1 → bn1 → relu → maxpool
  ├── layer1 (64 canales)
  ├── layer2 (128 canales)
  ├── layer3 (256 canales)
  └── layer4 (512 canales)
        │
        ▼
  Average Pooling → vector 512-dim
        │
        ▼
  Classifier Head
  └── Linear(512 → 3) → Softmax
        │
        ▼
  Output: 3 probabilidades [COVID, Normal, Viral_Pneumonia]
```

### Clases

Definidas en `src_v2/constants.py`:

```python
CATEGORIES = ['COVID', 'Normal', 'Viral_Pneumonia']
NUM_CLASSES = 3
```

## Entrenamiento

### Loss: CrossEntropyLoss con Class Weights

Se usa CrossEntropyLoss con pesos por clase para compensar desbalance:

```python
DEFAULT_CATEGORY_WEIGHTS = {
    'COVID': 2.0,           # Mas peso (clase critica)
    'Normal': 1.0,          # Peso base
    'Viral_Pneumonia': 1.2  # Peso intermedio
}
```

El flag `use_class_weights: true` en el config activa este balanceo.

### Optimizer y Scheduler

| Parametro | Valor | Config key |
|-----------|-------|------------|
| Optimizer | Adam | - |
| Learning rate | 1e-4 | `lr` |
| Epochs maximos | 50 | `epochs` |
| Batch size | 32 | `batch_size` |
| Early stopping patience | 10 | `patience` |
| Seed | 42 | `seed` |

### Transformaciones

**Archivo**: `src_v2/models/classifier.py::get_classifier_transforms()`

| Transformacion | Train | Val/Test |
|----------------|-------|----------|
| Resize a 96x96 | Si | Si |
| RandomHorizontalFlip | Si | No |
| RandomRotation(10) | Si | No |
| Grayscale → RGB (3 canales) | Si | Si |
| Normalizacion ImageNet | Si | Si |

## Comando de Entrenamiento

```bash
python -m src_v2 train-classifier \
  --config configs/classifier_warped_base.json
```

### Config: `configs/classifier_warped_base.json`

```json
{
  "data_dir": "outputs/warped_lung_best/session_warping",
  "backbone": "resnet18",
  "epochs": 50,
  "batch_size": 32,
  "lr": 0.0001,
  "patience": 10,
  "use_class_weights": true,
  "output_dir": "outputs/classifier_warped_lung_best",
  "seed": 42
}
```

### Parametros CLI

| Parametro | Descripcion | Default |
|-----------|-------------|---------|
| `--config` | JSON con configuracion | None |
| `--data-dir` | Dataset warped (ImageFolder) | Del config |
| `--backbone` | Arquitectura (resnet18, efficientnet_b0, densenet121) | resnet18 |
| `--epochs` | Epochs maximos | 50 |
| `--batch-size` | Batch size | 32 |
| `--lr` | Learning rate | 1e-4 |
| `--patience` | Early stopping patience | 10 |
| `--use-class-weights` | Activar pesos por clase | True |
| `--output-dir` | Directorio de salida | Del config |
| `--seed` | Seed para reproducibilidad | 42 |

## Evaluacion

### Evaluacion Simple

```bash
python -m src_v2 evaluate-classifier \
  outputs/classifier_warped_lung_best/best_classifier.pt \
  --data-dir outputs/warped_lung_best/session_warping \
  --split test
```

### Resultados Validados

Fuente: `GROUND_TRUTH.json`, clave `classification.datasets.warped_lung_best`

| Metrica | Valor |
|---------|-------|
| Accuracy | **98.05%** |
| F1-macro | **97.12%** |
| F1-weighted | 98.04% |
| Fill rate | 47% |
| Preprocessing | Grayscale + CLAHE |

### Cross-Validation 5-Fold

```bash
python -m src_v2 cross-validate-classifier \
  --data-dir outputs/warped_lung_best/session_warping \
  --backbone resnet18 \
  --folds 5 \
  --seed 42 \
  --output-dir outputs/classifier_cv
```

Fuente: `GROUND_TRUTH.json`, clave `classification.cross_validation`

| Metrica | Valor |
|---------|-------|
| Accuracy media | **98.60%** |
| Accuracy std | 0.26% |
| F1-macro media | 98.00% |
| F1-macro std | 0.36% |
| Folds | 5 |
| Seed | 42 |

### Ensemble de Clasificadores (CV)

Fuente: `GROUND_TRUTH.json`, clave `classification.classifier_ensemble_cv`

| Variante | Accuracy | F1-macro |
|----------|----------|----------|
| Baseline (sin TTA) | 98.10% | 97.03% |
| Con TTA | **98.26%** | 97.12% |

Configuracion del ensemble de clasificadores: `configs/ensemble_classifier.json`

## Output del Entrenamiento

```
outputs/classifier_warped_lung_best/
├── best_classifier.pt          # Mejor modelo (val accuracy)
├── training_log.json           # Metricas por epoca
├── training_curves.png         # Graficas loss/accuracy
└── sweeps_2026-01-12/          # Sweeps de hiperparametros
    └── lr2e-4_seed321_on/      # Mejor sweep
        └── best_classifier.pt
```

## Formato del Checkpoint del Clasificador

```python
{
    'model_state_dict': ...,
    'optimizer_state_dict': ...,
    'epoch': int,
    'val_accuracy': float,
    'val_f1_macro': float,
    'classes': ['COVID', 'Normal', 'Viral_Pneumonia'],
    'backbone': 'resnet18',
}
```

## Evaluacion del Ensemble de Clasificadores

```bash
python -m src_v2 evaluate-classifier-ensemble \
  --config configs/ensemble_classifier.json \
  --data-dir outputs/warped_lung_best/session_warping \
  --split test
```

## Prediccion Individual

Para clasificar una imagen individual (requiere pipeline completo: landmarks + warping + clasificacion):

```bash
python -m src_v2 classify \
  path/a/imagen.png \
  --classifier-checkpoint outputs/classifier_warped_lung_best/best_classifier.pt \
  --landmark-checkpoint checkpoints/ensemble_seed123/final_model.pt
```

## Conexion con el Pipeline

```
Paso 4 (Warping)                    Paso 5 (Clasificacion)
outputs/warped_lung_best/  ──────►  train-classifier
session_warping/                         │
├── train/                               ▼
│   ├── COVID/              best_classifier.pt
│   ├── Normal/                          │
│   └── Viral_Pneumonia/                 ▼
├── val/                    evaluate-classifier
└── test/                   ──────► 98.05% accuracy
```

[Siguiente: Arquitectura (Referencia de Codigo) ->](07_arquitectura.md)
