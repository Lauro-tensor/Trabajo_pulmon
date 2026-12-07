# 05 - Warping (Normalizacion Geometrica)

[Volver al indice](README.md) | [Anterior: Prediccion Landmarks](04_prediccion_landmarks.md) | [Siguiente: Clasificacion](06_clasificacion.md)

## Objetivo

Deformar cada radiografia para que sus landmarks coincidan con la forma canonica (Paso 1), eliminando la variabilidad anatomica entre pacientes. El resultado es un dataset "normalizado geometricamente" donde las estructuras pulmonares estan alineadas.

## Teoria: Piecewise Affine Warping

El warping piecewise affine funciona dividiendo la imagen en triangulos (via triangulacion de Delaunay) y aplicando una transformacion afin independiente a cada triangulo:

```
Para cada triangulo en la triangulacion de Delaunay:
  1. Tomar los 3 vertices del triangulo en la imagen FUENTE (landmarks predichos)
  2. Tomar los 3 vertices correspondientes en el DESTINO (forma canonica)
  3. Calcular la transformacion afin 2D que mapea fuente → destino
  4. Aplicar la transformacion a todos los pixeles dentro del triangulo
```

Una transformacion afin 2D preserva lineas rectas y paralelismo. Se define por 6 parametros (2x3 matrix) que mapean 3 puntos fuente a 3 puntos destino exactamente.

```
┌ x' ┐   ┌ a b tx ┐ ┌ x ┐
│    │ = │         │ │   │
└ y' ┘   └ c d ty ┘ └ y ┘
                     └ 1 ┘
```

### Ventaja del enfoque piecewise

Al dividir en triangulos, cada region de la imagen se deforma independientemente. Esto permite deformaciones no lineales globales (curvaturas, expansiones locales) manteniendo continuidad en los bordes de los triangulos.

## Margin Scale: Expansion desde Centroide

Antes del warping, los landmarks se expanden ligeramente desde su centroide para capturar un poco mas de estructura pulmonar alrededor del contorno:

```
landmark_expandido = centroide + margin_scale * (landmark - centroide)
```

| Parametro | Valor optimo | Constante |
|-----------|-------------|-----------|
| `margin_scale` | **1.05** | `OPTIMAL_MARGIN_SCALE` |

- **1.05** = 5% de expansion desde el centroide
- Encontrado via grid search (Session 25, comando `optimize-margin`)
- Grid evaluado: [1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]
- **1.05 minimiza error** de warping balanceando inclusion de estructura vs artefactos

**Archivo**: `src_v2/processing/warp.py::scale_landmarks_from_centroid()`

```python
def scale_landmarks_from_centroid(landmarks, scale=1.05):
    centroid = landmarks.mean(axis=0)
    return centroid + scale * (landmarks - centroid)
```

## use_full_coverage

El parametro `use_full_coverage` controla si se usa un marco rectangular completo como destino del warping:

| Valor | Comportamiento |
|-------|---------------|
| `false` (recomendado) | Solo warpea los triangulos definidos por landmarks. Zonas fuera quedan negras |
| `true` | Agrega puntos en las esquinas de la imagen para cubrir toda el area |

**Valor validado**: `use_full_coverage=false` produce mejor clasificacion que `true` (validado en GROUND_TRUTH.json: warped_lung_best usa `false`).

## Archivos Clave

### `src_v2/processing/warp.py`

| Funcion | Descripcion |
|---------|-------------|
| `piecewise_affine_warp(image, src_points, dst_points, triangles, output_size)` | Funcion principal de warping. Aplica transformacion afin por triangulo usando `cv2.warpAffine` |
| `scale_landmarks_from_centroid(landmarks, scale)` | Expande landmarks desde centroide por factor `scale` |
| `compute_fill_rate(image)` | Calcula porcentaje de pixeles no-negros (metrica de cobertura) |

### `piecewise_affine_warp()` - Detalle

```python
def piecewise_affine_warp(
    image,          # Imagen fuente (numpy array)
    src_points,     # Landmarks predichos (15, 2) en pixeles
    dst_points,     # Forma canonica (15, 2) escalada al output
    triangles,      # Lista de tripletas de indices
    output_size,    # Tamano de imagen de salida (96)
):
    # Para cada triangulo:
    #   1. Extraer vertices fuente y destino
    #   2. Calcular bounding box del triangulo destino
    #   3. Crear mascara del triangulo destino
    #   4. Calcular matriz afin: cv2.getAffineTransform(src_tri, dst_tri)
    #   5. Warpear region: cv2.warpAffine(image, M, size)
    #   6. Copiar pixeles warpeados donde la mascara es activa
```

## Comando

```bash
python -m src_v2 generate-dataset --config configs/warping_best.json
```

### Config: `configs/warping_best.json`

```json
{
  "input_dir": "data/dataset",
  "output_dir": "outputs/warped_lung_best/session_warping",
  "predictions": "outputs/landmark_predictions/session_warping/predictions.npz",
  "canonical": "outputs/shape_analysis_validation/canonical_shape_gpa.json",
  "triangles": "outputs/shape_analysis_validation/canonical_delaunay_triangles.json",
  "margin": 1.05,
  "output_size": 96,
  "splits": "0.75,0.125,0.125",
  "seed": 42,
  "clahe": true,
  "clahe_clip": 2.0,
  "clahe_tile": 4,
  "use_full_coverage": false,
  "tta": true,
  "classes": "COVID,Normal,Viral Pneumonia"
}
```

### Parametros Clave

| Parametro | Valor | Descripcion |
|-----------|-------|-------------|
| `predictions` | `.npz` del Paso 3 | Cache de landmarks predichos |
| `canonical` | JSON del Paso 1 | Forma canonica GPA |
| `triangles` | JSON del Paso 1 | Triangulacion de Delaunay |
| `margin` | 1.05 | Expansion desde centroide |
| `output_size` | 96 | Tamano de imagen de salida (px) |
| `splits` | 0.75,0.125,0.125 | Train/Val/Test |
| `seed` | 42 | Reproducibilidad de splits |
| `use_full_coverage` | false | Sin marco rectangular |

## Input

1. **Imagenes originales**: `data/dataset/COVID-19_Radiography_Dataset/` (~15,153 imagenes)
2. **Predicciones**: `outputs/landmark_predictions/session_warping/predictions.npz` (del Paso 3)
3. **Forma canonica**: `outputs/shape_analysis_validation/canonical_shape_gpa.json` (del Paso 1)
4. **Triangulacion**: `outputs/shape_analysis_validation/canonical_delaunay_triangles.json` (del Paso 1)

## Output

Dataset en formato ImageFolder compatible con PyTorch:

```
outputs/warped_lung_best/session_warping/
├── train/
│   ├── COVID/
│   │   ├── COVID-1.png       # 96x96 grayscale
│   │   ├── COVID-2.png
│   │   └── ...
│   ├── Normal/
│   └── Viral_Pneumonia/
├── val/
│   ├── COVID/
│   ├── Normal/
│   └── Viral_Pneumonia/
├── test/
│   ├── COVID/
│   ├── Normal/
│   └── Viral_Pneumonia/
└── images.csv               # Mapeo imagen → clase → split
```

Cada imagen es de **96x96 pixeles**, grayscale, con CLAHE aplicado. Las regiones fuera de los triangulos de Delaunay son negras (fill_rate ~47%).

## Flujo Interno

```
1. Cargar forma canonica y triangulacion (Paso 1)
2. Cargar predicciones NPZ (Paso 3)
3. Escalar forma canonica al output_size (96x96)
4. Para cada imagen:
   a. Cargar imagen original
   b. Buscar landmarks predichos en el NPZ
   c. Aplicar CLAHE
   d. Expandir landmarks con margin_scale=1.05
   e. piecewise_affine_warp(imagen, landmarks_expandidos, canonica_escalada, triangulos, 96)
   f. Guardar imagen warped en directorio correspondiente (train/val/test + clase)
5. Crear splits estratificados con seed=42
6. Guardar images.csv con metadata
```

## Verificacion

```bash
# Verificar alineacion del dataset warped
python scripts/verify_landmark_viz_dataset.py
```

## Fill Rate

El fill rate mide que porcentaje de la imagen warped tiene contenido (pixeles no-negros):

| Dataset | Fill Rate | Configuracion |
|---------|-----------|---------------|
| warped_lung_best | ~47% | `use_full_coverage=false`, `margin=1.05` |

Un fill rate de ~47% es normal con `use_full_coverage=false`, ya que solo se warpean las regiones cubiertas por triangulos de Delaunay.

[Siguiente: Clasificacion ->](06_clasificacion.md)
