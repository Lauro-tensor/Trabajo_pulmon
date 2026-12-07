# 02 - Forma Canonica (GPA)

[Volver al indice](README.md) | [Anterior: Configuracion](01_configuracion.md) | [Siguiente: Entrenamiento Landmarks](03_entrenamiento_landmarks.md)

## Objetivo

Calcular la **forma canonica** de los pulmones: la forma promedio alineada de los 15 landmarks, que servira como template de destino para el warping. Tambien se calcula la **triangulacion de Delaunay** necesaria para el warping piecewise affine.

## Teoria: Generalized Procrustes Analysis (GPA)

GPA es un algoritmo iterativo que alinea un conjunto de formas (conjuntos de puntos) minimizando la suma de distancias al cuadrado respecto a una forma media:

```
Para cada iteracion:
  1. CENTRAR: Mover cada forma para que su centroide este en el origen
  2. ESCALAR: Normalizar cada forma a norma unitaria
  3. ROTAR: Rotar cada forma para minimizar distancia a la media actual (SVD)
  4. MEDIA: Calcular nueva forma media como promedio de las formas alineadas
  5. REPETIR hasta convergencia
```

La rotacion optima se obtiene via SVD (Singular Value Decomposition):
- Dada forma `X` y media `M`, calcular `M^T X = U S V^T`
- Rotacion optima: `R = V U^T`

## Estructura de los 15 Landmarks

Los landmarks definen el **contorno** de los pulmones, NO son puntos anatomicos especificos. Fueron colocados manualmente para dibujar la silueta pulmonar.

```
        L1 (eje superior)
       / \
     L12   L13        t=0.00  (zona superior)
     |  L9  |          t=0.25
     L3     L4
     |  L10 |          t=0.50
     L5     L6
     |  L11 |          t=0.75
     L7     L8
     L14   L15        t=1.00  (zona inferior)
       \ /
        L2 (eje inferior)
```

### Eje Central (5 puntos)

| Landmark | Indice (0-based) | Posicion t | Descripcion |
|----------|-----------------|------------|-------------|
| L1 | 0 | 0.00 | Punto superior del eje |
| L9 | 8 | 0.25 | Cuarto superior |
| L10 | 9 | 0.50 | Punto medio |
| L11 | 10 | 0.75 | Cuarto inferior |
| L2 | 1 | 1.00 | Punto inferior del eje |

Definidos en `src_v2/constants.py`:
- `AXIS_LANDMARKS = [0, 1]` (L1, L2)
- `CENTRAL_LANDMARKS = [8, 9, 10]` (L9, L10, L11)

### 5 Pares Simetricos

| Par | Izquierdo | Derecho | Zona | Indices (0-based) |
|-----|-----------|---------|------|--------------------|
| 1 | L3 | L4 | Superior (t=0.25) | (2, 3) |
| 2 | L5 | L6 | Media (t=0.50) | (4, 5) |
| 3 | L7 | L8 | Inferior (t=0.75) | (6, 7) |
| 4 | L12 | L13 | Borde superior (t=0.00) | (11, 12) |
| 5 | L14 | L15 | Esquinas inferiores (t=1.00) | (13, 14) |

Definidos en `src_v2/constants.py`:
```python
SYMMETRIC_PAIRS = [
    (2, 3),   # L3-L4
    (4, 5),   # L5-L6
    (6, 7),   # L7-L8
    (11, 12), # L12-L13
    (13, 14), # L14-L15
]
```

## Archivos Clave

### `src_v2/processing/gpa.py`

| Funcion | Descripcion |
|---------|-------------|
| `gpa_iterative(shapes, max_iter, tol)` | Ejecuta GPA iterativo. Recibe array (N, 15, 2), retorna forma media alineada y formas alineadas individuales |
| `compute_delaunay_triangulation(points)` | Calcula triangulacion de Delaunay sobre la forma canonica. Retorna lista de tripletas de indices |
| `align_shape_to_reference(shape, reference)` | Alinea una forma individual a una referencia via Procrustes (centrado + escala + rotacion SVD) |
| `center_shape(shape)` | Centra una forma en el origen (resta centroide) |
| `scale_shape(shape)` | Normaliza a norma unitaria |

### `src_v2/constants.py`

Constantes relevantes para este paso:

```python
NUM_LANDMARKS = 15
NUM_COORDINATES = 30  # 15 * 2
SYMMETRIC_PAIRS = [(2,3), (4,5), (6,7), (11,12), (13,14)]
CENTRAL_LANDMARKS = [8, 9, 10]  # L9, L10, L11
AXIS_LANDMARKS = [0, 1]  # L1, L2
LANDMARK_NAMES = ['L1', 'L2', 'L3', ..., 'L15']
```

## Comando

```bash
python -m src_v2 compute-canonical \
  data/coordenadas/coordenadas_maestro.csv \
  --output-dir outputs/shape_analysis \
  --visualize
```

### Parametros

| Parametro | Descripcion | Default |
|-----------|-------------|---------|
| `csv_path` (argumento) | CSV con coordenadas ground truth | Requerido |
| `--output-dir` | Directorio de salida | `outputs/shape_analysis` |
| `--visualize` | Generar visualizaciones PNG | `False` |

## Input

**`data/coordenadas/coordenadas_maestro.csv`**

CSV con 957 filas (una por imagen etiquetada). Columnas:
- `image_name`: Nombre del archivo de imagen
- `L1_x`, `L1_y`, `L2_x`, `L2_y`, ..., `L15_x`, `L15_y`: Coordenadas en espacio 299x299

## Output

El comando genera dos archivos JSON en el directorio de salida:

### `canonical_shape_gpa.json`

```json
{
  "canonical_shape": [[x1, y1], [x2, y2], ..., [x15, y15]],
  "num_landmarks": 15,
  "method": "gpa_iterative",
  "num_shapes_aligned": 957
}
```

Contiene la forma media normalizada resultado de GPA. Estos 15 puntos (x, y) definen la posicion "ideal" de cada landmark.

### `canonical_delaunay_triangles.json`

```json
{
  "triangles": [[0, 2, 8], [0, 8, 11], ...],
  "num_triangles": N,
  "source": "scipy.spatial.Delaunay"
}
```

Lista de triangulos, donde cada triangulo es una tripleta de indices de landmarks (0-based). Estos triangulos definen las regiones para el warping piecewise affine en el Paso 4.

## Flujo Interno

```
coordenadas_maestro.csv
        │
        ▼
  Leer CSV → array (957, 15, 2)
        │
        ▼
  gpa_iterative()
  ├── Centrar cada forma
  ├── Escalar a norma unitaria
  ├── Iterar:
  │   ├── Calcular media
  │   ├── Rotar cada forma a la media (SVD)
  │   └── Verificar convergencia
  └── Retornar forma media
        │
        ▼
  compute_delaunay_triangulation(forma_media)
        │
        ▼
  Guardar canonical_shape_gpa.json
  Guardar canonical_delaunay_triangles.json
  (Opcional: generar visualizacion PNG)
```

[Siguiente: Entrenamiento de Landmarks ->](03_entrenamiento_landmarks.md)
