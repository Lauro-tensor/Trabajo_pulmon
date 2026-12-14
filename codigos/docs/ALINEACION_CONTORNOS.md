# Alineación pulmonar densa por contornos (U-Net + Thin-Plate Spline)

## Motivación

El warping original (`src_v2/processing/warp.py`) lleva cada radiografía a la
forma canónica con **15 landmarks** y una transformación **afín por triángulo**
(Delaunay). Entre landmarks la deformación es lineal a trozos, así que las
curvas reales del pulmón (ápice, senos costofrénicos, cúpula diafragmática,
borde cardiaco) no quedan alineadas, y en los bordes de los triángulos aparecen
quiebres. La segmentación, en cambio, describe el pulmón como lo revisa un
especialista: su contorno completo.

## Método

1. **Segmentación** (`src_v2/models/lung_unet.py`): U-Net con encoder
   ResNet-18 inicializado con el backbone del modelo de landmarks
   (`ensemble_seed123`), 3 clases (fondo, pulmón izquierdo de la imagen, pulmón
   derecho de la imagen). Misma receta de entrada que el ensemble (224×224,
   CLAHE 2.0/4, normalización ImageNet) y TTA con flip horizontal.
   Entrenada 30 épocas en CPU (~32 min) con 492 pares Montgomery+Shenzhen.
   Pesos: `checkpoints/lung_unet/lung_unet_best.pt` (float16, 29 MB).
2. **Contorno denso con correspondencia anatómica**
   (`src_v2/processing/contour_align.py`): por pulmón se detectan 3 anclas
   (ápice, seno costofrénico lateral, esquina medial inferior) y cada tramo se
   remuestrea por longitud de arco: 40 puntos ápice→seno lateral, 20 sobre el
   diafragma, 40 por el borde medial/cardiaco. Total 2×100 puntos que se
   corresponden entre pacientes.
3. **Forma canónica**: GPA (el mismo `gpa_iterative` del proyecto) sobre los
   contornos de las máscaras manuales de entrenamiento →
   `configs/canonical_contour_gpa.json`.
4. **Warping Thin-Plate Spline**: deformación suave (C¹) que lleva los 200
   puntos canónicos a los del paciente, con un marco exterior que sigue una
   similaridad global (el fuera del tórax no se distorsiona). Si aparece un
   pliegue (Jacobiano ≤ 0) el TPS se regulariza automáticamente ×10 hasta
   eliminarlo, así los casos difíciles (derrame, segmentación con esquinas
   agudas) degradan de forma suave.
5. **Refinamiento opcional Demons difeomórfico** (SimpleITK) entre la máscara
   predicha ya alineada y la canónica, para el detalle fino de la curva.

## Evaluación (split test, 141 imágenes: 28 Montgomery + 113 Shenzhen)

Las transformaciones se calculan **solo con predicciones** (landmarks
predichos o máscara predicha por la U-Net). Las máscaras manuales del test solo
se deforman con esa transformación para medir qué tan bien quedan superpuestos
los pulmones reales en el espacio canónico. Las métricas no dependen de la forma
canónica de cada método:

- **Dice atlas**: Dice de cada pulmón alineado contra el atlas *leave-one-out*
  (mayoría de los otros 140 pulmones alineados).
- **ASSD / HD95 atlas**: distancia media / percentil 95 entre contornos (px, en 224×224).
- **Banda de incertidumbre**: área con 0.1 < p(pulmón) < 0.9 en el mapa
  promedio, relativa al área pulmonar (menor = mejor superposición).
- **Pliegues**: % de píxeles con Jacobiano ≤ 0.

| Método | Dice atlas | ASSD (px) | HD95 (px) | Banda incert. | Pliegues | ms/imagen* |
|---|---|---|---|---|---|---|
| 15 landmarks + afín por triángulos (**original**) | 0.819 ± 0.080 | 6.62 | 15.99 | 1.12 | 0 % | 2 |
| 15 landmarks, forma canónica centrada | 0.905 ± 0.038 | 3.35 | 9.71 | 0.57 | 0 % | 2 |
| Contorno, solo similaridad | 0.884 ± 0.049 | 4.42 | 10.85 | 0.71 | 0 % | 1 |
| **Contorno + TPS** (recomendado) | **0.963 ± 0.022** | **1.33** | **4.73** | **0.21** | **0 %** | 31 |
| Contorno + TPS + Demons | **0.965 ± 0.021** | **1.25** | **4.58** | **0.19** | 0.007 % | 381 |

\* Solo el warping, CPU. Más la segmentación (~90 ms/imagen en CPU, con TTA) o
la predicción de landmarks del ensemble (~145 ms/imagen, 4 modelos con TTA).

Por fuente (Dice atlas / ASSD px): original Montgomery 0.768 / 8.37,
Shenzhen 0.832 / 6.18; contorno+TPS Montgomery 0.974 / 0.90, Shenzhen 0.960 / 1.43.

La U-Net obtiene Dice 0.964 ± 0.026 por pulmón contra las máscaras manuales en test.

Notas:

- El pipeline original recoloca la forma canónica en el centroide de los
  landmarks de cada imagen (`generate-dataset`), es decir, no normaliza la
  posición. La fila "centrada" aísla ese efecto: incluso corrigiéndolo, el
  TPS sobre contornos reduce la distancia de contorno de 3.4 a 1.3 px.
- "Contorno, solo similaridad" muestra que la ganancia viene de la deformación
  no rígida que sigue la curva, no solo de usar la segmentación.
- Demons aporta poco (+0.002 Dice) a 12× el costo; queda como opción.

Figuras en `docs/resultados_alineacion_contorno/`:
`mapas_promedio.png` (probabilidad de pulmón y radiografía promedio alineadas;
más nítido = mejor alineado), `ejemplos_test.png`, `formas_canonicas.png`.

## Limitaciones

- La forma canónica nueva se estimó con Montgomery+Shenzhen (adultos, PA). Para
  el dataset COVID-19 (299×299, encuadre más cerrado) conviene revisar algunos
  casos o reestimar la canónica con máscaras de ese dataset.
- Cuando la patología oculta parte del pulmón (derrame, consolidación densa),
  la U-Net segmenta lo visible y el especialista lo que anatómicamente es
  pulmón; ahí la alineación sigue lo visible.
- La U-Net se entrenó solo 30 épocas en CPU; con GPU y más datos (p. ej. JSRT)
  la segmentación y por tanto la alineación pueden mejorar.

## Reproducir

```bash
pip install -r requirements.txt   # incluye SimpleITK (solo para --demons)

# 1) Cache 224x224 + split (train 492 / val 71 / test 141, semilla 42)
python scripts/build_lung_cache.py --data-root /ruta/datos_pulmones

# 2) U-Net (CPU ~30 min); inicializa el encoder con el modelo de landmarks
python scripts/train_lung_unet.py --epochs 30

# 3) Comparación completa (forma canónica, métricas y figuras)
python scripts/compare_lung_alignment.py

# 4) Alinear cualquier carpeta de radiografías
python scripts/align_lungs_contour.py --input-dir data/dataset --output-dir outputs/warped_contour
#    (agregar --demons para el refinamiento difeomórfico)
```

Uso desde código:

```python
from src_v2.models.lung_unet import LungSegmenter
from src_v2.processing.contour_align import mask_to_contour_shape, tps_warp
seg = LungSegmenter("checkpoints/lung_unet/lung_unet_best.pt").predict([img224])[0]
warp = tps_warp(mask_to_contour_shape(seg), canonical)   # canonical: (200, 2)
aligned = warp.apply(img224)
```
