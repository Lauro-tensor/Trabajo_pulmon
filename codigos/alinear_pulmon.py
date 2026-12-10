"""
Alineación pulmonar (Lung Alignment) de una radiografía de tórax nueva.

Pipeline (reutiliza las funciones de src_v2):
    1. Forma canónica: se carga outputs/shape_analysis/canonical_shape_gpa.json;
       si no existe, se calcula con GPA (src_v2.processing.gpa) a partir de
       data/coordenadas/coordenadas_maestro.csv y se guarda para la próxima vez.
    2. Landmarks: ensemble de 4 ResNet-18 (configs/ensemble_best.json) con
       CLAHE + TTA (flip horizontal) predice los 15 landmarks de la imagen.
    3. Warping: los landmarks se expanden desde su centroide (margen 1.05) y
       src_v2.processing.warp.piecewise_affine_warp lleva la imagen a la forma
       canónica.

Uso:
    python alinear_pulmon.py ruta/imagen.png
    python alinear_pulmon.py ruta/imagen.png -o salida.png --comparacion
    python alinear_pulmon.py carpeta_imagenes/ -o carpeta_salida/

Requisitos: torch, torchvision, numpy, scipy, opencv-python, pandas
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # acentos correctos en la consola de Windows

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src_v2.constants import SYMMETRIC_PAIRS  # noqa: E402
from src_v2.models.resnet_landmark import create_model  # noqa: E402
from src_v2.processing.gpa import (  # noqa: E402
    compute_delaunay_triangulation,
    gpa_iterative,
    scale_canonical_to_image,
)
from src_v2.processing.warp import (  # noqa: E402
    compute_fill_rate,
    piecewise_affine_warp,
    scale_landmarks_from_centroid,
)

# Parámetros validados (GROUND_TRUTH.json / src_v2/gui/config.py)
IMAGE_SIZE = 224
CLAHE_CLIP = 2.0
CLAHE_TILE = 4
MARGIN_SCALE = 1.05
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CANONICAL_JSON = ROOT / "outputs/shape_analysis/canonical_shape_gpa.json"
COORDS_CSV = ROOT / "data/coordenadas/coordenadas_maestro.csv"
ENSEMBLE_JSON = ROOT / "configs/ensemble_best.json"
EXTENSIONES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# 1. Forma canónica (GPA)
# ---------------------------------------------------------------------------
def cargar_forma_canonica() -> np.ndarray:
    """Devuelve la forma canónica (15, 2) en píxeles de una imagen 224x224."""
    if CANONICAL_JSON.exists():
        with open(CANONICAL_JSON) as f:
            return np.array(json.load(f)["canonical_shape_pixels"], dtype=np.float64)

    print(f"Calculando forma canónica con GPA desde {COORDS_CSV.name} ...")
    df = pd.read_csv(COORDS_CSV, header=None)
    shapes = df.iloc[:, 1:31].to_numpy(dtype=np.float64).reshape(-1, 15, 2)
    canonical, _, info = gpa_iterative(shapes, max_iterations=100, tolerance=1e-8)
    canonical_px = scale_canonical_to_image(canonical, image_size=IMAGE_SIZE, padding=0.1)

    CANONICAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(CANONICAL_JSON, "w") as f:
        json.dump({
            "canonical_shape_normalized": canonical.tolist(),
            "canonical_shape_pixels": canonical_px.tolist(),
            "image_size": IMAGE_SIZE,
            "n_shapes": int(shapes.shape[0]),
            "n_iterations": info["n_iterations"],
            "converged": bool(info["converged"]),
        }, f, indent=2)
    print(f"  {shapes.shape[0]} formas, {info['n_iterations']} iteraciones -> {CANONICAL_JSON}")
    return canonical_px


# ---------------------------------------------------------------------------
# 2. Predicción de landmarks (ensemble + TTA)
# ---------------------------------------------------------------------------
def cargar_ensemble(device: torch.device) -> list:
    with open(ENSEMBLE_JSON) as f:
        rutas = [ROOT / p for p in json.load(f)["models"]]

    modelos = []
    for ruta in rutas:
        if not ruta.exists():
            raise FileNotFoundError(f"Checkpoint no encontrado: {ruta}")
        modelo = create_model(
            pretrained=False,  # los pesos vienen del checkpoint
            freeze_backbone=True,
            dropout_rate=0.3,
            hidden_dim=768,
            use_coord_attention=True,
            deep_head=True,
            device=device,
        )
        ckpt = torch.load(ruta, map_location=device, weights_only=False)
        modelo.load_state_dict(ckpt["model_state_dict"])
        modelo.eval()
        modelos.append(modelo)
    print(f"Ensemble cargado: {len(modelos)} modelos en {device}")
    return modelos


def _a_tensor(gray_224: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(gray_224, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.no_grad()
def predecir_landmarks(gray: np.ndarray, modelos: list, device: torch.device,
                       tta: bool = True) -> np.ndarray:
    """Devuelve los 15 landmarks (15, 2) en píxeles de la imagen 224x224."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    proc = clahe.apply(gray)
    proc = cv2.resize(proc, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    x = _a_tensor(proc, device)

    preds = []
    for m in modelos:
        p = m(x).view(-1, 15, 2)
        if tta:
            pf = m(torch.flip(x, dims=[3])).view(-1, 15, 2).clone()
            pf[:, :, 0] = 1 - pf[:, :, 0]
            for izq, der in SYMMETRIC_PAIRS:
                pf[:, [izq, der]] = pf[:, [der, izq]]
            p = (p + pf) / 2
        preds.append(p)

    return torch.stack(preds).mean(dim=0)[0].cpu().numpy() * IMAGE_SIZE


# ---------------------------------------------------------------------------
# 3. Alineación (piecewise affine warping)
# ---------------------------------------------------------------------------
def alinear(gray: np.ndarray, landmarks: np.ndarray, canonical: np.ndarray,
            triangles: np.ndarray, full_coverage: bool = False) -> np.ndarray:
    gray_224 = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    src = scale_landmarks_from_centroid(landmarks, scale=MARGIN_SCALE)
    return piecewise_affine_warp(
        image=gray_224,
        source_landmarks=src,
        target_landmarks=canonical,
        triangles=triangles,
        output_size=IMAGE_SIZE,
        use_full_coverage=full_coverage,
    )


def figura_comparacion(gray: np.ndarray, landmarks: np.ndarray, warped: np.ndarray,
                       canonical: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Imagen lado a lado: original + landmarks | alineada + forma canónica."""
    orig = cv2.cvtColor(cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_GRAY2BGR)
    alin = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    for img, pts, color in ((orig, landmarks, (0, 0, 255)), (alin, canonical, (0, 200, 0))):
        for tri in triangles:
            cv2.polylines(img, [pts[tri].astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
        for i, (px, py) in enumerate(pts):
            cv2.circle(img, (int(px), int(py)), 3, color, -1, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (int(px) + 4, int(py) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    escala = 2
    panel = np.hstack([orig, np.full((IMAGE_SIZE, 6, 3), 255, np.uint8), alin])
    panel = cv2.resize(panel, None, fx=escala, fy=escala, interpolation=cv2.INTER_NEAREST)
    cv2.putText(panel, "Original + landmarks", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(panel, "Alineada (forma canonica)", ((IMAGE_SIZE + 6) * escala + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return panel


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def procesar(ruta: Path, salida: Path, modelos, device, canonical, triangles, args):
    gray = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print(f"  [omitida] no se pudo leer {ruta}")
        return
    landmarks = predecir_landmarks(gray, modelos, device, tta=not args.sin_tta)
    warped = alinear(gray, landmarks, canonical, triangles, args.full_coverage)

    salida.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(salida), warped)
    msg = f"  {ruta.name} -> {salida}  (cobertura {compute_fill_rate(warped):.1%})"
    if args.comparacion:
        comp = salida.with_name(salida.stem + "_comparacion.png")
        cv2.imwrite(str(comp), figura_comparacion(gray, landmarks, warped, canonical, triangles))
        msg += f"\n      comparación -> {comp}"
    if args.guardar_landmarks:
        np.savetxt(salida.with_suffix(".landmarks.csv"), landmarks, delimiter=",",
                   header="x,y (pixeles en 224x224)", fmt="%.3f")
    print(msg)


def main():
    ap = argparse.ArgumentParser(description="Alineación pulmonar de radiografías de tórax.")
    ap.add_argument("entrada", type=Path, help="Imagen o carpeta de imágenes")
    ap.add_argument("-o", "--salida", type=Path, default=None,
                    help="Archivo (o carpeta si la entrada es carpeta). "
                         "Por defecto: <nombre>_alineada.png junto a la entrada")
    ap.add_argument("--comparacion", action="store_true",
                    help="Guardar también una figura original vs. alineada")
    ap.add_argument("--guardar-landmarks", action="store_true",
                    help="Guardar los 15 landmarks predichos en CSV")
    ap.add_argument("--full-coverage", action="store_true",
                    help="Deformar toda la imagen (agrega puntos de borde), no solo la región pulmonar")
    ap.add_argument("--sin-tta", action="store_true", help="Desactivar TTA (más rápido)")
    ap.add_argument("--cpu", action="store_true", help="Forzar CPU aunque haya GPU")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    canonical = cargar_forma_canonica()
    triangles = compute_delaunay_triangulation(canonical)
    modelos = cargar_ensemble(device)

    if args.entrada.is_dir():
        imagenes = sorted(p for p in args.entrada.iterdir() if p.suffix.lower() in EXTENSIONES)
        destino = args.salida or args.entrada.with_name(args.entrada.name + "_alineadas")
        for ruta in imagenes:
            procesar(ruta, destino / f"{ruta.stem}_alineada.png", modelos, device,
                     canonical, triangles, args)
    else:
        destino = args.salida or args.entrada.with_name(f"{args.entrada.stem}_alineada.png")
        procesar(args.entrada, destino, modelos, device, canonical, triangles, args)


if __name__ == "__main__":
    main()
