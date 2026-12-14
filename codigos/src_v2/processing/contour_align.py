"""
Alineacion pulmonar densa basada en contornos (sigue las curvas del pulmon).

Idea
----
El warping original usa 15 landmarks y una transformacion afin por triangulo
(Delaunay). Entre landmarks el contorno real del pulmon (apice, seno
costofrenico, cupula diafragmatica, borde cardiaco) se deforma de forma
lineal a trozos, por lo que la curva no queda alineada.

Aqui se usa la segmentacion pulmonar (U-Net) para obtener el contorno
completo de cada pulmon y se remuestrea con correspondencia anatomica:

    apice --(lateral)--> seno costofrenico lateral --(diafragma)-->
    angulo cardiofrenico/medial inferior --(borde medial)--> apice

Cada tramo se remuestrea por longitud de arco con un numero fijo de puntos,
asi el punto k del paciente A corresponde al punto k del paciente B.

1. Forma canonica: GPA sobre los contornos densos (2 x 100 puntos) del train.
2. Warping: Thin-Plate Spline (suave, C1) que lleva el contorno canonico al
   contorno del paciente, mas puntos de marco que siguen una similaridad
   global para que el exterior no se distorsione.
3. Refinamiento opcional: Demons difeomorfico (SimpleITK) entre la mascara
   predicha ya alineada y la mascara canonica, para ajustar la curva fina
   manteniendo una deformacion invertible.

Todas las funciones trabajan en coordenadas (x, y) de pixel.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

from src_v2.processing.gpa import gpa_iterative, scale_canonical_to_image

# Puntos por tramo: (apice->lateral, diafragma, medial->apice)
DEFAULT_SEGMENT_POINTS: Tuple[int, int, int] = (40, 20, 40)


# ---------------------------------------------------------------------------
# Contornos con correspondencia anatomica
# ---------------------------------------------------------------------------

def _largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return None
    return c[:, 0, :].astype(np.float64)


def _resample_open(path: np.ndarray, n: int) -> np.ndarray:
    """Remuestrea un tramo abierto (incluye inicio, excluye final) por arco."""
    seg = np.diff(path, axis=0)
    s = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    if s[-1] < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    t = np.linspace(0, s[-1], n + 1)[:-1]
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], 1)


def lung_contour_points(
    mask: np.ndarray,
    side: str,
    n_points: Tuple[int, int, int] = DEFAULT_SEGMENT_POINTS,
) -> Optional[np.ndarray]:
    """
    Contorno denso de un pulmon con 3 anclas anatomicas.

    Args:
        mask: mascara binaria de UN pulmon.
        side: 'left' (pulmon del lado izquierdo de la imagen) o 'right'.
        n_points: puntos por tramo (lateral, diafragma, medial).

    Returns:
        (sum(n_points), 2) o None si no hay contorno valido.
    """
    c = _largest_contour(mask)
    if c is None or len(c) < 10:
        return None
    s = -1.0 if side == "left" else 1.0  # direccion lateral en x
    x, y = c[:, 0], c[:, 1]
    h = max(y.max() - y.min(), 1.0)
    # Apice: punto mas alto (desempate: el mas centrado del extremo superior)
    top = np.where(y <= y.min() + 0.01 * h)[0]
    i_apex = top[np.argmin(np.abs(x[top] - np.median(x[top])))]
    i_lat = int(np.argmax(y + s * x))   # seno costofrenico lateral
    i_med = int(np.argmax(y - s * x))   # esquina medial inferior

    n = len(c)
    # Orientacion fija: apice -> borde lateral -> diafragma -> borde medial.
    # En coordenadas de imagen (y hacia abajo) eso es area con signo < 0 para el
    # pulmon izquierdo de la imagen y > 0 para el derecho. Usar el area (y no el
    # orden de las anclas) es robusto cuando las anclas inferiores coinciden.
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if (area > 0) == (side == "left"):
        c = c[::-1]
        i_apex, i_lat, i_med = n - 1 - i_apex, n - 1 - i_lat, n - 1 - i_med

    def path(a: int, b: int) -> np.ndarray:
        idx = np.arange(a, a + ((b - a) % n) + 1) % n
        return c[idx]

    pts = [
        _resample_open(path(i_apex, i_lat), n_points[0]),
        _resample_open(path(i_lat, i_med), n_points[1]),
        _resample_open(path(i_med, i_apex), n_points[2]),
    ]
    return np.concatenate(pts, 0)


def mask_to_contour_shape(
    labels: np.ndarray,
    n_points: Tuple[int, int, int] = DEFAULT_SEGMENT_POINTS,
) -> Optional[np.ndarray]:
    """Mascara 0/1/2 -> forma densa (2*sum(n_points), 2): [pulmon izq., pulmon der.]."""
    left = lung_contour_points(labels == 1, "left", n_points)
    right = lung_contour_points(labels == 2, "right", n_points)
    if left is None or right is None:
        return None
    return np.concatenate([left, right], 0)


# ---------------------------------------------------------------------------
# Forma canonica
# ---------------------------------------------------------------------------

def compute_canonical_contour(
    shapes: np.ndarray, image_size: int = 224, padding: float = 0.1
) -> Tuple[np.ndarray, Dict]:
    """GPA sobre contornos densos -> forma canonica en pixeles."""
    canonical, _, info = gpa_iterative(shapes.astype(np.float64))
    return scale_canonical_to_image(canonical, image_size=image_size, padding=padding), info


def canonical_mask(canonical: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Rellena los dos poligonos canonicos -> mascara 0/1/2."""
    half = len(canonical) // 2
    out = np.zeros((image_size, image_size), np.uint8)
    for lab, poly in ((1, canonical[:half]), (2, canonical[half:])):
        cv2.fillPoly(out, [np.round(poly).astype(np.int32)], lab)
    return out


# ---------------------------------------------------------------------------
# Transformaciones
# ---------------------------------------------------------------------------

def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Similaridad (Umeyama) que lleva src -> dst. Devuelve matriz 2x3."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / (a ** 2).sum()
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]])


def _apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:, :2].T + M[:, 2]


def _frame_points(size: int, n_side: int = 6, pad: float = 0.25) -> np.ndarray:
    """Puntos en un marco alrededor de la imagen (anclan el exterior)."""
    lo, hi = -pad * size, (1 + pad) * size
    t = np.linspace(lo, hi, n_side)
    pts = [(v, lo) for v in t] + [(v, hi) for v in t] + \
          [(lo, v) for v in t[1:-1]] + [(hi, v) for v in t[1:-1]]
    return np.array(pts, np.float64)


@dataclass
class DenseWarp:
    """Mapa inverso: para cada pixel (x,y) de salida, coordenada en la imagen origen."""
    map_x: np.ndarray
    map_y: np.ndarray
    info: Optional[dict] = None

    def apply(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR,
              border_value: int = 0) -> np.ndarray:
        return cv2.remap(image, self.map_x, self.map_y, interpolation,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)

    def apply_labels(self, labels: np.ndarray) -> np.ndarray:
        return self.apply(labels.astype(np.uint8), cv2.INTER_NEAREST)

    def jacobian_det(self) -> np.ndarray:
        dxx = np.gradient(self.map_x, axis=1)
        dxy = np.gradient(self.map_x, axis=0)
        dyx = np.gradient(self.map_y, axis=1)
        dyy = np.gradient(self.map_y, axis=0)
        return dxx * dyy - dxy * dyx


def similarity_warp(src_pts: np.ndarray, canonical: np.ndarray, out_size: int = 224) -> DenseWarp:
    """Solo similaridad global (referencia: sin deformacion no rigida)."""
    M = fit_similarity(canonical, src_pts)  # canonico -> origen (mapa inverso)
    gy, gx = np.mgrid[0:out_size, 0:out_size].astype(np.float64)
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    p = _apply_affine(M, q)
    return DenseWarp(p[:, 0].reshape(out_size, out_size).astype(np.float32),
                     p[:, 1].reshape(out_size, out_size).astype(np.float32))


def _tps_map(src_pts: np.ndarray, canonical: np.ndarray, out_size: int,
             smoothing: float, grid_step: int) -> DenseWarp:
    M = fit_similarity(canonical, src_pts)
    frame = _frame_points(out_size)
    ctrl_dst = np.vstack([canonical, frame])                     # espacio canonico
    ctrl_src = np.vstack([src_pts, _apply_affine(M, frame)])     # espacio origen
    smooth = np.concatenate([np.full(len(canonical), smoothing), np.zeros(len(frame))])
    rbf = RBFInterpolator(ctrl_dst, ctrl_src, kernel="thin_plate_spline", smoothing=smooth)

    coarse = np.arange(0, out_size + grid_step, grid_step, dtype=np.float64)
    gy, gx = np.meshgrid(coarse, coarse, indexing="ij")
    p = rbf(np.stack([gx.ravel(), gy.ravel()], 1))
    nc = len(coarse)
    # Interpolacion bilineal exacta: el pixel i cae en el indice i/grid_step
    xs = (np.arange(out_size) * (nc - 1) / coarse[-1]).astype(np.float32)
    gxx, gyy = np.meshgrid(xs, xs)
    mx = cv2.remap(p[:, 0].reshape(nc, nc).astype(np.float32), gxx, gyy, cv2.INTER_LINEAR)
    my = cv2.remap(p[:, 1].reshape(nc, nc).astype(np.float32), gxx, gyy, cv2.INTER_LINEAR)
    return DenseWarp(mx, my)


def tps_warp(
    src_pts: np.ndarray,
    canonical: np.ndarray,
    out_size: int = 224,
    smoothing: float = 5.0,
    grid_step: int = 4,
    max_fold_fraction: Optional[float] = 0.0,
    max_smoothing: float = 5e4,
) -> DenseWarp:
    """
    Thin-Plate Spline denso: canonico -> imagen origen (mapa inverso).

    `smoothing` regulariza el TPS (no interpola exactamente contornos ruidosos).
    Si la deformacion resultante tiene pliegues (Jacobiano <= 0 en mas de
    `max_fold_fraction` de los pixeles), el suavizado se multiplica por 10
    hasta eliminarlos o llegar a `max_smoothing` (se conserva el de menos
    pliegues). Asi los casos dificiles (segmentacion con esquinas agudas,
    derrame pleural, etc.) se degradan de forma suave en vez de plegarse.
    Con max_fold_fraction=None no se verifica.

    El TPS se evalua en una rejilla cada `grid_step` px y se interpola
    bilinealmente (el TPS es suave; el error es despreciable).
    """
    best, s = None, smoothing
    while True:
        w = _tps_map(src_pts, canonical, out_size, s, grid_step)
        if max_fold_fraction is None:
            w.info = {"smoothing": s}
            return w
        folds = float(np.mean(w.jacobian_det() <= 0))
        w.info = {"smoothing": s, "fold_fraction": folds}
        if best is None or folds < best.info["fold_fraction"]:
            best = w
        if folds <= max_fold_fraction or s * 10 > max_smoothing:
            return best
        s *= 10


def _sdf(mask: np.ndarray, clip: float = 15.0) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return np.clip(outside - inside, -clip, clip).astype(np.float32)


def demons_refine(
    warp: DenseWarp,
    moving_labels: np.ndarray,
    canonical_labels: np.ndarray,
    iterations: int = 60,
    smoothing_sigma: float = 3.0,
) -> DenseWarp:
    """
    Refinamiento difeomorfico (Demons, SimpleITK) entre la mascara predicha
    ya alineada y la mascara canonica. Se compone con el warp previo.
    """
    import SimpleITK as sitk

    warped = warp.apply_labels(moving_labels)
    # Imagen escalar suave con ambos bordes: suma de las SDF de cada pulmon
    fixed = sitk.GetImageFromArray(_sdf(canonical_labels == 1) + _sdf(canonical_labels == 2))
    moving = sitk.GetImageFromArray(_sdf(warped == 1) + _sdf(warped == 2))
    f = sitk.DiffeomorphicDemonsRegistrationFilter()
    f.SetNumberOfIterations(iterations)
    f.SetStandardDeviations(smoothing_sigma)
    f.SetSmoothDisplacementField(True)
    disp = f.Execute(fixed, moving)
    u = sitk.GetArrayFromImage(disp).astype(np.float32)  # (H, W, 2) en (x, y)
    H, W = warped.shape
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    qx, qy = gx + u[..., 0], gy + u[..., 1]
    mx = cv2.remap(warp.map_x, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(warp.map_y, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return DenseWarp(mx, my)
