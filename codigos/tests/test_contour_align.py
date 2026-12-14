"""Pruebas de la alineacion densa por contornos (sin modelos ni datos)."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src_v2.processing.contour_align import (canonical_mask, compute_canonical_contour,  # noqa: E402
                                             demons_refine, fit_similarity,
                                             lung_contour_points, mask_to_contour_shape,
                                             tps_warp)

S = 224


def _synthetic_lungs(dx: float = 0, dy: float = 0, sx: float = 1.0, bulge: float = 0) -> np.ndarray:
    m = np.zeros((S, S), np.uint8)
    for lab, cx in ((1, 70), (2, 154)):
        cv2.ellipse(m, (int(cx + dx), int(110 + dy)), (int(35 * sx + bulge), 75), 0, 0, 360, lab, -1)
    return m


def test_contour_has_fixed_size_and_anchor_order():
    m = _synthetic_lungs()
    pts = lung_contour_points(m == 1, "left")
    assert pts.shape == (100, 2)
    apex, lat, med = pts[0], pts[40], pts[60]
    assert apex[1] < lat[1] and apex[1] < med[1]   # apice arriba
    assert lat[0] < med[0]                          # lateral a la izquierda (pulmon izq.)
    pts_r = lung_contour_points(m == 2, "right")
    assert pts_r[40][0] > pts_r[60][0]              # lateral a la derecha (pulmon der.)


def test_similarity_recovers_transform():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 2)) * 30
    ang = np.deg2rad(12)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    b = 1.3 * a @ R.T + [5, -7]
    M = fit_similarity(a, b)
    assert np.allclose(a @ M[:, :2].T + M[:, 2], b, atol=1e-6)


def test_tps_aligns_deformed_lungs_without_folds():
    shapes = np.stack([mask_to_contour_shape(_synthetic_lungs(sx=s)) for s in (0.9, 1.0, 1.1)])
    canon, _ = compute_canonical_contour(shapes)
    canon_lbl = canonical_mask(canon)
    moving = _synthetic_lungs(dx=8, dy=-6, sx=0.85, bulge=6)
    w = tps_warp(mask_to_contour_shape(moving), canon)
    out = w.apply_labels(moving)
    for c in (1, 2):
        a, b = out == c, canon_lbl == c
        assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.95
    assert np.mean(w.jacobian_det() <= 0) == 0
    wd = demons_refine(w, moving, canon_lbl, iterations=20)
    assert wd.map_x.shape == (S, S)
