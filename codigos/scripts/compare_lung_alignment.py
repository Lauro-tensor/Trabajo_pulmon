"""
Compara la alineacion original (15 landmarks + warping afin por triangulos)
contra la alineacion densa por contornos (U-Net + TPS [+ Demons]).

Todas las transformaciones se calculan SOLO con predicciones del modelo sobre
la imagen (landmarks predichos o mascara predicha). Las mascaras manuales
(ground truth) del split de test solo se usan para medir que tan bien quedan
alineados los pulmones reales en el espacio canonico.

Metricas (espacio canonico 224x224, split test):
  - dice_atlas: Dice de cada pulmon alineado vs el atlas leave-one-out
    (mayoria de los demas pulmones alineados). Independiente del metodo.
  - assd_atlas_px / hd95_atlas_px: distancia media / percentil 95 entre el
    contorno alineado y el contorno del atlas.
  - banda_incertidumbre: area con 0.1 < p(pulmon) < 0.9 en el mapa promedio,
    relativa al area pulmonar media (menor = pulmones mas superpuestos).
  - dice_canonica: Dice vs la forma canonica de contorno (solo metodos que la usan).
  - pliegues_pct: % de pixeles con Jacobiano <= 0 (deformacion no invertible).

Uso:
    python scripts/compare_lung_alignment.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from predict_landmarks_dataset import load_models  # noqa: E402
from src_v2.constants import (IMAGENET_MEAN, IMAGENET_STD, NUM_LANDMARKS,  # noqa: E402
                              SYMMETRIC_PAIRS)
from src_v2.models.lung_unet import LungSegmenter  # noqa: E402
from src_v2.processing.contour_align import (canonical_mask,  # noqa: E402
                                             compute_canonical_contour,
                                             demons_refine,
                                             mask_to_contour_shape,
                                             similarity_warp, tps_warp)
from src_v2.processing.gpa import gpa_iterative, scale_canonical_to_image  # noqa: E402
from src_v2.processing.warp import (add_boundary_points,  # noqa: E402
                                    piecewise_affine_warp, warp_mask)
from scipy.spatial import Delaunay  # noqa: E402

S = 224
METHODS = {
    "landmarks15_pwa": "15 landmarks + afin por triangulos (original)",
    "landmarks15_pwa_centrado": "15 landmarks + afin por triangulos, forma canonica centrada",
    "contorno_similaridad": "Contorno denso, solo similaridad",
    "contorno_tps": "Contorno denso + Thin-Plate Spline",
    "contorno_tps_demons": "Contorno denso + TPS + Demons difeomorfico",
}


# --------------------------------------------------------------------------
def predict_landmarks(images: np.ndarray, config_path: Path) -> np.ndarray:
    cfg = json.loads(config_path.read_text())
    models = load_models(cfg["models"], torch.device("cpu"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    mean = np.array(IMAGENET_MEAN, np.float32)
    std = np.array(IMAGENET_STD, np.float32)
    out = []
    with torch.no_grad():
        for b in range(0, len(images), 32):
            xs = []
            for im in images[b:b + 32]:
                rgb = cv2.cvtColor(clahe.apply(im), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
                xs.append(torch.from_numpy((rgb - mean) / std).permute(2, 0, 1))
            x = torch.stack(xs)
            preds = []
            for m in models:  # misma TTA que predict_landmarks_dataset.py
                p1 = m(x)
                p2 = m(torch.flip(x, dims=[3])).view(-1, NUM_LANDMARKS, 2)
                p2[:, :, 0] = 1 - p2[:, :, 0]
                for l, r in SYMMETRIC_PAIRS:
                    p2[:, [l, r]] = p2[:, [r, l]]
                preds.append((p1 + p2.view(-1, NUM_LANDMARKS * 2)) / 2)
            out.append(torch.stack(preds).mean(0).view(-1, NUM_LANDMARKS, 2).numpy() * S)
    return np.concatenate(out)


def baseline_canonical(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path, header=None)
    shapes = df.iloc[:, 1:31].values.reshape(-1, 15, 2).astype(np.float64)
    canon, _, _ = gpa_iterative(shapes)
    return scale_canonical_to_image(canon, image_size=S, padding=0.1)


def baseline_points(lm: np.ndarray, canonical: np.ndarray, centered: bool, margin: float = 1.05):
    """Replica src_v2 generate-dataset: escala 1.05 desde el centroide y recorta."""
    c = lm.mean(0)
    src = np.clip(c + (lm - c) * margin, 2, S - 3)
    ref = canonical.mean(0) if centered else c
    dst = np.clip(ref + (canonical - canonical.mean(0)) * margin, 2, S - 3)
    return src.astype(np.float32), dst.astype(np.float32)


def flipped_triangles(src: np.ndarray, dst: np.ndarray) -> float:
    se, de = add_boundary_points(src, S), add_boundary_points(dst, S)
    tri = Delaunay(de).simplices

    def sgn(p):
        v1, v2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return np.sign(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    return float(np.mean(sgn(se[tri]) != sgn(de[tri])))


# --------------------------------------------------------------------------
def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * np.logical_and(a, b).sum() / s


def contour_dists(a: np.ndarray, b: np.ndarray):
    """ASSD y HD95 simetricos entre bordes de dos mascaras binarias (px)."""
    def edge(m):
        m = m.astype(np.uint8)
        return m - cv2.erode(m, np.ones((3, 3), np.uint8))
    ea, eb = edge(a), edge(b)
    if ea.sum() == 0 or eb.sum() == 0:
        return np.nan, np.nan
    da = cv2.distanceTransform(1 - eb, cv2.DIST_L2, 5)[ea > 0]
    db = cv2.distanceTransform(1 - ea, cv2.DIST_L2, 5)[eb > 0]
    d = np.concatenate([da, db])
    return float(d.mean()), float(np.percentile(d, 95))


def evaluate(warped_gt: np.ndarray, canon_lbl: np.ndarray, use_canon: bool):
    """warped_gt: (N, S, S) etiquetas 0/1/2 alineadas."""
    N = len(warped_gt)
    rows = []
    onehot = np.stack([(warped_gt == c) for c in (1, 2)], 1).astype(np.float32)  # N,2,S,S
    total = onehot.sum(0)
    for i in range(N):
        r = {}
        loo = (total - onehot[i]) / (N - 1)
        dl, al, hl, dc = [], [], [], []
        for k, c in enumerate((1, 2)):
            m = onehot[i, k] > 0
            atlas = loo[k] > 0.5
            dl.append(dice(m, atlas))
            a, h = contour_dists(m, atlas)
            al.append(a)
            hl.append(h)
            if use_canon:
                dc.append(dice(m, canon_lbl == c))
        r["dice_atlas"] = np.mean(dl)
        r["assd_atlas_px"] = np.mean(al)
        r["hd95_atlas_px"] = np.mean(hl)
        r["dice_canonica"] = np.mean(dc) if use_canon else np.nan
        rows.append(r)
    mean_map = onehot.mean(0)
    band = ((mean_map > 0.1) & (mean_map < 0.9)).sum() / max((mean_map > 0.5).sum(), 1)
    return pd.DataFrame(rows), float(band), mean_map


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="outputs/lung_cache/lung_cache_224.npz")
    ap.add_argument("--ensemble-config", default="configs/ensemble_best.json")
    ap.add_argument("--coords-csv", default="data/coordenadas/coordenadas_maestro.csv")
    ap.add_argument("--segmenter", default="checkpoints/lung_unet/lung_unet_best.pt")
    ap.add_argument("--canonical-out", default="configs/canonical_contour_gpa.json")
    ap.add_argument("--output-dir", default="outputs/alignment_comparison")
    ap.add_argument("--tps-smoothing", type=float, default=5.0)
    args = ap.parse_args()

    out = PROJECT_ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / args.cache)
    images, gt, split, sources, names = d["images"], d["masks"], d["split"], d["sources"], d["names"]

    # 1) Predicciones (cacheadas)
    pred_path = out / "predicciones.npz"
    if pred_path.exists():
        pz = np.load(pred_path)
        lms, seg = pz["landmarks"], pz["seg"]
    else:
        t0 = time.time()
        lms = predict_landmarks(images, PROJECT_ROOT / args.ensemble_config)
        print(f"Landmarks: {time.time() - t0:.0f}s")
        segm = LungSegmenter(str(PROJECT_ROOT / args.segmenter))
        t0 = time.time()
        seg = np.concatenate([segm.predict(list(images[b:b + 16])) for b in range(0, len(images), 16)])
        print(f"Segmentacion: {time.time() - t0:.0f}s")
        np.savez_compressed(pred_path, landmarks=lms, seg=seg)

    te = np.where(split == "test")[0]
    seg_dice = [np.mean([dice(seg[i] == c, gt[i] == c) for c in (1, 2)]) for i in te]
    print(f"U-Net Dice test (por pulmon): {np.mean(seg_dice):.4f} +- {np.std(seg_dice):.4f}")

    # 2) Formas canonicas
    canon15 = baseline_canonical(PROJECT_ROOT / args.coords_csv)
    tr = np.where(split == "train")[0]
    shapes = [mask_to_contour_shape(gt[i]) for i in tr]
    shapes = np.stack([s for s in shapes if s is not None])
    canon_c, info = compute_canonical_contour(shapes, image_size=S, padding=0.1)
    canon_lbl = canonical_mask(canon_c, S)
    cpath = PROJECT_ROOT / args.canonical_out
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps({
        "descripcion": "Forma canonica de contorno pulmonar denso (GPA, mascaras manuales train "
                       "Montgomery+Shenzhen). 100 puntos pulmon izq. de la imagen + 100 der.; "
                       "por pulmon: 40 apice->seno lateral, 20 diafragma, 40 borde medial->apice.",
        "image_size": S, "n_shapes": int(len(shapes)), "segment_points": [40, 20, 40],
        "canonical_shape_pixels": canon_c.tolist(),
    }, indent=1))

    # 3) Alinear test con cada metodo
    warped = {k: [] for k in METHODS}
    warped_img = {k: [] for k in METHODS}
    folds = {k: [] for k in METHODS}
    times = {k: [] for k in METHODS}
    fails = 0
    for i in te:
        img, g = images[i], gt[i]
        for key, centered in (("landmarks15_pwa", False), ("landmarks15_pwa_centrado", True)):
            t0 = time.time()
            src, dst = baseline_points(lms[i], canon15, centered)
            wi = piecewise_affine_warp(img, src, dst, None, S)
            times[key].append(time.time() - t0)
            wl = np.zeros((S, S), np.uint8)
            for c in (1, 2):
                wl[(warp_mask((g == c).astype(np.uint8) * 255, src, dst, S) > 0) & (wl == 0)] = c
            warped[key].append(wl)
            warped_img[key].append(wi)
            folds[key].append(100 * flipped_triangles(src, dst))

        pts = mask_to_contour_shape(seg[i])
        if pts is None:  # segmentacion fallida: recurre a similaridad identidad
            fails += 1
            pts = canon_c.copy()
        t0 = time.time()
        w_sim = similarity_warp(pts, canon_c, S)
        times["contorno_similaridad"].append(time.time() - t0)
        t0 = time.time()
        w_tps = tps_warp(pts, canon_c, S, smoothing=args.tps_smoothing)
        times["contorno_tps"].append(time.time() - t0)
        t1 = time.time()
        w_dem = demons_refine(w_tps, seg[i], canon_lbl)
        times["contorno_tps_demons"].append(times["contorno_tps"][-1] + time.time() - t1)
        for key, w in (("contorno_similaridad", w_sim), ("contorno_tps", w_tps),
                       ("contorno_tps_demons", w_dem)):
            warped[key].append(w.apply_labels(g))
            warped_img[key].append(w.apply(img))
            folds[key].append(100 * float(np.mean(w.jacobian_det() <= 0)))

    # 4) Metricas
    summary, per_source = [], []
    mean_maps = {}
    for key, label in METHODS.items():
        W = np.stack(warped[key])
        df, band, mmap = evaluate(W, canon_lbl, key.startswith("contorno"))
        mean_maps[key] = mmap
        df["fuente"] = sources[te]
        summary.append({
            "metodo": key, "descripcion": label,
            "dice_atlas": df.dice_atlas.mean(), "dice_atlas_std": df.dice_atlas.std(),
            "assd_atlas_px": df.assd_atlas_px.mean(), "hd95_atlas_px": df.hd95_atlas_px.mean(),
            "banda_incertidumbre": band, "dice_canonica": df.dice_canonica.mean(),
            "pliegues_pct": float(np.mean(folds[key])), "ms_por_imagen": 1000 * float(np.mean(times[key])),
        })
        for src_name, g in df.groupby("fuente"):
            per_source.append({"metodo": key, "fuente": src_name, "n": len(g),
                               "dice_atlas": g.dice_atlas.mean(), "assd_atlas_px": g.assd_atlas_px.mean()})
        np.save(out / f"warped_gt_{key}.npy", W)
    sm = pd.DataFrame(summary)
    ps = pd.DataFrame(per_source)
    sm.to_csv(out / "resumen_metricas.csv", index=False)
    ps.to_csv(out / "metricas_por_fuente.csv", index=False)
    (out / "resultados.json").write_text(json.dumps({
        "n_test": int(len(te)), "unet_dice_test": float(np.mean(seg_dice)),
        "unet_dice_test_std": float(np.std(seg_dice)), "fallos_contorno": fails,
        "tps_smoothing": args.tps_smoothing, "gpa": {k: (v if isinstance(v, (int, float, bool)) else str(v))
                                                    for k, v in info.items() if k != "history"},
        "resumen": summary, "por_fuente": per_source}, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(sm.drop(columns="descripcion").round(4).to_string(index=False))
    print(ps.round(4).to_string(index=False))

    # 5) Figuras
    make_figures(out, images, gt, seg, lms, te, canon15, canon_c, mean_maps, warped_img, warped)


def make_figures(out, images, gt, seg, lms, te, canon15, canon_c, mean_maps, warped_img, warped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(METHODS)
    titles = ["Original\n(15 landmarks)", "15 landmarks\ncentrado", "Contorno\nsimilaridad",
              "Contorno\nTPS", "Contorno\nTPS + Demons"]
    half = len(canon_c) // 2

    # Mapas de probabilidad promedio de pulmon (mas nitido = mejor alineado)
    fig, ax = plt.subplots(2, 5, figsize=(17, 7.4))
    for j, k in enumerate(keys):
        ax[0, j].imshow(mean_maps[k].sum(0), cmap="magma", vmin=0, vmax=1)
        ax[0, j].set_title(titles[j], fontsize=11)
        ax[1, j].imshow(np.mean(np.stack(warped_img[k]), 0), cmap="gray")
        for a in ax[:, j]:
            a.axis("off")
    ax[0, 0].text(-20, 112, "Prob. pulmon\n(mascaras manuales)", rotation=90, va="center", ha="center")
    ax[1, 0].text(-20, 112, "Radiografia promedio", rotation=90, va="center", ha="center")
    fig.suptitle("Test (n=%d): superposicion de los pulmones reales en el espacio canonico" % len(te))
    fig.tight_layout()
    fig.savefig(out / "mapas_promedio.png", dpi=110)
    plt.close(fig)

    # Ejemplos individuales
    rng = np.random.default_rng(3)
    ex = rng.choice(len(te), 5, replace=False)
    fig, ax = plt.subplots(len(ex), 6, figsize=(19, 3.3 * len(ex)))
    for r, e in enumerate(ex):
        i = te[e]
        ax[r, 0].imshow(images[i], cmap="gray")
        for c, col in ((1, "c"), (2, "y")):
            ax[r, 0].contour(gt[i] == c, [0.5], colors="lime", linewidths=1)
            ax[r, 0].contour(seg[i] == c, [0.5], colors=col, linewidths=0.8, linestyles="--")
        ax[r, 0].scatter(lms[i][:, 0], lms[i][:, 1], s=8, c="r")
        ax[r, 0].set_title("Entrada: GT (verde), U-Net (--), landmarks (rojo)" if r == 0 else "", fontsize=8)
        for j, k in enumerate(keys):
            a = ax[r, j + 1]
            a.imshow(warped_img[k][e], cmap="gray")
            a.contour(warped[k][e] > 0, [0.5], colors="lime", linewidths=1)
            for poly in (canon_c[:half], canon_c[half:]):
                p = np.vstack([poly, poly[:1]])
                a.plot(p[:, 0], p[:, 1], "m--", lw=0.9)
            if r == 0:
                a.set_title(titles[j].replace("\n", " ") + "\nGT alineado (verde), contorno canonico (magenta)", fontsize=8)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out / "ejemplos_test.png", dpi=90)
    plt.close(fig)

    # Formas canonicas
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    ax[0].scatter(canon15[:, 0], canon15[:, 1], c="r")
    for t, (x, y) in enumerate(canon15):
        ax[0].annotate(f"L{t + 1}", (x, y), fontsize=7)
    ax[0].set_title("Canonica original: 15 landmarks")
    for poly in (canon_c[:half], canon_c[half:]):
        p = np.vstack([poly, poly[:1]])
        ax[1].plot(p[:, 0], p[:, 1], "m-", lw=1)
        ax[1].scatter(poly[:, 0], poly[:, 1], s=4, c=np.arange(len(poly)), cmap="viridis")
    ax[1].set_title("Canonica nueva: contorno denso (2 x 100 puntos)")
    for a in ax:
        a.set_xlim(0, S)
        a.set_ylim(S, 0)
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out / "formas_canonicas.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
