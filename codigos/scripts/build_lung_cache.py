"""
Construye un cache compacto (NPZ) con radiografias y mascaras pulmonares
Montgomery + Shenzhen a 224x224, con etiquetas por pulmon y un split fijo.

Etiquetas de mascara:
    0 = fondo
    1 = pulmon del lado IZQUIERDO de la imagen (pulmon derecho del paciente)
    2 = pulmon del lado DERECHO de la imagen (pulmon izquierdo del paciente)

Uso:
    python scripts/build_lung_cache.py \
        --data-root /mnt/project-files/datos_pulmones \
        --output outputs/lung_cache/lung_cache_224.npz
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def split_lungs(binary: np.ndarray) -> np.ndarray:
    """Separa una mascara binaria en pulmon izquierdo/derecho de la imagen."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    out = np.zeros_like(binary, dtype=np.uint8)
    if n <= 1:
        return out
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    keep = order[:2]
    if len(keep) == 2:
        a, b = keep
        left, right = (a, b) if cent[a][0] < cent[b][0] else (b, a)
        out[lab == left] = 1
        out[lab == right] = 2
    else:
        # Un solo componente (pulmones unidos): partir por la columna central
        w = binary.shape[1]
        comp = lab == keep[0]
        cols = np.where(comp.any(0))[0]
        mid = int((cols.min() + cols.max()) / 2) if len(cols) else w // 2
        out[:, :mid][comp[:, :mid]] = 1
        out[:, mid:][comp[:, mid:]] = 2
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/mnt/project-files/datos_pulmones")
    p.add_argument("--output", default="outputs/lung_cache/lung_cache_224.npz")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.2)
    args = p.parse_args()

    root = Path(args.data_root)
    S = args.size
    images, masks, names, sources = [], [], [], []

    # Montgomery: mascaras izquierda/derecha separadas (anotacion manual NLM)
    mont = root / "montgomery"
    for img_path in sorted((mont / "images").glob("*.png")):
        img = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        lm = cv2.imread(str(mont / "leftMask" / img_path.name), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        rm = cv2.imread(str(mont / "rightMask" / img_path.name), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        lm = cv2.resize(lm, (S, S), interpolation=cv2.INTER_LINEAR) > 127
        rm = cv2.resize(rm, (S, S), interpolation=cv2.INTER_LINEAR) > 127
        binary = (lm | rm).astype(np.uint8)
        images.append(img)
        masks.append(split_lungs(binary))
        names.append(img_path.stem)
        sources.append("montgomery")

    # Shenzhen: version 512x512 de Mendeley (566 pares)
    shz = root / "shenzhen"
    for img_path in sorted((shz / "images_512").glob("*.png")):
        m_path = shz / "masks_512" / img_path.name
        if not m_path.exists():
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (S, S), interpolation=cv2.INTER_LINEAR) > 127
        images.append(img)
        masks.append(split_lungs(m.astype(np.uint8)))
        names.append(img_path.stem)
        sources.append("shenzhen")

    names = np.array(names)
    sources = np.array(sources)
    labels = np.array([int(n.split("_")[-1]) for n in names])  # 0 normal, 1 TB

    # Split estratificado por (fuente, etiqueta)
    rng = np.random.default_rng(args.seed)
    split = np.empty(len(names), dtype="<U5")
    for src in np.unique(sources):
        for lab in (0, 1):
            idx = np.where((sources == src) & (labels == lab))[0]
            rng.shuffle(idx)
            n_test = int(round(len(idx) * args.test_frac))
            n_val = int(round(len(idx) * args.val_frac))
            split[idx[:n_test]] = "test"
            split[idx[n_test:n_test + n_val]] = "val"
            split[idx[n_test + n_val:]] = "train"

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, images=np.stack(images), masks=np.stack(masks), names=names,
        sources=sources, labels=labels, split=split,
    )
    print(f"Guardado {out}: {len(names)} pares | "
          + " ".join(f"{s}={np.sum(split == s)}" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main()
