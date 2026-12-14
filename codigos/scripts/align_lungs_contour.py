"""
Alinea radiografias a la forma pulmonar canonica siguiendo los contornos.

Pipeline por imagen:
    gris -> 224x224 -> U-Net (pulmon izq./der.) -> contorno denso con anclas
    (apice, seno costofrenico, esquina medial) -> TPS hacia la forma canonica
    [-> refinamiento Demons opcional] -> imagen y mascara alineadas.

Uso:
    python scripts/align_lungs_contour.py --input-dir data/mis_radiografias \
        --output-dir outputs/warped_contour --demons

Salida (misma estructura relativa que la entrada):
    <output-dir>/<ruta>.png             imagen alineada (224x224)
    <output-dir>/masks/<ruta>.png       mascara predicha alineada (0, 127, 255)
    <output-dir>/contornos.npz          contornos densos predichos por imagen
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src_v2.models.lung_unet import LungSegmenter  # noqa: E402
from src_v2.processing.contour_align import (canonical_mask, demons_refine,  # noqa: E402
                                             mask_to_contour_shape, similarity_warp,
                                             tps_warp)

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--segmenter", default="checkpoints/lung_unet/lung_unet_best.pt")
    ap.add_argument("--canonical", default="configs/canonical_contour_gpa.json")
    ap.add_argument("--tps-smoothing", type=float, default=5.0)
    ap.add_argument("--demons", action="store_true", help="Refinamiento difeomorfico (~1-2 s/imagen)")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    canon = np.array(json.loads((PROJECT_ROOT / args.canonical).read_text())["canonical_shape_pixels"])
    canon_lbl = canonical_mask(canon)
    segm = LungSegmenter(str(PROJECT_ROOT / args.segmenter))
    S = segm.size

    inp, out = Path(args.input_dir), Path(args.output_dir)
    files = sorted(p for p in inp.rglob("*") if p.suffix.lower() in EXTS)
    contours, failed = {}, []
    for b in tqdm(range(0, len(files), args.batch_size)):
        batch = files[b:b + args.batch_size]
        imgs = []
        for f in batch:
            im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            imgs.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
        segs = segm.predict(imgs)
        for f, im, sg in zip(batch, imgs, segs):
            rel = f.relative_to(inp).with_suffix(".png")
            pts = mask_to_contour_shape(sg)
            if pts is None:
                failed.append(str(rel))
                w = similarity_warp(canon, canon, S)  # identidad
            else:
                contours[str(rel)] = pts.astype(np.float32)
                w = tps_warp(pts, canon, S, smoothing=args.tps_smoothing)
                if args.demons:
                    w = demons_refine(w, sg, canon_lbl)
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / "masks" / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / rel), w.apply(im))
            cv2.imwrite(str(out / "masks" / rel), (w.apply_labels(sg) * 127).astype(np.uint8))
    np.savez_compressed(out / "contornos.npz", **{k.replace("/", "__"): v for k, v in contours.items()})
    print(f"Alineadas: {len(files) - len(failed)} | sin contorno valido (se copian sin deformar): {len(failed)}")
    for f in failed:
        print("  ", f)


if __name__ == "__main__":
    main()
