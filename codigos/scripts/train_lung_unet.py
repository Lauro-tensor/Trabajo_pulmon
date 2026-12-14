"""
Entrena la U-Net de segmentacion pulmonar sobre el cache Montgomery+Shenzhen.

Uso (CPU, ~30 min):
    python scripts/train_lung_unet.py --cache outputs/lung_cache/lung_cache_224.npz \
        --init-from checkpoints/ensemble_seed123/final_model.pt \
        --output checkpoints/lung_unet/lung_unet_best.pt --epochs 30
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src_v2.models.lung_unet import LungUNet, preprocess_for_unet, postprocess_segmentation  # noqa: E402


def augment(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    S = img.shape[0]
    if rng.random() < 0.5:  # flip horizontal: intercambia etiquetas de pulmon
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
        m2 = mask.copy()
        m2[mask == 1], m2[mask == 2] = 2, 1
        mask = m2
    ang = rng.uniform(-10, 10)
    sc = rng.uniform(0.88, 1.12)
    tx, ty = rng.uniform(-0.07, 0.07, 2) * S
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    # brillo / contraste / gamma
    f = img.astype(np.float32) / 255.0
    f = np.clip(f * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1), 0, 1) ** rng.uniform(0.7, 1.4)
    return (f * 255).astype(np.uint8), mask


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits, 1)[:, 1:]
    t = F.one_hot(target, 3).permute(0, 3, 1, 2).float()[:, 1:]
    inter = (p * t).sum((2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)).mean()


def dice_np(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="outputs/lung_cache/lung_cache_224.npz")
    p.add_argument("--init-from", default="checkpoints/ensemble_seed123/final_model.pt")
    p.add_argument("--output", default="checkpoints/lung_unet/lung_unet_best.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.cache)
    images, masks, split = d["images"], d["masks"], d["split"]
    tr = np.where(split == "train")[0]
    va = np.where(split == "val")[0]

    model = LungUNet()
    if args.init_from:
        model.load_landmark_backbone(args.init_from)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    xv = torch.stack([preprocess_for_unet(images[i]) for i in va])
    best, history = -1.0, []
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        perm = rng.permutation(tr)
        for b in range(0, len(perm), args.batch_size):
            idx = perm[b:b + args.batch_size]
            pairs = [augment(images[i], masks[i], rng) for i in idx]
            x = torch.stack([preprocess_for_unet(im) for im, _ in pairs])
            y = torch.from_numpy(np.stack([m for _, m in pairs]).astype(np.int64))
            logits = model(x)
            loss = F.cross_entropy(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(xv[i:i + 16]) for i in range(0, len(xv), 16)]).argmax(1).numpy()
        dices = [np.mean([dice_np(postprocess_segmentation(pv[k]) == c, masks[i] == c) for c in (1, 2)])
                 for k, i in enumerate(va)]
        vd = float(np.mean(dices))
        history.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "val_dice": vd})
        print(f"ep {ep + 1:02d} loss {np.mean(losses):.4f} val_dice {vd:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vd > best:
            best = vd
            torch.save({"model_state_dict": model.state_dict(), "val_dice": vd, "epoch": ep + 1,
                        "input_size": 224, "classes": ["fondo", "pulmon_izq_imagen", "pulmon_der_imagen"]}, out)
    (out.parent / "history.json").write_text(json.dumps(history, indent=1))
    print(f"Mejor val Dice: {best:.4f} -> {out}")


if __name__ == "__main__":
    main()
