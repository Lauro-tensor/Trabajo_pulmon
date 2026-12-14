"""
U-Net para segmentacion pulmonar (pulmon izquierdo / derecho de la imagen).

El encoder es un ResNet-18. Puede inicializarse con el backbone de uno de los
modelos de landmarks del ensemble (ya adaptado a radiografias de torax), lo
que acelera la convergencia en CPU y evita descargar pesos de ImageNet.

Salida: logits (B, 3, H, W) con clases 0=fondo, 1=pulmon izq. de la imagen,
2=pulmon der. de la imagen.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src_v2.constants import IMAGENET_MEAN, IMAGENET_STD

NUM_SEG_CLASSES = 3


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor]) -> torch.Tensor:
        size = skip.shape[-2:] if skip is not None else (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class LungUNet(nn.Module):
    """U-Net con encoder ResNet-18 (entrada 3 canales normalizados ImageNet)."""

    def __init__(self, num_classes: int = NUM_SEG_CLASSES):
        super().__init__()
        r = models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool                               # /4
        self.layer1, self.layer2 = r.layer1, r.layer2       # /4 64, /8 128
        self.layer3, self.layer4 = r.layer3, r.layer4       # /16 256, /32 512
        self.dec4 = _DecoderBlock(512, 256, 256)
        self.dec3 = _DecoderBlock(256, 128, 128)
        self.dec2 = _DecoderBlock(128, 64, 64)
        self.dec1 = _DecoderBlock(64, 64, 32)
        self.dec0 = _DecoderBlock(32, 0, 16)
        self.head = nn.Conv2d(16, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = self.dec0(d, None)
        return self.head(d)

    def load_landmark_backbone(self, checkpoint_path: str) -> None:
        """Copia los pesos del backbone_conv de un modelo ResNet18Landmarks."""
        data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sd = data.get("model_state_dict", data)
        # backbone_conv = [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4]
        mapping = {"0": "stem.0", "1": "stem.1", "4": "layer1", "5": "layer2",
                   "6": "layer3", "7": "layer4"}
        new_sd = {}
        for k, v in sd.items():
            if not k.startswith("backbone_conv."):
                continue
            idx, rest = k[len("backbone_conv."):].split(".", 1)
            if idx in mapping:
                new_sd[f"{mapping[idx]}.{rest}"] = v
        missing, unexpected = self.load_state_dict(new_sd, strict=False)
        assert not unexpected, unexpected


def preprocess_for_unet(image_u8: np.ndarray, size: int = 224, clahe: bool = True) -> torch.Tensor:
    """Gris uint8 -> tensor (3, size, size) normalizado (misma receta que landmarks)."""
    img = image_u8
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(img)
    x = img.astype(np.float32) / 255.0
    x = np.stack([x, x, x], 0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return torch.from_numpy((x - mean) / std)


def postprocess_segmentation(labels: np.ndarray) -> np.ndarray:
    """Conserva el componente mayor de cada pulmon y rellena huecos."""
    out = np.zeros_like(labels, dtype=np.uint8)
    for c in (1, 2):
        m = (labels == c).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            continue
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == big).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        out[(filled > 0) & (out == 0)] = c
    return out


class LungSegmenter:
    """Envoltorio de inferencia: imagen gris -> mascara 0/1/2 (con TTA de flip)."""

    def __init__(self, checkpoint: str, device: str = "cpu", size: int = 224, tta: bool = True):
        self.device = torch.device(device)
        self.size = size
        self.tta = tta
        self.model = LungUNet()
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(data.get("model_state_dict", data))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, images_u8: list) -> np.ndarray:
        x = torch.stack([preprocess_for_unet(im, self.size) for im in images_u8]).to(self.device)
        p = torch.softmax(self.model(x), 1)
        if self.tta:
            pf = torch.softmax(self.model(torch.flip(x, dims=[3])), 1)
            pf = torch.flip(pf, dims=[3])[:, [0, 2, 1]]  # flip intercambia pulmones
            p = (p + pf) / 2
        return p.cpu().numpy()

    def predict(self, images_u8: list) -> np.ndarray:
        proba = self.predict_proba(images_u8)
        return np.stack([postprocess_segmentation(p.argmax(0)) for p in proba])


def default_segmenter_path() -> Path:
    return Path(__file__).resolve().parents[2] / "checkpoints" / "lung_unet" / "lung_unet_best.pt"
