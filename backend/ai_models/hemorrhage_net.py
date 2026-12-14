"""Architecture PyTorch 2.5D Multi-Task (Segmentation UNet + Classification 5 sous-types d'hémorragie).

Ce module est conçu pour charger des poids entraînés (ex. RSNA Intracranial Hemorrhage Detection,
CQ500, INSTANCE 2022) sur GPU CUDA ou CPU. Si PyTorch n'est pas installé ou qu'aucun fichier de poids
n'est configuré dans AI_MODEL_WEIGHTS, l'application bascule proprement sur le moteur radiologique
quantitatif hybride intégré.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False


if TORCH_AVAILABLE:
    class ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class NeuroHemoMultiTaskNet(nn.Module):
        """2.5D Multi-Window UNet (6 classes seg: BG + IPH/IVH/SAH/SDH/EDH) + Multi-Label ICH Classifier."""

        def __init__(self, in_channels: int = 3, num_seg_classes: int = 6, num_subtypes: int = 5):
            super().__init__()
            self.enc1 = ConvBlock(in_channels, 32)
            self.enc2 = ConvBlock(32, 64)
            self.enc3 = ConvBlock(64, 128)
            self.bottleneck = ConvBlock(128, 256)
            self.pool = nn.MaxPool2d(2)

            self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.dec3 = ConvBlock(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.dec2 = ConvBlock(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.dec1 = ConvBlock(64, 32)

            self.seg_head = nn.Conv2d(32, num_seg_classes, kernel_size=1)
            self.cls_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(256, num_subtypes),
            )

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.bottleneck(self.pool(e3))

            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

            seg_logits = self.seg_head(d1)
            cls_logits = self.cls_head(b)
            return seg_logits, cls_logits


def prepare_ct_three_channel_windows(slice_hu: np.ndarray) -> np.ndarray:
    """Standard 3-window CT representation used in RSNA/MONAI ICH models:
    - Ch 0: Brain window (WL=40, WW=80)
    - Ch 1: Subdural window (WL=80, WW=200)
    - Ch 2: Soft-tissue / Bone transition (WL=600, WW=2800)
    """
    windows = [(40.0, 80.0), (80.0, 200.0), (600.0, 2800.0)]
    channels = []
    for wl, ww in windows:
        lo, hi = wl - ww / 2.0, wl + ww / 2.0
        ch = np.clip((slice_hu - lo) / max(ww, 1.0), 0.0, 1.0)
        channels.append(ch.astype(np.float32))
    return np.stack(channels, axis=0)


class LocalModelRunner:
    """Wrapper léger pour charger des poids PyTorch si configurés."""

    def __init__(self, weights_path: str | None = None):
        self.weights_path = weights_path or ""
        self.model: Any = None
        self.device: str = "cpu"
        self.loaded: bool = False

        if TORCH_AVAILABLE and self.weights_path and Path(self.weights_path).is_file():
            self.device = "cuda" if CUDA_AVAILABLE else "cpu"
            model = NeuroHemoMultiTaskNet()
            state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.model = model
            self.loaded = True

    def predict_volume(self, volume: np.ndarray, modality: str) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.loaded or not TORCH_AVAILABLE or self.model is None:
            return None

        z_count, rows, cols = volume.shape
        masks = np.zeros((z_count, rows, cols), dtype=np.uint8)
        slice_probs = np.zeros((z_count, 5), dtype=np.float32)

        with torch.no_grad():
            for k in range(z_count):
                sl = volume[k].astype(np.float32)
                if modality == "CT":
                    inp = prepare_ct_three_channel_windows(sl)
                else:
                    p1, p99 = np.percentile(sl, [1, 99])
                    norm = np.clip((sl - p1) / max(p99 - p1, 1.0), 0.0, 1.0)
                    inp = np.stack([norm, norm, norm], axis=0)

                tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)
                seg_logits, cls_logits = self.model(tensor)
                masks[k] = seg_logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                slice_probs[k] = torch.sigmoid(cls_logits).squeeze(0).cpu().numpy()

        return masks, slice_probs
