"""CSRNet inference utilities."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms

from models.csrnet import CSRNet, load_csrnet_checkpoint


_DEVICE = torch.device("cpu")
_MODEL: Optional[CSRNet] = None
_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def _get_model() -> CSRNet:
    global _MODEL
    if _MODEL is None:
        _MODEL = CSRNet(load_pretrained=False).to(_DEVICE)
        load_csrnet_checkpoint(_MODEL)
        _MODEL.eval()
    return _MODEL


def run_csrnet(frame: np.ndarray) -> np.ndarray:
    """Run CSRNet on a BGR frame and return the density map as a NumPy array."""
    density_map, _ = run_csrnet_with_score(frame)
    return density_map


def run_csrnet_with_score(frame: np.ndarray) -> Tuple[np.ndarray, float]:
    """Run CSRNet and return (density_map, stampede_probability_from_csrnet)."""
    if frame is None or frame.size == 0:
        raise ValueError("Input frame must be a non-empty NumPy array.")

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)

    h, w = rgb_frame.shape[:2]
    scale = 512.0 / float(max(h, w))
    if scale < 1.0:
        resized_w = max(32, int(w * scale))
        resized_h = max(32, int(h * scale))
        rgb_frame = cv2.resize(rgb_frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    tensor = _TRANSFORM(rgb_frame).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        model = _get_model()
        output_density, class_logit = model(tensor, return_classification=True)

    density_map = output_density.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    score = float(torch.sigmoid(class_logit).item())
    return density_map, score
