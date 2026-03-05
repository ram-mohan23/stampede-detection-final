"""CSRNet model definition."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16


DEFAULT_CSRNET_WEIGHTS = Path(__file__).resolve().parent / "csrnet_crowdcontrol.pt"


class CSRNet(nn.Module):
    """CSRNet architecture with optional classification head for dataset fine-tuning."""

    def __init__(self, load_pretrained: bool = True) -> None:
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if load_pretrained else None
        frontend = vgg16(weights=weights).features
        self.frontend = nn.Sequential(*list(frontend.children())[:23])

        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        self.classifier_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.backend.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        nn.init.normal_(self.output_layer.weight, std=0.01)
        if self.output_layer.bias is not None:
            nn.init.constant_(self.output_layer.bias, 0)

        for module in self.classifier_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor, return_classification: bool = False):
        features = self.frontend(x)
        features = self.backend(features)
        density = self.output_layer(features)
        if return_classification:
            class_logit = self.classifier_head(features)
            return density, class_logit
        return density


def load_csrnet_checkpoint(model: CSRNet, weights_path: Path = DEFAULT_CSRNET_WEIGHTS) -> bool:
    """Load a fine-tuned CSRNet checkpoint if available."""
    if not weights_path.exists():
        return False

    state = torch.load(str(weights_path), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"], strict=False)
    elif isinstance(state, dict):
        model.load_state_dict(state, strict=False)
    else:
        return False
    return True
