"""VGG feature extractor helpers used for training losses."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class VGG16FeatureExtractor(nn.Module):
    """Expose a few intermediate VGG16 layers for content and style losses."""

    def __init__(self, use_pretrained: bool = True):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_FEATURES if use_pretrained else None
        vgg = models.vgg16(weights=weights)
        self.features = vgg.features.eval()
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        layer_map = {"3": "relu1_2", "8": "relu2_2", "15": "relu3_3", "22": "relu4_3"}
        outputs: dict[str, torch.Tensor] = {}
        for name, layer in self.features._modules.items():
            x = layer(x)
            if name in layer_map:
                outputs[layer_map[name]] = x
            if name == "22":
                break
        return outputs
