"""Loss helpers for style transfer training."""

from __future__ import annotations

import torch


def gram_matrix(tensor: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = tensor.shape
    flattened = tensor.view(batch_size, channels, height * width)
    return torch.bmm(flattened, flattened.transpose(1, 2)) / (channels * height * width)
