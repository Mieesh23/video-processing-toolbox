"""Feed-forward transformer network used for fast neural style transfer."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Reflection-padded convolution followed by optional normalization."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, norm: str = "instance"):
        super().__init__()
        padding = kernel_size // 2
        self.pad = nn.ReflectionPad2d(padding)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.norm_type = norm
        if norm == "instance":
            self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm == "batch":
            self.norm = nn.BatchNorm2d(out_channels, affine=True)
        else:
            self.norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pad(x)
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ResidualBlock(nn.Module):
    """Simple residual block with two convolutions."""

    def __init__(self, channels: int = 128, kernel_size: int = 3):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, kernel_size, stride=1)
        self.relu = nn.ReLU()
        self.conv2 = ConvBlock(channels, channels, kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return out + identity


class DeconvBlock(nn.Module):
    """Transpose convolution block with optional normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        output_padding: int,
        norm: str = "instance",
    ):
        super().__init__()
        padding = kernel_size // 2
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
        )
        self.norm_type = norm
        if norm == "instance":
            self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm == "batch":
            self.norm = nn.BatchNorm2d(out_channels, affine=True)
        else:
            self.norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.deconv(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class TransformerNetwork(nn.Module):
    """Fast style transfer architecture inspired by Johnson et al."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, 9, 1),
            nn.ReLU(),
            ConvBlock(32, 64, 3, 2),
            nn.ReLU(),
            ConvBlock(64, 128, 3, 2),
            nn.ReLU(),
        )
        self.residuals = nn.Sequential(
            ResidualBlock(128, 3),
            ResidualBlock(128, 3),
            ResidualBlock(128, 3),
            ResidualBlock(128, 3),
            ResidualBlock(128, 3),
        )
        self.decoder = nn.Sequential(
            DeconvBlock(128, 64, 3, 2, 1),
            nn.ReLU(),
            DeconvBlock(64, 32, 3, 2, 1),
            nn.ReLU(),
            ConvBlock(32, 3, 9, 1, norm="none"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.residuals(x)
        return self.decoder(x)
