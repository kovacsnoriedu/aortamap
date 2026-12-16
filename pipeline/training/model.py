"""2,5D U-Net (a dolgozat 4.5 alfejezete, 4.5. ábra).

A szomszédos keresztmetszetek a bemenet csatornái, a konvolúciók kétdimenziósak. A rétegnevek
megegyeznek a ``longitudinal_app/eval/evallib.py`` ``FlexUNet`` neveivel, így a mentett
checkpoint az elemzőalkalmazásban is betölthető.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Kétszer (3x3 konvolúció, batch normalizáció, ReLU), opcionális dropouttal."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        for channels in (in_channels, out_channels):
            layers += [
                nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Kódoló-dekódoló hálózat; ``skip_connections[i]`` az i. szint átkötését kapcsolja."""

    def __init__(self, in_channels=5, out_channels=3, base=32, depth=6, skip_connections=None, dropout=0.0):
        super().__init__()
        self.skips = [True] * (depth - 1) if skip_connections is None else list(skip_connections)
        if len(self.skips) != depth - 1:
            raise ValueError(f"{depth} mélységhez {depth - 1} skip-kapcsoló szükséges.")
        channels = [base * 2**level for level in range(depth)]

        self.inc = DoubleConv(in_channels, channels[0])
        # Dropout csak a két legmélyebb kódolóblokkban és a dekóderben.
        self.downs = nn.ModuleList(
            nn.Sequential(
                nn.MaxPool2d(2),
                DoubleConv(channels[i], channels[i + 1], dropout if i >= depth - 3 else 0.0),
            )
            for i in range(depth - 1)
        )
        levels = range(depth - 1, 0, -1)
        self.upconvs = nn.ModuleList(nn.ConvTranspose2d(channels[i], channels[i - 1], 2, stride=2) for i in levels)
        self.ups = nn.ModuleList(
            DoubleConv(channels[i - 1] * (2 if self.skips[i - 1] else 1), channels[i - 1], dropout) for i in levels
        )
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [self.inc(x)]
        for down in self.downs:
            features.append(down(features[-1]))
        out = features[-1]
        for step, (upconv, up) in enumerate(zip(self.upconvs, self.ups)):
            out = upconv(out)
            level = len(features) - 2 - step
            skip = features[level]
            if out.shape[-2:] != skip.shape[-2:]:
                out = F.interpolate(out, size=skip.shape[-2:], mode="nearest")
            out = up(torch.cat([skip, out], dim=1) if self.skips[level] else out)
        return self.head(out)
