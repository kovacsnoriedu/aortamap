"""Futásidejű adataugmentáció a GPU-n (a dolgozat F.2.1. táblázata).

A geometriai transzformációk a kép minden csatornájára és a címkére azonosak (a címke legközelebbi
szomszéd interpolációval). Az intenzitásmódosítás, az elmosás és a zaj csak a képet érinti.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _uniform(n: int, amplitude: float, device) -> torch.Tensor:
    """Egyenletes eloszlású értékek a [-amplitude, amplitude] tartományban."""
    return (torch.rand(n, device=device) * 2 - 1) * amplitude


def _warp(image: torch.Tensor, label: torch.Tensor, grid: torch.Tensor):
    image = F.grid_sample(image, grid, mode="bilinear", align_corners=False)
    label = F.grid_sample(label[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    return image, label


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Csatornánkénti Gauss-simítás."""
    radius = max(1, int(3 * sigma + 0.5))
    x = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    channels = image.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    image = F.conv2d(image, horizontal, padding=(0, radius), groups=channels)
    return F.conv2d(image, horizontal.transpose(2, 3), padding=(radius, 0), groups=channels)


def augment(image: torch.Tensor, label: torch.Tensor, cfg: dict):
    """``image`` [N, C, H, W] a [0, 1] tartományban, ``label`` [N, H, W]."""
    n, _, height, width = image.shape
    device = image.device

    if cfg["flip"]:
        for image_axis, label_axis in ((3, 2), (2, 1)):
            chosen = torch.rand(n, device=device) < 0.5
            image[chosen] = image[chosen].flip(image_axis)
            label[chosen] = label[chosen].flip(label_axis)

    # Affin transzformáció: forgatás, átméretezés, eltolás.
    angle = _uniform(n, math.radians(cfg["rotate_deg"]), device)
    scale = 1 + _uniform(n, cfg["scale"], device)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = angle.cos() * scale
    theta[:, 0, 1] = -angle.sin() * scale
    theta[:, 1, 0] = angle.sin() * scale
    theta[:, 1, 1] = angle.cos() * scale
    theta[:, 0, 2] = _uniform(n, 2 * cfg["translate"], device)  # normalizált koordináta: a szélesség 2
    theta[:, 1, 2] = _uniform(n, 2 * cfg["translate"], device)
    image, label = _warp(image, label, F.affine_grid(theta, image.shape, align_corners=False))

    # Elasztikus deformáció: simított véletlen elmozdulásmező.
    if torch.rand(1).item() < cfg["elastic_prob"]:
        field = torch.rand(n, 2, height, width, device=device) * 2 - 1
        field = _gaussian_blur(field, cfg["elastic_sigma"])
        field = field / field.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        offset = field.permute(0, 2, 3, 1) * cfg["elastic_alpha"] * 2 / width
        identity = torch.eye(2, 3, device=device).expand(n, 2, 3)
        image, label = _warp(image, label, F.affine_grid(identity, image.shape, align_corners=False) + offset)

    # Intenzitásskálázás és -eltolás, gamma, kontraszt.
    shape = (n, 1, 1, 1)
    gain = 1 + _uniform(n, cfg["intensity_scale"], device).view(shape)
    shift = _uniform(n, cfg["intensity_shift"], device).view(shape)
    image = (image * gain + shift).clamp(1e-6, 1)
    image = image.pow(_uniform(n, cfg["gamma"], device).view(shape).exp())
    mean = image.mean(dim=(1, 2, 3), keepdim=True)
    image = ((image - mean) * (1 + _uniform(n, cfg["contrast"], device).view(shape)) + mean).clamp(0, 1)

    # Gauss-elmosás és Gauss-zaj, a megadott valószínűséggel.
    blurred = torch.rand(shape, device=device) < cfg["blur_prob"]
    image = torch.where(blurred, _gaussian_blur(image, cfg["blur_sigma"]), image)
    noisy = (torch.rand(shape, device=device) < cfg["noise_prob"]).float()
    image = (image + noisy * torch.randn_like(image) * cfg["noise_std"]).clamp(0, 1)
    return image.contiguous(), label.contiguous()
