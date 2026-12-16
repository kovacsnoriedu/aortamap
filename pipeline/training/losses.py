"""Többkomponensű veszteségfüggvény (a dolgozat 4.6. képlete).

L = 0,8 L_CE + 0,8 L_Dice + 0,6 L_Tversky + 0,3 L_clDice

A súlyok a konfigurációból jönnek. A Tversky- és a clDice-tag a falrégióra vonatkozik.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

WALL = 2
EPS = 1.0  # simítás az üres maszkok kezelésére


def _soft_erode(mask: torch.Tensor) -> torch.Tensor:
    return -F.max_pool2d(-mask, 3, stride=1, padding=1)


def _soft_open(mask: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(_soft_erode(mask), 3, stride=1, padding=1)


def soft_skeleton(mask: torch.Tensor, iterations: int) -> torch.Tensor:
    """Differenciálható vázkijelölés ismételt lágy erózióval és nyitással."""
    skeleton = F.relu(mask - _soft_open(mask))
    for _ in range(iterations):
        mask = _soft_erode(mask)
        delta = F.relu(mask - _soft_open(mask))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def cldice_loss(prediction: torch.Tensor, target: torch.Tensor, iterations: int) -> torch.Tensor:
    """Topológiaérzékeny veszteség a vázakra számított pontosságból és érzékenységből."""
    skeleton_pred = soft_skeleton(prediction, iterations)
    skeleton_true = soft_skeleton(target, iterations)
    precision = ((skeleton_pred * target).sum() + EPS) / (skeleton_pred.sum() + EPS)
    sensitivity = ((skeleton_true * prediction).sum() + EPS) / (skeleton_true.sum() + EPS)
    return 1.0 - 2.0 * precision * sensitivity / (precision + sensitivity)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, cfg: dict) -> torch.Tensor:
    """A négy tag súlyozott összege; ``logits`` [N, 3, H, W], ``target`` [N, H, W]."""
    logits = logits.float()
    weights = torch.tensor(cfg["class_weights"], dtype=torch.float32, device=logits.device)
    cross_entropy = F.cross_entropy(logits, target, weight=weights)

    probability = logits.softmax(dim=1)
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (probability * one_hot).sum(dim=(0, 2, 3))
    total = (probability + one_hot).sum(dim=(0, 2, 3))
    dice = 1.0 - ((2 * intersection + EPS) / (total + EPS))[1:].mean()  # háttér nélkül

    wall_pred, wall_true = probability[:, WALL : WALL + 1], one_hot[:, WALL : WALL + 1]
    tp = (wall_pred * wall_true).sum()
    fp = (wall_pred * (1 - wall_true)).sum()
    fn = ((1 - wall_pred) * wall_true).sum()
    tversky = 1.0 - (tp + EPS) / (tp + cfg["tversky_alpha"] * fp + cfg["tversky_beta"] * fn + EPS)

    topology = cldice_loss(wall_pred, wall_true, cfg["cldice_iterations"])
    return cfg["ce"] * cross_entropy + cfg["dice"] * dice + cfg["tversky"] * tversky + cfg["cldice"] * topology
