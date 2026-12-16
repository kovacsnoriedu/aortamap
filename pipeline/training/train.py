"""A 2,5D U-Net tanítása és kiértékelése (a dolgozat 4.5.1 alfejezete).

Optimalizáló: AdamW. Tanulási ráta: lineáris bemelegítés, majd ciklusonként csökkenő maximumú
koszinuszos ütemezés. A legjobb modellt a validációs falrégió-Dice alapján mentjük; az ASSD és a
HD95 epochonként a naplóba kerül.

Használat (a ``pipeline`` mappából)::

    python -m training.train --config training/config.yaml
    python -m training.train --config training/config.yaml --evaluate runs/<futás>/best_model.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .augment import augment
from .dataset import CrossSectionDataset
from .losses import segmentation_loss
from .metrics import SegmentationMeter
from .model import UNet


def learning_rate(step: int, steps_per_epoch: int, cfg: dict) -> float:
    """Az adott optimalizálási lépés tanulási rátája (warmup + ciklikus koszinusz)."""
    peak, floor = cfg["learning_rate"], cfg["min_learning_rate"]
    warmup = cfg["warmup_epochs"] * steps_per_epoch
    length = cfg["first_cycle_epochs"] * steps_per_epoch
    cycle = 0
    while step >= length:
        step -= length
        length = int((length - warmup) * cfg["cycle_multiplier"]) + warmup
        cycle += 1
    peak *= cfg["cycle_decay"] ** cycle
    if step < warmup:
        return floor + (peak - floor) * step / max(warmup, 1)
    progress = (step - warmup) / max(length - warmup, 1)
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def build_model(cfg: dict) -> UNet:
    model = cfg["model"]
    return UNet(
        in_channels=cfg["input"]["in_channels"],
        base=model["base_channels"],
        depth=model["depth"],
        skip_connections=model["skip_connections"],
        dropout=model["dropout"],
    )


def build_loader(cfg: dict, part: str) -> DataLoader:
    patients = cfg["split"][part]
    dataset = CrossSectionDataset(
        cfg["data_dir"], patients, cfg["input"]["in_channels"], tuple(cfg["input"]["hu_window"])
    )
    is_train = part == "train"
    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=is_train,
        drop_last=is_train and len(dataset) >= cfg["training"]["batch_size"],
        num_workers=cfg["training"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    meter = SegmentationMeter()
    for image, label, patients in loader:
        prediction = model(image.to(device)).argmax(dim=1).cpu().numpy()
        for p, t, patient in zip(prediction, label.numpy(), patients.tolist()):
            meter.add(p, t, patient)
    return meter.report()


def train(cfg: dict, device: torch.device) -> Path:
    settings = cfg["training"]
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])

    overlap = set(cfg["split"]["train"]) & set(cfg["split"]["validation"])
    if overlap:
        raise ValueError(f"A felosztás nem betegszintű, mindkét halmazban szerepel: {sorted(overlap)}")

    train_loader, val_loader = build_loader(cfg, "train"), build_loader(cfg, "validation")
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    run_dir = Path(cfg["output_dir"]) / time.strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Futás: {run_dir} | tanító: {len(train_loader.dataset)}, validációs: {len(val_loader.dataset)} minta")

    best, stale, step = -1.0, 0, 0
    for epoch in range(settings["epochs"]):
        model.train()
        losses = []
        for image, label, _ in train_loader:
            image, label = augment(image.to(device), label.to(device), cfg["augmentation"])
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, len(train_loader), settings)
            loss = segmentation_loss(model(image), label, cfg["loss"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()
            losses.append(loss.item())
            step += 1

        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": optimizer.param_groups[0]["lr"]}
        row.update(evaluate(model, val_loader, device))
        log_file = run_dir / "training_log.csv"
        new_file = not log_file.exists()
        with open(log_file, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(
            f"epoch {epoch:3d} | loss {row['train_loss']:.4f} | fal Dice {row['wall_dice']:.3f} "
            f"ASSD {row['wall_assd_px']:.2f} HD95 {row['wall_hd95_px']:.2f} | lumen Dice {row['lumen_dice']:.3f}"
        )

        if row["wall_dice"] > best:
            best, stale = row["wall_dice"], 0
            arch = dict(cfg["model"], in_ch=cfg["input"]["in_channels"], out_ch=3, base=cfg["model"]["base_channels"])
            torch.save(
                {"model_state": model.state_dict(), "arch": arch, "config": cfg, "epoch": epoch},
                run_dir / "best_model.pt",
            )
        else:
            stale += 1
            if stale >= settings["early_stop_patience"]:
                print("Korai leállítás.")
                break
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="2,5D U-Net tanítása és kiértékelése.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--evaluate", type=Path, default=None, help="checkpoint kiértékelése a validációs halmazon")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.evaluate is None:
        train(cfg, device)
        return
    model = build_model(cfg).to(device)
    checkpoint = torch.load(args.evaluate, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    for name, value in evaluate(model, build_loader(cfg, "validation"), device).items():
        print(f"{name:14s} {value:.3f}")


if __name__ == "__main__":
    main()
