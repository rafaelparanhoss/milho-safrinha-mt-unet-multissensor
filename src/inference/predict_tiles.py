from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import Window
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.unet2d import UNet2D


COORD_RE = re.compile(r"(x[-+]?\d+(?:[p.]\d+)?_y[-+]?\d+(?:[p.]\d+)?)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict georeferenced probability tiles with a trained U-Net 2D.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--limit-tiles", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def tile_id(path: Path) -> str:
    matches = COORD_RE.findall(path.stem)
    return matches[-1].lower() if matches else path.stem


def select_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(value)


def window_starts(length: int, patch_size: int, stride: int) -> list[int]:
    if length < patch_size:
        raise ValueError(f"Tile dimension {length} is smaller than patch_size={patch_size}")
    starts = list(range(0, length - patch_size + 1, stride))
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return starts


def load_model(checkpoint_path: Path, settings: dict, device: torch.device) -> UNet2D:
    model = UNet2D(
        in_channels=int(settings["input_channels"]),
        out_channels=1,
        base_channels=int(settings["base_channels"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    return model


def infer_probability(
    model: UNet2D,
    input_path: Path,
    device: torch.device,
    input_channels: int,
    patch_size: int,
    batch_size: int,
    scale_u16: float,
) -> np.ndarray:
    with rasterio.open(input_path) as src:
        if src.count != input_channels:
            raise ValueError(f"{input_path.name} has {src.count} bands; model expects {input_channels}")
        windows = [
            (row, col)
            for row in window_starts(src.height, patch_size, patch_size)
            for col in window_starts(src.width, patch_size, patch_size)
        ]
        probability_sum = np.zeros((src.height, src.width), dtype="float32")
        probability_count = np.zeros((src.height, src.width), dtype="uint8")
        for start in tqdm(range(0, len(windows), batch_size), desc=input_path.name, unit="batch"):
            batch_windows = windows[start : start + batch_size]
            x = np.stack(
                [
                    np.moveaxis(
                        src.read(window=Window(col, row, patch_size, patch_size)).astype("float32") / scale_u16,
                        0,
                        -1,
                    )
                    for row, col in batch_windows
                ]
            )
            with torch.no_grad():
                tensor = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
                predicted = torch.sigmoid(model(tensor)).squeeze(1).cpu().numpy()
            for (row, col), patch in zip(batch_windows, predicted):
                probability_sum[row : row + patch_size, col : col + patch_size] += patch
                probability_count[row : row + patch_size, col : col + patch_size] += 1
    return probability_sum / probability_count


def write_probability(input_path: Path, output_path: Path, probability: np.ndarray) -> None:
    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=None, compress="deflate", predictor=3, tiled=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(probability, 1)
        dst.set_band_description(1, "maize_probability")


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = load_yaml(resolve_path(root, args.config))
    run_dir = resolve_path(root, args.run_dir)
    checkpoint_path = run_dir / args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    settings = dict(config["train_unet2d"])
    run_config_path = run_dir / "run_config.yaml"
    if run_config_path.exists():
        settings.update(load_yaml(run_config_path).get("resolved_train", {}))

    input_dir = resolve_path(root, config["input_dir"])
    input_paths = sorted(input_dir.glob("*.tif"))
    if args.limit_tiles is not None:
        input_paths = input_paths[: args.limit_tiles]
    if not input_paths:
        raise FileNotFoundError(f"No input rasters found in {input_dir}")

    output_dir = run_dir / "full_inference" / "probability"
    device = select_device(str(settings.get("device", "auto")))
    model = load_model(checkpoint_path, settings, device)
    rows = []
    for input_path in input_paths:
        output_path = output_dir / f"probability_{tile_id(input_path)}.tif"
        if output_path.exists() and not args.overwrite:
            status = "skipped_existing"
        else:
            probability = infer_probability(
                model,
                input_path,
                device,
                int(settings["input_channels"]),
                int(config["patch_size"]),
                int(settings["batch_size"]),
                float(config["scale_u16"]),
            )
            write_probability(input_path, output_path, probability)
            status = "created"
        rows.append({"input": str(input_path), "probability": str(output_path), "status": status})

    summary = {
        "device": str(device),
        "n_tiles": len(rows),
        "status": {
            name: sum(row["status"] == name for row in rows)
            for name in {"created", "skipped_existing"}
        },
    }
    (run_dir / "full_inference").mkdir(parents=True, exist_ok=True)
    (run_dir / "full_inference" / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
