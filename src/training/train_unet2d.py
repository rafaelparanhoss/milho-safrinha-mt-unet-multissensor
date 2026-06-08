from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.amp import GradScaler, autocast
    from torch.utils.data import Dataset
except ModuleNotFoundError as exc:
    raise SystemExit("PyTorch is required. Install dependencies from requirements.txt.") from exc

from utils.unet2d import UNet2D


@dataclass
class Batch:
    x: torch.Tensor
    target: torch.Tensor
    valid_mask: torch.Tensor


@dataclass(frozen=True)
class LossConfig:
    mode: str
    bce_weight: float
    dice_weight: float


class ShardPatchDataset(Dataset):
    def __init__(self, shard_paths: list[Path], ignore_value: int) -> None:
        if not shard_paths:
            raise ValueError("ShardPatchDataset received an empty shard list.")
        self.shard_paths = shard_paths
        self.ignore_value = ignore_value
        self.patch_counts = [self._count_patches(path) for path in shard_paths]
        self.cumulative_counts = np.cumsum(self.patch_counts).tolist()
        self._cached_path: Path | None = None
        self._cached_arrays: dict[str, np.ndarray] | None = None

    @staticmethod
    def _count_patches(path: Path) -> int:
        with np.load(path, allow_pickle=False) as data:
            return int(data["Y"].shape[0])

    def __len__(self) -> int:
        return int(self.cumulative_counts[-1])

    def num_batches(self, batch_size: int) -> int:
        return int(sum(math.ceil(count / batch_size) for count in self.patch_counts))

    def _locate(self, index: int) -> tuple[int, int]:
        shard_index = bisect.bisect_right(self.cumulative_counts, index)
        previous = 0 if shard_index == 0 else self.cumulative_counts[shard_index - 1]
        return shard_index, index - previous

    def _load_arrays(self, shard_path: Path) -> dict[str, np.ndarray]:
        if self._cached_path == shard_path and self._cached_arrays is not None:
            return self._cached_arrays
        with np.load(shard_path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in ["X", "Y", "tile_id", "row", "col"]}
        self._cached_path = shard_path
        self._cached_arrays = arrays
        return arrays

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        shard_index, patch_index = self._locate(index)
        arrays = self._load_arrays(self.shard_paths[shard_index])
        x = torch.from_numpy(arrays["X"][patch_index]).permute(2, 0, 1).float()
        y = torch.from_numpy(arrays["Y"][patch_index].astype(np.int64, copy=False))
        return {
            "x": x,
            "target": (y == 1).float().unsqueeze(0),
            "valid_mask": (y != self.ignore_value).float().unsqueeze(0),
            "tile_id": str(arrays["tile_id"][patch_index]),
            "row": int(arrays["row"][patch_index]),
            "col": int(arrays["col"][patch_index]),
        }

    def iter_batches(self, batch_size: int, shuffle: bool, seed: int) -> Iterator[Batch]:
        rng = np.random.default_rng(seed)
        shard_order = np.arange(len(self.shard_paths))
        if shuffle:
            rng.shuffle(shard_order)
        for shard_index in shard_order:
            with np.load(self.shard_paths[int(shard_index)], allow_pickle=False) as data:
                x = torch.from_numpy(data["X"]).permute(0, 3, 1, 2).contiguous().float()
                y = torch.from_numpy(data["Y"].astype(np.int64, copy=False))
            patch_order = np.arange(x.shape[0])
            if shuffle:
                rng.shuffle(patch_order)
            for start in range(0, len(patch_order), batch_size):
                selected = torch.as_tensor(patch_order[start : start + batch_size], dtype=torch.long)
                y_batch = y[selected]
                yield Batch(
                    x=x[selected],
                    target=(y_batch == 1).float().unsqueeze(1),
                    valid_mask=(y_batch != self.ignore_value).float().unsqueeze(1),
                )


class MetricAccumulator:
    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.loss_weight = 0
        self.tp = self.fp = self.tn = self.fn = 0

    def update(self, loss: float, batch_size: int, logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, threshold: float) -> None:
        self.loss_sum += float(loss) * batch_size
        self.loss_weight += batch_size
        with torch.no_grad():
            valid = valid_mask.bool()
            pred = torch.sigmoid(logits) >= threshold
            truth = target >= 0.5
            self.tp += int((pred & truth & valid).sum().item())
            self.fp += int((pred & ~truth & valid).sum().item())
            self.tn += int((~pred & ~truth & valid).sum().item())
            self.fn += int((~pred & truth & valid).sum().item())

    def compute(self) -> dict[str, float]:
        precision = safe_div(self.tp, self.tp + self.fp)
        recall = safe_div(self.tp, self.tp + self.fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        return {
            "loss": safe_div(self.loss_sum, self.loss_weight),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": safe_div(self.tp, self.tp + self.fp + self.fn),
            "accuracy": safe_div(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn),
            "tp": float(self.tp),
            "fp": float(self.fp),
            "tn": float(self.tn),
            "fn": float(self.fn),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 25-channel U-Net 2D from prepared shards.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--limit-train-shards", type=int, default=None)
    parser.add_argument("--limit-val-shards", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_device(device_config: str) -> torch.device:
    if str(device_config).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device_config))


def list_shards(shards_dir: Path, split: str, limit: int | None) -> list[Path]:
    paths = sorted((shards_dir / split).glob("*.npz"))
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No {split} shards found in {shards_dir / split}")
    return paths


def require_sufficient_shards(root: Path, config: dict[str, Any]) -> None:
    summary_path = resolve_path(root, config["manifest_dir"]) / "shards_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Shard sufficiency summary not found: {summary_path}")
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    stats = summary.get("random_sampling_stats", {})
    minimum_tiles = int(config.get("minimum_tiles_per_split", 2))
    problems = []
    for split in ("train", "test", "val"):
        split_stats = stats.get(split, {})
        if not bool(split_stats.get("target_reached", False)):
            problems.append(f"{split}: target not reached")
        tiles_used = int(split_stats.get("tiles_used_count", 0))
        if tiles_used < minimum_tiles:
            problems.append(f"{split}: only {tiles_used} tiles used")
    if problems:
        raise RuntimeError(
            "Refusing Input25 training because shard coverage is insufficient: "
            + "; ".join(problems)
        )


def resolve_loss_config(train_config: dict[str, Any]) -> LossConfig:
    mode = str(train_config.get("loss", "bce_dice")).lower()
    if mode not in {"bce", "dice", "bce_dice"}:
        raise ValueError("loss must be one of: bce, dice, bce_dice")
    return LossConfig(
        mode=mode,
        bce_weight=float(train_config.get("bce_weight", 1.0)),
        dice_weight=float(train_config.get("dice_weight", 0.3)),
    )


def masked_loss(logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, loss_config: LossConfig, eps: float = 1.0e-6) -> torch.Tensor:
    valid_sum = valid_mask.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid_mask).sum() / valid_sum
    probs = torch.sigmoid(logits) * valid_mask
    target_valid = target * valid_mask
    intersection = (probs * target_valid).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + target_valid.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * intersection + eps) / (denominator + eps))
    dice = dice.mean()
    if loss_config.mode == "bce":
        return bce
    if loss_config.mode == "dice":
        return dice
    return loss_config.bce_weight * bce + loss_config.dice_weight * dice


def run_epoch(model: nn.Module, dataset: ShardPatchDataset, optimizer: torch.optim.Optimizer | None, scaler: GradScaler | None, device: torch.device, batch_size: int, threshold: float, loss_config: LossConfig, seed: int, epoch: int, split: str, use_amp: bool, grad_clip_norm: float | None, stop_on_nan: bool) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    accumulator = MetricAccumulator()
    progress = tqdm(dataset.iter_batches(batch_size, shuffle=is_train, seed=seed + epoch), total=dataset.num_batches(batch_size), desc=f"{split} epoch {epoch}", unit="batch")
    amp_enabled = bool(use_amp and device.type == "cuda")
    for batch in progress:
        x = batch.x.to(device, non_blocking=True)
        target = batch.target.to(device, non_blocking=True)
        valid_mask = batch.valid_mask.to(device, non_blocking=True)
        with torch.set_grad_enabled(is_train):
            with autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x)
                loss = masked_loss(logits, target, valid_mask, loss_config)
            if stop_on_nan and (not torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss in {split} epoch {epoch}: {loss.item()}")
            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    if grad_clip_norm:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
        accumulator.update(float(loss.detach().cpu()), int(x.shape[0]), logits.detach(), target, valid_mask, threshold)
        current = accumulator.compute()
        progress.set_postfix(loss=f"{current['loss']:.4f}", f1=f"{current['f1']:.4f}")
    return accumulator.compute()


def prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_metric: float, metrics: dict[str, Any], config: dict[str, Any]) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def main() -> int:
    args = parse_args()
    root = project_root()
    config_path = resolve_path(root, args.config)
    config = load_config(config_path)
    require_sufficient_shards(root, config)
    train_config = dict(config.get("train_unet2d", {}))
    seed = int(train_config.get("seed", config.get("seed", 42)))
    set_seed(seed)

    shards_dir = resolve_path(root, config["shards_dir"])
    train_shards = list_shards(shards_dir, "train", args.limit_train_shards)
    val_shards = list_shards(shards_dir, "val", args.limit_val_shards)
    epochs = int(args.max_epochs or train_config.get("epochs", 25))
    batch_size = int(train_config.get("batch_size", 4))
    ignore_value = int(train_config.get("ignore_value", config.get("ignore_value", 255)))
    input_channels = int(train_config.get("input_channels", 21))
    base_channels = int(train_config.get("base_channels", 32))
    threshold = float(train_config.get("threshold", 0.5))
    device = select_device(str(train_config.get("device", "auto")))
    use_amp = bool(train_config.get("use_amp", True))
    grad_clip_norm = float(train_config.get("grad_clip_norm", 0.0)) or None
    stop_on_nan = bool(train_config.get("stop_on_nan", True))
    loss_config = resolve_loss_config(train_config)
    best_metric_name = str(train_config.get("save_best_metric", "val_f1"))

    run_name = args.run_name or f"unet2d_input25_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = root / "outputs" / "runs" / run_name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    train_dataset = ShardPatchDataset(train_shards, ignore_value)
    val_dataset = ShardPatchDataset(val_shards, ignore_value)
    model = UNet2D(in_channels=input_channels, out_channels=1, base_channels=base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_config.get("learning_rate", 1.0e-3)), weight_decay=float(train_config.get("weight_decay", 1.0e-4)))
    scaler = GradScaler(device.type, enabled=bool(use_amp and device.type == "cuda"))

    run_config = {
        "config_path": relative_path(config_path, root),
        "config": config,
        "resolved_train": {
            **train_config,
            "input_channels": input_channels,
            "epochs": epochs,
            "batch_size": batch_size,
            "ignore_value": ignore_value,
            "device": str(device),
            "train_shards": [relative_path(path, root) for path in train_shards],
            "val_shards": [relative_path(path, root) for path in val_shards],
        },
        "cli_overrides": vars(args),
    }
    with (run_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(run_config, f, sort_keys=False, allow_unicode=False)
    shutil.copy2(config_path, run_dir / "source_config.yaml")

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Run dir: {run_dir}")
    print(f"Train shards: {len(train_shards)} patches={len(train_dataset)}")
    print(f"Val shards: {len(val_shards)} patches={len(val_dataset)}")
    print(f"Epochs: {epochs} | batch_size: {batch_size} | loss: {loss_config.mode}")

    log_rows: list[dict[str, Any]] = []
    best_metric = -math.inf
    best_epoch: int | None = None
    train_log_path = run_dir / "train_log.csv"
    summary_path = run_dir / "metrics_summary.json"

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_dataset, optimizer, scaler, device, batch_size, threshold, loss_config, seed, epoch, "train", use_amp, grad_clip_norm, stop_on_nan)
        val_metrics = run_epoch(model, val_dataset, None, None, device, batch_size, threshold, loss_config, seed, epoch, "val", use_amp, grad_clip_norm, stop_on_nan)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **prefix_metrics("train", train_metrics), **prefix_metrics("val", val_metrics)}
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(train_log_path, index=False)
        metric_value = float(row.get(best_metric_name, -math.inf))
        is_best = metric_value > best_metric
        if is_best:
            best_metric = metric_value
            best_epoch = epoch
            save_checkpoint(run_dir / "checkpoint_best.pt", model, optimizer, epoch, best_metric, row, run_config)
        save_checkpoint(run_dir / "checkpoint_last.pt", model, optimizer, epoch, best_metric, row, run_config)
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_dir": relative_path(run_dir, root),
                    "best_epoch": best_epoch,
                    "best_metric_name": best_metric_name,
                    "best_metric_value": best_metric if math.isfinite(best_metric) else None,
                    "last_epoch": epoch,
                    "last_metrics": row,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Epoch {epoch:03d}/{epochs:03d} | train_loss={row['train_loss']:.4f} train_f1={row['train_f1']:.4f} | val_loss={row['val_loss']:.4f} val_f1={row['val_f1']:.4f}" + (" | best" if is_best else ""))

    print("\nTraining complete.")
    print(f"Best {best_metric_name}: {best_metric:.4f} at epoch {best_epoch}")
    print(f"Run dir: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



