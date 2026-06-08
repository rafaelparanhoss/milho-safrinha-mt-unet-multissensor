from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit("PyTorch is required. Install dependencies from requirements.txt.") from exc

from utils.unet2d import UNet2D


SPLITS = ["train", "val", "test"]
DEFAULT_THRESHOLDS = [round(float(value), 2) for value in np.arange(0.10, 0.9001, 0.05)]


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def update(self, probabilities: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, threshold: float) -> None:
        valid = valid_mask.bool()
        pred = probabilities >= threshold
        truth = target >= 0.5
        self.tp += int((pred & truth & valid).sum().item())
        self.fp += int((pred & ~truth & valid).sum().item())
        self.tn += int((~pred & ~truth & valid).sum().item())
        self.fn += int((~pred & truth & valid).sum().item())

    def metrics(self) -> dict[str, float | int]:
        valid = self.tp + self.fp + self.tn + self.fn
        precision = safe_div(self.tp, self.tp + self.fp)
        recall = safe_div(self.tp, self.tp + self.fn)
        f1 = safe_div(2.0 * precision * recall, precision + recall)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": safe_div(self.tp, self.tp + self.fp + self.fn),
            "accuracy": safe_div(self.tp + self.tn, valid),
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "valid_pixels": valid,
            "true_positive_pixels": self.tp + self.fn,
            "predicted_positive_pixels": self.tp + self.fp,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained U-Net 2D on prepared shards.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir-name", default="evaluation")
    parser.add_argument("--num-examples-per-type", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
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


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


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


def train_settings(config: dict[str, Any], run_config: dict[str, Any]) -> dict[str, Any]:
    train_config = dict(config.get("train_unet2d", {}))
    resolved = run_config.get("resolved_train", {})
    if isinstance(resolved, dict):
        train_config.update(resolved)
    return train_config


def load_model(checkpoint_path: Path, train_config: dict[str, Any], device: torch.device) -> UNet2D:
    model = UNet2D(
        in_channels=int(train_config.get("input_channels", 21)),
        out_channels=1,
        base_channels=int(train_config.get("base_channels", 32)),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    return model


def evaluate_split(model: UNet2D, shard_paths: list[Path], split: str, device: torch.device, batch_size: int, ignore_value: int, thresholds: list[float]) -> tuple[list[dict[str, Any]], dict[float, Confusion]]:
    confusion_by_threshold = {threshold: Confusion() for threshold in thresholds}
    with torch.no_grad():
        for shard_path in tqdm(shard_paths, desc=f"Evaluating {split}", unit="shard"):
            with np.load(shard_path, allow_pickle=False) as data:
                x_np = data["X"]
                y_np = data["Y"]
            for start in range(0, x_np.shape[0], batch_size):
                stop = min(start + batch_size, x_np.shape[0])
                x = torch.from_numpy(x_np[start:stop]).permute(0, 3, 1, 2).contiguous().float().to(device)
                y = torch.from_numpy(y_np[start:stop].astype(np.int64, copy=False)).to(device)
                target = (y == 1).float().unsqueeze(1)
                valid_mask = (y != ignore_value).unsqueeze(1)
                probabilities = torch.sigmoid(model(x))
                for threshold, confusion in confusion_by_threshold.items():
                    confusion.update(probabilities, target, valid_mask, threshold)
    return [
        {"split": split, "threshold": threshold, **confusion_by_threshold[threshold].metrics()}
        for threshold in thresholds
    ], confusion_by_threshold


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def stretch_rgb(x: np.ndarray) -> np.ndarray:
    channels = x.shape[-1]
    if channels >= 5:
        indexes = [3, 4, 2]
    elif channels >= 3:
        indexes = [0, 1, 2]
    else:
        indexes = [0, 0, 0]
    rgb = x[..., indexes].astype("float32", copy=False)
    lo = np.nanpercentile(rgb, 2, axis=(0, 1))
    hi = np.nanpercentile(rgb, 98, axis=(0, 1))
    denom = np.where(hi > lo, hi - lo, 1.0)
    return np.clip((rgb - lo) / denom, 0.0, 1.0)


def patch_type(y: np.ndarray, min_pos: int, min_neg: int) -> str:
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos >= min_pos:
        return "positive"
    if n_pos < min_pos and n_neg >= min_neg:
        return "negative"
    return "mixed"


def safe_filename(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in text)


def save_patch_figure(path: Path, x: np.ndarray, y: np.ndarray, prob: np.ndarray, title: str, best_threshold: float) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    axes[0].imshow(stretch_rgb(x))
    axes[0].set_title("Input RGB")
    axes[1].imshow(y, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT")
    im = axes[2].imshow(prob, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title("Prob")
    axes[3].imshow(prob >= 0.5, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Pred 0.50")
    axes[4].imshow(prob >= best_threshold, cmap="gray", vmin=0, vmax=1)
    axes[4].set_title(f"Pred {best_threshold:.2f}")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(title)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_visual_examples(model: UNet2D, shards_by_split: dict[str, list[Path]], examples_dir: Path, device: torch.device, best_threshold: float, min_pos: int, min_neg: int, n_per_type: int, seed: int) -> list[dict[str, Any]]:
    examples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for split in ["val", "test"]:
            counts = {"positive": 0, "negative": 0}
            paths = list(shards_by_split[split])
            rng.shuffle(paths)
            for shard_path in paths:
                if all(value >= n_per_type for value in counts.values()):
                    break
                with np.load(shard_path, allow_pickle=False) as data:
                    x_np = data["X"]
                    y_np = data["Y"]
                    tile_ids = data["tile_id"]
                    rows = data["row"]
                    cols = data["col"]
                order = np.arange(x_np.shape[0])
                rng.shuffle(order)
                for patch_index in order:
                    y = y_np[int(patch_index)]
                    kind = patch_type(y, min_pos, min_neg)
                    if kind not in counts or counts[kind] >= n_per_type:
                        continue
                    x = x_np[int(patch_index)]
                    x_tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).contiguous().float().to(device)
                    prob = torch.sigmoid(model(x_tensor)).squeeze().detach().cpu().numpy()
                    tile_id = str(tile_ids[int(patch_index)])
                    row = int(rows[int(patch_index)])
                    col = int(cols[int(patch_index)])
                    output_path = examples_dir / safe_filename(f"{split}_{kind}_{counts[kind] + 1}_{tile_id}_r{row}_c{col}.png")
                    save_patch_figure(output_path, x, y, prob, f"{split} | {kind} | {tile_id} | row={row} col={col}", best_threshold)
                    counts[kind] += 1
                    records.append({"split": split, "patch_type": kind, "shard_file": str(shard_path), "patch_index_in_shard": int(patch_index), "tile_id": tile_id, "row": row, "col": col, "png": str(output_path)})
                    if all(value >= n_per_type for value in counts.values()):
                        break
    return records


def write_training_figures(train_log_path: Path, figures_dir: Path) -> None:
    if not train_log_path.exists():
        return
    log = pd.read_csv(train_log_path)
    for metric, ylabel, filename in [("loss", "Loss", "train_val_loss.png"), ("f1", "F1", "train_val_f1.png")]:
        train_col = f"train_{metric}"
        val_col = f"val_{metric}"
        if {"epoch", train_col, val_col}.issubset(log.columns):
            plt.figure(figsize=(8, 5))
            plt.plot(log["epoch"], log[train_col], label="train")
            plt.plot(log["epoch"], log[val_col], label="val")
            plt.xlabel("Epoch")
            plt.ylabel(ylabel)
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / filename, dpi=150)
            plt.close()


def write_threshold_figures(sweep: pd.DataFrame, figures_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    for split in ["val", "test"]:
        data = sweep.loc[sweep["split"].eq(split)]
        plt.plot(data["threshold"], data["f1"], marker="o", label=split)
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "threshold_vs_f1_val_test.png", dpi=150)
    plt.close()


def main() -> int:
    args = parse_args()
    root = project_root()
    config_path = resolve_path(root, args.config)
    run_dir = resolve_path(root, args.run_dir)
    checkpoint_path = run_dir / args.checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config = load_yaml(config_path)
    run_config = load_yaml(run_dir / "run_config.yaml")
    train_config = train_settings(config, run_config)
    device = select_device(args.device or str(train_config.get("device", "auto")))
    batch_size = int(args.batch_size or train_config.get("batch_size", 4))
    ignore_value = int(train_config.get("ignore_value", config.get("ignore_value", 255)))
    min_pos = int(config.get("min_pos_pixels", 200))
    min_neg = int(config.get("min_neg_pixels", 200))
    shards_dir = resolve_path(root, config["shards_dir"])
    shards_by_split = {split: list_shards(shards_dir, split, args.limit_shards) for split in SPLITS}

    output_dir = run_dir / args.output_dir_name
    figures_dir = output_dir / "figures"
    examples_dir = figures_dir / "examples"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(checkpoint_path, train_config, device)
    threshold_rows: list[dict[str, Any]] = []
    confusion_store: dict[str, dict[str, dict[str, Any]]] = {}
    for split in SPLITS:
        rows, confusion_by_threshold = evaluate_split(model, shards_by_split[split], split, device, batch_size, ignore_value, DEFAULT_THRESHOLDS)
        threshold_rows.extend(rows)
        confusion_store[split] = {threshold_label(t): confusion.metrics() for t, confusion in confusion_by_threshold.items()}

    sweep = pd.DataFrame(threshold_rows)
    val_sweep = sweep.loc[sweep["split"].eq("val")]
    best_threshold = float(val_sweep.loc[val_sweep["f1"].idxmax(), "threshold"])
    metrics_0p50 = sweep.loc[sweep["threshold"].round(2).eq(0.50)].copy()
    best_metrics = sweep.loc[sweep["threshold"].round(2).eq(round(best_threshold, 2))].copy()

    sweep.to_csv(output_dir / "threshold_sweep.csv", index=False)
    metrics_0p50.to_csv(output_dir / "metrics_by_split_threshold_0p50.csv", index=False)
    best_metrics.to_csv(output_dir / "best_threshold_metrics.csv", index=False)
    confusion = {
        "threshold_0p50": {row["split"]: confusion_store[row["split"]]["0p50"] for _, row in metrics_0p50.iterrows()},
        "best_threshold": {
            "threshold": best_threshold,
            "label": threshold_label(best_threshold),
            "by_split": {row["split"]: confusion_store[row["split"]][threshold_label(best_threshold)] for _, row in best_metrics.iterrows()},
        },
    }
    with (output_dir / "confusion_by_split.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(confusion), f, ensure_ascii=False, indent=2)

    write_training_figures(run_dir / "train_log.csv", figures_dir)
    write_threshold_figures(sweep, figures_dir)
    examples = save_visual_examples(model, shards_by_split, examples_dir, device, best_threshold, min_pos, min_neg, args.num_examples_per_type, args.seed)
    pd.DataFrame(examples).to_csv(output_dir / "visual_examples.csv", index=False)

    train_summary = load_json(run_dir / "metrics_summary.json")
    summary = {
        "status": "OK",
        "run_dir": relative_path(run_dir, root),
        "checkpoint": relative_path(checkpoint_path, root),
        "device": str(device),
        "batch_size": batch_size,
        "limit_shards": args.limit_shards,
        "training_best_epoch": train_summary.get("best_epoch"),
        "training_best_metric_name": train_summary.get("best_metric_name"),
        "training_best_metric_value": train_summary.get("best_metric_value"),
        "shards_by_split": {split: len(paths) for split, paths in shards_by_split.items()},
        "threshold_0p50": metrics_0p50.to_dict(orient="records"),
        "best_threshold": best_threshold,
        "best_threshold_metrics": best_metrics.to_dict(orient="records"),
        "outputs": {
            "threshold_sweep": relative_path(output_dir / "threshold_sweep.csv", root),
            "metrics_0p50": relative_path(output_dir / "metrics_by_split_threshold_0p50.csv", root),
            "best_threshold_metrics": relative_path(output_dir / "best_threshold_metrics.csv", root),
            "confusion_by_split": relative_path(output_dir / "confusion_by_split.json", root),
            "figures_dir": relative_path(figures_dir, root),
        },
    }
    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

    print("Evaluation summary")
    print(f"- Best threshold by val_f1: {best_threshold:.2f}")
    for _, row in metrics_0p50.iterrows():
        print(f"- {row['split']} @0.50: f1={row['f1']:.4f} iou={row['iou']:.4f} precision={row['precision']:.4f} recall={row['recall']:.4f}")
    print(f"- Outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



