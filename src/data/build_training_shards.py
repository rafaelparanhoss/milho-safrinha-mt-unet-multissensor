from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window


SPLIT_BANDS = {"train": 1, "test": 2, "val": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build balanced training shards from Input25 and rasterized labels.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / args.config).read_text())
    manifest = pd.read_csv(root / config["manifest_dir"] / "gt_rasterization_manifest.csv")
    shards_dir = root / config["shards_dir"]
    shards_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(config["seed"]))
    patch_size = int(config["patch_size"])
    selected: dict[str, list[dict]] = {}

    for split, band in SPLIT_BANDS.items():
        positive, negative = [], []
        target = int(config["patch_targets"][split])
        for record in manifest.to_dict("records"):
            with rasterio.open(record["gt_path"]) as gt:
                label = gt.read(band)
                max_row, max_col = gt.height - patch_size, gt.width - patch_size
                if min(max_row, max_col) < 0:
                    continue
                for _ in range(int(config["max_tries_per_tile"])):
                    row, col = rng.randint(0, max_row), rng.randint(0, max_col)
                    patch = label[row : row + patch_size, col : col + patch_size]
                    n_pos, n_neg = int((patch == 1).sum()), int((patch == 0).sum())
                    item = {**record, "split": split, "band": band, "row": row, "col": col, "n_pos": n_pos, "n_neg": n_neg}
                    if n_pos >= int(config["min_pos_pixels"]):
                        positive.append(item)
                    elif n_neg >= int(config["min_neg_pixels"]):
                        negative.append(item)
                    if len(positive) >= target // 2 and len(negative) >= target - target // 2:
                        break
            if len(positive) >= target // 2 and len(negative) >= target - target // 2:
                break
        rng.shuffle(positive)
        rng.shuffle(negative)
        selected[split] = positive[: target // 2] + negative[: target - target // 2]
        rng.shuffle(selected[split])

    summary = {
        "random_sampling_stats": {
            split: {
                "selected": len(items),
                "target": int(config["patch_targets"][split]),
                "target_reached": len(items) >= int(config["patch_targets"][split]),
                "tiles_used_count": len({item["tile_id"] for item in items}),
            }
            for split, items in selected.items()
        }
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return
    if args.overwrite:
        for path in shards_dir.rglob("*.npz"):
            path.unlink()

    rows = []
    for split, items in selected.items():
        split_dir = shards_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(items), int(config["shard_size"])):
            part, xs, ys = items[start : start + int(config["shard_size"])], [], []
            for item in part:
                window = Window(item["col"], item["row"], patch_size, patch_size)
                with rasterio.open(item["input_path"]) as src:
                    xs.append(src.read(window=window).transpose(1, 2, 0).astype("float32") / float(config["scale_u16"]))
                with rasterio.open(item["gt_path"]) as gt:
                    ys.append(gt.read(item["band"], window=window).astype("uint8"))
            shard = split_dir / f"{split}_{start // int(config['shard_size']):04d}.npz"
            np.savez_compressed(shard, X=np.stack(xs), Y=np.stack(ys))
            rows.extend({**item, "shard_file": str(shard)} for item in part)
    pd.DataFrame(rows).to_csv(root / config["manifest_dir"] / "patch_manifest.csv", index=False)
    (root / config["manifest_dir"] / "shards_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
