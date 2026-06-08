from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import yaml
from rasterio.features import rasterize
from shapely.geometry import box


SPLITS = {"train": 1, "test": 2, "val": 3}
TILE_RE = re.compile(r"(x[-+]?\d+(?:p\d+)?_y[-+]?\d+(?:p\d+)?)", re.I)


def tile_id(path: Path) -> str:
    return TILE_RE.findall(path.stem)[-1].lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rasterize final samples on the Input25 tile grid.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / args.config).read_text())
    samples = gpd.read_file(root / config["samples_final_gpkg"], layer="samples_final")
    output_dir = root / config["gt_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for input_path in sorted((root / config["input_dir"]).glob("*.tif")):
        with rasterio.open(input_path) as src:
            local = samples.to_crs(src.crs)
            local = local[local.geometry.intersects(box(*src.bounds))]
            if local.empty:
                continue
            output_path = output_dir / f"gt_{tile_id(input_path)}.tif"
            status = "dry_run" if args.dry_run else ("skipped_existing" if output_path.exists() and not args.overwrite else "created")
            if status == "created":
                profile = src.profile.copy()
                profile.update(driver="GTiff", count=3, dtype="uint8", nodata=255, compress="deflate", tiled=True)
                with rasterio.open(output_path, "w", **profile) as dst:
                    for split, band in SPLITS.items():
                        selected = local[local[config["split_field"]] == split]
                        array = rasterize(
                            zip(selected.geometry, selected[config["class_field"]].astype(int)),
                            out_shape=(src.height, src.width),
                            transform=src.transform,
                            fill=255,
                            dtype="uint8",
                        )
                        dst.write(array, band)
                        dst.set_band_description(band, f"gt_{split}")
            rows.append({"tile_id": tile_id(input_path), "input_path": str(input_path), "gt_path": str(output_path), "n_samples": len(local), "status": status})

    manifest = pd.DataFrame(rows)
    manifest_path = root / config["manifest_dir"] / "gt_rasterization_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    print(json.dumps({"tiles_with_samples": len(manifest), "status": manifest.status.value_counts().to_dict() if len(manifest) else {}}, indent=2))


if __name__ == "__main__":
    main()
