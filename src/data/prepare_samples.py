from __future__ import annotations

import argparse
import json
from pathlib import Path

import fiona
import geopandas as gpd
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine split reference samples and train-only supplemental samples.")
    parser.add_argument("--config", default="configs/config_final.yaml")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / args.config).read_text())
    base_path = root / config["samples_split_gpkg"]
    supplemental_path = root / config["samples_supplemental_gpkg"]
    output_path = root / config["samples_final_gpkg"]
    split_field = config["split_field"]

    base = gpd.read_file(base_path, layer=fiona.listlayers(base_path)[0])
    supplemental = gpd.read_file(supplemental_path, layer=fiona.listlayers(supplemental_path)[0]).to_crs(base.crs)
    supplemental[split_field] = "train"
    final = pd.concat([base, supplemental], ignore_index=True)
    final = gpd.GeoDataFrame(final, geometry="geometry", crs=base.crs)

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    final.to_file(output_path, layer="samples_final", driver="GPKG")
    print(json.dumps({"base_samples": len(base), "supplemental_samples": len(supplemental), "final_samples": len(final)}, indent=2))


if __name__ == "__main__":
    main()
