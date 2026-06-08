from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "postprocessing"))
MOSAIC = importlib.import_module("mosaic_tiles")
C10 = importlib.import_module("apply_agricultural_mask")

PIXEL_AREA_HA = 0.09
REFERENCE_AREA_HA = 7_357_929.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final agricultural-mask-constrained map from probability tiles.")
    parser.add_argument("--probability-dir", required=True)
    parser.add_argument("--c10-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path.cwd() / path


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_probability(data: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        valid &= data != nodata
    return valid


def count_positive(path: Path) -> int:
    total = 0
    with rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            total += int(np.count_nonzero(src.read(1, window=window) == 1))
    return total


def main() -> int:
    args = parse_args()
    probability_dir = resolve_path(args.probability_dir)
    c10_dir = resolve_path(args.c10_dir)
    output_dir = resolve_path(args.output_dir)
    probability_paths = MOSAIC.list_tifs(probability_dir)
    c10_paths = C10.list_tifs(c10_dir)
    if not probability_paths:
        raise FileNotFoundError(f"No probability tiles found in {probability_dir}")
    if not c10_paths:
        raise FileNotFoundError(f"No agricultural-mask tiles found in {c10_dir}")

    label = threshold_label(args.threshold)
    c10_output_dir = output_dir / "c10_masked"
    tables_dir = output_dir / "tables"
    output_path = c10_output_dir / f"milho_safrinha_mt2023_unet2d_input25_thr{label}_c10.tif"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to recreate: {output_path}")
    c10_output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    metadata = MOSAIC.read_tile_metadata(probability_paths)
    reference_path = c10_output_dir / "_reference.tif"
    aligned_c10_path = c10_output_dir / "_aligned_agricultural_mask.tif"
    MOSAIC.empty_mosaic(reference_path, metadata, nodata=0)
    alignment = C10.create_aligned_c10(c10_paths, reference_path, aligned_c10_path)
    reference_path.unlink()
    MOSAIC.empty_mosaic(output_path, metadata, nodata=0)

    fractions = []
    with rasterio.open(output_path, "r+") as destination, rasterio.open(aligned_c10_path) as agricultural_mask:
        for probability_path in probability_paths:
            with rasterio.open(probability_path) as src:
                window = MOSAIC.tile_destination_window(src, metadata)
                probability = src.read(1)
                valid = valid_probability(probability, src.nodata)
                predicted = valid & (probability >= args.threshold)
                agricultural = agricultural_mask.read(1, window=window)
                destination.write((predicted & (agricultural == 1)).astype("uint8"), 1, window=window)
                fractions.append(float(np.count_nonzero(predicted) / max(1, np.count_nonzero(valid))))
    aligned_c10_path.unlink()

    positive_pixels = count_positive(output_path)
    area_ha = positive_pixels * PIXEL_AREA_HA
    result = {
        "threshold": args.threshold,
        "n_probability_tiles": len(probability_paths),
        "n_agricultural_mask_tiles": len(c10_paths),
        "n_positive_pixels": positive_pixels,
        "area_ha": area_ha,
        "reference_area_ha": REFERENCE_AREA_HA,
        "difference_to_reference_ha": area_ha - REFERENCE_AREA_HA,
        "mean_predicted_fraction_by_tile": float(np.mean(fractions)),
        "output_path": str(output_path),
        "output_sha256": sha256(output_path),
    }
    csv_path = tables_dir / "final_area_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    (tables_dir / "final_area_summary.json").write_text(
        json.dumps({"status": "OK", "alignment": alignment, "result": result}, indent=2),
        encoding="utf-8",
    )
    print(f"Final map: {output_path}")
    print(f"Area: {area_ha:,.2f} ha")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
