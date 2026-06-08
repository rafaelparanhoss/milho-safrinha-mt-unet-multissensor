from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


PIXEL_AREA_M2 = 900.0
THRESHOLD_DIRS = {
    "0p50": "binary_thr_0p50",
    "0p70": "binary_thr_0p70",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mosaic full-tile binary prediction outputs."
    )
    parser.add_argument("--run-dir", required=True, help="Directory containing full-tile inference outputs.")
    parser.add_argument("--output-dir-name", default="full_inference")
    parser.add_argument("--overwrite", action="store_true")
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


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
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


def list_tifs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )


def grid_size(span: float, resolution: float) -> int:
    raw_size = span / resolution
    nearest = round(raw_size)
    if math.isclose(raw_size, nearest, rel_tol=0.0, abs_tol=1.0e-6):
        return int(nearest)
    return int(math.ceil(raw_size))


def read_tile_metadata(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("No tile paths were provided.")

    bounds = []
    with rasterio.open(paths[0]) as first:
        crs = first.crs
        transform = first.transform
        dtype = first.dtypes[0]
        res_x = abs(transform.a)
        res_y = abs(transform.e)
        nodata = first.nodata
        count = first.count
        if count != 1:
            raise ValueError(f"Expected 1-band binary tile, found {count}: {paths[0]}")
        bounds.append(first.bounds)

    for path in paths[1:]:
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"Expected 1-band binary tile, found {src.count}: {path}")
            if src.crs != crs:
                raise ValueError(f"CRS mismatch: {path} has {src.crs}, expected {crs}")
            if src.dtypes[0] != dtype:
                raise ValueError(f"dtype mismatch: {path} has {src.dtypes[0]}, expected {dtype}")
            if not np.isclose(abs(src.transform.a), res_x) or not np.isclose(abs(src.transform.e), res_y):
                raise ValueError(f"Resolution mismatch: {path}")
            bounds.append(src.bounds)

    left = min(b.left for b in bounds)
    right = max(b.right for b in bounds)
    bottom = min(b.bottom for b in bounds)
    top = max(b.top for b in bounds)
    width = grid_size(right - left, res_x)
    height = grid_size(top - bottom, res_y)
    mosaic_transform = rasterio.Affine(res_x, 0.0, left, 0.0, -res_y, top)

    return {
        "crs": crs,
        "dtype": dtype,
        "res_x": res_x,
        "res_y": res_y,
        "nodata": nodata,
        "bounds": {
            "left": float(left),
            "bottom": float(bottom),
            "right": float(right),
            "top": float(top),
        },
        "width": width,
        "height": height,
        "transform": mosaic_transform,
    }


def output_profile(metadata: dict[str, Any], nodata: int) -> dict[str, Any]:
    block_x = min(512, int(metadata["width"]))
    block_y = min(512, int(metadata["height"]))
    return {
        "driver": "GTiff",
        "height": int(metadata["height"]),
        "width": int(metadata["width"]),
        "count": 1,
        "dtype": "uint8",
        "crs": metadata["crs"],
        "transform": metadata["transform"],
        "nodata": nodata,
        "tiled": True,
        "blockxsize": block_x,
        "blockysize": block_y,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }


def empty_mosaic(path: Path, metadata: dict[str, Any], nodata: int) -> None:
    profile = output_profile(metadata, nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        fill = np.full((profile["blockysize"], profile["blockxsize"]), nodata, dtype="uint8")
        for row in range(0, profile["height"], profile["blockysize"]):
            for col in range(0, profile["width"], profile["blockxsize"]):
                height = min(profile["blockysize"], profile["height"] - row)
                width = min(profile["blockxsize"], profile["width"] - col)
                dst.write(fill[:height, :width], 1, window=Window(col, row, width, height))


def tile_destination_window(src: rasterio.DatasetReader, metadata: dict[str, Any]) -> Window:
    res_x = float(metadata["res_x"])
    res_y = float(metadata["res_y"])
    left = float(metadata["bounds"]["left"])
    top = float(metadata["bounds"]["top"])
    col_off = int(round((src.bounds.left - left) / res_x))
    row_off = int(round((top - src.bounds.top) / res_y))
    return Window(col_off, row_off, src.width, src.height)


def unique_counts_from_array(values: np.ndarray) -> dict[int, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {int(value): int(count) for value, count in zip(unique, counts)}


def merge_counts(target: dict[int, int], source: dict[int, int]) -> None:
    for value, count in source.items():
        target[value] = int(target.get(value, 0) + count)


def create_mosaics(
    tile_paths: list[Path],
    metadata: dict[str, Any],
    binary_path: Path,
    masked_path: Path,
) -> dict[str, Any]:
    empty_mosaic(binary_path, metadata, nodata=255)
    empty_mosaic(masked_path, metadata, nodata=0)

    with rasterio.open(binary_path, "r+") as binary_dst, rasterio.open(masked_path, "r+") as masked_dst:
        for tile_path in tile_paths:
            with rasterio.open(tile_path) as src:
                data = src.read(1)
                window = tile_destination_window(src, metadata)
                masked = np.where(data == 1, 1, 0).astype("uint8", copy=False)
                binary_dst.write(data.astype("uint8", copy=False), 1, window=window)
                masked_dst.write(masked, 1, window=window)

    # Read the completed mosaic so overlap resolution and nodata gaps are reflected
    # in the reported area and unique-value statistics.
    return stats_from_existing_mosaic(binary_path)


def stats_from_existing_mosaic(binary_path: Path) -> dict[str, Any]:
    unique_counts: dict[int, int] = {}
    positive_pixels = 0
    with rasterio.open(binary_path) as src:
        for _, window in src.block_windows(1):
            data = src.read(1, window=window)
            merge_counts(unique_counts, unique_counts_from_array(data))
            positive_pixels += int(np.count_nonzero(data == 1))
    return {
        "binary_unique_counts_from_tiles": unique_counts,
        "positive_pixels_from_tiles": positive_pixels,
        "total_pixels_read_from_tiles": int(sum(unique_counts.values())),
    }


def process_threshold(
    label: str,
    tile_dir: Path,
    mosaics_dir: Path,
    overwrite: bool,
    root: Path,
) -> dict[str, Any] | None:
    tile_paths = list_tifs(tile_dir)
    if not tile_paths:
        return None

    metadata = read_tile_metadata(tile_paths)
    threshold_name = f"thr_{label}"
    binary_path = mosaics_dir / f"binary_{threshold_name}_mosaic.tif"
    masked_path = mosaics_dir / f"maize_{threshold_name}_masked.tif"

    if binary_path.exists() and masked_path.exists() and not overwrite:
        status = "skipped_existing"
        stats = stats_from_existing_mosaic(binary_path)
    else:
        status = "created"
        stats = create_mosaics(tile_paths, metadata, binary_path, masked_path)

    positive_pixels = int(stats["positive_pixels_from_tiles"])
    area_ha = positive_pixels * PIXEL_AREA_M2 / 10000.0
    unique_values = sorted(int(value) for value in stats["binary_unique_counts_from_tiles"].keys())
    crs_text = metadata["crs"].to_string() if metadata["crs"] else ""

    return {
        "threshold": label.replace("p", "."),
        "threshold_label": label,
        "status": status,
        "tile_dir": relative_path(tile_dir, root),
        "n_tiles_used": len(tile_paths),
        "binary_mosaic_path": relative_path(binary_path, root),
        "masked_mosaic_path": relative_path(masked_path, root),
        "width": int(metadata["width"]),
        "height": int(metadata["height"]),
        "crs": crs_text,
        "bounds_left": float(metadata["bounds"]["left"]),
        "bounds_bottom": float(metadata["bounds"]["bottom"]),
        "bounds_right": float(metadata["bounds"]["right"]),
        "bounds_top": float(metadata["bounds"]["top"]),
        "unique_values": unique_values,
        "unique_counts": {str(k): int(v) for k, v in stats["binary_unique_counts_from_tiles"].items()},
        "positive_pixels": positive_pixels,
        "area_ha": float(area_ha),
        "pixel_area_m2_assumed": PIXEL_AREA_M2,
    }


def main() -> int:
    args = parse_args()
    root = project_root()
    run_dir = resolve_path(root, args.run_dir)
    full_inference_dir = run_dir / args.output_dir_name
    if not full_inference_dir.exists():
        raise FileNotFoundError(f"Full inference directory not found: {full_inference_dir}")

    mosaics_dir = full_inference_dir / "mosaics"
    mosaics_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for label, dirname in THRESHOLD_DIRS.items():
        result = process_threshold(
            label=label,
            tile_dir=full_inference_dir / dirname,
            mosaics_dir=mosaics_dir,
            overwrite=args.overwrite,
            root=root,
        )
        if result is not None:
            rows.append(result)

    if not rows:
        raise FileNotFoundError(
            f"No binary inference tiles found in {full_inference_dir / 'binary_thr_0p50'} "
            f"or {full_inference_dir / 'binary_thr_0p70'}"
        )

    csv_path = mosaics_dir / "mosaic_area_summary.csv"
    summary_path = mosaics_dir / "mosaic_summary.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary = {
        "status": "OK",
        "run_dir": relative_path(run_dir, root),
        "full_inference_dir": relative_path(full_inference_dir, root),
        "mosaics_dir": relative_path(mosaics_dir, root),
        "pixel_area_m2_assumed": PIXEL_AREA_M2,
        "thresholds_processed": [row["threshold_label"] for row in rows],
        "outputs": {
            "mosaic_area_summary_csv": relative_path(csv_path, root),
            "mosaic_summary_json": relative_path(summary_path, root),
        },
        "by_threshold": rows,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

    print("Inference mosaic complete")
    for row in rows:
        print(
            f"- thr {row['threshold']}: {row['status']}, "
            f"tiles={row['n_tiles_used']}, area={row['area_ha']:.2f} ha, "
            f"values={row['unique_values']}"
        )
        print(f"  masked QGIS: {row['masked_mosaic_path']}")
    print(f"- Summary: {summary_path}")
    print(f"- CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



