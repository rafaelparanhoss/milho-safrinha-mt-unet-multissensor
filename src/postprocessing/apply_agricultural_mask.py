from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds


PIXEL_AREA_M2 = 900.0
THRESHOLDS = {
    "0p50": "binary_thr_0p50_mosaic.tif",
    "0p70": "binary_thr_0p70_mosaic.tif",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align the agricultural mask and apply it to prediction mosaics."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--c10-dir", default="data/raw/c10mask")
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


def output_profile(reference: rasterio.DatasetReader) -> dict[str, Any]:
    return {
        "driver": "GTiff",
        "height": reference.height,
        "width": reference.width,
        "count": 1,
        "dtype": "uint8",
        "crs": reference.crs,
        "transform": reference.transform,
        "nodata": 0,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }


def initialize_zero_raster(path: Path, reference: rasterio.DatasetReader) -> None:
    profile = output_profile(reference)
    zero = np.zeros((profile["blockysize"], profile["blockxsize"]), dtype="uint8")
    with rasterio.open(path, "w", **profile) as dst:
        for row in range(0, dst.height, profile["blockysize"]):
            for col in range(0, dst.width, profile["blockxsize"]):
                height = min(profile["blockysize"], dst.height - row)
                width = min(profile["blockxsize"], dst.width - col)
                dst.write(zero[:height, :width], 1, window=Window(col, row, width, height))


def clipped_window(window: Window, width: int, height: int) -> Window | None:
    col_start = max(0, int(math.floor(window.col_off)))
    row_start = max(0, int(math.floor(window.row_off)))
    col_stop = min(width, int(math.ceil(window.col_off + window.width)))
    row_stop = min(height, int(math.ceil(window.row_off + window.height)))
    if col_stop <= col_start or row_stop <= row_start:
        return None
    return Window(col_start, row_start, col_stop - col_start, row_stop - row_start)


def direct_grid_window(
    src: rasterio.DatasetReader,
    reference: rasterio.DatasetReader,
    tolerance: float = 1.0e-6,
) -> Window | None:
    if src.crs != reference.crs:
        return None
    if not (
        math.isclose(src.transform.a, reference.transform.a, rel_tol=0.0, abs_tol=tolerance)
        and math.isclose(src.transform.e, reference.transform.e, rel_tol=0.0, abs_tol=tolerance)
        and math.isclose(src.transform.b, reference.transform.b, rel_tol=0.0, abs_tol=tolerance)
        and math.isclose(src.transform.d, reference.transform.d, rel_tol=0.0, abs_tol=tolerance)
    ):
        return None
    col_off = (src.transform.c - reference.transform.c) / reference.transform.a
    row_off = (src.transform.f - reference.transform.f) / reference.transform.e
    if not (
        math.isclose(col_off, round(col_off), rel_tol=0.0, abs_tol=tolerance)
        and math.isclose(row_off, round(row_off), rel_tol=0.0, abs_tol=tolerance)
    ):
        return None
    return clipped_window(
        Window(round(col_off), round(row_off), src.width, src.height),
        reference.width,
        reference.height,
    )


def merge_into_destination(
    dst: rasterio.DatasetWriter,
    window: Window,
    data: np.ndarray,
) -> None:
    existing = dst.read(1, window=window)
    merged = np.maximum(existing, (data == 1).astype("uint8"))
    dst.write(merged, 1, window=window)


def write_direct(
    src: rasterio.DatasetReader,
    dst: rasterio.DatasetWriter,
    reference: rasterio.DatasetReader,
    window: Window,
) -> None:
    full_col = int(round((src.transform.c - reference.transform.c) / reference.transform.a))
    full_row = int(round((src.transform.f - reference.transform.f) / reference.transform.e))
    src_window = Window(
        int(window.col_off) - full_col,
        int(window.row_off) - full_row,
        int(window.width),
        int(window.height),
    )
    data = src.read(1, window=src_window)
    merge_into_destination(dst, window, data)


def write_reprojected(
    src: rasterio.DatasetReader,
    dst: rasterio.DatasetWriter,
    reference: rasterio.DatasetReader,
) -> bool:
    bounds = src.bounds
    if src.crs != reference.crs:
        bounds = transform_bounds(src.crs, reference.crs, *bounds, densify_pts=21)
    window = clipped_window(
        from_bounds(*bounds, transform=reference.transform),
        reference.width,
        reference.height,
    )
    if window is None:
        return False
    data = np.zeros((int(window.height), int(window.width)), dtype="uint8")
    reproject(
        source=rasterio.band(src, 1),
        destination=data,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=src.nodata,
        dst_transform=reference.window_transform(window),
        dst_crs=reference.crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    merge_into_destination(dst, window, data)
    return True


def create_aligned_c10(
    c10_paths: list[Path],
    reference_path: Path,
    output_path: Path,
) -> dict[str, int]:
    with rasterio.open(reference_path) as reference:
        initialize_zero_raster(output_path, reference)
        n_direct = 0
        n_reprojected = 0
        n_outside = 0
        with rasterio.open(output_path, "r+") as dst:
            for path in c10_paths:
                with rasterio.open(path) as src:
                    if src.count != 1:
                        raise ValueError(f"Expected one-band C10 tile: {path}")
                    window = direct_grid_window(src, reference)
                    if window is not None:
                        write_direct(src, dst, reference, window)
                        n_direct += 1
                    elif write_reprojected(src, dst, reference):
                        n_reprojected += 1
                    else:
                        n_outside += 1
    return {
        "n_c10_tiles": len(c10_paths),
        "n_direct_aligned": n_direct,
        "n_reprojected_nearest": n_reprojected,
        "n_outside_reference": n_outside,
    }


def inspect_alignment(c10_paths: list[Path], reference_path: Path) -> dict[str, int]:
    n_direct = 0
    n_reprojected = 0
    n_outside = 0
    with rasterio.open(reference_path) as reference:
        for path in c10_paths:
            with rasterio.open(path) as src:
                if direct_grid_window(src, reference) is not None:
                    n_direct += 1
                    continue
                bounds = src.bounds
                if src.crs != reference.crs:
                    bounds = transform_bounds(src.crs, reference.crs, *bounds, densify_pts=21)
                window = clipped_window(
                    from_bounds(*bounds, transform=reference.transform),
                    reference.width,
                    reference.height,
                )
                if window is None:
                    n_outside += 1
                else:
                    n_reprojected += 1
    return {
        "n_c10_tiles": len(c10_paths),
        "n_direct_aligned": n_direct,
        "n_reprojected_nearest": n_reprojected,
        "n_outside_reference": n_outside,
    }


def create_masked_prediction(
    prediction_path: Path,
    c10_path: Path,
    output_path: Path,
) -> None:
    with rasterio.open(prediction_path) as prediction, rasterio.open(c10_path) as c10:
        if (
            prediction.width != c10.width
            or prediction.height != c10.height
            or prediction.crs != c10.crs
            or not prediction.transform.almost_equals(c10.transform)
        ):
            raise ValueError("Aligned C10 grid does not match prediction mosaic.")
        initialize_zero_raster(output_path, prediction)
        with rasterio.open(output_path, "r+") as dst:
            for _, window in prediction.block_windows(1):
                pred = prediction.read(1, window=window)
                agri = c10.read(1, window=window)
                out = ((pred == 1) & (agri == 1)).astype("uint8")
                dst.write(out, 1, window=window)


def count_positive(path: Path) -> int:
    positive = 0
    with rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            positive += int(np.count_nonzero(src.read(1, window=window) == 1))
    return positive


def raster_metadata(path: Path) -> dict[str, Any]:
    with rasterio.open(path) as src:
        return {
            "width": src.width,
            "height": src.height,
            "crs": src.crs.to_string() if src.crs else "",
            "transform": list(src.transform),
            "bounds": {
                "left": float(src.bounds.left),
                "bottom": float(src.bounds.bottom),
                "right": float(src.bounds.right),
                "top": float(src.bounds.top),
            },
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
        }


def main() -> int:
    args = parse_args()
    root = project_root()
    run_dir = resolve_path(root, args.run_dir)
    c10_dir = resolve_path(root, args.c10_dir)
    mosaics_dir = run_dir / args.output_dir_name / "mosaics"
    output_dir = mosaics_dir / "c10_masked"
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_path = mosaics_dir / THRESHOLDS["0p50"]
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference prediction mosaic not found: {reference_path}")
    c10_paths = list_tifs(c10_dir)
    if not c10_paths:
        raise FileNotFoundError(f"No C10 tiles found in {c10_dir}")

    c10_aligned_path = output_dir / "agricultural_mask_aligned.tif"
    c10_status = "skipped_existing"
    alignment = inspect_alignment(c10_paths, reference_path)
    if args.overwrite or not c10_aligned_path.exists():
        alignment = create_aligned_c10(c10_paths, reference_path, c10_aligned_path)
        c10_status = "created"

    rows: list[dict[str, Any]] = []
    c10_pixels = count_positive(c10_aligned_path)
    rows.append(
        {
            "product": "c10_agri_mask",
            "threshold": "",
            "status": c10_status,
            "raw_positive_pixels": "",
            "c10_masked_positive_pixels": c10_pixels,
            "removed_positive_pixels": "",
            "retained_fraction": "",
            "raw_area_ha": "",
            "c10_masked_area_ha": c10_pixels * PIXEL_AREA_M2 / 10000.0,
        }
    )

    threshold_results: list[dict[str, Any]] = []
    for label, filename in THRESHOLDS.items():
        prediction_path = mosaics_dir / filename
        if not prediction_path.exists():
            continue
        output_path = output_dir / f"maize_thr_{label}_agricultural_mask.tif"
        status = "skipped_existing"
        if args.overwrite or not output_path.exists():
            create_masked_prediction(prediction_path, c10_aligned_path, output_path)
            status = "created"

        raw_pixels = count_positive(prediction_path)
        masked_pixels = count_positive(output_path)
        removed_pixels = raw_pixels - masked_pixels
        retained_fraction = masked_pixels / raw_pixels if raw_pixels else 0.0
        result = {
            "threshold": label.replace("p", "."),
            "threshold_label": label,
            "status": status,
            "prediction_path": relative_path(prediction_path, root),
            "output_path": relative_path(output_path, root),
            "raw_positive_pixels": raw_pixels,
            "c10_masked_positive_pixels": masked_pixels,
            "removed_positive_pixels": removed_pixels,
            "retained_fraction": retained_fraction,
            "raw_area_ha": raw_pixels * PIXEL_AREA_M2 / 10000.0,
            "c10_masked_area_ha": masked_pixels * PIXEL_AREA_M2 / 10000.0,
        }
        threshold_results.append(result)
        rows.append({"product": f"prediction_thr_{label}", **result})

    if not threshold_results:
        raise FileNotFoundError(f"No prediction mosaics found in {mosaics_dir}")

    csv_path = output_dir / "c10_masked_area_summary.csv"
    summary_path = output_dir / "c10_masked_summary.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    summary = {
        "status": "OK",
        "run_dir": relative_path(run_dir, root),
        "c10_source_dir": relative_path(c10_dir, root),
        "reference_path": relative_path(reference_path, root),
        "output_dir": relative_path(output_dir, root),
        "pixel_area_m2_assumed": PIXEL_AREA_M2,
        "c10_alignment_status": c10_status,
        "c10_alignment": alignment,
        "c10_positive_pixels": c10_pixels,
        "c10_area_ha": c10_pixels * PIXEL_AREA_M2 / 10000.0,
        "aligned_c10_path": relative_path(c10_aligned_path, root),
        "aligned_grid": raster_metadata(c10_aligned_path),
        "by_threshold": threshold_results,
        "outputs": {
            "area_summary_csv": relative_path(csv_path, root),
            "summary_json": relative_path(summary_path, root),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

    print("C10 mask application complete")
    print(
        f"- C10: {c10_status}, tiles={alignment['n_c10_tiles']}, "
        f"area={summary['c10_area_ha']:.2f} ha"
    )
    for result in threshold_results:
        print(
            f"- thr {result['threshold']}: {result['status']}, "
            f"raw={result['raw_area_ha']:.2f} ha, "
            f"agricultural-mask-constrained={result['c10_masked_area_ha']:.2f} ha, "
            f"retained={result['retained_fraction']:.4f}"
        )
    print(f"- Main QGIS output: {output_dir / 'maize_thr_0p50_agricultural_mask.tif'}")
    print(f"- Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



