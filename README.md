# Mapping 2023 Second-Crop Maize in Mato Grosso

This repository provides a reproducible multisensor semantic-segmentation
pipeline for mapping second-crop maize in Mato Grosso, Brazil, during 2023.
It combines optical and radar satellite observations with reference samples
and a 2D U-Net to produce a statewide binary maize map.

![Methodological workflow](figures/methodological_workflow.png)

## Input25 Multisensor Stack

The model input contains 25 channels exported with
`gee/export_input25_mt2023_l8l9_s2_s1.js`:

- two Landsat 8/9 and Sentinel-2 optical mosaics;
- three monthly Sentinel-1 SAR mosaics for March, April, and May;
- two optical valid-observation-count bands.

Each optical mosaic contains BLUE, GREEN, RED, NIR, SWIR1, SWIR2, and EVI2.
Input tiles are exported at 30 m as UInt16 values scaled to `0-10000`.

Detailed information about satellite inputs, auxiliary datasets, reference
samples, and non-versioned artifacts is available in
[`docs/data_sources.md`](docs/data_sources.md).

![Visual comparison of input stacks and predictions](figures/v1_v2_visual_comparison.png)

## Model And Workflow

The 25-channel 2D U-Net performs binary pixel segmentation into maize and
non-maize. The complete workflow is:

```text
Google Earth Engine export
-> sample preparation and rasterization
-> balanced training patches
-> U-Net 2D training and evaluation
-> tile probability prediction
-> statewide mosaic
-> threshold 0.25
-> C10 agricultural mask
-> final map
```

## Final Result

| Metric | Value |
|---|---:|
| Precision | 0.967 |
| Recall | 0.927 |
| F1-score | 0.946 |
| IoU | 0.898 |
| Accuracy | 0.951 |
| Mapped maize area | 7,287,062.67 ha |
| IBGE/PAM 2023 reference | 7,357,929.00 ha |
| Area difference | -0.96% |

Area agreement is an aggregated comparison and does not replace independent
pixel-level validation.

![Final metrics and mapped area](figures/final_metrics_area_summary.png)

![Example of the final mapped result](figures/final_map_example_03.png)

## Repository Structure

```text
configs/             Public pipeline configuration
docs/                Data sources, methodology, and reproduction
figures/             Visual material used in project communication
gee/                 Main Google Earth Engine Input25 export
src/data/            Sample preparation, rasterization, and training patches
src/training/        U-Net 2D training
src/inference/       Model evaluation and tile probability prediction
src/postprocessing/  Mosaic, agricultural mask, and final threshold
src/utils/           U-Net 2D architecture
```

## Quick Start

Create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Adjust local paths using `configs/config_final.yaml` or a local configuration,
then run the pipeline:

```powershell
python src\data\prepare_samples.py --config configs\config_final.yaml
python src\data\rasterize_samples.py --config configs\config_final.yaml
python src\data\build_training_shards.py --config configs\config_final.yaml
python src\training\train_unet2d.py --config configs\config_final.yaml
python src\inference\evaluate_model.py --config configs\config_final.yaml --run-dir outputs\runs\model_run
python src\inference\predict_tiles.py --config configs\config_final.yaml --run-dir outputs\runs\model_run
python src\postprocessing\threshold_selection.py `
  --probability-dir outputs\runs\model_run\full_inference\probability `
  --c10-dir external_artifacts\c10_agricultural_mask `
  --output-dir results\final_map `
  --threshold 0.25
```

See [docs/reproducibility.md](docs/reproducibility.md) for input placement and
execution details.

## Data Availability

Large input tiles, model checkpoints, training shards, probability tiles, and
full-resolution raster outputs are not stored in this repository due to file
size. The repository provides the code, configuration files, Google Earth
Engine export script, and documentation needed to reproduce the workflow.
See [docs/data_sources.md](docs/data_sources.md) for details about the
satellite inputs, auxiliary data, reference samples, and excluded artifacts.

## License

Code is released under the MIT License. Data products and external datasets
follow their original licenses and terms of use.
