# Reproducibility

## 1. Export Input25

Open `gee/export_input25_mt2023_l8l9_s2_s1.js` in the Google Earth Engine Code
Editor, import an export geometry named `geometrico`, configure the task batch,
and export the one-degree GeoTIFF tiles.

## 2. Configure Local Paths

Create a Python environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Update `configs/config_final.yaml` or create a local configuration using
`configs/local_config.example.yaml`. Provide local paths for Input25 tiles,
reference sample GeoPackages, and C10 agricultural-mask tiles.

## 3. Prepare Samples And Labels

```powershell
python src\data\prepare_samples.py --config configs\config_final.yaml
python src\data\rasterize_samples.py --config configs\config_final.yaml
```

## 4. Build Training Patches

```powershell
python src\data\build_training_shards.py --config configs\config_final.yaml
```

## 5. Train And Evaluate

```powershell
python src\training\train_unet2d.py --config configs\config_final.yaml
python src\inference\evaluate_model.py --config configs\config_final.yaml --run-dir outputs\runs\model_run
```

## 6. Predict Tiles

```powershell
python src\inference\predict_tiles.py --config configs\config_final.yaml --run-dir outputs\runs\model_run
```

## 7. Mosaic And Build The Final Map

The selected final-map command mosaics frozen probabilities, applies threshold
`0.25`, aligns the agricultural mask, and writes the constrained result:

```powershell
python src\postprocessing\threshold_selection.py `
  --probability-dir outputs\runs\model_run\full_inference\probability `
  --c10-dir external_artifacts\c10_agricultural_mask `
  --output-dir results\final_map `
  --threshold 0.25
```

`mosaic_tiles.py` and `apply_agricultural_mask.py` are also available when
intermediate outputs are needed.

## Frozen-Probability Reproduction

When frozen probability and C10 tiles are available, the final command can be
run without retraining or repeating inference.

Input25 values must be converted to Float32 and divided by `10000.0`. Training
and inference results may vary with hardware, random seeds, and software
versions.
