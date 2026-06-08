# Data Sources

## Study Area And Period

The study maps second-crop maize in Mato Grosso, Brazil, for the 2023 growing
season. Satellite inputs were prepared in Google Earth Engine using the script
`gee/export_input25_mt2023_l8l9_s2_s1.js`.

## Input25 Satellite Stack

Input25 combines:

- Landsat 8/9 Collection 2 Level-2 Surface Reflectance;
- Sentinel-2 Surface Reflectance Harmonized;
- Sentinel-2 Cloud Probability;
- Sentinel-1 GRD SAR.

The two optical mosaics cover March 1 to May 15 and March 1 to May 31. Each
contains BLUE, GREEN, RED, NIR, SWIR1, SWIR2, and EVI2. Sentinel-1 median
mosaics represent March, April, and May, with VV, VH, and VV minus VH bands.
Two optical valid-observation-count bands complete the 25-channel stack.

### Input25 Band Order

| Index | Band |
|---:|---|
| 1 | `BLUE_opt_mar01_may15` |
| 2 | `GREEN_opt_mar01_may15` |
| 3 | `RED_opt_mar01_may15` |
| 4 | `NIR_opt_mar01_may15` |
| 5 | `SWIR1_opt_mar01_may15` |
| 6 | `SWIR2_opt_mar01_may15` |
| 7 | `EVI2_opt_mar01_may15` |
| 8 | `BLUE_opt_mar01_may31` |
| 9 | `GREEN_opt_mar01_may31` |
| 10 | `RED_opt_mar01_may31` |
| 11 | `NIR_opt_mar01_may31` |
| 12 | `SWIR1_opt_mar01_may31` |
| 13 | `SWIR2_opt_mar01_may31` |
| 14 | `EVI2_opt_mar01_may31` |
| 15 | `vc_opt_mar01_may15` |
| 16 | `vc_opt_mar01_may31` |
| 17 | `VV_s1_mar` |
| 18 | `VH_s1_mar` |
| 19 | `VV_minus_VH_s1_mar` |
| 20 | `VV_s1_apr` |
| 21 | `VH_s1_apr` |
| 22 | `VV_minus_VH_s1_apr` |
| 23 | `VV_s1_may` |
| 24 | `VH_s1_may` |
| 25 | `VV_minus_VH_s1_may` |

Tiles are exported at 30 m as UInt16 values scaled to `0-10000`. Python input
normalization converts them to Float32 and divides by `10000.0`.

## Auxiliary Data

The workflow uses the Mato Grosso state boundary, an agricultural mask derived
from MapBiomas Collection 10, and aggregated IBGE/PAM 2023 statistics.

The agricultural mask is not redistributed in this repository. Users should
obtain the corresponding MapBiomas data directly from the official
MapBiomas/Google Earth Engine catalog. IBGE/PAM statistics are used only for
aggregated area comparison and not as pixel-level reference labels.

## Reference Samples

The final reference dataset contained 1,780 polygons, balanced between maize
and non-maize classes, with 890 polygons per class. The polygons were manually
interpreted in QGIS using optical mosaics, Sentinel-1 SAR layers, and
vegetation-index temporal profiles.

Vector labels were assigned to training, validation, and test subsets,
rasterized on the Input25 grid, and converted into balanced `256 x 256`
patches stored as training shards. Raster labels use `0` for non-maize, `1`
for maize, and `255` for ignored or unlabeled pixels.

## Data Not Included

The repository does not include:

- GeoTIFF tiles exported from Google Earth Engine;
- original vector reference samples;
- rasterized labels and training shards;
- model checkpoints;
- probability maps;
- full-resolution mosaics and final raster products;
- redistributed external datasets.

These artifacts are excluded because of file size, licensing constraints, and
their reproducibility from the provided scripts and documentation.
