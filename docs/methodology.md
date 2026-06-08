# Methodology

## Multisensor Input

The 25-channel input combines optical reflectance, vegetation response, valid
observation counts, and Sentinel-1 SAR. The two optical periods represent crop
development and senescence, while monthly SAR mosaics provide complementary
structural information under cloudy conditions.

Detailed sources and channel order are documented in
[`data_sources.md`](data_sources.md).

## Reference Labels And Training Patches

Manually interpreted maize and non-maize polygons were split into training,
validation, and test subsets. They were rasterized on the Input25 grid using
`0` for non-maize, `1` for maize, and `255` for ignored pixels.

Balanced positive and negative `256 x 256` patches were sampled and stored as
compressed shards. Inputs use `(N, H, W, C)` and labels use `(N, H, W)`.

## U-Net 2D

The model is a 25-channel 2D U-Net for binary semantic segmentation. Training
uses AdamW and a combined BCE and Dice loss; ignored pixels are excluded from
loss and metrics.

The selected evaluation produced precision `0.967`, recall `0.927`, F1-score
`0.946`, IoU `0.898`, and accuracy `0.951`.

## Inference And Postprocessing

The model predicts georeferenced probability tiles with sliding-window
inference. Tiles are mosaicked, thresholded at `0.25`, and constrained by the
C10 agricultural mask:

```python
final = ((probability >= 0.25) & (agricultural_mask == 1)).astype("uint8")
```

Mapped area is calculated using `900 m2` per positive pixel. The final mapped
area is compared with aggregated IBGE/PAM 2023 statistics; this comparison is
not a substitute for independent pixel-level validation.
