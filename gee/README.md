# Google Earth Engine Input Export

`export_input25_mt2023_l8l9_s2_s1.js` is the main input-export script used to
build the 25-channel stack for the final model.

The stack contains:

- two Landsat 8/9 and Sentinel-2 optical median mosaics;
- two optical valid-observation-count bands;
- three monthly Sentinel-1 SAR median mosaics.

The script expects a user-imported geometry named `geometrico`. It exports
one-degree GeoTIFF tiles at 30 m as UInt16 values scaled to `0-10000`. Divide
the values by `10000.0` in Python.

Exported files are not versioned in this repository. Band order, input
collections, auxiliary datasets, and reference samples are documented in
`docs/data_sources.md`.
