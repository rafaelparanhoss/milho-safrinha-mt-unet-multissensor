// Export the 25-channel input stack used for second-crop maize mapping in Mato Grosso.
// Output: two optical windows, two optical valid counts, and three monthly SAR mosaics.

var filterGeom = geometrico;

var SCALE = 30;
var TILE_DEG = 1.0;
var BATCH_START = 0;
var BATCH_SIZE = 170;
var DRIVE_FOLDER = 'GEE_Exports';
var PREFIX = 'mt2023_input25_l8l9_s2_s1';
var SCALE_U16 = 10000;
var VALID_COUNT_MAX = 60;

var LON_MIN = -62.0;
var LON_MAX = -49.0;
var LAT_MIN = -19.0;
var LAT_MAX = -6.0;

var LANDSAT_CLOUD_COVER_LAND_MAX = 70;
var S2_CLOUDY_PIXEL_PERCENTAGE_MAX = 80;
var S2_CLOUD_PROBABILITY_MAX = 50;

var OPTICAL_BANDS = ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2', 'EVI2'];
var SAR_BANDS = ['VV', 'VH', 'VV_minus_VH'];
var FINAL_BAND_ORDER = [
  'BLUE_opt_mar01_may15',
  'GREEN_opt_mar01_may15',
  'RED_opt_mar01_may15',
  'NIR_opt_mar01_may15',
  'SWIR1_opt_mar01_may15',
  'SWIR2_opt_mar01_may15',
  'EVI2_opt_mar01_may15',
  'BLUE_opt_mar01_may31',
  'GREEN_opt_mar01_may31',
  'RED_opt_mar01_may31',
  'NIR_opt_mar01_may31',
  'SWIR1_opt_mar01_may31',
  'SWIR2_opt_mar01_may31',
  'EVI2_opt_mar01_may31',
  'vc_opt_mar01_may15',
  'vc_opt_mar01_may31',
  'VV_s1_mar',
  'VH_s1_mar',
  'VV_minus_VH_s1_mar',
  'VV_s1_apr',
  'VH_s1_apr',
  'VV_minus_VH_s1_apr',
  'VV_s1_may',
  'VH_s1_may',
  'VV_minus_VH_s1_may'
];

var OPTICAL_WINDOWS = [
  {id: 'mar01_may15', start: '2023-03-01', end: '2023-05-16'},
  {id: 'mar01_may31', start: '2023-03-01', end: '2023-06-01'}
];

var SAR_WINDOWS = [
  {id: 'mar', start: '2023-03-01', end: '2023-04-01'},
  {id: 'apr', start: '2023-04-01', end: '2023-05-01'},
  {id: 'may', start: '2023-05-01', end: '2023-06-01'}
];

var OPTICAL_CLAMPS = {
  BLUE: [0.01595, 0.04951],
  GREEN: [0.03060, 0.09178],
  RED: [0.02194, 0.11313],
  NIR: [0.21212, 0.57083],
  SWIR1: [0.11381, 0.31733],
  SWIR2: [0.04431, 0.20469],
  EVI2: [0.30085, 1.01173]
};

var SAR_CLAMPS = {
  VV: [-22, -5],
  VH: [-30, -10],
  VV_minus_VH: [0, 12]
};

function safeTag(value) {
  return String(value.toFixed(2)).replace(/\./g, 'p');
}

function addEVI2(image) {
  var evi2 = image.expression(
    '2.5 * ((NIR - RED) / (NIR + 2.4 * RED + 1.0))',
    {NIR: image.select('NIR'), RED: image.select('RED')}
  ).rename('EVI2');
  return image.addBands(evi2);
}

function prepLandsat(image) {
  var qaMask = image.select('QA_PIXEL').bitwiseAnd(parseInt('111111', 2)).eq(0);
  var saturationMask = image.select('QA_RADSAT').eq(0);
  var optical = image.select(
    ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'],
    ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
  ).multiply(0.0000275).add(-0.2).toFloat();
  return addEVI2(optical)
    .updateMask(qaMask)
    .updateMask(saturationMask)
    .copyProperties(image, ['system:time_start']);
}

function landsatCollection(startDate, endDate) {
  return ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterBounds(filterGeom)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.lt('CLOUD_COVER_LAND', LANDSAT_CLOUD_COVER_LAND_MAX))
    .map(prepLandsat)
    .select(OPTICAL_BANDS);
}

function joinedSentinel2Collection(startDate, endDate) {
  var surfaceReflectance = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(filterGeom)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', S2_CLOUDY_PIXEL_PERCENTAGE_MAX));
  var cloudProbability = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
    .filterBounds(filterGeom)
    .filterDate(startDate, endDate);
  return ee.ImageCollection(ee.Join.saveFirst('cloud_probability').apply({
    primary: surfaceReflectance,
    secondary: cloudProbability,
    condition: ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'})
  })).filter(ee.Filter.notNull(['cloud_probability']));
}

function prepSentinel2(image) {
  var scl = image.select('SCL');
  var sclMask = scl.neq(0)
    .and(scl.neq(1))
    .and(scl.neq(3))
    .and(scl.neq(8))
    .and(scl.neq(9))
    .and(scl.neq(10))
    .and(scl.neq(11));
  var cloudMask = ee.Image(image.get('cloud_probability'))
    .select('probability')
    .lt(S2_CLOUD_PROBABILITY_MAX);
  var optical = image.select(
    ['B2', 'B3', 'B4', 'B8A', 'B11', 'B12'],
    ['BLUE', 'GREEN', 'RED', 'NIR', 'SWIR1', 'SWIR2']
  ).multiply(0.0001).toFloat().resample('bilinear');
  return addEVI2(optical)
    .updateMask(sclMask)
    .updateMask(cloudMask)
    .copyProperties(image, ['system:time_start']);
}

function sentinel2Collection(startDate, endDate) {
  return joinedSentinel2Collection(startDate, endDate)
    .map(prepSentinel2)
    .select(OPTICAL_BANDS);
}

function normalizeBand(image, bandName, clamps) {
  var limits = clamps[bandName];
  return image.select(bandName)
    .clamp(limits[0], limits[1])
    .unitScale(limits[0], limits[1])
    .rename(bandName);
}

function normalizeBands(image, bandNames, clamps) {
  var normalized = ee.Image([]);
  bandNames.forEach(function(bandName) {
    normalized = normalized.addBands(normalizeBand(image, bandName, clamps));
  });
  return normalized.toFloat();
}

function namesWithSuffix(names, suffix) {
  return names.map(function(name) {
    return name + '_' + suffix;
  });
}

function makeOpticalWindow(windowDef) {
  var collection = landsatCollection(windowDef.start, windowDef.end)
    .merge(sentinel2Collection(windowDef.start, windowDef.end));
  var mosaic = normalizeBands(collection.median(), OPTICAL_BANDS, OPTICAL_CLAMPS)
    .select(OPTICAL_BANDS, namesWithSuffix(OPTICAL_BANDS, 'opt_' + windowDef.id));
  var validCount = collection.select('RED')
    .count()
    .unmask(0)
    .clamp(0, VALID_COUNT_MAX)
    .divide(VALID_COUNT_MAX)
    .rename('vc_opt_' + windowDef.id)
    .toFloat();
  return {mosaic: mosaic, validCount: validCount};
}

function prepSentinel1(image) {
  var vv = image.select('VV').toFloat();
  var vh = image.select('VH').toFloat();
  return vv.rename('VV')
    .addBands(vh.rename('VH'))
    .addBands(vv.subtract(vh).rename('VV_minus_VH'))
    .copyProperties(image, ['system:time_start']);
}

function sentinel1Collection(startDate, endDate) {
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(filterGeom)
    .filterDate(startDate, endDate)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH'])
    .map(prepSentinel1)
    .select(SAR_BANDS);
}

function makeSarWindow(windowDef) {
  var mosaic = sentinel1Collection(windowDef.start, windowDef.end).median();
  return normalizeBands(mosaic, SAR_BANDS, SAR_CLAMPS)
    .select(SAR_BANDS, namesWithSuffix(SAR_BANDS, 's1_' + windowDef.id));
}

function exportTile(image, name, tile) {
  Export.image.toDrive({
    image: image.clip(tile).multiply(SCALE_U16).round().toUint16(),
    description: name,
    folder: DRIVE_FOLDER,
    fileNamePrefix: name,
    region: tile,
    scale: SCALE,
    maxPixels: 1e13,
    fileFormat: 'GeoTIFF',
    formatOptions: {cloudOptimized: true}
  });
}

var optical1 = makeOpticalWindow(OPTICAL_WINDOWS[0]);
var optical2 = makeOpticalWindow(OPTICAL_WINDOWS[1]);
var input25 = ee.Image([])
  .addBands(optical1.mosaic)
  .addBands(optical2.mosaic)
  .addBands(optical1.validCount)
  .addBands(optical2.validCount)
  .addBands(makeSarWindow(SAR_WINDOWS[0]))
  .addBands(makeSarWindow(SAR_WINDOWS[1]))
  .addBands(makeSarWindow(SAR_WINDOWS[2]))
  .select(FINAL_BAND_ORDER)
  .toFloat();

var index = 0;
var tasks = 0;
for (var lon = LON_MIN; lon < LON_MAX; lon += TILE_DEG) {
  for (var lat = LAT_MIN; lat < LAT_MAX; lat += TILE_DEG) {
    if (index >= BATCH_START && index < BATCH_START + BATCH_SIZE) {
      var tile = ee.Geometry.Rectangle([lon, lat, lon + TILE_DEG, lat + TILE_DEG], null, false);
      var name = PREFIX + '_x' + safeTag(lon) + '_y' + safeTag(lat);
      exportTile(input25, name, tile);
      tasks += 1;
    }
    index += 1;
  }
}

print('Input25 bands', input25.bandNames());
print('Tasks created', tasks);
