// =====================================================================
// Flood explorer for Greater Mumbai - Sentinel-1 radar, change detection
// Paste this whole file into the Earth Engine Code Editor and press Run.
//   https://code.earthengine.google.com
//
// Idea: water is dark for radar. A square that was NOT dark in the dry season
// but IS dark during the monsoon is probably flooded / waterlogged.
//   before = dry-season radar picture   (median of many images)
//   after  = the DARKEST value each square reached during the monsoon
//   flood  = it got much darker AND it is dark enough to be water
// Then we remove things that also look like water: the sea and lakes, smooth
// tarmac (dark all year), steep ground (radar shadow) and tiny noise patches.
//
// Why the whole monsoon and not one day? Mumbai's flood water drains in hours, but the
// satellite passes only every 6-12 days. One day usually has no image at all. Over a whole
// monsoon we get many passes, so we can find the places that flood again and again.
// =====================================================================

// ---------- 0. SETTINGS - change these and press Run again ----------
var YEAR         = 2020;          // which monsoon
var MODE         = 'season';      // 'season' = darkest picture of June-Sept (recommended)
                                  // 'event'  = only the days AFTER_START .. AFTER_END
var AFTER_START  = '2020-08-05';  // used only when MODE = 'event'
var AFTER_END    = '2020-08-20';  // keep at least 12 days, or there may be no image
var PASS_MANUAL  = '';            // '' = pick the satellite direction with more images
                                  // or force 'ASCENDING' / 'DESCENDING'
var DROP_DB      = -3;            // flood if the signal fell by at least this many dB
var WATER_DB     = -15;           // ... and is dark enough: this level or lower
var MAX_SLOPE    = 5;             // ignore ground steeper than this (degrees)
var MIN_PATCH    = 8;             // ignore flood patches smaller than this many pixels

var BEFORE_START = YEAR + '-01-01';   // dry season, no flood
var BEFORE_END   = YEAR + '-05-01';
var afterStart = (MODE === 'season') ? YEAR + '-06-01' : AFTER_START;
var afterEnd   = (MODE === 'season') ? YEAR + '-10-01' : AFTER_END;

// ---------- 1. Study area: a box around Greater Mumbai ----------
var mumbai = ee.Geometry.Rectangle([72.766, 18.882, 72.992, 19.280]);
Map.centerObject(mumbai, 11);

// ---------- 2. Sentinel-1 images (VV polarisation, already in dB) ----------
var s1All = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(mumbai)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .select('VV');
print('All Sentinel-1 images over the box, any date:', s1All.size());

// The satellite passes going north (ASCENDING) or going south (DESCENDING). Mumbai may be
// covered in only one direction. Before and after must use the SAME direction, so pick the
// direction that has more images from January to the end of the period.
var nAsc  = s1All.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
                 .filterDate(BEFORE_START, afterEnd).size();
var nDesc = s1All.filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
                 .filterDate(BEFORE_START, afterEnd).size();
print('Images in this period - ASCENDING:', nAsc, ' DESCENDING:', nDesc);
var PASS = (PASS_MANUAL === '')
  ? ee.Algorithms.If(nAsc.gte(nDesc), 'ASCENDING', 'DESCENDING')
  : PASS_MANUAL;
print('Direction used:', PASS);

var s1 = s1All.filter(ee.Filter.eq('orbitProperties_pass', PASS));
var beforeCol = s1.filterDate(BEFORE_START, BEFORE_END);
var afterCol  = s1.filterDate(afterStart, afterEnd);
print('Images BEFORE (dry season):', beforeCol.size(), ' <- must not be 0');
print('Images AFTER (' + MODE + '):', afterCol.size(), ' <- must not be 0');

// ---------- 3. Two pictures, smoothed to reduce radar speckle ----------
function smooth(img) {
  return img.focal_median(30, 'circle', 'meters');
}
var before = smooth(beforeCol.median()).clip(mumbai);
var after  = (MODE === 'season')
  ? afterCol.map(smooth).min().clip(mumbai)          // darkest value seen in the monsoon
  : smooth(afterCol.mosaic()).clip(mumbai);          // the picture(s) of those days
var diff   = after.subtract(before);                 // negative = became darker

// ---------- 4. Flood = darker AND dark enough, minus look-alikes ----------
var candidate = diff.lt(DROP_DB).and(after.lt(WATER_DB));

var permanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence').gt(10).unmask(0);     // water seen in >10 % of years
var alwaysDark = before.lt(WATER_DB);         // dark already in the dry season
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));

var flood = candidate
  .and(permanentWater.not())
  .and(alwaysDark.not())
  .and(slope.lt(MAX_SLOPE))
  .rename('flood');

// drop tiny patches (noise): keep groups of at least MIN_PATCH touching pixels
var patch = flood.selfMask().connectedPixelCount(25, true);
var floodClean = flood.selfMask().updateMask(patch.gte(MIN_PATCH));

// ---------- 5. How much is flooded? ----------
var area = floodClean.multiply(ee.Image.pixelArea()).reduceRegion({
  reducer: ee.Reducer.sum(), geometry: mumbai, scale: 30, maxPixels: 1e9
});
print('Flooded area inside the box (km2):', ee.Number(area.get('flood')).divide(1e6));

// ---------- 6. Look at it: switch layers on/off in the Layers menu ----------
var gray = {min: -25, max: 0};
Map.addLayer(before, gray, 'Radar BEFORE (dry)', false);
Map.addLayer(after,  gray, 'Radar AFTER (darkest in monsoon)', false);
Map.addLayer(diff, {min: -8, max: 8, palette: ['0000ff', 'ffffff', 'ff0000']},
             'Change in dB (blue = darker)', false);
Map.addLayer(floodClean, {palette: ['00ffff']}, 'FLOOD (cyan)');
Map.addLayer(ee.FeatureCollection([ee.Feature(mumbai)]).style({color: 'red', fillColor: '00000000'}),
             {}, 'Study box');

// ---------- 7. (optional) save the flood mask to your Google Drive ----------
// Remove the two // at the start of each line to use it. Later our Python
// script will do the export onto the exact 30 m grid of this project.
// Export.image.toDrive({image: floodClean.unmask(0).toByte(), description: 'flood_' + YEAR,
//                       region: mumbai, scale: 30, crs: 'EPSG:32643', maxPixels: 1e9});
