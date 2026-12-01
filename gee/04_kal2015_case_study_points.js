// DSC 190 – 2015 case study: burned vs unburned points tracked every year 2010–2024.
// Produces one row per point: lon, lat, province code, raw 2014 class, grouped land cover 2010–2024,
// burned flag 2010–2024, distance to oil palm in 2014 (km).
// Run interactively in the Earth Engine Code Editor (project dsc190-kalimantan). Took ~3 minutes for 60,000 points.
//
// Sampling: Kalimantan split into 1°x1° tiles. In each tile, stratifiedSample draws
//   burned points (pixels burned in 2015) in proportion to the tile's 2015 burned area (20,000 total), and
//   unburned points (pixels not burned in 2015) in proportion to the tile's unburned land area (40,000 total).
// Tile allocations came from a 0.05° burned-fraction grid (data/burn_grid_005deg.json); see data/kal2015_raw/tile_areas.json.
// Because allocation is proportional to area, points are spread evenly within each group (equal weights up to rounding).

var FIRE = ee.Image('projects/mapbiomas-public/assets/indonesia/fire/collection2/mapbiomas_indonesia_fire_collection2_annual_burned_v1');
var LULC = ee.Image('projects/mapbiomas-public/assets/indonesia/lulc/collection4_1/mapbiomas_indonesia_collection41_coverage_v1');

var provFC = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.eq('ADM0_NAME', 'Indonesia'))
  .filter(ee.Filter.stringContains('ADM1_NAME', 'Kalimantan'))
  .map(function (f) {
    return f.set('pcode', ee.Dictionary({'Kalimantan Barat': 1, 'Kalimantan Tengah': 2,
                                         'Kalimantan Selatan': 3, 'Kalimantan Timur': 4}).get(f.get('ADM1_NAME')));
  });

// 1 Forest, 2 Non-forest natural (scrub), 3 Oil palm, 4 Pulpwood, 5 Other agriculture, 6 Other
function grp(img) {
  return img.remap([3,5,6,76,4,10,11,12,13,35,9,14,15,18,19,20,21,36,39,40,41],
                   [1,1,1,1,2,2,2,2,2,3,4,5,5,5,5,5,5,5,5,5,5], 6);
}

var bands = [];
for (var y = 2010; y <= 2024; y++) bands.push(grp(LULC.select('classification_' + y)).rename('lc_' + y));
for (var y2 = 2010; y2 <= 2024; y2++) bands.push(FIRE.select('burned_area_' + y2).unmask(0).gt(0).rename('burn_' + y2));

var lc14 = LULC.select('classification_2014');
var proj300 = lc14.projection().atScale(300);
// distance to nearest oil palm pixel (2014), on a 300 m grid, capped at 64 cells (~19 km)
var dist = lc14.eq(35).reproject(proj300).fastDistanceTransform(64).sqrt().reproject(proj300).multiply(0.3).rename('dist_km');
var prov = ee.Image().int().paint(provFC, 'pcode').rename('prov');

var stack = ee.Image.cat(bands.concat([lc14.rename('lc_raw_2014'), dist, prov, ee.Image.pixelLonLat()]))
  .updateMask(prov.mask())
  .addBands(FIRE.select('burned_area_2015').unmask(0).gt(0).rename('cls'));

var COLS = ['longitude', 'latitude', 'prov', 'lc_raw_2014'];
for (var a = 2010; a <= 2024; a++) COLS.push('lc_' + a);
for (var b = 2010; b <= 2024; b++) COLS.push('burn_' + b);
COLS.push('dist_km');

// One tile: group 'B' (burned) or 'U' (unburned), rect [xmin, ymin, xmax, ymax], n points, seed
function sampleTile(group, rect, n, seed) {
  var cp = group === 'B' ? [0, n] : [n, 0];
  var fc = stack.stratifiedSample({
    numPoints: 0, classBand: 'cls', classValues: [0, 1], classPoints: cp,
    region: ee.Geometry.Rectangle(rect, null, false), scale: 30, seed: seed, tileScale: 8, geometries: false
  });
  return fc.reduceColumns(ee.Reducer.toList(COLS.length), COLS).get('list');
}

// Example (one tile). The full run loops over the tile list in data/kal2015_raw/tile_areas.json
// (burned tiles seeded 1000+i, unburned tiles 5000+i), 6 requests at a time, and writes lines of
// key|lon|lat|prov|lc_raw_2014|lc digits|burn bits|dist_km into data/kal2015_raw/part1.txt.
print(sampleTile('B', [111.5, -3.6, 112.5, -2.6], 10, 1));
