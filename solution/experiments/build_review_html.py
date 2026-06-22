"""Build the interactive review map — a self-contained Leaflet HTML per village.

Our lightweight stand-in for a deployed review console: open the file, see every
parcel coloured by calibrated confidence over satellite imagery, toggle the official
(drifted) boundary against our correction, and click any parcel for its decision and
signals. No build step, no backend, no new Python dependency — Leaflet loads from a
CDN and the basemap is Esri World Imagery. (We deliberately do NOT bake imagery tiles
or ship a React app; the static gallery already carries the pixel-exact story, and a
thin artifact you can open anywhere fits the same restraint as the method itself.)

Corrected geometry + confidence/notes come from the archived A5 predictions
(solution/artifacts/predictions/a5_solution/), NOT data/<slug>/predictions.geojson. Official
geometry comes from data/<slug>/input.geojson.

    PYTHONPATH=$(pwd) python solution/experiments/build_review_html.py

Writes solution/artifacts/review_<label>.html, one per village.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd

from bhume import load
from bhume.io import read_predictions

ROOT = Path(__file__).resolve().parents[2]
A5 = ROOT / 'solution' / 'artifacts' / 'predictions' / 'a5_solution'
OUT = ROOT / 'solution' / 'artifacts'

VILLAGES = [
    ('34855_vadnerbhairav_chandavad_nashik', 'VADNERBHAIRAV', 'Vadnerbhairav'),
    ('12429_malatavadi_chandgad_kolhapur', 'MALATAVADI', 'Malatavadi'),
]


def _fc(gdf, props):
    """GeoJSON FeatureCollection from a gdf, coords snapped to ~0.1 m to keep the file small."""
    g = gdf.copy()
    g['geometry'] = g.geometry.set_precision(1e-6)
    feats = []
    for _, r in g.iterrows():
        feats.append({
            'type': 'Feature',
            'properties': {k: (None if (r[k] is None or (isinstance(r[k], float) and r[k] != r[k])) else r[k]) for k in props},
            'geometry': r['geometry'].__geo_interface__,
        })
    return {'type': 'FeatureCollection', 'features': feats}


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BhuMe review — __LABEL__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body,#map{height:100%;margin:0;background:#18181b}
  .leaflet-popup-content{font:13px/1.45 system-ui,sans-serif;margin:10px 12px}
  .leaflet-popup-content b{font-size:14px}
  .panel{position:absolute;z-index:1000;top:10px;left:10px;background:rgba(24,24,27,.92);
    color:#e4e4e7;font:13px/1.5 system-ui,sans-serif;padding:12px 14px;border-radius:8px;max-width:300px}
  .panel h1{font-size:15px;margin:0 0 6px}
  .panel .sub{color:#a1a1aa;font-size:12px;margin-bottom:8px}
  .legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
  .legend .ln{display:inline-block;width:14px;height:0;margin-right:6px;vertical-align:4px}
  .legend div{margin-top:3px}
  .controls{position:absolute;z-index:1000;top:10px;right:10px;background:rgba(24,24,27,.92);
    color:#e4e4e7;font:13px system-ui,sans-serif;padding:10px 12px;border-radius:8px}
  .controls label{display:block;margin:3px 0;cursor:pointer}
  .leaflet-popup-content{color:#27272a}
  .pp b{color:#09090b}
  .row{color:#3f3f46}
</style>
</head>
<body>
<div id="map"></div>
<div class="panel">
  <h1>BhuMe — __LABEL__</h1>
  <div class="sub">__SUB__</div>
  <div class="legend">
    <div><i style="background:#22c55e"></i>high confidence (≥ 0.75)</div>
    <div><i style="background:#f59e0b"></i>medium (0.50–0.75)</div>
    <div><i style="background:#ef4444"></i>low (&lt; 0.50)</div>
    <div><i style="background:#9ca3af"></i>flagged · kept official</div>
    <div style="margin-top:6px"><span class="ln" style="border-top:2px solid #fff"></span>our prediction (outline)</div>
    <div><span class="ln" style="border-top:2px dashed #38bdf8"></span>official drifted (before)</div>
    <div style="margin-top:6px;color:#a1a1aa;font-size:12px">fill = confidence · click a parcel for details · toggle layers top-right</div>
  </div>
</div>
<div class="controls">
  <label><input type="checkbox" id="t-cor" checked> Corrected (our boundary)</label>
  <label><input type="checkbox" id="t-off"> Official (drifted) — before</label>
</div>
<script>
var CORRECTED = __CORRECTED__;
var OFFICIAL = __OFFICIAL__;

var map = L.map('map',{preferCanvas:true});
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:21,maxNativeZoom:19,attribution:'Imagery © Esri'}).addTo(map);

function tier(conf){
  if(conf>=0.75) return '#22c55e';
  if(conf>=0.50) return '#f59e0b';
  return '#ef4444';
}
function corStyle(f){
  var p=f.properties;
  if(p.status==='flagged'||p.confidence==null)
    return {color:'#9ca3af', weight:1, fillColor:'#9ca3af', fillOpacity:0.12};
  // grader convention: white outline = our prediction; fill colour = confidence
  return {color:'#ffffff', weight:1, fillColor:tier(p.confidence),
    fillOpacity: 0.20+0.55*p.confidence};
}
function popup(f){
  var p=f.properties;
  var c=(p.confidence==null)?'—':(+p.confidence).toFixed(2);
  return '<div class="pp"><b>Plot '+p.plot_number+'</b><br>'+
    '<span class="row">status: <b>'+p.status+'</b></span><br>'+
    '<span class="row">confidence: <b>'+c+'</b></span><br>'+
    '<span class="row">'+(p.method_note||'')+'</span></div>';
}

var cor = L.geoJSON(CORRECTED,{style:corStyle,
  onEachFeature:function(f,l){l.bindPopup(popup(f))}}).addTo(map);
var off = L.geoJSON(OFFICIAL,{style:{color:'#38bdf8',weight:2,dashArray:'5,4',fill:false}});

map.fitBounds(cor.getBounds());
document.getElementById('t-cor').onchange=function(e){e.target.checked?cor.addTo(map):map.removeLayer(cor)};
document.getElementById('t-off').onchange=function(e){e.target.checked?off.addTo(map):map.removeLayer(off)};
</script>
</body>
</html>
"""


def build(slug, key, label):
    village = load(ROOT / 'data' / slug)
    preds = read_predictions(A5 / f'predictions_{key}_a5.geojson')

    corrected = _fc(preds, ['plot_number', 'status', 'confidence', 'method_note'])
    official = _fc(village.plots.reset_index(drop=True), ['plot_number'])

    n_cor = sum(1 for f in corrected['features'] if f['properties']['status'] == 'corrected')
    n_flag = len(corrected['features']) - n_cor
    sub = f'{len(corrected["features"])} plots · {n_cor} corrected · {n_flag} flagged · A5 predictions'

    html = (HTML
            .replace('__LABEL__', label)
            .replace('__SUB__', sub)
            .replace('__CORRECTED__', json.dumps(corrected, separators=(',', ':')))
            .replace('__OFFICIAL__', json.dumps(official, separators=(',', ':'))))
    out = OUT / f'review_{label.lower()}.html'
    out.write_text(html, encoding='utf-8')
    kb = out.stat().st_size / 1024
    print(f'  wrote {out.relative_to(ROOT)}  ({kb:.0f} KB) — {sub}')


def main():
    print('Building interactive review maps (source: A5 archived predictions)...')
    for spec in VILLAGES:
        build(*spec)
    print('Done. Open the HTML files in any browser.')


if __name__ == '__main__':
    main()
