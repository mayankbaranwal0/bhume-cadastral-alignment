#!/usr/bin/env python3
"""
Visual previews for a village bundle — no GIS app needed.

For each village it writes, into previews/<village>/:
  - overview.png        full imagery with every official plot outline drawn on top
  - boundaries.png      the rough boundary-hint raster as grayscale
  - truth_<pn>.png      a zoom around each example-truth plot:
                          RED  = official (shifted) boundary
                          GREEN= hand-aligned truth boundary
                        (the gap between them IS the drift you must correct)

Run:
    .venv/Scripts/python preview.py                 # both villages
    .venv/Scripts/python preview.py data/Malatavadi # just one
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry.base import BaseGeometry

MAX_OVERVIEW_PX = 2200   # cap the long edge of the full-village overview
PAD_M = 25.0             # metres of context around a truth-plot zoom


def _coords_to_pixels(geom, transform):
    """Map a shapely geometry (in raster CRS) to a flat list of (col,row) rings."""
    inv = ~transform
    rings = []
    polys = geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]
    for poly in polys:
        col_row = [inv * (x, y) for x, y in poly.exterior.coords]
        rings.append(col_row)
    return rings


def _draw_geoms(draw, geoms, transform, color, width=2):
    for g in geoms:
        if g is None or g.is_empty:
            continue
        for ring in _coords_to_pixels(g, transform):
            draw.line(ring, fill=color, width=width)


def render_overview(src, plots_in_crs, out_path: Path):
    """Full imagery, decimated to a sane size, with all plot outlines."""
    scale = max(src.width, src.height) / MAX_OVERVIEW_PX
    scale = max(scale, 1.0)
    out_w, out_h = int(src.width / scale), int(src.height / scale)
    rgb = src.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=Resampling.bilinear)
    img = Image.fromarray(np.transpose(rgb, (1, 2, 0)))
    # transform for the decimated array
    transform = src.transform * rasterio.Affine.scale(src.width / out_w, src.height / out_h)
    draw = ImageDraw.Draw(img)
    _draw_geoms(draw, plots_in_crs.geometry, transform, (255, 60, 60), width=1)
    img.save(out_path)
    return out_w, out_h


def render_boundaries(path: Path, out_path: Path):
    with rasterio.open(path) as src:
        scale = max(src.width, src.height) / MAX_OVERVIEW_PX
        scale = max(scale, 1.0)
        out_w, out_h = int(src.width / scale), int(src.height / scale)
        band = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype('float32')
    lo, hi = np.nanpercentile(band, 2), np.nanpercentile(band, 98)
    norm = np.clip((band - lo) / (hi - lo + 1e-9), 0, 1) if hi > lo else band * 0
    Image.fromarray((norm * 255).astype('uint8')).save(out_path)


def render_truth_zoom(src, official: BaseGeometry, truth: BaseGeometry, out_path: Path):
    """Crop around official+truth, draw official(red) vs truth(green)."""
    minx, miny, maxx, maxy = official.union(truth).bounds
    left, bottom, right, top = minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M
    dl, db, dr, dt = src.bounds
    left, bottom = max(left, dl), max(bottom, db)
    right, top = min(right, dr), min(top, dt)
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    rgb = src.read([1, 2, 3], window=window)
    img = Image.fromarray(np.transpose(rgb, (1, 2, 0)))
    # upscale small crops so outlines are visible
    if max(img.size) < 400:
        f = int(np.ceil(400 / max(img.size)))
        img = img.resize((img.width * f, img.height * f), Image.NEAREST)
        transform = src.window_transform(window) * rasterio.Affine.scale(1 / f, 1 / f)
    else:
        transform = src.window_transform(window)
    draw = ImageDraw.Draw(img)
    _draw_geoms(draw, [official], transform, (255, 60, 60), width=2)   # official = red
    _draw_geoms(draw, [truth], transform, (60, 255, 60), width=2)      # truth = green
    img.save(out_path)


def preview_village(village_dir: Path):
    name = village_dir.name
    out_dir = Path('previews') / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'=== {name} ===')

    plots = gpd.read_file(village_dir / 'input.geojson')
    plots['plot_number'] = plots['plot_number'].astype(str)
    plots = plots.set_index('plot_number', drop=False)

    with rasterio.open(village_dir / 'imagery.tif') as src:
        plots_crs = plots.to_crs(src.crs)
        w, h = render_overview(src, plots_crs, out_dir / 'overview.png')
        print(f'  overview.png        ({w}x{h}, {len(plots)} plots outlined)')

        truths_path = village_dir / 'example_truths.geojson'
        if truths_path.exists():
            truths = gpd.read_file(truths_path)
            truths['plot_number'] = truths['plot_number'].astype(str)
            truths = truths.set_index('plot_number', drop=False).to_crs(src.crs)
            for pn in truths.index:
                if pn not in plots_crs.index:
                    continue
                render_truth_zoom(
                    src, plots_crs.loc[pn, 'geometry'], truths.loc[pn, 'geometry'],
                    out_dir / f'truth_{pn}.png')
            print(f'  truth_<pn>.png      ({len(truths)} zooms: red=official, green=truth)')

    bpath = village_dir / 'boundaries.tif'
    if bpath.exists():
        render_boundaries(bpath, out_dir / 'boundaries.png')
        print('  boundaries.png      (rough hint raster, grayscale)')
    print(f'  -> {out_dir}\\')


def main(argv):
    if len(argv) > 1:
        dirs = [Path(argv[1])]
    else:
        dirs = [p.parent for p in Path('data').glob('*/input.geojson')]
    if not dirs:
        print('No village bundles found under data/')
        return
    for d in dirs:
        preview_village(d)


if __name__ == '__main__':
    main(sys.argv)
