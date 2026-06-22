"""
diagnose_truths.py
===================================================================
Per-truth-plot diagnostic for the mesh prototype.

For each example truth it reports, in local UTM:
  IoU_official  : official start vs truth
  IoU_field     : our current prediction (smooth-warp) vs truth   [from predictions_<slug>.geojson]
  IoU_raw       : the plot's OWN tight-search shift vs truth       [what the hybrid uses where support is high]
  support       : edge support of the raw match (alignment reliability)
  hybrid_pick   : per-plot better of {field, raw} -> projects the hybrid ceiling

This shows exactly which truths the hybrid lifts (high-support plots where
IoU_raw > IoU_field) and which stay field-driven (low support).

Also writes augmented_overlay_<slug>.png:
  green = truth, dotted red = official, white = field prediction (current),
  orange = raw-shift prediction (what the hybrid would use where support is high).

USAGE:  python diagnose_truths.py     # from the starter-kit root
===================================================================
"""

import os
import math
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from shapely.affinity import translate
from bhume import load
from bhume.geo import open_imagery, patch_for_plot
from bhume.io import read_predictions
from solution.experiments._common import discover_villages, SCRATCH, A5_DIR

VILLAGES = discover_villages()
SEARCH_M = 20.0
PAD_M = 36.0


def utm_for(geom):
    return f"EPSG:{32600 + int((geom.centroid.x + 180) // 6) + 1}"


def iou(a, b):
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def raw_shift(village, pn):
    """Tight-search FFT-chamfer shift for one plot. Returns (dx,dy ground m, support)."""
    geom = village.plots.loc[pn, "geometry"]
    isrc = open_imagery(village.imagery_path)
    bsrc = rasterio.open(village.boundaries_path)
    res = abs(isrc.res[0])
    to3857 = Transformer.from_crs("EPSG:4326", isrc.crs, always_xy=True)
    clat = Transformer.from_crs(isrc.crs, "EPSG:4326", always_xy=True).transform(
        *isrc.transform * (isrc.width / 2, isrc.height / 2))[1]
    cosl = math.cos(math.radians(clat))
    R = int(round(SEARCH_M / res))
    g = shp_transform(lambda x, y, z=None: to3857.transform(x, y), geom)
    minx, miny, maxx, maxy = g.bounds
    wi = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=isrc.transform)
    wb = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=bsrc.transform)
    H, W = int(round(wi.height)), int(round(wi.width))
    ti = isrc.window_transform(wi)
    bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0, resampling=Resampling.nearest)
    E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
    S = gaussian_filter((bnd > 0).astype(float), 1.2)
    corr = fftconvolve(S, E[::-1, ::-1], mode="same")
    cy, cx = np.array(corr.shape) // 2
    sub = corr[max(0, cy - R):cy + R + 1, max(0, cx - R):cx + R + 1]
    pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
    dy = (pj + max(0, cy - R)) - cy
    dx = (pi + max(0, cx - R)) - cx
    support = corr[cy + dy, cx + dx] / E.sum()
    isrc.close(); bsrc.close()
    return dx * res * cosl, -dy * res * cosl, float(support)


def run():
    for slug, bundle in VILLAGES.items():
        village = load(bundle)
        t = village.example_truths
        utm = utm_for(village.plots.geometry.iloc[0])
        pred = read_predictions(os.path.join(A5_DIR, f"predictions_{slug}_a5.geojson")).to_crs(utm)
        offu = village.plots.to_crs(utm); tru = t.to_crs(utm)
        to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
        print(f"\n########## {slug} ##########")
        print(f"{'plot':>6} | {'IoU_off':>7} {'IoU_field':>9} {'IoU_raw':>7} | {'sup':>4} | {'pick':>5} | gain(hybrid-field)")
        off_l, field_l, hyb_l = [], [], []
        for pn in t.index:
            o = offu.loc[pn, "geometry"]; tt = tru.loc[pn, "geometry"]
            iou_off = iou(o, tt)
            iou_field = iou(pred.loc[pn, "geometry"], tt) if pn in pred.index else iou_off
            dx, dy, sup = raw_shift(village, pn)
            iou_raw = iou(translate(o, dx, dy), tt)
            best = max(iou_field, iou_raw)
            pick = "raw" if iou_raw > iou_field else "field"
            off_l.append(iou_off); field_l.append(iou_field); hyb_l.append(best)
            print(f"{pn:>6} | {iou_off:7.3f} {iou_field:9.3f} {iou_raw:7.3f} | {sup:4.2f} | {pick:>5} | {best-iou_field:+.3f}")
        print(f"  median IoU: official {np.median(off_l):.3f} | field {np.median(field_l):.3f} "
              f"| hybrid(projected) {np.median(hyb_l):.3f}  "
              f"| accurate@.5 field {np.mean([x>=.5 for x in field_l]):.0%} -> hybrid {np.mean([x>=.5 for x in hyb_l]):.0%}")

    render_overlays()


def render_overlays():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    merc = lambda gm: shp_transform(lambda x, y, z=None: tf.transform(x, y), gm)
    def ring(ax, gm, **kw):
        g = gm.geoms[0] if gm.geom_type == "MultiPolygon" else gm
        ax.add_patch(MPoly(np.array(g.exterior.coords), closed=True, fill=False, **kw))
    for slug, bundle in VILLAGES.items():
        village = load(bundle); t = village.example_truths
        utm = utm_for(village.plots.geometry.iloc[0])
        pred = read_predictions(os.path.join(A5_DIR, f"predictions_{slug}_a5.geojson"))
        to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
        to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
        pns = list(t.index); cols = 3; rows = (len(pns) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows)); axes = np.array(axes).reshape(-1)
        with open_imagery(village.imagery_path) as isrc:
            for k, pn in enumerate(pns):
                ax = axes[k]; geom = village.plots.loc[pn, "geometry"]
                patch = patch_for_plot(isrc, geom, pad_m=42); L, B, Rt, T = patch.bounds
                ax.imshow(patch.image, extent=[L, Rt, B, T], origin="upper")
                ring(ax, merc(geom), edgecolor="red", lw=1.4, linestyle="--")
                ring(ax, merc(t.loc[pn, "geometry"]), edgecolor="lime", lw=1.8)
                if pn in pred.index:
                    ring(ax, merc(pred.loc[pn, "geometry"]), edgecolor="white", lw=1.6)
                dx, dy, sup = raw_shift(village, pn)
                gu = shp_transform(lambda x, y, z=None: to_utm.transform(x, y), geom)
                gu = translate(gu, dx, dy)
                ring(ax, merc(shp_transform(lambda x, y, z=None: to_wgs.transform(x, y), gu)),
                     edgecolor="orange", lw=1.6)
                ax.set_title(f"{slug[:2]} plot {pn} (sup {sup:.2f})", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            for k in range(len(pns), len(axes)): axes[k].axis("off")
        fig.suptitle(f"{slug}: green=truth  red=official  white=field(current)  orange=raw(hybrid)", fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, f"augmented_overlay_{slug}.png"), dpi=110); plt.close(fig)
        print(f"saved augmented_overlay_{slug}.png")


if __name__ == "__main__":
    run()
