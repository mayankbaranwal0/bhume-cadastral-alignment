"""
hybrid.py
===================================================================
BIDIRECTIONAL HYBRID correction (tracker D9).

Per plot the correction is:
    shift = field + w * (raw - field)          # w in [0,1]
  - field : smooth degree-2 warp (regional, always sensible, topology-safe)
  - raw   : the plot's OWN tight-search image shift (local, accurate where
            edge support is strong, but can lock onto the wrong bund where weak)
  - w     : trust on raw, a smooth ramp in edge SUPPORT.
              w -> 1 at support >= W_HI   (strong match: use the local shift)
              w -> 0 at support <= W_LO   (weak match: fall back to the field)

So strong-support plots get their own (better) correction; weak-support plots
inherit the field, which protects against wrong-lock regressions (e.g. Mv 1177,
whose raw lock scores WORSE than the official start). The field both
propagates (to no-signal plots) and vetoes (bad raw locks).

CONFIDENCE (for calibration AUC) is built from edge support and peak
prominence — both higher on the plots whose fix is trustworthy. It is NOT
penalised for raw disagreeing with the field, because the field deliberately
under-corrects, so legitimate local corrections (e.g. Vb 1710) must disagree.

FLAGGING (honest "no confident fix"):
  - area-ratio drawn/(recorded+pot-kharaba) outside [0.5, 2]  -> area problem
  - support < FLAG_SUPPORT                                     -> no signal
  - thin strip (aspect > THIN_ASPECT) AND support < THIN_SUPPORT -> IoU-fragile
Flagged plots keep the official geometry and carry no confidence.

NOTE ON TOPOLOGY: the per-plot raw term is a small per-plot translation, so
shared bunds can disagree by a few metres between neighbours (tiny gaps). That
is the accuracy-vs-topology tension the FULL mesh solve would reconcile by
solving jointly; here we take the accuracy and flag the trade in the tracker.

USAGE:  python hybrid.py            # from the starter-kit root
Outputs predictions_<slug>.geojson (overwrites the smooth-field ones),
hybrid_overlay_<slug>.png, and prints scorecards + a per-truth comparison.

KNOBS: SEARCH_M, ANCHOR_Q, W_LO/W_HI (raw-trust ramp), FLAG_SUPPORT,
THIN_ASPECT/THIN_SUPPORT, AREA_TAIL.
===================================================================
"""

import math
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from shapely.affinity import translate
from shapely.geometry import Polygon, MultiPolygon
from bhume import load
from bhume.geo import open_imagery
from bhume.io import write_predictions
from bhume.score import score
from solution.experiments._common import discover_villages, SCRATCH

VILLAGES = discover_villages()
SEARCH_M = 20.0
ANCHOR_Q = 0.60
W_LO, W_HI = 0.12, 0.22       # raw-trust ramp in edge support
FLAG_SUPPORT = 0.06
THIN_ASPECT, THIN_SUPPORT = 6.0, 0.15
AREA_TAIL = (0.5, 2.0)
PAD_M = 36.0


def utm_for(geom):
    return f"EPSG:{32600 + int((geom.centroid.x + 180) // 6) + 1}"


# ---------- 1. per-plot raw shift (tight search) + support + prominence -----
def align_all(village):
    plots = village.plots
    isrc = open_imagery(village.imagery_path); bsrc = rasterio.open(village.boundaries_path)
    res = abs(isrc.res[0])
    to3857 = Transformer.from_crs("EPSG:4326", isrc.crs, always_xy=True)
    clat = Transformer.from_crs(isrc.crs, "EPSG:4326", always_xy=True).transform(
        *isrc.transform * (isrc.width / 2, isrc.height / 2))[1]
    cosl = math.cos(math.radians(clat)); R = int(round(SEARCH_M / res))
    recs = []
    for pn, row in plots.iterrows():
        g = shp_transform(lambda x, y, z=None: to3857.transform(x, y), row.geometry)
        minx, miny, maxx, maxy = g.bounds
        wi = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=isrc.transform)
        wb = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=bsrc.transform)
        H, W = int(round(wi.height)), int(round(wi.width))
        if H < 8 or W < 8:
            recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y, 0, 0, 0, 0)); continue
        ti = isrc.window_transform(wi)
        bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0, resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8:
            recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y, 0, 0, 0, 0)); continue
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape) // 2
        sub = corr[max(0, cy - R):cy + R + 1, max(0, cx - R):cx + R + 1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj + max(0, cy - R)) - cy; dx = (pi + max(0, cx - R)) - cx
        support = corr[cy + dy, cx + dx] / E.sum()
        prom = (corr[cy + dy, cx + dx] - sub.mean()) / (sub.std() + 1e-9)
        recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y,
                     dx * res * cosl, -dy * res * cosl, float(support), float(prom)))
    isrc.close(); bsrc.close()
    return pd.DataFrame(recs, columns=["pn", "lon", "lat", "dx", "dy", "support", "prom"]).set_index("pn")


# ---------- 2. smooth warp (robust degree-2 field on anchors) ---------------
def _design(x, y):
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])

class SmoothWarp:
    def __init__(self, ax, ay, adx, ady, trim_k=3.0, iters=3):
        self.x0, self.y0 = ax.mean(), ay.mean(); self.s = max(ax.std(), ay.std(), 1.0)
        X = (ax - self.x0) / self.s; Y = (ay - self.y0) / self.s; keep = np.ones(len(ax), bool)
        for _ in range(iters):
            A = _design(X[keep], Y[keep])
            self.bx, *_ = np.linalg.lstsq(A, adx[keep], rcond=None)
            self.by, *_ = np.linalg.lstsq(A, ady[keep], rcond=None)
            r = np.hypot(_design(X, Y) @ self.bx - adx, _design(X, Y) @ self.by - ady)
            med = np.median(r[keep]); mad = np.median(np.abs(r[keep] - med)) + 1e-6
            keep = r < med + trim_k * 1.4826 * mad
        self.resid_rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    def predict(self, x, y):
        X = (np.asarray(x, float) - self.x0) / self.s; Y = (np.asarray(y, float) - self.y0) / self.s
        A = _design(X, Y); return A @ self.bx, A @ self.by


def warp_geom(geom, warp):
    def ring(coords):
        xs = np.array([c[0] for c in coords]); ys = np.array([c[1] for c in coords])
        px, py = warp.predict(xs, ys); return list(zip(xs + px, ys + py))
    if geom.geom_type == "Polygon":
        return Polygon(ring(geom.exterior.coords), [ring(r.coords) for r in geom.interiors])
    return MultiPolygon([Polygon(ring(p.exterior.coords), [ring(r.coords) for r in p.interiors]) for p in geom.geoms])


def aspect_ratio(geom):
    mrr = geom.minimum_rotated_rectangle
    if mrr.geom_type != "Polygon":
        return 1.0
    xs, ys = mrr.exterior.coords.xy
    sides = [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(4)]
    a, b = sorted([sides[0], sides[1]])
    return (b / a) if a > 0 else 1.0


# ---------- driver ----------------------------------------------------------
def run_village(slug, bundle):
    village = load(bundle); plots = village.plots
    utm = utm_for(plots.geometry.iloc[0])
    df = align_all(village)
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)

    # field on high-support anchors
    anc = df[df["support"] >= df["support"].quantile(ANCHOR_Q)]
    ax, ay = to_utm.transform(anc["lon"].values, anc["lat"].values)
    warp = SmoothWarp(np.asarray(ax), np.asarray(ay), anc["dx"].values, anc["dy"].values)

    # per-plot field vec + raw-trust weight w
    px, py = to_utm.transform(df["lon"].values, df["lat"].values)
    fdx, fdy = warp.predict(np.asarray(px), np.asarray(py))
    w = np.clip((df["support"].values - W_LO) / (W_HI - W_LO), 0, 1)

    # confidence from support + prominence
    sup_n = np.clip(df["support"].values / (df["support"].quantile(0.9) + 1e-9), 0, 1)
    prom_n = np.clip(df["prom"].values / (df["prom"].quantile(0.9) + 1e-9), 0, 1)
    conf = np.clip(0.10 + 0.80 * (0.7 * sup_n + 0.3 * prom_n), 0.02, 0.98)

    # flags
    rec = plots["recorded_area_sqm"].astype(float); pk = plots["pot_kharaba_ha"].astype(float).fillna(0) * 1e4
    ratio = (plots["map_area_sqm"].astype(float) / (rec + pk)).reindex(df.index)
    aspect = plots["geometry"].to_crs(utm).reindex(df.index).apply(aspect_ratio)
    area_flag = (ratio < AREA_TAIL[0]) | (ratio > AREA_TAIL[1]) | ratio.isna()
    nosig_flag = df["support"].values < FLAG_SUPPORT
    thin_flag = (aspect.values > THIN_ASPECT) & (df["support"].values < THIN_SUPPORT)
    flagged = area_flag.values | nosig_flag | thin_flag

    plots_u = plots.to_crs(utm)
    geoms, statuses, confs, notes = [], [], [], []
    for i, pn in enumerate(df.index):
        if flagged[i]:
            geoms.append(plots.loc[pn, "geometry"]); statuses.append("flagged"); confs.append(None)
            notes.append("flag: " + ("area" if area_flag.values[i] else "no-signal" if nosig_flag[i] else "thin"))
        else:
            g = warp_geom(plots_u.loc[pn, "geometry"], warp)          # field (vertex warp)
            ex = w[i] * (df["dx"].values[i] - fdx[i]); ey = w[i] * (df["dy"].values[i] - fdy[i])
            g = translate(g, ex, ey)                                   # + support-gated raw correction
            g = shp_transform(lambda x, y, z=None: to_wgs.transform(x, y), g)
            geoms.append(g); statuses.append("corrected"); confs.append(round(float(conf[i]), 3))
            notes.append(f"hybrid w={w[i]:.2f} sup={df['support'].values[i]:.2f}")
    pred = gpd.GeoDataFrame({"plot_number": df.index, "status": statuses, "confidence": confs,
                             "method_note": notes, "geometry": geoms}, crs="EPSG:4326").set_index("plot_number", drop=False)
    write_predictions(os.path.join(SCRATCH, f"predictions_{slug}.geojson"), pred)
    sc = score(pred, village)

    # per-truth comparison: official vs hybrid
    t = village.example_truths; offu = plots.to_crs(utm); tru = t.to_crs(utm); predu = pred.to_crs(utm)
    def iou(a, b):
        u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0
    print(f"\n########## {slug} ##########  field RMS {warp.resid_rms:.1f}m | flagged {int(flagged.sum())} "
          f"({int(area_flag.sum())} area, {int(nosig_flag.sum())} no-sig, {int(thin_flag.sum())} thin)")
    print(f"{'plot':>6} | {'IoU_off':>7} {'IoU_hybrid':>10} | {'w':>4} {'sup':>4} {'conf':>4} {'status':>9}")
    for pn in t.index:
        io = iou(offu.loc[pn, "geometry"], tru.loc[pn, "geometry"])
        ih = iou(predu.loc[pn, "geometry"], tru.loc[pn, "geometry"])
        i = df.index.get_loc(pn)
        print(f"{pn:>6} | {io:7.3f} {ih:10.3f} | {w[i]:4.2f} {df['support'].values[i]:4.2f} "
              f"{(conf[i] if not flagged[i] else float('nan')):4.2f} {statuses[i]:>9}")
    print(sc)
    return df, warp, pred, village, utm


def render_overlay(results):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    from bhume.geo import patch_for_plot
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    merc = lambda gm: shp_transform(lambda x, y, z=None: tf.transform(x, y), gm)
    def ring(ax, gm, **kw):
        g = gm.geoms[0] if gm.geom_type == "MultiPolygon" else gm
        ax.add_patch(MPoly(np.array(g.exterior.coords), closed=True, fill=False, **kw))
    for slug, (df, warp, pred, village, utm) in results.items():
        t = village.example_truths; pns = list(t.index); cols = 3; rows = (len(pns) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows)); axes = np.array(axes).reshape(-1)
        with open_imagery(village.imagery_path) as isrc:
            for k, pn in enumerate(pns):
                ax = axes[k]; geom = village.plots.loc[pn, "geometry"]
                patch = patch_for_plot(isrc, geom, pad_m=42); L, B, Rt, T = patch.bounds
                ax.imshow(patch.image, extent=[L, Rt, B, T], origin="upper")
                ring(ax, merc(geom), edgecolor="red", lw=1.3, linestyle="--")
                ring(ax, merc(t.loc[pn, "geometry"]), edgecolor="lime", lw=1.8)
                ring(ax, merc(pred.loc[pn, "geometry"]), edgecolor="yellow", lw=1.7)
                ax.set_title(f"{slug[:2]} {pn} [{pred.loc[pn,'status']}]", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            for k in range(len(pns), len(axes)): axes[k].axis("off")
        fig.suptitle(f"{slug} HYBRID: green=truth red=official yellow=hybrid", fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, f"hybrid_overlay_{slug}.png"), dpi=110); plt.close(fig)
        print("saved hybrid_overlay_" + slug + ".png")


if __name__ == "__main__":
    results = {}
    for slug, bundle in VILLAGES.items():
        results[slug] = run_village(slug, bundle)
    render_overlay(results)
