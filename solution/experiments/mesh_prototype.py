"""
mesh_prototype.py
===================================================================
THINNEST MESH PROTOTYPE — "propagation by smooth warp".

Pipeline per village:
  1. ALIGN   each plot's official outline to boundaries.tif (FFT chamfer,
             tight ~20 m search) -> raw per-plot shift (dx,dy) + edge support.
  2. FIT     a robust degree-2 polynomial displacement field (dx,dy) as a
             smooth function of (x,y), using only HIGH-SUPPORT plots as
             anchors, with iterative outlier trimming. This is the
             "propagation": the trustworthy minority defines a smooth warp
             that every plot inherits.
  3. APPLY   the field to every plot at the VERTEX level (shared vertices get
             identical displacement -> topology preserved, no gaps/overlaps).
  4. SCORE   each correction with a confidence built from edge-support and
             agreement between the plot's own raw shift and the field
             (residual-to-field). Low support or large disagreement -> low
             confidence. (In the full mesh solve this becomes the per-edge
             shared-bund disagreement; here the smooth field makes that ~0, so
             we use residual-to-field as its stand-in.)
  5. FLAG    area-ratio tail plots (drawn vs recorded mismatch -> not a
             placement problem) and the lowest-confidence plots.
  6. WRITE   a contract-shaped predictions.geojson and self-score vs truths.

WHAT THIS TESTS
---------------
  - Silver: does the warp beat the official position on the truths (IoU up)?
  - WH3 for Mv: anchor residual RMS = how smooth/coherent the warp is. Low =>
    a coherent warp exists and propagation works. High => Mv's drift is not a
    smooth field and the smooth-warp prototype won't save it (needs full mesh
    or genuine per-plot signal).
  - Does propagation help low-support plots (field-vs-truth at the truths)?

USAGE
-----
  python mesh_prototype.py        # run from the starter-kit root
Outputs predictions_<slug>.geojson, warpfield_<slug>.png,
corrected_overlay_<slug>.png, and prints a scorecard per village.

KNOBS: SEARCH_M, ANCHOR_Q (support quantile for anchors), POLY_DEG,
TRIM_K (outlier trim aggressiveness), CONF_SCALE_M, AREA_TAIL.
===================================================================
"""

import os
import math
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from shapely.geometry import Polygon, MultiPolygon
from bhume import load
from bhume.geo import open_imagery
from bhume.io import write_predictions
from bhume.score import score
from solution.experiments._common import discover_villages, SCRATCH

VILLAGES = discover_villages()
SEARCH_M    = 20.0     # tight, drift-informed (from the probe)
ANCHOR_Q    = 0.60     # anchors = plots with support >= this quantile
POLY_DEG    = 2        # smooth-warp polynomial degree (2 = affine + mild curvature)
TRIM_K      = 3.0      # drop anchors with residual > median + TRIM_K*MAD
TRIM_ITERS  = 3
CONF_SCALE_M = 12.0    # agreement = exp(-residual_to_field / this)
AREA_TAIL   = (0.5, 2.0)  # drawn/(recorded+potkharaba) outside this -> flag (area problem)


# --------------------------- 1. alignment ----------------------------------
def align_all(village, search_m=SEARCH_M, pad_m=36.0):
    plots = village.plots
    isrc = open_imagery(village.imagery_path)
    bsrc = rasterio.open(village.boundaries_path)
    res = abs(isrc.res[0])
    to3857 = Transformer.from_crs("EPSG:4326", isrc.crs, always_xy=True)
    clat = Transformer.from_crs(isrc.crs, "EPSG:4326", always_xy=True).transform(
        *isrc.transform * (isrc.width / 2, isrc.height / 2))[1]
    cosl = math.cos(math.radians(clat))
    R = int(round(search_m / res))
    from rasterio.enums import Resampling
    recs = []
    for pn, row in plots.iterrows():
        g = shp_transform(lambda x, y, z=None: to3857.transform(x, y), row.geometry)
        minx, miny, maxx, maxy = g.bounds
        wi = from_bounds(minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m, transform=isrc.transform)
        wb = from_bounds(minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m, transform=bsrc.transform)
        H = int(round(wi.height)); W = int(round(wi.width))
        if H < 8 or W < 8:
            recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y, 0.0, 0.0, 0.0)); continue
        ti = isrc.window_transform(wi)
        bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0,
                        resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8:
            recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y, 0.0, 0.0, 0.0)); continue
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape) // 2
        sub = corr[max(0, cy - R):cy + R + 1, max(0, cx - R):cx + R + 1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj + max(0, cy - R)) - cy; dx = (pi + max(0, cx - R)) - cx
        support = corr[cy + dy, cx + dx] / E.sum()
        recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y,
                     dx * res * cosl, -dy * res * cosl, support))
    isrc.close(); bsrc.close()
    df = pd.DataFrame(recs, columns=["pn", "lon", "lat", "dx", "dy", "support"]).set_index("pn")
    return df


# --------------------------- 2. smooth warp --------------------------------
def _design(x, y, deg):
    cols = [np.ones_like(x), x, y]
    if deg >= 2:
        cols += [x * x, x * y, y * y]
    return np.column_stack(cols)

class SmoothWarp:
    """Robust degree-`deg` polynomial displacement field fit on anchor points.
    Coordinates are centred+scaled internally for conditioning."""
    def __init__(self, ax, ay, adx, ady, deg=POLY_DEG, trim_k=TRIM_K, iters=TRIM_ITERS):
        self.x0, self.y0 = ax.mean(), ay.mean()
        self.s = max(ax.std(), ay.std(), 1.0)
        X = (ax - self.x0) / self.s; Y = (ay - self.y0) / self.s
        keep = np.ones(len(ax), bool)
        for _ in range(iters):
            A = _design(X[keep], Y[keep], deg)
            self.bx, *_ = np.linalg.lstsq(A, adx[keep], rcond=None)
            self.by, *_ = np.linalg.lstsq(A, ady[keep], rcond=None)
            px = _design(X, Y, deg) @ self.bx
            py = _design(X, Y, deg) @ self.by
            r = np.hypot(adx - px, ady - py)
            med = np.median(r[keep]); mad = np.median(np.abs(r[keep] - med)) + 1e-6
            keep = r < med + trim_k * 1.4826 * mad
        self.deg = deg; self.n_anchor = int(keep.sum())
        self.resid_rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    def predict(self, x, y):
        X = (np.asarray(x) - self.x0) / self.s; Y = (np.asarray(y) - self.y0) / self.s
        A = _design(X, Y, self.deg)
        return A @ self.bx, A @ self.by


# --------------------------- 3. vertex warp --------------------------------
def warp_geom(geom_utm, warp):
    def warp_ring(coords):
        xs = np.array([c[0] for c in coords]); ys = np.array([c[1] for c in coords])
        px, py = warp.predict(xs, ys)
        return list(zip(xs + px, ys + py))
    if geom_utm.geom_type == "Polygon":
        return Polygon(warp_ring(geom_utm.exterior.coords),
                       [warp_ring(r.coords) for r in geom_utm.interiors])
    return MultiPolygon([Polygon(warp_ring(p.exterior.coords),
                                 [warp_ring(r.coords) for r in p.interiors])
                         for p in geom_utm.geoms])


# --------------------------- driver ----------------------------------------
def run_village(slug, bundle):
    village = load(bundle)
    plots = village.plots
    utm = f"EPSG:{32600 + int((plots.geometry.iloc[0].centroid.x + 180) // 6) + 1}"

    df = align_all(village)
    # anchors: high edge support
    thr = df["support"].quantile(ANCHOR_Q)
    anc = df[df["support"] >= thr]
    # fit field in UTM metres
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    ax, ay = to_utm.transform(anc["lon"].values, anc["lat"].values)
    warp = SmoothWarp(np.asarray(ax), np.asarray(ay), anc["dx"].values, anc["dy"].values)

    # confidence for every plot
    px_all, py_all = to_utm.transform(df["lon"].values, df["lat"].values)
    fdx, fdy = warp.predict(np.asarray(px_all), np.asarray(py_all))
    resid = np.hypot(df["dx"].values - fdx, df["dy"].values - fdy)
    sup_n = np.clip(df["support"].values / (df["support"].quantile(0.9) + 1e-9), 0, 1)
    agree = np.exp(-resid / CONF_SCALE_M)
    conf = np.clip(0.5 * sup_n + 0.5 * agree, 0.02, 0.98)
    df["conf"] = conf

    # area-ratio flag
    rec = plots["recorded_area_sqm"].astype(float)
    pk = plots["pot_kharaba_ha"].astype(float).fillna(0) * 1e4
    ratio = (plots["map_area_sqm"].astype(float) / (rec + pk)).reindex(df.index)
    area_flag = (ratio < AREA_TAIL[0]) | (ratio > AREA_TAIL[1]) | ratio.isna()
    conf_flag = df["conf"] < df["conf"].quantile(0.10)
    flagged = (area_flag.values | conf_flag.values)

    # build corrected geometry (vertex warp in UTM, back to 4326)
    plots_u = plots.to_crs(utm)
    to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    geoms, statuses, confs, notes = [], [], [], []
    for pn in df.index:
        if flagged[df.index.get_loc(pn)]:
            geoms.append(plots.loc[pn, "geometry"]); statuses.append("flagged")
            confs.append(None); notes.append("area-ratio tail or low confidence")
        else:
            wg = warp_geom(plots_u.loc[pn, "geometry"], warp)
            wg = shp_transform(lambda x, y, z=None: to_wgs.transform(x, y), wg)
            geoms.append(wg); statuses.append("corrected")
            confs.append(round(float(df.loc[pn, "conf"]), 3))
            notes.append("smooth-warp propagation")
    pred = gpd.GeoDataFrame({"plot_number": df.index, "status": statuses,
                             "confidence": confs, "method_note": notes,
                             "geometry": geoms}, crs="EPSG:4326").set_index("plot_number", drop=False)

    out = os.path.join(SCRATCH, f"predictions_{slug}.geojson")
    write_predictions(out, pred)
    sc = score(pred, village)

    # field-vs-truth residual at truths (does propagation predict truth shift?)
    t = village.example_truths; offu = plots.to_crs(utm); tru = t.to_crs(utm)
    ferr = []
    for pn in t.index:
        o = offu.loc[pn, "geometry"].centroid; tt = tru.loc[pn, "geometry"].centroid
        fx, fy = warp.predict(np.array([o.x]), np.array([o.y]))
        ferr.append(math.hypot((o.x + fx[0]) - tt.x, (o.y + fy[0]) - tt.y))

    print(f"\n########## {slug} ##########")
    print(f"anchors: {warp.n_anchor} (support>= {thr:.2f}) | smooth-warp residual RMS = {warp.resid_rms:.1f} m "
          f"(low => coherent warp; high => not a smooth field)")
    print(f"flagged: {int(flagged.sum())} ({area_flag.sum()} area, {int(conf_flag.sum())} low-conf)")
    print(f"field-vs-truth residual at truths: median {np.median(ferr):.1f} m  ({[round(e,1) for e in ferr]})")
    print(sc)
    return df, warp, pred, village, utm


def make_figures(results):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    fig, axes = plt.subplots(1, len(results), figsize=(8 * len(results), 6.5))
    axes = np.atleast_1d(axes)
    for ax, (slug, (df, warp, pred, village, utm)) in zip(axes, results.items()):
        to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
        xs, ys = to_utm.transform(df["lon"].values, df["lat"].values)
        gx = np.linspace(min(xs), max(xs), 22); gy = np.linspace(min(ys), max(ys), 22)
        GX, GY = np.meshgrid(gx, gy)
        FX, FY = warp.predict(GX.ravel(), GY.ravel())
        q = ax.quiver(GX.ravel(), GY.ravel(), FX, FY, np.hypot(FX, FY),
                      cmap="viridis", angles="xy", scale_units="xy", scale=0.06, width=0.004)
        plt.colorbar(q, ax=ax, label="fitted drift (m)", shrink=0.8)
        ax.set_title(f"{slug}: fitted smooth-warp field (RMS {warp.resid_rms:.1f} m)", fontsize=10)
        ax.set_aspect("equal"); ax.set_xlabel("UTM x (m)"); ax.set_ylabel("UTM y (m)")
    fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, "warpfield.png"), dpi=115); plt.close(fig)
    print("\nsaved warpfield.png")


if __name__ == "__main__":
    results = {}
    for slug, bundle in VILLAGES.items():
        df, warp, pred, village, utm = run_village(slug, bundle)
        results[slug] = (df, warp, pred, village, utm)
    make_figures(results)
