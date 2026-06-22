"""
probe_fusion.py
===================================================================
CHEAP-WINS PROBE. Two questions, answered as a clean ablation:

  1. Does TIGHTENING the translation search (35 m -> 18 m) cut the
     wrong-edge-locking that inflated the per-plot drift?
  2. Does FUSING image-gradient edges (Canny on imagery.tif) with the
     learned boundaries.tif mask rescue Malatavadi, where the learned
     mask is too sparse?

It compares three conditions per village:
  A. boundaries @ 35 m   (the original baseline; read from cached CSV)
  B. boundaries @ 18 m   (isolates the search-radius effect)
  C. fused      @ 18 m   (isolates the image-gradient fusion effect)

and reports, per condition:
  - truth residual : median |estimated shift - true shift| on the example
                     truths (the accuracy signal; lower is better)
  - R              : directional resultant on a random sample (0=random,
                     1=coherent) — tells us if a warp is now measurable
  - median vector  : |median (dx,dy)| = the coherent drift component
  - per-plot |drift|: median per-plot magnitude (noise-inflated reference)

It also writes a fused-edge overlay for the Malatavadi truths so we can SEE
whether Canny filled the gaps boundaries.tif left blank.

WHY A SAMPLE FOR R
------------------
R is a population statistic; a random sample of ~900 plots estimates it well
and keeps the four fresh alignment runs fast. Truth residuals always use the
full truth set.

USAGE
-----
  python probe_fusion.py
Run from the starter-kit root (needs the `bhume` package + the two bundles
under data/). Requires geopandas, rasterio, shapely, pyproj, scipy, numpy,
pandas, scikit-image, matplotlib.

KNOBS (top of file): SEARCH_TIGHT_M, CANNY_SIGMA/THRESHOLDS, SAMPLE_N.
===================================================================
"""

import os
import math
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from skimage.feature import canny
from bhume import load
from bhume.geo import open_imagery

from solution.experiments._common import discover_villages, SCRATCH

# ----------------------------- config --------------------------------------
_VLG = discover_villages()
VILLAGES = {
    "Vb": _VLG["VADNERBHAIRAV"],
    "Mv": _VLG["MALATAVADI"],
}
CACHE = {  # baseline boundaries@35m shifts from the earlier run
    "Vb": os.path.join(SCRATCH, "shifts_VADNERBHAIRAV.csv"),
    "Mv": os.path.join(SCRATCH, "shifts_MALATAVADI.csv"),
}
SEARCH_WIDE_M = 35.0    # original baseline search radius (condition A)
SEARCH_TIGHT_M = 18.0
PAD_M = 36.0
CANNY_SIGMA = 2.0
CANNY_LO, CANNY_HI = 0.70, 0.90   # quantile thresholds: keep only strong edges
SAMPLE_N = 900
OUT_OVERLAY = os.path.join(SCRATCH, "probe_fused_edges_Mv.png")
SEED = 7
# ---------------------------------------------------------------------------


def utm_for(geom):
    lon = geom.centroid.x
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


def resultant_R(dx, dy):
    a = np.arctan2(np.asarray(dy), np.asarray(dx))
    return float(np.hypot(np.cos(a).mean(), np.sin(a).mean()))


def build_edge_map(img_rgb, bnd_bin, mode):
    """Edge-score array on the imagery grid.
      mode 'boundaries' : learned mask only
      mode 'image'      : Canny on imagery only
      mode 'fused'      : max of both
    """
    H, W = bnd_bin.shape
    emap = np.zeros((H, W), float)
    if mode in ("boundaries", "fused"):
        emap = np.maximum(emap, (bnd_bin > 0).astype(float))
    if mode in ("image", "fused"):
        gray = img_rgb.mean(axis=0) / 255.0
        ce = canny(gray, sigma=CANNY_SIGMA, low_threshold=CANNY_LO,
                   high_threshold=CANNY_HI, use_quantiles=True)
        emap = np.maximum(emap, ce.astype(float))
    return gaussian_filter(emap, 1.2)


def align(bundle_dir, mode, search_m, plot_ids=None):
    """Align the given plots (default: all) against `mode` edge map.
    Returns DataFrame indexed by plot_number: lon,lat,dx,dy,mag,support."""
    village = load(bundle_dir)
    plots = village.plots
    if plot_ids is not None:
        plots = plots.loc[plots.index.intersection(plot_ids)]
    isrc = open_imagery(village.imagery_path)
    bsrc = rasterio.open(village.boundaries_path)
    res = abs(isrc.res[0])
    to3857 = Transformer.from_crs("EPSG:4326", isrc.crs, always_xy=True)
    clat = Transformer.from_crs(isrc.crs, "EPSG:4326", always_xy=True).transform(
        *isrc.transform * (isrc.width / 2, isrc.height / 2))[1]
    cosl = math.cos(math.radians(clat))
    R = int(round(search_m / res))
    recs = []
    for pn, row in plots.iterrows():
        g = shp_transform(lambda x, y, z=None: to3857.transform(x, y), row.geometry)
        minx, miny, maxx, maxy = g.bounds
        wi = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M,
                         transform=isrc.transform)
        img = isrc.read([1, 2, 3], window=wi, boundless=True, fill_value=0)
        H, W = img.shape[1], img.shape[2]
        if H < 8 or W < 8:
            continue
        ti = isrc.window_transform(wi)
        wb = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M,
                         transform=bsrc.transform)
        bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True,
                        fill_value=0, resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti,
                      all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8:
            continue
        S = build_edge_map(img, bnd, mode)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape) // 2
        sub = corr[max(0, cy - R):cy + R + 1, max(0, cx - R):cx + R + 1]
        if sub.size == 0:
            continue
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj + max(0, cy - R)) - cy
        dx = (pi + max(0, cx - R)) - cx
        support = corr[cy + dy, cx + dx] / E.sum()
        gx, gy = dx * res * cosl, -dy * res * cosl
        recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y,
                     gx, gy, math.hypot(gx, gy), support))
    isrc.close(); bsrc.close()
    return pd.DataFrame(recs, columns=["pn", "lon", "lat", "dx", "dy", "mag",
                                       "support"]).set_index("pn")


def truth_residual(bundle_dir, df):
    """Median |estimated - true| centroid-shift on the example truths."""
    village = load(bundle_dir)
    t = village.example_truths
    if t is None:
        return None, []
    UTM = utm_for(village.plots.geometry.iloc[0])
    off = village.plots.to_crs(UTM); tr = t.to_crs(UTM)
    rows = []
    for pn in t.index:
        if pn not in df.index:
            continue
        o = off.loc[pn, "geometry"].centroid; tt = tr.loc[pn, "geometry"].centroid
        tdx, tdy = tt.x - o.x, tt.y - o.y
        edx, edy = df.loc[pn, "dx"], df.loc[pn, "dy"]
        rows.append((pn, math.hypot(edx - tdx, edy - tdy)))
    res = float(np.median([r[1] for r in rows])) if rows else None
    return res, rows


def summarize(tag, bundle_dir, df, truths_df=None):
    base = truths_df if truths_df is not None else df
    resid, _ = truth_residual(bundle_dir, base)
    R = resultant_R(df.dx, df.dy)
    mdx, mdy = df.dx.median(), df.dy.median()
    print(f"  {tag:22s} | truth resid {('%.1f'%resid) if resid is not None else ' n/a':>5} m"
          f" | R {R:.2f} | median vec |{math.hypot(mdx,mdy):4.1f}|m"
          f" | per-plot |drift| {df.mag.median():4.1f}m | n={len(df)}")


def run():
    rng = np.random.default_rng(SEED)
    for slug, bundle in VILLAGES.items():
        print(f"\n===== {slug} =====")
        village = load(bundle)
        ids = list(village.plots.index)
        truth_ids = list(village.example_truths.index) if village.example_truths is not None else []
        sample = list(rng.choice(ids, size=min(SAMPLE_N, len(ids)), replace=False))
        sample = list(dict.fromkeys(sample + truth_ids))   # ensure truths included

        # A) baseline boundaries@35m — use the cached CSV if present, else compute it
        #    (same aligner at the wide 35 m search) and cache it for re-runs.
        if os.path.exists(CACHE[slug]):
            ca = pd.read_csv(CACHE[slug]); ca["pn"] = ca["pn"].astype(str); ca = ca.set_index("pn")
        else:
            ca = align(bundle, "boundaries", SEARCH_WIDE_M, plot_ids=sample)
            ca.reset_index().to_csv(CACHE[slug], index=False)
        summarize("A boundaries @35m", bundle, ca.loc[ca.index.intersection(sample)], truths_df=ca)

        # B) boundaries @ 18m
        dfB = align(bundle, "boundaries", SEARCH_TIGHT_M, plot_ids=sample)
        summarize("B boundaries @18m", bundle, dfB)

        # C) fused @ 18m
        dfC = align(bundle, "fused", SEARCH_TIGHT_M, plot_ids=sample)
        summarize("C fused      @18m", bundle, dfC)

    # overlay: fused edges on the Malatavadi truths
    render_fused_overlay("Mv", VILLAGES["Mv"])


def render_fused_overlay(slug, bundle):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    from bhume.geo import patch_for_plot
    village = load(bundle); t = village.example_truths
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    merc = lambda gm: shp_transform(lambda x, y, z=None: tf.transform(x, y), gm)
    pns = list(t.index); fig, axes = plt.subplots(1, len(pns), figsize=(5 * len(pns), 5))
    axes = np.atleast_1d(axes)
    with open_imagery(village.imagery_path) as isrc, rasterio.open(village.boundaries_path) as bsrc:
        for ax, pn in zip(axes, pns):
            geom = village.plots.loc[pn, "geometry"]
            patch = patch_for_plot(isrc, geom, pad_m=42); L, B, Rt, T = patch.bounds
            H, W = patch.image.shape[0], patch.image.shape[1]
            ax.imshow(patch.image, extent=[L, Rt, B, T], origin="upper")
            wb = from_bounds(L, B, Rt, T, transform=bsrc.transform)
            bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0,
                            resampling=Resampling.nearest)
            img = np.transpose(patch.image, (2, 0, 1))
            S = build_edge_map(img, bnd, "fused")
            only_img = (S > 0.05) & (bnd == 0)
            ax.imshow(np.ma.masked_where(bnd == 0, bnd), extent=[L, Rt, B, T],
                      origin="upper", cmap="autumn", alpha=0.6)        # learned (red)
            ax.imshow(np.ma.masked_where(~only_img, only_img), extent=[L, Rt, B, T],
                      origin="upper", cmap="cool", alpha=0.6)          # Canny-added (cyan)
            for gm, c in [(geom, "lime"), (t.loc[pn, "geometry"], "white")]:
                gg = merc(gm); gg = gg.geoms[0] if gg.geom_type == "MultiPolygon" else gg
                ax.add_patch(MPoly(np.array(gg.exterior.coords), closed=True, fill=False,
                                   edgecolor=c, lw=1.6))
            ax.set_title(f"plot {pn}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{slug}: red=boundaries.tif  cyan=Canny-added edges  lime=official  white=truth",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(OUT_OVERLAY, dpi=110); plt.close(fig)
    print("\nsaved", OUT_OVERLAY)


if __name__ == "__main__":
    run()
