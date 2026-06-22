"""
coherence_quiver.py
===================================================================
Measures whether the cadastral drift is a COHERENT warp or just noise,
and renders an annotated "high-support" drift quiver for each village.

WHAT IT PRODUCES
----------------
A 2-panel PNG (one panel per village). Each panel shows the binned-median
drift arrows for the top-N% best-aligned plots, with a caption stating:
  - R(all)        : directional coherence of ALL plots          (0=random, 1=aligned)
  - R(top q%)     : directional coherence of the high-support subset
  - median shift  : the median (dx, dy) vector and its magnitude for that subset

WHY "high support"
------------------
A per-plot image estimate is only trustworthy when a large fraction of the
plot's outline actually lands on a detected edge ("edge support"). The raw
full-population field is dominated by "wrong-edge locking" (a plot's ring
snaps onto a neighbour's bund). Filtering to the high-support quarter is a
DIAGNOSTIC: if the warp becomes coherent there, the coherence is real and the
rest is a measurement problem. It is not a production filter — in the solver
the mesh propagates from high-support plots to low-support ones instead.

TWO STATISTICS, DON'T CONFUSE THEM
----------------------------------
  median |drift|        = median of per-plot magnitudes (inflated by noise)
  |median (dx,dy)|      = magnitude of the median VECTOR (the coherent part)
When directions scatter, the second shrinks below the first because noise
cancels. The coherent drift is the vector median; report both.

USAGE
-----
  # Fast path: reuse cached per-plot shifts if present (CSV with columns
  # pn,lon,lat,dx,dy,mag,support,prom), else compute them from the bundle.
  python coherence_quiver.py

Configure VILLAGES (slug -> bundle dir) and SHIFTS_DIR below. A bundle dir
must contain input.geojson, imagery.tif, boundaries.tif (example_truths
optional). Requires the `bhume` starter-kit package on the path, plus
geopandas, rasterio, shapely, pyproj, scipy, numpy, pandas, matplotlib.

TUNABLES (top of file)
----------------------
  SEARCH_M     : half-width of the translation search, in metres. Set from the
                 observed drift (~18-20 m here). Too large -> more wrong locks.
  SUPPORT_Q    : quantile defining "high support" (0.75 = top 25%).
  PAD_M        : context padding around each plot when reading the raster.
===================================================================
"""

import os
import math
import numpy as np
import pandas as pd

from solution.experiments._common import discover_villages, SCRATCH

# ----------------------------- config --------------------------------------
_VLG = discover_villages()
VILLAGES = {
    # slug (display) : bundle directory
    "Vadnerbhairav (Vb)": _VLG["VADNERBHAIRAV"],
    "Malatavadi (Mv)":    _VLG["MALATAVADI"],
}
SHIFTS_DIR = SCRATCH            # where shifts_<slug>.csv are cached / written
OUT_PNG    = os.path.join(SCRATCH, "quiver_highsupport_annotated.png")
SEARCH_M   = 20.0               # drift-informed search half-width (metres)
SUPPORT_Q  = 0.75              # high-support = top 25% by edge coverage
PAD_M      = 40.0
BINS       = 16                # grid resolution for the binned-median quiver
# ---------------------------------------------------------------------------


def utm_for(geom):
    """Local UTM EPSG for a lon/lat geometry (northern hemisphere here)."""
    lon = geom.centroid.x
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


def resultant_R(dx, dy):
    """Directional resultant length: 0 = random directions, 1 = all aligned.
    Magnitude-independent; it only measures agreement of the arrow ANGLES."""
    a = np.arctan2(np.asarray(dy), np.asarray(dx))
    return float(np.hypot(np.cos(a).mean(), np.sin(a).mean()))


def compute_shifts(bundle_dir, search_m=SEARCH_M, pad_m=PAD_M):
    """Per-plot image-derived drift via FFT cross-correlation (chamfer-style)
    of the official boundary ring against the smoothed boundaries.tif edges.

    Returns a DataFrame indexed by plot_number with columns:
      lon, lat        : official centroid (EPSG:4326)
      dx, dy          : estimated drift in GROUND metres (east+, north+)
      mag             : |drift|
      support         : fraction of the ring landing on a detected edge (0..~1)
      prom            : peak prominence (decisiveness) of the match
    """
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.features import rasterize
    from scipy.signal import fftconvolve
    from scipy.ndimage import gaussian_filter
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform
    from bhume import load

    village = load(bundle_dir)
    plots = village.plots
    with rasterio.open(village.boundaries_path) as src:
        res = abs(src.res[0])
        to3857 = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        # mercator overstates ground distance by 1/cos(lat); correct it
        clat = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform(
            *src.transform * (src.width / 2, src.height / 2))[1]
        cosl = math.cos(math.radians(clat))
        R = int(round(search_m / res))
        recs = []
        for pn, row in plots.iterrows():
            g = shp_transform(lambda x, y, z=None: to3857.transform(x, y), row.geometry)
            minx, miny, maxx, maxy = g.bounds
            w = from_bounds(minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m,
                            transform=src.transform)
            try:
                B = src.read(1, window=w, boundless=True, fill_value=0)
            except Exception:
                continue
            if B.shape[0] < 8 or B.shape[1] < 8:
                continue
            tw = src.window_transform(w)
            E = rasterize([(g.boundary, 1)], out_shape=B.shape, transform=tw,
                          all_touched=True, dtype="uint8").astype(float)
            if E.sum() < 8:
                continue
            S = gaussian_filter((B > 0).astype(float), 1.2)         # tolerance blur
            corr = fftconvolve(S, E[::-1, ::-1], mode="same")        # cross-correlation
            cy, cx = np.array(corr.shape) // 2
            sub = corr[max(0, cy - R):cy + R + 1, max(0, cx - R):cx + R + 1]
            if sub.size == 0:
                continue
            pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
            dy = (pj + max(0, cy - R)) - cy
            dx = (pi + max(0, cx - R)) - cx
            peak = corr[cy + dy, cx + dx]
            support = peak / E.sum()
            prom = (peak - sub.mean()) / (sub.std() + 1e-9)
            gx = dx * res * cosl                                     # east+  ground m
            gy = -dy * res * cosl                                    # north+ ground m
            recs.append((pn, row.geometry.centroid.x, row.geometry.centroid.y,
                         gx, gy, math.hypot(gx, gy), support, prom))
    return pd.DataFrame(
        recs, columns=["pn", "lon", "lat", "dx", "dy", "mag", "support", "prom"]
    ).set_index("pn")


def load_or_compute(slug, bundle_dir):
    """Use cached shifts_<slug>.csv if present, else compute and cache."""
    import os, re
    key = re.sub(r"[^A-Za-z0-9]+", "_", slug).strip("_").upper()
    # also accept the original cache names from earlier runs
    candidates = [f"{SHIFTS_DIR}/shifts_{key}.csv",
                  f"{SHIFTS_DIR}/shifts_{key.split('_')[0]}.csv"]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["pn"] = df["pn"].astype(str)
            return df.set_index("pn")
    df = compute_shifts(bundle_dir)
    df.to_csv(f"{SHIFTS_DIR}/shifts_{key}.csv")
    return df


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(VILLAGES), figsize=(7.5 * len(VILLAGES), 6.6))
    axes = np.atleast_1d(axes)
    for ax, (slug, bundle) in zip(axes, VILLAGES.items()):
        df = load_or_compute(slug, bundle)
        R_all = resultant_R(df.dx, df.dy)
        thr = df["support"].quantile(SUPPORT_Q)
        hi = df[df["support"] >= thr].copy()
        R_hi = resultant_R(hi.dx, hi.dy)
        mdx, mdy = hi.dx.median(), hi.dy.median()
        vmag = math.hypot(mdx, mdy)               # coherent component
        pmag = hi.mag.median()                    # per-plot median (noise-inflated)

        # bin to medians so the arrows are readable
        hi["gx"] = pd.cut(hi.lon, BINS, labels=False)
        hi["gy"] = pd.cut(hi.lat, BINS, labels=False)
        g = (hi.groupby(["gx", "gy"])
               .agg(lon=("lon", "mean"), lat=("lat", "mean"),
                    dx=("dx", "median"), dy=("dy", "median"), n=("dx", "size"))
               .reset_index())
        g = g[g.n >= 2]
        q = ax.quiver(g.lon, g.lat, g.dx, g.dy, np.hypot(g.dx, g.dy),
                      cmap="plasma", angles="xy", scale_units="xy",
                      scale=7e-5, width=0.005)
        plt.colorbar(q, ax=ax, label="binned median drift (m)", shrink=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("lon"); ax.set_ylabel("lat")
        ax.set_title(f"{slug} — top {int((1-SUPPORT_Q)*100)}% edge support", fontsize=11)
        cap = (f"R(all)={R_all:.2f}   R(top{int((1-SUPPORT_Q)*100)}%)={R_hi:.2f}\n"
               f"median shift (dx,dy)=({mdx:+.1f},{mdy:+.1f}) m   |vec|={vmag:.1f} m\n"
               f"(per-plot median |drift|={pmag:.1f} m — inflated by noise)")
        ax.text(0.5, -0.16, cap, transform=ax.transAxes, ha="center", va="top",
                fontsize=9.5, family="monospace")
    fig.suptitle("Image-derived drift coherence  ·  R: 0=random → 1=coherent",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(OUT_PNG, dpi=120)
    print("saved", OUT_PNG)


if __name__ == "__main__":
    make_figure()
