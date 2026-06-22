"""
autotune.py  (was hybrid_v3.py) — A6: per-village auto-tuning experiment
===================================================================
TESTED, NOT ADOPTED. The shipped method is `solve.py` (A5). This file is a
variant of solve.py with the SAME method logic, the only change being that a
handful of thresholds are DERIVED per village from that village's own statistics
instead of being fixed global constants. Built to chase Platinum ("generalizes
across villages without hand-tuning"). Kept as measured evidence.

WHAT IT DERIVES (see derive_params, called once per village after the warp fit):
  quantile route   -> support thresholds (S_WEAK, S_GOOD, W_LO, W_HI, THIN_SUPPORT)
                      from the village's own edge-support distribution.
  drift-scale route -> CONF_SCALE_M, MAX_RESID from the village's confident
                      field-residuals (|raw shift - regional warp|).
  Floors/caps guard a degenerate village; <20 usable plots -> A5 fixed fallback.
FIXED (principled, NOT fit-to-data): SEARCH_M, ANCHOR_Q, GAIN_MIN, AREA_*.

FORCE_PARAMS hook: set the module global to a params dict to override derivation
(used for the cross-village transfer test, e.g. run Mv with Vb's derived params).

VERDICT (turn 15): net WASH on the two public villages. Self-derived lifts the
dense village (Mv 0.745->0.783) but slightly over-flags the open one (Vb), and
the cross-transfer test proves per-village adaptation is real (Mv with Vb's
params drops to 0.680). Since it does not net-beat fixed constants here, A5
(solve.py) ships. Tuning the derivation to stop over-flagging Vb would mean
fitting to the public villages (overfitting trap) — declined.

USAGE:  uv run python -m solution.experiments.autotune
Discovers data/<slug>/ folders and writes its predictions to
solution/artifacts/predictions/a6_rejected/ — it does NOT overwrite the shipped A5 output at
data/<slug>/predictions.geojson. Prints the DERIVED params per village + per-truth
(s0,s1,gain,decision) + restraint sim.

--- decision logic (unchanged from A5) ---
Per plot, edge support at TWO positions:
  s0 = support at the official boundary (zero shift)   -> "already on edges?"
  s1 = support at the best raw shift                    -> "better fit nearby?"
  gain = s1 - s0                                        -> "better than doing nothing?"
  FLAG if max(s0,s1) < S_WEAK · STAY if s0 >= S_GOOD and gain < GAIN_MIN ·
  MOVE otherwise (apply field + w*(raw-field), w = ramp(s1)).
Confidence = exp(-|raw-field|/CONF_SCALE_M) x area_match x support_gate.
===================================================================
"""

import os, glob, sys
import math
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

VILLAGES_DATA_DIR = "data"   # scanned for village folders (each containing input.geojson)
SEARCH_M = 20.0
ANCHOR_Q = 0.60
W_LO, W_HI = 0.12, 0.22
S_WEAK = 0.06          # below this at both positions -> flag (no signal)
S_GOOD = 0.20          # at/above this at official -> "already on edges"
S_MOVE = 0.15          # need at least this match strength to MOVE (else can't verify -> flag)
GAIN_MIN = 0.05        # support gain needed to justify moving
MAX_RESID = 22.0       # raw match must be within this of the regional field, else implausible -> don't move
CONF_SCALE_M = 12.0    # confidence: exp(-|raw-field|/scale) — agreement is the ranker (harness AUC ~0.93)
AREA_SCALE = 0.5       # confidence: down-weight plots with large drawn-vs-recorded area mismatch
THIN_ASPECT, THIN_SUPPORT = 6.0, 0.15
AREA_TAIL = (0.5, 2.0)
PAD_M = 36.0

# A6 is NOT the shipped method, so it archives its predictions here instead of
# overwriting the contract path data/<slug>/predictions.geojson (the shipped A5 output).
ARCHIVE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "artifacts", "predictions", "a6_rejected"))

# A6: per-village auto-tuning. SEARCH_M, ANCHOR_Q, GAIN_MIN, AREA_* stay fixed (principled);
# the support thresholds and the confidence/plausibility scales are DERIVED per village below.
FORCE_PARAMS = None   # set to a dict to override derivation (used only for the cross-village transfer test)

def derive_params(s1, resid_all_field, force=None):
    """Derive thresholds from a village's own statistics (no truths).
    quantile route -> support thresholds; drift-scale route -> confidence/plausibility scales.
    Floors/caps guard against a degenerate village; <20 usable plots -> A5 fixed fallback."""
    if force is not None:
        return dict(force)
    sup = s1[s1 > 0.01]
    if len(sup) < 20:
        return dict(S_WEAK=0.06, S_GOOD=0.20, W_LO=0.12, W_HI=0.22,
                    THIN_SUPPORT=0.15, CONF_SCALE_M=12.0, MAX_RESID=22.0)
    q = lambda p: float(np.quantile(sup, p))
    S_WEAK = float(np.clip(q(0.25), 0.04, 0.10))
    S_GOOD = float(np.clip(q(0.65), 0.15, 0.30))
    W_LO   = float(np.clip(q(0.40), 0.08, 0.16))
    W_HI   = float(np.clip(max(q(0.70), W_LO + 0.04), W_LO + 0.04, 0.30))
    THIN_SUPPORT = float(np.clip(q(0.55), 0.10, 0.25))
    conf_mask = s1 >= np.quantile(s1, ANCHOR_Q)
    rc = resid_all_field[conf_mask]; rc = rc[np.isfinite(rc)]
    CONF_SCALE_M = float(np.clip(np.median(rc), 8.0, 18.0)) if len(rc) else 12.0
    MAX_RESID    = float(np.clip(np.quantile(rc, 0.90), 14.0, 35.0)) if len(rc) else 22.0
    return dict(S_WEAK=S_WEAK, S_GOOD=S_GOOD, W_LO=W_LO, W_HI=W_HI,
                THIN_SUPPORT=THIN_SUPPORT, CONF_SCALE_M=CONF_SCALE_M, MAX_RESID=MAX_RESID)


def utm_for(geom):
    return f"EPSG:{32600 + int((geom.centroid.x + 180) // 6) + 1}"


class Aligner:
    """Holds open rasters; aligns any geometry, returning s0, best shift, s1, prominence."""
    def __init__(self, village):
        self.isrc = open_imagery(village.imagery_path)
        self.bsrc = rasterio.open(village.boundaries_path)
        self.res = abs(self.isrc.res[0])
        self.to3857 = Transformer.from_crs("EPSG:4326", self.isrc.crs, always_xy=True)
        clat = Transformer.from_crs(self.isrc.crs, "EPSG:4326", always_xy=True).transform(
            *self.isrc.transform * (self.isrc.width / 2, self.isrc.height / 2))[1]
        self.cosl = math.cos(math.radians(clat))
        self.R = int(round(SEARCH_M / self.res))

    def align(self, geom_wgs):
        g = shp_transform(lambda x, y, z=None: self.to3857.transform(x, y), geom_wgs)
        minx, miny, maxx, maxy = g.bounds
        wi = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=self.isrc.transform)
        wb = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=self.bsrc.transform)
        H, W = int(round(wi.height)), int(round(wi.width))
        if H < 8 or W < 8:
            return dict(s0=0, s1=0, dx=0, dy=0, prom=0)
        ti = self.isrc.window_transform(wi)
        bnd = self.bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0,
                             resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8:
            return dict(s0=0, s1=0, dx=0, dy=0, prom=0)
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape) // 2
        s0 = corr[cy, cx] / E.sum()
        sub = corr[max(0, cy - self.R):cy + self.R + 1, max(0, cx - self.R):cx + self.R + 1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj + max(0, cy - self.R)) - cy; dx = (pi + max(0, cx - self.R)) - cx
        s1 = corr[cy + dy, cx + dx] / E.sum()
        prom = (corr[cy + dy, cx + dx] - sub.mean()) / (sub.std() + 1e-9)
        return dict(s0=float(s0), s1=float(s1), dx=dx * self.res * self.cosl,
                    dy=-dy * self.res * self.cosl, prom=float(prom))

    def close(self):
        self.isrc.close(); self.bsrc.close()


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


def run_village(slug, bundle):
    village = load(bundle); plots = village.plots
    utm = utm_for(plots.geometry.iloc[0])
    al = Aligner(village)
    rows = []
    for pn, row in plots.iterrows():
        r = al.align(row.geometry)
        rows.append((pn, row.geometry.centroid.x, row.geometry.centroid.y, r["s0"], r["s1"], r["dx"], r["dy"], r["prom"]))
    df = pd.DataFrame(rows, columns=["pn", "lon", "lat", "s0", "s1", "dx", "dy", "prom"]).set_index("pn")
    df["gain"] = df["s1"] - df["s0"]

    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    anc = df[df["s1"] >= df["s1"].quantile(ANCHOR_Q)]
    ax, ay = to_utm.transform(anc["lon"].values, anc["lat"].values)
    warp = SmoothWarp(np.asarray(ax), np.asarray(ay), anc["dx"].values, anc["dy"].values)
    px, py = to_utm.transform(df["lon"].values, df["lat"].values)
    fdx, fdy = warp.predict(np.asarray(px), np.asarray(py))

    # --- A6 auto-tune: derive thresholds from THIS village's own statistics (never truths) ---
    resid_all_field = np.hypot(df["dx"].values - fdx, df["dy"].values - fdy)
    P = derive_params(df["s1"].values, resid_all_field, FORCE_PARAMS)
    S_WEAK = P["S_WEAK"]; S_GOOD = P["S_GOOD"]; W_LO = P["W_LO"]; W_HI = P["W_HI"]
    THIN_SUPPORT = P["THIN_SUPPORT"]; CONF_SCALE_M = P["CONF_SCALE_M"]; MAX_RESID = P["MAX_RESID"]
    print("  derived: " + " ".join(f"{k}={v:.3g}" for k, v in P.items()))

    rec = plots["recorded_area_sqm"].astype(float); pk = plots["pot_kharaba_ha"].astype(float).fillna(0) * 1e4
    ratio = (plots["map_area_sqm"].astype(float) / (rec + pk)).reindex(df.index)
    aspect = plots["geometry"].to_crs(utm).reindex(df.index).apply(aspect_ratio)
    plots_u = plots.to_crs(utm)

    s0 = df["s0"].values; s1 = df["s1"].values; gain = df["gain"].values
    w = np.clip((s1 - W_LO) / (W_HI - W_LO), 0, 1)
    resid_field = np.hypot(df["dx"].values - fdx, df["dy"].values - fdy)   # raw vs regional field

    # CONFIDENCE = AGREEMENT-driven (harness: AUC ~0.93 vs ~0.5 for support).
    #   exp(-|raw - field|): a correct shift agrees with the regional consensus; a wrong-lock does not.
    #   area_match: large drawn-vs-recorded mismatch (villages.json n_area_mismatch_gt10pct) caps IoU -> lower conf.
    #   sup_gate: support is a GATE (kills conf at near-zero support), not the ranking signal.
    agree = np.exp(-resid_field / CONF_SCALE_M)
    area_match = np.exp(-np.abs(np.nan_to_num(ratio.values, nan=1.0) - 1.0) / AREA_SCALE)
    sup_gate = np.clip(s1 / S_WEAK, 0, 1)
    conf = np.clip(0.05 + 0.93 * agree * area_match * sup_gate, 0.02, 0.98)

    area_flag = (ratio < AREA_TAIL[0]) | (ratio > AREA_TAIL[1]) | ratio.isna()
    thin_flag = (aspect.values > THIN_ASPECT) & (s1 < THIN_SUPPORT)
    nosig = np.maximum(s0, s1) < S_WEAK
    stay = (s0 >= S_GOOD) & (gain < GAIN_MIN)
    w_eff = np.where(resid_field <= MAX_RESID, w, 0.0)   # veto implausible raw -> field-only correction

    geoms, statuses, confs, notes, decision = [], [], [], [], []
    for i, pn in enumerate(df.index):
        if area_flag.values[i] or nosig[i] or thin_flag[i]:
            geoms.append(plots.loc[pn, "geometry"]); statuses.append("flagged"); confs.append(None)
            d = "area" if area_flag.values[i] else "no-signal" if nosig[i] else "thin"
            notes.append("flag:" + d); decision.append("FLAG")
        elif stay[i]:
            geoms.append(plots.loc[pn, "geometry"]); statuses.append("corrected"); confs.append(round(float(conf[i]), 3))
            notes.append(f"already-aligned s0={s0[i]:.2f}"); decision.append("STAY")
        else:
            g = warp_geom(plots_u.loc[pn, "geometry"], warp)
            ex = w_eff[i] * (df["dx"].values[i] - fdx[i]); ey = w_eff[i] * (df["dy"].values[i] - fdy[i])
            g = translate(g, ex, ey)
            g = shp_transform(lambda x, y, z=None: to_wgs.transform(x, y), g)
            geoms.append(g); statuses.append("corrected"); confs.append(round(float(conf[i]), 3))
            notes.append(f"move w={w_eff[i]:.2f} gain={gain[i]:.2f}"); decision.append("MOVE")
    pred = gpd.GeoDataFrame({"plot_number": df.index, "status": statuses, "confidence": confs,
                             "method_note": notes, "geometry": geoms}, crs="EPSG:4326").set_index("plot_number", drop=False)
    os.makedirs(ARCHIVE, exist_ok=True)
    label = slug.split("_")[1].upper() if "_" in slug else slug   # match a5 naming (VADNERBHAIRAV/MALATAVADI)
    out_path = os.path.join(ARCHIVE, f"predictions_{label}_a6.geojson")
    write_predictions(out_path, pred)

    dec = np.array(decision)
    print(f"  decisions: MOVE {int((dec=='MOVE').sum())} | STAY {int((dec=='STAY').sum())} | FLAG {int((dec=='FLAG').sum())}"
          f"  -> wrote {out_path}")

    # --- optional truth read-out (public villages only; hidden villages ship no truths) ---
    t = getattr(village, "example_truths", None)
    if t is not None and len(t) > 0:
        offu = plots.to_crs(utm); tru = t.to_crs(utm); predu = pred.to_crs(utm)
        def iou(a, b):
            u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0
        print(f"  {'plot':>6} | {'s0':>4} {'s1':>4} {'gain':>5} | {'decision':>8} | {'IoU_off':>7} {'IoU_pred':>8} {'conf':>4}")
        for pn in t.index:
            if pn not in df.index:
                continue
            i = df.index.get_loc(pn)
            io = iou(offu.loc[pn, "geometry"], tru.loc[pn, "geometry"])
            ip = iou(predu.loc[pn, "geometry"], tru.loc[pn, "geometry"])
            c = confs[i]
            print(f"  {pn:>6} | {s0[i]:4.2f} {s1[i]:4.2f} {gain[i]:+5.2f} | {decision[i]:>8} | {io:7.3f} {ip:8.3f} "
                  f"{(c if c is not None else float('nan')):4.2f}")
        # restraint simulation: feed each truth's CORRECT geometry as a pseudo-control
        print("  restraint sim (truth geom as control — SAFE = not moved, or moved <=5m):")
        for pn in t.index:
            geomT = t.loc[pn, "geometry"]; r = al.align(geomT)
            cxx, cyy = to_utm.transform(geomT.centroid.x, geomT.centroid.y)
            ffx, ffy = warp.predict(np.array([cxx]), np.array([cyy])); ffx, ffy = float(ffx[0]), float(ffy[0])
            resid = math.hypot(r["dx"] - ffx, r["dy"] - ffy); g = r["s1"] - r["s0"]
            would_stay = (r["s0"] >= S_GOOD) and (g < GAIN_MIN)
            would_flag = max(r["s0"], r["s1"]) < S_WEAK
            ww = np.clip((r["s1"] - W_LO) / (W_HI - W_LO), 0, 1) if resid <= MAX_RESID else 0.0
            applied = math.hypot(ffx + ww * (r["dx"] - ffx), ffy + ww * (r["dy"] - ffy))
            verdict = "STAY ok" if would_stay else ("FLAG ok (not moved)" if would_flag else
                      (f"move {applied:4.1f}m ok (within 5m)" if applied <= 5.0 else f"move {applied:4.1f}m UNSAFE"))
            print(f"    {pn:>5}: s0={r['s0']:.2f} s1={r['s1']:.2f} applied={applied:4.1f}m -> {verdict}")
        print("  " + str(score(pred, village)))
    al.close()
    return df


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else VILLAGES_DATA_DIR
    bundles = sorted(d for d in glob.glob(os.path.join(data_dir, "*"))
                     if os.path.isdir(d) and os.path.isfile(os.path.join(d, "input.geojson")))
    if not bundles:
        print(f"No village folders with input.geojson found under {data_dir}/")
    for bundle in bundles:
        slug = os.path.basename(bundle.rstrip("/"))
        print(f"\n=== {slug} ===")
        try:
            run_village(slug, bundle)
        except Exception as e:
            print(f"  ERROR on {slug}: {e}")
