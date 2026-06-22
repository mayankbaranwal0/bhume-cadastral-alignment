"""
calibration_harness.py
===================================================================
TRUTH-FREE CALIBRATION HARNESS.

We cannot measure calibration AUC on 9 public truths (no hit/miss spread). So we
manufacture a large, labelled spread by perturb-and-recover:

  1. Align each plot to boundaries.tif. Keep plots with a real edge to recover to
     (s1 >= MIN_SUP). Their best-aligned position is the PSEUDO-TRUTH.
  2. Displace the plot by a KNOWN random shift d (3-25 m, random direction).
  3. Re-align the displaced plot -> recovered position; recompute our confidence.
  4. Label hit = IoU(recovered, pseudo-truth) >= 0.5  (did we undo d?).
  5. AUC(confidence, hit) over thousands of plots = does confidence rank the
     recoveries that worked above those that didn't?

This is the AUC the grader can't show us on the public set. It measures whether
confidence predicts RECOVERY of a known shift — a proxy for matching the hidden
truth (same failure modes: wrong-edge locking, weak/no signal). We CROSS-CHECK it
on the 9 real truths (does the same confidence rank their real IoUs?) and treat it
as a tuning/sanity tool, not a grade.

USAGE:  python calibration_harness.py     # from the starter-kit root
Outputs calibration_reliability.png and prints AUC + a reliability table per village.

KNOBS: SEARCH_M, MIN_SUP (eligible plots), DMIN/DMAX (displacement range), N_SAMPLE.
===================================================================
"""

import math
import os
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
from shapely.affinity import translate
from bhume import load
from bhume.geo import open_imagery
from solution.experiments._common import discover_villages, SCRATCH

VILLAGES = discover_villages()
SEARCH_M = 20.0
MIN_SUP = 0.12          # only test plots that have a real edge to recover to
DMIN, DMAX = 3.0, 18.0  # known displacement range (m) — spans easy to hard
N_SAMPLE = 1200
PAD_M = 36.0
SEED = 11


def utm_for(geom):
    return f"EPSG:{32600 + int((geom.centroid.x + 180) // 6) + 1}"


def auc(scores, labels):
    """Mann-Whitney AUC = P(score(hit) > score(miss)). Same form as score.py."""
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    wins = sum((p > neg).sum() + 0.5 * (p == neg).sum() for p in pos)
    return wins / (len(pos) * len(neg))


class Aligner:
    def __init__(self, village):
        self.isrc = open_imagery(village.imagery_path); self.bsrc = rasterio.open(village.boundaries_path)
        self.res = abs(self.isrc.res[0])
        self.to3857 = Transformer.from_crs("EPSG:4326", self.isrc.crs, always_xy=True)
        clat = Transformer.from_crs(self.isrc.crs, "EPSG:4326", always_xy=True).transform(
            *self.isrc.transform * (self.isrc.width / 2, self.isrc.height / 2))[1]
        self.cosl = math.cos(math.radians(clat)); self.R = int(round(SEARCH_M / self.res))

    def align(self, geom_wgs):
        g = shp_transform(lambda x, y, z=None: self.to3857.transform(x, y), geom_wgs)
        minx, miny, maxx, maxy = g.bounds
        wi = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=self.isrc.transform)
        wb = from_bounds(minx - PAD_M, miny - PAD_M, maxx + PAD_M, maxy + PAD_M, transform=self.bsrc.transform)
        H, W = int(round(wi.height)), int(round(wi.width))
        if H < 8 or W < 8:
            return None
        ti = self.isrc.window_transform(wi)
        bnd = self.bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0, resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8:
            return None
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape) // 2
        s0 = corr[cy, cx] / E.sum()
        sub = corr[max(0, cy - self.R):cy + self.R + 1, max(0, cx - self.R):cx + self.R + 1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj + max(0, cy - self.R)) - cy; dx = (pi + max(0, cx - self.R)) - cx
        s1 = corr[cy + dy, cx + dx] / E.sum()
        prom = (corr[cy + dy, cx + dx] - sub.mean()) / (sub.std() + 1e-9)
        return dict(s0=float(s0), s1=float(s1), dx=dx * self.res * self.cosl, dy=-dy * self.res * self.cosl, prom=float(prom))

    def close(self):
        self.isrc.close(); self.bsrc.close()


def iou(a, b):
    u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0.0


def run_village(slug, bundle, rng):
    village = load(bundle); plots = village.plots; utm = utm_for(plots.geometry.iloc[0])
    al = Aligner(village)
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    ids = list(plots.index)
    sample = rng.choice(ids, size=min(N_SAMPLE, len(ids)), replace=False)

    recs = []
    for pn in sample:
        geom = plots.loc[pn, "geometry"]
        base = al.align(geom)
        if base is None or base["s1"] < MIN_SUP:
            continue
        # pseudo-truth = best-aligned position
        gu = shp_transform(lambda x, y, z=None: to_utm.transform(x, y), geom)
        truth_u = translate(gu, base["dx"], base["dy"])
        # known displacement
        ang = rng.uniform(0, 2 * math.pi); mag = rng.uniform(DMIN, DMAX)
        dxk, dyk = mag * math.cos(ang), mag * math.sin(ang)
        disp_u = translate(truth_u, dxk, dyk)
        disp_wgs = shp_transform(lambda x, y, z=None: to_wgs.transform(x, y), disp_u)
        rec = al.align(disp_wgs)
        if rec is None:
            continue
        recovered_u = translate(disp_u, rec["dx"], rec["dy"])
        hit = iou(recovered_u, truth_u) >= 0.5
        recs.append((rec["s1"], rec["s1"] - rec["s0"], rec["prom"], mag, hit))
    df = pd.DataFrame(recs, columns=["sup", "gain", "prom", "dmag", "hit"])

    # confidence = same blend as the hybrid
    sup_n = np.clip(df["sup"] / (df["sup"].quantile(0.9) + 1e-9), 0, 1)
    gain_n = np.clip(np.maximum(df["gain"], 0) / 0.15, 0, 1)
    prom_n = np.clip(df["prom"] / (df["prom"].quantile(0.9) + 1e-9), 0, 1)
    df["conf"] = np.clip(0.10 + 0.85 * (0.55 * sup_n + 0.30 * gain_n + 0.15 * prom_n), 0.02, 0.98)

    A = auc(df["conf"], df["hit"])
    print(f"\n########## {slug} ##########  n={len(df)} | hit-rate {df['hit'].mean():.2f} | "
          f"calibration AUC = {A:.3f}" if A is not None else f"\n{slug}: AUC undefined")
    # reliability: confidence decile -> hit rate
    df["bin"] = pd.qcut(df["conf"], 5, labels=False, duplicates="drop")
    rel = df.groupby("bin").agg(conf=("conf", "mean"), hit=("hit", "mean"), n=("hit", "size"))
    print("  reliability (confidence bin -> actual hit rate):")
    for _, r in rel.iterrows():
        print(f"    conf~{r['conf']:.2f} : hit {r['hit']:.2f}  (n={int(r['n'])})")

    # cross-check on the 9 REAL truths: does the same confidence rank real IoUs?
    t = village.example_truths; offu = plots.to_crs(utm); tru = t.to_crs(utm)
    cc = []
    for pn in t.index:
        r = al.align(plots.loc[pn, "geometry"])
        if r is None:
            continue
        gu = shp_transform(lambda x, y, z=None: to_utm.transform(x, y), plots.loc[pn, "geometry"])
        pred_u = translate(gu, r["dx"], r["dy"])
        io = iou(pred_u, tru.loc[pn, "geometry"])
        cc.append((r["s1"], io))
    cc = pd.DataFrame(cc, columns=["sup", "iou"])
    rho = cc["sup"].corr(cc["iou"], method="spearman") if len(cc) > 2 else float("nan")
    print(f"  cross-check on real truths: Spearman(support, real IoU) = {rho:.2f} (n={len(cc)})")
    al.close()
    return df, A


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, len(VILLAGES), figsize=(6.5 * len(VILLAGES), 5)); axes = np.atleast_1d(axes)
    for ax, (slug, bundle) in zip(axes, VILLAGES.items()):
        df, A = run_village(slug, bundle, rng)
        df = df.copy(); df["bin"] = pd.qcut(df["conf"], 8, labels=False, duplicates="drop")
        rel = df.groupby("bin").agg(conf=("conf", "mean"), hit=("hit", "mean"))
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect calibration")
        ax.plot(rel["conf"], rel["hit"], "o-", lw=2, label="observed")
        ax.set_title(f"{slug}  |  recovery AUC = {A:.3f}" if A else slug, fontsize=11)
        ax.set_xlabel("confidence"); ax.set_ylabel("actual recovery rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("Calibration harness - confidence vs actual recovery (truth-free, large sample)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, "calibration_reliability.png"), dpi=115); plt.close(fig)
    print("\nsaved calibration_reliability.png")


if __name__ == "__main__":
    main()
