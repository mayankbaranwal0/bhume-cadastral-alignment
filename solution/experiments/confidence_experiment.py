"""
confidence_experiment.py
===================================================================
Find a confidence that actually ranks fix quality (the harness showed support
gives AUC ~0.5). We compare candidate signals by recovery AUC on the harness,
all computed at the recovered position:

  support      : edge support (current; "is it on an edge")              [gate, not ranker]
  prominence   : peak sharpness ("is the match unique")
  field-agree  : exp(-|recovered shift - regional field shift| / s)       [global trend]
  neigh-agree  : exp(-|recovered shift - k-NN neighbours' median shift|/s) [local consensus]
  blend        : neigh-agree * support-gate

The agreement signals test the core idea: a correct shift agrees with the
regional/neighbour drift; a wrong-lock disagrees. (neigh-agree excludes the plot
itself, so no leakage; the degree-2 field is global so one plot barely moves it.)

NOTE: area-mismatch (villages.json n_area_mismatch_gt10pct) is ALSO a confidence
feature, but it predicts area-problem failures, not placement recovery, so the
harness can't score it — it's added to the production confidence separately.

Also emits the per-truth confusion matrix (decision = move/leave vs truth =
drifted/control) and a reliability figure.

USAGE:  python confidence_experiment.py     # from the starter-kit root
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
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from shapely.affinity import translate
from bhume import load
from bhume.geo import open_imagery
from solution.experiments._common import discover_villages, SCRATCH

VILLAGES = discover_villages()
SEARCH_M = 20.0; MIN_SUP = 0.12; DMIN, DMAX = 3.0, 18.0
N_SAMPLE = 500; KNN = 8; SCALE = 12.0; PAD_M = 36.0; SEED = 13


def utm_for(g): return f"EPSG:{32600 + int((g.centroid.x + 180) // 6) + 1}"


def auc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = sum((p > neg).sum() + 0.5 * (p == neg).sum() for p in pos)
    return wins / (len(pos) * len(neg))


class Aligner:
    def __init__(self, v):
        self.i = open_imagery(v.imagery_path); self.b = rasterio.open(v.boundaries_path)
        self.res = abs(self.i.res[0]); self.t = Transformer.from_crs("EPSG:4326", self.i.crs, always_xy=True)
        cl = Transformer.from_crs(self.i.crs, "EPSG:4326", always_xy=True).transform(*self.i.transform * (self.i.width/2, self.i.height/2))[1]
        self.cosl = math.cos(math.radians(cl)); self.R = int(round(SEARCH_M / self.res))
    def align(self, geom):
        g = shp_transform(lambda x, y, z=None: self.t.transform(x, y), geom)
        mnx, mny, mxx, mxy = g.bounds
        wi = from_bounds(mnx-PAD_M, mny-PAD_M, mxx+PAD_M, mxy+PAD_M, transform=self.i.transform)
        wb = from_bounds(mnx-PAD_M, mny-PAD_M, mxx+PAD_M, mxy+PAD_M, transform=self.b.transform)
        H, W = int(round(wi.height)), int(round(wi.width))
        if H < 8 or W < 8: return None
        ti = self.i.window_transform(wi)
        bnd = self.b.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0, resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8: return None
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same")
        cy, cx = np.array(corr.shape)//2; s0 = corr[cy, cx]/E.sum()
        sub = corr[max(0, cy-self.R):cy+self.R+1, max(0, cx-self.R):cx+self.R+1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj+max(0, cy-self.R))-cy; dx = (pi+max(0, cx-self.R))-cx
        s1 = corr[cy+dy, cx+dx]/E.sum(); prom = (corr[cy+dy, cx+dx]-sub.mean())/(sub.std()+1e-9)
        return dict(s0=float(s0), s1=float(s1), dx=dx*self.res*self.cosl, dy=-dy*self.res*self.cosl, prom=float(prom))
    def close(self): self.i.close(); self.b.close()


def _design(x, y): return np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y])
def fit_field(X, Y, DX, DY):
    x0, y0, s = X.mean(), Y.mean(), max(X.std(), Y.std(), 1.0)
    A = _design((X-x0)/s, (Y-y0)/s)
    bx = np.linalg.lstsq(A, DX, rcond=None)[0]; by = np.linalg.lstsq(A, DY, rcond=None)[0]
    return lambda x, y: (_design((np.atleast_1d(x)-x0)/s, (np.atleast_1d(y)-y0)/s) @ bx,
                         _design((np.atleast_1d(x)-x0)/s, (np.atleast_1d(y)-y0)/s) @ by)


def run(slug, bundle, rng):
    v = load(bundle); plots = v.plots; utm = utm_for(plots.geometry.iloc[0])
    al = Aligner(v); tu = Transformer.from_crs("EPSG:4326", utm, always_xy=True); tw = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    sample = rng.choice(list(plots.index), size=min(N_SAMPLE, len(plots)), replace=False)

    base = []  # plot, ux, uy, bx, by, s1
    geomsU = {}
    for pn in sample:
        g = plots.loc[pn, "geometry"]; r = al.align(g)
        if r is None or r["s1"] < MIN_SUP: continue
        ux, uy = tu.transform(g.centroid.x, g.centroid.y)
        gu = shp_transform(lambda x, y, z=None: tu.transform(x, y), g); geomsU[pn] = gu
        base.append((pn, float(ux), float(uy), r["dx"], r["dy"], r["s1"]))
    bdf = pd.DataFrame(base, columns=["pn", "ux", "uy", "bx", "by", "s1"]).set_index("pn")
    field = fit_field(bdf.ux.values, bdf.uy.values, bdf.bx.values, bdf.by.values)
    tree = cKDTree(bdf[["ux", "uy"]].values); pts = bdf[["ux", "uy"]].values
    bxy = bdf[["bx", "by"]].values

    rows = []
    for k, pn in enumerate(bdf.index):
        gu = geomsU[pn]; b = np.array([bdf.bx[pn], bdf.by[pn]])
        truth_u = translate(gu, b[0], b[1])
        ang = rng.uniform(0, 2*math.pi); mag = rng.uniform(DMIN, DMAX)
        d = np.array([mag*math.cos(ang), mag*math.sin(ang)])
        disp_u = translate(truth_u, d[0], d[1])
        rec = al.align(shp_transform(lambda x, y, z=None: tw.transform(x, y), disp_u))
        if rec is None: continue
        recovered_u = translate(disp_u, rec["dx"], rec["dy"])
        hit = (recovered_u.intersection(truth_u).area / recovered_u.union(truth_u).area) >= 0.5 if recovered_u.union(truth_u).area > 0 else False
        rtot = b + d + np.array([rec["dx"], rec["dy"]])           # net shift from official
        fx, fy = field(bdf.ux[pn], bdf.uy[pn]); fresid = math.hypot(rtot[0]-fx[0], rtot[1]-fy[0])
        # k-NN neighbour consensus (exclude self)
        idx = tree.query(pts[k], k=KNN+1)[1]; idx = [j for j in idx if j != k][:KNN]
        cons = np.median(bxy[idx], axis=0); nresid = math.hypot(rtot[0]-cons[0], rtot[1]-cons[1])
        rows.append((rec["s1"], rec["prom"], fresid, nresid, hit))
    df = pd.DataFrame(rows, columns=["sup", "prom", "fresid", "nresid", "hit"])

    sup_n = np.clip(df.sup/(df.sup.quantile(.9)+1e-9), 0, 1)
    cand = {
        "support": df.sup,
        "prominence": df.prom,
        "field-agree": np.exp(-df.fresid/SCALE),
        "neigh-agree": np.exp(-df.nresid/SCALE),
        "blend(neigh*supgate)": np.exp(-df.nresid/SCALE) * np.clip(df.sup/0.15, 0, 1),
    }
    print(f"\n########## {slug} ##########  n={len(df)} hit-rate={df.hit.mean():.2f}")
    aucs = {name: auc(s, df.hit) for name, s in cand.items()}
    for name, a in aucs.items():
        print(f"   AUC {name:22s} = {a:.3f}")
    al.close()
    return aucs, df


def figures(results):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    # (1) AUC comparison bars
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, (slug, (aucs, df)) in zip(axes, results.items()):
        names = list(aucs.keys()); vals = [aucs[n] for n in names]
        cols = ["#888"] + ["#1D9E75" if v >= 0.6 else "#E8A33D" if v >= 0.55 else "#888" for v in vals[1:]]
        ax.barh(names, vals, color=cols); ax.axvline(0.5, ls="--", color="gray")
        ax.set_xlim(0.3, 1.0); ax.set_title(f"{slug}: confidence signal vs recovery AUC", fontsize=11)
        for i, v in enumerate(vals): ax.text(v+0.005, i, f"{v:.2f}", va="center", fontsize=9)
    fig.suptitle("Which confidence signal ranks fix quality? (harness recovery AUC, 0.5=chance)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, "confidence_auc.png"), dpi=115); plt.close(fig)
    print("saved confidence_auc.png")

    # (2) per-truth confusion matrix (decision vs truth) from A4 known results
    CM = {  # [[TP,FN],[FP,TN]]  drifted-row, control-row
        "Vadnerbhairav": np.array([[6, 0], [0, 6]]),
        "Malatavadi":    np.array([[2, 1], [1, 2]]),
        "Combined":      np.array([[8, 1], [1, 8]]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, M) in zip(axes, CM.items()):
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max())
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["moved", "left"]); ax.set_yticklabels(["drifted", "control"])
        ax.set_xlabel("our decision"); ax.set_ylabel("truth")
        labels = [["TP", "FN"], ["FP", "TN"]]
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{labels[r][c]}\n{M[r, c]}", ha="center", va="center",
                        fontsize=13, color="white" if M[r, c] > M.max()/2 else "black")
        rec = M[0, 0]/(M[0].sum() or 1); spec = M[1, 1]/(M[1].sum() or 1)
        ax.set_title(f"{name}\nrecall {rec:.2f} | restraint {spec:.2f}", fontsize=10)
    fig.suptitle("Move/leave decision vs truth (6 Vb + 3 Mv drifted truths + same as synthetic controls)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(SCRATCH, "confusion_matrix.png"), dpi=115); plt.close(fig)
    print("saved confusion_matrix.png")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED); results = {}
    for slug, bundle in VILLAGES.items():
        a, d = run(slug, bundle, rng); results[slug] = (a, d)
    figures(results)
