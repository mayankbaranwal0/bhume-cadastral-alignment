"""
mesh_solve.py  (full mesh solve, v1)
===================================================================
Solve the whole village as one connected fabric instead of plot-by-plot.

STAGE 1 — mesh graph:
  Snap near-coincident plot vertices (within SNAP_TOL) into shared NODES.
  Record, per plot, its ring of node-ids; record the unique mesh edges.
  A bund shared by two plots is now ONE edge between two shared nodes.

STAGE 2 — solve (the "spring relaxation", in its clean linear form):
  Each node gets a data target = support-weighted average of the image shifts
  of the plots touching it (a no-signal plot contributes zero weight). Then
  minimise   E(u) = Σ_i W_i |u_i - t_i|²  +  k Σ_(i,j) |u_i - u_j|²
  over node displacements u:  data pull (signal nodes to their target) +
  Laplacian rigidity (neighbouring nodes move alike). Minimiser solves the
  sparse linear system  (W + kL) u = W t,  x and y separately.
  Shared nodes are single variables, so plots stay glued -> topology preserved,
  and no-signal nodes (W=0) are placed purely by their neighbours through L.

STAGE 3 — validate: truth IoU (vs official + vs A5 hybrid), a topology
  overlap check on a contiguous block, and the two no-signal truth cases.

Alignments are cached under solution/artifacts/experiments_out/mesh_align_<slug>.csv (re-runs are fast).

USAGE:  python mesh_solve.py     # from the starter-kit root
KNOBS: SNAP_TOL, K_RIGID (rigidity), SEARCH_M.
===================================================================
"""

import os, math
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from rasterio.enums import Resampling
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from pyproj import Transformer
from shapely.ops import transform as shp_transform, unary_union
from shapely.geometry import Polygon
from bhume import load
from bhume.geo import open_imagery
from solution.experiments._common import discover_villages, SCRATCH

VILLAGES = discover_villages()
SEARCH_M = 20.0; SNAP_TOL = 0.8; K_RIGID = [0.05, 0.1, 0.2]; PAD_M = 36.0; EPS = 1e-6
A5_TRUTH = {"VADNERBHAIRAV": 0.936, "MALATAVADI": 0.745}


def utm_for(g): return f"EPSG:{32600 + int((g.centroid.x + 180) // 6) + 1}"
def iou(a, b):
    u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0.0


# ---------- alignment (cached) ----------
def align_all(slug, v):
    cache = os.path.join(SCRATCH, f"mesh_align_{slug}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache).set_index("pn")
    isrc = open_imagery(v.imagery_path); bsrc = rasterio.open(v.boundaries_path)
    res = abs(isrc.res[0]); to = Transformer.from_crs("EPSG:4326", isrc.crs, always_xy=True)
    cl = Transformer.from_crs(isrc.crs, "EPSG:4326", always_xy=True).transform(*isrc.transform*(isrc.width/2, isrc.height/2))[1]
    cosl = math.cos(math.radians(cl)); R = int(round(SEARCH_M/res)); rows = []
    for pn, row in v.plots.iterrows():
        g = shp_transform(lambda x, y, z=None: to.transform(x, y), row.geometry)
        mnx, mny, mxx, mxy = g.bounds
        wi = from_bounds(mnx-PAD_M, mny-PAD_M, mxx+PAD_M, mxy+PAD_M, transform=isrc.transform)
        wb = from_bounds(mnx-PAD_M, mny-PAD_M, mxx+PAD_M, mxy+PAD_M, transform=bsrc.transform)
        H, W = int(round(wi.height)), int(round(wi.width))
        if H < 8 or W < 8: rows.append((pn, 0, 0, 0)); continue
        ti = isrc.window_transform(wi)
        bnd = bsrc.read(1, window=wb, out_shape=(H, W), boundless=True, fill_value=0, resampling=Resampling.nearest)
        E = rasterize([(g.boundary, 1)], out_shape=(H, W), transform=ti, all_touched=True, dtype="uint8").astype(float)
        if E.sum() < 8: rows.append((pn, 0, 0, 0)); continue
        S = gaussian_filter((bnd > 0).astype(float), 1.2)
        corr = fftconvolve(S, E[::-1, ::-1], mode="same"); cy, cx = np.array(corr.shape)//2
        sub = corr[max(0, cy-R):cy+R+1, max(0, cx-R):cx+R+1]
        pj, pi = np.unravel_index(np.argmax(sub), sub.shape)
        dy = (pj+max(0, cy-R))-cy; dx = (pi+max(0, cx-R))-cx
        s1 = corr[cy+dy, cx+dx]/E.sum()
        rows.append((pn, dx*res*cosl, -dy*res*cosl, float(s1)))
    isrc.close(); bsrc.close()
    df = pd.DataFrame(rows, columns=["pn", "dx", "dy", "s1"]).set_index("pn")
    df.reset_index().to_csv(cache, index=False)
    return df


# ---------- stage 1: mesh graph ----------
def ring_coords(geom):
    poly = geom if geom.geom_type == "Polygon" else max(geom.geoms, key=lambda p: p.area)
    return list(poly.exterior.coords)[:-1]

def build_mesh(plots_utm):
    verts = []; owner = []          # vertex xy, (plot, position-in-ring)
    rings = {}
    for pn, geom in plots_utm.geometry.items():
        c = ring_coords(geom); rings[pn] = []
        for (x, y) in c:
            rings[pn].append(len(verts)); verts.append((x, y)); owner.append(pn)
    verts = np.array(verts)
    # union-find snap within SNAP_TOL
    parent = list(range(len(verts)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    tree = cKDTree(verts)
    for i, j in tree.query_pairs(SNAP_TOL):
        ri, rj = find(i), find(j)
        if ri != rj: parent[max(ri, rj)] = min(ri, rj)
    # relabel clusters -> node ids
    nid = {}; node_pts = {}
    for i in range(len(verts)):
        r = find(i); nid.setdefault(r, len(nid))
    node_of = np.array([nid[find(i)] for i in range(len(verts))])
    n_nodes = len(nid)
    node_coords = np.zeros((n_nodes, 2))
    cnt = np.zeros(n_nodes)
    for i in range(len(verts)):
        node_coords[node_of[i]] += verts[i]; cnt[node_of[i]] += 1
    node_coords /= cnt[:, None]
    plot_rings = {pn: [node_of[v] for v in rings[pn]] for pn in rings}
    node_plots = {}
    for pn, ns in plot_rings.items():
        for nd in set(ns): node_plots.setdefault(nd, []).append(pn)
    edges = set()
    for pn, ns in plot_rings.items():
        for a in range(len(ns)):
            i, j = ns[a], ns[(a+1) % len(ns)]
            if i != j: edges.add((min(i, j), max(i, j)))
    shared = sum(1 for (i, j) in edges
                 if len(set(node_plots.get(i, [])) & set(node_plots.get(j, []))) >= 2)
    return dict(coords=node_coords, rings=plot_rings, node_plots=node_plots,
                edges=np.array(sorted(edges)), n_nodes=n_nodes,
                shared_frac=shared/max(len(edges), 1))


# ---------- stage 2: solve ----------
def solve(mesh, df, k):
    n = mesh["n_nodes"]; W = np.zeros(n); T = np.zeros((n, 2))
    for nd, plots in mesh["node_plots"].items():
        sw = 0.0; tx = np.zeros(2)
        for p in plots:
            if p in df.index:
                s = max(df.s1[p], 0.0); sw += s; tx += s * np.array([df.dx[p], df.dy[p]])
        W[nd] = sw; T[nd] = tx/sw if sw > 1e-9 else 0.0
    e = mesh["edges"]
    if len(e):
        i, j = e[:, 0], e[:, 1]
        data = np.concatenate([np.ones(len(i)), np.ones(len(i)), -np.ones(len(i)), -np.ones(len(i))])
        rows = np.concatenate([i, j, i, j]); cols = np.concatenate([i, j, j, i])
        L = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    else:
        L = coo_matrix((n, n)).tocsr()
    A = (diags(W) + k*L + EPS*eye(n)).tocsc()
    ux = spsolve(A, W*T[:, 0]); uy = spsolve(A, W*T[:, 1])
    return mesh["coords"] + np.column_stack([ux, uy])


def reconstruct(mesh, newpos, plots_utm):
    out = {}
    for pn, ns in mesh["rings"].items():
        if len(ns) < 3: out[pn] = plots_utm.geometry[pn]; continue
        try:
            g = Polygon(newpos[ns])
            out[pn] = g if g.is_valid and g.area > 0 else plots_utm.geometry[pn]
        except Exception:
            out[pn] = plots_utm.geometry[pn]
    return out


def overlap_excess(geoms):
    tot = sum(g.area for g in geoms); uni = unary_union(list(geoms)).area
    return (tot - uni) / tot  # fraction of area double-counted (overlap)


def run(slug, bundle):
    v = load(bundle); utm = utm_for(v.plots.geometry.iloc[0])
    plots_utm = v.plots.to_crs(utm); tru = v.example_truths.to_crs(utm)
    df = align_all(slug, v)
    mesh = build_mesh(plots_utm)
    print(f"\n########## {slug} ##########")
    print(f"  mesh: {mesh['n_nodes']} nodes, {len(mesh['edges'])} edges, "
          f"shared-edge frac {mesh['shared_frac']:.2f}, avg plots/node "
          f"{np.mean([len(p) for p in mesh['node_plots'].values()]):.2f}")

    # contiguous block for topology check
    cen = plots_utm.geometry.centroid
    d = np.hypot(cen.x - cen.x.mean(), cen.y - cen.y.mean())
    block = list(cen.index[np.argsort(d.values)[:250]])
    off_overlap = overlap_excess([plots_utm.geometry[p] for p in block])

    best = None
    for k in K_RIGID:
        newpos = solve(mesh, df, k)
        geoms = reconstruct(mesh, newpos, plots_utm)
        tious = [iou(geoms[p], tru.geometry[p]) for p in tru.index if p in geoms]
        med = float(np.median(tious))
        mesh_overlap = overlap_excess([geoms[p] for p in block])
        print(f"  k={k:>4}:  truth median IoU = {med:.3f}  (A5 {A5_TRUTH[slug]:.3f})  | "
              f"block overlap official {off_overlap:.4f} -> mesh {mesh_overlap:.4f}")
        if best is None or med > best[0]:
            best = (med, k, geoms, tious)

    med, k, geoms, tious = best
    print(f"  BEST k={k}: truth IoUs " + ", ".join(f"{p}:{iou(geoms[p], tru.geometry[p]):.2f}" for p in tru.index if p in geoms))
    # the two no-signal cases
    for p in tru.index:
        if p in df.index and df.s1[p] < 0.15:
            print(f"    low-signal truth {p} (s1={df.s1[p]:.2f}): official {iou(plots_utm.geometry[p], tru.geometry[p]):.2f} "
                  f"-> mesh {iou(geoms[p], tru.geometry[p]):.2f}  (placed by neighbours)")
    return best


if __name__ == "__main__":
    for slug, bundle in VILLAGES.items():
        run(slug, bundle)
