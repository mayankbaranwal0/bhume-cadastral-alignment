"""
neighbour_fill.py  (targeted no-signal fill on top of A5)
===================================================================
Salvage the ONE piece of the mesh that worked: place the currently-FLAGGED
no-signal plots from their corrected neighbours, and touch NOTHING else.

  1. Read A5 predictions (status + geometry per plot).
  2. Build the node graph from the official partition.
  3. ANCHOR every node touched by a corrected plot to that plot's A5 corner
     position (averaged if several corrected plots share it). These are fixed.
  4. The remaining FREE nodes belong only to flagged plots. Solve the harmonic
     (Laplace) system  L_ff x_f = -L_fa x_a  so each free corner is the smooth
     interpolation of its corrected-neighbour corners. Anchorless islands stay
     at official (tiny eps pull).
  5. Reconstruct ONLY flagged plots from the solved nodes; corrected plots keep
     their exact A5 geometry. A filled plot gets low confidence (placed by
     neighbours, not its own evidence).

This cannot dilute any A5 fix (corrected plots are frozen anchors), so it can
only add coverage. We then MEASURE whether that coverage is worth it.

USAGE:  python neighbour_fill.py     # from the starter-kit root (after A5 predictions exist)
===================================================================
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from shapely.ops import unary_union
from shapely.geometry import Polygon
from pyproj import Transformer
from shapely.ops import transform as shp_transform
from bhume import load
from bhume.io import read_predictions
from solution.experiments._common import discover_villages, A5_DIR

VILLAGES = discover_villages()
SNAP_TOL = 0.8; EPS = 1e-6; FILL_CONF = 0.15
A5_TRUTH = {"VADNERBHAIRAV": 0.936, "MALATAVADI": 0.745}


def utm_for(g): return f"EPSG:{32600 + int((g.centroid.x + 180) // 6) + 1}"
def iou(a, b):
    u = a.union(b).area; return a.intersection(b).area / u if u > 0 else 0.0
def ring_coords(geom):
    poly = geom if geom.geom_type == "Polygon" else max(geom.geoms, key=lambda p: p.area)
    return list(poly.exterior.coords)[:-1]
def overlap_excess(geoms):
    tot = sum(g.area for g in geoms); uni = unary_union(list(geoms)).area
    return (tot - uni) / tot if tot > 0 else 0.0


def build_mesh(rings_xy):
    """rings_xy: {plot: [(x,y),...]} in UTM -> node graph."""
    verts = []; owner_pos = {}
    for pn, c in rings_xy.items():
        owner_pos[pn] = []
        for (x, y) in c:
            owner_pos[pn].append(len(verts)); verts.append((x, y))
    verts = np.array(verts); parent = list(range(len(verts)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in cKDTree(verts).query_pairs(SNAP_TOL):
        ri, rj = find(i), find(j)
        if ri != rj: parent[max(ri, rj)] = min(ri, rj)
    nid = {}
    for i in range(len(verts)): nid.setdefault(find(i), len(nid))
    node_of = np.array([nid[find(i)] for i in range(len(verts))]); n = len(nid)
    coords = np.zeros((n, 2)); cnt = np.zeros(n)
    for i in range(len(verts)): coords[node_of[i]] += verts[i]; cnt[node_of[i]] += 1
    coords /= cnt[:, None]
    plot_rings = {pn: [node_of[v] for v in owner_pos[pn]] for pn in owner_pos}
    node_plots = {}
    for pn, ns in plot_rings.items():
        for nd in set(ns): node_plots.setdefault(nd, []).append(pn)
    edges = set()
    for ns in plot_rings.values():
        for a in range(len(ns)):
            i, j = ns[a], ns[(a+1) % len(ns)]
            if i != j: edges.add((min(i, j), max(i, j)))
    return coords, plot_rings, node_plots, np.array(sorted(edges)), n


def run(slug, bundle):
    v = load(bundle); utm = utm_for(v.plots.geometry.iloc[0])
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    plots_utm = v.plots.to_crs(utm); tru = v.example_truths.to_crs(utm)
    pred = read_predictions(os.path.join(A5_DIR, f"predictions_{slug}_a5.geojson")).to_crs(utm)
    status = pred.set_index("plot_number")["status"].to_dict()

    off_rings = {pn: ring_coords(plots_utm.geometry[pn]) for pn in plots_utm.index}
    coords, rings, node_plots, edges, n = build_mesh(off_rings)

    # A5 corrected corner positions per node (only corrected plots contribute anchors)
    a5_rings = {pn: ring_coords(pred.set_index("plot_number").geometry[pn]) for pn in pred["plot_number"]}
    anchor_sum = np.zeros((n, 2)); anchor_cnt = np.zeros(n)
    for pn, ns in rings.items():
        if status.get(pn) == "corrected":
            ac = a5_rings.get(pn, off_rings[pn])
            for a, nd in enumerate(ns):
                if a < len(ac): anchor_sum[nd] += ac[a]; anchor_cnt[nd] += 1
    anchored = anchor_cnt > 0
    pos = coords.copy()
    pos[anchored] = anchor_sum[anchored] / anchor_cnt[anchored, None]

    # harmonic solve for free nodes
    if len(edges):
        i, j = edges[:, 0], edges[:, 1]
        L = coo_matrix((np.concatenate([np.ones(len(i)), np.ones(len(i)), -np.ones(len(i)), -np.ones(len(i))]),
                        (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), shape=(n, n)).tocsr()
        free = np.where(~anchored)[0]; anc = np.where(anchored)[0]
        if len(free):
            Lff = (L[free][:, free] + EPS*eye(len(free))).tocsc()
            Lfa = L[free][:, anc]
            for d in (0, 1):
                rhs = -(Lfa @ pos[anc, d]) + EPS*coords[free, d]
                pos[free, d] = spsolve(Lff, rhs)

    # reconstruct flagged plots; corrected keep A5
    out = {}; filled = []; still_flagged = 0
    for pn in plots_utm.index:
        if status.get(pn) == "corrected":
            out[pn] = pred.set_index("plot_number").geometry[pn]
        else:
            ns = rings[pn]
            n_anc = sum(anchored[nd] for nd in ns)
            geom = Polygon(pos[ns]) if len(ns) >= 3 else plots_utm.geometry[pn]
            if not geom.is_valid or geom.area <= 0:
                geom = plots_utm.geometry[pn]
            move = geom.centroid.distance(plots_utm.geometry[pn].centroid)
            if n_anc >= 2 and move > 1.0:           # had corrected neighbours and actually moved
                out[pn] = geom; filled.append((pn, move))
            else:
                out[pn] = plots_utm.geometry[pn]; still_flagged += 1

    n_corr_a5 = sum(1 for s in status.values() if s == "corrected")
    n_flag_a5 = sum(1 for s in status.values() if s == "flagged")
    print(f"\n########## {slug} ##########")
    print(f"  A5: {n_corr_a5} corrected, {n_flag_a5} flagged")
    print(f"  fill: {len(filled)} flagged plots placed by neighbours, {still_flagged} stay flagged (no anchored neighbours)")
    if filled:
        moves = np.array([m for _, m in filled])
        print(f"  fill displacement from official: median {np.median(moves):.1f} m, p90 {np.percentile(moves,90):.1f} m")

    # truth effect (only flagged truths change; corrected truths are frozen)
    print("  truth IoU (official -> A5 -> fill):")
    for pn in tru.index:
        io = iou(plots_utm.geometry[pn], tru.geometry[pn])
        ia = iou(pred.set_index("plot_number").geometry[pn], tru.geometry[pn]) if pn in pred["plot_number"].values else io
        if_ = iou(out[pn], tru.geometry[pn])
        tag = status.get(pn)
        mark = "  <- filled" if (tag == "flagged" and pn in [f[0] for f in filled]) else ("  (frozen)" if tag == "corrected" else "  (stays flagged)")
        print(f"    {pn} [{tag}]: {io:.2f} -> {ia:.2f} -> {if_:.2f}{mark}")

    # topology on a contiguous block (mix of corrected + filled)
    cen = plots_utm.geometry.centroid
    d = np.hypot(cen.x - cen.x.mean(), cen.y - cen.y.mean())
    block = list(cen.index[np.argsort(d.values)[:250]])
    print(f"  block overlap: official {overlap_excess([plots_utm.geometry[p] for p in block]):.4f} "
          f"-> A5 {overlap_excess([pred.set_index('plot_number').geometry[p] if status.get(p)=='corrected' else plots_utm.geometry[p] for p in block]):.4f} "
          f"-> fill {overlap_excess([out[p] for p in block]):.4f}")
    return filled


if __name__ == "__main__":
    for slug, bundle in VILLAGES.items():
        run(slug, bundle)
