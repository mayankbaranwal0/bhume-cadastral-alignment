# Solution

`solve.py` is the method. It aligns each plot to the field-boundary raster,
fits a regional warp, applies a support-gated hybrid of the two, leaves
already-correct plots in place, flags no-signal/area/sliver plots, and scores
confidence by agreement with the regional consensus.

## Run
From the starter-kit root:

    uv run python solve.py

`solve.py` lives at the repo root (alongside `quickstart.py`), so `import bhume`
resolves with no `PYTHONPATH`. It auto-discovers every village folder under `data/`
(any folder with an `input.geojson`) and writes that village's
`data/<slug>/predictions.geojson`. Hidden villages (no `example_truths.geojson`)
are handled; the self-score and restraint read-outs are skipped when absent.

## Figures & diagnostics

Written to `artifacts/figures/` (`key/` = load-bearing, `diagnostic/` = exploratory).

### The regional warp field — `key/warpfield.png`

![Fitted degree-2 warp field, per village](artifacts/figures/key/warpfield.png)

The heart of the method made visible: the **fitted degree-2 polynomial displacement field**, drawn
as an arrow grid over each village (left Vadnerbhairav, right Malatavadi). Each arrow is the
correction the field applies at that location — its **direction** is where the official cadastre is
pushed to reach the real field, its **length/colour** the drift magnitude in metres. It is fit
(robustly, with iterative trimming) only to the high-edge-support plots, then evaluated everywhere.

What it shows, and the insights it gives:
- **Drift is a smooth, coherent field — not noise, and not a single shift.** The arrows turn and
  grow across the sheet: a low-order *rotational/affine-plus* pattern, the signature of a
  georeferencing distortion. That is precisely why the kit's global median shift leaves so much on
  the table — no constant vector fits a field that rotates and scales across a village. Degree-2
  captures it; a wigglier global fit (RBF/TPS) was deliberately avoided — the leftover is better
  handled per-plot than by overfitting the global field.
- **It confirms drift is coherent in *both* villages.** Malatavadi's per-plot shifts looked nearly
  random early on (directional coherence R≈0.06); the field shows that was a sparse-edge *coverage*
  artifact, not true incoherence — its fitted field is as structured as Vadnerbhairav's. That is
  what made regional propagation viable for the dense village.
- **The RMS residual in each title (Vb 15.2 m, Mv 17.9 m) is the budget the field cannot explain.**
  Drift decomposes as *smooth regional warp* (this picture) **+** a ~15–18 m per-plot local residual.
  So the field is the right layer for the regional part and a safe fallback everywhere, but on a
  plot with strong edge support its own raw shift is more precise — which is exactly why the
  correction is a **support-gated hybrid** of field and raw shift, not the field alone.

In the pipeline the field plays three roles: the **prior** every plot starts from, the **fallback**
for low-support plots, and the **veto** that kills a wrong edge-lock (a raw shift disagreeing with
the field by >22 m is rejected, falling back to the field).

### Calibration — support fails, agreement wins — `key/calibration_reliability.png`, `key/confidence_auc.png`

![Reliability of support-based confidence](artifacts/figures/key/calibration_reliability.png)

The **refutation**: our first confidence signal (edge *support*) is uncalibrated — recovery rate is
flat ~0.85 in Vadnerbhairav (AUC 0.51, chance) and *falls* as confidence rises in Malatavadi
(AUC 0.43, anti-calibrated). A wrong lock lands on edges too, so support measures "on an edge", not
"on the *right* edge".

![Confidence signal vs recovery AUC](artifacts/figures/key/confidence_auc.png)

Measuring every candidate signal on the truth-free harness settles it: **agreement with the regional
field** (`exp(−|raw−field|)`) ranks fix quality at **AUC 0.93** in both villages, vs ~0.5 for support
and ~0.56–0.61 for peak prominence. That is the signal the shipped confidence uses, support demoted
to a gate. On the grader it lifted Vadnerbhairav's visible rank correlation 0.03 → 0.66.

### Restraint — the decision confusion matrix — `key/confusion_matrix.png`

![Move/leave vs drifted/control confusion matrix](artifacts/figures/key/confusion_matrix.png)

There are no already-correct control plots in the public truths, so we synthesise them — feed each
truth's *correct* geometry back through the pipeline and ask whether we'd wrongly move it. Scored as
move/leave vs drifted/control: **Vadnerbhairav recall 1.0 / restraint 1.0** (6 drifted all moved,
6 controls all left), **Malatavadi 0.67 / 0.67**, **combined 0.89 / 0.89**. The single false negative
(thin no-signal 1763) and false positive (no-signal control 1177) are the *same* limit: a plot with
no edge signal even at its correct position can't be told from a drifted one — which is why flagging
is the honest action.

### Per-truth overlays — `key/augmented_overlay_*.png`

![Per-truth boundary overlays, Vadnerbhairav](artifacts/figures/key/augmented_overlay_VADNERBHAIRAV.png)

Each public truth plot with **green = hidden truth, red = official (drifted), white = regional field,
orange = the raw per-plot shift the hybrid uses**, on the imagery, IoU annotated. The method reads
plot-by-plot: where edge support is strong the orange snaps onto the green truth (1145, 1710, 622 →
0.9+); 1476 is the L-shape translation can't fully fix (~0.79 ceiling); white (field) is the sensible
fallback where a raw shift would lock wrong. (Malatavadi: `augmented_overlay_MALATAVADI.png`.)

## Layout
- `../solve.py`         - the method, end to end (at the repo root)
- `experiments/`        - development scripts + the rejected experiments (full mesh solve, neighbour-fill, per-village auto-tuning)
- `tracking/`           - `METHOD.md`, `REASONING_DECISION_TRACKER.md`, `SCORE_LOG.md`, `villages.json`
- `artifacts/figures/`  - calibration AUC, confusion matrix, reliability, overlays, warp field
- `artifacts/gallery/`, `artifacts/review_*.html` - trust-layer artifacts (decision gallery + interactive map)
- `artifacts/predictions/` - archived predictions: `a4/`, `a5_solution/` (shipped A5), `a6_rejected/` (A6 auto-tuning, not adopted)

The graded outputs are written to `data/<slug>/predictions.geojson` per the contract.
The original starter kit (`bhume/`, `quickstart.py`, etc.) is unchanged.
