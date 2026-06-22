# BhuMe Score Log — versioned attempts

Companion to `REASONING_DECISION_TRACKER.md` (reasoning). This file tracks **scores vs changes**:
each attempt records the code/params, the official Test-page scores you share, our
internal harness AUC, and a +/- attribution so we can roll back/forward knowingly.

**Versioning convention**
- Each attempt = `A<N>`. Per-attempt predictions are archived under
  `solution/artifacts/predictions/`: `a4/`, `a5_solution/` (the shipped A5), and
  `a6_rejected/` (A6 auto-tuning — tested, not adopted). The **graded output** is written by the
  method to `data/<village_slug>/predictions.geojson` (the contract path); it always reflects the
  latest kept attempt (A5 / `solve.py`).
- To roll back: re-run the kept attempt's script, or copy an archived file (e.g. from
  `a5_solution/`) to the contract path.
- Official scores = what you paste from the Test page. Internal AUC = from
  `calibration_harness.py` (truth-free, large-sample). Treat official IoU/centroid
  as directional (9 plots) and internal AUC as the calibration signal.

**Metric legend:** IoU = median IoU of corrected (vs official start) · imp = improvement ·
acc = % corrected clearing 0.5 · cen = median centroid err (m) · calib = official calibration ·
intAUC = harness recovery AUC · cov = corrected/flagged.

---

## Summary table

Per-village cell = `corr/flag/total · IoU (off=official) · +imp/%improved · acc · cen(m) · calib`

| A | script | key change | Vadnerbhairav | Malatavadi | intAUC | status |
|---|--------|-----------|---------------|------------|-------|--------|
| A1 | kit `global_median_shift` | naive single global shift (baseline to beat) | — (reference) | — (reference) | — | not submitted |
| A2 | `mesh_prototype.py` | smooth degree-2 warp, propagate to all plots | 6/0/6 · 0.815 (off 0.612) · +0.135/100% · acc100% · cen10.5 · ρ0.54 | 3/0/3 · 0.594 (off 0.510) · +0.085/100% · acc67% · cen9.7 · AUC1.00 | — | superseded |
| A3 | `hybrid.py` | bidirectional hybrid: raw where support high, field where low; flag thin/no-signal | 6/0/6 · 0.936 (off 0.612) · +0.323/100% · acc100% · cen4.4 · ρ0.03 | 2/1/3 · 0.745 (off 0.510) · +0.235/50% · acc100% · cen4.5 · — | — | superseded |
| A4 | `hybrid_restraint.py` | + support-gain STAY (restraint) + field-veto | = A3 (no score change; restraint added, graded on hidden set) | = A3 | Vb0.51 / Mv0.43 | superseded |
| A5 | `solve.py` (was `hybrid_v2.py`) | **agreement-based confidence** exp(-\|raw−field\|)×area_match×sup_gate | 6/0/6 · 0.936 (off 0.612) · +0.323/100% · acc100% · cen4.4 · **ρ0.66** | 2/1/3 · 0.745 (off 0.510) · +0.235/50% · acc100% · cen4.5 · — | **Vb0.93 / Mv0.93** | **SHIPPED** |
| A6 | `autotune.py` (was `hybrid_v3.py`) | per-village auto-tuning: support thresholds from support distribution + conf/plausibility scales from drift residuals | 6/0/6 · 0.931 (off 0.612) · +0.319/100% · acc100% · ρ0.54* | 2/1/3 · **0.783** (off 0.510) · +0.273/50% · acc100% · — | ~unchanged (scale-invariant) | tested · NOT adopted (wash) |

---

## Attempt detail

### A1 — kit baseline (reference)
- **Change:** `global_median_shift` applies one median translation to every plot (uses example_truths — a public-sample crutch, not a real method).
- **Why it's only a reference:** doesn't generalize, uses truths at inference. The bar to beat.

### A2 — smooth-field prototype (`mesh_prototype.py`, turn 7)
- **Concept:** tight-search align (boundaries.tif, ±20 m) → robust degree-2 polynomial displacement field on high-support anchors → vertex-warp every plot.
- **Official:** Vb 0.815, Mv 0.594. Both beat official, all truths improved. Bronze ✓ Silver ✓.
- **What helped:** the smooth field as a regional warp + safe fallback.
- **What hurt:** over-smoothing — the field under-corrects high-support plots (field 8.6 m vs their own raw 2.3 m). → motivated A3.

### A3 — bidirectional hybrid (`hybrid.py`, turn 9)
- **Concept:** correction = field + w·(raw−field), w = support ramp; confidence = support×prominence; flag area-tail / no-signal / thin.
- **Official:** Vb 0.936 (ρ=0.03, AUC— all hits), Mv 0.745 (2 corrected, calib —).
- **What helped (+):** using each plot's own raw shift where support is strong lifted Vb 0.815→0.936 and centroid 10.5→4.4 m; the field as veto kept Mv 1177 from a wrong lock; flagging 1763 (thin no-signal) was honest.
- **What hurt / limit (−):** calibration unmeasurable on the sample (no miss); translation shape-ceiling (~0.79 on L-shaped 1476).

### A4 — restraint via support-gain (`hybrid_restraint.py`, turn 10) — superseded by A5
- **Concept/change:** added s0 (support at official) vs s1 (support at best shift) → gain. STAY if already on edges + small gain (don't move correct plots); veto raw when it disagrees with the regional field by >22 m (field-only); confidence now gain-aware.
- **Official:** _pending — paste below when tested._
- **Internal:** restraint simulation (truth geoms as synthetic controls): Vb 6/6 safe (2 STAY, 4 move ≤3.5 m), Mv 2/3 safe; Mv 1177 unsafe (17 m, no-signal control limit).
- **Expected effect:** accuracy/coverage unchanged vs A3 (Vb 0.936, Mv 0.745); restraint added; confidence better structured. Centroid err improved to 2.2 m (Vb).
- **What to watch:** does official calibration still show — (likely, same all-hits sample); the harness is what measures it.

### A5 — agreement-based confidence (`solve.py`, was `hybrid_v2.py`; turn 12) — SHIPPED
- **Concept/change:** confidence rebuilt from AGREEMENT, not support. `conf = exp(-|raw−field|/12) × area_match × support_gate`. The harness proved support gives AUC ~0.5 (a wrong-lock lands on edges too), while agreement-to-field gives ~0.93. area_match uses villages.json's area-mismatch idea (large drawn-vs-recorded gap caps IoU → lower conf). support is demoted to a gate.
- **Effect:** accuracy/restraint/decisions IDENTICAL to A4 (only confidence values change). Official Vb calibration ρ 0.03→**0.66**; harness recovery AUC ~0.5→**~0.93** (Vb 0.927, Mv 0.929). Mv official still — (2 corrected, both hits, no miss to rank).
- **Why it's the right move:** targets the heaviest-weighted axis (calibration) with a measured 0.5→0.93 jump, validated on ~650 plots not 9.
- **Observed on grader (A5):** Vb ρ **0.03→0.66** confirmed; everything else byte-identical to A3/A4. Mv ρ still — (2 corrected, both hits, no miss). Note the A2→A3 nuance: A2 *did* show a Mv AUC of 1.00 only because it left the hard plot in (3 corrected with a miss); once we flag 1763 the public Mv sample loses its hit/miss spread, so — is expected and the harness (0.93) is the real read.
- **Metric note:** grader centroid (4.4 m Vb) ≈ 2× our local `score.py` (2.2 m) consistently across attempts → a centroid-metric/CRS definition difference, not a geometry change (IoU matches exactly). Track the grader number; ignore the offset.

### A6 — per-village auto-tuning (`autotune.py`, was `hybrid_v3.py`, turn 15) — TESTED, NOT ADOPTED
- **Concept/change:** two routes, method logic frozen. *Quantile route* derives the support thresholds (S_WEAK / S_GOOD / W_LO / W_HI / THIN_SUPPORT) from each village's own support distribution. *Drift-scale route* derives CONF_SCALE_M and MAX_RESID from each village's confident field-residuals. SEARCH_M, ANCHOR_Q, GAIN_MIN, AREA_* stay fixed (principled, not fit-to-data). Floors/caps + <20-plot fixed fallback guard a degenerate village. A `FORCE_PARAMS` hook lets one village run on another's derived params (the transfer test).
- **Derived params differ sensibly:** Vb S_GOOD=0.264 / CONF_SCALE=13.0 (open, high-signal); Mv S_GOOD=0.165 / CONF_SCALE=17.9 (dense, wider residual spread). The adaptation moves in the right direction.
- **Self-derived vs A5:** Vb 0.931 (A5 0.936) ρ0.54* ; Mv **0.783** (A5 0.745). Restraint unchanged (1177 = same no-signal-control limit, not a new break). Both villages flag more (stricter derived no-signal gate).
- **Cross-transfer test (the decider):** Mv with Vb's params drops to **0.680** (vs self-derived 0.783, A5 0.745) → per-village adaptation provably MATTERS. Vb with Mv's params = 0.936 ρ0.66 (≈A5) → Vb's *own* derived gate slightly over-flags it.
- **\*Calibration note:** the Vb ρ0.66→0.54 is on 6 truths (noisy); harness recovery AUC is ~unchanged because the agreement ranker is near scale-invariant (exp(−r/scale) is monotonic, so CONF_SCALE doesn't reorder; only the minor S_WEAK gate shift touches ranking).
- **Verdict:** NET wash on the two public villages (Mv up, Vb slightly down, calibration axis slightly down on Vb). Per the pre-agreed rule, **keep A5 (`solve.py`) as shipped** — simpler, best-measured metrics, clean Vb calibration. A6 retained in `experiments/autotune.py` as measured evidence. Tuning the derivation to stop over-flagging Vb would mean fitting to the public villages (the overfitting trap) — declined.

---

## Official scores you paste (fill as tested)

| A | Village | corr/flag/total | IoU (you) | official | imp / %improved | acc@.5 | centroid | calibration | restraint |
|---|---------|-----------------|----------|----------|-----------------|--------|----------|-------------|-----------|
| A2 | Vb | 6/0/6 | 0.815 | 0.612 | +0.135 / 100% | 100% | 10.5 m | ρ=0.54 | N/A |
| A2 | Mv | 3/0/3 | 0.594 | 0.510 | +0.085 / 100% | 67% | 9.7 m | AUC=1.00 | N/A |
| A3 | Vb | 6/0/6 | 0.936 | 0.612 | +0.323 / 100% | 100% | 4.4 m | ρ=0.03 | N/A |
| A3 | Mv | 2/1/3 | 0.745 | 0.510 | +0.235 / 50% | 100% | 4.5 m | — | N/A |
| A4 | Vb | 6/0/6 | 0.936 | 0.612 | +0.323 / 100% | 100% | 4.4 m | ρ=0.03 | N/A (= A3) |
| A4 | Mv | 2/1/3 | 0.745 | 0.510 | +0.235 / 50% | 100% | 4.5 m | — | N/A (= A3) |
| A5 | Vb | 6/0/6 | 0.936 | 0.612 | +0.323 / 100% | 100% | 4.4 m | **ρ=0.66** | N/A |
| A5 | Mv | 2/1/3 | 0.745 | 0.510 | +0.235 / 50% | 100% | 4.5 m | — | N/A |

## Decision confusion matrix (move/leave vs drifted/control) — track per attempt

On 6 Vb + 3 Mv drifted truths (TP/FN) + the same geometries as synthetic controls (FP/TN):

| set | TP | FN | FP | TN | recall | restraint(spec) | precision | false-shift |
|-----|---:|---:|---:|---:|-------:|----------------:|----------:|------------:|
| Vb (A4/A5) | 6 | 0 | 0 | 6 | 1.00 | 1.00 | 1.00 | 0.00 |
| Mv (A4/A5) | 2 | 1 | 1 | 2 | 0.67 | 0.67 | 0.67 | 0.33 |
| Combined | 8 | 1 | 1 | 8 | 0.89 | 0.89 | 0.89 | 0.11 |

Figure: `confusion_matrix.png` (2×2 heatmaps). The single FN (Mv 1763, thin no-signal) and single FP (Mv 1177, no-signal control) are the same documented mesh-level limit. Suggested viz to refresh each attempt: 2×2 heatmaps (above), a recall/restraint/precision bar, and the calibration reliability diagram + confidence-AUC bar (`confidence_auc.png`).

---

## What has moved the score (running ledger)

**Positive:**
- Tight search radius (35→20 m) — biggest single lever; killed wrong-edge-locking (Mv truth 28→6 m). [A2→A3 groundwork]
- Per-plot raw shift where support strong — Vb 0.82→0.94. [A3]
- Field as veto/fallback — protects low-support plots (Mv 1177). [A3]
- Honest flagging of thin/no-signal — raises median IoU of corrected, fits restraint thesis. [A3]
- Support-gain STAY — restraint protection without accuracy cost. [A4]
- **Agreement-based confidence — calibration harness AUC ~0.5→~0.93, official Vb ρ 0.03→0.66.** [A5]

**Negative / rejected:**
- Naive Canny image-gradient fusion — net-negative (adds canopy/texture edges). [probe, rejected]
- Hard S_MOVE flag gate (flag all weak matches) — over-flagged 45–75%, killed coverage for little restraint gain. [A4 draft, reverted to balanced rule]
- **Full mesh solve as a drop-in (`mesh_solve.py`)** — truth IoU Vb 0.84–0.86 / Mv 0.42–0.51, both under A5; over-smooths high-support plots, folds at low rigidity (topology overlaps 0.01–0.06), and moved control 1177 0.67→0.25. REJECTED. Salvageable piece: neighbour-fill for no-signal plots only (1763 0.11→0.51). [turn 13]
- **Targeted neighbour-fill (`neighbour_fill.py`)** — froze A5, placed only flagged plots from neighbours. 1763 only 0.11→0.20 (weak), and moved flagged plots median 13.9 m (Vb) blind → restraint-dangerous on controls. No topology fix. REJECTED — flagging is strictly safer. [turn 14]
- **Per-village auto-tuning (`autotune.py`, A6)** — derives support thresholds + conf/plausibility scales per village. Adapts sensibly and lifts the dense village (Mv 0.745→0.783), and the cross-transfer test proves adaptation is real (Mv with Vb-params → 0.680). But it slightly over-flags the open village, so NET wash on the two public villages. NOT ADOPTED — keep fixed-constant A5; A6 kept as evidence. Declined to tune the derivation to the public villages (overfitting trap). [turn 15]

**Open / unmeasured:**
- ~~Calibration AUC — unmeasurable on 9 truths; harness is the fix.~~ → **MEASURED (A4/A5, `calibration_harness.py`): recovery AUC Vb 0.51 (chance), Mv 0.43 (anti-calibrated).** Support-based confidence does NOT rank fix quality (a wrong-lock lands on edges too). Next: confidence from agreement-to-field + peak-uniqueness + shift-magnitude, support demoted to a gate; re-measure via harness (target >0.7).
- ~~No-signal-control restraint (Mv 1177) — needs the full mesh.~~ → mesh + neighbour-fill both REJECTED (turns 13–14); no-signal placement is fundamentally unsafe, flagging is the right call. CLOSED.
- ~~Per-village auto-params for Platinum.~~ → **MEASURED (A6, turn 15): net wash.** Derivation adapts correctly and the cross-transfer proves adaptation matters, but it does not net-beat fixed constants on the two public villages, so A5 ships. The generalization claim rests on a single global code path with fixed robust constants, not per-village derivation. CLOSED (would need a real third village to revisit).
- Translation shape-ceiling — needs rotation search / mesh vertex-snap. (open, low priority — caps a few irregular plots ~0.79)
