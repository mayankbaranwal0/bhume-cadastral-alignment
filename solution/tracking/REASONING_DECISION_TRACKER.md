# Reasoning & Decision Tracker

Living document. We update it as we observe, verify, decide, and pivot.
Principle for the whole challenge: **depth of reasoning over breadth of coverage.**

**Status legend:** `OPEN` (live question) · `SUPPORTED` (evidence for) · `REJECTED` (evidence against) · `NEEDS-DATA` (can't judge until we look) · `HOLDING` (decided for now, revisit on trigger)

**Last updated:** 2026-06-20 (turn 15) · context: A5 shipped as `solve.py`; mesh + neighbour-fill + per-village auto-tuning all tested and rejected/parked; repo packaged for submission.

---

## 0. The task in one line

For each plot, return our best estimate of its true on-the-ground boundary plus a confidence, and flag the ones we can't place. Submit the **method** (code), not hand-edited geometry. Scored on a hidden truth set.

---

## 1. Working hypotheses (mutable — change on contrary evidence)

| ID | Hypothesis | Status | Trigger to revisit |
|----|-----------|--------|--------------------|
| WH1 | Example truths are used for **validation only**, never to estimate the correction. Strengthened: treat them as a **locked test set**. They may inform *understanding* (look once at truth−official vectors to feel drift structure) but must **never enter the estimator** (no fitting shift/warp/threshold to them). | HOLDING | If we ever feel tempted to tune to the 9 points — that temptation *is* the trigger to stop. |
| WH2 | Consume `boundaries.tif`'s learned edges rather than training our own edge model. | RESOLVED — boundaries.tif + tight search; **naive fusion rejected** | Turn 6 ablation: tightening search (35→18m) is the real fix (Vb resid 3.8→2.3, Mv 28→5.8). Naive Canny image-gradient fusion HURTS (Vb 2.3→3.7, Mv 5.8→18.3) — it carpets the patch with canopy/texture/building edges, not bunds. Keep boundaries.tif only. Mv's no-signal majority is a coverage problem for the mesh, not a missing edge source. |
| WH3 | Placement drift is **spatially coherent** across the sheet. Refined: **coherent in aggregate, too noisy to read per-plot.** | SUPPORTED (both villages) | Turn 7: degree-2 smooth warp fits BOTH villages with similar residual RMS (Vb 15.2m, Mv 17.9m) and clear rotational field structure. Mv's earlier near-random R was a no-signal-coverage artifact, not true incoherence. Coherent regional warp + ~15m per-plot local residual. |
| WH4 | The transform is richer than pure translation: roughly affine over the sheet + per-plot residual; per-plot rigid (no reshape on clean cases). | WEAKLY SUPPORTED | Can't confirm rotation/scale yet — per-plot noise (wrong-edge locking) swamps it. Need the gated/mesh estimate before fitting a transform class. |
| WH5 | Per-plot image alignment is primary. **Revised:** per-plot image is primary **only where edge support is strong**; elsewhere the reliable regional warp leads. A strong local match still overrides the prior (restraint). | REVISED | Turn 4: per-plot is noisy (R=0.41) and magnitude-biased (~2× true). Regional aggregate is the trustworthy layer; per-plot refines only the high-support subset. |
| WH6 | Treat the cadastre as a **connected mesh of shared bunds**, not independent polygons. Solve one topology-preserving deformation of the shared-vertex network onto the visible bund network. | SUPPORTED as a model · **REFUTED as a drop-in solver (turns 13–15)** | Turn 4: both villages are exact planar partitions (overlap 0%, union/sum=1.0000, shared-perimeter 86%/97%, mean 4.5/5.5 neighbours); the partition fact is real and still informs restraint. BUT the joint mesh solve underperforms the per-plot hybrid (Vb 0.86 vs 0.94, Mv 0.51 vs 0.75), dilutes high-support plots, folds into overlaps, moved a control 0.67→0.25 (INS-34); the targeted neighbour-fill is restraint-unsafe (INS-36). The regional-anchor idea survived; the joint-solve idea did not. |

---

## 2. Assumptions

| ID | Assumption | Basis | Risk if wrong |
|----|-----------|-------|---------------|
| A1 | At grading time, our code runs on **hidden villages with NO example_truths**. The baseline's use of truths is a public-sample crutch only. | CONTRACT: "code that turns a village bundle (plots + imagery + hints) into predictions." | Whole method must be truth-free; any reliance on truths breaks on the hidden set. |
| A2 | `recorded_area_sqm` excludes pot-kharaba; full parcel extent ≈ recorded + pot-kharaba. Compare drawn geometry to the **total**, not cultivable alone. | CONTRACT + Understand page. | Mis-triages placement vs area errors. |
| A3 | Imagery is EPSG:3857 (web-mercator metres); plots/output are EPSG:4326 (lon/lat). Kit helpers hide the mismatch. | geo.py. | Silent misalignment of everything. |
| A4 | All distances/areas should be reasoned in **metres** (local UTM), not pixels, for cross-village validity. | score.py uses local UTM; two villages differ 0.6 vs 1.2 m/px. | Pixel-hardcoded thresholds fail across villages → fails Platinum. |
| A5 | The "truth line" is never given at inference. We align the official polygon to the **image** (real field), inferring the edge, not snapping to a provided target. | Understand page; the green line is conceptual. | Mental model error that derails approach. |

---

## 3. What we know about the data (from kit + site, pre-download)

| Village | District | Plots | Extent | Median plot | Imagery | Truths | Character |
|---------|----------|------:|-------:|------------:|--------:|-------:|-----------|
| Vadnerbhairav | Nashik | 2,457 | 54.2 km² | 7,753 m² | ~1.2 m/px | 6 | Open agrarian, large well-separated fields. Drift easy to see — **build intuition here first.** |
| Malatavadi | Kolhapur | 2,508 | 5.8 km² | 872 m² | ~0.6 m/px | 3 | Mixed, tightly-packed parcels near a town. Crowded edges — **where confidence earns its keep.** |

**input.geojson properties:** `plot_number` (echo exactly), `village`, `map_area_sqm` (drawn), `recorded_area_sqm`/`_ha` (cultivable, sum of holdings, **excludes pot-kharaba**), `pot_kharaba_ha`, `surveys` (array of survey_no → holdings → {holder anonymised, area_ha}). Some plots have null records / empty surveys — part of the real data.

**Bundle files:** `input.geojson` (plots to transform) · `imagery.tif` (PRIMARY signal) · `boundaries.tif` (ROUGH learned field edges; dense open land, thin under canopy/buildings) · `example_truths.geojson` (self-score only).

### 3a. Vadnerbhairav inspection findings (turn 4, measured)

- `input.geojson`: 2,457 plots, EPSG:4326. Columns: plot_number, village, map_area_sqm, recorded_area_sqm, recorded_area_ha, pot_kharaba_ha, surveys, geometry. Sample plot 1: drawn 7233 m², recorded 6200 m², pot 0, single survey/holding.
- `imagery.tif`: 7552×8680, **3-band uint8 RGB**, EPSG:3857, **1.19 m/px**, no nodata.
- `boundaries.tif`: 3776×4340, **1 band uint8, values {0,255} only → BINARY edge mask**, EPSG:3857, **2.39 m/px (COARSER than imagery, ~half res)**. ~7% of pixels are edges in sampled centre. → V-T1 RESOLVED.
- `example_truths.geojson`: 6 plots [1145,1403,1476,1710,2647,622], all `status='aligned'` (no `already_correct` controls → restraint untestable on public sample, as README warned). Empty notes.
- **Official-vs-truth IoU (real numbers, local UTM EPSG:32643):** 622→0.82, 1403→0.69, 1710→0.61, 1476→0.56, 1145→0.50, 2647→0.41. Median official IoU ≈ 0.58. Centroid errors 10–19 m.
- **Area ratio drawn/(rec+pot):** five plots 0.96–1.04 (placement candidates), **2647 = 0.78** (area outlier, and also lowest IoU + pond in frame + shape mismatch → textbook F1 flag case).

**Implication for V-T1 → alignment method:** binary edges at 2.39 m/px ⇒ distance-transform / chamfer matching against the 255-pixels (not a soft-probability cost surface). Edge mask is coarser than imagery, so sub-pixel-of-boundaries precision (~2.4 m) is the floor from this signal alone; imagery gradients (1.19 m/px) needed for tighter alignment, esp. for Malatavadi's <10 m requirement.

---

## 4. Scoring reality (drives strategy)

| Layer | Metric | What it rewards |
|-------|--------|-----------------|
| Accuracy | median IoU of corrected vs truth, as **improvement over official**; IoU ≥ 0.5 = hit; centroid err (m). | Fixes that land closer to the real field. |
| **Calibration (★ weighted most)** | AUC of confidence vs binary (IoU ≥ 0.5). Flat/random = 0.5. | Confidence that **ranks** good fixes above bad ones. Hardest to fake. |
| Restraint | control plots already correct; moving > 5 m = false shift (penalty). | Leaving correct plots alone. |

**Strategic consequence (INS-1, see §7):** the product is the *trust layer*, not the geometry. Organize the solution and the video around "which fixes do I trust and why."

Tiers stack: Bronze (runs) → Silver (beats official) → Gold (confidence tracks accuracy) → Platinum (generalizes across villages without hand-tuning). "A clear, thin solution you can explain beats a higher-scoring one you can't."

---

## 5. Verification & validation plan

**Truth-free self-consistency (PRIMARY validator, works on all ~2,500 plots):**
- VV1: edge support — fraction of corrected polygon perimeter landing on detected edges after alignment.
- VV2: neighbour agreement — does a plot's independent image-shift agree with neighbours' shifts (residual to smooth field)?
- VV3: area consistency — corrected polygon still encloses ≈ recorded + pot-kharaba.
- VV4: cross-source edge agreement — boundaries.tif edges vs image-gradient edges concur at the chosen position.
- VV5: alignment peak quality — sharp/isolated (trustworthy) vs flat/multimodal (ambiguous).

**Truth-based (SECONDARY, locked test set, look rarely):**
- VV6: on the 6+3 truths, does image-derived shift match truth−official? Final sanity check only. Never tune to it.

**Open verification tasks (do on download):**
- V-T1 `RESOLVED (turn 4)`: `boundaries.tif` = binary {0,255} single-band edge mask, 2.39 m/px (coarser than imagery). ⇒ chamfer/distance-transform matching; supplement with 1.19 m/px image gradients for sub-2.4 m precision.
- V-T2 `NEEDS-DATA`: histogram drawn/(recorded+pot-kharaba) ratio per village → baseline flag rate, placement-vs-area split.
- V-T3 `NEEDS-DATA`: image-derived per-plot shift quiver over each village → confirm/deny WH3/WH4 (coherent vs per-plot; translation vs affine).
- V-T4 `NEEDS-DATA`: distribution of drift magnitude (m) per village → set search radius; check scale-dependence (generalization risk).
- V-T5 `NEEDS-DATA`: does boundaries.tif actually localize true field edges (overlay on imagery on a dozen plots)? Tests WH2.

---

## 6. Flag-vs-correct taxonomy (the actual product)

Naming *why* a plot can't be corrected; each maps to a distinct confidence/flag signal.

| ID | Failure mode | Detector | Action |
|----|-------------|----------|--------|
| F1 | Area mismatch (drawn/recorded ratio far from 1) — geometry and record fundamentally disagree. | A2 ratio. | Flag (moving won't help). |
| F2 | No record (null surveys/area) — can't cross-check. | input properties. | Image-only, lower confidence. |
| F3 | Invisible field (canopy, buildings) — edge not visible in image or boundaries.tif. | VV1 low + boundaries thin. | Flag / low confidence. |
| F4 | Ambiguous placement (flat/multimodal alignment peak; multiple candidate fields). | VV5. | Flag. |
| F5 | Already correct (control) — drift ≈ 0. | strong local match at current position. | Don't move (restraint); flag or corrected-with-~0-shift. |
| F6 | Genuine reshape needed (wrong shape, not just displaced) — beyond translate/rotate. | shape mismatch after best alignment. | Flag unless strong edge support for full re-fit. |

---

## 7. Insights

- INS-1: **The product is the trust layer.** BhuMe = verification layer / CIBIL-for-land. Calibration weighted most is them telling us what they're building. Center solution + video on trust, not geometry. `[turn 2]`
- INS-2: **Understanding vs estimation line for WH1.** Looking once at truth−official to form a hypothesis = understanding (allowed). Encoding those vectors into the solver = estimation (forbidden). At n=9, primary validation must be truth-free (§5). `[turn 2]`
- INS-3: **WH2 failure geography = the two villages.** boundaries.tif strong on Vadnerbhairav (open), strains on Malatavadi (town). The villages were chosen to expose exactly this. `[turn 2]`
- INS-4: **Regional-warp vs restraint tension (→ WH5).** Smooth warp says "move"; a correct plot's drift is 0. Local image match must override the prior, never vice versa. `[turn 2]`
- INS-5: **The error decomposes:** coherent regional warp (georeferencing) + per-plot residual (local). Baseline captures only a global translation; the residual is the interesting part. `[turn 1]`
- INS-6: **Area ratio is a free, image-free triage signal** computable before touching a pixel. `[turn 1]`
- INS-7: **IoU is size-sensitive: IoU = (L−d)/(L+d) for side L, shift d.** A 10 m miss → 0.80 IoU on Vadnerbhairav's median field (L≈88 m) but 0.49 on Malatavadi's (L≈29 m). Same alignment, opposite hit/miss. ⇒ Malatavadi needs sub-10 m alignment to clear the 0.5 threshold; identical pipeline posts lower IoU there for free. This is why Malatavadi is "where confidence earns its keep." `[turn 4]`
- INS-8: **AUC is rank-based and thresholded at IoU 0.5.** Only confidence *ordering* vs the hit/miss split matters, not absolute values → a monotone proxy suffices, don't agonize over scale. Undefined if corrected pool is all-hits or all-misses → keep a confidence *spread*. `[turn 4]`
- INS-9: **Flagging removes a plot from the AUC pool** (only `corrected` plots score for calibration). ⇒ correct the plots where confidence is informative; flag the truly unjudgeable so they don't pollute the ranking. Restraint and calibration are coupled. `[turn 4]`
- INS-10: **Scored "calibration" is actually DISCRIMINATION** (AUC ranking + Spearman). True reliability (0.7 ⇒ ~70% right / Brier) is NOT computed by the kit. ⇒ optimize ranking for the score; genuine probabilities are a defensible bonus for the trust-layer video, not a scoring need. `[turn 4]`
- INS-11: **The star metric in one line: "can you sort your own work."** Confidence = monotone product/geom-mean of truth-free signals (peak prominence, edge support, neighbour agreement, area sanity, cross-source agreement); litmus = sort corrected plots by confidence, top must be the ones you'd stake money on. `[turn 4]`
- INS-34: **WH6 refuted as a drop-in.** Neighbours don't reconstruct a plot's exact position under discontinuous local drift; the joint mesh moved control 1177 0.67→0.25. The mesh is a useful model, not a better solver. `[turn 13]`
- INS-36: **No-signal placement is fundamentally unsafe.** Can't tell a drifted-blank plot from a correct control, so any placement (field / mesh / fill) risks controls; flagging is the only restraint-safe action. `[turn 14]`
- INS-38: **Per-village adaptation is real, but our derivation is a wash on these 2 villages.** Cross-transfer proves wrong params cost Mv 0.745→0.680; self-derived lifts Mv to 0.783 but over-flags Vb. Net flat → keep fixed-global A5. `[turn 15]`
- INS-39: **Decline to tune the derivation to the public villages.** The only way to 'see' the Vb over-flag is the public results; tuning to them is the overfitting trap. Keep simpler, report the wash. `[turn 15]`
- _(INS-12 … INS-37 live inline in the §11 findings log, at their turns.)_

---

## 8. Decisions

| ID | Decision | Rationale | Date |
|----|----------|-----------|------|
| D1 | Understand-before-build phase first; no solution code until the observation tasks (V-T1..V-T5) are done. | Depth over breadth; let data choose the transform model. | 2026-06-18 |
| D2 | Adopt WH1 (strengthened) and WH2 as starting stances; WH5 as an ordering rule. | See §1. | 2026-06-18 |
| D3 | Reason in metres / local UTM throughout (A4). | Cross-village generalization. | 2026-06-18 |
| D4 | Ship **A5 (`solve.py`)**: tight-search per-plot align + regional-warp hybrid, agreement-based confidence, support-gain restraint, honest flagging. | Beats official (IoU 0.936/0.745), harness calibration AUC ~0.93, restraint validated; thin and explainable. | 2026-06-18 |
| D5 | **Reject** both mesh directions (full solve, neighbour-fill) and per-village auto-tuning (A6) as drop-ins; keep all three as measured evidence in `experiments/`. | Mesh dilutes good plots / folds / moves controls (INS-34); no-signal placement is unsafe (INS-36); auto-tuning a net wash (INS-38). Simplicity wins when complexity doesn't measurably pay. | 2026-06-20 |

---

## 9. Pivots

| Date | From → To | Trigger |
|------|-----------|---------|
| 2026-06-18 (turn 4) | **Per-plot independent alignment → mesh-constrained + support-gated alignment.** Stop treating 2,457/2,508 plots as independent matching problems. Solve the shared-bund network jointly, anchored by a robust regional shift, refined locally only where edge support is strong. | Full-population aligner showed wrong-edge locking: drift inflated to ~27m (true ~15m), per-plot direction near-random (R 0.11–0.41), confident-wrong locks onto neighbour/road edges in dense parcels. The planar-partition structure (WH6) makes the joint solve natural and prevents the failure by construction. |
| 2026-06-20 (turns 13–15) | **Mesh-constrained joint solve → per-plot hybrid + regional warp + honest flagging (no joint solve shipped).** | Joint mesh + neighbour-fill both underperformed / were restraint-unsafe (INS-34/36); per-village auto-tuning a wash (INS-38). The regional-anchor + support-gated local-refinement idea held; 'solve the network jointly' did not. Shipped A5/`solve.py`. |

---

## 10. Open questions (top of mind)

- Q1: What exactly is in boundaries.tif? (V-T1) — gates the alignment method.
- Q2: Coherent warp or per-plot drift? Translation or affine? (V-T3/T4) — gates the transform model.
- Q3: What flag rate does area-ratio triage imply, per village? (V-T2)
- Q4: How do we make confidence *rank* (AUC), not just average — which of VV1–VV5 actually separate hits from misses?
- Q5 `RESOLVED (turn 15)`: tested per-village auto-adaptation (A6, `autotune.py`) vs fixed-global config. Cross-transfer proves adaptation is real (wrong params cost Mv 0.745→0.680), but our derivation is a **net wash** on the two public villages (lifts Mv to 0.783, slightly over-flags Vb), so **kept the single fixed-global method (A5/`solve.py`)** — simpler, best-measured, clean Vb calibration. Generalization rests on one global code path with robust constants; a genuine third village would be needed to revisit.

---

## 11. Findings log

### 2026-06-18 · Vadnerbhairav bundle inspected (turn 3)

**V-T1 — boundaries.tif resolved (Q1 answered).** Binary edge mask: 1 band uint8, only values {0, 255}, ~5.2% of pixels are edge. Resolution 2.389 m/px = exactly half the imagery's 1.194 m/px. CRS 3857. Implication: it's hard edges, not soft probabilities → use a distance transform / chamfer cost against it; "edge support" = fraction of corrected perimeter falling on a 255 pixel within tolerance. Coarser than imagery, so fine localisation may need the image gradient too.

**imagery.tif.** EPSG:3857, 3-band RGB uint8, 7552×8680 px, 1.194 m/px. bounds ≈ (8.237e6, 2.299e6)–(8.246e6, 2.309e6) mercator → ~lon 74, lat 20.3 → UTM 43N (EPSG:32643).

**input.geojson.** 2457 plots. Columns: plot_number, village, map_area_sqm, recorded_area_sqm/_ha, pot_kharaba_ha, surveys, geometry. CRS 4326.

**example_truths.** 6 plots [1145, 1403, 1476, 1710, 2647, 622], all status="aligned" (no already_correct controls → restraint not testable here, matches kit note).

**V-T2 — area ratio drawn/(recorded+pot-kharaba) (Q3 answered).** 2446/2457 have usable records; 11 null. Quantiles: 5%=0.595, 25%=0.897, 50%=1.011, 75%=1.157, 95%=1.996. Median ≈ 1.0 → cadastre and record agree on size for the typical plot. 68.5% in 0.8–1.25 (placement candidates). Tails: 3.5% < 0.5, 5.0% > 2× (≈8.5% area-mismatch / flag suspects, F1). Gives a concrete flag baseline before any imagery.

**V-T3/V-T4 — drift on 6 truths (understanding-only look, WH1-safe).** Official IoU vs truth median **0.584** (4 of 6 already ≥ 0.5; 622=0.824 ~correct; 2647=0.414 clear miss). Drift magnitude median **15.4 m**, range 10.6–18.6 m. Net direction ~N (median dx=−4.4, dy=+11.4 m) but bearings split [297,326,303 | 9,351,3] → two directional clusters, not one uniform shift → supports a spatially-varying warp over a single translation. Areas preserved official≈truth on these clean cases → per-plot motion is rigid (translate, maybe small rotate), not reshape.

**Concept grounding (for the video / self-knowledge):**
- IoU = intersection ÷ union area (UTM metres), 0–1; accuracy metric AND the binary hit/miss label at threshold 0.5. Area-normalised → same metre drift hurts small plots more (Malatavadi harder). Structurally punishes area errors → those should be flagged.
- AUC (score.py form) = P(confidence on a random hit > confidence on a random miss). Ranking metric, not absolute calibration. 0.5 = chance, 1 = perfect. Weighted most; hardest to fake.
- Confidence "until now" = flat 0.5 (baseline default) → AUC = 0.5 → **uncalibrated; this is the open problem.** Build it from truth-free signals (peak sharpness, edge support, neighbour agreement, area sanity); only the *ranking* matters for AUC.

**New insights:**
- INS-7: Official is only ~15 m / IoU 0.58 off here, not wildly wrong. Headroom per plot is moderate (0.58 → ~0.85), and over-moving already-good plots (622) is a real risk → restraint matters even within the "corrected" set. `[turn 3]`
- INS-8: AUC rewards ranking, not probability. We need signals that *separate* our hits from misses, not a true probability estimate. Monotonic transforms are free. `[turn 3]`
- INS-9: boundaries.tif being binary + half-res means it's a coarse chamfer target; sub-pixel/fine placement will lean on the image gradient, especially in Malatavadi. `[turn 3]`

**Resolved/updated:** V-T1 ✅ · V-T2 ✅ · V-T3/V-T4 ✅ (6-plot understanding look) · Q1 ✅ · Q3 ✅. Still open: V-T3 on full population (image-derived shift quiver, truth-free) to confirm WH3/WH4 and set search radius (V-T4 full); V-T5 (does boundaries.tif localise true edges — overlay check).

### 2026-06-18 · Malatavadi bundle + full-population alignment (turn 4)

**Malatavadi basics.** 2508 plots, median 872 m². imagery 0.597 m/px (2× finer than Vadner), boundaries 1.194 m/px (again exactly half imagery res). UTM 43N. Area ratio: median 1.002, 69.5% in 0.8–1.25, tails 6.4% (fewer area-problems than Vadner's 8.5%); 53 plots null records. Drift (3 truths): |d| median 12.4m (4.2–13.9), bearings [170,90,50] (scattered), **official IoU median 0.510** — right on the hit threshold → far more fragile than Vadner's 0.584; every metre flips hit↔miss. boundaries edge density 2.3% (vs Vadner 5.2%) — sparser.

**V-T6 mesh (Q: independent polygons or shared-bund network?) → SUPPORTED, strongly.** Both villages are exact planar partitions: overlap 0%, union/sum-of-areas = 1.0000; plots with ≥1 shared-edge neighbour 99.8% / 100%; mean neighbours 4.5 / 5.5; mean shared-perimeter fraction 0.864 / 0.971. Malatavadi is nearly all shared edges (97%) → independent per-plot moves would tear the mesh.

**V-T5 (does boundaries.tif sit on real bunds?) → village-dependent.** Vadnerbhairav: yes, red edges trace bunds precisely on open land. Malatavadi: partial — sparse/missing under canopy, vegetation, buildings; many true bunds undetected.

**Aligner = FFT cross-correlation chamfer** (rasterise official boundary ring → cross-correlate against gaussian-smoothed boundaries.tif edges → peak = shift; ±35m search; mercator→ground via cos(lat)). Per-plot signals captured: edge-support (peak/edge-px) and prominence.
- Validation vs truths: **Vadnerbhairav median residual 3.8 m** (5/6 good; worst 1476 at 9.9m). **Malatavadi median residual 28 m** (only 1966 good at 3m; 1177 & 1763 wander 28–36m).
- Full population: drift magnitude inflated — Vadner median 27.4m, Mala 33.1m vs true ~12–15m → **wrong-edge locking** (single ring locks onto neighbour/road edges, worse in dense parcels and with the ±35m search).
- Coherence (directional resultant R, 0=random→1=aligned): all 0.25 (Vadner) / 0.06 (Mala); high-support top-25% 0.41 / 0.11. High-support Vadner median shift (−4.5,+11.2) ≈ truth (−4.4,+11.4) → coherent warp is real but only bulk-recoverable.
- Overlays confirm: Vadner estimate (yellow) snaps to truth field; Mala fails exactly where boundaries.tif is blank.

**New insights:**
- INS-10: **The cadastre is a topological mesh, not a polygon soup** (WH6). Joint solve is the structural fix for wrong-edge locking and preserves validity (no gaps/overlaps) for free → helps accuracy, restraint, and generalisation at once. `[turn 4]`
- INS-11: **Coherent-in-aggregate, noisy-per-plot.** Trust the regional shift (bulk median ≈ truth); distrust raw per-plot shifts. Build correction as regional prior → mesh propagation → local refine only on high-support plots. `[turn 4]`
- INS-12: **Edge-support is necessary but not sufficient for confidence.** Mala 1177 had support 0.22 yet was 28m wrong (confident-wrong lock); prominence was high too. Only **neighbour-agreement** (residual to the robust regional/mesh field) catches these → it's the decisive confidence signal for AUC. `[turn 4]`
- INS-13: **The two villages are a built-in generalisation test of WH2.** Vadner = boundaries.tif sufficient; Mala = must fuse image-gradient edges. A Platinum method auto-detects edge density and switches/blends. `[turn 4]`
- INS-14: **Magnitude is over-estimated ~2×** by the ±35m search → tighten to ~±18–20m (drift-informed) to cut wrong locks. `[turn 4]`

**New decisions:**
- D4: Tighten alignment search radius to ~±18–20m (drift-informed, per-village from observed spread), not ±35m. Cut wrong-edge locking.
- D5: Gate trust by edge-support; only let per-plot image refinement move high-support plots. Low-support → regional/mesh value + low confidence or flag.
- D6: Make the **shared-bund mesh the primary structure** of the solver (WH6). Regional shift = prior; mesh = propagation; local image = refinement on strong-support edges.
- D7: Confidence = blend of edge-support × neighbour-agreement (residual to regional/mesh field) × area-ratio sanity × peak prominence. Neighbour-agreement is the anti-overconfidence term.

**Open questions added:**
- Q6: Best joint-solve formulation? Options: snap shared vertices to nearest strong bund pixel with a smoothness/topology regulariser; or fit a smooth warp (TPS/low-order poly) to high-support plots then apply to all; or graph/least-squares on the vertex network. Prototype simplest first.
- Q7: For Malatavadi, what image-gradient edge detector fills boundaries.tif gaps without adding noise (e.g. Sobel/Canny on imagery, or structure tensor), and how to fuse with the learned mask?
- Q8: How to set per-village parameters automatically (search radius, support threshold) from observed stats → Platinum.

### 2026-06-18 · coherence refinements (turn 5)

**Annotated coherence figure produced** (`coherence_quiver.py` → `quiver_highsupport_annotated.png`). Per-village captions: Vb R(all)=0.25, R(top25%)=0.41, median vec (−4.5,+11.2) |12.1|m, per-plot median |drift|=23.4m. Mv R(all)=0.06, R(top25%)=0.11, median vec (+3.4,+4.6) |5.7|m, per-plot median |drift|=28.4m.

- INS-15: **Per-edge shared-bund consistency is the right confidence signal AND the mesh objective (one quantity, two jobs).** Each interior bund is shared by exactly 2 plots → independent corrections give it 2 predicted positions; their disagreement flags wrong-edge locks (e.g. Mv 1177 jumps 28m, neighbours say stay → caught, even though its edge support 0.22 looked fine). The joint mesh solve *minimises* this disagreement to align; we then *read* the residual as confidence. Sharper than per-plot centroid agreement (D7 upgraded to per-edge). `[turn 5, Mayank's idea]`
- INS-16: **Two drift statistics, don't conflate.** per-plot median |drift| (23/28m) is noise-inflated; |median vector| (12/5.7m) is the coherent component. Because noise cancels under the vector median, Mv's *coherent* drift (5.7m) is **smaller** than Vb's (12.1m), not larger — Mv only *looks* more drifted because it's noisier. True drift from truths is comparable (~12–15m both). `[turn 5]`
- WH3 update: coherence is scale- AND village-dependent. **Mv's low R is ambiguous** — cannot yet separate "Mv true drift is incoherent" from "Mv drift unmeasurable because boundaries.tif is sparse." 3 truths can't settle it; the image-gradient fusion (WH2 fix) is what would let us test it. WH3 stays OPEN for Mv.
- D7 (upgraded): confidence = per-edge shared-bund agreement (primary, = mesh residual) × edge-support × area-ratio sanity × peak prominence. Edge-support alone is necessary-not-sufficient (Mv 1177).
- "top 25% support" was a **diagnostic lens** to test if coherence survives when noise is removed — not a production filter. In the solver the mesh propagates high→low support instead of discarding 75% of plots.

### 2026-06-18 · cheap-wins probe — ablation (turn 6) [`probe_fusion.py`]

Three conditions per village (sample ~900 + truths). Truth resid = median |est − true| shift on the example truths (accuracy); R = directional coherence; per-plot |drift| = noise-inflated magnitude reference.

| Village | Condition | truth resid | R | median vec | per-plot \|drift\| |
|---------|-----------|-----------:|----:|----------:|-----------------:|
| Vb | A boundaries @35m | 3.8 m | 0.25 | 9.0 m | 27.3 m |
| Vb | B boundaries @18m | **2.3 m** | 0.26 | 7.1 m | 16.8 m |
| Vb | C fused @18m | 3.7 m | 0.26 | 7.1 m | 16.7 m |
| Mv | A boundaries @35m | 28.0 m | 0.06 | 4.1 m | 32.9 m |
| Mv | B boundaries @18m | **5.8 m** | 0.04 | 1.6 m | 17.4 m |
| Mv | C fused @18m | 18.3 m | 0.13 | 3.3 m | 16.2 m |

**Verdict.** Tightening the search is the dominant cheap win (Vb 3.8→2.3, Mv 28→5.8; magnitude inflation ~halved in both). **Naive Canny fusion is net-negative** in both villages — the overlay (`probe_fused_edges_Mv.png`) shows cyan Canny edges tracing tree canopy, vegetation texture and buildings, not bunds, giving the matcher more wrong things to lock onto.

- INS-17: **The wrong-edge-locking disease was the over-wide search, not sparse edges.** True drift ≤ ~19m, wrong locks land ~28m+ away → cleanly separable → cap the search just above the true-drift ceiling. Trivial fix, large effect, kills the need for fusion. Fits BhuMe "boring tech where it works." `[turn 6]`
- INS-18: **Mv = coverage problem, not edge-detector problem.** With tight search the 3 truths align (5.8m) but population R stays ~0.04 → we can fix plots that have a real bund within reach; the no-signal majority needs the **mesh to propagate** from the alignable minority + **support-gating to flag** the rest. More edge sources only add noise. `[turn 6]`
- D4 ✅ CONFIRMED & PROMOTED: search radius ≈ **20–22 m** (just above observed true-drift ceiling ~19m, below wrong-lock floor ~28m). Single biggest accuracy lever. Set per-village from the drift spread for Platinum.
- D8: **Drop image-gradient fusion** (naive Canny). Revisit only with a far more selective bund detector (e.g. Hough/линear-only, gated to where boundaries.tif is locally blank) — but the cheaper path is the mesh (D6) + gating (D5), so fusion is parked.

**Fork resolved.** Take the trivial cheap win (tight search), reject fusion, proceed to the mesh solve (D6) as the spine for propagation + per-edge confidence (D7, INS-15). The tight-search boundaries-only aligner is the per-plot input the mesh consumes.

**Open (carry forward):** Q6 mesh formulation (prototype simplest first); WH3 for Mv still unresolved (alignable minority vs incoherent/no-signal majority — the mesh propagation is the test); Q8 auto-set radius/threshold per village.

### 2026-06-18 · mesh prototype v1 — smooth-warp propagation (turn 7) [`mesh_prototype.py`]

Pipeline: tight-search align (20m) → robust degree-2 polynomial displacement field on high-support anchors (iterative trim) → vertex-level warp to all plots (topology preserved) → confidence = 0.5·support + 0.5·exp(−resid_to_field/12) → flag area-tails + bottom-10% conf → write predictions.geojson → score vs truths.

**Scorecards (self-scored on the public truths — directional):**
| Village | IoU official → pred | improvement | improved | accurate(≥.5) | Spearman(conf,IoU) | flagged |
|---------|--------------------:|-----------:|---------:|--------------:|-------------------:|--------:|
| Vb | 0.612 → **0.815** | +0.135 | 100% | 100% | 0.54 | 437 |
| Mv | 0.510 → **0.594** | +0.085 | 100% | 67% | 0.50 | 442 |

Bronze (valid predictions written + scored) ✅. Silver-shaped on the sample (both improve, all truths improved) ✅. AUC undefined on Vb (all hits) — expected at n=6.

**Key findings:**
- INS-19: **WH3 resolved for Mv → coherent, not incoherent.** Smooth warp fits Mv (RMS 17.9m) ≈ Vb (15.2m), both with rotational field structure (`warpfield.png`). Mv's low raw-R was a no-signal-coverage artifact. Propagation is viable for Mv. `[turn 7]`
- INS-20: **Drift decomposes cleanly:** smooth regional warp (5–30m across the sheet, the georeferencing distortion) + ~15–18m per-plot local residual. Field handles the regional part for everyone; local part needs per-plot signal. `[turn 7]`
- INS-21: **Pure propagation over-smooths (WH5 confirmed in practice).** On high-support truths the field predicts 8.6m (Vb)/9.7m (Mv) but their own raw shifts were 2.3m/5.8m. Applying the field to everyone sacrifices good plots to rescue bad ones. → the field is the right REGIONAL layer and FALLBACK, not the primary estimate. `[turn 7]`

**Decisions:**
- D9 (next build): **HYBRID correction** = support-gated blend of (raw per-plot shift) and (smooth field). High support → raw local; low support → field; mid → weighted. Field stays the safety net for the no-signal majority (esp. Mv). Expected: Vb truth IoU >0.85, lower centroid err, Mv majority gets sensible regional correction.
- D10: degree-2 poly is the right regional layer; don't chase a more flexible global field (RBF/TPS) — the local residual is better handled by per-plot signal / the full mesh snap (WH6) than by a wigglier global fit. Park RBF.
- D11: confidence weakly ranks already (Spearman 0.54); for AUC, sharpen with support × agreement-with-field, then add per-edge/neighbour agreement (INS-15) to catch confident-wrong locks. Need truths with both hits and misses to measure AUC — the hybrid will create that spread.

**Artifacts:** `mesh_prototype.py`, `predictions_VADNERBHAIRAV.geojson`, `predictions_MALATAVADI.geojson`, `warpfield.png`.

### 2026-06-18 · per-truth diagnosis + official-grader confirmation (turn 8) [`diagnose_truths.py`]

Official Test-page scores **match our local score.py exactly** (Vb 0.815, Mv 0.594) → our scoring mirrors the grader. Per-truth IoU (official / field-now / raw-own-shift / support):

| plot | off | field | raw | sup | winner |
|------|----:|------:|----:|----:|:--|
| Vb 1145 | .495 | .815 | **.949** | .53 | raw |
| Vb 1403 | .693 | **.892** | .871 | .37 | field |
| Vb 1476 | .556 | .690 | **.789** | .38 | raw (shape-limited) |
| Vb 1710 | .612 | .637 | **.935** | .50 | raw |
| Vb 2647 | .414 | .536 | **.818** | .28 | raw |
| Vb 622 | .824 | .857 | **.983** | .22 | raw |
| Mv 1177 | .675 | **.680** | .419 | .13 | field (raw locks wrong!) |
| Mv 1763 | .106 | .206 | **.384** | .04 | raw (still a miss — thin plot) |
| Mv 1966 | .510 | .594 | **.780** | .20 | raw |

**Projected hybrid median IoU: Vb 0.584→~0.91, Mv 0.510→~0.68.**

- INS-22: **Hybrid must be BIDIRECTIONAL.** High support → raw (refines, +0.1–0.3 IoU). Low support → field (Mv 1177: raw locks wrong at .419 < official .675; field holds .680). The field is a veto/safety-net for bad raw locks, not just propagation. `[turn 8]`
- INS-23: **Three plot classes, three treatments.** (a) clean fields w/ support → raw translation → 0.9+; (b) low-support → regional field fallback → honest moderate IoU; (c) thin/no-signal (Mv 1763, sup .04, thin strip → IoU brutal) → flag or low confidence, don't correct confidently. `[turn 8]`
- INS-24: **Calibration falls out of support.** Support is highest where raw wins (hits) and lowest (.04) on the one genuine miss (1763) → confidence built on support ranks hits above the miss → good AUC for free. Earlier confident-wrong worry (1177) is resolved by the bidirectional rule (field for low support). `[turn 8]`
- INS-25: **Translation has a shape ceiling.** Vb 1476 (L-shape) caps at .789 — translation can't fix rotation/shape. Later refinement: small rotation search or full mesh vertex-snap. Not urgent (most plots already 0.8–0.95). `[turn 8]`

**D9 (refined) — the hybrid to build next:** per-plot corrected shift = blend(raw, field), weight on raw = f(support AND agreement-with-field). High support + raw≈field → trust raw. Low support OR raw far from field → field dominates (catches wrong locks). Confidence = same blend quality (support × field-agreement). Flag thin/no-signal plots (very low support, e.g. <~0.08, or extreme aspect ratio). Expected: Vb ~0.91, Mv ~0.68, plus a clean hit/miss confidence spread for AUC.

**Artifacts:** `diagnose_truths.py`, `augmented_overlay_VADNERBHAIRAV.png`, `augmented_overlay_MALATAVADI.png`.

### 2026-06-18 · bidirectional hybrid built + scored (turn 9) [`hybrid.py`]

Pipeline: tight-search raw shift (+support, +prominence) → robust degree-2 field on anchors → per-plot `shift = field + w·(raw−field)`, w = support ramp [0.12→0.22] → confidence = 0.1+0.8·(0.7·support_n + 0.3·prom_n) → flag area-tail / support<0.06 / thin-strip → write predictions + score.

**Scorecards (public truths — directional):**
| Village | IoU off → hybrid | improvement | centroid err | accurate | flagged |
|---------|-----------------:|-----------:|-------------:|---------:|--------:|
| Vb | 0.612 → **0.936** | +0.323 | 10.5→**2.2 m** | 100% | 400 (16%) |
| Mv (corrected) | 0.510 → **0.745** | +0.235 | 9.7→**4.5 m** | 100% | 880 (35%) |

Per-plot behaviour matched the turn-8 prediction exactly: Vb all w=1 (own raw shift); Mv 1966 w=0.75→0.745; Mv 1177 w=0.09 held on field at 0.667 (safety net beat its wrong raw lock 0.419); Mv 1763 (thin, support 0.04) flagged. vs prior smooth-field submission (Vb 0.815, Mv 0.594) this is a clear win.

- D9 ✅ IMPLEMENTED. Bronze ✅, Silver ✅✅ (strong), accuracy near Gold-level (centroid 2–4 m).
- INS-26: **Hybrid behaved as diagnosed** — raw where support strong, field where weak, flag where no signal. The field genuinely vetoes wrong locks (1177). `[turn 9]`
- **OPEN — calibration unmeasurable.** AUC=— on both (Vb all hits; Mv 2 corrected, both hits). Spearman(conf,IoU)=0.03 on Vb (only hits, so uninformative). Confidence is designed to rank but UNPROVEN on the sample. Gold not demonstrated.
- Open knobs: (a) raw-trust ramp 0.12→0.22 tuned to 9 pts → needs robust/auto basis; (b) translation shape-ceiling ~0.79 (1476) → rotation search / mesh vertex-snap; (c) Mv no-signal flag rate 35% → flag-vs-field-fallback trades coverage against restraint-safety; (d) tiny 1177 regression (−0.008) from residual raw weight.

**Next (toward Gold): truth-free calibration harness.** Can't measure AUC on 9 truths. Build a large-sample proxy: take high-support plots, treat their raw shift as pseudo-truth, score field-only / hybrid predictions against it, and test whether confidence ranks fix-quality (AUC) across thousands of plots. This is the eval harness that lets us actually tune confidence instead of guessing. Then a rotation-aware raw match for the shape-limited plots.

**Artifacts:** `hybrid.py`, `predictions_VADNERBHAIRAV.geojson` (updated), `predictions_MALATAVADI.geojson` (updated), `hybrid_overlay_VADNERBHAIRAV.png`, `hybrid_overlay_MALATAVADI.png`.

### 2026-06-18 · restraint via support-gain (turn 10) [`hybrid_restraint.py`]

Added a support-gain read: s0 = support at official, s1 = support at best shift, gain = s1−s0. Decision: STAY if s0≥0.20 and gain<0.05 (already on edges → don't move); FLAG if area/thin/no-signal (max(s0,s1)<0.06); else MOVE via hybrid, with raw vetoed (w→0, field-only) when it disagrees with the regional field by >22 m.

**Restraint validated by simulation** (feed each truth's CORRECT geometry as a pseudo-control; SAFE = STAY/FLAG or applied move ≤5 m):
- Vb: 6/6 SAFE (2 STAY, 4 move ≤3.5 m). The regional field would previously have shoved these controls; now protected.
- Mv: 2/3 SAFE (1966 STAY, 1763 move 3.6 m). 1177 UNSAFE (17 m) — its correct boundary has ~0 edge support and a spurious match sits 17 m away, so no edge method can recognize it as correct.

Accuracy/coverage unchanged (Vb 0.936, Mv corrected 0.745, same flag counts) → restraint added for free. Confidence now gain-aware (Vb spread 0.72–0.95).

- INS-27: **Support-gain handles restraint where signal exists, and is one quantity serving two axes** (restraint + a better, IoU-improvement-aligned confidence than raw support). Validated on Vb controls. `[turn 10]`
- INS-28: **No-signal-control limit.** A control with no edge support at its correct position and a spurious match nearby (Mv 1177) cannot be protected by edge support alone → documented edge-based limit; the **full mesh** (neighbours' shared bunds disagree with the bad move) is the principled fix. Loops back to WH6. `[turn 10]`
- INS-29: **Restraint simulation** (corrected geometries as synthetic controls) is the honest truth-free way to report restraint without hidden controls — a method-review-friendly eval. `[turn 10]`

**Scored-axis status:** accuracy ✓ (hybrid), restraint ✓ (support-gain STAY, validated; 1 no-signal limit), calibration — mechanism in place (support+gain), still unmeasurable on 9 truths → next: truth-free calibration harness.

**Artifacts:** `hybrid_restraint.py`, `predictions_VADNERBHAIRAV.geojson` (updated), `predictions_MALATAVADI.geojson` (updated).

### 2026-06-18 · calibration harness — measures AUC, refutes support=calibration (turn 11) [`calibration_harness.py`]

Truth-free harness: take well-aligned plots (s1≥0.12) as pseudo-truth, displace by a known shift (3–18 m, within search), re-align, label hit = IoU(recovered, pseudo-truth)≥0.5, compute AUC(confidence, hit) on ~1000/~550 plots. Also a reliability diagram + real-truth cross-check.

**Result: our support-based confidence is NOT calibrated.** Vb AUC **0.51** (chance; recovery flat ~0.84–0.95 across all confidence). Mv AUC **0.43** (anti-calibrated; recovery DROPS 0.81→0.60 as confidence rises). Real-truth cross-check consistent (Vb Spearman support↔IoU = −0.03; Mv n=3 uninformative).

- **INS-24 REFUTED.** "Calibration falls out of support" was wrong — it was inferred from one no-signal miss (1763). Among *corrected* plots, support does NOT rank accuracy: a wrong-lock lands on edges (a neighbour's) too, so support measures "on an edge" not "on the RIGHT edge". In dense Mv, high-support matches are disproportionately confident wrong-locks → anti-calibration.
- INS-30: **Calibration is now MEASURED, not assumed.** The harness gives a movable AUC (0.51/0.43) the public truths can't. It's the eval loop for confidence design. Proxy caveat: measures recovery of a known shift, not match to hidden truth — tuning tool, not grade. `[turn 11]`
- INS-31: **Confidence must be built from AGREEMENT, not support.** Discriminators a wrong-lock fails but a correct shift passes: residual-to-regional-field (small=trust), peak uniqueness (one clear match vs many), shift magnitude (large=risky), and ultimately neighbour/shared-bund agreement (INS-15). Support → demote to a gate. `[turn 11]`

**Also this turn:** explained calibration ρ/— (no hit/miss spread on 9 truths, not flat confidence); explained restraint (= specificity / inverse false-shift-rate on controls; product value = "do no harm" enabling automation of a trust layer). Created the score log (`SCORE_LOG.md`) — versioned attempts A1–A4 + geojson `_a<N>` archiving.

**Next:** rebuild confidence as agreement-driven (field-residual + peak-uniqueness + shift-magnitude, support as gate), re-run harness, push AUC 0.5 → >0.7. Then it earns the calibration the grader weights most.

**Artifacts:** `calibration_harness.py`, `calibration_reliability.png`, `SCORE_LOG.md`.

### 2026-06-18 · agreement-confidence wins + area feature + confusion matrix (turn 12) [`confidence_experiment.py`, `hybrid_v2.py`]

**villages.json new fields:** `n_area_mismatch_gt10pct` Vb 1461 (59%) / Mv 1448 (58%) — official count of the area-problem risk class; a records-only confidence feature (large mismatch caps achievable IoU). `n_multi_survey` 10%/8% — composite plots, harder to align. `bucket` confirms village types for per-village auto-params. (Real Mv slug = `12429_malatavadi_chandgad_kolhapur`.)

**Confidence experiment (harness recovery AUC, the decisive measurement):**
| signal | Vb AUC | Mv AUC |
|--------|-------:|-------:|
| support (old) | 0.55 | 0.40 |
| prominence | 0.56 | 0.61 |
| **field-agree** | **0.93** | **0.93** |
| neigh-agree (leak-free) | 0.91 | 0.85 |

- INS-32: **Agreement is the confidence signal, decisively.** `exp(-|raw−field|)` ranks fix quality at AUC ~0.93 vs support's ~0.5. neigh-agree (k-NN, self-excluded) confirms it's not leakage. Support → gate only. `[turn 12]`
- A5 (`hybrid_v2.py`): conf = exp(-|raw−field|/12) × area_match × support_gate. Accuracy/restraint/decisions identical to A4; official Vb ρ 0.03→**0.66**, harness AUC ~0.5→**0.93**. Mv official still — (no miss). **Calibration is now the strong axis, not the weak one.**
- INS-33: **Confusion matrix as a tracked metric.** Decision (move/leave) vs truth (drifted/control), using truths as drifted + truth-geoms as synthetic controls: Vb 6/0/0/6 (recall 1.0, restraint 1.0), Mv 2/1/1/2 (0.67/0.67), Combined 8/1/1/8 (0.89/0.89). The lone FN (1763 thin) and FP (1177 no-signal control) are the same mesh-level limit. Track per attempt via `confusion_matrix.png` + recall/restraint bars + reliability/AUC figures. `[turn 12]`

**Scored-axis status:** accuracy ✓, restraint ✓ (validated, 1 mesh limit), **calibration ✓ (AUC ~0.93 on harness, ρ 0.66 official).** Remaining polish: rotation for shape-limited plots (1476), full mesh for the no-signal-control limit (1177), per-village auto-params for Platinum.

**Artifacts:** `confidence_experiment.py`, `hybrid_v2.py`, `confidence_auc.png`, `confusion_matrix.png`, `villages.json`, `predictions_*_a5.geojson`.

### 2026-06-18 · full mesh solve explored — REJECTED as drop-in (turn 13) [`mesh_solve.py`]

Built the mesh graph (snap vertices→shared nodes, plot rings, edges) + solve: data target = support-weighted avg of adjacent plot shifts, minimise Σ W|u−t|² + kΣ|uᵢ−uⱼ|² → (W+kL)u=Wt. Mesh stats: Mv well-connected (2.51 plots/node, 0.92 shared), Vb poorly (1.58, 0.43 → many T-junctions / non-coincident vertices).

**Result: underperforms A5 on every axis but one.** Truth IoU: Vb best 0.855 vs A5 0.936; Mv best 0.510 vs A5 0.745. Accuracy *rises* as rigidity k falls (Laplacian dilutes high-support plots), but low k folds → topology OVERLAPS appear (mesh 0.01–0.06 vs official 0.000). 2647 diluted 0.82→0.53.

- INS-34 / **WH6 REFUTED as a drop-in.** Earlier claim "neighbours cleanly place the centre and hold controls" was wrong: a plot's neighbours' own shifts do NOT reconstruct its exact position under discontinuous local drift. The mesh moved 1177 **0.67→0.25** (worse, not held). The full mesh trades the hybrid's per-plot accuracy for coupling that either over-smooths or folds. `[turn 13]`
- INS-35: **The one real win is no-signal placement.** 1763 (sliver, s1=0.04) went 0.11→**0.51** (clears 0.5), placed by neighbours. → The salvageable design is NOT a mesh replacement but a **targeted neighbour-fill for the flagged no-signal minority only**, leaving every hybrid fix untouched. `[turn 13]`

**Decision: A5 (`hybrid_v2.py`) remains the submission.** Mesh is shelved as a drop-in; the narrow no-signal-fill is the only piece worth a v2.

**Artifacts:** `mesh_solve.py` (experimental, rejected).

### 2026-06-18 · targeted neighbour-fill built — REJECTED (turn 14) [`neighbour_fill.py`]

Salvage attempt: freeze A5 corrected plots as anchors, harmonically place ONLY flagged plots' free corners from corrected neighbours (Laplace solve, L_ff x=−L_fa x_a). Corrected plots provably untouched (all truths frozen, verified).

**Result: not worth bolting on.**
- The one target underdelivers: 1763 (flagged Mv truth) 0.11→**0.20** only (full mesh got 0.51; freezing anchors gives a thin sliver too few neighbours to place well).
- **Restraint-dangerous:** fill moves flagged plots a median **13.9 m** (Vb, p90 49 m) / 5.9 m (Mv) by the regional drift. A flagged plot may be a control; moving 339 Vb plots ~14 m blind is exactly the false-shift restraint penalizes. Flagging (leave at official) is strictly safer.
- Doesn't fix topology (block overlap ~unchanged).
- INS-36: **No-signal placement is fundamentally unsafe.** We can't tell a drifted no-signal plot from a control, so ANY placement (field, full mesh, or neighbour-fill) risks controls. Flagging is the only restraint-safe action. The mesh's 1763 "win" was an accuracy gain bought with restraint risk we don't want. `[turn 14]`
- INS-37: **A5 has ~4–7% block topology overlap** (per-plot translation drifts shared bunds apart). Harmless to scored axes (all per-plot) but a product "valid partition" wart. The only clean fix is a joint mesh, already shown too lossy → documented tradeoff. `[turn 14]`

**Decision: ship A5 (`hybrid_v2.py`). Both mesh directions (full + targeted) measured and rejected. A5 is the final method.**

**Artifacts:** `neighbour_fill.py` (experimental, rejected).

### 2026-06-20 · per-village auto-tuning for Platinum — TESTED, NOT ADOPTED (turn 15) [`autotune.py`, was `hybrid_v3.py`]

The one honest gap in the generalization claim: a handful of thresholds are global constants fit to 2 villages. Platinum move = derive them per village from internal statistics (never truths). Built A6 with method logic frozen: *quantile route* sets support thresholds from each village's support distribution; *drift-scale route* sets CONF_SCALE_M / MAX_RESID from each village's confident field-residuals. SEARCH_M, ANCHOR_Q, GAIN_MIN, AREA_* stay fixed (principled). Floors/caps + <20-plot fallback. `FORCE_PARAMS` hook for the transfer test.

**Result: net wash on the two public villages.**
- Derived params differ sensibly: Vb S_GOOD=0.264 / CONF_SCALE=13 (open, high-signal); Mv S_GOOD=0.165 / CONF_SCALE=17.9 (dense, wider residual spread). Adaptation moves the right way.
- Self-derived: Vb 0.931 (A5 0.936), ρ0.54 on 6 truths; Mv **0.783** (A5 0.745). Both flag more (stricter derived gate). Restraint unchanged (1177 same limit).
- **Cross-transfer is the decider:** Mv with Vb's params → **0.680** (vs self 0.783) proves per-village adaptation genuinely MATTERS; Vb with Mv's params ≈ A5 (its own derived gate over-flags it).
- INS-38: **Per-village adaptation is real but our derivation is a wash here.** It lifts the dense village and the transfer test proves the effect is not noise, but it slightly over-flags the open village, so it does not net-beat fixed constants on these two. The Vb ρ dip is 6-truth noise (harness AUC ~unchanged: agreement ranker is near scale-invariant). `[turn 15]`
- INS-39: **Decline to tune the derivation to the public villages.** The only way to "see" the over-flagging is the public results; tuning to them is the overfitting trap the contract punishes. Keeping the simpler version and reporting the wash is the disciplined call. `[turn 15]`

**Decision: keep A5 (now `solve.py`) as the shipped method.** A6 retained in `experiments/autotune.py` as measured evidence. The method-review value is the reasoning (built it, proved adaptation matters via transfer, found it a wash, chose simplicity), not a tier bump. A genuine third village would be needed to revisit.

**Rename note:** shipped method `hybrid_v2.py` → `solve.py`; auto-tuning experiment `hybrid_v3.py` → `autotune.py`. Graded outputs now write to `data/<slug>/predictions.geojson` (contract path) via folder auto-discovery.

**Artifacts:** `autotune.py` (experimental, not adopted).
