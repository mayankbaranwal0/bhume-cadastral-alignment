# Cadastral boundary alignment method

## The task as a trust decision

BhuMe is building a verification layer for land records, a way to know whether an official boundary can be trusted or needs correcting. So the goal is not to move every plot until it looks better. Per plot it is to decide whether the official boundary can be confidently nudged onto the real field in the imagery, move it where the evidence supports that, leave it alone where it is already right, and say honestly when there is no signal to act on. The three scored axes follow directly: how accurate the corrections are, how well the confidence is calibrated (weighted highest), and how restrained the method is about moving plots that were already correct.

## What the data forced

Two facts shaped the approach. The drift is structured, a coherent regional warp of about 12 to 15 m (a georeferencing distortion) plus a per-plot local residual of around 15 m, not random noise. And both villages are near-exact planar partitions: most of each plot's boundary is a bund shared with a neighbour, so the cadastre is one connected fabric rather than 2,500 independent shapes. The supplied edge mask traces real bunds well in open agrarian Vadnerbhairav and sparsely under the canopy and settlement of Malatavadi.

## The method

Each plot's boundary ring is matched against the smoothed edge mask by FFT cross-correlation inside a tight plus/minus 20 m window. The tight window is the single biggest accuracy lever; a wider search locks onto the wrong neighbouring bund. The match yields a raw shift and an edge-support score. A robust degree-2 polynomial displacement field is then fit to the high-support plots, capturing the regional warp.

The correction is a bidirectional hybrid: each plot moves by the field plus a support-weighted fraction of its own raw shift. Where a plot has strong support it uses its own precise shift; where it is weak it falls back to the field, which protects it from locking onto a wrong edge. A plot already sitting on edges with little to gain is left in place. A plot with a large drawn-versus-recorded area mismatch, an extreme sliver shape, or no detectable edge is flagged rather than corrected, an honest "no confident fix."

Confidence took the most care. Edge support turns out to be the wrong signal, because a wrong-lock lands on edges too. The signal that works is agreement: how closely a plot's chosen shift agrees with the regional consensus. Confidence is therefore `exp(-|raw - field|)`, gated by support and tempered by the area mismatch, with support demoted from ranker to gate.

## Results (public example truths, directional only)

| Village | corrected / flagged | median IoU | official | improvement | accurate @ .5 | calibration |
|---------|--------------------:|-----------:|---------:|------------:|--------------:|-------------|
| Vadnerbhairav | 6 / 0 | 0.936 | 0.612 | +0.323 (100%) | 100% | rank corr 0.66 |
| Malatavadi | 2 / 1 | 0.745 | 0.510 | +0.235 (50%) | 100% | n/a on sample |

Centroid error falls to 2 to 4 m. Across the full villages the method corrects 2,057 of 2,457 plots in Vadnerbhairav and 1,628 of 2,508 in Malatavadi, flagging the rest.

## How each axis was validated

Restraint has no control plots in the public truths, so I simulated them by feeding each truth's correct geometry back through the pipeline as a synthetic control. The support-gain rule leaves all six Vadnerbhairav controls in place and two of three in Malatavadi; the lone failure is a plot with no edge signal even at its correct position, an inherent limit of any edge-based method.

Calibration cannot produce an AUC on nine truths, since there is no hit-and-miss spread to rank. So I built a truth-free harness: displace well-aligned plots by known shifts, re-align, and measure whether confidence ranks recovery across about a thousand plots. This is what revealed that support-based confidence was no better than chance (AUC 0.51, and 0.43 in Malatavadi, anti-calibrated), and that agreement-based confidence ranks at 0.93 in both villages. On the grader the same change lifted the visible rank correlation from 0.03 to 0.66.

Framed as a single decision, "does this plot need moving," across the drifted truths and their geometries reused as controls, the method scores recall 1.0 and restraint 1.0 in Vadnerbhairav, 0.67 and 0.67 in Malatavadi, and 0.89 and 0.89 combined. The one false negative and one false positive are the same no-signal plots.

## What I tried and rejected

I tested two mesh approaches against the harness and truths and rejected both. A full joint mesh solve underperformed the hybrid (0.86 and 0.51 versus 0.94 and 0.75) because the coupling dilutes the plots that have good signal and folds where they do not, even introducing small overlaps. A targeted fill that placed only the flagged plots from their corrected neighbours helped its target plot only marginally (0.11 to 0.20) while moving no-signal plots a median of 14 m blind, which is exactly the false shift restraint penalizes. The honest conclusion is that no-signal plots cannot be safely placed, because nothing distinguishes a drifted blank plot from an already-correct one, so flagging is the right call and the method keeps it.

I also tested per-village auto-tuning (deriving the support thresholds from each village's support distribution and the confidence and plausibility scales from its own drift residuals, holding all method logic frozen). The derived values differed in the right direction (the open village demanded more support to trust an edge; the dense one tolerated a wider residual spread), and a cross-transfer test confirmed adaptation is real: forcing one village's parameters onto the other cost the denser village about 0.10 IoU. But on the two public villages the derivation was a net wash, it lifted the denser village (0.745 to 0.783) while slightly over-flagging the open one, so I kept the simpler fixed-constant method and recorded the experiment rather than ship complexity that did not earn itself.

## Known limits

Translation cannot repair shape or rotation mismatch, so a few irregular plots cap near 0.79. The per-plot correction lets shared bunds drift apart by a couple of metres, leaving roughly 4 to 7 percent local overlap, harmless to the per-plot scores but a wart on a partition map; the only clean fix is a joint mesh, which was measured to cost more accuracy than it returns. The shipped method uses fixed global thresholds (the tight 20 m search, and fixed support and plausibility cutoffs), chosen to be robust across both villages rather than tuned to either. I built and tested a per-village auto-tuning variant that derives those thresholds from each village's own statistics (see below); it adapted sensibly but was a net wash on the two public villages, so the simpler fixed-constant version ships. The fit-to-data constants are therefore global, not per-village, which is the honest residual limit on the generalization claim.

## Files

`solve.py` (formerly `hybrid_v2.py`) is the method end to end. `calibration_harness.py` and `confidence_experiment.py` measure and tune confidence; `autotune.py` (formerly `hybrid_v3.py`) is the tested-but-not-adopted per-village auto-tuning variant; the restraint simulation and confusion matrix are produced alongside. The shipped predictions are written to `data/<village_slug>/predictions.geojson`.
