# BhuMe Boundary Take-Home: Cadastral Alignment with Calibrated Confidence

For each plot, this repo estimates its true on-the-ground boundary plus a calibrated
confidence, and flags the ones it can't place.

**Start with [`solution/SOLUTION.md`](solution/SOLUTION.md)** — the method, how to run
it, and results. The original problem statement is in
[`docs/README.md`](docs/README.md). The rest of this page maps the repo.

> **Note — village shorthand used throughout the code, docs, figures and filenames:**
> **Vb = Vadnerbhairav** · **Mv = Malatavadi**.

## Run

Prereqs: install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then
build the environment from the lockfile:

    uv sync

That reads `pyproject.toml` / `uv.lock`, picks Python 3.12, and installs everything into a
local `.venv`. With uv you never activate the venv — prefix commands with `uv run`.

Generate the graded predictions for every village:

    uv run python solve.py

`solve.py` (at the repo root) auto-discovers each village folder under `data/` (any with an
`input.geojson`), writes that village's `data/<slug>/predictions.geojson`, and prints a
per-village scorecard. Villages shipping `example_truths.geojson` also get a self-score +
restraint read-out; hidden grading villages (no truths) skip those. Running it on the two
public villages (Vadnerbhairav 0.936, Malatavadi 0.745):

![solve.py terminal output — per-village scorecards and restraint sim](solution/artifacts/solve_py_a5_results.webp)

Optionally rebuild the trust-layer artifacts (they read the archived A5 predictions):

    uv run python -m solution.experiments.build_gallery      # -> solution/artifacts/gallery/
    uv run python -m solution.experiments.build_review_html  # -> solution/artifacts/review_*.html

## The idea, in two pictures

**The cadastre is one connected fabric of shared bunds — which is how a plot with no visible
edge can still be placed.** Neighbours that *do* have signal snap to the real bund; because
adjacent plots share corner nodes, moving those corners drags the invisible plot along. This
shared-bund insight is what the regional warp exploits. (We also built the *full* joint-mesh
solve from this idea and **measured it worse** — it dilutes well-aligned plots and risks moving
already-correct ones — so the shipped method keeps the insight via a smooth regional warp but
*flags* truly no-signal plots rather than guessing. See [`solution/SOLUTION.md`](solution/SOLUTION.md)
and the tracker.)

![A no-signal plot positioned by its signal-rich neighbours through shared corner nodes](solution/artifacts/figures/no_signal_plot_held_by_neighbours_mesh.svg)

**Why a regional warp and not per-plot shifts: the drift is coherent in aggregate but too noisy
to trust plot-by-plot.** Each line is one plot's raw image-matched shift (the top-25%-edge-support
plots), coloured by drift magnitude; `R` is directional coherence (0 = random, 1 = aligned).
Vadnerbhairav's bulk median shift (−4.5, +11.2 m) matches the true drift, yet `R` is only 0.41 —
so we fit a smooth warp to the reliable plots and refine locally only where edge support is
strong, instead of trusting any single noisy shift.

![Image-derived drift coherence — per-plot shifts, coherent in bulk but noisy per plot](solution/artifacts/figures/diagnostic/quiver_highsupport_annotated.png)

## Results at a glance

Full figure set + detailed read-outs in [`solution/SOLUTION.md`](solution/SOLUTION.md); the three that tell the story fastest:

**The fitted regional warp field** — the smooth degree-2 displacement the method removes (arrows = per-location correction, colour = drift in metres). Coherent and rotational in *both* villages, which is why a single global shift underfits.

![Fitted regional warp field, per village](solution/artifacts/figures/key/warpfield.png)

**Calibration — support fails, agreement wins.** Edge-support confidence is uncalibrated (flat in Vb, anti-calibrated in Mv; recovery AUC 0.51 / 0.43); agreement-with-the-regional-field ranks fix quality at **AUC 0.93** in both villages — the signal the shipped confidence uses.

![Confidence signal vs recovery AUC — agreement (field-agree) wins at 0.93](solution/artifacts/figures/key/confidence_auc.png)

![Reliability of support-based confidence — flat / anti-calibrated](solution/artifacts/figures/key/calibration_reliability.png)

## The submission

| What | Where |
|------|-------|
| **Method, run instructions, results** | [`solution/SOLUTION.md`](solution/SOLUTION.md) |
| The method, end to end | [`solve.py`](solve.py) (run: `uv run python solve.py`) |
| Graded outputs (one per village) | `data/<slug>/predictions.geojson` |
| Development scripts + rejected approaches | [`solution/experiments/`](solution/experiments/) |
| Figures (calibration, confusion matrix, overlays) | [`solution/artifacts/figures/`](solution/artifacts/figures/) |
| **Decision gallery** — 5 plots, before/after on imagery | [`solution/artifacts/gallery/`](solution/artifacts/gallery/) |
| **Interactive review map** — every parcel, by confidence | [`solution/artifacts/review_vadnerbhairav.html`](solution/artifacts/review_vadnerbhairav.html) · [`review_malatavadi.html`](solution/artifacts/review_malatavadi.html) |
| Archived prediction versions | [`solution/artifacts/predictions/`](solution/artifacts/predictions/) |

## See the corrections (the trust layer)

The product is the trust layer, not the geometry — so two artifacts make the decisions
legible, both built from the archived A5 predictions:

[![Decision gallery — five plots, five behaviours of the method](solution/artifacts/gallery/gallery.png)](solution/artifacts/gallery/gallery.png)

- **[`solution/artifacts/gallery/gallery.png`](solution/artifacts/gallery/gallery.png)** — five plots, each
  one behaviour of the method (a clean win, an area-mismatch held at low confidence, a
  shape ceiling, a wrong lock vetoed by the regional field, an honest no-signal flag),
  drawn before/after on the real imagery with the hidden truth as reference. This is the
  walk-through for the video. Regenerate: `uv run python -m solution.experiments.build_gallery`.
- **Interactive review map** — one self-contained HTML per village: every parcel coloured by
  calibrated confidence over satellite imagery, with an official-vs-corrected toggle and
  click-for-details. GitHub can't render HTML inline, so the previews below are screenshots —
  **open the live file in a browser** to pan, zoom and click parcels:

  | Vadnerbhairav | Malatavadi |
  |:--:|:--:|
  | [![Vadnerbhairav review map](solution/artifacts/review_vadnerbhairav.png)](solution/artifacts/review_vadnerbhairav.png) | [![Malatavadi review map](solution/artifacts/review_malatavadi.png)](solution/artifacts/review_malatavadi.png) |

  Live files: [`review_vadnerbhairav.html`](solution/artifacts/review_vadnerbhairav.html) ·
  [`review_malatavadi.html`](solution/artifacts/review_malatavadi.html). Open one — Windows:
  `start solution\artifacts\review_vadnerbhairav.html` (or double-click the file); macOS/Linux:
  `open …` / `xdg-open …`. Regenerate: `uv run python -m solution.experiments.build_review_html`.

These are deliberately a static gallery and self-contained HTML maps — no baked tile pyramid,
no deployed app. Same restraint as the method: thin artifacts you can open anywhere beat
infrastructure you have to host.

## Reasoning trail

How the approach was reached — the part the take-home actually grades.

| What | Where |
|------|-------|
| Decision & hypothesis tracker | [`solution/tracking/REASONING_DECISION_TRACKER.md`](solution/tracking/REASONING_DECISION_TRACKER.md) |
| Versioned attempts vs. scores | [`solution/tracking/SCORE_LOG.md`](solution/tracking/SCORE_LOG.md) |
| AI transcripts (web-chat share links) | [`transcripts/README.md`](transcripts/README.md) |

## The problem (starter kit, unchanged)

| What | Where |
|------|-------|
| Problem framing & kit overview | [`docs/README.md`](docs/README.md) |
| Submission contract & scoring | [`docs/CONTRACT.md`](docs/CONTRACT.md) |
| Kit plumbing (loaders, scoring, baseline) | [`bhume/`](bhume/) |

## Villages

- `34855_vadnerbhairav_chandavad_nashik` — Vadnerbhairav (**Vb**; open agrarian, Nashik)
- `12429_malatavadi_chandgad_kolhapur` — Malatavadi (**Mv**; mixed parcels, Kolhapur)
