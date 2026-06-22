"""Shared helpers for the experiment scripts.

These scripts are kept as measured evidence for the reasoning trail. Run them with, e.g.:

    uv run python -m solution.experiments.hybrid

Helpers:
- `discover_villages()` → {LABEL: bundle_path} for every `data/<slug>/` with an `input.geojson`
  (replaces the old hardcoded dicts; LABEL = slug's second token upper-cased, e.g. VADNERBHAIRAV).
- `SCRATCH` → a writable, git-ignored scratch dir for intermediate/output files.
- `A5_DIR` → the shipped A5 prediction archive, for scripts that read prior predictions.
"""

from __future__ import annotations

import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
SCRATCH = os.path.join(ROOT, "solution", "artifacts", "experiments_out")
A5_DIR = os.path.join(ROOT, "solution", "artifacts", "predictions", "a5_solution")
os.makedirs(SCRATCH, exist_ok=True)


def discover_villages():
    """{LABEL: bundle_path} for every data/<slug>/ folder that has an input.geojson.

    LABEL is the slug's second token, upper-cased (VADNERBHAIRAV / MALATAVADI), matching the
    keys the experiment scripts and the a5_solution archive use.
    """
    out = {}
    for d in sorted(glob.glob(os.path.join(DATA, "*"))):
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "input.geojson")):
            name = os.path.basename(d)
            label = name.split("_")[1].upper() if "_" in name else name.upper()
            out[label] = d
    return out
