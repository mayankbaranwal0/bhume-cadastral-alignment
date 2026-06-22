"""Build the static decision gallery — the trust-layer story in five plots.

A communication artifact, not part of the graded method. For each hand-picked plot it
crops the real imagery and draws BEFORE (official, dashed) vs AFTER (our correction,
filled) with the hidden truth as a faint reference line, captioned with the plot's
decision and signals. These five plots are the narrative the 5-minute video walks
through; each illustrates one behaviour of the method.

Corrected geometry + confidence/notes are read from the archived A5 predictions
(solution/artifacts/predictions/a5_solution/), NOT data/<slug>/predictions.geojson. Official
geometry and the public truths come from the village bundle in data/.

    PYTHONPATH=$(pwd) python solution/experiments/build_gallery.py

Writes solution/artifacts/gallery/<LABEL>_<plot>.png (per plot) and gallery.png (sheet).
Pillow only — no matplotlib, no new dependency.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import MultiPolygon, Polygon

from bhume import load
from bhume.geo import geom_to_imagery_crs, open_imagery, patch_for_plot
from bhume.io import read_predictions

ROOT = Path(__file__).resolve().parents[2]
A5 = ROOT / 'solution' / 'artifacts' / 'predictions' / 'a5_solution'
OUT = ROOT / 'solution' / 'artifacts' / 'gallery'

# colours follow the grader/playground convention so the panels read the same way:
C_TRUTH = (34, 197, 94)        # green  — hidden hand-aligned truth, SOLID
C_OFFICIAL = (239, 68, 68)     # red    — official (drifted) start, DASHED
C_PRED = (255, 255, 255)       # white  — our prediction, SOLID

PAD_M = 38.0      # crop padding around the official plot, metres
MIN_PANEL = 360   # upscale each panel so the smallest is at least this wide

# (slug, label, plot, headline) — each plot teaches one thing about the method
PLOTS = [
    ('34855_vadnerbhairav_chandavad_nashik', 'VADNERBHAIRAV', '622',
     'Clean win: strong edge support, the plot uses its own precise shift'),
    ('34855_vadnerbhairav_chandavad_nashik', 'VADNERBHAIRAV', '2647',
     'Area mismatch: corrected, but confidence held low (drawn area disagrees with records)'),
    ('34855_vadnerbhairav_chandavad_nashik', 'VADNERBHAIRAV', '1476',
     'Shape ceiling: translation cannot repair an L-shaped plot, so it caps short of 1.0'),
    ('12429_malatavadi_chandgad_kolhapur', 'MALATAVADI', '1177',
     'Wrong lock vetoed: its own match is bad, so the regional field holds it (w=0.09)'),
    ('12429_malatavadi_chandgad_kolhapur', 'MALATAVADI', '1763',
     'No signal: nothing to align to, so it is honestly flagged and kept at the official position'),
]


def _font(size):
    for name in ('arial.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _rings(geom):
    """Exterior rings of a Polygon/MultiPolygon as lists of (x, y)."""
    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    return [list(p.exterior.coords) for p in polys if isinstance(p, (Polygon,))]


def _to_px(coords, inv, scale):
    """Imagery-CRS (x, y) -> upscaled panel pixel (col, row)."""
    out = []
    for x, y in coords:
        col, row = inv * (x, y)
        out.append((col * scale, row * scale))
    return out


def _draw_solid(draw, rings, colour, width, fill_alpha=0):
    for ring in rings:
        if fill_alpha:
            draw.polygon(ring, fill=colour + (fill_alpha,))
    for ring in rings:
        draw.line(ring + [ring[0]], fill=colour + (255,), width=width, joint='curve')


def _draw_dashed(draw, rings, colour, width, dash=9, gap=7):
    for ring in rings:
        pts = ring + [ring[0]]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            seg = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            if seg == 0:
                continue
            ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
            d, on = 0.0, True
            while d < seg:
                step = min(dash if on else gap, seg - d)
                if on:
                    draw.line(
                        [(x0 + ux * d, y0 + uy * d), (x0 + ux * (d + step), y0 + uy * (d + step))],
                        fill=colour + (255,), width=width,
                    )
                d += step
                on = not on


def _panel(base_rgb, scale, layers, label):
    """One panel: imagery + drawn layers + a small label tab."""
    img = base_rgb.resize((base_rgb.width * scale, base_rgb.height * scale), Image.BICUBIC).convert('RGBA')
    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for kind, rings, colour, width, alpha in layers:
        if kind == 'dashed':
            _draw_dashed(draw, rings, colour, width)
        else:
            _draw_solid(draw, rings, colour, width, fill_alpha=alpha)
    img = Image.alpha_composite(img, overlay)
    d2 = ImageDraw.Draw(img)
    f = _font(15)
    tw = d2.textlength(label, font=f)
    d2.rectangle([0, 0, tw + 12, 22], fill=(0, 0, 0, 180))
    d2.text((6, 3), label, font=f, fill=(255, 255, 255, 255))
    return img.convert('RGB')


def build_plot(slug, label, pn, headline):
    village = load(ROOT / 'data' / slug)
    preds = read_predictions(A5 / f'predictions_{label}_a5.geojson')
    official = village.plot(pn)
    row = preds.loc[pn]
    corrected = row['geometry']
    status = row['status']
    conf = row['confidence']
    note = row['method_note']
    truth = village.example_truths.loc[pn, 'geometry'] if pn in village.example_truths.index else None

    with open_imagery(village.imagery_path) as src:
        patch = patch_for_plot(src, official, pad_m=PAD_M)
        off_i = _rings(geom_to_imagery_crs(src, official))
        cor_i = _rings(geom_to_imagery_crs(src, corrected))
        tru_i = _rings(geom_to_imagery_crs(src, truth)) if truth is not None else []

    base = Image.fromarray(patch.image[:, :, :3])
    scale = max(1, round(MIN_PANEL / min(base.width, base.height)))
    inv = ~patch.transform

    def px(rings):
        return [_to_px(r, inv, scale) for r in rings]

    off_p, cor_p, tru_p = px(off_i), px(cor_i), px(tru_i)
    truth_layer = [('solid', tru_p, C_TRUTH, 2, 0)] if tru_p else []

    before = _panel(base, scale,
                    truth_layer + [('dashed', off_p, C_OFFICIAL, 3, 0)],
                    'BEFORE  ·  official (start)')
    if status == 'flagged':
        after_layers = truth_layer + [('dashed', off_p, C_OFFICIAL, 3, 0)]
        after_label = 'AFTER  ·  flagged (kept official)'
    else:
        after_layers = truth_layer + [('solid', cor_p, C_PRED, 3, 55)]
        after_label = 'AFTER  ·  prediction'
    after = _panel(base, scale, after_layers, after_label)

    # stitch the two panels + a caption strip
    gap, pad, cap_h = 10, 12, 64
    W = before.width + after.width + gap + pad * 2
    H = before.height + cap_h + pad * 2
    canvas = Image.new('RGB', (W, H), (24, 24, 27))
    canvas.paste(before, (pad, pad))
    canvas.paste(after, (pad + before.width + gap, pad))
    d = ImageDraw.Draw(canvas)
    cy = pad + before.height + 6
    confs = 'flagged' if status == 'flagged' else f'conf {conf:.2f}'
    d.text((pad, cy), f'{label.title()} · plot {pn} · {status} · {confs} · {note}',
           font=_font(16), fill=(244, 244, 245))
    d.text((pad, cy + 22), headline, font=_font(14), fill=(161, 161, 170))
    d.text((pad, cy + 42),
           'green = hidden truth    red dashed = official (start)    '
           + ('red = kept official' if status == 'flagged' else 'white = our prediction'),
           font=_font(12), fill=(113, 113, 122))

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{label}_{pn}.png'
    canvas.save(out)
    print(f'  wrote {out.relative_to(ROOT)}  ({W}x{H})')
    return canvas


def main():
    print('Building decision gallery (source: A5 archived predictions)...')
    rows = [build_plot(*spec) for spec in PLOTS]

    # contact sheet: stack rows, scaled to a common width
    sheet_w = max(r.width for r in rows)
    scaled = []
    for r in rows:
        if r.width != sheet_w:
            h = round(r.height * sheet_w / r.width)
            r = r.resize((sheet_w, h), Image.BICUBIC)
        scaled.append(r)
    title_h = 54
    total_h = title_h + sum(r.height for r in scaled) + 8 * (len(scaled) - 1)
    sheet = Image.new('RGB', (sheet_w, total_h), (24, 24, 27))
    d = ImageDraw.Draw(sheet)
    d.text((14, 12), 'BhuMe — decision gallery: five plots, five behaviours of the method',
           font=_font(20), fill=(244, 244, 245))
    y = title_h
    for r in scaled:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(OUT / 'gallery.png')
    print(f'  wrote {(OUT / "gallery.png").relative_to(ROOT)}  ({sheet_w}x{total_h})')
    print('Done.')


if __name__ == '__main__':
    main()
