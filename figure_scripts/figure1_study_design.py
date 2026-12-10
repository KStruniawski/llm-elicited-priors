#!/usr/bin/env python3
"""Figure 1 (study design) drawn directly as SVG, then converted to PDF and PNG with rsvg-convert
(text outlined in the PDF/PNG, editable text in the SVG).

The SVG is laid out at the MDPI text width (138.6 mm), so it is included at 1:1 scale and the 7.5 pt
labels stay 7.5 pt in print. Box widths come from measured text widths (DejaVu Sans, as in Figures 2-4).
Every arrow starts and ends a fixed clearance outside the box outlines, so no arrow touches a box.
Run from scripts/ with Article 3/.venv_ml/bin/python; also called by build_publication_artifacts.py.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import os
import subprocess
import tempfile

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

PT = 25.4 / 72                      # mm per point
WIDTH = 138.6                       # MDPI text width, mm (A4 minus 5.87 cm and 1.27 cm margins)
FS = 7.5 * PT                       # font size, mm
LINE = 1.28 * FS                    # baseline-to-baseline distance
PAD_X, PAD_Y = 3.0, 2.4             # inner padding of a box
MARGIN = 0.6                        # outer margin (keeps outline strokes inside the canvas)
CLEAR = 1.0                         # gap between a box outline and an arrow end
STROKE, ARROW_W = 0.30, 0.35        # outline and arrow line widths
HEAD_L, HEAD_W = 1.9, 1.5           # arrowhead length and full width
V_GAP = 8.0                         # vertical gap between the two rows
INK = '#475569'
FONT = "'DejaVu Sans', Arial, Helvetica, sans-serif"

REGULAR = FontProperties(family='DejaVu Sans')
BOLD = FontProperties(family='DejaVu Sans', weight='bold')

def text_width(s, bold=False):
    return TextPath((0, 0), s, size=FS, prop=BOLD if bold else REGULAR).get_extents().width

# Title (bold) followed by detail lines.
BOXES = {
    'dev':  ('#eaf2f8', ['Development', '7 public outcomes', 'Method and source selection']),
    'prot': ('#edf5ed', ['Protocol and freeze', 'Locally documented', '25 October 2026']),
    'conf': ('#fdf3e6', ['Confirmation experiment', '3 public outcomes; 30 draws', 'Training n = 40 and 80']),
    'car':  ('#f4eef8', ['Carotid cohort application', 'Previously studied; n = 80', 'Earlier three-model prior bank']),
}

def size(lines):
    w = max(text_width(s, i == 0) for i, s in enumerate(lines)) + 2 * PAD_X
    return w, (len(lines) - 1) * LINE + FS * 0.95 + 2 * PAD_Y

def layout():
    dims = {k: size(v[1]) for k, v in BOXES.items()}
    h = max(d[1] for d in dims.values())
    top = ['dev', 'prot', 'conf']
    gap = (WIDTH - 2 * MARGIN - sum(dims[k][0] for k in top)) / 2
    min_gap = 2 * CLEAR + HEAD_L + 3.0
    assert gap >= min_gap, f'Arrow gap {gap:.2f} mm is shorter than {min_gap:.2f} mm; shorten labels'
    pos, x = {}, MARGIN
    for k in top:
        pos[k] = (x, MARGIN, dims[k][0], h); x += dims[k][0] + gap
    px, _, pw, _ = pos['prot']
    cw = dims['car'][0]
    cx = px + pw / 2 - cw / 2               # carotid box centred under the protocol box
    assert cx >= MARGIN and cx + cw <= WIDTH - MARGIN
    pos['car'] = (cx, MARGIN + h + V_GAP, cw, h)
    return pos, MARGIN + 2 * h + V_GAP + MARGIN, gap

def arrow(x1, y1, x2, y2):
    """Straight horizontal or vertical arrow whose tip is exactly at (x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    n = (dx * dx + dy * dy) ** 0.5; ux, uy = dx / n, dy / n
    bx, by = x2 - ux * HEAD_L, y2 - uy * HEAD_L          # base of the head
    px, py = -uy * HEAD_W / 2, ux * HEAD_W / 2
    return (f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{bx + ux * 0.2:.3f}" y2="{by + uy * 0.2:.3f}" '
            f'stroke="{INK}" stroke-width="{ARROW_W}" stroke-linecap="butt"/>\n'
            f'<polygon points="{x2:.3f},{y2:.3f} {bx + px:.3f},{by + py:.3f} {bx - px:.3f},{by - py:.3f}" fill="{INK}"/>')

def glyph_path(s, bold, cx, base):
    """SVG path data for a centred line of DejaVu Sans text (used for the font-independent PDF/PNG)."""
    tp = TextPath((0, 0), s, size=FS, prop=BOLD if bold else REGULAR)
    ext = tp.get_extents(); dx = cx - (ext.x0 + ext.x1) / 2
    d = []
    for verts, code in tp.iter_segments():
        pts = ' '.join(f'{vx + dx:.3f},{base - vy:.3f}' for vx, vy in verts.reshape(-1, 2))
        d.append({1: 'M', 2: 'L', 3: 'Q', 4: 'C', 79: 'Z'}[code] + ('' if code == 79 else pts))
    return ''.join(d)

def build_svg(outlined=False):
    pos, height, gap = layout()
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}mm" height="{height:.3f}mm" '
           f'viewBox="0 0 {WIDTH} {height:.3f}">',
           '<title>Figure 1. Study design</title>',
           f'<rect width="{WIDTH}" height="{height:.3f}" fill="#ffffff"/>']
    for k, (color, lines) in BOXES.items():
        x, y, w, h = pos[k]
        out.append(f'<g id="{k}"><rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="1.4" '
                   f'fill="{color}" stroke="{INK}" stroke-width="{STROKE}"/>')
        cy = y + h / 2
        for i, s in enumerate(lines):
            base = cy + (i - (len(lines) - 1) / 2) * LINE + 0.364 * FS     # 0.364 em = half the cap height
            if outlined:
                out.append(f'<path d="{glyph_path(s, i == 0, x + w / 2, base)}" fill="#111111"/>')
            else:
                weight = ' font-weight="bold"' if i == 0 else ''
                out.append(f'<text x="{x + w / 2:.3f}" y="{base:.3f}" text-anchor="middle" font-family="{FONT}" '
                           f'font-size="{FS:.3f}"{weight} fill="#111111">{escape(s)}</text>')
        out.append('</g>')
    edge = STROKE / 2 + CLEAR
    for a, b in (('dev', 'prot'), ('prot', 'conf')):
        ax, ay, aw, ah = pos[a]; bx = pos[b][0]
        out.append(arrow(ax + aw + edge, ay + ah / 2, bx - edge, ay + ah / 2))
    px, py, pw, ph = pos['prot']; cy = pos['car'][1]
    out.append(arrow(px + pw / 2, py + ph + edge, px + pw / 2, cy - edge))
    out.append('</svg>\n')
    return '\n'.join(out), pos, height, gap

def render(fig_dir):
    """Write Figure_1_study_design.{svg,pdf,png} into fig_dir."""
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    svg, pos, height, gap = build_svg()
    stem = fig_dir / 'Figure_1_study_design'
    stem.with_suffix('.svg').write_text(svg, encoding='utf-8')            # editable text
    # PDF and PNG are rendered from an outlined copy (glyphs as paths), so they embed no fonts
    # and do not depend on which fonts rsvg-convert can find.
    with tempfile.TemporaryDirectory() as tmp:
        outlined = Path(tmp) / 'outlined.svg'
        outlined.write_text(build_svg(outlined=True)[0], encoding='utf-8')
        subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(stem.with_suffix('.pdf')), str(outlined)], check=True)
        subprocess.run(['rsvg-convert', '-f', 'png', '--dpi-x', '600', '--dpi-y', '600', '-b', 'white',
                        '-o', str(stem.with_suffix('.png')), str(outlined)], check=True)
    return pos, height, gap

if __name__ == '__main__':
    out = Path(os.environ.get('ARTICLE3_PUBLICATION_OUTPUT', Path(__file__).resolve().parents[1])) / 'figures'
    pos, height, gap = render(out)
    print(f'Figure 1: {WIDTH} x {height:.1f} mm; arrow gap {gap:.1f} mm; boxes ' +
          ', '.join(f'{k} {w:.1f} mm' for k, (_, _, w, _) in pos.items()))
