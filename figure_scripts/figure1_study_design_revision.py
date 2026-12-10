#!/usr/bin/env python3
"""Figure 1 of the revised manuscript (study design), drawn as SVG with the helpers of figure1_study_design.py
and converted to PDF and PNG with rsvg-convert (outlined text). Three rows: inputs, the unified framework, the two evaluations.
Run from anywhere with Article 3/.venv_ml/bin/python; writes publication/MDPI/Figures/Figure_1_study_design.{svg,pdf,png}.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure1_study_design import (WIDTH, FS, LINE, PAD_X, PAD_Y, MARGIN, CLEAR, STROKE, INK, FONT,  # noqa: E402
                                  text_width, arrow, glyph_path)

V_GAP = 7.0
BOXES = {
    'pub': ('#eaf2f8', ['Ten public outcomes', '7 development, 3 held out', '7999 to 253,680 patients']),
    'llm': ('#edf5ed', ['LLM-elicited priors', '2 models × 20 prompts', 'Original and 3 new prompt sets']),
    'lit': ('#fdf3e6', ['Published evidence', 'GRACE priors for GUSTO-I', 'PubMed literature density']),
    'fw':  ('#f1f1f1', ['Unified modelling framework', 'One preprocessing, optimizer, grid and inner cross-validation',
                        'Ridge (prior weight 0), anchored models, ablations, shuffled and fixed priors']),
    'ev':  ('#eaf2f8', ['Public outcomes', 'n = 40 to 320, disjoint training samples',
                        'Fixed test set; bootstrap; random effects']),
    'car': ('#f4eef8', ['Carotid cohort, contrast case', 'n = 80; 20 × 5-fold cross-validation',
                        'Evidence tiers; predictor-level agreement']),
}


def size(lines):
    w = max(text_width(s, i == 0) for i, s in enumerate(lines)) + 2 * PAD_X
    return w, (len(lines) - 1) * LINE + FS * 0.95 + 2 * PAD_Y


def layout():
    dims = {k: size(v[1]) for k, v in BOXES.items()}
    h = max(d[1] for d in dims.values())
    inner = WIDTH - 2 * MARGIN
    pos = {}
    # row 1: three boxes spread evenly
    top = ['pub', 'llm', 'lit']
    gap = (inner - sum(dims[k][0] for k in top)) / 2
    assert gap > 4, gap
    x = MARGIN
    for k in top:
        pos[k] = (x, MARGIN, dims[k][0], h); x += dims[k][0] + gap
    # row 2: framework box over the full width
    y2 = MARGIN + h + V_GAP
    pos['fw'] = (MARGIN, y2, inner, h)
    # row 3: two boxes centred in the two halves
    y3 = y2 + h + V_GAP
    for k, cx in (('ev', MARGIN + inner * 0.27), ('car', MARGIN + inner * 0.73)):
        w = dims[k][0]
        pos[k] = (cx - w / 2, y3, w, h)
        assert pos[k][0] >= MARGIN and pos[k][0] + w <= WIDTH - MARGIN
    return pos, y3 + h + MARGIN


def build_svg(outlined=False):
    pos, height = layout()
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}mm" height="{height:.3f}mm" viewBox="0 0 {WIDTH} {height:.3f}">',
           '<title>Figure 1. Study design</title>', f'<rect width="{WIDTH}" height="{height:.3f}" fill="#ffffff"/>']
    for k, (color, lines) in BOXES.items():
        x, y, w, h = pos[k]
        out.append(f'<g id="{k}"><rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="1.4" '
                   f'fill="{color}" stroke="{INK}" stroke-width="{STROKE}"/>')
        cy = y + h / 2
        for i, s in enumerate(lines):
            base = cy + (i - (len(lines) - 1) / 2) * LINE + 0.364 * FS
            if outlined:
                out.append(f'<path d="{glyph_path(s, i == 0, x + w / 2, base)}" fill="#111111"/>')
            else:
                weight = ' font-weight="bold"' if i == 0 else ''
                out.append(f'<text x="{x + w / 2:.3f}" y="{base:.3f}" text-anchor="middle" font-family="{FONT}" '
                           f'font-size="{FS:.3f}"{weight} fill="#111111">{escape(s)}</text>')
        out.append('</g>')
    edge = STROKE / 2 + CLEAR
    fx, fy, fw, fh = pos['fw']
    for k in ('pub', 'llm', 'lit'):
        x, y, w, h = pos[k]
        out.append(arrow(x + w / 2, y + h + edge, x + w / 2, fy - edge))
    for k in ('ev', 'car'):
        x, y, w, h = pos[k]
        out.append(arrow(x + w / 2, fy + fh + edge, x + w / 2, y - edge))
    out.append('</svg>\n')
    return '\n'.join(out), height


def render(fig_dir):
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    svg, height = build_svg()
    stem = fig_dir / 'Figure_1_study_design'
    stem.with_suffix('.svg').write_text(svg, encoding='utf-8')
    with tempfile.TemporaryDirectory() as tmp:
        outlined = Path(tmp) / 'outlined.svg'
        outlined.write_text(build_svg(outlined=True)[0], encoding='utf-8')
        subprocess.run(['rsvg-convert', '-f', 'pdf', '-o', str(stem.with_suffix('.pdf')), str(outlined)], check=True)
        subprocess.run(['rsvg-convert', '-f', 'png', '--dpi-x', '600', '--dpi-y', '600', '-b', 'white',
                        '-o', str(stem.with_suffix('.png')), str(outlined)], check=True)
    return height


if __name__ == '__main__':
    h = render(Path(__file__).resolve().parents[1] / 'MDPI' / 'Figures')
    print(f'Figure 1: {WIDTH} x {h:.1f} mm')
