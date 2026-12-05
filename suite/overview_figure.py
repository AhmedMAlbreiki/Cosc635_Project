"""Overview forest plot for the report: learned-minus-uniform 3D IoU (pp, 95% interval across plates) for every
matched learned/uniform pair at its pre-specified checkpoint, grouped by setting.

Values are copied from the result tables named next to each group (verified against them in the report review);
nothing is recomputed here. Writes report/figures/overview_forest.{png,pdf}.
Palette and marks follow code/scripts/make_figures.py (learned blue #257de0, ink #191919, muted #666666), so the
figure matches the other report figures; identity never relies on colour alone (seed = filled circle, mean = diamond,
post hoc = open circle, labels on every row).
Usage: python suite/overview_figure.py [--out report/figures]
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LEARNED, INK, MUTED, GRID, BAND = '#257de0', '#191919', '#666666', '#e6e6e6', '#e8f1fc'
# (label, mean, low, high, kind); kind: seed | mean | posthoc
GROUPS = [
    ('Standard camera, 10 mK (fresh panel; v3 for N2, N3)', [        # report Table tab:test; d6_draft tab:d6gap
        ('A0 matched, seed 42', -0.03, -0.28, +0.22, 'seed'),
        ('A0 matched, seed 43', +0.35, +0.14, +0.55, 'seed'),
        ('A0 matched, seed 44', -0.05, -0.30, +0.19, 'seed'),
        ('A0 matched, mean of 3', +0.09, -0.09, +0.26, 'mean'),
        ('B1 heat map as input', +0.08, -0.21, +0.38, 'seed'),
        ('N3 continued training', +0.07, -0.03, +0.18, 'seed'),
        ('N2 wider reconstructor', +0.01, -0.10, +0.11, 'seed'),
    ]),
    ('Camera model C2 (AITCC, lab framing; v3)', [                   # code/results/c2/tables.md
        ('C2 seed 42', +0.12, -0.13, +0.37, 'seed'),
        ('C2 seed 43', -0.27, -0.48, -0.05, 'seed'),
        ('C2 mean of 2', -0.07, -0.26, +0.11, 'mean'),
    ]),
    ('High camera noise, 50 mK (N1; v3)', [         # code/results/d6_n1s44/tables.md section 4
        ('N1 seed 42', +0.78, +0.42, +1.14, 'seed'),
        ('N1 seed 43', +0.84, +0.61, +1.06, 'seed'),
        ('N1 seed 44', +1.53, +1.18, +1.87, 'seed'),
        ('N1 mean of 3', +1.05, +0.82, +1.28, 'mean'),
        ('N1 same training step (post hoc)', +0.32, +0.19, +0.46, 'posthoc'),   # PREREGISTRATION Deviation 9
    ]),
    ('Other plates and pulse lengths (fresh panel)', [               # report sec:regimes, d6_draft tab:t6
        ('R4 70 mm plate', +0.07, -0.14, +0.28, 'seed'),
        ('R5 4x longer pulses, seed 42', +0.81, +0.40, +1.21, 'seed'),
        ('R5 4x longer pulses, seed 43', +0.02, -0.25, +0.29, 'seed'),
        ('R7 70 mm, 4x longer pulses', +0.61, +0.34, +0.87, 'seed'),
        ('R6 thin 1 mm plate', +2.46, +1.67, +3.24, 'seed'),
        ('T6 6 mm plate, seed 42', +0.86, +0.55, +1.17, 'seed'),
        ('T6 6 mm plate, seed 43', -0.05, -0.39, +0.30, 'seed'),
    ]),
    ('Learned energy per step, uniform in space (fresh panel)', [    # report Table tab:temporal
        ('X2 fixed schedule', +0.18, -0.04, +0.41, 'seed'),
        ('X3 adaptive schedule', -0.12, -0.34, +0.11, 'seed'),
    ]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'report' / 'figures')
    args = ap.parse_args()
    plt.rcParams.update({'font.size': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
    rows, heads = [], []
    for title, items in GROUPS:
        heads.append((len(rows), title))
        rows.append(None)                       # header row
        rows.extend(items)
    n = len(rows)
    fig, ax = plt.subplots(figsize=(3.45, 0.165 * n + 0.55))
    y = np.arange(n)[::-1].astype(float)
    ax.axvspan(-0.5, 0.5, color=GRID, zorder=0, linewidth=0)
    ax.axvline(0, color=INK, linewidth=0.7, zorder=1)
    n1 = [i for i, r in enumerate(rows) if r and r[0].startswith('N1')]
    ax.axhspan(y[n1[-1]] - 0.5, y[n1[0] - 1] + 0.5, color=BAND, zorder=0, linewidth=0)
    labels = []
    for yi, r in zip(y, rows):
        if r is None:
            labels.append(next(title for i, title in heads if y[i] == yi))
            continue
        label, m, lo, hi, kind = r
        labels.append(label)
        line = INK if kind == 'mean' else MUTED
        ax.plot([lo, hi], [yi, yi], color=line, linewidth=1.3 if kind == 'mean' else 1.0, solid_capstyle='round', zorder=2)
        if kind == 'mean':
            ax.plot(m, yi, marker='D', markersize=4.2, markerfacecolor=INK, markeredgecolor='white', markeredgewidth=0.6, linestyle='none', zorder=3)
        elif kind == 'posthoc':
            ax.plot(m, yi, marker='o', markersize=4, markerfacecolor='white', markeredgecolor=LEARNED, markeredgewidth=1.0, linestyle='none', zorder=3)
        else:
            ax.plot(m, yi, marker='o', markersize=3.6, markerfacecolor=LEARNED, markeredgecolor='white', markeredgewidth=0.5, linestyle='none', zorder=3)
        ax.annotate(f'{m:+.2f}', (hi, yi), xytext=(3, 0), textcoords='offset points', va='center', fontsize=6, color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis='y', length=0, pad=2)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-1.0, 3.6)
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.grid(axis='x', color=GRID, linewidth=0.5)
    ax.annotate('±0.5 pp margin', (0.0, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, 1), textcoords='offset points',
                fontsize=5.5, color=MUTED, va='bottom', ha='center')
    ax.set_xlabel('Learned − uniform heating, 3D IoU (points), 95% interval across plates')
    for t, r in zip(ax.get_yticklabels(), rows):
        if r is None:
            t.set_fontweight('bold')
            t.set_ha('left')
        elif r[4] == 'mean':
            t.set_fontweight('bold')
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out / f'overview_forest.{ext}', bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {args.out}/overview_forest.png/.pdf ({n - len(heads)} rows)')


if __name__ == '__main__':
    sys.exit(main())
