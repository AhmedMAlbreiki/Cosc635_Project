"""Report figure: what the learned heater does at low and high camera noise, on the same validation plates.

Reads only the heat maps saved by code/scripts/heating_field_stats.py (results/heating_fields/<run>_selected or
A0_reference_L, file fields_first16.npz: the first 16 validation plates, six heating steps, plus each plate's defect
footprint). Runs with seed 42 share the validation plates (same geometry; the camera noise differs), which the script
asserts by comparing the saved footprints. Each panel shows the heat map averaged over the six steps, as the
deviation from the plate mean in % of the mean level (0.6 of the maximum flux); the black outline is the defect
footprint. Diverging palette: blue = less heat, red = more heat, white = the mean level.
Writes report/figures/heater_strategy.{png,pdf}. CPU only, no model is run.
Usage: python suite/heatmap_strategy_figure.py [--plates 0 1 4 5] [--out report/figures]
"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ROOT / 'code' / 'results' / 'heating_fields'
ROWS = (('A0: camera 10 mK', 'A0_reference_L'),
        ('C2: AITCC camera model', 'C2_aitcc_lab_L_selected'),
        ('N1: camera 50 mK', 'N1_50mK_L_selected'))
NAMES = {'buried_ellipsoid': 'buried ellipsoid', 'buried_box': 'buried box', 'tilted_ellipsoid': 'tilted ellipsoid',
         'dual_void': 'void pair', 'rear_pocket': 'rear pocket', 'undercut': 'undercut', 'rear_thinning': 'back-wall thinning',
         'rear_pitting': 'rear pitting'}
INK, MUTED = '#191919', '#666666'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plates', type=int, nargs='+', default=[0, 1, 4, 5])
    ap.add_argument('--limit', type=float, default=15.0, help='colour scale limit, %% of the mean level')
    ap.add_argument('--out', type=Path, default=ROOT / 'report' / 'figures')
    args = ap.parse_args()
    data = [np.load(FIELDS / run / 'fields_first16.npz') for _, run in ROWS]
    for d in data[1:]:
        assert np.array_equal(d['footprints'] > 0, data[0]['footprints'] > 0), 'runs do not share the validation plates'
        assert list(d['families']) == list(data[0]['families'])
    plt.rcParams.update({'font.size': 7, 'savefig.dpi': 300, 'pdf.fonttype': 42})
    nr, nc = len(ROWS), len(args.plates)
    fig, axes = plt.subplots(nr, nc, figsize=(1.0 * nc + 0.9, 1.0 * nr + 0.45), squeeze=False)
    for r, ((title, _), d) in enumerate(zip(ROWS, data)):
        for c, p in enumerate(args.plates):
            ax = axes[r][c]
            f = d['fields'][p].mean(0)                                   # mean over the six steps
            dev = 100 * (f - f.mean()) / f.mean()
            im = ax.imshow(dev, cmap='RdBu_r', vmin=-args.limit, vmax=args.limit, interpolation='nearest')
            ax.contour(d['footprints'][p] > 0, levels=[0.5], colors=INK, linewidths=0.7)
            fp = d['footprints'][p] > 0
            inside = dev[fp].mean() - dev[~fp].mean() if fp.any() and (~fp).any() else float('nan')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(MUTED); s.set_linewidth(0.5)
            ax.text(0.03, 0.04, f'{inside:+.0f}%', transform=ax.transAxes, fontsize=6, color=INK,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
            if r == 0:
                ax.set_title(NAMES.get(str(d['families'][p]), str(d['families'][p])), fontsize=6.5, color=INK)
            if c == 0:
                ax.set_ylabel(title, fontsize=6.5, color=INK)
    fig.subplots_adjust(left=0.08, right=0.84, top=0.9, bottom=0.03, wspace=0.06, hspace=0.08)
    cax = fig.add_axes([0.87, 0.12, 0.025, 0.7])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Heat vs. plate mean (%)', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out / f'heater_strategy.{ext}', bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {args.out}/heater_strategy.png/.pdf; plates {args.plates}')


if __name__ == '__main__':
    sys.exit(main())
