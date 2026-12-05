"""Build the result tables and the failure-case figure from results/*_test_*/ folders.

Writes results/test_tables.md and results/failure_cases.png. No model is run;
ground truth is regenerated from the fixed test split for the figure.

Example
  python scripts/make_tables.py
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding='utf-8')
RESULTS = ROOT / 'results'
ROWS = [('3mm_test_learned', 'Learned heater (proposed)'),
        ('uniform_baseline_test_uniform', 'Uniform heating, reconstructor fine-tuned under uniform heating (baseline)'),
        ('3mm_test_uniform', 'Uniform heating, proposed reconstructor (ablation)'),
        ('3mm_test_feedback_shuffled', 'Learned heater, feedback from another plate (ablation)')]
METRICS = (('iou_3d', '3D IoU'), ('iou_2d', '2D IoU'), ('edge_fp', 'Edge FP'))


def read(name):
    path = RESULTS / name / 'per_plate.csv'
    if not path.exists():
        return None
    return list(csv.DictReader(path.open(encoding='utf-8')))


def pct(values):
    v = np.asarray(values, float)
    return f'{100*v.mean():.1f} ± {100*1.96*v.std(ddof=1)/np.sqrt(len(v)):.1f}'


def main():
    data = {name: rows for name, _ in ROWS if (rows := read(name))}
    lines = ['# Held-out test results (3 mm plate, 12 J, threshold 0.5)', '',
             'Mean ± 95% CI over plates (1.96·SD/√n). Edge FP = share of healthy voxels within 1 mm (inclusive) of a defect that are flagged (lower is better).', '']
    for title, keep in (('All 8 families (240 plates)', lambda r: True),
                        ('Excluding rear_thinning (210 plates; its few possible shapes also occur in training and validation)',
                         lambda r: r['family'] != 'rear_thinning')):
        lines += [f'## {title}', '', '| Condition | ' + ' | '.join(m for _, m in METRICS) + ' |',
                  '|---|' + '---|'*len(METRICS)]
        for name, label in ROWS:
            if name in data:
                sel = [r for r in data[name] if keep(r)]
                lines.append(f'| {label} | ' + ' | '.join(pct([float(r[k]) for r in sel]) for k, _ in METRICS) + ' |')
        lines.append('')

    reference = data.get('3mm_test_learned')
    if reference:
        lines += ['## Paired difference in 3D IoU (proposed minus other), same plates and noise', '',
                  '| Compared with | Mean difference (pp) | 95% CI | Proposed better / tie / worse |', '|---|---|---|---|']
        for name, label in ROWS[1:]:
            if name in data:
                other = data[name]
                assert len(other) == len(reference) and all(
                    a['geometry_sha256'] == b['geometry_sha256'] and a['noise_seed'] == b['noise_seed']
                    for a, b in zip(reference, other)), f'{name} is not paired with the proposed run'
                d = np.array([float(a['iou_3d'])-float(b['iou_3d']) for a, b in zip(reference, other)])
                ci = 1.96*d.std(ddof=1)/np.sqrt(len(d))
                lines.append(f'| {label} | {100*d.mean():+.1f} | [{100*(d.mean()-ci):+.1f}, {100*(d.mean()+ci):+.1f}] | {int((d > 1e-9).sum())} / {int((abs(d) <= 1e-9).sum())} / {int((d < -1e-9).sum())} |')
        lines.append('')
        families = list(dict.fromkeys(r['family'] for r in reference))
        lines += ['## 3D IoU by family (mean over 30 plates)', '',
                  '| Family | ' + ' | '.join(label.split(' (')[0] for name, label in ROWS if name in data) + ' |',
                  '|---|' + '---|'*len(data)]
        for fam in families:
            cells = [f"{100*np.mean([float(r['iou_3d']) for r in data[name] if r['family'] == fam]):.1f}"
                     for name, _ in ROWS if name in data]
            lines.append(f'| {fam} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    (RESULTS / 'test_tables.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    if reference and (RESULTS / '3mm_test_learned' / 'probabilities.npz').exists():   # from evaluate.py --save-probabilities
        failure_figure(reference)


def failure_figure(rows, worst=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / 'engine'))
    from automation import studio_training_core as core
    from automation.studio_workbench_schema import validate_config
    sys.path.insert(0, str(ROOT / 'scripts'))
    from evaluate import TEST_SPLIT

    manifest = json.loads((ROOT / 'models/3mm/checkpoint.json').read_text(encoding='utf-8'))
    config = validate_config(manifest['config'])
    config['training'].update(device='cpu', resume_checkpoint='')
    experiment = core.Experiment(config, lambda: None)
    probability = np.load(RESULTS / '3mm_test_learned' / 'probabilities.npz')['probability'].astype(np.float32)
    order = sorted(range(len(rows)), key=lambda i: float(rows[i]['iou_3d']))[:worst]
    truth = experiment.targets(order, TEST_SPLIT).numpy().astype(bool)
    colours = np.array([[1, 1, 1], [0.1, 0.1, 0.1], [0.93, 0.55, 0.15], [0.2, 0.45, 0.85]])
    fig, axes = plt.subplots(2, worst, figsize=(1.2*worst, 3.0), layout='constrained')
    for col, (i, t) in enumerate(zip(order, truth)):
        p = probability[i] >= config['reconstruction']['threshold']
        y = int(np.argmax(t.sum((0, 2))))          # row through the largest part of the defect
        for row, (pp, tt, extent, ylabel) in enumerate((
                (p.any(0), t.any(0), (0, 50, 0, 50), 'top view, y (mm)'),
                # depth index -1 is the heated/camera face; flip so 0 mm is at the top
                (p[::-1, y], t[::-1, y], (0, 50, 3, 0), 'depth (mm)'))):
            code = np.where(pp & tt, 1, np.where(pp & ~tt, 2, np.where(~pp & tt, 3, 0)))
            ax = axes[row, col]
            ax.imshow(colours[code], extent=extent, origin='upper' if row else 'lower',
                      aspect='auto' if row else 'equal', interpolation='nearest')
            ax.set_xlabel('x (mm)', fontsize=7)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 25, 50] if row == 0 else [0, 1, 2, 3])
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=7)
        axes[0, col].set_title(f"{rows[i]['family'].replace('_', ' ')}\nIoU {100*float(rows[i]['iou_3d']):.1f}%",
                               fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in (1, 2, 3)]
    fig.legend(handles, ['correct defect', 'false alarm', 'missed defect'], loc='lower center', ncol=3,
               fontsize=7, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(RESULTS / 'failure_cases.png', dpi=300, bbox_inches='tight')
    print('wrote', RESULTS / 'failure_cases.png')


if __name__ == '__main__':
    main()
