"""Threshold calibration, a pre-specified secondary analysis of Deviation 6 (docs/PREREGISTRATION.md).

Rule (identical for every checkpoint and both arms):
  t* = the threshold on the grid 0.30, 0.35, ..., 0.70 that maximises the mean VALIDATION 3D IoU over all
       validation plates (the quantity the training worker reports as validation IoU);
       ties (equal means to 1e-12) go to the threshold closest to 0.5, then to the lower one.
  t* is then applied unchanged to heldout_test_v3. Results at t* are reported NEXT TO the fixed 0.5 threshold,
  never instead of it.

Inputs (both written by scripts/evaluate_v3.py, which stores IoU at every grid threshold):
  validation : results/validation_v3/<run>/per_plate.csv   (evaluate_v3 --split validation)
  test       : results/test_v3/<run>/per_plate.csv         (evaluate_v3, default split)

Reported per run: t*, the validation curve, v3 3D IoU at 0.5 and at t* (all positives, and the primary families
without rear_thinning, plate-level means over noise repeats), v3 2D IoU at both, healthy alarm rates at both.
With --pair L U (repeatable): the paired plate-level L - U difference on the primary plates at 0.5 and with each
arm at its own t*, with 95% t intervals (pp).
For a suite run, both summary.json files must name the run's preregistered checkpoint (scripts/
preregistered_checkpoint.py: <run>_final at step training.max_steps for N2/N3, else <run>_selected) and the same
checkpoint (sha256); otherwise the calibration stops.

Example
  python scripts/threshold_calibration.py --runs A0_reference_L A0_reference_U \
      --pair A0_reference_L A0_reference_U --out results/analysis_v3/threshold_calibration.json
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import stats_utils as su  # noqa: E402
import preregistered_checkpoint as prereg  # noqa: E402

THRESHOLDS = tuple(round(0.30 + 0.05 * k, 2) for k in range(9))   # 0.30 ... 0.70, preregistered grid
FIXED = 0.5
PRIMARY_EXCLUDE = {'rear_thinning'}
TIE_TOL = 1e-12


def column(metric, threshold):
    """Per-plate CSV column of `metric` ('iou_3d', 'iou_2d', 'predicted_voxels') at a grid threshold."""
    return f'{metric}_t{int(round(threshold * 100)):03d}'


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def choose_threshold(validation_rows, thresholds=THRESHOLDS):
    """Return (t*, {t: mean validation 3D IoU}) under the preregistered rule."""
    pos = [r for r in validation_rows if r['kind'] == 'positive']
    if not pos:
        raise ValueError('no positive validation plates')
    curve = {t: float(np.mean([float(r[column('iou_3d', t)]) for r in pos])) for t in thresholds}
    best = max(curve.values())
    tied = [t for t in thresholds if curve[t] >= best - TIE_TOL]
    return min(tied, key=lambda t: (abs(t - FIXED), t)), curve


def plate_means(rows, key, kind='positive', families=None):
    """Per plate index: mean over noise repeats of `key` (rows of one kind, optional family filter)."""
    acc = {}
    for r in rows:
        if r['kind'] == kind and r[key] != '' and (families is None or r['family'] in families):
            acc.setdefault(int(r['index']), []).append(float(r[key]))
    return {i: float(np.mean(v)) for i, v in acc.items()}


def test_summary(rows, threshold):
    pos = [r for r in rows if r['kind'] == 'positive']
    primary_families = {r['family'] for r in pos} - PRIMARY_EXCLUDE
    healthy = [r for r in rows if r['kind'] == 'healthy']
    out = {}
    for metric in ('iou_3d', 'iou_2d'):
        key = column(metric, threshold)
        out[metric] = dict(all_positives=float(np.mean(list(plate_means(rows, key).values()))) * 100,
                           primary=float(np.mean(list(plate_means(rows, key, families=primary_families).values()))) * 100)
    if healthy:
        voxels = [int(r[column('predicted_voxels', threshold)]) for r in healthy]
        out['healthy_alarm_ge1'] = su.wilson(sum(v >= 1 for v in voxels), len(voxels))
        out['healthy_alarm_ge5'] = su.wilson(sum(v >= 5 for v in voxels), len(voxels))
    return out


def _check(rows, path, split, expected, allow_partial):
    summary_path = Path(path).parent / 'summary.json'
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding='utf-8'))
        if s.get('split') != split:
            raise ValueError(f'{summary_path}: split {s.get("split")!r}, expected {split!r}')
        if [round(t, 2) for t in s.get('thresholds', [])] != list(THRESHOLDS):
            raise ValueError(f'{summary_path}: threshold grid differs from {THRESHOLDS}')
    missing = [column('iou_3d', t) for t in THRESHOLDS if column('iou_3d', t) not in rows[0]]
    if missing:
        raise ValueError(f'{path}: missing threshold columns {missing} (not written by evaluate_v3?)')
    n = len({int(r['index']) for r in rows if r['kind'] == 'positive'})
    if not allow_partial and expected is not None and n != expected:
        raise ValueError(f'{path}: {n} positive plates, expected {expected} (use --allow-partial for smoke tests)')


def calibrate(run, validation_root, test_root, allow_partial=False):
    vpath, tpath = Path(validation_root) / run / 'per_plate.csv', Path(test_root) / run / 'per_plate.csv'
    vrows = read_csv(vpath)
    _check(vrows, vpath, 'validation', 256, allow_partial)
    vsummary = prereg.read_summary(vpath.parent)
    evaluated = prereg.check(run, vsummary, code_root=ROOT, where=str(vpath.parent))
    chosen, curve = choose_threshold(vrows)
    result = dict(run=run, validation_csv=str(vpath), test_csv=str(tpath), grid=list(THRESHOLDS),
                  evaluated_checkpoint=(dict(role=evaluated['role'], folder=evaluated['folder'], step=evaluated['step'])
                                        if evaluated else 'no suite config: not checked'),
                  chosen_threshold=chosen, validation_iou_3d_by_threshold={f'{t:.2f}': v * 100 for t, v in curve.items()},
                  validation_gain_pp=(curve[chosen] - curve[FIXED]) * 100)
    if tpath.exists():
        trows = read_csv(tpath)
        _check(trows, tpath, 'heldout_test_v3', 480, allow_partial)
        tsummary = prereg.read_summary(tpath.parent)
        prereg.check(run, tsummary, code_root=ROOT, where=str(tpath.parent))
        if vsummary and tsummary and vsummary.get('checkpoint_sha256') != tsummary.get('checkpoint_sha256'):
            raise ValueError(f'{run}: validation_v3 and test_v3 results come from different checkpoints '
                             f'({vsummary.get("checkpoint")} vs {tsummary.get("checkpoint")})')
        result['test_v3_at_0.50'] = test_summary(trows, FIXED)
        result['test_v3_at_chosen'] = test_summary(trows, chosen)
        result['test_v3_gain_primary_pp'] = (result['test_v3_at_chosen']['iou_3d']['primary']
                                             - result['test_v3_at_0.50']['iou_3d']['primary'])
    else:
        result['test_v3'] = 'not evaluated yet'
    return result, (vrows, read_csv(tpath) if tpath.exists() else None)


def paired(l_rows, u_rows, t_l, t_u):
    """Primary-plate paired L - U difference of 3D IoU (pp); each arm at its own threshold."""
    keys = lambda rows: [(r['kind'], r['index'], r['repeat'], r['noise_seed']) for r in rows]
    if keys(l_rows) != keys(u_rows):
        raise ValueError('plate/noise plans differ between arms')
    families = {r['family'] for r in l_rows if r['kind'] == 'positive'} - PRIMARY_EXCLUDE
    L = plate_means(l_rows, column('iou_3d', t_l), families=families)
    U = plate_means(u_rows, column('iou_3d', t_u), families=families)
    plates = sorted(L)
    ci = su.mean_ci([L[i] - U[i] for i in plates])
    return {k: (v * 100 if k in ('mean', 'sd', 'se', 'low', 'high') else v) for k, v in ci.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='*', default=[], help='run names (folders under the roots)')
    ap.add_argument('--pair', nargs=2, action='append', default=[], metavar=('LEARNED', 'UNIFORM'))
    ap.add_argument('--validation-root', type=Path, default=ROOT / 'results' / 'validation_v3')
    ap.add_argument('--test-root', type=Path, default=ROOT / 'results' / 'test_v3')
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'analysis_v3' / 'threshold_calibration.json')
    ap.add_argument('--allow-partial', action='store_true', help='smoke tests: skip the plate-count checks')
    args = ap.parse_args(argv)
    runs = list(dict.fromkeys(list(args.runs) + [r for p in args.pair for r in p]))
    if not runs:
        ap.error('give --runs and/or --pair')
    per_run, rows = {}, {}
    for run in runs:
        per_run[run], rows[run] = calibrate(run, args.validation_root, args.test_root, args.allow_partial)
    pairs = []
    for l, u in args.pair:
        if rows[l][1] is None or rows[u][1] is None:
            pairs.append(dict(learned=l, uniform=u, status='test_v3 not evaluated for both arms'))
            continue
        t_l, t_u = per_run[l]['chosen_threshold'], per_run[u]['chosen_threshold']
        pairs.append(dict(learned=l, uniform=u, chosen_thresholds=dict(learned=t_l, uniform=t_u),
                          delta_at_0_50=paired(rows[l][1], rows[u][1], FIXED, FIXED),
                          delta_at_chosen=paired(rows[l][1], rows[u][1], t_l, t_u),
                          unit='pp, primary plates (rear_thinning excluded), mean over noise repeats, L - U'))
    result = dict(rule=f'argmax mean validation 3D IoU over {list(THRESHOLDS)}; ties -> closest to 0.5, then lower; '
                       'applied to heldout_test_v3; secondary, reported next to the fixed 0.5 threshold',
                  runs=per_run, pairs=pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
