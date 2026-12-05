"""Secondary analyses for a regime pair (fixed in PREREGISTRATION Deviation 4 amendment, before replicate results).

For each training seed of a learned/uniform pair on heldout_test_v2 (noise repeats averaged per plate first):
  1. primary delta (420 non-rear-thinning plates), the delta without rear pitting and rear pocket (300 plates),
     and per-family deltas;
  2. the delta including rear thinning (480 plates);
  3. predicted/true defect-voxel ratio of each arm (over-segmentation), on the 420 primary plates;
  4. mean validation L - U at matched training steps 1000-2100 (selection-free; from learning_curve.json), overall
     and without rear thinning;
and across seeds: the plate-level interval of the seed-averaged delta for the requested seed sets (the
confirmatory new-seed set and, labelled, the set including the selecting seed), plus a t interval over seed means.
Usage: python scripts/regime_secondary.py --learned R5_long4x_L --uniform R5_long4x_U --seeds 42 43 44
           --confirm-seeds 43 44 --out results/analysis/secondary_R5.json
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

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REAR = ('rear_pitting', 'rear_pocket')


def run_name(base, seed):
    return base if seed == 42 else f'{base}_s{seed}'


def per_plate(run):
    rows = list(csv.DictReader((ROOT / 'results' / 'test_v2' / run / 'per_plate.csv').open(encoding='utf-8')))
    acc, fam, ratio = {}, {}, {}
    for r in rows:
        if r['kind'] != 'positive':
            continue
        i = int(r['index'])
        acc.setdefault(i, []).append(float(r['iou_3d']))
        ratio.setdefault(i, []).append(float(r['predicted_voxels']) / float(r['defect_voxels']))
        fam[i] = r['family']
    key = [(r['kind'], r['index'], r['repeat'], r['noise_seed'], r['geometry_sha256']) for r in rows]
    return {i: float(np.mean(v)) for i, v in acc.items()}, fam, {i: float(np.mean(v)) for i, v in ratio.items()}, key


def ci(values):
    c = su.mean_ci([100 * v for v in values])
    return dict(n=c['n'], mean=round(c['mean'], 3), low=round(c['low'], 3), high=round(c['high'], 3))


def matched_steps(l_run, u_run, lo=1000, hi=2100):
    def load(run):
        curve = json.loads((ROOT / 'runs' / f'suite_{run}' / 'learning_curve.json').read_text(encoding='utf-8'))
        return {e['step']: e for e in curve if lo <= e['step'] <= hi and 'validation_iou' in e}
    L, U = load(l_run), load(u_run)
    steps = sorted(set(L) & set(U))
    d = [100 * (L[s]['validation_iou'] - U[s]['validation_iou']) for s in steps]

    def no_thin(e):
        fams = {k: v for k, v in e['validation_by_family'].items() if k != 'rear_thinning'}
        return sum(v['iou'] * v['count'] for v in fams.values()) / sum(v['count'] for v in fams.values())
    d_nt = [100 * (no_thin(L[s]) - no_thin(U[s])) for s in steps]
    return dict(steps=steps, mean=round(float(np.mean(d)), 3), negative=int(sum(x < 0 for x in d)),
                mean_without_rear_thinning=round(float(np.mean(d_nt)), 3), final_step_delta=round(d[-1], 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--learned', required=True)
    ap.add_argument('--uniform', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--confirm-seeds', type=int, nargs='*', default=None)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    per_seed, diffs = {}, {}
    for seed in args.seeds:
        l_run, u_run = run_name(args.learned, seed), run_name(args.uniform, seed)
        Lm, fam, Lr, kl = per_plate(l_run)
        Um, _, Ur, ku = per_plate(u_run)
        if kl != ku:
            raise SystemExit(f'seed {seed}: plate/noise plans differ between arms')
        d = {i: Lm[i] - Um[i] for i in Lm}
        diffs[seed] = (d, fam)
        prim = [i for i in d if fam[i] != 'rear_thinning']
        no_rear = [i for i in prim if fam[i] not in REAR]
        per_seed[seed] = dict(
            runs=[l_run, u_run],
            primary_420=ci([d[i] for i in prim]),
            without_rear_pitting_and_pocket_300=ci([d[i] for i in no_rear]),
            including_rear_thinning_480=ci(list(d.values())),
            per_family={f: ci([d[i] for i in d if fam[i] == f]) for f in sorted(set(fam.values()))},
            predicted_over_true_voxels=dict(learned=round(float(np.mean([Lr[i] for i in prim])), 4),
                                            uniform=round(float(np.mean([Ur[i] for i in prim])), 4)),
            validation_matched_steps=matched_steps(l_run, u_run))
        s = per_seed[seed]
        print(f"seed {seed}: primary {s['primary_420']['mean']:+.2f} [{s['primary_420']['low']:+.2f}, "
              f"{s['primary_420']['high']:+.2f}]  without rear pit/pocket {s['without_rear_pitting_and_pocket_300']['mean']:+.2f} "
              f"[{s['without_rear_pitting_and_pocket_300']['low']:+.2f}, {s['without_rear_pitting_and_pocket_300']['high']:+.2f}]  "
              f"incl thinning {s['including_rear_thinning_480']['mean']:+.2f}  pred/true L {s['predicted_over_true_voxels']['learned']:.3f} "
              f"U {s['predicted_over_true_voxels']['uniform']:.3f}  matched-step val {s['validation_matched_steps']['mean']:+.2f}")

    def pooled(seeds, label):
        fam = diffs[seeds[0]][1]
        idx = sorted(diffs[seeds[0]][0])
        avg = {i: float(np.mean([diffs[s][0][i] for s in seeds])) for i in idx}
        prim = [i for i in idx if fam[i] != 'rear_thinning']
        no_rear = [i for i in prim if fam[i] not in REAR]
        seed_means = [100 * float(np.mean([diffs[s][0][i] for i in prim])) for s in seeds]
        sc = su.mean_ci(seed_means) if len(seeds) > 1 else None
        out = dict(label=label, seeds=seeds, primary_420=ci([avg[i] for i in prim]),
                   without_rear_pitting_and_pocket_300=ci([avg[i] for i in no_rear]),
                   including_rear_thinning_480=ci(list(avg.values())),
                   per_seed_primary=[round(x, 3) for x in seed_means], all_seeds_positive=all(x > 0 for x in seed_means),
                   seed_level_ci95=None if sc is None else dict(mean=round(sc['mean'], 3), low=round(sc['low'], 3),
                                                                high=round(sc['high'], 3)))
        out['advantage_rule'] = bool(len(seeds) >= 2 and out['primary_420']['low'] > 0 and out['all_seeds_positive'])
        print(f"{label} {seeds}: primary {out['primary_420']['mean']:+.2f} [{out['primary_420']['low']:+.2f}, "
              f"{out['primary_420']['high']:+.2f}], without rear pit/pocket {out['without_rear_pitting_and_pocket_300']['mean']:+.2f} "
              f"[{out['without_rear_pitting_and_pocket_300']['low']:+.2f}, {out['without_rear_pitting_and_pocket_300']['high']:+.2f}], "
              f"seeds {out['per_seed_primary']}, advantage rule {out['advantage_rule']}")
        return out

    result = dict(learned=args.learned, uniform=args.uniform, per_seed=per_seed, pooled=[])
    if args.confirm_seeds:
        result['pooled'].append(pooled(args.confirm_seeds, 'confirmatory (new seeds only)'))
    if len(args.seeds) > 1:
        result['pooled'].append(pooled(args.seeds, 'all seeds (includes the selecting seed)'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
