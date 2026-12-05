"""Post hoc same-training-step contrast for N1 (50 mK camera noise). Exploratory; no decision role.

The pre-registered N1 result (+1.05 points, from analyze_suite.py confirm --panel test_v3) compares each arm at its
best-validation checkpoint. Best-of-22 selection favours the learned arm, so this script compares both arms at the
same training step instead: each learned arm is evaluated at the step of its seed's selected uniform checkpoint.

  seed 42: learned checkpoint at step 1,500  (results/posthoc_matched_step/N1_50mK_L_step1500)
           vs uniform selected at step 1,500 (results/test_v3/N1_50mK_U)
  seed 43: both arms were already selected at step 2,000 (results/test_v3/N1_50mK_{L,U}_s43)
  seed 44: learned checkpoint at step 1,700  (results/posthoc_matched_step/N1_50mK_L_s44_step1700)
           vs uniform selected at step 1,700 (results/test_v3/N1_50mK_U_s44)

Same plate set and statistics as analyze_suite.confirm: 420 main plates (rear thinning excluded), 3D IoU averaged
over the two noise repeats per plate, learned minus uniform per plate, averaged over seeds; 95% t interval over
plates, and a seed-level t interval over the three per-seed means (df 2).

Example
  python scripts/matched_step_contrast.py
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_suite as az  # noqa: E402
import stats_utils as su  # noqa: E402

RESULTS = ROOT / 'results'
PAIRS = {   # seed: (learned per-plate folder, uniform per-plate folder, common training step)
    42: (RESULTS / 'posthoc_matched_step' / 'N1_50mK_L_step1500', RESULTS / 'test_v3' / 'N1_50mK_U', 1500),
    43: (RESULTS / 'test_v3' / 'N1_50mK_L_s43', RESULTS / 'test_v3' / 'N1_50mK_U_s43', 2000),
    44: (RESULTS / 'posthoc_matched_step' / 'N1_50mK_L_s44_step1700', RESULTS / 'test_v3' / 'N1_50mK_U_s44', 1700),
}


def main():
    seed_diffs, seed_means, primary0 = [], [], None
    print('seed  step   learned  uniform  learned - uniform [95% CI over plates]')
    for seed, (l_dir, u_dir, step) in PAIRS.items():
        L, U = az.read_csv(l_dir / 'per_plate.csv'), az.read_csv(u_dir / 'per_plate.csv')
        key = lambda rows: [(r['kind'], r['index'], r['repeat'], r['noise_seed']) for r in rows]  # noqa: E731
        if key(L) != key(U):
            raise ValueError(f'seed {seed}: plates or noise seeds differ between arms')
        meta = {int(r['index']): r for r in L if r['kind'] == 'positive' and r['repeat'] == '0'}
        lm, um = az.per_plate_mean(L, 'iou_3d'), az.per_plate_mean(U, 'iou_3d')
        primary = sorted(i for i in lm if meta[i]['family'] not in az.PRIMARY_EXCLUDE)
        if len(primary) != az.EXPECTED_PRIMARY or (primary0 is not None and primary != primary0):
            raise ValueError(f'seed {seed}: unexpected plate set ({len(primary)} plates)')
        primary0 = primary
        d = np.array([lm[i] - um[i] for i in primary])
        ci = az.pp(su.mean_ci(d))
        seed_diffs.append(d)
        seed_means.append(ci['mean'])
        print(f'{seed:4d}  {step:5d}  {100*np.mean([lm[i] for i in primary]):7.2f}  {100*np.mean([um[i] for i in primary]):7.2f}'
              f'  {ci["mean"]:+.2f} [{ci["low"]:+.2f}, {ci["high"]:+.2f}]')
    avg = az.pp(su.mean_ci(np.mean(np.stack(seed_diffs), 0)))
    seed_level = az.pp(su.mean_ci(np.array(seed_means) / 100.0))
    print(f'mean over seeds: {avg["mean"]:+.2f} [{avg["low"]:+.2f}, {avg["high"]:+.2f}] (95% CI over {len(primary0)} plates); '
          f'seed-level t interval [{seed_level["low"]:+.2f}, {seed_level["high"]:+.2f}] (df {len(seed_means) - 1})')


if __name__ == '__main__':
    main()
