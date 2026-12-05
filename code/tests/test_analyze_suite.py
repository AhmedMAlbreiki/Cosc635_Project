"""Decision-rule tests for scripts/analyze_suite.py on synthetic per-plate CSVs with known answers."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analyze_suite as an  # noqa: E402

FAMILIES = ['buried_ellipsoid', 'buried_box', 'tilted_ellipsoid', 'dual_void',
            'rear_pocket', 'undercut', 'rear_thinning', 'rear_pitting']
FIELDS = ['kind', 'index', 'family', 'repeat', 'noise_seed', 'depth_mm', 'defect_voxels',
          'iou_3d', 'iou_2d', 'edge_fp', 'alarm_ge1', 'alarm_ge5']


def write_test(root, run, base, shift, per_family=10, healthy=6, repeats=2, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    d = root / 'results' / 'test_v2' / run
    d.mkdir(parents=True)
    with open(d / 'per_plate.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in range(repeats):
            for i in range(per_family * 8):
                v = base[i] + shift + noise * rng.standard_normal()
                w.writerow(dict(kind='positive', index=i, family=FAMILIES[i % 8], repeat=r, noise_seed=2_000_000_000 + 32 * i,
                                depth_mm=0.5 + (i % 3) * 0.6, defect_voxels=50 + i, iou_3d=v, iou_2d=v, edge_fp=0.05,
                                alarm_ge1='', alarm_ge5=''))
            for j in range(healthy):
                w.writerow(dict(kind='healthy', index=j, family='healthy', repeat=r, noise_seed=2_100_000_000 + 32 * j,
                                depth_mm='nan', defect_voxels=0, iou_3d='', iou_2d='', edge_fp='', alarm_ge1=0, alarm_ge5=0))


def write_census(root, per_family=10):
    d = root / 'results' / 'mask_census'
    d.mkdir(parents=True)
    with open(d / 'census_per_mask.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['panel', 'index', 'near_duplicate'])
        w.writeheader()
        for i in range(per_family * 8):
            w.writerow(dict(panel='heldout_test_v2', index=i, near_duplicate=str(i == 3)))


class ConfirmDecisions(unittest.TestCase):
    def run_case(self, shifts, noise=0.0):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            an.ROOT = root
            write_census(root)
            base = np.random.default_rng(1).uniform(0.6, 0.9, 80)
            seeds = [42, 43, 44][:len(shifts)]
            for s, shift in zip(seeds, shifts):
                suffix = '' if s == 42 else f'_s{s}'
                write_test(root, f'A0_reference_L{suffix}', base, shift, noise=noise, seed=s)
                write_test(root, f'A0_reference_U{suffix}', base, 0.0, noise=noise, seed=s + 100)
            return an.confirm('A0_reference_L', 'A0_reference_U', seeds, root / 'out', enforce_plan=False)

    def test_clear_advantage(self):
        r = self.run_case([0.02, 0.02, 0.02], noise=0.005)
        self.assertTrue(r['decision'].startswith('ADVANTAGE'))
        self.assertAlmostEqual(r['primary_seed_averaged']['mean'], 2.0, delta=0.2)
        self.assertEqual(r['primary_plates'], 70)          # rear_thinning excluded

    def test_identical_arms_equivalent(self):
        r = self.run_case([0.0, 0.0, 0.0], noise=0.002)
        self.assertTrue(r['decision'].startswith('EQUIVALENT'))

    def test_single_seed_never_advantage(self):
        r = self.run_case([0.03], noise=0.002)
        self.assertFalse(r['decision'].startswith('ADVANTAGE'))

    def test_mixed_seed_signs_not_advantage(self):
        r = self.run_case([0.03, 0.03, -0.01], noise=0.001)
        self.assertFalse(r['decision'].startswith('ADVANTAGE'))

    def test_clear_disadvantage(self):
        r = self.run_case([-0.02, -0.02], noise=0.004)
        self.assertTrue(r['decision'].startswith('DISADVANTAGE'))

    def test_healthy_alarms_and_sensitivity(self):
        r = self.run_case([0.0, 0.0], noise=0.002)
        h = r['per_seed'][42]['healthy_alarms']['learned']['alarm_ge1']
        self.assertEqual((h['k'], h['n']), (0, 12))
        self.assertEqual(r['sensitivity_excluding_near_duplicates']['n'], 69)


def write_validation(root, run, values):
    d = root / 'results' / 'validation' / run
    d.mkdir(parents=True)
    with open(d / 'per_plate.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['plate', 'family', 'iou_3d'])
        w.writeheader()
        for i, v in enumerate(values):
            w.writerow(dict(plate=i, family=FAMILIES[i % 8], iou_3d=v))


class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        an.ROOT = self.root
        self.base = np.random.default_rng(2).uniform(0.7, 0.9, 256)
        self.noise = lambda s: np.random.default_rng(s).normal(0, 0.002, 256)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gate_pass_fail_and_regime_not_carried(self):
        b = self.base
        write_validation(self.root, 'A0_reference_L', b - 0.01 + self.noise(1))
        write_validation(self.root, 'A0_reference_U', b + self.noise(2))
        write_validation(self.root, 'B1_history_L', b + 0.01 + self.noise(3))      # +2 pp vs A0 delta -> pass
        write_validation(self.root, 'B1_history_U', b + self.noise(4))
        write_validation(self.root, 'R1_6J_L', b + 0.05 + self.noise(5))           # big regime delta
        write_validation(self.root, 'R1_6J_U', b + self.noise(6))
        r = an.gates(self.root / 'out')
        self.assertTrue(r['experiments']['B1']['gate_pass'])
        self.assertEqual(r['carried_to_confirmation'], 'B1')
        self.assertNotIn('R1', r['experiments'])
        self.assertIn('R1', r['regimes_not_carried'])
        self.assertIn('B2', r['missing_or_incomplete'])

    def test_small_improvement_fails_gate(self):
        b = self.base
        write_validation(self.root, 'A0_reference_L', b - 0.01 + self.noise(1))
        write_validation(self.root, 'A0_reference_U', b + self.noise(2))
        write_validation(self.root, 'B1_history_L', b - 0.008 + self.noise(3))     # +0.2 pp only
        write_validation(self.root, 'B1_history_U', b + self.noise(4))
        r = an.gates(self.root / 'out')
        self.assertFalse(r['experiments']['B1']['gate_pass'])
        self.assertEqual(r['carried_to_confirmation'], 'A0')

    def test_tuning_compares_best_trial_of_each_arm(self):
        b = self.base
        write_validation(self.root, 'A0_reference_L', b - 0.01 + self.noise(1))
        write_validation(self.root, 'A0_reference_U', b + self.noise(2))
        write_validation(self.root, 'B2_heaterlr_L', b - 0.02 + self.noise(3))     # worse trial for L
        write_validation(self.root, 'B2_tune_U', b + 0.01 + self.noise(4))         # better trial for U
        r = an.gates(self.root / 'out')
        e = r['experiments']['B2']
        self.assertEqual((e['learned_run'], e['uniform_run']), ('A0_reference_L', 'B2_tune_U'))
        self.assertFalse(e['gate_pass'])


class DepthBins(unittest.TestCase):
    def test_preregistered_edges(self):
        self.assertEqual(an.depth_bin('0.0'), '0.0-0.75 mm')
        self.assertEqual(an.depth_bin('0.75'), '0.0-0.75 mm')
        self.assertEqual(an.depth_bin('0.9375'), '0.75-1.5 mm')
        self.assertEqual(an.depth_bin('1.5'), '0.75-1.5 mm')
        self.assertEqual(an.depth_bin('1.6875'), '1.5-99.0 mm')
        self.assertEqual(an.depth_bin('nan'), 'n/a')


if __name__ == '__main__':
    unittest.main()
