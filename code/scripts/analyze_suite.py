"""Pre-registered analysis of the matched learned-vs-uniform suite (docs/PREREGISTRATION.md).

  gates   : validation-panel paired comparisons for each experiment pair and the gate decisions
            python scripts/analyze_suite.py gates --out results/analysis
  confirm : primary/secondary analysis on heldout_test_v2
            python scripts/analyze_suite.py confirm --learned A0_reference_L --uniform A0_reference_U --seeds 42 43 44
            (seed 42 runs use the base name; other seeds use <name>_s<seed>, e.g. A0_reference_L_s43)
            --panel test_v3 (Deviation 6): the same analysis on heldout_test_v3 (scripts/evaluate_v3.py,
            results/test_v3/<run>/; census from scripts/v3_disjointness.py), written to
            confirm_test_v3_<L>__vs__<U>.json. Every run's results/test_v3/<run>/summary.json must name the run's
            preregistered checkpoint (scripts/preregistered_checkpoint.py: <run>_final at step training.max_steps
            for N2/N3, else <run>_selected), otherwise the analysis stops. The default --panel test_v2 is unchanged.

Per-plate CSVs are produced by scripts/evaluate.py (validation) and scripts/evaluate_v2.py (test_v2) under
results/validation/<run>/ and results/test_v2/<run>/. Differences are always learned minus uniform (L - U),
in IoU units internally and reported in percentage points (pp).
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

if hasattr(sys.stdout, 'reconfigure'):          # Windows consoles default to cp1252 (no Δ, ±)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PAIRS = {  # general single-change experiments: name -> (learned run, uniform run)
    'A0': ('A0_reference_L', 'A0_reference_U'),
    'B1': ('B1_history_L', 'B1_history_U'),
    'B3': ('B3_earlypass_L', 'B3_earlypass_U'),
}
# Equal tuning opportunity: each arm gets one extra learning-rate trial; each arm's better trial (by its own
# validation mean) is compared. This replaces pairing L's tuned run against U's tuned run directly.
TUNING = {'B2': (('A0_reference_L', 'B2_heaterlr_L'), ('A0_reference_U', 'B2_tune_U'))}
TIER1 = ('B1', 'B2')  # preregistered Tier 1 changes; B3 is optional and reported if run
REGIMES = {  # resource regimes: reported as regime-specific deltas, never carried to the general confirmation
    'R1': ('R1_6J_L', 'R1_6J_U'),
    'R2': ('R2_50mK_L', 'R2_50mK_U'),
    'R3': ('R3_3pass_L', 'R3_3pass_U'),
    # added 3 Dec 2026 at the user's request (Deviation 3): specimen size and heating period
    'R4': ('R4_70mm_L', 'R4_70mm_U'),
    'R5': ('R5_long4x_L', 'R5_long4x_U'),
    'R6': ('R6_long9x_L', 'R6_long9x_U'),
    'R7': ('R7_70mm_long4x_L', 'R7_70mm_long4x_U'),
}
# Heating extensions (Deviation 5 and amendment): exploratory, seed 42, each against its preregistered primary
# comparator; never gated or carried.
EXPLORATORY = {
    'X1': ('X1_amp3_L', 'A0_reference_L'),            # amplified learned pattern vs learned (local-optimum question)
    'X2': ('X2_temporal_open_L', 'A0_reference_U'),   # open-loop temporal vs uniform
    'X3': ('X3_temporal_closed_L', 'A0_reference_U'), # closed-loop temporal vs uniform
    'X4': ('X4_spatiotemporal_L', 'A0_reference_L'),  # spatiotemporal vs spatial learned (temporal increment)
}
GATE_PP = 0.5
EQUIVALENCE_PP = 0.5
PRIMARY_EXCLUDE = {'rear_thinning'}
DEPTH_BINS = ((0.0, 0.75), (0.75, 1.5), (1.5, 99.0))   # preregistered: <=0.75, (0.75, 1.5], >1.5 mm
EXPECTED_PRIMARY, EXPECTED_REPEATS = 420, 2
# Test panels for `confirm`: results folder, geometry namespace, mask census (near-duplicate screen), output prefix,
# and (v3 only) the noise-seed bands every row must fall in (scripts/evaluate_v3.py). test_v2 is the default and
# its behaviour is unchanged.
PANELS = {
    'test_v2': dict(directory='test_v2', namespace='heldout_test_v2', census=('mask_census', 'census_per_mask.csv'),
                    prefix='', noise_bands=None),
    'test_v3': dict(directory='test_v3', namespace='heldout_test_v3', census=('test_v3', 'census_per_mask.csv'),
                    prefix='test_v3_', noise_bands=dict(positive=(2_200_000_000, 2_300_000_000),
                                                        healthy=(2_300_000_000, 2_400_000_000))),
}


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def pp(ci):
    return {k: (v * 100 if k in ('mean', 'sd', 'se', 'low', 'high') else v) for k, v in ci.items()}


def validation_iou(run):
    rows = read_csv(ROOT / 'results' / 'validation' / run / 'per_plate.csv')
    return {int(r['plate']): float(r['iou_3d']) for r in rows}, {int(r['plate']): r['family'] for r in rows}


def _have(run):
    return (ROOT / 'results' / 'validation' / run / 'per_plate.csv').exists()


def _pair_entry(l, u):
    L, _ = validation_iou(l)
    U, _ = validation_iou(u)
    if set(L) != set(U):
        raise ValueError(f'{l} vs {u}: plate sets differ')
    plates = sorted(L)
    return dict(learned_run=l, uniform_run=u, plates=plates, delta=np.array([L[p] - U[p] for p in plates]),
                L=float(np.mean([L[p] for p in plates])), U=float(np.mean([U[p] for p in plates])))


def gate_decision(delta_x, delta_a0):
    """Preregistered gate: mean(delta_X - delta_A0) >= GATE_PP and paired 95% CI lower bound > 0 (pp)."""
    dd = pp(su.mean_ci(np.asarray(delta_x) - np.asarray(delta_a0)))
    return dd, bool(dd['mean'] >= GATE_PP and dd['low'] > 0)


def gates(out):
    entries, missing = {}, []
    for name, (l, u) in PAIRS.items():
        if _have(l) and _have(u):
            entries[name] = _pair_entry(l, u)
        else:
            missing.append(name)
    for name, (ls, us) in TUNING.items():
        if all(_have(r) for r in ls + us):
            best_l = max(ls, key=lambda r: np.mean(list(validation_iou(r)[0].values())))
            best_u = max(us, key=lambda r: np.mean(list(validation_iou(r)[0].values())))
            entries[name] = dict(_pair_entry(best_l, best_u), tuning_trials=dict(learned=list(ls), uniform=list(us)))
        else:
            missing.append(name)
    regimes = {}
    for name, (l, u) in REGIMES.items():
        if _have(l) and _have(u):
            e = _pair_entry(l, u)
            regimes[name] = dict(learned_run=l, uniform_run=u, learned=e['L'] * 100, uniform=e['U'] * 100,
                                 delta=pp(su.mean_ci(e['delta'])))
        else:
            missing.append(name)
    exploratory = {}
    for name, (x, c) in EXPLORATORY.items():
        if _have(x) and _have(c):
            e = _pair_entry(x, c)
            exploratory[name] = dict(run=x, comparator=c, run_iou=e['L'] * 100, comparator_iou=e['U'] * 100,
                                     delta=pp(su.mean_ci(e['delta'])))
        else:
            missing.append(name)
    if 'A0' not in entries:
        raise SystemExit('A0 validation results missing')
    base = entries['A0']
    report = {}
    for name, a in entries.items():
        entry = dict(learned_run=a['learned_run'], uniform_run=a['uniform_run'],
                     learned=a['L'] * 100, uniform=a['U'] * 100, delta=pp(su.mean_ci(a['delta'])))
        if 'tuning_trials' in a:
            entry['tuning_trials'] = a['tuning_trials']
        if name != 'A0':
            if a['plates'] != base['plates']:
                raise ValueError('validation plate sets differ from A0')
            entry['delta_minus_A0'], entry['gate_pass'] = gate_decision(a['delta'], base['delta'])
        report[name] = entry
    passing = [n for n, e in report.items() if e.get('gate_pass')]
    carried = max(passing, key=lambda n: report[n]['delta']['mean']) if passing else 'A0'
    final = not [n for n in TIER1 if n in missing]   # the carried choice is final only once every Tier 1 gate is decided
    result = dict(rule=f'pass iff mean(delta_X - delta_A0) >= {GATE_PP} pp and paired 95% CI low > 0 '
                       '(validation, 256 plates; single training run per arm, so CIs reflect plate variation only)',
                  experiments=report, regimes_not_carried=regimes,
                  exploratory_heating_not_carried=exploratory, missing_or_incomplete=missing,
                  passing=passing, carried_to_confirmation=carried, carried_is_final=final,
                  carried_runs=dict(learned=report[carried]['learned_run'], uniform=report[carried]['uniform_run']))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gates.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    lines = ['| Experiment | Learned run / Uniform run | Learned val 3D IoU | Uniform val 3D IoU | Δ L−U (pp) [95% CI] | Δ − Δ_A0 (pp) [95% CI] | Gate |',
             '|---|---|---|---|---|---|---|']
    for n, e in report.items():
        d, dd = e['delta'], e.get('delta_minus_A0')
        lines.append(f"| {n} | {e['learned_run']} / {e['uniform_run']} | {e['learned']:.2f} | {e['uniform']:.2f} | "
                     f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}] | "
                     + (f"{dd['mean']:+.2f} [{dd['low']:+.2f}, {dd['high']:+.2f}] | {'PASS' if e['gate_pass'] else 'fail'} |" if dd else '— | reference |'))
    for n, e in regimes.items():
        d = e['delta']
        lines.append(f"| {n} (regime) | {e['learned_run']} / {e['uniform_run']} | {e['learned']:.2f} | {e['uniform']:.2f} | "
                     f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}] | — | not carried |")
    for n, e in exploratory.items():
        d = e['delta']
        lines.append(f"| {n} (heating, exploratory) | {e['run']} / {e['comparator']} | {e['run_iou']:.2f} | {e['comparator_iou']:.2f} | "
                     f"{d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}] | — | not carried |")
    if exploratory:
        lines.append('')
        lines.append('Heating rows (X): the columns hold the X run and its preregistered comparator; Δ = X − comparator.')
    if missing:
        lines.append('')
        lines.append(f'Not available (not run, failed or not yet evaluated): {", ".join(missing)}')
    lines.append('')
    lines.append(f'Carried to confirmation: **{carried}** ({result["carried_runs"]["learned"]} vs {result["carried_runs"]["uniform"]})'
                 + ('' if final else f' - PROVISIONAL: Tier 1 gate(s) not yet decided: {", ".join(n for n in TIER1 if n in missing)}'))
    (out / 'gates.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return result


def depth_bin(value):
    """Preregistered depth strata: [0, 0.75], (0.75, 1.5], (1.5, inf) mm below the heated face."""
    if value in ('', 'nan') or value is None or np.isnan(float(value)):
        return 'n/a'
    d = float(value)
    for a, b in DEPTH_BINS:
        if (d >= a if a == 0.0 else d > a) and d <= b:
            return f'{a}-{b} mm'
    raise ValueError(d)


def load_test(run, panel='test_v2'):
    return read_csv(ROOT / 'results' / PANELS[panel]['directory'] / run / 'per_plate.csv')


def check_evaluated_checkpoint(run, panel):
    """test_v3: results/test_v3/<run>/summary.json must name the run's preregistered checkpoint (ValueError
    otherwise); returns the expectation (None for test_v2, which is unchanged, or runs without a suite config)."""
    if panel == 'test_v2':
        return None
    folder = ROOT / 'results' / PANELS[panel]['directory'] / run
    return prereg.check(run, prereg.read_summary(folder), code_root=ROOT, where=str(folder))


def check_noise_bands(rows, panel, run):
    """v3: every row's noise seed lies in its panel band (catches a v2 CSV copied into results/test_v3)."""
    bands = PANELS[panel]['noise_bands']
    if bands is None:
        return
    for r in rows:
        low, high = bands[r['kind']]
        if not low <= int(r['noise_seed']) < high:
            raise ValueError(f'{run}: {r["kind"]} plate {r["index"]} noise seed {r["noise_seed"]} outside the '
                             f'{panel} band [{low}, {high})')


def per_plate_mean(rows, key, kind='positive'):
    """Average a metric over noise repeats for each plate index."""
    acc = {}
    for r in rows:
        if r['kind'] == kind and r[key] != '':
            acc.setdefault(int(r['index']), []).append(float(r[key]))
    return {i: float(np.mean(v)) for i, v in acc.items()}


def confirm(l_name, u_name, seeds, out, enforce_plan=True, panel='test_v2'):
    config = f'{l_name}__vs__{u_name}'
    spec = PANELS[panel]
    census_path = ROOT / 'results' / Path(*spec['census'])
    if panel != 'test_v2' and not census_path.exists():
        raise SystemExit(f'{census_path} missing: run scripts/v3_disjointness.py first (near-duplicate census)')
    census = {int(r['index']): r for r in read_csv(census_path) if r['panel'] == spec['namespace']}
    per_seed, seed_diffs = {}, []
    meta = None
    evaluated = {}
    for seed in seeds:
        suffix = '' if seed == 42 else f'_s{seed}'
        for run in (f'{l_name}{suffix}', f'{u_name}{suffix}'):
            evaluated[run] = check_evaluated_checkpoint(run, panel)
        L, U = load_test(f'{l_name}{suffix}', panel), load_test(f'{u_name}{suffix}', panel)
        check_noise_bands(L, panel, f'{l_name}{suffix}')
        check_noise_bands(U, panel, f'{u_name}{suffix}')
        keyL = [(r['kind'], r['index'], r['repeat'], r['noise_seed']) for r in L]
        keyU = [(r['kind'], r['index'], r['repeat'], r['noise_seed']) for r in U]
        if keyL != keyU:
            raise ValueError(f'seed {seed}: plate/noise plans differ between arms')
        if meta is None:
            meta = {int(r['index']): r for r in L if r['kind'] == 'positive' and r['repeat'] == '0'}
        metrics = {}
        for key in ('iou_3d', 'iou_2d', 'edge_fp'):
            lm, um = per_plate_mean(L, key), per_plate_mean(U, key)
            metrics[key] = (lm, um)
        primary = sorted(i for i in metrics['iou_3d'][0] if meta[i]['family'] not in PRIMARY_EXCLUDE)
        reps = {}
        for r in L:
            if r['kind'] == 'positive':
                reps[int(r['index'])] = reps.get(int(r['index']), 0) + 1
        if enforce_plan and (len(primary) != EXPECTED_PRIMARY or set(reps.values()) != {EXPECTED_REPEATS}):
            raise ValueError(f'seed {seed}: plan deviates from preregistration '
                             f'({len(primary)} primary plates, repeats {sorted(set(reps.values()))})')
        d = np.array([metrics['iou_3d'][0][i] - metrics['iou_3d'][1][i] for i in primary])
        seed_diffs.append(d)
        healthy = {}
        for arm, rows in (('learned', L), ('uniform', U)):
            hr = [r for r in rows if r['kind'] == 'healthy']
            # One pristine geometry observed under len(hr) independent camera-noise realizations:
            # the rate is per noise realization of that plate, not per independent specimen geometry.
            healthy[arm] = {k: su.wilson(sum(int(r[k]) for r in hr), len(hr)) for k in ('alarm_ge1', 'alarm_ge5')}
            healthy[arm]['unit'] = 'noise realizations of one pristine geometry'
        per_seed[seed] = dict(primary_n=len(primary), learned=float(np.mean([metrics['iou_3d'][0][i] for i in primary])) * 100,
                              uniform=float(np.mean([metrics['iou_3d'][1][i] for i in primary])) * 100,
                              delta=pp(su.mean_ci(d)),
                              secondary={k: dict(learned=float(np.mean([metrics[k][0][i] for i in primary])) * 100,
                                                 uniform=float(np.mean([metrics[k][1][i] for i in primary])) * 100,
                                                 delta=pp(su.mean_ci([metrics[k][0][i] - metrics[k][1][i] for i in primary])))
                                         for k in ('iou_2d', 'edge_fp')},
                              rear_thinning=pp(su.mean_ci([metrics['iou_3d'][0][i] - metrics['iou_3d'][1][i]
                                                           for i in metrics['iou_3d'][0] if meta[i]['family'] == 'rear_thinning'])),
                              healthy_alarms=healthy, metrics=metrics, primary=primary)
    primary = per_seed[seeds[0]]['primary']
    avg = np.mean(np.stack(seed_diffs), 0)                        # seed-averaged per-plate difference
    ci95 = pp(su.mean_ci(avg, 0.95))
    eq = su.tost(avg * 100, EQUIVALENCE_PP)
    seed_means = [per_seed[s]['delta']['mean'] for s in seeds]
    # Seed-level interval (training-run variability): t interval over per-seed mean differences, df = k-1.
    seed_level = pp(su.mean_ci(np.array(seed_means) / 100.0)) if len(seeds) >= 2 else None
    flags = dict(advantage=bool(len(seeds) >= 2 and ci95['low'] > 0 and all(m > 0 for m in seed_means)),
                 disadvantage=bool(ci95['high'] < 0 and all(m < 0 for m in seed_means)),
                 equivalent_geometry_level=bool(eq['equivalent']),
                 seed_level_ci_excludes_zero=bool(seed_level is not None and (seed_level['low'] > 0 or seed_level['high'] < 0)))
    if flags['advantage']:
        decision = 'ADVANTAGE (learned > uniform)'
    elif flags['disadvantage']:
        decision = 'DISADVANTAGE (learned < uniform)'
    elif flags['equivalent_geometry_level']:
        decision = 'EQUIVALENT within ±0.5 pp' + ('' if len(seeds) >= 3 else ' (geometry-level only; <3 seeds)')
    else:
        decision = 'INCONCLUSIVE'
    if len(seeds) < 2 and not decision.startswith(('EQUIVALENT', 'INCONCLUSIVE')):
        decision += ' [single training seed: provisional]'
    elif len(seeds) == 2 and decision.startswith(('ADVANTAGE', 'DISADVANTAGE')):
        decision += ' [2 seeds: seed-level uncertainty not estimable with confidence]'

    def strata(fn, labels):
        res = {}
        for lab in labels:
            idx = [k for k, i in enumerate(primary) if fn(i) == lab]
            if idx:
                res[lab] = dict(n=len(idx), **{k: v for k, v in pp(su.mean_ci(avg[idx])).items() if k in ('mean', 'low', 'high')})
        return res

    depth = lambda i: depth_bin(meta[i].get('depth_mm_equivalent', meta[i]['depth_mm']))  # equivalent-plate mm (Deviation 3)
    vox = np.array([int(meta[i]['defect_voxels']) for i in primary])
    t1, t2 = np.quantile(vox, [1 / 3, 2 / 3])
    size = lambda i: 'small' if int(meta[i]['defect_voxels']) <= t1 else ('medium' if int(meta[i]['defect_voxels']) <= t2 else 'large')
    families = sorted({meta[i]['family'] for i in primary})
    no_dup = [k for k, i in enumerate(primary) if census[i]['near_duplicate'] != 'True']
    result = dict(config=config, learned_run=l_name, uniform_run=u_name, seeds=seeds, primary_plates=len(primary),
                  decision=decision, flags=flags, seed_level_ci95=seed_level,
                  primary_seed_averaged=ci95, tost=dict(eq, ci_low=eq['ci_low'], ci_high=eq['ci_high'], units='pp'),
                  per_seed={s: {k: v for k, v in e.items() if k not in ('metrics', 'primary')} for s, e in per_seed.items()},
                  per_family=strata(lambda i: meta[i]['family'], families),
                  depth_strata=strata(depth, [f'{a}-{b} mm' for a, b in DEPTH_BINS]),
                  size_strata=dict(tertile_voxels=[float(t1), float(t2)], **strata(size, ['small', 'medium', 'large'])),
                  sensitivity_excluding_near_duplicates={k: v for k, v in pp(su.mean_ci(avg[no_dup])).items()
                                                         if k in ('n', 'mean', 'low', 'high')})
    if panel != 'test_v2':
        result = dict(panel=spec['namespace'], **result,
                      evaluated_checkpoints={r: (dict(role=e['role'], folder=e['folder'], step=e['step']) if e else
                                                 'no suite config: not checked') for r, e in evaluated.items()})
    out.mkdir(parents=True, exist_ok=True)
    (out / f'confirm_{spec["prefix"]}{l_name}__vs__{u_name}.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8', newline=None if panel == 'test_v2' else '')
    print(json.dumps({k: result[k] for k in ('decision', 'primary_seed_averaged', 'tost')}, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gates')
    g.add_argument('--out', type=Path, default=ROOT / 'results' / 'analysis')
    c = sub.add_parser('confirm')
    c.add_argument('--learned', required=True, help='learned-arm run base name, e.g. A0_reference_L')
    c.add_argument('--uniform', required=True, help='uniform-arm run base name, e.g. A0_reference_U')
    c.add_argument('--seeds', type=int, nargs='+', required=True)
    c.add_argument('--out', type=Path, default=ROOT / 'results' / 'analysis')
    c.add_argument('--panel', choices=sorted(PANELS), default='test_v2',
                   help='test panel (default test_v2; test_v3 = Deviation 6 fresh panel)')
    args = ap.parse_args()
    if args.cmd == 'gates':
        gates(args.out)
    else:
        confirm(args.learned, args.uniform, args.seeds, args.out, panel=args.panel)


if __name__ == '__main__':
    main()
