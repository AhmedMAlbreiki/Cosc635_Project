"""Fresh test panel heldout_test_v3 (Deviation 6), plus a validation mode for threshold calibration.

The test panel is scripts/evaluate_v2.py with a new namespace and new noise bases, nothing else:
  * geometry namespace 'heldout_test_v3'; camera-noise seeds from 2,200,000,000 (positives) and 2,300,000,000
    (healthy), repeat stride 50,000,000 as in v2 (seed bands: see SEED BANDS below and tests/test_evaluate_v3.py);
  * the same plan (--per-family 60 per family, --healthy 60, --noise-repeats 2), the same per-plate columns and the
    same summary.json keys as v2, so scripts/analyze_suite.py confirm --panel test_v3 reads it unchanged.
Additions (pre-specified secondary, threshold calibration):
  * per plate, 3D IoU, 2D IoU and predicted voxel count at every threshold of the grid 0.30, 0.35, ..., 0.70
    (columns iou_3d_t030 ... iou_3d_t070, iou_2d_t030 ..., predicted_voxels_t030 ...), next to the unchanged
    v2 columns at the checkpoint's own threshold (0.5);
  * --split validation: the training worker's validation panel for the checkpoint's seed (plates 0..255 of split
    'validation', noise seed seed + 10,000,000 + 32 i, heat seed seed + 20,000,000 + batch start, exactly as
    scripts/evaluate.py --split validation and the worker), with the same columns; with --batch 8 (the worker's
    physical batch) it reproduces the stored validation IoU. Used by scripts/threshold_calibration.py.
  * both runtime extensions are installed from their sidecars before the model is built:
    heating_ext.install_for_checkpoint (heating_extension.json) and model_ext.install_for_checkpoint
    (model_extension.json; e.g. the widened reconstructor of N2). Without sidecars both are no-ops.

  * --split smoke: a SCRATCH panel for smoke tests of this script (geometry namespace 'smoke_v3_scratch', noise seeds
    from 3.5e9 / 3.6e9, outside every panel and training band), same plan structure and columns as test_v3.

Run the full v3 panel only after every Deviation 6 checkpoint is frozen (preregistration). Guards:
  * --split test_v3 runs only the full preregistered plan (no --limit; --per-family 60, --healthy 60,
    --noise-repeats 2). Smoke tests use --split smoke or --split validation, never the v3 panel.
  * an --out folder results/test_v3/<run> or results/validation_v3/<run> of a suite run must be evaluated from that
    run's preregistered checkpoint (scripts/preregistered_checkpoint.py): <run>_final at step training.max_steps for
    configs with _suite.export_final (N2, N3), else <run>_selected. summary.json records checkpoint_role.

SEED BANDS (each plate consumes noise seeds s .. s+31 at most; plates are 32 apart):
  training      seed + 32 (step * 1024 + i)          <  7.0e7   (2,100 steps; resumes restart at step 0)
  validation    seed + 1e7 + 32 i, i < 256            ~ 1.0e7 .. 1.001e7
  v1            1.0e9 + 32 i (+ heat 1.02e9 + start)  1.0e9 .. 1.021e9
  v2 positive   2.0e9 + r 5e7 + 32 i, r < 2, i < 480  2.0e9 .. 2.0500154e9
  v2 healthy    2.1e9 + r 5e7 + 32 j, r < 2, j < 60   2.1e9 .. 2.1500019e9
  v3 positive   2.2e9 + r 5e7 + 32 i                  2.2e9 .. 2.2500154e9
  v3 healthy    2.3e9 + r 5e7 + 32 j                  2.3e9 .. 2.3500019e9
  diagnostic    3.0e9 + 32 i                          >= 3.0e9
  smoke         3.5e9 / 3.6e9 + r 5e7 + 32 i          3.5e9 .. 3.65e9 (scratch, namespace smoke_v3_scratch)
torch.Generator.manual_seed takes 64-bit seeds, so seeds above 2**31 are not folded (v2 healthy already used them).

Examples (the evaluated model: <run>_selected for A0 and N1, <run>_final for N2 and N3)
  python scripts/evaluate_v3.py --checkpoint models/suite/A0_reference_L_selected/checkpoint.json \
      --out results/test_v3/A0_reference_L
  python scripts/evaluate_v3.py --checkpoint models/suite/N2_wide_L_final/checkpoint.json \
      --out results/test_v3/N2_wide_L
  python scripts/evaluate_v3.py --split validation --checkpoint models/suite/N2_wide_L_final/checkpoint.json \
      --out results/validation_v3/N2_wide_L
  python scripts/evaluate_v3.py --split smoke --per-family 2 --healthy 2 \
      --checkpoint models/suite/A0_reference_L_selected/checkpoint.json --out <scratch folder>
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
sys.path.insert(0, str(ROOT / 'scripts'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402
from evaluate import band_kernel, plate_metrics, BAND_MM  # noqa: E402  (unchanged metric definitions)
import evaluate_v2 as v2  # noqa: E402  (geometry descriptors and repeat stride reused unchanged)
import preregistered_checkpoint as prereg  # noqa: E402
from threshold_calibration import THRESHOLDS, column  # noqa: E402

SPLIT = 'heldout_test_v3'
NOISE_BASE = 2_200_000_000
HEALTHY_NOISE_BASE = 2_300_000_000
REPEAT_STRIDE = v2.REPEAT_STRIDE            # 50,000,000
VALIDATION_NOISE_OFFSET = 10_000_000        # training worker: seed + 1e7 + 32 i
VALIDATION_HEAT_OFFSET = 20_000_000         # training worker: seed + start + 2e7 (unused by closed-loop heating)
MODEL_SIDECAR = 'model_extension.json'
SMOKE_SPLIT = 'smoke_v3_scratch'            # scratch panel for smoke tests (never the v3 panel)
SMOKE_NOISE_BASE = 3_500_000_000
SMOKE_HEALTHY_NOISE_BASE = 3_600_000_000
FULL_PLAN = dict(per_family=60, healthy=60, noise_repeats=2)     # preregistered v3 plan (as v2)
GUARDED_RESULTS = {'test_v3': 'test_v3', 'validation_v3': 'validation'}   # results/<folder>/<run> -> split


def guard(args, manifest, root=ROOT):
    """Refuse v3 smoke runs and result folders filled from a checkpoint other than the run's preregistered one."""
    if args.split == 'test_v3':
        plan = dict(per_family=args.per_family, healthy=args.healthy, noise_repeats=args.noise_repeats)
        if args.limit or plan != FULL_PLAN:
            raise SystemExit(f'--split test_v3 runs only the full preregistered plan {FULL_PLAN} without --limit '
                             f'(got {plan}, limit {args.limit}); smoke tests: --split smoke or --split validation')
    out = args.out.resolve()
    if out.parent.parent == (root / 'results').resolve() and out.parent.name in GUARDED_RESULTS:
        if GUARDED_RESULTS[out.parent.name] != args.split:
            raise SystemExit(f'{out}: results/{out.parent.name} holds --split {GUARDED_RESULTS[out.parent.name]} only')
        pseudo = dict(checkpoint=str(args.checkpoint), checkpoint_role=prereg.role_of(args.checkpoint),
                      checkpoint_step=manifest['step'], checkpoint_sha256=manifest['sha256'])
        try:
            prereg.check(out.name, pseudo, code_root=root, where=str(out))
        except ValueError as error:
            raise SystemExit(str(error))


def plate_list(families, per_family, healthy, repeats, noise_base=NOISE_BASE, healthy_base=HEALTHY_NOISE_BASE,
               stride=REPEAT_STRIDE):
    """evaluate_v2.plate_list with the bases as parameters (with v2's bases it returns v2's plan exactly)."""
    plan = []
    n_pos = per_family * len(families)
    for r in range(repeats):
        for i in range(n_pos):          # engine maps index i to family i % len(families)
            plan.append(dict(kind='positive', index=i, family=families[i % len(families)], repeat=r,
                             noise_seed=noise_base + r * stride + 32 * i))
        for j in range(healthy):
            plan.append(dict(kind='healthy', index=j, family='healthy', repeat=r,
                             noise_seed=healthy_base + r * stride + 32 * j))
    seeds = [p['noise_seed'] for p in plan]
    if len(set(seeds)) != len(seeds):
        raise ValueError('noise seeds collide; use at most 2 repeats with these bases (preregistered: 2)')
    if any(not noise_base <= p['noise_seed'] < healthy_base for p in plan if p['kind'] == 'positive'):
        raise ValueError('positive noise seeds leave their band [noise_base, healthy_base)')
    return plan


def validation_plan(config):
    """The training worker's validation panel for this checkpoint's seed (scripts/evaluate.py --split validation)."""
    seed = config['training']['seed']
    families = config['defects']['families']
    return [dict(kind='positive', index=i, family=families[i % len(families)], repeat=0,
                 noise_seed=seed + VALIDATION_NOISE_OFFSET + 32 * i)
            for i in range(config['training']['validation_samples'])]


def threshold_metrics(probability, target, thresholds=THRESHOLDS):
    """Per plate 3D IoU, 2D (footprint) IoU and predicted voxels at each threshold; same IoU definitions as
    evaluate.plate_metrics (empty union counts as IoU 1)."""
    truth = target.bool()
    t2 = truth.any(1)
    out = {}
    for t in thresholds:
        pred = probability >= t
        inter = (pred & truth).flatten(1).sum(1).float()
        union = (pred | truth).flatten(1).sum(1).float()
        p2 = pred.any(1)
        inter2 = (p2 & t2).flatten(1).sum(1).float()
        union2 = (p2 | t2).flatten(1).sum(1).float()
        out[column('iou_3d', t)] = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union)).tolist()
        out[column('iou_2d', t)] = torch.where(union2 > 0, inter2 / union2.clamp_min(1), torch.ones_like(union2)).tolist()
        out[column('predicted_voxels', t)] = pred.flatten(1).sum(1).tolist()
    return out


def install_extensions(checkpoint):
    """Install heating_ext and model_ext from their sidecars (both no-ops without one). Must run before the
    Experiment is built. model_ext is imported lazily; its absence is an error only if a sidecar needs it.
    Also installs the batched AITCC camera (scripts/camera_ext.py, Deviation 8; no effect for other camera kinds)."""
    import camera_ext
    camera_ext.install()
    import heating_ext
    heating = heating_ext.install_for_checkpoint(checkpoint)
    sidecar = Path(checkpoint).parent / MODEL_SIDECAR
    try:
        import model_ext
    except ModuleNotFoundError as error:
        if error.name != 'model_ext':
            raise
        if sidecar.exists():
            raise SystemExit(f'{sidecar} exists but scripts/model_ext.py is not available: '
                             'the checkpoint needs its model extension (e.g. widened reconstructor) to be rebuilt')
        return heating, None
    if getattr(model_ext, 'SIDECAR', MODEL_SIDECAR) != MODEL_SIDECAR:
        raise SystemExit(f'model_ext.SIDECAR is {model_ext.SIDECAR!r}, expected {MODEL_SIDECAR!r}')
    return heating, model_ext.install_for_checkpoint(checkpoint)


def _mean(values):
    return float(np.mean(values)) if values else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', choices=('test_v3', 'validation', 'smoke'), default='test_v3',
                    help="test_v3: heldout_test_v3 panel (default; full plan only); validation: the worker's "
                         "validation panel; smoke: scratch panel for smoke tests")
    ap.add_argument('--per-family', type=int, default=60)
    ap.add_argument('--healthy', type=int, default=60)
    ap.add_argument('--noise-repeats', type=int, default=2)
    ap.add_argument('--batch', type=int, default=8, help='plates per batch (every suite evaluation used 8)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=None, help='smoke test: first N plan entries only')
    args = ap.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    guard(args, manifest)
    config = validate_config(manifest['config'])
    config['training']['device'] = args.device
    config['training']['resume_checkpoint'] = ''
    torch.manual_seed(config['training']['seed'])
    heating_extension, model_extension = install_extensions(args.checkpoint)
    experiment = core.Experiment(config, lambda: None)
    core.load_checkpoint(experiment, args.checkpoint, manifest=manifest)
    condition = config['heating']['closed_loop_strategy']

    sim = config['simulator']
    spacing = (sim['thickness_mm'] / sim['nz'], sim['height_mm'] / sim['nxy'], sim['width_mm'] / sim['nxy'])
    # Equivalent-plate scaling of similarity regimes (Deviation 3), exactly as evaluate_v2 (k = 1 for 3 mm runs).
    k = 3.0 / sim['thickness_mm']
    reference_spacing = (3.0 / sim['nz'], 50.0 / sim['nxy'], 50.0 / sim['nxy'])
    kernel = band_kernel(reference_spacing)
    band_voxels = tuple(int(BAND_MM // x) for x in reference_spacing)
    threshold = config['reconstruction']['threshold']
    families = config['defects']['families']
    seed = config['training']['seed']
    noise_base, healthy_base = NOISE_BASE, HEALTHY_NOISE_BASE
    if args.split == 'validation':
        split = 'validation'
        plan = validation_plan(config)
        heat_seed = lambda kind, start: seed + start + VALIDATION_HEAT_OFFSET
    else:
        split = SPLIT
        if args.split == 'smoke':
            split, noise_base, healthy_base = SMOKE_SPLIT, SMOKE_NOISE_BASE, SMOKE_HEALTHY_NOISE_BASE
        plan = plate_list(families, args.per_family, args.healthy, args.noise_repeats, noise_base, healthy_base)
        heat_seed = lambda kind, start: noise_base + start       # as evaluate_v2 (unused by closed-loop heating)
    if args.limit:
        plan = plan[:args.limit]

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    started = time.perf_counter()
    nz, n = sim['nz'], sim['nxy']
    with torch.no_grad():
        for kind in ('positive', 'healthy'):
            entries = [p for p in plan if p['kind'] == kind]
            for start in range(0, len(entries), args.batch):
                batch = entries[start:start + args.batch]
                if kind == 'positive':
                    target = experiment.targets([p['index'] for p in batch], split)
                else:
                    target = torch.zeros((len(batch), nz, n, n), dtype=torch.bool, device=experiment.device)
                features, _ = experiment.observe(target, [p['noise_seed'] for p in batch], heat_seed(kind, start))
                probability = experiment.predict(features).sigmoid()[:, 0]
                m = plate_metrics(probability, target, threshold, kernel)
                grid = threshold_metrics(probability, target)
                desc = v2.geometry_descriptors(target, sim['thickness_mm'], spacing[1] * spacing[2])
                for d in desc:
                    d.update(depth_mm_equivalent=d['depth_mm'] * k, z_extent_mm_equivalent=d['z_extent_mm'] * k,
                             footprint_mm2_equivalent=d['footprint_mm2'] * k * k)
                predicted = (probability >= threshold).flatten(1).sum(1).tolist()
                absorbed = experiment.loop_trace[-1]['absorbed_J']
                for j, p in enumerate(batch):
                    row = dict(p, absorbed_J=absorbed[j], absorbed_J_equivalent=absorbed[j] * k ** 3,
                               predicted_voxels=predicted[j], **desc[j],
                               **{key: v[j] for key, v in m.items() if key != 'defect_voxels'})
                    if kind == 'healthy':
                        row.update(iou_3d='', iou_2d='', edge_fp='',
                                   alarm_ge1=int(predicted[j] >= 1), alarm_ge5=int(predicted[j] >= 5))
                    else:
                        row.update(alarm_ge1='', alarm_ge5='')
                    for key, v in grid.items():
                        row[key] = '' if kind == 'healthy' and key.startswith('iou_') else v[j]
                    rows.append(row)
                if len(rows) % 100 < args.batch:
                    pos = [r['iou_3d'] for r in rows if r['kind'] == 'positive']
                    print(f'{len(rows)}/{len(plan)} plates; positive 3D IoU so far {np.mean(pos) if pos else float("nan"):.4f}',
                          flush=True)
    elapsed = time.perf_counter() - started

    with (args.out / 'per_plate.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    pos = [r for r in rows if r['kind'] == 'positive']
    healthy = [r for r in rows if r['kind'] == 'healthy']
    panel = split != 'validation'
    summary = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=manifest['sha256'], checkpoint_step=manifest['step'],
                   checkpoint_role=prereg.role_of(args.checkpoint), checkpoint_resolved=str(args.checkpoint.resolve()),
                   heating_extension=heating_extension, model_extension=model_extension,
                   stored_validation_iou=manifest['validation_iou'], condition=condition, split=split,
                   per_family=args.per_family if panel else None, healthy=args.healthy if panel else 0,
                   noise_repeats=args.noise_repeats if panel else 1, limit=args.limit,
                   noise_base=noise_base if panel else seed + VALIDATION_NOISE_OFFSET,
                   healthy_noise_base=healthy_base if panel else None, repeat_stride=REPEAT_STRIDE,
                   threshold=threshold, thresholds=list(THRESHOLDS), edge_band_mm=BAND_MM,
                   edge_band_definition=f'reference 50x50x3 mm voxel neighbourhood of {BAND_MM} mm: +-{band_voxels} (z, y, x) voxels',
                   simulated_plate_mm=[sim['width_mm'], sim['height_mm'], sim['thickness_mm']], equivalent_scale_k=k,
                   equivalent_plate_mm=[sim['width_mm'] * k, sim['height_mm'] * k, sim['thickness_mm'] * k],
                   equivalent_time_factor=k * k, device=args.device, batch=args.batch, torch=torch.__version__,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   seconds=elapsed, seconds_per_plate=elapsed / len(rows), positives=len(pos), healthy_plates=len(healthy),
                   mean_iou_3d=_mean([r['iou_3d'] for r in pos]),
                   mean_iou_3d_excl_rear_thinning=_mean([r['iou_3d'] for r in pos if r['family'] != 'rear_thinning']),
                   mean_iou_3d_by_threshold={f'{t:.2f}': _mean([r[column('iou_3d', t)] for r in pos]) for t in THRESHOLDS},
                   mean_iou_2d_by_threshold={f'{t:.2f}': _mean([r[column('iou_2d', t)] for r in pos]) for t in THRESHOLDS},
                   healthy_alarm_rate_ge1=_mean([r['alarm_ge1'] for r in healthy]),
                   healthy_alarm_rate_ge5=_mean([r['alarm_ge5'] for r in healthy]),
                   absorbed_J=[min(r['absorbed_J'] for r in rows), max(r['absorbed_J'] for r in rows)],
                   absorbed_J_equivalent=[min(r['absorbed_J_equivalent'] for r in rows), max(r['absorbed_J_equivalent'] for r in rows)])
    if split == 'validation' and not args.limit:
        summary['reproduces_stored_validation_iou'] = bool(abs(summary['mean_iou_3d'] - manifest['validation_iou']) < 1e-6)
    with (args.out / 'summary.json').open('w', encoding='utf-8', newline='') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({key: summary[key] for key in ('split', 'positives', 'healthy_plates', 'seconds', 'seconds_per_plate',
                                                    'mean_iou_3d', 'stored_validation_iou', 'mean_iou_3d_by_threshold')},
                     indent=2))
    return summary


if __name__ == '__main__':
    main()
