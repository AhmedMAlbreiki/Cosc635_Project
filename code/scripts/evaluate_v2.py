"""Confirmatory evaluation on a FRESH test namespace with healthy (defect-free) controls.

Differences from scripts/evaluate.py (whose metric code is imported unchanged):
  * geometry namespace 'heldout_test_v2' (never used for training, validation or any decision),
    camera-noise seeds from 2,000,000,000 (positives) and 2,100,000,000 (healthy plates);
  * --per-family positives per defect family (default 60) plus --healthy pristine plates (default 60);
  * --noise-repeats independent camera realizations per plate (default 2), identical across checkpoints;
  * full 64-hex SHA-256 of every occupancy mask, defect depth below the heated/observed surface,
    defect voxel count and projected area, so strata and disjointness checks need no re-rendering;
  * healthy plates report predicted defect voxels and specimen-level alarms (>=1 and >=5 voxels).

The condition is taken from the checkpoint (learned heater -> learned, uniform strategy -> uniform),
so every checkpoint is evaluated on exactly the acquisition it was trained for.
The plate list depends only on the arguments, never on the checkpoint: all arms see identical
geometry and noise, so differences are paired.

Example
  python scripts/evaluate_v2.py --checkpoint models/suite/A0_reference_L_selected/checkpoint.json \
      --out results/test_v2/A0_reference_L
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

SPLIT = 'heldout_test_v2'
NOISE_BASE = 2_000_000_000
HEALTHY_NOISE_BASE = 2_100_000_000
REPEAT_STRIDE = 50_000_000   # noise seed offset per repeat; seeds stay 32 apart within a repeat


def plate_list(families, per_family, healthy, repeats):
    """Deterministic evaluation plan shared by all checkpoints."""
    plan = []
    n_pos = per_family * len(families)
    for r in range(repeats):
        for i in range(n_pos):          # engine maps index i to family i % len(families)
            plan.append(dict(kind='positive', index=i, family=families[i % len(families)], repeat=r,
                             noise_seed=NOISE_BASE + r * REPEAT_STRIDE + 32 * i))
        for j in range(healthy):
            plan.append(dict(kind='healthy', index=j, family='healthy', repeat=r,
                             noise_seed=HEALTHY_NOISE_BASE + r * REPEAT_STRIDE + 32 * j))
    seeds = [p['noise_seed'] for p in plan]
    if len(set(seeds)) != len(seeds):     # e.g. >= 3 repeats would reuse healthy noise streams
        raise ValueError('noise seeds collide; use at most 2 repeats with these bases (preregistered: 2)')
    return plan


def geometry_descriptors(target, thickness_mm, cell_area_mm2):
    """target [B,Z,Y,X] bool, z = nz-1 is the heated/observed front surface."""
    out = []
    nz = target.shape[1]
    dz = thickness_mm / nz
    for t in target.cpu().numpy().astype(bool):
        voxels = int(t.sum())
        if voxels:
            occupied_z = np.nonzero(t.any((1, 2)))[0]
            depth = (nz - 1 - occupied_z.max()) * dz        # front surface to nearest defect cell face
            extent = (occupied_z.max() - occupied_z.min() + 1) * dz
            area = float(t.any(0).sum()) * cell_area_mm2
        else:
            depth = extent = area = float('nan')
        out.append(dict(geometry_sha256=hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest(),
                        defect_voxels=voxels, depth_mm=depth, z_extent_mm=extent, footprint_mm2=area))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--per-family', type=int, default=60)
    ap.add_argument('--healthy', type=int, default=60)
    ap.add_argument('--noise-repeats', type=int, default=2)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=None, help='smoke test: first N plan entries only')
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    config = validate_config(manifest['config'])
    config['training']['device'] = args.device
    config['training']['resume_checkpoint'] = ''
    torch.manual_seed(config['training']['seed'])
    sys.path.insert(0, str(ROOT / 'scripts'))
    import heating_ext  # noqa: E402  (no-op for plain engine checkpoints)
    extension = heating_ext.install_for_checkpoint(args.checkpoint)
    import model_ext  # noqa: E402  (reconstructor widths from model_extension.json; no-op without it)
    model_extension = model_ext.install_for_checkpoint(args.checkpoint)
    import camera_ext  # noqa: E402  (batched AITCC camera, Deviation 8; no effect for other camera kinds)
    camera_ext.install()
    experiment = core.Experiment(config, lambda: None)
    core.load_checkpoint(experiment, args.checkpoint, manifest=manifest)
    condition = config['heating']['closed_loop_strategy']

    sim = config['simulator']
    spacing = (sim['thickness_mm'] / sim['nz'], sim['height_mm'] / sim['nxy'], sim['width_mm'] / sim['nxy'])
    # Similarity regimes (Deviation 3) simulate a plate scaled by 1/k that stands for a k-times larger equivalent
    # plate with k^2-longer pulses; k = 3 mm / simulated thickness (k = 1 for every fixed-size and 3 mm run).
    # Depths are reported in equivalent-plate mm (so strata match A0), energies as equivalent J (x k^3), and the
    # edge band uses the reference 50x50x3 mm voxel neighbourhood so edge FP covers the same voxels in every regime
    # (masks are identical in voxel space). For fixed-size runs all three are unchanged.
    k = 3.0 / sim['thickness_mm']
    reference_spacing = (3.0 / sim['nz'], 50.0 / sim['nxy'], 50.0 / sim['nxy'])
    kernel = band_kernel(reference_spacing)
    band_voxels = tuple(int(BAND_MM // x) for x in reference_spacing)
    threshold = config['reconstruction']['threshold']
    families = config['defects']['families']
    plan = plate_list(families, args.per_family, args.healthy, args.noise_repeats)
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
                    target = experiment.targets([p['index'] for p in batch], SPLIT)
                else:
                    target = torch.zeros((len(batch), nz, n, n), dtype=torch.bool, device=experiment.device)
                features, _ = experiment.observe(target, [p['noise_seed'] for p in batch], NOISE_BASE + start)
                probability = experiment.predict(features).sigmoid()[:, 0]
                m = plate_metrics(probability, target, threshold, kernel)
                desc = geometry_descriptors(target, sim['thickness_mm'], spacing[1] * spacing[2])
                for d in desc:
                    d.update(depth_mm_equivalent=d['depth_mm'] * k, z_extent_mm_equivalent=d['z_extent_mm'] * k,
                             footprint_mm2_equivalent=d['footprint_mm2'] * k * k)
                predicted = (probability >= threshold).flatten(1).sum(1).tolist()
                absorbed = experiment.loop_trace[-1]['absorbed_J']
                for j, p in enumerate(batch):
                    row = dict(p, absorbed_J=absorbed[j], absorbed_J_equivalent=absorbed[j] * k ** 3, predicted_voxels=predicted[j], **desc[j],
                               **{k: v[j] for k, v in m.items() if k != 'defect_voxels'})
                    if kind == 'healthy':
                        row.update(iou_3d='', iou_2d='', edge_fp='',
                                   alarm_ge1=int(predicted[j] >= 1), alarm_ge5=int(predicted[j] >= 5))
                    else:
                        row.update(alarm_ge1='', alarm_ge5='')
                    rows.append(row)
                if len(rows) % 100 < args.batch:
                    pos = [r['iou_3d'] for r in rows if r['kind'] == 'positive']
                    print(f'{len(rows)}/{len(plan)} plates; positive 3D IoU so far {np.mean(pos) if pos else float("nan"):.4f}', flush=True)
    elapsed = time.perf_counter() - started

    fields = list(rows[0].keys())
    with (args.out / 'per_plate.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    pos = [r for r in rows if r['kind'] == 'positive']
    healthy = [r for r in rows if r['kind'] == 'healthy']
    summary = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=manifest['sha256'], checkpoint_step=manifest['step'], heating_extension=extension,
                   model_extension=model_extension, stored_validation_iou=manifest['validation_iou'], condition=condition, split=SPLIT,
                   per_family=args.per_family, healthy=args.healthy, noise_repeats=args.noise_repeats,
                   threshold=threshold, edge_band_mm=BAND_MM,
                   edge_band_definition=f'reference 50x50x3 mm voxel neighbourhood of {BAND_MM} mm: +-{band_voxels} (z, y, x) voxels',
                   simulated_plate_mm=[sim['width_mm'], sim['height_mm'], sim['thickness_mm']], equivalent_scale_k=k,
                   equivalent_plate_mm=[sim['width_mm'] * k, sim['height_mm'] * k, sim['thickness_mm'] * k],
                   equivalent_time_factor=k * k, device=args.device, torch=torch.__version__,
                   seconds=elapsed, positives=len(pos), healthy_plates=len(healthy),
                   mean_iou_3d=float(np.mean([r['iou_3d'] for r in pos])) if pos else None,
                   mean_iou_3d_excl_rear_thinning=float(np.mean([r['iou_3d'] for r in pos if r['family'] != 'rear_thinning'])) if pos else None,
                   healthy_alarm_rate_ge1=float(np.mean([r['alarm_ge1'] for r in healthy])) if healthy else None,
                   healthy_alarm_rate_ge5=float(np.mean([r['alarm_ge5'] for r in healthy])) if healthy else None,
                   absorbed_J=[min(r['absorbed_J'] for r in rows), max(r['absorbed_J'] for r in rows)],
                   absorbed_J_equivalent=[min(r['absorbed_J_equivalent'] for r in rows), max(r['absorbed_J_equivalent'] for r in rows)])
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
