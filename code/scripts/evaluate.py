"""Evaluate a trained checkpoint on synthetic plates with one heating condition.

Uses the unchanged engine (Experiment, load_checkpoint) and writes one row per plate.

Splits
  validation : the 256 development-validation plates and noise seeds used during training
               (reproduces the checkpoint's stored validation IoU).
  test       : held-out plates from a geometry namespace never used in training or
               validation ('heldout_test_v1') with noise seeds >= 1e9.

Conditions
  learned           : the trained heater, as deployed.
  uniform           : same reconstructor, heater replaced by uniform heating (equal 12 J).
  feedback_shuffled : trained heater, but its reconstruction-feedback input comes from
                      another plate in the same batch (inference-time input ablation).

Example
  python scripts/evaluate.py --checkpoint models/3mm/checkpoint.json --split test --condition learned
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402

TEST_SPLIT = 'heldout_test_v1'
TEST_NOISE_BASE = 1_000_000_000
TEST_PLATES = 240          # 30 per family x 8 families
BAND_MM = 1.0              # edge band for false positives


def band_kernel(spacing):
    """3D kernel of voxel offsets within BAND_MM Euclidean physical distance."""
    sz, sy, sx = spacing
    rz, ry, rx = (int(BAND_MM // s) for s in spacing)
    z, y, x = np.meshgrid(np.arange(-rz, rz+1), np.arange(-ry, ry+1), np.arange(-rx, rx+1), indexing='ij')
    inside = (z*sz)**2 + (y*sy)**2 + (x*sx)**2 <= BAND_MM**2 + 1e-9
    return torch.from_numpy(inside.astype(np.float32))[None, None]


def plate_metrics(probability, target, threshold, kernel):
    """probability, target: [B, Z, Y, X]. Returns per-plate dict lists."""
    pred = probability >= threshold
    truth = target.bool()
    inter = (pred & truth).flatten(1).sum(1).float()
    union = (pred | truth).flatten(1).sum(1).float()
    iou3d = torch.where(union > 0, inter/union.clamp_min(1), torch.ones_like(union))
    p2, t2 = pred.any(1), truth.any(1)
    inter2 = (p2 & t2).flatten(1).sum(1).float()
    union2 = (p2 | t2).flatten(1).sum(1).float()
    iou2d = torch.where(union2 > 0, inter2/union2.clamp_min(1), torch.ones_like(union2))
    k = kernel.to(target.device)
    pad = tuple(s//2 for s in k.shape[2:])
    near = F.conv3d(truth.float()[:, None], k, padding=pad)[:, 0] > 0
    band = near & ~truth
    band_n = band.flatten(1).sum(1).float()
    edge_fp = (pred & band).flatten(1).sum(1).float() / band_n.clamp_min(1)
    healthy_fp = (pred & ~truth).flatten(1).sum(1).float() / (~truth).flatten(1).sum(1).float().clamp_min(1)
    return dict(iou_3d=iou3d.tolist(), iou_2d=iou2d.tolist(), edge_fp=edge_fp.tolist(),
                healthy_fp=healthy_fp.tolist(), defect_voxels=truth.flatten(1).sum(1).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--split', choices=('validation', 'test'), required=True)
    ap.add_argument('--condition', choices=('learned', 'uniform', 'feedback_shuffled'), default='learned')
    ap.add_argument('--limit', type=int, default=None, help='evaluate only the first N plates (smoke test)')
    ap.add_argument('--batch', type=int, default=2, help='plates per batch (training used 2)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--save-probabilities', action='store_true')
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
    if extension and args.condition != 'learned':
        raise SystemExit('heating-extension checkpoints are evaluated with --condition learned only')
    experiment = core.Experiment(config, lambda: None)
    core.load_checkpoint(experiment, args.checkpoint, manifest=manifest)

    heating = experiment.config['heating']
    if args.condition == 'learned' and heating['closed_loop_strategy'] != 'learned':
        raise SystemExit(f"checkpoint uses {heating['closed_loop_strategy']} heating; pass --condition {heating['closed_loop_strategy']}")
    if args.condition == 'uniform':
        heating['closed_loop_strategy'] = 'uniform'
    elif args.condition == 'feedback_shuffled':
        if not heating['reconstruction_feedback'] or heating['closed_loop_strategy'] != 'learned':
            raise SystemExit('feedback_shuffled needs a learned heater trained with reconstruction feedback')
        if args.batch < 2:
            raise SystemExit('feedback_shuffled needs --batch >= 2')
        original = core.reconstruction_feedback
        core.reconstruction_feedback = lambda logits: original(logits).roll(1, 0)

    seed = config['training']['seed']
    if args.split == 'validation':
        n, split = config['training']['validation_samples'], 'validation'
        noise = lambda i: seed + 10_000_000 + i*32
        heat_seed = lambda start: seed + start + 20_000_000
    else:
        n, split = TEST_PLATES, TEST_SPLIT
        noise = lambda i: TEST_NOISE_BASE + i*32
        heat_seed = lambda start: TEST_NOISE_BASE + 20_000_000 + start
    if args.limit:
        n = min(n, args.limit)
    if args.condition == 'feedback_shuffled' and n % args.batch == 1:
        raise SystemExit('feedback_shuffled: the last batch would hold one plate (nothing to swap); use an even --limit')

    sim = config['simulator']
    spacing = (sim['thickness_mm']/sim['nz'], sim['height_mm']/sim['nxy'], sim['width_mm']/sim['nxy'])
    kernel = band_kernel(spacing)
    families = config['defects']['families']
    threshold = config['reconstruction']['threshold']

    out = args.out or ROOT / 'results' / (f"{args.checkpoint.parent.name}_{args.split}_{args.condition}"
                                          + (f'_first{n}' if args.limit else ''))
    out.mkdir(parents=True, exist_ok=True)
    rows, probs, energies = [], [], []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, args.batch):
            indices = list(range(start, min(start+args.batch, n)))
            target = experiment.targets(indices, split)
            features, fields = experiment.observe(target, [noise(i) for i in indices], heat_seed(start))
            probability = experiment.predict(features).sigmoid()[:, 0]
            m = plate_metrics(probability, target, threshold, kernel)
            absorbed = experiment.loop_trace[-1]['absorbed_J']
            for j, i in enumerate(indices):
                rows.append(dict(plate=i, family=families[i % len(families)],
                                 geometry_sha256=hashlib.sha256(target[j].cpu().numpy().tobytes()).hexdigest()[:16],
                                 noise_seed=noise(i), absorbed_J=absorbed[j],
                                 **{k: v[j] for k, v in m.items()}))
            if args.save_probabilities:
                probs.append(probability.half().cpu().numpy())
            if start % 40 == 0:
                print(f'{len(rows)}/{n} plates, mean 3D IoU so far {np.mean([r["iou_3d"] for r in rows]):.4f}', flush=True)
    elapsed = time.perf_counter() - started

    with (out/'per_plate.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.save_probabilities:
        np.savez_compressed(out/'probabilities.npz', probability=np.concatenate(probs))

    def summary(selected):
        out_ = dict(plates=len(selected))
        for key in ('iou_3d', 'iou_2d', 'edge_fp', 'healthy_fp'):
            values = np.array([r[key] for r in selected])
            out_[key] = dict(mean=float(values.mean()), std=float(values.std(ddof=1)) if len(values) > 1 else 0.,
                             ci95=float(1.96*values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.)
        return out_
    result = dict(checkpoint=str(args.checkpoint), checkpoint_step=manifest['step'], heating_extension=extension,
                  model_extension=model_extension, stored_validation_iou=manifest['validation_iou'], split=split, condition=args.condition,
                  plates=n, threshold=threshold, edge_band_mm=BAND_MM, device=args.device, batch=args.batch,
                  absorbed_J=dict(min=min(r['absorbed_J'] for r in rows), max=max(r['absorbed_J'] for r in rows)),
                  seconds=elapsed, seconds_per_plate=elapsed/n,
                  overall=summary(rows),
                  by_family={fam: summary([r for r in rows if r['family'] == fam]) for fam in families
                             if any(r['family'] == fam for r in rows)})
    (out/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    o = result['overall']
    print(f"{args.split}/{args.condition}: 3D IoU {o['iou_3d']['mean']:.4f}  2D IoU {o['iou_2d']['mean']:.4f}  "
          f"edge FP {o['edge_fp']['mean']:.4f}  ({n} plates, {elapsed:.0f} s)  -> {out}")


if __name__ == '__main__':
    main()
