"""Occupancy-mask census: are test geometries really disjoint from training/validation geometry?

Split names alone do not prove disjointness (CSV hashes in the course results are 16-hex prefixes, and
families such as rear_thinning have few realizable masks). This script renders the ACTUAL voxel masks
with the unchanged engine renderer (Experiment.targets: CPU geometry only, no FV, no network) for

  train_epoch_0 .. train_epoch_{E}  (1,024 masks each; every training session restarts at epoch 0,
                                     so these cover all geometry any session trained on),
  validation (256), heldout_test_v1 (240) and heldout_test_v2 (the fresh confirmatory panel),

and reports, for every test/validation mask:
  * exact duplicates (full SHA-256 of mask bytes) against training and validation masks;
  * the maximum IoU against any training mask of the SAME family (near-duplicate screen),
    prespecified threshold 0.90 -> 'near_duplicate' stratum.

Output: <out>/census_per_mask.csv, <out>/census_summary.json.
Example: python scripts/mask_census.py --epochs 75 --test-v2-per-family 60 --out results/mask_census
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
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402

NEAR_DUPLICATE_IOU = 0.90


def render(experiment, split, n, chunk=64):
    masks = []
    for s in range(0, n, chunk):
        masks.append(experiment.targets(list(range(s, min(n, s + chunk))), split).cpu().numpy().astype(bool))
    return np.concatenate(masks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'models' / '3mm' / 'checkpoint.json',
                    help='only its config (defect seed, families, grid) is used')
    ap.add_argument('--epochs', type=int, default=75, help='train_epoch_0 .. epochs-1')
    ap.add_argument('--test-v2-per-family', type=int, default=60)
    ap.add_argument('--device', default='cpu', help='device for the IoU matrix products only')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    config = validate_config(dict(manifest['config'], training=dict(manifest['config']['training'], device='cpu')))
    experiment = core.Experiment(config, lambda: None)
    families = config['defects']['families']
    nfam = len(families)
    n_train = config['training']['train_samples']
    started = time.perf_counter()

    # Training masks: keep bit-packed per family to bound memory; hashes for exact-match lookup.
    train_hash = {}
    train_packed = {f: [] for f in families}
    for e in range(args.epochs):
        m = render(experiment, f'train_epoch_{e}', n_train)
        for i, mask in enumerate(m):
            h = hashlib.sha256(mask.tobytes()).hexdigest()
            train_hash.setdefault(h, (e, i))
            train_packed[families[i % nfam]].append(np.packbits(mask.ravel()))
        print(f'train_epoch_{e} rendered ({time.perf_counter() - started:.0f} s)', flush=True)
    shape = m.shape[1:]
    voxels = int(np.prod(shape))

    panels = {'validation': render(experiment, 'validation', config['training']['validation_samples']),
              'heldout_test_v1': render(experiment, 'heldout_test_v1', 240),
              'heldout_test_v2': render(experiment, 'heldout_test_v2', args.test_v2_per_family * nfam)}
    val_hash = {hashlib.sha256(x.tobytes()).hexdigest(): i for i, x in enumerate(panels['validation'])}

    device = torch.device(args.device)
    rows = []
    for family_index, family in enumerate(families):
        # float32 represents integer voxel counts exactly (<= 40,000 << 2**24)
        train = torch.from_numpy(np.unpackbits(np.stack(train_packed[family]), axis=1)[:, :voxels]).to(device, torch.float32)
        train_size = train.sum(1)
        for panel, masks in panels.items():
            idx = [i for i in range(len(masks)) if i % nfam == family_index]
            if not idx:
                continue
            q = torch.from_numpy(masks[idx].reshape(len(idx), -1)).to(device, torch.float32)
            inter = q @ train.T
            union = q.sum(1, keepdim=True) + train_size[None] - inter
            iou = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union))
            best, arg = iou.max(1)
            for row_k, i in enumerate(idx):
                mask = masks[i]
                h = hashlib.sha256(mask.tobytes()).hexdigest()
                rows.append(dict(panel=panel, index=i, family=family, geometry_sha256=h,
                                 defect_voxels=int(mask.sum()),
                                 exact_in_train=h in train_hash,
                                 exact_in_validation=(panel != 'validation' and h in val_hash),
                                 max_iou_vs_train_same_family=float(best[row_k]),
                                 near_duplicate=bool(best[row_k] >= NEAR_DUPLICATE_IOU)))
        del train
        print(f'{family}: compared ({time.perf_counter() - started:.0f} s)', flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'census_per_mask.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = dict(epochs=args.epochs, train_masks=args.epochs * n_train, distinct_train_masks=len(train_hash),
                   near_duplicate_iou=NEAR_DUPLICATE_IOU, seconds=time.perf_counter() - started, panels={})
    for panel in panels:
        pr = [r for r in rows if r['panel'] == panel]
        summary['panels'][panel] = {fam: dict(
            n=len(fr), distinct=len({r['geometry_sha256'] for r in fr}),
            exact_in_train=sum(r['exact_in_train'] for r in fr),
            exact_in_validation=sum(r['exact_in_validation'] for r in fr),
            near_duplicate=sum(r['near_duplicate'] for r in fr),
            median_max_iou=float(np.median([r['max_iou_vs_train_same_family'] for r in fr])))
            for fam in families for fr in [[r for r in pr if r['family'] == fam]] if fr}
    (args.out / 'census_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['panels']['heldout_test_v2'], indent=1))


if __name__ == '__main__':
    main()
