"""Geometry disjointness of the fresh test panel heldout_test_v3 (Deviation 6). CPU geometry rendering only.

Renders the ACTUAL v3 occupancy masks with the unchanged engine renderer (Experiment.targets; no FV, no network)
and compares their full SHA-256 (the geometry_sha256 column of evaluate_v2/evaluate_v3) with
  * every geometry_sha256 in results/test_v2/*/per_plate.csv (positive rows),
  * heldout_test_v2 re-rendered here (cross-check that the CSV hashes and this rendering agree),
  * the 256 validation masks and the 240 heldout_test_v1 masks,
  * (--train-epochs E, default 75 as scripts/mask_census.py) every training mask train_epoch_0..E-1:
    exact duplicates, and the maximum IoU against any training mask of the same family (near-duplicate >= 0.90).
The healthy control (all-zero mask) is shared with v2 by design and is not part of the check.

Pass criterion (written as "pass"): no v3 positive geometry outside rear_thinning occurs in v2 or validation.
rear_thinning has only ~8-9 realizable masks (results/mask_census: every v2 rear_thinning mask is also a training
mask), so it cannot be disjoint by construction; it is excluded from the primary endpoint and is reported separately.

Also checks that every Deviation 6 config (A0_reference_*, N*) has the same geometry config, so one rendering
covers all arms.

Outputs: <out>/DISJOINTNESS.json and <out>/census_per_mask.csv (panel heldout_test_v3, mask_census.py columns; read
by scripts/analyze_suite.py confirm --panel test_v3 for the near-duplicate sensitivity analysis).
Example: python scripts/v3_disjointness.py --out results/test_v3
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

V3 = 'heldout_test_v3'
V2 = 'heldout_test_v2'
NEAR_DUPLICATE_IOU = 0.90          # as scripts/mask_census.py
NOT_DISJOINT_BY_CONSTRUCTION = {'rear_thinning'}


def geometry_config(config):
    sim = config['simulator']
    return dict(defects=config['defects'], nz=sim['nz'], nxy=sim['nxy'])


def render(experiment, split, n, chunk=64):
    masks = []
    for s in range(0, n, chunk):
        masks.append(experiment.targets(list(range(s, min(n, s + chunk))), split).cpu().numpy().astype(bool))
    return np.concatenate(masks)


def sha(mask):
    """Same bytes as evaluate_v2.geometry_descriptors and mask_census (C-contiguous bool [Z, Y, X])."""
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def overlap_report(v3_hashes, v3_families, references):
    """v3_hashes/v3_families: per v3 plate; references: name -> set of hashes. Per-family overlap counts."""
    families = list(dict.fromkeys(v3_families))
    report = {}
    for name, ref in references.items():
        per_family = {f: sum(1 for h, g in zip(v3_hashes, v3_families) if g == f and h in ref) for f in families}
        report[name] = dict(total=sum(per_family.values()), per_family=per_family,
                            excluding_rear_thinning=sum(v for f, v in per_family.items()
                                                        if f not in NOT_DISJOINT_BY_CONSTRUCTION))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, default=ROOT / 'models' / 'suite' / 'A0_reference_U_selected' / 'checkpoint.json',
                    help='only its geometry config (defect seed, families, grid) is used')
    ap.add_argument('--per-family', type=int, default=60)
    ap.add_argument('--train-epochs', type=int, default=75, help='0 skips the training-mask census')
    ap.add_argument('--configs', nargs='*', default=None,
                    help='configs whose geometry must match (default: configs/suite/A0_reference_[LU]*.json and N*.json)')
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'test_v3')
    args = ap.parse_args(argv)
    started = time.perf_counter()

    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    config = validate_config(dict(manifest['config'], training=dict(manifest['config']['training'], device='cpu')))
    reference_geometry = geometry_config(config)
    paths = ([Path(p) for p in args.configs] if args.configs is not None else
             sorted((ROOT / 'configs' / 'suite').glob('A0_reference_[LU]*.json')) + sorted((ROOT / 'configs' / 'suite').glob('N*.json')))
    config_check = {}
    for p in paths:
        c = json.loads(p.read_text(encoding='utf-8'))
        if 'simulator' in c and 'defects' in c:
            config_check[p.name] = geometry_config(c) == reference_geometry
    experiment = core.Experiment(config, lambda: None)
    families = config['defects']['families']
    nfam = len(families)

    v3 = render(experiment, V3, args.per_family * nfam)
    v3_hash = [sha(m) for m in v3]
    v3_family = [families[i % nfam] for i in range(len(v3))]
    v2_rendered = render(experiment, V2, args.per_family * nfam)
    v2_rendered_hash = [sha(m) for m in v2_rendered]
    validation = render(experiment, 'validation', config['training']['validation_samples'])
    v1 = render(experiment, 'heldout_test_v1', 240)

    v2_csv, csv_by_run = set(), {}
    for p in sorted((ROOT / 'results' / 'test_v2').glob('*/per_plate.csv')):
        with p.open(newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['kind'] == 'positive']
        hashes = {r['geometry_sha256'] for r in rows}
        csv_by_run[p.parent.name] = dict(positive_rows=len(rows), distinct_hashes=len(hashes),
                                         equals_rendered_v2=hashes == set(v2_rendered_hash))
        v2_csv |= hashes
    references = {'test_v2_csv': v2_csv, 'test_v2_rendered': set(v2_rendered_hash),
                  'validation': {sha(m) for m in validation}, 'heldout_test_v1': {sha(m) for m in v1}}
    print(f'rendered v3/v2/validation/v1 ({time.perf_counter() - started:.0f} s)', flush=True)

    census_rows = []
    if args.train_epochs:
        train_hash, train_packed = set(), {f: [] for f in families}
        n_train = config['training']['train_samples']
        for e in range(args.train_epochs):
            for i, mask in enumerate(render(experiment, f'train_epoch_{e}', n_train)):
                train_hash.add(sha(mask))
                train_packed[families[i % nfam]].append(np.packbits(mask.ravel()))
        references['training'] = train_hash
        voxels = int(np.prod(v3.shape[1:]))
        for fi, family in enumerate(families):
            train = torch.from_numpy(np.unpackbits(np.stack(train_packed[family]), axis=1)[:, :voxels]).float()
            idx = [i for i in range(len(v3)) if i % nfam == fi]
            q = torch.from_numpy(v3[idx].reshape(len(idx), -1)).float()
            inter = q @ train.T
            union = q.sum(1, keepdim=True) + train.sum(1)[None] - inter
            best = torch.where(union > 0, inter / union.clamp_min(1), torch.ones_like(union)).max(1).values
            for row_k, i in enumerate(idx):
                census_rows.append(dict(panel=V3, index=i, family=family, geometry_sha256=v3_hash[i],
                                        defect_voxels=int(v3[i].sum()), exact_in_train=v3_hash[i] in train_hash,
                                        exact_in_validation=v3_hash[i] in references['validation'],
                                        exact_in_test_v2=v3_hash[i] in v2_csv,
                                        max_iou_vs_train_same_family=float(best[row_k]),
                                        near_duplicate=bool(best[row_k] >= NEAR_DUPLICATE_IOU)))
        census_rows.sort(key=lambda r: r['index'])
        print(f'training census over {args.train_epochs} epochs ({time.perf_counter() - started:.0f} s)', flush=True)

    overlap = overlap_report(v3_hash, v3_family, references)
    distinct = {f: len({h for h, g in zip(v3_hash, v3_family) if g == f}) for f in families}
    empty = sum(1 for m in v3 if not m.any())
    disjoint_primary = all(overlap[k]['excluding_rear_thinning'] == 0 for k in ('test_v2_csv', 'test_v2_rendered', 'validation'))
    result = dict(
        panel=V3, positives=len(v3), per_family=args.per_family, families=families, geometry_config=reference_geometry,
        geometry_config_identical=config_check, hash='sha256 of the C-contiguous bool occupancy mask [z, y, x] (as evaluate_v2)',
        v2_csv_files=csv_by_run, v2_csv_distinct_hashes=len(v2_csv),
        v2_csv_matches_rendering=bool(v2_csv == set(v2_rendered_hash)),
        overlap=overlap, distinct_v3_masks_per_family=distinct, empty_v3_masks=empty,
        near_duplicate_vs_train={f: sum(r['near_duplicate'] for r in census_rows if r['family'] == f) for f in families}
        if census_rows else None,
        train_epochs=args.train_epochs,
        disjoint_from_v2_and_validation_all_families=all(overlap[k]['total'] == 0 for k in ('test_v2_csv', 'test_v2_rendered', 'validation')),
        disjoint_from_v2_and_validation_excluding_rear_thinning=disjoint_primary,
        not_disjoint_by_construction=sorted(NOT_DISJOINT_BY_CONSTRUCTION),
        note='rear_thinning has ~8-9 realizable masks (mask_census), so its v3 masks repeat v2/validation/training masks; '
             'it is excluded from the primary endpoint. The healthy control (all-zero mask) is shared with v2 by design.',
        all_configs_same_geometry=all(config_check.values()),
        pass_=bool(disjoint_primary and all(config_check.values()) and v2_csv == set(v2_rendered_hash) and empty == 0),
        seconds=time.perf_counter() - started)
    result['pass'] = result.pop('pass_')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'DISJOINTNESS.json').open('w', encoding='utf-8', newline='') as f:
        json.dump(result, f, indent=2)
    if census_rows:
        with (args.out / 'census_per_mask.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(census_rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(census_rows)
    print(json.dumps({k: result[k] for k in ('pass', 'overlap', 'distinct_v3_masks_per_family', 'v2_csv_matches_rendering',
                                             'geometry_config_identical', 'near_duplicate_vs_train', 'seconds')}, indent=1))
    if not result['pass']:
        raise SystemExit('v3 disjointness check FAILED (see DISJOINTNESS.json)')
    return result


if __name__ == '__main__':
    main()
