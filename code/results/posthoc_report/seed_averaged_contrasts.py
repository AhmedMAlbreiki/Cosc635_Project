"""Seed-averaged N1 (and C2) learned-minus-uniform secondary numbers from code/results/test_v3/<run>/per_plate.csv.
Per plate: mean over noise repeats; per-plate difference averaged over seeds; 95% t interval over plates."""
import csv, math, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1])
T = {419: 1.96564, 299: 1.96793, 59: 2.00100, 479: 1.96495}
def load(run):
    d = {}
    for r in csv.DictReader(open(R / run / 'per_plate.csv', encoding='utf-8')):
        if r['kind'] != 'positive': continue
        k = int(r['index'])
        e = d.setdefault(k, dict(family=r['family'], i3=[], i2=[], fp=[]))
        e['i3'].append(float(r['iou_3d'])); e['i2'].append(float(r['iou_2d'])); e['fp'].append(float(r['edge_fp']))
    return {k: dict(family=v['family'], i3=np.mean(v['i3']), i2=np.mean(v['i2']), fp=np.mean(v['fp'])) for k, v in d.items()}
def ci(x):
    x = np.asarray(x) * 100; n = len(x); m = x.mean(); h = T.get(n - 1, 1.96) * x.std(ddof=1) / math.sqrt(n)
    return f'{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] (n={n})'
REAR = {'rear_pitting', 'rear_pocket'}
for name, seeds in (('N1', ['', '_s43', '_s44']), ('C2', ['', '_s43'])):
    base = {'N1': 'N1_50mK', 'C2': 'C2_aitcc_lab'}[name]
    pairs = [(load(f'{base}_L{s}'), load(f'{base}_U{s}')) for s in seeds]
    idx = sorted(pairs[0][0]); fam = {k: pairs[0][0][k]['family'] for k in idx}
    for L, U in pairs: assert sorted(L) == idx == sorted(U)
    prim = [k for k in idx if fam[k] != 'rear_thinning']
    def diff(metric, keys): return np.mean([[L[k][metric] - U[k][metric] for k in keys] for L, U in pairs], axis=0)
    print(f'=== {name}: seeds {seeds}')
    for s, (L, U) in zip(seeds, pairs):
        print(f'  seed{s or "_s42"}: 3D {ci([L[k]["i3"]-U[k]["i3"] for k in prim])}; L {100*np.mean([L[k]["i3"] for k in prim]):.2f} U {100*np.mean([U[k]["i3"] for k in prim]):.2f}')
    print('  mean 3D primary      ', ci(diff('i3', prim)))
    print('  mean 2D primary      ', ci(diff('i2', prim)))
    print('  mean edge FA primary ', ci(diff('fp', prim)))
    print('  mean 3D w/o rear     ', ci(diff('i3', [k for k in prim if fam[k] not in REAR])))
    print('  mean 3D incl thinning', ci(diff('i3', idx)))
    print('  L mean / U mean (primary, seed-avg): %.2f / %.2f' % (100*np.mean([[L[k]['i3'] for k in prim] for L, U in pairs]), 100*np.mean([[U[k]['i3'] for k in prim] for L, U in pairs])))
    for f in sorted(set(fam.values())):
        print(f'    {f:18s}', ci(diff('i3', [k for k in idx if fam[k] == f])))
    seed_means = [100*np.mean([L[k]['i3'] - U[k]['i3'] for k in prim]) for L, U in pairs]
    print('  seed means', np.round(seed_means, 3), 'positive seeds', sum(m > 0 for m in seed_means), 'of', len(seed_means))
