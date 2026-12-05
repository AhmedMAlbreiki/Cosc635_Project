import json, math, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); T = 1.969311
base = {'C2': 'C2_aitcc_lab', 'A0': 'A0_reference', 'N1': 'N1_50mK'}
def load(n): return json.loads((D / f'{n}.json').read_text())
def arr(j, k): return np.array([r[k] for r in j['rows']])
def ci(d):
    m = d.mean(); h = T * d.std(ddof=1) / math.sqrt(len(d)); return f'{m:+.3f} [{m-h:+.3f}, {m+h:+.3f}]'
print('N1 s44 files were computed on the CPU (5 Dec, about 13:55): its camera-noise draws differ from the GPU runs, so its L value (72.79) differs from the stored GPU validation IoU (72.96); L, Loff and U of s44 share the same CPU draws. All other files ran on the GPU and reproduce the stored validation IoU.')
print('Units: entropy in mbit per voxel (H_all = band part + outside part); IoU in pp. L = learned heater, Loff = same learned-arm reconstructor with the heater forced uniform, U = uniform arm.')
for reg in ('C2', 'A0', 'N1'):
    for s in ('', '_s43', '_s44'):
        if not (D / f'{base[reg]}_L{s}.json').exists():
            continue
        L, Lo, U = load(f'{base[reg]}_L{s}'), load(f'{base[reg]}_L{s}_off'), load(f'{base[reg]}_U{s}')
        assert Lo['heater_off'] and not L['heater_off']
        print(f'\n=== {reg} s{s[2:] if s else 42}')
        for k, sc in (('H_all', 1e3), ('Hsum_band_per_voxel', 1e3), ('Hsum_outside_per_voxel', 1e3), ('Hsum_defect_per_voxel', 1e3), ('iou', 100), ('fp', 1), ('fn', 1)):
            a, b, c = arr(L, k) * sc, arr(Lo, k) * sc, arr(U, k) * sc
            print(f'  {k:24s} L {a.mean():8.3f} Loff {b.mean():8.3f} U {c.mean():8.3f} | L-U {ci(a-c):28s} heating L-Loff {ci(a-b):28s} recon Loff-U {ci(b-c)}')
        share = arr(L, 'Hsum_band_per_voxel').sum() / arr(L, 'H_all').sum()
        print(f'  share of total entropy in the boundary band (L): {100*share:.1f}%; band = {arr(L,"band_voxels").mean():.0f} of 40000 voxels')
