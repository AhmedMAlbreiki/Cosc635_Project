"""Entropy vs accuracy diagnostic for one suite checkpoint on the worker's validation panel (read-only).

Builds the model exactly as scripts/evaluate_v3.py (validation split: plates 0..255, noise seed + 1e7 + 32 i,
batch 8), runs the closed loop and records, per plate and per heating pass, the reconstructor's binary entropy
(bits; the quantity reconstruction_feedback() gives the learned heater), split by true-defect, background and
boundary-band voxels, plus IoU@threshold, soft IoU, Brier, NLL, FP/FN, confidently-wrong voxels, calibration
histograms and heating-field modulation. Writes <out>.json. One checkpoint per process (extensions are global).

  python entropy_diag.py --code <repo>/code --checkpoint <ckpt.json> --out <file.json>
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--code', type=Path, required=True)
ap.add_argument('--checkpoint', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--device', default='cuda')
ap.add_argument('--heater-off', action='store_true', help='learned arm: policy output forced to 0 (uniform field), same reconstructor')
args = ap.parse_args()

sys.path.insert(0, str(args.code / 'engine'))
sys.path.insert(0, str(args.code / 'scripts'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402
import evaluate_v3 as ev  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
config = validate_config(manifest['config'])
config['training']['device'] = args.device
config['training']['resume_checkpoint'] = ''
torch.manual_seed(config['training']['seed'])
ev.install_extensions(args.checkpoint)
experiment = core.Experiment(config, lambda: None)
core.load_checkpoint(experiment, args.checkpoint, manifest=manifest)
if args.heater_off:
    if config['heating']['closed_loop_strategy'] != 'learned':
        raise SystemExit('--heater-off needs a learned-arm checkpoint')
    _forward = experiment.policy.forward
    def _zero(*a, **k):
        raw, state = _forward(*a, **k)
        return torch.zeros_like(raw), state
    experiment.policy.forward = _zero
seed = config['training']['seed']
threshold = config['reconstruction']['threshold']
plan = ev.validation_plan(config)
heat = config['heating']
LN2 = math.log(2.0)
BINS = 10


def metrics(logits, target):
    """Per-plate metrics of logits [B,1,Z,Y,X] against bool target [B,Z,Y,X]."""
    l = logits[:, 0].double()
    p = torch.sigmoid(l)
    y = target.double()
    h = (p * F.softplus(-l) + (1 - p) * F.softplus(l)) / LN2
    dil = F.max_pool3d(y[:, None], 3, 1, 1)[:, 0]
    ero = 1 - F.max_pool3d((1 - y)[:, None], 3, 1, 1)[:, 0]
    band = (dil - ero).clamp(0, 1)
    pred = p >= threshold
    t = target
    dims = (1, 2, 3)
    nd = y.sum(dims)
    inter = (pred & t).sum(dims).double()
    union = (pred | t).sum(dims).double()
    cw = (((p > 0.9) & ~t) | ((p < 0.1) & t)).sum(dims).double()
    out = dict(
        H_all=h.mean(dims), H_defect=(h * y).sum(dims) / nd.clamp(min=1), H_background=(h * (1 - y)).sum(dims) / (1 - y).sum(dims),
        H_band=(h * band).sum(dims) / band.sum(dims).clamp(min=1), H_outside_band=(h * (1 - band)).sum(dims) / (1 - band).sum(dims),
        frac_uncertain=(h > 0.5).double().mean(dims),
        iou=torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)),
        soft_iou=(p * y).sum(dims) / (p + y - p * y).sum(dims).clamp(min=1e-9),
        brier=((p - y) ** 2).mean(dims), nll_bits=F.binary_cross_entropy_with_logits(l, y, reduction='none').mean(dims) / LN2,
        fp=(pred & ~t).sum(dims).double(), fn=(~pred & t).sum(dims).double(), defect_voxels=nd,
        conf_wrong=cw, band_voxels=band.sum(dims),
        Hsum_band_per_voxel=(h * band).sum(dims) / h[0].numel(), Hsum_outside_per_voxel=(h * (1 - band)).sum(dims) / h[0].numel(),
        Hsum_defect_per_voxel=(h * y).sum(dims) / h[0].numel(), Hsum_background_per_voxel=(h * (1 - y)).sum(dims) / h[0].numel())
    # calibration histograms (all voxels; band voxels)
    idx = (p * BINS).floor().clamp(max=BINS - 1).long()
    cal = {}
    for name, mask in (('all', torch.ones_like(y)), ('band', band)):
        cnt = torch.zeros(BINS, dtype=torch.float64, device=p.device).index_add_(0, idx.flatten(), mask.flatten())
        sp = torch.zeros(BINS, dtype=torch.float64, device=p.device).index_add_(0, idx.flatten(), (p * mask).flatten())
        sy = torch.zeros(BINS, dtype=torch.float64, device=p.device).index_add_(0, idx.flatten(), (y * mask).flatten())
        cal[name] = (cnt, sp, sy)
    return {k: v.cpu().numpy() for k, v in out.items()}, cal


rows, per_pass = [], None
cal_tot = {k: [torch.zeros(BINS, dtype=torch.float64) for _ in range(3)] for k in ('all', 'band')}
field_mod, absorbed = [], []
started = time.perf_counter()
with torch.no_grad():
    for start in range(0, len(plan), args.batch):
        batch = plan[start:start + args.batch]
        target = experiment.targets([p['index'] for p in batch], 'validation')
        features, fields = experiment.observe(target, [p['noise_seed'] for p in batch], seed + start + ev.VALIDATION_HEAT_OFFSET)
        final = experiment.predict(features)
        passes = list(experiment.loop_logits)
        if per_pass is None:
            per_pass = [dict() for _ in passes]
        for k, lg in enumerate(passes):
            m, _ = metrics(lg, target)
            for key in ('H_all', 'H_band', 'H_defect', 'H_background', 'iou', 'soft_iou', 'brier'):
                per_pass[k].setdefault(key, []).extend(m[key].tolist())
        m, cal = metrics(final, target)
        for name, (cnt, sp, sy) in cal.items():
            for j, v in enumerate((cnt, sp, sy)):
                cal_tot[name][j] += v.cpu()
        f = fields.double()                                    # [B, passes, Y, X]
        mod = (f.std((-2, -1)) / f.mean((-2, -1)).abs().clamp(min=1e-12)).mean(1)   # mean over passes of spatial CV
        field_mod.extend(mod.cpu().tolist())
        absorbed.extend(experiment.loop_trace[-1]['absorbed_J'])
        for j, p in enumerate(batch):
            rows.append(dict(index=p['index'], family=p['family'], **{k: float(v[j]) for k, v in m.items()}))

ece = {}
for name, (cnt, sp, sy) in cal_tot.items():
    n = cnt.sum().item()
    ece[name] = dict(ece=float(((sp - sy).abs()).sum().item() / n), bins=[dict(n=float(c), mean_p=float(a / c) if c else None,
                     frac_pos=float(b / c) if c else None) for c, a, b in zip(cnt.tolist(), sp.tolist(), sy.tolist())])

summary = dict(heater_off=args.heater_off, checkpoint=str(args.checkpoint), step=manifest.get('step'), stored_validation_iou=manifest.get('validation_iou'),
               strategy=heat['closed_loop_strategy'], feedback=heat.get('reconstruction_feedback'),
               amplitude=heat.get('amplitude'), mean_flux=heat.get('mean_flux'), threshold=threshold,
               n_plates=len(rows), seconds=time.perf_counter() - started,
               mean={k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('index', 'family')},
               per_pass=[{k: float(np.mean(v)) for k, v in d.items()} for d in per_pass],
               calibration=ece, field_spatial_cv=float(np.mean(field_mod)), absorbed_J_mean=float(np.mean(absorbed)),
               rows=rows)
args.out.write_text(json.dumps(summary, indent=1), encoding='utf-8')
print(json.dumps({k: summary[k] for k in ('strategy', 'n_plates', 'seconds', 'stored_validation_iou', 'field_spatial_cv')}))
print(json.dumps(summary['mean']))
