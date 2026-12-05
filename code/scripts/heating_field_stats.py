"""Is the learned heater's output uniform? Measure the commanded heating fields on the validation panel.

The engine maps the heater output z to   field = mean_flux + amplitude * (tanh z - spatial mean of tanh z)
(here 0.6 + 0.2 * (...)), so every pass has the same mean (equal energy) and the field can range over
[0.2, 1.0]; its spatial standard deviation is at most `amplitude` (0.2), reached when tanh saturates at +-1
on two equal halves. For each checkpoint and pass this script reports, over the validation plates:

  spatial_std        : per-plate spatial std of the field (mean over plates), also as % of mean flux and as a
                       fraction of the maximum possible modulation (std / amplitude)
  common_std         : spatial std of the plate-averaged field (a fixed pattern applied to every plate)
  plate_specific_std : RMS spatial std of (field - plate-averaged field), i.e. the adaptive, plate-dependent part
  footprint_corr     : mean Pearson correlation between the field and the plate's own defect footprint
                       (any defect voxel through the thickness), with a null from pairing each field with another
                       plate's footprint (same family, so family-level priors are not counted as adaptation)
  inside_minus_outside: mean field over the footprint minus mean field elsewhere (flux units and % of mean)

Heating-extension checkpoints (Deviation 5) also get `energy_schedule`: each pass's mean field (proportional to the
pass energy) as mean, SD, min and max over plates, its share of the total, and per family. They also get the spatial
std per pass divided by the amplitude available in that pass, a_p = amplitude * min(m_p, 1 - m_p) / min(m0, 1 - m0)
(m_p is the plate's pass mean and m0 = mean_flux), so the pattern strength is comparable when the pass energy changes.
For X1 they also get the amplification factor actually applied after the per-plate cap.

Uses the same validation plates, noise seeds and heat seeds as scripts/evaluate.py. Engine imported unchanged.
Usage: python scripts/heating_field_stats.py --checkpoint models/3mm/checkpoint.json --out results/heating_fields/3mm
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--plates', type=int, default=256)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    config = validate_config(manifest['config'])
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
    heating = config['heating']
    if heating['closed_loop_strategy'] != 'learned':
        raise SystemExit('needs a learned-heater checkpoint')
    mean_flux, amplitude = heating['mean_flux'], heating['amplitude']
    families = config['defects']['families']
    seed = config['training']['seed']
    noise = lambda i: seed + 10_000_000 + i * 32          # identical to evaluate.py --split validation
    heat_seed = lambda start: seed + start + 20_000_000
    n = min(args.plates, config['training']['validation_samples'])

    fields, footprints, fam, amplification = [], [], [], []
    with torch.no_grad():
        for start in range(0, n, args.batch):
            idx = list(range(start, min(start + args.batch, n)))
            target = experiment.targets(idx, 'validation')
            _, f = experiment.observe(target, [noise(i) for i in idx], heat_seed(start))
            fields.append(f.float().cpu().numpy())                       # [B, passes, Y, X]
            if getattr(experiment, 'loop_amplification', None):          # X1: [passes] tensors of [B]
                amplification.append(torch.stack(experiment.loop_amplification, 1).double().cpu().numpy())
            footprints.append(target.any(1).float().cpu().numpy())       # [B, Y, X]
            fam += [families[i % len(families)] for i in idx]
    F = np.concatenate(fields)
    P = np.concatenate(footprints)
    fam = np.array(fam)
    n, passes = F.shape[:2]

    per_pass = []
    for p in range(passes):
        f = F[:, p]
        stds = f.reshape(n, -1).std(1)
        common = f.mean(0)
        resid = f - common
        valid = [i for i in range(n) if 0 < P[i].mean() < 1]
        own = [corr(f[i], P[i]) for i in valid]
        # null: another plate of the same family (shifted by one within that family's list)
        null = []
        for name in np.unique(fam):
            members = [i for i in valid if fam[i] == name]
            for k, i in enumerate(members):
                j = members[(k + 1) % len(members)]
                if j != i:
                    null.append(corr(f[i], P[j]))
        own_resid = [corr(resid[i], P[i]) for i in valid]
        diff = [float(f[i][P[i] > 0].mean() - f[i][P[i] == 0].mean()) for i in valid]
        per_pass.append(dict(
            pass_index=p + 1,
            mean_flux=float(f.mean()),
            spatial_std=float(stds.mean()), spatial_std_min=float(stds.min()), spatial_std_max=float(stds.max()),
            spatial_std_pct_of_mean=float(100 * stds.mean() / mean_flux),
            fraction_of_max_modulation=float(stds.mean() / amplitude),
            field_p1=float(np.percentile(f, 1)), field_p99=float(np.percentile(f, 99)),
            field_min=float(f.min()), field_max=float(f.max()),
            common_std=float(common.std()),
            plate_specific_std=float(np.sqrt(resid.reshape(n, -1).var(1).mean())),
            footprint_corr=float(np.mean(own)), footprint_corr_null_same_family=float(np.mean(null)),
            footprint_corr_plate_specific_part=float(np.mean(own_resid)),
            inside_minus_outside=float(np.mean(diff)),
            inside_minus_outside_pct_of_mean=float(100 * np.mean(diff) / mean_flux)))

    by_family = {}
    for name in np.unique(fam):
        sel = fam == name
        by_family[str(name)] = dict(
            plates=int(sel.sum()),
            spatial_std_pct_of_mean=float(100 * F[sel].reshape(sel.sum(), passes, -1).std(2).mean() / mean_flux),
            inside_minus_outside_pct_of_mean=float(100 * np.nanmean([
                F[i, :][:, P[i] > 0].mean() - F[i, :][:, P[i] == 0].mean()
                for i in np.where(sel)[0] if 0 < P[i].mean() < 1] or [np.nan]) / mean_flux))

    out = dict(checkpoint=str(args.checkpoint), checkpoint_step=manifest.get('step'), heating_extension=extension,
               model_extension=model_extension, stored_validation_iou=manifest.get('validation_iou'), plates=n, passes=passes,
               mean_flux=mean_flux, amplitude=amplitude, max_possible_std=amplitude,
               per_pass=per_pass, by_family=by_family)
    if extension:
        M = F.astype(np.float64).mean((2, 3))                                # [plates, passes] pass-mean field
        a_p = amplitude * np.minimum(M, 1 - M) / min(mean_flux, 1 - mean_flux)
        S = F.astype(np.float64).reshape(n, passes, -1).std(2)
        out['energy_schedule'] = dict(
            pass_mean=M.mean(0).tolist(), pass_mean_sd_over_plates=M.std(0, ddof=1).tolist(),
            pass_mean_min=M.min(0).tolist(), pass_mean_max=M.max(0).tolist(),
            share_of_total=(M / M.sum(1, keepdims=True)).mean(0).tolist(),
            total_mean_flux_sum=dict(mean=float(M.sum(1).mean()), max_abs_dev=float(np.abs(M.sum(1) - passes * mean_flux).max())),
            spatial_std_over_available_amplitude=(S / np.maximum(a_p, 1e-12)).mean(0).tolist(),
            by_family={str(f_): M[fam == f_].mean(0).tolist() for f_ in np.unique(fam)})
        if amplification:
            K = np.concatenate(amplification)
            out['amplification_applied'] = dict(mean=K.mean(0).tolist(), min=K.min(0).tolist(),
                                                fraction_capped=(K < float(extension.get('k', 3.0)) - 1e-9).mean(0).tolist())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    np.savez_compressed(args.out / 'fields_first16.npz', fields=F[:16], footprints=P[:16], families=fam[:16])
    print(f'{args.checkpoint}: {n} plates, {passes} passes')
    print(' pass  std(%mean)  frac_max  p1..p99        common  specific  corr(own)  corr(null)  in-out(%)')
    for r in per_pass:
        print(f"  {r['pass_index']}    {r['spatial_std_pct_of_mean']:6.1f}     {r['fraction_of_max_modulation']:.2f}    "
              f"{r['field_p1']:.2f}..{r['field_p99']:.2f}    {r['common_std']:.3f}   {r['plate_specific_std']:.3f}    "
              f"{r['footprint_corr']:+.3f}     {r['footprint_corr_null_same_family']:+.3f}     {r['inside_minus_outside_pct_of_mean']:+.1f}")
    if 'energy_schedule' in out:
        e = out['energy_schedule']
        print(' pass-mean field per pass:', ' '.join(f'{v:.3f}' for v in e['pass_mean']),
              '| SD over plates:', ' '.join(f'{v:.3f}' for v in e['pass_mean_sd_over_plates']))


if __name__ == '__main__':
    sys.exit(main())
