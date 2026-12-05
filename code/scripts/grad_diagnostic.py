"""Heater learning-signal diagnostic for a learned-heater checkpoint (no optimizer updates).

Questions:
  1. How large is the loss gradient w.r.t. each pass's heating map, and how does it change over passes (time)?
  2. Do gradients from different plates agree? (coherence = ||mean_i g_i|| / mean_i ||g_i||;
     1 = identical directions, about 1/sqrt(N) = no shared direction)
  3. Does the descent direction prefer heating inside or outside the true defect footprint?
     (footprint used for ANALYSIS only; it is never an input to any network)
  4. Measured (not linearised) sensitivity: the actual loss change when one pass's heating map is moved
     along the per-plate zero-mean descent direction -g/rms(g) with RMS amplitude a in {0.005, 0.02}
     (energy preserved; diagnostic only, because the direction uses the plate's label-driven gradient).
  5. Does autograd through the frozen FV solver agree with central finite differences? (parameters are
     snapshotted and restored bit-exactly; evaluation noise is measured by repeating the unperturbed loss.)

Plates come from a separate namespace 'diagnostic_v1' (never training/validation/test) with noise seeds
from 3,000,000,000. The engine is imported unchanged; field gradients are captured by wrapping
StatefulThermal.advance inside this process only.

Example: python scripts/grad_diagnostic.py --checkpoint models/3mm/checkpoint.json --plates 32 --out results/grad_diagnostic/proposed
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from automation import studio_training_core as core  # noqa: E402
from automation import studio_stateful_thermal as stateful  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402

SPLIT = 'diagnostic_v1'
NOISE_BASE = 3_000_000_000
PERTURB_RMS = (0.005, 0.02)
PERTURB_PLATES = 8
perturb = {}   # pass index -> additive map applied inside advance (diagnostic only)

captured = []
_original_advance = stateful.StatefulThermal.advance


call_index = [0]


def _capturing_advance(self, field, count, *, sample_steps=None):
    # Engine call order in timed_closed_loop: 1 probe heat, 2 probe off, then for pass k:
    # call 2k+1 = heating field (10 steps), call 2k+2 = off (10 steps).
    call_index[0] += 1
    c = call_index[0]
    pass_k = (c - 1) // 2 if c >= 3 and c % 2 == 1 else None
    if pass_k is not None and field.requires_grad:
        # Retain on the view's base [B,1,Y,X] so gradients from every use of the pass field accumulate
        # (physics path and, if heating_history=True, the reconstructor's heating input).
        base = field._base if field._base is not None else field
        base.retain_grad()
        captured.append(base)
    if pass_k is not None and pass_k in perturb:
        field = (field + perturb[pass_k]).clamp(0.0, 1.0)
    return _original_advance(self, field, count, sample_steps=sample_steps)


stateful.StatefulThermal.advance = _capturing_advance


def loss_for(experiment, target, seed):
    captured.clear()
    call_index[0] = 0
    features, fields = experiment.observe(target, [seed], seed)
    logits = experiment.predict(features)
    return experiment.loss(logits, target), fields


def flat_grad(module):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in module.parameters()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--plates', type=int, default=32)
    ap.add_argument('--fd-plates', type=int, default=2)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    config = validate_config(manifest['config'])
    config['training']['resume_checkpoint'] = ''
    torch.manual_seed(config['training']['seed'])
    sys.path.insert(0, str(ROOT / 'scripts'))
    import model_ext  # noqa: E402  (reconstructor widths from model_extension.json; no-op without it)
    model_extension = model_ext.install_for_checkpoint(args.checkpoint)
    experiment = core.Experiment(config, lambda: None)
    core.load_checkpoint(experiment, args.checkpoint, manifest=manifest)
    if config['heating']['closed_loop_strategy'] != 'learned':
        raise SystemExit('diagnostic needs a learned-heater checkpoint')
    families = config['defects']['families']
    policy, decoder = experiment.policy, experiment.decoder

    rows, policy_grads, decoder_grads, descent_dirs = [], [], [], {}
    for i in range(args.plates):
        target = experiment.targets([i], SPLIT)
        policy.zero_grad(set_to_none=True)
        decoder.zero_grad(set_to_none=True)
        perturb.clear()
        loss, fields = loss_for(experiment, target, NOISE_BASE + 32 * i)
        loss.backward()
        policy_grads.append(flat_grad(policy).detach())
        decoder_grads.append(flat_grad(decoder).detach())
        footprint = target[0].any(0).float()                      # [Y,X], analysis only
        inside = footprint.bool()
        for p, f in enumerate(captured):
            g = f.grad[0, 0] if f.grad.dim() == 4 else f.grad[0]
            gz = g - g.mean()                                       # energy-preserving (zero-mean) component
            rms_total, rms_zm = float(g.pow(2).mean().sqrt()), float(gz.pow(2).mean().sqrt())
            descent = -gz                                           # first-order loss-decreasing direction
            if i < PERTURB_PLATES:
                descent_dirs[(i, p + 1)] = (descent / descent.pow(2).mean().sqrt().clamp_min(1e-30)).detach()
            row = dict(plate=i, family=families[i % len(families)], pass_index=p + 1, loss=float(loss),
                       grad_rms=rms_total, grad_rms_zero_mean=rms_zm,
                       # first-order decrease for a zero-mean perturbation of per-pixel RMS a along -gz is
                       # a * sqrt(N) * ||gz||_2 (N pixels); reported for a = 0.01 (linear regime not guaranteed)
                       first_order_loss_decrease_per_0p01_rms=float(0.01 * gz.numel() ** 0.5 * gz.pow(2).sum().sqrt()),
                       map_spatial_std=float(f.detach()[0].std()),
                       map_min=float(f.detach().min()), map_max=float(f.detach().max()))
            if inside.any() and (~inside).any():
                row.update(descent_mean_inside_minus_outside=float(descent[inside].mean() - descent[~inside].mean()),
                           descent_footprint_corr=float(torch.corrcoef(torch.stack((descent.flatten(), footprint.flatten())))[0, 1]))
            rows.append(row)
        print(f'plate {i}: loss {float(loss):.4f}, |g_policy| {float(policy_grads[-1].norm()):.3e}, '
              f'|g_decoder| {float(decoder_grads[-1].norm()):.3e}', flush=True)

    # Measured sensitivity: actual loss change for a real zero-mean map perturbation of one pass.
    measured = []
    with torch.no_grad():
        for (i, p), direction in descent_dirs.items():
            target = experiment.targets([i], SPLIT)
            perturb.clear()
            base_loss = float(loss_for(experiment, target, NOISE_BASE + 32 * i)[0])
            for a in PERTURB_RMS:
                out_ = {}
                for sign in (1, -1):
                    perturb.clear()
                    perturb[p] = sign * a * direction
                    out_[sign] = float(loss_for(experiment, target, NOISE_BASE + 32 * i)[0])
                measured.append(dict(plate=i, pass_index=p, rms=a, base_loss=base_loss,
                                     loss_descent=out_[1], loss_ascent=out_[-1],
                                     relative_change_descent=(out_[1] - base_loss) / base_loss,
                                     relative_change_ascent=(out_[-1] - base_loss) / base_loss))
            perturb.clear()

    rng = np.random.default_rng(0)

    def coherence_stats(grads, draws=2000):
        G = torch.stack(grads).double().cpu()
        norms = G.norm(dim=1)
        observed = float(G.mean(0).norm() / norms.mean())
        # Null: no shared direction -> random per-plate sign flips (keeps each plate's norm and direction set)
        null = []
        for _ in range(draws):
            s_ = torch.from_numpy(rng.choice((-1.0, 1.0), size=len(grads)))
            null.append(float((s_[:, None] * G).mean(0).norm() / norms.mean()))
        boot = []
        for _ in range(draws):
            idx = torch.from_numpy(rng.integers(0, len(grads), len(grads)))
            boot.append(float(G[idx].mean(0).norm() / norms[idx].mean()))
        return dict(observed=observed, analytic_null=float(norms.pow(2).sum().sqrt() / norms.sum()),
                    signflip_null_mean=float(np.mean(null)), signflip_null_q95=float(np.quantile(null, 0.95)),
                    signflip_p_value=float((np.sum(np.array(null) >= observed) + 1) / (draws + 1)),
                    bootstrap_ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                    per_plate_norms=[float(x) for x in norms])

    # Directional finite-difference check of autograd through FV on a heater-parameter direction.
    fd = []
    params = list(policy.parameters())
    for i in range(args.fd_plates):
        target = experiment.targets([i], SPLIT)
        seed = NOISE_BASE + 32 * i
        perturb.clear()
        policy.zero_grad(set_to_none=True)
        decoder.zero_grad(set_to_none=True)
        loss, _ = loss_for(experiment, target, seed)
        loss.backward()
        g = [p.grad.detach().clone() for p in params]
        gnorm = float(torch.sqrt(sum((x ** 2).sum() for x in g)))
        direction = [x / gnorm for x in g]
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            repeat = [float(loss_for(experiment, target, seed)[0]) for _ in range(2)]
            for eps in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
                values = []
                for sign in (1, -1):
                    for p, d, s0 in zip(params, direction, saved):
                        p.copy_(s0 + sign * eps * d)
                    values.append(float(loss_for(experiment, target, seed)[0]))
                for p, s0 in zip(params, saved):
                    p.copy_(s0)                                     # bit-exact restore
                numeric = (values[0] - values[1]) / (2 * eps)
                fd.append(dict(plate=i, eps=eps, analytic=gnorm, numeric=numeric,
                               relative_error=abs(numeric - gnorm) / max(abs(gnorm), 1e-30),
                               loss_eval_noise=abs(repeat[0] - repeat[1]),
                               noise_floor_relative_error=abs(repeat[0] - repeat[1]) / (eps * gnorm)))
        if any(not torch.equal(p, s0) for p, s0 in zip(params, saved)):
            raise RuntimeError('parameters not restored')

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (('per_plate_pass.csv', rows), ('measured_perturbation.csv', measured)):
        with (args.out / name).open('w', newline='', encoding='utf-8') as fh:
            keys = list(dict.fromkeys(k for r in data for k in r))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)

    passes = sorted({r['pass_index'] for r in rows})
    by_pass = {p: {k: float(np.nanmean([r.get(k, np.nan) for r in rows if r['pass_index'] == p]))
                   for k in ('grad_rms', 'grad_rms_zero_mean', 'first_order_loss_decrease_per_0p01_rms', 'map_spatial_std',
                             'descent_mean_inside_minus_outside', 'descent_footprint_corr')} for p in passes}
    meas = {f'rms_{a}': dict(mean_relative_change_descent=float(np.mean([m['relative_change_descent'] for m in measured if m['rms'] == a])),
                             mean_relative_change_ascent=float(np.mean([m['relative_change_ascent'] for m in measured if m['rms'] == a])),
                             n=sum(m['rms'] == a for m in measured)) for a in PERTURB_RMS}
    losses = [r['loss'] for r in rows if r['pass_index'] == 1]
    summary = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=manifest['sha256'], model_extension=model_extension,
                   plates=args.plates, split=SPLIT,
                   gradient_capture='base field tensor: physics path + reconstructor heating input if heating_history',
                   heating_history=bool(config['reconstruction']['heating_history']),
                   mean_loss=float(np.mean(losses)),
                   policy_grad_norm_mean=float(torch.stack([g.norm() for g in policy_grads]).mean()),
                   decoder_grad_norm_mean=float(torch.stack([g.norm() for g in decoder_grads]).mean()),
                   policy_coherence=coherence_stats(policy_grads), decoder_coherence=coherence_stats(decoder_grads),
                   measured_perturbation=meas, by_pass=by_pass, finite_difference=fd)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    show = {k: v for k, v in summary.items() if k not in ('by_pass',)}
    for c in ('policy_coherence', 'decoder_coherence'):
        show[c] = {k: v for k, v in summary[c].items() if k != 'per_plate_norms'}
    print(json.dumps(show, indent=2))


if __name__ == '__main__':
    main()
