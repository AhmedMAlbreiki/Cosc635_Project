"""Isolated local adaptive-heating training; no Mechanical or archive access."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from automation.differentiable_thermal import FrozenThermalSimulator
from automation.learning_geometry import ID_FAMILIES, make_spec, render_depth
from automation.learning_models import build_model, depth_loss, soft_volumetric_iou


SAMPLES = (10, 20, 30, 40, 50, 60, 80, 100)
COUNTS = (20, 30, 30, 20)
NOISE_K = .001
SEED = 9301528
NAMESPACE = 'end_to_end_fresh_20260930_v1'
STAGES = ('profile', 'prepare', 'warmup', 'joint1', 'joint2', 'joint3', 'evaluate', 'report')
FORWARD_CAPS = (8, 106, 0, 154, 154, 154, 85, 0)


class HeatingPolicy(nn.Module):
    """Two future heat maps from two observed contrasts and known XY coordinates."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(4, 12, 5, padding=2), nn.Tanh(),
                                    nn.Conv2d(12, 12, 3, padding=1), nn.Tanh(),
                                    nn.Conv2d(12, 2, 3, padding=1))
        nn.init.normal_(self.layers[-1].weight, std=.001)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, observed_input):
        raw = F.avg_pool2d(self.layers(observed_input), 5, stride=1, padding=2).tanh()
        # Centering preserves exactly the fixed per-frame energy without clipping.
        return .5 + .24 * (raw - raw.mean((-2, -1), keepdim=True))


def policy_features(prefix_contrast):
    n = prefix_contrast.shape[-1]
    axis = torch.linspace(-1, 1, n, dtype=prefix_contrast.dtype, device=prefix_contrast.device)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    xy = torch.stack((x, y))[None].expand(prefix_contrast.shape[0], -1, -1, -1)
    return torch.cat((prefix_contrast / .05, xy), dim=1)


def history(fields):
    uniform = torch.full_like(fields[:, :1], .5)
    return torch.cat((uniform, fields, torch.zeros_like(uniform)), dim=1)


def reconstruction_features(temperature, reference, fields, noise):
    measured = temperature + noise
    # Known applied-map metadata conditions the decoder, but cannot bypass physics
    # as a loss-to-policy gradient route.
    return torch.cat(((measured - reference) / .05, (measured - 21.) / .5,
                      fields.detach()), dim=1)


def make_specs(split):
    if split not in ('train', 'validation', 'test', 'ood', 'healthy_control'):
        raise ValueError('Unknown split')
    families = ID_FAMILIES if split in ('train', 'validation', 'test') else (
        ('ring', 'crescent') if split == 'ood' else ('healthy',))
    repeats = 12 if split == 'train' else 1 if split == 'healthy_control' else 3
    base = {'train': 10000, 'validation': 20000, 'test': 30000,
            'ood': 40000, 'healthy_control': 50000}[split]
    return [make_spec(base + repeat * len(families) + i, family, namespace=NAMESPACE)
            for repeat in range(repeats) for i, family in enumerate(families)]


def fixed_fields():
    return torch.full((1, 2, 50, 50), .5)


def simulator(depth):
    model = FrozenThermalSimulator(depth, nz=12, dt_s=.01)
    if list(model.parameters()) or any(x.requires_grad for x in model.buffers()):
        raise RuntimeError('Physics must be frozen')
    return model


def noise_for(index, split):
    generator = torch.Generator().manual_seed(SEED + index + {'validation': 1000, 'test': 2000,
                                                            'ood': 3000, 'healthy_control': 4000}[split])
    return torch.randn((1, 8, 50, 50), generator=generator) * NOISE_K


def gradient_norm(values):
    if not values or any(v is None or not bool(torch.isfinite(v).all()) for v in values):
        raise RuntimeError('Missing or nonfinite gradient')
    return sum(float(v.detach().double().square().sum()) for v in values) ** .5


class Experiment:
    def __init__(self, output, previous, gate, forward_cap):
        self.output, self.previous, self.gate = Path(output), Path(previous), gate
        self.forward_cap, self.forwards = forward_cap, 0
        self.max_energy_error = 0.
        torch.set_num_threads(2)
        torch.manual_seed(SEED)
        self.healthy = simulator(torch.zeros(50, 50))

    def forward(self, model, fields):
        self.gate()
        if self.forwards >= self.forward_cap:
            raise RuntimeError('Stage forward allowance exhausted')
        self.forwards += 1
        result = model(history(fields), COUNTS, sample_steps=SAMPLES, check=self.gate)
        self.max_energy_error = max(self.max_energy_error,
                                   float((result.energy_J - result.input_energy_J).detach().abs().max()))
        if abs(float(result.input_energy_J[0, -1].detach()) - 10.) > 1e-4:
            raise RuntimeError('Matched 10 J energy constraint failed')
        return result.temperature_degC

    def save(self, name, value):
        self.gate()
        with (self.output / name).open('xb') as stream:
            torch.save(value, stream)

    def load(self, stage, name):
        return torch.load(self.previous / stage / name, map_location='cpu', weights_only=True)

    def adaptive(self, model, prefix_contrast, policy, reference_uniform, noise):
        observed = policy_features(prefix_contrast + noise[:, :2])
        fields = policy(observed)
        temperature = self.forward(model, fields)
        reference = self.forward(self.healthy, fields)
        if not torch.allclose((temperature[:, :2] - reference[:, :2]).detach(), prefix_contrast,
                              atol=1e-5, rtol=0):
            raise RuntimeError('Full replay changed the fixed observation prefix')
        return reconstruction_features(temperature, reference, fields, noise), fields, observed

    def profile(self):
        depth = torch.zeros(50, 50)
        depth[16:33, 19:31] = 1.2
        model, policy, decoder = simulator(depth), HeatingPolicy(), build_model('residual', 18)
        frozen = {k: v.clone() for k, v in model.named_buffers()}
        with torch.no_grad():
            uniform = self.forward(model, fixed_fields())
            reference = self.forward(self.healthy, fixed_fields())
        observed = policy_features(uniform[:, :2] - reference[:, :2]).requires_grad_(True)
        fields = policy(observed)
        start = time.perf_counter()
        temperature = self.forward(model, fields)
        healthy = self.forward(self.healthy, fields)
        prediction = decoder(reconstruction_features(temperature, healthy, fields, torch.zeros_like(temperature)))
        loss = depth_loss(prediction, depth[None, None])
        heat_grad, = torch.autograd.grad(loss, fields, retain_graph=True)
        input_grad, = torch.autograd.grad(loss, observed, retain_graph=True)
        loss.backward()
        result = dict(rollout_and_backward_seconds=time.perf_counter() - start,
                      loss=float(loss.detach()), loss_to_heat=gradient_norm([heat_grad]),
                      loss_to_observed_input=gradient_norm([input_grad]),
                      policy_gradient=gradient_norm([p.grad for p in policy.parameters()]),
                      physics_parameters=len(list(model.parameters())),
                      physics_buffers_unchanged=all(torch.equal(frozen[k], v) for k, v in model.named_buffers()))
        if min(result['loss_to_heat'], result['loss_to_observed_input'], result['policy_gradient']) <= 0:
            raise RuntimeError('End-to-end gradient path not demonstrated')
        if not result['physics_buffers_unchanged']:
            raise RuntimeError('Frozen physics changed')
        return result

    def prepare(self):
        data = {}
        with torch.no_grad():
            reference = self.forward(self.healthy, fixed_fields())
            for split in ('train', 'validation'):
                specs = make_specs(split)
                depths, temperatures = [], []
                for i, spec in enumerate(specs):
                    self.gate()
                    depth = torch.tensor(render_depth(spec), dtype=torch.float32)
                    temperatures.append(self.forward(simulator(depth), fixed_fields())[0])
                    depths.append(depth[None])
                    if i % 14 == 0:
                        print(json.dumps(dict(stage='prepare', split=split, specimen=i)), flush=True)
                data[split] = dict(specs=specs, depth=torch.stack(depths), temperature=torch.stack(temperatures))
        data['reference'] = reference
        self.save('data.pt', data)
        return dict(train_count=84, validation_count=21, test_read=False,
                    train_specimen_ids=[s['specimen_id'] for s in data['train']['specs']],
                    validation_specimen_ids=[s['specimen_id'] for s in data['validation']['specs']])

    def score_cached(self, decoder, data, reference):
        values = []
        decoder.eval()
        with torch.no_grad():
            for i in range(len(data['depth'])):
                self.gate()
                temperature = data['temperature'][i:i+1]
                prediction = decoder(reconstruction_features(temperature, reference, fixed_fields(),
                                                             noise_for(i, 'validation')))
                values.append(float(soft_volumetric_iou(prediction, data['depth'][i:i+1])))
        decoder.train()
        return float(np.mean(values))

    def warmup(self):
        data = self.load('prepare', 'data.pt')
        model = build_model('residual', 18)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        train = data['train']
        best, logs, selected = -1., [], None
        for update in range(400):
            self.gate()
            ids = torch.randint(0, len(train['depth']), (8,))
            temperature = train['temperature'][ids]
            noise = torch.randn_like(temperature) * NOISE_K
            features = reconstruction_features(temperature, data['reference'], fixed_fields().expand(8, -1, -1, -1), noise)
            prediction = model(features)
            loss = depth_loss(prediction, train['depth'][ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if (update + 1) % 50 == 0:
                value = self.score_cached(model, data['validation'], data['reference'])
                logs.append(dict(update=update+1, validation_iou=value, train_loss=float(loss.detach())))
                print(json.dumps(logs[-1]), flush=True)
                if value > best:
                    best, selected = value, copy.deepcopy(model.state_dict())
        self.save('warmup.pt', dict(decoder=selected, validation_iou=best, logs=logs))
        return dict(updates=400, batch_size=8, best_validation_iou=best, logs=logs)

    def joint(self, block):
        data = self.load('prepare', 'data.pt')
        warmup = self.load('warmup', 'warmup.pt')
        adaptive, baseline, policy = build_model('residual', 18), build_model('residual', 18), HeatingPolicy()
        adaptive.load_state_dict(warmup['decoder'])
        baseline.load_state_dict(warmup['decoder'])
        adaptive_opt = torch.optim.Adam(adaptive.parameters(), lr=.0001)
        baseline_opt = torch.optim.Adam(baseline.parameters(), lr=.0001)
        policy_opt = torch.optim.Adam(policy.parameters(), lr=.001)
        state = dict(best_baseline=copy.deepcopy(baseline.state_dict()),
                     best_adaptive=copy.deepcopy(adaptive.state_dict()),
                     best_policy=copy.deepcopy(policy.state_dict()),
                     best_baseline_score=-1., best_adaptive_score=-1.,
                     baseline_selected=None, adaptive_selected=None, logs=[])
        if block > 1:
            state = self.load('joint'+str(block-1), 'state.pt')
            for name, model in (('adaptive', adaptive), ('baseline', baseline), ('policy', policy)):
                model.load_state_dict(state[name])
            for name, optimizer in (('adaptive_opt', adaptive_opt), ('baseline_opt', baseline_opt), ('policy_opt', policy_opt)):
                optimizer.load_state_dict(state[name])
        train, reference = data['train'], data['reference']
        generator = torch.Generator().manual_seed(SEED + block)
        order = torch.randperm(84, generator=generator).tolist()[:56]
        gradient_evidence = None
        for ordinal, i in enumerate(order):
            self.gate()
            depth = train['depth'][i, 0]
            noise = torch.randn((1, 8, 50, 50), generator=generator) * NOISE_K
            uniform = train['temperature'][i:i+1]
            prefix = uniform[:, :2] - reference[:, :2]
            model = simulator(depth)
            features, fields, observed = self.adaptive(model, prefix, policy, reference, noise)
            prediction = adaptive(features)
            reconstruction_loss = depth_loss(prediction, depth[None, None])
            if ordinal == 0:
                heat_gradient, = torch.autograd.grad(reconstruction_loss, fields, retain_graph=True)
                policy_gradient = torch.autograd.grad(reconstruction_loss, tuple(policy.parameters()), retain_graph=True)
                gradient_evidence = dict(loss_to_heating=gradient_norm([heat_gradient]),
                                         reconstruction_loss_to_policy=gradient_norm(list(policy_gradient)))
                if min(gradient_evidence.values()) <= 0:
                    raise RuntimeError('Training reconstruction loss has no thermal policy gradient')
            smoothness = (fields[..., 1:] - fields[..., :-1]).square().mean() + (fields[..., 1:, :] - fields[..., :-1, :]).square().mean()
            loss = reconstruction_loss + .01 * smoothness + .001 * (fields - .5).square().mean()
            adaptive_opt.zero_grad(set_to_none=True)
            policy_opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(adaptive.parameters(), 1., error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            adaptive_opt.step()
            policy_opt.step()
            # The fixed-heating comparator receives exactly the same specimen,
            # measurement noise, optimizer type/rate and decoder update count.
            baseline_prediction = baseline(reconstruction_features(uniform, reference, fixed_fields(), noise))
            baseline_loss = depth_loss(baseline_prediction, depth[None, None])
            baseline_opt.zero_grad(set_to_none=True)
            baseline_loss.backward()
            nn.utils.clip_grad_norm_(baseline.parameters(), 1., error_if_nonfinite=True)
            baseline_opt.step()
            if ordinal % 7 == 0:
                print(json.dumps(dict(block=block, update=ordinal+1, adaptive_loss=float(reconstruction_loss.detach()),
                                      baseline_loss=float(baseline_loss.detach()))), flush=True)
        val_scores, field_deviations = [], []
        adaptive.eval()
        policy.eval()
        with torch.no_grad():
            val = data['validation']
            for i, depth in enumerate(val['depth']):
                noise = noise_for(i, 'validation')
                prefix = val['temperature'][i:i+1, :2] - reference[:, :2]
                features, fields, _ = self.adaptive(simulator(depth[0]), prefix, policy, reference, noise)
                val_scores.append(float(soft_volumetric_iou(adaptive(features), depth[None])))
                field_deviations.append(float((fields - .5).abs().mean()))
        score, baseline_score = float(np.mean(val_scores)), self.score_cached(baseline, data['validation'], reference)
        if score > state['best_adaptive_score']:
            state.update(best_adaptive=copy.deepcopy(adaptive.state_dict()), best_policy=copy.deepcopy(policy.state_dict()),
                         best_adaptive_score=score, adaptive_selected='joint'+str(block))
        if baseline_score > state['best_baseline_score']:
            state.update(best_baseline=copy.deepcopy(baseline.state_dict()), best_baseline_score=baseline_score,
                         baseline_selected='joint'+str(block))
        row = dict(block=block, adaptive_validation_iou=score, baseline_validation_iou=baseline_score,
                   mean_heater_deviation=float(np.mean(field_deviations)), gradient_evidence=gradient_evidence,
                   paired_training_indices=order)
        state['logs'].append(row)
        for name, model in (('adaptive', adaptive), ('baseline', baseline), ('policy', policy)):
            state[name] = model.state_dict()
        for name, optimizer in (('adaptive_opt', adaptive_opt), ('baseline_opt', baseline_opt), ('policy_opt', policy_opt)):
            state[name] = optimizer.state_dict()
        self.save('state.pt', state)
        if block == 3:
            self.save('selected.pt', dict(adaptive=state['best_adaptive'], baseline=state['best_baseline'],
                                         policy=state['best_policy'], adaptive_selected=state['adaptive_selected'],
                                         baseline_selected=state['baseline_selected'], input_contract='front temperatures + known heat maps only',
                                         selection='validation only; frozen before test generation'))
        return dict(updates=56, baseline_updates=56, **row,
                    best_adaptive_validation_iou=state['best_adaptive_score'],
                    best_baseline_validation_iou=state['best_baseline_score'])

    def evaluate(self):
        selected = self.load('joint3', 'selected.pt')
        adaptive, baseline, policy = build_model('residual', 18), build_model('residual', 18), HeatingPolicy()
        for name, model in (('adaptive', adaptive), ('baseline', baseline), ('policy', policy)):
            model.load_state_dict(selected[name])
            model.eval()
        rows, arrays = [], []
        with torch.no_grad():
            reference = self.forward(self.healthy, fixed_fields())
            for split in ('test', 'ood', 'healthy_control'):
                for i, spec in enumerate(make_specs(split)):
                    self.gate()
                    depth = torch.tensor(render_depth(spec), dtype=torch.float32)
                    model = simulator(depth)
                    uniform = self.forward(model, fixed_fields())
                    noise = noise_for(i, split)
                    features, fields, _ = self.adaptive(model, uniform[:, :2] - reference[:, :2], policy, reference, noise)
                    predictions = {'adaptive': adaptive(features),
                                   'baseline': baseline(reconstruction_features(uniform, reference, fixed_fields(), noise))}
                    row = dict(split=split, family=spec['family'], specimen_id=spec['specimen_id'],
                               mean_heater_deviation=float((fields - .5).abs().mean()),
                               future_frames_mean=[float(x) for x in fields.mean((-2, -1))[0]],
                               min_heater=float(fields.min()), max_heater=float(fields.max()))
                    for name, pred in predictions.items():
                        row[name+'_iou'] = float(soft_volumetric_iou(pred, depth[None, None]))
                        row[name+'_mae_mm'] = float((pred - depth[None, None]).abs().mean())
                        row[name+'_predicted_volume_mm3'] = float(pred.sum())
                    rows.append(row)
                    arrays.append(dict(spec=spec, depth=depth, adaptive=predictions['adaptive'][0, 0],
                                       baseline=predictions['baseline'][0, 0], heating=fields[0]))
        summaries = {}
        for split in ('test', 'ood', 'healthy_control'):
            subset = [r for r in rows if r['split'] == split]
            summaries[split] = {key: float(np.mean([r[key] for r in subset])) for key in
                               ('adaptive_iou', 'baseline_iou', 'adaptive_mae_mm', 'baseline_mae_mm')}
            summaries[split]['count'] = len(subset)
            summaries[split]['paired_improvements'] = sum(r['adaptive_iou'] > r['baseline_iou'] for r in subset)
        self.save('predictions.pt', arrays)
        return dict(summaries=summaries, cases=rows, selected={k: selected[k] for k in ('adaptive_selected', 'baseline_selected')},
                    metric='Continuous 3D IoU of 50x50 backside heightfields, not exact CAD IoU',
                    limitations=['Local synthetic physics only; no Ansys transfer or gradient validation.',
                                 'One seed, small pilot; held-out results not used for further model selection.',
                                 'One readout-conditioned decision produces two future maps, not repeated live control.',
                                 'Known healthy reference responses assume an available calibrated forward model.',
                                 'Applied maps also convey prefix information; this is not a heating-only causal ablation.',
                                 'Defects are backside heightfields, not arbitrary enclosed volumetric defects.'])

    def report(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        receipt = json.loads((self.previous / 'evaluate' / 'result.json').read_text())
        records = self.load('evaluate', 'predictions.pt')
        target = self.output / 'training_comparison.pdf'
        if target.exists():
            raise FileExistsError(target)
        with PdfPages(target) as pdf:
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.text(.07, .91, 'End-to-end adaptive heating: local pilot', fontsize=20)
            summary = receipt['summaries']
            lines = ['Frozen thermal physics; 50x50x12 cells; dt=0.01 s; identical 10 J input.',
                     '84 training / 21 validation; held-out 21 ID + 6 OOD + 1 healthy control.',
                     '400 shared warmup updates; 168 paired decoder updates + heating-policy updates.',
                     '0..0.2 s fixed prefix -> observed contrast -> two future heating maps -> cooling.', '']
            for split in ('test', 'ood'):
                value = summary[split]
                lines += [f"{split.upper()}: adaptive 3D grid IoU {value['adaptive_iou']:.4f}; fixed {value['baseline_iou']:.4f}",
                          f"Paired improvements: {value['paired_improvements']} / {value['count']}"]
            lines += ['', *receipt['limitations'], '', 'No STEP inputs, cloud requests, Mechanical calls, or old campaign renewal.']
            fig.text(.07, .82, '\n'.join(lines), fontsize=11, va='top', linespacing=1.6)
            pdf.savefig(fig)
            plt.close(fig)
            for i, (entry, scores) in enumerate(zip(records, receipt['cases'])):
                self.gate()
                fig, axes = plt.subplots(2, 3, figsize=(11.7, 8.3), constrained_layout=True)
                for ax, name, title in zip(axes[0], ('depth', 'baseline', 'adaptive'),
                                          ('Ground-truth depth', 'Fixed-heating reconstruction', 'Adaptive-heating reconstruction')):
                    im = ax.imshow(entry[name].numpy(), origin='lower', extent=(0, 50, 0, 50), vmin=0, vmax=2, cmap='viridis')
                    ax.set(title=title, xlabel='X (mm)', ylabel='Y (mm)')
                fig.colorbar(im, ax=list(axes[0]), label='Depth (mm)', shrink=.8)
                for j, ax in enumerate(axes[1, :2]):
                    heat = ax.imshow(entry['heating'][j].numpy(), origin='lower', extent=(0, 50, 0, 50), vmin=0, vmax=1, cmap='inferno')
                    ax.set(title=('Heat map 0.2..0.5 s', 'Heat map 0.5..0.8 s')[j], xlabel='X (mm)', ylabel='Y (mm)')
                fig.colorbar(heat, ax=list(axes[1, :2]), label='Fraction of 10000 W/m2', shrink=.8)
                axes[1, 2].axis('off')
                axes[1, 2].text(.02, .85, f"Fixed IoU: {scores['baseline_iou']:.4f}\nAdaptive IoU: {scores['adaptive_iou']:.4f}\n\nFixed MAE: {scores['baseline_mae_mm']:.4f} mm\nAdaptive MAE: {scores['adaptive_mae_mm']:.4f} mm\n\nLocal synthetic result only.", va='top', fontsize=12)
                fig.suptitle(f"{scores['split']} / {scores['family']} / specimen {i+1}", fontsize=15)
                pdf.savefig(fig)
                if i == 0:
                    fig.savefig(self.output / 'example.png', dpi=110)
                plt.close(fig)
        return dict(pdf=str(target), pages=len(records)+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    from automation.end_to_end_runtime import WorkerGate, write_json
    gate = WorkerGate(Path(args.task), args.stage)
    started = time.perf_counter()
    experiment = Experiment(gate.output, gate.runs, gate.check, FORWARD_CAPS[STAGES.index(args.stage)])
    function = (lambda: experiment.joint(int(args.stage[-1]))) if args.stage.startswith('joint') else getattr(experiment, args.stage)
    result = function()
    gate.check()
    result.update(stage=args.stage, actual_forwards=experiment.forwards, elapsed_seconds=time.perf_counter()-started,
                  maximum_energy_balance_error_J=experiment.max_energy_error)
    write_json(gate.output / 'result.json', result, exclusive=True)
    print(json.dumps(result if args.stage != 'evaluate' else result['summaries'], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
