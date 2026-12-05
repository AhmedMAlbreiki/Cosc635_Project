"""Build a function-preserving starting checkpoint for a changed pipeline config.

The engine refuses to continue a checkpoint when heating/reconstruction/camera/simulator
settings change. This script copies every decoder and heater tensor from a source
checkpoint into a fresh Experiment built from the TARGET config and saves it as step 0.
The only shape change it permits is extra INPUT channels on the first layer of either network:
the reconstructor's commanded-heating map (heating_history=True) and the three physical-size channels
of dimension-aware mode (width/50, height/50, thickness/3), which the engine inserts in the MIDDLE of
the input (heater: 2 frames, x, y, time, delta, [sizes], [feedback x2]; reconstructor: frame, time, delta,
[sizes], [heating]). Every source channel is mapped by name to its target position and new channels get
ZERO weight, so at the start both networks compute exactly what the source computed (size channels are
nonzero constants, so a misplaced mapping would change the output). --verify checks the reconstructor
and the heater numerically on random input (CPU, no FV).

No training, no FV simulation. engine/ is imported, never modified.

Example (run from the course code root, i.e. the folder holding engine/ and models/):
  python make_transfer_init.py --code-root . --source models/3mm/checkpoint.json \
      --target-config <suite>/configs/B1_history_L.json --out models/suite/B1_history_L_init --verify
"""
import argparse
import json
from pathlib import Path
import sys


# First-layer weights whose input channels may grow, and the engine's channel order for each network.
FIRST_LAYER = {'policy': ('encoder.0.weight',), 'decoder': ('encoder.0.body.0.weight', 'encoder.0.skip.weight')}


def layout(name, cfg):
    sizes = ['width', 'height', 'thickness'] if cfg['simulator']['size_mode'] == 'dimension_aware' else []
    if name == 'policy':
        return ['frame0', 'frame1', 'x', 'y', 'time', 'delta'] + sizes + (['feedback0', 'feedback1'] if cfg['heating']['reconstruction_feedback'] else [])
    return ['frame', 'time', 'delta'] + sizes + (['heating'] if cfg['reconstruction']['heating_history'] else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--target-config', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    root = args.code_root.resolve()
    sys.path.insert(0, str(root / 'engine'))
    import torch
    from automation import studio_training_core as core
    from automation.studio_workbench_schema import validate_config

    src_path = args.source if args.source.is_absolute() else root / args.source
    manifest = json.loads(src_path.read_text(encoding='utf-8'))
    src_cfg = validate_config(dict(manifest['config'], training=dict(manifest['config']['training'], device='cpu')))
    source = core.Experiment(src_cfg, lambda: None)
    core.load_checkpoint(source, src_path, manifest=manifest)

    target_cfg = json.loads(args.target_config.read_text(encoding='utf-8'))
    target_cfg.pop('_PROPOSED_NOT_EXECUTED', None)
    target_cfg.pop('_suite', None)
    target_cfg['training'].update(device='cpu', resume_checkpoint='')
    target_cfg = validate_config(target_cfg)
    torch.manual_seed(target_cfg['training']['seed'])
    target = core.Experiment(target_cfg, lambda: None)

    report = dict(copied=0, zero_padded_input_channels=[], source=str(src_path), source_sha256=manifest['sha256'])
    for name in ('decoder', 'policy'):
        s_state, t_model = getattr(source, name).state_dict(), getattr(target, name)
        t_state = t_model.state_dict()
        if set(s_state) != set(t_state):
            raise SystemExit(f'{name}: parameter names differ: {sorted(set(s_state) ^ set(t_state))}')
        new = {}
        for key, t in t_state.items():
            s = s_state[key]
            if s.shape == t.shape:
                new[key] = s.clone()
            elif (key in FIRST_LAYER[name] and s.ndim == 4 and t.ndim == 4 and s.shape[0] == t.shape[0]
                  and s.shape[2:] == t.shape[2:] and t.shape[1] > s.shape[1]):
                src_labels, tgt_labels = layout(name, src_cfg), layout(name, target_cfg)
                if (len(src_labels), len(tgt_labels)) != (s.shape[1], t.shape[1]) or not set(src_labels) <= set(tgt_labels):
                    raise SystemExit(f'{name}.{key}: channel layout {src_labels} -> {tgt_labels} does not match shapes')
                padded = torch.zeros_like(t)      # new channels (sizes, heating map) start at zero weight
                for i, label in enumerate(src_labels):
                    padded[:, tgt_labels.index(label)] = s[:, i]
                new[key] = padded
                report['zero_padded_input_channels'].append(
                    dict(key=f'{name}.{key}', new=[c for c in tgt_labels if c not in src_labels]))
            else:
                raise SystemExit(f'{name}.{key}: incompatible shapes {tuple(s.shape)} -> {tuple(t.shape)}')
            report['copied'] += 1
        t_model.load_state_dict(new, strict=True)

    if args.verify:
        source.decoder.eval(); target.decoder.eval(); source.policy.eval(); target.policy.eval()
        g = torch.Generator().manual_seed(0)
        n = target_cfg['simulator']['nxy']
        with torch.no_grad():
            s_state = t_state = None
            diff = 0.
            for j, t in enumerate((.3, .4, .55, .6)):
                frame = torch.randn(2, 1, n, n, generator=g)
                heat = torch.full((2, 1, n, n), .6) + .05 * torch.randn(2, 1, n, n, generator=g)
                a, s_state = source.decoder.step(frame, t, .1, heat, s_state, reconstruct=True)
                b, t_state = target.decoder.step(frame, t, .1, heat, t_state, reconstruct=True)
                diff = max(diff, float((a - b).abs().max()))
            report['verify_decoder_max_abs_logit_diff'] = diff
            if diff > 1e-5:
                raise SystemExit(f'Function not preserved: max |logit diff| = {diff}')
            # heater: same observation sequence and feedback through both, compare raw outputs
            fb = target_cfg['heating']['reconstruction_feedback']
            s_state = t_state = None
            pdiff = 0.
            for j, t in enumerate((.4, .6, .8, 1.0)):
                frame = torch.randn(2, 2, n, n, generator=g)  # two camera frames per pass
                feedback = torch.rand(2, 2, n, n, generator=g) if fb else None
                a, s_state = source.policy(frame, s_state, feedback, time_s=t, delta_s=.2)
                b, t_state = target.policy(frame, t_state, feedback, time_s=t, delta_s=.2)
                pdiff = max(pdiff, float((a - b).abs().max()))
            report['verify_policy_max_abs_output_diff'] = pdiff
            if pdiff > 1e-5:
                raise SystemExit(f'Heater function not preserved: max |output diff| = {pdiff}')

    args.out.mkdir(parents=True, exist_ok=False)
    target.config['training']['device'] = 'cuda'
    path = core.save_checkpoint(target, args.out, 0, 0.0)
    (args.out / 'transfer_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('wrote', path)


if __name__ == '__main__':
    main()
