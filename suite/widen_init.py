"""Build a function-preserving WIDENED start checkpoint for the reconstructor (Deviation 6, N2/N3).

The reconstructor of a plain engine checkpoint (24/48/72 channels) is widened to --widths by Net2Net duplication
inside each GroupNorm group (scripts/model_ext.py widen_reconstructor_state: every group of C/4 channels becomes the
same channels k times, so group statistics are unchanged; ConvLSTM hidden units are duplicated consistently in the
i/f/o/g chunks and in the value and h inputs; consumer weights are divided by k; zero-sum symmetry-breaking noise of
SD --noise x SD(tensor) on the duplicated incoming weights). The heater is copied unchanged. --widths 24 48 72 gives
a plain copy (N3). The result is saved with the engine's save_checkpoint as step 0 (validation_iou 0.0, like
make_transfer_init.py), with the sidecar model_extension.json (recon_widths, lr_schedule) and widen_report.json
(which also holds the init's copy divergence, model_ext.copy_divergence: per level ~ --noise).

--noise default 3e-3 (Deviation 6, amendment 2): 1e-3 left the copies almost identical under training (about 1% of
each AdamW update antisymmetric over 2-4 CPU smoke updates). The zero-sum noise changes the logits at second order
(max relative change on the 4 verification sequences, L: 4e-5 at 2e-3, 9e-5 at 3e-3, 2.6e-4 at 5e-3, 1e-3 at 1e-2,
9e-3 at 3e-2); 5e-3 (L), 1e-2 and 3e-2 already fail the 0.1 pp closed-loop gate below, 3e-3 passes it with no IoU
change in both arms.

Verification (CPU by default, no updates), for noise 0 and for the requested noise:
  random   : 6 timed decoder steps on random frames, source vs widened logits;
  sequence : the source's own closed-loop acquisition of --verify-plates validation plates (worker validation seeds),
             replayed through both decoders (every observation reconstructed);
  closed   : full closed-loop acquisition with the widened model (the heater sees the widened reconstructor's
             feedback), final-pass logits and plate IoU vs the source.
The noise-0 widening must reproduce the source logits to 1e-5 relative (max |diff| / max |logit|) or nothing is
written. The step-0 validation of the training run is the full-panel identity check (preregistered: within 0.1 pp).

Example (from the repo root):
  python suite/widen_init.py --source code/models/suite/A0_reference_L_selected/checkpoint.json \
      --widths 48 96 144 --out code/models/suite/N2_wide_L_init_noise3e-3
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, required=True, help='plain engine checkpoint.json (24/48/72)')
    ap.add_argument('--widths', type=int, nargs=3, required=True, metavar=('W1', 'W2', 'W3'))
    ap.add_argument('--out', type=Path, required=True, help='new folder (must not exist)')
    ap.add_argument('--noise', type=float, default=3e-3, help='symmetry-breaking noise, multiples of the tensor SD '
                                                              '(default 3e-3; see above)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr-final-fraction', type=float, default=0.1, help='lr_schedule written to the sidecar')
    ap.add_argument('--no-lr-schedule', action='store_true', help='sidecar lr_schedule null')
    ap.add_argument('--verify-plates', type=int, default=4, help='validation plates for the acquisition checks')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--code-root', type=Path, default=REPO / 'code')
    args = ap.parse_args()
    root = args.code_root.resolve()
    sys.path.insert(0, str(root / 'engine'))
    sys.path.insert(0, str(root / 'scripts'))
    import torch
    from automation import studio_training_core as core
    from automation.studio_workbench_schema import validate_config
    import model_ext

    source_path = (args.source if args.source.is_absolute() else Path.cwd() / args.source).resolve()
    out = (args.out if args.out.is_absolute() else Path.cwd() / args.out).resolve()
    if out.exists():
        raise SystemExit(f'{out} already exists')
    if (source_path.parent / 'heating_extension.json').exists():
        raise SystemExit('source has a heating extension; widen_init supports plain engine checkpoints only')
    source_side = model_ext.read_sidecar(source_path.parent)
    source_widths = model_ext.architecture(source_side)
    if source_widths != model_ext.DEFAULT_WIDTHS:
        raise SystemExit(f'source reconstructor is {source_widths}; widen_init starts from 24/48/72 only')
    widths = tuple(args.widths)
    spec = model_ext.spec_from(dict(recon_widths=list(widths), lr_schedule=None if args.no_lr_schedule else
                                    dict(kind='cosine', final_fraction=args.lr_final_fraction)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads(source_path.read_text(encoding='utf-8'))
    saved_training = dict(manifest['config']['training'], resume_checkpoint='')
    cfg = validate_config(dict(manifest['config'], training=dict(saved_training, device=args.device)))
    source = core.Experiment(cfg, lambda: None)          # plain engine class (nothing installed yet)
    core.load_checkpoint(source, source_path, manifest=manifest)
    if type(source.decoder) is not model_ext.engine_reconstructor_class():
        raise SystemExit('source reconstructor is not the engine class')
    model_ext.install(spec)
    torch.manual_seed(args.seed)
    target = core.Experiment(validate_config(json.loads(json.dumps(cfg))), lambda: None)
    if tuple(target.decoder.recon_widths) != widths:
        raise SystemExit('model extension did not take effect')
    target.policy.load_state_dict(source.policy.state_dict(), strict=True)
    source_state = {k: v.detach().cpu() for k, v in source.decoder.state_dict().items()}

    def load(state):
        expected = target.decoder.state_dict()
        if set(state) != set(expected) or any(tuple(state[k].shape) != tuple(expected[k].shape) for k in state):
            raise SystemExit('widened state does not match the widened class')
        target.decoder.load_state_dict({k: v.to(target.device) for k, v in state.items()}, strict=True)
        target.decoder.eval(), target.policy.eval()

    # ---- verification inputs: random sequence and the source's own acquisition on validation plates
    source.decoder.eval(), source.policy.eval()
    seed = cfg['training']['seed']
    plates = list(range(args.verify_plates))
    noise_seeds = [seed + 10_000_000 + i * 32 for i in plates]      # worker validate() seeds
    heat_seed = seed + 20_000_000
    t0 = time.time()
    with torch.no_grad():
        masks = source.targets(plates, 'validation')
        source.observe(masks, noise_seeds, heat_seed)
        source_final = source.loop_logits[-1].clone()
        source_iou = source.iou(source_final.sigmoid()[:, 0], masks).cpu()
        sequence = (source.sequence_features.clone(), source.sequence_times.tolist(), source.sequence_heating.clone())
        source_heating = source.sequence_heating.clone()
    acquisition_s = time.time() - t0

    def run_steps(decoder, frames, times, heating):
        logits, state, previous = [], None, 0.
        for j, t in enumerate(times):
            value, state = decoder.step(frames[:, j:j+1], t, t - previous, heating[:, j:j+1], state, reconstruct=True)
            previous = t
            logits.append(value)
        return torch.stack(logits, 1)

    g = torch.Generator().manual_seed(1234)
    n = cfg['simulator']['nxy']
    random_frames = torch.randn(2, 6, n, n, generator=g).to(target.device)
    random_heating = (0.6 + 0.05 * torch.randn(2, 6, n, n, generator=g)).to(target.device)
    random_times = [.3, .4, .55, .6, .75, .8]
    with torch.no_grad():
        reference_random = run_steps(source.decoder, random_frames, random_times, random_heating)
        reference_sequence = run_steps(source.decoder, *sequence)

    def stats(a, b):
        diff = float((a - b).abs().max())
        return dict(max_abs=diff, max_rel=diff / float(a.abs().max()))

    def verify(state):
        load(state)
        with torch.no_grad():
            report = dict(random=stats(reference_random, run_steps(target.decoder, random_frames, random_times, random_heating)),
                          sequence=stats(reference_sequence, run_steps(target.decoder, *sequence)))
            target.observe(masks, noise_seeds, heat_seed)
            final = target.loop_logits[-1]
            iou = target.iou(final.sigmoid()[:, 0], masks).cpu()
            report['closed_loop'] = dict(stats(source_final, final),
                                         heating_max_abs=float((source_heating - target.sequence_heating).abs().max()),
                                         iou_source=[float(v) for v in source_iou], iou_widened=[float(v) for v in iou],
                                         mean_iou_diff_pp=100 * float((iou - source_iou).mean()))
        return report

    verification = {}
    exact = model_ext.widen_reconstructor_state(source_state, source_widths, widths, noise=0.0, seed=args.seed)
    verification['noise_0'] = verify(exact)
    print(json.dumps(dict(noise_0=verification['noise_0']), indent=1), flush=True)
    if verification['noise_0']['sequence']['max_rel'] > 1e-5 or verification['noise_0']['random']['max_rel'] > 1e-5:
        raise SystemExit('widening is not function-preserving (noise 0): nothing written')
    final_state = exact
    if args.noise and widths != source_widths:
        final_state = model_ext.widen_reconstructor_state(source_state, source_widths, widths, noise=args.noise,
                                                          seed=args.seed)
        verification[f'noise_{args.noise:g}'] = verify(final_state)
        print(json.dumps({f'noise_{args.noise:g}': verification[f'noise_{args.noise:g}']}, indent=1), flush=True)
        if abs(verification[f'noise_{args.noise:g}']['closed_loop']['mean_iou_diff_pp']) > 0.1:
            raise SystemExit('symmetry-breaking noise moved the verification IoU by more than 0.1 pp: nothing written')
    load(final_state)

    # ---- save with the engine's save_checkpoint (model_ext writes the sidecar), then reload and compare
    out.mkdir(parents=True, exist_ok=False)
    target.config['training'] = dict(saved_training)
    path = core.save_checkpoint(target, out, 0, 0.0)
    if model_ext.read_sidecar(out) != spec:
        raise SystemExit('sidecar missing or different')
    saved = {k: v.detach().clone() for k, v in target.decoder.state_dict().items()}
    core.load_checkpoint(target, path)
    if any(not torch.equal(saved[k], v) for k, v in target.decoder.state_dict().items()):
        raise SystemExit('reloaded checkpoint differs')
    count = lambda model: sum(p.numel() for p in model.parameters())
    divergence = None
    if widths != source_widths:
        d = model_ext.copy_divergence({k: v.detach().cpu() for k, v in target.decoder.state_dict().items()},
                                      source_widths, widths)
        divergence = dict(levels=d['levels'], overall=d['overall'])
    report = dict(source=str(source_path), source_sha256=manifest['sha256'], source_step=manifest['step'],
                  source_validation_iou=manifest['validation_iou'], source_widths=list(source_widths),
                  widths=list(widths), spec=spec, noise=args.noise, seed=args.seed,
                  parameters=dict(source_reconstructor=count(source.decoder), widened_reconstructor=count(target.decoder),
                                  heater=count(target.policy)),
                  copy_divergence=divergence,
                  verification=verification, verify_plates=plates, device=args.device, torch=torch.__version__,
                  acquisition_seconds=acquisition_s,
                  checkpoint_sha256=json.loads(Path(path).read_text(encoding='utf-8'))['sha256'],
                  source_sha256_files=dict(model_ext.source_sha256('model_ext.py'),
                                           **{'widen_init.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
    with (out / 'widen_report.json').open('x', encoding='utf-8', newline='') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print('wrote', path)


if __name__ == '__main__':
    main()
