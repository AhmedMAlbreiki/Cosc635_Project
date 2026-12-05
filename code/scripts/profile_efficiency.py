"""Efficiency profile of one checkpoint: parameters, FLOPs, peak GPU memory, time per plate.

One "acquisition" = probe + 6 heating passes (160 FV steps, 14 frames) + reconstruction,
as in evaluation. Also times decoder-only inference on a recorded sequence
(no simulator), which is the deployment path for real camera data.

Example
  python scripts/profile_efficiency.py --checkpoint models/3mm/checkpoint.json
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402


def load(checkpoint, device):
    manifest = json.loads(checkpoint.read_text(encoding='utf-8'))
    config = validate_config(manifest['config'])
    config['training'].update(device=device, resume_checkpoint='')
    experiment = core.Experiment(config, lambda: None)
    core.load_checkpoint(experiment, checkpoint, manifest=manifest)
    return experiment


def acquisition(experiment, batch, offset=0):
    target = experiment.targets(list(range(offset, offset+batch)), 'profile')
    features, _ = experiment.observe(target, [2_000_000_000 + 32*i for i in range(batch)], 2_000_000_000)
    return experiment.predict(features)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'efficiency.json')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment = load(args.checkpoint, args.device)
    result = dict(checkpoint=str(args.checkpoint), device=args.device,
                  gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
                  torch=torch.__version__)

    # Parameters and checkpoint size
    count = lambda m: sum(p.numel() for p in m.parameters())
    result['parameters'] = dict(reconstructor=count(experiment.decoder), heater=count(experiment.policy),
                                total=count(experiment.decoder)+count(experiment.policy), simulator=0)
    result['checkpoint_MB'] = (args.checkpoint.parent / 'weights.npz').stat().st_size / 1e6

    # FLOPs for one plate: whole acquisition, and networks only (via patched counters)
    with torch.no_grad():
        with FlopCounterMode(display=False) as total:
            acquisition(experiment, 1)
        nets = {'reconstructor': 0, 'heater': 0}
        decoder_step, policy_forward = experiment.decoder.step, experiment.policy.forward

        def counted(name, fn):
            def wrapper(*a, **k):
                with FlopCounterMode(display=False) as c:
                    out = fn(*a, **k)
                nets[name] += c.get_total_flops()
                return out
            return wrapper
        experiment.decoder.step = counted('reconstructor', decoder_step)
        experiment.policy.forward = counted('heater', policy_forward)
        acquisition(experiment, 1)
        experiment.decoder.step, experiment.policy.forward = decoder_step, policy_forward
    flops_total = total.get_total_flops()
    split = dict(total=flops_total, reconstructor=nets['reconstructor'], heater=nets['heater'],
                 simulator_and_camera=flops_total-nets['reconstructor']-nets['heater'])
    result['GFLOPs_per_plate'] = {k: v/1e9 for k, v in split.items()}
    result['GMACs_per_plate'] = {k: v/2e9 for k, v in split.items()}
    result['flop_convention'] = ('torch.utils.flop_counter: 2 FLOPs per multiply-add (GMACs = GFLOPs/2). '
                                 'Counts matmul/conv only; simulator figure covers its line-solve matmuls, '
                                 'elementwise ops count as zero.')
    result['memory_convention'] = 'peak_gpu_memory_MB = torch.cuda.max_memory_allocated (tensors only, excludes CUDA context/cache)'

    # Latency and peak memory for a full simulated acquisition (batch 1 and batch 2)
    timing = {}
    with torch.no_grad():
        for batch in (1, 2):
            acquisition(experiment, batch)          # warm-up
            sync(args.device)
            if args.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            times = []
            for r in range(args.repeats):
                sync(args.device)
                t0 = time.perf_counter()
                acquisition(experiment, batch, offset=r*batch)
                sync(args.device)
                times.append(time.perf_counter() - t0)
            timing[f'batch_{batch}'] = dict(
                seconds_per_acquisition_median=float(np.median(times)),
                seconds_per_plate_median=float(np.median(times))/batch,
                peak_gpu_memory_MB=torch.cuda.max_memory_allocated()/1e6 if args.device == 'cuda' else None)
    result['simulated_acquisition'] = timing

    # Decoder-only inference on the bundled recorded sequence (deployment path, no simulator)
    data = np.load(ROOT / 'example_readouts.npz')
    tensors = [torch.from_numpy(data[k]).to(args.device) for k in ('sequence_features', 'sequence_times_s', 'sequence_heating')]
    with torch.no_grad():
        experiment.decode_sequence(*tensors)
        sync(args.device)
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.repeats):
            sync(args.device)
            t0 = time.perf_counter()
            experiment.decode_sequence(*tensors)
            sync(args.device)
            times.append(time.perf_counter() - t0)
    result['recorded_sequence_decoder_only'] = dict(
        plates=int(tensors[0].shape[0]), frames=int(tensors[0].shape[1]),
        seconds_median=float(np.median(times)),
        peak_gpu_memory_MB=torch.cuda.max_memory_allocated()/1e6 if args.device == 'cuda' else None)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
