"""Build the starting checkpoint for the uniform-heating baseline.

The baseline uses the same reconstructor architecture as the proposed model, with
uniform heating and no reconstruction feedback. Its reconstructor starts from the
proposed model's trained reconstructor weights (a head start for the baseline), and the
heater weights are unused under uniform heating. scripts/train.py then continues training
the reconstructor under uniform heating.

Example
  python scripts/make_uniform_init.py --source models/3mm/checkpoint.json --out models/uniform_init
"""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from automation import studio_training_core as core  # noqa: E402
from automation.studio_workbench_schema import validate_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.source.read_text(encoding='utf-8'))
    source = core.Experiment(validate_config(dict(manifest['config'], training=dict(manifest['config']['training'], device='cpu'))), lambda: None)
    core.load_checkpoint(source, args.source, manifest=manifest)

    config = json.loads(json.dumps(manifest['config']))
    config['heating'].update(closed_loop_strategy='uniform', reconstruction_feedback=False)
    config['training'].update(device='cpu', resume_checkpoint='')
    config = validate_config(config)
    torch.manual_seed(config['training']['seed'])
    target = core.Experiment(config, lambda: None)
    target.decoder.load_state_dict(source.decoder.state_dict(), strict=True)

    args.out.mkdir(parents=True, exist_ok=False)
    target.config['training']['device'] = 'cuda'
    core.save_checkpoint(target, args.out, 0, 0.0)
    print('wrote', args.out / 'checkpoint.json')


if __name__ == '__main__':
    main()
