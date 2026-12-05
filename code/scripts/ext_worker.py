"""Run the unchanged engine training worker with extensions installed in-process.

  --extension <spec.json>        heating extension (scripts/heating_ext.py)
  --model-extension <spec.json>  reconstructor widths / LR schedule (scripts/model_ext.py)
  --save-final                   also save the weights after the last update as <run>/checkpoint_final/
  --camera-fast                  batched AITCC camera (scripts/camera_ext.py; no effect for other camera kinds)

Launched by scripts/train.py with cwd = engine/, exactly like the engine worker
(`python -m automation.studio_training_worker --request ...`); the worker still verifies the engine source hashes.
Usage: python ext_worker.py --request <run>/request.json [--extension <spec.json>] [--model-extension <spec.json>]
                            [--save-final] [--camera-fast]
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'engine'))
sys.path.insert(0, str(HERE))
import heating_ext  # noqa: E402
import model_ext  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--request', type=Path, required=True)
    ap.add_argument('--extension', type=Path, help='heating extension spec (scripts/heating_ext.py)')
    ap.add_argument('--model-extension', type=Path, help='model extension spec (scripts/model_ext.py)')
    ap.add_argument('--save-final', action='store_true', help='save the final weights as <run>/checkpoint_final/')
    ap.add_argument('--camera-fast', action='store_true', help='batched AITCC camera (scripts/camera_ext.py)')
    args = ap.parse_args()
    if args.camera_fast:
        import camera_ext
        camera_ext.install()
    if args.extension:
        heating_ext.install(json.loads(args.extension.read_text(encoding='utf-8')))
    if args.model_extension:
        model_ext.install(json.loads(args.model_extension.read_text(encoding='utf-8')))
    if args.save_final:
        model_ext.install_final_save()
    from automation import studio_training_worker as worker
    sys.argv = [worker.__file__, '--request', str(args.request)]
    return worker.main()


if __name__ == '__main__':
    sys.exit(main())
