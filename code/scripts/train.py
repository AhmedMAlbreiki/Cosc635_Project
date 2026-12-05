"""Launch one training session with the unchanged engine worker.

The config file holds the pipeline settings (heating, reconstruction, camera, defects,
simulator, training). Missing keys take the engine defaults (validate_config).
Output: runs/<name>/ with request.json, console.log, learning_curve.json,
result.json and checkpoint_XXXXXX/ folders (best validation IoU kept).
Extensions (outside the hash-bound engine; the worker then runs through scripts/ext_worker.py):
  --extension        heating extension (scripts/heating_ext.py)
  --model-extension  reconstructor widths / LR schedule (scripts/model_ext.py); its sidecar model_extension.json
                     is written into the run folder, every checkpoint folder and every exported folder
  --export-final     also save the weights after the LAST update (runs/<name>/checkpoint_final/) and copy them to
                     the --export folder with '_selected' replaced by '_final' (else '<export>_final'), or FOLDER
  (automatic)        camera kind 'aitcc': the worker installs the batched AITCC camera (scripts/camera_ext.py,
                     ext_worker.py --camera-fast; same outputs as the engine's camera, recorded in request.json)

Example
  python scripts/train.py --config configs/uniform_baseline.json --name uniform_baseline
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path.insert(0, str(ENGINE))
from automation.studio_workbench_schema import validate_config  # noqa: E402


def final_export_folder(export):
    """Default --export-final folder: models/suite/X_selected -> models/suite/X_final, else <export>_final."""
    name = export.name
    return export.with_name(name[:-len('_selected')] + '_final' if name.endswith('_selected') else name + '_final')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--max-steps', type=int, help='override training.max_steps')
    ap.add_argument('--runtime-s', type=int, help='override training.runtime_s (<= 21600)')
    ap.add_argument('--export', type=Path, help='copy the selected (best validation) checkpoint here when done, '
                                                'e.g. models/uniform_baseline')
    ap.add_argument('--extension', type=Path, help='heating extension spec (scripts/heating_ext.py), e.g. '
                                                   'configs/suite/<name>.extension.json; default: plain engine')
    ap.add_argument('--model-extension', type=Path, help='model extension spec (scripts/model_ext.py: reconstructor '
                                                         'widths and/or LR schedule), e.g. '
                                                         'configs/suite/<name>.model_extension.json; default: none')
    ap.add_argument('--export-final', nargs='?', const='auto', default=None, metavar='FOLDER',
                    help='also export the FINAL checkpoint (weights after the last update) to FOLDER; default: the '
                         '--export folder with a trailing _selected replaced by _final, else <export>_final. '
                         'Needs --export; --export itself is unchanged (best validation)')
    args = ap.parse_args()
    export = None
    if args.export:
        export = args.export if args.export.is_absolute() else ROOT / args.export
        if export.exists():
            sys.exit(f'{export} already exists; choose a new --export folder (checked before training starts)')
    final_export = None
    if args.export_final:
        if export is None:
            sys.exit('--export-final needs --export')
        final_export = (final_export_folder(export) if args.export_final == 'auto' else
                        Path(args.export_final) if Path(args.export_final).is_absolute() else ROOT / args.export_final)
        if final_export.exists() or final_export.resolve() == export.resolve():
            sys.exit(f'{final_export} already exists or equals --export; choose a new final folder')
    model_spec = None
    if args.model_extension:
        sys.path.insert(0, str(ROOT / 'scripts'))
        import model_ext  # noqa: E402  (lazy: torch is not imported for spec handling)
        model_path = args.model_extension if args.model_extension.is_absolute() else ROOT / args.model_extension
        model_spec = model_ext.spec_from(json.loads(model_path.read_text(encoding='utf-8')))

    config = json.loads(args.config.read_text(encoding='utf-8'))
    training = config.setdefault('training', {})
    if args.max_steps:
        training['max_steps'] = args.max_steps
    if args.runtime_s:
        training['runtime_s'] = args.runtime_s
    resume = training.get('resume_checkpoint', '')
    if resume and not Path(resume).is_absolute():
        training['resume_checkpoint'] = str((ROOT / resume).resolve())
    config = validate_config(config)

    directory = ROOT / 'runs' / args.name
    directory.mkdir(parents=True, exist_ok=False)
    sources = {p.relative_to(ENGINE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (ENGINE / 'automation').glob('*.py')}
    request = dict(id=uuid.uuid4().hex, kind='training', config=config, source_sha256=sources,
                   new_independent_run=True, source_root=str(ENGINE))
    if config['training']['resume_checkpoint']:
        request['checkpoint_sha256'] = hashlib.sha256(Path(config['training']['resume_checkpoint']).read_bytes()).hexdigest()
    worker = ['-m', 'automation.studio_training_worker']
    if args.extension:
        extension = args.extension if args.extension.is_absolute() else ROOT / args.extension
        spec = json.loads(extension.read_text(encoding='utf-8'))
        request['heating_extension'] = dict(spec=spec, source_sha256={
            name: hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest()
            for name in ('heating_ext.py', 'ext_worker.py')})
        (directory / 'heating_extension.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
        worker = [str(ROOT / 'scripts' / 'ext_worker.py'), '--extension', str(directory / 'heating_extension.json')]
    if model_spec is not None or final_export is not None:
        if len(worker) == 2:                    # plain engine so far: switch to the extension worker
            worker = [str(ROOT / 'scripts' / 'ext_worker.py')]
        sha = {name: hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest()
               for name in ('model_ext.py', 'ext_worker.py')}
        if model_spec is not None:
            request['model_extension'] = dict(spec=model_spec, source_sha256=sha)
            model_ext.write_sidecar(directory, model_spec)
            worker += ['--model-extension', str(directory / model_ext.SIDECAR)]
        if final_export is not None:
            request['final_checkpoint'] = dict(folder='checkpoint_final', export=str(final_export), source_sha256=sha)
            worker += ['--save-final']
    if config['camera']['kind'] == 'aitcc':     # Deviation 8: batched AITCC camera (scripts/camera_ext.py)
        if worker[0] == '-m':                   # plain engine so far: switch to the extension worker
            worker = [str(ROOT / 'scripts' / 'ext_worker.py')]
        request['camera_extension'] = dict(kind='batched_aitcc_observe', source_sha256={
            name: hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest()
            for name in ('camera_ext.py', 'ext_worker.py')})
        worker += ['--camera-fast']
        print('camera kind aitcc: worker runs with the batched AITCC camera (scripts/camera_ext.py)', flush=True)
    (directory / 'request.json').write_text(json.dumps(request, indent=2), encoding='utf-8')

    with (directory / 'console.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-B', '-u', *worker,
                                    '--request', str(directory / 'request.json')], cwd=ENGINE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace')
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
    code = process.wait()
    if not (directory / 'result.json').exists():
        sys.exit(code or 1)
    result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    print(f"\n{result['status']}: {result.get('updates')} updates, stop reason: {result.get('termination_reason')}, "
          f"best validation IoU {result.get('best_validation_iou')}, checkpoint {result.get('checkpoint_path')}")
    if export and result.get('checkpoint_path'):
        import shutil
        shutil.copytree(Path(result['checkpoint_path']).parent, export)
        print('copied selected checkpoint to', export)
        if model_spec is not None:
            model_ext.write_sidecar(export, model_spec, exist_ok=True)
    if final_export is not None:
        if result.get('final_checkpoint_path'):
            import shutil
            shutil.copytree(Path(result['final_checkpoint_path']).parent, final_export)
            print(f"copied final checkpoint (step {result.get('final_checkpoint_step')}, validation IoU "
                  f"{result.get('final_validation_iou')}) to", final_export)
            if model_spec is not None:
                model_ext.write_sidecar(final_export, model_spec, exist_ok=True)
        else:
            print('final checkpoint NOT exported:', result.get('final_checkpoint_error', 'not saved by the worker'))
            code = code or 1
    sys.exit(code)


if __name__ == '__main__':
    main()
