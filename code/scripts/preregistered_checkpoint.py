"""The preregistered evaluated checkpoint of a suite run, and a check that an evaluation came from it (Deviation 6).

  suite config with _suite.export_final (N2_wide_*, N3_cont_*): models/suite/<run>_final/checkpoint.json, the weights
      after the last update, with step == training.max_steps (docs/PREREGISTRATION.md: "The evaluated model is the
      final checkpoint, fixed now"; best validation _selected is secondary);
  every other suite config (A0, N1, ...): models/suite/<run>_selected/checkpoint.json (best validation).
Runs without a suite config (suite/configs/<run>.json) are not checked.

Used by scripts/evaluate_v3.py (refuses to write results/test_v3/<run> or results/validation_v3/<run> from another
checkpoint), scripts/analyze_suite.py confirm --panel test_v3 and scripts/threshold_calibration.py (both refuse
per-plate results whose summary.json names another checkpoint).
A summary that records heating_extension (every evaluate_v3 summary.json) must also have evaluated the suite
config's _suite.extension (None without one): a heating extension that adds no weight keys (amplify,
entropy_prior) lives only in the checkpoint's sidecar, so a missing or edited sidecar would otherwise go unnoticed.
"""
import json
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
SUITE_CONFIGS = CODE.parent / 'suite' / 'configs'
ROLES = ('final', 'selected')


def role_of(checkpoint):
    """'final' / 'selected' / 'other' from the checkpoint folder name (<run>_final, <run>_selected)."""
    folder = Path(str(checkpoint).replace('\\', '/')).parent.name
    return next((r for r in ROLES if folder.endswith('_' + r)), 'other')


def expected(run, configs=None):
    """dict(run, role, folder, step) of the preregistered evaluated checkpoint, or None (no suite config)."""
    path = Path(configs or SUITE_CONFIGS) / f'{run}.json'
    if not path.exists():
        return None
    cfg = json.loads(path.read_text(encoding='utf-8'))
    final = bool(cfg.get('_suite', {}).get('export_final'))
    role = 'final' if final else 'selected'
    return dict(run=run, role=role, folder=f'models/suite/{run}_{role}',
                step=cfg['training']['max_steps'] if final else None, config=str(path))


def check(run, summary, code_root=CODE, configs=None, where=None):
    """Raise ValueError unless `summary` (an evaluate_v3 summary.json dict, or None if missing) evaluated the
    preregistered checkpoint of `run`: folder <run>_<role>/checkpoint.json, the recorded role (if any), for 'final'
    step == training.max_steps, and, if <code_root>/models/suite/<run>_<role>/checkpoint.json exists, its sha256.
    Returns the expectation (None: no suite config, nothing checked)."""
    exp = expected(run, configs)
    if exp is None:
        return None
    label = where or run
    want = f'{exp["folder"]}/checkpoint.json'
    if summary is None:
        raise ValueError(f'{label}: summary.json missing, the evaluated checkpoint cannot be verified '
                         f'(preregistered model of {run}: {want})')
    checkpoint = str(summary.get('checkpoint') or '').replace('\\', '/')
    if '/'.join(checkpoint.split('/')[-2:]) != f'{run}_{exp["role"]}/checkpoint.json':
        raise ValueError(f'{label}: evaluated {summary.get("checkpoint")!r}, but the preregistered model of {run} is '
                         f'{want} ({exp["role"]})')
    if summary.get('checkpoint_role') not in (None, exp['role']):
        raise ValueError(f'{label}: checkpoint_role {summary.get("checkpoint_role")!r}, expected {exp["role"]!r}')
    if exp['step'] is not None and summary.get('checkpoint_step') != exp['step']:
        raise ValueError(f'{label}: evaluated step {summary.get("checkpoint_step")}, the final checkpoint of {run} '
                         f'must be step {exp["step"]} (training.max_steps)')
    if 'heating_extension' in summary:      # evaluate_v3's pre-run guard has no installed extension yet: not checked
        cfg = json.loads(Path(exp['config']).read_text(encoding='utf-8'))
        wanted, got = cfg.get('_suite', {}).get('extension') or None, summary['heating_extension']
        if (wanted is None) != (got is None) or (wanted is not None and _spec(got) != _spec(wanted)):
            raise ValueError(f'{label}: evaluated heating extension {got!r}, but the suite config of {run} has '
                             f'_suite.extension {wanted!r}')
    manifest = Path(code_root) / want
    if manifest.exists():
        sha = json.loads(manifest.read_text(encoding='utf-8'))['sha256']
        if summary.get('checkpoint_sha256') != sha:
            raise ValueError(f'{label}: evaluated checkpoint sha256 {summary.get("checkpoint_sha256")} differs from '
                             f'{manifest} ({sha})')
    return exp


def _spec(obj):
    """heating_ext.spec_from(obj) (imported lazily: it imports torch)."""
    scripts = str(Path(__file__).resolve().parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import heating_ext
    return heating_ext.spec_from(obj)


def read_summary(folder):
    """summary.json of a results folder, or None."""
    path = Path(folder) / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
