"""Source-bound, no-retry supervision for one new local-only training pilot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import psutil


ROOT = Path(os.environ.get('THERMOGRAPHY_E2E_ROOT', Path(__file__).resolve().parents[1])).resolve()
SOURCES = ('__init__.py', 'end_to_end_training.py', 'end_to_end_runtime.py',
           'differentiable_thermal.py', 'learning_models.py', 'learning_geometry.py')
STAGES = ('profile', 'prepare', 'warmup', 'joint1', 'joint2', 'joint3', 'evaluate', 'report')
CAPS = (8, 106, 0, 154, 154, 154, 85, 0)
OLD_COMPUTE_LEASES = ('records/diverse_20260930T031339Z/local_compute.lock',
                     'records/learning_20260929T211515Z/coordinator.lock')
PROTECTED = ('records/defect_benchmark_20260930T130548Z/ledger.json',
             'records/defect_benchmark_20260930T130548Z/authorization.json',
             'records/defect_benchmark_20260930T130548Z/pdf_recovery_v1/ledger.json',
             'records/defect_benchmark_20260930T130548Z/pdf_recovery_v1/claim.json',
             'records/diverse_20260930T031339Z/ledger.json',
             'records/diverse_20260930T031339Z/authorization.json',
             'records/diverse_20260930T031339Z/closure_audit_boundary.json',
             'automation/.mechanical_job.lock', 'automation/.mechanical_delegation.json',
             'automation/differentiable_thermal.py', 'automation/learning_models.py',
             'automation/learning_geometry.py')


def stamp():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value, exclusive=False):
    path = Path(path)
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x', encoding='ascii') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
        with temporary.open('x', encoding='ascii') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def task_path(path):
    task = Path(path).resolve()
    if task.parent != ROOT / 'records' or not task.name.startswith('end_to_end_'):
        raise ValueError('Only an isolated end_to_end task record directory is supported')
    return task


def admit(task, authorization, *, seconds_remaining=0):
    deadline = datetime.fromisoformat(authorization['deadline_utc'].replace('Z', '+00:00'))
    if (deadline - datetime.now(timezone.utc)).total_seconds() <= seconds_remaining:
        raise TimeoutError('Fixed new-task deadline admission failed')
    for marker in ('STOP_AGENT_RUN', *authorization['stop_markers']):
        if os.path.lexists(ROOT / marker):
            raise RuntimeError('STOP marker present: ' + marker)
    if shutil.disk_usage(ROOT).free < 10 * 1024**3 or psutil.virtual_memory().available < 4 * 1024**3:
        raise RuntimeError('Disk/RAM admission failed')
    artifact_root = ROOT / 'runs' / task.name
    if artifact_root.exists() and sum(p.stat().st_size for p in artifact_root.rglob('*') if p.is_file()) > 1024**3:
        raise RuntimeError('New-task one-GB artifact ceiling reached')


def check_bindings(manifest):
    for relative, expected in manifest['protected'].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError('Protected binding changed: ' + relative)
    for name, expected in manifest['source_hashes'].items():
        if sha256(ROOT / 'automation' / name) != expected:
            raise RuntimeError('Admitted source changed: ' + name)
        if sha256(Path(manifest['snapshot']) / 'automation' / name) != expected:
            raise RuntimeError('Snapshot source changed: ' + name)


def check_prior_artifacts(task, ledger):
    for entry in ledger['stages']:
        if entry['status'] != 'accepted':
            raise RuntimeError('Previous worker has not been accepted')
        if sha256(task/(entry['stage']+'_supervisor.json')) != entry['supervisor_sha256']:
            raise RuntimeError('Prior supervisor receipt changed')
        folder = ROOT/'runs'/task.name/entry['stage']
        for name, expected in entry['artifacts'].items():
            if sha256(folder/name) != expected:
                raise RuntimeError('Prior accepted artifact changed: '+entry['stage']+'/'+name)


def initialize(task):
    task = task_path(task)
    authorization = read(task / 'authorization.json')
    admit(task, authorization)
    if tuple(authorization['stages']) != STAGES or authorization['mechanical_operations'] != 0:
        raise ValueError('Unsupported authorization scope')
    if sum(CAPS) > authorization['self_imposed_limits']['max_forward_reservations']:
        raise ValueError('Planned forwards exceed new-task allowance')
    if authorization['self_imposed_limits']['max_worker_seconds'] != 300:
        raise ValueError('Existing 300-second operation ceiling must remain')
    if (task / 'manifest.json').exists() or (task / 'ledger.json').exists():
        raise FileExistsError('Existing task must never be reinitialized')
    runs = ROOT / 'runs' / task.name
    package = runs / 'source' / 'automation'
    package.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    for name in SOURCES:
        path = ROOT / 'automation' / name
        shutil.copy2(path, package / name)
        source_hashes[name] = sha256(path)
        if sha256(package / name) != source_hashes[name]:
            raise RuntimeError('Source changed during snapshot')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name in SOURCES:
        committed = subprocess.check_output(['git', 'show', f'{head}:automation/{name}'], cwd=ROOT)
        if hashlib.sha256(committed).hexdigest() != source_hashes[name]:
            raise RuntimeError('Source has not been checkpointed: ' + name)
    for name in ('authorization.json', 'source_review.json'):
        relative = (task/name).relative_to(ROOT).as_posix()
        committed = subprocess.check_output(['git', 'show', f'{head}:{relative}'], cwd=ROOT)
        if hashlib.sha256(committed).hexdigest() != sha256(task/name):
            raise RuntimeError('Authority/review not checkpointed: '+name)
    review = read(task/'source_review.json')
    if (review['verdict'] != 'GO' or review['source_hashes'] != source_hashes
            or review['authorization_sha256'] != sha256(task/'authorization.json')):
        raise RuntimeError('Source-bound independent review does not match')
    manifest = dict(utc=stamp(), source_commit=head, source_hashes=source_hashes,
                    snapshot=str(package.parent), authorization_sha256=sha256(task/'authorization.json'),
                    review_sha256=sha256(task/'source_review.json'),
                    protected={p: sha256(ROOT/p) for p in PROTECTED},
                    preservation_scope='Explicit ledgers, claims and reused source; not a full archive audit')
    admit(task, authorization)
    write_json(task/'manifest.json', manifest, exclusive=True)
    write_json(task/'ledger.json', dict(status='ready', stages=[], reserved_forwards=0,
                                       source_commit=head, created_utc=stamp()), exclusive=True)
    return manifest


class WorkerGate:
    def __init__(self, task, stage):
        self.task = task_path(task)
        self.authorization = read(self.task/'authorization.json')
        self.manifest = read(self.task/'manifest.json')
        ledger = read(self.task/'ledger.json')
        if ledger['status'] != 'running' or ledger['stages'][-1]['stage'] != stage:
            raise RuntimeError('No matching pre-dispatch reservation')
        if sha256(self.task/'authorization.json') != self.manifest['authorization_sha256']:
            raise RuntimeError('Authority changed')
        self.runs = ROOT/'runs'/self.task.name
        self.output = self.runs/stage
        reservation = ledger['stages'][-1]
        token = os.environ.get('THERMOGRAPHY_E2E_DISPATCH')
        owner = read(ROOT/'records'/'end_to_end_compute.lock')
        if not token or token != reservation['dispatch_token'] or owner['dispatch_token'] != token:
            raise RuntimeError('Worker does not own the unique compute dispatch')
        parent = psutil.Process(owner['pid'])
        if parent.create_time() != owner['process_created']:
            raise RuntimeError('Compute coordinator identity changed')
        write_json(self.output/'worker_claim.json', dict(dispatch_token=token, pid=os.getpid(), utc=stamp()), exclusive=True)
        self.started, self.last_check = time.monotonic(), -1.
        self.seconds = 25 if stage == 'profile' else 285
        self.check()

    def check(self):
        now = time.monotonic()
        if now-self.started >= self.seconds:
            raise TimeoutError('Cooperative per-stage work ceiling reached')
        if now-self.last_check >= .5:
            admit(self.task, self.authorization)
            self.last_check = now


def reap_owned(process, descendants):
    errors = []
    for pid, created in descendants.items():
        try:
            child = psutil.Process(pid)
            if child.create_time() == created and child.is_running():
                child.terminate()
                child.wait(timeout=5)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            errors.append('Owned descendant did not exit: '+str(pid))
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        errors.append('Owned root did not exit')
    if errors:
        raise RuntimeError('; '.join(errors))


def run_stage(task, stage):
    started = time.monotonic()
    task = task_path(task)
    authorization, manifest, ledger = read(task/'authorization.json'), read(task/'manifest.json'), read(task/'ledger.json')
    if sha256(task/'authorization.json') != manifest['authorization_sha256']:
        raise RuntimeError('Authorization changed; no implicit renewal')
    if sha256(task/'source_review.json') != manifest['review_sha256']:
        raise RuntimeError('Approving review changed')
    index = len(ledger['stages'])
    if index >= len(STAGES) or stage != STAGES[index] or ledger['status'] != 'ready':
        raise RuntimeError('Stage out of order, already attempted, or task failed')
    seconds = 30 if stage == 'profile' else 300
    admit(task, authorization, seconds_remaining=seconds)
    check_bindings(manifest)
    check_prior_artifacts(task, ledger)
    for relative in OLD_COMPUTE_LEASES:
        if os.path.lexists(ROOT/relative):
            raise RuntimeError('Existing local compute lease is active or unresolved: '+relative)
    output = ROOT/'runs'/task.name/stage
    output.mkdir(exist_ok=False)
    lease_path = ROOT/'records'/'end_to_end_compute.lock'
    token = uuid.uuid4().hex
    owner = dict(dispatch_token=token, pid=os.getpid(), process_created=psutil.Process().create_time(),
                 stage=stage, task=task.name, utc=stamp())
    write_json(lease_path, owner, exclusive=True)
    # Reservation is durable before process creation; failed counts are not refunded.
    entry = dict(stage=stage, reserved_utc=stamp(), status='reserved', seconds=seconds,
                 reserved_forwards=CAPS[index], dispatch_token=token)
    ledger['stages'].append(entry)
    ledger['reserved_forwards'] += CAPS[index]
    ledger['status'] = 'running'
    write_json(task/'ledger.json', ledger)
    command = [sys.executable, '-B', '-m', 'automation.end_to_end_training', '--task', str(task), '--stage', stage]
    environment = os.environ.copy()
    environment.update(THERMOGRAPHY_E2E_ROOT=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                       THERMOGRAPHY_E2E_DISPATCH=token, MPLCONFIGDIR=str(output/'plot_cache'),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    error, process, descendants = None, None, {}
    with (output/'console.log').open('x', encoding='utf-8') as stream:
        try:
            admit(task, authorization)
            if time.monotonic()-started >= seconds:
                raise TimeoutError('Stage clock exhausted before launch')
            process = subprocess.Popen(command, cwd=manifest['snapshot'], env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            parent = psutil.Process(process.pid)
            created = parent.create_time()
            entry.update(pid=process.pid, process_created=created)
            write_json(task/'ledger.json', ledger)
            while process.poll() is None:
                admit(task, authorization)
                if time.monotonic()-started >= seconds:
                    raise TimeoutError('Hard owned-worker ceiling reached')
                try:
                    if parent.create_time() != created:
                        raise RuntimeError('Owned worker identity changed')
                    for child in parent.children(recursive=True):
                        descendants[child.pid] = child.create_time()
                except psutil.NoSuchProcess:
                    if process.poll() is None:
                        process.wait(timeout=.5)
                time.sleep(.2)
            if process.returncode != 0:
                raise RuntimeError('Worker exit code '+str(process.returncode))
        except BaseException as exc:
            error = repr(exc)
        finally:
            if process is not None:
                try:
                    reap_owned(process, descendants)
                except BaseException as exc:
                    error = str(error)+'; cleanup: '+repr(exc)
    try:
        admit(task, authorization)
        check_bindings(manifest)
        if time.monotonic()-started > seconds:
            raise TimeoutError('Measured stage exceeded its ceiling')
        if error is None:
            result = read(output/'result.json')
            if result['actual_forwards'] > CAPS[index] or result['stage'] != stage:
                raise RuntimeError('Invalid stage accounting receipt')
            entry['actual_forwards'] = result['actual_forwards']
            entry['artifacts'] = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    except BaseException as exc:
        error = str(error)+'; acceptance: '+repr(exc)
    entry.update(status='failed' if error else 'verified', error=error,
                 elapsed_seconds=time.monotonic()-started, finished_utc=stamp(),
                 owned_descendant_pids=sorted(descendants), no_retry=True)
    try:
        # A verified receipt is published first. Only a successful final admission
        # and publication may make the next stage ready; crashes remain reserved.
        write_json(task/(stage+'_supervisor.json'), entry, exclusive=True)
        entry['supervisor_sha256'] = sha256(task/(stage+'_supervisor.json'))
        if error is None:
            admit(task, authorization)
            if time.monotonic()-started >= seconds:
                raise TimeoutError('Acceptance exceeded the measured stage ceiling')
            if read(lease_path) != owner:
                raise RuntimeError('Compute ownership changed before release')
            entry['status'] = 'accepted'
        ledger['status'] = 'failed' if error else 'complete' if stage == 'report' else 'ready'
        write_json(task/'ledger.json', ledger)
        if error is None:
            admit(task, authorization)
            if time.monotonic()-started >= seconds:
                raise TimeoutError('Final publication exceeded the stage ceiling')
    except BaseException as exc:
        error = str(error)+'; publication: '+repr(exc)
        entry.update(status='failed', error=error)
        ledger['status'] = 'failed'
        write_json(task/'ledger.json', ledger)
    elapsed = time.monotonic()-started
    try:
        write_json(task/(stage+'_publication.json'), dict(elapsed_seconds=elapsed, error=error,
                   lease_retained_until_final_gate=True), exclusive=True)
        if error is None:
            admit(task, authorization)
            if time.monotonic()-started >= seconds:
                raise TimeoutError('Publication receipt exceeded the full operation ceiling')
            if read(lease_path) != owner:
                raise RuntimeError('Compute ownership changed before final release')
            lease_path.unlink()
    except BaseException as exc:
        error = str(error)+'; final receipt: '+repr(exc)
        entry.update(status='failed', error=error)
        ledger['status'] = 'failed'
        write_json(task/'ledger.json', ledger)
    print('\n'.join((output/'console.log').read_text(encoding='utf-8').splitlines()[-10:]), flush=True)
    print(json.dumps(entry), flush=True)
    if error:
        raise RuntimeError(error)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('init', *STAGES))
    parser.add_argument('--task', required=True)
    args = parser.parse_args()
    value = initialize(Path(args.task)) if args.command == 'init' else run_stage(Path(args.task), args.command)
    if args.command == 'init':
        print(json.dumps(value), flush=True)


if __name__ == '__main__':
    main()
