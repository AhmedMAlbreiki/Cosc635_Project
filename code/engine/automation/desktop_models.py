"""Local-only desktop model metadata and an explicitly requested GGUF import.

No work happens on import. Only /api/tags and /api/show are read; neither is
inference or commissioning. No cloud fallback, pull, serve, estimator import,
or estimator execution exists here. Catalog rows are inspected on selection.

The coordinator supplies a work_dir beneath ~/Documents/ThermographyStudio,
or beneath its validated private workspace_root when explicitly provided.
work_dir is created if absent; files go in a new model-import-* child. The requested Ollama model
registration itself changes the already-running server's model store. Source
GGUF files are copied, never moved or edited. Only GGUF v2/v3 single-file imports
are supported, not adapters, projector bundles, or user-authored Modelfiles.
Magic/header checks cannot establish architecture or vision support.

Calls are blocking and intended for a coordinator background worker. A process-
local lock admits one import. Other clients must not concurrently create the
same name: Ollama create has no atomic create-if-absent operation. On timeout we
reap only our CLI child; server-side completion/cancellation is NOT established.
No automatic retry, deletion, or process-wide termination is attempted.
"""

import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time


HOST = '127.0.0.1'
PORT = 11434
HTTP_TIMEOUT_SECONDS = 3.0
MAX_RESPONSE_BYTES = 1024 * 1024
MIN_GGUF_BYTES = 24
MAX_GGUF_BYTES = 64 * 1024 ** 3
IMPORT_TIMEOUT_SECONDS = 300.0
CHILD_STOP_SECONDS = 3.0
MAX_LOG_BYTES = 64 * 1024
APP_WORKSPACE = Path.home() / 'Documents' / 'ThermographyStudio'
_IMPORT_LOCK = threading.Lock()
_ACTIVE_CHILD = None
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?(?::[A-Za-z0-9][A-Za-z0-9_.-]*)?\Z')


class _Failure(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.error = {'code': code, 'message': message, **details}


def _result(error=None, **fields):
    return {'ok': error is None, 'error': error, 'local_only': True,
            'cloud_fallback': False, 'commissioned': False, **fields}


def _name(name):
    if (not isinstance(name, str) or len(name) > 128 or not _NAME.fullmatch(name)
            or '..' in name):
        raise _Failure('invalid_name', 'Expected a safe model name, optionally namespace/name:tag, at most 128 ASCII characters.')
    return name


def _canonical(name):
    value = (name if ':' in name else name + ':latest').casefold()
    return value.removeprefix('library/')


def _remote(name, metadata):
    details = metadata.get('details')
    details = details if isinstance(details, dict) else {}
    return (name.lower().endswith((':cloud', '-cloud'))
            or any(record.get(key) for record in (metadata, details)
                   for key in ('remote_host', 'remote_model')))


def _compatibility(name='', metadata=None):
    info = {} if metadata is None else metadata
    capabilities = info.get('capabilities')
    vision = ('vision' in capabilities) if isinstance(capabilities, list) else None
    model_info = info.get('model_info', {})
    lengths = {key: value for key, value in model_info.items()
               if key.endswith('.context_length') and 'vision' not in key.split('.')
               and type(value) is int and value > 0}
    architecture = model_info.get('general.architecture')
    primary = lengths.get(str(architecture) + '.context_length')
    context = primary if primary is not None else (min(lengths.values()) if lengths else None)
    remote = _remote(name, info)
    if remote:
        status, reason = 'incompatible', 'Cloud/remote-backed models are not permitted.'
    elif metadata is None:
        status, reason = 'not_checked', 'Select this model to inspect local metadata.'
    elif vision is False:
        status, reason = 'incompatible', 'Ollama does not advertise vision capability.'
    elif vision is None or context is None:
        status, reason = 'unknown', 'Vision capability or language context length is missing from metadata.'
    else:
        status, reason = 'compatible', 'Local metadata advertises vision capability and a language context length.'
    return {'status': status, 'vision': vision, 'context_length': context,
            'context_lengths': lengths, 'remote': bool(remote), 'reason': reason,
            'basis': 'metadata_only', 'inference_tested': False, 'commissioned': False,
            'runtime_admitted': False,
            'limitations': ['Metadata is not an inference test or scientific commissioning.',
                            'Advertised context is not verified active context or packet retention.',
                            'Memory fit, image ingestion, policy validity, and accuracy remain unverified.']}


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('Duplicate JSON key: ' + key)
        value[key] = item
    return value


def _invalid_constant(value):
    raise ValueError('Non-finite JSON value: ' + value)


def _metadata(route, payload=None):
    if (route, payload is None) not in (('/api/tags', True), ('/api/show', False)):
        raise _Failure('invalid_route', 'Only tags and show metadata routes are allowed.')
    connection = None
    deadline = time.monotonic() + HTTP_TIMEOUT_SECONDS
    timer = None
    expired = threading.Event()
    try:
        connection = http.client.HTTPConnection(HOST, PORT, timeout=HTTP_TIMEOUT_SECONDS)
        connection.connect()
        sock = connection.sock

        def expire():
            expired.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        # Socket timeouts alone do not bound slow-drip response headers/bodies.
        timer = threading.Timer(max(0, deadline - time.monotonic()), expire)
        timer.daemon = True
        timer.start()
        body = None if payload is None else json.dumps(payload).encode('utf-8')
        connection.request('GET' if payload is None else 'POST', route, body=body,
                           headers={'Content-Type': 'application/json', 'Connection': 'close'})
        response = connection.getresponse()
        length = response.getheader('Content-Length')
        if length is not None:
            if not length.isascii() or not length.isdecimal():
                raise _Failure('invalid_response', 'Invalid Content-Length from local Ollama.')
            if int(length) > MAX_RESPONSE_BYTES:
                raise _Failure('response_too_large', 'Local metadata exceeds the response size limit.')
        chunks, size = [], 0
        while True:
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError('Absolute local metadata deadline exceeded')
            chunk = response.read1(min(65536, MAX_RESPONSE_BYTES + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > MAX_RESPONSE_BYTES:
                raise _Failure('response_too_large', 'Local metadata exceeds the response size limit.')
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError('Absolute local metadata deadline exceeded')
        raw = b''.join(chunks)
        if length is not None and size != int(length):
            raise _Failure('invalid_response', 'Truncated local metadata response.')
        if response.status != 200:
            raise _Failure('http_error', 'Local Ollama HTTP ' + str(response.status),
                           http_status=response.status, response_body=raw.decode('utf-8', errors='replace'))
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_object, parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise ValueError('Expected a JSON object')
        if value.get('error'):
            raise _Failure('ollama_error', str(value['error']))
        return value
    except _Failure:
        raise
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as error:
        code = ('http_timeout' if expired.is_set() or isinstance(error, TimeoutError)
                else 'invalid_response' if isinstance(error, (ValueError, RecursionError, http.client.HTTPException))
                else 'ollama_unavailable')
        raise _Failure(code, type(error).__name__ + ': ' + str(error)) from error
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        if connection is not None:
            connection.close()


def list_models() -> dict:
    """List installed tags; compatibility is checked lazily by inspect_model."""
    try:
        data = _metadata('/api/tags')
        if not isinstance(data.get('models'), list):
            raise _Failure('invalid_response', 'Local tags response must contain a models list.')
        models = []
        for item in data['models']:
            if not isinstance(item, dict):
                raise _Failure('invalid_response', 'Each local model must be an object.')
            name = item.get('name', item.get('model'))
            try:
                _name(name)
            except _Failure as error:
                raise _Failure('invalid_response', 'Unsafe model name in tags: ' + repr(name)) from error
            compatibility = _compatibility(name)
            if _remote(name, item):
                compatibility = _compatibility(name, {'remote_host': True})
            models.append({'name': name, 'size_bytes': item.get('size'),
                           'digest': item.get('digest'), 'modified_at': item.get('modified_at'),
                           'compatibility': compatibility})
        return _result(status='available', models=models)
    except _Failure as error:
        status = 'unavailable' if error.error['code'] in ('ollama_unavailable', 'http_timeout') else 'error'
        return _result(error.error, status=status, models=[])


def inspect_model(name) -> dict:
    """Report only advertised local vision/context metadata, never inference."""
    try:
        _name(name)
        data = _metadata('/api/show', {'model': name})
        if ('capabilities' in data and (not isinstance(data['capabilities'], list)
                or not all(isinstance(value, str) for value in data['capabilities']))):
            raise _Failure('invalid_response', 'Expected a string list of capabilities.')
        if not isinstance(data.get('model_info', {}), dict):
            raise _Failure('invalid_response', 'Expected model_info to be an object.')
        return _result(name=name, capabilities=data.get('capabilities'),
                       compatibility=_compatibility(name, data))
    except _Failure as error:
        return _result(error.error, name=name, capabilities=None, compatibility=None)


def _local_path(value, directory=False):
    try:
        path = Path(value)
        if not path.is_absolute() or '..' in path.parts:
            raise _Failure('invalid_path', 'An absolute path without parent traversal is required.')
        # Reject UNC, device namespaces, alternate streams, and directory junctions.
        if str(path).startswith(('\\\\', '//')) or any(':' in part for part in path.parts[1:]):
            raise _Failure('invalid_path', 'Network/device paths and alternate data streams are not supported.')
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise _Failure('invalid_path', 'Symlinks and reparse points are not permitted: ' + str(part))
        valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
        if not valid:
            raise _Failure('invalid_path', 'Expected a regular ' + ('directory: ' if directory else 'file: ') + str(path))
        return path
    except (OSError, ValueError, TypeError) as error:
        raise _Failure('invalid_path', type(error).__name__ + ': ' + str(error)) from error


def _open_gguf(value):
    path = _local_path(value)
    if path.suffix.lower() != '.gguf':
        raise _Failure('invalid_gguf', 'Only .gguf files are supported, not Modelfiles or adapters.')
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or getattr(before, 'st_file_attributes', 0) & 0x400:
        raise _Failure('invalid_path', 'GGUF must remain a regular non-linked file.')
    if not MIN_GGUF_BYTES <= before.st_size <= MAX_GGUF_BYTES:
        raise _Failure('invalid_size', 'GGUF size must be between 24 bytes and 64 GiB.', size_bytes=before.st_size)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0)
                         | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    stream = os.fdopen(descriptor, 'rb')
    try:
        actual = os.fstat(stream.fileno())
        if not stat.S_ISREG(actual.st_mode) or not os.path.samestat(before, actual) or actual.st_size != before.st_size:
            raise _Failure('source_changed', 'GGUF file changed while opening.')
        header = stream.read(MIN_GGUF_BYTES)
        if len(header) != MIN_GGUF_BYTES or header[:4] != b'GGUF':
            raise _Failure('invalid_gguf', 'Missing GGUF magic or truncated header.')
        if struct.unpack('<I', header[4:8])[0] not in (2, 3):
            raise _Failure('unsupported_gguf', 'Only little-endian GGUF versions 2 and 3 are supported.')
        stream.seek(0)
        return stream, actual
    except BaseException:
        stream.close()
        raise


def _workspace(value, workspace_root=None):
    try:
        root = APP_WORKSPACE if workspace_root is None else Path(workspace_root)
        path = Path(value)
        for label, candidate in (('workspace_root', root), ('work_dir', path)):
            if (not candidate.is_absolute() or '..' in candidate.parts
                    or str(candidate).startswith(('\\\\', '//'))
                    or any(':' in part for part in candidate.parts[1:])):
                raise _Failure('invalid_workspace', label + ' must be an absolute local path without parent traversal or alternate streams.')
        if not path.is_relative_to(root):
            raise _Failure('invalid_workspace', 'Import work_dir must be beneath ' + str(root))
        # Validate existing ancestors before mkdir, without resolving away links.
        existing = path
        while True:
            try:
                existing.lstat()
                break
            except FileNotFoundError:
                if existing.parent == existing:
                    raise _Failure('invalid_workspace', 'Workspace filesystem root does not exist: ' + str(existing))
                existing = existing.parent
        _local_path(existing, directory=True)
        path.mkdir(parents=True, exist_ok=True)
        return _local_path(path, directory=True)
    except (OSError, ValueError, TypeError) as error:
        raise _Failure('invalid_workspace', type(error).__name__ + ': ' + str(error)) from error


def _ollama_executable():
    if os.name == 'nt':
        candidates = [Path(os.environ[key]) / suffix for key, suffix in (
            ('LOCALAPPDATA', 'Programs/Ollama/ollama.exe'),
            ('ProgramFiles', 'Ollama/ollama.exe')) if os.environ.get(key)]
    else:
        candidates = [Path('/usr/local/bin/ollama'), Path('/usr/bin/ollama')]
    for candidate in candidates:
        try:
            return _local_path(candidate)
        except _Failure:
            continue
    raise _Failure('ollama_not_installed', 'No regular Ollama executable in the supported installation locations; the app will not launch or install Ollama.')


def _child_environment():
    allowed = {'systemroot', 'windir', 'temp', 'tmp', 'home', 'userprofile',
               'localappdata', 'appdata', 'lang', 'lc_all'}
    env = {key: value for key, value in os.environ.items() if key.lower() in allowed}
    env.update(OLLAMA_HOST='http://127.0.0.1:11434', OLLAMA_NO_CLOUD='1', NO_PROXY='127.0.0.1')
    return env


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _Failure('import_timeout', 'Local model import exceeded its 300-second deadline.')
    return remaining


def _check_collision(name, confirmed):
    catalog = list_models()
    if not catalog['ok']:
        raise _Failure(**catalog['error'])
    exists = any(_canonical(model['name']) == _canonical(name) for model in catalog['models'])
    if exists and not confirmed:
        raise _Failure('overwrite_confirmation_required', 'The model already exists; explicit confirmed=True is required.', name=name)
    return exists


def _stage(stream, original, folder, deadline):
    if shutil.disk_usage(folder).free < original.st_size + 16 * 1024 ** 2:
        raise _Failure('insufficient_space', 'App workspace lacks room for the staged GGUF plus 16 MiB headroom.')
    count = 0
    with (folder / 'model.gguf').open('xb') as target:
        while True:
            _remaining(deadline)
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            count += len(chunk)
            if count > original.st_size:
                raise _Failure('source_changed', 'GGUF grew during staging.')
            target.write(chunk)
    actual = os.fstat(stream.fileno())
    if count != original.st_size or actual.st_size != original.st_size or actual.st_mtime_ns != original.st_mtime_ns:
        raise _Failure('source_changed', 'GGUF changed during staging.')
    with (folder / 'Modelfile').open('x', encoding='ascii', newline='\n') as target:
        target.write('FROM ./model.gguf\n')


def _stop_child(child):
    """Retain the exact Popen handle; never look up or kill a PID/process name."""
    if child.poll() is not None:
        child.wait(timeout=CHILD_STOP_SECONDS)
        return
    termination_error = None
    try:
        child.terminate()
    except OSError as error:
        termination_error = error
    try:
        child.wait(timeout=CHILD_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            child.kill()
        except OSError:
            if child.poll() is None:
                raise
        child.wait(timeout=CHILD_STOP_SECONDS)
    if child.poll() is None and termination_error is not None:
        raise termination_error


def _create(executable, name, folder, deadline):
    global _ACTIVE_CHILD
    tail = bytearray()
    log_state = {'log_truncated': False, 'log_error': None}
    child = None
    reader = None
    error = None
    code = None
    _remaining(deadline)
    try:
        child = subprocess.Popen([str(executable), 'create', name, '-f', str(folder / 'Modelfile')],
            shell=False, cwd=str(folder), env=_child_environment(), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, close_fds=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        _ACTIVE_CHILD = child

        def drain():
            try:
                while True:
                    chunk = child.stdout.read(4096)
                    if not chunk:
                        break
                    tail.extend(chunk)
                    if len(tail) > MAX_LOG_BYTES:
                        del tail[:-MAX_LOG_BYTES]
                        log_state['log_truncated'] = True
            except (OSError, ValueError) as caught:
                log_state['log_error'] = type(caught).__name__ + ': ' + str(caught)

        reader = threading.Thread(target=drain, name='desktop-model-import-log', daemon=True)
        reader.start()
        code = child.wait(timeout=_remaining(deadline))
        if code != 0:
            error = {'code': 'import_failed', 'message': 'Ollama create exited with code ' + str(code), 'returncode': code}
    except (subprocess.TimeoutExpired, _Failure) as caught:
        error = {'code': 'import_timeout', 'message': type(caught).__name__ + ': ' + str(caught)}
    except KeyboardInterrupt:
        error = {'code': 'import_cancelled', 'message': 'Import interrupted; only the owned CLI child is stopped.'}
    except (OSError, RuntimeError) as caught:
        error = {'code': 'subprocess_error', 'message': type(caught).__name__ + ': ' + str(caught)}
    finally:
        if child is not None:
            try:
                _stop_child(child)
                _ACTIVE_CHILD = None
            except (OSError, subprocess.TimeoutExpired) as caught:
                error = {'code': 'child_cleanup_failed', 'message': type(caught).__name__ + ': ' + str(caught),
                         'original_error': error, 'further_imports_blocked': True}
            if reader is not None and reader.ident is not None:
                reader.join(timeout=CHILD_STOP_SECONDS)
            if reader is None or not reader.is_alive():
                child.stdout.close()
            else:
                log_state['log_error'] = 'Log reader did not reach EOF; output may be incomplete.'
    return {'error': error, 'returncode': code, 'log': bytes(tail).decode('utf-8', errors='replace'),
            'child_reaped': child is not None and _ACTIVE_CHILD is None,
            'server_state_unknown': child is not None and error is not None, **log_state}


def import_model(path, name, work_dir, confirmed=False, *, workspace_root=None) -> dict:
    """Register a staged local GGUF, then inspect metadata without inference.

    ok means registration and metadata inspection succeeded, not compatibility.
    imported is True only after a zero CLI exit; None means server state is
    unknown. An imported nonvision model is retained and labelled incompatible.
    confirmed must be a bool and authorizes replacement of this exact name only.
    workspace_root is the coordinator's validated private app workspace, not a
    client-controlled request field. None preserves the APP_WORKSPACE default.
    work_dir must lie within that root; root and ancestor links are rejected.
    Generated files are retained, except the potentially large staged GGUF after
    the owned child is reaped. No Ollama model is ever automatically removed.
    """
    result = _result(name=name, imported=False, compatibility=None, import_dir=None,
                     replaced_existing=False, log='', log_truncated=False,
                     log_error=None, returncode=None, child_reaped=False,
                     server_state_unknown=False, warnings=[])
    if not _IMPORT_LOCK.acquire(blocking=False):
        result.update(ok=False, error={'code': 'import_busy', 'message': 'Another model import is already managed by this app.'})
        return result
    folder = None
    try:
        if _ACTIVE_CHILD is not None:
            raise _Failure('import_busy', 'An earlier owned child has unresolved cleanup; no further import will start.')
        _name(name)
        if _remote(name, {}):
            raise _Failure('remote_model_forbidden', 'Cloud model names cannot be imported for local VLM use.')
        if type(confirmed) is not bool:
            raise _Failure('invalid_confirmation', 'confirmed must be exactly True or False.')
        workspace = _workspace(work_dir, workspace_root)
        deadline = time.monotonic() + IMPORT_TIMEOUT_SECONDS
        stream, original = _open_gguf(path)
        with stream:
            executable = _ollama_executable()
            result['replaced_existing'] = _check_collision(name, confirmed)
            _remaining(deadline)
            folder = Path(tempfile.mkdtemp(prefix='model-import-', dir=workspace))
            result['import_dir'] = str(folder)
            _stage(stream, original, folder, deadline)
        # Recheck after the potentially long copy; an unavailable server is not launched.
        result['replaced_existing'] = _check_collision(name, confirmed)
        outcome = _create(executable, name, folder, deadline)
        result.update(outcome)
        if outcome['error'] is not None:
            result.update(ok=False, imported=None if outcome['server_state_unknown'] else False)
        else:
            result['imported'] = True
            inspection = inspect_model(name)
            result.update(ok=inspection['ok'], error=inspection['error'], compatibility=inspection['compatibility'])
            if not inspection['ok']:
                result['warnings'].append('Registration completed but metadata inspection failed; model retained.')
            elif inspection['compatibility']['status'] != 'compatible':
                result['warnings'].append('Registered model is not metadata-compatible for local VLM use; model retained, not deleted.')
    except _Failure as error:
        result.update(ok=False, error=error.error)
    except (OSError, ValueError) as error:
        result.update(ok=False, error={'code': 'filesystem_error', 'message': type(error).__name__ + ': ' + str(error)})
    finally:
        if folder is not None and _ACTIVE_CHILD is None:
            try:
                (folder / 'model.gguf').unlink(missing_ok=True)
            except OSError as error:
                result['warnings'].append('Staged GGUF cleanup failed: ' + type(error).__name__ + ': ' + str(error))
        _IMPORT_LOCK.release()
    if result['server_state_unknown']:
        result['warnings'].append('Server-side import may have completed or may continue; inspect the catalog before any retry. No model was deleted.')
    return result


def estimator_catalog() -> list:
    """Static interface metadata only; no scientific module is loaded or called."""
    entries = [
        {'id': 'legacy_apparent_thickness', 'name': 'Legacy 1D apparent thickness',
         'interface': 'frozen apparent_thickness.py:fit(payload, calibration)',
         'interface_source': 'automation/apparent_thickness_study.py',
         'availability': 'requires separately configured frozen prototype and calibration',
         'representation': 'apparent remaining thickness / recession map',
         'limitations': ['Baseline only; apparent model parameters are not validated geometric depths.',
                         'Lateral diffusion and calibration bias limit quantitative interpretation.']},
        {'id': 'convex_support_plane', 'name': 'Convex support-plane inverse',
         'interface': 'automation.convex_inverse.fit(packet, predict, charge, convexity=True, ...)',
         'interface_source': 'automation/convex_inverse.py',
         'availability': 'requires caller-owned prediction and admission callbacks',
         'representation': 'ConvexCavity support planes / backside depth heightfield',
         'limitations': ['Bounded greedy stochastic search; cap stops do not establish convergence.',
                         'Quantitative recovery and uncertainty are not validated by this catalog.']},
        {'id': 'free_heightfield_baseline', 'name': 'Free heightfield baseline',
         'interface': 'automation.convex_inverse.fit(packet, predict, charge, convexity=False, ...)',
         'interface_source': 'automation/convex_inverse.py',
         'availability': 'requires caller-owned prediction and admission callbacks',
         'representation': 'FreeHeightfield without the convex support-plane prior',
         'limitations': ['Baseline bounded perturbation search, not a commissioned reconstruction method.',
                         'No calibrated uncertainty or generalization claim.']},
        {'id': 'multiscale_multistart', 'name': 'Multiscale multistart support-plane search',
         'interface': 'automation.multiscale_inverse.fit(packet, predict, charge, archive, protocol=..., frozen_protocol=..., admission=..., ...)',
         'interface_source': 'automation/multiscale_inverse.py',
         'availability': 'requires caller-owned prediction, durable archive, protocol and admission',
         'representation': 'ConvexCavity with coarse-to-fine deterministic pattern search',
         'limitations': ['Heuristic search; a completed minimum-step poll is not proof of optimality.',
                         'Interface availability does not authorize predictions or certify thermal accuracy.']},
    ]
    return [dict(entry, metadata_only=True, commissioned=False, accuracy=None,
                 accuracy_note='No accuracy claim is made by the desktop catalog.', runnable_here=False,
                 selection_mode='configuration_only', live_admission='requires_reviewed_live_admission')
            for entry in entries]
