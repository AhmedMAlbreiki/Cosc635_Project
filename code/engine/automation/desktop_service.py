"""Offline desktop workspace. No Mechanical, fitting, evaluator or inference imports."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import uuid

import numpy as np


PROJECT_SCHEMA = 'thermography_studio_project_v1'
LAST_ACQUISITION = 'runs/accuracy_20260922T183359Z/image_20260924T080500Z_f12e460a/completion.json'
MAX_JSON = 4 * 1024 * 1024
READOUT_UNITS = dict(time='s', coordinates='mm', temperature='degC')


def utc():
    return datetime.now(timezone.utc).isoformat()


def _plain_path(path, *, directory=False, allow_missing=False):
    path = Path(path).absolute()
    if ('..' in path.parts or str(path).startswith(('\\\\', '//'))
            or any(':' in part for part in path.parts[1:])):
        raise ValueError('Local paths without traversal or alternate streams required')
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Symlinks, junctions and reparse points are not permitted')
        expected = stat.S_ISDIR if component != path or directory else stat.S_ISREG
        if not expected(info.st_mode):
            raise ValueError('Expected a regular ' + ('directory' if directory or component != path else 'file'))
    return path


@contextmanager
def _pin_directory(path):
    """Keep a Windows directory from being renamed/replaced during an output."""
    _plain_path(path, directory=True)
    if os.name != 'nt':
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            yield
        finally:
            os.close(descriptor)
        return
    import ctypes
    from ctypes import wintypes

    class Information(ctypes.Structure):
        _fields_ = [('attributes', wintypes.DWORD), ('created', wintypes.FILETIME),
                    ('accessed', wintypes.FILETIME), ('written', wintypes.FILETIME),
                    ('volume', wintypes.DWORD), ('size_high', wintypes.DWORD),
                    ('size_low', wintypes.DWORD), ('links', wintypes.DWORD),
                    ('index_high', wintypes.DWORD), ('index_low', wintypes.DWORD)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    inspect = kernel.GetFileInformationByHandle
    inspect.argtypes = (wintypes.HANDLE, ctypes.POINTER(Information))
    inspect.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    # Share read/write but NOT delete; open the reparse point itself, not its target.
    handle = create(str(path), 0, 0x3, None, 3, 0x02000000 | 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = Information()
        if not inspect(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & 0x400 or not info.attributes & 0x10:
            raise ValueError('Output directory changed or is a reparse point')
        yield
    finally:
        close(handle)


@contextmanager
def _pin_directories(path):
    with ExitStack() as stack:
        if os.name != 'nt':
            # Resolve each component relative to its held parent, never a link.
            descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, descriptor)
            for name in path.parts[1:]:
                descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
                stack.callback(os.close, descriptor)
            yield descriptor
            return
        for component in (*reversed(path.parents), path):
            stack.enter_context(_pin_directory(component))
        yield None


def read_json(path, limit=MAX_JSON, *, expected_binding=None):
    path = _plain_path(path)
    if path.stat().st_size > limit:
        raise ValueError('Oversized JSON file refused')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Oversized JSON file refused')
    if expected_binding is not None and expected_binding != dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()):
        raise ValueError('Archive checksum mismatch: ' + path.name)
    return json.loads(data.decode('utf-8-sig'),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite JSON')))


def exclusive_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    with Path(path).open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def file_binding(path):
    path = _plain_path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('File changed while verifying')
    return dict(bytes=after.st_size, sha256=digest.hexdigest())


def _number(value, low, high, label, integer=False):
    if type(value) not in (int, float):
        raise ValueError(label + ' must be a finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(label + ' must be a finite number')
    if not low <= value <= high or (integer and int(value) != value):
        raise ValueError(label + ' outside supported range')
    return int(value) if integer else float(value)


def validate_project(value):
    from automation.desktop_geometry import generate_geometry
    from automation.desktop_models import estimator_catalog
    if not isinstance(value, dict) or value.get('schema') != PROJECT_SCHEMA:
        raise ValueError('Choose a Thermography Studio project JSON')
    if set(value) - {'schema', 'name', 'geometry', 'estimator', 'vlm_model', 'control_mode', 'limits', 'saved_utc'}:
        raise ValueError('Unknown project fields')
    name = value.get('name', '')
    if not isinstance(name, str) or not name.strip() or len(name) > 100 or any(ord(c) < 32 for c in name):
        raise ValueError('Project name must contain 1-100 printable characters')
    geometry = generate_geometry(value.get('geometry', {}))['parameters']
    estimator = value.get('estimator')
    if not isinstance(estimator, str) or estimator not in {entry['id'] for entry in estimator_catalog()}:
        raise ValueError('Unknown estimator')
    model = value.get('vlm_model', '')
    if not isinstance(model, str) or len(model) > 160 or any(ord(c) < 32 for c in model):
        raise ValueError('Invalid model selection')
    mode = value.get('control_mode', 'vlm')
    if mode not in ('manual', 'random', 'vlm'):
        raise ValueError('Unknown heating control mode')
    limits = value.get('limits', {})
    if not isinstance(limits, dict) or set(limits) != {'energy_J', 'temperature_C', 'iterations', 'runtime_s'}:
        raise ValueError('Incomplete run limits')
    limits = dict(energy_J=_number(limits['energy_J'], .1, 24, 'Energy'),
                  temperature_C=_number(limits['temperature_C'], 21.1, 30, 'Temperature'),
                  iterations=_number(limits['iterations'], 1, 20, 'Iterations', True),
                  runtime_s=_number(limits['runtime_s'], 60, 3600, 'Runtime', True))
    return dict(schema=PROJECT_SCHEMA, name=name.strip(), geometry=geometry,
                estimator=estimator, vlm_model=model, control_mode=mode, limits=limits)


def _numeric_array(value, ndim, label):
    try:
        raw = np.asarray(value, dtype=object)
        if raw.ndim != ndim or not raw.size or any(type(v) not in (int, float) for v in raw.flat):
            raise ValueError(label + ' must contain only numeric JSON values')
        values = np.asarray(value, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(label + ' must be finite')
        return values
    except (OverflowError, TypeError) as error:
        raise ValueError('Invalid numeric ' + label) from error


def _readout(value):
    required = {'times_s', 'temperatures_degC', 'units', 'x_mm', 'y_mm', 'z_mm'}
    if not isinstance(value, dict) or not required <= value.keys():
        raise ValueError('Incomplete archived front readout')
    times = _numeric_array(value['times_s'], 1, 'Readout times')
    values = _numeric_array(value['temperatures_degC'], 3, 'Readout temperatures')
    x = _numeric_array(value['x_mm'], 1, 'Readout X coordinates')
    y = _numeric_array(value['y_mm'], 1, 'Readout Y coordinates')
    if values.shape != (len(times), len(y), len(x)) or len(times) > 10000:
        raise ValueError('Malformed archived temperature array or coordinate shape')
    if np.any(times <= 0) or not np.all(np.diff(times) > 0):
        raise ValueError('Readout times must be positive and ordered')
    if any(np.any(a < 0) or np.any(a > 50) or not np.all(np.diff(a) > 0) for a in (x, y)):
        raise ValueError('Readout coordinates must be ordered within the plate')
    z = _number(value['z_mm'], 3, 3, 'Readout metadata front Z')
    if value['units'] != READOUT_UNITS:
        raise ValueError('Readout metadata must use seconds, mm and degC')
    return dict(times_s=times.tolist(), temperatures_degC=values.tolist(),
                units=dict(READOUT_UNITS), x_mm=x.tolist(), y_mm=y.tolist(), z_mm=z)


def _archive_metadata(completion):
    source = completion.get('source_commit')
    if not isinstance(source, str) or re.fullmatch(r'[0-9a-f]{40}', source) is None:
        raise ValueError('Archive requires a full source_commit')
    stamp = completion.get('completed_utc')
    if not isinstance(stamp, str):
        raise ValueError('Archive requires completed_utc')
    try:
        if datetime.fromisoformat(stamp.replace('Z', '+00:00')).tzinfo is None:
            raise ValueError('Timestamp has no offset')
    except ValueError as error:
        raise ValueError('Archive completed_utc must have a timezone') from error
    verification, equivalence, warnings = (completion.get(k) for k in ('output_verification', 'equivalence', 'warnings'))
    if not all(isinstance(v, dict) for v in (verification, equivalence, warnings)):
        raise ValueError('Archive requires verification, equivalence and warnings objects')
    if verification.get('passed') is not True or equivalence.get('passed') is not True:
        raise ValueError('Archive requires passed verification and equivalence records')
    verification = dict(passed=True,
        raw_maximum_degC=_number(verification.get('raw_maximum_degC'), -math.inf, math.inf, 'Verified maximum'),
        nodes=_number(verification.get('nodes'), 1, 2**53 - 1, 'Verified nodes', True),
        elements=_number(verification.get('elements'), 1, 2**53 - 1, 'Verified elements', True))
    equivalence = dict(passed=True, maximum_prefix_error_K=_number(
        equivalence.get('maximum_prefix_error_K'), 0, math.inf, 'Prefix error'))
    blocks = warnings.get('solver_exact_blocks')
    if not isinstance(blocks, list) or not all(isinstance(v, str) for v in blocks):
        raise ValueError('Recorded warning blocks must be a string list')
    warnings = dict(solver_exact_blocks=list(blocks),
        solver_warning_count=_number(warnings.get('solver_warning_count'), 0, 2**53 - 1, 'Warning count', True),
        solver_error_count=_number(warnings.get('solver_error_count'), 0, 2**53 - 1, 'Error count', True))
    return dict(source_commit=source, completed_utc=stamp, verification=verification,
                equivalence=equivalence, warnings=warnings)


class Workspace:
    def __init__(self, directory, project_root=None):
        raw = _plain_path(directory, directory=True, allow_missing=True)
        self.root = raw.resolve()
        self.project_root = Path(project_root).resolve() if project_root else None
        if self.project_root and self.root.is_relative_to(self.project_root):
            raise ValueError('Application outputs must be outside the research repository')
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in ('projects', 'exports', 'reports', 'imports', 'simulations'):
            target = self.root / folder
            _plain_path(target, directory=True, allow_missing=True)
            target.mkdir(exist_ok=True)
        self.files = {}
        self.archives = {}
        self.lock = threading.RLock()

    def _output_path(self, path, *, directory=False):
        path = Path(path).absolute()
        if not path.is_relative_to(self.root):
            raise ValueError('Only application outputs can be accessed')
        _plain_path(path, directory=directory)
        resolved = path.resolve(strict=True)
        if (not resolved.is_relative_to(self.root)
                or self.project_root and resolved.is_relative_to(self.project_root)):
            raise ValueError('Application output escapes its workspace')
        return resolved

    @contextmanager
    def new_output(self, folder, filename):
        """Exclusive owned output; hold directory handles for the entire write."""
        if folder not in ('projects', 'reports', 'simulations') or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', filename):
            raise ValueError('Unsupported application output name')
        parent = self._output_path(self.root / folder, directory=True)
        with _pin_directories(parent) as parent_fd:
            self._output_path(parent, directory=True)
            owned = parent / ('output-' + uuid.uuid4().hex)
            with ExitStack() as stack:
                if parent_fd is None:
                    owned.mkdir()
                    stack.enter_context(_pin_directory(owned))
                else:
                    os.mkdir(owned.name, dir_fd=parent_fd)
                    owned_fd = os.open(owned.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
                    stack.callback(os.close, owned_fd)
                path = owned / filename
                if parent_fd is None:
                    stream = stack.enter_context(path.open('xb'))
                else:
                    descriptor = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                         0o600, dir_fd=owned_fd)
                    stream = stack.enter_context(os.fdopen(descriptor, 'wb'))
                yield path, stream
                stream.flush()
                os.fsync(stream.fileno())

    def register(self, path):
        path = self._output_path(path)
        identity = uuid.uuid4().hex
        with self.lock:
            self.files[identity] = path
        return dict(id=identity, path=str(path), name=path.name)

    def registered(self, identity):
        with self.lock:
            path = self.files.get(identity)
        if path is None:
            raise ValueError('Unknown export')
        return self._output_path(path)

    def save_project(self, value):
        project = validate_project(value)
        project['saved_utc'] = utc()
        filename = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8] + '.thermo.json'
        data = json.dumps(project, indent=2, allow_nan=False).encode('utf-8')
        with self.new_output('projects', filename) as (path, stream):
            stream.write(data)
        return dict(project=project, file=self.register(path))

    def projects(self):
        result = []
        folder = self._output_path(self.root / 'projects', directory=True)
        paths = list(folder.glob('*.thermo.json'))
        for owned in folder.glob('output-*'):
            try:
                self._output_path(owned, directory=True)
                paths.extend(owned.glob('*.thermo.json'))
            except (ValueError, OSError):
                continue
        for path in sorted(paths, key=lambda p: p.name, reverse=True)[:100]:
            try:
                self._output_path(path)
                value = read_json(path, 128 * 1024)
                project = validate_project(value)
                saved = value.get('saved_utc')
                if saved is not None and not isinstance(saved, str):
                    raise ValueError('Invalid project timestamp')
                result.append(dict(name=project['name'], saved_utc=saved,
                                   file=self.register(path)))
            except (ValueError, OSError, TypeError, RecursionError):
                continue
        return result

    def load_project(self, path):
        path = Path(path)
        if not path.name.endswith('.thermo.json'):
            raise ValueError('Choose a .thermo.json project')
        return validate_project(read_json(path, 128 * 1024))

    def campaign_status(self):
        result = dict(live_execution_enabled=False, reason='Desktop live-run integration is not commissioned',
                      deadline_utc=None, expired=None, used=None, project_root=str(self.project_root or ''))
        if not self.project_root:
            return result
        path = self.project_root / 'records/accuracy_20260922T183359Z/ledger.json'
        try:
            ledger = read_json(path)
            deadline = datetime.fromisoformat(ledger['deadline_utc'].replace('Z', '+00:00'))
            result.update(deadline_utc=ledger['deadline_utc'], expired=datetime.now(timezone.utc) >= deadline,
                          used=ledger['used'])
            if result['expired']:
                result['reason'] = 'Research authorization expired. Design, export and archive review remain available.'
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['reason'] = 'Research ledger unavailable: ' + str(error)
        return result

    def load_archive(self, requested=None):
        if self.project_root is None:
            raise ValueError('Research project folder not configured')
        root = self.project_root
        path = Path(requested) if requested else root / LAST_ACQUISITION
        path = _plain_path(path).resolve(strict=True)
        if not path.is_relative_to(root / 'runs') or path.name != 'completion.json':
            raise ValueError('Choose an acquisition completion.json inside the research runs folder')
        completion = read_json(path)
        if (not isinstance(completion, dict) or completion.get('schema') != 'image_sequence_runtime_v1'
                or completion.get('status') != 'completed'):
            raise ValueError('Not a completed image-sequence acquisition')
        lifecycle = completion.get('lifecycle', {})
        if not isinstance(lifecycle, dict) or not all(lifecycle.get(k) is True for k in (
                'successful_observed_exit', 'admitted_task_tree_bound', 'completion_receipt_verified', 'observer_handles_closed')):
            raise ValueError('Successful supervised lifecycle receipt missing')
        metadata = _archive_metadata(completion)
        artifacts = completion.get('artifacts', {})
        if not isinstance(artifacts, dict):
            raise ValueError('Archive requires artifact bindings')

        def bound(name):
            filenames = {'front': 'front_observations.json', 'new_front': 'new_front_observations.json', 'replay': 'replay.json'}
            target = path.parent / 'case' / 'outputs' / filenames[name]
            ref = artifacts.get(name)
            if (not isinstance(ref, dict) or ref.get('path') != target.relative_to(root).as_posix()
                    or type(ref.get('bytes')) is not int or not 0 < ref['bytes'] <= MAX_JSON
                    or not isinstance(ref.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', ref['sha256'])):
                raise ValueError('Archive artifact must bind the expected readout/replay file: ' + name)
            expected = {k: ref[k] for k in ('bytes', 'sha256')}
            if name == 'replay':
                # Only bind its bytes. No replay fields or evaluator paths are parsed.
                _plain_path(target)
                if target.stat().st_size > MAX_JSON or file_binding(target) != expected:
                    raise ValueError('Archive checksum mismatch: replay')
                return None
            return read_json(target, expected_binding=expected)

        front, new = _readout(bound('front')), _readout(bound('new_front'))
        bound('replay')
        n = len(new['times_s'])
        if n > len(front['times_s']) or new['times_s'] != front['times_s'][-n:] or new['temperatures_degC'] != front['temperatures_degC'][-n:]:
            raise ValueError('New readout is not the exact full-history suffix')
        for key in ('units', 'x_mm', 'y_mm', 'z_mm'):
            if key not in front or new.get(key) != front[key]:
                raise ValueError('Readout metadata mismatch: ' + key)
        identity = uuid.uuid4().hex
        record = dict(id=identity, suite=path.parent.name, completion_path=str(path),
                      **metadata,
                      status='Recorded completed acquisition', hash_scope='Front readouts and replay; not a repeated full solver audit',
                      times_s=front['times_s'], temperatures_degC=front['temperatures_degC'],
                      x_mm=front['x_mm'], y_mm=front['y_mm'], new_times_s=new['times_s'],
                      completion_binding=file_binding(path), current_design_associated=False)
        with self.lock:
            self.archives[identity] = record
        return record

    def archive(self, identity):
        with self.lock:
            if identity not in self.archives:
                raise ValueError('Load an archived acquisition first')
            return self.archives[identity]
