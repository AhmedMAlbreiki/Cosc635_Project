"""Reconstructor width and learning-rate schedule extension outside the frozen engine (Deviation 6).

The engine (engine/automation, hash-bound, NOT edited) hard-codes the recurrent residual U-Net reconstructor at
24/48/72 channels and trains with a constant learning rate. This module patches, in-process only:

  recon_widths  [c1, c2, c3]: `automation.studio_temporal_models.RecurrentResidualUNet` is replaced by a subclass whose
                constructor is a line-for-line copy of the engine's with 24/48/72 -> c1/c2/c3 (attention dim c3,
                FFN 2*c3). The time-step code (`step`, `forward`) is inherited unchanged. Parameter names are the
                engine's; with [24, 48, 72] the state-dict keys, shapes, initialisation order and outputs are exactly
                the engine's (tests/test_model_ext.py). Widths must be multiples of 4 (GroupNorm(4, C)). The engine's
                Experiment imports the class at construction time, so the patch takes effect for every Experiment
                built after `install`.
  lr_schedule   {"kind": "cosine", "final_fraction": f}: while the worker's `train()` runs, `torch.optim.AdamW` and
                `torch.optim.Adam` are replaced by subclasses that, before every optimiser step, set the lr of every
                parameter group (reconstructor and heater) to base_lr * factor(k), k = 1..T the update index,
                factor(k) = f + (1 - f) * (1 + cos(pi (k - 1) / (T - 1))) / 2, i.e. 1 at the first update and f at
                the last. T = min(max_steps, epochs * ceil(train_samples / batch_size)), the worker's own update count
                (= training.max_steps for every suite config). The factors are written to <run>/lr_schedule.json.

Spec (JSON): {"recon_widths": [c1, c2, c3] or null, "lr_schedule": {"kind": "cosine", "final_fraction": f} or null};
missing keys mean null, unknown keys are rejected. The spec lives in a sidecar `model_extension.json` next to every
checkpoint.json written while the extension is installed (the engine's config schema rejects unknown keys).
Evaluation scripts call `install_for_checkpoint(path)`, which installs only the architecture (a no-op without a
sidecar); call it next to `heating_ext.install_for_checkpoint` (the two patch different engine attributes).

Also here: `install_final_save()` (worker saves the weights after the last update as <run>/checkpoint_final/, used by
train.py --export-final), `widen_reconstructor_state()` (function-preserving Net2Net x k widening, used by
suite/widen_init.py) and `copy_divergence()` (how far the k copies of each widened channel have separated, per level;
scripts/copy_divergence.py). torch and the engine are imported lazily, so spec handling needs neither.
"""
import hashlib
import json
import math
from pathlib import Path

SIDECAR = 'model_extension.json'
FINAL_DIR = 'checkpoint_final'
DEFAULT_WIDTHS = (24, 48, 72)
SPEC_KEYS = ('recon_widths', 'lr_schedule')
_installed = None        # canonical spec installed in this process
_classes = {}            # widths -> reconstructor class


# ---------------------------------------------------------------------------------------------------- spec / sidecar
def spec_from(obj):
    """Canonical spec {'recon_widths': [c1, c2, c3] | None, 'lr_schedule': {'kind', 'final_fraction'} | None}."""
    if obj is None:
        obj = {}
    if not isinstance(obj, dict):
        raise ValueError('model extension spec must be a JSON object')
    unknown = set(obj) - set(SPEC_KEYS)
    if unknown:
        raise ValueError(f'unknown model extension keys {sorted(unknown)}; allowed: {list(SPEC_KEYS)}')
    widths = obj.get('recon_widths')
    if widths is not None:
        if (not isinstance(widths, (list, tuple)) or len(widths) != 3
                or any(type(w) is not int or w <= 0 or w % 4 for w in widths)):
            raise ValueError(f'recon_widths must be three positive integers, each a multiple of 4 (got {widths!r})')
        widths = [int(w) for w in widths]
    lr = obj.get('lr_schedule')
    if lr is not None:
        if not isinstance(lr, dict) or set(lr) != {'kind', 'final_fraction'}:
            raise ValueError('lr_schedule must be {"kind": "cosine", "final_fraction": f}')
        if lr['kind'] != 'cosine':
            raise ValueError(f"lr_schedule.kind must be 'cosine' (got {lr['kind']!r})")
        f = lr['final_fraction']
        if type(f) not in (int, float) or not 0 <= f <= 1:
            raise ValueError(f'lr_schedule.final_fraction must be a number in [0, 1] (got {f!r})')
        lr = dict(kind='cosine', final_fraction=float(f))
    return dict(recon_widths=widths, lr_schedule=lr)


def architecture(spec):
    """Reconstructor widths a spec builds (None = the engine default 24/48/72)."""
    widths = spec_from(spec)['recon_widths']
    return tuple(widths) if widths else DEFAULT_WIDTHS


def source_sha256(*names):
    here = Path(__file__).resolve().parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}


def write_sidecar(folder, spec, exist_ok=False):
    """Write <folder>/model_extension.json (LF). With exist_ok, an existing sidecar must hold the same spec."""
    spec = spec_from(spec)
    side = Path(folder) / SIDECAR
    if side.exists():
        if not exist_ok:
            raise FileExistsError(side)
        if read_sidecar(side.parent) != spec:
            raise RuntimeError(f'{side} holds a different model extension spec')
        return side
    with side.open('x', encoding='utf-8', newline='') as stream:
        json.dump(spec, stream, indent=2)
        stream.write('\n')
    return side


def read_sidecar(folder):
    side = Path(folder) / SIDECAR
    if not side.exists():
        return None
    return spec_from(json.loads(side.read_text(encoding='utf-8')))


# ---------------------------------------------------------------------------------------------------- architecture
def engine_reconstructor_class():
    """The engine's own RecurrentResidualUNet (even after install replaced the module attribute)."""
    from automation import studio_temporal_models as tm
    return getattr(tm, '_model_ext_engine_class', tm.RecurrentResidualUNet)


def reconstructor_class(widths=DEFAULT_WIDTHS):
    """Width-parameterised copy of the engine reconstructor (a subclass: step/forward are the engine's)."""
    widths = tuple(spec_from(dict(recon_widths=list(widths)))['recon_widths'])
    if widths in _classes:
        return _classes[widths]
    from torch import nn
    from automation import studio_temporal_models as tm
    from automation.volumetric_accuracy_models import _Residual2d
    engine = engine_reconstructor_class()
    c1, c2, c3 = widths

    class WidthRecurrentResidualUNet(engine):
        recon_widths = widths

        # Line-for-line copy of engine RecurrentResidualUNet.__init__ (studio_temporal_models.py 67-94) with
        # 24 -> c1, 48 -> c2, 72 -> c3, 144 -> 2*c3; same module order (same parameter names and init RNG order).
        def __init__(self, nz, sizes=None, memory='convlstm', attention=False,
                     skips=True, heating_history=False, footprint=False):
            nn.Module.__init__(self)
            self.sizes, self.memory_kind = sizes, memory
            self.use_attention, self.skips, self.heating_history = attention, skips, heating_history
            channels = 3 + (3 if sizes else 0) + (1 if heating_history else 0)
            self.encoder = nn.ModuleList([_Residual2d(channels, c1), _Residual2d(c1, c2, 2),
                                          _Residual2d(c2, c3, 2)])
            self.cells = nn.ModuleList([tm.ConvLSTMCell(c, c) for c in (c1, c2, c3)]) if memory == 'convlstm' else nn.ModuleList()
            if attention:
                self.norm = nn.LayerNorm(c3)
                self.attention = nn.MultiheadAttention(c3, 4, batch_first=True)
                self.ffn_norm = nn.LayerNorm(c3)
                self.ffn = nn.Sequential(nn.Linear(c3, 2*c3), nn.GELU(), nn.Linear(2*c3, c3))
            self.up1, self.up0 = nn.Conv2d(c3, c2, 1), nn.Conv2d(c2, c1, 1)
            self.decode1, self.decode0 = _Residual2d(c2, c2), _Residual2d(c1, c1)
            self.footprint = footprint
            if footprint:
                self.footprint_head = nn.Conv2d(c1, 1, 1)
                return
            self.nz = nz
            self.slice_logits = nn.Conv2d(c1, nz, 1)
            self.voxel_projection = nn.Conv2d(c1, 4*nz, 1)
            self.refinement = nn.Sequential(nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
                                            nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU(),
                                            nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
                                            nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU())
            self.voxel_head = nn.Conv3d(4, 1, 1)

    name = f'RecurrentResidualUNet_{c1}_{c2}_{c3}'
    WidthRecurrentResidualUNet.__name__ = WidthRecurrentResidualUNet.__qualname__ = name
    _classes[widths] = WidthRecurrentResidualUNet
    return WidthRecurrentResidualUNet


# ---------------------------------------------------------------------------------------------------- lr schedule
def cosine_factor(update, total, final_fraction):
    """LR factor of optimiser update `update` (1-based) out of `total`: 1 at the first, final_fraction at the last."""
    if total <= 1:
        return 1.0
    t = min(max(update - 1, 0), total - 1) / (total - 1)
    return final_fraction + (1.0 - final_fraction) * 0.5 * (1.0 + math.cos(math.pi * t))


def scheduled_optimizer_class(base, total, final_fraction, record=None):
    """Subclass of a torch optimiser that sets every group's lr = base_lr * cosine_factor(k) before update k."""
    class CosineScheduled(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_ext_base_lrs = [group['lr'] for group in self.param_groups]
            self.model_ext_updates = 0

        def step(self, closure=None):
            if len(self.param_groups) != len(self.model_ext_base_lrs):
                raise RuntimeError('parameter groups changed after the optimiser was built')
            self.model_ext_updates += 1
            factor = cosine_factor(self.model_ext_updates, total, final_fraction)
            for group, lr in zip(self.param_groups, self.model_ext_base_lrs):
                group['lr'] = lr * factor
            if record is not None:
                record.append(factor)
            return super().step(closure)

    CosineScheduled.__name__ = CosineScheduled.__qualname__ = 'CosineScheduled' + base.__name__
    return CosineScheduled


def worker_total_updates(training):
    """The worker's own number of updates (studio_training_worker.py line 78)."""
    return min(training['max_steps'], training['epochs'] * math.ceil(training['train_samples'] / training['batch_size']))


def _install_lr_schedule(lr_spec):
    import torch
    from automation import studio_training_worker as worker
    original = worker.train
    final_fraction = lr_spec['final_fraction']

    def train(experiment, directory, gate, resume_manifest=None):
        total = worker_total_updates(experiment.config['training'])
        record = []
        saved = torch.optim.AdamW, torch.optim.Adam
        torch.optim.AdamW = scheduled_optimizer_class(saved[0], total, final_fraction, record)
        torch.optim.Adam = scheduled_optimizer_class(saved[1], total, final_fraction, record)
        try:
            result = original(experiment, directory, gate, resume_manifest)
        finally:
            torch.optim.AdamW, torch.optim.Adam = saved
        summary = dict(kind='cosine', final_fraction=final_fraction, total_updates=total, applied_updates=len(record),
                       first_factor=record[0] if record else None, last_factor=record[-1] if record else None)
        with (Path(directory) / 'lr_schedule.json').open('w', encoding='utf-8', newline='') as stream:
            json.dump(dict(summary, factors=record), stream, indent=1)
        result['lr_schedule'] = summary
        return result

    train.model_ext_lr_schedule = True
    worker.train = train


# ---------------------------------------------------------------------------------------------------- install
def install(spec):
    """Patch the engine in this process (idempotent for the same spec; an architecture-only spec with the same
    widths is accepted after a full one). Returns the canonical spec."""
    global _installed
    spec = spec_from(spec)
    if _installed is not None:
        if spec == _installed:
            return _installed
        if spec['lr_schedule'] is None and architecture(spec) == architecture(_installed):
            return _installed
        raise RuntimeError(f'a different model extension is already installed in this process: {_installed} vs {spec}')
    from automation import studio_temporal_models as tm
    from automation import studio_training_core as core
    if spec['recon_widths'] is not None:
        if not hasattr(tm, '_model_ext_engine_class'):
            tm._model_ext_engine_class = tm.RecurrentResidualUNet
        tm.RecurrentResidualUNet = reconstructor_class(spec['recon_widths'])
    if spec['lr_schedule'] is not None:
        _install_lr_schedule(spec['lr_schedule'])
    original_save = core.save_checkpoint

    def save(experiment, directory, step, score):
        path = original_save(experiment, directory, step, score)
        write_sidecar(directory, spec)
        return path

    core.save_checkpoint = save
    _installed = spec
    return spec


def installed():
    return _installed


def install_for_checkpoint(checkpoint_path):
    """Install the architecture recorded next to a checkpoint; returns the sidecar spec or None (no sidecar)."""
    spec = read_sidecar(Path(checkpoint_path).parent)
    if spec is None:
        return None
    if spec['recon_widths'] is not None:
        install(dict(recon_widths=spec['recon_widths'], lr_schedule=None))
    return spec


# ---------------------------------------------------------------------------------------------------- final checkpoint
def install_final_save():
    """After a completed training session, save the weights of the last update as <run>/checkpoint_final/ (engine
    save_checkpoint, so every installed sidecar is written too) and record it in the worker result. The worker itself
    keeps only best-validation checkpoints. The final update always has a validation (worker line 164), whose IoU is
    stored as the manifest's validation_iou."""
    from automation import studio_training_worker as worker
    if getattr(worker.train, 'model_ext_final_save', False):
        return
    original = worker.train

    def train(experiment, directory, gate, resume_manifest=None):
        result = original(experiment, directory, gate, resume_manifest)
        result['final_checkpoint_path'] = None
        metrics = result.get('metrics') or {}
        if result.get('status') != 'completed' or not result.get('updates'):
            result['final_checkpoint_error'] = 'session did not complete any update'
            return result
        if metrics.get('step') != result['updates'] or 'validation_iou' not in metrics:
            result['final_checkpoint_error'] = 'last update has no validation'
            return result
        try:
            from automation import studio_training_core as core
            gate.verify_sources()
            folder = Path(directory) / FINAL_DIR
            folder.mkdir()
            path = core.save_checkpoint(experiment, folder, result['updates'], metrics['validation_iou'])
            raw = Path(path).read_bytes()
        except Exception as error:  # noqa: BLE001 - training result kept; caller treats a missing final as failure
            import traceback
            traceback.print_exc()
            result['final_checkpoint_error'] = repr(error)
            return result
        result.update(final_checkpoint_path=path, final_checkpoint_step=result['updates'],
                      final_validation_iou=metrics['validation_iou'], final_validation_loss=metrics.get('validation_loss'),
                      final_checkpoint_manifest_binding=dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        return result

    train.model_ext_final_save = True
    worker.train = train


# ---------------------------------------------------------------------------------------------------- widening
def replication_index(old, new):
    """New channel -> old channel for widening `old` -> `new` = k * old inside GroupNorm(4, .) groups: new group g
    holds old group g's channels k times, so every group's mean and variance are unchanged. Returns (index, copy)."""
    import torch
    if old % 4 or new % 4 or new % old:
        raise ValueError(f'widening {old} -> {new}: widths must be multiples of 4 and new a multiple of old')
    k, m = new // old, old // 4
    index, copy = [], []
    for j in range(new):
        g, local = divmod(j, k * m)
        index.append(g * m + local % m)
        copy.append(local // m)
    return torch.tensor(index), torch.tensor(copy), k


def _spaces(name):
    """(output space, input space) of one reconstructor tensor. A space is None (not widened), a level L in 1..3
    (width c_L), ('gate', L) (ConvLSTM i/f/o/g chunks of c_L hidden units) or ('cat', L) (cell input [value, h])."""
    parts = name.split('.')
    head, leaf = parts[0], parts[-1]
    if head in ('encoder', 'decode1', 'decode0'):
        level = int(parts[1]) + 1 if head == 'encoder' else (2 if head == 'decode1' else 1)
        level_in = (level - 1 or None) if head == 'encoder' else level
        if parts[-2] == 'skip' or parts[-3:-1] == ['body', '0']:
            return level, (level_in if leaf == 'weight' else None)
        if parts[-3:-1] == ['body', '3']:
            return level, (level if leaf == 'weight' else None)
        if parts[-3:-1] in (['body', '1'], ['body', '4']):
            return level, None
    elif head == 'cells':
        level = int(parts[1]) + 1
        return ('gate', level), (('cat', level) if leaf == 'weight' else None)
    elif head in ('up1', 'up0'):
        out, inp = (2, 3) if head == 'up1' else (1, 2)
        return out, (inp if leaf == 'weight' else None)
    elif head in ('slice_logits', 'voxel_projection', 'footprint_head'):
        return None, (1 if leaf == 'weight' else None)
    elif head in ('refinement', 'voxel_head'):
        return None, None
    elif head in ('norm', 'attention', 'ffn_norm', 'ffn'):
        return 'attention', None
    raise KeyError(f'unmapped reconstructor tensor {name}')


def _space_index(space, maps, source_widths):
    """(new -> old index, copy number, k) along the tensor dimension of one widened space (see _spaces)."""
    import torch
    if isinstance(space, int):
        return maps[space]
    kind, level = space
    idx, copy, k = maps[level]
    old = source_widths[level - 1]
    if kind == 'gate':
        return torch.cat([q * old + idx for q in range(4)]), copy.repeat(4), k
    return torch.cat([idx, old + idx]), copy.repeat(2), k


def widen_reconstructor_state(state, source_widths, target_widths, noise=0.0, seed=0):
    """Function-preserving Net2Net widening of a reconstructor state dict (k = target/source per level, integer).

    Every widened channel is a copy of a source channel inside the same GroupNorm group (replication_index); ConvLSTM
    hidden units are copied identically in the i, f, o and g chunks, and in the value and h input columns, so h and c
    are copies too. Consumer weights (input columns) are divided by k, so every sum is unchanged. Symmetry breaking:
    the incoming weights of the k copies of each channel (rows of every weight tensor whose output is widened) get
    zero-sum Gaussian noise of SD noise * SD(widened tensor); zero-sum keeps the function to first order. Biases,
    GroupNorm affine parameters and the depth head get no noise. Returns a new state dict (float32)."""
    import torch
    src, tgt = tuple(source_widths), tuple(target_widths)
    maps = {level: replication_index(s, t) for level, (s, t) in enumerate(zip(src, tgt), 1)}
    if any(k > 1 for _, _, k in maps.values()) and any(_spaces(n)[0] == 'attention' for n in state):
        raise NotImplementedError('widening with temporal attention is not supported')

    def index(space):
        return _space_index(space, maps, src)

    generator = torch.Generator().manual_seed(int(seed))
    widened = {}
    for name in sorted(state):
        tensor = torch.as_tensor(state[name]).detach().cpu().to(torch.float32)
        out_space, in_space = _spaces(name)
        new = tensor.clone()
        if out_space == 'attention':
            widened[name] = new.contiguous()
            continue
        if in_space is not None:
            idx, _, k = index(in_space)
            new = new.index_select(1, idx) / k
        if out_space is not None:
            idx, _, k = index(out_space)
            rows = new.shape[0]
            new = new.index_select(0, idx)
            if noise and k > 1 and new.ndim >= 2:
                draw = torch.randn(new.shape, generator=generator, dtype=torch.float64)
                draw = draw * (noise * float(new.double().std()))
                mean = torch.zeros((rows, *new.shape[1:]), dtype=torch.float64).index_add_(0, idx, draw) / k
                draw = (draw - mean.index_select(0, idx)) * math.sqrt(k / (k - 1))
                new = (new.double() + draw).to(torch.float32)
        widened[name] = new.contiguous()
    return widened


def copy_divergence(state, source_widths, target_widths, reference=None):
    """Symmetry diagnostic of a widened reconstructor state (same widths and names as widen_reconstructor_state).

    Every widened channel is one of k copies of a source channel (replication_index). Per level L (1..3; ConvLSTM gate
    rows and [value, h] input columns count to their level), over every weight tensor (ndim >= 2):
      rows     sqrt(sum_j ||w_j - mean_g(j)||^2 / sum_j ||mean_g(j)||^2), w_j the incoming weights (output row) of copy
               j and mean_g(j) the mean over the k copies of its source row; for k = 2 this is exactly
               ||w_p - w_q|| / ||w_p + w_q|| pooled over the copy pairs (p, q);
      columns  the same over the consumer weights (input columns) of the copies.
    0 means the copies are identical (the network computes what the narrow one does, no added capacity). With
    `reference` (a state of the same widths, e.g. the start checkpoint), the same is computed on state - reference:
    the antisymmetric / symmetric ratio of the update since the reference. Levels with k = 1 are not reported.
    Returns dict(levels={'1': dict(rows, rows_tensors, columns, columns_tensors)}, overall=dict(rows, columns),
    tensors={name: dict(rows, columns)})."""
    import torch
    src, tgt = tuple(source_widths), tuple(target_widths)
    maps = {level: replication_index(s, t) for level, (s, t) in enumerate(zip(src, tgt), 1)}
    sums = {}                       # (level, 'rows' | 'columns') -> [deviation, mean square]
    per_tensor = {}

    def split(tensor, space, dim):
        idx, _, k = _space_index(space, maps, src)
        if k == 1:
            return None
        x = tensor.movedim(dim, 0).reshape(tensor.shape[dim], -1)
        groups = int(idx.max()) + 1
        mean = (torch.zeros((groups, x.shape[1]), dtype=torch.float64).index_add_(0, idx, x) / k).index_select(0, idx)
        return float((x - mean).pow(2).sum()), float(mean.pow(2).sum())

    ratio = lambda dev, msq: math.sqrt(dev / msq) if msq > 0 else None
    for name in sorted(state):
        out_space, in_space = _spaces(name)
        tensor = torch.as_tensor(state[name]).detach().cpu().to(torch.float64)
        if reference is not None:
            tensor = tensor - torch.as_tensor(reference[name]).detach().cpu().to(torch.float64)
        if out_space == 'attention' or tensor.ndim < 2:
            continue
        entry = {}
        for kind, space, dim in (('rows', out_space, 0), ('columns', in_space, 1)):
            if space is None:
                continue
            parts = split(tensor, space, dim)
            if parts is None:
                continue
            level = space if isinstance(space, int) else space[1]
            acc = sums.setdefault((level, kind), [0.0, 0.0, 0])
            acc[0] += parts[0]
            acc[1] += parts[1]
            acc[2] += 1
            entry[kind] = ratio(*parts[:2])
        if entry:
            per_tensor[name] = entry
    levels = {}
    for (level, kind), (dev, msq, count) in sorted(sums.items()):
        levels.setdefault(str(level), {}).update({kind: ratio(dev, msq), f'{kind}_tensors': count})
    overall = {kind: ratio(sum(v[0] for (_, k), v in sums.items() if k == kind),
                           sum(v[1] for (_, k), v in sums.items() if k == kind)) for kind in ('rows', 'columns')}
    return dict(source_widths=list(src), target_widths=list(tgt),
                quantity='update since reference' if reference is not None else 'weights',
                levels=levels, overall=overall, tensors=per_tensor)
