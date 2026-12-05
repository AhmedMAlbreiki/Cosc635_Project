"""Heating extensions outside the frozen engine: amplified, temporal and spatiotemporal heating.

The engine (engine/automation, hash-bound, NOT edited) maps the heater output z of every pass to
    field = mean_flux + amplitude * (tanh z - spatial mean of tanh z),
so every pass has the same mean flux: heat can be moved in space, never in time. This module installs, in-process,
a replacement for `Experiment.timed_closed_loop` that is a line-for-line copy of the engine method except for the
field computation, plus a small `TemporalHead` attached to the heater network (so its parameters are trained by the
engine's optimiser and saved/loaded by the engine's checkpoint code under `policy.heating_ext.*`). Modes:

  amplify          field = mean_flux + amplitude * (tanh(z0 + k (z - z0)) - mean), z0 = spatial mean of z (the
                   pattern's deviation is amplified k-fold around its operating point); the heater is frozen,
                   only the reconstructor trains. Tests whether a stronger version of the learned pattern beats
                   uniform once the reconstructor adapts to it.
  temporal_open    spatially uniform field; the per-pass mean flux m_p is set by six learned scalars (one per pass):
                   a learned open-loop pulse-energy schedule. The heater CNN is unused.
  temporal_closed  spatially uniform field; m_p = f(bias_p + gain * spatial mean of z): the heater CNN chooses each
                   pass's energy from what it has seen (closed loop).
  spatiotemporal   m_p as in temporal_closed and a spatial pattern on top, with amplitude scaled to m_p
                   (a_p = amplitude * min(m_p, 1 - m_p) / min(mean_flux, 1 - mean_flux)), so 0 <= field <= 1.
  entropy_prior    a fixed, non-learned prior added to the ConvLSTM heater's output by a forward
                   hook: raw' = raw + entropy_gain * (w - spatial mean of w), w = clamp(nz * H_fb, 0, 1), H_fb = the
                   depth-mean binary entropy (bits) the engine feeds back to the heater (reconstruction_feedback
                   channel 1), detached. The engine's own timed_closed_loop and field formula run unchanged (this
                   mode does NOT replace timed_closed_loop), so every pass keeps mean flux mean_flux and the field
                   stays in [mean_flux - 2 amplitude, mean_flux + 2 amplitude]. No parameters are added; the heater
                   keeps training. entropy_gain 0 gives exactly the engine's learned heating
                   (tests/test_entropy_prior.py). Its checkpoints have no extra weight keys, so the sidecar is the
                   only carrier of the mode: a loader that skips install_for_checkpoint silently runs the plain
                   learned heater (scripts/preregistered_checkpoint.check compares a summary's heating_extension
                   with the suite config's _suite.extension).

Energy: the probe and its schedule are unchanged; over the closed-loop passes sum_p m_p = passes * mean_flux exactly
(budget allocation below), so total absorbed energy equals the engine's uniform/learned heating. Per-pass mean is
kept in [lo, hi] (default 0.1..1.0 of the maximum flux 10 kW/m2); the last pass receives the remaining budget.
Allocation at pass p with remaining budget R and n passes left (R/n is the equal share e):
    low = max(lo, R - (n-1) hi), high = min(hi, R - (n-1) lo),  m_p = e + tanh(s_p) * min(high - e, e - low).
At initialisation (bias = gain = 0) every TemporalHead mode (all but `amplify` and `entropy_prior`) reproduces its
reference exactly: temporal modes give uniform heating, spatiotemporal gives the engine's learned heating
(tests/test_heating_ext.py).

The mode lives in a sidecar `heating_extension.json` next to every checkpoint.json (the engine's config schema
rejects unknown keys). Evaluation scripts call `install_for_checkpoint(path)`, which is a no-op without a sidecar.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

MODES = ('amplify', 'temporal_open', 'temporal_closed', 'spatiotemporal', 'entropy_prior')
SIDECAR = 'heating_extension.json'
CAP_MARGIN = 1 - 1e-5   # amplify: capped fields stay >= 1e-5 * mean_flux from the bounds
DEFAULTS = dict(k=3.0, lo=0.1, hi=1.0, scale=5.0, z_ref=0.0, z_sd=1.0)
_installed = None


class TemporalHead(nn.Module):
    """Per-pass logits s_p = scale * (bias_p + gain * (mean(z) - z_ref) / z_sd) (gain only in closed-loop modes).

    z_ref, z_sd: fixed constants (spec) = mean and across-plate SD of the released heater's spatial-mean output,
    so that one unit of gain moves the logit by about one per plate-SD of the heater's signal (review 4 Dec)."""

    def __init__(self, passes, scale, z_ref=0.0, z_sd=1.0):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(passes))
        self.gain = nn.Parameter(torch.zeros(1))
        self.scale, self.z_ref, self.z_sd = float(scale), float(z_ref), float(z_sd)

    def logit(self, ordinal, raw, closed, batch):
        s = self.bias[ordinal].expand(batch)
        if closed:
            s = s + self.gain * (raw.mean((1, 2, 3)) - self.z_ref) / self.z_sd
        return self.scale * s


def allocate(s, remaining, n, lo, hi):
    """Energy-preserving per-pass mean flux (see module docstring). s, remaining: [B]."""
    e = remaining / n
    low = torch.clamp(remaining - (n - 1) * hi, min=lo)
    high = torch.clamp(remaining - (n - 1) * lo, max=hi)
    width = high - low
    if n == 1:                       # last pass takes the remainder (its logit has no effect)
        return remaining.clone()
    # full feasible interval [low, high]; s = 0 gives the equal share e (sigmoid(logit(u)) = u)
    u = ((e - low) / width.clamp_min(1e-300)).clamp(1e-12, 1 - 1e-12)
    return torch.where(width > 1e-12, low + width * torch.sigmoid(s + torch.logit(u)), e)


def spec_from(obj):
    spec = dict(DEFAULTS, **{k: v for k, v in obj.items() if k != 'source_sha256'})
    if spec['mode'] not in MODES:
        raise ValueError(f"heating extension mode must be one of {MODES}")
    unknown = set(spec) - set(DEFAULTS) - {'mode', 'entropy_gain'}
    if unknown:
        raise ValueError(f'unknown heating extension keys {sorted(unknown)}')
    if spec['mode'] == 'entropy_prior':
        g = spec.get('entropy_gain')
        try:
            valid = type(g) in (int, float) and math.isfinite(g) and g >= 0
        except OverflowError:                       # an int too large for a float
            valid = False
        if not valid:
            raise ValueError('entropy_prior needs a finite entropy_gain >= 0')
        spec['entropy_gain'] = float(g)
    elif 'entropy_gain' in spec:
        raise ValueError('entropy_gain is only valid for mode entropy_prior')
    return spec


def _entropy_prior_hook(gain, nz):
    """Forward hook for the ConvLSTM heater (mode entropy_prior): raw' = raw + gain * (w - spatial mean w),
    w = clamp(nz * H_fb, 0, 1). The engine calls the heater as policy(measured, state, feedback, time_s=, delta_s=),
    so the feedback maps are args[2]; channel 1 is the depth-mean binary entropy in bits (core.reconstruction_feedback).
    nz * H_fb is the column's total entropy, so w saturates at 1 bit. Detached: the prior carries no gradient."""
    def hook(module, args, output):
        raw, state = output
        if len(args) < 3 or args[2] is None:
            raise ValueError('entropy_prior: heater called without feedback maps')
        w = (nz * args[2][:, 1:2].detach()).clamp(0., 1.)
        return raw + gain * (w - w.mean((-2, -1), keepdim=True)), state
    return hook


def install(spec):
    """Patch the engine's Experiment in this process (idempotent for the same spec)."""
    global _installed
    spec = spec_from(spec)
    if _installed is not None:
        if _installed != spec:
            raise RuntimeError('a different heating extension is already installed in this process')
        return
    from automation import studio_training_core as core
    original_init = core.Experiment.__init__
    original_save = core.save_checkpoint

    def init(self, config, check):
        original_init(self, config, check)
        h = config['heating']
        if h['kind'] != 'policy_closed_loop' or h['closed_loop_strategy'] != 'learned' or not self.temporal:
            raise ValueError('heating extensions need the timed closed-loop pipeline with learned strategy')
        self.heating_ext_spec = spec
        if spec['mode'] == 'amplify':
            for p in self.policy.parameters():
                p.requires_grad_(False)
        elif spec['mode'] == 'entropy_prior':
            if not h['reconstruction_feedback'] or h['controller'] != 'convlstm' or self.footprint:
                raise ValueError('entropy_prior needs the convlstm heater with reconstruction feedback and volume output')
            self.policy.register_forward_hook(_entropy_prior_hook(spec['entropy_gain'], config['simulator']['nz']))
        else:
            self.policy.heating_ext = TemporalHead(h['closed_loop_passes'], spec['scale'], spec['z_ref'],
                                                   spec['z_sd']).to(self.device)
            if spec['mode'] == 'temporal_open':
                for name, p in self.policy.named_parameters():
                    if not name.startswith('heating_ext.') or name == 'heating_ext.gain':
                        p.requires_grad_(False)

    def save(experiment, directory, step, score):
        path = original_save(experiment, directory, step, score)
        with (Path(directory) / SIDECAR).open('x', encoding='utf-8') as stream:
            json.dump(dict(spec, source_sha256=_source_sha()), stream, indent=2)
        return path

    core.Experiment.__init__ = init
    if spec['mode'] != 'entropy_prior':          # entropy_prior: the engine's closed loop runs verbatim (hook only)
        core.Experiment.timed_closed_loop = _timed_closed_loop
    core.save_checkpoint = save
    _installed = spec


def _source_sha():
    import hashlib
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def install_for_checkpoint(checkpoint_path):
    """Install the extension recorded next to a checkpoint; returns the spec or None (plain engine checkpoint)."""
    side = Path(checkpoint_path).parent / SIDECAR
    if not side.exists():
        return None
    spec = json.loads(side.read_text(encoding='utf-8'))
    recorded = spec.pop('source_sha256', None)
    if recorded and recorded != _source_sha():
        import warnings
        warnings.warn(f'{side}: written by a different heating_ext.py (sha {recorded[:12]}); evaluating with the current one')
    install(spec)
    return spec_from(spec)


def _field(self, raw, ordinal, remaining, c):
    """Heating field of one pass for the installed mode; returns field [B,1,Y,X] and the pass mean m_p [B]."""
    spec = self.heating_ext_spec
    mode = spec['mode']
    mf, amp = c['mean_flux'], c['amplitude']
    if mode == 'amplify':
        # linear amplification of the learned field's deviation (shape and defect alignment kept), per plate and
        # pass capped so that 0 <= field <= 1; the spatial mean (energy) is unchanged. raw is detached so the
        # reconstructor cannot steer the frozen heater through its feedback input (review 4 Dec).
        value = raw.detach().tanh()
        dev = amp * (value - value.mean((-2, -1), keepdim=True))
        down = (-dev).amax((-2, -1), keepdim=True).clamp_min(1e-12)
        up = dev.amax((-2, -1), keepdim=True).clamp_min(1e-12)
        # CAP_MARGIN keeps a capped field strictly inside (0, 1): without it float32 rounding at the exact bound gave
        # values like -6e-9 that the engine rejects (X1 attempt 1 failed at its first validation, 4 Dec 04:05).
        k = torch.minimum(torch.full_like(up, spec['k']), CAP_MARGIN * torch.minimum(mf / down, (1 - mf) / up))
        self.loop_amplification.append(k.flatten().detach())
        return mf + k * dev, None
    batch = raw.shape[0]
    head = self.policy.heating_ext
    s = head.logit(ordinal, raw, closed=mode != 'temporal_open', batch=batch).double()
    m64 = allocate(s, remaining, c['closed_loop_passes'] - ordinal, spec['lo'], spec['hi'])
    m = m64.to(raw.dtype)
    if mode in ('temporal_open', 'temporal_closed'):
        return m[:, None, None, None].expand_as(raw).contiguous(), m64
    value = raw.tanh()
    ratio = torch.minimum(m64, 1 - m64) / min(mf, 1 - mf)     # float64: exactly 1 at the equal share
    a = amp * ratio.to(raw.dtype)
    return m[:, None, None, None] + a[:, None, None, None] * (value - value.mean((-2, -1), keepdim=True)), m64


def _timed_closed_loop(self, physics, seeds):
    """Copy of engine studio_training_core.Experiment.timed_closed_loop (learned branch); only the field differs."""
    from automation import studio_training_core as core
    from automation.studio_stateful_thermal import StatefulThermal
    state = StatefulThermal(physics, self.check)
    c = self.config['heating']
    uniform = physics.real_capacity.new_full((physics.batch_size, physics.ny, physics.nx), c['mean_flux'])
    off = torch.zeros_like(uniform)
    state.advance(uniform, 20)
    observed = [self.camera.observe(state.advance(off, 20, sample_steps=(10, 20)), seeds, frame_offset=0)]
    times, command_frames, fields = [.3, .4], [uniform, uniform], []
    self.loop_logits, self.loop_trace, self.loop_feedback = [], [], []
    self.loop_pass_mean, self.loop_raw_mean, self.loop_amplification = [], [], []
    decoder_state, policy_state, previous = None, None, 0.
    # budget bookkeeping in float64 so that the equal share is exactly mean_flux at initialisation
    remaining = torch.full((physics.batch_size,), c['closed_loop_passes'] * c['mean_flux'], dtype=torch.float64,
                           device=uniform.device)

    def decode_latest(frames, observation_times, command):
        nonlocal decoder_state, previous
        for j, time_s in enumerate(observation_times):
            self.check()
            logits, decoder_state = self.decoder.step(frames[:, j:j+1], time_s,
                time_s-previous, command[:, None], decoder_state,
                reconstruct=j == frames.shape[1]-1)
            previous = time_s
        return logits

    logits = decode_latest(observed[0], times, uniform)
    feedback = core.reconstruction_feedback(logits) if c['reconstruction_feedback'] else None
    needs_policy = self.heating_ext_spec['mode'] != 'temporal_open'
    for ordinal in range(c['closed_loop_passes']):
        self.check()
        if needs_policy:
            if feedback is not None:
                self.loop_feedback.append(feedback)
            if c['controller'] == 'convlstm':
                raw, policy_state = self.policy(observed[-1], policy_state, feedback,
                                                time_s=times[-1], delta_s=times[-1]-times[-2])
            elif feedback is not None:
                raw, policy_state = self.policy(observed[-1], policy_state, feedback)
            else:
                raw, policy_state = self.policy(observed[-1], policy_state)
        else:
            raw = off[:, None]
        self.loop_raw_mean.append(raw.detach().mean((1, 2, 3)))
        field, m = _field(self, raw, ordinal, remaining, c)
        if m is not None:
            remaining = remaining - m
            self.loop_pass_mean.append(m)
        fields.append(field[:, 0])
        state.advance(field[:, 0], 10)
        surface = state.advance(off, 10, sample_steps=(5, 10))
        new = self.camera.observe(surface, seeds, frame_offset=2+2*ordinal)
        observed.append(new)
        current_times = [(55+20*ordinal)*physics.dt_s, (60+20*ordinal)*physics.dt_s]
        times.extend(current_times)
        command_frames.extend([field[:, 0], field[:, 0]])
        logits = decode_latest(new, current_times, field[:, 0])
        self.loop_logits.append(logits)
        if feedback is not None:
            feedback = core.reconstruction_feedback(logits)
        self.loop_trace.append(dict(pass_number=ordinal+1, time_s=state.steps*physics.dt_s,
            absorbed_J=state.absorbed.detach().cpu().tolist()))
    self.sequence_features = torch.cat(observed, 1)
    self.sequence_times = uniform.new_tensor(times)
    self.sequence_heating = torch.stack(command_frames, 1)
    self.forwards += physics.batch_size
    window = self.sequence_features[:, -8:]
    return F.pad(window, (0, 0, 0, 0, max(0, 8-window.shape[1]), 0)), torch.stack(fields, 1)


def load_base_weights(experiment, checkpoint_path):
    """Load a plain engine checkpoint into an experiment that carries a TemporalHead (head keeps its init values)."""
    from automation import studio_training_core as core
    manifest = json.loads(Path(checkpoint_path).read_text(encoding='utf-8'))
    arrays = core.load_arrays(Path(checkpoint_path).parent / 'weights.npz', manifest)
    for prefix, model in (('decoder', experiment.decoder), ('policy', experiment.policy)):
        own = {k: v for k, v in model.state_dict().items() if not k.startswith('heating_ext.')}
        if {prefix + '.' + k for k in own} != set(arrays) & {prefix + '.' + k for k in model.state_dict()}:
            raise ValueError('base checkpoint keys differ')
        model.load_state_dict({k: torch.from_numpy(arrays[prefix + '.' + k]).to(experiment.device) for k in own},
                              strict=False)
    return manifest


def make_init(source_checkpoint, out_dir, spec, passes):
    """Write a starting checkpoint = source weights + zero-initialised TemporalHead (+ sidecar). No head is added for
    modes 'amplify' and 'entropy_prior' (the weights are copied unchanged). Not a start checkpoint for an
    entropy_prior suite run: its checkpoint.json gains heating_extension_init (so its sha differs from the comparator's
    start) and its sidecar is the full spec, not a minimal _suite.extension; such runs reuse the comparator's _init."""
    import hashlib
    import io
    import numpy as np
    spec = spec_from(spec)
    source_checkpoint, out_dir = Path(source_checkpoint), Path(out_dir)
    manifest = json.loads(source_checkpoint.read_text(encoding='utf-8'))
    with np.load(source_checkpoint.parent / 'weights.npz', allow_pickle=False) as source:
        arrays = {k: source[k].copy() for k in source.files}
    if spec['mode'] not in ('amplify', 'entropy_prior'):
        if any(k.startswith('policy.heating_ext.') for k in arrays):
            raise ValueError('source already has a heating extension head')
        arrays['policy.heating_ext.bias'] = np.zeros(passes, dtype=np.float32)
        arrays['policy.heating_ext.gain'] = np.zeros(1, dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=False)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    raw = buffer.getvalue()
    (out_dir / 'weights.npz').write_bytes(raw)
    manifest.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    heating_extension_init=dict(source=str(source_checkpoint), source_sha256=manifest['sha256'],
                                                added_keys=sorted(k for k in arrays if k.startswith('policy.heating_ext.'))))
    (out_dir / 'checkpoint.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (out_dir / SIDECAR).write_text(json.dumps(spec, indent=2), encoding='utf-8')
    return out_dir / 'checkpoint.json'
