"""Fresh Studio experiments with frozen FV/geometry and eight measured channels."""
from dataclasses import fields
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from automation.lwir_camera import LWIRCamera, LWIRConfig, sample_read_noise
from automation.volumetric_accuracy_models import build_accuracy_model, reconstruction_loss
from automation.volumetric_geometry import make_spec, render_void


COUNTS = (20, 20, 40, 10, 40, 30)
SAMPLES = (30, 35, 85, 90, 135, 140, 150, 160)


def digest_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class HeatingNetwork(nn.Module):
    def __init__(self, width, sizes=None):
        super().__init__()
        self.sizes = sizes
        self.layers = nn.Sequential(nn.Conv2d(7 if sizes else 4, width, 5, padding=2), nn.Tanh(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.Tanh(),
                                    nn.Conv2d(width, 2, 3, padding=1))
        nn.init.normal_(self.layers[-1].weight, std=.001)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, measured_prefix):
        b, _, ny, nx = measured_prefix.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, ny, device=measured_prefix.device),
                                torch.linspace(-1, 1, nx, device=measured_prefix.device), indexing='ij')
        coords = torch.stack((xx, yy))[None].expand(b, -1, -1, -1)
        inputs = torch.cat((measured_prefix, coords), 1)
        if self.sizes:
            from automation.studio_dimensions import size_channels
            inputs = torch.cat((inputs, size_channels(inputs, self.sizes)), 1)
        return self.layers(inputs)


def reconstruction_feedback(logits):
    """Depth-mean probability and binary entropy, not calibrated confidence."""
    probability = logits.sigmoid()
    entropy = (probability*F.softplus(-logits)+(1-probability)*F.softplus(logits))/np.log(2.)
    return torch.cat((probability.mean(2), entropy.mean(2)), 1)


class RecurrentHeatingNetwork(nn.Module):
    def __init__(self, width, sizes=None, feedback=False):
        super().__init__()
        self.sizes = sizes
        self.width = width
        self.feedback = feedback
        self.update = nn.Conv2d(width+(7 if sizes else 4)+(2 if feedback else 0), width, 3, padding=1)
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, measured, memory=None, feedback=None):
        b, _, ny, nx = measured.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, ny, device=measured.device),
                                torch.linspace(-1, 1, nx, device=measured.device), indexing='ij')
        coords = torch.stack((xx, yy))[None].expand(b, -1, -1, -1)
        if memory is None:
            memory = measured.new_zeros(b, self.width, ny, nx)
        inputs = torch.cat((measured, coords, memory), 1)
        if self.feedback:
            if feedback is None or feedback.shape != (b, 2, ny, nx):
                raise ValueError('Reconstruction feedback requires [B,2,Y,X] maps')
            inputs = torch.cat((inputs, feedback), 1)
        if self.sizes:
            from automation.studio_dimensions import size_channels
            inputs = torch.cat((inputs, size_channels(inputs, self.sizes)), 1)
        memory = torch.tanh(self.update(inputs))
        return self.output(memory), memory


class CameraAdapter:
    def __init__(self, config, device, check):
        self.config, self.check = config, check
        params = {f.name: config[f.name] for f in fields(LWIRConfig)}
        self.camera = LWIRCamera(LWIRConfig(**params)).to(device)

    def _lwir_frame(self, surface, seed):
        self.check()
        config = self.camera.config
        noise = sample_read_noise((1, 1, config.height, config.width), seed=seed,
                                  device=surface.device, dtype=surface.dtype)
        image = self.camera(surface, noise_standard_normal=noise)['raw_codes']
        h = config.height * config.specimen_height_fraction
        w = h * config.specimen_width_mm / config.specimen_height_mm
        y0 = max(0, min(config.height-1, round((config.height-h)/2)))
        y1 = max(y0+1, min(config.height, round((config.height+h)/2)))
        x0 = max(0, min(config.width-1, round((config.width-w)/2)))
        x1 = max(x0+1, min(config.width, round((config.width+w)/2)))
        return F.adaptive_avg_pool2d(image[..., y0:y1, x0:x1], surface.shape[-2:])

    def observe(self, temperatures, seeds, frame_offset=None):
        """Prefix/full calls share preheat and noise by specimen/absolute frame seed."""
        if frame_offset is not None and (type(frame_offset) is not int or frame_offset < 0
                or frame_offset+temperatures.shape[1] > 24):
            raise ValueError('Camera frame offset outside bounded observation stream')
        kind = self.config['kind']
        if kind == 'ideal':
            return (temperatures - 21.) / .5
        rows = []
        for index, seed in enumerate(seeds):
            self.check()
            surface = temperatures[index:index+1]
            if kind == 'gaussian':
                offset = frame_offset or 0
                noise = sample_read_noise((1, 16 if frame_offset is None else 32, *surface.shape[-2:]), seed=seed,
                                          device=surface.device, dtype=surface.dtype) * self.config['white_noise_K']
                rows.append((surface - 21. + noise[:, 8+offset:8+offset+surface.shape[1]]
                             - noise[:, :8].mean(1, keepdim=True)) / .5)
            else:
                with torch.no_grad():
                    baseline = torch.full_like(surface[:, :1], 21.)
                    preheat = sum(self._lwir_frame(baseline, seed + j) for j in range(8)) / 8
                    c = self.camera.config
                    points = surface.new_tensor([c.calibration_low_degC, c.calibration_high_degC, 20.95, 21.05])
                    radiance = self.camera.band_radiance(points)
                    dn_per_K = (radiance[3]-radiance[2]) / .1 / (radiance[1]-radiance[0]) * (2**c.bits-1)
                frames = []
                for j in range(surface.shape[1]):
                    # Recompute full-resolution optics in backward to bound retained memory.
                    frame = checkpoint(lambda x, s=seed+8+(frame_offset or 0)+j: self._lwir_frame(x, s),
                                       surface[:, j:j+1], use_reentrant=False)
                    frames.append((frame-preheat) / (dn_per_K * .5))
                rows.append(torch.cat(frames, 1))
        return torch.cat(rows)


class Experiment:
    sizes = None

    def __init__(self, config, check):
        self.config, self.check = config, check
        self.device = torch.device(config['training']['device'])
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA selected but unavailable; choose CPU explicitly')
        sim = config['simulator']
        kind = 'baseline' if config['reconstruction']['kind'] == 'compact' else 'multiscale'
        self.sizes = None
        self.footprint = config['reconstruction'].get('output_target', 'volume') == 'footprint'
        self.temporal = config['reconstruction']['kind'] == 'recurrent_unet'
        if self.temporal:
            from automation.studio_temporal_models import RecurrentResidualUNet
            if sim['size_mode'] == 'dimension_aware':
                from automation.studio_dimensions import dimensions
                self.sizes = dimensions(config)
            rec = config['reconstruction']
            self.decoder = RecurrentResidualUNet(sim['nz'], self.sizes,
                memory=rec['temporal_memory'], attention=rec['temporal_attention'],
                skips=rec['encoder_skips'], heating_history=rec['heating_history'], footprint=self.footprint).to(self.device)
        elif sim['size_mode'] == 'dimension_aware':
            from automation.studio_dimensions import dimensions, SizeAwareDecoder
            self.sizes = dimensions(config)
            self.decoder = SizeAwareDecoder(build_accuracy_model(kind, in_channels=11, nz=sim['nz']), self.sizes).to(self.device)
        else:
            self.decoder = build_accuracy_model(kind, in_channels=8, nz=sim['nz']).to(self.device)
        policy_type = RecurrentHeatingNetwork if config['heating']['kind'] == 'policy_closed_loop' else HeatingNetwork
        if config['heating']['controller'] == 'convlstm':
            from automation.studio_temporal_models import ConvLSTMHeatingNetwork
            policy_type = ConvLSTMHeatingNetwork
        policy_args = dict(feedback=config['heating'].get('reconstruction_feedback', False)) if policy_type is RecurrentHeatingNetwork else {}
        if config['heating']['controller'] == 'convlstm':
            policy_args = dict(feedback=config['heating']['reconstruction_feedback'])
        self.policy = policy_type(config['heating']['policy_width'], self.sizes, **policy_args).to(self.device)
        camera_config = dict(config['camera'])
        if self.sizes:
            camera_config.update(specimen_width_mm=self.sizes[0], specimen_height_mm=self.sizes[1])
            camera_config['specimen_height_fraction'] = min(camera_config['specimen_height_fraction'],
                .9*camera_config['width']/camera_config['height']*self.sizes[1]/self.sizes[0])
        self.camera = CameraAdapter(camera_config, self.device, check)
        self.forwards = 0

    def targets(self, indices, split):
        d, s = self.config['defects'], self.config['simulator']
        from automation.studio_wall_loss import render_wall_loss
        arrays = []
        for i in indices:
            family = d['families'][i % len(d['families'])]
            if family in ('narrow_tall', 'narrow_buried'):
                from automation.studio_narrow_defects import training_narrow_mask
                arrays.append(training_narrow_mask(d['seed']+i, split, family, nz=s['nz'], ny=s['nxy'], nx=s['nxy']))
            elif family in ('rear_thinning', 'rear_pitting'):
                # Separate deterministic namespaces keep training/validation/inference independent.
                seed = int.from_bytes(hashlib.sha256(('studio_wall_v1_'+split+'_'+str(d['seed']+i)).encode()).digest()[:8], 'little')
                arrays.append(render_wall_loss(seed, family, nz=s['nz'], ny=s['nxy'], nx=s['nxy'],
                    minimum_fraction=d['wall_loss_min_fraction'], maximum_fraction=d['wall_loss_max_fraction']))
            else:
                spec = make_spec(d['seed']+i, family, namespace='studio_v1_'+split)
                arrays.append(render_void(spec, nz=s['nz'], ny=s['nxy'], nx=s['nxy']))
        arrays = np.stack(arrays)
        # Targets only enter physics and supervised loss, never camera/network inputs.
        targets = torch.from_numpy(arrays).to(self.device)
        if not torch.equal(targets.cpu(), torch.from_numpy(arrays)):
            raise RuntimeError('Geometry CPU/device transfer mismatch')
        return targets

    def heating(self, template, prefix=None, seed=0):
        c = self.config['heating']
        if c['kind'] == 'uniform':
            return torch.full_like(template, c['mean_flux'])
        if c['kind'] in ('policy_cnn', 'policy_recursive'):
            raw = self.policy(prefix)
        elif c['kind'] == 'random_steps':
            raw = sample_read_noise((template.shape[0], 2, c['random_grid'], c['random_grid']),
                                    seed=seed, device=self.device)
            raw = F.interpolate(raw, size=template.shape[-2:], mode='nearest')
        else:
            axis = torch.arange(template.shape[-1], device=self.device) / template.shape[-1] * 2*torch.pi
            xx, yy = axis[None, :], axis[:, None]
            raw = torch.stack((torch.cos(xx)+torch.cos(yy), torch.sin(xx)-torch.sin(yy)))[None].expand_as(template)
        value = raw.tanh()
        return c['mean_flux'] + c['amplitude'] * (value-value.mean((-2, -1), keepdim=True))

    def history(self, future):
        initial = torch.full_like(future[:, :1], self.config['heating']['mean_flux'])
        off = torch.zeros_like(initial)
        return torch.cat((initial, off, future[:, :1], off, future[:, 1:], off), 1)

    def observe(self, target, seeds, heat_seed):
        self.check()
        self.loop_logits = []
        if self.device.type == 'cuda':
            from automation.volumetric_large_batch import LargeBatchFrozenVoxelThermalSimulator as Physics
        else:
            from automation.volumetric_parallel_thermal import BatchedFrozenVoxelThermalSimulator as Physics
        before = digest_tensor(target)
        if self.sizes:
            from automation.studio_dimensions import DimensionAwarePhysics
            physics = DimensionAwarePhysics(target, self.sizes, dt_s=self.config['simulator']['dt_s'])
        else:
            physics = Physics(target, dt_s=self.config['simulator']['dt_s'])
        if list(physics.parameters()):
            raise RuntimeError('FV physics unexpectedly trainable')
        if self.config['heating']['kind'] == 'policy_closed_loop':
            modern = self.temporal or self.config['heating']['controller'] == 'convlstm' or self.config['heating']['closed_loop_strategy'] != 'learned'
            measured, future = self.timed_closed_loop(physics, seeds) if modern else self.closed_loop(physics, seeds)
            if digest_tensor(target) != before:
                raise RuntimeError('Frozen targets changed')
            return measured, future
        template = torch.zeros((len(target), 2, *target.shape[-2:]), device=self.device)
        prefix = None
        if self.config['heating']['kind'] in ('policy_cnn', 'policy_recursive'):
            with torch.no_grad():
                uniform = torch.full_like(template, self.config['heating']['mean_flux'])
                self.forwards += len(target)
                initial = physics(self.history(uniform)[:, :2], COUNTS[:2], sample_steps=SAMPLES[:2], check=self.check).temperature_degC
                prefix = self.camera.observe(initial, seeds)
        future = self.heating(template, prefix, seed=heat_seed)
        replay_prefix = prefix
        if self.config['heating']['kind'] == 'policy_recursive':
            # Replay the acquired first pass; retain its graph for closed-loop credit assignment.
            self.check()
            self.forwards += len(target)
            first_response = physics(self.history(future)[:, :4], COUNTS[:4],
                                     sample_steps=SAMPLES[:4], check=self.check)
            replay_prefix = self.camera.observe(first_response.temperature_degC, seeds)
            if not torch.allclose(prefix, replay_prefix[:, :2], atol=1e-5, rtol=1e-5):
                raise RuntimeError('Causal observation prefix changed on first-pass replay')
            second = self.heating(template, replay_prefix[:, -2:], seed=heat_seed)
            future = torch.cat((future[:, :1], second[:, 1:2]), 1)
        self.forwards += len(target)
        response = physics(self.history(future), COUNTS, sample_steps=SAMPLES, check=self.check)
        measured = self.camera.observe(response.temperature_degC, seeds)
        if replay_prefix is not None and not torch.allclose(
                replay_prefix, measured[:, :replay_prefix.shape[1]], atol=1e-5, rtol=1e-5):
            raise RuntimeError('Causal observation prefix changed on physical replay')
        if digest_tensor(target) != before:
            raise RuntimeError('Frozen targets changed')
        return measured, future

    def closed_loop(self, physics, seeds):
        from automation.studio_stateful_thermal import StatefulThermal
        state = StatefulThermal(physics, self.check)
        c = self.config['heating']
        uniform = physics.real_capacity.new_full((physics.batch_size, physics.ny, physics.nx), c['mean_flux'])
        off = torch.zeros_like(uniform)
        state.advance(uniform, 20)
        probe = state.advance(off, 20, sample_steps=(10, 20))
        observed = [self.camera.observe(probe, seeds, frame_offset=0)]
        memory, fields = None, []
        self.loop_logits, self.loop_trace = [], []
        self.loop_feedback = []
        feedback = None
        if c.get('reconstruction_feedback', False):
            probe_window = F.pad(observed[0], (0, 0, 0, 0, 6, 0))
            feedback = reconstruction_feedback(self.decoder(probe_window))
        for ordinal in range(c['closed_loop_passes']):
            self.check()
            if feedback is None:
                raw, memory = self.policy(observed[-1], memory)
            else:
                self.loop_feedback.append(feedback)
                raw, memory = self.policy(observed[-1], memory, feedback)
            value = raw.tanh()
            field = c['mean_flux']+c['amplitude']*(value-value.mean((-2, -1), keepdim=True))
            fields.append(field[:, 0])
            state.advance(field[:, 0], 10)
            surface = state.advance(off, 10, sample_steps=(5, 10))
            observed.append(self.camera.observe(surface, seeds, frame_offset=2+2*ordinal))
            window = torch.cat(observed, 1)[:, -8:]
            if window.shape[1] < 8:
                window = F.pad(window, (0, 0, 0, 0, 8-window.shape[1], 0))
            logits = self.decoder(window)
            self.loop_logits.append(logits)
            if feedback is not None:
                feedback = reconstruction_feedback(logits)
            self.loop_trace.append(dict(pass_number=ordinal+1, time_s=state.steps*physics.dt_s,
                                       absorbed_J=state.absorbed.detach().cpu().tolist()))
        self.forwards += physics.batch_size
        return window, torch.stack(fields, 1)

    def predict(self, features):
        if self.temporal:
            if not getattr(self, 'loop_logits', None):
                raise ValueError('Temporal prediction requires an acquired or validated external sequence')
            return self.loop_logits[-1]
        return self.decoder(features)

    def decode_sequence(self, frames, times, fields):
        """Decoder-only external sequence, explicitly reset between calls."""
        self.loop_logits = []
        if not self.temporal:
            raise ValueError('Timed external sequences require recurrent reconstruction')
        s = self.config['simulator']
        if (frames.dtype != torch.float32 or frames.ndim != 4 or
                not 1 <= frames.shape[0] <= 8 or not 2 <= frames.shape[1] <= 14 or
                frames.shape[-2:] != (s['nxy'], s['nxy']) or fields.shape != frames.shape or
                fields.dtype != torch.float32 or times.ndim != 1 or times.numel() != frames.shape[1] or
                not bool(torch.isfinite(frames).all() & torch.isfinite(fields).all() & torch.isfinite(times).all()) or
                not bool(((fields >= 0) & (fields <= 1)).all()) or
                not bool((times > 0).all() & (times <= 1.6+1e-6).all()) or
                not bool((times[1:] > times[:-1]).all())):
            raise ValueError('Timed input requires float32 sequence/heating [B,T,N,N], B1..8,T2..14 and increasing times (0,1.6]')
        self.loop_logits, state, previous = [], None, 0.
        for index, value in enumerate(times.tolist()):
            self.check()
            logits, state = self.decoder.step(frames[:, index:index+1], value, value-previous,
                                             fields[:, index:index+1], state,
                                             reconstruct=index == frames.shape[1]-1)
            previous = value
        self.loop_logits = [logits]
        return logits

    def timed_closed_loop(self, physics, seeds):
        """All branches receive only acquired camera frames and public commands."""
        from automation.studio_stateful_thermal import StatefulThermal
        state = StatefulThermal(physics, self.check)
        c = self.config['heating']
        uniform = physics.real_capacity.new_full((physics.batch_size, physics.ny, physics.nx), c['mean_flux'])
        off = torch.zeros_like(uniform)
        state.advance(uniform, 20)
        observed = [self.camera.observe(state.advance(off, 20, sample_steps=(10, 20)), seeds, frame_offset=0)]
        times, command_frames, fields = [.3, .4], [uniform, uniform], []
        self.loop_logits, self.loop_trace, self.loop_feedback = [], [], []
        decoder_state, policy_state, previous = None, None, 0.

        def decode_latest(frames, observation_times, command):
            nonlocal decoder_state, previous
            if self.temporal:
                for j, time_s in enumerate(observation_times):
                    self.check()
                    logits, decoder_state = self.decoder.step(frames[:, j:j+1], time_s,
                        time_s-previous, command[:, None], decoder_state,
                        reconstruct=j == frames.shape[1]-1)
                    previous = time_s
                return logits
            window = torch.cat(observed, 1)[:, -8:]
            return self.decoder(F.pad(window, (0, 0, 0, 0, max(0, 8-window.shape[1]), 0)))

        logits = decode_latest(observed[0], times, uniform) if self.temporal or c['reconstruction_feedback'] else None
        feedback = reconstruction_feedback(logits) if c['reconstruction_feedback'] else None
        for ordinal in range(c['closed_loop_passes']):
            self.check()
            strategy = c['closed_loop_strategy']
            if strategy == 'learned':
                if feedback is not None:
                    self.loop_feedback.append(feedback)
                if c['controller'] == 'convlstm':
                    raw, policy_state = self.policy(observed[-1], policy_state, feedback,
                                                    time_s=times[-1], delta_s=times[-1]-times[-2])
                elif feedback is not None:
                    raw, policy_state = self.policy(observed[-1], policy_state, feedback)
                else:
                    raw, policy_state = self.policy(observed[-1], policy_state)
            elif strategy == 'uniform':
                raw = off[:, None]
            elif strategy == 'random_steps':
                raw = torch.cat([sample_read_noise((1, 1, c['random_grid'], c['random_grid']),
                    seed=int(seed)+30000000+ordinal, device=self.device) for seed in seeds])
                raw = F.interpolate(raw, size=uniform.shape[-2:], mode='nearest')
            else:
                axis = torch.arange(uniform.shape[-1], device=self.device)/uniform.shape[-1]*2*torch.pi
                raw = (torch.cos(axis[None, :]+ordinal*torch.pi/2)+torch.cos(axis[:, None]-ordinal*torch.pi/2))[None, None]
                raw = raw.expand(physics.batch_size, -1, -1, -1)
            value = raw.tanh()
            field = c['mean_flux']+c['amplitude']*(value-value.mean((-2, -1), keepdim=True))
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
                feedback = reconstruction_feedback(logits)
            self.loop_trace.append(dict(pass_number=ordinal+1, time_s=state.steps*physics.dt_s,
                absorbed_J=state.absorbed.detach().cpu().tolist()))
        self.sequence_features = torch.cat(observed, 1)
        self.sequence_times = uniform.new_tensor(times)
        self.sequence_heating = torch.stack(command_frames, 1)
        self.forwards += physics.batch_size
        window = self.sequence_features[:, -8:]
        return F.pad(window, (0, 0, 0, 0, max(0, 8-window.shape[1]), 0)), torch.stack(fields, 1)

    def supervision_target(self, target):
        return target.any(1, keepdim=True) if getattr(self, 'footprint', False) else target

    def loss(self, logits, target):
        target = self.supervision_target(target)
        def objective(value):
            loss = reconstruction_loss(value, target[:, None], kind=self.config['reconstruction']['loss'])
            weight = self.config['reconstruction'].get('wall_thickness_weight', 0.)
            if weight:
                remaining = (1-value.sigmoid()[:, 0]).mean(1)
                reference_remaining = (~target).float().mean(1)
                loss = loss+weight*F.l1_loss(remaining, reference_remaining)
            return loss
        if self.config['heating']['kind'] == 'policy_closed_loop':
            losses = torch.stack([objective(value) for value in self.loop_logits])
            if self.config['reconstruction'].get('pass_loss', 'equal') == 'final_dominant' and len(losses) > 1:
                weight = self.config['reconstruction'].get('early_pass_weight', .1)
                return (losses[-1] + weight*losses[:-1].mean())/(1+weight)
            return losses.mean()
        return objective(logits)

    def iou(self, probability, target):
        target = self.supervision_target(target)
        prediction = probability >= self.config['reconstruction']['threshold']
        intersection = (prediction & target).flatten(1).sum(1)
        union = (prediction | target).flatten(1).sum(1)
        return torch.where(union > 0, intersection / union.clamp_min(1), torch.ones_like(union).float())


def save_checkpoint(experiment, directory, step, score):
    arrays = {}
    for prefix, model in (('decoder', experiment.decoder), ('policy', experiment.policy)):
        for key, tensor in model.state_dict().items():
            arrays[prefix+'.'+key] = tensor.detach().cpu().numpy().copy()
    path = directory/'weights.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as verified:
        if set(verified.files) != set(arrays) or any(not np.array_equal(verified[k], v) for k, v in arrays.items()):
            raise RuntimeError('Checkpoint write/readback mismatch')
    manifest = dict(schema='studio_checkpoint_v1', config=experiment.config, step=step,
                    validation_iou=score, weights='weights.npz', size_bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), channels=8, physical_forwards=experiment.forwards)
    if getattr(experiment, 'temporal', False):
        manifest['input_contract'] = 'studio_timed_sequence_v1'
    with (directory/'checkpoint.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return str(directory/'checkpoint.json')


def load_arrays(path, expected=None):
    from automation.desktop_service import _plain_path
    path = _plain_path(path)
    if path.stat().st_size > 128*1024**2:
        raise ValueError('NPZ file exceeds128MiB')
    raw = path.read_bytes()
    if expected and (len(raw) != expected['size_bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']):
        raise ValueError('Checkpoint bytes differ from manifest')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(x.file_size for x in archive.infolist()) > 256*1024**2 or len(archive.infolist()) > 1024:
            raise ValueError('NPZ expansion exceeds limits')
        if archive.testzip() is not None:
            raise ValueError('NPZ member checksum failed')
        members = {name[:-4]: archive.read(name) for name in archive.namelist() if name.endswith('.npy')}
        if len(members) != len(archive.infolist()):
            raise ValueError('Unexpected or duplicate NPZ members')
    with np.load(io.BytesIO(raw), allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    # Independently bind decoded array bytes to authenticated NPY member storage.
    if set(arrays) != set(members):
        raise ValueError('Decoded NPZ member keys differ')
    for key, value in arrays.items():
        stream = io.BytesIO(members[key])
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('Unsupported NPY version')
        if (dtype.hasobject or value.shape != shape or value.dtype != dtype
                or value.tobytes(order='F' if fortran else 'C') != stream.read()):
            raise RuntimeError('Decoded array differs from bound storage')
    if expected and hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError('Consumed checkpoint buffer changed')
    return arrays


def load_checkpoint(experiment, path, manifest=None):
    from automation.desktop_service import read_json
    manifest = read_json(path) if manifest is None else manifest
    if manifest['schema'] != 'studio_checkpoint_v1' or manifest['weights'] != 'weights.npz' or manifest['channels'] != 8:
        raise ValueError('Unsupported checkpoint schema')
    if getattr(experiment, 'temporal', False):
        from automation.studio_workbench_schema import validate_config
        saved = validate_config(manifest['config'])
        if (manifest.get('input_contract') != 'studio_timed_sequence_v1' or
                saved['reconstruction'] != experiment.config['reconstruction'] or
                saved['heating'] != experiment.config['heating']):
            raise ValueError('Timed checkpoint architecture/acquisition contract differs')
    arrays = load_arrays(Path(path).parent/'weights.npz', manifest)
    expected = {prefix+'.'+key for prefix, model in (('decoder', experiment.decoder), ('policy', experiment.policy))
                for key in model.state_dict()}
    if set(arrays) != expected:
        raise ValueError('Checkpoint state keys differ')
    for prefix, model in (('decoder', experiment.decoder), ('policy', experiment.policy)):
        state = {}
        for key, original in model.state_dict().items():
            value = arrays[prefix+'.'+key]
            if value.shape != tuple(original.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError('Checkpoint tensor shape/dtype/content invalid')
            state[key] = torch.from_numpy(value).to(experiment.device)
            if not np.array_equal(state[key].cpu().numpy(), value):
                raise RuntimeError('Checkpoint CPU/device transfer mismatch')
        model.load_state_dict(state, strict=True)
        if any(not torch.equal(value, model.state_dict()[key]) for key, value in state.items()):
            raise RuntimeError('Loaded network weights differ')
        model.eval()
