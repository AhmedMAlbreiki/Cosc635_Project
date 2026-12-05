"""Device-resident minibatch helpers, not campaign or dispatch authority.

Geometry belongs to frozen physics and supervised targets only. The networks
receive observed front temperatures, known applied maps and XY coordinates.
Prepared batches are owned by the caller: no dataset, process, file or persistent
batch cache is created here. Counters include attempted physical rollouts and
are not reservations, admission gates or permission to run another experiment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Callable

import torch
from torch import Tensor, nn

from automation.end_to_end_training import (
    COUNTS, NOISE_K, SAMPLES, HeatingPolicy, history, reconstruction_features,
)
from automation.volumetric_models import build_model, voxel_loss


Check = Callable[[], None] | None


def _check(callback: Check) -> None:
    if callback is not None:
        if not callable(callback):
            raise TypeError('check must be callable or None')
        callback()


def _check_precision(device: torch.device) -> None:
    if device.type == 'cuda' and torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('Disable torch.backends.cuda.matmul.allow_tf32 before preparing or stepping frozen physics')


def _policy_features(prefix: Tensor) -> Tensor:
    """Same known-coordinate convention as the old helper, also for rectangles."""
    height, width = prefix.shape[-2:]
    y = torch.linspace(-1, 1, height, dtype=prefix.dtype, device=prefix.device)
    x = torch.linspace(-1, 1, width, dtype=prefix.dtype, device=prefix.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    xy = torch.stack((xx, yy))[None].expand(prefix.shape[0], -1, -1, -1)
    return torch.cat((prefix / .05, xy), dim=1)


@dataclass(frozen=True)
class PreparedVolumetricBatch:
    """Caller-owned fixed environment and detached uniform observations.

    Physics specimen order is [all defects, all healthy references]. Targets
    are Boolean [B,1,Z,Y,X]; readouts are float32 [B,8,Y,X] and prefix contains
    the first two defect-minus-healthy observations. Do not mutate these tensors
    in place while reusing a prepared batch.
    """
    physics: nn.Module
    target: Tensor
    uniform_temperature: Tensor
    uniform_reference: Tensor
    prefix: Tensor
    _owner: object = field(repr=False, compare=False)


class ParallelVolumetricTrainer:
    """One adaptive decoder/policy pair with one backward per minibatch update.

    Inputs must already reside on the requested device. CUDA unavailability is
    an error, never an implicit CPU fallback. Physics and features use float32;
    autocast is disabled locally and no global TF32/thread/seed setting changes.
    Callers supply admission/cancellation callbacks and bound their own runs.
    """

    def __init__(self, device='cuda', nz=16, decoder_lr=.0001, policy_lr=.001):
        if isinstance(nz, bool) or not isinstance(nz, int) or not 2 <= nz <= 24:
            raise ValueError('nz must be an integer in [2,24]')
        for name, value in (('decoder_lr', decoder_lr), ('policy_lr', policy_lr)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(name + ' must be positive and finite')
        device = torch.device(device)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Only explicit CPU or CUDA devices are supported')
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use device='cpu' explicitly")
        _check_precision(device)
        self.nz = nz
        self.decoder = build_model(in_channels=18, nz=nz).to(device=device, dtype=torch.float32)
        self.policy = HeatingPolicy().to(device=device, dtype=torch.float32)
        self.device = next(self.decoder.parameters()).device
        self.decoder_optimizer = torch.optim.Adam(self.decoder.parameters(), lr=float(decoder_lr))
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=float(policy_lr))
        self.forward_specimens = 0
        self.optimizer_updates = 0
        self._owner = object()

    def _shape(self, void: Tensor) -> tuple[int, int, int]:
        if not isinstance(void, Tensor) or void.dtype != torch.bool:
            raise TypeError('void_bzyx must be a Boolean tensor')
        if void.device != self.device:
            raise ValueError('Geometry must already be on the trainer device')
        if (void.ndim != 4 or not 1 <= void.shape[0] <= 8
                or void.shape[1] != self.nz
                or not all(2 <= n <= 50 for n in void.shape[-2:])
                or void[0].numel() >= 50000):
            raise ValueError('Require [B,Z,Y,X], B1..8, matching Z, XY2..50, <50000 cells/specimen')
        if bool(void[:, -1].any()):
            raise ValueError('The front heating/observation layer must remain solid')
        count, _, height, width = void.shape
        if 2 * count * void[0].numel() * sum(COUNTS) > 64_000_000:
            raise ValueError('Combined rollout exceeds 64M cell steps')
        return count, height, width

    def _validate_batch(self, batch: PreparedVolumetricBatch) -> tuple[int, int, int]:
        if not isinstance(batch, PreparedVolumetricBatch) or batch._owner is not self._owner:
            raise ValueError('Batch must have been prepared by this trainer')
        if not isinstance(batch.target, Tensor) or batch.target.ndim != 5 or batch.target.shape[1] != 1:
            raise ValueError('Prepared target must have shape [B,1,Z,Y,X]')
        count, height, width = self._shape(batch.target[:, 0])
        for name, channels in (('uniform_temperature', 8), ('uniform_reference', 8), ('prefix', 2)):
            value = getattr(batch, name)
            if (not isinstance(value, Tensor) or value.dtype != torch.float32
                    or value.device != self.device or value.shape != (count, channels, height, width)
                    or value.requires_grad or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid detached prepared observation: ' + name)
        if not isinstance(batch.physics, nn.Module) or list(batch.physics.parameters()):
            raise ValueError('Prepared physics must contain no parameters')
        for buffer in batch.physics.buffers():
            if (buffer.device != self.device or buffer.requires_grad
                    or (buffer.is_floating_point() and buffer.dtype != torch.float32)):
                raise ValueError('Prepared physics must be frozen float32 on the trainer device')
        for model in (self.decoder, self.policy):
            if any(p.dtype != torch.float32 or p.device != self.device for p in model.parameters()):
                raise ValueError('Networks must remain float32 on the trainer device')
        return count, height, width

    def _rollout(self, physics: nn.Module, fields: Tensor, check: Check):
        _check(check)
        _check_precision(self.device)
        self.forward_specimens += fields.shape[0]
        response = physics(history(fields), COUNTS, sample_steps=SAMPLES, check=check)
        if (response.temperature_degC.shape != (fields.shape[0], len(SAMPLES), *fields.shape[-2:])
                or response.temperature_degC.dtype != torch.float32
                or response.temperature_degC.device != self.device
                or not bool(torch.isfinite(response.temperature_degC).all())):
            raise RuntimeError('Invalid combined thermal readout')
        if not bool(torch.isfinite(response.input_energy_J).all()) or not bool(
                ((response.input_energy_J[:, -1].detach() - 10.).abs() <= 1e-4).all()):
            raise RuntimeError('Every specimen/reference must receive matched 10 J')
        _check(check)
        return response

    def prepare_batch(self, void_bzyx: Tensor, check: Check = None) -> PreparedVolumetricBatch:
        """Factor once and perform one 2B uniform rollout; no retained autograd graph."""
        _check(check)
        _check_precision(self.device)
        count, height, width = self._shape(void_bzyx)
        # Import on use: loading this helper alone does not initialize physics.
        from automation.volumetric_parallel_thermal import BatchedFrozenVoxelThermalSimulator
        with torch.autocast(device_type=self.device.type, enabled=False), torch.no_grad():
            target = void_bzyx.detach().clone()[:, None]
            combined = torch.cat((target[:, 0], torch.zeros_like(target[:, 0])), dim=0)
            physics = BatchedFrozenVoxelThermalSimulator(combined, dt_s=.01, dtype=torch.float32)
            fields = torch.full((2 * count, 2, height, width), .5, device=self.device, dtype=torch.float32)
            response = self._rollout(physics, fields, check)
            temperature, reference = response.temperature_degC.split(count)
            prefix = (temperature[:, :2] - reference[:, :2]).detach()
            batch = PreparedVolumetricBatch(physics, target, temperature.detach(),
                                           reference.detach(), prefix, self._owner)
        self._validate_batch(batch)
        _check(check)
        return batch

    def step(self, batch: PreparedVolumetricBatch, noise: Tensor | None = None,
             check: Check = None) -> dict[str, float | int]:
        """One joint Adam update; return detached scalar logging only.

        Noise has shape [B,8,Y,X] in kelvin. Its first two frames condition the
        policy; no future thermal observation or geometry enters that policy.
        Failed rollouts remain counted. Cancellation before optimizer mutation
        leaves both optimizers unchanged; exceptions never trigger a retry.
        """
        _check(check)
        _check_precision(self.device)
        count, height, width = self._validate_batch(batch)
        if noise is None:
            noise = torch.randn_like(batch.uniform_temperature) * NOISE_K
        elif (not isinstance(noise, Tensor) or noise.dtype != torch.float32
                or noise.device != self.device or noise.shape != (count, 8, height, width)
                or not bool(torch.isfinite(noise).all())):
            raise ValueError('noise must be finite float32 [B,8,Y,X] on the trainer device')
        self.decoder.train()
        self.policy.train()
        self.decoder_optimizer.zero_grad(set_to_none=True)
        self.policy_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, enabled=False):
            fields = self.policy(_policy_features(batch.prefix + noise[:, :2]))
            response = self._rollout(batch.physics, torch.cat((fields, fields), dim=0), check)
            temperature, reference = response.temperature_degC.split(count)
            if not torch.allclose((temperature[:, :2] - reference[:, :2]).detach(),
                                  batch.prefix, atol=1e-5, rtol=0):
                raise RuntimeError('Replay changed the fixed observation prefix')
            features = reconstruction_features(temperature, reference, fields, noise)
            reconstruction = voxel_loss(self.decoder(features), batch.target)
            smoothness = ((fields[..., 1:] - fields[..., :-1]).square().mean()
                          + (fields[..., 1:, :] - fields[..., :-1, :]).square().mean())
            heat_penalty = (fields - .5).square().mean()
            loss = reconstruction + .01 * smoothness + .001 * heat_penalty
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite minibatch loss')
            _check(check)
            loss.backward()
            decoder_norm = nn.utils.clip_grad_norm_(self.decoder.parameters(), 1., error_if_nonfinite=True)
            policy_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 1., error_if_nonfinite=True)
            _check(check)
            self.decoder_optimizer.step()
            self.policy_optimizer.step()
            self.optimizer_updates += 1
        return dict(
            loss=float(loss.detach()), reconstruction_loss=float(reconstruction.detach()),
            smoothness=float(smoothness.detach()), heat_penalty=float(heat_penalty.detach()),
            mean_heat_deviation=float((fields.detach() - .5).abs().mean()),
            decoder_grad_norm=float(decoder_norm.detach()), policy_grad_norm=float(policy_norm.detach()),
            max_energy_balance_error_J=float((response.energy_J - response.input_energy_J).detach().abs().max()),
            batch_size=count, rollout_specimens=2 * count,
            forward_specimens=self.forward_specimens, optimizer_updates=self.optimizer_updates,
        )
