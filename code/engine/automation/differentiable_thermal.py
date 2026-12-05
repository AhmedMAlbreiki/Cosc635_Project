"""Frozen finite-volume physics with gradients to a time-varying heater.

Software-development backend, not Ansys calibration or campaign admission.
Matches desktop_preview's partial-cell x/2,y/2,z,y/2,x/2 update on a fixed
geometry. Geometry, material, switching times and sensor coordinates are NOT
differentiable inputs. No files, process control, campaign imports or data reads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ThermalResponse:
    temperature_degC: Tensor  # [batch, sample, Y, X], cell-center front samples
    energy_J: Tensor  # [batch, sample], stored energy above the initial state
    input_energy_J: Tensor  # [batch, sample], cumulative absorbed energy
    final_rise_K: Tensor  # [batch, Z, Y, X], includes isolated inactive cells
    times_s: Tensor  # [sample]
    heating_at_samples: Tensor  # [batch, sample, Y, X], step-just-ended flux fraction


def _integers(values: Sequence[int], name: str) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f'{name} must be a nonempty list or tuple of positive integers')
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError(f'{name} must contain positive integers, not booleans')
    return tuple(values)


class _FrozenLineSolve(nn.Module):
    """Use PyTorch's factored linear solve and its RHS derivative, not a custom adjoint."""

    def __init__(self, capacity: Tensor, links: Tensor, tau: float, axis: int):
        super().__init__()
        self.axis = axis
        mass = capacity.movedim(axis, -1)
        conductance = links.movedim(axis, -1) * tau
        zero = torch.zeros_like(mass[..., :1])
        diagonal = mass + torch.cat((conductance, zero), -1) + torch.cat((zero, conductance), -1)
        matrix = (torch.diag_embed(diagonal) - torch.diag_embed(conductance, offset=1)
                  - torch.diag_embed(conductance, offset=-1))
        lu, pivots = torch.linalg.lu_factor(matrix)
        self.register_buffer('mass', mass.clone())
        self.register_buffer('lu', lu)
        self.register_buffer('pivots', pivots)

    def forward(self, rise: Tensor, source: Tensor | None = None) -> Tensor:
        # Batch is the leading dimension; axis is relative to the three spatial axes.
        rhs = self.mass * rise.movedim(self.axis + 1, -1)
        if source is not None:
            rhs = rhs + source.movedim(self.axis + 1, -1)
        solved = torch.linalg.lu_solve(self.lu, self.pivots, rhs.unsqueeze(-1)).squeeze(-1)
        return solved.movedim(-1, self.axis + 1)


class FrozenThermalSimulator(nn.Module):
    """Map heater fractions [B,K,Y,X] to thermal movies without trainable physics.

    A single supplied depth grid is shared by the batch. Fields are held for
    positive integer numbers of dt_s steps; switching times are fixed. Samples
    use the flux of the step just ended, including a heating-interval endpoint.
    Grid rows increase physical Y; columns increase X; Z runs rear to front.

    Pass an optional check callback for an external STOP/deadline/resource gate.
    This pure module does not grant authority to run a research experiment.
    Construct on the desired dtype/device; float32 and float64 are supported.
    """

    conductivity_W_mK = 60.5
    density_kg_m3 = 7850.0
    specific_heat_J_kgK = 434.0
    initial_temperature_degC = 21.0
    flux_scale_W_m2 = 10000.0
    max_energy_J = 24.0
    max_temperature_degC = 30.0
    max_steps = 320
    max_batch_cell_steps = 12_000_000
    _configuration_fields = ('dt_s', 'nz', 'ny', 'nx', 'cell_area_m2',
                             'conductivity_W_mK', 'density_kg_m3', 'specific_heat_J_kgK',
                             'initial_temperature_degC', 'flux_scale_W_m2',
                             'max_energy_J', 'max_temperature_degC', 'max_steps',
                             'max_batch_cell_steps')

    def __init__(self, depth_mm: Tensor, *, nz: int = 12, dt_s: float = .01):
        super().__init__()
        if not isinstance(depth_mm, Tensor) or depth_mm.dtype not in (torch.float32, torch.float64):
            raise TypeError('depth_mm must be a float32 or float64 tensor')
        if depth_mm.requires_grad:
            raise ValueError('Geometry must be frozen; geometry gradients are not supported')
        if depth_mm.ndim != 2 or not all(2 <= n <= 50 for n in depth_mm.shape):
            raise ValueError('depth_mm must be a [Y,X] grid with each dimension in [2,50]')
        if not bool(torch.isfinite(depth_mm).all()) or bool(((depth_mm < 0) | (depth_mm > 2)).any()):
            raise ValueError('Depths must be finite in [0,2] mm')
        if type(nz) is not int or not 2 <= nz <= 24 or nz * depth_mm.numel() >= 50000:
            raise ValueError('Require 2..24 Z layers and fewer than 50000 cells')
        if (isinstance(dt_s, bool) or not isinstance(dt_s, Real) or not math.isfinite(dt_s)
                or not .0001 <= dt_s <= .02 or abs(.02 / dt_s - round(.02 / dt_s)) > 1e-8):
            raise ValueError('dt_s must be in [.0001,.02] seconds and divide .02 seconds')
        self.dt_s = float(dt_s)
        self.nz = nz
        self.ny, self.nx = depth_mm.shape
        self.cell_area_m2 = (.05 / self.nx) * (.05 / self.ny)
        self.register_buffer('depth_mm', depth_mm.detach().clone())
        with torch.no_grad():
            dx, dy = .05 / self.nx, .05 / self.ny
            edges = torch.linspace(0., .003, nz + 1, dtype=depth_mm.dtype, device=depth_mm.device)
            bottom = torch.maximum(edges[:-1, None, None], self.depth_mm[None] * .001)
            height = (edges[1:, None, None] - bottom).clamp_min(0.)
            active = height > 1e-14
            centroid = bottom + height / 2
            real_capacity = self.density_kg_m3 * self.specific_heat_J_kgK * dx * dy * height
            dummy_capacity = self.density_kg_m3 * self.specific_heat_J_kgK * dx * dy * .003 / nz
            capacity = torch.where(active, real_capacity, dummy_capacity)
            k = self.conductivity_W_mK
            gx = k * dy / dx * torch.minimum(height[:, :, :-1], height[:, :, 1:])
            gy = k * dx / dy * torch.minimum(height[:, :-1, :], height[:, 1:, :])
            gz = k * dx * dy / (centroid[1:] - centroid[:-1]).clamp_min(1e-14) * (active[1:] & active[:-1])
            self.x_solve = _FrozenLineSolve(capacity, gx, self.dt_s / 2, 2)
            self.y_solve = _FrozenLineSolve(capacity, gy, self.dt_s / 2, 1)
            self.z_solve = _FrozenLineSolve(capacity, gz, self.dt_s, 0)
        self.register_buffer('real_capacity', real_capacity)
        self.register_buffer('active', active)
        self.register_buffer('front_height_m', height[-1].clone())
        selector = torch.zeros_like(capacity)
        selector[-1] = 1.
        self.register_buffer('front_selector', selector)
        self._configuration = {name: getattr(self, name) for name in self._configuration_fields}

    def _check_configuration(self) -> None:
        if any(type(getattr(self, name)) is not type(value) or getattr(self, name) != value
               for name, value in self._configuration.items()):
            raise RuntimeError('Frozen simulator configuration changed; construct a new simulator')
        if any(type(solver.axis) is not int or solver.axis != axis for solver, axis in
               ((self.x_solve, 2), (self.y_solve, 1), (self.z_solve, 0))):
            raise RuntimeError('Frozen solver axis changed; construct a new simulator')

    def get_extra_state(self) -> dict:
        self._check_configuration()
        return {'schema': 'frozen_thermal_physics_v1', **self._configuration}

    def set_extra_state(self, state: dict) -> None:
        expected = self.get_extra_state()
        if (type(state) is not dict or state != expected
                or any(type(state[k]) is not type(v) for k, v in expected.items())):
            raise RuntimeError('Checkpoint physics configuration does not match this simulator')

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Reject incompatible physics before loading even the first buffer, also
        # when nested in another model or called with load_state_dict(strict=False).
        if local_metadata.get('assign_to_params_buffers', False):
            raise RuntimeError('assign=True is not supported for frozen physics state restoration')
        self.set_extra_state(state_dict.get(prefix + '_extra_state'))
        for name, expected in self.named_buffers():
            value = state_dict.get(prefix + name)
            if (not isinstance(value, Tensor) or isinstance(value, nn.Parameter) or value.dtype != expected.dtype
                    or value.shape != expected.shape or value.requires_grad
                    or not torch.equal(value.to(device=expected.device), expected)):
                raise RuntimeError('Checkpoint frozen physics buffer differs: ' + name)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, heating: Tensor, steps_per_frame: Sequence[int], *,
                sample_steps: Sequence[int] | None = None,
                check: Callable[[], None] | None = None) -> ThermalResponse:
        if check is not None and not callable(check):
            raise TypeError('check must be callable')
        if check is not None:
            check()
        self._check_configuration()
        counts = _integers(steps_per_frame, 'steps_per_frame')
        total_steps = sum(counts)
        if total_steps > self.max_steps or total_steps * self.dt_s > 1.6 + 1e-12:
            raise ValueError('Sequence exceeds the 320-step or 1.6-second development bound')
        samples = tuple(range(1, total_steps + 1)) if sample_steps is None else _integers(sample_steps, 'sample_steps')
        if any(a >= b for a, b in zip(samples, samples[1:])) or samples[-1] > total_steps:
            raise ValueError('sample_steps must be strictly increasing within the sequence')
        if not isinstance(heating, Tensor) or heating.dtype not in (torch.float32, torch.float64):
            raise TypeError('heating must be a float32 or float64 tensor')
        if heating.dtype != self.depth_mm.dtype or heating.device != self.depth_mm.device:
            raise ValueError('heating dtype/device must match the simulator')
        if (heating.ndim != 4 or not 1 <= heating.shape[0] <= 8
                or heating.shape[1:] != (len(counts), self.ny, self.nx)):
            raise ValueError('heating must have shape [B,K,Y,X], B in [1,8], one field per interval')
        if heating.shape[0] * total_steps * self.real_capacity.numel() > self.max_batch_cell_steps:
            raise ValueError('Batch exceeds the bounded differentiable rollout cell-step budget')
        if not bool(torch.isfinite(heating).all()) or bool(((heating < 0) | (heating > 1)).any()):
            raise ValueError('Heater fractions must be finite in [0,1]; no automatic clipping')
        durations = heating.new_tensor(counts) * self.dt_s
        requested_energy = (heating.sum((-2, -1)) * durations).sum(-1) * self.cell_area_m2 * self.flux_scale_W_m2
        if bool((requested_energy.detach() > self.max_energy_J + 1e-6).any()):
            raise ValueError('Requested heating exceeds 24 J per specimen')

        rise = heating.new_zeros((heating.shape[0], self.nz, self.ny, self.nx))
        absorbed = heating.new_zeros(heating.shape[0])
        temperatures, stored_energies, input_energies, applied = [], [], [], []
        sample_set, step = set(samples), 0
        for frame, count in enumerate(counts):
            field = heating[:, frame]
            flux = self.flux_scale_W_m2 * field
            source = (self.dt_s * self.cell_area_m2 * flux[:, None]) * self.front_selector
            interval_step_energy = source.sum((1, 2, 3))
            for _ in range(count):
                if check is not None:
                    check()
                self._check_configuration()
                rise = self.x_solve(rise)
                rise = self.y_solve(rise)
                rise = self.z_solve(rise, source)
                rise = self.y_solve(rise)
                rise = self.x_solve(rise)
                absorbed = absorbed + interval_step_energy
                front = (self.initial_temperature_degC + rise[:, -1]
                         + flux * self.front_height_m / (2 * self.conductivity_W_mK))
                stored = (rise * self.real_capacity).sum((1, 2, 3))
                self._screen(rise, front, stored, absorbed)
                step += 1
                if step in sample_set:
                    temperatures.append(front)
                    stored_energies.append(stored)
                    input_energies.append(absorbed)
                    applied.append(field)
        if check is not None:
            check()
        return ThermalResponse(torch.stack(temperatures, 1), torch.stack(stored_energies, 1),
                               torch.stack(input_energies, 1), rise,
                               heating.new_tensor(samples) * self.dt_s, torch.stack(applied, 1))

    def _screen(self, rise: Tensor, front: Tensor, stored: Tensor, absorbed: Tensor) -> None:
        # Detach only audit scalars, never the tensors returned to the training graph.
        internal = rise.detach()[:, self.active]
        surface = front.detach()
        if not bool(torch.isfinite(internal).all()) or not bool(torch.isfinite(surface).all()):
            raise ValueError('Nonfinite simulated temperature')
        if (bool((internal < -1e-4).any()) or bool((surface < self.initial_temperature_degC - 1e-4).any())
                or bool((internal > self.max_temperature_degC - self.initial_temperature_degC).any())
                or bool((surface > self.max_temperature_degC).any())):
            raise ValueError('Simulated temperature outside [20.9999,30] degC screen')
        error = (stored.detach() - absorbed.detach()).abs()
        if (not bool(torch.isfinite(stored.detach()).all())
                or not bool(torch.isfinite(absorbed.detach()).all())
                or bool((stored.detach() > self.max_energy_J + 1e-6).any())
                or bool((absorbed.detach() > self.max_energy_J + 1e-6).any())):
            raise ValueError('Simulated stored/input energy exceeds the finite 24 J screen')
        if not bool(torch.isfinite(error).all()) or bool((error > 1e-7 + .01 * absorbed.detach().abs()).any()):
            raise ValueError('Finite-volume energy balance exceeds the 1% screen')
