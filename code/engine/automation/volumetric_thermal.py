"""Frozen Cartesian 3D solid/void heat conduction with heater-input gradients.

True voxel geometry [Z,Y,X], including buried cavities and overhangs. Void
cells have zero physical heat capacity and insulating interfaces. No air,
radiation, convection, geometry derivative, or Ansys-equivalence claim.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn

from automation.differentiable_thermal import ThermalResponse, _FrozenLineSolve, _integers


class FrozenVoxelThermalSimulator(nn.Module):
    conductivity_W_mK = 60.5
    density_kg_m3 = 7850.
    specific_heat_J_kgK = 434.
    initial_temperature_degC = 21.
    flux_scale_W_m2 = 10000.
    max_energy_J = 24.
    max_temperature_degC = 30.
    max_steps = 320
    max_batch_cell_steps = 12_000_000

    def __init__(self, void_zyx, *, dt_s=.01, dtype=torch.float32):
        super().__init__()
        if not isinstance(void_zyx, torch.Tensor) or void_zyx.dtype != torch.bool:
            raise TypeError('Frozen geometry must be a boolean [Z,Y,X] void mask')
        if (void_zyx.ndim != 3 or not 2 <= void_zyx.shape[0] <= 24
                or not all(2 <= n <= 50 for n in void_zyx.shape[1:]) or void_zyx.numel() >= 50000):
            raise ValueError('Require 2..24 Z layers, 2..50 XY cells, and fewer than50000 cells')
        if bool(void_zyx[-1].any()):
            raise ValueError('Front observation/heating layer must be intact solid')
        if dtype not in (torch.float32, torch.float64):
            raise TypeError('Only float32/float64 physics are supported')
        if (isinstance(dt_s, bool) or not isinstance(dt_s, Real) or not math.isfinite(dt_s)
                or not .0001 <= dt_s <= .02 or abs(.02/dt_s-round(.02/dt_s)) > 1e-8):
            raise ValueError('dt must divide.02 s and remain within[.0001,.02]')
        self.nz, self.ny, self.nx = void_zyx.shape
        self.dt_s = float(dt_s)
        self.dx, self.dy, self.dz = .05/self.nx, .05/self.ny, .003/self.nz
        self.cell_area_m2 = self.dx*self.dy
        self.register_buffer('void_zyx', void_zyx.detach().clone())
        self.register_buffer('active', ~void_zyx.detach().clone())
        mass = self.density_kg_m3*self.specific_heat_J_kgK*self.dx*self.dy*self.dz
        with torch.no_grad():
            capacity = torch.full(void_zyx.shape, mass, dtype=dtype, device=void_zyx.device)
            self.register_buffer('real_capacity', capacity*self.active)
            gx = self.conductivity_W_mK*self.dy*self.dz/self.dx*(self.active[:, :, 1:] & self.active[:, :, :-1]).to(dtype)
            gy = self.conductivity_W_mK*self.dx*self.dz/self.dy*(self.active[:, 1:, :] & self.active[:, :-1, :]).to(dtype)
            gz = self.conductivity_W_mK*self.dx*self.dy/self.dz*(self.active[1:] & self.active[:-1]).to(dtype)
            self.x_solve = _FrozenLineSolve(capacity, gx, self.dt_s/2, 2)
            self.y_solve = _FrozenLineSolve(capacity, gy, self.dt_s/2, 1)
            self.z_solve = _FrozenLineSolve(capacity, gz, self.dt_s, 0)
            selector = torch.zeros_like(capacity)
            selector[-1] = 1.
            self.register_buffer('front_selector', selector)
        self._configuration = {name: getattr(self, name) for name in
            ('nz', 'ny', 'nx', 'dt_s', 'dx', 'dy', 'dz', 'cell_area_m2', 'conductivity_W_mK',
             'density_kg_m3', 'specific_heat_J_kgK', 'initial_temperature_degC', 'flux_scale_W_m2',
             'max_energy_J', 'max_temperature_degC', 'max_steps', 'max_batch_cell_steps')}

    def _check_configuration(self):
        if any(type(getattr(self, k)) is not type(v) or getattr(self, k) != v for k, v in self._configuration.items()):
            raise RuntimeError('Frozen voxel physics configuration changed')
        if (self.x_solve.axis, self.y_solve.axis, self.z_solve.axis) != (2, 1, 0):
            raise RuntimeError('Frozen line-solve axes changed')

    def get_extra_state(self):
        self._check_configuration()
        return dict(schema='frozen_voxel_thermal_v1', **self._configuration)

    def set_extra_state(self, value):
        expected = self.get_extra_state()
        if type(value) is not dict or value != expected or any(type(value[k]) is not type(v) for k, v in expected.items()):
            raise RuntimeError('Voxel physics checkpoint configuration differs')

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if local_metadata.get('assign_to_params_buffers', False):
            raise RuntimeError('Cannot assign buffers into frozen physics')
        self.set_extra_state(state_dict.get(prefix+'_extra_state'))
        for name, expected in self.named_buffers():
            value = state_dict.get(prefix+name)
            if (not isinstance(value, torch.Tensor) or isinstance(value, nn.Parameter) or value.requires_grad
                    or value.dtype != expected.dtype or value.shape != expected.shape
                    or not torch.equal(value.to(expected.device), expected)):
                raise RuntimeError('Voxel physics checkpoint buffer differs: '+name)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, heating, steps_per_frame, *, sample_steps=None, check=None):
        if check is not None and not callable(check):
            raise TypeError('check must be callable')
        if check:
            check()
        self._check_configuration()
        counts = _integers(steps_per_frame, 'steps_per_frame')
        total = sum(counts)
        samples = tuple(range(1, total+1)) if sample_steps is None else _integers(sample_steps, 'sample_steps')
        if total > self.max_steps or total*self.dt_s > 1.6+1e-12:
            raise ValueError('Voxel rollout exceeds finite time/step bound')
        if any(a >= b for a, b in zip(samples, samples[1:])) or samples[-1] > total:
            raise ValueError('Samples must be strictly increasing within the sequence')
        if (not isinstance(heating, torch.Tensor) or heating.dtype != self.real_capacity.dtype
                or heating.device != self.real_capacity.device):
            raise TypeError('Heating dtype/device must match frozen physics')
        if heating.ndim != 4 or not 1 <= heating.shape[0] <= 8 or heating.shape[1:] != (len(counts), self.ny, self.nx):
            raise ValueError('Heating must be[B,K,Y,X], B1..8, one map per interval')
        if total*heating.shape[0]*self.real_capacity.numel() > self.max_batch_cell_steps:
            raise ValueError('Voxel rollout cell-step bound exceeded')
        if not bool(torch.isfinite(heating).all()) or bool(((heating < 0) | (heating > 1)).any()):
            raise ValueError('Heating must be finite within[0,1]')
        requested = (heating.sum((-2, -1))*heating.new_tensor(counts)*self.dt_s).sum(-1)*self.cell_area_m2*self.flux_scale_W_m2
        if bool((requested.detach() > self.max_energy_J+1e-6).any()):
            raise ValueError('Requested voxel heating exceeds24J')
        rise = heating.new_zeros((heating.shape[0], self.nz, self.ny, self.nx))
        absorbed = heating.new_zeros(heating.shape[0])
        temperatures, energies, inputs, applied = [], [], [], []
        sample_set, step = set(samples), 0
        for ordinal, count in enumerate(counts):
            field = heating[:, ordinal]
            flux = self.flux_scale_W_m2*field
            source = self.dt_s*self.cell_area_m2*flux[:, None]*self.front_selector
            for _ in range(count):
                if check:
                    check()
                self._check_configuration()
                rise = self.x_solve(rise)
                rise = self.y_solve(rise)
                rise = self.z_solve(rise, source)
                rise = self.y_solve(rise)
                rise = self.x_solve(rise)
                absorbed = absorbed+source.sum((1, 2, 3))
                front = 21.+rise[:, -1]+flux*self.dz/(2*self.conductivity_W_mK)
                stored = (rise*self.real_capacity).sum((1, 2, 3))
                self._screen(rise, front, stored, absorbed)
                step += 1
                if step in sample_set:
                    temperatures.append(front)
                    energies.append(stored)
                    inputs.append(absorbed)
                    applied.append(field)
        if check:
            check()
        return ThermalResponse(torch.stack(temperatures, 1), torch.stack(energies, 1), torch.stack(inputs, 1),
                               rise, heating.new_tensor(samples)*self.dt_s, torch.stack(applied, 1))

    def _screen(self, rise, front, stored, absorbed):
        internal = rise.detach()[:, self.active]
        surface = front.detach()
        if not bool(torch.isfinite(internal).all() & torch.isfinite(surface).all()):
            raise ValueError('Nonfinite voxel temperature')
        if bool((internal < -1e-4).any() | (internal > 9.).any() | (surface < 20.9999).any() | (surface > 30.).any()):
            raise ValueError('Voxel temperature screen failed')
        error = (stored-absorbed).detach().abs()
        if (not bool(torch.isfinite(stored).all() & torch.isfinite(absorbed).all())
                or bool((stored.detach() > 24.+1e-6).any() | (absorbed.detach() > 24.+1e-6).any())
                or bool((error > 1e-7+.01*absorbed.detach().abs()).any())):
            raise ValueError('Voxel energy balance or24J screen failed')
