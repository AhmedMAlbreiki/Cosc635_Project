"""Dimension-aware companion; original geometry and FV source stay unchanged."""
import torch
import math
from torch import nn
from automation.volumetric_parallel_thermal import BatchedFrozenVoxelThermalSimulator, _FrozenBatchedLine


def dimensions(config):
    sim = config['simulator']
    return (sim['width_mm'], sim['height_mm'], sim['thickness_mm'])


class DimensionAwarePhysics(BatchedFrozenVoxelThermalSimulator):
    def __init__(self, target, sizes, *, dt_s=.01):
        if (len(sizes) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in sizes)
                or not 10 <= sizes[0] <= 100 or not 10 <= sizes[1] <= 100 or not 1 <= sizes[2] <= 20):
            raise ValueError('Unsupported physical specimen dimensions')
        super().__init__(target, dt_s=dt_s)
        width, height, thickness = sizes
        self.dx, self.dy, self.dz = width*.001/self.nx, height*.001/self.ny, thickness*.001/self.nz
        self.cell_area_m2 = self.dx*self.dy
        with torch.no_grad():
            mass = self.density_kg_m3*self.specific_heat_J_kgK*self.dx*self.dy*self.dz
            capacity = torch.full_like(self.real_capacity, mass)
            self.real_capacity = capacity*self.active
            a = self.active
            gx = self.conductivity_W_mK*self.dy*self.dz/self.dx*(a[..., 1:] & a[..., :-1]).to(capacity.dtype)
            gy = self.conductivity_W_mK*self.dx*self.dz/self.dy*(a[:, :, 1:, :] & a[:, :, :-1, :]).to(capacity.dtype)
            gz = self.conductivity_W_mK*self.dx*self.dy/self.dz*(a[:, 1:] & a[:, :-1]).to(capacity.dtype)
            self.x_solve = _FrozenBatchedLine(capacity, gx, self.dt_s/2, 2)
            self.y_solve = _FrozenBatchedLine(capacity, gy, self.dt_s/2, 1)
            self.z_solve = _FrozenBatchedLine(capacity, gz, self.dt_s, 0)
        self._configuration.update(dx=self.dx, dy=self.dy, dz=self.dz, cell_area_m2=self.cell_area_m2)


def size_channels(template, sizes):
    ratios = template.new_tensor(sizes)/template.new_tensor((50., 50., 3.))
    return ratios[None, :, None, None].expand(len(template), 3, *template.shape[-2:])


class SizeAwareDecoder(nn.Module):
    def __init__(self, model, sizes):
        super().__init__()
        self.model, self.sizes = model, sizes

    def forward(self, measured):
        return self.model(torch.cat((measured, size_channels(measured, self.sizes)), 1))
