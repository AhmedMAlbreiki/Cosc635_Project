"""Incremental companion using the preserved frozen FV operators and screens."""
import torch


class StatefulThermal:
    def __init__(self, physics, check=lambda: None):
        self.physics, self.check = physics, check
        self.rise = torch.zeros_like(physics.real_capacity)
        self.absorbed = self.rise.new_zeros(physics.batch_size)
        self.steps = 0
        self.failed = False

    def advance(self, field, count, *, sample_steps=None):
        """Advance one held field, keeping both state and its autograd history."""
        if self.failed:
            raise RuntimeError('Stateful thermal session failed; continuation is forbidden')
        p = self.physics
        try:
            samples = (count,) if sample_steps is None else tuple(sample_steps)
            self.check()
            p._check_configuration()
            if (type(count) is not int or not 1 <= count <= 40 or self.steps+count > 160
                    or (self.steps+count)*p.dt_s > 1.6+1e-12
                    or (self.steps+count)*p.real_capacity.numel() > p.max_batch_cell_steps):
                raise ValueError('Stateful cumulative time/step/cell-step bound exceeded')
            if (not samples or any(type(x) is not int or not 1 <= x <= count for x in samples)
                    or any(a >= b for a, b in zip(samples, samples[1:]))):
                raise ValueError('Samples must increase within the interval')
            if (not isinstance(field, torch.Tensor) or field.shape != (p.batch_size, p.ny, p.nx)
                    or field.dtype != p.real_capacity.dtype or field.device != p.real_capacity.device
                    or not bool(torch.isfinite(field).all()) or bool(((field < 0) | (field > 1)).any())):
                raise ValueError('Field must match physics and be finite within [0,1]')
            if torch.is_autocast_enabled(field.device.type):
                raise RuntimeError('Autocast must be disabled')
            if field.device.type == 'cuda' and torch.backends.cuda.matmul.allow_tf32:
                raise RuntimeError('TF32 must be disabled')
            flux = p.flux_scale_W_m2*field
            source = p.dt_s*p.cell_area_m2*flux[:, None]*p.front_selector
            source_energy = source.sum((1, 2, 3))
            if bool((self.absorbed.detach()+source_energy.detach()*count > p.max_energy_J+1e-6).any()):
                raise ValueError('Cumulative heating exceeds energy limit')
            rise, absorbed = self.rise, self.absorbed
            frames = []
            for step in range(1, count+1):
                self.check()
                p._check_configuration()
                rise = p.x_solve(rise)
                rise = p.y_solve(rise)
                rise = p.z_solve(rise, source)
                rise = p.y_solve(rise)
                rise = p.x_solve(rise)
                absorbed = absorbed+source_energy
                front = 21.+rise[:, -1]+flux*p.dz/(2*p.conductivity_W_mK)
                stored = (rise*p.real_capacity).sum((1, 2, 3))
                if bool(p._screen_flags(rise, front, stored, absorbed).any()):
                    raise ValueError('Stateful temperature/energy/finite screen failed')
                if step in samples:
                    frames.append(front)
            self.check()
            self.rise, self.absorbed = rise, absorbed
            self.steps += count
            return torch.stack(frames, 1)
        except Exception:
            self.failed = True
            raise
