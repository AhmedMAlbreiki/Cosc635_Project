"""Memory-admitted larger CUDA batches, preserving the earlier solver/trainer.

Only construction and batch limits change. Inherited timestep equations,
all-step safety screens, feature construction, losses and backward stay intact.
CPU profiling and previous failed campaigns are not resumed by this module.
"""
from __future__ import annotations

import math

import torch

from automation.end_to_end_training import COUNTS
from automation.volumetric_parallel_thermal import BatchedFrozenVoxelThermalSimulator
from automation.volumetric_parallel_training import (
    ParallelVolumetricTrainer, PreparedVolumetricBatch, _check, _check_precision,
)


def allocation_estimate_bytes(shape, dtype=torch.float32):
    """Conservative incremental factoring/concatenation/working-set allowance."""
    if (len(shape) != 4 or any(type(n) is not int or n < 1 for n in shape)
            or dtype not in (torch.float32,torch.float64)):
        raise ValueError('Require a positive integer BZYX shape and float32/float64')
    batch, nz, ny, nx = shape
    size = torch.empty((),dtype=dtype).element_size()
    cells = nz*ny*nx
    persistent = batch*cells*(size*(nx+ny+nz+5)+2)
    factor_workspace = 4*min(batch,16)*cells*max(nx,ny,nz)*size
    return 3*persistent+factor_workspace+256*1024**2


def admit_cuda_memory(shape, dtype, device):
    free, total = torch.cuda.mem_get_info(device)
    reserve = max(2*1024**3, math.ceil(.15*total))
    estimate = allocation_estimate_bytes(shape,dtype)
    if estimate+reserve > free:
        raise MemoryError(f'Large batch needs estimated {estimate} bytes plus {reserve} bytes headroom; '
                          f'only {free} bytes free. No automatic shrink or retry.')
    return dict(estimated_incremental_bytes=estimate,free_bytes=free,
                reserved_headroom_bytes=reserve,total_bytes=total)


class LargeBatchFrozenVoxelThermalSimulator(BatchedFrozenVoxelThermalSimulator):
    """Up to128 independent physical specimens on CUDA, fewer50000 cells each."""
    max_batch_size = 128
    factor_chunk_size = 16
    max_batch_cell_steps = 512_000_000

    def __init__(self, void_bzyx, *, dt_s=.01, dtype=torch.float32, check=None):
        _check(check)
        if not isinstance(void_bzyx,torch.Tensor) or void_bzyx.dtype != torch.bool:
            raise TypeError('Frozen geometry must be a Boolean [B,Z,Y,X] tensor')
        if (void_bzyx.ndim != 4 or not 1 <= void_bzyx.shape[0] <= self.max_batch_size
                or not 2 <= void_bzyx.shape[1] <= 24
                or not all(2 <= n <= 50 for n in void_bzyx.shape[2:])
                or math.prod(void_bzyx.shape[1:]) >= 50000):
            raise ValueError('Require B1..128, Z2..24, XY2..50 and fewer50000 cells/specimen')
        if void_bzyx.device.type != 'cuda':
            raise ValueError('Large batches require CUDA; the preserved small-batch CPU path is separate')
        _check_precision(void_bzyx.device)
        admission = admit_cuda_memory(tuple(void_bzyx.shape),dtype,void_bzyx.device)
        count = void_bzyx.shape[0]
        super().__init__(void_bzyx[:self.factor_chunk_size],dt_s=dt_s,dtype=dtype)
        with torch.no_grad():
            # Bound LU workspace independently of the eventual rollout batch.
            parts = [self]
            for start in range(self.factor_chunk_size,count,self.factor_chunk_size):
                _check(check)
                parts.append(BatchedFrozenVoxelThermalSimulator(
                    void_bzyx[start:start+self.factor_chunk_size],dt_s=dt_s,dtype=dtype))
            if len(parts) > 1:
                for name in tuple(name for name,_ in self.named_buffers()):
                    _check(check)
                    values = [part.get_buffer(name) for part in parts]
                    prefix, _, leaf = name.rpartition('.')
                    owner = self.get_submodule(prefix) if prefix else self
                    owner.register_buffer(leaf,torch.cat(values,dim=0))
            del parts
        self.batch_size = count
        self._configuration.update(batch_size=count,max_batch_size=self.max_batch_size,
                                   factor_chunk_size=self.factor_chunk_size)
        self.memory_admission = admission
        self._check_configuration()
        _check(check)

    def get_extra_state(self):
        return dict(super().get_extra_state(),schema='large_batch_frozen_voxel_thermal_v1')


class LargeBatchVolumetricTrainer(ParallelVolumetricTrainer):
    """Up to64 defect specimens plus64 healthy references per joint update.

All inherited training math and checkpointable networks are unchanged. One
update averages the minibatch loss; it is not B successive Adam updates.
Prepared batches are caller-owned. Release one before preparing its successor
when memory is tight; this helper never creates an unbounded dataset cache.
"""
    max_batch_size = 64

    def __init__(self, device='cuda', nz=16, decoder_lr=.0001, policy_lr=.001):
        if torch.device(device).type != 'cuda':
            raise ValueError('LargeBatchVolumetricTrainer requires CUDA')
        super().__init__(device=device,nz=nz,decoder_lr=decoder_lr,policy_lr=policy_lr)

    def _shape(self, void):
        if not isinstance(void,torch.Tensor) or void.dtype != torch.bool:
            raise TypeError('void_bzyx must be a Boolean tensor')
        if void.device != self.device:
            raise ValueError('Geometry must already be on the trainer device')
        if (void.ndim != 4 or not 1 <= void.shape[0] <= self.max_batch_size
                or void.shape[1] != self.nz or not all(2 <= n <= 50 for n in void.shape[-2:])
                or void[0].numel() >= 50000):
            raise ValueError('Require B1..64, matching Z, XY2..50 and fewer50000 cells/specimen')
        if bool(void[:,-1].any()):
            raise ValueError('Front observation/heating layer must remain solid')
        if 2*void.numel()*sum(COUNTS) > LargeBatchFrozenVoxelThermalSimulator.max_batch_cell_steps:
            raise ValueError('Combined physical rollout exceeds512M cell steps')
        return void.shape[0],void.shape[-2],void.shape[-1]

    def prepare_batch(self, void_bzyx, check=None):
        _check(check)
        _check_precision(self.device)
        count,height,width = self._shape(void_bzyx)
        admit_cuda_memory((2*count,self.nz,height,width),torch.float32,self.device)
        with torch.autocast(device_type=self.device.type,enabled=False), torch.no_grad():
            target = void_bzyx.detach().clone()[:,None]
            combined = torch.cat((target[:,0],torch.zeros_like(target[:,0])),dim=0)
            physics = LargeBatchFrozenVoxelThermalSimulator(combined,dt_s=.01,dtype=torch.float32,check=check)
            fields = torch.full((2*count,2,height,width),.5,device=self.device,dtype=torch.float32)
            response = self._rollout(physics,fields,check)
            temperature,reference = response.temperature_degC.split(count)
            prefix = (temperature[:,:2]-reference[:,:2]).detach()
            batch = PreparedVolumetricBatch(physics,target,temperature.detach(),reference.detach(),prefix,self._owner)
        self._validate_batch(batch)
        _check(check)
        return batch
