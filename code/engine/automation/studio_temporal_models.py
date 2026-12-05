"""Causal ConvLSTM acquisition and recurrent residual U-Net reconstruction.

Adaptations of Shi et al. (2015) ConvLSTM and Ronneberger et al. (2015)
U-Net. Residual feature paths do not bypass the physical acquisition solver.
No model stores specimen state: callers explicitly own and reset that state.
"""
import torch
from torch import nn
from torch.nn import functional as F

from automation.volumetric_accuracy_models import _Residual2d


class ConvLSTMCell(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(inputs+hidden, 4*hidden, 3, padding=1)

    def forward(self, value, state=None):
        if state is None:
            h = value.new_zeros(value.shape[0], self.hidden, *value.shape[-2:])
            c = torch.zeros_like(h)
        else:
            h, c = state
        i, f, o, g = self.gates(torch.cat((value, h), 1)).chunk(4, 1)
        c = torch.sigmoid(f)*c + torch.sigmoid(i)*torch.tanh(g)
        h = torch.sigmoid(o)*torch.tanh(c)
        return h, (h, c)


def metadata_maps(reference, sizes, time_s, delta_s):
    """Public time/dimensions only; times scaled by the fixed 1.6s horizon."""
    values = [time_s/1.6, delta_s/1.6]
    if sizes is not None:
        values += [sizes[0]/50., sizes[1]/50., sizes[2]/3.]
    return reference.new_tensor(values)[None, :, None, None].expand(
        reference.shape[0], -1, *reference.shape[-2:])


class ConvLSTMHeatingNetwork(nn.Module):
    def __init__(self, width, sizes=None, feedback=False):
        super().__init__()
        self.sizes, self.feedback = sizes, feedback
        channels = 6 + (3 if sizes else 0) + (2 if feedback else 0)
        self.encoder = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.SiLU())
        self.memory = ConvLSTMCell(width, width)
        self.output = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, measured, state=None, feedback=None, *, time_s, delta_s):
        b, _, ny, nx = measured.shape
        y, x = torch.meshgrid(torch.linspace(-1, 1, ny, device=measured.device),
                              torch.linspace(-1, 1, nx, device=measured.device), indexing='ij')
        values = [measured, torch.stack((x, y))[None].expand(b, -1, -1, -1),
                  metadata_maps(measured, self.sizes, time_s, delta_s)]
        if self.feedback:
            if feedback is None or feedback.shape != (b, 2, ny, nx):
                raise ValueError('Controller feedback requires completed-pass [B,2,Y,X] predictions')
            values.append(feedback)
        value, state = self.memory(self.encoder(torch.cat(values, 1)), state)
        return self.output(value), state


class RecurrentResidualUNet(nn.Module):
    def __init__(self, nz, sizes=None, memory='convlstm', attention=False,
                 skips=True, heating_history=False, footprint=False):
        super().__init__()
        self.sizes, self.memory_kind = sizes, memory
        self.use_attention, self.skips, self.heating_history = attention, skips, heating_history
        channels = 3 + (3 if sizes else 0) + (1 if heating_history else 0)
        self.encoder = nn.ModuleList([_Residual2d(channels, 24), _Residual2d(24, 48, 2),
                                      _Residual2d(48, 72, 2)])
        self.cells = nn.ModuleList([ConvLSTMCell(c, c) for c in (24, 48, 72)]) if memory == 'convlstm' else nn.ModuleList()
        if attention:
            self.norm = nn.LayerNorm(72)
            self.attention = nn.MultiheadAttention(72, 4, batch_first=True)
            self.ffn_norm = nn.LayerNorm(72)
            self.ffn = nn.Sequential(nn.Linear(72, 144), nn.GELU(), nn.Linear(144, 72))
        self.up1, self.up0 = nn.Conv2d(72, 48, 1), nn.Conv2d(48, 24, 1)
        self.decode1, self.decode0 = _Residual2d(48, 48), _Residual2d(24, 24)
        self.footprint = footprint
        if footprint:
            self.footprint_head = nn.Conv2d(24, 1, 1)
            return
        self.nz = nz
        self.slice_logits = nn.Conv2d(24, nz, 1)
        self.voxel_projection = nn.Conv2d(24, 4*nz, 1)
        self.refinement = nn.Sequential(nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
                                       nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU(),
                                       nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
                                       nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU())
        self.voxel_head = nn.Conv3d(4, 1, 1)

    def step(self, frame, time_s, delta_s, heating, state=None, *, reconstruct=True):
        """One observed frame; state belongs only to this specimen batch."""
        cells, history = (None, []) if state is None else state
        inputs = [frame, metadata_maps(frame, self.sizes, time_s, delta_s)]
        if self.heating_history:
            inputs.append(heating)
        value = torch.cat(inputs, 1)
        features, updated = [], []
        for index, layer in enumerate(self.encoder):
            value = layer(value)
            if self.memory_kind == 'convlstm':
                value, cell = self.cells[index](value, None if cells is None else cells[index])
                updated.append(cell)
            features.append(value)
        coarse = features[-1]
        if self.use_attention:
            history = history + [coarse]
            if len(history) > 14:
                raise ValueError('Temporal attention exceeds the 14-observation acquisition contract')
            if not reconstruct:
                return None, (updated, history)
            b, c, y, x = coarse.shape
            tokens = torch.stack(history, 1).permute(0, 3, 4, 1, 2).reshape(b*y*x, len(history), c)
            normalized = self.norm(tokens)
            attended, _ = self.attention(normalized[:, -1:], normalized, normalized, need_weights=False)
            fused = tokens[:, -1:] + attended
            fused = fused + self.ffn(self.ffn_norm(fused))
            coarse = fused[:, 0].reshape(b, y, x, c).permute(0, 3, 1, 2)
        if not reconstruct:
            return None, (updated, history)
        half = F.interpolate(self.up1(coarse), size=features[1].shape[-2:], mode='bilinear', align_corners=False)
        half = self.decode1(half + features[1] if self.skips else half)
        full = F.interpolate(self.up0(half), size=features[0].shape[-2:], mode='bilinear', align_corners=False)
        full = self.decode0(full + features[0] if self.skips else full)
        if self.footprint:
            return self.footprint_head(full).unsqueeze(2), (updated, history)
        volume = self.voxel_projection(full).reshape(frame.shape[0], 4, self.nz, *frame.shape[-2:])
        logits = self.slice_logits(full).unsqueeze(1) + self.voxel_head(volume+self.refinement(volume))
        return logits, (updated, history)

    def forward(self, *args, **kwargs):
        raise ValueError('Recurrent reconstruction requires a timed sequence; use step or sequence inference')
