"""Batched AITCC camera observation outside the frozen engine (Deviation 8).

The engine's CameraAdapter.observe (engine/automation/studio_training_core.py, hash-bound, NOT edited) renders camera
kind 'aitcc' one specimen and one frame at a time, re-renders the 8 preheat frames on every call, and each
LWIRCamera.forward evaluates the 64-wavelength band radiance six times (five of them for constants: background,
NETD slope, calibration ends), each with two host synchronisations. On the RTX 4080 one call for 8 plates x 2 frames
takes ~4.6 s, so training with the AITCC camera would take minutes per update.

`install()` patches CameraAdapter.observe, in-process only. For kind 'aitcc' the replacement performs the engine's
computation, operation by operation, with the specimens and frames of a call stacked into one batch:
  * the read noise of every frame is drawn exactly as the engine draws it, one automation.lwir_camera.sample_read_noise
    call of shape (1, 1, H, W) per frame with the engine's seeds (preheat: seed + j, j < 8; acquired frames:
    seed + 8 + frame_offset + j), so the noise is bit-identical;
  * the surface band radiance is the engine's own LWIRCamera.band_radiance (with its range check);
  * the rest of LWIRCamera.forward (emissivity and reflected background, projection by grid_sample, the engine's
    per-frame Gaussian blur, lens transmission, NETD noise, RAW-code scaling and clamp, no quantisation, as in
    training) is replayed with the same expressions in the same order; the terms that do not depend on the surface
    (background radiance, NETD slope, calibration ends, projection grid, blur kernel, and the adapter's dn_per_K)
    are computed once per camera,
    device and dtype with the engine's expressions, so their values are those the engine computes on every call;
  * then the engine's crop of the plate and adaptive average pooling to the simulation grid, the preheat as the
    engine's left-to-right sum of the 8 preheat frames divided by 8 (no gradient), the engine's dn_per_K, and the
    output (frame - preheat) / (dn_per_K * 0.5).
The preheat of a seed depends only on that seed and the camera, so it is cached per adapter (bounded); this changes
no value. Memory: the full-resolution rendering is wrapped in torch.utils.checkpoint (recomputed in backward), as the
engine checkpoints each frame, and is done in specimen chunks of at most 32 million sensor pixels (LWIRCamera.forward's
limit); the band radiance (simulation-grid size) keeps its activations. The engine's per-call validity checks on the
noise (shape, device, dtype: asserted here; finiteness: guaranteed, the noise comes from torch.randn) are not repeated.
Every other camera kind ('ideal', 'gaussian') runs the engine's method unchanged, so installing this module changes
nothing for the earlier runs. tests/test_camera_ext.py compares outputs (bit-identical) and gradients with the
engine's method.

Training: scripts/train.py routes the worker through scripts/ext_worker.py --camera-fast whenever the config's camera
kind is 'aitcc'. Evaluation scripts call install() before building the model (no effect for other camera kinds).
"""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_ORIGINAL = None
_CACHE_LIMIT = 8192
MAX_PIXELS = 32_000_000          # LWIRCamera.forward refuses larger blocks


def installed():
    return _ORIGINAL is not None


def install():
    """Patch automation.studio_training_core.CameraAdapter.observe (idempotent)."""
    global _ORIGINAL
    from automation import studio_training_core as core
    if _ORIGINAL is None:
        _ORIGINAL = core.CameraAdapter.observe
        core.CameraAdapter.observe = observe
    return True


def _crop(config):
    """The engine's crop of the plate from the sensor image (CameraAdapter._lwir_frame)."""
    h = config.height * config.specimen_height_fraction
    w = h * config.specimen_width_mm / config.specimen_height_mm
    y0 = max(0, min(config.height-1, round((config.height-h)/2)))
    y1 = max(y0+1, min(config.height, round((config.height+h)/2)))
    x0 = max(0, min(config.width-1, round((config.width-w)/2)))
    x1 = max(x0+1, min(config.width, round((config.width+w)/2)))
    return y0, y1, x0, x1


def _noise(seeds_per_row, config, device, dtype):
    """[rows, frames, H, W]: one engine-shaped draw (1, 1, H, W) per frame seed."""
    from automation.lwir_camera import sample_read_noise
    return torch.stack([torch.cat([sample_read_noise((1, 1, config.height, config.width), seed=s, device=device,
                                                     dtype=dtype)[0] for s in row]) for row in seeds_per_row])


def _constants(camera, like):
    """Surface-independent terms of LWIRCamera.forward, with the engine's expressions, once per device and dtype."""
    store = camera.__dict__.setdefault('_camera_ext_constants', {})
    key = (like.device.type, like.device.index, like.dtype)
    if key not in store:
        c = camera.config
        with torch.no_grad():
            background = camera.band_radiance(like.new_tensor(c.background_degC))
            eps = torch.as_tensor(c.emissivity, device=like.device, dtype=like.dtype)
            y = (torch.arange(c.height, device=like.device, dtype=like.dtype) + .5) * 2 / c.height - 1
            x = (torch.arange(c.width, device=like.device, dtype=like.dtype) + .5) * 2 / c.width - 1
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            fy = c.specimen_height_fraction
            fx = fy * (c.specimen_width_mm / c.specimen_height_mm) * c.height / c.width
            ref = like.new_tensor(c.reference_degC)
            slope = (camera.band_radiance(ref + .05) - camera.band_radiance(ref - .05)) / .1
            lo = c.optics_transmission * camera.band_radiance(like.new_tensor(c.calibration_low_degC)) + (1-c.optics_transmission) * background
            hi = c.optics_transmission * camera.band_radiance(like.new_tensor(c.calibration_high_degC)) + (1-c.optics_transmission) * background
            blur = None
            if c.psf_sigma_pixels != 0:
                radius = math.ceil(3 * c.psf_sigma_pixels)
                axis = torch.arange(-radius, radius + 1, device=like.device, dtype=like.dtype)
                kernel = torch.exp(-0.5 * (axis / c.psf_sigma_pixels) ** 2)
                kernel = kernel / kernel.sum()
                blur = (radius, kernel.reshape(1, 1, 1, -1), kernel.reshape(1, 1, -1, 1))
            store[key] = dict(eps=eps, reflected=(1 - eps) * background, background=background,
                              grid=torch.stack((xx / fx, yy / fy), -1)[None],
                              inside=((xx.abs() < fx) & (yy.abs() < fy))[None, None],
                              stray=(1 - c.optics_transmission) * background,
                              noise_scale=c.netd_K * c.optics_transmission * slope, lo=lo, span=hi - lo, blur=blur)
    return store[key]


def _blur(image, blur):
    """LWIRCamera._blur: one frame at a time ([1, 1, H, W]), replicate padding, separable Gaussian."""
    if blur is None:
        return image
    radius, kx, ky = blur
    frames = []
    for frame in image:
        frame = F.conv2d(F.pad(frame[None], (radius, radius, 0, 0), mode='replicate'), kx)
        frames.append(F.conv2d(F.pad(frame, (0, 0, radius, radius), mode='replicate'), ky))
    return frames[0] if len(frames) == 1 else torch.cat(frames, dim=0)


def _codes(camera, surface, noise, k):
    """LWIRCamera.forward after the band radiance: [B, T, h, w] surface radiance -> [B, T, H, W] RAW codes."""
    c = camera.config
    b, t, h, w = surface.shape
    if noise.shape != (b, t, c.height, c.width) or noise.device != surface.device or noise.dtype != surface.dtype:
        raise ValueError('Noise must match output shape, device, dtype and be finite')
    image = F.grid_sample(surface.reshape(b * t, 1, h, w), k['grid'].expand(b * t, -1, -1, -1),
                          mode='bilinear', padding_mode='border', align_corners=False)
    image = torch.where(k['inside'], image, k['background'])
    radiance = c.optics_transmission * _blur(image, k['blur']) + k['stray']
    radiance = radiance.reshape(b, t, c.height, c.width)
    radiance = radiance + noise * k['noise_scale']
    return ((radiance - k['lo']) / k['span']).clamp(0, 1) * (2 ** c.bits - 1)


def _render(adapter, temperatures, noise, size):
    """Engine camera on a [B, T, h, w] block, cropped and pooled to `size`, in specimen chunks."""
    camera = adapter.camera
    c = camera.config
    y0, y1, x0, x1 = _crop(c)
    k = _constants(camera, temperatures)
    surface = k['eps'] * camera.band_radiance(temperatures) + k['reflected']

    def block(s, n):
        return F.adaptive_avg_pool2d(_codes(camera, s, n, k)[..., y0:y1, x0:x1], size)

    per = max(1, MAX_PIXELS // (temperatures.shape[1] * c.height * c.width))
    out = []
    for start in range(0, temperatures.shape[0], per):
        adapter.check()
        s, n = surface[start:start+per], noise[start:start+per]
        out.append(checkpoint(block, s, n, use_reentrant=False) if s.requires_grad else block(s, n))
    return torch.cat(out)


def _preheat(adapter, seeds, like):
    """[B, 1, h, w] engine preheat per specimen seed: sum(frame(seed + j), j < 8) / 8 left to right, no gradient."""
    cache = adapter.__dict__.setdefault('_camera_ext_preheat', {})
    key = lambda s: (int(s), like.device.type, like.device.index, like.dtype, tuple(like.shape[-2:]))
    found = {s: cache.get(key(s)) for s in dict.fromkeys(seeds)}      # taken before a possible clear below
    missing = [s for s, v in found.items() if v is None]
    if missing:
        config = adapter.camera.config
        with torch.no_grad():
            baseline = torch.full((len(missing), 8, *like.shape[-2:]), 21., device=like.device, dtype=like.dtype)
            noise = _noise([[s + j for j in range(8)] for s in missing], config, like.device, like.dtype)
            frames = _render(adapter, baseline, noise, like.shape[-2:])          # [M, 8, h, w]
            if len(cache) + len(missing) > _CACHE_LIMIT:
                cache.clear()
            for i, s in enumerate(missing):
                total = 0
                for j in range(8):
                    total = total + frames[i:i+1, j:j+1]
                found[s] = cache[key(s)] = total / 8
    return torch.cat([found[s] for s in seeds])


def observe(self, temperatures, seeds, frame_offset=None):
    """CameraAdapter.observe with kind 'aitcc' batched; other kinds: the engine's method."""
    seeds = list(seeds)
    if self.config['kind'] != 'aitcc' or len(seeds) != temperatures.shape[0]:
        return _ORIGINAL(self, temperatures, seeds, frame_offset)
    if frame_offset is not None and (type(frame_offset) is not int or frame_offset < 0
            or frame_offset+temperatures.shape[1] > 24):
        raise ValueError('Camera frame offset outside bounded observation stream')
    self.check()
    config = self.camera.config
    size = temperatures.shape[-2:]
    preheat = _preheat(self, seeds, temperatures)
    k = _constants(self.camera, temperatures)
    if 'dn_per_K' not in k:                      # the engine's expression; constant per camera, device and dtype
        with torch.no_grad():
            points = temperatures.new_tensor([config.calibration_low_degC, config.calibration_high_degC, 20.95, 21.05])
            radiance = self.camera.band_radiance(points)
            k['dn_per_K'] = (radiance[3]-radiance[2]) / .1 / (radiance[1]-radiance[0]) * (2**config.bits-1)
    dn_per_K = k['dn_per_K']
    offset = frame_offset or 0
    noise = _noise([[s + 8 + offset + j for j in range(temperatures.shape[1])] for s in seeds], config,
                   temperatures.device, temperatures.dtype)
    return (_render(self, temperatures, noise, size) - preheat) / (dn_per_K * .5)
