"""Differentiable, estimated AITCC RAW camera for front-facing flat specimens.

Input: Celsius [B,T,H,W] surface fields, no internal geometry. Output: floating
RAW codes [B,T,720,1280]. Radiometry is band-integrated W/m^2/sr. Camera constants
are frozen; derivatives flow to temperature and optional emissivity tensors.
This approximates an uncalibrated camera, not proprietary AITCC processing.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LWIRConfig:
    height: int = 720
    width: int = 1280
    pixel_pitch_um: float = 12.0
    wavelength_min_um: float = 8.0
    wavelength_max_um: float = 14.0
    spectral_points: int = 64
    focal_length_mm: float = 36.13
    specimen_width_mm: float = 50.0
    specimen_height_mm: float = 50.0
    specimen_height_fraction: float = 0.8
    emissivity: float = 0.85
    background_degC: float = 25.0
    optics_transmission: float = 0.9
    psf_sigma_pixels: float = 1.0
    netd_K: float = 0.05
    reference_degC: float = 25.0
    bits: int = 14
    calibration_low_degC: float = 0.0
    calibration_high_degC: float = 100.0
    nominal_fps: float = 30.0

    def __post_init__(self):
        for name in ('height', 'width', 'spectral_points', 'bits'):
            if type(getattr(self, name)) is not int:
                raise ValueError(f'{name} must be an integer')
        if not (1 <= self.height <= 2160 and 1 <= self.width <= 3840
                and 8 <= self.spectral_points <= 256 and 8 <= self.bits <= 24):
            raise ValueError('Resolution, quadrature or bit depth outside supported limits')
        for name, value in vars(self).items():
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite and numeric')
        for name in ('pixel_pitch_um', 'focal_length_mm', 'specimen_width_mm',
                     'specimen_height_mm', 'nominal_fps'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not (0 < self.wavelength_min_um < self.wavelength_max_um <= 100):
            raise ValueError('Invalid wavelength band')
        if not (0 <= self.emissivity <= 1 and 0 < self.optics_transmission <= 1
                and 0 < self.specimen_height_fraction <= 1):
            raise ValueError('Invalid emissivity, transmission or framing')
        if not (0 <= self.psf_sigma_pixels <= 8 and 0 <= self.netd_K <= 1):
            raise ValueError('Invalid blur or NETD')
        if not (self.calibration_low_degC < self.calibration_high_degC):
            raise ValueError('Calibration range must increase')
        for name in ('background_degC', 'reference_degC', 'calibration_low_degC',
                     'calibration_high_degC'):
            if not -100 <= getattr(self, name) <= 500:
                raise ValueError(f'{name} outside -100..500 Celsius')

    @property
    def fov_deg(self):
        return tuple(math.degrees(2 * math.atan(n * self.pixel_pitch_um / 1000
                                               / (2 * self.focal_length_mm)))
                     for n in (self.width, self.height))

    @property
    def implied_distance_mm(self):
        return (self.focal_length_mm * self.specimen_height_mm
                / (self.height * self.pixel_pitch_um / 1000 * self.specimen_height_fraction))


class LWIRCamera(nn.Module):
    def __init__(self, config=LWIRConfig()):
        super().__init__()
        self.config = config
        # SI constants are exact. Integrate per-metre spectral radiance over metres.
        wavelengths = torch.linspace(config.wavelength_min_um * 1e-6,
                                     config.wavelength_max_um * 1e-6,
                                     config.spectral_points, dtype=torch.float64)
        weights = torch.full_like(wavelengths, (wavelengths[-1] - wavelengths[0])
                                  / (config.spectral_points - 1))
        weights[0] /= 2
        weights[-1] /= 2
        self.register_buffer('wavelengths_m', wavelengths)
        self.register_buffer('quadrature_weights_m', weights)

    def band_radiance(self, temperature_degC):
        """Flat spectral response estimate. Streaming sum avoids a 64x image tensor."""
        if temperature_degC.dtype not in (torch.float32, torch.float64):
            raise ValueError('Use float32 or float64 temperatures')
        if not torch.isfinite(temperature_degC).all() or not (
                (temperature_degC >= -100) & (temperature_degC <= 500)).all():
            raise ValueError('Surface temperature must be finite, -100..500 Celsius')
        kelvin = temperature_degC + 273.15
        wavelengths = self.wavelengths_m.to(temperature_degC)
        weights = self.quadrature_weights_m.to(temperature_degC)
        result = torch.zeros_like(kelvin)
        c1 = 2 * 6.62607015e-34 * 299792458.0 ** 2
        c2 = 6.62607015e-34 * 299792458.0 / 1.380649e-23
        for wavelength, weight in zip(wavelengths, weights):
            result = result + weight * (c1 / wavelength ** 5) / torch.expm1(c2 / (wavelength * kelvin))
        return result

    def _blur(self, image):
        sigma = self.config.psf_sigma_pixels
        if sigma == 0:
            return image
        # Keep convolution batch shape stable when replaying an acquisition prefix.
        if image.shape[0] > 1:
            return torch.cat([self._blur(frame[None]) for frame in image], dim=0)
        radius = math.ceil(3 * sigma)
        axis = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel = torch.exp(-0.5 * (axis / sigma) ** 2)
        kernel = kernel / kernel.sum()
        image = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode='replicate'),
                         kernel.reshape(1, 1, 1, -1))
        return F.conv2d(F.pad(image, (0, 0, radius, radius), mode='replicate'),
                        kernel.reshape(1, 1, -1, 1))

    def forward(self, temperature_degC, *, emissivity=None, noise_standard_normal=None,
                quantization='none'):
        """Noise is supplied by caller for exact prefix/backward replay.

        Quantization: none (smooth training), hard (evaluation), ste (rounded
        forward with approximate straight-through derivative). Clipping is real
        and has zero derivative outside the sensor range. No automatic RNG calls.
        Frame timestamps/exposure integration are the caller's responsibility.
        """
        c = self.config
        if temperature_degC.ndim != 4 or min(temperature_degC.shape) < 1:
            raise ValueError('Expected nonempty Celsius [B,T,H,W]')
        if quantization not in ('none', 'hard', 'ste'):
            raise ValueError('Unknown quantization mode')
        b, t, h, w = temperature_degC.shape
        if b * t * c.height * c.width > 32_000_000:
            raise ValueError('Render in frame chunks of at most 32 million output pixels')
        eps = torch.as_tensor(c.emissivity if emissivity is None else emissivity,
                              device=temperature_degC.device, dtype=temperature_degC.dtype)
        if not torch.isfinite(eps).all() or not ((eps >= 0) & (eps <= 1)).all():
            raise ValueError('Emissivity must be finite in [0,1]')
        if torch.broadcast_shapes(eps.shape, temperature_degC.shape) != temperature_degC.shape:
            raise ValueError('Emissivity must broadcast to the surface field')
        background = self.band_radiance(temperature_degC.new_tensor(c.background_degC))
        surface = eps * self.band_radiance(temperature_degC) + (1 - eps) * background
        # Front-facing square/rectangular specimen, centred in a background plane.
        # Map pixel centres without stretching the square to the 16:9 sensor.
        y = (torch.arange(c.height, device=surface.device, dtype=surface.dtype) + .5) * 2 / c.height - 1
        x = (torch.arange(c.width, device=surface.device, dtype=surface.dtype) + .5) * 2 / c.width - 1
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        fy = c.specimen_height_fraction
        fx = fy * (c.specimen_width_mm / c.specimen_height_mm) * c.height / c.width
        grid = torch.stack((xx / fx, yy / fy), -1)[None].expand(b * t, -1, -1, -1)
        image = F.grid_sample(surface.reshape(b * t, 1, h, w), grid,
                              mode='bilinear', padding_mode='border', align_corners=False)
        inside = ((xx.abs() < fx) & (yy.abs() < fy))[None, None]
        image = torch.where(inside, image, background)
        radiance = c.optics_transmission * self._blur(image) + (1 - c.optics_transmission) * background
        radiance = radiance.reshape(b, t, c.height, c.width)
        if noise_standard_normal is not None:
            if (noise_standard_normal.shape != radiance.shape
                    or noise_standard_normal.device != radiance.device
                    or noise_standard_normal.dtype != radiance.dtype
                    or not torch.isfinite(noise_standard_normal).all()):
                raise ValueError('Noise must match output shape, device, dtype and be finite')
            # NETD converted using a blackbody radiance slope at the reference T.
            ref = temperature_degC.new_tensor(c.reference_degC)
            slope = (self.band_radiance(ref + .05) - self.band_radiance(ref - .05)) / .1
            radiance = radiance + noise_standard_normal * (c.netd_K * c.optics_transmission * slope)
        lo = c.optics_transmission * self.band_radiance(temperature_degC.new_tensor(c.calibration_low_degC)) + (1-c.optics_transmission) * background
        hi = c.optics_transmission * self.band_radiance(temperature_degC.new_tensor(c.calibration_high_degC)) + (1-c.optics_transmission) * background
        codes = ((radiance - lo) / (hi - lo)).clamp(0, 1) * (2 ** c.bits - 1)
        if quantization == 'hard':
            codes = codes.round()
        elif quantization == 'ste':
            codes = codes + (codes.round() - codes).detach()
        return {'radiance_W_m2_sr': radiance, 'raw_codes': codes}


def sample_read_noise(shape, *, seed, device='cpu', dtype=torch.float32):
    """Sample once for a complete acquisition; slice/reuse for prefix replay."""
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)
