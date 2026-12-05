"""Thermal-feature-only voxel decoders and configurable reconstruction losses.

The baseline delegates unchanged to volumetric_models. The multiscale model
retains full-resolution XY features, projects independent Z slices, and adds
lightweight 3D refinement. Neither imposes a heightfield or rear-connected void.
Inputs are caller-prepared [B,C,Y,X] observations/known heating, never geometry;
outputs are raw void logits [B,1,Z,Y,X]. Targets enter the loss only.

This module selects no data, seeds, threads, devices, files or execution budget.
Greater representation capacity is not proof of identifiability or accuracy.
Model/loss choice and any thresholds must be fixed without consulting test data.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from automation import volumetric_models as _baseline


MODEL_KINDS = ("baseline", "multiscale")
LOSS_KINDS = ("baseline", "soft_iou")


class _Residual2d(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(4, outputs), nn.SiLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
        )
        self.skip = (nn.Identity() if inputs == outputs and stride == 1 else
                     nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False))
        self.activation = nn.SiLU()

    def forward(self, features: Tensor) -> Tensor:
        return self.activation(self.body(features) + self.skip(features))


class MultiscaleVolumetricCNN(nn.Module):
    """50/25/13 XY encoder with full-resolution decoder and independent Z.

    Default widths are 24/48/72; only four feature channels are lifted into 3D.
    Two depthwise 3D convolutions mix XYZ locally, with pointwise channel mixing.
    A separate full-resolution per-Z logit head bypasses the 3D refinement.
    Group normalization has no running statistics or cross-specimen dependence.
    All interpolation is XY-only, with exact skip sizes and align_corners=False.

    Arbitrary positive XY sizes support small software fixtures. The caller
    enforces its acquisition grid, channel meaning, voxel spacing and resource
    limits; the production contract is 18 channels and 16x50x50 output voxels.
    """

    def __init__(self, in_channels: int = 18, nz: int = 16) -> None:
        super().__init__()
        _baseline._positive_integer(in_channels, "in_channels")
        _baseline._positive_integer(nz, "nz")
        self.in_channels, self.nz = in_channels, nz
        self.stem = _Residual2d(in_channels, 24)
        self.down1 = _Residual2d(24, 48, stride=2)
        self.down2 = _Residual2d(48, 72, stride=2)
        self.up1 = nn.Conv2d(72, 48, 1)
        self.decode1 = _Residual2d(48, 48)
        self.up0 = nn.Conv2d(48, 24, 1)
        self.decode0 = _Residual2d(24, 24)
        self.slice_logits = nn.Conv2d(24, nz, 1)
        self.voxel_projection = nn.Conv2d(24, 4 * nz, 1)
        self.refinement = nn.Sequential(
            nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
            nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU(),
            nn.Conv3d(4, 4, 3, padding=1, groups=4, bias=False),
            nn.Conv3d(4, 4, 1, bias=False), nn.GroupNorm(2, 4), nn.SiLU(),
        )
        self.voxel_head = nn.Conv3d(4, 1, 1)

    def forward(self, features: Tensor) -> Tensor:
        _baseline._floating(features, "features")
        if (features.ndim != 4 or features.shape[1] != self.in_channels
                or any(n == 0 for n in features.shape)):
            raise ValueError(f"features must have nonempty shape [B,{self.in_channels},Y,X]")
        full = self.stem(features)
        half = self.down1(full)
        coarse = self.down2(half)
        decoded_half = self.decode1(half + F.interpolate(
            self.up1(coarse), size=half.shape[-2:], mode="bilinear", align_corners=False))
        decoded = self.decode0(full + F.interpolate(
            self.up0(decoded_half), size=full.shape[-2:], mode="bilinear", align_corners=False))
        volume = self.voxel_projection(decoded).reshape(
            features.shape[0], 4, self.nz, *features.shape[-2:])
        return (self.slice_logits(decoded).unsqueeze(1)
                + self.voxel_head(volume + self.refinement(volume)))


def build_accuracy_model(kind: str = "baseline", in_channels: int = 18,
                         nz: int = 16) -> nn.Module:
    """Build an untrained decoder; baseline constructor/state keys stay exact."""
    if kind == "baseline":
        return _baseline.build_model(in_channels=in_channels, nz=nz)
    if kind == "multiscale":
        return MultiscaleVolumetricCNN(in_channels=in_channels, nz=nz)
    raise ValueError(f"Unknown model kind; require one of {MODEL_KINDS}")


def reconstruction_loss(logits: Tensor, target: Tensor,
                        kind: str = "baseline") -> Tensor:
    """Mean specimen loss, with binary targets matching logits exactly.

    baseline: the original positive-weighted BCE + smoothed soft Dice, unchanged.
    soft_iou: the same per-specimen BCE weighting (negative/positive count,
    clipped to [1,20], weight 1 for healthy) + 1 minus smoothed soft IoU.
    Intersection and union each use one-voxel additive smoothing. For empty
    targets the overlap term is instead mean predicted void probability, so
    healthy false positives have a non-saturating linear probability penalty.

    Specimens are averaged equally, not pooled into one batch-wide intersection.
    Half precision accumulates in float32; float64 stays float64. soft_iou
    detaches labels entirely; gradients flow to logits only. This differentiable
    surrogate does not replace the unchanged thresholded XYZ evaluation metric.
    """
    if kind == "baseline":
        return _baseline.voxel_loss(logits, target)
    if kind != "soft_iou":
        raise ValueError(f"Unknown loss kind; require one of {LOSS_KINDS}")
    # Reuse the frozen loss's exact finite/binary/shape/device input boundary.
    _baseline._pair(logits, target)
    dtype = torch.promote_types(torch.float32, torch.promote_types(logits.dtype, target.dtype))
    values, labels = logits.to(dtype=dtype), target.detach().to(dtype=dtype)
    dims = (1, 2, 3, 4)
    positive = labels.sum(dim=dims)
    count = labels[0].numel()
    weight = ((count - positive) / positive.clamp_min(1)).clamp(
        1, _baseline.MAX_POSITIVE_WEIGHT)
    weight = torch.where(positive > 0, weight, torch.ones_like(weight))
    bce = F.binary_cross_entropy_with_logits(
        values, labels, pos_weight=weight[:, None, None, None, None],
        reduction="none").mean(dim=dims)
    probability = torch.sigmoid(values)
    predicted = probability.sum(dim=dims)
    intersection = (probability * labels).sum(dim=dims)
    union = predicted + positive - intersection
    overlap_loss = 1 - (intersection + 1.) / (union + 1.)
    overlap_loss = torch.where(positive > 0, overlap_loss, predicted / count)
    return (bce + overlap_loss).mean()
