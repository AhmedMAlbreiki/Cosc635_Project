"""Small thermal-to-voxel networks and equal-volume binary occupancy metrics.

Model inputs are caller-prepared [B,C,Y,X] thermal features only. Outputs are
[B,1,Z,Y,X] logits, with 1 denoting defect/void occupancy. Z slices have separate
learned projections: no heightfield, extrusion, surface-connectivity or
single-interval constraint is imposed. This expressiveness does not establish
that arbitrary buried geometry is identifiable from thermal observations.

No data, geometry files, checkpoints, seeds, threads or devices are selected
here. Callers own physical axis orientation, voxel spacing and execution gates.
"""

import math
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MAX_POSITIVE_WEIGHT = 20.0
DICE_SMOOTH = 1.0


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _floating(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


def _volume_shape(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.ndim != 5 or value.shape[1] != 1 or any(n == 0 for n in value.shape):
        raise ValueError(f"{name} must have nonempty shape [B,1,Z,Y,X]")


def _pair(prediction: Tensor, target: Tensor) -> None:
    _volume_shape(prediction, "prediction")
    _floating(prediction, "prediction")
    _volume_shape(target, "target")
    if target.is_complex():
        raise TypeError("target must be a real or boolean binary tensor")
    if prediction.shape != target.shape:
        raise ValueError("Voxel shapes must match exactly; broadcasting is not allowed")
    if prediction.device != target.device:
        raise ValueError("Voxel tensors must be on the same device")
    if not bool(torch.isfinite(target).all()):
        raise ValueError("target must be finite")
    if not bool(((target == 0) | (target == 1)).all()):
        raise ValueError("target must contain binary occupancy 0 or 1")


class VolumetricCNN(nn.Module):
    """Compact 2D encoder / independent-Z projection / 3D refinement network.

    Two stride-2 convolutions retain odd borders via padding. Refinement is on
    the coarse XY grid; trilinear interpolation returns the exact input Y/X
    shape without changing the requested Z count. No batch normalization means
    single specimens and 1x1 spatial fixtures are also supported. The default
    configuration has 21,593 parameters. Thread/device policy belongs to callers.
    """

    def __init__(self, in_channels: int = 16, nz: int = 16) -> None:
        super().__init__()
        _positive_integer(in_channels, "in_channels")
        _positive_integer(nz, "nz")
        self.in_channels, self.nz = in_channels, nz
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.projection = nn.Conv2d(32, 8 * nz, 1)
        self.refinement = nn.Sequential(
            nn.Conv3d(8, 8, 3, padding=1), nn.ReLU(),
            nn.Conv3d(8, 8, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Conv3d(8, 1, 1)

    def forward(self, features: Tensor) -> Tensor:
        _floating(features, "features")
        if (features.ndim != 4 or features.shape[1] != self.in_channels
                or any(n == 0 for n in features.shape)):
            raise ValueError(f"features must have nonempty shape [B,{self.in_channels},Y,X]")
        latent = self.projection(self.encoder(features))
        volume = latent.reshape(features.shape[0], 8, self.nz, *latent.shape[-2:])
        logits = self.head(self.refinement(volume))
        return F.interpolate(logits, size=(self.nz, *features.shape[-2:]),
                             mode="trilinear", align_corners=False)


def build_model(in_channels: int = 16, nz: int = 16) -> VolumetricCNN:
    """Build an untrained voxel-logit model; no target/geometry input argument."""
    return VolumetricCNN(in_channels=in_channels, nz=nz)


def occupancy_probability(logits: Tensor) -> Tensor:
    """Finite [B,1,Z,Y,X] logits -> sigmoid defect/void probabilities."""
    _volume_shape(logits, "logits")
    _floating(logits, "logits")
    return torch.sigmoid(logits)


def voxel_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Mean specimen loss: positive-weighted BCE plus 1 minus soft Dice.

    Targets are binary, with exactly matching [B,1,Z,Y,X] shape and device.
    Per-specimen positive weight is negative_count/positive_count clipped to
    [1,20]; healthy specimens use 1. BCE averages all voxels, so healthy false
    positives still receive a gradient. Dice uses additive smoothing of one
    voxel in numerator and denominator, including the both-empty limit.
    Half-precision inputs accumulate at least in float32; doubles stay double.
    Class counts are labels, not a differentiable weighting path.
    """
    _pair(logits, target)
    dtype = torch.promote_types(torch.float32, torch.promote_types(logits.dtype, target.dtype))
    values, labels = logits.to(dtype=dtype), target.to(dtype=dtype)
    dims = (1, 2, 3, 4)
    positive = labels.detach().sum(dim=dims)
    count = labels[0].numel()
    weight = ((count - positive) / positive.clamp_min(1)).clamp(1, MAX_POSITIVE_WEIGHT)
    weight = torch.where(positive > 0, weight, torch.ones_like(weight))
    bce = F.binary_cross_entropy_with_logits(
        values, labels, pos_weight=weight[:, None, None, None, None], reduction="none").mean(dim=dims)
    probabilities = torch.sigmoid(values)
    overlap = (probabilities * labels).sum(dim=dims)
    dice = (2 * overlap + DICE_SMOOTH) / (
        probabilities.sum(dim=dims) + labels.sum(dim=dims) + DICE_SMOOTH)
    return (bce + 1 - dice).mean()


def _binary_pair(probabilities: Tensor, targets: Tensor, threshold: float,
                 reduction: str) -> tuple[Tensor, Tensor, torch.dtype]:
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be 'mean' or 'none'")
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be a finite scalar in [0,1]")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite scalar in [0,1]")
    _pair(probabilities, targets)
    if not bool(((probabilities >= 0) & (probabilities <= 1)).all()):
        raise ValueError("probabilities must be in [0,1]")
    dtype = torch.float64 if probabilities.dtype == torch.float64 else torch.float32
    return probabilities >= threshold, targets.bool(), dtype


def voxel_iou(probabilities: Tensor, targets: Tensor, threshold: float = .5,
              reduction: str = "mean") -> Tensor:
    """Binary equal-volume 3D voxel IoU, per specimen then optionally averaged.

    Prediction uses probability >= threshold; targets must already be binary.
    Both empty -> 1; exactly one empty -> 0. No epsilon, depth min/max, extrusion
    or batch pooling is used. This thresholded metric is not a training loss,
    continuous CAD overlap, or an unequal-voxel-volume metric.
    """
    predicted, truth, dtype = _binary_pair(probabilities, targets, threshold, reduction)
    dims = (1, 2, 3, 4)
    intersection = (predicted & truth).sum(dim=dims).to(dtype=dtype)
    union = (predicted | truth).sum(dim=dims).to(dtype=dtype)
    values = torch.where(union > 0, intersection / union.clamp_min(1), torch.ones_like(union))
    return values.mean() if reduction == "mean" else values


def voxel_false_positive_fraction(probabilities: Tensor, targets: Tensor,
                                  threshold: float = .5, reduction: str = "mean") -> Tensor:
    """False-positive voxels / all voxels, separately from IoU (not FP/negative).

    For an all-healthy target this is the predicted defect volume fraction;
    unlike empty-target IoU it distinguishes one false voxel from many. Multiply
    by specimen volume only when physical voxel volumes are equal and known.
    """
    predicted, truth, dtype = _binary_pair(probabilities, targets, threshold, reduction)
    values = (predicted & ~truth).to(dtype=dtype).mean(dim=(1, 2, 3, 4))
    return values.mean() if reduction == "mean" else values
