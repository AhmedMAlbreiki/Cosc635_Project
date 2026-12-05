"""Small thermal-feature regressors; all depths are recession in millimetres.

``build_model(name, in_channels)(x)`` maps [B,C,H,W] to [B,1,H,W] in
[0,2] mm. Inputs are caller-prepared multitime features, not rendered images.
``model.forward_with_footprint(x)`` additionally returns raw footprint logits;
the auxiliary head does not gate or threshold the continuous depth prediction.

The U-Net is an original small implementation of the encoder/decoder idea in
Ronneberger et al. (2015), https://arxiv.org/abs/1505.04597, not copied third-party
architecture code or pretrained weights. Only unet_bn applies feature
normalization. No data loading, training, device selection, or random seeding
is performed by this module.
"""

import math
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MAX_DEPTH_MM = 2.0
FOOTPRINT_THRESHOLD_MM = 0.1
MODEL_NAMES = ("pixel", "cnn", "unet", "residual", "unet_bn", "residual_context")


def _check_image(value: Tensor, name: str, channels: int) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if value.ndim != 4 or value.shape[1] != channels:
        raise ValueError(f"{name} must have shape [B,{channels},H,W]")
    if any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have nonempty batch and spatial dimensions")


class _DepthModel(nn.Module):
    def __init__(self, in_channels: int, feature_channels: int) -> None:
        super().__init__()
        if isinstance(in_channels, bool) or not isinstance(in_channels, int):
            raise TypeError("in_channels must be a positive integer")
        if in_channels < 1:
            raise ValueError("in_channels must be a positive integer")
        self.in_channels = in_channels
        self.depth_head = nn.Conv2d(feature_channels, 1, 1)
        self.footprint_head = nn.Conv2d(feature_channels, 1, 1)

    def _features(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        _check_image(x, "input", self.in_channels)
        return MAX_DEPTH_MM * torch.sigmoid(self.depth_head(self._features(x)))

    def forward_with_footprint(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return (depth_mm, footprint_logits), each shaped [B,1,H,W]."""
        _check_image(x, "input", self.in_channels)
        features = self._features(x)
        depth = MAX_DEPTH_MM * torch.sigmoid(self.depth_head(features))
        return depth, self.footprint_head(features)


class PixelMLP(_DepthModel):
    """Shared per-pixel MLP implemented with 1x1 convolutions; no spatial mixing."""

    def __init__(self, in_channels: int) -> None:
        super().__init__(in_channels, 32)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 1), nn.ReLU(),
        )

    def _features(self, x: Tensor) -> Tensor:
        return self.layers(x)


class CompactCNN(_DepthModel):
    """Full-resolution local CNN with a 7x7 receptive field."""

    def __init__(self, in_channels: int) -> None:
        super().__init__(in_channels, 16)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
        )

    def _features(self, x: Tensor) -> Tensor:
        return self.layers(x)


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x + 0.1 * self.layers(x))


class ResidualCNN(_DepthModel):
    """Full-resolution 32-channel CNN with a 27x27 receptive field.

    Three dilated residual blocks use fixed 0.1 scaling and no normalization.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__(in_channels, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(_ResidualBlock(32, dilation)
                                      for dilation in (1, 2, 3)))

    def _features(self, x: Tensor) -> Tensor:
        return self.blocks(self.stem(x))


class ResidualContextCNN(ResidualCNN):
    """Full-resolution 32-channel CNN with five blocks and a 63x63 receptive field.

    Retains fixed 0.1 residual scaling without normalization or downsampling.
    This changes depth, context and capacity together, not receptive field alone.
    """

    def __init__(self, in_channels: int) -> None:
        _DepthModel.__init__(self, in_channels, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(_ResidualBlock(32, dilation)
                                      for dilation in (1, 2, 3, 4, 5)))


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(),
    )


class CompactUNet(_DepthModel):
    """Three levels (16/32/64 channels), with uncropped full-resolution skips."""

    def __init__(self, in_channels: int) -> None:
        super().__init__(in_channels, 16)
        self.encoder0 = _conv_block(in_channels, 16)
        self.encoder1 = _conv_block(16, 32)
        self.bottleneck = _conv_block(32, 64)
        self.pool = nn.MaxPool2d(2, ceil_mode=True)
        self.decoder1 = _conv_block(64 + 32, 32)
        self.decoder0 = _conv_block(32 + 16, 16)

    def _features(self, x: Tensor) -> Tensor:
        skip0 = self.encoder0(x)
        skip1 = self.encoder1(self.pool(skip0))
        x = self.bottleneck(self.pool(skip1))
        # Ceil pooling retains odd borders; resize to each exact skip grid.
        # No center crop, asymmetric padding, or fixed scale-factor rounding.
        # Accumulate interpolation gradients in FP32 under mixed precision.
        x = F.interpolate(x.float() if x.dtype in (torch.float16, torch.bfloat16) else x, size=skip1.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.decoder1(torch.cat((x, skip1), dim=1))
        x = F.interpolate(x.float() if x.dtype in (torch.float16, torch.bfloat16) else x, size=skip0.shape[-2:], mode="bilinear",
                          align_corners=False)
        return self.decoder0(torch.cat((x, skip0), dim=1))


def _conv_bn_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels), nn.ReLU(),
    )


class CompactUNetBN(CompactUNet):
    """Original U-Net topology with BatchNorm before each feature ReLU.

    Evaluation uses saved running statistics, not per-image normalization.
    """

    def __init__(self, in_channels: int) -> None:
        # Reuse the inherited forward path without constructing discarded blocks.
        _DepthModel.__init__(self, in_channels, 16)
        self.encoder0 = _conv_bn_block(in_channels, 16)
        self.encoder1 = _conv_bn_block(16, 32)
        self.bottleneck = _conv_bn_block(32, 64)
        self.pool = nn.MaxPool2d(2, ceil_mode=True)
        self.decoder1 = _conv_bn_block(64 + 32, 32)
        self.decoder0 = _conv_bn_block(32 + 16, 16)


def build_model(name: str, in_channels: int) -> _DepthModel:
    """Build pixel (aliases pixel_mlp, mlp), cnn, unet, residual, unet_bn,
    or residual_context.

    Typical multitime channel counts (including 64) use fewer than 1M
    parameters. Device/dtype conversion and reproducible seeds belong to callers.
    """
    constructors = {"pixel": PixelMLP, "pixel_mlp": PixelMLP, "mlp": PixelMLP,
                    "cnn": CompactCNN, "unet": CompactUNet, "residual": ResidualCNN,
                    "unet_bn": CompactUNetBN, "residual_context": ResidualContextCNN}
    if not isinstance(name, str) or name not in constructors:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return constructors[name](in_channels)


def _check_depth_pair(pred_depth: Tensor, target_depth: Tensor) -> None:
    for name, value in (("pred_depth", pred_depth), ("target_depth", target_depth)):
        _check_image(value, name, 1)
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must be finite")
        if ((value < 0) | (value > MAX_DEPTH_MM)).any().item():
            raise ValueError(f"{name} must be in [0,{MAX_DEPTH_MM}] mm")
    if pred_depth.shape != target_depth.shape:
        raise ValueError("depth shapes must match exactly; broadcasting is not allowed")
    if pred_depth.device != target_depth.device:
        raise ValueError("depth tensors must be on the same device")


def _loss_depths(pred_depth: Tensor, target_depth: Tensor) -> tuple[Tensor, Tensor]:
    _check_depth_pair(pred_depth, target_depth)
    # Accumulate at least in float32, retaining double for numerical checks.
    dtype = torch.promote_types(torch.float32,
                                torch.promote_types(pred_depth.dtype, target_depth.dtype))
    return pred_depth.to(dtype=dtype), target_depth.to(dtype=dtype)


def _per_sample_iou(pred_depth: Tensor, target_depth: Tensor) -> Tensor:
    intersection = torch.minimum(pred_depth, target_depth).sum(dim=(1, 2, 3))
    union = torch.maximum(pred_depth, target_depth).sum(dim=(1, 2, 3))
    nonempty = union > 0
    # Guard the denominator before division, avoiding NaN gradients at 0/0.
    denominator = torch.where(nonempty, union, torch.ones_like(union))
    return torch.where(nonempty, intersection / denominator, torch.ones_like(union))


def soft_volumetric_iou(pred_depth: Tensor, target_depth: Tensor,
                        *, reduction: str = "mean") -> Tensor:
    """Continuous min/max volume IoU on an equal-area, common-back-plane grid.

    Inputs are finite [B,1,H,W] recession fields in [0,2] mm, not depths to an
    arbitrary buried surface. Sum(min)/sum(max) is computed per specimen, then
    optionally averaged; it is not 2D footprint IoU or a pooled batch ratio.
    Both empty -> 1, exactly one empty -> 0. No epsilon biases tiny volumes.
    The both-empty branch has zero gradient. Use MAE/BCE to suppress healthy
    false positives, since IoU alone has zero gradient against an empty target.
    """
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be 'mean' or 'none'")
    pred_depth, target_depth = _loss_depths(pred_depth, target_depth)
    values = _per_sample_iou(pred_depth, target_depth)
    return values.mean() if reduction == "mean" else values


def _nonnegative_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative scalar")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return float(value)


def depth_loss(pred_depth: Tensor, target_depth: Tensor, *,
               mae_weight: float = 1.0, iou_weight: float = 1.0,
               footprint_logits: Tensor | None = None,
               footprint_weight: float = 0.0,
               footprint_threshold_mm: float = FOOTPRINT_THRESHOLD_MM) -> Tensor:
    """Scalar weighted MAE(mm) + (1 - mean volume IoU) + optional footprint BCE.

    MAE averages all pixels, including healthy regions; loss weights therefore
    mix a millimetre term and dimensionless terms. The optional BCE is enabled
    with footprint_logits AND footprint_weight > 0. Targets use the strict
    comparison target_depth > footprint_threshold_mm (default 0.1 mm).
    No target clamping, prediction thresholding, or implicit broadcasting occurs.
    """
    mae_weight = _nonnegative_scalar(mae_weight, "mae_weight")
    iou_weight = _nonnegative_scalar(iou_weight, "iou_weight")
    footprint_weight = _nonnegative_scalar(footprint_weight, "footprint_weight")
    threshold = _nonnegative_scalar(footprint_threshold_mm, "footprint_threshold_mm")
    if threshold > MAX_DEPTH_MM:
        raise ValueError("footprint_threshold_mm must not exceed 2 mm")
    if footprint_weight > 0 and footprint_logits is None:
        raise ValueError("footprint_logits are required when footprint_weight > 0")
    pred_depth, target_depth = _loss_depths(pred_depth, target_depth)
    loss = (mae_weight * (pred_depth - target_depth).abs().mean()
            + iou_weight * (1.0 - _per_sample_iou(pred_depth, target_depth).mean()))
    if footprint_logits is not None:
        _check_image(footprint_logits, "footprint_logits", 1)
        if footprint_logits.shape != target_depth.shape:
            raise ValueError("footprint_logits shape must match depth exactly")
        if footprint_logits.device != target_depth.device:
            raise ValueError("footprint_logits must be on the same device as depth")
        if not torch.isfinite(footprint_logits).all().item():
            raise ValueError("footprint_logits must be finite")
        if footprint_weight > 0:
            mask = (target_depth > threshold).to(dtype=pred_depth.dtype)
            loss = loss + footprint_weight * F.binary_cross_entropy_with_logits(
                footprint_logits.to(dtype=pred_depth.dtype), mask)
    return loss
