"""Fresh deterministic backside heightfields, with no file or archive access.

Lengths are mm; the rear is z=0 and intact front is z=3. A depth d removes
exactly [0,d] on each vertical ray. Arrays are ascending physical [Y,X].
Only NumPy and the standard library are used. Geometry labels and manifests
belong to dataset construction/evaluation, never to inference inputs.
"""

from __future__ import annotations

import hashlib
import json
from numbers import Integral, Real

import numpy as np


SCHEMA = "learning_heightfield_v1"
DEFAULT_NAMESPACE = "learning_fresh_20260929T211515Z_v1"
PLATE_MM = (50.0, 50.0, 3.0)
MAX_DEPTH_MM = 2.0
MIN_PEAK_DEPTH_MM = 0.3
MARGIN_MM = 4.0
FAMILY_GROUPS = {
    "healthy": ("healthy",),
    "flat": ("ellipse_flat", "rectangle", "convex_polygon_flat"),
    "faceted": ("convex_polygon_tented",),
    "smooth": ("smooth_bowl",),
    "composite": ("multi_defect", "scratch"),
    "shape_ood": ("ring", "crescent"),
}
OOD_FAMILIES = FAMILY_GROUPS["shape_ood"]
FAMILIES = tuple(f for group, members in FAMILY_GROUPS.items() if group != "shape_ood" for f in members)
ALL_FAMILIES = FAMILIES + OOD_FAMILIES
ID_FAMILIES = tuple(f for f in FAMILIES if f != "healthy")
_GROUP = {family: group for group, families in FAMILY_GROUPS.items() for family in families}
_KINDS = {
    "healthy": "healthy", "ellipse_flat": "ellipse", "rectangle": "rectangle",
    "convex_polygon_flat": "polygon", "convex_polygon_tented": "polygon",
    "smooth_bowl": "ellipse", "multi_defect": "union", "scratch": "scratch",
    "ring": "ring", "crescent": "crescent",
}


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _namespace(value):
    if not isinstance(value, str) or not value or len(value) > 256 or not value.isascii():
        raise ValueError("namespace must be 1..256 ASCII characters")
    if any(ord(c) < 33 or ord(c) > 126 for c in value):
        raise ValueError("namespace must not contain whitespace or control characters")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def _rng(seed, namespace, purpose):
    digest = bytes.fromhex(_digest([SCHEMA, namespace, seed, purpose]))
    entropy = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _array(value, name, shape=None):
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be masked")
    raw = np.asarray(value, dtype=object)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw.flat):
        raise ValueError(f"{name} must contain finite real numbers")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or (shape is not None and result.shape != shape):
        raise ValueError(f"invalid {name} shape or nonfinite entries")
    return result


def _scalar(value, name):
    result = _array(value, name, ())
    return float(result)


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _world(node, points):
    return np.asarray(points) @ _rotation(node["angle_rad"]).T + node["center_mm"]


def _polygon_planes(vertices):
    edges = np.roll(vertices, -1, axis=0) - vertices
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    return normals, np.sum(normals * vertices, axis=1)


def _bounds(node):
    kind = node["kind"]
    if kind == "healthy":
        return None
    if kind == "union":
        bounds = np.asarray([_bounds(p) for p in node["parts"]])
        return np.stack((bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)))
    if kind == "scratch":
        points = np.asarray(node["points_mm"])
        radius = node["radius_mm"]
        return np.stack((points.min(axis=0) - radius, points.max(axis=0) + radius))
    if kind == "polygon":
        points = _world(node, node["vertices_mm"])
        return np.stack((points.min(axis=0), points.max(axis=0)))
    rotation = _rotation(node["angle_rad"])
    if kind == "rectangle":
        extent = np.abs(rotation) @ np.asarray(node["half_size_mm"])
    else:
        extent = np.sqrt(rotation**2 @ np.asarray(node["radii_mm"])**2)
    return np.stack((np.asarray(node["center_mm"]) - extent,
                     np.asarray(node["center_mm"]) + extent))


def _translate(node, delta):
    if node["kind"] == "union":
        for part in node["parts"]:
            _translate(part, delta)
    elif node["kind"] == "scratch":
        node["points_mm"] = (np.asarray(node["points_mm"]) + delta).tolist()
    elif node["kind"] != "healthy":
        node["center_mm"] = (np.asarray(node["center_mm"]) + delta).tolist()


def _ellipse(rng, profile="flat"):
    a = float(rng.uniform(3.0, 10.0))
    return dict(kind="ellipse", center_mm=[0.0, 0.0],
                angle_rad=float(rng.uniform(-np.pi, np.pi)),
                radii_mm=[a, a * float(rng.uniform(0.45, 1.0))],
                depth_mm=float(rng.uniform(MIN_PEAK_DEPTH_MM, MAX_DEPTH_MM)), profile=profile)


def make_spec(seed, family, *, namespace=DEFAULT_NAMESPACE):
    """Return a JSON-safe fresh specification; no global RNG state is consumed.

    Namespace, seed and family jointly determine the construction. All healthy
    specifications in a namespace share one lineage despite different seeds.
    A smooth bowl has a parabolic depth, deepest at its center, zero at its rim.
    Ring/crescent are available explicitly but excluded from FAMILIES.
    """
    seed, namespace = _integer(seed, "seed"), _namespace(namespace)
    if not isinstance(family, str) or family not in ALL_FAMILIES:
        raise ValueError(f"family must be one of {ALL_FAMILIES}")
    rng = _rng(seed, namespace, family)
    if family == "healthy":
        geometry = dict(kind="healthy")
    elif family in ("ellipse_flat", "smooth_bowl", "ring", "crescent"):
        geometry = _ellipse(rng, "parabolic" if family == "smooth_bowl" else "flat")
        if family in OOD_FAMILIES:
            geometry["kind"] = family
            geometry.pop("profile")
            geometry["inner_ratio"] = float(rng.uniform(0.4, 0.75) if family == "ring"
                                            else rng.uniform(0.9, 1.1))
            if family == "crescent":
                geometry["offset_ratio"] = float(rng.uniform(0.35, 0.65))
    elif family == "rectangle":
        geometry = dict(kind="rectangle", center_mm=[0.0, 0.0],
                        angle_rad=float(rng.uniform(-np.pi, np.pi)),
                        half_size_mm=rng.uniform([3.0, 2.0], [9.0, 7.0]).tolist(),
                        depth_mm=float(rng.uniform(MIN_PEAK_DEPTH_MM, MAX_DEPTH_MM)))
    elif family in ("convex_polygon_flat", "convex_polygon_tented"):
        count = int(rng.integers(4, 10))
        angles = (np.arange(count) + rng.uniform(-0.15, 0.15, count)) * 2 * np.pi / count
        radii = rng.uniform([4.0, 3.0], [10.0, 8.0])
        vertices = np.column_stack((np.cos(angles), np.sin(angles))) * radii
        geometry = dict(kind="polygon", center_mm=[0.0, 0.0],
                        angle_rad=float(rng.uniform(-np.pi, np.pi)),
                        vertices_mm=vertices.tolist(), depth_mm=float(rng.uniform(MIN_PEAK_DEPTH_MM, MAX_DEPTH_MM)),
                        profile="tented" if family.endswith("tented") else "flat")
    elif family == "multi_defect":
        count = int(rng.integers(2, 5))
        angles = float(rng.uniform(-np.pi, np.pi)) + np.arange(count) * 2 * np.pi / count
        radius = float(rng.uniform(4.0, 7.0))
        parts = []
        for angle in angles:
            part = _ellipse(rng, "parabolic" if rng.random() < 0.5 else "flat")
            part["radii_mm"] = rng.uniform([1.5, 1.0], [3.0, 2.5]).tolist()
            part["center_mm"] = (radius * np.array([np.cos(angle), np.sin(angle)])).tolist()
            parts.append(part)
        geometry = dict(kind="union", parts=parts)
    else:
        count = int(rng.integers(2, 5))
        length = float(rng.uniform(5.0, 12.0))
        points = np.column_stack((np.linspace(-length, length, count), rng.uniform(-1.5, 1.5, count)))
        points = points @ _rotation(float(rng.uniform(-np.pi, np.pi))).T
        geometry = dict(kind="scratch", points_mm=points.tolist(),
                        radius_mm=float(rng.uniform(0.35, 1.25)),
                        depth_mm=float(rng.uniform(MIN_PEAK_DEPTH_MM, MAX_DEPTH_MM)))
    bounds = _bounds(geometry)
    if bounds is not None:
        delta = rng.uniform(MARGIN_MM - bounds[0], 50.0 - MARGIN_MM - bounds[1])
        _translate(geometry, delta)
    result = dict(schema=SCHEMA, namespace=namespace, seed=seed, family=family,
                  family_group=_GROUP[family], plate_mm=list(PLATE_MM), margin_mm=MARGIN_MM,
                  geometry=geometry)
    result["specimen_id"] = "shape-" + _digest(result)
    lineage_key = [SCHEMA, namespace, "healthy"] if family == "healthy" else [SCHEMA, namespace, seed, family]
    result["lineage_id"] = "lineage-" + _digest(lineage_key)
    validate_spec(result)
    return result


def _validate_node(node, level=0):
    if not isinstance(node, dict) or level > 1:
        raise ValueError("invalid geometry node or nested composite")
    kind = node.get("kind")
    if kind == "healthy":
        if level:
            raise ValueError("healthy cannot be a composite component")
        return 0.0
    if kind == "union":
        parts = node.get("parts")
        if not isinstance(parts, list) or not 2 <= len(parts) <= 16:
            raise ValueError("union requires 2..16 components")
        if any(not isinstance(p, dict) or p.get("kind") != "ellipse" for p in parts):
            raise ValueError("multi-defect components must be ellipses")
        return max(_validate_node(part, level + 1) for part in parts)
    if kind not in ("ellipse", "rectangle", "polygon", "scratch", "ring", "crescent"):
        raise ValueError("unsupported geometry kind")
    depth = _scalar(node["depth_mm"], "depth_mm")
    if not MIN_PEAK_DEPTH_MM <= depth <= MAX_DEPTH_MM:
        raise ValueError("defect peak depth must be in [0.3,2] mm")
    if kind == "scratch":
        points = _array(node["points_mm"], "points_mm")
        radius = _scalar(node["radius_mm"], "radius_mm")
        if (points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= 32
                or radius <= 0 or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 1e-10)):
            raise ValueError("invalid scratch path or radius")
        return depth
    _array(node["center_mm"], "center_mm", (2,))
    _scalar(node["angle_rad"], "angle_rad")
    if kind == "polygon":
        vertices = _array(node["vertices_mm"], "vertices_mm")
        if vertices.ndim != 2 or vertices.shape[1] != 2 or not 3 <= len(vertices) <= 128:
            raise ValueError("invalid polygon vertices")
        normals, offsets = _polygon_planes(vertices)
        if (np.any(offsets <= 1e-10) or np.any(np.linalg.norm(normals, axis=1) <= 1e-10)
                or np.any(vertices @ normals.T > offsets + 1e-10)):
            raise ValueError("polygon must be convex CCW with origin strictly inside")
        if node["profile"] not in ("flat", "tented"):
            raise ValueError("invalid polygon profile")
    elif kind == "rectangle":
        if np.any(_array(node["half_size_mm"], "half_size_mm", (2,)) <= 0):
            raise ValueError("rectangle half sizes must be positive")
    else:
        if np.any(_array(node["radii_mm"], "radii_mm", (2,)) <= 0):
            raise ValueError("ellipse radii must be positive")
        if kind == "ellipse" and node["profile"] not in ("flat", "parabolic"):
            raise ValueError("invalid ellipse profile")
        if kind in ("ring", "crescent"):
            inner = _scalar(node["inner_ratio"], "inner_ratio")
            if kind == "ring" and not 0 < inner < 1:
                raise ValueError("ring inner ratio must be in (0,1)")
            if kind == "crescent":
                offset = _scalar(node["offset_ratio"], "offset_ratio")
                if not (inner > 0 and offset > 0 and abs(1 - inner) < offset < 1 + inner):
                    raise ValueError("crescent ellipses must cross in two points")
    return depth


def validate_spec(value):
    """Validate physical bounds and construction; return numerical metadata.

    This is heightfield validation, not CAD or thermal certification. Continuous
    support bounds, not sampled pixels, establish the required edge clearance.
    """
    try:
        if not isinstance(value, dict) or value.get("schema") != SCHEMA:
            raise ValueError("unsupported heightfield schema")
        _namespace(value["namespace"])
        _integer(value["seed"], "seed")
        family = value["family"]
        if not isinstance(family, str) or family not in ALL_FAMILIES:
            raise ValueError("unknown family")
        if value["family_group"] != _GROUP[family]:
            raise ValueError("family group mismatch")
        if not np.array_equal(_array(value["plate_mm"], "plate_mm", (3,)), PLATE_MM):
            raise ValueError("plate must be 50 x 50 x 3 mm")
        margin = _scalar(value["margin_mm"], "margin_mm")
        if not MARGIN_MM <= margin < 25:
            raise ValueError("margin must be in [4,25) mm")
        node = value["geometry"]
        if not isinstance(node, dict) or node.get("kind") != _KINDS[family]:
            raise ValueError("family construction mismatch")
        maximum = _validate_node(node)
        expected_profile = {"ellipse_flat": "flat", "smooth_bowl": "parabolic",
                            "convex_polygon_flat": "flat", "convex_polygon_tented": "tented"}.get(family)
        if expected_profile is not None and node["profile"] != expected_profile:
            raise ValueError("family profile mismatch")
        bounds = _bounds(node)
        if bounds is not None and (np.any(bounds[0] < margin - 1e-10)
                                   or np.any(bounds[1] > 50 - margin + 1e-10)):
            raise ValueError("geometry crosses the plate margin")
        return dict(bounds_xy_mm=None if bounds is None else bounds.tolist(),
                    maximum_depth_mm=maximum, minimum_remaining_wall_mm=3.0 - maximum,
                    heightfield=True, cad_certified=False)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"malformed geometry specification: {exc}") from exc


def _evaluate(node, xy):
    kind = node["kind"]
    if kind == "healthy":
        return np.zeros(xy.shape[:-1], dtype=float)
    if kind == "union":
        return np.maximum.reduce([_evaluate(part, xy) for part in node["parts"]])
    if kind == "scratch":
        points = np.asarray(node["points_mm"])
        distance2 = np.full(xy.shape[:-1], np.inf)
        for a, b in zip(points[:-1], points[1:]):
            segment = b - a
            fraction = np.clip(np.sum((xy - a) * segment, axis=-1) / (segment @ segment), 0, 1)
            distance2 = np.minimum(distance2, np.sum((xy - a - fraction[..., None] * segment)**2, axis=-1))
        return node["depth_mm"] * np.maximum(0, 1 - distance2 / node["radius_mm"]**2)
    local = (xy - node["center_mm"]) @ _rotation(node["angle_rad"])
    if kind == "rectangle":
        return node["depth_mm"] * np.all(np.abs(local) <= node["half_size_mm"], axis=-1)
    if kind == "polygon":
        normals, offsets = _polygon_planes(np.asarray(node["vertices_mm"]))
        gauge = np.max((local @ normals.T) / offsets, axis=-1)
        value = (gauge <= 1) if node["profile"] == "flat" else np.clip(1 - gauge, 0, 1)
        return node["depth_mm"] * value
    scaled = local / node["radii_mm"]
    radius2 = np.sum(scaled**2, axis=-1)
    if kind == "ring":
        value = (radius2 <= 1) & (radius2 >= node["inner_ratio"]**2)
    elif kind == "crescent":
        cut2 = (scaled[..., 0] - node["offset_ratio"])**2 + scaled[..., 1]**2
        value = (radius2 <= 1) & (cut2 >= node["inner_ratio"]**2)
    elif node["profile"] == "parabolic":
        value = np.maximum(0, 1 - radius2)
    else:
        value = radius2 <= 1
    return node["depth_mm"] * value


def depth_at(value, xy_mm):
    """Pointwise physical depth at arbitrary finite (...,2) XY coordinates."""
    validate_spec(value)
    xy = _array(xy_mm, "xy_mm")
    if xy.ndim < 1 or xy.shape[-1] != 2 or np.any((xy < 0) | (xy > 50)):
        raise ValueError("xy_mm must have shape (...,2) within [0,50] mm")
    return _evaluate(value["geometry"], xy)


def centers(n):
    """Uniform physical cell centers over [0,50] mm, not boundary nodes."""
    n = _integer(n, "n")
    if n < 1:
        raise ValueError("n must be positive")
    return (np.arange(n, dtype=float) + 0.5) * (50.0 / n)


def render_depth(value, n=50):
    """Return float64 [n,n] point-sampled depths, NOT cell-average geometry.

    A narrow defect can legitimately be absent from a coarse rendering. Retain
    the analytic spec as truth and report discretization loss separately.
    """
    c = centers(n)
    x, y = np.meshgrid(c, c, indexing="xy")
    return depth_at(value, np.stack((x, y), axis=-1))


spec = make_spec
render = render_depth
