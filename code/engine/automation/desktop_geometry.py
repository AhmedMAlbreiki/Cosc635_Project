"""Deterministic desktop sandbox designs, not research or CAD certification.

All lengths are mm. Plate dimensions affect only sandbox geometry and STEP,
with its rear at z=0 and front at the selected thickness. No evaluator data or replay is used.
Only export_step writes files, exclusively below a new owned directory.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import stat
import tempfile

import numpy as np

from automation import convex_step


SHAPES = ("healthy", "flat_pocket", "tented_convex")
# Inclusive slider bounds; footprint fit and shape-specific depths also apply.
PARAMETER_LIMITS = {
    "seed": (0, 2**32 - 1),
    "plate_width_mm": (10.0, 100.0),
    "plate_height_mm": (10.0, 100.0),
    "plate_thickness_mm": (1.0, 20.0),
    "center_x_mm": (4.0, 96.0),
    "center_y_mm": (4.0, 96.0),
    "size_mm": (0.5, 92.0),
    "aspect_ratio": (0.25, 4.0),
    "rotation_deg": (-180.0, 180.0),
    "sides": (3, 128),
    "irregularity": (0.0, 1.0),
    "rim_depth_mm": (0.0, 19.8),
    "apex_depth_mm": (0.0, 19.8),
}
_INTEGER_PARAMETERS = frozenset(("seed", "sides"))
_MIN_DEPTH_MM = 0.01
# This is an explicit serialization placeholder, never an acquisition timestamp.
_SERIALIZATION_STAMP = "2000-01-01T00:00:00Z"


def defaults() -> dict:
    """Return a fresh, JSON-safe parameter dictionary accepted by both APIs.

    size_mm is the geometric-mean ellipse diameter; its diameters are
    size_mm*sqrt(aspect_ratio) and size_mm/sqrt(aspect_ratio), before CCW
    rotation. irregularity varies angular spacing, not convexity or side count.
    center_x/y_mm locate the ellipse center and apex, not the polygon centroid.
    Flat pockets use apex_depth_mm throughout; healthy plates have no cavity.
    """
    return {
        "shape": "tented_convex", "seed": 0,
        "plate_width_mm": 50.0, "plate_height_mm": 50.0,
        "plate_thickness_mm": 3.0,
        "center_x_mm": 25.0, "center_y_mm": 25.0,
        "size_mm": 14.0, "aspect_ratio": 1.0, "rotation_deg": 0.0,
        "sides": 7, "irregularity": 0.5,
        "rim_depth_mm": 0.4, "apex_depth_mm": 1.5,
    }


def _parameters(params):
    if not isinstance(params, Mapping):
        raise ValueError("params must be a parameter mapping")
    values = defaults()
    unknown = set(params) - set(values)
    if unknown:
        raise ValueError(f"Unknown parameters: {', '.join(sorted(map(str, unknown)))}")
    values.update(params)
    if not isinstance(values["shape"], str) or values["shape"] not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    for name, (low, high) in PARAMETER_LIMITS.items():
        value = values[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number, not bool/string")
        try:
            number = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite and within [{low}, {high}]") from exc
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{name} must be within [{low}, {high}]")
        if name in _INTEGER_PARAMETERS:
            if not number.is_integer():
                raise ValueError(f"{name} must be an integer")
            values[name] = int(number)
        else:
            values[name] = number
    if values["shape"] == "healthy":
        values["rim_depth_mm"] = values["apex_depth_mm"] = 0.0
    else:
        apex, rim = values["apex_depth_mm"], values["rim_depth_mm"]
        if apex > values["plate_thickness_mm"] - 0.2 + 1e-12:
            raise ValueError("Maximum depth must leave at least 0.2 mm front-wall clearance")
        if apex < _MIN_DEPTH_MM:
            raise ValueError(f"apex_depth_mm must be at least {_MIN_DEPTH_MM} for a cavity")
        if values["shape"] == "flat_pocket":
            values["rim_depth_mm"] = apex
        else:
            if 0 < rim < _MIN_DEPTH_MM:
                raise ValueError(f"rim_depth_mm must be zero or at least {_MIN_DEPTH_MM}")
            if apex - rim < _MIN_DEPTH_MM - 1e-12:
                raise ValueError("tented_convex needs apex_depth_mm at least 0.01 above rim_depth_mm")
    return values


def _footprint(params):
    count = params["sides"]
    rng = np.random.Generator(np.random.PCG64(params["seed"]))
    step = 2 * np.pi / count
    # Ordered points on an ellipse are convex. Gaps stay below pi even for
    # triangles, so the ellipse center is strictly inside every footprint.
    angles = step * (np.arange(count) + rng.uniform(-0.2, 0.2, count) * params["irregularity"])
    aspect = math.sqrt(params["aspect_ratio"])
    xy = params["size_mm"] / 2 * np.column_stack((aspect * np.cos(angles), np.sin(angles) / aspect))
    angle = math.radians(params["rotation_deg"])
    c, s = math.cos(angle), math.sin(angle)
    xy = xy @ np.array([[c, s], [-s, c]])
    xy += [params["center_x_mm"], params["center_y_mm"]]
    if np.any(xy < 4.0) or np.any(xy > np.array([params["plate_width_mm"], params["plate_height_mm"]]) - 4.0):
        raise ValueError("Footprint must retain 4 mm side clearance; change center, size, aspect or rotation")
    return xy


def _build(params):
    parameters = _parameters(params)
    canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    digest = hashlib.sha256(canonical).hexdigest()
    arguments = {"specimen_id": "desktop-" + digest[:24], "created_utc": _SERIALIZATION_STAMP}
    dimensions = [parameters[name] for name in ("plate_width_mm", "plate_height_mm", "plate_thickness_mm")]
    arguments["plate_dimensions_mm"] = dimensions
    footprint = None
    if parameters["shape"] != "healthy":
        footprint = _footprint(parameters)
        arguments.update(apex_xy_mm=[parameters["center_x_mm"], parameters["center_y_mm"]],
                         apex_height_mm=parameters["apex_depth_mm"],
                         rim_height_mm=parameters["rim_depth_mm"])
    candidate = convex_step.build_convex_step(footprint, **arguments)
    spec = candidate.geometry_spec
    cavity = spec["cavity"]
    audit = dict(candidate.audit)
    audit.update({"purpose": "desktop_sandbox_design", "generator": "desktop_convex_v1",
                  "research_campaign": False, "evaluator_truth": False, "audit_replay": False,
                  "serialization_timestamp_is_synthetic": True, "parameters_sha256": digest})
    footprint_area = 0.0 if cavity is None else cavity["footprint_area_mm2"]
    cavity_volume = 0.0 if cavity is None else cavity["analytic_volume_mm3"]
    if cavity is None:
        clearance = None
    else:
        xy = np.asarray(cavity["footprint_xy_mm"])
        clearance = float(min(xy.min(), (np.array(dimensions[:2]) - xy).min()))
    metrics = {
        "plate_volume_mm3": math.prod(dimensions),
        "material_volume_mm3": spec["analytic_material_volume_mm3"],
        "cavity_volume_mm3": cavity_volume,
        "footprint_area_mm2": footprint_area,
        "surface_area_mm2": audit["material_shell"]["surface_area_mm2"],
        "minimum_remaining_thickness_mm": dimensions[2] if cavity is None else cavity["minimum_remaining_thickness_mm"],
        "minimum_side_clearance_mm": clearance,
        "maximum_depth_mm": parameters["apex_depth_mm"],
    }
    # Material faces include the open rear annulus and cavity walls/roof. Never
    # substitute cavity.faces: its volume-only base would visually seal the hole.
    preview = {"units": "mm", "vertices_mm": spec["vertices_mm"], "faces": spec["faces"],
               "plate_bounds_mm": spec["plate_bounds_mm"], "rear_z_mm": 0.0, "front_z_mm": dimensions[2],
               "recommended_view_direction": [0.0, 0.0, 1.0],
               "face_loop_convention": "outer_first_then_holes; material_outward_winding"}
    return candidate, {"parameters": parameters, "geometry_spec": spec, "audit": audit,
                       "preview": preview, "metrics": metrics}


def generate_geometry(params) -> dict:
    """Build and numerically audit a new sandbox design without any file I/O.

    Partial mappings overlay defaults; unknown or invalid parameters raise
    ValueError. The entire result (including writer bytes' SHA) is deterministic
    for identical parameters. Preview faces retain every hole loop and must be
    triangulated with holes by the renderer, never as an outer-loop-only fan.
    No STEP bytes, NumPy objects or filesystem paths occur in this result.
    """
    return _build(params)[1]


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _write_json_exclusive(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _output_root(output_dir):
    root = Path(output_dir).absolute()
    for component in (root, *root.parents):
        info = component.lstat()
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise ValueError("Output directory and its ancestors must not be symlinks or reparse points")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    return root


def export_step(params, output_dir) -> dict:
    """Export beneath an existing directory; never overwrite or clean up files.

    Returns the generate_geometry fields plus output_dir (the new absolute
    directory) and files. Each files entry has path, sha256 and size_bytes.
    STEP uses the existing exclusive writer; parameters, geometry_spec and audit
    use exclusive JSON creation. A failure raises and retains partial evidence.
    Directory names are unique, but STEP and JSON bytes are deterministic.
    Symlinks and Windows reparse points (including junctions) are rejected in
    the destination and its ancestors. No project output location is implicit.
    """
    root = _output_root(output_dir)
    candidate, result = _build(params)
    records = {key: _json_bytes(result[key]) for key in ("parameters", "geometry_spec", "audit")}
    owned = Path(tempfile.mkdtemp(prefix="desktop-geometry-", dir=root))
    step_path = owned / "specimen.step"
    convex_step.write_step_exclusive(step_path, candidate)
    paths = {"step": step_path}
    for name, data in records.items():
        path = owned / (name + ".json")
        _write_json_exclusive(path, data)
        paths[name] = path
    files = {}
    for name, path in paths.items():
        data = path.read_bytes()
        files[name] = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    result.update(output_dir=str(owned), files=files)
    return result
