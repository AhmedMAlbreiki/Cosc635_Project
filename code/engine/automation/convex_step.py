"""Offline AP214 planar-BRep candidates, not CAD/import certification.

No inverse, thermal, CAD, or kernel dependency. Inputs describe an independent
nonblind development specimen. build_convex_step is in-memory; only the explicit
write_step_exclusive function writes a file. All lengths are millimetres.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from numbers import Real
import os
from pathlib import Path
import re

import numpy as np


LENGTH_TOL_MM = 1e-9
VOLUME_TOL_MM3 = 1e-7


def _array(value, shape=None):
    raw = np.asarray(value, dtype=object)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw.flat):
        raise ValueError("Expected finite numeric values, not bool/string")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or (shape is not None and result.shape != shape):
        raise ValueError("Invalid numeric shape or nonfinite value")
    return result


def _scalar(value):
    return float(_array(value, ()))


@dataclass(frozen=True)
class StepRef:
    index: int

    def __post_init__(self):
        if type(self.index) is not int or self.index < 1:
            raise ValueError("STEP reference must be a positive integer")


@dataclass(frozen=True)
class StepEnum:
    name: str


@dataclass(frozen=True)
class StepTyped:
    name: str
    value: float


class Special(Enum):
    OMITTED = "$"
    DERIVED = "*"


def _ref(*kinds):
    return ("ref", kinds)


def _seq(item, minimum=1, maximum=None):
    return ("seq", item, minimum, maximum)


# Deliberately restricted attribute signatures, not a full EXPRESS validator.
_SIGNATURES = {
    "APPLICATION_CONTEXT": (str,),
    "APPLICATION_PROTOCOL_DEFINITION": (str, str, int, _ref("APPLICATION_CONTEXT")),
    "PRODUCT_CONTEXT": (str, _ref("APPLICATION_CONTEXT"), str),
    "PRODUCT": (str, str, str, _seq(_ref("PRODUCT_CONTEXT"))),
    "PRODUCT_DEFINITION_FORMATION": (str, str, _ref("PRODUCT")),
    "PRODUCT_DEFINITION_CONTEXT": (str, _ref("APPLICATION_CONTEXT"), str),
    "PRODUCT_DEFINITION": (str, str, _ref("PRODUCT_DEFINITION_FORMATION"),
                           _ref("PRODUCT_DEFINITION_CONTEXT")),
    "PRODUCT_DEFINITION_SHAPE": (str, str, _ref("PRODUCT_DEFINITION")),
    "PRODUCT_RELATED_PRODUCT_CATEGORY": (str, Special.OMITTED, _seq(_ref("PRODUCT"))),
    "SHAPE_DEFINITION_REPRESENTATION": (_ref("PRODUCT_DEFINITION_SHAPE"),
                                        _ref("ADVANCED_BREP_SHAPE_REPRESENTATION")),
    "CARTESIAN_POINT": (str, _seq(float, 3, 3)),
    "DIRECTION": (str, _seq(float, 3, 3)),
    "VECTOR": (str, _ref("DIRECTION"), float),
    "AXIS2_PLACEMENT_3D": (str, _ref("CARTESIAN_POINT"), _ref("DIRECTION"), _ref("DIRECTION")),
    "PLANE": (str, _ref("AXIS2_PLACEMENT_3D")),
    "LINE": (str, _ref("CARTESIAN_POINT"), _ref("VECTOR")),
    "VERTEX_POINT": (str, _ref("CARTESIAN_POINT")),
    "EDGE_CURVE": (str, _ref("VERTEX_POINT"), _ref("VERTEX_POINT"), _ref("LINE"), bool),
    "ORIENTED_EDGE": (str, Special.DERIVED, Special.DERIVED, _ref("EDGE_CURVE"), bool),
    "EDGE_LOOP": (str, _seq(_ref("ORIENTED_EDGE"), 3)),
    "FACE_OUTER_BOUND": (str, _ref("EDGE_LOOP"), bool),
    "FACE_BOUND": (str, _ref("EDGE_LOOP"), bool),
    "ADVANCED_FACE": (str, _seq(_ref("FACE_OUTER_BOUND", "FACE_BOUND")), _ref("PLANE"), bool),
    "CLOSED_SHELL": (str, _seq(_ref("ADVANCED_FACE"), 4)),
    "MANIFOLD_SOLID_BREP": (str, _ref("CLOSED_SHELL")),
    "ADVANCED_BREP_SHAPE_REPRESENTATION": (str, _seq(_ref("MANIFOLD_SOLID_BREP")),
                                            _ref("GEOMETRIC_REPRESENTATION_CONTEXT")),
    "LENGTH_UNIT": (), "PLANE_ANGLE_UNIT": (), "SOLID_ANGLE_UNIT": (),
    "NAMED_UNIT": (Special.DERIVED,),
    "SI_UNIT": (("optional", ("enum", ("MILLI",))),
                ("enum", ("METRE", "RADIAN", "STERADIAN"))),
    "UNCERTAINTY_MEASURE_WITH_UNIT": (("typed", "LENGTH_MEASURE"), _ref("LENGTH_UNIT"), str, str),
    "GEOMETRIC_REPRESENTATION_CONTEXT": (int,),
    "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT": (_seq(_ref("UNCERTAINTY_MEASURE_WITH_UNIT")),),
    "GLOBAL_UNIT_ASSIGNED_CONTEXT": (_seq(_ref("LENGTH_UNIT", "PLANE_ANGLE_UNIT", "SOLID_ANGLE_UNIT"), 3, 3),),
    "REPRESENTATION_CONTEXT": (str, str),
}
_COMPLEX_KINDS = (
    frozenset(("LENGTH_UNIT", "NAMED_UNIT", "SI_UNIT")),
    frozenset(("PLANE_ANGLE_UNIT", "NAMED_UNIT", "SI_UNIT")),
    frozenset(("SOLID_ANGLE_UNIT", "NAMED_UNIT", "SI_UNIT")),
    frozenset(("GEOMETRIC_REPRESENTATION_CONTEXT", "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT",
               "GLOBAL_UNIT_ASSIGNED_CONTEXT", "REPRESENTATION_CONTEXT")),
)
_PARTIAL_ONLY = frozenset().union(*_COMPLEX_KINDS)


def _text(value):
    if not isinstance(value, str) or any(ord(c) < 32 or ord(c) > 126 or c == "\\" for c in value):
        raise ValueError("STEP text must be printable ASCII without backslashes")
    return "'" + value.replace("'", "''") + "'"


def _token(value):
    if isinstance(value, StepRef):
        return f"#{value.index}"
    if isinstance(value, StepEnum):
        return f".{value.name}."
    if isinstance(value, StepTyped):
        return f"{value.name}({_token(float(value.value))})"
    if isinstance(value, Special):
        return value.value
    if type(value) is bool:
        return ".T." if value else ".F."
    if isinstance(value, str):
        return _text(value)
    if type(value) is int:
        return str(value)
    if isinstance(value, Real):
        number = _scalar(value)
        mantissa, separator, exponent = format(number, ".17g").upper().partition("E")
        if "." not in mantissa:
            mantissa += "."
        return mantissa + (separator + exponent if separator else "")
    if isinstance(value, tuple):
        return "(" + ",".join(_token(v) for v in value) + ")"
    raise ValueError("Unsupported STEP value")


class EntityBuilder:
    """Typed, restricted entity graph with forward-reference validation."""

    def __init__(self):
        self._records = []

    def _check(self, value, expected, resolve):
        if isinstance(expected, Special):
            valid = value is expected
        elif expected is str:
            _text(value)
            valid = True
        elif expected is float:
            _scalar(value)
            valid = True
        elif expected in (int, bool):
            valid = type(value) is expected
        elif expected[0] == "ref":
            valid = isinstance(value, StepRef)
            if valid and resolve:
                valid = value.index <= len(self._records)
                if valid:
                    kinds = {kind for kind, _ in self._records[value.index - 1]}
                    valid = bool(kinds.intersection(expected[1]))
        elif expected[0] == "seq":
            valid = (isinstance(value, tuple) and len(value) >= expected[2]
                     and (expected[3] is None or len(value) <= expected[3]))
            if valid:
                for item in value:
                    self._check(item, expected[1], resolve)
        elif expected[0] == "optional":
            if value is Special.OMITTED:
                return
            self._check(value, expected[1], resolve)
            return
        elif expected[0] == "enum":
            valid = isinstance(value, StepEnum) and value.name in expected[1]
        elif expected[0] == "typed":
            valid = isinstance(value, StepTyped) and value.name == expected[1]
            if valid:
                _scalar(value.value)
        else:
            valid = False
        if not valid:
            raise ValueError(f"Invalid STEP attribute/reference for {expected!r}")

    def _append(self, components):
        for kind, attributes in components:
            if kind not in _SIGNATURES or len(attributes) != len(_SIGNATURES[kind]):
                raise ValueError("Unknown entity or wrong STEP attribute count")
            for value, expected in zip(attributes, _SIGNATURES[kind]):
                self._check(value, expected, False)
        self._records.append(components)
        return StepRef(len(self._records))

    def add(self, kind, *attributes):
        if kind in _PARTIAL_ONLY:
            raise ValueError("This entity requires a complex instance")
        return self._append(((kind, tuple(attributes)),))

    def add_complex(self, *components):
        parts = tuple(sorted((kind, tuple(attributes)) for kind, attributes in components))
        kinds = frozenset(kind for kind, _ in parts)
        if len(kinds) != len(parts) or kinds not in _COMPLEX_KINDS:
            raise ValueError("Unsupported complex STEP instance")
        return self._append(parts)

    def validate(self):
        for components in self._records:
            for kind, attributes in components:
                for value, expected in zip(attributes, _SIGNATURES[kind]):
                    self._check(value, expected, True)
        return len(self._records)

    def data_bytes(self):
        self.validate()
        lines = []
        for index, components in enumerate(self._records, 1):
            parts = [kind + "(" + ",".join(_token(a) for a in args) + ")" for kind, args in components]
            body = parts[0] if len(parts) == 1 else "(" + " ".join(parts) + ")"
            lines.append(f"#{index}={body};")
        return ("\n".join(lines) + "\n").encode("ascii")


@dataclass(frozen=True)
class Face:
    name: str
    loops: tuple[tuple[int, ...], ...]


def _area_vector(points):
    shifted = points - points[0]
    return np.sum(np.cross(shifted, np.roll(shifted, -1, axis=0)), axis=0) / 2


def _convex_loop(points, normal, length_tolerance_mm=LENGTH_TOL_MM):
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= length_tolerance_mm):
        raise ValueError("Zero-length edge")
    for i, (point, edge, length) in enumerate(zip(points, edges, lengths)):
        distances = np.cross(edge / length, points - point) @ normal
        others = [j for j in range(len(points)) if j not in (i, (i + 1) % len(points))]
        if np.any(distances[others] <= length_tolerance_mm):
            raise ValueError("Loop must be simple and strictly convex with consistent winding")


def _connected(graph):
    if not graph:
        return False
    reached, pending = set(), [next(iter(graph))]
    while pending:
        current = pending.pop()
        if current not in reached:
            reached.add(current)
            pending.extend(graph[current])
    return len(reached) == len(graph)


def audit_shell(vertices_mm, faces, *, expected_volume_mm3=None,
                length_tolerance_mm=LENGTH_TOL_MM, volume_tolerance_mm3=VOLUME_TOL_MM3):
    """Audit our planar convex-loop shells (at most one hole per face).

    Checks topology/planarity/volume, not arbitrary face-face intersections or a
    CAD round trip. Construction-specific separation is checked by the caller.
    """
    vertices = _array(vertices_mm)
    length_tolerance_mm, volume_tolerance_mm3 = _scalar(length_tolerance_mm), _scalar(volume_tolerance_mm3)
    if length_tolerance_mm <= 0 or volume_tolerance_mm3 <= 0:
        raise ValueError("Positive explicit shell-audit tolerances required")
    faces = tuple(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or len(faces) < 4:
        raise ValueError("Insufficient shell geometry")
    for i, point in enumerate(vertices):
        if np.any(np.linalg.norm(vertices[:i] - point, axis=1) <= length_tolerance_mm):
            raise ValueError("Coincident vertices must share identity")
    uses, links, graph, used = defaultdict(list), defaultdict(lambda: defaultdict(list)), {}, set()
    volume, area, planarity = 0., 0., 0.
    origin = vertices.mean(axis=0)
    for fi, face in enumerate(faces):
        if not isinstance(face, Face) or not 1 <= len(face.loops) <= 2:
            raise ValueError("Expected face with outer loop and optional inner loop")
        graph[fi] = set()
        for loop in face.loops:
            if (len(loop) < 3 or len(set(loop)) != len(loop)
                    or any(type(v) is not int or not 0 <= v < len(vertices) for v in loop)):
                raise ValueError("Invalid face vertex references")
        outer = vertices[list(face.loops[0])]
        av = _area_vector(outer)
        if np.linalg.norm(av) <= length_tolerance_mm ** 2:
            raise ValueError("Degenerate face")
        normal = av / np.linalg.norm(av)
        face_area = 0.
        for li, loop in enumerate(face.loops):
            points = vertices[list(loop)]
            deviation = float(np.max(np.abs((points - outer[0]) @ normal)))
            planarity = max(planarity, deviation)
            if deviation > length_tolerance_mm:
                raise ValueError("Nonplanar face")
            _convex_loop(points, normal if li == 0 else -normal, length_tolerance_mm)
            signed_area = float(_area_vector(points) @ normal)
            if (li == 0 and signed_area <= 0) or (li > 0 and signed_area >= 0):
                raise ValueError("Wrong hole orientation")
            if li:
                for a, b in zip(outer, np.roll(outer, -1, axis=0)):
                    distance = np.cross((b - a) / np.linalg.norm(b - a), points - a) @ normal
                    if np.any(distance <= length_tolerance_mm):
                        raise ValueError("Hole must lie strictly inside outer loop")
            face_area += signed_area
            q = points - origin
            for i in range(1, len(q) - 1):
                volume += float(q[0] @ np.cross(q[i], q[i + 1])) / 6
            for i, start in enumerate(loop):
                end, previous = loop[(i + 1) % len(loop)], loop[i - 1]
                uses[tuple(sorted((start, end)))].append((fi, start, end))
                links[start][previous].append(end)
                links[start][end].append(previous)
            used.update(loop)
        if face_area <= length_tolerance_mm ** 2:
            raise ValueError("Nonpositive face area")
        area += face_area
    if used != set(range(len(vertices))):
        raise ValueError("Unused shell vertices")
    for entries in uses.values():
        if len(entries) != 2 or entries[0][1:] != entries[1][1:][::-1] or entries[0][0] == entries[1][0]:
            raise ValueError("Each edge must have exactly two opposite face uses")
        a, b = entries[0][0], entries[1][0]
        graph[a].add(b)
        graph[b].add(a)
    if not _connected(graph):
        raise ValueError("Shell is disconnected")
    for link in links.values():
        if any(len(neighbors) != 2 for neighbors in link.values()) or not _connected(link):
            raise ValueError("Nonmanifold vertex link")
    euler = len(vertices) - len(uses) + sum(2 - len(face.loops) for face in faces)
    if euler != 2 or volume <= 0:
        raise ValueError("Expected outward oriented genus-zero shell")
    error = None
    if expected_volume_mm3 is not None:
        expected = _scalar(expected_volume_mm3)
        error = volume - expected
        if expected <= 0 or abs(error) > volume_tolerance_mm3:
            raise ValueError("Signed shell volume disagrees with independent analytic volume")
    return {"vertex_count": len(vertices), "edge_count": len(uses), "face_count": len(faces),
            "connected_components": 1, "closed_orientable_manifold": True,
            "opposite_edge_uses": True, "manifold_vertex_links": True,
            "euler_characteristic_with_face_holes": euler, "signed_volume_mm3": volume,
            "surface_area_mm2": area, "max_planarity_error_mm": planarity,
            "volume_error_mm3": error, "length_tolerance_mm": length_tolerance_mm,
            "volume_tolerance_mm3": volume_tolerance_mm3}


@dataclass(frozen=True)
class StepCandidate:
    geometry_spec: dict
    step_bytes: bytes
    audit: dict


def _submesh(vertices, faces):
    indices = sorted({v for face in faces for loop in face.loops for v in loop})
    mapping = {old: new for new, old in enumerate(indices)}
    return ([vertices[i] for i in indices],
            tuple(Face(f.name, tuple(tuple(mapping[v] for v in loop) for loop in f.loops)) for f in faces))


def _reverse(face):
    return Face(face.name, tuple(tuple(reversed(loop)) for loop in face.loops))


def _describe_faces(vertices, faces):
    points = np.asarray(vertices)
    result = []
    for face in faces:
        outer = points[list(face.loops[0])]
        normal = _area_vector(outer)
        normal /= np.linalg.norm(normal)
        area = sum(float(_area_vector(points[list(loop)]) @ normal) for loop in face.loops)
        result.append({"name": face.name, "loops": [list(loop) for loop in face.loops],
                       "normal": normal.tolist(), "plane_offset_mm": float(normal @ outer[0]),
                       "area_mm2": area})
    return result


def _make_geometry(footprint, apex_xy, apex_height, rim_height, gradient, dimensions):
    width, height, thickness = dimensions
    vertices = [(0., 0., 0.), (width, 0., 0.), (width, height, 0.), (0., height, 0.),
                (0., 0., thickness), (width, 0., thickness), (width, height, thickness), (0., height, thickness)]
    faces = [Face("front", ((4, 5, 6, 7),)), Face("side_y0", ((0, 1, 5, 4),)),
             Face(f"side_x{width:g}", ((1, 2, 6, 5),)), Face(f"side_y{height:g}", ((2, 3, 7, 6),)),
             Face("side_x0", ((3, 0, 4, 7),))]
    if footprint is None:
        if any(v is not None for v in (apex_xy, apex_height, rim_height)) or np.any(_array(gradient, (2,)) != 0):
            raise ValueError("Healthy control cannot have cavity parameters")
        faces.append(Face("rear", ((3, 2, 1, 0),)))
        return vertices, faces, {"cavity": None}, 0., None
    xy = _array(footprint)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= 128:
        raise ValueError("Footprint needs 3..128 CCW vertices")
    if np.any(xy < 4) or np.any(xy > np.array([width, height]) - 4):
        raise ValueError("Footprint must retain at least 4 mm side clearance")
    _convex_loop(np.column_stack((xy, np.zeros(len(xy)))), np.array([0., 0., 1.]))
    apex_xy, gradient = _array(apex_xy, (2,)), _array(gradient, (2,))
    apex_height, rim_height = _scalar(apex_height), _scalar(rim_height)
    edges = np.roll(xy, -1, axis=0) - xy
    displacement = apex_xy - xy
    inward = (edges[:, 0] * displacement[:, 1] - edges[:, 1] * displacement[:, 0]) / np.linalg.norm(edges, axis=1)
    if np.any(inward <= LENGTH_TOL_MM):
        raise ValueError("Apex XY must lie strictly inside footprint")
    with np.errstate(over="ignore", invalid="ignore"):
        heights = rim_height + (xy - apex_xy) @ gradient
    if (not np.isfinite(heights).all() or np.any(heights < 0) or min(apex_height, rim_height) < 0
            or max(apex_height, float(max(heights))) >= thickness - LENGTH_TOL_MM
            or apex_height <= LENGTH_TOL_MM):
        raise ValueError("Invalid depth or front breakthrough")
    if apex_height < rim_height:
        raise ValueError("Roof must be concave, not a depression below its affine rim plane")
    if np.any((heights > 0) & (heights <= LENGTH_TOL_MM)):
        raise ValueError("Rim height is too small for topology tolerance")
    bottom, rim = [], []
    for (x, y), height in zip(xy, heights):
        bottom.append(len(vertices))
        vertices.append((float(x), float(y), 0.))
        if height == 0:
            rim.append(bottom[-1])
        else:
            rim.append(len(vertices))
            vertices.append((float(x), float(y), float(height)))
    peak = len(vertices)
    vertices.append((*apex_xy.tolist(), apex_height))
    cavity_faces = [Face("cavity_base", (tuple(reversed(bottom)),))]
    for i in range(len(xy)):
        j = (i + 1) % len(xy)
        wall = tuple(dict.fromkeys((bottom[i], bottom[j], rim[j], rim[i])))
        if len(wall) >= 3:
            cavity_faces.append(Face(f"cavity_wall_{i}", (wall,)))
        cavity_faces.append(Face(f"cavity_roof_{i}", ((rim[i], rim[j], peak),)))
    cavity_points = np.array([vertices[i] for i in sorted({v for f in cavity_faces for loop in f.loops for v in loop})])
    halfspaces, worst = [], 0.
    for face in cavity_faces:
        p = np.array([vertices[i] for i in face.loops[0]])
        normal = _area_vector(p)
        normal /= np.linalg.norm(normal)
        residual = float(np.max((cavity_points - p[0]) @ normal))
        worst = max(worst, residual)
        if residual > LENGTH_TOL_MM:
            raise ValueError("Cavity vertices escape a supporting face halfspace")
        halfspaces.append({"face": face.name, "normal": normal.tolist(), "offset_mm": float(normal @ p[0])})
    faces.append(Face("rear", ((3, 2, 1, 0), tuple(bottom))))
    faces.extend(_reverse(f) for f in cavity_faces[1:])
    # Polygon moments and affine integral are independent of the shell-volume sum.
    local = xy - apex_xy
    following = np.roll(local, -1, axis=0)
    cross = local[:, 0] * following[:, 1] - following[:, 0] * local[:, 1]
    area = float(np.sum(cross) / 2)
    centroid_local = np.sum((local + following) * cross[:, None], axis=0) / (6 * area)
    affine_volume = area * (rim_height + float(gradient @ centroid_local))
    tent_volume = area * (apex_height - rim_height) / 3
    analytic_volume = affine_volume + tent_volume
    cavity_vertices, cavity_boundary = _submesh(vertices, cavity_faces)
    cavity_audit = audit_shell(cavity_vertices, cavity_boundary, expected_volume_mm3=analytic_volume)
    cavity_audit.update({"all_vertices_in_face_halfspaces": True, "max_halfspace_residual_mm": worst,
                         "analytic_affine_volume_mm3": affine_volume, "analytic_tent_volume_mm3": tent_volume})
    spec = {"cavity": {"footprint_xy_mm": xy.tolist(), "apex_xyz_mm": [*apex_xy.tolist(), apex_height],
                       "rim_height_at_apex_xy_mm": rim_height, "rim_gradient": gradient.tolist(),
                       "rim_xyz_mm": [list(vertices[i]) for i in rim], "footprint_area_mm2": area,
                       "footprint_centroid_xy_mm": (apex_xy + centroid_local).tolist(),
                       "halfspaces": halfspaces, "analytic_volume_mm3": analytic_volume,
                       "vertices_mm": [list(p) for p in cavity_vertices],
                       "faces": _describe_faces(cavity_vertices, cavity_boundary),
                       "base_at_z0_closes_cavity_for_volume_only": True,
                       "minimum_remaining_thickness_mm": thickness - max(apex_height, float(max(heights)))}}
    return vertices, faces, spec, analytic_volume, cavity_audit


def _serialize(vertices, faces, specimen_id, created_utc):
    builder = EntityBuilder()
    add = builder.add
    points = [add("CARTESIAN_POINT", "", tuple(p)) for p in vertices]
    vertex_refs = [add("VERTEX_POINT", "", point) for point in points]
    edge_refs, face_refs = {}, []
    for face in faces:
        bounds = []
        for li, loop in enumerate(face.loops):
            oriented = []
            for start, end in zip(loop, (*loop[1:], loop[0])):
                key = tuple(sorted((start, end)))
                if key not in edge_refs:
                    a, b = key
                    delta = np.asarray(vertices[b]) - vertices[a]
                    direction = add("DIRECTION", "", tuple(delta / np.linalg.norm(delta)))
                    vector = add("VECTOR", "", direction, 1.)
                    line = add("LINE", "", points[a], vector)
                    edge_refs[key] = add("EDGE_CURVE", "", vertex_refs[a], vertex_refs[b], line, True)
                oriented.append(add("ORIENTED_EDGE", "", Special.DERIVED, Special.DERIVED,
                                    edge_refs[key], start == key[0]))
            edge_loop = add("EDGE_LOOP", "", tuple(oriented))
            bounds.append(add("FACE_OUTER_BOUND" if li == 0 else "FACE_BOUND", "", edge_loop, True))
        p = np.asarray([vertices[i] for i in face.loops[0]])
        normal = _area_vector(p)
        normal /= np.linalg.norm(normal)
        tangent = p[1] - p[0]
        tangent /= np.linalg.norm(tangent)
        placement = add("AXIS2_PLACEMENT_3D", "", points[face.loops[0][0]],
                        add("DIRECTION", "", tuple(normal)), add("DIRECTION", "", tuple(tangent)))
        plane = add("PLANE", "", placement)
        face_refs.append(add("ADVANCED_FACE", face.name, tuple(bounds), plane, True))
    shell = add("CLOSED_SHELL", "", tuple(face_refs))
    solid = add("MANIFOLD_SOLID_BREP", specimen_id, shell)
    units = []
    for kind, unit, prefix in (("LENGTH_UNIT", "METRE", StepEnum("MILLI")),
                               ("PLANE_ANGLE_UNIT", "RADIAN", Special.OMITTED),
                               ("SOLID_ANGLE_UNIT", "STERADIAN", Special.OMITTED)):
        units.append(builder.add_complex((kind, ()), ("NAMED_UNIT", (Special.DERIVED,)),
                                         ("SI_UNIT", (prefix, StepEnum(unit)))))
    uncertainty = add("UNCERTAINTY_MEASURE_WITH_UNIT", StepTyped("LENGTH_MEASURE", LENGTH_TOL_MM),
                      units[0], "construction_tolerance", "Not a measured CAD import accuracy")
    context = builder.add_complex(("GEOMETRIC_REPRESENTATION_CONTEXT", (3,)),
                                  ("GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT", ((uncertainty,),)),
                                  ("GLOBAL_UNIT_ASSIGNED_CONTEXT", (tuple(units),)),
                                  ("REPRESENTATION_CONTEXT", ("", "3D millimetre geometry")))
    representation = add("ADVANCED_BREP_SHAPE_REPRESENTATION", "", (solid,), context)
    application = add("APPLICATION_CONTEXT", "core data for automotive mechanical design processes")
    add("APPLICATION_PROTOCOL_DEFINITION", "international standard", "automotive_design", 2000, application)
    product_context = add("PRODUCT_CONTEXT", "", application, "mechanical")
    product = add("PRODUCT", specimen_id, specimen_id, "Nonblind development geometry candidate", (product_context,))
    formation = add("PRODUCT_DEFINITION_FORMATION", "1", "", product)
    definition_context = add("PRODUCT_DEFINITION_CONTEXT", "part definition", application, "design")
    definition = add("PRODUCT_DEFINITION", "design", "", formation, definition_context)
    shape = add("PRODUCT_DEFINITION_SHAPE", "", "", definition)
    add("SHAPE_DEFINITION_REPRESENTATION", shape, representation)
    add("PRODUCT_RELATED_PRODUCT_CATEGORY", "part", Special.OMITTED, (product,))
    header = ("ISO-10303-21;\nHEADER;\n"
              "FILE_DESCRIPTION(('Independent planar BRep candidate'),'2;1');\n"
              f"FILE_NAME({_text(specimen_id + '.step')},{_text(created_utc)},"
              "('ThesisThermography'),('ThesisThermography'),'convex_step 1',"
              "'Independent numeric geometry','');\n"
              "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
    data = header.encode("ascii") + builder.data_bytes() + b"ENDSEC;\nEND-ISO-10303-21;\n"
    return data, builder.validate()


def build_convex_step(footprint_xy_mm, *, specimen_id, created_utc, apex_xy_mm=None,
                      apex_height_mm=None, rim_height_mm=None, rim_gradient=(0., 0.),
                      plate_dimensions_mm=(50., 50., 3.)):
    """Return StepCandidate(spec, bytes, audit); perform no file writes.

    Plate dimensions are bounded to 10..100 mm in XY and 1..20 mm in Z;
    omitted dimensions preserve the original 50 x 50 x 3 construction exactly.
    Footprint vertices must be strictly convex/CCW with 4 mm edge clearance. The affine rim
    plane is rim_height_mm + rim_gradient dot (xy - apex_xy_mm); triangular roof
    facets join its boundary to the supplied apex. Explicit footprint=None makes
    a healthy box control and disallows cavity parameters. Timestamp must include
    a UTC offset. No default research specimen, optimizer, or inverse is used.

    geometry_spec contains vertices_mm, faces, analytic_material_volume_mm3 and
    cavity. Faces have name, loops (outer first), outward unit normal,
    plane_offset_mm (normal dot xyz = offset), and net area_mm2. Cavity has its
    own independent vertex indices/faces, including a z=0 base for volume only.
    """
    if not isinstance(specimen_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", specimen_id):
        raise ValueError("Invalid specimen identity")
    if not isinstance(created_utc, str):
        raise ValueError("Explicit timestamp required")
    try:
        stamp = datetime.fromisoformat(created_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid timestamp") from exc
    if stamp.tzinfo is None:
        raise ValueError("Timestamp requires UTC offset")
    created_utc = stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    dimensions = _array(plate_dimensions_mm, (3,))
    if np.any(dimensions < [10., 10., 1.]) or np.any(dimensions > [100., 100., 20.]):
        raise ValueError("Plate dimensions must be 10..100 x 10..100 x 1..20 mm")
    plate_volume = float(np.prod(dimensions))
    vertices, faces, spec, cavity_volume, cavity_audit = _make_geometry(
        footprint_xy_mm, apex_xy_mm, apex_height_mm, rim_height_mm, rim_gradient, dimensions)
    material_audit = audit_shell(vertices, faces, expected_volume_mm3=plate_volume - cavity_volume)
    spec.update({"specimen_id": specimen_id, "created_utc": created_utc, "units": "mm",
                 "lineage_status": "fresh_nonblind_development_not_sealed",
                 "plate_bounds_mm": [[0., 0., 0.], dimensions.tolist()],
                 "vertices_mm": [list(p) for p in vertices], "faces": _describe_faces(vertices, faces),
                 "analytic_material_volume_mm3": plate_volume - cavity_volume})
    data, count = _serialize(vertices, faces, specimen_id, created_utc)
    audit = {"status": "offline_checked_STEP_candidate", "material_shell": material_audit,
             "cavity_shell": cavity_audit, "analytic_material_volume_mm3": plate_volume - cavity_volume,
             "length_tolerance_mm": LENGTH_TOL_MM, "volume_tolerance_mm3": VOLUME_TOL_MM3,
             "step_entity_count": count, "restricted_entity_reference_check": True,
             "step_sha256": hashlib.sha256(data).hexdigest(), "step_size_bytes": len(data),
             "geometry_spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest(),
             "step_roundtrip_verified": False, "full_AP214_conformance_certified": False,
             "mechanical_import_verified": False, "thermal_validation_performed": False,
             "inference_evaluator_isolation_claimed": False,
             "intersection_check": "construction-specific convex cavity inside intact plate envelope"}
    return StepCandidate(spec, data, audit)


def write_step_exclusive(path, candidate):
    """Write only a supplied candidate to an existing directory, never overwrite.

    On an I/O failure any partial newly created file is retained as evidence.
    This function creates no directories and writes no sidecar files.
    """
    if not isinstance(candidate, StepCandidate) or not isinstance(candidate.step_bytes, bytes):
        raise ValueError("Expected a StepCandidate")
    if hashlib.sha256(candidate.step_bytes).hexdigest() != candidate.audit.get("step_sha256"):
        raise ValueError("Candidate bytes disagree with audit hash")
    metadata_sha = hashlib.sha256(json.dumps(candidate.geometry_spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()
    if metadata_sha != candidate.audit.get("geometry_spec_sha256"):
        raise ValueError("Candidate geometry metadata changed after construction")
    destination = Path(path)
    with destination.open("xb") as stream:
        stream.write(candidate.step_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    return destination
