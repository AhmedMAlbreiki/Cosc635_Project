"""Fresh analytic voids, sampled as bool [Z,Y,X] occupancy at voxel centers.

Plate coordinates are X,Y in [0,50] mm and Z in [0,3] mm, rear to front.
True means void, False means material. These specs/labels are environment or
supervised-target data, NEVER network features. There is no I/O or simulator.
Sampling is not an exact volume integral; coarse grids can miss thin features.
Analytic wall bounds refer to the continuous shape, not a subvoxel surface fit.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np


SCHEMA = 'volumetric_void_geometry_v1'
DEFAULT_NAMESPACE = 'volumetric_fresh_v1'
PLATE_MM = (50., 50., 3.)
XY_MARGIN_MM = 4.
MIN_FRONT_WALL_MM = .45
MIN_BURIED_REAR_WALL_MM = .30
MAX_VOXELS = 262144
TRAIN_FAMILIES = ('buried_ellipsoid', 'buried_box', 'buried_pancake',
                  'tilted_ellipsoid', 'dual_void', 'rear_pocket', 'undercut')
OOD_FAMILIES = ('buried_torus', 'curved_tunnel')
ALL_FAMILIES = ('healthy',) + TRAIN_FAMILIES + OOD_FAMILIES
_LAYOUTS = {
    'healthy': (), 'buried_ellipsoid': ('ellipsoid',),
    'buried_box': ('box',), 'buried_pancake': ('ellipsoid',),
    'tilted_ellipsoid': ('ellipsoid',), 'dual_void': ('ellipsoid', 'ellipsoid'),
    'rear_pocket': ('box',), 'undercut': ('box', 'ellipsoid'),
    'buried_torus': ('torus',), 'curved_tunnel': ('arc_tube',),
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name):
    _need(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
          and 0 <= value < 2**63, name + ' must be an integer in [0,2**63)')
    return int(value)


def _namespace(value):
    _need(isinstance(value, str) and 1 <= len(value) <= 128 and value.isascii()
          and all(33 <= ord(c) <= 126 for c in value), 'Invalid namespace')
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('ascii')).hexdigest()


def _number(value):
    _need(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
          and math.isfinite(value), 'Expected a finite real number')
    return float(value)


def _vector(value):
    _need(type(value) is list and len(value) == 3, 'Expected three XYZ values')
    return np.array([_number(x) for x in value])


def _rotation(node):
    yaw, tilt = node['yaw_rad'], node['tilt_rad']
    c, s, a, b = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    return np.array([[c*a, -s, c*b], [s*a, c, s*b], [-b, 0., a]])


def _bounds(node):
    center = np.asarray(node['center_mm'])
    if node['kind'] in ('ellipsoid', 'box'):
        radii = np.asarray(node['radii_mm'])
        rotation = _rotation(node)
        extent = (np.sqrt(rotation**2 @ radii**2) if node['kind'] == 'ellipsoid'
                  else np.abs(rotation) @ radii)
    else:
        extent = np.array([node['radius_mm'] + node['tube_xy_mm']]*2 + [node['tube_z_mm']])
    return center - extent, center + extent


def _primitive(rng, kind, radii, *, yaw=0., tilt=0., center=None):
    node = dict(kind=kind, center_mm=[0., 0., 0.], radii_mm=list(map(float, radii)),
                yaw_rad=float(yaw), tilt_rad=float(tilt))
    if center is None:
        extent_z = _bounds(node)[1][2]
        node['center_mm'][2] = float(rng.uniform(MIN_BURIED_REAR_WALL_MM + extent_z,
                                               3. - MIN_FRONT_WALL_MM - extent_z))
    else:
        node['center_mm'] = list(map(float, center))
    return node


def make_spec(seed, family, namespace=DEFAULT_NAMESPACE):
    """JSON-safe deterministic spec; healthy is a control, not a training family.

    Geometry is a union of at most two primitives. Ellipsoid/box radii are
    local XYZ semi-axes, rotated by Rz(yaw) @ Ry(tilt). A torus/arc tube uses
    radius_mm for its XY centerline, tube_xy_mm for its horizontal radius,
    and tube_z_mm for its vertical semi-axis. Arc ends have ellipsoidal caps.
    min_buried_rear_wall_mm applies only to wholly buried families; a rear
    pocket and the undercut neck intentionally open through Z=0.
    Namespace, seed, family determine the spec without touching global RNGs.
    """
    seed, namespace = _integer(seed, 'seed'), _namespace(namespace)
    _need(isinstance(family, str) and family in ALL_FAMILIES, 'Unknown family')
    entropy = int(_digest([SCHEMA, namespace, seed, family]), 16)
    rng = np.random.Generator(np.random.PCG64(entropy))
    yaw = float(rng.uniform(-math.pi, math.pi))
    nodes = []
    if family == 'healthy':
        pass
    elif family in ('buried_ellipsoid', 'buried_box', 'buried_pancake', 'tilted_ellipsoid'):
        kind = 'box' if family == 'buried_box' else 'ellipsoid'
        limits = ((4.5, 3.5, .20), (8., 6., .28)) if family == 'buried_pancake' else (
            ((4., 2., .25), (7., 4., .40)) if family == 'tilted_ellipsoid' else
            ((3., 2., .30), (7., 5., .65)))
        radii = rng.uniform(*limits)
        tilt = float(rng.uniform(.07, .13) * rng.choice((-1, 1))) if family == 'tilted_ellipsoid' else 0.
        nodes = [_primitive(rng, kind, radii, yaw=yaw, tilt=tilt)]
    elif family == 'dual_void':
        radii = rng.uniform((2.2, 1.8, .30), (3.6, 3., .50), size=(2, 3))
        separation = float(radii[:, 0].sum() + rng.uniform(1.5, 2.5))
        for i in range(2):
            node = _primitive(rng, 'ellipsoid', radii[i])
            node['center_mm'][0] = (-.5 if i == 0 else .5) * separation
            nodes.append(node)
    elif family == 'rear_pocket':
        depth = float(rng.uniform(.55, 1.4))
        nodes = [_primitive(rng, 'box', (rng.uniform(3., 7.), rng.uniform(2., 5.), depth/2),
                            yaw=yaw, center=(0., 0., depth/2))]
    elif family == 'undercut':
        z = float(rng.uniform(1.1, 1.4))
        nodes = [_primitive(rng, 'box', (1.4, 1.4, z/2), center=(0., 0., z/2)),
                 _primitive(rng, 'ellipsoid', (rng.uniform(4.5, 7.), rng.uniform(3.5, 5.),
                                               rng.uniform(.40, .65)), center=(0., 0., z))]
    else:
        width, height = float(rng.uniform(1.2, 1.8)), float(rng.uniform(.3, .5))
        node = dict(kind='torus' if family == 'buried_torus' else 'arc_tube',
                    center_mm=[0., 0., float(rng.uniform(.30 + height, 2.55 - height))],
                    radius_mm=float(rng.uniform(4.5, 7.)), tube_xy_mm=width, tube_z_mm=height)
        if family == 'curved_tunnel':
            node.update(start_rad=yaw, sweep_rad=float(rng.uniform(math.pi, 1.6*math.pi)))
        nodes = [node]
    if nodes:
        boxes = np.array([_bounds(n) for n in nodes])
        low, high = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
        shift = rng.uniform(XY_MARGIN_MM-low[:2], 50.-XY_MARGIN_MM-high[:2])
        for node in nodes:
            node['center_mm'][:2] = (np.array(node['center_mm'][:2]) + shift).tolist()
    spec = dict(schema=SCHEMA, namespace=namespace, seed=seed, family=family,
                plate_mm=list(PLATE_MM), xy_margin_mm=XY_MARGIN_MM,
                min_front_wall_mm=MIN_FRONT_WALL_MM,
                min_buried_rear_wall_mm=MIN_BURIED_REAR_WALL_MM,
                geometry=dict(operation='union', primitives=nodes))
    spec['specimen_id'] = 'volume-' + _digest(spec)
    lineage = [SCHEMA, namespace, 'healthy'] if family == 'healthy' else [SCHEMA, namespace, seed, family]
    spec['lineage_id'] = 'lineage-' + _digest(lineage)
    validate_spec(spec)
    return spec


def validate_spec(spec):
    """Strict schema, primitive bounds, and deterministic content identities."""
    keys = {'schema', 'namespace', 'seed', 'family', 'plate_mm', 'xy_margin_mm',
            'min_front_wall_mm', 'min_buried_rear_wall_mm', 'geometry', 'specimen_id', 'lineage_id'}
    _need(type(spec) is dict and set(spec) == keys, 'Unknown/missing spec fields')
    _need(spec['schema'] == SCHEMA, 'Unknown geometry schema')
    seed, namespace = _integer(spec['seed'], 'seed'), _namespace(spec['namespace'])
    family = spec['family']
    _need(isinstance(family, str) and family in ALL_FAMILIES, 'Unknown family')
    _need(np.array_equal(_vector(spec['plate_mm']), PLATE_MM), 'Plate dimensions differ')
    for key, value in (('xy_margin_mm', XY_MARGIN_MM), ('min_front_wall_mm', MIN_FRONT_WALL_MM),
                       ('min_buried_rear_wall_mm', MIN_BURIED_REAR_WALL_MM)):
        _need(_number(spec[key]) == value, 'Wall contract differs')
    geometry = spec['geometry']
    _need(type(geometry) is dict and set(geometry) == {'operation', 'primitives'}
          and geometry['operation'] == 'union' and type(geometry['primitives']) is list,
          'Invalid geometry union')
    nodes = geometry['primitives']
    _need(len(nodes) == len(_LAYOUTS[family]), 'Family primitive count differs')
    for node, kind in zip(nodes, _LAYOUTS[family]):
        expected = {'kind', 'center_mm', 'radii_mm', 'yaw_rad', 'tilt_rad'} if kind in ('box', 'ellipsoid') else {
            'kind', 'center_mm', 'radius_mm', 'tube_xy_mm', 'tube_z_mm'}
        if kind == 'arc_tube':
            expected |= {'start_rad', 'sweep_rad'}
        _need(type(node) is dict and set(node) == expected and node['kind'] == kind, 'Primitive schema differs')
        _vector(node['center_mm'])
        if kind in ('box', 'ellipsoid'):
            _need(np.all(_vector(node['radii_mm']) > 0), 'Semi-axes must be positive')
            _number(node['yaw_rad'])
            _number(node['tilt_rad'])
        else:
            radius, width, height = [_number(node[k]) for k in ('radius_mm', 'tube_xy_mm', 'tube_z_mm')]
            _need(0 < width < radius and height > 0, 'Invalid tube radii')
            if kind == 'arc_tube':
                _number(node['start_rad'])
                _need(0 < _number(node['sweep_rad']) < 2*math.pi, 'Invalid arc sweep')
        low, high = _bounds(node)
        _need(np.isfinite(low).all() and np.isfinite(high).all()
              and np.all(low[:2] >= XY_MARGIN_MM-1e-12)
              and np.all(high[:2] <= 50.-XY_MARGIN_MM+1e-12)
              and low[2] >= -1e-12 and high[2] <= 3.-MIN_FRONT_WALL_MM+1e-12,
              'Void violates plate or wall bounds')
        if family not in ('rear_pocket', 'undercut'):
            _need(low[2] >= MIN_BURIED_REAR_WALL_MM-1e-12, 'Buried void opens to rear')
    core = {k: v for k, v in spec.items() if k not in ('specimen_id', 'lineage_id')}
    _need(spec['specimen_id'] == 'volume-' + _digest(core), 'Specimen content hash differs')
    lineage = [SCHEMA, namespace, 'healthy'] if family == 'healthy' else [SCHEMA, namespace, seed, family]
    _need(spec['lineage_id'] == 'lineage-' + _digest(lineage), 'Lineage identity differs')


def _inside(node, x, y, z):
    dx, dy, dz = x-node['center_mm'][0], y-node['center_mm'][1], z-node['center_mm'][2]
    if node['kind'] in ('box', 'ellipsoid'):
        rotation = _rotation(node)
        local = [(rotation[0, i]*dx + rotation[1, i]*dy + rotation[2, i]*dz)/node['radii_mm'][i]
                 for i in range(3)]
        if node['kind'] == 'box':
            return (np.abs(local[0]) <= 1) & (np.abs(local[1]) <= 1) & (np.abs(local[2]) <= 1)
        return sum(p*p for p in local) <= 1
    radius, width, height = node['radius_mm'], node['tube_xy_mm'], node['tube_z_mm']
    distance2 = (np.hypot(dx, dy)-radius)**2
    if node['kind'] == 'arc_tube':
        start, sweep = node['start_rad'], node['sweep_rad']
        in_arc = np.mod(np.arctan2(dy, dx)-start, 2*math.pi) <= sweep
        end_distance2 = [(dx-radius*math.cos(a))**2 + (dy-radius*math.sin(a))**2
                         for a in (start, start+sweep)]
        distance2 = np.where(in_arc, distance2, np.minimum(*end_distance2))
    return distance2/width**2 + dz**2/height**2 <= 1


def render_void(spec, nz=16, ny=50, nx=50):
    """Return a new bool [Z,Y,X] array; no clipping, interpolation or RNG use.

    Z centers are (k+.5)*3/nz; Y/X centers are (j+.5)*50/n. Eight or
    more Z layers keep the entire front layer inside the fixed solid wall.
    Resolution is bounded to 262144 cells; unresolved coarse features remain
    unresolved, never enlarged to manufacture positive targets.
    """
    validate_spec(spec)
    nz, ny, nx = [_integer(n, key) for n, key in ((nz, 'nz'), (ny, 'ny'), (nx, 'nx'))]
    _need(8 <= nz <= 64 and 8 <= ny <= 128 and 8 <= nx <= 128
          and nz*ny*nx <= MAX_VOXELS, 'Grid outside bounded rendering contract')
    z = (np.arange(nz, dtype=float)+.5)[:, None, None]*(3./nz)
    y = (np.arange(ny, dtype=float)+.5)[None, :, None]*(50./ny)
    x = (np.arange(nx, dtype=float)+.5)[None, None, :]*(50./nx)
    void = np.zeros((nz, ny, nx), dtype=bool)
    for node in spec['geometry']['primitives']:
        void |= _inside(node, x, y, z)
    _need(not void[-1].any(), 'Front material layer must remain fully solid')
    return void
