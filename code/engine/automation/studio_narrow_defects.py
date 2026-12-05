"""Explicit narrow/tall and narrow/deeply buried inference geometries.

Uses the unchanged geometry validator/renderer in its normalized3mm coordinates;
physical Z coordinates match the checkpoint's3mm specimen.
"""
import math
import hashlib
import json
import numpy as np
from automation.volumetric_geometry import make_spec, render_void, validate_spec


def narrow_cases():
    definitions = [
        ('box_1mm_tall', 1., 1., 2.0625, .5625),
        ('slot_1x2mm_tall', 1., 2., 2.0625, .5625),
        ('slot_1x4mm_tall', 1., 4., 2.0625, .5625),
        ('box_2mm_tall', 2., 2., 2.0625, .5625),
        ('box_1mm_deeply_buried', 1., 1., .5625, 2.0625),
        ('slot_1x2mm_deeply_buried', 1., 2., .5625, 2.0625),
        ('slot_1x4mm_deeply_buried', 1., 4., .5625, 2.0625),
        ('box_2mm_deeply_buried', 2., 2., .5625, 2.0625),
    ]
    cases = []
    for index, (name, width, length, span, cover) in enumerate(definitions):
        family = 'buried_box'
        center_x = 25.5 if width == 1 else 25.
        center_y = 25.5 if length == 1 else 25.
        spec = make_spec(20261015+index, family, namespace='narrow_deep_20261015')
        center_z = 3-cover-span/2
        node = spec['geometry']['primitives'][0]
        node.update(center_mm=[center_x, center_y, center_z], radii_mm=[width/2, length/2, span/2],
                    yaw_rad=0., tilt_rad=0.)
        core = {k:v for k,v in spec.items() if k not in ('specimen_id', 'lineage_id')}
        spec['specimen_id'] = 'volume-'+hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')).hexdigest()
        validate_spec(spec)
        cases.append(dict(name=name, family=family, spec=spec,
                          requested=dict(width_mm=width, length_mm=length, z_span_mm=span, front_cover_mm=cover)))
    return cases


def render_case(case):
    return render_void(case['spec'], nz=16, ny=50, nx=50)


def realized_geometry(mask):
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        raise ValueError('Narrow defect unresolved on the checkpoint grid')
    lower, upper = coordinates.min(0), coordinates.max(0)+1
    return dict(width_mm=float(upper[2]-lower[2]), length_mm=float(upper[1]-lower[1]),
                z_span_mm=float((upper[0]-lower[0])*3/16), front_cover_mm=float(3-upper[0]*3/16),
                rear_min_mm=float(lower[0]*3/16), voxels=int(mask.sum()))


def training_narrow_mask(seed, split, family, *, nz, ny, nx):
    """Randomized cell-aligned cavities; split namespace excludes stress-test cases."""
    if family not in ('narrow_tall', 'narrow_buried') or not (8 <= nz <= 19 and (ny, nx) == (50, 50)):
        raise ValueError('Narrow training distribution requires the 50x50x16 grid')
    key = f'studio_narrow_train_v1:{split}:{seed}:{family}'
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))
    width = int(rng.integers(1, 4))
    length = int(rng.integers(width, 7))
    span = int(rng.integers(8, 12) if family == 'narrow_tall' else rng.integers(2, 5))
    lower_z = int(rng.integers(2, 14-span)) if family == 'narrow_tall' else int(rng.integers(2, 4))
    if nz != 16:
        rear = math.ceil(.30/3*nz)
        front = math.ceil(.45/3*nz)
        span = int(rng.integers(math.ceil(.5*nz), math.floor(.7*nz)+1)) if family == 'narrow_tall' else int(rng.integers(2, 5))
        lower_z = int(rng.integers(rear, nz-front-span+1)) if family == 'narrow_tall' else int(rng.integers(rear, rear+2))
    lower_x, lower_y = int(rng.integers(5, 45-width)), int(rng.integers(5, 45-length))
    spec = make_spec(seed, 'buried_box', namespace='studio_narrow_train_v1_'+split)
    spec['geometry']['primitives'][0].update(
        center_mm=[lower_x+width/2, lower_y+length/2, (lower_z+span/2)*3/nz],
        radii_mm=[width/2, length/2, span*3/(2*nz)], yaw_rad=0., tilt_rad=0.)
    core = {k:v for k,v in spec.items() if k not in ('specimen_id', 'lineage_id')}
    spec['specimen_id'] = 'volume-'+hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')).hexdigest()
    validate_spec(spec)
    mask = render_void(spec, nz=nz, ny=ny, nx=nx)
    if mask.sum() != width*length*span or mask[0].any() or mask[-1].any():
        raise RuntimeError('Narrow target not represented as specified')
    return mask
