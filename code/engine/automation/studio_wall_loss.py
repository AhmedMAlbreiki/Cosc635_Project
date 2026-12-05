"""Nominal-reference wall loss; air outside the reference is never damage."""
from collections import deque
import math
import numpy as np


def render_wall_loss(seed, family, *, nz, ny, nx, minimum_fraction=.1, maximum_fraction=.6):
    if family not in ('rear_thinning', 'rear_pitting'):
        raise ValueError('Unknown wall-loss family')
    if not .05 <= minimum_fraction <= maximum_fraction <= .6:
        raise ValueError('Wall-loss fractions must increase within[.05,.6]')
    rng = np.random.default_rng(seed)
    if family == 'rear_thinning':
        depth = np.full((ny, nx), rng.uniform(minimum_fraction, maximum_fraction))
    else:
        yy, xx = np.meshgrid((np.arange(ny)+.5)/ny, (np.arange(nx)+.5)/nx, indexing='ij')
        depth = np.zeros((ny, nx))
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(.2, .8, 2)
            rx, ry = rng.uniform(.1, .25, 2)
            pit = np.maximum(0, 1-((xx-cx)/rx)**2-((yy-cy)/ry)**2)
            depth = np.maximum(depth, rng.uniform(minimum_fraction, maximum_fraction)*pit)
    return (np.arange(nz)[:, None, None]+.5)/nz < depth[None]


def summarize_wall_loss(void_mask, nominal_thickness_mm, nominal_mask=None, check=lambda: None):
    void = np.asarray(void_mask)
    if void.dtype != np.bool_ or void.ndim != 4 or not all(void.shape) or void.size > 2_000_000:
        raise ValueError('Void mask must be nonempty bool[B,Z,Y,X]')
    if (isinstance(nominal_thickness_mm, bool) or not isinstance(nominal_thickness_mm, (int, float))
            or not math.isfinite(nominal_thickness_mm) or nominal_thickness_mm <= 0):
        raise ValueError('Nominal reference grid depth must be positive and finite')
    reference = np.ones_like(void) if nominal_mask is None else np.asarray(nominal_mask)
    if reference.dtype != np.bool_ or reference.shape != void.shape:
        raise ValueError('Nominal mask must match void mask exactly')
    b, nz, ny, nx = void.shape
    missing = void & reference
    surface = np.zeros_like(void)
    neighbors = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    # Six-connected missing material touching air outside the nominal reference.
    for batch in range(b):
        check()
        queue = deque()
        for ordinal, (z, y, x) in enumerate(np.argwhere(missing[batch])):
            if ordinal % 4096 == 0:
                check()
            if any(not (0 <= z+dz < nz and 0 <= y+dy < ny and 0 <= x+dx < nx)
                   or not reference[batch, z+dz, y+dy, x+dx] for dz, dy, dx in neighbors):
                surface[batch, z, y, x] = True
                queue.append((z, y, x))
        count = 0
        while queue:
            z, y, x = queue.popleft()
            for dz, dy, dx in neighbors:
                zz, yy, xx = z+dz, y+dy, x+dx
                if (0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx
                        and missing[batch, zz, yy, xx] and not surface[batch, zz, yy, xx]):
                    surface[batch, zz, yy, xx] = True
                    queue.append((zz, yy, xx))
            count += 1
            if count % 4096 == 0:
                check()
    solid = reference & ~missing
    has_reference, has_solid = reference.any(1), solid.any(1)
    first_ref = reference.argmax(1)
    last_ref = nz-1-reference[:, ::-1].argmax(1)
    if np.any(has_reference & (reference.sum(1) != last_ref-first_ref+1)):
        raise ValueError('Nominal reference must be contiguous along thickness in each column')
    first_solid = solid.argmax(1)
    last_solid = nz-1-solid[:, ::-1].argmax(1)
    dz_mm = nominal_thickness_mm/nz
    # Full penetration has no unique front/rear recession allocation.
    rear = np.where(has_solid, (first_solid-first_ref)*dz_mm, np.nan)
    front = np.where(has_solid, (last_ref-last_solid)*dz_mm, np.nan)
    check()
    return dict(outside_specimen=~reference, surface_loss_mask=surface,
                internal_cavity_mask=missing & ~surface, nominal_wall_mm=reference.sum(1)*dz_mm,
                surface_loss_mm=surface.sum(1)*dz_mm, internal_void_mm=(missing & ~surface).sum(1)*dz_mm,
                rear_recession_mm=rear, front_recession_mm=front,
                recession_defined=has_solid, through_wall=has_reference & ~has_solid,
                remaining_envelope_mm=np.where(has_solid, (last_solid-first_solid+1)*dz_mm, 0.),
                remaining_material_mm=solid.sum(1)*dz_mm)
