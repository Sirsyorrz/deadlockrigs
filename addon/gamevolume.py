"""Blender volumes drawn by the game (the bridge's volume pass, native/dlr_bridge/volume.c): a Mantaflow gas domain
or an OpenVDB Volume object becomes a 3D texture of its extinction and the light it sends toward the camera, lit here
by the scene's lights and raymarched by the game against its own depth before post processing.

The light is worked out in Blender units, which are the game's HDR units: map lights are built so that Blender's
diffuse (albedo / pi * E, E = W / (4 pi d^2) for a point light) is the game's (tools/map_environment.py WATTS).
A voxel sends albedo * sum(E_i * T_i) / (4 pi) (isotropic scattering) plus its emission per unit of extinction, T_i
being the light's transmittance through the volume itself (no scene shadows).
"""
import math
import os
import struct

import bpy
import numpy as np
from mathutils import Matrix

UNIT = 0.0254  # metres per game unit
HEADER = struct.Struct('<4sIII')
RECORD = struct.Struct('<4I2Q12f4f')
VERSION = 1
MAX_VOLUMES = 8
MAX_STEPS = 256
LIGHT_RES = 32  # voxels per axis the lighting is worked out on, then interpolated up
SHADOWED_LIGHTS = 8  # the brightest lights at the volume march their shadow through it; the rest light it unshadowed
FIRE_RAMP = np.array([[0.0, 0.0, 0.0], [0.6, 0.08, 0.01], [1.0, 0.35, 0.05], [1.0, 0.75, 0.3], [1.0, 0.95, 0.8]])


class VolumeError(ValueError):
    pass


def is_volume_source(obj):
    return obj is not None and (obj.type == 'VOLUME' or gas_domain(obj) is not None)


def gas_domain(obj):
    for m in getattr(obj, 'modifiers', ()):
        if m.type == 'FLUID' and m.fluid_type == 'DOMAIN' and m.domain_settings.domain_type == 'GAS':
            return m.domain_settings
    return None


def _principled_volume(obj):
    """(albedo rgb, density, emission rgb x strength, blackbody intensity) of the object's Principled Volume, or
    Blender's defaults."""
    mat = obj.active_material
    node = None
    if mat and mat.use_nodes and mat.node_tree:
        node = next((n for n in mat.node_tree.nodes if n.type == 'PRINCIPLED_VOLUME'), None)
    if node is None:
        return np.array([0.5, 0.5, 0.5]), 1.0, np.zeros(3), 0.0

    def value(name, default):
        socket = node.inputs.get(name)
        return default if socket is None else socket.default_value

    albedo = np.array(value('Color', (0.5, 0.5, 0.5, 1))[:3], np.float64)
    emission = np.array(value('Emission Color', (1, 1, 1, 1))[:3], np.float64) * float(value('Emission Strength', 0.0))
    return albedo, float(value('Density', 1.0)), emission, float(value('Blackbody Intensity', 0.0))


def _gas_grids(obj, ds):
    """(extinction-ready density [z, y, x], albedo or None [z, y, x, 3], flame or None, object-space bounds min, max)
    of the domain's current frame."""
    if ds.use_adaptive_domain:
        raise VolumeError('adaptive domains are not supported (Fluid > Settings > Adaptive Domain off)')
    res = tuple(ds.domain_resolution)
    if ds.use_noise:
        res = tuple(r * ds.noise_scale for r in res)
    count = res[0] * res[1] * res[2]
    density = np.array(ds.density_grid, np.float32)
    if density.size != count or not count:
        raise VolumeError('no baked smoke for this frame (bake the domain, or check its cache)')
    shape = (res[2], res[1], res[0])
    density = density.reshape(shape)
    colour = np.array(ds.color_grid, np.float32)
    colour = colour.reshape(shape + (4,))[..., :3] if colour.size == count * 4 else None
    flame = np.array(ds.flame_grid, np.float32)
    flame = flame.reshape(shape) if flame.size == count else None
    corners = np.array([v[:] for v in obj.bound_box])
    return density, colour, flame, corners.min(0), corners.max(0)


def _frame_path(volume, frame):
    path = bpy.path.abspath(volume.filepath, library=volume.library)
    if volume.is_sequence:
        start, offset = volume.frame_start, volume.frame_offset
        number = frame - start + 1 + offset
        if volume.sequence_mode == 'REPEAT':
            number = (number - 1) % max(volume.frame_duration, 1) + 1
        else:
            number = min(max(number, 1), volume.frame_duration)
        head, tail = os.path.split(path)
        digits = [i for i, c in enumerate(tail) if c.isdigit()]
        if digits:
            end = digits[-1] + 1
            start_digit = end
            while start_digit > 0 and tail[start_digit - 1].isdigit():
                start_digit -= 1
            width = end - start_digit
            path = os.path.join(head, tail[:start_digit] + str(number).zfill(width) + tail[end:])
    return path


def _vdb_grid(obj, frame):
    """(density [z, y, x], object-from-texel-box 4x4) of a Volume object's density grid at this frame."""
    import openvdb
    path = _frame_path(obj.data, frame)
    if not os.path.isfile(path):
        raise VolumeError(f'no VDB file at {path}')
    names = [g.name for g in openvdb.readAllGridMetadata(path)]
    name = next((n for n in ('density', 'smoke', 'Density') if n in names), names[0] if names else None)
    if name is None:
        raise VolumeError(f'{os.path.basename(path)} has no grids')
    grid = openvdb.read(path, name)
    lo, hi = grid.evalActiveVoxelBoundingBox()
    dims = [h - l + 1 for l, h in zip(lo, hi)]
    if min(dims) <= 0:
        raise VolumeError(f'{name} is empty')
    array = np.zeros(dims, np.float32)
    grid.copyToArray(array, ijk=lo)
    origin = np.array(grid.transform.indexToWorld((0, 0, 0)))
    axes = [np.array(grid.transform.indexToWorld(tuple(int(i == a) for i in range(3)))) - origin for a in range(3)]
    index_to_object = Matrix.Identity(4)
    for a in range(3):
        for r in range(3):
            index_to_object[r][a] = axes[a][r]
        index_to_object[a][3] = origin[a]
    # texel box [0, 1] covers voxel lo - 0.5 .. hi + 0.5
    box = Matrix.Translation([l - 0.5 for l in lo]) @ Matrix.Diagonal(dims + [1])
    return np.ascontiguousarray(array.transpose(2, 1, 0)), index_to_object @ box


def _shrink(a, limit):
    """Block-average the first three axes down to at most `limit` voxels each."""
    f = [max(1, math.ceil(n / limit)) for n in a.shape[:3]]
    if f == [1, 1, 1]:
        return a
    pad = [(0, (-n) % k) for n, k in zip(a.shape[:3], f)] + [(0, 0)] * (a.ndim - 3)
    a = np.pad(a, pad)
    s = a.shape
    a = a.reshape(s[0] // f[0], f[0], s[1] // f[1], f[1], s[2] // f[2], f[2], *s[3:])
    return a.mean(axis=(1, 3, 5))


def _pad(a):
    return np.pad(a, [(1, 1)] * 3 + [(0, 0)] * (a.ndim - 3))


def _sample(grid, p):
    """Trilinear sample of grid [z, y, x] at index-space points p (..., 3) as x, y, z; zero outside."""
    nz, ny, nx = grid.shape
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    x0, y0, z0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), np.floor(z).astype(np.int64)
    fx, fy, fz = x - x0, y - y0, z - z0
    out = np.zeros(x.shape, np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                xi, yi, zi = x0 + dx, y0 + dy, z0 + dz
                ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny) & (zi >= 0) & (zi < nz)
                w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                out += np.where(ok, grid[np.clip(zi, 0, nz - 1), np.clip(yi, 0, ny - 1), np.clip(xi, 0, nx - 1)], 0) * w
    return out


def _lights(depsgraph):
    """(kind, world position or direction toward the light, rgb watts or W/m2, extra) for every shown light."""
    out = []
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != 'LIGHT' or obj.hide_render:
            continue
        light = obj.data
        rgb = np.array(light.color[:], np.float64) * light.energy
        if not rgb.any():
            continue
        m = inst.matrix_world
        pos = np.array(m.translation[:])
        down = -np.array(m.col[2][:3])
        down /= np.linalg.norm(down) or 1.0
        if light.type == 'SUN':
            out.append(('SUN', -down, rgb, None))
        elif light.type == 'SPOT':
            out.append(('SPOT', pos, rgb, (down, light.spot_size / 2, light.spot_blend)))
        elif light.type == 'AREA':
            out.append(('AREA', pos, rgb, down))
        else:
            out.append(('POINT', pos, rgb, None))
    return out


def _irradiance(kind, where, rgb, extra, pts):
    """Unshadowed irradiance (N, 3) at world points (N, 3), and the direction toward the light, distance."""
    if kind == 'SUN':
        d = np.broadcast_to(where, pts.shape)
        return np.broadcast_to(rgb, pts.shape).copy(), d, np.full(len(pts), np.inf)
    v = where - pts
    dist = np.maximum(np.linalg.norm(v, axis=1), 1e-4)
    d = v / dist[:, None]
    if kind == 'AREA':
        falloff = np.maximum(0.0, -(d @ extra)) / (math.pi * dist ** 2)
    else:
        falloff = 1 / (4 * math.pi * dist ** 2)
        if kind == 'SPOT':
            axis, half, blend = extra
            cos = -(d @ axis)
            edge = math.cos(half)
            inner = math.cos(half * (1 - blend)) if blend > 0 else edge
            falloff = falloff * np.clip((cos - edge) / max(inner - edge, 1e-6), 0, 1)
    return falloff[:, None] * rgb, d, dist


def _light_grid(sigma, world_from_index, lights, ambient):
    """Light reaching each voxel of sigma [z, y, x] (extinction per metre), rgb [z, y, x, 3], with each strong light's
    shadow through the volume."""
    nz, ny, nx = sigma.shape
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    idx = np.stack([xx, yy, zz], -1).reshape(-1, 3).astype(np.float64)
    m = np.array(world_from_index)
    pts = idx @ m[:3, :3].T + m[:3, 3]
    index_from_world = np.linalg.inv(m)[:3, :3]
    voxel = np.mean(np.linalg.norm(m[:3, :3], axis=0))  # metres per voxel
    total = np.broadcast_to(np.asarray(ambient, np.float64) * 4 * math.pi, (len(pts), 3)).copy()
    centre = pts.mean(0)
    strength = []
    for light in lights:
        e, _d, _dist = _irradiance(*light, centre[None])
        strength.append(float(e.sum()))
    order = np.argsort(strength)[::-1]
    steps = int(math.ceil(math.sqrt(nx * nx + ny * ny + nz * nz)))
    for rank, i in enumerate(order):
        e, d, dist = _irradiance(*lights[i], pts)
        if rank < SHADOWED_LIGHTS and strength[i] > 0:
            step = d @ index_from_world.T  # index units per metre toward the light
            tau = np.zeros(len(pts))
            for k in range(1, steps + 1):
                along = (k - 0.5) * voxel
                inside = along < dist
                if not inside.any():
                    break
                tau += np.where(inside, _sample(sigma, idx + step * along), 0) * voxel
            e = e * np.exp(-tau)[:, None]
        total += e
    return total.reshape(nz, ny, nx, 3)


def bake(obj, depsgraph, frame, game_from_blender, resolution=128, density_scale=1.0, ambient=(0, 0, 0)):
    """(texels float16 [z, y, x, 4], box-from-game 3x4, box units per step) for an object marked Volume in Game."""
    albedo, density, emission, blackbody = _principled_volume(obj)
    ds = gas_domain(obj)
    flame = colour = None
    if ds is not None:
        grid, colour, flame, lo, hi = _gas_grids(obj, ds)
        size = np.maximum(hi - lo, 1e-6)
        object_from_box = Matrix.Translation(lo.tolist()) @ Matrix.Diagonal(size.tolist() + [1])
    elif obj.type == 'VOLUME':
        grid, object_from_box = _vdb_grid(obj, frame)
    else:
        raise VolumeError('not a smoke domain or a VDB volume')
    grid = _pad(_shrink(grid, resolution - 2))
    if colour is not None:
        colour = _pad(_shrink(colour, resolution - 2))
    if flame is not None:
        flame = _pad(_shrink(flame, resolution - 2))
    nz, ny, nx = grid.shape
    # the padding voxel widens the box by one voxel on each side
    inner = Matrix.Translation((-1 / (nx - 2), -1 / (ny - 2), -1 / (nz - 2))) @ Matrix.Diagonal(
        (nx / (nx - 2), ny / (ny - 2), nz / (nz - 2), 1))
    world_from_box = obj.matrix_world @ object_from_box @ inner
    sigma = np.maximum(grid, 0) * density * density_scale  # per metre (Blender's density)

    # the lighting runs on a coarser grid: small voxel j covers full voxels j f .. (j + 1) f - 1
    f = [max(1, math.ceil(n / LIGHT_RES)) for n in (nx, ny, nz)]
    small = _shrink(sigma, LIGHT_RES)
    sz, sy, sx = small.shape
    world_from_index = world_from_box @ Matrix.Diagonal((1 / nx, 1 / ny, 1 / nz, 1)) @ Matrix.Translation(
        (0.5, 0.5, 0.5))
    index_from_small = Matrix.Translation([(k - 1) / 2 for k in f]) @ Matrix.Diagonal(f + [1])
    light = _light_grid(small, world_from_index @ index_from_small, _lights(depsgraph), ambient)
    zz, yy, xx = np.meshgrid((np.arange(nz) - (f[2] - 1) / 2) / f[2], (np.arange(ny) - (f[1] - 1) / 2) / f[1],
                             (np.arange(nx) - (f[0] - 1) / 2) / f[0], indexing='ij')
    p = np.clip(np.stack([xx, yy, zz], -1), 0, [sx - 1, sy - 1, sz - 1])
    light = np.stack([_sample(np.ascontiguousarray(light[..., c]), p) for c in range(3)], -1)

    if colour is not None and colour.max() > 1e-4:
        tint = colour / np.maximum(grid[..., None], 1e-4)
        albedo_grid = np.clip(tint, 0, 1) * albedo
    else:
        albedo_grid = np.broadcast_to(albedo, light.shape)
    radiance = albedo_grid * light / (4 * math.pi)
    sigma_game = sigma * UNIT  # per game unit
    if flame is not None and blackbody > 0 and flame.max() > 1e-4:
        f = np.clip(flame, 0, 1)
        ramp = np.stack([np.interp(f, np.linspace(0, 1, len(FIRE_RAMP)), FIRE_RAMP[:, c]) for c in range(3)], -1)
        glow = ramp * (f * blackbody * 8)[..., None]
        # emission per metre over the extinction: thin flame still glows (an extinction floor)
        floor = 0.05 * density * density_scale
        radiance = radiance + glow / np.maximum(sigma, floor)[..., None]
        sigma_game = np.maximum(sigma_game, np.where(f > 0.01, floor * UNIT, 0))
    if emission.any():
        radiance = radiance + emission * (grid > 1e-4)[..., None] / np.maximum(sigma, 1e-3)[..., None]
    texels = np.concatenate([radiance, sigma_game[..., None]], -1).astype(np.float16)

    box_from_game = (game_from_blender @ world_from_box).inverted()
    rows = np.array([box_from_game[r][:] for r in range(3)], np.float32)
    return texels, rows, 0.5 / max(nx, ny, nz)


def write(base, volumes, seq):
    """volumes: [(texels, box rows 3x4, step)] -> (the file written, its size). Each seq gets a fresh file under one
    of two names, never the one last sent: the bridge may still be reading that one (renamed over, an open mapping
    keeps the old file)."""
    offset = HEADER.size + MAX_VOLUMES * RECORD.size
    head = bytearray(offset)
    HEADER.pack_into(head, 0, b'DLVX', VERSION, len(volumes), 0)
    blobs = []
    for i, (texels, rows, step) in enumerate(volumes[:MAX_VOLUMES]):
        nz, ny, nx = texels.shape[:3]
        blob = np.ascontiguousarray(texels, np.float16).tobytes()
        RECORD.pack_into(head, HEADER.size + i * RECORD.size, nx, ny, nz, 0, offset, len(blob), *rows.ravel(), step,
                         MAX_STEPS, 0, 0)
        blobs.append(blob)
        offset += len(blob)
    path = f'{base}-{seq % 2}'
    temporary = f'{base}-new'
    with open(temporary, 'wb') as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    os.replace(temporary, path)
    return path, offset
