"""The game's seasonal snow cover on an imported map (used by map_import.py).

The game draws it as a pass over the finished G-buffer (citadel_snow.vfx with materials/dev/citadel_snow.vmat, client
cvars citadel_seasonal_snow and r_citadel_snow, game version 6947), so no map file has it. Here the same maths is a node
group between each lit material's textures and its shader, which leaves the lighting to the map's baked light, as in the
game.

Snow lies where a surface faces up enough, or is a ledge in a wall's normal map, and nothing is above it in a height map
of the level seen from straight above (props don't count, see stops_snow). Decals disappear under it. A noise texture varies its depth; where it gets thin it turns to slush, then
shows the ground. Left out: footprints and trails, glints, the overlay's normals and the rounded edge normals.
"""
import math
import os

import numpy as np

from map_lighting import (UNIT, Graph, cached_image, node_group, source_of, surface_bsdf, to_source, vmat_dict,
                          vmat_params)

# the area the game's height map covers (its console: "Snow: capturing occlusion map"), Source x and y from and to
AREAS = {'dl_midtown': ((-10752, -10752), (10752, 10752)), 'dl_hideout': ((10887, -10000), (17648, -5200))}
TEXELS = 2048
TEXTURES = {'depth': 'materials/particle/noise/noise_lava_02_psd_f8a11800.vtex',
            'slush': 'models/winter/winter_snow_shader_01_slush_blend_tga_409b6ef9.vtex',
            'normal': 'materials/snow/snow_generic_01_normal_tga_1ba7478d.vtex'}

# citadel_snow.vmat, lengths in game units
MAX_HEIGHT = 4932.13
MAX_DEPTH = 6.0
SLOPE, WALL_ANGLE, WALL_SLOPE = 50.0, 2.0, 65.0
NORMAL_CONE = 53.15
NORMAL_DETAIL_BOOST = 4.462
DEPTH_SCALE, DEPTH_BRIGHTNESS, DEPTH_CONTRAST = 516.969, 0.563, 1.4
TEXTURE_SIZE, SLUSH_SIZE = 512.0, 300.0
SLUSH_DEPTH, SLUSH_SOFTNESS = 3.0, 0.038
SLUSH_BORDER_WIDTH, SLUSH_BORDER_SOFTNESS = (0.8, 0.21), (0.31, 1.0)
# linear; the snow's has the mean of the overlay texture (strength 0.284) in it
SNOW_COLOR = (0.3817, 0.5100, 1.0230)
SLUSH_COLOR = (0.0723, 0.0976, 0.1470)
SLUSH_ROUGHNESS = 0.92
# the engine's own constants, which the shader files don't have: matched by eye
BIAS = 6.0
NORMAL_OFFSET = 16.0


def cos_deg(a):
    return math.cos(math.radians(a))


def takes_snow(mat, kind, hero=False):
    ints = vmat_params(mat)[0]
    return kind in (None, 'self_illum') and not hero and not ints.get('F_TRANSLUCENT')


def stops_snow(ob, mat):
    """Whether snow doesn't fall through it. Compared at 3,800 points of the game's Midtown with snow on and off: it
    lies under signs, trees and ropes, but not under lightmapped surfaces or the black lids over closed spaces."""
    if 'nosnowocclusion' in mat.name:
        return False
    return '_LIGHTMAP_UV' in ob.data.attributes or vmat_dict(mat).get('ShaderName') == 'generic.vfx'


def height_map(objects, mats, area):
    """The highest surface over each texel's centre in game units, [y, x] from the area's lowest corner; -1e6 where
    there is none. mats: the materials that may stop snow."""
    (x0, y0), (x1, y1) = area
    scale = np.array([TEXELS / (x1 - x0), TEXELS / (y1 - y0)])
    out = np.full(TEXELS * TEXELS, -1e6, np.float32)
    for ob in objects:
        me = ob.data
        blocking = np.array([m in mats and stops_snow(ob, m) for m in me.materials] or [False])
        if not blocking.any() or not len(me.polygons):
            continue
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        m = np.array(ob.matrix_world)
        co = to_source(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]) / UNIT
        co[:, :2] = (co[:, :2] - (x0, y0)) * scale - 0.5
        verts = np.empty(len(me.loops), np.int32)
        me.attributes['.corner_vert'].data.foreach_get('value', verts)
        if len(me.loops) == 3 * len(me.polygons):
            tris = verts.reshape(-1, 3)
            faces = np.arange(len(tris))
        else:
            me.calc_loop_triangles()
            loops = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get('loops', loops)
            tris = verts[loops].reshape(-1, 3)
            faces = np.empty(len(tris), np.int32)
            me.loop_triangles.foreach_get('polygon_index', faces)
        if not blocking.all():
            index = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get('material_index', index)
            tris = tris[blocking[np.minimum(index, len(blocking) - 1)][faces]]
        for start in range(0, len(tris), 1 << 18):
            draw(out, co[tris[start:start + (1 << 18)]])
    return out.reshape(TEXELS, TEXELS)


def draw(out, tri, budget=1 << 22):
    """Rasterizes triangles [n, 3, xyz], x and y in texels with centres on whole numbers, into the maximum of z."""
    low = np.maximum(np.ceil(tri[:, :, :2].min(1)), 0).astype(np.int64)
    high = np.minimum(np.floor(tri[:, :, :2].max(1)), TEXELS - 1).astype(np.int64)
    size = high - low + 1
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = np.flatnonzero((size > 0).all(1) & (np.abs(area) > 1e-9))
    count = size[keep, 0] * size[keep, 1]
    # split where the texels to test pass the budget
    ends = np.searchsorted(np.cumsum(count), np.arange(budget, count.sum() + budget, budget)) + 1
    for part in np.split(np.arange(len(keep)), np.unique(np.minimum(ends, len(keep)))):
        if not len(part):
            continue
        t, n = keep[part], count[part]
        t = np.repeat(t, n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        x, y = low[t, 0] + k % size[t, 0], low[t, 1] + k // size[t, 0]
        px, py = x - a[t, 0], y - a[t, 1]
        u = (px * (c[t, 1] - a[t, 1]) - py * (c[t, 0] - a[t, 0])) / area[t]
        v = (py * (b[t, 0] - a[t, 0]) - px * (b[t, 1] - a[t, 1])) / area[t]
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        t, u, v = t[inside], u[inside], v[inside]
        z = a[t, 2] + u * (b[t, 2] - a[t, 2]) + v * (c[t, 2] - a[t, 2])
        np.maximum.at(out, y[inside] * TEXELS + x[inside], z.astype(np.float32))


def save_heights(heights, path):
    """Four texels to a pixel (this one, right, above, above right), so the shader's 4x4 filter takes 4 lookups."""
    from map_probes import save_image
    padded = np.pad(heights, ((0, 1), (0, 1)), mode='edge')
    return save_image('snow_heights', np.stack([padded[:-1, :-1], padded[:-1, 1:], padded[1:, :-1], padded[1:, 1:]], -1),
                      path)


def smoothstep(g, lo, hi, x):
    n = g.node('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP')
    for socket, value in zip(n.inputs, (x, lo, hi)):
        g.put(socket, value)
    return n.outputs[0]


def lerp(g, a, b, f):
    n = g.node('ShaderNodeMix', data_type='FLOAT')
    for socket, value in zip(n.inputs, (f, None, a, b)):
        if value is not None:
            g.put(socket, value)
    return n.outputs[0]


def open_to_sky(g, heights, position, normal, area):
    """The share of a 3x3 bilinear filter around the point with nothing above it, as the game's comparison sampler."""
    (x0, y0), (x1, y1) = area
    nx, ny, nz = g.split(normal)
    lift = g.math('MULTIPLY', g.math('SUBTRACT', 1.0, nz, clamp=True), NORMAL_OFFSET)
    x, y, z = g.split(g.vec('ADD', position, g.vec('SCALE', normal, lift)))
    texel = ((x1 - x0) / TEXELS, (y1 - y0) / TEXELS)
    # texel coordinates of the filter's lowest corner
    at = [g.math('SUBTRACT', g.math('DIVIDE', g.math('SUBTRACT', p, o), t), 1.5)
          for p, o, t in ((x, x0, texel[0]), (y, y0, texel[1]))]
    cell = [g.math('FLOOR', a) for a in at]
    frac = [g.math('SUBTRACT', a, c) for a, c in zip(at, cell)]
    weights = [(g.math('SUBTRACT', 1.0, f), g.math('SUBTRACT', 2.0, f), g.math('ADD', 1.0, f), f) for f in frac]
    # the surface's own height at each texel, so a slope doesn't shade itself
    flat = g.math('MULTIPLY', g.math('SUBTRACT', nz, 0.3), 1 / 0.3, clamp=True)
    rise = [g.math('MULTIPLY', g.math('DIVIDE', g.math('MULTIPLY', n, -t), g.math('MAXIMUM', nz, 0.3)), flat)
            for n, t in ((nx, texel[0]), (ny, texel[1]))]
    base = g.math('ADD', z, BIAS)
    total = None
    for j in (0, 2):
        for i in (0, 2):
            uv = g.combine(g.math('DIVIDE', g.math('ADD', cell[0], i + 0.5), TEXELS),
                           g.math('DIVIDE', g.math('ADD', cell[1], j + 0.5), TEXELS), 0.0)
            tex = g.node('ShaderNodeTexImage', image=heights, interpolation='Closest', extension='EXTEND')
            g.put(tex.inputs['Vector'], uv)
            found = (*g.split(tex.outputs['Color']), tex.outputs['Alpha'])
            for k, height in enumerate(found):
                a, b = i + k % 2, j + k // 2
                ox = g.math('SUBTRACT', a - 1.0, frac[0])
                oy = g.math('SUBTRACT', b - 1.0, frac[1])
                here = g.math('ADD', base, g.math('ADD', g.math('MULTIPLY', rise[0], ox),
                                                  g.math('MULTIPLY', rise[1], oy)))
                clear = g.math('GREATER_THAN', here, height)
                part = g.math('MULTIPLY', clear, g.math('MULTIPLY', weights[0][a], weights[1][b]))
                total = part if total is None else g.math('ADD', total, part)
    return g.math('DIVIDE', total, 16.0)


def snow_group(anchor, heights, textures, area):
    """Node group: Base Color, Roughness, Metallic, Normal -> the same with the snow over them, and what is left of a
    decal's Alpha."""
    images = {k: cached_image(p) for k, p in textures.items()}

    def tiled(g, name, xy, size):
        n = g.node('ShaderNodeTexImage', image=images[name], interpolation='Linear', extension='REPEAT')
        g.put(n.inputs['Vector'], g.vec('SCALE', xy, 1 / size))
        return n.outputs

    def build(g, color, roughness, metallic, normal, alpha):
        geometry = g.node('ShaderNodeNewGeometry').outputs
        px, py, pz = g.split(g.vec('SCALE', g.node('ShaderNodeTexCoord', object=anchor).outputs['Object'], 1 / UNIT))
        # Source's axes: Blender (x, y, z) is Source (-y, x, z)
        position = g.combine(g.math('MULTIPLY', py, -1.0), px, pz)

        def source_axes(v):
            v = g.split(v)
            return g.combine(g.math('MULTIPLY', v[1], -1.0), v[0], v[2])
        face, smooth = source_axes(geometry['True Normal']), source_axes(geometry['Normal'])
        detail = source_axes(g.vec('NORMALIZE', normal))
        cone = smoothstep(g, cos_deg(NORMAL_CONE), cos_deg(0.75 * NORMAL_CONE), g.vec('DOT_PRODUCT', smooth, face))
        up = g.vec('NORMALIZE', g.vec('ADD', face, g.vec('SCALE', g.vec('SUBTRACT', smooth, face), cone)))

        slope = smoothstep(g, cos_deg(SLOPE), cos_deg(0.6 * SLOPE), g.split(up)[2])
        wall = g.math('SUBTRACT', 1.0, smoothstep(g, math.sin(math.radians(0.5 * WALL_ANGLE)),
                                                  math.sin(math.radians(WALL_ANGLE)),
                                                  g.math('ABSOLUTE', g.split(face)[2])))
        along = g.vec('SUBTRACT', detail, g.vec('SCALE', face, g.vec('DOT_PRODUCT', detail, face)))
        boosted = g.vec('NORMALIZE', g.vec('ADD', detail, g.vec('SCALE', along, NORMAL_DETAIL_BOOST - 1)))
        ledge = g.math('MULTIPLY', wall, smoothstep(g, cos_deg(WALL_SLOPE), cos_deg(WALL_SLOPE * 2 / 3),
                                                    g.split(boosted)[2]))
        cover = g.math('MULTIPLY', g.math('MAXIMUM', slope, ledge), open_to_sky(g, heights, position, up, area))
        cover = g.math('MULTIPLY', cover, g.math('LESS_THAN', pz, MAX_HEIGHT))

        noise = g.split(tiled(g, 'depth', position, DEPTH_SCALE)['Color'])[0]
        noise = g.math('ADD', g.math('MULTIPLY', noise, DEPTH_CONTRAST),
                       0.5 - 0.5 * DEPTH_CONTRAST + DEPTH_BRIGHTNESS, clamp=True)
        depth = g.math('MULTIPLY', g.math('MULTIPLY', cover, noise), MAX_DEPTH / SLUSH_DEPTH, clamp=True)

        # snow where the depth passes the slush texture's height, a border of slush to both sides of that
        soft = SLUSH_SOFTNESS
        height = g.split(tiled(g, 'slush', position, SLUSH_SIZE)['Color'])[0]
        level = g.math('ADD', g.math('MULTIPLY', g.math('SUBTRACT', 1.0, height), 1 - 2 * soft), soft)
        snow = g.math('MAXIMUM', smoothstep(g, -soft, soft, g.math('SUBTRACT', depth, level)),
                      g.math('GREATER_THAN', depth, 0.9999))
        thin = g.math('LESS_THAN', depth, level)
        edge, middle = [], []
        for sign, width in ((-1, SLUSH_BORDER_WIDTH[0]), (1, SLUSH_BORDER_WIDTH[1])):
            limit = ('MAXIMUM', 0.0001) if sign < 0 else ('MINIMUM', 0.9999)
            edge.append(g.math(limit[0], g.math('ADD', level, sign * width), limit[1]))
            middle.append(g.math(limit[0], g.math('ADD', level, sign * width / 2), limit[1]))
        edge, middle = lerp(g, edge[1], edge[0], thin), lerp(g, middle[1], middle[0], thin)
        blend = lerp(g, SLUSH_BORDER_SOFTNESS[1], SLUSH_BORDER_SOFTNESS[0], thin)
        # a smoothstep from the border's edge to the level, whichever is higher
        t = g.math('DIVIDE', g.math('SUBTRACT', depth, lerp(g, middle, edge, blend)),
                   g.math('SUBTRACT', lerp(g, middle, level, blend), lerp(g, middle, edge, blend)), clamp=True)
        border = g.math('MULTIPLY', g.math('MULTIPLY', t, t), g.math('SUBTRACT', 3.0, g.math('MULTIPLY', t, 2.0)))
        amount = g.math('ADD', snow, g.math('MULTIPLY', border, g.math('SUBTRACT', 1.0, snow)), clamp=True)
        white = g.math('DIVIDE', g.math('MULTIPLY', snow, g.math('SUBTRACT', 1.0, border)),
                       g.math('MAXIMUM', amount, 0.0001))
        amount = g.math('MULTIPLY', amount, g.math('GREATER_THAN', cover, 0.0))

        bumps = tiled(g, 'normal', position, TEXTURE_SIZE)
        bx, by, _ = g.split(g.vec('SUBTRACT', g.vec('SCALE', bumps['Color'], 2.0), (1.0, 1.0, 1.0)))
        # the texture's x and y along the world's, in Blender's axes
        top = g.vec('NORMALIZE', g.vec('ADD', geometry['Normal'],
                                       g.vec('SCALE', g.combine(by, g.math('MULTIPLY', bx, -1.0), 0.0), white)))
        return (g.mix('MIX', color, g.mix('MIX', SLUSH_COLOR + (1.0,), SNOW_COLOR + (1.0,), white), amount),
                lerp(g, roughness, lerp(g, SLUSH_ROUGHNESS, bumps['Alpha'], white), amount),
                g.math('MULTIPLY', metallic, g.math('SUBTRACT', 1.0, amount)),
                g.vec('NORMALIZE', g.vec('ADD', g.vec('SCALE', normal, g.math('SUBTRACT', 1.0, amount)),
                                         g.vec('SCALE', top, amount))),
                g.math('MULTIPLY', alpha, g.math('SUBTRACT', 1.0, amount)))

    sockets = [('Base Color', 'Color'), ('Roughness', 'Float'), ('Metallic', 'Float'), ('Normal', 'Vector'),
               ('Alpha', 'Float')]
    return node_group('Deadlock snow', sockets, sockets, build)


def add_snow(mat, group, decal=False):
    """Puts the group in front of the material's shader; a decal only fades out. Goes before
    add_baked_light, which reads the shader's inputs. False if the material isn't one Principled BSDF."""
    bsdf = surface_bsdf(mat)[2]
    if bsdf is None:
        return False
    g = Graph(mat.node_tree)
    node = g.node('ShaderNodeGroup', node_tree=group)
    node.location = bsdf.location.x - 220, bsdf.location.y
    for name in ('Alpha',) if decal else ('Base Color', 'Roughness', 'Metallic', 'Normal'):
        source = source_of(bsdf.inputs[name])
        if source is None and name == 'Normal':
            source = g.node('ShaderNodeNewGeometry').outputs['Normal']
        g.put(node.inputs[name], source if source is not None else bsdf.inputs[name].default_value)
        g.links.new(node.outputs[name], bsdf.inputs[name])
    return True


def snow_cover(slug, anchor, objects, mats, kinds, textures, light_dir, hero=()):
    """The snow over the map's materials. Returns the number that got it."""
    if slug not in AREAS or anchor is None or set(textures) != set(TEXTURES):
        return 0
    kind = dict(zip(mats, kinds))
    heights = height_map(objects, {m for m in mats if takes_snow(m, kind[m])}, AREAS[slug])
    image = save_heights(heights, os.path.join(light_dir, 'snow_heights.exr'))
    group = snow_group(anchor, image, textures, AREAS[slug])
    decals = sum(add_snow(m, group, decal=True) for m in mats if kind[m] == 'overlay')
    return decals + sum(add_snow(m, group) for m in mats if takes_snow(m, kind[m], m in hero))
