"""Shader inputs worked out per texel of the mesh's uv layout with numpy, for node setups between the images and the
Principled BSDF that the game's pbr material can't run: colour tweaks, mix layers, Ucupaint stacks, decals
projected from other objects, vertex colours, other uv maps and Mapping nodes. Values are linear, as Blender's
shader nodes see them.

With an object, the mesh is rasterised into its active uv layout (Texels), so each texel knows its position,
normal, generated coordinates, uv maps and attributes. Nodes it can't follow (procedural textures, camera or window
coordinates) pass their first input of the same kind through; a Mix whose factor or B can't be followed keeps A, so
the layer under an unsupported one stays."""

import math
from dataclasses import dataclass

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
DEFAULT_SIZE = 1024  # texels of a map driven by geometry alone (vertex colours)
DILATE = 4  # texels each uv island is grown by, so filtering at its edge doesn't pick up the background
RASTER_CHUNK = 1 << 23  # candidate texels per rasteriser step
LUT = 1024  # samples of a Color Ramp or curve
SOCKET_KIND = {'VALUE': 'f', 'INT': 'f', 'BOOLEAN': 'f', 'RGBA': 'c', 'VECTOR': 'v'}


class Unsupported(Exception):
    pass


@dataclass
class Value:
    """kind 'f' (scalar: () or (h, w)), 'c' (colour) or 'v' (vector): (3,) or (h, w, 3). grid: the texel grid's
    own uv (an image of that size reads 1:1)."""
    data: np.ndarray
    kind: str
    grid: bool = False

    @property
    def spatial(self):
        return self.data.ndim == (2 if self.kind == 'f' else 3)


def _const(x, kind):
    return Value(np.asarray(x, np.float32), kind)


def _as(v, kind):
    if v.kind == kind or (v.kind != 'f' and kind != 'f'):
        return v if v.kind == kind else Value(v.data, kind, v.grid)
    if kind == 'f':
        return Value((v.data @ LUMA) if v.kind == 'c' else v.data.mean(axis=-1), 'f')
    return Value(np.repeat(v.data[..., None], 3, axis=-1), kind)


def _w(v):
    """A scalar shaped to multiply a colour or vector."""
    return v.data[..., None] if v.data.ndim else v.data


def _srgb_to_linear(c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _np(m):
    return np.array([list(row) for row in m], np.float64)


def rgb_to_hsv(c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0)
    safe = np.where(d > 0, d, 1)
    h = np.where(mx == r, (g - b) / safe, np.where(mx == g, 2 + (b - r) / safe, 4 + (r - g) / safe))
    h = np.where(d > 0, (h / 6) % 1.0, 0)
    return np.stack([h, s, mx], axis=-1)


def hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = (np.floor(h * 6) % 6).astype(int)
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def blend(mode, fac, a, b):
    """Blender's ramp_blend: colour b over a by fac (shaped to broadcast against a)."""
    m = 1 - fac
    if mode == 'ADD':
        return a + fac * b
    if mode == 'MULTIPLY':
        return a * (m + fac * b)
    if mode == 'SUBTRACT':
        return a - fac * b
    if mode == 'SCREEN':
        return 1 - (m + fac * (1 - b)) * (1 - a)
    if mode == 'DIVIDE':
        return np.where(b != 0, m * a + fac * a / np.where(b != 0, b, 1), a)
    if mode == 'DIFFERENCE':
        return m * a + fac * np.abs(a - b)
    if mode == 'EXCLUSION':
        return np.maximum(m * a + fac * (a + b - 2 * a * b), 0)
    if mode == 'DARKEN':
        return m * a + fac * np.minimum(a, b)
    if mode == 'LIGHTEN':
        return m * a + fac * np.maximum(a, b)
    if mode == 'OVERLAY':
        return np.where(a < 0.5, a * (m + 2 * fac * b), 1 - (m + 2 * fac * (1 - b)) * (1 - a))
    if mode == 'SOFT_LIGHT':
        screen = 1 - (1 - b) * (1 - a)
        return m * a + fac * ((1 - a) * b * a + a * screen)
    if mode == 'LINEAR_LIGHT':
        return a + fac * (2 * b - 1)
    if mode == 'DODGE':
        return np.where(a != 0, np.where(1 - fac * b > 0, a / np.maximum(1 - fac * b, 1e-12), 1), a)
    if mode == 'BURN':
        tmp = m + fac * b
        return np.where(tmp > 0, np.clip(1 - (1 - a) / np.maximum(tmp, 1e-12), 0, 1), 0)
    if mode in ('HUE', 'SATURATION', 'VALUE', 'COLOR'):
        shape = np.broadcast_shapes(np.shape(a), np.shape(b), np.shape(fac))
        a, b = np.broadcast_to(a, shape), np.broadcast_to(b, shape)
        fac = np.broadcast_to(fac, shape[:-1] + (1,))
        m = 1 - fac
        f = fac[..., 0]
        ha, hb = rgb_to_hsv(a), rgb_to_hsv(b)
        out = ha.copy()
        if mode == 'VALUE':
            out[..., 2] = (1 - f) * ha[..., 2] + f * hb[..., 2]
            return hsv_to_rgb(out)
        if mode == 'SATURATION':
            out[..., 1] = np.where(ha[..., 1] != 0, (1 - f) * ha[..., 1] + f * hb[..., 1], ha[..., 1])
            return hsv_to_rgb(out)
        out[..., 0] = hb[..., 0]
        if mode == 'COLOR':
            out[..., 1] = hb[..., 1]
        mixed = m * a + fac * hsv_to_rgb(out)
        return np.where(hb[..., 1:2] != 0, mixed, a)
    return m * a + fac * b


def _safe_div(a, b):
    return np.where(b != 0, a / np.where(b != 0, b, 1), 0)


MATH = {
    'ADD': lambda a, b, c: a + b, 'SUBTRACT': lambda a, b, c: a - b, 'MULTIPLY': lambda a, b, c: a * b,
    'DIVIDE': lambda a, b, c: _safe_div(a, b), 'MULTIPLY_ADD': lambda a, b, c: a * b + c,
    'POWER': lambda a, b, c: np.where(a >= 0, np.power(np.abs(a), b), np.where(b == np.round(b),
                                                                                np.power(a, np.round(b)), 0)),
    'LOGARITHM': lambda a, b, c: np.where((a > 0) & (b > 0), np.log(np.maximum(a, 1e-30)) /
                                          np.log(np.maximum(b, 1e-30)), 0),
    'SQRT': lambda a, b, c: np.sqrt(np.maximum(a, 0)), 'INVERSE_SQRT': lambda a, b, c: _safe_div(1, np.sqrt(
        np.maximum(a, 0))),
    'ABSOLUTE': lambda a, b, c: np.abs(a), 'EXPONENT': lambda a, b, c: np.exp(a),
    'MINIMUM': lambda a, b, c: np.minimum(a, b), 'MAXIMUM': lambda a, b, c: np.maximum(a, b),
    'LESS_THAN': lambda a, b, c: (a < b).astype(np.float32),
    'GREATER_THAN': lambda a, b, c: (a > b).astype(np.float32),
    'SIGN': lambda a, b, c: np.sign(a), 'COMPARE': lambda a, b, c: (np.abs(a - b) <= np.maximum(c, 1e-5)).astype(
        np.float32),
    'ROUND': lambda a, b, c: np.floor(a + 0.5), 'FLOOR': lambda a, b, c: np.floor(a),
    'CEIL': lambda a, b, c: np.ceil(a), 'TRUNC': lambda a, b, c: np.trunc(a), 'FRACT': lambda a, b, c: a - np.floor(a),
    'MODULO': lambda a, b, c: np.where(b != 0, np.fmod(a, np.where(b != 0, b, 1)), 0),
    'FLOORED_MODULO': lambda a, b, c: np.where(b != 0, a - np.floor(_safe_div(a, b)) * b, 0),
    'WRAP': lambda a, b, c: np.where(b - c != 0, a - (b - c) * np.floor(_safe_div(a - c, b - c)), c),
    'SNAP': lambda a, b, c: np.where(b != 0, np.floor(_safe_div(a, b)) * b, 0),
    'PINGPONG': lambda a, b, c: np.where(b != 0, np.abs((a - b) % (2 * np.where(b != 0, b, 1)) - b), 0),
    'SINE': lambda a, b, c: np.sin(a), 'COSINE': lambda a, b, c: np.cos(a), 'TANGENT': lambda a, b, c: np.tan(a),
    'ARCSINE': lambda a, b, c: np.arcsin(np.clip(a, -1, 1)), 'ARCCOSINE': lambda a, b, c: np.arccos(np.clip(a, -1, 1)),
    'ARCTANGENT': lambda a, b, c: np.arctan(a), 'ARCTAN2': lambda a, b, c: np.arctan2(a, b),
    'RADIANS': lambda a, b, c: np.radians(a), 'DEGREES': lambda a, b, c: np.degrees(a),
    'SMOOTH_MIN': lambda a, b, c: _smooth_min(a, b, c),
    'SMOOTH_MAX': lambda a, b, c: -_smooth_min(-a, -b, c),
}


def _smooth_min(a, b, c):
    h = np.maximum(c - np.abs(a - b), 0) / np.where(c != 0, c, 1)
    return np.where(c != 0, np.minimum(a, b) - h * h * h * c / 6, np.minimum(a, b))


def _wrap(i, n, extension):
    if extension == 'REPEAT':
        return i % n
    if extension == 'MIRROR':
        i = i % (2 * n)
        return np.where(i >= n, 2 * n - 1 - i, i)
    return np.clip(i, 0, n - 1)


def sample(px, uv, extension='REPEAT', closest=False):
    """px (H, W, 4) top row first, read at uv (..., 2+) like an Image Texture node (bilinear or closest)."""
    h, w = px.shape[:2]
    u, v = uv[..., 0], uv[..., 1]
    x, y = u * w - 0.5, (1 - v) * h - 0.5
    if closest:
        out = px[_wrap(np.floor(y + 0.5).astype(np.int64), h, extension),
                 _wrap(np.floor(x + 0.5).astype(np.int64), w, extension)]
    else:
        x0, y0 = np.floor(x), np.floor(y)
        fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
        x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
        xa, xb = _wrap(x0, w, extension), _wrap(x0 + 1, w, extension)
        ya, yb = _wrap(y0, h, extension), _wrap(y0 + 1, h, extension)
        out = ((px[ya, xa] * (1 - fx) + px[ya, xb] * fx) * (1 - fy) +
               (px[yb, xa] * (1 - fx) + px[yb, xb] * fx) * fy)
    if extension == 'CLIP':
        out = np.where(((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1))[..., None], out, 0)
    return out.astype(np.float32)


def grid_uv(shape):
    h, w = shape
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = 1 - (np.arange(h, dtype=np.float32) + 0.5) / h
    out = np.zeros((h, w, 3), np.float32)
    out[..., 0], out[..., 1] = u[None, :], v[:, None]
    return out


class Texels:
    """A mesh rasterised into its active uv layout at a size: per texel the loop triangle and barycentric weights
    (islands grown by DILATE texels), so any per-loop value can be read per texel. Values of the evaluated mesh as
    exported, in object space. slots: the material indices whose faces count (each material has its own uv
    space; islands of other materials overlap it)."""

    def __init__(self, obj, depsgraph, shape, slots=None):
        self.shape, self.slots = shape, slots
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            self._read(obj, mesh)
        finally:
            evaluated.to_mesh_clear()
        self.world = _np(evaluated.matrix_world)
        self._cache = {}
        self._raster()

    def _read(self, obj, mesh):
        mesh.calc_loop_triangles()
        nt, nl, nv = len(mesh.loop_triangles), len(mesh.loops), len(mesh.vertices)
        self.tris = np.empty(nt * 3, np.int32)
        mesh.loop_triangles.foreach_get('loops', self.tris)
        self.tris = self.tris.reshape(nt, 3)
        if self.slots is not None:
            mat = np.empty(nt, np.int32)
            mesh.loop_triangles.foreach_get('material_index', mat)
            self.tris = self.tris[np.isin(mat, list(self.slots))]
        lv = np.empty(nl, np.int32)
        mesh.loops.foreach_get('vertex_index', lv)
        co = np.empty(nv * 3, np.float32)
        mesh.vertices.foreach_get('co', co)
        co = co.reshape(nv, 3)
        normals = np.empty(nl * 3, np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
        self.loops = {'position': co[lv], 'normal': normals.reshape(nl, 3)}
        self.uv_maps = {}
        for layer in mesh.uv_layers:
            uv = np.empty(nl * 2, np.float32)
            layer.uv.foreach_get('vector', uv)
            self.uv_maps[layer.name] = np.concatenate([uv.reshape(nl, 2), np.zeros((nl, 1), np.float32)], axis=1)
        active = mesh.uv_layers.active
        render = next((layer for layer in mesh.uv_layers if layer.active_render), active)
        self.active_uv = active.name if active else None
        self.render_uv = render.name if render else None
        self.attributes = {}
        for attr in mesh.attributes:
            if attr.domain not in ('POINT', 'CORNER') or attr.name.startswith('.'):
                continue
            n = nv if attr.domain == 'POINT' else nl
            if attr.data_type in ('FLOAT_COLOR', 'BYTE_COLOR'):
                buf = np.empty(n * 4, np.float32)
                attr.data.foreach_get('color', buf)
                buf = buf.reshape(n, 4)
            elif attr.data_type in ('FLOAT_VECTOR', 'FLOAT2'):
                k = 3 if attr.data_type == 'FLOAT_VECTOR' else 2
                buf = np.empty(n * k, np.float32)
                attr.data.foreach_get('vector', buf)
                buf = np.concatenate([buf.reshape(n, k), np.zeros((n, 4 - k), np.float32)], axis=1)
            elif attr.data_type in ('FLOAT', 'INT', 'BOOLEAN', 'INT8'):
                buf = np.empty(n, np.float32)
                attr.data.foreach_get('value', buf)
                buf = np.repeat(buf[:, None], 4, axis=1)
                buf[:, 3] = 1
            else:
                continue
            self.attributes[attr.name] = buf[lv] if attr.domain == 'POINT' else buf
        colors = mesh.color_attributes
        self.active_color = colors.active_color.name if colors.active_color else None
        self.render_color = colors[colors.render_color_index].name if 0 <= colors.render_color_index < len(
            colors) else self.active_color
        original = obj.data
        if len(original.vertices) == nv:
            orco = np.empty(nv * 3, np.float32)
            original.vertices.foreach_get('co', orco)
            orco = orco.reshape(nv, 3)
        else:
            orco = co
        loc, size = np.array(original.texspace_location), np.array(original.texspace_size)
        size = np.where(size != 0, size, 1)
        self.loops['generated'] = ((orco - (loc - size)) / (2 * size))[lv].astype(np.float32)

    def _raster(self):
        h, w = self.shape
        tri = np.full(h * w, -1, np.int32)
        bary = np.zeros((h * w, 3), np.float32)
        uv = self.uv_maps.get(self.active_uv)
        if uv is not None and len(self.tris):
            p = uv[self.tris][..., :2].astype(np.float64)
            tile = np.floor(p.min(axis=1, keepdims=True))
            p -= tile  # tiles past 0..1 repeat
            x, y = p[..., 0] * w, (1 - p[..., 1]) * h
            x0 = np.clip(np.ceil(x.min(1) - 0.5), 0, w - 1).astype(np.int64)
            x1 = np.clip(np.floor(x.max(1) - 0.5), 0, w - 1).astype(np.int64)
            y0 = np.clip(np.ceil(y.min(1) - 0.5), 0, h - 1).astype(np.int64)
            y1 = np.clip(np.floor(y.max(1) - 0.5), 0, h - 1).astype(np.int64)
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
            ok = (bw > 0) & (bh > 0) & (np.abs(area) > 1e-12)
            idx_all = np.nonzero(ok)[0]
            counts_all = (bw * bh)[idx_all]
            ends = np.cumsum(counts_all)
            start = 0
            while start < len(idx_all):
                base = ends[start - 1] if start else 0
                stop = max(int(np.searchsorted(ends, base + RASTER_CHUNK, side='right')), start + 1)
                ids, counts = idx_all[start:stop], counts_all[start:stop]
                t = np.repeat(ids, counts)
                offs = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
                cx = x0[t] + offs % bw[t]
                cy = y0[t] + offs // bw[t]
                px, py = cx + 0.5, cy + 0.5
                xs, ys, a = x[t], y[t], area[t]
                w0 = ((xs[:, 1] - px) * (ys[:, 2] - py) - (xs[:, 2] - px) * (ys[:, 1] - py)) / a
                w1 = ((xs[:, 2] - px) * (ys[:, 0] - py) - (xs[:, 0] - px) * (ys[:, 2] - py)) / a
                w2 = 1 - w0 - w1
                inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                flat = (cy * w + cx)[inside]
                tri[flat] = t[inside]
                bary[flat] = np.stack([w0, w1, w2], axis=1)[inside]
                start = stop
        tri, bary = tri.reshape(h, w), bary.reshape(h, w, 3)
        tiles = tile[:, 0].astype(np.float32) if uv is not None and len(self.tris) else np.zeros((1, 2), np.float32)
        for _ in range(DILATE):
            empty = tri < 0
            if not empty.any() or empty.all():
                break
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                rt = np.roll(tri, (dy, dx), axis=(0, 1))
                fill = empty & (rt >= 0)
                if fill.any():
                    tri[fill] = rt[fill]
                    bary[fill] = np.roll(bary, (dy, dx), axis=(0, 1))[fill]
                    empty &= ~fill
        self.tri, self.bary, self.covered = tri, bary, tri >= 0
        self.tile = np.where(self.covered[..., None], tiles[np.maximum(tri, 0)], 0).astype(np.float32)

    def per_loop(self, values):
        """(h, w, k) of a per-loop (n, k) array, 0 where no triangle reaches."""
        t = np.maximum(self.tri, 0)
        corner = values[self.tris]  # (nt, 3, k)
        out = sum(self.bary[..., i:i + 1] * corner[t, i] for i in range(3))
        out[~self.covered] = 0
        return out.astype(np.float32)

    def get(self, key):
        if key not in self._cache:
            if key == 'world':
                pos = self.loops['position'].astype(np.float64)
                values = (pos @ self.world[:3, :3].T + self.world[:3, 3]).astype(np.float32)
            elif key.startswith('uv:'):
                values = self.uv_maps.get(key[3:])
            elif key.startswith('attr:'):
                values = self.attributes.get(key[5:])
            else:
                values = self.loops[key]
            if values is None:
                raise Unsupported(key)
            self._cache[key] = self.per_loop(values)
        return self._cache[key]


def images_upstream(sock, seen=None):
    """Every image an input can read (through groups)."""
    seen = set() if seen is None else seen
    out = []
    if not sock.is_linked:
        return out
    node = sock.links[0].from_node
    if node in seen:
        return out
    seen.add(node)
    if node.type == 'TEX_IMAGE' and node.image is not None:
        out.append(node.image)
    if node.type == 'GROUP' and node.node_tree:
        for n in node.node_tree.nodes:
            if n.type == 'GROUP_OUTPUT':
                for s in n.inputs:
                    out += images_upstream(s, seen)
    if node.type == 'GROUP_INPUT':
        return out  # the outer inputs are walked from the group node itself
    for s in node.inputs:
        out += images_upstream(s, seen)
    return out


class Material:
    """Evaluates one material's inputs. load_image: bpy image -> (h, w, 4) float32 stored values, top row first
    (already shrunk to the size to use). texels: shape -> Texels of the object (None: uv-only)."""

    def __init__(self, load_image, max_size, texels=None, uv_names=(None, None)):
        self.load_image, self.max_size = load_image, max_size
        self.texels_for = texels
        self.active_uv, self.render_uv = uv_names  # the exported layout's uv map, the one images read by default
        self._texels = {}
        self._images = {}
        self.approximate = False  # some node was passed through or a Mix kept A: not what Blender shows

    def image(self, image, tile=None):
        key = (image.name, tile)
        if key not in self._images:
            px = self.load_image(image) if tile is None else self.load_image(image, tile)
            if px is not None:
                px = px.copy()
                if not image.is_float and image.colorspace_settings.name.lower() in ('srgb', 'srgb (legacy)'):
                    px[..., :3] = _srgb_to_linear(px[..., :3])
            self._images[key] = px
        return self._images[key]

    def tiles(self, image):
        """A UDIM image's tiles that could be read: {number: pixels}."""
        out = {t.number: self.image(image, t.number) for t in image.tiles}
        return {n: px for n, px in out.items() if px is not None}

    def shape_for(self, sock):
        sizes = []
        for image in images_upstream(sock):
            if image.size[0] > 0 and image.size[1] > 0:
                w, h = image.size
                while max(w, h) > self.max_size:
                    w, h = max(w // 2, 1), max(h // 2, 1)
                sizes.append((h, w))
        return max(sizes, key=lambda s: s[0] * s[1]) if sizes else (DEFAULT_SIZE, DEFAULT_SIZE)

    def texels(self, shape):
        if self.texels_for is None:
            raise Unsupported('no mesh to read geometry from')
        if shape not in self._texels:
            self._texels[shape] = self.texels_for(shape)
            if self._texels[shape] is None:
                raise Unsupported('no mesh to read geometry from')
        return self._texels[shape]

    def evaluate(self, sock, kind):
        """The input as an (h, w[, 3]) image or a constant of kind 'f' or 'c', or None when it can't be followed."""
        try:
            v = Evaluator(self, self.shape_for(sock)).socket(sock)
        except Unsupported:
            self.approximate = True
            return None
        return np.asarray(_as(v, kind).data, np.float32)


class Evaluator:
    def __init__(self, material, shape):
        self.material, self.shape = material, shape

    def socket(self, sock, groups=()):
        """The Value at an input socket, in the socket's kind."""
        kind = SOCKET_KIND.get(sock.type, 'c')
        if not sock.is_linked or sock.links[0].is_muted:
            return self._default(sock, kind)
        return _as(self.output(sock.links[0].from_socket, groups), kind)

    def _default(self, sock, kind):
        v = getattr(sock, 'default_value', 0.0)
        if hasattr(v, '__len__'):
            return _const(list(v)[:3], kind if kind != 'f' else 'c')
        return _const(float(v), 'f')

    def _input(self, node, name, groups, nth=0):
        found = [s for s in node.inputs if s.enabled and name in (s.name, s.identifier)]
        if len(found) <= nth:
            raise Unsupported(f'{node.name}: no input {name}')
        return self.socket(found[nth], groups)

    def _uv(self, name=None):
        """The texel's coordinates in a uv map (None: the one Blender reads by default)."""
        m = self.material
        name = name or m.render_uv
        if name is None or name == m.active_uv or m.texels_for is None:
            return Value(grid_uv(self.shape), 'v', grid=True)
        return Value(m.texels(self.shape).get('uv:' + name), 'v')

    def output(self, out, groups):
        node = out.node
        if node.mute:
            return self._pass(node, out, groups)
        kind = node.type
        if kind == 'REROUTE':
            return self.socket(node.inputs[0], groups)
        if kind == 'GROUP_INPUT':
            if not groups:
                raise Unsupported('group input outside a group')
            outer = groups[-1]
            index = list(node.outputs).index(out)
            if index >= len(outer.inputs):
                raise Unsupported(node.name)
            return self.socket(outer.inputs[index], groups[:-1])
        if kind == 'GROUP':
            tree = node.node_tree
            gout = next((n for n in tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output), None) \
                if tree else None
            inner = next((s for s in gout.inputs if s.identifier == out.identifier), None) if gout else None
            if inner is None:
                raise Unsupported(node.name)
            return self.socket(inner, groups + (node,))
        handler = getattr(self, '_' + kind.lower(), None)
        if handler is not None:
            try:
                return handler(node, out, groups)
            except Unsupported:
                pass
        return self._pass(node, out, groups)

    def _pass(self, node, out, groups):
        """A node it can't follow (or a muted one): its first linked input of the output's kind, as if it weren't
        there."""
        if not node.mute:
            self.material.approximate = True
        want = SOCKET_KIND.get(out.type, 'c')
        for s in node.inputs:
            if s.enabled and s.is_linked and SOCKET_KIND.get(s.type) == want:
                return self.socket(s, groups)
        raise Unsupported(node.name)

    def _tex_image(self, node, out, groups):
        image = node.image
        if image is None or image.size[0] <= 0 or node.projection != 'FLAT':
            raise Unsupported(node.name)
        vec = self.socket(node.inputs['Vector'], groups) if node.inputs['Vector'].is_linked else self._uv()
        if image.source == 'TILED':
            got = self._tiled(image, vec, node.interpolation == 'Closest')
            return Value(got[..., 3], 'f') if out.name == 'Alpha' else Value(got[..., :3], 'c')
        px = self.material.image(image)
        if vec.grid and px.shape[:2] == tuple(self.shape):
            got = px
        else:
            uv = vec.data if vec.spatial else np.broadcast_to(vec.data, tuple(self.shape) + (3,))
            got = sample(px, uv, node.extension, node.interpolation == 'Closest')
        if out.name == 'Alpha':
            return Value(got[..., 3], 'f')
        return Value(got[..., :3], 'c')

    def _tiled(self, image, vec, closest):
        """A UDIM image read per texel from the tile its uv falls in (1001 + u + 10 v); missing tiles are black."""
        uv = vec.data if vec.spatial else np.broadcast_to(vec.data, tuple(self.shape) + (3,))
        if vec.grid and self.material.texels_for is not None:
            # the layout grid is the uv folded into 0..1 per triangle: put back the tile each texel came from
            offset = self.material.texels(self.shape).tile
            uv = uv.copy()
            uv[..., :2] += offset
        number = 1001 + np.floor(uv[..., 0]).astype(np.int64) + 10 * np.floor(uv[..., 1]).astype(np.int64)
        got = np.zeros(uv.shape[:-1] + (4,), np.float32)
        for n, px in self.material.tiles(image).items():
            inside = number == n
            if inside.any():
                got[inside] = sample(px, uv[inside], 'REPEAT', closest)
        return got

    def _uvmap(self, node, out, groups):
        return self._uv(node.uv_map or None)

    def _tex_coord(self, node, out, groups):
        if out.name == 'UV':
            return self._uv()
        texels = self.material.texels(self.shape)
        if out.name == 'Object':
            if node.object is None:
                return Value(texels.get('position'), 'v')
            inv = np.linalg.inv(_np(node.object.matrix_world))
            world = texels.get('world').astype(np.float64)
            return Value((world @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32), 'v')
        if out.name == 'Generated':
            return Value(texels.get('generated'), 'v')
        if out.name == 'Normal':
            return Value(texels.get('normal'), 'v')
        raise Unsupported(f'{node.name}: {out.name} coordinates')

    def _new_geometry(self, node, out, groups):
        texels = self.material.texels(self.shape)
        key = {'Position': 'world', 'Normal': 'normal'}.get(out.name)
        if key is None:
            raise Unsupported(f'{node.name}: {out.name}')
        data = texels.get(key)
        if key == 'normal':
            n = data.astype(np.float64) @ np.linalg.inv(texels.world[:3, :3])
            data = (n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)).astype(np.float32)
        return Value(data, 'v')

    def _attribute_values(self, name):
        texels = self.material.texels(self.shape)
        if name in texels.uv_maps:
            return texels.get('uv:' + name)
        data = texels.get('attr:' + name)
        return data

    def _attribute(self, node, out, groups):
        if node.attribute_type != 'GEOMETRY':
            raise Unsupported(node.name)
        data = self._attribute_values(node.attribute_name)
        if out.name == 'Alpha':
            return Value(data[..., 3], 'f') if data.shape[-1] == 4 else _const(1.0, 'f')
        rgb = data[..., :3]
        if out.name == 'Fac':
            return Value(rgb.mean(axis=-1), 'f')
        return Value(rgb, 'v' if out.name == 'Vector' else 'c')

    def _vertex_color(self, node, out, groups):
        texels = self.material.texels(self.shape)
        name = node.layer_name or texels.render_color
        if not name:
            raise Unsupported(node.name)
        data = texels.get('attr:' + name)
        return Value(data[..., 3], 'f') if out.name == 'Alpha' else Value(data[..., :3], 'c')

    def _rgb(self, node, out, groups):
        return _const(list(out.default_value)[:3], 'c')

    def _ambient_occlusion(self, node, out, groups):
        # unoccluded: the game shades its own occlusion
        if out.name == 'AO':
            return _const(1.0, 'f')
        return self._input(node, 'Color', groups)

    def _value(self, node, out, groups):
        return _const(out.default_value, 'f')

    def _hue_sat(self, node, out, groups):
        col = self._input(node, 'Color', groups)
        hue, sat, val, fac = (self._input(node, n, groups) for n in ('Hue', 'Saturation', 'Value', 'Factor'))
        shape = np.broadcast_shapes(col.data.shape, *(_w(v).shape for v in (hue, sat, val, fac)))
        hsv = rgb_to_hsv(np.broadcast_to(col.data, shape))
        hsv[..., 0] = (hsv[..., 0] + hue.data + 0.5) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * sat.data, 0, 1)
        hsv[..., 2] = hsv[..., 2] * val.data
        f = _w(fac)
        return Value((1 - f) * col.data + f * hsv_to_rgb(hsv), 'c')

    def _mix(self, node, out, groups):
        dtype = node.data_type
        kind = {'RGBA': 'c', 'FLOAT': 'f', 'VECTOR': 'v'}.get(dtype)
        if kind is None:
            raise Unsupported(node.name)
        a = self._input(node, 'A', groups)
        try:
            if dtype == 'VECTOR' and node.factor_mode == 'NON_UNIFORM':
                fac = self._input(node, 'Factor', groups)
                fac = fac if fac.kind == 'v' else _as(fac, 'v')
                f = fac.data
            else:
                fac = _as(self._input(node, 'Factor', groups), 'f')
                f = _w(fac) if kind != 'f' else fac.data
            b = self._input(node, 'B', groups)
        except Unsupported:
            self.material.approximate = True
            return a
        if node.clamp_factor:
            f = np.clip(f, 0, 1)
        if kind == 'c':
            data = blend(node.blend_type, f, a.data, b.data)
            if node.clamp_result:
                data = np.clip(data, 0, 1)
        else:
            data = (1 - f) * a.data + f * b.data
        return Value(np.asarray(data, np.float32), kind)

    def _mix_rgb(self, node, out, groups):
        a = self._input(node, 'Color1', groups)
        try:
            fac = self._input(node, 'Fac', groups)
            b = self._input(node, 'Color2', groups)
        except Unsupported:
            self.material.approximate = True
            return a
        data = blend(node.blend_type, np.clip(_w(fac), 0, 1), a.data, b.data)
        return Value(np.clip(data, 0, 1) if node.use_clamp else np.asarray(data, np.float32), 'c')

    def _gamma(self, node, out, groups):
        col, g = self._input(node, 'Color', groups), self._input(node, 'Gamma', groups)
        return Value(np.where(col.data > 0, np.power(np.abs(col.data), _w(g)), col.data).astype(np.float32), 'c')

    def _invert(self, node, out, groups):
        col, fac = self._input(node, 'Color', groups), self._input(node, 'Fac', groups)
        f = _w(fac)
        return Value((1 - f) * col.data + f * (1 - col.data), 'c')

    def _bright_contrast(self, node, out, groups):
        col = self._input(node, 'Color', groups)
        bright, contrast = _w(self._input(node, 'Bright', groups)), _w(self._input(node, 'Contrast', groups))
        a = 1 + contrast
        return Value(np.maximum(a * col.data + bright - contrast * 0.5, 0), 'c')

    def _rgbtobw(self, node, out, groups):
        return _as(self.socket(node.inputs[0], groups), 'f')

    def _math(self, node, out, groups):
        op = MATH.get(node.operation)
        if op is None:
            raise Unsupported(node.name)
        ins = [s for s in node.inputs if s.enabled]
        vals = [self.socket(s, groups).data for s in ins] + [np.float32(0)] * (3 - len(ins))
        data = op(*vals[:3])
        if node.use_clamp:
            data = np.clip(data, 0, 1)
        return Value(np.asarray(data, np.float32), 'f')

    def _vect_math(self, node, out, groups):
        op = node.operation
        ins = [s for s in node.inputs if s.enabled]
        vecs = [self.socket(s, groups).data for s in ins if s.type == 'VECTOR']
        scale = next((self.socket(s, groups).data for s in ins if s.type == 'VALUE'), np.float32(1))
        a = vecs[0]
        b = vecs[1] if len(vecs) > 1 else np.zeros(3, np.float32)
        c = vecs[2] if len(vecs) > 2 else np.zeros(3, np.float32)
        dot = lambda x, y: (x * y).sum(axis=-1)  # noqa: E731
        length = lambda x: np.sqrt(dot(x, x))  # noqa: E731
        scalar = {'DOT_PRODUCT': lambda: dot(a, b), 'DISTANCE': lambda: length(a - b), 'LENGTH': lambda: length(a)}
        if op in scalar:
            return Value(np.asarray(scalar[op](), np.float32), 'f')
        vector = {
            'ADD': lambda: a + b, 'SUBTRACT': lambda: a - b, 'MULTIPLY': lambda: a * b,
            'DIVIDE': lambda: _safe_div(a, b), 'MULTIPLY_ADD': lambda: a * b + c,
            'CROSS_PRODUCT': lambda: np.cross(a, b), 'SCALE': lambda: a * (scale[..., None] if np.ndim(scale) else scale),
            'NORMALIZE': lambda: a / np.maximum(length(a), 1e-12)[..., None] if np.ndim(a) > 1 else
            a / max(float(length(a)), 1e-12),
            'ABSOLUTE': lambda: np.abs(a), 'MINIMUM': lambda: np.minimum(a, b), 'MAXIMUM': lambda: np.maximum(a, b),
            'FLOOR': lambda: np.floor(a), 'CEIL': lambda: np.ceil(a), 'FRACTION': lambda: a - np.floor(a),
            'MODULO': lambda: np.where(b != 0, np.fmod(a, np.where(b != 0, b, 1)), 0),
            'SNAP': lambda: np.where(b != 0, np.floor(_safe_div(a, b)) * b, 0),
            'SINE': lambda: np.sin(a), 'COSINE': lambda: np.cos(a), 'TANGENT': lambda: np.tan(a),
            'PROJECT': lambda: (dot(a, b) / np.maximum(dot(b, b), 1e-12))[..., None] * b,
            'REFLECT': lambda: a - 2 * dot(a, b / np.maximum(length(b), 1e-12)[..., None])[..., None] *
            (b / np.maximum(length(b), 1e-12)[..., None]),
        }
        if op not in vector:
            raise Unsupported(node.name)
        data = np.asarray(vector[op](), np.float32)
        if out.name == 'Value':
            return Value(length(data), 'f')
        return Value(data, 'v')

    def _sepxyz(self, node, out, groups):
        v = self.socket(node.inputs[0], groups)
        return Value(v.data[..., 'XYZ'.index(out.name)], 'f')

    def _combxyz(self, node, out, groups):
        parts = np.broadcast_arrays(*(self.socket(s, groups).data for s in node.inputs[:3]))
        return Value(np.stack(parts, axis=-1).astype(np.float32), 'v')

    def _separate_color(self, node, out, groups):
        col = self.socket(node.inputs[0], groups)
        data = col.data
        if node.mode == 'HSV':
            data = rgb_to_hsv(data)
        elif node.mode != 'RGB':
            raise Unsupported(node.name)
        index = {'Red': 0, 'Green': 1, 'Blue': 2, 'Hue': 0, 'Saturation': 1, 'Value': 2}.get(out.name)
        if index is None:
            raise Unsupported(node.name)
        return Value(np.asarray(data[..., index], np.float32), 'f')

    def _combine_color(self, node, out, groups):
        if node.mode not in ('RGB', 'HSV'):
            raise Unsupported(node.name)
        parts = np.broadcast_arrays(*(self.socket(s, groups).data for s in node.inputs[:3]))
        data = np.stack(parts, axis=-1).astype(np.float32)
        return Value(hsv_to_rgb(data) if node.mode == 'HSV' else data, 'c')

    def _mapping(self, node, out, groups):
        vec = self.socket(node.inputs['Vector'], groups) if node.inputs['Vector'].is_linked else self._uv()
        loc = self.socket(node.inputs['Location'], groups) if 'Location' in node.inputs and \
            node.inputs['Location'].enabled else _const((0, 0, 0), 'v')
        rot, scale = self.socket(node.inputs['Rotation'], groups), self.socket(node.inputs['Scale'], groups)
        if loc.spatial or rot.spatial or scale.spatial:
            raise Unsupported(node.name)
        from mathutils import Euler
        r = np.array(Euler([float(x) for x in rot.data], 'XYZ').to_matrix(), np.float32)
        s, t, kind = scale.data, loc.data, node.vector_type
        if kind == 'POINT' and not loc.data.any() and not rot.data.any() and np.all(s == 1):
            return vec
        p = vec.data
        if kind == 'POINT':
            data = (p * s) @ r.T + t
        elif kind == 'TEXTURE':
            data = ((p - t) @ r) / np.where(s != 0, s, 1)
        elif kind == 'VECTOR':
            data = (p * s) @ r.T
        else:
            data = (p / np.where(s != 0, s, 1)) @ r.T
            data = data / np.maximum(np.linalg.norm(data, axis=-1, keepdims=True), 1e-12)
        return Value(np.asarray(data, np.float32), 'v')

    def _map_range(self, node, out, groups):
        if node.data_type != 'FLOAT':
            raise Unsupported(node.name)
        x = self._input(node, 'Value', groups).data
        fmin, fmax = self._input(node, 'From Min', groups).data, self._input(node, 'From Max', groups).data
        tmin, tmax = self._input(node, 'To Min', groups).data, self._input(node, 'To Max', groups).data
        t = _safe_div(x - fmin, fmax - fmin)
        mode = node.interpolation_type
        if mode == 'STEPPED':
            steps = self._input(node, 'Steps', groups).data
            t = np.where(steps > 0, np.floor(t * (steps + 1)) / np.where(steps > 0, steps, 1), t)
        elif mode == 'SMOOTHSTEP':
            t = np.clip(t, 0, 1)
            t = t * t * (3 - 2 * t)
        elif mode == 'SMOOTHERSTEP':
            t = np.clip(t, 0, 1)
            t = t * t * t * (t * (t * 6 - 15) + 10)
        data = tmin + t * (tmax - tmin)
        if node.clamp and mode in ('LINEAR', 'STEPPED'):
            data = np.clip(data, np.minimum(tmin, tmax), np.maximum(tmin, tmax))
        return Value(np.asarray(data, np.float32), 'f')

    def _clamp(self, node, out, groups):
        x = self._input(node, 'Value', groups).data
        lo, hi = self._input(node, 'Min', groups).data, self._input(node, 'Max', groups).data
        if node.clamp_type == 'RANGE':
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return Value(np.asarray(np.minimum(np.maximum(x, lo), hi), np.float32), 'f')

    def _valtorgb(self, node, out, groups):
        x = self._input(node, 'Fac', groups).data
        ramp = node.color_ramp
        table = np.array([list(ramp.evaluate(i / (LUT - 1))) for i in range(LUT)], np.float32)
        idx = np.clip(np.round(np.asarray(x) * (LUT - 1)), 0, LUT - 1).astype(np.int64)
        got = table[idx]
        return Value(got[..., 3], 'f') if out.name == 'Alpha' else Value(got[..., :3], 'c')

    def _curve_rgb(self, node, out, groups):
        col, fac = self._input(node, 'Color', groups), self._input(node, 'Fac', groups)
        mapping = node.mapping
        mapping.initialize()
        xs = np.linspace(0, 1, LUT)
        tables = [np.array([mapping.evaluate(mapping.curves[i], float(x)) for x in xs], np.float32) for i in range(4)]

        def curve(table, v):
            return np.interp(v, xs, table).astype(np.float32)

        data = np.stack([curve(tables[i], curve(tables[3], col.data[..., i])) for i in range(3)], axis=-1)
        f = _w(fac)
        return Value((1 - f) * col.data + f * data, 'c')


def normal_map_node(sock):
    """The tangent-space Normal Map node feeding a BSDF Normal (through a Bump node's Normal), or None."""
    while sock.is_linked:
        node = sock.links[0].from_node
        if node.type == 'NORMAL_MAP':
            return node if node.space == 'TANGENT' else None
        if node.type == 'BUMP':
            sock = node.inputs['Normal']
        elif node.type == 'REROUTE':
            sock = node.inputs[0]
        else:
            return None
    return None
