"""A shader socket's colour worked out in uv space with numpy, for node setups between the images and the Principled
BSDF (hue/saturation tweaks, mix layers, Ucupaint stacks) that the game's pbr material can't run. Linear values, as
Blender's shader nodes see them. Nodes it can't follow (object or generated coordinates, vertex colours, procedural
textures) pass their first colour input through; a Mix whose factor or B can't be followed keeps A, so a decal or
paint layer falls away and the layer under it stays."""

from dataclasses import dataclass

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


class Unsupported(Exception):
    pass


@dataclass
class Value:
    data: np.ndarray  # colour: (3,) or (h, w, 3); scalar: () or (h, w)
    color: bool

    @property
    def spatial(self):
        return self.data.ndim == (3 if self.color else 2)


def _srgb_to_linear(c):
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _resample(px, shape):
    h, w = px.shape[:2]
    rows = (np.arange(shape[0]) * h // shape[0]).clip(0, h - 1)
    cols = (np.arange(shape[1]) * w // shape[1]).clip(0, w - 1)
    return px[rows][:, cols]


def _as(v, color):
    if v.color == color:
        return v
    if color:
        return Value(np.repeat(v.data[..., None], 3, axis=-1), True)
    return Value(v.data @ LUMA, False)


def _same_shape(*values):
    """The values with their images resized to the largest one's."""
    shapes = [v.data.shape[:2] for v in values if v.spatial]
    if not shapes:
        return values
    shape = max(shapes, key=lambda s: s[0] * s[1])
    return [Value(_resample(v.data, shape), v.color) if v.spatial and v.data.shape[:2] != shape else v
            for v in values]


def _w(fac):
    """A scalar weight shaped to multiply a colour."""
    return fac.data[..., None] if fac.data.ndim else fac.data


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
    i = np.floor(h * 6) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i.astype(int), [v, q, p, p, t, v])
    g = np.choose(i.astype(int), [t, v, v, q, p, p])
    b = np.choose(i.astype(int), [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def blend(mode, fac, a, b):
    """Blender's ramp_blend: colour b over a by fac (fac shaped to broadcast against a)."""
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
    if mode in ('HUE', 'SATURATION', 'VALUE', 'COLOR'):
        a, b = np.broadcast_arrays(a, b)
        fac = np.broadcast_to(fac, a.shape[:-1] + (1,)) if np.ndim(fac) else fac
        ha, hb = rgb_to_hsv(a), rgb_to_hsv(b)
        out = ha.copy()
        if mode == 'VALUE':
            f = fac[..., 0] if np.ndim(fac) else fac
            out[..., 2] = (1 - f) * ha[..., 2] + f * hb[..., 2]
            return hsv_to_rgb(out)
        if mode == 'SATURATION':
            f = fac[..., 0] if np.ndim(fac) else fac
            out[..., 1] = np.where(ha[..., 1] != 0, (1 - f) * ha[..., 1] + f * hb[..., 1], ha[..., 1])
            return hsv_to_rgb(out)
        out[..., 0] = hb[..., 0]
        if mode == 'COLOR':
            out[..., 1] = hb[..., 1]
        mixed = m * a + fac * hsv_to_rgb(out)
        return np.where(hb[..., 1:2] != 0, mixed, a)
    return m * a + fac * b


MATH = {
    'ADD': np.add, 'SUBTRACT': np.subtract, 'MULTIPLY': np.multiply,
    'DIVIDE': lambda a, b: np.where(b != 0, a / np.where(b != 0, b, 1), 0),
    'POWER': lambda a, b: np.where(a >= 0, np.power(np.abs(a), b), 0),
    'MINIMUM': np.minimum, 'MAXIMUM': np.maximum,
    'LESS_THAN': lambda a, b: (a < b).astype(np.float32), 'GREATER_THAN': lambda a, b: (a > b).astype(np.float32),
    'ABSOLUTE': lambda a, b: np.abs(a), 'ONE_MINUS': lambda a, b: 1 - a,
}


class Evaluator:
    def __init__(self, load_image):
        self.load_image = load_image  # bpy image -> (h, w, 4) float32 stored values, top row first
        self.images = {}

    def socket(self, sock, groups=()):
        """The Value at an input socket."""
        if not sock.is_linked:
            return self._default(sock)
        link = sock.links[0]
        if link.is_muted:
            return self._default(sock)
        return self.output(link.from_socket, groups)

    def _default(self, sock):
        v = getattr(sock, 'default_value', 0.0)
        if hasattr(v, '__len__'):
            return Value(np.array(v[:3], np.float32), True)
        return Value(np.array(float(v), np.float32), False)

    def _input(self, node, name, groups):
        for s in node.inputs:
            if s.enabled and s.name == name:
                return self.socket(s, groups)
        raise Unsupported(f'{node.name}: no input {name}')

    def output(self, out, groups):
        node = out.node
        if node.mute:
            first = next((s for s in node.inputs if s.enabled and s.type == out.type), None)
            if first is None:
                raise Unsupported(node.name)
            return self.socket(first, groups)
        kind = node.type
        if kind == 'REROUTE':
            return self.socket(node.inputs[0], groups)
        if kind == 'GROUP_INPUT':
            if not groups:
                raise Unsupported('group input outside a group')
            outer = groups[-1]
            return self.socket(outer.inputs[out.identifier] if out.identifier in outer.inputs.keys() else
                               outer.inputs[list(node.outputs).index(out)], groups[:-1])
        if kind == 'GROUP':
            tree = node.node_tree
            gout = next((n for n in tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output), None) \
                if tree else None
            if gout is None:
                raise Unsupported(node.name)
            inner = next((s for s in gout.inputs if s.identifier == out.identifier), None)
            if inner is None:
                raise Unsupported(node.name)
            return self.socket(inner, groups + (node,))
        handler = getattr(self, '_' + kind.lower(), None)
        if handler is not None:
            try:
                return handler(node, out, groups)
            except Unsupported:
                pass
        # can't follow it: pass the first colour input through, as if the node weren't there
        for s in node.inputs:
            if s.enabled and s.type == 'RGBA' and s.is_linked:
                return self.socket(s, groups)
        raise Unsupported(node.name)

    def _uv_mapped(self, sock, groups):
        """An image's Vector input reads the uv map, untransformed."""
        while sock.is_linked:
            node, out = sock.links[0].from_node, sock.links[0].from_socket
            if node.type == 'REROUTE':
                sock = node.inputs[0]
            elif node.type == 'UVMAP':
                return True
            elif node.type == 'TEX_COORD':
                return out.name == 'UV'
            elif node.type == 'MAPPING':
                if node.inputs['Location'].is_linked or node.inputs['Scale'].is_linked or \
                        node.inputs['Rotation'].is_linked:
                    return False
                if any(node.inputs['Location'].default_value) or any(node.inputs['Rotation'].default_value) or \
                        any(abs(v - 1) > 1e-6 for v in node.inputs['Scale'].default_value):
                    return False
                if not node.inputs['Vector'].is_linked:
                    return False
                sock = node.inputs['Vector']
            elif node.type == 'GROUP_INPUT' and groups:
                outer = groups[-1]
                sock, groups = outer.inputs[list(node.outputs).index(out)], groups[:-1]
            else:
                return False
        return True

    def _tex_image(self, node, out, groups):
        image = node.image
        if image is None or image.size[0] <= 0 or not self._uv_mapped(node.inputs['Vector'], groups):
            raise Unsupported(node.name)
        px = self.images.get(image.name)
        if px is None:
            px = self.load_image(image).copy()
            if not image.is_float and image.colorspace_settings.name.lower() in ('srgb', 'srgb (legacy)'):
                px[..., :3] = _srgb_to_linear(px[..., :3])
            self.images[image.name] = px
        if out.name == 'Alpha':
            return Value(px[..., 3], False)
        return Value(px[..., :3], True)

    def _rgb(self, node, out, groups):
        return Value(np.array(out.default_value[:3], np.float32), True)

    def _value(self, node, out, groups):
        return Value(np.array(out.default_value, np.float32), False)

    def _hue_sat(self, node, out, groups):
        col = _as(self._input(node, 'Color', groups), True)
        hue, sat, val, fac = (_as(self._input(node, n, groups), False)
                              for n in ('Hue', 'Saturation', 'Value', 'Factor'))
        col, hue, sat, val, fac = _same_shape(col, hue, sat, val, fac)
        hsv = rgb_to_hsv(col.data)
        hsv[..., 0] = (hsv[..., 0] + hue.data + 0.5) % 1.0
        hsv[..., 1] = np.clip(hsv[..., 1] * sat.data, 0, 1)
        hsv[..., 2] = hsv[..., 2] * val.data
        f = _w(fac)
        return Value((1 - f) * col.data + f * hsv_to_rgb(hsv), True)

    def _mix(self, node, out, groups):
        if node.data_type not in ('RGBA', 'FLOAT'):
            raise Unsupported(node.name)
        color = node.data_type == 'RGBA'
        a = _as(self._input(node, 'A', groups), color)
        try:
            fac = _as(self._input(node, 'Factor', groups), False)
            b = _as(self._input(node, 'B', groups), color)
        except Unsupported:
            return a
        fac, a, b = _same_shape(fac, a, b)
        f = np.clip(fac.data, 0, 1) if node.clamp_factor else fac.data
        if color:
            data = blend(node.blend_type, f[..., None] if f.ndim else f, a.data, b.data)
            if node.clamp_result:
                data = np.clip(data, 0, 1)
        else:
            data = (1 - f) * a.data + f * b.data
        return Value(np.asarray(data, np.float32), color)

    def _mix_rgb(self, node, out, groups):
        a = _as(self.socket(node.inputs['Color1'], groups), True)
        try:
            fac = _as(self.socket(node.inputs['Fac'], groups), False)
            b = _as(self.socket(node.inputs['Color2'], groups), True)
        except Unsupported:
            return a
        fac, a, b = _same_shape(fac, a, b)
        f = np.clip(fac.data, 0, 1)
        data = blend(node.blend_type, f[..., None] if f.ndim else f, a.data, b.data)
        return Value(np.clip(data, 0, 1) if node.use_clamp else np.asarray(data, np.float32), True)

    def _gamma(self, node, out, groups):
        col = _as(self._input(node, 'Color', groups), True)
        g = _as(self._input(node, 'Gamma', groups), False)
        col, g = _same_shape(col, g)
        gd = g.data[..., None] if g.data.ndim else g.data
        return Value(np.where(col.data > 0, np.power(np.abs(col.data), gd), col.data).astype(np.float32), True)

    def _invert(self, node, out, groups):
        col = _as(self._input(node, 'Color', groups), True)
        fac = _as(self._input(node, 'Fac', groups), False)
        col, fac = _same_shape(col, fac)
        f = _w(fac)
        return Value((1 - f) * col.data + f * (1 - col.data), True)

    def _bright_contrast(self, node, out, groups):
        col = _as(self._input(node, 'Color', groups), True)
        bright = _as(self._input(node, 'Bright', groups), False)
        contrast = _as(self._input(node, 'Contrast', groups), False)
        col, bright, contrast = _same_shape(col, bright, contrast)
        a = 1 + _w(contrast)
        b = _w(bright) - _w(contrast) * 0.5
        return Value(np.maximum(a * col.data + b, 0), True)

    def _math(self, node, out, groups):
        op = MATH.get(node.operation)
        if op is None:
            raise Unsupported(node.name)
        ins = [s for s in node.inputs if s.enabled]
        a = _as(self.socket(ins[0], groups), False)
        b = _as(self.socket(ins[1], groups), False) if len(ins) > 1 else Value(np.array(0.0, np.float32), False)
        a, b = _same_shape(a, b)
        data = op(a.data, b.data)
        if node.use_clamp:
            data = np.clip(data, 0, 1)
        return Value(np.asarray(data, np.float32), False)

    def _separate_color(self, node, out, groups):
        if node.mode != 'RGB':
            raise Unsupported(node.name)
        col = _as(self.socket(node.inputs[0], groups), True)
        return Value(col.data[..., {'Red': 0, 'Green': 1, 'Blue': 2}[out.name]], False)

    def _combine_color(self, node, out, groups):
        if node.mode != 'RGB':
            raise Unsupported(node.name)
        r, g, b = _same_shape(*(_as(self.socket(s, groups), False) for s in node.inputs[:3]))
        r, g, b = np.broadcast_arrays(r.data, g.data, b.data)
        return Value(np.stack([r, g, b], axis=-1).astype(np.float32), True)


def evaluate(sock, load_image):
    """The linear colour at a shader input: an (h, w, 3) image, a (3,) colour, or None when it can't be followed."""
    try:
        v = _as(Evaluator(load_image).socket(sock), True)
    except Unsupported:
        return None
    return np.clip(v.data, 0.0, None).astype(np.float32)
