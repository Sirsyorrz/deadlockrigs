"""Depth of field for the Deadlock (game) render engine: the game's frame blurred by its own depth with the scene
camera's DOF settings. Layered gather blur: the image is split into slices by blur radius, each slice is blurred
with the aperture shape (FFT) and composited far to near, so a sharp foreground never picks up the background's
blur and a blurred foreground spreads over what is behind it."""
import math

import numpy as np

# Blur radii (pixels) the slices are made at; a pixel's radius is split between the two nearest. Steps of about
# sqrt(2) keep the jump between neighbouring slices invisible.
STEP = math.sqrt(2)
# Past this a slice costs more than it shows (a radius this large is already a soft wash).
MAX_RADIUS_FRACTION = 0.1


def coc_radius(z, focus, lens, fstop, pixels_per_tangent):
    """Signed blur radius in pixels for view-axis depth z (same units as focus and lens): negative in front of the
    focus plane. pixels_per_tangent: output pixels per unit of x/z on the image plane (P00 * width / 2)."""
    aperture = lens / fstop
    focus = max(focus, lens * 1.001)
    with np.errstate(divide='ignore', invalid='ignore'):
        # thin lens: diameter on the sensor = A f |z - zf| / (z (zf - f)); the sky (inf) has the limit A f / (zf - f)
        rel = np.where(np.isinf(z), 1.0, (z - focus) / np.maximum(z, 1e-6))
    return (0.5 * aperture * pixels_per_tangent / (focus - lens) * rel).astype(np.float32)


def aperture_kernel(radius, blades=0, rotation=0.0, ratio=1.0, samples=4):
    """Normalised bokeh shape of this radius: a disc, or a polygon with `blades` sides turned by `rotation`;
    ratio > 1 squeezes it sideways (anamorphic). Edge pixels are antialiased by supersampling."""
    half = int(math.ceil(radius * max(1.0, 1.0 / ratio))) + 1
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    axis = np.arange(-half, half + 1)
    sub = (axis[:, None] + offsets[None, :]).ravel()
    y, x = np.meshgrid(sub, sub, indexing='ij')
    x = x * ratio
    r = np.hypot(x, y)
    if blades >= 3:
        sector = 2 * math.pi / blades
        theta = np.mod(np.arctan2(y, x) - rotation, sector) - sector / 2
        limit = radius * math.cos(sector / 2) / np.cos(theta)
    else:
        limit = radius
    inside = (r <= limit).astype(np.float32)
    n = 2 * half + 1
    kernel = inside.reshape(n, samples, n, samples).mean(axis=(1, 3))
    return kernel / kernel.sum()


def _radii(max_radius):
    radii = [0.0, 1.0]
    while radii[-1] < max_radius:
        radii.append(radii[-1] * STEP)
    return np.array(radii, np.float32)


def _slice_weights(radius, radii):
    """Per slice, how much of each pixel goes in it: linear between the two radii either side of the pixel's."""
    i = np.clip(np.searchsorted(radii, radius, side='right') - 1, 0, len(radii) - 2)
    t = np.clip((radius - radii[i]) / (radii[i + 1] - radii[i]), 0.0, 1.0).astype(np.float32)
    return i, t


def _fast_len(n):
    """The next size made of 2, 3 and 5 only: pocketfft is several times slower on sizes with large prime factors."""
    best = 2 * n
    p2 = 1
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < n:
                p5 *= 5
            best = min(best, p5)
            p3 *= 3
        p2 *= 2
    return best


def _blur(layer, kernel):
    """layer (h, w, c) convolved with kernel, edges extended (no dark rim at the frame border)."""
    k = kernel.shape[0] // 2
    h, w = layer.shape[:2]
    ph, pw = _fast_len(h + 2 * k), _fast_len(w + 2 * k)
    padded = np.pad(layer, ((k, ph - h - k), (k, pw - w - k), (0, 0)), mode='edge')
    kpad = np.zeros((ph, pw), np.float32)
    kpad[:kernel.shape[0], :kernel.shape[1]] = kernel
    kpad = np.roll(kpad, (-k, -k), axis=(0, 1))
    spectrum = np.fft.rfft2(kpad)
    out = np.fft.irfft2(np.fft.rfft2(padded, axes=(0, 1)) * spectrum[..., None], s=(ph, pw), axes=(0, 1))
    return out[k:k + h, k:k + w].astype(np.float32)


def _shrink(layer, f):
    h, w = layer.shape[0] // f * f, layer.shape[1] // f * f
    return layer[:h, :w].reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))


def _grow(layer, f, h, w):
    """Bilinear back to (h, w) from a 1/f size layer (pixel centres line up)."""
    def coords(n, m):
        x = np.clip((np.arange(n) + 0.5) / f - 0.5, 0, m - 1)
        x0 = np.minimum(x.astype(np.int32), m - 2) if m > 1 else np.zeros(n, np.int32)
        return x0, (x - x0).astype(np.float32)
    y0, fy = coords(h, layer.shape[0])
    x0, fx = coords(w, layer.shape[1])
    y1, x1 = np.minimum(y0 + 1, layer.shape[0] - 1), np.minimum(x0 + 1, layer.shape[1] - 1)
    rows = layer[y0] * (1 - fy)[:, None, None] + layer[y1] * fy[:, None, None]
    return rows[:, x0] * (1 - fx)[None, :, None] + rows[:, x1] * fx[None, :, None]


def _blur_scaled(layer, radius, blades, rotation, ratio):
    """Wide blurs run at a lower resolution: past a few pixels the result has no detail a smaller grid would lose."""
    f = 4 if radius >= 32 else 2 if radius >= 8 else 1
    if f == 1:
        return _blur(layer, aperture_kernel(radius, blades, rotation, ratio))
    h, w = layer.shape[:2]
    small = _blur(_shrink(layer, f), aperture_kernel(radius / f, blades, rotation, ratio))
    return _grow(small, f, h, w).astype(np.float32)


def defocus(rgba, signed_radius, blades=0, rotation=0.0, ratio=1.0, premultiplied=False):
    """rgba (h, w, 4) linear, signed_radius (h, w) from coc_radius; returns the blurred (h, w, 4). Premultiplied
    blurs alpha with the colour (a layer with holes), else alpha is kept."""
    h, w = signed_radius.shape
    limit = MAX_RADIUS_FRACTION * max(w, h)
    signed_radius = np.clip(signed_radius, -limit, limit)
    radius = np.abs(signed_radius)
    if radius.max() < 0.5:
        return rgba
    radii = _radii(float(radius.max()))
    i, t = _slice_weights(radius, radii)
    front = signed_radius < 0
    n = 4 if premultiplied else 3
    colour = rgba[..., :n]
    # slices: (front, radius index); in focus (index 0) is one slice for both sides
    order = [(False, j) for j in range(len(radii) - 1, 0, -1)] + [(None, 0)] + \
            [(True, j) for j in range(1, len(radii))]
    acc = np.zeros((h, w, n + 1), np.float32)
    for side, j in order:
        weight = np.where(i == j, 1 - t, 0) + np.where(i + 1 == j, t, 0)
        if side is not None:
            weight = np.where(front == side, weight, 0)
        weight = weight.astype(np.float32)
        if not weight.any():
            continue
        layer = np.empty((h, w, n + 1), np.float32)
        layer[..., :n] = colour * weight[..., None]
        layer[..., n] = weight
        if radii[j] >= 0.5:
            # behind the focus plane the lens shows the aperture upside down (Cycles' bokeh agrees)
            turn = rotation + (math.pi if side is False else 0.0)
            layer = _blur_scaled(layer, float(radii[j]), blades, turn, ratio)
            np.clip(layer[..., n], 0.0, 1.0, out=layer[..., n])
        acc = layer + acc * (1 - layer[..., n:])
    out = np.empty_like(rgba)
    out[..., :n] = acc[..., :n] / np.maximum(acc[..., n:], 1e-6)
    if not premultiplied:
        out[..., 3] = rgba[..., 3]
    return out
