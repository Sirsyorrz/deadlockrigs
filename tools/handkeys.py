"""python handkeys.py <hero> [--regions] : ARKit keys from a hand-made face spec, faces/<hero>.json
(data/head.npz from dump.py) -> data/keys.npz, data/face.json; --regions also writes data/regions.npz (every region's
weights, for face_preview.py).

For heads the generator (keys.py) can't read: snouts, beaks, masks, robots. The spec places everything by hand; see
worklog/faces.md for the format.
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import facegeo as fg  # noqa: E402
from facebones import FaceBones  # noqa: E402
from hero import ROOT, Hero  # noqa: E402
import keys as keys_mod  # noqa: E402
from keys import (fib_sphere, harmonic, open_mouth, ray_cast, rot_axis, smoothstep, sphere_fit,  # noqa: E402
                  tongue_profile, tongue_tube)

SIDES = {'L': 'Left', 'R': 'Right'}


def sub(text, side):
    return text.replace('{s}', side).replace('{S}', SIDES[side]) if side else text


def mirror_point(v):
    return np.array([-v[0], v[1], v[2]])


def mirror_axis(v):
    # a turn's axis is a pseudo-vector: its mirror image turns about (x, -y, -z)
    return np.array([v[0], -v[1], -v[2]])


class Face:
    def __init__(self, h: fg.Head, spec: dict, arrays: dict, painted=None):
        self.h, self.spec = h, spec
        # heroes.json face "painted_eye" (keys.PAINTED's layout): the eye is texture on the skin, no eyeball
        self.painted = painted
        self.p = h.wco
        self.nw = len(self.p)
        self.origin = h.bones['head']
        _, comp = connected_components(h.wgraph, directed=False)
        self.comp = comp
        balls = np.zeros(self.nw, bool)
        self.ball = {}
        # painted eyes over real eyeballs (Shiv's): the lids work on the paint, the balls can still turn for the looks
        self.hidden_ball = {}
        for s in 'LR':
            if h.ball is not None and h.ball[s].any():
                m = np.zeros(self.nw, bool)
                m[h.weld[h.ball[s]]] = True
                # painted eyes with eyeballs hidden behind the skin (Shiv's): the balls stay still, the paint is the eye
                if painted is None:
                    self.ball[s] = m
                else:
                    self.hidden_ball[s] = m
                balls |= m
        self.balls = balls
        sizes = np.bincount(comp).astype(float)
        sizes[np.unique(comp[balls])] = 0
        self.skin = comp == sizes.argmax()
        self.weights = {}
        for k, v in arrays.items():
            if k.startswith('w_'):
                w = np.zeros(self.nw)
                np.maximum.at(w, h.weld, v)
                self.weights[k[2:]] = w
        self.mats = {}
        for i, name in enumerate(h.matnames):
            m = np.zeros(self.nw, bool)
            m[h.weld[h.vmat == i]] = True
            self.mats[str(name)] = m
        self.morphs = {k[len('morph_'):]: v for k, v in arrays.items() if k.startswith('morph_')}
        self.used_morphs = False
        self.bag_side = np.zeros(self.nw, np.int8)
        if 'bag_side' in arrays:
            self.bag_side[h.weld] = arrays['bag_side']
        self.eye_c = {}
        for s in self.ball:
            q = h.wco[self.ball[s]]
            self.eye_c[s] = sphere_fit(q)
        if painted is not None:
            for s in 'LR':
                if s not in self.ball:
                    x = painted[2] * (1 if s == 'L' else -1)
                    self.eye_c[s] = (self.surface(x, painted[3]), painted[1])
        self.cache = {}
        self.lids = {}
        # build.py adds this to the head's rest shape (eye_keys' rest_iris)
        self.rest = np.zeros((self.nw, 3))
        a = h.wgraph.copy()
        a.data[:] = 1
        self.adj = a
        self.deg = np.asarray(a.sum(1)).ravel()

    def surface(self, x, z):
        """The front skin's point at (x, z), seen from the front."""
        tris = self.h.wco[self.h.weld[self.h.tris]]
        tris = tris[self.skin[self.h.weld[self.h.tris[:, 0]]]]
        y0 = self.p[:, 1].min() - 0.05
        t, _ = ray_cast(np.array([[x, y0, z]]), np.array([[0.0, 1.0, 0.0]]), tris, 1.0)
        if np.isfinite(t[0]):
            return np.array([x, y0 + t[0], z])
        # a ray along a shared edge of a coarse head misses both triangles: the front-most skin vertex nearby
        i = np.where(self.skin)[0]
        d = np.hypot(self.p[i, 0] - x, self.p[i, 2] - z)
        near = i[d < max(0.004, np.sort(d)[2])]
        return np.array([x, self.p[near, 1].min(), z])

    # painted eyes: an ellipse in the front view (half width, half height, tilted outer corner up)

    def is_painted(self, s):
        return self.painted is not None and s not in self.ball

    def painted_axes(self, s):
        """The patch's long axis (pointing out from the nose) and the one across it (up), in (x, z)."""
        t, sx = np.radians(self.painted[4]), 1 if s == 'L' else -1
        return np.array((sx * np.cos(t), np.sin(t))), np.array((-sx * np.sin(t), np.cos(t)))

    def painted_uv(self, s, pts):
        c = self.eye_c[s][0]
        along, across = self.painted_axes(s)
        d = np.c_[pts[:, 0] - c[0], pts[:, 2] - c[2]]
        return d @ along, d @ across

    def painted_rho(self, s):
        """Per welded vertex: radius in the patch's ellipse, 1 on its edge; inf off the front skin."""
        u, v = self.painted_uv(s, self.p)
        rho = np.hypot(u / self.painted[0], v / self.painted[1])
        on = self.skin & (self.p[:, 1] < self.eye_c[s][0][1] + 0.025)
        return np.where(on, rho, np.inf)

    def painted_slide(self, s, du, dv):
        """Gaze on a painted eye: the inside of the patch (the iris) slides du, dv of its half axes, the rim staying
        put so the white bunches up on the side it looks to (keys.painted_look). It slides in the patch's own plane:
        snapping each point back onto the skin (keys.py) drags the creases sculpted into the eye (Haze's) out of
        shape."""
        along, across = self.painted_axes(s)
        rho = self.painted_rho(s)
        w = 1 - smoothstep(0.3, 1.0, rho)
        q = self.p[rho < 1.2]
        n = np.linalg.svd(q - q.mean(0))[2][2]
        sx, sz = du * self.painted[0] * along + dv * self.painted[1] * across
        step = np.array([sx, -(n[0] * sx + n[2] * sz) / n[1], sz])
        return np.outer(w, step)

    # lids: each eye's opening, measured by casting rays out of the eyeball past the skin

    def lid_frame(self, s):
        """(gaze g, lid axis m, up u): +deg about m closes the upper lid (u turns towards g)."""
        if s in self.lids:
            return self.lids[s]
        if self.is_painted(s):
            along, across = self.painted_axes(s)
            m = np.array([along[0], 0, along[1]]) * (1 if s == 'L' else -1)
            u = np.array([across[0], 0, across[1]])
            self.lids[s] = (np.array([0, -1.0, 0]), m, u, None)
            return self.lids[s]
        cfg = self.spec.get('eyes', {})
        g = np.array(cfg.get('gaze', [0, -1, 0]), float)
        m = np.array(cfg.get('lid_axis', [1, 0, 0]), float)
        if s == 'R':
            g, m = mirror_point(g), mirror_point(m)
        m /= np.linalg.norm(m)
        g = g - (g @ m) * m
        g /= np.linalg.norm(g)
        u = np.cross(g, m)
        if u[2] < 0:
            m, u = -m, -u
        c, r = self.eye_c[s]
        dirs = fib_sphere(12000)
        dirs = dirs[dirs @ g > np.cos(np.radians(85))]
        tris = self.h.wco[self.h.weld[self.h.tris]]
        tris = tris[self.skin[self.h.weld[self.h.tris[:, 0]]]]
        t, _ = ray_cast(c + dirs * r * 1.02, dirs, tris, 0.5)
        od = dirs[~np.isfinite(t)]
        e = np.degrees(np.arcsin(np.clip(od @ m, -1, 1)))
        phi = np.degrees(np.arctan2(od @ u, od @ g))
        bins = np.arange(np.floor(e.min()), np.ceil(e.max()) + 3, 3.0)
        mids, hi, lo = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            k = (e >= a) & (e < b)
            if k.sum() >= 2:
                mids.append((a + b) / 2)
                hi.append(phi[k].max())
                lo.append(phi[k].min())
        prof = np.array(mids), np.array(hi), np.array(lo)
        print(f'eye {s}: opening {prof[0].min():.0f}..{prof[0].max():.0f} deg along the lid axis, '
              f'widest {np.max(prof[1] - prof[2]):.0f} deg')
        self.lids[s] = (g, m, u, prof)
        return self.lids[s]

    def lid_point(self, s, t, part, out=1.0):
        """A point on a lid's margin: t 0 at the inner corner, 1 at the outer; out scales the eye's radius."""
        if self.is_painted(s):
            # the patch's rim, on the skin
            ru, rv = self.painted[:2]
            a = (2 * t - 1) * ru * out
            b = rv * out * np.sqrt(max(0.0, 1 - (a / (ru * out)) ** 2)) * (1 if part == 'upper' else -1)
            along, across = self.painted_axes(s)
            c = self.eye_c[s][0]
            xz = c[[0, 2]] + a * along + b * across
            return self.surface(xz[0], xz[1])
        g, m, u, (mids, hi, lo) = self.lid_frame(s)
        c, r = self.eye_c[s]
        # t runs from the corner nearer the middle of the face
        e0, e1 = (mids.min(), mids.max()) if abs((c + m * r)[0]) > abs((c - m * r)[0]) else (mids.max(), mids.min())
        e = e0 + t * (e1 - e0)
        phi = np.interp(e, mids, hi if part == 'upper' else lo)
        er, pr = np.radians(e), np.radians(phi)
        d = m * np.sin(er) + (g * np.cos(pr) + u * np.sin(pr)) * np.cos(er)
        return c + d * r * out

    def lid_angles(self, s, pts):
        """Per point: (angle along the lid axis, elevation over the opening's middle line, gap there), degrees.
        Painted eyes: mm along and across the patch, and its height."""
        if self.is_painted(s):
            a, b = self.painted_uv(s, pts)
            return a * 1000, b * 1000, np.full(len(pts), 2000 * self.painted[1])
        g, m, u, (mids, hi, lo) = self.lid_frame(s)
        c = self.eye_c[s][0]
        d = pts - c
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        e = np.degrees(np.arcsin(np.clip(d @ m, -1, 1)))
        phi = np.degrees(np.arctan2(d @ u, d @ g))
        mid_line = np.interp(e, mids, (hi + lo) / 2)
        # past the corners the gap closes over a few degrees
        fade = np.interp(e, np.r_[mids[0] - 12, mids, mids[-1] + 12], np.r_[0, np.ones(len(mids)), 0])
        # the 3 degree bins undersample the opening's narrow ends, so each takes the wider of its neighbours there
        # (a blink otherwise leaves a sliver of eye at the corners)
        width = hi - lo
        wide = np.maximum(width, np.maximum(np.r_[width[1:], 0], np.r_[0, width[:-1]]))
        ends = np.minimum(np.arange(len(width)), np.arange(len(width))[::-1]) < 2
        width = np.where(ends, wide, width)
        gap = np.interp(e, mids, width) * fade
        return e, phi - mid_line, gap

    # positions: mm from the head bone in Blender axes, or a name

    def point(self, v, side, mirror):
        if isinstance(v, dict) and 'lid' in v:
            return self.lid_point(sub(v['lid'], side), v.get('t', 0.5), v.get('part', 'upper'), v.get('out', 1.0))
        if isinstance(v, str):
            name = sub(v, side)
            if name.startswith('eye_') and name[4:] in self.eye_c:
                return self.eye_c[name[4:]][0]
            if name in self.h.bones:
                return self.h.bones[name]
            raise KeyError(f'unknown point {name!r}')
        q = np.array(v, float)
        return self.origin + (mirror_point(q) if mirror else q) / 1000

    def vec(self, v, mirror, axis=False):
        q = np.array(v, float)
        if not mirror:
            return q
        return mirror_axis(q) if axis else mirror_point(q)

    # regions: weights 0..1 per welded vertex

    def region(self, r, side=None, mirror=False):
        if isinstance(r, str):
            name = sub(r, side)
            key = (name, mirror)
            if key not in self.cache:
                regions = self.spec.get('regions', {})
                if name in regions:
                    self.cache[key] = self.region(regions[name], side, mirror)
                else:
                    tmpl = next((t for t in regions if '{s}' in t and sub(t, side) == name), None)
                    if tmpl is None:
                        raise KeyError(f'unknown region {name!r}')
                    self.cache[key] = self.region(regions[tmpl], side, mirror)
            return self.cache[key]
        p = self.p
        if 'bone' in r:
            names = r['bone'] if isinstance(r['bone'], list) else [r['bone']]
            return np.clip(sum(self.weights.get(sub(b, side), 0) for b in names) * np.ones(self.nw), 0, 1)
        if 'morph' in r:
            # how much of a rigid turn the game morph gives each vertex (Rem's jawOpen as the jaw's weight)
            d = np.zeros((self.nw, 3))
            m = self.morphs[sub(r['morph'], side)]
            d[self.h.weld[:len(m)]] = m
            c = self.point(r['about'], side, mirror)
            axis = self.vec(r['axis'], mirror, axis=True)
            turn = rot_axis(p, c, axis, np.full(self.nw, np.radians(r['deg']))) - p
            n2 = (turn ** 2).sum(1)
            return np.clip(np.where(n2 > 1e-10, (d * turn).sum(1) / np.maximum(n2, 1e-10), 0), 0, 1)
        if 'sphere' in r:
            c = self.point(r['sphere'], side, mirror)
            d = np.linalg.norm(p - c, axis=1) * 1000
            return 1 - smoothstep(r['r'], r['r'] + r.get('soft', r['r']), d)
        if 'box' in r:
            # an ellipsoid: sphere scaled per axis
            c = self.point(r['box'], side, mirror)
            d = np.linalg.norm((p - c) * 1000 / np.array(r['size'], float), axis=1)
            return 1 - smoothstep(1, 1 + r.get('soft', 1), d)
        if 'geo' in r:
            c = self.point(r['geo'], side, mirror)
            on = self.region(r['on'], side, mirror) > 0.5 if 'on' in r else self.skin
            seeds = np.where(on)[0]
            seed = seeds[np.argmin(np.linalg.norm(p[seeds] - c, axis=1))]
            reach = (r['r'] + r.get('soft', r['r'])) / 1000
            d = fg.geodesic(self.h, [seed], limit=reach * 1.01) * 1000
            return 1 - smoothstep(r['r'], r['r'] + r.get('soft', r['r']), np.where(np.isfinite(d), d, 1e9))
        if 'half' in r:
            c = self.point(r['half'], side, mirror)
            n = self.vec(r['n'], mirror)
            n = n / np.linalg.norm(n)
            soft = r.get('soft', 2) / 1000
            return smoothstep(-soft / 2, soft / 2, (p - c) @ n)
        if 'lid' in r:
            # above (part upper) or below the middle line of an eye's opening
            s_ = sub(r['lid'], side)
            _, elev, _ = self.lid_angles(s_, p)
            soft = r.get('soft', 4)
            w = smoothstep(-soft / 2, soft / 2, elev)
            return w if r.get('part', 'upper') == 'upper' else 1 - w
        if 'mat' in r:
            names = r['mat'] if isinstance(r['mat'], list) else [r['mat']]
            return np.any([self.mats[m] for m in names], axis=0).astype(float)
        if 'bag' in r:
            # the generated bag's side from the upper or lower lip, its first ring on that lip's edge
            return (self.bag_side == (1 if r['bag'] == 'upper' else -1)).astype(float)
        if 'piece' in r:
            return {'skin': self.skin, 'balls': self.balls, 'other': ~self.skin & ~self.balls}[r['piece']].astype(float)
        if 'pieces_near' in r:
            # whole separate pieces (teeth, cards) with any vertex inside the region
            inside = self.region(r['pieces_near'], side, mirror) > r.get('min', 0.5)
            keep = np.isin(self.comp, np.unique(self.comp[inside & ~self.skin & ~self.balls]))
            return keep.astype(float)
        if 'all' in r:
            w = np.ones(self.nw)
            for q in r['all']:
                w = w * self.region(q, side, mirror)
            return w
        if 'any' in r:
            return np.max([self.region(q, side, mirror) for q in r['any']], axis=0)
        if 'not' in r:
            return 1 - self.region(r['not'], side, mirror)
        if 'times' in r:
            return self.region(r['of'], side, mirror) * r['times']
        if 'whole' in r:
            w = self.region(r['whole'], side, mirror)
            mean = np.bincount(self.comp, w) / np.maximum(np.bincount(self.comp), 1)
            # the skin stays per vertex; only the separate pieces (teeth) take one weight each
            return np.where(self.skin, w, mean[self.comp])
        if 'ramp' in r:
            lo, hi = r['ramp']
            return smoothstep(lo, hi, self.region(r['of'], side, mirror))
        if 'smooth' in r:
            w = self.region(r['of'], side, mirror).copy()
            for _ in range(r['smooth']):
                w = 0.5 * w + 0.5 * (self.adj @ w) / np.maximum(self.deg, 1)
            return w
        if 'harmonic' in r:
            one = self.region(r['harmonic']['one'], side, mirror) > 0.5
            zero = (self.region(r['harmonic']['zero'], side, mirror) > 0.5) & ~one
            on = self.skin if r.get('skin_only', True) else np.ones(self.nw, bool)
            w = np.zeros(self.nw)
            w[on] = harmonic(self.h, one, zero | ~on)[on]
            return w
        raise ValueError(f'bad region {r!r}')

    # ops: offsets (metres) per welded vertex, at amount t of the key

    def op(self, o, side, mirror, t=1.0):
        p = self.p
        out = np.zeros((self.nw, 3))
        # "mid": how far in the move is at half of the key (a jaw that opens ahead of the tongue; needs the key in
        # the spec's "mid" list)
        if t == 0.5 and 'mid' in o:
            t = o['mid']
        if 'key' in o:
            return self.key(sub(o['key'], side), t) * o.get('times', 1.0)
        if 'morph' in o:
            return self.morph(o, side, mirror, t)
        if 'shell' in o:
            # a combo corrective (a * b driver): the summed keys' sphere moves drift off the sphere by about
            # a.b / r, so put the full sum back on it
            s = sum(self.key(sub(k, side)) for k in o['shell'])
            return (self.onto_sphere(s, self.point(o['about'], side, mirror)) - s) * t
        kind = next(k for k in ('move', 'turn', 'scale', 'push', 'lid') if k in o)
        w = self.region(o[kind], side, mirror)
        if not o.get('balls'):
            w = w * ~self.balls
        if 'mask' in o:
            w = w * self.region(o['mask'], side, mirror)
        if kind == 'move':
            out = np.outer(w, self.vec(o['by'], mirror)) / 1000 * t
        elif kind == 'turn':
            c = self.point(o['about'], side, mirror)
            if isinstance(o['axis'], str):
                axis = self.lid_frame(sub(o['axis'], side)[4:])[1]
            else:
                axis = self.vec(o['axis'], mirror, axis=True)
            out = rot_axis(p, c, axis, np.radians(o['deg']) * t * w) - p
        elif kind == 'scale':
            c = self.point(o['about'], side, mirror)
            f = np.ones(3) * np.array(o['by'], float)
            out = (p - c) * ((f - 1) * t)[None] * w[:, None]
        elif kind == 'lid':
            # turn about the eye by a fraction of the gap where each vertex sits: close 1 shuts the opening
            s_ = sub(o['eye'], side)
            if self.is_painted(s_):
                return self.painted_lid(s_, o, w, t)
            _, m, _, _ = self.lid_frame(s_)
            _, _, gap = self.lid_angles(s_, p)
            if o.get('cards') == 'skin':
                # a lash card spans root to tip at different depths, so its own angles crumple it: each card
                # vertex takes the gap of the nearest lid margin vertex (skin hugging the eyeball), smoothed along
                # the card
                c, r = self.eye_c[s_]
                cards = (w > 0) & ~self.skin
                margin = np.where(self.skin & (w > 0.5) & (np.linalg.norm(p - c, axis=1) < r + 0.006))[0]
                if cards.any() and len(margin):
                    _, near = cKDTree(p[margin]).query(p[cards])
                    gap = gap.copy()
                    gap[cards] = gap[margin[near]]
                    for _ in range(o.get('smooth', 10)):
                        avg = (self.adj @ gap) / np.maximum(self.deg, 1)
                        gap = np.where(cards, 0.5 * gap + 0.5 * avg, gap)
            sign = 1 if o.get('part', 'upper') == 'upper' else -1
            c = self.eye_c[s_][0]
            out = rot_axis(p, c, m, np.radians(gap * o['close'] * sign) * t * w) - p
        elif kind == 'push':
            out = self.h.wnrm * (w * o['by'] / 1000 * t)[:, None]
        if 'sphere' in o and kind in ('move', 'turn', 'scale'):
            # pieces lying on a round surface (Viscous' eyes on the goo dome) keep their distance from its centre,
            # or a flat squash or slide sinks their far edge under the surface
            out = self.onto_sphere(out, self.point(o['sphere'], side, mirror))
        return out

    def onto_sphere(self, out, c):
        p = self.p
        q = p + out - c
        n = np.linalg.norm(q, axis=1, keepdims=True)
        return c + q * (np.linalg.norm(p - c, axis=1, keepdims=True) / np.maximum(n, 1e-9)) - p

    def morph(self, o, side, mirror, t):
        """The game's own morph (dump.py's morph_<name>), eyeballs included; at half the key, the morph's own
        in-between if "half" names one."""
        self.used_morphs = True
        if 'half' in o and t == 0.5:
            d = self.morphs[sub(o['half'], side)]
        else:
            d = self.morphs[sub(o['morph'], side)] * t
        out = np.zeros((self.nw, 3))
        out[self.h.weld[:len(d)]] = d
        out *= o.get('times', 1.0)
        if 'mask' in o:
            out *= self.region(o['mask'], side, mirror)[:, None]
        return out

    def painted_lid(self, s, o, w, t):
        """A painted lid squashes the patch across: upper close f takes its top edge f of the way to the bottom edge
        (the bottom edge stays), lower the other way, so upper 0.8 + lower 0.2 meet at 0.6 of the half height
        below the middle as keys.py's blink. Fades out over "fade" (1..1.9) patch radii."""
        rv = self.painted[1]
        _, v = self.painted_uv(s, self.p)
        _, across = self.painted_axes(s)
        fade = 1 - smoothstep(*o.get('fade', (1.0, 1.9)), self.painted_rho(s))
        f = o['close']
        dv = -f * (v + rv) if o.get('part', 'upper') == 'upper' else f * (rv - v)
        dv = dv * fade * w * t
        return np.outer(dv, [across[0], 0, across[1]])

    def painted_surface(self, s, out):
        """Lid "surface": the key's moves in the patch's plane slide along the rest skin's depth. A squash straight
        down in the front view stacks a socket sunk behind the brow (Haze's) into a lit shelf seen from below."""
        rho = self.painted_rho(s)
        u, v = self.painted_uv(s, self.p)
        u2, v2 = self.painted_uv(s, self.p + out)
        moved = np.abs(out[:, [0, 2]]).sum(1) > 0
        if not moved.any():
            return
        src = rho < rho[moved].max() + 0.3
        depth = LinearNDInterpolator(np.c_[u, v][src], self.p[src, 1])
        dy = depth(u2[moved], v2[moved]) - depth(u[moved], v[moved])
        out[moved, 1] = np.nan_to_num(dy)

    def key(self, name, t=1.0):
        """A key's offsets: the spec's ops for it (sided keys come from their {S} template)."""
        keys = self.spec['keys']
        if name in keys:
            ops, side = keys[name], None
        else:
            tmpl = next((k for k in keys if '{S}' in k and any(sub(k, s) == name for s in 'LR')), None)
            if tmpl is None:
                # a painted eye's look (linear), for combos that take it back: eyeBlink{S}_eyeLookUp{S}
                for s in 'LR':
                    if self.is_painted(s):
                        looks = self.painted_look(s, self.spec.get('eyes', {}))
                        if name in looks:
                            return looks[name] * t
                raise KeyError(f'unknown key {name!r}')
            side = next(s for s in 'LR' if sub(tmpl, s) == name)
            ops = keys[tmpl]
        out = np.zeros((self.nw, 3))
        # painted lids with "surface" are summed apart, then slid along the skin together
        lids = {}
        for o in ops:
            if side:
                d = self.op(o, side, side == 'R', t)
            elif o.get('sym'):
                d = self.op(o, 'L', False, t) + self.op(o, 'R', True, t)
            else:
                d = self.op(o, None, False, t)
            eye = sub(o['eye'], side) if 'lid' in o and o.get('surface') else None
            if eye and self.is_painted(eye):
                lids[eye] = lids.get(eye, 0) + d
            else:
                out += d
        for eye, d in lids.items():
            self.painted_surface(eye, d)
            out += d
        return out

    def names(self):
        out = []
        for k in self.spec['keys']:
            out += [sub(k, s) for s in 'LR'] if '{S}' in k else [k]
        return out

    # eyes

    def painted_look(self, s, cfg):
        """The four look keys by painted_slide (slide: the iris's travel in half axes, out and up)."""
        ou, uv = cfg.get('slide', [0.38, 0.3])
        looks = {'eyeLookUp': (0, uv), 'eyeLookDown': (0, -uv), 'eyeLookOut': (ou, 0), 'eyeLookIn': (-ou, 0)}
        # linear, so no in-betweens or corrections for looks in two directions
        return {key + SIDES[s]: self.painted_slide(s, du, dv) for key, (du, dv) in looks.items()}

    def eye_keys(self, cfg):
        out = {}
        if cfg is False:
            # blank eyes with nothing to look with (Rem's)
            return out
        for s, sx in (('L', 1), ('R', -1)):
            if self.is_painted(s) and not (cfg.get('balls') and s in self.hidden_ball):
                out.update(self.painted_look(s, cfg))
                continue
            if self.is_painted(s):
                ball = self.hidden_ball[s]
                c, r = sphere_fit(self.p[ball])
            elif s in self.ball:
                ball = self.ball[s]
                c, r = self.eye_c[s]
            else:
                continue
            q = self.p[ball]
            g = np.array(cfg.get('gaze', [0, -1, 0]), float)
            g = (mirror_point(g) if s == 'R' else g) / np.linalg.norm(g)
            pole = g
            # an iris painted off the ball's pole (Pocket's glance to his right): the rest turns it sideways onto the
            # gaze, or the looks one way end where the rest already looks. Its downward tilt stays: half-lidded eyes
            # (Pocket's) need it to show the iris under the lid
            if s in cfg.get('rest_iris', {}):
                a = np.array(cfg['rest_iris'][s], float)
                a /= np.linalg.norm(a)
                ang = np.arctan2(g[1], g[0]) - np.arctan2(a[1], a[0])
                q_turned = rot_axis(q, c, np.array([0, 0, 1.0]), np.full(len(q), ang))
                self.rest[ball] = q_turned - q
                q = q_turned
                pole = rot_axis(a[None], np.zeros(3), np.array([0, 0, 1.0]), np.array([ang]))[0]
            k = np.cross(g, [0, 0, 1.0])
            k /= np.linalg.norm(k)

            def turn(pts, pitch, yaw):
                n = np.ones(len(pts))
                pts = rot_axis(pts, c, k, n * np.radians(pitch))
                return rot_axis(pts, c, np.array([0, 0, 1.0]), n * np.radians(yaw))

            looks = {'eyeLookUp': (cfg.get('up', 15), 0), 'eyeLookDown': (-cfg.get('down', 15), 0),
                     'eyeLookOut': (0, sx * cfg.get('out', 22)), 'eyeLookIn': (0, -sx * cfg.get('in', 22))}
            name = SIDES[s]
            for key, (pitch, yaw) in looks.items():
                d = np.zeros((self.nw, 3))
                d[ball] = turn(q, pitch, yaw) - q
                out[key + name] = d
                mid = np.zeros((self.nw, 3))
                mid[ball] = turn(q, pitch / 2, yaw / 2) - q - d[ball] / 2
                # small looks (Shiv's) are near linear: correctives under test_rig's floor would only be noise
                if np.abs(mid).max() > 5e-5:
                    out[key + name + '_mid'] = mid
            for up in ('eyeLookUp', 'eyeLookDown'):
                for across in ('eyeLookOut', 'eyeLookIn'):
                    d = np.zeros((self.nw, 3))
                    d[ball] = (turn(q, looks[up][0], looks[across][1]) - q
                               - out[up + name][ball] - out[across + name][ball])
                    if np.abs(d).max() > 5e-4:
                        out[f'{up}{name}_{across}{name}'] = d
            if cfg.get('iris', True):
                out.update(self.iris(ball, q, s, pole, c))
        return out

    def iris(self, ball, q, s, pole, c, inner=20, outer=40):
        d = q - c
        rho = np.linalg.norm(d, axis=1)
        u = d / rho[:, None]
        alpha = np.arccos(np.clip(u @ pole, -1, 1))
        perp = u - np.outer(u @ pole, pole)
        perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-9)
        fade = 1 - smoothstep(np.radians(inner), np.radians(outer), alpha)
        out = {}
        for key, k in (('irisLarge', 1.3), ('irisSmall', 0.75)):
            a2 = alpha * (1 + (k - 1) * fade)
            moved = c + rho[:, None] * (np.outer(np.cos(a2), pole) + np.sin(a2)[:, None] * perp)
            off = np.zeros((self.nw, 3))
            off[ball] = moved - q
            out[key + SIDES[s]] = off
        return out

    def build(self):
        out = {}
        for name in self.names():
            out[name] = self.key(name)
        for name in self.spec.get('mid', []):
            for n in ([sub(name, s) for s in 'LR'] if '{S}' in name else [name]):
                out[n + '_mid'] = self.key(n, 0.5) - 0.5 * out[n]
        if 'hold' in self.spec:
            keep = 1 - self.region(self.spec['hold'])
            for k in out:
                out[k] *= keep[:, None]
        if 'stick' in self.spec.get('bag', {}):
            self.stick(out, self.spec['bag'])
        for cfg in self.spec.get('ride', []):
            self.ride(out, cfg)
        for k, v in self.eye_keys(self.spec.get('eyes', {})).items():
            out[k] = out[k] + v if k in out else v
        return {k: v[self.h.weld].astype(np.float32) for k, v in out.items()}

    def bag(self, cfg):
        """The mouth bag for build.py's dark interior: skin in cfg's region hidden from the front by skin, 1 when the
        skin in front is over "inner" mm away, 2 over "deep" mm (build.py darkens faces reaching 2)."""
        where = np.where((self.region(cfg['region']) > 0.5) & self.skin)[0]
        tris = self.h.wco[self.h.weld[self.h.tris]]
        tris = tris[self.skin[self.h.weld[self.h.tris[:, 0]]]]
        fwd = np.tile([0.0, -1.0, 0.0], (len(where), 1))
        t, _ = ray_cast(self.p[where], fwd, tris, 0.06)
        out = np.zeros(self.nw, np.int8)
        out[where] = np.where(t > cfg.get('deep', 7) / 1000, 2, np.where(t > cfg.get('inner', 3) / 1000, 1, 0))
        out[where[~np.isfinite(t)]] = 0
        # "spread" (deg): skin hidden only straight ahead (lip under an overhanging lip) escapes along a tilted ray
        spread = np.radians(cfg.get('spread', 0))
        if spread:
            s, c = np.sin(spread), np.cos(spread)
            for d in ([0, -c, s], [0, -c, -s], [s, -c, 0], [-s, -c, 0]):
                t, _ = ray_cast(self.p[where], np.tile(d, (len(where), 1)), tris, 0.3)
                out[where[~np.isfinite(t)]] = 0
        # rays from the back of a pocket (Calico's) slip out through the slit between closed lips
        if 'dark' in cfg:
            out[(self.region(cfg['dark']) > 0.5) & self.skin] = 2
        return out

    def stick(self, out, cfg):
        """Mouth bag skin lying just behind the face (Apollo's floor sits 2 mm behind his lower cheek) takes the
        offsets of the face skin nearest it, so keys that move the two a little differently don't poke it through."""
        st = cfg['stick']
        bag = self.bag(cfg)
        inner = np.where((bag > 0) & (self.region(st['region']) > 0))[0]
        face = np.where(self.skin & (bag == 0))[0]
        d, j = cKDTree(self.p[face]).query(self.p[inner])
        mm = st.get('mm', 5) / 1000
        w = (1 - smoothstep(mm / 2, mm, d)) * self.region(st['region'])[inner]
        src = face[j]
        for k in out:
            out[k][inner] += (out[k][src] - out[k][inner]) * w[:, None]

    def ride(self, out, cfg):
        """Loose pieces in cfg's region take the mean offsets of the nearest skin in "on", smoothed over the piece:
        a solid moustache with the upper lip inside it (Lash's) must move with that lip or the lip pokes through.
        out holds (welded vertex, ...) arrays: key offsets here, bone weights in facebones.py."""
        if not out:
            return
        w = self.region(cfg['region'])
        idx = np.where((w > 0) & ~self.skin & ~self.balls)[0]
        on = np.where((self.region(cfg['on']) > 0.5) & self.skin)[0]
        _, j = cKDTree(self.p[on]).query(self.p[idx], k=cfg.get('near', 8))
        src = on[j]
        a = self.adj[idx][:, idx]
        deg = np.maximum(np.asarray(a.sum(1)).ravel(), 1)
        deg = deg.reshape((-1,) + (1,) * (next(iter(out.values())).ndim - 1))
        # keys in "own" keep the piece's own moves on top of the skin's (Violet's visor lash card sits in front of
        # her closed lid only with an extra push forward on blink)
        def names(key):
            return {n2 for n in cfg.get(key, []) for s in 'LR' for n1 in (sub(n, s),) for n2 in (n1, n1 + '_mid')}
        own = names('own')
        # keys in "skip" leave the piece on its own moves (Celeste's winged lash cards follow the lid op on blink:
        # riding the margin there leaves the wing above the closed line)
        skip = names('skip')
        for k in out:
            if k in skip:
                continue
            v = out[k][src].mean(1)
            for _ in range(cfg.get('smooth', 4)):
                v = 0.5 * v + 0.5 * (a @ v) / deg
            if k in own:
                out[k][idx] += v * w[idx].reshape(deg.shape)
            else:
                out[k][idx] += (v - out[k][idx]) * w[idx].reshape(deg.shape)

    def bag_cap(self, at):
        """The skin's hole nearest at (mm): a bag open at the back shows the body behind it through an open mouth.
        Returns the hole's border as one unwelded vertex per welded one, in order, for build.py to close."""
        t = self.h.weld[self.h.tris]
        t = t[self.skin[t[:, 0]]]
        e, n = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0,
                         return_counts=True)
        nb = {}
        for a, b in e[n == 1]:
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
        q = self.origin + np.asarray(at, float) / 1000
        ends = np.array(list(nb))
        start = ends[np.argmin(np.linalg.norm(self.p[ends] - q, axis=1))]
        loop, prev = [start], None
        while True:
            nxt = [v for v in nb[loop[-1]] if v != prev]
            assert len(nb[loop[-1]]) == 2 and len(loop) < 500, 'bag cap: the hole border is not a simple loop'
            if nxt[0] == start:
                break
            prev = loop[-1]
            loop.append(nxt[0])
        first = np.full(self.nw, -1)
        first[self.h.weld[::-1]] = np.arange(len(self.h.weld))[::-1]
        return first[loop]

    def tongue(self, cfg, keys, n_ring=14, n_len=16):
        """A tongue for a head with none, lying on the floor of its mouth (keys.py's shape, placed by the spec), and
        its offsets for every key in keys (unwelded head offsets). Returns co (world), tris, {key: offsets}."""
        o = self.origin
        tris_all = self.h.tris[self.skin[self.h.weld[self.h.tris[:, 0]]]]
        tc = self.h.wco[self.h.weld[tris_all]]
        top = o[2] + cfg['top'] / 1000

        def cast(pts, d):
            return ray_cast(np.asarray(pts, float), np.tile(d, (len(pts), 1)).astype(float), tc, 0.1)
        ys = o[1] + np.linspace(cfg['tip'], cfg['root'], n_len) / 1000
        down, _ = cast([[o[0], y, top] for y in ys], [0, 0, -1])
        up, _ = cast([[o[0], y, top] for y in ys], [0, 0, 1])
        assert np.isfinite(down).all() and np.isfinite(up).all(), 'tongue runs out of the mouth: move tip/root'
        floor, ceil = top - down, np.minimum(top + up, top)
        # the tip's ray can drop through the slit between the lips (Paige, Pocket): its cap vertex then hung down
        # to the chin as a spike
        if floor[0] < floor[1] - 0.005:
            floor[0], ceil[0] = floor[1], ceil[1]
        side, _ = cast([[o[0], y, (f + c) / 2] for y, f, c in zip(ys, floor, ceil)], [1, 0, 0])
        u = np.linspace(0, 1, n_len)
        prof = tongue_profile(u)
        hw = np.minimum(cfg['width'] / 2000, 0.85 * side) * prof
        hh = np.minimum(cfg['height'] / 2000, 0.45 * (ceil - floor)) * np.maximum(prof, 0.5)
        cz = floor + hh * 0.85 + cfg.get('gap', 0) / 1000
        co, tris, uu = tongue_tube(ys, cz, hw, hh, u, n_ring, 0.001, 0.002)
        co[:, 0] += o[0]

        # the followed keys move each vertex like the floor under it
        t, ti = cast(co, [0, 0, -1])
        assert (ti >= 0).all(), 'tongue vertex with no floor under it'
        hit = co - np.outer(t, [0, 0, 1])
        a, b, c = (tc[ti, k] for k in range(3))
        v0, v1, v2 = b - a, c - a, hit - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bary = np.c_[1 - bv - bw, bv, bw]
        corners = tris_all[ti]
        follow = [k for k in keys if k in cfg['follow'] or (k.endswith('_mid') and k[:-4] in cfg['follow'])]
        # "follow_share": a key that tips the floor's front down (Mo's jaw) carries the tongue only part way, so it
        # still shows over the lower lip
        share = cfg.get('follow_share', {})
        out = {k: np.zeros_like(co) for k in keys}
        for k in follow:
            out[k] = (keys[k][corners] * bary[:, :, None]).sum(1) * share.get(k.removesuffix('_mid'), 1)

        # out over the lower lip, as keys.py's: the front half slides out whole and rises to the lips, the back half
        # stretches
        lead = (1 - uu) ** 1.5
        _, ring = np.unique(uu, return_inverse=True)
        ring_z = (np.bincount(ring, weights=co[:, 2]) / np.bincount(ring))[ring]
        lift = np.maximum(o[2] + cfg['lift'] / 1000 - ring_z, 0)
        slide = 1 - smoothstep(0.35, 1.0, uu)
        droop = cfg.get('droop', 6) / 1000 * np.clip(1 - uu / 0.35, 0, 1) ** 2
        thin = -0.25 * (co[:, 2] - ring_z)
        # a followed tongueOut (the head's own key opens the jaw a little) carries the tongue with the floor too
        out['tongueOut'] = out['tongueOut'] + np.stack([cfg.get('spread', -0.1) * (co[:, 0] - o[0]) * lead, -cfg['reach'] / 1000 * slide,
                                                        (lift + thin) * slide - droop], 1)
        # rig.py peaks it at tongueOut 0.5: the tip reaches lip height before it slides through the lower lip
        # "hold": share of the half-way slide and droop held back, for teeth the tip must clear before it drops
        hold = cfg.get('hold', 0)
        out['tongueOut_mid'] = out['tongueOut_mid'] + np.stack([np.zeros(len(co)),
                                                                hold * 0.5 * cfg['reach'] / 1000 * slide,
                                                                0.5 * lift * slide + hold * 0.5 * droop], 1)
        return co, tris, out

    def controls(self):
        c = self.spec['controls']
        lift = c.get('lift', 6) / 1000

        def at(v):
            q = self.point(v, None, False)
            # on the skin under the point, lifted off it along its normal
            i = np.where(self.skin)[0]
            j = i[np.argmin(np.linalg.norm(self.p[i] - q, axis=1))] if c.get('snap', True) else None
            if j is None:
                return q
            return self.p[j] + self.h.wnrm[j] * lift

        fj = {'landmarks': {k: [round(float(x), 4) for x in at(v)] for k, v in c['landmarks'].items()}}
        for k in ('brow_mid', 'mouth', 'jaw'):
            fj[k] = [round(float(x), 4) for x in at(c[k])]
        if 'eye_target' in c:
            fj['eye_target'] = [round(float(x), 4) for x in self.point(c['eye_target'], None, False)]
            fj['eye_spacing'] = c['eye_spacing'] / 1000
        fj['face_box'] = [round(float(x), 4) for x in self.point(c['face_box'], None, False)]
        fj['scale'] = c.get('scale', 1.0)
        if self.used_morphs:
            # the game's morphs move far more than hand-made keys (Rem's blink 163 mm); test_rig allows for it
            fj['game_morphs'] = True
        return fj


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    hero = Hero(args[0])
    spec = json.load(open(os.path.join(ROOT, 'faces', hero.slug + '.json')))
    arrays = dict(np.load(os.path.join(hero.data, 'head.npz')))
    painted = None
    if 'painted_eye' in arrays:
        painted = tuple(float(v) for v in arrays.pop('painted_eye'))
        # open_mouth's probe Rig places the eyes from it too
        keys_mod.PAINTED = painted
    if 'lip_mid' in spec:
        keys_mod.LIP_MID = arrays['bone_head'] + np.asarray(spec['lip_mid'], float) / 1000
    if 'lip_path' in spec:
        keys_mod.LIP_PATH = arrays['bone_head'] + np.asarray(spec['lip_path'], float) / 1000
    # spec "rest": ops that reshape the head's rest (Celeste's smirk), each on the rest the ops before it left; every
    # key, region, bag and bone is then built on the moved rest, and build.py adds the same move to the mesh through
    # keys_rest.npy
    co0 = arrays['co']
    for o in spec.get('rest', []):
        h0 = fg.from_arrays(arrays)
        f0 = Face(h0, spec, arrays, painted)
        d = f0.op(o, 'L', False) + f0.op(o, 'R', True) if o.get('sym') else f0.op(o, None, False)
        arrays['co'] = arrays['co'] + d[h0.weld].astype(co0.dtype)
    rest0 = arrays['co'] - co0
    n_head, cut, split, bag_mesh = len(arrays['co']), None, None, None
    if spec.get('open'):
        floor = spec.get('bag_floor')
        floor = None if floor is None else float(arrays['bone_head'][2]) + floor / 1000
        arrays, h, n_head, cut, split, bag_mesh = open_mouth(arrays, floor, spec.get('bag_wrap', False))
        if split is not None:
            rest0 = np.concatenate([rest0, rest0[split['src']]])
    else:
        h = fg.from_arrays(arrays)
    face = Face(h, spec, arrays, painted)
    keys = face.build()
    if 'tongue' in spec:
        for k in ('tongueOut', 'tongueOut_mid'):
            keys.setdefault(k, np.zeros((len(h.co), 3), np.float32))
        tongue = face.tongue(spec['tongue'], keys)
    np.savez(os.path.join(hero.data, 'keys.npz'), **{k: v[:n_head] for k, v in keys.items()})
    for f in ('keys_split.npz', 'keys_cut.npy', 'keys_mouth.npz', 'keys_tongue.npz', 'keys_tongue_piece.npy',
              'keys_rest.npy'):
        if os.path.exists(os.path.join(hero.data, f)):
            os.remove(os.path.join(hero.data, f))
    rest = face.rest[h.weld][:n_head] + rest0
    if split is not None:
        # build.py moves the rest before it splits the lips, so the copies take their source's move
        assert np.allclose(rest[len(co0):], rest[split['src']], atol=1e-7)
        rest = rest[:len(co0)]
    if rest.any():
        np.save(os.path.join(hero.data, 'keys_rest.npy'), rest.astype(np.float32))
    if 'tongue_piece' in spec:
        np.save(os.path.join(hero.data, 'keys_tongue_piece.npy'), (face.region(spec['tongue_piece']) > 0.5)[h.weld][:n_head])
    if cut is not None:
        np.save(os.path.join(hero.data, 'keys_cut.npy'), cut)
    if split is not None:
        np.savez_compressed(os.path.join(hero.data, 'keys_split.npz'), **split)
    if bag_mesh is not None:
        np.savez_compressed(os.path.join(hero.data, 'keys_mouth.npz'), co=bag_mesh[0], tris=bag_mesh[1],
                            **{'key_' + k: v[n_head:] for k, v in keys.items()})
    if 'tongue' in spec:
        tco, ttris, tk = tongue
        np.savez_compressed(os.path.join(hero.data, 'keys_tongue.npz'), co=tco, tris=ttris,
                            **{'key_' + k: v.astype(np.float32) for k, v in tk.items()})
        print('tongue', len(tco), 'verts')
    bag_path = os.path.join(hero.data, 'keys_bag.npy')
    if 'bag' in spec:
        np.save(bag_path, face.bag(spec['bag'])[h.weld][:n_head])
    elif os.path.exists(bag_path):
        os.remove(bag_path)
    cap_path = os.path.join(hero.data, 'keys_bag_cap.npy')
    if 'cap' in spec.get('bag', {}):
        np.save(cap_path, face.bag_cap(spec['bag']['cap']))
    elif os.path.exists(cap_path):
        os.remove(cap_path)
    json.dump(face.controls(), open(os.path.join(hero.data, 'face.json'), 'w'), indent=1)
    print('hand-made keys', len(keys))
    rig_files = [os.path.join(hero.data, f) for f in ('facerig.json', 'facerig.npz')]
    if 'rig' in spec:
        rig, weights = FaceBones(face, spec, arrays).build()
        json.dump(rig, open(rig_files[0], 'w'), indent=1)
        np.savez_compressed(rig_files[1], **weights)
    else:
        for f in rig_files:
            if os.path.exists(f):
                os.remove(f)
    if '--regions' in sys.argv:
        regs = {}
        for name in spec.get('regions', {}):
            for s in ('L', 'R') if '{s}' in name else (None,):
                regs[sub(name, s)] = face.region(name, s, s == 'R')[h.weld].astype(np.float32)
        np.savez(os.path.join(hero.data, 'regions.npz'), **regs)
        print('regions', list(regs))


if __name__ == '__main__':
    main()
