"""Animation clips (.vnmclip_c, AnimGraph2) without Valve's tools: decode a clip's pose tracks and write new ones
into a game clip's DATA document. Pure Python and numpy.

A clip stores one track per skeleton bone (the .vnmskel's order), in parent space: rotation as a quaternion
(x, y, z, w), translation, uniform scale. Each frame is a run of uint16: 3 per animated rotation ("smallest
three", 15 bits per component plus the index of the dropped one), 3 per animated translation and 1 per animated
scale, each quantised over the track's range. Tracks that don't change over the clip are stored once in its
settings. After ValveResourceFormat's AnimationClip.cs (Esoterica's format)."""

import numpy as np

from . import s2res

R = 1 / np.sqrt(2)
SPAN = 2 * R
# a track counts as static when every frame is within this of the first: below what the uint16 steps can show
STATIC_ROT = 1e-6
STATIC_TRANSLATION = 1e-5
STATIC_SCALE = 1e-6
# range length Valve's compiler writes for static tracks (the decoder only reads the start)
STATIC_LENGTH = 0.10000000149011612


def decode_quaternions(data):
    """(n, 3) uint16 -> (n, 4) xyzw."""
    data = np.asarray(data, np.int64)
    v = np.stack([data[:, 0] & 0x7FFF, data[:, 1] & 0x7FFF, data[:, 2]], 1) * (SPAN / 0x7FFF) - R
    w = np.sqrt(np.maximum(0.0, 1.0 - (v * v).sum(1)))
    largest = ((data[:, 0] >> 14) & 2) | (data[:, 1] >> 15)
    out = np.empty((len(data), 4))
    for i in range(4):
        m = largest == i
        cols = [c for c in range(4) if c != i]
        out[np.ix_(m, cols)] = v[m]
        out[m, i] = w[m]
    return out


def encode_quaternions(q):
    """(n, 4) xyzw -> (n, 3) uint16, bit for bit what the game's compiler writes for the same quaternion."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    largest = np.argmax(np.abs(q), 1)
    q = np.where(q[np.arange(len(q)), largest][:, None] < 0, -q, q)
    rest = np.stack([np.delete(row, i) for row, i in zip(q, largest)]) if len(q) else np.zeros((0, 3))
    u = np.clip(np.round((rest + R) / SPAN * 0x7FFF), 0, 0x7FFF).astype(np.int64)
    out = np.empty((len(q), 3), np.int64)
    out[:, 0] = u[:, 0] | ((largest & 2) << 14)
    out[:, 1] = u[:, 1] | ((largest & 1) << 15)
    out[:, 2] = u[:, 2]
    return out.astype(np.uint16)


def unorm(values, start, length):
    return np.clip(np.round((np.asarray(values, np.float64) - start) / length * 0xFFFF), 0, 0xFFFF).astype(np.uint16)


def _range(r):
    return r['m_flRangeStart'], r['m_flRangeLength']


class Tracks:
    """rot (frames, bones, 4) xyzw, pos (frames, bones, 3), scale (frames, bones): parent-space bone transforms."""

    def __init__(self, rot, pos, scale):
        self.rot, self.pos, self.scale = rot, pos, scale

    @property
    def frames(self):
        return self.rot.shape[0]

    @property
    def bones(self):
        return self.rot.shape[1]


def decode(clip):
    """clip: the DATA document as plain python (Doc.root.py()) -> Tracks."""
    frames = clip['m_nNumFrames']
    settings = clip['m_trackCompressionSettings']
    data = np.frombuffer(bytes(clip['m_compressedPoseData']), '<u2')
    offsets = list(clip['m_compressedPoseOffsets'])
    n = len(settings)
    rot = np.zeros((frames, n, 4))
    pos = np.zeros((frames, n, 3))
    scale = np.ones((frames, n))
    stride = sum(3 * (not s['m_bIsRotationStatic']) + 3 * (not s['m_bIsTranslationStatic'])
                 + (not s['m_bIsScaleStatic']) for s in settings)
    if offsets != [f * stride for f in range(frames)] or len(data) < frames * stride:
        raise ValueError('clip pose data has an unexpected layout')
    rows = data[:frames * stride].reshape(frames, stride).astype(np.float64) if stride else np.zeros((frames, 0))
    col = 0
    for b, s in enumerate(settings):
        ranges = [_range(s[f'm_translationRange{a}']) for a in 'XYZ']
        if s['m_bIsRotationStatic']:
            rot[:, b] = s['m_constantRotation']
        else:
            rot[:, b] = decode_quaternions(data[:frames * stride].reshape(frames, stride)[:, col:col + 3])
            col += 3
        if s['m_bIsTranslationStatic']:
            pos[:, b] = [r[0] for r in ranges]
        else:
            for i in range(3):
                pos[:, b, i] = rows[:, col + i] / 0xFFFF * ranges[i][1] + ranges[i][0]
            col += 3
        s0, sl = _range(s['m_scaleRange'])
        if s['m_bIsScaleStatic']:
            scale[:, b] = s0
        else:
            scale[:, b] = rows[:, col] / 0xFFFF * sl + s0
            col += 1
    return Tracks(rot, pos, scale)


def _same_hemisphere(q):
    """Flip quaternions onto the first frame's side so a static check sees q and -q as equal."""
    sign = np.sign((q * q[:1]).sum(-1, keepdims=True))
    sign[sign == 0] = 1
    return q * sign


def encode(tracks):
    """Tracks -> (pose data bytes, track settings as plain python, frame offsets in uint16 units)."""
    frames, bones = tracks.frames, tracks.bones
    rot = tracks.rot / np.linalg.norm(tracks.rot, axis=-1, keepdims=True)
    settings, columns = [], []
    offset = 0
    for b in range(bones):
        q = _same_hemisphere(rot[:, b])
        t = tracks.pos[:, b]
        s = tracks.scale[:, b]
        rot_static = np.abs(q - q[0]).max() < STATIC_ROT
        lo, hi = t.min(0), t.max(0)
        tr_static = (hi - lo).max() < STATIC_TRANSLATION
        s_static = s.max() - s.min() < STATIC_SCALE
        entry = {'m_nTrackReadOffset': offset}
        if tr_static:
            ranges = [(float(t[0, i]), STATIC_LENGTH) for i in range(3)]
        else:
            # an axis that doesn't move still needs a length the decoder can scale by
            ranges = [(float(lo[i]), float(hi[i] - lo[i]) or STATIC_LENGTH) for i in range(3)]
        for a, r in zip('XYZ', ranges):
            entry[f'm_translationRange{a}'] = {'m_flRangeStart': r[0], 'm_flRangeLength': r[1]}
        if s_static:
            entry['m_scaleRange'] = {'m_flRangeStart': float(s[0]), 'm_flRangeLength': STATIC_LENGTH}
        else:
            entry['m_scaleRange'] = {'m_flRangeStart': float(s.min()), 'm_flRangeLength': float(s.max() - s.min())}
        entry['m_constantRotation'] = [float(x) for x in (q[0] if rot_static else (0.0, 0.0, 0.0, 1.0))]
        entry['m_bIsRotationStatic'] = bool(rot_static)
        entry['m_bIsTranslationStatic'] = bool(tr_static)
        entry['m_bIsScaleStatic'] = bool(s_static)
        if not rot_static:
            columns.append(encode_quaternions(q))
            offset += 3
        if not tr_static:
            columns.append(np.stack([unorm(t[:, i], *ranges[i]) for i in range(3)], 1))
            offset += 3
        if not s_static:
            sr = entry['m_scaleRange']
            columns.append(unorm(s, sr['m_flRangeStart'], sr['m_flRangeLength'])[:, None])
            offset += 1
        settings.append(entry)
    stride = offset
    data = (np.concatenate(columns, 1) if columns else np.zeros((frames, 0), np.uint16)).astype('<u2')
    return data.tobytes(), settings, [f * stride for f in range(frames)]


def _value(v):
    if isinstance(v, bool):
        return s2res.boolean(v)
    if isinstance(v, int):
        return s2res.integer(v)
    if isinstance(v, float):
        return s2res.Node(s2res.DOUBLE, v)
    if isinstance(v, str):
        return s2res.Node(s2res.STRING, v)
    if isinstance(v, (bytes, bytearray)):
        return s2res.Node(s2res.BLOB, bytes(v))
    if isinstance(v, dict):
        return s2res.Node(s2res.OBJECT, [(k, _value(x)) for k, x in v.items()])
    raise TypeError(type(v))


def _typed(t, values):
    # the short typed arrays count their items in a byte
    kind = s2res.ARRAY_AUX if len(values) < 256 else s2res.ARRAY_TYPED
    return s2res.Node(kind, [s2res.Node(t, v) for v in values], et=t)


def _floats(values):
    return _typed(s2res.DOUBLE, [float(x) for x in values])


def _object(d):
    node = s2res.Node(s2res.OBJECT, [])
    for k, v in d.items():
        node[k] = _floats(v) if isinstance(v, list) else _value(v)
    return node


def write_tracks(root, tracks, duration=None):
    """Puts tracks into a clip's DATA root node (s2res Node); events, sync track and the rest stay. duration
    defaults to the clip's own: the server plays the stock clip over its own length."""
    data, settings, offsets = encode(tracks)
    root['m_nNumFrames'] = s2res.Node(s2res.UINT32, tracks.frames)
    if duration is not None:
        root['m_flDuration'] = s2res.Node(s2res.DOUBLE, float(duration))
    root['m_compressedPoseData'] = s2res.Node(s2res.BLOB, data)
    kind = s2res.ARRAY_BYTE_LEN if len(settings) < 256 else s2res.ARRAY_TYPED
    root['m_trackCompressionSettings'] = s2res.Node(kind, [_object(s) for s in settings], et=s2res.OBJECT)
    root['m_compressedPoseOffsets'] = _typed(s2res.UINT32, offsets)
