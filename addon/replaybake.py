"""Replay Bake: a stretch of a replay as rigs keyed with what the game drew there, from the .dem alone (no game).

dlr_demo poses gives every animated entity's networked transform and pose recipe per tick, poserecipe evaluates the
recipes on the game's clips. Each hero and NPC becomes its rig with an action on its game bones in world space (the
armature stays at the origin, Blender world = game world as maps are built), so the same result plays on an
imported map and as puppets in the Deadlock render engine.

Game bone -> rig: a bone's game world transform W is entity transform x model-space pose. The puppet code maps rig
poses to the game as W = G * ArmatureWorld * Pose * Rest^-1 * K * Bind (gamerender.Puppet); the bake solves that for
Pose, with Bind from the model's skeleton (the rig's rest is built from it)."""
import math
import os
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from . import gamerender, poserecipe, s2res

TICK_RATE = 64
# gaps in an entity's poses up to this many frames are blended over; longer ones (dead, gone) fold the rig away
FILL_GAP = 4
BAKE_CHUNK = 256  # frames of matrices at a time
KEY_BATCH = 96  # key groups (bone x location/rotation/scale) reduced at a time
# what the keys may be off by after dropping keys a straight line between their neighbours gives
ROT_TOLERANCE = 0.0015
LOC_TOLERANCE = 0.0005
SCALE_TOLERANCE = 0.001
HERO_CLASS = 'CCitadelPlayerPawn'
ALIVE = 0


def extract(demo, first, last):
    """(header, records) of the demo's animated entities from tick first to last."""
    from .replay import _run
    fd, out = tempfile.mkstemp(suffix='.dlra')
    os.close(fd)
    try:
        _run('poses', demo, str(int(first)), str(int(last)), out, timeout=900)
        return poserecipe.read_poses(out)
    finally:
        os.remove(out)


class Track:
    """One entity in one form (model) over the stretch: its records in tick order."""

    def __init__(self, entity, serial, model, cls):
        self.entity, self.serial, self.model, self.cls = entity, serial, model, cls
        self.records = []
        self.slug = None
        self.label = ''

    @property
    def team(self):
        return self.records[0].team

    @property
    def hero(self):
        return self.cls == HERO_CLASS


def tracks(records, slugs):
    """Tracks by entity and model (a hero changing form, like Silver's wolf, starts a new one). slugs: {model id:
    rig slug}. A model's record ends its previous form's track like a removal."""
    out = {}
    current = {}
    for r in records:
        key = (r.entity, r.serial, r.model)
        old = current.get((r.entity, r.serial))
        if old is not None and old != key and r.topology != poserecipe.GONE:
            gone = poserecipe.Record()
            for f in poserecipe.Record.__slots__:
                setattr(gone, f, getattr(out[old].records[-1], f))
            gone.tick, gone.topology = r.tick, poserecipe.GONE
            out[old].records.append(gone)
        current[(r.entity, r.serial)] = key
        t = out.get(key)
        if t is None:
            t = out[key] = Track(r.entity, r.serial, r.model, r.cls)
            t.slug = slugs.get(r.model)
        t.records.append(r)
    return list(out.values())


def _entity_quaternion(angles):
    """The drawn rotation of an entity's model from its networked QAngle (pitch, yaw, roll, degrees): Rz(yaw)
    Ry(pitch) Rx(roll) turned half a circle. The networked yaw is 180 deg off what the game draws (heroes: eye yaw
    + 180 on every tick, troopers walk toward yaw + 180; 155078479, game 6913), checked against game frames."""
    p, y, r = (math.radians(a) for a in angles)
    y += math.pi
    qz = np.array([0, 0, math.sin(y / 2), math.cos(y / 2)])
    qy = np.array([0, math.sin(p / 2), 0, math.cos(p / 2)])
    qx = np.array([math.sin(r / 2), 0, 0, math.cos(r / 2)])
    return poserecipe.qmul(qz, poserecipe.qmul(qy, qx))


class Evaluated:
    """A track's world-space game bones at the scene's frames: data (frames, bones, 8) rows of pos xyz, scale,
    quat xyzw, have (frames,) where the entity is there and alive."""

    def __init__(self, track, bones, data, have):
        self.track, self.bones, self.data, self.have = track, bones, data, have


def evaluate(track, library, tables, head, frames, wanted):
    """Evaluated for the track at frames (demo ticks, fractional) for the anim skeleton bones named in wanted."""
    start = head['server_start_tick']
    topologies = {}
    ev = poserecipe.Evaluator(library, tables, track.records[0].graph)
    sk = ev.skeleton
    names = [b for b in wanted if b in sk.index]
    idx = np.array([sk.index[b] for b in names], int)
    data = np.zeros((len(frames), len(names), 8))
    have = np.zeros(len(frames), bool)
    records = track.records
    r_at = 0
    last_recipe, pose = None, None
    prev = None  # (tick, q, t, s, origin, rotation, scale, alive)
    f_at = 0
    tick = int(math.floor(frames[0])) if len(frames) else 0
    end = int(math.ceil(frames[-1])) if len(frames) else -1
    while tick <= end and f_at < len(frames):
        while r_at + 1 < len(records) and records[r_at + 1].tick <= tick:
            r_at += 1
        r = records[r_at] if records[r_at].tick <= tick else None
        state = None
        if r is not None and r.topology not in (poserecipe.GONE, poserecipe.NO_TOPOLOGY):
            if r.recipe != last_recipe:
                if r.topology not in topologies:
                    topologies[r.topology] = poserecipe.topology(bytes.fromhex(head['topologies'][r.topology]),
                                                                 tables.task_names)
                try:
                    pose = ev.evaluate(r, topologies[r.topology])
                    last_recipe = r.recipe
                except poserecipe.RecipeError:
                    if pose is None:
                        raise
            if pose is not None:
                q, t, s = sk.model(pose)
                state = (tick, q[idx], t[idx], s[idx], np.array(r.origin, float), _entity_quaternion(r.angles),
                         r.scale, r.life == ALIVE or not track.hero)
        while f_at < len(frames) and frames[f_at] <= tick:
            f = frames[f_at]
            if state is not None and prev is not None and prev[0] < f:
                a = (f - prev[0]) / (tick - prev[0])
                cur = _lerp_state(prev, state, a)
            else:
                cur = state
            if cur is not None and cur[7]:
                data[f_at] = _world(cur)
                have[f_at] = True
            f_at += 1
        prev = state
        tick += 1
    return Evaluated(track, names, data, have)


def _lerp_state(a, b, w):
    return (None, poserecipe.slerp(a[1], b[1], np.full(len(a[1]), w)), a[2] + (b[2] - a[2]) * w,
            a[3] + (b[3] - a[3]) * w, a[4] + (b[4] - a[4]) * w,
            poserecipe.slerp(a[5][None], b[5][None], np.array([w]))[0], a[6] + (b[6] - a[6]) * w, a[7] and b[7])


def _world(state):
    """Rows (pos xyz, scale, quat xyzw) in game world space of model-space bones under an entity transform."""
    _tick, q, t, s, origin, rot, scale, _alive = state
    out = np.empty((len(q), 8))
    out[:, :3] = origin + poserecipe.qrot(rot, t * scale)
    out[:, 3] = s * scale
    out[:, 4:] = poserecipe.qmul(np.broadcast_to(rot, q.shape), q)
    return out


# rig side

def _matrices(rows):
    """(..., 8) pos xyz, scale, quat xyzw -> (..., 4, 4)."""
    x, y, z, w = (rows[..., 4 + i] for i in range(4))
    s = rows[..., 3]
    m = np.zeros(rows.shape[:-1] + (4, 4), np.float64)
    m[..., 0, 0] = (1 - 2 * (y * y + z * z)) * s
    m[..., 0, 1] = 2 * (x * y - z * w) * s
    m[..., 0, 2] = 2 * (x * z + y * w) * s
    m[..., 1, 0] = 2 * (x * y + z * w) * s
    m[..., 1, 1] = (1 - 2 * (x * x + z * z)) * s
    m[..., 1, 2] = 2 * (y * z - x * w) * s
    m[..., 2, 0] = 2 * (x * z - y * w) * s
    m[..., 2, 1] = 2 * (y * z + x * w) * s
    m[..., 2, 2] = (1 - 2 * (x * x + y * y)) * s
    m[..., :3, 3] = rows[..., :3]
    m[..., 3, 3] = 1.0
    return m


def _quaternions(r):
    """(..., 3, 3) rotation matrices -> (..., 4) quaternions w x y z."""
    t = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    q = np.empty(r.shape[:-2] + (4,))
    cases = np.argmax(np.stack([t, r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]]), axis=0)
    for case in range(4):
        sel = cases == case
        m = r[sel]
        if case == 0:
            s = np.sqrt(1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]) * 2
            q[sel] = np.stack([s / 4, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s,
                               (m[:, 1, 0] - m[:, 0, 1]) / s], -1)
        elif case == 1:
            s = np.sqrt(1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]) * 2
            q[sel] = np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s, s / 4, (m[:, 0, 1] + m[:, 1, 0]) / s,
                               (m[:, 0, 2] + m[:, 2, 0]) / s], -1)
        elif case == 2:
            s = np.sqrt(1 + m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]) * 2
            q[sel] = np.stack([(m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 0, 1] + m[:, 1, 0]) / s, s / 4,
                               (m[:, 1, 2] + m[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(1 + m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]) * 2
            q[sel] = np.stack([(m[:, 1, 0] - m[:, 0, 1]) / s, (m[:, 0, 2] + m[:, 2, 0]) / s,
                               (m[:, 1, 2] + m[:, 2, 1]) / s, s / 4], -1)
    return q


def _fill_gaps(data, have):
    """Frames without a pose: short gaps are blended from both sides, longer ones keep the nearest pose. Returns the
    frames that stay empty for long (dead or gone)."""
    known = np.nonzero(have)[0]
    hold = np.zeros(len(have), bool)
    if not len(known):
        hold[:] = True
        return hold
    frames = np.nonzero(~have)[0]
    if not len(frames):
        return hold
    after = np.searchsorted(known, frames)
    before = np.clip(after - 1, 0, len(known) - 1)
    after = np.clip(after, 0, len(known) - 1)
    lo, hi = known[before], known[after]
    gap = np.where(hi > lo, hi - lo - 1, len(have))
    span = np.maximum(hi - lo, 1)
    t = np.where(hi > lo, (frames - lo) / span, 0.0)[:, None]
    a, b = data[lo], data[hi]
    flip = np.sum(a[..., 4:] * b[..., 4:], -1, keepdims=True) < 0
    b = b.copy()
    b[..., 4:] = np.where(flip, -b[..., 4:], b[..., 4:])
    t = t[..., None]
    blend = a * (1 - t) + b * t
    blend[..., 4:] /= np.linalg.norm(blend[..., 4:], axis=-1, keepdims=True)
    fill = gap <= FILL_GAP
    data[frames[fill]] = blend[fill]
    near = np.where(frames - lo <= hi - frames, lo, hi)
    data[frames[~fill]] = data[near[~fill]]
    hold[frames[~fill]] = True
    return hold


def _key_frames(values, tolerance):
    """Frames to key so straight lines between them stay within `tolerance` of every value (Ramer-Douglas-Peucker
    over all the channels of a group at once). values: (groups, frames, channels), tolerance: (groups,); returns a
    (groups, frames) mask. Splits every open segment of every group together: a Python loop per segment took
    seconds on minutes of frames."""
    count, n, channels = values.shape
    flat = values.reshape(-1, channels)
    keep = np.zeros(count * n, bool)
    keep[::n] = keep[n - 1::n] = True
    a = np.arange(count, dtype=np.int64) * n
    b = a + n - 1
    tol = tolerance.astype(values.dtype)
    while True:
        open_ = b - a >= 2
        a, b, tol = a[open_], b[open_], tol[open_]
        if not len(a):
            return keep.reshape(count, n)
        inner = b - a - 1
        seg = np.repeat(np.arange(len(a)), inner)
        starts = np.cumsum(inner) - inner
        rows = np.arange(len(seg)) - (starts - a - 1)[seg]
        t = ((rows - a[seg]) / (b - a)[seg]).astype(values.dtype)[:, None]
        err = (flat[b] - flat[a])[seg]
        err *= t
        err += flat[a][seg]
        err -= flat[rows]
        err = np.abs(err, out=err).max(1)
        worst = np.maximum.reduceat(err, starts)
        split = worst > tol
        # the first row of each segment at its worst error
        hit = np.nonzero(err == worst[seg])[0][::-1]
        mid = np.empty(len(a), np.int64)
        mid[seg[hit]] = rows[hit]
        a, b, mid, tol = a[split], b[split], mid[split], tol[split]
        keep[mid] = True
        a, b, tol = np.concatenate([a, mid]), np.concatenate([mid, b]), np.concatenate([tol, tol])


def solver_bones(arm, names):
    """The rig's bones the bake keys: game bones that aren't rebuilt by a constraint (twist, cloth follow)."""
    names = set(names)
    pbs = arm.pose.bones
    return [b.name for b in arm.data.bones if b.name in names and b.use_deform
            and 'Twist' not in pbs[b.name].constraints and 'Cloth Follow' not in pbs[b.name].constraints]


def _pose_source(arm, name, solved):
    """The solved bone whose pose a bone has: itself, or the one its last constraint copies whole (the weapon hold's
    helper copies root_motion while weapon_hold is off). None: it stays at rest."""
    if name in solved:
        return name
    cons = arm.pose.bones[name].constraints
    last = cons[-1] if len(cons) else None
    if (last is not None and last.type == 'COPY_TRANSFORMS' and last.target == arm and last.subtarget in solved
            and last.mix_mode == 'REPLACE' and last.target_space == last.owner_space == 'WORLD'):
        return last.subtarget
    return None


class BakePlan:
    """What a bake needs from the rig, read on the main thread so the solve can run on another one."""

    def __init__(self, arm, solved, bind):
        bones = arm.data.bones
        self.solved = solved
        at = {n: j for j, n in enumerate(solved)}
        # inverse of the puppet's local (Rest^-1 * K * Bind) per bone, and of the armature's game-world matrix
        self.to_pose = np.array([np.array((bones[n].matrix_local.inverted() @ gamerender.BLENDER_FROM_GAME @
                                           bind[n]).inverted()) for n in solved])
        self.from_world = np.array((gamerender.GAME_FROM_BLENDER @ arm.matrix_world).inverted())
        self.offset = np.empty((len(solved), 4, 4))
        self.rest_inv = np.empty((len(solved), 4, 4))  # inverse parent pose of bones whose parent stays at rest
        self.source = np.full(len(solved), -1)
        for j, n in enumerate(solved):
            b = bones[n]
            if b.parent is None:
                self.offset[j] = np.linalg.inv(np.array(b.matrix_local))
                self.rest_inv[j] = np.eye(4)
                continue
            self.offset[j] = np.linalg.inv(np.array(b.parent.matrix_local.inverted() @ b.matrix_local))
            parent = _pose_source(arm, b.parent.name, at)
            if parent:
                self.source[j] = at[parent]
            else:
                self.rest_inv[j] = np.linalg.inv(np.array(b.parent.matrix_local))
        self.root = next((j for j, n in enumerate(solved) if bones[n].parent is None), None)
        self.modes = [arm.pose.bones[n].rotation_mode for n in solved]

    def solve(self, data, have):
        """Keyed values per (bone, property) group: [(bone, property, values, key frame indices)]. data: (frames,
        solved bones, 8) world-space game bones. No bpy: safe on a worker thread."""
        data = data.copy()
        hidden = _fill_gaps(data, have)
        count, solved = len(have), self.solved
        posed = self.source >= 0
        sources, source_at = np.unique(self.source[posed], return_inverse=True)
        loc = np.empty((count, len(solved), 3))
        scale = np.empty((count, len(solved), 3))
        rot = np.empty((count, len(solved), 4))
        # a few hundred frames at a time: whole clips of 4x4 matrices run to gigabytes
        for lo in range(0, count, BAKE_CHUNK):
            hi = min(lo + BAKE_CHUNK, count)
            pose = self.from_world @ _matrices(data[lo:hi]) @ self.to_pose
            parent_inv = np.broadcast_to(self.rest_inv, pose.shape).copy()
            parent_inv[:, posed] = np.linalg.inv(pose[:, sources])[:, source_at]
            basis = self.offset @ parent_inv @ pose
            loc[lo:hi] = basis[..., :3, 3]
            scale[lo:hi] = np.linalg.norm(basis[..., :3, :3], axis=-2)
            rot[lo:hi] = _quaternions(basis[..., :3, :3] / scale[lo:hi, :, None, :])
        # each bone's quaternion stays in one hemisphere over time
        flips = np.sum(rot[1:] * rot[:-1], -1) < 0
        sign = np.concatenate([np.ones((1, rot.shape[1])), np.where(np.cumsum(flips, 0) % 2, -1.0, 1.0)])
        rot *= sign[..., None]
        if self.root is not None and hidden.any():
            # dead or gone: the whole rig folds away, and a puppet of it sends scale 0 (hidden in the game too)
            scale[hidden, self.root] = 0.0
        groups = []
        for j, (n, mode) in enumerate(zip(solved, self.modes)):
            if mode == 'QUATERNION':
                rotation = ('rotation_quaternion', rot[:, j], ROT_TOLERANCE)
            else:
                euler = np.array([Quaternion(q).to_euler(mode) for q in rot[:, j]])
                rotation = ('rotation_euler', np.unwrap(euler, axis=0), ROT_TOLERANCE * 2)
            groups += [(n, 'location', loc[:, j], LOC_TOLERANCE), (n, *rotation),
                       (n, 'scale', scale[:, j], SCALE_TOLERANCE)]
        keyed = np.empty((len(groups), count), bool)
        for lo in range(0, len(groups), KEY_BATCH):
            batch = groups[lo:lo + KEY_BATCH]
            values = np.zeros((len(batch), count, 4))
            for k, (_n, _prop, v, _tol) in enumerate(batch):
                values[k, :, :v.shape[1]] = v
            keyed[lo:lo + KEY_BATCH] = _key_frames(values, np.array([g[3] for g in batch]))
        if hidden.any():
            # folding away is a jump, not a slide
            edges = np.nonzero(np.diff(hidden.astype(np.int8)))[0]
            jumps = np.clip(np.concatenate([edges, edges + 1]), 0, count - 1)
            for k, group in enumerate(groups):
                if group[1] == 'scale':
                    keyed[k, jumps] = True
        return [(n, prop, values, np.nonzero(keyed[k])[0]) for k, (n, prop, values, _t) in enumerate(groups)]


def write_action(arm, groups, first, name):
    """A layered action with LINEAR keys from solved groups, set on the rig."""
    action = bpy.data.actions.new(name)
    slot = action.slots.new('OBJECT', arm.name)
    strip = action.layers.new('Replay').strips.new(type='KEYFRAME')
    bag = strip.channelbag(slot, ensure=True)
    for n, prop, values, keys in groups:
        frames = keys + float(first)
        for c in range(values.shape[1]):
            curve = bag.fcurves.new(f'pose.bones["{n}"].{prop}', index=c, group_name=n)
            curve.keyframe_points.add(len(keys))
            co = np.empty(2 * len(keys))
            co[0::2] = frames
            co[1::2] = values[keys, c]
            curve.keyframe_points.foreach_set('co', co)
            curve.keyframe_points.foreach_set('interpolation', [1] * len(keys))  # LINEAR
            curve.update()
    ad = arm.animation_data or arm.animation_data_create()
    ad.action = action
    ad.action_slot = slot
    return action


def clip_mode(arm):
    """What game poses on the rig want: FK limbs, nothing held by the weapon pose, the game's size."""
    for p in [k for k in arm.keys() if k.startswith('ik_') and isinstance(arm[k], float)]:
        arm[p] = 0.0
    for p in arm.get('clip_off', ['weapon_hold']):
        if p in arm:
            arm[p] = 0.0
    if 'game_size' in arm:
        arm['game_size'] = 1


def model_bind(read, model):
    """{bone: game model-space Matrix} of a model's bind pose (vmdl m_modelSkeleton)."""
    raw = read(model + '_c')
    if raw is None:
        raise poserecipe.RecipeError(f'{model} is not in the game files')
    sk = s2res.read_resource(raw).kv3('DATA').root.py().get('m_modelSkeleton', {})
    out, world = {}, []
    for i, name in enumerate(sk.get('m_boneName', [])):
        x, y, z, w = sk['m_boneRotParent'][i]
        s = sk['m_boneScaleParent'][i] if 'm_boneScaleParent' in sk else 1.0
        m = Quaternion((w, x, y, z)).to_matrix().to_4x4() @ Matrix.Diagonal((s, s, s, 1.0))
        m.translation = sk['m_bonePosParent'][i]
        p = sk['m_nParent'][i]
        world.append(world[p] @ m if p >= 0 else m)
        out[name] = world[-1]
    return out


def model_slugs(entries):
    """{model id: slug} for heroes.json entries (the demo names models by MurmurHash64B of their path)."""
    return {s2res.murmur64(h['model'].encode()): h['slug'] for h in entries if h.get('model')}
