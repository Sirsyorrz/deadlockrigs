"""Replay Bake: a stretch of a replay as rigs keyed with what the game drew there, from the .dem alone (no game).

dlr_demo poses gives every animated entity's networked transform and pose recipe per tick, poserecipe evaluates the
recipes on the game's clips. Each hero and NPC becomes its rig with an action on its game bones in world space (the
armature object follows the entity, Blender world = game world as maps are built), so the same result plays on an
imported map and as puppets in the Deadlock render engine.

Game bone -> rig: a bone's game world transform W is entity transform E x model-space pose M. The puppet code maps
rig poses to the game as W = G * ArmatureWorld * Pose * Rest^-1 * K * Bind (gamerender.Puppet). The armature object
is keyed to carry E (ArmatureWorld = K E G), so the rig's control bones the bake doesn't key travel with the entity,
and the bones are solved for M with the armature at rest: Pose = K M Bind^-1 K^-1 Rest."""
import math
import os
import tempfile
import threading
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from . import gamerender, poserecipe, ragdolls, replayfx, s2res, uitext

TICK_RATE = 64
FOLD_SCALE = 1e-4
DEFAULT_NEAR = 30.0  # meters from a baked entity an effect on no entity is kept at, when NPCs aren't picked by distance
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
# recipes from this long before In are read too: a recipe can read a pose cached by an earlier one, and a held recipe
# needs the last fresh one
WARM_TICKS = 192
# the panel's NPC kinds: scene property dlr_bake_<key> -> (label, description, default, classes)
NPC_GROUPS = {
    'troopers': ('Troopers', 'Lane troopers, melee troopers and medics', True, ('CNPC_Trooper',)),
    'guardians': ('Guardians', 'The first objective in each lane', True, ('CNPC_TrooperBoss',)),
    'walkers': ('Walkers', 'The second objective in each lane', True, ('CNPC_Boss_Tier2',)),
    'base_guardians': ('Base Guardians', 'The pairs at each base entrance', True, ('CNPC_BarrackBoss',)),
    'patrons': ('Patrons', 'The Archmother and the Hidden King', True, ('CNPC_Boss_Tier3',)),
    'midboss': ('Mid-boss', 'In its pit under the middle of the map', True, ('CNPC_MidBoss',)),
    'neutrals': ('Neutral Camps', 'Jungle camp creatures (some only hold their pose)', False,
                 ('CNPC_TrooperNeutral',)),
}
# one of each in a match (per team): baked without the kind's collection and the entity number
SINGLE = {'CNPC_Boss_Tier3', 'CNPC_MidBoss'}
UNIT = 0.0254
LONG_RANGE = 180  # seconds over which the panel warns the bake gets slow


def extract(demo, first, last, heroes=None, npcs=None, radius=0.0):
    """(header, records) of the demo's animated entities from tick first to last. heroes: pawn indices (None: all),
    npcs: NPC classes (None: all), radius: game units an NPC must come within of a picked hero (0: anywhere)."""
    from .replay import _run
    fd, out = tempfile.mkstemp(suffix='.dlra')
    os.close(fd)
    pick = []
    if heroes is not None or npcs is not None or radius:
        pick = [','.join(str(h) for h in heroes) if heroes is not None else 'all',
                ','.join(npcs) if npcs is not None else 'all', f'{radius:g}']
        pick = [p or 'none' for p in pick]
    try:
        _run('poses', demo, str(int(first)), str(int(last)), out, *pick, timeout=900)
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


# Drawn at their networked yaw, not half a circle off: the Mid-boss (networked 0 like its camp's spawn angle, the
# others are their spawn angle + 180; 155078479 against game frames, game 6913).
DRAWN_AT_NETWORKED_YAW = {'CNPC_MidBoss'}


def _entity_quaternion(angles, turned=True):
    """The drawn rotation of an entity's model from its networked QAngle (pitch, yaw, roll, degrees): Rz(yaw)
    Ry(pitch) Rx(roll) turned half a circle. The networked yaw is 180 deg off what the game draws (heroes: eye yaw
    + 180 on every tick, troopers walk toward yaw + 180, Patrons, Walkers, Base Guardians; 155078479, game 6913),
    checked against game frames. turned False: as networked (DRAWN_AT_NETWORKED_YAW)."""
    p, y, r = (math.radians(a) for a in angles)
    if turned:
        y += math.pi
    qz = np.array([0, 0, math.sin(y / 2), math.cos(y / 2)])
    qy = np.array([0, math.sin(p / 2), 0, math.cos(p / 2)])
    qx = np.array([math.sin(r / 2), 0, 0, math.cos(r / 2)])
    return poserecipe.qmul(qz, poserecipe.qmul(qy, qx))


class Evaluated:
    """A track at the scene's frames: data (frames, bones, 8) its game bones in model space (entity scale in), and
    entity (frames, 8) its drawn transform in game world space, rows of pos xyz, scale, quat xyzw; have (frames,)
    where the entity is there and alive."""

    def __init__(self, track, bones, data, entity, have):
        self.track, self.bones, self.data, self.entity, self.have = track, bones, data, entity, have


def evaluate(track, library, tables, head, frames, wanted):
    """Evaluated for the track at frames (demo ticks, fractional) for the anim skeleton bones named in wanted."""
    topologies = {}
    ev = poserecipe.Evaluator(library, tables, track.records[0].graph)
    sk = ev.skeleton
    # model and animation skeletons can differ in case (Mo & Krill: rider_arm_upper_L / rider_arm_upper_l)
    lower = {b.lower(): i for b, i in sk.index.items()}
    names = [b for b in wanted if b.lower() in lower]
    idx = np.array([lower[b.lower()] for b in names], int)
    data = np.zeros((len(frames), len(names), 8))
    entity = np.zeros((len(frames), 8))
    have = np.zeros(len(frames), bool)
    records = track.records
    r_at = 0
    last_recipe, pose = None, None
    turned = track.cls not in DRAWN_AT_NETWORKED_YAW
    prev = None  # (tick, q, t, s, origin, rotation, scale, alive)
    f_at = 0
    # from the first record on, so cached poses and held recipes before In are there
    tick = min(int(math.floor(frames[0])), records[0].tick) if len(frames) else 0
    end = int(math.ceil(frames[-1])) if len(frames) else -1
    while tick <= end and f_at < len(frames):
        while r_at + 1 < len(records) and records[r_at + 1].tick <= tick:
            r_at += 1
        r = records[r_at] if records[r_at].tick <= tick else None
        state = None
        if r is not None and r.topology not in (poserecipe.GONE, poserecipe.NO_TOPOLOGY):
            if r.topology not in topologies:
                topologies[r.topology] = poserecipe.topology(bytes.fromhex(head['topologies'][r.topology]),
                                                             tables.task_names)
            if r.recipe != last_recipe:
                try:
                    pose = ev.evaluate(r, topologies[r.topology])
                    last_recipe = r.recipe
                except poserecipe.RecipeError:
                    if pose is None:
                        raise
            if pose is not None:
                q, t, s = sk.model(pose)
                # a recipe sampling no clip is the graph at rest: the game hides the hero then (Mo & Krill
                # burrowed: reference pose, 3 m under the street)
                shown = any(n == 'CNmSampleTask' for n, _ in topologies[r.topology])
                state = (tick, q[idx], t[idx], s[idx], np.array(r.origin, float), _entity_quaternion(r.angles, turned),
                         r.scale, (r.life == ALIVE or not track.hero) and shown)
        while f_at < len(frames) and frames[f_at] <= tick:
            f = frames[f_at]
            if state is not None and prev is not None and prev[0] < f:
                a = (f - prev[0]) / (tick - prev[0])
                cur = _lerp_state(prev, state, a)
            else:
                cur = state
            if cur is not None and cur[7]:
                data[f_at], entity[f_at] = _rows(cur)
                have[f_at] = True
            f_at += 1
        prev = state
        tick += 1
    return Evaluated(track, names, data, entity, have)


def _there_from(track, tick):
    """The track's entity is there at or after the tick. dlr_demo only writes a record when the entity changed, so
    one standing still (a barrack guardian, an idle Walker) has its last record before In."""
    before = [r for r in track.records if r.tick <= tick]
    if before and before[-1].topology != poserecipe.GONE:
        return True
    return any(r.topology != poserecipe.GONE and r.tick > tick for r in track.records)


def _lerp_state(a, b, w):
    return (None, poserecipe.slerp(a[1], b[1], np.full(len(a[1]), w)), a[2] + (b[2] - a[2]) * w,
            a[3] + (b[3] - a[3]) * w, a[4] + (b[4] - a[4]) * w,
            poserecipe.slerp(a[5][None], b[5][None], np.array([w]))[0], a[6] + (b[6] - a[6]) * w, a[7] and b[7])


def _rows(state):
    """(bone rows in model space with the entity's scale, entity row in game world space), rows of pos xyz, scale,
    quat xyzw."""
    _tick, q, t, s, origin, rot, scale, _alive = state
    out = np.empty((len(q), 8))
    out[:, :3] = t * scale
    out[:, 3] = s * scale
    out[:, 4:] = q
    return out, np.array([*origin, 1.0, *rot])


# game world -> Blender world as a quaternion (xyzw): maps are built turned -90 deg about Z
_TURN = np.array([0.0, 0.0, -math.sin(math.pi / 4), math.cos(math.pi / 4)])


def object_keys(entity, have):
    """Keyed (property, values, key frame indices) of the armature object carrying the entity: Blender location,
    rotation_quaternion (wxyz). The armature's own space is then game model space through K (as at rest)."""
    rows = entity[:, None].copy()
    _fill_gaps(rows, have)
    rows = rows[:, 0]
    loc = poserecipe.qrot(_TURN, rows[:, :3]) * gamerender.UNIT
    q = poserecipe.qmul(_TURN, poserecipe.qmul(rows[:, 4:], poserecipe.qinv(_TURN)))
    flips = np.sum(q[1:] * q[:-1], -1) < 0
    q *= np.concatenate([[1.0], np.where(np.cumsum(flips) % 2, -1.0, 1.0)])[:, None]
    wxyz = q[:, [3, 0, 1, 2]]
    out = []
    for prop, values, tol in (('location', loc, LOC_TOLERANCE), ('rotation_quaternion', wxyz, ROT_TOLERANCE)):
        keys = _key_frames(values[None], np.array([tol]))[0]
        out.append((None, prop, values, np.nonzero(keys)[0]))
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
        # every top bone: some rigs have the pelvis beside root_motion, not under it (Haze)
        self.tops = [j for j, n in enumerate(solved) if bones[n].parent is None]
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
        if self.tops and hidden.any():
            # dead or gone: the whole rig folds away (a puppet of it is a speck in the game too). Not 0: Preserve
            # Volume skinning turns a zero-scale bone into a blob (Victor's head)
            scale[np.ix_(hidden, self.tops)] = FOLD_SCALE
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
    """A layered action with LINEAR keys from solved groups (bone None: the object's own property), set on the
    rig."""
    action = bpy.data.actions.new(name)
    slot = action.slots.new('OBJECT', arm.name)
    strip = action.layers.new('Replay').strips.new(type='KEYFRAME')
    bag = strip.channelbag(slot, ensure=True)
    for n, prop, values, keys in groups:
        frames = keys + float(first)
        for c in range(values.shape[1]):
            if n is None:
                curve = bag.fcurves.new(prop, index=c, group_name='Object Transforms')
            else:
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


# the job

def _plural(name):
    return name + ('es' if name.endswith(('s', 'x', 'sh', 'ch')) else 's')


def _label(track, players):
    from . import hero_name
    name = hero_name(track.slug)
    if track.hero:
        player = players.get(track.entity)
        return f'{name} ({player})' if player else name
    return name if track.cls in SINGLE else f'{name} {track.entity}'


class BakeJob:
    """Reads and evaluates the replay on a thread; the main thread puts each finished entity on its rig (step)."""

    def __init__(self, context, demo, first_frame, last_frame, heroes, npcs, radius):
        from . import game_pak, heroes as hero_list, rig_path, tools_module
        scene = context.scene
        self.scene = scene
        self.fps = scene.render.fps / scene.render.fps_base
        self.first_frame, self.last_frame = first_frame, last_frame
        self.frames = [f * TICK_RATE / self.fps for f in range(first_frame, last_frame + 1)]
        self.demo = demo
        self.pick = (heroes, npcs, radius / UNIT if radius else 0.0)
        entries = hero_list()
        self.models = {h['slug']: h['model'] for h in entries if h.get('model')}
        self.codenames = {h['slug']: h['codename'] for h in entries if h.get('codename')}
        self.tree = ragdolls.sight(scene) if scene.dlr_bake_effects else None
        self.slugs = model_slugs(entries)
        self.rigged = {slug for slug in self.models if os.path.exists(rig_path(slug, context))}
        pak = game_pak(context)
        mods = tools_module('mods')
        self.read = lambda path: mods.read(pak, path)
        self.pak = pak
        self.lengths = _effect_lengths() if scene.dlr_bake_effects else None
        self.effects = []
        self.effects_error = ''
        self.players = {p.entity: p.player for p in scene.dlr_replay_players}
        self.ready = []
        self.lock = threading.Lock()
        self.status = 'Reading the replay'
        self.total = 0
        self.evaluated = 0
        self.baked = 0
        self.skipped = []
        self.error = ''
        self.cancel = False
        self.done_reading = False
        self.root = None
        self.firsts = {}
        self.groups = {}
        self.started = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            first = max(0, int(math.floor(self.frames[0])) - WARM_TICKS)
            last = int(math.ceil(self.frames[-1])) + 1
            head, records = extract(self.demo, first, last, *self.pick)
            tables = poserecipe.Tables(head['tables'])
            library = poserecipe.Library(self.read)
            todo = []
            for track in tracks(records, self.slugs):
                if not _there_from(track, self.frames[0]):
                    continue  # left before In
                if track.slug is None:
                    continue  # no rig for this model (lane zipline cars, the Sinner's Sacrifice vault)
                if track.slug not in self.rigged:
                    self.skipped.append(track.slug)
                    continue
                todo.append(track)
            self.total = len(todo)
            caught = ragdolls.captured(self.demo)
            fx = None
            if self.lengths is not None:
                try:
                    fx = replayfx.Effects(self.demo, self.pak, self.frames, self.pick[2] or DEFAULT_NEAR / UNIT,
                                          replayfx.weapon_tracers(self.read, self.codenames), self.tree)
                except Exception as error:  # the bake goes on without effects; the panel says why
                    self.effects_error = str(error) or type(error).__name__
            attachments = {}
            binds = {}
            for track in todo:
                if self.cancel:
                    return
                self.status = f'Working out poses ({self.evaluated + 1} of {self.total})'
                if track.slug not in binds:
                    binds[track.slug] = model_bind(self.read, self.models[track.slug])
                bind = binds[track.slug]
                try:
                    ev = evaluate(track, library, tables, head, self.frames, list(bind))
                    alive = ev.have.copy()
                    if track.hero and caught:
                        ragdolls.splice(ev, caught, self.frames)
                    if fx is not None and track.entity in fx.wanted:
                        if track.slug not in attachments:
                            attachments[track.slug] = replayfx.model_attachments(self.read, self.models[track.slug])
                        fx.add(track.entity, ev, attachments[track.slug], alive, _weapon(track))
                except poserecipe.RecipeError as error:
                    self.skipped.append(f'{track.slug} ({error})')
                    continue
                finally:
                    self.evaluated += 1
                with self.lock:
                    self.ready.append((ev, bind))
            if fx is not None and not self.cancel:
                self.status = 'Placing effects'
                try:
                    self.effects = fx.place(self.first_frame, self.fps, self.lengths)
                    self.lengths.save()
                except Exception as error:
                    self.effects_error = str(error) or type(error).__name__
        except Exception as error:  # the thread's error is shown in the panel, not lost
            self.error = str(error) or type(error).__name__
        finally:
            self.done_reading = True

    @property
    def busy(self):
        return not self.done_reading or bool(self.ready)

    @property
    def progress(self):
        """0..1 over reading (a tenth), working out poses and putting them on rigs."""
        if not self.total:
            return 0.05 if not self.done_reading else 1.0
        return 0.1 + 0.45 * self.evaluated / self.total + 0.45 * self.baked / self.total

    def step(self):
        """Puts the entities read so far on rigs. False when the job is over."""
        with self.lock:
            batch, self.ready = self.ready, []
        for ev, bind in batch:
            if self.cancel:
                break
            self._bake(ev, bind)
        if self.done_reading and not self.ready:
            self._finish()
            return False
        return True

    def _collection(self):
        if self.root is None:
            seconds = (self.first_frame / self.fps, self.last_frame / self.fps)
            span = '-'.join(f'{int(t // 60)}:{int(t % 60):02d}' for t in seconds)
            name = os.path.splitext(os.path.basename(self.demo))[0]
            self.root = bpy.data.collections.new(f'Replay {name} {span}')
            self.root['dlr_replay_bake'] = self.demo
            self.scene.collection.children.link(self.root)
        return self.root

    def _bake(self, ev, bind):
        from . import hero_name, load_rig, npcs, rig_path
        track = ev.track
        root = self._collection()
        if track.hero or track.slug not in self.firsts:
            colls = load_rig(rig_path(track.slug), track.slug)
            if not colls:
                self.skipped.append(track.slug)
                return
            coll = colls[0]
            if not track.hero:
                self.firsts[track.slug] = coll
        else:
            coll = npcs.copy_rig(self.firsts[track.slug])
        coll.name = _label(track, self.players)
        if track.hero or track.cls in SINGLE:
            root.children.link(coll)
        else:
            group = self.groups.get(track.slug)
            if group is None:
                group = self.groups[track.slug] = bpy.data.collections.new(_plural(hero_name(track.slug)))
                root.children.link(group)
            group.children.link(coll)
        arm = npcs.rig_of(coll)
        arm.matrix_world = Matrix.Identity(4)
        arm.rotation_mode = 'QUATERNION'
        arm['dlr_replay_entity'] = track.entity
        clip_mode(arm)
        solved = solver_bones(arm, ev.bones)
        order = [ev.bones.index(n) for n in solved]
        plan = BakePlan(arm, solved, bind)
        groups = plan.solve(ev.data[:, order], ev.have) + object_keys(ev.entity, ev.have)
        write_action(arm, groups, self.first_frame, f'{coll.name} replay')
        self.baked += 1

    def _finish(self):
        from . import register_rig_ui, riglight
        if self.effects and not self.cancel:
            _effect_holders(self._collection(), self.effects)
        if self.root is not None:
            register_rig_ui()
            riglight.light_rigs(self.scene)
        self.status = 'Cancelled' if self.cancel else 'Done'
        self.ended = time.time()


def _weapon(track):
    """Whose gun the track's shots come from (replayfx.weapon_tracers keys)."""
    if track.hero:
        return track.slug
    return 'trooper' if track.slug and track.slug.endswith(('_trooper', '_medic')) else None


def _effect_lengths():
    """replayfx.Lengths with the add-on's particle library; one that guesses when the game files can't be read."""
    from . import particles, tools_module, user_dir
    path = os.path.join(user_dir('replay_effects'), 'lengths.json')
    try:
        particles.bridge_particles()
        session = tools_module('deadlock_bridge.session')
        plib = tools_module('deadlock_bridge.core.particles')
        system = tools_module('deadlock_bridge.core.particles.system')
        return replayfx.Lengths(system, plib.library(session.content()), path)
    except Exception as error:  # noqa: BLE001
        print(f'Replay effects: no particle library ({error})')
        return replayfx.Lengths(None, None, path)


def _effect_holders(root, effects):
    """An empty per baked effect, in the game world's frame, that the Deadlock render engine fires."""
    coll = bpy.data.collections.new('Effects')
    root.children.link(coll)
    for data in effects:
        stem = os.path.splitext(os.path.basename(data['path']))[0]
        ob = bpy.data.objects.new(f'{stem} {data["tick"]}', None)
        ob.empty_display_type = 'SPHERE'
        ob.empty_display_size = 0.05
        # its control points are in game world units and axes (gamerender.GameEffect.placements)
        ob.matrix_world = Matrix.Rotation(-math.pi / 2, 4, 'Z')
        data = {k: v for k, v in data.items() if k != 'tick'}
        ob[gamerender.EFFECT_KEY] = data
        ob[gamerender.EFFECT_REPLAY_KEY] = True
        coll.objects.link(ob)


_job = [None]


def _job_poll():
    job = _job[0]
    if job is None:
        return None
    try:
        going = job.step()
    except Exception as error:
        job.error = str(error) or type(error).__name__
        job.done_reading = True
        going = False
    for area in bpy.context.screen.areas if bpy.context.screen else ():
        if area.type == 'VIEW_3D':
            area.tag_redraw()
    return 0.2 if going else None


def bake_range(scene):
    """(first, last) frames to bake: the timeline's preview range when it is on, else its start and end."""
    if scene.use_preview_range:
        return scene.frame_preview_start, scene.frame_preview_end
    return scene.frame_start, scene.frame_end


class DLR_OT_replay_read(bpy.types.Operator):
    bl_idname = 'dlr.replay_read'
    bl_label = 'Read Replay'
    bl_description = ('List the replay\'s heroes and make the timeline the match (frame f is f / fps seconds in), '
                      'without the game')

    def execute(self, context):
        from . import replay
        scene = context.scene
        path = bpy.path.abspath(scene.dlr_replay_path)
        if not os.path.isfile(path):
            self.report({'ERROR'}, 'Pick a replay file (.dem) first')
            return {'CANCELLED'}
        try:
            info = replay.demo_info(path)
        except Exception as error:
            self.report({'ERROR'}, f'Could not read the replay: {error}')
            return {'CANCELLED'}
        replay.list_players(scene, info)
        rate = scene.render.fps / scene.render.fps_base
        scene.frame_start = 0
        scene.frame_end = max(1, int((info['ticks'] - TICK_RATE) * rate / TICK_RATE))
        return {'FINISHED'}


class DLR_OT_replay_bake(bpy.types.Operator):
    bl_idname = 'dlr.replay_bake'
    bl_label = 'Bake'
    bl_description = ('Put the ticked heroes, and the NPCs picked below, on their rigs with what they did over the '
                      'timeline (its preview range when that is on). Reads the replay file: no game needed. With the '
                      'game playing this replay, it first plays their deaths there to record the ragdolls')

    @classmethod
    def poll(cls, context):
        return (_job[0] is None or not _job[0].busy) and (_capture[0] is None or _capture[0].finished)

    def invoke(self, context, event):
        scene = context.scene
        rate = scene.render.fps / scene.render.fps_base
        first, last = bake_range(scene)
        seconds = (last - first) / rate
        if seconds > LONG_RANGE:
            return context.window_manager.invoke_confirm(
                self, event, title='Bake a long stretch?',
                message=f'{seconds / 60:.0f} minutes of replay: this can take a long time. Set Start and End (or the '
                        f'preview range) around what you want first',
                confirm_text='Bake', icon='WARNING')
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        path = bpy.path.abspath(scene.dlr_replay_path)
        if not os.path.isfile(path):
            self.report({'ERROR'}, 'Pick a replay file (.dem) first')
            return {'CANCELLED'}
        if not scene.dlr_replay_players:
            bpy.ops.dlr.replay_read()
        first, last = bake_range(scene)
        heroes = [p.entity for p in scene.dlr_replay_players if p.bake]
        mode = scene.dlr_bake_npcs
        classes = []
        if mode != 'NONE':
            for group in NPC_GROUPS:
                if getattr(scene, f'dlr_bake_{group}'):
                    classes += NPC_GROUPS[group][3]
        if not heroes and not classes:
            self.report({'ERROR'}, 'Tick a hero or pick NPCs')
            return {'CANCELLED'}
        radius = scene.dlr_bake_radius if mode == 'NEAR' else 0.0
        bake = (path, first, last, heroes, classes, radius)
        todo = _uncaptured(context)
        if todo:
            # the game plays the deaths first; the bake starts when it is through (_capture_poll)
            _capture[0] = ragdolls.CaptureJob(_capture_target(context)[0], path, todo, ragdolls.sight(scene))
            _capture[0].bake = bake
            bpy.app.timers.register(_capture_poll, first_interval=0.3)
        else:
            missing = _missing_ragdolls(context, path)
            if missing:
                self.report({'WARNING'}, f'{missing} death{"s" if missing > 1 else ""} without a ragdoll: those heroes '
                                         'vanish when they die. Play this replay in the game, then bake again')
            _start_bake(context, bake)
        return {'FINISHED'}


def _start_bake(context, bake):
    _job[0] = BakeJob(context, *bake)
    if not bpy.app.timers.is_registered(_job_poll):
        bpy.app.timers.register(_job_poll, first_interval=0.5)


_capture = [None]


def _capture_target(context):
    """(link, demo path) while the game plays the chosen replay, else None."""
    scene = context.scene
    lk = gamerender._link
    path = bpy.path.abspath(scene.dlr_replay_path)
    if (lk is None or not lk.running or lk.replay is None or not lk.replay.path or not os.path.isfile(path)
            or os.path.normcase(os.path.abspath(lk.replay.path)) != os.path.normcase(os.path.abspath(path))):
        return None
    return lk, path


def _range_deaths(context, path):
    scene = context.scene
    rate = scene.render.fps / scene.render.fps_base
    first, last = bake_range(scene)
    victims = {p.entity for p in scene.dlr_replay_players if p.bake}
    return ragdolls.deaths(path, victims, first * TICK_RATE / rate, last * TICK_RATE / rate)


def _missing_ragdolls(context, path):
    """How many deaths in the bake range have no captured ragdoll."""
    try:
        return len(set(_range_deaths(context, path)) - ragdolls.captured_keys(path))
    except Exception:  # a replay dlr_demo can't read: the bake says why
        return 0


def _uncaptured(context):
    """Deaths in the bake range with no ragdoll yet, when the game plays this replay to capture them; else []."""
    target = _capture_target(context)
    if target is None:
        return []
    try:
        wanted = _range_deaths(context, target[1])
    except Exception:  # a replay dlr_demo can't read: the bake says why
        return []
    done = ragdolls.captured_keys(target[1])
    return [d for d in wanted if d not in done]


def _capture_poll():
    job = _capture[0]
    for area in bpy.context.screen.areas if bpy.context.screen else ():
        if area.type == 'VIEW_3D':
            area.tag_redraw()
    if job is None or not job.finished:
        return 0.3
    from . import replay
    scene = bpy.context.scene
    replay.request_seek(scene.frame_current, replay.fps(scene))
    if not job.cancel:
        _start_bake(bpy.context, job.bake)
    return None


def _draw_deaths(context, col):
    scene = context.scene
    path = bpy.path.abspath(scene.dlr_replay_path)
    if not os.path.isfile(path):
        return
    try:
        wanted = _range_deaths(context, path)
    except Exception:  # a replay dlr_demo can't read: the bake says why
        return
    if not wanted:
        return
    have = len(set(wanted) & ragdolls.captured_keys(path))
    uitext.label(context, col, f'Ragdolls: {have} of {len(wanted)} deaths captured', icon='ARMATURE_DATA')
    if have < len(wanted):
        if _capture_target(context) is not None:
            uitext.label(context, col, 'Bake plays the rest in the game first (about 15 s each)', icon='INFO')
        else:
            uitext.label(context, col, 'Play this replay in the game to capture them on Bake (without, those '
                                       'heroes vanish when they die)', icon='INFO')
    job = _capture[0]
    if job is not None and job.error:
        uitext.label(context, col, f'Capture failed: {job.error}', icon='ERROR')


class DLR_OT_replay_bake_cancel(bpy.types.Operator):
    bl_idname = 'dlr.replay_bake_cancel'
    bl_label = 'Cancel'
    bl_description = 'Stop the bake: what is on rigs already stays (ragdolls captured so far are kept)'

    def execute(self, context):
        if _job[0] is not None:
            _job[0].cancel = True
        if _capture[0] is not None:
            _capture[0].cancel = True
        return {'FINISHED'}


class DLR_PT_replay_bake(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Bake'
    bl_parent_id = 'DLR_PT_game_replay'

    def draw(self, context):
        from . import hero_name
        col = self.layout.column()
        scene = context.scene
        capture = _capture[0]
        if capture is not None and not capture.finished:
            at = min(capture.done + 1, len(capture.todo))
            col.progress(factor=capture.progress, type='BAR',
                         text=f'Capturing ragdoll {at} of {len(capture.todo)} in the game')
            col.operator(DLR_OT_replay_bake_cancel.bl_idname, icon='CANCEL')
            return
        job = _job[0]
        if job is not None and job.busy:
            status = job.status if job.baked == 0 else f'Putting them on rigs ({job.baked} of {job.total})'
            col.progress(factor=job.progress, type='BAR', text=status)
            col.operator(DLR_OT_replay_bake_cancel.bl_idname, icon='CANCEL')
            return
        if not scene.dlr_replay_path:
            uitext.label(context, col, 'Choose a replay above', icon='INFO')
            return
        rate = scene.render.fps / scene.render.fps_base
        a, b = (f / rate for f in bake_range(scene))
        source = 'Preview range' if scene.use_preview_range else 'Timeline'
        text = f'{source}: {int(a // 60)}:{a % 60:04.1f} to {int(b // 60)}:{b % 60:04.1f} ({b - a:.1f} s)'
        uitext.label(context, col, text, icon='PREVIEW_RANGE')
        if b - a > LONG_RANGE:
            uitext.label(context, col, 'Long range: about a minute of baking per 30 s', icon='INFO')
        if not scene.dlr_replay_players:
            col.operator(DLR_OT_replay_read.bl_idname, icon='FILE_REFRESH')
        else:
            from .replay import player_row
            box = col.box()
            for p in scene.dlr_replay_players:
                row = box.row(align=True)
                row.prop(p, 'bake', text='')
                right = player_row(context, row, p, buttons=2)
                if p.slug and not os.path.exists(_rig(p.slug, context)):
                    right.label(text='', icon='ERROR')
            missing = [p.hero for p in scene.dlr_replay_players
                       if p.bake and (not p.slug or not os.path.exists(_rig(p.slug, context)))]
            if missing:
                uitext.label(context, col, 'No rig yet (build it under Rigs): ' + ', '.join(missing), icon='ERROR')
            lk = gamerender._link
            if lk is None or lk.replay is None:
                col.operator('dlr.replay_markers', icon='MARKER_HLT')
            _draw_deaths(context, col)
        col.prop(scene, 'dlr_bake_npcs')
        if scene.dlr_bake_npcs != 'NONE':
            sub = col.column(align=True)
            if scene.dlr_bake_npcs == 'NEAR':
                sub.prop(scene, 'dlr_bake_radius')
            for group in NPC_GROUPS:
                sub.prop(scene, f'dlr_bake_{group}')
        col.prop(scene, 'dlr_bake_effects')
        col.operator(DLR_OT_replay_bake.bl_idname, icon='REC')
        if job is not None:
            if job.effects_error:
                uitext.label(context, col, f'No effects: {job.effects_error}', icon='ERROR')
            if job.error:
                uitext.label(context, col, f'Bake failed: {job.error}', icon='ERROR')
            elif job.status == 'Done':
                uitext.label(context, col, f'Baked {job.baked} in {job.ended - job.started:.0f} s',
                             icon='CHECKMARK')
            if job.skipped:
                names = sorted(set(hero_name(s) if ' ' not in s else s for s in job.skipped))
                uitext.label(context, col, 'Left out (no rig): ' + ', '.join(names), icon='INFO')


def _rig(slug, context):
    from . import rig_path
    return rig_path(slug, context)


CLASSES = (DLR_OT_replay_read, DLR_OT_replay_bake, DLR_OT_replay_bake_cancel, DLR_PT_replay_bake)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    S = bpy.types.Scene
    S.dlr_bake_npcs = bpy.props.EnumProperty(
        name='NPCs', default='NEAR',
        items=[('NONE', 'None', 'Only the ticked heroes'),
               ('NEAR', 'Near Heroes', 'NPCs that come within the distance below of a ticked hero'),
               ('ALL', 'All', 'Every NPC of the picked kinds in the match at the time')])
    S.dlr_bake_radius = bpy.props.FloatProperty(
        name='Distance', default=30.0, min=1.0, soft_max=200.0, subtype='DISTANCE', unit='LENGTH',
        description='An NPC is baked when it comes this close to a ticked hero between In and Out')
    for key, (label, description, default, _classes) in NPC_GROUPS.items():
        setattr(S, f'dlr_bake_{key}', bpy.props.BoolProperty(name=label, default=default, description=description))
    S.dlr_bake_effects = bpy.props.BoolProperty(
        name='Effects', default=True,
        description='The particle effects the replay records (gunfire, abilities, deaths) on the baked heroes and '
                    'NPCs and near them, played by the Deadlock render engine')


def unregister():
    if bpy.app.timers.is_registered(_job_poll):
        bpy.app.timers.unregister(_job_poll)
    if _job[0] is not None:
        _job[0].cancel = True
    if bpy.app.timers.is_registered(_capture_poll):
        bpy.app.timers.unregister(_capture_poll)
    if _capture[0] is not None:
        _capture[0].cancel = True
    for name in ('dlr_bake_npcs', 'dlr_bake_radius', 'dlr_bake_effects', *(f'dlr_bake_{k}' for k in NPC_GROUPS)):
        delattr(bpy.types.Scene, name)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
