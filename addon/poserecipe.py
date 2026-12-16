"""Replay poses without the game: the AnimGraph2 pose recipes a demo networks for every animated entity, decoded and
evaluated on the game's own clips.

dlr_demo poses writes, per entity per demo tick, its networked transform and pose recipe, plus the demo's
AnimTaskTypes / AnimAssetData string tables. A recipe is the graph's task list for that tick (sample clip X at time
T, blend, IK, ...), in the layout of Esoterica's TaskSerializer: a topology (task types and dependencies, LSB-first
bits) and the task data after a u32 server tick. The tables name the task types, each graph's resource list (what a
sample's clip index points at) and each skeleton's bones and masks (what bone and mask indices point at). A graph
is found by its id: MurmurHash64B of its table name (s2res.murmur64), like a resource reference.

Evaluation follows Esoterica's task system (blend, additive, overlay and model-space blends, bone mask tasks, two
bone IK, cached poses); Valve's own tasks are measured from demos. Poses are parent-space, in the skeleton's order,
in game units: q (n, 4) xyzw, t (n, 3), s (n,).
"""
import json
import struct

import numpy as np

from . import s2res, vnmclip

MAGIC = b'DLRA'
VERSION = 1
_RECORD = struct.Struct('<iiIHHiiiiifffffffQQQIIH')
NO_TOPOLOGY = 0xFFFF
GONE = 0xFFFE  # the entity left at this tick; the rest is its last record
CACHED_POSE_BITS = 6

DEPENDENCIES = {
    'CNmSampleTask': 0, 'CNmReferencePoseTask': 0, 'CNmZeroPoseTask': 0, 'CNmCachedPoseReadTask': 0,
    'CNmCachedPoseWriteTask': 1, 'CNmScaleTask': 1, 'CNmTwoBoneIKTask': 1, 'CNmFootIKTask': 1,
    'CNmChainLookatTask': 1, 'CNmFollowBoneTask': 1,
    'CNmBlendTask': 2, 'CNmAdditiveBlendTask': 2, 'CNmOverlayBlendTask': 2, 'CNmModelSpaceBlendTask': 2,
}
BLENDS = ('CNmBlendTask', 'CNmAdditiveBlendTask', 'CNmOverlayBlendTask', 'CNmModelSpaceBlendTask')


class RecipeError(ValueError):
    pass


class Record:
    __slots__ = ('tick', 'entity', 'serial', 'cls', 'topology', 'hero', 'team', 'life', 'health', 'version',
                 'origin', 'angles', 'scale', 'model', 'graph', 'mesh_groups', 'graph_iteration',
                 'context_iteration', 'recipe')

    def made(self):
        """The server tick the recipe was built on (older than the record's own: the pose held)."""
        return struct.unpack_from('<I', self.recipe)[0] if len(self.recipe) >= 4 else None


def read_poses(path):
    """(header dict, [Record]) of a dlr_demo poses file."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != MAGIC:
        raise RecipeError(f'{path} is not a dlr_demo poses file')
    version, size = struct.unpack_from('<II', data, 4)
    if version != VERSION:
        raise RecipeError(f'poses file version {version}, expected {VERSION}')
    head = json.loads(data[12:12 + size])
    classes = head['classes']
    out = []
    at = 12 + size
    while at < len(data):
        v = _RECORD.unpack_from(data, at)
        at += _RECORD.size
        r = Record()
        (r.tick, r.entity, r.serial, cls, r.topology, r.hero, r.team, r.life, r.health, r.version, x, y, z,
         pitch, yaw, roll, r.scale, r.model, r.graph, r.mesh_groups, r.graph_iteration, r.context_iteration,
         length) = v
        r.cls = classes[cls]
        r.origin = (x, y, z)
        r.angles = (pitch, yaw, roll)
        r.recipe = data[at:at + length]
        at += length
        out.append(r)
    return head, out


class Bits:
    def __init__(self, data, at=0):
        self.v = int.from_bytes(data, 'little')
        self.size = len(data) * 8
        self.at = at

    def u(self, n):
        if self.at + n > self.size:
            raise RecipeError('recipe ends early')
        x = (self.v >> self.at) & ((1 << n) - 1)
        self.at += n
        return x

    def unorm(self, n):
        return self.u(n) / ((1 << n) - 1)

    def padding_only(self):
        return self.size - self.at < 8 and (self.v >> self.at) == 0


def bits_for(count):
    """Esoterica's GetMaxNumberOfBitsForValue: bits of the count itself, not of the largest index."""
    return int(count).bit_length()


def _strings(data, at, count):
    out = []
    for _ in range(count):
        end = data.index(b'\0', at)
        out.append(data[at:end].decode())
        at = end + 1
    return out, at


class Asset:
    """An AnimAssetData entry: a graph's resource list, or a skeleton's bone and mask names."""

    def __init__(self, name, data):
        self.name = name
        _version, count = struct.unpack_from('<II', data, 0)
        self.items, at = _strings(data, 8, count)
        self.masks = []
        if name.endswith('.vnmskel') and at + 4 <= len(data):
            n, = struct.unpack_from('<I', data, at)
            self.masks, _ = _strings(data, at + 4, n)


class Tables:
    """The animation string tables as of the end of the file (entries are only ever added during a match)."""

    def __init__(self, writes):
        names, tasks = {}, {}
        self.assets = {}
        for w in writes:
            # a full packet's snapshot rewrites an entry's data without its name
            key = (w['table'], w['index'])
            name = names[key] = w['name'] or names.get(key)
            if w['table'] == 'AnimTaskTypes':
                tasks[w['index']] = name
            elif w['table'] == 'AnimAssetData' and name and w['data']:
                self.assets[name] = Asset(name, bytes.fromhex(w['data']))
        if sorted(tasks) != list(range(len(tasks))):
            raise RecipeError('the demo\'s task type table has gaps')
        self.task_names = [tasks[i] for i in range(len(tasks))]
        self.by_id = {s2res.murmur64(n.encode()): n for n in self.assets if n.endswith('.vnmgraph')}

    def graph(self, graph_id):
        name = self.by_id.get(graph_id)
        if name is None:
            raise RecipeError(f'graph {graph_id} is not in the demo\'s tables')
        return self.assets[name]


def topology(data, task_names):
    """[(task name, [dependency indices])] of a recipe topology."""
    b = Bits(data)
    width = b.u(4)
    count = b.u(width)
    type_bits = bits_for(len(task_names))
    out = []
    for _ in range(count):
        kind = b.u(type_bits)
        if kind >= len(task_names):
            raise RecipeError(f'task type {kind} is not in the demo\'s table')
        name = task_names[kind]
        if name not in DEPENDENCIES:
            raise RecipeError(f'unknown task type {name}')
        deps = [b.u(width) for _ in range(DEPENDENCIES[name])]
        if any(d >= len(out) for d in deps):
            raise RecipeError('a task depends on a later one')
        out.append((name, deps))
    if not b.padding_only():
        raise RecipeError('topology longer than its tasks')
    return out


class Widths:
    """The index widths of one graph's recipes."""

    def __init__(self, graph, skeleton):
        self.resources = bits_for(len(graph.items))
        self.bones = bits_for(len(skeleton.items))
        self.masks = bits_for(len(skeleton.masks))


def _mask_tasks(b, w):
    count = b.u(5)
    index = bits_for(count)
    out = []
    for _ in range(count):
        kind = b.u(3)
        if kind == 0:
            out.append(('mask', b.u(w.masks)))
        elif kind == 1:
            out.append(('fill', b.unorm(8)))
        elif kind == 2:
            out.append(('blend', b.u(index), b.u(index), b.unorm(8)))
        elif kind == 3:
            out.append(('scale', b.u(index), b.unorm(8)))
        elif kind == 4:
            out.append(('combine', b.u(index), b.u(index)))
        else:
            raise RecipeError(f'bone mask task kind {kind}')
    return out


def _task(b, name, w):
    t = {}
    if name == 'CNmSampleTask':
        t['clip'] = b.u(w.resources)
        t['time'] = b.unorm(16)
    elif name in BLENDS:
        t['weight'] = b.unorm(8)
        if b.u(1):
            t['masks'] = _mask_tasks(b, w)
    elif name in ('CNmCachedPoseWriteTask', 'CNmCachedPoseReadTask'):
        t['slot'] = b.u(CACHED_POSE_BITS)
    elif name == 'CNmTwoBoneIKTask':
        # Valve's layout: no chain rotation weight, one optional blend (mode bit + weight) behind a flag, and a
        # second flag never seen set. Every recipe in the test demos targets a bone.
        t['effector'] = b.u(w.bones)
        if not b.u(1):
            raise RecipeError('two bone IK aimed at a transform')
        t['target'] = b.u(w.bones)
        if b.u(1):
            t['blend_effector'] = bool(b.u(1))
            t['blend'] = b.unorm(8)
        if b.u(1):
            raise RecipeError('two bone IK with an unknown option')
    elif name == 'CNmFollowBoneTask':
        t['bone'] = b.u(w.bones)
        t['follow'] = b.u(w.bones)
        t['mode'] = b.u(2)
    elif name in ('CNmReferencePoseTask', 'CNmZeroPoseTask'):
        pass
    else:
        raise RecipeError(f'no layout known for {name}')
    return t


def decode(recipe, tasks, widths):
    """[task dict] of one recipe: its topology's tasks with their data. The recipe's array is a fixed-capacity
    buffer (96 bytes for heroes, 32 for NPCs) whose tail holds old bytes, so only what the tasks read counts."""
    b = Bits(recipe, 32)
    out = []
    for name, deps in tasks:
        t = _task(b, name, widths)
        t['task'] = name
        t['deps'] = deps
        out.append(t)
    return out


# poses

def qmul(a, b):
    """Hamilton product of xyzw quaternions (a applied after b)."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def qinv(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def qrot(q, v):
    u = q[..., :3]
    t = 2 * np.cross(u, v)
    return v + q[..., 3:] * t + np.cross(u, t)


def slerp(a, b, t):
    """Per-row slerp of xyzw quaternions, t broadcast over rows."""
    t = np.asarray(t, np.float64)
    d = (a * b).sum(-1)
    b = np.where((d < 0)[..., None], -b, b)
    d = np.abs(d)
    near = d > 0.9995
    theta = np.arccos(np.clip(d, -1, 1))
    sin = np.where(near, 1.0, np.sin(theta))
    wa = np.where(near, 1 - t, np.sin((1 - t) * theta) / sin)
    wb = np.where(near, t, np.sin(t * theta) / sin)
    out = a * wa[..., None] + b * wb[..., None]
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def between(a, b):
    """The shortest rotation taking direction a onto b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    d = float(np.clip(a @ b, -1, 1))
    if d < -1 + 1e-8:
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return np.array([*axis, 0.0])
    q = np.array([*np.cross(a, b), 1 + d])
    return q / np.linalg.norm(q)


def axis_angle(axis, angle):
    return np.array([*(np.asarray(axis) * np.sin(angle / 2)), np.cos(angle / 2)])


class Pose:
    __slots__ = ('q', 't', 's', 'additive')

    def __init__(self, q, t, s, additive=False):
        self.q, self.t, self.s, self.additive = q, t, s, additive

    def copy(self):
        return Pose(self.q.copy(), self.t.copy(), self.s.copy(), self.additive)


class Skeleton:
    def __init__(self, doc):
        self.name = doc['m_ID']
        self.bones = list(doc['m_boneIDs'])
        self.parents = np.array(doc['m_parentIndices'])
        if any(p >= i for i, p in enumerate(self.parents)):
            raise RecipeError(f'{self.name}: bones out of order')
        ref = np.array(doc['m_parentSpaceReferencePose'], np.float64)
        self.reference = Pose(ref[:, 4:8] / np.linalg.norm(ref[:, 4:8], axis=1, keepdims=True), ref[:, :3],
                              ref[:, 3].copy())
        self.index = {n: i for i, n in enumerate(self.bones)}
        self.masks = {m['m_ID']: self._mask(m['m_primaryWeightList']) for m in doc.get('m_maskDefinitions', [])}
        depth = np.zeros(len(self.bones), int)
        for i, p in enumerate(self.parents):
            if p >= 0:
                depth[i] = depth[p] + 1
        self.levels = [np.nonzero(depth == d)[0] for d in range(1, depth.max() + 1)] if len(depth) else []
        self.model_reference = self.model(self.reference)

    def _mask(self, weights):
        """Esoterica's BoneMask(weightList): unset bones take their nearest set ancestor's weight, and bones between
        a set ancestor and a set descendant are feathered linearly."""
        n = len(self.bones)
        w = np.full(n, -1.0)
        for name, value in zip(weights['m_boneIDs'], weights['m_weights']):
            if name in self.index:
                w[self.index[name]] = value
        orig = w.copy()
        parents = self.parents
        for i in range(n - 1, 0, -1):
            if w[i] == -1:
                chain = [i]
                p, value = parents[i], 0.0
                while p != -1:
                    if orig[p] != -1:
                        value = orig[p]
                        break
                    chain.append(p)
                    p = parents[p]
                if p == -1:
                    chain.pop()
                w[chain] = value
            elif w[parents[i]] == -1:
                end, start = w[i], -1.0
                chain = [i]
                p = parents[i]
                while p != -1:
                    chain.append(p)
                    if orig[p] != -1:
                        start = orig[p]
                        break
                    p = parents[p]
                for k in range(len(chain) - 2, 0, -1):
                    w[chain[k]] = end + (start - end) * k / (len(chain) - 1) if start != -1 else 0.0
        if w[0] == -1:
            w[0] = 0.0
        return w

    def model(self, pose):
        """Model-space (q, t, s) of a parent-space pose."""
        q, t, s = pose.q.copy(), pose.t.copy(), pose.s.copy()
        for idx in self.levels:
            p = self.parents[idx]
            t[idx] = t[p] + qrot(q[p], pose.t[idx] * s[p][:, None])
            q[idx] = qmul(q[p], pose.q[idx])
            s[idx] = s[p] * pose.s[idx]
        return q, t, s

    def chain_model(self, pose, bone):
        """Model-space (q, t, s) of one bone, walking only its ancestors."""
        chain = []
        while bone >= 0:
            chain.append(bone)
            bone = self.parents[bone]
        q, t, s = np.array([0.0, 0, 0, 1]), np.zeros(3), 1.0
        for b in reversed(chain):
            t = t + qrot(q, pose.t[b] * s)
            q = qmul(q, pose.q[b])
            s = s * pose.s[b]
        return q, t, s


class Clip:
    def __init__(self, doc, skeleton, clip_skeleton):
        tracks = vnmclip.decode(doc)
        self.additive = bool(doc['m_bIsAdditive'])
        self.frames = tracks.frames
        n = len(skeleton.bones)
        if clip_skeleton is skeleton:
            self.q, self.t, self.s = tracks.rot, tracks.pos, tracks.scale
            return
        # a clip made for another skeleton: matching bones by name, the rest at rest
        f = tracks.frames
        base = skeleton.reference
        self.q = np.repeat(base.q[None], f, 0) if not self.additive else np.tile([0.0, 0, 0, 1], (f, n, 1))
        self.t = np.repeat(base.t[None], f, 0) if not self.additive else np.zeros((f, n, 3))
        self.s = np.repeat(base.s[None], f, 0) if not self.additive else np.zeros((f, n))
        for j, name in enumerate(clip_skeleton.bones):
            i = skeleton.index.get(name)
            if i is not None:
                self.q[:, i], self.t[:, i], self.s[:, i] = tracks.rot[:, j], tracks.pos[:, j], tracks.scale[:, j]

    def pose(self, time):
        x = min(max(time, 0.0), 1.0) * (self.frames - 1)
        lo = int(x)
        hi = min(lo + 1, self.frames - 1)
        a = x - lo
        if a == 0 or hi == lo:
            return Pose(self.q[lo].copy(), self.t[lo].copy(), self.s[lo].copy(), self.additive)
        return Pose(slerp(self.q[lo], self.q[hi], a), self.t[lo] * (1 - a) + self.t[hi] * a,
                    self.s[lo] * (1 - a) + self.s[hi] * a, self.additive)


class Library:
    """Game skeletons and clips, read through read(path) -> compiled resource bytes or None."""

    def __init__(self, read):
        self.read = read
        self.skeletons = {}
        self.clips = {}
        self.graph_skeleton = {}

    def _doc(self, path):
        raw = self.read(path + '_c')
        if raw is None:
            raise RecipeError(f'{path} is not in the game files')
        return s2res.read_resource(raw).kv3('DATA').root.py()

    def skeleton(self, name):
        if name not in self.skeletons:
            self.skeletons[name] = Skeleton(self._doc(name))
        return self.skeletons[name]

    def skeleton_of_graph(self, graph):
        """A graph's skeleton, from the compiled graph variation's references (the demo lists each skeleton once,
        after the first graph that used it)."""
        if graph not in self.graph_skeleton:
            raw = self.read(graph + '_c')
            if raw is None:
                raise RecipeError(f'{graph} is not in the game files')
            refs = references(s2res.read_resource(raw))
            skel = next((r for r in refs if r.endswith('.vnmskel')), None)
            if skel is None:
                raise RecipeError(f'{graph} names no skeleton')
            self.graph_skeleton[graph] = skel
        return self.skeleton(self.graph_skeleton[graph])

    def clip(self, path, skeleton):
        key = (path, skeleton.name)
        if key not in self.clips:
            doc = self._doc(path)
            own = doc['m_skeleton']
            self.clips[key] = Clip(doc, skeleton, skeleton if own == skeleton.name else self.skeleton(own))
        return self.clips[key]


def references(res):
    """The resource paths an RERL block lists."""
    data = res.block('RERL').data
    off, count = struct.unpack_from('<II', data, 0)
    out = []
    for i in range(count):
        e = off + 16 * i
        _rid, rel = struct.unpack_from('<QQ', data, e)
        start = e + 8 + rel
        out.append(data[start:data.index(b'\0', start)].decode())
    return out


def _blend(a, b, w, mask, layered):
    """Esoterica's parent-space blend (BlendFunction): slerp rotations, lerp translation and scale."""
    if w == 0:
        return a.copy()
    if mask is None and w == 1 and not layered:
        return b.copy()
    weights = np.full(len(a.s), w) if mask is None else w * mask
    return Pose(slerp(a.q, b.q, weights), a.t + (b.t - a.t) * weights[:, None], a.s + (b.s - a.s) * weights,
                a.additive and b.additive)


def _additive(a, b, w, mask):
    """An additive layer b on a: rotations by base (x) layer, translation and scale deltas added."""
    if w == 0:
        return a.copy()
    weights = np.full(len(a.s), w) if mask is None else w * mask
    return Pose(slerp(a.q, qmul(a.q, b.q), weights), a.t + b.t * weights[:, None], a.s + b.s * weights,
                a.additive)


class Evaluator:
    """One entity's poses over a run of ticks. Cached poses carry over between ticks."""

    def __init__(self, library, tables, graph_id):
        self.library = library
        self.graph = tables.graph(graph_id)
        self.skeleton = library.skeleton_of_graph(self.graph.name)
        table_skeleton = tables.assets.get(self.skeleton.name)
        if table_skeleton is None:
            raise RecipeError(f'{self.skeleton.name} is not in the demo\'s tables')
        if [b.lower() for b in table_skeleton.items] != [b.lower() for b in self.skeleton.bones]:
            raise RecipeError(f'{self.skeleton.name}: the game\'s skeleton differs from the demo\'s (game updated '
                              f'since the match)')
        self.mask_names = table_skeleton.masks
        self.widths = Widths(self.graph, table_skeleton)
        self.task_names = tables.task_names
        self.cache = {}
        self.unsupported = set()

    def _mask(self, tasks):
        if not tasks:
            return None
        n = len(self.skeleton.bones)
        out = []
        for t in tasks:
            if t[0] == 'mask':
                name = self.mask_names[t[1]]
                m = self.skeleton.masks.get(name)
                out.append(m.copy() if m is not None else np.zeros(n))
            elif t[0] == 'fill':
                out.append(np.full(n, t[1]))
            elif t[0] == 'scale':
                out.append(out[t[1]] * t[2])
            elif t[0] == 'blend':
                out.append(out[t[1]] + (out[t[2]] - out[t[1]]) * t[3])
            elif t[0] == 'combine':
                out.append(out[t[1]] * out[t[2]])
        return out[-1]

    def _model_blend(self, base, layer, w, mask):
        """Esoterica's ModelSpaceBlend: rotations blended in model space by the mask, translation and scale in
        parent space, then the result laid over the base by the task weight."""
        if mask is None:
            mask = np.ones(len(base.s))
        sk = self.skeleton
        bq = sk.model(base)[0]
        lq = sk.model(layer)[0]
        out = base.copy()
        rq = bq.copy()
        if mask[0] != 0:
            out.t[0] = base.t[0] + (layer.t[0] - base.t[0]) * mask[0]
            out.s[0] = base.s[0] + (layer.s[0] - base.s[0]) * mask[0]
            rq[0] = slerp(base.q[0:1], layer.q[0:1], mask[0:1])[0]
        for idx in sk.levels:
            m = mask[idx]
            on = m != 0
            p = sk.parents[idx]
            out.t[idx] = np.where(on[:, None], base.t[idx] + (layer.t[idx] - base.t[idx]) * m[:, None], base.t[idx])
            out.s[idx] = np.where(on, base.s[idx] + (layer.s[idx] - base.s[idx]) * m, base.s[idx])
            rq[idx] = np.where(on[:, None], slerp(bq[idx], lq[idx], m), bq[idx])
            out.q[idx] = np.where(on[:, None], qmul(qinv(rq[p]), rq[idx]), base.q[idx])
        return _blend(base, out, w, None, False)

    def _ik(self, pose, t):
        sk = self.skeleton
        end = t['effector']
        mid = sk.parents[end]
        root = sk.parents[mid] if mid >= 0 else -1
        if root < 0:
            return pose
        base = sk.parents[root]
        if base >= 0:
            bq, bt, bs = sk.chain_model(pose, base)
        else:
            bq, bt, bs = np.array([0.0, 0, 0, 1]), np.zeros(3), 1.0
        chain = [root, mid, end]
        q, tr, sc = [], [], []
        pq, pt, ps = bq, bt, bs
        for b in chain:
            pt = pt + qrot(pq, pose.t[b] * ps)
            pq = qmul(pq, pose.q[b])
            ps = ps * pose.s[b]
            q.append(pq)
            tr.append(pt)
            sc.append(ps)
        gq, gt, _gs = sk.chain_model(pose, t['target'])
        blend = t.get('blend', 1.0)
        if blend != 1.0 and t.get('blend_effector'):
            gq = slerp(q[2][None], gq[None], np.array([blend]))[0]
            gt = tr[2] + (gt - tr[2]) * blend
        v1, v2 = tr[1] - tr[0], tr[2] - tr[1]
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        want = gt - tr[0]
        lw = np.linalg.norm(want)
        if l1 < 1e-4 or l2 < 1e-4:
            return pose
        n1, n2 = v1 / l1, v2 / l2
        cos = np.clip(-n1 @ n2, -1, 1)
        theta = np.arccos(cos)
        target_theta = np.arccos(np.clip((l1 * l1 + l2 * l2 - lw * lw) / (2 * l1 * l2), -1, 1))
        if abs(cos + 1) < 1e-5:
            rq, rt, _ = sk.model_reference
            cross = np.cross(rt[end] - rt[mid], rt[mid] - rt[root])
            local = (qrot(qinv(rq[mid]), cross) / np.linalg.norm(cross) if cross @ cross > 1e-6
                     else np.array([0.0, 1.0, 0.0]))
            hinge = qrot(q[1], local)
        else:
            hinge = np.cross(n2, n1)
            hinge /= np.linalg.norm(hinge)
        # bend the middle joint, then swing the chain onto the target, effector taking the target's rotation
        end_local_t = qrot(qinv(q[1]), tr[2] - tr[1])
        q[1] = qmul(axis_angle(hinge, target_theta - theta), q[1])
        tr[2] = tr[1] + qrot(q[1], end_local_t)
        mid_local_q = qmul(qinv(q[0]), q[1])
        mid_local_t = qrot(qinv(q[0]), tr[1] - tr[0])
        swing = between(tr[2] - tr[0], want)
        q[0] = qmul(swing, q[0])
        q[1] = qmul(q[0], mid_local_q)
        tr[1] = tr[0] + qrot(q[0], mid_local_t)
        tr[2] = tr[1] + qrot(q[1], end_local_t)
        q[2] = gq
        out = pose.copy()
        parent_q = [bq, q[0], q[1]]
        parent_t = [bt, tr[0], tr[1]]
        parent_s = [bs, sc[0], sc[1]]
        for k, b in enumerate(chain):
            lq = qmul(qinv(parent_q[k]), q[k])
            lt = qrot(qinv(parent_q[k]), tr[k] - parent_t[k]) / parent_s[k]
            if blend != 1.0 and not t.get('blend_effector'):
                out.q[b] = slerp(pose.q[b][None], lq[None], np.array([blend]))[0]
                out.t[b] = pose.t[b] + (lt - pose.t[b]) * blend
            else:
                out.q[b], out.t[b] = lq, lt
        return out

    def _follow(self, pose, t):
        """Valve's FollowBone: the bone takes the followed bone's model-space transform (mode 0) or only its
        position (mode 2, unchecked against the game)."""
        sk = self.skeleton
        bone, follow = t['bone'], t['follow']
        fq, ft, fs = sk.chain_model(pose, follow)
        p = sk.parents[bone]
        pq, pt, ps = sk.chain_model(pose, p) if p >= 0 else (np.array([0.0, 0, 0, 1]), np.zeros(3), 1.0)
        out = pose.copy()
        out.t[bone] = qrot(qinv(pq), ft - pt) / ps
        if t['mode'] == 0:
            out.q[bone] = qmul(qinv(pq), fq)
            out.s[bone] = fs / ps
        elif t['mode'] != 2:
            self.unsupported.add(f'FollowBone mode {t["mode"]}')
        return out

    def evaluate(self, record, tasks):
        """The parent-space Pose a record's recipe builds."""
        recipe = decode(record.recipe, tasks, self.widths)
        sk = self.skeleton
        n = len(sk.bones)
        out = []
        for t in recipe:
            kind = t['task']
            deps = [out[d] for d in t['deps']]
            if kind == 'CNmSampleTask':
                path = self.graph.items[t['clip']] if t['clip'] < len(self.graph.items) else ''
                if not path.endswith('.vnmclip'):
                    raise RecipeError(f'sample of {path or t["clip"]}, not a clip')
                pose = self.library.clip(path, sk).pose(t['time'])
            elif kind == 'CNmReferencePoseTask':
                pose = sk.reference.copy()
            elif kind == 'CNmZeroPoseTask':
                pose = Pose(np.tile([0.0, 0, 0, 1], (n, 1)), np.zeros((n, 3)), np.zeros(n), True)
            elif kind == 'CNmCachedPoseWriteTask':
                pose = deps[0]
                self.cache[t['slot']] = pose.copy()
            elif kind == 'CNmCachedPoseReadTask':
                pose = self.cache.get(t['slot'])
                if pose is None:
                    raise RecipeError('cached pose read before any write')
                pose = pose.copy()
            elif kind in BLENDS:
                a, b = deps
                mask = self._mask(t.get('masks'))
                if kind == 'CNmAdditiveBlendTask':
                    pose = _additive(a, b, t['weight'], mask)
                elif kind == 'CNmModelSpaceBlendTask':
                    pose = self._model_blend(a, b, t['weight'], mask)
                else:
                    pose = _blend(a, b, t['weight'], mask, kind == 'CNmOverlayBlendTask')
            elif kind == 'CNmTwoBoneIKTask':
                pose = self._ik(deps[0], t)
            elif kind == 'CNmFollowBoneTask':
                pose = self._follow(deps[0], t)
            else:
                self.unsupported.add(kind)
                pose = deps[0] if deps else sk.reference.copy()
            out.append(pose)
        if out[-1].additive:
            raise RecipeError('recipe ends on an additive pose')
        return out[-1]
