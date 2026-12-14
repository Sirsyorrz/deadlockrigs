"""Builds the bone face (facebones.py's data/facerig.json + facerig.npz) into the rig. Runs inside rig.py.

Chain bones (snout, whiskers) are controls and deform the skin themselves. A tweak is three bones: <name>, the control,
under MCH-follow_<name>, which drivers move with the shape keys so the control stays on the skin whatever the face
does; and DEF-<name>, which deforms, under the deform copy of the tweak's parent, copying the control's own (local)
transform. The skin already carries the shape keys, so the deform side must not get the follow offset too.
"""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

UP = Vector((0, 0, 1))
FWD = Vector((0, -1, 0))
# drivers past 256 characters are not evaluated as simple expressions; stacked follow bones split longer sums
EXPR_MAX = 250
COLL_MAIN, COLL_FINE = 'Face Bones', 'Face Detail'
PAL = {'chain': 'THEME07', 'main': 'THEME05', 'fine': 'THEME09'}


def load(data_dir):
    path = os.path.join(data_dir, 'facerig.json')
    if not os.path.exists(path):
        return None
    rig = json.load(open(path))
    rig['weights'] = dict(np.load(os.path.join(data_dir, 'facerig.npz')))
    rig['by_name'] = {b['name']: b for b in rig['bones']}
    return rig


def is_tweak(rig, name):
    b = rig['by_name'].get(name)
    return b is not None and b['kind'] == 'tweak'


def ctrl_of(rig, name):
    """The control a bone hangs under: tweaks, chains and game bones are their own controls."""
    return name


def def_of(rig, name):
    return 'DEF-' + name if is_tweak(rig, name) else name


def anchor_offsets(b, head_ob, arm):
    """Shape key -> how far it moves the tweak's anchor vertex (armature space)."""
    a = b.get('anchor', -1)
    key = head_ob.data.shape_keys
    if a < 0 or key is None:
        return {}
    to_arm = (arm.matrix_world.inverted() @ head_ob.matrix_world).to_3x3()
    base = key.key_blocks[0].data[a].co
    return {kb.name: to_arm @ (kb.data[a].co - base) for kb in key.key_blocks[1:]}


def follow_terms(rig, b, head_ob, arm, rest3):
    """(key name, local offset) per shape key that moves the tweak's anchor vertex, in the follow bone's rest frame.
    Under another tweak only what the keys move it past that tweak's anchor: the parent already follows its own."""
    own = anchor_offsets(b, head_ob, arm)
    parent = rig['by_name'].get(b['parent'])
    if parent is not None and parent['kind'] == 'tweak':
        theirs = anchor_offsets(parent, head_ob, arm)
        own = {k: d - theirs.get(k, Vector()) for k, d in own.items()}
    inv = rest3.inverted()
    return [(k, inv @ d) for k, d in own.items() if d.length > 0.0003]


def chunks(terms):
    """Split the terms so each axis' expression fits a simple driver."""
    out, cur = [], []
    for t in terms:
        if len(cur) >= 14:
            out.append(cur)
            cur = []
        cur.append(t)
    if cur:
        out.append(cur)
    return out


def edit(rig, eb, new_bone, head_ob, arm):
    """Edit mode: the bones."""
    rig['follow'] = {}
    for b in rig['bones']:
        n, parent = b['name'], b['parent']
        h, t = Vector(b['head']), Vector(b['tail'])
        if b['kind'] == 'chain':
            d = (t - h).normalized()
            bone = new_bone(n, h, t, ctrl_of(rig, parent), roll_to=UP if abs(d.dot(UP)) < 0.9 else FWD)
            bone.use_deform = True
            continue
        size = b['size']
        tail = h + UP * size
        prev = ctrl_of(rig, parent)
        # the follow bones share the control's rest frame, so the offsets are in that frame
        mch = new_bone(f'MCH-follow_{n}', h, tail, prev, roll_to=FWD)
        terms = follow_terms(rig, b, head_ob, arm, mch.matrix.to_3x3())
        groups = chunks(terms)
        names = [mch.name]
        for k in range(1, len(groups)):
            names.append(new_bone(f'MCH-follow{k + 1}_{n}', h, tail, names[-1], roll_to=FWD).name)
        rig['follow'][n] = list(zip(names, groups)) if terms else []
        new_bone(n, h, tail, names[-1], roll_to=FWD)
        dfm = new_bone(f'DEF-{n}', h, tail, def_of(rig, parent), roll_to=FWD)
        dfm.use_deform = True
    for child, parent in rig['reparent'].items():
        if child in eb and parent in eb:
            eb[child].parent = eb[parent]


def category(rig, name):
    """Bone collection for the face rig's bones (None: not one of them)."""
    b = rig['by_name'].get(name)
    if b is not None:
        return COLL_MAIN if b['main'] else COLL_FINE
    if name in rig['show']:
        return COLL_MAIN
    return None


def palette(rig, name):
    b = rig['by_name'].get(name)
    if b is None:
        return PAL['main']
    return PAL['chain'] if b['kind'] == 'chain' else PAL['main'] if b['main'] else PAL['fine']


def sphere(c, r, n=16):
    pts, edges = [], []
    for axes in ((Vector((1, 0, 0)), Vector((0, 1, 0))), (Vector((0, 1, 0)), Vector((0, 0, 1))),
                 (Vector((1, 0, 0)), Vector((0, 0, 1)))):
        k = len(pts)
        pts += [c + (axes[0] * math.cos(2 * math.pi * i / n) + axes[1] * math.sin(2 * math.pi * i / n)) * r
                for i in range(n)]
        edges += [(k + i, k + (i + 1) % n) for i in range(n)]
    return pts, edges


def ring(c, normal, r, n=24):
    normal = normal.normalized()
    a = normal.orthogonal().normalized()
    b = normal.cross(a)
    pts = [c + (a * math.cos(2 * math.pi * i / n) + b * math.sin(2 * math.pi * i / n)) * r for i in range(n)]
    return pts, [(i, (i + 1) % n) for i in range(n)]


def pose(rig, arm, head_ob, widget, scale):
    """Pose mode: constraints, follow drivers, widgets, colours; then the skin weights."""
    pb = arm.pose.bones
    key = head_ob.data.shape_keys
    s = rig.get('scale', 1.0)
    for b in rig['bones']:
        n = b['name']
        h, t = Vector(b['head']), Vector(b['tail'])
        if b['kind'] == 'chain':
            widget(n, ring(h.lerp(t, 0.5), t - h, b['size'] * s), 2)
            continue
        r = b['size'] * s * (0.5 if b['main'] else 0.4)
        widget(n, sphere(h, r), 2.5 if b['main'] else 1.6)
        if b.get('reach'):
            # a tweak pushed further sinks the skin into what lies under it (Rat King's brows into his eyes)
            lim = pb[n].constraints.new('LIMIT_DISTANCE')
            lim.name = 'Reach'
            lim.target, lim.subtarget = arm, pb[n].parent.name
            lim.distance, lim.limit_mode = b['reach'], 'LIMITDIST_INSIDE'
        if b.get('down'):
            # the control's Y is up: only its downward travel is capped (Baba's brows into her glasses)
            lim = pb[n].constraints.new('LIMIT_LOCATION')
            lim.name = 'Down'
            lim.owner_space = 'LOCAL'
            lim.use_min_y, lim.min_y = True, -b['down']
            lim.use_transform_limit = True
        c = pb[f'DEF-{n}'].constraints.new('COPY_TRANSFORMS')
        c.name = 'Tweak'
        c.target, c.subtarget = arm, n
        c.owner_space = c.target_space = 'LOCAL'
        for bone, terms in rig['follow'][n]:
            for i in range(3):
                d = pb[bone].driver_add('location', i).driver
                d.type = 'SCRIPTED'
                parts = []
                for j, (k, off) in enumerate(terms):
                    if abs(off[i]) < 1e-5:
                        continue
                    v = d.variables.new()
                    v.name = f'k{j}'
                    v.type = 'SINGLE_PROP'
                    v.targets[0].id_type = 'KEY'
                    v.targets[0].id = key
                    v.targets[0].data_path = f'key_blocks["{k}"].value'
                    parts.append(f'k{j}*{off[i]:.5f}')
                d.expression = ('+'.join(parts) or '0').replace('+-', '-')
                assert len(d.expression) <= EXPR_MAX and d.is_simple_expression, d.expression
    weights(rig, head_ob)
    # for test_rig.py: what each face bone is and the vertex its control rides
    arm['face_bones'] = {b['name']: {'kind': b['kind'], 'main': b['main'], 'anchor': b.get('anchor', -1)}
                         for b in rig['bones']}


def world_co(ob, n=None):
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get('co', co)
    m = np.array(ob.matrix_world)
    return co.reshape(-1, 3)[:n] @ m[:3, :3].T + m[:3, 3]


def pieces_of(ob, on):
    """Connected pieces among the vertices marked on: a list of vertex index arrays."""
    parent = np.arange(len(on))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    ev = np.empty(len(ob.data.edges) * 2, np.int64)
    ob.data.edges.foreach_get('vertices', ev)
    for a, b in ev.reshape(-1, 2):
        if on[a] and on[b]:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    idx = np.where(on)[0]
    roots = np.array([find(i) for i in idx])
    return [idx[roots == r] for r in np.unique(roots)]


def skin_followers(ob, spec, head_world, scale):
    """A mesh following the face (heroes.json face "follow": {mesh: [bones]} or {mesh: {"bones": [...], "rigid":
    {...}}}): its vertices on those bones that follow the skin, as (vertices, share of the skin's move, head vertices,
    each one's share). A strap follows the 6 nearest head vertices, fully on the skin, not from 15 mm off it.
    "rigid" {"z", "upper", "lower", "r"} (world m) moves each piece whole (Celeste's teeth, split from her body): one
    whose lowest point is above z with the skin within r of "upper" (the upper lip), the others with the skin around
    "lower". The nearest skin to her teeth is the cup joining her lips, half upper and half jaw. Its "keys" (name
    starts) are the only shape keys that move them (build.py); the face bones all do."""
    if not isinstance(spec, dict):
        spec = {'bones': spec}
    groups = {g.index for g in ob.vertex_groups if g.name in spec['bones']}
    co = world_co(ob)
    on = np.array([sum(g.weight for g in v.groups if g.group in groups) >= 0.5 for v in ob.data.vertices], bool)
    if 'rigid' in spec:
        rg = spec['rigid']
        out = []
        # whole pieces: the back of her tongue is partly on neck_0
        for piece in pieces_of(ob, np.ones(len(on), bool)):
            if not on[piece].any():
                continue
            at = np.array(rg['upper'] if co[piece, 2].min() >= rg['z'] else rg['lower'])
            skin = np.where(np.linalg.norm(head_world - at, axis=1) < rg['r'])[0]
            out.append((piece, np.ones(len(piece)), skin, np.full(len(skin), 1 / len(skin))))
        return out
    tree = KDTree(len(head_world))
    for i, c in enumerate(head_world):
        tree.insert(c, i)
    tree.balance()
    near_d, far_d = 0.006 * scale, 0.015 * scale
    out = []
    for i in np.where(on)[0]:
        found = tree.find_n(co[i], 6)
        t = np.clip((far_d - found[0][2]) / (far_d - near_d), 0, 1)
        if t > 0:
            out.append((np.array([i]), np.array([t]), np.array([f[1] for f in found]), np.full(6, 1 / 6)))
    return out


def carry_straps(hero, arm, head_ob, n_head):
    """Straps following the face keys (build.py) take the skin's weights the same way, so face bones move them too."""
    if not hero.face.get('follow'):
        return
    head_world = world_co(head_ob, n_head)
    scale = arm.data.bones[hero.face.get('bone', 'head')].head_local.z / 2.094
    deform = {b.name for b in arm.data.bones}
    head_groups = {g.index: g.name for g in head_ob.vertex_groups if g.name in deform}
    hv = head_ob.data.vertices
    for part, spec in hero.face['follow'].items():
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            continue
        followers = skin_followers(ob, spec, head_world, scale)
        own_names = {g.index: g.name for g in ob.vertex_groups}
        count = 0
        for verts, ts, near, share in followers:
            skin = {}
            for j, s in zip(near, share):
                for e in hv[int(j)].groups:
                    if e.group in head_groups:
                        n = head_groups[e.group]
                        skin[n] = skin.get(n, 0) + e.weight * s
            for i, t in zip(verts, ts):
                count += 1
                new = {own_names[e.group]: e.weight * (1 - t) for e in ob.data.vertices[int(i)].groups}
                for n, w in skin.items():
                    new[n] = new.get(n, 0) + w * t
                set_weights(ob, int(i), new)
        print('face bones carry', ob.name, count, 'vertices')


def set_weights(ob, i, new):
    for n, w in new.items():
        g = ob.vertex_groups.get(n) or ob.vertex_groups.new(name=n)
        if w > 1e-5:
            g.add([i], w, 'REPLACE')
        else:
            g.remove([i])


def mouth_props(hero):
    """heroes.json face "ride" meshes skinned wholly to a bone of their own (Venator's cigar on cig, Infernus'
    toothpick on toothpick_0): {bone: mesh name}. Pinned parts (Ivy's nose ring) are on a face bone already."""
    out = {}
    for part in hero.face.get('ride', []):
        if part in hero.face.get('pin', {}):
            continue
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            continue
        names = {g.index: g.name for g in ob.vertex_groups}
        owners = {names[e.group] for v in ob.data.vertices for e in v.groups if e.weight > 1e-3}
        if len(owners) == 1 and owners != {hero.face.get('bone', 'head')}:
            out[owners.pop()] = ob.name
    return out


def carry_props(arm, head_ob, n_head, props):
    """A mouth prop's bone hangs off MCH-ride_<bone> (rig.py: unparented, its old parent's rest, so clip keys mean
    the same), which an Armature constraint moves like the lip vertices the prop touches. Keeps the prop's own
    weights, so clips keying its bone still move it."""
    if not props:
        return
    head_world = world_co(head_ob, n_head)
    deform = {b.name for b in arm.data.bones if b.use_deform}
    groups = {g.index: g.name for g in head_ob.vertex_groups if g.name in deform}
    for bone, part in props.items():
        q = world_co(bpy.data.objects[part])
        d = np.linalg.norm(head_world[:, None] - q[None], axis=2).min(1)
        # same lip vertices build.py gives the prop the keys of
        touch = np.where(d < max(d.min() + 0.002, 0.003))[0]
        mean = {}
        for i in touch:
            for e in head_ob.data.vertices[int(i)].groups:
                if e.group in groups:
                    mean[groups[e.group]] = mean.get(groups[e.group], 0) + e.weight
        total = sum(mean.values())
        mean = {n: w / total for n, w in mean.items() if w / total > 1e-3}
        total = sum(mean.values())
        c = arm.pose.bones['MCH-ride_' + bone].constraints.new('ARMATURE')
        c.name = 'Lips'
        for n, w in sorted(mean.items(), key=lambda t: -t[1]):
            t = c.targets.new()
            t.target, t.subtarget, t.weight = arm, n, w / total
        print('face bones carry', part, 'on', bone, len(touch), 'lip vertices', len(mean), 'bones')


def weights(rig, head_ob):
    W = rig['weights']
    n = len(head_ob.data.vertices)
    for name, w in W.items():
        # generated parts after the head's vertices (handkeys.py's tongue) keep the skinning build.py copied to them
        assert len(w) <= n, (name, len(w), n)
        g = head_ob.vertex_groups.get(def_of(rig, name)) or head_ob.vertex_groups.new(name=def_of(rig, name))
        on = np.where(w > 1e-5)[0]
        off = np.where(w <= 1e-5)[0]
        if len(off):
            g.remove(off.tolist())
        for i in on:
            g.add([int(i)], float(w[i]), 'REPLACE')
