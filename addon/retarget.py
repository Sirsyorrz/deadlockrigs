# SPDX-License-Identifier: GPL-3.0-or-later
"""Retarget: another skeleton's animation (Mixamo FBX, BVH, glTF, a Fortnite/Unreal rip, another hero) onto a
hero rig's game bones, the bones the Game Animation loader keys, so it plays like a game clip (also in the
Deadlock renderer).

Works in world space: each source joint's rotation away from its rest is applied to the matching hero bone's rest,
after the source rest is turned bone by bone into the hero's rest shape (T-pose, A-pose and bone rolls don't
matter). Hips travel is scaled by leg length."""
import math
import os
import re

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from . import uitext

SIDES = {'l': 'L', 'left': 'L', 'r': 'R', 'right': 'R'}
# naming prefixes of other tools' skeletons (Rigify DEF-, 3ds Max Bip01, Character Creator CC_Base_, VRoid J_Bip_)
PREFIX_TOKENS = {'def', 'org', 'bip', 'cc', 'base', 'j', 'mixamorig', 'b'}
SKIP_TOKENS = {'twist', 'notwist', 'roll', 'ik', 'iktarget', 'target', 'pole', 'ctrl', 'helper', 'end', 'nub',
               'mch', 'tw', 'phys', 'chc', 'ikc', 'ike', 'ikt', 'ikr', 'iks', 'fx', 'attach', 'jiggle', 'dyn'}
FINGERS = {'thumb': 'thumb', 'index': 'index', 'middle': 'middle', 'mid': 'middle', 'ring': 'ring',
           'pinky': 'pinky', 'pinkie': 'pinky', 'little': 'pinky'}
META = {'meta', 'metacarpal'}
JOINT_NAMES = {
    'hips': ('hips', 'pelvis', 'hip'),
    'head': ('head',),
    'clavicle': ('clavicle', 'shoulder', 'collar', 'clav'),
    'upperarm': ('upperarm', 'arm', 'uparm', 'armupper', 'shldr', 'shldrbend', 'humerus'),
    'forearm': ('forearm', 'lowerarm', 'armlower', 'forearmbend', 'radius', 'elbow'),
    'hand': ('hand', 'wrist'),
    'thigh': ('thigh', 'upleg', 'upperleg', 'legupper', 'thighbend', 'femur'),
    'shin': ('shin', 'calf', 'leg', 'lowerleg', 'leglower', 'knee', 'tibia'),
    'foot': ('foot', 'ankle'),
    'toe': ('toe', 'toebase', 'toes', 'ball', 'toe0'),
}
JOINT_OF = {alias: joint for joint, aliases in JOINT_NAMES.items() for alias in aliases}
ARM = ('clavicle', 'upperarm', 'forearm', 'hand')
LEG = ('thigh', 'shin', 'foot', 'toe')
FINGER_ORDER = ('thumb', 'index', 'middle', 'ring', 'pinky')
# joints a usable source and hero both need
REQUIRED = ('hips', 'head', 'upperarm.L', 'forearm.L', 'hand.L', 'upperarm.R', 'forearm.R', 'hand.R',
            'thigh.L', 'shin.L', 'foot.L', 'thigh.R', 'shin.R', 'foot.R')
IMPORT_COLLECTION = 'Retarget Sources'
# joints the Bone Map panel lets the user pick by hand; spine/neck follow from hips and head, fingers from the hands
BODY_JOINTS = ('hips', 'head') + tuple(f'{j}.{s}' for s in 'LR' for j in ARM + LEG)
JOINT_LABELS = {'hips': 'Hips', 'head': 'Head', 'clavicle': 'Clavicle', 'upperarm': 'Upper Arm', 'forearm': 'Forearm',
                'hand': 'Hand', 'thigh': 'Thigh', 'shin': 'Shin', 'foot': 'Foot', 'toe': 'Toe'}
# per-armature joint -> bone overrides from the Bone Map panel ('' = no bone for that joint)
MAP_PROP = 'dlr_retarget_map'


def tokens(name):
    name = name.split(':')[-1]
    out = []
    for chunk in re.split(r'[\s._\-|]+', name):
        out += [t.lower() for t in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+', chunk)]
    while out and (out[0] in PREFIX_TOKENS or out[0].isdigit()) and len(out) > 1:
        out.pop(0)
    return out


def classify(name):
    """(joint, side, finger, is_meta) for a bone name, or None for bones that aren't body joints."""
    ts = tokens(name)
    if not ts or SKIP_TOKENS & set(ts):
        return None
    side = next((SIDES[t] for t in ts if t in SIDES), None)
    ts = [t for t in ts if t not in SIDES]
    finger = next((FINGERS[t] for t in ts if t in FINGERS), None)
    if finger:
        return ('finger', side, finger, bool(META & set(ts))) if side else None
    joint = JOINT_OF.get(''.join(ts))
    if joint is None or (joint not in ('hips', 'head')) != bool(side):
        return None
    return joint, side, None, False


def depth(bone):
    d = 0
    while bone.parent:
        bone, d = bone.parent, d + 1
    return d


def is_hero(ob):
    return ob is not None and ob.type == 'ARMATURE' and 'dlrig' in ob


class BoneMap:
    """Canonical joint name -> bone name for one armature. Joints: hips, head, spine (list), neck (list), and per
    side clavicle.L ... toe.L and fingers as e.g. index.L -> (meta or None, [segments])."""

    def __init__(self, arm):
        bones = arm.data.bones
        deform = [b for b in bones if b.use_deform]
        # control rigs (hero rigs, Rigify) keep their real skeleton in the deform bones
        pool = deform or list(bones)
        self.joints = {}
        fingers = {}
        best = {}
        for b in sorted(pool, key=lambda b: (depth(b), len(b.name))):
            c = classify(b.name)
            if c is None:
                continue
            joint, side, finger, meta = c
            if joint == 'finger':
                fingers.setdefault(f'{finger}.{side}', []).append((b, meta))
                continue
            key = f'{joint}.{side}' if side else joint
            # same depth: the more usual name wins (UE's calf_l over a sibling knee_l)
            alias = ''.join(t for t in tokens(b.name) if t not in SIDES)
            rank = (depth(b), JOINT_NAMES[joint].index(alias), len(b.name))
            if key not in best or rank < best[key]:
                best[key] = rank
                self.joints[key] = b.name
        for key, name in (arm.get(MAP_PROP) or {}).items():
            if key in BODY_JOINTS and name in bones:
                self.joints[key] = name
            elif key in BODY_JOINTS and not name:
                self.joints.pop(key, None)
        self.spine, self.neck = [], []
        hips, head = self.joints.get('hips'), self.joints.get('head')
        if hips and head:
            path = []
            b = bones[head].parent
            while b is not None and b.name != hips:
                path.append(b.name)
                b = b.parent
            if b is None:
                path = []
            path.reverse()
            self.neck = [n for n in path if 'neck' in tokens(n)] or path[-1:]
            self.spine = [n for n in path if n not in self.neck]
        self.fingers = {}
        for key, found in fingers.items():
            hand = self.joints.get('hand.' + key[-1])
            found = [(b, m) for b, m in found if hand is None or bones[hand] in b.parent_recursive]
            metas = [b.name for b, m in found if m]
            segs = [b.name for b, m in found if not m][:3]
            if segs:
                self.fingers[key] = (metas[0] if metas else None, segs)

    def missing(self):
        return [j for j in REQUIRED if j not in self.joints] + ([] if self.spine else ['spine'])

    def count(self):
        return (len(self.joints) + len(self.spine) + len(self.neck)
                + sum(len(s) + bool(m) for m, s in self.fingers.values()))


def frame(primary, hint):
    """Rotation whose X is primary and whose XY plane holds hint."""
    x = primary.normalized()
    z = x.cross(hint)
    if z.length < 1e-6:
        z = x.cross(Vector((0, 0, 1)) if abs(x.z) < 0.9 else Vector((0, 1, 0)))
    z.normalize()
    y = z.cross(x)
    return Matrix((x, y, z)).transposed()


class Skeleton:
    """An armature's rest in world space (with facing turned by `turn`) and what's needed to line it up."""

    def __init__(self, ob, bmap, turn=None):
        self.ob, self.map = ob, bmap
        self.turn = turn or Matrix.Identity(3)
        mw = ob.matrix_world
        self.rest = {}
        self.pos = {}
        for b in ob.data.bones:
            m = mw @ b.matrix_local
            self.rest[b.name] = (self.turn @ m.to_3x3()).normalized()
            self.pos[b.name] = self.turn @ m.translation
        j = bmap.joints
        self.side = self.pos[j['thigh.L']] - self.pos[j['thigh.R']]
        neck0 = (bmap.neck or bmap.spine)[0] if (bmap.neck or bmap.spine) else j['head']
        self.up = self.pos[neck0] - self.pos[j['hips']]
        self.forward = self.side.cross(self.up)
        self.legs = (sum((self.pos[j[f'shin.{s}']] - self.pos[j[f'thigh.{s}']]).length
                         + (self.pos[j[f'foot.{s}']] - self.pos[j[f'shin.{s}']]).length for s in 'LR') / 2)

    def facing(self):
        f = Vector((self.forward.x, self.forward.y))
        return math.atan2(f.y, f.x)

    def p(self, name):
        return self.pos[name]

    def palm(self, s):
        fs = self.map.fingers
        a = fs.get(f'index.{s}') or fs.get(f'middle.{s}')
        b = fs.get(f'pinky.{s}') or fs.get(f'ring.{s}')
        if a and b and a is not b:
            return self.p(a[1][0]) - self.p(b[1][0])
        return None

    def sole(self, pose=None):
        """Height of the lowest foot point (ankle and ball joints, toe tips) at rest or in `pose` (bone -> world
        matrix, facing not yet turned)."""
        j, bones = self.map.joints, self.ob.data.bones
        mw = self.ob.matrix_world
        out = []
        for s in 'LR':
            for k in (f'foot.{s}', f'toe.{s}'):
                n = j.get(k)
                if n is None:
                    continue
                m = pose[n] if pose is not None else mw @ bones[n].matrix_local
                out.append((self.turn @ m.translation).z)
                if k.startswith('toe') or f'toe.{s}' not in j:
                    out.append((self.turn @ (m @ Vector((0, bones[n].length, 0)))).z)
        return min(out)

    def hand_tip(self, s):
        fs = self.map.fingers
        f = fs.get(f'middle.{s}') or fs.get(f'index.{s}') or fs.get(f'ring.{s}')
        return self.p(f[1][0]) if f else None

    def frames(self, other):
        """Joint -> rotation frame (primary, hint) built from the same body directions on both skeletons, for
        the joints both have. `other` is the other Skeleton (frames that need a vector only one side has fall
        back to the parent's)."""
        j, oj = self.map.joints, other.map.joints
        out = {}
        up_spine = self.up
        out['hips'] = frame(self.side, self.up)
        out['spine'] = frame(up_spine, self.side)
        head = self.p(j['head'])
        neck0 = self.p(self.map.neck[0]) if self.map.neck else head
        out['neck'] = frame(head - neck0 if self.map.neck else up_spine, self.side)
        out['head'] = out['neck']
        for s in 'LR':
            chain = [k for k in ARM if f'{k}.{s}' in j and f'{k}.{s}' in oj]
            for a, b in zip(chain, chain[1:]):
                out[f'{a}.{s}'] = frame(self.p(j[f'{b}.{s}']) - self.p(j[f'{a}.{s}']), self.forward)
            hand = f'hand.{s}'
            tip, otip = self.hand_tip(s), other.hand_tip(s)
            palm, opalm = self.palm(s), other.palm(s)
            if hand in j and tip is not None and otip is not None:
                out[hand] = frame(tip - self.p(j[hand]), palm if palm is not None and opalm is not None
                                  else self.forward)
            elif f'forearm.{s}' in out:
                out[hand] = out[f'forearm.{s}']
            chain = [k for k in LEG if f'{k}.{s}' in j and f'{k}.{s}' in oj]
            for a, b in zip(chain, chain[1:]):
                out[f'{a}.{s}'] = frame(self.p(j[f'{b}.{s}']) - self.p(j[f'{a}.{s}']), self.side)
            if f'toe.{s}' in j and f'foot.{s}' in out:
                out[f'toe.{s}'] = out[f'foot.{s}']
            hint = palm if palm is not None and opalm is not None else self.forward
            for name in FINGER_ORDER:
                key = f'{name}.{s}'
                if key not in self.map.fingers or key not in other.map.fingers:
                    continue
                meta, segs = self.map.fingers[key]
                joints = [self.p(n) for n in segs]
                for i in range(len(segs)):
                    if i + 1 < len(segs):
                        out[f'{key}.{i}'] = frame(joints[i + 1] - joints[i], hint)
                    else:
                        out[f'{key}.{i}'] = out.get(f'{key}.{i - 1}', out.get(hand))
                if meta:
                    out[f'{key}.meta'] = frame(joints[0] - self.p(meta), hint)
        return out


def bone_of(sk, joint):
    """Bone name for a frames() key on this skeleton (spine/neck are chains, handled apart)."""
    j = sk.map.joints
    if joint in j:
        return j[joint]
    parts = joint.split('.')
    if len(parts) == 3:
        meta, segs = sk.map.fingers.get(f'{parts[0]}.{parts[1]}', (None, []))
        if parts[2] == 'meta':
            return meta
        i = int(parts[2])
        return segs[i] if i < len(segs) else None
    return None


def channelbag(action, slot):
    for layer in action.layers:
        for strip in layer.strips:
            cb = strip.channelbag(slot)
            if cb:
                return cb
    return None


def pick_slot(action, ob):
    if not len(action.slots):
        return None
    ad = ob.animation_data
    if ad and ad.action == action and ad.action_slot:
        return ad.action_slot
    return next((s for s in action.slots if s.name_display == ob.name), action.slots[0])


class Sampler:
    """The source armature's world pose at any (fractional) frame, read straight from the action's curves. Only
    for plain skeletons (imports): constraints and drivers aren't evaluated."""

    def __init__(self, ob, action, names):
        self.ob = ob
        bones = ob.data.bones
        need = set()
        for n in names:
            b = bones[n]
            while b is not None and b.name not in need:
                need.add(b.name)
                b = b.parent
        self.order = sorted(need, key=lambda n: depth(bones[n]))
        self.local = {}
        for n in self.order:
            b = bones[n]
            self.local[n] = (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
        self.parent = {n: bones[n].parent.name if bones[n].parent else None for n in self.order}
        self.mode = {n: ob.pose.bones[n].rotation_mode for n in self.order}
        cb = channelbag(action, pick_slot(action, ob))
        self.curves = {}
        for fc in (cb.fcurves if cb else ()):
            m = re.match(r'pose\.bones\["(.+)"\]\.(\w+)$', fc.data_path)
            if m and m.group(1) in need:
                self.curves[(m.group(1), m.group(2), fc.array_index)] = fc

    def value(self, n, prop, size, default, f):
        return [self.curves[(n, prop, i)].evaluate(f) if (n, prop, i) in self.curves else default[i]
                for i in range(size)]

    def basis(self, n, f):
        loc = Vector(self.value(n, 'location', 3, (0, 0, 0), f))
        mode = self.mode[n]
        if mode == 'QUATERNION':
            q = Quaternion(self.value(n, 'rotation_quaternion', 4, (1, 0, 0, 0), f))
        elif mode == 'AXIS_ANGLE':
            a, x, y, z = self.value(n, 'rotation_axis_angle', 4, (0, 0, 1, 0), f)
            q = Quaternion((x, y, z), a)
        else:
            q = Euler(self.value(n, 'rotation_euler', 3, (0, 0, 0), f), mode).to_quaternion()
        q.normalize()
        return Matrix.LocRotScale(loc, q, None)

    def pose(self, f):
        mw = self.ob.matrix_world
        arm = {}
        for n in self.order:
            p = self.parent[n]
            m = self.local[n] @ self.basis(n, f)
            arm[n] = arm[p] @ m if p else m
        return {n: mw @ m for n, m in arm.items()}


class EvalSampler:
    """Same as Sampler through Blender's own evaluation (frame_set), for sources with constraints or drivers.
    The source plays the action meanwhile (a hero rig in FK, as its game clips play) and meshes don't deform."""

    def __init__(self, ob, action, names):
        self.ob, self.action, self.names = ob, action, names
        sc = bpy.context.scene
        self.frame = sc.frame_current, sc.frame_subframe
        ad = ob.animation_data or ob.animation_data_create()
        self.was = ad.action, ad.action_slot
        self.props = {}
        if is_hero(ob):
            self.props = {k: ob[k] for k in ob.keys() if k.startswith('ik_')
                          and isinstance(ob[k], float)}
            for k in self.props:
                ob[k] = 0.0
        ad.action = action
        ad.action_slot = pick_slot(action, ob)
        self.mods = [m for o in sc.objects if o.type == 'MESH' for m in o.modifiers
                     if m.type == 'ARMATURE' and m.show_viewport]
        for m in self.mods:
            m.show_viewport = False
        ob.update_tag()

    def finish(self):
        ad = self.ob.animation_data
        ad.action = self.was[0]
        if self.was[0] is not None:
            ad.action_slot = self.was[1]
        for k, v in self.props.items():
            self.ob[k] = v
        for m in self.mods:
            m.show_viewport = True
        self.ob.update_tag()
        bpy.context.scene.frame_set(self.frame[0], subframe=self.frame[1])

    def pose(self, f):
        sc = bpy.context.scene
        sc.frame_set(int(math.floor(f)), subframe=f - math.floor(f))
        mw = self.ob.matrix_world
        return {n: mw @ self.ob.pose.bones[n].matrix for n in self.names}


def needs_eval(ob):
    if any(pb.constraints for pb in ob.pose.bones):
        return True
    ad = ob.animation_data
    return bool(ad and ad.drivers)


def posed(pose, bone):
    """Armature-space matrix of `bone` with the bones missing from `pose` at rest."""
    if bone.name not in pose:
        p = bone.parent
        pose[bone.name] = (posed(pose, p) @ p.matrix_local.inverted() @ bone.matrix_local) if p else \
            bone.matrix_local.copy()
    return pose[bone.name]


def chain_delta(deltas, x):
    """Rotation at fractional position x along a list of rotations (slerped between neighbours)."""
    x = min(max(x, 0.0), len(deltas) - 1)
    lo = int(math.floor(x))
    if lo >= len(deltas) - 1:
        return deltas[-1]
    return deltas[lo].slerp(deltas[lo + 1], x - lo)


class Retarget:
    def __init__(self, src, action, dst, root='TRAVEL', fingers=True, src_fps=None):
        self.src, self.action, self.dst = src, action, dst
        self.root, self.fingers = root, fingers
        self.smap, self.dmap = BoneMap(src), BoneMap(dst)
        sc = bpy.context.scene
        self.fps_scale = (src_fps or sc.render.fps / sc.render.fps_base) / (sc.render.fps / sc.render.fps_base)

    def check(self):
        """Error text, or '' when both skeletons have the joints a retarget needs."""
        miss = self.smap.missing()
        if miss:
            return f"Can't find these joints on {self.src.name}: {', '.join(miss)}"
        miss = self.dmap.missing()
        if miss:
            return f'{self.dst.name} has no humanoid skeleton (missing {", ".join(miss)})'
        return ''

    def pairs(self):
        """(source joint key, target bone) for every joint both have, spine/neck chains apart."""
        out = []
        for key in list(self.dmap.joints):
            if key in self.smap.joints and key not in ('hips',):
                out.append((key, self.dmap.joints[key]))
        if self.fingers:
            for key, (meta, segs) in self.dmap.fingers.items():
                if key not in self.smap.fingers:
                    continue
                smeta, ssegs = self.smap.fingers[key]
                for i, n in enumerate(segs[:len(ssegs)]):
                    out.append((f'{key}.{i}', n))
                if meta and smeta:
                    out.append((f'{key}.meta', meta))
        return out

    def run(self):
        err = self.check()
        if err:
            raise ValueError(err)
        dst_sk = Skeleton(self.dst, self.dmap)
        src_sk = Skeleton(self.src, self.smap)
        yaw = dst_sk.facing() - src_sk.facing()
        turn = Matrix.Rotation(yaw, 3, 'Z')
        src_sk = Skeleton(self.src, self.smap, turn)
        fs, fd = src_sk.frames(dst_sk), dst_sk.frames(src_sk)
        # Q turns a source bone's rest into the pose the hero rests in
        align = {k: fd[k] @ fs[k].transposed() for k in fs if k in fd}
        # clavicles carry only their motion relative to the chest: their rest direction is anatomy, not pose
        # (SMPL/RGB MoCap rests them ~24 deg up, heroes ~18 deg down), so matching it shrugged the hero's
        # shoulders. Swing and twist go over apart: the source's twist about its own clavicle axis would lift a
        # hero clavicle aimed elsewhere, so it turns the hero's about the hero's axis
        self.clav_dir = {}
        sj, dj = self.smap.joints, self.dmap.joints
        for s in 'LR':
            c, u = f'clavicle.{s}', f'upperarm.{s}'
            if c in align and u in sj and u in dj and self.smap.spine:
                align[c] = align['spine']
                d = src_sk.p(sj[u]) - src_sk.p(sj[c])
                self.clav_dir[sj[c]] = ((align['spine'] @ d).normalized(),
                                        (dst_sk.p(dj[u]) - dst_sk.p(dj[c])).normalized())

        pairs = self.pairs()
        src_names = {sj[k] if k in sj else bone_of(src_sk, k) for k, _ in pairs}
        src_names |= {sj['hips']} | set(self.smap.spine) | set(self.smap.neck)
        src_names.discard(None)
        sampler = (EvalSampler if needs_eval(self.src) else Sampler)(self.src, self.action, sorted(src_names))

        start, end = self.action.frame_range
        n_frames = int(math.floor((end - start) / self.fps_scale + 1e-6)) + 1
        hips_s = sj['hips']
        # source bone -> its frames() key; spine and neck bones line up through the chain's overall frame
        joint_of = {bone_of(src_sk, k): k for k, _ in pairs}
        joint_of.update({n: 'spine' for n in self.smap.spine})
        joint_of.update({n: 'neck' for n in self.smap.neck})
        joint_of[hips_s] = 'hips'
        rest_inv = {n: (align.get(joint_of.get(n), Matrix.Identity(3)) @ src_sk.rest[n]).inverted()
                    for n in src_names}

        feet = [sj[k] for k in ('foot.L', 'foot.R', 'toe.L', 'toe.R') if k in sj]
        frames_out = []
        self.ground = math.inf
        self.src_sole = []
        try:
            for i in range(n_frames):
                pose = sampler.pose(start + i * self.fps_scale)
                rot = {n: (turn @ pose[n].to_3x3()).normalized() @ rest_inv[n] for n in rest_inv}
                frames_out.append((rot, turn @ pose[hips_s].translation))
                self.ground = min([self.ground] + [(turn @ pose[n].translation).z for n in feet])
                self.src_sole.append(src_sk.sole(pose))
        finally:
            if hasattr(sampler, 'finish'):
                sampler.finish()
        return self.write(frames_out, pairs, src_sk, dst_sk, start)

    def target_rotations(self, rot, pairs, src_sk):
        """Hero bone -> world delta rotation for one frame."""
        sj = self.smap.joints
        q = {n: m.to_quaternion() for n, m in rot.items()}
        out = {}
        hips = q[sj['hips']]
        out[self.dmap.joints['hips']] = hips
        spine = [hips] + [q[n] for n in self.smap.spine]
        dn = len(self.dmap.spine)
        for i, n in enumerate(self.dmap.spine):
            out[n] = chain_delta(spine, (i + 1) / dn * len(self.smap.spine))
        top = spine[-1]
        neck = [top] + [q[n] for n in self.smap.neck]
        dn = len(self.dmap.neck)
        for i, n in enumerate(self.dmap.neck):
            out[n] = chain_delta(neck, (i + 1) / dn * len(self.smap.neck))
        for key, n in pairs:
            sn = sj.get(key) or bone_of(src_sk, key)
            if sn in self.clav_dir:
                v, v_hero = self.clav_dir[sn]
                rel = top.inverted() @ q[sn]
                swing = v.rotation_difference(rel @ v)
                twist = swing.inverted() @ rel
                axis, ang = twist.to_axis_angle()
                if axis.dot(v) < 0:
                    ang = -ang
                out[n] = top @ swing @ Quaternion(v_hero, ang)
            elif sn in q:
                out[n] = q[sn]
        return out

    def write(self, frames_out, pairs, src_sk, dst_sk, start):
        bones = self.dst.data.bones
        first = self.target_rotations(frames_out[0][0], pairs, src_sk)
        keyed = set()
        for n in first:
            b = bones[n]
            while b is not None:
                keyed.add(b.name)
                b = b.parent
        order = sorted(keyed, key=lambda n: depth(bones[n]))
        local = {n: (bones[n].parent.matrix_local.inverted() @ bones[n].matrix_local) if bones[n].parent
                 else bones[n].matrix_local.copy() for n in order}
        scale = dst_sk.legs / src_sk.legs
        src_hips_rest = src_sk.p(self.smap.joints['hips']).copy()
        # BVH roots rest at the origin and stand up through their keys: heights count from the lowest the feet
        # get in the clip, against the hips' height over the feet at rest
        sj = self.smap.joints
        rest_ground = min(src_sk.p(sj[k]).z for k in ('foot.L', 'foot.R', 'toe.L', 'toe.R') if k in sj)
        src_hips_rest.z += self.ground - rest_ground
        offsets = [(pos - src_hips_rest) * scale for _rot, pos in frames_out]
        if self.root in ('TRAVEL', 'IN_PLACE'):
            first_xy = offsets[0].xy.copy()
            last_xy = offsets[-1].xy.copy()
            n = max(len(offsets) - 1, 1)
            for i, o in enumerate(offsets):
                drift = first_xy + (last_xy - first_xy) * (i / n) if self.root == 'IN_PLACE' else first_xy
                o.x -= drift.x
                o.y -= drift.y
        values, soles = self.bake(frames_out, pairs, src_sk, dst_sk, order, local, first, offsets)
        # joints line up the hips, but the hero's feet aren't the source's (ankle height, foot length, toe tips):
        # lift the clip so the hero's lowest foot point is never under the source's (scaled) where the source
        # stands, else FK feet sink a few cm into the floor
        if soles:
            src_floor = src_sk.sole() + self.ground - rest_ground
            src_rel = [(z - src_floor) * scale for z in self.src_sole]
            hero_rel = [z - dst_sk.sole() for z in soles]
            near = [i for i, z in enumerate(src_rel) if z < PLANT_HEIGHT * dst_sk.legs] or range(len(src_rel))
            lift = max(src_rel[i] - hero_rel[i] for i in near)
            if abs(lift) > 1e-5:
                for o in offsets:
                    o.z += lift
                values, soles = self.bake(frames_out, pairs, src_sk, dst_sk, order, local, first, offsets)
        return values, start, order

    def bake(self, frames_out, pairs, src_sk, dst_sk, order, local, first, offsets):
        """Basis (location, rotation) per keyed bone per frame, and the hero's lowest foot point per frame."""
        dst = self.dst
        bones = dst.data.bones
        mw = dst.matrix_world
        mw3_inv = mw.to_3x3().normalized().inverted()
        mw_inv = mw.inverted()
        hips_t = self.dmap.joints['hips']
        hips_rest = dst_sk.p(hips_t)
        rest_world = dst_sk.rest
        feet = [n for k, n in self.dmap.joints.items() if k.split('.')[0] in ('foot', 'toe')]
        prev = {}
        values = {}
        soles = []
        for i, (rot, _pos) in enumerate(frames_out):
            deltas = self.target_rotations(rot, pairs, src_sk) if i else first
            pose = {}
            for n in order:
                p = bones[n].parent.name if bones[n].parent else None
                base = (pose[p] @ local[n]) if p else local[n]
                if n in deltas:
                    want = mw3_inv @ (deltas[n].to_matrix() @ rest_world[n])
                    b_rot = (base.to_3x3().normalized().inverted() @ want).to_quaternion()
                    b_loc = Vector()
                    if n == hips_t:
                        b_loc = base.inverted() @ (mw_inv @ (hips_rest + offsets[i]))
                    b_rot.normalize()
                    if n in prev and prev[n].dot(b_rot) < 0:
                        b_rot.negate()
                    prev[n] = b_rot
                    basis = Matrix.LocRotScale(b_loc, b_rot, None)
                else:
                    b_rot, b_loc, basis = Quaternion(), Vector(), Matrix.Identity(4)
                pose[n] = base @ basis
                values.setdefault(n, []).append((b_loc, b_rot))
            soles.append(dst_sk.sole({n: mw @ posed(pose, bones[n]) for n in feet}))
        return values, soles

    def apply(self, name):
        values, start, order = self.run()
        dst = self.dst
        act = bpy.data.actions.new(name)
        slot = act.slots.new('OBJECT', dst.name)
        cb = act.layers.new('Layer').strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
        frames = [start + i for i in range(len(next(iter(values.values()))))]
        for n in order:
            locs = [v[0] for v in values[n]]
            rots = [v[1] for v in values[n]]
            for prop, vals, size in (('location', locs, 3), ('rotation_quaternion', rots, 4)):
                for k in range(size):
                    fc = cb.fcurves.new(f'pose.bones["{n}"].{prop}', index=k, group_name=n)
                    fc.keyframe_points.add(len(frames))
                    co = [c for f, v in zip(frames, vals) for c in (f, v[k])]
                    fc.keyframe_points.foreach_set('co', co)
                    fc.update()
        act['dlrig_clips'] = []
        return act


def source_label(src, action):
    name = action.name
    if 'mixamo' in name.lower() or '|' in name:
        name = src.get('dlr_retarget_name') or src.name
    return name


def use_on_rig(context, rig, act):
    """Plays the action on the rig the way Game Animation's New Action does: body at rest, limbs in FK. Unlike a
    game clip it doesn't place the weapon, so the weapon stays in hand."""
    hold = rig.get('prop_pose', {})
    helpers = ('CTRL_', 'FACE', 'PHYS-', 'TW-', 'IKC-', 'IKE-', 'IKT-', 'IKR-', 'IKS-', 'MCH-')
    for b in rig.pose.bones:
        if b.name.startswith(helpers):
            continue
        b.location = (0, 0, 0)
        b.rotation_quaternion = (1, 0, 0, 0)
        b.rotation_euler = (0, 0, 0)
        b.scale = (1, 1, 1)
        if b.name in hold:
            v = list(hold[b.name])
            b.location, b.rotation_quaternion, b.scale = v[0:3], v[3:7], v[7:10]
    for p in rig.get('clip_off', ['weapon_hold']):
        if p in rig:
            rig[p] = 1.0
    for limb in rig.get('limbs', ('arm', 'leg')):
        for s in 'LR':
            if f'ik_{limb}_{s}' in rig:
                rig[f'ik_{limb}_{s}'] = 0.0
    rig.animation_data_create()
    rig.animation_data.action = act
    rig.animation_data.action_slot = act.slots[0]
    rig.update_tag()
    sc = context.scene
    sc.frame_start = int(act.frame_range[0])
    sc.frame_end = max(int(math.ceil(act.frame_range[1])), sc.frame_start + 1)
    sc.frame_set(sc.frame_start)


def insert_on_rig(context, rig, clip):
    """Splices the retargeted clip into the rig's current action from the current frame on, the way Game
    Animation's Insert at Current Frame does (old keys before and after it stay). The weapon stays in hand there
    (keyed, so game clips around it still place it themselves)."""
    from . import rig_ui
    ui = rig_ui()
    sc = context.scene
    start, end = clip.frame_range
    at = sc.frame_current
    cb_src = channelbag(clip, clip.slots[0])
    ad = rig.animation_data
    recorded = ui['clips_in'](ad.action if ad else None)
    ui['insert_clip'](rig, ui['channelbag'](rig), cb_src, at, start, end)
    first, last = float(at), at + end - start
    ui['key_switches'](rig, {p: 1.0 for p in rig.get('clip_off', ['weapon_hold'])}, first, last)
    act = rig.animation_data.action
    # game clips it overwrote lose their effects; the retargeted motion has none
    act['dlrig_clips'] = sorted((c for c in recorded if c['last'] <= first or c['first'] >= last),
                                key=lambda c: c['first'])
    sc.frame_end = max(sc.frame_end, math.ceil(last - 1e-3))
    if act.use_frame_range:
        act.frame_end = max(act.frame_end, sc.frame_end)
    for p in ui['ik_props'](rig):
        rig[p] = 0.0
    ui['update'](context)
    return act


# a foot counts as standing within this height over the floor and below this speed, both in leg lengths (per second)
PLANT_HEIGHT = 0.06
PLANT_SPEED = 0.5
# frames a planted foot's correction fades in and out over
PLANT_FADE = 4


def foot_points(rig, s, pose=True):
    """Ankle, ball and toe tip of one leg in armature space (pose or rest)."""
    from . import rig_ui
    ui = rig_ui()
    end = ui['limb_names']('leg', s)[2]
    feet = ui['foot_names'](rig, 'leg', s)
    bones = rig.pose.bones if pose else rig.data.bones
    head, tail = ('head', 'tail') if pose else ('head_local', 'tail_local')
    if feet:
        ball = bones[feet[3]]
        return getattr(bones[end], head).copy(), getattr(ball, head).copy(), getattr(ball, tail).copy()
    b = bones[end]
    return getattr(b, head).copy(), (getattr(b, head) + getattr(b, tail)) / 2, getattr(b, tail).copy()


def plant_offsets(pts, floor, size, fps):
    """Per-frame armature-space moves for one foot (pts: its foot_points per frame) that pin it in place while it
    stands (ball held at its mean spot, lowest point on the floor), fade over PLANT_FADE frames either side, and
    keep it out of the floor everywhere."""
    n = len(pts)
    low = [min(p.z for p in fr) for fr in pts]
    ball = [fr[1] for fr in pts]
    speed = []
    for i in range(n):
        a, b = ball[max(i - 1, 0)], ball[min(i + 1, n - 1)]
        speed.append((b - a).xy.length / max(min(i + 1, n - 1) - max(i - 1, 0), 1) * fps)
    stand = [low[i] - floor < PLANT_HEIGHT * size and speed[i] < PLANT_SPEED * size for i in range(n)]
    runs = []
    i = 0
    while i < n:
        if stand[i]:
            j = i
            while j + 1 < n and stand[j + 1]:
                j += 1
            if j > i:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    offs = [Vector() for _ in range(n)]
    for i0, i1 in runs:
        anchor = sum((ball[i].xy for i in range(i0, i1 + 1)), Vector((0, 0))) / (i1 - i0 + 1)
        for i in range(i0, i1 + 1):
            offs[i] = Vector((anchor.x - ball[i].x, anchor.y - ball[i].y, floor - low[i]))
    for i in range(n):
        if stand[i] and any(i0 <= i <= i1 for i0, i1 in runs):
            continue
        near = None
        for i0, i1 in runs:
            for edge in (i0, i1):
                d = abs(i - edge)
                if d <= PLANT_FADE and (near is None or d < near[0]):
                    near = (d, edge)
        if near:
            d, edge = near
            offs[i] = offs[edge] * (0.5 + 0.5 * math.cos(math.pi * d / (PLANT_FADE + 1)))
    for i in range(n):
        under = floor - (low[i] + offs[i].z)
        if under > 0:
            offs[i].z += under
    return offs, runs


def legs_to_ik(context, rig, first, last, plant=False):
    """Keys the leg IK controls on frames first..last where the (FK) retarget has the feet and switches the legs to
    IK there, like Animation to IK. plant: the feet also stay out of the floor and don't slide while they stand.
    Returns the standing runs per side."""
    from . import rig_ui
    ui = rig_ui()
    legs = [s for s in 'LR' if f'ik_leg_{s}' in rig]
    props = [f'ik_leg_{s}' for s in legs]
    if not legs:
        return {}
    pb = rig.pose.bones
    sc = context.scene
    cb = ui['channelbag'](rig)
    was = {p: rig[p] for p in props}
    # IK switches the action keys would undo the FK/IK flips each frame needs
    muted = [f for f in cb.fcurves if f.data_path in [f'["{p}"]' for p in props] and not f.mute]
    for f in muted:
        f.mute = True

    def switch(v):
        for p in props:
            rig[p] = v
        ui['update'](context)
    keep = sc.frame_current
    frames = range(first, last + 1)
    pts = {s: [] for s in legs}
    runs = {}
    try:
        with ui['FastEval'](rig):
            for f in frames:
                sc.frame_set(f)
                switch(0.0)
                fk = {}
                for s in legs:
                    fk[s] = {n: pb[n].matrix.copy() for n in ui['limb_names']('leg', s)[:2]}
                    pts[s].append(foot_points(rig, s))
                    ui['ik_from_fk'](context, rig, 'leg', s, key=True)
                switch(1.0)
                for s in legs:
                    ui['match_twist'](context, rig, 'leg', s, fk[s], key=True)
            if plant:
                fps = sc.render.fps / sc.render.fps_base
                offs = {}
                for s in legs:
                    rest = foot_points(rig, s, pose=False)
                    up = ui['limb_names']('leg', s)[0]
                    size = (rig.data.bones[up].head_local - rest[0]).length
                    offs[s], runs[s] = plant_offsets(pts[s], min(p.z for p in rest), size, fps)
                for i, f in enumerate(frames):
                    moved = [s for s in legs if offs[s][i].length > 1e-6]
                    if not moved:
                        continue
                    sc.frame_set(f)
                    switch(1.0)
                    for s in moved:
                        ctrl = pb[ui['limb_names']('leg', s)[3]]
                        want = pts[s][i][1] + offs[s][i]
                        # the IK end doesn't follow the control one to one (the chain bends, limb lengths differ
                        # from the clip's), so the control steps until the ball is where it should be
                        for _ in range(12):
                            err = want - foot_points(rig, s)[1]
                            if err.length < 2e-4:
                                break
                            m = ctrl.matrix.copy()
                            m.translation += err
                            ctrl.matrix = m
                            ui['update'](context)
                        ui['key_bone'](ctrl, rot=False)
    finally:
        for f in muted:
            f.mute = False
        for p, v in was.items():
            rig[p] = v
    ui['key_switches'](rig, {p: 1.0 for p in props}, first, last)
    sc.frame_set(keep)
    ui['update'](context)
    return runs


def hero_target(context):
    s = context.scene.dlr_retarget
    if is_hero(s.target):
        return s.target
    ob = context.active_object
    if ob is not None and not is_hero(ob):
        ob = ob.find_armature() or ob.parent
    if is_hero(ob):
        return ob
    return next((o for o in context.scene.objects if is_hero(o)), None)


class DLR_OT_retarget(bpy.types.Operator):
    bl_idname = 'dlr.retarget'
    bl_label = 'Retarget Animation'
    bl_description = ("Put the source skeleton's animation on the hero as a new action or into its current one "
                      '(arms and legs in FK), the way a game animation loads')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.dlr_retarget
        return s.source is not None and s.action is not None and hero_target(context) is not None

    def execute(self, context):
        s = context.scene.dlr_retarget
        rig = hero_target(context)
        if s.source == rig:
            self.report({'ERROR'}, 'Source and hero are the same rig')
            return {'CANCELLED'}
        job = Retarget(s.source, s.action, rig, root=s.root, fingers=s.fingers,
                       src_fps=s.source.get('dlr_retarget_fps'))
        try:
            act = job.apply(f'{source_label(s.source, s.action)} ({rig["dlrig"]})')
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        bones = len(job.pairs()) + len(job.dmap.spine) + len(job.dmap.neck) + 1
        if s.mode == 'INSERT':
            at = context.scene.frame_current
            n = act.frame_range[1] - act.frame_range[0]
            name = act.name
            clip = act
            act = insert_on_rig(context, rig, clip)
            bpy.data.actions.remove(clip)
            first, last = at, at + round(n)
            msg = f'{name}: {bones} bones, inserted at frames {at}-{at + n:.0f} of {act.name}'
        else:
            use_on_rig(context, rig, act)
            first, last = (round(x) for x in act.frame_range)
            msg = f'{act.name}: {bones} bones, frames {first}-{last}'
        if s.legs != 'FK':
            legs_to_ik(context, rig, first, last, plant=s.legs == 'PLANT')
            msg += ', legs in IK'
        self.report({'INFO'}, msg)
        if getattr(context.scene, 'dlrig_phys_auto', False) and hasattr(bpy.ops.dlrig, 'bake_physics'):
            bpy.ops.dlrig.bake_physics()
        return {'FINISHED'}


class DLR_OT_retarget_import(bpy.types.Operator):
    bl_idname = 'dlr.retarget_import'
    bl_label = 'Import Animation'
    bl_description = 'Import an animation file (FBX, BVH, glTF) as the retarget source. It goes in a hidden collection'
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.fbx;*.bvh;*.glb;*.gltf', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            src = import_source(context, self.filepath)
        except (RuntimeError, ValueError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        s = context.scene.dlr_retarget
        s.source = src
        miss = BoneMap(src).missing()
        if miss:
            self.report({'WARNING'}, f"Imported {src.name}, but can't find joints: {', '.join(miss)}")
        return {'FINISHED'}


def import_source(context, path):
    """Imports the file into the Retarget Sources collection (hidden) and returns its animated armature. The
    scene keeps its frame rate; the file's own rate is stored on the armature so the retarget plays it at its
    speed."""
    sc = context.scene
    fps = (sc.render.fps, sc.render.fps_base)
    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    if ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=path, use_anim=True)
    elif ext == '.bvh':
        bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, update_scene_duration=False)
    elif ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        raise ValueError(f'Not an FBX, BVH or glTF file: {os.path.basename(path)}')
    new = [o for o in bpy.data.objects if o not in before]
    file_fps = sc.render.fps / sc.render.fps_base
    sc.render.fps, sc.render.fps_base = fps
    arms = [o for o in new if o.type == 'ARMATURE']
    def curves(o):
        a = o.animation_data.action if o.animation_data else None
        return len(channelbag(a, pick_slot(a, o)).fcurves) if a and channelbag(a, pick_slot(a, o)) else 0
    arms.sort(key=curves, reverse=True)
    if not arms or not curves(arms[0]):
        bpy.data.batch_remove(new)
        raise ValueError(f'No animated skeleton in {os.path.basename(path)}')
    col = bpy.data.collections.get(IMPORT_COLLECTION)
    if col is None:
        col = bpy.data.collections.new(IMPORT_COLLECTION)
    if col.name not in sc.collection.children:
        sc.collection.children.link(col)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
    lc = next((l for l in context.view_layer.layer_collection.children if l.collection == col), None)
    if lc:
        lc.hide_viewport = True
    src = arms[0]
    src['dlr_retarget_name'] = os.path.splitext(os.path.basename(path))[0]
    src['dlr_retarget_fps'] = file_fps
    return src


def poll_armature(_self, ob):
    return ob.type == 'ARMATURE'


def poll_hero(_self, ob):
    return is_hero(ob)


def source_changed(self, context):
    src = self.source
    a = src.animation_data.action if src is not None and src.animation_data else None
    if a is not None:
        self.action = a
    fill_map(self)


_filling = False


def fill_map(s):
    """Loads the source's joints (found by name, or picked by hand) into the Bone Map rows."""
    global _filling
    _filling = True
    try:
        s.joints.clear()
        s.map_owner = ''
        if s.source is None:
            return
        found = BoneMap(s.source).joints
        for key in BODY_JOINTS:
            row = s.joints.add()
            row.joint = key
            row.bone = found.get(key, '')
        s.map_owner = s.source.name
    finally:
        _filling = False


def map_synced(s):
    return s.source is not None and s.map_owner == s.source.name and len(s.joints) == len(BODY_JOINTS)


def joint_bone_changed(self, context):
    s = context.scene.dlr_retarget
    if _filling or not map_synced(s):
        return
    m = dict(s.source.get(MAP_PROP) or {})
    m[self.joint] = self.bone
    s.source[MAP_PROP] = m


class DLR_retarget_joint(bpy.types.PropertyGroup):
    joint: bpy.props.StringProperty()
    bone: bpy.props.StringProperty(name='Bone', update=joint_bone_changed,
                                   description="The source bone for this joint (empty: the source doesn't have it)")


class DLR_retarget_settings(bpy.types.PropertyGroup):
    source: bpy.props.PointerProperty(
        type=bpy.types.Object, poll=poll_armature, update=source_changed, name='Source',
        description='The skeleton whose animation goes on the hero (Import Animation sets it)')
    action: bpy.props.PointerProperty(type=bpy.types.Action, name='Action',
                                      description="The source's animation to retarget")
    target: bpy.props.PointerProperty(
        type=bpy.types.Object, poll=poll_hero, name='Hero',
        description='The hero rig that gets the animation (empty: the selected rig)')
    root: bpy.props.EnumProperty(
        name='Root Motion', default='TRAVEL',
        items=[('TRAVEL', 'Travel', 'Keep the hips travel, starting where the hero stands'),
               ('IN_PLACE', 'In Place', 'Take out the straight-line travel from the first frame to the last, keep '
                                        'the sway (dances, walk cycles)')])
    mode: bpy.props.EnumProperty(
        name='Mode', default='NEW',
        items=[('NEW', 'New Action', 'Put the animation on the hero as a new action'),
               ('INSERT', 'Insert at Frame', "Splice the animation into the hero's current action from the "
                                            'current frame on (the keys before and after it stay)')])
    fingers: bpy.props.BoolProperty(name='Fingers', default=True,
                                    description="Copy the source's finger motion (off: the hero's hands stay open)")
    legs: bpy.props.EnumProperty(
        name='Legs', default='FK',
        items=[('FK', 'FK', 'Legs in FK, like a game animation'),
               ('IK', 'IK', 'Key the foot IK controls along the animation and switch the legs to IK, to edit the '
                            'steps'),
               ('PLANT', 'Plant', 'Legs in IK, and the feet stay put while they stand (no sliding) and never go '
                                  'into the floor')])
    joints: bpy.props.CollectionProperty(type=DLR_retarget_joint)
    map_owner: bpy.props.StringProperty()


_map_cache = {}


def map_summary(src):
    key = (src.name, len(src.data.bones), tuple(sorted((src.get(MAP_PROP) or {}).items())))
    if key not in _map_cache:
        bm = BoneMap(src)
        _map_cache[key] = (bm.count(), bm.missing(), len(bm.spine), len(bm.neck), len(bm.fingers))
    return _map_cache[key]


class DLR_PT_retarget(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Hero Rig'
    bl_label = 'Retarget Animation'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return any(is_hero(o) for o in context.scene.objects)

    def draw(self, context):
        layout = self.layout
        s = context.scene.dlr_retarget
        layout.operator('dlr.retarget_import', icon='IMPORT')
        # labels above the fields: imported actions have long names ("Armature|mixamo.com|Layer0")
        col = layout.column(align=True)
        col.label(text='Source')
        col.prop(s, 'source', text='')
        col.label(text='Action')
        col.prop(s, 'action', text='')
        col.label(text='Hero')
        col.prop(s, 'target', text='')
        if s.source is not None:
            count, miss = map_summary(s.source)[:2]
            if miss:
                uitext.label(context, layout, f"Missing joints: {', '.join(miss)}", icon='ERROR')
            else:
                uitext.label(context, layout, f'{count} joints found', icon='CHECKMARK')
        layout.row().prop(s, 'root', expand=True)
        layout.prop(s, 'fingers')
        col = layout.column(align=True)
        col.label(text='Legs')
        col.row(align=True).prop(s, 'legs', expand=True)
        layout.column(align=True).prop(s, 'mode', expand=True)
        layout.operator('dlr.retarget', icon='ARMATURE_DATA')


class DLR_OT_retarget_map_read(bpy.types.Operator):
    bl_idname = 'dlr.retarget_map_read'
    bl_label = 'Show Bone Map'
    bl_description = "List the source's joints so you can change them"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.dlr_retarget.source is not None

    def execute(self, context):
        fill_map(context.scene.dlr_retarget)
        return {'FINISHED'}


class DLR_OT_retarget_map_reset(bpy.types.Operator):
    bl_idname = 'dlr.retarget_map_reset'
    bl_label = 'Find by Name'
    bl_description = 'Forget the bones picked by hand and find every joint by its name again'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.dlr_retarget.source is not None

    def execute(self, context):
        s = context.scene.dlr_retarget
        if MAP_PROP in s.source:
            del s.source[MAP_PROP]
        fill_map(s)
        return {'FINISHED'}


def joint_label(key):
    joint, _, side = key.partition('.')
    return f'{JOINT_LABELS[joint]} {side}'.strip()


class DLR_PT_retarget_map(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Hero Rig'
    bl_label = 'Bone Map'
    bl_parent_id = 'DLR_PT_retarget'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.scene.dlr_retarget.source is not None

    def draw(self, context):
        layout = self.layout
        s = context.scene.dlr_retarget
        src = s.source
        if not map_synced(s):
            layout.operator('dlr.retarget_map_read', icon='BONE_DATA')
            return
        _count, _miss, spine, neck, fingers = map_summary(src)
        uitext.label(context, layout, f'Spine {spine} bones, neck {neck}, {fingers} fingers (from hips, head and '
                                      'hands)')
        # label above each field: source bone names are long ("mixamorig:RightShoulder")
        col = layout.column(align=True)
        for row in s.joints:
            uitext.label(context, col, joint_label(row.joint))
            col.prop_search(row, 'bone', src.data, 'bones', text='')
        layout.operator('dlr.retarget_map_reset', icon='FILE_REFRESH')


CLASSES = (DLR_retarget_joint, DLR_retarget_settings, DLR_OT_retarget, DLR_OT_retarget_import,
           DLR_OT_retarget_map_read, DLR_OT_retarget_map_reset)
PANELS = (DLR_PT_retarget, DLR_PT_retarget_map)


_parent = [None]


def _detach_panels():
    for c in reversed(PANELS):
        if c.is_registered:
            bpy.utils.unregister_class(c)


def attach_panel():
    """(Re)registers the panels under the Hero Rig panel, which rig_ui.py registers whenever a rig is opened
    (see effects.attach_panel)."""
    _detach_panels()
    parent = getattr(bpy.types, DLR_PT_retarget.bl_parent_id, None)
    _parent[0] = parent
    if parent is not None:
        for c in PANELS:
            bpy.utils.register_class(c)


def _watch_parent():
    if getattr(bpy.types, DLR_PT_retarget.bl_parent_id, None) is not _parent[0]:
        attach_panel()
    return 1.0


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.dlr_retarget = bpy.props.PointerProperty(type=DLR_retarget_settings)
    attach_panel()
    bpy.app.timers.register(_watch_parent, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_watch_parent):
        bpy.app.timers.unregister(_watch_parent)
    _detach_panels()
    del bpy.types.Scene.dlr_retarget
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
