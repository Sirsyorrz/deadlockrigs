"""blender -b out/<hero>_rig.blend -P test_rig.py : numeric checks of the rig (no renders).
Prints PASS/FAIL lines and a final 'FAILS [...]'; checks for parts the hero lacks are skipped."""
import json
import math
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

t = bpy.data.texts['dlrig_ui.py']
ns = {'__name__': 'dlrig_ui'}
exec(compile(t.as_string(), t.name, 'exec'), ns)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE' and 'dlrig' in o)
sc = bpy.context.scene
bpy.context.view_layer.objects.active = arm
pb = arm.pose.bones
# same model size measure as rig.py: 1 for heroes, ~19 for the Hidden King
SCALE = arm.get('rig_scale', 1.0)
fails = []
limbs = [(limb, s) for limb in ns['limb_list'](arm) for s in 'LR' if f'ik_{limb}_{s}' in arm]
IK_PROPS = [f'ik_{limb}_{s}' for limb, s in limbs]
HELPERS = ('IK_', 'pole_', 'IKC-', 'IKE-', 'IKT-', 'IKR-', 'IKS-', 'MCH-')
# the materials' vertex jitter (map_anim.py) moves with time, not with the rig
for ob in bpy.data.objects:
    for mod in ob.modifiers:
        if mod.type == 'NODES' and mod.name.startswith('Deadlock motion'):
            mod.show_viewport = False


def check(name, ok, detail=''):
    print(('PASS' if ok else 'FAIL'), name, detail)
    if not ok:
        fails.append(name)


def update():
    arm.update_tag()
    bpy.context.view_layer.update()


def verts(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', a)
    ev.to_mesh_clear()
    return a.reshape(-1, 3)


def reset():
    if arm.animation_data:
        arm.animation_data.action = None
    for b in pb:
        b.location = (0, 0, 0)
        b.rotation_quaternion = (1, 0, 0, 0)
        b.rotation_euler = (0, 0, 0)
        b.scale = (1, 1, 1)
    if 'FACE' in pb:
        for k in pb['FACE'].keys():
            pb['FACE'][k] = 0.0
    for p in IK_PROPS:
        arm[p] = 1.0
    update()


def mats():
    return {b.name: b.matrix.copy() for b in pb}


def names(limb, s):
    """Upper, lower and end bone and the IK control."""
    return list(ns['limb_names'](limb, s)[:4])


# tails: visible FK rings that bend the skin, and the tip control pulling the tail with IK on
for t in arm.get('tails', []):
    reset()
    chain = [b.name for b in pb if b.name.startswith(t + '_') and b.name[len(t) + 1:].isdigit()]
    tip = next(n for n in (t + '_end', chain[-1]) if n in pb)
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.vertex_groups.get(chain[1])]
    # Mirage's tail is on the djinn hand, hidden until his ability
    hidden = [o for o in meshes if o.hide_viewport or o.hide_get()]
    for o in hidden:
        # its bodygroup / extra model driver would hide it again
        for fc in (o.animation_data.drivers if o.animation_data else []):
            if fc.data_path in ('hide_viewport', 'hide_render'):
                fc.mute = True
        o.hide_viewport = False
        o.hide_set(False)
    update()
    before = [verts(o) for o in meshes]
    pb[chain[1]].rotation_quaternion = Quaternion((1, 0, 0), math.radians(30))
    update()
    skin = max((np.linalg.norm(verts(o) - v, axis=1).max() for o, v in zip(meshes, before)), default=0)
    # a rider's (Rat King's rats) tail is with the rest of its controls, and as small as it is
    rider = next((r for r in arm.get('riders', {}) if t.startswith(r + '_')), None)
    coll = 'Minions' if rider else 'Tail'
    shown = any(c.is_visible and c.name == coll for c in arm.data.bones[chain[0]].collections)
    bends = skin > 0.01 * (arm['riders'][rider] if rider else 1)
    check(f'{t} FK bends the skin', bends and shown and pb[chain[1]].custom_shape is not None,
          f'{len(chain)} bones, {skin * 1000:.0f} mm, collection shown {shown}')
    for o in hidden:
        o.hide_viewport = True
        o.hide_set(True)
        for fc in (o.animation_data.drivers if o.animation_data else []):
            fc.mute = False
    # the tip of an FK curl is in reach: the control put there pulls the straight tail onto it
    reset()
    arm['ik_' + t] = 0.0
    along = arm.data.bones[tip].head_local - arm.data.bones[chain[0]].head_local
    across = along.cross(Vector((0, 0, 1))) if abs(along.normalized().z) < 0.9 else along.cross(Vector((1, 0, 0)))
    for n in chain:
        axis = arm.data.bones[n].matrix_local.to_3x3().inverted() @ across
        pb[n].rotation_quaternion = Quaternion(axis.normalized(), math.radians(60 / len(chain)))
    update()
    goal = pb[tip].head.copy()
    for n in chain:
        pb[n].rotation_quaternion = (1, 0, 0, 0)
    update()
    ctrl = pb['IK_' + t]
    ctrl.matrix = Matrix.Translation(goal) @ ctrl.matrix.to_3x3().to_4x4()
    update()
    fk = (pb[tip].head - goal).length
    arm['ik_' + t] = 1.0
    update()
    gap = (pb[tip].head - goal).length
    check(f'{t} IK reaches its control', gap < 0.002 and fk > 0.002, f'{gap * 1000:.1f} mm off, FK tip {fk * 1000:.0f} mm away')
    # the control rides the FK tip, so with IK on and the control left alone a curl (a clip) plays as FK
    reset()
    arm['ik_' + t] = 1.0
    for n in chain:
        axis = arm.data.bones[n].matrix_local.to_3x3().inverted() @ across
        pb[n].rotation_quaternion = Quaternion(axis.normalized(), math.radians(60 / len(chain)))
    update()
    on = pb[tip].head.copy()
    arm['ik_' + t] = 0.0
    update()
    off = (pb[tip].head - on).length
    check(f'{t} IK left alone keeps the FK pose', off < 0.002, f'{off * 1000:.1f} mm')
    # past its reach: held at its length without stretch, reaching the box with it, and back to its length after
    if f'stretch_{t}' in arm:
        reset()
        arm['ik_' + t] = 1.0
        base = pb[chain[0]].head.copy()
        links = [arm.data.bones[n].head_local for n in chain + ([tip] if tip not in chain else [])]
        length = sum((b - a).length for a, b in zip(links, links[1:]))
        out = (pb[tip].head - base).normalized() * length * 1.3
        ctrl.matrix = Matrix.Translation(base + out) @ ctrl.matrix.to_3x3().to_4x4()
        update()
        held = (pb[tip].head - base).length / out.length
        arm[f'stretch_{t}'] = 1.0
        update()
        gap = (pb[tip].head - base - out).length
        arm[f'stretch_{t}'] = 0.0
        update()
        back = (pb[tip].head - base).length / out.length
        check(f'{t} stretch reaches past its length', held < 0.8 and gap < 0.002 and back < 0.8,
              f'{held:.2f} of the way without, {gap * 1000:.1f} mm off with')
    arm['ik_' + t] = 0.0
    ctrl.location = (0, 0, 0)
    update()

clips = sorted(c[0] for c in ns['clip_items'](None, bpy.context))


def find_clip(*cands, contains=None):
    for c in cands:
        if c in clips:
            return c
    return next((c for c in clips if contains and contains in c), None)


IDLE = ns['idle_clip'](bpy.context)
# NPCs without a run test the loader, physics and IK conversion on a walk (the Walker) or their idle (the patrons)
RUN = find_clip('game_out_of_combat_run_n', 'game_primary_run_n', 'game_weapon_run_n', contains='run_n') or \
    find_clip(contains='walk_n') or IDLE
POSE = find_clip('game_ui_hero_select', contains='ui_') or IDLE
JUMP = find_clip('game_jump_ground', contains='jump')
print('clips', len(clips), 'run', RUN, 'idle', IDLE, 'pose', POSE, 'jump', JUMP, 'limbs', limbs)

# rest pose untouched by the rig (a held prop's chain would reach for the prop, which sits at the origin at rest, and
# a held weapon leaves the origin for the hand)
reset()
for p in ('prop_chain', 'weapon_hold', 'prop_follow'):
    if p in arm:
        arm[p] = 0.0
        update()
for ob in [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_viewport and not o.name.startswith('WGT-')]:
    base = np.array([v.co for v in ob.data.vertices])
    if not len(base):
        continue
    drift = np.abs(verts(ob) - base).max() * 1000
    # the IK solver's precision is relative, so a 12 m boss is allowed proportionally more
    check(f'rest drift {ob.name}', drift < 0.05 * max(SCALE, 1.0), f'{drift:.4f} mm')

if 'prop_chain' in arm:
    arm['prop_chain'] = 1.0

# a held weapon stays in the hand when the arm moves, and game clips switch the hold off
if 'weapon_hold' in arm:
    hand = arm['weapon_anchor']
    reset()
    bpy.ops.dlrig.reset_pose()
    arm['weapon_hold'] = 1.0
    ik = f'ik_arm_{hand[-1]}'
    if ik in arm:
        arm[ik] = 0.0
    update()
    rel = pb[hand].matrix.inverted() @ pb['weapon'].matrix
    near = (pb['weapon'].head - pb[hand].head).length
    pb[hand].parent.rotation_quaternion = Quaternion((1, 0, 0), 0.7)
    pb[hand].rotation_quaternion = Quaternion((0, 0, 1), 0.5)
    update()
    moved = (pb[hand].matrix.inverted() @ pb['weapon'].matrix).translation - rel.translation
    check(f'weapon follows {hand}', moved.length < 0.0005, f'{moved.length * 1000:.3f} mm')
    if 'root_motion' in pb:
        # the hold must not take the root's move a second time (the weapon flew off when root_motion was posed)
        rel = pb['root_motion'].matrix.inverted() @ pb['weapon'].matrix
        pb['root_motion'].matrix_basis = Matrix.Translation(Vector((0.5, -0.3, 0.2)) * SCALE) @ Matrix.Rotation(0.6, 4, 'Z')
        update()
        moved = ((pb['root_motion'].matrix.inverted() @ pb['weapon'].matrix).translation - rel.translation).length
        check('weapon moves with root_motion once', moved < 0.0005, f'{moved * 1000:.3f} mm')
        pb['root_motion'].matrix_basis = Matrix.Identity(4)
        update()
    opts = arm.get('parent_options', {}).get('weaponPivot', [])
    # (not when it rides the pelvis, Solomon's board: turning the pelvis' parent turns the chest too)
    if 'Chest' in opts and 'hand' in hand:
        # on the chest it stays put when the hand moves, and switching there doesn't move it
        was = pb['weapon'].matrix.copy()
        bpy.ops.dlrig.switch_parent(bone='weaponPivot', index=opts.index('Chest'))
        jump = (pb['weapon'].matrix.translation - was.translation).length
        pb[hand].parent.rotation_quaternion = Quaternion((1, 0, 0), 0.2)
        update()
        drift = (pb['weapon'].matrix.translation - was.translation).length
        check('weapon parent switch to chest', jump < 0.0005 and drift < 0.0005,
              f'jump {jump * 1000:.3f} mm, moved with the arm {drift * 1000:.3f} mm')
        arm['weaponPivot_parent'] = 0
    other = f'IK_hand_{"L" if hand.endswith("R") else "R"}'
    if 'Weapon' in arm.get('parent_options', {}).get(other, []):
        # the free hand's IK control can ride the weapon
        reset()
        bpy.ops.dlrig.reset_pose()
        bpy.ops.dlrig.switch_parent(bone=other, index=list(arm['parent_options'][other]).index('Weapon'))
        rel = pb['weapon'].matrix.inverted() @ pb[other].matrix
        pb[hand].parent.rotation_quaternion = Quaternion((1, 0, 0), 0.4)
        update()
        moved = ((pb['weapon'].matrix.inverted() @ pb[other].matrix).translation - rel.translation).length
        check(f'{other} rides the weapon', moved < 0.0005, f'{moved * 1000:.3f} mm')
        arm[other + '_parent'] = 0
    reset()
    if IDLE:
        bpy.ops.dlrig.game_anim(clip=IDLE, mode='NEW')
        check('game clip lets go of the weapon', arm['weapon_hold'] == 0.0, str(arm['weapon_hold']))
        arm.animation_data.action = None
    arm['weapon_hold'] = 1.0
    if ik in arm:
        arm[ik] = 1.0
    reset()

# mech legs: the foot control carries the ankle, the shin aims at the knee pole, the piston stays on the shin; game
# clips switch the controls off, and a clip pose copied with them on lands on the same pose
for leg in arm.get('mech_legs', []):
    reset()
    bpy.ops.dlrig.reset_pose()
    update()
    a0 = pb[f'ankle_{leg}'].head.copy()
    step = Vector((0.4, -0.3, 0.5)) * SCALE
    pb[f'IK_foot_{leg}'].location = pb[f'IK_foot_{leg}'].bone.matrix_local.inverted().to_3x3() @ step
    pb[f'pole_knee_{leg}'].location = (0.3 * SCALE, 0, 0)
    update()
    moved = (pb[f'ankle_{leg}'].head - a0 - step).length
    gap = (pb[f'piston_knee_position_{leg}'].head - pb[f'MCH-knee_{leg}'].head).length
    kn = pb[f'MCH-knee_{leg}'].head - pb[f'piston_hip_position_{leg}'].head
    hip_off = min(kn.normalized().angle(pb[f'piston_hip_position_{leg}'].matrix.col[i].xyz.normalized() * sg)
                  for i in range(3) for sg in (1, -1))
    check(f'mech foot {leg} carries the ankle, piston stays on the shin',
          moved < 1e-4 * SCALE and gap < 1e-4 * SCALE and math.degrees(hip_off) < 0.01,
          f'ankle {moved * 1000:.3f} mm, piston gap {gap * 1000:.3f} mm, aim {math.degrees(hip_off):.4f} deg')
    reset()
if arm.get('mech_legs'):
    MECH_SKIN = [b.name for b in pb if b.name.startswith(('reverse_ankle_', 'piston_', 'foot_', 'toe_', 'turret_'))]
    for clip in [c for c in (RUN, IDLE) if c]:
        reset()
        bpy.ops.dlrig.reset_pose()
        bpy.ops.dlrig.game_anim(clip=clip, mode='NEW')
        check(f'game clip {clip} switches the mech controls off', arm['mech_ik'] == 0.0, str(arm['mech_ik']))
        sc.frame_set(int(arm.animation_data.action.frame_range[0]))
        update()
        fk = {n: pb[n].matrix.copy() for n in MECH_SKIN}
        arm.animation_data.action = None
        reset()
        bpy.ops.dlrig.reset_pose()
        arm['mech_ik'] = 1.0
        if 'turret_aim' in arm:
            arm['turret_aim'] = 1.0
        bpy.ops.dlrig.game_anim(clip=clip, mode='POSE')
        update()
        worst, wb = 0.0, None
        for n, m in fk.items():
            d = (pb[n].matrix.translation - m.translation).length + \
                (pb[n].tail - (m @ Vector((0, pb[n].bone.length, 0)))).length
            if d > worst:
                worst, wb = d, n
        check(f'mech controls copy the clip pose ({clip})', worst < 0.005 * SCALE and arm['mech_ik'] == 1.0,
              f'worst {worst * 1000:.2f} mm at {wb}')
    reset()
    bpy.ops.dlrig.reset_pose()

# Idle Pose: with IK on, every limb ends where the idle's FK has it, the grip hand where the weapon hold has it
if 'idle_pose' in arm:
    reset()
    for p in IK_PROPS:
        arm[p] = 0.0
    bpy.ops.dlrig.idle_pose()
    update()
    fk = {names(*p[3:].rsplit('_', 1))[2]: None for p in IK_PROPS}
    fk = {n: pb[n].matrix.copy() for n in fk if n in pb}
    for p in IK_PROPS:
        arm[p] = 1.0
    bpy.ops.dlrig.idle_pose()
    update()
    grip = {h: Matrix([v[i:i + 4] for i in range(0, 16, 4)]) for h, v in arm.get('idle_grip', {}).items()}
    worst, wb = 0.0, None
    for p in IK_PROPS:
        n, ik = names(*p[3:].rsplit('_', 1))[2:4]
        if n not in fk:
            continue
        want = grip.get(n, fk[n]).translation
        d = (pb[n].matrix.translation - want).length
        if n in grip:
            # the hold can be out of the arm's reach (McGinnis' by 0.1 m, as at rest): then the control is on it
            bones = arm.data.bones
            at = pb[ik].matrix @ bones[ik].matrix_local.inverted() @ bones[n].matrix_local
            d = min(d, (at.translation - want).length)
        if d > worst:
            worst, wb = d, n
    check('idle pose puts the IK ends on the idle', worst < 0.005 * SCALE, f'worst {worst * 1000:.2f} mm at {wb}')
    reset()
    bpy.ops.dlrig.reset_pose()

# X-mirror and Paste Flipped copy a left bone's pose to the right one as (w, x, -y, -z); some skeletons are not
# symmetric in position, so only the resulting rotations are compared
FLIP_X = Matrix.Diagonal((-1, 1, 1))
for limb, s in limbs:
    if s != 'L' or (limb, 'R') not in limbs:
        continue
    reset()
    arm[f'ik_{limb}_L'] = arm[f'ik_{limb}_R'] = 0.0
    q = Quaternion(Vector((0.3, -0.5, 0.7)).normalized(), 0.8)
    for n in names(limb, 'L')[:3]:
        pb[n].rotation_quaternion = q
        pb[n[:-1] + 'R'].rotation_quaternion = (q.w, q.x, -q.y, -q.z)
    update()
    err = max((FLIP_X @ pb[n].matrix.to_3x3() @ FLIP_X).to_quaternion().rotation_difference(
        pb[n[:-1] + 'R'].matrix.to_quaternion()).angle for n in names(limb, 'L')[:3])
    check(f'x-mirror {limb}', err < math.radians(0.1), f'{math.degrees(err):.3f} deg')
reset()

# a held prop's chain stays on the prop when the prop is moved, and matches the game clips' chain
for name, rot in (('object_hand_L', 0.0), ('object_hand_L', 0.8)):
    if name not in pb or 'prop_chain' not in arm:
        break
    end = next(b.name for b in pb if b.name.startswith('ANC-'))
    reset()
    bpy.ops.dlrig.reset_pose()
    m = pb[name].matrix.copy()
    m.translation += Vector((0.05, -0.15, 0.1))
    pb[name].matrix = m
    pb[name].rotation_quaternion = Quaternion((0, 0, 1), rot) @ pb[name].rotation_quaternion
    update()
    gap = (pb[end[4:]].head - pb[end].head).length
    check(f'prop chain follows {name} (turn {rot})', gap < 0.001, f'{gap * 1000:.2f} mm')
if 'prop_chain' in arm and POSE:
    reset()
    bpy.ops.dlrig.game_anim(clip=POSE, mode='NEW')
    chain_bones = [b.name[4:] for b in pb if b.name.startswith('CHC-')]
    sc.frame_set(sc.frame_start)
    update()
    with_ik = {n: pb[n].head.copy() for n in chain_bones}
    arm['prop_chain'] = 0.0
    update()
    diff = max((pb[n].head - p).length for n, p in with_ik.items())
    arm['prop_chain'] = 1.0
    check(f'prop chain matches the clip ({POSE})', diff < 0.001, f'{diff * 1000:.2f} mm')

# IK hands and feet follow their controls with IK on (default)
for limb, s in limbs:
    up, lo, end, ctrl = names(limb, s)
    reset()
    m = pb[ctrl].matrix.copy()
    # a third of the way towards the shoulder/hip and a little forward: always within reach
    goal = m.translation.lerp(pb[up].head, 0.33) + Vector((0, -0.05, 0)) * arm.get('limb_scale', {}).get(
        limb, arm.get('rig_scale', 1.0))
    m.translation = goal
    pb[ctrl].matrix = m
    update()
    err = (pb[end].head - goal).length * 1000
    check(f'IK reach {ctrl}', err < 1, f'{err:.2f} mm')
    # the foot control lies flat, so the end keeps its rest angle to the control
    bones = arm.data.bones
    want = pb[ctrl].matrix @ bones[ctrl].matrix_local.inverted() @ bones[end].matrix_local
    rot = pb[end].matrix.to_quaternion().rotation_difference(want.to_quaternion()).angle
    check(f'IK rotation {ctrl}', math.degrees(rot) < 0.5, f'{math.degrees(rot):.3f} deg')

# FK <-> IK snapping keeps the pose
for limb, s in limbs:
    up, lo, end, ctrl = names(limb, s)
    reset()
    arm[f'ik_{limb}_{s}'] = 0.0
    pb[up].rotation_quaternion = Quaternion((1, 0.3, 0.2, 0.1)).normalized()
    pb[lo].rotation_quaternion = Quaternion((1, 0.0, 0.0, 0.5)).normalized()
    update()
    before = mats()
    bpy.ops.dlrig.snap(limb=limb, side=s, to_ik=True)
    update()
    after = mats()
    worst, wn = max(((before[n].translation - after[n].translation).length, n) for n in before if not n.startswith(HELPERS))
    if worst > 0.001:
        print('  worst bone', wn)
    check(f'snap FK->IK {limb}_{s}', worst < 0.001 and arm[f'ik_{limb}_{s}'] == 1.0, f'{worst * 1000:.2f} mm')
    m = pb[ctrl].matrix.copy()
    m.translation += Vector((0.05, -0.1, 0.1))
    pb[ctrl].matrix = m
    update()
    before = mats()
    bpy.ops.dlrig.snap(limb=limb, side=s, to_ik=False)
    update()
    after = mats()
    worst = max((before[n].translation - after[n].translation).length for n in before if not n.startswith(HELPERS))
    check(f'snap IK->FK {limb}_{s}', worst < 0.001 and arm[f'ik_{limb}_{s}'] == 0.0, f'{worst * 1000:.2f} mm')

# the foot rolls on its heel, ball, toe tip and edges: the pivot stays put while the ankle moves
FEET = [s for s in 'LR' if f'IK_heel_{s}' in pb]


def moved_point(bone, p, before):
    """Where a rest-pose point carried by bone has gone."""
    return pb[bone].matrix @ before[bone].inverted() @ p


def leg_slack(s):
    """How far the ankle can rise before the leg is straight, and how far it can come in before it folds shut."""
    up, lo, end, _ctrl = names('leg', s)
    bones = arm.data.bones
    a, b = (bones[lo].head_local - bones[up].head_local).length, (bones[end].head_local - bones[lo].head_local).length
    reach = (bones[end].head_local - bones[up].head_local).length
    return a + b - reach, reach - abs(a - b)


for s in FEET:
    brk = arm['foot_roll_break']
    rise = leg_slack(s)[0]
    for label, rot, pivot, bone in (('back onto the heel', (0.4, 0, 0), 'heel', f'ankle_{s}'),
                                    ('forward onto the ball', (-0.5 * brk, 0, 0), 'ball', f'ankle_{s}'),
                                    ('past the break onto the toe tip', (-brk - 0.15, 0, 0), 'tip', f'ball_{s}'),
                                    ('bank in', (0, 0.3 if s == 'L' else -0.3, 0), 'in', f'ankle_{s}'),
                                    ('bank out', (0, -0.3 if s == 'L' else 0.3, 0), 'out', f'ankle_{s}')):
        reset()
        before = mats()
        p = pb[f'MCH-foot_{pivot}_{s}'].head.copy()
        lifted = pb[f'ankle_{s}'].head.copy()
        # a near-straight leg (Puppeteer, Mushroom) can't follow a full roll: roll only as far as the IK reaches
        # (past the break that is a smaller break too, which foot_roll_break allows)
        for k in (1, 0.5, 0.25, 0.125, 0.0625):
            if pivot == 'tip':
                arm['foot_roll_break'] = brk * k
            pb[f'IK_heel_{s}'].rotation_euler = tuple(v * k for v in rot)
            update()
            if (pb[f'IKC-ankle_{s}'].head - pb[f'IKS-ankle_{s}'].head).length < 2e-4:
                break
        slide = (moved_point(bone, p, before) - p).length
        lift = (pb[f'ankle_{s}'].head - lifted).length
        arm['foot_roll_break'] = brk
        check(f'foot {s} rolls {label}', slide < 0.0005 and lift > min(0.005, 0.05 * rise),
              f'pivot slides {slide * 1000:.2f} mm, '
              f'ankle moves {lift * 1000:.0f} mm')
    # rolling onto the ball keeps the toes flat on the ground
    reset()
    before = mats()
    pb[f'IK_heel_{s}'].rotation_euler = (-0.5 * brk, 0, 0)
    update()
    turn = before[f'ball_{s}'].to_quaternion().rotation_difference(pb[f'ball_{s}'].matrix.to_quaternion()).angle
    check(f'foot {s} roll keeps the toes flat', math.degrees(turn) < 0.1, f'{math.degrees(turn):.3f} deg')
    reset()
    q = Quaternion((1, 0, 0), 0.5)
    pb[f'IK_toe_{s}'].rotation_quaternion = q
    update()
    got = (pb[f'IK_toe_{s}'].matrix.to_quaternion().rotation_difference(pb[f'ball_{s}'].matrix.to_quaternion())).angle
    check(f'IK toe {s} bends the toes', math.degrees(got) < 0.1, f'{math.degrees(got):.3f} deg')
    # the ankle control turns the foot, toes and all, about the ankle; the leg stays
    reset()
    before = mats()
    pb[f'IK_ankle_{s}'].rotation_quaternion = Quaternion((1, 0, 0), 0.4)
    update()

    def world_turn(n):
        return pb[n].matrix.to_quaternion() @ before[n].to_quaternion().inverted()
    def degrees(angle):  # q and -q are the same turn
        return math.degrees(min(angle, 2 * math.pi - angle))
    turn = degrees(world_turn(f'ankle_{s}').angle)
    toe = degrees(world_turn(f'ball_{s}').rotation_difference(world_turn(f'ankle_{s}')).angle)
    leg = max((before[n].translation - pb[n].matrix.translation).length for n in (f'leg_lower_{s}', f'ankle_{s}'))
    check(f'IK ankle {s} turns the foot alone', abs(turn - math.degrees(0.4)) < 0.1 and leg < 1e-4 and toe < 0.1,
          f'{turn:.2f} deg, toes off by {toe:.3f} deg, leg {leg * 1000:.3f} mm')
    # snapping keeps an FK toe bend and a rolled foot comes back to FK as it was
    reset()
    arm[f'ik_leg_{s}'] = 0.0
    pb[f'leg_upper_{s}'].rotation_quaternion = Quaternion((1, 0.2, 0.1, 0.1)).normalized()
    pb[f'ball_{s}'].rotation_quaternion = Quaternion((1, 0.3, 0, 0)).normalized()
    update()
    ball = pb[f'ball_{s}'].matrix.copy()
    bpy.ops.dlrig.snap(limb='leg', side=s, to_ik=True)
    update()
    err = ball.to_quaternion().rotation_difference(pb[f'ball_{s}'].matrix.to_quaternion()).angle
    check(f'snap FK->IK keeps the toe {s}', math.degrees(err) < 0.1, f'{math.degrees(err):.3f} deg')
    pb[f'IK_heel_{s}'].rotation_euler = (-0.6, 0.1, 0)
    pb[f'IK_ankle_{s}'].rotation_quaternion = Quaternion((0, 0, 1), 0.3)
    update()
    before = mats()
    bpy.ops.dlrig.snap(limb='leg', side=s, to_ik=False)
    update()
    worst = max((before[n].translation - pb[n].matrix.translation).length +
                before[n].to_quaternion().rotation_difference(pb[n].matrix.to_quaternion()).angle
                for n in (f'ankle_{s}', f'ball_{s}'))
    check(f'snap a rolled foot to FK {s}', worst < 0.001, f'{worst:.5f}')

# soft IK eases the limb straight, stretch reaches past its length, and both snap without a jump
for limb, s in limbs:
    up, lo, end, ctrl = names(limb, s)
    length = arm['limb_length'][end]
    root = pb[f'IKR-{end}'].head.copy()
    reset()
    out = (pb[end].head - root).normalized()
    m = pb[ctrl].matrix.copy()
    m.translation = root + out * length * 1.2 + (m.translation - pb[f'IKE-{end}'].head)
    pb[ctrl].matrix = m
    update()
    short = (pb[end].head - root).length
    arm[f'stretch_{limb}_{s}'] = 1.0
    update()
    gap = (pb[end].head - pb[f'IKE-{end}'].head).length
    check(f'stretch {limb}_{s} reaches the control', gap < 0.001 and short < length * 1.01,
          f'{gap * 1000:.2f} mm off, unstretched end at {short / length:.3f} of the length')
    check(f'stretch {limb}_{s} leaves the {end} unscaled', max(abs(x - 1) for x in pb[end].matrix.to_scale()) < 1e-3,
          str(tuple(round(x, 4) for x in pb[end].matrix.to_scale())))
    arm[f'stretch_{limb}_{s}'] = 0.0
    arm[f'soft_{limb}_{s}'] = 0.2
    m.translation = root + out * length * 0.97 + (m.translation - pb[f'IKE-{end}'].head)
    pb[ctrl].matrix = m
    update()
    lag = (pb[f'IKE-{end}'].head - pb[end].head).length
    check(f'soft IK {limb}_{s} eases off before straight', lag > 0.002, f'end {lag * 1000:.1f} mm short')
    reset()
    arm[f'soft_{limb}_{s}'] = 0.2
    arm[f'stretch_{limb}_{s}'] = 0.5
    arm[f'ik_{limb}_{s}'] = 0.0
    pb[up].rotation_quaternion = Quaternion((1, 0.1, 0.05, 0.0)).normalized()
    update()
    before = pb[end].head.copy()
    bpy.ops.dlrig.snap(limb=limb, side=s, to_ik=True)
    update()
    moved = (pb[end].head - before).length
    check(f'snap FK->IK with soft and stretch {limb}_{s}', moved < 0.001, f'{moved * 1000:.2f} mm')
    arm[f'soft_{limb}_{s}'] = arm[f'stretch_{limb}_{s}'] = 0.0

# parent switching keeps the control where it is, then it follows its new parent
for bone, opts in arm.get('parent_options', {}).items():
    reset()
    before = pb[bone].matrix.copy()
    last = len(opts) - 1
    bpy.ops.dlrig.switch_parent(bone=bone, index=last)
    update()
    jump = (pb[bone].matrix.translation - before.translation).length
    mch = 'MCH-weapon_space' if bone == 'weaponPivot' else 'MCH-parent_' + bone
    target = pb[mch].constraints['Parent'].targets[last].subtarget
    if target.startswith('hand_'):
        # a hand on IK would ignore the nudge (the patrons' core can ride either hand)
        for p in IK_PROPS:
            arm[p] = 0.0
    pb[target].location.z += 0.05 if target not in ('torso',) else 0.0
    if target == 'torso':
        pb[target].location.y += 0.05
    pb[target].rotation_quaternion = Quaternion((0, 0, 1), 0.3) @ pb[target].rotation_quaternion
    update()
    follows = (pb[bone].matrix.translation - before.translation).length
    check(f'{bone} switches to {opts[last]}', jump < 1e-4 and follows > 0.01 and arm[bone + '_parent'] == last,
          f'jump {jump * 1000:.3f} mm, follows {follows * 1000:.0f} mm')
    arm[bone + '_parent'] = 0

# with its follow switch off the head (or FK upper arm) keeps its angle when the spine turns, and switching keeps it
for prop, bone in arm.get('isolate', {}).items():
    reset()
    for p in IK_PROPS:
        arm[p] = 0.0
    pb[bone].rotation_quaternion = Quaternion((1, 0.1, 0.2, 0)).normalized()
    update()
    before = pb[bone].matrix.copy()
    bpy.ops.dlrig.switch_follow(prop=prop)
    update()
    jump = before.to_quaternion().rotation_difference(pb[bone].matrix.to_quaternion()).angle
    # the Walker has neither: its arms hang off up_body_0; a creature's head can hang off a body bone right under
    # the root, which the isolation hangs off too (turning that turns everything)
    body = pb[f'MCH-{bone}_iso'].parent.name
    spine = next(n for n in ('spine_1', 'pelvis', pb[bone].parent.parent.name, pb[bone].parent.name)
                 if n in pb and n != body)
    pb[spine].rotation_quaternion = Quaternion((1, 0, 0), 0.4) @ pb[spine].rotation_quaternion
    update()
    turn = before.to_quaternion().rotation_difference(pb[bone].matrix.to_quaternion()).angle
    check(f'{bone} keeps its angle', arm[prop] == 0.0 and math.degrees(jump) < 0.05 and math.degrees(turn) < 0.05,
          f'switch {math.degrees(jump):.3f} deg, spine turn {math.degrees(turn):.3f} deg')
    arm[prop] = 1.0
reset()

# torso carries the body but not the IK feet, hips swing the pelvis alone, chest bends the spine
if 'torso' in pb:
    reset()
    before = mats()
    # short or near-straight legs (Mushroom) can't follow 10 cm
    drop = min([0.1] + [0.5 * min(leg_slack(s)) for s in 'LR' if ('leg', s) in limbs])
    pb['torso'].location = (0, 0, -drop)
    update()
    feet = [names('leg', s)[2] for s in 'LR' if ('leg', s) in limbs]
    lowered = (pb['head'].head - before['head'].translation).length if 'head' in pb else drop
    stay = max([(pb[n].head - before[n].translation).length for n in feet] or [0])
    check('torso moves the body, not the IK feet', abs(lowered - drop) < 0.002 and stay < 0.001,
          f'head {lowered * 1000:.1f} mm, feet {stay * 1000:.2f} mm')
    reset()
    before = mats()
    pb['hips'].rotation_quaternion = Quaternion((0, 1, 0), 0.3)
    update()
    pelvis = before['pelvis'].to_quaternion().rotation_difference(pb['pelvis'].matrix.to_quaternion()).angle
    pelvis = min(pelvis, 2 * math.pi - pelvis)
    spine = max((before['spine_0'].to_3x3() - pb['spine_0'].matrix.to_3x3()).col[i].length for i in range(3)) + \
        (before['spine_0'].translation - pb['spine_0'].matrix.translation).length
    check('hips swing the pelvis alone', abs(math.degrees(pelvis) - math.degrees(0.3)) < 0.1 and spine < 1e-4,
          f'pelvis {math.degrees(pelvis):.2f} deg, spine_0 moved {spine:.6f}')
if 'chest' in pb and 'spine_3' in pb and any(c.name == 'Chest' for c in pb['spine_3'].constraints):
    reset()
    before = mats()
    q = Quaternion((1, 0, 0), 0.4)
    pb['chest'].rotation_quaternion = q
    update()
    rest_c = arm.data.bones['chest'].matrix_local.to_quaternion()
    world = rest_c @ q @ rest_c.inverted()
    got = pb['spine_3'].matrix.to_quaternion() @ before['spine_3'].to_quaternion().inverted()
    err = got.rotation_difference(world).angle
    err = min(err, 2 * math.pi - err)
    still = (before['spine_0'].translation - pb['spine_0'].matrix.translation).length
    check('chest bends the spine by its own turn', math.degrees(err) < 0.5 and still < 1e-5,
          f'{math.degrees(err):.3f} deg off')

# snapping to the mode a limb is already in leaves the pose alone
for limb, s in limbs:
    up, lo, end, ctrl = names(limb, s)
    reset()
    m = pb[ctrl].matrix.copy()
    m.translation = m.translation.lerp(pb[up].head, 0.33)
    pb[ctrl].matrix = m
    update()
    before = pb[end].head.copy()
    r = bpy.ops.dlrig.snap(limb=limb, side=s, to_ik=True)
    update()
    moved = (pb[end].head - before).length
    check(f'snap to IK while in IK {limb}_{s}', r == {'CANCELLED'} and moved < 1e-5, f'{moved * 1000:.2f} mm')

# IK tweaks rotate the limb bones on top of IK, the lower bone follows the upper's tweak
for limb, s in limbs:
    up, lo, end, _ = names(limb, s)
    reset()
    before = mats()
    q = Quaternion((0, 0, 1), math.radians(25))
    pb[f'IK_tweak_{lo}'].rotation_quaternion = q
    update()
    turn = (before[lo].to_quaternion().inverted() @ pb[lo].matrix.to_quaternion()).angle
    turn = math.degrees(min(turn, 2 * math.pi - turn))
    still = (pb[up].matrix.translation - before[up].translation).length + \
        pb[up].matrix.to_quaternion().rotation_difference(before[up].to_quaternion()).angle
    check(f'tweak lower {lo}', abs(turn - 25) < 0.1 and still < 1e-5, f'{turn:.2f} deg')
    reset()
    pb[f'IK_tweak_{up}'].rotation_quaternion = q
    update()
    rel_b = before[up].inverted() @ before[lo]
    rel_a = pb[up].matrix.inverted() @ pb[lo].matrix
    moved = (pb[end].head - before[end].translation).length
    keep = max(abs(x - y) for ra, rb in zip(rel_a, rel_b) for x, y in zip(ra, rb))
    check(f'tweak upper {up} carries {lo}', keep < 1e-4 and moved > 0.02, f'{moved * 1000:.0f} mm')
    tweaked = mats()
    bpy.ops.dlrig.snap(limb=limb, side=s, to_ik=False)
    update()
    worst = max((tweaked[n].translation - pb[n].matrix.translation).length for n in (up, lo, end))
    ok = worst < 0.001 and pb[f'IK_tweak_{up}'].rotation_quaternion.angle < 1e-6
    check(f'snap IK->FK keeps tweak {limb}_{s}', ok, f'{worst * 1000:.2f} mm')

# twist weights fitted to baked clips reproduce them (the game's own TiltTwist weights are taken as they are)
tw = list(arm.get('twist_fitted', []))
lib = bpy.path.abspath(arm.get('anim_library', ''))
for name in [c for c in (RUN, POSE) if c] if tw else []:
    reset()
    with bpy.data.libraries.load(lib) as (src, dst):
        dst.actions = [name]
    clip = dst.actions[0]
    for p in IK_PROPS:
        arm[p] = 0.0
    arm.animation_data_create()
    arm.animation_data.action = clip
    arm.animation_data.action_slot = clip.slots[0]
    cb = clip.layers[0].strips[0].channelbags[0]
    # bones the clip keys at rest aren't baked (rig.py baked_twists)
    rest_keyed = {}
    for fc in cb.fcurves:
        if '_TWIST' in fc.data_path and fc.data_path.endswith('rotation_quaternion'):
            b = fc.data_path.split('"')[1]
            want = 1.0 if fc.array_index == 0 else 0.0
            rest_keyed[b] = rest_keyed.get(b, True) and all(abs(k.co[1] - want) < 1e-5 for k in fc.keyframe_points)
    keyed = {fc.data_path.split('"')[1] for fc in cb.fcurves if '_TWIST' in fc.data_path} - {
        b for b, r in rest_keyed.items() if r}
    worst, wb = 0, None
    for f in (0, 4, 9, 20):
        sc.frame_set(f)
        for b in tw:
            pb[b].constraints['Twist'].mute = True
        update()
        game = {b: pb[b].matrix.copy() for b in tw}
        saved = []
        for fc in list(cb.fcurves):
            if '_TWIST' in fc.data_path:
                fc.mute = True
                saved.append(fc)
        for b in tw:
            pb[b].constraints['Twist'].mute = False
            pb[b].rotation_quaternion = (1, 0, 0, 0)
            pb[b].location = (0, 0, 0)
        update()
        for b in [b for b in tw if b in keyed]:
            d = game[b].to_quaternion().rotation_difference(pb[b].matrix.to_quaternion()).angle
            d = math.degrees(min(d, 2 * math.pi - d))
            if d > worst:
                worst, wb = d, (b, f)
        for fc in saved:
            fc.mute = False
    check(f'twist matches game ({clip.name})', worst < 10, f'worst {worst:.2f} deg at {wb}')

# game animation loader
if RUN:
    reset()
    bpy.ops.dlrig.game_anim(clip=RUN, mode='NEW')
    act = arm.animation_data.action
    check('game anim loads', act and act.name.startswith(RUN[5:]),
          f'{act.name if act else None}, range {sc.frame_start}-{sc.frame_end}')

# vertex cloth follows the body when posed by hand (its bones are loose in the game's skeleton)
phys = json.loads(bpy.data.texts['dlrig_physics.json'].as_string())
cloth = [nd['name'] for nd in phys.get('cloth', {}).get('nodes', []) if nd['free'] and nd['name'] in pb]
if cloth:
    reset()
    before = {b: pb[b].head.copy() for b in cloth}
    # FK, since with the feet held by IK the legs (Grey Talon's cloth follows them) only partly follow the hips
    for p in IK_PROPS:
        arm[p] = 0.0
    update()
    before = {b: pb[b].head.copy() for b in cloth}
    body = 'pelvis' if 'pelvis' in pb else max(
        (b for b in arm.data.bones if b.use_deform and b.parent and b.parent.parent is None),
        key=lambda b: len(b.children_recursive)).name
    pb[body].location.z += 0.1
    update()
    moved = min((pb[b].head - before[b]).length for b in cloth)
    pb[body].location.z -= 0.1
    for p in IK_PROPS:
        arm[p] = 1.0
    update()
    check('vertex cloth follows the body', moved > 0.02, f'{len(cloth)} nodes, least {moved * 1000:.0f} mm')
    if RUN:
        bpy.ops.dlrig.game_anim(clip=RUN, mode='NEW')

# physics bake on the run
if RUN and (phys['chains'] or cloth):
    t0 = time.time()
    sc.dlrig_phys_loop = True
    r = bpy.ops.dlrig.bake_physics()
    dt = time.time() - t0
    cb = arm.animation_data.action.layers[0].strips[0].channelbags[0]
    n_phys = len([f for f in cb.fcurves if 'PHYS-' in f.data_path])
    check('physics bake', r == {'FINISHED'} and n_phys > 0, f'{n_phys} curves, {dt:.1f}s for {sc.frame_end - sc.frame_start + 1} frames')
    bad = [f.data_path for f in cb.fcurves if 'PHYS-' in f.data_path and any(math.isnan(k.co[1]) for k in f.keyframe_points)]
    check('physics no NaN', not bad, str(bad[:3]))
    sc.frame_set(sc.frame_start + 8)
    update()
    tips = [c['joints'][-1]['bone'] for c in phys['chains']] + cloth
    p1 = {b: pb[b].head.copy() for b in tips}
    for b in pb:
        for c in b.constraints:
            if c.name == 'Physics':
                c.mute = True
    update()
    moved = max((pb[b].head - p1[b]).length for b in tips)
    moved_cloth = max([(pb[b].head - p1[b]).length for b in cloth] or [0])
    for b in pb:
        for c in b.constraints:
            if c.name == 'Physics':
                c.mute = False
    update()
    check('physics moves cloth', moved > 0.001, f'{moved * 1000:.1f} mm')
    if cloth:
        check('physics moves the vertex cloth', 0.005 < moved_cloth < 1.0, f'{moved_cloth * 1000:.1f} mm')

# copy pose from a game clip with IK on
# a form without a plain body (Calico's cat) checks its own limbs' ends
ends = [n for n in ('hand_L', 'hand_R', 'ankle_L', 'ankle_R', 'head', 'pelvis') if n in pb] or \
    [names(limb, s)[2] for limb, s in limbs]
if POSE and ends:
    reset()
    bpy.ops.dlrig.game_anim(clip=POSE, mode='POSE')
    update()
    with bpy.data.libraries.load(lib) as (src, dst):
        dst.actions = [POSE]
    ref = dst.actions[0]
    ik_pose = {n: pb[n].head.copy() for n in ends}
    reset()
    for p in IK_PROPS:
        arm[p] = 0.0
    arm.animation_data.action = ref
    arm.animation_data.action_slot = ref.slots[0]
    sc.frame_set(int(ref.frame_range[0]))
    update()
    worst = max((pb[n].head - p).length for n, p in ik_pose.items())
    check('copy pose (IK on) matches clip', worst < 0.002, f'{worst * 1000:.2f} mm')

# convert a game clip to IK: feet and hands stay where the FK clip had them
if RUN and limbs:
    reset()
    bpy.ops.dlrig.game_anim(clip=RUN, mode='NEW')
    watch = [names(limb, s)[2] for limb, s in limbs] + [names(limb, s)[1] for limb, s in limbs]
    uppers = [names(limb, s)[0] for limb, s in limbs]
    fk, fk_rot = {}, {}
    for f in (0, 5, 10):
        sc.frame_set(sc.frame_start + f)
        update()
        fk[f] = {n: pb[n].head.copy() for n in watch}
        fk_rot[f] = {n: pb[n].matrix.to_quaternion() for n in uppers}
    bpy.ops.dlrig.bake_ik(limbs='ALL')
    worst = turn = 0
    for f in (0, 5, 10):
        sc.frame_set(sc.frame_start + f)
        update()
        worst = max(worst, max((pb[n].head - p).length for n, p in fk[f].items()))
        turn = max(turn, max(q.rotation_difference(pb[n].matrix.to_quaternion()).angle for n, q in fk_rot[f].items()))
    check('convert to IK keeps the clip', worst < 0.003 and math.degrees(turn) < 0.1 and arm[IK_PROPS[0]] == 1.0,
          f'{worst * 1000:.2f} mm, upper bones {math.degrees(turn):.3f} deg')

# and back to FK: the FK bones are keyed where the IK had them
if RUN and limbs:
    bpy.ops.dlrig.bake_fk(limbs='ALL')
    worst = 0
    for f in (0, 5, 10):
        sc.frame_set(sc.frame_start + f)
        update()
        worst = max(worst, max((pb[n].head - p).length for n, p in fk[f].items()))
    check('convert back to FK keeps the clip', worst < 0.003 and arm[IK_PROPS[0]] == 0.0, f'{worst * 1000:.2f} mm')

# insert a clip into an existing action
if IDLE and JUMP:
    reset()
    bpy.ops.dlrig.game_anim(clip=IDLE, mode='NEW')
    idle_end = sc.frame_end
    probe = [0, idle_end // 3, 2 * idle_end // 3]

    def body_pose():
        out = {}
        for f in probe:
            sc.frame_set(f)
            out[f] = {b.name: b.matrix.translation.copy() for b in pb if not b.name.startswith('PHYS-')}
        return out
    idle_pose = body_pose()
    sc.frame_set(idle_end + 10)
    bpy.ops.dlrig.game_anim(clip=JUMP, mode='INSERT')
    check('insert clip', sc.frame_end > idle_end, f'range now {sc.frame_start}-{sc.frame_end}')
    after = body_pose()
    drift = max((after[f][n] - v).length for f in probe for n, v in idle_pose[f].items())
    check('insert leaves the clip before it alone', drift < 1e-4 * SCALE, f'{drift * 1000:.2f} mm')

# bake time on a long clip
if IDLE and phys['chains']:
    reset()
    bpy.ops.dlrig.game_anim(clip=IDLE, mode='NEW')
    t0 = time.time()
    bpy.ops.dlrig.bake_physics()
    check('physics bake speed', time.time() - t0 < 20, f'{time.time() - t0:.1f}s for {sc.frame_end - sc.frame_start + 1} frames')

# idle layer on a static pose
if IDLE:
    reset()
    hand_poses = ns['HAND_POSES']
    if hand_poses['Fist']:
        bpy.ops.dlrig.hand(name='Fist', side='B')
    r = bpy.ops.dlrig.idle_layer()
    # creatures without a head or pelvis: the game bone under the root that carries the most of the body
    top = next((n for n in ('head', 'pelvis', 'up_body_0') if n in pb), None) or next(
        (b.name for b in pb if b.name.endswith('_pelvis')), None) or max(
        (b for b in arm.data.bones if b.use_deform and b.parent and b.parent.parent is None),
        key=lambda b: len(b.children_recursive)).name
    heads = []
    for f in (1, 30, 60, 90):
        sc.frame_set(f)
        heads.append(pb[top].head.copy())
    sway = max((h - heads[0]).length for h in heads)
    check('idle layer applies', r == {'FINISHED'} and sway < 0.3 * SCALE, f'{top} sways {sway * 1000:.1f} mm')
    if hand_poses['Fist']:
        side = next(iter(hand_poses['Fist']))
        fist = pb[next(b for b in hand_poses['Fist'][side] if 'finger_index_1_' in b)].rotation_quaternion.copy()
        check('idle layer keeps the pose', abs(fist.w - 1) > 0.01, str(tuple(round(x, 3) for x in fist)))
# face: every ARKit key moves the head by a sane amount, and the controls drive the keys
if 'FACE' in pb:
    reset()
    # props riding the lips (Venator's cigar) carry the same keys, so take the face mesh the rig names
    head = bpy.data.objects.get(arm.get('face_mesh', '')) or next(
        o for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys and 'jawOpen' in o.data.shape_keys.key_blocks)
    kbs = head.data.shape_keys.key_blocks
    base = np.array([v.co for v in kbs[0].data])
    fs = arm.get('face_scale', 1.0)
    morphs = arm.get('face_morphs', False)
    # game-morph faces keep the game's own morphs next to the ARKit keys built from them
    sliders = set(pb['FACE'].keys())
    # a key's size is its largest move on any mesh (face-bone keys also move the eyes, teeth and tongue)
    sizes = {}
    for o in bpy.data.objects:
        if o.type != 'MESH' or not o.data.shape_keys:
            continue
        ob_kbs = o.data.shape_keys.key_blocks
        ob_base = np.array([v.co for v in ob_kbs[0].data])
        for kb in ob_kbs[1:]:
            if o != head and kb.name not in kbs:
                continue
            if morphs and kb.name not in sliders and kb.name[:-4] not in sliders:
                continue
            m = np.linalg.norm(np.array([v.co for v in kb.data]) - ob_base, axis=1).max() * 1000
            sizes[kb.name] = max(sizes.get(kb.name, 0), m)
    # in-betweens only add what the straight blend misses, so they can be small; the game's jaws open wide
    top = 250 * fs if morphs else 50 * fs
    # the tongue slides out its own length, more than any skin moves; a long beard (Kelvin's) swings far on jawOpen
    reach = {'tongueOut': 2.0, 'jawOpen': 1.5}
    odd = {k: round(v, 1) for k, v in sizes.items()
           if not (0.05 if k.endswith('_mid') else 0.5) < v < reach.get(k.split('_')[0], 1.0) * top}
    check(f'face keys move 0.5-{top:.0f} mm', not odd, f'{len(sizes)} keys {odd}')
    lr = {k: (sizes[k], sizes[k.replace('Left', 'Right')]) for k in sizes if 'Left' in k}
    lop = {k: tuple(round(x, 1) for x in v) for k, v in lr.items() if abs(v[0] - v[1]) > 0.35 * max(v)}
    check('face keys left/right alike', not lop, str(lop))
    rest = verts(head)
    pb['CTRL_jaw'].location.y = -0.025 * fs
    update()
    jaw = np.linalg.norm(verts(head) - rest, axis=1).max() * 1000
    check('jaw control opens the mouth', kbs['jawOpen'].value > 0.99 and jaw > 10, f'jawOpen {kbs["jawOpen"].value:.2f}, {jaw:.1f} mm')
    reset()
    pb['FACE']['eyeBlinkLeft'] = 1.0
    update()
    blink = np.linalg.norm(verts(head) - rest, axis=1).max() * 1000
    check('face slider drives its key', kbs['eyeBlinkLeft'].value > 0.99 and blink > 3, f'{blink:.1f} mm')
    reset()
    mids = [kb.name for kb in kbs if kb.name.endswith('_mid') and kb.name[:-4] in sliders]
    if mids:
        # an in-between corrective is full at its key's 0.5 and gone at 0 and 1
        bad = {}
        for m in mids:
            got = []
            for x in (0.0, 0.5, 1.0):
                pb['FACE'][m[:-4]] = x
                update()
                got.append(round(kbs[m].value, 3))
            pb['FACE'][m[:-4]] = 0.0
            if got != [0.0, 1.0, 0.0]:
                bad[m] = got
        update()
        check('in-betweens peak at 0.5', not bad, f'{len(mids)} {bad}')
    combos = [kb.name for kb in kbs if kb.name.count('_') == 1 and all(k in sliders for k in kb.name.split('_'))]
    if combos:
        # a combination corrective is full only with both its keys full
        bad = {}
        for c in combos:
            a, b = c.split('_')
            got = []
            for x, y in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                pb['FACE'][a], pb['FACE'][b] = x, y
                update()
                got.append(round(kbs[c].value, 3))
            pb['FACE'][a] = pb['FACE'][b] = 0.0
            if got != [0.0, 0.0, 1.0]:
                bad[c] = got
        update()
        check('combination keys need both keys', not bad, f'{len(combos)} {bad}')
    if 'CTRL_eye_L' in pb:
        pb['CTRL_eye_L'].location.y = 0.15
        pb['CTRL_eye_L'].scale = (1.5, 1.5, 1.5)
        update()
        iris = kbs['irisLargeLeft'].value if 'irisLargeLeft' in kbs else 1.0
        ok = kbs['eyeLookUpLeft'].value > 0.99 and kbs['eyeLookUpRight'].value < 0.01 and iris > 0.99
        check('eye control looks and sizes one iris', ok,
              f'look {kbs["eyeLookUpLeft"].value:.2f}/{kbs["eyeLookUpRight"].value:.2f} iris {iris:.2f}')
        reset()

# bodygroups: every group switches meshes (two choices can show the same: Violet's reload and lift both hold the jar),
# and going back restores the default
if arm.get('body_groups'):
    def shown():
        return frozenset(o.name for o in bpy.data.objects if o.type == 'MESH' and not o.hide_viewport
                         and not o.name.startswith('WGT-'))
    update()
    default = shown()
    same = {}
    for g, choices in arm['body_groups'].items():
        seen = {}
        for i in range(len(choices)):
            arm[f'bodygroup_{g}'] = i
            update()
            seen.setdefault(shown(), []).append(choices[i])
        arm[f'bodygroup_{g}'] = arm.get('bodygroup_defaults', {}).get(g, 0)
        if len(seen) < 2:
            same[g] = list(choices)
    update()
    check('bodygroups switch meshes', not same and shown() == default,
          f'{len(arm["body_groups"])} groups, {len(default)} meshes shown, no effect {same}')

# pose sliders: each moves its bones at 1 and none at 0
for sname in arm.get('sliders', []):
    key = 'slider_' + ''.join(c if c.isalnum() else '_' for c in sname.lower()).strip('_')
    bones = [b.name for b in pb if any(c.type == 'ACTION' and c.name == sname for c in b.constraints)]
    reset()
    rest = {b: pb[b].matrix.copy() for b in bones}
    arm[key] = 1.0
    update()
    moved = max(((pb[b].matrix.translation - rest[b].translation).length +
                 (pb[b].matrix.to_quaternion().rotation_difference(rest[b].to_quaternion()).angle * 0.1)
                 for b in bones), default=0)
    arm[key] = 0.0
    update()
    back = max(((pb[b].matrix.translation - rest[b].translation).length for b in bones), default=0)
    check(f'slider {sname} poses its bones', bones and moved > 0.005 and back < 1e-5,
          f'{len(bones)} bones, moved {moved * 1000:.1f}, back {back * 1000:.3f} mm')

# rigid parts (mechparts.py): each turns its own pieces of the mesh and nothing else
if arm.get('mech_parts'):
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_viewport and not o.name.startswith('WGT-')]
    reset()
    base = [verts(o) for o in meshes]
    bad = {}
    for n in arm['mech_parts']:
        pb[n].rotation_quaternion = Quaternion((1, 0, 0), math.radians(20))
        update()
        moved = sum(int((np.linalg.norm(verts(o) - v, axis=1) > 1e-4).sum()) for o, v in zip(meshes, base))
        pb[n].rotation_quaternion = (1, 0, 0, 0)
        update()
        if moved < 20:
            bad[n] = moved
    check('mech parts move their pieces', not bad, f'{len(arm["mech_parts"])} parts, idle {bad}')

# extra models: hidden at first, shown they follow their control
for key, name in arm.get('extra_models', {}).items():
    reset()
    obs = [o for o in bpy.data.objects if o.get('dlrig_extra') == key]
    hidden = all(o.hide_viewport for o in obs)
    arm[f'show_{key}'] = 1
    update()
    before = [verts(o) for o in obs]
    pb[f'{key}__root'].location = (0, 0, 0.2)
    update()
    moved = min((np.linalg.norm(verts(o) - v, axis=1).min() for o, v in zip(obs, before)), default=0)
    shown = all(not o.hide_viewport for o in obs)
    arm[f'show_{key}'] = 0
    reset()
    check(f'extra model {name} shows and follows its control', obs and hidden and shown and moved > 0.1,
          f'{len(obs)} meshes, hidden at first {hidden}, moved {moved * 1000:.0f} mm')

# a model left at the root stays upright while one of the hero's clips plays (they key root_motion on its side)
placed = [k for k in arm.get('extra_models', {}) if arm.get(f'{k}__root_parent', 0) == 0
          and arm.get('parent_options', {}).get(f'{k}__root', ['Root'])[0] == 'Root']
if placed and RUN:
    reset()
    key = placed[0]
    arm[f'show_{key}'] = 1
    update()
    up = pb[f'{key}__root'].matrix.col[1].xyz.normalized()
    bpy.ops.dlrig.game_anim(clip=RUN, mode='NEW')
    sc.frame_set(sc.frame_start + 5)
    update()
    tilt = math.degrees(up.angle(pb[f'{key}__root'].matrix.col[1].xyz.normalized()))
    arm.animation_data.action = None
    arm[f'show_{key}'] = 0
    reset()
    check(f'extra model {arm["extra_models"][key]} stays upright in a clip', tilt < 1, f'{tilt:.1f} deg')

# parts toggles: Hide hides the part's meshes (or collapses its bones' pieces of the body), Show brings them back
for key, label in arm.get('part_toggles', {}).items():
    reset()
    bones = arm.get('part_bones', {}).get(key)
    prop = f'["show_part_{key}"]'
    obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.animation_data and any(
        v.targets[0].data_path == prop for fc in o.animation_data.drivers for v in fc.driver.variables)]
    body = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() == arm and not o.hide_viewport
            and not o.name.startswith('WGT-')]
    seen = [(tuple(o.hide_viewport for o in obs), [])]
    for show in (False, True, False):
        bpy.ops.dlrig.show_part(key=key, show=show)
        update()
        seen.append((tuple(o.hide_viewport for o in obs), [verts(o) for o in body] if bones else []))
    if bones:
        moved = sum(int((np.linalg.norm(a - b, axis=1) > 1e-4).sum()) for a, b in zip(seen[1][1], seen[2][1]))
        back = sum(int((np.linalg.norm(a - b, axis=1) > 1e-6).sum()) for a, b in zip(seen[1][1], seen[3][1]))
        ok, detail = moved > 20 and not back, f'{len(bones)} bones, {moved} verts shown, {back} off after hiding'
    else:
        # Show brings back what the bodygroups show (Yamato's sheathed swords stay hidden while one is in hand)
        ok = obs and all(seen[1][0]) and seen[2][0] == seen[0][0] and not all(seen[0][0]) and all(seen[3][0])
        detail = f'{len(obs)} meshes'
    if not bones:
        arm[f'show_part_{key}'] = 1
    reset()
    check(f'part {label} hides and shows', ok, detail)

# stages: each shows its own meshes only, and its controls
for key, i in arm.get('stage_models', {}).items():
    reset()
    own = [o for o in bpy.data.objects if o.get('dlrig_extra') == key]
    body = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() == arm and not o.get('dlrig_extra')
            and not o.name.startswith('WGT-') and not o.hide_viewport]
    at_first = all(o.hide_viewport for o in own) and all(not o.hide_viewport for o in body)
    arm['stage'] = i
    update()
    swapped = all(not o.hide_viewport for o in own) and all(o.hide_viewport for o in body)
    ctrl = not pb[f'{key}__root'].hide
    arm['stage'] = 0
    update()
    back = all(o.hide_viewport for o in own) and all(not o.hide_viewport for o in body)
    stage = arm['stages'][i]
    check(f'stage {stage} swaps the meshes', own and body and at_first and swapped and ctrl and back,
          f'{len(own)} own, {len(body)} body meshes; first {at_first}, swapped {swapped}, control {ctrl}, back {back}')

# extras that belong to a stage (the patrons' effigies) show with it only
for key, i in arm.get('stage_extras', {}).items():
    reset()
    own = [o for o in bpy.data.objects if o.get('dlrig_extra') == key]
    seen = []
    for s in range(len(arm['stages'])):
        arm['stage'] = s
        update()
        seen.append(all(not o.hide_viewport for o in own) if s == i else all(o.hide_viewport for o in own))
    arm['stage'] = 0
    update()
    check(f'{key} shows with stage {arm["stages"][i]} only', own and all(seen), f'{len(own)} meshes, {seen}')

# a stage's size (stage_scale) scales the body about the root, not the extras
if 'MCH-stage_scale' in pb and arm.get('stages'):
    reset()
    root = arm.matrix_world @ pb['MCH-stage_scale'].head
    top = max((b for b in arm.data.bones if b.use_deform and not b.name.startswith(tuple(f'{k}__' for k in
               arm.get('stage_extras', {})) + tuple(f'{k}__' for k in arm.get('stage_models', {})))),
              key=lambda b: b.head_local.z).name
    extras = [f'{k}__root' for k in list(arm.get('stage_extras', {})) + list(arm.get('stage_models', {}))
              if f'{k}__root' in pb]
    sizes, kept = [], True
    arm['game_size'] = 1
    for s in range(len(arm['stages'])):
        arm['stage'] = s
        update()
        sizes.append(round(((arm.matrix_world @ pb[top].head) - root).length, 3))
        if s == 0:
            first = [(arm.matrix_world @ pb[e].head).copy() for e in extras]
        else:
            kept &= all(((arm.matrix_world @ pb[e].head) - p).length < 1e-4 for e, p in zip(extras, first))
    arm['stage'] = 0
    arm['game_size'] = 0
    update()
    check('stage scale sizes the body only', len(set(sizes)) > 1 and kept, f'{top} {sizes}, extras kept {kept}')

# the bone face (facerig.py): the skin is where it was at rest, every face bone moves it, and the tweak controls ride
# the skin through the shape keys
if arm.get('face_bones'):
    # the idle layer test above leaves its NLA sway on
    nla = arm.animation_data.use_nla if arm.animation_data else None
    if arm.animation_data:
        arm.animation_data.use_nla = False
    reset()
    fb_ = arm['face_bones'].to_dict()
    head = bpy.data.objects[arm['face_mesh']]
    kbs = head.data.shape_keys.key_blocks
    base = np.array([v.co for v in kbs[0].data])
    rest = verts(head)
    off = np.abs(rest - base).max() * 1000
    check('face bones keep the rest skin', off < 0.05, f'{off:.3f} mm')
    fs = arm.get('face_scale', 1.0)
    weak = {}
    for n, info in fb_.items():
        b = pb[n]
        if info['kind'] == 'chain':
            b.rotation_mode = 'XYZ'
            b.rotation_euler = (0.3, 0, 0)
        else:
            b.location = (0, 0.01 * fs, 0)
        update()
        moved = np.linalg.norm(verts(head) - rest, axis=1).max() * 1000
        b.rotation_euler = (0, 0, 0)
        b.location = (0, 0, 0)
        if moved < 2 * fs:
            weak[n] = round(moved, 2)
    update()
    check('every face bone moves the skin', not weak, f'{len(fb_)} bones {weak}')
    for k in ('jawOpen', 'eyeBlinkLeft', 'mouthSmileLeft', 'browInnerUp', 'noseSneerRight', 'cheekPuff'):
        if k in pb['FACE'].keys():
            pb['FACE'][k] = 1.0
    update()
    posed = verts(head)
    mw = head.matrix_world
    gaps = {}
    for n, info in fb_.items():
        if info['kind'] != 'tweak' or info['anchor'] < 0:
            continue
        on_skin = mw @ Vector(posed[info['anchor']])
        gaps[n] = (arm.matrix_world @ pb[n].head - on_skin).length * 1000
    worst = max(gaps, key=gaps.get)
    check('face tweaks ride the shape keys', gaps[worst] < 1, f'{len(gaps)} tweaks, worst {worst} {gaps[worst]:.2f} mm')
    if nla is not None:
        arm.animation_data.use_nla = nla
    reset()

print('FAILS', fails)
