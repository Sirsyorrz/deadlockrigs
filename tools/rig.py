"""blender -b out/<hero>.blend -P rig.py -- <hero>   (reads data/gamerig.json, writes out/<hero>_rig.blend)

Adds an animation rig on top of the exported model:
- face controls (CTRL_* bones in front of the face) and raw ARKit sliders (custom properties on the
  FACE bone) that drive the head's shape keys, for heroes with a face config,
- IK legs and arms with pole targets and FK/IK switches (custom properties on the armature object), soft IK and
  stretch, a reverse foot (heel/ball/toe roll, bank, swivel, IK toe) and parent switching for the IK controls,
- torso, hips and chest controls, and follow switches for the head and FK upper arms,
- bone collections, colours and widget shapes,
- expression, viseme and hand poses as Pose Library assets and in a sidebar panel (rig_ui.py),
- the game's procedural twist bones (forearm, upper arm, thigh) as constraints,
- the game's cloth chains (hair, apron, ribbons, tassel, shirt flaps) as bakeable secondary motion,
- a loader for the game's animation clips (<hero>_anims.blend, built by anims.py).
The deform bones keep their imported rest positions; right-side rest frames the game has turned against the left
ones are turned into their mirror (mirror.py) so X-mirror posing works, which leaves the skinning untouched. Parts a
hero's skeleton lacks (arms, fingers, twist bones) are skipped.

"""
import collections
import json
import math
import os
import re
import sys
import uuid

import bpy
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(__file__))
import bodygroups  # noqa: E402
from expressions import ARKIT, EXPRESSIONS, GROUPS, VISEMES  # noqa: E402
import facerig  # noqa: E402
import mechparts  # noqa: E402
import hands  # noqa: E402
import map_anim  # noqa: E402
import mirror  # noqa: E402
from hero import from_argv  # noqa: E402

hero, _ = from_argv()
out = hero.rig_blend
GAMERIG = json.load(open(os.path.join(hero.data, 'gamerig.json')))
CLOTH_JSON = os.path.join(hero.data, 'cloth.json')
CLOTH = json.load(open(CLOTH_JSON)) if os.path.exists(CLOTH_JSON) else {'nodes': [], 'rods': []}
bpy.context.scene.render.fps = 30
arm = bpy.data.objects[hero.name]
HAS_FACE = bool(hero.face)
head_ob = bpy.data.objects[hero.face['mesh']] if HAS_FACE else None
# the bone face on top of the shape keys (handkeys.py faces with a "rig")
FACERIG = facerig.load(hero.data) if HAS_FACE else None
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
B = arm.data.bones
MECH = mechparts.load(hero.cfg, arm)
# extra models build.py merged in (Bebop's hook hand): key -> cfg
EXTRA = {key: cfg for key, cfg, _glb in hero.extra_models if f'{key}__root' in B}


def extra_of(name):
    return next((k for k in EXTRA if name.startswith(k + '__')), None)
TURNS = mirror.turns({b.name: b.matrix_local for b in B})
bpy.ops.object.mode_set(mode='EDIT')
mirror.turn_rest(arm.data.edit_bones, TURNS)
bpy.ops.object.mode_set(mode='OBJECT')
print('mirror: turned', len(TURNS), 'right-side rest frames')
if TURNS and os.path.exists(hero.anims_blend):
    with bpy.data.libraries.load(hero.anims_blend) as (src, dst):
        dst.actions = src.actions[:1]
    if dst.actions and not dst.actions[0].get('mirror_keys'):
        print('WARNING: the clip library predates the mirrored rest frames, rebuild it with the anims step')
    for a in dst.actions:
        bpy.data.actions.remove(a)
rest = {b.name: b.matrix_local.copy() for b in B}
hpos = {b.name: b.head_local.copy() for b in B}

# bone categories

# tails (Abrams, Calico's cat_tail, Baba's pidge_tail), not coat tails, ponytails or cloaks. The patrons' legless
# lower body (leg_0..leg_2, leg_end) is rigged as a tail too
TAIL_RX = r'^(?!coat|pony|cloak)(?:[a-z0-9]+_)?(?:tail|leg)_\d+$'
CATS = [
    ('Helpers', r'^\$cloth|_TWIST|^attach|IKTARGET|AimIntent|_target_|^eye_0|^jaw_0|^weaponHand|_aim|_up(_|$)|_offset$'),
    ('Root', r'^root_motion$'),
    ('Torso', r'^(pelvis|spine_\d|neck_0|head)$'),
    ('Arms FK', r'^(up_|mid_|lo_)?(clavicle|arm_upper|arm_lower|hand)_[LR]$'),
    ('Fingers', r'^(up_|mid_|lo_)?finger_'),
    ('Legs FK', r'^(front_|back_)?(leg_upper|leg_lower|ankle|ball)_[LR]$'),
    ('Weapon', r'^weapon|^brush_'),
    ('Tail', TAIL_RX),
    ('Secondary', r'.'),
]
COLL_ORDER = ['Root', 'Torso', 'Arms FK', 'Legs FK', 'IK', 'Fingers', 'Props', 'Tail', 'Face', facerig.COLL_MAIN,
              facerig.COLL_FINE, 'Minions', 'Secondary', 'Weapon', 'Helpers']
HIDDEN = {'Helpers'}
HIDDEN_BY_DEFAULT = {'Helpers', 'Secondary'}


def skinned_bones():
    out = set()
    for o in bpy.data.objects:
        if o.type != 'MESH' or not o.vertex_groups:
            continue
        names = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            out.update(names[x.group] for x in v.groups if x.weight > 0.01)
    return out


# tail bones with no skin (Infernus' is flames) stay secondary
SKINNED = skinned_bones()


# riders: small creatures with their own skeleton inside the hero's (Rat King's three rats, minion0_pelvis ...), each
# with its size relative to Violet
RIDERS = {}
for b in B:
    m = re.match(r'^([a-z]+\d*)_pelvis$', b.name)
    if m and f'{m.group(1)}_head' in B:
        p = m.group(1)
        floor = min(x.head_local.z for x in B if x.name.startswith(p + '_'))
        RIDERS[p] = {'scale': (B[f'{p}_head'].head_local.z - floor) / 2.094, 'floor': floor}


def rider_of(name):
    """The rider a bone or control belongs to (minion0 for minion0_head, IK_minion0_foot_L, pole_minion0_knee_L)."""
    m = re.match(r'^(?:IK_tweak_|IK_|pole_)?([a-z]+\d*)_', name)
    return m.group(1) if m and m.group(1) in RIDERS else None


def category(name):
    if name in MECH:
        return 'Face'
    if extra_of(name):
        return 'Props'
    if FACERIG and facerig.category(FACERIG, name):
        return facerig.category(FACERIG, name)
    if rider_of(name) and not re.search(CATS[0][1], name):
        return 'Minions'
    cat = next(c for c, rx in CATS if re.search(rx, name))
    # without a face rig (Deadman Danny, Rat King, Vyper) a skinned jaw and eyes are posed directly
    if cat == 'Helpers' and not HAS_FACE and name in SKINNED and re.match(r'^(jaw_0|eye_0_[LR])$', name):
        return 'Face'
    return 'Secondary' if cat == 'Tail' and name not in SKINNED else cat


def side(name):
    m = re.search(r'_([LR])(_|$)', name) or re.search(r'([LR])$', name)
    return m.group(1) if m else None


COLOURS = {'L': 'THEME04', 'R': 'THEME01', None: 'THEME09'}

# face controls: name -> (position, widget radius, travel x, travel y, allow forward, allow scale)

CTRLS = {}
FACE = 'FACE'
HAS_EYES = False
FS = 1.0
if HAS_FACE:
    # game-morph faces (morphs.py) only have the ARKit keys their morphs cover
    ARKIT = [k for k in ARKIT if k in head_ob.data.shape_keys.key_blocks]
    GROUPS = {g: [k for k in ks if k in ARKIT] for g, ks in GROUPS.items()}
    GROUPS = {g: ks for g, ks in GROUPS.items() if ks}
    # hand-placed in heroes.json (Violet), else the positions keys.py or morphs.py derived from the head
    FC = hero.face.get('controls') or json.load(open(os.path.join(hero.data, 'face.json')))
    # control sizes and travel were tuned on Violet's face; bigger faces (Billy, Rem) scale them up
    FS = FC.get('scale', 1.0)
    for s, sx in (('L', 1), ('R', -1)):
        for k, (x, y, z) in FC['landmarks'].items():
            CTRLS[f'CTRL_{k}_{s}'] = (Vector((sx * x, y, z)), 0.0035 * FS, 0.01 * FS, 0.01 * FS, False, False)
    CTRLS['CTRL_brow_mid'] = (Vector(FC['brow_mid']), 0.004 * FS, 0.0, 0.01 * FS, False, False)
    CTRLS['CTRL_mouth'] = (Vector(FC['mouth']), 0.006 * FS, 0.01 * FS, 0.01 * FS, False, True)
    CTRLS['CTRL_jaw'] = (Vector(FC['jaw']), 0.007 * FS, 0.01 * FS, 0.025 * FS, True, False)
    HAS_EYES = 'eye_target' in FC
    if HAS_EYES:
        EYE_TARGET = Vector(FC['eye_target'])
        EYE_SPACING = FC['eye_spacing']
    FACE_BONE = Vector(FC['face_box'])



def terms():
    """shape key -> list of (bone, channel, sign, travel). sign +1 counts positive motion. Only keys the head has,
    and only controls that exist."""
    t = collections.defaultdict(list)
    for s, side_name, out_sign in (('L', 'Left', 1), ('R', 'Right', -1)):
        t['eyeBlink' + side_name].append((f'CTRL_lid_{s}', 'LOC_Y', -1, 0.008))
        t['eyeWide' + side_name].append((f'CTRL_lid_{s}', 'LOC_Y', 1, 0.005))
        t['eyeSquint' + side_name].append((f'CTRL_lidlow_{s}', 'LOC_Y', 1, 0.005))
        # both eyes' target plus this eye's own offset
        eyes = ('CTRL_eyes', f'CTRL_eye_{s}')
        t['eyeLookUp' + side_name].append((eyes, 'LOC_Y', 1, 0.15))
        t['eyeLookDown' + side_name].append((eyes, 'LOC_Y', -1, 0.15))
        t['eyeLookOut' + side_name].append((eyes, 'LOC_X', out_sign, 0.22))
        t['eyeLookIn' + side_name].append((eyes, 'LOC_X', -out_sign, 0.22))
        t['browDown' + side_name].append((f'CTRL_brow_{s}', 'LOC_Y', -1, 0.006))
        t['browDown' + side_name].append(('CTRL_brow_mid', 'LOC_Y', -1, 0.012))
        t['browOuterUp' + side_name].append((f'CTRL_brow_{s}', 'LOC_Y', 1, 0.008))
        t['cheekSquint' + side_name].append((f'CTRL_cheek_{s}', 'LOC_Y', 1, 0.006))
        t['cheekPuff'].append((f'CTRL_cheek_{s}', 'LOC_X', out_sign, 0.006))
        t['noseSneer' + side_name].append((f'CTRL_nose_{s}', 'LOC_Y', 1, 0.005))
        t['mouthSmile' + side_name].append((f'CTRL_corner_{s}', 'LOC_Y', 1, 0.008))
        t['mouthFrown' + side_name].append((f'CTRL_corner_{s}', 'LOC_Y', -1, 0.008))
        t['mouthStretch' + side_name].append((f'CTRL_corner_{s}', 'LOC_X', out_sign, 0.008))
        t['mouthDimple' + side_name].append((f'CTRL_corner_{s}', 'LOC_X', -out_sign, 0.006))
        t['mouthUpperUp' + side_name].append((f'CTRL_lipup_{s}', 'LOC_Y', 1, 0.005))
        t['mouthPress' + side_name].append((f'CTRL_lipup_{s}', 'LOC_Y', -1, 0.004))
        t['mouthPress' + side_name].append((f'CTRL_liplow_{s}', 'LOC_Y', 1, 0.004))
        t['mouthLowerDown' + side_name].append((f'CTRL_liplow_{s}', 'LOC_Y', -1, 0.005))
    t['browInnerUp'].append(('CTRL_brow_mid', 'LOC_Y', 1, 0.008))
    t['jawOpen'].append(('CTRL_jaw', 'LOC_Y', -1, 0.025))
    t['jawLeft'].append(('CTRL_jaw', 'LOC_X', 1, 0.008))
    t['jawRight'].append(('CTRL_jaw', 'LOC_X', -1, 0.008))
    t['jawForward'].append(('CTRL_jaw', 'LOC_Z', 1, 0.008))
    t['mouthLeft'].append(('CTRL_mouth', 'LOC_X', 1, 0.008))
    t['mouthRight'].append(('CTRL_mouth', 'LOC_X', -1, 0.008))
    for k in ('mouthShrugUpper', 'mouthShrugLower'):
        t[k].append(('CTRL_mouth', 'LOC_Y', 1, 0.005))
    for k in ('mouthRollUpper', 'mouthRollLower'):
        t[k].append(('CTRL_mouth', 'LOC_Y', -1, 0.005))
    t['mouthPucker'].append(('CTRL_mouth', 'SCALE_AVG', -1, 0.5))
    t['mouthFunnel'].append(('CTRL_mouth', 'SCALE_AVG', 1, 0.5))
    known = set(CTRLS) | ({'CTRL_eyes', 'CTRL_eye_L', 'CTRL_eye_R'} if HAS_EYES else set())
    out = {}
    for k in ARKIT:
        out[k] = []
        for bones, ch, sign, travel in t[k]:
            if not all(b in known for b in (bones if isinstance(bones, tuple) else (bones,))):
                continue
            eye = isinstance(bones, tuple)
            out[k].append((bones, ch, sign, travel * FS if ch.startswith('LOC') and not eye else travel))
    return out


if HAS_FACE:
    # controls none of the head's keys use are left out
    used = {b for tl in terms().values() for bones, *_ in tl for b in (bones if isinstance(bones, tuple) else (bones,))}
    CTRLS = {k: v for k, v in CTRLS.items() if k in used}


# held props (heroes.json "props"): the prop's bone becomes a visible control, its default hold comes from the first
# frame of an idle clip (at rest it sits at the origin), and a chain tying it to the hand stays attached through IK

PROPS = hero.cfg.get('props', [])
# with the clip library (dev builds) the grips and twist weights are sampled and saved to rigdata/<hero>.json; builds
# without it (the add-on) read them back, so both rigs come out the same
HAVE_CLIPS = os.path.exists(hero.anims_blend)
RIGDATA = json.load(open(hero.rigdata)) if os.path.exists(hero.rigdata) else {}
HOLD_CLIPS = ('game_out_of_combat_stand_idle', 'game_primary_stand_idle', 'game_weapon_stand_idle', 'game_stand_idle',
              'game_primary_idle_no_target')


def descendants(name):
    return [name] + [c.name for c in B[name].children_recursive]


def first_frame(clips, read):
    """(clip name, read(pose bones, keyed bone names)) on the first frame of the first of clips the library has, or
    None. The armature is back at rest afterwards."""
    with bpy.data.libraries.load(hero.anims_blend) as (src, dst):
        # an NPC's stand idle has its own name (the Guardian's boss_tier1_stand_idle): heroes.json "idle"
        name = next((n for n in clips + (hero.cfg.get('idle'),) if n in src.actions), None)
        dst.actions = [name] if name else []
    if not dst.actions:
        return None
    a = dst.actions[0]
    arm.animation_data_create()
    arm.animation_data.action = a
    arm.animation_data.action_slot = a.slots[0]
    bpy.context.scene.frame_set(int(a.frame_range[0]))
    bpy.context.view_layer.update()
    pbs = arm.pose.bones
    keyed = {fc.data_path.split('"')[1] for fc in a.layers[0].strips[0].channelbags[0].fcurves
             if fc.data_path.startswith('pose.bones')}
    out = read(pbs, keyed)
    arm.animation_data.action = None
    bpy.data.actions.remove(a)
    for b in pbs:
        b.location, b.rotation_quaternion, b.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
    bpy.context.view_layer.update()
    return name, out


def sample_hold(key, bones, clips=HOLD_CLIPS):
    """Basis (of the keyed bones) and armature-space matrices of bones on the first frame of the hold clip."""
    if not HAVE_CLIPS:
        saved = RIGDATA.get('hold', {}).get(key)
        if saved is None:
            # a None entry is a hold the clips showed is not used
            if key not in RIGDATA.get('hold', {}):
                print(f'WARNING: no clips and no saved grip for {key}, it stays at rest')
            return None, None
        return saved['basis'], {b: Matrix(m) for b, m in saved['mats'].items()}
    got = first_frame(clips, lambda pbs, keyed: (
        {b: [*pbs[b].location, *pbs[b].rotation_quaternion, *pbs[b].scale] for b in bones if b in keyed},
        {b: pbs[b].matrix.copy() for b in bones}))
    if got is None:
        print(f'WARNING: none of the clips {clips} for {key}, it stays at rest')
        RIGDATA.setdefault('hold', {})[key] = None
        return None, None
    _name, (basis, mats) = got
    RIGDATA.setdefault('hold', {})[key] = {'basis': basis, 'mats': {b: [list(r) for r in m] for b, m in mats.items()}}
    return basis, mats


PROP_POSE, PROP_CHAINS = {}, []
for prop in PROPS:
    if not prop.get('hold', True):
        # worn props (Violet's portfolio) already sit on the body at rest
        continue
    chain = prop.get('chain', [])
    held = [b for b in descendants(prop['bone']) if b not in chain and b != prop.get('chain_end')]
    extra = chain + [prop['chain_end'], prop['anchor'], B[chain[0]].parent.name] if chain else []
    extra += [prop['follow']] if 'follow' in prop else []
    # from the weapon's hold clip too, so a book riding the offhand matches where hold_offhand puts that hand
    basis, idle = sample_hold(prop['bone'], held + extra,
                              (hero.cfg.get('hold_clip'),) * ('hold_clip' in hero.cfg) + HOLD_CLIPS)
    if basis is None:
        continue
    # the chain end's own keyed offset is part of how it meets the prop
    PROP_POSE.update({b: v for b, v in basis.items() if b in held or b == prop.get('chain_end')})
    if 'follow' in prop:
        # "follow": a prop on root_motion (Mina's umbrella, Harrow's bag) sits at the origin at rest, and the idle's
        # key puts it where the idle body is. It takes its idle place relative to the follow bone instead
        root, f = prop['bone'], prop['follow']
        at = rest[f] @ idle[f].inverted() @ idle[root]
        m = rest[root].inverted() @ at
        PROP_POSE[root] = [*m.to_translation(), *m.to_quaternion(), *m.to_scale()]
        print(f'{root} follows {f}, {(at.translation - rest[f].translation).length:.2f} m from it as in the idle')
    if chain:
        PROP_CHAINS.append((prop, idle))
PROP_CHAIN_BONES = {b for prop, _ in PROP_CHAINS for b in prop['chain'] + [prop['chain_end']]}

# pose sliders (heroes.json "sliders"): a stretch of a game clip on a few bones (Bebop's gun folding) as one 0..1
# property. Each bone's keys between the two frames, relative to the first, are sampled here (and kept in rigdata/).
# A bone's first slider's first frame is its default pose (at the bind pose Bebop's gun flap floats off his arm)
SLIDER_SAMPLES = 9
SLIDERS = {}
SLIDER_BASE = {}
for sname, sl in hero.cfg.get('sliders', {}).items():
    pat = re.compile(sl['bones'])
    bones = [b.name for b in B if pat.fullmatch(b.name)]
    if HAVE_CLIPS:
        with bpy.data.libraries.load(hero.anims_blend) as (src, dst):
            dst.actions = [sl['clip']]
        a = dst.actions[0]
        arm.animation_data_create()
        arm.animation_data.action = a
        arm.animation_data.action_slot = a.slots[0]
        f0, f1 = sl['frames']
        frames = []
        if f0 == 'rest':
            # from the default pose straight to one frame (Bebop's hyperbeam: its clip opens from folded)
            bpy.context.scene.frame_set(f1)
            end = {b: arm.pose.bones[b].matrix_basis.copy() for b in bones}
            start = {b: Matrix(SLIDER_BASE[b]) if b in SLIDER_BASE else Matrix.Identity(4) for b in bones}
            for i in range(SLIDER_SAMPLES):
                frames.append({b: start[b].lerp(m, i / (SLIDER_SAMPLES - 1)) for b, m in end.items()})
        for i in range(SLIDER_SAMPLES if f0 != 'rest' else 0):
            bpy.context.scene.frame_set(round(f0 + (f1 - f0) * i / (SLIDER_SAMPLES - 1)))
            frames.append({b: arm.pose.bones[b].matrix_basis.copy() for b in bones})
            if not i:
                for b in bones:
                    SLIDER_BASE.setdefault(b, [list(r) for r in frames[0][b]])
        arm.animation_data.action = None
        bpy.data.actions.remove(a)
        for b in arm.pose.bones:
            b.location, b.rotation_quaternion, b.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
        bpy.context.view_layer.update()
        deltas = {b: [[list(r) for r in frames[0][b].inverted() @ f[b]] for f in frames] for b in bones}
        # bones the stretch leaves alone are dropped
        deltas = {b: v for b, v in deltas.items()
                  if any(abs(m[i][j] - (i == j)) > 1e-4 for m in v for i in range(4) for j in range(4))}
        RIGDATA.setdefault('sliders', {})[sname] = deltas
        RIGDATA['slider_base'] = SLIDER_BASE
    SLIDERS[sname] = {b: [Matrix(m) for m in v] for b, v in RIGDATA.get('sliders', {}).get(sname, {}).items()}
for b, m in RIGDATA.get('slider_base', {}).items() if SLIDERS else ():
    m = Matrix(m)
    if any(abs(m[i][j] - (i == j)) > 1e-4 for i in range(4) for j in range(4)):
        PROP_POSE[b] = [*m.to_translation(), *m.to_quaternion(), *m.to_scale()]


def weighted_points(bones):
    pts = []
    for o in bpy.data.objects:
        if o.type != 'MESH':
            continue
        groups = {g.index for g in o.vertex_groups if g.name in bones}
        if groups:
            pts += [o.matrix_world @ v.co for v in o.data.vertices
                    if any(g.group in groups and g.weight > 0.5 for g in v.groups)]
    return pts


# the weapon hangs off root_motion and sits at the origin at rest. In game the hand is IK'd onto the weapon's
# weaponHand_* bone, so by default the weapon rides that hand where the idle has it (a Child Of switched by
# weapon_hold, which game clips turn off since they place the weapon themselves)
# heroes.json "hold_clip": the clip whose first frame is the hold, when the stand idles aim and the hero's showcase pose
# (game_ui_hero_info, the wiki's) holds the weapons as the user expects (Venator: both guns raised by his shoulders)
WEAPON_CLIPS = (hero.cfg.get('hold_clip'),) * bool(hero.cfg.get('hold_clip')) + (
    'game_primary_stand_idle', 'game_weapon_stand_idle') + HOLD_CLIPS
WEAPON_HOLD = None
WEAPON_IDLE = {}
# the idle's fingers on the weapon, a "Weapon" hand pose: side -> bone -> quaternion
WEAPON_FINGERS = {}
# a rider's hands too (Baba holds her cane in baba_finger_*)
HAND_BONES = [b.name for b in B if re.match(r'([a-z]+\d*_)?(hand|finger_\w+|weapon_(target_)?hand)_[LR]$', b.name)]
if 'weapon' in B and 'weaponPivot' in B and not any(p['bone'] in descendants('weaponPivot') for p in PROPS):
    held = descendants('weaponPivot')
    grips = [b for b in held if re.match(r'weapon_?hand_[LR](_|$)', b, re.I)]
    gun = weighted_points(set(held))
    if grips and len(gun) > 50:
        clavicles = [f'{n}_{s}' for s in 'LR' for n in ('clavicle', 'arm_upper', 'arm_lower') if f'{n}_{s}' in B]
        basis, idle = sample_hold('weapon', held + ['pelvis'] * ('pelvis' in B) + HAND_BONES + clavicles, WEAPON_CLIPS)
        if basis is not None:

            gun = gun[::max(1, len(gun) // 400)]
            to_clip = idle['weapon'] @ rest['weapon'].inverted()
            near = {g: min((to_clip @ p - idle[g].translation).length for p in gun) for g in grips}
            grip = min(near, key=near.get)
            hand = 'hand_L' if '_L' in grip else 'hand_R'
            print(f'weapon grip {grip} is {near[grip]:.3f} m from the weapon in the idle')
            # Rem's small hand holds his tray 0.12 m from the wrist, so only giants scale the reach
            parts = {b: v for b, v in basis.items() if b in held and b not in ('weaponPivot', 'weapon')}

            def siblings_held(anchor, anchor_at):
                """The hold puts the pivot where the weapon's idle place is relative to anchor_at, without the weapon's
                own key: the weapon's siblings (Baba's cane on offhand) are keyed to keep their idle place relative to
                the anchor bone itself, not where their key would put them from that pivot (by her knee)."""
                for b in parts:
                    if B[b].parent and B[b].parent.name == 'weaponPivot' and b in idle and anchor in idle:
                        off = idle[anchor].inverted() @ idle[b]
                        if b in hero.cfg.get('upright', []):
                            off = upright(b, anchor, off)
                        m = rest[b].inverted() @ rest['weapon'] @ idle['weapon'].inverted() @ anchor_at @ off
                        parts[b] = [*m.to_translation(), *m.to_quaternion(), *m.to_scale()]

            def upright(b, anchor, off):
                """heroes.json "upright": a stick (Baba's cane) stands straight up by the hand at rest, through its
                palm: at the idle's angle to the bind pose's hand it went through the bench (leant on it, idle)."""
                at = rest[anchor] @ off
                axis = (at.to_3x3() @ Vector((0, 1, 0))).normalized()
                palm = rest[anchor].translation
                up = B[anchor].parent.name if B[anchor].parent else ''
                pre = (up[:-len(anchor)] if up.endswith(anchor) else '') + 'finger_'
                s = anchor[-1]
                if all(f'{pre}{f}_{i}_{s}' in rest for f in ('index', 'middle', 'pinky') for i in range(3)):
                    P = lambda n: rest[f'{pre}{n}_{s}'].translation  # noqa: E731
                    f = P('middle_0') - palm
                    n = (P('index_0') - P('pinky_0')).cross(f).normalized()
                    bend = sum(((P(f'{g}_2') - P(f'{g}_1')).normalized() - (P(f'{g}_1') - P(f'{g}_0')).normalized()
                                for g in ('index', 'middle', 'pinky')), Vector())
                    # in the hollow the fingers close around, not through the middle of the hand
                    palm = palm + f / 2 + n * (1 if n.dot(bend) > 0 else -1) * f.length * 0.25
                grip = at.translation + axis * (palm - at.translation).dot(axis)
                turn = axis.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4()
                print(f'{b} stands upright in {anchor}: turned {math.degrees(axis.angle(Vector((0, 0, 1)))):.0f} deg,'
                      f' moved {(palm - grip).length * 1000:.0f} mm into the palm')
                at = Matrix.Translation(palm) @ turn @ Matrix.Translation(-grip) @ at
                return rest[anchor].inverted() @ at
            giant = max(1.0, B['head'].head_local.z / 2.094 if 'head' in B else 1.0)
            # heroes.json "hold_hand": false when the hold clip leaves it alone (Baba's cane stands on the ground by
            # her pigeon): its grip socket is on it anyway, so the near test alone would hang it off her hand
            if near[grip] < 0.2 * giant and hero.cfg.get('hold_hand', True):
                # the parts (hammer, cylinder) take the idle's pose (below, once the hold is known); the weapon itself
                # only moves through the hold, so with it off the weapon is back at the origin
                # the game IKs either the hand or its grip socket (weapon_hand_R, under hand_R) onto the weapon's
                # grip bone: Rat King's socket sits in his palm 0.5 m from the wrist, Abrams' elsewhere. Of the two,
                # the one closing the fingers on the weapon wins
                hand_at = idle[grip]
                socket = f'weapon_hand_{hand[-1]}'
                # the fingers of whoever's hand it is: the hero's, or the rider's whose hand bone hand_L hangs from
                up = B[hand].parent.name if B[hand].parent else ''
                fpre = up[:-len(hand)] if up.endswith(hand) and rider_of(up) else ''
                fingers = [b for b in HAND_BONES
                           if b.startswith(fpre + 'finger_') and b.endswith(hand[-1]) and b in idle]
                if socket in B and B[socket].parent and B[socket].parent.name == hand and hand in idle and fingers:
                    def off_gun(at):
                        moved = [at @ idle[hand].inverted() @ idle[f].translation for f in fingers]
                        return sum(min((to_clip @ p - q).length for p in gun) for q in moved) / len(moved)
                    alt = idle[grip] @ (idle[hand].inverted() @ idle[socket]).inverted()
                    print(f'weapon hold: hand on the grip {off_gun(hand_at):.3f} m, socket on it {off_gun(alt):.3f} m')
                    if off_gun(alt) < off_gun(hand_at):
                        hand_at = alt
                # a clip whose hand already sits on the grip has the game's IK result: weaponHand_R is the hand
                # turned 180 deg about the forearm, so taking the grip's frame flipped the palm (Graves' hand
                # wrapped the zombie arm's stump from the wrong side)
                if hand in idle and (idle[hand].translation - idle[grip].translation).length < 0.005 * giant:
                    hand_at = idle[hand]
                WEAPON_HOLD = (hand, hand_at, idle['weapon'])
                WEAPON_IDLE = idle
                siblings_held(hand, hand_at)
                PROP_POSE.update(parts)
                if HAVE_CLIPS:
                    for v in RIGDATA['hold']['weapon'].values():
                        v.pop('pelvis', None)
                # the grip hand's fingers as the idle has them; rigdata saved before fingers were sampled has none
                rots = {b: tuple(round(x, 6) for x in v[3:7]) for b, v in basis.items()
                        if b.startswith(fpre + 'finger_') and b.endswith('_' + hand[-1])}
                if rots:
                    WEAPON_FINGERS[hand[-1]] = rots
                    # and the hand holds it by default (the reset pose keeps the grip, like the weapon's parts)
                    PROP_POSE.update({b: v for b, v in basis.items() if b in rots})
            elif 'pelvis' in idle:
                # no hand on it (Solomon's board hovers in front of him): it rides the pelvis, which keeps the
                # idle's offset best across his clips
                siblings_held('pelvis', idle['pelvis'])
                PROP_POSE.update(parts)
                WEAPON_HOLD = ('pelvis', idle['pelvis'], idle['weapon'])
            elif HAVE_CLIPS:
                RIGDATA['hold']['weapon'] = None

# A gun skinned to a hand socket (Grey Talon's bow on weapon_hand_L) whose bind pose is at the origin: only the clips
# key it onto the hand, so at rest the gun lay on the floor. The socket hangs off the hand, so the idle's key on it is
# the hold; the hand's fingers close on it as in the idle.
SOCKET_HOLD = []
if not WEAPON_HOLD:
    for sock in ('weapon_hand_L', 'weapon_hand_R'):
        hand = 'hand_' + sock[-1]
        if (sock in B and B[sock].parent and B[sock].parent.name == hand
                and (B[sock].head_local - B[hand].head_local).length > 0.3 and len(weighted_points({sock})) > 50):
            SOCKET_HOLD.append(sock)
if SOCKET_HOLD:
    basis, idle = sample_hold('socket', SOCKET_HOLD + HAND_BONES, WEAPON_CLIPS)
    for sock in SOCKET_HOLD if basis else ():
        if sock not in basis:
            continue
        PROP_POSE[sock] = basis[sock]
        rots = {b: tuple(round(x, 6) for x in v[3:7]) for b, v in basis.items()
                if b.startswith('finger_') and b.endswith('_' + sock[-1])}
        if rots:
            WEAPON_FINGERS[sock[-1]] = rots
            PROP_POSE.update({b: v for b, v in basis.items() if b in rots})
        print(f'{sock} holds its gun in {"hand_" + sock[-1]} as the idle does')

# the whole body on the hold clip's first frame, for the panel's Idle Pose (and the add-on's import option): the arms
# and props above only take the hold from it. Rounded, so rebuilds don't rewrite rigdata with float noise. The face
# stays neutral for the face rig (the head's children), and the vertex cloth ($cloth_*) follows the body by itself
IDLE_POSE = RIGDATA.get('idle_pose')
if HAVE_CLIPS:
    face = {c.name for b in B if b.name == 'head' or b.name.endswith('_head') for c in b.children_recursive}

    def idle_values(pbs, keyed):
        out = {}
        for b in sorted(keyed - face):
            v = [round(x, 5) for x in (*pbs[b].location, *pbs[b].rotation_quaternion, *pbs[b].scale)]
            if not b.startswith('$') and v != [0, 0, 0, 1, 0, 0, 0, 1, 1, 1]:
                out[b] = v
        return out
    IDLE_POSE = first_frame(WEAPON_CLIPS, idle_values)
    IDLE_POSE = {'clip': IDLE_POSE[0], 'bones': IDLE_POSE[1]} if IDLE_POSE else None
    RIGDATA['idle_pose'] = IDLE_POSE

# heroes.json "rider_idle": in the bind pose Mo stands on the floor in front of Krill, in game he crouches on Krill's
# back. The rider's idle keys are sampled here and become its default pose at the end, once its IK exists
RIDER_IDLE = {}
for r in RIDERS if hero.cfg.get('rider_idle') else ():
    basis, _ = sample_hold(f'{r}_idle', [b.name for b in B if b.name.startswith(r + '_')])
    RIDER_IDLE[r] = basis or {}

# edit mode: new bones

bpy.ops.object.mode_set(mode='EDIT')
eb = arm.data.edit_bones


def new_bone(name, head, tail, parent, roll_to=None, copy=None):
    b = eb.new(name)
    if copy:
        src = eb[copy]
        b.head, b.tail, b.roll = src.head.copy(), src.tail.copy(), src.roll
    else:
        b.head, b.tail = head, tail
        if roll_to is not None:
            b.align_roll(roll_to)
    b.parent = eb[parent] if parent else None
    b.use_deform = False
    return b


FWD = Vector((0, -1, 0))
UP = Vector((0, 0, 1))
FACE_HEAD = hero.face.get('bone', 'head') if HAS_FACE else 'head'
for name, (pos, *_rest) in CTRLS.items():
    new_bone(name, pos, pos + UP * 0.006, FACE_HEAD, roll_to=FWD)
if HAS_EYES:
    new_bone('CTRL_eyes', EYE_TARGET, EYE_TARGET + UP * 0.03, FACE_HEAD, roll_to=FWD)
    for s, sx in (('L', 1), ('R', -1)):
        e = EYE_TARGET + Vector((sx * EYE_SPACING, 0, 0))
        new_bone(f'CTRL_eye_{s}', e, e + UP * 0.02, 'CTRL_eyes', roll_to=FWD)
if HAS_FACE:
    new_bone(FACE, FACE_BONE, FACE_BONE + UP * 0.03 * FS, FACE_HEAD, roll_to=FWD)
if FACERIG:
    facerig.edit(FACERIG, eb, new_bone, head_ob, arm)
MOUTH_PROPS = {n: ob for n, ob in (facerig.mouth_props(hero) if FACERIG else {}).items() if n in eb and eb[n].parent}
for n in MOUTH_PROPS:
    up = eb[n].parent
    eb[n].use_connect = False
    eb[n].parent = new_bone('MCH-ride_' + n, None, None, None, copy=up.name)
    hpos['MCH-ride_' + n] = hpos[up.name].copy()
mechparts.edit(MECH, new_bone)
ROOT = 'root_motion' if 'root_motion' in eb else None
# widget sizes and pole distances were tuned on Violet, whose head bone sits 2.094 m up. Without a head bone (the
# Walker) the top bone stands in, as Violet's head_end is ~2.3 m up
SCALE = eb['head'].head.z / 2.094 if 'head' in eb else max(b.head.z for b in eb) / 2.3
# extra limbs carry a prefix: the Mid-boss' up_/mid_/lo_ arms, the Walker's front_/back_ legs
LIMB_PREFIXES = {'leg': ('', 'front_', 'back_'), 'arm': ('', 'up_', 'mid_', 'lo_')}
# heroes.json "limb_prefixes": a form's own limb names (Calico's cat_front_leg, Baba's pigeon_leg)
for _k, _v in hero.cfg.get('limb_prefixes', {}).items():
    LIMB_PREFIXES[_k] += tuple(_v)
LIMB_SCALE = {p: SCALE for k in LIMB_PREFIXES for p in LIMB_PREFIXES[k]}
BASE_PREFIXES = sorted({p for v in LIMB_PREFIXES.values() for p in v if p}, key=len, reverse=True)
# a rider's limbs take its prefix in front (minion0_leg, Calico's cat form: cat_front_leg)
_base = dict(LIMB_PREFIXES)
for _r, _v in RIDERS.items():
    LIMB_PREFIXES = {k: v + tuple(_r + '_' + p for p in _base[k]) for k, v in LIMB_PREFIXES.items()}
    LIMB_SCALE.update({_r + '_' + p: _v['scale'] for k in _base for p in _base[k]})
LIMB_DEFS = tuple((p + 'leg', p + 'knee', p + 'leg_upper', p + 'leg_lower', p + 'ankle', 'IK_' + p + 'foot',
                   0.55 * LIMB_SCALE[p]) for p in LIMB_PREFIXES['leg']) + \
    tuple((p + 'arm', p + 'elbow', p + 'arm_upper', p + 'arm_lower', p + 'hand', 'IK_' + p + 'hand',
           0.45 * LIMB_SCALE[p]) for p in LIMB_PREFIXES['arm'])
LIMBS = [(s, d) for s in 'LR' for d in LIMB_DEFS if all(f'{n}_{s}' in eb for n in d[2:5])]


def unprefixed(name):
    r = rider_of(name)
    if r and name.startswith(r + '_'):
        name = name[len(r) + 1:]
    return next((name[len(p):] for p in BASE_PREFIXES if name.startswith(p)), name)


def limb_scale(lname):
    """Widget and pole sizes for a limb: the rig's, or its rider's."""
    r = rider_of(lname)
    return RIDERS[r]['scale'] if r else SCALE


def limb_root(lname):
    r = rider_of(lname)
    return f'{r}_root' if r else ROOT


# each rider stands on its own root control, under whatever its pelvis hangs from (Rat King's spine), so its IK feet
# and hands ride along with the hero
for r, rv in RIDERS.items():
    pel = eb[f'{r}_pelvis']
    at = Vector((pel.head.x, pel.head.y, rv['floor']))
    new_bone(f'{r}_root', at, at + UP * 0.2 * rv['scale'], pel.parent.name if pel.parent else ROOT, roll_to=FWD)
    pel.parent = eb[f'{r}_root']
    hpos[f'{r}_root'] = at.copy()
if RIDERS:
    print('riders', {r: round(v['scale'], 3) for r, v in RIDERS.items()})
print('IK limbs', [f'{d[0]}_{s}' for s, d in LIMBS])


def foot_pivots(s):
    """Where the foot rolls: heel, toe tip and the sole's inner and outer edges (on the ground under the ball), from
    the rest-pose skin of the ankle and toes. Forward is the ankle-to-ball direction flattened onto the ground."""
    a, ball = hpos[f'ankle_{s}'], hpos[f'ball_{s}']
    f = Vector((ball.x - a.x, ball.y - a.y, 0))
    f = f.normalized() if f.length > 1e-4 else FWD.copy()
    if f.dot(FWD) < -0.5:
        # the Mushroom's ball bone sits behind its ankle (toes all round): roll it like a forward-facing foot
        f = FWD.copy()
    across = UP.cross(f)
    pts = weighted_points(set(descendants(f'ankle_{s}')) - {b.name for b in B if b.name.startswith(('$', 'weapon'))})
    ball_along = (ball - a).dot(f)
    if len(pts) < 20:
        print(f'foot {s}: no skin to find the sole on, guessing it')
        z = min(ball.z - 0.04 * SCALE, 0.0)
        flat = Vector((a.x, a.y, z))
        heel, tip = flat - f * 0.07 * SCALE, flat + f * (ball_along + 0.09 * SCALE)
        edges = [flat + f * ball_along + across * k * 0.055 * SCALE for k in (-1, 1)]
    else:
        along = [(p - a).dot(f) for p in pts]
        side = [(p - a).dot(across) for p in pts]

        def extreme(key, lo):
            vals = along if key == 'along' else side
            lo_v, hi_v = min(vals), max(vals)
            band = 0.15 * (hi_v - lo_v)
            sel = [i for i, v in enumerate(vals) if (v < lo_v + band if lo else v > hi_v - band)]
            z = min(pts[i].z for i in sel)
            if key == 'along':
                lat = sorted(side[i] for i in sel)[len(sel) // 2]
                return Vector((a.x, a.y, z)) + f * (lo_v if lo else hi_v) + across * lat
            return Vector((a.x, a.y, z)) + f * ball_along + across * (lo_v if lo else hi_v)
        heel, tip = extreme('along', True), extreme('along', False)
        edges = [extreme('side', True), extreme('side', False)]
    # across points to +X for both feet, so the edge on the body's side is the low one for the left foot
    inner, outer = edges if a.x > 0 else edges[::-1]
    return {'f': f, 'heel': heel, 'tip': tip, 'in': inner, 'out': outer, 'ball': ball.copy()}


# The reverse foot: IK_foot is flat on the ground at the ankle; under it a chain of pivots (heel, inner and outer edge,
# toe tip, ball) carries the IK target, so IK_heel's rotation rolls the foot on whichever point stays planted. IK_toe
# hangs off the tip pivot, so the toes stay flat while the heel peels off. IK_ankle, at the end of the pivots, turns the
# foot about the ankle on top of the roll; the IK target stays on the ball pivot, so the leg does not move with it.
FEET = {s: foot_pivots(s) for s, d in LIMBS if d[0] == 'leg' and f'ball_{s}' in eb}
FOOT_PIVOTS = ('heel', 'in', 'out', 'tip', 'ball')


def build_foot(s):
    ft = FEET[s]
    f, size = ft['f'], 0.06 * SCALE
    a = eb[f'ankle_{s}'].head.copy()
    new_bone(f'IK_foot_{s}', a, a + f * (ft['tip'] - ft['heel']).dot(f) * 0.6, ROOT, roll_to=UP)
    new_bone(f'IK_heel_{s}', ft['heel'], ft['heel'] + f * size, f'IK_foot_{s}', roll_to=UP)
    parent = f'IK_foot_{s}'
    for k in FOOT_PIVOTS:
        parent = new_bone(f'MCH-foot_{k}_{s}', ft[k], ft[k] + f * size, parent, roll_to=UP).name
    new_bone(f'IK_ankle_{s}', a, a + f * size, parent, roll_to=UP)
    new_bone(f'MCH-foot_ankle_{s}', None, None, f'IK_ankle_{s}', copy=f'ankle_{s}')
    # the toes keep the tip pivot's angle through a roll but turn with IK_ankle, from wherever it puts the ball
    ball = ft['ball']
    new_bone(f'MCH-foot_ballpos_{s}', ball, ball + f * size, f'IK_ankle_{s}', roll_to=UP)
    new_bone(f'MCH-foot_toe_{s}', ball, ball + f * size, f'MCH-foot_tip_{s}', roll_to=UP)
    new_bone(f'IK_toe_{s}', None, None, f'MCH-foot_toe_{s}', copy=f'ball_{s}')
    return parent


POLES = {}
IK_LEN = {}
for s, (_lname, limb, a, b_, c, ik_name, dist) in LIMBS:
    if s in FEET and limb == 'knee':
        target_parent = build_foot(s)
    else:
        new_bone(f'{ik_name}_{s}', None, None, limb_root(_lname), copy=f'{c}_{s}')
        target_parent = f'{ik_name}_{s}'
    pa, pb_, pc = (eb[f'{n}_{s}'].head.copy() for n in (a, b_, c))
    t = (pb_ - pa).dot(pc - pa) / (pc - pa).length_squared
    off = pb_ - (pa + (pc - pa) * t)
    if off.length < 1e-4:
        off = FWD if limb.endswith('knee') else -FWD
    pole = pb_ + off.normalized() * dist
    POLES[f'pole_{limb}_{s}'] = pole
    parent = f'{ik_name}_{s}' if limb.endswith('knee') else limb_root(_lname)
    new_bone(f'pole_{limb}_{s}', pole, pole + UP * 0.05 * limb_scale(_lname) / SCALE, parent, roll_to=FWD)
    # The imported bones' tails point anywhere, and Blender's IK solves along head-to-tail, so it
    # runs on a clean chain (IKC-*); MCH-* copies of the deform bones ride that chain and the deform
    # bones copy their transforms (same rest pose, so the skinning is unchanged).
    up_ = new_bone(f'IKC-{a}_{s}', pa, pb_, eb[f'{a}_{s}'].parent.name)
    up_.align_roll(off)
    lo_ = new_bone(f'IKC-{b_}_{s}', pb_, pc, up_.name)
    lo_.align_roll(off)
    # Game clips key bone translations too (longer limbs, shifted hands), so the chain is not connected:
    # each IKC bone takes its deform bone's location offset (drivers below). IKC-<end> is a tiny locked bone
    # carrying the end's offset; its tail is the IK effector, aimed at IKE-<end> which sits on the IK control.
    eps = (pc - pb_).normalized() * 0.0001
    en_ = new_bone(f'IKC-{c}_{s}', pc, pc + eps, lo_.name)
    en_.align_roll(off)
    new_bone(f'IKE-{c}_{s}', pc + eps, pc + eps + UP * 0.01, target_parent, roll_to=FWD)
    # Soft IK and stretch: IKR-<end> sits on the limb's root, and the IK aims at IKS-<end>, which copies IKE-<end> but
    # is held within the softened reach of the chain (drivers below)
    new_bone(f'IKR-{c}_{s}', pa, pa + UP * 0.01, up_.parent.name, roll_to=FWD)
    new_bone(f'IKS-{c}_{s}', pc + eps, pc + eps + UP * 0.01, None, roll_to=FWD)
    IK_LEN[f'{c}_{s}'] = (pb_ - pa).length + (pc + eps - pb_).length
    # Tweaks copy the IK chain's local transforms and add their own rotation on top, so the upper/lower
    # bones can still be rotated by hand in IK mode (the lower one follows the upper's tweak). Stretch scales the
    # tweaks along the limb; the lower bones take only their own scale, else the upper's stretch would shear them.
    tu = new_bone(f'IK_tweak_{a}_{s}', None, None, up_.parent.name, copy=up_.name)
    tl = new_bone(f'IK_tweak_{b_}_{s}', None, None, tu.name, copy=lo_.name)
    te = new_bone(f'IKT-{c}_{s}', None, None, tl.name, copy=en_.name)
    tl.inherit_scale = te.inherit_scale = 'NONE'
    new_bone(f'MCH-{a}_{s}', None, None, tu.name, copy=f'{a}_{s}')
    new_bone(f'MCH-{b_}_{s}', None, None, tl.name, copy=f'{b_}_{s}')
    new_bone(f'MCH-{c}_{s}', None, None, te.name, copy=f'{c}_{s}')

# Torso: 'torso' carries the whole body except the IK hands and feet, 'hips' swings the pelvis about the waist with the
# spine left where it was, 'chest' bends the upper spine spread over its bones. The pelvis and spine_0 keep their own
# keys (drivers copy them onto MCH bones under these controls) and copy those MCH bones, so the game's hierarchy and
# clips are untouched.
SPINE = [n for n in ('spine_1', 'spine_2', 'spine_3') if n in eb]
HAS_TORSO = 'pelvis' in eb and 'spine_0' in eb and eb['spine_0'].parent.name == 'pelvis'
HAS_CHEST = HAS_TORSO and len(SPINE) == 3 and all(eb[n].parent.name == p for n, p in zip(SPINE, ['spine_0'] + SPINE))
TORSO_CTRLS = []
if HAS_TORSO:
    pp = eb['pelvis'].parent.name if eb['pelvis'].parent else None
    p0, w0 = eb['pelvis'].head.copy(), eb['spine_0'].head.copy()
    new_bone('torso', p0, p0 + UP * 0.12 * SCALE, pp, roll_to=FWD)
    new_bone('hips', w0, w0 - UP * 0.1 * SCALE, 'torso', roll_to=FWD)
    new_bone('MCH-pelvis_hips', None, None, 'hips', copy='pelvis')
    new_bone('MCH-pelvis_body', None, None, 'torso', copy='pelvis')
    new_bone('MCH-spine_0', None, None, 'MCH-pelvis_body', copy='spine_0')
    TORSO_CTRLS += ['torso', 'hips']
if HAS_CHEST:
    c0 = eb['spine_2'].head.copy()
    # under spine_0, not the spine bones it bends, which would make a dependency cycle
    new_bone('chest', c0, c0 + UP * 0.1 * SCALE, 'spine_0', roll_to=FWD)
    TORSO_CTRLS.append('chest')
BODY = 'torso' if HAS_TORSO else ROOT

# Isolation: with <bone>_follow at 0 the head (or FK upper arm) keeps its angle to the body instead of following the
# neck (or shoulder). MCH-<bone>_iso hangs off the torso with the bone's rest and takes its keys.
ISOLATE = {}
for n, prop in [('head', 'head_follow')] + [(f'arm_upper_{s}', f'arm_follow_{s}') for s in 'LR']:
    if n in eb and BODY:
        new_bone(f'MCH-{n}_iso', None, None, BODY, copy=n)
        ISOLATE[prop] = n

# Parent switching: a control under MCH-parent_<control> follows one of a few bones (an Armature constraint whose
# weights the <control>_parent property picks). The first choice is what it was parented to before.
CHEST_BONE = SPINE[-1] if SPINE else None
PARENTS = {}
for s, (lname, limb, a, b_, c, ik_name, _dist) in LIMBS:
    ctrl, pole = f'{ik_name}_{s}', f'pole_{limb}_{s}'
    r = rider_of(lname)
    if r:
        rr = f'{r}_root'
        if lname.endswith('arm'):
            chest = next((f'{r}_{n}' for n in ('spine_3', 'spine_2', 'spine_1') if f'{r}_{n}' in eb), None)
            PARENTS[ctrl] = [('Rider', rr), ('Chest', chest), ('Head', f'{r}_head'), ('Root', ROOT)]
            PARENTS[pole] = [('Rider', rr), ('Chest', chest), ('Root', ROOT)]
        else:
            PARENTS[ctrl] = [('Rider', rr), ('Root', ROOT)]
            PARENTS[pole] = [('Foot', ctrl), ('Rider', rr), ('Root', ROOT)]
    elif lname.endswith('arm'):
        head = 'head' if 'head' in eb else None
        PARENTS[ctrl] = [('Root', ROOT), ('Torso', BODY), ('Chest', CHEST_BONE), ('Head', head)]
        if WEAPON_HOLD and WEAPON_HOLD[0].startswith('hand_') and WEAPON_HOLD[0] != f'hand_{s}':
            # the free hand can hold the weapon too (the grip hand can't: the weapon follows it)
            PARENTS[ctrl].append(('Weapon', 'weapon'))
        PARENTS[pole] = [('Root', ROOT), ('Torso', BODY), ('Chest', CHEST_BONE)]
    else:
        PARENTS[ctrl] = [('Root', ROOT), ('Torso', BODY)]
        PARENTS[pole] = [('Foot', ctrl), ('Root', ROOT), ('Torso', BODY)]
# the game's clips key root_motion turned onto its side (the hero's bones undo it), so a model riding root_motion
# lay down whenever a clip played: extras follow MCH-extra_space, which takes root_motion's position only
EXTRA_SPACE = None
if EXTRA and ROOT:
    EXTRA_SPACE = 'MCH-extra_space'
    new_bone(EXTRA_SPACE, eb[ROOT].head.copy(), eb[ROOT].head + UP * 0.1, None, roll_to=FWD)
# heroes.json "stage_scale": a stage's size in the game, as npc_units.vdata m_flPhase1BossScale (the Archmother stands
# at 0.8 until weakened). With the rig's game_size on (map NPCs turn it on) the body scales under MCH-stage_scale; the
# extras (the effigy, the core) keep their size. Off by default, so the rig's rest is the model's
STAGE_SCALE = {name: float(s) for name, s in hero.cfg.get('stage_scale', {}).items()
               if name in hero.cfg.get('stages', [])}
if STAGE_SCALE and ROOT:
    new_bone('MCH-stage_scale', None, None, None, copy=ROOT)
    eb[ROOT].parent = eb['MCH-stage_scale']
for key, cfg in EXTRA.items():
    at = cfg.get('at')
    by_hand = [('Hand R', 'hand_R' if 'hand_R' in eb else None), ('Hand L', 'hand_L' if 'hand_L' in eb else None)]
    if at and at in eb:
        PARENTS[f'{key}__root'] = [({'hand_R': 'Hand R', 'hand_L': 'Hand L'}.get(at, 'Bone'), at)] + by_hand + [
            ('Root', EXTRA_SPACE)]
    else:
        # placed without a bone (the patrons' core): it stays where it is until moved to a hand
        PARENTS[f'{key}__root'] = [('Root', EXTRA_SPACE)] + by_hand
PARENTS = {k: [(lbl, b) for lbl, b in v if b] for k, v in PARENTS.items()}
PARENTS = {k: [o for i, o in enumerate(v) if o[1] not in [b for _, b in v[:i]]] for k, v in PARENTS.items()}
PARENTS = {k: v for k, v in PARENTS.items() if len(v) > 1}
for ctrl in PARENTS:
    m = new_bone('MCH-parent_' + ctrl, None, None, None, copy=ctrl)
    eb[ctrl].parent = m
# the weapon's hold follows MCH-weapon_space, which has the hand's rest and follows the hand, chest or root (the
# weaponPivot_parent switch); the off hand can't be a choice, it may follow the weapon
WEAPON_PARENTS = []
if WEAPON_HOLD:
    WEAPON_PARENTS = [('Hand' if WEAPON_HOLD[0].startswith('hand_') else 'Body', WEAPON_HOLD[0]),
                      ('Chest', CHEST_BONE), ('Root', ROOT)]
    WEAPON_PARENTS = [o for i, o in enumerate(WEAPON_PARENTS)
                      if o[1] and o[1] not in [b for _, b in WEAPON_PARENTS[:i]]]
    new_bone('MCH-weapon_space', None, None, None, copy=WEAPON_HOLD[0])
# A held bone hangs off root_motion and so does what holds it, so a Child Of on the bone itself took a root move twice
# (the weapon flew off when the root was posed). It hangs off MCH-hold_<bone> instead: unparented with its parent's
# rest, so the clips' keys mean the same, copying the parent with the hold off and riding the hold target with it on.
# The held bone itself keeps the game's parent, so a baked export (FBX, DMX) writes keys the game reads the same way
# (Ultik's Apollo mod: under MCH-hold the rapier came out at the feet). MCH-frame_<bone> is where the bone would be
# under MCH-hold, MCH-local_<bone> the same seen from the game parent, and the bone puts that in front of its own
# keys (hold_con)
FOLLOWS = [p for p in PROPS if 'follow' in p and p['bone'] in PROP_POSE]
HOLD_PARENTS = {}
for held_bone in ['weaponPivot'] * bool(WEAPON_HOLD) + [p['bone'] for p in FOLLOWS]:
    up = eb[held_bone].parent
    if up:
        new_bone(f'MCH-hold_{held_bone}', None, None, None, copy=up.name)
        new_bone(f'MCH-frame_{held_bone}', None, None, f'MCH-hold_{held_bone}', copy=held_bone)
        new_bone(f'MCH-local_{held_bone}', None, None, up.name, copy=held_bone)
        HOLD_PARENTS[held_bone] = up.name
        hpos[f'MCH-hold_{held_bone}'] = hpos[up.name].copy()
        hpos[f'MCH-frame_{held_bone}'] = hpos[f'MCH-local_{held_bone}'] = hpos[held_bone].copy()

# Twist bones, as the game's AnimConstraintTiltTwist: (twist bone, weight, bone whose twist is read,
# frame bone, limb start, limb end). TW-ref rides the frame bone along the limb, TW-src the source bone
# with the same rest, so TW-src seen from TW-ref is the source's rotation in a limb-aligned frame.
TWISTS = []
for s in 'LR':
    TWISTS += [
        (f'arm_upper_{s}_TWIST', -1.0, f'arm_upper_{s}', f'clavicle_{s}', f'arm_upper_{s}', f'arm_lower_{s}'),
        (f'arm_upper_{s}_TWIST1', -0.5, f'arm_upper_{s}', f'clavicle_{s}', f'arm_upper_{s}', f'arm_lower_{s}'),
        (f'arm_lower_{s}_TWIST', 0.5, f'hand_{s}', f'arm_lower_{s}', f'arm_lower_{s}', f'hand_{s}'),
        (f'arm_lower_{s}_TWIST1', 1.0, f'hand_{s}', f'arm_lower_{s}', f'arm_lower_{s}', f'hand_{s}'),
        # used when the vmdl has no TiltTwist for the bone: Violet's thigh weights fitted to her baked clips
        (f'leg_upper_{s}_TWIST', -0.75, f'leg_upper_{s}', 'pelvis', f'leg_upper_{s}', f'leg_lower_{s}'),
        (f'leg_upper_{s}_TWIST1', 0.5 if s == 'L' else -0.5, f'leg_upper_{s}', 'pelvis', f'leg_upper_{s}',
         f'leg_lower_{s}'),
    ]
TWISTS = [t for t in TWISTS if all(n in eb for n in (t[0],) + t[2:])]
GAME_TWIST = {t['bone']: t['weight'] for t in GAMERIG.get('twists', [])}
TWISTS = [(tw, GAME_TWIST.get(tw, w), *rest_) for tw, w, *rest_ in TWISTS]
for tw, w, src, frame, a, b_ in TWISTS:
    key_ = f'{src}'
    if f'TW-ref-{key_}' in eb:
        continue
    pa, pb_ = eb[a].head.copy(), eb[b_].head.copy()
    r = new_bone(f'TW-ref-{key_}', pa, pb_, frame, roll_to=FWD)
    new_bone(f'TW-fol-{key_}', None, None, src, copy=r.name)
    new_bone(f'TW-src-{key_}', None, None, r.name, copy=r.name)

# The prop chain: CHC-* is a clean IK chain (head to next head) whose pose follows the deform chain's own keys through
# drivers, so a clip's chain shape is IK's starting point; IK then only bends it to keep the end on ANC-* (on the prop).
# The chain is not connected because clips also key the chain bones' locations.
for prop, idle in PROP_CHAINS:
    chain, end = prop['chain'], prop['chain_end']
    prev = eb[chain[0]].parent.name
    for k, n in enumerate(chain):
        nxt = chain[k + 1] if k + 1 < len(chain) else end
        cb_ = new_bone('CHC-' + n, eb[n].head.copy(), eb[nxt].head.copy(), prev, roll_to=UP)
        new_bone('MCH-' + n, None, None, cb_.name, copy=n)
        prev = cb_.name
    # the end's own keyed offset varies between clips, but where it lands on the prop does not: CHC-<end> is a tiny
    # locked bone carrying that offset, and its tail is the IK effector
    eps = (eb[end].head - eb[chain[-1]].head).normalized() * 0.0001
    new_bone('CHC-' + end, eb[end].head.copy(), eb[end].head + eps, prev, roll_to=UP)
    at = (rest[prop['anchor']] @ idle[prop['anchor']].inverted() @ idle[end]).translation
    new_bone('ANC-' + end, at, at + UP * 0.02, prop['anchor'], roll_to=FWD)

# Tails: FK on the deform bones, plus IK_<tail> at the tip bending a clean chain (CHC-*, built like the prop chain's)
# that the deform bones blend to with ik_<tail>. The control rides TFK-*, a copy of that chain without IK, so it sits on
# the FK tip: left alone, IK gives the FK pose (clips play as they are), and moving it bends the tail.
TAILS = []
for n in list(eb.keys()):
    m = re.match(TAIL_RX[:-len(r'\d+$')] + '0$', n)
    if not m:
        continue
    pre = n[:-2]
    chain = [n]
    while (nxt := eb.get(f'{pre}_{len(chain)}')) and nxt.parent and nxt.parent.name == chain[-1]:
        chain.append(nxt.name)
    tip = eb.get(f'{pre}_end')
    end = tip.name if tip and tip.parent and tip.parent.name == chain[-1] else chain.pop()
    if len(chain) < 2 or not SKINNED & set(chain):
        continue
    d = eb[end].head - eb[chain[-1]].head
    # MCH-*/TFP-* have the deform bones' rest frames and take their physics; the next link hangs off them, so both
    # chains carry the physics and IK bends the simulated tail rather than replacing it
    for kind, phys_kind in (('CHC-', 'MCH-'), ('TFK-', 'TFP-')):
        prev = eb[chain[0]].parent.name
        for k, c in enumerate(chain):
            nxt = chain[k + 1] if k + 1 < len(chain) else end
            cb_ = new_bone(kind + c, eb[c].head.copy(), eb[nxt].head.copy(), prev, roll_to=UP)
            prev = new_bone(phys_kind + c, None, None, cb_.name, copy=c).name
        new_bone(kind + end, eb[end].head.copy(), eb[end].head + d.normalized() * 0.0001, prev, roll_to=UP)
    new_bone('IK_' + pre, eb[end].head.copy(), eb[end].head + d, 'TFK-' + end, roll_to=UP)
    TAILS.append((pre, chain, end))
print('tails', [(t[0], len(t[1])) for t in TAILS])

PHYS_CHAINS = []
for c in GAMERIG['chains']:
    js = c['joints']
    if any(j['bone'] in PROP_CHAIN_BONES for j in js):
        print('cloth chain', c['name'], 'is held by its prop instead of simulated')
        continue
    if not all(j['bone'] in eb for j in js) or \
            any(eb[j1['bone']].parent.name != j0['bone'] for j0, j1 in zip(js, js[1:])):
        print('skipping cloth chain', c['name'], [j['bone'] for j in js])
        continue
    PHYS_CHAINS.append(c)
    for j in js[:-1]:
        new_bone('PHYS-' + j['bone'], None, None, None, copy=j['bone'])
# vertex cloth (fe_extract.py): the game's $cloth_* bones are loose in the skeleton, so posed by hand the coat stayed
# at rest. Each follows a blend of body bones; its PHYS- bone (axes along the armature's) carries the baked offset
CLOTH_BONES = [nd for nd in CLOTH['nodes'] if nd['name'] in eb and not eb[nd['name']].parent]
for nd in CLOTH_BONES:
    p = eb[nd['name']].head.copy()
    new_bone('PHYS-' + nd['name'], p, p + Vector((0, 0.02, 0)), None)

# Mech legs (the Base Guardian): the visible leg is a shin strut (reverse_ankle, on the ankle) and a piston from the
# hip to a fixed point up the shin that slides out to reach it; upper_leg/ankle are unskinned helpers the game IKs onto
# foot_IK_target. IK_foot_<leg> carries the ankle, the shin aims at pole_knee_<leg> and the piston at MCH-knee_<leg>.
def track_axis(m, d):
    """The Damped Track axis of a bone (rest matrix m) closest to world direction d, and that axis in world space."""
    cols = [m.col[i].xyz.normalized() for i in range(3)]
    i = max(range(3), key=lambda k: abs(cols[k].dot(d)))
    neg = cols[i].dot(d) < 0
    return ('TRACK_NEGATIVE_' if neg else 'TRACK_') + 'XYZ'[i], -cols[i] if neg else cols[i]


MECH_LEGS = [m.group(1) for n in eb.keys() if (m := re.match(r'^reverse_ankle_(\w+)$', n))
             and all(f'{p}_{m.group(1)}' in eb for p in ('ankle', 'piston_hip_position', 'piston_knee_position'))
             and eb[f'piston_knee_position_{m.group(1)}'].parent.name == f'piston_hip_position_{m.group(1)}']
MECH_POLE_PARENT = 'pelvis' if 'pelvis' in eb else ROOT
for leg in MECH_LEGS:
    a = eb[f'ankle_{leg}'].head.copy()
    knee = eb[f'piston_knee_position_{leg}'].head.copy()
    new_bone(f'IK_foot_{leg}', a, a + FWD * 0.3 * SCALE, ROOT, roll_to=UP)
    new_bone(f'MCH-ankle_{leg}', None, None, f'IK_foot_{leg}', copy=f'ankle_{leg}')
    new_bone(f'MCH-knee_{leg}', knee, knee + UP * 0.1 * SCALE, f'reverse_ankle_{leg}', roll_to=FWD)
    pole = knee + (knee - a).normalized() * 0.6 * SCALE
    new_bone(f'pole_knee_{leg}', pole, pole + UP * 0.2 * SCALE, MECH_POLE_PARENT, roll_to=FWD)
MECH_TURRET = 'turret_ball_rotate' if MECH_LEGS and 'turret_ball_rotate' in eb and 'turret_block' in eb else None
if MECH_TURRET:
    # the guns point forward; the target sits on the ball's local axis nearest that, so the rest pose is unchanged
    ball = eb[MECH_TURRET].head.copy()
    aim = ball + track_axis(eb[MECH_TURRET].matrix, FWD)[1] * 6 * SCALE
    new_bone('IK_turret', aim, aim + UP * 0.3 * SCALE, MECH_POLE_PARENT, roll_to=FWD)
if MECH_LEGS:
    print('mech legs', MECH_LEGS, 'turret', MECH_TURRET)
bpy.ops.object.mode_set(mode='POSE')
rest = {b.name: b.matrix_local.copy() for b in B}

# collections, colours

for c in list(arm.data.collections_all):
    arm.data.collections.remove(c)
colls = {n: arm.data.collections.new(n) for n in COLL_ORDER}
HELPER_PREFIXES = ('IKC-', 'IKE-', 'IKT-', 'IKR-', 'IKS-', 'MCH-', 'TW-', 'PHYS-', 'CHC-', 'TFK-', 'TFP-', 'ANC-',
                   'DEF-')
for b in B:
    n = b.name
    if n.startswith(('CTRL_', FACE)):
        cat = 'Face'
    elif rider_of(n) and not n.startswith(HELPER_PREFIXES):
        cat = 'Minions'
    elif n in {'IK_' + t[0] for t in TAILS}:
        cat = 'Tail'
    elif n.startswith(('IK_', 'pole_')):
        cat = 'IK'
    elif n.startswith(HELPER_PREFIXES):
        cat = 'Helpers'
    elif n in TORSO_CTRLS:
        cat = 'Torso'
    elif n in {p['bone'] for p in PROPS}:
        cat = 'Props'
    else:
        cat = category(n)
    colls[cat].assign(b)
    pal = {'Face': 'THEME03', 'Secondary': 'THEME06', 'Props': 'THEME07', 'Tail': 'THEME10'}.get(cat, COLOURS[side(n)])
    if cat == 'Minions' and re.search(TAIL_RX, n):
        pal = 'THEME10'
    if cat in (facerig.COLL_MAIN, facerig.COLL_FINE):
        pal = facerig.palette(FACERIG, n)
    if n in TORSO_CTRLS:
        pal = 'THEME11'
    b.color.palette = pal
    arm.pose.bones[n].color.palette = pal
for n in HIDDEN_BY_DEFAULT:
    colls[n].is_visible = False
arm.data.display_type = 'STICK'
arm.show_in_front = True

# widgets: built in armature space, stored in bone space with bone size off

wcoll = bpy.data.collections.new('Widgets')
bpy.context.scene.collection.children.link(wcoll)
wcoll.hide_viewport = True
wcoll.hide_render = True
bpy.context.view_layer.layer_collection.children[wcoll.name].exclude = True
for c in bpy.data.collections:
    if c.name.startswith('glTF_not_exported'):
        bpy.data.collections.remove(c)


def circle(c, normal, r, n=24):
    normal = normal.normalized()
    a = normal.orthogonal().normalized()
    b = normal.cross(a)
    pts = [c + (a * math.cos(2 * math.pi * i / n) + b * math.sin(2 * math.pi * i / n)) * r for i in range(n)]
    return pts, [(i, (i + 1) % n) for i in range(n)]


def box(c, half):
    pts = [c + Vector((sx * half.x, sy * half.y, sz * half.z)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    e = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return pts, e


def diamond(c, r):
    pts = [c + v * r for v in (Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0)),
                               Vector((0, 0, 1)), Vector((0, 0, -1)))]
    e = [(a, b) for a in (0, 1) for b in (2, 3, 4, 5)] + [(2, 4), (2, 5), (3, 4), (3, 5)]
    return pts, e


def widget(bone, shape, width=1.5):
    pts, edges = shape
    inv = arm.data.bones[bone].matrix_local.inverted()
    me = bpy.data.meshes.new('WGT-' + bone)
    me.from_pydata([inv @ p for p in pts], edges, [])
    ob = bpy.data.objects.new('WGT-' + bone, me)
    wcoll.objects.link(ob)
    pb = arm.pose.bones[bone]
    pb.custom_shape = ob
    pb.use_custom_shape_bone_size = False
    pb.custom_shape_wire_width = width
    # the glTF importer leaves a small display scale on its bones
    pb.custom_shape_scale_xyz = (1, 1, 1)
    pb.custom_shape_translation = (0, 0, 0)
    pb.custom_shape_rotation_euler = (0, 0, 0)


NEXT = {'pelvis': 'spine_0', 'spine_0': 'spine_1', 'spine_1': 'spine_2', 'spine_2': 'spine_3', 'spine_3': 'neck_0',
        'neck_0': 'head'}
for s in 'LR':
    NEXT.update({f'clavicle_{s}': f'arm_upper_{s}', f'arm_upper_{s}': f'arm_lower_{s}', f'arm_lower_{s}': f'hand_{s}',
                 f'hand_{s}': f'finger_middle_0_{s}', f'leg_upper_{s}': f'leg_lower_{s}',
                 f'leg_lower_{s}': f'ankle_{s}', f'ankle_{s}': f'ball_{s}'})
RADIUS = {'pelvis': 0.17, 'spine': 0.15, 'neck_0': 0.06, 'head': 0.12, 'clavicle': 0.045, 'arm_upper': 0.055,
          'arm_lower': 0.045, 'hand': 0.045, 'leg_upper': 0.085, 'leg_lower': 0.065, 'ankle': 0.05, 'ball': 0.045,
          'finger': 0.009, 'jaw_0': 0.06, 'eye_0': 0.025}


RADIUS = {k: v * SCALE for k, v in RADIUS.items()}


def skin_radius(bone, default):
    """How far the skin weighted mostly to a bone lies from it, so its ring sits just outside the mesh."""
    a, b = hpos[bone], seg_end(B[bone])
    axis = (b - a).normalized() if (b - a).length > 1e-6 else UP
    dists = []
    for o in bpy.data.objects:
        g = o.vertex_groups.get(bone) if o.type == 'MESH' else None
        if g is None:
            continue
        for v in o.data.vertices:
            if any(x.group == g.index and x.weight > 0.5 for x in v.groups):
                rel = o.matrix_world @ v.co - a
                dists.append((rel - axis * rel.dot(axis)).length)
    if not dists:
        return default
    dists.sort()
    return dists[int(len(dists) * 0.9)] * 1.3


def seg_end(b):
    if NEXT.get(b.name) in hpos:
        return hpos[NEXT[b.name]]
    kids = [c for c in b.children if c.name in hpos and (hpos[c.name] - hpos[b.name]).length > 1e-3]
    if len(kids) == 1:
        return hpos[kids[0].name]
    if b.name == 'head':
        return hpos['head'] + UP * 0.2
    d = hpos[b.name] - hpos[b.parent.name] if b.parent else UP
    if d.length < 1e-4:
        d = UP
    return hpos[b.name] + d.normalized() * (0.08 if b.name.startswith('ball') else 0.03)


for b in B:
    n = b.name
    if n.startswith(('CTRL_', 'FACE', 'face_', 'IK_', 'pole_') + HELPER_PREFIXES) or n in TORSO_CTRLS or \
            (FACERIG and n in FACERIG['by_name']) or n in MECH or n in [f'{k}__root' for k in EXTRA]:
        continue
    cat = category(n)
    if cat in HIDDEN:
        continue
    if n == 'root_motion':
        widget(n, circle(Vector((0, 0, 0.002)), UP, 0.55), 2.5)
        continue
    rider = rider_of(n)
    if rider and n == f'{rider}_root':
        widget(n, circle(hpos[n] + UP * 0.002, UP, 0.55 * RIDERS[rider]['scale']), 2.5)
        continue
    end = seg_end(b)
    d = end - hpos[n]
    r = next((v for k, v in RADIUS.items() if unprefixed(n).startswith(k)), 0.018 * SCALE)
    if rider:
        r *= RIDERS[rider]['scale'] / SCALE
    if rider and unprefixed(n) in ('pelvis', 'head'):
        widget(n, circle(hpos[n] + UP * (0.1 * RIDERS[rider]['scale'] if n.endswith('head') else 0), UP, r), 2)
    elif cat == 'Tail' or (rider and re.search(TAIL_RX, n)):
        widget(n, circle(hpos[n] + d * 0.5, d, skin_radius(n, r)), 2)
    elif n == 'pelvis':
        widget(n, circle(hpos[n], UP, r), 2.5)
    elif n == 'head':
        widget(n, circle(hpos[n] + UP * 0.1, UP, r), 2)
    else:
        widget(n, circle(hpos[n] + d * 0.5, d, r), 2 if cat != 'Secondary' else 1.2)
mechparts.pose(MECH, widget, circle, arm)
print('mech parts', mechparts.weights(MECH, arm))
arm['mech_parts'] = list(MECH)
for key in EXTRA:
    pts = [o.matrix_world @ v.co for o in bpy.data.objects if o.get('dlrig_extra') == key for v in o.data.vertices]
    if pts:
        lo = Vector([min(p[i] for p in pts) for i in range(3)])
        hi = Vector([max(p[i] for p in pts) for i in range(3)])
        widget(f'{key}__root', box((lo + hi) / 2, (hi - lo) / 2 + Vector((0.01, 0.01, 0.01))), 2.5)


def foot_widgets(s):
    ft = FEET[s]
    f, a = ft['f'], hpos[f'ankle_{s}']
    across = UP.cross(f)
    lift = UP * 0.005 * SCALE
    t0, t1 = (ft['heel'] - a).dot(f), (ft['tip'] - a).dot(f)
    s0, s1 = sorted(((ft['in'] - a).dot(across), (ft['out'] - a).dot(across)))
    z = min(ft[k].z for k in ('heel', 'tip', 'in', 'out'))
    c = 0.25 * (s1 - s0)
    outline = [(t0, s0 + c), (t0 + c, s0), (t1 - c, s0), (t1, s0 + c),
               (t1, s1 - c), (t1 - c, s1), (t0 + c, s1), (t0, s1 - c)]
    pts = [Vector((a.x, a.y, z)) + f * t + across * w + lift for t, w in outline]
    widget(f'IK_foot_{s}', (pts, [(i, (i + 1) % len(pts)) for i in range(len(pts))]), 2.5)
    r = 0.5 * (s1 - s0)
    arc = [ft['heel'] + lift * 2 + (across * math.cos(t) - f * math.sin(t)) * r * 0.8
           for t in (math.pi * i / 12 for i in range(13))]
    widget(f'IK_heel_{s}', (arc, [(i, i + 1) for i in range(12)]), 2.5)
    toe = ft['ball'].lerp(Vector((ft['tip'].x, ft['tip'].y, ft['ball'].z)), 0.5)
    widget(f'IK_toe_{s}', circle(toe, f, RADIUS['ball']), 2)
    widget(f'IK_ankle_{s}', circle(a, across, RADIUS['ankle'] * 1.3), 2)


for s, (lname, limb, a_, b_, c_, ik_name, _dist) in LIMBS:
    if lname == 'leg' and s in FEET:
        foot_widgets(s)
    elif lname.endswith('leg'):
        ls = limb_scale(lname)
        a = hpos[f'{c_}_{s}']
        ball = hpos.get(f'{lname[:-3]}ball_{s}', a + FWD * 0.12 * ls)
        toe_y, heel_y = ball.y - 0.09 * ls, a.y + 0.07 * ls
        ground = RIDERS[rider_of(lname)]['floor'] if rider_of(lname) else 0
        widget(f'{ik_name}_{s}', box(Vector((ball.x, (toe_y + heel_y) / 2, ground + 0.012 * ls)),
                                     Vector((0.055 * ls, (heel_y - toe_y) / 2, 0.012 * ls))), 2.5)
    else:
        ls = limb_scale(lname)
        h = hpos[f'{c_}_{s}']
        knuckle = hpos.get(f'{lname[:-3]}finger_middle_0_{s}', h + (h - hpos[f'{b_}_{s}']).normalized() * 0.09 * ls)
        widget(f'{ik_name}_{s}', box(h + (knuckle - h) * 0.4, Vector((0.05, 0.05, 0.05)) * ls), 2.5)
    ls = limb_scale(lname)
    widget(f'pole_{limb}_{s}', diamond(POLES[f'pole_{limb}_{s}'], 0.03 * ls), 2)
    for a, b2 in ((a_, b_), (b_, c_)):
        p0, p1 = hpos[f'{a}_{s}'], hpos[f'{b2}_{s}']
        widget(f'IK_tweak_{a}_{s}', circle(p0.lerp(p1, 0.5), p1 - p0, RADIUS[unprefixed(a)] * 1.15 * ls / SCALE), 2)
if HAS_TORSO:
    widget('torso', circle(hpos['pelvis'], UP, RADIUS['pelvis'] * 1.7), 3)
    widget('hips', circle(hpos['pelvis'] - UP * 0.06 * SCALE, UP, RADIUS['pelvis'] * 1.25), 2.5)
if HAS_CHEST:
    widget('chest', circle(hpos['spine_3'], UP, RADIUS['spine'] * 1.45), 2.5)


def build_eye_controls():
    n_el = 48
    ry = 0.045 * FS
    ellipse = [EYE_TARGET + Vector(((EYE_SPACING + ry) * math.cos(a), 0, ry * math.sin(a)))
               for a in (2 * math.pi * i / n_el for i in range(n_el))]
    widget('CTRL_eyes', (ellipse, [(i, (i + 1) % n_el) for i in range(n_el)]), 2.5)
    for s, sx in (('L', 1), ('R', -1)):
        name = f'CTRL_eye_{s}'
        widget(name, circle(EYE_TARGET + Vector((sx * EYE_SPACING, 0, 0)), FWD, 0.025 * FS), 2)
        pb = arm.pose.bones[name]
        pb.lock_rotation = (True, True, True)
        pb.lock_rotation_w = True
        pb.lock_location[2] = True
        c = pb.constraints.new('LIMIT_SCALE')
        c.owner_space = 'LOCAL'
        c.use_transform_limit = True
        for ax in 'xyz':
            setattr(c, f'use_min_{ax}', True)
            setattr(c, f'use_max_{ax}', True)
            setattr(c, f'min_{ax}', 0.5)
            setattr(c, f'max_{ax}', 1.5)
    eyes = arm.pose.bones['CTRL_eyes']
    eyes.lock_rotation = (True, True, True)
    eyes.lock_rotation_w = True
    eyes.lock_scale = (True, True, True)


def build_face():
    """Face control widgets, limits, the FACE slider bone and the shape key drivers."""
    for name, (pos, r, *_rest) in CTRLS.items():
        widget(name, circle(pos, FWD, r), 2.5)
    if HAS_EYES:
        build_eye_controls()
    widget(FACE, box(FACE_BONE, Vector((0.04, 0.002, 0.025)) * FS), 2)

    # face controls: limits, locks, raw sliders, drivers

    for name, (pos, r, tx, ty, fwd, scl) in CTRLS.items():
        pb = arm.pose.bones[name]
        pb.lock_rotation = (True, True, True)
        pb.lock_rotation_w = True
        pb.lock_location = (tx == 0, ty == 0, not fwd)
        pb.lock_scale = (not scl,) * 3
        c = pb.constraints.new('LIMIT_LOCATION')
        c.owner_space = 'LOCAL'
        c.use_transform_limit = True
        for ax, t in (('x', tx), ('y', ty), ('z', 0.01 * FS if fwd else 0)):
            setattr(c, f'use_min_{ax}', True)
            setattr(c, f'use_max_{ax}', True)
            setattr(c, f'min_{ax}', -t)
            setattr(c, f'max_{ax}', t)
        if scl:
            c = pb.constraints.new('LIMIT_SCALE')
            c.owner_space = 'LOCAL'
            c.use_transform_limit = True
            for ax in 'xyz':
                setattr(c, f'use_min_{ax}', True)
                setattr(c, f'use_max_{ax}', True)
                setattr(c, f'min_{ax}', 0.5)
                setattr(c, f'max_{ax}', 1.5)
    jaw = arm.pose.bones['CTRL_jaw']
    jaw['seal'] = 0.0
    jaw.id_properties_ui('seal').update(min=0, max=1, soft_min=0, soft_max=1,
                                        description='Keep the lips together while the jaw opens (mouthClose)')
    fb = arm.pose.bones[FACE]
    fb.lock_location = fb.lock_rotation = fb.lock_scale = (True, True, True)
    fb.lock_rotation_w = True
    for k in ARKIT:
        fb[k] = 0.0
        fb.id_properties_ui(k).update(min=0, max=1, soft_min=0, soft_max=1)

    # control bones point up with z forward: local x = her left, y = up, z = forward
    key = head_ob.data.shape_keys
    for k, tl in terms().items():
        fc = key.driver_add(f'key_blocks["{k}"].value')
        d = fc.driver
        d.type = 'SCRIPTED'
        v = d.variables.new()
        v.name = 'raw'
        v.type = 'SINGLE_PROP'
        v.targets[0].id_type = 'OBJECT'
        v.targets[0].id = arm
        v.targets[0].data_path = f'pose.bones["{FACE}"]["{k}"]'
        parts = []
        for i, (bones, ch, sign, travel) in enumerate(tl):
            names = []
            for j, bone in enumerate(bones if isinstance(bones, tuple) else (bones,)):
                v = transform_var(d, f'c{i}_{j}', bone, ch)
                names.append(v.name)
            x = ' + '.join(names)
            x = f'({x} - 1)' if ch == 'SCALE_AVG' else f'({x})'
            parts.append(f'max(0, {"-" if sign < 0 else ""}{x} / {travel})')
        if k == 'mouthClose':
            v = d.variables.new()
            v.name = 'seal'
            v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'OBJECT'
            v.targets[0].id = arm
            v.targets[0].data_path = 'pose.bones["CTRL_jaw"]["seal"]'
            v = d.variables.new()
            v.name = 'jy'
            v.type = 'TRANSFORMS'
            v.targets[0].id = arm
            v.targets[0].bone_target = 'CTRL_jaw'
            v.targets[0].transform_type = 'LOC_Y'
            v.targets[0].transform_space = 'LOCAL_SPACE'
            v = d.variables.new()
            v.name = 'rj'
            v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'OBJECT'
            v.targets[0].id = arm
            v.targets[0].data_path = f'pose.bones["{FACE}"]["jawOpen"]'
            parts.append(f'seal * min(1, rj + max(0, -jy / {0.025 * FS:.6f}))')
        d.expression = 'clamp(' + ' + '.join(['raw'] + parts) + ', 0, 1)'
        assert d.is_simple_expression, d.expression
        kb = key.key_blocks[k]
        kb.slider_max = 1
    # in-between correctives, peaking at their key's 0.5: keys.py's half-out tongue, morphs.py's game in-betweens
    for mid in [kb.name for kb in key.key_blocks if kb.name.endswith('_mid') and kb.name[:-4] in ARKIT]:
        d = key.driver_add(f'key_blocks["{mid}"].value').driver
        d.type = 'SCRIPTED'
        v = d.variables.new()
        v.name = 't'
        v.type = 'SINGLE_PROP'
        v.targets[0].id_type = 'KEY'
        v.targets[0].id = key
        v.targets[0].data_path = f'key_blocks["{mid[:-4]}"].value'
        d.expression = 'max(0, 1 - abs(2 * t - 1))'
        assert d.is_simple_expression, d.expression
    # combination correctives <a>_<b> (keys.py's and bonekeys.py's tongueOut_jawOpen), full with both keys full
    for combo in [kb.name for kb in key.key_blocks if kb.name.count('_') == 1
                  and all(k in ARKIT for k in kb.name.split('_'))]:
        d = key.driver_add(f'key_blocks["{combo}"].value').driver
        d.type = 'SCRIPTED'
        for name, k in zip('ab', combo.split('_')):
            v = d.variables.new()
            v.name = name
            v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'KEY'
            v.targets[0].id = key
            v.targets[0].data_path = f'key_blocks["{k}"].value'
        d.expression = 'a * b'
        assert d.is_simple_expression, d.expression
    # iris size from each eye control's scale
    for s, side_name in (('L', 'Left'), ('R', 'Right')):
        for k, expr in (('irisLarge', 'max(0, (sc - 1) / 0.5)'), ('irisSmall', 'max(0, (1 - sc) / 0.5)')):
            if k + side_name not in key.key_blocks:
                continue
            d = key.driver_add(f'key_blocks["{k + side_name}"].value').driver
            d.type = 'SCRIPTED'
            transform_var(d, 'sc', f'CTRL_eye_{s}', 'SCALE_AVG')
            d.expression = f'clamp({expr}, 0, 1)'
            assert d.is_simple_expression, d.expression
    # face-bone keys (bonekeys.py) on other meshes (eyes, teeth, tongue) follow the head's key of the same name
    for o in bpy.data.objects:
        if o.type != 'MESH' or o == head_ob or not o.data.shape_keys:
            continue
        for kb in o.data.shape_keys.key_blocks[1:]:
            if kb.name not in key.key_blocks:
                continue
            d = o.data.shape_keys.driver_add(f'key_blocks["{kb.name}"].value').driver
            d.type = 'AVERAGE'
            v = d.variables.new()
            v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'KEY'
            v.targets[0].id = key
            v.targets[0].data_path = f'key_blocks["{kb.name}"].value'


def transform_var(d, name, bone, channel):
    v = d.variables.new()
    v.name = name
    v.type = 'TRANSFORMS'
    v.targets[0].id = arm
    v.targets[0].bone_target = bone
    v.targets[0].transform_type = channel
    v.targets[0].transform_space = 'LOCAL_SPACE'
    return v


if HAS_FACE:
    build_face()
    if FACERIG:
        facerig.pose(FACERIG, arm, head_ob, widget, SCALE)
        facerig.carry_straps(hero, arm, head_ob, head_ob.get('face_head_verts', len(head_ob.data.vertices)))
        facerig.carry_props(arm, head_ob, head_ob.get('face_head_verts', len(head_ob.data.vertices)), MOUTH_PROPS)
    arm['face_scale'] = FS
    arm['face_mesh'] = head_ob.name
    arm['face_morphs'] = hero.face.get('builder') == 'morphs.py' or bool(FC.get('game_morphs'))

# IK

for p in [f'ik_{d[0]}_{s}' for s, d in LIMBS]:
    arm[p] = 1.0
    arm.id_properties_ui(p).update(min=0, max=1, soft_min=0, soft_max=1, description='0 = FK, 1 = IK')


def influence_driver(con, prop):
    d = con.driver_add('influence').driver
    d.type = 'AVERAGE'
    v = d.variables.new()
    v.type = 'SINGLE_PROP'
    v.targets[0].id_type = 'OBJECT'
    v.targets[0].id = arm
    v.targets[0].data_path = f'["{prop}"]'


def prop_var(d, name, path):
    v = d.variables.new()
    v.name = name
    v.type = 'SINGLE_PROP'
    v.targets[0].id_type = 'OBJECT'
    v.targets[0].id = arm
    v.targets[0].data_path = path
    return v


def expr_driver(owner, path, index, expr, props=(), setup=None):
    """A scripted driver on owner.path[index] from armature properties (name, data path), kept to Blender's simple
    expressions so it runs without Python scripts allowed. setup(driver) adds other variables."""
    d = (owner.driver_add(path, index) if index is not None else owner.driver_add(path)).driver
    d.type = 'SCRIPTED'
    for name, p in props:
        prop_var(d, name, p)
    if setup:
        setup(d)
    d.expression = expr
    assert d.is_simple_expression, expr
    return d


def follow_basis(dst, src):
    """dst (same rest as src) takes src's keys, so it poses like src under its own parent."""
    dst_pb = arm.pose.bones[dst]
    dst_pb.rotation_mode = 'QUATERNION'
    for path, n in (('location', 3), ('rotation_quaternion', 4), ('scale', 3)):
        for i in range(n):
            expr_driver(dst_pb, path, i, 'v', props=[('v', f'pose.bones["{src}"].{path}[{i}]')])


def chain_error(names):
    """Summed turn of the bones off their rest, in radians. Measured on the matrix columns: a quaternion difference's
    angle comes from acos(w) in single precision and reads 0 below ~0.05 deg, which on the bosses' long limbs is
    millimetres."""
    bpy.context.view_layer.update()
    return sum(max((arm.pose.bones[n].matrix.to_3x3().normalized() - rest[n].to_3x3().normalized()).col[i].length
                   for i in range(3)) for n in names)


arm['foot_roll_break'] = math.radians(35)
arm.id_properties_ui('foot_roll_break').update(
    min=0, max=math.pi / 2, soft_min=0, soft_max=math.pi / 2, subtype='ANGLE',
    description='How far the foot rolls on the ball before it rolls onto the toe tip')


def build_reach(lname, s, end, bones):
    """Soft IK and stretch for one limb: IKS-<end> copies IKE-<end> but is held to the softened reach dp of the
    distance d from the limb's root, and the tweaks stretch the limb by (dp + stretch * (d - dp)) / dp. With both at 0
    the IK aims at IKE-<end> as before (clips that lengthen the limb stay as they are)."""
    soft, stretch = f'soft_{lname}_{s}', f'stretch_{lname}_{s}'
    arm[soft] = 0.0
    arm.id_properties_ui(soft).update(min=0, max=0.5, soft_min=0, soft_max=0.5,
                                      description='Ease the limb into straightening, so it does not snap straight')
    arm[stretch] = 0.0
    arm.id_properties_ui(stretch).update(min=0, max=1, soft_min=0, soft_max=1,
                                         description='Let the limb stretch past its length to reach the control')
    length = IK_LEN[end]
    dist = '(d / sc)'
    iks = arm.pose.bones['IKS-' + end]
    c = iks.constraints.new('COPY_LOCATION')
    c.target, c.subtarget = arm, 'IKE-' + end
    c = iks.constraints.new('LIMIT_DISTANCE')
    c.name = 'Reach'
    c.target, c.subtarget = arm, 'IKR-' + end
    c.owner_space = c.target_space = 'POSE'
    c.limit_mode = 'LIMITDIST_INSIDE'
    # driver expressions are capped at 256 characters, so the soft zone and the reach go through properties on IKS
    path = f'pose.bones["IKS-{end}"]'
    props = [('soft', f'["{soft}"]'), ('st', f'["{stretch}"]'),
             ('ds', path + '["soft_zone"]'), ('r', path + '["reach"]')]

    def reach_vars(d):
        v = d.variables.new()
        v.name, v.type = 'd', 'LOC_DIFF'
        for t, b in zip(v.targets, ('IKR-' + end, 'IKE-' + end)):
            t.id, t.bone_target = arm, b
        v = d.variables.new()
        v.name, v.type = 'sc', 'TRANSFORMS'
        v.targets[0].id = arm
        v.targets[0].transform_type = 'SCALE_Y'
        v.targets[0].transform_space = 'WORLD_SPACE'

    def reach_driver(owner, path, index, expr, n_props):
        expr_driver(owner, path, index, expr, props=props[:n_props], setup=reach_vars)
    iks['soft_zone'] = iks['reach'] = 1.0
    # the simple expression evaluator works out both sides of an 'if', so exp() is kept from overflowing, and driver
    # values under about 1e-3 come out as 0, so nothing is divided by less
    reach_driver(iks, '["soft_zone"]', None, f'max({length:.6f} * soft, 0.001)', 2)
    start = f'({length:.6f} - ds)'
    eased = f'{start} + ds * (1 - exp(min(({start} - {dist}) / ds, 0)))'
    reach_driver(iks, '["reach"]', None, f'max({dist} if {dist} <= {start} else {eased}, 0.001)', 3)
    reach_driver(c, 'distance', None, 'r', 4)
    reach_driver(c, 'influence', None, 'max(soft, st) > 0', 2)
    for n in bones:
        reach_driver(arm.pose.bones['IK_tweak_' + n], 'scale', 1, f'(r + st * ({dist} - r)) / max(r, 0.001)', 4)


def build_foot_roll(s, prop):
    """IK_heel rotation: X rolls the foot (back onto the heel, forward onto the ball and past foot_roll_break onto the
    toe tip), Y banks it onto an edge, Z swivels it on the ball. IK_toe bends the toes, IK_ankle turns the foot."""
    heel = arm.pose.bones[f'IK_heel_{s}']
    heel.rotation_mode = 'XYZ'
    heel.lock_location = heel.lock_scale = (True, True, True)
    props = [('brk', '["foot_roll_break"]')] + [(k, f'pose.bones["IK_heel_{s}"].rotation_euler[{i}]')
                                                 for i, k in enumerate('xyz')]
    # the bones' X axis points to -X for both feet, so a positive bank lifts the +X side onto the -X edge
    neg_edge, pos_edge = ('in', 'out') if FEET[s]['in'].x < FEET[s]['out'].x else ('out', 'in')
    for k, index, expr in (('heel', 0, 'max(x, 0)'), ('ball', 0, 'max(min(x, 0), -brk)'), ('tip', 0, 'min(x + brk, 0)'),
                           ('ball', 2, 'z'), (neg_edge, 1, 'max(y, 0)'), (pos_edge, 1, 'min(y, 0)')):
        pb_ = arm.pose.bones[f'MCH-foot_{k}_{s}']
        pb_.rotation_mode = 'XYZ'
        expr_driver(pb_, 'rotation_euler', index, expr, props=props)
    for n in (f'IK_toe_{s}', f'IK_ankle_{s}'):
        arm.pose.bones[n].lock_location = arm.pose.bones[n].lock_scale = (True, True, True)
    toe_parent = arm.pose.bones[f'MCH-foot_toe_{s}']
    c = toe_parent.constraints.new('COPY_LOCATION')
    c.target, c.subtarget = arm, f'MCH-foot_ballpos_{s}'
    c = toe_parent.constraints.new('COPY_ROTATION')
    c.target, c.subtarget = arm, f'IK_ankle_{s}'
    c.target_space = c.owner_space = 'LOCAL'
    c = arm.pose.bones[f'ball_{s}'].constraints.new('COPY_ROTATION')
    c.name = 'IK toe'
    c.target, c.subtarget = arm, f'IK_toe_{s}'
    influence_driver(c, prop)


for s, (lname, limb, a_, b_, c_, ik_name, _dist) in LIMBS:
    end, upper, lower, target, pole, prop = (f'{c_}_{s}', f'{a_}_{s}', f'{b_}_{s}', f'{ik_name}_{s}', f'pole_{limb}_{s}',
                                             f'ik_{lname}_{s}')
    eff = arm.pose.bones['IKC-' + end]
    eff.lock_ik_x = eff.lock_ik_y = eff.lock_ik_z = True
    build_reach(lname, s, end, (upper, lower))
    ik = eff.constraints.new('IK')
    ik.target = arm
    ik.subtarget = 'IKS-' + end
    ik.pole_target = arm
    ik.pole_subtarget = pole
    ik.chain_count = 3
    chain = ['IKC-' + upper, 'IKC-' + lower]
    def pole_error(a):
        ik.pole_angle = math.radians(a)
        return chain_error(chain)
    fine = min(range(-180, 180, 2), key=pole_error)
    fine, step = min((fine + x * 0.25 for x in range(-8, 9)), key=pole_error), 0.25
    # the twist can swing many times faster than the pole angle (the Walker's arms: 17x), so narrow down further while
    # it is still off; below that the solver's own noise would pull a clean 90 deg off
    while step > 0.0005 and pole_error(fine) > math.radians(0.0005):
        step /= 8
        fine = min((fine + x * step for x in range(-8, 9)), key=pole_error)
    ik.pole_angle = math.radians(fine)
    err = chain_error(chain)
    print(f'IK {end}: pole angle {fine:.3f} deg, rest error {math.degrees(err):.3f} deg')
    if err > math.radians(1.0):
        print(f'WARNING: IK {end} does not reproduce the rest pose')
    for n in (upper, lower):
        tw = arm.pose.bones['IK_tweak_' + n]
        c = tw.constraints.new('COPY_TRANSFORMS')
        c.name = 'IK'
        c.target = arm
        c.subtarget = 'IKC-' + n
        c.target_space = c.owner_space = 'LOCAL'
        c.mix_mode = 'BEFORE_FULL'
        tw.lock_location = tw.lock_scale = (True, True, True)
        c = arm.pose.bones[n].constraints.new('COPY_TRANSFORMS')
        c.name = 'IK'
        c.target = arm
        c.subtarget = 'MCH-' + n
        influence_driver(c, prop)
    rot_src = f'MCH-foot_ankle_{s}' if lname == 'leg' and s in FEET else target
    cr = arm.pose.bones[end].constraints.new('COPY_ROTATION')
    cr.name = 'IK rotation'
    cr.target = arm
    cr.subtarget = rot_src
    influence_driver(cr, prop)
    # a stretched forearm/shin would otherwise scale the hand/foot it parents
    cs = arm.pose.bones[end].constraints.new('COPY_SCALE')
    cs.name = 'IK scale'
    cs.target = arm
    cs.subtarget = rot_src
    influence_driver(cs, prop)
    if lname == 'leg' and s in FEET:
        build_foot_roll(s, prop)
    # the end bone's own location offset is already in the chain (IKC-<end>), so it sits on the chain end
    cl = arm.pose.bones[end].constraints.new('COPY_LOCATION')
    cl.name = 'IK location'
    cl.target = arm
    cl.subtarget = 'MCH-' + end
    influence_driver(cl, prop)
    for n in (upper, lower, end):
        to_ikc = rest['IKC-' + n].to_3x3().inverted() @ rest[n].to_3x3()
        for i in range(3):
            d = arm.pose.bones['IKC-' + n].driver_add('location', i).driver
            d.type = 'SCRIPTED'
            for k in range(3):
                v = d.variables.new()
                v.name = 'xyz'[k]
                v.type = 'SINGLE_PROP'
                v.targets[0].id_type = 'OBJECT'
                v.targets[0].id = arm
                v.targets[0].data_path = f'pose.bones["{n}"].location[{k}]'
            d.expression = ' + '.join(f'{to_ikc[i][k]:.9f} * {"xyz"[k]}' for k in range(3))
    c = arm.pose.bones['IKT-' + end].constraints.new('COPY_TRANSFORMS')
    c.target = arm
    c.subtarget = 'IKC-' + end
    c.target_space = c.owner_space = 'LOCAL'

# only the active mode's limb controls are shown; pose bone visibility is on Bone before 5.0
POSE_HIDE = 'hide' in bpy.types.PoseBone.bl_rna.properties
for s, (lname, limb, a_, b_, c_, ik_name, _dist) in LIMBS:
    fk = (a_, b_, c_)
    ik_bones = (ik_name, f'pole_{limb}', f'IK_tweak_{a_}', f'IK_tweak_{b_}')
    if lname == 'leg' and s in FEET:
        fk += ('ball',)
        ik_bones += ('IK_heel', 'IK_toe', 'IK_ankle')
    for names, expr in ((fk, 'ik > 0.5'), (ik_bones, 'ik < 0.5')):
        for n in names:
            d = (arm.driver_add(f'pose.bones["{n}_{s}"].hide') if POSE_HIDE else
                 arm.data.driver_add(f'bones["{n}_{s}"].hide')).driver
            d.type = 'SCRIPTED'
            v = d.variables.new()
            v.name = 'ik'
            v.type = 'SINGLE_PROP'
            v.targets[0].id_type = 'OBJECT'
            v.targets[0].id = arm
            v.targets[0].data_path = f'["ik_{lname}_{s}"]'
            d.expression = expr

# torso, isolation, parent switching

if HAS_TORSO:
    follow_basis('MCH-pelvis_hips', 'pelvis')
    follow_basis('MCH-pelvis_body', 'pelvis')
    follow_basis('MCH-spine_0', 'spine_0')
    for n, src in (('pelvis', 'MCH-pelvis_hips'), ('spine_0', 'MCH-spine_0')):
        c = arm.pose.bones[n].constraints.new('COPY_TRANSFORMS')
        c.name = 'Torso'
        c.target, c.subtarget = arm, src
        arm.pose.bones[n].constraints.move(len(arm.pose.bones[n].constraints) - 1, 0)
    for n in ('torso', 'hips'):
        arm.pose.bones[n].lock_scale = (True, True, True)
    arm.pose.bones['hips'].lock_location = (True, True, True)
if HAS_CHEST:
    chest = arm.pose.bones['chest']
    chest.lock_location = chest.lock_scale = (True, True, True)
    for n in SPINE:
        # each spine bone turns by a third of the chest's turn, about the same axis
        c = arm.pose.bones[n].constraints.new('COPY_ROTATION')
        c.name = 'Chest'
        c.target, c.subtarget = arm, 'chest'
        c.target_space, c.owner_space = 'LOCAL_OWNER_ORIENT', 'LOCAL'
        c.mix_mode = 'BEFORE'
        c.influence = 1 / len(SPINE)
for prop, n in ISOLATE.items():
    arm[prop] = 1.0
    what = n.split('_')[0]
    arm.id_properties_ui(prop).update(min=0, max=1, soft_min=0, soft_max=1,
                                      description=f'1: the {what} follows the body, 0: it keeps its own angle')
    follow_basis(f'MCH-{n}_iso', n)
    c = arm.pose.bones[n].constraints.new('COPY_ROTATION')
    c.name = 'Isolate'
    c.target, c.subtarget = arm, f'MCH-{n}_iso'
    expr_driver(c, 'influence', None, '1 - f', props=[('f', f'["{prop}"]')])
    arm.pose.bones[n].constraints.move(len(arm.pose.bones[n].constraints) - 1, 0)
if EXTRA_SPACE:
    c = arm.pose.bones[EXTRA_SPACE].constraints.new('COPY_LOCATION')
    c.target, c.subtarget = arm, ROOT
for ctrl, opts in PARENTS.items():
    prop = ctrl + '_parent'
    arm[prop] = 0
    arm.id_properties_ui(prop).update(min=0, max=len(opts) - 1, description=' / '.join(lbl for lbl, _ in opts))
    c = arm.pose.bones['MCH-parent_' + ctrl].constraints.new('ARMATURE')
    c.name = 'Parent'
    for i, (_lbl, b) in enumerate(opts):
        t = c.targets.new()
        t.target, t.subtarget = arm, b
        expr_driver(t, 'weight', None, f'p == {i}', props=[('p', f'["{prop}"]')])
arm['limb_length'] = IK_LEN
arm['limbs'] = list(dict.fromkeys(d[0] for _s, d in LIMBS))
arm['limb_scale'] = {d[0]: limb_scale(d[0]) for _s, d in LIMBS if rider_of(d[0])}
arm['riders'] = {r: v['scale'] for r, v in RIDERS.items()}
arm['parent_options'] = {ctrl: [lbl for lbl, _ in opts] for ctrl, opts in PARENTS.items()}
arm['isolate'] = ISOLATE

# twist constraints

# TW-src (child of TW-ref) copies TW-fol, so its local rotation is the source bone's rotation relative to
# the frame bone, in a limb-aligned frame. The twist is applied about the limb axis of the twist bone's own
# parent (upper arm/thigh: the source itself; forearm: the frame bone), through a custom space.
for src in {t[2] for t in TWISTS}:
    c = arm.pose.bones[f'TW-src-{src}'].constraints.new('COPY_TRANSFORMS')
    c.target = arm
    c.subtarget = f'TW-fol-{src}'
for tw, w, src, frame, a, b_ in TWISTS:
    tw_parent = arm.data.bones[tw].parent.name
    if tw_parent not in (src, frame):
        print('skipping twist bone with an unexpected parent', tw, tw_parent)
        continue
    c = arm.pose.bones[tw].constraints.new('TRANSFORM')
    c.name = 'Twist'
    c.target = arm
    c.subtarget = f'TW-src-{src}'
    c.space_object = arm
    c.space_subtarget = f'TW-fol-{src}' if tw_parent == src else f'TW-ref-{src}'
    c.target_space = 'LOCAL'
    c.owner_space = 'CUSTOM'
    c.map_from = 'ROTATION'
    c.from_rotation_mode = 'SWING_TWIST_Y'
    c.from_min_y_rot, c.from_max_y_rot = -math.pi, math.pi
    c.map_to = 'ROTATION'
    c.map_to_x_from, c.map_to_y_from, c.map_to_z_from = 'X', 'Y', 'Z'
    c.to_min_y_rot, c.to_max_y_rot = -math.pi * w, math.pi * w
    c.mix_mode_rot = 'BEFORE'
    c.to_euler_order = 'YXZ'

def baked_twists(cb):
    """Twist bones a clip bakes a twist into. Since the 2026-11-06 update most of Solomon's and Sinclair's clips key
    their twist bones at rest (the game twists them at runtime), which isn't a twist to fit to."""
    rest = {}
    for fc in cb.fcurves:
        if '_TWIST' in fc.data_path and fc.data_path.endswith('rotation_quaternion'):
            b = fc.data_path.split('"')[1]
            want = 1.0 if fc.array_index == 0 else 0.0
            rest[b] = rest.get(b, True) and all(abs(k.co[1] - want) < 1e-5 for k in fc.keyframe_points)
    return {fc.data_path.split('"')[1] for fc in cb.fcurves if '_TWIST' in fc.data_path} - {b for b, r in rest.items() if r}


def fit_twists():
    """Twist bones with a TiltTwist constraint in the vmdl use its weight: the game evaluates it at runtime, over
    whatever the clips have baked (which for some heroes is not twisted at all). The others get the weight that
    best reproduces the twist baked into a few of the hero's clips."""
    tws = [t[0] for t in TWISTS if 'Twist' in arm.pose.bones[t[0]].constraints and t[0] not in GAME_TWIST]
    # Sinclair's upper arm twist bones are weightless and the clips swing them off the arm instead of twisting
    weighted = set()
    for o in bpy.data.objects:
        if o.type == 'MESH':
            names = {g.index: g.name for g in o.vertex_groups if g.name in tws}
            weighted |= {names[g.group] for v in o.data.vertices for g in v.groups if g.group in names and g.weight > 0}
    for b in [b for b in tws if b not in weighted]:
        print(f'twist {b}: deforms nothing, not fitted')
        RIGDATA.get('twists', {}).pop(b, None)
    tws = [b for b in tws if b in weighted]
    for t in TWISTS:
        if t[0] in GAME_TWIST:
            print(f'twist {t[0]}: weight {t[1]:+.3f} from the game')
    if tws and not HAVE_CLIPS:
        saved = RIGDATA.get('twists', {})
        for b in tws:
            if b in saved:
                c = arm.pose.bones[b].constraints['Twist']
                c.to_min_y_rot, c.to_max_y_rot = -math.pi * saved[b], math.pi * saved[b]
                print(f'twist {b}: weight {saved[b]:+.3f} saved')
        arm['twist_fitted'] = RIGDATA.get('twist_fitted', [])
        return
    if not tws:
        return
    with bpy.data.libraries.load(hero.anims_blend) as (src, dst):
        pref = ['game_out_of_combat_run_n', 'game_ui_hero_select', 'game_out_of_combat_stand_idle', 'game_jump_ground',
                'game_out_of_combat_sprint_n', 'game_primary_run_n', 'game_weapon_run_n', 'game_item_run_n']
        dst.actions = [n for n in pref if n in src.actions] or sorted(src.actions)[:4]
    clips = list(dst.actions)
    baked = lambda a: baked_twists(a.layers[0].strips[0].channelbags[0]) & set(tws)
    if not any(baked(a) for a in clips):
        # none of the usual clips bake a twist (Yamato's): look through the rest for a few that do
        for a in clips:
            bpy.data.actions.remove(a)
        with bpy.data.libraries.load(hero.anims_blend) as (src, dst):
            dst.actions = list(src.actions)
        clips = [a for a in dst.actions if baked(a)][:6]
        for a in [a for a in dst.actions if a not in clips]:
            bpy.data.actions.remove(a)
        print('twist fit clips', [a.name for a in clips])
    pbs = arm.pose.bones
    mods = [m for o in bpy.data.objects if o.type == 'MESH' for m in o.modifiers if m.type == 'ARMATURE' and m.show_viewport]
    for m in mods:
        m.show_viewport = False
    props = {p: arm[p] for p in arm.keys() if p.startswith('ik_')}
    for p in props:
        arm[p] = 0.0
    arm.animation_data_create()
    sc = bpy.context.scene
    samples = []
    for a in clips:
        f0, f1 = a.frame_range
        cb = a.layers[0].strips[0].channelbags[0]
        keyed = baked_twists(cb)
        for k in range(6):
            samples.append((a, f0 + (f1 - f0) * k / 5, keyed))
    game = []
    for a, f, keyed in samples:
        arm.animation_data.action = a
        arm.animation_data.action_slot = a.slots[0]
        for b in tws:
            pbs[b].constraints['Twist'].mute = True
        sc.frame_set(int(f), subframe=f % 1)
        game.append({b: pbs[b].matrix.to_quaternion() for b in tws if b in keyed})
    for a in clips:
        for fc in a.layers[0].strips[0].channelbags[0].fcurves:
            if '_TWIST' in fc.data_path:
                fc.mute = True
    for b in tws:
        pbs[b].constraints['Twist'].mute = False
        pbs[b].rotation_quaternion = (1, 0, 0, 0)
        pbs[b].location = (0, 0, 0)
    weights = sorted({x / 8 for x in range(-12, 13)} | {t[1] for t in TWISTS})
    err = {b: [0.0] * len(weights) for b in tws}
    for wi, w in enumerate(weights):
        for b in tws:
            c = pbs[b].constraints['Twist']
            c.to_min_y_rot, c.to_max_y_rot = -math.pi * w, math.pi * w
        for (a, f, _), g in zip(samples, game):
            arm.animation_data.action = a
            arm.animation_data.action_slot = a.slots[0]
            sc.frame_set(int(f), subframe=f % 1)
            for b, q in g.items():
                d = q.rotation_difference(pbs[b].matrix.to_quaternion()).angle
                err[b][wi] += min(d, 2 * math.pi - d)
    base = {t[0]: t[1] for t in TWISTS}
    fitted = []
    for b in tws:
        n = sum(b in g for g in game)
        c = pbs[b].constraints['Twist']
        w = base[b]
        msg = 'no baked twist in the clips'
        if n:
            w = weights[min(range(len(weights)), key=lambda i: err[b][i])]
            msg = f'mean error {math.degrees(err[b][weights.index(w)] / n):.2f} deg vs baked clips'
            fitted.append(b)
        c.to_min_y_rot, c.to_max_y_rot = -math.pi * w, math.pi * w
        RIGDATA.setdefault('twists', {})[b] = w
        print(f'twist {b}: weight {w:+.3f} fitted, {msg}')
    arm.animation_data.action = None
    for a in clips:
        bpy.data.actions.remove(a)
    for p, v in props.items():
        arm[p] = v
    for b in pbs:
        b.location = (0, 0, 0)
        b.rotation_quaternion = (1, 0, 0, 0)
        b.rotation_euler = (0, 0, 0)
        b.scale = (1, 1, 1)
    for m in mods:
        m.show_viewport = True
    sc.frame_set(0)
    arm['twist_fitted'] = fitted
    RIGDATA['twist_fitted'] = fitted


fit_twists()


def prop_widget(bone):
    """Box around the rest-pose vertices skinned to the prop's bones."""
    names = set(descendants(bone)) - PROP_CHAIN_BONES
    pts = []
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.hide_viewport or o.name.startswith('WGT-'):
            continue
        groups = {g.index for g in o.vertex_groups if g.name in names}
        if groups:
            pts += [o.matrix_world @ v.co for v in o.data.vertices if any(g.group in groups and g.weight > 0.3 for g in v.groups)]
    if not pts:
        return
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    widget(bone, box((lo + hi) / 2, (hi - lo) / 2 + Vector((0.01, 0.01, 0.01))), 2.5)


def chc_follow(names, kind='CHC-'):
    """CHC-<bone> takes its deform bone's keyed rotation and location, so IK starts from the clip's shape."""
    for n in names:
        # CHC basis = O^-1 @ deform basis @ O, with O the (rotation-only) rest offset between the two bones
        o = (rest[n].to_3x3().inverted() @ rest[kind + n].to_3x3()).to_quaternion()
        oi = o.inverted()
        # columns: the conjugated quaternion for each unit input component
        basis = [oi @ Quaternion(e) @ o for e in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]
        to_chc = rest[kind + n].to_3x3().inverted() @ rest[n].to_3x3()
        for prop_name, size, coef in (('rotation_quaternion', 4, lambda i, k: basis[k][i]),
                                      ('location', 3, lambda i, k: to_chc[i][k])):
            for i in range(size):
                d = arm.pose.bones[kind + n].driver_add(prop_name, i).driver
                d.type = 'SCRIPTED'
                names_ = 'wxyz' if size == 4 else 'xyz'
                for k in range(size):
                    v = d.variables.new()
                    v.name = names_[k]
                    v.type = 'SINGLE_PROP'
                    v.targets[0].id_type = 'OBJECT'
                    v.targets[0].id = arm
                    v.targets[0].data_path = f'pose.bones["{n}"].{prop_name}[{k}]'
                d.expression = ' + '.join(f'{coef(i, k):.9f} * {names_[k]}' for k in range(size))


def hold_con(bone, name, target, inverse, prop):
    """bone rides target (inverse at rest) as prop goes to 1, through its MCH-hold_ parent when it has one."""
    owner = arm.pose.bones[f'MCH-hold_{bone}' if bone in HOLD_PARENTS else bone]
    c = owner.constraints.new('CHILD_OF')
    c.name = name
    c.target = arm
    c.subtarget = target
    c.inverse_matrix = inverse
    if bone not in HOLD_PARENTS:
        influence_driver(c, prop)
        return
    off = owner.constraints.new('COPY_TRANSFORMS')
    off.name = name + ' off'
    off.target = arm
    off.subtarget = HOLD_PARENTS[bone]
    expr_driver(off, 'influence', None, '1 - h', props=[('h', f'["{prop}"]')])
    local = arm.pose.bones[f'MCH-local_{bone}'].constraints.new('COPY_TRANSFORMS')
    local.name = name
    local.target, local.subtarget = arm, f'MCH-frame_{bone}'
    # in local space a Copy Transforms takes the target's matrix as is (no conversion between the two bones), so the
    # target is MCH-local, which has the bone's own parent and rest: the bone's world is MCH-frame's @ its keys
    own = arm.pose.bones[bone].constraints.new('COPY_TRANSFORMS')
    own.name = name
    own.target, own.subtarget = arm, f'MCH-local_{bone}'
    own.target_space = own.owner_space = 'LOCAL'
    own.mix_mode = 'BEFORE_FULL'


for prop in PROPS:
    prop_widget(prop['bone'])
if FOLLOWS:
    arm['prop_follow'] = 1.0
    arm.id_properties_ui('prop_follow').update(min=0, max=1, soft_min=0, soft_max=1,
                                               description='Props ride the body (game clips place them themselves)')
for prop in FOLLOWS:
    hold_con(prop['bone'], 'Prop follow', prop['follow'], rest[prop['follow']].inverted(), 'prop_follow')
if PROP_CHAINS:
    arm['prop_chain'] = 1.0
    arm.id_properties_ui('prop_chain').update(min=0, max=1, soft_min=0, soft_max=1,
                                              description='Keep the chain attached to the held prop')
for prop, _ in PROP_CHAINS:
    chain = prop['chain']
    for n in chain:
        pbn = arm.pose.bones[n]
        c = pbn.constraints.new('COPY_TRANSFORMS')
        c.name = 'Prop chain'
        c.target = arm
        c.subtarget = 'MCH-' + n
        influence_driver(c, 'prop_chain')
        pbn.constraints.move(len(pbn.constraints) - 1, 0)
    chc_follow(chain + [prop['chain_end']])
    eff = arm.pose.bones['CHC-' + prop['chain_end']]
    eff.lock_ik_x = eff.lock_ik_y = eff.lock_ik_z = True
    ik = eff.constraints.new('IK')
    ik.target = arm
    ik.subtarget = 'ANC-' + prop['chain_end']
    ik.chain_count = len(chain) + 1
for pre, chain, end in TAILS:
    ik_prop = 'ik_' + pre
    arm[ik_prop] = 1.0
    arm.id_properties_ui(ik_prop).update(min=0, max=1, soft_min=0, soft_max=1,
                                         description='Move the box at the tip to bend the tail')
    for n in chain:
        pbn = arm.pose.bones[n]
        c = pbn.constraints.new('COPY_TRANSFORMS')
        c.name = 'IK'
        c.target = arm
        c.subtarget = 'MCH-' + n
        influence_driver(c, ik_prop)
        arm.pose.bones['MCH-' + n].lock_ik_x = arm.pose.bones['MCH-' + n].lock_ik_y = True
        arm.pose.bones['MCH-' + n].lock_ik_z = True
    chc_follow(chain + [end])
    chc_follow(chain + [end], 'TFK-')
    eff = arm.pose.bones['CHC-' + end]
    eff.lock_ik_x = eff.lock_ik_y = eff.lock_ik_z = True
    ik = eff.constraints.new('IK')
    ik.target = arm
    ik.subtarget = 'IK_' + pre
    ik.chain_count = 2 * len(chain) + 1
    # stretch: with the box past the tail's reach, every link lengthens by the same share. The link's scale is along
    # it, and MCH-* take it on (sheared, as the deform bones' axes are across the link), so the deform bones copying
    # them stretch the skin lengthwise only. The next link takes none of it, only its own. The distance is measured
    # from TFK-*, whose root sits on CHC-*'s, as CHC-* reading its own scale's effect would be a cycle
    stretch = 'stretch_' + pre
    arm[stretch] = 0.0
    arm.id_properties_ui(stretch).update(min=0, max=1, soft_min=0, soft_max=1,
                                         description='Let the tail stretch past its length to reach the box')
    length = sum((hpos[b] - hpos[a]).length for a, b in zip(chain, chain[1:] + [end]))

    def tail_vars(d, root='TFK-' + chain[0], ctrl='IK_' + pre):
        v = d.variables.new()
        v.name, v.type = 'd', 'LOC_DIFF'
        for t, b in zip(v.targets, (root, ctrl)):
            t.id, t.bone_target = arm, b
        v = d.variables.new()
        v.name, v.type = 'sc', 'TRANSFORMS'
        v.targets[0].id = arm
        v.targets[0].transform_type = 'SCALE_Y'
        v.targets[0].transform_space = 'WORLD_SPACE'
    for k, n in enumerate(chain + [end]):
        if k:
            arm.data.bones['CHC-' + n].inherit_scale = 'NONE'
        if n != end:
            expr_driver(arm.pose.bones['CHC-' + n], 'scale', 1, f'1 + st * max(d / sc / {length:.6f} - 1, 0)',
                        props=[('st', f'["{stretch}"]')], setup=tail_vars)
    r = skin_radius(chain[-1], 0.02 * SCALE) * 1.2
    widget('IK_' + pre, box(hpos[end], Vector((r, r, r))), 2.5)
arm['tails'] = [t[0] for t in TAILS]
if WEAPON_HOLD and hero.cfg.get('hold_arm') and WEAPON_HOLD[0].startswith('hand_'):
    # heroes.json "hold_arm": the grip hand's IK control starts where the idle has the hand, from the clavicle, so the
    # weapon is held as in game (Rat King's gun level at his chest) instead of hanging off the rest arm. "root" keeps the
    # idle's hand as is: Silver's aim idle leans and turns her chest, so from the upright clavicle the gun pointed up
    # "hold_offhand": the other hand goes to its idle place too (Venator raises the pistol riding hand_L with the gun)
    hand, hand_at, _ = WEAPON_HOLD
    held_by = {hand: hand_at}
    other = 'hand_' + ('L' if hand[-1] == 'R' else 'R')
    if hero.cfg.get('hold_offhand') and other in WEAPON_IDLE and f'IK_{other}' in arm.data.bones:
        held_by[other] = WEAPON_IDLE[other]
    for hand, hand_at in held_by.items():
        clav = f'clavicle_{hand[-1]}'
        at = hand_at if hero.cfg['hold_arm'] == 'root' else (
            rest[clav] @ WEAPON_IDLE[clav].inverted() @ hand_at if clav in WEAPON_IDLE else None)
        if at is not None:
            m = arm.data.bones[f'IK_{hand}'].matrix_local.inverted() @ at
            PROP_POSE[f'IK_{hand}'] = [*m.to_translation(), *m.to_quaternion(), *m.to_scale()]
            print(f'hold_arm: IK_{hand} moved {(at.translation - rest[hand].translation).length:.2f} m to the idle hold')
            # the elbow bends the way the idle's does: with the rest pole Venator's raised elbows stuck out sideways
            side = hand[-1]
            upper, lower, pole = f'arm_upper_{side}', f'arm_lower_{side}', f'pole_elbow_{side}'
            if upper in WEAPON_IDLE and lower in WEAPON_IDLE and pole in arm.data.bones:
                to_rest = at @ hand_at.inverted()
                pa, pb_ = (to_rest @ WEAPON_IDLE[n].translation for n in (upper, lower))
                pc = at.translation
                t = (pb_ - pa).dot(pc - pa) / (pc - pa).length_squared
                off = pb_ - (pa + (pc - pa) * t)
                if off.length > 1e-3:
                    pm = arm.data.bones[pole].matrix_local
                    dist = (pm.translation - rest[lower].translation).length
                    m = pm.inverted() @ Matrix.Translation(pb_ + off.normalized() * dist) @ pm.to_3x3().to_4x4()
                    PROP_POSE[pole] = [*m.to_translation(), *m.to_quaternion(), *m.to_scale()]
        else:
            print('WARNING: hold_arm needs the idle clavicle (rebuild with the clips)')
arm['prop_pose'] = PROP_POSE
if IDLE_POSE:
    arm['idle_pose'] = IDLE_POSE['bones']
    arm['idle_clip'] = IDLE_POSE['clip']
    if WEAPON_HOLD and WEAPON_HOLD[0].startswith('hand_'):
        # the game IKs the hand onto the weapon, so the clip's own hand can be far off it (McGinnis' by 0.1 m and
        # turned round): in the idle pose the grip hand goes where the hold has it
        arm['idle_grip'] = {WEAPON_HOLD[0]: [x for r in WEAPON_HOLD[1] for x in r]}
for b, v in PROP_POSE.items():
    # rigdata saved from the game's skeleton can name bones a mod's model lacks
    pbn = arm.pose.bones.get(b)
    if pbn is None:
        continue
    pbn.location, pbn.rotation_quaternion, pbn.scale = v[0:3], v[3:7], v[7:10]
if WEAPON_HOLD:
    hand, grip_idle, weapon_idle = WEAPON_HOLD
    bpy.context.view_layer.update()
    pivot = arm.pose.bones['weaponPivot']
    arm['weapon_hold'] = 1.0
    arm['weapon_anchor'] = hand
    what = 'in the hand' if hand.startswith('hand_') else 'with the body'
    arm.id_properties_ui('weapon_hold').update(min=0, max=1, soft_min=0, soft_max=1,
                                               description=f'Keep the weapon {what} (game clips place it themselves)')
    space = arm.pose.bones['MCH-weapon_space'].constraints.new('ARMATURE')
    space.name = 'Parent'
    prop = 'weaponPivot_parent'
    arm[prop] = 0
    arm.id_properties_ui(prop).update(min=0, max=len(WEAPON_PARENTS) - 1,
                                      description=' / '.join(lbl for lbl, _ in WEAPON_PARENTS))
    for i, (_lbl, b) in enumerate(WEAPON_PARENTS):
        t = space.targets.new()
        t.target, t.subtarget = arm, b
        expr_driver(t, 'weight', None, f'p == {i}', props=[('p', f'["{prop}"]')])
    arm['parent_options'] = {**arm['parent_options'].to_dict(), 'weaponPivot': [lbl for lbl, _ in WEAPON_PARENTS]}
    # MCH-weapon_space is the hand at rest, and the hand goes where its socket meets the grip. pivot.matrix is taken
    # before its MCH-hold_ parent has constraints, so it is the pivot's pose relative to that parent's rest
    weapon_in_pivot = rest['weaponPivot'].inverted() @ rest['weapon']
    hold_con('weaponPivot', 'Weapon hold', 'MCH-weapon_space',
             grip_idle.inverted() @ weapon_idle @ weapon_in_pivot.inverted() @ pivot.matrix.inverted(), 'weapon_hold')


def mech_con(bone, kind, target, prop, axis_to=None):
    c = arm.pose.bones[bone].constraints.new(kind)
    c.name = 'Mech'
    c.target = arm
    c.subtarget = target
    if axis_to is not None:
        c.track_axis = track_axis(rest[bone], axis_to - hpos[bone])[0]
    influence_driver(c, prop)
    return c


CLIP_OFF = ['weapon_hold'] if WEAPON_HOLD else []
CLIP_OFF += ['prop_follow'] if FOLLOWS else []
if MECH_LEGS:
    arm['mech_ik'] = 1.0
    arm.id_properties_ui('mech_ik').update(min=0, max=1, soft_min=0, soft_max=1,
                                           description='Feet, knees and pistons follow the controls (game clips pose '
                                                       'the legs themselves)')
    arm['mech_legs'] = MECH_LEGS
    CLIP_OFF.append('mech_ik')
    for leg in MECH_LEGS:
        knee = hpos[f'piston_knee_position_{leg}']
        mech_con(f'ankle_{leg}', 'COPY_TRANSFORMS', f'MCH-ankle_{leg}', 'mech_ik')
        mech_con(f'reverse_ankle_{leg}', 'DAMPED_TRACK', f'pole_knee_{leg}', 'mech_ik', knee)
        mech_con(f'piston_hip_position_{leg}', 'DAMPED_TRACK', f'MCH-knee_{leg}', 'mech_ik', knee)
        mech_con(f'piston_knee_position_{leg}', 'COPY_LOCATION', f'MCH-knee_{leg}', 'mech_ik')
        foot = [hpos[c.name] for c in B[f'ankle_{leg}'].children_recursive if c.name.startswith(('toe', 'heel'))]
        a = hpos[f'ankle_{leg}']
        half = max([abs(p.x - a.x) for p in foot] + [abs(p.y - a.y) for p in foot] + [0.3 * SCALE]) * 1.2
        widget(f'IK_foot_{leg}', box(Vector((a.x, a.y, 0.02 * SCALE)), Vector((half, half, 0.02 * SCALE))), 2.5)
        widget(f'pole_knee_{leg}', diamond(rest[f'pole_knee_{leg}'].translation, 0.12 * SCALE), 2)
if MECH_TURRET:
    arm['turret_aim'] = 1.0
    arm.id_properties_ui('turret_aim').update(min=0, max=1, soft_min=0, soft_max=1,
                                              description='The turret points at its target')
    CLIP_OFF.append('turret_aim')
    mech_con(MECH_TURRET, 'DAMPED_TRACK', 'IK_turret', 'turret_aim', rest['IK_turret'].translation)
    widget('IK_turret', circle(rest['IK_turret'].translation, FWD, 0.25 * SCALE), 2.5)
arm['clip_off'] = CLIP_OFF

# physics: each simulated bone gets its baked offset from PHYS-<bone> on top of the animation

arm['physics'] = 1.0
arm.id_properties_ui('physics').update(min=0, max=1, soft_min=0, soft_max=1,
                                       description='Mix of the baked secondary motion (hair, cloth)')
phys_cfg = {'chains': [], 'capsules': []}
for c in PHYS_CHAINS:
    js = c['joints']
    for j in js[:-1]:
        pb = arm.pose.bones[j['bone']]
        con = pb.constraints.new('COPY_ROTATION')
        con.name = 'Physics'
        con.target = arm
        con.subtarget = 'PHYS-' + j['bone']
        con.target_space = con.owner_space = 'LOCAL'
        con.mix_mode = 'AFTER'
        influence_driver(con, 'physics')
        arm.pose.bones['PHYS-' + j['bone']].rotation_mode = 'QUATERNION'
    phys_cfg['chains'].append({'name': c['name'], 'joints': js})
# tails: the physics rides the IK chains (MCH-*, TFP-*), and the IK copy, which already holds it, goes last
TAIL_PHYS = {(kind, n) for _pre, chain, _end in TAILS for n in chain for kind in ('MCH-', 'TFP-')
             if 'PHYS-' + n in arm.pose.bones}
for kind, n in sorted(TAIL_PHYS):
    con = arm.pose.bones[kind + n].constraints.new('COPY_ROTATION')
    con.name = 'Physics'
    con.target = arm
    con.subtarget = 'PHYS-' + n
    con.target_space = con.owner_space = 'LOCAL'
    con.mix_mode = 'AFTER'
    influence_driver(con, 'physics')
for _pre, chain, _end in TAILS:
    for n in chain:
        cons = arm.pose.bones[n].constraints
        cons.move(cons.find('IK'), len(cons) - 1)
for nd in CLOTH_BONES:
    pb = arm.pose.bones[nd['name']]
    con = pb.constraints.new('ARMATURE')
    con.name = 'Cloth Follow'
    tot = sum(nd['follow'].values())
    for b, w in nd['follow'].items():
        t = con.targets.new()
        t.target, t.subtarget, t.weight = arm, b, w / tot
    con = pb.constraints.new('COPY_LOCATION')
    con.name = 'Physics'
    con.target, con.subtarget = arm, 'PHYS-' + nd['name']
    con.use_offset = True
    con.target_space, con.owner_space = 'LOCAL', 'POSE'
    influence_driver(con, 'physics')
phys_cfg['cloth'] = CLOTH if CLOTH_BONES else {'nodes': [], 'rods': []}
for cap in GAMERIG['capsules']:
    if cap['bone'] not in rest:
        continue
    inv = rest[cap['bone']].inverted()
    phys_cfg['capsules'].append({'bone': cap['bone'], 'p0': list(inv @ Vector(cap['p0'])),
                                 'p1': list(inv @ Vector(cap['p1'])), 'r0': cap['r0'], 'r1': cap['r1']})
txt = bpy.data.texts.new('dlrig_physics.json')
txt.write(json.dumps(phys_cfg))

HAND_POSES, reports = hands.hand_poses(arm, [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_viewport],
                                      hero.cfg.get('hands'))
for r in reports:
    print('hand', *r)
if WEAPON_FINGERS:
    HAND_POSES['Weapon'] = WEAPON_FINGERS

# bodygroups: the game's mesh switches (Rat King's banner and sewer lid, his gun's ammo, his guard rats) as
# bodygroup_<group> properties, 0 the game's default unless heroes.json "body_group_defaults" names another choice
# (Baba's teapot on the ground as on the hero select screen). A mesh shows when each group that lists it has it in
# its choice.
BODY_GROUPS = bodygroups.body_groups(open(hero.vmdl).read()) if os.path.exists(hero.vmdl) else []
# a group whose choices differ only in meshes the build drops (Violet's jar) switches nothing
HAVE_MESHES = {o.name for o in bpy.data.objects if o.type == 'MESH'}
BODY_GROUPS = [(g, ch) for g, ch in BODY_GROUPS
               if len({frozenset(hero.rename.get(m, m) for m in ms) & HAVE_MESHES for _c, ms in ch}) > 1]
arm['body_groups'] = {g: [c for c, _ in choices] for g, choices in BODY_GROUPS}
# named combinations of groups (heroes.json "part_sets": Bebop's arm as hand, gun or bare forearm)
arm['part_sets'] = {k: v for k, v in hero.cfg.get('part_sets', {}).items()
                    if all(g in arm['body_groups'] for o in v.values() for g in o)}
arm['bodygroup_defaults'] = {}
for gi, (g, choices) in enumerate(BODY_GROUPS):
    want = hero.cfg.get('body_group_defaults', {}).get(g)
    default = [c for c, _ in choices].index(want) if want else 0
    arm[f'bodygroup_{g}'] = arm['bodygroup_defaults'][g] = default
    arm.id_properties_ui(f'bodygroup_{g}').update(min=0, max=len(choices) - 1,
                                                  description=' / '.join(c for c, _ in choices))


def group_terms(name):
    terms, props = [], []
    for gi, (g, choices) in enumerate(BODY_GROUPS):
        has = [i for i, (_c, meshes) in enumerate(choices) if name in [hero.rename.get(m, m) for m in meshes]]
        if not has or len(has) == len(choices):
            continue
        terms.append('(' + ' + '.join(f'(g{gi} == {i})' for i in has) + ')')
        props.append((f'g{gi}', f'["bodygroup_{g}"]'))
    return terms, props


def skinned_to(o, names):
    """Mostly skinned to these bones?"""
    idx = {g.index for g in o.vertex_groups if g.name in names}
    if not idx:
        return False
    w = [sum(g.weight for g in v.groups if g.group in idx) for v in o.data.vertices]
    return sum(w) > 0.5 * len(w)


def dominant_verts(o, names):
    idx = {g.index for g in o.vertex_groups if g.name in names}
    return sum(1 for v in o.data.vertices if v.groups and max(v.groups, key=lambda g: g.weight).group in idx)


def on_weapon(o):
    """Mostly skinned to the weapon's bones (its ammo belts)?"""
    return 'weaponPivot' in B and skinned_to(o, set(descendants('weaponPivot')))


# the gun's mesh, the biggest on its bones: its other pieces hide with it (Rat King's ammo belts float without it)
GUN_MESH = None
if BODY_GROUPS:
    guns = [o for o in bpy.data.objects if o.type == 'MESH' and not o.name.startswith('WGT-') and on_weapon(o)]
    gun = max(guns, key=lambda o: len(o.data.vertices), default=None)
    GUN_MESH = gun.name if gun and group_terms(gun.name)[0] else None
for o in bpy.data.objects:
    if o.type != 'MESH' or o.name.startswith('WGT-'):
        continue
    terms, props = group_terms(o.get('split_from', o.name))
    if GUN_MESH and o.name != GUN_MESH and on_weapon(o):
        # not from a group the piece is in itself: Graves' low violence hand is the gun's alternative, not a piece
        for t, p in zip(*group_terms(GUN_MESH)):
            if p not in props:
                terms.append(t)
                props.append(p)
    if not terms:
        continue
    o.hide_set(False)
    for path in ('hide_viewport', 'hide_render'):
        expr_driver(o, path, None, '1 - ' + ' * '.join(terms), props=props)
    print('bodygroup', o.name, ' * '.join(terms))


def hide_with(o, prop):
    """o also hides while prop is 0, on top of a bodygroup driver it may have."""
    o.hide_set(False)
    for path in ('hide_viewport', 'hide_render'):
        fc = o.animation_data and o.animation_data.drivers.find(path)
        if not fc:
            expr_driver(o, path, None, 'show < 0.5', props=[('show', f'["{prop}"]')])
            continue
        d = fc.driver
        prop_var(d, 'show', f'["{prop}"]')
        d.expression = f'max({d.expression}, show < 0.5)'
        assert d.is_simple_expression, d.expression


# Parts toggles: the weapon, held props and heroes.json "parts" (bones whose pieces
# are the part: Billy's bat, Infernus' hat). A part with its own meshes (Rem's pillow) hides by show_part_<key>; one
# inside the body mesh (Billy's bottle) by its bones' scale, as the game's clips do, so clips that show it still do
# (rig['part_bones'])
OWN_MESHES = [o for o in bpy.data.objects if o.type == 'MESH' and not o.name.startswith('WGT-')
              and not o.get('dlrig_extra') and o.find_armature() == arm]
PART_TOGGLES, PART_BONES = {}, {}
# under weaponPivot, or skinned straight to a hand socket (Haze's pistols on weapon_hand_L/R, Kelvin's weapon_bone_R,
# Vindicta's weapon_bone, Pocket's gun_base)
GUN_ROOT = re.compile(r'weaponPivot|weapon_?(hand_[LR]|bone(_[LR])?)|gun_base', re.I)
GUN_BONES = {d for b in B if GUN_ROOT.fullmatch(b.name) for d in descendants(b.name)}
GUNS = [o for o in OWN_MESHES if skinned_to(o, GUN_BONES)]
# also when a bodygroup choice hides the gun: those choices change more (Viscous inflated, Celeste reload_paused,
# Yamato both_sheathed), and every hero gets the same toggle
if GUNS:
    PART_TOGGLES['weapon'] = 'Weapon'
    for o in GUNS:
        hide_with(o, 'show_part_weapon')
    print('part weapon', [o.name for o in GUNS])
for prop in PROPS:
    key = re.sub(r'\W+', '_', prop['bone'])
    names = set(descendants(prop['bone'])) - set(prop.get('chain', [])) - {prop.get('chain_end')}
    PART_TOGGLES[key] = prop.get('name') or prop['bone'].split('_')[0].capitalize()
    obs = [o for o in OWN_MESHES if o not in GUNS and skinned_to(o, names)]
    for o in obs:
        hide_with(o, f'show_part_{key}')
    if not obs:
        # the bones the idle hides, or the prop's own bone
        PART_BONES[key] = sorted(b for b in names if b in PROP_POSE and max(map(abs, PROP_POSE[b][7:10])) < 0.05) \
            or [prop['bone']]
    print('part', key, PART_TOGGLES[key], [o.name for o in obs] or PART_BONES[key])
for part in hero.cfg.get('parts', []):
    key = part['key']
    PART_TOGGLES[key] = part['name']
    names = {d for b in part['bones'] if b in B for d in descendants(b)}
    obs = [o for o in OWN_MESHES if o not in GUNS and skinned_to(o, names)]
    # a piece in the body mesh too (Billy's bat, also on punkgoat_bat_jitter): bone scale hides both. Not when the
    # part was split out of it (heroes.json "split"): what is left there is skin round it (Ivy's wing roots), which
    # bone scale would pinch
    split_out = obs and all(o.get('split_from') for o in obs)
    if not obs or not split_out and any(o not in obs and dominant_verts(o, names) > 50 for o in OWN_MESHES):
        PART_BONES[key] = [b for b in part['bones'] if b in B]
        obs = []
    for o in obs:
        hide_with(o, f'show_part_{key}')
    print('part', key, PART_TOGGLES[key], [o.name for o in obs] or PART_BONES[key])
# a weapon inside the body mesh (Mina, the Doorman, Mo & Krill's rider, the Guardian's staff on its hand socket): its
# bones' scale hides it, unless a part already does (Paige's books are her weapon)
WEAPON_BONES = [b for b in ('weapon', 'rider_weapon_hand_R') if b in B] + [b.name for b in B if GUN_ROOT.fullmatch(b.name)]
for WEAPON_BONE in WEAPON_BONES:
    if 'weapon' in PART_TOGGLES:
        break
    held = set(descendants(WEAPON_BONE))
    if not held & {b for bones in PART_BONES.values() for b in bones} and any(
            dominant_verts(o, held) > 50 for o in OWN_MESHES):
        PART_TOGGLES['weapon'] = 'Weapon'
        PART_BONES['weapon'] = [WEAPON_BONE]
        print('part weapon', [WEAPON_BONE])
for key, label in PART_TOGGLES.items():
    if key not in PART_BONES:
        arm[f'show_part_{key}'] = 1
        arm.id_properties_ui(f'show_part_{key}').update(min=0, max=1, description=f'Show the {label.lower()}')
arm['part_toggles'] = PART_TOGGLES
arm['part_bones'] = PART_BONES

# pose sliders: an action holding the sampled stretch, played by an Action constraint on each bone (after its own
# pose, the default one the stretch starts from, so clips and posing still work) with slider_<name> as the
# constraint's evaluation time
arm['sliders'] = list(SLIDERS)
for sname, deltas in SLIDERS.items():
    if not deltas:
        continue
    key = 'slider_' + re.sub(r'\W+', '_', sname.lower()).strip('_')
    arm[key] = 0.0
    arm.id_properties_ui(key).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description=sname)
    act = bpy.data.actions.new(f'{hero.name} {sname}')
    act.use_fake_user = True
    slot = act.slots.new('OBJECT', arm.name)
    bag = act.layers.new('Layer').strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    for b, mats in deltas.items():
        pbone = arm.pose.bones[b]
        for path, n, get in (('location', 3, lambda m: m.to_translation()),
                             ('rotation_quaternion', 4, lambda m: m.to_quaternion()),
                             ('scale', 3, lambda m: m.to_scale())):
            curves = [bag.fcurves.new(f'pose.bones["{b}"].{path}', index=i) for i in range(n)]
            prev = None
            for fi, m in enumerate(mats):
                v = get(m)
                if path == 'rotation_quaternion' and prev is not None and prev.dot(v) < 0:
                    v = -v
                prev = v if path == 'rotation_quaternion' else None
                for i, fc in enumerate(curves):
                    fc.keyframe_points.insert(fi, v[i], options={'FAST'})
        con = pbone.constraints.new('ACTION')
        con.name = sname
        con.action = act
        con.action_slot = slot
        con.use_eval_time = True
        con.frame_start, con.frame_end = 0, len(mats) - 1
        con.mix_mode = 'AFTER_SPLIT'
        con.use_bone_object_action = False
        pbone.constraints.move(len(pbone.constraints) - 1, 0)
        expr_driver(con, 'eval_time', None, 'v', props=[('v', f'["{key}"]')])
    print('slider', sname, key, len(deltas), 'bones')

# extra models: show_<key> shows the model (hidden by default); with "follow" its bones named like the hero's (the
# hook hand's fingers) copy those bones' rotation, so hand poses carry over, and can still be posed on top
# heroes.json "stages": the forms an NPC turns into, the first its own model and the others extra models (the patrons'
# weakened core). stage n shows that form only; an extra model that is a stage shows with its stage, not show_<key>.
# An extra model with "stage": <name> isn't a form but belongs to one (the patrons' effigies stand in the pit while
# the patron is up) and shows with it
STAGES = list(hero.cfg.get('stages', []))
STAGE_OF = {key: i for i, name in enumerate(STAGES) for key, cfg in EXTRA.items() if cfg['name'] == name}
WITH_STAGE = {key: STAGES.index(cfg['stage']) for key, cfg in EXTRA.items() if cfg.get('stage') in STAGES}
arm['extra_models'] = {key: cfg['name'] for key, cfg in EXTRA.items() if key not in STAGE_OF and key not in WITH_STAGE}
if len(STAGE_OF) + 1 == len(STAGES) > 1:
    arm['stages'] = STAGES
    arm['stage_models'] = STAGE_OF
    if WITH_STAGE:
        arm['stage_extras'] = WITH_STAGE
    arm['stage'] = 0
    arm.id_properties_ui('stage').update(min=0, max=len(STAGES) - 1, description=' / '.join(STAGES))
    for o in bpy.data.objects:
        if o.type != 'MESH' or o.name.startswith('WGT-') or o.get('dlrig_extra') or o.find_armature() != arm:
            continue
        o.hide_set(False)
        for path in ('hide_viewport', 'hide_render'):
            fc = o.animation_data and o.animation_data.drivers.find(path)
            if fc:
                # bodygroup drivers: hidden by its group or by another stage
                d = fc.driver
                prop_var(d, 'stage', '["stage"]')
                d.expression = f'max({d.expression}, stage != 0)'
                assert d.is_simple_expression, d.expression
            else:
                expr_driver(o, path, None, 'stage != 0', props=[('stage', '["stage"]')])
    if STAGE_SCALE and ROOT:
        arm['game_size'] = 0
        arm.id_properties_ui('game_size').update(
            min=0, max=1, description='Each stage at its size in the game: ' + ', '.join(
                f'{name} {s:g}' for name, s in STAGE_SCALE.items()))
        terms = ' + '.join(f'{s - 1:g} * (stage == {STAGES.index(name)})' for name, s in STAGE_SCALE.items())
        for axis in range(3):
            expr_driver(arm, 'pose.bones["MCH-stage_scale"].scale', axis, f'1 + size * ({terms})',
                        props=[('stage', '["stage"]'), ('size', '["game_size"]')])
elif STAGES:
    print('WARNING: stages', STAGES, 'need an extra model for each after the first')
    STAGE_OF, WITH_STAGE = {}, {}
    arm['extra_models'] = {key: cfg['name'] for key, cfg in EXTRA.items()}
for key, cfg in EXTRA.items():
    if key in STAGE_OF or key in WITH_STAGE:
        prop, hidden = 'stage', f'v != {STAGE_OF.get(key, WITH_STAGE.get(key))}'
    else:
        prop, hidden = f'show_{key}', 'v < 0.5'
        arm[prop] = 0
        arm.id_properties_ui(prop).update(min=0, max=1, description=f"Show {cfg['name']}")
    for o in bpy.data.objects:
        if o.get('dlrig_extra') == key:
            o.hide_set(False)
            for path in ('hide_viewport', 'hide_render'):
                expr_driver(o, path, None, hidden, props=[('v', f'["{prop}"]')])
    for pbone in arm.pose.bones:
        if pbone.name.startswith(key + '__'):
            # its controls show with it
            d = (arm.driver_add(f'pose.bones["{pbone.name}"].hide') if POSE_HIDE else
                 arm.data.driver_add(f'bones["{pbone.name}"].hide')).driver
            d.type = 'SCRIPTED'
            prop_var(d, 'v', f'["{prop}"]')
            d.expression = hidden
        own = pbone.name[len(key) + 2:]
        if not pbone.name.startswith(key + '__') or own == 'root' or own not in arm.pose.bones or not cfg.get('follow'):
            continue
        c = pbone.constraints.new('COPY_ROTATION')
        c.name = 'Follow hero'
        c.target, c.subtarget = arm, own
        c.owner_space = c.target_space = 'LOCAL'
        c.mix_mode = 'BEFORE'

# extra models with "vmat_shading" (the patrons' effigies: the burning wood, the Archmother's flame cone; their
# Weakened cores, whose glow shells have no mask image and whose rock glows in its cyan tint, not the albedo) shade as
# map props do: self-illum by its tint and scale, alpha test at the material's reference, faded by the view angle,
# unlit (Hidden King's core bubble)
VMAT_SHADED = {key for key, cfg in EXTRA.items() if cfg.get('vmat_shading')}
if VMAT_SHADED:
    import map_lighting
    for m in {s.material for o in bpy.data.objects if o.get('dlrig_extra') in VMAT_SHADED
              for s in o.material_slots if s.material and s.material.use_nodes}:
        ints, floats = map_lighting.vmat_params(m)
        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        if ints.get('F_ALPHA_TEST'):
            map_lighting.apply_alpha_test(m, bsdf, floats)
        if ints.get('F_TRANSLUCENT'):
            map_lighting.apply_translucent_fade(m, bsdf, floats)
        if ints.get('F_SELF_ILLUM'):
            map_lighting.apply_self_illum(m, bsdf, floats, dict(map_lighting.vmat_dict(m).get('VectorParams') or {}))
        if ints.get('F_UNLIT') and map_lighting.material_output(m):
            map_lighting.apply_unlit(m, bsdf, map_lighting.material_output(m), ints)

# glow: the game lights a material by its self-illum mask in the albedo's colour (Bebop's green eyes); the import
# plugs the bare mask into Emission Color at strength 0. Masked albedo instead, its strength on the rig's glow
GLOWING = []
for m in {s.material for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() == arm
          for s in o.material_slots if s.material and s.material.use_nodes}:
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None or not bsdf.inputs['Emission Color'].is_linked or not bsdf.inputs['Base Color'].is_linked:
        continue
    mask = bsdf.inputs['Emission Color'].links[0].from_node
    img = getattr(mask, 'image', None)
    if img is None or 'selfillum' not in img.name.lower():
        continue
    # a 1x1 placeholder mask lights the whole material: only on a piece meant to (Bebop's sticky bomb glow, Rat King's
    # eyes, Seven's blue illum; not Bebop's arm)
    if tuple(img.size) == (1, 1) and not re.search('glow|illum|eye', m.name.lower()):
        continue
    mul = m.node_tree.nodes.new('ShaderNodeMix')
    mul.data_type, mul.blend_type = 'RGBA', 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    mul.location = bsdf.location.x - 200, bsdf.location.y - 300
    m.node_tree.links.new(bsdf.inputs['Base Color'].links[0].from_socket, mul.inputs['A'])
    m.node_tree.links.new(mask.outputs['Color'], mul.inputs['B'])
    m.node_tree.links.new(mul.outputs['Result'], bsdf.inputs['Emission Color'])
    expr_driver(bsdf.inputs['Emission Strength'], 'default_value', None, 'v * 2', props=[('v', '["glow"]')])
    GLOWING.append(m.name)
if GLOWING:
    arm['glow'] = 1.0
    arm.id_properties_ui('glow').update(min=0.0, max=5.0, soft_min=0.0, soft_max=2.0,
                                        description='How brightly the self-lit parts glow (eyes, screens)')
    print('glow', GLOWING)

# the game scrolls some textures and jitters some vertices (Infernus' arm and hair flames, Haze's smoke), as on maps
HERO_MESHES = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() == arm]
motion_textures = {}
for m in {s.material for o in HERO_MESHES for s in o.material_slots if s.material}:
    for p in (map_anim.vmat_dict(m).get('TextureParams') or {}).values():
        f = hero.path('raw', os.path.splitext(p)[0] + '.png')
        if os.path.exists(f):
            motion_textures[p] = f
moving, jittering = map_anim.animate(HERO_MESHES, motion_textures)
if moving:
    print(f'motion: {moving} scrolling or jittering materials, {jittering} jittering meshes')

# collections this hero has no bones in (Violet's Minions) only clutter the lists
for c in list(arm.data.collections):
    if not c.bones:
        arm.data.collections.remove(c)

# pose assets

cat_file = os.path.join(os.path.dirname(os.path.abspath(out)), 'blender_assets.cats.txt')
cats = {n: str(uuid.uuid5(uuid.NAMESPACE_URL, f'{hero.slug}/{n}')) for n in ('Face', 'Mouth Shapes', 'Hands')}
with open(cat_file, 'w') as f:
    f.write('VERSION 1\n\n')
    for n, u in cats.items():
        f.write(f'{u}:{hero.name}/{n}:{hero.name}-{n}\n')
arm.animation_data_create()


def ensure_fcurve(a, path, index, group):
    # fcurve_ensure_for_datablock() has no group_name before Blender 4.5
    fc = a.fcurve_ensure_for_datablock(arm, path, index=index)
    cb = a.layers[0].strips[0].channelbags[0]
    fc.group = cb.groups.get(group) or cb.groups.new(group)
    return fc


def pose_asset(name, catalog, props=None, rots=None):
    a = bpy.data.actions.new(name)
    arm.animation_data.action = a
    for k in ARKIT if props is not None else ():
        fc = ensure_fcurve(a, f'pose.bones["{FACE}"]["{k}"]', 0, FACE)
        fc.keyframe_points.insert(1, props.get(k, 0.0))
    for bone, q in (rots or {}).items():
        for i, v in enumerate(q):
            fc = ensure_fcurve(a, f'pose.bones["{bone}"].rotation_quaternion', i, bone)
            fc.keyframe_points.insert(1, v)
    arm.animation_data.action = None
    a.asset_mark()
    a.asset_data.catalog_id = cats[catalog]


if HAS_FACE:
    for n, p in EXPRESSIONS.items():
        pose_asset('Face ' + n, 'Face', props=p)
    pose_asset('Face Neutral', 'Face', props={})
    for n, p in VISEMES.items():
        pose_asset('Mouth ' + n, 'Mouth Shapes', props=p)
for n, sides in HAND_POSES.items():
    for s, rots in sides.items():
        pose_asset(f'Hand {n} {s}', 'Hands', rots=rots)

# panel

ui = bpy.data.texts.new('dlrig_ui.py')
header = (f'HERO = {hero.name!r}\nHAS_FACE = {HAS_FACE!r}\nCLOTH_LINKS = {hero.cloth_links!r}\n'
          f'ARKIT = {ARKIT!r}\nGROUPS = {GROUPS!r}\nEXPRESSIONS = {EXPRESSIONS!r}\nVISEMES = {VISEMES!r}\n'
          f'HAND_POSES = {HAND_POSES!r}\n')
with open(os.path.join(os.path.dirname(__file__), 'rig_ui.py')) as f:
    ui.write(header + f.read())
ui.use_module = True
# ID pointers follow the rig when it is appended, through the .001 renames of a second rig's texts
arm['dlrig_ui'] = ui
arm['dlrig_physics'] = txt
if HAVE_CLIPS:
    arm['anim_library'] = '//' + os.path.basename(hero.anims_blend)
    # the add-on's copy of rigdata/ is not ours to rewrite
    if RIGDATA and not os.environ.get('DLRIG_ADDON') and os.environ.get('DLRIG_MESH_REPLACED', '0') == '0':
        os.makedirs(os.path.dirname(hero.rigdata), exist_ok=True)
        json.dump(RIGDATA, open(hero.rigdata, 'w'), indent=1, sort_keys=True)
for o in bpy.data.objects:
    for m in o.modifiers if o.type == 'MESH' else ():
        if m.type == 'ARMATURE' and m.object == arm:
            m.use_deform_preserve_volume = True
arm['dlrig'] = hero.slug
# built from the hero's mods: the game render draws its meshes with the vmats the build read (gamemodel)
arm['dlr_mods'] = int(os.environ.get('DLRIG_FROM_MODS') == '1')
# the rig's own meshes (game draws them with the hero), apart from meshes a user weights to the rig
for o in bpy.data.objects:
    if o.type == 'MESH' and (o.find_armature() == arm or o.parent == arm):
        o['dlrig_mesh'] = hero.slug
arm['dlrig_meshes_marked'] = 1
# the bones each own mesh is weighted to: with Rig Meshes in Game off the game render folds those of a mesh the user
# deleted. dlrig_part survives the .001 a second copy of the rig gets
mesh_groups = {}
for o in bpy.data.objects:
    if o.type == 'MESH' and not o.get('dlrig_extra') and o.find_armature() == arm:
        used = {g.group for v in o.data.vertices for g in v.groups if g.weight > 1e-4}
        mesh_groups[o.name] = sorted(o.vertex_groups[i].name for i in used)
        o['dlrig_part'] = o.name
arm['mesh_groups'] = mesh_groups
arm['rig_scale'] = SCALE

if RIDER_IDLE:
    # FK takes the idle's keys, the root moves under the pelvis, then the IK controls snap onto the FK limbs
    ui_mod = ui.as_module()
    ctx = bpy.context
    pbs = arm.pose.bones
    for r, basis in RIDER_IDLE.items():
        limbs = [(d[0], s) for s, d in LIMBS if rider_of(d[0]) == r]
        for limb, s in limbs:
            arm[f'ik_{limb}_{s}'] = 0.0
        for b, v in basis.items():
            pbs[b].location, pbs[b].rotation_quaternion, pbs[b].scale = v[0:3], v[3:7], v[7:10]
        ui_mod.update(ctx)
        pel, root = pbs[f'{r}_pelvis'], pbs[f'{r}_root']
        at = pel.matrix.copy()
        m = root.bone.matrix_local.copy()
        m.translation += at.translation - pel.bone.matrix_local.translation
        root.matrix = m
        ui_mod.update(ctx)
        pel.matrix = at
        ui_mod.update(ctx)
        for limb, s in limbs:
            ui_mod.ik_from_fk(ctx, arm, limb, s)
        ends = {n: pbs[n].head.copy() for lname, s in limbs for n in ui_mod.limb_names(lname, s)[1:3]}
        for limb, s in limbs:
            arm[f'ik_{limb}_{s}'] = 1.0
        ui_mod.update(ctx)
        err = max((pbs[n].head - p).length for n, p in ends.items()) * 1000 if ends else 0
        for b in pbs:
            if rider_of(b.name) == r and (b.location.length > 1e-6 or abs(b.rotation_quaternion.w) < 1 - 1e-6):
                if b.rotation_mode != 'QUATERNION':
                    print(f'WARNING: {b.name} is {b.rotation_mode}, its idle rotation is not kept')
                PROP_POSE[b.name] = [*b.location, *b.rotation_quaternion, *b.scale]
        print(f'rider_idle: {r} sits as in the idle, root moved {(m.translation - root.bone.head_local).length:.2f} m,'
              f' IK off FK by {err:.2f} mm')
    arm['prop_pose'] = PROP_POSE
# the timeline otherwise only shows keys of the selected bones in pose mode
bpy.context.scene.show_keys_from_selected_only = False

# show every key in the timeline/dope sheet, not only the selected bones'
for scr in bpy.data.screens:
    for area in scr.areas:
        for sp in area.spaces:
            if sp.type == 'DOPESHEET_EDITOR':
                sp.dopesheet.show_only_selected = False
            if sp.type == 'VIEW_3D':
                sp.show_region_ui = True

# one collection per hero, so the add-on can append the rig into another scene
hero_coll = bpy.data.collections.new(hero.name)
bpy.context.scene.collection.children.link(hero_coll)
for o in list(bpy.context.scene.collection.objects):
    hero_coll.objects.link(o)
    bpy.context.scene.collection.objects.unlink(o)

bpy.ops.object.mode_set(mode='POSE')
bpy.ops.wm.save_as_mainfile(filepath=out)
print('wrote', out)
