# Hero rig panel: 3D View sidebar (N) > Hero Rig. rig.py prepends the hero's data (HERO, HAS_FACE, ARKIT, GROUPS,
# EXPRESSIONS, VISEMES, HAND_POSES) and stores this as a registered text block, which the armature points to as
# 'dlrig_ui'. One registered copy serves every rig in the file, so the panels read that data from the rig's own
# text block instead of from this module's globals.
import ast
import json
import math
import os
import re
import struct
import time
import uuid

import bpy
from mathutils import Matrix, Quaternion, Vector

FACE = 'FACE'
FACE_CTRLS = ('CTRL_')
LIMBS = {
    'arm': ('arm_upper', 'arm_lower', 'hand', 'IK_hand', 'pole_elbow', 0.45),
    'leg': ('leg_upper', 'leg_lower', 'ankle', 'IK_foot', 'pole_knee', 0.55),
}
UI_TEXT = 'dlrig_ui.py'
PHYS_TEXT = 'dlrig_physics.json'
CATEGORY = 'Hero Rig'
# the asset library the add-on registers (addon/__init__.py POSE_LIBRARY)
POSE_LIBRARY = 'Deadlock Rigs'


def rigs():
    return [o for o in bpy.data.objects if o.type == 'ARMATURE' and 'dlrig' in o]


def is_rig(ob):
    return ob is not None and ob.type == 'ARMATURE' and 'dlrig' in ob


def rig(context):
    ob = context.active_object
    if ob is not None and not is_rig(ob):
        # a selected body mesh or prop stands for its rig
        ob = ob.find_armature() or ob.parent
    if is_rig(ob):
        return ob
    return next(iter(rigs()), None)


_headers = {}


def parse_header(text):
    key = (text.name, len(text.lines))
    if key not in _headers:
        data = {}
        for line in text.lines:
            if line.body.startswith('#'):
                break
            name, sep, value = line.body.partition(' = ')
            if sep and name.isupper():
                data[name] = ast.literal_eval(value)
        _headers[key] = data
    return _headers[key]


def in_collection_named(ob, name):
    return any((c.name == name or c.name.startswith(name + '.')) and ob.name in c.all_objects
               for c in bpy.data.collections)


def ui_text(ob):
    t = ob.get('dlrig_ui')
    if isinstance(t, bpy.types.Text):
        return t
    # rigs built before the armature pointed to its text: a second appended rig's text became dlrig_ui.py.001
    texts = [t for t in bpy.data.texts if t.name.startswith(UI_TEXT)]
    if len(texts) > 1:
        match = next((t for t in texts if in_collection_named(ob, parse_header(t).get('HERO', ''))), None)
        if match:
            return match
    return bpy.data.texts.get(UI_TEXT) or next(iter(texts), None)


def rig_data(ob):
    t = ui_text(ob) if ob else None
    return parse_header(t) if t else {}


def phys_text(ob):
    t = ob.get('dlrig_physics')
    if isinstance(t, bpy.types.Text):
        return t
    ui = ui_text(ob)
    return bpy.data.texts.get(ui.name.replace(UI_TEXT, PHYS_TEXT) if ui else PHYS_TEXT)


def phys_config(ob):
    t = phys_text(ob) if ob else None
    return json.loads(t.as_string()) if t else {}


def limb_list(ob):
    """The rig's limbs: arm and leg, plus prefixed extras (the Mid-boss' up_arm, the Walker's front_leg)."""
    return list(ob.get('limbs', LIMBS))


def ik_props(ob):
    return [f'ik_{limb}_{s}' for limb in limb_list(ob) for s in 'LR' if f'ik_{limb}_{s}' in ob]


def autokey(context):
    return context.scene.tool_settings.use_keyframe_insert_auto


def key_bone(pb, rot=True, loc=True):
    if loc:
        pb.keyframe_insert('location', group=pb.name)
    if rot:
        pb.keyframe_insert('rotation_quaternion' if pb.rotation_mode == 'QUATERNION' else 'rotation_euler',
                           group=pb.name)


def update(context):
    # custom properties set from Python (the IK/FK switches) only reach their drivers once the object is tagged
    for ob in rigs():
        ob.update_tag()
    context.view_layer.update()
    # Python operators send no notifier, so without this the viewport keeps the old frame until something else
    # redraws it (orbiting, playback)
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


class FastEval:
    """Turns off mesh deformation while stepping through frames, so baking only evaluates the armature."""

    def __init__(self, ob):
        self.mods = [m for o in bpy.data.objects if o.type == 'MESH' for m in o.modifiers
                     if m.type == 'ARMATURE' and m.object == ob and m.show_viewport]

    def __enter__(self):
        for m in self.mods:
            m.show_viewport = False

    def __exit__(self, *exc):
        for m in self.mods:
            m.show_viewport = True


def frame_range(context):
    sc = context.scene
    if sc.use_preview_range:
        return sc.frame_preview_start, sc.frame_preview_end
    return sc.frame_start, sc.frame_end


def channelbag(ob, create=True):
    ad = ob.animation_data
    if not ad or not ad.action:
        if not create:
            return None
        ob.animation_data_create()
        ob.animation_data.action = bpy.data.actions.new(ob.name + 'Action')
        ad = ob.animation_data
    a = ad.action
    if not ad.action_slot:
        ad.action_slot = a.slots[0] if len(a.slots) else a.slots.new('OBJECT', ob.name)
    if not a.layers:
        if not create:
            return None
        a.layers.new('Layer')
    layer = a.layers[0]
    if not layer.strips:
        layer.strips.new(type='KEYFRAME')
    strip = layer.strips[0]
    cb = strip.channelbag(ad.action_slot, ensure=create)
    return cb


def new_fcurve(cb, path, index, group):
    # fcurves.new() has no group_name before Blender 4.5
    fc = cb.fcurves.new(path, index=index)
    if group:
        fc.group = cb.groups.get(group) or cb.groups.new(group)
    return fc


# ---------------------------------------------------------------- faces and hands


class DLRIG_OT_expression(bpy.types.Operator):
    """Set the face to this preset (scaled by Strength; Shift-click adds on top)"""
    bl_idname = 'dlrig.expression'
    bl_label = 'Expression'
    bl_options = {'REGISTER', 'UNDO'}
    name: bpy.props.StringProperty()
    viseme: bpy.props.BoolProperty(options={'SKIP_SAVE'})
    add: bpy.props.BoolProperty(options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.add = event.shift
        return self.execute(context)

    def execute(self, context):
        ob = rig(context)
        data = rig_data(ob)
        pb = ob.pose.bones[FACE]
        preset = data['VISEMES' if self.viseme else 'EXPRESSIONS'][self.name]
        s = context.scene.dlrig_strength
        for k in data['ARKIT']:
            v = preset.get(k, 0.0) * s
            pb[k] = min(1.0, pb[k] + v) if self.add else v
            if autokey(context):
                pb.keyframe_insert(f'["{k}"]', group='Face')
        update(context)
        return {'FINISHED'}


class DLRIG_OT_reset_face(bpy.types.Operator):
    """Zero every face slider and put the face controls back"""
    bl_idname = 'dlrig.reset_face'
    bl_label = 'Reset Face'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = rig(context)
        pb = ob.pose.bones[FACE]
        for k in rig_data(ob)['ARKIT']:
            pb[k] = 0.0
            if autokey(context):
                pb.keyframe_insert(f'["{k}"]', group='Face')
        for b in ob.pose.bones:
            if b.name.startswith(FACE_CTRLS):
                b.location = (0, 0, 0)
                b.scale = (1, 1, 1)
                if 'seal' in b:
                    b['seal'] = 0.0
                if autokey(context):
                    b.keyframe_insert('location', group=b.name)
                    b.keyframe_insert('scale', group=b.name)
        update(context)
        return {'FINISHED'}


class DLRIG_OT_key_face(bpy.types.Operator):
    """Insert keyframes for every face slider and face control on the current frame"""
    bl_idname = 'dlrig.key_face'
    bl_label = 'Key Whole Face'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = rig(context)
        pb = ob.pose.bones[FACE]
        for k in rig_data(ob)['ARKIT']:
            pb.keyframe_insert(f'["{k}"]', group='Face')
        for b in ob.pose.bones:
            if b.name.startswith(FACE_CTRLS):
                b.keyframe_insert('location', group=b.name)
                b.keyframe_insert('scale', group=b.name)
                if 'seal' in b:
                    b.keyframe_insert('["seal"]', group=b.name)
        return {'FINISHED'}


class DLRIG_OT_hand(bpy.types.Operator):
    """Pose the fingers (scaled by Strength)"""
    bl_idname = 'dlrig.hand'
    bl_label = 'Hand Pose'
    bl_options = {'REGISTER', 'UNDO'}
    name: bpy.props.StringProperty()
    side: bpy.props.StringProperty()

    def execute(self, context):
        ob = rig(context)
        s = context.scene.dlrig_strength
        for side in ('L', 'R') if self.side == 'B' else (self.side,):
            for bone, q in rig_data(ob)['HAND_POSES'][self.name].get(side, {}).items():
                pb = ob.pose.bones[bone]
                pb.rotation_mode = 'QUATERNION'
                pb.rotation_quaternion = Quaternion().slerp(Quaternion(q), s)
                if autokey(context):
                    pb.keyframe_insert('rotation_quaternion', group=bone)
        return {'FINISHED'}


PREVIEW_SIZE = 256


def view3d(context):
    areas = [context.area] if context.area and context.area.type == 'VIEW_3D' else []
    areas += [a for a in context.window.screen.areas if a.type == 'VIEW_3D']
    for a in areas:
        region = next((r for r in a.regions if r.type == 'WINDOW'), None)
        if region:
            return a.spaces.active, region
    return None, None


def pose_preview(context, ob, bones):
    """Flat RGBA floats of the bones' area seen from the rig's front, drawn like the 3D View without overlays,
    or None when there is no 3D View to draw with"""
    import gpu
    space, region = view3d(context)
    if not space or not bones:
        return None
    m = ob.matrix_world
    right, up, back = (m.col[0].xyz.normalized(), m.col[2].xyz.normalized(), -m.col[1].xyz.normalized())
    pts = [m @ p for b in bones for p in (b.head, b.tail)]
    xs, ys, zs = ([p.dot(ax) for p in pts] for ax in (right, up, back))
    half = max(max(xs) - min(xs), max(ys) - min(ys), 0.02 * m.median_scale) * 0.8
    depth = max(zs) - min(zs) + 4 * half
    center = right * (max(xs) + min(xs)) / 2 + up * (max(ys) + min(ys)) / 2 + back * (max(zs) + 2 * half)
    cam = Matrix((right, up, back)).transposed().to_4x4()
    cam.translation = center
    near, far = 0.001, depth + 4 * half
    proj = Matrix(((1 / half, 0, 0, 0), (0, 1 / half, 0, 0),
                   (0, 0, -2 / (far - near), -(far + near) / (far - near)), (0, 0, 0, 1)))
    off = gpu.types.GPUOffScreen(PREVIEW_SIZE, PREVIEW_SIZE, format='RGBA16F')
    overlays = space.overlay.show_overlays
    space.overlay.show_overlays = False
    try:
        off.draw_view3d(context.scene, context.view_layer, space, region, cam.inverted(), proj,
                        do_color_management=True)
        buf = off.texture_color.read()
    finally:
        space.overlay.show_overlays = overlays
        off.free()
    buf.dimensions = PREVIEW_SIZE * PREVIEW_SIZE * 4
    return list(buf)


def set_preview(action, pixels):
    prv = action.preview_ensure()
    prv.image_size = (PREVIEW_SIZE, PREVIEW_SIZE)
    prv.image_pixels_float = pixels


def ensure_catalog(folder, path):
    """The UUID of catalog path ("Rem/Saved") in the library at folder, added to its blender_assets.cats.txt if
    it isn't there yet."""
    cat_file = os.path.join(folder, 'blender_assets.cats.txt')
    lines = []
    if os.path.exists(cat_file):
        with open(cat_file, encoding='utf-8') as f:
            lines = f.read().splitlines()
    known = {}
    for line in lines:
        parts = line.split(':')
        if len(parts) >= 2 and not line.startswith('#'):
            known[parts[1]] = parts[0]
    if not lines:
        lines = ['VERSION 1', '']
    # parents too: Blender otherwise makes them itself and shows them as unsaved ("* Rem")
    steps = path.split('/')
    added = False
    for i in range(1, len(steps) + 1):
        sub = '/'.join(steps[:i])
        if sub not in known:
            known[sub] = str(uuid.uuid5(uuid.NAMESPACE_URL, 'deadlockrigs/' + sub))
            lines.append(f"{known[sub]}:{sub}:{sub.replace('/', '-')}")
            added = True
    if added:
        with open(cat_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    return known[path]


def finish_library_save(library, since, pixels, catalog):
    # a library save writes <lib>/Saved/Actions/<name>.asset.blend and keeps no local action, so the preview and
    # catalog are added to that file
    lib = bpy.context.preferences.filepaths.asset_libraries.get(library)
    root = bpy.path.abspath(lib.path) if lib else ''
    folder = os.path.join(root, 'Saved', 'Actions')
    if not os.path.isdir(folder):
        return
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.asset.blend')]
    files = [f for f in files if os.path.getmtime(f) >= since]
    if not files:
        return
    path = max(files, key=os.path.getmtime)
    cat_id = ensure_catalog(root, catalog)
    tmp = path + '.tmp'
    with bpy.data.temp_data() as data:
        with data.libraries.load(path) as (src, dst):
            dst.actions = src.actions
        for a in data.actions:
            if a.asset_data:
                a.asset_data.catalog_id = cat_id
                if pixels:
                    set_preview(a, pixels)
        data.libraries.write(tmp, set(data.actions), path_remap='NONE')
    if mark_asset_edit_file(tmp):
        os.replace(tmp, path)
    else:
        os.remove(tmp)


ASSET_EDIT_FILE = 1 << 29


def mark_asset_edit_file(path):
    """Sets G_FILE_ASSET_EDIT_FILE in an uncompressed .blend's FileGlobal. Blender only lets the Pose Library delete
    or adjust assets in files written with it, and libraries.write() can't set it. False if the file isn't laid out
    as expected."""
    with open(path, 'r+b') as f:
        head = f.read(17)
        if head[:9] == b'BLENDER17':
            start, bhead = 17, 32
        elif head[:9] == b'BLENDER-v':
            start, bhead = 12, 24
        else:
            return False
        f.seek(start)
        if f.read(4) != b'GLOB':
            return False
        # FileGlobal: subvstr[4], 3 shorts, pad[6], 4 pointers, then int fileflags
        at = start + bhead + 48
        f.seek(at)
        flags = struct.unpack('<i', f.read(4))[0]
        f.seek(at)
        f.write(struct.pack('<i', flags | ASSET_EDIT_FILE))
    return True


_library_items = []


def asset_libraries(self, context):
    # create_pose_asset names a user library by its name. The first item is the default, so the add-on's own
    # library comes first. Blender needs the item strings kept alive after this returns.
    libs = sorted(context.preferences.filepaths.asset_libraries, key=lambda lib: lib.name != POSE_LIBRARY)
    items = [(lib.name, lib.name, lib.path) for lib in libs]
    items.insert(1 if libs and libs[0].name == POSE_LIBRARY else 0,
                 ('LOCAL', 'Current File', 'Keep the pose in this .blend'))
    _library_items[:] = items
    return _library_items


class DLRIG_OT_save_pose_asset(bpy.types.Operator):
    """Save the face and the selected bones (fingers, body) as a pose asset, to apply from the Pose Library
    on any rig of this hero"""
    bl_idname = 'dlrig.save_pose_asset'
    bl_label = 'Save as Pose Asset'
    bl_options = {'REGISTER', 'UNDO'}
    pose_name: bpy.props.StringProperty(name='Name', default='Pose')
    library: bpy.props.EnumProperty(name='Library', items=asset_libraries)
    face: bpy.props.BoolProperty(name='Include Face', default=True,
                                 description='Save every face slider and face control, not only selected bones')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, 'pose_name')
        col.prop(self, 'library')
        if FACE in rig(context).pose.bones:
            col.prop(self, 'face')

    def execute(self, context):
        ob = rig(context)
        face = self.face and FACE in ob.pose.bones
        old_active = context.view_layer.objects.active
        switch = old_active is not ob or context.mode != 'POSE'
        if switch:
            if context.mode != 'OBJECT':
                self.report({'ERROR'}, 'Switch to Object Mode or to Pose Mode on the rig')
                return {'CANCELLED'}
            context.view_layer.objects.active = ob
            bpy.ops.object.mode_set(mode='POSE')
        selected = {b.name for b in ob.pose.bones if b.select}
        face_bones = [b for b in ob.pose.bones if b.name == FACE or b.name.startswith(FACE_CTRLS)] if face else []
        if not selected and not face_bones:
            self.report({'ERROR'}, 'Select the bones to save')
            return {'CANCELLED'}
        ad = ob.animation_data or ob.animation_data_create()
        if ad.use_tweak_mode:
            self.report({'ERROR'}, 'Leave NLA tweak mode first')
            return {'CANCELLED'}
        framed = [b for b in ob.pose.bones if b.name.startswith(FACE_CTRLS)] if face else []
        framed += [b for b in ob.pose.bones if b.name in selected]
        pixels = pose_preview(context, ob, framed)
        old_actions = set(bpy.data.actions)
        since = time.time() - 1
        # create_pose_asset only takes custom properties that are keyed, so the face sliders get keyed into a
        # throwaway action instead of the user's animation
        old_action, old_slot = ad.action, ad.action_slot
        tmp = bpy.data.actions.new('dlrig_pose_tmp')
        ad.action = tmp
        try:
            for b in face_bones:
                b.select = True
                if b.name == FACE:
                    for k in rig_data(ob)['ARKIT']:
                        b.keyframe_insert(f'["{k}"]', group='Face')
                elif 'seal' in b:
                    b.keyframe_insert('["seal"]', group=b.name)
            bpy.ops.poselib.create_pose_asset(pose_name=self.pose_name, asset_library_reference=self.library)
            if pixels and self.library == 'LOCAL':
                for a in set(bpy.data.actions) - old_actions:
                    if a.asset_data:
                        set_preview(a, pixels)
            elif self.library != 'LOCAL':
                finish_library_save(self.library, since, pixels, f"{rig_data(ob).get('HERO', ob['dlrig'])}/Saved")
        finally:
            ad.action = old_action
            if old_action and old_slot:
                ad.action_slot = old_slot
            bpy.data.actions.remove(tmp)
            for b in ob.pose.bones:
                b.select = b.name in selected
            if switch:
                bpy.ops.object.mode_set(mode='OBJECT')
                context.view_layer.objects.active = old_active
        return {'FINISHED'}


class DLRIG_OT_reset_pose(bpy.types.Operator):
    """Clear every bone transform (body, IK controls and face controls) and the face sliders"""
    bl_idname = 'dlrig.reset_pose'
    bl_label = 'Reset Whole Pose'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = rig(context)
        reset_bones(ob, [b for b in ob.pose.bones])
        if FACE in ob.pose.bones:
            bpy.ops.dlrig.reset_face()
        return {'FINISHED'}


def held_pose(ob):
    """The rig's default hold ({bone: loc, quat, scale}). With the weapon hidden the grip hand's IK, elbow pole and
    fingers leave it: an empty hand held up in the aim hold read as a broken reset (Silver's, hold_arm)."""
    hold = ob.get('prop_pose', {})
    if part_shown(ob, 'weapon'):
        return hold
    return {b: v for b, v in hold.items() if not b.startswith(('IK_hand_', 'pole_elbow_')) and 'finger_' not in b}


def reset_bones(ob, bones):
    """Back to the rest pose, except held props, which go back to their default hold (at rest they sit at the origin)."""
    hold = held_pose(ob)
    # a weapon hidden by its bones' scale stays hidden, or it would come back on the hand held_pose just let go
    hidden = set() if part_shown(ob, 'weapon') else set(ob.get('part_bones', {}).get('weapon', []))
    for b in bones:
        b.location = (0, 0, 0)
        b.rotation_quaternion = (1, 0, 0, 0)
        b.rotation_euler = (0, 0, 0)
        if b.name not in hidden:
            b.scale = (1, 1, 1)
        if b.name in hold:
            v = list(hold[b.name])
            b.location, b.rotation_quaternion, b.scale = v[0:3], v[3:7], v[7:10]


# ---------------------------------------------------------------- FK / IK


def limb_names(limb, s):
    kind = 'leg' if limb.endswith('leg') else 'arm'
    p = limb[:-len(kind)]
    up, lo, end, ik, pole, dist = LIMBS[kind]
    ik, pole = ik.replace('_', '_' + p, 1), pole.replace('_', '_' + p, 1)
    return f'{p}{up}_{s}', f'{p}{lo}_{s}', f'{p}{end}_{s}', f'{ik}_{s}', f'{pole}_{s}', dist


def foot_names(ob, limb, s):
    """IK heel, toe and ankle controls and the FK toe, for legs with a foot rig."""
    if limb == 'leg' and f'IK_heel_{s}' in ob.pose.bones:
        return f'IK_heel_{s}', f'IK_toe_{s}', f'IK_ankle_{s}', f'ball_{s}'
    return ()


def isolate_prop(ob, name):
    return next((p for p, b in ob.get('isolate', {}).items() if b == name), None)


def set_matrix(context, ob, name, m):
    """pb.matrix = m, also for a bone whose follow switch is off: its rotation then comes from MCH-<bone>_iso, which
    takes the bone's keys under the torso, so the keys are solved for that."""
    pb = ob.pose.bones[name]
    pb.matrix = m
    prop = isolate_prop(ob, name)
    if prop is None or ob[prop] >= 0.5:
        return
    update(context)
    iso = ob.pose.bones[f'MCH-{name}_iso']
    frame = iso.matrix.to_3x3().normalized() @ pb.rotation_quaternion.to_matrix().inverted()
    pb.rotation_quaternion = (frame.inverted() @ m.to_3x3().normalized()).to_quaternion()


def keyed_anyway(ob, props, bones):
    """Without auto-key a change would still be thrown away on the next frame change wherever the action already
    animates these properties or bones, so those get keyed anyway."""
    cb = channelbag(ob, create=False)
    return cb is not None and any(f.data_path in [f'["{p}"]' for p in props] or
                                  (f.data_path.startswith('pose.bones["') and f.data_path.split('"')[1] in bones)
                                  for f in cb.fcurves)


def reach_of(length, soft, stretch, d):
    """Where the soft/stretchy IK puts the limb's end for a control at distance d from its root (rig.py's drivers)."""
    ds = max(length * soft, 0.001)
    start = length - ds
    dp = d if d <= start else start + ds * (1 - math.exp(min((start - d) / ds, 0)))
    return dp + stretch * (d - dp)


def control_distance(length, soft, stretch, want):
    """The control distance whose reach is want (bisection; the reach grows with the distance)."""
    lo, hi = 0.0, max(want, length) * 4 + 1
    if reach_of(length, soft, stretch, hi) < want:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if reach_of(length, soft, stretch, mid) < want else (lo, mid)
    return (lo + hi) / 2


def tweak_names(limb, s):
    up, lo = limb_names(limb, s)[:2]
    return f'IK_tweak_{up}', f'IK_tweak_{lo}'


def clear_tweaks(ob, limb, s, key=False):
    for n in tweak_names(limb, s):
        pb = ob.pose.bones[n]
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        if key:
            key_bone(pb, loc=False)


def match_twist(context, ob, limb, s, fk, key=False):
    """IK sets the upper and lower bones' roll from the pole, so any twist the FK pose has about the limb axis
    (which moves clothing and props parented to the arm/thigh) goes into the IK tweak bones instead. IK must be on;
    fk holds the FK matrices of the upper and lower bones."""
    pb = ob.pose.bones
    bones = ob.data.bones
    pairs = list(zip(limb_names(limb, s)[:2], tweak_names(limb, s)))

    def world(tw):
        # the stretch scales the tweaks along their length only
        return pb[tw].matrix.to_3x3().normalized().to_quaternion()
    update(context)
    # The tweaks take the FK bones' angles, which also absorbs what IK misses of a clip's lengthened limbs. With soft IK
    # or stretch the IK bend is meant to differ from the FK one, so they take only the twist about each bone's length,
    # decided before either turns (IK may roll the upper bone half a turn from FK, which the lower one takes back).
    exact = not (ob.get(f'soft_{limb}_{s}', 0.0) or ob.get(f'stretch_{limb}_{s}', 0.0))
    want = {}
    for n, tw in pairs:
        rel = (bones[tw].matrix_local.inverted() @ bones[n].matrix_local).to_quaternion()
        fk_tw = fk[n].to_quaternion() @ rel.inverted()
        _swing, twist = (world(tw).inverted() @ fk_tw).to_swing_twist('Y')
        want[tw] = fk_tw if exact else world(tw) @ Quaternion((0, 1, 0), twist)
    for _n, tw in pairs:
        update(context)
        pb[tw].rotation_mode = 'QUATERNION'
        pb[tw].rotation_quaternion = pb[tw].rotation_quaternion @ (world(tw).inverted() @ want[tw])
        if key:
            key_bone(pb[tw], loc=False)
    update(context)


def ik_from_fk(context, ob, limb, s, key=False, end_m=None):
    """Move the IK target, pole and foot controls to where the FK chain currently is (FK must be active). end_m:
    where the end bone should be instead of its FK place."""
    up, lo, end, ik, pole, dist = limb_names(limb, s)
    pb = ob.pose.bones
    feet = foot_names(ob, limb, s)
    ball_m = pb[feet[3]].matrix.copy() if feet else None
    end_m = pb[end].matrix.copy() if end_m is None else end_m
    a, b, c = pb[up].head.copy(), pb[lo].head.copy(), end_m.translation.copy()
    for n in feet[:3]:
        pb[n].rotation_euler = (0, 0, 0)
        pb[n].rotation_quaternion = (1, 0, 0, 0)
    t = (b - a).dot(c - a) / max((c - a).length_squared, 1e-9)
    off = b - (a + (c - a) * t)
    if off.length < 1e-4:
        # straight limb: keep the pole on the side it already is
        off = pb[pole].head - b
        off -= (c - a).normalized() * off.dot((c - a).normalized())
    # the control's rest differs from the end bone's (the foot control lies flat)
    bones = ob.data.bones
    pb[ik].matrix = end_m @ bones[end].matrix_local.inverted() @ bones[ik].matrix_local
    update(context)
    soft, stretch = ob.get(f'soft_{limb}_{s}', 0.0), ob.get(f'stretch_{limb}_{s}', 0.0)
    if soft > 0 or stretch > 0:
        # with soft IK the end lags behind the control, so the control goes as far out as puts the end on the FK end
        root, goal = pb[f'IKR-{end}'].head, pb[f'IKE-{end}'].head
        want = (goal - root).length
        d = control_distance(ob['limb_length'][end], soft, stretch, want)
        m = pb[ik].matrix.copy()
        m.translation += (goal - root).normalized() * (d - want)
        pb[ik].matrix = m
        update(context)
    m = pb[pole].matrix.copy()
    # riders (Rat King's rats) have their own size
    m.translation = b + off.normalized() * dist * ob.get('limb_scale', {}).get(limb, ob.get('rig_scale', 1.0))
    pb[pole].matrix = m
    update(context)
    if feet:
        toe = pb[feet[1]]
        m = ball_m.to_3x3().normalized().to_4x4()
        m.translation = toe.matrix.translation
        toe.matrix = m
        update(context)
    if key:
        key_bone(pb[ik])
        key_bone(pb[pole], rot=False)
        for n in feet[:3]:
            key_bone(pb[n], loc=False)


def mech_from_fk(context, ob, key=False):
    """Put the mech's foot, knee and turret controls where the current pose (with them off) has the legs, then turn
    them on. The knee pole goes along the shin as far out as at rest."""
    pb = ob.pose.bones
    bones = ob.data.bones
    props = [p for p in ('mech_ik', 'turret_aim') if p in ob]
    for p in props:
        ob[p] = 0.0
    update(context)
    want = []
    for leg in ob.get('mech_legs', []):
        ank, ctrl, pole = f'ankle_{leg}', f'IK_foot_{leg}', f'pole_knee_{leg}'
        foot = pb[ank].matrix @ bones[ank].matrix_local.inverted() @ bones[ctrl].matrix_local
        a, knee = pb[ank].head.copy(), pb[f'MCH-knee_{leg}'].head.copy()
        m = pb[pole].matrix.copy()
        m.translation = a + (knee - a).normalized() * (bones[pole].head_local - bones[ank].head_local).length
        want += [(ctrl, foot), (pole, m)]
    if 'IK_turret' in pb:
        t, con = next((p, c) for p in pb for c in p.constraints if c.name == 'Mech' and c.subtarget == 'IK_turret')
        i = 'XYZ'.index(con.track_axis[-1])
        axis = t.matrix.col[i].xyz.normalized() * (-1 if 'NEGATIVE' in con.track_axis else 1)
        m = pb['IK_turret'].matrix.copy()
        m.translation = t.head + axis * (bones['IK_turret'].head_local - bones[t.name].head_local).length
        want.append(('IK_turret', m))
    for n, m in want:
        pb[n].matrix = m
        update(context)
        if key:
            key_bone(pb[n])
    for p in props:
        ob[p] = 1.0
    update(context)


class DLRIG_OT_mech_snap(bpy.types.Operator):
    """Move the mech's foot, knee and turret controls onto the current pose and switch them on"""
    bl_idname = 'dlrig.mech_snap'
    bl_label = 'Controls to Pose'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        mech_from_fk(context, rig(context), autokey(context))
        return {'FINISHED'}


class DLRIG_OT_snap(bpy.types.Operator):
    """Switch a limb between FK and IK without it jumping"""
    bl_idname = 'dlrig.snap'
    bl_label = 'Snap FK/IK'
    bl_options = {'REGISTER', 'UNDO'}
    limb: bpy.props.StringProperty()
    side: bpy.props.StringProperty()
    to_ik: bpy.props.BoolProperty()

    def execute(self, context):
        ob = rig(context)
        prop = f'ik_{self.limb}_{self.side}'
        up, lo, end, ik, pole, dist = limb_names(self.limb, self.side)
        pb = ob.pose.bones
        feet = foot_names(ob, self.limb, self.side)
        fk_bones = (up, lo, end) + feet[3:]
        names = (up, lo, end, ik, pole) + tweak_names(self.limb, self.side) + feet
        key = autokey(context) or keyed_anyway(ob, [prop], names)
        # snapping "to IK" while already in IK would rebuild the IK pose from the FK bones, which have not
        # moved (usually the rest pose), so the limb would jump back
        if (ob[prop] >= 0.5) == self.to_ik:
            self.report({'INFO'}, f'Already in {"IK" if self.to_ik else "FK"}')
            return {'CANCELLED'}
        if self.to_ik:
            ob[prop] = 0.0
            clear_tweaks(ob, self.limb, self.side, key)
            update(context)
            fk = {n: pb[n].matrix.copy() for n in (up, lo)}
            ik_from_fk(context, ob, self.limb, self.side, key)
            ob[prop] = 1.0
            match_twist(context, ob, self.limb, self.side, fk, key)
        else:
            mats = {n: pb[n].matrix.copy() for n in fk_bones}
            ob[prop] = 0.0
            clear_tweaks(ob, self.limb, self.side, key)
            update(context)
            for n in fk_bones:
                set_matrix(context, ob, n, mats[n])
                update(context)
                if key:
                    key_bone(pb[n])
        if key:
            ob.keyframe_insert(f'["{prop}"]', group='FK/IK')
        update(context)
        return {'FINISHED'}


class DLRIG_OT_bake_ik(bpy.types.Operator):
    """Key the IK hands/feet and poles on every frame so they follow the current (FK) animation, then switch to IK.
Use it on game animations to edit them with IK"""
    bl_idname = 'dlrig.bake_ik'
    bl_label = 'Convert Animation to IK'
    bl_options = {'REGISTER', 'UNDO'}
    limbs: bpy.props.EnumProperty(items=[('ALL', 'Arms and legs', ''), ('LEGS', 'Legs', ''), ('ARMS', 'Arms', '')])

    def execute(self, context):
        ob = rig(context)
        sc = context.scene
        todo = [(limb, s) for limb in limb_list(ob) for s in 'LR' if f'ik_{limb}_{s}' in ob and
                (self.limbs == 'ALL' or (self.limbs == 'LEGS') == limb.endswith('leg'))]
        for limb, s in todo:
            ob[f'ik_{limb}_{s}'] = 0.0
        cb = channelbag(ob)
        for limb, s in todo:
            for n in limb_names(limb, s)[3:5] + tweak_names(limb, s) + foot_names(ob, limb, s)[:3]:
                for f in [f for f in cb.fcurves if f.data_path.startswith(f'pose.bones["{n}"]')]:
                    cb.fcurves.remove(f)
            clear_tweaks(ob, limb, s)
        f0, f1 = frame_range(context)
        keep = sc.frame_current
        with FastEval(ob):
            for f in range(f0, f1 + 1):
                sc.frame_set(f)
                update(context)
                fk = {}
                for limb, s in todo:
                    fk[limb, s] = {n: ob.pose.bones[n].matrix.copy() for n in limb_names(limb, s)[:2]}
                    ik_from_fk(context, ob, limb, s, key=True)
                for limb, s in todo:
                    ob[f'ik_{limb}_{s}'] = 1.0
                for limb, s in todo:
                    match_twist(context, ob, limb, s, fk[limb, s], key=True)
                for limb, s in todo:
                    ob[f'ik_{limb}_{s}'] = 0.0
        for limb, s in todo:
            ob[f'ik_{limb}_{s}'] = 1.0
        sc.frame_set(keep)
        self.report({'INFO'}, f'IK keyed on frames {f0}-{f1}')
        return {'FINISHED'}


class DLRIG_OT_bake_fk(bpy.types.Operator):
    """Key the FK arm and leg bones on every frame so they follow the current (IK) animation, then switch to FK"""
    bl_idname = 'dlrig.bake_fk'
    bl_label = 'Convert Animation to FK'
    bl_options = {'REGISTER', 'UNDO'}
    limbs: bpy.props.EnumProperty(items=[('ALL', 'Arms and legs', ''), ('LEGS', 'Legs', ''), ('ARMS', 'Arms', '')])

    def execute(self, context):
        ob = rig(context)
        sc = context.scene
        todo = [(limb, s) for limb in limb_list(ob) for s in 'LR' if f'ik_{limb}_{s}' in ob and
                (self.limbs == 'ALL' or (self.limbs == 'LEGS') == limb.endswith('leg'))]
        bones = {t: limb_names(*t)[:3] + foot_names(ob, *t)[3:] for t in todo}
        f0, f1 = frame_range(context)
        keep = sc.frame_current
        channelbag(ob)
        with FastEval(ob):
            for f in range(f0, f1 + 1):
                sc.frame_set(f)
                for limb, s in todo:
                    ob[f'ik_{limb}_{s}'] = 1.0
                update(context)
                mats = {t: {n: ob.pose.bones[n].matrix.copy() for n in bones[t]} for t in todo}
                for limb, s in todo:
                    ob[f'ik_{limb}_{s}'] = 0.0
                update(context)
                for t in todo:
                    for n in bones[t]:
                        set_matrix(context, ob, n, mats[t][n])
                        update(context)
                        key_bone(ob.pose.bones[n])
        cb = channelbag(ob)
        for limb, s in todo:
            f = cb.fcurves.find(f'["ik_{limb}_{s}"]')
            if f:
                cb.fcurves.remove(f)
            ob[f'ik_{limb}_{s}'] = 0.0
        sc.frame_set(keep)
        self.report({'INFO'}, f'FK keyed on frames {f0}-{f1}')
        return {'FINISHED'}


class DLRIG_OT_switch_parent(bpy.types.Operator):
    """Make this control follow another bone, without it jumping"""
    bl_idname = 'dlrig.switch_parent'
    bl_label = 'Switch Parent'
    bl_options = {'REGISTER', 'UNDO'}
    bone: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        ob = rig(context)
        prop = self.bone + '_parent'
        pb = ob.pose.bones[self.bone]
        key = autokey(context) or keyed_anyway(ob, [prop], [self.bone])
        m = pb.matrix.copy()
        ob[prop] = self.index
        update(context)
        if pb.constraints:
            # pb.matrix = m ignores constraints (the weapon's hold), but they only put a matrix in front of the keys
            pb.matrix_basis = pb.matrix_basis @ pb.matrix.inverted() @ m
        else:
            pb.matrix = m
        update(context)
        if key:
            ob.keyframe_insert(f'["{prop}"]', group='Parents')
            key_bone(pb)
        return {'FINISHED'}


class DLRIG_OT_switch_follow(bpy.types.Operator):
    """Switch whether this bone follows the body or keeps its own angle, without it jumping"""
    bl_idname = 'dlrig.switch_follow'
    bl_label = 'Switch Follow'
    bl_options = {'REGISTER', 'UNDO'}
    prop: bpy.props.StringProperty()

    def execute(self, context):
        ob = rig(context)
        bone = ob['isolate'][self.prop]
        pb = ob.pose.bones[bone]
        key = autokey(context) or keyed_anyway(ob, [self.prop], [bone])
        m = pb.matrix.copy()
        ob[self.prop] = 0.0 if ob[self.prop] >= 0.5 else 1.0
        update(context)
        set_matrix(context, ob, bone, m)
        update(context)
        if key:
            ob.keyframe_insert(f'["{self.prop}"]', group='Follow')
            key_bone(pb, loc=False)
        return {'FINISHED'}


# ---------------------------------------------------------------- game animations

_clips = {}


def anim_library(ob):
    # the add-on's Export Animations writes <hero>_anims.blend next to rigs it built earlier, which have no path set
    return bpy.path.abspath(ob.get('anim_library') or f'//{ob["dlrig"]}_anims.blend')


def clip_items(self, context):
    ob = rig(context)
    path = anim_library(ob) if ob else ''
    # kept in a module dict: Blender reads the item strings after the callback returns
    if path not in _clips:
        try:
            with bpy.data.libraries.load(path) as (src, _dst):
                names = sorted(src.actions)
        except OSError:
            names = []
        _clips[path] = [(n, n[5:] if n.startswith('game_') else n, '') for n in names]
    return _clips[path]


def append_clip(ob, name):
    with bpy.data.libraries.load(anim_library(ob)) as (_src, dst):
        dst.actions = [name]
    a = dst.actions[0]
    a.use_fake_user = False
    cb = a.layers[0].strips[0].channelbags[0]
    # the twist bones with a Twist constraint are rebuilt by it from the same inputs the game uses
    # the vertex cloth bones follow the body through their Cloth Follow constraint, so the clip's keys for them
    # would count twice
    driven = {b.name for b in ob.pose.bones if 'Twist' in b.constraints or 'Cloth Follow' in b.constraints}
    for f in [f for f in cb.fcurves if f.data_path.startswith('pose.bones["') and f.data_path.split('"')[1] in driven]:
        cb.fcurves.remove(f)
    return a


def stay_in_place(ob, cb):
    """Drop the clip's horizontal travel: the game moves the character through root_motion (the pelvis rides it), so
    its keys lose their ground-plane part and keep the vertical one (jumps) and the turn."""
    if 'root_motion' not in ob.pose.bones:
        return
    path = 'pose.bones["root_motion"].location'
    curves = {f.array_index: f for f in cb.fcurves if f.data_path == path}
    if not curves:
        return
    # root_motion rests on its side, so its local axes aren't the armature's
    rest = ob.data.bones['root_motion'].matrix_local.to_3x3()
    inv = rest.inverted()
    frames = sorted({k.co[0] for f in curves.values() for k in f.keyframe_points})
    def armature_loc(fr):
        return rest @ Vector([curves[i].evaluate(fr) if i in curves else 0.0 for i in range(3)])
    # held where the first frame has it, so the clip's first pose doesn't move
    start = armature_loc(frames[0])
    target = {}
    for fr in frames:
        loc = armature_loc(fr)
        loc.x, loc.y = start.x, start.y
        target[fr] = inv @ loc
    for i, f in curves.items():
        for k in f.keyframe_points:
            d = target[k.co[0]][i] - k.co[1]
            k.co[1] += d
            k.handle_left[1] += d
            k.handle_right[1] += d
        f.update()


def body_bones(ob):
    helpers = ('CTRL_', FACE, 'PHYS-', 'TW-', 'IKC-', 'IKE-', 'IKT-', 'IKR-', 'IKS-', 'MCH-')
    return [b for b in ob.pose.bones if not b.name.startswith(helpers)]


class DLRIG_OT_game_anim(bpy.types.Operator):
    """Use one of the hero's in-game animations"""
    bl_idname = 'dlrig.game_anim'
    bl_label = 'Game Animation'
    bl_options = {'REGISTER', 'UNDO'}
    bl_property = 'clip'
    clip: bpy.props.EnumProperty(items=clip_items, name='Animation')
    mode: bpy.props.EnumProperty(items=[
        ('NEW', 'New Action', 'Load the clip as a new action you can edit; arms and legs switch to FK'),
        ('POSE', 'Pose Only', "Copy the clip's first frame onto the current pose (keyed when auto-key is on)"),
        ('INSERT', 'Insert at Frame', 'Copy the clip into the current action, starting at the current frame'),
    ])

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        ob = rig(context)
        sc = context.scene
        clip = append_clip(ob, self.clip)
        cb_src = clip.layers[0].strips[0].channelbags[0]
        if sc.dlrig_in_place:
            stay_in_place(ob, cb_src)
        mech_on = ob.get('mech_ik', 0.0) > 0.5
        clip_off = ob.get('clip_off', ['weapon_hold'])
        if self.mode != 'INSERT':
            for p in clip_off:
                if p in ob:
                    ob[p] = 0.0
        if ob.get('stages'):
            # a stage's clips move its own bones only (the patrons' weakened core): show that stage
            stage = next((i for key, i in ob.get('stage_models', {}).items()
                          if self.clip.startswith(f'game_{key}_')), 0)
            if ob.get('stage', 0) != stage:
                ob['stage'] = stage
                ob.update_tag()
        # an extra model's clips key its own <key>__ bones only (the hero's clips can share its name prefix)
        keyed = {f.data_path.split('"')[1] for f in cb_src.fcurves if f.data_path.startswith('pose.bones["')}
        for key in ob.get('extra_models', {}):
            if keyed and all(b.startswith(key + '__') for b in keyed) and not ob.get(f'show_{key}', 0):
                ob[f'show_{key}'] = 1
                ob.update_tag()
        start = clip.frame_range[0]
        name = self.clip[5:] if self.clip.startswith('game_') else self.clip
        if self.mode == 'NEW':
            clip.name = name
            clip['dlrig_clips'] = [{'clip': name, 'first': float(start), 'last': float(clip.frame_range[1])}]
            reset_bones(ob, body_bones(ob))
            ob.animation_data_create()
            ob.animation_data.action = clip
            ob.animation_data.action_slot = clip.slots[0]
            for p in ik_props(ob):
                ob[p] = 0.0
            sc.frame_start = int(start)
            sc.frame_end = max(int(math.ceil(clip.frame_range[1])), sc.frame_start + 1)
            sc.frame_set(sc.frame_start)
            if sc.dlrig_phys_auto:
                bpy.ops.dlrig.bake_physics()
            return {'FINISHED'}
        if self.mode == 'POSE':
            def pose():
                for f in cb_src.fcurves:
                    ob.path_resolve(f.data_path)[f.array_index] = f.evaluate(start)
            set_pose(context, ob, pose, mech_on)
        else:
            recorded = clips_in(ob.animation_data.action if ob.animation_data else None)
            insert_clip(ob, channelbag(ob), cb_src, sc.frame_current, start, clip.frame_range[1])
            key_switches(ob, {p: 0.0 for p in clip_off}, sc.frame_current,
                         sc.frame_current + clip.frame_range[1] - start)
            # clip ends sit a hair under a whole frame (32.99999)
            sc.frame_end = max(sc.frame_end, math.ceil(sc.frame_current + clip.frame_range[1] - start - 1e-3))
            act = ob.animation_data.action
            first = float(sc.frame_current)
            last = first + clip.frame_range[1] - start
            # the clips it overwrote are gone
            recorded = [c for c in recorded if c['last'] <= first or c['first'] >= last]
            recorded.append({'clip': name, 'first': first, 'last': last})
            act['dlrig_clips'] = sorted(recorded, key=lambda c: c['first'])
            if act.use_frame_range:
                act.frame_end = max(act.frame_end, sc.frame_end)
            for p in ik_props(ob):
                ob[p] = 0.0
        bpy.data.actions.remove(clip)
        update(context)
        return {'FINISHED'}


def clips_in(act):
    """[{clip, first, last}]: the game clips the action plays and their frames (Clip Effects reads them). An action loaded before
    they were recorded counts as the clip it's named after; one that isn't a clip has no effects anyway."""
    if act is None:
        return []
    if 'dlrig_clips' in act:
        return [c.to_dict() for c in act['dlrig_clips']]
    return [{'clip': re.sub(r'\.\d{3}$', '', act.name).removeprefix('game_'), 'first': float(act.frame_range[0]),
             'last': float(act.frame_range[1])}]


def set_pose(context, ob, pose, mech_on, ends=None):
    """Reset the body, let pose() set FK values, then move the IK (and mech) controls that were on onto it. ends:
    {limb end bone: armature-space matrix} for IK ends that go elsewhere."""
    ends = ends or {}
    ik_on = {p: ob[p] for p in ik_props(ob)}
    reset_bones(ob, body_bones(ob))
    pose()
    for p in ik_on:
        ob[p] = 0.0
    update(context)
    for p, v in ik_on.items():
        if v > 0.5:
            limb, s = p[3:].rsplit('_', 1)
            ik_from_fk(context, ob, limb, s, end_m=ends.get(limb_names(limb, s)[2]))
            ob[p] = 1.0
    if mech_on:
        mech_from_fk(context, ob)
    if autokey(context):
        for pb in body_bones(ob):
            key_bone(pb)


def idle_pose(context, ob):
    """The body as on the first frame of the clip the weapon hold came from (rig['idle_clip']), with the weapon and
    held props kept in their default hold."""
    for p in ob.get('clip_off', []):
        if p in ob:
            ob[p] = 1.0
    hold = ob.get('prop_pose', {})
    skip = set(hold) | {'weapon', 'weaponPivot'}
    pbs = ob.pose.bones
    # the twist and cloth bones are rebuilt by their constraints from the bones around them
    bones = {b: v for b, v in ob['idle_pose'].items() if b in pbs and b not in skip
             and 'Twist' not in pbs[b].constraints and 'Cloth Follow' not in pbs[b].constraints}

    def pose():
        for b, v in bones.items():
            pb = pbs[b]
            pb.location, pb.rotation_quaternion, pb.scale = v[0:3], v[3:7], v[7:10]
    grip = {h: Matrix([v[i:i + 4] for i in range(0, 16, 4)]) for h, v in ob.get('idle_grip', {}).items()}
    set_pose(context, ob, pose, ob.get('mech_ik', 0.0) > 0.5, grip)


class DLRIG_OT_idle_pose(bpy.types.Operator):
    """Pose the whole body as the game's idle the weapon hold comes from (weapon and props stay held)"""
    bl_idname = 'dlrig.idle_pose'
    bl_label = 'Idle Pose'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and 'idle_pose' in ob

    def execute(self, context):
        idle_pose(context, rig(context))
        update(context)
        return {'FINISHED'}


def rest_value(ob, path, index):
    """What reset_bones() would give this channel, or None for channels it doesn't cover."""
    if not path.startswith('pose.bones["'):
        return None
    bone, prop = path.split('"')[1], path.rsplit('.', 1)[1]
    hold = held_pose(ob)
    if bone in hold:
        v = list(hold[bone])
        held = {'location': v[0:3], 'rotation_quaternion': v[3:7], 'scale': v[7:10]}
        if prop in held:
            return held[prop][index]
    if prop == 'scale' or (prop == 'rotation_quaternion' and index == 0):
        return 1.0
    if prop in ('location', 'rotation_quaternion', 'rotation_euler'):
        return 0.0
    return None


def insert_clip(ob, cb, cb_src, at, start, end):
    # the clips key a channel that doesn't move once, at their first frame, and a curve interpolates between whatever
    # keys it has, so a channel still on that one key from the first clip would glide over the whole of it towards the
    # inserted clip's values (Shiv's coat swung round his shoulder all through an idle once a slide was inserted after
    # it). Every touched channel is pinned on both sides of the inserted clip: the old animation keeps its value up to
    # the frame before, the clip holds its own from its first frame to its last, and channels only one of them keys
    # sit at rest in the other
    off = at - start
    c0, c1 = at, end + off
    old = {(f.data_path, f.array_index): f for f in cb.fcurves
           if f.keyframe_points and not f.data_path.startswith('pose.bones["PHYS-')}
    ranges = [f.range() for f in old.values()]
    before = any(r[0] < c0 for r in ranges)
    after = any(r[1] > c1 for r in ranges)
    body = {b.name for b in body_bones(ob)}
    src = {(f.data_path, f.array_index): f for f in cb_src.fcurves}
    touched = set(src) | {k for k in old if k[0].startswith('pose.bones["') and k[0].split('"')[1] in body
                          and rest_value(ob, *k) is not None}
    for key in touched:
        dst = old.get(key)
        f = src.get(key)
        rest = rest_value(ob, *key)
        if dst:
            # a channel keyed once holds that value over the whole old action, not just up to its key
            outside = [(c0 - 1, dst.evaluate(c0 - 1)) if before else None,
                       (c1 + 1, dst.evaluate(c1 + 1)) if after else None]
        else:
            if rest is None and f is None:
                continue
            dst = new_fcurve(cb, key[0], key[1], f.group.name if f and f.group else '')
            outside = [(c0 - 1, rest) if before and rest is not None else None,
                       (c1 + 1, rest) if after and rest is not None else None]
        pts = dst.keyframe_points
        # the old keys under the inserted clip would show through wherever the clip keys a channel only once
        for i in reversed([i for i, k in enumerate(pts) if c0 - 1 < k.co[0] < c1 + 1]):
            pts.remove(pts[i], fast=True)
        for fr_val in outside:
            if fr_val:
                pts.insert(fr_val[0], fr_val[1], options={'FAST'})
        if f:
            for k in f.keyframe_points:
                pts.insert(k.co[0] + off, k.co[1], options={'FAST'})
            ends = [(c0, f.evaluate(start)), (c1, f.evaluate(end))]
        else:
            ends = [(c0, rest), (c1, rest)]
        for fr, v in ends:
            pts.insert(fr, v, options={'FAST'})
        dst.update()


def key_switches(ob, values, c0, c1):
    """Holds rig switches ({prop: value}, e.g. weapon_hold) at value over frames c0..c1 of the current action and
    keeps what the rest of the action had: a game clip places the weapon itself, a retargeted one leaves it in hand,
    and one action can hold both. Call before ob's props are changed; an action with nothing outside c0..c1 just
    gets the props set."""
    cb = channelbag(ob)
    ranges = [f.range() for f in cb.fcurves if f.keyframe_points]
    before = any(r[0] < c0 for r in ranges)
    after = any(r[1] > c1 for r in ranges)
    for p, v in values.items():
        if p not in ob:
            continue
        path = f'["{p}"]'
        fc = cb.fcurves.find(path)
        if fc is None and (ob[p] == v or not (before or after)):
            ob[p] = v
            continue
        old = fc.evaluate if fc else (lambda _f, x=float(ob[p]): x)
        outside = [(c0 - 1, old(c0 - 1)) if before else None, (c1 + 1, old(c1 + 1)) if after else None]
        if fc is None:
            fc = new_fcurve(cb, path, 0, 'Parts')
        pts = fc.keyframe_points
        for i in reversed([i for i, k in enumerate(pts) if c0 - 1 < k.co[0] < c1 + 1]):
            pts.remove(pts[i], fast=True)
        for fr_val in outside + [(c0, v), (c1, v)]:
            if fr_val:
                pts.insert(fr_val[0], fr_val[1], options={'FAST'})
        for k in pts:
            k.interpolation = 'CONSTANT'
        fc.update()
        ob[p] = v


IDLE_TRACK = 'Idle motion'
IDLE_CLIPS = ('game_out_of_combat_stand_idle', 'game_weapon_stand_idle', 'game_primary_stand_idle',
              'game_stand_idle', 'game_item_stand_idle', 'game_primary_idle_no_target', 'game_idle')


def idle_clip(context):
    names = {c[0] for c in clip_items(None, context)}
    return next((c for c in IDLE_CLIPS if c in names),
                next((n for n in sorted(names) if 'stand_idle' in n), next((n for n in sorted(names) if 'idle' in n), None)))
IDLE_BONES = ('pelvis', 'spine_0', 'spine_1', 'spine_2', 'spine_3', 'up_body_0', 'neck_0', 'head', 'clavicle_L',
              'clavicle_R')


class DLRIG_OT_idle_layer(bpy.types.Operator):
    """Layer the breathing and sway of one of the game's idles on top of your animation (an NLA track in
Combine mode, so your own keys still work; change its strength in the panel)"""
    bl_idname = 'dlrig.idle_layer'
    bl_label = 'Add Idle Motion'
    bl_options = {'REGISTER', 'UNDO'}
    clip: bpy.props.StringProperty(default='')
    strength: bpy.props.FloatProperty(default=1.0, min=0.0, max=2.0)

    def execute(self, context):
        ob = rig(context)
        sc = context.scene
        ad = ob.animation_data or ob.animation_data_create()
        remove_idle(ob)
        clip = self.clip or idle_clip(context)
        if not clip:
            self.report({'ERROR'}, 'No idle clip among the game animations')
            return {'CANCELLED'}
        src = append_clip(ob, clip)
        cb_src = src.layers[0].strips[0].channelbags[0]
        f0, f1 = int(src.frame_range[0]), int(src.frame_range[1])
        act = bpy.data.actions.new(IDLE_TRACK)
        slot = act.slots.new('OBJECT', ob.name)
        act.layers.new('Layer').strips.new(type='KEYFRAME')
        cb = act.layers[0].strips[0].channelbag(slot, ensure=True)
        for bone in [b for b in IDLE_BONES if b in ob.pose.bones]:
            path_q = f'pose.bones["{bone}"].rotation_quaternion'
            path_l = f'pose.bones["{bone}"].location'
            fq = [cb_src.fcurves.find(path_q, index=i) for i in range(4)]
            fl = [cb_src.fcurves.find(path_l, index=i) for i in range(3)]
            if not any(fq) and not any(fl):
                continue

            def q_at(f):
                return Quaternion([c.evaluate(f) if c else (1.0 if i == 0 else 0.0) for i, c in enumerate(fq)]).normalized()

            def l_at(f):
                return Vector([c.evaluate(f) if c else 0.0 for c in fl])

            q0, l0 = q_at(f0), l_at(f0)
            out_q = [new_fcurve(cb, path_q, i, bone) for i in range(4)]
            out_l = [new_fcurve(cb, path_l, i, bone) for i in range(3)]
            for f in range(f0, f1 + 1):
                dq = q0.inverted() @ q_at(f)
                dl = l_at(f) - l0
                for i in range(4):
                    out_q[i].keyframe_points.insert(f, dq[i], options={'FAST'})
                for i in range(3):
                    out_l[i].keyframe_points.insert(f, dl[i], options={'FAST'})
        bpy.data.actions.remove(src)
        track = ad.nla_tracks.new()
        track.name = IDLE_TRACK
        start = sc.frame_start
        strip = track.strips.new(IDLE_TRACK, start, act)
        strip.action_slot = slot
        strip.blend_type = 'COMBINE'
        strip.extrapolation = 'HOLD'
        length = max(1, f1 - f0)
        strip.repeat = max(1.0, math.ceil((sc.frame_end - start + 1) / length) + 1)
        strip.use_animated_influence = True
        context.scene.dlrig_idle_strength = self.strength
        set_idle_strength(ob, self.strength)
        ad.action_blend_type = 'COMBINE'
        update(context)
        return {'FINISHED'}


def set_idle_strength(ob, value):
    strip = idle_strip(ob)
    if not strip:
        return
    fc = strip.fcurves.find('influence')
    if fc is None:
        strip.keyframe_insert('influence')
        fc = strip.fcurves.find('influence')
    fc.keyframe_points.clear()
    fc.keyframe_points.insert(strip.frame_start, value)
    fc.update()
    ob.update_tag(refresh={'TIME'})


def idle_strip(ob):
    ad = ob.animation_data
    track = ad and ad.nla_tracks.get(IDLE_TRACK)
    return track.strips[0] if track and track.strips else None


def remove_idle(ob):
    ad = ob.animation_data
    if not ad:
        return
    track = ad.nla_tracks.get(IDLE_TRACK)
    if track:
        acts = [st.action for st in track.strips]
        ad.nla_tracks.remove(track)
        for a in acts:
            if a and a.users == 0:
                bpy.data.actions.remove(a)


class DLRIG_OT_remove_idle(bpy.types.Operator):
    """Remove the idle motion layer"""
    bl_idname = 'dlrig.remove_idle'
    bl_label = 'Remove'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        remove_idle(rig(context))
        update(context)
        return {'FINISHED'}


# ---------------------------------------------------------------- physics (secondary motion)


def seg_closest(p, a, b):
    ab = b - a
    t = 0.0 if ab.length_squared < 1e-12 else min(max((p - a).dot(ab) / ab.length_squared, 0.0), 1.0)
    return a + ab * t, t


# neighbouring apron chains skin the same panel; without links a leg between them parts them like curtains
CLOTH_LINKS = [('apron_outer_0_L', 'apron_inner_0_L'), ('apron_inner_0_L', 'apron_inner_0_R'),
               ('apron_inner_0_R', 'apron_outer_0_R')]


def collide_point(p, rad, cp, w, allow):
    for k, (a0, a1, b0, b1, r0, r1) in enumerate(cp):
        a, b = a0.lerp(a1, w), b0.lerp(b1, w)
        q, t = seg_closest(p, a, b)
        # the game's capsules overlap some of the cloth at rest, so the radius is capped at the rest-pose
        # distance (else the apron would pop off the hips)
        r = min(r0 + (r1 - r0) * t + rad, allow[k])
        d = p - q
        if d.length_squared < r * r:
            p = q + (d.normalized() if d.length > 1e-9 else Vector((0, -1, 0))) * r
    return p


def simulate(cfg, goals, caps, fps, settings, allow, warm, links=(), link_allow=()):
    """goals[key][chain][joint] -> world positions from the animation; caps[key] -> [(a0, a1, b0, b1, r0, r1)].
    allow[chain][joint][capsule] caps the collision radius at the rest-pose distance. warm is the list of
    keys to run before recording frames. links are (chain, chain) pairs held at their animated spacing, whose
    midpoints also collide (link_allow[link][joint][capsule]). Position-based: inertia, gravity, a pull towards
    the animated pose (the game's goal strength), bend stiffness, fixed segment lengths, capsule collisions."""
    frames = sorted(k for k in goals if isinstance(k, int))
    sub = settings['substeps']
    dt = 1.0 / fps / sub
    g = 9.81 * settings['gravity'] * dt * dt
    damp = 1.0 - (1.0 - settings['damping']) ** (1.0 / sub)
    collide = settings['collide']
    chains = cfg['chains']
    lengths = [[(goals[frames[0]][ci][j + 1] - goals[frames[0]][ci][j]).length for j in range(len(c['joints']) - 1)]
               for ci, c in enumerate(chains)]
    pull = []
    for c in chains:
        row = []
        for j in c['joints']:
            k = min(1.0, 2.0 * (j['goal_strength'] ** 2) * settings['stiffness'])
            row.append(1.0 - (1.0 - k) ** (1.0 / sub))
        pull.append(row)
    bend = [[min(1.0, j['bend'] * 0.35 * settings['stiffness']) for j in c['joints']] for c in chains]
    # rigs built before builder 10 have no stray radii: no limit, as before
    stray = [[(j.get('stray', 0.0), j.get('stray_relax', 1.0)) for j in c['joints']] for c in chains]
    # free joints between two held ones (Venator's gun chain to its ring, Baba's beads): the forward pass alone only
    # hangs them off the first, so the last segment stretched and the rotations left the held end behind
    spans = []
    for c in chains:
        row, a = [], 0
        for j in range(1, len(c['joints'])):
            if not c['joints'][j]['simulate']:
                if j - a > 1:
                    row.append((a, j))
                a = j
        spans.append(row)

    def toward(p, q, L, fallback):
        d = p - q
        return q + (d.normalized() if d.length > 1e-9 else fallback.normalized()) * L

    def chain_pass(ci, G, cp, w):
        js = chains[ci]['joints']
        P = pos[ci]
        for j in range(1, len(js)):
            if not js[j]['simulate']:
                continue
            if j >= 2 and bend[ci][j] > 0:
                ga, gb = G[j - 1] - G[j - 2], P[j - 1] - P[j - 2]
                if ga.length_squared > 1e-12 and gb.length_squared > 1e-12:
                    want = P[j - 1] + ga.rotation_difference(gb) @ (G[j] - G[j - 1])
                    P[j] = P[j].lerp(want, bend[ci][j])
            if collide:
                P[j] = collide_point(P[j], js[j]['radius'], cp, w, allow[ci][j])
            # the game's leash on the animated place: keeps Venator's gun beads looped outside the gun, which
            # has no collision
            r, relax = stray[ci][j]
            if r > 0:
                d = P[j] - G[j]
                if d.length > r:
                    P[j] = P[j] - d * ((d.length - r) / d.length * relax)
            seg = P[j] - P[j - 1]
            L = lengths[ci][j - 1]
            P[j] = P[j - 1] + (seg.normalized() if seg.length > 1e-9 else (G[j] - G[j - 1]).normalized()) * L
        for a, b in spans[ci]:
            for _ in range(4):
                for j in range(b - 1, a, -1):
                    P[j] = toward(P[j], P[j + 1], (G[j + 1] - G[j]).length, G[j] - G[j + 1])
                for j in range(a + 1, b):
                    P[j] = toward(P[j], P[j - 1], (G[j] - G[j - 1]).length, G[j] - G[j - 1])

    def link_pass(Gs, cp, w):
        for li, (ca, cb) in enumerate(links):
            ja, jb = chains[ca]['joints'], chains[cb]['joints']
            for j in range(1, min(len(ja), len(jb))):
                if not (ja[j]['simulate'] and jb[j]['simulate']):
                    continue
                Pa, Pb = pos[ca], pos[cb]
                rest = (Gs[cb][j] - Gs[ca][j]).length
                d = Pb[j] - Pa[j]
                if d.length > 1e-9:
                    fix = d * (0.5 * (d.length - rest) / d.length)
                    Pa[j] = Pa[j] + fix
                    Pb[j] = Pb[j] - fix
                if collide:
                    m = (Pa[j] + Pb[j]) * 0.5
                    push = collide_point(m, 0.5 * (ja[j]['radius'] + jb[j]['radius']), cp, w, link_allow[li][j]) - m
                    Pa[j] = Pa[j] + push
                    Pb[j] = Pb[j] + push

    first = goals[warm[0]]
    pos = [[p.copy() for p in ch] for ch in first]
    prev = [[p.copy() for p in ch] for ch in first]
    out = {}
    passes = [('warm', warm), ('rec', frames)]
    last_goal = first
    for kind, seq in passes:
        for f in seq:
            gl, cp = goals[f], caps[f]
            gf = Vector(settings['down'][f]) * g
            for k in range(1, sub + 1):
                w = k / sub
                Gs = []
                for ci, c in enumerate(chains):
                    js = c['joints']
                    G = [last_goal[ci][j].lerp(gl[ci][j], w) for j in range(len(js))]
                    Gs.append(G)
                    P, Q = pos[ci], prev[ci]
                    P[0] = G[0]
                    Q[0] = G[0]
                    for j in range(1, len(js)):
                        if not js[j]['simulate']:
                            P[j] = G[j]
                            Q[j] = G[j]
                            continue
                        v = (P[j] - Q[j]) * (1.0 - damp)
                        Q[j] = P[j].copy()
                        P[j] = P[j] + v + gf * js[j]['gravity']
                        P[j] = P[j].lerp(G[j], pull[ci][j])
                for ci in range(len(chains)):
                    chain_pass(ci, Gs[ci], cp, w)
                if links:
                    link_pass(Gs, cp, w)
                    for ci in {c for pair in links for c in pair}:
                        chain_pass(ci, Gs[ci], cp, w)
            last_goal = gl
            if kind == 'rec':
                out[f] = [[p.copy() for p in ch] for ch in pos]
    return out


def simulate_cloth(cloth, goals, caps, fps, settings, allow, seq):
    """Vertex cloth (Abrams' coat): goals[key] -> (n, 3) world positions of every node without simulation; fixed
    nodes stay on theirs. Position-based like simulate(): inertia, gravity, the game's two animation attractions
    (force: the share of the goal's own motion a node takes along, vertex: a pull towards the goal), rods kept
    between their min and max length (the game's), capsule collisions. Returns {key: (n, 3)} for the keys after the
    warm-up."""
    import numpy as np
    nodes, rods = cloth['nodes'], np.array(cloth['rods'], float).reshape(-1, 4)
    free = np.array([nd['free'] for nd in nodes])
    a, b = rods[:, 0].astype(int), rods[:, 1].astype(int)
    lo, hi = rods[:, 2], rods[:, 3]
    inv = free.astype(float)
    wa, wb = inv[a], inv[b]
    wsum = np.maximum(wa + wb, 1e-9)
    count = np.maximum(np.bincount(a, wa > 0, len(nodes)) + np.bincount(b, wb > 0, len(nodes)), 1)[:, None]
    rad = np.array([nd['radius'] for nd in nodes])
    sub = settings['substeps']
    dt = 1.0 / fps / sub
    grav = 9.81 * settings['gravity'] * dt * dt
    gscale = np.array([nd['gravity'] for nd in nodes])[:, None]
    damp = 1.0 - (1.0 - settings['damping']) ** (1.0 / sub)
    # both attractions applied per 1/240 s (the game's cloth runs several iterations a tick; at 60 Hz Grey Talon's
    # apron flew up to his waist). Nodes near a belt take all of the body's motion (force 1) and are barely pulled;
    # without the force term they hung in world space and sagged off it, and a stiffer pull to make up for that
    # locked Pocket's coat hem to his hips so his knees went through it
    tick = dt * 240
    k = np.clip(np.array([nd['goal'] for nd in nodes]) * settings['stiffness'], 0, 1)
    pull = (1.0 - (1.0 - k) ** tick)[:, None]
    fa = np.clip(np.array([nd.get('force', 0.0) for nd in nodes]), 0, 1)
    keep = ((1.0 - fa) ** tick)[:, None] * (1.0 - damp)
    allow = np.asarray(allow)
    first = goals[seq[0]]
    P, Q = first.copy(), first.copy()
    last = first
    G = first
    out = {}
    for key in seq:
        G1 = goals[key]
        gk = np.array(settings['down'][key]) * grav
        for i in range(1, sub + 1):
            w = i / sub
            Gp, G = G, last + (G1 - last) * w
            vg = G - Gp
            v = vg + (P - Q - vg) * keep
            Q = P.copy()
            P = P + v + gk * gscale
            P += (G - P) * pull
            P[~free] = G[~free]
            for _ in range(8):
                d = P[b] - P[a]
                ln = np.linalg.norm(d, axis=1)
                tgt = np.clip(ln, lo, hi)
                corr = d * ((ln - tgt) / np.maximum(ln, 1e-9) / wsum)[:, None]
                delta = np.zeros_like(P)
                np.add.at(delta, a, corr * wa[:, None])
                np.add.at(delta, b, -corr * wb[:, None])
                P += delta / count
            if settings['collide']:
                for c, (a0, a1, b0, b1, r0, r1) in enumerate(caps[key]):
                    ca = np.array(a0.lerp(a1, w))
                    cb = np.array(b0.lerp(b1, w))
                    ab = cb - ca
                    t = np.clip(((P - ca) @ ab) / max(ab @ ab, 1e-12), 0, 1)
                    q = ca + t[:, None] * ab
                    r = np.minimum(r0 + (r1 - r0) * t + rad, allow[:, c])
                    dv = P - q
                    dl = np.linalg.norm(dv, axis=1)
                    hit = free & (dl < r) & (dl > 1e-9)
                    P[hit] = q[hit] + dv[hit] * (r[hit] / dl[hit])[:, None]
        last = G1
        if isinstance(key, int):
            out[key] = P.copy()
    return out


def cloth_goals(cloth, m, rest_inv, mw):
    """Every node where the body bones' blend (its follow weights) takes it, from world bone matrices m. Node rest
    positions are in armature space; mw puts them in the world like the bones."""
    import numpy as np
    out = np.zeros((len(cloth['nodes']), 3))
    for i, nd in enumerate(cloth['nodes']):
        p = mw @ Vector(nd['rest'])
        acc = Vector()
        tot = 0.0
        for bn, w in nd['follow'].items():
            if bn in m:
                acc += (m[bn] @ rest_inv[bn] @ p) * w
                tot += w
        out[i] = acc / tot if tot else p
    return out


def capsule_frames(cp_prev, cp):
    return [(a0, a1, b0, b1, r0, r1) for (a0, b0, r0, r1), (a1, b1, _, _) in zip(cp_prev, cp)]


def bake_cloth(ob, cloth, mats, rest_inv, rest_caps, lcaps, root, fps, settings, seq, frames):
    """Simulates the vertex cloth and keys each $cloth bone's PHYS- offset (armature axes). Returns the curves."""
    import numpy as np
    if not cloth['nodes']:
        return []
    mw = ob.matrix_world.copy()
    world = {k: cloth_goals(cloth, mats[k], rest_inv, mw) for k in seq}

    def to_local(k, P):
        m = np.array(root[k].inverted())
        return P @ m[:3, :3].T + m[:3, 3]
    goals = {k: to_local(k, world[k]) for k in seq}
    rest_p = [mw @ Vector(nd['rest']) for nd in cloth['nodes']]
    allow = [[(p - seg_closest(p, a, b)[0]).length for a, b in rest_caps] for p in rest_p] if rest_caps else \
        np.zeros((len(rest_p), 0))
    sim = simulate_cloth(cloth, goals, lcaps, fps, settings, allow, seq)
    sim = {k: v @ np.array(root[k])[:3, :3].T + np.array(root[k])[:3, 3] for k, v in sim.items()}
    goals = world
    to_arm = ob.matrix_world.inverted().to_3x3()
    cb = channelbag(ob)
    out = []
    for i, nd in enumerate(cloth['nodes']):
        name = 'PHYS-' + nd['name']
        if not nd['free'] or name not in ob.pose.bones:
            continue
        fcs = [new_fcurve(cb, f'pose.bones["{name}"].location', j, 'Physics') for j in range(3)]
        for fc in fcs:
            fc.keyframe_points.add(len(frames))
        for fi, f in enumerate(frames):
            d = to_arm @ Vector(sim[f][i] - goals[f][i])
            for j, fc in enumerate(fcs):
                kp = fc.keyframe_points[fi]
                kp.co = (f, d[j])
                kp.interpolation = 'LINEAR'
        out.append(fcs)
    return out


class DLRIG_OT_bake_physics(bpy.types.Operator):
    """Simulate the hair and cloth chains over the frame range (preview range if set) and key the result.
Uses the game's own cloth settings and body collision capsules"""
    bl_idname = 'dlrig.bake_physics'
    bl_label = 'Bake Physics'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ob = rig(context)
        sc = context.scene
        cfg = phys_config(ob)
        t0 = time.time()
        clear_physics(ob)
        pb = ob.pose.bones
        f0, f1 = frame_range(context)
        keep = sc.frame_current
        chain_bones = [[j['bone'] for j in c['joints']] for c in cfg['chains']]
        need = {b for bones in chain_bones for b in bones} | {c['bone'] for c in cfg['capsules']}
        need |= {pb[bones[0]].parent.name for bones in chain_bones}
        cloth = cfg.get('cloth') or {'nodes': [], 'rods': []}
        need |= {bn for nd in cloth['nodes'] for bn in nd['follow'] if bn in pb}
        if 'root_motion' in pb:
            need.add('root_motion')
        cap_local = [(Vector(c['p0']), Vector(c['p1']), c['r0'], c['r1'], c['bone']) for c in cfg['capsules']]
        mats, goals, caps = {}, {}, {}
        with FastEval(ob):
            for f in range(f0, f1 + 1):
                sc.frame_set(f)
                mw = ob.matrix_world
                m = {b: mw @ pb[b].matrix for b in need}
                mats[f] = m
                goals[f] = [[m[b].translation.copy() for b in bones] for bones in chain_bones]
                caps[f] = [(m[bn] @ p0, m[bn] @ p1, r0, r1) for p0, p1, r0, r1, bn in cap_local]
        frames = list(range(f0, f1 + 1))
        fps = sc.render.fps / sc.render.fps_base
        mw = ob.matrix_world
        rest = {b: mw @ ob.data.bones[b].matrix_local for b in need}
        rest_goals = [[rest[b].translation.copy() for b in bones] for bones in chain_bones]
        rest_caps = [(rest[bn] @ p0, rest[bn] @ p1) for p0, p1, _, _, bn in cap_local]
        rest_inv = {b: rest[b].inverted() for b in need}
        allow = [[[(p - seg_closest(p, a, b)[0]).length for a, b in rest_caps] for p in chain]
                 for chain in rest_goals]
        if sc.dlrig_phys_loop:
            warm = list(frames)
        else:
            # start from the rest pose and move into the first frame, so a leg that is already raised on
            # frame 1 sweeps the apron forward instead of starting inside it
            n = max(2, int(fps))
            warm = []
            for i in range(n):
                s = min(1.0, i / (0.6 * n))
                s = s * s * (3 - 2 * s)
                m = {b: rest[b].lerp(mats[f0][b], s) for b in need}
                key = ('warm', i)
                goals[key] = [[m[b].translation.copy() for b in bones] for bones in chain_bones]
                caps[key] = [(m[bn] @ p0, m[bn] @ p1, r0, r1) for p0, p1, r0, r1, bn in cap_local]
                warm.append(key)
                mats[key] = m
        seq = warm + frames
        caps2 = {}
        for i, f in enumerate(seq):
            caps2[f] = capsule_frames(caps[seq[i - 1] if i else f], caps[f])
        settings = {'substeps': 4, 'gravity': sc.dlrig_phys_gravity, 'damping': sc.dlrig_phys_damping,
                    'stiffness': sc.dlrig_phys_stiffness, 'collide': sc.dlrig_phys_collide,
                    'loop': sc.dlrig_phys_loop}
        idx = {bones[0]: ci for ci, bones in enumerate(chain_bones)}
        links = [(idx[a], idx[b]) for a, b in CLOTH_LINKS if a in idx and b in idx]
        link_allow = [[[((pa + pb) * 0.5 - seg_closest((pa + pb) * 0.5, a, b)[0]).length for a, b in rest_caps]
                       for pa, pb in zip(rest_goals[ca], rest_goals[cb])] for ca, cb in links]
        # simulated in the root motion's frame: a clip's travel would otherwise drag hair and coats out behind, and a
        # looping clip jumps back to its start every cycle
        root = {k: mats[k]['root_motion'] if 'root_motion' in need else mw for k in seq}
        inv = {k: m.inverted() for k, m in root.items()}
        # gravity in that frame: root_motion's rest axes have y up (static poses, the warm-up from rest), a clip's
        # keys turn it z up
        settings['down'] = {k: (m.to_3x3() @ Vector((0, 0, -1))).normalized() for k, m in inv.items()}
        lgoals = {k: [[inv[k] @ p for p in ch] for ch in goals[k]] for k in seq}
        lcaps = {k: [(inv[k] @ a0, inv[k] @ a1, inv[k] @ b0, inv[k] @ b1, r0, r1)
                     for a0, a1, b0, b1, r0, r1 in caps2[k]] for k in seq}
        sim = simulate(cfg, lgoals, lcaps, fps, settings, allow, warm, links, link_allow)
        sim = {f: [[root[f] @ p for p in ch] for ch in v] for f, v in sim.items()}
        cloth_curves = bake_cloth(ob, cloth, mats, rest_inv, rest_caps, lcaps, root, fps, settings, seq, frames)
        rest_rot = {b.name: b.matrix_local.to_quaternion() for b in ob.data.bones}
        cb = channelbag(ob)
        curves = {}
        for bones in chain_bones:
            for b in bones[:-1]:
                path = f'pose.bones["PHYS-{b}"].rotation_quaternion'
                curves[b] = [new_fcurve(cb, path, i, 'Physics') for i in range(4)]
                for fc in curves[b]:
                    fc.keyframe_points.add(len(frames))
        last = {}
        for fi, f in enumerate(frames):
            m = mats[f]
            for ci, bones in enumerate(chain_bones):
                parent = pb[bones[0]].parent.name
                final_parent = m[parent].to_quaternion()
                anim_parent = final_parent
                for j, b in enumerate(bones[:-1]):
                    a = goals[f][ci][j + 1] - goals[f][ci][j]
                    s_ = sim[f][ci][j + 1] - sim[f][ci][j]
                    r = a.rotation_difference(s_) if a.length > 1e-9 and s_.length > 1e-9 else Quaternion()
                    anim = m[b].to_quaternion()
                    final = r @ anim
                    p_name = bones[j - 1] if j else parent
                    rel = rest_rot[p_name].inverted() @ rest_rot[b]
                    la = (anim_parent @ rel).inverted() @ anim
                    lf = (final_parent @ rel).inverted() @ final
                    d = la.inverted() @ lf
                    d.normalize()
                    if b in last:
                        d.make_compatible(last[b])
                    last[b] = d
                    for i, fc in enumerate(curves[b]):
                        kp = fc.keyframe_points[fi]
                        kp.co = (f, d[i])
                        kp.interpolation = 'LINEAR'
                    anim_parent, final_parent = anim, final
        for fcs in list(curves.values()) + cloth_curves:
            for fc in fcs:
                fc.update()
        ob['physics'] = 1.0
        sc.frame_set(keep)
        self.report({'INFO'}, f'Physics baked for frames {f0}-{f1} in {time.time() - t0:.1f}s')
        return {'FINISHED'}


def clear_physics(ob):
    cb = channelbag(ob, create=False)
    if cb:
        for f in [f for f in cb.fcurves if f.data_path.startswith('pose.bones["PHYS-')]:
            cb.fcurves.remove(f)
    for b in ob.pose.bones:
        if b.name.startswith('PHYS-'):
            b.rotation_quaternion = (1, 0, 0, 0)
            b.location = (0, 0, 0)


class DLRIG_OT_clear_physics(bpy.types.Operator):
    """Remove the baked secondary motion from the current action"""
    bl_idname = 'dlrig.clear_physics'
    bl_label = 'Clear'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        clear_physics(rig(context))
        update(context)
        return {'FINISHED'}


@bpy.app.handlers.persistent
def dlrig_auto_physics(scene, *_args):
    if not scene.dlrig_phys_auto:
        return
    for ob in rigs():
        if not ob.animation_data or not ob.animation_data.action or not has_physics(ob):
            continue
        try:
            with bpy.context.temp_override(active_object=ob, object=ob):
                bpy.ops.dlrig.bake_physics()
        except RuntimeError as e:
            print('dlrig physics:', e)


def has_physics(ob):
    cfg = phys_config(ob)
    return bool(cfg.get('chains') or cfg.get('cloth', {}).get('nodes'))


# ---------------------------------------------------------------- panels


class DLRIG_PT_main(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = ''

    @classmethod
    def poll(cls, context):
        return rig(context) is not None

    def draw_header(self, context):
        ob = rig(context)
        self.layout.label(text=f"{rig_data(ob).get('HERO', ob['dlrig'])} Rig")

    def draw(self, context):
        ob = rig(context)
        col = self.layout.column(align=True)
        col.prop(context.scene.tool_settings, 'use_keyframe_insert_auto', text='Auto-Key', toggle=True,
                 icon='RECORD_OFF')
        # three buttons to a row get cut at the default sidebar width
        row = col.row(align=True)
        row.operator('dlrig.reset_pose', text='Reset Pose', icon='ARMATURE_DATA')
        if 'idle_pose' in ob:
            row.operator('dlrig.idle_pose', text='Idle Pose', icon='POSE_HLT')
        if FACE in ob.pose.bones:
            row = col.row(align=True)
            row.operator('dlrig.reset_face', text='Reset Face', icon='LOOP_BACK')
            row.operator('dlrig.key_face', text='Key Face', icon='KEY_HLT')
        col.prop(context.scene, 'dlrig_strength', text='Button strength', slider=True)


class DLRIG_PT_layers(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Bone Layers'
    bl_parent_id = 'DLRIG_PT_main'

    def draw(self, context):
        grid = self.layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for c in rig(context).data.collections_all:
            if c.bones:
                grid.prop(c, 'is_visible', text=c.name, toggle=True)


def rider_of(limb, ob):
    return next((r for r in ob.get('riders', {}) if limb.startswith(r + '_')), None)


def limb_rows(layout, ob, limbs, strip=''):
    """One row per limb: its name, then a left and a right button that switch FK/IK (showing the current mode)."""
    grid = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
    grid.label(text='')
    grid.label(text='Left')
    grid.label(text='Right')
    for limb in limbs:
        if not any(f'ik_{limb}_{s}' in ob for s in 'LR'):
            continue
        grid.label(text=limb[len(strip):].replace('_', ' ').capitalize())
        for s in 'LR':
            p = f'ik_{limb}_{s}'
            if p not in ob:
                grid.label(text='')
                continue
            is_ik = ob[p] >= 0.5
            op = grid.operator('dlrig.snap', text='IK' if is_ik else 'FK', depress=is_ik,
                               icon='CON_KINEMATIC' if is_ik else 'BONE_DATA')
            op.limb, op.side, op.to_ik = limb, s, not is_ik


class DLRIG_PT_body(bpy.types.Panel):
    """Click a limb's button to switch it between FK and IK; switching keeps the pose. In IK the rings still
    rotate the bones"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Arms & Legs (FK / IK)'
    bl_parent_id = 'DLRIG_PT_main'

    def draw(self, context):
        ob = rig(context)
        col = self.layout.column(align=True)
        limb_rows(col, ob, [lb for lb in limb_list(ob) if not rider_of(lb, ob)])
        col.separator()
        row = col.row(align=True)
        row.operator('dlrig.bake_ik', text='Animation to IK', icon='CON_KINEMATIC').limbs = 'ALL'
        row.operator('dlrig.bake_fk', text='Animation to FK', icon='BONE_DATA').limbs = 'ALL'
        tails = [t for t in ob.get('tails', []) if not rider_of(t, ob)]
        if tails:
            col.separator()
            for t in tails:
                tail_row(col, ob, t)
        if 'mech_ik' in ob:
            col.separator()
            col.prop(ob, '["mech_ik"]', text='Leg controls', slider=True)
            if 'turret_aim' in ob:
                col.prop(ob, '["turret_aim"]', text='Turret aim', slider=True)
            col.operator('dlrig.mech_snap', icon='SNAP_ON')


def tail_row(layout, ob, t, label=None):
    row = layout.row(align=True)
    row.prop(ob, f'["ik_{t}"]', text=f'{label or t.replace("_", " ").capitalize()} IK', slider=True)
    if f'stretch_{t}' in ob:
        row.prop(ob, f'["stretch_{t}"]', text='Stretch', slider=True)


class DLRIG_PT_riders(bpy.types.Panel):
    """Skeletons inside the hero's (Rat King's rats, Baba on her bench, Mo on Krill)"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Riders'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and bool(ob.get('riders'))

    def draw(self, context):
        ob = rig(context)
        for r in ob['riders']:
            box = self.layout.box()
            col = box.column(align=True)
            base = r.rstrip('0123456789')
            num = f' {int(r[len(base):]) + 1}' if r[len(base):] else ''
            col.label(text=base.replace('_', ' ').capitalize() + num)
            limb_rows(col, ob, [lb for lb in limb_list(ob) if rider_of(lb, ob) == r], strip=r + '_')
            for t in ob.get('tails', []):
                if rider_of(t, ob) == r:
                    tail_row(col, ob, t, label='Tail')
            parent_row(col, ob, r + '_root', 'Rides')
            for limb in limb_list(ob):
                if rider_of(limb, ob) == r:
                    ik_options(col, ob, limb, label=limb[len(r) + 1:], sliders=False)


class DLRIG_PT_weapon(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Weapon & Props'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and ('weapon_hold' in ob or 'prop_chain' in ob or 'prop_follow' in ob)

    def draw(self, context):
        ob = rig(context)
        col = self.layout.column(align=True)
        if 'weapon_hold' in ob:
            floats = not ob.get('weapon_anchor', 'hand_').startswith('hand_')
            col.prop(ob, '["weapon_hold"]', text='Weapon follows body' if floats else 'Weapon in hand', slider=True)
            parent_row(col, ob, 'weaponPivot', 'Follows')
        if 'prop_chain' in ob:
            col.separator()
            col.prop(ob, '["prop_chain"]', text='Chain follows prop', slider=True)
            col.label(text='Move the prop by its box', icon='INFO')
        if 'prop_follow' in ob:
            col.separator()
            col.prop(ob, '["prop_follow"]', text='Props follow body', slider=True)


def parent_row(layout, ob, bone, label):
    opts = ob.get('parent_options', {}).get(bone)
    if not opts:
        return
    if len(opts) > 3:
        # five choices don't fit beside a label in the sidebar's width
        layout.label(text=label)
        row = layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
    else:
        row = layout.split(factor=0.3, align=True)
        row.label(text=label)
        row = row.row(align=True)
    for i, lbl in enumerate(opts):
        op = row.operator('dlrig.switch_parent', text=lbl, depress=ob[bone + '_parent'] == i)
        op.bone, op.index = bone, i


class DLRIG_PT_ik(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'IK Options'
    bl_parent_id = 'DLRIG_PT_body'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return bool(ik_props(rig(context)))

    def draw_header(self, context):
        self.layout.prop(context.scene, 'dlrig_ik_selected', text='', icon='RESTRICT_SELECT_OFF')

    def draw(self, context):
        ob = rig(context)
        layout = self.layout
        limbs = [lb for lb in limb_list(ob) if not rider_of(lb, ob)]
        sides = {(lb, s) for lb in limbs for s in 'LR'}
        if context.scene.dlrig_ik_selected:
            sides = {t for t in sides if any(ob.pose.bones[n].select for n in limb_bones(ob, *t)
                                             if n in ob.pose.bones)}
            if not sides:
                layout.label(text='Select a limb bone', icon='INFO')
                return
        for limb in limbs:
            ik_options(layout, ob, limb, only={s for lb, s in sides if lb == limb})
        if any(foot_names(ob, 'leg', s) and ('leg', s) in sides for s in 'LR'):
            col = layout.column(align=True)
            col.prop(ob, '["foot_roll_break"]', text='Foot roll break')
            col.label(text='Heel arc: X rolls, Y banks, Z swivels', icon='INFO')
            col.label(text='Ankle ring turns the foot alone', icon='INFO')


def limb_bones(ob, limb, s):
    return limb_names(limb, s)[:5] + tweak_names(limb, s) + foot_names(ob, limb, s)


def ik_options(layout, ob, limb, label=None, sliders=True, only='LR'):
    for s, side in (('L', 'Left'), ('R', 'Right')):
        if f'ik_{limb}_{s}' not in ob or s not in only:
            continue
        col = layout.box().column(align=True) if sliders else layout.column(align=True)
        col.label(text=f'{side} {(label or limb).replace("_", " ")}')
        if sliders:
            row = col.row(align=True)
            row.prop(ob, f'["soft_{limb}_{s}"]', text='Soft', slider=True)
            row.prop(ob, f'["stretch_{limb}_{s}"]', text='Stretch', slider=True)
        _up, _lo, _end, ik, pole, _dist = limb_names(limb, s)
        parent_row(col, ob, ik, 'Follows')
        parent_row(col, ob, pole, 'Pole')


class DLRIG_PT_follow(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Head & Arms Follow'
    bl_parent_id = 'DLRIG_PT_body'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return bool(rig(context).get('isolate'))

    def draw(self, context):
        ob = rig(context)
        col = self.layout.column(align=True)
        for prop, bone in ob['isolate'].items():
            follows = ob[prop] >= 0.5
            name = {'head': 'Head'}.get(bone, f'{"Left" if bone.endswith("_L") else "Right"} FK arm')
            row = col.split(factor=0.4, align=True)
            row.label(text=name)
            row.operator('dlrig.switch_follow', text='Follows body' if follows else 'Keeps its angle',
                         depress=not follows).prop = prop


def wrapped_label(context, layout, text, icon='NONE'):
    """A label over as many lines as the sidebar needs (Blender cuts a long one with an ellipsis). Clip names have
    no spaces, so they also break at underscores. Same margins as the add-on's uitext.label."""
    import blf
    scale = context.preferences.system.ui_scale
    width = (context.region.width if context.region else 300) - (56 + (24 if icon != 'NONE' else 0)) * scale
    blf.size(0, context.preferences.ui_styles[0].widget.points * scale)
    lines = ['']
    for word in re.findall(r'[^ _]+_?\s*|\s+', text):
        if lines[-1] and blf.dimensions(0, (lines[-1] + word).rstrip())[0] > width:
            lines.append('')
        lines[-1] += word
    col = layout.column(align=True)
    for i, line in enumerate(lines):
        col.label(text=line.strip(), icon=icon if i == 0 else 'BLANK1' if icon != 'NONE' else 'NONE')


class DLRIG_PT_game(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Game Animations'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and os.path.exists(anim_library(ob))

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator('dlrig.game_anim', text='Load as New Action', icon='ACTION').mode = 'NEW'
        col.operator('dlrig.game_anim', text='Insert at Current Frame', icon='NLA_PUSHDOWN').mode = 'INSERT'
        col.operator('dlrig.game_anim', text='Copy Pose', icon='POSE_HLT').mode = 'POSE'
        col.prop(context.scene, 'dlrig_in_place')
        idle = idle_clip(context)
        wrapped_label(context, col, f'Idle motion uses {idle[5:]}' if idle else 'No idle clip found', icon='INFO')
        col.separator()
        strip = idle_strip(rig(context))
        if strip:
            row = col.row(align=True)
            row.prop(context.scene, 'dlrig_idle_strength', text='Idle motion', slider=True)
            row.operator('dlrig.remove_idle', text='', icon='X')
        else:
            col.operator('dlrig.idle_layer', text='Add Idle Motion (breathing, sway)', icon='MOD_WAVE')


class DLRIG_PT_physics(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Physics (hair, cloth)'
    bl_parent_id = 'DLRIG_PT_main'
    # after the add-on's Retarget Animation, which registers later and should follow Game Animations
    bl_order = 1
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and has_physics(ob)

    def draw(self, context):
        ob = rig(context)
        sc = context.scene
        col = self.layout.column(align=True)
        row = col.row(align=True)
        row.operator('dlrig.bake_physics', icon='PHYSICS')
        row.operator('dlrig.clear_physics', icon='X')
        col.prop(sc, 'dlrig_phys_auto')
        col.prop(ob, '["physics"]', text='Mix', slider=True)
        col.separator()
        col.prop(sc, 'dlrig_phys_stiffness', slider=True)
        col.prop(sc, 'dlrig_phys_damping', slider=True)
        col.prop(sc, 'dlrig_phys_gravity', slider=True)
        col.prop(sc, 'dlrig_phys_collide')
        col.prop(sc, 'dlrig_phys_loop')


class DLRIG_PT_expressions(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Expressions'
    bl_parent_id = 'DLRIG_PT_main'

    @classmethod
    def poll(cls, context):
        return rig_data(rig(context)).get('HAS_FACE', False)

    def draw(self, context):
        data = rig_data(rig(context))
        grid = self.layout.grid_flow(columns=3, align=True)
        for name in data['EXPRESSIONS']:
            grid.operator('dlrig.expression', text=name).name = name
        self.layout.label(text='Mouth shapes (lip sync)')
        grid = self.layout.grid_flow(columns=5, align=True)
        for name in data['VISEMES']:
            op = grid.operator('dlrig.expression', text=name)
            op.name = name
            op.viseme = True
        self.layout.label(text='Shift-click adds to the current face', icon='INFO')
        self.layout.operator('dlrig.save_pose_asset', icon='ASSET_MANAGER').face = True


class DLRIG_PT_parts(bpy.types.Panel):
    """The game's bodygroups: which meshes show (props, ammo, alternate arms)"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Parts'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        ob = rig(context)
        return ob is not None and bool(ob.get('body_groups') or ob.get('sliders') or ob.get('extra_models')
                                       or ob.get('stages') or ob.get('part_toggles') or 'glow' in ob)

    def draw(self, context):
        ob = rig(context)
        if ob.get('stages'):
            row = self.layout.row(align=True)
            row.label(text='Stage')
            for i, name in enumerate(ob['stages']):
                row.operator('dlrig.stage', text=name, depress=ob.get('stage', 0) == i).index = i
            if 'game_size' in ob:
                self.layout.prop(ob, '["game_size"]', text='Game Size', slider=True)
            for key, i in ob.get('stage_models', {}).items():
                if ob.get('stage', 0) == i:
                    parent_row(self.layout, ob, f'{key}__root', 'Follows')
        sets = ob.get('part_sets', {})
        for sname, options in sets.items():
            row = self.layout.row(align=True)
            row.label(text=sname)
            groups = {g for o in options.values() for g in o}
            for oname, chosen in options.items():
                on = all(ob.get(f'bodygroup_{g}', 0) == chosen.get(g, 0) for g in groups)
                op = row.operator('dlrig.part_set', text=oname, depress=on)
                op.set_name, op.option = sname, oname
        for key, label in ob.get('part_toggles', {}).items():
            row = self.layout.row(align=True)
            row.label(text=label)
            shown = part_shown(ob, key)
            for i, lbl in enumerate(('Hide', 'Show')):
                op = row.operator('dlrig.show_part', text=lbl, depress=shown == i)
                op.key, op.show = key, bool(i)
        if 'glow' in ob:
            self.layout.prop(ob, '["glow"]', text='Glow', slider=True)
        for sname in ob.get('sliders', []):
            key = 'slider_' + ''.join(c if c.isalnum() else '_' for c in sname.lower()).strip('_')
            if key in ob:
                self.layout.prop(ob, f'["{key}"]', text=sname, slider=True)
        for key, name in ob.get('extra_models', {}).items():
            box = self.layout.box().column(align=True)
            row = box.split(factor=0.4, align=True)
            row.label(text=name)
            row = row.row(align=True)
            for i, lbl in enumerate(('Hide', 'Show')):
                op = row.operator('dlrig.show_extra', text=lbl, depress=ob.get(f'show_{key}', 0) == i)
                op.key, op.show = key, bool(i)
            if ob.get(f'show_{key}', 0):
                parent_row(box, ob, f'{key}__root', 'Follows')
        # the sets cover the groups they name; the rest stay as switches
        covered = {g for options in sets.values() for o in options.values() for g in o}
        col = self.layout.column(align=True)
        for g, choices in ob.get('body_groups', {}).items():
            if g in covered:
                continue
            prop = f'bodygroup_{g}'
            row = col.row(align=True)
            label = g.replace('_', ' ').capitalize()
            if list(choices) == ['off', 'on']:
                row.label(text=label)
                for i, c in enumerate(choices):
                    op = row.operator('dlrig.body_group', text=c.capitalize(), depress=ob[prop] == i)
                    op.group, op.index = g, i
            else:
                row.prop(ob, f'["{prop}"]', text=f'{label}: {choices[ob[prop]].replace("_", " ")}')


class DLRIG_OT_part_set(bpy.types.Operator):
    """Show this combination of parts"""
    bl_idname = 'dlrig.part_set'
    bl_label = 'Parts'
    bl_options = {'REGISTER', 'UNDO'}
    set_name: bpy.props.StringProperty()
    option: bpy.props.StringProperty()

    def execute(self, context):
        ob = rig(context)
        options = ob['part_sets'][self.set_name]
        for g in {g for o in options.values() for g in o}:
            ob[f'bodygroup_{g}'] = options[self.option].get(g, 0)
            if autokey(context):
                ob.keyframe_insert(f'["bodygroup_{g}"]', group='Parts')
        update(context)
        return {'FINISHED'}


class DLRIG_OT_stage(bpy.types.Operator):
    """Show this form of the NPC (the patrons turn into their weakened core); its controls show with it"""
    bl_idname = 'dlrig.stage'
    bl_label = 'Stage'
    bl_options = {'REGISTER', 'UNDO'}
    index: bpy.props.IntProperty()

    def execute(self, context):
        ob = rig(context)
        ob['stage'] = self.index
        update(context)
        if autokey(context):
            ob.keyframe_insert('["stage"]', group='Parts')
        return {'FINISHED'}


class DLRIG_OT_show_extra(bpy.types.Operator):
    """Show or hide this extra model (and its controls)"""
    bl_idname = 'dlrig.show_extra'
    bl_label = 'Show Model'
    bl_options = {'REGISTER', 'UNDO'}
    key: bpy.props.StringProperty()
    show: bpy.props.BoolProperty()

    def execute(self, context):
        ob = rig(context)
        ob[f'show_{self.key}'] = int(self.show)
        update(context)
        if autokey(context):
            ob.keyframe_insert(f'["show_{self.key}"]', group='Parts')
        return {'FINISHED'}


def part_shown(ob, key):
    bones = ob.get('part_bones', {}).get(key)
    if bones is None:
        return int(ob.get(f'show_part_{key}', 1))
    pbs = ob.pose.bones
    return int(all(min(pbs[b].scale) > 0.05 for b in bones if b in pbs))


class DLRIG_OT_show_part(bpy.types.Operator):
    """Show or hide this part (a part inside the body mesh hides by its bones' scale, as the game's clips do it)"""
    bl_idname = 'dlrig.show_part'
    bl_label = 'Show Part'
    bl_options = {'REGISTER', 'UNDO'}
    key: bpy.props.StringProperty()
    show: bpy.props.BoolProperty()

    def execute(self, context):
        ob = rig(context)
        bones = ob.get('part_bones', {}).get(self.key)
        if bones is None:
            ob[f'show_part_{self.key}'] = int(self.show)
            if autokey(context):
                ob.keyframe_insert(f'["show_part_{self.key}"]', group='Parts')
        else:
            for b in bones:
                pb = ob.pose.bones.get(b)
                if pb is None:
                    continue
                pb.scale = (float(self.show),) * 3
                if autokey(context):
                    pb.keyframe_insert('scale', group=b)
        update(context)
        return {'FINISHED'}


class DLRIG_OT_body_group(bpy.types.Operator):
    """Show this bodygroup choice"""
    bl_idname = 'dlrig.body_group'
    bl_label = 'Body Group'
    bl_options = {'REGISTER', 'UNDO'}
    group: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        ob = rig(context)
        ob[f'bodygroup_{self.group}'] = self.index
        update(context)
        if autokey(context):
            ob.keyframe_insert(f'["bodygroup_{self.group}"]', group='Parts')
        return {'FINISHED'}


class DLRIG_PT_hands(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = CATEGORY
    bl_label = 'Hands'
    bl_parent_id = 'DLRIG_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return any(rig_data(rig(context)).get('HAND_POSES', {}).values())

    def draw(self, context):
        poses = rig_data(rig(context))['HAND_POSES']
        for name in poses:
            if not poses[name]:
                continue
            row = self.layout.split(factor=0.35, align=True)
            row.label(text=name)
            row = row.row(align=True)
            sides = poses[name]
            for side, label in (('L', 'Left'), ('R', 'Right'), ('B', 'Both')):
                if side != 'B' and side not in sides or side == 'B' and len(sides) < 2:
                    continue
                op = row.operator('dlrig.hand', text=label)
                op.name = name
                op.side = side
        self.layout.operator('dlrig.save_pose_asset', icon='ASSET_MANAGER').face = False


def make_group_panel(title):
    class P(bpy.types.Panel):
        bl_space_type = 'VIEW_3D'
        bl_region_type = 'UI'
        bl_category = CATEGORY
        bl_label = 'Sliders: ' + title
        bl_parent_id = 'DLRIG_PT_main'
        bl_order = 1
        bl_options = {'DEFAULT_CLOSED'}

        @classmethod
        def poll(cls, context):
            data = rig_data(rig(context))
            return data.get('HAS_FACE', False) and title in data.get('GROUPS', {})

        def draw(self, context):
            ob = rig(context)
            pb = ob.pose.bones[FACE]
            col = self.layout.column(align=True)
            for k in rig_data(ob)['GROUPS'][title]:
                col.prop(pb, f'["{k}"]', text=k, slider=True)
    P.__name__ = 'DLRIG_PT_sliders_' + ''.join(ch for ch in title if ch.isalnum())
    return P


classes = [DLRIG_OT_expression, DLRIG_OT_reset_face, DLRIG_OT_key_face, DLRIG_OT_hand, DLRIG_OT_save_pose_asset,
           DLRIG_OT_reset_pose,
           DLRIG_OT_idle_pose, DLRIG_OT_snap, DLRIG_OT_mech_snap, DLRIG_OT_bake_ik, DLRIG_OT_bake_fk, DLRIG_OT_switch_parent, DLRIG_OT_switch_follow,
           DLRIG_OT_game_anim, DLRIG_OT_idle_layer, DLRIG_OT_remove_idle,
           DLRIG_OT_bake_physics, DLRIG_OT_clear_physics, DLRIG_OT_body_group, DLRIG_OT_part_set, DLRIG_OT_stage,
           DLRIG_OT_show_extra, DLRIG_OT_show_part,
           DLRIG_PT_main, DLRIG_PT_layers, DLRIG_PT_body, DLRIG_PT_ik, DLRIG_PT_follow, DLRIG_PT_riders,
           DLRIG_PT_expressions, DLRIG_PT_hands, DLRIG_PT_weapon, DLRIG_PT_parts, DLRIG_PT_game, DLRIG_PT_physics]
# a panel per slider group of any rig in the file; the add-on runs this again after appending another rig
classes += [make_group_panel(t) for t in dict.fromkeys(g for ob in rigs() for g in rig_data(ob).get('GROUPS', {}))]


def show_tab():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                for r in area.regions:
                    if r.type == 'UI':
                        try:
                            r.active_panel_category = CATEGORY
                        except (TypeError, AttributeError):
                            pass
    return None


def register():
    S = bpy.types.Scene
    P = bpy.props
    S.dlrig_strength = P.FloatProperty(name='Strength', default=1.0, min=0.0, max=1.0)
    S.dlrig_phys_stiffness = P.FloatProperty(name='Stiffness', default=1.0, min=0.0, max=3.0,
                                              description='How strongly cloth and hair hold the animated shape')
    S.dlrig_phys_damping = P.FloatProperty(name='Damping', default=0.2, min=0.0, max=1.0,
                                            description='How quickly swinging settles')
    S.dlrig_phys_gravity = P.FloatProperty(name='Gravity', default=1.0, min=0.0, max=3.0)
    S.dlrig_idle_strength = P.FloatProperty(name='Idle Motion', default=1.0, min=0.0, max=2.0,
                                             update=lambda self, ctx: set_idle_strength(rig(ctx), self.dlrig_idle_strength))
    S.dlrig_phys_collide = P.BoolProperty(name='Collide with body', default=True)
    S.dlrig_phys_loop = P.BoolProperty(name='Looping animation', default=False,
                                        description='Simulate the range twice so the end flows into the start')
    S.dlrig_ik_selected = P.BoolProperty(name='Selected Only', default=False,
                                          description='Only show the limbs that have a selected bone')
    S.dlrig_in_place = P.BoolProperty(name='Stay in Place', default=False,
                                       description='Load clips without their forward/sideways travel (runs, dashes): '
                                                   'the body still bobs, jumps still rise')
    S.dlrig_phys_auto = P.BoolProperty(name='Re-bake when playback starts', default=False,
                                        description='Bake physics automatically every time you press play')
    for c in classes:
        try:
            bpy.utils.unregister_class(getattr(bpy.types, c.__name__))
        except (AttributeError, RuntimeError):
            pass
        bpy.utils.register_class(c)
    bpy.app.timers.register(show_tab, first_interval=0.5)
    hs = bpy.app.handlers.animation_playback_pre
    for h in [h for h in hs if getattr(h, '__name__', '') == 'dlrig_auto_physics']:
        hs.remove(h)
    hs.append(dlrig_auto_physics)


register()
