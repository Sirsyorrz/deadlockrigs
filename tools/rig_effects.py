"""The particle effects a clip plays in the game (clip_effects.py) built onto a rig: simulated by the bridge with the
control points where the game puts them, on the rig's bones as the clip moves them, and played with the scene's
time from the frame the clip starts at. Ability effects loop with the clip; a clip's own events play once from
their moment. Each effect's objects only show while the clip plays.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix

if __package__:
    from .clip_effects import for_model, model_of as hero_model, quat_matrix
    from .deadlock_bridge import session
    from .deadlock_bridge.blender import particles as bridge
    from .deadlock_bridge.core import particles as plib
else:
    from clip_effects import for_model, model_of as hero_model, quat_matrix
    from deadlock_bridge import session
    from deadlock_bridge.blender import particles as bridge
    from deadlock_bridge.core import particles as plib

UNIT = 0.0254
# game model space -> the rig's: the glTF the rig is built from is a quarter turn about Z from it (as maps are)
FRAME = Matrix.Rotation(-math.pi / 2, 4, 'Z')
FRAME3 = np.array(FRAME.to_3x3(), np.float64)
RATE = 30.0
# how long a clip's own effect keeps playing past the clip's end (sparks settling, smoke clearing)
TAIL = 1.5
# a clip event's effect that never ends by itself is cut here
LONGEST = 8.0
ATTACHED = ('PATTACH_POINT', 'PATTACH_POINT_FOLLOW')
TAG = 'dlr_clip_effect'
GAME_KEY = 'dlr_game_effect'


def model_of(arm):
    return arm.get('dlr_model') or hero_model(arm['dlrig'])


class RigPoints:
    """The rig's transforms an effect's control points sit on, in game units and axes of the rig's space, sampled
    at the scene's frames."""

    def __init__(self, context, arm, fx):
        self.context, self.arm = context, arm
        bind = fx.bind_pose()
        self.attach = {}
        for name, (bone, offset, rotation) in fx.attachments().items():
            rest = arm.data.bones.get(bone)
            if rest is None or bone not in bind:
                continue
            r, t = bind[bone]
            at = np.eye(4)
            at[:3, :3] = FRAME3 @ r @ quat_matrix(rotation)
            at[:3, 3] = FRAME3 @ (t + r @ np.asarray(offset, np.float64)) * UNIT
            # kept relative to the rig's own bone: its rest frame is turned from the game's (mirror.py, rolls)
            self.attach[name] = (bone, np.linalg.inv(np.array(rest.matrix_local)) @ at)
        # the body effects spawn on and stick to (C_INIT_CreateOnModel, C_OP_LockToBone)
        self.hitboxes = fx.hitbox_sets()
        self._bind = bind
        self.bind = {}
        self.body = {}
        self.root = 'root_motion' if 'root_motion' in arm.pose.bones else None
        self._wanted = {bone for bone, _ in self.attach.values()} | ({self.root} if self.root else set())
        self._cache = {}
        self.add_bones({h['bone'] for boxes in self.hitboxes.values() for h in boxes})
        self.model_needed = False

    def add_bones(self, names):
        """Bones the model on the effect's control points carries (hitbox bones, snapshot skinning bones)."""
        added = False
        for bone in set(names) - set(self.body):
            rest = self.arm.data.bones.get(bone)
            if rest is None or bone not in self._bind:
                continue
            r, t = self._bind[bone]
            game = np.eye(4)
            game[:3, :3], game[:3, 3] = r, t
            at = np.eye(4)
            at[:3, :3] = FRAME3 @ r
            at[:3, 3] = FRAME3 @ t * UNIT
            self.body[bone] = np.linalg.inv(np.array(rest.matrix_local)) @ at
            self.bind[bone] = game
            added = True
        if added:
            self._wanted |= set(self.body)
            self._cache = {}

    def _pose(self, frame):
        key = round(frame, 3)
        if key not in self._cache:
            scene = self.context.scene
            scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
            self._cache[key] = {b.name: np.array(b.matrix) for b in self.arm.pose.bones
                                if b.name in self._wanted}
        return self._cache[key]

    def sample(self, effect, frames):
        """{frame: {cp: (position, rotation)}} for the effect's drivers at the given scene frames. Drivers that
        don't follow take the first frame's."""
        drivers = effect['drivers'] or [{'cp': 0, 'type': 'PATTACH_ABSORIGIN_FOLLOW', 'attachment': '',
                                         'offset': (0, 0, 0), 'angles': (0, 0, 0), 'entity': 'self'}]
        follow = [d for d in drivers if d['type'].endswith('_FOLLOW')]
        first = {d['cp']: self._point(d, self._pose(frames[0])) for d in drivers}
        first.setdefault(0, (np.zeros(3), np.eye(3)))
        if first[0][1] is None:
            # the effect's origin needs a frame even when its driver is a literal
            first[0] = (first[0][0], np.eye(3))
        out = {}
        for frame in frames:
            points = {**first, **{d['cp']: self._point(d, self._pose(frame)) for d in follow}}
            if self.body and self.model_needed:
                # a new dict each step: LockToBone moves particles by the change from the last step's bones
                model = {'hitboxes': self.hitboxes, 'bones': self._bones(self._pose(frame)), 'bind': self.bind}
                points = {cp: (*value[:2], model) for cp, value in points.items()}
            out[frame] = points
        return out

    def _bones(self, pose):
        out = {}
        for bone, rel in self.body.items():
            m = pose[bone] @ rel
            g = np.eye(4)
            g[:3, :3] = FRAME3.T @ m[:3, :3]
            g[:3, 3] = FRAME3.T @ m[:3, 3] / UNIT
            out[bone] = g
        return out

    def _point(self, d, pose):
        offset = np.asarray(d['offset'], np.float64)
        if d['type'] == 'PATTACH_WORLDORIGIN':
            # a literal: values the effect reads (a radius), or a spot in the effect's own space
            return offset, None
        m = np.eye(4)
        if d['type'] in ATTACHED and d['attachment'] in self.attach:
            bone, rel = self.attach[d['attachment']]
            m = pose[bone] @ rel
        elif self.root:
            m = pose[self.root].copy()
            # the entity's origin: on the ground, upright, where root motion takes it
            m[:3, :3] = np.eye(3)
            m[2, 3] = 0.0
        rotation = FRAME3.T @ m[:3, :3]
        rotation = rotation / np.linalg.norm(rotation, axis=0)
        position = FRAME3.T @ m[:3, 3] / UNIT + rotation @ offset
        return position, rotation


def add(context, arm, clip, start_frame, duration=None, seed=0, progress=None, effects=None):
    """Builds every effect clip ``clip`` starts onto the rig, the clip playing from ``start_frame`` for ``duration``
    seconds (the game's clip length if None). Returns the effects' empties. ``effects`` (picked from
    ClipEffects.catalog()) are built instead, ``clip`` then only names them."""
    content = session.content()
    fx = for_model(content, model_of(arm))
    effects = fx.effects(clip) if effects is None else effects
    duration = duration or fx.duration(clip)
    if not effects or duration <= 0:
        return []
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    library = plib.library(content)
    rig_points = RigPoints(context, arm, fx)
    had_collection = 'Deadlock Particles' in bpy.data.collections
    target = bridge._Target.for_scene(context, UNIT)
    if not had_collection and not target.collection.all_objects:
        # for_scene makes one for loose effects; these go with the rig
        bpy.data.collections.remove(target.collection)
    target.collection = arm.users_collection[0]
    target.lights = True
    builder = bridge._ObjectBuilder(target)
    frame_was = scene.frame_current, scene.frame_subframe
    holders = []
    try:
        for n, effect in enumerate(effects):
            if progress:
                progress(n, len(effects))
            definition = library.get(effect['path'])
            if definition is None:
                continue
            begin = start_frame + effect['start'] * duration * fps
            stop_at = None
            # seconds simulated (hidden, on the clip's first pose) before it starts: an always-on effect is
            # already going when the clip begins
            lead = effect.get('lead', 0.0)
            if lead:
                length = duration + lead
            elif effect['loop']:
                # an ability's effect: started with the channel and stopped when it ends (its end cap plays out),
                # not a seamless loop; a loop drops what is born before its window and dies in it (the glow at the
                # singularity's heart)
                length = duration + TAIL
                stop_at = duration
            else:
                length = min(duration * (1.0 - effect['start']) + TAIL, LONGEST)
            steps = round(length * RATE)

            def clip_frame(age, begin=begin, end=start_frame + duration * fps, lead=lead):
                return min(max(begin + (age - lead) * fps, begin), end)
            # the clip's frames the bake samples, on its own steps
            frames = sorted({round(clip_frame(k / RATE), 3) for k in range(steps + 1)})
            rig_points.model_needed = uses_model(definition)
            rig_points.add_bones(snapshot_bones(definition))
            sampled = rig_points.sample(effect, frames)

            def moving(age, sampled=sampled, clip_frame=clip_frame):
                return sampled[min(sampled, key=lambda f: abs(f - clip_frame(age)))]

            points = sampled[frames[0]]
            ambient = bridge._scene_light(context, np.array(arm.matrix_world.translation) / target.scale,
                                          target.scale, target)
            playback = {'loop': False, 'length': length, 'start': begin / fps - lead, 'rate': RATE,
                        'stop_at': stop_at}
            holder = bridge._build_played(builder, f'{clip} {bridge._stem(effect["path"])}', definition, points,
                                          0.0, seed + n, ambient, playback, local=True, unset_value=1.0,
                                          moving=moving, ground=0.0)
            if holder is None:
                continue
            holder.parent = arm
            holder.matrix_parent_inverse = Matrix()
            holder.matrix_basis = FRAME
            holder[TAG] = clip
            holder['dlr_clip_start'] = float(start_frame)
            show_between(holder, begin, begin + (length - lead) * fps)
            holder[GAME_KEY] = game_effect(effect['path'], begin, begin + (length - lead) * fps, sampled,
                                           control_points(definition), lead, fps, literal_spots(definition),
                                           written_points(definition))
            holders.append(holder)
    finally:
        scene.frame_set(frame_was[0], subframe=frame_was[1])
    for holder in holders:
        bridge.place_floor(context, holder)
    return holders


def game_effect(path, first, last, sampled, used=(), lead=0.0, fps=30.0, spots=(), written=()):
    """What the Deadlock render engine needs to fire the effect itself (addon/gamerender.py GameEffect): the vpcf,
    the scene frames it shows on (at fps; lead: its age in seconds at the first), and per control point its samples in the holder's space (game units): points[cp] =
    position + 3x3 rotation (rows) per frame of 'frames' (or one row: it stays), or values[cp] = a literal value.
    Control points in ``used`` that nothing drives sit at the holder's origin as in the bake (the game's default
    is the world origin). Literal control points in ``spots`` are places in the effect's space, as the bake reads
    them, so they go in points (moved with the holder); other literals stay values. Literal or undriven control
    points in ``written`` get nothing: the system's own operators place them."""
    frames = sorted(sampled)
    out = {'path': path, 'first': float(first), 'last': float(last), 'lead': float(lead), 'fps': float(fps),
           'frames': [float(f) for f in frames], 'points': {}, 'values': {}}
    for cp, (position, rotation, *_) in sampled[frames[0]].items():
        if rotation is None:
            if cp in written:
                continue
            if cp in spots:
                out['points'][str(cp)] = [float(x) for x in position] + [float(x) for x in np.eye(3).ravel()]
            else:
                out['values'][str(cp)] = [float(x) for x in position]
            continue
        rows = []
        for frame in frames:
            p, r = sampled[frame][cp][:2]
            rows += [float(x) for x in p] + [float(x) for x in np.asarray(r).ravel()]
        out['points'][str(cp)] = rows
    for cp in sorted(set(used) - set(sampled[frames[0]]) - set(written)):
        out['points'][str(cp)] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return out


# inputs that read a control point as a number (unset, the bake reads them as 1), or whether it is set at all
VALUE_READS = ('PF_TYPE_CONTROL_POINT_COMPONENT', 'PF_TYPE_CONTROL_POINT_CHANGE_AGE', 'PF_TYPE_CONTROL_POINT_IS_SET',
               'PF_TYPE_CONTROL_POINT_SPEED', 'PVEC_TYPE_CP_VALUE')


def control_points(definition, seen=None):
    """The control points above 0 a system tree places things on (its preview configurations and value reads
    aside)."""
    seen = set() if seen is None else seen
    if definition is None or definition.path in seen:
        return set()
    seen.add(definition.path)
    out = set()

    def walk(value, key=''):
        if isinstance(value, dict):
            if value.get('m_nType') in VALUE_READS:
                return
            for k, v in value.items():
                if k != 'm_controlPointConfigurations':
                    walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif (isinstance(value, (int, float)) and not isinstance(value, bool) and value == int(value)
              and 0 < value < 64 and ('ControlPoint' in key or 'CP' in key) and 'Field' not in key
              and 'HSV' not in key):
            out.add(int(value))
    walk(definition.params.data)
    for child in definition.children:
        if child.path:
            out |= control_points(definition.library.get(child.path), seen)
    return out


# CP-reading input types: as a place (distance, direction, the position itself) or as numbers (one component)
PLACE_READS = ('PVEC_TYPE_CP_VALUE', 'PVEC_TYPE_CP_RELATIVE_POSITION', 'PVEC_TYPE_CP_RELATIVE_DIR',
               'PVEC_TYPE_CP_DELTA', 'PF_TYPE_CONTROL_POINT_DISTANCE', 'PF_TYPE_CONTROL_POINT_SPEED')
NUMBER_READS = ('PF_TYPE_CONTROL_POINT_COMPONENT',)


def literal_spots(definition):
    """Control points a system tree reads only as places, never as numbers: a literal one is a spot in the
    effect's space (yamato_blade_dash_full's path end CP1 = 1000 0 50), not a world position or a value."""
    places, numbers = set(), set()

    def index(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == int(value) and 0 <= value < 64:
            return int(value)
        return None

    def walk(value, cls=''):
        if isinstance(value, list):
            for v in value:
                walk(v, cls)
            return
        if not isinstance(value, dict):
            return
        cls = value.get('_class', cls)
        kind = value.get('m_nType')
        if kind is not None:
            cp = index(value.get('m_nControlPoint'))
            if cp is not None and kind in PLACE_READS:
                places.add(cp)
                if kind == 'PVEC_TYPE_CP_DELTA' and index(value.get('m_nDeltaControlPoint')) is not None:
                    places.add(index(value['m_nDeltaControlPoint']))
            elif cp is not None and kind in NUMBER_READS:
                numbers.add(cp)
            for k, v in value.items():
                if isinstance(v, (dict, list)):
                    walk(v, cls)
            return
        # control points the function sets itself are not read
        writer = cls.startswith(('C_OP_Set', 'C_INIT_Set')) and 'ControlPoint' in cls
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                walk(v, cls)
            elif (('ControlPoint' in k or 'CP' in k) and 'Field' not in k and 'HSV' not in k and 'Output' not in k
                  and not (writer and (k.startswith('m_nCP') or k == 'm_nFirstControlPoint'))):
                cp = index(v)
                if cp is not None:
                    places.add(cp)

    seen = set()

    def tree(d):
        if d is None or d.path in seen:
            return
        seen.add(d.path)
        walk({k: v for k, v in d.params.data.items() if k != 'm_controlPointConfigurations'})
        for child in d.children:
            if child.path:
                tree(d.library.get(child.path))
    tree(definition)
    return places - numbers


# operators that set a control point's position or value: (class, (key, default) per control point)
POINT_WRITERS = {
    'C_OP_SetSingleControlPointPosition': (('m_nCP1', 1),),
    'C_OP_SetControlPointPositions': (('m_nCP1', 1), ('m_nCP2', 2), ('m_nCP3', 3), ('m_nCP4', 4)),
    'C_OP_SetControlPointFieldToScalarExpression': (('m_nOutputCP', 2),),
    'C_OP_SetControlPointToVectorExpression': (('m_nOutputCP', 2),),
    'C_OP_RemapSpeedtoCP': (('m_nOutControlPointNumber', -1),),
    'C_OP_RemapVectortoCP': (('m_nOutControlPointNumber', -1),),
    'C_OP_SetControlPointToCenter': (('m_nCP1', 1),),
    'C_OP_SetRandomControlPointPosition': (('m_nCP1', 1),),
    'C_OP_SetControlPointToImpactPoint': (('m_nCPOut', 1),),
}
RANGE_WRITERS = ('C_OP_SetControlPointsToModelParticles', 'C_OP_SetControlPointsToParticle')


def written_points(definition):
    """Control points the root system's own operators place every step."""
    out = set()
    if definition is None:
        return out
    for key in ('m_PreEmissionOperators', 'm_Operators'):
        for f in definition.params.functions(key):
            cls = f.str('_class')
            if f.bool('m_bDisableOperator'):
                continue
            for name, default in POINT_WRITERS.get(cls, ()):
                out.add(f.int(name, default))
            if cls in RANGE_WRITERS:
                first = f.int('m_nFirstControlPoint', 0)
                out |= set(range(first, first + f.int('m_nNumControlPoints', 1)))
    return {cp for cp in out if cp > 0}


MODEL_FUNCTIONS = ('C_INIT_CreateOnModel', 'C_INIT_CreateOnModelAtHeight', 'C_OP_LockToBone',
                   'C_INIT_InitSkinnedPositionFromCPSnapshot', 'C_OP_SnapshotRigidSkinToBones')


def uses_model(definition, seen=None):
    """Whether a system tree places particles on its control point's body."""
    seen = set() if seen is None else seen
    if definition is None or definition.path in seen:
        return False
    seen.add(definition.path)
    for key in ('m_Initializers', 'm_Operators'):
        if any(f.str('_class') in MODEL_FUNCTIONS for f in definition.params.functions(key)):
            return True
    return any(uses_model(definition.library.get(c.path), seen) for c in definition.children if c.path)


def snapshot_bones(definition, seen=None):
    """The bones the snapshots a system tree publishes are skinned to."""
    seen = set() if seen is None else seen
    if definition is None or definition.path in seen:
        return set()
    seen.add(definition.path)
    out = set()
    snapshot = definition.library.snapshot(definition.snapshot_path) if definition.snapshot_path else None
    if snapshot is not None and snapshot.joints:
        out |= {name for row in snapshot.joints for name in row if name}
    for child in definition.children:
        if child.path:
            out |= snapshot_bones(definition.library.get(child.path), seen)
    return out


def show_between(holder, first, last):
    """The effect's objects hidden outside the clip's frames (a looping bake would otherwise play on forever)."""
    for ob in holder.children_recursive:
        for frame, hidden in ((first - 1, True), (first, False), (math.floor(last) + 1, True)):
            ob.hide_viewport = ob.hide_render = hidden
            ob.keyframe_insert('hide_viewport', frame=frame)
            ob.keyframe_insert('hide_render', frame=frame)
        for fc in fcurves(ob.animation_data.action):
            for k in fc.keyframe_points:
                k.interpolation = 'CONSTANT'
        ob.hide_viewport = ob.hide_render = False


def fcurves(action):
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                yield from bag.fcurves


def remove(arm, clip=None):
    """The rig's clip effects (of one clip, or all) and their objects."""
    remove_holders([o for o in arm.children if o.get(TAG) and (clip is None or o[TAG] == clip)])


def remove_holders(holders):
    for holder in holders:
        bridge._clear_children(holder)
        bpy.data.objects.remove(holder)
