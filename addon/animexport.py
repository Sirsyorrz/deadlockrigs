"""Export to Game: the rig's action written over one of the hero's game clips (.vnmclip_c), saved as a mod VPK the
user installs (in the game's addons folder or a mod manager), so the game plays it in place of the stock animation.
The stock clip is the template: its events, sync track and root motion stay, only the bone tracks change.

The rig's bones carry the game's names and are posed in the game's own space up to a fixed map: armature space
-> game model space is one rotation and scale for the whole rig (A) and a rigid offset per bone (from the rig's
rest and the model's bind pose). So the clip is the rig's evaluated pose read back through that map, which keeps
whatever the constraints, IK and twist bones do (the rig's twist bones come within ~2 deg of the game's)."""
import math
import os
import re

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import s2res, uitext, vnmclip
from .effects import rig_of

# the game's IK goal bones: the game's IK puts the hand or foot on them, so they move with the limb they goal.
# weapon_target_hand_* hang under the hands but sit on the weapon in every stock clip, and the game's graph puts
# the weapon on them (FollowBone): written from the rig they rode the hand and pulled the gun off it
TARGET = re.compile(r'IKTARGET|^weaponHand_|^weapon_target_')
# a goal counts as on its limb end within this (game units, inches) in the stock clip
ON_END = 1.0


def _tools(name):
    from . import tools_module
    return tools_module(name)


_paks = {}
# a failed search is tried again after this many seconds (the panel asks on every redraw)
PAK_RETRY = 10.0


def game_pak(context):
    """pak01_dir.vpk of the game, or None. Kept per Deadlock folder setting."""
    import time
    from . import game_pak as find, prefs
    key = prefs(context).deadlock_dir
    pak, when = _paks.get(key, (None, -PAK_RETRY))
    if pak is None and time.monotonic() - when >= PAK_RETRY:
        try:
            pak = find(context)
        except Exception:
            pak = None
        _paks[key] = (pak, time.monotonic())
    return pak


def _doc(pak, path):
    raw = _tools('mods').read(pak, path)
    if raw is None:
        raise LookupError(f'{path} is not in the game files')
    res = s2res.read_resource(raw)
    return res, res.kv3('DATA')


def hero_model(arm):
    try:
        return _tools('hero').Hero(arm['dlrig']).model
    except (SystemExit, KeyError):
        return None


_model_cache = {}


def model_info(pak, model):
    """(skeleton, {clip name: [game paths]}, model skeleton) of a hero model: its AnimGraph2 skeleton, the clips its
    graphs use (gathered through the graph variations' resources like Source2Viewer does) and the model's own
    skeleton (m_modelSkeleton: names, parents, parent-space bind pose)."""
    entries = _tools('mods').listing(pak)[0]
    key = (pak, model, len(entries))
    if key not in _model_cache:
        root = _doc(pak, model + '_c')[1].root.py()
        skeleton = (root.get('m_vecNmSkeletonRefs') or [None])[0]
        bones = root.get('m_modelSkeleton', {})
        todo = [g['m_hGraph'] for g in root.get('m_animGraph2Refs', [])]
        seen, clips = set(), {}
        while todo:
            g = todo.pop(0)
            if g in seen or g + '_c' not in entries:
                continue
            seen.add(g)
            for r in _doc(pak, g + '_c')[1].root.py().get('m_resources', []):
                if r.endswith('.vnmgraph'):
                    todo.append(r)
                elif r.endswith('.vnmclip') and r + '_c' in entries:
                    paths = clips.setdefault(r.rsplit('/', 1)[1][:-len('.vnmclip')], [])
                    if r + '_c' not in paths:
                        paths.append(r + '_c')
        _model_cache[key] = (skeleton, dict(sorted(clips.items())), bones)
    return _model_cache[key]


def hero_clips(pak, model):
    """{clip name: [game paths]} of the clips the hero's animation graphs play."""
    return model_info(pak, model)[1]


_clip_heads = {}


def clip_head(pak, path):
    """(skeleton, additive) of a game clip."""
    key = (pak, path)
    if key not in _clip_heads:
        root = _doc(pak, path)[1].root
        _clip_heads[key] = (root['m_skeleton'].v, bool(root['m_bIsAdditive'].v))
    return _clip_heads[key]


def find_clips(pak, model, name):
    """The game paths of the hero's clips with this name on its own skeleton (a hero's graphs can use two clips of
    one name from different folders; the rig's library holds one of them). Clips made for another skeleton, which
    Source2Viewer retargets onto the hero, aren't the hero's to replace."""
    skeleton, clips, _bones = model_info(pak, model)
    return [p for p in clips.get(name, []) if skeleton is None or clip_head(pak, p)[0] == skeleton]


def exportable(pak, model):
    """Names of the hero's clips Export to Game can replace: on its own skeleton and not additive."""
    out = []
    for name in hero_clips(pak, model):
        paths = find_clips(pak, model, name)
        if paths and not clip_head(pak, paths[0])[1]:
            out.append(name)
    return out


def model_bind(pak, model):
    """{bone: game model-space Matrix} of the model's bind pose, which the rig's rest is built from."""
    sk = model_info(pak, model)[2]
    out, world = {}, []
    for i, name in enumerate(sk.get('m_boneName', [])):
        q = sk['m_boneRotParent'][i]
        s = sk['m_boneScaleParent'][i] if 'm_boneScaleParent' in sk else 1.0
        m = _matrix(q, sk['m_bonePosParent'][i], s)
        p = sk['m_nParent'][i]
        world.append(world[p] @ m if p >= 0 else m)
        out[name] = world[-1]
    return out


def _matrix(q, t, s=1.0):
    """xyzw quaternion, translation, uniform scale -> Matrix."""
    m = Quaternion((q[3], q[0], q[1], q[2])).to_matrix().to_4x4() @ Matrix.Diagonal((s, s, s, 1.0))
    m.translation = Vector(t)
    return m


def _split(m):
    """Matrix -> (xyzw, translation, uniform scale)."""
    loc, rot, scale = m.decompose()
    return (rot.x, rot.y, rot.z, rot.w), tuple(loc), sum(scale) / 3


def _chain(tracks, parents, f):
    out = []
    for b, p in enumerate(parents):
        m = _matrix(tracks.rot[f, b], tracks.pos[f, b], tracks.scale[f, b])
        out.append(out[p] @ m if p >= 0 else m)
    return out


def armature_to_game(rest, ref):
    """The rotation and scale (Matrix) taking armature space to game model space, fitted on the bone heads at rest
    (both lists in the same bone order): the glTF import's axis turn and metres to inches."""
    a = np.array([list(m.translation) for m in rest])
    b = np.array([list(m.translation) for m in ref])
    ca, cb = a.mean(0), b.mean(0)
    scale = math.sqrt(((b - cb) ** 2).sum() / ((a - ca) ** 2).sum())
    u, _s, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    m = Matrix([list(r) + [0.0] for r in rot] + [[0.0, 0.0, 0.0, 1.0]]) @ Matrix.Diagonal((scale, scale, scale, 1.0))
    m.translation = Vector(cb - scale * rot @ ca)
    resid = np.linalg.norm((scale * rot @ (a - ca).T).T + cb - b, axis=1).max()
    return m, resid


def sample(context, arm, bones, times):
    """{bone: [armature-space Matrix per time]} of the rig's evaluated pose at these scene frames (fractions
    allowed). The rig's physics is left out: the game runs its own on those bones."""
    sc = context.scene
    keep = sc.frame_current, sc.frame_subframe
    muted = [c for pb in arm.pose.bones for c in pb.constraints if c.name == 'Physics' and not c.mute]
    for c in muted:
        c.mute = True
    out = {b: [] for b in bones}
    try:
        for t in times:
            sc.frame_set(int(math.floor(t)), subframe=t - math.floor(t))
            for b in bones:
                out[b].append(arm.pose.bones[b].matrix.copy())
    finally:
        for c in muted:
            c.mute = False
        sc.frame_set(keep[0], subframe=keep[1])
    return out


def _resample(n_old, n_new):
    """For each new frame, the stock frame at the same share of the clip."""
    if n_new == 1 or n_old == 1:
        return [0] * n_new
    return [round(i * (n_old - 1) / (n_new - 1)) for i in range(n_new)]


def _root_motion(clip, count):
    """The clip's root motion transforms (t xyz, scale, q xyzw) over count frames, interpolated when the count
    differs (event and sync track times are shares of the clip, they stay)."""
    src = np.array(clip['m_rootMotion']['m_transforms'] or [[0, 0, 0, 1, 0, 0, 0, 1]], np.float64)
    if len(src) == 1:
        return np.repeat(src, count, 0)
    at = np.linspace(0, len(src) - 1, count)
    lo = np.floor(at).astype(int)
    hi = np.minimum(lo + 1, len(src) - 1)
    w = (at - lo)[:, None]
    q0, q1 = src[lo, 4:8], src[hi, 4:8]
    q1 = q1 * np.sign((q0 * q1).sum(1, keepdims=True) + 1e-12)
    new = src[lo] * (1 - w) + src[hi] * w
    q = q0 * (1 - w) + q1 * w
    new[:, 4:8] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return new


def _set_root_motion(root, motion):
    rm = root['m_rootMotion']
    old = rm['m_transforms'].v
    if len(old) > 1:
        el = old[0]
        kind = rm['m_transforms'].t if len(motion) < 256 else s2res.ARRAY_TYPED
        rm['m_transforms'] = s2res.Node(kind, [
            s2res.Node(el.t, [s2res.Node(el.et, float(x)) for x in row], et=el.et) for row in motion], et=el.t)
    rm['m_nNumFrames'] = s2res.Node(rm['m_nNumFrames'].t, len(motion))


def build_clip(context, arm, pak, path, first, last):
    """The clip at path (game files) with the rig's frames first..last as its pose. Returns (resource bytes, notes)."""
    res, doc = _doc(pak, path)
    clip = doc.root.py()
    if clip['m_bIsAdditive']:
        raise ValueError(f'{path.rsplit("/", 1)[1]} is an additive clip (laid over others): not supported')
    if clip['m_nNumFrames'] < 1:
        raise ValueError(f'{path.rsplit("/", 1)[1]} has no frames')
    skel = _doc(pak, clip['m_skeleton'] + '_c')[1].root.py()
    names, parents = skel['m_boneIDs'], skel['m_parentIndices']
    if any(p >= b for b, p in enumerate(parents)):
        raise ValueError('game skeleton bones out of order')
    stock = vnmclip.decode(clip)
    pbs = arm.pose.bones
    # the rig's rest is the model's bind pose, which can differ from the clip skeleton's reference pose (Viscous
    # plays Kelvin's skeleton; root_motion is turned in every model's bind)
    model = hero_model(arm)
    bind = model_bind(pak, model) if model else {}
    have = [i for i, n in enumerate(names) if n in pbs and n in bind and not TARGET.search(n)]
    expected = [n for n in names if n in bind and not TARGET.search(n)]
    if len(have) < max(3, 0.8 * len(expected)):
        raise ValueError(f"the rig has {len(have)} of the clip's {len(expected)} bones: not this hero's clip")
    rest = {names[i]: arm.data.bones[names[i]].matrix_local for i in have}
    A, resid = armature_to_game([rest[names[i]] for i in have], [bind[names[i]] for i in have])
    notes = []
    if resid > 0.5:
        notes.append(f'rig rest differs from the game model by up to {resid:.2f} in')
    offset = {names[i]: (A @ rest[names[i]]).inverted() @ bind[names[i]] for i in have}

    # A range of the clip's own length is read at the clip's own frame times. The library's copy of a clip can stop
    # a frame short of it (the action holds its last key there), so within a frame and a half still counts: an
    # unchanged clip goes back as it came
    fps = context.scene.render.fps / context.scene.render.fps_base
    duration = clip['m_flDuration']
    step = fps * duration / (stock.frames - 1) if stock.frames > 1 and duration > 0 else 1.0
    if abs((last - first) - (stock.frames - 1) * step) <= 1.5:
        count = stock.frames
        times = [first + i * step for i in range(count)]
    else:
        count = int(round(last - first)) + 1
        times = [first + i for i in range(count)]
    frames = sample(context, arm, [names[i] for i in have], times)
    stock_frame = _resample(stock.frames, count)
    stock_model = [_chain(stock, parents, f) for f in range(stock.frames)]

    # a goal bone sits on the limb end it most often matches in the stock clip and keeps its stock offset to it
    heads = np.array([[list(m.translation) for m in fm] for fm in stock_model])
    goals = {}
    weapon = have.index(names.index('weapon')) if 'weapon' in names and names.index('weapon') in have else None
    for t, n in enumerate(names):
        if TARGET.search(n):
            dist = np.median(np.linalg.norm(heads[:, have] - heads[:, t:t + 1], axis=2), axis=0)
            # a gun in the hand ties the weapon with the hand's attachments: the weapon targets follow the weapon
            if n.startswith('weapon_target_') and weapon is not None and dist[weapon] < ON_END:
                goals[t] = have[weapon]
            elif dist.min() < ON_END:
                goals[t] = have[int(np.argmin(dist))]

    # Source2Viewer bakes the root motion (the travel) into the import's root bones: root_motion and pelvis, which
    # in the game hangs under root_motion. The game moves the hero by the stock root motion, so the bones are read
    # with the travel taken out: the root's subtree by the travel its rig bone shows (none after Stay in Place),
    # pelvis by the stock travel. root_motion's map is set on the first frame, where it stands on that frame's
    # travel (clips with root motion also turn it on import).
    roots = [b for b, p in enumerate(parents) if p < 0]
    root = roots[0]
    motion = _root_motion(clip, count)
    travel = [_matrix(m[4:8], m[0:3], m[3]) for m in motion]

    def top(name):
        b = arm.data.bones[name]
        while b.parent:
            b = b.parent
        return b.name
    under_root = {i for i in have if top(names[i]) == names[root]}
    root_offset = None
    if root in have:
        start = travel[0] @ stock_model[stock_frame[0]][root]
        root_offset = (A @ frames[names[root]][0]).inverted() @ start

    # A model can be bound at another size than its clips' skeleton (Mina's bat is 1.04 larger), and the rig rests at
    # the bind's: a bone whose location the action doesn't move (not keyed, cleared, or rebuilt by a twist or
    # cloth-follow constraint) sits at the bind's offset from its parent. There the clip's offset is written, so the
    # hero isn't drawn larger.
    sk = model_info(pak, model)[2]
    sk_index = {n: i for i, n in enumerate(sk.get('m_boneName', []))}
    bind_offset = {}
    for b in have:
        p, i = parents[b], sk_index[names[b]]
        mp = sk['m_nParent'][i]
        if p >= 0 and mp >= 0 and sk['m_boneName'][mp] == names[p]:
            bind_offset[b] = np.array(sk['m_bonePosParent'][i])
    rebuilt = {b for b in have if {'Twist', 'Cloth Follow'} & set(pbs[names[b]].constraints.keys())}

    # weaponPivot binds far from the gun (Silver: 77.6 in over root_motion, weapon -77.6 back down) but in stock clips
    # sits within inches of it, and the game turns it (aim layers, FollowBone to spine_3). A rig action that never
    # keys the pivot leaves it at the bind, so the game swung the gun round on that lever (Ultik 2026-12-19): the
    # pivot is written where the weapon keeps its stock offset, the gun itself where the rig has it
    pivot = names.index('weaponPivot') if 'weaponPivot' in names else -1
    gun = names.index('weapon') if 'weapon' in names else -1
    repivot = pivot in have and gun in have and parents[gun] == pivot

    rot = np.zeros((count, len(names), 4))
    pos = np.zeros((count, len(names), 3))
    scale = np.ones((count, len(names)))
    for f in range(count):
        sf = stock_frame[f]
        body = travel[f].inverted()
        if root_offset is not None:
            root_travel = (A @ frames[names[root]][f] @ root_offset @ stock_model[sf][root].inverted()).inverted()
        else:
            root_travel = body
        pose = [None] * len(names)
        for i in have:
            pose[i] = (root_travel if i in under_root else body) @ A @ frames[names[i]][f] @ offset[names[i]]
        if repivot:
            pose[pivot] = pose[gun] @ _matrix(stock.rot[sf, gun], stock.pos[sf, gun], stock.scale[sf, gun]).inverted()
        for b in roots:
            pose[b] = stock_model[sf][b]
        for b, p in enumerate(parents):
            if b in goals:
                e = goals[b]
                pose[b] = pose[e] @ stock_model[sf][e].inverted() @ stock_model[sf][b]
            elif pose[b] is None:
                pose[b] = pose[p] @ _matrix(stock.rot[sf, b], stock.pos[sf, b], stock.scale[sf, b])
        # the root keeps its stock track, the bones the rig doesn't have keep theirs
        local = {}
        for b, p in enumerate(parents):
            if p < 0 or (b not in have and b not in goals):
                local[b] = (stock.rot[sf, b], stock.pos[sf, b], stock.scale[sf, b])
            elif b in have:
                q, t, sc = _split(pose[p].inverted() @ pose[b])
                if b in bind_offset and (b in rebuilt or np.abs(np.array(t) - bind_offset[b]).max() < 0.01):
                    t = stock.pos[sf, b]
                local[b] = (q, t, sc)
        # the goals go on the limbs as written (lengths corrected), keeping their stock offset to the limb end
        placed = [None] * len(names)

        def place(b):
            if placed[b] is None:
                p = parents[b]
                if b in goals:
                    e = goals[b]
                    placed[b] = place(e) @ stock_model[sf][e].inverted() @ stock_model[sf][b]
                else:
                    m = _matrix(*local[b])
                    placed[b] = place(p) @ m if p >= 0 else m
            return placed[b]
        for b, p in enumerate(parents):
            if b in goals:
                local[b] = _split(place(p).inverted() @ place(b))
            rot[f, b], pos[f, b], scale[f, b] = local[b]

    if abs(fps - 30) > 1e-3:
        notes.append(f'the scene runs at {fps:g} fps and game clips at 30: the export plays as Blender plays it at '
                     f'{fps:g} (Output > Frame Rate 30 for the game timing)')
    if count != stock.frames:
        new = (count - 1) / fps if count > 1 else duration
        notes.append(f'{count} frames, the game clip has {stock.frames}')
        _set_root_motion(doc.root, motion)
        duration = new
    vnmclip.write_tracks(doc.root, vnmclip.Tracks(rot, pos, scale), duration)
    res.set_kv3('DATA', doc)
    return s2res.write_resource(res), notes, count


def clip_range(context):
    sc = context.scene
    return sc.frame_start, sc.frame_end


def action_clip(context, arm):
    """The game clip the rig's action plays at the start of the scene range (clips loaded or inserted into it are
    recorded), else its first."""
    from .effects import clips_of
    clips = clips_of(arm)
    start = context.scene.frame_start
    at = [c for c, first, last in clips if first - 0.5 <= start <= last]
    return at[0] if at else clips[0][0] if clips else None


def target_clip(context, arm):
    return context.scene.dlr_anim_target.strip() or action_clip(context, arm)


def write_vpk(path, files):
    """A VPK at path holding {game path: bytes}, written beside it first so a failed write leaves no half file."""
    tmp = path + '.tmp'
    try:
        _tools('mods').write(tmp, files)
        os.replace(tmp, path)
    except OSError as e:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise OSError(f'could not write {path} ({e.strerror or e})') from e


def _clip_search(self, context, edit_text):
    arm = rig_of(context.active_object)
    pak = game_pak(context)
    model = hero_model(arm) if arm else None
    if not (pak and model):
        return []
    text = edit_text.lower()
    return [n for n in exportable(pak, model) if text in n.lower()]


class DLR_OT_export_game_anim(bpy.types.Operator):
    """Save the action over the scene's frame range as a mod (.vpk) replacing the chosen game clip of this hero.
    Install it yourself: Deadlock's citadel/addons folder or a mod manager"""
    bl_idname = 'dlr.export_game_anim'
    bl_label = 'Export to Game'
    bl_options = {'REGISTER'}
    filepath: bpy.props.StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})
    filter_glob: bpy.props.StringProperty(default='*.vpk', options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        arm = rig_of(context.active_object)
        return arm is not None and arm.animation_data is not None and arm.animation_data.action is not None

    def invoke(self, context, event):
        arm = rig_of(context.active_object)
        name = target_clip(context, arm) or 'animation'
        folder = os.path.dirname(bpy.path.abspath(_last_dir[0] or bpy.data.filepath or '//'))
        self.filepath = os.path.join(folder, f"{arm['dlrig']}_{name}.vpk")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        arm = rig_of(context.active_object)
        pak = game_pak(context)
        if not pak:
            self.report({'ERROR'}, 'Deadlock not found: set its folder in the add-on preferences')
            return {'CANCELLED'}
        model = hero_model(arm)
        name = target_clip(context, arm)
        if not (model and name):
            self.report({'ERROR'}, 'Pick the game clip to replace')
            return {'CANCELLED'}
        paths = find_clips(pak, model, name)
        if not paths:
            self.report({'ERROR'}, f"{name} isn't one of {arm['dlrig']}'s own clips (it may be shared with other "
                                   'characters or in an older format): pick another clip to replace')
            return {'CANCELLED'}
        out = bpy.path.abspath(self.filepath)
        if not out.lower().endswith('.vpk'):
            out += '.vpk'
        first, last = clip_range(context)
        try:
            files, notes = {}, []
            for path in paths:
                files[path], more, count = build_clip(context, arm, pak, path, first, last)
                notes += [n for n in more if n not in notes]
            os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
            write_vpk(out, files)
        except (OSError, ValueError, LookupError) as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, f'Export failed: {type(e).__name__}: {e}')
            return {'CANCELLED'}
        _last_dir[0] = out
        for n in notes:
            self.report({'WARNING'}, n)
        also = f' ({len(paths)} game clips of that name)' if len(paths) > 1 else ''
        self.report({'INFO'}, f'{name}{also}: {count} frames saved to {out}')
        return {'FINISHED'}


# where the last export went, so the next one opens there
_last_dir = ['']


class DLR_PT_export_game_anim(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Hero Rig'
    bl_label = 'Export to Game'
    bl_parent_id = 'DLRIG_PT_game'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        arm = rig_of(context.active_object)
        return arm is not None and hero_model(arm) is not None

    def draw(self, context):
        layout = self.layout
        arm = rig_of(context.active_object)
        col = layout.column(align=True)
        col.label(text='Replace clip')
        col.prop(context.scene, 'dlr_anim_target', text='', icon='VIEWZOOM')
        name = target_clip(context, arm)
        first, last = clip_range(context)
        if name:
            uitext.label(context, layout, f'Frames {first}-{last} replace {name}', icon='ACTION')
        layout.operator('dlr.export_game_anim', icon='EXPORT')
        uitext.label(context, layout, "Saves a mod (.vpk). Install it in Deadlock's citadel/addons folder or with "
                     'a mod manager.', icon='INFO')


CLASSES = (DLR_OT_export_game_anim,)
PANELS = (DLR_PT_export_game_anim,)
_parent = [None]


def attach_panel():
    """(Re)registers the panel under Game Animations (see effects.attach_panel)."""
    for c in PANELS:
        if c.is_registered:
            bpy.utils.unregister_class(c)
    parent = getattr(bpy.types, DLR_PT_export_game_anim.bl_parent_id, None)
    _parent[0] = parent
    if parent is not None:
        for c in PANELS:
            bpy.utils.register_class(c)


def _watch_parent():
    if getattr(bpy.types, DLR_PT_export_game_anim.bl_parent_id, None) is not _parent[0]:
        attach_panel()
    return 1.0


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.dlr_anim_target = bpy.props.StringProperty(
        name='Replace Clip', search=_clip_search,
        description="The hero's game clip the export replaces. Empty: the clip the action was loaded from")
    attach_panel()
    bpy.app.timers.register(_watch_parent, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_watch_parent):
        bpy.app.timers.unregister(_watch_parent)
    for c in PANELS:
        if c.is_registered:
            bpy.utils.unregister_class(c)
    del bpy.types.Scene.dlr_anim_target
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
