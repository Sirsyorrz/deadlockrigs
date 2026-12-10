"""The game's particle effects for the Deadlock render engine: the list the effect browser shows (child systems of
other effects left out), Add Game Effect (an empty the game fires the effect at, from a start frame), and previews
fired at the 3D cursor from the browser, whose frames become the browser's thumbnails.

Control points: an effect fired on its own has no ability to place them, so they come from the effect's first preview
configuration (the particle editor's), as offsets in the empty's space; the rest sit at the empty."""
import importlib
import json
import math
import os
import threading
import time

import bpy
import numpy as np
from mathutils import Matrix

from . import gamelaunch, gamerender

PREFIX = 'particles/'
ADDED_KEY = gamerender.EFFECT_ADDED_KEY
# The game's axes in an unturned empty: GAME_FROM_BLENDER turns a quarter about Z, this takes it back (an empty's
# +X is the effect's forward).
FRAME3 = np.array(Matrix.Rotation(-math.pi / 2, 3, 'Z'), np.float64)
FOREVER = 1e9
PREVIEW_LIFE = 12.0
# seconds after firing a preview that the thumbnail looks at; the frame that differs most from before it is kept
THUMB_SHOTS = (0.35, 0.7, 1.1, 1.6)
THUMB_SIZE = 192
DIFF_MIN = 0.04  # linear difference a pixel needs to count as the effect's
EVERY = 4  # pixel stride the shots are compared at
MIN_CHANGED = 40  # changed pixels (at that stride) below which the effect showed nothing: no thumbnail


def _addon():
    return importlib.import_module(__package__)


def _vpk():
    return os.path.join(gamerender.game_dir() or '', 'citadel', 'pak01_dir.vpk')


_effect_list = {}


def game_effects():
    """Every effect in the game's main VPK as short paths ('abilities/bebop/bebop_hook'); [] without the game."""
    vpk = _vpk()
    try:
        key = (vpk, os.path.getmtime(vpk))
    except OSError:
        return []
    if key not in _effect_list:
        try:
            paths = gamelaunch.vpk_paths(vpk, 'vpcf_c')
        except (OSError, ValueError) as e:
            gamelaunch.log(f'effect list: {e}')
            paths = []
        _effect_list.clear()
        _effect_list[key] = sorted(short_name(p) for p in paths)
    return _effect_list[key]


def short_name(path):
    path = path.replace('\\', '/').lower().removesuffix('_c').removesuffix('.vpcf')
    return path.removeprefix(PREFIX)


def effect_path(short):
    """The vpcf a short path stands for (a few effects live outside particles/)."""
    if short.startswith(('materials/', 'models/')):
        return short + '.vpcf'
    return PREFIX + short + '.vpcf'


class PartsIndex(threading.Thread):
    """Reads every effect once (about 15 s) for the ones that are only parts of others (m_Children), so the browser
    can leave them out. Cached per game version."""

    def __init__(self, vpk, cache):
        super().__init__(daemon=True)
        self.vpk, self.cache = vpk, cache
        self.parts = None
        self.error = ''
        self.session = _addon().tools_module('deadlock_bridge.session')
        self.contentlib = _addon().tools_module('deadlock_bridge.core.content')
        self.particles = _addon().tools_module('deadlock_bridge.core.particles')

    def run(self):
        try:
            install = self.session.install_path()
            if install is None:
                raise RuntimeError('Deadlock not found')
            # its own content: the main thread's (clip effects) isn't made for two threads at once
            content = self.contentlib.GameContent(install)
            try:
                library = self.particles.library(content)
                parts = set()
                for path in gamelaunch.vpk_paths(self.vpk, 'vpcf_c'):
                    definition = library.get(path)
                    if definition is not None:
                        parts |= {short_name(c.path) for c in definition.children if c.path}
            finally:
                content.close()
            with open(self.cache, 'w') as f:
                json.dump({'mtime': os.path.getmtime(self.vpk), 'parts': sorted(parts)}, f)
            self.parts = parts
        except Exception as error:  # noqa: BLE001 (shown in the browser; the list still works without it)
            self.error = str(error)
            gamelaunch.log(f'effect parts: {error}')


_parts = {'thread': None, 'parts': None, 'mtime': None}


def effect_parts():
    """Short paths of the effects that are parts of others, or None while they are being found."""
    vpk = _vpk()
    try:
        mtime = os.path.getmtime(vpk)
    except OSError:
        return set()
    if _parts['parts'] is not None and _parts['mtime'] == mtime:
        return _parts['parts']
    cache = os.path.join(_addon().user_dir('effect_index'), 'parts.json')
    try:
        with open(cache) as f:
            data = json.load(f)
        if data.get('mtime') == mtime:
            _parts.update(parts=set(data['parts']), mtime=mtime)
            return _parts['parts']
    except (OSError, ValueError, KeyError):
        pass
    thread = _parts['thread']
    if thread is None or (not thread.is_alive() and thread.parts is None and not thread.error):
        thread = _parts['thread'] = PartsIndex(vpk, cache)
        thread.start()
    elif not thread.is_alive():
        if thread.parts is not None:
            _parts.update(parts=thread.parts, mtime=mtime, thread=None)
            return _parts['parts']
        return set()  # failed: everything is listed
    return None


def parts_error():
    thread = _parts['thread']
    return thread.error if thread is not None else ''


def search_game_effects(text, effects):
    """Effects whose path holds every word of text (or a hero codename for it), file name matches first."""
    text = short_name(text.strip())
    words = text.replace('/', ' ').replace('_', ' ').split()
    aliases = gamerender.hero_aliases()
    options = [{w} | aliases.get(w, set()) for w in words]
    hits = []
    for short in effects:
        flat = short.replace('/', ' ').replace('_', ' ')
        if all(any(o in flat for o in opts) for opts in options):
            name = short.rsplit('/', 1)[-1].replace('_', ' ')
            hits.append((not all(any(o in name for o in opts) for opts in options), len(short), short))
    hits.sort()
    return [short for _, _, short in hits]


_library = [None]
_points = {}


def control_points(path):
    """(points, values) the effect is fired with in an unturned empty's space, game units: {cp: (offset, 3x3)} for
    places and {cp: value} for numbers, from its first preview configuration; control points it places on things
    but has no preview for sit at the empty, those its own operators write get nothing."""
    if path in _points:
        return _points[path]
    rig_effects = _addon().tools_module('rig_effects')
    if _library[0] is None:
        session = _addon().tools_module('deadlock_bridge.session')
        _library[0] = _addon().tools_module('deadlock_bridge.core.particles').library(session.content())
    definition = _library[0].get(path)
    points, values = {0: (np.zeros(3), np.eye(3))}, {}
    if definition is not None:
        used = rig_effects.control_points(definition)
        spots = rig_effects.literal_spots(definition)
        written = rig_effects.written_points(definition)
        configs = definition.params.data.get('m_controlPointConfigurations') or []
        drivers = (configs[0].get('m_drivers') or []) if configs and isinstance(configs[0], dict) else []
        for driver in drivers:
            if not isinstance(driver, dict):
                continue
            cp = int(driver.get('m_iControlPoint', 0))
            offset = np.asarray(driver.get('m_vecOffset') or (0.0, 0.0, 0.0), np.float64)[:3]
            if cp == 0 or cp in written:
                continue
            if cp in used or cp in spots:
                points[cp] = (offset, np.eye(3))
            else:
                values[cp] = offset
        for cp in used - set(points) - set(values) - written:
            points[cp] = (np.zeros(3), np.eye(3))
    _points[path] = (points, values)
    return points, values


def effect_data(path, first, last, fps):
    """The holder's dlr_game_effect (gamerender.GameEffect): fired at first, gone after last (scene frames)."""
    points, values = control_points(path)
    rows = {str(cp): [*(FRAME3 @ offset), *(FRAME3 @ turn).ravel()] for cp, (offset, turn) in points.items()}
    return {'path': path, 'first': float(first), 'last': float(last), 'lead': 0.0, 'fps': float(fps),
            'frames': [float(first)], 'points': {k: [float(x) for x in v] for k, v in rows.items()},
            'values': {str(cp): [float(x) for x in v] for cp, v in values.items()}}


def _timing_changed(obj, context):
    data = obj.get(gamerender.EFFECT_KEY)
    if data is None or not obj.get(ADDED_KEY):
        return
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    first = obj.dlr_effect_start
    length = obj.dlr_effect_length
    data['first'] = float(first)
    data['last'] = float(first + length * fps) if length > 0 else FOREVER
    data['frames'] = [float(first)]
    data['fps'] = float(fps)
    lk = gamerender.link()
    if lk is not None and obj.name in lk.effects:
        lk.remove_effect(lk.effects[obj.name])
    obj.update_tag()


class DLR_OT_game_add_effect(bpy.types.Operator):
    bl_idname = 'dlr.game_add_effect'
    bl_label = 'Add Game Effect'
    bl_description = ('Add a game particle effect at the 3D cursor: an empty the game fires the effect at from the '
                      'current frame (Deadlock render engine only). Move and turn the empty; set when it starts and '
                      'how long it shows in the Game panel')
    bl_options = {'REGISTER', 'UNDO'}

    effect: bpy.props.StringProperty(name='Effect', description='Effect path, e.g. abilities/bebop/bebop_hook')

    def execute(self, context):
        short = short_name(self.effect)
        if short not in set(game_effects()):
            self.report({'ERROR'}, f'no such effect: {self.effect}')
            return {'CANCELLED'}
        scene = context.scene
        fps = scene.render.fps / scene.render.fps_base
        obj = bpy.data.objects.new(short.rsplit('/', 1)[-1], None)
        obj.empty_display_type = 'SPHERE'
        obj.empty_display_size = 0.25
        obj.location = scene.cursor.location
        obj[ADDED_KEY] = True
        try:
            obj[gamerender.EFFECT_KEY] = effect_data(effect_path(short), scene.frame_current, FOREVER, fps)
        except Exception as error:  # noqa: BLE001 (an effect the particle reader can't read)
            bpy.data.objects.remove(obj)
            self.report({'ERROR'}, f'could not read the effect: {error}')
            return {'CANCELLED'}
        obj.dlr_effect_start = scene.frame_current
        context.collection.objects.link(obj)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class Preview:
    """An effect fired at the 3D cursor from the browser, and the shots its thumbnail is taken from."""

    def __init__(self, short, view, before, noise):
        self.short, self.view, self.before, self.noise = short, view, before, noise
        self.entities = []
        self.fired = time.time()
        self.shots = list(THUMB_SHOTS)
        self.best = None  # (score, frame, mask)


_preview = [None]


def thumb_dir():
    return _addon().user_dir('effect_thumbs')


def thumb_path(short):
    return os.path.join(thumb_dir(), short.replace('/', '__') + '.png')


def _shot(lk, view):
    """The game frame at view as linear float RGBA, rows bottom-up, or None."""
    try:
        return lk.capture_stream(view)
    except (OSError, ValueError, TimeoutError, ConnectionError, AttributeError) as error:
        gamelaunch.log(f'effect preview: {error}')
        return None


def preview(short, context):
    """Fire short at the 3D cursor in the game (the last preview goes), and start its thumbnail. An error text, or
    ''."""
    lk = gamerender.link()
    if lk is None or not lk.running or lk.poses is None:
        return 'connect to the game to preview effects'
    end_preview()
    view = lk.wanted
    before = _shot(lk, view) if view is not None else None
    # what changes without the effect (flames, flicker, NPCs) doesn't count as the effect's
    again = _shot(lk, view) if before is not None else None
    noise = None
    if again is not None and again.shape == before.shape:
        noise = np.abs(again[::EVERY, ::EVERY, :3] - before[::EVERY, ::EVERY, :3]).max(axis=2)
    origin = gamerender.GAME_FROM_BLENDER @ context.scene.cursor.location
    points, values = control_points(effect_path(short))
    keys = {'effect_name': effect_path(short), 'start_active': '1',
            'origin': '{:.3f} {:.3f} {:.3f}'.format(*origin), 'angles': '0 0 0'}
    p = Preview(short, view, before, noise)
    try:
        for cp, (offset, _turn) in sorted(points.items()):
            if cp == 0:
                continue
            at = '{:.3f} {:.3f} {:.3f}'.format(*(np.asarray(origin) + offset))
            name = f'{gamerender.EFFECT_NAME}{os.getpid()}_preview{cp}'
            p.entities.append(lk.poses.client_spawn('info_particle_target', {'targetname': name, 'origin': at}))
            keys[f'cpoint{cp}'] = name
        p.entities.append(lk.poses.client_spawn('info_particle_system', keys))
    except (OSError, ValueError, TimeoutError) as error:
        for entity in p.entities:
            lk._remove_entity(entity)
        return f'the game did not fire it: {error}'
    lk.demo_pulse()
    p.fired = time.time()
    _preview[0] = p
    if os.path.exists(thumb_path(short) + '.none'):
        os.remove(thumb_path(short) + '.none')
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.1)
    return ''


def end_preview():
    p = _preview[0]
    _preview[0] = None
    lk = gamerender.link()
    if p is None or lk is None:
        return
    for entity in p.entities:
        lk._remove_entity(entity)


def _tick():
    p = _preview[0]
    if p is None:
        return None
    lk = gamerender.link()
    if lk is None or not lk.running:
        _preview[0] = None
        return None
    age = time.time() - p.fired
    if p.shots and age >= p.shots[0]:
        p.shots.pop(0)
        if p.before is not None and p.view is not None and p.view.close_to(lk.wanted):
            _score(p, _shot(lk, p.view))
        else:
            p.shots = []  # the view moved: the frames don't line up
        if not p.shots:
            _save_thumb(p)
    if age > PREVIEW_LIFE:
        end_preview()
        return None
    return 0.05


def _score(p, frame):
    if frame is None or frame.shape != p.before.shape:
        return
    diff = np.abs(frame[::EVERY, ::EVERY, :3] - p.before[::EVERY, ::EVERY, :3]).max(axis=2)
    if p.noise is not None:
        diff = np.maximum(diff - 2.0 * p.noise, 0.0)
    mask = diff > DIFF_MIN
    score = float(diff[mask].sum())
    if p.best is None or score > p.best[0]:
        p.best = (score, frame, mask)


def _save_thumb(p):
    png = thumb_path(p.short)
    if p.best is None or p.best[2].sum() < MIN_CHANGED:
        open(png + '.none', 'w').close()
        return
    _score_, frame, mask = p.best
    ys, xs = np.nonzero(mask)
    h, w = frame.shape[:2]
    # the box of what changed, a little bigger, square, inside the frame
    y0, y1 = np.percentile(ys, (2, 98)) * EVERY
    x0, x1 = np.percentile(xs, (2, 98)) * EVERY
    side = max(y1 - y0, x1 - x0) * 1.2 + 16
    side = int(min(max(side, 96), h, w))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = int(min(max(cy - side / 2, 0), h - side))
    left = int(min(max(cx - side / 2, 0), w - side))
    crop = frame[top:top + side, left:left + side, :3]
    idx = (np.arange(THUMB_SIZE) * side / THUMB_SIZE).astype(int)
    small = crop[idx][:, idx]
    srgb = np.where(small <= 0.0031308, small * 12.92, 1.055 * np.power(np.clip(small, 0.0031308, None), 1 / 2.4)
                    - 0.055)
    rgba = np.ones((THUMB_SIZE, THUMB_SIZE, 4), np.float32)
    rgba[..., :3] = np.clip(srgb, 0.0, 1.0)
    img = bpy.data.images.new('dlr_effect_thumb', THUMB_SIZE, THUMB_SIZE)
    try:
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = png
        img.file_format = 'PNG'
        img.save()
    finally:
        bpy.data.images.remove(img)


def draw_object(context, col, obj):
    """The Game panel's settings of an added effect."""
    data = obj.get(gamerender.EFFECT_KEY)
    if data is not None:
        from . import uitext
        uitext.label(context, col, short_name(data['path']), icon='PARTICLES')
    col.prop(obj, 'dlr_effect_start')
    col.prop(obj, 'dlr_effect_length')


CLASSES = (DLR_OT_game_add_effect,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.dlr_effect_start = bpy.props.IntProperty(
        name='Start Frame', update=_timing_changed,
        description='The frame the game fires this effect on (scrubbing before it and back fires it again)')
    bpy.types.Object.dlr_effect_length = bpy.props.FloatProperty(
        name='Length', min=0.0, unit='TIME_ABSOLUTE', update=_timing_changed,
        description='Seconds the effect shows from its start frame; 0 keeps it until it ends by itself')


def unregister():
    end_preview()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    del bpy.types.Object.dlr_effect_length
    del bpy.types.Object.dlr_effect_start
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
