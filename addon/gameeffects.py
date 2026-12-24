"""The game's particle effects for the Deadlock render engine: the list the effect browser shows (child systems of
other effects left out), Add Game Effect (an empty the game fires the effect at, from a start frame), and the
browser's previews and thumbnails, both made with the add-on's own particle simulation (tools/deadlock_bridge, as
Clip Effects), so they work without the game: a click builds the effect at the 3D cursor, and a background Blender
renders the thumbnails of the effects in view (effect_thumbs.py).

Control points: an effect fired on its own has no ability to place them, so they come from the effect's first preview
configuration (the particle editor's), as offsets in the empty's space; the rest sit at the empty."""
import importlib
import json
import math
import os
import queue
import subprocess
import threading

import bpy
import numpy as np
from mathutils import Matrix

from . import bridgebuffs, gamelaunch, gamerender

PREFIX = 'particles/'
ADDED_KEY = gamerender.EFFECT_ADDED_KEY
# The game's axes in an unturned empty: GAME_FROM_BLENDER turns a quarter about Z, this takes it back (an empty's
# +X is the effect's forward).
FRAME3 = np.array(Matrix.Rotation(-math.pi / 2, 3, 'Z'), np.float64)
FOREVER = 1e9
BUFF_EFFECT = 'particles/environment/powerup_spawner_ambient.vpcf'
BUFF_CRACKED_EFFECT = 'particles/environment/powerup_spawner_ambient_damaged.vpcf'
THUMB_SIZE = 128
THUMB_BATCH = 6
THUMB_STALL = 90.0  # seconds without an effect finishing before the renderer is taken as stuck
HERE = os.path.dirname(os.path.abspath(__file__))
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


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


def add_buff(context, root, kind, cracked):
    """Make an empty a bridge buff: the game's effect for it, with its spawner's values."""
    color, icon = bridgebuffs.KINDS[kind]
    scene = context.scene
    data = effect_data(BUFF_CRACKED_EFFECT if cracked else BUFF_EFFECT, scene.frame_current, FOREVER,
                       scene.render.fps / scene.render.fps_base)
    data['values'].update({'60': [float(c) for c in color], '1': [bridgebuffs.SPAWNER_SCALE, float(icon), 0.0]})
    for cp in data['values']:
        data['points'].pop(cp, None)
    root[ADDED_KEY] = True
    root[gamerender.EFFECT_KEY] = data
    root.dlr_effect_start = scene.frame_current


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


def thumb_dir():
    return _addon().user_dir('effect_thumbnails')


def thumb_path(short):
    return os.path.join(thumb_dir(), short.replace('/', '__') + '.png')


def thumb_done(short):
    png = thumb_path(short)
    return os.path.exists(png) or os.path.exists(png + '.none')


class ThumbWorker(threading.Thread):
    """Renders the thumbnails of the newest list of effects asked for, top first, in one background Blender kept
    running (effect_thumbs.py) with the add-on's particle simulation."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.wanted = []
        self.running = True
        self.busy = 0
        self.error = ''
        self.blender = None
        self.lines = queue.Queue()
        # resolved on the main thread: bpy isn't safe to call from this one
        self.blender_path = bpy.app.binary_path
        self.tools = _addon().tools_dir()
        self.install = _install_dir()
        self.textures = os.path.join(thumb_dir(), 'textures')

    def want(self, shorts):
        with self.lock:
            if shorts == self.wanted:
                return
            self.wanted = list(shorts)
        self.event.set()

    def run(self):
        while self.running:
            self.event.wait()
            self.event.clear()
            while self.running:
                with self.lock:
                    todo = [s for s in self.wanted if not thumb_done(s)]
                self.busy = len(todo)
                if not todo:
                    break
                try:
                    self.make(todo[:THUMB_BATCH])
                    self.error = ''
                except Exception as error:  # noqa: BLE001 (shown in the browser; a batch must not kill the thread)
                    self.error = str(error)
                    gamelaunch.log(f'effect thumbnails: {error}')
                    for short in todo[:THUMB_BATCH]:
                        if not thumb_done(short):
                            open(thumb_path(short) + '.none', 'w').close()
            self.busy = 0

    def _start(self):
        if not self.install:
            raise FileNotFoundError('Deadlock not found (set its folder in the add-on preferences)')
        os.makedirs(self.textures, exist_ok=True)
        self.blender = subprocess.Popen(
            [self.blender_path, '-b', '--factory-startup', '-P', os.path.join(HERE, 'effect_thumbs.py'), '--',
             self.tools, self.install, self.textures],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=NO_WINDOW)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.blender, self.lines), daemon=True).start()

    @staticmethod
    def _read(proc, lines):
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def make(self, shorts):
        if self.blender is None or self.blender.poll() is not None:
            self._start()
        items = [[effect_path(s), thumb_path(s)] for s in shorts]
        self.blender.stdin.write(json.dumps({'items': items, 'size': THUMB_SIZE}) + '\n')
        self.blender.stdin.flush()
        finished = 0
        while True:
            try:
                line = self.lines.get(timeout=THUMB_STALL)
            except queue.Empty:
                # an effect the simulation never finishes gets no thumbnail; the rest of the batch goes again
                self.blender.kill()
                open(thumb_path(shorts[finished]) + '.none', 'w').close()
                return
            if line is None:
                raise RuntimeError('the thumbnail renderer (background Blender) quit')
            if line.startswith('ITEM'):
                finished += 1
            elif line.startswith('DONE'):
                return

    def stop(self):
        self.running = False
        self.event.set()
        if self.blender and self.blender.poll() is None:
            self.blender.kill()


_worker = [None]


def worker():
    if _worker[0] is None or not _worker[0].is_alive():
        _worker[0] = ThumbWorker()
        _worker[0].start()
    return _worker[0]


def thumbs_state():
    """(effects still to render, error) of the thumbnail worker."""
    w = _worker[0]
    return (w.busy, w.error) if w is not None else (0, '')


def _particles():
    from . import particles
    return particles


def _install_dir():
    """The Deadlock folder the add-on's particle simulation reads (its preferences, else the one found)."""
    _particles().bridge_particles()
    return _addon().tools_module('deadlock_bridge.session').install_path()


PREVIEW_KEY = 'dlr_effect_preview'
_blender_preview = [None]


def preview_in_blender(short, context):
    """Build short at the 3D cursor with the add-on's own particle simulation (the bridge's, as Clip Effects), looping
    with the timeline from the moment it draws the most. The last preview goes. A note for the browser, or ''."""
    end_preview()
    bridge = _particles().bridge_particles()
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    if context.window:
        context.window.cursor_set('WAIT')
    try:
        holder = bridge.spawn_particle_system(context, effect_path(short), scene.cursor.matrix, time=None,
                                              playback={'loop': True, 'length': None,
                                                        'start': scene.frame_current / fps})
    except LookupError as error:
        return str(error)
    except Exception as error:  # noqa: BLE001 (an effect the simulation can't build must not break browsing)
        gamelaunch.log(f'effect preview {short}: {error}')
        return f'could not build it: {error}'
    finally:
        if context.window:
            context.window.cursor_set('DEFAULT')
    if holder is None:
        return 'the add-on\'s particle simulation draws nothing for this effect'
    holder[PREVIEW_KEY] = True
    _blender_preview[0] = holder.name
    if scene.render.engine == gamerender.ENGINE_ID:
        return 'built in Blender: it shows in Solid and Material Preview, not in the game view'
    return ''


def _end_blender_preview():
    holder = bpy.data.objects.get(_blender_preview[0]) if _blender_preview[0] else None
    _blender_preview[0] = None
    if holder is not None and holder.get(PREVIEW_KEY):
        bpy.data.batch_remove([holder, *holder.children_recursive])


def end_preview():
    _end_blender_preview()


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
    if _worker[0] is not None:
        _worker[0].stop()
        _worker[0] = None
    del bpy.types.Object.dlr_effect_length
    del bpy.types.Object.dlr_effect_start
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
