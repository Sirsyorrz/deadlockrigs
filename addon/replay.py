"""Replays: a Deadlock demo (.dem) playing in the connected game with Blender's timeline as its clock, and Crop,
which records every chosen hero's pose from In to Out (the preview range) and bakes it onto their rigs.

Frame f of the timeline shows demo tick f * 64 / fps. The game draws entities INTERP_TICKS behind its clock, so the
game time (client curtime) that shows tick T is (T + server_start_tick + INTERP_TICKS) / 64."""
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time

import bpy
import numpy as np

from . import gamerender, uitext

TICK_RATE = 64
INTERP_TICKS = 2
SEEK_MIN_TICK = 64
# the bridge's pose ring (bridge.c RECORD_*)
RING_HEAD = 64
RING_SLOTS = 1024
RING_ENTRY = 32 + 1024 * 32
_RING_RECORD = struct.Struct('<IIIIifQ')
FULL_MASK = 0xfffff
# a recorded pose counts for a frame when it was drawn this close to it (frames); the game's clock lags a tick on
# some frames, which at 30 fps is ~0.47 frame
FRAME_SLACK = 0.25
FRAME_LAG = 0.6
# gaps in a hero's recording up to this many frames are filled in; longer ones (dead, not drawn) fold the rig away
FILL_GAP = 4
BAKE_CHUNK = 256  # frames of matrices at a time
KEY_BATCH = 96  # key groups (bone x location/rotation/scale) reduced at a time
# what the bake's keys may be off by after dropping keys a straight line between their neighbours gives
ROT_TOLERANCE = 0.0015
LOC_TOLERANCE = 0.0005
SCALE_TOLERANCE = 0.001
LOAD_TIMEOUT = 180.0
# frames a second under which the game counts as minimised (a frozen clock draws up to 60)
SLOW_VIEWS = 25
SLOW_NOTE = 'the game window is minimised, which slows the game down: restore it (it can stay behind Blender)'
# while the timeline plays, the demo runs on its own clock; it is put back on the timeline's frame when they drift
# this far apart (game seconds)
PLAY_DRIFT = 0.5
# Crop runs the game through every frame: longer ranges take minutes and gigabytes
CROP_MAX_SECONDS = 600
FOCUS_HEIGHT = 1.0  # Go to Hero looks at this far above the hero's feet (m)
FOCUS_DISTANCE = 5.0
HERE = os.path.dirname(__file__)


def tool_path():
    """The demo parser for this platform (native/dlr_demo, built on Boon's parser), or None."""
    exe = 'dlr_demo.exe' if sys.platform == 'win32' else 'dlr_demo'
    platform = 'windows-x64' if sys.platform == 'win32' else 'linux-x64'
    for path in (os.path.join(HERE, 'native', exe),
                 os.path.join(os.path.dirname(HERE), 'native', 'dlr_demo', 'build', platform, exe)):
        if os.path.exists(path):
            # extensions are installed from a zip, which keeps no executable bit
            if sys.platform != 'win32' and not os.access(path, os.X_OK):
                os.chmod(path, 0o755)
            return path
    return None


def _run(*args, timeout=300):
    tool = tool_path()
    if tool is None:
        raise RuntimeError('the demo parser (dlr_demo) is missing from the add-on')
    flags = 0x08000000 if sys.platform == 'win32' else 0  # CREATE_NO_WINDOW
    done = subprocess.run([tool, *args], capture_output=True, text=True, timeout=timeout, creationflags=flags)
    if done.returncode:
        raise RuntimeError(done.stderr.strip().removeprefix('dlr_demo: ') or f'dlr_demo failed ({done.returncode})')
    return done.stdout


_INFO = {}


def demo_info(path):
    """{build, map, server_start_tick, ticks, seconds, players: [{name, steam_id, team, hero_id, pawn}]}."""
    key = (path, os.path.getmtime(path))
    if key not in _INFO:
        _INFO[key] = json.loads(_run('info', path))
    return _INFO[key]


def hero_ticks(path, first, last, step=1):
    """Every hero pawn every `step` demo ticks in [first, last]: (header, structured array with the fields
    header['record'] names)."""
    fd, out = tempfile.mkstemp(suffix='.dlrd')
    os.close(fd)
    try:
        _run('heroes', path, str(int(first)), str(int(last)), out, str(int(step)))
        data = open(out, 'rb').read()
    finally:
        os.remove(out)
    if data[:4] != b'DLRD':
        raise RuntimeError('the demo parser wrote no hero data')
    size = struct.unpack_from('<I', data, 8)[0]
    head = json.loads(data[12:12 + size])
    fields = head['record']
    dtype = np.dtype([(k, '<i4') for k in fields[:6]] + [(k, '<f4') for k in fields[6:]])
    return head, np.frombuffer(data, dtype, offset=12 + size)


def game_path(path):
    """A path as the game sees it (Proton maps / to Z:)."""
    path = os.path.abspath(path)
    return path if sys.platform == 'win32' else 'Z:' + path.replace('/', '\\')


def ring_path(port=gamerender.BRIDGE_PORT):
    if sys.platform == 'win32':
        return os.path.join(tempfile.gettempdir(), f'dlr-record-{port}')
    return f'/dev/shm/dlr-record-{port}'


class Replay:
    """The demo the connected game plays, and how timeline frames map onto it."""

    def __init__(self, path, info):
        self.path = path
        self.info = info
        self.start_tick = info['server_start_tick']

    def tick(self, frame, fps):
        return frame * TICK_RATE / fps

    def game_time(self, frame, fps):
        return (self.tick(frame, fps) + self.start_tick + INTERP_TICKS) / TICK_RATE

    def frame(self, game_time, fps):
        return (game_time * TICK_RATE - self.start_tick - INTERP_TICKS) * fps / TICK_RATE

    def seek_tick(self, target):
        """The demo_gototick tick that lands a little before game time `target` (it lands 1 or 2 ticks past)."""
        return max(SEEK_MIN_TICK, int(target * TICK_RATE) - self.start_tick - 40)

    def clamp(self, target):
        """Game time `target` kept inside the demo: demo_gototick 0 ends the playback, and so does running off
        its end."""
        lo = (self.start_tick + SEEK_MIN_TICK + 40) / TICK_RATE
        hi = (self.start_tick + self.info['ticks'] - TICK_RATE) / TICK_RATE
        return min(max(target, lo), hi)


def fps(scene):
    return scene.render.fps / scene.render.fps_base


def crop_range(scene):
    """The frames Crop bakes: the preview range (In / Out) when it is on, else the scene's."""
    if scene.use_preview_range:
        return scene.frame_preview_start, scene.frame_preview_end
    return scene.frame_start, scene.frame_end


def rig_path(slug):
    from . import rig_path as path
    return path(slug)


def _redraw_game():
    lk = gamerender._link
    if lk and lk.replay is not None:
        lk.sync_puppets(bpy.context.evaluated_depsgraph_get())


_HEROES = None


def hero_for_model(model):
    """heroes.json's entry whose model the pawn draws, or None."""
    global _HEROES
    if _HEROES is None:
        from . import heroes
        _HEROES = {h['model']: h for h in heroes() if h.get('model')}
    return _HEROES.get(model)


# Seeking for the viewport runs on its own thread, newest frame wins: a gototick takes seconds. Frames asked for
# while one is being seeked (scrubbing) are seeked quickly; once it rests SCRUB_SETTLE, the last is seeked again
# properly.
_seek = {'want': None, 'thread': None, 'busy': False, 'scrub': False}
SCRUB_SETTLE = 0.3
_seek_lock = threading.Lock()


def request_seek(frame, rate, play=False):
    """Show the frame in the game. play: then let the demo run on in real time (the timeline is playing)."""
    with _seek_lock:
        _seek['scrub'] |= _seek['busy'] and not play
        _seek['want'] = (frame, rate, play)
        _seek['busy'] = True
        if _seek['thread'] is None or not _seek['thread'].is_alive():
            _seek['thread'] = threading.Thread(target=_seek_loop, daemon=True)
            _seek['thread'].start()


def _seek_loop():
    last = None
    while True:
        with _seek_lock:
            want = _seek['want']
            _seek['want'] = None
            quick = _seek['scrub']
            if want is None and quick:
                _seek['scrub'] = False
            elif want is None:
                _seek['busy'] = False
                return
        if want is None:
            # scrubbing stopped (or paused): the last frame again, with the preroll
            time.sleep(SCRUB_SETTLE)
            with _seek_lock:
                if _seek['want'] is not None:
                    _seek['scrub'] = True
                    continue
            want, quick = last, False
        last = want
        lk = gamerender._link
        if lk is None or lk.replay is None or not lk.running or not lk.poses or want is None:
            continue
        frame, rate, play = want
        try:
            lk.replay_seek(lk.replay.game_time(frame, rate), exact=False, hold=not play, quick=quick and not play)
            if play and lk.replay_playing:
                lk.poses.time(False, lk.time_step)
        except OSError as error:
            lk.error = f'replay: {error}'
        except AttributeError:
            pass  # disconnected meanwhile


def _live(scene):
    lk = gamerender._link
    if (lk is None or lk.replay is None or not lk.running or not lk.poses or not scene.dlr_replay_live
            or lk.render_frame is not None or bpy.app.is_job_running('RENDER')):
        return None
    return lk


@bpy.app.handlers.persistent
def _frame_changed(scene, _depsgraph=None):
    lk = _live(scene)
    if lk is None:
        return
    frame, rate = scene.frame_current + scene.frame_subframe, fps(scene)
    if not lk.replay_playing:
        request_seek(frame, rate)
        return
    # playing: the demo keeps its own time; only a drift (a jump, a loop, Blender falling behind) seeks
    if _seek['busy']:
        return
    try:
        now = lk.poses.time(False, lk.time_step)['game_time']
    except OSError:
        return
    if abs(now - lk.replay.game_time(frame, rate)) > PLAY_DRIFT:
        request_seek(frame, rate, play=True)


@bpy.app.handlers.persistent
def _playback_started(scene, _depsgraph=None):
    lk = _live(scene)
    if lk is not None:
        lk.replay_playing = True
        request_seek(scene.frame_current, fps(scene), play=True)


@bpy.app.handlers.persistent
def _playback_stopped(scene, _depsgraph=None):
    lk = gamerender._link
    if lk is None or not lk.replay_playing:
        return
    lk.replay_playing = False
    if _live(scene) is not None:
        request_seek(scene.frame_current, fps(scene))


def _attach(lk, path, info):
    """The game plays the demo: the timeline drives it from now on."""
    lk.replay = Replay(path, info)
    lk.paused = True
    lk.replay_playing = False
    lk.replay_stale.clear()
    lk.demo_paused = None
    lk.demo_hold(True)
    lk._hold_clock()
    scene = bpy.context.scene
    rate = fps(scene)
    # the timeline spans the match; Crop takes the preview range (In / Out)
    scene.frame_start = 0
    scene.frame_end = max(1, int((info['ticks'] - TICK_RATE) * rate / TICK_RATE))
    players = scene.dlr_replay_players
    players.clear()
    try:
        models = {p['entity']: p['model'] for p in lk.poses.pawns()['pawns']}
    except OSError:
        models = {}
    lk.replay_models = set(models.values())
    for p in sorted(info['players'], key=lambda p: (p['team'], p['name'] or '')):
        if not p.get('pawn') or not p.get('hero_id'):
            continue  # spectators, casters
        item = players.add()
        item.entity = p['pawn']
        item.player = p['name'] or ''
        item.team = p['team']
        hero = hero_for_model(models.get(p['pawn'], ''))
        item.slug = hero['slug'] if hero else ''
        item.hero = hero['name'] if hero else f'hero {p["hero_id"]}'
        item.rigged = item.bake = bool(item.slug) and os.path.exists(rig_path(item.slug))
    if not scene.frame_start <= scene.frame_current <= scene.frame_end:
        scene.frame_current = scene.frame_start
    request_seek(scene.frame_current, rate)


_loading = {}
_load_error = ['']


def _load_poll():
    """After playdemo: reconnect once the game draws again, then wait for the match's heroes."""
    r = _loading
    if not r:
        return None
    lk = gamerender._link
    if time.time() - r['since'] > LOAD_TIMEOUT:
        _load_error[0] = 'The replay did not load in time'
        _loading.clear()
        gamerender.replay_loading = False
        gamerender._redraw_properties()
        return None
    if lk is None or not lk.running or not lk.poses:
        return 0.5
    try:
        state = lk.poses.pawns()
    except OSError:
        return 0.5
    if state['tickcount'] < r['info']['server_start_tick'] or len(state['pawns']) < 2:
        return 0.5
    path, info = r['path'], r['info']
    _loading.clear()
    _attach(lk, path, info)
    gamerender.replay_loading = False
    gamerender._redraw_properties()
    return None


class DLR_OT_replay_play(bpy.types.Operator):
    bl_idname = 'dlr.replay_play'
    bl_label = 'Play Replay'
    bl_description = ('Load the replay in the connected game. The timeline then picks the moment it shows: frame '
                      'f is the match f / fps seconds in. Takes 20-40 s')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.running and lk.poses is not None and not _loading

    def execute(self, context):
        path = bpy.path.abspath(context.scene.dlr_replay_path)
        if not os.path.isfile(path):
            self.report({'ERROR'}, 'Pick a replay file (.dem) first')
            return {'CANCELLED'}
        try:
            info = demo_info(path)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            self.report({'ERROR'}, f'Could not read the replay: {error}')
            return {'CANCELLED'}
        lk = gamerender._link
        lk.replay = None
        lk.remove_spawned()
        lk.con.send('citadel_hud_visible 0', 'citadel_photomode_enabled 1', f'playdemo "{game_path(path)}"')
        time.sleep(0.5)
        gamerender.replay_loading = True
        gamerender.reconnect_after_load(lk, f'replay {os.path.basename(path)}', setup=())
        _load_error[0] = ''
        _loading.update({'path': path, 'info': info, 'since': time.time()})
        bpy.app.timers.register(_load_poll, first_interval=2.0)
        return {'FINISHED'}


def replays_dir():
    """The game's own replay folder (citadel/replays), or None."""
    game = gamerender.game_dir()
    path = os.path.join(game, 'citadel', 'replays') if game else ''
    return path if os.path.isdir(path) else None


class DLR_OT_replay_browse(bpy.types.Operator):
    bl_idname = 'dlr.replay_browse'
    bl_label = 'Choose Replay'
    bl_description = 'Pick a replay (.dem); opens in the game\'s replay folder'

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.dem', options={'HIDDEN'})

    def invoke(self, context, event):
        current = bpy.path.abspath(context.scene.dlr_replay_path)
        folder = os.path.dirname(current) if os.path.isfile(current) else replays_dir()
        if folder:
            self.filepath = os.path.join(folder, os.path.basename(current) if os.path.isfile(current) else '')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        context.scene.dlr_replay_path = self.filepath
        return {'FINISHED'}


class DLR_OT_replay_mark(bpy.types.Operator):
    bl_idname = 'dlr.replay_mark'
    bl_label = 'Set In'
    bl_description = 'Crop starts (In) or ends (Out) at the current frame (the timeline\'s preview range)'

    out: bpy.props.BoolProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return 'Crop ends at the current frame' if properties.out else 'Crop starts at the current frame'

    def execute(self, context):
        scene = context.scene
        first, last = crop_range(scene)
        frame = scene.frame_current
        if self.out:
            first, last = min(first, frame), frame
        else:
            first, last = frame, max(last, frame)
        if not scene.use_preview_range:
            # the other end of a fresh range: a minute away rather than the match's other end
            minute = int(60 * fps(scene))
            first, last = (frame - minute, frame) if self.out else (frame, frame + minute)
            first, last = max(first, scene.frame_start), min(last, scene.frame_end)
        scene.use_preview_range = True
        scene.frame_preview_start, scene.frame_preview_end = first, last
        return {'FINISHED'}


class DLR_OT_replay_focus(bpy.types.Operator):
    bl_idname = 'dlr.replay_focus'
    bl_label = 'Go to Hero'
    bl_description = ('Move the view to this hero (the camera when you look through it), and select their rig if '
                      'there is one')
    bl_options = {'REGISTER', 'UNDO'}

    entity: bpy.props.IntProperty()

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.replay is not None and lk.poses is not None

    def execute(self, context):
        from mathutils import Vector
        lk = gamerender._link
        try:
            pawn = next((p for p in lk.poses.pawns()['pawns'] if p['entity'] == self.entity), None)
        except OSError as error:
            self.report({'ERROR'}, f'The game did not answer: {error}')
            return {'CANCELLED'}
        if pawn is None:
            self.report({'WARNING'}, 'That hero is not in the game right now')
            return {'CANCELLED'}
        target = gamerender.BLENDER_FROM_GAME @ Vector(pawn['origin']) + Vector((0.0, 0.0, FOCUS_HEIGHT))
        scene = context.scene
        space = context.space_data if context.space_data and context.space_data.type == 'VIEW_3D' else None
        rv3d = space.region_3d if space else None
        if rv3d is not None and rv3d.view_perspective == 'CAMERA' and scene.camera:
            cam = scene.camera
            forward = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
            cam.location = target - forward.normalized() * FOCUS_DISTANCE
        elif rv3d is not None:
            rv3d.view_location = target
            rv3d.view_distance = FOCUS_DISTANCE
        arm = next((o for o in scene.objects if o.type == 'ARMATURE' and o.get('dlr_replay_entity') == self.entity
                    and o.get('dlr_replay_path') == lk.replay.path), None)
        if arm is not None and arm.visible_get() and context.mode == 'OBJECT':
            for o in context.selected_objects:
                o.select_set(False)
            arm.select_set(True)
            context.view_layer.objects.active = arm
        return {'FINISHED'}


MARKS_KEY = 'dlr_replay_marks'  # markers cannot hold custom properties: the scene keeps the names it put there
LOCALIZATION = ('citadel_gc_mod_names', 'citadel_heroes', 'citadel_main')
_ABILITY_NAMES = {}


def demo_events(path):
    """Hero kills ({tick, kind 'kill', victim, attacker, assisters}) and ability / item casts ({tick, kind 'cast',
    caster, ability}), entities by index, ticks as hero_ticks'."""
    return json.loads(_run('events', path))


def ability_name(ability):
    """The ability's English name from the game's localization files, else made from its identifier."""
    if not _ABILITY_NAMES:
        game = gamerender.game_dir()
        pattern = re.compile(r'^\s*"([a-z0-9_]+)"\s+"([^"]+)"', re.M)
        for folder in LOCALIZATION:
            path = os.path.join(game or '', 'citadel', 'resource', 'localization', folder, f'{folder}_english.txt')
            try:
                text = open(path, encoding='utf-8', errors='replace').read()
            except OSError:
                continue
            for key, value in pattern.findall(text):
                _ABILITY_NAMES.setdefault(key, value)
        _ABILITY_NAMES.setdefault('', '')
    if ability in _ABILITY_NAMES:
        return _ABILITY_NAMES[ability]
    words = ability.removeprefix('citadel_').removeprefix('ability_').removeprefix('upgrade_').split('_')
    return ' '.join(words).capitalize()


class DLR_OT_replay_markers(bpy.types.Operator):
    bl_idname = 'dlr.replay_markers'
    bl_label = 'Mark Events'
    bl_description = ('Put timeline markers where heroes die (and who killed them), and where the heroes ticked for '
                      'Crop cast abilities or items between In and Out')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.replay is not None

    def execute(self, context):
        scene = context.scene
        replay = gamerender._link.replay
        try:
            events = demo_events(replay.path)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            self.report({'ERROR'}, f'Could not read the replay: {error}')
            return {'CANCELLED'}
        heroes = {p.entity: p.hero for p in scene.dlr_replay_players}
        casters = {p.entity for p in scene.dlr_replay_players if p.bake}
        first, last = crop_range(scene)
        rate = fps(scene)
        old = set(scene.get(MARKS_KEY, ()))
        for m in [m for m in scene.timeline_markers if m.name in old]:
            scene.timeline_markers.remove(m)
        names, kills, casts = set(), 0, 0
        for event in events:
            frame = round(event['tick'] * rate / TICK_RATE)
            if event['kind'] == 'kill' and event['victim'] in heroes:
                killer = heroes.get(event['attacker'])
                name = f'{heroes[event["victim"]]} killed' + (f' by {killer}' if killer else '')
                kills += 1
            elif event['kind'] == 'cast' and event['caster'] in casters and first <= frame <= last:
                name = f'{heroes[event["caster"]]}: {ability_name(event["ability"] or "")}'
                casts += 1
            else:
                continue
            scene.timeline_markers.new(name, frame=frame)
            names.add(name)
        scene[MARKS_KEY] = sorted(names)
        self.report({'INFO'}, f'{kills} kills and {casts} casts marked')
        return {'FINISHED'}


class Recorder(threading.Thread):
    """Drains the bridge's pose ring while the game runs through the frames: for each wanted pawn, per frame, the
    pose drawn closest to that frame's time, of the bones in its index list."""

    def __init__(self, lk, wanted, first, last, rate):
        super().__init__(daemon=True)
        self.lk, self.first, self.last, self.rate = lk, first, last, rate
        count = last - first + 1
        self.bones = wanted  # entity -> game bone indices
        self.needs = {e: int(idx.max()) + 1 if len(idx) else 0 for e, idx in wanted.items()}
        self.data = {e: np.zeros((count, len(idx), 8), np.float32) for e, idx in wanted.items()}
        self.dist = {e: np.full(count, np.inf) for e in wanted}
        self.reached = first - 1
        self.lost = 0
        self.stop = False
        self.error = ''
        self.start_claim = 0

    def run(self):
        try:
            with open(ring_path(), 'rb') as f:
                ring = mmap.mmap(f.fileno(), RING_HEAD + RING_SLOTS * RING_ENTRY, **(
                    {'access': mmap.ACCESS_READ} if sys.platform == 'win32' else {'prot': mmap.PROT_READ}))
            try:
                self._drain(ring)
            finally:
                ring.close()
        except (OSError, ValueError) as error:
            self.error = str(error)

    def _drain(self, ring):
        replay, rate = self.lk.replay, self.rate
        next_claim = self.start_claim
        votes = {}  # timeline frame - game frame count -> records that agree
        while not self.stop:
            claimed = struct.unpack_from('<I', ring, 8)[0]
            if claimed - next_claim > RING_SLOTS:
                self.lost += claimed - next_claim - RING_SLOTS
                next_claim = claimed - RING_SLOTS
            for claim in range(next_claim, claimed):
                at = RING_HEAD + RING_ENTRY * (claim % RING_SLOTS)
                seq, entity, count, framecount, _tick, curtime, mask = _RING_RECORD.unpack_from(ring, at)
                if seq != claim + 1:
                    if seq <= claim and claimed - claim < RING_SLOTS // 2:
                        claimed = claim  # still being written: read it next time
                        break
                    self.lost += 1
                    continue
                frame = replay.frame(curtime, rate)
                self.reached = max(self.reached, frame)
                bones = self.bones.get(entity)
                if bones is None or (mask & FULL_MASK) != FULL_MASK:
                    continue
                # Run frames are one timeline frame each, but now and then the clock the record reads is a tick
                # behind the frame it draws: the frame comes from the game's frame counter.
                index = round(frame)
                if abs(frame - index) <= FRAME_SLACK:
                    if self.first <= index <= self.last:
                        votes[index - framecount] = votes.get(index - framecount, 0) + 1
                elif votes:
                    index = framecount + max(votes, key=votes.get)
                off = abs(frame - index)
                if off > FRAME_LAG or not self.first <= index <= self.last:
                    continue
                k = index - self.first
                if off >= self.dist[entity][k] or self.needs[entity] > count:
                    continue
                pose = np.frombuffer(ring, np.float32, count * 8, at + 32).reshape(count, 8)
                self.data[entity][k] = pose[bones]
                self.dist[entity][k] = off
            next_claim = claimed
            time.sleep(0.002)


def _matrices(rows):
    """(..., 8) pos xyz, scale, quat xyzw -> (..., 4, 4)."""
    x, y, z, w = (rows[..., 4 + i] for i in range(4))
    s = rows[..., 3]
    m = np.zeros(rows.shape[:-1] + (4, 4), np.float64)
    m[..., 0, 0] = (1 - 2 * (y * y + z * z)) * s
    m[..., 0, 1] = 2 * (x * y - z * w) * s
    m[..., 0, 2] = 2 * (x * z + y * w) * s
    m[..., 1, 0] = 2 * (x * y + z * w) * s
    m[..., 1, 1] = (1 - 2 * (x * x + z * z)) * s
    m[..., 1, 2] = 2 * (y * z - x * w) * s
    m[..., 2, 0] = 2 * (x * z - y * w) * s
    m[..., 2, 1] = 2 * (y * z + x * w) * s
    m[..., 2, 2] = (1 - 2 * (x * x + y * y)) * s
    m[..., :3, 3] = rows[..., :3]
    m[..., 3, 3] = 1.0
    return m


def _quaternions(r):
    """(..., 3, 3) rotation matrices -> (..., 4) quaternions w x y z."""
    t = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    q = np.empty(r.shape[:-2] + (4,))
    cases = np.argmax(np.stack([t, r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]]), axis=0)
    for case in range(4):
        sel = cases == case
        m = r[sel]
        if case == 0:
            s = np.sqrt(1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]) * 2
            q[sel] = np.stack([s / 4, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s,
                               (m[:, 1, 0] - m[:, 0, 1]) / s], -1)
        elif case == 1:
            s = np.sqrt(1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]) * 2
            q[sel] = np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s, s / 4, (m[:, 0, 1] + m[:, 1, 0]) / s,
                               (m[:, 0, 2] + m[:, 2, 0]) / s], -1)
        elif case == 2:
            s = np.sqrt(1 + m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]) * 2
            q[sel] = np.stack([(m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 0, 1] + m[:, 1, 0]) / s, s / 4,
                               (m[:, 1, 2] + m[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(1 + m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]) * 2
            q[sel] = np.stack([(m[:, 1, 0] - m[:, 0, 1]) / s, (m[:, 0, 2] + m[:, 2, 0]) / s,
                               (m[:, 1, 2] + m[:, 2, 1]) / s, s / 4], -1)
    return q


def _fill_gaps(data, have):
    """Frames without a recorded pose: short gaps are blended from both sides, longer ones keep the nearest pose.
    Returns the frames that stay empty for long (the hero wasn't drawn: dead)."""
    known = np.nonzero(have)[0]
    hold = np.zeros(len(have), bool)
    if not len(known):
        hold[:] = True
        return hold
    frames = np.nonzero(~have)[0]
    if not len(frames):
        return hold
    after = np.searchsorted(known, frames)
    before = np.clip(after - 1, 0, len(known) - 1)
    after = np.clip(after, 0, len(known) - 1)
    lo, hi = known[before], known[after]
    gap = np.where(hi > lo, hi - lo - 1, len(have))
    span = np.maximum(hi - lo, 1)
    t = np.where(hi > lo, (frames - lo) / span, 0.0)[:, None]
    a, b = data[lo], data[hi]
    # quaternions: same hemisphere before blending
    flip = np.sum(a[..., 4:] * b[..., 4:], -1, keepdims=True) < 0
    b = b.copy()
    b[..., 4:] = np.where(flip, -b[..., 4:], b[..., 4:])
    t = t[..., None]
    blend = a * (1 - t) + b * t
    blend[..., 4:] /= np.linalg.norm(blend[..., 4:], axis=-1, keepdims=True)
    fill = gap <= FILL_GAP
    data[frames[fill]] = blend[fill]
    near = np.where(frames - lo <= hi - frames, lo, hi)
    data[frames[~fill]] = data[near[~fill]]
    hold[frames[~fill]] = True
    return hold


def _key_frames(values, tolerance):
    """Frames to key so straight lines between them stay within `tolerance` of every value (Ramer-Douglas-Peucker
    over all the channels of a group at once). values: (groups, frames, channels), tolerance: (groups,); returns a
    (groups, frames) mask. Splits every open segment of every group together: a Python loop per segment took
    seconds on minutes of frames."""
    count, n, channels = values.shape
    flat = values.reshape(-1, channels)
    keep = np.zeros(count * n, bool)
    keep[::n] = keep[n - 1::n] = True
    # segments as (first, last) rows of flat
    a = np.arange(count, dtype=np.int64) * n
    b = a + n - 1
    tol = tolerance.astype(values.dtype)
    while True:
        open_ = b - a >= 2
        a, b, tol = a[open_], b[open_], tol[open_]
        if not len(a):
            return keep.reshape(count, n)
        inner = b - a - 1
        seg = np.repeat(np.arange(len(a)), inner)
        starts = np.cumsum(inner) - inner
        rows = np.arange(len(seg)) - (starts - a - 1)[seg]
        t = ((rows - a[seg]) / (b - a)[seg]).astype(values.dtype)[:, None]
        err = (flat[b] - flat[a])[seg]
        err *= t
        err += flat[a][seg]
        err -= flat[rows]
        err = np.abs(err, out=err).max(1)
        worst = np.maximum.reduceat(err, starts)
        split = worst > tol
        # the first row of each segment at its worst error
        hit = np.nonzero(err == worst[seg])[0][::-1]
        mid = np.empty(len(a), np.int64)
        mid[seg[hit]] = rows[hit]
        a, b, mid, tol = a[split], b[split], mid[split], tol[split]
        keep[mid] = True
        a, b, tol = np.concatenate([a, mid]), np.concatenate([mid, b]), np.concatenate([tol, tol])


def solver_bones(arm, names):
    """The rig's bones the bake keys: game bones that aren't rebuilt by a constraint (twist, cloth follow)."""
    index = {n: i for i, n in enumerate(names)}
    pbs = arm.pose.bones
    return [b.name for b in arm.data.bones if b.name in index and b.use_deform
            and 'Twist' not in pbs[b.name].constraints and 'Cloth Follow' not in pbs[b.name].constraints]


def _pose_source(arm, name, solved):
    """The solved bone whose pose a bone has: itself, or the one its last constraint copies whole (the weapon hold's
    helper copies root_motion while weapon_hold is off). None: it stays at rest."""
    if name in solved:
        return name
    cons = arm.pose.bones[name].constraints
    last = cons[-1] if len(cons) else None
    if (last is not None and last.type == 'COPY_TRANSFORMS' and last.target == arm and last.subtarget in solved
            and last.mix_mode == 'REPLACE' and last.target_space == last.owner_space == 'WORLD'):
        return last.subtarget
    return None


class _BakePlan:
    """What a bake needs from the rig, read on the main thread so the solve can run on another one."""

    def __init__(self, arm, names, inv_binds):
        bones = arm.data.bones
        self.solved = solved = solver_bones(arm, names)
        index = {n: i for i, n in enumerate(names)}
        at = {n: j for j, n in enumerate(solved)}
        # inverse of the puppet's local (Rest^-1 * K * Bind) per bone, and of the armature's game-world matrix
        self.to_pose = np.array([np.array((bones[n].matrix_local.inverted() @ gamerender.BLENDER_FROM_GAME @
                                           gamerender._transform_matrix(inv_binds[index[n]]).inverted()).inverted())
                                 for n in solved])
        self.from_world = np.array((gamerender.GAME_FROM_BLENDER @ arm.matrix_world).inverted())
        self.offset = np.empty((len(solved), 4, 4))
        self.rest_inv = np.empty((len(solved), 4, 4))  # inverse parent pose of bones whose parent stays at rest
        self.source = np.full(len(solved), -1)
        for j, n in enumerate(solved):
            b = bones[n]
            if b.parent is None:
                self.offset[j] = np.linalg.inv(np.array(b.matrix_local))
                self.rest_inv[j] = np.eye(4)
                continue
            self.offset[j] = np.linalg.inv(np.array(b.parent.matrix_local.inverted() @ b.matrix_local))
            parent = _pose_source(arm, b.parent.name, at)
            if parent:
                self.source[j] = at[parent]
            else:
                self.rest_inv[j] = np.linalg.inv(np.array(b.parent.matrix_local))
        self.root = next((j for j, n in enumerate(solved) if bones[n].parent is None), None)
        self.modes = [arm.pose.bones[n].rotation_mode for n in solved]

    def solve(self, data, have):
        """Keyed values per (bone, property) group: [(bone, property, values, key frame indices)]. No bpy: safe
        on a worker thread (numpy lets go of the GIL for the heavy parts)."""
        data = data.copy()
        hidden = _fill_gaps(data, have)
        count, solved = len(have), self.solved
        posed = self.source >= 0
        sources, source_at = np.unique(self.source[posed], return_inverse=True)
        loc = np.empty((count, len(solved), 3))
        scale = np.empty((count, len(solved), 3))
        rot = np.empty((count, len(solved), 4))
        # a few hundred frames at a time: whole clips of 4x4 matrices run to gigabytes
        for lo in range(0, count, BAKE_CHUNK):
            hi = min(lo + BAKE_CHUNK, count)
            pose = self.from_world @ _matrices(data[lo:hi]) @ self.to_pose
            parent_inv = np.broadcast_to(self.rest_inv, pose.shape).copy()
            parent_inv[:, posed] = np.linalg.inv(pose[:, sources])[:, source_at]
            basis = self.offset @ parent_inv @ pose
            loc[lo:hi] = basis[..., :3, 3]
            scale[lo:hi] = np.linalg.norm(basis[..., :3, :3], axis=-2)
            rot[lo:hi] = _quaternions(basis[..., :3, :3] / scale[lo:hi, :, None, :])
        # each bone's quaternion stays in one hemisphere over time
        flips = np.sum(rot[1:] * rot[:-1], -1) < 0
        sign = np.concatenate([np.ones((1, rot.shape[1])), np.where(np.cumsum(flips, 0) % 2, -1.0, 1.0)])
        rot *= sign[..., None]
        if self.root is not None and hidden.any():
            # not drawn (dead): the whole rig folds away, and a puppet of it sends scale 0 (hidden in the game too)
            scale[hidden, self.root] = 0.0
        groups = []
        for j, (n, mode) in enumerate(zip(solved, self.modes)):
            if mode == 'QUATERNION':
                rotation = ('rotation_quaternion', rot[:, j], ROT_TOLERANCE)
            else:
                euler = _eulers(rot[:, j], mode)
                rotation = ('rotation_euler', np.unwrap(euler, axis=0), ROT_TOLERANCE * 2)
            groups += [(n, 'location', loc[:, j], LOC_TOLERANCE), (n, *rotation),
                       (n, 'scale', scale[:, j], SCALE_TOLERANCE)]
        keyed = np.empty((len(groups), count), bool)
        for lo in range(0, len(groups), KEY_BATCH):
            batch = groups[lo:lo + KEY_BATCH]
            values = np.zeros((len(batch), count, 4))
            for k, (_n, _prop, v, _tol) in enumerate(batch):
                values[k, :, :v.shape[1]] = v
            keyed[lo:lo + KEY_BATCH] = _key_frames(values, np.array([g[3] for g in batch]))
        if hidden.any():
            # folding away is a jump, not a slide
            edges = np.nonzero(np.diff(hidden.astype(np.int8)))[0]
            jumps = np.clip(np.concatenate([edges, edges + 1]), 0, count - 1)
            for k, group in enumerate(groups):
                if group[1] == 'scale':
                    keyed[k, jumps] = True
        return [(n, prop, values, np.nonzero(keyed[k])[0]) for k, (n, prop, values, _t) in enumerate(groups)]


def _eulers(quats, mode):
    from mathutils import Quaternion
    return np.array([Quaternion(q).to_euler(mode) for q in quats])


def write_action(arm, groups, first, name):
    """A layered action with LINEAR keys from solved groups."""
    action = bpy.data.actions.new(name)
    slot = action.slots.new('OBJECT', arm.name)
    strip = action.layers.new('Replay').strips.new(type='KEYFRAME')
    bag = strip.channelbag(slot, ensure=True)
    for n, prop, values, keys in groups:
        frames = keys + float(first)
        for c in range(values.shape[1]):
            curve = bag.fcurves.new(f'pose.bones["{n}"].{prop}', index=c, group_name=n)
            curve.keyframe_points.add(len(keys))
            co = np.empty(2 * len(keys))
            co[0::2] = frames
            co[1::2] = values[keys, c]
            curve.keyframe_points.foreach_set('co', co)
            curve.keyframe_points.foreach_set('interpolation', [1] * len(keys))  # LINEAR
            curve.update()
    return action


def bake(arm, names, inv_binds, data, have, first, name):
    """Key the rig so it holds the recorded game poses. data: (frames, bones, 8) world-space game bones in
    solver_bones order. Returns the action."""
    return write_action(arm, _BakePlan(arm, names, inv_binds).solve(data, have), first, name)


def _rig_for(scene, player, path):
    """The scene's rig baked from this replay's hero, or a fresh copy of the hero's built rig."""
    for ob in scene.objects:
        if (ob.type == 'ARMATURE' and ob.get('dlr_replay_entity') == player.entity
                and ob.get('dlr_replay_path') == path):
            return ob
    from . import load_rig, register_rig_ui
    rig = rig_path(player.slug)
    if not os.path.exists(rig):
        raise FileNotFoundError(f'{player.hero} has no rig yet: build it in the Deadlock Rigs panel first')
    collections = load_rig(rig, player.slug)
    arm = None
    for c in collections:
        c.name = f'{player.hero} ({player.player})'
        scene.collection.children.link(c)
        arm = arm or next((o for o in c.all_objects if o.type == 'ARMATURE' and 'dlrig' in o), None)
    register_rig_ui()
    if arm is None:
        raise ValueError(f'the {player.hero} rig has no armature')
    arm['dlr_replay_entity'] = player.entity
    arm['dlr_replay_path'] = path
    return arm


def _clip_mode(arm):
    """What a game clip on the rig wants: FK limbs, nothing held by the weapon pose."""
    for p in [k for k in arm.keys() if k.startswith('ik_') and isinstance(arm[k], float)]:
        arm[p] = 0.0
    for p in arm.get('clip_off', ['weapon_hold']):
        if p in arm:
            arm[p] = 0.0


_SKELETONS = {}  # game model -> (bone names, inverse binds)


class CropJob:
    """Crop: record the ticked heroes from In to Out (crop_range) while the game runs through it, then bake them
    onto their rigs. start(), then step() until it returns False, then finish()."""

    def __init__(self, scene):
        self.scene = scene
        self.lk = gamerender._link
        self.rate = fps(scene)
        self.first, self.last = crop_range(scene)
        self.rigs = {}
        self.recorder = None
        self.started = 0.0
        self.error = ''
        self.slow = False

    def start(self):
        lk, scene = self.lk, self.scene
        wanted = [p for p in scene.dlr_replay_players if p.bake]
        if not wanted:
            raise ValueError('Tick at least one hero')
        if (self.last - self.first + 1) / self.rate > CROP_MAX_SECONDS:
            raise ValueError(f'Set In and Out first: Crop takes at most {CROP_MAX_SECONDS // 60} minutes at a time')
        for player in wanted:
            if not player.slug:
                raise ValueError(f'{player.hero} has no rig in this add-on')
        arms = {player.entity: _rig_for(scene, player, lk.replay.path) for player in wanted}
        # a rig posing its pawn would be recorded instead of the replay
        for arm in arms.values():
            puppet = lk.puppets.get(arm.name)
            if puppet:
                lk.remove_puppet(puppet)
            lk.declined.add(arm.name)
        self.rigs = {e: (arm, None, None, None) for e, arm in arms.items()}
        lk.replay_playing = False
        if not lk.replay_seek(lk.replay.game_time(self.first - 1, self.rate)):
            raise OSError('the game did not get to the first frame')
        bones = {}
        for player in wanted:
            arm = arms[player.entity]
            names, inv_binds = self._skeleton(player)
            index = {n: i for i, n in enumerate(names)}
            bones[player.entity] = np.array([index[n] for n in solver_bones(arm, names)], np.int64)
            self.rigs[player.entity] = (arm, names, inv_binds, player)
        self.slow = self._game_slow()
        _on, mapped, claimed = lk.poses.record(True, game_path(ring_path()))
        if not mapped:
            raise OSError('the bridge could not open its pose file')
        self.recorder = Recorder(lk, bones, self.first, self.last, self.rate)
        self.recorder.start_claim = claimed
        self.recorder.start()
        # paused until now, the clock is still exactly on the frame before: the run's steps stay on the frames
        lk.demo_hold(False)
        lk.time_step += 1
        lk.poses.time(True, lk.time_step, 1.0 / self.rate, target=lk.replay.game_time(self.first, self.rate),
                      run=True)
        self.started = time.time()

    def _game_slow(self):
        """True when the game draws far fewer frames than a frozen clock allows: its window is minimised (~10 a
        second), which makes the recording several times slower."""
        bridge = self.lk.bridge
        if bridge is None:
            return False
        try:
            first = bridge.status()['views']
            time.sleep(0.5)
            return bridge.status()['views'] - first < SLOW_VIEWS * 0.5
        except OSError:
            return False

    def _skeleton(self, player):
        """The hero model's bone names and inverse binds, from the game (kept per model: the bridge only has them
        while the pawn is drawn)."""
        slot = self.lk._free_slot()
        if slot is None:
            raise ValueError(f'all {gamerender.POSE_SLOTS} pose slots are in use')
        bound = self.lk.poses.pose(slot, '', entity=player.entity, active=False)
        if bound is None:
            raise ValueError(f'the replay has no entity {player.entity} ({player.hero})')
        if bound['model'] in _SKELETONS:
            return _SKELETONS[bound['model']]
        try:
            names, _parents, inv_binds = self.lk.poses.skeleton(slot)
        except ConnectionError:
            raise ValueError(f'{player.hero} isn\'t in the game at frame {self.first} (dead?): start the range '
                             'where they are alive') from None
        _SKELETONS[bound['model']] = names, inv_binds
        return names, inv_binds

    @property
    def done(self):
        rec = self.recorder
        return 0.0 if rec is None else min(1.0, max(0.0, (rec.reached - self.first) / max(1, self.last - self.first)))

    def step(self):
        """Keeps the run going; False once every frame went by (or it failed: see error)."""
        rec, lk = self.recorder, self.lk
        if not lk.running:
            self.error = 'Lost the game'
            return False
        lk.poses.time(True, lk.time_step, 1.0 / self.rate, run=True)  # the bridge stops runs it stops hearing about
        if rec.error:
            self.error = f'Recording: {rec.error}'
            return False
        if time.time() - self.started > 30 and rec.reached < self.first:
            self.error = 'No poses came from the game'
            return False
        return rec.reached < self.last + 1

    def stop(self):
        lk, rec = self.lk, self.recorder
        if rec:
            rec.stop = True
        if lk.poses:
            try:
                lk.poses.time(True, lk.time_step)
                lk.poses.record(False, '')
            except OSError:
                pass
            lk.demo_hold(True)
        if rec:
            rec.join(2.0)

    def cancel(self):
        self.stop()
        for arm, *_ in self.rigs.values():
            self.lk.declined.discard(arm.name)

    def finish(self):
        """Bake the recording; returns a report line."""
        recorded = time.time() - self.started
        self.stop()
        rec = self.recorder
        start = time.time()
        notes = []
        jobs = []
        for entity, (arm, names, inv_binds, player) in self.rigs.items():
            self.lk.declined.discard(arm.name)
            have = np.isfinite(rec.dist[entity])
            if not have.any():
                notes.append(f'{player.hero}: no poses')
                continue
            jobs.append((arm, player, have, _BakePlan(arm, names, inv_binds), rec.data[entity]))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1, min(len(jobs), os.cpu_count() or 1))) as pool:
            solved = list(pool.map(lambda job: job[3].solve(job[4], job[2]), jobs))
        for (arm, player, have, *_plan), groups in zip(jobs, solved):
            old = arm.animation_data.action if arm.animation_data else None
            action = write_action(arm, groups, self.first, f'{player.hero} replay {self.first}-{self.last}')
            action['dlr_replay'] = 1
            _clip_mode(arm)
            arm.animation_data_create()
            arm.animation_data.action = action
            arm.animation_data.action_slot = action.slots[0]
            if old is not None and old.get('dlr_replay') and old.users == 0:
                bpy.data.actions.remove(old)
            missing = int((~have).sum())
            if missing:
                notes.append(f'{player.hero}: {missing} frames not drawn')
        self.scene.frame_set(self.scene.frame_current)
        line = f'Cropped {len(self.rigs)} heroes: recorded in {recorded:.0f} s, baked in {time.time() - start:.0f} s'
        if rec.lost:
            line += f', {rec.lost} poses dropped'
        if self.slow:
            notes.append(SLOW_NOTE)
        return '; '.join([line] + notes)


class DLR_OT_replay_crop(bpy.types.Operator):
    bl_idname = 'dlr.replay_crop'
    bl_label = 'Crop to Rigs'
    bl_description = ('Bake the ticked heroes onto their rigs from In to Out: the game runs through '
                      'those frames (about 4x real time) while their exact poses are recorded. Crop again to redo')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return lk is not None and lk.replay is not None and lk.running and not _loading

    def invoke(self, context, event):
        self.job = CropJob(context.scene)
        try:
            self.job.start()
        except (OSError, ValueError) as error:
            self.job.cancel()
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _end(self, context):
        context.window_manager.event_timer_remove(self.timer)
        context.workspace.status_text_set(None)

    def modal(self, context, event):
        if event.type == 'ESC':
            self._end(context)
            self.job.cancel()
            self.report({'WARNING'}, 'Crop cancelled')
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        if self.job.step():
            note = f'; {SLOW_NOTE}' if self.job.slow else ''
            context.workspace.status_text_set(f'Recording the replay: {self.job.done * 100:.0f}% (Esc cancels){note}')
            return {'RUNNING_MODAL'}
        self._end(context)
        if self.job.error:
            self.job.cancel()
            self.report({'ERROR'}, self.job.error)
            return {'CANCELLED'}
        self.report({'INFO'}, self.job.finish())
        return {'FINISHED'}


class DLR_PG_replay_player(bpy.types.PropertyGroup):
    entity: bpy.props.IntProperty()
    player: bpy.props.StringProperty()
    hero: bpy.props.StringProperty()
    slug: bpy.props.StringProperty()
    team: bpy.props.IntProperty()
    rigged: bpy.props.BoolProperty()  # its rig is built
    bake: bpy.props.BoolProperty(name='Crop', description='Bake this hero onto a rig with Crop (its rig must be built)')
    hide: bpy.props.BoolProperty(name='Hide', update=lambda self, context: _redraw_game(),
                                 description='Hide this hero in the game (shots and renders)')


class DLR_PT_game_replay(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Replay'
    bl_parent_id = 'DLR_PT_game'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        col = self.layout.column()
        scene = context.scene
        lk = gamerender._link
        path = bpy.path.abspath(scene.dlr_replay_path)
        row = uitext.label(context, col, os.path.basename(path) if path else 'Choose a replay', icon='FILE_MOVIE',
                           buttons=1)
        row.operator(DLR_OT_replay_browse.bl_idname, text='', icon='FILEBROWSER')
        if _loading:
            uitext.label(context, col, f'Loading the replay ({time.time() - _loading["since"]:.0f} s)', icon='TIME')
            return
        if _load_error[0]:
            uitext.label(context, col, _load_error[0], icon='ERROR')
        if not (lk and lk.running):
            uitext.label(context, col, 'Connect to the game to play a replay', icon='INFO')
            return
        col.operator(DLR_OT_replay_play.bl_idname, icon='PLAY')
        if lk.replay is None:
            return
        replay = lk.replay
        tick = replay.tick(scene.frame_current, fps(scene))
        seconds = tick / TICK_RATE
        uitext.label(context, col, f'{os.path.basename(replay.path)}: frame {scene.frame_current} is '
                                   f'{int(seconds // 60)}:{int(seconds % 60):02d} (tick {tick:.0f})')
        col.prop(scene, 'dlr_replay_live')
        if _seek['busy']:
            uitext.label(context, col, 'Seeking', icon='TIME')
        box = col.box()
        for p in scene.dlr_replay_players:
            row = box.row(align=True)
            tick = row.row(align=True)
            tick.enabled = p.rigged
            tick.prop(p, 'bake', text='')
            name = f'{p.hero} ({p.player})'
            if uitext.fits(context, name, boxed=1, buttons=2):
                left = row.row(align=True)
                left.alignment = 'LEFT'
                go = left.operator(DLR_OT_replay_focus.bl_idname, text=name, emboss=False)
            else:
                uitext.label(context, row, name, boxed=1, buttons=3)
                go = row.operator(DLR_OT_replay_focus.bl_idname, text='', icon='ZOOM_SELECTED', emboss=False)
            go.entity = p.entity
            right = row.row(align=True)
            right.alignment = 'RIGHT'
            right.prop(p, 'hide', text='', icon='HIDE_ON' if p.hide else 'HIDE_OFF', emboss=False)
        if not any(p.rigged for p in scene.dlr_replay_players):
            uitext.label(context, col, 'Build a rig for one of these heroes to Crop', icon='INFO')
        row = uitext.buttons(context, col, 'Set In', 'Set Out', align=True)
        row.operator(DLR_OT_replay_mark.bl_idname, text='Set In', icon='TRIA_RIGHT_BAR').out = False
        row.operator(DLR_OT_replay_mark.bl_idname, text='Set Out', icon='TRIA_LEFT_BAR').out = True
        col.operator(DLR_OT_replay_crop.bl_idname, icon='ARMATURE_DATA')
        first, last = crop_range(scene)
        length = (last - first + 1) / fps(scene)
        uitext.label(context, col, f'Crop bakes frames {first} to {last} ({int(length // 60)}:{int(length % 60):02d})')
        if length > CROP_MAX_SECONDS:
            uitext.label(context, col, 'Set In and Out for the part to Crop', icon='INFO')
        col.operator(DLR_OT_replay_markers.bl_idname, icon='MARKER_HLT')


CLASSES = (DLR_PG_replay_player, DLR_OT_replay_play, DLR_OT_replay_browse, DLR_OT_replay_mark, DLR_OT_replay_focus,
           DLR_OT_replay_markers, DLR_OT_replay_crop, DLR_PT_game_replay)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.dlr_replay_path = bpy.props.StringProperty(
        name='Replay', description='A Deadlock replay (.dem), e.g. from the game\'s citadel/replays folder')
    bpy.types.Scene.dlr_replay_live = bpy.props.BoolProperty(
        name='Timeline Moves the Replay', default=True,
        description='Changing the frame shows that moment of the replay in the game')
    bpy.types.Scene.dlr_replay_players = bpy.props.CollectionProperty(type=DLR_PG_replay_player)
    bpy.app.handlers.frame_change_post.append(_frame_changed)
    bpy.app.handlers.animation_playback_pre.append(_playback_started)
    bpy.app.handlers.animation_playback_post.append(_playback_stopped)


def unregister():
    for handlers, handler in ((bpy.app.handlers.frame_change_post, _frame_changed),
                              (bpy.app.handlers.animation_playback_pre, _playback_started),
                              (bpy.app.handlers.animation_playback_post, _playback_stopped)):
        if handler in handlers:
            handlers.remove(handler)
    if bpy.app.timers.is_registered(_load_poll):
        bpy.app.timers.unregister(_load_poll)
    del bpy.types.Scene.dlr_replay_players
    del bpy.types.Scene.dlr_replay_live
    del bpy.types.Scene.dlr_replay_path
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
