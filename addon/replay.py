"""Replays: a Deadlock demo (.dem) playing in the connected game with Blender's timeline as its clock.

Frame f of the timeline shows demo tick f * 64 / fps. The game draws entities INTERP_TICKS behind its clock, so the
game time (client curtime) that shows tick T is (T + server_start_tick + INTERP_TICKS) / 64."""
import json
import math
import os
import subprocess
import sys
import threading
import time
import zlib

import bpy

from . import gamepanels, gamerender, livecast, matches, uitext

TICK_RATE = 64
INTERP_TICKS = 2
SEEK_MIN_TICK = 64
LOAD_TIMEOUT = 180.0
# while the timeline plays, the demo runs on its own clock; it is put back on the timeline's frame when they drift
# this far apart (game seconds)
PLAY_DRIFT = 0.5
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


def game_path(path):
    """A path as the game sees it (Proton maps / to Z:)."""
    path = os.path.abspath(path)
    return path if sys.platform == 'win32' else 'Z:' + path.replace('/', '\\')


class Replay:
    """The demo the connected game plays, and how timeline frames map onto it."""

    seek_slack = 0.0  # seconds a demo_gototick may land before its tick on top of REPLAY_STEP_MAX
    overshoot = 0.0  # seconds a seek may end past its time and still count as there
    settle_views = 0  # game frames after a seek before the entities show its time

    def __init__(self, path, info):
        self.path = path
        self.info = info
        self.start_tick = info['server_start_tick']
        self.name = os.path.basename(path)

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


class LiveReplay(Replay):
    """A live match the game plays from the relay (livecast.Relay). Broadcast ticks are the match's own (no start
    offset), so frame f is f / fps seconds into the match; the range grows as the relay downloads."""

    def __init__(self, relay, match_id):
        self.path = None  # no demo file: Mark Events can't read one
        self.relay = relay
        self.match_id = match_id
        self.start_tick = 0
        self.name = f'Live match {match_id}'
        # A broadcast's gototick lands on a keyframe (fragment start): the one before the tick going forward, the
        # one after it going back. seek_tick asks a fragment earlier, so it lands up to 2 fragments before.
        self.seek_slack = 2 * relay.fragment_ticks / TICK_RATE
        # stepping the clock in a broadcast can end on the next tick (curtime snaps to it); trying again lands the
        # same way
        self.overshoot = 1.5 / TICK_RATE
        self.settle_views = 3

    def seek_tick(self, target):
        return max(SEEK_MIN_TICK, int(target * TICK_RATE) - 40 - self.relay.fragment_ticks)

    def ticks(self, playing=False):
        """(first, last) tick a seek may go to, or None. Back: the second cached fragment (a gototick into the first
        lands at the start of the second). Ahead: the game's live edge, LIVE_BACK fragments behind the relay's
        newest. playing: up to the newest, as the game plays on into what the relay fetches meanwhile (a playing
        timeline that reaches the end loops back to the start). Never past the relay's end_tick: the game leaves
        the broadcast there."""
        found = self.relay.tick_range()
        if found is None:
            return None
        first, last = found
        first += self.relay.fragment_ticks
        if self.relay.state not in ('ended', 'stopped') and not playing:
            last -= livecast.LIVE_BACK * self.relay.fragment_ticks
        end = self.relay.end_tick()
        if end is not None:
            last = min(last, end)
        return first, max(first, last)

    def frames(self, fps, playing=False):
        found = self.ticks(playing)
        if found is None:
            return None
        lo = math.ceil(self.frame(self.clamp(found[0] / TICK_RATE), fps))
        return lo, max(lo, int(self.frame((found[1] - TICK_RATE) / TICK_RATE, fps)))

    def clamp(self, target):
        found = self.ticks()
        if found is None:
            return target
        lo = (found[0] + SEEK_MIN_TICK + 40) / TICK_RATE
        hi = max(lo, (found[1] - TICK_RATE) / TICK_RATE)
        return min(max(target, lo), hi)


def fps(scene):
    return scene.render.fps / scene.render.fps_base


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


# Seeking for the viewport runs on its own thread, newest frame wins: a gototick takes seconds.
_seek = {'want': None, 'thread': None, 'busy': False}
_seek_lock = threading.Lock()


def request_seek(frame, rate, play=False):
    """Show the frame in the game. play: then let the demo run on in real time (the timeline is playing)."""
    with _seek_lock:
        if _seek['busy'] and _seek.get('asked') == (frame, rate, play):
            return  # the same frame twice is no scrubbing
        _seek['asked'] = (frame, rate, play)
        _seek['want'] = (frame, rate, play)
        _seek['busy'] = True
        if _seek['thread'] is None or not _seek['thread'].is_alive():
            _seek['thread'] = threading.Thread(target=_seek_loop, daemon=True)
            _seek['thread'].start()


def _seek_loop():
    while True:
        with _seek_lock:
            want = _seek['want']
            _seek['want'] = None
            if want is None:
                _seek['busy'] = False
                return
        lk = gamerender._link
        if lk is None or lk.replay is None or not lk.running or not lk.poses:
            continue
        frame, rate, play = want
        try:
            lk.replay_seek(lk.replay.game_time(frame, rate), exact=False, hold=not play)
            if play and lk.replay_playing:
                lk.poses.time(False, lk.time_step)
        except OSError as error:
            lk.error = f'replay: {error}'
        except AttributeError:
            pass  # disconnected meanwhile


def _live(scene):
    lk = gamerender._link
    if (lk is None or lk.replay is None or not lk.running or not lk.poses or not scene.dlr_replay_live
            or lk.render_frame is not None or lk.capturing or bpy.app.is_job_running('RENDER')):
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
        if isinstance(lk.replay, LiveReplay):
            _live_range(scene, lk.replay, playing=True)
        request_seek(scene.frame_current, fps(scene), play=True)


@bpy.app.handlers.persistent
def _playback_stopped(scene, _depsgraph=None):
    lk = gamerender._link
    if lk is None or not lk.replay_playing:
        return
    lk.replay_playing = False
    if _live(scene) is None:
        return
    rate = fps(scene)
    frame = scene.frame_current
    # Stop where the game is (it runs on its own clock, a little off Blender's): the timeline goes to the game's
    # frame, rounded up so the seek is a short step forward. Seeking Blender's frame instead goes back through the
    # demo's last full packet whenever the game was ahead: a jump back and forth on every pause.
    try:
        lk.demo_hold(True)
        # demo_pause lands a frame or two later
        now, end = -1.0, time.time() + 0.2
        while time.time() < end:
            before, now = now, lk.poses.time(True, lk.time_step)['game_time']
            if now == before:
                break
            time.sleep(0.02)
    except OSError:
        now = -1.0
    if now > 0 and abs(lk.replay.game_time(frame, rate) - now) < PLAY_DRIFT:
        frame = math.ceil(lk.replay.frame(now, rate) - 1e-3)
        if frame != scene.frame_current:
            scene.frame_current = frame
    request_seek(frame, rate)


def _attach(lk, path, info, game_time=None):
    """The game plays the demo: the timeline drives it from now on, from game_time if given."""
    from . import rig_path
    replay = Replay(path, info)
    _hold(lk, replay)
    scene = bpy.context.scene
    rate = fps(scene)
    # the timeline spans the match
    scene.frame_start = 0
    scene.frame_end = max(1, int((info['ticks'] - TICK_RATE) * rate / TICK_RATE))
    models = _pawn_models(lk)
    players = scene.dlr_replay_players
    players.clear()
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
        item.bake = bool(item.slug) and os.path.exists(rig_path(item.slug))
    if game_time is not None:
        scene.frame_current = round(replay.frame(replay.clamp(game_time), rate))
    if not scene.frame_start <= scene.frame_current <= scene.frame_end:
        scene.frame_current = scene.frame_start
    request_seek(scene.frame_current, rate)


def list_players(scene, info):
    """The replay's heroes from the file alone (dlr_demo info), for baking without the game."""
    from . import heroes, rig_path
    from .replaybake import model_slugs
    slugs = model_slugs(heroes())
    names = {h['slug']: h['name'] for h in heroes()}
    players = scene.dlr_replay_players
    players.clear()
    for p in sorted(info['players'], key=lambda p: (p['team'], p['name'] or '')):
        if not p.get('pawn') or not p.get('hero_id'):
            continue
        item = players.add()
        item.entity = p['pawn']
        item.player = p['name'] or ''
        item.team = p['team']
        item.slug = slugs.get(p.get('model'), '')
        item.hero = names.get(item.slug, f'hero {p["hero_id"]}')
        item.bake = bool(item.slug) and os.path.exists(rig_path(item.slug))


def _hold(lk, replay):
    lk.replay = replay
    lk.paused = True
    lk.replay_playing = False
    lk.replay_stale.clear()
    lk.demo_paused = None
    lk.demo_hold(True)
    lk._hold_clock()
    # the link's setup turned photomode on again; roaming keeps the spectator out of a hero's eyes (the bridge places
    # the view, not this position)
    lk.con.send(*gamerender.REPLAY_SETUP, 'spec_setpos 0 0 0')


def _pawn_models(lk):
    try:
        models = {p['entity']: p['model'] for p in lk.poses.pawns()['pawns']}
    except OSError:
        models = {}
    lk.replay_models = set(models.values())
    return models


def _attach_live(lk, watch):
    """The game plays the live match: the timeline drives it from the moment it shows now. A broadcast has no
    player list: the heroes come from the pawns (no names or teams)."""
    replay = LiveReplay(watch.relay, watch.match_id)
    watch.left = lk.con.watch('NETWORK_DISCONNECT_HLTVSTOP')
    try:
        now = lk.poses.time(False, lk.time_step)['game_time']
    except OSError:
        now = -1.0
    _hold(lk, replay)
    scene = bpy.context.scene
    rate = fps(scene)
    _live_range(scene, replay)
    models = _pawn_models(lk)
    players = scene.dlr_replay_players
    players.clear()
    found = [(hero_for_model(model), entity) for entity, model in models.items()]
    for hero, entity in sorted(found, key=lambda f: (f[0]['name'] if f[0] else '', f[1])):
        item = players.add()
        item.entity = entity
        item.slug = hero['slug'] if hero else ''
        item.hero = hero['name'] if hero else models[entity].rsplit('/', 1)[-1]
    frame = math.ceil(replay.frame(replay.clamp(now), rate)) if now > 0 else scene.frame_end
    scene.frame_current = min(max(frame, scene.frame_start), scene.frame_end)
    request_seek(scene.frame_current, rate)


def _live_range(scene, replay, playing=False):
    """The timeline spans what the relay has cached, up to the game's live edge."""
    frames = replay.frames(fps(scene), playing)
    if frames is None:
        return
    if scene.frame_start != frames[0]:
        scene.frame_start = frames[0]
    if scene.frame_end != frames[1]:
        scene.frame_end = frames[1]


_loading = {}
_load_error = ['']


def _match_drawn(state, info, map_name):
    """The game shows the demo's match, not the map it is still leaving."""
    start = info['server_start_tick']
    if state['tickcount'] < start:
        return False
    if len(state['pawns']) >= 2:
        return True
    # a demo with one player: alone in the Hideout is one pawn too, possibly with the same entity index
    expected = {p['pawn'] for p in info['players'] if p.get('pawn') and p.get('hero_id')}
    return (len(expected) == 1 and {p['entity'] for p in state['pawns']} == expected
            and state['tickcount'] <= start + info['ticks'] and map_name != 'dl_hideout')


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
    if not _match_drawn(state, r['info'], lk.loaded_map):
        return 0.5
    path, info, game_time = r['path'], r['info'], r.get('game_time')
    _loading.clear()
    _attach(lk, path, info, game_time)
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
            play_demo(path)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            self.report({'ERROR'}, f'Could not read the replay: {error}')
            return {'CANCELLED'}
        return {'FINISHED'}


def play_demo(path, game_time=None):
    """Load the demo in the connected game; the timeline starts at game_time (the match's clock) if given."""
    info = demo_info(path)
    stop_watching()
    lk = gamerender._link
    lk.replay = None
    lk.remove_spawned()
    lk.con.send('citadel_hud_visible 0', *gamerender.REPLAY_SETUP, f'playdemo "{game_path(path)}"')
    time.sleep(0.5)
    gamerender.replay_loading = True
    gamerender.reconnect_after_load(lk, f'replay {os.path.basename(path)}', setup=())
    _load_error[0] = ''
    _loading.update({'path': path, 'info': info, 'since': time.time(), 'game_time': game_time})
    if not bpy.app.timers.is_registered(_load_poll):
        bpy.app.timers.register(_load_poll, first_interval=2.0)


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


REPLAY_WAIT = 900.0  # seconds Download Full Replay keeps looking for the replay of a live match that ended
LIMIT_WARNING = ('Live watching is rate limited (about 6 matches an hour), and so are downloads while the game is not '
                 'connected (about 3 an hour). Connected, downloads ask the game and have no limit.')
_download = [None]  # the last matches.Download, kept after it ends for its message


def _download_poll():
    """Redraws the progress; once the download ends, points the replay field at the file."""
    gamerender._redraw_properties()
    job = _download[0]
    if job is None:
        return None
    if job.busy:
        return 0.5
    if job.state == 'done':
        scene = bpy.data.scenes.get(job.scene) or bpy.context.scene
        scene.dlr_replay_path = job.path
        if job.play:
            _live_to_demo(scene, job.match_id, job.path)
    return None


def _live_to_demo(scene, match_id, path):
    """The game still shows the ended live match: play its downloaded replay from the same moment instead.
    Returns whether it started loading."""
    lk = gamerender._link
    replay = lk.replay if lk is not None else None
    watch = _watch[0]
    if not isinstance(replay, LiveReplay) and watch is not None and watch.state == 'over':
        replay = watch.replay
    if (not isinstance(replay, LiveReplay) or replay.match_id != match_id or not lk.running or not lk.poses
            or _loading or lk.render_frame is not None or bpy.app.is_job_running('RENDER')):
        return False
    try:
        play_demo(path, replay.game_time(scene.frame_current, fps(scene)))
        if watch is not None and watch.state == 'over':
            watch.state = 'stopped'
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        _load_error[0] = f'Could not play the replay: {error}'
    return True


class DLR_OT_replay_download(bpy.types.Operator):
    bl_idname = 'dlr.replay_download'
    bl_label = 'Download Replay'
    bl_description = ('Download this match\'s replay into the game\'s replay folder. With the game connected it asks '
                      'the game for the replay (no limit); otherwise a public match server, limited to about 3 an '
                      'hour for matches nobody has looked up before')

    live: bpy.props.BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return bpy.app.online_access and not (_download[0] and _download[0].busy)

    @classmethod
    def description(cls, context, properties):
        if properties.live:
            return ('Download the whole match and play it from the moment the game shows now. Valve puts the replay '
                    'up a few minutes after the match ends: this waits for it')
        return cls.bl_description

    def execute(self, context):
        scene = context.scene
        watch = _watch[0]
        if self.live and watch is None:
            return {'CANCELLED'}
        match_id = watch.match_id if self.live else matches.parse_match_id(scene.dlr_match_id)
        if match_id is None:
            self.report({'ERROR'}, 'Type a match ID (the number in the game\'s match history)')
            return {'CANCELLED'}
        game = gamerender.game_dir()
        if not game or not os.path.isdir(os.path.join(game, 'citadel')):
            self.report({'ERROR'}, 'Deadlock was not found: set its folder in the add-on preferences')
            return {'CANCELLED'}
        folder = os.path.join(game, 'citadel', 'replays')
        path = os.path.join(folder, f'{match_id}.dem')
        if os.path.isfile(path):
            scene.dlr_replay_path = path
            _download[0] = None
            if self.live:
                _live_to_demo(scene, match_id, path)
            else:
                self.report({'INFO'}, f'Match {match_id} is downloaded already')
            return {'FINISHED'}
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as error:
            self.report({'ERROR'}, f'Could not make the replay folder: {error}')
            return {'CANCELLED'}
        job = matches.Download(match_id, folder, tool_path(), wait=REPLAY_WAIT if self.live else 0.0,
                               game=_game_lookup())
        job.scene = scene.name
        job.play = self.live
        _download[0] = job.start()
        if not bpy.app.timers.is_registered(_download_poll):
            bpy.app.timers.register(_download_poll, first_interval=0.5)
        return {'FINISHED'}


class DLR_OT_replay_play_recorded(bpy.types.Operator):
    bl_idname = 'dlr.replay_play_recorded'
    bl_label = 'Play Recorded Match'
    bl_description = ('Play what the relay recorded of this live match (from a few minutes before you started '
                      'watching to the end) as a replay, from the moment the game shows now. Unlike the live view it '
                      'has the match\'s last half minute and player names')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return (lk is not None and lk.running and lk.poses is not None and not _loading
                and recorded_relay(_watch[0]) is not None)

    def execute(self, context):
        watch = _watch[0]
        relay = recorded_relay(watch)
        path = relay.folder.rstrip('/\\') + '.dem'
        try:
            relay.write_demo(path)
        except (OSError, ValueError, EOFError, zlib.error) as error:
            self.report({'ERROR'}, f'Could not write the recorded match: {error}')
            return {'CANCELLED'}
        context.scene.dlr_replay_path = path
        if not _live_to_demo(context.scene, watch.match_id, path):
            try:
                play_demo(path)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                self.report({'ERROR'}, f'Could not play the recorded match: {error}')
                return {'CANCELLED'}
        return {'FINISHED'}


def _game_lookup():
    """The connected game's match lookup for a download thread (its own bridge socket), or None."""
    lk = gamerender._link
    if lk is None or not lk.running or lk.poses is None:
        return None
    return gamerender.PoseChannel().match_metadata


def recorded_relay(watch):
    """The watched match's relay once it has stopped downloading with something cached, else None."""
    relay = watch.relay if watch is not None else None
    if relay is None or relay.state not in ('ended', 'stopped') or relay.span() is None:
        return None
    return relay


class DLR_OT_replay_download_cancel(bpy.types.Operator):
    bl_idname = 'dlr.replay_download_cancel'
    bl_label = 'Cancel Download'
    bl_description = 'Stop downloading the replay'

    @classmethod
    def poll(cls, context):
        return _download[0] is not None and _download[0].busy

    def execute(self, context):
        _download[0].cancel = True
        return {'FINISHED'}


class Watch:
    """A live match: looked up and relayed on threads (livecast.Relay), then played in the game by _watch_poll."""

    def __init__(self, match_id, folder):
        self.match_id = match_id
        self.folder = folder  # the relay keeps each broadcast in a folder of its own below this
        self.state = 'looking'  # looking, caching, loading, watching, over, failed, stopped
        self.message = ''
        self.relay = None
        self.left = None  # Event: the game left the broadcast
        self.replay = None  # the LiveReplay the game played until the match was over
        self.since = time.time()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    @property
    def busy(self):
        return self.state in ('looking', 'caching', 'loading')

    def _run(self):
        try:
            url = matches.live_url(self.match_id)
        except matches.MatchError as error:
            self.message, self.state = str(error), 'failed'
            return
        if self.state != 'looking':
            return  # stopped meanwhile
        relay = livecast.Relay(url, os.path.join(self.folder, url.rstrip('/').rsplit('/', 1)[-1]))
        try:
            self.relay = relay.start()
        except OSError as error:
            self.message, self.state = f'Could not start the live relay: {error}', 'failed'
            return
        self.state = 'caching'

    def ready(self):
        """The relay's cache reaches live: the game starts a few fragments behind its newest. Pointed at the relay
        earlier, the game starts minutes behind live (the relay fetches from the oldest fragment the CDN has)."""
        return self.relay is not None and (self.relay.caught_up() or self.relay.state == 'ended')

    def relaying(self):
        """Stop Watching has something to stop."""
        if self.state in ('failed', 'stopped'):
            return False
        return self.state != 'over' or self.relay.state in ('starting', 'live')

    def stop(self):
        if self.state not in ('failed', 'stopped', 'over'):
            self.state = 'stopped'
        if self.relay is not None:
            # joining the download thread can take a fetch's timeout: not on Blender's main thread
            threading.Thread(target=self.relay.stop, daemon=True).start()

    def status(self):
        if self.state == 'failed':
            return self.message
        if self.state == 'looking':
            return f'Looking up live match {self.match_id}'
        if self.state == 'caching':
            span, live = self.relay.span(), self.relay.live
            if span and live is not None and live > span[1]:
                behind = (live - span[1]) * self.relay.fragment_ticks / self.relay.tps
                return f'Match {self.match_id}: catching up with live, {behind:.0f} s to go'
            return f'Match {self.match_id}: {self.relay.status()}'
        if self.state == 'loading':
            return f'Loading live match {self.match_id} ({time.time() - self.since:.0f} s)'
        if self.state == 'over':
            if self.relay.state in ('starting', 'live'):
                return (f'Match {self.match_id}: the game left the broadcast (it does when the match ends). Recording '
                        f'the rest: {self.relay.status()}')
            return (f'Match {self.match_id}: the game left the broadcast (it does when the match ends). Play Recorded '
                    'Match plays the recording from where you were, Download Full Replay the whole match')
        return f'Match {self.match_id}: {self.relay.status()}'


_watch = [None]  # the live match being watched (or the last one, for its message)


def stop_watching():
    if _watch[0] is not None and _watch[0].relaying():
        _watch[0].stop()


def _left_live(lk, watch):
    """The game leaves a broadcast by itself once the match is over (the stream's game state turns to End, about
    half a minute before the relay's last fragment) and loads the Hideout: nothing is left to seek in."""
    watch.replay = lk.replay
    watch.state = 'over'
    lk.replay = None
    lk.replay_playing = False
    # The game opens its post-match scoreboard over the Hideout, and the bridge frames would show it.
    gamerender.reconnect_after_load(lk, 'the Hideout', setup=(), then=('gameui_hide',))


def _watch_poll():
    """Points the game at the relay once it has enough cached, waits for the match to draw, then redraws the panel
    for the relay's progress."""
    gamerender._redraw_properties()
    w = _watch[0]
    if w is None or w.state in ('failed', 'stopped'):
        return None
    if w.state == 'over':
        return 2.0 if w.relaying() else None  # the relay's progress
    if w.relay is not None and w.relay.state == 'failed':
        w.message, w.state = w.relay.message, 'failed'
        gamerender.replay_loading = False
        return None
    lk = gamerender._link
    if w.state == 'caching' and w.ready():
        if lk is None or not lk.running or not lk.poses:
            w.message, w.state = 'Connect to the game to watch a live match', 'failed'
            w.stop()
            return None
        lk.replay = None
        lk.remove_spawned()
        lk.con.send('citadel_hud_visible 0', *gamerender.REPLAY_SETUP, f'playcast "{w.relay.url}"')
        time.sleep(0.5)
        gamerender.replay_loading = True
        gamerender.reconnect_after_load(lk, f'live match {w.match_id}', setup=())
        w.state, w.since = 'loading', time.time()
    elif w.state == 'loading':
        if time.time() - w.since > LOAD_TIMEOUT:
            w.message, w.state = 'The live match did not load in time', 'failed'
            gamerender.replay_loading = False
            return None
        try:
            loaded = lk is not None and lk.running and lk.poses and len(lk.poses.pawns()['pawns']) >= 2
        except OSError:
            loaded = False
        if loaded:
            w.state = 'watching'
            gamerender.replay_loading = False
            _attach_live(lk, w)
    elif w.state == 'watching' and lk is not None and isinstance(lk.replay, LiveReplay) and lk.replay.relay is w.relay:
        if w.left is not None and w.left.is_set():
            _left_live(lk, w)
            return 2.0
        _live_range(bpy.context.scene, lk.replay, lk.replay_playing)
    return 0.5 if w.busy else 2.0


class DLR_OT_replay_watch_live(bpy.types.Operator):
    bl_idname = 'dlr.replay_watch_live'
    bl_label = 'Watch Live'
    bl_description = ('Watch this match live in the connected game. Everything from a few minutes before is kept on '
                      'disk (about 10 MB a minute) in the replay folder\'s live folder, so you can go back. Limited to '
                      'about 6 an hour for matches that aren\'t in the list of popular live matches')

    @classmethod
    def poll(cls, context):
        lk = gamerender._link
        return (bpy.app.online_access and lk is not None and lk.running and lk.poses is not None and not _loading
                and not (_watch[0] and _watch[0].busy))

    def execute(self, context):
        match_id = matches.parse_match_id(context.scene.dlr_match_id)
        if match_id is None:
            self.report({'ERROR'}, 'Type a match ID (the number in the game\'s match history)')
            return {'CANCELLED'}
        game = gamerender.game_dir()
        if not game or not os.path.isdir(os.path.join(game, 'citadel')):
            self.report({'ERROR'}, 'Deadlock was not found: set its folder in the add-on preferences')
            return {'CANCELLED'}
        stop_watching()
        _watch[0] = Watch(match_id, os.path.join(game, 'citadel', 'replays', 'live')).start()
        if not bpy.app.timers.is_registered(_watch_poll):
            bpy.app.timers.register(_watch_poll, first_interval=0.5)
        return {'FINISHED'}


class DLR_OT_replay_watch_stop(bpy.types.Operator):
    bl_idname = 'dlr.replay_watch_stop'
    bl_label = 'Stop Watching'
    bl_description = 'Stop downloading the live match. The game stops where the download ended'

    @classmethod
    def poll(cls, context):
        return _watch[0] is not None and _watch[0].relaying()

    def execute(self, context):
        if _watch[0].state == 'loading':
            gamerender.replay_loading = False
        _watch[0].stop()
        lk = gamerender._link
        if lk is not None and isinstance(lk.replay, LiveReplay):
            lk.replay = None  # nothing past the cached end to seek to, and the game may stall there
        gamerender._redraw_properties()
        return {'FINISHED'}


def draw_download(context, col):
    scene = context.scene
    job = _download[0]
    watch = _watch[0]
    row = col.row(align=True)
    row.prop(scene, 'dlr_match_id', text='Match')
    if job is not None and job.busy:
        row.operator(DLR_OT_replay_download_cancel.bl_idname, text='', icon='CANCEL')
    else:
        row.operator(DLR_OT_replay_download.bl_idname, text='', icon='IMPORT')
    row.operator(DLR_OT_replay_watch_live.bl_idname, text='', icon='PLAY')
    row.operator(DLR_OT_replay_limits.bl_idname, text='', icon='QUESTION')
    if job is not None and job.busy:
        uitext.label(context, col, job.status(), icon='TIME')
    elif job is not None and job.state == 'failed':
        uitext.label(context, col, job.message, icon='ERROR')
    if watch is not None:
        icon = {'failed': 'ERROR', 'watching': 'REC', 'stopped': 'PAUSE', 'over': 'INFO'}.get(watch.state, 'TIME')
        live = watch.relaying()
        row = uitext.label(context, col, watch.status(), icon=icon, buttons=1 if live else 0)
        if live:
            row.operator(DLR_OT_replay_watch_stop.bl_idname, text='', icon='CANCEL')
        if recorded_relay(watch) is not None:
            col.operator(DLR_OT_replay_play_recorded.bl_idname, icon='PLAY')
        if ((watch.state == 'over' or watch.state == 'watching' and watch.relay.state == 'ended')
                and not (job is not None and job.busy and job.match_id == watch.match_id)):
            col.operator(DLR_OT_replay_download.bl_idname, text='Download Full Replay', icon='IMPORT').live = True
    if not bpy.app.online_access:
        uitext.label(context, col, 'Downloads need Allow Online Access (Preferences > System)', icon='INFO')


class DLR_OT_replay_limits(bpy.types.Operator):
    bl_idname = 'dlr.replay_limits'
    bl_label = 'Download Limits'
    bl_description = LIMIT_WARNING

    def execute(self, context):
        self.report({'INFO'}, LIMIT_WARNING)
        return {'FINISHED'}


class DLR_OT_replay_focus(bpy.types.Operator):
    bl_idname = 'dlr.replay_focus'
    bl_label = 'Go to Hero'
    bl_description = ('Move the view to this hero (the camera when you look through it): where the game shows '
                      'them, else their baked rig, else where the replay file has them at this frame')
    bl_options = {'REGISTER', 'UNDO'}

    entity: bpy.props.IntProperty()

    def _where(self, context):
        """The hero's feet in Blender, or an error text."""
        from mathutils import Vector
        lk = gamerender._link
        if lk is not None and lk.replay is not None and lk.poses is not None:
            try:
                pawn = next((p for p in lk.poses.pawns()['pawns'] if p['entity'] == self.entity), None)
            except OSError as error:
                return f'The game did not answer: {error}'
            if pawn is None:
                return 'That hero is not in the game right now'
            return gamerender.BLENDER_FROM_GAME @ Vector(pawn['origin'])
        scene = context.scene
        path = bpy.path.abspath(scene.dlr_replay_path)
        for ob in scene.objects:
            if ob.type != 'ARMATURE' or ob.get('dlr_replay_entity') != self.entity:
                continue
            if not any(c.get('dlr_replay_bake') == path for c in bpy.data.collections if ob.name in c.all_objects):
                continue
            pelvis = ob.pose.bones.get('pelvis')
            if pelvis is not None and pelvis.scale.length > 1e-3:
                return ob.matrix_world @ pelvis.head - Vector((0.0, 0.0, FOCUS_HEIGHT))
        if not os.path.isfile(path):
            return 'Pick a replay file (.dem) first'
        from .replaybake import extract
        tick = max(SEEK_MIN_TICK, round(scene.frame_current * TICK_RATE / fps(scene)))
        try:
            _head, records = extract(path, tick, tick, [self.entity], [], 0)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            return f'Could not read the replay: {error}'
        if not records:
            return 'That hero is not in the match at this frame'
        return gamerender.BLENDER_FROM_GAME @ Vector(records[-1].origin)

    def execute(self, context):
        from mathutils import Vector
        where = self._where(context)
        if isinstance(where, str):
            self.report({'WARNING'}, where)
            return {'CANCELLED'}
        target = where + Vector((0.0, 0.0, FOCUS_HEIGHT))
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
        return {'FINISHED'}


MARKS_KEY = 'dlr_replay_marks'  # markers cannot hold custom properties: the scene keeps the names it put there
def demo_events(path):
    """Hero kills ({tick, kind 'kill', victim, attacker, assisters}) and ability / item casts ({tick, kind 'cast',
    caster, ability}), entities by index, in demo ticks."""
    return json.loads(_run('events', path))


def _events_path(context):
    """The replay playing in the game, else the chosen file once its heroes are listed."""
    lk = gamerender._link
    if lk is not None and lk.replay is not None:
        return lk.replay.path
    path = bpy.path.abspath(context.scene.dlr_replay_path)
    return path if context.scene.dlr_replay_players and os.path.isfile(path) else None


class DLR_OT_replay_markers(bpy.types.Operator):
    bl_idname = 'dlr.replay_markers'
    bl_label = 'Mark Events'
    bl_description = 'Put timeline markers where heroes die (and who killed them)'

    @classmethod
    def poll(cls, context):
        return _events_path(context) is not None

    def execute(self, context):
        scene = context.scene
        try:
            events = demo_events(_events_path(context))
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            self.report({'ERROR'}, f'Could not read the replay: {error}')
            return {'CANCELLED'}
        heroes = {p.entity: p.hero for p in scene.dlr_replay_players}
        rate = fps(scene)
        old = set(scene.get(MARKS_KEY, ()))
        for m in [m for m in scene.timeline_markers if m.name in old]:
            scene.timeline_markers.remove(m)
        names = set()
        for event in events:
            if event['kind'] != 'kill' or event['victim'] not in heroes:
                continue
            killer = heroes.get(event['attacker'])
            name = f'{heroes[event["victim"]]} killed' + (f' by {killer}' if killer else '')
            scene.timeline_markers.new(name, frame=round(event['tick'] * rate / TICK_RATE))
            names.add(name)
        scene[MARKS_KEY] = sorted(names)
        self.report({'INFO'}, f'{len(names)} kills marked')
        return {'FINISHED'}


class DLR_PG_replay_player(bpy.types.PropertyGroup):
    entity: bpy.props.IntProperty()
    player: bpy.props.StringProperty()
    hero: bpy.props.StringProperty()
    slug: bpy.props.StringProperty()
    team: bpy.props.IntProperty()
    hide: bpy.props.BoolProperty(name='Hide', update=lambda self, context: _redraw_game(),
                                 description='Hide this hero in the game (shots and renders)')
    bake: bpy.props.BoolProperty(name='Bake', default=True, description='Bake this hero')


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
        path = bpy.path.abspath(scene.dlr_replay_path)
        row = uitext.label(context, col, os.path.basename(path) if path else 'Choose a replay', icon='FILE_MOVIE',
                           buttons=1)
        row.operator(DLR_OT_replay_browse.bl_idname, text='', icon='FILEBROWSER')
        draw_download(context, col)


def player_row(context, layout, p, buttons=0):
    """A hero of the replay as a button going to them; returns the row for buttons after the name."""
    row = layout.row(align=True)
    name = f'{p.hero} ({p.player})' if p.player else p.hero
    if uitext.fits(context, name, boxed=1, buttons=buttons):
        left = row.row(align=True)
        left.alignment = 'LEFT'
        left.operator(DLR_OT_replay_focus.bl_idname, text=name, emboss=False).entity = p.entity
    else:
        uitext.label(context, row, name, boxed=1, buttons=buttons + 1)
        row.operator(DLR_OT_replay_focus.bl_idname, text='', icon='ZOOM_SELECTED', emboss=False).entity = p.entity
    right = row.row(align=True)
    right.alignment = 'RIGHT'
    return right


class DLR_PT_game_replay_watch(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Watch in Game'
    bl_parent_id = 'DLR_PT_game_replay'
    bl_order = 0

    def draw(self, context):
        col = self.layout.column()
        scene = context.scene
        lk = gamerender._link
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
        uitext.label(context, col, f'{replay.name}: frame {scene.frame_current} is '
                                   f'{int(seconds // 60)}:{int(seconds % 60):02d} (tick {tick:.0f})')
        col.prop(scene, 'dlr_replay_live')
        if _seek['busy']:
            uitext.label(context, col, 'Seeking', icon='TIME')
        box = col.box()
        for p in scene.dlr_replay_players:
            right = player_row(context, box, p, buttons=1)
            right.prop(p, 'hide', text='', icon='HIDE_ON' if p.hide else 'HIDE_OFF', emboss=False)
        if replay.path is not None:
            col.operator(DLR_OT_replay_markers.bl_idname, icon='MARKER_HLT')
        maps = dict(gamepanels.MAPS)
        same = lk.loaded_map if lk.loaded_map in maps else 'dl_midtown'
        op = col.operator(gamepanels.DLR_OT_game_change_map.bl_idname, text='Leave Replay', icon='LOOP_BACK')
        op.map = same
        # with a bake the replay's NPCs are rigs: the map's own would stand in among them
        op.empty = any(c.get('dlr_replay_bake') for c in scene.collection.children_recursive)


CLASSES = (DLR_PG_replay_player, DLR_OT_replay_play, DLR_OT_replay_browse, DLR_OT_replay_download,
           DLR_OT_replay_download_cancel, DLR_OT_replay_watch_live, DLR_OT_replay_watch_stop,
           DLR_OT_replay_play_recorded, DLR_OT_replay_focus, DLR_OT_replay_limits,
           DLR_OT_replay_markers, DLR_PT_game_replay, DLR_PT_game_replay_watch)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.dlr_replay_path = bpy.props.StringProperty(
        name='Replay', description='A Deadlock replay (.dem), e.g. from the game\'s citadel/replays folder')
    bpy.types.Scene.dlr_match_id = bpy.props.StringProperty(
        name='Match ID', description='A match ID from the game\'s match history (a link with one works too)')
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
    for timer in (_load_poll, _download_poll, _watch_poll):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if _download[0] is not None:
        _download[0].cancel = True
    stop_watching()
    del bpy.types.Scene.dlr_match_id
    del bpy.types.Scene.dlr_replay_players
    del bpy.types.Scene.dlr_replay_live
    del bpy.types.Scene.dlr_replay_path
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
