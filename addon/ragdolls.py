# SPDX-License-Identifier: GPL-3.0-or-later
"""Death ragdolls for replay bakes. A demo carries no ragdoll: the client simulates it when the death plays. With the
replay playing in the game, Capture Deaths steps through each death in the bake range with the camera on the hero (the
game builds a ragdoll's bones only while it is on screen) and reads the ragdoll's world-space bones every frame
through the bridge (DLRQ). The bake then puts those on the rig from the death until the game removes the ragdoll,
instead of folding the rig away. One file per death in the add-on's user folder, so captures outlive the session and
any later bake of the same replay uses them."""
import json
import math
import os
import threading

import numpy as np

from . import gamerender, poserecipe

TICK_RATE = 64
INTERP_TICKS = 2  # replay.INTERP_TICKS: game time = (demo tick + server start tick + this) / 64
CAPTURE_FPS = 30
BEFORE = 0.1  # seconds before the death the steps start: the ragdoll appears on the death tick
LONGEST = 10.0  # seconds a ragdoll is followed at most (the game fades them after about 6.6 s)
NO_RAGDOLL = 1.0  # seconds after the death with no ragdoll: give up (fell off the map, the death made none)
SETTLED = 1.0  # game units nine in ten bones stay within over SETTLED_FRAMES: lying still
SETTLED_FRAMES = 15
SETTLED_STEP = 0.5  # seconds between steps once it lies still, to find when the game removes it
CAMERA_BACK = 260.0  # game units from the body, horizontally
CAMERA_UP = 160.0
CAMERA_PITCH = 30.0
CAMERA_VFOV = 60.0
FORMAT = 1


def _addon():
    import importlib
    return importlib.import_module(__package__)


def cache_dir(demo):
    """The folder of one replay's captures (named by file name and size: re-downloaded copies share it)."""
    name = os.path.splitext(os.path.basename(demo))[0]
    return _addon().user_dir(os.path.join('replay_ragdolls', f'{name}_{os.path.getsize(demo)}'))


def _path(demo, victim, tick):
    return os.path.join(cache_dir(demo), f'{victim}_{tick}.npz')


def captured_keys(demo):
    """{(victim entity, death tick)} captured for a replay, from the file names alone (cheap enough for a panel)."""
    out = set()
    for name in os.listdir(cache_dir(demo)):
        parts = name[:-4].split('_') if name.endswith('.npz') else ()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            out.add((int(parts[0]), int(parts[1])))
    return out


def captured(demo):
    """{(victim entity, death tick): {ticks, bones (samples, bones, 8) game world, names, gone}} of a replay."""
    out = {}
    folder = cache_dir(demo)
    for name in os.listdir(folder):
        if not name.endswith('.npz'):
            continue
        try:
            with np.load(os.path.join(folder, name)) as f:
                if int(f['format']) != FORMAT:
                    continue
                victim, tick = (int(x) for x in name[:-4].split('_'))
                out[(victim, tick)] = {'ticks': f['ticks'], 'bones': f['bones'],
                                       'names': json.loads(str(f['names'])), 'gone': bool(f['gone'])}
        except (OSError, ValueError, KeyError):
            continue
    return out


_EVENTS = {}


def deaths(demo, victims, first_tick, last_tick):
    """[(victim, death tick)] of the picked heroes whose ragdoll can show between the ticks."""
    from .replay import demo_events
    key = (demo, os.path.getmtime(demo))
    if key not in _EVENTS:
        _EVENTS.clear()
        _EVENTS[key] = demo_events(demo)
    reach = LONGEST * TICK_RATE
    return [(e['victim'], e['tick']) for e in _EVENTS[key]
            if e['kind'] == 'kill' and e['victim'] in victims and first_tick - reach <= e['tick'] <= last_tick]


def _view(target, yaw):
    """A camera CAMERA_BACK behind and above target (game units) looking along yaw, down on it."""
    x, y, z = target
    pos = (x - CAMERA_BACK * math.cos(math.radians(yaw)), y - CAMERA_BACK * math.sin(math.radians(yaw)),
           z + CAMERA_UP)
    return gamerender.View(pos, CAMERA_PITCH, yaw, CAMERA_VFOV)


class CaptureJob:
    """Steps the game through each death on a thread. The timeline doesn't drive the replay meanwhile."""

    def __init__(self, lk, demo, todo):
        self.lk, self.demo, self.todo = lk, demo, list(todo)
        self.done = 0
        self.found = 0
        self.error = ''
        self.cancel = False
        self.finished = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        lk.capturing = True
        self.thread.start()

    @property
    def progress(self):
        return self.done / len(self.todo) if self.todo else 1.0

    def _run(self):
        try:
            for victim, tick in self.todo:
                if self.cancel:
                    break
                result = self._capture(victim, tick)
                if result is not None:
                    np.savez(_path(self.demo, victim, tick), format=FORMAT, **result)
                    self.found += 1
                self.done += 1
        except Exception as error:  # shown in the panel
            self.error = str(error) or type(error).__name__
        finally:
            self.lk.capturing = False
            self.finished = True

    def _game_time(self, tick):
        return (tick + self.lk.replay.start_tick + INTERP_TICKS) / TICK_RATE

    def _capture(self, victim, tick):
        lk = self.lk
        poses = lk.poses
        start = self._game_time(tick) - BEFORE
        lk.replay_seek(start)
        pawn = next((p for p in poses.pawns()['pawns'] if p['entity'] == victim), None)
        if pawn is None:
            return None
        model, yaw, where = pawn['model'], pawn['angles'][1], np.array(pawn['origin'], float)
        # the ragdoll is a new entity with the hero's model; ones there already are older ragdolls
        before = poses.entities(model) | set(lk.replay_stale)
        ragdoll, names, samples, ticks, gone = None, None, [], [], False
        step = 1.0 / CAPTURE_FPS
        t = start
        target = where + (0.0, 0.0, 40.0)
        while t <= start + BEFORE + LONGEST and not self.cancel:
            lk.replay_seek(t)
            lk.capture_stream(_view(target, yaw))  # a frame drawn with the body on screen after the step
            if ragdoll is None:
                got = [(e, poses.entity_bones(e)) for e in sorted(poses.entities(model) - before)]
                got = [(e, g) for e, g in got if g is not None and g['bones'][:, 3].max() > 0]
                if got:
                    ragdoll = min(got, key=lambda eg: np.linalg.norm(np.median(eg[1]['bones'][:, :3], 0) - where))[0]
                    names = poses.entity_skeleton(ragdoll)[0]
                elif t - start > BEFORE + NO_RAGDOLL:
                    return None
            if ragdoll is not None:
                got = poses.entity_bones(ragdoll)
                if got is None or got['model'] != model or not got['bones'][:, 3].max() > 0:
                    gone = True
                    break
                bones = got['bones'].copy()
                samples.append(bones)
                ticks.append(t * TICK_RATE - lk.replay.start_tick - INTERP_TICKS)
                target = np.median(bones[:, :3], 0)  # the first frame has the root bones at 0
                # cloth chains (hoses, straps) keep twitching on a body that lies still: most bones decide
                settled = len(samples) > SETTLED_FRAMES and np.percentile(
                    np.abs(np.array(samples[-SETTLED_FRAMES:])[..., :3] - bones[:, :3]).max((0, 2)), 90) < SETTLED
                step = SETTLED_STEP if settled else 1.0 / CAPTURE_FPS
            t += step
        if not samples or self.cancel:
            return None  # a cut-off capture would count as done
        return {'ticks': np.array(ticks), 'bones': np.array(samples, np.float32), 'names': json.dumps(names),
                'gone': gone}



def splice(ev, deaths_found, frames):
    """Put captured ragdolls into an evaluated hero track (replaybake.Evaluated) at the bake's frames (demo ticks):
    world bones become model space under the entity transform the hero last had alive, which the armature holds
    meanwhile. Frames after the ragdoll stay empty (the rig folds away until the hero is back)."""
    frames = np.asarray(frames, float)
    lower = {n.lower(): j for j, n in enumerate(ev.bones)}
    for (victim, tick), cap in sorted(deaths_found.items()):
        if victim != ev.track.entity:
            continue
        ticks, bones = cap['ticks'], cap['bones'].astype(np.float64)
        cols = [(lower[n.lower()], i) for i, n in enumerate(cap['names']) if n.lower() in lower]
        if not cols:
            continue
        at = np.nonzero((frames >= ticks[0]) & (frames <= ticks[-1]))[0]
        if not len(at):
            continue
        alive = np.nonzero(ev.have[:at[0]])[0]
        if len(alive):
            entity = ev.entity[alive[-1]]
        else:
            root = np.median(bones[0, :, :3], 0)
            entity = np.array([*root, 1.0, 0.0, 0.0, 0.0, 1.0])
        inv = poserecipe.qinv(entity[4:])
        dst = np.array([c[0] for c in cols])
        src = np.array([c[1] for c in cols])
        for f in at:
            k = min(np.searchsorted(ticks, frames[f], side='right') - 1, len(ticks) - 2)
            k = max(k, 0)
            span = ticks[k + 1] - ticks[k] if len(ticks) > 1 else 1.0
            w = float(np.clip((frames[f] - ticks[k]) / span, 0.0, 1.0)) if len(ticks) > 1 else 0.0
            a = bones[k, src]
            b = bones[min(k + 1, len(ticks) - 1), src]
            pos = a[:, :3] + (b[:, :3] - a[:, :3]) * w
            q = poserecipe.slerp(a[:, 4:], b[:, 4:], np.full(len(src), w))
            row = np.empty((len(src), 8))
            row[:, :3] = poserecipe.qrot(inv, pos - entity[:3])
            row[:, 3] = a[:, 3] + (b[:, 3] - a[:, 3]) * w
            row[:, 4:] = poserecipe.qmul(inv, q)
            ev.data[f, dst] = row
            ev.entity[f] = entity
            ev.have[f] = True
