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
AFTER_SETTLED = 1.0  # seconds followed once it lies still: what comes after is the body lying there until removed
BODY_SHOWN = 6.6  # seconds after the death the game removes the body (the last pose is held until then)
CAMERA_BACK = 260.0  # game units from the body, horizontally
CAMERA_UP = 160.0
CAMERA_VFOV = 60.0
FORMAT = 2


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
    """{(victim entity, death tick): {ticks, bones (samples, bones, 8) game world, names, parents, gone}} of a
    replay."""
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
                out[(victim, tick)] = {'ticks': f['ticks'], 'bones': f['bones'], 'names': json.loads(str(f['names'])),
                                       'parents': f['parents'], 'gone': bool(f['gone'])}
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


def _built(bones):
    """Bones the game set: the rest stay at the zero transform it starts a ragdoll's buffer with (root helpers on
    its first frame; bones only skeleton setup moves, when the body was off screen)."""
    return ~((bones[:, :3] == 0).all(1) & (bones[:, 4:7] == 0).all(1))


def _centre(bones, names=None):
    built = _built(bones)
    if names and 'pelvis' in names and built[names.index('pelvis')]:
        return bones[names.index('pelvis'), :3].astype(np.float64)
    return bones[built, :3].mean(0) if built.any() else None


_SIGHT = {}


def sight(scene):
    """A BVH tree (game units) of the scene's map collision, to keep the capture camera out of walls; None without
    one. Main thread: reads the mesh."""
    from mathutils.bvhtree import BVHTree
    from . import collision
    obj = collision.collision_object(scene)
    if obj is None:
        return None
    mesh = obj.data
    key = (mesh.name, len(mesh.vertices), len(mesh.polygons))
    if key not in _SIGHT:
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get('co', co)
        to_game = np.array(gamerender.GAME_FROM_BLENDER @ obj.matrix_world)
        co = co.reshape(-1, 3) @ to_game[:3, :3].T + to_game[:3, 3]
        loops = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get('vertex_index', loops)
        _SIGHT.clear()
        _SIGHT[key] = BVHTree.FromPolygons(co.tolist(), loops.reshape(-1, 3).tolist())
    return _SIGHT[key]


# camera spots tried around the body, in turn: (degrees off the hero's facing, share of CAMERA_BACK / CAMERA_UP)
_SPOTS = [(turn, share) for share in (1.0, 0.6, 0.35) for turn in (0, 180, 90, -90, 45, -45, 135, -135)]


def _view(target, yaw, tree=None):
    """A camera behind and above target (game units) looking down on it, moved around the body until nothing of the
    map is in between (tree: sight())."""
    from mathutils import Vector
    target = Vector(target)
    best = None
    for turn, share in _SPOTS:
        a = math.radians(yaw + turn)
        pos = target + Vector((-CAMERA_BACK * share * math.cos(a), -CAMERA_BACK * share * math.sin(a),
                               CAMERA_UP * share))
        if tree is None:
            best = pos
            break
        ray = pos - target
        hit = tree.ray_cast(target + ray.normalized() * 8.0, ray.normalized(), ray.length)[0]
        if hit is None:
            best = pos
            break
        if best is None:
            best = target + (hit - target) * 0.8  # in front of the wall, if every spot is blocked
    d = target - best
    return gamerender.View(tuple(best), math.degrees(math.atan2(-d.z, d.xy.length)),
                           math.degrees(math.atan2(d.y, d.x)), CAMERA_VFOV)


class CaptureJob:
    """Steps the game through each death on a thread. The timeline doesn't drive the replay meanwhile."""

    def __init__(self, lk, demo, todo, tree=None):
        self.lk, self.demo, self.todo, self.tree = lk, demo, list(todo), tree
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
                try:
                    result = self._capture(victim, tick)
                    if result is not None:
                        np.savez(_path(self.demo, victim, tick), format=FORMAT, **result)
                        self.found += 1
                    elif not self.cancel:
                        gamerender._log_once(f'ragdolls: none showed for hero {victim} at tick {tick}')
                except Exception as error:  # one death that fails doesn't cost the others theirs
                    self.error = str(error) or type(error).__name__
                    gamerender._log_once(f'ragdolls: hero {victim} at tick {tick}: {self.error}')
                    if not self.lk.running:
                        break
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
        ragdoll, names, parents, samples, ticks, gone = None, None, None, [], [], False
        still_from = None
        step = 1.0 / CAPTURE_FPS
        t = start
        target = where + (0.0, 0.0, 40.0)
        while t <= start + BEFORE + LONGEST and not self.cancel:
            lk.replay_seek(t)
            lk.capture_stream(_view(target, yaw, self.tree))  # a frame drawn with the body on screen after the step
            if ragdoll is None:
                got = [(e, poses.entity_bones(e)) for e in sorted(poses.entities(model) - before)]
                got = [(e, g) for e, g in got if g is not None and _centre(g['bones']) is not None]
                if got:
                    ragdoll = min(got, key=lambda eg: np.linalg.norm(_centre(eg[1]['bones']) - where))[0]
                    names, parents = poses.entity_skeleton(ragdoll)
                elif t - start > BEFORE + NO_RAGDOLL:
                    return None
            if ragdoll is not None:
                got = poses.entity_bones(ragdoll)
                if got is None or got['model'] != model or _centre(got['bones'], names) is None:
                    gone = True
                    break
                bones = got['bones'].copy()
                samples.append(bones)
                ticks.append(t * TICK_RATE - lk.replay.start_tick - INTERP_TICKS)
                target = _centre(bones, names)
                # cloth chains (hoses, straps) keep twitching on a body that lies still: most bones decide
                settled = len(samples) > SETTLED_FRAMES and np.percentile(
                    np.abs(np.array(samples[-SETTLED_FRAMES:])[..., :3] - bones[:, :3]).max((0, 2)), 90) < SETTLED
                if settled and still_from is None:
                    still_from = t
                if still_from is not None and t - still_from >= AFTER_SETTLED:
                    break
            t += step
        if not samples or self.cancel:
            return None  # a cut-off capture would count as done
        return {'ticks': np.array(ticks), 'bones': np.array(samples, np.float32), 'names': json.dumps(names),
                'parents': np.array(parents, np.int32),
                'gone': gone}



def _local(parent, child):
    """child's transform in parent's space; rows of pos xyz, scale, quat xyzw."""
    inv = poserecipe.qinv(parent[..., 4:])
    out = np.empty_like(child)
    out[..., :3] = poserecipe.qrot(inv, child[..., :3] - parent[..., :3]) / parent[..., 3:4]
    out[..., 3] = child[..., 3] / parent[..., 3]
    out[..., 4:] = poserecipe.qmul(inv, child[..., 4:])
    return out


def _compose(parent, local):
    out = np.empty_like(local)
    out[..., :3] = parent[..., :3] + parent[..., 3:4] * poserecipe.qrot(parent[..., 4:], local[..., :3])
    out[..., 3] = parent[..., 3] * local[..., 3]
    out[..., 4:] = poserecipe.qmul(parent[..., 4:], local[..., 4:])
    return out


def splice(ev, deaths_found, frames):
    """Put captured ragdolls into an evaluated hero track (replaybake.Evaluated) at the bake's frames (demo ticks):
    world bones become model space under the entity transform the hero last had alive, which the armature holds
    meanwhile. Bones the game didn't set keep their last alive pose under their parent. Frames after the ragdoll stay
    empty (the rig folds away until the hero is back)."""
    frames = np.asarray(frames, float)
    lower = {n.lower(): j for j, n in enumerate(ev.bones)}
    for (victim, tick), cap in sorted(deaths_found.items()):
        if victim != ev.track.entity:
            continue
        ticks, bones = cap['ticks'], cap['bones'].astype(np.float64)
        src = np.array([i for i, n in enumerate(cap['names']) if n.lower() in lower])
        if not len(src):
            continue
        dst = np.array([lower[cap['names'][i].lower()] for i in src])
        # a capture that stopped once the body lay still: it lies there until the game removes it
        until = ticks[-1] if cap['gone'] else max(ticks[-1], tick + BODY_SHOWN * TICK_RATE)
        at = np.nonzero((frames >= ticks[0]) & (frames <= until))[0]
        at = at[(frames[at] <= ticks[-1]) | ~ev.have[at]]  # back alive (respawned) ends the hold
        if not len(at):
            continue
        alive = np.nonzero(ev.have[:at[0]])[0]
        if len(alive):
            entity = ev.entity[alive[-1]].copy()
            rest = ev.data[alive[-1], dst].copy()
        else:
            entity = np.array([*_centre(bones[0]), 1.0, 0.0, 0.0, 0.0, 1.0])
            rest = None
        # each captured bone's place among the spliced ones, and its parent's (-1: none spliced)
        place = {int(i): k for k, i in enumerate(src)}
        parent_at = np.array([place.get(int(cap['parents'][i]), -1) for i in src])
        local = None
        if rest is not None:
            local = rest.copy()
            has = parent_at >= 0
            local[has] = _local(rest[parent_at[has]], rest[has])
        inv = poserecipe.qinv(entity[4:])
        last = len(ticks) - 1
        for f in at:
            k = int(np.clip(np.searchsorted(ticks, frames[f], side='right') - 1, 0, max(last - 1, 0)))
            k1 = min(k + 1, last)
            w = float(np.clip((frames[f] - ticks[k]) / (ticks[k1] - ticks[k]), 0.0, 1.0)) if k1 > k else 0.0
            a, b = bones[k, src], bones[k1, src]
            row = np.empty((len(src), 8))
            row[:, :3] = poserecipe.qrot(inv, a[:, :3] + (b[:, :3] - a[:, :3]) * w - entity[:3])
            row[:, 3] = a[:, 3] + (b[:, 3] - a[:, 3]) * w
            row[:, 4:] = poserecipe.qmul(inv, poserecipe.slerp(a[:, 4:], b[:, 4:], np.full(len(src), w)))
            unset = ~(_built(a) & _built(b))
            if unset.any():
                if local is None:
                    continue  # nothing to hang them on: leave the frame to the fold
                # parents come before their children in a model skeleton
                for k2 in np.nonzero(unset)[0]:
                    p = parent_at[k2]
                    row[k2] = _compose(row[p], local[k2]) if p >= 0 else rest[k2]
            ev.data[f, dst] = row
            ev.entity[f] = entity
            ev.have[f] = True
