# SPDX-License-Identifier: GPL-3.0-or-later
"""Effects in replay bakes. The server sends every particle system it makes (muzzle flashes, footsteps, ability
effects, deaths) to the demo: what effect (MurmurHash64B of its vpcf path), when it starts and is destroyed, and
what each control point sits on (an entity and attachment, or a place). dlr_demo effects lists them; here they are
placed on the baked entities (attachments of their model on the evaluated bones) or where the demo puts them, and
become game effect empties (gamerender.GameEffect) the Deadlock render engine fires at their frames."""
import json
import math
import os

import numpy as np

from . import gamelaunch, poserecipe, s2res

TICK_RATE = 64
NO_ENTITY = 16383
LONGEST = 8.0  # seconds a released effect that never ends by itself is kept
# seconds a destroyed effect is kept after: the game stops its emitters and plays its end cap, which the render engine
# can't ask for (a client particle takes no inputs), so it ends a little after
DESTROY_TAIL = 0.25
SKIP = ('particles/ui/',)
LENGTHS_VERSION = 1
# ParticleAttachment_t
ABSORIGIN, ABSORIGIN_FOLLOW, CUSTOMORIGIN, CUSTOMORIGIN_FOLLOW, POINT, POINT_FOLLOW = 0, 1, 2, 3, 4, 5
EYES_FOLLOW, OVERHEAD_FOLLOW, WORLDORIGIN, ROOTBONE_FOLLOW, CENTER_FOLLOW = 6, 7, 8, 9, 13
ON_ENTITY = {ABSORIGIN, ABSORIGIN_FOLLOW, CUSTOMORIGIN_FOLLOW, POINT, POINT_FOLLOW, EYES_FOLLOW, OVERHEAD_FOLLOW,
             ROOTBONE_FOLLOW, CENTER_FOLLOW}
FOLLOWS = {ABSORIGIN_FOLLOW, CUSTOMORIGIN_FOLLOW, POINT_FOLLOW, EYES_FOLLOW, OVERHEAD_FOLLOW, ROOTBONE_FOLLOW,
           CENTER_FOLLOW}
# above the origin, game units: what the game reads off the model's bounds
LIFT = {OVERHEAD_FOLLOW: 90.0, CENTER_FOLLOW: 40.0, EYES_FOLLOW: 64.0}

_names = {}


def effect_names(pak):
    """{hash: 'particles/...vpcf'} of every effect in the game's VPK."""
    key = (pak, os.path.getmtime(pak))
    if key not in _names:
        _names.clear()
        _names[key] = {s2res.murmur64(p[:-2].encode()): p[:-2] for p in gamelaunch.vpk_paths(pak, 'vpcf_c')}
    return _names[key]


def read(demo, first_tick, last_tick):
    from .replay import _run
    return json.loads(_run('effects', demo, str(int(first_tick)), str(int(last_tick))))


def read_bullets(demo, first_tick, last_tick):
    from .replay import _run
    return json.loads(_run('bullets', demo, str(int(first_tick)), str(int(last_tick))))


NO_TRACER = 'particles/weapon_fx/empty_tracer.vpcf'
TROOPER_WEAPON = 'trooper_normal'
HIT_RADIUS = 20.0  # game units around a body's middle a shot stops at
BODY_MIDDLE = 40.0


def weapon_tracers(read_file, codenames):
    """{slug or 'trooper': (bullet travel tracer vpcf, bullet speed)} from the game's vdata: a hero's primary
    weapon, the lane troopers' gun."""
    def data(path):
        raw = read_file(path)
        return s2res.read_resource(raw).kv3('DATA').root.py() if raw else {}
    heroes, abilities, npcs = (data(f'scripts/{n}.vdata_c') for n in ('heroes', 'abilities', 'npc_units'))

    def tracer(entry):
        info = ((entry or {}).get('m_mapWeaponInfos') or {}).get('primary') or {}
        path = info.get('m_szBulletTravelTracerParticle')
        return (path, float(info.get('m_flBulletSpeed') or 25000.0)) if path and path != NO_TRACER else None
    out = {}
    for slug, codename in codenames.items():
        weapon = ((heroes.get(f'hero_{codename}') or {}).get('m_mapBoundAbilities') or {}).get('ESlot_Weapon_Primary')
        found = tracer(abilities.get(weapon)) if weapon else None
        if found:
            out[slug] = found
    found = tracer(npcs.get(TROOPER_WEAPON))
    if found:
        out['trooper'] = found
    return out


def _direction(pitch, yaw):
    p, y = math.radians(pitch), math.radians(yaw)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])


def _facing(forward):
    """A rotation matrix whose x axis is forward (z kept up as far as it goes)."""
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    return np.column_stack([forward, left, np.cross(forward, left)])


def model_attachments(read_file, model):
    """({network attachment index (1-based, the vmdl's m_attachments order): (bone, offset, rotation xyzw)},
    {bone: (parent bone or None, bind row in model space)})."""
    raw = read_file(model + '_c')
    if raw is None:
        return {}, {}
    res = s2res.read_resource(raw)
    mdat = res.kv3('MDAT').root.py() or {}
    out = {}
    for i, item in enumerate(mdat.get('m_attachments') or [], 1):
        a = item.get('value') or {}
        names = a.get('m_influenceNames') or ['']
        if a.get('m_nInfluences', 1) and names[0]:
            out[i] = (names[0], np.array(a['m_vInfluenceOffsets'][0], float),
                      np.array(a['m_vInfluenceRotations'][0], float))
    sk = (res.kv3('DATA').root.py() or {}).get('m_modelSkeleton') or {}
    bones, rows = {}, []
    names = sk.get('m_boneName') or []
    for i, name in enumerate(names):
        local = np.array([*sk['m_bonePosParent'][i], 1.0, *sk['m_boneRotParent'][i]], float)
        parent = sk['m_nParent'][i]
        rows.append(_compose(rows[parent], local) if parent >= 0 else local)
        bones[name] = (names[parent] if parent >= 0 else None, rows[-1])
    return out, bones


def _inverse(row):
    out = np.empty(8)
    inv = poserecipe.qinv(row[4:])
    out[3] = 1.0 / row[3]
    out[:3] = -poserecipe.qrot(inv, row[:3]) * out[3]
    out[4:] = inv
    return out


def _compose(a, b):
    """Rows (pos xyz, scale, quat xyzw): b in a's space."""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., :3] = a[..., :3] + a[..., 3:4] * poserecipe.qrot(a[..., 4:], b[..., :3])
    out[..., 3] = a[..., 3] * b[..., 3]
    out[..., 4:] = poserecipe.qmul(a[..., 4:], b[..., 4:])
    return out


def _matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Lengths:
    """Seconds each effect runs when nothing stops it (None: it never ends by itself), from the add-on's particle
    simulation, kept in the user folder per effect."""

    def __init__(self, system, library, path):
        self.system, self.library, self.path = system, library, path
        try:
            with open(path) as f:
                data = json.load(f)
            self.known = data['lengths'] if data.get('version') == LENGTHS_VERSION else {}
        except (OSError, ValueError, KeyError):
            self.known = {}
        self.changed = False

    def get(self, effect):
        if effect not in self.known:
            self.known[effect] = self._measure(effect)
            self.changed = True
        return self.known[effect]

    def _measure(self, effect):
        system = self.system
        definition = self.library.get(effect) if self.library is not None else None
        if definition is None:
            return 2.0
        try:
            sim = system.Simulation(definition, 1)
            sim.unset_value = 1.0
            for index, (position, rotation, *_m) in system.preview_control_points(definition).items():
                sim.set_control_point(index, position, rotation)
            step, age = 0.1, 0.0
            while age < LONGEST:
                sim.update(step)
                age += step
                tree = list(sim.walk())
                if (age > 0.3 and all(s.started or s.end_cap_child for s in tree)
                        and all(s.particles.count == 0 for s in tree)
                        and all(e.finished for s in tree for e in s.emitters)):
                    return round(age, 2)
        except Exception:  # noqa: BLE001 (an effect the simulation can't run: a guess beats no effect)
            return 2.0
        return None

    def save(self):
        if self.changed:
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'version': LENGTHS_VERSION, 'lengths': self.known}, f)
            os.replace(tmp, self.path)


class System:
    def __init__(self, raw, path):
        self.path = path
        self.tick = raw['tick']
        self.end = raw['end']
        self.immediate = raw.get('immediate', False)
        self.released = raw.get('released', False)
        self.modifiers = raw.get('modifiers')
        self.entity = raw.get('entity') if raw.get('entity') != NO_ENTITY else None
        self.cps = {}  # cp -> [(tick, spec)]
        entity = raw.get('entity')
        for row in raw['cps']:
            tick, kind = row[0], row[1]
            if kind == 'ent':
                _t, _k, cp, ent, attach, attachment, fallback, offset = row
                if ent in (None, NO_ENTITY):
                    if fallback is None:
                        continue
                    spec = ('pos', np.array(fallback, float), None)
                else:
                    spec = ('ent', ent, attach, attachment or 0, fallback, offset)
            elif kind == 'transform':
                _t, _k, cp, pos, quat = row
                if pos is None:
                    continue
                spec = ('pos', np.array(pos, float), quat)
            elif kind in ('position', 'fallback'):
                _t, _k, cp, pos = row
                if pos is None:
                    continue
                spec = ('pos', np.array(pos, float), None)
            else:
                continue
            if cp is not None:
                self.cps.setdefault(cp, []).append((tick, spec))
        if 0 not in self.cps and raw.get('attach') in ON_ENTITY and entity not in (None, NO_ENTITY):
            # nothing set control point 0 itself: the entity the system was made on
            self.cps[0] = [(self.tick, ('ent', entity, raw['attach'], 0, None, None))]

    def entities(self):
        return {spec[1] for rows in self.cps.values() for _t, spec in rows if spec[0] == 'ent'}

    def owner(self):
        """The entity control point 0 first sits on, or None."""
        rows = self.cps.get(0) or []
        return rows[0][1][1] if rows and rows[0][1][0] == 'ent' else None


class Baked:
    """What effects need of one baked entity: its transform and the bones its effects' attachments sit on, per bake
    frame."""

    def __init__(self, ev, model, wanted, alive, weapon=None):
        attachments, skeleton = model
        self.weapon = weapon  # the tracers' key (weapon_tracers): its slug, 'trooper', or None
        self.entity = ev.entity.copy()
        self.have = ev.have.copy()  # its ragdoll's frames too
        self.alive = alive
        lower = {b.lower(): i for i, b in enumerate(ev.bones)}
        self.attach = {}
        for index in wanted:
            if index not in attachments:
                continue
            bone, offset, rotation = attachments[index]
            local = np.array([*offset, 1.0, *rotation])
            # bones only the model has (muzzles, fx points) ride their nearest animated ancestor as at bind
            at = bone
            while at is not None and at.lower() not in lower:
                at = skeleton.get(at, (None, None))[0]
            if at is None:
                continue
            if at != bone and bone in skeleton:
                local = _compose(_compose(_inverse(skeleton[at][1]), skeleton[bone][1]), local)
            self.attach[index] = _compose(ev.data[:, lower[at.lower()]], local)


class Effects:
    """Reads the demo's effects for a bake (on its thread) and places them as entities are evaluated."""

    def __init__(self, demo, pak, frames, near, tracers=None, tree=None):
        self.frames = np.asarray(frames, float)  # demo ticks of the bake's frames
        self.tracers = tracers or {}
        self.tree = tree  # map collision (ragdolls.sight), shots stop at its walls
        self.near = near  # game units from a baked entity a placed effect may be, 0: anywhere
        names = self._names = effect_names(pak)
        first, last = int(math.floor(self.frames[0])), int(math.ceil(self.frames[-1]))
        self.systems = []
        self.unknown = 0
        for raw in read(demo, first, last):
            path = names.get(int(raw['hash']))
            if path is None:
                self.unknown += 1
                continue
            if path.startswith(SKIP):
                continue
            self.systems.append(System(raw, path))
        self.shots = read_bullets(demo, first, last)['shots'] if self.tracers else []
        self.wanted = {}  # entity -> attachment indices
        for shot in self.shots:
            self.wanted.setdefault(shot['shooter'], set())
        for s in self.systems:
            for rows in s.cps.values():
                for _t, spec in rows:
                    if spec[0] == 'ent':
                        self.wanted.setdefault(spec[1], set()).add(spec[3])
        self.baked = {}

    def add(self, entity, ev, attachments, alive, weapon=None):
        if entity in self.wanted:
            self.baked[entity] = Baked(ev, attachments, self.wanted[entity], alive, weapon)

    def _at(self, tick):
        return int(np.clip(np.searchsorted(self.frames, tick), 0, len(self.frames) - 1))

    def _point(self, spec, spec_tick, k):
        """(position, quaternion xyzw) in game world for one control point spec at bake frame k, or None."""
        if spec[0] == 'pos':
            q = spec[2] if spec[2] is not None else (0.0, 0.0, 0.0, 1.0)
            return spec[1], np.array(q, float)
        _kind, entity, attach, attachment, fallback, offset = spec
        baked = self.baked.get(entity)
        if baked is None:
            return (np.array(fallback, float), np.array([0.0, 0.0, 0.0, 1.0])) if fallback is not None else None
        if attach not in FOLLOWS:
            k = self._at(spec_tick)
        if not baked.have[k]:
            alive = np.nonzero(baked.have)[0]
            if not len(alive):
                return None
            k = alive[np.argmin(np.abs(alive - k))]
        row = baked.entity[k]
        if attach in (POINT, POINT_FOLLOW) and attachment in baked.attach:
            row = _compose(row, baked.attach[attachment][k])
        elif attach in LIFT:
            row = row.copy()
            row[2] += LIFT[attach]
        position = row[:3].copy()
        if offset is not None:
            position = position + poserecipe.qrot(row[4:], np.array(offset, float))
        return position, row[4:].copy()

    def name_of(self, effect_hash):
        return self._names.get(effect_hash)

    def _origin(self, k):
        """Origins of the baked entities alive at bake frame k."""
        return [b.entity[k, :3] for b in self.baked.values() if b.have[k]]

    def place(self, first_frame, fps, lengths):
        """Game effect data (gamerender.GameEffect) for each effect that is on a baked entity or near one."""
        out = []
        last_k = len(self.frames) - 1
        for s in self.systems:
            owner = s.owner()
            if owner is not None and owner not in self.baked:
                continue  # an entity that wasn't baked (a hero left unticked, an NPC out of range)
            length = lengths.get(s.path)
            ends = s.tick + length * TICK_RATE if length is not None else math.inf
            if s.end is None:
                if (length is None and s.tick < self.frames[0] - LONGEST * TICK_RATE and s.entity is not None
                        and s.entity not in self.baked):
                    continue  # endless, on something long gone whose removal the demo doesn't say
                stop = min(self.frames[-1] + 1, ends)
            elif s.released:
                stop = min(ends, s.tick + LONGEST * TICK_RATE)
            elif s.immediate:
                stop = s.end
            else:
                stop = min(ends, s.end + DESTROY_TAIL * TICK_RATE)
            if stop < self.frames[0] or s.tick > self.frames[-1] or 0 not in s.cps:
                continue
            k0, k1 = self._at(max(s.tick, self.frames[0])), min(self._at(stop), last_k)
            if self.frames[k1] > stop and k1 > k0:
                k1 -= 1
            first = s.cps[0][0][1]
            if first[0] == 'ent' and first[2] in FOLLOWS and first[1] in self.baked:
                # what follows a hero or NPC goes with it when it dies (a regen glow, a debuff)
                alive = self.baked[first[1]].alive
                if alive[k0]:
                    dead = np.nonzero(~alive[k0:k1 + 1])[0]
                    if len(dead):
                        k1 = k0 + int(dead[0]) - 1
            points = {}
            for cp, rows in s.cps.items():
                samples = []
                ticks = [t for t, _s in rows]
                for k in range(k0, k1 + 1):
                    i = max(0, int(np.searchsorted(ticks, self.frames[k], side='right')) - 1)
                    got = self._point(rows[i][1], rows[i][0], k)
                    if got is None:
                        break
                    samples.append(got)
                if len(samples) == k1 - k0 + 1:
                    points[cp] = samples
            if 0 not in points:
                continue
            if owner is None and self.near:
                spot = points[0][0][0]
                if not any(np.linalg.norm(spot - o) <= self.near for o in self._origin(k0)):
                    continue
            rows_out = {}
            for cp, samples in points.items():
                moving = any(np.abs(p - samples[0][0]).max() > 0.01 or np.abs(q - samples[0][1]).max() > 1e-4
                             for p, q in samples)
                used = samples if moving else samples[:1]
                rows_out[str(cp)] = [float(x) for p, q in used for x in (*p, *_matrix(q).ravel())]
            frame_first = first_frame + k0
            lead = max(0.0, (self.frames[k0] - s.tick) / TICK_RATE)
            out.append({'path': s.path, 'first': float(frame_first), 'last': float(first_frame + k1),
                        'lead': lead, 'fps': float(fps),
                        'frames': [float(first_frame + k) for k in range(k0, k1 + 1)],
                        'points': rows_out, 'values': {}, 'tick': s.tick})
        out += self._tracers(first_frame, fps)
        return out

    def _muzzles(self):
        """{(shooter, tick): game world position} of the muzzle flashes, where tracers leave the gun."""
        out = {}
        for s in self.systems:
            if 'muzzle' not in s.path or s.owner() not in self.baked:
                continue
            rows = s.cps.get(0) or []
            got = self._point(rows[0][1], rows[0][0], self._at(s.tick)) if rows else None
            if got is not None:
                out[(s.owner(), s.tick)] = got[0]
        return out

    def _stop(self, eye, forward, length, k, shooter):
        """How far along the shot it hits a baked body or the map, else length."""
        for entity, b in self.baked.items():
            if entity == shooter or not b.alive[k]:
                continue
            middle = b.entity[k, :3] + (0.0, 0.0, BODY_MIDDLE)
            along = float(np.dot(middle - eye, forward))
            if 0.0 < along < length and np.linalg.norm(eye + forward * along - middle) < HIT_RADIUS * 2:
                length = along
        if self.tree is not None:
            from mathutils import Vector
            hit = self.tree.ray_cast(Vector(eye), Vector(forward), length)
            if hit[0] is not None:
                length = hit[3]
        return length

    def _tracers(self, first_frame, fps):
        """Each shot's bullet travel tracer: control point 0 flies from the muzzle to where the shot stops at the
        weapon's bullet speed (the game moves it so; the trail is the effect's own)."""
        out = []
        muzzles = self._muzzles() if self.shots else {}
        for shot in self.shots:
            b = self.baked.get(shot['shooter'])
            known = self.tracers.get(b.weapon) if b is not None and b.weapon else None
            if known is None or shot['origin'] is None or shot['angles'] is None:
                continue
            path, speed = known
            if shot['tracers']:
                path = self.name_of(int(shot['tracers'][0])) or path
            tick = shot['tick']
            if tick < self.frames[0] or tick > self.frames[-1]:
                continue
            k0 = self._at(tick)
            eye = np.array(shot['origin'], float)
            forward = _direction(*shot['angles'][:2])
            end = eye + forward * self._stop(eye, forward, float(shot['range'] or 7000.0), k0, shot['shooter'])
            start = next((muzzles[(shot['shooter'], t)] for t in range(tick - 2, tick + 3)
                          if (shot['shooter'], t) in muzzles), eye)
            way = end - start
            distance = float(np.linalg.norm(way))
            if distance < 1.0:
                continue
            heading = way / distance
            turn = _facing(heading).ravel()
            flight = distance / speed * TICK_RATE  # ticks
            stop = tick + flight + DESTROY_TAIL * TICK_RATE
            rows, ks = [], []
            for k in range(k0, len(self.frames)):
                if self.frames[k] > stop and ks:
                    break
                gone = min(distance, max(0.0, self.frames[k] - tick) / TICK_RATE * speed)
                rows += [*(start + heading * gone), *turn]
                ks.append(k)
            out.append({'path': path, 'first': float(first_frame + ks[0]), 'last': float(first_frame + ks[-1]),
                        'lead': max(0.0, (self.frames[ks[0]] - tick) / TICK_RATE), 'fps': float(fps),
                        'frames': [float(first_frame + k) for k in ks], 'points': {'0': rows}, 'values': {},
                        'tick': tick})
        return out
