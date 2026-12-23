"""Blender lights in the game: what game light a Blender light stands for, and the ones a link keeps there."""
import math
import os
import struct
import time

import bpy
from mathutils import Matrix, Vector

from .gamecommon import CLIENT_ONLY, GAME_FROM_BLENDER, UNIT, LateSpawn

LIGHT_KEY = 'dlr_game_light'  # Object.dlr_game_light: the game draws a light at this Blender light
LIGHT_FOG_KEY = 'dlr_game_light_fog'  # Object.dlr_game_light_fog: how strongly that light lights the game's fog
# A shadowed game light keeps the shadow views of where it was spawned: moved, it shadows whatever is now further
# away than in those views (moved up, the floor under it goes dark). It is spawned again once it stops moving.
LIGHT_SETTLE = 0.3
# Game light units (tools/map_environment.py, checked against the game's own lights): brightness is log2 of the
# intensity, 1 = a Blender light of LIGHT_WATTS seen from 100 units. The game reads only brightness (brightness_lumens
# is ignored when spawned).
LIGHT_REFERENCE = 100.0
LIGHT_WATTS = 4 * math.pi ** 2 * (UNIT * LIGHT_REFERENCE) ** 2
RANGE_ROOM = 4  # a light that outgrows its automatic range gets this times what it needs, so a ramp rarely respawns
INPUT_NUDGES = 6  # server ticks an input gets to land between the frames of a render
LIGHT_NAME = 'dlrlight'  # targetname prefix of the lights Blender spawns
GAME_LIGHT_TYPES = ('SPOT', 'POINT', 'AREA')


def wants_game_light(obj):
    # A registered property: since Blender 5 it is stored apart from custom properties, obj.get() doesn't see it.
    return obj is not None and obj.type == 'LIGHT' and getattr(obj, LIGHT_KEY, False)


def _linear_to_srgb(c):
    c = min(max(c, 0.0), 1.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def light_entity(obj):
    """The game light an evaluated Blender light stands for: (classname, keyvalues, origin, angles), positions in
    game units, angles (pitch, yaw, roll). Spots and points become light_omni2, a spot's with its cone (an omni2's
    outer_angle is a half angle and defaults to a narrow cone, hence a point's 180s), area lights light_rect.
    Range: the light's custom distance, else where it has faded to 1/256 of its brightness at 100 units."""
    light = obj.data
    world = GAME_FROM_BLENDER @ obj.matrix_world
    eye, rot, _ = world.decompose()
    rot = rot.to_matrix()
    # Blender lamps shine down their -Z with +Y up; game lights along +X with +Z up (+Y to the left).
    forward, left, up = rot @ Vector((0, 0, -1)), rot @ Vector((-1, 0, 0)), rot @ Vector((0, 1, 0))
    roll, pitch, yaw = Matrix((forward, left, up)).transposed().to_euler('XYZ')
    angles = (math.degrees(pitch), math.degrees(yaw), math.degrees(roll))
    linear = max(light.energy, 1e-6) * 2 ** light.exposure / LIGHT_WATTS
    if light.type == 'AREA':
        # Blender's area light is 4x as bright straight ahead as a point light of the same power (map_environment
        # brings rects in at a quarter of a point's watts)
        linear *= 4
    color = Vector(light.color)
    if light.use_temperature:
        color *= Vector(light.temperature_color)
    # The game colour is 0-255: what a warm temperature pushes past 1 goes into the brightness instead.
    peak = max(max(color), 1e-6)
    if peak > 1:
        color /= peak
        linear *= peak
    if light.use_custom_distance:
        reach = light.cutoff_distance / UNIT
    else:
        reach = min(max(LIGHT_REFERENCE * math.sqrt(256 * linear), 64.0), 16384.0)
    fog = getattr(obj.original, LIGHT_FOG_KEY, 0.0)
    keys = {'color': ' '.join(str(round(255 * _linear_to_srgb(c))) for c in color), 'colormode': '0',
            'directlight': '2', 'enabled': '1', 'castshadows': '1' if light.use_shadow else '0',
            'range': f'{reach:.1f}', 'skirt': '0.1', 'fog': '1' if fog > 0 else '0'}
    if fog > 0:
        # a base 2 logarithm, like brightness (map lights: VRF SceneLight.BarnFogIntensity)
        keys.update({'fogstrength': f'{math.log2(fog):.4f}', 'fogscale': '1'})
    if light.type == 'AREA':
        # a rect's size_params are its half width and half height along the game light's +Y and +Z (Blender's -X
        # and +Y). It lights the half space in front of it. Its shape key isn't an outline: shape 1 drops the cosine
        # falloff (twice as bright at grazing angles, any size), so a disk goes out as a rect of the same area.
        scale = obj.matrix_world.to_scale()
        round_area = math.sqrt(math.pi / 4) if light.shape in {'DISK', 'ELLIPSE'} else 1.0
        wide = light.size * abs(scale.x) * round_area
        high = (light.size_y if light.shape in {'RECTANGLE', 'ELLIPSE'} else light.size) * abs(scale.y) * round_area
        keys.update({'size_params': f'{max(wide / 2 / UNIT, 0.05):.2f} {max(high / 2 / UNIT, 0.05):.2f} 0.05',
                     'shape': '0', 'brightness': f'{math.log2(linear):.4f}'})
        return 'light_rect', keys, tuple(eye), angles
    radius = light.shadow_soft_size / UNIT
    size = max(2 * radius, 0.1)
    keys['size_params'] = f'{size:.2f} {size:.2f} {size:.2f}'
    if light.type == 'SPOT':
        # An omni2 cone, not a light_barn: a spawned barn that casts shadows and isn't aimed straight down lights
        # only the half of its pool behind the lamp (castshadows 2 keeps the pool but loses object shadows).
        # The cone is round: a spot scaled unevenly stays round in the game.
        half = math.degrees(min(light.spot_size, math.pi)) / 2
        keys.update({'outer_angle': f'{half:.3f}',
                     'inner_angle': f'{half * (1 - min(max(light.spot_blend, 0.0), 1.0)):.3f}'})
    else:
        keys.update({'inner_angle': '180', 'outer_angle': '180'})
    classname, origin = 'light_omni2', eye
    keys['brightness'] = f'{math.log2(linear):.4f}'
    return classname, keys, tuple(origin), angles


LIGHT_STRUCT = struct.Struct('<4B4i8f')  # bridge.c struct LightKeys
# what light_struct carries: a change to any other key (the fog strength) spawns the light again
LIGHT_STRUCT_KEYS = {'color', 'colormode', 'directlight', 'castshadows', 'fog', 'brightness', 'skirt', 'size_params',
                     'range', 'inner_angle', 'outer_angle'}


def light_struct(keys):
    """light_entity keys as the bridge's struct LightKeys (what it can change in place)."""
    r, g, b = (int(v) for v in keys['color'].split())
    return LIGHT_STRUCT.pack(r, g, b, 255, int(keys['colormode']), int(keys['directlight']), int(keys['castshadows']),
                            int(keys['fog']), float(keys['brightness']), float(keys['skirt']),
                            *(float(v) for v in keys['size_params'].split()), float(keys['range']),
                            float(keys['inner_angle']), float(keys['outer_angle']))


class GameLight:
    """A runtime light entity kept at a Blender light. Moves go by console (ent_setpos/ent_setang, a server tick
    later) and so do colour and energy (SetColor, SetBrightness); any other change (cone, shadows) spawns it again.
    The bridge makes most changes to a client-only light in place."""

    toggle_inputs = ('Enable', 'Disable')  # light_omni2 is a CBarnLight: no TurnOn/TurnOff

    def __init__(self, obj_name, entity, name, spec):
        self.obj_name, self.entity, self.name, self.spec = obj_name, entity, name, spec
        # A client light's range changed in place to below what it was spawned with shadows its whole -Z cube face
        # (a dark square under it), so an in-place range never goes below this.
        self.spawn_range = spec[1]['range']
        self.sent = None  # (origin, angles)
        self.turned_off = False
        self.moved_at = None  # moved away from where it was spawned, with shadows: spawn it again

    def differs(self, origin, angles):
        old = self.sent
        return old is None or math.dist(origin, old[0]) > 0.01 or max(
            abs((a - b + 180) % 360 - 180) for a, b in zip(angles, old[1])) > 0.01

    def moved(self, origin, angles):
        differs = self.differs(origin, angles)
        self.sent = (origin, angles)
        return differs

    def commands(self, origin, angles):
        out = []
        old = self.sent
        if old is None or math.dist(origin, old[0]) > 0.01:
            out.append('ent_setpos {} {:.3f} {:.3f} {:.3f}'.format(self.entity, *origin))
        if old is None or max(abs((a - b + 180) % 360 - 180) for a, b in zip(angles, old[1])) > 0.01:
            out.append('ent_setang {} {:.3f} {:.3f} {:.3f}'.format(self.entity, *angles))
        self.sent = (origin, angles)
        return out


class Lights(dict):
    """The game lights a link keeps: Blender object name -> GameLight."""

    def __init__(self, link):
        super().__init__()
        self.link = link
        self.count = 0  # spawned so far, for unique targetnames
        self.inputs_sent = False  # inputs not given their server ticks yet
        self.in_place = True  # True: untried, 'checked', False: the bridge can't (respawn instead)

    def sync(self, depsgraph):
        """Visible Blender lights with dlr_game_light are in the game; hidden or unmarked ones leave it. One the
        render leaves out stays, turned off (_send_lights)."""
        for light in list(self.values()):
            obj = bpy.data.objects.get(light.obj_name)
            if obj is None or not wants_game_light(obj) or not self.link.kept(obj):
                self.remove(light)
        for inst in depsgraph.objects:
            obj = inst.original
            if (obj.name in self or obj.name in self.link.declined or not wants_game_light(obj)
                    or not self.link.shown(obj)):
                continue
            if obj.data.type not in GAME_LIGHT_TYPES:
                self.link.declined.add(obj.name)
                self.link.error = f'{obj.name}: only spot, point and area lights go to the game'
                continue
            try:
                self.add(obj, depsgraph)
            except (OSError, ValueError) as error:
                self.link.declined.add(obj.name)
                self.link.error = f'{obj.name}: {error}'

    def send(self, depsgraph):
        """Move the game lights to their Blender lights; a light whose settings changed is spawned again."""
        moved = False
        for light in list(self.values()):
            obj = bpy.data.objects.get(light.obj_name)
            if obj is None or obj.type != 'LIGHT':
                self.remove(light)
                continue
            off = self.link.render_hides(light.obj_name)
            if off and light.entity >= CLIENT_ONLY:
                # no TurnOff without a server: the viewport spawns it again after the render
                self.remove(light)
                continue
            evaluated = obj.evaluated_get(depsgraph)
            classname, keys, origin, angles = light_entity(evaluated)
            if not evaluated.data.use_custom_distance:
                # the automatic range only trims the faint tail: a longer one looks the same
                if float(keys['range']) <= float(light.spawn_range):
                    keys['range'] = light.spawn_range
                elif light.entity < CLIENT_ONLY:
                    keys['range'] = f"{min(RANGE_ROOM * float(keys['range']), 16384.0):.1f}"
            if (classname, keys) != light.spec and self.change_in_place(light, classname, keys):
                light.spec = (classname, keys)
            moving = light.differs(origin, angles)
            if moving and keys['castshadows'] == '1':
                light.moved_at = time.time()
            settled = light.moved_at is not None and (
                self.link.render_frame is not None or (not moving and time.time() - light.moved_at >= LIGHT_SETTLE))
            if (classname, keys) != light.spec or settled:
                self.remove(light)
                try:
                    self.link.turn_off(self.add(obj, depsgraph, keys['range']), off)
                except (OSError, ValueError) as error:
                    self.link.declined.add(obj.name)
                    self.link.error = f'{obj.name}: {error}'
                continue
            self.link.turn_off(light, off)
            if light.entity >= CLIENT_ONLY:
                # a paused demo moves a light without a pulse
                if light.moved(origin, angles):
                    self.link.poses.client_move(light.entity, origin, angles)
                continue
            commands = light.commands(origin, angles)
            if commands:
                self.link.con.send(*commands)
                moved = True
        if moved or self.inputs_sent:
            self.link.setpos_at = time.time()
            self.link.settle_console()
        if self.inputs_sent and self.link.render_frame is not None:
            # ticks run before the console has taken the inputs would leave them for the next frame
            try:
                self.link.con.printed('')
            except TimeoutError:
                pass  # a busy game: the light may show a frame late
            self.link.step_render_ticks(INPUT_NUDGES)
        self.inputs_sent = False

    def add(self, obj, depsgraph, reach=None):
        """Spawn the game light a Blender light (with dlr_game_light) stands for. reach: a range to use instead."""
        classname, keys, origin, angles = light_entity(obj.evaluated_get(depsgraph))
        if reach is not None:
            keys['range'] = reach
        self.count += 1
        name = f'{LIGHT_NAME}{os.getpid()}_{self.count}'
        values = {'targetname': name, 'origin': '{:.3f} {:.3f} {:.3f}'.format(*origin),
                  'angles': '{:.3f} {:.3f} {:.3f}'.format(*angles), **keys}
        if self.link.client_side:
            entity = self.link.poses.client_spawn(classname, values)
            return self.bind(obj, entity, name, (classname, keys), origin, angles)
        entity = self.link.server_spawn(classname, values)
        if entity is not None:
            return self.bind(obj, entity, name, (classname, keys), origin, angles)
        self.link.late[obj.name] = LateSpawn('light', name, (classname, keys))
        raise TimeoutError('the game is slow to create the light: it is added if it shows up in the next minute')

    def bind(self, obj, entity, name, spec, origin, angles):
        light = GameLight(obj.name, entity, name, spec)
        # A barn as spawned lights only a small hot spot without its shadow until it is moved once (even to where
        # it already is).
        if entity >= CLIENT_ONLY:
            light.moved(origin, angles)
            self.link.poses.client_move(entity, origin, angles)
            self[obj.name] = light
            self.link.demo_pulse()
            return light
        self.link.con.send(*light.commands(origin, angles))
        if self.link.poses:
            self.link.poses.track_light(entity)
        self.link.setpos_at = time.time()
        self.link.settle_console()
        self[obj.name] = light
        return light

    def remove(self, light):
        self.pop(light.obj_name, None)
        self.link.remove_entity(light.entity)

    def change_in_place(self, light, classname, keys):
        """Let the bridge change a client light's settings; False when it has to be spawned again instead. The
        first change of a session checks the game's fields are where the bridge expects them."""
        old_class, old_keys = light.spec
        if light.entity < CLIENT_ONLY:
            return self._change_by_input(light, classname, keys)
        # the bridge's fields are C_OmniLight2's: a rect keeps other things where the cone angles are
        if (not self.in_place or classname != old_class
                or classname != 'light_omni2'
                or keys.get('enabled') != old_keys.get('enabled')
                or {k: v for k, v in keys.items() if k not in LIGHT_STRUCT_KEYS}
                != {k: v for k, v in old_keys.items() if k not in LIGHT_STRUCT_KEYS}
                or float(keys['range']) < float(light.spawn_range)):
            return False
        try:
            checked = self.in_place == 'checked'
            self.link.poses.client_light(light.entity, light_struct(keys), None if checked else light_struct(old_keys))
            self.in_place = 'checked'
            return True
        except (ValueError, KeyError) as error:
            self.in_place = False
            print(f'Deadlock: lights change by respawning ({error})')
        except OSError:
            pass
        return False

    def _change_by_input(self, light, classname, keys):
        """Colour and brightness of a server light through its inputs; False when anything else changed too."""
        old_class, old_keys = light.spec
        changed = {k for k in keys.keys() | old_keys.keys() if keys.get(k) != old_keys.get(k)}
        if classname != old_class or not changed <= {'color', 'brightness'}:
            return False
        inputs = {'color': 'SetColor', 'brightness': 'SetBrightness'}
        self.link.con.send(*(f'ent_fire {light.entity} {inputs[k]} "{keys[k]}"' for k in sorted(changed)))
        self.inputs_sent = True
        return True

    def settled(self):
        """A moved light has been still long enough to be spawned again where it is now."""
        now = time.time()
        return any(light.moved_at is not None and now - light.moved_at >= LIGHT_SETTLE
                   for light in self.values())

    def remove_leftovers(self):
        """Lights an earlier Blender spawned and never removed."""
        for entity, classname, name in self.link.find_entities(LIGHT_NAME):
            if name.startswith(LIGHT_NAME) and classname.startswith('light_'):
                self.link.con.send(f'ent_remove {entity}')
