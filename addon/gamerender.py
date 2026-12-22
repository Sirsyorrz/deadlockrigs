# SPDX-License-Identifier: GPL-3.0-or-later
"""Deadlock as a Blender render engine (spike): the viewport's camera drives a running Deadlock and the game's frame
is drawn back into the viewport, with the scene's own meshes drawn solid on top. F12 renders the scene camera the
same way, from a full quality screenshot.

The game is an -insecure dev session with -netconport (worklog notes "Game capture"). Everything goes through its
console: no injected code yet, so frames come back as screenshot files (jpeg for the viewport, png for F12).

Camera facts measured on build 6861:
- Blender world = game units x 0.0254 turned -90 degrees about Z (built maps and rigs): Blender (x, y) =
  (game y, -game x). Checked on the hideout's playButtonFogandLight (ent_text vs the built map's light).
- With camera overrides on and every pivot/offset at 0, the camera sits exactly at the pawn's origin, so
  setpos_exact/setang_exact place it; noclip keeps it from falling. The camera is the player's own hero.
- citadel_camera_override_fov is the vertical FOV in degrees and clamps below 50. Narrower views are a centre crop
  of a 50 degree frame (lower resolution).
"""
import atexit
import json
import math
import mmap
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Quaternion, Vector

from . import collision, crypto, dof, gamelaunch, gamemodel, gamevolume, mapversions, matbake, modelgeo, uitext
from .riglight import MAP_COLLECTION_KEYS, MAP_OBJECT_KEYS

UNIT = 0.0254
GAME_FROM_BLENDER = Matrix.Diagonal((1 / UNIT, 1 / UNIT, 1 / UNIT, 1)) @ Matrix.Rotation(math.pi / 2, 4, 'Z')
BLENDER_FROM_GAME = GAME_FROM_BLENDER.inverted()
MIN_VFOV = 50.0
MAX_VFOV = 120.0
# Game units the camera may go to: past these the game kills the hero for leaving the play area. Probed on the
# hideout (x/y 14000 fine, 16200 out; z -3000 fine, -4500 out; 6000 fine, 8000 out), kept a little inside.
PLAY_AREA = ((-13500, 13500), (-13500, 13500), (-2800, 5500))
PORT = 29000
SETTLE = 0.06  # after a teleport, before the shot: the client needs a frame or two to catch up
# Camera sent to the x11grab stream showing it, at 1080p: console setang 65-105 ms, bridge 28-34 ms. A frame is
# paired with the last view sent at least this long before it arrived.
STREAM_LATENCY = 0.08
STREAM_LATENCY_BRIDGE = 0.025
SPAWNED = os.path.expanduser('~/.cache/dlr-game/spawned.json')  # models this Blender put in the game
SEND_INTERVAL = 1 / 60
FRAME = '.dlr_game_frame'
ENGINE_ID = 'DLR_DEADLOCK_GAME'
BRIDGE_PORT = 29001
# F12s at more pixels than the game window: the game draws at the output size. D3D11's texture limit per side; the
# video memory its render targets take per pixel (~107 bytes measured on the Hideout, 1080p -> 8K, 2026-12-06),
# kept to RENDER_MEMORY_SHARE of the budget. Without a budget (old driver) no more pixels than 8K.
RENDER_SIZE_MAX = 16384
RENDER_BYTES_PER_PIXEL = 128
RENDER_MEMORY_SHARE = 0.9
RENDER_PIXELS_UNKNOWN = 7680 * 4320
LIVE_FIND_FOR = 5.0  # s after an export to find its model's vertex buffer before giving up on live vertices
# a mesh whose faces changed with the frame on this many exports (geometry nodes, caches) is exported as a triangle
# soup from then on, which live vertices carry (gamemodel.export's soup)
SOUP_CHURN = 2
_BRIDGE_COMMAND = struct.Struct('<4sII3f3fff')
_BRIDGE_STATUS = struct.Struct('<4sIIIIii3f3fff96s')
# View B, the second live view (native/dlr_bridge/twoview.c): seq, flags (1: draw it), origin, angles, fov, aspect
_SECOND_VIEW = struct.Struct('<4sII3f3fff')
_SECOND_STATUS = struct.Struct('<4sIIiiIQ64s')  # state (0 off, 1 drawing, 2 unavailable), applied seq, size, frames
# Render size (native/dlr_bridge/resolution.c): state (1 available), override w h (0 = the window's), window w h,
# captured frame w h, video memory budget and use in MB (0 = unknown)
_RENDER_SIZE_STATUS = struct.Struct('<4s9I')
_POSE_HEAD = struct.Struct('<4sIIII64s')  # slot, entity index (0 = newest unclaimed by model), flags, count, model
_POSE_REPLY = struct.Struct('<4sIII3f96s')
_BIND_HEAD = struct.Struct('<4sIII')
_QUERY_HEAD = struct.Struct('<4sIIIIif3f96s')  # DLRQ: found, total, first, count, tickcount, curtime, origin, model
_BIND_BONE = struct.Struct('<8fi60s')
_CLIENT_HEAD = struct.Struct('<4sIII64s')  # request, op, entity index, classname
_CLIENT_REPLY = struct.Struct('<4sIIIi64s')  # request, state, available, entity index, message
CLIENT_ONLY = 0x4000  # entity indices from here on are the client's own (no server has them)
_TIME_REPLY = struct.Struct('<4sIIId')
_PAWNS_HEAD = struct.Struct('<ifI')
_PAWN_STATE = struct.Struct('<I3f3f100s')
UNTOUCHED = object()
_SETTING_HEAD = struct.Struct('<4sIIII')  # request, op (1 set, 2 read, 3 restore all), count
_SETTING = struct.Struct('<48sII4d')  # name, components, pad, values
_SETTING_REPLY = struct.Struct('<4sIII')  # request done, available, count; then count x _SETTING_RESULT
_SETTING_RESULT = struct.Struct('<iI4d')  # result (0 ok), cvar type, value now
GAME_DOF = 'r_citadel_depthoffield_'
# The game's own lens limits (the cvars clamp to them)
GAME_DOF_FOCUS_MAX = 10000.0
GAME_DOF_APERTURE_MAX = 3.0
GAME_DOF_SENSOR = (0.5, 3.0)
# Render layers: scene system classes (sc_showclasses) each layer draws. Classes not
# listed are hidden from every layer, so something new can't leak into one. Lights and probes draw nothing
# themselves but light the layer: kept in all of them (without, characters lose ~2% and effects most of their light).
LAYER_CLASSES = {
    'World': {'AggregateDesc', 'Default', 'MeshBuilderObject', 'ZipLineRopeSegment', 'InstancedMesh', 'Skybox',
              'projectedDecal', 'panorama_world_panel'},
    'Characters': {'SkinnedObject'},
    'Effects': {'ParticleSystem'},
}
LIGHTING_CLASSES = {'BarnLight', 'OmniLight', 'DirectionalLight', 'LightProbeVolume', 'EnvMap'}
# Not a class set: what the characters darken on the world (their shadows, drop shadows, contact shading), as the
# world with them over the world without. World x Shadows is the world as the Combined shows it. F12 only.
SHADOW_LAYER = 'Shadows'
RENDER_LAYERS = (*LAYER_CLASSES, SHADOW_LAYER)
# Each Character: one more Characters layer per rig, named this + the armature's name, drawn with only its entities.
CHARACTER_LAYER = 'Character '
SOLO_MAX = 64  # entities one bridge solo can keep
SHADOW_DARK = 1e-3  # world darker than this reads no shadow (the ratio is noise there)
# The map's sky is skinned too (Hideout: objects 40000+ units out): characters stop here.
CHARACTER_DEPTH_MAX = 32768.0
# Characters the full frame shows something nearer than are held out (Midtown's map has skinned props behind its
# walls); the slack covers a character that moved a little between the two captures.
HOLDOUT_SLACK = 0.03
HOLDOUT_SLACK_UNITS = 4.0
# Against a world-only frame (same poses, no character of its own to jitter against) the test can be this tight:
# feet a few units into a rug or floor are hidden as in the full frame. Depth noise between frames is ~4e-5.
WORLD_DEPTH_EPS = 1e-3
# Skinned objects up to this size (bounds, units) are characters: heroes, NPCs, animals, props; the skies are
# 50000+. The margin covers a character that moved between the capture and the sc_dumpworld right after it.
CHARACTER_BOX_MAX = 4096.0
CHARACTER_BOX_MARGIN = 16.0
# How far past a character's depth edge its alpha may reach: the game's outline round heroes is 1-2 px at 1080p.
CHARACTER_EDGE_PX = 2
# The game draws the outline round heroes only against the world (none in a characters-only frame): the Characters
# layer takes it from what the full frame darkens next to them, this wide at 1080p (2-3 px measured at 2160p).
OUTLINE_PX = 1.5
# The seasonal snow (cover and falling flakes, one switch) is drawn in every class: it stays in World and Shadows,
# and is off for the Characters and Effects frames. -1 = auto (citadel_seasonal_snow).
SNOW_CVAR = 'r_citadel_snow'
# Frames after a class flag change still carry the old scene for ~0.1 s (temporal history).
LAYER_SETTLE = 0.15
LAYER_CLASSES_REFRESH = 2.0


def _time_state(data):
    f = _TIME_REPLY.unpack(data[:_TIME_REPLY.size])
    game_time = struct.unpack_from('<f', data, _TIME_REPLY.size)[0] if len(data) >= _TIME_REPLY.size + 4 else -1.0
    # older bridges send 0 there (padding)
    lag = struct.unpack_from('<f', data, _TIME_REPLY.size + 4)[0] if len(data) >= _TIME_REPLY.size + 8 else 0.0
    return {'available': f[1], 'frozen': f[2], 'step_done': f[3], 'framerate': f[4], 'game_time': game_time,
            'particle_lag': lag}


# Pose slots by bridge status version (a game started by an older add-on keeps its old bridge until restarted).
POSE_SLOTS = {1: 32, 2: 256}
SETTINGS_VERSION = 3  # bridges from this status version change game settings (PoseChannel.settings)
# Replays: a timeline jump further ahead than this (game seconds) goes through demo_gototick instead of clock steps,
# and a seek is done once the game time is this close.
REPLAY_STEP_MAX = 4.0
REPLAY_TOLERANCE = 1e-3
# a seek gets to its time through the last REPLAY_PREROLL seconds in steps of REPLAY_RUN_STEP, like playback
REPLAY_PREROLL = 1.0
REPLAY_CREPT = 0.008  # half a 60 fps frame: a paused demo doesn't creep, a frame step back must not count as there
REPLAY_RUN_STEP = 1 / 30
CUT_FRAMES = 2  # a capture skips this many frames after its camera (see capture_stream)
PAWN_SLOT = 31  # holds the player's own hero folded away (the last slot of a version 1 bridge)
STALE_RAGDOLLS = 8  # pose slots a replay may use folding away ragdolls left over from before a seek
DEMO_PULSE = 0.15  # seconds a paused replay runs to draw a new client entity
DEMO_TICKS = 64  # a demo's ticks per second
PULSE_TICKS = 2  # ticks a pulse runs the clock over (a new entity isn't ready after one)
PULSE_PAST_TICK = 1e-3  # and this far past the last of them
# A puppet's entity follows its pose (the game culls a model by its entity's bounds) once the pose has moved this
# far, in game units.
FOLLOW_DISTANCE = 16.0
# Close enough to the pose that the model's bounds still cover it (a fresh spawn starts metres away).
ARRIVED = 48.0
# The server only sends entities near the player (puppets and map props far from the hidden hero are missing or
# half drawn): the hero follows the bridge camera once it is this far away (game units), and a capture right
# after a move waits PAWN_STREAM_IN seconds for the entities to arrive.
PAWN_FOLLOW = 512.0
PAWN_STREAM_IN = 0.5
# Between render frames the clock is frozen: this many server ticks stream the entities in instead (Midtown, hero
# moved 16000 units: puppet in at 3 ticks, patron crystal and beam by 8; worklog/scripts/game/tickstream.py)
PAWN_STREAM_TICKS = 8
SERVER_TICK = 1 / 64
SETPOS_NUDGE = 2.0  # a paused game ticks for a puppet's ent_setpos for this long at most
# A model without bones and no free pose slot moves by console only (ent_setpos/ent_setang, one server tick) and
# nothing reports when it got there.
PROP_SETTLE = 0.15
# A freshly spawned model (a re-exported Mesh in Game) is drawn ~1 s after its entity exists (model load).
PROP_DRAW_IN = 1.0
ORPHAN_WAIT = 120.0  # seconds a timed-out client create is watched for, to remove it once the game makes it
TOGGLE_SETTLE = 0.25  # an ent_fire TurnOff/TurnOn before a capture: seconds the running game gets to apply it
# A render-hidden entity also goes this far down (game units) for the capture: TurnOff stops its particles emitting,
# but live ones fade over their lifetime, and those riding its attachments go with it.
HIDDEN_DROP = 8000.0
MOTION_BLUR_STEPS = 8  # captures per blurred frame while EEVEE's Steps field is at its default 1
CONSOLE_NUDGES = 8  # server ticks a paused game gets for a console move or removal (a puppet's took ~7)
PROP_KEY = 'dlr_game_model'  # object property: the game model the game draws at that object
LIGHT_KEY = 'dlr_game_light'  # Object.dlr_game_light: the game draws a light at this Blender light
LIGHT_FOG_KEY = 'dlr_game_light_fog'  # Object.dlr_game_light_fog: how strongly that light lights the game's fog
MESH_KEY = 'dlr_game_mesh'  # Object.dlr_game_mesh (on by default): the game draws this object's mesh as a model
NPR_KEY = 'dlr_game_npr'  # Object.dlr_game_npr: that model's materials are lit like a hero's (NPR), not a prop's
# Object.dlr_game_rig_meshes (armatures, on by default): the rig's own meshes are drawn as models (face rig: shape
# keys, face bones, added mouth parts) and the hero model the rig poses is folded away
RIG_MESH_KEY = 'dlr_game_rig_meshes'
MESH_TYPES = {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}
# A changed mesh is exported again once it has been still this long: an edit or a drag would otherwise make a model
# (and a new entity) per step.
MESH_SETTLE = 0.4
# A shadowed game light keeps the shadow views of where it was spawned: moved, it shadows whatever is now further
# away than in those views (moved up, the floor under it goes dark). It is spawned again once it stops moving.
LIGHT_SETTLE = 0.3
# citadel_hud_visible 0 alone leaves the own health bar (shown once the hero leaves the Hideout's main room) and the
# health bars over units: photomode hides both, cl_drawhud 0 (cheat) the rest of the HUD layer. The game fades heroes
# near the camera (a long lens up close loses the hero); the near opacities at 1 turn that off.
# Photomode also hides the local hero, which in a replay is the one the spectator follows, and the game gives the
# spectator a hero again after a demo seek even with the auto-director off: replays use REPLAY_SETUP instead.
# fps_max 60: unfocused (engine_no_focus_sleep 0) and uncapped the game draws hundreds of frames a second nobody
# sees. Renders lose nothing: the bridge caps a frozen clock at 60 anyway (FROZEN_FPS).
SETUP_COMMON = ('fps_max 60', 'citadel_hud_visible 0', 'citadel_photomode_enabled 1', 'cl_drawhud 0', 'spec_autodirector 0',
                'citadel_camera_fade_viewed_near_opacity 1', 'citadel_camera_fade_other_near_opacity 1',
                'cl_hud_telemetry_frametime_show 0', 'cl_hud_telemetry_ping_show 0',
                'engine_no_focus_sleep 0', 'jpeg_quality 95')
# What of the map's life is in the game (the Game panel's Map menu). Each group: id, label, description, entity
# classes (ent_remove_all matches the class exactly; removing them doesn't end the match and drops no gold), console
# commands that stop it spawning and that let it spawn again. The Hideout has none of these. Static groups are placed
# by the map: removed, they only come back with a map reload. Timed ones respawn by themselves, so while they are
# off their classes are removed again every few seconds.
WORLD_GROUPS = (
    ('PATRONS', 'Patrons', 'The Hidden King and the Archmother, with their cores', ('npc_boss_tier3',
     'npc_boss_tier3core'), (), ()),
    ('WALKERS', 'Walkers', 'One per lane for each team', ('npc_boss_tier2',), (), ()),
    ('GUARDIANS', 'Lane Guardians', 'One per lane for each team', ('npc_trooper_boss',), (), ()),
    ('BASE_GUARDIANS', 'Base Guardians', 'At the base entrances, with the base sentries',
     ('npc_barrack_boss', 'npc_base_defense_sentry'), (), ()),
    ('MIDBOSS', 'Mid-boss', 'In its pit under the middle of the map', ('npc_super_neutral',), (), ()),
    ('TROOPERS', 'Troopers', 'The lane waves', ('npc_trooper',), ('citadel_trooper_spawn_enabled 0',),
     ('citadel_trooper_spawn_enabled 1',)),
    ('NEUTRALS', 'Neutral Camps', 'The jungle camps', ('npc_trooper_neutral',),
     ('citadel_neutral_spawn_enabled 0',), ('citadel_neutral_spawn_enabled 1',)),
    ('SINNERS', "Sinner's Sacrifice", "The Sinner's Sacrifice machines (they come with the neutral camps)",
     ('npc_neutral_sinners_sacrifice',), (), ()),
    ('RIFT', 'Rift', 'The rift that opens mid-match. Off by default: when it spawns, an offline session crashes '
     '(the game itself, without the add-on too)', ('citadel_item_koth_spawner', 'citadel_koth_cashin'),
     ('citadel_koth_enabled 0',), ('citadel_koth_enabled 1',)),
    ('LABELS', 'Floating Labels', "The Hideout's floating Play, Shop, News and other labels",
     ('point_clientui_world_panel',), (), ()),
    ('BUFFS', 'Buffs and Pickups', 'Power-up buffs, health and other pickups',
     ('citadel_item_pickup', 'citadel_item_pickup_rejuv', 'citadel_pickup_modifier', 'citadel_pickup_health'),
     ('citadel_powerup_spawn_enabled 0', 'citadel_pickup_spawner_enabled 0'),
     ('citadel_powerup_spawn_enabled 1', 'citadel_pickup_spawner_enabled 1')),
)
# The same groups by model path prefix, which the bridge hides (bones at scale 0) for as long as Blender is connected.
# A demo has no server for ent_remove_all, and the client won't remove networked entities itself. Paths as seen in
# a Midtown demo on client 6883 (trooper gibs and sinner's sacrifice pieces are client props under the same paths).
WORLD_MODELS = {
    'PATRONS': ('models/npc/patron_', 'models/npc/effigy_', 'models/npc/core_'),
    'WALKERS': ('models/npc/boss_tier_02_',),
    'GUARDIANS': ('models/npc/boss_tier_01_',),
    'BASE_GUARDIANS': ('models/props_endgame/t3_watcher/', 'models/npc/boss_defense/'),
    'MIDBOSS': ('models/npc/midboss/',),
    'TROOPERS': ('models/npc_units/troopers/', 'models/npc/trooper_zipline_container/'),
    'NEUTRALS': ('models/npc_units/neutral_', 'models/npc/neutral_drain_creature/'),
    'SINNERS': ('models/props_gameplay/sinners_sacrifice_vault/',),
}
WORLD_STATIC = {'PATRONS', 'WALKERS', 'GUARDIANS', 'BASE_GUARDIANS', 'MIDBOSS', 'LABELS'}
WORLD_DEFAULT_OFF = {'RIFT', 'LABELS'}
WORLD_PURGE_EVERY = 3.0
# The zipline cables aren't entities (ent_remove_all can't take them) but a scene class of their own, hidden with
# sc_setclassflags like the render layers do. Their own setting, not a WORLD_GROUPS entry: a new dlr_game_world
# flag would read as off in every saved file.
ZIPLINE_CLASSES = frozenset({'ZipLineRopeSegment'})
# The winter snow on every map (a render pass of its own, not in the map files; game 6913). Read on every connect:
# the game's own value is the season's. Forced off only for a session on a pre-season map version (maps.json
# "snow": false), whose map would otherwise be drawn with this season's snow.
SNOW_CVAR = 'citadel_seasonal_snow'
PIECES_EVERY = 0.5
NPC_NUDGES = 8
# Console camera (no bridge): the camera is the hero's own eye.
SETUP = (
    'citadel_camera_free_roam 0', 'noclip 1', 'citadel_camera_overrides_enabled 1',
    'citadel_camera_override_pivot_x_offset 0', 'citadel_camera_override_pivot_y_offset 0',
    'citadel_camera_override_pivot_z_offset 0', 'citadel_camera_override_x_offset 0',
    'citadel_camera_override_y_offset 0', 'citadel_camera_override_z_offset 0',
    'citadel_camera_override_x_worst_case_offset 0', 'citadel_camera_override_y_worst_case_offset 0',
    'citadel_camera_override_z_worst_case_offset 0', 'citadel_hud_visible 0', 'cl_hud_telemetry_frametime_show 0',
    'cl_hud_telemetry_ping_show 0', 'engine_no_focus_sleep 0', 'jpeg_quality 95', 'fps_max 60',
)
# What photomode hid, without it: health bars and names over units, the own health panel, the replay icon.
REPLAY_SETUP = ('citadel_photomode_enabled 0', 'citadel_unit_status_enabled 0', 'citadel_hud_hide_own_health 1',
                'citadel_hide_replay_hud 1')
# The cvars SETUP_COMMON, SETUP, REPLAY_SETUP and View.commands() change; Link.stop() puts back the values they had
# before.
RESTORED_CVARS = tuple(dict.fromkeys(c.split()[0] for c in SETUP_COMMON + SETUP + REPLAY_SETUP
                                     + ('citadel_camera_override_fov', 'r_nearz') if c.split()[0] != 'noclip'))
SAVED_CVARS = os.path.expanduser('~/.cache/dlr-game/cvars.json')

_HEADER = struct.Struct('!4sHIH')


_found_game = []


def _is_game(path):
    # Not just the folder: sessions create <game>/citadel/dlrigs_bridge wherever game_dir() pointed, so a wrong
    # guess once left an empty Deadlock/game in the default Steam library that matched ever after.
    return os.path.isfile(os.path.join(path, 'citadel', 'gameinfo.gi'))


def _steam_game_dir():
    """Deadlock in any Steam library (registry SteamPath, default folders, libraryfolders.vdf), cached."""
    if _found_game and _is_game(_found_game[0]):
        return _found_game[0]
    _found_game.clear()
    from . import tools_module
    try:
        libraries = tools_module('pipeline').steam_libraries()
    except Exception:  # noqa: BLE001 (tools/ missing or broken: the default folders below still work)
        libraries = []
    libraries += [os.path.expanduser(p) for p in ('~/.local/share/Steam', '~/.steam/steam',
                                                  'C:/Program Files (x86)/Steam')]
    for library in libraries:
        candidate = os.path.join(library, 'steamapps', 'common', 'Deadlock', 'game')
        if _is_game(candidate):
            _found_game.append(candidate)
            return candidate
    return None


def game_dir():
    given = os.environ.get('DLR_DEADLOCK_GAME')
    if given:
        return given
    try:
        prefs = bpy.context.preferences.addons[__package__].preferences
        if prefs.deadlock_dir:
            return os.path.join(bpy.path.abspath(prefs.deadlock_dir), 'game')
    except (KeyError, AttributeError, TypeError):
        pass
    return _steam_game_dir()


class Netcon:
    """VConsole2 client. A reader thread drains the socket (the game logs constantly and a full buffer would stall
    it) and keeps recent console lines for request().

    The game only serves one console client at a time, and drops commands sent before its connect handshake
    (the replay of its buffered log) is over: send() waits for that."""

    HANDSHAKE_END = 'End VConsole Buffered Messages'

    def __init__(self, port=PORT):
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=2.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(0.5)
        self.alive = True
        self.ready = threading.Event()
        self.lines = []
        self.received = 0  # lines ever appended; mark()/since() count from it
        self.watched = []  # (text, Event) from watch()
        self.lines_lock = threading.Lock()
        self.send_lock = threading.Lock()
        threading.Thread(target=self._drain, daemon=True).start()
        if not self.ready.wait(5.0):
            self.ready.set()

    def _drain(self):
        raw = bytearray()
        while self.alive:
            try:
                data = self.sock.recv(1 << 20)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            raw.extend(data)
            while len(raw) >= _HEADER.size:
                kind, _, length, _ = _HEADER.unpack_from(raw)
                if length < _HEADER.size or len(raw) < length:
                    break
                payload = bytes(raw[_HEADER.size:length])
                del raw[:length]
                if kind == b'PRNT' and len(payload) > 28:
                    text = payload[28:].rstrip(b'\x00').decode('utf-8', errors='replace')
                    if self.HANDSHAKE_END in text:
                        self.ready.set()
                    with self.lines_lock:
                        new = text.splitlines()
                        self.lines.extend(new)
                        self.received += len(new)
                        for watched, event in self.watched:
                            if any(watched in line for line in new):
                                event.set()
                        self.watched = [w for w in self.watched if not w[1].is_set()]
                        # Midtown can print hundreds of lines a second (shadow atlas, prediction): keep enough that a
                        # reply isn't pushed out before it is read.
                        del self.lines[:-4000]
        self.alive = False
        self.ready.set()

    def watch(self, text):
        """An Event set once a console line containing text is printed. Lines are checked as they arrive, so a
        busy console can't push one out before it is seen."""
        event = threading.Event()
        with self.lines_lock:
            self.watched.append((text, event))
        return event

    def mark(self):
        """A place in the console output: since(mark) is every line printed after it."""
        with self.lines_lock:
            return self.received

    def since(self, mark):
        # Callers on other threads (the stream thread's r_nearz, the main thread's ent_find) wait at once: nobody
        # clears the shared lines, or one waiter throws away another's reply.
        with self.lines_lock:
            count = min(self.received - mark, len(self.lines))
            return self.lines[len(self.lines) - count:] if count > 0 else []

    def request(self, command, starts_with, timeout=3.0):
        """Send command and return the first console line after it that starts with starts_with, or None."""
        mark = self.mark()
        self.send(command)
        end = time.time() + timeout
        while time.time() < end:
            for line in self.since(mark):
                if line.strip().startswith(starts_with):
                    return line.strip()
            time.sleep(0.02)
        return None

    def printed(self, *commands, timeout=3.0):
        """Run commands and return the console lines up to an echo sent after them (the game has run them all)."""
        marker = f'dlr_done_{random.getrandbits(32):08x}'
        mark = self.mark()
        self.send(*commands, f'echo {marker}')
        end = time.time() + timeout
        while time.time() < end:
            lines = [line.strip() for line in self.since(mark)]
            if marker in lines:
                return lines[:lines.index(marker)]
            time.sleep(0.01)
        raise TimeoutError(f'the game did not answer {commands[0]!r}')

    def read_cvars(self, names, timeout=2.0):
        """{name: value} of the cvars the game answers for ('name = value'); unknown or hidden ones are left out."""
        mark = self.mark()
        self.send(*names)
        values = {}
        end = time.time() + timeout
        while time.time() < end and len(values) < len(names):
            time.sleep(0.05)
            for line in self.since(mark):
                name, sep, value = line.strip().partition(' = ')
                if sep and name in names:
                    values[name] = value.strip()
        return values

    def send(self, *commands):
        self.ready.wait(5.0)
        packets = []
        for c in commands:
            payload = c.encode('utf-8') + b'\x00'
            packets.append(_HEADER.pack(b'CMND', 0x00D4, _HEADER.size + len(payload), 0) + payload)
        with self.send_lock:
            self.sock.sendall(b''.join(packets))

    def close(self):
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass


class View:
    """A game camera: position in game units, pitch/yaw/roll in degrees (Source convention: +pitch looks down),
    vertical FOV in degrees as asked of the game. turn: radians the Blender view is rolled against the game frame
    when the game can't roll (console path); the frame is then rotated back when it is resampled or drawn.
    needed: the vertical FOV the Blender view would take before clamping to MAX_VFOV."""
    __slots__ = ('pos', 'pitch', 'yaw', 'roll', 'vfov', 'turn', 'needed')

    def __init__(self, pos, pitch, yaw, vfov, roll=0.0, turn=0.0):
        self.pos, self.pitch, self.yaw, self.vfov, self.roll, self.turn = pos, pitch, yaw, vfov, roll, turn
        self.needed = vfov

    def too_wide(self):
        """A warning when the view is wider than the game draws (edges stretched from the frame's), else None."""
        if self.needed <= MAX_VFOV + 0.01:
            return None
        return (f'the camera is wider than the game draws ({self.needed:.0f} deg vertical, max {MAX_VFOV:.0f}): '
                'edges stretched')

    def close_to(self, other):
        def angle(a, b):
            return abs((a - b + 180) % 360 - 180)
        return (other is not None and max(abs(a - b) for a, b in zip(self.pos, other.pos)) < 0.05
                and abs(self.pitch - other.pitch) < 0.01 and angle(self.yaw, other.yaw) < 0.01
                and angle(self.roll, other.roll) < 0.01 and abs(self.turn - other.turn) < 1e-4
                and abs(self.vfov - other.vfov) < 0.01)

    def to_game(self, u, v):
        """Blender view tangent coordinates to the game frame's."""
        if not self.turn:
            return u, v
        c, s = math.cos(self.turn), math.sin(self.turn)
        return u * c - v * s, u * s + v * c

    def from_game(self, u, v):
        if not self.turn:
            return u, v
        c, s = math.cos(self.turn), math.sin(self.turn)
        return u * c + v * s, -u * s + v * c

    def inside(self):
        return all(lo <= v <= hi for v, (lo, hi) in zip(self.pos, PLAY_AREA))

    def commands(self):
        x, y, z = self.pos
        return (f'setpos_exact {x:.3f} {y:.3f} {z:.3f}', f'setang_exact {self.pitch:.4f} {self.yaw:.4f} 0',
                f'citadel_camera_override_fov {self.vfov:.3f}')


class Bridge:
    """The camera bridge DLL in the game (native/dlr_bridge): sets the main view's eye, angles and horizontal FOV
    each frame, independent of the hero. UDP on localhost; every packet is answered with the bridge's status."""

    def __init__(self, port=BRIDGE_PORT):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.5)
        self.addr = ('127.0.0.1', port)
        # The game keeps the last camera number it applied across Blender sessions: start above any earlier
        # session's (they send at most ~60 a second), so a frame tagged with an old number never passes for ours.
        self.seq = int(time.time() * 100) & 0x3fffffff
        self.lock = threading.Lock()
        self.size = (1920, 1080)

    def _exchange(self, packet):
        with self.lock:
            self.sock.sendto(packet, self.addr)
            data, _ = self.sock.recvfrom(4096)
        f = _BRIDGE_STATUS.unpack(data[:_BRIDGE_STATUS.size])
        status = {'version': f[1], 'state': f[2], 'views': f[3], 'applied': f[4], 'size': (f[5], f[6]),
                  'origin': f[7:10], 'angles': f[10:13], 'fov': f[13], 'message': f[15].split(b'\0')[0].decode(errors='replace')}
        if status['size'][1] > 0:
            self.size = status['size']
        return status

    def status(self):
        return self._exchange(b'ping')

    def _hfov(self, view):
        w, h = self.size
        return math.degrees(2 * math.atan(math.tan(math.radians(view.vfov) / 2) * w / h))

    def place(self, view):
        """Hand the main view to this camera; returns the sequence number the bridge acknowledges once applied."""
        self.seq += 1
        self._exchange(_BRIDGE_COMMAND.pack(b'DLRC', self.seq, 1, *view.pos, view.pitch, view.yaw, view.roll,
                                               self._hfov(view), 0.0))
        return self.seq

    def place_second(self, view):
        """View B, drawn in the same frames as the main view (None: stop drawing it). Returns (sequence number,
        status); a bridge without view B answers with its main status, read as unavailable."""
        self.seq += 1
        if view is None:
            packet = _SECOND_VIEW.pack(b'DLR2', self.seq, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        else:
            packet = _SECOND_VIEW.pack(b'DLR2', self.seq, 1, *view.pos, view.pitch, view.yaw, view.roll,
                                       self._hfov(view), 0.0)
        with self.lock:
            self.sock.sendto(packet, self.addr)
            data, _ = self.sock.recvfrom(4096)
        if data[:4] != b'DLR2' or len(data) < _SECOND_STATUS.size:
            return self.seq, {'state': 2, 'message': 'the camera bridge is older than two live views'}
        f = _SECOND_STATUS.unpack_from(data)
        return self.seq, {'state': f[1], 'applied': f[2], 'size': (f[3], f[4]), 'published': f[6],
                          'message': f[7].split(b'\0')[0].decode(errors='replace')}

    def render_size(self, size=None):
        """The size the game renders at: size (w, h) sets it, (0, 0) gives the window its own size back, None only
        asks. Returns the status, or None from a bridge without it."""
        packet = b'DLRR' + (struct.pack('<II', *size) if size is not None else b'')
        with self.lock:
            self.sock.sendto(packet, self.addr)
            data, _ = self.sock.recvfrom(4096)
        if data[:4] != b'DLRR' or len(data) < _RENDER_SIZE_STATUS.size:
            return None
        f = _RENDER_SIZE_STATUS.unpack_from(data)
        return {'state': f[1], 'size': f[2:4], 'window': f[4:6], 'frame': f[6:8], 'budget_mb': f[8],
                'usage_mb': f[9]}

    def wait_applied(self, seq, frames=3, timeout=2.0):
        """Until the game has drawn a few main views with the camera of this sequence number."""
        end = time.time() + timeout
        first = None
        while time.time() < end:
            status = self.status()
            if status['applied'] == seq:
                if first is None:
                    first = status['views']
                elif status['views'] - first >= frames:
                    return True
            time.sleep(0.005)
        return False

    def release(self):
        self.seq += 1
        try:
            self._exchange(_BRIDGE_COMMAND.pack(b'DLRC', self.seq, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        except OSError:
            pass

    def close(self):
        self.sock.close()


_REPLY_MAGIC = {b'DLRP': b'DLRE'}


class PoseChannel:
    """The bridge's pose slots: a slot binds a game model entity, and while Blender keeps talking to the bridge the
    game draws that entity with the world-space bone transforms last sent for it. Own socket: the camera's replies
    must not mix with these."""

    def __init__(self, port=BRIDGE_PORT):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.5)
        self.addr = ('127.0.0.1', port)
        self.lock = threading.Lock()
        # the bridge runs each request number once, and remembers the last few from earlier Blenders too
        self.client_request = random.getrandbits(32)
        # creates that timed out: the bridge still makes them, and nobody knows the index to remove them by
        self.orphans = []  # [(packet, give up at)]
        self.reaping = False
        self.rest = False  # sent with every clock packet: the frozen game draws few frames until the next step

    def _exchange(self, packet):
        with self.lock:
            # a reply that came after its request timed out (a long game frame: demo seeks) is not this one's
            self.sock.setblocking(False)
            try:
                while True:
                    self.sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                pass
            self.sock.settimeout(0.5)
            self.sock.sendto(packet, self.addr)
            while True:
                data = self.sock.recvfrom(65536)[0]
                if data[:4] == _REPLY_MAGIC.get(packet[:4], packet[:4]):
                    return data

    def pose(self, slot, model, pose=b'', count=0, entity=0, active=True, transform=False):
        """Bind the slot (to `entity`, or the newest unclaimed entity whose model path contains `model`) and set its
        pose (count x 32 bytes: pos xyz, scale, quat xyzw, game world space). transform: the one entry places the
        whole model (models without bones). Returns the bound entity or None."""
        flags = (1 if active and count else 0) | (2 if transform else 0)
        head = _POSE_HEAD.pack(b'DLRP', slot, entity, flags, count, model.encode()[:63])
        f = _POSE_REPLY.unpack(self._exchange(head + pose)[:_POSE_REPLY.size])
        if not f[1]:
            return None
        return {'entity': f[2], 'count': f[3], 'origin': f[4:7], 'model': f[7].split(b'\0')[0].decode()}

    def time(self, frozen, step=0, seconds=0.0, target=None):
        """Freeze the game clock, or with a new `step` number advance it once by `seconds` (exactly one game frame).
        target: step to this absolute game time instead (at most 1 s a frame). Returns the bridge's time state."""
        flags = (1 if target is not None else 0) | (2 if self.rest else 0)
        data = self._exchange(struct.pack('<4sIIfId', b'DLRT', 1 if frozen else 0, step, seconds, flags,
                                          target if target is not None else 0.0))
        return _time_state(data)

    def entities(self, model, pawns=False):
        """Indices of the game's entities whose model path contains `model`. pawns: also player pawns (in a demo
        every hero is one)."""
        packet = b'DLRL' + model.encode()[:63].ljust(64, b'\0')
        data = self._exchange(packet + struct.pack('<I', 1) if pawns else packet)
        count = struct.unpack_from('<I', data, 4)[0]
        return set(struct.unpack_from(f'<{count}I', data, 8))

    def pawns(self):
        """The game's tick count and every player pawn's entity index, origin, angles (pitch yaw roll) and model."""
        data = self._exchange(b'DLRS')
        tickcount, curtime, count = _PAWNS_HEAD.unpack_from(data, 4)
        pawns = []
        for i in range(count):
            f = _PAWN_STATE.unpack_from(data, 4 + _PAWNS_HEAD.size + i * _PAWN_STATE.size)
            pawns.append({'entity': f[0], 'origin': f[1:4], 'angles': f[4:7],
                          'model': f[7].split(b'\0')[0].decode(errors='replace')})
        return {'tickcount': tickcount, 'curtime': curtime, 'pawns': pawns}

    def _client(self, op, entity=0, classname='', body=b'', wait=True, timeout=15.0, message=False):
        if self.orphans and not self.reaping:
            self._reap_orphans()
        self.client_request = (self.client_request + 1) & 0xffffffff
        request = self.client_request
        packet = _CLIENT_HEAD.pack(b'DLRK', request, op, entity, classname.encode()[:63]) + body[:2048]
        end = time.time() + timeout
        while True:
            try:
                f = _CLIENT_REPLY.unpack_from(self._exchange(packet))
            except TimeoutError:
                f = None  # a long game frame (loading the model)
            if f is not None and not wait:
                return None
            if f is not None and f[1] == request and f[2] == 2:
                if f[4] < 0:
                    raise ValueError(f[5].split(b'\0')[0].decode(errors='replace') or 'the game refused it')
                return f[5] if message else f[4]
            if f is not None and not f[3] and f[2] != 1:
                raise ConnectionError('this bridge cannot make client entities (game update?)')
            if time.time() > end:
                if op == 1:
                    self.orphans.append((packet, time.time() + ORPHAN_WAIT))
                raise TimeoutError(f'the game did not make the {classname or "change"}')
            time.sleep(0.01)

    def _reap_orphans(self):
        """Remove the entities of timed-out creates once the game has made them (an effect left in the game
        draws until the map reloads). The same request number asks the bridge for that job's state."""
        self.reaping = True
        try:
            for orphan in list(self.orphans):
                packet, until = orphan
                try:
                    f = _CLIENT_REPLY.unpack_from(self._exchange(packet))
                except (OSError, struct.error):
                    f = None
                if f is not None and f[2] == 2:
                    self.orphans.remove(orphan)
                    if f[4] >= 0:
                        self.client_remove(f[4])
                elif time.time() > until:
                    self.orphans.remove(orphan)
        finally:
            self.reaping = False

    def client_spawn(self, classname, keys):
        """Create a client-only entity (a demo has no server for ent_create) from string keyvalues, loading what it
        uses; its entity index. It outlives demo seeks."""
        body = b''.join(f'{k}\0{v}\0'.encode() for k, v in keys.items()) + b'\0'
        return self._client(1, classname=classname, body=body)

    def client_remove(self, entity):
        self._client(2, entity, wait=False)

    def effect_age(self, entity):
        """Seconds a client info_particle_system's effect has run by the game's particle clock (pre_sim_time
        included). Bridges before it say "bad request" (ValueError)."""
        return struct.unpack_from('<f', self._client(6, entity, timeout=1.0, message=True))[0]

    def client_bodygroup(self, entity, group, choice):
        """Set a client-only model entity's bodygroup by name (choice in the vmdl's order). Bridges before it say
        "bad request" (ValueError)."""
        self._client(7, entity, body=struct.pack('<i', choice) + group.encode()[:200] + b'\0', timeout=2.0)

    def match_metadata(self, match_id):
        """The game coordinator's metadata answer for a match as {field number: value} (1 result, ...), or None while
        the game is still asking. Bridges before it refuse it (ValueError)."""
        try:
            raw = self._client(8, body=struct.pack('<Q', match_id), timeout=2.0, message=True)
        except ValueError as e:
            if str(e) == 'waiting':
                return None
            raise
        has, _size, *fields = struct.unpack_from('<II6I', raw)
        return {n + 1: v for n, v in enumerate(fields) if has >> n & 1}

    def hide_models(self, prefixes):
        """Have the game draw no model whose path starts with one of `prefixes` (except ones a slot binds); an empty
        list shows them again. Bridges without it don't answer (TimeoutError)."""
        packet = b'DLRN' + struct.pack('<I', len(prefixes)) + b''.join(p.encode()[:63].ljust(64, b'\0')
                                                                    for p in prefixes)
        return struct.unpack_from('<I', self._exchange(packet), 4)[0]

    def solo(self, entities):
        """Have the game draw only these entities' models (the rest folded to a point, put back after); an empty
        list shows them all again. Bridges without it don't answer (TimeoutError)."""
        entities = sorted(entities)[:SOLO_MAX]
        packet = b'DLRO' + struct.pack(f'<I{len(entities)}I', len(entities), *entities)
        return struct.unpack_from('<I', self._exchange(packet), 4)[0]

    def client_move(self, entity, origin, angles):
        """Place a client-only entity: game units, angles pitch yaw roll. Lands on the next game frame."""
        self._client(3, entity, body=struct.pack('<6f', *origin, *angles), wait=False)

    def settings(self, op, values=None, timeout=2.0):
        """Change game settings (cvars, the hidden ones too) through the bridge: op 1 sets `values` ({name: number or
        tuple}), 2 reads them, 3 puts back every one changed since the first change. The bridge keeps the user's
        values and puts them back by itself if Blender stops talking. Returns {name: (result, value)}, result 0 ok
        (-1 no such setting). Bridges before status version 3 don't answer (TimeoutError)."""
        values = values or {}
        self.client_request = (self.client_request + 1) & 0xffffffff or 1
        request = self.client_request
        body = b''
        for name, value in values.items():
            v = tuple(value) if isinstance(value, (tuple, list)) else (value,)
            body += _SETTING.pack(name.encode()[:47], len(v), 0, *(tuple(float(x) for x in v) + (0.0,) * (4 - len(v))))
        packet = _SETTING_HEAD.pack(b'DLRG', request, op, len(values), 0) + body
        end = time.time() + timeout
        while True:
            data = self._exchange(packet)
            _magic, done, _available, count = _SETTING_REPLY.unpack_from(data) if len(data) >= 16 else (b'', 0, 0, 0)
            if done == request:
                break
            if time.time() > end:
                raise TimeoutError('the game did not take the settings')
            time.sleep(0.003)
        out = {}
        for i, name in enumerate(values):
            if i < count:
                result, _type, *v = _SETTING_RESULT.unpack_from(data, _SETTING_REPLY.size + i * _SETTING_RESULT.size)
                out[name] = (result, v[0])
        return out

    def scene_clear(self, color=None):
        """Force the clear colour of the game's scene colour (linear HDR RGBA), None to stop: the white half of the
        render layers' black/white alpha pair. Returns (hook state: 0 not yet, 1 hooked, 2 no slot found, scene
        passes drawn with it so far). Bridges without it don't answer (TimeoutError)."""
        data = self._exchange(struct.pack('<4sI4f', b'DLRW', color is not None, *(color or (0.0,) * 4)))
        _magic, _enabled, state, _pad, forced = struct.unpack_from('<4sIIIQ', data)
        return state, forced

    def client_light(self, entity, want, was=None):
        """Change a client-only light_omni2's settings in place (light_struct packing). With was (what it has now)
        the bridge checks the game's fields hold that first and the call waits: ValueError if they don't."""
        body = (was if was is not None else bytes(_LIGHT_KEYS.size)) + want
        self._client(4, entity, body=body, wait=was is not None)

    def track_light(self, entity):
        """A light made with ent_create: while it casts shadows the bridge turns match maps' decal shadows off, as
        for its own client lights (their deferred lighting variant never samples the shadow atlas)."""
        self._client(5, entity, wait=False)

    def skeleton(self, slot, wait=2.0):
        """Bone names, parents and inverse binds (game model space) of the slot's model. A freshly bound slot has
        none until the game has set up the entity's skeleton once (next frame): waits up to `wait` seconds."""
        names, parents, inv_binds = [], [], []
        end = time.time() + wait
        while True:
            data = self._exchange(struct.pack('<4sII', b'DLRB', slot, len(names)))
            _, total, first, count = _BIND_HEAD.unpack(data[:_BIND_HEAD.size])
            if not total and not names and time.time() < end:
                time.sleep(0.05)
                continue
            if not total or first != len(names):
                raise ConnectionError('the bridge did not return the model skeleton')
            for i in range(count):
                f = _BIND_BONE.unpack_from(data, _BIND_HEAD.size + i * _BIND_BONE.size)
                inv_binds.append(f[:8])
                parents.append(f[8])
                names.append(f[9].split(b'\0')[0].decode())
            if len(names) >= total or not count:
                return names, parents, inv_binds

    def _query(self, entity, what):
        """DLRQ in chunks: (head dict, bytes of every bone's entry), or None when the entity has no model."""
        head, data = None, b''
        entry = 64 if what else 32
        while True:
            reply = self._exchange(struct.pack('<4sIII', b'DLRQ', entity, len(data) // entry, what))
            f = _QUERY_HEAD.unpack_from(reply)
            if not f[1]:
                return None
            if head is None:
                head = {'total': f[2], 'tickcount': f[5], 'curtime': f[6], 'origin': f[7:10],
                        'model': f[10].split(b'\0')[0].decode(errors='replace')}
            if f[3] != len(data) // entry or f[2] != head['total']:
                raise ConnectionError('the entity changed while its bones were read')
            data += reply[_QUERY_HEAD.size:_QUERY_HEAD.size + entry * f[4]]
            if len(data) // entry >= head['total'] or not f[4]:
                return head, data

    def entity_bones(self, entity):
        """The world-space bones (pos xyz, scale, quat xyzw, game units) the game last built for any model entity,
        ragdolls too, as a (count, 8) array, with the clock: {total, tickcount, curtime, origin, model, bones}. The
        game builds them only while the model is on screen. None: no such entity. Bridges before status version 4
        don't answer (TimeoutError)."""
        found = self._query(entity, 0)
        if found is None:
            return None
        head, data = found
        head['bones'] = np.frombuffer(data, dtype='<f4').reshape(-1, 8)
        return head

    def entity_skeleton(self, entity):
        """(names, parents) of any model entity's skeleton, or None."""
        found = self._query(entity, 1)
        if found is None:
            return None
        _head, data = found
        names, parents = [], []
        for i in range(len(data) // 64):
            parent, name = struct.unpack_from('<i60s', data, 64 * i)
            parents.append(parent)
            names.append(name.split(b'\0')[0].decode(errors='replace'))
        return names, parents

    def close(self):
        self.sock.close()


def _transform_matrix(t):
    """pos xyz, uniform scale, quat xyzw -> 4x4."""
    x, y, z, s, qx, qy, qz, qw = t
    m = Quaternion((qw, qx, qy, qz)).to_matrix().to_4x4() @ Matrix.Diagonal((s, s, s, 1))
    m.translation = (x, y, z)
    return m


class Puppet:
    """A game model entity posed from a Blender armature through a bridge pose slot.

    Rigs share the game's bone names, and their rest heads are the game bind positions in Blender's frame. Skinning
    agrees when each game bone's world transform is G * ArmatureWorld * Pose * Rest^-1 * K * Bind (K: game model
    space to Blender, G: Blender world to game world), so no per-bone axis convention is needed. Game bones the rig
    lacks follow their nearest ancestor it has."""

    def __init__(self, arm_name, slot, entity, model, names, parents, inv_binds, arm, skinned=False):
        self.arm_name, self.slot, self.entity, self.model = arm_name, slot, entity, model
        self.origin = None
        bones = arm.data.bones if arm.type == 'ARMATURE' else {}
        self.bones = []  # (blender bone name, Rest^-1 * K * Bind) per game bone
        # An exported skinned mesh (gamemodel) is in armature space, culled by its rest bounds about the entity: the
        # entity goes where the armature origin would be if it had carried the bones, not among the bones.
        self.binds = np.array([_transform_matrix(t).inverted().translation for t in inv_binds], np.float64) \
            if skinned else None
        for i, name in enumerate(names):
            own = i
            while own >= 0 and names[own] not in bones:
                own = parents[own]
            if own < 0:
                own_name, rest = None, Matrix.Identity(4)
            else:
                own_name = names[own]
                rest = bones[own_name].matrix_local.inverted()
            bind = _transform_matrix(inv_binds[i]).inverted()
            self.bones.append((own_name, rest @ BLENDER_FROM_GAME @ bind))
        index = {name: i for i, name in enumerate(names)}
        self.mesh_bones = _mesh_bones(arm, index) if bones else {}
        # the meshes the rig was built with (dlrig_part -> bones), to fold the ones the user deleted
        self.built_meshes = {part: {index[g] for g in groups if g in index}
                             for part, groups in arm.get('mesh_groups', {}).items()} if bones else {}
        self.bodygroups = {}  # group -> choice last sent
        self.turned_off = False
        self.render_only = not arm.visible_get()  # spawned for a render of a rig hidden in the viewport

    def changed_bodygroups(self, obj):
        """(group, choice) for the rig's bodygroup_<group> choices that changed (same choice order as the vmdl)."""
        out = []
        for key, value in obj.items():
            if not key.startswith('bodygroup_') or not isinstance(value, (int, float)):
                continue
            group, choice = key[len('bodygroup_'):], int(value)
            if self.bodygroups.get(group) != choice:
                self.bodygroups[group] = choice
                out.append((group, choice))
        return out

    def bodygroup_commands(self, obj):
        return [f'ent_fire {self.entity} SetBodygroup "{group},{choice}"'
                for group, choice in self.changed_bodygroups(obj)]

    def hidden_bones(self, depsgraph, render_hides):
        """Game bones that only carry meshes hidden in Blender's render (the Weapon/Pillow part toggles, bodygroup
        choices; during a render also a collection's Disable in Renders). The game model has no per-mesh switch, so
        those bones go to scale 0 and fold their meshes away. So do the bones of meshes the user deleted."""
        hidden, shown, present = set(), set(), set()
        for name, bones in self.mesh_bones.items():
            obj = bpy.data.objects.get(name)
            if obj is not None:
                present.add(obj.get('dlrig_part', name))
                off = obj.evaluated_get(depsgraph).hide_render or render_hides(name)
                (hidden if off else shown).update(bones)
        for part, bones in self.built_meshes.items():
            if part not in present:
                hidden.update(bones)
        return hidden - shown

    def render_hidden(self, render_hides):
        """The render leaves out every mesh of the rig (or the armature, when it has none left)."""
        names = [name for name in self.mesh_bones if name in bpy.data.objects] or [self.arm_name]
        return all(render_hides(name) for name in names)

    def pose(self, arm, hidden=()):
        """The packed pose of an evaluated armature, and a point to keep the entity at (game units). Bones in
        `hidden` (game bone indices) get scale 0."""
        world = GAME_FROM_BLENDER @ arm.matrix_world
        pose_bones = arm.pose.bones if arm.pose else {}
        cache = {}
        out = np.empty((len(self.bones), 8), np.float32)
        for i, (name, local) in enumerate(self.bones):
            moved = cache.get(name)
            if moved is None:
                moved = cache[name] = world @ (pose_bones[name].matrix if name else Matrix.Identity(4))
            m = moved @ local
            loc, rot, scale = m.decompose()
            out[i] = (*loc, (scale.x + scale.y + scale.z) / 3, rot.x, rot.y, rot.z, rot.w)
        if hidden:
            out[sorted(hidden), 3] = 0.0
        pos = out[:, :3]
        if self.binds is not None:
            to_world = np.array(GAME_FROM_BLENDER @ arm.matrix_world @ BLENDER_FROM_GAME)
            rest = self.binds @ to_world[:3, :3].T + to_world[:3, 3]
            shift = np.median(pos - rest, axis=0)
            return out.tobytes(), tuple(float(x) for x in to_world[:3, 3] + shift)
        # Near the feet, robust to stray helper bones (Abrams' muzzle_fx hangs metres below the floor in some clips).
        anchor = (float(np.median(pos[:, 0])), float(np.median(pos[:, 1])), float(np.percentile(pos[:, 2], 10)))
        return out.tobytes(), anchor


_MESH_BONES = {}


def _mesh_bones(arm, index):
    """Mesh object name -> indices of the game bones its vertices are weighted to, for the rig's own meshes (extra
    models are other game entities)."""
    out = {}
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.get('dlrig_extra') or obj.find_armature() != arm:
            continue
        mesh = obj.data
        key = (mesh.name, len(mesh.vertices), tuple(g.name for g in obj.vertex_groups))
        groups = _MESH_BONES.get(key)
        if groups is None:
            used = {g.group for v in mesh.vertices for g in v.groups if g.weight > 1e-4}
            groups = _MESH_BONES[key] = {obj.vertex_groups[i].name for i in used}
        out[obj.name] = {index[g] for g in groups if g in index}
    return out


def rig_models():
    """Every hero, form and NPC model the add-on has rigs for, with their extra models. A map only loads the models
    its match uses (The Doorman isn't in Midtown's), and a model spawned without being loaded has no skeleton."""
    from . import heroes
    models = set()
    for hero in heroes():
        models.add(hero.get('model'))
        models.update(extra.get('model') for extra in (hero.get('extra_models') or {}).values())
    return sorted(m for m in models if m)


def game_model_path(text):
    """'props/barrel_03', 'models\\props\\barrel_03.vmdl_c', ... -> 'models/props/barrel_03.vmdl'."""
    path = text.strip().replace('\\', '/').lower().lstrip('/')
    if path.endswith('.vmdl_c'):
        path = path[:-2]
    if not path:
        return ''
    if not path.endswith('.vmdl'):
        path += '.vmdl'
    return path if path.startswith('models/') else 'models/' + path


def map_part_objects(scene):
    """Objects of a built map, a cropped copy of it or its NPCs (riglight.other_objects' rule)."""
    found = set()
    for c in scene.collection.children_recursive:
        if any(k in c for k in MAP_COLLECTION_KEYS):
            found.update(o.name for o in c.all_objects)
    return found


def _in_map_collection(obj):
    scene = bpy.context.scene
    parents = {}
    for c in [scene.collection, *scene.collection.children_recursive]:
        for child in c.children:
            parents.setdefault(child.name, []).append(c)
    stack, seen = list(obj.users_collection), set()
    while stack:
        c = stack.pop()
        if c.name in seen:
            continue
        seen.add(c.name)
        if any(k in c for k in MAP_COLLECTION_KEYS):
            return True
        stack.extend(parents.get(c.name, ()))
    return False


def rig_own_mesh(obj, arm):
    """A mesh of the rig's game model (its body, gun, extras), which the game draws already, not one the user
    weighted or parented to the rig."""
    if obj.get('dlrig_mesh') or obj.get('dlrig_extra'):
        return True
    if arm.get('dlrig_meshes_marked'):
        return False
    # a rig added before its meshes were marked: its own meshes are the ones in its collection
    return any(obj.name in c.all_objects for c in arm.users_collection)


def rig_meshes_in_game(arm):
    """The rig's own meshes are drawn as our models, not its game hero model."""
    return arm is not None and bool(arm.get('dlrig')) and getattr(arm, RIG_MESH_KEY, True)


def wants_game_mesh(obj, map_parts=None):
    """Meshes are in the game by default, except what the game draws already (the built map with its masks, crops
    and NPCs, Deadlock rigs' own meshes unless rig_meshes_in_game, objects that name a game model), and particle
    effects: their cards are shaped by geometry nodes and shaders the game model can't carry (solid quads there).
    map_parts: map_part_objects(), when known."""
    if obj is None or obj.type not in MESH_TYPES or not getattr(obj, MESH_KEY, True) or 'dl_effect' in obj:
        return False
    if gamevolume.gas_domain(obj) is not None:  # drawn as a volume (Volume in Game) or not at all, never as a box
        return False
    if obj.get(PROP_KEY) or _is_map_object(obj) or any(k in obj for k in MAP_OBJECT_KEYS):
        return False
    if obj.name in map_parts if map_parts is not None else _in_map_collection(obj):
        return False
    arm = puppet_armature(obj)
    if arm is None or not arm.get('dlrig') or not rig_own_mesh(obj, arm):
        return True
    # part toggles (weapon, bodygroup choices) hide a rig's meshes from the render only
    return rig_meshes_in_game(arm) and kept(arm) and not obj.hide_render


def shown(obj):
    """The game draws it now: shown in the viewport or, during a render, in the render (which takes objects hidden
    in the viewport too, as Blender's own engines do)."""
    lk = _link
    if lk is not None and lk.render_shown is not None:
        return obj.name in lk.render_shown
    return obj.visible_get()


def kept(obj):
    """Stays in the game: one the render leaves out is turned off for it, one only the render shows leaves after."""
    return obj.visible_get() or shown(obj)


def rig_mesh_owner(obj):
    """The rig whose own mesh obj is, drawn as our model (rig_meshes_in_game), or None."""
    arm = puppet_armature(obj)
    if arm is not None and rig_meshes_in_game(arm) and rig_own_mesh(obj, arm):
        return arm
    return None


def prop_model(obj):
    """The game model an object stands for (its dlr_game_model property, or its exported mesh), or ''."""
    mesh = _link.meshes.get(obj.name) if _link and obj is not None else None
    if mesh is not None:
        return mesh.model
    value = obj.get(PROP_KEY) if obj is not None else None
    return game_model_path(value) if isinstance(value, str) else ''


_model_list = {}  # (vpk path, mtime) -> short model paths, e.g. 'props/barrel_03'
MODEL_SEARCH_MAX = 300


def game_models():
    """Every model in the game's main VPK, as short paths ('props/barrel_03'); [] when the game isn't found."""
    vpk = os.path.join(game_dir() or '', 'citadel', 'pak01_dir.vpk')
    try:
        key = (vpk, os.path.getmtime(vpk))
    except OSError:
        return []
    if key not in _model_list:
        try:
            paths = gamelaunch.vpk_paths(vpk, 'vmdl_c')
        except (OSError, ValueError) as e:
            gamelaunch.log(f'model list: {e}')
            paths = []
        _model_list.clear()
        _model_list[key] = sorted(p[len('models/'):-len('.vmdl_c')] for p in paths if p.startswith('models/'))
    return _model_list[key]


_hero_aliases = {}


def hero_aliases():
    """Hero name word -> the codenames model paths use ('holliday' -> {'astro'})."""
    if not _hero_aliases:
        import importlib
        try:
            heroes = importlib.import_module(__package__).heroes()
        except (ImportError, OSError, RuntimeError, ValueError):
            heroes = []
        for hero in heroes:
            code = hero.get('codename')
            if not code:
                continue
            name = hero['name'].lower()
            for word in [name.replace(' ', '')] + [w for w in name.split() if len(w) > 3]:
                if word != code:
                    _hero_aliases.setdefault(word, set()).add(code)
    return _hero_aliases


def search_game_models(text, limit=MODEL_SEARCH_MAX):
    """Models whose path holds every word of text (or a hero codename for it), file name matches first."""
    text = text.lower().replace('\\', '/').removesuffix('.vmdl_c').removesuffix('.vmdl').removeprefix('models/')
    words = text.replace('/', ' ').replace('_', ' ').split()
    aliases = hero_aliases()
    options = [{w} | aliases.get(w, set()) for w in words]
    hits = []
    for model in game_models():
        flat = model.replace('/', ' ').replace('_', ' ')
        if all(any(o in flat for o in opts) for opts in options):
            name = model.rsplit('/', 1)[-1].replace('_', ' ')
            hits.append((not all(any(o in name for o in opts) for opts in options), len(model), model))
    hits.sort()
    return [model for _, _, model in hits[:limit]]


def _shape_key_values(obj, depsgraph):
    """The object's shape key values as drivers and animation set them in this depsgraph (None: no keys)."""
    key = getattr(obj.data, 'shape_keys', None)
    if key is None:
        return None
    key = key.evaluated_get(depsgraph)
    values = np.empty(len(key.key_blocks), np.float32)
    key.key_blocks.foreach_get('value', values)
    return values.tobytes()


def dropped(pos):
    return (pos[0], pos[1], pos[2] - HIDDEN_DROP)


def scene_prop_models():
    return sorted({m for m in (prop_model(obj) for obj in bpy.data.objects) if m})


class GameMesh:
    """An object's own mesh, exported as a game model (gamemodel.export) and drawn by a GameProp."""

    def __init__(self, model, scale, skin=None, layout=None, slots=()):
        self.model, self.scale = model, scale
        # material per slot when exported: assigning another one is only a geometry update, which live vertices
        # would carry without the new material
        self.slots = slots
        # skinned (gamemodel.Skin's armature name): posed by the rig, scale is where it sits on the rig
        self.skin = skin
        self.changed_at = None  # when the mesh, its materials or its scale last changed, until exported again
        self.rebuild = False  # materials or scale changed, or the topology: only a new export carries that
        self.exported_at = time.time()
        # live vertices (VertexChannel): the model's vertex buffer in the game, the bytes in it, and the shape
        # key values they were made with
        self.layout = layout
        self.handle = None
        self.twins = ()  # more buffers holding the same vertices (written too: which one the game draws is unknown)
        self.checked = False  # a write was read back once (logged)
        self.current = layout.rows.tobytes() if layout is not None else b''
        self.keys = None
        self.stale = frozenset()  # buffers of its size from before the export: not this model's
        self.edited = False  # its mesh was edited since: live vertices read weights and tangents afresh
        self.frame = None  # the scene frame it was exported at
        self.churn = 0  # exports whose topology changed with the frame (SOUP_CHURN)


class GameProp:
    """A game model entity kept at a Blender object's transform (scale included). Models with bones take a pose slot
    and are posed rigidly like a puppet (exact, no server tick). Models without bones move by console too (bounds,
    collision, after Blender lets go), but a transform slot draws them at the object from the next frame on: the
    console move lands a server tick later and the client then interpolates to it."""

    def __init__(self, obj_name, entity, model, puppet=None):
        self.obj_name, self.entity, self.model, self.puppet = obj_name, entity, model, puppet
        self.transform_slot = None
        self.turned_off = False
        self.sent = None  # (pos, angles, scale) last sent by console
        self.origin = None
        self.unscaled = False  # an exported mesh: its scale is in the model, the entity isn't scaled
        self.spawn_scale = 1.0  # a client-only entity's modelscale
        self.skin = None  # a skinned mesh: the armature that poses it

    @property
    def slot(self):
        return self.puppet.slot if self.puppet else self.transform_slot

    def transform(self, obj, folded=False):
        """The object's game world transform as one pose entry: pos xyz, uniform scale, quat xyzw. folded: scale 0,
        HIDDEN_DROP down."""
        loc, rot, scale = (GAME_FROM_BLENDER @ self.world(obj) @ BLENDER_FROM_GAME).decompose()
        if folded:
            loc = dropped(loc)
        scale = 0.0 if folded else (scale.x + scale.y + scale.z) / 3
        return struct.pack('<8f', *loc, scale, rot.x, rot.y, rot.z, rot.w)

    def world(self, obj):
        if not self.unscaled:
            return obj.matrix_world
        m = obj.matrix_world.normalized()
        # a mirroring matrix_world: to_scale() is all negative, and the model has that baked in
        return m @ Matrix.Diagonal((-1, -1, -1, 1)) if m.determinant() < 0 else m

    def placement(self, obj):
        """Game position, angles (pitch, yaw, roll in degrees) and uniform scale of an evaluated object."""
        m = GAME_FROM_BLENDER @ self.world(obj) @ BLENDER_FROM_GAME
        loc, rot, scale = m.decompose()
        # Source angles: R = Rz(yaw) Ry(pitch) Rx(roll), Blender's XYZ euler order.
        roll, pitch, yaw = rot.to_euler('XYZ')
        return (tuple(loc), (math.degrees(pitch), math.degrees(yaw), math.degrees(roll)),
                (scale.x + scale.y + scale.z) / 3)

    def commands(self, obj, away=False):
        """Console commands that move the entity to the object (none when it hasn't moved). away: HIDDEN_DROP below."""
        pos, angles, scale = placement = self.placement(obj)
        if away:
            pos = dropped(pos)
            placement = pos, angles, scale
        old = self.sent
        out = []
        if old is None or math.dist(pos, old[0]) > 0.01:
            out.append('ent_setpos {} {:.3f} {:.3f} {:.3f}'.format(self.entity, *pos))
        if old is None or max(abs((a - b + 180) % 360 - 180) for a, b in zip(angles, old[1])) > 0.01:
            out.append('ent_setang {} {:.3f} {:.3f} {:.3f}'.format(self.entity, *angles))
        if (old is None and abs(scale - 1) > 1e-4) or (old is not None and abs(scale - old[2]) > 1e-4):
            out.append(f'ent_fire {self.entity} SetScale {scale:.4f}')
        self.sent = placement
        return out

    def client_move(self, obj):
        """For a client-only entity: (origin, angles) when it has to move, else None. Its scale is its spawn
        modelscale (a client entity has no SetScale input)."""
        pos, angles, scale = placement = self.placement(obj)
        old = self.sent
        self.sent = placement
        if old is None or math.dist(pos, old[0]) > 0.01 or max(
                abs((a - b + 180) % 360 - 180) for a, b in zip(angles, old[1])) > 0.01:
            return pos, angles
        return None


# Game light units (tools/map_environment.py, checked against the game's own lights): brightness is log2 of the
# intensity, 1 = a Blender light of LIGHT_WATTS seen from 100 units. The game reads only brightness (brightness_lumens
# is ignored when spawned).
LIGHT_REFERENCE = 100.0
LIGHT_WATTS = 4 * math.pi ** 2 * (UNIT * LIGHT_REFERENCE) ** 2
LIGHT_NAME = 'dlrlight'  # targetname prefix of the lights Blender spawns
PROP_NAME = 'dlrprop'  # and of its game models (Add Game Model)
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


class NotNearYet(TimeoutError):
    """The server made the prop but the client hasn't got it: it is outside the area the game draws, far from the
    game camera. It shows by itself once the view gets near; the panel lists it as waiting, not as an error."""


class LateSpawn:
    """A spawn that timed out: a prop (what = model, extra = entities of it before) or a light (what = targetname,
    extra = its (classname, keys))."""

    def __init__(self, kind, what, extra, name=None):
        self.kind, self.what, self.extra, self.name = kind, what, extra, name
        self.entity = None  # a prop the server has made but the client hasn't got (yet)
        self.origin = None  # where it was last sent to, meanwhile
        self.distance = None  # metres from the game camera, while it waits for the camera to come near
        self.until = time.time() + 60.0
        self.next_check = 0.0


_LIGHT_KEYS = struct.Struct('<4B4i8f')  # bridge.c struct LightKeys
# what light_struct carries: a change to any other key (the fog strength) spawns the light again
LIGHT_STRUCT_KEYS = {'color', 'colormode', 'directlight', 'castshadows', 'fog', 'brightness', 'skirt', 'size_params',
                     'range', 'inner_angle', 'outer_angle'}


def light_struct(keys):
    """light_entity keys as the bridge's struct LightKeys (what it can change in place)."""
    r, g, b = (int(v) for v in keys['color'].split())
    return _LIGHT_KEYS.pack(r, g, b, 255, int(keys['colormode']), int(keys['directlight']), int(keys['castshadows']),
                            int(keys['fog']), float(keys['brightness']), float(keys['skirt']),
                            *(float(v) for v in keys['size_params'].split()), float(keys['range']),
                            float(keys['inner_angle']), float(keys['outer_angle']))


class GameLight:
    """A runtime light entity kept at a Blender light. Moves go by console (ent_setpos/ent_setang, a server tick
    later); any other change (energy, colour, cone, shadows) spawns it again, or for a client-only light is made in
    place by the bridge."""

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


VOLUME_KEY = 'dlr_game_volume'  # Object.dlr_game_volume (smoke domains, VDB volumes): the game draws the volume
# Waiting for the bridge to take the last volume file before writing it again: in a render, then up to this long
# in the viewport before writing anyway (the game stopped drawing frames).
VOLUME_UPLOAD_WAIT = 3.0
VOLUME_STALE = 1.0


def _bake_state(obj):
    """Changes when a smoke domain is baked or freed, so a bake at the same frame is read again."""
    ds = gamevolume.gas_domain(obj)
    return None if ds is None else (ds.has_cache_baked_data, ds.cache_frame_pause_data, ds.cache_directory)


def wants_game_volume(obj):
    return getattr(obj, VOLUME_KEY, False) and gamevolume.is_volume_source(obj)


def volumes_path(port=BRIDGE_PORT):
    if sys.platform == 'win32':
        return os.path.join(tempfile.gettempdir(), f'dlr-volume-{port}')
    return f'/dev/shm/dlr-volume-{port}'


class VolumeChannel:
    """The bridge's volume pass: a file of 3D textures it uploads when told a new sequence number (DLRX), and draws
    into every frame until told mode 0."""

    REPLY = struct.Struct('<4s5I64s')

    def __init__(self, port=BRIDGE_PORT):
        self.addr = ('127.0.0.1', port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.path = volumes_path(port)
        self.seq = 0
        self.sent_at = 0.0

    def _ask(self, packet):
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recvfrom(4096)
        except (BlockingIOError, OSError):
            pass
        self.sock.settimeout(1.0)
        self.sock.sendto(packet, self.addr)
        _magic, mode, uploaded, count, frames, failed, message = self.REPLY.unpack_from(self.sock.recvfrom(4096)[0])
        return {'mode': mode, 'uploaded': uploaded, 'count': count, 'frames': frames, 'failed': failed,
                'message': message.split(b'\0')[0].decode(errors='replace')}

    def status(self, mode):
        return self._ask(struct.pack('<4sI', b'DLRX', mode))

    def taken(self):
        """The bridge uploaded the last file (or never had one)."""
        return self.seq == 0 or self.status(1)['uploaded'] == self.seq

    def send(self, volumes, near):
        seq = self.seq % 0xfffffff + 1
        path, size = gamevolume.write(self.path, volumes, seq)
        self.seq = seq
        self.sent_at = time.time()
        game_path = path if sys.platform == 'win32' else 'Z:' + path.replace('/', '\\')
        return self._ask(struct.pack('<4sIfIQ256s', b'DLRX', 1 if volumes else 0, near, seq, size,
                                     game_path.encode()[:255]))

    def wait(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            state = self.status(1)
            if state['uploaded'] == self.seq:
                return state
            time.sleep(0.02)
        return None

    def stop(self):
        try:
            self.status(0)
        except OSError:
            pass


EFFECT_KEY = 'dlr_game_effect'  # on a Clip/Ability Effect's holder (tools/rig_effects.game_effect)
EFFECT_NAME = 'dlrfx'  # targetname prefix of an effect's control point targets
EFFECT_ADDED_KEY = 'dlr_game_effect_added'  # an effect added on its own (gameeffects.py), not a rig's
EFFECT_REPLAY_KEY = 'dlr_replay_effect'  # an effect a replay bake recorded (replayfx.py), placed in the world
# Seconds a game effect's age may differ from the clip's when the timeline moves before it is fired again at the
# clip's age (pre_sim_time): playback at speed stays well inside, a scrub or a jump doesn't.
EFFECT_SLACK = 0.15
EFFECT_PULSES = 3  # pulses a paused demo gets at most to make a new effect's particle system
MAX_PULSE_LEAD = 0.5
EFFECT_TICKS = 2  # server ticks a render frame's clock steps after firing an effect, so it draws
# A frame where fewer of Blender's ID samples than this met the game depth is logged (game.log) and warned about.
CRYPTO_POOR_MATCH = 0.05
CRYPTO_LOG_OBJECTS = 8


def game_effect(holder):
    return holder.get(EFFECT_KEY) if holder is not None and holder.type == 'EMPTY' else None


class GameEffect:
    """A rig's Clip/Ability Effect fired in the game: a client info_particle_system at control point 0 and an
    info_particle_target per other control point, moved with the rig. Client-only entities, live and in replays."""

    def __init__(self, holder):
        data = holder[EFFECT_KEY].to_dict()
        self.obj_name, self.path = holder.name, data['path']
        self.first, self.last = data['first'], data['last']
        self.lead, self.fps = data.get('lead', 0.0), data.get('fps', 30.0)
        self.frames = np.asarray(data['frames'], np.float64)
        self.points = {int(k): np.asarray(v, np.float64).reshape(-1, 12)
                       for k, v in data['points'].items()}
        self.values = {int(k): tuple(v) for k, v in data['values'].items()}
        self.entity = None
        self.targets = {}  # cp -> client entity
        self.sent = {}  # cp -> (origin, angles)
        self.frame = None  # the latest scene frame it was synced at
        self.synced = None  # the scene frame of the last sync
        self.clock = None  # game time when it was fired
        self.fired_age = 0.0
        self.pulses = 0  # extra pulses a paused demo was given to make its particle system (Link._pulse_effects)
        self.measured = False  # its age was read after the pulse that made it (Link.pulse_lead)
        self.seen = False  # its particle system was there once

    def showing(self, frame):
        return self.first <= frame <= self.last + 1

    def age(self, frame):
        """Seconds the effect has run at the scene frame (the bake's clock)."""
        return self.lead + max(0.0, frame - self.first) / self.fps

    def clock_age(self, now):
        """The effect's age by the game clock (game time now), or None. Paused demos age particles by real time
        over pulses while the clock barely moves: only for bridges that can't read the age itself."""
        if self.clock is None or now is None:
            return None
        return self.fired_age + now - self.clock

    def out_of_step(self, frame, game_age, slack):
        """Whether the game's effect (game_age seconds old) has run longer or shorter than the clip at this frame."""
        return game_age is not None and abs(game_age - self.age(frame)) > slack

    def placements(self, holder, frame):
        """{cp: (origin, angles)} in the game's world at the scene frame (the nearest sample)."""
        k = min(int(np.searchsorted(self.frames, frame)), len(self.frames) - 1)
        if k and frame - self.frames[k - 1] < self.frames[k] - frame:
            k -= 1
        world = GAME_FROM_BLENDER @ holder.matrix_world
        turn = world.to_3x3().normalized()
        out = {}
        for cp, rows in self.points.items():
            row = rows[min(k, len(rows) - 1)]
            p = world @ (Vector(row[:3]) * UNIT)
            roll, pitch, yaw = (turn @ Matrix(row[3:].reshape(3, 3).tolist())).to_euler('XYZ')
            out[cp] = (tuple(p), (math.degrees(pitch), math.degrees(yaw), math.degrees(roll)))
        for cp, value in self.values.items():
            out[cp] = (value, (0.0, 0.0, 0.0))
        return out

    def moved(self, cp, origin, angles):
        old = self.sent.get(cp)
        self.sent[cp] = (origin, angles)
        return old is None or math.dist(origin, old[0]) > 0.01 or max(
            abs((a - b + 180) % 360 - 180) for a, b in zip(angles, old[1])) > 0.01


def _arm_model(arm):
    if arm.get('dlr_model'):
        return arm['dlr_model']
    from . import heroes
    slug = arm.get('dlrig')
    return next((h['model'] for h in heroes() if h['slug'] == slug), None)


def _built_with_mods(arm):
    """The rig was built from the hero's mods. Rigs from before dlr_mods: the hero's Include Mods setting now."""
    if 'dlr_mods' in arm:
        return bool(arm['dlr_mods'])
    from . import hero_mods, mods_on
    slug = arm.get('dlrig')
    return not arm.get('dlr_model') and mods_on(slug, bpy.context) and bool(hero_mods(slug, bpy.context))


def puppet_armature(obj):
    """The armature a selected object belongs to (itself, its Armature modifier's or its parent), or None."""
    if obj is None:
        return None
    if obj.type == 'ARMATURE':
        return obj
    found = obj.find_armature()
    if found:
        return found
    return obj.parent if obj.parent and obj.parent.type == 'ARMATURE' else None


def tangent_extents(proj):
    """The view's edges in tangent space (x / -z, y / -z): ((left, right), (bottom, top)). Blender's projection
    gives ndc = P00 * u - P02, so the edges are where that is -1 and 1 (handles lens shift and camera-view zoom)."""
    return (((-1 + proj[0][2]) / proj[0][0], (1 + proj[0][2]) / proj[0][0]),
            ((-1 + proj[1][2]) / proj[1][1], (1 + proj[1][2]) / proj[1][1]))


def game_view(cam_matrix, proj, game_aspect, min_vfov=MIN_VFOV, can_roll=True):
    """The game camera that covers a Blender view: same eye and direction, a vertical FOV wide enough that the
    game's centred frame (game_aspect) covers the whole view. can_roll False (console, no bridge): the game frame
    stays level, View.turn carries the roll and the FOV covers the rolled view's corners."""
    g = GAME_FROM_BLENDER @ cam_matrix
    right, up, back = (g.col[i].xyz.normalized() for i in range(3))
    fx, fy, fz = -back
    yaw = math.degrees(math.atan2(fy, fx))
    pitch = -math.degrees(math.asin(max(-1.0, min(1.0, fz))))
    # The camera's right against the unrolled one; Source's Rx(roll) turns right towards -up.
    level_right = Vector((math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0.0))
    level_up = level_right.cross(-back)
    turn = math.atan2(right.dot(level_up), right.dot(level_right))
    roll = 0.0
    if can_roll:
        roll, turn = -math.degrees(turn), 0.0
    (u0, u1), (v0, v1) = tangent_extents(proj)
    view = View(tuple(g.translation), pitch, yaw, 0.0, roll, turn)
    corners = [view.to_game(u, v) for u in (u0, u1) for v in (v0, v1)]
    need = max(max(abs(v), abs(u) / game_aspect) for u, v in corners)
    view.needed = math.degrees(2 * math.atan(need))
    view.vfov = min(MAX_VFOV, max(min_vfov, view.needed))
    return view


def blender_view(pos, pitch, yaw):
    """Blender camera matrix for a game camera (game units, degrees)."""
    to_blender = Matrix.Rotation(-math.pi / 2, 4, 'Z')
    rot = to_blender @ Euler((math.radians(90 - pitch), 0, math.radians(yaw - 90))).to_matrix().to_4x4()
    return Matrix.Translation((to_blender @ Vector(pos)) * UNIT) @ rot


HOST = '/run/host'
HOST_LOADER = HOST + '/usr/lib/ld-linux-x86-64.so.2'
HOST_LIBS = ('/usr/lib', '/usr/lib64', '/usr/lib/x86_64-linux-gnu', '/usr/lib/pulseaudio',
             '/usr/lib/x86_64-linux-gnu/pulseaudio')


def host_tool(name):
    """Command prefix for a host program, or None. Steam's Blender runs in Steam's runtime container
    (pressure-vessel), which has none of ffmpeg/xprop/xwininfo: there the host's own copy runs through the host's
    loader and libraries (mounted under /run/host)."""
    found = shutil.which(name)
    if found:
        return [found]
    if os.environ.get('container') == 'pressure-vessel' and os.path.exists(HOST_LOADER):
        for d in ('/usr/bin', '/bin', '/usr/local/bin'):
            path = HOST + d + '/' + name
            if os.path.exists(path):
                libs = ':'.join(HOST + lib for lib in HOST_LIBS if os.path.isdir(HOST + lib))
                return [HOST_LOADER, '--library-path', libs, path]
    return None


def _run_tool(name, *args, **kwargs):
    tool = host_tool(name)
    if tool is None:
        raise FileNotFoundError(name)
    return subprocess.run([*tool, *args], **kwargs)


def find_game_window():
    """X11 id of the game window (Proton runs it under XWayland), or None."""
    try:
        out = _run_tool('xprop', '-root', '_NET_CLIENT_LIST', capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for wid in out.split('#')[-1].replace(',', ' ').split():
        try:
            cls = _run_tool('xprop', '-id', wid, 'WM_CLASS', capture_output=True, text=True, timeout=2).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if 'steam_app_1422450' in cls:
            return wid
    return None


def screen_size():
    """The X desktop's size (all monitors side by side: only the height says much), or None."""
    if not os.environ.get('DISPLAY'):
        return None
    try:
        out = _run_tool('xprop', '-root', '_NET_DESKTOP_GEOMETRY', capture_output=True, text=True, timeout=2).stdout
        w, h = (int(v) for v in out.split('=')[1].split(','))
        return w, h
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def keep_window_below(wid):
    """Ask the window manager to keep the game window under every other window (EWMH _NET_WM_STATE_BELOW). The
    stream reads covered windows fine; a minimised one stops it (the game also drops to ~10 frames a second)."""
    import ctypes
    try:
        x = ctypes.CDLL('libX11.so.6')
    except OSError:
        return False
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XInternAtom.restype = ctypes.c_ulong
    x.XDefaultRootWindow.restype = ctypes.c_ulong

    class ClientMessage(ctypes.Structure):
        _fields_ = [('type', ctypes.c_int), ('serial', ctypes.c_ulong), ('send_event', ctypes.c_int),
                    ('display', ctypes.c_void_p), ('window', ctypes.c_ulong), ('message_type', ctypes.c_ulong),
                    ('format', ctypes.c_int), ('data', ctypes.c_long * 5)]

    class Event(ctypes.Union):
        _fields_ = [('xclient', ClientMessage), ('pad', ctypes.c_long * 24)]

    dpy = x.XOpenDisplay(None)
    if not dpy:
        return False
    dpy = ctypes.c_void_p(dpy)
    try:
        event = Event()
        m = event.xclient
        m.type, m.send_event, m.display, m.window, m.format = 33, 1, dpy, int(wid, 16), 32  # ClientMessage
        m.message_type = x.XInternAtom(dpy, b'_NET_WM_STATE', 0)
        m.data[0], m.data[1], m.data[3] = 1, x.XInternAtom(dpy, b'_NET_WM_STATE_BELOW', 0), 1  # add, from an app
        root = ctypes.c_ulong(x.XDefaultRootWindow(dpy))
        x.XSendEvent(dpy, root, 0, (1 << 20) | (1 << 19), ctypes.byref(event))  # SubstructureRedirect|Notify
        x.XFlush(dpy)
    finally:
        x.XCloseDisplay(dpy)
    return True


def _window_size(wid):
    try:
        out = _run_tool('xwininfo', '-id', wid, capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        out = ''
    size = {}
    for line in out.splitlines():
        key, _, value = line.strip().partition(':')
        if key in ('Width', 'Height'):
            size[key] = int(value)
    return (size['Width'], size['Height']) if len(size) == 2 else None


_CAPTURE_STATUS = struct.Struct('<4sIIIIIQQQ64s')
_DEPTH_STATUS = struct.Struct('<4sIIIIIQ64s')  # magic, state, done request, width, height, format, present, message
_DEPTH_HEADER = struct.Struct('<4sIIIIIIIIIQ')  # magic, version, seq, w, h, format, stride, camera seq, step, views,
#                                                 present; texels from DEPTH_DATA
DEPTH_DATA = 4096
NO_HDR = ('no HDR colour from the game: Scene Linear, Normal and Emission need a D3D11 session (the default) '
          'started by this add-on version')
# mat_fullbright debug views drawn into the HDR scene colour (build 6865, checked on the Hideout): 21 the shading
# normal (normal maps on) in world space as sRGB-encoded 0.5 n + 0.5, 24 the same without normal maps, 6 only what
# draws unlit and forward, 16 (13, 17-20, 25-39 alike) everything forward, lit (characters, translucents, effects).
# 8 and 22/23 are other encodings, 1 albedo, 2 lighting. The lighting cvars leave the lightmapped world lit but take
# all light off forward draws: 16 with EMISSION_CVARS is what forward draws emit (effects, translucent self-illum
# like Midtown's Archmother statue, which 6 misses); deferred self-illumination is in neither.
NORMAL_VIEW = 21
EMISSION_VIEW = 16
EMISSION_CVARS = {'r_directlighting': '0', 'r_indirectlighting': '0', 'r_rendersun': '0'}
# The scene pass's colour targets at the present (D3D11, build of 11-30): 0 HDR colour (R16G16B16A16), 1 normal +
# a character mask in alpha (R10G10B10A2), 2 an 8-bit copy of the lit colour, 3 roughness, bloom amount / 20,
# self-illumination / 10, metalness (R8G8B8A8), 4 lightmap UV (R16G16).
SELF_ILLUM_TARGET = 3
SELF_ILLUM_CHANNEL = 2
SELF_ILLUM_MIN = 0.5 / 255
# The game's near plane (r_nearz default) with an infinite reversed-Z projection: stored depth = NEAR_Z / view z.
# Measured through the depth copy against the hideout floor (r_nearz 10 scaled the fit exactly). The cvar reads -1
# (auto) until set; the link sets it to the Clip Start of the camera or view (Link.set_near).
NEAR_Z = 7.0
# The game takes r_nearz only from 1 up: below it (0.1-0.902 measured) the cvar reads back as set but frames are
# drawn with the auto near (faces cut ~13 cm out) and depth would decode with the wrong near.
NEAR_Z_MIN = 1.0
_FRAME_HEADER = struct.Struct('<IIIIIIIIQQQQ')  # seq, w, h, format, stride, camera seq, clock step, views, present,
                                                # data offset, capacity, time
_BGRA_FORMATS = (44, 50)  # VK_FORMAT_B8G8R8A8_UNORM / _SRGB
_RGBA_FORMATS = (37, 43)
_SRGB_TO_LINEAR = None


def srgb_to_linear(pixels):
    """uint8 sRGB values -> float32 linear, through a table (a pow over a 4K frame takes ~0.3 s)."""
    global _SRGB_TO_LINEAR
    if _SRGB_TO_LINEAR is None:
        c = np.arange(256, dtype=np.float64) / 255.0
        _SRGB_TO_LINEAR = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _SRGB_TO_LINEAR[pixels]


def frames_path(port=BRIDGE_PORT):
    if sys.platform == 'win32':
        return os.path.join(tempfile.gettempdir(), f'dlr-frames-{port}')
    return f'/dev/shm/dlr-frames-{port}'  # the same tmpfs in Steam's containers (game and Blender) and the host


_logged = set()


def _log_once(text):
    if text not in _logged:
        _logged.add(text)
        gamelaunch.log(text)


def verts_path(port=BRIDGE_PORT):
    if sys.platform == 'win32':
        return os.path.join(tempfile.gettempdir(), f'dlr-verts-{port}')
    return f'/dev/shm/dlr-verts-{port}'


class VerticesBusy(OSError):
    def __init__(self, taken):
        super().__init__('vertices: the game is busy')
        self.taken = taken  # writes before this index were done


class VertexChannel:
    """New vertices for models the game already loaded (live_vertices): the bridge knows every vertex buffer the
    renderer's allocator made since hook(), finds a model's by its exact size, and copies ranges of a shared file
    into it before the next frame. A model only qualifies when it loaded after hook()."""

    HOOK_TIMEOUT = 30.0  # the bridge scans the game's memory once
    COPIES = 64
    WAIT = 4.0  # the bridge waits up to 1 s for an earlier request's present, then 1 s for this one's

    def __init__(self, port=BRIDGE_PORT):
        self.addr = ('127.0.0.1', port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.lock = threading.Lock()
        # one upload at a time: the shared file holds a single batch until the bridge has copied it
        self.uploading = threading.Lock()
        self.path = verts_path(port)
        self.game_path = self.path if sys.platform == 'win32' else 'Z:' + self.path.replace('/', '\\')
        self.file = None
        self.map = None
        self.size = 0

    def _ask(self, packet, timeout=2.0):
        with self.lock:
            self.sock.setblocking(False)
            try:
                while True:
                    self.sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                pass
            self.sock.settimeout(timeout)
            self.sock.sendto(b'DLRV' + packet, self.addr)
            return self.sock.recvfrom(65536)[0]

    def hook(self):
        """Hook the allocator (once per game; again is harmless). False: this bridge or renderer can't."""
        data = self._ask(struct.pack('<IQ', 4, 0), self.HOOK_TIMEOUT)
        return len(data) >= 12 and struct.unpack_from('<I', data, 8)[0] > 0

    def buffers(self, size):
        """Handles of the vertex buffers of exactly `size` bytes."""
        data = self._ask(struct.pack('<IQQ', 1, size, 0))
        found = struct.unpack_from('<I', data, 4)[0]
        return struct.unpack_from(f'<{2 * found}Q', data, 12)[0::2]

    def find(self, size, expect, skip=()):
        """(the vertex buffers of exactly `size` bytes holding `expect`, checked at their start, middle and end;
        how many buffers have that size). skip: buffers that were there before the model was exported (an earlier
        model with the same vertices, which the game keeps loaded but no longer draws)."""
        handles = [h for h in self.buffers(size) if h not in skip]
        part = min(1024, len(expect))
        checks = sorted({0, (len(expect) - part) // 2, len(expect) - part})
        found = []
        for handle in handles:
            for at in checks:
                if self.read(handle, at, part) != expect[at:at + part]:
                    break
            else:
                found.append(handle)
        return found, len(handles)

    def read(self, handle, at, length):
        """Bytes of a buffer as the GPU has them (after earlier writes), or None."""
        reply = self._ask(struct.pack('<IQII', 3, handle, at, length), self.WAIT)
        state, got = struct.unpack_from('<II', reply, 4)
        return reply[12:12 + got] if state == 0 else None

    def _reserve(self, size):
        if self.map is not None and size <= self.size:
            return
        size = max(size, 2 * self.size, 1 << 22)
        if self.map is not None:
            self.map.close()
        if self.file is None:
            self.file = open(self.path, 'w+b')
        self.file.truncate(size)
        self.map = mmap.mmap(self.file.fileno(), size)
        self.size = size
        reply = self._ask(struct.pack('<IQ256s', 5, size, self.game_path.encode()[:255]))
        if struct.unpack_from('<I', reply, 4)[0] != 0:
            raise OSError('vertices: ' + reply[12:76].split(b'\0')[0].decode(errors='replace'))

    def upload(self, writes):
        """writes: [(handle, bytes)], each the whole buffer. Returns the handles the game no longer has.
        VerticesBusy: the game hasn't drawn since an earlier write, nothing of this batch or later ones was taken."""
        with self.uploading:
            return self._upload(writes)

    def _upload(self, writes):
        gone = []
        for start in range(0, len(writes), self.COPIES):
            batch = writes[start:start + self.COPIES]
            self._reserve(sum(len(b) for _, b in batch))
            ranges, at = [], 0
            for handle, data in batch:
                self.map[at:at + len(data)] = data
                ranges.append(struct.pack('<QIIQ', handle, 0, len(data), at))
                at += len(data)
            reply = self._ask(struct.pack('<II', 6, len(batch)) + b''.join(ranges), self.WAIT)
            state, skipped = struct.unpack_from('<II', reply, 4)
            if state == 3:
                raise VerticesBusy(start)
            if state == 1:
                # the bridge kept the bytes and copies them on the game's next present
                _log_once('vertices: the game took over a second to draw a frame, a write landed late')
                continue
            if state != 0 or skipped:
                # which ones: each that doesn't read back is gone (a model unloaded, or the allocator moved it)
                for handle, data in batch:
                    back = self._ask(struct.pack('<IQII', 3, handle, 0, min(256, len(data))))
                    if struct.unpack_from('<I', back, 4)[0] != 0:
                        gone.append(handle)
                if state != 0 and not gone:
                    raise OSError('vertices: ' + reply[12:76].split(b'\0')[0].decode(errors='replace'))
        return gone

    def close(self):
        if self.map is not None:
            self.map.close()
            self.map = None
        if self.file is not None:
            self.file.close()
            self.file = None
            try:
                os.remove(self.path)
            except OSError:
                pass
        self.sock.close()


class BridgeFrames:
    """The game's own frames: the bridge copies each presented image on the GPU into a shared file, tagged with
    the camera and clock step it shows. Exact pixels at the game's render size, no window grab, no guessed
    latency. Same interface as Stream (latest, seq, size, alive, stop); latest carries the tags as a 4th item."""
    bgr = True

    def __init__(self, port=BRIDGE_PORT):
        self.port = port
        self.path = frames_path(port)
        self.game_path = self.path if sys.platform == 'win32' else 'Z:' + self.path.replace('/', '\\')
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(1.0)
        self.map = None
        self.map_size = 0
        self.size = None
        self.error = ''
        self.cached = None
        self.pinged = 0.0
        self.last_status = None
        self.lock = threading.Lock()
        self.near_z = NEAR_Z  # r_nearz the frames are drawn with (Link.set_near)
        # The render job, the viewport timer and the stream thread all read the map: _open and stop close it.
        self.map_lock = threading.RLock()

    def request(self, want=True):
        packet = struct.pack('<4sI256s', b'DLRF', 1 if want else 0, self.game_path.encode()[:255])
        with self.lock:
            self.sock.sendto(packet, ('127.0.0.1', self.port))
            data = self.sock.recv(4096)
        f = _CAPTURE_STATUS.unpack(data[:_CAPTURE_STATUS.size])
        self.pinged = time.time()
        self.last_status = {'state': f[1], 'size': (f[2], f[3]), 'format': f[4], 'presents': f[6],
                            'copied': f[7], 'published': f[8], 'message': f[9].split(b'\0')[0].decode()}
        return self.last_status

    def start(self, timeout=6.0):
        # The first request makes the game rebuild its swapchain (the copy needs it made after the bridge loaded).
        end = time.time() + timeout
        status = self.request()
        while not status['published'] and time.time() < end:
            if status['state'] == 3:
                break
            time.sleep(0.05)
            status = self.request()
        if not status['published']:
            raise OSError(f"no frames from the bridge ({status['message'] or 'none published'})")
        self._open()
        if self.read() is None:
            raise OSError('the bridge frame file is unreadable')

    def _open(self):
        with self.map_lock:
            if self.map is not None:
                self.map.close()
                self.map = None
            with open(self.path, 'rb') as f:
                self.map_size = os.fstat(f.fileno()).st_size
                self.map = mmap.mmap(f.fileno(), self.map_size, prot=mmap.PROT_READ) \
                    if sys.platform != 'win32' else mmap.mmap(f.fileno(), self.map_size, access=mmap.ACCESS_READ)

    def _header(self):
        if struct.unpack_from('<Q', self.map, 16)[0] != self.map_size:
            self._open()  # the bridge grew the file for a bigger frame
        index = struct.unpack_from('<I', self.map, 8)[0]
        if index > 1:
            return None, None
        return index, _FRAME_HEADER.unpack_from(self.map, 64 + 64 * index)

    @property
    def seq(self):
        if self.map is None:
            return 0
        if time.time() - self.pinged > 1.0:
            self._ping()
        with self.map_lock:
            if self.map is None:
                return 0
            _, header = self._header()
        return header[8] if header else 0

    def _ping(self):
        try:
            self.request()
        except OSError:
            pass

    def read(self):
        """(bytes, arrival time, present number, tags) of the newest frame, copied out consistently."""
        with self.map_lock:
            if self.map is None:
                return None
            return self._read()

    def _read(self):
        for _ in range(50):
            index, header = self._header()
            if header is None:
                return None
            if self.cached and self.cached[2] == header[8]:
                return self.cached
            if header[0] & 1:
                time.sleep(0.001)
                continue
            _, w, h, fmt, stride, camera, step, views, present, offset, _, _ = header
            data = self.map[offset:offset + stride * h]
            if _FRAME_HEADER.unpack_from(self.map, 64 + 64 * index)[0] != header[0]:
                continue  # overwritten while copying
            if fmt not in _BGRA_FORMATS + _RGBA_FORMATS:
                self.error = f'unsupported game frame format {fmt}'
                return None
            self.bgr = fmt in _BGRA_FORMATS
            self.size = (w, h)
            self.cached = (data, time.time(), present, {'camera': camera, 'step': step, 'views': views})
            return self.cached
        return None

    @property
    def latest(self):
        if self.map is None:
            return None
        if time.time() - self.pinged > 1.0:
            self._ping()
        return self.read()

    @property
    def alive(self):
        if time.time() - self.pinged > 1.0:
            self._ping()
        status = self.last_status
        return bool(status) and status['state'] == 1 and os.path.exists(self.path)

    def wait(self, ok, timeout=3.0):
        """The first frame whose tags satisfy ok(tags)."""
        end = time.time() + timeout
        while time.time() < end:
            frame = self.latest
            if frame is not None and ok(frame[3]):
                return frame
            time.sleep(0.002)
        return None

    def depth(self, timeout=3.0, hdr=False, target=0):
        """One snapshot of the scene depth (the bridge copies it where the game copies it, mid-frame): view-axis
        distance in game units (inf for sky), rows bottom-up, and its tags. hdr: also the same frame's scene pass
        target (0 the HDR colour, SCENE_TARGETS), as scene_target reads it, returned third."""
        self.depth_request = (getattr(self, 'depth_request', int(time.time()) & 0xffffff) + 1) & 0xffffffff
        packet = struct.pack('<4sII', b'DLRD', self.depth_request, 1 | target << 8) if hdr else \
            struct.pack('<4sI', b'DLRD', self.depth_request)
        end = time.time() + timeout
        while True:
            with self.lock:
                self.sock.sendto(packet, ('127.0.0.1', self.port))
                try:
                    data = self.sock.recv(4096)
                except TimeoutError:
                    if hdr:  # a bridge from before the HDR snapshot doesn't answer the longer request
                        raise OSError(NO_HDR) from None
                    raise
            f = _DEPTH_STATUS.unpack(data[:_DEPTH_STATUS.size])
            if f[1] == 3:
                raise OSError('no game depth: ' + f[7].split(b'\0')[0].decode(errors='replace'))
            if f[1] == 0 and f[2] == self.depth_request:
                break
            if time.time() > end:
                raise TimeoutError('the game did not copy its depth')
            self._ping()  # keeps the bridge capturing (it stops a while after the last packet)
            time.sleep(0.01)
        with open(self.path + '-depth', 'rb') as file:
            data = file.read()
        _, _, seq, w, h, fmt, stride, camera, step, views, present = _DEPTH_HEADER.unpack_from(data)
        if seq & 1:
            raise OSError('the depth file was being written')
        raw = np.frombuffer(data, np.uint32, h * stride // 4, DEPTH_DATA).reshape(h, stride // 4)[::-1, :w]
        if fmt == 129:  # D24_UNORM_S8: depth in the low 24 bits
            stored = (raw & 0xffffff).astype(np.float32) * np.float32(1 / 0xffffff)
        else:
            stored = raw.view(np.float32)
        with np.errstate(divide='ignore'):
            z = np.where(stored > 0, np.float32(self.near_z) / stored, np.float32(np.inf))
        tags = {'camera': camera, 'step': step, 'views': views}
        if hdr:
            return z, tags, self.scene_target(present)
        return z, tags

    def scene_target(self, present):
        """The scene pass target the bridge took with the depth snapshot of this present, float RGBA, rows
        bottom-up: the HDR colour as the game's shaders wrote it (before exposure, bloom, vignette and the tonemap,
        alpha 1), others as their format stores them (unorm 0..1, sRGB ones undecoded)."""
        try:
            with open(self.path + '-hdr', 'rb') as file:
                data = file.read()
        except OSError:
            data = b''
        if len(data) < DEPTH_DATA or data[:4] != b'DLRH':
            raise OSError(NO_HDR)
        _, _, seq, w, h, fmt, stride, _camera, _step, _views, at = _DEPTH_HEADER.unpack_from(data)
        if at != present:
            raise OSError(NO_HDR)
        if seq & 1:
            raise OSError('the HDR colour file was being written')
        if len(data) < DEPTH_DATA + h * stride or stride < w * (8 if fmt in (9, 10, 11) else 4):
            raise OSError('the HDR colour file is cut short')
        rows = np.frombuffer(data, np.uint8, h * stride, DEPTH_DATA).reshape(h, stride)[::-1]
        rgba = decode_dxgi(rows, fmt, w)
        if fmt in (9, 10, 11):
            rgba[..., 3] = 1.0
        return rgba

    def stop(self):
        try:
            self.request(False)
        except OSError:
            pass
        with self.map_lock:
            if self.map is not None:
                self.map.close()
                self.map = None
        self.sock.close()


class SecondFrames(BridgeFrames):
    """View B's frames (<frame file>-b). The main BridgeFrames keeps the capture on: this one only reads."""

    def __init__(self, port=BRIDGE_PORT):
        super().__init__(port)
        self.path += '-b'
        self.stopped = False

    def request(self, want=True):
        return self.last_status

    def _ping(self):
        pass

    def read(self):
        with self.map_lock:
            if self.stopped:
                return None
            if self.map is None:
                try:
                    self._open()  # the bridge makes the file with view B's first frame
                except (OSError, ValueError):
                    return None
            return self._read()

    @property
    def latest(self):
        return self.read()

    @property
    def seq(self):
        frame = self.read()
        return frame[2] if frame else 0

    def stop(self):
        with self.map_lock:
            self.stopped = True
        super().stop()


class Stream:
    """The game window as a live stream: ffmpeg x11grab writes raw RGBX frames to a pipe, a thread keeps the
    latest. Frames stay bytes: the shader unpacks them, so no per-frame conversion on the CPU."""

    def __init__(self, wid):
        self.wid = wid
        self.size = None
        self.latest = None  # (bytes, arrival time, sequence)
        self.seq = 0
        self.bgr = False
        self.error = ''
        self.proc = None

    def start(self):
        self.size = _window_size(self.wid) or self._probe_size()
        w, h = self.size
        self.proc = subprocess.Popen(
            [*host_tool('ffmpeg'), '-loglevel', 'error', '-f', 'x11grab', '-draw_mouse', '0', '-framerate', '60',
             '-window_id', self.wid, '-i', os.environ.get('DISPLAY', ':0'), '-f', 'rawvideo', '-pix_fmt', 'rgb0',
             '-'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._read, args=(w * h * 4,), daemon=True).start()

    def _probe_size(self):
        out = subprocess.run(
            [*host_tool('ffmpeg'), '-loglevel', 'error', '-f', 'x11grab', '-window_id', self.wid, '-i',
             os.environ.get('DISPLAY', ':0'), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
            capture_output=True, timeout=10)
        # x11grab has no size query; one grey frame of the window has w * h bytes and games are 16:9.
        n = len(out.stdout)
        h = int(round(math.sqrt(n * 9 / 16)))
        if not n or n % h:
            raise OSError('could not read the game window: ' + out.stderr.decode(errors='replace').strip())
        return n // h, h

    def _read(self, n):
        pipe = self.proc.stdout
        while True:
            buf = pipe.read(n)
            if len(buf) < n:
                break
            self.seq += 1
            self.latest = (buf, time.time(), self.seq)
        err = self.proc.stderr.read().decode(errors='replace').strip() if self.proc.stderr else ''
        self.error = 'game window stream ended' + (f': {err}' if err else '')

    @property
    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


class Link:
    """One game connection. view_draw posts the wanted view; a worker thread places the game camera. The frame
    comes back as a live window stream when possible (X11/XWayland and ffmpeg), else as jpeg screenshots (latest
    view wins; views posted while a shot is in flight are skipped). F12 renders call capture() directly; the shot
    lock keeps them from interleaving with the viewport."""

    error = gamelaunch.LoggedText()

    def __init__(self, port=PORT, setup=(), launched=False):
        self.port = port
        self.launch_setup = tuple(setup)  # console commands for a session started from here (map)
        self.launched = launched  # the add-on started this game: its window may be kept below
        self.con = None
        self.error = ''
        self.wanted = None
        self.sent = None
        # The game's depth of field for the viewport: game_dof() settings or None (off); UNTOUCHED until the link
        # first changes the user's values. Renders hold it off (dof.py blurs F12 from the game's depth).
        self.wanted_dof = None
        self.sent_dof = UNTOUCHED
        self.dof_hold = False
        self.dof_unsupported = False  # a bridge older than SETTINGS_VERSION
        self.dof_lock = threading.Lock()
        # r_nearz in game units: the viewport's Clip Start (camera's through the camera), a render's camera's
        self.wanted_near = None
        self.near_z = None
        self.frame = None  # (path, View it was taken with, sequence)
        self.seq = 0
        self.timing = 0.0
        self.event = threading.Event()
        self.running = False
        self.outside = False
        self.lock = threading.Lock()
        # Reentrant: a render holds it across a capture and its depth/layer grabs (capture_stream takes it too),
        # so the viewport's view thread can't move the camera in between.
        self.shot_lock = threading.RLock()
        self.cache = os.path.join(bpy.app.tempdir or '/tmp', 'dlr_game_frames')
        self.stream = None
        self.bridge = None
        self.start_camera = None
        self.history = deque(maxlen=120)  # (time sent, View), for pairing stream frames with views
        self.poses = None
        self.pose_slots = POSE_SLOTS[1]
        self.verts = None  # VertexChannel: shape keys of game meshes without an export
        self.model_salt = f'{random.getrandbits(32):08x}'
        self.pending_verts = []  # (GameMesh, bytes) for _upload_verts
        # model -> (vertex buffer or None, its bytes) of models given live vertices: the game keeps a loaded model,
        # so the same model spawned again draws these, not its file's
        self.live_models = {}
        self.puppets = {}  # armature name -> Puppet
        self.props = {}  # object name -> GameProp
        self.meshes = {}  # object name -> GameMesh: objects whose own mesh is in the game
        self.lights = {}  # object name -> GameLight
        self.effects = {}  # effect holder name -> GameEffect
        self.effect_head_start = 0.0  # seconds younger effects are fired (retime_effects)
        self.effect_ages = True  # the bridge reads an effect's age (older ones say "bad request")
        self.pulse_lead = 0.0  # seconds a paused demo's pulse runs a new effect (_pulse_effects)
        self.effect_count = 0
        self.light_count = 0
        self.volume_channel = None  # VolumeChannel once a volume is in the game
        self.volume_key = None  # what the last volume file was made from
        self.prop_count = 0
        self.declined = set()  # rigs the user took out of the game, or that failed to spawn
        # During an F12 / animation render: names of the objects it shows. The rest stay in the game for the
        # viewport but are hidden from the captures (Disable in Renders).
        self.render_shown = None
        self.toggled_at = None  # last TurnOff/TurnOn sent, until a capture has given the game a tick for it
        self.late = {}  # object name -> LateSpawn: timed out, but the game may still create it
        self.render_frame = None  # last frame rendered while the game clock is frozen
        self.render_nudged = 0.0  # game seconds nudge(spawning) ticked on since the last render frame's advance
        self.render_size = None  # (w, h) the game draws at for a render; None: its window's size
        self.paused = False  # the user's Pause Game: the clock stays frozen outside renders too
        self.thawed_until = 0.0  # paused, but running until entities near the moved hero have streamed in
        self.setpos_at = 0.0
        self.spawned_at = 0.0
        self.stream_restarted = 0.0
        self.time_step = 0
        self.replay = None  # replay.Replay while a demo plays: the timeline picks the game time
        self.loaded_map = None  # the game's map when connected (a replay's from the console log), or None
        self.capturing = False  # ragdolls.CaptureJob steps the replay: the timeline doesn't drive it
        self.seek_lock = threading.Lock()  # renders and the timeline's seek thread both move a replay
        self.replay_hidden = {}  # replay hero entity -> pose slot folding it away
        self.replay_models = set()  # the replay's hero models: their entities that aren't pawns are ragdolls
        self.replay_stale = {}  # ragdoll entity left over from before a demo seek -> pose slot folding it away
        self.folded = {}  # (entity, slot) of the two above -> the bind it was folded with
        self.classes_hidden = set()  # scene classes a render layer (capture or viewport) has hidden
        self.classes_off = set()  # scene classes kept hidden whatever the layer (the Map menu's ziplines)
        self.classes_keep = None  # the keep of the last show_classes
        # The viewport's render layer (LAYER_CLASSES name, None = everything): the view thread hides the other
        # classes; renders hold it off (they show everything, then capture their own layers).
        self.wanted_layer = None
        self.sent_layer = None
        self.layer_classes_at = 0.0
        self.scene_clear_missing = False  # the bridge can't force the scene clear (no layer alpha pair)
        self.demo_paused = None  # the demo itself (demo_pause): a frozen clock alone still creeps on
        self.demo_pulse_until = 0.0  # paused, but running a moment so a new entity gets drawn
        self.replay_playing = False  # the timeline plays: the demo runs on its own clock, Blender follows
        # The viewport shows no stream frame set up before this bridge view number: a seek replays the demo from
        # its last full packet and steps through the preroll, all drawn, and that is a jump back and forth.
        self.frames_after = 0
        self.light_in_place = True  # True: untried, 'checked', False: the bridge can't (respawn instead)
        self.settle_nudges = 0
        self.frames_error = ''  # why the bridge's frame capture didn't start
        # Two Rendered viewports: region A (the one through the camera) drives the main view, region B a second
        # game view drawn in the same frames (bridge frames only). Region pointers, set by the frame timer.
        self.region_a = None
        self.region_b = None
        self.wanted_b = None
        self.sent_b = None  # the View the bridge draws as B, or None
        self.second = None  # SecondFrames
        self.second_error = ''
        self.history_b = deque(maxlen=120)  # (time sent, View, sequence) of view B
        self.pawn_at = None
        self.pawn_moved = 0.0
        self.world_off = set(WORLD_DEFAULT_OFF)  # WORLD_GROUPS kept out of the game
        self.snow = True  # False forces SNOW_CVAR off
        self.snow_default = None  # the game's SNOW_CVAR before the link changed it
        self.saved_cvars = {}  # RESTORED_CVARS as they were before the link changed them
        self.world_removed = set()  # static groups removed since the map loaded
        self.purged_at = 0.0
        self.pieces_at = 0.0

    @property
    def min_vfov(self):
        return 1.0 if self.bridge else MIN_VFOV

    @property
    def client_side(self):
        """A demo plays: there is no server, so models, rigs and lights are client-only entities the bridge makes."""
        return self.replay is not None

    def _remove_entity(self, entity):
        if entity >= CLIENT_ONLY:
            try:
                self.poses.client_remove(entity)
            except OSError:
                pass
        elif self.con and self.con.alive:
            self.con.send(f'ent_remove {entity}')
            self.settle_console()

    def allowed(self, view):
        # Only the console camera moves the hero (the game kills it outside the play area).
        return self.bridge is not None or view.inside()

    def follow(self, pos):
        """Move the hidden hero to the bridge camera when it has gone far (noclip: it floats there). Inside the play
        area only (the game kills a hero outside it). Returns how long entities still need to stream in."""
        if not (self.bridge and self.con) or self.replay is not None:
            # a demo sends the whole match to the client, and has no hero of its own to move
            return 0.0
        target = tuple(min(max(v, lo), hi) for v, (lo, hi) in zip(pos, PLAY_AREA))
        if self.pawn_at is None or math.dist(target, self.pawn_at) > PAWN_FOLLOW:
            commands = ['setpos_exact {:.1f} {:.1f} {:.1f}'.format(*target)]
            if self.pawn_at is None:
                commands.insert(0, 'noclip 1')
            self.con.send(*commands)
            self.pawn_at = target
            self.pawn_moved = time.time()
            if self.render_frame is not None and self.poses:
                # Between render frames: a thaw here ran the clock ~0.5 s of real time, so world and effects
                # jumped ahead at every far cut and every PAWN_FOLLOW a moving camera went (Discord 2026-12-19).
                # Server ticks stream entities in too; advance() takes them back off the next steps.
                self._step_ticks(PAWN_STREAM_TICKS)
                self.render_nudged += PAWN_STREAM_TICKS * SERVER_TICK
                self.pawn_moved -= PAWN_STREAM_IN
            elif self.paused:
                # Nothing streams in while the clock is frozen.
                self.thawed_until = self.pawn_moved + PAWN_STREAM_IN
                self._hold_clock()
        return self.streaming()

    def streaming(self):
        """Seconds until entities near the hero's last move have arrived."""
        return max(0.0, self.pawn_moved + PAWN_STREAM_IN - time.time())

    def follow_render(self, pos):
        """follow() for a render frame. True when the hero moved."""
        before = self.pawn_at
        self.follow(pos)
        return self.pawn_at != before

    def _place(self, view):
        if self.bridge:
            self.follow(view.pos)
            return self.bridge.place(view)
        self.con.send(*view.commands())
        return None

    def stream_view(self, arrived):
        """The view a stream frame that arrived at this time most likely shows."""
        chosen = None
        for sent, view, _ in list(self.history):
            if sent > arrived - (STREAM_LATENCY_BRIDGE if self.bridge else STREAM_LATENCY):
                break
            chosen = view
        if chosen is None and self.history:
            chosen = self.history[0][1]
        return chosen

    def tagged_view(self, camera_seq):
        """The view a bridge frame tagged with this camera sequence number shows."""
        chosen = None
        for _, view, seq in list(self.history):
            if seq is None or seq > camera_seq:
                break
            chosen = view
        if chosen is None and self.history:
            chosen = self.history[0][1]
        return chosen

    def game_camera(self):
        """Where the game camera is now: ((x, y, z), pitch, yaw) in game units and degrees, or None."""
        if self.bridge:
            try:
                status = self.bridge.status()
            except OSError:
                return None
            return tuple(status['origin']), status['angles'][0], status['angles'][1]
        line = self.con.request('getpos', 'setpos') if self.con else None
        if not line:
            return None
        try:
            pos_part, ang_part = line.split(';')[:2]
            pos = tuple(float(v) for v in pos_part.split()[1:4])
            pitch, yaw = (float(v) for v in ang_part.split()[1:3])
        except ValueError:
            return None
        return pos, pitch, yaw

    def start(self):
        if self.running:
            return
        os.makedirs(self.cache, exist_ok=True)
        self.con = Netcon(self.port)
        if self.launch_setup:
            self.con.send(*self.launch_setup)
            # The hero spawns before the camera and the stream start.
            time.sleep(2.0)
        bridge = Bridge()
        try:
            status = bridge.status()
            if status['state'] == 1:
                self.bridge = bridge
                self.pose_slots = POSE_SLOTS.get(status['version'], max(POSE_SLOTS.values()))
                self.dof_unsupported = status['version'] < SETTINGS_VERSION
        except OSError:
            pass
        if self.bridge is None:
            bridge.close()
        else:
            try:
                bridge.render_size((0, 0))  # a Blender that went away mid-render left its size
            except OSError:
                pass
            self.poses = PoseChannel()
            # before anything spawns: only models loaded after this can take live vertices
            verts = VertexChannel()
            try:
                if verts.hook():
                    self.verts = verts
            except OSError as error:
                gamelaunch.log(f'live vertices off: {error}')
            if self.verts is None:
                verts.close()
        if self.bridge is None and not self.launched:
            # The console camera rewrites the user's own camera and HUD settings: only in a game Blender started.
            self.con.close()
            self.con = None
            raise ConnectionRefusedError('this Deadlock was not started from Blender (no camera bridge): quit it '
                                         'and use Start Deadlock')
        self._save_cvars()
        # Read the game's own camera before taking it over (Connect jumps the viewports there).
        self.start_camera = self.game_camera()
        self.con.send(*SETUP_COMMON)
        self.set_world(self.world_off, initial=True)
        self.snow_default = self.con.read_cvars([SNOW_CVAR]).get(SNOW_CVAR)
        # a reconnect after a map reload reads the link's own "false": keep the value from the session's first one
        if _session is not None and self.launched:
            if getattr(_session, 'snow_default', None) is None:
                _session.snow_default = self.snow_default
            self.snow_default = _session.snow_default
        self.set_snow(self.snow)
        self.show_classes(None)
        if self.poses:
            self.remove_leftovers()
            self.remove_leftover_lights()
            self.hide_player()
        if self.bridge is None:
            self.con.send(*SETUP)
        if self.bridge:
            frames = BridgeFrames()
            try:
                frames.start()
                self.stream = frames
            except OSError as error:
                frames.stop()
                self.frames_error = str(error)
        wid = None
        if self.stream:
            wid = find_game_window() if os.environ.get('DISPLAY') and host_tool('xprop') else None
            if wid and self.launched:
                keep_window_below(wid)
            wid = None
        elif not os.environ.get('DISPLAY'):
            self.error = 'screenshot mode: no X display for the window stream'
        elif host_tool('ffmpeg') is None:
            self.error = 'screenshot mode: ffmpeg not found (install it for the live stream)'
        else:
            wid = find_game_window()
            if not wid:
                self.error = 'screenshot mode: game window not found (needs xprop)'
        if wid:
            stream = Stream(wid)
            try:
                stream.start()
                self.stream = stream
                if self.launched:
                    keep_window_below(wid)
            except (OSError, subprocess.SubprocessError) as error:
                self.error = f'screenshot mode: {error}'
        if self.stream is None and self.frames_error:
            # The panel shows the bridge's reason; the window stream is only a Linux fallback (on Windows there never
            # is an X display, so its message would hide the real cause).
            self.error = ''
        self._log_connect()
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._keepalive, daemon=True).start()

    def _log_connect(self):
        frames = type(self.stream).__name__ if self.stream else 'screenshots'
        status = ''
        if self.bridge:
            try:
                status = self.bridge.status()['message']
            except OSError as error:
                status = f'no status ({error})'
        gamelaunch.log(f'connected: {sys.platform}, Blender {bpy.app.version_string}, bridge '
                       f'{"yes: " + status if self.bridge else "no"}, frames {frames}, '
                       f'live vertices {"on" if self.verts else "off"}'
                       + (f' (bridge frames failed: {self.frames_error})' if self.frames_error else ''))
        if self.frames_error and game_dir():
            gamelaunch.log('bridge log:\n' + gamelaunch.bridge_log(game_dir()).strip())

    def _save_cvars(self):
        """Note the game's values of the cvars the link changes, so stop() can put them back. Several are archived:
        the game saves them on exit, and the user's next normal launch would keep the console camera and hidden
        HUD. Values noted by a link that never got to stop (Blender closed or crashed) are kept: they are the
        user's, the game's current ones may be the link's own."""
        try:
            with open(SAVED_CVARS, encoding='utf-8') as f:
                saved = json.load(f)
            missing = [name for name in RESTORED_CVARS if name not in saved]
            if saved and not missing:
                self.saved_cvars = saved
                return
            if saved:
                # noted by an older add-on that didn't change these yet: the game's values are still the user's
                saved.update(self.con.read_cvars(missing))
                self.saved_cvars = saved
                with open(SAVED_CVARS, 'w', encoding='utf-8') as f:
                    json.dump(saved, f)
                return
        except (OSError, ValueError):
            pass
        self.saved_cvars = self.con.read_cvars(RESTORED_CVARS)
        try:
            os.makedirs(os.path.dirname(SAVED_CVARS), exist_ok=True)
            with open(SAVED_CVARS, 'w', encoding='utf-8') as f:
                json.dump(self.saved_cvars, f)
        except OSError as error:
            gamelaunch.log(f'cvars not saved: {error}')

    def restore_cvars(self):
        if not self.snow and self.con and self.con.alive:
            try:
                self.set_snow(True)
            except OSError:
                pass
        if not (self.saved_cvars and self.con and self.con.alive):
            return
        saved = self.saved_cvars
        # Noted after an earlier session had already left the console camera on: put the hero's camera back.
        if gamelaunch.camera_stuck(saved.get('citadel_camera_overrides_enabled'),
                                   saved.get('citadel_camera_override_pivot_z_offset')):
            saved['citadel_camera_overrides_enabled'] = '0'
            gamelaunch.log('camera overrides were already on (pivot at the feet) before connecting: turned off')
        try:
            self.con.send(*(f'{name} {value}' for name, value in saved.items()))
        except OSError:
            return
        self.saved_cvars = {}
        try:
            os.remove(SAVED_CVARS)
        except OSError:
            pass

    def stop(self):
        with self.lock:
            self.running = False
            second, self.second = self.second, None
        self.event.set()
        if second:
            second.stop()
        if self.stream:
            self.stream.stop()
            self.stream = None
        had_puppets = bool(self.puppets or self.props or self.lights)
        # Not paused: removals land once the clock runs again below, no ticking per prop.
        self.paused = False
        self.remove_spawned()
        if self.poses:
            try:
                self.poses.pose(PAWN_SLOT, '', active=False)
            except OSError:
                pass
        self.paused = False
        self.thawed_until = 0.0
        self.release_time()
        self.restore_settings()
        self.classes_off = set()
        try:
            self.show_classes(None)
        except (OSError, TimeoutError):
            pass
        restoring = bool(self.saved_cvars)
        self.restore_cvars()
        if (had_puppets or restoring) and self.con:
            # Closing the console right after sending can drop the commands.
            time.sleep(0.3)
        if self.poses:
            self.poses.close()
            self.poses = None
        if self.verts:
            self.verts.close()
            self.verts = None
        if self.bridge:
            try:
                self.use_render_size(None)
            except OSError:
                pass
            if self.sent_b is not None:
                try:
                    self.bridge.place_second(None)
                except OSError:
                    pass
                self.sent_b = None
            self.bridge.release()
            self.bridge.close()
            self.bridge = None
        if self.con:
            self.con.close()
            self.con = None

    def add_puppet(self, arm):
        """Spawn the armature's game model and bind it to a free pose slot."""
        if not self.poses:
            raise ConnectionError('posing needs the bridge (start the session with --bridge)')
        model = _arm_model(arm)
        if not model:
            raise ValueError(f'{arm.name} is not a Deadlock rig (no game model known for it)')
        slot = self._free_slot()
        if slot is None:
            raise ValueError(f'all {self.pose_slots} pose slots are in use')
        try:
            entity = self._spawn(model)
        except TimeoutError:
            # prop_dynamic_create silently makes nothing for some precached models (Lady Geist on Windows,
            # breakables); prop_dynamic_override takes them. No origin: it lands where prop_dynamic_create puts it.
            entity = self._spawn(model, override=True)
        bound = self.poses.pose(slot, model, entity=entity, active=False)
        end = time.time() + 2.0
        while bound is not None and not bound['count'] and self.client_side and time.time() < end:
            # a paused demo has not set up the new entity's model yet
            self.demo_pulse()
            time.sleep(0.1)
            bound = self.poses.pose(slot, model, entity=entity, active=False)
        if bound is None:
            raise TimeoutError(f'the game did not spawn {model}')
        if not bound['count']:
            self._remove_entity(bound['entity'])
            raise ValueError('the map did not load this model: quit Deadlock and start it again from Blender '
                             '(Start Deadlock loads every rig\'s model)')
        names, parents, inv_binds = self.poses.skeleton(slot)
        puppet = Puppet(arm.name, slot, bound['entity'], model, names, parents, inv_binds, arm)
        self.puppets[arm.name] = puppet
        self._save_spawned()
        return puppet

    def _free_slot(self):
        used = ({p.slot for p in self.puppets.values()} | {p.slot for p in self.props.values()} | {PAWN_SLOT}
                | set(self.replay_hidden.values()) | set(self.replay_stale.values()))
        return next((i for i in range(self.pose_slots) if i not in used), None)

    def _spawn(self, model, override=False, late_for=None, origin=None, placement=None):
        """Create a prop_dynamic of the model; its entity index. override: prop_dynamic_override, which also takes
        models whose prop data says physics only (breakables: prop_dynamic_create silently makes nothing), named
        so the server can be asked for it, at origin (game units). placement: (origin, angles, scale) for a
        client-only prop, which is made at its final place and size."""
        if self.client_side:
            keys = {'model': model}
            if placement is not None:
                origin, angles, scale = placement
                keys['angles'] = '{:.3f} {:.3f} {:.3f}'.format(*angles)
                keys['modelscale'] = f'{scale:.4f}'
            if origin is not None:
                keys['origin'] = '{:.2f} {:.2f} {:.2f}'.format(*origin)
            # a client prop_dynamic of a physics-only model (barrel_03, every Mesh in Game model) never draws
            return self.poses.client_spawn('prop_dynamic_override', keys)
        if origin is not None:
            # the game only sends the client entities near the hero: one made far from it (connecting to a bake
            # away from the base) would wait out the whole spawn wait below and then some
            time.sleep(self.follow(tuple(origin)))
        before = self.poses.entities(model)
        name = None
        if override:
            self.prop_count += 1
            name = f'{PROP_NAME}{os.getpid()}_{self.prop_count}'
            keys = f'"model" "{model}" "targetname" "{name}"'
            if origin is not None:
                # Without an origin it lands where the hero looks, which can be far outside the area the game
                # sends to the client: the bridge (client side) then never sees it.
                keys += ' "origin" "{:.2f} {:.2f} {:.2f}"'.format(*origin)
            self.con.send(f'ent_create prop_dynamic_override {{{keys}}}')
        else:
            # prop_dynamic_create prepends models/ itself.
            self.con.send(f'prop_dynamic_create {model[len("models/"):] if model.startswith("models/") else model}')
        end = time.time() + 5.0
        while time.time() < end:
            # A paused game, or one frozen between render frames, only creates it on a server tick.
            self.nudge(spawning=True)
            time.sleep(0.1)
            new = self.poses.entities(model) - before
            if new:
                return max(new)
        if late_for:
            late = self.late[late_for] = LateSpawn('prop', model, before, name)
            late.entity = next((e for e, _, n in self.find_entities(name, 0.4) if n == name), None) if name else None
            if late.entity is not None:
                # The server made it, the client hasn't got it: it is outside the area the game draws (far from
                # the camera). It is taken on whenever it arrives.
                late.until = float('inf')
                raise NotNearYet(model)
            raise TimeoutError(f'the game is slow to create {os.path.basename(model)}: it is added if it shows up '
                               'in the next minute')
        if name and any(n == name for _, _, n in self.find_entities(name, 0.4)):
            raise TimeoutError(f'the game made {model} but the bridge does not see it')
        raise TimeoutError(f'the game did not spawn {model}')

    def spawn_origin(self, obj):
        """Where a prop's entity goes (game units): the object's origin, or for a skinned mesh its armature's (the
        model is in armature space)."""
        mesh = self.meshes.get(obj.name)
        arm = bpy.data.objects.get(mesh.skin) if mesh is not None and mesh.skin else None
        return GAME_FROM_BLENDER @ (arm or obj).matrix_world.translation

    def add_prop(self, obj):
        """Spawn the game model an object names (dlr_game_model) and keep it at the object."""
        if not self.poses:
            raise ConnectionError('game models need the bridge (start the session with --bridge)')
        model = prop_model(obj)
        mesh = self.meshes.get(obj.name)
        if mesh is not None and mesh.skin and self._free_slot() is None:
            # without a slot a skinned mesh would stand in its bind pose (T pose)
            raise ValueError(f'all {self.pose_slots} pose slots are in use')
        origin = self.spawn_origin(obj)
        placement = self._prop_placement(obj) if self.client_side else None
        entity = self._spawn(model, override=True, late_for=obj.name, origin=origin, placement=placement)
        return self._bind_prop(obj, model, entity, placement)

    def _prop_placement(self, obj):
        probe = GameProp(obj.name, 0, '')
        probe.unscaled = obj.name in self.meshes
        mesh = self.meshes.get(obj.name)
        if mesh is not None and mesh.skin:
            return self.spawn_origin(obj), (0.0, 0.0, 0.0), 1.0
        return probe.placement(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))

    def _bind_prop(self, obj, model, entity, placement=None):
        prop = GameProp(obj.name, entity, model)
        prop.unscaled = obj.name in self.meshes
        if placement is not None:
            prop.sent = placement
            prop.spawn_scale = placement[2]
        mesh = self.meshes.get(obj.name)
        prop.skin = mesh.skin if mesh and mesh.model == model else None
        poser = bpy.data.objects.get(prop.skin) if prop.skin else obj
        slot = self._free_slot()
        if slot is not None:
            bound = self.poses.pose(slot, model, entity=entity, active=False)
            # No bones: a static model, or one the map didn't load (the game draws ERROR then; nothing tells them
            # apart from here).
            if bound is not None and bound['count']:
                try:
                    names, parents, inv_binds = self.poses.skeleton(slot)
                    prop.puppet = Puppet(obj.name, slot, entity, model, names, parents, inv_binds, poser,
                                         skinned=prop.skin is not None)
                except ConnectionError:
                    # Attachments but no bones (the xmas gift box): placed whole like a static model.
                    pass
            # A client-only entity's scene object stops drawing for good once a transform slot places it: it moves
            # by SetAbsOrigin and is respawned for a new scale instead.
            if bound is not None and prop.puppet is None and entity < CLIENT_ONLY:
                prop.transform_slot = slot
        if entity >= CLIENT_ONLY:
            self.demo_pulse()  # a paused demo draws a new entity only after a tick
        self.props[obj.name] = prop
        self.spawned_at = time.time()
        self._save_spawned()
        return prop

    def _respawn_client_prop(self, prop, obj):
        """A client entity has no SetScale: a new one of the new size takes its place."""
        placement = prop.placement(obj)
        try:
            entity = self._spawn(prop.model, override=True, placement=placement)
        except (OSError, ValueError) as error:
            self.error = f'{prop.obj_name}: {error}'
            prop.spawn_scale = placement[2]
            return
        self._remove_entity(prop.entity)
        prop.entity, prop.sent, prop.spawn_scale = entity, placement, placement[2]
        self.demo_pulse()
        self._save_spawned()

    def remove_prop(self, prop):
        self.props.pop(prop.obj_name, None)
        if prop.slot is not None:
            try:
                self.poses.pose(prop.slot, prop.model, entity=prop.entity, active=False)
            except OSError:
                pass
        self._remove_entity(prop.entity)
        self._save_spawned()

    def rig_entities(self, scene, arm_name):
        """The game entities that draw a rig: its puppet and the props of objects on it (its meshes drawn as our
        models, things parented to it)."""
        entities = set()
        puppet = self.puppets.get(arm_name)
        if puppet is not None and puppet.entity:
            entities.add(puppet.entity)
        for obj_name, prop in self.props.items():
            obj = scene.objects.get(obj_name)
            arm = puppet_armature(obj)
            if prop.entity and arm is not None and arm.name == arm_name:
                entities.add(prop.entity)
        return entities

    def remove_spawned(self):
        if self.late and self.poses and self.con and self.con.alive:
            for late in self.late.values():
                late.next_check = 0.0
            self._check_late(None, keep=False)
        self.late.clear()
        for puppet in list(self.puppets.values()):
            self.remove_puppet(puppet)
        for prop in list(self.props.values()):
            self.remove_prop(prop)
        for light in list(self.lights.values()):
            self.remove_light(light)
        if self.volume_channel is not None:
            self.volume_channel.stop()
            self.volume_channel = None
            self.volume_key = None
        for effect in list(self.effects.values()):
            self.remove_effect(effect)
        # Called on the way out, when no frame timer may tick a paused game any more: give it the ticks here.
        while self.settle_nudges:
            self.tick_settle()
            time.sleep(0.05)

    def find_entities(self, text, wait=0.4):
        """ent_find: [(entity index, classname, targetname)] of entities whose class or name holds text."""
        mark = self.con.mark()
        self.con.send(f'ent_find {text}')
        time.sleep(wait)
        return self._found_entities(mark)

    def _found_entities(self, mark):
        """The ent_find replies among the console lines printed since mark."""
        found = []
        for line in self.con.since(mark):
            # '   'light_barn' : 'dlrlight3' (entindex 412)'
            parts = line.strip().split("'")
            if len(parts) >= 5 and '(entindex ' in parts[4]:
                try:
                    found.append((int(parts[4].split('(entindex ')[1].split(')')[0]), parts[1], parts[3]))
                except ValueError:
                    pass
        return found

    def add_light(self, obj, depsgraph):
        """Spawn the game light a Blender light (with dlr_game_light) stands for."""
        classname, keys, origin, angles = light_entity(obj.evaluated_get(depsgraph))
        self.light_count += 1
        name = f'{LIGHT_NAME}{os.getpid()}_{self.light_count}'
        values = {'targetname': name, 'origin': '{:.3f} {:.3f} {:.3f}'.format(*origin),
                  'angles': '{:.3f} {:.3f} {:.3f}'.format(*angles), **keys}
        if self.client_side:
            entity = self.poses.client_spawn(classname, values)
            return self._bind_light(obj, entity, name, (classname, keys), origin, angles)
        entity = self._server_spawn(classname, values)
        if entity is not None:
            return self._bind_light(obj, entity, name, (classname, keys), origin, angles)
        self.late[obj.name] = LateSpawn('light', name, (classname, keys))
        raise TimeoutError('the game is slow to create the light: it is added if it shows up in the next minute')

    def _server_spawn(self, classname, values, wait=5.0):
        """ent_create an entity from string keyvalues (with a unique targetname); its entity index, or None when
        the game hasn't made it in wait seconds."""
        name = values['targetname']
        mark = self.con.mark()
        self.con.send(f'ent_create {classname} {{' + ' '.join(f'"{k}" "{v}"' for k, v in values.items()) + '}')
        end = time.time() + wait
        asked = 0.0
        while time.time() < end:
            # A paused game, or one frozen between render frames, only creates it on a server tick.
            self.nudge(spawning=True)
            # A busy game can take longer than one poll to answer: ask again now and then, but keep the lines
            # (clearing them for each ask threw away late answers, and the entity then leaked).
            if time.time() - asked > 0.5:
                self.con.send(f'ent_find {name}')
                asked = time.time()
            time.sleep(0.1)
            found = [e for e, _, n in self._found_entities(mark) if n == name]
            if found:
                return found[0]
        return None

    def _bind_light(self, obj, entity, name, spec, origin, angles):
        light = GameLight(obj.name, entity, name, spec)
        # A barn as spawned lights only a small hot spot without its shadow until it is moved once (even to where
        # it already is).
        if entity >= CLIENT_ONLY:
            light.moved(origin, angles)
            self.poses.client_move(entity, origin, angles)
            self.lights[obj.name] = light
            self.demo_pulse()
            return light
        self.con.send(*light.commands(origin, angles))
        if self.poses:
            self.poses.track_light(entity)
        self.setpos_at = time.time()
        self.settle_console()
        self.lights[obj.name] = light
        return light

    def _check_late(self, depsgraph, keep=True):
        """Spawns that timed out: take them on when they show up (or remove them, if their object has changed or
        keep is off), so nothing the game made late is left behind."""
        now = time.time()
        for obj_name, late in list(self.late.items()):
            if now < late.next_check:
                continue
            late.next_check = now + 1.0
            obj = bpy.data.objects.get(obj_name)
            if late.entity is not None and not (keep and obj is not None and kept(obj)
                                                and prop_model(obj) == late.what):
                self.con.send(f'ent_remove {late.entity}')
                del self.late[obj_name]
                if keep and obj is not None:
                    # changed while waiting (a re-export, a bake that landed): left declined it never came back
                    self.declined.discard(obj_name)
                    obj.update_tag()
                continue
            if late.kind == 'prop' and late.entity is not None:
                present = late.entity in self.poses.entities(late.what)
                new = [late.entity] if present else []
                origin = tuple(round(v, 1) for v in self.spawn_origin(obj))
                if not present and origin != late.origin:
                    # keep it at the empty, so it is there when the camera gets near the empty
                    self.con.send('ent_setpos {} {} {} {}'.format(late.entity, *origin))
                    late.origin = origin
                if not present:
                    camera = self.game_camera()
                    late.distance = math.dist(camera[0], origin) * UNIT if camera else None
            elif late.kind == 'prop':
                known = {p.entity for p in self.props.values()}
                new = sorted(self.poses.entities(late.what) - late.extra - known)
                if not new and late.name:
                    late.entity = next((e for e, _, n in self.find_entities(late.name, 0.3) if n == late.name),
                                       None)
                    if late.entity is not None:
                        late.until = float('inf')
            else:
                new = [e for e, _, n in self.find_entities(late.what, 0.3) if n == late.what]
            if not new:
                if now > late.until or not keep:
                    # it may still show up after this: by name, so it doesn't stay in the game for good
                    name = late.what if late.kind == 'light' else late.name
                    if name:
                        self.con.send(f'ent_remove {name}')
                    del self.late[obj_name]
                continue
            del self.late[obj_name]
            taken = (keep and obj is not None and kept(obj) and obj_name not in self.props
                     and obj_name not in self.lights)
            if taken and late.kind == 'prop' and prop_model(obj) == late.what:
                self._bind_prop(obj, late.what, new[-1])
                new = new[:-1]
            elif taken and late.kind == 'light' and wants_game_light(obj):
                classname, keys, origin, angles = light_entity(obj.evaluated_get(depsgraph))
                if (classname, keys) == late.extra:
                    self._bind_light(obj, new[-1], late.what, late.extra, origin, angles)
                    new = new[:-1]
            else:
                taken = False
            for entity in new:
                self.con.send(f'ent_remove {entity}')
            if keep and obj is not None and not taken:
                # changed since: spawned again as it is now
                self.declined.discard(obj_name)
                obj.update_tag()
            if taken:
                self.declined.discard(obj_name)
                if self.error.startswith(obj_name + ':'):
                    self.error = ''
                obj.update_tag()

    def remove_light(self, light):
        self.lights.pop(light.obj_name, None)
        self._remove_entity(light.entity)

    def remove_leftover_lights(self):
        """Lights and game models an earlier Blender spawned and never removed."""
        for entity, classname, name in self.find_entities(LIGHT_NAME):
            if name.startswith(LIGHT_NAME) and classname.startswith('light_'):
                self.con.send(f'ent_remove {entity}')
        for entity, classname, name in self.find_entities(PROP_NAME):
            if name.startswith(PROP_NAME) and classname.startswith('prop_dynamic'):
                self.con.send(f'ent_remove {entity}')

    def _sync_effects(self, depsgraph):
        """Rig effects whose clip plays at this frame are fired in the game at the clip's age; they leave when it
        ends, and are fired again when the timeline jumps (the game's effect only runs forward, at the game's
        speed)."""
        scene = depsgraph.scene
        frame = scene.frame_current + scene.frame_subframe
        for effect in list(self.effects.values()):
            holder = bpy.data.objects.get(effect.obj_name)
            if game_effect(holder) is None or not self._effect_shown(holder) or not effect.showing(frame):
                self.remove_effect(effect)
                continue
            if frame != effect.synced and self.render_frame is None:
                # renders check after the clock is stopped (retime_effects)
                game_age = self.effect_game_age(effect)
                if (effect.out_of_step(frame, game_age, EFFECT_SLACK) if game_age is not None
                        else frame < effect.frame - 1):
                    self.remove_effect(effect)
                    continue
            effect.frame = max(effect.frame, frame)
            effect.synced = frame
        if not self.poses:
            return
        for inst in depsgraph.objects:
            holder = inst.original
            data = game_effect(holder)
            if (data is None or holder.name in self.effects or holder.name in self.declined
                    or not data['first'] <= frame <= data['last'] + 1 or not self._effect_shown(holder)):
                continue
            effect = GameEffect(holder)
            try:
                self.add_effect(effect, holder, frame)
            except (OSError, ValueError, TimeoutError) as error:
                self.remove_effect(effect)
                self.declined.add(holder.name)
                self.error = f'{holder.name}: {error}'

    def retime_effects(self, depsgraph, frame):
        """A render frame on the stopped clock: effects that have run longer or shorter than their clip are fired
        again at the clip's age."""
        if not self.effects or self.render_frame is None:
            return
        scene = depsgraph.scene
        fps = scene.render.fps / scene.render.fps_base
        late = [e for e in self.effects.values() if e.out_of_step(frame, self.effect_game_age(e), 0.5 / fps)]
        if not late:
            return
        for effect in late:
            self.remove_effect(effect)
        # a system made on the stopped clock draws nothing until the clock moves: fire it that much younger
        ticks = 0 if self.replay is not None else EFFECT_TICKS
        self.effect_head_start = ticks * SERVER_TICK
        try:
            self._sync_effects(depsgraph)
        finally:
            self.effect_head_start = 0.0
        self._step_ticks(ticks)
        self._send_effects(depsgraph)

    def effect_game_age(self, effect):
        """Seconds the game's effect has run, read from its particle system (the game clock's estimate on older
        bridges), or None."""
        if self.effect_ages and effect.entity is not None:
            try:
                age = self.poses.effect_age(effect.entity)
                effect.seen = True
                return age
            except ValueError as error:
                if 'bad request' in str(error):
                    self.effect_ages = False
                elif not effect.seen and self.demo_paused:
                    return None  # made on a later pulse (_pulse_effects)
                # else it played out (or isn't made yet, live): the clock tells whether the clip is past it
            except (OSError, TimeoutError, struct.error):
                return None
        return effect.clock_age(self.game_clock())

    def _pulse_effects(self):
        """After a paused demo's pulse: learn how much older than fired the pulse left new effects (pulse_lead), and
        pulse again for any whose particle system isn't made yet."""
        if not self.effect_ages:
            return
        for effect in list(self.effects.values()):
            if effect.entity is None or effect.measured:
                continue
            age = self.effect_game_age(effect)
            if age is not None:
                effect.measured = True
                if not effect.pulses:
                    self.pulse_lead = min(max(age - effect.fired_age, 0.0), MAX_PULSE_LEAD)
            elif effect.pulses < EFFECT_PULSES:
                effect.pulses += 1
                self.demo_pulse()

    def _particle_lag(self):
        """Seconds the bridge adds to the next clock step for the particles' sake (they sit out the frozen frames
        between steps), which a system made now would get on top of its own age."""
        frozen = self.render_frame is not None or (self.paused and not self.thawed_until)
        if not self.poses or self.replay is not None or not frozen:
            return 0.0
        try:
            return self.poses.time(True, self.time_step)['particle_lag']
        except OSError:
            return 0.0

    def game_clock(self):
        """The game's time in seconds (what its effects age by), or None."""
        try:
            return self.poses.pawns()['curtime']
        except (OSError, TimeoutError, struct.error):
            return None

    def _effect_shown(self, holder):
        if holder.get(EFFECT_ADDED_KEY) or holder.get(EFFECT_REPLAY_KEY):
            return kept(holder) and not self.render_hides(holder.name)
        arm = holder.parent
        return (arm is not None and kept(arm) and not self.render_hides(arm.name)
                and any(shown(ob) for ob in holder.children))

    def add_effect(self, effect, holder, frame):
        effect.frame = effect.synced = frame
        self.effects[effect.obj_name] = effect
        placed = effect.placements(holder, frame)
        keys = {'effect_name': effect.path, 'start_active': '1'}
        age = max(0.0, effect.age(frame) - self.effect_head_start)
        if self.demo_paused:
            age = max(0.0, age - self.pulse_lead)  # the pulse that makes its particle system runs it a little
        age = max(0.0, age - self._particle_lag())
        if age > 0.0:
            keys['pre_sim_time'] = f'{age:.4f}'
        for cp in sorted(placed):
            origin, angles = placed[cp]
            effect.moved(cp, origin, angles)
            at = {'origin': '{:.3f} {:.3f} {:.3f}'.format(*origin), 'angles': '{:.3f} {:.3f} {:.3f}'.format(*angles)}
            if cp == 0:
                keys.update(at)
                continue
            self.effect_count += 1
            name = f'{EFFECT_NAME}{os.getpid()}_{self.effect_count}'
            effect.targets[cp] = self.poses.client_spawn('info_particle_target', {'targetname': name, **at})
            keys[f'cpoint{cp}'] = name
        effect.entity = self.poses.client_spawn('info_particle_system', keys)
        effect.clock, effect.fired_age = self.game_clock(), age
        self.demo_pulse()

    def remove_effect(self, effect):
        self.effects.pop(effect.obj_name, None)
        for entity in [effect.entity, *effect.targets.values()]:
            if entity is not None:
                self._remove_entity(entity)
        effect.entity = None
        effect.targets = {}

    def _send_effects(self, depsgraph):
        scene = depsgraph.scene
        frame = scene.frame_current + scene.frame_subframe
        for effect in list(self.effects.values()):
            holder = bpy.data.objects.get(effect.obj_name)
            if holder is None or effect.entity is None:
                self.remove_effect(effect)
                continue
            for cp, (origin, angles) in effect.placements(holder.evaluated_get(depsgraph), frame).items():
                entity = effect.entity if cp == 0 else effect.targets.get(cp)
                if entity is not None and effect.moved(cp, origin, angles):
                    self.poses.client_move(entity, origin, angles)

    def _sync_lights(self, depsgraph):
        """Visible Blender lights with dlr_game_light are in the game; hidden or unmarked ones leave it. One the
        render leaves out stays, turned off (_send_lights)."""
        for light in list(self.lights.values()):
            obj = bpy.data.objects.get(light.obj_name)
            if obj is None or not wants_game_light(obj) or not kept(obj):
                self.remove_light(light)
        for inst in depsgraph.objects:
            obj = inst.original
            if (obj.name in self.lights or obj.name in self.declined or not wants_game_light(obj)
                    or not shown(obj)):
                continue
            if obj.data.type not in GAME_LIGHT_TYPES:
                self.declined.add(obj.name)
                self.error = f'{obj.name}: only spot, point and area lights go to the game'
                continue
            try:
                self.add_light(obj, depsgraph)
            except (OSError, ValueError) as error:
                self.declined.add(obj.name)
                self.error = f'{obj.name}: {error}'

    def _send_lights(self, depsgraph):
        """Move the game lights to their Blender lights; a light whose settings changed is spawned again."""
        moved = False
        for light in list(self.lights.values()):
            obj = bpy.data.objects.get(light.obj_name)
            if obj is None or obj.type != 'LIGHT':
                self.remove_light(light)
                continue
            off = self.render_hides(light.obj_name)
            if off and light.entity >= CLIENT_ONLY:
                # no TurnOff without a server: the viewport spawns it again after the render
                self.remove_light(light)
                continue
            evaluated = obj.evaluated_get(depsgraph)
            classname, keys, origin, angles = light_entity(evaluated)
            if (light.entity >= CLIENT_ONLY and not evaluated.data.use_custom_distance
                    and float(keys['range']) < float(light.spawn_range)):
                # the automatic range only trims the faint tail: a longer one looks the same
                keys['range'] = light.spawn_range
            if (classname, keys) != light.spec and self._light_in_place(light, classname, keys):
                light.spec = (classname, keys)
            moving = light.differs(origin, angles)
            if moving and keys['castshadows'] == '1':
                light.moved_at = time.time()
            settled = light.moved_at is not None and (
                self.render_frame is not None or (not moving and time.time() - light.moved_at >= LIGHT_SETTLE))
            if (classname, keys) != light.spec or settled:
                self.remove_light(light)
                try:
                    self._turn_off(self.add_light(obj, depsgraph), off)
                except (OSError, ValueError) as error:
                    self.declined.add(obj.name)
                    self.error = f'{obj.name}: {error}'
                continue
            self._turn_off(light, off)
            if light.entity >= CLIENT_ONLY:
                # a paused demo moves a light without a pulse
                if light.moved(origin, angles):
                    self.poses.client_move(light.entity, origin, angles)
                continue
            commands = light.commands(origin, angles)
            if commands:
                self.con.send(*commands)
                moved = True
        if moved:
            self.setpos_at = time.time()
            self.settle_console()

    def spawns_settled(self):
        """A moved light has been still long enough to be spawned again where it is now."""
        now = time.time()
        return any(light.moved_at is not None and now - light.moved_at >= LIGHT_SETTLE
                   for light in self.lights.values())

    def _sync_volumes(self, depsgraph):
        """Shown objects with Volume in Game go to the bridge's volume pass, baked and lit here whenever the frame,
        they or the lights change. A render waits until the game has them."""
        wanted = []
        for inst in depsgraph.objects:
            obj = inst.original
            if wants_game_volume(obj) and shown(obj) and obj.name not in self.declined:
                wanted.append(inst)
        if not wanted and self.volume_key is None:
            return
        lights = tuple((inst.object.name, tuple(map(tuple, inst.matrix_world)), tuple(inst.object.data.color),
                        inst.object.data.energy, inst.object.data.type, getattr(inst.object.data, 'spot_size', 0.0),
                        inst.object.hide_render)
                       for inst in depsgraph.object_instances if inst.object.type == 'LIGHT')
        frame = depsgraph.scene.frame_current
        key = (frame, self.near_z, lights, tuple(
            (ev.name, tuple(map(tuple, ev.matrix_world)), ev.original.dlr_game_volume_resolution,
             ev.original.dlr_game_volume_density, tuple(ev.original.dlr_game_volume_ambient),
             getattr(ev.data, 'filepath', ''), ev.active_material.name if ev.active_material else '',
             _bake_state(ev.original))
            for ev in wanted))
        if key == self.volume_key:
            return
        rendering = self.render_frame is not None
        try:
            if self.volume_channel is None:
                self.volume_channel = VolumeChannel()
            channel = self.volume_channel
            if not rendering and not channel.taken() and time.time() - channel.sent_at < VOLUME_STALE:
                return  # the bridge is still on the last file; the next tick tries again
            if rendering and channel.seq and channel.wait(VOLUME_UPLOAD_WAIT) is None:
                self.error = 'volumes: the game did not take the last volumes'
            volumes = []
            for ev in wanted:
                obj = ev.original
                try:
                    volumes.append(gamevolume.bake(ev, depsgraph, frame, GAME_FROM_BLENDER,
                                                   obj.dlr_game_volume_resolution, obj.dlr_game_volume_density,
                                                   obj.dlr_game_volume_ambient))
                except gamevolume.VolumeError as error:
                    self.error = f'{obj.name}: {error}'
            state = channel.send(volumes, self.near_z or NEAR_Z)
            if not wanted:
                channel.stop()
                key = None
            elif rendering and channel.wait(VOLUME_UPLOAD_WAIT) is None:
                self.error = 'volumes: the game did not take the volumes in time'
            elif state['failed'] or state['message']:
                self.error = f'volumes: {state["message"] or "the bridge refused"}'
        except OSError as error:
            self.error = f'volumes: {error}'
            return
        self.volume_key = key

    def _light_in_place(self, light, classname, keys):
        """Let the bridge change a client light's settings; False when it has to be spawned again instead. The
        first change of a session checks the game's fields are where the bridge expects them."""
        old_class, old_keys = light.spec
        # the bridge's fields are C_OmniLight2's: a rect keeps other things where the cone angles are
        if (light.entity < CLIENT_ONLY or not self.light_in_place or classname != old_class
                or classname != 'light_omni2'
                or keys.get('enabled') != old_keys.get('enabled')
                or {k: v for k, v in keys.items() if k not in LIGHT_STRUCT_KEYS}
                != {k: v for k, v in old_keys.items() if k not in LIGHT_STRUCT_KEYS}
                or float(keys['range']) < float(light.spawn_range)):
            return False
        try:
            checked = self.light_in_place == 'checked'
            self.poses.client_light(light.entity, light_struct(keys), None if checked else light_struct(old_keys))
            self.light_in_place = 'checked'
            return True
        except (ValueError, KeyError) as error:
            self.light_in_place = False
            print(f'Deadlock: lights change by respawning ({error})')
        except OSError:
            pass
        return False

    def hide_player(self):
        """Fold the player's own hero (the session needs one, and it stands where the shots are) into a point: every
        bone of its pose at scale 0, mesh and shadow gone. The game shows it again 3 s after Blender goes quiet."""
        line = self.con.request('ent_find player', "'player'", timeout=2.0)
        try:
            entity = int(line.rsplit('entindex', 1)[1].strip(' )'))
        except (AttributeError, IndexError, ValueError):
            return False
        bound = self.poses.pose(PAWN_SLOT, '', entity=entity, active=False)
        if bound is None or not bound['count']:
            return False
        folded = struct.pack('<3ff4f', *bound['origin'], 0.0, 0.0, 0.0, 0.0, 1.0) * bound['count']
        return self.poses.pose(PAWN_SLOT, '', folded, bound['count'], entity=entity) is not None

    def _save_spawned(self):
        try:
            os.makedirs(os.path.dirname(SPAWNED), exist_ok=True)
            with open(SPAWNED, 'w') as f:
                json.dump([[p.entity, p.model] for p in (*self.puppets.values(), *self.props.values())], f)
        except OSError:
            pass

    def remove_leftovers(self):
        """Remove models an earlier Blender spawned and never removed (it crashed or quit while connected). Only
        entities that still have that model: the game reuses entity indices."""
        try:
            with open(SPAWNED) as f:
                spawned = json.load(f)
        except (OSError, ValueError):
            return
        for entity, model in spawned:
            try:
                if entity in self.poses.entities(model):
                    self.con.send(f'ent_remove {entity}')
            except OSError:
                pass
        self._save_spawned()

    def mesh_changed(self, names=None, data=None, materials=None):
        """Export these game meshes (all with None: a material or image changed) again once they are still.
        data: names of the Mesh datablocks edited; a skinned mesh's object changes geometry with every pose, so only
        an edit of its mesh counts. materials: only meshes with one of these Blender-made materials (a mesh drawn
        with the game's own vmats ignores Blender's)."""
        now = time.time()
        for name, mesh in self.meshes.items():
            if names is None and mesh.layout is not None and not (
                    mesh.layout.written & materials if materials is not None else mesh.layout.written):
                continue
            if names is None or name in names:
                obj = bpy.data.objects.get(name) if mesh.skin and names is not None else None
                if obj is not None and obj.data and obj.data.name not in (data or ()):
                    continue
                mesh.changed_at = now
                mesh.edited = True
                mesh.rebuild |= names is None

    def meshes_settled(self):
        """Some changed game mesh has been still long enough to export."""
        now = time.time()
        return any(m.changed_at is not None and now - m.changed_at >= MESH_SETTLE for m in self.meshes.values())

    def _sync_meshes(self, depsgraph, settle):
        """Export the game meshes that are new, or changed and still for settle seconds."""
        now = time.time()
        game = None
        wanted = set()
        map_parts = map_part_objects(depsgraph.scene)
        for obj in depsgraph.objects:
            orig = obj.original
            # one waiting for the camera to come near (late) keeps its model, or the wait would be dropped
            if (obj.type not in MESH_TYPES or (orig.name in self.declined and orig.name not in self.late)
                    or not shown(orig) or not wants_game_mesh(orig, map_parts)):
                continue
            wanted.add(orig.name)
            mod = gamemodel.skin_modifier(orig, depsgraph.mode == 'RENDER')
            if mod is not None:
                # where it sits on the rig, which the model holds
                arm_world = mod.object.evaluated_get(depsgraph).matrix_world
                rel = arm_world.inverted() @ obj.matrix_world
                # the rig's scale sizes the model's culling box (gamemodel.skinned_bounds)
                scale = (*(v for row in rel for v in row), round(max(abs(s) for s in arm_world.to_scale()), 3))
            else:
                scale = tuple(round(s, 5) for s in obj.matrix_world.to_scale())
            mesh = self.meshes.get(orig.name)
            if mesh is not None:
                if len(scale) != len(mesh.scale) or max(abs(a - b) for a, b in zip(scale, mesh.scale)) > 1e-4:
                    mesh.scale, mesh.changed_at, mesh.rebuild = scale, now, True
                if _slot_materials(orig) != mesh.slots and not mesh.rebuild:
                    mesh.changed_at, mesh.rebuild = mesh.changed_at or now, True
                if self._live(orig, depsgraph, mesh, now, wait=not settle):
                    continue
                if mesh.changed_at is None or now - mesh.changed_at < settle:
                    continue
            game = game or game_dir()
            owner = rig_mesh_owner(orig)
            soup = self.verts is not None and (gamemodel.moves_topology(orig) or (
                mesh is not None and mesh.churn >= SOUP_CHURN))
            room = mesh.layout.soup if mesh is not None and mesh.layout is not None and mesh.layout.soup else 0
            try:
                materials = (gamemodel.model_materials(game, _arm_model(owner) or '', _built_with_mods(owner))
                             if owner else None)
                model, layout = gamemodel.export(orig, depsgraph, game, scale, self.model_salt if self.verts else '',
                                                 materials, getattr(orig, NPR_KEY, False), matbake.lookup, soup,
                                                 room)
            except (OSError, ValueError, KeyError) as error:
                self.declined.add(orig.name)
                self.error = f'{orig.name}: {error}'
                _log_once(f'mesh export: {self.error}')
                continue
            old = self.meshes.get(orig.name)
            mesh = GameMesh(model, scale, mod.object.name if mod else None, layout, _slot_materials(orig))
            mesh.keys = _shape_key_values(orig, depsgraph)
            mesh.frame = depsgraph.scene.frame_current
            if old is not None:
                remade = (old.layout is not None and layout is not None and old.frame != mesh.frame
                          and old.layout.topology != layout.topology)
                mesh.churn = old.churn + 1 if remade else old.churn
            live = self.live_models.get(model)
            if live is not None:
                mesh.handle, mesh.twins, mesh.current = live
                mesh.keys = None  # written afresh from the mesh as it is now
            if old is not None and old.model == model:
                mesh.stale = old.stale  # the same model again: the game still has it loaded
            elif live is None and layout is not None and self.verts is not None:
                try:
                    mesh.stale = frozenset(self.verts.buffers(layout.size))
                except OSError:
                    pass
            self.meshes[orig.name] = mesh
        self._upload_verts()
        # Hidden, taken out or gone: exported afresh if it comes back (the files of an unchanged mesh are kept).
        for name in set(self.meshes) - wanted:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.visible_get() and self.render_hides(name) and wants_game_mesh(obj, map_parts):
                continue  # kept for the viewport, hidden from the render (_send_poses)
            del self.meshes[name]

    def _live(self, obj, depsgraph, mesh, now, wait=False):
        """Shape keys moved or the mesh was edited without changing its topology: the new vertices go into the model
        the game has loaded, no export. True when that is done (or nothing changed), False when it needs one.
        wait (renders): a model still loading is waited for rather than drawn as it was."""
        keys = _shape_key_values(obj, depsgraph)
        if mesh.rebuild or mesh.layout is None or self.verts is None:
            if keys != mesh.keys:
                # rig-driven keys never mark the mesh edited (_edited_meshes): without live vertices only an
                # export shows them
                mesh.changed_at = mesh.changed_at or now
            return False
        if mesh.changed_at is None and keys == mesh.keys:
            return True
        while mesh.handle is None:
            try:
                found, sized = self.verts.find(mesh.layout.size, mesh.current, mesh.stale)
            except OSError:
                found, sized = [], 0
            if found:
                mesh.handle, mesh.twins = found[0], tuple(found[1:])
                _log_once(f'live vertices: {obj.name}: {len(found)} of {sized} new buffers of '
                          f'{mesh.layout.size} bytes hold its vertices')
            if mesh.handle is None and wait and time.time() - mesh.exported_at < LIVE_FIND_FOR:
                time.sleep(0.1)
                continue
            if mesh.handle is None:
                # not drawn yet (a model loads ~1 s after its entity), else it never will be: export afresh
                if time.time() - mesh.exported_at > LIVE_FIND_FOR:
                    _log_once(f'live vertices: {obj.name} not found in the game ({mesh.layout.size} bytes), '
                              'exporting instead')
                    mesh.rebuild = True
                    mesh.changed_at = mesh.changed_at or now
                    return False
                return mesh.changed_at is None
        data = gamemodel.live_vertices(obj, depsgraph, mesh.layout, mesh.scale if not mesh.skin else (1, 1, 1),
                                       mesh.edited, mesh.current)
        if data is None:
            mesh.rebuild = True
            mesh.changed_at = mesh.changed_at or now
            return False
        if data != mesh.current:
            self.pending_verts.append((mesh, data))
        mesh.keys = keys
        mesh.changed_at = None
        mesh.edited = False
        return True

    def _upload_verts(self):
        """Every mesh's new vertices in one go: the bridge copies them on one frame, so they show together."""
        pending, self.pending_verts = self.pending_verts, []
        if not pending:
            return
        writes = [(mesh, handle, data) for mesh, data in pending for handle in (mesh.handle,) + mesh.twins]
        try:
            gone = set(self.verts.upload([(handle, data) for _, handle, data in writes]))
        except VerticesBusy as busy:
            # the meshes not taken (or only some of their twins) are written again on the next sync
            _log_once(str(busy))
            gone = set()
            unsure = {id(mesh) for mesh, _, _ in writes[busy.taken:]}
            for mesh, data in pending:
                if id(mesh) in unsure:
                    mesh.keys = None
                    mesh.changed_at = mesh.changed_at or time.time()
            pending = [(mesh, data) for mesh, data in pending if id(mesh) not in unsure]
        except OSError as error:
            self.error = f'vertices: {error}'
            _log_once(self.error)
            gone = {mesh.handle for mesh, _ in pending}
        for mesh, data in pending:
            mesh.twins = tuple(h for h in mesh.twins if h not in gone)
            if mesh.handle in gone:
                mesh.handle = None  # moved by the allocator (or failed): found again by its bytes next time
                mesh.keys = None
            else:
                if not mesh.checked:
                    mesh.checked = True
                    self._check_write(mesh, data)
                mesh.current = data
            self.live_models[mesh.model] = (mesh.handle, mesh.twins, mesh.current)

    def _check_write(self, mesh, data):
        """Log whether a mesh's first live write reads back from the game (bug reports: a write that lands but
        doesn't show means the game draws from another copy of the vertices)."""
        at = next((i for i in range(0, min(len(data), len(mesh.current)), 4096)
                   if data[i:i + 4096] != mesh.current[i:i + 4096]), None)
        if at is None:
            return
        at = next(i for i in range(at, at + 4096) if data[i] != mesh.current[i])
        at = max(0, min(at, len(data) - 256))
        try:
            backs = [self.verts.read(h, at, 256) for h in (mesh.handle,) + mesh.twins]
        except OSError as error:
            backs = [str(error)]
        states = ['new' if b == data[at:at + 256] else 'old' if b == mesh.current[at:at + 256]
                  else 'unreadable' if b is None else 'other' for b in backs]
        _log_once(f'live vertices: {os.path.basename(mesh.model)} first write reads back {", ".join(states)}')

    def sync_puppets(self, depsgraph, mesh_settle=MESH_SETTLE):
        """Every visible Deadlock rig in the scene is posed in the game (rigs taken out stay out)."""
        if replay_loading and self.replay is None:
            return  # the link reconnected for a replay that isn't playing yet: nothing could spawn in it
        if not (self.running and self.poses):
            return
        if self.replay is not None:
            self._sync_replay(depsgraph)
        if not sim_baking(depsgraph.scene):
            self._sync_meshes(depsgraph, mesh_settle)
        if self.late:
            self._check_late(depsgraph)
        for puppet in list(self.puppets.values()):
            arm = bpy.data.objects.get(puppet.arm_name)
            if puppet.render_only and arm is not None:
                if arm.visible_get():
                    puppet.render_only = False
                elif not kept(arm):
                    self.remove_puppet(puppet)
        for obj in depsgraph.objects:
            arm = obj.original
            if (obj.type != 'ARMATURE' or not arm.get('dlrig') or arm.name in self.puppets
                    or arm.name in self.declined or not kept(arm)):
                continue
            try:
                self.add_puppet(arm)
            except (OSError, ValueError, TimeoutError) as error:
                self.declined.add(arm.name)
                self.error = f'{arm.name}: {error}'
        self._sync_props(depsgraph)
        self._sync_lights(depsgraph)
        self._sync_volumes(depsgraph)
        self._sync_effects(depsgraph)
        if self.puppets or self.props or self.lights or self.effects:
            self.send_poses(depsgraph)

    def _sync_replay(self, depsgraph):
        """Heroes the Replay panel hides are folded away."""
        players = getattr(depsgraph.scene, 'dlr_replay_players', ())
        hidden = {p.entity for p in players if p.hide}
        for entity in set(self.replay_hidden) - hidden:
            self.poses.pose(self.replay_hidden.pop(entity), '', entity=entity, active=False)
        for entity in hidden - set(self.replay_hidden):
            slot = self._free_slot()
            if slot is not None:
                self.replay_hidden[entity] = slot
        for puppet in [p for p in self.puppets.values() if p.entity in hidden]:
            self.remove_puppet(puppet)
        self._fold_hidden()

    def _fold_hidden(self):
        """Only a slot's first bind asks with active=False (for the bone count): the game draws a frame between that
        and the fold now and then, and a ragdoll released for it flashes."""
        items = list(self.replay_hidden.items()) + list(self.replay_stale.items())
        for key in set(self.folded) - set(items):
            del self.folded[key]
        for entity, slot in items:
            was = self.folded.get((entity, slot))
            if was:
                now = self._fold(slot, entity, was)
                if now and now['count'] and now['model'] == was['model']:
                    was['origin'] = now['origin']
                    continue
                del self.folded[(entity, slot)]
            bound = self.poses.pose(slot, '', entity=entity, active=False)
            # a stale ragdoll's index taken by another model: the ragdoll is gone
            reused = was and bound and bound['model'] != was['model']
            if bound and bound['count'] and not (reused and entity in self.replay_stale):
                self._fold(slot, entity, bound)
                self.folded[(entity, slot)] = dict(bound)
            elif entity in self.replay_stale:
                del self.replay_stale[entity]  # gone (ragdolls fade)

    def _fold(self, slot, entity, bound):
        folded = struct.pack('<3ff4f', *bound['origin'], 0.0, 0.0, 0.0, 0.0, 1.0) * bound['count']
        return self.poses.pose(slot, '', folded, bound['count'], entity=entity)

    def _ragdolls(self):
        found = set()
        for model in self.replay_models:
            found |= self.poses.entities(model)
        return found

    def _fold_stale(self, before):
        """Ragdolls from before a demo_gototick outlive it (a hero that died later in the match lies there, alive
        again): fold away the ones that were there before it. The seek itself makes the ones it should show anew."""
        now = self._ragdolls()
        for entity in [e for e in self.replay_stale if e not in now]:
            self.poses.pose(self.replay_stale.pop(entity), '', entity=entity, active=False)
        for entity in sorted((before & now) - set(self.replay_stale)):
            slot = self._free_slot()
            if slot is None or len(self.replay_stale) >= STALE_RAGDOLLS:
                break
            self.replay_stale[entity] = slot

    def demo_hold(self, paused):
        """Pause or run the demo itself. A paused demo still seeks (demo_gototick) but clock steps don't move it."""
        pulsing, self.demo_pulse_until = self.demo_pulse_until, 0.0
        if (self.demo_paused != paused or (paused and pulsing)) and self.con:
            self.con.send('demo_pause' if paused else 'demo_resume')
            self.demo_paused = paused

    def demo_pulse(self):
        """A paused demo runs no interpolation passes, so a new client entity isn't drawn: run it a few frames, then
        over the next ticks (_keepalive ends the pulse). Poses and moves show while paused."""
        if self.demo_paused and self.con:
            if not self.demo_pulse_until:
                self.con.send('demo_resume')
            self.demo_pulse_until = time.time() + DEMO_PULSE

    def _pulse_tick(self):
        """Step the clock past the next PULSE_TICKS ticks, one step each: a new entity's ready flag is only set on a
        tick (one tick, or two in one step, isn't enough), and the frozen clock alone moves a running demo well under
        a millisecond."""
        if not (self.poses and self.seek_lock.acquire(blocking=False)):
            return  # a seek runs the demo itself
        try:
            now = self.poses.time(True, self.time_step)['game_time']
            if now < 0:
                return
            first = math.floor(now * DEMO_TICKS) + 1
            for tick in range(first, first + PULSE_TICKS):
                target = tick / DEMO_TICKS + PULSE_PAST_TICK
                self.time_step += 1
                end = time.time() + 1.0
                state = self.poses.time(True, self.time_step, target=target)
                while state['game_time'] < target - REPLAY_TOLERANCE and time.time() < end:
                    time.sleep(0.005)
                    state = self.poses.time(True, self.time_step, target=target)
        except OSError:
            pass
        finally:
            self.seek_lock.release()

    def replay_rebind(self):
        """After a demo seek: its entities may be new ones, so the slots on them bind again."""
        try:
            self._fold_hidden()
        except OSError as error:
            self.error = f'pose: {error}'
        self.remove_pieces()

    def _sync_props(self, depsgraph):
        """Visible objects with a dlr_game_model are in the game; hidden ones, or ones whose model changed, leave it."""
        for prop in list(self.props.values()):
            obj = bpy.data.objects.get(prop.obj_name)
            if obj is None or prop_model(obj) != prop.model or not kept(obj):
                self.remove_prop(prop)
        for inst in depsgraph.objects:
            obj = inst.original
            if (obj.name in self.props or obj.name in self.declined or not prop_model(obj)
                    or not shown(obj)):
                continue
            try:
                self.add_prop(obj)
            except NotNearYet:
                self.declined.add(obj.name)
                _log_once(f'{obj.name}: {os.path.basename(prop_model(obj))} made by the server, waiting for the '
                          'client')
            except (OSError, ValueError, TimeoutError) as error:
                self.declined.add(obj.name)
                self.error = f'{obj.name}: {error}'
                _log_once(self.error)

    def remove_puppet(self, puppet):
        self.puppets.pop(puppet.arm_name, None)
        try:
            self.poses.pose(puppet.slot, puppet.model, entity=puppet.entity, active=False)
        except OSError:
            pass
        self._remove_entity(puppet.entity)
        self._save_spawned()

    def send_poses(self, depsgraph, settle=0.0, ticks=0):
        """Send every puppet's current pose (evaluated armatures of this depsgraph). With settle, wait up to that long
        until every moved entity has arrived (ent_setpos goes through the server; until then the pose may be culled).
        ticks: between render frames (frozen clock), step up to that many server ticks while waiting."""
        end = time.time() + settle
        while True:
            if self._send_poses(depsgraph) or time.time() > end:
                return
            if ticks > 0:
                ticks -= 1
                self.nudge(spawning=True)
            time.sleep(0.05)

    def _send_poses(self, depsgraph):
        arrived = True
        self._send_lights(depsgraph)
        self._sync_volumes(depsgraph)
        self._send_effects(depsgraph)
        for puppet in list(self.puppets.values()):
            arm = bpy.data.objects.get(puppet.arm_name)
            if arm is None or arm.type != 'ARMATURE':
                self.remove_puppet(puppet)
                continue
            drawn = self._rig_drawn(arm)
            off = drawn or puppet.render_hidden(self.render_hides)
            self._turn_off(puppet, off)
            # a client puppet (replays) takes no TurnOff, and folded bones leave its face drawn at rest
            away = puppet.render_hidden(self.render_hides) or (drawn and puppet.entity >= CLIENT_ONLY)
            hidden = range(len(puppet.bones)) if off else puppet.hidden_bones(depsgraph, self.render_hides)
            moved = self._send_pose(puppet, arm.evaluated_get(depsgraph), hidden, away)
            # a turned off entity isn't networked: the client keeps its old origin until TurnOn, and an undrawn
            # model's culling doesn't matter (waiting for it cost every animation frame its 1 s settle)
            arrived &= moved or puppet.turned_off
        for prop in list(self.props.values()):
            obj = bpy.data.objects.get(prop.obj_name)
            if obj is None:
                self.remove_prop(prop)
                continue
            obj = obj.evaluated_get(depsgraph)
            off = self.render_hides(prop.obj_name)
            # folding (bones, transform slot) is instant, but leaves the model's own particles (turret glow) drawn:
            # TurnOff stops new ones and the move away takes the live ones out of the shot
            self._turn_off(prop, off)
            if prop.puppet:
                arm = bpy.data.objects.get(prop.skin) if prop.skin else None
                if prop.skin and arm is None:
                    self.remove_prop(prop)
                    continue
                hidden = range(len(prop.puppet.bones)) if off else ()
                moved = self._send_pose(prop.puppet, arm.evaluated_get(depsgraph) if arm else obj, hidden, off)
                arrived &= moved or prop.turned_off
                continue
            if off and prop.transform_slot is None and prop.entity >= CLIENT_ONLY:
                # no TurnOff without a server: the viewport spawns it again after the render
                self.remove_prop(prop)
                continue
            if prop.entity >= CLIENT_ONLY:
                if abs(prop.placement(obj)[2] - prop.spawn_scale) > 1e-3:
                    self._respawn_client_prop(prop, obj)
                    continue
                move = prop.client_move(obj)
                if move:
                    self.poses.client_move(prop.entity, *move)
                commands = ()
            else:
                commands = prop.commands(obj, away=off)
            if commands:
                self.con.send(*commands)
                self.setpos_at = time.time()
                # The transform slot draws it there already; a paused game's server catches up on its next tick.
                if prop.transform_slot is None:
                    self.settle_console()
            if prop.transform_slot is not None:
                try:
                    self.poses.pose(prop.transform_slot, prop.model, prop.transform(obj, folded=off), 1,
                                    entity=prop.entity, transform=True)
                except OSError as error:
                    self.error = f'pose: {error}'
            elif time.time() - self.setpos_at < PROP_SETTLE and prop.entity < CLIENT_ONLY:
                arrived = False
        if not arrived and time.time() - self.setpos_at < SETPOS_NUDGE:
            self.nudge()
        return arrived

    def render_hides(self, name):
        return self.render_shown is not None and name not in self.render_shown

    def _turn_off(self, spawned, off):
        """Hide a puppet's hero model while the rig's own meshes stand in for it (scale-0 bones alone leave its face
        and collar drawn at rest: the game poses those itself), or a prop, rig or light the render leaves out."""
        if off == spawned.turned_off or spawned.entity >= CLIENT_ONLY or not (self.con and self.con.alive):
            return
        on_input, off_input = getattr(spawned, 'toggle_inputs', ('TurnOn', 'TurnOff'))
        self.con.send(f'ent_fire {spawned.entity} {off_input if off else on_input}')
        self.settle_console()
        spawned.turned_off = off
        self.toggled_at = time.time()

    def settle_toggles(self):
        """A TurnOff/TurnOn lands on a server tick: before a capture the game gets one. A frozen clock (paused, or
        between animation frames) is stepped CONSOLE_NUDGES ticks, so effects move on by those once. Not by the
        time since the toggle: a frozen clock doesn't tick however long the sync took (send_poses' 2 s settle)."""
        toggled_at, self.toggled_at = self.toggled_at, None
        if toggled_at is None or not self.poses or self.replay is not None:
            return
        if not (self.paused or self.render_frame is not None):
            time.sleep(max(0.0, toggled_at + TOGGLE_SETTLE - time.time()))
            return
        self._step_ticks(CONSOLE_NUDGES)

    def _step_ticks(self, count):
        """Step the frozen clock on by `count` server ticks, one step each."""
        for _ in range(count):
            self.time_step += 1
            try:
                state = self.poses.time(True, self.time_step, SERVER_TICK)
                end = time.time() + 0.5
                while state['step_done'] != self.time_step and time.time() < end:
                    time.sleep(0.005)
                    state = self.poses.time(True, self.time_step)
            except OSError:
                return

    def _rig_drawn(self, arm):
        """The rig's own meshes are our models in the game, so its hero model is folded away."""
        if not rig_meshes_in_game(arm):
            self._log_rig_meshes(arm, (), ('Rig meshes in game is off',), False)
            return False
        # every one the game should show, not just the ones exported: one that failed would leave a hole
        near = set(arm.children_recursive)
        for collection in arm.users_collection:
            near.update(collection.all_objects)
        own = [obj.name for obj in near if obj.type in MESH_TYPES and shown(obj)
               and puppet_armature(obj) == arm and rig_own_mesh(obj, arm) and wants_game_mesh(obj)]
        drawn = bool(own) and all(name in self.props and self.props[name].puppet for name in own)
        self._log_rig_meshes(arm, near, own, drawn)
        return drawn

    def _log_rig_meshes(self, arm, near, own, drawn):
        """game.log line when a rig's meshes change between drawn as our models and not (bug reports)."""
        meshes = sorted(o.name for o in near if o.type in MESH_TYPES)
        state = (drawn, tuple(own), tuple(n for n in own if n in self.props), tuple(n for n in own if n in self.meshes))
        if getattr(self, 'rig_log', {}).get(arm.name) == state:
            return
        self.__dict__.setdefault('rig_log', {})[arm.name] = state
        gamelaunch.log(f'rig meshes: {arm.name}: {"drawn" if drawn else "hero model"}; near {meshes}, wanted '
                       f'{list(own)}, exported {list(state[3])}, spawned {list(state[2])}')

    def _send_pose(self, puppet, obj, hidden=(), away=False):
        """Pose one puppet from an evaluated object; False while its entity hasn't reached the pose yet. away: folded
        HIDDEN_DROP below it (particles on its attachments follow the posed bones)."""
        data, anchor = puppet.pose(obj, hidden)
        if away:
            anchor = dropped(anchor)
            data = struct.pack('<3ff4f', *anchor, 0.0, 0.0, 0.0, 0.0, 1.0) * len(puppet.bones)
        client = puppet.entity >= CLIENT_ONLY
        if client:
            self._client_bodygroups(puppet, obj)
        commands = () if client else puppet.bodygroup_commands(obj)
        if commands:
            self.con.send(*commands)
            self.setpos_at = time.time()
            self.settle_console()
        # The entity's bounds decide culling: keep the entity with the pose.
        if puppet.origin is None or math.dist(anchor, puppet.origin) > FOLLOW_DISTANCE:
            if client:
                self.poses.client_move(puppet.entity, anchor, (0.0, 0.0, 0.0))
            else:
                commands = ['ent_setpos {} {:.2f} {:.2f} {:.2f}'.format(puppet.entity, *anchor)]
                if puppet.origin is None:
                    # prop_dynamic_create lines the prop up with the surface the hero looks at (a wall: pitch
                    # -90), and the pose doesn't turn the culling box: a lying box culls the head up close.
                    commands.append(f'ent_setang {puppet.entity} 0 0 0')
                self.con.send(*commands)
                self.setpos_at = time.time()
            puppet.origin = anchor
        try:
            bound = self.poses.pose(puppet.slot, puppet.model, data, len(puppet.bones), entity=puppet.entity)
        except OSError as error:
            self.error = f'pose: {error}'
            return True
        return bound is not None and math.dist(bound['origin'], puppet.origin) <= ARRIVED

    def _client_bodygroups(self, puppet, obj):
        """A client puppet takes no inputs (no server in a demo): the bridge sets its bodygroups itself."""
        for group, choice in puppet.changed_bodygroups(obj):
            try:
                self.poses.client_bodygroup(puppet.entity, group, choice)
            except (OSError, ValueError, ConnectionError) as error:
                gamelaunch.log(f'bodygroup {group} {choice} of {puppet.arm_name}: {error}')

    def reshoot(self):
        with self.lock:
            self.sent = None
        self.event.set()

    def want(self, view):
        with self.lock:
            if view.close_to(self.wanted):
                return
            self.wanted = view
        self.event.set()

    def want_dof(self, settings):
        """The game's depth of field the viewport asks for (game_dof()), None for off; sent by the view thread."""
        with self.lock:
            if settings == self.wanted_dof:
                return
            self.wanted_dof = settings
        self.event.set()

    def want_layer(self, name):
        """The render layer the viewport shows (LAYER_CLASSES name or None for all); set by the view thread."""
        name = name if name in LAYER_CLASSES else None
        with self.lock:
            if name == self.wanted_layer:
                return
            self.wanted_layer = name
        self.event.set()

    def want_second(self, view):
        """View B, or None for none; sent by the view thread."""
        with self.lock:
            if view is None and self.wanted_b is None or view is not None and view.close_to(self.wanted_b):
                return
            self.wanted_b = view
        self.event.set()

    def set_regions(self, a, b):
        """The Rendered regions showing the main view and view B (pointers; None for none)."""
        self.region_a, self.region_b = a, b
        if b is None:
            self.want_second(None)

    def region_role(self, region):
        """'A', 'B', or None for a third Rendered viewport (only two are live)."""
        key = region.as_pointer()
        if key == self.region_b:
            return 'B'
        if self.region_b is not None and key != self.region_a:
            return None
        return 'A'

    def _sync_second(self):
        """Hands view B to the bridge. Off while a render holds the viewport: its depth and layer copies are taken
        mid-frame, where the second pass would add its own."""
        if not (self.bridge and isinstance(self.stream, BridgeFrames)):
            return
        with self.lock:
            view = None if self.dof_hold else self.wanted_b
        if view is None and self.sent_b is None or view is not None and view.close_to(self.sent_b):
            return
        with self.lock:
            if not self.running:
                return
            if view is not None and self.second is None:
                self.second = SecondFrames()
        try:
            with self.shot_lock:
                seq, status = self.bridge.place_second(view)
        except OSError as error:
            self.second_error = str(error)
            return
        self.second_error = status['message'] if status['state'] == 2 else ''
        if view is not None:
            self.history_b.append((time.time(), view, seq))
        self.sent_b = view

    def tagged_view_b(self, camera_seq):
        chosen = None
        for _, view, seq in list(self.history_b):
            if seq > camera_seq:
                break
            chosen = view
        if chosen is None and self.history_b:
            chosen = self.history_b[0][1]
        return chosen

    def want_near(self, units):
        with self.lock:
            if units == self.wanted_near:
                return
            self.wanted_near = units
        self.event.set()

    def set_near(self, units):
        """The game's near plane (r_nearz) in game units; depth frames decode with it from now on."""
        units = round(max(float(units), NEAR_Z_MIN), 3)
        with self.shot_lock:
            if units == self.near_z or not (self.con and self.con.alive):
                return
            # printed: the next frame placed is drawn with it (measured: the first capture after already is)
            self.con.printed(f'r_nearz {units:g}')
            self.near_z = units
            if isinstance(self.stream, BridgeFrames):
                self.stream.near_z = units

    def _sync_near(self):
        # under shot_lock: a render that holds the viewport sets its own near after this one, never before
        with self.shot_lock:
            with self.lock:
                target = None if self.dof_hold else self.wanted_near
            if target is None:
                return
            try:
                self.set_near(target)
            except (OSError, TimeoutError) as error:
                self.error = f'clip start: {error}'

    def use_render_size(self, size, timeout=20.0):
        """The game draws at size (w, h) from now on, None: at its window's size again. Waits until its views and
        frames are that size (not for None). False if the bridge can't."""
        if size == self.render_size:
            return True
        if not (self.bridge and isinstance(self.stream, BridgeFrames)):
            return False
        status = self.bridge.render_size(size or (0, 0))
        if status is None or not status['state']:
            return False
        self.render_size = size
        if size is None:
            return True
        end = time.time() + timeout
        view = None
        while time.time() < end:
            # the swapchain and every target are made anew: about a second
            view = self.bridge.status()['size']
            if view == size and self.stream.latest is not None and self.stream.size == size:
                return True
            time.sleep(0.05)
        status = self.bridge.render_size() or {}
        line = (f'the game did not switch to {size[0]} x {size[1]} (view {view[0]} x {view[1]}, frames '
                f'{status.get("frame", (0, 0))[0]} x {status.get("frame", (0, 0))[1]}, window '
                f'{status.get("window", (0, 0))[0]} x {status.get("window", (0, 0))[1]})')
        _log_once(line)
        raise TimeoutError(line)

    def hold_viewport(self, hold):
        """Renders: while held the game draws no depth of field of its own (dof.py blurs the capture) and no
        viewport render layer (every class shows)."""
        self.dof_hold = hold
        if hold:
            self._sync_dof()
            self._sync_layer()
            self._sync_second()
        else:
            self.event.set()

    def _sync_layer(self):
        with self.shot_lock:
            with self.lock:
                target = None if self.dof_hold else self.wanted_layer
            # A class shows up once the game makes an object of it: list them again now and then, or a new one
            # (the first particle) would draw in a layer that should hide it.
            stale = target is not None and time.time() - self.layer_classes_at > LAYER_CLASSES_REFRESH
            if target == self.sent_layer and not stale:
                return
            if not (self.con and self.con.alive):
                return
            try:
                if target is None:
                    self.show_classes(None)
                else:
                    self.show_classes(LAYER_CLASSES[target] | LIGHTING_CLASSES, self.scene_classes())
                    self.layer_classes_at = time.time()
            except (OSError, TimeoutError) as error:
                self.error = f'render layer: {error}'
                return
            self.sent_layer = target

    def _sync_dof(self):
        with self.dof_lock:
            with self.lock:
                target = None if self.dof_hold else self.wanted_dof
            if (target == self.sent_dof or (target is None and self.sent_dof is UNTOUCHED) or not self.poses
                    or self.dof_unsupported):
                return
            values = {GAME_DOF + 'enable': 0} if target is None else {GAME_DOF + 'enable': 1, **target}
            try:
                results = self.poses.settings(1, values)
            except OSError as error:
                self.error = f'depth of field: {error}'
                return
            missing = [name for name, (result, _value) in results.items() if result]
            if missing:
                gamelaunch.log(f'game depth of field: not set: {missing}')
            self.sent_dof = target

    def scene_classes(self):
        """The scene system's object class names (a class shows up once the game has made an object of it)."""
        # Each class prints its name and then clickable links (one console packet each); the Hide link's command
        # names it: "...sc_setclassflags <class> 8".
        if not self.con or not self.con.alive:
            return []
        names = []
        for line in self.con.printed('sc_showclasses'):
            words = line.split('sc_setclassflags ', 1)[-1].split() if 'sc_setclassflags ' in line else []
            if len(words) >= 2 and words[1] == '8' and words[0] not in names:
                names.append(words[0])
        return names

    def show_classes(self, keep, classes=()):
        """Draw only the scene classes in keep (None: all again; classes = scene_classes(), which lists only the
        classes shown now, so hidden ones are taken from classes_hidden) and wait until the game has run the
        commands."""
        if not self.con or not self.con.alive:
            return
        self.classes_keep = keep
        if keep is None:
            hide, show = set(self.classes_off), self.classes_hidden - self.classes_off
        else:
            keep = set(keep) - self.classes_off
            hide = {c for c in classes if c not in keep} | self.classes_off
            show = {c for c in self.classes_hidden if c in keep}
        commands = [f'sc_setclassflags {c} 8' for c in sorted(hide - self.classes_hidden)]
        commands += [f'sc_setclassflags {c} 0' for c in sorted(show)]
        if not commands:
            return
        self.classes_hidden = (self.classes_hidden | hide) - show
        self.con.printed(*commands)

    def restore_settings(self):
        """Hand back every game setting the link changed (depth of field) at the user's values."""
        if self.sent_dof is UNTOUCHED or not self.poses:
            return
        try:
            self.poses.settings(3)
        except OSError:
            pass
        self.sent_dof = UNTOUCHED

    def capture_stream(self, view):
        """Place the game camera and take the next stream frame that shows it: linear float RGBA, rows bottom-up."""
        with self.shot_lock:
            time.sleep(self.follow(view.pos))
            seq = self.bridge.place(view)
            if isinstance(self.stream, BridgeFrames):
                # Tagged frames: the first one drawn with this camera (and the clock step, while rendering).
                step = self.time_step if self.render_frame is not None else None
                stream = self.stream
                shows_view = lambda tags: tags['camera'] == seq and (step is None or tags['step'] >= step)
                latest = stream.wait(shows_view)
                if latest is None and isinstance(self.stream, BridgeFrames) and self.stream is not stream:
                    latest = self.stream.wait(shows_view)  # the stream thread restarted the frames meanwhile
                if latest is None:
                    raise TimeoutError('no game frame with the camera from the bridge')
                # Frame tags are exact (bridge view marks): the first frame after a camera cut is drawn without
                # the game's temporal history (the world comes out dark). Two frames later it has caught up.
                first = latest[3]['views']
                settled = self.stream.wait(lambda tags: shows_view(tags) and tags['views'] >= first + CUT_FRAMES)
                latest = settled or latest
            else:
                if not self.bridge.wait_applied(seq):
                    raise TimeoutError('the game did not take the camera')
                # The camera is drawn already: wait for x11grab's next full frame after now.
                ready = time.time() + 0.04
                end = ready + 2.0
                while time.time() < end:
                    latest = self.stream.latest
                    if latest is not None and latest[1] >= ready:
                        break
                    time.sleep(0.005)
                else:
                    raise TimeoutError('no frame from the game window stream')
            self.sent = view
            w, h = self.stream.size
            bgr = self.stream.bgr
        px = np.frombuffer(latest[0], np.uint8).reshape(h, w, 4)[::-1]
        rgb = np.empty((h, w, 4), np.float32)
        rgb[..., :3] = srgb_to_linear(px[..., 2::-1] if bgr else px[..., :3])
        rgb[..., 3] = 1.0
        return rgb

    def advance(self, frame, fps):
        """Game clock for a render frame: frozen while rendering, moved on by exactly the time between this and the
        last rendered frame, so effects play at the animation's speed however long each capture takes."""
        if not self.poses:
            return
        self.thawed_until = 0.0
        if self.replay is not None:
            self.render_frame = frame
            self.replay_seek(self.replay.game_time(frame, fps))
            return
        if self.render_frame is None:
            step = None
            self.render_nudged = 0.0
        else:
            span = (frame - self.render_frame) / fps
            # Ticks run since the last frame (spawns, a far camera's stream-in) come off the steps, at most half of
            # each: effects slow down a little over the next frames instead of stopping
            paid = min(self.render_nudged, span * 0.5) if span > 0 else 0.0
            self.render_nudged -= paid
            step = span - paid
        if step is None or frame <= self.render_frame or step <= 0:
            state = self.poses.time(True, self.time_step)
        else:
            self.time_step += 1
            state = self.poses.time(True, self.time_step, step)
            end = time.time() + 2.0
            while state['step_done'] != self.time_step and time.time() < end:
                time.sleep(0.005)
                state = self.poses.time(True, self.time_step)
        self.render_frame = frame
        if not state['available']:
            self.error = 'game clock not available (bridge): effects run in real time during renders'

    def replay_seek(self, target, timeout=20.0, exact=True, hold=True):
        """Show game time `target` (client curtime) of the playing demo on the frozen clock: absolute steps forward,
        demo_gototick first for jumps back or far ahead. Not exact: a clock that crept on past it a little counts as
        there. hold: the demo stays paused there (else it is left running, for a run of the clock to follow).
        Always through the preroll, also while scrubbing: a seek without it had to be redone when scrubbing stopped,
        and going back for the preroll is a second replay from the demo's last full packet (seconds), where the
        preroll itself costs under a second.
        False if it didn't get there in time."""
        with self.seek_lock:
            self.frames_after = math.inf
            try:
                return self._replay_seek(target, timeout, exact)
            finally:
                self.demo_hold(hold)
                if hold:
                    # a paused broadcast moves its entities once more a frame or two after demo_pause
                    self._wait_views(self.replay.settle_views, time.time() + 1.0)
                self.frames_after = self._views_now()

    def _wait_views(self, count, end):
        if not count:
            return
        until = self._views_now() + count
        while self._views_now() < until and time.time() < end:
            time.sleep(0.01)

    def _views_now(self):
        try:
            return self.bridge.status()['views'] if self.bridge else 0
        except OSError:
            return 0

    def shows_frame(self, tags):
        """A stream frame may go to the viewport: not one drawn while a seek was on its way."""
        return tags is None or tags['views'] >= self.frames_after

    def _replay_seek(self, target, timeout, exact):
        if not self.poses:
            return False
        target = self.replay.clamp(target)
        end = time.time() + timeout
        if not exact and 0.0 <= self.poses.time(True, self.time_step)['game_time'] - target < REPLAY_CREPT:
            return True

        def clock(**kw):
            # the game can hold a frame for seconds while it seeks
            while True:
                try:
                    return self.poses.time(True, self.time_step, **kw)
                except TimeoutError:
                    if time.time() > end:
                        raise
        state = clock()
        ragdolls = None
        for _attempt in range(3):
            if not (0.0 <= target - state['game_time'] <= REPLAY_STEP_MAX + self.replay.seek_slack):
                if ragdolls is None:
                    ragdolls = self._ragdolls()
                state = self._replay_goto(target - REPLAY_PREROLL, clock, end)
            if state['game_time'] < target - REPLAY_TOLERANCE:
                self.demo_hold(False)
            state = self._replay_march(target, state, clock, end)
            if -REPLAY_TOLERANCE < state['game_time'] - target < max(REPLAY_TOLERANCE, self.replay.overshoot):
                if ragdolls is not None:
                    self._fold_stale(ragdolls)
                self.replay_rebind()
                # the entities move to the new time later in that frame
                time.sleep(0.05)
                return True
            if time.time() > end:
                break
        return False

    def _replay_goto(self, target, clock, end):
        """demo_gototick to a little before target; the clock state once it holds still there."""
        state = clock()
        self.con.send(f'demo_gototick {self.replay.seek_tick(target)}')
        self.demo_paused = None  # a broadcast's gototick unpauses it, so the next hold must send its command
        # it replays from the full packet before the tick, then holds near it (0.1 to 5 s)
        last, still, sent = state['game_time'], 0, time.time()
        while time.time() < end and still < 3:
            time.sleep(0.05)
            now = clock()['game_time']
            near = 0.0 <= target - now <= REPLAY_STEP_MAX + self.replay.seek_slack
            still = still + 1 if abs(now - last) < 0.01 and (near or time.time() - sent > 6.0) else 0
            last = now
        return clock()

    def _replay_march(self, target, state, clock, end):
        """Absolute steps up to target; the last stretch in playback-sized steps: the animation graph integrates
        over its frame times, and one big step leaves blends and aim smoothing elsewhere than playback has them."""
        while time.time() < end and state['game_time'] < target - REPLAY_TOLERANCE:
            now = state['game_time']
            to = target if target - now <= REPLAY_RUN_STEP * 1.5 else max(now + REPLAY_RUN_STEP, target - REPLAY_PREROLL)
            self.time_step += 1
            state = clock(target=to)
            while state['step_done'] != self.time_step and time.time() < end:
                time.sleep(0.003)
                state = clock(target=to)
        return state

    def release_time(self):
        self.render_frame = None
        self.rest(False)
        self._hold_clock()

    def rest(self, on):
        """A render frame's captures are done (on) or the next one starts: the frozen game draws few frames meanwhile,
        each of which moves its clock on (REST_FPS in the bridge)."""
        if not self.poses or self.poses.rest == on:
            return
        self.poses.rest = on
        try:
            self.poses.time(True, self.time_step)
        except OSError:
            pass

    def set_world(self, off, initial=False):
        """Keep the WORLD_GROUPS in off out of the game and let the others back in."""
        off = set(off)
        was = set() if initial else self.world_off
        commands = []
        for gid, _label, _desc, classes, off_commands, on_commands in WORLD_GROUPS:
            if gid in off and (initial or gid not in was):
                commands += [*off_commands, *(f'ent_remove_all {c}' for c in classes)]
                if gid in WORLD_STATIC:
                    self.world_removed.add(gid)
            elif gid not in off and (initial or gid in was):
                commands += on_commands
        self.world_off = off
        self.con.send(*commands)
        if self.poses:
            try:
                self.poses.hide_models([p for gid in sorted(off) for p in WORLD_MODELS.get(gid, ())])
            except OSError as error:
                gamelaunch.log(f'hide models: {error}')
        # notarget keeps NPCs and turrets from killing the hidden hero, which follows the camera (a dead hero turns
        # the screen grey). Not god: a god hero pushed out of the play area is stuck. It only toggles; its reply
        # says the new state.
        reply = self.con.request('notarget', 'notarget', timeout=2.0)
        if reply is not None and reply.split()[-1] != 'ON':
            self.con.send('notarget')
        # A paused game takes seconds to show the removal otherwise.
        for _ in range(NPC_NUDGES):
            self.nudge()
            time.sleep(0.05)

    def set_snow(self, on):
        self.snow = on
        if self.snow_default is not None:
            self.con.send(f'{SNOW_CVAR} {self.snow_default if on else "false"}')

    def set_classes_off(self, off):
        """Keep these scene classes hidden in every layer from now on and show the ones no longer in off."""
        with self.shot_lock:
            self.classes_off = set(off)
            keep = self.classes_keep
            self.show_classes(keep, () if keep is None else self.scene_classes())

    def set_paused(self, paused):
        self.paused = paused
        if self.render_frame is None:
            return self._hold_clock()
        return None

    def _hold_clock(self):
        """The clock outside renders: frozen while paused, except while entities stream in after a hero move."""
        if not self.poses:
            return None
        try:
            state = self.poses.time(self.paused and not self.thawed_until, self.time_step)
        except OSError:
            return None
        if self.paused and not state['available']:
            self.error = 'game clock not available (bridge): Pause Game does nothing'
        return state

    def settle_console(self):
        """A paused game applies console entity changes only on a server tick, and ticks rarely: tick it a few times.
        The ticks are given out by the frame timer (tick_settle), not here: waiting here made dragging a light or
        model in a paused game run at a few frames a second."""
        if not (self.paused and self.render_frame is None and not self.thawed_until and self.poses):
            return
        self.settle_nudges = CONSOLE_NUDGES

    def tick_settle(self):
        if self.settle_nudges:
            self.settle_nudges -= 1
            self.nudge()

    def nudge(self, spawning=False):
        """One server tick for a paused game: ent_setpos only lands on a tick, and a frozen game ticks rarely.
        spawning: also between the frames of a render, where the game only creates an entity on a tick (a liquid's
        new model each frame timed out and landed a frame late); advance() takes the ticks back off the next step,
        so the frame still shows the right game time."""
        if not self.poses or self.replay:
            return
        rendering = spawning and self.render_frame is not None and not self.thawed_until
        if not (rendering or (self.paused and self.render_frame is None and not self.thawed_until)):
            return
        if rendering:
            self.render_nudged += SERVER_TICK
        self.time_step += 1
        try:
            self.poses.time(True, self.time_step, SERVER_TICK)
        except OSError:
            pass

    def capture(self, view, kind='jpeg_screenshot', settle=SETTLE):
        """Place the game camera and take a screenshot; returns the file path (the caller moves or deletes it)."""
        if not (self.con and self.con.alive):
            raise ConnectionError('lost the game console')
        # The console camera is the player's own hero: past the play area the game kills it (and with god mode on
        # it gets stuck there, flooding the console).
        if not self.allowed(view):
            raise ValueError('the camera is outside the game\'s play area')
        ext = '.png' if kind == 'png_screenshot' else '.jpg'
        folder = os.path.join(game_dir() or '', 'citadel', 'screenshots')
        with self.shot_lock:
            time.sleep(self.follow(view.pos))
            seq = self._place(view)
            if seq is None or not self.bridge.wait_applied(seq):
                time.sleep(settle)
            before = set(os.listdir(folder)) if os.path.isdir(folder) else set()
            self.con.send(kind)
            end = time.time() + 10.0
            while time.time() < end:
                time.sleep(0.01)
                try:
                    new = [n for n in os.listdir(folder) if n.endswith(ext) and n not in before]
                except FileNotFoundError:
                    continue
                if new:
                    path = os.path.join(folder, new[0])
                    size = -1
                    # The engine writes asynchronously: wait until the size settles.
                    while size != os.path.getsize(path):
                        size = os.path.getsize(path)
                        time.sleep(0.02)
                    self.sent = view
                    return path
        raise TimeoutError('no screenshot appeared (is the game window minimised?)')

    def _run(self):
        if self.stream:
            self._run_stream()
        else:
            self._run_shots()

    @property
    def needs_reload(self):
        """Static groups turned back on after they were removed: only a map reload brings them."""
        return bool(self.world_removed - self.world_off)

    def map_name(self):
        # status prints its spawn groups a moment after the rest (after an echo sent behind it)
        con = self.con
        mark = con.mark()
        con.send('status')
        end = time.time() + 3.0
        inactive = None
        while time.time() < end:
            for line in con.since(mark):
                line = line.strip()
                # 'loaded spawngroup(  1)  : SV:  [1: dl_midtown | main lump | mapload]'
                if line.startswith('loaded spawngroup(  1)') and '[1:' in line:
                    return line.split('[1:')[1].split('|')[0].strip()
                if line == 'Server:  Inactive':  # a replay or live match: no server spawn groups to wait for
                    inactive = inactive or time.time()
            if inactive and time.time() - inactive > 0.5:
                return logged_map()
            time.sleep(0.02)
        return None

    def _purge(self):
        """Timed groups that are off respawn on their own: remove them again."""
        classes = [c for gid, _l, _d, cs, _off, _on in WORLD_GROUPS if gid in self.world_off and gid not in WORLD_STATIC
                   for c in cs]
        if classes and self.con and self.con.alive:
            self.con.send(*(f'ent_remove_all {c}' for c in classes))

    def remove_pieces(self):
        """Pieces of dead troopers and broken sinner's sacrifices are client-only physics props: the bridge's bone
        hiding doesn't reach them (no skeleton), so the hidden groups' ones are removed."""
        prefixes = [p for gid in sorted(self.world_off) for p in WORLD_MODELS.get(gid, ())]
        if not (prefixes and self.poses):
            return
        own = {p.entity for p in self.props.values()} | {p.entity for p in self.puppets.values()}
        try:
            for prefix in prefixes:
                for entity in self.poses.entities(prefix) - own:
                    if entity >= CLIENT_ONLY:
                        self.poses.client_remove(entity)
        except OSError:
            pass

    def _keepalive(self):
        """The bridge gives the camera back to the game after 3 s without packets (Blender closed or crashed). Its
        own thread: a slow capture (a screenshot can take seconds) must not let the camera snap back meanwhile.
        Also freezes a paused game again once entities have streamed in."""
        last = 0.0
        while self.running:
            if self.demo_pulse_until and time.time() > self.demo_pulse_until:
                self._pulse_tick()
                self.demo_hold(True)
                self._pulse_effects()
            if self.thawed_until and time.time() > self.thawed_until:
                self.thawed_until = 0.0
                if self.render_frame is None:
                    self._hold_clock()
            if self.world_off and time.time() - self.purged_at >= WORLD_PURGE_EVERY:
                self.purged_at = time.time()
                self._purge()
            if self.client_side and time.time() - self.pieces_at >= PIECES_EVERY:
                self.pieces_at = time.time()
                self.remove_pieces()
            bridge = self.bridge
            if bridge and time.time() - last >= 1.0:
                last = time.time()
                try:
                    bridge.status()
                except OSError:
                    pass
            time.sleep(0.05)

    def _restart_stream(self):
        """ffmpeg ends when the window is unmapped or resized (minimised, fullscreen toggle): grab it again."""
        if time.time() - self.stream_restarted < 1.0:
            return
        self.stream_restarted = time.time()
        old = self.stream
        if isinstance(old, BridgeFrames):
            old.stop()
            stream = BridgeFrames()
            try:
                stream.start()
            except OSError as error:
                stream.stop()
                self.error = f'bridge frames stopped; restart failed: {error}'
                return
            self.stream = stream
            return
        wid = find_game_window() or old.wid
        stream = Stream(wid)
        stream.seq = old.seq  # the viewport redraws on a new sequence number
        try:
            stream.start()
        except (OSError, subprocess.SubprocessError) as error:
            self.error = f'{old.error or "game window stream ended"}; restart failed: {error}'
            return
        self.stream = stream

    def _run_stream(self):
        while self.running:
            self.event.wait(0.5)
            self.event.clear()
            if self.stream and not self.stream.alive:
                self._restart_stream()
            self._sync_dof()
            self._sync_layer()
            self._sync_near()
            self._sync_second()
            with self.lock:
                view = self.wanted
            if view is None or view.close_to(self.sent):
                continue
            self.outside = not self.allowed(view)
            if self.outside:
                continue
            if not (self.con and self.con.alive):
                self.error = 'lost the game console'
                self.running = False
                break
            try:
                with self.shot_lock:
                    seq = self._place(view)
            except OSError as error:
                self.error = str(error)
                continue
            self.history.append((time.time(), view, seq))
            self.sent = view
            time.sleep(SEND_INTERVAL)

    def _run_shots(self):
        while self.running:
            self.event.wait(0.5)
            self.event.clear()
            with self.lock:
                view = self.wanted
            if view is None or view.close_to(self.sent):
                continue
            self.outside = not self.allowed(view)
            if self.outside:
                continue
            start = time.time()
            try:
                path = self.capture(view)
            except ConnectionError as error:
                self.error = str(error)
                self.running = False
                break
            except (OSError, ValueError, TimeoutError) as error:
                self.error = str(error)
                continue
            self.seq += 1
            # Two alternating files: Blender may still be reading the previous one.
            dest = os.path.join(self.cache, f'frame{self.seq % 2}.jpg')
            shutil.move(path, dest)
            self.frame = (dest, view, self.seq)
            self.timing = time.time() - start
            self.error = ''


_link = None
_shown = None  # (View, sequence) of the frame loaded into the image; set by the timer, read by view_draw
_stream_tex = None  # (stream sequence, GPUTexture, View) of the stream frame on the GPU
_stream_drawn = 0
_second_tex = None  # the same for view B
_second_drawn = 0


def link():
    return _link


def _image(path):
    img = bpy.data.images.get(FRAME)
    if img is None:
        img = bpy.data.images.load(path, check_existing=False)
        img.name = FRAME
    else:
        img.filepath = path
        img.reload()
    return img


_solid_shader = None


def solid_shader():
    """Headlit solid shading for the scene's own meshes, drawn over the game frame."""
    global _solid_shader
    if _solid_shader is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'mvp')
        info.push_constant('MAT4', 'model')
        info.push_constant('VEC4', 'color')
        info.push_constant('VEC3', 'light')
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_in(1, 'VEC3', 'nor')
        iface = gpu.types.GPUStageInterfaceInfo('dlr_solid_iface')
        iface.smooth('VEC3', 'world_nor')
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'frag')
        info.vertex_source('void main() { world_nor = mat3(model) * nor; gl_Position = mvp * vec4(pos, 1.0); }')
        info.fragment_source('void main() { float d = abs(dot(normalize(world_nor), light));'
                             ' frag = vec4(color.rgb * (0.2 + 0.8 * d), color.a); }')
        _solid_shader = gpu.shader.create_from_info(info)
    return _solid_shader


_packed_shaders = {}


def packed_shader(bgr=False):
    """Draws a stream frame uploaded as raw bytes: each R32F texel holds one RGBX pixel's four bytes. Unpacks
    them, flips rows (X11 is top-down) and decodes sRGB to linear, like an sRGB image texture would."""
    if bgr not in _packed_shaders:
        info = gpu.types.GPUShaderCreateInfo()
        info.sampler(0, 'FLOAT_2D', 'image')
        info.vertex_in(0, 'VEC2', 'pos')
        info.vertex_in(1, 'VEC2', 'texCoord')
        iface = gpu.types.GPUStageInterfaceInfo('dlr_packed_iface')
        iface.smooth('VEC2', 'uv')
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'frag')
        info.vertex_source('void main() { uv = texCoord; gl_Position = vec4(pos, 0.0, 1.0); }')
        info.fragment_source(
            'vec3 texel(ivec2 p) {'
            '  uint b = floatBitsToUint(texelFetch(image, p, 0).r);'
            '  vec3 c = vec3(float(b & 255u), float((b >> 8u) & 255u), float((b >> 16u) & 255u)) / 255.0;'
            + ('  c = c.bgr;' if bgr else '') +
            '  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));'
            '}'
            'void main() {'
            '  ivec2 size = textureSize(image, 0);'
            '  vec2 p = vec2(uv.x, 1.0 - uv.y) * vec2(size) - 0.5;'
            '  ivec2 i = ivec2(floor(p));'
            '  vec2 f = p - vec2(i);'
            '  ivec2 hi = size - 1;'
            '  vec3 a = texel(clamp(i, ivec2(0), hi)), b = texel(clamp(i + ivec2(1, 0), ivec2(0), hi));'
            '  vec3 c = texel(clamp(i + ivec2(0, 1), ivec2(0), hi)), d = texel(clamp(i + ivec2(1), ivec2(0), hi));'
            '  frag = vec4(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 1.0);'
            '}')
        _packed_shaders[bgr] = gpu.shader.create_from_info(info)
    return _packed_shaders[bgr]


def _frame_texture(frames, latest, region_width):
    """A bridge or stream frame's bytes as a texture. Bilinear is done in the shader: the texels are packed bytes,
    hardware filtering would blend their bit patterns. A frame twice the region's width goes up as every other
    pixel (the upload is the cost: ~16 ms for a 4K frame)."""
    w, h = frames.size
    texels = np.frombuffer(latest[0], np.float32)
    if w >= 2 * region_width:
        texels = np.ascontiguousarray(texels.reshape(h, w)[::2, ::2])
        h, w = texels.shape
    return gpu.types.GPUTexture((w, h), format='R32F', data=gpu.types.Buffer('FLOAT', w * h, texels))


def _stream_texture(lk, region_width):
    """The latest stream frame as a texture, uploaded once per new frame."""
    global _stream_tex
    latest = lk.stream.latest
    if latest is None:
        return None
    seq = latest[2]
    if _stream_tex is not None and not lk.shows_frame(latest[3] if len(latest) > 3 else None):
        return _stream_tex
    if _stream_tex is None or _stream_tex[0] != seq:
        view = lk.tagged_view(latest[3]['camera']) if len(latest) > 3 else lk.stream_view(latest[1])
        _stream_tex = (seq, _frame_texture(lk.stream, latest, region_width), view, lk.stream.bgr)
    return _stream_tex


def _second_texture(lk, region_width):
    """View B's latest frame as a texture, like _stream_texture."""
    global _second_tex
    second = lk.second
    latest = second.latest if second else None
    if latest is None:
        return None
    if _second_tex is not None and not lk.shows_frame(latest[3]):
        return _second_tex
    if _second_tex is None or _second_tex[0] != latest[2]:
        view = lk.tagged_view_b(latest[3]['camera'])
        _second_tex = (latest[2], _frame_texture(second, latest, region_width), view, second.bgr)
    return _second_tex


def sim_baking(scene):
    """A simulation bake (fluid, cloth, soft body, particles, rigid bodies) is running. Its job thread rewrites the
    baked object's mesh while it runs: reading evaluated meshes from the main thread meanwhile corrupted memory
    (Blender crashed part way through a Mantaflow bake while connected). ~2.5 ms on Midtown's 7700 objects."""
    world = scene.rigidbody_world
    if world is not None and world.point_cache is not None and world.point_cache.is_baking:
        return True
    for obj in scene.objects:
        modifiers = getattr(obj, 'modifiers', None)
        if not modifiers:
            continue
        for m in modifiers:
            if m.type == 'FLUID':
                if m.fluid_type == 'DOMAIN' and m.domain_settings.is_cache_baking_any:
                    return True
            elif m.type in ('CLOTH', 'SOFT_BODY') and m.point_cache.is_baking:
                return True
            elif m.type == 'PARTICLE_SYSTEM' and m.particle_system.point_cache.is_baking:
                return True
    return False


def _is_map_object(obj):
    """Objects of a built map: the game already draws them."""
    data = obj.data
    return (obj.get('dl_model') is not None or (data is not None and data.get('dl_model') is not None)
            or obj.name.startswith('cell_'))


def _slot_materials(obj):
    return tuple(slot.material.name if slot.material else '' for slot in obj.material_slots)


def _object_color(obj):
    for slot in obj.material_slots:
        if slot.material:
            return tuple(slot.material.diffuse_color)
    return (0.8, 0.8, 0.8, 1.0)


class DeadlockGameEngine(bpy.types.RenderEngine):
    bl_idname = ENGINE_ID
    bl_label = 'Deadlock (game)'
    bl_use_preview = False
    bl_use_shading_nodes_custom = False
    # The Cryptomatte ID buffer needs a GPU context. In the UI the engine's own one hung the next F12, so there the
    # drawing goes to the main thread (crypto.on_main_thread); in the background nothing else has one (gpu.init()
    # gets lost after the first render).
    bl_use_gpu_context = bpy.app.background

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batches = {}  # object name -> (batch, matrix_world, colour)

    def view_update(self, context, depsgraph):
        """Rebuild the solid batches of meshes whose geometry changed; transforms only update the matrix."""
        shader = solid_shader()
        rebuild = {u.id.original.name for u in depsgraph.updates
                   if isinstance(u.id, bpy.types.Object) and u.is_updated_geometry}
        lk = _link
        # An F12 render syncs from its own thread. The viewport's sync (every animation frame with the viewport in
        # Rendered shading) ran alongside it: two live-vertex batches in the shared file at once can copy one mesh's
        # rows, bone indices included, into another's buffer (the user's hat and head as a huge wedge, one frame).
        if lk and lk.render_shown is None and not bpy.app.is_job_running('RENDER'):
            lk.sync_puppets(depsgraph)
        if sim_baking(depsgraph.scene):
            return  # the stand-ins keep their last shape until the bake is done (sim_baking)
        puppets = set(lk.puppets) | set(lk.props) if lk else set()
        if lk and puppets and not lk.stream and any(
                isinstance(u.id, bpy.types.Object) and u.id.original.name in puppets for u in depsgraph.updates):
            # Screenshot mode only shoots when the view moves: a new pose needs a new shot too.
            lk.reshoot()
        seen = set()
        for inst in depsgraph.object_instances:
            obj = inst.object
            if inst.is_instance or obj.type not in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
                continue
            if _is_map_object(obj.original) or obj.original.get(collision.KEY):
                continue  # the game draws the map; its collision is only there for Blender's clicks and snapping
            if gamevolume.gas_domain(obj) is not None:
                continue  # drawn by the game as a volume (Volume in Game) or not at all, never as its box
            if 'dl_effect' in obj.original:
                continue  # particle cards are camera facing quads shaped by shaders: solid they're grey planes
            # The game draws posed rigs and game models itself.
            owner = puppet_armature(obj.original)
            if (owner is not None and owner.name in puppets) or obj.original.name in puppets:
                continue
            name = obj.original.name
            seen.add(name)
            old = self.batches.get(name)
            if old is None or name in rebuild:
                mesh = obj.to_mesh()
                mesh.calc_loop_triangles()
                n = len(mesh.loop_triangles)
                if not n:
                    obj.to_mesh_clear()
                    continue
                co = np.empty(len(mesh.vertices) * 3, np.float32)
                mesh.vertices.foreach_get('co', co)
                tri = np.empty(n * 3, np.int32)
                mesh.loop_triangles.foreach_get('vertices', tri)
                normals = np.empty(n * 9, np.float32)
                mesh.loop_triangles.foreach_get('split_normals', normals)
                pos = co.reshape(-1, 3)[tri]
                batch = batch_for_shader(shader, 'TRIS', {'pos': pos, 'nor': normals.reshape(-1, 3)})
                obj.to_mesh_clear()
            else:
                batch = old[0]
            self.batches[name] = (batch, obj.matrix_world.copy(), _object_color(obj.original))
        for name in set(self.batches) - seen:
            del self.batches[name]

    def view_draw(self, context, depsgraph):
        region, rv3d = context.region, context.region_data
        lk = _link
        if not rv3d.is_perspective:
            _draw_message(region, 'Deadlock (game) needs a perspective view')
            return
        role = lk.region_role(region) if lk else 'A'
        if lk is None or not lk.running:
            _draw_message(region, 'Not connected: Render Properties > Deadlock Game > Connect')
        elif role is None:
            _draw_message(region, 'Two Rendered viewports are live at most: switch one of the others to Solid')
        elif role == 'B':
            w, h = lk.stream.size
            view = game_view(rv3d.view_matrix.inverted(), rv3d.window_matrix, w / h, lk.min_vfov, True)
            lk.want_second(view)
            frame = _second_tex if _second_tex is not None else _second_texture(lk, region.width)
            if lk.second_error:
                _draw_message(region, f'Second view: {lk.second_error}')
            elif frame is not None and frame[2] is not None:
                self._draw_frame(rv3d.window_matrix, frame[1], w / h, frame[2], packed_shader(frame[3]))
        elif lk.stream:
            w, h = lk.stream.size
            view = game_view(rv3d.view_matrix.inverted(), rv3d.window_matrix, w / h, lk.min_vfov, bool(lk.bridge))
            lk.want(view)
            lk.want_dof(_viewport_dof(context, depsgraph, view, w / h))
            lk.want_layer(context.view_layer.dlr_game_viewport_layer)
            lk.want_near(_viewport_near(context, depsgraph))
            frame = _stream_tex if _stream_tex is not None else _stream_texture(lk, region.width)
            if lk.outside:
                _draw_message(region, 'Outside the game\'s play area: the game camera stays put until the view '
                                      'is back inside')
            elif frame is not None and frame[2] is not None:
                self._draw_frame(rv3d.window_matrix, frame[1], w / h, frame[2], packed_shader(frame[3]))
        else:
            img = bpy.data.images.get(FRAME)
            game_aspect = img.size[0] / img.size[1] if img and img.size[1] else 16 / 9
            lk.want(game_view(rv3d.view_matrix.inverted(), rv3d.window_matrix, game_aspect, lk.min_vfov,
                                bool(lk.bridge)))
            if lk.outside:
                _draw_message(region, 'Outside the game\'s play area: the game camera stays put until the view '
                                      'is back inside')
            elif _shown is not None and img is not None:
                self._draw_frame(rv3d.window_matrix, gpu.texture.from_image(img), game_aspect, _shown[0],
                                 gpu.shader.from_builtin('IMAGE'))
        self._draw_objects(rv3d)

    def _draw_frame(self, wm, texture, game_aspect, shot, shader):
        # The frame's corners in tangent space, through the region's projection (keeps camera-view shift/zoom).
        tv = math.tan(math.radians(shot.vfov) / 2)
        th = tv * game_aspect
        corners = [shot.from_game(u, v) for u, v in ((-th, -tv), (th, -tv), (th, tv), (-th, tv))]
        batch = batch_for_shader(shader, 'TRI_FAN', {
            'pos': [(wm[0][0] * u - wm[0][2], wm[1][1] * v - wm[1][2]) for u, v in corners],
            'texCoord': ((0, 0), (1, 0), (1, 1), (0, 1)),
        })
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(Matrix.Identity(4))
            shader.uniform_sampler('image', texture)
            batch.draw(shader)

    def _draw_objects(self, rv3d):
        if not self.batches:
            return
        shader = solid_shader()
        # Headlight: light along the view direction, so every face toward the camera is lit.
        light = (rv3d.view_matrix.inverted().to_3x3() @ Vector((0, 0, 1))).normalized()
        persp = rv3d.perspective_matrix
        framebuffer = gpu.state.active_framebuffer_get()
        framebuffer.clear(depth=1.0)
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(True)
        gpu.state.face_culling_set('NONE')
        shader.bind()
        shader.uniform_float('light', light)
        for batch, matrix, color in self.batches.values():
            shader.uniform_float('mvp', persp @ matrix)
            shader.uniform_float('model', matrix)
            shader.uniform_float('color', color)
            batch.draw(shader)
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')

    def render(self, depsgraph):
        scene = depsgraph.scene
        _full, (_x, _y, width, height) = render_region(scene.render)
        result = self.begin_result(0, 0, width, height)
        depth, proj, layers = None, None, {}
        self.matte = None
        self.extra_passes = {}
        self.characters = None
        try:
            self._game_size(scene)
            pixels, depth, proj, layers = self._render_blurred(depsgraph, scene, width, height)
        except Exception as error:
            self.report({'ERROR'}, f'Deadlock (game): {error}')
            pixels = np.zeros((width * height, 4), np.float32)
        if depth is None:
            depth = np.full((height, width), np.inf, np.float32)
        passes = result.layers[0].passes
        # Assigning the array converts it pixel by pixel (~1 s per HD frame); foreach_set copies the buffer.
        passes['Combined'].rect.foreach_set(np.ascontiguousarray(pixels, np.float32).ravel())
        z_pass = passes.get('Depth')
        if z_pass is not None:
            # Cycles' value for the sky: compositor nodes choke on inf
            z_pass.rect.foreach_set(np.ascontiguousarray(np.minimum(depth, 1e10), np.float32).ravel())
        mist_pass = passes.get('Mist')
        if mist_pass is not None:
            mist = np.ones((height, width), np.float32) if proj is None else _mist(depth, proj, scene.world)
            mist_pass.rect.foreach_set(np.ascontiguousarray(mist, np.float32).ravel())
        for name in ('Normal', 'Emit'):
            extra_pass = passes.get(name)
            if extra_pass is not None:
                rgb = self.extra_passes.get(name, np.zeros((width * height, 3), np.float32))
                extra_pass.rect.foreach_set(np.ascontiguousarray(rgb, np.float32).ravel())
        for name in all_layers(scene, depsgraph.view_layer):
            layer_pass = passes.get(name)
            if layer_pass is not None:
                rgba = layers[name][0] if name in layers else np.zeros((width * height, 4), np.float32)
                layer_pass.rect.foreach_set(np.ascontiguousarray(rgba, np.float32).ravel())
        kinds = crypto.wanted_kinds(depsgraph.view_layer)
        names = None
        if kinds and proj is not None:
            matte, names = self.matte or self._cryptomatte(depsgraph, scene, proj, depth, kinds)
            for name, rgba in matte.items():
                matte_pass = passes.get(name)
                if matte_pass is not None:
                    matte_pass.rect.foreach_set(rgba.ravel())
        self.end_result(result)
        if names is not None:
            # on the full result, as Cycles does: a tile's stamp data is dropped when it merges
            full = self.get_result()
            for kind in kinds:
                for key, value in crypto.metadata(depsgraph.view_layer, kind, names[kind]).items():
                    full.stamp_data_add_field(key, value)

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, 'Combined', 4, 'RGBA', 'COLOR')
        if renderlayer.use_pass_z:
            self.register_pass(scene, renderlayer, 'Depth', 1, 'Z', 'VALUE')
        if renderlayer.use_pass_mist:
            self.register_pass(scene, renderlayer, 'Mist', 1, 'Z', 'VALUE')
        if renderlayer.use_pass_normal:
            self.register_pass(scene, renderlayer, 'Normal', 3, 'XYZ', 'VECTOR')
        if renderlayer.use_pass_emit:
            self.register_pass(scene, renderlayer, 'Emit', 3, 'RGB', 'COLOR')
        for name in all_layers(scene, renderlayer):
            self.register_pass(scene, renderlayer, name, 4, 'RGBA', 'COLOR')
        for kind in crypto.wanted_kinds(renderlayer):
            for i in range(crypto.pass_count(renderlayer)):
                self.register_pass(scene, renderlayer, f'Crypto{kind}{i:02d}', 4, 'RGBA', 'COLOR')

    def _cryptomatte(self, depsgraph, scene, proj, depth, kinds):
        """(passes, names) of the scene as the depsgraph has it now, against the game depth of the same camera."""
        camera = scene.camera.evaluated_get(depsgraph)
        link = _link
        # exported meshes (unscaled) are Blender's own geometry, drawn as any mesh
        props = {name: prop.model for name, prop in list(link.props.items())
                 if not prop.unscaled} if link is not None else {}
        game = game_dir()
        stats = {}
        try:
            # Blender's renderers and game_view ignore camera scale (a camera under a scaled rig); with it the IDs'
            # depth is off by the scale and no sample meets the game depth
            out = crypto.passes(depsgraph, camera.matrix_world.normalized().inverted(), proj, depth, kinds,
                                depsgraph.view_layer.pass_cryptomatte_depth, self.characters, props,
                                lambda model: modelgeo.triangles(model, game), stats)
        except Exception as error:
            gamelaunch.log(f'cryptomatte: no passes: {error!r}')
            self.report({'WARNING'}, f'Deadlock (game): no Cryptomatte passes: {error}')
            return {}, None
        self._log_cryptomatte(scene, link, stats)
        return out

    def _log_cryptomatte(self, scene, link, stats):
        """game.log lines on how the scene's objects met the game depth: the first frame of a render, then frames
        that match poorly. A failed match leaves every ID on the game's fallbacks with no error anywhere else."""
        drawn, matched = stats.get('drawn', 0), stats.get('matched', 0)
        share = matched / drawn if drawn else 0.0
        poor = stats.get('draws', 0) > 0 and share < CRYPTO_POOR_MATCH
        first = not self.__dict__.get('crypto_logged')
        if not (first or poor):
            return
        self.crypto_logged = True
        names = stats.get('names', {})
        bridge = link.bridge if link is not None else None
        width, height = stats.get('size', (0, 0))
        gamelaunch.log(
            f'cryptomatte: frame {scene.frame_current} render {width}x{height} x{stats.get("side")} samples, game '
            f'{bridge.size if bridge else None}, near {getattr(link, "near_z", None)} u, '
            f'{stats.get("draws", 0)} meshes drawn, game depth {stats.get("game_finite", 0)}/{stats.get("pixels", 0)} '
            f'px finite: matched {matched}/{drawn} samples ({share:.1%})'
            + (', ID buffer empty' if stats.get('draws') and not drawn else ''))
        objects = sorted(stats.get('objects', {}).items(), key=lambda kv: -kv[1][0])
        if objects:
            gamelaunch.log('cryptomatte:   objects ' + ', '.join(
                f'{names.get(h, hex(h))} {m}/{n}' for h, (n, m) in objects[:CRYPTO_LOG_OBJECTS])
                + (f', +{len(objects) - CRYPTO_LOG_OBJECTS} more' if len(objects) > CRYPTO_LOG_OBJECTS else ''))
        if stats.get('misses'):
            ratio = stats.get('ratio')
            gamelaunch.log('cryptomatte:   unmatched blender/game z median '
                           + (f'{ratio:.3f}' if ratio is not None else 'n/a (game depth empty there)') + ', at '
                           + ', '.join(f'({x},{y}) {bz:.3f}/{gz:.3f} m' for x, y, bz, gz in stats['misses']))
        if poor:
            self._warn_once('crypto_match', 'Deadlock (game): Cryptomatte: almost none of the scene\'s objects '
                                            'matched the game\'s depth, their IDs fell back to the game\'s '
                                            '(details in the add-on\'s game.log, Export Logs)')

    def _warn_once(self, key, text):
        warned = self.__dict__.setdefault('warned', set())  # animation renders come through here every frame
        if key not in warned:
            warned.add(key)
            self.report({'WARNING'}, text)

    def _game_size(self, scene):
        """Has the game draw this render at the size scene.dlr_game_render_size asks for."""
        lk = _link
        if lk is None or not lk.running or not lk.bridge:
            return
        size, note = game_render_size(scene, lk)
        if note and not getattr(self, 'warned_size', False):
            self.warned_size = True  # animation renders come through here every frame
            self.report({'WARNING'}, f'Deadlock (game): {note}')
        if not lk.use_render_size(size) and size and not getattr(self, 'warned_size', False):
            self.warned_size = True
            self.report({'WARNING'}, 'Deadlock (game): this game session can\'t draw bigger than its window '
                                     '(restart Deadlock from Blender after updating the add-on)')

    def _render_blurred(self, depsgraph, scene, width, height):
        """_render_pixels, or with motion blur the weighted mean of captures at subframes across the shutter. Depth,
        the passes and depth of field come from the capture nearest the frame itself."""
        frame = scene.frame_current
        samples = shutter_samples(scene)
        if len(samples) < 2:
            return self._render_pixels(depsgraph, scene, width, height)
        nearest = min(range(len(samples)), key=lambda i: abs(samples[i][0]))
        total, weights, z, proj, layers = None, 0.0, None, None, {}
        try:
            for i, (offset, weight) in enumerate(samples):
                if total is not None and self.test_break():
                    break
                at = frame + offset
                self.frame_set(math.floor(at), at - math.floor(at))
                pixels, depth, matrix, sample_layers = self._render_pixels(depsgraph, scene, width, height, at,
                                                                           defocus=False,
                                                                           characters=i == nearest)
                total = pixels * np.float32(weight) if total is None else total + pixels * np.float32(weight)
                weights += weight
                for name, (rgba, layer_z) in sample_layers.items():
                    rgba = rgba * np.float32(weight)
                    layers[name] = (rgba if name not in layers else layers[name][0] + rgba,
                                    layer_z if i == nearest or name not in layers else layers[name][1])
                if i == nearest:
                    z, proj = depth, matrix
                    kinds = crypto.wanted_kinds(depsgraph.view_layer)
                    if kinds and depth is not None:
                        # here, not after the shutter: the IDs need this subframe's camera and poses, as the depth
                        self.matte = self._cryptomatte(depsgraph, scene, matrix, depth, kinds)
                self.update_progress((i + 1) / len(samples))
        finally:
            self.frame_set(frame, 0.0)
        pixels = total / np.float32(max(weights, 1e-6))
        if not scene.render.film_transparent:
            pixels[:, 3] = 1.0
        layers = {name: (rgba / np.float32(max(weights, 1e-6)), layer_z) for name, (rgba, layer_z) in layers.items()}
        camera = scene.camera.evaluated_get(depsgraph)
        if z is not None and camera.data.dof.use_dof and camera.data.type == 'PERSP':
            pixels = _defocus(pixels.reshape(height, width, 4), z, camera, depsgraph, proj, width,
                              premultiplied=scene.render.film_transparent).reshape(-1, 4)
            layers = _defocus_layers(layers, z, camera, depsgraph, proj, width, height)
        return pixels, z, proj, layers

    def _render_pixels(self, depsgraph, scene, width, height, frame_number=None, defocus=True, characters=True):
        lk = _link
        if lk is None or not lk.running:
            raise ConnectionError('not connected to the game (Render Properties > Deadlock Game > Connect)')
        if scene.camera is None:
            raise ValueError('the scene has no camera')
        # The original camera isn't moved to the frame in animation renders (own depsgraph): use the evaluated one.
        camera = scene.camera.evaluated_get(depsgraph)
        render = scene.render
        (full_w, full_h), region = render_region(render)
        proj = camera.calc_matrix_camera(depsgraph, x=full_w, y=full_h, scale_x=render.pixel_aspect_x,
                                         scale_y=render.pixel_aspect_y)
        proj = region_proj(proj, full_w, full_h, *region)
        w, h = lk.bridge.size if lk.bridge else (16, 9)
        view = game_view(camera.matrix_world, proj, w / h, lk.min_vfov, bool(lk.bridge))
        wide = view.too_wide()
        if wide and not getattr(self, 'warned_wide', False):
            self.warned_wide = True  # animation and DOF renders come through here many times
            self.report({'WARNING'}, f'Deadlock (game): {wide}')
        # Before the puppets: their entities only reach the client near the hero.
        if frame_number is None:
            frame_number = scene.frame_current + scene.frame_subframe
        first = lk.render_frame is None
        lk.rest(False)
        # until render_complete/cancel: a viewport sync meanwhile must not bring the hidden ones back
        lk.render_shown = {inst.original.name for inst in depsgraph.objects}
        moved = lk.follow_render(view.pos)
        lk.sync_puppets(depsgraph, mesh_settle=0.0)
        if matbake.busy():
            # a material only a bake shows: the frame must not have the stand-in
            lk.mesh_changed(materials=matbake.wait())
            lk.sync_puppets(depsgraph, mesh_settle=0.0)
        if lk.puppets or lk.props:
            # Entities move through server ticks: wait before the clock stops; later frames move during the step.
            lk.send_poses(depsgraph, settle=2.0 if first or moved else 0.0, ticks=PAWN_STREAM_TICKS if moved else 0)
        lk.settle_toggles()
        time.sleep(max(lk.streaming(), lk.spawned_at + PROP_DRAW_IN - time.time()))
        lk.advance(frame_number, render.fps / render.fps_base)
        lk.retime_effects(depsgraph, frame_number)
        # a replay's seek can make its entities anew: their slots bind again with this send
        if (lk.puppets or lk.props) and (not first or lk.replay is not None):
            lk.send_poses(depsgraph, settle=1.0)
        lk.hold_viewport(True)
        lk.set_near(camera.data.clip_start / UNIT)
        use_dof = camera.data.dof.use_dof and camera.data.type == 'PERSP'
        layer = depsgraph.view_layer
        layer_names = wanted_layers(layer)
        solos = {name: lk.rig_entities(scene, arm_name) for name, arm_name in character_layers(scene, layer).items()}
        layer_names += list(solos)
        linear = scene.dlr_game_colour == 'LINEAR'
        views = {name: mode for name, mode, on in (('Normal', NORMAL_VIEW, layer.use_pass_normal),
                                                   ('Emit', EMISSION_VIEW, layer.use_pass_emit)) if on and characters}
        want_depth = (use_dof or layer.use_pass_z or layer.use_pass_mist or bool(layer_names)
                      or bool(crypto.wanted_kinds(layer)) or linear or bool(views))
        z = None
        game_layers = {}
        masks = {}
        debug = {}
        self.characters = None
        if want_depth and isinstance(lk.stream, BridgeFrames) and lk.bridge:
            with lk.shot_lock:
                frame = None
                if linear:
                    try:
                        _display, z, frame = capture_with_depth(lk, view, hdr=True)
                    except OSError as error:
                        self._warn_once('hdr', f'Deadlock (game): the game\'s picture instead of Scene Linear: {error}')
                        linear = False
                if frame is None:
                    frame, z = capture_with_depth(lk, view)
                for name, mode in views.items():
                    try:
                        debug[name] = capture_emission(lk, view, frame if linear else None) if name == 'Emit' else \
                            capture_debug_view(lk, view, mode)
                    except (OSError, TimeoutError) as error:
                        label = 'Emission' if name == 'Emit' else name
                        self._warn_once(name, f'Deadlock (game): no {label} pass: {error}')
                if layer_names:
                    try:
                        game_layers = capture_layers(lk, view, layer_names, z, masks, linear, solos, frame)
                    except (OSError, TimeoutError) as error:
                        self.report({'WARNING'}, f'Deadlock (game): no render layers: {error}')
                    missing = [name for name in solos if name not in game_layers]
                    if missing and game_layers:
                        self._warn_once('solo', 'Deadlock (game): no layer of each character: this game\'s bridge '
                                                'is older than the add-on (start Deadlock again from Blender)')
                if characters and crypto.wanted_kinds(layer) and 'Characters' not in masks:
                    try:
                        masks['Characters'] = capture_character_mask(lk, view, z)
                    except (OSError, TimeoutError, ConnectionError) as error:
                        self.report({'WARNING'}, f'Deadlock (game): Cryptomatte without characters: {error}')
        elif lk.stream and lk.bridge:
            frame = lk.capture_stream(view)
        else:
            path = lk.capture(view, 'png_screenshot', settle=0.25)
            try:
                frame = _load_linear(path)
            finally:
                os.remove(path)
        lk.rest(True)
        if want_depth and z is None:
            self.report({'WARNING'}, 'Deadlock (game): depth of field, Scene Linear, the Z, Mist, Normal, Emission '
                                     'and Cryptomatte passes and the layers need the bridge\'s frame capture (no '
                                     'game depth in this session)')
        pixels = _resample(frame, view, proj, width, height)
        if z is None:
            return pixels, None, None, {}
        z = _resample_nearest(z, view, proj, width, height) * np.float32(UNIT)
        far, transparent = camera.data.clip_end, render.film_transparent
        pixels, z = _clip_far(pixels, z, far, transparent)
        if 'Characters' in masks:
            self.characters = _resample_nearest(masks['Characters'], view, proj, width, height)
        for name, (colour, debug_z) in debug.items():
            if name == 'Normal':
                colour = np.concatenate((normals_from_view(colour, debug_z), colour[..., 3:]), axis=-1)
            rgb = _resample(colour, view, proj, width, height)[:, :3].copy()
            if name == 'Normal':
                length = np.linalg.norm(rgb, axis=-1, keepdims=True)
                rgb = np.where(length > 1e-4, rgb / np.maximum(length, 1e-4), np.float32(0))
            rgb[~(z.reshape(-1) <= np.float32(far))] = 0.0
            self.extra_passes[name] = rgb.astype(np.float32)
        layers = {}
        for name, (rgba, layer_z) in game_layers.items():
            rgba = _resample(rgba, view, proj, width, height)
            layer_z = _resample_nearest(layer_z, view, proj, width, height) * np.float32(UNIT)
            # Effects: no depth of their own, drawn over whatever is behind. Shadows: a multiplier, opaque everywhere.
            if name not in ('Effects', SHADOW_LAYER):
                rgba, layer_z = _clip_far(rgba, layer_z, far, transparent)
            layers[name] = (rgba, layer_z)
        if use_dof and defocus:
            pixels = _defocus(pixels.reshape(height, width, 4), z, camera, depsgraph, proj, width,
                              premultiplied=transparent).reshape(-1, 4)
            layers = _defocus_layers(layers, z, camera, depsgraph, proj, width, height)
        return pixels, z, proj, layers


def game_render_size(scene, lk):
    """(size, note): the (w, h) the game should draw a render of this scene at, None for its window's size, and
    why it was cut down (or '')."""
    mode = scene.dlr_game_render_size
    if mode == 'WINDOW':
        return None, ''
    (w, h), _region = render_region(scene.render)
    if mode == 'DOUBLE':
        w, h = w * 2, h * 2
    status = lk.bridge.render_size()
    if status is None or not status['state']:
        return None, ''
    window = status['window'] if status['window'][1] else lk.bridge.size
    if w <= window[0] and h <= window[1]:
        return None, ''  # the window's frames, averaged down, are as sharp or sharper
    note = ''
    scale = min(1.0, RENDER_SIZE_MAX / max(w, h))
    current = status['size'] if status['size'][1] else window
    if status['budget_mb']:
        free = status['budget_mb'] * RENDER_MEMORY_SHARE * 2 ** 20 - status['usage_mb'] * 2 ** 20
        most = current[0] * current[1] + max(0.0, free) / RENDER_BYTES_PER_PIXEL
    else:
        most = RENDER_PIXELS_UNKNOWN
    if w * h * scale * scale > most:
        scale = math.sqrt(most / (w * h))
        note = 'not enough video memory'
    elif scale < 1:
        note = f'more than {RENDER_SIZE_MAX} pixels a side'
    if scale < 1:
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
        if w <= window[0] and h <= window[1]:
            return None, f'{note}: the game draws at its window\'s size'
        note = f'{note}: the game draws at {w} x {h}'
    return (w, h), note


def render_region(render):
    """((full width, full height), (x, y, width, height)) of an F12 in pixels. Blender's own integer rules
    (BKE_render_resolution, the border's disprect): with a Render Region the result Blender hands the engine is the
    region's size, cropped or not."""
    full_w = render.resolution_x * render.resolution_percentage // 100
    full_h = render.resolution_y * render.resolution_percentage // 100
    if not render.use_border:
        return (full_w, full_h), (0, 0, full_w, full_h)
    # float32 products as in C: 0.7 * 360 is 252 there, 251.99999 in doubles
    fw, fh = np.float32(full_w), np.float32(full_h)
    x0, x1 = (int(np.float32(render.border_min_x) * fw), int(np.float32(render.border_max_x) * fw))
    y0, y1 = (int(np.float32(render.border_min_y) * fh), int(np.float32(render.border_max_y) * fh))
    return (full_w, full_h), (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))


def region_proj(proj, full_w, full_h, x, y, width, height):
    """The camera projection narrowed to a pixel rectangle of the full frame (ndc = P00 u - P02 per axis)."""
    if (x, y, width, height) == (0, 0, full_w, full_h):
        return proj
    proj = proj.copy()
    for axis, start, size, full in ((0, x, width, full_w), (1, y, height, full_h)):
        lo, hi = 2 * start / full - 1, 2 * (start + size) / full - 1
        scale = 2 / (hi - lo)
        proj[axis][axis] *= scale
        proj[axis][2] = (proj[axis][2] + (lo + hi) / 2) * scale
    return proj


def motion_blur_steps(scene):
    """Captures per blurred frame: EEVEE's Steps field (user 2026-11-27). Its default of 1 would be a sharp frame,
    so 1 means 8."""
    steps = scene.eevee.motion_blur_steps
    return MOTION_BLUR_STEPS if steps <= 1 else steps


def shutter_samples(scene):
    """(frame offset, weight) per motion blur capture: the middles of equal slices of the shutter, weighted by the
    shutter curve like Cycles. Empty when motion blur is off."""
    render = scene.render
    count = motion_blur_steps(scene)
    if not render.use_motion_blur or render.motion_blur_shutter <= 0 or count < 2:
        return []
    shutter = render.motion_blur_shutter
    start = {'START': 0.0, 'CENTER': -shutter / 2, 'END': -shutter}[render.motion_blur_position]
    curve = render.motion_blur_shutter_curve
    curve.initialize()
    samples = []
    for i in range(count):
        x = (i + 0.5) / count
        samples.append((start + shutter * x, max(curve.evaluate(curve.curves[0], x), 0.0)))
    if sum(w for _o, w in samples) <= 0:
        return [(o, 1.0) for o, _w in samples]
    # a zero weight would cost a whole capture for nothing
    return [(o, w) for o, w in samples if w > 0]


def _mist(z, proj, world):
    """Cycles' Mist pass from view-axis depth: distance along each pixel's ray through the world's mist start,
    depth and falloff, 1 for the sky."""
    h, w = z.shape
    (u0, u1), (v0, v1) = tangent_extents(proj)
    u = u0 + (np.arange(w, dtype=np.float32) + 0.5) / w * (u1 - u0)
    v = v0 + (np.arange(h, dtype=np.float32) + 0.5) / h * (v1 - v0)
    dist = z * np.sqrt(1 + u[None, :] ** 2 + v[:, None] ** 2)
    settings = world.mist_settings if world is not None else None
    start, depth, falloff = (settings.start, settings.depth, settings.falloff) if settings else (5.0, 25.0,
                                                                                                'QUADRATIC')
    with np.errstate(invalid='ignore'):
        mist = np.clip((dist - start) / max(depth, 1e-6), 0.0, 1.0)
    mist = np.where(np.isfinite(dist), mist, 1.0)
    return mist ** {'LINEAR': 1.0, 'QUADRATIC': 2.0, 'INVERSE_QUADRATIC': 0.5}[falloff]


def _focus_distance(camera, depsgraph):
    """Blender's rule: the focus object's (or bone's) distance along the camera's view axis, else the distance."""
    settings = camera.data.dof
    target = settings.focus_object
    if target is None:
        return settings.focus_distance
    target = target.evaluated_get(depsgraph)
    point = target.matrix_world.translation
    if target.type == 'ARMATURE' and settings.focus_subtarget:
        bone = target.pose.bones.get(settings.focus_subtarget)
        if bone is not None:
            point = target.matrix_world @ bone.head
    forward = -(camera.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    return max(forward.dot(point - camera.matrix_world.translation), 1e-3)


def game_dof(camera, depsgraph, view, game_aspect):
    """The game's own depth of field settings (GAME_DOF cvars) that blur like the camera's DOF in a game frame of
    this view, or None when the camera has none. The game blurs a pixel by A S |1 - zf/z| / (zf - f) of the image
    plane's tangent, f = S / (2 tan(hfov / 2)) (decompiled depthoffield_cs and its client setup; notes), Blender
    by A/2 |1 - zf/z| / (zf - f) with its own A and f (dof.coc_radius); the sensor is picked so both f agree."""
    settings = camera.data.dof
    if not settings.use_dof or camera.data.type != 'PERSP':
        return None
    to_game = 1.0 / UNIT
    lens = camera.data.lens * 1e-3 / depsgraph.scene.unit_settings.scale_length * to_game
    aperture = lens / max(settings.aperture_fstop, 1e-3)
    focus = max(_focus_distance(camera, depsgraph) * to_game, lens * 1.001)
    half_tangent = math.tan(math.radians(view.vfov) / 2) * game_aspect
    sensor = min(max(2 * half_tangent * lens, GAME_DOF_SENSOR[0]), GAME_DOF_SENSOR[1])
    focal = sensor / (2 * half_tangent)
    game_focus = min(max(focus, focal * 1.001), GAME_DOF_FOCUS_MAX)
    diameter = 0.5 * aperture * (game_focus - focal) / ((focus - lens) * sensor)
    return {GAME_DOF + 'mode': 0, GAME_DOF + 'focus_distance': round(game_focus, 3),
            GAME_DOF + 'aperture_diameter': round(min(diameter, GAME_DOF_APERTURE_MAX), 5),
            GAME_DOF + 'sensor_size': round(sensor, 5)}


def _viewport_dof(context, depsgraph, view, game_aspect):
    """Through the scene camera the viewport shows its depth of field, as EEVEE does."""
    camera = context.scene.camera
    if camera is None or context.region_data.view_perspective != 'CAMERA':
        return None
    return game_dof(camera.evaluated_get(depsgraph), depsgraph, view, game_aspect)


def _viewport_near(context, depsgraph):
    """The viewport's Clip Start in game units: the scene camera's through it, else the view's."""
    camera = context.scene.camera
    if camera is not None and context.region_data.view_perspective == 'CAMERA':
        return camera.evaluated_get(depsgraph).data.clip_start / UNIT
    return context.space_data.clip_start / UNIT


def _clip_far(pixels, z, far, transparent):
    """Past Clip End (the game's far plane is infinite) there is no depth, as for the sky; with Film > Transparent
    no pixels either (sky included, as Blender leaves the world out). pixels: (n, 4), z: (h, w)."""
    beyond = ~(z <= np.float32(far))
    z = np.where(beyond, np.float32(np.inf), z)
    if transparent:
        pixels = np.where(beyond.reshape(-1, 1), np.float32(0), pixels)
    return pixels, z


def _defocus(rgba, z, camera, depsgraph, proj, width, premultiplied=False):
    settings = camera.data.dof
    # Lens in scene units, the way Cycles scales the aperture (mm, then the unit scale).
    lens = camera.data.lens * 1e-3 / depsgraph.scene.unit_settings.scale_length
    radius = dof.coc_radius(z, _focus_distance(camera, depsgraph), lens, settings.aperture_fstop,
                            proj[0][0] * width / 2)
    return dof.defocus(rgba, radius, settings.aperture_blades, settings.aperture_rotation, settings.aperture_ratio,
                       premultiplied)


def _defocus_layers(layers, z, camera, depsgraph, proj, width, height):
    """Each layer blurred by its own depth; Effects draw none and take the full frame's."""
    out = {}
    for name, (rgba, layer_z) in layers.items():
        depth = z if name == 'Effects' else np.where(np.isfinite(layer_z), layer_z, z)
        blurred = _defocus(rgba.reshape(height, width, 4), depth, camera, depsgraph, proj, width, premultiplied=True)
        out[name] = (blurred.reshape(-1, 4), layer_z)
    return out


def wanted_layers(view_layer):
    """The render layers (RENDER_LAYERS) ticked in View Layer > Passes, in that order."""
    return [name for name in RENDER_LAYERS if getattr(view_layer, f'dlr_game_layer_{name.lower()}', False)]


def character_layers(scene, view_layer):
    """{pass name: armature name} of the layer of each character (Each Character ticked): every Deadlock rig the
    render shows."""
    if not getattr(view_layer, 'dlr_game_layer_each_character', False):
        return {}
    shown = view_layer.objects
    rigs = sorted(obj.name for obj in scene.objects if obj.type == 'ARMATURE' and not obj.hide_render
                  and obj.name in shown and _arm_model(obj))
    # a dot splits an EXR channel name into layer.pass.channel
    return {CHARACTER_LAYER + name.replace('.', '_'): name for name in rigs}


def all_layers(scene, view_layer):
    return wanted_layers(view_layer) + (list(character_layers(scene, view_layer)) if scene is not None else [])


def _load_linear(path):
    """A screenshot as linear float RGBA, rows bottom-up (Blender's order)."""
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img)
    rgb = buf.reshape(h, w, 4)
    # Byte images keep their sRGB encoding in .pixels; the render result wants linear.
    c = rgb[..., :3]
    rgb[..., :3] = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    rgb[..., 3] = 1.0
    return rgb


def _resample(frame, view, proj, width, height):
    """The scene camera's view out of a centred game frame, bilinear."""
    fh, fw = frame.shape[:2]
    tv = math.tan(math.radians(view.vfov) / 2)
    th = tv * fw / fh
    (u0, u1), (v0, v1) = tangent_extents(proj)
    # Game pixels per output pixel: from 2 up, average blocks first (supersampling; bilinear alone would skip
    # most of the game's pixels and alias).
    k = int(min(fw * (u1 - u0) / (2 * th) / width, fh * (v1 - v0) / (2 * tv) / height))
    if k == 2:
        fh, fw = fh // 2, fw // 2
        f = frame[:fh * 2, :fw * 2]
        frame = (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2]) * np.float32(0.25)
    elif k > 2:
        fh, fw = fh // k, fw // k
        frame = frame[:fh * k, :fw * k].reshape(fh, k, fw, k, 4).mean(axis=(1, 3), dtype=np.float32)
    u = u0 + (np.arange(width) + 0.5) / width * (u1 - u0)
    v = v0 + (np.arange(height) + 0.5) / height * (v1 - v0)
    if view.turn:
        return _resample_turned(frame, view, u, v, th, tv)
    x = (u + th) / (2 * th) * fw - 0.5
    y = (v + tv) / (2 * tv) * fh - 0.5
    if (fw, fh) == (width, height) and np.abs(x - np.arange(width)).max() < 0.01 and \
            np.abs(y - np.arange(height)).max() < 0.01:
        return frame.reshape(-1, 4)  # the game drew exactly this view: no resampling blur
    x = np.clip(x, 0, fw - 1.001)
    y = np.clip(y, 0, fh - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0).astype(np.float32)[None, :, None], (y - y0).astype(np.float32)[:, None, None]
    rows = np.unique(np.concatenate([y0, y0 + 1]))
    # Separable: the needed rows across, then down.
    across = frame[rows][:, x0] * (1 - fx) + frame[rows][:, x0 + 1] * fx
    at = np.searchsorted(rows, y0)
    return (across[at] * (1 - fy) + across[at + 1] * fy).reshape(-1, 4)


def _resample_nearest(values, view, proj, width, height):
    """The scene camera's view out of a centred game image, nearest texel (depth must not blend across edges)."""
    fh, fw = values.shape[:2]
    tv = math.tan(math.radians(view.vfov) / 2)
    th = tv * fw / fh
    (u0, u1), (v0, v1) = tangent_extents(proj)
    u = u0 + (np.arange(width) + 0.5) / width * (u1 - u0)
    v = v0 + (np.arange(height) + 0.5) / height * (v1 - v0)
    if view.turn:
        gu, gv = view.to_game(u[None, :], v[:, None])
        x = np.clip(((gu + th) / (2 * th) * fw).astype(np.int32), 0, fw - 1)
        y = np.clip(((gv + tv) / (2 * tv) * fh).astype(np.int32), 0, fh - 1)
        return values[y, x]
    x = np.clip(((u + th) / (2 * th) * fw).astype(np.int32), 0, fw - 1)
    y = np.clip(((v + tv) / (2 * tv) * fh).astype(np.int32), 0, fh - 1)
    return values[y][:, x]


def _resample_turned(frame, view, u, v, th, tv):
    """_resample for a level game frame under a rolled Blender view: bilinear at each pixel's rotated spot."""
    fh, fw = frame.shape[:2]
    gu, gv = view.to_game(u[None, :], v[:, None])
    x = np.clip((gu + th) / (2 * th) * fw - 0.5, 0, fw - 1.001)
    y = np.clip((gv + tv) / (2 * tv) * fh - 0.5, 0, fh - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0).astype(np.float32)[..., None], (y - y0).astype(np.float32)[..., None]
    top = frame[y0, x0] * (1 - fx) + frame[y0, x0 + 1] * fx
    bottom = frame[y0 + 1, x0] * (1 - fx) + frame[y0 + 1, x0 + 1] * fx
    return (top * (1 - fy) + bottom * fy).reshape(-1, 4)


def _draw_message(region, text):
    blf.size(0, 16)
    width, _ = blf.dimensions(0, text)
    blf.position(0, max(10, (region.width - width) / 2), region.height / 2, 0)
    blf.color(0, 1.0, 0.75, 0.3, 1.0)
    blf.draw(0, text)


_outside_shown = False


def camera_frame(context, width, height):
    """The game's view of the scene camera as linear float RGBA (rows bottom-up), width x height."""
    lk = _link
    if lk is None or not lk.running or not (lk.stream and lk.bridge):
        raise ConnectionError('not connected to a game session with the camera bridge')
    scene = context.scene
    camera = scene.camera
    if camera is None:
        raise ValueError('the scene has no camera')
    depsgraph = context.evaluated_depsgraph_get()
    proj = camera.calc_matrix_camera(depsgraph, x=width, y=height, scale_x=scene.render.pixel_aspect_x,
                                     scale_y=scene.render.pixel_aspect_y)
    w, h = lk.bridge.size
    view = game_view(camera.matrix_world, proj, w / h, lk.min_vfov)
    lk.capture_stream(view)
    # Again once the game has drawn the new view a while: streamed textures, temporal AA and fog settle.
    time.sleep(0.5)
    return _resample(lk.capture_stream(view), view, proj, width, height)


def capture_with_depth(lk, view, hdr=False, target=0):
    """A bridge frame of this view and the game depth of the same camera (game units, view axis, inf for sky);
    hdr: (frame, depth, the scene pass target of the depth's frame: 0 the HDR colour, SCENE_TARGETS)."""
    # Held across both: a Rendered viewport's view thread placing its camera between the frame and the depth grab
    # gave the depth of the viewport's view (its seq then also passed the tag check).
    with lk.shot_lock:
        for _ in range(3):
            rgb = lk.capture_stream(view)
            if hdr:
                z, tags, colour = lk.stream.depth(hdr=True, target=target)
            else:
                (z, tags), colour = lk.stream.depth(), None
            if tags['camera'] == lk.bridge.seq:
                return (rgb, z, colour) if hdr else (rgb, z)
    raise TimeoutError('the game depth never showed this camera')


def decode_dxgi(rows, fmt, w):
    """(h, stride) uint8 rows of a DXGI format as float32 RGBA (h, w, 4)."""
    h = rows.shape[0]
    if fmt in (9, 10, 11):  # R16G16B16A16 (TYPELESS as the game views it: FLOAT)
        texels = np.ascontiguousarray(rows[:, :w * 8]).view(np.float16 if fmt != 11 else np.uint16).reshape(h, w, 4)
        return texels.astype(np.float32) * np.float32(1 / 65535 if fmt == 11 else 1)
    words = np.ascontiguousarray(rows[:, :w * 4]).view(np.uint32).reshape(h, w)
    out = np.zeros((h, w, 4), np.float32)
    if fmt in (23, 24):  # R10G10B10A2 (TYPELESS as UNORM)
        for i in range(3):
            out[..., i] = ((words >> (10 * i)) & 1023) / np.float32(1023)
        out[..., 3] = (words >> 30) / np.float32(3)
    elif fmt in (27, 28, 29):  # R8G8B8A8
        out[:] = words.view(np.uint8).reshape(h, w, 4) / np.float32(255)
    elif fmt in (33, 34, 35):  # R16G16 (TYPELESS as UNORM, the Vulkan build's view)
        pairs = words.view(np.uint16).reshape(h, w, 2)
        out[..., :2] = pairs.view(np.float16) if fmt == 34 else pairs / np.float32(65535)
    else:
        raise OSError(f'the game sent a scene target in DXGI format {fmt}')
    return out


def capture_debug_view(lk, view, mode, cvars=None):
    """The HDR scene colour of this view drawn in a mat_fullbright debug view (NORMAL_VIEW, EMISSION_VIEW) with
    these cvars set too, and its depth; the game's own settings again after."""
    settings = {'mat_fullbright': str(mode), **(cvars or {})}
    before = {name: '0' if name == 'mat_fullbright' else '1' for name in settings}
    before.update(lk.con.read_cvars(list(settings)))
    lk.con.printed(*(f'{name} {value}' for name, value in settings.items()))
    try:
        time.sleep(LAYER_SETTLE)
        _rgb, z, colour = capture_with_depth(lk, view, hdr=True)
    finally:
        try:
            lk.con.printed(*(f'{name} {value}' for name, value in before.items()))
        except TimeoutError:
            pass
        time.sleep(LAYER_SETTLE)
    return colour, z


def capture_emission(lk, view, lit=None):
    """Emission and its depth: the lit HDR colour where the G-buffer marks self-illumination (deferred, so
    EMISSION_VIEW leaves it out; the light on those pixels is ~15 % of them on the Hideout's lit windows), elsewhere
    EMISSION_VIEW unlit (effects, flames, fire, translucent self-illumination: forward, drawn over the deferred
    self-illumination in the lit colour). lit: the HDR colour of this view if taken already."""
    _rgb, _z, gbuffer = capture_with_depth(lk, view, hdr=True, target=SELF_ILLUM_TARGET)
    if lit is None:
        _rgb, _z, lit = capture_with_depth(lk, view, hdr=True)
    unlit, z = capture_debug_view(lk, view, EMISSION_VIEW, EMISSION_CVARS)
    if not gbuffer.shape == lit.shape == unlit.shape:
        raise OSError('the game\'s frames changed size during the Emission pass')
    glows = gbuffer[..., SELF_ILLUM_CHANNEL] > SELF_ILLUM_MIN
    return np.where(glows[..., None], lit, unlit), z


def normals_from_view(colour, z):
    """World-space unit normals (Blender's axes are the game's) out of NORMAL_VIEW's colour, 0 for the sky."""
    c = np.clip(colour[..., :3], 0.0, 1.0)
    encoded = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    n = encoded * np.float32(2) - np.float32(1)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(length > 1e-4, n / np.maximum(length, 1e-4), 0.0)
    n[~np.isfinite(z)] = 0.0
    return n.astype(np.float32)


def capture_frame(lk, view, linear=False):
    """(RGBA, depth) of this view: the displayed frame, or with linear the HDR scene colour of the depth's frame."""
    if linear:
        _rgb, z, colour = capture_with_depth(lk, view, hdr=True)
        return colour, z
    return capture_with_depth(lk, view)


def capture_layers(lk, view, names, full_z, masks=None, linear=False, solos=None, full=None):
    """{layer: (premultiplied RGBA, depth)} game frames of this view drawing only each layer's scene classes
    (LAYER_CLASSES), every class shown again after. World is opaque; Characters are covered where they drew depth
    and nothing in the full frame (depth full_z) stands in front of them (character_alpha);
    Effects take their alpha from a black/white pair (effects_alpha), or 0 (Alpha Over adds them) on bridges
    without the forced clear, and are cut where the world hides them (effects_visibility). masks, if given, gets
    the Characters layer's character_kept mask. linear: from the HDR scene colour (Scene Linear). solos: {layer:
    entities} of the character layers (CHARACTER_LAYER): the Characters layer with only those entities drawn; left
    out if the bridge can't solo. full: the full frame's colour (as linear has it), for the outline (outline_alpha).
    The seasonal snow is off for the Characters and Effects frames (SNOW_CVAR)."""
    classes = lk.scene_classes()
    if not classes:
        raise ConnectionError('the game console listed no scene classes')
    solos = dict(solos or {})
    if solos:
        try:
            lk.poses.solo(())
        except (OSError, AttributeError):
            solos = {}
    names = [name for name in names if name in RENDER_LAYERS or name in solos]
    layers = {}
    world, world_z = None, None
    boxes = None
    soloing = False
    snow = Snow(lk)
    try:
        for name in names:
            character = name == 'Characters' or name in solos
            if character and world_z is None:
                snow.set(True)
                lk.show_classes(LAYER_CLASSES['World'] | LIGHTING_CLASSES, classes)
                time.sleep(LAYER_SETTLE)
                world, world_z = capture_frame(lk, view, linear)
            snow.set(not (character or name == 'Effects'))
            if name == SHADOW_LAYER:
                layers[name] = capture_shadows(lk, view, classes, linear)
                continue
            if name in solos and not solos[name]:
                layers[name] = (np.zeros(full_z.shape + (4,), np.float32), np.full(full_z.shape, np.inf, np.float32))
                continue
            if name in solos:
                lk.poses.solo(solos[name])
                soloing = True
            elif soloing:
                lk.poses.solo(())
                soloing = False
            lk.show_classes(LAYER_CLASSES['Characters' if character else name] | LIGHTING_CLASSES, classes)
            time.sleep(LAYER_SETTLE)
            rgba, z = capture_frame(lk, view, linear)
            if name == 'World':
                world, world_z = rgba, z
            elif character:
                if boxes is None:
                    boxes = character_boxes(lk)
                kept = character_kept(lk, view, z, full_z, world_z, boxes)
                if masks is not None and name == 'Characters':
                    masks[name] = kept
                alpha, inside, z = character_alpha(lk, view, rgba, z, kept, full_z, classes, linear, full, world,
                                                          world_z)
                rgba[..., :3] *= inside[..., None]
                rgba[..., 3] = alpha
            elif name == 'Effects':
                # Right after the effects-only frame: particles animate, so the pair has to be close in time.
                lk.show_classes(None)
                time.sleep(LAYER_SETTLE)
                full, _z = capture_frame(lk, view, linear)
                lk.show_classes(set(classes) - LAYER_CLASSES[name], classes)
                time.sleep(LAYER_SETTLE)
                without, _z = capture_frame(lk, view, linear)
                lk.show_classes(LAYER_CLASSES[name] | LIGHTING_CLASSES, classes)
                time.sleep(LAYER_SETTLE)
                rgba[..., 3] = effects_alpha(lk, view, rgba, classes, linear)
                rgba *= effects_visibility(rgba, full, without)[..., None]
            layers[name] = (rgba, z)
    finally:
        if soloing:
            try:
                lk.poses.solo(())
            except OSError:
                pass
        snow.set(True)
        lk.show_classes(None)
        time.sleep(LAYER_SETTLE)
    return layers


def capture_shadows(lk, view, classes, linear=False):
    """(RGBA, depth) of the Shadows layer: the world frame with the characters over the one without them, per
    channel, 1 where nothing is darkened and on the characters themselves (and CHARACTER_EDGE_PX round them, where
    their edges blend into the world). Opaque; the depth is the world's."""
    world = LAYER_CLASSES['World'] | LIGHTING_CLASSES
    lk.show_classes(world | LAYER_CLASSES['Characters'], classes)
    time.sleep(LAYER_SETTLE)
    lit, lit_z = capture_frame(lk, view, linear)
    lk.show_classes(world, classes)
    time.sleep(LAYER_SETTLE)
    bare, z = capture_frame(lk, view, linear)
    return shadow_factor(lit, lit_z, bare, z), z


def shadow_factor(lit, lit_z, bare, z):
    """lit / bare (RGBA frames with and without the characters, depths lit_z and z) as an opaque multiplier."""
    in_front = lit_z < z * np.float32(1.0 - WORLD_DEPTH_EPS)
    away = _min_filter(np.where(in_front, np.float32(0), np.float32(1)), edge_px(z.shape[0])) > 0
    rgb = bare[..., :3]
    ratio = lit[..., :3] / np.maximum(rgb, np.float32(SHADOW_DARK))
    keep = away[..., None] & (rgb > SHADOW_DARK)
    out = np.ones(lit.shape, np.float32)
    out[..., :3] = np.where(keep, np.clip(ratio, 0.0, 1.0), np.float32(1))
    return out


# The white half of the alpha pair: a linear HDR clear of 0.25 shows as ~0.47 at the centre, leaving headroom
# below the tonemap's clip (~2.3) for effects drawn over it.
WHITE_CLEAR = (0.25, 0.25, 0.25, 1.0)
# The game's tonemap as captured frames read it (linear decode of the presented sRGB) per HDR scene value: Hideout,
# build 6865, an empty frame over forced clears of 2^(i/4), centre pixels. The vignette scales the HDR value before
# the tonemap (corners ~0.67 at every level), so a ratio of inverted values cancels it and the exposure.
TONEMAP_HDR = 2.0 ** (np.arange(-36, 5) / 4.0)
TONEMAP_DISPLAY = np.array((
    0.00152, 0.00212, 0.00243, 0.00273, 0.00335, 0.00402, 0.00518, 0.00605, 0.00750, 0.00913, 0.01096, 0.01370,
    0.01681, 0.02029, 0.02519, 0.03190, 0.03955, 0.04971, 0.06125, 0.07819, 0.09759, 0.12213, 0.15293, 0.19121,
    0.23456, 0.28744, 0.34669, 0.40723, 0.47352, 0.53946, 0.60384, 0.66537, 0.72308, 0.77586, 0.81487, 0.85498,
    0.88794, 0.92162, 0.94728, 0.97340, 0.99115))
WHITE_MIN = 0.02  # background darker than this: no alpha there


def untonemap(display):
    """HDR scene values (up to the exposure and vignette) of captured display values; clipped ones read as 2."""
    low = display * np.float32(TONEMAP_HDR[0] / TONEMAP_DISPLAY[0])
    hdr = np.interp(display, TONEMAP_DISPLAY, TONEMAP_HDR).astype(np.float32)
    return np.where(display < TONEMAP_DISPLAY[0], low, hdr)


def _min_filter(a, radius):
    """Minimum over a (2 radius + 1) square around each pixel of a 2D array (inf beyond the edges)."""
    h, w = a.shape
    padded = np.pad(a, radius, constant_values=np.inf)
    out = a.copy()
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            np.minimum(out, padded[dy:dy + h, dx:dx + w], out=out)
    return out


def skinned_boxes(lk):
    """(n, 2, 3) bounds (min, max, game units) of the skinned objects the main scene world has now (sc_dumpworld)."""
    world = None
    for line in lk.con.printed('sc_listworlds'):
        match = _WORLD_LINE.search(line)
        if match and (world is None or int(match.group(2)) > world[1]):
            world = (int(match.group(1)), int(match.group(2)))
    if world is None:
        raise ConnectionError('the game console listed no scene world')
    boxes = []
    for line in lk.con.printed(f'sc_dumpworld {world[0]}', timeout=10.0):
        match = _SKINNED_LINE.search(line)
        if match:
            boxes.append([float(v) for v in match.groups()])
    return np.array(boxes, np.float64).reshape(-1, 2, 3)


_WORLD_LINE = re.compile(r"Scene World\s+(\d+):.*'Engine RenderingWorldSession'\s*\[\s*(\d+) objects")
_NUMBER = r'\s*(-?[\d.]+(?:e[-+]?\d+)?)\s*'
_SKINNED_LINE = re.compile(r'class=\s*SkinnedObject,.*bounds=\(' + ','.join([_NUMBER] * 3) + r'\):\('
                           + ','.join([_NUMBER] * 3) + r'\)')


def view_points(z, view):
    """Game-space points (fh, fw, 3) of a depth frame of this view (rows bottom-up, view-axis game units)."""
    fh, fw = z.shape
    tv = math.tan(math.radians(view.vfov) / 2)
    th = tv * fw / fh
    p, y, r = (math.radians(a) for a in (view.pitch, view.yaw, view.roll))
    forward = np.array((math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)))
    right = np.array((math.sin(y), -math.cos(y), 0.0))
    up = np.cross(right, forward)
    # Source's Rx(roll) turns right towards -up
    right, up = right * math.cos(r) - up * math.sin(r), up * math.cos(r) + right * math.sin(r)
    u = ((np.arange(fw) + 0.5) / fw * 2 - 1) * th
    v = ((np.arange(fh) + 0.5) / fh * 2 - 1) * tv
    rays = forward + u[None, :, None] * right + v[:, None, None] * up
    return np.asarray(view.pos, np.float32) + z[..., None] * rays.astype(np.float32)


def in_boxes(points, boxes, margin):
    """Which points lie inside any of the boxes grown by margin."""
    inside = np.zeros(points.shape[:-1], bool)
    for lo, hi in boxes:
        inside |= np.all((points >= lo - margin) & (points <= hi + margin), axis=-1)
    return inside


def character_boxes(lk):
    """skinned_boxes no bigger than CHARACTER_BOX_MAX, or None if the console can't list them."""
    try:
        boxes = skinned_boxes(lk)
    except (OSError, TimeoutError):
        return None
    return boxes[(boxes[:, 1] - boxes[:, 0]).max(axis=1) <= CHARACTER_BOX_MAX]


def character_kept(lk, view, z, full_z, world_z=None, boxes=None):
    """Pixels of a characters-only frame (depth z) that show in the full frame (depth full_z): short of the sky
    (CHARACTER_DEPTH_MAX) with nothing in front in the full frame (HOLDOUT_SLACK) or in a world-only frame (depth
    world_z, WORLD_DEPTH_EPS), and inside the bounds of a skinned object no bigger than CHARACTER_BOX_MAX (the
    Hideout's sky domes come as near as ~20000 units through its windows). Hard 0/1: the game draws no AA on their
    edges. boxes: character_boxes, when known."""
    in_front = full_z * np.float32(1.0 + HOLDOUT_SLACK) + np.float32(HOLDOUT_SLACK_UNITS)
    kept = (z < CHARACTER_DEPTH_MAX) & (z <= in_front)
    if world_z is not None:
        kept &= z <= world_z * np.float32(1.0 + WORLD_DEPTH_EPS)
    if boxes is None:
        boxes = character_boxes(lk)
    if boxes is None:
        return kept
    rows, cols = np.nonzero(kept)
    if rows.size:
        points = view_points(z, view)[rows, cols]
        kept[rows, cols] = in_boxes(points, boxes, CHARACTER_BOX_MARGIN)
    return kept


def capture_character_mask(lk, view, full_z):
    """character_kept of a depth-only characters frame, for Cryptomatte when the Characters layer isn't rendered."""
    classes = lk.scene_classes()
    if not classes:
        raise ConnectionError('the game console listed no scene classes')
    try:
        lk.show_classes(LAYER_CLASSES['Characters'], classes)
        time.sleep(LAYER_SETTLE)
        _rgba, z = capture_with_depth(lk, view)
        return character_kept(lk, view, z, full_z)
    finally:
        lk.show_classes(None)
        time.sleep(LAYER_SETTLE)


def edge_px(height):
    """CHARACTER_EDGE_PX for a frame this tall (the outline grows with the resolution)."""
    return max(CHARACTER_EDGE_PX, math.ceil(CHARACTER_EDGE_PX * height / 1080))


def outline_alpha(full, world, kept, full_z, world_z):
    """Alpha of the game's outline round the kept characters: black, as much as the full frame darkens the world
    frame within OUTLINE_PX (at 1080p) outside them, where the full frame shows the world (not another character).
    Character shadows right at the edge come with it."""
    band = math.ceil(OUTLINE_PX * kept.shape[0] / 1080) + 1
    ring = (_min_filter(np.where(kept, np.float32(0), np.float32(1)), band) == 0) & ~kept
    ring &= full_z >= world_z * np.float32(1.0 - WORLD_DEPTH_EPS)
    luma = np.array((0.2126, 0.7152, 0.0722), np.float32)
    lit, bare = full[..., :3] @ luma, world[..., :3] @ luma
    alpha = 1.0 - lit / np.maximum(bare, np.float32(SHADOW_DARK))
    return np.where(ring & (bare > SHADOW_DARK), np.clip(alpha, 0.0, 1.0), np.float32(0)).astype(np.float32)


class Snow:
    """Turns the seasonal snow (SNOW_CVAR) off and back to the game's value, through the bridge's settings."""

    def __init__(self, lk):
        self.lk, self.value, self.on = lk, None, True
        try:
            result, value = lk.poses.settings(2, {SNOW_CVAR: 0})[SNOW_CVAR]
        except (OSError, AttributeError, KeyError, ValueError):
            return
        if not result and value != 0:
            self.value = value

    def set(self, on):
        if self.value is None or on == self.on:
            return
        try:
            self.lk.poses.settings(1, {SNOW_CVAR: self.value if on else 0})
            self.on = on
        except OSError:
            self.value = None


def character_alpha(lk, view, black, z, kept, full_z, classes, linear=False, full=None, world=None, world_z=None):
    """(alpha, covered, depth) of the Characters layer from its frame over the black clear (black, depth z), kept
    = character_kept. The depth mask alone is hard 0/1; the black/white pair (pair_alpha) adds the game's dark outline round heroes and
    see-through parts, read only on kept pixels and on clear ones within CHARACTER_EDGE_PX of a kept character
    (the pair can't see through the skinned sky, and held-out props behind walls stay out). covered marks the
    pixels whose colour belongs to the layer. full, world, world_z: the full and world-only frames, for the outline
    the game draws only against the world (outline_alpha)."""
    in_front = full_z * np.float32(1.0 + HOLDOUT_SLACK) + np.float32(HOLDOUT_SLACK_UNITS)
    depths = np.where(kept, z, np.float32(np.inf)).astype(np.float32)
    covered = (kept | np.isinf(z)) & (in_front >= _min_filter(depths, edge_px(z.shape[0])))
    nearest = _min_filter(depths, max(edge_px(z.shape[0]), math.ceil(OUTLINE_PX * z.shape[0] / 1080) + 1))
    pair = pair_alpha(lk, view, black, classes, linear)
    if pair is None:
        covered = kept
        alpha = kept.astype(np.float32)
    else:
        alpha = np.where(covered, pair, np.float32(0.0)).astype(np.float32)
    if full is not None and world is not None and full.shape == world.shape == black.shape:
        # where the outline wins the pixel is black: over the world it gives the full frame back
        outline = outline_alpha(full, world, kept, full_z, world_z) * (in_front >= nearest)
        dark = outline > alpha
        alpha = np.where(dark, outline, alpha).astype(np.float32)
        covered &= ~dark
    depth = np.where(alpha > 0, np.where(kept, z, nearest), np.float32(np.inf)).astype(np.float32)
    return alpha, covered.astype(np.float32), depth


def effects_alpha(lk, view, black, classes, linear=False):
    """Alpha of the Effects layer: smoke and cards get their cover, additive particles stay near 0 (pair_alpha).
    Zeros if the bridge can't force the clear."""
    alpha = pair_alpha(lk, view, black, classes, linear)
    return np.zeros(black.shape[:-1], np.float32) if alpha is None else alpha


def pair_alpha(lk, view, black, classes, linear=False):
    """Alpha of what is shown now, drawn over the black clear as black: the same classes again over a forced scene
    clear, then that clear with nothing drawn (the background with the game's vignette). With the tonemap undone
    (linear: HDR frames, nothing to undo), alpha = 1 - (white - black) / background in luminance. None if the bridge can't force the clear."""
    if lk.scene_clear_missing or not lk.poses or not _force_clear(lk, WHITE_CLEAR):
        return None
    try:
        time.sleep(LAYER_SETTLE)
        white, _z = capture_frame(lk, view, linear)
        lk.show_classes(set(), classes)
        time.sleep(LAYER_SETTLE)
        empty, _z = capture_frame(lk, view, linear)
    finally:
        try:
            lk.poses.scene_clear(None)
        except OSError:
            pass
    luma = np.array((0.2126, 0.7152, 0.0722), np.float32)
    undo = (lambda rgb: rgb) if linear else untonemap
    background = undo(empty[..., :3]) @ luma
    covered = np.maximum(undo(white[..., :3]) - undo(black[..., :3]), 0.0) @ luma
    alpha = 1.0 - covered / np.maximum(background, WHITE_MIN)
    return np.clip(np.where(background > WHITE_MIN, alpha, 0.0), 0.0, 1.0).astype(np.float32)


VISIBILITY_EPS = 1e-6  # where the effect barely changes the frame, lean to fully visible


def effects_visibility(effects, full, without):
    """Per pixel, how much of the effects layer the world lets through: particles write no depth and draw
    unoccluded with the world hidden, and soft particles lose their fade. Least squares fit of what the effects
    really add to the full frame (full - without) against what the layer would add over it unoccluded."""
    rgb, alpha = effects[..., :3], effects[..., 3:]
    would_add = rgb - alpha * without[..., :3]
    adds = full[..., :3] - without[..., :3]
    v = ((adds * would_add).sum(-1) + VISIBILITY_EPS) / ((would_add * would_add).sum(-1) + VISIBILITY_EPS)
    return np.clip(v, 0.0, 1.0).astype(np.float32)


def _force_clear(lk, color, timeout=1.0):
    """Turn the forced scene clear on and wait until the game has drawn a few scene passes with it. False (and
    remembered for the session) when the bridge can't."""
    try:
        state, first = lk.poses.scene_clear(color)
        end = time.time() + timeout
        while state != 2 and time.time() < end:
            state, forced = lk.poses.scene_clear(color)
            if forced >= first + 3:
                return True
            time.sleep(0.005)
    except TimeoutError:
        state = None
    gamelaunch.log(f'render layers: no forced scene clear (bridge state {state}): Effects alpha 0, '
                   'Characters edges hard')
    lk.scene_clear_missing = True
    return False


def camera_plate(scene, depsgraph, width, height, settle=0.5, warn=None):
    """The game's view of the scene camera as a plate for compositing: linear float RGBA (rows bottom-up) and the
    view-axis depth in Blender units (inf for sky), both width x height. warn(text) gets a too-wide camera."""
    lk = _link
    if lk is None or not lk.running or not isinstance(lk.stream, BridgeFrames):
        raise ConnectionError('needs a game session with the bridge\'s frame capture')
    if scene.camera is None:
        raise ValueError('the scene has no camera')
    camera = scene.camera.evaluated_get(depsgraph)
    proj = camera.calc_matrix_camera(depsgraph, x=width, y=height, scale_x=scene.render.pixel_aspect_x,
                                     scale_y=scene.render.pixel_aspect_y)
    w, h = lk.bridge.size
    view = game_view(camera.matrix_world, proj, w / h, lk.min_vfov)
    if warn and view.too_wide():
        warn(view.too_wide())
    with lk.shot_lock:  # the viewport's Clip Start must not come back before the depth grab
        lk.set_near(camera.data.clip_start / UNIT)
        lk.capture_stream(view)
        time.sleep(settle)  # streamed textures, temporal AA and fog settle
        rgb, z = capture_with_depth(lk, view)
    return (_resample(rgb, view, proj, width, height),
            _resample_nearest(z, view, proj, width, height) * np.float32(UNIT))


PLATE_IMAGE = 'Deadlock Game Plate'
PLATE_DEPTH = 'Deadlock Game Depth'
PLATE_GROUP = 'Deadlock Game Plate'


def _plate_image(name, pixels, width, height, non_color):
    img = bpy.data.images.get(name)
    if img is not None and (tuple(img.size) != (width, height) or not img.is_float):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color' if non_color else 'Linear Rec.709'
    img.pixels.foreach_set(pixels.ravel())
    img.update()
    img.pack()  # survives a save; the plate is one grab, not a file
    return img


def plate_compositor(scene):
    """Compositor: the render over the game plate by depth (Z Combine), so the game's walls and props hide what
    is behind them. The render needs its Z pass and a transparent film."""
    tree = bpy.data.node_groups.get(PLATE_GROUP)
    if tree is None:
        tree = bpy.data.node_groups.new(PLATE_GROUP, 'CompositorNodeTree')
    scene.render.film_transparent = True
    for layer in scene.view_layers:
        layer.use_pass_z = True  # before the Render Layers node: its Depth output only exists with the pass
    tree.nodes.clear()
    if not tree.interface.items_tree:
        tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    layers = tree.nodes.new('CompositorNodeRLayers')
    layers.scene = scene
    plate = tree.nodes.new('CompositorNodeImage')
    plate.image = bpy.data.images[PLATE_IMAGE]
    depth = tree.nodes.new('CompositorNodeImage')
    depth.image = bpy.data.images[PLATE_DEPTH]
    split = tree.nodes.new('CompositorNodeSeparateColor')
    combine = tree.nodes.new('CompositorNodeZcombine')
    combine.inputs['Use Alpha'].default_value = True
    out = tree.nodes.new('NodeGroupOutput')
    for i, node in enumerate((layers, plate, depth, split, combine, out)):
        node.location = (300 * (i // 3 + (node is combine) + 2 * (node is out)), -300 * (i % 3))
    links = tree.links
    links.new(layers.outputs['Image'], combine.inputs['A'])
    links.new(layers.outputs['Depth'], combine.inputs['Depth A'])
    links.new(plate.outputs['Image'], combine.inputs['B'])
    links.new(depth.outputs['Image'], split.inputs['Image'])
    links.new(split.outputs['Red'], combine.inputs['Depth B'])
    links.new(combine.outputs['Result'], out.inputs[0])
    scene.compositing_node_group = tree


class DLR_OT_game_plate(bpy.types.Operator):
    bl_idname = 'dlr.game_plate'
    bl_label = 'Game Plate for Camera'
    bl_description = ('Grab the game\'s view of the scene camera with its depth and composite renders over it '
                      '(the game\'s walls and props hide what is behind them). Turns on Transparent film and the Z '
                      'pass; the plate matches the game best with the Standard view transform')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _link is not None and _link.running and context.scene.camera is not None

    def execute(self, context):
        notes = []
        try:
            w, h = write_plate(context.scene, context.evaluated_depsgraph_get(), warn=notes.append)
        except (OSError, ValueError, TimeoutError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        plate_compositor(context.scene)
        done = f'game plate {w}x{h} with depth; compositor set to "{PLATE_GROUP}"'
        self.report({'WARNING'} if notes else {'INFO'}, '; '.join([done] + notes))
        return {'FINISHED'}


def write_plate(scene, depsgraph, settle=0.5, warn=None):
    """The game plate and its depth for the scene camera into the plate images, at the render size."""
    r = scene.render
    w, h = r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100
    lk = _link
    size, note = game_render_size(scene, lk) if lk and lk.running and lk.bridge else (None, '')
    if note and warn:
        warn(note)
    try:
        if lk:
            lk.use_render_size(size)
        rgb, z = camera_plate(scene, depsgraph, w, h, settle, warn)
    finally:
        if lk:
            lk.use_render_size(None)
    depth = np.empty((h, w, 4), np.float32)
    # Blender's own background depth: far past anything, but finite (inf breaks the comparison's anti-aliasing)
    depth[..., :3] = np.minimum(z.reshape(h, w), np.float32(1e10))[..., None]
    depth[..., 3] = 1.0
    _plate_image(PLATE_IMAGE, rgb, w, h, False)
    _plate_image(PLATE_DEPTH, depth, w, h, True)
    return w, h


def _poll_frames():
    """Load a new frame and redraw Deadlock viewports. Here, not in view_draw: Blender forbids writing data-blocks
    while drawing, and the worker thread can't touch Blender at all. Never raises: Blender drops a timer that does
    (after an F12 render the viewport then never updated again)."""
    if bpy.context.window_manager.is_interface_locked:
        # A bake job (fluid, cloth, ...) runs: evaluating the depsgraph or writing images from a timer meanwhile
        # crashed Blender in the middle of a Mantaflow bake (heap corruption in the bake thread).
        return 0.25
    try:
        return _poll_frames_once()
    except Exception:
        traceback.print_exc()
        return 0.25


def _assign_regions(lk, areas):
    """Which Rendered viewport drives the main view (A) and which the second one (B): A looks through the camera
    when exactly one does, else keeps its region; B is the biggest other. Bridge frames only: otherwise every
    viewport shows the main view, the latest drawn one placing it."""
    regions = [] if not (lk.bridge and isinstance(lk.stream, BridgeFrames)) else [
        (r.as_pointer(), r.data, r.width * r.height) for area in areas for r in area.regions
        if r.type == 'WINDOW' and r.data is not None and r.data.is_perspective]
    if len(regions) < 2:
        lk.set_regions(None, None)
        return
    keys = [key for key, _, _ in regions]
    cameras = [key for key, rv3d, _ in regions if rv3d.view_perspective == 'CAMERA']
    if len(cameras) == 1:
        a = cameras[0]
    elif lk.region_a in keys:
        a = lk.region_a
    else:
        a = max(regions, key=lambda r: r[2])[0]
    b = lk.region_b if lk.region_b in keys and lk.region_b != a else \
        max((r for r in regions if r[0] != a), key=lambda r: r[2])[0]
    lk.set_regions(a, b)


def _poll_frames_once():
    global _shown, _outside_shown, _stream_drawn, _second_drawn, _second_tex
    lk = _link
    baked = matbake.pump()
    if lk and baked:
        lk.mesh_changed(materials=baked)
    # an F12 syncs from its own thread: a viewport sync meanwhile fired the same effect twice, one never removed
    rendering = lk is not None and (lk.render_shown is not None or bpy.app.is_job_running('RENDER'))
    if lk and not rendering:
        lk.tick_settle()
        if lk.meshes_settled():
            # Nothing else may update the view once the edit stops.
            lk.sync_puppets(bpy.context.evaluated_depsgraph_get())
            if lk.puppets or lk.props:
                lk.send_poses(bpy.context.evaluated_depsgraph_get())
            lk.reshoot()
        elif lk.spawns_settled():
            lk.send_poses(bpy.context.evaluated_depsgraph_get())
            lk.reshoot()
    frame = lk.frame if lk else None
    changed = bool(lk) and lk.outside != _outside_shown
    if changed:
        _outside_shown = lk.outside
    stream = lk.stream if lk else None
    areas = [area for window in bpy.context.window_manager.windows if window.screen
             for area in window.screen.areas
             if area.type == 'VIEW_3D' and area.spaces.active.shading.type == 'RENDERED']
    if lk and not areas:
        lk.want_layer(None)  # no Rendered viewport asks for one any more
    if lk:
        _assign_regions(lk, areas)
    if stream and areas and stream.seq != _stream_drawn:
        # Uploaded here, not in view_draw: a texture made while drawing costs ~5x (a 4K frame 15 ms, here 3).
        width = max((r.width for area in areas for r in area.regions if r.type == 'WINDOW'), default=0)
        try:
            _stream_texture(lk, width)
        except RuntimeError:
            # No GPU context in this tick (Blender's render job around an F12 render): next tick
            return 1 / 60
        _stream_drawn = stream.seq
        changed = True
    second = lk.second if lk and lk.region_b is not None else None
    if second is None:
        _second_tex = None  # a later view B starts from its own frames
        _second_drawn = 0
    if second and areas and second.seq != _second_drawn:
        width = max((r.width for area in areas for r in area.regions if r.type == 'WINDOW'), default=0)
        try:
            _second_texture(lk, width)
        except RuntimeError:
            return 1 / 60
        _second_drawn = second.seq
        changed = True
    if frame and (_shown is None or frame[2] != _shown[1]):
        _image(frame[0])
        _shown = (frame[1], frame[2])
        changed = True
    if changed:
        for area in areas:
            area.tag_redraw()
    if lk and lk.running and bpy.context.scene.render.engine != ENGINE_ID:
        _follow_view_away(lk)
    return 1 / 60 if stream else 0.03


def _follow_view_away(lk):
    """Under another render engine the game camera keeps following the biggest perspective 3D viewport, so the
    game is already there when the viewport goes back to Deadlock (game)."""
    best = None
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas if window.screen else ():
            if area.type != 'VIEW_3D':
                continue
            rv3d = area.spaces.active.region_3d
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if rv3d is None or region is None or not rv3d.is_perspective:
                continue
            if best is None or region.width * region.height > best[0]:
                best = (region.width * region.height, rv3d)
    if best is None:
        return
    rv3d = best[1]
    if lk.stream:
        w, h = lk.stream.size
        aspect = w / h
    else:
        img = bpy.data.images.get(FRAME)
        aspect = img.size[0] / img.size[1] if img and img.size[1] else 16 / 9
    lk.want(game_view(rv3d.view_matrix.inverted(), rv3d.window_matrix, aspect, lk.min_vfov, bool(lk.bridge)))


def jump_viewports(context, pos, pitch, yaw):
    """Put every 3D viewport's view camera where the game camera is (orbiting 1 m in front of it)."""
    cam = blender_view(pos, pitch, yaw)
    forward = (cam.to_3x3() @ Vector((0, 0, -1))).normalized()
    for area in context.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        rv3d = area.spaces.active.region_3d
        rv3d.view_perspective = 'PERSP'
        rv3d.view_rotation = cam.to_quaternion()
        rv3d.view_distance = 1.0
        rv3d.view_location = cam.translation + forward * 1.0
        area.tag_redraw()


class DLR_OT_game_connect(bpy.types.Operator):
    bl_idname = 'dlr.game_connect'
    bl_label = 'Connect to Deadlock'
    bl_description = 'Connect to a running -insecure Deadlock session (netcon port) and drive its camera'

    port: bpy.props.IntProperty(default=PORT)

    def execute(self, context):
        try:
            connect(context, self.port)
        except ConnectionRefusedError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        except OSError as error:
            self.report({'ERROR'}, f'no game console on port {self.port}: {error}')
            return {'CANCELLED'}
        return {'FINISHED'}


def connect(context, port=PORT, setup=(), launched=False):
    global _link, replay_loading
    if _reload is None:
        replay_loading = False  # connecting by hand ends a replay load the user gave up on
    # Poses, camera and frames are written into the game's memory: never into a VAC-secured game.
    if gamelaunch.game_insecure() is False:
        raise ConnectionRefusedError('Deadlock is running without -insecure: quit it and use Start Deadlock')
    if _link:
        _link.stop()
    _link = Link(port, setup, launched)
    _link.world_off = world_off(context.scene)
    _link.classes_off = classes_off(context.scene)
    _link.snow = not (_session and _session.snow_off)
    try:
        _link.start()
    except OSError:
        _link = None
        raise
    if not bpy.app.timers.is_registered(_poll_frames):
        bpy.app.timers.register(_poll_frames, persistent=True)
    # the viewport shows the game and rigs, models and lights go in only through the engine
    context.scene.render.engine = ENGINE_ID
    cam = _link.start_camera
    if cam and context.screen:
        jump_viewports(context, *cam)
    show_game_in_viewports(context)
    try:
        map_name = _link.map_name()
    except OSError:
        map_name = None
    _link.loaded_map = map_name
    if map_name:
        collision.auto_add(context.scene, map_name, game_dir())
    else:
        threading.Thread(target=_learn_map, args=(_link, context.scene.name), daemon=True).start()


MAP_RETRY = 2.0
MAP_RETRY_FOR = 40.0


def _learn_map(lk, scene_name):
    """Asks the map again for a while: right after a load (leaving a replay for the Hideout) status can come too
    late or without the spawn groups."""
    end = time.time() + MAP_RETRY_FOR
    while time.time() < end and lk is _link and lk.running:
        time.sleep(MAP_RETRY)
        try:
            name = lk.map_name()
        except OSError:
            continue
        if name:
            def apply():
                scene = bpy.data.scenes.get(scene_name)
                if lk is _link and scene is not None:
                    lk.loaded_map = name
                    collision.auto_add(scene, name, game_dir())
                    _redraw_properties()
            bpy.app.timers.register(apply)
            return


def show_game_in_viewports(context):
    """Rendered shading (the game frame) without the floor grid and axes, which would draw over it."""
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            space = area.spaces.active
            space.shading.type = 'RENDERED'
            overlay = space.overlay
            overlay.show_floor = overlay.show_axis_x = overlay.show_axis_y = overlay.show_axis_z = False
            area.tag_redraw()


_session = None  # the gamelaunch.Session this Blender started


def _session_poll():
    """Connects once a session started from here is ready."""
    global _session
    s = _session
    if s is None:
        return None
    if s.error or not s.ready.is_set():
        _redraw_properties()
        return None if s.error else 0.5
    try:
        connect(bpy.context, s.port, s.setup_commands(), launched=True)
    except OSError as error:
        s.error = f'started, but could not connect: {error}'
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
    return None


def _maps_root():
    from . import output_dir
    return output_dir()


_version_items_kept = []  # Blender reads dynamic enum strings after the callback returns: keep them alive


def _map_version_items(self, context):
    items = [('CURRENT', 'Current', 'The map as the game has it now', 0)]
    for i, entry in enumerate(mapversions.versions(self.map)):
        build = f' ({entry["build"]})' if entry.get('build') else ''
        where = ('downloaded' if mapversions.downloaded(_maps_root(), entry)
                 else f'downloaded when started, {entry["size"] / 1e6:.0f} MB')
        items.append((entry['id'], entry['label'] + build, f'{entry.get("description") or "An older build"} ({where})',
                      i + 2))
    items.append(('CUSTOM', 'Custom .vpk', 'A map .vpk of your own, picked after Start: another build of this map, '
                                           'or a different map', 1))
    _version_items_kept[:] = items
    return items


def start_session(op, game, map_name, resolution, mods, map_file=None, map_fetch=None, snow_off=False):
    global _session
    height = int(resolution)
    screen = screen_size()
    if screen and height > screen[1]:
        height = screen[1]
    session = gamelaunch.Session(game, PORT, map_name=map_name, size=(height * 16 // 9, height),
                                 mods=mods == 'MODS', borderless=bool(screen) and height >= screen[1],
                                 precache=sorted(set(rig_models()) | set(scene_prop_models())),
                                 map_file=map_file, map_fetch=map_fetch)
    session.snow_off = snow_off
    try:
        session.start()
    except (OSError, RuntimeError) as error:
        op.report({'ERROR'}, str(error))
        return {'CANCELLED'}
    _session = session
    bpy.app.timers.register(_session_poll, first_interval=1.0)
    return {'FINISHED'}


START_DIALOG_WIDTH = 340


class DLR_OT_game_start(bpy.types.Operator):
    bl_idname = 'dlr.game_start'
    bl_label = 'Start Deadlock'
    bl_description = ('Launch Deadlock through Steam as a local -insecure session (no matchmaking, no VAC) with the '
                      'camera bridge, and connect when it is up (1-2 minutes). Your game settings are put back '
                      'when it quits')

    map: bpy.props.EnumProperty(name='Map', items=(
        ('dl_hideout', 'Hideout', 'The hideout the game starts in (loads fastest)'),
        ('dl_midtown', 'Midtown', 'The match map (needs more memory)'),
    ), update=lambda self, context: setattr(self, 'version', 'CURRENT'))
    version: bpy.props.EnumProperty(
        name='Version', items=_map_version_items,
        description='Which build of the map the session loads. Your game files stay as they are: another build is '
                    'mounted for this session only')
    resolution: bpy.props.EnumProperty(name='Game Resolution', default='2160', items=(
        ('2160', '3840 x 2160', 'Sharpest viewport; renders up to 4K come from 4K frames (averaged down). Capped at '
                                'the screen size: bigger renders are drawn at their own size (Render Properties > '
                                'Deadlock Game > Render Resolution)'),
        ('1440', '2560 x 1440', ''),
        ('1080', '1920 x 1080', 'Lightest on the viewport'),
    ))
    mods: bpy.props.EnumProperty(name='Game Files', default='DEFAULT', items=(
        ('DEFAULT', 'Default Game', "The game as Valve ships it: the mods in Deadlock's addons folders are left out "
                                    'for the session'),
        ('MODS', 'With Mods', "Your installed mods stay on (Deadlock's addons folders), so modded heroes, maps and "
                              'effects show as in your game'),
    ))

    def invoke(self, context, event):
        if bpy.app.online_access:
            mapversions.refresh(_maps_root())
        return context.window_manager.invoke_props_dialog(self, width=START_DIALOG_WIDTH, confirm_text='Start')

    def _note(self, context, layout, text):
        uitext.label(context, layout, text, icon='INFO', width=START_DIALOG_WIDTH)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(self, 'map')
        col.prop(self, 'version')
        notes = col.column(align=True)
        entry = mapversions.find(self.version)
        if self.version == 'CUSTOM':
            self._note(context, notes, 'Start opens a file browser for the .vpk')
        elif entry and not mapversions.downloaded(_maps_root(), entry):
            self._note(context, notes, f'Downloads {entry["size"] / 1e6:.0f} MB first')
        if not bpy.app.online_access:
            self._note(context, notes, 'Other versions need Allow Online Access (Preferences > System)')
        elif mapversions.manifest_state():
            self._note(context, notes, f'Other versions: {mapversions.manifest_state()}')
        col.prop(self, 'resolution')
        col.prop(self, 'mods')

    def execute(self, context):
        game = game_dir()
        if not game or not os.path.isdir(game):
            self.report({'ERROR'}, 'Deadlock not found (set its folder in the add-on preferences)')
            return {'CANCELLED'}
        if self.version == 'CUSTOM':
            # a file path in a props dialog can't open the file browser (Blender T91656): a second operator does
            bpy.ops.dlr.game_start_custom('INVOKE_DEFAULT', map=self.map, resolution=self.resolution,
                                          mods=self.mods)
            return {'FINISHED'}
        entry = mapversions.find(self.version)
        if entry is None:
            return start_session(self, game, self.map, self.resolution, self.mods)
        root = _maps_root()
        if not mapversions.downloaded(root, entry) and not bpy.app.online_access:
            self.report({'ERROR'}, 'Downloading a map version needs Allow Online Access (Preferences > System)')
            return {'CANCELLED'}
        return start_session(self, game, entry['map'], self.resolution, self.mods,
                             map_fetch=lambda progress: mapversions.download(root, entry, progress),
                             snow_off=entry.get('snow') is False)


class DLR_OT_game_start_custom(bpy.types.Operator):
    bl_idname = 'dlr.game_start_custom'
    bl_label = 'Start with Map'
    bl_description = ('Start Deadlock with a map .vpk of your own: another build of the Hideout or Midtown, or a '
                      'different map, mounted for this session only')
    bl_options = {'INTERNAL'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default='*.vpk', options={'HIDDEN'})
    map: bpy.props.StringProperty(options={'HIDDEN'})
    resolution: bpy.props.StringProperty(options={'HIDDEN'})
    mods: bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        if not self.filepath:
            # else Blender fills the name field with the open .blend's name
            self.filepath = os.path.join(game_dir() or '', 'citadel', 'maps', '')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        game = game_dir()
        if not game or not os.path.isdir(game):
            self.report({'ERROR'}, 'Deadlock not found (set its folder in the add-on preferences)')
            return {'CANCELLED'}
        path = bpy.path.abspath(self.filepath)
        slug = mapversions.map_slug(path)
        if slug is None:
            self.report({'ERROR'}, f'{os.path.basename(path)} is not a map .vpk (no maps/<name>/world.vwrld_c '
                                   'in it)')
            return {'CANCELLED'}
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(
                os.path.abspath(os.path.join(game, 'citadel', 'maps', f'{slug}.vpk'))):
            path = None  # the game's own file: nothing to mount
        if slug != self.map:
            self.report({'INFO'}, f'{os.path.basename(self.filepath)} holds {slug}: starting on that map')
        return start_session(self, game, slug, self.resolution or '1080', self.mods or 'DEFAULT', map_file=path)


class DLR_OT_game_quit(bpy.types.Operator):
    bl_idname = 'dlr.game_quit'
    bl_label = 'Quit Deadlock'
    bl_description = 'Quit the Deadlock session started from Blender and restore your game settings'

    def execute(self, context):
        global _link, _session
        con = None
        if _link:
            con = _link.con
            _link.running = False
            _link.remove_spawned()
            _link.restore_cvars()
        if _session:
            _session.stop(con)
            _session = None
        if _link:
            _link.stop()
            _link = None
        return {'FINISHED'}


replay_loading = False  # set by replay.py between playdemo and the replay playing
_reload = None  # the map reload in progress: {port, setup, launched, since, steady, last, map}
RELOAD_STEADY = 8.0  # as Session: a console client connecting mid-load can hang the game
RELOAD_TIMEOUT = 120.0


def _reload_poll():
    """Connects again once the reloaded map has drawn steadily for a while."""
    global _reload
    r = _reload
    if r is None:
        return None
    views = gamelaunch._bridge_views()
    now = time.time()
    if views is not None and views > r['last'] >= 0:
        r['steady'] = r['steady'] or now
    else:
        r['steady'] = None
    r['last'] = -1 if views is None else views
    if r['steady'] and now - r['steady'] >= RELOAD_STEADY:
        try:
            connect(bpy.context, r['port'], r['setup'], launched=r['launched'])
            if r['then'] and _link:
                _link.con.send(*r['then'])
        except OSError as error:
            gamelaunch.log(f'map reload: could not connect again: {error}')
        finally:
            _reload = None
        _redraw_properties()
        return None
    if now - r['since'] > RELOAD_TIMEOUT:
        _reload = None
        gamelaunch.log('map reload: the game did not come back (Connect when it is up)')
        _redraw_properties()
        return None
    _redraw_properties()
    return 0.5


# Which Deadlock is running, for the panel's Start/Connect choice. Linux reads /proc in about 2 ms, right in the
# draw. Windows needs a PowerShell call (about a second), so a thread reads it, first when the add-on loads so the
# panel has it when opened. The poll stops once the panel hasn't been drawn for a while.
GAME_STATE_UNREAD = 'unread'
_game_state = {'value': GAME_STATE_UNREAD, 'checked': 0.0, 'busy': False, 'drawn': 0.0, 'shown': None}
GAME_STATE_INTERVAL = 2.0


def _read_game_state(game):
    try:
        value = gamelaunch.game_state(game)
    except OSError:
        value = None
    _game_state.update(value=value, checked=time.time(), busy=False)


def _refresh_game_state():
    if _game_state['busy'] or time.time() - _game_state['checked'] < GAME_STATE_INTERVAL:
        return
    if os.name == 'nt':
        _game_state['busy'] = True
        threading.Thread(target=_read_game_state, args=(game_dir(),), daemon=True).start()
    else:
        _read_game_state(game_dir())


def _game_state_poll():
    if time.time() - _game_state['drawn'] > 3 * GAME_STATE_INTERVAL:
        return None
    _refresh_game_state()
    if _game_state['value'] != _game_state['shown']:
        _redraw_properties()
    return 0.5


def running_game_state():
    """gamelaunch.game_state, or GAME_STATE_UNREAD until the first read on Windows. Kept fresh while a panel asks."""
    _game_state['drawn'] = time.time()
    _refresh_game_state()
    if not bpy.app.timers.is_registered(_game_state_poll):
        bpy.app.timers.register(_game_state_poll, first_interval=0.5)
    _game_state['shown'] = _game_state['value']
    return _game_state['shown']


def _redraw_properties():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {'PROPERTIES', 'VIEW_3D'}:
                area.tag_redraw()


LOGGED_MAP = re.compile(rb'CL:  \[\d+: (\w+) \| main lump \| mapload\]')
LOG_TAIL = 1 << 20
LOG_FRESH = 60.0


def logged_map():
    """The map a replay or live match plays, from the console log (-condebug, Start's sessions): the game runs no
    server then, so status lists no spawn groups. The client loads a 'start' group before the map. None if the log
    isn't being written (a game launched another way)."""
    game = game_dir()
    path = os.path.join(game, 'citadel', 'console.log') if game else ''
    try:
        if time.time() - os.path.getmtime(path) > LOG_FRESH:
            return None
        with open(path, 'rb') as f:
            f.seek(max(0, os.path.getsize(path) - LOG_TAIL))
            tail = f.read()
    except OSError:
        return None
    found = [m for m in LOGGED_MAP.findall(tail) if m != b'start']
    return found[-1].decode() if found else None


def reconnect_after_load(lk, label, setup=None, then=()):
    """The game is loading something new (map, replay): drop the link and connect again once it draws steadily.
    then: console commands sent once connected (unlike setup, not kept for later reloads)."""
    global _link, _reload
    lk.stop()
    _link = None
    _reload = {'port': lk.port, 'setup': lk.launch_setup if setup is None else setup, 'launched': lk.launched,
               'since': time.time(), 'steady': None, 'last': -1, 'map': label, 'then': tuple(then)}
    bpy.app.timers.register(_reload_poll, first_interval=1.0)


class DLR_OT_game_reload_map(bpy.types.Operator):
    bl_idname = 'dlr.game_reload_map'
    bl_label = 'Reload Map'
    bl_description = ('Load the map again: everything on it comes back as at the start of a match (Patrons, Walkers, '
                      'Guardians, Mid-boss), then the Map menu\'s choices apply again and rigs, models and lights '
                      'are spawned again. Takes 10-15 s')

    @classmethod
    def poll(cls, context):
        return _link is not None and _link.running and _reload is None

    def execute(self, context):
        lk = _link
        name = lk.map_name()
        if not name:
            self.report({'ERROR'}, 'could not tell which map the game has loaded')
            return {'CANCELLED'}
        setup = lk.launch_setup
        if not setup and name != 'dl_hideout':
            setup = gamelaunch.CONSOLE_MAP_SETUP
        lk.remove_spawned()
        lk.con.send(f'map {name}')
        time.sleep(0.5)
        reconnect_after_load(lk, name, setup)
        return {'FINISHED'}


MAPS = (('dl_hideout', 'Hideout'), ('dl_midtown', 'Midtown'))


class DLR_OT_game_change_map(bpy.types.Operator):
    bl_idname = 'dlr.game_change_map'
    bl_label = 'Change Map'
    bl_description = ('Load another map in the connected game, leaving a replay or live match. Rigs, models and '
                      'lights are spawned again and the map collision follows. Takes 20-60 s')
    DETAIL = ('Leaves a replay or live match. Rigs, models and lights are spawned again and the map collision '
              'follows. Takes 20-60 s')

    map: bpy.props.EnumProperty(name='Map', items=[(m, title, '') for m, title in MAPS])
    empty: bpy.props.BoolProperty(
        name='Empty Map', default=False, options={'SKIP_SAVE'},
        description='Keep the map\'s own NPCs, bosses and pickups out (the Map menu), for a replay bake')

    @classmethod
    def poll(cls, context):
        return _link is not None and _link.running and _reload is None

    @classmethod
    def description(cls, context, properties):
        if _link is not None and _link.replay is not None and properties.map == _link.loaded_map:
            if properties.empty:
                return (f'Load the {dict(MAPS)[properties.map]} as a normal match without its troopers, bosses, '
                        f'camps or pickups (the Map menu brings them back), with the baked rigs as puppets. '
                        f'Takes 20-60 s')
            return (f'Load the {dict(MAPS)[properties.map]} as a normal match, with the baked rigs as puppets. '
                    f'Rigs, models and lights are spawned again. Takes 20-60 s')
        return f'Load the {dict(MAPS)[properties.map]} in the connected game. {cls.DETAIL}'

    def execute(self, context):
        from . import replay
        lk = _link
        if self.empty:
            # applied by the connect after the load (world_off); the replay's own NPCs are about to go anyway
            context.scene.dlr_game_world = set()
        replay.stop_watching()
        setup = () if self.map == 'dl_hideout' else gamelaunch.CONSOLE_MAP_SETUP
        lk.replay = None
        lk.remove_spawned()
        lk.con.send(f'map {self.map}')
        time.sleep(0.5)
        reconnect_after_load(lk, dict(MAPS)[self.map], setup)
        return {'FINISHED'}


class DLR_PT_game_world(bpy.types.Panel):
    # a popover rather than a menu: a menu closes on the first click, this stays open for picking several
    bl_label = 'In the Game'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'

    def draw(self, context):
        col = self.layout.column(align=True)
        for gid, label, _desc, *_ in WORLD_GROUPS:
            col.prop_enum(context.scene, 'dlr_game_world', gid, text=label)
        col.prop(context.scene, 'dlr_game_ziplines', toggle=True)
        lk = _link
        if lk and lk.needs_reload:
            self.layout.operator(DLR_OT_game_reload_map.bl_idname, icon='FILE_REFRESH')


class DLR_OT_game_use_engine(bpy.types.Operator):
    bl_idname = 'dlr.game_use_engine'
    bl_label = 'Show the Game in the Viewport'
    bl_description = ('Switch the render engine to Deadlock (game): the viewport shows the game, and rigs, models '
                      'and lights are put in it')

    def execute(self, context):
        context.scene.render.engine = ENGINE_ID
        show_game_in_viewports(context)
        return {'FINISHED'}


class DLR_OT_game_disconnect(bpy.types.Operator):
    bl_idname = 'dlr.game_disconnect'
    bl_label = 'Disconnect'

    def execute(self, context):
        global _link
        if _link:
            _link.stop()
            _link = None
        return {'FINISHED'}


class DLR_OT_game_pose_rig(bpy.types.Operator):
    bl_idname = 'dlr.game_pose_rig'
    bl_label = 'Pose in Game'
    bl_description = ('Spawn the selected rig\'s hero in the game and pose it from the rig: the game draws and lights '
                      'it (viewport and F12), and it follows keyframes and posing. Visible rigs are added by '
                      'themselves; this brings back one taken out of the game')

    @classmethod
    def poll(cls, context):
        if _link is None or not _link.running or _link.poses is None:
            return False
        obj = context.active_object
        if prop_model(obj) or wants_game_mesh(obj):
            return obj.name not in _link.props
        if wants_game_light(obj):
            return obj.name not in _link.lights
        arm = puppet_armature(obj)
        return arm is not None and arm.name not in _link.puppets

    def execute(self, context):
        obj = context.active_object
        if prop_model(obj) or wants_game_mesh(obj) or wants_game_light(obj):
            _link.declined.discard(obj.name)
            # Spawned with the next viewport or render update.
            obj.update_tag()
            return {'FINISHED'}
        arm = puppet_armature(obj)
        _link.declined.discard(arm.name)
        try:
            _link.add_puppet(arm)
            _link.send_poses(context.evaluated_depsgraph_get())
        except (OSError, ValueError, TimeoutError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        # Hide the rig's own meshes from the overlay.
        arm.update_tag()
        return {'FINISHED'}


class DLR_OT_game_unpose_rig(bpy.types.Operator):
    bl_idname = 'dlr.game_unpose_rig'
    bl_label = 'Remove from Game'
    bl_description = ('Remove it from the game. A game model\'s empty (Add Game Model) is deleted from the scene too; '
                      'rigs and lights stay in Blender')
    bl_options = {'REGISTER', 'UNDO'}

    armature: bpy.props.StringProperty()

    @classmethod
    def description(cls, context, properties):
        what = ''
        if _link:
            name = properties.armature
            if name in _link.puppets:
                what = f'{os.path.basename(_link.puppets[name].model)}, entity {_link.puppets[name].entity}'
            elif name in _link.props:
                what = f'{os.path.basename(_link.props[name].model)}, entity {_link.props[name].entity}'
            elif name in _link.lights:
                what = f'{_link.lights[name].spec[0]}, entity {_link.lights[name].entity}'
        return f'{cls.bl_description}.\n{what}' if what else cls.bl_description

    def execute(self, context):
        puppet = _link.puppets.get(self.armature) if _link else None
        prop = _link.props.get(self.armature) if _link else None
        light = _link.lights.get(self.armature) if _link else None
        if puppet or prop or light:
            _link.declined.add(self.armature)
            if puppet:
                _link.remove_puppet(puppet)
            elif prop:
                _link.remove_prop(prop)
            else:
                _link.remove_light(light)
            arm = bpy.data.objects.get(self.armature)
            if arm and prop and arm.type == 'EMPTY' and not arm.children:
                _link.declined.discard(arm.name)
                bpy.data.objects.remove(arm)
            elif arm:
                arm.update_tag()
        return {'FINISHED'}


class DLR_OT_game_add_model(bpy.types.Operator):
    bl_idname = 'dlr.game_add_model'
    bl_label = 'Add Game Model'
    bl_description = ('Add a game model at the 3D cursor (any vmdl in the game files, e.g. props/barrel_03): an empty '
                      'that the game draws the model at. Outside the Deadlock render engine its meshes and materials '
                      'are imported under the empty too, for Cycles and EEVEE. Move, turn and scale the empty. Any '
                      'object with a dlr_game_model property works the same way')
    bl_options = {'REGISTER', 'UNDO'}

    model: bpy.props.StringProperty(name='Model', description='Game model path, e.g. props/barrel_03 or '
                                    'models/props/barrel_03.vmdl. Type words of the name to search the game\'s '
                                    'models',
                                    search=lambda self, context, text: search_game_models(text))
    meshes: bpy.props.BoolProperty(name='Import Meshes', description='Import the model\'s meshes and materials '
                                   'under the empty (on by default outside the Deadlock render engine). The game '
                                   'draws its own model, so they stay out of the game', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=600)

    def execute(self, context):
        path = game_model_path(self.model)
        if not path:
            self.report({'ERROR'}, 'no model path given')
            return {'CANCELLED'}
        if not self.properties.is_property_set('meshes'):
            self.meshes = context.scene.render.engine != ENGINE_ID
        # made first so it gets the model's name, not an imported armature
        obj = bpy.data.objects.new(os.path.splitext(os.path.basename(path))[0], None)
        obj.empty_display_type = 'ARROWS'
        obj.empty_display_size = 0.5
        obj[PROP_KEY] = path
        obj.location = context.scene.cursor.location
        context.collection.objects.link(obj)
        imported = []
        if self.meshes:
            from . import modelimport
            if context.window:
                context.window.cursor_set('WAIT')
            try:
                imported = modelimport.import_model(modelgeo.short_path(path), game_dir())
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                bpy.data.objects.remove(obj)
                self.report({'ERROR'}, f'import failed: {error}')
                return {'CANCELLED'}
            finally:
                if context.window:
                    context.window.cursor_set('DEFAULT')
        for child in imported:
            if child.parent is None:
                child.parent = obj
            if child.type in MESH_TYPES:
                setattr(child, MESH_KEY, False)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class DLR_OT_game_add_light(bpy.types.Operator):
    bl_idname = 'dlr.game_add_light'
    bl_label = 'Add Game Light'
    bl_description = ('Add a spot light at the 3D cursor that the game draws too, shadows included. Any spot, point '
                      'or area light with "Light in Game" on works the same way. Moves reach the game a server tick '
                      'later; other changes (energy, colour, cone, size, shadow) spawn the game light again')
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        data = bpy.data.lights.new('Game Light', 'SPOT')
        data.energy = 1000.0
        data.spot_size = math.radians(60)
        data.spot_blend = 0.25
        obj = bpy.data.objects.new('Game Light', data)
        setattr(obj, LIGHT_KEY, True)
        obj.location = context.scene.cursor.location
        context.collection.objects.link(obj)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}


class DLR_OT_game_pause(bpy.types.Operator):
    bl_idname = 'dlr.game_pause'
    bl_label = 'Pause Game'
    bl_description = ('Stop the game clock so effects, animation and NPCs hold still between renders and in the '
                      'viewport. F12 and animation renders still step it by the frame time')

    @classmethod
    def poll(cls, context):
        return _link is not None and _link.running and _link.poses is not None

    def execute(self, context):
        state = _link.set_paused(not _link.paused)
        if state is not None and not state['available']:
            _link.paused = False
            self.report({'ERROR'}, 'the bridge has no game clock (bridge.log: cvars not found)')
            return {'CANCELLED'}
        return {'FINISHED'}


class DLR_PT_game_render(bpy.types.Panel):
    bl_label = 'Deadlock Game'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        col = self.layout.column()
        lk = _link
        if lk and lk.running:
            uitext.label(context, col, f'Connected (port {lk.port})', icon='LINKED')
        else:
            col.label(text='Not connected', icon='UNLINKED')
        uitext.label(context, col, 'The game controls are in the 3D view sidebar: Deadlock Rigs > Game', icon='INFO')
        col.separator()
        col.label(text='Render Resolution')
        col.prop(context.scene, 'dlr_game_render_size', text='')
        col.label(text='Colour')
        col.prop(context.scene, 'dlr_game_colour', text='')


def _draw_in_game(context, layout, lk):
    """What Blender put in the game, in folding groups. A rig's own meshes count under the rig: a hero can bring
    a dozen, an imported car a hundred."""
    rig_meshes = {}
    models = []
    for name, prop in lk.props.items():
        if prop.skin in lk.puppets:
            rig_meshes[prop.skin] = rig_meshes.get(prop.skin, 0) + 1
        else:
            models.append(name)
    rigs = [(name, f'{name} ({rig_meshes[name]} meshes)' if name in rig_meshes else name) for name in lk.puppets]
    groups = (('dlr_game_list_rigs', 'Rigs', 'OUTLINER_OB_ARMATURE', rigs),
              ('dlr_game_list_models', 'Models', 'MESH_CUBE', [(n, n) for n in sorted(models)]),
              ('dlr_game_list_lights', 'Lights', 'LIGHT', [(n, n) for n in lk.lights]))
    wm = context.window_manager
    for key, title, icon, rows in groups:
        if not rows:
            continue
        open_ = getattr(wm, key)
        header = layout.row()
        header.alignment = 'LEFT'
        header.prop(wm, key, text=f'{title} in the game ({len(rows)})', emboss=False,
                    icon='DISCLOSURE_TRI_DOWN' if open_ else 'DISCLOSURE_TRI_RIGHT')
        if not open_:
            continue
        for name, text in rows:
            row = uitext.label(context, layout, text, icon=icon, buttons=1)
            row.operator(DLR_OT_game_unpose_rig.bl_idname, text='', icon='X').armature = name


class DLR_PT_game_motion_blur(bpy.types.Panel):
    bl_label = 'Motion Blur'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_options = {'DEFAULT_CLOSED'}
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw_header(self, context):
        self.layout.prop(context.scene.render, 'use_motion_blur', text='')

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        render = context.scene.render
        layout.active = render.use_motion_blur
        col = layout.column()
        col.prop(render, 'motion_blur_position', text='Position')
        col.prop(render, 'motion_blur_shutter')
        col.prop(context.scene.eevee, 'motion_blur_steps', text='Steps')
        steps = motion_blur_steps(context.scene)
        uitext.label(context, col, f'{steps} game captures per frame (F12 only)', icon='INFO')


class DLR_PT_game_motion_blur_curve(bpy.types.Panel):
    bl_label = 'Shutter Curve'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_parent_id = 'DLR_PT_game_motion_blur'
    bl_options = {'DEFAULT_CLOSED'}
    COMPAT_ENGINES = {ENGINE_ID}

    def draw(self, context):
        layout = self.layout
        render = context.scene.render
        layout.active = render.use_motion_blur
        layout.template_curve_mapping(render, 'motion_blur_shutter_curve')
        row = layout.row(align=True)
        for shape, icon in (('SMOOTH', 'SMOOTHCURVE'), ('ROUND', 'SPHERECURVE'), ('ROOT', 'ROOTCURVE'),
                            ('SHARP', 'SHARPCURVE'), ('LINE', 'LINCURVE'), ('MAX', 'NOCURVE')):
            row.operator('render.shutter_curve_preset', icon=icon, text='').shape = shape


class DLR_PT_game_passes(bpy.types.Panel):
    bl_label = 'Passes'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'view_layer'
    COMPAT_ENGINES = {ENGINE_ID}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        col = layout.column()
        col.prop(context.view_layer, 'use_pass_z')
        col.prop(context.view_layer, 'use_pass_mist')
        col.prop(context.view_layer, 'use_pass_normal')
        uitext.label(context, col, 'From the game\'s depth and normals (F12 only). Mist settings: World tab',
                     icon='INFO')
        col = layout.column(heading='Light')
        col.prop(context.view_layer, 'use_pass_emit', text='Emission')
        uitext.label(context, col, 'What glows (effects, self-illumination), in Scene Linear units', icon='INFO')
        col = layout.column(heading='Layers')
        for name in RENDER_LAYERS:
            col.prop(context.view_layer, f'dlr_game_layer_{name.lower()}')
            if name == 'Characters':
                col.prop(context.view_layer, 'dlr_game_layer_each_character')
        layout.prop(context.view_layer, 'dlr_game_viewport_layer', text='Viewport')
        col = layout.column(heading='Cryptomatte')
        col.prop(context.view_layer, 'use_pass_cryptomatte_object', text='Object')
        col.prop(context.view_layer, 'use_pass_cryptomatte_material', text='Material')
        col.prop(context.view_layer, 'use_pass_cryptomatte_asset', text='Asset')
        col.prop(context.view_layer, 'pass_cryptomatte_depth', text='Levels')
        uitext.label(context, col, 'IDs from the Blender objects where they line up with the game\'s depth; the '
                                   'rest of the game frame is one "Deadlock world" ID', icon='INFO')


class DLR_PT_game(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Game'
    bl_parent_id = 'DLR_PT_main'
    bl_order = 2

    def draw(self, context):
        col = self.layout.column()
        lk = _link
        if lk and lk.running and context.scene.render.engine != ENGINE_ID:
            col.operator(DLR_OT_game_use_engine.bl_idname, icon='RESTRICT_RENDER_OFF')
        if lk and lk.running:
            uitext.label(context, col, f'Connected (port {lk.port})', icon='LINKED')
            uitext.label(context, col, 'Camera: bridge (free camera)' if lk.bridge else
                         'Camera: console (moves the hero; start the session with --bridge for a free camera)')
            if lk.stream:
                w, h = lk.stream.size
                uitext.label(context, col, f'Streaming the game window ({w}x{h})')
            elif lk.frame:
                uitext.label(context, col, f'Screenshot mode: frame {lk.frame[2]}, {lk.timing * 1000:.0f} ms')
            if not lk.stream and lk.frames_error:
                uitext.label(context, col, f'No game frames: {lk.frames_error}', icon='ERROR')
            if lk.outside:
                uitext.label(context, col, 'View is outside the play area', icon='ERROR')
            row = col.row(align=True)
            shown = len(context.scene.dlr_game_world) + context.scene.dlr_game_ziplines
            row.popover('DLR_PT_game_world', text=f'Map: {shown}/{len(WORLD_GROUPS) + 1} in the game', icon='WORLD')
            row.operator(DLR_OT_game_reload_map.bl_idname, text='', icon='FILE_REFRESH')
            others = [(m, title) for m, title in MAPS if m != lk.loaded_map]
            row = uitext.buttons(context, col, *(f'Load {title}' for _m, title in others))
            for m, title in others:
                row.operator(DLR_OT_game_change_map.bl_idname, text=f'Load {title}', icon='WORLD').map = m
            if lk.needs_reload:
                col.operator(DLR_OT_game_reload_map.bl_idname, icon='FILE_REFRESH')
            if lk.poses and lk.replay is None:  # a replay's clock follows the timeline
                col.operator(DLR_OT_game_pause.bl_idname, text='Resume Game' if lk.paused else 'Pause Game',
                             icon='PLAY' if lk.paused else 'PAUSE', depress=lk.paused)
            if lk.poses:
                arm = puppet_armature(context.active_object)
                if arm is not None and arm.name in lk.declined:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, icon='ARMATURE_DATA')
                obj = context.active_object
                if (prop_model(obj) or wants_game_mesh(obj)) and obj.name in lk.declined and obj.name not in lk.late:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, text='Show in Game', icon='MESH_CUBE')
                if wants_game_light(obj) and obj.name in lk.declined:
                    col.operator(DLR_OT_game_pose_rig.bl_idname, text='Show in Game', icon='LIGHT')
                _draw_in_game(context, col, lk)
                for name, late in lk.late.items():
                    if late.kind == 'prop' and late.entity is not None and late.until == float('inf'):
                        away = f' ({late.distance:.0f} m away)' if late.distance is not None else ''
                        uitext.label(context, col, f'{name}: shows once the view gets near it{away}', icon='TIME')
                col.operator('dlr.game_model_browser', icon='ADD')
                col.operator('dlr.game_effect_browser', icon='PARTICLES')
                col.operator(DLR_OT_game_add_light.bl_idname, icon='LIGHT_SPOT')
            _object_toggles(context, col)
            row = uitext.buttons(context, col, DLR_OT_game_disconnect.bl_label,
                                 *([DLR_OT_game_quit.bl_label] if _session else []))
            row.operator(DLR_OT_game_disconnect.bl_idname)
            if _session:
                row.operator(DLR_OT_game_quit.bl_idname, icon='QUIT')
        elif _reload is not None:
            uitext.label(context, col, f'Reloading {_reload["map"]} ({time.time() - _reload["since"]:.0f} s)',
                         icon='TIME')
        elif _session and not _session.error and not _session.ready.is_set():
            uitext.label(context, col, _session.status, icon='TIME')
        else:
            state = running_game_state()
            if state == 'bridge':
                col.operator(DLR_OT_game_connect.bl_idname, icon='UNLINKED')
            elif state in ('secure', 'nobridge'):
                why = 'without -insecure' if state == 'secure' else 'without the camera bridge'
                uitext.label(context, col, f'Deadlock is running {why}. Close it so Start can relaunch it with '
                             '-insecure and the bridge', icon='ERROR')
                row = col.row()
                row.enabled = False
                row.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
            elif state == 'none':
                col.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
            elif state == GAME_STATE_UNREAD:
                col.label(text='Looking for Deadlock', icon='TIME')
            else:
                row = uitext.buttons(context, col, DLR_OT_game_start.bl_label, DLR_OT_game_connect.bl_label)
                row.operator(DLR_OT_game_start.bl_idname, icon='PLAY')
                row.operator(DLR_OT_game_connect.bl_idname, icon='UNLINKED')
            col.operator('dlr.game_model_browser', icon='ADD')
            col.operator('dlr.game_effect_browser', icon='PARTICLES')
            col.operator(DLR_OT_game_add_light.bl_idname, icon='LIGHT_SPOT')
            _object_toggles(context, col)
        if _session and _session.error:
            uitext.label(context, col, _session.error, icon='ERROR')
        if lk and lk.error:
            uitext.label(context, col, lk.error, icon='ERROR')
        if (lk and (lk.error or (not lk.stream and lk.frames_error))) or (_session and _session.error):
            uitext.label(context, col, f'Log: {gamelaunch.log_path()}')


def _npr_meshable(obj):
    return (obj.type in MESH_TYPES and getattr(obj, MESH_KEY) and 'dl_effect' not in obj
            and rig_mesh_owner(obj) is None)


def npr_targets(context):
    """Meshes Hero Shading applies to when the active object isn't one: the selected ones and those under selected
    empties and armatures (an imported glTF/FBX makes its root empty or armature active)."""
    found = {}
    for obj in context.selected_objects or ([context.active_object] if context.active_object else []):
        for o in (obj, *obj.children_recursive):
            if _npr_meshable(o):
                found[o.name] = o
    return list(found.values())


def _object_toggles(context, col):
    obj = context.active_object
    if obj is not None and obj.type == 'LIGHT':
        col.prop(obj, LIGHT_KEY)
        if getattr(obj, LIGHT_KEY):
            col.prop(obj, LIGHT_FOG_KEY)
        return
    if gamevolume.is_volume_source(obj):
        col.prop(obj, VOLUME_KEY)
        if getattr(obj, VOLUME_KEY):
            col.prop(obj, 'dlr_game_volume_density')
            col.prop(obj, 'dlr_game_volume_resolution')
            col.prop(obj, 'dlr_game_volume_ambient')
        return
    if obj is not None and obj.type in MESH_TYPES:
        if 'dl_effect' in obj:
            return
        col.prop(obj, MESH_KEY)
        if _npr_meshable(obj):
            col.prop(obj, NPR_KEY)
        return
    if obj is not None and obj.type == 'ARMATURE' and obj.get('dlrig'):
        col.prop(obj, RIG_MESH_KEY)
        return
    if obj is not None and obj.get(EFFECT_ADDED_KEY):
        from . import gameeffects
        gameeffects.draw_object(context, col, obj)
        return
    targets = npr_targets(context)
    if targets:
        on = all(getattr(o, NPR_KEY) for o in targets)
        col.operator(DLR_OT_game_hero_shading.bl_idname, icon='CHECKBOX_HLT' if on else 'CHECKBOX_DEHLT',
                     depress=on)


def _mesh_toggled(obj, _context):
    if _link:
        _link.declined.discard(obj.name)
    # Sends it (or takes it out) with the next viewport update.
    obj.update_tag()


def _npr_toggled(obj, _context):
    mesh = _link.meshes.get(obj.name) if _link else None
    if mesh is not None:
        # new materials, so a new model: live vertices can't carry it
        mesh.changed_at, mesh.rebuild = time.time(), True
    obj.update_tag()


class DLR_OT_game_hero_shading(bpy.types.Operator):
    bl_idname = 'dlr.game_hero_shading'
    bl_label = 'Hero Shading'
    bl_description = ('The game lights the selected meshes (and the meshes under selected empties and armatures) '
                      'like a hero: toon light, rim light, dark outline. Click again to light them like map props')
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(npr_targets(context))

    def execute(self, context):
        targets = npr_targets(context)
        on = not all(getattr(o, NPR_KEY) for o in targets)
        for obj in targets:
            if getattr(obj, NPR_KEY) != on:
                setattr(obj, NPR_KEY, on)
        return {'FINISHED'}


def _rig_meshes_toggled(arm, _context):
    if _link:
        _link.declined.discard(arm.name)
    for obj in bpy.data.objects:
        if obj.type in MESH_TYPES and puppet_armature(obj) is arm:
            obj.update_tag()
    arm.update_tag()


def _view_menu(self, context):
    if context.scene.render.engine != ENGINE_ID and _link is not None and _link.running:
        self.layout.operator(DLR_OT_game_plate.bl_idname, icon='IMAGE_BACKGROUND')


CLASSES = (DeadlockGameEngine, DLR_OT_game_connect, DLR_OT_game_disconnect, DLR_OT_game_start,
           DLR_OT_game_start_custom, DLR_OT_game_quit,
           DLR_OT_game_pause, DLR_OT_game_add_model, DLR_OT_game_add_light,
           DLR_OT_game_pose_rig, DLR_OT_game_unpose_rig, DLR_PT_game_render, DLR_PT_game_motion_blur,
           DLR_PT_game_motion_blur_curve, DLR_PT_game_passes, DLR_PT_game,
           DLR_OT_game_use_engine, DLR_OT_game_plate, DLR_OT_game_reload_map, DLR_OT_game_change_map, DLR_PT_game_world,
           DLR_OT_game_hero_shading)


# Blender panels list the engines they show for; a custom engine has to add itself. Output settings (format,
# frame range, output path, encoding), object data (camera lens, mesh, light), physics (cloth, collision, fluid,
# soft and rigid body, fields) and particles are engine independent.
SHARED_PANEL_CONTEXTS = {'output', 'data', 'physics', 'particle'}


# The Workbench light panel only has the light type; EEVEE's have colour, power, radius, shadow and the spot cone,
# everything a game light is made from.
LIGHT_PANELS_SKIPPED = {'DATA_PT_light', 'NODE_DATA_PT_light'}
LIGHT_PANELS_EEVEE = ('DATA_PT_EEVEE_light', 'DATA_PT_EEVEE_light_distance', 'DATA_PT_EEVEE_light_shadow')
# A mesh in the game takes its materials' base colour or image; these list EEVEE but not BLENDER_RENDER.
MATERIAL_PANELS_EEVEE = ('EEVEE_MATERIAL_PT_context_material', 'EEVEE_MATERIAL_PT_surface')
# F12 renders blur the game frame by the game's depth with these (addon/dof.py).
CAMERA_PANELS_DOF = ('DATA_PT_camera_dof', 'DATA_PT_camera_dof_aperture')
# The Mist pass (DLR_PT_game_passes) reads the world's mist start, depth and falloff.
WORLD_PANELS_EEVEE = ('EEVEE_WORLD_PT_mist',)
# Film > Transparent (Workbench's panel has only that) and the view transform: F12 results are linear, so AgX
# washes the game frame out unless the user can pick Standard here.
RENDER_PANELS = ('RENDER_PT_opengl_film', 'RENDER_PT_color_management', 'RENDER_PT_color_management_working_space',
                 'RENDER_PT_color_management_white_balance', 'RENDER_PT_color_management_curves',
                 'RENDER_PT_color_management_advanced')


def _registered_panels():
    # Not dir(bpy.types): getattr on every name makes Blender build a type for other add-ons' classes too, and a
    # broken one (user report: Diffeomorphic's DAZ_UL_CustomMorphs) errors "subtype could not be generated".
    stack, seen = list(bpy.types.Panel.__subclasses__()), set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
        if cls.is_registered:
            yield getattr(cls, 'bl_idname', cls.__name__), cls


def _shared_panels():
    for name, panel in _registered_panels():
        engines = getattr(panel, 'COMPAT_ENGINES', None)
        if (isinstance(engines, set) and 'BLENDER_RENDER' in engines and name not in LIGHT_PANELS_SKIPPED
                and getattr(panel, 'bl_context', None) in SHARED_PANEL_CONTEXTS):
            yield panel
    for name in (LIGHT_PANELS_EEVEE + MATERIAL_PANELS_EEVEE + CAMERA_PANELS_DOF + WORLD_PANELS_EEVEE
                 + RENDER_PANELS):
        panel = getattr(bpy.types, name, None)
        if panel is not None and isinstance(getattr(panel, 'COMPAT_ENGINES', None), set):
            yield panel


def world_off(scene):
    return {g[0] for g in WORLD_GROUPS} - set(scene.dlr_game_world)


def classes_off(scene):
    return set() if scene.dlr_game_ziplines else set(ZIPLINE_CLASSES)


def _world_changed(scene, _context):
    if _link and _link.running and _link.world_off != world_off(scene):
        _link.set_world(world_off(scene))
    if _link and _link.running and _link.classes_off != classes_off(scene):
        try:
            _link.set_classes_off(classes_off(scene))
        except (OSError, TimeoutError) as error:
            _link.error = f'ziplines: {error}'


LAYER_DESCRIPTIONS = {
    'World': 'A pass with only the map in the frame: no characters or effects (F12 only)',
    'Characters': 'A pass with only heroes, NPCs and animated props, transparent around them (F12 only)',
    'Effects': 'A pass with only particle effects over black, alpha 0: Alpha Over or Add puts them on top '
               '(F12 only)',
    SHADOW_LAYER: 'What the characters\' shadows darken on the map, white elsewhere: Multiply it over the World '
                  'layer (F12 only)',
}


LIVE_LAYER_DESCRIPTIONS = {
    'World': 'Only the map, live',
    'Characters': 'Only heroes, NPCs and animated props, live, over black. The map\'s sky is animated too, so it '
                  'shows here (F12 cuts it out)',
    'Effects': 'Only particle effects, live, over black (no alpha in the viewport)',
}


def _layers_changed(view_layer, _context):
    view_layer.update_render_passes()


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    if os.name == 'nt':
        bpy.app.timers.register(_refresh_game_state, first_interval=0.0)
    for key, default in (('rigs', True), ('models', False), ('lights', True)):
        setattr(bpy.types.WindowManager, f'dlr_game_list_{key}', bpy.props.BoolProperty(
            default=default, description='Show or fold the list'))
    bpy.types.Scene.dlr_game_render_size = bpy.props.EnumProperty(
        name='Game Resolution', default='OUTPUT',
        description='The size the game draws F12 and animation renders at. Any size, also bigger than the screen',
        items=(('OUTPUT', 'Output Size', 'The game draws at the output resolution when it is bigger than the game '
                                         'window; smaller outputs are averaged down from the window\'s frames'),
               ('DOUBLE', 'Twice Output', 'The game draws at twice the output resolution, averaged down: smoother '
                                          'edges, slower, more video memory'),
               ('WINDOW', 'Game Window', 'The game draws at its window\'s size, scaled to the output')))
    bpy.types.Scene.dlr_game_colour = bpy.props.EnumProperty(
        name='Game Colour', default='DISPLAY',
        description='What the Combined pass of F12 and animation renders holds',
        items=(('DISPLAY', 'Game Picture', 'The frame the game shows: exposed, bloomed, vignetted and tonemapped'),
               ('LINEAR', 'Scene Linear', 'The game\'s HDR scene before its exposure, bloom, vignette and tonemap, '
                                          'for EXR and grading. Same scale as the add-on\'s Blender map renders: '
                                          'the Game Look compositor turns it into the game\'s picture')))
    bpy.types.Scene.dlr_game_world = bpy.props.EnumProperty(
        name='In the Game', options={'ENUM_FLAG'}, update=_world_changed,
        items=[(gid, label, desc) for gid, label, desc, *_ in WORLD_GROUPS],
        default={g[0] for g in WORLD_GROUPS} - WORLD_DEFAULT_OFF,
        description='What of the map\'s life is in the game. Sent again on every connect. Patrons, Walkers, Guardians '
                    'the Mid-boss and the labels only come back with Reload Map once removed')
    bpy.types.Scene.dlr_game_ziplines = bpy.props.BoolProperty(
        name='Ziplines', default=True, update=_world_changed,
        description='The zipline cables in the game. Off hides them from the game\'s picture only: troopers and '
                    'heroes still ride them')
    for name, description in LAYER_DESCRIPTIONS.items():
        setattr(bpy.types.ViewLayer, f'dlr_game_layer_{name.lower()}', bpy.props.BoolProperty(
            name=name, description=description, update=_layers_changed))
    bpy.types.ViewLayer.dlr_game_layer_each_character = bpy.props.BoolProperty(
        name='Each Character', update=_layers_changed,
        description='One more Characters pass per Deadlock rig in the render ("Character <rig>"), drawn with only '
                    'that rig and what is parented to it, held out like the Characters layer. Three more game '
                    'frames per rig (F12 only)')
    bpy.types.ViewLayer.dlr_game_viewport_layer = bpy.props.EnumProperty(
        name='Viewport Layer', default='ALL',
        items=[('ALL', 'All', 'The whole game frame')]
        + [(name, name, LIVE_LAYER_DESCRIPTIONS[name]) for name in LAYER_CLASSES],
        description='The game draws only this render layer in a Rendered viewport. F12 renders the whole frame '
                    'and its ticked layers either way')
    bpy.types.Object.dlr_game_light = bpy.props.BoolProperty(
        name='Light in Game',
        description='The game draws this spot, point or area light too (Deadlock Game render engine)')
    bpy.types.Object.dlr_game_volume = bpy.props.BoolProperty(
        name='Volume in Game', update=lambda obj, _context: obj.update_tag(),
        description='The game draws this smoke domain or VDB volume, lit by the scene\'s lights, in front of and '
                    'behind its own scene. Bake smoke first')
    bpy.types.Object.dlr_game_volume_density = bpy.props.FloatProperty(
        name='Density', min=0.0, soft_max=10.0, default=1.0, update=lambda obj, _context: obj.update_tag(),
        description='Multiplies the material\'s Principled Volume density for the game')
    bpy.types.Object.dlr_game_volume_resolution = bpy.props.IntProperty(
        name='Resolution', min=16, max=256, default=128, update=lambda obj, _context: obj.update_tag(),
        description='Voxels along the longest side sent to the game. Higher is sharper and slower to update')
    bpy.types.Object.dlr_game_volume_ambient = bpy.props.FloatVectorProperty(
        name='Ambient', subtype='COLOR', size=3, min=0.0, soft_max=1.0, default=(0.02, 0.02, 0.02),
        update=lambda obj, _context: obj.update_tag(),
        description='Light reaching the volume from everywhere, on top of the scene\'s lights (the game\'s '
                    'bounce light isn\'t in it)')
    bpy.types.Object.dlr_game_light_fog = bpy.props.FloatProperty(
        name='Light Fog', min=0.0, soft_max=8.0, default=0.0, update=lambda obj, _context: obj.update_tag(),
        description='How strongly this light lights the game\'s volumetric fog, for visible beams (0: not at all). '
                    'Shows only where the map has fog')
    bpy.types.Object.dlr_game_mesh = bpy.props.BoolProperty(
        name='Mesh in Game', default=True, update=_mesh_toggled,
        description='The game draws this object\'s mesh too, with its materials\' base colour or image (Deadlock '
                    'Game render engine). On for every mesh; untick to keep one out. No collision; edits are sent '
                    'once the mesh has been still for a moment')
    bpy.types.Object.dlr_game_npr = bpy.props.BoolProperty(
        name='Hero Shading', update=_npr_toggled,
        description='The game lights this mesh like a hero (toon light, rim light, dark outline) instead of like a '
                    'map prop. Alt+click to set it on every selected mesh')
    bpy.types.Object.dlr_game_rig_meshes = bpy.props.BoolProperty(
        name='Rig Meshes in Game', default=True, update=_rig_meshes_toggled,
        description='The game draws this rig\'s own meshes, with its face rig (shape keys, face bones, mouth) and '
                    'the hero\'s game materials, instead of the hero model. Off: the hero model, posed by the body '
                    'bones only (the face stays at rest)')
    for panel in _shared_panels():
        panel.COMPAT_ENGINES.add(ENGINE_ID)
    if not bpy.app.timers.is_registered(_poll_frames):
        bpy.app.timers.register(_poll_frames, persistent=True)
    bpy.types.VIEW3D_MT_view.append(_view_menu)
    for handlers in (bpy.app.handlers.render_complete, bpy.app.handlers.render_cancel):
        handlers.append(_render_finished)
    bpy.app.handlers.depsgraph_update_post.append(_mark_mesh_edits)
    bpy.app.handlers.frame_change_post.append(_mark_frame_meshes)
    bpy.app.handlers.depsgraph_update_post.append(_sync_away)
    bpy.app.handlers.frame_change_post.append(_sync_away)


@atexit.register
def _quit():
    if _link:
        _link.stop()
    matbake.clear()


@bpy.app.handlers.persistent
def _mark_mesh_edits(_scene, depsgraph):
    # Here, not in view_update: an F12 render with no game viewport open must still see the edit.
    lk = _link
    if not (lk and lk.meshes):
        return
    updates = depsgraph.updates
    # a render's result image updates after every F12 render
    shading = [u.id for u in updates if isinstance(u.id, (bpy.types.Material, bpy.types.NodeTree))
               or (isinstance(u.id, bpy.types.Image) and u.id.type not in ('RENDER_RESULT', 'COMPOSITING'))]
    if shading:
        lk.mesh_changed(materials=_materials_using({i.original for i in shading}))
    geometry = {u.id.original.name for u in updates if isinstance(u.id, bpy.types.Object) and u.is_updated_geometry}
    if geometry:
        lk.mesh_changed(geometry, _edited_meshes(lk, {u.id.original.name for u in updates
                                                      if isinstance(u.id, bpy.types.Mesh)}))


_last_modes = {}  # game mesh object -> its mode at the last update


def _edited_meshes(lk, updated):
    """The updated Mesh datablocks that were edited (edit mode, sculpt, painting, also the update leaving it). In
    object or pose mode an update is drivers setting shape keys as the rig moves, which doesn't change the mesh's
    weights or topology (live vertices read them afresh only after an edit)."""
    edited = set()
    for name in lk.meshes:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.data is None:
            continue
        mode, before = obj.mode, _last_modes.get(name, 'OBJECT')
        _last_modes[name] = mode
        if obj.data.name in updated and not (mode in ('OBJECT', 'POSE') and before in ('OBJECT', 'POSE')):
            edited.add(obj.data.name)
    return edited


def _materials_using(ids):
    """Names of the materials that are, or use (node groups at any depth, images), one of these datablocks."""
    found = set()

    def uses(tree, seen):
        if tree is None or tree in seen:
            return False
        seen.add(tree)
        if tree in ids:
            return True
        for node in tree.nodes:
            if getattr(node, 'image', None) in ids:
                return True
            if node.type == 'GROUP' and uses(node.node_tree, seen):
                return True
        return False

    for material in bpy.data.materials:
        if material in ids or uses(material.node_tree, set()):
            found.add(material.name)
    return found


@bpy.app.handlers.persistent
def _mark_frame_meshes(_scene, _depsgraph):
    # A new frame fires no depsgraph_update_post, yet an armature, physics or animated keys reshape the mesh.
    lk = _link
    if not (lk and lk.meshes):
        return
    names = [name for name, mesh in lk.meshes.items() if not mesh.skin and (obj := bpy.data.objects.get(name))
             is not None and gamemodel.may_deform(obj)]
    if names:
        lk.mesh_changed(names)


@bpy.app.handlers.persistent
def _sync_away(scene, depsgraph):
    """Under another render engine nothing calls view_update: rigs, props, meshes and lights are sent from here, so
    the game matches the scene when the viewport goes back to Deadlock (game)."""
    lk = _link
    if (lk is None or not lk.running or scene.render.engine == ENGINE_ID or lk.render_shown is not None
            or bpy.app.is_job_running('RENDER')):
        return
    try:
        lk.sync_puppets(depsgraph)
    except (OSError, ValueError, TimeoutError) as error:
        lk.error = f'pose: {error}'


@bpy.app.handlers.persistent
def _render_finished(*_args):
    if _link:
        hid = _link.render_shown is not None and (_link.puppets or _link.props or _link.lights)
        _link.render_shown = None
        _link.release_time()
        _link.hold_viewport(False)
        try:
            _link.use_render_size(None)
        except OSError as error:
            _link.error = f'render size: {error}'
        if hid and not bpy.app.timers.is_registered(_show_render_hidden):
            # F12 runs this handler on the render thread: the depsgraph only from the main thread
            bpy.app.timers.register(_show_render_hidden, first_interval=0.0)


def _show_render_hidden():
    """What the render hid shows again in the viewport."""
    lk = _link
    if bpy.context.window_manager.is_interface_locked:
        return 0.25  # _poll_frames
    if lk and lk.running and lk.render_shown is None:
        try:
            lk.sync_puppets(bpy.context.evaluated_depsgraph_get())
        except (OSError, ValueError, TimeoutError) as error:
            lk.error = f'pose: {error}'


def unregister():
    global _link
    for handlers in (bpy.app.handlers.render_complete, bpy.app.handlers.render_cancel):
        if _render_finished in handlers:
            handlers.remove(_render_finished)
    if _mark_mesh_edits in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_mark_mesh_edits)
    if _mark_frame_meshes in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_mark_frame_meshes)
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if _sync_away in handlers:
            handlers.remove(_sync_away)
    if _link:
        _link.stop()
        _link = None
    for timer in (_poll_frames, _game_state_poll, _refresh_game_state, _show_render_hidden):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    bpy.types.VIEW3D_MT_view.remove(_view_menu)
    for panel in _shared_panels():
        panel.COMPAT_ENGINES.discard(ENGINE_ID)
    matbake.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.dlr_game_world
    del bpy.types.Scene.dlr_game_ziplines
    del bpy.types.Scene.dlr_game_render_size
    del bpy.types.Scene.dlr_game_colour
    for name in LAYER_DESCRIPTIONS:
        delattr(bpy.types.ViewLayer, f'dlr_game_layer_{name.lower()}')
    del bpy.types.ViewLayer.dlr_game_viewport_layer
    del bpy.types.ViewLayer.dlr_game_layer_each_character
    for key in ('rigs', 'models', 'lights'):
        delattr(bpy.types.WindowManager, f'dlr_game_list_{key}')
    del bpy.types.Object.dlr_game_light_fog
    del bpy.types.Object.dlr_game_volume_ambient
    del bpy.types.Object.dlr_game_volume_resolution
    del bpy.types.Object.dlr_game_volume_density
    del bpy.types.Object.dlr_game_volume
    del bpy.types.Object.dlr_game_light
    del bpy.types.Object.dlr_game_mesh
    del bpy.types.Object.dlr_game_rig_meshes
    del bpy.types.Object.dlr_game_npr
