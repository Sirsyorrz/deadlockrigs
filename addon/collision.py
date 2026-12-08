# SPDX-License-Identifier: GPL-3.0-or-later
"""Map collision: the map's own collision model (maps/<map>/world_physics.vmdl_c, what players and physics props
collide with) as a mesh in the scene. It lines up with built maps and with the game, so Blender's own tools work
against the map while the game draws it: Shift+Right-click puts the 3D cursor on its floors and walls, snapping
lands on them, and simulations use it as a collider. It is never sent to the game and stays out of renders."""
import importlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time

import bpy
import numpy as np

from . import gamelaunch, modelgeo

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
CACHE_VERSION = 1
KEY = 'dlr_collision'  # on the collision object: its map (riglight.MAP_OBJECT_KEYS keeps it out of the game)
COLLECTION = 'Deadlock Collision'
MAPS = (('dl_hideout', 'Hideout', "The collision of the game's Hideout"),
        ('dl_midtown', 'Midtown', "The collision of the match map, Midtown"))
# Physics groups that aren't surfaces anyone stands on: invisible walls (player/NPC clip, sky clip), line-of-sight
# blockers and foliage volumes heroes walk through.
SKIP = ('clip', 'sky', 'obscured', 'citadel_foliage')


def _addon():
    return importlib.import_module(__package__)


def _solid(name):
    name = name.lower()
    return not any(k in name for k in SKIP) and name != 'physics_blocklos'


def read_glb(path):
    """(positions (V, 3) float32 in Blender axes and metres, triangles (T, 3) int32, {group: triangles}) of the solid
    groups of a world_physics glb, shared vertices welded."""
    with open(path, 'rb') as f:
        blob = f.read()
    length, = struct.unpack_from('<I', blob, 12)
    doc = json.loads(blob[20:20 + length])
    at = 20 + length
    size, = struct.unpack_from('<I', blob, at)
    binary = blob[at + 8:at + 8 + size]
    positions, triangles, groups, base = [], [], {}, 0
    for node in doc.get('nodes', ()):
        name = node.get('name', '')
        if 'mesh' not in node or not _solid(name):
            continue
        matrix = modelgeo._BLENDER_FROM_GLTF @ modelgeo._node_matrix(node)
        for prim in doc['meshes'][node['mesh']]['primitives']:
            if prim.get('mode', 4) != 4 or 'indices' not in prim:
                continue
            pos = modelgeo._accessor(doc, binary, prim['attributes']['POSITION']).astype(np.float64)
            tris = modelgeo._accessor(doc, binary, prim['indices']).astype(np.int64).reshape(-1, 3)
            positions.append(pos @ matrix[:3, :3].T + matrix[:3, 3])
            triangles.append(tris + base)
            groups[name] = groups.get(name, 0) + len(tris)
            base += len(pos)
    if not triangles:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), groups
    # Source2Viewer writes three vertices per triangle: welding takes Midtown from 8.5M to 1.6M
    positions, inverse = np.unique(np.concatenate(positions).astype(np.float32), axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[np.concatenate(triangles)].astype(np.int32)
    keep = (triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & \
           (triangles[:, 0] != triangles[:, 2])
    return positions, triangles[keep], groups


def _map_vpk(game, map_name):
    return os.path.join(game or '', 'citadel', 'maps', f'{map_name}.vpk')


def load(map_name, game):
    """(positions, triangles) of the map's solid collision, from the cache or a fresh Source2Viewer export."""
    vpk = _map_vpk(game, map_name)
    if not os.path.isfile(vpk):
        raise FileNotFoundError(f'{map_name} not found in the game files (set the Deadlock folder in the add-on '
                                'preferences)')
    stamp = f'{CACHE_VERSION}:{os.path.getmtime(vpk)}:{os.path.getsize(vpk)}'
    cache = os.path.join(_addon().user_dir('map_collision'), f'{map_name}.npz')
    try:
        with np.load(cache, allow_pickle=False) as f:
            if str(f['stamp']) == stamp:
                return f['positions'], f['triangles']
    except (OSError, KeyError, ValueError):
        pass
    s2v = _addon().tools_module('pipeline').find_s2v(cache=_addon().user_dir('s2v'))
    tmp = tempfile.mkdtemp(prefix='collision_', dir=_addon().user_dir('map_collision'))
    try:
        model = f'maps/{map_name}/world_physics.vmdl_c'
        run = subprocess.run([s2v, '-i', vpk, '-f', model, '-o', tmp, '--gltf_export_format', 'glb', '-q'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False, timeout=600,
                             creationflags=NO_WINDOW)
        # the model's render meshes (none) go to world_physics.glb, its physics shapes to world_physics_physics.glb
        glb = os.path.join(tmp, 'maps', map_name, 'world_physics_physics.glb')
        if not os.path.exists(glb):
            error = run.stderr.decode(errors='replace').strip().splitlines()
            raise RuntimeError(f'Source2Viewer exported no collision for {map_name}'
                               + (f': {error[-1]}' if error else ''))
        positions, triangles, groups = read_glb(glb)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    gamelaunch.log(f'map collision {map_name}: {len(triangles)} triangles from '
                   + ', '.join(f'{g} {n}' for g, n in sorted(groups.items())))
    tmp_cache = cache + '.tmp.npz'
    np.savez(tmp_cache, stamp=np.array(stamp), positions=positions, triangles=triangles)
    os.replace(tmp_cache, cache)
    return positions, triangles


def collision_objects(scene):
    return [o for o in scene.objects if o.get(KEY) and o.type == 'MESH']


def collision_object(scene):
    found = collision_objects(scene)
    return found[0] if found else None


def _collection(scene):
    coll = bpy.data.collections.get(COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def make_object(scene, map_name, positions, triangles):
    title = dict((m, t) for m, t, _d in MAPS).get(map_name, map_name)
    mesh = bpy.data.meshes.new(f'{title} collision')
    mesh.vertices.add(len(positions))
    mesh.vertices.foreach_set('co', positions.ravel())
    mesh.loops.add(triangles.size)
    mesh.loops.foreach_set('vertex_index', triangles.ravel())
    mesh.polygons.add(len(triangles))
    mesh.polygons.foreach_set('loop_start', np.arange(0, triangles.size, 3, dtype=np.int32))
    mesh.update()
    obj = bpy.data.objects.new(f'{title} collision', mesh)
    obj[KEY] = map_name
    _collection(scene).objects.link(obj)
    # visible and drawn as a surface: Shift+Right-click finds the cursor's spot in the viewport's depth, which a
    # hidden or wireframe object doesn't write (in the game-drawn view it still does, but not in Solid)
    obj.hide_render = True
    obj.hide_select = True
    return obj


class DLR_OT_collision_import(bpy.types.Operator):
    bl_idname = 'dlr.collision_import'
    bl_label = 'Add Collision'
    bl_description = ("Add the map's own collision (what heroes and props collide with in the game) as a mesh that "
                      'lines up with the game: Shift+Right-click puts the 3D cursor on its floors and walls, '
                      'snapping lands on it and simulations collide with it. It is never sent to the game and stays '
                      'out of renders. The first one of a map takes a few seconds (Midtown about 10), later ones '
                      'come from a cache')
    bl_options = {'UNDO'}

    def execute(self, context):
        from . import gamerender
        scene = context.scene
        map_name = scene.dlr_collision_map
        for old in collision_objects(scene):
            if old.get(KEY) == map_name:
                self.report({'INFO'}, f'{old.name} is already in the scene')
                return {'CANCELLED'}
        t = time.time()
        context.window.cursor_set('WAIT')
        try:
            positions, triangles = load(map_name, gamerender.game_dir())
        except Exception as error:  # noqa: BLE001 (Source2Viewer download/export errors reach the user as text)
            self.report({'ERROR'}, f'Map collision: {error}')
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        for old in collision_objects(scene):
            remove(old)
        obj = make_object(scene, map_name, positions, triangles)
        self.report({'INFO'}, f'{obj.name}: {len(triangles):,} triangles ({time.time() - t:.1f} s)')
        return {'FINISHED'}


def remove(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    coll = bpy.data.collections.get(COLLECTION)
    if coll is not None and not coll.all_objects:
        bpy.data.collections.remove(coll)


class DLR_OT_collision_remove(bpy.types.Operator):
    bl_idname = 'dlr.collision_remove'
    bl_label = 'Remove Collision'
    bl_description = "Take the map's collision mesh out of the scene"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return collision_object(context.scene) is not None

    def execute(self, context):
        for obj in collision_objects(context.scene):
            remove(obj)
        return {'FINISHED'}


def draw(context, layout):
    """Game panel rows, above Add Game Model: the map to add and Add Collision, then Remove when one is in."""
    scene = context.scene
    row = layout.row(align=True)
    row.prop(scene, 'dlr_collision_map', text='')
    row.operator(DLR_OT_collision_import.bl_idname, icon='MOD_PHYSICS')
    if collision_object(scene) is not None:
        layout.operator(DLR_OT_collision_remove.bl_idname, icon='X')


CLASSES = (DLR_OT_collision_import, DLR_OT_collision_remove)


def register():
    bpy.types.Scene.dlr_collision_map = bpy.props.EnumProperty(
        name='Map', items=MAPS, default='dl_hideout',
        description='The map whose collision Add Collision adds')
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.dlr_collision_map
