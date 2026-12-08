# SPDX-License-Identifier: GPL-3.0-or-later
"""Map collision: the map's own collision model (maps/<map>/world_physics.vmdl_c, what players and physics props
collide with) as a hidden mesh in the scene. It lines up with built maps and with the game, so the 3D cursor can be
put on the map's floors and walls with a click and objects dropped onto them, also when the map is only drawn by
the game. Shown, it is a collision object for Blender's own simulations too."""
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
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import gamelaunch, modelgeo, uitext

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
CACHE_VERSION = 1
KEY = 'dlr_collision'  # on the collision object: its map (riglight.MAP_OBJECT_KEYS keeps it out of the game)
COLLECTION = 'Deadlock Collision'
MAPS = (('dl_hideout', 'Hideout', "The collision of the game's Hideout"),
        ('dl_midtown', 'Midtown', "The collision of the match map, Midtown"))
# Physics groups that aren't surfaces anyone stands on: invisible walls (player/NPC clip, sky clip), line-of-sight
# blockers and foliage volumes heroes walk through.
SKIP = ('clip', 'sky', 'obscured', 'citadel_foliage')

_trees = {}  # object name -> (mesh pointer, vertex count, BVHTree)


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
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj.hide_select = True
    obj.hide_set(True)
    return obj


def tree(obj, depsgraph):
    """The collision object's BVH tree in world space, built once per mesh."""
    key = (obj.data.as_pointer(), len(obj.data.vertices))
    cached = _trees.get(obj.name)
    if cached is None or cached[0] != key:
        # FromObject reads the mesh in C (a hidden object too): Midtown's 2.8M triangles take ~0.2 s
        bvh = BVHTree.FromObject(obj, depsgraph)
        _trees[obj.name] = cached = (key, obj.matrix_world.copy(), bvh)
    return cached[1], cached[2]


def ray_cast(context, origin, direction):
    """(location, normal) where the ray first hits the map's collision in world space, or None."""
    obj = collision_object(context.scene)
    if obj is None:
        return None
    matrix, bvh = tree(obj, context.evaluated_depsgraph_get())
    inverse = matrix.inverted()
    local_dir = (inverse.to_3x3() @ direction).normalized()
    hit, normal, _index, _dist = bvh.ray_cast(inverse @ origin, local_dir)
    if hit is None:
        return None
    normal = (matrix.inverted().transposed().to_3x3() @ normal).normalized()
    if normal.dot(direction) > 0:
        normal = -normal  # the side facing the ray: collision shells aren't always wound outward
    return matrix @ hit, normal


def _view_under_mouse(context, event):
    """(area, region, rv3d) of the 3D View's main region under the mouse, or None."""
    for area in context.window.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for region in area.regions:
            if (region.type == 'WINDOW' and region.x <= event.mouse_x < region.x + region.width
                    and region.y <= event.mouse_y < region.y + region.height):
                space = area.spaces.active
                rv3d = space.region_quadviews[0] if space.region_quadviews else space.region_3d
                return area, region, rv3d
    return None


def cursor_matrix(location, normal):
    """The 3D cursor at location with its Z along the surface normal (X kept level on walls)."""
    up = Vector((0.0, 0.0, 1.0))
    x = up.cross(normal) if abs(normal.z) < 0.999 else Vector((1.0, 0.0, 0.0))
    x.normalize()
    y = normal.cross(x)
    rot = Matrix((x, y, normal)).transposed()
    return Matrix.Translation(location) @ rot.to_4x4()


class DLR_OT_collision_import(bpy.types.Operator):
    bl_idname = 'dlr.collision_import'
    bl_label = 'Import Collision'
    bl_description = ("Add the map's own collision (what heroes and props collide with in the game) as a hidden "
                      'mesh: Place Cursor and Drop to Surface use it. It lines up with the game and with built '
                      'maps, is never sent to the game and stays out of renders. The first import of a map takes '
                      'a few seconds (Midtown ~15 s), later ones come from a cache')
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
    _trees.pop(obj.name, None)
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


class DLR_OT_collision_show(bpy.types.Operator):
    bl_idname = 'dlr.collision_show'
    bl_label = 'Show Collision'
    bl_description = ('Show the collision mesh as a wireframe (and hide it again). Shown, Blender snapping and '
                      'simulations (cloth, rigid bodies, fluids, particles) can use it as a collider')

    @classmethod
    def poll(cls, context):
        return collision_object(context.scene) is not None

    def execute(self, context):
        obj = collision_object(context.scene)
        obj.hide_set(not obj.hide_get())
        return {'FINISHED'}


class DLR_OT_collision_cursor(bpy.types.Operator):
    bl_idname = 'dlr.collision_cursor'
    bl_label = 'Place Cursor'
    bl_description = ("Click the map's floors and walls in the 3D View to put the 3D cursor there, turned to the "
                      'surface. Keeps going until Esc or right-click. Add Game Model, Add Game Light and '
                      "Blender's Add menu put new objects at the cursor")

    align: bpy.props.BoolProperty(name='Align to Surface', default=True,
                                  description='Turn the cursor so its Z axis is the surface normal')

    @classmethod
    def poll(cls, context):
        return collision_object(context.scene) is not None and context.window is not None

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set('Click a surface: put the 3D cursor there   Esc / Right-click: done')
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        context.workspace.status_text_set(None)
        return {'FINISHED'}

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self._finish(context)
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}
        found = _view_under_mouse(context, event)
        if found is None:
            return {'PASS_THROUGH'}  # a click on a panel or another editor
        _area, region, rv3d = found
        coord = (event.mouse_x - region.x, event.mouse_y - region.y)
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        hit = ray_cast(context, origin, direction)
        if hit is None:
            self.report({'WARNING'}, 'No map collision under the mouse')
            return {'RUNNING_MODAL'}
        location, normal = hit
        cursor = context.scene.cursor
        if self.align:
            cursor.matrix = cursor_matrix(location, normal)
        else:
            cursor.location = location
        for area in context.window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return {'RUNNING_MODAL'}


def _world_box(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


class DLR_OT_collision_drop(bpy.types.Operator):
    bl_idname = 'dlr.collision_drop'
    bl_label = 'Drop to Surface'
    bl_description = ("Move the selected objects straight down onto the map's collision (the first surface below "
                      'the middle of each one), so they stand on the floor, a table or a ledge')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return collision_object(context.scene) is not None and bool(context.selected_objects)

    def execute(self, context):
        depsgraph = context.evaluated_depsgraph_get()
        dropped = 0
        for obj in context.selected_objects:
            if obj.get(KEY):
                continue
            lo, hi = _world_box(obj, depsgraph)
            middle = (lo + hi) / 2
            hit = ray_cast(context, middle, Vector((0.0, 0.0, -1.0)))
            if hit is None:
                continue
            # parented objects move in their parent's space: shift the world matrix, not location
            obj.matrix_world = Matrix.Translation((0.0, 0.0, hit[0].z - lo.z)) @ obj.matrix_world
            dropped += 1
        if not dropped:
            self.report({'WARNING'}, 'No map collision below the selected objects')
            return {'CANCELLED'}
        return {'FINISHED'}


class DLR_PT_game_collision(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Deadlock Rigs'
    bl_label = 'Map Collision'
    bl_parent_id = 'DLR_PT_game'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        col = self.layout.column()
        scene = context.scene
        obj = collision_object(scene)
        row = col.row(align=True)
        row.prop(scene, 'dlr_collision_map', text='')
        row.operator(DLR_OT_collision_import.bl_idname, text='Import', icon='IMPORT')
        if obj is None:
            uitext.label(context, col, 'Import the map collision to place the 3D cursor and objects on the '
                         "map's floors and walls")
            return
        uitext.label(context, col, f'{obj.name}: {len(obj.data.polygons):,} triangles', icon='MOD_PHYSICS')
        col.operator(DLR_OT_collision_cursor.bl_idname, icon='PIVOT_CURSOR')
        col.operator(DLR_OT_collision_drop.bl_idname, icon='TRIA_DOWN_BAR')
        shown = not obj.hide_get()
        toggle = 'Hide Collision' if shown else 'Show Collision'
        row = uitext.buttons(context, col, toggle, DLR_OT_collision_remove.bl_label)
        row.operator(DLR_OT_collision_show.bl_idname, text=toggle,
                     icon='HIDE_OFF' if shown else 'HIDE_ON', depress=shown)
        row.operator(DLR_OT_collision_remove.bl_idname, icon='X')


CLASSES = (DLR_OT_collision_import, DLR_OT_collision_remove, DLR_OT_collision_show, DLR_OT_collision_cursor,
           DLR_OT_collision_drop, DLR_PT_game_collision)


def register():
    bpy.types.Scene.dlr_collision_map = bpy.props.EnumProperty(
        name='Map', items=MAPS, default='dl_hideout',
        description='The map whose collision Import adds')
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.dlr_collision_map
    _trees.clear()
