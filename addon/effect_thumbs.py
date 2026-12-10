"""Thumbnail renderer for the game effect browser, run as a background Blender:
blender -b --factory-startup -P effect_thumbs.py -- <tools dir> <Deadlock folder> <texture cache>

Builds each effect with the add-on's particle simulation (tools/deadlock_bridge, as Clip Effects) at the moment it
draws the most and renders it with EEVEE on a dark ground, framed on what it drew. Reads JSON jobs from stdin, one per
line: {"items": [[vpcf path, png], ...], "size": 128}. Prints ITEM after each effect (the browser's watchdog) and DONE
once the job is finished; an effect that draws nothing gets png + '.none'."""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, ARGS[0])
from deadlock_bridge import session  # noqa: E402
from deadlock_bridge.blender import particles as bridge  # noqa: E402

session.install_override = ARGS[1]
session.cache_override = ARGS[2]
VIEW = Vector((1.0, -1.2, 0.6)).normalized()
GROUND = 0.03
WORLD = 0.015


def setup(size):
    sc = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    sc.render.engine = 'BLENDER_EEVEE'
    sc.eevee.taa_render_samples = 16
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new('thumb_world')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (WORLD, WORLD, WORLD + 0.004, 1)
    sc.world = world
    mesh = bpy.data.meshes.new('thumb_ground')
    s = 500.0
    mesh.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    ground = bpy.data.objects.new('thumb_ground', mesh)
    mat = bpy.data.materials.new('thumb_ground')
    mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (GROUND, GROUND, GROUND, 1)
    mesh.materials.append(mat)
    sc.collection.objects.link(ground)
    sun = bpy.data.objects.new('thumb_sun', bpy.data.lights.new('thumb_sun', 'SUN'))
    sun.data.energy = 2.0
    sun.rotation_euler = (0.6, 0.2, 0.5)
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new('thumb_cam', bpy.data.cameras.new('thumb_cam'))
    cam.data.lens = 35
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam, {ground, sun, cam}


def frame(cam, holder):
    """Aim the camera at what the effect drew (the middle 94 % of its vertices: a few strays don't shrink it)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in holder.children_recursive:
        ev = obj.evaluated_get(depsgraph)
        if ev.type != 'MESH' or not len(ev.data.vertices):
            continue
        co = np.empty(len(ev.data.vertices) * 3)
        ev.data.vertices.foreach_get('co', co)
        mw = np.array(ev.matrix_world)
        points.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
    if not points:
        return False
    allp = np.concatenate(points)
    lo, hi = np.percentile(allp, 3, axis=0), np.percentile(allp, 97, axis=0)
    centre = Vector((lo + hi) / 2)
    size = max(float(np.max(hi - lo)), 0.3)
    cam.location = centre + VIEW * size * 1.6
    cam.rotation_euler = (-VIEW).to_track_quat('-Z', 'Y').to_euler()
    cam.data.clip_start = size * 0.01
    cam.data.clip_end = size * 20
    return True


def clear(keep):
    for obj in list(bpy.data.objects):
        if obj not in keep:
            bpy.data.objects.remove(obj)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.actions, bpy.data.lights):
        for block in list(coll):
            if not block.users:
                coll.remove(block)


def render(cam, keep, path, png):
    os.makedirs(os.path.dirname(png), exist_ok=True)
    try:
        holder = bridge.spawn_particle_system(bpy.context, path, Matrix(), time=None)
        if holder is not None and frame(cam, holder):
            bpy.context.scene.render.filepath = png
            bpy.ops.render.render(write_still=True)
        else:
            open(png + '.none', 'w').close()
    except Exception as error:  # noqa: BLE001 (an effect the simulation can't build only costs its own thumbnail)
        print('thumb failed', path, error, file=sys.stderr)
        open(png + '.none', 'w').close()
    clear(keep)


def main():
    cam = keep = None
    size = None
    for line in sys.stdin:
        job = json.loads(line)
        if job.get('size') != size:
            size = job.get('size', 128)
            cam, keep = setup(size)
        for path, png in job['items']:
            render(cam, keep, path, png)
            print('ITEM', flush=True)
        print('DONE', flush=True)


main()
