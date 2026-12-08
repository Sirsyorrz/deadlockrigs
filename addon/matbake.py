# SPDX-License-Identifier: GPL-3.0-or-later
"""Cycles bakes of materials the game export can't follow node by node (procedural textures, Bump, shaders in
groups or mixed, transmission). lookup() gives the baked maps of a mesh's material, or queues a bake and gives None;
pump() (from a timer: it writes a .blend) runs the queue one background Blender at a time and returns the names of
the materials whose bake just finished, so their meshes can be exported again."""
import hashlib
import os
import shutil
import subprocess
import tempfile

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, 'matbake_job.py')
CHANNELS = ('color', 'roughness', 'metallic', 'transparency', 'transmission', 'emission', 'normal')
MIN_SIZE, MAX_SIZE = 1024, 2048
FLAT_SIZE = 64  # a stand-in plane's bake, averaged

_root = None
_queue = {}  # key -> (mesh name, material name, size)
_job = None  # (key, Popen, material name)
_loaded = {}  # key -> maps, the last few


def _dir(key):
    global _root
    if _root is None:
        _root = tempfile.mkdtemp(prefix='dlr-matbake-')
    return os.path.join(_root, key)


def _value(v):
    if isinstance(v, bpy.types.ID):
        return f'{type(v).__name__}:{v.name}'
    if hasattr(v, '__len__') and not isinstance(v, str):
        return [_value(x) for x in v]
    return v


def _tree_digest(tree, h, seen):
    if tree is None or tree.name in seen:
        return
    seen.add(tree.name)
    for node in sorted(tree.nodes, key=lambda n: n.name):
        h.update(repr((node.bl_idname, node.name, node.mute)).encode())
        for prop in node.bl_rna.properties:
            if prop.identifier in ('rna_type', 'location', 'location_absolute', 'width', 'height', 'dimensions',
                                   'select', 'show_options', 'show_preview', 'hide', 'label', 'color',
                                   'use_custom_color', 'show_texture', 'warning_propagation', 'parent'):
                continue
            if prop.type in ('COLLECTION',):
                continue
            try:
                h.update(repr((prop.identifier, _value(getattr(node, prop.identifier)))).encode())
            except (AttributeError, TypeError):
                pass
        if node.type == 'VALTORGB':
            ramp = node.color_ramp
            h.update(repr((ramp.interpolation, ramp.color_mode,
                           [(e.position, tuple(e.color)) for e in ramp.elements])).encode())
        mapping = getattr(node, 'mapping', None)
        if isinstance(mapping, bpy.types.CurveMapping):
            h.update(repr([[tuple(p.location) for p in c.points] for c in mapping.curves]).encode())
        for sock in node.inputs:
            if hasattr(sock, 'default_value'):
                h.update(repr((sock.identifier, _value(sock.default_value))).encode())
        image = getattr(node, 'image', None)
        if image is not None:
            h.update(repr((image.filepath, image.is_dirty, image.size[:], image.colorspace_settings.name)).encode())
        if node.type == 'GROUP':
            _tree_digest(node.node_tree, h, seen)
    for link in tree.links:
        h.update(repr((link.from_node.name, link.from_socket.identifier, link.to_node.name,
                       link.to_socket.identifier, link.is_muted)).encode())


def _mesh_digest(mesh, h):
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', co)
    h.update(co.tobytes())
    uv = mesh.uv_layers.active
    if uv is not None:
        data = np.empty(len(mesh.loops) * 2, np.float32)
        uv.data.foreach_get('uv', data)
        h.update(data.tobytes())
    idx = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('material_index', idx)
    h.update(idx.tobytes())
    h.update(repr([m.name if m else '' for m in mesh.materials]).encode())


def _size(material):
    size = MIN_SIZE
    seen = set()
    todo = [material.node_tree]
    while todo:
        tree = todo.pop()
        if tree is None or tree.name in seen:
            continue
        seen.add(tree.name)
        for node in tree.nodes:
            image = getattr(node, 'image', None)
            if image is not None and image.size[0] > 0:
                size = max(size, min(max(image.size[:]), MAX_SIZE))
            if node.type == 'GROUP':
                todo.append(node.node_tree)
    return size


def lookup(obj, material, flat=False):
    """The baked maps {channel: float32 array, top row first} of material on obj's mesh (its own data, without
    modifiers), or None while it is queued, baking, or failed. flat (the game gets the mesh without uvs), or a
    mesh with no uv map: baked on a stand-in plane and averaged, one value per map."""
    mesh = obj.data
    if material.node_tree is None:
        return None
    flat = flat or not isinstance(mesh, bpy.types.Mesh) or not mesh.uv_layers
    h = hashlib.sha1(material.name.encode())
    _tree_digest(material.node_tree, h, set())
    if flat:
        h.update(b'flat')
    else:
        _mesh_digest(mesh, h)
    key = h.hexdigest()[:20]
    if key in _loaded:
        return _loaded[key]
    path = _dir(key)
    if os.path.exists(os.path.join(path, 'done')):
        maps = {c: np.load(os.path.join(path, c + '.npy')).astype(np.float32) for c in CHANNELS}
        if flat:
            maps = {c: np.broadcast_to(m.reshape(-1, m.shape[-1]).mean(axis=0), (4, 4, m.shape[-1])).copy()
                    for c, m in maps.items()}
            # the stand-in's bumps don't line up with the real mesh; their mean would tilt the whole surface
            maps['normal'][:] = (0.5, 0.5, 1.0)
        if len(_loaded) >= 4:
            _loaded.pop(next(iter(_loaded)))
        _loaded[key] = maps
        return maps
    if not os.path.exists(os.path.join(path, 'error')) and (_job is None or _job[0] != key):
        _queue[key] = ('' if flat else mesh.name, material.name, FLAT_SIZE if flat else _size(material))
    return None


def pump():
    """Start the next bake, collect a finished one. Names of the materials whose bake finished (or failed)."""
    global _job
    finished = set()
    if _job is not None:
        key, proc, name = _job
        if proc.poll() is None:
            return finished
        _job = None
        finished.add(name)
        if proc.returncode and not os.path.exists(os.path.join(_dir(key), 'error')):
            with open(os.path.join(_dir(key), 'error'), 'w') as f:
                f.write(f'exit {proc.returncode}')
        error = os.path.join(_dir(key), 'error')
        if os.path.exists(error):
            from . import gamelaunch
            with open(error) as f:
                text = f.read().strip()
            print(f'Deadlock Rigs: baking {name} failed:', text)
            gamelaunch.log(f'material bake: {name} failed: {text.splitlines()[-1] if text else "?"}')
    while _queue and _job is None:
        key = next(iter(_queue))
        mesh_name, mat_name, size = _queue.pop(key)
        mesh, material = bpy.data.meshes.get(mesh_name), bpy.data.materials.get(mat_name)
        if (mesh is None and mesh_name) or material is None:
            continue
        path = _dir(key)
        os.makedirs(path, exist_ok=True)
        blend = os.path.join(path, 'in.blend')
        bpy.data.libraries.write(blend, {mesh, material} - {None}, path_remap='ABSOLUTE', compress=False)
        log = open(os.path.join(path, 'log.txt'), 'w')
        proc = subprocess.Popen([bpy.app.binary_path, '-b', '--factory-startup', blend, '--python', JOB, '--',
                                 mesh_name, mat_name, path, str(size)], stdout=log, stderr=subprocess.STDOUT)
        _job = (key, proc, mat_name)
    return finished


def busy():
    return _job is not None or bool(_queue)


def wait(timeout=120.0):
    """Run the queue to the end (renders: the frame must have the baked materials). Names of the materials baked."""
    import time
    end = time.time() + timeout
    finished = set()
    while busy() and time.time() < end:
        finished |= pump()
        time.sleep(0.05)
    return finished


def clear():
    global _root, _job
    if _job is not None:
        _job[1].kill()
        _job = None
    _queue.clear()
    _loaded.clear()
    if _root is not None:
        shutil.rmtree(_root, ignore_errors=True)
        _root = None
