"""Triangles of a game model (vmdl_c) as the game draws it with no bodygroup set: LOD 0 meshes of the default mesh
groups, model space in Blender axes and metres (a model drawn at an object's matrix_world sits where the game draws
it for that object: map glTFs and game props share this convention). Used by the Cryptomatte ID render for
game-model props (dlr_game_model), which have no geometry in Blender.

Source2Viewer exports the model as a glb (LOD 0 meshes only, every mesh group); the vmdl's mesh group masks say
which of them the game draws by default. Kept on disk per model and game version, so a model costs one export."""
import importlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import threading

import numpy as np

from . import gamelaunch, s2res

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
CACHE_VERSION = 1
LOD0 = 1

_lock = threading.Lock()
_cache = {}  # (vpk mtime, model) -> (positions, [(triangles, material)]) or None


def _addon():
    return importlib.import_module(__package__)


def drawn_meshes(vmdl):
    """{mesh name: (drawn by default, [material file stems per draw call])} for the LOD 0 meshes embedded in a
    vmdl_c, or None when it can't tell (external meshes, no CTRL block)."""
    res = s2res.read_resource(vmdl)
    if not any(b.kind == 'CTRL' for b in res.blocks):
        return None
    data = res.kv3('DATA').root
    if any(ref for ref in data['m_refMeshes'].py()):
        return None
    groups = data['m_refMeshGroupMasks'].py()
    lods = data['m_refLODGroupMasks'].py()
    default = data['m_nDefaultMeshGroupMask'].py()
    out = {}
    for mesh in res.kv3('CTRL').root['embedded_meshes'].v:
        def field(*keys):
            return next(mesh[k].v for k in keys if k in mesh)
        name = field('m_Name', 'name')
        index = field('m_nMeshIndex', 'mesh_index')
        if index >= len(lods) or not lods[index] & LOD0:
            continue
        mdat = s2res.kv3_decode(res.blocks[field('m_nDataBlock', 'data_block')].data).root
        materials = [os.path.splitext(os.path.basename(call['m_material'].v))[0]
                     for scene_object in mdat['m_sceneObjects'].v for call in scene_object['m_drawCalls'].v]
        drawn = bool(groups[index] & default) if index < len(groups) else True
        if name in out:
            drawn = drawn or out[name][0]
        out[name] = (drawn, materials)
    return out


_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def _accessor(doc, binary, index):
    acc = doc['accessors'][index]
    view = doc['bufferViews'][acc['bufferView']]
    dtype = np.dtype(_COMPONENTS[acc['componentType']])
    width = _WIDTH[acc['type']]
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = view.get('byteStride', 0) or dtype.itemsize * width
    count = acc['count']
    raw = np.frombuffer(binary, np.uint8, count=(count - 1) * stride + dtype.itemsize * width if count else 0,
                        offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (count, dtype.itemsize * width), (stride, 1)) if count else raw
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def _node_matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], np.float64).reshape(4, 4).T
    x, y, z, w = node.get('rotation', (0.0, 0.0, 0.0, 1.0))
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = rot * np.array(node.get('scale', (1.0, 1.0, 1.0)))
    m[:3, 3] = node.get('translation', (0.0, 0.0, 0.0))
    return m


# glTF is y up: Blender (x, y, z) = glTF (x, -z, y)
_BLENDER_FROM_GLTF = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)


def read_glb(path, drawn=None):
    """(positions (V, 3) float32 in Blender axes, [(triangles (T, 3) int32, material)]) of a Source2Viewer glb, or
    None without triangles. drawn: drawn_meshes() of the model (meshes it lists as not drawn are left out)."""
    with open(path, 'rb') as f:
        blob = f.read()
    length, = struct.unpack_from('<I', blob, 12)
    doc = json.loads(blob[20:20 + length])
    binary = b''
    at = 20 + length
    if at + 8 <= len(blob):
        size, = struct.unpack_from('<I', blob, at)
        binary = blob[at + 8:at + 8 + size]
    worlds = {}

    def walk(index, parent):
        node = doc['nodes'][index]
        worlds[index] = parent @ _node_matrix(node)
        for child in node.get('children', ()):
            walk(child, worlds[index])

    for scene in doc.get('scenes', ()):
        for root in scene.get('nodes', ()):
            walk(root, np.eye(4))
    positions, parts, base = [], [], 0
    for index, node in sorted(worlds.items()):
        node = doc['nodes'][index]
        if 'mesh' not in node:
            continue
        mesh = doc['meshes'][node['mesh']]
        name = mesh.get('name', '').rsplit('.vmdl_c.', 1)[-1]
        shown, materials = drawn.get(name, (True, [])) if drawn else (True, [])
        if not shown:
            continue
        # a skinned mesh's vertices are already in model space (its node transform doesn't apply)
        matrix = _BLENDER_FROM_GLTF @ (np.eye(4) if 'skin' in node else worlds[index])
        prims = mesh['primitives']
        for p, prim in enumerate(prims):
            if prim.get('mode', 4) != 4 or 'POSITION' not in prim['attributes']:
                continue
            pos = _accessor(doc, binary, prim['attributes']['POSITION']).astype(np.float64)
            if 'indices' in prim:
                tris = _accessor(doc, binary, prim['indices']).astype(np.int64).reshape(-1, 3)
            else:
                tris = np.arange(len(pos) - len(pos) % 3).reshape(-1, 3)
            if not len(tris):
                continue
            positions.append(pos @ matrix[:3, :3].T + matrix[:3, 3])
            material = materials[p] if len(materials) == len(prims) else ''
            parts.append(((tris + base).astype(np.int32), material))
            base += len(pos)
    if not parts:
        return None
    return np.concatenate(positions).astype(np.float32), parts


def _merge(parts):
    """One triangle list per material."""
    merged = {}
    for tris, material in parts:
        merged.setdefault(material, []).append(tris)
    return [(np.concatenate(lists), material) for material, lists in merged.items()]


def short_path(model):
    """'models/props/barrel_03.vmdl' -> 'props/barrel_03'."""
    model = model.replace('\\', '/').lower()
    for suffix in ('.vmdl_c', '.vmdl'):
        if model.endswith(suffix):
            model = model[:-len(suffix)]
    return model[len('models/'):] if model.startswith('models/') else model


def _cache_file(model):
    return os.path.join(_addon().user_dir('model_geometry'), model.replace('/', '__') + '.npz')


def _load(path, stamp):
    try:
        with np.load(path, allow_pickle=False) as f:
            if str(f['stamp']) != stamp:
                return False
            if not f['positions'].size:
                return None
            names = [str(n) for n in f['materials']]
            return f['positions'], [(f[f'tris{i}'], name) for i, name in enumerate(names)]
    except (OSError, KeyError, ValueError):
        return False


def _save(path, stamp, geometry):
    arrays = {'stamp': np.array(stamp)}
    if geometry is None:
        arrays.update(positions=np.zeros((0, 3), np.float32), materials=np.array([], str))
    else:
        positions, parts = geometry
        arrays.update(positions=positions, materials=np.array([m for _, m in parts], str))
        arrays.update({f'tris{i}': tris for i, (tris, _) in enumerate(parts)})
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _export(s2v, vpk, model):
    """The model's geometry from a fresh Source2Viewer export, None when it has nothing to draw."""
    tmp = tempfile.mkdtemp(prefix='export_', dir=_addon().user_dir('model_geometry'))
    try:
        subprocess.run([s2v, '-i', vpk, '-f', f'models/{model}.vmdl_c', '-o', tmp, '--gltf_export_format', 'glb',
                        '-q'], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False, timeout=120,
                       creationflags=NO_WINDOW)
        glb = os.path.join(tmp, 'models', *model.split('/')) + '.glb'
        if not os.path.exists(glb):
            return None
        raw = gamelaunch.vpk_read(vpk, f'models/{model}.vmdl_c')
        try:
            drawn = drawn_meshes(raw) if raw is not None else None
        except (ValueError, KeyError, IndexError, struct.error) as error:
            gamelaunch.log(f'model geometry {model}: mesh groups unread ({error}), all meshes drawn')
            drawn = None
        geometry = read_glb(glb, drawn)
        return None if geometry is None else (geometry[0], _merge(geometry[1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def triangles(model, game):
    """(positions (V, 3) float32, [(triangles (T, 3) int32, material)]) of a model ('props/barrel_03' or
    'models/props/barrel_03.vmdl') in the game folder game, or None (nothing drawn, not found, no Source2Viewer
    yet)."""
    model = short_path(model)
    vpk = os.path.join(game or '', 'citadel', 'pak01_dir.vpk')
    try:
        stamp = f'{CACHE_VERSION}:{os.path.getmtime(vpk)}:{os.path.getsize(vpk)}'
    except OSError:
        return None
    key = (stamp, model)
    with _lock:
        if key in _cache:
            return _cache[key]
        path = _cache_file(model)
        geometry = _load(path, stamp)
        if geometry is False:
            s2v = _addon().tools_module('pipeline').find_s2v(cache=_addon().user_dir('s2v'), download=False)
            if s2v is None:
                return None
            geometry = _export(s2v, vpk, model)
            try:
                _save(path, stamp, geometry)
            except OSError as error:
                gamelaunch.log(f'model geometry {model}: not cached ({error})')
        _cache[key] = geometry
        return geometry
