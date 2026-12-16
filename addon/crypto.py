"""Cryptomatte passes for the Deadlock (game) engine.

The game has no object IDs, so the IDs come from Blender: the scene's own objects (posed rigs, Mesh in Game objects,
an imported map, and game-model props as their model's own triangles, modelgeo.py) drawn at the render camera into an ID buffer, supersampled for coverage. A sample keeps its ID only
where Blender's depth agrees with the game depth of that pixel; anything else the game drew is GAME_CHARACTERS where
the game's own skinned objects (heroes, NPCs, animals) are in front, else GAME_WORLD. The passes
and the metadata follow Blender's own Cryptomatte (CryptoObject00.., MurmurHash3_32, uint32_to_float32).
"""

import json
import math
import struct
import threading

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

KINDS = ('Object', 'Material', 'Asset')
GAME_WORLD = 'Deadlock world'
GAME_CHARACTERS = 'Deadlock characters'
NO_MATERIAL = 'default_surface'  # Cycles' name for faces without a material
# Agreement between Blender's depth and the game's: the game may draw a lower LOD than the rig's mesh.
DEPTH_RELATIVE = 0.03
DEPTH_ABSOLUTE = 0.05
MAX_SAMPLES_SIDE = 3
MAX_BUFFER_PIXELS = 40_000_000


def murmur3_32(data, seed=0):
    c1, c2 = 0xcc9e2d51, 0x1b873593
    h = seed
    n = len(data) // 4
    for (k,) in struct.iter_unpack('<I', data[:n * 4]):
        k = (k * c1) & 0xffffffff
        k = ((k << 15) | (k >> 17)) & 0xffffffff
        k = (k * c2) & 0xffffffff
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xffffffff
        h = (h * 5 + 0xe6546b64) & 0xffffffff
    tail = data[n * 4:]
    k = 0
    for i, byte in enumerate(tail):
        k |= byte << (8 * i)
    if tail:
        k = (k * c1) & 0xffffffff
        k = ((k << 15) | (k >> 17)) & 0xffffffff
        h ^= (k * c2) & 0xffffffff
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85ebca6b) & 0xffffffff
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & 0xffffffff
    return h ^ (h >> 16)


def name_hash(name):
    """The uint32 Cryptomatte ID of a name, with the exponent bits moved off 0 and 255 so the float is finite and
    normal (the uint32_to_float32 conversion)."""
    h = murmur3_32(name.encode('utf-8'))
    exponent = (h >> 23) & 0xff
    if exponent in (0, 255):
        h ^= 1 << 23
    return h


def as_float(h):
    return struct.unpack('<f', struct.pack('<I', h))[0]


def pass_count(view_layer):
    """RGBA passes per kind: two ranks each."""
    return (view_layer.pass_cryptomatte_depth + 1) // 2


def wanted_kinds(view_layer):
    return [kind for kind in KINDS if getattr(view_layer, f'use_pass_cryptomatte_{kind.lower()}')]


def metadata(view_layer, kind, names):
    """Render result stamp fields of one kind, keyed like Blender's (cryptomatte/<7 hex of the layer hash>/...)."""
    layer = f'{view_layer.name}.Crypto{kind}'
    key = f'cryptomatte/{murmur3_32(layer.encode("utf-8")):08x}'[:len('cryptomatte/') + 7]
    manifest = json.dumps({name: f'{name_hash(name):08x}' for name in sorted(names)}, separators=(',', ':'))
    return {f'{key}/name': layer, f'{key}/hash': 'MurmurHash3_32', f'{key}/conversion': 'uint32_to_float32',
            f'{key}/manifest': manifest}


_shader = None


def _id_shader():
    global _shader
    if _shader is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'mvp')
        info.push_constant('MAT4', 'modelview')
        info.push_constant('VEC4', 'ids')
        info.vertex_in(0, 'VEC3', 'pos')
        iface = gpu.types.GPUStageInterfaceInfo('dlr_crypto_iface')
        iface.smooth('FLOAT', 'view_depth')
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'out_id')
        info.vertex_source('void main() { view_depth = -(modelview * vec4(pos, 1.0)).z; '
                           'gl_Position = mvp * vec4(pos, 1.0); }')
        info.fragment_source('void main() { out_id = vec4(ids.xyz, view_depth); }')
        _shader = gpu.shader.create_from_info(info)
    return _shader


def _top_parent(obj):
    while obj.parent is not None:
        obj = obj.parent
    return obj


def _mesh_triangles(obj):
    """(positions (V, 3), [(triangles (T, 3), material slot index)]) of an evaluated object, None without faces."""
    owner = None
    if obj.type == 'MESH':
        mesh = obj.data
    else:
        try:
            mesh = obj.to_mesh()
        except RuntimeError:
            return None
        if mesh is None:
            return None
        owner = obj
    try:
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        if not count:
            return None
        # Attribute arrays: loop_triangles.foreach_get goes item by item (~5 s of a Midtown F12, 2.5x this way)
        pos = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.attributes['position'].data.foreach_get('vector', pos)
        face_mats = np.zeros(len(mesh.polygons), np.int32)
        attr = mesh.attributes.get('material_index')
        if attr is not None and attr.domain == 'FACE' and attr.data_type == 'INT':
            attr.data.foreach_get('value', face_mats)
        if count == len(mesh.polygons):
            # only triangles (game models): a face's one triangle is its corners in order
            tris = np.empty(len(mesh.loops), np.int32)
            mesh.attributes['.corner_vert'].data.foreach_get('value', tris)
            mats = face_mats
        else:
            tris = np.empty(count * 3, np.int32)
            mesh.loop_triangles.foreach_get('vertices', tris)
            faces = np.empty(count, np.int32)
            mesh.loop_triangle_polygons.foreach_get('value', faces)
            mats = face_mats[faces]
        tris = tris.reshape(-1, 3)
        return pos.reshape(-1, 3), [(tris[mats == index], int(index)) for index in np.unique(mats)]
    finally:
        if owner is not None:
            owner.to_mesh_clear()


def _game_model_matrix(matrix_world):
    """An object's matrix as the game places its model: one uniform scale, the mean of the axes'."""
    loc, rot, scale = matrix_world.decompose()
    mean = (scale.x + scale.y + scale.z) / 3
    return Matrix.LocRotScale(loc, rot, Vector((mean, mean, mean)))


def gather(depsgraph, props=None, model_geometry=None):
    """The scene's geometry to draw: {mesh key: positions}, [(mesh key, matrix, [(triangles, object, material,
    asset)])] and {kind: names}. props: {object name: game model} of the game-model props the game draws (their
    model's triangles from model_geometry(model) stand in for the object). Reads the depsgraph only, so it runs on
    the render thread."""
    meshes, draws = {}, []
    names = {kind: set() for kind in KINDS}
    props = props or {}
    for obj_name, model in props.items():
        obj = depsgraph.objects.get(obj_name)
        key = ('dlr_game_model', model)
        if obj is None or model_geometry is None:
            continue
        if key not in meshes:
            meshes[key] = model_geometry(model)
        if meshes[key] is None:
            continue
        asset = _top_parent(obj.original).name
        parts = []
        for tris, material in meshes[key][1]:
            material = material or NO_MATERIAL
            parts.append((tris, obj_name, material, asset))
            names['Material'].add(material)
        names['Object'].add(obj_name)
        names['Asset'].add(asset)
        draws.append((key, _game_model_matrix(obj.matrix_world), parts))
    for inst in depsgraph.object_instances:
        obj = inst.object
        if not inst.is_instance and obj.original.name in props:
            continue
        if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META', 'CURVES'}:
            continue
        key = (obj.original.name, obj.data.original.name if obj.data else '')
        if key not in meshes:
            meshes[key] = _mesh_triangles(obj)
        if meshes[key] is None:
            continue
        original = obj.original
        parent = inst.parent.original if inst.is_instance and inst.parent else original
        asset = _top_parent(parent).name
        slots = obj.material_slots
        parts = []
        for tris, index in meshes[key][1]:
            material = slots[index].material if index < len(slots) else None
            material_name = material.original.name if material else NO_MATERIAL
            parts.append((tris, original.name, material_name, asset))
            names['Material'].add(material_name)
        names['Object'].add(original.name)
        names['Asset'].add(asset)
        draws.append((key, inst.matrix_world.copy(), parts))
    return {key: value[0] for key, value in meshes.items() if value is not None}, draws, names


def draw_ids(meshes, draws, view_matrix, proj, w, h):
    """(h, w, 4) float32: object/material/asset IDs as floats and the view-axis depth (inf where empty), rows
    bottom-up. Needs a GPU context."""
    shader = _id_shader()
    offscreen = gpu.types.GPUOffScreen(w, h, format='RGBA32F')
    try:
        with offscreen.bind():
            framebuffer = gpu.state.active_framebuffer_get()
            framebuffer.clear(color=(0.0, 0.0, 0.0, math.inf), depth=1.0)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            gpu.state.face_culling_set('NONE')
            gpu.state.blend_set('NONE')
            shader.bind()
            batches = {}
            for key, matrix, parts in draws:
                modelview = view_matrix @ matrix
                shader.uniform_float('mvp', proj @ modelview)
                shader.uniform_float('modelview', modelview)
                for i, (tris, object_name, material_name, asset) in enumerate(parts):
                    batch = batches.get((key, i))
                    if batch is None:
                        batch = batches[key, i] = batch_for_shader(shader, 'TRIS', {'pos': meshes[key]},
                                                                   indices=tris)
                    shader.uniform_float('ids', (as_float(name_hash(object_name)),
                                                 as_float(name_hash(material_name)), as_float(name_hash(asset)), 0.0))
                    batch.draw(shader)
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set('NONE')
            buf = framebuffer.read_color(0, 0, w, h, 4, 0, 'FLOAT')
            buf.dimensions = w * h * 4
            return np.array(buf, np.float32).reshape(h, w, 4)
    finally:
        offscreen.free()


def on_main_thread(fn, timeout=120.0):
    """fn() where there is a GPU context: here on the main thread (UI, or the engine's own context in the
    background), else through a timer while the render thread waits."""
    if threading.current_thread() is threading.main_thread():
        return fn()
    done = threading.Event()
    out = {}

    def run():
        try:
            out['value'] = fn()
        except Exception as error:
            out['error'] = error
        done.set()

    bpy.app.timers.register(run, first_interval=0.0)
    if not done.wait(timeout):
        raise TimeoutError('the Cryptomatte ID render never ran on the main thread')
    if 'error' in out:
        raise out['error']
    return out['value']


def resolve(ids, blender_z, game_z, side, characters=None, stats=None):
    """Per sample IDs after the depth test: a Blender ID where its depth agrees with the game depth of the pixel or
    one of its 8 neighbours (anti-aliased edges), GAME_WORLD where the game drew something else (GAME_CHARACTERS on
    the pixels of the characters mask), 0 for the sky. stats: a dict filled with match_stats."""
    h, w = game_z.shape
    samples = blender_z.reshape(h, side, w, side)
    with np.errstate(invalid='ignore'):
        # sky (inf) gives nan bounds: nothing agrees with it
        tolerance = game_z * DEPTH_RELATIVE + DEPTH_ABSOLUTE
        agree = samples >= (game_z - tolerance)[:, None, :, None]
        agree &= samples <= (game_z + tolerance)[:, None, :, None]
        # Most samples agree with their own pixel; only the finite rest try the neighbours.
        rest = np.flatnonzero(~agree & np.isfinite(samples))
        pad = np.pad(game_z, 1, mode='edge')
        if rest.size * 4 > samples.size:
            # Gathering per sample costs ~3x a full broadcast pass (an imported map that isn't the game's)
            within = np.empty(samples.shape, bool)
            below = np.empty(samples.shape, bool)
            for dy in range(3):
                for dx in range(3):
                    near = pad[dy:dy + h, dx:dx + w]
                    reach = near * DEPTH_RELATIVE + DEPTH_ABSOLUTE
                    np.greater_equal(samples, (near - reach)[:, None, :, None], out=within)
                    np.less_equal(samples, (near + reach)[:, None, :, None], out=below)
                    within &= below
                    agree |= within
        elif rest.size:
            y, _, x, _ = np.unravel_index(rest, samples.shape)
            z = samples.reshape(-1)[rest]
            hit = np.zeros(rest.size, bool)
            for dy in range(3):
                for dx in range(3):
                    near = pad[y + dy, x + dx]
                    reach = near * DEPTH_RELATIVE + DEPTH_ABSOLUTE
                    hit |= (z >= near - reach) & (z <= near + reach)
            agree.reshape(-1)[rest] = hit
    world = np.uint32(name_hash(GAME_WORLD))
    fallback = np.where(np.isfinite(game_z), world, np.uint32(0))
    if characters is not None:
        fallback = np.where(characters, np.uint32(name_hash(GAME_CHARACTERS)), fallback)
    fallback = fallback[:, None, :, None, None]
    out = np.where(agree[..., None], ids.reshape(h, side, w, side, -1), fallback)
    if stats is not None:
        stats.update(match_stats(ids[..., 0].reshape(h, side, w, side), samples, game_z, agree))
    return out.astype(np.uint32, copy=False).reshape(ids.shape)


def match_stats(object_ids, samples, game_z, agree, examples=4):
    """How well Blender's objects met the game depth, for the log: a render where almost nothing matches looks fine
    otherwise (every ID just falls back to the game's). objects: {object hash: (samples drawn, matched)}; ratio: the
    median Blender / game depth of the unmatched samples (a constant one is a scale mismatch: render scale,
    upscaling, the near plane); misses: a few (x, y, Blender z, game z) of them, y bottom-up."""
    h, w = game_z.shape
    drawn = np.isfinite(samples)
    hit = drawn & agree
    found, counts = np.unique(object_ids[drawn], return_counts=True)
    matched = dict(zip(*(a.tolist() for a in np.unique(object_ids[hit], return_counts=True))))
    stats = {'drawn': int(drawn.sum()), 'matched': int(hit.sum()), 'ratio': None, 'misses': [],
             'objects': {int(i): (int(n), int(matched.get(int(i), 0))) for i, n in zip(found, counts)},
             'game_finite': int(np.isfinite(game_z).sum()), 'pixels': h * w, 'size': (w, h)}
    miss = np.flatnonzero(drawn & ~agree)
    if miss.size:
        y, _, x, _ = np.unravel_index(miss, samples.shape)
        blender = samples.reshape(-1)[miss]
        game = game_z[y, x]
        usable = np.isfinite(game) & (game > 0)
        if usable.any():
            stats['ratio'] = float(np.median(blender[usable] / game[usable]))
        for k in np.linspace(0, miss.size - 1, min(examples, miss.size)).astype(int):
            stats['misses'].append((int(x[k]), int(y[k]), float(blender[k]), float(game[k])))
    return stats


def ranked(sample_ids, height, width, side, levels, rows=64):
    """Cryptomatte ranks of one kind: (H, W, levels, 2) float32 (ID as float, coverage), most coverage first."""
    n = side * side
    out = np.zeros((height, width, levels, 2), np.float32)
    grid = sample_ids.reshape(height, side, width, side).transpose(0, 2, 1, 3).reshape(height, width, n)
    index = np.arange(n, dtype=np.int32)
    for y0 in range(0, height, rows):
        block = np.sort(grid[y0:y0 + rows], axis=-1)
        first = np.ones(block.shape, bool)
        first[..., 1:] = block[..., 1:] != block[..., :-1]
        # run length of each sorted run, at its first sample: the next run's start minus this one's
        starts = np.where(first, index, n)
        following = np.full(block.shape, n, np.int32)
        following[..., :-1] = np.minimum.accumulate(starts[..., :0:-1], axis=-1)[..., ::-1]
        counts = np.where(first & (block != 0), following - index, 0)
        order = np.argsort(-counts, axis=-1, kind='stable')[..., :levels]
        top_ids = np.take_along_axis(block, order, -1)
        top_counts = np.take_along_axis(counts, order, -1)
        top_ids = np.where(top_counts > 0, top_ids, 0).astype(np.uint32)
        keep = min(levels, n)
        out[y0:y0 + rows, :, :keep, 0] = top_ids[..., :keep].view(np.float32)
        out[y0:y0 + rows, :, :keep, 1] = top_counts[..., :keep] / np.float32(n)
    return out


def samples_side(width, height):
    side = MAX_SAMPLES_SIDE
    while side > 1 and width * height * side * side > MAX_BUFFER_PIXELS:
        side -= 1
    return side


def passes(depsgraph, view_matrix, proj, game_z, kinds, levels, characters=None, props=None, model_geometry=None,
           stats=None):
    """{f'Crypto{kind}{i:02d}': (H, W, 4) float32} and {kind: names} for the wanted kinds; game_z is the game's
    view-axis depth in metres at the render size, rows bottom-up, inf for the sky; characters (bool, same shape or
    None) marks where the game drew its own skinned objects in front; props and model_geometry as gather's.
    stats: a dict filled with match_stats, the samples per side and the object names by hash."""
    height, width = game_z.shape
    side = samples_side(width, height)
    meshes, draws, names = gather(depsgraph, props, model_geometry)
    data = on_main_thread(lambda: draw_ids(meshes, draws, view_matrix, proj, width * side, height * side))
    ids = np.ascontiguousarray(data[..., :3]).view(np.uint32)
    blender_z = data[..., 3]
    sample_ids = resolve(ids, blender_z, game_z, side, characters, stats)
    if stats is not None:
        stats['side'] = side
        stats['draws'] = len(draws)
        stats['names'] = {name_hash(name): name for name in names['Object']}
    out = {}
    for k, kind in enumerate(KINDS):
        if kind not in kinds:
            continue
        names[kind].add(GAME_WORLD)
        if characters is not None and characters.any():
            names[kind].add(GAME_CHARACTERS)
        ranks = ranked(sample_ids[..., k], height, width, side, levels)
        for i in range((levels + 1) // 2):
            rgba = np.zeros((height, width, 4), np.float32)
            pair = ranks[:, :, 2 * i:2 * i + 2].reshape(height, width, -1)
            rgba[..., :pair.shape[-1]] = pair
            out[f'Crypto{kind}{i:02d}'] = rgba
    return out, names
