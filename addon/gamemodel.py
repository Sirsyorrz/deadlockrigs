"""Blender meshes as game models: write a vmdl_c (with its vmat_c and vtex_c) into the session overlay, which the
game loads when a prop names it. No compiler: the files are the game's own (a static prop's model, a pbr material)
with the mesh, material and texture swapped in. The game reads a loose model first written after it started, so a
mesh is in game seconds after it is exported, without a map reload."""

import copy
import hashlib
import os
import re
import struct
from dataclasses import dataclass

import numpy as np

from . import gamelaunch, nodecolor, s2res

UNIT = 0.0254
FOLDER = 'models/dlrigs/custom'
# A static prop and a pbr material without masks or translucency: the shapes our files copy.
MODEL_TEMPLATE = 'models/props/barrel_03.vmdl_c'
MATERIAL_TEMPLATE = 'models/props_city/materials/bench01a.vmat_c'
VERTEX_SIZE = 20  # position f32 x3, uv f16 x2, packed normal
VERTEX_FIELDS = {('POSITION', 0): 0, ('TEXCOORD', 0): 12, ('NORMAL', 0): 16}
# skinned: then 4 bone indices (R8G8B8A8_UINT) and 4 weights summing to 255 (R8G8B8A8_UNORM), as the zip-line
# tower's model has them
SKIN_FIELDS = (('BLENDINDICES', 'BlendIndices', 30, 20), ('blendweight', '', 28, 24))
# more bones than a byte indexes: 4 x R16_UINT indices, as the hero models with many cloth bones have them (wraith)
WIDE_SKIN_FIELDS = (('BLENDINDICES', 'BlendIndices', 14, 20), ('blendweight', '', 28, 28))
# a game material with F_VERTEX_COLOR reads COLOR (black without it): rig meshes drawn with the hero's own vmats
# carry their vertex colours after the normal, R8G8B8A8_UNORM as the hero models have them
COLOR_FIELD = ('COLOR', 'Color', 28)
COLOR_SIZE = 4
OBJECT_BONE = 'dlr_object'  # carries the vertices no bone deforms: they follow the armature object
MAX_SKIN_BONES = 255  # with 8-bit indices
SKIN_FORMAT = 4  # in the path's hash: bump when the skinned file changes for the same mesh
# game model space from Blender's armature space: x forward (Blender +y), units
TURN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
MAX_TEXTURE = 2048
LIVE_BOUNDS_MIN = 100.0  # game units (2.5 m)

_templates = {}


class NoFaces(ValueError):
    pass


def overlay_root(game):
    return os.path.join(game, *gamelaunch.OVERLAY.split('/'))


def _template(game, path):
    vpk = os.path.join(game, 'citadel', 'pak01_dir.vpk')
    key = (vpk, os.path.getmtime(vpk), path)
    if key not in _templates:
        raw = gamelaunch.vpk_read(vpk, path)
        if raw is None:
            raise FileNotFoundError(f'{path} is not in the game files any more')
        _templates[key] = raw
    return s2res.read_resource(_templates[key])


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _octahedral_bits(n):
    p = n / np.maximum(np.abs(n).sum(axis=1, keepdims=True), 1e-12)
    x, y, z = p[:, 0].copy(), p[:, 1].copy(), p[:, 2]
    neg = z < 0
    fx = (1 - np.abs(y)) * np.where(x >= 0, 1.0, -1.0)
    fy = (1 - np.abs(x)) * np.where(y >= 0, 1.0, -1.0)
    x, y = np.where(neg, fx, x), np.where(neg, fy, y)
    xb = np.clip(np.round((x * 0.5 + 0.5) * 1023), 0, 1023).astype(np.uint32)
    yb = np.clip(np.round((y * 0.5 + 0.5) * 1023), 0, 1023).astype(np.uint32)
    return xb, yb


def _unoctahedral(xb, yb):
    """The normal the game decodes from the bits (DecompressNormalTangent2)."""
    x, y = xb / 1023.0 * 2 - 1, yb / 1023.0 * 2 - 1
    z = 1 - np.abs(x) - np.abs(y)
    fold = np.clip(-z, 0, 1)
    x = x + np.where(x >= 0, -fold, fold)
    y = y + np.where(y >= 0, -fold, fold)
    n = np.stack([x, y, z], axis=1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def pack_frames(n, t, w):
    """CompressedTangentFrame: octahedral normal in 10+10 bits, then the tangent as an 11-bit turn about the normal
    from a reference the game derives from the normal alone, then the bitangent sign (bitangent = w cross(n, t))."""
    xb, yb = _octahedral_bits(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))
    m = _unoctahedral(xb, yb)
    s = np.where(m[:, 2] >= 0, 1.0, -1.0)
    rcp = 1 / (s + m[:, 2])
    ref = np.stack([1 - s * m[:, 0] ** 2 * rcp, -s * m[:, 0] * m[:, 1] * rcp, -s * m[:, 0]], axis=1)
    angle = np.arctan2(np.einsum('ij,ij->i', t, np.cross(m, ref)), np.einsum('ij,ij->i', t, ref))
    tb = np.round(np.mod(angle, 2 * np.pi) / (2 * np.pi) * 2047).astype(np.uint32) % 2047
    return (yb << 22) | (xb << 12) | (tb << 1) | (w > 0).astype(np.uint32)


def _two_sided(obj, nslots):
    """Per material slot: drawn from both sides, as Blender does unless the material culls back faces."""
    slots = obj.material_slots
    return np.array([not (i < len(slots) and slots[i].material and slots[i].material.use_backface_culling)
                     for i in range(nslots)], bool)


def _has_ngons(mesh):
    totals = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('loop_total', totals)
    return bool(np.any(totals > 4))


def _ngon_tangents(mesh, uvmap):
    """Per loop of the mesh: tangents and bitangents from a copy with its ngons cut into triangles (Blender only
    computes them for tris and quads). The cut depends on the shape, so the copy's loops are mapped back to the
    mesh's own, which stay the same as it moves (live_vertices)."""
    import bmesh
    import bpy
    nl = len(mesh.loops)
    starts = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    bm = bmesh.new()
    out = None
    try:
        bm.from_mesh(mesh)
        layer = bm.loops.layers.int.new('dlr_loop')
        for face, start in zip(bm.faces, starts):
            for k, loop in enumerate(face.loops):
                loop[layer] = start + k
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        out = bpy.data.meshes.new('dlr_triangulated')
        bm.to_mesh(out)
        n = len(out.loops)
        source = np.empty(n, np.int32)
        out.attributes['dlr_loop'].data.foreach_get('value', source)
        out.calc_tangents(uvmap=uvmap)
        t, b = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
        out.loops.foreach_get('tangent', t)
        out.loops.foreach_get('bitangent', b)
    finally:
        bm.free()
        if out is not None:
            bpy.data.meshes.remove(out)
    tangents, bitangents = np.zeros((nl, 3), np.float32), np.zeros((nl, 3), np.float32)
    tangents[source], bitangents[source] = t.reshape(-1, 3), b.reshape(-1, 3)
    return tangents, bitangents


@dataclass
class Skin:
    """A mesh deformed by a Deadlock rig (an Armature modifier): sent in the rig's rest shape with bone weights,
    the game skins it to the bones the rig poses. space: object to armature space; deform: bone -> pose @ rest^-1
    (armature space), what Blender deformed the evaluated mesh with; rest: bone -> rest matrix (armature space);
    scale: the armature's largest world scale."""
    arm_name: str
    space: np.ndarray
    deform: dict
    rest: dict
    scale: float = 1.0


def skin_modifier(obj, render=False):
    """The enabled Armature modifier of obj that deforms it by a Deadlock rig, or None."""
    for mod in getattr(obj, 'modifiers', ()):
        if (mod.type == 'ARMATURE' and mod.object is not None and mod.object.get('dlrig') and mod.use_vertex_groups
                and (mod.show_render if render else mod.show_viewport)):
            return mod
    return None


def _np(m):
    return np.array([list(row) for row in m], np.float64)


def skin_of(obj, depsgraph):
    """The Skin of an object, or None when no Deadlock rig deforms it."""
    mod = skin_modifier(obj, depsgraph.mode == 'RENDER')
    if mod is None:
        return None
    arm = mod.object
    arm_eval = arm.evaluated_get(depsgraph)
    rest_pose = arm.data.pose_position == 'REST'
    names = {g.name for g in obj.vertex_groups}
    bones = arm.data.bones
    n = len(bones)
    # foreach_get gives each matrix column by column
    rests = np.empty(n * 16, np.float32)
    bones.foreach_get('matrix_local', rests)
    rests = rests.reshape(n, 4, 4).transpose(0, 2, 1).astype(np.float64)
    deforms = np.tile(np.eye(4), (n, 1, 1))
    if not rest_pose:
        poses = np.empty(n * 16, np.float32)
        arm_eval.pose.bones.foreach_get('matrix', poses)
        deforms = poses.reshape(n, 4, 4).transpose(0, 2, 1).astype(np.float64) @ np.linalg.inv(rests)
    deform, rest = {}, {}
    for i, bone in enumerate(bones):
        if bone.use_deform and bone.name in names:
            rest[bone.name] = rests[i]
            deform[bone.name] = deforms[i]
    space = np.linalg.inv(_np(arm_eval.matrix_world)) @ _np(obj.evaluated_get(depsgraph).matrix_world)
    return Skin(arm.name, space, deform, rest, max(abs(s) for s in arm_eval.matrix_world.to_scale()))


@dataclass
class Weights:
    """A skinned mesh's deform weights as read from its vertex groups: the bones (names), one entry per vertex and
    bone it is weighted to (vertex, bone, weight), and per vertex the 4 strongest bones and their weights
    normalised (-1 and 0 where none). Reading them is the slow part of loop_arrays; live_vertices reuses them."""
    order: list
    vert: np.ndarray
    bone: np.ndarray
    weight: np.ndarray
    top_bones: np.ndarray
    top_weights: np.ndarray


def read_weights(mesh, obj, skin):
    order = list(skin.deform)
    index = {name: i for i, name in enumerate(order)}
    bone_of_group = np.array([index.get(g.name, -1) for g in obj.vertex_groups] + [-1], np.int32)
    entries = [(v.index, g.group, g.weight) for v in mesh.vertices for g in v.groups]
    flat = np.array(entries, np.float64).reshape(-1, 3)
    vert = flat[:, 0].astype(np.int64)
    bone = bone_of_group[np.minimum(flat[:, 1].astype(np.int64), len(bone_of_group) - 1)]
    weight = flat[:, 2]
    keep = (bone >= 0) & (weight > 0)
    vert, bone, weight = vert[keep], bone[keep], weight[keep]
    nv = len(mesh.vertices)
    top_bones = np.full((nv, 4), -1, np.int32)
    top_weights = np.zeros((nv, 4), np.float64)
    # strongest first, ties to the higher bone index
    by = np.lexsort((-bone, -weight, vert))
    v, b, w = vert[by], bone[by], weight[by]
    rank = np.arange(len(v)) - np.searchsorted(v, v)
    top = rank < 4
    top_bones[v[top], rank[top]] = b[top]
    top_weights[v[top], rank[top]] = w[top]
    top_weights /= np.maximum(top_weights.sum(1, keepdims=True), 1e-30)
    return Weights(order, vert, bone, weight, top_bones, top_weights)


def _skin_weights(mesh, obj, skin, read=None):
    """Per vertex: the 4 strongest deform bones (as names), their weights normalised (0 where none), and the
    matrix Blender deformed it with (the weighted mean of the bones' deforms, as the Armature modifier blends).
    read: Weights from before (the same vertex groups), else they are read now."""
    nv = len(mesh.vertices)
    read = read or read_weights(mesh, obj, skin)
    return read.order, read.top_bones, read.top_weights, _blend(read, skin, nv)


def _blend(read, skin, nv, verts=None):
    """Per vertex (of verts, all without) the deform matrix Blender blended from its bones."""
    vert, bone, weight = read.vert, read.bone, read.weight
    if verts is not None:
        local = np.full(nv, -1, np.int64)
        local[verts] = np.arange(len(verts))
        keep = local[vert] >= 0
        vert, bone, weight, nv = local[vert[keep]], bone[keep], weight[keep], len(verts)
    blend = np.tile(np.eye(4), (nv, 1, 1))
    if len(vert):
        deforms = np.stack([skin.deform[n] for n in read.order])[:, :3].reshape(len(read.order), 12)
        total = np.bincount(vert, weight, nv)
        has = total > 0
        weighted = deforms[bone] * weight[:, None]
        mixed = np.stack([np.bincount(vert, weighted[:, k], nv) for k in range(12)], axis=1)
        blend[has, :3] = (mixed[has] / total[has, None]).reshape(-1, 3, 4)
    return blend


# below this a vertex's blended deform has (nearly) no volume: a bone scaled to 0 holds it, so the pose can't be undone
COLLAPSED_DET = 1e-9
# below this (a bone at a hundredth of its size: replay bakes fold absent heroes to 1e-4) positions still undo, but
# Blender's normals and tangents of geometry that small are noise
FOLDED_DET = 1e-6


def _folded(blend):
    return ~(np.abs(np.linalg.det(blend[:, :3, :3])) > FOLDED_DET)


def _unfold_frames(obj, folded, blend, vert_of_loop, normals, tangents, bitangents):
    """The normals and tangents (None to leave out) of the corners on folded vertices (a mask) taken from the undeformed mesh,
    and the blend that goes with them: (blend, normals, tangents, bitangents)."""
    if not folded.any() or len(obj.data.loops) != len(vert_of_loop) or len(obj.data.vertices) != len(blend):
        return blend, normals, tangents, bitangents
    mesh = obj.data.copy()
    try:
        ngons = tangents is not None and mesh.uv_layers.active is not None and _has_ngons(mesh)
        *_, base_n, _uv, base_t, base_b = _corner_arrays(mesh, tangents is not None and not ngons)
        if ngons:
            base_t, base_b = _ngon_tangents(mesh, mesh.uv_layers.active.name)
    finally:
        import bpy
        bpy.data.meshes.remove(mesh)
    at = folded[vert_of_loop]
    blend, normals = blend.copy(), normals.copy()
    blend[folded] = np.eye(4)
    normals[at] = base_n[at]
    if tangents is not None:
        tangents, bitangents = tangents.copy(), bitangents.copy()
        tangents[at], bitangents[at] = base_t[at], base_b[at]
    return blend, normals, tangents, bitangents


def _unblend(blend, co, obj, verts=None):
    """(blend^-1, blend, co) with the vertices a collapsed blend holds (GEEBUZ 2026-12-11, a modded Abrams: one
    such vertex made the whole mesh fail with "Singular matrix") given an identity blend and their undeformed
    position from the mesh data, when its vertices still match the evaluated ones. verts: co's vertex indices."""
    collapsed = ~(np.abs(np.linalg.det(blend[:, :3, :3])) > COLLAPSED_DET)
    if not collapsed.any():
        return np.linalg.inv(blend), blend, co
    blend = blend.copy()
    blend[collapsed] = np.eye(4)
    base = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', base)
    base = base.reshape(-1, 3)
    if verts is not None and len(base) > int(verts.max(initial=-1)):
        base = base[verts]
    if len(base) == len(co):
        co = co.copy()
        co[collapsed] = base[collapsed]
    return np.linalg.inv(blend), blend, co


KEY_REGION_EPSILON = 1e-5


@dataclass
class Region:
    """The part of a skinned mesh its shape keys move: the vertices of every face with a vertex some key moves (so
    their normals too), and the model's vertex rows on them. Unedited, only these rows change (live_vertices)."""
    verts: np.ndarray
    rows: np.ndarray
    row_verts: np.ndarray  # per row, its vertex as an index into verts
    vert_count: int
    loop_count: int


def key_region(obj, vert_of_loop, row_loops):
    """The Region of a mesh whose only modifier is the rig's Armature (else None: other modifiers may move or
    rebuild anything), or None without shape keys."""
    key = getattr(obj.data, 'shape_keys', None)
    if key is None or not key.use_relative or any(
            (m.show_viewport or m.show_render) and m.type != 'ARMATURE' for m in obj.modifiers):
        return None
    mesh = obj.data
    nv = len(mesh.vertices)
    if len(vert_of_loop) != len(mesh.loops):
        return None
    basis = np.empty(nv * 3, np.float32)
    key.reference_key.data.foreach_get('co', basis)
    moved = np.zeros(nv, bool)
    co = np.empty(nv * 3, np.float32)
    for block in key.key_blocks:
        block.data.foreach_get('co', co)
        # imported keys carry float noise over the whole mesh; 0.01 mm is far below what the game shows
        moved |= np.any(np.abs(co - basis).reshape(-1, 3) > KEY_REGION_EPSILON, axis=1)
    totals = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('loop_total', totals)
    face_of_loop = np.repeat(np.arange(len(totals)), totals)
    face_moved = np.bincount(face_of_loop, moved[vert_of_loop], len(totals)) > 0
    near = np.zeros(nv, bool)
    near[vert_of_loop[face_moved[face_of_loop]]] = True
    verts = np.flatnonzero(near)
    local = np.full(nv, -1, np.int64)
    local[verts] = np.arange(len(verts))
    row_local = local[vert_of_loop[row_loops]]
    rows = np.flatnonzero(row_local >= 0)
    return Region(verts, rows, row_local[rows], nv, len(vert_of_loop))


def _corner_arrays(mesh, with_tangents=True):
    mesh.calc_loop_triangles()
    tris = mesh.loop_triangles
    nt = len(tris)
    loops = np.empty(nt * 3, np.int32)
    tris.foreach_get('loops', loops)
    # through the attributes: loop_triangles' material_index and loops' indices are ~50x slower
    face_of_tri = np.empty(nt, np.int32)
    mesh.loop_triangle_polygons.foreach_get('value', face_of_tri)
    mat = np.zeros(nt, np.int32)
    face_mat = mesh.attributes.get('material_index')
    if face_mat is not None and face_mat.domain == 'FACE' and nt:
        per_face = np.empty(len(mesh.polygons), np.int32)
        face_mat.data.foreach_get('value', per_face)
        mat = per_face[face_of_tri]
    nl = len(mesh.loops)
    edge_of_loop = np.empty(nl, np.int32)
    mesh.attributes['.corner_edge'].data.foreach_get('value', edge_of_loop)
    is_open = bool(np.any(np.bincount(edge_of_loop, minlength=len(mesh.edges)) == 1))
    vert_of_loop = np.empty(nl, np.int32)
    mesh.attributes['.corner_vert'].data.foreach_get('value', vert_of_loop)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', co)
    normals = np.empty(nl * 3, np.float32)
    mesh.corner_normals.foreach_get('vector', normals)
    uv = np.zeros((nl, 2), np.float32)
    tangents = np.zeros((nl, 3), np.float32)
    bitangents = np.zeros((nl, 3), np.float32)
    layer = mesh.uv_layers.active
    if layer is not None and nt:
        flat = np.empty(nl * 2, np.float32)
        layer.uv.foreach_get('vector', flat)
        uv = flat.reshape(-1, 2)
        if with_tangents:
            mesh.calc_tangents(uvmap=layer.name)
            mesh.loops.foreach_get('tangent', tangents.reshape(-1))
            mesh.loops.foreach_get('bitangent', bitangents.reshape(-1))
            mesh.free_tangents()
    return (loops, mat, is_open, vert_of_loop, co.reshape(-1, 3), normals.reshape(-1, 3), uv, tangents,
            bitangents)


@dataclass
class Loops:
    """An evaluated mesh per Blender face corner (loop), in game model space: position (game units), normal,
    tangent, bitangent, uv (the game's v), the vertex; the triangles (their loops, facing out) and materials; with
    a skin, per vertex bone indices and weights. Triangulation can change as the mesh moves; per loop nothing does."""
    pos: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    bitangents: np.ndarray
    uv: np.ndarray
    verts: np.ndarray
    tris: np.ndarray
    mat: np.ndarray
    is_open: bool
    skin: tuple = None  # (bone names, bones, weights) per vertex
    colors: np.ndarray = None  # the active colour attribute per loop, sRGB bytes
    weights: Weights = None


@dataclass
class Corners:
    """Per triangle corner of the game model (mesh_arrays): position, packed tangent frame, uv, the Blender vertex
    and loop it comes from, +1 or -1 for the back-facing copy of an open mesh; the triangles' materials; with a skin,
    per corner bone indices and weights."""
    pos: np.ndarray
    frames: np.ndarray
    uv: np.ndarray
    verts: np.ndarray
    loops: np.ndarray
    sign: np.ndarray
    mat: np.ndarray
    skin: tuple = None
    colors: np.ndarray = None


def _loop_colors(mesh, vert_of_loop):
    """The active colour attribute per loop as sRGB bytes (what the game's R8G8B8A8_UNORM holds), or None."""
    attr = mesh.color_attributes.get(mesh.color_attributes.active_color_name or '') \
        if mesh.color_attributes.active_color_name else None
    if attr is None:
        return None
    flat = np.empty(len(attr.data) * 4, np.float32)
    attr.data.foreach_get('color_srgb', flat)
    colors = np.clip(np.round(flat.reshape(-1, 4) * 255), 0, 255).astype(np.uint8)
    return colors[vert_of_loop] if attr.domain == 'POINT' else colors


def loop_arrays(obj, depsgraph, scale=(1.0, 1.0, 1.0), skin=None, weights=None, frames=None):
    """An object's evaluated mesh as Loops, in its own space with scale applied, axes turned to the game's
    (x forward). A negative scale mirrors it. Tangents (for normal maps) are Blender's, from the active uv map. With
    a Skin: in the rig's rest shape (the pose Blender deformed it with undone), in armature space, scale unused.
    weights: the skin's Weights read before. frames: (tangents, bitangents) per loop to use as they are rather than
    have Blender compute them (the slow part of a mesh moved by shape keys)."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if skin is not None:
            weights = weights or read_weights(mesh, obj, skin)
            bone_order, vbones, vweights, blend = _skin_weights(mesh, obj, skin, weights)
        ngons = frames is None and mesh.uv_layers.active is not None and _has_ngons(mesh)
        tris, mat, is_open, vert_of_loop, co, normals, uv, tangents, bitangents = _corner_arrays(
            mesh, frames is None and not ngons)
        if ngons and len(mat):
            tangents, bitangents = _ngon_tangents(mesh, mesh.uv_layers.active.name)
        colors = _loop_colors(mesh, vert_of_loop)
    finally:
        evaluated.to_mesh_clear()
    if not len(mat):
        raise NoFaces(f'{obj.name} has no faces')
    if skin is not None:
        # undo the pose per vertex: rest = blend^-1 @ space @ deformed
        folded = _folded(blend)
        inverse, blend, co = _unblend(blend, co, obj)
        undo = inverse @ skin.space
        lin, shift = undo[:, :3, :3], undo[:, :3, 3]
        mirrored = np.linalg.det(skin.space[:3, :3]) < 0
        co = (np.einsum('vij,vj->vi', lin, co) + shift)[vert_of_loop].astype(np.float32)
        blend, normals, tangents, bitangents = _unfold_frames(
            obj, folded, blend, vert_of_loop, normals, tangents if frames is None else None, bitangents)
        # normals go by the inverse transpose: undo^-1 = space^-1 @ blend, no inverse per loop
        redo = (np.linalg.inv(skin.space) @ blend)[:, :3, :3]
        normals = np.einsum('cji,cj->ci', redo[vert_of_loop], normals).astype(np.float32)
        if frames is None:
            loop_lin = (np.linalg.inv(blend) @ skin.space)[vert_of_loop, :3, :3]
            tangents = np.einsum('cij,cj->ci', loop_lin, tangents).astype(np.float32)
            bitangents = np.einsum('cij,cj->ci', loop_lin, bitangents).astype(np.float32)
    else:
        scale = np.array(scale, np.float32)
        scale = np.copysign(np.maximum(np.abs(scale), 1e-6), scale)
        mirrored = np.prod(scale) < 0
        co = co[vert_of_loop] * scale
        normals = normals / scale
        # tangent and bitangent lie along the surface: they scale like positions
        tangents, bitangents = tangents * scale, bitangents * scale
    if mirrored:
        tris = tris.reshape(-1, 3)[:, ::-1].reshape(-1)  # mirrored: keep the faces facing out
    # Blender +y is game +x (GAME_FROM_BLENDER turns 90 degrees about z).
    tangents, bitangents = (tangents @ TURN.T, bitangents @ TURN.T) if frames is None else frames
    return Loops((co @ TURN.T / UNIT).astype(np.float32), normals @ TURN.T, tangents, bitangents,
                 uv * [1, -1] + [0, 1],  # the game's v runs down from the top of the image
                 vert_of_loop, tris, mat, is_open, None if skin is None else (bone_order, vbones, vweights), colors,
                 weights if skin is not None else None)


def _pack(lp, loops, sign):
    """Packed tangent frames of these loops (sign -1: the back-facing copy)."""
    return _pack_frames(lp.normals[loops], lp.tangents[loops], lp.bitangents[loops], sign)


def _pack_frames(normals, tangents, bitangents, sign):
    normals = normals * sign[:, None]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    tangents = tangents - normals * np.einsum('ij,ij->i', tangents, normals)[:, None]
    # The game's bitangent is w cross(n, t); w picks Blender's, so Blender's tangent-space normals carry over.
    w = np.where(np.einsum('ij,ij->i', np.cross(normals, tangents), bitangents) < 0, -1.0, 1.0)
    return pack_frames(normals, tangents, w)


def corner_arrays(obj, depsgraph, scale=(1.0, 1.0, 1.0), skin=None, lp=None):
    """The game model's triangle corners (Corners) of loop_arrays. The game culls back faces: an open mesh (some
    edge with one face) gets each triangle twice, the copy facing the other way, unless its material has Backface
    Culling on."""
    lp = lp or loop_arrays(obj, depsgraph, scale, skin)
    loops, mat = lp.tris, lp.mat
    nt = len(mat)
    if lp.is_open:
        both = np.repeat(_two_sided(obj, int(mat.max()) + 1)[mat], 3)
        flipped = loops.reshape(-1, 3)[:, ::-1].reshape(-1)[both]
        loops = np.concatenate([loops, flipped])
        mat = np.concatenate([mat, mat[both[::3]]])
    sign = np.ones(len(loops), np.float32)
    sign[nt * 3:] = -1
    verts = lp.verts[loops]
    return Corners(lp.pos[loops], _pack(lp, loops, sign), lp.uv[loops], verts, loops, sign, mat,
                   None if lp.skin is None else (lp.skin[0], lp.skin[1][verts], lp.skin[2][verts]),
                   None if lp.colors is None else lp.colors[loops])


def mesh_arrays(obj, depsgraph, scale=(1.0, 1.0, 1.0), skin=None):
    """(positions, packed tangent frames, uvs, triangles, material index per triangle, the corner each vertex is
    made from) of corner_arrays, one vertex per distinct corner; with a Skin also (bone names, per vertex bone
    indices into them, weights). Corners share a vertex when they come from the same Blender vertex with the same
    frame and uv (not by position: lips cut apart sit on each other at rest and must part when the face moves), so
    the vertices stay the same while shape keys or bones move the mesh (live_vertices)."""
    return _dedupe(corner_arrays(obj, depsgraph, scale, skin))


def _dedupe(c):
    rows = [c.verts[:, None].astype(np.float64), c.frames[:, None].astype(np.float64), np.round(c.uv, 5)]
    if c.skin is not None:
        rows += [c.skin[1], np.round(c.skin[2], 4)]
    if c.colors is not None:
        rows.append(c.colors)
    _, first, index = np.unique(np.concatenate(rows, axis=1), axis=0, return_index=True, return_inverse=True)
    out = c.pos[first], c.frames[first], c.uv[first], index.reshape(-1).astype(np.uint32), c.mat, first
    if c.skin is None:
        return out
    return out + ((c.skin[0], c.skin[1][first], c.skin[2][first]),)


def _image_floats(image):
    """An image's stored values as (h, w, 4) float32, top row first."""
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[::-1]


def _tile_floats(image, number):
    """A UDIM tile's stored values like _image_floats (image.pixels only holds the first tile), from its packed data
    or its file; None when it can't be read (missing, or a Blender before 5.3 without imbuf pixel buffers)."""
    import bpy
    import imbuf
    if not hasattr(imbuf, 'load_from_buffer') or not hasattr(imbuf.types.ImBuf, 'with_buffer'):
        return None
    data = next((p.packed_file.data for p in image.packed_files if p.tile_number == number and p.packed_file), None)
    try:
        if data is not None:
            buf = imbuf.load_from_buffer(data)
        else:
            path = bpy.path.abspath(image.filepath_raw or image.filepath, library=image.library)
            u, v = (number - 1001) % 10 + 1, (number - 1001) // 10 + 1
            buf = imbuf.load(path.replace('<UDIM>', str(number)).replace('<UVTILE>', f'u{u}_v{v}'))
    except (OSError, ValueError, RuntimeError, TypeError):
        return None
    try:
        with buf.with_buffer() as view:
            px = np.array(view, copy=True)
    finally:
        buf.free()
    px = px.astype(np.float32) / 255 if px.dtype == np.uint8 else px.astype(np.float32)
    if px.ndim == 2:
        px = px[..., None]
    if px.shape[2] < 3:
        px = np.concatenate([np.repeat(px[..., :1], 3, axis=2), px[..., 1:2]], axis=2)
    if px.shape[2] == 3:
        px = np.concatenate([px, np.ones(px.shape[:2] + (1,), np.float32)], axis=2)
    return px[::-1]


def _load_image(image, tile=None):
    if tile is None:
        return _shrink(_image_floats(image))
    px = _tile_floats(image, tile)
    if px is None and image.tiles and tile == image.tiles[0].number:
        px = _image_floats(image)
    return None if px is None else _shrink(px)


def _shrink(px):
    while max(px.shape[:2]) > MAX_TEXTURE:
        px = s2res._half_size(px)
    return px


def _linked_image(socket):
    """(image, channel) feeding a socket straight from an Image Texture, or through a Separate Color node;
    channel None means the colour (or the alpha for an Alpha output)."""
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node, output = link.from_node, link.from_socket.name
    channel = None
    if node.type == 'SEPARATE_COLOR' and node.inputs[0].is_linked:
        channel = {'Red': 0, 'Green': 1, 'Blue': 2}.get(output)
        output = node.inputs[0].links[0].from_socket.name
        node = node.inputs[0].links[0].from_node
    if node.type != 'TEX_IMAGE' or node.image is None or node.image.size[0] <= 0:
        return None
    if node.inputs['Vector'].is_linked or node.projection != 'FLAT' or node.image.source == 'TILED':
        return None  # other coordinates or UDIM tiles: nodecolor samples it
    if channel is None and output == 'Alpha':
        channel = 3
    return node.image, channel


def _resample(px, shape):
    """Nearest-neighbour resize of an (h, w, ...) array to (h2, w2)."""
    h, w = px.shape[:2]
    rows = (np.arange(shape[0]) * h // shape[0]).clip(0, h - 1)
    cols = (np.arange(shape[1]) * w // shape[1]).clip(0, w - 1)
    return px[rows][:, cols]


def _scalar_map(bsdf, name, mat=None):
    """A Principled input as one value, or as an (h, w) float image when an image (or a node setup mat can
    follow) drives it."""
    socket = bsdf.inputs[name]
    linked = _linked_image(socket)
    if linked is None:
        got = mat.evaluate(socket, 'f') if mat is not None and socket.is_linked else None
        if got is None:
            return float(socket.default_value)
        return got if got.ndim else float(got)
    image, channel = linked
    px = _shrink(_image_floats(image))
    if channel is None:
        return px[..., :3].mean(axis=2)
    return px[..., channel]


def _normal_map(bsdf, mat=None):
    """The tangent-space normals (h, w, 3) of a Normal Map node (Tangent Space, strength applied; a Bump node in
    between is skipped) feeding the Principled Normal from an image or a node setup, or None."""
    node = nodecolor.normal_map_node(bsdf.inputs['Normal'])
    if node is None:
        return None
    linked = _linked_image(node.inputs['Color'])
    if linked is not None and linked[1] is None:
        n = _shrink(_image_floats(linked[0]))[..., :3] * 2 - 1
    else:
        got = mat.evaluate(node.inputs['Color'], 'c') if mat is not None and node.inputs['Color'].is_linked \
            else None
        if got is None or got.ndim != 3:
            return None
        n = got * 2 - 1
    strength = max(float(node.inputs['Strength'].default_value), 0.0)
    n = n * strength + np.array([0, 0, 1 - strength], np.float32)
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)


@dataclass
class Surface:
    """A material as pbr.vfx takes it. Maps are a float or an (h, w) float image; color is sRGB."""
    color: object = (0.8, 0.8, 0.8)  # RGB tuple or (h, w, 3+) image
    roughness: object = 0.5
    metalness: object = 0.0
    alpha: object = 1.0
    blended: bool = False  # Blender's Blended render method: alpha always blends, never cuts
    normal: object = None  # (h, w, 3) tangent-space normals
    emission: tuple = (0.0, 0.0, 0.0)  # linear RGB times strength
    emission_mask: object = None  # (h, w) image: glows in the base colour where set


def _principled(tree):
    """The Principled BSDF the material output shows (through Mix/Add Shader nodes), else the first one."""
    out = tree.get_output_node('EEVEE') or tree.get_output_node('ALL')
    todo = [out.inputs['Surface']] if out is not None else []
    seen = set()
    while todo:
        sock = todo.pop(0)
        if not sock.is_linked:
            continue
        node = sock.links[0].from_node
        if node in seen:
            continue
        seen.add(node)
        if node.type == 'BSDF_PRINCIPLED':
            return node
        todo += [s for s in node.inputs if s.type == 'SHADER' or node.type == 'REROUTE']
    return next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)


def material_reader(obj=None, depsgraph=None, bakes=None):
    """A nodecolor.Material factory for an object's materials: with the object, texels of its evaluated mesh
    (decals, vertex colours, other uv maps); without, uv-only. bakes: matbake.lookup, for setups it can't follow."""
    uv_names = (None, None)
    if obj is not None and getattr(obj.data, 'uv_layers', None) is not None:
        layers = obj.data.uv_layers
        active = layers.active
        render = next((layer for layer in layers if layer.active_render), active)
        uv_names = (active.name if active else None, render.name if render else None)
    texels_cache = {}
    # a mesh the game gets without uvs (a liquid, geometry nodes output) can only take one value per map: its
    # material is baked on a stand-in plane and averaged (matbake.lookup flat)
    flat = (obj is not None and depsgraph is not None
            and not getattr(obj.evaluated_get(depsgraph).data, 'uv_layers', True))

    def reader(material):
        slots = tuple(i for i, slot in enumerate(getattr(obj, 'material_slots', ())) if slot.material == material)

        def texels(shape):
            if obj is None or depsgraph is None:
                return None
            key = (shape, slots)
            if key not in texels_cache:
                texels_cache[key] = nodecolor.Texels(obj, depsgraph, shape, slots or None)
            return texels_cache[key]

        mat = nodecolor.Material(_load_image, MAX_TEXTURE, texels, uv_names)
        mat.bake = (lambda: bakes(obj, material, flat)) if bakes is not None and obj is not None else None
        return mat

    return reader


# The opacity of a fully transmissive surface (glass, water): pbr.vfx has no refraction, so it blends.
GLASS_ALPHA = 0.25


def _direct_principled(tree):
    """The Principled BSDF the material output takes straight (through reroutes), or None."""
    out = tree.get_output_node('EEVEE') or tree.get_output_node('ALL')
    sock = out.inputs['Surface'] if out is not None else None
    while sock is not None and sock.is_linked:
        node = sock.links[0].from_node
        if node.type == 'BSDF_PRINCIPLED':
            return node
        sock = node.inputs[0] if node.type == 'REROUTE' else None
    return None


def _uniform(px):
    return float(px.mean()) if float(np.ptp(px)) < 1e-3 else px


def _baked_surface(maps, material):
    """A Surface from matbake's maps (linear floats, top row first)."""
    color = _linear_to_srgb(np.clip(maps['color'], 0, None))
    emission = maps['emission']
    glow = float(emission.max())
    out = Surface(color=color, roughness=_uniform(np.clip(maps['roughness'][..., 0], 0, 1)),
                  metalness=_uniform(np.clip(maps['metallic'][..., 0], 0, 1)),
                  blended=getattr(material, 'surface_render_method', '') == 'BLENDED')
    transmission = _uniform(np.clip(maps['transmission'][..., 0], 0, 1))
    alpha = (1 - np.clip(maps['transparency'][..., 0], 0, 1)) * (1 - (1 - GLASS_ALPHA) * transmission)
    out.alpha = _uniform(alpha)
    out.blended |= np.max(transmission) > 0.01
    normal = maps['normal'] * 2 - 1
    if np.abs(normal - np.array([0, 0, 1], np.float32)).max() > 0.02:
        out.normal = normal / np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-12)
    if glow > 1e-3:
        # pbr's self-illum glows in the albedo where its mask is set: the glowing parts take the emission colour
        tint = _linear_to_srgb(emission / glow)
        mask = np.clip(tint.max(axis=2), 0, 1)
        out.color = color * (1 - mask[..., None]) + tint * mask[..., None]
        out.emission, out.emission_mask = (glow,) * 3, mask
    return out


def _needs_bake(tree, bsdf, mat, out):
    """After surface() read the material with mat: what the game gets isn't what Blender shows."""
    if bsdf is None or _direct_principled(tree) != bsdf or mat.approximate:
        return True
    if bsdf.inputs['Transmission Weight'].is_linked:
        return True
    return bsdf.inputs['Normal'].is_linked and out.normal is None


def surface(material, reader=None):
    if material is None:
        return Surface()
    tree = material.node_tree if material.use_nodes else None
    bsdf = _principled(tree) if tree else None
    mat = (reader or material_reader())(material) if tree else None
    if mat is not None and mat.bake is not None and bsdf is None:
        maps = mat.bake()
        if maps is not None:
            return _baked_surface(maps, material)
    if bsdf is None:
        color = material.diffuse_color
        return Surface(tuple(_linear_to_srgb(np.array(color[:3]))), float(material.roughness),
                       float(material.metallic), float(color[3]))
    out = Surface(roughness=_scalar_map(bsdf, 'Roughness', mat), metalness=_scalar_map(bsdf, 'Metallic', mat),
                  alpha=_scalar_map(bsdf, 'Alpha', mat), normal=_normal_map(bsdf, mat),
                  blended=getattr(material, 'surface_render_method', '') == 'BLENDED')
    base = bsdf.inputs['Base Color']
    linked = _linked_image(base)
    if linked is not None and linked[1] is None:
        image = linked[0]
        px = _shrink(_image_floats(image))
        if image.is_float:
            px[..., :3] = _linear_to_srgb(px[..., :3])
        out.color = px
    else:
        linear = mat.evaluate(base, 'c') if base.is_linked else None
        if linear is None:
            linear = np.array(base.default_value[:3], np.float32)
        out.color = _linear_to_srgb(linear) if linear.ndim == 3 else tuple(_linear_to_srgb(linear))
    strength = bsdf.inputs['Emission Strength']
    strength = 1.0 if strength.is_linked else float(strength.default_value)
    emission = bsdf.inputs['Emission Color']
    linked = _linked_image(emission)
    if linked is not None and strength > 0:
        px = _shrink(_image_floats(linked[0]))
        mask = px[..., :3].max(axis=2) if linked[1] is None else px[..., linked[1]]
        out.emission, out.emission_mask = (strength,) * 3, mask
    elif emission.is_linked and strength > 0:
        got = mat.evaluate(emission, 'c')
        if got is not None and got.ndim == 3:
            out.emission, out.emission_mask = (strength,) * 3, _linear_to_srgb(got).max(axis=2)
        elif got is not None:
            out.emission = tuple(float(c) * strength for c in got)
    elif not emission.is_linked:
        out.emission = tuple(float(c) * strength for c in emission.default_value[:3])
    if mat.bake is not None and _needs_bake(tree, bsdf, mat, out):
        maps = mat.bake()
        if maps is not None:
            return _baked_surface(maps, material)
    transmission = float(bsdf.inputs['Transmission Weight'].default_value)
    if transmission > 0.01:
        out.alpha = out.alpha * (1 - (1 - GLASS_ALPHA) * transmission)
        out.blended = True
    return out


def _to_bytes(px):
    return np.clip(np.round(np.asarray(px, np.float32) * 255), 0, 255).astype(np.uint8)


def _largest(*maps, default=(4, 4)):
    shapes = [m.shape[:2] for m in maps if isinstance(m, np.ndarray)]
    return max(shapes, key=lambda s: s[0] * s[1], default=default)


def _fill(value, shape):
    return np.full(shape, value, np.float32) if not isinstance(value, np.ndarray) else _resample(value, shape)


def alpha_mode(surf):
    """'' (opaque), 'test' (cut out) or 'blend'. An image alpha that is all but fully on or off cuts."""
    alpha = surf.alpha
    if not isinstance(alpha, np.ndarray):
        return '' if alpha >= 0.999 else 'blend'
    if alpha.min() >= 0.999:
        return ''
    partial = np.count_nonzero((alpha > 0.02) & (alpha < 0.98)) / alpha.size
    return 'blend' if surf.blended or partial > 0.01 else 'test'


def material_textures(surf, mode):
    """{texture param: uint8 RGBA image} for pbr.vfx. Opaque pbr reads metalness from the colour alpha; cut-out and
    blended ones read opacity there and metalness from g_tMetalness. g_tNormalRoughness is a hemi-octahedral
    tangent-space normal in RG and roughness in B."""
    shape = _largest(surf.color, surf.metalness, surf.alpha)
    if isinstance(surf.color, np.ndarray):
        rgba = _resample(surf.color, shape)[..., :4].copy()
        if rgba.shape[2] == 3:
            rgba = np.concatenate([rgba, np.ones(shape + (1,), np.float32)], axis=2)
    else:
        rgba = np.empty(shape + (4,), np.float32)
        rgba[..., :3] = surf.color
    out = {}
    if mode == 'blend':
        # the translucent combo samples it, the opaque template has none: unset it draws as a checkerboard
        out['g_tAmbientOcclusion'] = np.ones((4, 4, 4), np.float32)
    if mode:
        rgba[..., 3] = _fill(surf.alpha, shape)
        metal = _fill(surf.metalness, _largest(surf.metalness))
        out['g_tMetalness'] = np.repeat(metal[..., None], 4, axis=2)
    else:
        rgba[..., 3] = _fill(surf.metalness, shape)
    out['g_tColor'] = rgba
    shape = _largest(surf.normal, surf.roughness)
    nr = np.empty(shape + (4,), np.float32)
    nr[:] = (128 / 255, 128 / 255, 0.5, 1.0)
    if surf.normal is not None:
        nr[..., :2] = _hemi_octahedral(_resample(surf.normal, shape))
    nr[..., 2] = _fill(surf.roughness, shape)
    out['g_tNormalRoughness'] = nr
    if surf.emission_mask is not None:
        out['g_tSelfIllumMask'] = np.repeat(surf.emission_mask[..., None], 4, axis=2)
    return {name: _to_bytes(px) for name, px in out.items()}


def _hemi_octahedral(n):
    """RG of tangent-space normals for pbr's DecodeHemiOctahedronNormal, which flips y after decoding and centres
    on 128/255."""
    x, y, z = n[..., 0], -n[..., 1], np.maximum(n[..., 2], 0)
    total = np.maximum(np.abs(x) + np.abs(y) + z, 1e-12)
    px, py = x / total, y / total
    return np.stack([(px + py) / 2, (px - py) / 2], axis=-1) + 128 / 255


def _short_hash(*parts):
    h = hashlib.sha1()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode())
    return h.hexdigest()[:10]


def _write(root, path, data):
    """Write a compiled file once: a path is named for its contents, so an existing one is already right."""
    full = os.path.join(root, *(path + '_c').split('/'))
    if not os.path.exists(full):
        os.makedirs(os.path.dirname(full), exist_ok=True)
        tmp = full + '.tmp'
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, full)


def _number(value):
    value = float(value)
    return s2res.Node(s2res.DOUBLE_ZERO if value == 0 else s2res.DOUBLE_ONE if value == 1 else s2res.DOUBLE, value)


PARAM_VALUE = {'m_intParams': 'm_nValue', 'm_floatParams': 'm_flValue', 'm_vectorParams': 'm_value',
               'm_textureParams': 'm_pValue'}


def _set_param(root, kind, name, value):
    """Set a material parameter, adding it (shaped like the list's first entry) when the template lacks it."""
    params = root[kind].v
    entry = next((p for p in params if p['m_name'].v == name), None)
    if entry is None:
        entry = copy.deepcopy(params[0])
        entry['m_name'].v = name
        params.append(entry)
        params.sort(key=lambda p: p['m_name'].v)
    key = PARAM_VALUE[kind]
    if kind == 'm_intParams':
        entry[key] = s2res.integer(int(value))
    elif kind == 'm_floatParams':
        entry[key] = _number(value)
    elif kind == 'm_vectorParams':
        for node, v in zip(entry[key].v, value):
            node.t, node.v = s2res.DOUBLE, float(v)
    else:
        entry[key].v = value


# Blender emission strength 1 to self illumination scale, matched by eye against EEVEE
EMISSION_SCALE = 1.0
# The rig build's tongue is lit like a prop, not like the hero's skin: in the shade of the lips it drew near black.
# Glowing in its own colour keeps it reading as a tongue.
TONGUE_GLOW = 1.0


def _generated_tongue(material):
    """tools/tongue_mesh.py's tongue (its materials carry dlr_rim; game tongues have a vmat of their own)."""
    return material is not None and 'dlr_rim' in material and material_key(material.name) == 'tongue'


# Hero shading: the NPR light as the hero vmats set it (hazev2_head, abrams_book), with the game's default masks
# (outline everywhere, no transmissive colour, tint and rim light everywhere).
NPR_INTS = {'F_USE_NPR_LIGHTING': 1, 'F_NO_SPECULAR_AT_FULL_ROUGHNESS': 1, 'F_SOLID_COLOR_OUTLINE': 1}
NPR_TEXTURES = {'g_tNprOutlineMask': 'materials/default/default_mask_tga_344101f8.vtex',
                'g_tNprTransmissiveColor': 'materials/default/default_black_mask_tga_e7be3cc.vtex',
                'g_tTintMaskRimLightMask': 'materials/default/default_mask_tga_8d0774e6.vtex',
                'g_tAmbientOcclusion': 'materials/default/default_ao_tga_559f1ac6.vtex'}
NPR_OUTLINE_TINT = [0.101961, 0.101961, 0.101961, 0.0]


def material_key(name):
    """A material's name without Blender's .001 suffix, lower case: what the game names its vmat file."""
    return re.sub(r'\.\d{3}$', '', name).lower()


_model_materials = {}


def model_materials(game, model, from_mods=False):
    """The materials a game model draws with, by material_key of their file name ('hazev2_head' ->
    'models/heroes_staging/haze/materials/hazev2_head.vmat'). A rig's meshes keep the hero's own shading this
    way: Blender's materials are a translation of these. from_mods: the rig was built with the hero's mods (the
    user's mounts, mods first), else from the stock pak01. The model and its vmats are read the way the build read
    them: a model-swap mod names its own materials (abrams_upper_body_skin), which the stock model lacks
    (GEEBUZ 2026-12-12). A vmat the running session would load from elsewhere (a session without mods, or a mod
    overriding a stock rig's vmat) goes into the overlay as a copy (session_material)."""
    from . import tools_module
    mods = tools_module('mods')
    pak = os.path.join(game, 'citadel', 'pak01_dir.vpk')
    source = mods.search_vpks(pak) if from_mods else [pak]
    session = mods.search_vpks(pak, running=True)
    key = (_vpk_stamps(source), _vpk_stamps(session), model)
    hit = _model_materials.get(key)
    # a session start empties the overlay's models/dlrigs
    if hit is None or not all(os.path.exists(f) for f in hit[1]):
        found, written = {}, []
        raw = _find(mods, source, model + '_c')
        res = s2res.read_resource(raw) if raw is not None else None
        if res is not None and any(b.kind == 'CTRL' for b in res.blocks):
            root = overlay_root(game)
            for mesh in res.kv3('CTRL').root['embedded_meshes'].v:
                mdat = s2res.kv3_decode(res.blocks[mesh['m_nDataBlock'].v].data).root
                for scene_object in mdat['m_sceneObjects'].v:
                    for call in scene_object['m_drawCalls'].v:
                        path = call['m_material'].v
                        name = material_key(os.path.splitext(os.path.basename(path))[0])
                        if name not in found:
                            try:
                                found[name] = session_material(mods, root, source, session, path, written)
                            except (ValueError, KeyError, struct.error):
                                found[name] = path  # a vmat s2res can't rewrite: the session's own is closest
        hit = _model_materials[key] = (found, written)
    return hit[0]


def _vpk_stamps(vpks):
    return tuple((v, os.path.getmtime(v)) for v in vpks if os.path.exists(v))


def _find(mods, vpks, path):
    path = path.lower()
    for vpk in vpks:
        try:
            data = mods.read(vpk, path)
        except (OSError, ValueError):
            continue
        if data is not None:
            return data
    return None


def _references(rerl):
    """The paths an RERL block lists (s2res.reference_list's layout)."""
    if len(rerl) < 8:
        return []
    offset, count = struct.unpack_from('<II', rerl, 0)
    out = []
    for i in range(count):
        entry = offset + 16 * i
        start = entry + 8 + struct.unpack_from('<I', rerl, entry + 8)[0]
        out.append(rerl[start:rerl.index(b'\0', start)].decode('utf-8', 'replace'))
    return out


def session_material(mods, root, source, session, path, written):
    """A vmat path that loads in the running session as it does from source: path itself when the session finds the
    same file and textures there, else a copy in the overlay ('models/dlrigs/custom/modmat_<hash>.vmat') whose
    textures are copies too where the session would load other ones (a texture-only mod keeps the vmat and swaps
    the vtex under the same name). Overlay files written are added to written."""
    data = _find(mods, source, path + '_c')
    if data is None:
        return path
    same = _find(mods, session, path + '_c') == data
    res = s2res.read_resource(data)
    res.drop('RED2')
    doc = res.kv3('DATA')
    r = doc.root
    moved = {}
    for param in r['m_textureParams'].v:
        tex = param['m_pValue'].v
        if tex not in moved:
            pixels = _find(mods, source, tex + '_c') if tex else None
            if pixels is None or _find(mods, session, tex + '_c') == pixels:
                moved[tex] = tex
            else:
                moved[tex] = f'{FOLDER}/modtex_{_short_hash(pixels)}.vtex'
                _write(root, moved[tex], pixels)
                written.append(os.path.join(root, *(moved[tex] + '_c').split('/')))
        param['m_pValue'].v = moved[tex]
    if same and all(k == v for k, v in moved.items()):
        return path
    mat_path = f'{FOLDER}/modmat_{_short_hash(data, sorted(moved.items()))}.vmat'
    r['m_materialName'].v = mat_path
    res.set_kv3('DATA', doc)
    if any(b.kind == 'RERL' for b in res.blocks):
        refs = [moved.get(p, p) for p in _references(res.block('RERL').data) if p not in moved]
        res.block('RERL').data = s2res.reference_list(refs + [t for t in moved.values() if t])
    _write(root, mat_path, s2res.write_resource(res))
    written.append(os.path.join(root, *(mat_path + '_c').split('/')))
    return mat_path


def write_material(game, root, material, reader=None, npr=False):
    """A material's vmat_c (and textures), named for its contents: 'models/dlrigs/custom/mat_<hash>.vmat'.
    npr: lit like a hero (NPR light, rim, outline) instead of like a prop."""
    surf = surface(material, reader)
    if _generated_tongue(material) and not isinstance(surf.color, np.ndarray):
        surf.emission = tuple(float(c) * TONGUE_GLOW for c in _srgb_to_linear(np.array(surf.color)))
    mode = alpha_mode(surf)
    res = _template(game, MATERIAL_TEMPLATE)
    res.drop('RED2')
    doc = res.kv3('DATA')
    r = doc.root
    for param, pixels in material_textures(surf, mode).items():
        path = f'{FOLDER}/tex_{_short_hash(pixels.shape, pixels.tobytes())}.vtex'
        _write(root, path, s2res.texture(pixels))
        _set_param(r, 'm_textureParams', param, path)
    if mode == 'test':
        _set_param(r, 'm_intParams', 'F_ALPHA_TEST', 1)
        _set_param(r, 'm_floatParams', 'g_flAlphaTestReference1', 0.5)
    elif mode == 'blend':
        _set_param(r, 'm_intParams', 'F_TRANSLUCENT', 1)
        _set_param(r, 'm_floatParams', 'g_flOpacityScale1', 1.0)
    glow = max(surf.emission)
    if glow > 0:
        _set_param(r, 'm_intParams', 'F_SELF_ILLUM', 1)
        # the scale saturates where it blends the albedo to the tint, so the tint carries the colour at strength 1
        _set_param(r, 'm_vectorParams', 'g_vSelfIllumTint1', [c / glow for c in surf.emission] + [0.0])
        _set_param(r, 'm_floatParams', 'g_flSelfIllumScale1', glow * EMISSION_SCALE)
        _set_param(r, 'm_floatParams', 'g_flSelfIllumAlbedoFactor1', 1.0 if surf.emission_mask is not None else 0.0)
    if npr:
        for name, value in NPR_INTS.items():
            _set_param(r, 'm_intParams', name, value)
        for name, path in NPR_TEXTURES.items():
            _set_param(r, 'm_textureParams', name, path)
        _set_param(r, 'm_vectorParams', 'g_vSolidOutlineTint', NPR_OUTLINE_TINT)
    refs = [p['m_pValue'].v for p in r['m_textureParams'].v]
    settings = [(p['m_name'].v, p[PARAM_VALUE[k]].py()) for k in PARAM_VALUE for p in r[k].v]
    mat_path = f'{FOLDER}/mat_{_short_hash(MATERIAL_TEMPLATE, settings)}.vmat'
    r['m_materialName'].v = mat_path
    res.set_kv3('DATA', doc)
    res.block('RERL').data = s2res.reference_list(refs)
    _write(root, mat_path, s2res.write_resource(res))
    return mat_path


def _set_int(obj, key, value):
    obj[key] = s2res.integer(value)


def _typed(et, values, t=s2res.ARRAY_AUX):
    if len(values) >= 256:
        t = s2res.ARRAY_TYPED  # the short forms count in a byte (a skeleton of 256+ bones)
    return s2res.Node(t, [s2res.Node(et, v) for v in values], et=et)


def _vectors(values, et=s2res.DOUBLE):
    return s2res.Node(s2res.ARRAY_TYPED if len(values) >= 256 else s2res.ARRAY_BYTE_LEN,
                      [_typed(et, [float(x) for x in v]) for v in values], et=s2res.ARRAY_AUX)


def _quat_xyzw(r):
    """A rotation matrix's quaternion, (x, y, z, w)."""
    w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


@dataclass
class SkinData:
    """A skinned model's bones (flat: the bridge poses every bone in world space), their binds in game model space
    (rotation, position), and per vertex 4 bone indices and weights summing to 255."""
    names: list
    binds: list
    bones: np.ndarray
    weights: np.ndarray


def _skeleton(res, data, mdat, skin, pos):
    """Fill the model and mesh skeletons (DATA m_modelSkeleton, MDAT m_skeleton) of a skinned model."""
    n = len(skin.names)
    inv = []
    spheres, centres, sizes = [], [], []
    for i, (rot, at) in enumerate(skin.binds):
        r_inv = rot.T
        inv.append(np.concatenate([r_inv, (-r_inv @ at)[:, None]], axis=1))
        local = (pos[(skin.bones == i).any(axis=1)] - at) @ rot
        if len(local):
            lo, hi = local.min(0), local.max(0)
            spheres.append(float(np.linalg.norm(local, axis=1).max()))
            centres.append((lo + hi) / 2)
            sizes.append((hi - lo) / 2)  # half extents, as in Valve's models
        else:
            spheres.append(0.0)
            centres.append(np.zeros(3))
            sizes.append(np.zeros(3))
    skeleton = s2res.Node(s2res.OBJECT, [])
    skeleton['m_boneName'] = _typed(s2res.STRING, list(skin.names), s2res.ARRAY_BYTE_LEN)
    skeleton['m_nParent'] = _typed(s2res.INT32, [-1] * n)
    skeleton['m_boneSphere'] = _typed(s2res.DOUBLE, spheres)
    # the zip-line tower's flags (bone used by vertices at every LOD)
    skeleton['m_nFlag'] = _typed(s2res.UINT32, [261344] + [261312] * (n - 1))
    skeleton['m_bonePosParent'] = _vectors([at for _, at in skin.binds])
    skeleton['m_boneRotParent'] = _vectors([_quat_xyzw(rot) for rot, _ in skin.binds])
    skeleton['m_boneScaleParent'] = _typed(s2res.DOUBLE, [1.0] * n)
    data.root['m_modelSkeleton'] = skeleton
    data.root['m_remappingTable'] = _typed(s2res.INT32, list(range(n)))
    data.root['m_remappingTableStarts'] = _typed(s2res.UINT32, [0])
    info = data.root['m_modelInfo']
    # set in the zip-line tower's (skinned) model, not in the static barrel's
    info['m_nFlags'] = s2res.Node(s2res.UINT32, info['m_nFlags'].v | 1024)
    bones = []
    for i, name in enumerate(skin.names):
        bone = s2res.Node(s2res.OBJECT, [])
        bone['m_boneName'] = s2res.Node(s2res.STRING, name)
        bone['m_parentName'] = s2res.Node(s2res.STRING, '')
        bone['m_invBindPose'] = _typed(s2res.FLOAT, [float(x) for x in inv[i].reshape(-1)])
        box = s2res.Node(s2res.OBJECT, [])
        box['m_vecCenter'] = _typed(s2res.FLOAT, [float(x) for x in centres[i]])
        box['m_vecSize'] = _typed(s2res.FLOAT, [float(x) for x in sizes[i]])
        bone['m_bbox'] = box
        bone['m_flSphereRadius'] = _number(spheres[i])
        bones.append(bone)
    mdat.root['m_skeleton']['m_bones'] = s2res.Node(s2res.ARRAY_TYPED if n >= 256 else s2res.ARRAY_BYTE_LEN, bones,
                                                    et=s2res.OBJECT)


def model_file(game, model_path, pos, frames, uv, indices, groups, skin=None, bounds=None, colors=None):
    """The vmdl_c bytes of a collision-free model, static or skinned (skin: SkinData). groups: [(material path,
    first index, index count)]. colors: per vertex RGBA bytes (COLOR_FIELD)."""
    res = _template(game, MODEL_TEMPLATE)
    res.drop('RED2')
    res.drop('PHYS')
    ctrl = res.kv3('CTRL')
    del ctrl.root['embedded_physics']
    mesh = ctrl.root['embedded_meshes'][0]
    if len(mesh['m_vertexBuffers'].v) != 1 or len(mesh['m_indexBuffers'].v) != 1:
        raise ValueError(f'{MODEL_TEMPLATE} changed shape')
    vb, ib = mesh['m_vertexBuffers'][0], mesh['m_indexBuffers'][0]
    fields = [f for f in vb['m_inputLayoutFields'].v
              if (f['m_pSemanticName'].v, f['m_nSemanticIndex'].v) in VERTEX_FIELDS]
    if len(fields) != len(VERTEX_FIELDS):
        raise ValueError(f'{MODEL_TEMPLATE} changed its vertex layout')
    for f in fields:
        _set_int(f, 'm_nOffset', VERTEX_FIELDS[(f['m_pSemanticName'].v, f['m_nSemanticIndex'].v)])
    extra = []
    if colors is not None:
        extra.append((*COLOR_FIELD, VERTEX_SIZE))
    shift = COLOR_SIZE if colors is not None else 0
    if skin is not None:
        layout = WIDE_SKIN_FIELDS if skin.bones.dtype == np.uint16 else SKIN_FIELDS
        extra += [(semantic, shader, fmt, offset + shift) for semantic, shader, fmt, offset in layout]
    for semantic, shader_semantic, fmt, offset in extra:
        f = copy.deepcopy(fields[1])
        f['m_pSemanticName'].v, f['m_szShaderSemantic'].v = semantic, shader_semantic
        f['m_nSemanticIndex'] = s2res.integer(0)
        f['m_Format'] = s2res.Node(s2res.UINT32, fmt)
        _set_int(f, 'm_nOffset', offset)
        fields.append(f)
    vb['m_inputLayoutFields'].v = fields

    rows = _vertex_rows(pos, frames, uv, skin, colors)
    vertex_size = rows.itemsize
    index_size = 2 if len(pos) <= 0xFFFF else 4
    vblock, iblock = vb['m_nBlockIndex'].v, ib['m_nBlockIndex'].v
    res.blocks[vblock].data = rows.tobytes()
    res.blocks[iblock].data = indices.astype(np.uint16 if index_size == 2 else np.uint32).tobytes()
    for buffer, count, size in ((vb, len(pos), vertex_size), (ib, len(indices), index_size)):
        buffer['m_bMeshoptCompressed'] = s2res.boolean(False)
        buffer['m_bCompressedZSTD'] = s2res.boolean(False)
        buffer['m_bMeshoptIndexSequence'] = s2res.boolean(False)
        _set_int(buffer, 'm_nElementCount', count)
        _set_int(buffer, 'm_nElementSizeInBytes', size)
    res.set_kv3('CTRL', ctrl)

    mdat_kind = res.blocks[mesh['m_nDataBlock'].v].kind
    mdat = res.kv3(mdat_kind)
    scene_object = mdat.root['m_sceneObjects'][0]
    template_call = scene_object['m_drawCalls'][0]
    calls = []
    for material, first, count in groups:
        call = copy.deepcopy(template_call)
        _set_int(call, 'm_nBaseVertex', 0)
        _set_int(call, 'm_nVertexCount', len(pos))
        _set_int(call, 'm_nStartIndex', first)
        _set_int(call, 'm_nIndexCount', count)
        call['m_material'].v = material
        calls.append(call)
    scene_object['m_drawCalls'].v = calls
    lo, hi = bounds if bounds is not None else (pos.min(0), pos.max(0))
    for key, value in (('m_vMinBounds', lo), ('m_vMaxBounds', hi)):
        for node, x in zip(scene_object[key].v, value):
            node.v = float(x)
    res.block('RERL').data = s2res.reference_list([m for m, _, _ in groups])

    data = res.kv3('DATA')
    data.root['m_name'].v = model_path
    if skin is not None:
        _skeleton(res, data, mdat, skin, pos)
    res.set_kv3(mdat_kind, mdat)
    res.set_kv3('DATA', data)
    return s2res.write_resource(res)


def model_name(obj):
    return re.sub(r'[^a-z0-9_]+', '_', obj.name.lower()).strip('_') or 'mesh'


def export(obj, depsgraph, game, scale=(1.0, 1.0, 1.0), salt='', game_materials=None, npr=False, bakes=None,
           soup=False, soup_room=0):
    """Write an object's mesh as a game model into the session overlay: its path ('models/dlrigs/custom/x.vmdl')
    and Layout, ('', None) when it has no faces. scale (signed, as Matrix.to_scale gives it) is baked in: an entity
    only scales uniformly. The path changes with the mesh or its materials: the game keeps a loaded model, so an
    edit needs a new name (or, same topology, live_vertices into the loaded one). salt goes into the name: a model
    whose vertices were rewritten in the game no longer holds its file's, so a new link must not reuse it.
    game_materials (model_materials): materials drawn with the game's own vmat of the same name, not rebuilt.
    npr: the materials written are lit like a hero's (write_material). bakes: material_reader's.
    soup: the mesh changes topology as it moves (a liquid): written as a triangle soup with room to grow, so
    live_vertices can carry every frame (one material, no skin or game materials, else a plain export).
    soup_room: the triangles its last soup model had room for, kept while the mesh fits and doubled once it
    outgrows them, so a mesh that keeps growing (particles) is exported again only now and then."""
    root = overlay_root(game)
    skin = skin_of(obj, depsgraph)
    try:
        lp = loop_arrays(obj, depsgraph, scale, skin)
    except NoFaces:
        return '', None
    corners = corner_arrays(obj, depsgraph, lp=lp)
    soup_tris = 0
    if soup and skin is None and not game_materials and np.all(corners.mat == corners.mat[0]):
        tris = len(corners.mat)
        soup_tris = max(soup_capacity(tris), 2 * soup_room if tris > soup_room else soup_room)
        pos, frames, uv = _soup(corners, soup_tris)
        indices = np.arange(soup_tris * 3, dtype=np.uint32)
        mat = np.full(soup_tris, corners.mat[0], np.int32)
        corner_of = np.arange(len(corners.pos))
    else:
        arrays = _dedupe(corners)
        pos, frames, uv, indices, mat, corner_of = arrays[:6]
    skin_data = _skin_data(skin, pos, *arrays[6]) if skin else None
    colors = None
    if game_materials:
        colors = corners.colors[corner_of] if corners.colors is not None else np.full((len(pos), 4), 255, np.uint8)
    tri_indices = indices.reshape(-1, 3)
    order = np.argsort(mat, kind='stable')
    tri_indices, mat = tri_indices[order], mat[order]
    slots = obj.material_slots
    groups = []
    written = set()
    reader = material_reader(obj, depsgraph, bakes)
    for slot_index in np.unique(mat):
        first = int(np.searchsorted(mat, slot_index)) * 3
        count = int(np.count_nonzero(mat == slot_index)) * 3
        material = slots[slot_index].material if slot_index < len(slots) else None
        own = game_materials.get(material_key(material.name)) if game_materials and material else None
        if own is None:
            written.add(material.name if material else '')
        groups.append((own or write_material(game, root, material, reader, npr), first, count))
    indices = tri_indices.reshape(-1)
    digest = [pos.tobytes(), frames.tobytes(), uv.tobytes(), indices.tobytes(), groups, salt]
    if colors is not None:
        digest.append(colors.tobytes())
    if skin_data:
        digest += [SKIN_FORMAT, skin_data.names, skin_data.bones.tobytes(), skin_data.weights.tobytes(),
                   round(skin.scale, 3)]
    model_path = f'{FOLDER}/{model_name(obj)}_{_short_hash(*digest)}.vmdl'
    bounds = live_bounds(corners.pos if soup_tris else pos) if skin is None and (soup_tris or may_deform(obj)) else None
    pos = _stamp(pos, model_path)
    data = model_file(game, model_path, pos, frames, uv, indices, groups, skin_data,
                      skinned_bounds(pos, skin.scale) if skin else bounds, colors)
    _write(root, model_path, data)
    return model_path, Layout(corners.loops[corner_of], corners.sign[corner_of],
                              _vertex_rows(pos, frames, uv, skin_data, colors),
                              SOUP_TOPOLOGY if soup_tris else _topology(lp), bounds,
                              frozenset(written), lp.weights, (lp.tangents, lp.bitangents),
                              key_region(obj, lp.verts, corners.loops[corner_of]) if skin else None,
                              soup_tris, int(corners.mat[0]))


SOUP_STEP = 4096  # triangles
SOUP_TOPOLOGY = 'soup'


def soup_capacity(tris):
    """Triangles a soup model has room for: a quarter more than now, so a growing liquid keeps its model a while."""
    return -(-int(tris * 1.25) // SOUP_STEP) * SOUP_STEP


def _soup(corners, tris):
    """(positions, frames, uvs) of a soup model of `tris` triangles: one vertex per triangle corner, the triangles
    past the mesh's collapsed onto its first corner (no area, nothing drawn)."""
    n, used = tris * 3, len(corners.pos)
    pos = np.empty((n, 3), np.float32)
    pos[:used], pos[used:] = corners.pos, corners.pos[0]
    frames = np.zeros(n, corners.frames.dtype)
    frames[:used] = corners.frames
    uv = np.zeros((n, 2), np.float32)
    uv[:used] = corners.uv
    return pos, frames, uv


def moves_topology(obj):
    """The mesh is remade with other faces as it moves: a liquid's surface, particle instances."""
    for m in getattr(obj, 'modifiers', ()):
        if not (m.show_viewport or m.show_render):
            continue
        if m.type == 'PARTICLE_INSTANCE':
            return True
        if (m.type == 'FLUID' and m.fluid_type == 'DOMAIN' and m.domain_settings.domain_type == 'LIQUID'
                and m.domain_settings.use_mesh):
            return True
    return False


def _stamp(pos, model_path):
    """pos with the low 8 mantissa bits of the first 4 x values set from model_path's hash (a few ulp, invisible).
    Live vertices find a model's buffer by its bytes, so two copies of one mesh (two puppets of a hero) would
    otherwise match each other's buffers and both draw whichever was written last."""
    pos = np.array(pos, np.float32, order='C')
    n = min(4, len(pos))
    key = np.frombuffer(hashlib.sha1(model_path.encode()).digest()[:n], np.uint8).astype(np.uint32)
    bits = pos[:n, 0].view(np.uint32)
    pos[:n, 0] = ((bits & ~np.uint32(0xFF)) | key).view(np.float32)
    return pos


def may_deform(obj):
    """The mesh can change shape from frame to frame without an edit: modifiers (an armature, physics, a deform
    following other objects), shape keys, or animation on the mesh."""
    if any(m.show_viewport or m.show_render for m in getattr(obj, 'modifiers', ())):
        return True
    data = obj.data
    return getattr(data, 'shape_keys', None) is not None or getattr(data, 'animation_data', None) is not None


def skinned_bounds(pos, scale):
    """The culling box of a skinned model. Its entity is unrotated and unscaled at the armature's origin while the
    bones carry the armature's rotation and scale, so the rest-shape box would miss a scaled (or turned) rig and the
    game would cull it whenever the camera frames only its upper part."""
    reach = float(np.linalg.norm(np.abs(np.stack([pos.min(0), pos.max(0)])).max(0))) * scale
    return np.full(3, -reach), np.full(3, reach)


def live_bounds(pos):
    """The culling box of a model whose vertices move live: its box grown by twice its largest side (at least
    LIVE_BOUNDS_MIN units) each way, so a pose or root motion stays inside; leaving it re-exports."""
    lo, hi = pos.min(0), pos.max(0)
    pad = max(2 * float((hi - lo).max()), LIVE_BOUNDS_MIN)
    return lo - pad, hi + pad


@dataclass
class Layout:
    """How an exported model's vertex buffer is made from the mesh: the loop each vertex is (and -1 for a back-facing
    copy), the rows as exported, and the topology they hold for (live_vertices refuses a different one)."""
    loops: np.ndarray
    sign: np.ndarray
    rows: np.ndarray
    topology: str
    bounds: tuple = None  # (min, max) culling box written into a model whose vertices move live
    written: frozenset = frozenset()  # names of the Blender materials made into vmats ('' none), not game ones
    weights: Weights = None  # as exported, reused while only shape keys move the mesh
    frames: tuple = None  # (tangents, bitangents) per loop as exported, likewise
    region: Region = None
    soup: int = 0  # triangles a soup model (export's soup) has room for
    soup_mat: int = 0  # its one material slot

    @property
    def size(self):
        return self.rows.nbytes


def _vertex_rows(pos, frames, uv, skin_data=None, colors=None):
    layout = [('pos', '<f4', 3), ('uv', '<f2', 2), ('normal', '<u4')]
    if colors is not None:
        layout.append(('color', 'u1', 4))
    if skin_data is not None:
        layout += [('bones', '<u2' if skin_data.bones.dtype == np.uint16 else 'u1', 4), ('weights', 'u1', 4)]
    rows = np.zeros(len(pos), layout)
    rows['pos'], rows['uv'], rows['normal'] = pos, uv, frames
    if colors is not None:
        rows['color'] = colors
    if skin_data is not None:
        rows['bones'], rows['weights'] = skin_data.bones, skin_data.weights
    return rows


def _topology(lp):
    """What a model's vertices are made of, as a hash: each loop's vertex, uv and material, and the skin weights."""
    material = np.full(len(lp.verts), -1, np.int32)
    material[lp.tris] = np.repeat(lp.mat, 3)
    parts = [lp.verts.tobytes(), material.tobytes(), np.round(lp.uv, 5).astype(np.float32).tobytes(), lp.is_open]
    if lp.skin is not None:
        parts += [lp.skin[1].astype(np.int32).tobytes(), np.round(lp.skin[2], 3).astype(np.float32).tobytes()]
    if lp.colors is not None:
        parts.append(lp.colors.tobytes())
    return _short_hash(*parts)


def live_vertices(obj, depsgraph, layout, scale=(1.0, 1.0, 1.0), edited=True, current=None):
    """The vertex buffer bytes of an exported model for the mesh as it is now (shape keys, modifiers, a skinned
    mesh's rest shape under its current shape keys), or None when its topology changed or it left its culling box
    (export it again). Not edited (only shape key values or the pose changed): the exported weights and tangents
    are reused, a fraction of the time; with its Region and current (the bytes in the game now) only the rows shape
    keys move are made."""
    if layout.soup:
        return _soup_vertices(obj, depsgraph, layout, scale)
    reuse = not edited
    if reuse and layout.region is not None and layout.weights is not None and current is not None:
        return _region_vertices(obj, depsgraph, layout, current)
    lp = loop_arrays(obj, depsgraph, scale, skin_of(obj, depsgraph), layout.weights if reuse else None,
                     layout.frames if reuse else None)
    # unedited, only a modifier could change the topology, and then the loop count with it
    if (len(lp.verts) != len(layout.frames[0]) if reuse and layout.frames is not None
            else _topology(lp) != layout.topology):
        return None
    pos = lp.pos[layout.loops]
    if layout.bounds is not None and (np.any(pos < layout.bounds[0]) or np.any(pos > layout.bounds[1])):
        return None  # the game would cull it by the old box
    rows = layout.rows.copy()
    rows['pos'], rows['normal'] = pos, _pack(lp, layout.loops, layout.sign)
    return rows.tobytes()


def _soup_vertices(obj, depsgraph, layout, scale):
    """live_vertices of a soup model: the mesh's triangles as they are now, or None when they don't fit (more
    than it has room for, another material, out of its culling box)."""
    rows = layout.rows.copy()
    try:
        corners = corner_arrays(obj, depsgraph, lp=loop_arrays(obj, depsgraph, scale))
    except NoFaces:
        rows['pos'] = rows['pos'][0]
        return rows.tobytes()
    if len(corners.mat) > layout.soup or np.any(corners.mat != layout.soup_mat):
        return None
    lo, hi = layout.bounds if layout.bounds is not None else (-np.inf, np.inf)
    if np.any(corners.pos < lo) or np.any(corners.pos > hi):
        return None
    rows['pos'], rows['normal'], rows['uv'] = _soup(corners, layout.soup)
    return rows.tobytes()


def _region_vertices(obj, depsgraph, layout, current):
    """live_vertices of an unedited skinned mesh with a Region: the rows on it from the evaluated mesh, as
    loop_arrays makes them, the others as they are."""
    region = layout.region
    skin = skin_of(obj, depsgraph)
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) != region.vert_count or len(mesh.loops) != region.loop_count:
            return None
        co = np.empty(region.vert_count * 3, np.float32)
        mesh.vertices.foreach_get('co', co)
        normals = np.empty(region.loop_count * 3, np.float32)
        mesh.corner_normals.foreach_get('vector', normals)
    finally:
        evaluated.to_mesh_clear()
    blend = _blend(layout.weights, skin, region.vert_count, region.verts)
    folded = _folded(blend)
    inverse, blend, co = _unblend(blend, co.reshape(-1, 3)[region.verts], obj, region.verts)
    undo = inverse @ skin.space
    co = (np.einsum('vij,vj->vi', undo[:, :3, :3], co) + undo[:, :3, 3]).astype(np.float32)
    redo = (np.linalg.inv(skin.space) @ blend)[:, :3, :3]
    loops = layout.loops[region.rows]
    normals = np.einsum('cji,cj->ci', redo[region.row_verts], normals.reshape(-1, 3)[loops]).astype(np.float32)
    rows = np.frombuffer(current, layout.rows.dtype).copy()
    rows['pos'][region.rows] = (co[region.row_verts] @ TURN.T / UNIT).astype(np.float32)
    packed = _pack_frames(normals @ TURN.T, layout.frames[0][loops], layout.frames[1][loops],
                          layout.sign[region.rows])
    # a folded vertex has no normal to read: it keeps the one it has
    shown = ~folded[region.row_verts]
    rows['normal'][region.rows[shown]] = packed[shown]
    return rows.tobytes()


def _skin_data(skin, pos, order, vbones, vweights):
    """SkinData of a Skin's exported vertices: the bones some vertex uses, binds from the rig's rest, then
    OBJECT_BONE for the vertices without deform weights."""
    used = sorted({int(b) for b in np.unique(vbones) if b >= 0}, key=lambda b: order[b])
    remap = np.full(len(order) + 1, len(used), np.int32)
    for k, b in enumerate(used):
        remap[b] = k
    bones = remap[vbones]  # -1 (no bone) lands on the last entry: the object bone
    quantised = np.round(vweights * 255).astype(np.int32)
    loose = vweights.sum(axis=1) == 0
    quantised[loose, 0] = 255
    bones[loose, 0] = len(used)
    # weights must add up to 255: the rounding error goes to the strongest
    quantised[:, 0] += 255 - quantised.sum(axis=1)
    names = [order[b] for b in used] + [OBJECT_BONE]
    binds = []
    for b in used:
        rest = skin.rest[order[b]]
        rot = TURN @ rest[:3, :3]
        binds.append((rot / np.linalg.norm(rot, axis=0), TURN @ rest[:3, 3] / UNIT))
    binds.append((TURN.astype(np.float64), np.zeros(3)))
    wide = len(names) > MAX_SKIN_BONES
    return SkinData(names, binds, bones.astype(np.uint16 if wide else np.uint8), quantised.astype(np.uint8))
