"""The bridge buffs' crystals in the game model browser. The game draws them as particles (powerup_spawner_ambient)
that put a glass material and the buff's colour on a plain grey model, so the vmdl alone reads as a grey rock. These
come in as Blender meshes with that look instead, which the Deadlock render engine draws too (Mesh in Game). The
cracked ones are one object per piece, to animate them breaking."""
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

FOLDER = 'bridge_buffs'
CRYSTAL = 'props_gameplay/powerup/powerup_01'
CRACKED = 'props_gameplay/powerup/powerup0_01_dmg_01'
# m_Color of the *_powerup_pickup modifiers in scripts/misc.vdata
COLORS = {'gun': (218, 148, 65), 'survival': (122, 184, 29), 'casting': (185, 103, 253), 'movement': (50, 50, 255)}
BUFFS = {f'{FOLDER}/bridge_buff_{kind}{suffix}': (source, color) for kind, color in COLORS.items()
         for suffix, source in (('', CRYSTAL), ('_cracked', CRACKED))}
SCALE = 0.375  # powerup_spawner_ambient_breakable_model: 0.25 x the spawner's m_flModelScale 1.5
HEIGHT = 70 * 0.0254  # and its offset above the spawner


def source(model):
    """The game model a browser entry is made from (itself for a real model)."""
    return BUFFS[model][0] if model in BUFFS else model


def tint(model):
    """The buff's colour (linear RGB), None for a real model."""
    if model not in BUFFS:
        return None
    return [((c / 255 + 0.055) / 1.055) ** 2.4 if c > 10 else c / 255 / 12.92 for c in BUFFS[model][1]]


def _material(model):
    name = 'Bridge Buff ' + model.rsplit('/bridge_buff_', 1)[-1].removesuffix('_cracked').title()
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    color = (*tint(model), 1.0)
    mat.diffuse_color = color
    # the game's is dark glass that reads as polished stone: opaque and metallic comes closest in all engines
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = (*(c * 0.4 for c in color[:3]), 1.0)
    bsdf.inputs['Metallic'].default_value = 0.7
    bsdf.inputs['Roughness'].default_value = 0.2
    bsdf.inputs['Emission Color'].default_value = color
    bsdf.inputs['Emission Strength'].default_value = 0.06
    return mat


def _pieces(mesh):
    """Piece index per face: faces that share a corner position (the export splits vertices at hard edges)."""
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', co)
    _, spot = np.unique(np.round(co.reshape(-1, 3), 3), axis=0, return_inverse=True)
    spot = spot.ravel()
    parent = list(range(int(spot.max()) + 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for poly in mesh.polygons:
        first, *rest = (root(spot[v]) for v in poly.vertices)
        for other in rest:
            parent[root(other)] = root(first)
    return np.unique([root(spot[p.vertices[0]]) for p in mesh.polygons], return_inverse=True)[1].ravel()


def _piece(mesh, keep):
    part = mesh.copy()
    bm = bmesh.new()
    bm.from_mesh(part)
    bmesh.ops.delete(bm, geom=[f for f, kept in zip(list(bm.faces), keep) if not kept], context='FACES')
    bm.to_mesh(part)
    bm.free()
    return part


def add(context, model, game):
    """Add a buff at the 3D cursor, floating over it as over its spawner: the crystal, or an empty with its pieces."""
    from . import modelimport
    imported = modelimport.import_model(source(model), game)
    base = next(o for o in imported if o.type == 'MESH' and o.material_slots)
    mesh = base.data
    mesh.transform(Matrix.Scale(SCALE, 4) @ base.matrix_world)
    grey = [slot.material for slot in base.material_slots]
    mesh.materials.clear()
    mesh.materials.append(_material(model))
    mesh.polygons.foreach_set('material_index', np.zeros(len(mesh.polygons), np.int32))
    name = model.rsplit('/', 1)[-1]
    center = context.scene.cursor.location + Vector((0, 0, HEIGHT))
    if source(model) == CRYSTAL:
        root = bpy.data.objects.new(name, mesh)
        parts = []
    else:
        root = bpy.data.objects.new(name, None)
        root.empty_display_size = 0.5
        labels = _pieces(mesh)
        parts = [_piece(mesh, labels == i) for i in range(labels.max() + 1)]
    root.location = center
    context.collection.objects.link(root)
    for i, part in enumerate(parts, 1):
        # each turns about its own middle
        co = np.empty(len(part.vertices) * 3, np.float32)
        part.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        middle = Vector(((co.min(axis=0) + co.max(axis=0)) / 2).tolist())
        part.transform(Matrix.Translation(-middle))
        obj = bpy.data.objects.new(f'{name}_piece{i}', part)
        obj.parent = root
        obj.location = middle
        context.collection.objects.link(obj)
    for obj in imported:
        bpy.data.objects.remove(obj)
    if parts:
        bpy.data.meshes.remove(mesh)
    for mat in grey:
        if mat is not None and not mat.users:
            bpy.data.materials.remove(mat)
    return root
