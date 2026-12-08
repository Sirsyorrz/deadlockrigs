# SPDX-License-Identifier: GPL-3.0-or-later
"""Run by matbake in a background Blender: blender -b --factory-startup <blend> --python matbake_job.py -- <mesh>
<material> <out dir> <size>. Bakes the material on the mesh's faces that use it into its active uv layout with
Cycles: every shader node is swapped for an Emission of the input wanted (so Mix and Add Shaders, groups and any
procedural setup come out as Blender computes them), plus a tangent-space normal bake (displacement as bumps).
An empty <mesh> bakes on a stand-in plane (matbake averages it). Writes <channel>.npy (float16, top row first) and
then done (or error with the reason)."""
import os
import sys
import traceback

import bmesh
import bpy
import numpy as np

SAMPLES = 4
MARGIN = 4

# channel -> {shader node type: (input names tried in order, else this value)}; other shader nodes give the default
CHANNELS = {
    'color': ({
        'BSDF_PRINCIPLED': ('Base Color',), 'BSDF_METALLIC': ('Base Color',), 'EMISSION': ('Color',),
        'BSDF_DIFFUSE': ('Color',), 'BSDF_GLOSSY': ('Color',), 'BSDF_ANISOTROPIC': ('Color',),
        'BSDF_GLASS': ('Color',), 'BSDF_REFRACTION': ('Color',), 'BSDF_TRANSLUCENT': ('Color',),
        'BSDF_SHEEN': ('Color',), 'BSDF_TOON': ('Color',), 'SUBSURFACE_SCATTERING': ('Color',),
        'BSDF_TRANSPARENT': ('Color',), 'PRINCIPLED_VOLUME': (), 'BSDF_HAIR_PRINCIPLED': ('Color',),
    }, 0.8),
    'roughness': ({
        'BSDF_PRINCIPLED': ('Roughness',), 'BSDF_METALLIC': ('Roughness',), 'BSDF_DIFFUSE': ('Roughness',),
        'BSDF_GLOSSY': ('Roughness',), 'BSDF_ANISOTROPIC': ('Roughness',), 'BSDF_GLASS': ('Roughness',),
        'BSDF_REFRACTION': ('Roughness',), 'BSDF_SHEEN': ('Roughness',), 'EMISSION': 1.0,
        'BSDF_TRANSPARENT': 0.0, 'BSDF_DIFFUSE_ROUGH': 1.0,
    }, 0.5),
    'metallic': ({
        'BSDF_PRINCIPLED': ('Metallic',), 'BSDF_METALLIC': 1.0, 'BSDF_GLOSSY': 1.0, 'BSDF_ANISOTROPIC': 1.0,
    }, 0.0),
    # saved as 1 - alpha where the faces cover, 0 elsewhere: texels outside the uv islands read opaque
    'transparency': ({'BSDF_PRINCIPLED': ('Alpha',), 'BSDF_TRANSPARENT': 0.0, 'HOLDOUT': 0.0}, 1.0),
    'transmission': ({
        'BSDF_PRINCIPLED': ('Transmission Weight', 'Transmission'), 'BSDF_GLASS': 1.0, 'BSDF_REFRACTION': 1.0,
    }, 0.0),
    'emission': ({'BSDF_PRINCIPLED': ('Emission Color',), 'EMISSION': ('Color',)}, 0.0),
    'cover': ({}, 1.0),  # which texels the faces cover, not saved
}
EMISSION_STRENGTH = {'BSDF_PRINCIPLED': 'Emission Strength', 'EMISSION': 'Strength'}

# Light Path and Backfacing have no meaning in a bake (its rays come from nowhere): they are set to what the game
# shows of the surface. An opaque one as a camera sees it; a transmissive one (glass, water) as light that came
# through THICKNESS metres of it, since the game draws it see-through: water shaders tint by the length travelled
# inside ("Ray Length") and leave the surface the camera hits white.
THICKNESS = 1.0
CAMERA_DISTANCE = 10.0
SEEN = {
    'camera': {'Is Camera Ray': 1.0, 'Ray Length': CAMERA_DISTANCE, 'Backfacing': 0.0},
    'through': {'Is Transmission Ray': 1.0, 'Ray Length': THICKNESS, 'Ray Depth': 1.0, 'Transmission Depth': 1.0,
                'Backfacing': 1.0},
}
TRANSMISSIVE = ('BSDF_GLASS', 'BSDF_REFRACTION')


def shader_nodes(tree):
    return [n for n in tree.nodes if n.outputs and n.outputs[0].type == 'SHADER' and n.type not in
            ('MIX_SHADER', 'ADD_SHADER', 'GROUP', 'REROUTE', 'GROUP_INPUT')]


def own_trees(mat):
    """The material's tree with every node group in it copied, so swapping nodes in them leaves the others alone."""
    trees, todo = [mat.node_tree], [mat.node_tree]
    while todo:
        for node in todo.pop().nodes:
            if node.type == 'GROUP' and node.node_tree:
                node.node_tree = node.node_tree.copy()
                trees.append(node.node_tree)
                todo.append(node.node_tree)
    return trees


def feed(tree, src_socket, dst_socket):
    if src_socket.is_linked:
        tree.links.new(src_socket.links[0].from_socket, dst_socket)
        return
    v = src_socket.default_value
    v = list(v)[:3] if hasattr(v, '__len__') else [float(v)] * 3
    if hasattr(dst_socket.default_value, '__len__'):
        dst_socket.default_value = v + [1.0]
    else:
        dst_socket.default_value = sum(v) / 3


def swap_shaders(trees, channel):
    sources, default = CHANNELS[channel]
    for tree in trees:
        for node in shader_nodes(tree):
            emit = tree.nodes.new('ShaderNodeEmission')
            src = sources.get(node.type, default)
            if isinstance(src, tuple):
                sock = next((node.inputs[n] for n in src if n in node.inputs), None)
                if sock is None:
                    emit.inputs['Color'].default_value = (default,) * 3 + (1.0,)
                else:
                    feed(tree, sock, emit.inputs['Color'])
            else:
                emit.inputs['Color'].default_value = (src,) * 3 + (1.0,)
            strength = EMISSION_STRENGTH.get(node.type) if channel == 'emission' else None
            emit.inputs['Strength'].default_value = 1.0
            if strength and strength in node.inputs:
                feed(tree, node.inputs[strength], emit.inputs['Strength'])
            for link in list(node.outputs[0].links):
                tree.links.new(emit.outputs[0], link.to_socket)


def transmissive(trees):
    for tree in trees:
        for node in tree.nodes:
            if node.type in TRANSMISSIVE:
                return True
            if node.type == 'BSDF_PRINCIPLED':
                weight = node.inputs.get('Transmission Weight') or node.inputs.get('Transmission')
                if weight is not None and (weight.is_linked or weight.default_value > 0.01):
                    return True
    return False


def fix_ray_context(trees, seen):
    """Light Path outputs and Geometry's Backfacing as constants (SEEN)."""
    for tree in trees:
        for node in list(tree.nodes):
            if node.type not in ('LIGHT_PATH', 'NEW_GEOMETRY'):
                continue
            for out in node.outputs:
                if not out.links or (node.type == 'NEW_GEOMETRY' and out.name != 'Backfacing'):
                    continue
                value = tree.nodes.new('ShaderNodeValue')
                value.outputs[0].default_value = seen.get(out.name, 0.0)
                for link in list(out.links):
                    tree.links.new(value.outputs[0], link.to_socket)


def displacement_as_bump(tree, out):
    """The output's Displacement node as a Bump on every shader's normal, so the normal bake has its ripples
    (the game has no displacement)."""
    if not out.inputs['Displacement'].is_linked:
        return
    disp = out.inputs['Displacement'].links[0].from_node
    if disp.type != 'DISPLACEMENT':
        return
    bump = tree.nodes.new('ShaderNodeBump')
    height = disp.inputs['Height']
    if height.is_linked:
        tree.links.new(height.links[0].from_socket, bump.inputs['Height'])
    else:
        bump.inputs['Height'].default_value = height.default_value
    scale = disp.inputs['Scale']
    if scale.is_linked:
        tree.links.new(scale.links[0].from_socket, bump.inputs['Distance'])
    else:
        bump.inputs['Distance'].default_value = scale.default_value
    for node in shader_nodes(tree):
        normal = node.inputs.get('Normal')
        if normal is None or not normal.enabled:
            continue
        if normal.is_linked:
            tree.links.new(normal.links[0].from_socket, bump.inputs['Normal'])
        tree.links.new(bump.outputs['Normal'], normal)


def add_target(mat, image):
    node = mat.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    for n in mat.node_tree.nodes:
        n.select = False
    node.select = True
    mat.node_tree.nodes.active = node


def bake(obj, source, channel, image):
    mat = source.copy()
    trees = own_trees(mat)
    fix_ray_context(trees, SEEN['through' if transmissive(trees) else 'camera'])
    out = mat.node_tree.get_output_node('CYCLES')
    if channel == 'normal' and out is not None:
        displacement_as_bump(mat.node_tree, out)
    if channel != 'normal':
        swap_shaders(trees, channel)
    if out is not None and out.inputs['Displacement'].is_linked:
        mat.node_tree.links.remove(out.inputs['Displacement'].links[0])
    add_target(mat, image)
    obj.material_slots[0].material = mat
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        if channel == 'normal':
            bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', margin=MARGIN, use_clear=True)
        else:
            bpy.ops.object.bake(type='EMIT', margin=MARGIN, use_clear=True)
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1, :, :3]
    return px


def stand_in():
    """A 2 m plane filling the uv square, for a material whose mesh has no uvs."""
    mesh = bpy.data.meshes.new('dlr_stand_in')
    bm = bmesh.new()
    bm.loops.layers.uv.new('UVMap')
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=1.0, calc_uvs=True)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def main():
    mesh_name, mat_name, out_dir, size = sys.argv[sys.argv.index('--') + 1:][:4]
    size = int(size)
    mesh = bpy.data.meshes[mesh_name] if mesh_name else stand_in()
    material = bpy.data.materials[mat_name]
    if not mesh.uv_layers:
        raise RuntimeError('the mesh has no uv map')
    keep = [i for i, m in enumerate(mesh.materials) if m == material] or [0]
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in keep], context='FACES')
    for f in bm.faces:
        f.material_index = 0
    bm.to_mesh(mesh)
    bm.free()
    for uv in mesh.uv_layers:
        uv.active_render = uv == mesh.uv_layers.active
    mesh.materials.clear()
    mesh.materials.append(material)
    obj = bpy.data.objects.new('dlr_bake', mesh)
    scene = bpy.context.scene
    scene.collection.objects.link(obj)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = SAMPLES
    scene.render.bake.margin_type = 'EXTEND'
    image = bpy.data.images.new('dlr_bake', size, size, float_buffer=True, is_data=True)
    covered = bake(obj, material, 'cover', image)[..., :1] > 0.5
    if not covered.any():
        # faces with no uv area (generated tongues: every uv at 0,0) would bake to black
        raise RuntimeError('the faces cover no texels of the uv map')
    for channel in [c for c in CHANNELS if c != 'cover'] + ['normal']:
        px = bake(obj, material, channel, image)
        if channel == 'transparency':
            px = np.where(covered, 1 - px, 0)
        np.save(os.path.join(out_dir, channel + '.npy'), px.astype(np.float16))
    open(os.path.join(out_dir, 'done'), 'w').close()


try:
    main()
except Exception:
    out = sys.argv[sys.argv.index('--') + 3]
    with open(os.path.join(out, 'error'), 'w') as f:
        f.write(traceback.format_exc())
    sys.exit(1)
