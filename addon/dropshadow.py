# SPDX-License-Identifier: GPL-3.0-or-later
"""The game's drop shadow under heroes (shadow_decal.vfx): a soft dark pool on the ground round each rig, whatever
the lights do. In game it multiplies the world under a hero by a blurred top-down silhouette; here a grid under the
rig (Geometry Nodes, so it follows the rig as it moves and animates) measures how far each point is from the rig's
lower body seen from above, and a Transparent BSDF tinted by that multiplies what's behind it, in EEVEE and Cycles.

Fitted to the game (Abrams prop on the Hideout rug, r_shadows 0, two views, ~/.cache/dlr-game/drop): darkening
STRENGTH * exp(-d / SOFTNESS) at d metres from the footprint. Stops darker at 0.3 / 0.42 / 0.6 / 0.85 / 1.25 m from
the hero's centre: game -0.25 / -0.18 / -0.13 / -0.07 / -0.03, this -0.26 / -0.17 / -0.18 / -0.08 / -0.02.
r_citadel_drop_shadow_direction 0 0 barely changes it, so the pool isn't offset.
"""
import bpy
from bpy.app.handlers import persistent

GROUP = 'Deadlock drop shadow'
MATERIAL = 'Deadlock drop shadow'
KEY = 'dlr_drop_shadow'
ATTRIBUTE = 'dlr_drop_distance'
VERSION = 3
STRENGTH = 0.2
SOFTNESS = 0.35
# the footprint: rig vertices this far above the rig's origin (legs, feet, coat hems), not arms or held props
FOOTPRINT_HEIGHT = 0.5
SIZE = 4.0
RESOLUTION = 64
# above the floor found under each grid point, so it isn't lost in it
LIFT = 0.01
# grid rays start this far above the hero's centre and look this far down
RAY_START = 1.0
RAY_LENGTH = 4.0
CENTRE_BONES = ('pelvis', 'hips', 'hip', 'root')


def node_group():
    tree = bpy.data.node_groups.get(GROUP)
    if tree is not None and tree.get('dlr_version') == VERSION:
        return tree
    if tree is None:
        tree = bpy.data.node_groups.new(GROUP, 'GeometryNodeTree')
    tree.nodes.clear()
    tree.interface.clear()
    tree['dlr_version'] = VERSION
    tree.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket('Casters', in_out='INPUT', socket_type='NodeSocketCollection')
    tree.interface.new_socket('Floor', in_out='INPUT', socket_type='NodeSocketFloat')
    tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = tree.nodes, tree.links

    def node(kind, **props):
        n = nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    inp, out = node('NodeGroupInput'), node('NodeGroupOutput')
    casters = node('GeometryNodeCollectionInfo', transform_space='RELATIVE')
    links.new(inp.outputs['Casters'], casters.inputs['Collection'])
    real = node('GeometryNodeRealizeInstances')
    links.new(casters.outputs[0], real.inputs[0])
    points = node('GeometryNodeMeshToPoints')
    links.new(real.outputs[0], points.inputs['Mesh'])
    height = node('ShaderNodeSeparateXYZ')
    links.new(node('GeometryNodeInputPosition').outputs[0], height.inputs[0])
    top = node('ShaderNodeMath', operation='ADD')
    links.new(inp.outputs['Floor'], top.inputs[0])
    top.inputs[1].default_value = FOOTPRINT_HEIGHT
    high = node('ShaderNodeMath', operation='GREATER_THAN')
    links.new(height.outputs['Z'], high.inputs[0])
    links.new(top.outputs[0], high.inputs[1])
    low = node('GeometryNodeDeleteGeometry', domain='POINT')
    links.new(points.outputs[0], low.inputs['Geometry'])
    links.new(high.outputs[0], low.inputs['Selection'])
    flat = node('GeometryNodeSetPosition')
    links.new(low.outputs[0], flat.inputs['Geometry'])
    xyz = node('ShaderNodeCombineXYZ')
    links.new(height.outputs['X'], xyz.inputs['X'])
    links.new(height.outputs['Y'], xyz.inputs['Y'])
    links.new(xyz.outputs[0], flat.inputs['Position'])

    # distance in the ground plane from each point of the grid (on the floor, see update) to the nearest
    # footprint point
    here = node('ShaderNodeSeparateXYZ')
    links.new(node('GeometryNodeInputPosition').outputs[0], here.inputs[0])
    on_ground = node('ShaderNodeCombineXYZ')
    links.new(here.outputs['X'], on_ground.inputs['X'])
    links.new(here.outputs['Y'], on_ground.inputs['Y'])
    nearest = node('GeometryNodeSampleNearest', domain='POINT')
    links.new(flat.outputs[0], nearest.inputs['Geometry'])
    links.new(on_ground.outputs[0], nearest.inputs['Sample Position'])
    sample = node('GeometryNodeSampleIndex', data_type='FLOAT_VECTOR', domain='POINT')
    links.new(flat.outputs[0], sample.inputs['Geometry'])
    links.new(node('GeometryNodeInputPosition').outputs[0], sample.inputs['Value'])
    links.new(nearest.outputs['Index'], sample.inputs['Index'])
    distance = node('ShaderNodeVectorMath', operation='DISTANCE')
    links.new(sample.outputs[0], distance.inputs[0])
    links.new(on_ground.outputs[0], distance.inputs[1])

    store = node('GeometryNodeStoreNamedAttribute', data_type='FLOAT', domain='POINT')
    links.new(inp.outputs['Geometry'], store.inputs['Geometry'])
    store.inputs['Name'].default_value = ATTRIBUTE
    links.new(distance.outputs['Value'], store.inputs['Value'])
    shade = node('GeometryNodeSetMaterial')
    links.new(store.outputs[0], shade.inputs['Geometry'])
    shade.inputs['Material'].default_value = material()
    links.new(shade.outputs[0], out.inputs['Geometry'])
    return tree


def material():
    mat = bpy.data.materials.get(MATERIAL)
    if mat is not None and mat.get('dlr_version') == VERSION:
        return mat
    if mat is None:
        mat = bpy.data.materials.new(MATERIAL)
    mat['dlr_version'] = VERSION
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    attr = nodes.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = ATTRIBUTE
    strength = nodes.new('ShaderNodeValue')
    strength.name = strength.label = 'Strength'
    strength.outputs[0].default_value = STRENGTH
    softness = nodes.new('ShaderNodeValue')
    softness.name = softness.label = 'Softness'
    softness.outputs[0].default_value = SOFTNESS

    def math(op, a, b):
        n = nodes.new('ShaderNodeMath')
        n.operation = op
        for socket, value in zip(n.inputs, (a, b)):
            if hasattr(value, 'node'):
                links.new(value, socket)
            else:
                socket.default_value = value
        return n.outputs[0]

    falloff = math('EXPONENT', math('DIVIDE', math('MULTIPLY', attr.outputs['Fac'], -1.0), softness.outputs[0]), 0.0)
    keep = math('SUBTRACT', 1.0, math('MULTIPLY', strength.outputs[0], falloff))
    tint = nodes.new('ShaderNodeCombineColor')
    for socket in tint.inputs[:3]:
        links.new(keep, socket)
    transparent = nodes.new('ShaderNodeBsdfTransparent')
    links.new(tint.outputs[0], transparent.inputs['Color'])
    output = nodes.new('ShaderNodeOutputMaterial')
    links.new(transparent.outputs[0], output.inputs['Surface'])
    mat.surface_render_method = 'BLENDED'
    mat.use_transparency_overlap = False
    return mat


def casters_collection(rig, meshes):
    """The rig's own visible meshes, in a collection of their own outside the scene (the drop shadow object can't
    be in what it reads)."""
    name = f'{rig.name} drop shadow casters'
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    present = set(coll.objects)
    for ob in meshes:
        if ob not in present:
            coll.objects.link(ob)
    for ob in present - set(meshes):
        coll.objects.unlink(ob)
    return coll


def set_input(mod, identifier, value):
    # 5.3 moved Geometry Nodes modifier inputs from ID properties to mod.properties.inputs
    props = getattr(mod, 'properties', None)
    if props is not None and hasattr(props.inputs, identifier):
        getattr(props.inputs, identifier).value = value
    else:
        mod[identifier] = value


def ensure(scene, rig_meshes):
    """A drop shadow under every rig in the scene that has none. rig_meshes: the rigs' mesh objects (riglight)."""
    by_rig = {}
    for ob in rig_meshes:
        parent = ob.parent
        while parent is not None and parent.type != 'ARMATURE':
            parent = parent.parent
        if parent is not None and not ob.hide_render:
            by_rig.setdefault(parent, []).append(ob)
    have = {ob.get(KEY) for ob in scene.objects if KEY in ob}
    if have:
        # brings older files' group and material up to this version
        node_group()
        material()
    made = 0
    for rig, meshes in by_rig.items():
        if rig.library is not None or rig.name in have:
            continue
        group = node_group()
        mesh = bpy.data.meshes.new(f'{rig.name} drop shadow')
        ob = bpy.data.objects.new(f'{rig.name} drop shadow', mesh)
        ob[KEY] = rig.name
        mod = ob.modifiers.new('Drop shadow', 'NODES')
        mod.node_group = group
        ids = {item.name: item.identifier for item in group.interface.items_tree
               if item.item_type == 'SOCKET' and item.in_out == 'INPUT'}
        set_input(mod, ids['Casters'], casters_collection(rig, meshes))
        ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = False
        ob.visible_transmission = ob.visible_volume_scatter = False
        ob.hide_select = True
        ob.display_type = 'BOUNDS'
        if hasattr(ob, 'dlr_game_mesh'):
            # the game draws its own
            ob.dlr_game_mesh = False
        home = rig.users_collection[0] if rig.users_collection else scene.collection
        home.objects.link(ob)
        made += 1
    if made:
        update(scene, force=True)
    return made


def centre(rig):
    """The hero's centre on the ground plane: its pelvis, which in-place clips move with the body while the rig's
    origin stays put."""
    bones = rig.pose.bones if rig.pose else ()
    for name in CENTRE_BONES:
        for bone in bones:
            if bone.name.lower() == name or bone.name.lower().endswith('_' + name):
                return rig.matrix_world @ bone.head
    return rig.matrix_world.translation.copy()


def floor_under(scene, depsgraph, point, skip):
    """The first surface below point that isn't one of skip (the rigs and their drop shadows), or None."""
    from mathutils import Vector
    origin, down = point.copy(), Vector((0.0, 0.0, -1.0))
    left = RAY_LENGTH
    while left > 0:
        hit, loc, _normal, _index, ob, _matrix = scene.ray_cast(depsgraph, origin, down, distance=left)
        if not hit:
            return None
        if ob.original.name not in skip:
            return loc.z
        left -= (origin.z - loc.z) + 1e-4
        origin = loc + down * 1e-4
    return None


def update(scene, force=False):
    """Lays each drop shadow's grid on the floor under its hero (scene ray casts), when the hero moved."""
    import numpy as np
    shadows = [ob for ob in scene.objects if KEY in ob and ob.library is None]
    if not shadows:
        return
    depsgraph = None
    skip = None
    for ob in shadows:
        rig = scene.objects.get(ob[KEY])
        if rig is None:
            continue
        c = centre(rig)
        key = [round(c.x, 3), round(c.y, 3), round(c.z, 3)]
        if not force and list(ob.get('dlr_drop_at', [])) == key:
            continue
        if depsgraph is None:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            skip = {o.name for o in scene.objects if o.get('dlrig_mesh') or KEY in o or
                    (o.type == 'ARMATURE' and 'dlrig' in o)}
        n = RESOLUTION
        xs = np.linspace(-SIZE / 2, SIZE / 2, n)
        start = c.z + RAY_START
        ground = floor_under(scene, depsgraph, c.copy() + type(c)((0, 0, RAY_START)), skip)
        ground = c.z - 1.0 if ground is None else ground
        verts = []
        for y in xs:
            for x in xs:
                z = floor_under(scene, depsgraph, type(c)((c.x + x, c.y + y, start)), skip)
                verts.append((c.x + x, c.y + y, (ground if z is None else z) + LIFT))
        faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
                 for j in range(n - 1) for i in range(n - 1)]
        mesh = ob.data
        mesh.clear_geometry()
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        ob['dlr_drop_at'] = key
        mod = next((m for m in ob.modifiers if m.type == 'NODES'), None)
        if mod is not None:
            ids = {item.name: item.identifier for item in mod.node_group.interface.items_tree
                   if item.item_type == 'SOCKET' and item.in_out == 'INPUT'}
            set_input(mod, ids['Floor'], ground)


def _update_later():
    update(bpy.context.scene)


@persistent
def on_frame(scene, _depsgraph=None):
    update(scene)


@persistent
def on_depsgraph(scene, depsgraph):
    """A rig moved or was posed: lay its drop shadow again, from a timer (handlers shouldn't edit data)."""
    if not any(KEY in ob for ob in scene.objects):
        return
    for u in depsgraph.updates:
        ob = u.id.original if isinstance(u.id, bpy.types.Object) else None
        if ob is not None and ob.type == 'ARMATURE' and 'dlrig' in ob and (u.is_updated_transform or u.is_updated_geometry):
            if not bpy.app.timers.is_registered(_update_later):
                bpy.app.timers.register(_update_later, first_interval=0.1)
            return


def register():
    bpy.app.handlers.frame_change_post.append(on_frame)
    bpy.app.handlers.depsgraph_update_post.append(on_depsgraph)


def unregister():
    for handlers, fn in ((bpy.app.handlers.frame_change_post, on_frame),
                         (bpy.app.handlers.depsgraph_update_post, on_depsgraph)):
        if fn in handlers:
            handlers.remove(fn)
    if bpy.app.timers.is_registered(_update_later):
        bpy.app.timers.unregister(_update_later)
