"""The map's baked lighting, fog and sky in Blender (used by map_import.py). The maths follows ValveResourceFormat's
renderer (Renderer/Shaders/common/lighting.slang, lighting.lpv.slang and fog.slang, MIT licence).

Baked light: lightmapped surfaces (lightmap version 8.3 to 8.5) store it as linear second order spherical harmonics:
an HDR DC texture and, per colour channel (8.3, 8.4) or once for the luminance (8.5), a texture with the packed
linear band. Everything else (props) is lit by light probe volumes, ambient cubes in a 3D atlas; those are sampled
per vertex at build time into the _PROBE_LIGHT attribute. Either way the material gets albedo * irradiance as
emission, added to its Principled BSDF so lights added in Blender still light it.

Fog: the map's cubemap fog (towards a blurred sky in the view direction) and gradient fog, by distance from the
camera and height, mixed over each map material for camera rays.
"""
import glob
import importlib
import math
import os

import bpy
import numpy as np
from mathutils import Vector

GROUP = 'Deadlock baked light'
FOG_GROUP = 'Deadlock fog'
PROBE_ATTR = '_PROBE_LIGHT'
# addon/look.py reads this pass
BLOOM_AOV = 'dl_bloom'
SQRT3 = math.sqrt(3)
ZONAL = 0.25 * math.sqrt(5 / (16 * math.pi))
UNIT = 0.0254
# Source2Viewer writes cubemaps as equirectangular images whose centre is Source +X, Blender -Y
SKY_ROTATION = (0.0, 0.0, -math.pi / 2)


class Graph:
    def __init__(self, tree):
        self.nodes, self.links = tree.nodes, tree.links

    # every change to a node tree makes Blender update the whole tree, so the cost of building a graph grows with its
    # size squared; settings that are already right are left alone
    def put(self, socket, value):
        if hasattr(value, 'node'):
            self.links.new(value, socket)
            return
        current = socket.default_value
        if (tuple(current) != tuple(value)) if hasattr(current, '__len__') else current != value:
            socket.default_value = value

    def node(self, kind, **props):
        n = self.nodes.new(kind)
        for k, v in props.items():
            if getattr(n, k) != v:
                setattr(n, k, v)
        return n

    def call(self, tree, *args):
        """A node of a shared group (node_group) on the args; its output sockets."""
        n = self.node('ShaderNodeGroup', node_tree=tree)
        for socket, value in zip(n.inputs, args):
            self.put(socket, value)
        return n.outputs

    def math(self, op, a, b=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def vec(self, op, a, b=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[3] if op == 'SCALE' else n.inputs[1], b)
        return n.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH') else 'Vector']

    def split(self, v):
        n = self.node('ShaderNodeSeparateXYZ')
        self.put(n.inputs[0], v)
        return n.outputs

    def combine(self, x, y, z):
        n = self.node('ShaderNodeCombineXYZ')
        for s, v in zip(n.inputs, (x, y, z)):
            self.put(s, v)
        return n.outputs[0]

    def mix(self, op, a, b, factor=1.0):
        n = self.node('ShaderNodeMix', data_type='RGBA', blend_type=op)
        self.put(n.inputs['Factor'], factor)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return n.outputs[2]

    def image(self, img, vector):
        n = self.node('ShaderNodeTexImage', image=img, interpolation='Linear', extension='EXTEND')
        if vector is not None:
            self.put(n.inputs['Vector'], vector)
        return n.outputs['Color']

    def attribute(self, name, output='Vector'):
        return self.node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name=name).outputs[output]


def sibling(name):
    """A tools/ module importing this one (imported late to avoid the cycle), as a script or in the add-on's
    package."""
    return importlib.import_module(f'{__package__}.{name}' if __package__ else name)


def node_group(name, inputs, outputs, build):
    """A shader node group made once and shared by every material that calls it, for graphs that would otherwise
    be built over and over into each material (see Graph.put). inputs and outputs are (name, socket kind) pairs
    ('Float', 'Vector', 'Color'); build(g, *input sockets) returns the output sockets or values."""
    tree = bpy.data.node_groups.get(name)
    if tree is not None:
        return tree
    tree = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    for socket_name, kind in inputs:
        tree.interface.new_socket(socket_name, in_out='INPUT', socket_type='NodeSocket' + kind)
    for socket_name, kind in outputs:
        tree.interface.new_socket(socket_name, in_out='OUTPUT', socket_type='NodeSocket' + kind)
    g = Graph(tree)
    group_in = g.node('NodeGroupInput').outputs
    group_out = g.node('NodeGroupOutput').inputs
    for socket, value in zip(group_out, build(g, *(group_in[n] for n, _ in inputs))):
        g.put(socket, value)
    return tree


_images = {}


def cached_image(path, colorspace='Non-Color', alpha_mode=None):
    """An image file loaded once for the whole import: images.load(check_existing) looks through every image and
    setting the colour space reloads it, which cost Midtown's ~4,000 layer textures over a minute."""
    key = (os.path.abspath(path), colorspace, alpha_mode)
    img = _images.get(key)
    if img is None:
        img = bpy.data.images.load(path, check_existing=True)
        if img.colorspace_settings.name != colorspace:
            img.colorspace_settings.name = colorspace
        if alpha_mode and img.alpha_mode != alpha_mode:
            img.alpha_mode = alpha_mode
        _images[key] = img
    return img


def load_image(path):
    return cached_image(path)


def band_in_blender_axes(g, packed):
    """Unpacks a packed linear band to a direction in Blender's axes, without the DC and sqrt(3).

    The renderer turns the unpacked band u into Source's world axes as (-u.z, -u.x, u.y); the glTF import puts
    Source (x, y, z) at Blender (y, -x, z)."""
    u = g.split(g.vec('SUBTRACT', g.vec('SCALE', packed, 2.0), (1, 1, 1)))
    return g.combine(g.math('MULTIPLY', u[0], -1), u[2], u[1])


def sh_factor(g, w, normal):
    """EvaluateLightmapSH / DC for one channel whose band direction (over DC and sqrt 3) is w."""
    length = g.vec('LENGTH', w)
    axis = g.vec('SCALE', w, g.math('DIVIDE', 1.0, g.math('MAXIMUM', length, 1e-5)))
    ratio = g.math('MULTIPLY', length, SQRT3)
    linear = g.math('DIVIDE', g.math('ADD', 0.886227,
                                     g.math('MULTIPLY', g.vec('DOT_PRODUCT', w, normal), 1.023328 * SQRT3)), math.pi)
    cos = g.vec('DOT_PRODUCT', axis, normal)
    zonal = g.math('MULTIPLY', g.math('MULTIPLY', ratio, g.math('ADD', 0.08, g.math('MULTIPLY', ratio, 0.6))), ZONAL)
    zonal = g.math('MULTIPLY', zonal, g.math('SUBTRACT', g.math('MULTIPLY', g.math('MULTIPLY', cos, cos), 3), 1))
    return g.math('MAXIMUM', 0.0, g.math('ADD', linear, zonal))


def specular_color(g, albedo, metallic):
    """The game's F0: mix(0.04, albedo, metalness), faded out on near black albedo."""
    f0 = g.vec('ADD', (0.04, 0.04, 0.04), g.vec('SCALE', g.vec('SUBTRACT', albedo, (0.04, 0.04, 0.04)), metallic))
    c = g.split(albedo)
    peak = g.math('MAXIMUM', c[0], g.math('MAXIMUM', c[1], c[2]))
    return g.vec('SCALE', f0, g.math('MULTIPLY', peak, 25.0, clamp=True))


def lightmap_reflection_weight(g, rough, metallic):
    """How much a lightmapped surface reflects its lightmap instead of the cubemaps: none below roughness 0.2, all
    from 0.3, none on metals (deferred_lighting.vfx; the range is a CPU constant, VRF's
    LightmapReflectionRoughnessRange)."""
    ramp = g.math('MULTIPLY_ADD', rough, 10.0, clamp=True)
    g.put(ramp.node.inputs[2], -2.0)
    return g.math('MULTIPLY', ramp, g.math('SUBTRACT', 1.0, metallic))


def dominant_reflection(g, normal, rough):
    """deferred_lighting.vfx: mix(N, reflect(view ray, N), s (sqrt s + r^2)) with s = 1 - r^2, not normalized."""
    ray = g.vec('SCALE', g.node('ShaderNodeNewGeometry').outputs['Incoming'], -1.0)
    r2 = g.math('MULTIPLY', rough, rough)
    s = g.math('SUBTRACT', 1.0, r2, clamp=True)
    t = g.math('MULTIPLY', s, g.math('ADD', g.math('SQRT', s), r2))
    reflected = g.vec('REFLECT', ray, normal)
    return g.vec('ADD', normal, g.vec('SCALE', g.vec('SUBTRACT', reflected, normal), t))


def add_env_specular(g, reflections, albedo, metallic, roughness, normal, irradiance, diffuse, lightmap=None):
    """The game's indirect specular on top of a baked diffuse: the cubemaps through the split sum, scaled by the env
    map normalization (the irradiance's luminance over what the cubemaps saw, at most 1), plus the
    multiple scattering lit by the irradiance; the diffuse loses the energy both take. Returns the sum.

    lightmap(direction) -> the lightmap's irradiance around a direction, and its weight (0 off lightmaps): rough
    lightmapped surfaces reflect that, at the dominant reflection direction, in place of the cubemaps."""
    rough = g.math('MAXIMUM', roughness, 0.05)
    node = g.node('ShaderNodeGroup', node_tree=reflections)
    for name, value in (('Normal', normal), ('Roughness', rough),
                        ('Specular Color', specular_color(g, albedo, metallic))):
        g.put(node.inputs[name], value)
    single, multi = node.outputs['Single Scatter'], node.outputs['Multi Scatter']
    luma = g.vec('DOT_PRODUCT', irradiance, (0.2125, 0.7154, 0.0721))
    radiance, baked = node.outputs['Radiance'], node.outputs['Baked Luma']
    if lightmap is not None:
        seen, on_lightmap = lightmap(dominant_reflection(g, normal, rough))
        weight = g.math('MULTIPLY', lightmap_reflection_weight(g, rough, metallic), on_lightmap)
        radiance = g.mix('MIX', radiance, seen, weight)
        seen_luma = g.vec('DOT_PRODUCT', seen, (0.2125, 0.7154, 0.0721))
        baked = g.math('ADD', baked, g.math('MULTIPLY', g.math('SUBTRACT', seen_luma, baked), weight))
    # only darkens: citadel's gameinfo.gi sets lb_cubemap_normalization_max 1 ("Disable Cubemap Brightening") over
    # the engine's 32, which would let rough surfaces brighten their reflections up to 32x
    norm = g.math('MINIMUM', g.math('DIVIDE', luma, g.math('MAXIMUM', baked, 1e-6)), 1.0)
    # no cubemap baked here: the game skips the division
    norm = g.math('ADD', g.math('MULTIPLY', norm, g.math('GREATER_THAN', baked, 0.0)),
                  g.math('LESS_THAN', baked, 1e-9))
    specular = g.vec('ADD', g.vec('MULTIPLY', g.vec('SCALE', radiance, norm), single),
                     g.vec('MULTIPLY', multi, irradiance))
    keep = g.vec('MAXIMUM', g.vec('SUBTRACT', (1.0, 1.0, 1.0), g.vec('ADD', single, multi)), (0.0, 0.0, 0.0))
    return g.vec('ADD', g.vec('MULTIPLY', diffuse, keep), specular)


def baked_light_group(dc_path=None, band_paths=(), reflections=None):
    """Node group: Base Color, Alpha, Normal, Roughness, Metallic -> Emission (albedo * the baked irradiance: the
    lightmap's on lightmapped surfaces, the light probes' elsewhere; with the reflections group, plus the game's
    cubemap specular)."""
    tree = bpy.data.node_groups.new(GROUP, 'ShaderNodeTree')
    for name, kind in (('Base Color', 'NodeSocketColor'), ('Alpha', 'NodeSocketFloat'),
                       ('Normal', 'NodeSocketVector'), ('Roughness', 'NodeSocketFloat'),
                       ('Metallic', 'NodeSocketFloat')):
        tree.interface.new_socket(name=name, in_out='INPUT', socket_type=kind)
    tree.interface.new_socket(name='Emission', in_out='OUTPUT', socket_type='NodeSocketColor')
    g = Graph(tree)
    inp, out = g.node('NodeGroupInput'), g.node('NodeGroupOutput')

    # missing attributes read as zero: _LIGHTMAP_UV.z is 1 only on lightmapped surfaces, _PROBE_LIGHT only on the rest
    irradiance = g.attribute(PROBE_ATTR, 'Color')
    lightmap_at = None
    if dc_path:
        uvw = g.split(g.attribute('_LIGHTMAP_UV'))
        uv = g.combine(uvw[0], uvw[1], 0.0)
        normal = g.vec('NORMALIZE', inp.outputs['Normal'])
        dc = g.split(g.image(load_image(dc_path), uv))
        bands = [band_in_blender_axes(g, g.image(load_image(p), uv)) for p in band_paths]

        def evaluate(direction):
            if len(bands) == 1:
                f = sh_factor(g, bands[0], direction)
                return g.combine(*(g.math('MULTIPLY', dc[i], f) for i in range(3)))
            # 8.3/8.4: one band per channel; the zonal axis is their luminance-weighted sum, which this
            # approximates with each channel's own axis
            return g.combine(*(g.math('MULTIPLY', dc[i], sh_factor(g, bands[i], direction)) for i in range(3)))

        def lightmap_at(direction):
            return evaluate(direction), uvw[2]
        irradiance = g.vec('ADD', irradiance, g.vec('SCALE', evaluate(normal), uvw[2]))

    strength = g.node('ShaderNodeValue', label='Baked light strength', name='Strength')
    strength.outputs[0].default_value = 1.0
    scale = g.math('MULTIPLY', inp.outputs['Alpha'], strength.outputs[0])
    albedo_light = g.mix('MULTIPLY', inp.outputs['Base Color'], irradiance)
    if reflections is not None:
        metallic = inp.outputs['Metallic']
        diffuse_albedo = g.vec('SCALE', inp.outputs['Base Color'], g.math('SUBTRACT', 1.0, metallic))
        albedo_light = add_env_specular(g, reflections, inp.outputs['Base Color'], metallic,
                                        inp.outputs['Roughness'], g.vec('NORMALIZE', inp.outputs['Normal']),
                                        irradiance, g.vec('MULTIPLY', diffuse_albedo, irradiance), lightmap_at)
    # camera rays only: Cycles would light the map and rigs a second time with it (it is already the light the
    # surface got, bounces included); EEVEE doesn't
    scale = g.math('MULTIPLY', scale, g.node('ShaderNodeLightPath').outputs['Is Camera Ray'])
    g.links.new(g.vec('SCALE', albedo_light, scale), out.inputs['Emission'])
    return tree


def hero_light_group(probes, reflections=None, exposure=0.0):
    """baked_light_group's counterpart for the map's NPR props (the Hideout's armchair, tape player, crystal ball),
    which the game lights like heroes. exposure: the map's, in stops."""
    map_probes = sibling('map_probes')
    faces = map_probes.probe_group(faces=True, name='Deadlock map probe faces', **map_probes.probe_params(probes))
    tree = bpy.data.node_groups.new(f'{GROUP} (hero)', 'ShaderNodeTree')
    sibling('npr_light').build_hero_group(tree, faces, reflections)
    tree.nodes['Tonemap scale'].outputs[0].default_value = 2.0 ** exposure
    return tree


def uses_hero_light(mat):
    return bool(vmat_params(mat)[0].get('F_USE_NPR_LIGHTING'))


def source_of(socket):
    return socket.links[0].from_socket if socket.is_linked else None


OUTPUT_STAND_IN = 'Deadlock output stand-in'


def material_output(mat):
    """The active Material Output, or its stand-in while detach_outputs has it."""
    if not mat or not mat.use_nodes:
        return None
    nodes = mat.node_tree.nodes
    return nodes.get(OUTPUT_STAND_IN) or next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output),
                                              None)


# Any edit to a material whose Material Output has something linked into it makes Blender rescan every node of every
# node tree in the file (its group users lookup), ~1 ms per edit on Midtown; a group node in its place is no output, so
# edits upstream of it don't. Measured in Blender 5.3: link 420 us -> 14 us with 2000 materials of 60 nodes.
def detach_outputs(mats):
    """Moves the links into each material's output onto a stand-in group node with the same inputs, which
    material_output returns until attach_outputs puts them back."""
    def build(g, *inputs):
        return []
    group = node_group(OUTPUT_STAND_IN, [('Surface', 'Shader'), ('Volume', 'Shader'), ('Displacement', 'Vector'),
                                         ('Thickness', 'Float')], [], build)
    for mat in mats:
        output = material_output(mat)
        if output is None or output.name == OUTPUT_STAND_IN:
            continue
        links = mat.node_tree.links
        stand_in = mat.node_tree.nodes.new('ShaderNodeGroup')
        stand_in.node_tree = group
        stand_in.name = OUTPUT_STAND_IN
        stand_in['dlr_output'] = output.name
        stand_in.location = output.location
        sources = [(socket.name, source_of(socket)) for socket in output.inputs if socket.is_linked]
        for socket in output.inputs:
            for link in list(socket.links):
                links.remove(link)
        for name, source in sources:
            links.new(source, stand_in.inputs[name])


def attach_outputs(mats):
    for mat in mats:
        nodes = mat.node_tree.nodes if mat and mat.use_nodes else {}
        stand_in = nodes.get(OUTPUT_STAND_IN)
        if stand_in is None:
            continue
        output = nodes[stand_in['dlr_output']]
        for socket in stand_in.inputs:
            if socket.is_linked:
                mat.node_tree.links.new(source_of(socket), output.inputs[socket.name])
        nodes.remove(stand_in)


def surface_bsdf(mat):
    """The output, its surface socket and the Principled BSDF under it (first input of any Add Shaders above it),
    or Nones."""
    output = material_output(mat)
    surface = source_of(output.inputs['Surface']) if output else None
    node = surface.node if surface else None
    while node is not None and node.type == 'ADD_SHADER':
        node = source_of(node.inputs[0]).node if node.inputs[0].is_linked else None
    if node is None or node.type != 'BSDF_PRINCIPLED':
        return None, None, None
    return output, surface, node


def add_baked_light(mat, group):
    """Adds the group's emission to a material made of one Principled BSDF. False if it isn't."""
    output, surface, bsdf = surface_bsdf(mat)
    if bsdf is None:
        return False
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    node = nodes.new('ShaderNodeGroup')
    node.node_tree = group
    node.location = bsdf.location.x, bsdf.location.y - 700
    for name in ('Base Color', 'Alpha', 'Roughness', 'Metallic'):
        if name not in node.inputs:
            continue
        src = source_of(bsdf.inputs[name])
        if src:
            links.new(src, node.inputs[name])
        else:
            node.inputs[name].default_value = bsdf.inputs[name].default_value
    normal = source_of(bsdf.inputs['Normal'])
    if normal is None:
        normal = nodes.new('ShaderNodeNewGeometry').outputs['Normal']
    links.new(normal, node.inputs['Normal'])
    if 'Rim Mask' in node.inputs:
        npr = sibling('npr_light')
        occlusion = npr.occlusion_source(mat)
        if occlusion:
            links.new(occlusion, node.inputs['Occlusion'])
        rim, transmissive, no_rough_spec = npr.npr_inputs(mat)
        node.inputs['Rim Mask'].default_value = rim
        node.inputs['Transmissive'].default_value = (*transmissive, 1.0)
        node.inputs['No Rough Specular'].default_value = no_rough_spec
    emission = nodes.new('ShaderNodeEmission')
    links.new(node.outputs['Emission'], emission.inputs['Color'])
    add = nodes.new('ShaderNodeAddShader')
    links.new(surface, add.inputs[0])
    links.new(emission.outputs[0], add.inputs[1])
    links.new(add.outputs[0], output.inputs['Surface'])
    emission.location = node.location.x + 250, node.location.y
    add.location = output.location.x, output.location.y - 200
    bloom = bloom_input(mat)
    if bloom is not None:
        alpha = source_of(bsdf.inputs['Alpha'])
        if alpha:
            links.new(alpha, bloom.node.inputs['Alpha'])
        else:
            bloom.node.inputs['Alpha'].default_value = bsdf.inputs['Alpha'].default_value
    # the material's own glow (self-illum, lit windows) for camera rays only too: the lightmap has its light already
    strength = bsdf.inputs['Emission Strength']
    if strength.is_linked or strength.default_value != 0:
        g = Graph(mat.node_tree)
        g.put(strength, g.math('MULTIPLY', source_of(strength) or strength.default_value,
                               g.node('ShaderNodeLightPath').outputs['Is Camera Ray']))
    return True


def vmat_dict(mat):
    """The game material, from Source2Viewer's glTF extras (--gltf_export_extras)."""
    vmat = mat.get('vmat') if mat else None
    if vmat is None:
        return {}
    return vmat.to_dict() if hasattr(vmat, 'to_dict') else dict(vmat)


def vmat_params(mat):
    get = vmat_dict(mat)
    return dict(get.get('IntParams') or {}), dict(get.get('FloatParams') or {})


def is_environment(mat):
    return str(vmat_dict(mat).get('ShaderName', '')).startswith('environment_')


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def reads_paint(tree, seen=None):
    """Whether a node tree (or a group in it) reads the 'Color' vertex colour."""
    seen = set() if seen is None else seen
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.type == 'VERTEX_COLOR' and n.layer_name == 'Color' or \
                n.type == 'ATTRIBUTE' and n.attribute_name == 'Color':
            return True
        if n.type == 'GROUP' and reads_paint(n.node_tree, seen):
            return True
    return False


def decode_paint(objects):
    """Source2Viewer writes the vertex paint as stored (sRGB bytes) and Blender reads it as linear; the game's
    shaders decode it, and Deadlock's environment_* shaders fade it to white by its alpha (unpainted vertices are
    all zero). Meshes without paint get white, as the game reads a missing vertex colour stream; Blender reads a
    missing attribute as black (rebatched cells of unpainted meshes have none). Returns the number of meshes
    changed."""
    count = 0
    reads = {}
    for ob in objects:
        attr = ob.data.color_attributes.get('Color')
        mats = [s.material for s in ob.material_slots if s.material]
        if not mats:
            continue
        if attr is None:
            for m in mats:
                if m.name not in reads:
                    reads[m.name] = reads_paint(m.node_tree)
            if any(reads[m.name] for m in mats):
                white = ob.data.color_attributes.new('Color', 'BYTE_COLOR', 'POINT')
                white.data.foreach_set('color', np.ones(len(white.data) * 4, np.float32))
                count += 1
            continue
        rgba = np.empty(len(attr.data) * 4, np.float32)
        attr.data.foreach_get('color', rgba)
        rgba = rgba.reshape(-1, 4)
        rgb = srgb_to_linear(np.clip(rgba[:, :3], 0.0, 1.0))
        if any(is_environment(m) for m in mats):
            rgb = 1.0 + (rgb - 1.0) * rgba[:, 3:4]
        rgba[:, :3] = rgb
        attr.data.foreach_set('color', rgba.reshape(-1))
        count += 1
    return count


def param(params, name, default):
    """Layered shaders number their parameters (g_flSelfIllumScale1); the first one found."""
    for key in (name, name + '1', name + '0'):
        if key in params:
            return float(params[key])
    return default


def paint_strength(mat, ints, floats):
    """How much the vertex paint tints the first layer's albedo. Deadlock's environment_* shaders always read the
    paint, unless the layer turns it off (g_bModelTint1, g_fVertexColorStrength1); pbr only with F_VERTEX_COLOR or
    F_PAINT_VERTEX_COLORS, otherwise the stream holds other data, often black."""
    if is_environment(mat):
        if not ints.get('g_bModelTint1', 1):
            return 0.0
    elif not (ints.get('F_VERTEX_COLOR') or ints.get('F_PAINT_VERTEX_COLORS')):
        return 0.0
    return float(floats.get('g_fVertexColorStrength1', 1.0))


def set_vertex_paint(mat, bsdf, strength):
    """The glTF import multiplies the base colour by COLOR_0 fully; the game by the paint strength."""
    mix, _ = paint_mix(bsdf)
    if mix is not None and not mix.inputs['Factor'].is_linked:
        mix.inputs['Factor'].default_value = min(max(strength, 0.0), 1.0)


LUMINANCE_WEIGHTS = np.array([0.2125, 0.7154, 0.0721])
LUMINANCE = LUMINANCE_WEIGHTS / np.linalg.norm(LUMINANCE_WEIGHTS)
TINT_STRENGTH = 0.85
TINTED_SHADERS = ('pbr.vfx', 'environment_layer.vfx', 'environment_blend.vfx')
CORRECTED_SHADERS = TINTED_SHADERS + ('environment_parallax_layered.vfx',)


def _translate(v):
    m = np.eye(4)
    m[3, :3] = v
    return m


def _scale(v):
    return np.diag(list(np.broadcast_to(v, 3)) + [1.0])


def _luminance_rotation():
    """System.Numerics CreateFromAxisAngle (row vectors), taking the luminance axis onto Z."""
    cross = np.cross(LUMINANCE, (0, 0, 1))
    angle = math.atan2(np.linalg.norm(cross), LUMINANCE[2])
    x, y, z = cross / np.linalg.norm(cross)
    s, c = math.sin(angle), math.cos(angle)
    m = np.eye(4)
    m[:3, :3] = [[x * x + c * (1 - x * x), x * y - c * x * y + s * z, x * z - c * x * z - s * y],
                 [x * y - c * x * y - s * z, y * y + c * (1 - y * y), y * z - c * y * z + s * x],
                 [x * z - c * x * z + s * y, y * z - c * y * z - s * x, z * z + c * (1 - z * z)]]
    return m


def color_correct_matrix(csb, average):
    """VfxEvalFunctions.MatrixColorCorrect2, for row vectors [r, g, b, 1] @ M: contrast around the texture's
    average colour, brightness, then saturation around the luminance axis."""
    r = _luminance_rotation()
    return (_translate(-np.asarray(average)) @ _scale(csb[0]) @ _translate(average) @ _scale(csb[2])
            @ _scale(LUMINANCE) @ r @ _scale((csb[1], csb[1], 1.0)) @ r.T @ _scale(1 / LUMINANCE))


def color_tint_matrix(rgb, mode):
    """VfxEvalFunctions.MatrixColorTint3: 0 multiply, 1 keep luminance, 2 mod2x. rgb is linear."""
    rgb = np.asarray(rgb, float)
    if mode == 2:
        return _scale(rgb * 2)
    if mode != 1:
        return _scale(rgb)
    sat = 0.0 if rgb.max() == 0 else (rgb.max() - rgb.min()) / rgb.max()
    r = _luminance_rotation()
    to_lum = _scale(LUMINANCE) @ r
    gray = np.append(rgb, 1.0) @ to_lum
    keep = 1 - sat * sat * TINT_STRENGTH
    return (to_lum @ _translate((-gray[0], -gray[1], 0)) @ _scale((1 - sat, 1 - sat, keep))
            @ _translate((gray[0], gray[1], (1 - keep) * gray[2])) @ r.T @ _scale(1 / LUMINANCE))


_average_colors = {}
_file_means = {}


def _file_key(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return os.path.abspath(path), st.st_mtime_ns, st.st_size


def _file_mean(path):
    """Per-channel mean (RGB, 0-1, as stored) of an 8-bit image file, or None for anything else. Exact integer sums,
    and OpenImageIO releases the GIL while it decodes, so a thread pool reads them side by side."""
    try:
        import OpenImageIO as oiio
        config = oiio.ImageSpec()
        # Blender's byte pixels are straight alpha: without this OIIO premultiplies PNGs
        config.attribute('oiio:UnassociatedAlpha', 1)
        inp = oiio.ImageInput.open(path, config)
        if inp is None:
            return None
        try:
            spec = inp.spec()
            if spec.format != oiio.UINT8 or spec.depth > 1 or not spec.width * spec.height:
                return None
            channels = min(spec.nchannels, 3)
            px = inp.read_image(0, 0, 0, channels, 'uint8')
        finally:
            inp.close()
    except Exception:
        return None
    if px is None:
        return None
    texels = px.reshape(-1, channels)
    sums = texels.sum(0, dtype=np.uint64) / (255.0 * len(texels))
    return sums[:3] if len(sums) >= 3 else np.repeat(sums[:1], 3)


def prefetch_average_colors(paths):
    """Starts reading the means of the image files average_color will ask for: decoding them one by one in Blender
    was over a third of Midtown's material stage."""
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1))
    for path in paths:
        key = _file_key(path)
        if key and key not in _file_means:
            _file_means[key] = pool.submit(_file_mean, key[0])
    pool.shutdown(wait=False)


def colour_texture_files(mats, layer_textures):
    """The files average_color may read for these materials: their sRGB images and the g_tColor* layer textures."""
    files = set()
    for mat in mats:
        if mat.node_tree:
            files.update(_image_file(n.image) for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image
                         and n.image.colorspace_settings.name == 'sRGB')
        textures = vmat_dict(mat).get('TextureParams') or {}
        files.update(layer_textures.get(path) for key, path in dict(textures).items() if key.startswith('g_tColor'))
    files.discard(None)
    return sorted(files)


def _image_file(img):
    if img.source != 'FILE' or img.packed_file or img.library:
        return None
    return bpy.path.abspath(img.filepath)


def _blender_mean(img):
    px = np.empty(img.size[0] * img.size[1] * img.channels, np.float32)
    img.pixels.foreach_get(px)
    # the decoded pixels would otherwise stay in memory for the rest of the import
    img.buffers_free()
    texels = px.reshape(-1, img.channels)
    # einsum sums the columns several times faster than mean(0); a float32 running sum stalls on big textures
    # (a 2048x2048 one came out 0.82 for a 0.87 mean)
    sums = np.einsum('ij->j', texels, dtype=np.float64) / len(texels) if len(texels) else np.ones(img.channels)
    return sums[:3] if img.channels >= 3 else np.repeat(sums[:1], 3)


def average_color(img):
    """Linear mean of an image, standing in for the vtex reflectivity the game pivots contrast around."""
    if img is None:
        return np.ones(3)
    if img.name not in _average_colors:
        path = _image_file(img)
        key = _file_key(path) if path else None
        found = _file_means.get(key) if key else None
        mean = found.result() if found is not None else _file_mean(path) if key else None
        if mean is None:
            mean = _blender_mean(img)
            float_pixels = img.is_float
        else:
            # only 8-bit files get here, which Blender loads as byte images
            float_pixels = False
        if img.colorspace_settings.name == 'sRGB' and not float_pixels:
            mean = srgb_to_linear(mean)
        _average_colors[img.name] = mean
    return _average_colors[img.name]


def is_identity(m):
    return np.allclose(m, np.eye(4), atol=1e-4)


def image_node(socket):
    """The image texture a colour comes from, through the glTF import's multiplies."""
    while socket is not None:
        node = socket.node
        if node.type == 'TEX_IMAGE':
            return node
        if node.type != 'MIX':
            return None
        linked = [s for s in node.inputs if s.enabled and s.type == 'RGBA' and s.is_linked]
        socket = source_of(linked[0]) if linked else None
    return None


def paint_mix(bsdf):
    """The glTF import's multiply by COLOR_0 and the socket of the colour it tints, or (None, None)."""
    mix = source_of(bsdf.inputs['Base Color'])
    while mix is not None and mix.node.type == 'MIX' and mix.node.blend_type == 'MULTIPLY':
        inputs = [s for s in mix.node.inputs if s.enabled and s.type == 'RGBA' and s.is_linked]
        paint = [s for s in inputs if s.links[0].from_node.type in ('VERTEX_COLOR', 'ATTRIBUTE')]
        if paint:
            other = [s for s in inputs if s not in paint]
            return mix.node, (other[0] if other else None)
        # the object tint's multiply is over the paint's
        mix = source_of(inputs[0]) if inputs else None
    return None, None


def transform_color(g, color, m):
    """[color, 1] @ m as nodes."""
    def build(g, color, r, gr, b, offset):
        o = g.split(offset)
        return [g.combine(*(g.math('ADD', g.vec('DOT_PRODUCT', color, col), o[j]) for j, col in enumerate((r, gr, b))))]
    tree = node_group('Deadlock colour transform', [('Color', 'Vector'), ('R', 'Vector'), ('G', 'Vector'),
                                                    ('B', 'Vector'), ('Offset', 'Vector')], [('Color', 'Vector')], build)
    return g.call(tree, color, *(tuple(float(x) for x in m[:3, j]) for j in range(3)),
                  tuple(float(x) for x in m[3, :3]))[0]


def tint_mask(g, alpha, contrast, brightness):
    """The layer tint mask from the colour's alpha (g_vLayerTintMaskContrastBrightness)."""
    def build(g, alpha, offset, contrast):
        return [g.math('ADD', g.math('MULTIPLY', g.math('ADD', alpha, offset), contrast), 0.5, clamp=True)]
    tree = node_group('Deadlock tint mask', [('Alpha', 'Float'), ('Offset', 'Float'), ('Contrast', 'Float')],
                      [('Mask', 'Float')], build)
    return g.call(tree, alpha, brightness - 0.5, contrast)[0]


def ensure_paint_mix(mat, bsdf):
    """Gives a material without the glTF import's paint multiply one that does nothing (factor 0), and one without
    an object tint multiply a white one, so that painted, unpainted, tinted and untinted materials share a node
    structure. Returns (paint mix or None when the base colour has no chain to put it in, whether it was added)."""
    g = Graph(mat.node_tree)
    top = source_of(bsdf.inputs['Base Color'])
    if top is None:
        return None, False
    if not (top.node.type == 'MIX' and top.node.blend_type == 'MULTIPLY' and not top.node.inputs[7].is_linked):
        top = g.mix('MULTIPLY', top, (1.0, 1.0, 1.0, 1.0))
        g.links.new(top, bsdf.inputs['Base Color'])
    mix, _ = paint_mix(bsdf)
    if mix is not None:
        return mix, False
    tint = top.node
    below = source_of(tint.inputs[6])
    if below is None:
        return None, False
    mix = g.mix('MULTIPLY', below, g.attribute('Color', 'Color'), 0.0).node
    g.links.new(mix.outputs[2], tint.inputs[6])
    return mix, True


def apply_albedo_correction(mat, bsdf, ints, floats, strength):
    """The first layer's colour correction and tint (g_vAlbedoContrastSaturationBrightness1, g_vColorTint1),
    which the glTF export drops, as the game's GetCitadelAlbedo / SampleLayer apply them: correct, then tint by
    the tint mask, then the vertex paint by the tint mask too. The mask is the colour texture's alpha on
    environment shaders; pbr keeps it in a texture the export doesn't have, so it counts as 1 there.
    Built even where it changes nothing (identity matrices, flags off as factors): EEVEE compiles one shader per
    node structure, and on Midtown each costs ~15 MB and compile time. Returns whether it built."""
    vmat = vmat_dict(mat)
    shader = str(vmat.get('ShaderName', ''))
    if shader not in CORRECTED_SHADERS:
        return False
    vectors = dict(vmat.get('VectorParams') or {})
    if ensure_paint_mix(mat, bsdf)[1]:
        # no mesh with this material has paint
        strength = 0.0
    mix, albedo = paint_mix(bsdf)
    if albedo is None or (mix is not None and ints.get('g_bApplyTintToVertexColors')):
        albedo = bsdf.inputs['Base Color']
    source = source_of(albedo)
    if source is None:
        return False
    image = image_node(source)
    csb = list(vectors.get('g_vAlbedoContrastSaturationBrightness1') or (1, 1, 1))[:3]
    correct = color_correct_matrix(csb, average_color(image.image if image else None))
    tint = np.eye(4)
    if shader in TINTED_SHADERS:
        rgb = srgb_to_linear(np.asarray(list(vectors.get('g_vColorTint1') or (1, 1, 1))[:3], float))
        tint = color_tint_matrix(rgb, int(ints.get('g_nTextureColorTintMode1', 0)))

    g = Graph(mat.node_tree)
    mask = 1.0
    environment = shader.startswith('environment_')
    if environment and image and not (ints.get('F_ALPHA_TEST') or ints.get('F_TRANSLUCENT')):
        contrast, brightness = (list(vectors.get('g_vLayerTintMaskContrastBrightness1') or (1, 0)) + [0])[:2]
        mask = tint_mask(g, image.outputs['Alpha'], contrast, brightness)
    elif not environment:
        constant = vectors.get('TextureTintMask')
        mask = float(constant[0]) if constant else 1.0

    def masked(flag):
        """The mask, or 1 where the flag turns masking off; the mask is in 0..1."""
        if isinstance(mask, float):
            return mask if flag else 1.0
        return g.math('MAXIMUM', mask, 0.0 if flag else 1.0)

    color = transform_color(g, source, correct)
    color = g.mix('MIX', color, transform_color(g, color, tint), masked(ints.get('g_bMaskColorTint1', 1)))
    g.links.new(color, albedo)
    if mix is not None:
        paint = masked(ints.get('g_bMaskVertexColorTint1', 1))
        if isinstance(paint, float):
            mix.inputs['Factor'].default_value = min(max(strength * paint, 0.0), 1.0)
        else:
            g.links.new(g.math('MULTIPLY', paint, min(max(strength, 0.0), 1.0)), mix.inputs['Factor'])
    return True


def apply_overlay(mat, bsdf, floats, vectors):
    """citadel_overlay decals: the export leaves them opaque and lit by their self-illum mask. The game's opacity
    is vertex alpha * colour alpha through the colour translucency ranges, and self-illum is scaled by
    g_flSelfIllumScale (usually 0)."""
    bsdf.inputs['Emission Strength'].default_value *= param(floats, 'g_flSelfIllumScale', 0.0)
    _, albedo = paint_mix(bsdf)
    image = image_node(source_of(albedo) if albedo is not None else source_of(bsdf.inputs['Base Color']))
    if image is None or bsdf.inputs['Alpha'].is_linked:
        return
    g = Graph(mat.node_tree)
    alpha = image.outputs['Alpha']
    paint = next((n for n in mat.node_tree.nodes if n.type == 'VERTEX_COLOR'), None)
    if paint is not None:
        alpha = g.math('MULTIPLY', alpha, paint.outputs['Alpha'])
    (in_lo, in_hi), (out_lo, out_hi) = ((list(vectors.get(k) or (0, 1)) + [1])[:2] for k in
                                        ('g_vColorTranslucencyInputRange', 'g_vColorTranslucencyOutputRange'))
    span = (in_hi - in_lo) or 1.0
    alpha = g.math('MULTIPLY_ADD', g.math('DIVIDE', g.math('SUBTRACT', alpha, in_lo), span, clamp=True),
                   out_hi - out_lo)
    alpha.node.inputs[2].default_value = out_lo
    g.links.new(alpha, bsdf.inputs['Alpha'])
    image.image.alpha_mode = 'STRAIGHT'


def base_name(mat):
    """A material's name without Blender's .001 suffix."""
    name = mat.name
    return name[:-4] if len(name) > 4 and name[-4] == '.' and name[-3:].isdigit() else name


def apply_skins(objects, skins):
    """Puts the material group each entity model is shown with on its objects (the build's settings 'skins': model,
    origin in Source units, default -> skin material names), using the map's own copies of those materials.
    Returns how many material slots changed."""
    by_name = {}
    for mat in bpy.data.materials:
        by_name.setdefault(base_name(mat), mat)
    changed = 0
    for skin in skins:
        x, y, z = skin['origin']
        at = Vector((y, -x, z)) * UNIT
        # Source2Viewer 20 names an entity's root after its model path, 21 by the bare name; props carry the path
        roots = [ob for ob in objects
                 if (ob.name.startswith(skin['model'] + '_c') or ob.get('dlr_model') == skin['model'])
                 and (ob.matrix_world.translation - at).length < 0.05]
        for ob in {o for root in roots for o in [root, *root.children_recursive]}:
            for slot in ob.material_slots:
                target = slot.material and by_name.get(skin['materials'].get(base_name(slot.material)))
                if target:
                    # the mesh may be shared with instances on their default skin
                    slot.link = 'OBJECT'
                    slot.material = target
                    changed += 1
    return changed


def add_bloom_amount(mat, floats):
    """g_flOverrideBloomAmount1 as the BLOOM_AOV pass. The game writes it to the G-buffer and its bloom downsample
    (bloom_downsample.vfx, citadel) blooms those pixels by their colour times the amount, past the threshold.
    Written at 0 too (the pass's default), so materials with and without bloom share one EEVEE shader."""
    amount = max(float(floats.get('g_flOverrideBloomAmount1', 0.0)), 0.0)
    Graph(mat.node_tree).call(bloom_group(), amount)


BLOOM_GROUP = 'Deadlock bloom'


# Edits to an output node in a material (an AOV output too) rescan every node tree in the file like a linked
# Material Output (detach_outputs): ~0.9 ms each on Midtown. Inside a group they don't, and EEVEE and Cycles still
# write the AOV from there.
# Cycles adds a material's AOV on every transparent layer a camera ray passes before an opaque hit (alpha cards
# of the tree lights summed to 2.7x their amount, cut-out parts included); EEVEE writes the visible surface's. The
# amount times the surface's alpha (add_baked_light links it) leaves only what is drawn.
def bloom_group():
    def build(g, amount, alpha):
        g.put(g.node('ShaderNodeOutputAOV', aov_name=BLOOM_AOV).inputs['Value'], g.math('MULTIPLY', amount, alpha))
        return []
    exists = bpy.data.node_groups.get(BLOOM_GROUP) is not None
    tree = node_group(BLOOM_GROUP, [('Amount', 'Float'), ('Alpha', 'Float')], [], build)
    if not exists:
        tree.interface.items_tree['Alpha'].default_value = 1.0
    return tree


def bloom_input(mat):
    """The BLOOM_AOV amount socket add_bloom_amount gave the material, or None."""
    return next((n.inputs[0] for n in mat.node_tree.nodes if n.type == 'GROUP' and n.node_tree
                 and n.node_tree.name == BLOOM_GROUP), None)


def apply_alpha_test(mat, bsdf, floats):
    """F_ALPHA_TEST as pbr.vfx's depth pass does it: vertex alpha x alpha, faded by g_flAlphaAnglePower, boosted up
    to g_flAlphaBoostStrength times over g_flAlphaBoostDistance from the camera (so distant trees stay full), cut at
    g_flAlphaTestReference. The import cuts the bare alpha at the glTF default 0.5. Returns whether it found the cut."""
    alpha = source_of(bsdf.inputs['Alpha'])
    cut = alpha.node if alpha and alpha.node.type == 'MATH' and alpha.node.operation == 'SUBTRACT' else None
    test = cut and source_of(cut.inputs[1])
    if not test or test.node.type != 'MATH' or test.node.operation != 'LESS_THAN' or not test.node.inputs[0].is_linked:
        return False
    test.node.inputs[1].default_value = param(floats, 'g_flAlphaTestReference', 0.5)
    g = Graph(mat.node_tree)
    opacity = test.node.inputs[0].links[0].from_socket
    power = param(floats, 'g_flAlphaAnglePower', 0.0)
    if power:
        geo = g.node('ShaderNodeNewGeometry')
        facing = g.math('ABSOLUTE', g.vec('DOT_PRODUCT', geo.outputs['Incoming'], geo.outputs['Normal']))
        fade = g.math('POWER', g.math('MAXIMUM', facing, 0.001), abs(power))
        if power < 0:
            fade = g.math('POWER', g.math('MAXIMUM', g.math('SUBTRACT', 1.0, facing), 0.001), -power)
        opacity = g.math('MULTIPLY', opacity, fade)
    # built at a neutral x1 when off, so materials with and without the boost share one EEVEE shader
    boost, distance = param(floats, 'g_flAlphaBoostStrength', 1.0), param(floats, 'g_flAlphaBoostDistance', 0.0)
    if distance <= 0:
        boost, distance = 1.0, 1.0
    far = g.math('DIVIDE', g.node('ShaderNodeCameraData').outputs['View Distance'], distance * UNIT, clamp=True)
    opacity = g.math('MULTIPLY', opacity, g.math('ADD', g.math('MULTIPLY', far, boost - 1.0), 1.0))
    g.links.new(opacity, test.node.inputs[0])
    return True


UV_DENSITY = 'dlr_uvd'


def alpha_test_texture(mat):
    """The image texture node whose Alpha feeds the alpha test's cut, or None."""
    test = next((n for n in mat.node_tree.nodes if n.type == 'MATH' and n.operation == 'LESS_THAN'
                 and n.inputs[0].is_linked), None) if mat and mat.node_tree else None
    stack, seen = [test] if test else [], set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for sock in node.inputs:
            for link in sock.links:
                if link.from_node.type == 'TEX_IMAGE' and link.from_socket.name == 'Alpha' and link.from_node.image:
                    return link.from_node
                stack.append(link.from_node)
    return None


def add_uv_density(meshes, mats):
    """Per face UV_DENSITY on faces of alpha-tested materials: how many texels of the material's full size alpha
    image one metre of the face spans, as 2x anisotropic filtering picks its mip (max(long axis / 2, short axis) of
    the UV jacobian). The game's mipmapped alpha test drops thin far detail (the garland bulbs) by it; Cycles' own
    filtering keeps them. Faces of other materials get 0. Returns how many meshes got it."""
    sizes = {}
    for mat in mats:
        tex = alpha_test_texture(mat)
        if tex is not None and tex.image.size[0] and tex.image.size[1]:
            uv = source_of(tex.inputs['Vector'])
            sizes[mat] = (*tex.image.size, uv.node.uv_map if uv and uv.node.type == 'UVMAP' else '')
    done, seen = 0, set()
    for ob in meshes:
        me = ob.data
        if me in seen or me.library or not any(s.material in sizes for s in ob.material_slots):
            continue
        seen.add(me)
        n = len(me.polygons)
        if not n or not me.uv_layers:
            continue
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get('co', co)
        m = np.array(ob.matrix_world, dtype=np.float64)
        co = co.reshape(-1, 3) @ m[:3, :3].T
        start = np.empty(n, dtype=np.int32)
        me.polygons.foreach_get('loop_start', start)
        mat_index = np.empty(n, dtype=np.int32)
        me.polygons.foreach_get('material_index', mat_index)
        loop_vert = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get('vertex_index', loop_vert)
        values = np.zeros(n, dtype=np.float32)
        loops = np.stack([start, start + 1, start + 2], axis=1)
        for index, slot in enumerate(ob.material_slots):
            if slot.material not in sizes:
                continue
            faces = np.nonzero(mat_index == index)[0]
            if not len(faces):
                continue
            w, h, uv_name = sizes[slot.material]
            layer = me.uv_layers.get(uv_name) if uv_name else None
            layer = layer or next((l for l in me.uv_layers if l.active_render), me.uv_layers[0])
            uv = np.empty(len(me.loops) * 2, dtype=np.float64)
            layer.data.foreach_get('uv', uv)
            uv = uv.reshape(-1, 2) * (w, h)
            lp = loops[faces]
            p = co[loop_vert[lp]]
            e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
            normal = np.cross(e1, e2)
            area = np.linalg.norm(normal, axis=1)
            ok = area > 1e-12
            len1 = np.linalg.norm(e1, axis=1)
            x = e1 / np.maximum(len1, 1e-12)[:, None]
            y = np.cross(normal / np.maximum(area, 1e-12)[:, None], x)
            # edges in the face's own 2D frame (P) and in texels (T): texels per metre = T P^-1
            P = np.stack([np.stack([len1, (e2 * x).sum(1)], 1), np.stack([np.zeros_like(len1), (e2 * y).sum(1)], 1)], 1)
            t = uv[lp]
            T = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]], 2)
            P[~ok] = np.eye(2)
            sv = np.linalg.svd(T @ np.linalg.inv(P), compute_uv=False)
            values[faces] = np.where(ok, np.maximum(sv[:, 0] / 2, sv[:, 1]), 0.0)
        attr = me.attributes.get(UV_DENSITY) or me.attributes.new(UV_DENSITY, 'FLOAT', 'FACE')
        attr.data.foreach_set('value', values)
        done += 1
    return done


MIP_LOD_GROUP = 'Deadlock alpha mip level'
PIXEL_ANGLE = 'Pixel angle'
# sensor_fit as a driver sees it: AUTO 0, HORIZONTAL 1, VERTICAL 2. A simple expression, so it runs with
# Python scripts off; 0 (the full texture) without a camera
PIXEL_ANGLE_EXPR = ('(sh if fit == 2 else sw) / max(lens, 0.001) / '
                    'max((ry if fit == 2 else (rx if fit == 1 else max(rx, ry))) * pct / 100, 1)')


def drive_pixel_angle(socket):
    """The angle one pixel of the active scene's camera spans at its render size (linked maps follow the scene
    they're in)."""
    driver = socket.driver_add('default_value').driver
    driver.type = 'SCRIPTED'
    for name, path in (('lens', 'camera.data.lens'), ('sw', 'camera.data.sensor_width'),
                       ('sh', 'camera.data.sensor_height'), ('fit', 'camera.data.sensor_fit'),
                       ('rx', 'render.resolution_x'), ('ry', 'render.resolution_y'),
                       ('pct', 'render.resolution_percentage')):
        var = driver.variables.new()
        var.name, var.type = name, 'CONTEXT_PROP'
        var.targets[0].context_property = 'ACTIVE_SCENE'
        var.targets[0].data_path = path
    driver.expression = PIXEL_ANGLE_EXPR


def mip_lod_group():
    """The mip level the game's 2x anisotropic filtering samples a face's alpha at: log2 of the texels one pixel
    spans, UV_DENSITY x distance x the pixel's angle, more where the face is seen edge on. 0 or more."""
    def build(g):
        pixel = g.node('ShaderNodeValue', name=PIXEL_ANGLE, label=PIXEL_ANGLE)
        drive_pixel_angle(pixel.outputs[0])
        geo = g.node('ShaderNodeNewGeometry')
        facing = g.math('MAXIMUM', g.math('ABSOLUTE', g.vec('DOT_PRODUCT', geo.outputs['Incoming'],
                                                              geo.outputs['Normal'])), 0.05)
        span = g.math('MULTIPLY', g.attribute(UV_DENSITY, 'Fac'),
                      g.node('ShaderNodeCameraData').outputs['View Distance'])
        span = g.math('DIVIDE', g.math('MULTIPLY', span, pixel.outputs[0]), facing)
        return [g.math('MAXIMUM', g.math('LOGARITHM', g.math('MAXIMUM', span, 1e-6), 2.0), 0.0)]
    return node_group(MIP_LOD_GROUP, [], [('Level', 'Float')], build)


_mips = {}


def alpha_mips(img, folder):
    """Box filtered mips 1.. of the image's alpha (down to 1 x 1) as grey PNGs in the folder, loaded. The add-on's
    smaller texture sizes shrink the big ones like any texture."""
    path = os.path.abspath(bpy.path.abspath(img.filepath))
    if path in _mips:
        return _mips[path]
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    level = px.reshape(h, w, 4)[:, :, 3]
    stem = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(folder, exist_ok=True)
    out = []
    while level.shape[0] > 1 or level.shape[1] > 1:
        h2, w2 = max(level.shape[0] // 2, 1), max(level.shape[1] // 2, 1)
        fh, fw = level.shape[0] // h2, level.shape[1] // w2
        level = level[:h2 * fh, :w2 * fw].reshape(h2, fh, w2, fw).mean((1, 3))
        dest = os.path.join(folder, f'{stem}_mip{len(out) + 1}.png')
        tmp = bpy.data.images.new('dlr mip', w2, h2)
        rgba = np.ones((h2, w2, 4), dtype=np.float32)
        rgba[:, :, :3] = level[:, :, None]
        tmp.pixels.foreach_set(rgba.ravel())
        tmp.filepath_raw, tmp.file_format = dest, 'PNG'
        tmp.save()
        bpy.data.images.remove(tmp)
        # loaded from the file: a generated image renders as its blank fill in Cycles
        out.append(cached_image(dest))
    _mips[path] = out
    return out


def apply_alpha_mips(mat, folder):
    """The alpha test's texture tap as the game's mipmapped one: trilinear over alpha_mips at mip_lod_group's level,
    the same in EEVEE and Cycles. Native filtering kept far thin detail the game drops (Cycles' at any render size,
    EEVEE's at large ones). Faces without UV_DENSITY stay on the full texture. Returns whether it applied."""
    tex = alpha_test_texture(mat)
    if tex is None or not (tex.image.size[0] and tex.image.size[1]):
        return False
    mips = alpha_mips(tex.image, folder)
    if not mips:
        return False
    g = Graph(mat.node_tree)
    level = g.math('MINIMUM', g.call(mip_lod_group())[0], float(len(mips)))
    uv = source_of(tex.inputs['Vector'])
    targets = [link.to_socket for link in tex.outputs['Alpha'].links]

    def weight(k):
        return g.math('SUBTRACT', 1.0, g.math('ABSOLUTE', g.math('SUBTRACT', level, float(k))), clamp=True)
    total = g.math('MULTIPLY', tex.outputs['Alpha'], weight(0))
    for k, img in enumerate(mips, 1):
        tap = g.node('ShaderNodeTexImage', image=img, interpolation='Linear', extension=tex.extension)
        if uv is not None:
            g.links.new(uv, tap.inputs['Vector'])
        total = g.math('ADD', total, g.math('MULTIPLY', tap.outputs['Color'], weight(k)))
    for socket in targets:
        g.links.new(total, socket)
    return True


def apply_vmat(mat, glass_masks=None, layer_textures=None):
    """What the glTF export loses of the game's shading: unlit and additive materials show their colour as it is,
    glass lets the scene through, and self-illumination is scaled by g_flSelfIllumScale. Returns 'unlit', 'glass',
    'self_illum' or None."""
    ints, floats = vmat_params(mat)
    output = material_output(mat)
    surface = source_of(output.inputs['Surface']) if output else None
    if surface is None or surface.node.type != 'BSDF_PRINCIPLED':
        return None
    bsdf = surface.node
    add_bloom_amount(mat, floats)
    if ints.get('F_WRITE_DEPTH_BEFORE_ALPHA_BLENDING') and not ints.get('F_DISABLE_DEPTH_WRITE'):
        # with a depth pass first, the game shows only the nearest layer
        mat.use_transparency_overlap = False
    if ints.get('F_ALPHA_TEST'):
        apply_alpha_test(mat, bsdf, floats)
    strength = paint_strength(mat, ints, floats)
    set_vertex_paint(mat, bsdf, strength)
    apply_albedo_correction(mat, bsdf, ints, floats, strength)
    if is_environment(mat):
        apply_layer_contrast(mat, bsdf, dict(vmat_dict(mat).get('VectorParams') or {}))
    if vmat_dict(mat).get('ShaderName') == 'environment_blend.vfx':
        map_blend = sibling('map_blend')
        map_blend.apply_blend(mat, bsdf, ints, floats, dict(vmat_dict(mat).get('VectorParams') or {}),
                              layer_textures or {})
    if vmat_dict(mat).get('ShaderName') == 'environment_layer.vfx':
        map_blend = sibling('map_blend')
        map_blend.apply_layer_illum(mat, bsdf, ints, floats, dict(vmat_dict(mat).get('VectorParams') or {}),
                                    layer_textures or {})
    if vmat_dict(mat).get('ShaderName') == 'environment_parallax_layered.vfx':
        map_parallax = sibling('map_parallax')
        map_parallax.apply_parallax(mat, bsdf, ints, floats, dict(vmat_dict(mat).get('VectorParams') or {}),
                                    layer_textures or {})
    if vmat_dict(mat).get('ShaderName') == 'cosmic_veil.vfx':
        apply_veil(mat, output, dict(vmat_dict(mat).get('VectorParams') or {}), layer_textures or {})
        return 'veil'
    if vmat_dict(mat).get('ShaderName') == 'citadel_overlay.vfx':
        apply_overlay(mat, bsdf, floats, dict(vmat_dict(mat).get('VectorParams') or {}))
        return 'overlay'
    if ints.get('F_UNLIT'):
        apply_unlit(mat, bsdf, output, ints)
        return 'unlit'
    if ints.get('F_GLASS'):
        mask = glass_mask(mat, glass_masks or {})
        if mask is not None:
            apply_glass(mat, bsdf, mask)
            return 'glass'
    if ints.get('F_SELF_ILLUM'):
        apply_self_illum(mat, bsdf, floats, dict(vmat_dict(mat).get('VectorParams') or {}))
        return 'self_illum'
    return None


def apply_translucent_fade(mat, bsdf, floats):
    """F_TRANSLUCENT's opacity as pbr.vfx has it: alpha x g_flOpacityScale, faded by
    pow(|dot(camera forward, N)|, g_flAlphaAnglePower) (1 - |dot| for a negative power): Hidden King's core bubble
    (power 8) shows only where it faces the camera, behind the core's glow. map_anim's alt translucency still
    finds the colour alpha it combines."""
    power = param(floats, 'g_flAlphaAnglePower', 0.0)
    scale = param(floats, 'g_flOpacityScale', 1.0)
    alpha = source_of(bsdf.inputs['Alpha'])
    if alpha is None or (not power and scale == 1.0):
        return False
    g = Graph(mat.node_tree)
    opacity = g.math('MULTIPLY', alpha, scale) if scale != 1.0 else alpha
    if power:
        forward = g.node('ShaderNodeVectorTransform', vector_type='VECTOR', convert_from='CAMERA', convert_to='WORLD')
        forward.inputs['Vector'].default_value = (0.0, 0.0, -1.0)
        facing = g.math('ABSOLUTE', g.vec('DOT_PRODUCT', forward.outputs[0],
                                           g.node('ShaderNodeNewGeometry').outputs['Normal']))
        if power < 0:
            facing = g.math('SUBTRACT', 1.0, facing)
        opacity = g.math('MULTIPLY', opacity, g.math('POWER', g.math('MAXIMUM', facing, 0.001), abs(power)))
    g.links.new(opacity, bsdf.inputs['Alpha'])
    return True


def apply_unlit(mat, bsdf, output, ints):
    """F_UNLIT: the base colour shown as it is, over the background by the alpha (added by it when additive)."""
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    emission = nodes.new('ShaderNodeEmission')
    color = source_of(bsdf.inputs['Base Color'])
    if color:
        links.new(color, emission.inputs['Color'])
    else:
        emission.inputs['Color'].default_value = bsdf.inputs['Base Color'].default_value
    transparent = nodes.new('ShaderNodeBsdfTransparent')
    alpha = source_of(bsdf.inputs['Alpha'])
    if ints.get('F_ADDITIVE_BLEND'):
        if alpha:
            links.new(alpha, emission.inputs['Strength'])
        mix = nodes.new('ShaderNodeAddShader')
        links.new(transparent.outputs[0], mix.inputs[0])
        links.new(emission.outputs[0], mix.inputs[1])
    else:
        mix = nodes.new('ShaderNodeMixShader')
        if alpha:
            links.new(alpha, mix.inputs[0])
        else:
            mix.inputs[0].default_value = bsdf.inputs['Alpha'].default_value
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], output.inputs['Surface'])
    emission.location = bsdf.location.x + 300, bsdf.location.y + 300
    mix.location = output.location.x, output.location.y + 200


def apply_veil(mat, output, vectors, textures):
    """cosmic_veil.vfx (the smoky doorway screens): the scene behind, blurred and greyed, times
    g_vRefractBrightnessAmountsVeiled from .x inside to .y at the smoke border mask. No light of its own, so a dark
    room stays dark behind it (Midtown's base tunnels, the SCBS bar). The blur, the grey, the refraction noise and the
    animated smoke warp are left out. The export gives it no textures and a white opaque surface.
    Dithered rather than blended, so it sorts with what stands in front of it (the ghosts in the doorway): blended
    surfaces sort by object, and the veil drew over them."""
    paths = dict((vmat_dict(mat).get('TextureParams') or {}))
    lo, hi = (list(vectors.get('g_vRefractBrightnessAmountsVeiled') or ()) + [1.0, 0.2])[:2]
    g = Graph(mat.node_tree)
    # detach_outputs' output stays too
    for n in [n for n in g.nodes if n != output and n.type != 'OUTPUT_MATERIAL']:
        g.nodes.remove(n)
    smoke_path = textures.get(paths.get('g_tMasks'))
    if smoke_path:
        smoke = g.split(g.image(cached_image(smoke_path), g.node('ShaderNodeUVMap').outputs['UV']))[0]
        brightness = g.math('ADD', g.math('MULTIPLY', smoke, hi - lo), lo)
    else:
        brightness = lo
    see_through = g.node('ShaderNodeBsdfTransparent')
    g.put(see_through.inputs['Color'], g.combine(brightness, brightness, brightness))
    g.links.new(see_through.outputs[0], output.inputs['Surface'])
    mat.surface_render_method = 'DITHERED'


def apply_layer_contrast(mat, bsdf, vectors):
    """The environment shaders' layer 1 roughness and metalness contrast and brightness, which the glTF export leaves
    out: saturate((x - 0.5 + brightness) * contrast + 0.5). Midtown's asphalt is 0.5 metal through it."""
    for name, key in (('Roughness', 'g_vLayerRoughnessContrastBrightness1'),
                      ('Metallic', 'g_vLayerMetalnessContrastBrightness1')):
        contrast, brightness = (list(vectors.get(key) or (1.0, 0.0)) + [0.0])[:2]
        offset = (brightness - 0.5) * contrast + 0.5
        socket = bsdf.inputs[name]
        src = source_of(socket)
        if src is None:
            socket.default_value = min(max(socket.default_value * contrast + offset, 0.0), 1.0)
            continue
        node = mat.node_tree.nodes.new('ShaderNodeMath')
        node.operation, node.use_clamp = 'MULTIPLY_ADD', True
        node.inputs[1].default_value, node.inputs[2].default_value = contrast, offset
        node.location = bsdf.location.x - 200, bsdf.location.y - 400
        mat.node_tree.links.new(src, node.inputs[0])
        mat.node_tree.links.new(node.outputs[0], socket)


def apply_self_illum(mat, bsdf, floats, vectors):
    """pbr's self-illumination, which the export leaves unlit (it writes no emissive factor), as the game's pixel
    shader has it (pbr_vulkan_60_ps.vcs): the illum colour is the tint mixed towards tint * albedo by
    g_flSelfIllumAlbedoFactor, both scaled by the fresnel mask (always on; a no-op at the default white tint, built
    behind factor-0 mixes then so every self-illum material shares its EEVEE shader structure); the albedo
    turns to it by mask * saturate(scale) and glows with it * mask * scale. The tints have no Expression in the
    .vfx, so the shader gets them as written, not linearised."""
    g = Graph(mat.node_tree)
    scale = param(floats, 'g_flSelfIllumScale', 1.0)
    mask_source = source_of(bsdf.inputs['Emission Color'])
    mask = g.split(mask_source)[0] if mask_source else float((vectors.get('TextureSelfIllumMask1') or [1])[0])
    albedo = source_of(bsdf.inputs['Base Color']) or tuple(bsdf.inputs['Base Color'].default_value)
    tint = tuple(float(x) for x in list(vectors.get('g_vSelfIllumTint1') or (1, 1, 1))[:3]) + (1.0,)
    illum = g.mix('MIX', tint, g.mix('MULTIPLY', tint, albedo), param(floats, 'g_flSelfIllumAlbedoFactor', 1.0))
    lo, hi = (list(vectors.get('g_vSelfIllumFresnelMaskRange1') or (0, 1)) + [0, 1])[:2]
    fresnel_tint = tuple(float(x) for x in list(vectors.get('g_vSelfIllumFresnelMaskTint1') or (1, 1, 1))[:3])
    fresnel = 1.0 if hi != lo and fresnel_tint != (1.0, 1.0, 1.0) else 0.0
    if not fresnel:
        lo, hi = 0.0, 1.0
    facing = g.vec('DOT_PRODUCT', g.node('ShaderNodeNewGeometry').outputs['Incoming'],
                   source_of(bsdf.inputs['Normal']) or g.node('ShaderNodeNewGeometry').outputs['Normal'])
    rim = g.math('POWER', g.math('MAXIMUM', facing, 0.0), float(floats.get('g_flSelfIllumFresnelMaskExponent', 5)))
    f = g.math('DIVIDE', g.math('SUBTRACT', rim, float(lo)), float(hi - lo), clamp=True)
    fm = g.mix('MIX', fresnel_tint + (1.0,), (1.0, 1.0, 1.0, 1.0), f)
    illum = g.mix('MULTIPLY', illum, fm, fresnel)
    albedo = g.mix('MULTIPLY', albedo, g.mix('MIX', (1.0, 1.0, 1.0, 1.0), fm, mask), fresnel)
    amount = g.math('MULTIPLY', mask, min(max(scale, 0.0), 1.0)) if mask_source else mask * min(max(scale, 0.0), 1.0)
    lit = g.mix('MIX', albedo, illum, amount)
    g.links.new(lit, bsdf.inputs['Base Color'])
    g.put(bsdf.inputs['Emission Color'], g.mix('MULTIPLY', lit, g.combine(mask, mask, mask)) if mask_source
          else g.mix('MULTIPLY', lit, (mask, mask, mask, 1.0)) if mask != 1.0 else lit)
    bsdf.inputs['Emission Strength'].default_value = scale


def make_additive(mat):
    """Lit materials with F_ADDITIVE_BLEND add their colour over what is behind them instead of covering it: the
    surface, which already lets 1 - alpha of the background through, gets alpha more of it. Run after the fog,
    which goes on the surface. Returns whether it applied."""
    ints, _ = vmat_params(mat)
    if not ints.get('F_ADDITIVE_BLEND') or ints.get('F_UNLIT'):
        return False
    output = material_output(mat)
    surface = source_of(output.inputs['Surface']) if output else None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if surface is None or bsdf is None:
        return False
    g = Graph(mat.node_tree)
    behind = g.node('ShaderNodeMixShader')
    g.put(behind.inputs[0], source_of(bsdf.inputs['Alpha']) or bsdf.inputs['Alpha'].default_value)
    nothing = g.node('ShaderNodeEmission')
    nothing.inputs['Strength'].default_value = 0.0
    g.links.new(nothing.outputs[0], behind.inputs[1])
    g.links.new(g.node('ShaderNodeBsdfTransparent').outputs[0], behind.inputs[2])
    add = g.node('ShaderNodeAddShader')
    g.links.new(surface, add.inputs[0])
    g.links.new(behind.outputs[0], add.inputs[1])
    g.links.new(add.outputs[0], output.inputs['Surface'])
    return True


def see_through_back_faces(mat):
    """Cycles ignores use_backface_culling, so a one-sided see-through card drew its back faces too: Midtown's
    temple portal (a front and a back face 0.9 m apart) came out twice as bright as in EEVEE and the game. Camera
    rays now pass through those back faces. EEVEE never shades them for the camera and its shadows and probes
    aren't camera rays, so EEVEE renders the same. Opaque materials are left alone: a transparent closure would
    make Cycles run the shader on every shadow ray. Run last, after the fog and the additive wrap. Returns whether
    it applied."""
    if not mat.use_backface_culling or not mat.node_tree:
        return False
    alpha, default = alpha_source(mat)
    if alpha is None and default >= 1.0 and mat.surface_render_method != 'BLENDED':
        return False
    output = material_output(mat)
    surface = source_of(output.inputs['Surface']) if output else None
    if surface is None:
        return False
    g = Graph(mat.node_tree)
    gate = g.math('MULTIPLY', g.node('ShaderNodeNewGeometry').outputs['Backfacing'],
                  g.node('ShaderNodeLightPath').outputs['Is Camera Ray'])
    mix = g.node('ShaderNodeMixShader')
    g.put(mix.inputs[0], gate)
    g.links.new(surface, mix.inputs[1])
    g.links.new(g.node('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[2])
    g.links.new(mix.outputs[0], output.inputs['Surface'])
    # Cycles writes the bloom AOV on every layer a camera ray passes, the skipped back faces included
    bloom = bloom_input(mat)
    if bloom is not None:
        socket = bloom.node.inputs['Alpha']
        drawn = g.math('MULTIPLY', source_of(socket) or socket.default_value, g.math('SUBTRACT', 1.0, gate))
        g.put(socket, drawn)
    return True


def glass_mask(mat, glass_masks):
    """The glass mask (g_tGlass, red): the constant the material editor made the texture from, else the texture
    the build decompiled (glass_masks: texture path -> file). A float, a socket, or None."""
    vmat = vmat_dict(mat)
    constant = (vmat.get('VectorParams') or {}).get('TextureGlassMask1')
    if constant is not None:
        return float(constant[0])
    path = glass_masks.get((vmat.get('TextureParams') or {}).get('g_tGlass'))
    if not path:
        return None
    nodes = mat.node_tree.nodes
    uv = next((source_of(n.inputs['Vector']) for n in nodes if n.type == 'TEX_IMAGE' and n.inputs['Vector'].is_linked),
              None)
    g = Graph(mat.node_tree)
    color = g.image(load_image(path), uv)
    color.node.extension = 'REPEAT'
    return g.split(color)[0]


def apply_glass(mat, bsdf, mask):
    """F_GLASS (Citadel pbr): the diffuse gives way to transmission where the mask is, the specular stays. The
    scene behind shows through albedo ** (1 / N.V) (thicker at grazing angles), scaled by the mask, the
    non-metal part and what the specular (F0 0.04) leaves."""
    g = Graph(mat.node_tree)
    albedo = source_of(bsdf.inputs['Base Color']) or tuple(bsdf.inputs['Base Color'].default_value)[:3]
    g.links.new(g.vec('SCALE', albedo, g.math('SUBTRACT', 1.0, mask)), bsdf.inputs['Base Color'])
    geometry = g.node('ShaderNodeNewGeometry')
    facing = g.vec('DOT_PRODUCT', geometry.outputs['Normal'], geometry.outputs['Incoming'])
    exponent = g.math('DIVIDE', 1.0, g.math('MAXIMUM', g.math('ABSOLUTE', facing), 0.01))
    rgb = g.split(g.vec('MAXIMUM', albedo, (0.01, 0.01, 0.01)))
    through = g.combine(*(g.math('POWER', c, exponent) for c in rgb))
    metallic = source_of(bsdf.inputs['Metallic']) or bsdf.inputs['Metallic'].default_value
    amount = g.math('MULTIPLY', g.math('MULTIPLY', mask, g.math('SUBTRACT', 1.0, metallic)), 0.96)
    transparent = g.node('ShaderNodeBsdfTransparent')
    g.links.new(g.vec('SCALE', through, amount), transparent.inputs['Color'])
    output = material_output(mat)
    add = g.node('ShaderNodeAddShader')
    g.links.new(source_of(output.inputs['Surface']), add.inputs[0])
    g.links.new(transparent.outputs[0], add.inputs[1])
    g.links.new(add.outputs[0], output.inputs['Surface'])


LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def load_cookie(spec):
    """A barn light's cookie image, its mean linear colour and its mean and peak luminance; None without one."""
    path = spec.get('cookie')
    if not path or not os.path.isfile(path):
        return None
    img = bpy.data.images.load(path, check_existing=True)
    pixels = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(pixels)
    rgb = srgb_to_linear(pixels.reshape(-1, 4)[:, :3].astype(float))
    lum = rgb @ LUMINANCE
    return img, rgb.mean(0), float(lum.mean()), float(lum.max())


CUTOFF_NODE = 'dlr_cutoff'


def cycles_cutoff(data):
    """Cycles has no custom distance: the light's own nodes (EEVEE ignores them) fade it out with EEVEE's influence
    window, (1 - (d / cutoff)^4)^2, so both engines light the same reach."""
    if data.type == 'SUN' or not data.use_custom_distance:
        return
    data.use_nodes = True
    tree = data.node_tree
    value = tree.nodes.get(CUTOFF_NODE)
    if value is None:
        g = Graph(tree)
        emission = next(n for n in tree.nodes if n.type == 'EMISSION')
        value = g.node('ShaderNodeValue', name=CUTOFF_NODE, label='Cutoff distance')
        ratio = g.math('DIVIDE', g.node('ShaderNodeLightPath').outputs['Ray Length'], value.outputs[0])
        squared = g.math('MULTIPLY', ratio, ratio)
        inside = g.math('MAXIMUM', g.math('SUBTRACT', 1.0, g.math('MULTIPLY', squared, squared)), 0.0)
        g.links.new(g.math('MULTIPLY', inside, inside), emission.inputs['Strength'])
    value.outputs[0].default_value = data.cutoff_distance


def add_lights(coll, lights):
    """The map's runtime lights (map_environment.lights) as Blender lights in the collection; their objects. A barn
    with a cookie is tinted and dimmed by the cookie's mean colour, what its opening lets through on average
    (add_barn_masks projects the pattern)."""
    from mathutils import Matrix, Vector
    obs = []
    for spec in lights:
        data = bpy.data.lights.new(spec['name'], spec['type'])
        data.energy = spec['watts']
        if 'temperature' in spec:
            data.use_temperature = True
            data.temperature = spec['temperature']
        else:
            data.color = spec['color']
        cookie = load_cookie(spec)
        if cookie:
            mean = cookie[1]
            peak = max(float(mean.max()), 1e-6)
            data.color = [c * m / peak for c, m in zip(data.color, mean)]
            data.energy *= peak
        data.use_shadow = spec['shadows']
        data.use_custom_distance = True
        data.cutoff_distance = spec['distance']
        cycles_cutoff(data)
        if spec['type'] == 'SPOT':
            data.spot_size = min(spec['cone'], math.pi)
            data.spot_blend = spec['blend']
        if spec['type'] == 'AREA':
            data.shape = 'DISK' if spec['disc'] else 'RECTANGLE'
            data.size, data.size_y = spec['size']
        else:
            data.shadow_soft_size = spec['radius']
        ob = bpy.data.objects.new(spec['name'], data)
        # Blender lights shine down their -Z with +Y up
        z = -Vector(spec['forward']).normalized()
        y = Vector(spec['up']).normalized()
        x = y.cross(z).normalized()
        y = z.cross(x)
        basis = Matrix((x, y, z)).transposed()
        # the cone fits the wider side; scale narrows the other
        aspect = spec.get('aspect', 1.0) if spec['type'] == 'SPOT' else 1.0
        scale = (min(aspect, 1.0), min(1 / aspect, 1.0), 1.0)
        ob.matrix_world = Matrix.LocRotScale(Vector(spec['position']), basis.to_quaternion(), Vector(scale))
        ob['dlr_fog'] = spec.get('fog', 0.0)
        ob['dlr_near'] = spec.get('near', 0.0)
        if spec.get('fog_distance'):
            ob['dlr_fog_distance'] = spec['fog_distance']
        ob['dlr_map_light'] = True
        coll.objects.link(ob)
        obs.append(ob)
    return obs


# how far round a light its own fixture (bulb, lamp glass, projector housing) reaches
FIXTURE_REACH = 0.5
FIXTURE_RAYS = 1024


def light_directions(light_ob, count):
    """World space unit directions spread evenly over the light's cone (its whole sphere for point and area lights)."""
    half = light_ob.data.spot_size / 2 if light_ob.data.type == 'SPOT' else math.pi
    basis = light_ob.matrix_world.to_3x3().normalized()
    i = np.arange(count) + 0.5
    cos_t = 1 - i / count * (1 - math.cos(half))
    sin_t = np.sqrt(np.maximum(1 - cos_t ** 2, 0))
    phi = i * math.pi * (3 - math.sqrt(5))
    local = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), -cos_t], 1)
    return [(basis @ Vector(d)).normalized() for d in local]


class MeshBounds:
    """The scene's meshes with their world bounding boxes. scene.ray_cast tests every object in turn, which over
    thousands of map meshes makes each cast take milliseconds; casting against only the meshes whose boxes a ray
    crosses is hundreds of times faster."""

    def __init__(self, depsgraph):
        self.depsgraph = depsgraph
        self.objects, self.inverse, lo, hi = [], [], [], []
        for ob in depsgraph.objects:
            if ob.type != 'MESH':
                continue
            corners = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
            self.objects.append(ob.original)
            self.inverse.append(ob.matrix_world.inverted())
            lo.append(corners.min(0))
            hi.append(corners.max(0))
        # a little slack for faces lying on a box's sides
        self.lo = np.array(lo).reshape(-1, 3) - 1e-3
        self.hi = np.array(hi).reshape(-1, 3) + 1e-3

    def crossed(self, origin, dirs, limits):
        """(mesh index, ray index) pairs whose box the ray from origin crosses before its limit."""
        o = np.asarray(origin)
        near_box = np.linalg.norm(np.maximum(np.maximum(self.lo - o, o - self.hi), 0), axis=1) <= limits.max()
        candidates = np.flatnonzero(near_box)
        safe = np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
        inv = 1.0 / safe
        pairs = []
        for chunk in np.array_split(candidates, max(1, len(candidates) // 256)):
            t1 = (self.lo[chunk, None, :] - o) * inv
            t2 = (self.hi[chunk, None, :] - o) * inv
            t_in = np.minimum(t1, t2).max(2)
            t_out = np.maximum(t1, t2).min(2)
            m, r = np.nonzero((t_out >= np.maximum(t_in, 0)) & (t_in <= limits))
            pairs.append(np.stack([chunk[m], r], 1))
        return np.concatenate(pairs) if pairs else np.zeros((0, 2), int)

    def hits(self, index, origin, d, limit, all_hits):
        """(distance, world normal) of the mesh's surfaces along the ray up to limit: the first, or all of them."""
        ob, inv = self.objects[index], self.inverse[index]
        start = inv @ origin
        span = inv @ (origin + d * limit) - start
        length = span.length
        if length <= 0:
            return []
        direction = span / length
        normal_matrix = inv.to_3x3().transposed()
        out, travelled = [], 0.0
        while travelled < length:
            hit, loc, normal, _ = ob.ray_cast(start, direction, distance=length - travelled,
                                              depsgraph=self.depsgraph)
            if not hit:
                break
            step = (loc - start).length
            out.append(((travelled + step) / length * limit, normal_matrix @ normal))
            if not all_hits:
                break
            step += 1e-4
            travelled += step
            start = start + direction * step
        return out


def own_blockers(meshes, light_ob):
    """Map objects that would shadow a light from itself in Blender but not in the game: what is between a barn's
    eye point and the barn (the game's shadow frustum starts at the barn), and fixtures the light sits inside (a
    bulb or lamp glass seen from inside, or anything within the light's own radius), which the game doesn't let
    shadow their own light. meshes is a MeshBounds."""
    origin = light_ob.matrix_world.translation.copy()
    forward = -(light_ob.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    near = float(light_ob.get('dlr_near', 0.0))
    radius = light_ob.data.shadow_soft_size if light_ob.data.type in ('POINT', 'SPOT') else 0.0
    dirs = light_directions(light_ob, FIXTURE_RAYS)
    d_np = np.array(dirs)
    # past the barn's near plane, or past the fixture
    limits = near / np.maximum(d_np @ np.array(forward), 1e-3) if near > 0 else np.full(len(dirs), FIXTURE_REACH)
    per_ray = {}
    for index, ray in meshes.crossed(origin, d_np, limits):
        for t, normal in meshes.hits(index, origin, dirs[ray], limits[ray], near > 0):
            per_ray.setdefault(ray, []).append((t, index, normal))
    found = {}
    for ray in sorted(per_ray):
        hits = sorted(per_ray[ray], key=lambda h: h[0])
        if near <= 0:
            # only the nearest surface, as one cast through the whole scene finds it
            t, index, normal = hits[0]
            if not (normal.dot(dirs[ray]) > 0 or t < radius):
                continue
            hits = hits[:1]
        for _, index, _ in hits:
            ob = meshes.objects[index]
            found[ob] = found.get(ob, 0) + 1
    # stray rays through cracks of a merged mesh that isn't the fixture
    return [ob for ob, n in found.items() if n >= FIXTURE_RAYS * 0.01]


def faces_only(mesh, keep):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[f for f, k in zip(bm.faces, keep) if not k], context='FACES')
    out = mesh.copy()
    bm.to_mesh(out)
    bm.free()
    return out


def split_object(ob, move):
    """Moves the faces flagged in `move` to a copy of the object in the same collections, with the same light
    linking states. Returns the copy. The object's old mesh is left for the caller to remove when unused
    (meshes.remove scans the whole file, batch_remove once)."""
    whole = ob.data
    piece = ob.copy()
    piece.data = faces_only(whole, move)
    ob.data = faces_only(whole, ~move)
    for c in ob.users_collection:
        c.objects.link(piece)
        # collection_objects has no name lookup; it is in c.objects' order
        state = c.collection_objects[c.objects.find(ob.name)].light_linking.link_state
        if state != 'INCLUDE':
            c.collection_objects[c.objects.find(piece.name)].light_linking.link_state = state
    return piece


DECAL_REACH = 4.5 * UNIT
DECAL_CELL = 64 * UNIT
DECAL_BLOCK = 1024 * UNIT  # decals are matched to surfaces a block at a time


def light_decals(objects, kinds):
    """Gives decals the lightmap coordinates of the surface under them. The game blends citadel_overlay into the
    G-buffer, so the deferred pass lights it with that surface's lightmap; probes at a wall are often inside it, and
    black. Each decal face takes the nearest lightmapped triangle's mapping, extended across the face so it stays on
    one chart; faces with none in reach are split off and keep the probes. `kinds`: material -> apply_vmat's kind.
    Returns the objects, with the pieces split off, and how many decals were lit.

    Only the triangles near decals are kept, and each block of the map gets its own search tree: one tree for all of
    Midtown's took over 8 GB."""
    from mathutils.bvhtree import BVHTree
    objects = list(objects)

    def world(ob, co):
        m = np.array(ob.matrix_world)
        return co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]

    def triangles(ob):
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        verts = np.empty(len(me.loops), np.int32)
        me.attributes['.corner_vert'].data.foreach_get('value', verts)
        if len(me.loops) == 3 * len(me.polygons):
            # calc_loop_triangles leaves a cache on every mesh, over a gigabyte on Midtown
            loops = np.arange(len(me.loops))
        else:
            me.calc_loop_triangles()
            loops = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get('loops', loops)
        return world(ob, co), loops.reshape(-1, 3), verts

    def packed(cells):
        """One number per cell, within +-65536 cells an axis."""
        c = cells.astype(np.int64) + 2 ** 16
        return (c[..., 0] << 36) + (c[..., 1] << 18) + c[..., 2]

    decals = []
    for ob in objects:
        slots = [slot.material for slot in ob.material_slots]
        if slots and all(m is not None and kinds.get(m) == 'overlay' for m in slots) and len(ob.data.polygons) \
                and '_LIGHTMAP_UV' not in ob.data.attributes:
            centres = np.empty(len(ob.data.polygons) * 3, np.float32)
            ob.data.polygons.foreach_get('center', centres)
            decals.append((ob, world(ob, centres)))
    if not decals:
        return objects, 0
    centres = np.concatenate([c for _, c in decals])
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    wanted = np.unique(np.concatenate([packed(np.floor((centres + np.array(d) * DECAL_REACH) / DECAL_CELL))
                                       for d in corners]))

    points, uvs = [], []
    for ob in objects:
        attr = ob.data.attributes.get('_LIGHTMAP_UV')
        if attr is None or not len(ob.data.polygons):
            continue
        co, tris, verts = triangles(ob)
        tri_points = co[verts[tris]]
        low = np.floor(tri_points.min(1) / DECAL_CELL)
        high = np.floor(tri_points.max(1) / DECAL_CELL)
        # triangles over more than two cells are kept without the test
        near = (high - low > 1).any(1)
        for d in corners:
            near |= np.isin(packed(np.where(np.array(d) > 0, high, low)), wanted)
        if near.any():
            uv = np.empty(len(attr.data) * 3, np.float32)
            attr.data.foreach_get('vector', uv)
            points.append(tri_points[near].astype(np.float32))
            uvs.append(uv.reshape(-1, 3)[tris[near] if attr.domain == 'CORNER' else verts[tris[near]]])
    if not points:
        return objects, 0
    points, uvs = np.concatenate(points), np.concatenate(uvs)
    low, high = points.min(1), points.max(1)
    nearest = np.full(len(centres), -1, np.int64)  # per decal face, its triangle
    blocks = packed(np.floor(centres / DECAL_BLOCK))
    order = np.argsort(blocks, kind='stable')
    for faces in np.split(order, np.flatnonzero(np.diff(blocks[order])) + 1):
        lo, hi = centres[faces].min(0) - DECAL_REACH, centres[faces].max(0) + DECAL_REACH
        here = np.flatnonzero((low <= hi).all(1) & (high >= lo).all(1))
        # slivers have no mapping to extend
        ab, ac = (points[here, k].astype(np.float64) - points[here, 0] for k in (1, 2))
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        here = here[(d00 * d11 - d01 * d01 > 1e-9 * np.maximum(d00, d11) ** 2) & (uvs[here, :, 2].min(1) > 0.5)]
        if not len(here):
            continue
        tree = BVHTree.FromPolygons(points[here].reshape(-1, 3).tolist(),
                                    np.arange(3 * len(here)).reshape(-1, 3).tolist())
        for f in faces:
            hit = tree.find_nearest(centres[f], DECAL_REACH)[2]
            if hit is not None:
                nearest[f] = here[hit]
        del tree

    lit = start = 0
    for ob, face_centres in decals:
        found = nearest[start:start + len(face_centres)]
        start += len(face_centres)
        on = found >= 0
        if not on.any():
            continue
        if not on.all():
            objects.append(split_object(ob, ~on))
        me = ob.data
        source = found[on]
        total = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get('loop_total', total)
        t = np.repeat(source, total)
        co, _, verts = triangles(ob)
        a, b, c = (points[t, k].astype(np.float64) for k in range(3))
        ab, ac, p = b - a, c - a, co[verts] - a
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21, denom = (p * ab).sum(1), (p * ac).sum(1), d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        uv = (uvs[t] * np.stack([1 - v - w, v, w], 1)[:, :, None]).sum(1)
        uv[:, 2] = 1
        me.attributes.new('_LIGHTMAP_UV', 'FLOAT_VECTOR', 'CORNER').data.foreach_set(
            'vector', uv.astype(np.float32).ravel())
        lit += 1
    return objects, lit


def unlight_before_barns(lights, objects):
    """A barn lights only past its near plane (the game's light frustum starts at the barn), but a Blender spot from
    the frustum's eye lights all the way from there: a beam through a window lit the room in front of the window.
    Each barn's receivers leave out the faces before its near plane in its cone; map meshes reaching across the
    plane are split there by face. Returns the objects, with the pieces split off."""
    objects = list(objects)
    split = 0
    lo_all, hi_all = [], []

    def bounds(ob):
        box = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
        return box.min(0), box.max(0)

    for ob in objects:
        lo, hi = bounds(ob)
        lo_all.append(lo)
        hi_all.append(hi)
    lo_all, hi_all = np.array(lo_all).reshape(-1, 3), np.array(hi_all).reshape(-1, 3)
    # mesh arrays read once per object, not once per barn whose box it touches
    geometry = {}
    old_meshes = set()

    def mesh_arrays(ob):
        if ob not in geometry:
            mesh = ob.data
            co = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get('co', co)
            starts = np.empty(len(mesh.polygons), np.int32)
            mesh.polygons.foreach_get('loop_start', starts)
            loops = np.empty(len(mesh.loops), np.int32)
            mesh.loops.foreach_get('vertex_index', loops)
            totals = np.empty(len(mesh.polygons), np.int32)
            mesh.polygons.foreach_get('loop_total', totals)
            geometry[ob] = co.reshape(-1, 3), starts, loops, totals, np.array(ob.matrix_world, np.float64)
        return geometry[ob]

    for light in lights:
        near = float(light.get('dlr_near', 0.0))
        if near <= 0 or light.data.type != 'SPOT':
            continue
        mw = light.matrix_world
        eye = np.array(mw.translation, np.float64)
        rot = np.array(mw.to_quaternion().to_matrix(), np.float64)
        scale = mw.to_scale()
        t = math.tan(min(light.data.spot_size, math.pi - 1e-3) / 2)
        tx, ty = t * scale.x / max(scale.x, scale.y), t * scale.y / max(scale.x, scale.y)
        corners = eye + np.array([[sx * tx * near, sy * ty * near, -near] for sx in (-1, 1) for sy in (-1, 1)]) @ rot.T
        lo, hi = np.minimum(corners.min(0), eye), np.maximum(corners.max(0), eye)

        def outcodes(world, slack=0.0):
            """Bits for the sides of the frustum (eye to near plane) each point is outside of."""
            local = (world - eye) @ rot
            depth = -local[..., 2]
            code = ((depth > near + slack).astype(np.uint8) | (depth < -slack).astype(np.uint8) << 1
                    | (local[..., 0] > tx * depth + slack).astype(np.uint8) << 2
                    | (local[..., 0] < -tx * depth - slack).astype(np.uint8) << 3
                    | (local[..., 1] > ty * depth + slack).astype(np.uint8) << 4
                    | (local[..., 1] < -ty * depth - slack).astype(np.uint8) << 5)
            return code, depth

        dark = []
        candidates = np.flatnonzero(~((lo_all > hi).any(1) | (hi_all < lo).any(1)))
        # a box wholly outside one side of the frustum has every face outside it: skip without reading the mesh
        box = np.where(np.array([[(k >> a) & 1 for a in range(3)] for k in range(8)], bool)[None],
                       hi_all[candidates, None], lo_all[candidates, None])
        candidates = candidates[np.bitwise_and.reduce(outcodes(box, 1e-3)[0], axis=1) == 0]
        for i in candidates:
            ob = objects[i]
            co, starts, loops, totals, m = mesh_arrays(ob)
            code, depth = outcodes(co.astype(np.float64) @ m[:3, :3].T + m[:3, 3])
            if not len(starts) or not (np.bitwise_and.reduceat(code[loops], starts) == 0).any():
                continue
            before = np.add.reduceat(depth[loops], starts) / totals < near
            if before.all():
                dark.append(ob)
            elif before.any():
                old_meshes.add(ob.data)
                piece = split_object(ob, before)
                del geometry[ob]
                objects.append(piece)
                dark.append(piece)
                split += 1
                lo_all[i], hi_all[i] = bounds(ob)
                piece_lo, piece_hi = bounds(piece)
                lo_all, hi_all = np.vstack([lo_all, piece_lo]), np.vstack([hi_all, piece_hi])
        if dark:
            receivers = light.light_linking.receiver_collection
            if receivers is None:
                exclude_from_light(light, dark, f'{light.name} unlit')
            else:
                for ob in dark:
                    receivers.objects.link(ob)
                for ob, item in zip(receivers.objects, receivers.collection_objects):
                    if ob in dark:
                        item.light_linking.link_state = 'EXCLUDE'
    bpy.data.batch_remove([m for m in old_meshes if m.users == 0])
    return objects, split


def unblock_own_light(lights, report=None):
    """Shadow links each light past the map objects that shadow it only in Blender (own_blockers). Returns the number
    of lights changed. report(fraction) is called as the lights are done."""
    meshes = MeshBounds(bpy.context.evaluated_depsgraph_get())
    changed = 0
    for i, ob in enumerate(lights):
        if report:
            report(i / len(lights))
        if not ob.data.use_shadow or ob.data.type == 'SUN':
            continue
        blockers = own_blockers(meshes, ob)
        if not blockers:
            continue
        group = bpy.data.collections.new(f'{ob.name} unblocked')
        for b in blockers:
            group.objects.link(b)
        ob.light_linking.blocker_collection = group
        for item in group.collection_objects:
            item.light_linking.link_state = 'EXCLUDE'
        print(f'  {ob.name}: not shadowed by {", ".join(b.name for b in blockers)}')
        changed += 1
    return changed


MASK = 'dlr_barn_mask'
MASK_POINTS = 96
# a rectangle's exponent; high enough for sharp corners, low enough to stay finite
RECTANGLE_EXPONENT = 200.0


def cookie_material(name, img, peak):
    """Lets light through as the cookie's luminance over its peak (EEVEE shadows aren't coloured; add_lights
    put the mean colour in the light)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_transparent_shadow = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = img
    bw = nt.nodes.new('ShaderNodeRGBToBW')
    scale = nt.nodes.new('ShaderNodeMath')
    scale.operation = 'MULTIPLY'
    scale.use_clamp = True
    scale.inputs[1].default_value = 1 / max(peak, 1e-6)
    mix = nt.nodes.new('ShaderNodeMixShader')
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(tex.outputs['Color'], bw.inputs[0])
    nt.links.new(bw.outputs[0], scale.inputs[0])
    nt.links.new(scale.outputs[0], mix.inputs['Fac'])
    nt.links.new(nt.nodes.new('ShaderNodeBsdfDiffuse').outputs[0], mix.inputs[1])
    nt.links.new(nt.nodes.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    return mat


def mask_mesh(name, half, reach, exponent, margin, cookie=None, cap=None, near=0.0):
    """A flat ring in XY: the opening (a superellipse of half size `half`) cut out of a rectangle wide enough to
    take the cone's footprint and the penumbra round it. With a cookie (load_cookie) the opening is filled with a
    face that lets the cookie's pattern through, the image upright along +Y. With a cap (map_environment.lights),
    a face that far down -Z, across the whole cone, ends the light there (`near` from the eye to the opening)."""
    p = exponent or RECTANGLE_EXPONENT
    outer = [r * 1.5 + margin for r in reach]
    verts, faces = [], []
    for i in range(MASK_POINTS):
        t = 2 * math.pi * i / MASK_POINTS
        c, s = math.cos(t), math.sin(t)
        verts.append((half[0] * math.copysign(abs(c) ** (2 / p), c), half[1] * math.copysign(abs(s) ** (2 / p), s), 0))
        k = min(outer[0] / max(abs(c), 1e-9), outer[1] / max(abs(s), 1e-9))
        verts.append((c * k, s * k, 0))
    for i in range(MASK_POINTS):
        j = (i + 1) % MASK_POINTS
        faces.append((2 * i, 2 * j, 2 * j + 1, 2 * i + 1))
    if cap:
        n = len(verts)
        sx, sy = (r * (near + cap) / max(near, 1e-6) for r in outer)
        verts += [(-sx, -sy, -cap), (sx, -sy, -cap), (sx, sy, -cap), (-sx, sy, -cap)]
        faces.append((n, n + 1, n + 2, n + 3))
    if cookie:
        n = len(verts)
        verts += [(-half[0], -half[1], 0), (half[0], -half[1], 0), (half[0], half[1], 0), (-half[0], half[1], 0)]
        faces.append((n, n + 1, n + 2, n + 3))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    if cookie:
        # the ring keeps no material, which shadows as opaque
        mesh.materials.append(None)
        mesh.materials.append(cookie_material(name, cookie[0], cookie[3]))
        mesh.polygons[-1].material_index = 1
        uv = mesh.uv_layers.new()
        for loop, item in zip(mesh.loops, uv.data):
            x, y, _ = verts[loop.vertex_index]
            item.uv = (x / half[0] / 2 + 0.5, y / half[1] / 2 + 0.5)
    return mesh


def blocker_collection(light_ob):
    coll = light_ob.light_linking.blocker_collection
    if coll is None:
        coll = bpy.data.collections.new(f'{light_ob.name} unblocked')
        light_ob.light_linking.blocker_collection = coll
    return coll


def exclude_blockers(light_ob, objects):
    coll = blocker_collection(light_ob)
    for ob in objects:
        if ob.name not in coll.objects:
            coll.objects.link(ob)
    excluded = {ob.name for ob in objects}
    # the light linking entries follow the order of coll.objects
    for ob, item in zip(coll.objects, coll.collection_objects):
        if ob.name in excluded:
            item.light_linking.link_state = 'EXCLUDE'


def add_barn_masks(coll, light_obs, specs, title):
    """Cuts each barn light's cone to the game's rectangle or superellipse: a ring round the opening that only that
    light sees, as a shadow (shadow linking); every other light in the collection skips them all. A barn the game
    draws without shadows keeps only its mask as a blocker. Returns the masks."""
    from mathutils import Matrix
    masks_coll = bpy.data.collections.new(f'{title} barn masks')
    coll.children.link(masks_coll)
    masks = {}
    for ob, spec in zip(light_obs, specs):
        m = spec.get('mask')
        if not m:
            continue
        cookie = load_cookie(spec)
        if cookie:
            # a projected image is sharp; a light with a size would blur the pattern away from this close
            ob.data.shadow_soft_size = 0.0
            # the pattern lets through at most its peak; the fog copy (map_fog.light_fog) isn't shadowed
            ob.data.energy *= cookie[3] / max(cookie[2], 1e-6)
            ob['dlr_fog'] = ob.get('dlr_fog', 0.0) * cookie[2] / cookie[3]
        mask = bpy.data.objects.new(f'{ob.name} mask', mask_mesh(f'{ob.name} mask', m['half'], m['reach'],
                                                                   m['exponent'], 2 * ob.data.shadow_soft_size,
                                                                   cookie, m.get('cap'), spec.get('near', 0.0)))
        rotation = ob.matrix_world.to_quaternion()
        mask.matrix_world = Matrix.LocRotScale(m['origin'], rotation, None)
        mask.visible_camera = mask.visible_diffuse = mask.visible_glossy = False
        mask.visible_transmission = mask.visible_volume_scatter = False
        mask.hide_probe_volume = mask.hide_probe_sphere = mask.hide_probe_plane = True
        mask.hide_select = True
        # Solid shading would draw these 100-300 m shadow rings over the map; bounds don't change renders or shadows
        mask.display_type = 'BOUNDS'
        mask[MASK] = ob.name
        masks_coll.objects.link(mask)
        masks[ob] = mask
        if not ob.data.use_shadow:
            ob.data.use_shadow = True
            only = bpy.data.collections.new(f'{ob.name} mask only')
            only.objects.link(mask)
            ob.light_linking.blocker_collection = only
    all_masks = list(masks.values())
    for ob in coll.all_objects:
        if ob.type != 'LIGHT':
            continue
        others = [m for m in all_masks if m is not masks.get(ob)]
        if ob in masks and ob.light_linking.blocker_collection and \
                ob.light_linking.blocker_collection.name.endswith(' mask only'):
            continue
        if others:
            exclude_blockers(ob, others)
    return all_masks


def unlit_cast_no_shadows(meshes, kinds):
    """Meshes drawn only with unlit materials (apply_vmat kind 'unlit') stop casting shadows. Hideout's funnel
    clouds (opaque F_UNLIT, ~350 m up) sit between the sun and its rooftops and stairs, which the game shows lit
    (lighting sweep h06/h08/h16). Whether the game skips unlit casters or casters that far out isn't known; on
    Hideout the only other unlit-only meshes are the ghosts' eyes."""
    changed = 0
    for ob in meshes:
        slots = [slot.material for slot in ob.material_slots]
        if slots and all(m is not None and kinds.get(m) == 'unlit' for m in slots) and ob.visible_shadow:
            ob.visible_shadow = False
            changed += 1
    return changed


def exclude_from_light(light_ob, objects, name):
    """Light linking: the light skips these objects."""
    coll = bpy.data.collections.new(name)
    for ob in objects:
        coll.objects.link(ob)
    light_ob.light_linking.receiver_collection = coll
    for item in coll.collection_objects:
        item.light_linking.link_state = 'EXCLUDE'
    return coll


# ---------------------------------------------------------------- light probes

def load_probe_atlas(folder):
    """The irradiance atlas, (depth, height, width, 3) with row 0 the texture's first row, from Source2Viewer's
    one image per depth slice. None if it isn't there."""
    files = glob.glob(os.path.join(folder, '**', 'env_light_probe_volume_atlas_z*.exr'), recursive=True)
    if not files:
        return None
    files.sort(key=lambda f: int(f.rsplit('_z', 1)[1].split('.')[0]))
    return np.stack(read_rgb(files, np.float16))


def read_rgb(files, dtype=np.float32):
    """The RGB of float image files as (height, width, 3) arrays, row 0 the file's first (top) row."""
    try:
        import OpenImageIO as oiio
    except ImportError:
        return [read_rgb_blender(f).astype(dtype) for f in files]
    fmt = 'half' if dtype == np.float16 else 'float'

    def read(f):
        image = oiio.ImageInput.open(f)
        if image is None:
            raise OSError(f'cannot read {f}: {oiio.geterror()}')
        try:
            return image.read_image(0, 0, 0, 3, fmt)
        finally:
            image.close()
    # bpy.data.images.load + remove grow with the file: ~60 ms an image in Midtown (Midtown's ~1,400 probe slices
    # took most of a minute), and OpenImageIO decodes side by side without the GIL
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
        return list(pool.map(read, files))


def read_rgb_blender(f):
    img = bpy.data.images.load(f)
    img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    # Blender's rows go bottom up
    return px.reshape(h, w, 4)[::-1, :, :3]


def trilinear(atlas, x, y, z):
    """Samples the atlas at texel-centre coordinates (texel i's centre is i)."""
    d, h, w = atlas.shape[:3]
    flat = atlas.reshape(-1, 3)
    out = np.zeros((len(x), 3), np.float32)
    x0, y0, z0 = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = (x - x0)[:, None], (y - y0)[:, None], (z - z0)[:, None]
    x0, y0, z0 = x0.astype(np.int64), y0.astype(np.int64), z0.astype(np.int64)
    xs = [np.clip(x0 + dx, 0, w - 1) for dx in (0, 1)]
    for dz in (0, 1):
        wz = fz if dz else 1 - fz
        zi = np.clip(z0 + dz, 0, d - 1) * h
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            row = (zi + np.clip(y0 + dy, 0, h - 1)) * w
            for dx in (0, 1):
                wx = fx if dx else 1 - fx
                out += flat[row + xs[dx]].astype(np.float32) * (wx * wy * wz)
    return out


# Morton-ordered chunks this small reach a few volumes each (Midtown, 8 threads: 2^14 2.0 s, 2^16 2.4 s)
PROBE_CHUNK = 1 << 14
PROBE_BATCH = 1 << 20  # vertices
PROBE_THREADS = min(8, os.cpu_count() or 4)


def volume_bounds(v):
    """A probe volume's Source-space bounding box, (lo, hi)."""
    mins, maxs = v['mins'], v['maxs']
    local = np.array([[(mins, maxs)[(k >> a) & 1][a] for a in range(3)] for k in range(8)], float)
    world = np.array(v['origin'], float) + local @ np.array(v['rotation'], float).T
    return world.min(0), world.max(0)


class ProbeVolumes:
    """The volumes' numbers as arrays, one row per volume."""

    def __init__(self, volumes):
        def rows(key, shape=(3,)):
            return np.array([v[key] for v in volumes], float).reshape(len(volumes), *shape)
        self.origin, self.rotation = rows('origin'), rows('rotation', (3, 3))
        self.mins, self.maxs = rows('mins'), rows('maxs')
        self.size, self.offset = rows('size'), rows('offset')
        bounds = [volume_bounds(v) for v in volumes]
        self.lo = np.array([b[0] for b in bounds])
        self.lo[:, 2] -= 0.5 * (self.maxs - self.mins)[:, 2] / self.size[:, 2]
        self.hi = np.array([b[1] for b in bounds])

    def local(self, i, points):
        return (points - self.origin[i]) @ self.rotation[i]


def sample_probes(atlas, volumes, points, normals):
    """Probe irradiance at Source-space points for Source-space unit normals (SampleProbeAmbientCube): each point
    takes the first volume, in priority order, that holds it, else the nearest one. A volume holds half a probe below
    its box too: a room's can end above the floor (Hideout: 17 units), and what lies there got the unlit map-wide one,
    where the game shows the room's light. Works through the points in
    chunks against the volumes whose boxes reach the chunk's, which is what keeps Midtown's 10M vertices and 169
    volumes to seconds."""
    vols = ProbeVolumes(volumes)
    # each point's result doesn't depend on its chunk, so chunks can be any grouping of points
    order = np.argsort(morton_keys(points), kind='stable')
    out = np.zeros((len(points), 3), np.float32)

    def chunk(start):
        rows = order[start:start + PROBE_CHUNK]
        pts = points[rows]
        lo, hi = pts.min(0), pts.max(0)
        near = np.flatnonzero(np.all(vols.lo <= hi, axis=1) & np.all(vols.hi >= lo, axis=1))
        out[rows] = sample_chunk(atlas, vols, pts, normals[rows], near)
    # numpy lets go of the GIL inside each operation
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(PROBE_THREADS) as pool:
        list(pool.map(chunk, range(0, len(points), PROBE_CHUNK)))
    return out


def morton_keys(points):
    """Z-order curve keys of points quantized to a 1024^3 grid over their bounds."""
    lo, hi = points.min(0), points.max(0)
    q = ((points - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.int64)
    keys = np.zeros(len(points), np.int64)
    for axis in range(3):
        # spread 10 bits two apart
        b = q[:, axis]
        b = (b | b << 16) & 0x30000FF
        b = (b | b << 8) & 0x300F00F
        b = (b | b << 4) & 0x30C30C3
        b = (b | b << 2) & 0x9249249
        keys |= b << axis
    return keys


def sample_chunk(atlas, vols, points, normals, near):
    n = len(points)
    choice = np.full(n, -1, np.int64)
    locals_ = np.zeros((n, 3))
    todo = np.arange(n)
    for i in near:
        norm = (vols.local(i, points[todo]) - vols.mins[i]) / (vols.maxs[i] - vols.mins[i])
        inside = np.all((norm >= [0, 0, -0.5 / vols.size[i][2]]) & (norm <= 1), axis=1)
        choice[todo[inside]] = i
        locals_[todo[inside]] = np.clip(norm[inside], 0, 1)
        todo = todo[~inside]
        if not len(todo):
            break
    if len(todo):
        nearest = np.full(len(todo), np.inf)
        nearest_vol = np.zeros(len(todo), np.int64)
        for i in range(len(vols.origin)):
            local = vols.local(i, points[todo])
            dist = np.linalg.norm(np.maximum(vols.mins[i] - local, 0) + np.maximum(local - vols.maxs[i], 0), axis=1)
            closer = dist < nearest
            nearest[closer] = dist[closer]
            nearest_vol[closer] = i
        for i in np.unique(nearest_vol):
            sel = todo[nearest_vol == i]
            locals_[sel] = np.clip((vols.local(i, points[sel]) - vols.mins[i]) / (vols.maxs[i] - vols.mins[i]), 0, 1)
            choice[sel] = i
    size, offset = vols.size[choice], vols.offset[choice]
    # half a probe in from the edges, as the game's borders keep it, so filtering stays in this volume
    local = np.clip(locals_, 0.5 / size, (size - 0.5) / size)
    texel = local * size + offset - 0.5
    rot = vols.rotation[choice]
    nl = normals[:, 0:1] * rot[:, 0] + normals[:, 1:2] * rot[:, 1] + normals[:, 2:3] * rot[:, 2]
    weights = nl * nl
    face_depth = atlas.shape[0] // 6
    out = np.zeros((n, 3), np.float32)
    for axis in range(3):
        face = np.where(nl[:, axis] > 0, axis, axis + 3)
        sample = trilinear(atlas, texel[:, 0], texel[:, 1], texel[:, 2] + face * face_depth)
        out += sample * weights[:, axis:axis + 1]
    return out


def to_source(v):
    """Blender (x, y, z) to Source axes, which the glTF import put at Blender (y, -x, z)."""
    return np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])


def bake_probes(objects, atlas, volumes):
    """Writes each mesh's per-vertex probe irradiance (for its vertex normals) into _PROBE_LIGHT. Returns the number
    of vertices. Goes a batch of meshes at a time: all of Midtown's vertices at once take 2 GB."""
    done, batch, size = 0, [], 0
    for ob in objects:
        batch.append(ob)
        size += len(ob.data.vertices)
        if size >= PROBE_BATCH:
            done += bake_probe_batch(batch, atlas, volumes)
            batch, size = [], 0
    return done + bake_probe_batch(batch, atlas, volumes)


def bake_probe_batch(objects, atlas, volumes):
    meshes, points, normals = [], [], []
    for ob in objects:
        me = ob.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        no = np.empty(len(me.vertices) * 3, np.float32)
        me.vertex_normals.foreach_get('vector', no)
        m = np.array(ob.matrix_world)
        points.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        normals.append(no.reshape(-1, 3) @ np.linalg.inv(m[:3, :3]))
        meshes.append(me)
    if not meshes:
        return 0
    pts = to_source(np.concatenate(points).astype(np.float64)) / UNIT
    nrm = to_source(np.concatenate(normals).astype(np.float64))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    light = sample_probes(atlas, volumes, pts, nrm)
    start = 0
    for me in meshes:
        n = len(me.vertices)
        attr = me.attributes.new(PROBE_ATTR, 'FLOAT_COLOR', 'POINT')
        rgba = np.ones((n, 4), np.float32)
        rgba[:, :3] = light[start:start + n]
        attr.data.foreach_set('color', rgba.reshape(-1))
        start += n
    return start


# ---------------------------------------------------------------- sky and fog

def downsample(img, factor, folder):
    """A box-filtered copy of an image, a stand-in for the cubemap's blurred mips, saved as an EXR in folder. (A
    packed generated float image came back black from the saved .blend: the cubemap fog faded to black.)"""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h // factor, factor, w // factor, factor, 4).mean(axis=(1, 3))
    stem = f'{os.path.splitext(os.path.basename(img.filepath))[0] or img.name}_mip{int(math.log2(factor))}'
    path = os.path.join(folder, stem + '.exr')
    small = bpy.data.images.new(stem, w // factor, h // factor, alpha=True, float_buffer=True)
    # a generated image is colour managed on save unless it is Non-Color
    small.colorspace_settings.name = 'Non-Color'
    small.pixels.foreach_set(px.reshape(-1))
    scene = bpy.context.scene
    s = scene.render.image_settings
    s.file_format, s.color_mode, s.exr_codec, s.color_depth = 'OPEN_EXR', 'RGB', 'ZIP', '16'
    small.save_render(path, scene=scene)
    bpy.data.images.remove(small)
    small = bpy.data.images.load(path)
    small.name = stem
    small.colorspace_settings.name = img.colorspace_settings.name
    return small


def sky_vector(g, direction):
    mapping = g.node('ShaderNodeMapping', vector_type='POINT')
    mapping.inputs['Rotation'].default_value = SKY_ROTATION
    g.put(mapping.inputs['Vector'], direction)
    return mapping.outputs[0]


def env_image(g, img, vector):
    n = g.node('ShaderNodeTexEnvironment', image=img, interpolation='Linear')
    g.put(n.inputs['Vector'], vector)
    return n.outputs['Color']


def make_world(name, sky_img, strength):
    """The sky as the background the camera sees. It doesn't light the scene: the map's light is baked, and the game
    lights nothing from the sky at render time either."""
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    g = Graph(tree)
    coords = g.node('ShaderNodeTexCoord').outputs['Generated']
    bg = g.node('ShaderNodeBackground')
    g.put(bg.inputs['Color'], env_image(g, sky_img, sky_vector(g, coords)))
    bg.inputs['Strength'].default_value = strength
    black = g.node('ShaderNodeBackground')
    black.inputs['Color'].default_value = (0, 0, 0, 1)
    path = g.node('ShaderNodeLightPath')
    mix = g.node('ShaderNodeMixShader')
    g.links.new(path.outputs['Is Camera Ray'], mix.inputs[0])
    g.links.new(black.outputs[0], mix.inputs[1])
    g.links.new(bg.outputs[0], mix.inputs[2])
    out = g.node('ShaderNodeOutputWorld')
    g.links.new(mix.outputs[0], out.inputs['Surface'])
    return world


def ramp(g, x, start, end, exponent, low=1e-4):
    """clamp((x - start) / (end - start), low, 1) ** exponent."""
    t = g.math('MULTIPLY', g.math('SUBTRACT', x, start), 1.0 / (end - start) if end != start else 0.0)
    t = g.math('MINIMUM', g.math('MAXIMUM', t, low), 1.0)
    return g.math('POWER', t, exponent)


def fog_group(cube=None, gradient=None, sky_mips=None, sky_strength=1.0, sky_face=1024):
    """Node group: Shader, Alpha -> Shader with the map's fog over it (camera rays only), and Attenuation: how much
    of an additive surface (particles) is left through the fog."""
    tree = bpy.data.node_groups.new(FOG_GROUP, 'ShaderNodeTree')
    tree.interface.new_socket(name='Shader', in_out='INPUT', socket_type='NodeSocketShader')
    tree.interface.new_socket(name='Alpha', in_out='INPUT', socket_type='NodeSocketFloat')
    tree.interface.new_socket(name='Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    tree.interface.new_socket(name='Attenuation', in_out='OUTPUT', socket_type='NodeSocketFloat')
    g = Graph(tree)
    inp, out = g.node('NodeGroupInput'), g.node('NodeGroupOutput')
    strength = g.node('ShaderNodeValue', label='Fog strength', name='Strength')
    strength.outputs[0].default_value = 1.0
    distance = g.node('ShaderNodeCameraData').outputs['View Distance']
    height = g.split(g.node('ShaderNodeNewGeometry').outputs['Position'])[2]
    camera = g.node('ShaderNodeLightPath').outputs['Is Camera Ray']
    gate = g.math('MULTIPLY', g.math('MULTIPLY', camera, inp.outputs['Alpha']), strength.outputs[0])
    shader = inp.outputs['Shader']
    attenuation = [1.0]

    def layer(shader, fog_color, amount):
        emission = g.node('ShaderNodeEmission')
        g.put(emission.inputs['Color'], fog_color)
        mix = g.node('ShaderNodeMixShader')
        fac = g.math('MULTIPLY', amount, gate, clamp=True)
        attenuation[0] = g.math('MULTIPLY', attenuation[0], g.math('SUBTRACT', 1.0, fac))
        g.put(mix.inputs[0], fac)
        g.put(mix.inputs[1], shader)
        g.links.new(emission.outputs[0], mix.inputs[2])
        return mix.outputs[0]

    if gradient:
        f = gradient
        # deferred_fogging.vfx: horizontal distance, saturate() so nothing nearer than the start (VRF clamps to 1e-4,
        # which still fogs ~3% at a 0.38 falloff)
        across = g.vec('SCALE', g.node('ShaderNodeNewGeometry').outputs['Incoming'], distance)
        xyz = g.split(across)
        flat = g.combine(xyz[0], xyz[1], 0.0)
        amount = ramp(g, g.vec('LENGTH', flat), f['start'], f['end'], f['falloff'], low=0.0)
        if f['height_start'] != f['height_end']:
            amount = g.math('MULTIPLY', amount, ramp(g, height, f['height_end'], f['height_start'],
                                                     f['vertical_exponent'], low=0.0))
        shader = layer(shader, list(f['color']) + [1.0], g.math('MULTIPLY', amount, f['opacity']))

    if cube and sky_mips:
        f = cube
        amount = ramp(g, distance, f['start'], f['end'], f['falloff'])
        if f['height_width'] > 0:
            hs, he = f['height_start'], f['height_start'] + f['height_width']
            # Deadlock's deferred_fogging.vfx takes the larger of distance and height fog and fogs pixels above the
            # height start at any distance, so its height term rises above it (VRF multiplies by a falling one)
            amount = g.math('MAXIMUM', amount, ramp(g, height, hs, he, f['height_exponent']))
        # the game blurs nearer fog more: mip (1 - amount * lod bias) * (log2(face size) - 3)
        lod = g.math('MULTIPLY', g.math('SUBTRACT', 1.0, g.math('MULTIPLY', amount, f['lod_bias']), clamp=True),
                     math.log2(sky_face) - 3)
        view = g.vec('SCALE', g.node('ShaderNodeNewGeometry').outputs['Incoming'], -1.0)
        vector = sky_vector(g, view)
        (sharp_lod, sharp), (blur_lod, blurred) = sky_mips
        t = g.math('MULTIPLY', g.math('SUBTRACT', lod, sharp_lod), 1.0 / (blur_lod - sharp_lod), clamp=True)
        color = g.mix('MIX', env_image(g, sharp, vector), env_image(g, blurred, vector), t)
        color = g.vec('SCALE', color, sky_strength)
        shader = layer(shader, color, g.math('MULTIPLY', amount, f['opacity']))

    g.links.new(shader, out.inputs['Shader'])
    g.put(out.inputs['Attenuation'], attenuation[0])
    return tree


def alpha_source(mat):
    bsdf = surface_bsdf(mat)[2]
    if bsdf is not None:
        return source_of(bsdf.inputs['Alpha']), bsdf.inputs['Alpha'].default_value
    return None, 1.0


def add_fog(mat, group):
    output = material_output(mat)
    surface = source_of(output.inputs['Surface']) if output else None
    if surface is None:
        return False
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    node = nodes.new('ShaderNodeGroup')
    node.node_tree = group
    node.location = output.location.x, output.location.y - 400
    links.new(surface, node.inputs['Shader'])
    alpha, default = alpha_source(mat)
    if alpha is not None:
        links.new(alpha, node.inputs['Alpha'])
    else:
        node.inputs['Alpha'].default_value = default
    links.new(node.outputs[0], output.inputs['Surface'])
    return True
