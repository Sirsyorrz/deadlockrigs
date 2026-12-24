# SPDX-License-Identifier: GPL-3.0-or-later
"""The game's NPR hero light (pbr.vfx with F_USE_NPR_LIGHTING, decompiled from game version 6821) as a node group. The
add-on puts it on rigs standing in a map (addon/riglight.py), the map import on the map's own NPR props.

What the game does for the ambient part, and so does the group:
- It does not sample the probes along the normal. A toon value from the normal against a "primary light" (up, leaned
  35% toward the camera) picks a direction between 45 degrees down and 45 degrees up, facing the camera, and the
  ambient cube is sampled along that.
- Exposure control replaces that sample's luminance with fixed targets (1 up, 0.5 sideways, 0.1 down, over the
  tonemap scalar) and keeps its chromaticity, so heroes read the same in dark and bright rooms.
- A per-material transmissive colour lit from above fills the shadow side.
- Occlusion only reaches the ambient through the toon value and a 25% multi-bounce term.
- Rim light: the light on the point times a wrap term toward the silhouette, on upward facing normals only, not
  multiplied by albedo. The game also rims the direct light and occludes rims by screen depth; this only rims the
  ambient.
- Reflections, when the map has 'Deadlock reflections' (tools/map_reflections.py): the cubemaps through the split
  sum, scaled by the ambient's luminance over what the cubemaps saw, capped at 1 (the per-view cap from
  lb_cubemap_normalization_max, which Deadlock's gameinfo.gi sets to 1), 32 under exposure control. No multiple scattering, unlike map surfaces, and none at full roughness where the
  material asks (F_NO_SPECULAR_AT_FULL_ROUGHNESS). Every term checks out against the shader, yet that reads about
  ten times too shiny next to the game, which also has screen space AO on it and its direct and rim light under
  it; REFLECTION_STRENGTH is matched to in-game screenshots by eye.
"""
REFLECTION_STRENGTH = 0.1

# materials/dev/npr_dummy.vmat, which the engine feeds to every NPR material (game version 6821)
NPR = {'diffuse_step_sharpness': 0.9, 'diffuse_pbr_blend': 0.25, 'primary_light_camera_weight': 0.35,
       'exposure_targets': (1.0, 0.5, 0.1), 'rim_wrap': 0.7, 'rim_falloff': 0.7, 'rim_strength': 2.0,
       'rim_up_ramp': (0.2, 0.2)}
TO_XYZ = ((0.4124, 0.3576, 0.1805), (0.2126, 0.7152, 0.0722), (0.0193, 0.1192, 0.9505))
TO_RGB = ((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415), (0.0557, -0.2040, 1.0570))


def source_of(socket):
    return socket.links[0].from_socket if socket.is_linked else None


class Graph:
    def __init__(self, tree):
        self.nodes, self.links = tree.nodes, tree.links

    def put(self, socket, value):
        if hasattr(value, 'node'):
            self.links.new(value, socket)
        elif value is not None:
            socket.default_value = value if not isinstance(value, (int, float)) or socket.type == 'VALUE' \
                else (value,) * 3

    def math(self, op, a, b=None, c=None):
        n = self.nodes.new('ShaderNodeMath')
        n.operation = op
        for socket, v in zip(n.inputs, (a, b, c)):
            self.put(socket, v)
        return n.outputs[0]

    def vec(self, op, a, b=None, scale=None):
        n = self.nodes.new('ShaderNodeVectorMath')
        n.operation = op
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs[3], scale)
        return n.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH') else 'Vector']

    def combine(self, x, y, z):
        n = self.nodes.new('ShaderNodeCombineXYZ')
        for socket, v in zip(n.inputs, (x, y, z)):
            self.put(socket, v)
        return n.outputs[0]

    def split(self, v):
        n = self.nodes.new('ShaderNodeSeparateXYZ')
        self.links.new(v, n.inputs[0])
        return n.outputs

    def value(self, name, default):
        n = self.nodes.new('ShaderNodeValue')
        n.name = n.label = name
        n.outputs[0].default_value = default
        return n.outputs[0]

    def sat(self, x):
        return self.math('MAXIMUM', self.math('MINIMUM', x, 1.0), 0.0)

    def camera_only(self, x):
        """x on camera rays, 0 on the rest: the probe light is the game's ambient, not a light source. Cycles would
        otherwise light the map and other rigs with it (EEVEE doesn't)."""
        return self.math('MULTIPLY', x, self.nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'])

    def lerp(self, a, b, f):
        return self.math('ADD', a, self.math('MULTIPLY', self.math('SUBTRACT', b, a), f))

    def vlerp(self, a, b, f):
        return self.vec('ADD', a, self.vec('SCALE', self.vec('SUBTRACT', b, a), scale=f))

    def select(self, f, a, b):
        """a where f is 1, b where it is 0."""
        return self.lerp(b, a, f)

    def vselect(self, f, a, b):
        return self.vlerp(b, a, f)

    def step_curve(self, x, sharpness):
        """The game's toon step: an S-curve through 0.5 with slope 1 / (1 - sharpness) there."""
        s = 1.0 / (1.0 - sharpness)
        k = 0.5 ** (1.0 - s)
        low = self.math('MULTIPLY', self.math('POWER', x, s), k)
        high = self.math('SUBTRACT', 1.0, self.math('MULTIPLY', self.math('POWER', self.math('SUBTRACT', 1.0, x), s),
                                                    k))
        return self.select(self.math('LESS_THAN', x, 0.5), low, high)

    def xyY(self, rgb):
        X, Y, Z = (self.vec('DOT_PRODUCT', rgb, row) for row in TO_XYZ)
        total = self.math('MAXIMUM', self.math('ADD', self.math('ADD', X, Y), Z), 1e-8)
        return self.math('DIVIDE', X, total), self.math('DIVIDE', Y, total), Y

    def exposure_controlled(self, rgb, reference, target):
        """rgb at luminance `target`, its chromaticity pulled toward the reference's where it is dimmer than it."""
        x, y, lum = self.xyY(rgb)
        rx, ry, rlum = reference
        f = self.sat(self.math('DIVIDE', lum, self.math('MAXIMUM', rlum, 1e-8)))
        cx, cy = self.lerp(rx, x, f), self.lerp(ry, y, f)
        k = self.math('DIVIDE', target, self.math('MAXIMUM', cy, 1e-8))
        xyz = self.combine(self.math('MULTIPLY', k, cx), target,
                           self.math('MULTIPLY', k, self.math('SUBTRACT', self.math('SUBTRACT', 1.0, cx), cy)))
        return self.combine(*(self.vec('DOT_PRODUCT', xyz, row) for row in TO_RGB))

    def ambient_cube(self, faces, d):
        """The six faces (+X +Y +Z -X -Y -Z) weighted by the squared direction, as the game samples them."""
        total = None
        for axis, comp in enumerate(self.split(d)):
            face = self.vselect(self.math('GREATER_THAN', comp, 0.0), faces[axis], faces[axis + 3])
            part = self.vec('SCALE', face, scale=self.math('MULTIPLY', comp, comp))
            total = part if total is None else self.vec('ADD', total, part)
        return total


def add_reflections(g, reflections, inp, ambient, normal, ao, control):
    """The game's hero env map specular; see the module docstring."""
    albedo, metallic = inp.outputs['Base Color'], inp.outputs['Metallic']
    rough = g.sat(inp.outputs['Roughness'])
    f0 = g.vlerp((0.04, 0.04, 0.04), albedo, metallic)
    ax, ay, az = g.split(albedo)
    f0 = g.vec('SCALE', f0, scale=g.sat(g.math('MULTIPLY', g.math('MAXIMUM', ax, g.math('MAXIMUM', ay, az)), 25.0)))
    node = g.nodes.new('ShaderNodeGroup')
    node.name = node.label = 'Reflections'
    node.node_tree = reflections
    g.put(node.inputs['Normal'], normal)
    g.put(node.inputs['Roughness'], rough)
    g.put(node.inputs['Specular Color'], f0)
    luma = g.vec('DOT_PRODUCT', ambient, (0.2125, 0.7154, 0.0721))
    baked = node.outputs['Baked Luma']
    norm = g.math('MINIMUM', g.math('DIVIDE', luma, g.math('MAXIMUM', baked, 1e-6)), g.lerp(1.0, 32.0, control))
    norm = g.select(g.math('GREATER_THAN', baked, 0.0), norm, 1.0)
    kill = g.sat(g.math('MULTIPLY_ADD', g.math('SUBTRACT', rough, 0.99608), -255.0, 1.0))
    kill = g.lerp(1.0, kill, inp.outputs['No Rough Specular'])
    to_camera = g.nodes.new('ShaderNodeNewGeometry').outputs['Incoming']
    n_dot_v = g.sat(g.vec('DOT_PRODUCT', normal, to_camera))
    occlusion = g.sat(g.math('ADD', g.math('SUBTRACT', g.math('POWER', g.math('ADD', n_dot_v, ao),
                                                                g.math('MULTIPLY', rough, rough)), 1.0), ao))
    scale = g.math('MULTIPLY', g.math('MULTIPLY', norm, kill), occlusion)
    return g.vec('SCALE', g.vec('MULTIPLY', node.outputs['Radiance'], node.outputs['Single Scatter']), scale=scale)


def build_hero_group(tree, faces_group, reflections=None):
    """Fills the tree: a material's inputs -> Emission. faces_group gives the ambient cube (map_probes, faces=True)."""
    for name, kind, default in (('Base Color', 'NodeSocketColor', None), ('Alpha', 'NodeSocketFloat', 1.0),
                                ('Metallic', 'NodeSocketFloat', 0.0), ('Roughness', 'NodeSocketFloat', 0.5),
                                ('Occlusion', 'NodeSocketFloat', 1.0),
                                ('Normal', 'NodeSocketVector', None), ('Rim Mask', 'NodeSocketFloat', 1.0),
                                ('Transmissive', 'NodeSocketColor', (0.0, 0.0, 0.0, 1.0)),
                                ('No Rough Specular', 'NodeSocketFloat', 0.0)):
        sock = tree.interface.new_socket(name=name, in_out='INPUT', socket_type=kind)
        if default is not None:
            sock.default_value = default
    tree.interface.new_socket(name='Emission', in_out='OUTPUT', socket_type='NodeSocketColor')
    g = Graph(tree)
    inp, out = g.nodes.new('NodeGroupInput'), g.nodes.new('NodeGroupOutput')
    strength = g.value('Strength', 1.0)
    tonemap_scale = g.value('Tonemap scale', 1.0)
    control = g.value('Exposure control', 1.0)
    probes = g.nodes.new('ShaderNodeGroup')
    probes.name = probes.label = 'Probes'
    probes.node_tree = faces_group
    # +X +Y +Z -X -Y -Z
    faces = list(probes.outputs)

    normal = g.vec('NORMALIZE', inp.outputs['Normal'])
    nx, ny, nz = g.split(normal)
    ao = inp.outputs['Occlusion']
    to_camera = g.nodes.new('ShaderNodeNewGeometry').outputs['Incoming']
    ix, iy, _ = g.split(to_camera)
    across = g.vec('NORMALIZE', g.combine(ix, iy, 0.0))
    w = NPR['primary_light_camera_weight']
    primary = g.vec('NORMALIZE', g.vlerp((0.0, 0.0, 1.0), across, w))

    lit = g.math('MULTIPLY_ADD', g.vec('DOT_PRODUCT', primary, normal), 0.5, 0.5)
    lit = g.sat(g.math('MULTIPLY_ADD', g.math('MULTIPLY', lit, ao), 2.0, -0.5))
    toon = g.step_curve(lit, NPR['diffuse_step_sharpness'])
    below = g.vlerp((0.0, 0.0, -1.0), across, g.math('ADD', toon, 0.5))
    above = g.vlerp(across, (0.0, 0.0, 1.0), g.math('SUBTRACT', toon, 0.5))
    d = g.vec('NORMALIZE', g.vselect(g.math('LESS_THAN', toon, 0.5), below, above))

    average = g.vec('SCALE', faces[0], scale=1.0)
    for f in faces[1:]:
        average = g.vec('ADD', average, f)
    reference = g.xyY(g.vec('SCALE', average, scale=1 / 6))
    up_t, side_t, down_t = NPR['exposure_targets']
    dx, dy, dz = g.split(d)
    target = g.math('ADD', g.math('MULTIPLY', side_t, g.math('ADD', g.math('MULTIPLY', dx, dx),
                                                                  g.math('MULTIPLY', dy, dy))),
                    g.math('MULTIPLY', g.select(g.math('GREATER_THAN', dz, 0.0), up_t, down_t),
                           g.math('MULTIPLY', dz, dz)))
    sample = g.ambient_cube(faces, d)
    bounce = g.vselect(control, g.exposure_controlled(sample, reference, g.math('DIVIDE', target, tonemap_scale)),
                       sample)
    up = g.vselect(control, g.exposure_controlled(faces[2], reference, g.math('DIVIDE', up_t, tonemap_scale)),
                   faces[2])
    shade = g.math('SUBTRACT', 1.0, g.math('MULTIPLY', g.math('ADD', toon, 0.5), 0.5))
    ambient = g.vec('ADD', bounce, g.vec('SCALE', g.vec('MULTIPLY', up, inp.outputs['Transmissive']), scale=shade))

    albedo = inp.outputs['Base Color']
    ao2 = g.math('MULTIPLY', ao, ao)
    def affine(scale, offset):
        return g.vec('ADD', g.vec('SCALE', albedo, scale=scale), (offset,) * 3)
    # the game's multi-bounce occlusion fit (Jimenez et al. 2016)
    multibounce = g.vec('ADD', g.vec('SUBTRACT', g.vec('SCALE', affine(2.0404, -0.3324), scale=g.math('MULTIPLY', ao2, ao)),
                                     g.vec('SCALE', affine(4.7951, -0.6417), scale=ao2)),
                        g.vec('SCALE', affine(2.7552, 0.6903), scale=ao))
    occlusion = g.vlerp((1.0, 1.0, 1.0), multibounce, NPR['diffuse_pbr_blend'])
    diffuse = g.vec('SCALE', albedo, scale=g.math('SUBTRACT', 1.0, inp.outputs['Metallic']))
    lit_ambient = g.vec('MULTIPLY', g.vec('MULTIPLY', ambient, occlusion), diffuse)

    wrap = NPR['rim_wrap']
    facing = g.vec('DOT_PRODUCT', normal, g.vec('SCALE', to_camera, scale=-1.0))
    rim = g.math('POWER', g.sat(g.math('DIVIDE', g.math('ADD', facing, wrap), (1 + wrap) ** 2)), NPR['rim_falloff'])
    lo, hi = NPR['rim_up_ramp']
    upward = g.math('GREATER_THAN', nz, lo) if hi == lo else g.sat(g.math('DIVIDE', g.math('SUBTRACT', nz, lo),
                                                                             hi - lo))
    rim = g.math('MULTIPLY', g.math('MULTIPLY', rim, upward),
                 g.math('MULTIPLY', g.math('MULTIPLY', ao, inp.outputs['Rim Mask']), NPR['rim_strength']))
    total = g.vec('ADD', lit_ambient, g.vec('SCALE', ambient, scale=rim))
    if reflections is not None:
        specular = add_reflections(g, reflections, inp, bounce, normal, ao, control)
        total = g.vec('ADD', total, g.vec('SCALE', specular, scale=g.value('Reflection strength', REFLECTION_STRENGTH)))
    total = g.vec('SCALE', total, scale=g.math('MULTIPLY', inp.outputs['Alpha'], g.camera_only(strength)))
    g.links.new(total, out.inputs['Emission'])
    return tree


def occlusion_source(mat):
    for n in mat.node_tree.nodes:
        if n.type == 'GROUP' and n.node_tree and n.node_tree.name.startswith('glTF') and 'Occlusion' in n.inputs:
            return source_of(n.inputs['Occlusion'])
    return None


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def npr_inputs(mat):
    """Rim mask and transmissive colour. Only the ones the compiler made from a constant are known; the rig has no
    copy of authored mask and transmissive textures, so those get full rim and no transmission."""
    vmat = mat.get('vmat') or {}
    textures, vectors = vmat.get('TextureParams') or {}, vmat.get('VectorParams') or {}
    rim, transmissive = 1.0, (0.0, 0.0, 0.0)
    no_rough_spec = float(bool((vmat.get('IntParams') or {}).get('F_NO_SPECULAR_AT_FULL_ROUGHNESS')))
    if '_vmat_g_ttintmaskrimlightmask' in str(textures.get('g_tTintMaskRimLightMask', '')):
        rim = float((vectors.get('TextureRimLightMask1') or (1.0,))[0])
    if 'dlr_rim' in mat:
        # the rig build's own materials without a vmat (tools/tongue_mesh.py: the mouth inside rimmed near white)
        rim = float(mat['dlr_rim'])
    if '_vmat_g_tnprtransmissivecolor' in str(textures.get('g_tNprTransmissiveColor', '')):
        # the generated texture is sRGB (its reflectivity is the linearized constant)
        transmissive = tuple(srgb_to_linear(float(c)) for c in
                             list(vectors.get('TextureNprTramsissiveColor1') or (0.0, 0.0, 0.0))[:3])
    return rim, transmissive, no_rough_spec
