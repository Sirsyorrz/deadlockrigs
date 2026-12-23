"""blender -b -P build.py -- <hero>

Imports the S2V export, drops the bone display sphere, names the armature after the hero and the meshes after
their vmdl parts, hides meshes that are not in the default bodygroup choice, adds facial shape keys when the
hero has a face config, and writes build/<hero>.blend (the rig step's input). DLRIG_EXPORTS=1 also writes
out/<hero>.glb and .fbx.
"""
import os
import re
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(__file__))
from bodygroups import mesh_parts, split_meshes  # noqa: E402
from collar import fix_collar  # noqa: E402
from gltf_normals import hard_edges  # noqa: E402
from hero import from_argv  # noqa: E402
from tongue_mesh import add_part, interior_material, tongue_material  # noqa: E402

hero, _ = from_argv()
os.makedirs(os.path.dirname(hero.base_blend), exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
with hard_edges():
    bpy.ops.import_scene.gltf(filepath=hero.raw_glb)

# Source2Viewer writes the game's sRGB vertex colours (hair tints) unconverted, and glTF colours are linear, so they
# came out washed out (Pocket's dark brown hair as grey); the game's shader linearises them
for me in {o.data for o in bpy.data.objects if o.type == 'MESH'}:
    for ca in me.color_attributes:
        c = np.empty(len(ca.data) * 4, np.float32)
        ca.data.foreach_get('color', c)
        ca.data.foreach_set('color_srgb', c)

arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
for b in arm.pose.bones:
    b.custom_shape = None
arm.name = hero.name
arm.data.name = hero.name

parts = mesh_parts(open(hero.vmdl).read())
alt = bpy.data.collections.new('Alternate parts')
bpy.context.scene.collection.children.link(alt)
for o in list(bpy.data.objects):
    if o.type != 'MESH':
        continue
    if o.parent is None:
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    part = next((p for p in sorted(parts, key=len, reverse=True) if o.name.endswith('.' + p)), None)
    if part is None:
        print('mesh without a vmdl part:', o.name)
        part = o.name.rsplit('.', 1)[-1]
    if part in hero.drop:
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    o.name = hero.rename.get(part, part)
    o.data.name = o.name
    if not parts.get(part, True):
        for c in o.users_collection:
            c.objects.unlink(o)
        alt.objects.link(o)
        o.hide_set(True)
        o.hide_viewport = o.hide_render = True
if not alt.objects:
    bpy.data.collections.remove(alt)

# faces hidden behind the game's shut lips that an opened mouth would show (Harrow's grey dev slab of teeth)
drop_mats = set(hero.cfg.get('drop_materials', []))
for o in [o for o in bpy.data.objects if o.type == 'MESH' and drop_mats & {m.name for m in o.data.materials if m}]:
    bm = bmesh.new()
    bm.from_mesh(o.data)
    gone = {i for i, m in enumerate(o.data.materials) if m and m.name in drop_mats}
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in gone], context='FACES')
    bm.to_mesh(o.data)
    bm.free()

split_meshes(hero)
print('meshes', sorted(o.name for o in bpy.data.objects if o.type == 'MESH' and not o.hide_viewport),
      'hidden', sorted(o.name for o in bpy.data.objects if o.type == 'MESH' and o.hide_viewport))

if hero.face:
    keys_path = os.path.join(hero.data, 'keys.npz')
    head = bpy.data.objects[hero.face['mesh']]
    me = head.data
    inv = np.array(head.matrix_world.inverted().to_3x3())
    n_head = len(me.vertices)
    # handkeys rest_iris: eyeballs turned so the painted iris looks along the gaze
    rest_path = keys_path.replace('.npz', '_rest.npy')
    if os.path.exists(rest_path):
        assert not me.shape_keys, 'keys_rest.npy on a head that already has shape keys'
        co = np.empty(n_head * 3, np.float32)
        me.vertices.foreach_get('co', co)
        me.vertices.foreach_set('co', (co.reshape(-1, 3) + np.load(rest_path) @ inv.T).astype(np.float32).ravel())
        me.update()
    # keys.py opened sculpted closed lips by dropping the faces joining them (dump.py's triangles are the polygons)
    cut_path = keys_path.replace('.npz', '_cut.npy')
    if os.path.exists(cut_path):
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for i in np.load(cut_path)], context='FACES_ONLY')
        bm.to_mesh(me)
        bm.free()
        assert len(me.vertices) == n_head
    # or split them along the upper lip's edge: copies of those vertices for the lower lip's faces
    split_path = keys_path.replace('.npz', '_split.npz')
    if os.path.exists(split_path):
        sp = np.load(split_path)
        src = sp['src']
        me.vertices.add(len(src))
        wl = np.array(head.matrix_world.inverted())
        for i, (v, off) in enumerate(zip(src, sp['off'])):
            nv = me.vertices[n_head + i]
            nv.co = me.vertices[int(v)].co + Vector(off @ wl[:3, :3].T)
            for g in me.vertices[int(v)].groups:
                head.vertex_groups[g.group].add([nv.index], g.weight, 'REPLACE')
        for f, k, nv in sp['rewire']:
            me.loops[me.polygons[int(f)].loop_start + int(k)].vertex_index = int(nv)
        me.update(calc_edges=True)
        n_head = len(me.vertices)
        print('split the lips:', len(src), 'vertices')
    # rig.py's facerig.carry_straps looks for the skin among these, not the generated bag and tongue after them
    head['face_head_verts'] = n_head
    # generated parts after the head's own vertices, in the order keys.py's keys expect: mouth bag, then tongue
    extra = []
    for suffix, mat in (('_mouth.npz', interior_material), ('_tongue.npz', tongue_material)):
        part_path = keys_path.replace('.npz', suffix)
        if os.path.exists(part_path):
            extra.append(add_part(head, part_path, mat()))
    # the game's own tongue piece (handkeys "tongue_piece"): Lady Geist's is painted the teeth's grey
    piece_path = keys_path.replace('.npz', '_tongue_piece.npy')
    if os.path.exists(piece_path):
        on = np.zeros(len(me.vertices), bool)
        on[:len(np.load(piece_path))] = np.load(piece_path)
        mat = tongue_material()
        me.materials.append(mat)
        mi = len(me.materials) - 1
        for p in me.polygons:
            if on[list(p.vertices)].all():
                p.material_index = mi
    # a game tongue skinned to tongue bones whose uvs spread over the whole skin atlas (Abrams: blue-grey with a pink
    # spot): heroes.json face "tongue_mesh" names its mesh
    tongue_ob = bpy.data.objects.get(hero.face.get('tongue_mesh', ''))
    if tongue_ob is not None:
        tm = tongue_ob.data
        groups = {g.index for g in tongue_ob.vertex_groups if g.name.lower().startswith('tongue')}
        on = [sum(g.weight for g in v.groups if g.group in groups) > 0.5 for v in tm.vertices]
        mat = tongue_material()
        tm.materials.append(mat)
        mi = len(tm.materials) - 1
        painted = 0
        for p in tm.polygons:
            if all(on[v] for v in p.vertices):
                p.material_index = mi
                painted += 1
        print('tongue material on', tongue_ob.name, painted, 'faces')
    n = len(me.vertices)
    # game morphs and face bones come with the game's own skinning; only keys.py heads get the collar fix
    if hero.face.get('builder', 'keys.py') == 'keys.py':
        others = [o for o in bpy.data.objects if o.type == 'MESH' and o != head and not o.hide_viewport and o.vertex_groups]
        scale = arm.data.bones[hero.face.get('bone', 'head')].head_local.z / 2.094
        print('collar: head vertices covered', fix_collar(head, others, scale, n_head))
    base = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', base)
    keys = np.load(keys_path)
    if not me.shape_keys:
        head.shape_key_add(name='Basis', from_mix=False)
    # per-hero strength of a key (and its in-between): a sculpted open grin (Drifter) can't take a full pucker
    tune = hero.face.get('tune', {})
    for name in keys.files:
        d = np.concatenate([keys[name]] + [part[name] for part in extra])
        d = d * tune.get(name, tune.get(name[:-4], 1.0) if name.endswith('_mid') else 1.0)
        assert d.shape == (n, 3), (name, d.shape, n)
        # a game morph can share its ARKit name (jawOpen)
        kb = me.shape_keys.key_blocks.get(name) or head.shape_key_add(name=name, from_mix=False)
        kb.data.foreach_set('co', (base.reshape(-1, 3) + d @ inv.T).astype(np.float32).ravel())
    print('shape keys', len(keys.files))
    # props held in the mouth (Venator's cigar, heroes.json face "ride") move as one piece with the lips they touch
    head_world = base.reshape(-1, 3)[:n_head] @ np.array(head.matrix_world)[:3, :3].T + np.array(head.matrix_world)[:3, 3]
    for part in hero.face.get('ride', []):
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            print('WARNING: no mesh', part, 'to ride the lips')
            continue
        q = np.array([ob.matrix_world @ v.co for v in ob.data.vertices])
        d = np.linalg.norm(head_world[:, None] - q[None], axis=2).min(1)
        touch = d < max(d.min() + 0.002, 0.003)
        oinv = np.array(ob.matrix_world.inverted().to_3x3())
        ob_base = np.array([v.co for v in ob.data.vertices], np.float32)
        if not ob.data.shape_keys:
            ob.shape_key_add(name='Basis', from_mix=False)
        for name in keys.files:
            off = keys[name][:n_head][touch].mean(0)
            kb = ob.data.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
            kb.data.foreach_set('co', (ob_base + off @ oinv.T).astype(np.float32).ravel())
        print('riding the lips:', ob.name, int(touch.sum()), 'head vertices')
    # a prop on a face bone's skin (Ivy's nose ring on her snout, heroes.json face "pin": {part: bone}) goes wholly to
    # that bone, which facerig.py adds to the rig
    for part, bone in hero.face.get('pin', {}).items():
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            print('WARNING: no mesh', part, 'to pin')
            continue
        for g in list(ob.vertex_groups):
            ob.vertex_groups.remove(g)
        ob.vertex_groups.new(name=bone).add(range(len(ob.data.vertices)), 1.0, 'REPLACE')
        print('pinned', ob.name, 'to', bone)
    # straps on the face (The Doorman's chinstrap, heroes.json face "follow": {mesh: [bones]}) take the keys of the
    # skin under them, fading out where they lift off it
    if hero.face.get('follow'):
        from facerig import skin_followers
        scale = arm.data.bones[hero.face.get('bone', 'head')].head_local.z / 2.094
    for part, spec in hero.face.get('follow', {}).items():
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            print('WARNING: no mesh', part, 'to follow the face')
            continue
        nv = len(ob.data.vertices)
        followers = skin_followers(ob, spec, head_world, scale)
        if not followers:
            print('WARNING:', part, 'does not touch the face')
            continue
        oinv = np.array(ob.matrix_world.inverted().to_3x3())
        ob_base = np.array([v.co for v in ob.data.vertices], np.float32)
        if not ob.data.shape_keys:
            ob.shape_key_add(name='Basis', from_mix=False)
        # rigid pieces take only the jaw's keys: handkeys made the rest with them held still (Celeste's pucker
        # pulls the corners in past her teeth)
        only = spec.get('rigid', {}).get('keys') if isinstance(spec, dict) else None
        for name in keys.files:
            off = np.zeros((nv, 3))
            for verts, ts, near, share in followers if only is None or name.startswith(tuple(only)) else []:
                off[verts] = (share @ keys[name][:n_head][near]) * ts[:, None]
            kb = ob.data.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
            kb.data.foreach_set('co', (ob_base + off @ oinv.T).astype(np.float32).ravel())
        print('following the face:', ob.name, sum(len(f[0]) for f in followers), 'vertices')
    # bonekeys.py: keys on the other meshes the face bones move (eyes, teeth, tongue). The head gets every key too, as
    # the one rig.py drives; the others follow it
    for f in sorted(os.listdir(hero.data)):
        if not f.startswith('keysmesh_'):
            continue
        part = f[len('keysmesh_'):-len('.npz')]
        ob = bpy.data.objects.get(hero.rename.get(part, part))
        if ob is None:
            continue
        mk = np.load(os.path.join(hero.data, f))
        oinv = np.array(ob.matrix_world.inverted().to_3x3())
        ob_base = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get('co', ob_base)
        if not ob.data.shape_keys:
            ob.shape_key_add(name='Basis', from_mix=False)
        for name in mk.files:
            kb = ob.data.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
            kb.data.foreach_set('co', (ob_base.reshape(-1, 3) + mk[name] @ oinv.T).astype(np.float32).ravel())
            if name not in me.shape_keys.key_blocks:
                head.shape_key_add(name=name, from_mix=False)
        print('shape keys on', ob.name, len(mk.files))

# The mouth bag shares the skin texture, so an open mouth showed a flat skin-coloured wall. Per vertex:
# 0 outside the bag, 1 the lips' inner faces, 2 deeper in; faces reaching deeper in go dark. Game-morph faces have
# their own mouth interior.
bag_path = os.path.join(hero.data, 'keys_bag.npy')
if hero.face and os.path.exists(bag_path):
    bag = np.load(bag_path)
    mat = interior_material()
    if mat.name not in me.materials:
        me.materials.append(mat)
    mi = list(me.materials).index(mat)
    for poly in me.polygons:
        if poly.vertices[0] >= n_head:
            continue
        if all(bag[v] for v in poly.vertices) and any(bag[v] == 2 for v in poly.vertices):
            poly.material_index = mi
    cap_path = os.path.join(hero.data, 'keys_bag_cap.npy')
    if os.path.exists(cap_path):
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        cap = bm.faces.new([bm.verts[int(v)] for v in np.load(cap_path)])
        cap.material_index = mi
        cap.normal_update()
        # facing the front, into the mouth
        if (head.matrix_world.to_3x3() @ cap.normal).y > 0:
            cap.normal_flip()
        bm.to_mesh(me)
        bm.free()
        print('closed the back of the mouth bag:', len(np.load(cap_path)), 'vertices')

# heroes.json "material": the game swaps in a material of its own (Ivy's stone form is her model in a particle with a
# stone override), decompiled next to the raw export: its colour texture in its tint on every mesh
if hero.cfg.get('material'):
    vmat = hero.path('raw', hero.cfg['material'])
    params = dict(re.findall(r'^\s*"(\w+)"\s*"([^"]*)"', open(vmat).read(), re.M))
    mat = bpy.data.materials.new(os.path.basename(vmat)[:-len('.vmat')])
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']
    tex = nt.nodes.new('ShaderNodeTexImage')
    # Source2Viewer 21 writes a material's textures at their own path, older builds beside the vmat
    color = hero.path('raw', params['TextureColor1'])
    if not os.path.exists(color):
        color = os.path.join(os.path.dirname(vmat), os.path.basename(params['TextureColor1']))
    tex.image = bpy.data.images.load(color)
    tint = nt.nodes.new('ShaderNodeMix')
    tint.data_type, tint.blend_type = 'RGBA', 'MULTIPLY'
    tint.inputs['Factor'].default_value = 1
    rgb = [float(x) for x in params.get('g_vColorTint1', '[1 1 1 0]').strip('[]').split()[:3]]
    tint.inputs['B'].default_value = (*rgb, 1)
    nt.links.new(tex.outputs['Color'], tint.inputs['A'])
    nt.links.new(tint.outputs['Result'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 1.0
    for o in bpy.data.objects:
        if o.type == 'MESH':
            o.data.materials.clear()
            o.data.materials.append(mat)
    print('material', mat.name, 'on every mesh')

# extra models (heroes.json "extra_models": Bebop's fired hook hand, his sticky bomb): each one's bones join the
# hero's armature as <key>__<bone> under a <key>__root bone (a static model gets just that), hidden until shown.
# "at": a bone of the hero; the model sits there at rest, or with "align" its own bone of that name lands on it
for key, cfg, glb in hero.extra_models:
    if not os.path.exists(glb):
        print('WARNING: no', glb, '(run extract)')
        continue
    before = set(bpy.data.objects)
    with hard_edges():
        bpy.ops.import_scene.gltf(filepath=glb)
    new = [o for o in bpy.data.objects if o not in before]
    src_arm = next((o for o in new if o.type == 'ARMATURE'), None)
    meshes = [o for o in new if o.type == 'MESH' and o.parent is not None or o.type == 'MESH' and src_arm is None]
    for o in new:
        if o not in meshes and o != src_arm:
            bpy.data.objects.remove(o, do_unlink=True)
    at = arm.data.bones[cfg['at']].matrix_local if cfg.get('at', '') in arm.data.bones else Matrix()
    if src_arm and cfg.get('align') and cfg['at'] in src_arm.data.bones:
        place = at @ (src_arm.matrix_world @ src_arm.data.bones[cfg['at']].matrix_local).inverted()
    else:
        place = Matrix.Translation(at.translation)
    # "offset": metres from there (the core floats above the patron's feet, CoreVerticalOffset in npc_units.vdata)
    place = Matrix.Translation(cfg.get('offset', (0, 0, 0))) @ place
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(mw)
        o.matrix_world = Matrix()
        o.data.transform(place)
        o.name = o.data.name = f'{key}__{o.name.rsplit(".", 1)[-1]}'
        o['dlrig_extra'] = key
        for m in [m for m in o.modifiers if m.type == 'ARMATURE']:
            o.modifiers.remove(m)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    root = eb.new(f'{key}__root')
    root.head = place.translation
    root.tail = place.translation + Vector((0, 0, 0.1 * arm.data.bones['head'].head_local.z / 2.094))
    if src_arm:
        sw = place @ src_arm.matrix_world
        made = {}
        for b in src_arm.data.bones:
            nb = eb.new(f'{key}__{b.name}')
            m = sw @ b.matrix_local
            nb.head = sw @ b.head_local
            nb.tail = sw @ b.tail_local
            nb.align_roll(m.to_3x3() @ Vector((0, 0, 1)))
            made[b.name] = nb
        for b in src_arm.data.bones:
            made[b.name].parent = made[b.parent.name] if b.parent else root
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in meshes:
        if src_arm:
            for g in o.vertex_groups:
                g.name = f'{key}__{g.name}'
        else:
            g = o.vertex_groups.new(name=f'{key}__root')
            g.add(list(range(len(o.data.vertices))), 1.0, 'REPLACE')
        o.parent = arm
        mod = o.modifiers.new('Armature', 'ARMATURE')
        mod.object = arm
        o.hide_set(True)
        o.hide_viewport = o.hide_render = True
    if src_arm:
        bpy.data.objects.remove(src_arm, do_unlink=True)
    print('extra model', key, [o.name for o in meshes])

bpy.ops.wm.save_as_mainfile(filepath=hero.base_blend)
print('wrote', hero.base_blend)
if os.environ.get('DLRIG_EXPORTS') == '1':
    os.makedirs(hero.out, exist_ok=True)
    stem = os.path.join(hero.out, hero.slug)
    bpy.ops.export_scene.gltf(filepath=stem + '.glb', export_format='GLB', export_morph_normal=True,
                              export_apply=False, export_animations=False, use_visible=True)
    bpy.ops.export_scene.fbx(filepath=stem + '.fbx', path_mode='COPY', embed_textures=True,
                             add_leaf_bones=False, bake_anim=False, use_visible=True)
    print('wrote', stem + '.glb/.fbx')
