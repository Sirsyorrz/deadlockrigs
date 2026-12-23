"""A game model (vmdl_c) as Blender meshes with its materials, for Add Game Model outside the Deadlock render engine.

Source2Viewer exports the model as a glb (LOD 0, materials and textures); Blender's glTF importer reads it and packs
the textures, so the .blend doesn't depend on the export. Meshes the game doesn't draw by default (other bodygroup
choices) are left out, the same choice modelgeo makes for the Cryptomatte geometry."""
import importlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

import bpy

from . import gamelaunch, modelgeo

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
MATERIAL_KEY = 'dlr_model_material'  # material property: '<model>:<glTF material name>', shared by later imports


def _addon():
    return importlib.import_module(__package__)


def _glb_meshes(path):
    """glTF mesh names of a glb, in order."""
    with open(path, 'rb') as f:
        head = f.read(20)
        length, = struct.unpack_from('<I', head, 12)
        doc = json.loads(f.read(length))
    return [m.get('name', '') for m in doc.get('meshes', ())]


def _export(vpk, model, out):
    pipeline = _addon().tools_module('pipeline')
    s2v = pipeline.find_s2v(cache=_addon().user_dir('s2v'))
    run = subprocess.run([s2v, '-i', vpk, '-f', f'models/{model}.vmdl_c', '-o', out, '--gltf_export_format', 'glb',
                          '--gltf_export_materials', '-q'], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         check=False, timeout=300, creationflags=NO_WINDOW)
    glb = os.path.join(out, 'models', *model.split('/')) + '.glb'
    if not os.path.exists(glb):
        error = run.stderr.decode(errors='replace').strip().splitlines()
        raise RuntimeError(f'Source2Viewer exported nothing for {model}' + (f': {error[-1]}' if error else ''))
    # the same material clean-up as rigs and maps (self-illum placeholders glowing white, unlit without a BSDF)
    _addon().tools_module('s2v_compat').strip_materials(glb)
    return glb


def _hidden_meshes(vpk, model, glb):
    """glTF mesh names of the meshes the game doesn't draw with no bodygroup set."""
    raw = gamelaunch.vpk_read(vpk, f'models/{model}.vmdl_c')
    try:
        drawn = modelgeo.drawn_meshes(raw) if raw is not None else None
    except (ValueError, KeyError, IndexError, struct.error) as error:
        gamelaunch.log(f'import {model}: mesh groups unread ({error}), all meshes kept')
        drawn = None
    if not drawn:
        return set()
    return {name for name in _glb_meshes(glb)
            if not drawn.get(name.rsplit('.vmdl_c.', 1)[-1], (True, []))[0]}


def _base_name(name):
    return re.sub(r'\.\d{3}$', '', name)


def _share_materials(model, objects):
    """Point the new objects at the materials of an earlier import of the same model, so adding a model ten times
    doesn't pack its textures ten times."""
    known = {m[MATERIAL_KEY]: m for m in bpy.data.materials if m.get(MATERIAL_KEY)}
    new = {}
    for obj in objects:
        for slot in getattr(obj, 'material_slots', ()):
            if slot.material is not None and not slot.material.get(MATERIAL_KEY):
                new[slot.material.name] = slot.material
    lighting = _addon().tools_module('map_lighting')
    for mat in new.values():
        key = f'{model}:{_base_name(mat.name)}'
        old = known.get(key)
        if old is None:
            # what the export loses of the game's shading (tints, alpha test, self-illum), as on map props
            lighting.apply_vmat(mat)
            mat[MATERIAL_KEY] = key
            known[key] = mat
            continue
        images = {n.image for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image} if mat.node_tree else set()
        mat.user_remap(old)
        bpy.data.materials.remove(mat)
        for image in images:
            if image.users == 0:
                bpy.data.images.remove(image)


def import_model(model, game):
    """Import a model ('props/barrel_03') into the active collection: returns the imported objects. Model space is
    Blender axes and metres, as map glTFs and game props (dlr_game_model) use."""
    vpk = os.path.join(game or '', 'citadel', 'pak01_dir.vpk')
    if not os.path.exists(vpk):
        raise FileNotFoundError('Deadlock not found (set its folder in the add-on preferences)')
    tmp = tempfile.mkdtemp(prefix='import_', dir=_addon().user_dir('model_import'))
    try:
        glb = _export(vpk, model, tmp)
        hidden = _hidden_meshes(vpk, model, glb)
        before = set(bpy.data.objects)
        with _addon().tools_module('gltf_normals').hard_edges():
            bpy.ops.import_scene.gltf(filepath=glb, import_pack_images=True, disable_bone_shape=True)
        objects = [o for o in bpy.data.objects if o not in before]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for obj in list(objects):
        if obj.type == 'MESH' and _base_name(obj.data.name) in hidden:
            objects.remove(obj)
            bpy.data.objects.remove(obj)
    for obj in objects:
        # 'models/props/barrel_03.vmdl_c.barrel_03' -> 'barrel_03', an armature 'models/x/haze.vmdl_c' -> 'haze'
        if '.vmdl_c' in obj.name:
            obj.name = obj.name.rsplit('.vmdl_c.', 1)[-1].rsplit('/', 1)[-1].removesuffix('.vmdl_c')
    _share_materials(model, objects)
    _addon().tools_module('map_lighting').decode_paint([o for o in objects if o.type == 'MESH'])
    return objects
