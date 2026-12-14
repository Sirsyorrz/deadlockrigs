"""Default visibility of a hero's render meshes, read from the decompiled (KV3 text) vmdl."""
import re


def mesh_parts(vmdl_text):
    """mesh name -> visible by default. A bodygroup shows its first choice, so meshes only reachable through a
    later choice (alternate heads, reload props) start hidden; meshes outside every bodygroup are always on."""
    meshes = [m for m in re.findall(r'_class = "RenderMeshFile"\s*name = "([^"]+)"', vmdl_text)
              if not re.search(r'_lod\d+$', m)]
    default_on, listed = set(), set()
    groups = vmdl_text[vmdl_text.find('"BodyGroupList"'):]
    for g in re.finditer(r'_class = "BodyGroup"\s*name = "([^"]+)"(.*?)(?=_class = "BodyGroup"\s*name|\Z)', groups, re.S):
        choices = [re.findall(r'"([^"]+)"', c) for c in re.findall(r'meshes =\s*\[(.*?)\]', g.group(2), re.S)]
        for i, choice in enumerate(choices):
            listed.update(choice)
            if i == 0:
                default_on.update(choice)
    return {m: m in default_on or m not in listed for m in meshes}


def body_groups(vmdl_text):
    """[(group, [(choice, meshes)])] for the bodygroups with a choice to make, LODs left out."""
    out = []
    groups = vmdl_text[vmdl_text.find('"BodyGroupList"'):]
    group_rx = r'_class = "BodyGroup"\s*name = "([^"]+)"(.*?)(?=_class = "BodyGroup"\s*name|\Z)'
    for g in re.finditer(group_rx, groups, re.S):
        choices = re.findall(r'_class = "BodyGroupChoice"\s*name = "([^"]*)"\s*meshes =\s*\[(.*?)\]', g.group(2), re.S)
        choices = [(c, [m for m in re.findall(r'"([^"]+)"', ms) if not re.search(r'_lod\d+$', m)]) for c, ms in choices]
        if len(choices) > 1:
            out.append((g.group(1), choices))
    return out


def card_faces(o, spec):
    """Polygon indices of the loose pieces in spec["mats"] whose every vertex is inside spec["box"]."""
    mats = {i for i, m in enumerate(o.data.materials) if m and m.name in spec['mats']}
    polys = [p for p in o.data.polygons if p.material_index in mats]
    parent = {}

    def find(v):
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for p in polys:
        root = find(p.vertices[0])
        for v in p.vertices[1:]:
            parent[find(v)] = root
    lo, hi = spec['box']
    mw = o.matrix_world
    outside = set()
    for v in parent:
        co = mw @ o.data.vertices[v].co
        if not all(lo[i] <= co[i] <= hi[i] for i in range(3)):
            outside.add(find(v))
    return {p.index for p in polys if find(p.vertices[0]) not in outside}


def keep_faces(o, keep):
    """Deletes the faces keep(face) rejects, and the vertices left with none."""
    import bmesh
    import bpy
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f)], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(o.data)
    bm.free()
    # the operator won't touch a hidden object (Harrow's knees body, a bodygroup choice)
    hidden = o.hide_get(), o.hide_viewport
    o.hide_set(False)
    o.hide_viewport = False
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
        bpy.ops.object.material_slot_remove_unused()
    o.hide_set(hidden[0])
    o.hide_viewport = hidden[1]


def split_meshes(hero):
    """Pieces baked into another mesh (Violet's portfolio, heads inside a body mesh) become their own objects, named
    after their heroes.json "split" key; build.py and dump.py split the same way, so vertex order matches.
    A split is a list of materials, or {"mats": [...], "bones": [...]} for a head that shares the body's material
    (Infernus'): the faces whose every vertex is mostly weighted to those bones or below them; "mesh" picks the
    mesh by name (as imported or after heroes.json "rename") when several share the material; "near" + "r" keeps only the faces around a point; "cards":
    {"mats": [...], "box": [min, max]} (world m) also takes the whole loose pieces of those materials lying inside the
    box (Silver's brow and lash cards, which share the hair's material)."""
    import bpy
    for name, spec in hero.cfg.get('split', {}).items():
        mats = spec if isinstance(spec, list) else spec['mats']
        cands = [o for o in bpy.data.objects if o.type == 'MESH' and any(m and m.name in mats for m in o.data.materials)
                 and (not isinstance(spec, dict) or 'mesh' not in spec
                      or spec['mesh'] in (o.name.split('.')[-1], hero.rename.get(o.name.split('.')[-1])))]
        src, inside = cands[0], None
        if isinstance(spec, dict) and 'bones' in spec:
            def weighted(o):
                under = {b.name for b in o.find_armature().data.bones
                         if any(b.name == r or any(p.name == r for p in b.parent_recursive) for r in spec['bones'])}
                groups = {g.index for g in o.vertex_groups if g.name in under}
                return [sum(g.weight for g in v.groups if g.group in groups) >= 0.5 for v in o.data.vertices]
            # the material can be shared by several meshes (Warden's coat backfaces): the one holding the head
            src, inside = max(((o, weighted(o)) for o in cands), key=lambda c: sum(c[1]))
        idx = {i for i, m in enumerate(src.data.materials) if m and m.name in mats}
        part = src.copy()
        part.data = src.data.copy()
        part.name = part.data.name = name
        for c in src.users_collection:
            c.objects.link(part)

        near = None
        if isinstance(spec, dict) and 'near' in spec:
            # one piece of a shared material (Ivy's nose ring among her gear): faces within r (m) of near (world m)
            from mathutils import Vector
            near, reach = Vector(spec['near']), spec['r']
            mw = src.matrix_world

        cards = card_faces(src, spec['cards']) if isinstance(spec, dict) and 'cards' in spec else set()

        def mine(f):
            return f.index in cards or (
                f.material_index in idx and (inside is None or all(inside[v.index] for v in f.verts))
                and (near is None or (mw @ f.calc_center_median() - near).length < reach))
        # the piece shows with its mesh's bodygroup choices (rig.py)
        part['split_from'] = src.name
        keep_faces(part, mine)
        keep_faces(src, lambda f: not mine(f))
        print('split', name, 'from', src.name, len(part.data.vertices), 'vertices')
