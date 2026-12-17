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
    box (Silver's brow and lash cards, which share the hair's material).
    "copy": true leaves the faces in the source too; "fit": [{"about", "scale", "move", "below"}] (world m) scales
    the piece about a point and moves it, in order; with "below" only the loose pieces reaching under that z (the
    lower teeth); "into": mesh joins it onto the end of that mesh (Mina's teeth exist only in her hidden portrait
    head, head_ui, and are fitted into the game head's smaller mouth)."""
    import bpy
    from mathutils import Matrix, Vector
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
        if not spec_get(spec, 'copy'):
            keep_faces(src, lambda f: not mine(f))
        print('split', name, 'from', src.name, len(part.data.vertices), 'vertices')
        for fit in spec_get(spec, 'fit') or []:
            about = Vector(fit.get('about', (0, 0, 0)))
            world = (Matrix.Translation(about + Vector(fit.get('move', (0, 0, 0))))
                     @ Matrix.Diagonal(Vector(fit.get('scale', (1, 1, 1)))).to_4x4() @ Matrix.Translation(-about))
            m = part.matrix_world.inverted() @ world @ part.matrix_world
            verts = part.data.vertices
            if 'below' in fit:
                z = [(part.matrix_world @ v.co).z for v in verts]
                pieces = loose_pieces(part.data)
                move = [i for piece in pieces if min(z[i] for i in piece) < fit['below'] for i in piece]
            else:
                move = range(len(verts))
            for i in move:
                verts[i].co = m @ verts[i].co
            part.data.update()
        if spec_get(spec, 'into'):
            # dump.py keeps the imported names ("<vmdl>.head"), build.py renames to the part
            dst = next(o for o in bpy.data.objects if o.type == 'MESH' and o != part and spec['into'] in (
                o.name, o.name.split('.')[-1], hero.rename.get(o.name.split('.')[-1])))
            part.hide_set(False)
            part.hide_viewport = False
            with bpy.context.temp_override(object=dst, active_object=dst, selected_objects=[dst, part],
                                           selected_editable_objects=[dst, part]):
                bpy.ops.object.join()
            # the slot cleanup on the hidden copy can miss (build.py's alternate parts collection)
            keep_faces(dst, lambda f: True)
            print('joined', name, 'into', dst.name, len(dst.data.vertices), 'vertices')


def loose_pieces(me):
    parent = list(range(len(me.vertices)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for e in me.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        parent[a] = b
    pieces = {}
    for v in range(len(me.vertices)):
        pieces.setdefault(find(v), []).append(v)
    return list(pieces.values())


def spec_get(spec, key):
    return spec.get(key) if isinstance(spec, dict) else None
