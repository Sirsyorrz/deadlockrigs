# SPDX-License-Identifier: GPL-3.0-or-later
"""Cutting a map down to the part a shot needs: inside crop boxes, or what the camera sees over the scene's frame
range.

An appended map is cropped in place. Nothing is deleted until Delete Cropped: hidden objects keep their mesh, and a cut
object keeps its whole mesh (with a fake user) under the 'dlr_crop_mesh' property, so Restore Map can put everything
back.

A linked map can't be changed, so cropping it excludes its collection from the view layers and shows a local '(cropped)'
collection instead: the linked objects that stay whole, local copies of the cut ones with their trimmed meshes, and
local copies of the map's light-linked lights whose link collections also cover the cut copies (the rig light would
otherwise light them). Restore Map removes it and brings back the linked collection.
"""
import re

import bmesh
import bpy
import numpy as np

BOX = 'dlr_crop_box'
# barn light masks (tools/map_lighting.add_barn_masks) shape lights wherever they reach; never cropped
BARN_MASK = 'dlr_barn_mask'
ORIGINAL = 'dlr_crop_mesh'
HIDDEN = 'dlr_crop_hidden'
CROP_OF = 'dlr_crop_of'

# map objects are named <cell>__<material>; these match the start of the material
KEEP_KINDS = (
    ('SKYLINE', 'Skyline Buildings', 'The backdrop buildings and their signs', r'backdrop_'),
    ('CLOUDS', 'Sky Clouds', 'The cloud funnels and rings in the sky', r'(cloud_funnel|funnelcloud|cloud_ring)'),
    ('SMOKE', 'Smoke', 'Chimney smoke and factory pollution clouds', r'(chimney_smoke|campus_smoke|factory_pollution)'),
    ('FOG', 'Fog Planes', 'Flat fog cards', r'fog_plane'),
)


def map_collections(scene, linked=False):
    """The scene's appended maps, or with linked=True its linked ones."""
    return [c for c in scene.collection.children_recursive if c.get('dlr_map') and (c.library is not None) == linked]


def any_map(scene):
    return bool(map_collections(scene) or map_collections(scene, linked=True))


def map_meshes(scene):
    seen = set()
    for c in map_collections(scene):
        for ob in c.all_objects:
            if ob.type == 'MESH' and ob.name not in seen and BARN_MASK not in ob:
                seen.add(ob.name)
                yield ob


def keep_pattern(kinds):
    parts = [pattern for ident, _, _, pattern in KEEP_KINDS if ident in kinds]
    return re.compile('|'.join(parts)) if parts else None


def is_kept(ob, pattern):
    return pattern is not None and pattern.match(ob.name.lower().split('__', 1)[-1]) is not None


def original_mesh(ob):
    return bpy.data.meshes.get(ob.get(ORIGINAL, '')) or ob.data


# per crop: mesh arrays read more than once (a Midtown crop read each mesh 2-4 times, 18 s of foreach_get)
_cache = None


def cached(mesh, key, make):
    if _cache is None:
        return make()
    k = (mesh.as_pointer(), key)
    if k not in _cache:
        _cache[k] = make()
    return _cache[k]


def local_vertices(mesh):
    def make():
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get('co', co)
        return co.reshape(-1, 3)
    return cached(mesh, 'co', make)


def world_vertices(ob, mesh):
    m = np.array(ob.matrix_world, np.float32)
    return local_vertices(mesh) @ m[:3, :3].T + m[:3, 3]


def face_totals(mesh):
    def make():
        totals = np.empty(len(mesh.polygons), np.int32)
        mesh.polygons.foreach_get('loop_total', totals)
        return totals
    return cached(mesh, 'totals', make)


def face_vertices(mesh):
    starts = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', loops)
    return starts, face_totals(mesh), loops


def faces_by_owner(owner, face, picked, count):
    """Per owner index below count, the faces of the picked triangles it owns (one sort, not a pass per owner)."""
    idx = np.flatnonzero(picked)
    order = np.argsort(owner[idx], kind='stable')
    owners, faces = owner[idx][order], face[idx][order]
    bounds = np.searchsorted(owners, np.arange(count + 1))
    return [faces[bounds[i]:bounds[i + 1]] for i in range(count)]


def outcodes_box(points, box, margin):
    """Six bits per point, one per side of the box it is beyond. The box is an empty's cube: its display size in
    its own (scaled) axes, grown by margin metres."""
    m = np.array(box.matrix_world.inverted(), np.float32)
    local = (points @ m[:3, :3].T + m[:3, 3]) / box.empty_display_size
    limit = 1 + margin / (np.array(box.matrix_world.to_scale(), np.float32) * box.empty_display_size)
    code = np.zeros(len(points), np.uint8)
    for axis in range(3):
        code |= (local[:, axis] < -limit[axis]).astype(np.uint8) << (2 * axis)
        code |= (local[:, axis] > limit[axis]).astype(np.uint8) << (2 * axis + 1)
    return code


def outcodes_camera(points, clip_from_world, fov_margin):
    """Clip-space outcodes for one camera view, the frustum widened by fov_margin (a fraction of the frame)."""
    h = np.c_[points, np.ones(len(points), np.float32)] @ clip_from_world.T
    w = h[:, 3]
    code = np.zeros(len(points), np.uint8)
    for axis in range(2):
        code |= (h[:, axis] < -w * (1 + fov_margin)).astype(np.uint8) << (2 * axis)
        code |= (h[:, axis] > w * (1 + fov_margin)).astype(np.uint8) << (2 * axis + 1)
    code |= (h[:, 2] < -w).astype(np.uint8) << 4
    code |= (h[:, 2] > w).astype(np.uint8) << 5
    return code


def faces_inside(codes, starts, loops):
    """A face is outside only when all its corners are beyond the same side; anything else may show."""
    corner = codes[loops]
    face_and = np.bitwise_and.reduceat(corner, starts) if len(starts) else np.zeros(0, np.uint8)
    return face_and == 0


def camera_views(scene, step):
    cam = scene.camera
    if cam is None:
        return []
    frame = scene.frame_current
    views = []
    res = scene.render
    x, y = res.resolution_x * res.pixel_aspect_x, res.resolution_y * res.pixel_aspect_y
    try:
        for f in range(scene.frame_start, scene.frame_end + 1, max(1, step)):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ev = cam.evaluated_get(dg)
            proj = np.array(ev.calc_matrix_camera(dg, x=int(x), y=int(y)), np.float32)
            view = np.array(ev.matrix_world.normalized().inverted(), np.float32)  # cameras render unscaled
            views.append(proj @ view)
    finally:
        scene.frame_set(frame)
    return views


def trimmed(whole, keep):
    """A local copy of the mesh with only the kept faces."""
    bm = bmesh.new()
    bm.from_mesh(whole)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[f for f, k in zip(bm.faces, keep) if not k], context='FACES')
    piece = whole.copy()
    piece.name = whole.name + '.crop'
    bm.to_mesh(piece)
    bm.free()
    return piece


def cut(ob, keep):
    """Gives the object a copy of its whole mesh with only the kept faces; the whole mesh stays for Restore."""
    whole = original_mesh(ob)
    if ORIGINAL not in ob:
        ob[ORIGINAL] = whole.name
        whole.use_fake_user = True
    old = ob.data
    ob.data = trimmed(whole, keep)
    if old is not whole and old.users == 0:
        bpy.data.meshes.remove(old)


def set_hidden(ob, hidden):
    ob.hide_viewport = ob.hide_render = hidden
    if hidden:
        ob[HIDDEN] = True
    elif HIDDEN in ob:
        del ob[HIDDEN]


def restore(ob):
    # only when cropped: the lookup walks every mesh, 2 s over Midtown's uncropped objects
    name = ob.get(ORIGINAL)
    whole = bpy.data.meshes.get(name) if name else None
    if whole is not None:
        piece = ob.data
        ob.data = whole
        whole.use_fake_user = False
        if piece is not whole and piece.users == 0:
            bpy.data.meshes.remove(piece)
    if ORIGINAL in ob:
        del ob[ORIGINAL]
    if HIDDEN in ob:
        set_hidden(ob, False)


def faces_kept(ob, mesh, region_codes, keep_re):
    """Per face, whether it is inside the crop's regions."""
    starts, totals, loops = face_vertices(mesh)
    if is_kept(ob, keep_re):
        return np.ones(len(starts), bool)
    points = world_vertices(ob, mesh)
    keep = np.zeros(len(starts), bool)
    for codes in region_codes(points):
        keep |= faces_inside(codes, starts, loops)
        if keep.all():
            break
    return keep


def see_through(mat):
    """Whether a map material lets what is behind it show (glass, decals, cutout leaves, additive glows, the cosmic
    veil doorways)."""
    vmat = mat.get('vmat') if mat else None
    if vmat is None:
        return False
    vmat = vmat.to_dict() if hasattr(vmat, 'to_dict') else dict(vmat)
    ints = vmat.get('IntParams') or {}
    return vmat.get('ShaderName') in ('citadel_overlay.vfx', 'cosmic_veil.vfx') or \
        any(ints.get(k) for k in ('F_TRANSLUCENT', 'F_ALPHA_TEST', 'F_ADDITIVE_BLEND', 'F_GLASS', 'F_BLEND'))


# what the occlusion test keeps or drops together, in metres; a visible cell also keeps its neighbours, which
# covers the gaps between rays
OCCLUSION_CELL = 2.0


def triangles(keeps, faces_of):
    """The map triangles of the faces faces_of(i, ob, mesh, keep) picks (bool per face, or None): world vertices,
    vertex indices, and per triangle its object's index in keeps, its face, whether its material is see-through and
    its map cell (OCCLUSION_CELL). None when no face is picked."""
    verts, tris, owner, face, clear, cells = [], [], [], [], [], []
    base = 0
    for i, (ob, mesh, keep) in enumerate(keeps):
        picked = faces_of(i, ob, mesh, keep)
        if picked is None or not picked.any():
            continue
        mesh.calc_loop_triangles()
        n = len(mesh.loop_triangles)
        tv = np.empty(n * 3, np.int32)
        mesh.loop_triangles.foreach_get('vertices', tv)
        tp = np.empty(n, np.int32)
        mesh.loop_triangles.foreach_get('polygon_index', tp)
        tm = np.empty(n, np.int32)
        mesh.loop_triangles.foreach_get('material_index', tm)
        inside = picked[tp]
        if not inside.any():
            continue
        tv = tv.reshape(-1, 3)[inside]
        used, tv = np.unique(tv, return_inverse=True)
        tv = tv.reshape(-1, 3).astype(np.int32)
        points = world_vertices(ob, mesh)[used].astype(np.float32)
        mats = [see_through(slot.material) for slot in ob.material_slots] or [False]
        verts.append(points)
        tris.append(tv + base)
        base += len(points)
        owner.append(np.full(len(tv), i, np.int32))
        face.append(tp[inside])
        clear.append(np.array(mats, bool)[np.minimum(tm[inside], len(mats) - 1)])
        cells.append(np.floor(points[tv].mean(1) / OCCLUSION_CELL).astype(np.int64))
    if not tris:
        return None
    return (np.concatenate(verts), np.concatenate(tris)) + tuple(map(np.concatenate, (owner, face, clear, cells)))


def cast(tree, clear, hit, origin, direction, distance):
    """Marks the triangles a ray hits, through see-through ones, up to the first opaque one."""
    while distance > 0:
        loc, _, index, d = tree.ray_cast(origin, direction, distance)
        if index is None:
            break
        hit[index] = True
        if not clear[index]:
            break
        origin = loc + direction * 1e-3
        distance -= d + 1e-3


def near_hit(cells, hit):
    """Per triangle, whether its cell or a neighbouring one has a hit triangle."""
    offset = cells.min(0) - 1
    span = cells.max(0) - offset + 2

    def key(c):
        c = c - offset
        return (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]
    near = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    seen = np.unique(cells[hit], axis=0)
    return np.isin(key(cells), np.unique(key((seen[:, None, :] + near[None]).reshape(-1, 3))))


def unseen_dropped(keeps, views, rays, aspect, fov_margin, never):
    """Narrows each object's kept faces to the parts of the map the camera actually sees, past what is in front of
    them: `rays` across each sampled view (`aspect` its height over width) hit the kept faces, through see-through materials, and only map cells
    (OCCLUSION_CELL) a ray reaches stay, with their neighbours. Objects in `never` aren't narrowed (they still hide
    what is behind them)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    found = triangles(keeps, lambda i, ob, mesh, keep: keep)
    if found is None:
        return keeps
    verts, tris, owner, face, clear, cells = found
    # numpy arrays rather than lists: lists of a street shot's millions of triangles took gigabytes more
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    del verts, tris
    hit = np.zeros(len(owner), bool)
    for clip_from_world in views:
        inverse = np.linalg.inv(clip_from_world.astype(np.float64))
        wide = 1 + fov_margin
        nx = rays
        ny = max(2, int(round(rays * aspect)))
        x, y = np.meshgrid(np.linspace(-wide, wide, nx), np.linspace(-wide, wide, ny))
        ends = []
        for z in (-1.0, 1.0):
            h = np.stack([x.ravel(), y.ravel(), np.full(x.size, z), np.ones(x.size)], 1) @ inverse.T
            ends.append(h[:, :3] / h[:, 3:])
        for start, end in zip(*ends):
            direction = Vector(end - start)
            distance = direction.length
            direction.normalize()
            cast(tree, clear, hit, Vector(start), direction, distance)
    if not hit.any():
        return [(ob, mesh, np.zeros_like(keep)) for ob, mesh, keep in keeps]
    shown = faces_by_owner(owner, face, near_hit(cells, hit), len(keeps))
    out = []
    for i, (ob, mesh, keep) in enumerate(keeps):
        if ob in never or not keep.any():
            out.append((ob, mesh, keep))
            continue
        narrowed = np.zeros_like(keep)
        narrowed[shown[i]] = True
        out.append((ob, mesh, keep & narrowed))
    return out


# kept faces cast this many rays at most toward each shadowing sun
SUN_SAMPLES = 200_000


def shadow_suns(scene):
    return [ob for ob in scene.objects if ob.type == 'LIGHT' and ob.data.type == 'SUN' and ob.data.use_shadow
            and ob.data.energy > 0 and not ob.hide_render]


def toward_box(points, direction, lo, hi):
    """Whether each point, moved away from the light (along -direction), passes through the box lo..hi."""
    t_lo = np.zeros(len(points))
    t_hi = np.full(len(points), np.inf)
    for a in range(3):
        d = direction[a]
        if abs(d) < 1e-9:
            inside = (points[:, a] >= lo[a]) & (points[:, a] <= hi[a])
            t_hi = np.where(inside, t_hi, -1.0)
            continue
        near, far = (points[:, a] - hi[a]) / d, (points[:, a] - lo[a]) / d
        t_lo = np.maximum(t_lo, np.minimum(near, far))
        t_hi = np.minimum(t_hi, np.maximum(near, far))
    return t_hi >= t_lo


def sun_casters_kept(keeps, suns):
    """Adds back what shades the kept faces from each sun: a crop drops the roof over an interior shot (behind the
    camera or hidden behind the ceiling), and the sun then lights the room. Kept faces facing a sun cast rays to it
    (SUN_SAMPLES at most), through the map faces in the box of kept faces swept toward it; the map cells
    (OCCLUSION_CELL) they hit stay, with their neighbours."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    faces = []
    for ob, mesh, keep in keeps:
        n = len(mesh.polygons)
        centres = np.empty(n * 3, np.float32)
        mesh.polygons.foreach_get('center', centres)
        normals = np.empty(n * 3, np.float32)
        mesh.polygons.foreach_get('normal', normals)
        m = np.array(ob.matrix_world, np.float32)
        centres = centres.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        normals = normals.reshape(-1, 3) @ np.linalg.inv(m[:3, :3]).astype(np.float32)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        faces.append((centres, normals))
    kept_centres = [c[k] for (c, _), (_, _, k) in zip(faces, keeps) if k.any()]
    if not kept_centres:
        return keeps
    allc = np.concatenate(kept_centres)
    lo, hi = allc.min(0) - 2 * OCCLUSION_CELL, allc.max(0) + 2 * OCCLUSION_CELL
    del allc, kept_centres
    rng = np.random.default_rng(0)
    added = [np.zeros_like(k) for _, _, k in keeps]
    for sun in suns:
        to_sun = np.array(sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0)), np.float64)
        to_sun /= np.linalg.norm(to_sun)
        found = triangles(keeps, lambda i, ob, mesh, keep: toward_box(faces[i][0].astype(np.float64), to_sun, lo, hi)
                          if ob.visible_shadow else None)
        if found is None:
            continue
        verts, tris, owner, face, clear, cells = found
        tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
        del verts, tris
        origins = []
        for (centres, normals), (_, _, keep) in zip(faces, keeps):
            lit = keep & (normals @ to_sun.astype(np.float32) > 0.0)
            origins.append(centres[lit] + normals[lit] * 0.02)
        origins = np.concatenate(origins)
        if len(origins) > SUN_SAMPLES:
            origins = origins[rng.choice(len(origins), SUN_SAMPLES, replace=False)]
        direction = Vector(to_sun)
        hit = np.zeros(len(owner), bool)
        reach = float(np.linalg.norm(hi - lo)) * 4 + 1000.0
        for start in origins:
            cast(tree, clear, hit, Vector(start), direction, reach)
        del tree
        if not hit.any():
            continue
        for i, faces_i in enumerate(faces_by_owner(owner, face, near_hit(cells, hit), len(keeps))):
            added[i][faces_i] = True
    return [(ob, mesh, keep | more) for (ob, mesh, keep), more in zip(keeps, added)]


def particle_kept(ob, region_codes):
    """A particle effect's object (map_particles.py) is kept whole when any of its particles is inside: its points
    are cards' centres, and cutting it would split the effect."""
    points = world_vertices(ob, ob.data)
    return len(points) > 0 and any((codes == 0).any() for codes in region_codes(points))


def layer_collections(scene, coll):
    def find(lc):
        if lc.collection == coll:
            return lc
        return next((hit for child in lc.children if (hit := find(child))), None)
    return [lc for vl in scene.view_layers if (lc := find(vl.layer_collection))]


def crop_view(coll):
    return next((c for c in bpy.data.collections if c.library is None and c.get(CROP_OF) == coll.name_full), None)


def restore_linked(scene, coll):
    view = crop_view(coll)
    if view is not None:
        local = [ob for ob in view.objects if ob.library is None]
        data = {ob.data for ob in local if ob.data and ob.data.library is None}
        links = {c for ob in local for c in (ob.light_linking.receiver_collection, ob.light_linking.blocker_collection)
                 if c and c.library is None}
        bpy.data.batch_remove(local + [view])
        bpy.data.batch_remove([d for d in data | links if d.users == 0])
    for lc in layer_collections(scene, coll):
        lc.exclude = False


def mirror_links(src, cuts):
    """A local copy of a light linking collection that also links each cut copy the way it links the original."""
    dst = bpy.data.collections.new(src.name + ' (cropped)')
    states = []
    for ob, item in zip(src.objects, src.collection_objects):
        for target in (ob, cuts.get(ob)):
            if target is not None:
                dst.objects.link(target)
                states.append(item.light_linking.link_state)
    for item, state in zip(dst.collection_objects, states):
        item.light_linking.link_state = state
    for child, item in zip(src.children, src.collection_children):
        dst.children.link(child)
        dst.collection_children[-1].light_linking.link_state = item.light_linking.link_state
    return dst


def crop_linked(scene, coll, keeps, effects):
    view = bpy.data.collections.new(coll.name + ' (cropped)')
    view[CROP_OF] = coll.name_full
    scene.collection.children.link(view)
    kept = total = 0
    cuts = {}
    lights = []
    for ob in coll.all_objects:
        if ob.type == 'LIGHT' and (ob.light_linking.receiver_collection or ob.light_linking.blocker_collection):
            lights.append(ob)
            continue
        if ob.type != 'MESH' or BARN_MASK in ob:
            view.objects.link(ob)
            continue
        if 'dl_effect' in ob:
            if effects[ob]:
                view.objects.link(ob)
            continue
        keep = keeps[ob]
        totals = face_totals(ob.data)
        total += int((totals - 2).sum())
        if not keep.any():
            continue
        kept += int((totals[keep] - 2).sum())
        if keep.all():
            view.objects.link(ob)
            continue
        piece = ob.copy()
        piece.data = trimmed(ob.data, keep)
        view.objects.link(piece)
        cuts[ob] = piece
    # one copy per collection: the map's mixed lights share one, and EEVEE and Cycles take at most 64 link sets
    mirrored = {}

    def mirror(src):
        if src not in mirrored:
            mirrored[src] = mirror_links(src, cuts)
        return mirrored[src]

    for ob in lights:
        light = ob.copy()
        ll = ob.light_linking
        if ll.receiver_collection:
            light.light_linking.receiver_collection = mirror(ll.receiver_collection)
        if ll.blocker_collection:
            light.light_linking.blocker_collection = mirror(ll.blocker_collection)
        view.objects.link(light)
    for lc in layer_collections(scene, coll):
        lc.exclude = True
    return kept, total


def crop(scene, region_codes, whole_objects, keep, occlusion=None):
    """region_codes(points) -> list of outcode arrays, one per region; a face stays if it is inside any.
    occlusion: (views, rays across, aspect, fov margin) to also drop what the camera can't see past the map (unseen_dropped).
    Returns (triangles kept, triangles before)."""
    global _cache
    _cache = {}
    try:
        return _crop(scene, region_codes, whole_objects, keep, occlusion)
    finally:
        _cache = None


def _crop(scene, region_codes, whole_objects, keep, occlusion):
    keep_re = keep_pattern(keep)
    appended = list(map_meshes(scene))
    for ob in appended:
        restore(ob)
    linked = map_collections(scene, linked=True)
    for coll in linked:
        restore_linked(scene, coll)
    obs = appended + [ob for coll in linked for ob in coll.all_objects if ob.type == 'MESH' and BARN_MASK not in ob]
    effects = {ob: particle_kept(ob, region_codes) for ob in obs if 'dl_effect' in ob}
    keeps = [(ob, ob.data, faces_kept(ob, ob.data, region_codes, keep_re)) for ob in dict.fromkeys(obs)
             if 'dl_effect' not in ob]
    if occlusion:
        never = {ob for ob, _, _ in keeps if is_kept(ob, keep_re)}
        keeps = unseen_dropped(keeps, *occlusion, never)
    suns = shadow_suns(scene)
    if suns:
        keeps = sun_casters_kept(keeps, suns)
    keeps = {ob: k for ob, _, k in keeps}
    if whole_objects:
        for k in keeps.values():
            if k.any():
                k[:] = True
    kept = total = 0
    for ob in appended:
        if ob in effects:
            set_hidden(ob, not effects[ob])
            continue
        keep = keeps[ob]
        totals = face_totals(ob.data)
        total += int((totals - 2).sum())
        if not keep.any():
            set_hidden(ob, True)
            continue
        kept += int((totals[keep] - 2).sum())
        if not keep.all():
            cut(ob, keep)
    for coll in linked:
        k, t = crop_linked(scene, coll, keeps, effects)
        kept += k
        total += t
    return kept, total


class DLR_PT_crop_keep(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_label = 'Never Crop'

    def draw(self, context):
        col = self.layout.column(align=True)
        col.label(text='Never Crop')
        for ident, *_ in KEEP_KINDS:
            col.prop(context.scene, keep_prop(ident))


def keep_prop(ident):
    return f'dlr_crop_keep_{ident.lower()}'


def keep_kinds(scene):
    return {ident for ident, *_ in KEEP_KINDS if getattr(scene, keep_prop(ident))}


def keep_summary(scene):
    names = [name for ident, name, _, _ in KEEP_KINDS if getattr(scene, keep_prop(ident))]
    return ', '.join(names) if names else 'Nothing'


class DLR_OT_crop_add_box(bpy.types.Operator):
    bl_idname = 'dlr.crop_add_box'
    bl_label = 'Add Crop Box'
    bl_description = 'Add a box at the 3D cursor. Move and scale it over the part of the map to keep'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        box = bpy.data.objects.new('Crop Box', None)
        box.empty_display_type = 'CUBE'
        box.empty_display_size = 15.0
        box.show_in_front = True
        box.location = context.scene.cursor.location
        box[BOX] = True
        context.scene.collection.objects.link(box)
        for ob in context.selected_objects:
            ob.select_set(False)
        box.select_set(True)
        context.view_layer.objects.active = box
        return {'FINISHED'}


class CropOperator(bpy.types.Operator):
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any_map(context.scene)

    def report_result(self, kept, total):
        self.report({'INFO'}, f'Kept {kept:,} of {total:,} map triangles')


class DLR_OT_crop_boxes(CropOperator):
    bl_idname = 'dlr.crop_boxes'
    bl_label = 'Crop to Boxes'
    bl_description = 'Hide the map outside the crop boxes; objects crossing a box edge keep the polygons that reach in'

    def execute(self, context):
        sc = context.scene
        boxes = [ob for ob in sc.objects if ob.get(BOX)]
        if not boxes:
            self.report({'ERROR'}, 'Add a crop box first')
            return {'CANCELLED'}
        def regions(points):
            return [outcodes_box(points, box, sc.dlr_crop_margin) for box in boxes]

        self.report_result(*crop(sc, regions, sc.dlr_crop_mode == 'OBJECTS', keep_kinds(sc)))
        return {'FINISHED'}


class DLR_OT_crop_camera(CropOperator):
    bl_idname = 'dlr.crop_camera'
    bl_label = 'Crop to Camera'
    bl_description = ("Hide the map the scene camera never sees over the frame range (sampled every few frames, with "
                      'a margin around the frame). With Hidden Behind on, also what other map parts hide from it')

    def execute(self, context):
        sc = context.scene
        views = camera_views(sc, sc.dlr_crop_step)
        if not views:
            self.report({'ERROR'}, 'The scene has no camera')
            return {'CANCELLED'}
        fov = sc.dlr_crop_fov_margin

        def regions(points):
            return [outcodes_camera(points, v, fov) for v in views]

        res = sc.render
        aspect = (res.resolution_y * res.pixel_aspect_y) / (res.resolution_x * res.pixel_aspect_x)
        occlusion = (views, sc.dlr_crop_rays, aspect, fov) if sc.dlr_crop_hidden else None
        self.report_result(*crop(sc, regions, sc.dlr_crop_mode == 'OBJECTS', keep_kinds(sc), occlusion))
        return {'FINISHED'}


class DLR_OT_crop_restore(CropOperator):
    bl_idname = 'dlr.crop_restore'
    bl_label = 'Restore Map'
    bl_description = 'Undo the crop: show and restore every map object'

    def execute(self, context):
        for ob in list(map_meshes(context.scene)):
            restore(ob)
        for coll in map_collections(context.scene, linked=True):
            restore_linked(context.scene, coll)
        return {'FINISHED'}


class DLR_OT_crop_delete(CropOperator):
    bl_idname = 'dlr.crop_delete'
    bl_label = 'Delete Cropped'
    bl_description = ('Delete the hidden map objects and the cut-away polygons for good, to make the file smaller '
                      'and faster. Restore Map can no longer bring them back. Only for appended maps: a linked '
                      "map's cropped parts aren't in this file")

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(map_collections(context.scene))

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        removed = 0
        unused = []
        for ob in list(map_meshes(context.scene)):
            whole = bpy.data.meshes.get(ob.get(ORIGINAL, ''))
            if whole is not None:
                whole.use_fake_user = False
                unused.append(whole)
                del ob[ORIGINAL]
            if ob.get(HIDDEN):
                unused.append(ob.data)
                bpy.data.objects.remove(ob)
                removed += 1
        for mesh in unused:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        self.report({'INFO'}, f'Deleted {removed} hidden objects and the cut polygons')
        return {'FINISHED'}


def draw(layout, context):
    sc = context.scene
    box = layout.box()
    box.label(text='Crop', icon='MOD_BOOLEAN')
    col = box.column(align=True)
    col.operator('dlr.crop_add_box', icon='CUBE')
    col.operator('dlr.crop_boxes', icon='SELECT_SET')
    col.operator('dlr.crop_camera', icon='CAMERA_DATA')
    col = box.column(align=True)
    col.prop(sc, 'dlr_crop_mode', text='')
    col.prop(sc, 'dlr_crop_margin')
    col.prop(sc, 'dlr_crop_fov_margin')
    col.prop(sc, 'dlr_crop_step')
    row = col.row(align=True)
    row.prop(sc, 'dlr_crop_hidden')
    sub = row.row(align=True)
    sub.active = sc.dlr_crop_hidden
    sub.prop(sc, 'dlr_crop_rays', text='Rays')
    row = col.row(align=True)
    row.label(text='Keep:')
    row.popover('DLR_PT_crop_keep', text=keep_summary(sc))
    row = box.row(align=True)
    row.operator('dlr.crop_restore', icon='LOOP_BACK')
    row.operator('dlr.crop_delete', icon='TRASH')


CLASSES = (DLR_PT_crop_keep, DLR_OT_crop_add_box, DLR_OT_crop_boxes, DLR_OT_crop_camera, DLR_OT_crop_restore, DLR_OT_crop_delete)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    S = bpy.types.Scene
    S.dlr_crop_mode = bpy.props.EnumProperty(
        name='Edges', default='POLYS',
        items=[('POLYS', 'Whole Polygons', 'Objects crossing the edge keep the polygons that reach in'),
               ('OBJECTS', 'Whole Objects', 'Objects crossing the edge stay whole (faster, keeps more)')])
    S.dlr_crop_margin = bpy.props.FloatProperty(
        name='Box Margin', default=2.0, min=0.0, soft_max=50.0, subtype='DISTANCE', unit='LENGTH',
        description='Keep this much more around each crop box')
    S.dlr_crop_fov_margin = bpy.props.FloatProperty(
        name='Frame Margin', default=0.15, min=0.0, soft_max=1.0, subtype='FACTOR',
        description='Keep this much more around the camera frame, as a fraction of it (for reflections, motion blur)')
    S.dlr_crop_step = bpy.props.IntProperty(
        name='Frame Step', default=5, min=1, soft_max=50,
        description='Sample the camera every this many frames')
    S.dlr_crop_hidden = bpy.props.BoolProperty(
        name='Hidden Behind',
        description=('Crop to Camera also hides the parts of the map the camera never sees because other map parts '
                     'are in front (a building behind another one). Rays are cast over each sampled frame. What '
                     "shades the kept parts from the sun stays; other shadows and reflections of parts out of sight "
                     'are lost'))
    S.dlr_crop_rays = bpy.props.IntProperty(
        name='Rays Across', default=480, min=32, soft_max=1920,
        description=('Rays across the frame for Hidden Behind, per sampled frame. More catch thin gaps (fences, '
                     'windows) but take longer'))
    for ident, name, desc, _ in KEEP_KINDS:
        setattr(S, keep_prop(ident), bpy.props.BoolProperty(name=name, description=desc))


def unregister():
    keep = [keep_prop(ident) for ident, *_ in KEEP_KINDS]
    for name in ('dlr_crop_mode', 'dlr_crop_margin', 'dlr_crop_fov_margin', 'dlr_crop_step', 'dlr_crop_hidden',
                 'dlr_crop_rays', *keep):
        delattr(bpy.types.Scene, name)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
