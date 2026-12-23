"""Keeps the game's hard edges when Blender imports its models.

The game's meshes stitch each hard edge shut with zero-area triangles. Blender blends custom normals over every face
reachable across smooth edges, those included, so both sides of a hard edge came in with their average. Their edges
are marked sharp before the importer sets the normals; the faces stay, as face keys count them."""
import contextlib

import numpy as np

ZERO_AREA = 1e-12


def _sharpen_stitches(mesh):
    n = len(mesh.polygons)
    if not n or len(mesh.loops) != 3 * n:
        return
    corners = np.empty(3 * n, np.int32)
    mesh.loops.foreach_get('vertex_index', corners)
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get('co', co)
    a, b, c = co.reshape(-1, 3).astype(np.float64)[corners.reshape(-1, 3)].transpose(1, 0, 2)
    # against the longest side squared, so that small models' real triangles don't count as empty
    longest = np.maximum.reduce([((q - p) ** 2).sum(1) for p, q in ((a, b), (b, c), (c, a))])
    area = (np.cross(b - a, c - a) ** 2).sum(1)
    empty = area <= ZERO_AREA * longest ** 2
    if not empty.any():
        return
    mesh.update(calc_edges=True)
    edges = np.empty(3 * n, np.int32)
    mesh.loops.foreach_get('edge_index', edges)
    sharp = np.zeros(len(mesh.edges), bool)
    sharp[edges.reshape(-1, 3)[empty]] = True
    mesh.edges.foreach_set('use_edge_sharp', sharp)


@contextlib.contextmanager
def hard_edges():
    """Within it, bpy.ops.import_scene.gltf keeps the hard edges."""
    from io_scene_gltf2.blender.imp import mesh as importer
    # an importer without it still imports, with the blended normals
    original = getattr(importer, 'set_poly_smoothing', None)
    if original is None:
        yield
        return

    def smoothing(gltf, pymesh, mesh, *args, **kwargs):
        original(gltf, pymesh, mesh, *args, **kwargs)
        _sharpen_stitches(mesh)

    importer.set_poly_smoothing = smoothing
    try:
        yield
    finally:
        importer.set_poly_smoothing = original
