"""python facefit.py <hero> <game.glb> <mod.glb> <out.json> : whether a mod that swaps the hero's model keeps the
face the rig's face data is made for. A recompiled model renumbers and resplits its vertices even where the shape is
the same, so this compares what the face build reads by position: each face piece's triangles (per material), the
skin weights and bind poses at its vertices and its morphs. Writes {"fits": bool, "why": str}."""
import json
import os
import struct
import sys
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from hero import Hero, face_pieces  # noqa: E402

# glb units are metres. A recompile moves vertices up to ~0.02 mm (Graves' head, 2026-12-13)
TOL = 1e-4
WEIGHT_TOL = 0.01
BIND_TOL = 1e-3
TYPES = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


class Glb:
    def __init__(self, path):
        data = open(path, 'rb').read()
        size = struct.unpack_from('<I', data, 12)[0]
        self.doc = json.loads(data[20:20 + size])
        at = 20 + size
        self.bin = data[at + 8:at + 8 + struct.unpack_from('<I', data, at)[0]]

    def accessor(self, i):
        a = self.doc['accessors'][i]
        view = self.doc['bufferViews'][a['bufferView']]
        dtype = np.dtype(COMPONENTS[a['componentType']])
        width = TYPES[a['type']]
        stride = view.get('byteStride') or dtype.itemsize * width
        start = view.get('byteOffset', 0) + a.get('byteOffset', 0)
        rows = np.frombuffer(self.bin, np.uint8, count=stride * (a['count'] - 1) + dtype.itemsize * width,
                             offset=start)
        rows = np.lib.stride_tricks.as_strided(rows, (a['count'], dtype.itemsize * width), (stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(a['count'], width).astype(np.float64)
        if a.get('normalized'):
            out /= np.iinfo(dtype).max
        return out

    def primitives(self, mesh_suffix=None, mats=None):
        """(node, primitive, material name) of the mesh named <model>.<mesh_suffix>, or with mats of every mesh
        with those materials."""
        out = []
        for node in self.doc['nodes']:
            if 'mesh' not in node:
                continue
            mesh = self.doc['meshes'][node['mesh']]
            if mesh_suffix is not None and mesh['name'].split('.')[-1] != mesh_suffix:
                continue
            for prim in mesh['primitives']:
                mat = self.doc['materials'][prim['material']]['name'] if 'material' in prim else ''
                if mats is None or mat in mats:
                    out.append((node, prim, mat))
        return out


def node_transform(node):
    return {k: node[k] for k in ('matrix', 'translation', 'rotation', 'scale') if k in node}


def describe(glb, prims):
    """What the face build reads from these primitives: positions, per vertex its skin weights {joint: w} and morph
    deltas, triangles per material (vertex indices), the bind pose of each joint used and the nodes' transforms."""
    pos, weights, morphs, tris, binds, transforms = [], [], [], {}, {}, set()
    for node, prim, mat in prims:
        transforms.add(json.dumps(node_transform(node), sort_keys=True))
        p = glb.accessor(prim['attributes']['POSITION'])
        index = (glb.accessor(prim['indices']).astype(np.int64).ravel() if 'indices' in prim
                 else np.arange(len(p)))
        used = np.unique(index)
        local = np.full(len(p), -1, np.int64)
        local[used] = len(pos) + np.arange(len(used))
        tris.setdefault(mat, []).append(local[index].reshape(-1, 3))
        pos.extend(p[used])
        skin = glb.doc['skins'][node['skin']] if 'skin' in node else None
        names = [glb.doc['nodes'][j].get('name', str(j)) for j in skin['joints']] if skin else []
        sets = sorted(k[len('JOINTS_'):] for k in prim['attributes'] if k.startswith('JOINTS_'))
        js = [glb.accessor(prim['attributes']['JOINTS_' + s]).astype(np.int64) for s in sets]
        ws = [glb.accessor(prim['attributes']['WEIGHTS_' + s]) for s in sets]
        deltas = [glb.accessor(t['POSITION']) for t in prim.get('targets', []) if 'POSITION' in t]
        for i in used:
            influence = {}
            for j, w in zip(js, ws):
                for joint, share in zip(j[i], w[i]):
                    if share > 0:
                        influence[names[joint]] = influence.get(names[joint], 0.0) + share
            weights.append(influence)
            morphs.append(np.array([d[i] for d in deltas]).reshape(-1, 3))
        if skin and 'inverseBindMatrices' in skin:
            binds.update(zip(names, glb.accessor(skin['inverseBindMatrices'])))
    used_joints = {n for w in weights for n, share in w.items() if share >= WEIGHT_TOL}
    return {'pos': np.array(pos).reshape(-1, 3), 'weights': weights, 'morphs': morphs,
            'tris': {m: np.concatenate(t) for m, t in tris.items()},
            'binds': {n: b for n, b in binds.items() if n in used_joints}, 'transforms': transforms}


def spots(pos):
    """A spot per vertex: vertices closer than TOL / 2 share one (a recompile may weld two that sit 0.003 mm
    apart, Graves' head)."""
    parent = np.arange(len(pos))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(pos).query_pairs(TOL / 2) if len(pos) else ():
        parent[root(i)] = root(j)
    return np.array([root(i) for i in range(len(pos))], np.int64)


def same_vertex(a, b):
    (wa, ma), (wb, mb) = a, b
    if any(abs(wa.get(n, 0.0) - wb.get(n, 0.0)) > WEIGHT_TOL for n in set(wa) | set(wb)):
        return False
    return ma.shape == mb.shape and (not len(ma) or np.abs(ma - mb).max() <= TOL)


def differs(game, mod):
    """Why the mod's piece isn't the game's, or None. Vertices are matched by position (within TOL: a recompile
    moves them a little) since a recompiled model orders and splits them its own way."""
    if game['transforms'] != mod['transforms']:
        return 'placed differently'
    if set(game['tris']) != set(mod['tris']):
        return f'materials {sorted(game["tris"])} vs {sorted(mod["tris"])}'
    game_spot = spots(game['pos'])
    dist, nearest = cKDTree(game['pos']).query(mod['pos'])
    if len(dist) and dist.max() > TOL:
        return f'{int((dist > TOL).sum())} vertices moved (up to {dist.max() * 1000:.2f} mm)'
    mod_spot = game_spot[nearest]
    missing = len(set(game_spot.tolist()) - set(mod_spot.tolist()))
    if missing:
        return f'{missing} vertices missing'
    for mat in game['tris']:
        a = Counter(map(tuple, np.sort(game_spot[game['tris'][mat]], axis=1).tolist()))
        b = Counter(map(tuple, np.sort(mod_spot[mod['tris'][mat]], axis=1).tolist()))
        if a != b:
            return f'{mat}: {sum((a - b).values())} triangles differ'
    at = {}
    for i, s in enumerate(game_spot):
        at.setdefault(s, []).append((game['weights'][i], game['morphs'][i]))
    bad = 0
    for i, s in enumerate(mod_spot):
        v = (mod['weights'][i], mod['morphs'][i])
        bad += not any(same_vertex(v, g) for g in at[s])
    if bad:
        return f'skin weights or morphs differ at {bad} vertices'
    moved = sorted(n for n in set(game['binds']) | set(mod['binds'])
                   if n not in game['binds'] or n not in mod['binds']
                   or np.abs(game['binds'][n] - mod['binds'][n]).max() > BIND_TOL)
    if moved:
        return f'bones {", ".join(moved[:5])} differ'
    return None


def piece_primitives(glb, hero, name):
    spec = hero.cfg.get('split', {}).get(name)
    if spec is None:
        return glb.primitives(mesh_suffix=name)
    if isinstance(spec, list):
        return glb.primitives(mats=set(spec))
    # bone, near and card splits take part of a material: the whole material is compared, which can only say no
    # more often than needed
    mats = set(spec['mats']) | set(spec.get('cards', {}).get('mats', []))
    return [p for p in glb.primitives(mats=mats)
            if 'mesh' not in spec or glb.doc['meshes'][p[0]['mesh']]['name'].split('.')[-1] == spec['mesh']]


def compare(hero, game, mod):
    for name in face_pieces(hero.cfg['face']):
        a = piece_primitives(game, hero, name)
        b = piece_primitives(mod, hero, name)
        if not a and name == hero.cfg['face']['part']:
            return f'{name}: not in the game model'
        if not b and a:
            return f'{name}: not in the mod'
        why = differs(describe(game, a), describe(mod, b))
        if why:
            return f'{name}: {why}'
    return None


def main():
    slug, game_glb, mod_glb, out = sys.argv[1:5]
    hero = Hero(slug)
    hero.cfg = hero.stamp_cfg
    why = compare(hero, Glb(game_glb), Glb(mod_glb)) if hero.cfg.get('face') else 'no face'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'fits': why is None, 'why': why or ''}, f)
    print('face fits the mod' if why is None else 'face does not fit the mod: ' + why)


if __name__ == '__main__':
    main()
