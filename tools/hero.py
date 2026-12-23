"""Hero registry (heroes.json) and the per-hero file layout.

Build files go under DLRIG_WORK/<slug>/ (default heroes/<slug>/), finished files under DLRIG_OUT/<slug>/ when
DLRIG_OUT is set, else heroes/<slug>/out/."""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# values the rig takes from the game clips (held-prop grips, twist weights), kept so builds without clips match
RIGDATA = os.path.join(ROOT, 'rigdata')
FACES = os.path.join(ROOT, 'faces')
# raised when a change to the rig build makes earlier rigs wrong, so they show as needing a rebuild. Changes to one
# hero's own data (heroes.json entry, rigdata, face spec) are caught by rig_stamp's hash without a bump.
RIG_BUILDER = 11
# heroes.json keys made for the game's own meshes, left out when a mod swaps the model (pipeline.py sets
# DLRIG_MESH_REPLACED=1): the rig is built like a hero without a face. With DLRIG_MESH_REPLACED=face the mod keeps the
# game's face (facefit.py), so the face and the splits of its pieces stay.
MESH_KEYS = ('split', 'face', 'drop', 'drop_materials')


def face_pieces(face):
    """The names the face build reads geometry from: its part and mesh, mesh-named eyes, tongue mesh, riders, pins
    and followers. Each is a heroes.json split piece, a model mesh or (eyes) a material."""
    names = {face['part'], face.get('mesh', face['part'])}
    for key in ('eyes', 'tongue_mesh'):
        if isinstance(face.get(key), str):
            names.add(face[key])
    names.update(face.get('ride', []))
    names.update(face.get('pin', {}))
    names.update(face.get('follow', {}))
    return sorted(names)


def heroes():
    return json.load(open(os.path.join(ROOT, 'heroes.json')))


class Hero:
    def __init__(self, slug):
        cfg = next((h for h in heroes() if h['slug'] == slug), None)
        if cfg is None:
            sys.exit(f'unknown hero {slug!r}; see heroes.json')
        self.stamp_cfg = cfg
        replaced = os.environ.get('DLRIG_MESH_REPLACED')
        if replaced in ('1', 'face'):
            cfg = {k: v for k, v in cfg.items() if k not in MESH_KEYS}
        if replaced == 'face' and 'face' in self.stamp_cfg:
            cfg['face'] = self.stamp_cfg['face']
            pieces = face_pieces(cfg['face'])
            split = {k: v for k, v in self.stamp_cfg.get('split', {}).items() if k in pieces}
            if split:
                cfg['split'] = split
        self.cfg = cfg
        self.slug = slug
        self.name = cfg['name']
        self.model = cfg['model']
        self.dir = os.path.join(os.environ.get('DLRIG_WORK') or os.path.join(ROOT, 'heroes'), slug)
        stem = self.model[:-len('.vmdl')]
        self.raw_glb = os.path.join(self.dir, 'raw', stem + '.glb')
        self.anim_glb = os.path.join(self.dir, 'anim', stem + '.glb')
        self.vmdl = os.path.join(self.dir, 'dec', self.model)
        self.data = os.path.join(self.dir, 'data')
        out_root = os.environ.get('DLRIG_OUT')
        self.out = os.path.join(out_root, slug) if out_root else os.path.join(self.dir, 'out')
        self.face = cfg.get('face')
        self.rename = cfg.get('rename', {})
        self.drop = set(cfg.get('drop', []))
        self.cloth_links = [tuple(p) for p in cfg.get('cloth_links', [])]

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    @property
    def extra_models(self):
        """heroes.json "extra_models": separate game models the hero uses (Bebop's fired hook hand) ->
        [(key, cfg, glb path)]; key prefixes the model's bones and names its control."""
        out = []
        for name, cfg in self.cfg.get('extra_models', {}).items():
            key = ''.join(c if c.isalnum() else '_' for c in name.lower()).strip('_')
            out.append((key, dict(cfg, name=name), os.path.join(self.dir, 'raw', cfg['model'][:-len('.vmdl')] + '.glb')))
        return out

    @property
    def extra_clips(self):
        """Extra models with clips of their own ("clips": true, the patrons' weakened cores) -> [(key, anim glb)];
        their clips join the hero's action library on the model's bones."""
        return [(key, os.path.join(self.dir, 'anim', cfg['model'][:-len('.vmdl')] + '.glb'))
                for key, cfg, _glb in self.extra_models if cfg.get('clips')]

    @property
    def base_blend(self):
        return os.path.join(self.dir, 'build', f'{self.slug}.blend')

    @property
    def rig_blend(self):
        return os.path.join(self.out, f'{self.slug}_rig.blend')

    @property
    def rig_stamp_file(self):
        return os.path.join(self.out, f'{self.slug}_rig.json')

    @property
    def models(self):
        """The game models the rig is built from: the hero's and its extra models."""
        return [self.model] + [cfg['model'] for _key, cfg, _glb in self.extra_models]

    def rig_stamp(self, mods=None):
        """mods: mods.fingerprint of the mods the rig was built with, so a changed or removed mod shows as old."""
        data = hashlib.sha1(json.dumps(self.stamp_cfg, sort_keys=True).encode())
        for path in (self.rigdata, os.path.join(FACES, f'{self.slug}.json')):
            if os.path.exists(path):
                data.update(open(path, 'rb').read())
        stamp = {'builder': RIG_BUILDER, 'data': data.hexdigest()[:16]}
        if mods:
            stamp['mods'] = mods
        return stamp

    @property
    def anims_blend(self):
        return os.path.join(self.out, f'{self.slug}_anims.blend')

    @property
    def rigdata(self):
        return os.path.join(RIGDATA, f'{self.slug}.json')


def from_argv():
    """The hero slug: first argument after '--' when run inside Blender, else argv[1]."""
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    return Hero(args[0]), args[1:]
