"""Frames of the game with their depth, debug views, and the render layers: World, Characters, Effects, Shadows and
each character on its own. lk is the gamerender Link that talks to the game."""
import math
import re
import time

import numpy as np

from . import gamelaunch

# Render layers: scene system classes (sc_showclasses) each layer draws. Classes not
# listed are hidden from every layer, so something new can't leak into one. Lights and probes draw nothing
# themselves but light the layer: kept in all of them (without, characters lose ~2% and effects most of their light).
LAYER_CLASSES = {
    'World': {'AggregateDesc', 'Default', 'MeshBuilderObject', 'ZipLineRopeSegment', 'InstancedMesh', 'Skybox',
              'projectedDecal', 'panorama_world_panel'},
    'Characters': {'SkinnedObject'},
    'Effects': {'ParticleSystem'},
}
LIGHTING_CLASSES = {'BarnLight', 'OmniLight', 'DirectionalLight', 'LightProbeVolume', 'EnvMap'}
# Not a class set: what the characters darken on the world (their shadows, drop shadows, contact shading), as the
# world with them over the world without. World x Shadows is the world as the Combined shows it. F12 only.
SHADOW_LAYER = 'Shadows'
RENDER_LAYERS = (*LAYER_CLASSES, SHADOW_LAYER)
# Each Character: one more Characters layer per rig, named this + the armature's name, drawn with only its entities.
CHARACTER_LAYER = 'Character '
SHADOW_DARK = 1e-3  # world darker than this reads no shadow (the ratio is noise there)
# The map's sky is skinned too (Hideout: objects 40000+ units out): characters stop here.
CHARACTER_DEPTH_MAX = 32768.0
# Characters the full frame shows something nearer than are held out (Midtown's map has skinned props behind its
# walls); the slack covers a character that moved a little between the two captures.
HOLDOUT_SLACK = 0.03
HOLDOUT_SLACK_UNITS = 4.0
# Against a world-only frame (same poses, no character of its own to jitter against) the test can be this tight:
# feet a few units into a rug or floor are hidden as in the full frame. Depth noise between frames is ~4e-5.
WORLD_DEPTH_EPS = 1e-3
# Skinned objects up to this size (bounds, units) are characters: heroes, NPCs, animals, props; the skies are
# 50000+. The margin covers a character that moved between the capture and the sc_dumpworld right after it.
CHARACTER_BOX_MAX = 4096.0
CHARACTER_BOX_MARGIN = 16.0
# How far past a character's depth edge its alpha may reach: the game's outline round heroes is 1-2 px at 1080p.
CHARACTER_EDGE_PX = 2
# The game draws the outline round heroes only against the world (none in a characters-only frame): the Characters
# layer takes it from what the full frame darkens next to them, this wide at 1080p (2-3 px measured at 2160p).
OUTLINE_PX = 1.5
# The seasonal snow (cover and falling flakes, one switch) is drawn in every class: it stays in World and Shadows,
# and is off for the Characters and Effects frames. -1 = auto (citadel_seasonal_snow).
SNOW_CVAR = 'r_citadel_snow'
# Frames after a class flag change still carry the old scene for ~0.1 s (temporal history).
LAYER_SETTLE = 0.15
# mat_fullbright debug views drawn into the HDR scene colour (build 6865, checked on the Hideout): 21 the shading
# normal (normal maps on) in world space as sRGB-encoded 0.5 n + 0.5, 24 the same without normal maps, 6 only what
# draws unlit and forward, 16 (13, 17-20, 25-39 alike) everything forward, lit (characters, translucents, effects).
# 8 and 22/23 are other encodings, 1 albedo, 2 lighting. The lighting cvars leave the lightmapped world lit but take
# all light off forward draws: 16 with EMISSION_CVARS is what forward draws emit (effects, translucent self-illum
# like Midtown's Archmother statue, which 6 misses); deferred self-illumination is in neither.
NORMAL_VIEW = 21
EMISSION_VIEW = 16
EMISSION_CVARS = {'r_directlighting': '0', 'r_indirectlighting': '0', 'r_rendersun': '0'}
# The scene pass's colour targets at the present (D3D11, build of 11-30): 0 HDR colour (R16G16B16A16), 1 normal +
# a character mask in alpha (R10G10B10A2), 2 an 8-bit copy of the lit colour, 3 roughness, bloom amount / 20,
# self-illumination / 10, metalness (R8G8B8A8), 4 lightmap UV (R16G16).
SELF_ILLUM_TARGET = 3
SELF_ILLUM_CHANNEL = 2
SELF_ILLUM_MIN = 0.5 / 255


def capture_with_depth(lk, view, hdr=False, target=0):
    """A bridge frame of this view and the game depth of the same camera (game units, view axis, inf for sky);
    hdr: (frame, depth, the scene pass target of the depth's frame: 0 the HDR colour, SCENE_TARGETS)."""
    # Held across both: a Rendered viewport's view thread placing its camera between the frame and the depth grab
    # gave the depth of the viewport's view (its seq then also passed the tag check).
    with lk.shot_lock:
        for _ in range(3):
            rgb = lk.capture_stream(view)
            if hdr:
                z, tags, colour = lk.stream.depth(hdr=True, target=target)
            else:
                (z, tags), colour = lk.stream.depth(), None
            if tags['camera'] == lk.bridge.seq:
                return (rgb, z, colour) if hdr else (rgb, z)
    raise TimeoutError('the game depth never showed this camera')


def capture_debug_view(lk, view, mode, cvars=None):
    """The HDR scene colour of this view drawn in a mat_fullbright debug view (NORMAL_VIEW, EMISSION_VIEW) with
    these cvars set too, and its depth; the game's own settings again after."""
    settings = {'mat_fullbright': str(mode), **(cvars or {})}
    before = {name: '0' if name == 'mat_fullbright' else '1' for name in settings}
    before.update(lk.con.read_cvars(list(settings)))
    lk.con.printed(*(f'{name} {value}' for name, value in settings.items()))
    try:
        time.sleep(LAYER_SETTLE)
        _rgb, z, colour = capture_with_depth(lk, view, hdr=True)
    finally:
        try:
            lk.con.printed(*(f'{name} {value}' for name, value in before.items()))
        except TimeoutError:
            pass
        time.sleep(LAYER_SETTLE)
    return colour, z


def capture_emission(lk, view, lit=None):
    """Emission and its depth: the lit HDR colour where the G-buffer marks self-illumination (deferred, so
    EMISSION_VIEW leaves it out; the light on those pixels is ~15 % of them on the Hideout's lit windows), elsewhere
    EMISSION_VIEW unlit (effects, flames, fire, translucent self-illumination: forward, drawn over the deferred
    self-illumination in the lit colour). lit: the HDR colour of this view if taken already."""
    _rgb, _z, gbuffer = capture_with_depth(lk, view, hdr=True, target=SELF_ILLUM_TARGET)
    if lit is None:
        _rgb, _z, lit = capture_with_depth(lk, view, hdr=True)
    unlit, z = capture_debug_view(lk, view, EMISSION_VIEW, EMISSION_CVARS)
    if not gbuffer.shape == lit.shape == unlit.shape:
        raise OSError('the game\'s frames changed size during the Emission pass')
    glows = gbuffer[..., SELF_ILLUM_CHANNEL] > SELF_ILLUM_MIN
    return np.where(glows[..., None], lit, unlit), z


def normals_from_view(colour, z):
    """World-space unit normals (Blender's axes are the game's) out of NORMAL_VIEW's colour, 0 for the sky."""
    c = np.clip(colour[..., :3], 0.0, 1.0)
    encoded = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    n = encoded * np.float32(2) - np.float32(1)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(length > 1e-4, n / np.maximum(length, 1e-4), 0.0)
    n[~np.isfinite(z)] = 0.0
    return n.astype(np.float32)


def capture_frame(lk, view, linear=False):
    """(RGBA, depth) of this view: the displayed frame, or with linear the HDR scene colour of the depth's frame."""
    if linear:
        _rgb, z, colour = capture_with_depth(lk, view, hdr=True)
        return colour, z
    return capture_with_depth(lk, view)


def capture_layers(lk, view, names, full_z, masks=None, linear=False, solos=None, full=None):
    """{layer: (premultiplied RGBA, depth)} game frames of this view drawing only each layer's scene classes
    (LAYER_CLASSES), every class shown again after. World is opaque; Characters are covered where they drew depth
    and nothing in the full frame (depth full_z) stands in front of them (character_alpha);
    Effects take their alpha from a black/white pair (effects_alpha), or 0 (Alpha Over adds them) on bridges
    without the forced clear, and are cut where the world hides them (effects_visibility). masks, if given, gets
    the Characters layer's character_kept mask. linear: from the HDR scene colour (Scene Linear). solos: {layer:
    entities} of the character layers (CHARACTER_LAYER): the Characters layer with only those entities drawn; left
    out if the bridge can't solo. full: the full frame's colour (as linear has it), for the outline (outline_alpha).
    The seasonal snow is off for the Characters and Effects frames (SNOW_CVAR)."""
    classes = lk.scene_classes()
    if not classes:
        raise ConnectionError('the game console listed no scene classes')
    solos = dict(solos or {})
    if solos:
        try:
            lk.poses.solo(())
        except (OSError, AttributeError):
            solos = {}
    names = [name for name in names if name in RENDER_LAYERS or name in solos]
    layers = {}
    world, world_z = None, None
    boxes = None
    soloing = False
    snow = Snow(lk)
    try:
        for name in names:
            character = name == 'Characters' or name in solos
            if character and world_z is None:
                snow.set(True)
                lk.show_classes(LAYER_CLASSES['World'] | LIGHTING_CLASSES, classes)
                time.sleep(LAYER_SETTLE)
                world, world_z = capture_frame(lk, view, linear)
            snow.set(not (character or name == 'Effects'))
            if name == SHADOW_LAYER:
                layers[name] = capture_shadows(lk, view, classes, linear)
                continue
            if name in solos and not solos[name]:
                layers[name] = (np.zeros(full_z.shape + (4,), np.float32), np.full(full_z.shape, np.inf, np.float32))
                continue
            if name in solos:
                lk.poses.solo(solos[name])
                soloing = True
            elif soloing:
                lk.poses.solo(())
                soloing = False
            lk.show_classes(LAYER_CLASSES['Characters' if character else name] | LIGHTING_CLASSES, classes)
            time.sleep(LAYER_SETTLE)
            rgba, z = capture_frame(lk, view, linear)
            if name == 'World':
                world, world_z = rgba, z
            elif character:
                if boxes is None:
                    boxes = character_boxes(lk)
                kept = character_kept(lk, view, z, full_z, world_z, boxes)
                if masks is not None and name == 'Characters':
                    masks[name] = kept
                alpha, inside, z = character_alpha(lk, view, rgba, z, kept, full_z, classes, linear, full, world,
                                                          world_z)
                rgba[..., :3] *= inside[..., None]
                rgba[..., 3] = alpha
            elif name == 'Effects':
                # Right after the effects-only frame: particles animate, so the pair has to be close in time.
                lk.show_classes(None)
                time.sleep(LAYER_SETTLE)
                full, _z = capture_frame(lk, view, linear)
                lk.show_classes(set(classes) - LAYER_CLASSES[name], classes)
                time.sleep(LAYER_SETTLE)
                without, _z = capture_frame(lk, view, linear)
                lk.show_classes(LAYER_CLASSES[name] | LIGHTING_CLASSES, classes)
                time.sleep(LAYER_SETTLE)
                rgba[..., 3] = effects_alpha(lk, view, rgba, classes, linear)
                rgba *= effects_visibility(rgba, full, without)[..., None]
            layers[name] = (rgba, z)
    finally:
        if soloing:
            try:
                lk.poses.solo(())
            except OSError:
                pass
        snow.set(True)
        lk.show_classes(None)
        time.sleep(LAYER_SETTLE)
    return layers


def capture_shadows(lk, view, classes, linear=False):
    """(RGBA, depth) of the Shadows layer: the world frame with the characters over the one without them, per
    channel, 1 where nothing is darkened and on the characters themselves (and CHARACTER_EDGE_PX round them, where
    their edges blend into the world). Opaque; the depth is the world's."""
    world = LAYER_CLASSES['World'] | LIGHTING_CLASSES
    lk.show_classes(world | LAYER_CLASSES['Characters'], classes)
    time.sleep(LAYER_SETTLE)
    lit, lit_z = capture_frame(lk, view, linear)
    lk.show_classes(world, classes)
    time.sleep(LAYER_SETTLE)
    bare, z = capture_frame(lk, view, linear)
    return shadow_factor(lit, lit_z, bare, z), z


def shadow_factor(lit, lit_z, bare, z):
    """lit / bare (RGBA frames with and without the characters, depths lit_z and z) as an opaque multiplier."""
    in_front = lit_z < z * np.float32(1.0 - WORLD_DEPTH_EPS)
    away = _min_filter(np.where(in_front, np.float32(0), np.float32(1)), edge_px(z.shape[0])) > 0
    rgb = bare[..., :3]
    ratio = lit[..., :3] / np.maximum(rgb, np.float32(SHADOW_DARK))
    keep = away[..., None] & (rgb > SHADOW_DARK)
    out = np.ones(lit.shape, np.float32)
    out[..., :3] = np.where(keep, np.clip(ratio, 0.0, 1.0), np.float32(1))
    return out


# The white half of the alpha pair: a linear HDR clear of 0.25 shows as ~0.47 at the centre, leaving headroom
# below the tonemap's clip (~2.3) for effects drawn over it.
WHITE_CLEAR = (0.25, 0.25, 0.25, 1.0)
# The game's tonemap as captured frames read it (linear decode of the presented sRGB) per HDR scene value: Hideout,
# build 6865, an empty frame over forced clears of 2^(i/4), centre pixels. The vignette scales the HDR value before
# the tonemap (corners ~0.67 at every level), so a ratio of inverted values cancels it and the exposure.
TONEMAP_HDR = 2.0 ** (np.arange(-36, 5) / 4.0)
TONEMAP_DISPLAY = np.array((
    0.00152, 0.00212, 0.00243, 0.00273, 0.00335, 0.00402, 0.00518, 0.00605, 0.00750, 0.00913, 0.01096, 0.01370,
    0.01681, 0.02029, 0.02519, 0.03190, 0.03955, 0.04971, 0.06125, 0.07819, 0.09759, 0.12213, 0.15293, 0.19121,
    0.23456, 0.28744, 0.34669, 0.40723, 0.47352, 0.53946, 0.60384, 0.66537, 0.72308, 0.77586, 0.81487, 0.85498,
    0.88794, 0.92162, 0.94728, 0.97340, 0.99115))
WHITE_MIN = 0.02  # background darker than this: no alpha there


def untonemap(display):
    """HDR scene values (up to the exposure and vignette) of captured display values; clipped ones read as 2."""
    low = display * np.float32(TONEMAP_HDR[0] / TONEMAP_DISPLAY[0])
    hdr = np.interp(display, TONEMAP_DISPLAY, TONEMAP_HDR).astype(np.float32)
    return np.where(display < TONEMAP_DISPLAY[0], low, hdr)


def _min_filter(a, radius):
    """Minimum over a (2 radius + 1) square around each pixel of a 2D array (inf beyond the edges)."""
    h, w = a.shape
    padded = np.pad(a, radius, constant_values=np.inf)
    out = a.copy()
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            np.minimum(out, padded[dy:dy + h, dx:dx + w], out=out)
    return out


def skinned_boxes(lk):
    """(n, 2, 3) bounds (min, max, game units) of the skinned objects the main scene world has now (sc_dumpworld)."""
    world = None
    for line in lk.con.printed('sc_listworlds'):
        match = _WORLD_LINE.search(line)
        if match and (world is None or int(match.group(2)) > world[1]):
            world = (int(match.group(1)), int(match.group(2)))
    if world is None:
        raise ConnectionError('the game console listed no scene world')
    boxes = []
    for line in lk.con.printed(f'sc_dumpworld {world[0]}', timeout=10.0):
        match = _SKINNED_LINE.search(line)
        if match:
            boxes.append([float(v) for v in match.groups()])
    return np.array(boxes, np.float64).reshape(-1, 2, 3)


_WORLD_LINE = re.compile(r"Scene World\s+(\d+):.*'Engine RenderingWorldSession'\s*\[\s*(\d+) objects")
_NUMBER = r'\s*(-?[\d.]+(?:e[-+]?\d+)?)\s*'
_SKINNED_LINE = re.compile(r'class=\s*SkinnedObject,.*bounds=\(' + ','.join([_NUMBER] * 3) + r'\):\('
                           + ','.join([_NUMBER] * 3) + r'\)')


def view_points(z, view):
    """Game-space points (fh, fw, 3) of a depth frame of this view (rows bottom-up, view-axis game units)."""
    fh, fw = z.shape
    tv = math.tan(math.radians(view.vfov) / 2)
    th = tv * fw / fh
    p, y, r = (math.radians(a) for a in (view.pitch, view.yaw, view.roll))
    forward = np.array((math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)))
    right = np.array((math.sin(y), -math.cos(y), 0.0))
    up = np.cross(right, forward)
    # Source's Rx(roll) turns right towards -up
    right, up = right * math.cos(r) - up * math.sin(r), up * math.cos(r) + right * math.sin(r)
    u = ((np.arange(fw) + 0.5) / fw * 2 - 1) * th
    v = ((np.arange(fh) + 0.5) / fh * 2 - 1) * tv
    rays = forward + u[None, :, None] * right + v[:, None, None] * up
    return np.asarray(view.pos, np.float32) + z[..., None] * rays.astype(np.float32)


def in_boxes(points, boxes, margin):
    """Which points lie inside any of the boxes grown by margin."""
    inside = np.zeros(points.shape[:-1], bool)
    for lo, hi in boxes:
        inside |= np.all((points >= lo - margin) & (points <= hi + margin), axis=-1)
    return inside


def character_boxes(lk):
    """skinned_boxes no bigger than CHARACTER_BOX_MAX, or None if the console can't list them."""
    try:
        boxes = skinned_boxes(lk)
    except (OSError, TimeoutError):
        return None
    return boxes[(boxes[:, 1] - boxes[:, 0]).max(axis=1) <= CHARACTER_BOX_MAX]


def character_kept(lk, view, z, full_z, world_z=None, boxes=None):
    """Pixels of a characters-only frame (depth z) that show in the full frame (depth full_z): short of the sky
    (CHARACTER_DEPTH_MAX) with nothing in front in the full frame (HOLDOUT_SLACK) or in a world-only frame (depth
    world_z, WORLD_DEPTH_EPS), and inside the bounds of a skinned object no bigger than CHARACTER_BOX_MAX (the
    Hideout's sky domes come as near as ~20000 units through its windows). Hard 0/1: the game draws no AA on their
    edges. boxes: character_boxes, when known."""
    in_front = full_z * np.float32(1.0 + HOLDOUT_SLACK) + np.float32(HOLDOUT_SLACK_UNITS)
    kept = (z < CHARACTER_DEPTH_MAX) & (z <= in_front)
    if world_z is not None:
        kept &= z <= world_z * np.float32(1.0 + WORLD_DEPTH_EPS)
    if boxes is None:
        boxes = character_boxes(lk)
    if boxes is None:
        return kept
    rows, cols = np.nonzero(kept)
    if rows.size:
        points = view_points(z, view)[rows, cols]
        kept[rows, cols] = in_boxes(points, boxes, CHARACTER_BOX_MARGIN)
    return kept


def capture_character_mask(lk, view, full_z):
    """character_kept of a depth-only characters frame, for Cryptomatte when the Characters layer isn't rendered."""
    classes = lk.scene_classes()
    if not classes:
        raise ConnectionError('the game console listed no scene classes')
    try:
        lk.show_classes(LAYER_CLASSES['Characters'], classes)
        time.sleep(LAYER_SETTLE)
        _rgba, z = capture_with_depth(lk, view)
        return character_kept(lk, view, z, full_z)
    finally:
        lk.show_classes(None)
        time.sleep(LAYER_SETTLE)


def edge_px(height):
    """CHARACTER_EDGE_PX for a frame this tall (the outline grows with the resolution)."""
    return max(CHARACTER_EDGE_PX, math.ceil(CHARACTER_EDGE_PX * height / 1080))


def outline_alpha(full, world, kept, full_z, world_z):
    """Alpha of the game's outline round the kept characters: black, as much as the full frame darkens the world
    frame within OUTLINE_PX (at 1080p) outside them, where the full frame shows the world (not another character).
    Character shadows right at the edge come with it."""
    band = math.ceil(OUTLINE_PX * kept.shape[0] / 1080) + 1
    ring = (_min_filter(np.where(kept, np.float32(0), np.float32(1)), band) == 0) & ~kept
    ring &= full_z >= world_z * np.float32(1.0 - WORLD_DEPTH_EPS)
    luma = np.array((0.2126, 0.7152, 0.0722), np.float32)
    lit, bare = full[..., :3] @ luma, world[..., :3] @ luma
    alpha = 1.0 - lit / np.maximum(bare, np.float32(SHADOW_DARK))
    return np.where(ring & (bare > SHADOW_DARK), np.clip(alpha, 0.0, 1.0), np.float32(0)).astype(np.float32)


class Snow:
    """Turns the seasonal snow (SNOW_CVAR) off and back to the game's value, through the bridge's settings."""

    def __init__(self, lk):
        self.lk, self.value, self.on = lk, None, True
        try:
            result, value = lk.poses.settings(2, {SNOW_CVAR: 0})[SNOW_CVAR]
        except (OSError, AttributeError, KeyError, ValueError):
            return
        if not result and value != 0:
            self.value = value

    def set(self, on):
        if self.value is None or on == self.on:
            return
        try:
            self.lk.poses.settings(1, {SNOW_CVAR: self.value if on else 0})
            self.on = on
        except OSError:
            self.value = None


def character_alpha(lk, view, black, z, kept, full_z, classes, linear=False, full=None, world=None, world_z=None):
    """(alpha, covered, depth) of the Characters layer from its frame over the black clear (black, depth z), kept
    = character_kept. The depth mask alone is hard 0/1; the black/white pair (pair_alpha) adds the game's dark
    outline round heroes and see-through parts, read only on kept pixels and on clear ones within
    CHARACTER_EDGE_PX of a kept character (the pair can't see through the skinned sky, and held-out props behind
    walls stay out). covered marks the pixels whose colour belongs to the layer. full, world, world_z: the full and
    world-only frames, for the outline the game draws only against the world (outline_alpha)."""
    in_front = full_z * np.float32(1.0 + HOLDOUT_SLACK) + np.float32(HOLDOUT_SLACK_UNITS)
    depths = np.where(kept, z, np.float32(np.inf)).astype(np.float32)
    covered = (kept | np.isinf(z)) & (in_front >= _min_filter(depths, edge_px(z.shape[0])))
    nearest = _min_filter(depths, max(edge_px(z.shape[0]), math.ceil(OUTLINE_PX * z.shape[0] / 1080) + 1))
    pair = pair_alpha(lk, view, black, classes, linear)
    if pair is None:
        covered = kept
        alpha = kept.astype(np.float32)
    else:
        alpha = np.where(covered, pair, np.float32(0.0)).astype(np.float32)
    if full is not None and world is not None and full.shape == world.shape == black.shape:
        # where the outline wins the pixel is black: over the world it gives the full frame back
        outline = outline_alpha(full, world, kept, full_z, world_z) * (in_front >= nearest)
        dark = outline > alpha
        alpha = np.where(dark, outline, alpha).astype(np.float32)
        covered &= ~dark
    depth = np.where(alpha > 0, np.where(kept, z, nearest), np.float32(np.inf)).astype(np.float32)
    return alpha, covered.astype(np.float32), depth


def effects_alpha(lk, view, black, classes, linear=False):
    """Alpha of the Effects layer: smoke and cards get their cover, additive particles stay near 0 (pair_alpha).
    Zeros if the bridge can't force the clear."""
    alpha = pair_alpha(lk, view, black, classes, linear)
    return np.zeros(black.shape[:-1], np.float32) if alpha is None else alpha


def pair_alpha(lk, view, black, classes, linear=False):
    """Alpha of what is shown now, drawn over the black clear as black: the same classes again over a forced scene
    clear, then that clear with nothing drawn (the background with the game's vignette). With the tonemap undone
    (linear: HDR frames, nothing to undo), alpha = 1 - (white - black) / background in luminance. None if the
    bridge can't force the clear."""
    if lk.scene_clear_missing or not lk.poses or not _force_clear(lk, WHITE_CLEAR):
        return None
    try:
        time.sleep(LAYER_SETTLE)
        white, _z = capture_frame(lk, view, linear)
        lk.show_classes(set(), classes)
        time.sleep(LAYER_SETTLE)
        empty, _z = capture_frame(lk, view, linear)
    finally:
        try:
            lk.poses.scene_clear(None)
        except OSError:
            pass
    luma = np.array((0.2126, 0.7152, 0.0722), np.float32)
    undo = (lambda rgb: rgb) if linear else untonemap
    background = undo(empty[..., :3]) @ luma
    covered = np.maximum(undo(white[..., :3]) - undo(black[..., :3]), 0.0) @ luma
    alpha = 1.0 - covered / np.maximum(background, WHITE_MIN)
    return np.clip(np.where(background > WHITE_MIN, alpha, 0.0), 0.0, 1.0).astype(np.float32)


VISIBILITY_EPS = 1e-6  # where the effect barely changes the frame, lean to fully visible


def effects_visibility(effects, full, without):
    """Per pixel, how much of the effects layer the world lets through: particles write no depth and draw
    unoccluded with the world hidden, and soft particles lose their fade. Least squares fit of what the effects
    really add to the full frame (full - without) against what the layer would add over it unoccluded."""
    rgb, alpha = effects[..., :3], effects[..., 3:]
    would_add = rgb - alpha * without[..., :3]
    adds = full[..., :3] - without[..., :3]
    v = ((adds * would_add).sum(-1) + VISIBILITY_EPS) / ((would_add * would_add).sum(-1) + VISIBILITY_EPS)
    return np.clip(v, 0.0, 1.0).astype(np.float32)


def _force_clear(lk, color, timeout=1.0):
    """Turn the forced scene clear on and wait until the game has drawn a few scene passes with it. False (and
    remembered for the session) when the bridge can't."""
    try:
        state, first = lk.poses.scene_clear(color)
        end = time.time() + timeout
        while state != 2 and time.time() < end:
            state, forced = lk.poses.scene_clear(color)
            if forced >= first + 3:
                return True
            time.sleep(0.005)
    except TimeoutError:
        state = None
    gamelaunch.log(f'render layers: no forced scene clear (bridge state {state}): Effects alpha 0, '
                   'Characters edges hard')
    lk.scene_clear_missing = True
    return False
