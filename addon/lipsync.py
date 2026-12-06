# SPDX-License-Identifier: GPL-3.0-or-later
"""Lip Sync: a hero's voice line from the game (or any audio file) as a sound strip, with the rig's mouth keyed to it
on a 'Lip Sync' NLA track. Mouth shapes come from Rhubarb Lip Sync (MIT, downloaded on first use), given the line's
subtitle text from the game's localization; Jaw Only follows the loudness instead."""
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile

import aud
import bpy
import numpy as np

from . import uitext

RHUBARB_VERSION = '1.14.0'
RHUBARB_URL = ('https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v{v}/'
               'Rhubarb-Lip-Sync-{v}-{os}.zip')
RHUBARB_SHA256 = {
    'Linux': 'a9a9074862cff47b2d59b8bf399a678a3b0b74f9452ad6ad94cb292913dd8667',
    'Windows': '62fa416a8d5e382a3828ee4bef358ce520d0b4cabdeaea75a7ac266d098d1fe3',
    'macOS': 'f991deacac6c973a14a4431a16a58b842f436531e120cfaea142c87c0d3ab4c5',
}

FACE = 'FACE'
TRACK = 'Lip Sync'
VO = 'sounds/vo/'
TRANSCRIPTS = 'resource/localization/citadel_generated_vo/citadel_generated_vo_english.txt'
PAGE = 6
# seconds a mouth shape takes to blend into the next
EASE = 0.06


def both(name, v):
    return {name + 'Left': v, name + 'Right': v}


# Rhubarb's mouth shapes (A-F basic, G H X extended) as ARKit slider weights
SHAPES = {
    'X': {},
    'A': {**both('mouthPress', 0.6), 'mouthRollUpper': 0.3, 'mouthRollLower': 0.3, 'mouthClose': 0.1},
    'B': {'jawOpen': 0.08, **both('mouthStretch', 0.3), **both('mouthUpperUp', 0.15), **both('mouthLowerDown', 0.15)},
    'C': {'jawOpen': 0.3, **both('mouthStretch', 0.2), **both('mouthLowerDown', 0.25), **both('mouthUpperUp', 0.1)},
    'D': {'jawOpen': 0.55, **both('mouthLowerDown', 0.25)},
    'E': {'jawOpen': 0.3, 'mouthFunnel': 0.5},
    'F': {'jawOpen': 0.1, 'mouthPucker': 0.85},
    'G': {'mouthRollLower': 0.7, **both('mouthUpperUp', 0.3), 'jawOpen': 0.05},
    'H': {'jawOpen': 0.25, **both('mouthUpperUp', 0.15), 'tongueOut': 0.25},
}
CHANNELS = sorted({k for w in SHAPES.values() for k in w})
JAW_OPEN = 0.55


def _addon():
    return importlib.import_module(__package__)


def _is_rig(ob):
    return ob is not None and ob.type == 'ARMATURE' and 'dlrig' in ob


def rig_of(context):
    """The rig the Hero Rig panel shows (rig_ui.rig), when it has a face."""
    ob = context.active_object
    if ob is not None and not _is_rig(ob):
        ob = ob.find_armature() or ob.parent
    if not _is_rig(ob):
        ob = next((o for o in bpy.data.objects if _is_rig(o)), None)
    return ob if ob is not None and FACE in ob.pose.bones else None


def codename(slug):
    return next((h.get('codename', slug) for h in _addon().heroes() if h['slug'] == slug), slug)


def display(text):
    # the panel check reads any "..." as Blender's cut mark
    return re.sub(r'\s*(\.\.\.|\u2026)\s*', ' ', text).strip()


# ---------------------------------------------------------------- the game's voice lines

class Line:
    __slots__ = ('path', 'name', 'folder', 'text', 'search')

    def __init__(self, path, text):
        self.path = path
        self.name = os.path.basename(path)[:-len('.vsnd_c')]
        self.folder = path[len(VO):].split('/')[0]
        self.text = text
        self.search = (text + ' ' + self.name).lower()

    def label(self):
        return display(self.text) or self.name


def read_transcripts(pak):
    path = os.path.join(os.path.dirname(pak), *TRANSCRIPTS.split('/'))
    try:
        text = open(path, encoding='utf-8-sig', errors='replace').read()
    except OSError:
        return {}
    return {k: re.sub(r'<[^>]*>', '', v).strip()
            for k, v in re.findall(r'^\s*"([^"]+)"\s+"(.*)"\s*$', text, re.M)}


def build_index(pak):
    """Every voice line in the game: the subtitle keys are sound event names, the file's name plus a suffix
    (haze_ally_astro_bounce_pad_01_hero_3d is sounds/vo/haze/haze_ally_astro_bounce_pad_01.vsnd_c)."""
    mods = _addon().tools_module('mods')
    entries, _ = mods.listing(pak)
    files = {}
    for p in entries:
        if p.startswith(VO) and p.endswith('.vsnd_c'):
            files.setdefault(os.path.basename(p)[:-len('.vsnd_c')], p)
    text = {}
    for key, line in read_transcripts(pak).items():
        cut = len(key)
        while cut > 0:
            name = key[:cut]
            if name in files:
                text.setdefault(name, line)
                break
            cut = key.rfind('_', 0, cut)
    # spoken lines before the efforts and breaths, which have no subtitle
    return sorted((Line(p, text.get(n, '')) for n, p in files.items()), key=lambda ln: (not ln.text, ln.path))


class Index:
    def __init__(self):
        self.pak = None
        self.lines = None
        self.error = ''
        self.loading = False
        self._query = None
        self._found = []

    def ensure(self, context):
        if self.lines is not None or self.loading:
            return
        try:
            pak = _addon().game_pak(context)
        except Exception as e:
            self.error = f'Deadlock not found: {e}'
            return
        self.loading, self.error = True, ''

        def work():
            try:
                self.lines = build_index(pak)
                self.pak = pak
            except Exception as e:
                self.error = f'Could not read the voice lines: {e}'
            self.loading = False
            bpy.app.timers.register(_redraw)
        threading.Thread(target=work, daemon=True).start()

    def find(self, query, folder):
        key = (query, folder)
        if key != self._query:
            words = query.lower().split()
            self._found = [ln for ln in self.lines if (folder is None or ln.folder == folder)
                           and all(w in ln.search for w in words)]
            self._query = key
        return self._found

    def get(self, path):
        return next((ln for ln in self.lines or () if ln.path == path), None)


_index = Index()


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in ('VIEW_3D', 'SEQUENCE_EDITOR', 'DOPESHEET_EDITOR', 'NLA_EDITOR'):
                area.tag_redraw()


def extract_line(pak, line):
    """The line's mp3 (a vsnd_c's audio sits after its resource blocks) as the game plays it, so a sound mod's
    replacement wins. Returns (path, modded)."""
    from . import s2res
    data, vpk = _addon().tools_module('mods').find(pak, line.path)
    if data is None:
        raise RuntimeError(f'{line.path} is not in the game files')
    audio = s2res.read_resource(data).tail
    out = os.path.join(_addon().user_dir('lipsync'), line.name + '.mp3')
    with open(out, 'wb') as f:
        f.write(audio)
    return out, vpk != pak


# ---------------------------------------------------------------- Rhubarb

def rhubarb_os():
    return {'win32': 'Windows', 'darwin': 'macOS'}.get(sys.platform, 'Linux')


def rhubarb_exe():
    name = 'rhubarb.exe' if sys.platform == 'win32' else 'rhubarb'
    return os.path.join(_addon().user_dir('rhubarb'), RHUBARB_VERSION, name)


def fetch_rhubarb(job):
    """Downloads Rhubarb's release zip and keeps the program and its res/ (the speech models), not the extras."""
    system = rhubarb_os()
    url = RHUBARB_URL.format(v=RHUBARB_VERSION, os=system)
    dest = os.path.dirname(rhubarb_exe())
    job.status = 'Downloading Rhubarb Lip Sync (first time only)'
    tmp = tempfile.NamedTemporaryFile(suffix='.zip', delete=False)
    try:
        sha = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=30) as r, tmp:
            size = int(r.headers.get('Content-Length') or 0)
            got = 0
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
                sha.update(chunk)
                got += len(chunk)
                job.progress = got / size if size else 0.0
                if job.cancelled:
                    raise RuntimeError('Cancelled')
        if sha.hexdigest() != RHUBARB_SHA256[system]:
            raise RuntimeError(f'the download from {url} is not the expected file')
        part = dest + '.part'
        shutil.rmtree(part, ignore_errors=True)
        with zipfile.ZipFile(tmp.name) as z:
            for m in z.infolist():
                rel = m.filename.split('/', 1)[-1]
                if rel in ('rhubarb', 'rhubarb.exe', 'LICENSE.md') or (rel.startswith('res/') and not m.is_dir()):
                    target = os.path.join(part, *rel.split('/'))
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with z.open(m) as src, open(target, 'wb') as out:
                        shutil.copyfileobj(src, out)
        exe = os.path.join(part, os.path.basename(rhubarb_exe()))
        os.chmod(exe, 0o755)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(part, dest)
    finally:
        os.unlink(tmp.name)


def run_rhubarb(job, wav, text):
    args = [rhubarb_exe(), '-f', 'json', '--extendedShapes', 'GHX', '--machineReadable']
    if text:
        dialog = wav[:-4] + '.txt'
        with open(dialog, 'w', encoding='utf-8') as f:
            f.write(text)
        args += ['-d', dialog]
    out = wav[:-4] + '.json'
    args += ['-o', out, wav]
    job.status, job.progress = 'Finding the mouth shapes', 0.0
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            encoding='utf-8', errors='replace',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    job.proc = proc
    errors = []
    for line in proc.stderr:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get('type') == 'progress':
            job.progress = msg.get('value', 0.0)
        elif msg.get('type') == 'failure':
            errors.append(msg.get('reason', ''))
    proc.wait()
    if job.cancelled:
        raise RuntimeError('Cancelled')
    if proc.returncode != 0 or not os.path.exists(out):
        raise RuntimeError('Rhubarb failed' + (f': {errors[0]}' if errors else f' (exit {proc.returncode})'))
    with open(out, encoding='utf-8') as f:
        return [(c['start'], c['end'], c['value']) for c in json.load(f)['mouthCues']]


# ---------------------------------------------------------------- audio and keys

def to_wav(src):
    """16 kHz mono 16-bit WAV (what Rhubarb reads) of any file Blender's audio library can open."""
    out = os.path.join(_addon().user_dir('lipsync'), 'work', os.path.splitext(os.path.basename(src))[0] + '.wav')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    aud.Sound(src).rechannel(1).resample(16000, False).write(
        out, 16000, aud.CHANNELS_MONO, aud.FORMAT_S16, aud.CONTAINER_WAV, aud.CODEC_PCM)
    return out


def loudness_keys(src, fps):
    """jawOpen per frame from the audio's loudness, for lines without words (efforts, screams) or as a quick pass."""
    rate = 16000
    samples = aud.Sound(src).rechannel(1).resample(rate, False).data()[:, 0]
    step = rate / fps
    n = max(1, int(len(samples) / step) + 1)
    rms = np.array([np.sqrt(np.mean(samples[int(i * step):int((i + 1) * step)] ** 2) if int(i * step) < len(samples)
                            else 0.0) for i in range(n)])
    peak = np.percentile(rms[rms > 0], 95) if np.any(rms > 0) else 1.0
    level = np.clip(rms / max(peak, 1e-6), 0, 1)
    # speech below ~10% of the loud parts is breath and room noise
    level = np.clip((level - 0.1) / 0.9, 0, 1)
    level = np.convolve(level, [0.25, 0.5, 0.25], mode='same')
    return {'jawOpen': [(float(i), float(v) * JAW_OPEN) for i, v in enumerate(level)] + [(float(n), 0.0)]}


def cue_keys(cues, fps):
    """Each shape reached at its cue's start and held until EASE before the next cue."""
    keys = {ch: [] for ch in CHANNELS}
    for start, end, shape in cues:
        f0, f1 = start * fps, end * fps
        ease = min(EASE * fps, (f1 - f0) / 2)
        frames = [f0] + ([f1 - ease] if f1 - ease > f0 + 0.5 else [])
        weights = SHAPES.get(shape, {})
        for ch in CHANNELS:
            keys[ch].extend((f, weights.get(ch, 0.0)) for f in frames)
    return keys


def channelbag(action, slot):
    layer = action.layers[0] if action.layers else action.layers.new('Layer')
    strip = layer.strips[0] if layer.strips else layer.strips.new(type='KEYFRAME')
    return strip.channelbag(slot, ensure=True)


def free_track(ad, first, last):
    for track in ad.nla_tracks:
        if track.name.startswith(TRACK) and all(s.frame_end <= first or s.frame_start >= last for s in track.strips):
            return track
    track = ad.nla_tracks.new()
    track.name = TRACK
    return track


def key_rig(rig, name, keys, start, strength):
    """The keys as an action on the rig's Lip Sync NLA track from frame `start`: it only holds the mouth sliders, so
    it plays over the body animation and can be moved or muted as a whole."""
    act = bpy.data.actions.new(f'Lip Sync {name}')
    slot = act.slots.new('OBJECT', rig.name)
    cb = channelbag(act, slot)
    group = cb.groups.new('Lip Sync')
    for ch, pts in keys.items():
        if not pts:
            continue
        fc = cb.fcurves.new(f'pose.bones["{FACE}"]["{ch}"]')
        fc.group = group
        fc.keyframe_points.add(len(pts))
        fc.keyframe_points.foreach_set('co', [x for f, v in pts for x in (f, min(1.0, v * strength))])
        for kp in fc.keyframe_points:
            kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
        fc.update()
    first, last = act.frame_range
    ad = rig.animation_data or rig.animation_data_create()
    track = free_track(ad, start + first, start + last)
    strip = track.strips.new(act.name, int(start), act)
    strip.action_slot = slot
    strip.blend_type = 'REPLACE'
    # without this the first strip of a track holds its first mouth shape over every frame before it
    strip.extrapolation = 'NOTHING'
    return strip


def add_sound(scene, path, start, name, fps, pack):
    """A sound strip on the first channel free over the line; packed when the file is our own extracted copy."""
    se = scene.sequence_editor or scene.sequence_editor_create()
    sound = aud.Sound(path)
    end = start + sound.length / sound.specs[0] * fps + 1
    channel = 1
    while any(s.channel == channel and not (s.frame_final_end <= start or s.frame_final_start >= end)
              for s in se.strips_all):
        channel += 1
    strip = se.strips.new_sound(name, path, channel, int(start))
    if pack and not strip.sound.packed_file:
        strip.sound.pack()
    return strip


# ---------------------------------------------------------------- the job

class Job:
    def __init__(self):
        self.status = 'Starting'
        self.progress = 0.0
        self.error = ''
        self.cues = None
        self.done = False
        self.cancelled = False
        self.proc = None

    def run(self, wav, text):
        try:
            if not os.path.exists(rhubarb_exe()):
                fetch_rhubarb(self)
            self.cues = run_rhubarb(self, wav, text)
        except Exception as e:
            self.error = str(e)
        self.done = True

    def cancel(self):
        self.cancelled = True
        if self.proc and self.proc.poll() is None:
            self.proc.kill()


_job = None
_pending = {}


def _tick():
    global _job
    if _job is None:
        return None
    _redraw()
    if not _job.done:
        return 0.2
    job, _job = _job, None
    p = _pending
    rig = bpy.data.objects.get(p['rig'])
    scene = bpy.data.scenes.get(p['scene'])
    if job.error:
        _result[:] = [job.error, True]
    elif rig is not None and scene is not None:
        _result[:] = [finish(scene, rig, cue_keys(job.cues, p['fps']), p), False]
    print('[Deadlock Rigs] lip sync:', _result[0])
    _redraw()
    return None


# the last background run's message for the panel: a timer has no operator to report through
_result = ['', False]


def finish(scene, rig, keys, p):
    strip = key_rig(rig, p['name'], keys, p['start'], p['strength'])
    add_sound(scene, p['audio'], p['start'], p['name'], p['fps'], p['pack'])
    # heard in step with the mouth, frames dropped if the viewport can't keep up
    scene.sync_mode = 'AUDIO_SYNC'
    rig.update_tag()
    return f"{p['name']}: frames {int(strip.frame_start)}-{round(strip.frame_end)}"


# ---------------------------------------------------------------- operators

def settings(context):
    return context.scene.dlr_lipsync


def selected_source(context):
    """(audio path, text, name, pack, modded) of what Add Lip Sync would use, or raises with what's missing."""
    s = settings(context)
    if s.source == 'FILE':
        path = bpy.path.abspath(s.filepath)
        if not s.filepath or not os.path.isfile(path):
            raise RuntimeError('Pick an audio file')
        return path, s.text.strip(), os.path.splitext(os.path.basename(path))[0], False, False
    line = _index.get(s.line)
    if line is None:
        raise RuntimeError('Pick a voice line')
    path, modded = extract_line(_index.pak, line)
    # a mod's replacement says something else than the game's subtitle
    return path, '' if modded else line.text, line.name, True, modded


class DLR_OT_lipsync(bpy.types.Operator):
    bl_idname = 'dlr.lipsync'
    bl_label = 'Add Lip Sync'
    bl_description = ("Add the audio as a sound strip at the current frame and key the rig's mouth to it on its "
                      'Lip Sync NLA track')
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _job is None and rig_of(context) is not None

    def execute(self, context):
        global _job
        rig = rig_of(context)
        s = settings(context)
        try:
            audio, text, name, pack, modded = selected_source(context)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        fps = context.scene.render.fps / context.scene.render.fps_base
        _pending.clear()
        _pending.update(rig=rig.name, scene=context.scene.name, name=name, audio=audio, pack=pack, fps=fps,
                        start=context.scene.frame_current, strength=s.strength)
        _result[:] = ['', False]
        if s.method == 'JAW':
            self.report({'INFO'}, finish(context.scene, rig, loudness_keys(audio, fps), _pending))
            return {'FINISHED'}
        if not os.path.exists(rhubarb_exe()) and not bpy.app.online_access:
            self.report({'ERROR'}, 'Mouth Shapes downloads Rhubarb Lip Sync once: turn on Allow Online Access in '
                                   'Preferences > System, or use Jaw Only')
            return {'CANCELLED'}
        try:
            wav = to_wav(audio)
        except Exception as e:
            self.report({'ERROR'}, f'Could not read {audio}: {e}')
            return {'CANCELLED'}
        if modded:
            self.report({'INFO'}, 'This line is replaced by a mod: timing from the audio alone')
        _job = Job()
        threading.Thread(target=_job.run, args=(wav, text), daemon=True).start()
        bpy.app.timers.register(_tick, first_interval=0.2)
        return {'FINISHED'}


class DLR_OT_lipsync_cancel(bpy.types.Operator):
    bl_idname = 'dlr.lipsync_cancel'
    bl_label = 'Cancel'
    bl_description = 'Stop the lip sync that is running'

    def execute(self, context):
        if _job:
            _job.cancel()
        return {'FINISHED'}


_preview = [None]


def stop_preview():
    if _preview[0] is not None:
        _preview[0].stop()
        _preview[0] = None


class DLR_OT_lipsync_line(bpy.types.Operator):
    bl_idname = 'dlr.lipsync_line'
    bl_label = 'Voice Line'
    bl_description = 'Use this line (and play it)'
    bl_options = {'INTERNAL'}
    path: bpy.props.StringProperty()
    play: bpy.props.BoolProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        line = _index.get(self.path)
        if line is None:
            return {'CANCELLED'}
        settings(context).line = line.path
        if self.play:
            stop_preview()
            try:
                path, _modded = extract_line(_index.pak, line)
                _preview[0] = aud.Device().play(aud.Sound(path))
            except Exception as e:
                self.report({'ERROR'}, f'Could not play {line.name}: {e}')
        return {'FINISHED'}


class DLR_OT_lipsync_page(bpy.types.Operator):
    bl_idname = 'dlr.lipsync_page'
    bl_label = 'Page'
    bl_description = 'Show the next or previous lines'
    bl_options = {'INTERNAL'}
    step: bpy.props.IntProperty()

    def execute(self, context):
        s = settings(context)
        s.page = max(0, s.page + self.step)
        return {'FINISHED'}


# ---------------------------------------------------------------- panel

def _search_changed(self, context):
    self.page = 0


class DLR_PG_lipsync(bpy.types.PropertyGroup):
    source: bpy.props.EnumProperty(
        name='Source', items=[('GAME', 'Voice Line', "One of the hero's lines from the game"),
                              ('FILE', 'Audio File', 'Your own recording or any audio file')])
    search: bpy.props.StringProperty(name='Search', update=_search_changed, options={'TEXTEDIT_UPDATE'},
                                     description='Words in the line or its name (kill, ult, haze)')
    all_heroes: bpy.props.BoolProperty(name='All Heroes', update=_search_changed,
                                       description="Lines of every hero, the announcers and shopkeepers, not only "
                                                   "this rig's hero")
    line: bpy.props.StringProperty()
    page: bpy.props.IntProperty(min=0)
    filepath: bpy.props.StringProperty(name='Audio', subtype='FILE_PATH')
    text: bpy.props.StringProperty(name='Text', description='What is said (optional): gives better mouth shapes')
    method: bpy.props.EnumProperty(
        name='Method', items=[('SHAPES', 'Mouth Shapes', 'Lips, jaw and tongue from the words (Rhubarb Lip Sync)'),
                              ('JAW', 'Jaw Only', 'The jaw opens with the loudness (efforts, screams, quick pass)')])
    strength: bpy.props.FloatProperty(name='Strength', default=1.0, min=0.0, soft_max=1.5, max=2.0)


class DLR_PT_lipsync(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Hero Rig'
    bl_label = 'Lip Sync'
    bl_parent_id = 'DLRIG_PT_expressions'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return rig_of(context) is not None

    def draw(self, context):
        layout = self.layout
        s = settings(context)
        layout.row().prop(s, 'source', expand=True)
        if s.source == 'GAME':
            self.draw_lines(context, layout, s)
        else:
            col = layout.column(align=True)
            col.label(text='Audio')
            col.prop(s, 'filepath', text='')
            col.label(text='Text (optional)')
            col.prop(s, 'text', text='')
        layout.row().prop(s, 'method', expand=True)
        layout.prop(s, 'strength', slider=True)
        if _job is not None:
            uitext.label(context, layout, _job.status, icon='SORTTIME')
            row = layout.row(align=True)
            row.progress(factor=_job.progress, text=f'{_job.progress * 100:.0f}%')
            row.operator('dlr.lipsync_cancel', text='', icon='X')
        else:
            layout.operator('dlr.lipsync', icon='SPEAKER')
            if _result[0]:
                uitext.label(context, layout, _result[0], icon='ERROR' if _result[1] else 'CHECKMARK')

    def draw_lines(self, context, layout, s):
        _index.ensure(context)
        if _index.error:
            uitext.label(context, layout, _index.error, icon='ERROR')
            return
        if _index.lines is None:
            uitext.label(context, layout, 'Reading the voice lines', icon='SORTTIME')
            return
        layout.prop(s, 'search', text='', icon='VIEWZOOM')
        layout.prop(s, 'all_heroes')
        folder = None if s.all_heroes else codename(rig_of(context)['dlrig'])
        found = _index.find(s.search, folder)
        if not found:
            uitext.label(context, layout, 'No lines found', icon='INFO')
            return
        last_page = (len(found) - 1) // PAGE
        page = min(s.page, last_page)
        box = layout.box()
        for line in found[page * PAGE:(page + 1) * PAGE]:
            picked = line.path == s.line
            row = uitext.label(context, box, line.label(), icon='RADIOBUT_ON' if picked else 'RADIOBUT_OFF',
                               boxed=1, buttons=2)
            op = row.operator('dlr.lipsync_line', text='', icon='PLAY', emboss=False)
            op.path, op.play = line.path, True
            row.operator('dlr.lipsync_line', text='', icon='RESTRICT_SELECT_OFF', emboss=False).path = line.path
        row = layout.row(align=True)
        row.operator('dlr.lipsync_page', text='', icon='TRIA_LEFT').step = -1
        shown = f'{page * PAGE + 1}-{min(len(found), (page + 1) * PAGE)} of {len(found)}'
        uitext.label(context, row, shown, buttons=2)
        row.operator('dlr.lipsync_page', text='', icon='TRIA_RIGHT').step = 1 if page < last_page else 0


CLASSES = (DLR_PG_lipsync, DLR_OT_lipsync, DLR_OT_lipsync_cancel, DLR_OT_lipsync_line,
           DLR_OT_lipsync_page)

_parent = [None]


def attach_panel():
    """(Re)registers the panel under the rig panel's Expressions, which rig_ui.py registers whenever a rig is opened
    (see effects.attach_panel)."""
    if DLR_PT_lipsync.is_registered:
        bpy.utils.unregister_class(DLR_PT_lipsync)
    parent = getattr(bpy.types, DLR_PT_lipsync.bl_parent_id, None)
    _parent[0] = parent
    if parent is not None:
        bpy.utils.register_class(DLR_PT_lipsync)


def _watch_parent():
    if getattr(bpy.types, DLR_PT_lipsync.bl_parent_id, None) is not _parent[0]:
        attach_panel()
    return 1.0


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.dlr_lipsync = bpy.props.PointerProperty(type=DLR_PG_lipsync)
    attach_panel()
    bpy.app.timers.register(_watch_parent, first_interval=1.0, persistent=True)


def unregister():
    global _job
    if _job:
        _job.cancel()
        _job = None
    stop_preview()
    for fn in (_watch_parent, _tick):
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    if DLR_PT_lipsync.is_registered:
        bpy.utils.unregister_class(DLR_PT_lipsync)
    del bpy.types.Scene.dlr_lipsync
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
