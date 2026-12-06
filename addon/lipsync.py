# SPDX-License-Identifier: GPL-3.0-or-later
"""Lip Sync: a hero's voice line or their side of a conversation from the game, any audio file, or text alone,
keyed onto the rig's mouth on a 'Lip Sync' NLA track with the audio as sound strips. Mouth shapes come from Rhubarb
Lip Sync (MIT, downloaded on first use) given the line's subtitle text; Jaw Only follows the loudness instead."""
import concurrent.futures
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
import uuid
import zipfile

import aud
import bpy

from . import lipsync_cues as cues_mod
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
TAG = 'dlr_lipsync'
VO = 'sounds/vo/'
TRANSCRIPTS = 'resource/localization/citadel_generated_vo/citadel_generated_vo_english.txt'
# list rows filled at most; more only after a narrower search
MAX_ROWS = 2000
# seconds between the lines of a conversation
GAP = 0.35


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


def hero_title(folder):
    """A voice folder (the hero's codename) as the hero's name."""
    heroes = [h for h in _addon().heroes() if h.get('codename') == folder]
    plain = [h for h in heroes if not h.get('form') and not h.get('npc')]
    return (plain or heroes)[0]['name'] if heroes else folder.replace('_', ' ').title()


def short(text, size=40):
    """text cut at a word to about `size` characters, for messages."""
    if len(text) > size:
        text = text[:size].rsplit(' ', 1)[0] or text[:size]
    return text.rstrip(',.;:!? ')


def display(text):
    # the panel check reads any "..." as Blender's cut mark
    return re.sub(r'\s*(\.\.\.|\u2026)\s*', ' ', text).strip()


# ---------------------------------------------------------------- the game's voice lines and conversations

# deadlockforge.net's voice types (deadlock-forge voice_hints.py), first match wins
KINDS = [
    ('pings', 'Pings', r'_ping_'),
    ('select', 'Hero Select', r'_(un)?select(_|$)|_start_match(_|$)'),
    ('conversations', 'Conversations', r'_match_start_.+_convo'),
    ('abilities', 'Abilities', r'_(use|upgrade|desperation)_power[1-4]'),
    ('kills', 'Kills', r'_melee_kill(_|$)|_killstreak|_end_streak(_|$)|_kill_'),
    ('items', 'Items', r'_use_(?!power)'),
    ('ally', 'Ally', r'_ally_'),
    ('enemy', 'Enemy', r'_enemy_|_as_enemy'),
    ('game state', 'Game State', r'_(win|lose)(_|$)|_match_start(_|$)|_last_one_standing(_|$)|_outnumbered(_|$)'
                                 r'|_leave_base(_|$)|_leaving_area(_|$)'),
    ('reactions', 'Reactions', r'_(angry|happy|concerned|sad|close_call|near_miss|outnumbered|desperate|congrats|'
                               r'interrupt|parry|hunt|be_careful|see_money|see_enemy|ap_reminder|t[1-4]_shop_reminder|'
                               r'pick_up_|boost_past_on_zipline|tower_got_denied|last_one_standing|low_health)'),
]
_KIND_RES = [(k, re.compile(rx)) for k, _t, rx in KINDS]


def kind_of(name):
    return next((k for k, rx in _KIND_RES if rx.search(name)), 'misc')


class Line:
    __slots__ = ('path', 'name', 'folder', 'text', 'search', 'kind', 'convo')

    def __init__(self, path, text):
        self.path = path
        self.name = os.path.basename(path)[:-len('.vsnd_c')]
        self.folder = path[len(VO):].split('/')[0]
        self.text = text
        self.search = (text + ' ' + self.name).lower()
        self.kind = kind_of(self.name)
        self.convo = None

    @property
    def key(self):
        return self.path

    def label(self, partners=False):
        text = display(self.text) or self.name
        if partners and self.convo is not None:
            others = [hero_title(f) for f in self.convo.folders if f != self.folder]
            if others:
                text = f"To {', '.join(others)}: {text}"
        return text


class Convo:
    """A match-start conversation, <speaker>_match_start_<heroes>_convoNN_<part>, one file per line in the speaking
    hero's folder. Each line is listed on its own; this only ties them together to show the rest."""
    __slots__ = ('key', 'parts', 'folders')

    def __init__(self, key, parts, folders):
        self.key = key
        self.parts = parts
        self.folders = folders


def read_transcripts(pak):
    path = os.path.join(os.path.dirname(pak), *TRANSCRIPTS.split('/'))
    try:
        text = open(path, encoding='utf-8-sig', errors='replace').read()
    except OSError:
        return {}
    return {k: re.sub(r'<[^>]*>', '', v).strip()
            for k, v in re.findall(r'^\s*"([^"]+)"\s+"(.*)"\s*$', text, re.M)}


def build_index(pak):
    """Every voice line in the game, and the conversations whose every part is there. The subtitle keys are sound
    event names, the file's name plus a suffix (haze_ally_astro_bounce_pad_01_hero_3d is
    sounds/vo/haze/haze_ally_astro_bounce_pad_01.vsnd_c)."""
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
    lines = sorted((Line(p, text.get(n, '')) for n, p in files.items()), key=lambda ln: (not ln.text, ln.path))
    folders = {ln.folder for ln in lines}
    groups = {}
    for ln in lines:
        rest = ln.name[len(ln.folder) + 1:] if ln.name.startswith(ln.folder + '_') else ln.name
        m = re.fullmatch(r'(match_start_(.*)_convo\d+)_(\d+)', rest)
        if m:
            groups.setdefault((m.group(1), m.group(2)), {}).setdefault(int(m.group(3)), ln)
    convos = []
    for (key, heroes), parts in sorted(groups.items()):
        # the heroes come from the name: some conversations lost the other hero's lines (never recorded)
        convo = Convo(key, [parts[i] for i in sorted(parts)], hero_folders(heroes, folders))
        for ln in convo.parts:
            ln.convo = convo
        convos.append(convo)
    return lines, convos


def hero_folders(names, folders):
    """'haze_astro' as ['haze', 'astro']; codenames can have underscores, so the longest known one wins."""
    out, rest = [], names
    while rest:
        hit = max((f for f in folders if rest == f or rest.startswith(f + '_')), key=len, default=None)
        if hit is None:
            hit = rest.split('_')[0]
        out.append(hit)
        rest = rest[len(hit) + 1:]
    return out


class Index:
    def __init__(self):
        self.pak = None
        self.lines = None
        self.convos = None
        self.by_key = {}
        self._hero = {}
        self.error = ''
        self.loading = False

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
                lines, convos = build_index(pak)
                self.by_key = {ln.path: ln for ln in lines}
                self.pak, self.lines, self.convos = pak, lines, convos
            except Exception as e:
                self.error = f'Could not read the voice lines: {e}'
            self.loading = False
        threading.Thread(target=work, daemon=True).start()

    def hero_lines(self, folder):
        if folder not in self._hero:
            self._hero[folder] = [ln for ln in self.lines if ln.folder == folder]
        return self._hero[folder]

    def kind_counts(self, folder):
        key = ('kinds', folder)
        if key not in self._hero:
            counts = {}
            for ln in self.lines if folder is None else self.hero_lines(folder):
                counts[ln.kind] = counts.get(ln.kind, 0) + 1
            self._hero[key] = counts
        return self._hero[key]

    def find(self, query, folder, kind='ALL'):
        words = query.lower().split()
        items = self.lines if folder is None else self.hero_lines(folder)
        return [x for x in items if (kind == 'ALL' or x.kind == kind) and all(w in x.search for w in words)]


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


def dictionary_path():
    return os.path.join(os.path.dirname(rhubarb_exe()), 'res', 'sphinx', 'cmudict-en-us.dict')


_dictionary = {}


def dictionary():
    if not _dictionary:
        _dictionary.update(cues_mod.load_dictionary(dictionary_path()))
    return _dictionary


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


def run_rhubarb(job, wav, text, slot):
    """Rhubarb's mouth cues for one WAV; its progress goes in job.shares[slot]."""
    args = [rhubarb_exe(), '-f', 'json', '--extendedShapes', 'GHX', '--machineReadable']
    if text:
        dialog = wav[:-4] + '.txt'
        with open(dialog, 'w', encoding='utf-8') as f:
            f.write(text)
        args += ['-d', dialog]
    out = wav[:-4] + '.json'
    args += ['-o', out, wav]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                            encoding='utf-8', errors='replace',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    job.procs.append(proc)
    errors = []
    for line in proc.stderr:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get('type') == 'progress':
            job.shares[slot] = msg.get('value', 0.0)
            job.progress = sum(job.shares) / len(job.shares)
        elif msg.get('type') == 'failure':
            errors.append(msg.get('reason', ''))
    proc.wait()
    if job.cancelled:
        raise RuntimeError('Cancelled')
    if proc.returncode != 0 or not os.path.exists(out):
        raise RuntimeError('Rhubarb failed' + (f': {errors[0]}' if errors else f' (exit {proc.returncode})'))
    with open(out, encoding='utf-8') as f:
        return [(c['start'], c['end'], c['value']) for c in json.load(f)['mouthCues']]


# ---------------------------------------------------------------- audio

def work_path(name, ext):
    d = os.path.join(_addon().user_dir('lipsync'), 'work')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + ext)


def to_wav(src, name):
    """16 kHz mono 16-bit WAV (what Rhubarb reads) of any file Blender's audio library can open."""
    out = work_path(name, '.wav')
    aud.Sound(src).rechannel(1).resample(cues_mod.RATE, False).write(
        out, cues_mod.RATE, aud.CHANNELS_MONO, aud.FORMAT_S16, aud.CONTAINER_WAV, aud.CODEC_PCM)
    return out


def samples(src):
    return aud.Sound(src).rechannel(1).resample(cues_mod.RATE, False).data()[:, 0]


def seconds(src):
    sound = aud.Sound(src)
    return sound.length / sound.specs[0]


# ---------------------------------------------------------------- strips

def channelbag(action, slot):
    layer = action.layers[0] if action.layers else action.layers.new('Layer')
    strip = layer.strips[0] if layer.strips else layer.strips.new(type='KEYFRAME')
    return strip.channelbag(slot, ensure=True)


def lip_tracks(rig):
    ad = rig.animation_data
    return [t for t in ad.nla_tracks if t.name.startswith(TRACK)] if ad else []


def sound_strips(scene, tag):
    se = scene.sequence_editor
    return [s for s in se.strips_all if s.get(TAG) == tag] if se and tag else []


def strip_end(s):
    return s.right_handle if hasattr(s, 'right_handle') else s.frame_final_end


def set_strip_end(s, frame):
    if hasattr(s, 'right_handle'):
        s.right_handle = int(frame)
    else:
        s.frame_final_end = int(frame)


def strip_start(s):
    return s.left_handle if hasattr(s, 'left_handle') else s.frame_final_start


def remove_strip(scene, track, strip):
    act, tag = strip.action, strip.action.get(TAG) if strip.action else None
    track.strips.remove(strip)
    if act is not None and act.users == 0:
        bpy.data.actions.remove(act)
    for s in sound_strips(scene, tag):
        scene.sequence_editor.strips.remove(s)


def clear_lipsync(scene, rig, first=None, last=None):
    """Removes the rig's lip sync and its sound: all of it, or what overlaps first..last (a line that starts before
    first is cut there, with its sound)."""
    for track in lip_tracks(rig):
        for strip in list(track.strips):
            if first is not None and (strip.frame_end <= first or strip.frame_start >= last):
                continue
            if first is not None and strip.frame_start < first:
                cut = first - strip.frame_start
                strip.action_frame_end = strip.action_frame_start + cut / strip.scale
                tag = strip.action.get(TAG) if strip.action else None
                for s in sound_strips(scene, tag):
                    set_strip_end(s, first)
                continue
            remove_strip(scene, track, strip)
        if not track.strips:
            rig.animation_data.nla_tracks.remove(track)


def key_rig(rig, name, keys, start, strength, tag):
    """The keys as an action on the rig's Lip Sync NLA track from frame `start`. It only holds the face sliders it
    animates, so it plays over the body animation and can be moved or muted as a whole."""
    act = bpy.data.actions.new(f'Lip Sync {name}')
    act[TAG] = tag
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
    ad = rig.animation_data or rig.animation_data_create()
    track = next(iter(lip_tracks(rig)), None)
    if track is None:
        track = ad.nla_tracks.new()
        track.name = TRACK
    strip = track.strips.new(act.name, int(start), act)
    strip.action_slot = slot
    strip.blend_type = 'REPLACE'
    # without this the first strip of a track holds its first mouth shape over every frame before it
    strip.extrapolation = 'NOTHING'
    return strip


def show_in_sequencer(scene):
    """Blender 5's Video Sequencer shows the workspace's Sequencer Scene, not the active one, and it starts empty:
    point the empty ones at this scene so the sound strips can be seen."""
    for ws in bpy.data.workspaces:
        if getattr(ws, 'sequencer_scene', scene) is None:
            ws.sequencer_scene = scene


def add_sound(scene, path, start, name, fps, pack, tag):
    """A sound strip on the first channel free over the line; packed when the file is our own extracted copy."""
    se = scene.sequence_editor or scene.sequence_editor_create()
    end = start + seconds(path) * fps + 1
    channel = 1
    while any(s.channel == channel and not (strip_end(s) <= start or strip_start(s) >= end) for s in se.strips_all):
        channel += 1
    strip = se.strips.new_sound(name, path, channel, int(start))
    strip[TAG] = tag
    show_in_sequencer(scene)
    if pack and not strip.sound.packed_file:
        strip.sound.pack()
    return strip


# ---------------------------------------------------------------- what gets said

class Part:
    """One stretch of speech: its audio (None for text only), what is said, the rig that says it (None: audio only)
    and where it starts, in seconds from the first part."""

    def __init__(self, name, audio, text, rig, offset=0.0, pack=False, modded=False):
        self.name, self.audio, self.text, self.rig = name, audio, text, rig
        self.offset, self.pack, self.modded = offset, pack, modded
        self.cues = None
        self.length = seconds(audio) if audio else 0.0


def gather(context):
    """The Parts Add Lip Sync would use, or raises with what's missing."""
    s = settings(context)
    rig = rig_of(context)
    if s.source == 'FILE':
        path = bpy.path.abspath(s.filepath)
        if not s.filepath or not os.path.isfile(path):
            raise RuntimeError('Pick an audio file')
        return [Part(os.path.splitext(os.path.basename(path))[0], path, s.text.strip(), rig)]
    if s.source == 'TEXT':
        if not s.text.strip():
            raise RuntimeError('Type what is said')
        return [Part(display(s.text)[:40] or 'text', None, s.text.strip(), rig)]
    picked = _index.by_key.get(s.line)
    if picked is None:
        raise RuntimeError('Pick a voice line')
    path, modded = extract_line(_index.pak, picked)
    # a mod's replacement says something else than the game's subtitle
    return [Part(picked.name, path, '' if modded else picked.text, rig, pack=True, modded=modded)]


def part_keys(part, fps, method, extras):
    level = cues_mod.levels(samples(part.audio), fps) if part.audio else None
    if method == 'JAW' and level is not None:
        keys = cues_mod.jaw_keys(level)
    else:
        keys = cues_mod.mouth_keys(part.cues, fps, level)
    if extras:
        accents = []
        if part.audio is None:
            accents = part.accents
        length = part.length or part.cues[-1][1]
        keys.update(cues_mod.extra_keys(length, fps, part.name, level if part.audio else None, accents))
    return keys


def apply(scene, parts, p):
    """Keys and sound strips for every part from frame p['start'], after clearing what the new lines replace."""
    fps, start = p['fps'], p['start']
    total = max(pt.offset + (pt.length or (pt.cues[-1][1] if pt.cues else 0)) for pt in parts)
    rigs = {pt.rig.name: pt.rig for pt in parts if pt.rig is not None}
    for rig in rigs.values():
        if p['mode'] == 'INSERT':
            clear_lipsync(scene, rig, start, start + total * fps + 1)
        else:
            clear_lipsync(scene, rig)
    tag = uuid.uuid4().hex[:12]
    last = start
    for pt in parts:
        at = start + round(pt.offset * fps)
        if pt.rig is not None:
            strip = key_rig(pt.rig, pt.name, part_keys(pt, fps, p['method'], p['extras']), at, p['strength'], tag)
            last = max(last, strip.frame_end)
            pt.rig.update_tag()
        if pt.audio:
            last = max(last, strip_end(add_sound(scene, pt.audio, at, pt.name, fps, pt.pack, tag)))
    # heard in step with the mouth, frames dropped if the viewport can't keep up
    scene.sync_mode = 'AUDIO_SYNC'
    msg = f"{p.get('title') or parts[0].name}: frames {int(start)}-{round(last)}"
    return msg


# ---------------------------------------------------------------- the job

class Job:
    def __init__(self, todo):
        self.todo = todo
        self.status = 'Starting'
        self.progress = 0.0
        self.error = ''
        self.done = False
        self.cancelled = False
        self.procs = []
        self.shares = []

    def run(self):
        try:
            if not os.path.exists(rhubarb_exe()):
                fetch_rhubarb(self)
            self.status, self.progress = 'Finding the mouth shapes', 0.0
            n = len(self.todo)
            # a conversation's lines side by side: each Rhubarb is mostly one thread
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, n or 1)) as pool:
                self.shares = [0.0] * n
                runs = [pool.submit(run_rhubarb, self, wav, part.text, i) for i, (part, wav) in enumerate(self.todo)]
                for (part, _wav), run in zip(self.todo, runs):
                    part.cues = run.result()
        except Exception as e:
            self.error = str(e)
        self.done = True

    def cancel(self):
        self.cancelled = True
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()


_job = None
_pending = {}
# the last background run's message for the panel: a timer has no operator to report through
_result = ['', False]


def _tick():
    global _job
    if _job is None:
        return None
    _redraw()
    if not _job.done:
        return 0.2
    job, _job = _job, None
    p = _pending
    scene = bpy.data.scenes.get(p['scene'])
    if job.error:
        _result[:] = [job.error, True]
    elif scene is not None:
        try:
            _result[:] = [apply(scene, p['parts'], p), False]
        except Exception as e:
            _result[:] = [f'Could not key the lip sync: {e}', True]
    print('[Deadlock Rigs] lip sync:', _result[0])
    _redraw()
    return None


# ---------------------------------------------------------------- operators

def settings(context):
    return context.scene.dlr_lipsync


class DLR_OT_lipsync(bpy.types.Operator):
    bl_idname = 'dlr.lipsync'
    bl_label = 'Add Lip Sync'
    bl_options = {'REGISTER', 'UNDO'}
    mode: bpy.props.EnumProperty(items=[
        ('REPLACE', 'Add Lip Sync', 'Replace the lip sync of the rigs that speak with this, from the first frame'),
        ('INSERT', 'Insert at Current Frame', 'Add this at the current frame; lines it overlaps are cut or removed')])

    @classmethod
    def description(cls, context, props):
        return {'REPLACE': 'Replace the lip sync (and its sound) of the rigs that speak with this one, from the '
                           "scene's first frame",
                'INSERT': 'Add this at the current frame, keeping the other lip sync: a line it overlaps is cut '
                          'where this one starts, lines inside it are removed'}[props.mode]

    @classmethod
    def poll(cls, context):
        return _job is None and rig_of(context) is not None

    def execute(self, context):
        global _job
        s = settings(context)
        try:
            parts = gather(context)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        sc = context.scene
        fps = sc.render.fps / sc.render.fps_base
        picked = _index.by_key.get(s.line) if s.source == 'GAME' else None
        _pending.clear()
        _pending.update(scene=sc.name, parts=parts, fps=fps, mode=self.mode, method=s.method, extras=s.extras,
                        start=sc.frame_start if self.mode == 'REPLACE' else sc.frame_current, strength=s.strength,
                        title=short(picked.label()) if picked else '')
        _result[:] = ['', False]
        if s.source == 'TEXT':
            if not os.path.exists(dictionary_path()):
                return self.start_job(context, [])
            self.text_cues(parts)
            if not any(shape != 'X' for pt in parts for _s, _e, shape in pt.cues):
                self.report({'ERROR'}, 'No words to say in the text')
                return {'CANCELLED'}
            _result[:] = [apply(sc, parts, _pending), False]
            return {'FINISHED'}
        if s.method == 'JAW':
            _result[:] = [apply(sc, parts, _pending), False]
            return {'FINISHED'}
        try:
            todo = [(pt, to_wav(pt.audio, pt.name)) for pt in parts]
        except Exception as e:
            self.report({'ERROR'}, f'Could not read the audio: {e}')
            return {'CANCELLED'}
        if any(pt.modded for pt in parts):
            self.report({'INFO'}, 'A line is replaced by a mod: its timing comes from the audio alone')
        return self.start_job(context, todo)

    @staticmethod
    def text_cues(parts):
        for pt in parts:
            pt.cues, pt.accents = cues_mod.text_cues(pt.text, dictionary(), settings(bpy.context).speed)

    def start_job(self, context, todo):
        global _job
        if not os.path.exists(rhubarb_exe()) and not bpy.app.online_access:
            self.report({'ERROR'}, 'Lip sync downloads Rhubarb Lip Sync once: turn on Allow Online Access in '
                                   'Preferences > System, or use Jaw Only')
            return {'CANCELLED'}
        _job = Job(todo)
        threading.Thread(target=_job.run, daemon=True).start()
        bpy.app.timers.register(_tick_text if not todo else _tick, first_interval=0.2)
        return {'FINISHED'}


def _tick_text():
    """Text Only waits for the first Rhubarb download (for its pronouncing dictionary), then keys like _tick."""
    global _job
    if _job is None:
        return None
    _redraw()
    if not _job.done:
        return 0.2
    job, _job = _job, None
    p = _pending
    scene = bpy.data.scenes.get(p['scene'])
    if job.error:
        _result[:] = [job.error, True]
    elif scene is not None:
        DLR_OT_lipsync.text_cues(p['parts'])
        _result[:] = [apply(scene, p['parts'], p), False]
    _redraw()
    return None


class DLR_OT_lipsync_cancel(bpy.types.Operator):
    bl_idname = 'dlr.lipsync_cancel'
    bl_label = 'Cancel'
    bl_description = 'Stop the lip sync that is running'

    def execute(self, context):
        if _job:
            _job.cancel()
        return {'FINISHED'}


_preview = [None]


def is_playing(key=None):
    handle = _preview[0]
    return handle is not None and handle.status == aud.STATUS_PLAYING and (key is None or _preview[1:] == [key])


def stop_preview():
    if _preview[0] is not None:
        _preview[0].stop()
        _preview[0] = None


class DLR_OT_lipsync_play(bpy.types.Operator):
    bl_idname = 'dlr.lipsync_play'
    bl_label = 'Play'
    bl_description = 'Pick this and listen to it (press again to stop)'
    bl_options = {'INTERNAL'}
    key: bpy.props.StringProperty()

    def execute(self, context):
        picked = _index.by_key.get(self.key)
        if picked is None:
            return {'CANCELLED'}
        select(context, self.key)
        playing = is_playing(self.key)
        stop_preview()
        if playing:
            return {'FINISHED'}
        try:
            _preview[0] = aud.Device().play(aud.Sound(extract_line(_index.pak, picked)[0]))
            _preview[1:] = [self.key]
        except Exception as e:
            self.report({'ERROR'}, f'Could not play it: {e}')
        return {'FINISHED'}


# ---------------------------------------------------------------- the list

class DLR_PG_lipsync_item(bpy.types.PropertyGroup):
    key: bpy.props.StringProperty()


def select(context, key):
    settings(context).line = key
    wm = context.window_manager
    i = next((n for n, it in enumerate(wm.dlr_lipsync_items) if it.key == key), -1)
    if wm.dlr_lipsync_index != i:
        wm['dlr_lipsync_index'] = i


def _index_changed(wm, context):
    if 0 <= wm.dlr_lipsync_index < len(wm.dlr_lipsync_items):
        select(context, wm.dlr_lipsync_items[wm.dlr_lipsync_index].key)


_filled = [None, 0]


def refill(context, force=False):
    """Puts the lines the search and type find into the list, when the search, type, source or hero changed."""
    s = settings(context)
    rig = rig_of(context)
    if s.source != 'GAME' or _index.lines is None or rig is None:
        return
    folder = None if s.all_heroes else codename(rig['dlrig'])
    kind = s.kind or 'ALL'
    key = (s.source, s.search, kind, folder, id(_index.lines))
    if key == _filled[0] and not force:
        return
    found = _index.find(s.search, folder, kind)
    wm = context.window_manager
    items = wm.dlr_lipsync_items
    items.clear()
    for x in found[:MAX_ROWS]:
        items.add().key = x.path
    _filled[:] = [key, len(found)]
    picked = s.line
    wm['dlr_lipsync_index'] = next((n for n, it in enumerate(items) if it.key == picked), -1)


def _search_changed(self, context):
    refill(context)


def _watch():
    """Fills the list once the voice lines are read and when the active rig changes hero."""
    ctx = bpy.context
    if getattr(ctx, 'scene', None) is not None and hasattr(ctx.scene, 'dlr_lipsync') and _index.lines is not None:
        before = _filled[0]
        refill(ctx)
        if _filled[0] != before:
            _redraw()
    if _preview[0] is not None and not is_playing():
        # the play button turns back from pause when the line ends
        _preview[0] = None
        _redraw()
    return 0.5


class DLR_UL_lipsync(bpy.types.UIList):
    # list padding, scroll bar and the play button
    CHROME = 60

    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        picked = _index.by_key.get(item.key)
        room = uitext.room(context) - self.CHROME * context.preferences.system.ui_scale
        row = layout.row(align=True)
        text = picked.label(partners=True) if picked else item.key
        uitext.single_line(context, row, text, room)
        playing = is_playing(item.key)
        row.operator('dlr.lipsync_play', text='', icon='PAUSE' if playing else 'PLAY', emboss=False).key = item.key

    def draw_filter(self, context, layout):
        pass


# ---------------------------------------------------------------- panel

_kind_cache = []


def _kind_items(self, context):
    """Types with how many lines each has for the rig's hero (or everyone); Blender needs the list kept alive."""
    folder = None
    rig = rig_of(context) if context else None
    if rig is not None and not self.all_heroes:
        folder = codename(rig['dlrig'])
    counts = _index.kind_counts(folder) if _index.lines is not None else {}
    items = [('ALL', 'All Types', 'Every line', 0)]
    for n, (k, title, _rx) in enumerate(KINDS + [('misc', 'Other', '')], 1):
        if not counts or counts.get(k):
            label = f'{title} ({counts[k]})' if counts else title
            items.append((k, label, '', n))
    _kind_cache[:] = items
    return items


class DLR_PG_lipsync(bpy.types.PropertyGroup):
    source: bpy.props.EnumProperty(
        name='Source', update=_search_changed,
        items=[('GAME', 'Voice Line', "One of the hero's lines from the game"),
               ('FILE', 'Audio File', 'Your own recording or any audio file'),
               ('TEXT', 'Text Only', 'Mouth shapes from typed text, no audio')])
    search: bpy.props.StringProperty(name='Search', update=_search_changed, options={'TEXTEDIT_UPDATE'},
                                     description='Words in the line or its name (kill, ult, haze)')
    all_heroes: bpy.props.BoolProperty(name='All Heroes', update=_search_changed,
                                       description="Lines of every hero, the announcers and shopkeepers, not only "
                                                   "this rig's hero")
    kind: bpy.props.EnumProperty(name='Type', items=_kind_items, update=_search_changed,
                                 description="Show one type of line (deadlockforge.net's voice types)")
    line: bpy.props.StringProperty()
    filepath: bpy.props.StringProperty(name='Audio', subtype='FILE_PATH')
    text: bpy.props.StringProperty(name='Text', description='What is said: for audio files it gives better mouth '
                                                            'shapes')
    speed: bpy.props.FloatProperty(name='Speed', default=1.0, min=0.3, max=3.0,
                                   description='How fast the text is spoken')
    method: bpy.props.EnumProperty(
        name='Method', items=[('SHAPES', 'Mouth Shapes', 'Lips, jaw and tongue from the words (Rhubarb Lip Sync); '
                                                         'louder syllables open wider'),
                              ('JAW', 'Jaw Only', 'The jaw opens with the loudness (efforts, screams, quick pass)')])
    strength: bpy.props.FloatProperty(name='Strength', default=1.0, min=0.0, soft_max=1.5, max=2.0)
    extras: bpy.props.BoolProperty(name='Blinks and Brows', default=True,
                                   description='Blink every few seconds and lift the brows on stressed words')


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
            if not self.draw_list(context, layout, s):
                return
        elif s.source == 'FILE':
            col = layout.column(align=True)
            col.label(text='Audio')
            col.prop(s, 'filepath', text='')
            col.label(text='Text (optional)')
            col.prop(s, 'text', text='')
        else:
            col = layout.column(align=True)
            col.label(text='Text')
            col.prop(s, 'text', text='')
            layout.prop(s, 'speed', slider=True)
        if s.source != 'TEXT':
            layout.row().prop(s, 'method', expand=True)
        layout.prop(s, 'strength', slider=True)
        layout.prop(s, 'extras')
        if _job is not None:
            uitext.label(context, layout, _job.status, icon='SORTTIME')
            row = layout.row(align=True)
            row.progress(factor=_job.progress, text=f'{_job.progress * 100:.0f}%')
            row.operator('dlr.lipsync_cancel', text='', icon='X')
            return
        col = layout.column(align=True)
        col.operator('dlr.lipsync', text='Add Lip Sync', icon='SPEAKER').mode = 'REPLACE'
        col.operator('dlr.lipsync', text='Insert at Current Frame', icon='NLA_PUSHDOWN').mode = 'INSERT'
        if _result[0]:
            uitext.label(context, layout, _result[0], icon='ERROR' if _result[1] else 'CHECKMARK')

    def draw_list(self, context, layout, s):
        _index.ensure(context)
        if _index.error:
            uitext.label(context, layout, _index.error, icon='ERROR')
            return False
        if _index.lines is None:
            uitext.label(context, layout, 'Reading the voice lines', icon='SORTTIME')
            return False
        layout.prop(s, 'search', text='', icon='VIEWZOOM')
        layout.prop(s, 'kind', text='')
        layout.prop(s, 'all_heroes')
        wm = context.window_manager
        if not wm.dlr_lipsync_items:
            uitext.label(context, layout, 'No lines found', icon='INFO')
            return True
        layout.template_list('DLR_UL_lipsync', '', wm, 'dlr_lipsync_items', wm, 'dlr_lipsync_index', rows=6)
        if _filled[1] > MAX_ROWS:
            uitext.label(context, layout, f'The first {MAX_ROWS} of {_filled[1]}: search to find the rest',
                         icon='INFO')
        picked = _index.by_key.get(s.line)
        if picked is not None and picked.convo is not None:
            # the whole conversation, so the replies can be found and added on the other heroes' rigs
            box = layout.box()
            for line in picked.convo.parts:
                uitext.label(context, box, f'{hero_title(line.folder)}: {line.label()}', boxed=1,
                             icon='RIGHTARROW' if line is picked else 'BLANK1')
            if len(picked.convo.parts) < 2:
                uitext.label(context, layout, "The game has no recording of the other hero's lines", icon='INFO')
        elif picked is not None and picked.text:
            uitext.label(context, layout.box(), display(picked.text), boxed=1)
        return True


CLASSES = (DLR_PG_lipsync_item, DLR_PG_lipsync, DLR_OT_lipsync, DLR_OT_lipsync_cancel, DLR_OT_lipsync_play,
           DLR_UL_lipsync)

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
    # the list is a view of the search, not part of the file
    bpy.types.WindowManager.dlr_lipsync_items = bpy.props.CollectionProperty(type=DLR_PG_lipsync_item)
    bpy.types.WindowManager.dlr_lipsync_index = bpy.props.IntProperty(default=-1, update=_index_changed)
    attach_panel()
    bpy.app.timers.register(_watch_parent, first_interval=1.0, persistent=True)
    bpy.app.timers.register(_watch, first_interval=1.0, persistent=True)


def unregister():
    global _job
    if _job:
        _job.cancel()
        _job = None
    stop_preview()
    for fn in (_watch_parent, _watch, _tick, _tick_text):
        if bpy.app.timers.is_registered(fn):
            bpy.app.timers.unregister(fn)
    if DLR_PT_lipsync.is_registered:
        bpy.utils.unregister_class(DLR_PT_lipsync)
    del bpy.types.Scene.dlr_lipsync
    del bpy.types.WindowManager.dlr_lipsync_items
    del bpy.types.WindowManager.dlr_lipsync_index
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
