"""Builds Deadlock hero rigs from the game files. Runs on Windows, Linux and macOS; the Blender add-on calls it too.

python tools/pipeline.py <hero|all> [steps...] [options]

steps (default: extract data base rig):
  extract       model, textures and the decompiled vmdl from the game (Source2Viewer)
  data          cloth/physics data and the face keys
  base          the model in Blender with face keys (build/<hero>.blend)
  rig           the rig (<out>/<hero>_rig.blend)
  anims         the game clips as an action library next to the rig (<hero>_anims.blend), for the rig's Game
                Animations panel and the tests; saves the grips and twist weights it samples to rigdata/
  test          checks the rig (needs anims for most checks); writes <work>/<hero>/test.log
  export_anims  the game clips as one glb (<out>/<hero>_animations.glb) and as the rig's action library (anims)
  clean         deletes the hero's build files
  dev           extract data base anims rig test

Found automatically unless given: Blender (--blender, $BLENDER), Deadlock's pak01_dir.vpk (--pak, $PAK) and
Source2Viewer-CLI (--s2v, $S2V; downloaded once otherwise).
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import urllib.request
import zipfile

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
if __package__:
    from . import hero as hero_mod, mods, s2v_compat
else:
    sys.path.insert(0, TOOLS)
    import hero as hero_mod
    import mods
    import s2v_compat

# 21.1 is the first release that decompiles the vmdl's cloth chains and capsules (before it, a pinned master build)
S2V_VERSION = '21.1'
S2V_COMMIT = '942df5b37ebbde6153f6c488880b91d4bed003e6'
S2V_TAG = 's2v-' + S2V_VERSION
# the release's asset names; it has no Intel macOS build, which builds from source instead
S2V_ASSETS = {'linux-x64': 'linux-x64', 'linux-arm64': 'linux-arm64', 'win-x64': 'windows-x64',
              'win-arm64': 'windows-arm64', 'osx-arm64': 'macos-arm64'}
# GitHub's digests of the 21.1 assets: checks downloads and zips the user saved by hand
S2V_SHA256 = {'linux-x64': '6c76b646485977480b9f25bcf5026c30856f70e5d138a1eb127b52d768156843',
              'linux-arm64': 'ec201982d304b8b00c0c7a1ff5167f63cb503ea1e27b80163f1514f95834f023',
              'windows-x64': 'cd01665e4d31d70c1081546a697eb5654f30718000fef1a2bb0654ae044d659e',
              'windows-arm64': 'd8e76238cd8b2bfe0c598bf69192532b38afc3d0f37a1bc396a03edeaac7cdab',
              'macos-arm64': 'fdd1c7ae632af3b948560b38979e2e350fc18c328720ffe6efee38c6baf0ae06'}
DOWNLOAD_TIMEOUT = 30
S2V_URL = os.environ.get('S2V_URL', 'https://github.com/ValveResourceFormat/ValveResourceFormat/releases/download/'
                         f'{S2V_VERSION}/cli-{{asset}}.zip')
S2V_REPO = 'https://github.com/ValveResourceFormat/ValveResourceFormat'
# Source2Viewer-CLI (.NET) aborts at startup without libicu, which some distros (NixOS) don't ship where it looks.
# Invariant mode needs no ICU and writes byte-identical exports. Set here so every caller's subprocess inherits it.
if sys.platform.startswith('linux'):
    os.environ.setdefault('DOTNET_SYSTEM_GLOBALIZATION_INVARIANT', '1')

DEFAULT_STEPS = ['extract', 'data', 'base', 'rig']
DEV_STEPS = ['extract', 'data', 'base', 'anims', 'rig', 'test']
ALL_STEPS = DEV_STEPS + ['export_anims', 'clean']
# Source2Viewer's share of export_anims (haze: 6 s of 36), the rest is anims.py
ANIM_GLB_SHARE = 0.15
RAW_GLB_FLAGS = ('--gltf_export_format', 'glb', '--gltf_export_materials', '--gltf_textures_adapt',
                 '--gltf_export_extras')
# Blender output worth showing; the rest goes to the build log
SHOW = re.compile(r'^(meshes|baked light|reflections:|fog:|materials:|shape keys|wrote|mesh without|collar|IK |skipping|WARNING|twist|mirror|clips|'
                  r'(morph|bone|hand-made) keys|dumped|tails|PASS|FAIL)|Error|Traceback')


class BuildError(Exception):
    pass


def log(msg):
    print(msg, flush=True)


def glb_json(path):
    with open(path, 'rb') as f:
        head = f.read(20)
        return json.loads(f.read(struct.unpack_from('<I', head, 12)[0]))


def exe(name):
    return name + '.exe' if os.name == 'nt' else name


def runtime_id():
    machine = platform.machine().lower()
    arch = 'arm64' if machine in ('arm64', 'aarch64') else 'x64'
    osname = {'Windows': 'win', 'Darwin': 'osx'}.get(platform.system(), 'linux')
    return f'{osname}-{arch}'


def user_data_dir():
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/AppData/Local')
    elif platform.system() == 'Darwin':
        base = os.path.expanduser('~/Library/Application Support')
    else:
        base = os.environ.get('XDG_DATA_HOME') or os.path.expanduser('~/.local/share')
    return os.path.join(base, 'deadlockrigs')


# ---------------------------------------------------------------- finding things

def steam_roots():
    roots = []
    if os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as k:
                roots.append(winreg.QueryValueEx(k, 'SteamPath')[0])
        except OSError:
            pass
        roots += [r'C:\Program Files (x86)\Steam', r'C:\Program Files\Steam']
    elif platform.system() == 'Darwin':
        roots.append(os.path.expanduser('~/Library/Application Support/Steam'))
    else:
        roots += [os.path.expanduser(p) for p in ('~/.local/share/Steam', '~/.steam/steam', '~/.steam/root',
                                                  '~/.var/app/com.valvesoftware.Steam/.local/share/Steam',
                                                  '~/snap/steam/common/.local/share/Steam')]
    return [r for r in roots if os.path.isdir(r)]


def steam_libraries():
    libs = []
    for root in steam_roots():
        libs.append(root)
        vdf = os.path.join(root, 'steamapps', 'libraryfolders.vdf')
        if os.path.exists(vdf):
            text = open(vdf, encoding='utf-8', errors='replace').read()
            libs += [p.replace('\\\\', '\\') for p in re.findall(r'"path"\s+"([^"]+)"', text)]
    seen, out = set(), []
    for lib in libs:
        key = os.path.normcase(os.path.realpath(lib))
        if key not in seen and os.path.isdir(lib):
            seen.add(key)
            out.append(lib)
    return out


def find_pak(given=None):
    if given:
        if os.path.isdir(given):
            given = os.path.join(given, 'game', 'citadel', 'pak01_dir.vpk')
        if not os.path.exists(given):
            raise BuildError(f'no pak01_dir.vpk at {given}')
        return given
    for lib in steam_libraries():
        pak = os.path.join(lib, 'steamapps', 'common', 'Deadlock', 'game', 'citadel', 'pak01_dir.vpk')
        if os.path.exists(pak):
            return pak
    raise BuildError('Deadlock not found in any Steam library; give its folder with --pak')


def find_blender(given=None):
    cands = [given, os.environ.get('BLENDER'), shutil.which('blender')]
    for lib in steam_libraries():
        cands.append(os.path.join(lib, 'steamapps', 'common', 'Blender', exe('blender')))
    if os.name == 'nt':
        cands += sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender*\blender.exe'), reverse=True)
    elif platform.system() == 'Darwin':
        cands.append('/Applications/Blender.app/Contents/MacOS/Blender')
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise BuildError('Blender not found; give it with --blender')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def saved_s2v_zip(asset, cache):
    """The release zip saved by hand (browser download when the add-on can't reach GitHub), or None."""
    want = S2V_SHA256.get(asset)
    if not want:
        return None
    found = []
    for folder in (cache, os.path.expanduser('~/Downloads')):
        # browsers name repeat downloads 'cli-windows-x64 (1).zip'
        found += glob.glob(os.path.join(glob.escape(folder), f'cli-{asset}*.zip'))
    for path in sorted(found, key=os.path.getmtime, reverse=True):
        if os.path.getsize(path) > 0 and sha256(path) == want:
            return path
        log(f'{path} is not the Source2Viewer-CLI {S2V_VERSION} release zip, skipped')
    return None


def find_s2v(given=None, cache=None, fetch=True, progress=None):
    """Source2Viewer-CLI's path; fetch=False gives None instead of downloading it. progress(0..1) follows the
    download."""
    given = given or os.environ.get('S2V')
    if given:
        if not os.path.isfile(given):
            raise BuildError(f'no Source2Viewer-CLI at {given}')
        return given
    local = os.path.join(ROOT, 's2v', 'bin', exe('Source2Viewer-CLI'))
    if os.path.isfile(local):
        return local
    cache = cache or os.path.join(user_data_dir(), 's2v')
    target = os.path.join(cache, S2V_TAG)
    cli = os.path.join(target, exe('Source2Viewer-CLI'))
    if os.path.isfile(cli):
        return cli
    if not fetch:
        return None
    asset = S2V_ASSETS.get(runtime_id(), runtime_id())
    url = S2V_URL.format(rid=runtime_id(), asset=asset)
    os.makedirs(target, exist_ok=True)
    saved = saved_s2v_zip(asset, cache)
    if saved:
        log(f'using Source2Viewer-CLI from {saved}')
        with zipfile.ZipFile(saved) as z:
            z.extractall(target)
    else:
        log(f'downloading Source2Viewer-CLI ({runtime_id()}) from {url}')
        zpath = target + '.zip'
        try:
            download(url, zpath, progress)
            want = S2V_SHA256.get(asset)
            if want and not os.environ.get('S2V_URL') and sha256(zpath) != want:
                raise OSError('the downloaded zip is damaged or was changed on the way (antivirus, proxy)')
        except OSError as e:
            log(f'download failed: {e}')
            if os.path.exists(zpath):
                os.remove(zpath)
            if shutil.which('dotnet') and shutil.which('git'):
                try:
                    return build_s2v(target)
                except (OSError, subprocess.CalledProcessError) as be:
                    log(f'source build failed: {be}')
            log(f'Download {url} in a browser and save it to Downloads or {cache}, then build again')
            raise BuildError(f'Could not download Source2Viewer-CLI from GitHub. Open {url} in a browser (it saves '
                             'to Downloads), then build again') from e
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
        os.remove(zpath)
    if not os.path.isfile(cli):
        raise BuildError(f'{url} has no {exe("Source2Viewer-CLI")}')
    os.chmod(cli, os.stat(cli).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cli


def download(url, path, progress=None):
    """Fails after DOWNLOAD_TIMEOUT seconds without a connection or data, instead of hanging (blocked networks)."""
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as r, open(path, 'wb') as f:
            total = int(r.headers.get('Content-Length') or 0)
            got = 0
            for chunk in iter(lambda: r.read(1 << 16), b''):
                f.write(chunk)
                got += len(chunk)
                if progress and total:
                    progress(got / total)
            if total and got < total:
                raise OSError(f'connection closed after {got} of {total} bytes')
        return
    except OSError as e:
        first = e
    # Python's own TLS can fail where the OS stack works (missing certs, proxies, antivirus interception);
    # Windows 10+ ships curl.exe on Schannel
    curl = shutil.which('curl')
    if not curl:
        raise first
    log(f'urllib download failed ({first}), retrying with curl')
    r = subprocess.run([curl, '-fsSL', '--retry', '2', '--connect-timeout', str(DOWNLOAD_TIMEOUT), '--speed-limit',
                        '1000', '--speed-time', str(DOWNLOAD_TIMEOUT), '-o', path, url], capture_output=True, text=True)
    if r.returncode != 0:
        curl_error = ' '.join(r.stderr.split()) or r.returncode
        raise OSError(f'{first}; curl: {curl_error}')


def build_s2v(target):
    """From source at the pinned commit (needs the .NET SDK)."""
    src = os.path.join(os.path.dirname(target), 'src')
    log(f'building Source2Viewer-CLI {S2V_VERSION} from source')
    if not os.path.isdir(os.path.join(src, '.git')):
        subprocess.run(['git', 'clone', '-q', '--filter=blob:none', S2V_REPO, src], check=True)
    subprocess.run(['git', '-C', src, 'fetch', '-q', 'origin', S2V_COMMIT], check=True)
    subprocess.run(['git', '-C', src, 'checkout', '-q', '--detach', S2V_COMMIT], check=True)
    subprocess.run(['dotnet', 'publish', os.path.join(src, 'CLI', 'CLI.csproj'), '-c', 'Release', '--self-contained',
                    '-r', runtime_id(), '-p:RunAnalyzersDuringBuild=false', '-o', target],
                   check=True, stdout=subprocess.DEVNULL)
    return os.path.join(target, exe('Source2Viewer-CLI'))


# ---------------------------------------------------------------- running things

class Builder:
    def __init__(self, args):
        self.args = args
        self.keep = args.keep
        self._blender = args.blender
        self._s2v = args.s2v
        self._pak = args.pak
        self.python = args.python or sys.executable
        self.hero_mods = getattr(args, 'mods', False)
        self.from_mods = []
        if args.work:
            os.environ['DLRIG_WORK'] = os.path.abspath(args.work)
        if args.out:
            os.environ['DLRIG_OUT'] = os.path.abspath(args.out)
        if args.exports:
            os.environ['DLRIG_EXPORTS'] = '1'
        self.span = self.step_span = (0.0, 1.0)
        self.frac = 0.0
        self.shown_progress = None

    def begin_step(self, i, n, name, lo=None, hi=None):
        """Logs the step for the add-on; its PROGRESS lines from here on cover lo..hi of the whole build."""
        log(f'STEP {i + 1}/{n} {name}')
        self.span = self.step_span = (i / n if lo is None else lo, (i + 1) / n if hi is None else hi)
        self.progress(0.0)

    def part(self, name, lo, hi):
        """Names a part of the current step for the add-on; PROGRESS lines from here on cover lo..hi of the step."""
        log(f'PART {name}')
        a, b = self.step_span
        self.span = (a + (b - a) * lo, a + (b - a) * hi)
        self.progress(0.0)

    def progress(self, frac):
        self.frac = frac
        lo, hi = self.span
        text = f'PROGRESS {lo + (hi - lo) * min(max(frac, 0.0), 1.0):.3f}'
        # tools that count lines would flood the add-on's console otherwise
        if text != self.shown_progress:
            self.shown_progress = text
            log(text)

    @property
    def blender(self):
        if not self._blender or not os.path.isfile(self._blender):
            self._blender = find_blender(self._blender)
        return self._blender

    @property
    def s2v(self):
        if not self._s2v or not os.path.isfile(self._s2v):
            self._s2v = find_s2v(self._s2v, self.args.s2v_cache, progress=self.download_progress)
            self.progress(self.frac)
        return self._s2v

    def download_progress(self, frac):
        # the whole bar for the download while the add-on says "Downloading"
        text = f'PROGRESS {min(max(frac, 0.0), 1.0):.2f}'
        if text != self.shown_progress:
            self.shown_progress = text
            log(text)

    @property
    def pak(self):
        if not self._pak or not os.path.isfile(self._pak):
            self._pak = find_pak(self._pak)
        return self._pak

    def run(self, cmd, h, show=True, stdout_file=None, env=None, count=None):
        """Runs a tool; its output goes to <work>/<hero>/build.log, the lines worth seeing to the console.
        The tool's own 'PROGRESS <0..1>' lines move the step's progress; count=(text, total, upto) moves it to
        upto by the share of an expected total of lines with that text, for tools that don't report progress."""
        seen = 0
        os.makedirs(h.dir, exist_ok=True)
        with open(os.path.join(h.dir, 'build.log'), 'a', encoding='utf-8') as logf:
            logf.write('$ ' + ' '.join(cmd) + '\n')
            logf.flush()
            # Windows' default encoding would trip over the game's text files
            env = dict(os.environ, PYTHONUTF8='1', **(env or {}))
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                 errors='replace', cwd=ROOT, env=env,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            out = open(stdout_file, 'w', encoding='utf-8') if stdout_file else None
            tail = []
            for line in p.stdout:
                logf.write(line)
                if out:
                    out.write(line)
                tail = (tail + [line.rstrip()])[-20:]
                if line.startswith('PROGRESS '):
                    self.progress(float(line.split()[1]))
                    continue
                if line.startswith('PART '):
                    log(line.rstrip())
                    continue
                if count and count[0] in line:
                    seen += 1
                    self.progress(count[2] * min(seen / count[1], 0.99))
                if show and SHOW.search(line):
                    log('  ' + line.rstrip())
            if out:
                out.close()
            if p.wait() != 0:
                raise BuildError(f'{os.path.basename(cmd[0])} failed (exit {p.returncode}); last output:\n' +
                                 '\n'.join(tail) + f'\nfull log: {os.path.join(h.dir, "build.log")}')

    def blender_env(self, h):
        """An empty user folder for the build's Blender: one sharing the user's would sync extensions on start and,
        with factory settings, uninstall the add-on's wheels (scipy) from under the running Blender."""
        d = os.path.join(os.path.dirname(h.dir), '.blender')
        os.makedirs(d, exist_ok=True)
        for k in [k for k in os.environ if k.startswith('BLENDER_USER_')]:
            del os.environ[k]
        return {'BLENDER_USER_RESOURCES': d}

    def blender_script(self, h, script, blend=None, show=True):
        cmd = [self.blender, '-b', '--factory-startup']
        if blend:
            cmd.append(blend)
        cmd += ['--python-exit-code', '1', '-P', os.path.join(TOOLS, script), '--', h.slug]
        self.run(cmd, h, show, env=self.blender_env(h))

    def python_script(self, h, script, *args):
        self.run([self.python, os.path.join(TOOLS, script), *args], h)

    def s2v_files(self, h, files, out_dir, *flags, stdout_file=None, game=False):
        """Source2Viewer on game files (paths with _c). From mods: the files are taken as the game loads them
        (first mounted vpk that has them) into a vpk of their own, opened with the game's gameinfo.gi, so what they
        load (materials, textures, meshes) comes through the same search paths as in game, mods first. Opening
        pak01_dir.vpk itself would read all of that from pak01, which Source2Viewer searches before anything else.
        game: the game's own files, mods or not."""
        if self.from_mods and not game:
            src = h.path('modsrc')
            vpk = os.path.join(src, hashlib.sha1('\n'.join(sorted(files)).encode()).hexdigest()[:12] + '_dir.vpk')
            if not os.path.exists(vpk):
                os.makedirs(src, exist_ok=True)
                found = {}
                for f in files:
                    data, _vpk = mods.find(self.pak, f)
                    if data is not None:
                        found[f] = data
                mods.write(vpk, found)
            # in a subfolder, where Source2Viewer doesn't find it by itself next to the vpk
            gameinfo = mods.write_gameinfo(self.pak, os.path.join(src, 'game', 'gameinfo.gi'))
            cmd = [self.s2v, '-i', vpk, '--game', gameinfo]
        else:
            cmd = [self.s2v, '-i', self.pak]
        cmd += ['-f', ','.join(files)]
        if out_dir:
            cmd += ['-o', out_dir]
        self.run(cmd + list(flags), h, show=False, stdout_file=stdout_file)

    def s2v_export(self, h, out_dir, *flags, stdout_file=None):
        self.s2v_files(h, [h.model + '_c'], out_dir, *flags, stdout_file=stdout_file)

    # ------------------------------------------------------------ steps

    def extract(self, h):
        if not os.path.exists(h.raw_glb):
            self.s2v_export(h, h.path('raw'), *RAW_GLB_FLAGS)
        if not os.path.exists(h.vmdl):
            self.s2v_export(h, h.path('dec'), '-d')
            if not self.keep:
                for dirpath, _dirs, files in os.walk(h.path('dec')):
                    for f in files:
                        if not f.endswith('.vmdl'):
                            os.remove(os.path.join(dirpath, f))
        for f in (h.raw_glb, h.vmdl):
            if not os.path.exists(f):
                raise BuildError(f'Source2Viewer wrote no {f}')
        s2v_compat.strip_materials(h.raw_glb)
        vmat = h.cfg.get('material')
        if vmat and not os.path.exists(h.path('raw', vmat)):
            self.s2v_files(h, [vmat + '_c'], h.path('raw'), '-d')
        for _key, cfg, glb in h.extra_models:
            if not os.path.exists(glb):
                self.s2v_files(h, [cfg['model'] + '_c'], h.path('raw'), *RAW_GLB_FLAGS)
            if os.path.exists(glb):
                s2v_compat.strip_materials(glb)
        self.motion_textures(h)

    def motion_textures(self, h):
        """The jitter masks and second translucency textures of the hero's moving materials (map_anim.py), which
        the glTF export leaves out, as raw/<game path>.png."""
        paths = set()
        for glb in [h.raw_glb] + [glb for _k, _c, glb in h.extra_models]:
            for mat in glb_json(glb).get('materials', []):
                vmat = (mat.get('extras') or {}).get('vmat') or {}
                ints, textures = vmat.get('IntParams') or {}, vmat.get('TextureParams') or {}
                if ints.get('F_JITTER_VERTICES'):
                    paths.add(textures.get('g_tJitterMask'))
                if ints.get('F_ADVANCED_TRANSLUCENCY'):
                    paths.add(textures.get('g_tAltTranslucency'))
        paths.discard(None)
        missing = sorted(p for p in paths if not os.path.exists(h.path('raw', os.path.splitext(p)[0] + '.png')))
        if missing:
            self.s2v_files(h, [p + '_c' for p in missing], h.path('raw'), '-d', '-q')

    def data(self, h):
        os.makedirs(h.data, exist_ok=True)
        gamedata, gamerig = os.path.join(h.data, 'gamedata.json'), os.path.join(h.data, 'gamerig.json')
        self.python_script(h, 'vmdl_extract.py', h.vmdl, gamedata)
        self.python_script(h, 'gamerig.py', gamedata, h.raw_glb, gamerig)
        phys = os.path.join(h.data, 'phys.txt')
        self.s2v_export(h, None, '-b', 'PHYS', stdout_file=phys)
        self.python_script(h, 'fe_extract.py', phys, os.path.join(h.data, 'cloth.json'))
        os.remove(phys)
        if h.face:
            builder = h.face.get('builder', 'keys.py')
            if builder == 'keys.py':
                self.blender_script(h, 'dump.py')
                self.python_script(h, 'keys.py', os.path.join(h.data, 'head.npz'), os.path.join(h.data, 'keys.npz'))
            elif builder == 'handkeys.py':
                self.blender_script(h, 'dump.py')
                self.python_script(h, 'handkeys.py', h.slug)
            else:
                self.blender_script(h, builder)

    def base(self, h):
        if os.path.exists(h.base_blend):
            os.remove(h.base_blend)
        self.blender_script(h, 'build.py')
        if not os.path.exists(h.base_blend):
            raise BuildError('build.py wrote no ' + h.base_blend)

    def rig(self, h):
        os.makedirs(h.out, exist_ok=True)
        if os.path.exists(h.rig_blend):
            if self.args.backup:
                old = h.rig_blend[:-len('.blend')] + '.old.blend'
                os.replace(h.rig_blend, old)
                log(f'  previous rig kept as {os.path.basename(old)}')
            else:
                os.remove(h.rig_blend)
        self.blender_script(h, 'rig.py', h.base_blend)
        if not os.path.exists(h.rig_blend):
            raise BuildError('rig.py wrote no ' + h.rig_blend)
        with open(h.rig_stamp_file, 'w', encoding='utf-8') as f:
            json.dump(h.rig_stamp(mods.fingerprint(self.pak, self.from_mods)), f)
        if not self.keep:
            for f in glob.glob(os.path.join(h.out, '*.blend1')):
                os.remove(f)

    def anim_glb(self, h):
        flags = ['--gltf_export_format', 'glb', '--gltf_export_animations', '--gltf_compose_additive']
        if not os.path.exists(h.anim_glb):
            self.s2v_export(h, h.path('anim'), *flags)
        if not os.path.exists(h.anim_glb):
            raise BuildError('Source2Viewer wrote no ' + h.anim_glb)
        for key, glb in h.extra_clips:
            if not os.path.exists(glb):
                model = next(cfg['model'] for k, cfg, _g in h.extra_models if k == key)
                self.s2v_files(h, [model + '_c'], h.path('anim'), *flags)
            if not os.path.exists(glb):
                raise BuildError('Source2Viewer wrote no ' + glb)

    def anims(self, h):
        if not os.path.exists(h.anim_glb):
            self.part('anim_glb', 0.0, ANIM_GLB_SHARE)
            self.anim_glb(h)
        self.part('anims', ANIM_GLB_SHARE, 1.0)
        os.makedirs(h.out, exist_ok=True)
        if os.path.exists(h.anims_blend):
            os.remove(h.anims_blend)
        self.blender_script(h, 'anims.py')
        if not os.path.exists(h.anims_blend):
            raise BuildError('anims.py wrote no ' + h.anims_blend)
        log('  wrote ' + h.anims_blend)
        if not self.keep:
            shutil.rmtree(h.path('anim'), ignore_errors=True)

    def test(self, h):
        test_log = os.path.join(h.dir, 'test.log')
        cmd = [self.blender, '-b', '--factory-startup', h.rig_blend, '--python-exit-code', '1',
               '-P', os.path.join(TOOLS, 'test_rig.py')]
        before = os.path.getsize(os.path.join(h.dir, 'build.log')) if os.path.exists(os.path.join(h.dir, 'build.log')) else 0
        self.run(cmd, h, env=self.blender_env(h))
        with open(os.path.join(h.dir, 'build.log'), encoding='utf-8') as f:
            f.seek(before)
            lines = [ln for ln in f.read().splitlines() if ln.startswith(('PASS', 'FAIL', 'clips'))]
        open(test_log, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

    def export_anims(self, h):
        self.part('anim_glb', 0.0, ANIM_GLB_SHARE)
        self.anim_glb(h)
        os.makedirs(h.out, exist_ok=True)
        dest = os.path.join(h.out, f'{h.slug}_animations.glb')
        shutil.copyfile(h.anim_glb, dest)
        log('  wrote ' + dest)
        self.anims(h)

    def clean(self, h):
        shutil.rmtree(h.dir, ignore_errors=True)

    def face_fits(self, h):
        """Whether the face data still fits a model a mod swaps (facefit.py): a mod that only changes the body
        keeps the game's head, just renumbered."""
        if not os.path.exists(h.raw_glb):
            self.s2v_export(h, h.path('raw'), *RAW_GLB_FLAGS)
        check = h.path('facefit')
        shutil.rmtree(check, ignore_errors=True)
        # materials for their names only; the textures that come with them are thrown away
        self.s2v_files(h, [h.model + '_c'], check, '--gltf_export_format', 'glb', '--gltf_export_materials',
                       game=True)
        out = os.path.join(check, 'fit.json')
        try:
            self.python_script(h, 'facefit.py', h.slug, os.path.join(check, h.model[:-len('.vmdl')] + '.glb'),
                               h.raw_glb, out)
            fit = json.load(open(out, encoding='utf-8'))
        except (BuildError, OSError, ValueError) as e:
            fit = {'fits': False, 'why': str(e).split('\n')[0]}
        shutil.rmtree(check, ignore_errors=True)
        log('  the face fits the mod' if fit['fits'] else '  the face does not fit the mod: ' + fit['why'])
        return fit['fits']

    def check_source(self, h):
        """Drops files kept from a build with other mods (or none), which the steps would otherwise reuse."""
        shutil.rmtree(h.path('modsrc'), ignore_errors=True)
        source = mods.fingerprint(self.pak, self.from_mods)
        path = h.path('source.json')
        try:
            before = json.load(open(path, encoding='utf-8'))
        except (OSError, ValueError):
            before = []
        if before != source:
            for d in ('raw', 'dec', 'anim', 'data', 'build'):
                shutil.rmtree(h.path(d), ignore_errors=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(source, f)
        for vpk in self.from_mods:
            log('  with mod ' + os.path.relpath(vpk, os.path.dirname(os.path.dirname(self.pak))))

    def build(self, slug, steps):
        h = hero_mod.Hero(slug)
        os.makedirs(h.dir, exist_ok=True)
        open(os.path.join(h.dir, 'build.log'), 'w').close()
        log(f'== {h.name} ({h.model}): {" ".join(steps)}')
        self.from_mods = mods.touching(self.pak, h.models) if self.hero_mods else []
        self.check_source(h)
        os.environ['DLRIG_MESH_REPLACED'] = '0'
        replaced = bool(self.from_mods) and mods.replaces_mesh(self.pak, h.model + '_c')
        os.environ['DLRIG_FROM_MODS'] = '1' if self.from_mods else '0'
        if replaced:
            log('  the mod swaps the model')
            face = bool(h.face) and self.face_fits(h)
            os.environ['DLRIG_MESH_REPLACED'] = 'face' if face else '1'
            if h.face and not face:
                log('  built without face keys')
            h = hero_mod.Hero(slug)
        for i, step in enumerate(steps):
            self.begin_step(i, len(steps), step)
            getattr(self, step)(h)
        log(f'DONE {slug} ' + (h.rig_blend if os.path.exists(h.rig_blend) else h.out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hero', help="hero slug from heroes.json, or 'all'")
    ap.add_argument('steps', nargs='*', help='steps to run (default: extract data base rig)')
    ap.add_argument('--blender')
    ap.add_argument('--s2v')
    ap.add_argument('--s2v-cache', help='where a downloaded Source2Viewer-CLI is kept')
    ap.add_argument('--pak', help="Deadlock's folder or its game/citadel/pak01_dir.vpk")
    ap.add_argument('--python', help='Python with numpy and scipy for the face keys (default: this one)')
    ap.add_argument('--work', help='build files (default: heroes/)')
    ap.add_argument('--out', help='finished files go in <out>/<hero>/ (default: heroes/<hero>/out/)')
    ap.add_argument('--exports', action='store_true', help='also write the model as .glb and .fbx')
    ap.add_argument('--keep', action='store_true', help='keep intermediate files')
    ap.add_argument('--mods', action='store_true',
                    help="build from the hero as the game shows it with the mods in Deadlock's addons folders")
    ap.add_argument('--backup', action='store_true', help='rename an existing rig to <hero>_rig.old.blend')
    ap.add_argument('--list', action='store_true', help='print the heroes as json and exit')
    args = ap.parse_args(argv)
    if args.list:
        print(json.dumps([{'slug': h['slug'], 'name': h['name']} for h in hero_mod.heroes()]))
        return 0
    steps = args.steps or DEFAULT_STEPS
    if steps == ['dev']:
        steps = DEV_STEPS
    bad = [s for s in steps if s not in ALL_STEPS]
    if bad:
        ap.error(f'unknown step {bad[0]}; steps: {" ".join(ALL_STEPS)}')
    slugs = [h['slug'] for h in hero_mod.heroes()] if args.hero == 'all' else [args.hero]
    b = Builder(args)
    failed = []
    for slug in slugs:
        try:
            b.build(slug, steps)
        except (BuildError, subprocess.CalledProcessError, OSError) as e:
            log(f'ERROR {slug}: {e}')
            failed.append(slug)
    if failed:
        log('failed: ' + ' '.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
