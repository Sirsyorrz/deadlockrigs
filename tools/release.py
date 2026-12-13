"""Packages the Blender add-on.

python tools/release.py addon [patch|minor|major|X.Y.Z]
                                dist/deadlock_rigs-<version>-<platform>.zip, one per platform (scipy wheels differ);
                                bumps the version in addon/blender_manifest.toml first if given one;
                                dist/release/ holds what to upload to the GitHub release (see repo())

Needs Blender ($BLENDER or found like pipeline.py does)."""
import os
import re
import shutil
import subprocess
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import pipeline  # noqa: E402

DIST = os.path.join(ROOT, 'dist')
# what the build runs; the rest of tools/ is for developing and checking rigs
ADDON_TOOLS = ['__init__.py', 'pipeline.py', 'hero.py', 'vmdl_extract.py', 'gamerig.py', 'fe_extract.py', 'dump.py',
               'keys.py', 'facegeo.py', 'handkeys.py', 'facebones.py', 'facerig.py', 'mechparts.py', 'morphs.py', 'bonekeys.py', 'build.py', 'bodygroups.py', 'collar.py',
               'tongue_mesh.py', 'rig.py', 'rig_ui.py', 'expressions.py', 'hands.py', 'mirror.py', 'anims.py', 'mapbuild.py',
               'map_rebatch.py', 'map_import.py', 'map_lighting.py', 'map_environment.py', 'map_blend.py', 'map_fog.py',
               'map_probes.py', 'map_reflections.py', 'map_anim.py', 'map_particles.py', 'map_textures.py', 'map_parallax.py',
               'map_npcs.py', 'map_ziplines.py', 'clip_effects.py', 'rig_effects.py', 's2v_compat.py', 'mods.py',
               'facefit.py']
SCIPY = 'scipy>=1.16,<1.17'
# Blender 5.1/5.2 run Python 3.13, 5.3+ runs 3.14; Blender installs only the wheel matching its own Python
PYTHON_VERSIONS = ['3.13', '3.14']
WHEEL_PLATFORMS = {
    'linux-x64': ['manylinux_2_17_x86_64', 'manylinux2014_x86_64'],
    'windows-x64': ['win_amd64'],
    'macos-arm64': ['macosx_14_0_arm64'],
    'macos-x64': ['macosx_10_14_x86_64'],
}


# Blender's extension repository: users add this once (or drag a README link in) and get updates in Blender.
# Asset names carry no version so the latest/download links in the README keep working across releases.
REPO_URL = 'https://github.com/Sirsyorrz/deadlockrigs/releases/latest/download/'

MANIFEST = os.path.join(ROOT, 'addon', 'blender_manifest.toml')
VERSION_LINE = re.compile(r'^version = "([^"]+)"', re.M)


def version():
    text = open(MANIFEST, encoding='utf-8').read()
    return VERSION_LINE.search(text).group(1)


def bump(how):
    old = version()
    if re.fullmatch(r'\d+\.\d+\.\d+', how):
        new = how
    elif how in ('major', 'minor', 'patch'):
        major, minor, patch = map(int, old.split('.'))
        new = {'major': f'{major + 1}.0.0', 'minor': f'{major}.{minor + 1}.0',
               'patch': f'{major}.{minor}.{patch + 1}'}[how]
    else:
        sys.exit(f'bad version bump {how!r}: use patch, minor, major or X.Y.Z')
    text = open(MANIFEST, encoding='utf-8').read()
    open(MANIFEST, 'w', encoding='utf-8').write(VERSION_LINE.sub(f'version = "{new}"', text, count=1))
    print(f'version {old} -> {new}')


def download_wheels(dest):
    os.makedirs(dest, exist_ok=True)
    pip = [sys.executable, '-m', 'pip']
    if subprocess.run(pip + ['--version'], capture_output=True).returncode != 0:
        pip = ['uvx', 'pip']
    names = []
    for py in PYTHON_VERSIONS:
        tag = 'cp' + py.replace('.', '')
        for plats in WHEEL_PLATFORMS.values():
            before = set(os.listdir(dest))
            cmd = pip + ['download', SCIPY, '--only-binary=:all:', '--python-version', py, '--no-deps', '-q',
                         '-d', dest]
            for p in plats:
                cmd += ['--platform', p]
            subprocess.run(cmd, check=True)
            new = sorted(set(os.listdir(dest)) - before) or [
                f for f in os.listdir(dest) if tag in f and any(p in f for p in plats)]
            names += new
    return sorted(set(names))


def addon():
    stage = os.path.join(ROOT, 'build', 'addon')
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, 'tools'))
    for f in os.listdir(os.path.join(ROOT, 'addon')):
        if f.endswith('.py'):
            shutil.copy(os.path.join(ROOT, 'addon', f), stage)
    for f in ADDON_TOOLS:
        shutil.copy(os.path.join(TOOLS, f), os.path.join(stage, 'tools'))
    shutil.copytree(os.path.join(TOOLS, 'deadlock_bridge'), os.path.join(stage, 'tools', 'deadlock_bridge'),
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # the game render engine's camera/pose bridge, loaded into the -insecure session (addon/gamelaunch.py)
    bridge = os.path.join(ROOT, 'native', 'dlr_bridge', 'build', 'dlr_bridge.dll')
    if not os.path.exists(bridge):
        sys.exit('native/dlr_bridge/build/dlr_bridge.dll missing: run native/dlr_bridge/build.sh')
    os.makedirs(os.path.join(stage, 'native'))
    shutil.copy(bridge, os.path.join(stage, 'native'))
    shutil.copy(os.path.join(ROOT, 'native', 'dlr_bridge', 'LICENSE-dolly.txt'), os.path.join(stage, 'native'))
    # the replay parser (addon/replay.py): both builds in every zip, they are small and Blender splits only wheels
    for platform, exe in (('linux-x64', 'dlr_demo'), ('windows-x64', 'dlr_demo.exe')):
        tool = os.path.join(ROOT, 'native', 'dlr_demo', 'build', platform, exe)
        if not os.path.exists(tool):
            sys.exit(f'{os.path.relpath(tool, ROOT)} missing: run native/dlr_demo/build.sh')
        shutil.copy(tool, os.path.join(stage, 'native'))
    shutil.copy(os.path.join(ROOT, 'native', 'dlr_demo', 'LICENSE-boon.txt'), os.path.join(stage, 'native'))
    shutil.copy(os.path.join(ROOT, 'heroes.json'), stage)
    shutil.copy(os.path.join(ROOT, 'LICENSE'), stage)
    shutil.copytree(os.path.join(ROOT, 'rigdata'), os.path.join(stage, 'rigdata'))
    shutil.copytree(os.path.join(ROOT, 'faces'), os.path.join(stage, 'faces'))
    wheels = download_wheels(os.path.join(stage, 'wheels'))
    manifest = open(MANIFEST, encoding='utf-8').read()
    # top-level keys have to come before the first [table]
    top = ('platforms = [' + ', '.join(f'"{p}"' for p in WHEEL_PLATFORMS) + ']\n'
           'wheels = [\n' + ''.join(f'  "./wheels/{w}",\n' for w in wheels) + ']\n\n')
    i = manifest.index('\n[') + 1
    manifest = manifest[:i] + top + manifest[i:]
    manifest += '\n[build]\npaths_exclude_pattern = ["__pycache__/", "*.pyc"]\n'
    open(os.path.join(stage, 'blender_manifest.toml'), 'w', encoding='utf-8').write(manifest)
    os.makedirs(DIST, exist_ok=True)
    blender = pipeline.find_blender()
    subprocess.run([blender, '--factory-startup', '--command', 'extension', 'build', '--source-dir', stage,
                    '--output-dir', DIST, '--split-platforms'], check=True)
    for f in sorted(os.listdir(DIST)):
        if f.endswith('.zip') and version() in f:
            print('wrote', os.path.join(DIST, f))
    repo(blender)


def repo(blender):
    """dist/release/: the unversioned zips plus index.json. archive_url stays relative (./name.zip), which Blender
    resolves against REPO_URL, so a drop link only matches when it is exactly REPO_URL + the zip name."""
    out = os.path.join(DIST, 'release')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    v = re.escape(version())
    for f in os.listdir(DIST):
        m = re.fullmatch(rf'deadlock_rigs-{v}-(\w+)\.zip', f)
        if m:
            shutil.copy(os.path.join(DIST, f), os.path.join(out, f'deadlock_rigs-{m[1]}.zip'))
    subprocess.run([blender, '--factory-startup', '--command', 'extension', 'server-generate', '--repo-dir', out],
                   check=True)
    print('upload everything in', out, f'(gh release create v{version()} {out}/*)')


if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else ''
    if target == 'addon':
        if len(sys.argv) > 2:
            bump(sys.argv[2])
        addon()
    else:
        sys.exit(__doc__)
