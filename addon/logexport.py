"""Export Logs (add-on preferences): every log a bug report needs in one zip users can send."""
import glob
import os
import platform
import sys
import tempfile
import time
import zipfile

import bpy
from bpy_extras.io_utils import ExportHelper

from . import gamelaunch, gamerender

CRASH_DAYS = 14


def _game_dir():
    from . import tools_module
    game = gamerender.game_dir()
    if game and os.path.isdir(game):
        return game
    try:
        return os.path.dirname(os.path.dirname(tools_module('pipeline').find_pak()))
    except Exception:
        return None


def _addon_version():
    try:
        import tomllib
        with open(os.path.join(os.path.dirname(__file__), 'blender_manifest.toml'), 'rb') as f:
            return tomllib.load(f)['version']
    except (OSError, ValueError, KeyError):
        return 'unknown'


def log_files(context):
    """(name in the zip, path on disk) of every log that exists."""
    from . import work_dir
    files = [('game/game.log', gamelaunch.log_path())]
    game = _game_dir()
    if game:
        files += [('game/console.log', os.path.join(game, 'citadel', 'console.log')),
                  ('game/dlr_bridge.log', os.path.join(os.path.dirname(gamelaunch.bridge_path(game)),
                                                       'dlr_bridge.log')),
                  # Mod managers and Hyperline edit its search paths too: the bridge's line can lose to theirs.
                  ('game/gameinfo.gi', os.path.join(game, 'citadel', 'gameinfo.gi'))]
    # A session's untouched copy, and copies kept aside when another tool rewrote the file mid-session.
    # The game's saved cvars: a session that didn't restore them leaves its camera and HUD settings in normal games.
    root = gamelaunch.steam_root()
    if root:
        for path in sorted(glob.glob(os.path.join(root, 'userdata', '*', gamelaunch.APPID, 'local', 'cfg',
                                                  'machine_convars.vcfg'))):
            user = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path)))))
            files.append((f'game/cfg/{user}/machine_convars.vcfg', path))
            video = os.path.join(os.path.dirname(path), 'video.txt')
            files.append((f'game/cfg/{user}/video.txt', video))
    for path in sorted(glob.glob(os.path.join(gamelaunch.state_dir(), 'gameinfo.gi.orig*'))):
        files.append(('game/session/' + os.path.basename(path), path))
    work = work_dir(context)
    for path in glob.glob(os.path.join(work, '*', '*.log')) + glob.glob(os.path.join(work, 'maps', '*', '*.log')):
        files.append(('builds/' + os.path.relpath(path, work).replace(os.sep, '/'), path))
    since = time.time() - CRASH_DAYS * 86400
    for path in glob.glob(os.path.join(tempfile.gettempdir(), '*.crash.txt')):
        if os.path.getmtime(path) > since:
            files.append(('blender_crash/' + os.path.basename(path), path))
    return [(name, path) for name, path in files if os.path.isfile(path)], game


def _info(context, game, files, missing):
    from . import _job, output_dir, work_dir
    p = context.preferences.addons[__package__].preferences
    lines = [f'exported: {time.strftime("%Y-%m-%d %H:%M:%S")}',
             f'add-on: {_addon_version()} ({__package__})',
             f'blender: {bpy.app.version_string}',
             f'os: {platform.platform()}',
             f'python: {sys.version.split()[0]}',
             f'game folder: {game or "not found"}',
             f'deadlock folder setting: {p.deadlock_dir or "(empty, Steam)"}',
             f'output folder: {output_dir(context)}',
             f'build files: {work_dir(context)}',
             f'keep build files: {p.keep_build_files}',
             f'include mods (maps): {p.map_mods}',
             f'last build: {f"{_job.slug} {_job.kind}, {_job.status}" if _job else "none this session"}']
    # A log the last session didn't rewrite is from an older one: the dates tell them apart.
    lines += ['', 'file dates:'] + [f'  {name}: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path)))}'
                                    for name, path in files]
    if missing:
        lines += ['', 'not readable:'] + [f'  {m}' for m in missing]
    return '\n'.join(lines) + '\n'


class DLR_OT_export_logs(bpy.types.Operator, ExportHelper):
    bl_idname = 'dlr.export_logs'
    bl_label = 'Export Logs'
    bl_description = ('Zip the Deadlock Rigs logs (game connection, bridge, game console, rig and map builds, '
                      'Blender crashes and system info) to send with a bug report')

    filename_ext = '.zip'
    filter_glob: bpy.props.StringProperty(default='*.zip', options={'HIDDEN'})

    def invoke(self, context, event):
        from . import default_output
        folder = os.path.join(os.path.expanduser('~'), 'Desktop')
        if not os.path.isdir(folder):
            folder = default_output()
        self.filepath = os.path.join(folder, f'deadlockrigs_logs_{time.strftime("%Y%m%d_%H%M")}.zip')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import _job
        files, game = log_files(context)
        missing = []
        try:
            with zipfile.ZipFile(self.filepath, 'w', zipfile.ZIP_DEFLATED) as zf:
                for name, path in files:
                    try:
                        with open(path, 'rb') as f:
                            zf.writestr(name, f.read())
                    except OSError as error:
                        missing.append(f'{path}: {error}')
                if _job and _job.log:
                    zf.writestr('builds/last_build_output.log', '\n'.join(_job.log) + '\n')
                with tempfile.TemporaryDirectory() as tmp:
                    sysinfo = os.path.join(tmp, 'system-info.txt')
                    try:
                        bpy.ops.wm.sysinfo(filepath=sysinfo)
                        zf.write(sysinfo, 'blender_system_info.txt')
                    except (RuntimeError, OSError) as error:
                        missing.append(f'Blender system info: {error}')
                zf.writestr('info.txt', _info(context, game, files, missing))
        except OSError as error:
            self.report({'ERROR'}, f'Could not write {self.filepath}: {error}')
            return {'CANCELLED'}
        self.report({'INFO'}, f'Saved {len(files)} logs to {self.filepath}')
        bpy.ops.wm.path_open(filepath=os.path.dirname(self.filepath))
        return {'FINISHED'}
