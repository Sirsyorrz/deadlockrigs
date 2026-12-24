# SPDX-License-Identifier: GPL-3.0-or-later
"""Other builds of the maps for game sessions: older versions hosted on the deadlockrigs `maps` release (listed in its
maps.json) and map .vpk files the user picks. The session mounts the chosen file in
its overlay folder, ahead of the game's own maps/<map>.vpk (gamelaunch.Session.map_file)."""
import hashlib
import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request

from . import gamelaunch

RELEASE = 'https://github.com/Sirsyorrz/deadlockrigs/releases/download/maps/'
MANIFEST = 'maps.json'
USER_AGENT = 'deadlock-rigs'
WORLD = re.compile(r'maps/([^/]+)/world\.vwrld_c')
MANIFEST_TTL = 600.0

_manifest = {'entries': None, 'checked': 0.0, 'busy': False, 'error': ''}
_slugs = {}


def folder(root):
    """Where downloaded versions and the last maps.json are kept: <output>/maps/versions."""
    return os.path.join(root, 'maps', 'versions')


def map_slug(path):
    """The map a .vpk holds (its maps/<slug>/world.vwrld_c), or None. Cached by size and mtime."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (path, stat.st_size, stat.st_mtime)
    if key not in _slugs:
        try:
            found = [m.group(1) for p in gamelaunch.vpk_paths(path, 'vwrld_c') if (m := WORLD.fullmatch(p))]
        except (OSError, ValueError, IndexError, struct.error):
            found = []
        _slugs[key] = found[0] if len(found) == 1 else None
    return _slugs[key]


def _read_cached(root):
    try:
        with open(os.path.join(folder(root), MANIFEST), encoding='utf-8') as f:
            return _valid(json.load(f))
    except (OSError, ValueError):
        return []


def _valid(data):
    keys = ('id', 'map', 'label', 'file', 'size', 'sha256')
    return [e for e in data.get('versions', []) if all(k in e for k in keys)]


def _fetch(root):
    try:
        request = urllib.request.Request(RELEASE + MANIFEST, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.loads(response.read())
        entries = _valid(data)
        os.makedirs(folder(root), exist_ok=True)
        with open(os.path.join(folder(root), MANIFEST), 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=1)
        _manifest.update(entries=entries, error='')
    except urllib.error.HTTPError as error:
        _manifest['error'] = 'no hosted versions yet' if error.code == 404 else f'list not read: HTTP {error.code}'
    except (urllib.error.URLError, OSError, ValueError) as error:
        _manifest['error'] = f'list not read: {getattr(error, "reason", error)}'
    finally:
        _manifest.update(busy=False, checked=time.time())


def refresh(root, online=True):
    """Fetch maps.json in the background (at most every MANIFEST_TTL). versions() serves the last copy meanwhile, and
    all along when not online."""
    if _manifest['entries'] is None:
        _manifest['entries'] = _read_cached(root)
    if not online or _manifest['busy'] or time.time() - _manifest['checked'] < MANIFEST_TTL:
        return
    _manifest['busy'] = True
    threading.Thread(target=_fetch, args=(root,), daemon=True).start()


def manifest_state():
    """'' when the list is current, else why it isn't (busy or an error)."""
    return 'reading the version list' if _manifest['busy'] else _manifest['error']


def versions(map_name=None):
    return [e for e in _manifest['entries'] or () if map_name is None or e['map'] == map_name]


def find(version_id):
    return next((e for e in _manifest['entries'] or () if e['id'] == version_id), None)


def local_path(root, entry):
    return os.path.join(folder(root), entry['file'])


def downloaded(root, entry):
    try:
        return os.path.getsize(local_path(root, entry)) == entry['size']
    except OSError:
        return False


def download(root, entry, progress=lambda text: None):
    """The version's file, downloaded first if needed (checked against its sha256). Runs on the session's thread."""
    path = local_path(root, entry)
    if downloaded(root, entry):
        return path
    os.makedirs(folder(root), exist_ok=True)
    part = path + '.part'
    digest, done = hashlib.sha256(), 0
    request = urllib.request.Request(RELEASE + entry['file'], headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, 'wb') as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                progress(f'Downloading {entry["label"]} ({done * 100 // max(entry["size"], 1)} %)')
    except (urllib.error.URLError, OSError) as error:
        _remove(part)
        raise RuntimeError(f'{entry["file"]} not downloaded: {getattr(error, "reason", error)}')
    if digest.hexdigest() != entry['sha256']:
        _remove(part)
        raise RuntimeError(f'{entry["file"]} downloaded damaged (checksum differs): try again')
    os.replace(part, path)
    return path


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass
