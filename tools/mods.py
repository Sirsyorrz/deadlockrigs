"""Mods installed in Deadlock's own search paths (Deadlock Mod Manager's citadel/addons pakNN_dir.vpk and the like),
read the way the game and Source2Viewer mount them: gameinfo.gi's Game paths in order, pak01..pak98 per folder."""
import os
import re
import struct
import zlib


# addon/gamelaunch.py's mark on the gameinfo.gi lines it adds or comments out while a game render session runs
SESSION_MARK = '// dlrigs session'


def search_folders(pak, running=False):
    """gameinfo.gi's Game folders in order, as the user's game has them (undoing a running session's edits), or with
    running, as a running game render session mounts them (its left-out mod folders stay out)."""
    citadel = os.path.dirname(pak)
    game_root = os.path.dirname(citadel)
    try:
        text = open(os.path.join(citadel, 'gameinfo.gi'), encoding='utf-8', errors='replace').read()
    except OSError:
        return [citadel]
    block = re.search(r'SearchPaths\s*\{([^}]*)\}', text)
    out = []
    for line in (block.group(1) if block else '').splitlines():
        line = line.strip()
        if line.startswith(SESSION_MARK):
            if running:
                continue
            line = line[len(SESSION_MARK):]
        elif SESSION_MARK in line:
            continue
        parts = line.split('//')[0].split()
        if len(parts) < 2 or parts[0].lower() != 'game' or '*' in parts[1]:
            continue
        folder = os.path.join(game_root, *parts[1].split('/'))
        if folder not in out:
            out.append(folder)
    return out or [citadel]


def write_gameinfo(pak, path):
    """A gameinfo.gi mounting search_folders, for Source2Viewer's --game."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # forward slashes: KeyValues reads a backslash as an escape
    paths = [p.replace(os.sep, '/') for p in search_folders(pak)]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('"GameInfo"\n{\n\tgame "citadel"\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n'
                + ''.join(f'\t\t\tGame "{p}"\n' for p in paths) + '\t\t}\n\t}\n}\n')
    return path


def search_vpks(pak, running=False):
    """Every pakNN_dir.vpk the game mounts, highest priority first (mods come before the game's own pak01)."""
    out = []
    for folder in search_folders(pak, running):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        # mod managers leave gaps (pak01, pak02, pak04, ...) and the game still mounts the ones after a gap
        found = sorted((int(m.group(1)), n) for n in names if (m := re.fullmatch(r'pak(\d\d)_dir\.vpk', n)))
        for i, name in found:
            vpk = os.path.join(folder, name)
            if 1 <= i <= 98 and vpk not in out:
                out.append(vpk)
    if pak not in out:
        out.append(pak)
    return out


def mod_vpks(pak):
    """The mounted vpks that aren't the game's own (citadel and core)."""
    citadel = os.path.dirname(pak)
    core = os.path.join(os.path.dirname(citadel), 'core')
    return [v for v in search_vpks(pak) if os.path.dirname(v) not in (citadel, core)]


def _entries(dir_path):
    """{path inside: (preload bytes, archive, offset, length)} of a VPK v1/v2, and where data in the _dir file starts."""
    with open(dir_path, 'rb') as f:
        signature, version, tree_size = struct.unpack('<III', f.read(12))
        if signature != 0x55AA1234 or version not in (1, 2):
            raise ValueError(f'{dir_path} is not a VPK')
        header = 12 if version == 1 else 28
        f.seek(header)
        tree = f.read(tree_size)
    pos, out = 0, {}

    def string():
        nonlocal pos
        end = tree.index(b'\0', pos)
        text = tree[pos:end].decode('utf-8', 'replace')
        pos = end + 1
        return text

    while ext := string():
        while folder := string():
            while name := string():
                _crc, preload, archive, offset, length, _end = struct.unpack_from('<IHHIIH', tree, pos)
                pos += 18 + preload
                path = name + '.' + ext if folder == ' ' else f'{folder}/{name}.{ext}'
                out[path] = (tree[pos - preload:pos], archive, offset, length)
    return out, header + tree_size


_listing = {}


def listing(dir_path):
    """Cached _entries, refreshed when the file changes."""
    st = os.stat(dir_path)
    key = (st.st_size, st.st_mtime_ns)
    if _listing.get(dir_path, (None,))[0] != key:
        _listing[dir_path] = (key, *_entries(dir_path))
    return _listing[dir_path][1:]


def read(dir_path, path):
    entries, data_start = listing(dir_path)
    if path not in entries:
        return None
    body, archive, offset, length = entries[path]
    if length:
        if archive == 0x7FFF:
            src, offset = dir_path, data_start + offset
        else:
            src = dir_path.replace('_dir.vpk', f'_{archive:03d}.vpk')
        with open(src, 'rb') as f:
            f.seek(offset)
            body += f.read(length)
    return body


def find(pak, path, running=False):
    """A game file as the game loads it: (bytes, vpk) from the first mounted vpk that has it, or (None, None)."""
    for vpk in search_vpks(pak, running):
        try:
            data = read(vpk, path)
        except (OSError, ValueError):
            continue
        if data is not None:
            return data, vpk
    return None, None


def touching(pak, models):
    """The mod vpks with files in the folders of these model paths (a hero's model and its textures and materials
    sit together, e.g. models/heroes_staging/bebop/), highest priority first."""
    folders = {os.path.dirname(m).lower() + '/' for m in models}
    found = []
    for vpk in mod_vpks(pak):
        try:
            entries, _ = listing(vpk)
        except (OSError, ValueError):
            continue
        if any(p.lower().startswith(f) for p in entries for f in folders):
            found.append(vpk)
    return found


def _mesh_blocks(data):
    """(type, size) of a compiled model's vertex and index buffer blocks."""
    offset, count = struct.unpack_from('<II', data, 8)
    out = []
    for p in range(8 + offset, 8 + offset + 12 * count, 12):
        kind = data[p:p + 4]
        if kind in (b'MVTX', b'MIDX'):
            out.append((kind, struct.unpack_from('<I', data, p + 8)[0]))
    return out


def replaces_mesh(pak, path):
    """Whether the mods give this model (path with _c) other meshes than the game's, as a model swap does: the
    hero's split and face data (heroes.json, faces/) are made for the game's vertices and don't fit it."""
    data, vpk = find(pak, path)
    if data is None or vpk == pak:
        return False
    game = read(pak, path)
    try:
        return game is None or _mesh_blocks(data) != _mesh_blocks(game)
    except struct.error:
        return True


def fingerprint(pak, vpks):
    """What a build from these mods depends on: each vpk's path under game/ with its size and mtime."""
    game = os.path.dirname(os.path.dirname(pak))
    out = []
    for vpk in vpks:
        st = os.stat(vpk)
        out.append([os.path.relpath(vpk, game).replace(os.sep, '/'), st.st_size, int(st.st_mtime)])
    return out


def write(path, files):
    """A VPK v2 with its data inside the _dir file, holding {path inside: bytes}."""
    tree, body = bytearray(), bytearray()
    by_ext = {}
    for inner, data in files.items():
        stem, ext = inner.rsplit('.', 1)
        folder, name = stem.rsplit('/', 1) if '/' in stem else (' ', stem)
        by_ext.setdefault(ext, {}).setdefault(folder, []).append((name, data))
    for ext, folders in by_ext.items():
        tree += ext.encode() + b'\0'
        for folder, entries in folders.items():
            tree += folder.encode() + b'\0'
            for name, data in entries:
                tree += name.encode() + b'\0'
                tree += struct.pack('<IHHIIH', zlib.crc32(data), 0, 0x7FFF, len(body), len(data), 0xFFFF)
                body += data
            tree += b'\0'
        tree += b'\0'
    tree += b'\0'
    with open(path, 'wb') as f:
        f.write(struct.pack('<IIIIIII', 0x55AA1234, 2, len(tree), len(body), 0, 0, 0))
        f.write(tree)
        f.write(body)
