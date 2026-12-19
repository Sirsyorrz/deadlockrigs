#!/usr/bin/env python3
"""Map versions the add-on offers at Start Deadlock (addon/mapversions.py): maps.json in the repo lists them, the
`maps` GitHub release hosts maps.json and the .vpk files. Files are never replaced, only added.

  tools/mapversions.py add <map .vpk> --label "Pre-winter" [--build 6861] [--description "..."]
  tools/mapversions.py upload     # creates the release if needed, uploads missing .vpk files and maps.json
  tools/mapversions.py list

An old build comes from DepotDownloader (depot 1422451, a manifest id from SteamDB):
  DepotDownloader -app 1422450 -depot 1422451 -manifest <id> -filelist <file with game/citadel/maps/dl_hideout.vpk>
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, 'maps.json')
# where `add` keeps the files until they are uploaded (named as on the release)
STAGE = os.path.join(ROOT, 'build', 'mapversions')
TAG = 'maps'
REPO = 'Sirsyorrz/deadlockrigs'

sys.path.insert(0, os.path.join(ROOT, 'addon'))
import gamelaunch  # noqa: E402  (vpk_paths only; no bpy)


def load():
    try:
        with open(MANIFEST, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {'versions': []}


def save(data):
    with open(MANIFEST, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
        f.write('\n')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def slug_of(path):
    found = [m.group(1) for p in gamelaunch.vpk_paths(path, 'vwrld_c')
             if (m := re.fullmatch(r'maps/([^/]+)/world\.vwrld_c', p))]
    if len(found) != 1:
        sys.exit(f'{path}: not a map .vpk (world.vwrld_c entries: {found})')
    return found[0]


def add(args):
    data = load()
    slug = slug_of(args.vpk)
    digest = sha256(args.vpk)
    if any(v['sha256'] == digest for v in data['versions']):
        sys.exit(f'{args.vpk} is already listed')
    vid = f'{slug}-{args.build or digest[:8]}'
    if any(v['id'] == vid for v in data['versions']):
        sys.exit(f'{vid} is already listed with another file')
    entry = {'id': vid, 'map': slug, 'label': args.label, 'file': f'{vid}.vpk', 'size': os.path.getsize(args.vpk),
             'sha256': digest}
    if args.build:
        entry['build'] = args.build
    if args.description:
        entry['description'] = args.description
    os.makedirs(STAGE, exist_ok=True)
    staged = os.path.join(STAGE, entry['file'])
    try:
        os.link(args.vpk, staged)
    except OSError:
        shutil.copyfile(args.vpk, staged)
    data['versions'].append(entry)
    save(data)
    print(f'added {vid} ({entry["size"] / 1e6:.0f} MB); run upload to publish it')


def gh(*args, check=True):
    return subprocess.run(['gh', *args, '--repo', REPO], check=check, capture_output=True, text=True)


def upload(_args):
    data = load()
    if gh('release', 'view', TAG, check=False).returncode != 0:
        # --latest=false: the README's releases/latest/download links must keep pointing at the add-on release
        gh('release', 'create', TAG, '--latest=false', '--title', 'Map versions',
           '--notes', 'Other builds of the Deadlock maps for the Deadlock Rigs add-on (Start Deadlock > Version).')
    assets = {a['name'] for a in json.loads(gh('release', 'view', TAG, '--json', 'assets').stdout)['assets']}
    for entry in data['versions']:
        if entry['file'] in assets:
            continue
        staged = os.path.join(STAGE, entry['file'])
        if not os.path.exists(staged):
            sys.exit(f'{entry["file"]} is not on the release and not in {STAGE}')
        print(f'uploading {entry["file"]}')
        gh('release', 'upload', TAG, staged)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'maps.json')
        shutil.copyfile(MANIFEST, path)
        gh('release', 'upload', TAG, path, '--clobber')
    print('maps.json uploaded')


def show(_args):
    for v in load()['versions']:
        print(f'{v["id"]:28} {v["label"]:24} {v["size"] / 1e6:6.0f} MB  {v["sha256"][:12]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser('add')
    p.add_argument('vpk')
    p.add_argument('--label', required=True)
    p.add_argument('--build', type=int)
    p.add_argument('--description')
    p.set_defaults(run=add)
    sub.add_parser('upload').set_defaults(run=upload)
    sub.add_parser('list').set_defaults(run=show)
    args = ap.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
