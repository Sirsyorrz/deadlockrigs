"""Match replays by match ID: the deadlock-api (api.deadlock-api.com) gives the replay's URL on Valve's servers, which
is downloaded and unpacked into the game's replay folder on a thread.

Limits without an API key (openapi at https://api.deadlock-api.com/openapi.json): salts the API already has cost
nothing (100/s), salts it has to ask Steam for are 3 an hour per IP. Every lookup asks with disable_steam first, so
only matches the API has never seen spend one."""
import bz2
import json
import math
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request

API = 'https://api.deadlock-api.com/v1'
USER_AGENT = 'DeadlockRigs (Blender add-on)'
CHUNK = 1 << 20
TIMEOUT = 30


class MatchError(Exception):
    pass


class RateLimited(MatchError):
    def __init__(self, seconds):
        self.seconds = seconds
        minutes = max(1, math.ceil(seconds / 60))
        super().__init__(f'Download limit reached, try again in {minutes} min'
                         if seconds else 'Download limit reached, try again later')


def parse_match_id(text):
    """The match ID in what the user typed or pasted (a bare number or a link with one), or None."""
    found = re.findall(r'\d{6,}', text or '')
    return int(found[-1]) if found else None


def _open(url):
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    return urllib.request.urlopen(request, timeout=TIMEOUT)


def _retry_after(error):
    for name in ('Retry-After', 'RateLimit-Reset'):
        value = error.headers.get(name) if error.headers else None
        if value and value.strip().isdigit():
            return int(value)
    return 0


def _api(path, missing=(404,)):
    try:
        with _open(API + path) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 429:
            raise RateLimited(_retry_after(error)) from None
        if error.code in missing:
            return None
        raise MatchError(f'The match server answered {error.code} {error.reason}') from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        reason = getattr(error, 'reason', error)
        raise MatchError(f'Could not reach the match server: {reason}') from None


def demo_url(match_id):
    salts = _api(f'/matches/{match_id}/salts?disable_steam=true') or _api(f'/matches/{match_id}/salts')
    if not salts or not salts.get('demo_url'):
        raise MatchError(f'No replay found for match {match_id}. Check the ID; matches still being played have '
                         'no replay yet')
    return salts['demo_url']


def _broadcast_up(url):
    try:
        with _open(url.rstrip('/') + '/sync') as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def live_url(match_id):
    """The broadcast URL of a match being played now. The list of live matches is free; asking the API to spectate a
    match it doesn't list costs one of 6 an hour (a match someone spectated in the last hour is free)."""
    for entry in _api('/matches/live/urls') or ():
        if entry.get('match_id') == match_id and entry.get('broadcast_url'):
            if _broadcast_up(entry['broadcast_url']):
                return entry['broadcast_url']
            raise MatchError(f'Match {match_id} is no longer live; download its replay instead')
    found = _api(f'/matches/{match_id}/live/url', missing=(400, 404, 500))
    # the API answers from its cache for an hour, so a match that has just ended still gets a (dead) URL
    if not found or not found.get('broadcast_url') or not _broadcast_up(found['broadcast_url']):
        raise MatchError(f'Match {match_id} is not being played right now. Check the ID; finished matches are '
                         'downloaded as replays')
    return found['broadcast_url']


class Download:
    """One match download on its own thread. The panel reads state/got/size/message; done or failed at the end."""

    def __init__(self, match_id, folder, tool):
        self.match_id = match_id
        self.tool = tool  # dlr_demo, which unpacks zstd
        self.path = os.path.join(folder, f'{match_id}.dem')
        self.state = 'starting'  # starting, downloading, done, failed, cancelled
        self.got = 0
        self.size = 0
        self.message = ''
        self.cancel = False
        self.scene = ''  # the Blender scene whose replay field gets the file
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    @property
    def busy(self):
        return self.state in ('starting', 'downloading')

    def status(self):
        if self.state == 'starting':
            return f'Looking up match {self.match_id}'
        if self.size:
            return f'Downloading match {self.match_id}: {self.got / 1e6:.0f} of {self.size / 1e6:.0f} MB'
        return f'Downloading match {self.match_id}: {self.got / 1e6:.0f} MB'

    def _run(self):
        part = self.path + '.part'
        try:
            url = demo_url(self.match_id)
            self.state = 'downloading'
            self._fetch(url, part)
            if self.cancel:
                self.state = 'cancelled'
                return
            os.replace(part, self.path)
            self.state = 'done'
        except MatchError as error:
            self.message = str(error)
            self.state = 'failed'
        except (OSError, EOFError, ValueError) as error:
            self.message = f'Download failed: {error}'
            self.state = 'failed'
        finally:
            if self.state != 'done' and os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass

    def _fetch(self, url, part):
        try:
            response = _open(url)
        except urllib.error.HTTPError as error:
            if error.code in (403, 404, 410):
                raise MatchError(f'Valve no longer has the replay of match {self.match_id} (old replays are '
                                 'deleted)') from None
            raise MatchError(f'Valve\'s replay server answered {error.code} {error.reason}') from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise MatchError(f'Could not reach Valve\'s replay server: {getattr(error, "reason", error)}') from None
        with response:
            self.size = int(response.headers.get('Content-Length') or 0)
            chunk = response.read(CHUNK)
            sink = _unpacker(chunk, part, self.tool)
            try:
                while chunk and not self.cancel:
                    self.got += len(chunk)
                    sink.write(chunk)
                    chunk = response.read(CHUNK)
            finally:
                error = sink.close(abort=self.cancel)
            if self.cancel:
                return
            if (self.size and self.got < self.size) or error == 'incomplete':
                raise MatchError('The download stopped early, try again')
            if error:
                raise MatchError(f'Could not unpack the replay: {error}')


ZSTD_MAGIC = b'\x28\xb5\x2f\xfd'


def _unpacker(head, path, tool):
    if head.startswith(ZSTD_MAGIC):
        if tool is None:
            raise MatchError('The demo parser (dlr_demo) is missing from the add-on')
        return _ToolUnpack(path, tool)
    if head.startswith(b'BZh'):
        return _Bz2Unpack(path)
    raise MatchError('Valve\'s replay server sent something that is not a replay')


class _Bz2Unpack:
    def __init__(self, path):
        self.out = open(path, 'wb')
        self.unpack = bz2.BZ2Decompressor()

    def write(self, chunk):
        # bz2 files can hold several streams one after another (parallel compressors write them)
        while chunk:
            if self.unpack.eof:
                self.unpack = bz2.BZ2Decompressor()
            self.out.write(self.unpack.decompress(chunk))
            chunk = self.unpack.unused_data

    def close(self, abort=False):
        """None, or what went wrong ('incomplete' when the data ended early)."""
        self.out.close()
        return None if self.unpack.eof else 'incomplete'


class _ToolUnpack:
    """zstd, which Blender's Python can't read: dlr_demo unpack takes the download on stdin."""

    def __init__(self, path, tool):
        flags = 0x08000000 if sys.platform == 'win32' else 0  # CREATE_NO_WINDOW
        self.proc = subprocess.Popen([tool, 'unpack', path], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, creationflags=flags)

    def write(self, chunk):
        self.proc.stdin.write(chunk)

    def close(self, abort=False):
        if abort:
            self.proc.kill()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        error = self.proc.stderr.read().decode(errors='replace').strip().removeprefix('dlr_demo: ')
        self.proc.wait()
        if not self.proc.returncode:
            return None
        return 'incomplete' if 'incomplete' in error else error or f'dlr_demo exit {self.proc.returncode}'
