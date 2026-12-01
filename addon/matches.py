"""Match replays by match ID: the deadlock-api (api.deadlock-api.com) gives the replay's URL on Valve's servers, which
is downloaded and unpacked into the game's replay folder on a thread.

Limits without an API key (openapi at https://api.deadlock-api.com/openapi.json): salts the API already has cost
nothing (100/s), salts it has to ask Steam for are 3 an hour per IP. Every lookup asks with disable_steam first, so
only matches the API has never seen spend one.

With a game connected the salts come from the game itself first (its match details lookup through the bridge): no
API limit, and it has them for matches the API never got a replay salt for."""
import bz2
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

API = 'https://api.deadlock-api.com/v1'
USER_AGENT = 'DeadlockRigs (Blender add-on)'
CHUNK = 1 << 20
TIMEOUT = 30
WAIT_POLL = 60.0  # the API caches a match's salts for 60 s
STEAM_AFTER = 600.0
VALVE_DEMO = 'http://replay{cluster}.valve.net/1422450/{match}_{salt}.dem.bz2'
GAME_TIMEOUT = 20.0
# CMsgClientToGCGetMatchMetaDataResponse: field numbers, and its EResult (enum order in client.dll's descriptor)
GAME_RESULT, GAME_REPLAY_SALT, GAME_VALID_THROUGH, GAME_CLUSTER = 1, 2, 4, 5
GAME_SUCCESS, GAME_INVALID_MATCH, GAME_IN_FLIGHT = 1, 6, 7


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


class NoReplay(MatchError):
    def __init__(self, match_id, known=False):
        # The API has the match's metadata but no replay salt. Measured 2026-12-01: that stays so (still none a
        # day later), though Valve has the file minutes after the match.
        self.known = known
        super().__init__(f'The match server has no replay link for match {match_id}: connect to the game and '
                         'download again (the game has it)' if known else
                         f'No replay found for match {match_id}. Check the ID; matches still being played have '
                         'no replay yet')


class ValveMissing(MatchError):
    def __init__(self, match_id):
        super().__init__(f'Valve no longer has the replay of match {match_id} (old replays are deleted)')


def demo_url(match_id, steam=True):
    """steam=False asks only the API's own records (free), not Steam (3 an hour)."""
    salts = _api(f'/matches/{match_id}/salts?disable_steam=true')
    if not salts and steam:
        # 400: the API has the match from elsewhere and won't ask Steam
        salts = _api(f'/matches/{match_id}/salts', missing=(400, 404))
    if not salts or not salts.get('demo_url'):
        raise NoReplay(match_id, known=bool(salts))
    return salts['demo_url']


class NotYet(MatchError):
    def __init__(self, match_id):
        super().__init__(f'Match {match_id} has no replay yet: Valve puts it up a few minutes after the match ends')


def game_demo_url(match_id, ask, timeout=GAME_TIMEOUT):
    """The replay's URL from the connected game's own lookup, or None to ask the API instead (the game can't answer,
    or answered with an error). ask(match_id) -> {field number: value}, or None while the game is still asking."""
    end = time.monotonic() + timeout
    try:
        while (meta := ask(match_id)) is None:
            if time.monotonic() > end:
                return None
            time.sleep(0.25)
    except (OSError, ValueError, ConnectionError):
        return None
    result = meta.get(GAME_RESULT)
    if result == GAME_INVALID_MATCH:
        raise NoReplay(match_id)
    if result == GAME_IN_FLIGHT:
        raise NotYet(match_id)
    if result != GAME_SUCCESS or not meta.get(GAME_REPLAY_SALT) or not meta.get(GAME_CLUSTER):
        return None
    if 0 < meta.get(GAME_VALID_THROUGH, 0) < time.time():
        raise ValveMissing(match_id)
    return VALVE_DEMO.format(cluster=meta[GAME_CLUSTER], match=match_id, salt=meta[GAME_REPLAY_SALT])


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

    def __init__(self, match_id, folder, tool, wait=0.0, game=None):
        self.match_id = match_id
        self.tool = tool  # dlr_demo, which unpacks zstd
        self.game = game  # the connected game's metadata lookup (game_demo_url's ask), asked before the API
        self.path = os.path.join(folder, f'{match_id}.dem')
        # a match that has just ended: keep looking this many seconds for its replay to appear
        self.wait = wait
        self.since = 0.0
        self.asked_steam = False
        self.state = 'starting'  # starting, waiting, downloading, done, failed, cancelled
        self.got = 0
        self.size = 0
        self.message = ''
        self.cancel = False
        self.scene = ''  # the Blender scene whose replay field gets the file
        self.play = False  # the add-on plays it once downloaded
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    @property
    def busy(self):
        return self.state in ('starting', 'waiting', 'downloading')

    def status(self):
        if self.state == 'starting':
            return f'Looking up match {self.match_id}'
        if self.state == 'waiting':
            return (f'Waiting for the replay of match {self.match_id}: Valve puts it up minutes after the end '
                    f'({(time.monotonic() - self.since) / 60:.0f} min so far)')
        if self.size:
            return f'Downloading match {self.match_id}: {self.got / 1e6:.0f} of {self.size / 1e6:.0f} MB'
        return f'Downloading match {self.match_id}: {self.got / 1e6:.0f} MB'

    def _run(self):
        part = self.path + '.part'
        try:
            self._wait_and_fetch(part)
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

    def _wait_and_fetch(self, part):
        """Download the replay; with wait, look again every WAIT_POLL s while the API doesn't know the match yet or
        Valve doesn't have the file yet. Free lookups queue the match for the API's own Steam bots; a Steam lookup
        (3 an hour) is spent once, after STEAM_AFTER s (Steam answers nothing right after the match ends)."""
        self.since = time.monotonic()
        steam = not self.wait
        while True:
            try:
                url = self.game and game_demo_url(self.match_id, self.game)
                url = url or demo_url(self.match_id, steam=steam)
                self.state = 'downloading'
                return self._fetch(url, part)
            except (NoReplay, ValveMissing, NotYet) as error:
                waited = time.monotonic() - self.since
                if not self.wait or getattr(error, 'known', False):
                    raise
                if waited >= self.wait:
                    raise MatchError(f'The replay of match {self.match_id} is not up after {self.wait / 60:.0f} '
                                     'min; download it in Deadlock\'s match history, or try again later') from None
                steam = waited >= STEAM_AFTER and isinstance(error, NoReplay) and not self.asked_steam
                self.asked_steam |= steam
            self.state = 'waiting'
            self.got = self.size = 0
            end = time.monotonic() + WAIT_POLL
            while time.monotonic() < end and not self.cancel:
                time.sleep(0.25)
            if self.cancel:
                return

    def _fetch(self, url, part):
        try:
            response = _open(url)
        except urllib.error.HTTPError as error:
            if error.code in (403, 404, 410):
                raise ValveMissing(self.match_id) from None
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
