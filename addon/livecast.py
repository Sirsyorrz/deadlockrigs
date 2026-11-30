"""Live matches: a relay on 127.0.0.1 between the game's playcast and Valve's broadcast CDN.

The CDN keeps only the last ~4 minutes of a broadcast, so the relay downloads every fragment from the oldest the CDN
still has up to live and serves them from disk: the game can seek back to where watching started, and a match that
has ended still plays. Bodies are stored as the CDN sends them (gzip) and served with Content-Encoding: gzip, or the
game stops right after loading the map. A fragment missing in the middle stalls playback for good, so /sync starts
the game after the last gap and the prefetcher retries a fragment until the CDN has dropped it.

Broadcast layout: fragment n is <url>/n/full (keyframe) and <url>/n/delta (the ticks after it); <url>/<signup
fragment>/start holds the string tables (the same body for every n). Each is gzip of packets: u8 command, i32 tick,
u8 player slot, u32 size, payload."""
import gzip
import json
import os
import shutil
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USER_AGENT = 'DeadlockRigs (Blender add-on)'
TIMEOUT = 10
NOT_READY = b'{"statusCode":404,"message":"Broadcast not ready"}'
PACKET = struct.Struct('<BiBI')
STOP_SIZE = 6
GIVE_UP = 20  # seconds a fragment older than the CDN's sync fragment may stay 404 before it counts as gone
ENDED_AFTER = 90  # seconds without a new fragment (live ones come every 3 s)
POLL = 1.0
WORKERS = 8  # one CDN connection gives ~250 KB/s, about live rate: catching up needs several
LIVE_AHEAD = 8  # the CDN has fragments up to about its sync fragment + 8
LIVE_BACK = 4  # fragments behind the newest the game starts a live match
DEMO_FULL_EVERY = 10  # fragments between a demo's full packets: a seek replays at most this many fragments
DEMO_VERSION_GUID = b'8e9d71ab-04a1-4c01-bb61-acfede27c046'  # the game's own match demos carry this one
GAME_OVER = 346  # user message k_EUserMsg_GameOver
AFTER_GAME_OVER = 5  # seconds a demo keeps after GameOver: the End state follows ~10 s later and ends playback


def first_tick(body):
    """Tick of a stored fragment's first packet, or None."""
    try:
        head = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(body, PACKET.size)
    except zlib.error:
        return None
    return PACKET.unpack_from(head)[1] if len(head) == PACKET.size else None


def check(body):
    """(first tick, last tick, ended) of a whole gzip fragment whose packets end exactly at its end, else None.
    The last fragment of a match ends in a stop packet: command 0, tick and slot, no size."""
    try:
        data = gzip.decompress(body)
    except (OSError, EOFError, zlib.error):
        return None
    at, first, last = 0, None, None
    while at < len(data):
        if at + PACKET.size > len(data):
            if len(data) - at == STOP_SIZE and data[at] == 0 and first is not None:
                return first, last, True
            return None
        _, tick, _, size = PACKET.unpack_from(data, at)
        first = tick if first is None else first
        last = tick
        at += PACKET.size + size
    return (first, last, False) if at == len(data) and first is not None else None


def _varint(n):
    n &= 0xffffffff
    out = bytearray()
    while n > 0x7f:
        out.append(n & 0x7f | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_bytes(field, data):
    return _varint(field << 3 | 2) + _varint(len(data)) + data


def _pb_int(field, value):
    return _varint(field << 3) + _varint(value)


def _demo_command(command, tick, data):
    return _varint(command) + _varint(tick) + _varint(len(data)) + data


def _packets(path):
    """(command, tick, payload) of a stored fragment; the stop packet that ends a match is left out."""
    with open(path, 'rb') as file:
        data = gzip.decompress(file.read())
    at = 0
    while at + PACKET.size <= len(data):
        command, tick, _, size = PACKET.unpack_from(data, at)
        at += PACKET.size
        yield command, tick, data[at:at + size]
        at += size


def _ubitvar(value, at):
    """Source 2's ubitvar at bit `at` of a little-endian bit stream: (value, bit after it)."""
    low = (value >> at) & 0x3f
    extra = {16: 4, 32: 8, 48: 28}.get(low & 0x30, 0)
    high = (value >> (at + 6)) & ((1 << extra) - 1)
    return (low & 15) | (high << 4) if extra else low, at + 6 + extra


def _net_message(value, at):
    """The net message at bit `at` (ubitvar type, varint size, payload): (type, bit after it)."""
    kind, at = _ubitvar(value, at)
    size = shift = 0
    while True:
        byte = (value >> at) & 0xff
        at += 8
        size |= (byte & 0x7f) << shift
        shift += 7
        if not byte & 0x80:
            return kind, at + size * 8


def _message_bits(data):
    """Bits the net messages of a packet bit stream take, without the padding after them."""
    value, at, total = int.from_bytes(data, 'little'), 0, len(data) * 8
    while at + 8 <= total:
        at = _net_message(value, at)[1]
    return min(at, total)


def _message_kinds(data):
    """Types of the net messages in a packet bit stream."""
    value, at, total = int.from_bytes(data, 'little'), 0, len(data) * 8
    kinds = []
    while at + 8 <= total:
        kind, at = _net_message(value, at)
        kinds.append(kind)
    return kinds


def game_over_tick(folder, first, last, search=40):
    """Tick of the GameOver message in the last `search` fragments of first..last, or None."""
    for number in range(max(first, last - search), last + 1):
        for command, tick, data in _packets(os.path.join(folder, f'{number}_delta')):
            if command == 7 and GAME_OVER in _message_kinds(data):
                return tick + 1
    return None


def _spawn_group_message(record):
    """A broadcast spawn group record (its index as a ubitvar, then one net message: SpawnGroup_Load,
    SpawnGroup_SetCreationTick, ...) as (bits, count) of just the message."""
    value = int.from_bytes(record, 'little')
    start = _ubitvar(value, 0)[1]
    end = _net_message(value, start)[1]
    return (value >> start) & ((1 << (end - start)) - 1), end - start


def _prepend_messages(messages, data):
    value = count = 0
    for bits, size in messages:
        value |= bits << count
        count += size
    used = _message_bits(data)
    value |= (int.from_bytes(data, 'little') & ((1 << used) - 1)) << count
    return value.to_bytes((count + used + 7) // 8, 'little')


def write_demo(folder, first, last, out, full_every=DEMO_FULL_EVERY, end_tick=None):
    """Write cached fragments first..last of a relay folder as a .dem the game's playdemo plays and seeks.

    The broadcast sends what a demo needs in another wrapping: packets (commands 7/8) are bare bit streams, a demo
    wraps them in CDemoPacket; spawn groups come as command 15 records, a demo carries their messages (SpawnGroup_Load
    ...) in its first packet (without them playdemo waits forever, as separate packets it plays nothing);
    delta packets are framed one tick before their net_Tick, a demo frames them at it. A full fragment every
    full_every becomes a DEM_FullPacket (without string tables; the game seeks back from them, without one it
    reloads the file and fails). Packets after end_tick are left out. Returns the demo's (server start tick, last
    tick)."""
    full = list(_packets(os.path.join(folder, f'{first}_full')))
    start_tick = full[0][1] - 1
    groups = [_spawn_group_message(data) for command, _, data in full if command == 15]
    part = out + '.part'
    with open(part, 'wb') as file:
        file.write(b'PBDEMS2\0' + bytes(8))
        header = (_pb_bytes(1, b'PBDEMS2\0') + _pb_int(2, 48) + _pb_bytes(3, b'DeadlockRigs relay')
                  + _pb_bytes(4, b'SourceTV Demo') + _pb_bytes(5, b'start') + _pb_bytes(6, b'citadel')
                  + _pb_int(7, 2) + _pb_int(8, 1) + _pb_int(9, 1) + _pb_bytes(10, b'')
                  + _pb_bytes(11, b'valve_demo_2') + _pb_bytes(12, DEMO_VERSION_GUID) + _pb_int(15, start_tick))
        file.write(_demo_command(1, -1, header))
        for command, _, data in _packets(os.path.join(folder, 'start')):
            if command in (7, 8):
                file.write(_demo_command(command, -1, _pb_bytes(3, data)))
            elif command != 15:
                file.write(_demo_command(command, -1, data))
        file.write(_demo_command(3, -1, b''))
        end = full[0][1] - start_tick
        for number in range(first, last + 1):
            if number == first or (number - first) % full_every == 0:
                fulls = full if number == first else _packets(os.path.join(folder, f'{number}_full'))
                for command, tick, data in fulls:
                    if command == 7:
                        if number == first:
                            file.write(_demo_command(7, tick - start_tick,
                                                     _pb_bytes(3, _prepend_messages(groups, data))))
                        file.write(_demo_command(13, tick - start_tick, _pb_bytes(2, _pb_bytes(3, data))))
            if end_tick is not None and end + start_tick >= end_tick:
                break
            for command, tick, data in _packets(os.path.join(folder, f'{number}_delta')):
                if command == 15:
                    continue
                if end_tick is not None and tick + 1 > end_tick:
                    break
                end = tick + 1 - start_tick
                file.write(_demo_command(command, end, _pb_bytes(3, data) if command in (7, 8) else data))
        file.write(_demo_command(0, end, b''))
        spawn_at = file.tell()
        file.write(_demo_command(15, end, b''))
        info_at = file.tell()
        info = (b'\x0d' + struct.pack('<f', end / 64) + _pb_int(2, end) + _pb_int(3, end) + _pb_bytes(4, b''))
        file.write(_demo_command(2, end, info))
        file.seek(8)
        file.write(struct.pack('<ii', info_at, spawn_at))
    os.replace(part, out)
    return start_tick, end + start_tick


def _get(url, method='GET'):
    """(status, body); status 0 when the server couldn't be reached."""
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b''
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, b''


class Relay:
    """One broadcast. start() serves it on http://127.0.0.1:<port>/tv (playcast that) and downloads it on a thread
    into folder; the panel reads state/message/status(). An existing folder of the same broadcast is resumed."""

    def __init__(self, broadcast_url, folder):
        self.upstream = broadcast_url.rstrip('/')
        self.folder = folder
        self.ticks = {}  # fragment -> its first tick, for fragments with full + delta on disk
        self.gaps = set()  # fragments the CDN dropped before they were fetched
        self.final = None  # the fragment that ends the match
        self.game_over = None  # tick of the match's GameOver message once a fetched fragment has it
        self.live = None  # the CDN's newest sync fragment: about live
        self.tps = 64
        self.fragment_ticks = 192
        self.state = 'starting'  # starting, live, ended, failed, stopped
        self.message = ''
        self.stored = 0  # bytes on disk
        self.last_new = time.monotonic()
        self.server = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def port(self):
        return self.server.server_address[1] if self.server else 0

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}/tv'

    def start(self):
        os.makedirs(self.folder, exist_ok=True)
        self._load()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _handler(self))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self.state != 'failed':
            self.state = 'stopped'
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=2 * TIMEOUT + 5)
        if self.state != 'failed':
            self.state = 'stopped'

    def remove(self):
        self.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    def span(self):
        """(first, last) fragment of the cached run that reaches the newest one, or None."""
        with self._lock:
            if not self.ticks:
                return None
            last = first = max(self.ticks)
            while first - 1 in self.ticks:
                first -= 1
            return first, last

    def caught_up(self):
        """The cache reaches live (or the match's end)."""
        span = self.span()
        if not span:
            return False
        return (self.final is not None and span[1] >= self.final) or (self.live is not None and span[1] >= self.live)

    def tick_range(self):
        """First and last tick the game can play from the cache, or None."""
        span = self.span()
        if not span:
            return None
        return self.ticks[span[0]], self.ticks[span[1]] + self.fragment_ticks - 1

    def end_tick(self):
        """Last tick the game can show without leaving: the match's End state (~10 s after GameOver) ends playcast
        and demo playback alike, and a seek past it throws the game out of the broadcast. None before GameOver."""
        return self.game_over + AFTER_GAME_OVER * self.tps if self.game_over is not None else None

    def write_demo(self, out):
        """The cached run (span) as a .dem; see write_demo. One that reaches the match's end stops at end_tick."""
        first, last = self.span()
        end_tick = self.end_tick() if self.final is not None and last >= self.final else None
        return write_demo(self.folder, first, last, out, end_tick=end_tick)

    def status(self):
        if self.state == 'failed':
            return self.message
        span = self.span()
        if not span:
            return 'Waiting for the broadcast'
        seconds = (span[1] - span[0] + 1) * self.fragment_ticks / self.tps
        what = {'ended': 'Match over', 'stopped': 'Stopped'}.get(self.state, 'Live')
        return f'{what}: {int(seconds // 60)}:{int(seconds % 60):02d} cached, {self.stored / 1e6:.0f} MB'

    def _path(self, name):
        return os.path.join(self.folder, name)

    def _load(self):
        for name in os.listdir(self.folder):
            number, _, kind = name.partition('_')
            if kind == 'full' and number.isdigit() and os.path.exists(self._path(f'{number}_delta')):
                with open(self._path(name), 'rb') as file:
                    tick = first_tick(file.read(4096))
                if tick is not None:
                    self.ticks[int(number)] = tick
            if not name.endswith('.part'):
                self.stored += os.path.getsize(self._path(name))
        if self.ticks:
            with open(self._path(f'{max(self.ticks)}_delta'), 'rb') as file:
                found = check(file.read())
            if found and found[2]:
                self.final = max(self.ticks)
            first, last = self.span()
            self.game_over = game_over_tick(self.folder, first, last)

    def _save(self, name, body):
        part = self._path(name + '.part')
        with open(part, 'wb') as file:
            file.write(body)
        os.replace(part, self._path(name))
        with self._lock:
            self.stored += len(body)

    def _sync(self):
        status, body = _get(self.upstream + '/sync')
        if status != 200:
            return None
        try:
            sync = json.loads(body)
            self.live = int(sync['fragment'])
            return sync
        except (ValueError, KeyError, TypeError):
            return None

    def _has_full(self, number):
        status = _get(f'{self.upstream}/{number}/full', 'HEAD')[0]
        if status not in (200, 404):
            status = _get(f'{self.upstream}/{number}/full')[0]
        return status == 200

    def _oldest(self, newest):
        """The oldest fragment the CDN still has, searching below newest (which it has)."""
        low, high = 0, newest
        while low < high:
            middle = (low + high) // 2
            if self._has_full(middle):
                high = middle
            else:
                low = middle + 1
        return low

    def _fetch(self, number):
        """'ok' once full and delta are on disk, 'missing' on a 404, 'error' otherwise (retried)."""
        for kind in ('full', 'delta'):
            name = f'{number}_{kind}'
            if os.path.exists(self._path(name)):
                continue
            status, body = _get(f'{self.upstream}/{number}/{kind}')
            if status == 404:
                return 'missing'
            found = check(body) if status == 200 else None
            if not found:
                return 'error'
            self._save(name, body)
            if found[2]:
                self.final = number
        with open(self._path(f'{number}_full'), 'rb') as file:
            tick = first_tick(file.read(4096))
        if tick is None:
            os.remove(self._path(f'{number}_full'))
            return 'error'
        if self.game_over is None:
            try:
                self.game_over = game_over_tick(self.folder, number, number, search=0)
            except (OSError, EOFError, zlib.error):
                pass
        with self._lock:
            self.ticks[number] = tick
        self.last_new = time.monotonic()
        return 'ok'

    def _first_sync(self):
        while not self._stop.is_set():
            sync = self._sync()
            if sync or self.ticks:
                return sync
            if time.monotonic() - self.last_new > ENDED_AFTER:
                self.message = 'The match broadcast is not answering; the match may be over'
                self.state = 'failed'
                return None
            self._stop.wait(POLL)
        return None

    def _run(self):
        sync = self._first_sync()
        if not sync and not self.ticks:
            return
        if sync:
            self.tps = int(sync.get('tps') or 64)
            self.fragment_ticks = self.tps * int(sync.get('keyframe_interval') or 3)
        while not self._stop.is_set() and not os.path.exists(self._path('start')):
            status, body = _get(f'{self.upstream}/{int((sync or {}).get("signup_fragment") or 0)}/start')
            if status == 200 and check(body):
                self._save('start', body)
            else:
                self._stop.wait(POLL)
        with self._lock:
            ahead = max(self.ticks) + 1 if self.ticks else None
        if ahead is None:
            ahead = self._oldest(int(sync['fragment']))
        with ThreadPoolExecutor(WORKERS) as pool:
            self._download(pool, ahead, sync)

    def _download(self, pool, ahead, sync):
        """Fetch every fragment from ahead on, WORKERS at a time. A 404 at or past the CDN's sync fragment isn't
        ready yet; one before it is retried, and becomes a gap once it has been missing for GIVE_UP."""
        running = {}  # future -> fragment
        waiting = {}  # fragment -> (when it first went missing behind the sync fragment, or None; next try)
        synced = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now - synced >= POLL:
                sync = self._sync() or sync
                synced = now
            edge = int(sync['fragment']) + LIVE_AHEAD if sync else ahead
            due = [number for number, (_, when) in waiting.items() if when <= now]
            for number in sorted(due):
                if len(running) >= WORKERS:
                    break
                running[pool.submit(self._fetch, number)] = number
                waiting[number] = (waiting[number][0], float('inf'))
            while len(running) < WORKERS and (self.final is None or ahead <= self.final) and (
                    ahead <= edge or not running):
                running[pool.submit(self._fetch, ahead)] = ahead
                ahead += 1
            if self.final is not None and ahead > self.final and not running and not waiting:
                self.state = 'ended'
                return
            done, _ = wait(running, timeout=POLL, return_when=FIRST_COMPLETED)
            now = time.monotonic()
            for future in done:
                number = running.pop(future)
                got = future.result()
                missing_since = waiting.pop(number, (None, 0))[0]
                if got == 'ok':
                    self.state = 'live'
                    continue
                if got == 'missing' and sync and number < int(sync['fragment']):
                    missing_since = missing_since or now
                    if now - missing_since > GIVE_UP:
                        self.gaps.add(number)
                        continue
                waiting[number] = (missing_since, now + (5 * POLL if self.state == 'ended' else POLL))
            if now - self.last_new > ENDED_AFTER:
                self.state = 'ended'

    def sync_body(self, query=''):
        """/sync for the game. The game takes its live edge as this tick plus the time since and can't seek past
        it, so while live it starts LIVE_BACK fragments behind the newest; once the match is over, at the start of
        the cache. A seek further back than the game keeps asks /sync?fragment=N (or ?tick=T): start there when
        it's cached. The game then asks for the fragment after the one it is given."""
        span = self.span()
        if not span:
            return None
        with self._lock:
            ticks = dict(self.ticks)
        asked = urllib.parse.parse_qs(query)
        wanted = None
        try:
            if 'fragment' in asked:
                wanted = int(asked['fragment'][0])
            elif 'tick' in asked:
                tick = int(asked['tick'][0])
                wanted = max((number for number, first in ticks.items() if first <= tick), default=None)
        except ValueError:
            pass
        if wanted in ticks and wanted + 1 in ticks:
            start = wanted
        elif self.state in ('ended', 'stopped') or (wanted is not None and wanted < span[0]):
            start = span[0] + 1 if span[1] > span[0] else span[0]
        else:
            start = max(span[0], span[1] - LIVE_BACK)
        tick = ticks[start]
        return json.dumps(dict(
            tick=tick, endtick=tick + self.fragment_ticks, maxtick=ticks[span[1]], rtdelay=0.5, rcvage=0.1,
            fragment=start, signup_fragment=0, tps=self.tps, keyframe_interval=self.fragment_ticks // self.tps,
            map='start', protocol=5)).encode()

    def body(self, path):
        """The stored body for a request path below /tv, or None."""
        path, _, query = path.partition('?')
        parts = path.strip('/').split('/')
        if parts == ['sync']:
            return self.sync_body(query)
        if len(parts) != 2 or not parts[0].isdigit():
            return None
        name = 'start' if parts[1] == 'start' else f'{int(parts[0])}_{parts[1]}'
        if parts[1] not in ('start', 'full', 'delta') or not os.path.exists(self._path(name)):
            return None
        with open(self._path(name), 'rb') as file:
            return file.read()


def _handler(relay):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path[3:] if self.path.startswith('/tv/') else self.path
            body = relay.body(path)
            json_reply = body is None or path.split('?')[0].strip('/') == 'sync'
            self.send_response(404 if body is None else 200)
            self.send_header('Content-Type', 'application/json' if json_reply else 'application/octet-stream')
            body = NOT_READY if body is None else body
            if body[:2] == b'\x1f\x8b':
                self.send_header('Content-Encoding', 'gzip')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    return Handler
