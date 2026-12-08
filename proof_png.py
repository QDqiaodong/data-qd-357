"""Decode raw grayscale samples and manage revisioned print-proof windows.

The decoder part keeps its original contract: ``decode(stream)`` parses one
non-interlaced 8-bit grayscale PNG and returns a :class:`Raster`.

On top of it, :class:`ProofStore` manages a whole proof inside a job
directory.  Revisions are published atomically through a JSON metadata file;
the full-size pixel file is memory mapped and mutated in place while small
per-window records (deltas and view baselines) hold historical bytes.
"""
from dataclasses import dataclass
import json
import mmap
import os
import struct
import threading
import zlib

SIGNATURE = b'\x89PNG\r\n\x1a\n'
MAX_FILE = 16 * 1024 * 1024
MAX_CHUNK = 8 * 1024 * 1024
MAX_PIXELS = 4 * 1024 * 1024

MAX_SIDE = 2048
MAX_WINDOW = 64
MAX_REVISIONS = 768

_CUR_MAGIC = b'PRFCUR01'
_CUR_HEADER = struct.Struct('>8sIIQ')          # magic, width, height, revision
_REC_HEADER = struct.Struct('>QIIHHII')        # rev, size, crc, left, top, w, h
_PREFIX = 'proof.'


class InvalidPNG(ValueError):
    pass


@dataclass(frozen=True)
class Raster:
    width: int
    height: int
    pixels: bytes


def exact(stream, size):
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            raise InvalidPNG('truncated PNG')
        data.extend(part)
    return data


def paeth(left, up, corner):
    value = left + up - corner
    a, b, c = abs(value - left), abs(value - up), abs(value - corner)
    if a <= b and a <= c:
        return left
    return up if b <= c else corner


def reconstruct(raw, width, height):
    pixels = bytearray(width * height)
    for y in range(height):
        offset = y * (width + 1)
        target = y * width
        mode = raw[offset]
        if mode > 4:
            raise InvalidPNG('invalid scanline filter')
        if mode == 0:
            pixels[target:target + width] = raw[offset + 1:offset + 1 + width]
            continue
        for x in range(width):
            index = target + x
            left = pixels[index - 1] if x else 0
            up = pixels[index - width] if y else 0
            corner = pixels[index - width - 1] if x and y else 0
            if mode == 1:
                prediction = left
            elif mode == 2:
                prediction = up
            elif mode == 3:
                prediction = (left + up) // 2
            else:
                prediction = paeth(left, up, corner)
            pixels[index] = (raw[offset + x + 1] + prediction) & 255
    return Raster(width, height, bytes(pixels))


def decode(stream):
    """Read one complete PNG from a binary stream positioned at its start."""
    if exact(stream, 8) != SIGNATURE:
        raise InvalidPNG('bad PNG signature')
    used = 8
    width = height = limit = 0
    started = ended = False
    raw = bytearray()
    inflater = zlib.decompressobj()
    while True:
        size, kind = struct.unpack('>I4s', exact(stream, 8))
        used += size + 12
        if size > MAX_CHUNK or used > MAX_FILE:
            raise InvalidPNG('encoded data exceeds limits')
        if any(not (65 <= letter <= 90 or 97 <= letter <= 122) for letter in kind) or kind[2] & 32:
            raise InvalidPNG('invalid chunk type')
        if not width and (kind != b'IHDR' or size != 13):
            raise InvalidPNG('expected IHDR')
        payload = exact(stream, size)
        checksum, = struct.unpack('>I', exact(stream, 4))
        if zlib.crc32(payload, zlib.crc32(kind)) != checksum:
            raise InvalidPNG(f'CRC mismatch in {kind.decode("ascii")}')
        if kind == b'IHDR':
            if width:
                raise InvalidPNG('duplicate IHDR')
            width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            if not width or not height or width * height > MAX_PIXELS:
                raise InvalidPNG('dimensions exceed pixel limits')
            if (depth, color, compression, filtering, interlace) != (8, 0, 0, 0, 0):
                raise InvalidPNG('unsupported PNG profile')
            limit = (width + 1) * height
        elif kind == b'IDAT':
            if ended:
                raise InvalidPNG('nonconsecutive IDAT chunks')
            started = True
            try:
                raw.extend(inflater.decompress(payload, limit - len(raw) + 1))
            except zlib.error as exc:
                raise InvalidPNG('invalid zlib stream') from exc
            if len(raw) > limit or inflater.unconsumed_tail or inflater.unused_data:
                raise InvalidPNG('surplus compressed or inflated data')
        elif kind == b'IEND':
            if size or not started or not inflater.eof or len(raw) != limit:
                raise InvalidPNG('incomplete PNG image data')
            if stream.read(1):
                raise InvalidPNG('trailing data after IEND')
            return reconstruct(raw, width, height)
        else:
            if not kind[0] & 32:
                raise InvalidPNG(f'unsupported critical chunk {kind.decode("ascii")}')
            ended = started


def _validate_rect(rect, width, height):
    if not isinstance(rect, tuple) or len(rect) != 4 or not all(isinstance(v, int) for v in rect):
        raise ValueError('rect must be a tuple of four integers')
    left, top, right, bottom = rect
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('rect is outside the image or empty')
    if right - left > MAX_WINDOW or bottom - top > MAX_WINDOW:
        raise ValueError('rect window exceeds 64 pixels on a side')
    return left, top, right, bottom


def _rect_key(entry):
    return entry['l'], entry['t'], entry['w'], entry['h']


class _View:
    """Fixed-revision view returned by :meth:`ProofStore.view`."""

    def __init__(self, store, revision):
        self._store = store
        self._revision = revision
        self._closed = False

    @property
    def revision(self):
        return self._revision

    def read(self, rect):
        if self._closed:
            raise ValueError('view is closed')
        return self._store._read_view(self._revision, rect)

    def reusable(self, rect):
        if self._closed:
            raise ValueError('view is closed')
        return self._store._reusable(self._revision, rect)

    def close(self):
        if not self._closed:
            self._closed = True
            self._store._close_view(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ProofStore:
    """Revisioned grayscale proof persisted inside one job directory."""

    def __init__(self, directory, create, stream=None):
        self._dir = os.fspath(directory)
        self._lock = threading.RLock()
        self._views = set()
        self._fds = {}
        self._closed = False
        self._lock_fd = os.open(os.path.join(self._dir, _PREFIX + 'lock'),
                                os.O_RDWR | os.O_CREAT, 0o644)
        try:
            import fcntl
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            if create:
                self._create(stream)
            else:
                self._open()
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        except BaseException:
            self._close_fds()
            os.close(self._lock_fd)
            raise

    # ------------------------------------------------------------------ open
    @classmethod
    def create(cls, directory, stream):
        """Create revision 0 in an empty directory from a whole-image PNG."""
        path = os.fspath(directory)
        if not os.path.isdir(path):
            raise FileNotFoundError(f'no such directory: {path}')
        if os.listdir(path):
            raise ValueError('job directory must be empty')
        return cls(path, True, stream)

    @classmethod
    def open(cls, directory):
        """Reopen an existing proof job."""
        return cls(os.fspath(directory), False)

    def _create(self, stream):
        raster = decode(stream)
        if raster.width > MAX_SIDE or raster.height > MAX_SIDE:
            raise InvalidPNG('whole-image side exceeds 2048 pixels')
        self._width, self._height = raster.width, raster.height
        cur = os.path.join(self._dir, _PREFIX + 'cur')
        header = _CUR_HEADER.pack(_CUR_MAGIC, self._width, self._height, 0)
        fd = os.open(cur, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.write(fd, header)
            os.write(fd, raster.pixels)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._meta = {'w': self._width, 'h': self._height, 'rev': 0,
                      'next_id': 1, 'revs': [], 'base': []}
        self._publish_meta()
        self._open_cur()
        self._log(f'create {self._width}x{self._height} revision 0')

    def _open(self):
        with open(os.path.join(self._dir, _PREFIX + 'meta'), 'rb') as handle:
            self._meta = json.loads(handle.read())
        self._width, self._height = self._meta['w'], self._meta['h']
        self._open_cur()
        header = _CUR_HEADER.unpack(self._mm[:_CUR_HEADER.size])
        if header[0] != _CUR_MAGIC or header[1] != self._width or header[2] != self._height:
            raise InvalidPNG('proof pixel file is corrupt')
        cur_rev = header[3]
        if cur_rev != self._meta['rev']:
            # A writer died after the pixel flush but before the metadata
            # publish: roll the unfinished commit back out of the pixel file.
            self._rollback_unpublished(cur_rev)
        self._sweep_orphans()
        self._sweep_temporaries()
        self._log(f'open at revision {self._meta["rev"]}')

    def _rollback_unpublished(self, cur_rev):
        if cur_rev != self._meta['rev'] + 1:
            raise InvalidPNG('proof job was left mid-publish')
        target = None
        for name in os.listdir(self._dir):
            if len(name) > 6 and name[:6] == _PREFIX and name[6] == 'd':
                suffix = name[7:]
                if suffix.isdigit():
                    target = int(suffix) if target is None else max(target, int(suffix))
        if target is None:
            raise InvalidPNG('proof job was left mid-publish without a delta')
        rev, left, top, win_w, win_h, payload = self._read_record(target)
        if rev != cur_rev:
            raise InvalidPNG('proof job was left mid-publish with a stale delta')
        old_pixels = payload[:len(payload) // 2]
        self._write_current_window(left, top, win_w, win_h, old_pixels)
        self._mm[:_CUR_HEADER.size] = _CUR_HEADER.pack(
            _CUR_MAGIC, self._width, self._height, self._meta['rev'])
        self._mm.flush()
        self._discard_record(target)

    def _open_cur(self):
        fd = os.open(os.path.join(self._dir, _PREFIX + 'cur'), os.O_RDWR)
        self._cur_fd = fd
        self._mm = mmap.mmap(fd, 0)
        self._pixel_offset = _CUR_HEADER.size

    def _sweep_temporaries(self):
        for name in os.listdir(self._dir):
            if name.startswith(_PREFIX + 'tmp'):
                try:
                    os.unlink(os.path.join(self._dir, name))
                except FileNotFoundError:
                    pass

    def _sweep_orphans(self):
        """Remove record files the published metadata no longer references."""
        referenced = {entry['id'] for entry in self._meta['revs']
                      if entry.get('id') is not None}
        referenced.update(entry['id'] for entry in self._meta['base'])
        for name in os.listdir(self._dir):
            if len(name) > 6 and name[:6] == _PREFIX and name[6] in 'db':
                suffix = name[7:]
                if suffix.isdigit() and int(suffix) not in referenced:
                    try:
                        os.unlink(os.path.join(self._dir, name))
                    except FileNotFoundError:
                        pass

    # ------------------------------------------------------------- publishing
    def _refresh_meta(self):
        """Adopt metadata published by another process, if it advanced.

        The job allows one writer at a time but separate reader processes;
        a long-lived instance must therefore observe revisions committed by
        a short-lived writer process before starting its own operation.
        """
        path = os.path.join(self._dir, _PREFIX + 'meta')
        try:
            with open(path, 'rb') as handle:
                disk = json.loads(handle.read())
        except FileNotFoundError:
            return
        if disk['rev'] > self._meta['rev']:
            self._meta = disk

    @property
    def revision(self):
        with self._lock:
            self._refresh_meta()
            return self._meta['rev']

    def apply(self, rect, stream, *, before_publish=None):
        """Replace the grayscale values inside ``rect``; return the new rev."""
        with self._lock:
            self._require_open()
            self._refresh_meta()
            left, top, right, bottom = _validate_rect(rect, self._width, self._height)
            raster = decode(stream)
            win_w, win_h = right - left, bottom - top
            if (raster.width, raster.height) != (win_w, win_h):
                raise ValueError('PNG dimensions do not match the rect window')
            new_rev = self._meta['rev'] + 1
            if new_rev > MAX_REVISIONS:
                raise RuntimeError(f'job is limited to {MAX_REVISIONS} committed revisions')
            old_pixels = self._current_window(left, top, win_w, win_h)
            new_pixels = raster.pixels
            changed = old_pixels != new_pixels
            record_id = self._meta['next_id']
            self._meta['next_id'] += 1
            payload = old_pixels + new_pixels
            header = _REC_HEADER.pack(new_rev, len(payload),
                                      zlib.crc32(payload) & 0xffffffff,
                                      left, top, win_w, win_h)
            tmp = os.path.join(self._dir, f'{_PREFIX}tmp{record_id}')
            delta = os.path.join(self._dir, f'{_PREFIX}d{record_id}')
            tmp_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(tmp_fd, header)
                os.write(tmp_fd, payload)
                os.fsync(tmp_fd)
            finally:
                os.close(tmp_fd)
            try:
                if before_publish is not None:
                    before_publish()
                os.rename(tmp, delta)
                self._write_current_window(left, top, win_w, win_h, new_pixels)
                self._mm[:_CUR_HEADER.size] = _CUR_HEADER.pack(
                    _CUR_MAGIC, self._width, self._height, new_rev)
                self._mm.flush()
                self._meta['rev'] = new_rev
                self._meta['revs'].append({
                    'rev': new_rev, 'l': left, 't': top, 'w': win_w, 'h': win_h,
                    'changed': changed, 'id': record_id,
                    'crc': zlib.crc32(payload) & 0xffffffff})
                self._publish_meta()
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
            self._log(f'commit {new_rev} rect=({left},{top},{right},{bottom}) '
                      f'changed={int(changed)} id={record_id}')
            return new_rev

    def _reap_deltas(self):
        """Delete delta files already covered by baselines for open views.

        Deltas are only reclaimed when their history is no longer reachable:
        either a baseline pins the same bytes for every open view, or every
        open view is already at or above the commit. Reaping happens on view
        close and compaction, never as part of a commit, so crash rollback and
        late-opened fallback reads always find the records they need.
        """
        open_revs = {view.revision for view in self._views}
        baselines = {}
        for entry in self._meta['base']:
            baselines.setdefault((_rect_key(entry), entry['rev']), entry['id'])
        for entry in list(self._meta['revs']):
            key = _rect_key(entry)
            if all(pin >= entry['rev'] or (key, pin) in baselines for pin in open_revs):
                self._discard_record(entry['id'])
                entry['id'] = None

    def _write_record(self, record_id, kind, rev, left, top, win_w, win_h, payload, crc):
        path = os.path.join(self._dir, f'{_PREFIX}{kind}{record_id}')
        tmp = os.path.join(self._dir, f'{_PREFIX}tmp{record_id}')
        header = _REC_HEADER.pack(rev, len(payload), crc, left, top, win_w, win_h)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.write(fd, header)
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp, path)

    def _discard_record(self, record_id):
        if record_id is None:
            return
        self._fds.pop(record_id, None)
        for kind in ('d', 'b'):
            try:
                os.unlink(os.path.join(self._dir, f'{_PREFIX}{kind}{record_id}'))
            except FileNotFoundError:
                continue
            else:
                return

    def _publish_meta(self):
        path = os.path.join(self._dir, _PREFIX + 'meta')
        tmp = os.path.join(self._dir, _PREFIX + 'tmpmeta')
        data = json.dumps(self._meta, separators=(',', ':')).encode('ascii')
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp, path)
        dir_fd = os.open(self._dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def _log(self, message):
        with open(os.path.join(self._dir, _PREFIX + 'log'), 'ab') as handle:
            handle.write(message.encode('ascii') + b'\n')
            handle.flush()
            os.fsync(handle.fileno())

    # ------------------------------------------------------------------ pixels
    def _current_window(self, left, top, win_w, win_h):
        start = self._pixel_offset + top * self._width + left
        row = self._width
        pieces = []
        for y in range(win_h):
            offset = start + y * row
            pieces.append(bytes(self._mm[offset:offset + win_w]))
        return b''.join(pieces)

    def _write_current_window(self, left, top, win_w, win_h, pixels):
        start = self._pixel_offset + top * self._width + left
        for y in range(win_h):
            offset = start + y * self._width
            self._mm[offset:offset + win_w] = pixels[y * win_w:(y + 1) * win_w]

    def _record_fd(self, record_id):
        fd = self._fds.get(record_id)
        if fd is None:
            for kind in ('d', 'b'):
                path = os.path.join(self._dir, f'{_PREFIX}{kind}{record_id}')
                if os.path.exists(path):
                    fd = os.open(path, os.O_RDONLY)
                    self._fds[record_id] = fd
                    break
            if fd is None:
                raise InvalidPNG(f'proof record {record_id} is missing')
        return fd

    def _read_record(self, record_id):
        fd = self._record_fd(record_id)
        header = os.pread(fd, _REC_HEADER.size, 0)
        rev, size, crc, left, top, win_w, win_h = _REC_HEADER.unpack(header)
        payload = os.pread(fd, size, _REC_HEADER.size)
        if len(payload) != size or (zlib.crc32(payload) & 0xffffffff) != crc:
            raise InvalidPNG(f'proof record {record_id} is corrupt')
        return rev, left, top, win_w, win_h, payload

    def _read_view(self, pin_rev, rect):
        with self._lock:
            self._require_open()
            left, top, right, bottom = _validate_rect(rect, self._width, self._height)
            return self._read_view_locked(pin_rev, left, top, right, bottom)

    def _read_view_locked(self, pin_rev, left, top, right, bottom):
        win_w, win_h = right - left, bottom - top
        out = bytearray(self._current_window(left, top, win_w, win_h))
        commits = [entry for entry in self._meta['revs'] if entry['rev'] > pin_rev]
        intersecting = []
        for entry in commits:
            if (entry['l'] < right and entry['l'] + entry['w'] > left
                    and entry['t'] < bottom and entry['t'] + entry['h'] > top):
                intersecting.append(entry)
        if not intersecting:
            return bytes(out)
        baseline_index = {_rect_key(entry): entry
                          for entry in self._meta['base'] if entry['rev'] == pin_rev}
        rects = {}
        for entry in intersecting:
            rects.setdefault(_rect_key(entry), entry)
        if all(key in baseline_index for key in rects):
            # Deltas were compacted away: reconstruct pixel by pixel from the
            # pinned baselines, resolving overlaps by the same first-covering
            # rule used for the delta chain.
            return self._rebuild_from_baselines(
                out, pin_rev, left, top, right, bottom, win_w, intersecting,
                baseline_index)
        return self._rebuild_by_zones(out, pin_rev, left, top, right, bottom,
                                      win_w, win_h, intersecting)

    def _rebuild_from_baselines(self, out, pin_rev, left, top, right, bottom,
                                win_w, intersecting, baseline_index):
        ordered = sorted(intersecting, key=lambda item: item['rev'])
        cache = {}

        def baseline_bytes(key):
            if key not in cache:
                _, _, _, _, _, payload = self._read_record(baseline_index[key]['id'])
                cache[key] = payload
            return cache[key]

        for y in range(top, bottom):
            for x in range(left, right):
                source = None
                for entry in ordered:
                    if (entry['l'] <= x < entry['l'] + entry['w']
                            and entry['t'] <= y < entry['t'] + entry['h']):
                        source = entry
                        break
                if source is None:
                    continue
                key = _rect_key(source)
                pixels = baseline_bytes(key)
                out[(y - top) * win_w + (x - left)] = pixels[
                    (y - source['t']) * source['w'] + (x - source['l'])]
        return bytes(out)

    def _rebuild_by_zones(self, out, pin_rev, left, top, right, bottom,
                          win_w, win_h, intersecting):
        ordered = sorted(intersecting, key=lambda item: item['rev'])
        record_cache = {}

        def source_bytes(entry):
            record_id = entry['id']
            if record_id is None:
                raise InvalidPNG('proof history was compacted away')
            if record_id not in record_cache:
                _, _, _, _, _, payload = self._read_record(record_id)
                record_cache[record_id] = payload[:len(payload) // 2]
            return record_cache[record_id]

        for y in range(top, bottom):
            for x in range(left, right):
                # The first commit after the pinned revision that covers this
                # pixel stored the pixel's pinned-revision value in its old
                # bytes; later commits are irrelevant for the pinned state.
                source = None
                for entry in ordered:
                    if (entry['l'] <= x < entry['l'] + entry['w']
                            and entry['t'] <= y < entry['t'] + entry['h']):
                        source = entry
                        break
                if source is None:
                    continue
                old = source_bytes(source)
                out[(y - top) * win_w + (x - left)] = old[
                    (y - source['t']) * source['w'] + (x - source['l'])]
        return bytes(out)
    def _reusable(self, pin_rev, rect):
        with self._lock:
            self._require_open()
            left, top, right, bottom = _validate_rect(rect, self._width, self._height)
            current = self._meta['rev']
            for entry in self._meta['revs']:
                if not (pin_rev < entry['rev'] <= current) or not entry['changed']:
                    continue
                if (entry['l'] < right and entry['l'] + entry['w'] > left
                        and entry['t'] < bottom and entry['t'] + entry['h'] > top):
                    return False
            return True

    # ------------------------------------------------------------------- views
    def view(self):
        with self._lock:
            self._require_open()
            self._refresh_meta()
            view = _View(self, self._meta['rev'])
            self._views.add(view)
            return view

    def _close_view(self, view):
        with self._lock:
            self._views.discard(view)
            pin = view.revision
            if not any(other.revision == pin for other in self._views):
                for entry in list(self._meta['base']):
                    if entry['rev'] == pin:
                        self._discard_record(entry['id'])
                self._meta['base'] = [entry for entry in self._meta['base']
                                      if entry['rev'] != pin]
                self._reap_deltas()
                self._publish_meta()

    # ----------------------------------------------------------------- compact
    def compact(self):
        """Reclaim historical bytes without disturbing open views."""
        with self._lock:
            self._require_open()
            self._refresh_meta()
            open_revs = {view.revision for view in self._views}
            rects_seen = {}
            for entry in self._meta['revs']:
                rects_seen.setdefault(_rect_key(entry), []).append(entry)
            existing = {(b['l'], b['t'], b['w'], b['h'], b['rev']): b
                        for b in self._meta['base']}
            added = []
            for pin in open_revs:
                for key, entries in rects_seen.items():
                    if not any(entry['rev'] > pin for entry in entries):
                        continue
                    sig = key + (pin,)
                    if sig in existing:
                        continue
                    rl, rt, rw, rh = key
                    pixels = self._read_view_locked(pin, rl, rt, rl + rw, rt + rh)
                    record_id = self._meta['next_id']
                    self._meta['next_id'] += 1
                    crc = zlib.crc32(pixels) & 0xffffffff
                    self._write_record(record_id, 'b', pin, rl, rt, rw, rh, pixels, crc)
                    record = {'id': record_id, 'rev': pin, 'l': rl, 't': rt,
                              'w': rw, 'h': rh, 'crc': crc}
                    added.append(record)
                    existing[sig] = record
            self._meta['base'].extend(added)
            for entry in self._meta['revs']:
                self._discard_record(entry['id'])
                entry['id'] = None
            for entry in list(self._meta['base']):
                if entry['rev'] not in open_revs:
                    self._discard_record(entry['id'])
            self._meta['base'] = [entry for entry in self._meta['base']
                                  if entry['rev'] in open_revs]
            self._publish_meta()
            self._sweep_temporaries()
            self._log(f'compact at revision {self._meta["rev"]}')

    # ------------------------------------------------------------------- close
    def _require_open(self):
        if self._closed:
            raise ValueError('proof store is closed')

    def _close_fds(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        mm = getattr(self, '_mm', None)
        if mm is not None:
            mm.close()
            self._mm = None
        if getattr(self, '_cur_fd', None) is not None:
            os.close(self._cur_fd)
            self._cur_fd = None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_fds()
            os.close(self._lock_fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
