"""Decode raw grayscale samples and manage revisioned print-proof windows.

The decoder part keeps its original contract: ``decode(stream)`` parses one
non-interlaced 8-bit grayscale PNG and returns a :class:`Raster`.

On top of it, :class:`ProofStore` manages a whole proof inside a job
directory.  Revisions are published atomically through a JSON metadata file;
the full-size pixel file is memory mapped and mutated in place while small
per-window records (deltas and view baselines) hold historical bytes.
"""
from dataclasses import dataclass
import bisect
import contextlib
import hashlib
import json
import mmap
import os
import re
import stat
import struct
import tempfile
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


class Uncuttable(ValueError):
    """The pieces are valid but no slot-bounded pickup sequence exists."""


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


# ---------------------------------------------------------------------------
# Bounded Classic TIFF reel delivery
# ---------------------------------------------------------------------------

TIFF_MAX_SOURCE = 64 * 1024 * 1024
TIFF_MAX_FACES = 32
TIFF_MAX_IFD_ENTRIES = 32
TIFF_MAX_TIFF_SIDE = 2048
TIFF_MAX_ROWS_PER_STRIP = 64
TIFF_MAX_STRIP_BYTES = 136 * 1024
TIFF_READ_CHUNK = 64 * 1024

TIFF_TAG_WIDTH = 256
TIFF_TAG_LENGTH = 257
TIFF_TAG_BITS_PER_SAMPLE = 258
TIFF_TAG_COMPRESSION = 259
TIFF_TAG_PHOTOMETRIC = 262
TIFF_TAG_ORIENTATION = 274
TIFF_TAG_SAMPLES_PER_PIXEL = 277
TIFF_TAG_ROWS_PER_STRIP = 278
TIFF_TAG_STRIP_OFFSETS = 273
TIFF_TAG_STRIP_BYTE_COUNTS = 279
TIFF_TAG_PAGE_NUMBER = 297
TIFF_TAG_PREDICTOR = 317
TIFF_TAG_SAMPLE_FORMAT = 339
TIFF_TAG_PLANAR_CONFIGURATION = 284

_TIFF_TYPE_SIZES = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    6: 1,   # SBYTE
    7: 1,   # UNDEFINED
    8: 2,   # SSHORT
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
}


class InvalidTIFF(ValueError):
    """A TIFF directory, profile, page, or strip failed validation."""

    def __init__(self, message='invalid TIFF', *, code='directory',
                 page=None, strip=None):
        super().__init__(message)
        self.code = code
        self.page = page
        self.strip = strip


@dataclass(frozen=True)
class _IFDEntry:
    tag: int
    type: int
    count: int
    value: bytes

    @property
    def data_size(self):
        size = _TIFF_TYPE_SIZES.get(self.type)
        return None if size is None else size * self.count

    def value_offset(self, endian):
        return struct.unpack(endian + 'I', self.value)[0]


@dataclass
class _PageRecord:
    number: int
    total: int
    ifd_offset: int
    endian: str
    entries: tuple
    by_tag: dict
    profile: object = None


@dataclass(frozen=True)
class _Profile:
    width: int
    height: int
    rows_per_strip: int
    compression: int
    orientation: int
    predictor: int
    offsets: tuple
    byte_counts: tuple
    strip_count: int

    @property
    def corrected_width(self):
        return self.height if self.orientation == 6 else self.width

    @property
    def corrected_height(self):
        return self.width if self.orientation == 6 else self.height


class _ScratchPlane:
    """A corrected grayscale plane kept outside the Python heap."""

    __slots__ = ('path', 'fd', 'mmap', 'width', 'height', 'orientation',
                 'corrected_width', 'corrected_height', '_closed')

    def __init__(self, scratch, page_number, width, height, orientation):
        fd, path = tempfile.mkstemp(
            prefix='proof-tiff-', suffix=f'-page{page_number}.raw', dir=scratch)
        self.path = path
        self.fd = fd
        self.mmap = None
        self.width = width
        self.height = height
        self.orientation = orientation
        self.corrected_width = height if orientation == 6 else width
        self.corrected_height = width if orientation == 6 else height
        self._closed = False
        try:
            os.ftruncate(fd, width * height)
            self.mmap = mmap.mmap(fd, width * height, access=mmap.ACCESS_WRITE)
        except BaseException:
            self.close()
            raise

    def write_strip(self, strip_index, first_row, row_count, samples):
        plane = self.mmap
        if self.orientation == 1:
            start = first_row * self.width
            end = start + row_count * self.width
            plane[start:end] = samples
            return

        # Orientation 6 is the stored raster rotated 90 degrees clockwise.
        # Stored (x, y) becomes corrected (row=x, column=height-1-y).  A strip
        # contributes one reversed run to every corrected row.
        width = self.width
        height = self.height
        column_start = height - (first_row + row_count)
        column = bytearray(row_count)
        row_starts = [row * width for row in range(row_count)]
        for x in range(width):
            # The destination run is in reverse stored-row order.  Reuse one
            # small buffer instead of allocating a bytes object per column.
            for position, source_row in enumerate(range(row_count - 1, -1, -1)):
                column[position] = samples[row_starts[source_row] + x]
            destination = x * height + column_start
            plane[destination:destination + row_count] = column

    def row_bytes(self, row):
        start = row * self.corrected_width
        return bytes(self.mmap[start:start + self.corrected_width])

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.mmap is not None:
            self.mmap.close()
            self.mmap = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class _StripIntervalIndex:
    """Sorted one-dimensional index for strip-range overlap queries."""

    __slots__ = ('ranges', 'starts', 'by_identity', 'prefix_max_index')

    def __init__(self, ranges):
        # Zero-length declared ranges are themselves invalid and are reported
        # when their own strip is validated; they cannot overlap byte ranges.
        self.ranges = sorted(
            [item for item in ranges if item[1] > 0],
            key=lambda item: (item[0], item[1], item[2], item[3]))
        self.starts = [item[0] for item in self.ranges]
        self.by_identity = {
            (page, strip): index
            for index, (_offset, _count, page, strip) in enumerate(self.ranges)
        }
        prefix_max_index = []
        best_index = -1
        best_end = -1
        for index, (offset, count, _page, _strip) in enumerate(self.ranges):
            end = offset + count
            if end > best_end:
                best_end = end
                best_index = index
            prefix_max_index.append(best_index)
        self.prefix_max_index = prefix_max_index

    def overlapping_other(self, page, strip, start, end):
        position = self.by_identity.get((page, strip))
        if position is None:
            return None
        left = bisect.bisect_left(self.starts, start)
        right = bisect.bisect_right(self.starts, start)

        # Another interval beginning at the same offset.
        if right - left > 1:
            other_position = left if position != left else left + 1
            return self.ranges[other_position]

        # Intervals beginning earlier can overlap only if their end passes
        # this interval's start; the prefix maximum finds one in O(1).
        if left > 0:
            earlier_max = self.prefix_max_index[left - 1]
            other_offset, other_count, _page, _strip = self.ranges[earlier_max]
            if other_offset + other_count > start:
                return self.ranges[earlier_max]

        # The first later start is the only candidate needed by start order.
        if right < len(self.ranges) and self.ranges[right][0] < end:
            return self.ranges[right]
        return None


class TIFFReel:
    """Read and deliver a bounded multi-face Classic TIFF scan reel.

    The source is a random-access callable ``read_at(offset, count)`` and
    ``length`` is the stable source length.  Directory metadata is parsed in
    the constructor; strip pixels are only read by :meth:`check` and
    :meth:`deliver`.
    """

    def __init__(self, read_at, length, scratch):
        if not callable(read_at) and hasattr(read_at, 'read_at'):
            read_at = read_at.read_at
        self._read_at = read_at
        self.length = int(length)
        if self.length < 0:
            raise ValueError('TIFF source length must be non-negative')
        self._scratch = os.fspath(scratch)
        os.makedirs(self._scratch, exist_ok=True)

        pages, protected = self._parse_directories()
        pages.sort(key=lambda page: page.number)
        self._pages = tuple(pages)
        self.pages = tuple(page.number for page in self._pages)
        self._page_by_number = {page.number: page for page in self._pages}
        self._page_total = self._pages[0].total if self._pages else 0
        self._protected_intervals = tuple(protected)
        self._profile_cache = {}
        self._strip_array_cache = {}

    # ------------------------------------------------------------- source I/O
    def _read_exact(self, offset, size):
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise InvalidTIFF('invalid TIFF offset', code='directory')
        if not isinstance(size, int) or size < 0:
            raise InvalidTIFF('invalid TIFF read size', code='directory')
        result = bytearray()
        position = offset
        while len(result) < size:
            wanted = min(size - len(result), TIFF_READ_CHUNK)
            part = self._read_at(position, wanted)
            if not part:
                raise InvalidTIFF(
                    f'truncated TIFF at offset {position}', code='directory')
            if len(part) > wanted:
                part = part[:wanted]
            result.extend(part)
            position += len(part)
        return bytes(result)

    def _read_strip_bytes(self, page_number, strip_index, offset, count):
        try:
            return self._read_exact(offset, count)
        except InvalidTIFF as exc:
            raise InvalidTIFF(
                f'strip {strip_index} is truncated',
                code='strip_data', page=page_number, strip=strip_index) from exc

    # ----------------------------------------------------------- directories
    def _directory_error(self, message):
        raise InvalidTIFF(message, code='directory')

    def _parse_directories(self):
        header = self._read_exact(0, 8)
        if header[:2] == b'II':
            endian = '<'
        elif header[:2] == b'MM':
            endian = '>'
        else:
            self._directory_error('bad TIFF header signature')

        magic, = struct.unpack(endian + 'H', header[2:4])
        if magic != 42:
            self._directory_error('bad TIFF magic number')
        first_ifd, = struct.unpack(endian + 'I', header[4:8])
        if first_ifd == 0 or first_ifd < 8:
            self._directory_error('invalid first IFD offset')

        pages = []
        protected = [(0, 8)]
        seen_offsets = set()
        ifd_offset = first_ifd

        while ifd_offset != 0:
            if ifd_offset in seen_offsets:
                self._directory_error('cyclic TIFF IFD chain')
            seen_offsets.add(ifd_offset)

            count_bytes = self._read_exact(ifd_offset, 2)
            entry_count, = struct.unpack(endian + 'H', count_bytes)
            if not 1 <= entry_count <= TIFF_MAX_IFD_ENTRIES:
                self._directory_error('IFD entry count is out of range')

            block_size = 2 + 12 * entry_count + 4
            block = self._read_exact(ifd_offset, block_size)
            protected.append((ifd_offset, ifd_offset + block_size))

            entries = []
            tags_seen = set()
            for index in range(entry_count):
                base = 2 + index * 12
                tag, field_type, field_count = struct.unpack_from(
                    endian + 'HHI', block, base)
                value = block[base + 8:base + 12]
                if tag in tags_seen:
                    self._directory_error(f'duplicate IFD tag {tag}')
                tags_seen.add(tag)
                entry = _IFDEntry(tag, field_type, field_count, value)
                entries.append(entry)

                data_size = entry.data_size
                if data_size is not None and data_size > 4:
                    value_offset = entry.value_offset(endian)
                    if value_offset + data_size > self.length:
                        self._directory_error(
                            f'IFD tag {tag} value is truncated')
                    protected.append(
                        (value_offset, value_offset + data_size))

            next_offset, = struct.unpack_from(
                endian + 'I', block, 2 + 12 * entry_count)

            page_entries = {entry.tag: entry for entry in entries}
            page_entry = page_entries.get(TIFF_TAG_PAGE_NUMBER)
            if page_entry is None or page_entry.type != 3 or page_entry.count != 2:
                self._directory_error('missing or invalid PageNumber tag')
            page_number, page_total = struct.unpack(
                endian + 'HH', page_entry.value)
            if not 2 <= page_total <= TIFF_MAX_FACES or page_total % 2:
                self._directory_error('PageNumber total must be an even 2..32')
            if page_number >= page_total:
                self._directory_error('PageNumber page is outside its total')
            if any(page.number == page_number for page in pages):
                self._directory_error(f'duplicate PageNumber {page_number}')
            if pages and pages[0].total != page_total:
                self._directory_error('PageNumber totals are inconsistent')

            pages.append(_PageRecord(
                number=page_number,
                total=page_total,
                ifd_offset=ifd_offset,
                endian=endian,
                entries=tuple(entries),
                by_tag=page_entries))

            if next_offset == 0:
                break
            if next_offset in seen_offsets:
                self._directory_error('cyclic TIFF IFD chain')
            ifd_offset = next_offset

        if not 2 <= len(pages) <= TIFF_MAX_FACES or len(pages) % 2:
            self._directory_error(
                'TIFF reel must contain an even number of 2..32 faces')
        return pages, protected

    # -------------------------------------------------------------- profiles
    def _profile_error(self, page, message):
        raise InvalidTIFF(
            f'unsupported TIFF profile for page {page.number}: {message}',
            code='profile', page=page.number)

    def _scalar_tag(self, page, tag, *, allowed_types=(3,), default=None):
        entry = page.by_tag.get(tag)
        if entry is None:
            if default is not None:
                return default
            self._profile_error(page, f'missing tag {tag}')
        if entry.count != 1 or entry.type not in allowed_types:
            self._profile_error(page, f'tag {tag} has an unsupported field')
        if entry.type == 3:
            return struct.unpack(page.endian + 'H', entry.value[:2])[0]
        if entry.type == 4:
            return struct.unpack(page.endian + 'I', entry.value)[0]
        if entry.type == 1:
            return entry.value[0]
        self._profile_error(page, f'tag {tag} has an unsupported type')

    def _integer_array(self, page, tag):
        entry = page.by_tag.get(tag)
        if entry is None:
            self._profile_error(page, f'missing tag {tag}')
        if entry.type == 3:
            item_size = 2
        elif entry.type == 4:
            item_size = 4
        else:
            self._profile_error(page, f'tag {tag} must be SHORT or LONG array')

        data_size = entry.count * item_size
        if data_size <= 4:
            data = entry.value[:data_size]
        else:
            offset = entry.value_offset(page.endian)
            try:
                data = self._read_exact(offset, data_size)
            except InvalidTIFF as exc:
                if exc.code == 'directory':
                    self._profile_error(
                        page, f'tag {tag} value array is unreadable')
                raise
        if len(data) != data_size:
            self._profile_error(page, f'tag {tag} array is truncated')
        return tuple(struct.unpack(
            page.endian + ('H' if entry.type == 3 else 'I') * entry.count,
            data))

    def _strip_arrays(self, page):
        cached = self._strip_array_cache.get(page.number)
        if cached is not None:
            return cached
        offsets = self._integer_array(page, TIFF_TAG_STRIP_OFFSETS)
        byte_counts = self._integer_array(page, TIFF_TAG_STRIP_BYTE_COUNTS)
        cached = (offsets, byte_counts)
        self._strip_array_cache[page.number] = cached
        return cached

    def _profile(self, page):
        cached = self._profile_cache.get(page.number)
        if cached is not None:
            return cached

        width = self._scalar_tag(
            page, TIFF_TAG_WIDTH, allowed_types=(3, 4))
        height = self._scalar_tag(
            page, TIFF_TAG_LENGTH, allowed_types=(3, 4))
        if not 1 <= width <= TIFF_MAX_TIFF_SIDE:
            self._profile_error(page, 'width must be 1..2048')
        if not 1 <= height <= TIFF_MAX_TIFF_SIDE:
            self._profile_error(page, 'height must be 1..2048')

        bits = self._scalar_tag(page, TIFF_TAG_BITS_PER_SAMPLE)
        if bits != 8:
            self._profile_error(page, 'only 8-bit samples are supported')
        photometric = self._scalar_tag(page, TIFF_TAG_PHOTOMETRIC)
        if photometric != 1:
            self._profile_error(page, 'only PhotometricInterpretation=1')
        samples_per_pixel = self._scalar_tag(page, TIFF_TAG_SAMPLES_PER_PIXEL)
        if samples_per_pixel != 1:
            self._profile_error(page, 'only single-channel strips are supported')
        rows_per_strip = self._scalar_tag(
            page, TIFF_TAG_ROWS_PER_STRIP, allowed_types=(3, 4))
        if not 1 <= rows_per_strip <= TIFF_MAX_ROWS_PER_STRIP:
            self._profile_error(page, 'RowsPerStrip must be 1..64')

        compression = self._scalar_tag(page, TIFF_TAG_COMPRESSION)
        if compression not in (1, 8):
            self._profile_error(page, 'only compression 1 or 8 is supported')
        orientation = self._scalar_tag(
            page, TIFF_TAG_ORIENTATION, default=1)
        if orientation not in (1, 6):
            self._profile_error(page, 'only Orientation 1 or 6 is supported')
        predictor = self._scalar_tag(
            page, TIFF_TAG_PREDICTOR, default=1)
        if predictor != 1:
            self._profile_error(page, 'only Predictor default or 1 is supported')
        sample_format = self._scalar_tag(
            page, TIFF_TAG_SAMPLE_FORMAT, default=1)
        if sample_format != 1:
            self._profile_error(page, 'only unsigned integer samples are supported')
        planar_configuration = self._scalar_tag(
            page, TIFF_TAG_PLANAR_CONFIGURATION, default=1)
        if planar_configuration != 1:
            self._profile_error(page, 'only chunky single-plane samples are supported')

        offsets, byte_counts = self._strip_arrays(page)
        strip_count = (height + rows_per_strip - 1) // rows_per_strip
        if len(offsets) != strip_count or len(byte_counts) != strip_count:
            self._profile_error(page, 'strip array count does not match geometry')

        profile = _Profile(
            width=width,
            height=height,
            rows_per_strip=rows_per_strip,
            compression=compression,
            orientation=orientation,
            predictor=predictor,
            offsets=offsets,
            byte_counts=byte_counts,
            strip_count=strip_count)
        self._profile_cache[page.number] = profile
        return profile

    def _all_strip_ranges(self):
        ranges = []
        for page in self._pages:
            try:
                offsets, byte_counts = self._strip_arrays(page)
            except InvalidTIFF:
                # A non-selected face with unreadable arrays cannot contribute
                # a usable conflict interval.
                continue
            for strip_index, (offset, count) in enumerate(
                    zip(offsets, byte_counts)):
                ranges.append((offset, count, page.number, strip_index))
        return tuple(ranges)

    def _check_strip_range(self, page_number, strip_index, offset, count,
                           strip_index_index):
        end = offset + count
        if count > TIFF_MAX_STRIP_BYTES:
            raise InvalidTIFF(
                f'strip {strip_index} exceeds 136 KiB',
                code='strip_data', page=page_number, strip=strip_index)
        if end > self.length:
            raise InvalidTIFF(
                f'strip {strip_index} extends beyond the source',
                code='strip_data', page=page_number, strip=strip_index)

        for start, interval_end in self._protected_intervals:
            if offset < interval_end and start < end:
                raise InvalidTIFF(
                    f'strip {strip_index} overlaps a header, directory, '
                    'or field-value interval',
                    code='strip_data', page=page_number, strip=strip_index)

        other = strip_index_index.overlapping_other(
            page_number, strip_index, offset, end)
        if other is not None:
            _other_offset, _other_count, other_page, other_strip = other
            raise InvalidTIFF(
                f'strip {strip_index} overlaps strip '
                f'{other_strip} of page {other_page}',
                code='strip_data', page=page_number, strip=strip_index)

    @staticmethod
    def _decode_strip(blob, expected_samples, compression, page_number,
                      strip_index):
        if compression == 1:
            if len(blob) != expected_samples:
                raise InvalidTIFF(
                    f'strip {strip_index} has the wrong sample count',
                    code='strip_data', page=page_number, strip=strip_index)
            return blob

        decompressor = zlib.decompressobj()
        try:
            raw = decompressor.decompress(blob, expected_samples)
            if decompressor.unconsumed_tail:
                raise InvalidTIFF(
                    f'strip {strip_index} contains too many samples',
                    code='strip_data', page=page_number, strip=strip_index)
            trailing = decompressor.flush()
        except zlib.error as exc:
            raise InvalidTIFF(
                f'strip {strip_index} has an invalid zlib stream or checksum',
                code='strip_data', page=page_number, strip=strip_index) from exc

        if (not decompressor.eof or decompressor.unused_data or
                decompressor.unconsumed_tail or trailing or
                len(raw) != expected_samples):
            raise InvalidTIFF(
                f'strip {strip_index} does not contain one complete zlib '
                'stream with the exact sample count',
                code='strip_data', page=page_number, strip=strip_index)
        return raw

    def _load_face(self, page_number, *, spill):
        page = self._page_by_number.get(page_number)
        if page is None:
            raise InvalidTIFF(
                f'missing TIFF page {page_number}',
                code='missing_face', page=page_number)
        profile = self._profile(page)
        strip_interval_index = _StripIntervalIndex(self._all_strip_ranges())
        plane = None
        if spill:
            plane = _ScratchPlane(
                self._scratch, page_number, profile.width, profile.height,
                profile.orientation)
        try:
            for strip_index in range(profile.strip_count):
                first_row = strip_index * profile.rows_per_strip
                row_count = min(profile.rows_per_strip, profile.height - first_row)
                expected_samples = profile.width * row_count
                offset = profile.offsets[strip_index]
                byte_count = profile.byte_counts[strip_index]

                self._check_strip_range(
                    page_number, strip_index, offset, byte_count,
                    strip_interval_index)
                blob = self._read_strip_bytes(
                    page_number, strip_index, offset, byte_count)
                samples = self._decode_strip(
                    blob, expected_samples, profile.compression,
                    page_number, strip_index)
                if len(samples) != expected_samples:
                    raise InvalidTIFF(
                        f'strip {strip_index} has the wrong sample count',
                        code='strip_data', page=page_number,
                        strip=strip_index)
                if plane is not None:
                    plane.write_strip(strip_index, first_row, row_count, samples)
            return profile, plane
        except BaseException:
            if plane is not None:
                plane.close()
            raise

    # --------------------------------------------------------------- public
    def check(self, page):
        """Validate every strip of one zero-based PageNumber.

        Returns the corrected ``(width, height)``.  No pixel plane is retained
        after the call.
        """
        profile, _plane = self._load_face(page, spill=False)
        return profile.corrected_width, profile.corrected_height

    def deliver(self, sheet, emit):
        """Deliver one zero-based paper as paired corrected grayscale rows."""
        if isinstance(sheet, bool) or not isinstance(sheet, int):
            raise TypeError('sheet must be an integer')
        sheet_count = self._page_total // 2
        if sheet < 0 or sheet >= sheet_count:
            raise ValueError(f'sheet {sheet} is outside the reel')

        front_page = 2 * sheet
        back_page = front_page + 1

        with contextlib.ExitStack() as stack:
            front_profile, front_plane = self._load_face(
                front_page, spill=True)
            stack.callback(front_plane.close)
            back_profile, back_plane = self._load_face(
                back_page, spill=True)
            stack.callback(back_plane.close)

            if (front_profile.corrected_width != back_profile.corrected_width or
                    front_profile.corrected_height != back_profile.corrected_height):
                raise InvalidTIFF(
                    'front and back corrected dimensions differ',
                    code='shape', page=back_page)

            width = front_profile.corrected_width
            height = front_profile.corrected_height
            for row in range(height):
                emit(row, front_plane.row_bytes(row), back_plane.row_bytes(row))
            return width, height


# ---------------------------------------------------------------------------
# Durable continuous-feed press queue
# ---------------------------------------------------------------------------

PRESS_MAGIC = 'PRESSQ01'
PRESS_META_NAME = 'press.meta'
PRESS_META_TMP = 'press.tmpmeta'
PRESS_LOCK_NAME = 'press.lock'
PRESS_BAND_PREFIX = 'press.b'
PRESS_TMP_PREFIX = 'press.tmp'
# Dual-press only: per-device call serialization locks and per-job intake
# leases.  A lease file is flock(2)-locked while an operator is actively
# sending the job; the kernel releases the lock when the process dies.
PRESS_DEVLOCK_PREFIX = 'press.d.'
PRESS_LEASE_PREFIX = 'press.l.'

PRESS_MAX_JOBS = 16
PRESS_NAME_MAX = 32
PRESS_BAND_ROWS = 32
PRESS_MAX_BANDS_PER_RUN = 64
PRESS_MAX_SIDE = MAX_SIDE

PRESS_STOCK_PLAIN = 'plain'
PRESS_STOCK_COATED = 'coated'
PRESS_STOCKS = (PRESS_STOCK_PLAIN, PRESS_STOCK_COATED)

# Raw sample bytes of jobs whose rows have not yet been durably confirmed by
# the queue.  Confirmed prefixes are physically reclaimed, so this is also the
# maximum payload the directory has to hold at a stable checkpoint.
PRESS_UNCONFIRMED_LIMIT = 6 * 1024 * 1024
# Hard logical-size budget for every file (and temporary file) in the queue
# directory from create() return onwards.
PRESS_DIRECTORY_LIMIT = 65 * 100 * 1024  # 6.5 MiB

_PRESS_NAME_RE = re.compile(r'[A-Za-z0-9-]{1,%d}\Z' % PRESS_NAME_MAX)


def _valid_press_name(value):
    return isinstance(value, str) and _PRESS_NAME_RE.fullmatch(value) is not None


def _write_all(fd, data):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError('short write to queue file')
        view = view[written:]


class PressQueue:
    """Durable queue of grayscale PNG proofs for one or two paper presses.

    Jobs are submitted through :meth:`submit` as decoded raw grayscale bands
    stored inside the queue directory.  Metadata is published with an atomic
    rename; a job only becomes visible once every band file is durable and the
    metadata commit is on disk.

    A single-press queue uses :meth:`run`; a queue created with two named
    presses uses :meth:`run_on`.  In the two-press layout every durable state
    change is additionally guarded by a cross-process ``flock`` on
    ``press.lock`` and by per-job lease files, so two intake processes and two
    press processes may all work on the same directory at once.

    :meth:`run`/:meth:`run_on` reconcile the queue's durable row counters with
    the press's own ``progress`` before sending anything, so a process killed
    after the press accepted a band but before the queue recorded it resumes
    from the real press position without reprinting.
    """

    def __init__(self, directory, create, presses=None):
        self._dir = os.fspath(directory)
        if not os.path.isdir(self._dir):
            raise FileNotFoundError(f'no such queue directory: {self._dir}')
        self._lock = threading.RLock()
        self._closed = False
        self._guard_fds = {}
        self._lock_fd = os.open(
            os.path.join(self._dir, PRESS_LOCK_NAME),
            os.O_RDWR | os.O_CREAT, 0o644)
        try:
            import fcntl
            self._fcntl = fcntl
            if create:
                dual = self._validate_presses(presses)
                self._meta = {
                    'magic': PRESS_MAGIC,
                    'next_id': 1,
                    'jobs': [],
                    'dual': dual,
                }
                if dual:
                    self._meta['presses'] = list(presses)
                # Serialize creators against a concurrently opening operator.
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                self._publish_meta()
                self._sweep_temporaries()
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            else:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
                self._load_meta()
                self._recover_files()
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            # The lock is not held open between calls: _guard() takes it for
            # every critical section so independent processes on the same
            # directory are serialized while threads inside this process rely
            # on the in-process RLock.
        except BaseException:
            os.close(self._lock_fd)
            raise

    @staticmethod
    def _validate_presses(presses):
        """Return ``True`` for a legal two-press layout, ``False`` for single."""
        if presses is None:
            return False
        if (not isinstance(presses, (tuple, list)) or len(presses) != 2
                or not all(_valid_press_name(name) for name in presses)
                or presses[0] == presses[1]):
            raise ValueError(
                'presses must be two different device names of 1..32 ASCII '
                'letters, digits or hyphens')
        return True

    # ------------------------------------------------------------------ open
    @classmethod
    def create(cls, directory, *, presses=None):
        """Create a queue in an existing, empty directory.

        With ``presses`` unset (or ``None``) the queue stays single-press and
        works exactly as before.  With two distinct device names the queue
        becomes a shared two-press queue whose device identity is fixed across
        reopens; jobs then additionally carry a paper stock.
        """
        path = os.fspath(directory)
        if not os.path.isdir(path):
            raise FileNotFoundError(f'no such directory: {path}')
        if os.listdir(path):
            raise ValueError('PressQueue.create requires an empty directory')
        return cls(path, True, presses=presses)

    @classmethod
    def open(cls, directory):
        """Reopen an existing press queue, single- or two-press."""
        return cls(os.fspath(directory), False)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for fd in self._guard_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._guard_fds.clear()
            os.close(self._lock_fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _require_open(self):
        if self._closed:
            raise ValueError('press queue is closed')

    @property
    def _dual(self):
        return bool(self._meta.get('dual'))

    @contextlib.contextmanager
    def _guard(self):
        """Critical section across threads *and* local processes.

        The RLock serializes operators inside this process (and makes the
        section reentrant); the flock serializes every process that has the
        queue directory open.  Band-file ``O_EXCL`` creation and lease locks
        provide the finer-grained checks for the wait/claim races that cannot
        be covered while a :meth:`run_on` call blocks inside ``write``.
        """
        self._require_open()
        with self._lock:
            fd = self._guard_fds.setdefault(
                'global',
                os.open(os.path.join(self._dir, PRESS_LOCK_NAME),
                        os.O_RDWR | os.O_CREAT, 0o644))
            self._fcntl.flock(fd, self._fcntl.LOCK_EX)
            try:
                yield
            finally:
                self._fcntl.flock(fd, self._fcntl.LOCK_UN)

    # ------------------------------------------------------------- metadata
    def _meta_path(self):
        return os.path.join(self._dir, PRESS_META_NAME)

    def _load_meta(self):
        try:
            with open(self._meta_path(), 'rb') as handle:
                meta = json.loads(handle.read())
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'no press queue metadata in {self._dir}') from exc
        if not isinstance(meta, dict) or meta.get('magic') != PRESS_MAGIC \
                or not isinstance(meta.get('jobs'), list) \
                or not isinstance(meta.get('next_id'), int):
            raise ValueError('press queue metadata is corrupt')
        dual = bool(meta.get('dual'))
        if dual:
            presses = meta.get('presses')
            if (not isinstance(presses, list) or len(presses) != 2
                    or not all(_valid_press_name(name) for name in presses)
                    or presses[0] == presses[1]):
                raise ValueError('press queue metadata is corrupt')
        required = ('id', 'name', 'w', 'h', 'urgent', 'confirmed')
        for job in meta['jobs']:
            if not all(key in job for key in required):
                raise ValueError('press queue metadata is corrupt')
            if dual:
                if job.get('stock') not in PRESS_STOCKS:
                    raise ValueError('press queue metadata is corrupt')
                if job.get('owner') is not None \
                        and job['owner'] not in meta['presses']:
                    raise ValueError('press queue metadata is corrupt')
            else:
                job.setdefault('stock', PRESS_STOCK_PLAIN)
                job.setdefault('owner', None)
        self._meta = meta

    def _publish_meta(self):
        data = json.dumps(self._meta, separators=(',', ':')).encode('ascii')
        tmp_path = os.path.join(self._dir, PRESS_META_TMP)
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp_path, self._meta_path())
        self._fsync_directory()

    def _fsync_directory(self):
        fd = os.open(self._dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    # ------------------------------------------------------------- band files
    def _band_path(self, job_id, band_index):
        return os.path.join(
            self._dir, f'{PRESS_BAND_PREFIX}{job_id}.{band_index}')

    @staticmethod
    def _band_count(height):
        return (height + PRESS_BAND_ROWS - 1) // PRESS_BAND_ROWS

    def _sweep_temporaries(self):
        for name in os.listdir(self._dir):
            if name.startswith(PRESS_TMP_PREFIX):
                try:
                    os.unlink(os.path.join(self._dir, name))
                except FileNotFoundError:
                    pass

    # --------------------------------------------------------------- leases
    def _lease_path(self, job_id):
        return os.path.join(
            self._dir, f'{PRESS_LEASE_PREFIX}{job_id}')

    def _devlock_path(self, press):
        return os.path.join(
            self._dir, f'{PRESS_DEVLOCK_PREFIX}{press}')

    def _lease_is_live(self, path):
        """A lease is live while its holder process keeps its flock.

        Opening a second descriptor and attempting a non-blocking exclusive
        lock fails exactly while the original holder (which may be another
        process or this one) is alive; every lock taken here is released when
        the probe descriptor closes.
        """
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        except FileNotFoundError:
            return False
        try:
            try:
                self._fcntl.flock(fd, self._fcntl.LOCK_EX | self._fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            self._fcntl.flock(fd, self._fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def _reap_stale_leases(self):
        """Drop intake leases whose holder process is gone.

        Only runs under the global guard, so a live operator cannot be inside
        its claim window at the same time.  A lease that still carries a live
        kernel lock is left untouched.
        """
        changed = False
        for name in os.listdir(self._dir):
            if not name.startswith(PRESS_LEASE_PREFIX):
                continue
            body = name[len(PRESS_LEASE_PREFIX):]
            if not body.isdigit():
                continue
            job_id = int(body)
            path = os.path.join(self._dir, name)
            if self._lease_is_live(path):
                continue
            self._unlink_quiet(path)
            changed = True
            for job in self._meta['jobs']:
                if job['id'] == job_id:
                    job['leased'] = False
        if changed:
            self._publish_meta()
            self._fsync_directory()

    def _recover_files(self):
        """Remove intake leftovers and band files already durably confirmed.

        A submit that died before the metadata commit leaves band files whose
        job id is absent from the metadata; a confirm that published metadata
        before unlinking its band leaves the now-obsolete band behind.  Both
        are safe to remove because reconciliation anchors on the press's
        independent progress.  On a two-press queue, leases left by a killed
        run_on call are reclaimed the same way.
        """
        self._sweep_temporaries()
        if self._dual:
            self._reap_stale_leases()
        referenced = {job['id']: job for job in self._meta['jobs']}
        for name in os.listdir(self._dir):
            if not name.startswith(PRESS_BAND_PREFIX):
                continue
            body = name[len(PRESS_BAND_PREFIX):]
            if '.' not in body:
                continue
            id_text, band_text = body.split('.', 1)
            if not id_text.isdigit() or not band_text.isdigit():
                continue
            job_id, band_index = int(id_text), int(band_text)
            path = os.path.join(self._dir, name)
            job = referenced.get(job_id)
            if job is None:
                self._unlink_quiet(path)
                continue
            band_end = min((band_index + 1) * PRESS_BAND_ROWS, job['h'])
            if band_end <= job['confirmed']:
                self._unlink_quiet(path)
        self._fsync_directory()

    @staticmethod
    def _unlink_quiet(path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    def _remove_job_band_files(self, job_id):
        prefix = f'{PRESS_BAND_PREFIX}{job_id}.'
        for name in os.listdir(self._dir):
            if name.startswith(prefix):
                self._unlink_quiet(os.path.join(self._dir, name))

    def _reclaim_confirmed_bands(self, job, confirmed):
        """Unlink band files fully covered by ``confirmed`` rows."""
        prefix = f'{PRESS_BAND_PREFIX}{job["id"]}.'
        for name in os.listdir(self._dir):
            if not name.startswith(prefix):
                continue
            band_text = name[len(prefix):]
            if not band_text.isdigit():
                continue
            band_index = int(band_text)
            band_end = min((band_index + 1) * PRESS_BAND_ROWS, job['h'])
            if band_end <= confirmed:
                self._unlink_quiet(os.path.join(self._dir, name))
        self._fsync_directory()

    def _confirm(self, job, confirmed):
        """Durably advance one job's confirmed-row counter and reclaim bands."""
        if isinstance(confirmed, bool) or not isinstance(confirmed, int):
            raise TypeError('printer progress must be an integer row count')
        if not 0 <= confirmed <= job['h']:
            raise ValueError(
                f'printer progress {confirmed} is outside job {job["name"]} '
                f'height {job["h"]}')
        job['confirmed'] = confirmed
        if confirmed >= job['h']:
            # A finished job leaves nothing to lease or own.
            job['leased'] = False
            job['owner'] = None
        self._publish_meta()
        self._reclaim_confirmed_bands(job, confirmed)

    def _unconfirmed_bytes(self):
        return sum((job['h'] - job['confirmed']) * job['w']
                   for job in self._meta['jobs'])

    # ---------------------------------------------------------------- submit
    def submit(self, name, stream, *, urgent=False, stock='plain'):
        """Durably accept one PNG proof into the queue.

        ``stream`` only needs ``read(n)`` and may return short reads; the PNG
        is decoded with :func:`decode`, including its format, CRC and limit
        errors.  Returns ``None`` on success.  The caller keeps ownership of
        the stream and may close it once this returns (or raises).

        The PNG is decoded before taking the cross-process queue guard, so an
        intake blocked on ``read`` never stalls the other intake process.  All
        visibility, capacity and budget checks happen inside the guard.  On a
        two-press queue ``stock`` is ``'plain'`` or ``'coated'``; a single-press
        queue only accepts the default ``'plain'``.
        """
        self._require_open()
        if not _valid_press_name(name):
            raise ValueError(
                'name must be 1..32 ASCII letters, digits or hyphens')
        if stock not in PRESS_STOCKS:
            raise ValueError("stock must be 'plain' or 'coated'")
        if not self._dual and stock != PRESS_STOCK_PLAIN:
            raise ValueError(
                'coated stock is only available on a two-press queue')

        # Decode outside every lock: a stream parked in read() must not block
        # the other intake process from making progress.
        raster = decode(stream)
        width, height = raster.width, raster.height
        if width > PRESS_MAX_SIDE or height > PRESS_MAX_SIDE:
            raise ValueError('PNG side exceeds the 2048 pixel limit')

        with self._guard():
            # Re-read the ledger under the cross-process guard: another intake
            # process may have committed jobs (and advanced next_id) while this
            # call was decoding.  Allocating from stale state is exactly how
            # two submits collide on the same press.b<id>.<band> file.
            self._refresh_meta_locked()
            jobs = self._meta['jobs']
            if len(jobs) >= PRESS_MAX_JOBS:
                raise ValueError(
                    f'press queue is limited to {PRESS_MAX_JOBS} jobs')
            if any(job['name'] == name for job in jobs):
                raise ValueError(f'duplicate job name: {name!r}')

            pending = self._unconfirmed_bytes() + len(raster.pixels)
            if pending > PRESS_UNCONFIRMED_LIMIT:
                raise BufferError(
                    f'unconfirmed payload would be {pending} bytes, '
                    f'exceeding the {PRESS_UNCONFIRMED_LIMIT} byte limit')

            job_id = self._meta['next_id']
            record = {
                'id': job_id,
                'name': name,
                'w': width,
                'h': height,
                'urgent': bool(urgent),
                'confirmed': 0,
                'stock': stock,
                'owner': None,
                'leased': False,
            }
            try:
                self._write_job_bands(job_id, width, height, raster.pixels)
                self._fsync_directory()
                jobs.append(record)
                # The id is now consumed forever; never roll next_id back, even
                # on failure, or a concurrent process's committed job could be
                # reused.  Orphan bands of a failed id are swept on reopen.
                self._meta['next_id'] = job_id + 1
                self._publish_meta()
            except BaseException:
                if record in jobs:
                    jobs.remove(record)
                self._remove_job_band_files(job_id)
                raise
        return None

    def _write_job_bands(self, job_id, width, height, pixels):
        for band_index in range(self._band_count(height)):
            first_row = band_index * PRESS_BAND_ROWS
            row_count = min(PRESS_BAND_ROWS, height - first_row)
            payload = pixels[first_row * width:(first_row + row_count) * width]
            path = self._band_path(job_id, band_index)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                _write_all(fd, payload)
                os.fsync(fd)
            finally:
                os.close(fd)

    # ------------------------------------------------------------------ jobs
    def jobs(self):
        """Return ``((name, confirmed_rows, height), ...)`` in intake order.

        Completed jobs are retained and their names stay reserved.
        ``confirmed_rows`` counts only rows the queue has durably confirmed.
        """
        self._require_open()
        with self._guard():
            self._refresh_meta_locked()
            return tuple((job['name'], job['confirmed'], job['h'])
                         for job in self._meta['jobs'])

    # ------------------------------------------------------------------- run
    def _refresh_meta_locked(self):
        """Reload the ledger while holding the guard.

        Another process sharing the directory may have published a newer
        ledger between two guarded sections of one call (for example while
        this call was blocked inside ``device.write``).  Re-reading under the
        guard makes the next publish preserve every remote update.
        """
        with open(self._meta_path(), 'rb') as handle:
            meta = json.loads(handle.read())
        if meta.get('magic') != PRESS_MAGIC:
            raise ValueError('press queue metadata is corrupt')
        self._meta = meta

    def _validate_progress(self, progress, job):
        if isinstance(progress, bool) or not isinstance(progress, int):
            raise TypeError('device.progress must return an integer')
        if progress < 0 or progress > job['h']:
            raise ValueError(
                f'device progress {progress} for {job["name"]} is outside '
                f'0..{job["h"]}')

    def _reconcile(self, device):
        """Adopt the single press's independent progress for every job."""
        for job in self._meta['jobs']:
            progress = device.progress(job['name'])
            self._validate_progress(progress, job)
            if progress != job['confirmed']:
                self._confirm(job, progress)

    def _select_job(self):
        jobs = self._meta['jobs']
        # A job the press has already started must be finished first, even if
        # the queue never recorded its first band and even when a newer
        # urgent job is waiting.
        for job in jobs:
            if 0 < job['confirmed'] < job['h']:
                return job
        # Nothing is on paper: urgent jobs first, ties broken by intake order.
        for job in jobs:
            if job['urgent'] and job['confirmed'] < job['h']:
                return job
        for job in jobs:
            if job['confirmed'] < job['h']:
                return job
        return None

    def _read_band(self, job, band_index, byte_count):
        path = self._band_path(job['id'], band_index)
        with open(path, 'rb') as handle:
            data = handle.read()
        if len(data) != byte_count:
            raise ValueError(
                f'queue band file for {job["name"]} band {band_index} is '
                f'incomplete: {len(data)} != {byte_count}')
        return data

    def _check_max_bands(self, max_bands):
        if isinstance(max_bands, bool) or not isinstance(max_bands, int):
            raise TypeError('max_bands must be an integer')
        if not 0 <= max_bands <= PRESS_MAX_BANDS_PER_RUN:
            raise ValueError('max_bands must be in 0..64')

    def run(self, device, max_bands):
        """Reconcile with the single press and send at most ``max_bands`` bands.

        Returns the number of bands sent in this call whose acceptance was
        acknowledged.  ``max_bands`` in 0..64; ``0`` only reconciles.  Any
        ``OSError`` from the device is propagated unchanged and sending stops;
        bands the queue has not durably confirmed are resolved by the next
        reconciliation.  A two-press queue must use :meth:`run_on` instead.
        """
        self._require_open()
        self._check_max_bands(max_bands)
        if self._dual:
            raise ValueError(
                'this is a two-press queue; use run_on(press, devices, ...)')
        sent = 0
        with self._guard():
            self._refresh_meta_locked()
            self._reconcile(device)
        while sent < max_bands:
            with self._guard():
                self._refresh_meta_locked()
                job = self._select_job()
                if job is None:
                    break
                confirmed = job['confirmed']
                if confirmed % PRESS_BAND_ROWS != 0:
                    raise ValueError(
                        f'job {job["name"]} has a non-band-aligned confirmed '
                        f'row count {confirmed}')
                band_index = confirmed // PRESS_BAND_ROWS
                y = band_index * PRESS_BAND_ROWS
                row_count = min(PRESS_BAND_ROWS, job['h'] - y)
                byte_count = row_count * job['w']
                job_id = job['id']
                pixels = self._read_band(job, band_index, byte_count)
            # Device OSErrors intentionally escape unwrapped: the caller
            # receives the press's own exception and the next run reconciles
            # whatever the press actually accepted.  No queue guard is held
            # while waiting on the press, so the other operator keeps moving.
            total_rows = device.write(
                job['name'], y, job['w'], row_count, pixels)
            with self._guard():
                self._refresh_meta_locked()
                job = next(j for j in self._meta['jobs'] if j['id'] == job_id)
                self._confirm(job, total_rows)
            sent += 1
        return sent

    # ------------------------------------------------------------- two presses
    def _validate_run_on(self, press, devices, max_bands):
        self._check_max_bands(max_bands)
        if not self._dual:
            raise ValueError(
                'this is a single-press queue; use run(device, max_bands)')
        if not _valid_press_name(press) or press not in self._meta['presses']:
            raise ValueError(f'unknown press device name: {press!r}')
        if not isinstance(devices, dict):
            raise ValueError('devices must map both press names to drivers')
        for name in self._meta['presses']:
            driver = devices.get(name)
            if driver is None:
                raise ValueError(f'missing driver for press {name!r}')
            for member in ('write', 'progress', 'stock'):
                if not callable(getattr(driver, member, None)):
                    raise ValueError(
                        f'press driver {name!r} needs a {member}() method')
        return self._meta['presses']

    def _acquire_lease(self, job_id):
        """Take the per-job lease lock without blocking.

        Returns the held descriptor, or ``None`` when another live operator
        already holds it.  A leftover file from a dead operator locks
        successfully because the kernel released its flock.
        """
        path = self._lease_path(job_id)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            self._fcntl.flock(
                fd, self._fcntl.LOCK_EX | self._fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        return fd

    def _reconcile_on(self, press, devices):
        """Adopt both presses' real progress and lapse dead zero-row claims.

        Runs under the global guard.  The presses' own progress is the source
        of truth: any rows a press has durably accepted are adopted even when
        the ledger never recorded the band, and an unowned job a press has
        already put paper on becomes bound to that press.  A job bound to a
        press whose process is gone (no live lease) before that press accepted
        a single row returns to the unclaimed pool; any accepted rows keep it
        bound to its original press forever.
        """
        self._reap_stale_leases()
        presses = self._meta['presses']
        for job in self._meta['jobs']:
            if job['confirmed'] >= job['h']:
                continue
            owner = job['owner']
            if owner is not None:
                progress = devices[owner].progress(job['name'])
                self._validate_progress(progress, job)
                if progress != job['confirmed']:
                    self._confirm(job, progress)
            else:
                # Unclaimed job: adopt whichever press has real progress.
                for candidate in presses:
                    progress = devices[candidate].progress(job['name'])
                    self._validate_progress(progress, job)
                    if progress > 0:
                        job['owner'] = candidate
                        job['leased'] = False
                        self._publish_meta()
                        if progress != job['confirmed']:
                            self._confirm(job, progress)
                        break
            if job['confirmed'] >= job['h']:
                continue
            # Lapse rule: owner set, nothing physically printed, lease dead.
            if job['owner'] is not None and job['owner'] != press:
                live = self._lease_is_live(self._lease_path(job['id']))
                owner_progress = devices[job['owner']].progress(job['name'])
                self._validate_progress(owner_progress, job)
                if not live and owner_progress == 0:
                    job['owner'] = None
                    job['leased'] = False
                    self._publish_meta()
            elif job['owner'] is None and job.get('leased'):
                live = self._lease_is_live(self._lease_path(job['id']))
                if not live:
                    job['leased'] = False
                    self._publish_meta()

    def _current_stock(self, driver):
        stock = driver.stock()
        if stock is not None and stock not in PRESS_STOCKS:
            raise ValueError(f"device stock() returned invalid stock: {stock!r}")
        return stock

    def _select_for_press(self, press, driver, blocked=()):
        """Pick this press's next job under the global guard.

        Returns the job record or ``None``.  A job this press already started
        is always finished first; while its stock is not mounted nothing else
        may be sent.  Otherwise urgent-first, FIFO, stock-matching, unclaimed
        and not leased by a live attempt on the other press.  ``blocked`` lists
        job ids whose lease this call found held and which it must not retry.
        """
        stock = self._current_stock(driver)
        jobs = self._meta['jobs']
        for job in jobs:
            if job['owner'] == press and job['confirmed'] < job['h']:
                # The bound job has priority; a stock mismatch parks the press.
                if stock != job['stock']:
                    return None
                return job
        if stock is None:
            return None
        candidates = [job for job in jobs
                      if job['confirmed'] < job['h']
                      and job['owner'] is None
                      and not job.get('leased')
                      and job['id'] not in blocked
                      and job['stock'] == stock]
        urgent = [job for job in candidates if job['urgent']]
        return (urgent + candidates)[0] if (urgent or candidates) else None

    def run_on(self, press, devices, max_bands):
        """Run one output call for ``press`` on a shared two-press queue.

        ``devices`` maps both configured press names to drivers exposing
        ``write(name, y, width, rows, pixels)``, ``progress(name)`` and
        ``stock()``.  First reconciles both presses' durable progress (a
        ``max_bands=0`` call only does this and sends nothing), then sends at
        most ``max_bands`` bands (0..64), returning the number acknowledged in
        this call.  One output call per device runs at a time; driver
        ``OSError``s propagate unchanged and stop further sends.
        """
        self._require_open()
        presses = self._validate_run_on(press, devices, max_bands)
        driver = devices[press]
        # Per-device call lock, taken before any queue guard so two calls for
        # the same press serialize across processes without deadlocking.
        dev_key = f'dev:{press}'
        dev_fd = self._guard_fds.get(dev_key)
        if dev_fd is None:
            dev_fd = os.open(self._devlock_path(press),
                             os.O_RDWR | os.O_CREAT, 0o644)
            self._guard_fds[dev_key] = dev_fd
        self._fcntl.flock(dev_fd, self._fcntl.LOCK_EX)
        held_leases = {}
        try:
            with self._guard():
                self._refresh_meta_locked()
                self._reconcile_on(press, devices)
            sent = 0
            blocked = set()
            while sent < max_bands:
                with self._guard():
                    self._refresh_meta_locked()
                    job = self._select_for_press(press, driver, blocked)
                    if job is None:
                        break
                    job_id = job['id']
                    lease_fd = held_leases.get(job_id)
                    if lease_fd is None:
                        lease_fd = self._acquire_lease(job_id)
                        if lease_fd is None:
                            # The other press is actively attempting this job.
                            # Mark the hint so selection skips it, remember it
                            # for this call, and look for another suitable job.
                            if not job.get('leased'):
                                job['leased'] = True
                                self._publish_meta()
                            blocked.add(job_id)
                            continue
                        blocked.discard(job_id)
                        held_leases[job_id] = lease_fd
                        if job['owner'] is None:
                            job['leased'] = True
                            job['owner'] = press
                            self._publish_meta()
                        elif not job.get('leased'):
                            job['leased'] = True
                            self._publish_meta()
                    confirmed = job['confirmed']
                    if confirmed % PRESS_BAND_ROWS != 0:
                        raise ValueError(
                            f'job {job["name"]} has a non-band-aligned '
                            f'confirmed row count {confirmed}')
                    band_index = confirmed // PRESS_BAND_ROWS
                    y = band_index * PRESS_BAND_ROWS
                    row_count = min(PRESS_BAND_ROWS, job['h'] - y)
                    byte_count = row_count * job['w']
                    pixels = self._read_band(job, band_index, byte_count)
                    name, width = job['name'], job['w']
                total_rows = driver.write(name, y, width, row_count, pixels)
                with self._guard():
                    self._refresh_meta_locked()
                    current = next(
                        j for j in self._meta['jobs'] if j['id'] == job_id)
                    self._confirm(current, total_rows)
                sent += 1
                # A band went out: re-evaluate blocked candidates once more.
                blocked.clear()
            return sent
        finally:
            # Release every lease this call held.  The durable owner binding
            # survives an ordinary call return: only reconciliation after a
            # process death lapses a zero-row claim.  Finished jobs have both
            # fields cleared by _confirm already.
            for job_id, fd in held_leases.items():
                try:
                    self._fcntl.flock(fd, self._fcntl.LOCK_UN)
                    os.close(fd)
                except OSError:
                    pass
            with self._guard():
                try:
                    self._refresh_meta_locked()
                    for job_id in held_leases:
                        self._unlink_quiet(self._lease_path(job_id))
                        for job in self._meta['jobs']:
                            if job['id'] == job_id and job.get('leased') \
                                    and job['confirmed'] < job['h']:
                                job['leased'] = False
                    self._publish_meta()
                    self._fsync_directory()
                except (OSError, ValueError):
                    pass
            self._fcntl.flock(dev_fd, self._fcntl.LOCK_UN)

    # ------------------------------------------------------------- inspection
    def directory_size(self):
        """Logical size in bytes of every regular file currently in the dir."""
        total = 0
        for name in os.listdir(self._dir):
            path = os.path.join(self._dir, name)
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
        return total


# ---------------------------------------------------------------------------
# Imposed sheets with slot-bounded guillotine pickup
# ---------------------------------------------------------------------------

IMPOSE_NAME_RE = re.compile(r'[A-Za-z0-9-]{1,32}\Z')
IMPOSE_MAX_PIECES = 8
IMPOSE_READ_CHUNK = 64 * 1024


def _is_plain_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_impose(width, height, pieces, pickup, slots, scratch, write_png):
    if not _is_plain_int(width) or not _is_plain_int(height):
        raise ValueError('sheet width and height must be integers')
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise ValueError('sheet sides must be in 1..2048 pixels')
    if not _is_plain_int(slots) or not (1 <= slots <= IMPOSE_MAX_PIECES):
        raise ValueError('slots must be an integer in 1..8')
    if not isinstance(pieces, (tuple, list)) or not (
            1 <= len(pieces) <= IMPOSE_MAX_PIECES):
        raise ValueError('pieces must contain 1..8 entries')
    if not callable(write_png):
        raise ValueError('write_png must be callable')
    if not isinstance(scratch, (str, bytes, os.PathLike)) or not os.path.isdir(
            os.fspath(scratch)):
        raise ValueError('scratch must be an existing directory')
    if not isinstance(pickup, (tuple, list)) or len(pickup) != len(pieces):
        raise ValueError('pickup must list every piece exactly once')

    names = set()
    rects = []
    for entry in pieces:
        if not isinstance(entry, (tuple, list)) or len(entry) != 4:
            raise ValueError('each piece must be a (name, rect, turn, stream) entry')
        name, rect, turn, stream = entry
        if not isinstance(name, str) or IMPOSE_NAME_RE.fullmatch(name) is None:
            raise ValueError(
                'piece name must be 1..32 ASCII letters, digits or hyphens')
        if name in names:
            raise ValueError(f'duplicate piece name: {name!r}')
        names.add(name)
        if not isinstance(rect, (tuple, list)) or len(rect) != 4 or not all(
                _is_plain_int(value) for value in rect):
            raise ValueError('rect must be a tuple of four integers')
        left, top, right, bottom = rect
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError('rect is empty or outside the sheet')
        if turn not in (0, 90):
            raise ValueError('turn must be 0 or 90')
        if not hasattr(stream, 'read') or not callable(stream.read):
            raise ValueError('piece stream must provide a read method')
        rects.append((left, top, right, bottom))

    for index, one in enumerate(rects):
        for other in rects[index + 1:]:
            if (one[0] < other[2] and other[0] < one[2]
                    and one[1] < other[3] and other[1] < one[3]):
                raise ValueError('piece rectangles must not overlap')

    for name in pickup:
        if not isinstance(name, str) or name not in names:
            raise ValueError('pickup must list every piece name exactly once')
    if len(set(pickup)) != len(pickup):
        raise ValueError('pickup must list every piece name exactly once')


def _plan_pickup(width, height, rect_by_name, pickup, slots):
    """Search guillotine cuts so ordered pickup never exceeds the slots.

    The table starts with one fragment covering the whole sheet.  A state maps
    each surviving fragment rectangle to the piece names still inside it.
    A cut that detaches a region holding no pieces just discards empty trim,
    which never occupies a slot.
    """
    all_names = tuple(rect_by_name)

    def contained(rect):
        left, top, right, bottom = rect
        return tuple(name for name in all_names
                     if (rect_by_name[name][0] >= left
                         and rect_by_name[name][2] <= right
                         and rect_by_name[name][1] >= top
                         and rect_by_name[name][3] <= bottom))

    def legal_cuts(rect, names):
        left, top, right, bottom = rect
        x_at, y_at = set(), set()
        for name in names:
            pl, pt, pr, pb = rect_by_name[name]
            if pl > left:
                x_at.add(pl)
            if pr < right:
                x_at.add(pr)
            if pt > top:
                y_at.add(pt)
            if pb < bottom:
                y_at.add(pb)
        for at in sorted(x_at):
            if all(not (rect_by_name[name][0] < at < rect_by_name[name][2])
                   for name in names):
                yield ('x', at)
        for at in sorted(y_at):
            if all(not (rect_by_name[name][1] < at < rect_by_name[name][3])
                   for name in names):
                yield ('y', at)

    memo = {}

    def search(state, step):
        if step == len(pickup):
            return ()
        key = (step, tuple(sorted((rect, names)
                                  for rect, names in state.items())))
        if key in memo:
            return memo[key]
        target_name = pickup[step]
        target_rect = rect_by_name[target_name]
        operations = None

        # A piece can leave only when its fragment is exactly its own rect.
        if state.get(target_rect) == (target_name,):
            remaining = {rect: names for rect, names in state.items()
                         if rect != target_rect}
            tail = search(remaining, step + 1)
            if tail is not None:
                operations = (('take', target_name),) + tail

        if operations is None:
            for rect, names in state.items():
                left, top, right, bottom = rect
                for axis, at in legal_cuts(rect, names):
                    if axis == 'x':
                        first = (left, top, at, bottom)
                        second = (at, top, right, bottom)
                    else:
                        first = (left, top, right, at)
                        second = (left, at, right, bottom)
                    names_a = contained(first)
                    names_b = contained(second)
                    if not names_a and not names_b:
                        continue
                    next_state = {other_rect: other_names
                                  for other_rect, other_names in state.items()
                                  if other_rect != rect}
                    # Empty trim (a side holding no pieces) is discarded.
                    if names_a:
                        next_state[first] = names_a
                    if names_b:
                        next_state[second] = names_b
                    # Only fragments still holding pieces occupy a slot.
                    if len(next_state) > slots:
                        continue
                    tail = search(next_state, step)
                    if tail is not None:
                        operations = (('cut', rect, axis, at),) + tail
                        break
                if operations is not None:
                    break
        memo[key] = operations
        return operations

    plan = search({(0, 0, width, height): all_names}, 0)
    if plan is None:
        raise Uncuttable('no guillotine sequence satisfies the pickup order and slots')
    return plan


def _stream_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            raise InvalidPNG('truncated PNG')
        data.extend(part)
    return data


def _reconstruct_row(filter_byte, raw_row, previous, width):
    row = bytearray(width)
    if filter_byte == 0:
        row[:] = raw_row
        return row
    if filter_byte > 4:
        raise InvalidPNG('invalid scanline filter')
    for x in range(width):
        left = row[x - 1] if x else 0
        up = previous[x] if previous is not None else 0
        corner = previous[x - 1] if x and previous is not None else 0
        if filter_byte == 1:
            prediction = left
        elif filter_byte == 2:
            prediction = up
        elif filter_byte == 3:
            prediction = (left + up) // 2
        else:
            prediction = paeth(left, up, corner)
        row[x] = (raw_row[x] + prediction) & 255
    return row


def _decode_png_rows(stream, emit_row, expected_width=None, expected_height=None):
    """Stream one PNG through the same validation rules as :func:`decode`.

    Reconstructed rows are handed to ``emit_row(y, row)`` one at a time so a
    full-sheet proof never has to live on the Python heap.  Compressed input is
    fed to the inflater in small blocks and inflated bytes are drained row by
    row, which keeps both working buffers within a few scanlines.
    """
    if _stream_exact(stream, 8) != SIGNATURE:
        raise InvalidPNG('bad PNG signature')
    used = 8
    width = height = limit = 0
    started = ended = False
    inflater = zlib.decompressobj()
    inflated = bytearray()
    compressed = bytearray()
    previous = None
    row_index = 0

    def drain_inflated():
        nonlocal inflated, previous, row_index
        while len(inflated) >= width + 1:
            scanline = bytes(inflated[:width + 1])
            del inflated[:width + 1]
            row = _reconstruct_row(scanline[0], scanline[1:], previous, width)
            emit_row(row_index, row)
            previous = row
            row_index += 1
            if row_index > height:
                raise InvalidPNG('surplus compressed or inflated data')

    def inflate_block(block):
        nonlocal row_index
        compressed.extend(block)
        while compressed:
            drain_inflated()
            if row_index >= height:
                # Every expected scanline has been reconstructed already;
                # any bytes still inflating past this point are surplus.
                if produced_pending := bool(inflated):
                    raise InvalidPNG('surplus compressed or inflated data')
                max_length = 1
            else:
                room = limit - row_index * (width + 1) - len(inflated)
                max_length = min(room + 1, width + 2)
            # Bound both the input and the inflation window to one scanline
            # so the inflater never materializes the whole image on the heap.
            produced = inflater.decompress(bytes(compressed), max_length)
            tail = inflater.unconsumed_tail
            del compressed[:len(compressed) - len(tail)]
            inflated.extend(produced)
            if inflater.unused_data:
                raise InvalidPNG('surplus compressed or inflated data')
            drain_inflated()
            if row_index > height:
                raise InvalidPNG('surplus compressed or inflated data')
            if not produced and not tail:
                break

    while True:
        size, kind = struct.unpack('>I4s', _stream_exact(stream, 8))
        used += size + 12
        if size > MAX_CHUNK or used > MAX_FILE:
            raise InvalidPNG('encoded data extends beyond limits')
        if any(not (65 <= letter <= 90 or 97 <= letter <= 122)
               for letter in kind) or kind[2] & 32:
            raise InvalidPNG('invalid chunk type')
        if not width and (kind != b'IHDR' or size != 13):
            raise InvalidPNG('expected IHDR')
        checksum = zlib.crc32(kind)
        remaining = size
        if kind == b'IHDR':
            payload = _stream_exact(stream, remaining)
            stored, = struct.unpack('>I', _stream_exact(stream, 4))
            if zlib.crc32(payload, checksum) != stored:
                raise InvalidPNG(f'CRC mismatch in {kind.decode("ascii")}')
            if width:
                raise InvalidPNG('duplicate IHDR')
            width, height, depth, color, compression, filtering, interlace = \
                struct.unpack('>IIBBBBB', payload)
            if not width or not height or width * height > MAX_PIXELS:
                raise InvalidPNG('dimensions exceed pixel limits')
            if (depth, color, compression, filtering, interlace) != (8, 0, 0, 0, 0):
                raise InvalidPNG('unsupported PNG profile')
            if expected_width is not None and (
                    width, height) != (expected_width, expected_height):
                raise ValueError('PNG dimensions do not match the piece rect')
            limit = (width + 1) * height
            continue

        is_idat = kind == b'IDAT'
        if is_idat:
            if ended:
                raise InvalidPNG('nonconsecutive IDAT chunks')
            started = True
        while remaining:
            block = stream.read(min(IMPOSE_READ_CHUNK, remaining))
            if not block:
                raise InvalidPNG('truncated PNG')
            checksum = zlib.crc32(block, checksum)
            remaining -= len(block)
            if is_idat:
                try:
                    inflate_block(block)
                except zlib.error as exc:
                    raise InvalidPNG('invalid zlib stream') from exc
        stored, = struct.unpack('>I', _stream_exact(stream, 4))
        if checksum != stored:
            raise InvalidPNG(f'CRC mismatch in {kind.decode("ascii")}')

        if kind == b'IEND':
            if (size or not started or not inflater.eof
                    or row_index != height or inflated or compressed):
                raise InvalidPNG('incomplete PNG image data')
            if stream.read(1):
                raise InvalidPNG('trailing data after IEND')
            return width, height
        elif not is_idat:
            if not kind[0] & 32:
                raise InvalidPNG(f'unsupported critical chunk {kind.decode("ascii")}')
            ended = started


def _emit_sheet_png(plane, width, height, write_png):
    write_png(SIGNATURE)

    def emit_chunk(kind, payload):
        write_png(struct.pack('>I', len(payload)) + kind + payload
                  + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff))

    emit_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
    compressor = zlib.compressobj(6)
    row_buffer = bytearray(width + 1)
    idat_buffer = bytearray()
    # Flush often enough that the retained IDAT buffer and every emitted chunk
    # stay small even when the sheet data does not compress.
    idat_limit = IMPOSE_READ_CHUNK

    def flush_idat():
        if idat_buffer:
            emit_chunk(b'IDAT', bytes(idat_buffer))
            del idat_buffer[:]

    for sheet_y in range(height):
        start = sheet_y * width
        row_buffer[0] = 0
        row_buffer[1:] = plane[start:start + width]
        idat_buffer.extend(compressor.compress(bytes(row_buffer)))
        if len(idat_buffer) >= idat_limit:
            flush_idat()
    idat_buffer.extend(compressor.flush())
    flush_idat()
    emit_chunk(b'IEND', b'')


def impose_sheet(width, height, pieces, pickup, slots, scratch, write_png):
    """Impose proof pieces on one sheet and plan a slot-bounded pickup.

    Every input PNG is fully validated and a legal cutting sequence must exist
    before ``write_png`` is called even once.  Decoded samples live in a single
    memory-mapped scratch plane rather than on the Python heap.
    """
    _validate_impose(width, height, pieces, pickup, slots, scratch, write_png)

    rect_by_name = {entry[0]: entry[1] for entry in pieces}
    plan = _plan_pickup(width, height, rect_by_name, pickup, slots)

    scratch_dir = os.fspath(scratch)
    fd, path = tempfile.mkstemp(prefix='proof-impose-', suffix='.raw',
                                dir=scratch_dir)
    plane = None
    try:
        os.ftruncate(fd, width * height)
        plane = mmap.mmap(fd, width * height, access=mmap.ACCESS_WRITE)
        fill = bytearray(b'\xff' * min(IMPOSE_READ_CHUNK, width * height))
        filled = 0
        total = width * height
        while filled < total:
            chunk_size = min(len(fill), total - filled)
            plane[filled:filled + chunk_size] = fill[:chunk_size]
            filled += chunk_size

        for name, rect, turn, stream in pieces:
            left, top, right, bottom = rect
            dest_w, dest_h = right - left, bottom - top
            if turn == 0:
                source_w, source_h = dest_w, dest_h
            else:
                # A clockwise quarter turn swaps the two sides.
                source_w, source_h = dest_h, dest_w

            if turn == 0:
                def make_sink(left=left, top=top, source_w=source_w):
                    def sink(row_y, row):
                        start = (top + row_y) * width + left
                        plane[start:start + source_w] = row
                    return sink
            else:
                def make_sink(left=left, top=top, width=width, dest_w=dest_w):
                    def sink(row_y, row):
                        # Source row row_y becomes the destination column
                        # dest_w - 1 - row_y, read top to bottom.
                        destination_x = left + dest_w - 1 - row_y
                        offset = top * width + destination_x
                        for value in row:
                            plane[offset] = value
                            offset += width
                    return sink

            decoded_w, decoded_h = _decode_png_rows(
                stream, make_sink(), source_w, source_h)
            if (decoded_w, decoded_h) != (source_w, source_h):
                raise ValueError('PNG dimensions do not match the piece rect')

        _emit_sheet_png(plane, width, height, write_png)
        return tuple(plan)
    finally:
        if plane is not None:
            plane.close()
        os.close(fd)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Proof archive reels: page-oriented record catalogs with repacking
# ---------------------------------------------------------------------------

ARCHIVE_MAX_RECORDS = 112
ARCHIVE_MAX_RECORD = 8 * 1024 * 1024
ARCHIVE_MAX_TOTAL = 16 * 1024 * 1024
ARCHIVE_MAX_PAGES = 16
ARCHIVE_MAX_CHOICES = 6
ARCHIVE_MAX_BASES = 12
ARCHIVE_READ_CHUNK = 64 * 1024
ARCHIVE_TMP_PREFIX = 'proof-archive-'

_ARCHIVE_NAME_RE = re.compile(r'[A-Za-z0-9-]{1,32}\Z')
_ARCHIVE_DIGEST_RE = re.compile(r'[0-9a-f]{64}\Z')


class ArchiveError(Exception):
    """A requested proof page cannot be produced, or a reel cannot be packed."""

    def __init__(self, message, *, code):
        super().__init__(message)
        self.code = code


class _CandidateRejected(Exception):
    """A catalog candidate is well formed but fails its page geometry/digest."""


@dataclass(frozen=True)
class _PageCatalog:
    width: int
    height: int
    digest: str
    choices: tuple


class _RasterSpill:
    """A decoded raster kept in a scratch-file mapping instead of on the heap."""

    __slots__ = ('path', 'mmap', 'width', 'height', '_closed')

    def __init__(self, path, mapping, width, height):
        self.path = path
        self.mmap = mapping
        self.width = width
        self.height = height
        self._closed = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.mmap.close()


class _ArchiveSession:
    """Per-call record/raster cache backed by the caller's scratch directory.

    Every fetched record body and every decoded raster is spilled into a
    scratch file so a full 16 MiB reel never has to live on the Python heap.
    All scratch files are removed by :meth:`cleanup`, restoring the empty
    working directory the caller provided.
    """

    def __init__(self, sizes, read_at, scratch):
        self._sizes = sizes
        self._read_at = read_at
        self._scratch = scratch
        self._bodies = {}
        self._rasters = {}
        self._files = []

    def _new_temp(self):
        fd, path = tempfile.mkstemp(
            prefix=ARCHIVE_TMP_PREFIX, dir=self._scratch)
        self._files.append(path)
        return fd, path

    def body(self, name):
        """Spill one complete record body; ``None`` marks an early-ending one."""
        if name in self._bodies:
            return self._bodies[name]
        size = self._sizes[name]
        fd, path = self._new_temp()
        received = 0
        complete = False
        try:
            while received < size:
                wanted = min(ARCHIVE_READ_CHUNK, size - received)
                part = self._read_at(name, received, wanted)
                if not part:
                    self._bodies[name] = None
                    return None
                if len(part) > wanted:
                    part = part[:wanted]
                os.write(fd, bytes(part))
                received += len(part)
            complete = True
        finally:
            os.close(fd)
            if not complete:
                self._drop_file(path)
        self._bodies[name] = path
        return path

    def raster(self, name):
        """Decode a record's PNG, caching the raster in a scratch mapping."""
        if name in self._rasters:
            spill = self._rasters[name]
            if spill is None:
                raise InvalidPNG(f'record {name!r} is not a decodable PNG')
            return spill
        path = self.body(name)
        if path is None:
            self._rasters[name] = None
            raise InvalidPNG(f'record {name!r} ended before its declared size')
        try:
            with open(path, 'rb') as stream:
                raster = decode(stream)
        except InvalidPNG:
            self._rasters[name] = None
            raise
        fd, spill_path = self._new_temp()
        try:
            os.ftruncate(fd, len(raster.pixels))
            mapping = mmap.mmap(
                fd, len(raster.pixels), access=mmap.ACCESS_WRITE)
            mapping[:] = raster.pixels
        finally:
            os.close(fd)
        spill = _RasterSpill(spill_path, mapping, raster.width, raster.height)
        self._rasters[name] = spill
        return spill

    def hash_spill(self, spill):
        hasher = hashlib.sha256()
        view = memoryview(spill.mmap)
        for offset in range(0, len(view), ARCHIVE_READ_CHUNK):
            hasher.update(view[offset:offset + ARCHIVE_READ_CHUNK])
        return hasher.hexdigest()

    def composite(self, base, patch, x, y, expected_digest, want_pixels):
        """Overlay ``patch`` at ``(x, y)`` on ``base`` and check the digest."""
        width, height = base.width, base.height
        hasher = hashlib.sha256()
        collected = bytearray() if want_pixels else None
        base_map, patch_map = base.mmap, patch.mmap
        for row_y in range(height):
            row = bytearray(base_map[row_y * width:(row_y + 1) * width])
            patch_y = row_y - y
            if 0 <= patch_y < patch.height:
                row[x:x + patch.width] = patch_map[
                    patch_y * patch.width:(patch_y + 1) * patch.width]
            hasher.update(row)
            if want_pixels:
                collected.extend(row)
        if hasher.hexdigest() != expected_digest:
            raise _CandidateRejected('composed digest does not match the page')
        if want_pixels:
            return Raster(width, height, bytes(collected))
        return None

    def _drop_file(self, path):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        if path in self._files:
            self._files.remove(path)

    def cleanup(self):
        for spill in self._rasters.values():
            if spill is not None:
                spill.close()
        self._rasters.clear()
        for path in list(self._files):
            self._drop_file(path)
        self._bodies.clear()


class ProofArchive:
    """A page-keyed archive of grayscale PNG records on one reel.

    ``sizes`` maps record names to declared body sizes and ``pages`` maps page
    names to ``(width, height, digest, choices)`` catalog entries.  Record
    bodies are only fetched through the caller-owned ``read_at``; ``scratch``
    is an empty working directory that is restored empty after every call.
    """

    def __init__(self, sizes, pages, read_at, scratch):
        if not callable(read_at):
            raise ValueError('read_at must be callable')
        try:
            scratch_path = os.fspath(scratch)
        except TypeError as exc:
            raise ValueError('scratch must be a directory path') from exc
        if not os.path.isdir(scratch_path):
            raise ValueError('scratch must be an existing directory')
        self._read_at = read_at
        self._scratch = scratch_path
        self._sizes = self._validate_sizes(sizes)
        self._pages = self._validate_pages(pages)

    # ------------------------------------------------------------- validation
    @staticmethod
    def _valid_name(name):
        return isinstance(name, str) and _ARCHIVE_NAME_RE.fullmatch(name) is not None

    def _validate_sizes(self, sizes):
        if not isinstance(sizes, dict):
            raise ValueError('sizes must map record names to byte sizes')
        if len(sizes) > ARCHIVE_MAX_RECORDS:
            raise ValueError('an archive holds at most 112 records')
        validated = {}
        total = 0
        for name, size in sizes.items():
            if not self._valid_name(name):
                raise ValueError(
                    'record names must be 1..32 ASCII letters, digits or hyphens')
            if not _is_plain_int(size) or not 0 <= size <= ARCHIVE_MAX_RECORD:
                raise ValueError('each record body must be 0..8 MiB')
            validated[name] = size
            total += size
        if total > ARCHIVE_MAX_TOTAL:
            raise ValueError('the record bodies total more than 16 MiB')
        return validated

    def _require_record(self, name):
        if not self._valid_name(name) or name not in self._sizes:
            raise ValueError(f'unknown record reference: {name!r}')

    def _mark_private(self, name, page_name, bases, private_owner):
        if name in bases:
            raise ValueError(
                'a base record cannot also serve as a full page or patch')
        owner = private_owner.get(name)
        if owner is None:
            private_owner[name] = page_name
        elif owner != page_name:
            raise ValueError('only base records may be shared across pages')

    def _mark_base(self, name, bases, private_owner):
        if name in private_owner:
            raise ValueError(
                'a full-page or patch record cannot also serve as a base')
        bases.add(name)

    def _validate_pages(self, pages):
        if not isinstance(pages, dict) or not pages:
            raise ValueError('pages must be a non-empty mapping of page entries')
        if len(pages) > ARCHIVE_MAX_PAGES:
            raise ValueError('an archive holds at most 16 pages')
        validated = {}
        bases = set()
        private_owner = {}
        for page_name, entry in pages.items():
            if not self._valid_name(page_name):
                raise ValueError(
                    'page names must be 1..32 ASCII letters, digits or hyphens')
            if not isinstance(entry, (tuple, list)) or len(entry) != 4:
                raise ValueError(
                    'each page entry must be (width, height, digest, choices)')
            width, height, digest, choices = entry
            if not _is_plain_int(width) or not 1 <= width <= MAX_SIDE:
                raise ValueError('page width must be 1..2048')
            if not _is_plain_int(height) or not 1 <= height <= MAX_SIDE:
                raise ValueError('page height must be 1..2048')
            if not isinstance(digest, str) or \
                    _ARCHIVE_DIGEST_RE.fullmatch(digest) is None:
                raise ValueError('digest must be 64 lowercase hex characters')
            if not isinstance(choices, (tuple, list)) or \
                    not 1 <= len(choices) <= ARCHIVE_MAX_CHOICES:
                raise ValueError('each page must list 1..6 candidates')
            normalized = []
            for choice in choices:
                if not isinstance(choice, (tuple, list)):
                    raise ValueError('each candidate must be a tuple')
                choice = tuple(choice)
                if len(choice) == 1:
                    record = choice[0]
                    self._require_record(record)
                    self._mark_private(record, page_name, bases, private_owner)
                    normalized.append((record,))
                elif len(choice) == 4:
                    base_name, patch_name, x, y = choice
                    self._require_record(base_name)
                    self._require_record(patch_name)
                    if base_name == patch_name:
                        raise ValueError(
                            'base and patch must name different records')
                    if not _is_plain_int(x) or x < 0 or \
                            not _is_plain_int(y) or y < 0:
                        raise ValueError(
                            'patch origins must be non-negative integers')
                    if patch_name in bases:
                        raise ValueError(
                            'a base record cannot also serve as a patch')
                    # Validate the base role before registering the patch so a
                    # private-to-base conflict is reported on the base itself.
                    self._mark_base(base_name, bases, private_owner)
                    self._mark_private(
                        patch_name, page_name, bases, private_owner)
                    if len(bases) > ARCHIVE_MAX_BASES:
                        raise ValueError('at most 12 shared base records')
                    normalized.append((base_name, patch_name, x, y))
                else:
                    raise ValueError(
                        'candidates are (full,) or (base, patch, x, y)')
            validated[page_name] = _PageCatalog(
                width, height, digest, tuple(normalized))
        return validated

    # ----------------------------------------------------------------- reading
    def _render(self, page, choice, session, *, want_pixels):
        if len(choice) == 1:
            record = choice[0]
            raster = session.raster(record)
            if (raster.width, raster.height) != (page.width, page.height):
                raise _CandidateRejected(
                    'full-page PNG dimensions do not match the page')
            digest = session.hash_spill(raster)
            if digest != page.digest:
                raise _CandidateRejected(
                    'full-page digest does not match the page')
            if want_pixels:
                return Raster(raster.width, raster.height,
                              bytes(raster.mmap[:]))
            return None
        base_name, patch_name, x, y = choice
        base = session.raster(base_name)
        if (base.width, base.height) != (page.width, page.height):
            raise _CandidateRejected('base dimensions do not match the page')
        patch = session.raster(patch_name)
        if x + patch.width > base.width or y + patch.height > base.height:
            raise _CandidateRejected('patch extends outside the page')
        return session.composite(
            base, patch, x, y, page.digest, want_pixels)

    def read(self, page):
        """Return the raster matching the page's dimensions and digest."""
        if not isinstance(page, str) or page not in self._pages:
            raise ValueError(f'unknown proof page: {page!r}')
        catalog = self._pages[page]
        session = _ArchiveSession(self._sizes, self._read_at, self._scratch)
        try:
            for choice in catalog.choices:
                try:
                    return self._render(
                        catalog, choice, session, want_pixels=True)
                except (_CandidateRejected, InvalidPNG):
                    # Bad/truncated PNGs, geometry mismatches and digest
                    # failures only eliminate this one candidate.
                    continue
            raise ArchiveError(
                f'no usable candidate for page {page!r}', code='unavailable')
        finally:
            session.cleanup()

    # ------------------------------------------------------------------ packing
    @staticmethod
    def _choice_records(choice):
        if len(choice) == 1:
            return (choice[0],)
        return (choice[0], choice[1])

    def _choose(self, page_options):
        """Exact minimum-tape search over subsets of the shared bases.

        Non-base records are catalog-validated to belong to one page only, so
        the only sharing decision is which of the at most 12 base records to
        carry.  For each base subset every page independently takes its
        cheapest candidate whose base (if any) is carried; full-page and
        private candidates are always feasible.
        """
        all_bases = sorted({
            record for options in page_options
            for _choice, _records, base_names in options
            for record in base_names})
        best = None
        for mask in range(1 << len(all_bases)):
            active = frozenset(
                all_bases[index] for index in range(len(all_bases))
                if mask & (1 << index))
            picked = []
            records = set(active)
            # Bases carried for this subset are paid once; every page then
            # picks the cheapest candidate whose base is already carried,
            # paying only the records not already accounted for.
            total = sum(self._sizes[name] for name in active)
            feasible = True
            for options in page_options:
                fitting = [option for option in options
                           if option[2] <= active]
                if not fitting:
                    # This subset carries no base a patch-only page needs.
                    feasible = False
                    break
                choice, option_records, _base = min(
                    fitting,
                    key=lambda item: sum(
                        self._sizes[record] for record in item[1]
                        if record not in records))
                picked.append(choice)
                for record in option_records:
                    if record not in records:
                        records.add(record)
                        total += self._sizes[record]
            if not feasible:
                continue
            if best is None or total < best[2]:
                best = (tuple(picked), records, total)
        return best

    def _validate_pack(self, names, budget, emit):
        if not isinstance(names, (tuple, list)) or not names:
            raise ValueError('names must be a non-empty list of page names')
        if not _is_plain_int(budget) or budget < 0:
            raise ValueError('budget must be a non-negative integer of bytes')
        if not callable(emit):
            raise ValueError('emit must be callable')
        seen = set()
        for name in names:
            if not isinstance(name, str) or name not in self._pages:
                raise ValueError(f'unknown proof page: {name!r}')
            if name in seen:
                raise ValueError(f'duplicate page name: {name!r}')
            seen.add(name)

    def pack(self, names, budget, emit):
        """Pick one usable representation per page that fits ``budget``.

        On success every record the chosen representations need is emitted
        exactly once and a self-contained ``(sizes, pages)`` catalog for the
        new reel is returned.  Failures never call ``emit``.
        """
        self._validate_pack(names, budget, emit)
        session = _ArchiveSession(self._sizes, self._read_at, self._scratch)
        try:
            page_options = []
            for name in names:
                catalog = self._pages[name]
                options = []
                for choice in catalog.choices:
                    try:
                        self._render(catalog, choice, session, want_pixels=False)
                    except (_CandidateRejected, InvalidPNG):
                        continue
                    records = self._choice_records(choice)
                    base = frozenset((choice[0],)) if len(choice) == 4 \
                        else frozenset()
                    options.append((choice, records, base))
                if not options:
                    raise ArchiveError(
                        f'no usable candidate for page {name!r}',
                        code='unavailable')
                page_options.append(options)

            chosen, chosen_records, total = self._choose(page_options)
            if total > budget:
                raise ArchiveError(
                    f'pack needs {total} bytes but the budget is {budget}',
                    code='budget')

            # All chosen records were fully fetched while rendering, so no
            # further source reads happen during emission.
            emitted_sizes = {}
            for record in sorted(chosen_records):
                path = session.body(record)
                with open(path, 'rb') as handle:
                    payload = handle.read()
                emitted_sizes[record] = len(payload)
                emit(record, payload)

            emitted_pages = {}
            for name, choice in zip(names, chosen):
                catalog = self._pages[name]
                emitted_pages[name] = (
                    catalog.width, catalog.height, catalog.digest,
                    (tuple(choice),))
            return emitted_sizes, emitted_pages
        finally:
            session.cleanup()
