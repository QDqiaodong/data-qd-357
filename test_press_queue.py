"""Tests for the durable continuous-feed PressQueue."""
from io import BytesIO
import json
import os
import shutil
import signal
import struct
import tempfile
import time
import unittest
import zlib

from proof_png import PressQueue, InvalidPNG, decode
import proof_png
from sample import PIXELS as SAMPLE_PIXELS, proof as sample_proof


def chunk(kind, data):
    return (struct.pack('>I', len(data)) + kind + data
            + struct.pack('>I', zlib.crc32(kind + data)))


def encode_png(pixels, width, height):
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * width:(y + 1) * width])
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(bytes(scanlines), 6))
            + chunk(b'IEND', b''))


def lcg_pixels(width, height, seed):
    out = bytearray(width * height)
    state = seed & 0xffffffff
    for i in range(len(out)):
        state = (1103515245 * state + 12345) & 0x7fffffff
        out[i] = (state >> 16) & 255
    return bytes(out)


class OneByteAtATime(BytesIO):
    def read(self, size=-1):
        return super().read(1 if size is None or size < 0 else min(size, 1))


class FakePrinter:
    """In-memory press with independent continuous-row progress."""

    def __init__(self, *, fail_before=None, fail_after=None):
        self.progress_state = {}
        self.calls = []
        self.fail_before = fail_before  # set of (name, y)
        self.fail_after = fail_after

    def progress(self, name):
        return self.progress_state.get(name, 0)

    def write(self, name, y, width, height, pixels):
        self.calls.append((name, y, width, height, bytes(pixels)))
        if self.fail_before and (name, y) in self.fail_before:
            raise OSError('simulated press failure before acceptance')
        current = self.progress_state.get(name, 0)
        if y != current:
            raise OSError(f'{name}: non-contiguous y={y} expected {current}')
        if len(pixels) != width * height:
            raise OSError('bad band byte count')
        total = y + height
        self.progress_state[name] = total
        if self.fail_after and (name, y) in self.fail_after:
            raise OSError('simulated press failure after acceptance')
        return total


class FilePrinter:
    """Printer whose progress and band log survive a forked child death.

    State lives outside the queue directory (it is the test harness's press,
    not a queue file): ``progress.json`` holds row counters and ``bands.jsonl``
    appends one record per accepted band.  A crash control file can request a
    SIGKILL at a deterministic acceptance point.
    """

    def __init__(self, state_dir, crash=None):
        self.state_dir = state_dir
        self.progress_path = os.path.join(state_dir, 'progress.json')
        self.bands_path = os.path.join(state_dir, 'bands.jsonl')
        self.crash_path = os.path.join(state_dir, 'crash.json')
        os.makedirs(state_dir, exist_ok=True)
        if crash is not None:
            with open(self.crash_path, 'w') as handle:
                json.dump(crash, handle)
        elif os.path.exists(self.crash_path):
            os.unlink(self.crash_path)

    def _progress_all(self):
        try:
            with open(self.progress_path, 'rb') as handle:
                return json.loads(handle.read())
        except FileNotFoundError:
            return {}

    def progress(self, name):
        return self._progress_all().get(name, 0)

    def _crash_spec(self):
        try:
            with open(self.crash_path, 'rb') as handle:
                return json.loads(handle.read())
        except FileNotFoundError:
            return None

    def write(self, name, y, width, height, pixels):
        crash = self._crash_spec()
        if crash and crash.get('phase') == 'before' and crash.get('first'):
            # Die before the press records acceptance of the first band.
            os.kill(os.getpid(), signal.SIGKILL)
        state = self._progress_all()
        current = state.get(name, 0)
        if y != current:
            raise OSError(f'{name}: non-contiguous y={y} expected {current}')
        total = y + height
        state[name] = total
        tmp = self.progress_path + '.tmp'
        with open(tmp, 'w') as handle:
            json.dump(state, handle)
        os.rename(tmp, self.progress_path)
        with open(self.bands_path, 'ab') as handle:
            handle.write((json.dumps({
                'name': name, 'y': y, 'w': width, 'h': height,
                'data': bytes(pixels).hex()}) + '\n').encode('ascii'))
        if crash:
            match = (crash.get('name') == name
                     and crash.get('y') == y
                     and crash.get('phase') == 'after')
            if crash.get('first_after') and y == 0:
                match = True
            if match:
                os.kill(os.getpid(), signal.SIGKILL)
        return total

    def bands(self):
        records = []
        if os.path.exists(self.bands_path):
            with open(self.bands_path, 'r') as handle:
                for line in handle:
                    records.append(json.loads(line))
        return records

    def progress_map(self):
        return self._progress_all()


class PressQueueApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, 'queue')
        os.mkdir(self.dir)

    def tearDown(self):
        self._tmp.cleanup()

    def png(self, pixels, w, h):
        return BytesIO(encode_png(pixels, w, h))

    def test_create_open_jobs_and_sample_decode(self):
        q = PressQueue.create(self.dir)
        self.assertEqual(q.jobs(), ())
        q.submit('sample-3x5', BytesIO(sample_proof()))
        q.submit('second', self.png(bytes(range(16)), 4, 4))
        self.assertEqual(q.jobs(),
                         (('sample-3x5', 0, 5), ('second', 0, 4)))
        q.close()
        q2 = PressQueue.open(self.dir)
        self.assertEqual(q2.jobs(),
                         (('sample-3x5', 0, 5), ('second', 0, 4)))
        # The original 3x5 sample still decodes independently.
        raster = decode(BytesIO(sample_proof()))
        self.assertEqual((raster.width, raster.height), (3, 5))
        self.assertEqual(raster.pixels, SAMPLE_PIXELS)
        q2.close()

    def test_create_requires_empty_directory_and_existing_dir(self):
        with open(os.path.join(self.dir, 'junk'), 'wb') as handle:
            handle.write(b'x')
        with self.assertRaises(ValueError):
            PressQueue.create(self.dir)
        shutil.rmtree(self.dir)
        with self.assertRaises(FileNotFoundError):
            PressQueue.create(os.path.join(self.dir, 'missing'))
        with self.assertRaises(FileNotFoundError):
            PressQueue.open(os.path.join(self.dir, 'missing'))

    def test_name_validation(self):
        q = PressQueue.create(self.dir)
        good = ['a', 'A', '0', 'a-b', 'Z9-', '-' * 32, 'x' * 32,
                'AbC-123']
        for name in good:
            q.submit(name, self.png(b'\x00', 1, 1))
        bad = ['', 'a' * 33, 'bad name', 'bad_name', 'bad.name',
               'bad/name', 'bad!', 'ünïcode', 'a b', 'a\tb', 'a\nb']
        for name in bad:
            with self.subTest(name=name), self.assertRaises(ValueError):
                q.submit(name, self.png(b'\x00', 1, 1))
        self.assertEqual(len(q.jobs()), len(good))
        q.close()

    def test_duplicate_names_including_completed_and_16_job_cap(self):
        q = PressQueue.create(self.dir)
        for i in range(16):
            q.submit(f'job-{i:02d}', self.png(bytes([i]), 1, 1))
        self.assertEqual(len(q.jobs()), 16)
        with self.assertRaises(ValueError):
            q.submit('job-00', self.png(b'\x01', 1, 1))
        with self.assertRaises(ValueError):
            q.submit('job-16', self.png(b'\x01', 1, 1))  # 17th
        # Complete job-00 on a printer, then its name stays reserved.
        printer = FakePrinter()
        self.assertEqual(q.run(printer, 64), 16)
        self.assertTrue(all(confirmed == h for _n, confirmed, h in q.jobs()))
        with self.assertRaises(ValueError):
            q.submit('job-00', self.png(b'\x02', 1, 1))
        q.close()
        q2 = PressQueue.open(self.dir)
        self.assertEqual(len(q2.jobs()), 16)
        with self.assertRaises(ValueError):
            q2.submit('job-01', self.png(b'\x02', 1, 1))
        q2.close()

    def test_invalid_png_and_oversized_side_leave_no_intake(self):
        q = PressQueue.create(self.dir)
        with self.assertRaises(InvalidPNG):
            q.submit('broken', BytesIO(b'not a png'))
        bad_crc = bytearray(sample_proof())
        bad_crc[-1] ^= 1
        with self.assertRaises(InvalidPNG):
            q.submit('crc', BytesIO(bytes(bad_crc)))
        with self.assertRaises(ValueError):
            q.submit('too-wide', self.png(bytes(2049), 2049, 1))
        with self.assertRaises(ValueError):
            q.submit('too-tall', self.png(bytes(2048), 1, 2049))
        self.assertEqual(q.jobs(), ())
        names = sorted(os.listdir(self.dir))
        self.assertEqual(names, ['press.lock', 'press.meta'])
        q.close()

    def test_short_read_stream_is_durable(self):
        q = PressQueue.create(self.dir)
        q.submit('short', OneByteAtATime(sample_proof()))
        printer = FakePrinter()
        self.assertEqual(q.run(printer, 8), 1)
        record = printer.calls[0]
        self.assertEqual(record[:4], ('short', 0, 3, 5))
        self.assertEqual(record[4], SAMPLE_PIXELS)
        q.close()

    def test_six_mib_payload_cap_and_retry_after_reconcile(self):
        q = PressQueue.create(self.dir)
        big = lcg_pixels(2048, 1024, 1)  # exactly 2 MiB raw
        png = encode_png(big, 2048, 1024)
        q.submit('a', BytesIO(png))
        q.submit('b', BytesIO(png))
        q.submit('c', BytesIO(png))  # 6 MiB cumulative, accepted
        with self.assertRaises(BufferError):
            q.submit('d', BytesIO(png))  # would be 8 MiB
        self.assertEqual([name for name, _c, _h in q.jobs()],
                         ['a', 'b', 'c'])
        # Nothing was written for d (its id would be 4).
        self.assertFalse(any(n.startswith('press.b4.')
                             for n in os.listdir(self.dir)))
        # Reconcile only: the press has fully printed 'a' (2 MiB prefix).
        printer = FakePrinter()
        printer.progress_state['a'] = 1024
        self.assertEqual(q.run(printer, 0), 0)
        self.assertEqual(q.jobs()[0], ('a', 1024, 1024))
        # Now 4 MiB remains unconfirmed; d's 2 MiB fits exactly.
        q.submit('d', BytesIO(png))
        self.assertEqual([name for name, _c, _h in q.jobs()],
                         ['a', 'b', 'c', 'd'])
        q.close()

    def test_run_max_bands_validation(self):
        q = PressQueue.create(self.dir)
        q.submit('x', self.png(bytes(64 * 64), 64, 64))
        printer = FakePrinter()
        for bad in (-1, 65, 100):
            with self.assertRaises(ValueError):
                q.run(printer, bad)
        for bad in (1.5, '3', None):
            with self.assertRaises(TypeError):
                q.run(printer, bad)
        with self.assertRaises(TypeError):
            q.run(printer, True)
        self.assertEqual(q.run(printer, 0), 0)
        self.assertEqual(printer.calls, [])
        q.close()

    def test_band_geometry_bytes_and_return_count(self):
        q = PressQueue.create(self.dir)
        pixels = lcg_pixels(70, 70, 42)  # 3 bands: 32, 32, 6 rows
        q.submit('geo', BytesIO(encode_png(pixels, 70, 70)))
        printer = FakePrinter()
        self.assertEqual(q.run(printer, 2), 2)
        self.assertEqual([(n, y, w, h) for n, y, w, h, _d in printer.calls],
                         [('geo', 0, 70, 32), ('geo', 32, 70, 32)])
        self.assertEqual(printer.calls[0][4], pixels[0:70 * 32])
        self.assertEqual(printer.calls[1][4], pixels[70 * 32:70 * 64])
        self.assertEqual(q.jobs()[0], ('geo', 64, 70))
        # Third run sends the short final band and finishes.
        self.assertEqual(q.run(printer, 64), 1)
        name, y, w, h, data = printer.calls[2]
        self.assertEqual((name, y, w, h), ('geo', 64, 70, 6))
        self.assertEqual(data, pixels[70 * 64:70 * 70])
        self.assertEqual(q.jobs()[0], ('geo', 70, 70))
        self.assertEqual(printer.progress('geo'), 70)
        q.close()

    def test_urgent_precedence_fifo_and_active_job_commitment(self):
        q = PressQueue.create(self.dir)
        normal = lcg_pixels(32, 64, 1)   # 2 bands
        urgent = lcg_pixels(32, 32, 2)   # 1 band
        later = lcg_pixels(32, 32, 3)    # normal, after urgent submission
        q.submit('normal', BytesIO(encode_png(normal, 32, 64)))
        # Send only the first normal band, then queue an urgent job.
        printer = FakePrinter()
        self.assertEqual(q.run(printer, 1), 1)
        self.assertEqual(q.jobs()[0], ('normal', 32, 64))
        q.submit('urgent', BytesIO(encode_png(urgent, 32, 32)), urgent=True)
        q.submit('later', BytesIO(encode_png(later, 32, 32)))
        # The started normal job must finish before the urgent job.
        self.assertEqual(q.run(printer, 64), 3)
        order = [(n, y) for n, y, _w, _h, _d in printer.calls]
        self.assertEqual(order, [
            ('normal', 0), ('normal', 32),
            ('urgent', 0), ('later', 0)])
        # Fresh queue with nothing started: urgent jumps the FIFO line.
        d2 = os.path.join(self._tmp.name, 'q2')
        os.mkdir(d2)
        q2 = PressQueue.create(d2)
        q2.submit('n1', BytesIO(encode_png(normal, 32, 64)))
        q2.submit('n2', BytesIO(encode_png(later, 32, 32)))
        q2.submit('u1', BytesIO(encode_png(urgent, 32, 32)), urgent=True)
        p2 = FakePrinter()
        q2.run(p2, 64)
        self.assertEqual([n for n, _y, _w, _h, _d in p2.calls],
                         ['u1', 'n1', 'n1', 'n2'])
        q.close()
        q2.close()

    def test_oserror_before_and_after_accept_reconciles_without_duplicates(self):
        pixels = lcg_pixels(64, 64, 7)  # 2 bands
        # Before-accept failure on the second band, against one shared press.
        d1 = os.path.join(self._tmp.name, 'before')
        os.mkdir(d1)
        q = PressQueue.create(d1)
        q.submit('j', BytesIO(encode_png(pixels, 64, 64)))
        printer = FakePrinter(fail_before={('j', 32)})
        with self.assertRaises(OSError):
            q.run(printer, 64)
        self.assertEqual([(n, y) for n, y, *_ in printer.calls],
                         [('j', 0), ('j', 32)])
        self.assertEqual(q.jobs()[0], ('j', 32, 64))
        self.assertEqual(printer.progress('j'), 32)  # failed band not accepted
        # Fault clears; the same press resumes from its real progress.
        printer.fail_before = None
        self.assertEqual(q.run(printer, 64), 1)
        self.assertEqual(q.jobs()[0], ('j', 64, 64))
        self.assertEqual(printer.progress('j'), 64)
        # The failed y=32 attempt is recorded as a device call but never
        # advanced the press; the retry is the one acceptance of that band.
        self.assertEqual([(n, y) for n, y, *_ in printer.calls],
                         [('j', 0), ('j', 32), ('j', 32)])
        q.close()

        # After-accept failure: the press has the band but the queue does not.
        d2 = os.path.join(self._tmp.name, 'after')
        os.mkdir(d2)
        q2 = PressQueue.create(d2)
        q2.submit('j', BytesIO(encode_png(pixels, 64, 64)))
        shared = FakePrinter(fail_after={('j', 32)})
        with self.assertRaises(OSError):
            q2.run(shared, 64)
        self.assertEqual(q2.jobs()[0], ('j', 32, 64))
        self.assertEqual(shared.progress('j'), 64)
        # Reopen (new operator) and reconcile against the same press.
        q2.close()
        q3 = PressQueue.open(d2)
        self.assertEqual(q3.run(shared, 0), 0)
        self.assertEqual(q3.jobs()[0], ('j', 64, 64))
        self.assertEqual(q3.run(shared, 64), 0)
        # The accepted band was never re-sent.
        self.assertEqual([(n, y) for n, y, *_ in shared.calls],
                         [('j', 0), ('j', 32)])
        q3.close()


class CrashAcceptanceTests(unittest.TestCase):
    """Fork/SIGKILL acceptance mirroring the task's termination scenarios."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.qdir = os.path.join(self.root, 'queue')
        self.pdir = os.path.join(self.root, 'press')
        os.mkdir(self.qdir)
        os.mkdir(self.pdir)
        self.normal = lcg_pixels(64, 64, 101)
        self.urgent = lcg_pixels(48, 40, 202)
        self.normal_png = encode_png(self.normal, 64, 64)
        self.urgent_png = encode_png(self.urgent, 48, 40)

    def tearDown(self):
        self._tmp.cleanup()

    def _fork_worker(self, crash, max_bands=64):
        """Run a fresh queue operator in a forked child; kill per crash spec."""
        pid = os.fork()
        if pid == 0:
            try:
                queue = PressQueue.open(self.qdir)
                printer = FilePrinter(self.pdir, crash=crash)
                queue.run(printer, max_bands)
                queue.close()
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 2:
            raise AssertionError('worker child failed')
        return status

    def _finish_with_urgent(self):
        """Reopen, add the same urgent job, run to completion on the press."""
        queue = PressQueue.open(self.qdir)
        queue.submit('urgent-proof', BytesIO(self.urgent_png), urgent=True)
        printer = FilePrinter(self.pdir)  # no crash control
        sent_total = 0
        for _ in range(100):
            sent = queue.run(printer, 64)
            sent_total += sent
            if all(confirmed == h for _n, confirmed, h in queue.jobs()):
                break
        queue.close()
        return printer, sent_total

    def _verify_band_bytes(self, records, source_by_name):
        for rec in records:
            source, width, height = source_by_name[rec['name']]
            y, w, h = rec['y'], rec['w'], rec['h']
            self.assertEqual(w, width)
            expected = source[y * width:(y + h) * width]
            self.assertEqual(bytes.fromhex(rec['data']), expected,
                             f'band mismatch {rec["name"]} y={y}')

    def test_kill_before_first_band_then_urgent_jumps(self):
        q = PressQueue.create(self.qdir)
        q.submit('normal-proof', BytesIO(self.normal_png))
        q.close()
        self._fork_worker({'first': True, 'phase': 'before'})

        press = FilePrinter(self.pdir)
        self.assertEqual(press.progress_map(), {})  # nothing accepted
        queue = PressQueue.open(self.qdir)
        self.assertEqual(queue.jobs(), (('normal-proof', 0, 64),))
        queue.close()

        printer, _ = self._finish_with_urgent()
        records = printer.bands()
        names = [r['name'] for r in records]
        # Urgent (never started anything) prints before the untouched normal.
        self.assertEqual(names[:1], ['urgent-proof'])
        self.assertEqual(names.count('urgent-proof'), 2)   # 40 rows -> 2 bands
        self.assertEqual(names.count('normal-proof'), 2)
        urgent_ys = [r['y'] for r in records if r['name'] == 'urgent-proof']
        normal_ys = [r['y'] for r in records if r['name'] == 'normal-proof']
        self.assertEqual(urgent_ys, [0, 32])
        self.assertEqual(normal_ys, [0, 32])
        self.assertLess(names.index('urgent-proof'), names.index('normal-proof'))
        self._verify_band_bytes(records, {
            'normal-proof': (self.normal, 64, 64),
            'urgent-proof': (self.urgent, 48, 40)})
        # Queue directory stays within the logical budget and has no temps.
        qsize = PressQueue.open(self.qdir).directory_size()
        self.assertLessEqual(qsize, 6.5 * 1024 * 1024)

    def test_kill_after_first_band_then_active_normal_finishes_first(self):
        q = PressQueue.create(self.qdir)
        q.submit('normal-proof', BytesIO(self.normal_png))
        q.close()
        self._fork_worker({'first_after': True, 'phase': 'after'})

        press = FilePrinter(self.pdir)
        self.assertEqual(press.progress('normal-proof'), 32)
        records_at_crash = press.bands()
        self.assertEqual([(r['name'], r['y'], r['h']) for r in records_at_crash],
                         [('normal-proof', 0, 32)])

        printer, _ = self._finish_with_urgent()
        records = printer.bands()
        # The crash band exists exactly once; normal resumes at y=32 and the
        # already-started normal precedes the urgent job.
        normal = [r for r in records if r['name'] == 'normal-proof']
        urgent = [r for r in records if r['name'] == 'urgent-proof']
        self.assertEqual([(r['y'], r['h']) for r in normal],
                         [(0, 32), (32, 32)])
        self.assertEqual([(r['y'], r['h']) for r in urgent],
                         [(0, 32), (32, 8)])
        first_urgent = next(i for i, r in enumerate(records)
                            if r['name'] == 'urgent-proof')
        last_normal = max(i for i, r in enumerate(records)
                          if r['name'] == 'normal-proof')
        self.assertLess(last_normal, first_urgent)
        self._verify_band_bytes(records, {
            'normal-proof': (self.normal, 64, 64),
            'urgent-proof': (self.urgent, 48, 40)})

    def test_full_size_threshold_crash_reject_then_reconcile_accept(self):
        width = height = 2048
        big_a = lcg_pixels(width, height, 303)
        big_b = lcg_pixels(width, height, 404)
        png_a = encode_png(big_a, width, height)
        png_b = encode_png(big_b, width, height)

        q = PressQueue.create(self.qdir)
        q.submit('full-normal', BytesIO(png_a))
        self.assertLessEqual(q.directory_size(), 6.5 * 1024 * 1024)
        q.close()

        # Worker prints 31 bands durably, then the 32nd band (y=992) is
        # accepted by the press and the process is killed before the queue
        # records it.  Durable queue counter stays at 992 rows: exactly one
        # band short of freeing the 2 MiB needed for another 4 MiB job.
        self._fork_worker({'name': 'full-normal', 'y': 992, 'phase': 'after'},
                          max_bands=64)

        press = FilePrinter(self.pdir)
        self.assertEqual(press.progress('full-normal'), 1024)
        crash_records = press.bands()
        self.assertEqual(len(crash_records), 32)
        self.assertEqual(crash_records[-1]['y'], 992)

        # Reopened operator, before reconciliation: the second full-size
        # job must be rejected by the 6 MiB unconfirmed budget.
        q = PressQueue.open(self.qdir)
        self.assertEqual(q.jobs(), (('full-normal', 992, 2048),))
        size_before = q.directory_size()
        self.assertLessEqual(size_before, 6.5 * 1024 * 1024)
        with self.assertRaises(BufferError):
            q.submit('full-urgent', BytesIO(png_b), urgent=True)
        self.assertEqual(q.jobs(), (('full-normal', 992, 2048),))
        self.assertEqual(q.directory_size(), size_before)

        # Reconciliation-only run adopts the press's 1024 rows.
        reconciler = FilePrinter(self.pdir)
        self.assertEqual(q.run(reconciler, 0), 0)
        self.assertEqual(q.jobs()[0], ('full-normal', 1024, 2048))
        self.assertLessEqual(q.directory_size(), 6.5 * 1024 * 1024)

        # Exactly 6 MiB unconfirmed now (2 MiB A tail + 4 MiB B) -> accepted.
        q.submit('full-urgent', BytesIO(png_b), urgent=True)
        self.assertEqual([n for n, _c, _h in q.jobs()],
                         ['full-normal', 'full-urgent'])
        self.assertLessEqual(q.directory_size(), 6.5 * 1024 * 1024)

        # Drain the queue in capped runs against the same physical press.
        runner = FilePrinter(self.pdir)
        runs = 0
        while True:
            sent = q.run(runner, 64)
            runs += 1
            if all(confirmed == h for _n, confirmed, h in q.jobs()):
                break
            self.assertLessEqual(runs, 10)
        q.close()

        records = runner.bands()
        names = [r['name'] for r in records]
        a_records = [r for r in records if r['name'] == 'full-normal']
        b_records = [r for r in records if r['name'] == 'full-urgent']
        # The crash child accepted the first 32 A bands and the drain sent the
        # remaining 32: every A row band appears exactly once, in order.
        self.assertEqual([r['y'] for r in a_records],
                         list(range(0, 2048, 32)))
        self.assertEqual(len({(r['name'], r['y']) for r in records}),
                         len(records))
        self.assertEqual([r['y'] for r in b_records],
                         list(range(0, 2048, 32)))
        # Every A band (the already-started normal) precedes every urgent B.
        self.assertEqual(names[:len(a_records)],
                         ['full-normal'] * len(a_records))
        self.assertEqual(names[len(a_records):],
                         ['full-urgent'] * len(b_records))
        self._verify_band_bytes(records, {
            'full-normal': (big_a, 2048, 2048),
            'full-urgent': (big_b, 2048, 2048)})

        # Final directory holds metadata/lock only and stays within budget.
        final = PressQueue.open(self.qdir)
        self.assertEqual(final.jobs(),
                         (('full-normal', 2048, 2048),
                          ('full-urgent', 2048, 2048)))
        self.assertLessEqual(final.directory_size(), 6.5 * 1024 * 1024)
        leftovers = [n for n in os.listdir(self.qdir)
                     if n.startswith('press.b') or n.startswith('press.tmp')]
        self.assertEqual(leftovers, [])
        final.close()


class SubmitCrashTests(unittest.TestCase):
    def test_killed_mid_submit_leaves_no_visible_job(self):
        root = tempfile.mkdtemp()
        try:
            qdir = os.path.join(root, 'queue')
            os.mkdir(qdir)
            q = PressQueue.create(qdir)
            q.close()
            # Child: submit a large job but die while band files are being
            # written by monkey-patching the band writer to kill after the
            # first band file appears.
            pid = os.fork()
            if pid == 0:
                try:
                    queue = PressQueue.open(qdir)
                    original = proof_png.PressQueue._write_job_bands

                    def dying(self, job_id, width, height, pixels):
                        original(self, job_id, width, height, pixels)
                        if job_id == 1:
                            os.kill(os.getpid(), signal.SIGKILL)

                    proof_png.PressQueue._write_job_bands = dying
                    queue.submit('half', BytesIO(
                        encode_png(lcg_pixels(2048, 1024, 9), 2048, 1024)))
                    os._exit(0)
                except BaseException:
                    os._exit(2)
            _, status = os.waitpid(pid, 0)
            self.assertTrue(os.WIFSIGNALED(status))
            q2 = PressQueue.open(qdir)
            self.assertEqual(q2.jobs(), ())
            # Orphan band files were swept; a new submit reuses the id.
            q2.submit('fresh', BytesIO(sample_proof()))
            printer = FakePrinter()
            self.assertEqual(q2.run(printer, 8), 1)
            self.assertEqual(printer.calls[0][4], SAMPLE_PIXELS)
            q2.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
