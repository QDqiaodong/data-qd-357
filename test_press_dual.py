"""Tests for the shared two-press PressQueue (run_on / stock / leases)."""
from io import BytesIO
import json
import os
import shutil
import signal
import tempfile
import threading
import time
import unittest

from proof_png import PressQueue
from test_press_queue import encode_png, lcg_pixels, OneByteAtATime
from sample import PIXELS as SAMPLE_PIXELS, proof as sample_proof


class FakePress:
    """In-memory two-press driver.

    ``write`` blocks until the test releases ``gate`` (an Event), letting one
    press sit inside a write while the other press and both progress readers
    keep working.  Accepted rows land in ``progress_state`` atomically.
    """

    def __init__(self, name, *, stock=None, gate=None, fail_before=None):
        self.name = name
        self._stock = stock
        self.gate = gate
        self.fail_before = fail_before or set()
        self.progress_state = {}
        self.calls = []
        self.lock = threading.Lock()

    def stock(self):
        return self._stock

    def set_stock(self, stock):
        self._stock = stock

    def progress(self, name):
        with self.lock:
            return self.progress_state.get(name, 0)

    def write(self, name, y, width, rows, pixels):
        self.calls.append((name, y, width, rows, bytes(pixels)))
        if (name, y) in self.fail_before:
            raise OSError(f'{self.name}: simulated failure before acceptance')
        if self.gate is not None:
            if not self.gate.wait(timeout=10):
                raise OSError(f'{self.name}: blocked write timed out')
        with self.lock:
            current = self.progress_state.get(name, 0)
            if y != current:
                raise OSError(
                    f'{self.name}: non-contiguous y={y} expected {current}')
            if len(pixels) != width * rows:
                raise OSError(f'{self.name}: bad band byte count')
            total = y + rows
            self.progress_state[name] = total
        return total


def devices(a, b):
    return {a.name: a, b.name: b}


class DualPressApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, 'queue')
        os.mkdir(self.dir)
        self.A, self.B = 'press-a', 'press-b'

    def tearDown(self):
        self._tmp.cleanup()

    def png(self, pixels, w, h):
        return BytesIO(encode_png(pixels, w, h))

    def make(self):
        return PressQueue.create(self.dir, presses=[self.A, self.B])

    def test_create_validation_and_persistent_identity(self):
        for bad in (['a'], ['a', 'b', 'c'], ['a', 'a'], ['', 'b'],
                    ['bad name', 'b'], ['a', 'x' * 33], 'ab'):
            d = os.path.join(self._tmp.name, 'q' + str(abs(id(bad))))
            os.mkdir(d)
            with self.assertRaises(ValueError):
                PressQueue.create(d, presses=bad)
        q = self.make()
        q.close()
        # Identity is fixed across reopen and cannot be changed.
        q2 = PressQueue.open(self.dir)
        q2.close()
        with open(os.path.join(self.dir, 'press.meta'), 'rb') as handle:
            meta = json.loads(handle.read())
        self.assertEqual(meta['presses'], [self.A, self.B])
        self.assertTrue(meta['dual'])
        # Recreating in the non-empty dir is still rejected.
        with self.assertRaises(ValueError):
            PressQueue.create(self.dir, presses=[self.A, self.B])

    def test_stock_validation_and_single_queue_rejects_coated(self):
        q = self.make()
        for bad in ('glossy', '', 'PLAIN', 0):
            with self.assertRaises(ValueError):
                q.submit('bad', self.png(b'\x00', 1, 1), stock=bad)
        q.submit('plain-1', self.png(b'\x01', 1, 1))
        q.submit('coat-1', self.png(b'\x02', 1, 1), stock='coated')
        self.assertEqual(q.jobs(), (('plain-1', 0, 1), ('coat-1', 0, 1)))
        with open(os.path.join(self.dir, 'press.meta'), 'rb') as handle:
            jobs = json.loads(handle.read())['jobs']
        self.assertEqual([j['stock'] for j in jobs], ['plain', 'coated'])
        q.close()

        single_dir = os.path.join(self._tmp.name, 'single')
        os.mkdir(single_dir)
        sq = PressQueue.create(single_dir)
        with self.assertRaises(ValueError):
            sq.submit('coat', self.png(b'\x00', 1, 1), stock='coated')
        sq.submit('ok', self.png(b'\x00', 1, 1))
        sq.close()

    def test_run_on_argument_validation(self):
        q = self.make()
        q.submit('j', self.png(bytes(64 * 64), 64, 64), stock='coated')
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B)
        # Wrong mode: single-press queue rejects run_on, dual rejects run.
        single_dir = os.path.join(self._tmp.name, 'single')
        os.mkdir(single_dir)
        sq = PressQueue.create(single_dir)
        with self.assertRaises(ValueError):
            sq.run_on(self.A, devices(a, b), 4)
        with self.assertRaises(ValueError):
            q.run(a, 4)
        sq.close()
        # Unknown press name / bad name shape.
        for bad_press in ('press-c', '', 'press a'):
            with self.assertRaises(ValueError):
                q.run_on(bad_press, devices(a, b), 4)
        # Missing driver.
        with self.assertRaises(ValueError):
            q.run_on(self.A, {self.A: a}, 4)
        # Driver missing required members.
        class Broken:
            def write(self, *a):
                raise AssertionError

        with self.assertRaises(ValueError):
            q.run_on(self.A, {self.A: Broken(), self.B: b}, 4)
        # max_bands bounds.
        for bad in (-1, 65):
            with self.assertRaises(ValueError):
                q.run_on(self.A, devices(a, b), bad)
        with self.assertRaises(TypeError):
            q.run_on(self.A, devices(a, b), True)
        q.close()

    def test_max_bands_zero_reconciles_without_sending(self):
        q = self.make()
        q.submit('j', self.png(bytes(64 * 64), 64, 64), stock='coated')
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B)
        # No paper on B: zero bands even with pending work.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 0)
        self.assertEqual(b.calls, [])
        # Reconcile-only: pretend A already accepted 32 rows out of band.
        a.progress_state['j'] = 32
        self.assertEqual(q.run_on(self.A, devices(a, b), 0), 0)
        self.assertEqual(a.calls, [])
        self.assertEqual(q.jobs(), (('j', 32, 64),))
        # The confirmed first band file was reclaimed.
        self.assertFalse(any(n == 'press.b1.0' for n in os.listdir(self.dir)))
        q.close()

    def test_urgent_first_fifo_then_stock_routing(self):
        q = self.make()
        small = lcg_pixels(32, 32, 1)
        q.submit('n-plain', self.png(small, 32, 32))                      # plain
        q.submit('u-coat', self.png(small, 32, 32),
                 urgent=True, stock='coated')                             # coated urgent
        q.submit('n-coat', self.png(small, 32, 32), stock='coated')       # coated normal
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B, stock='plain')
        # A takes the urgent coated job first, then the normal coated one.
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 2)
        self.assertEqual([c[0] for c in a.calls], ['u-coat', 'n-coat'])
        # B takes the plain job.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 1)
        self.assertEqual([c[0] for c in b.calls], ['n-plain'])
        self.assertTrue(all(c == h for _n, c, h in q.jobs()))
        q.close()

    def test_lease_blocks_other_press_even_at_zero_progress(self):
        q = self.make()
        small = lcg_pixels(32, 32, 1)
        q.submit('u1', self.png(small, 32, 32), urgent=True, stock='coated')
        q.submit('u2', self.png(small, 32, 32), urgent=True, stock='coated')
        gate = threading.Event()
        a = FakePress(self.A, stock='coated', gate=gate)
        b = FakePress(self.B, stock='coated')
        result = {}

        def run_a():
            result['a'] = q.run_on(self.A, devices(a, b), 1)

        t = threading.Thread(target=run_a)
        t.start()
        # Wait until A is parked inside the first write of u1.
        deadline = time.time() + 10
        while not a.calls and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(a.calls[0][0], 'u1')
        # B cannot steal u1 even though nothing is durably printed yet; it
        # prints the other suitable coated job instead.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 1)
        self.assertEqual([c[0] for c in b.calls], ['u2'])
        gate.set()
        t.join(timeout=10)
        self.assertEqual(result['a'], 1)
        self.assertTrue(all(c == h for _n, c, h in q.jobs()))
        # Every band went out exactly once.
        names = [c[0] for c in a.calls] + [c[0] for c in b.calls]
        self.assertEqual(sorted(names), ['u1', 'u2'])
        q.close()

    def test_progress_readable_while_press_blocked_in_write(self):
        q = self.make()
        pixels = lcg_pixels(32, 64, 7)  # 2 bands
        q.submit('j', self.png(pixels, 32, 64), stock='coated')
        gate = threading.Event()
        a = FakePress(self.A, stock='coated', gate=gate)
        b = FakePress(self.B)
        # First band accepted and confirmed.
        gate.set()
        self.assertEqual(q.run_on(self.A, devices(a, b), 1), 1)
        self.assertEqual(q.jobs(), (('j', 32, 64),))
        gate.clear()
        result = {}

        def run_a():
            result['a'] = q.run_on(self.A, devices(a, b), 1)

        t = threading.Thread(target=run_a)
        t.start()
        while len(a.calls) < 2 and time.time() < time.time() + 10:
            time.sleep(0.01)
        # While the second write is pending, the durable 32-row prefix is
        # independently queryable on both presses.
        self.assertEqual(a.progress('j'), 32)
        self.assertEqual(b.progress('j'), 0)
        gate.set()
        t.join(timeout=10)
        self.assertEqual(result['a'], 1)
        self.assertEqual(a.progress('j'), 64)
        q.close()

    def test_started_job_binds_to_original_press(self):
        q = self.make()
        pixels = lcg_pixels(32, 64, 7)
        q.submit('j', self.png(pixels, 32, 64), urgent=True, stock='coated')
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B, stock='coated')
        # A prints the first band only.
        self.assertEqual(q.run_on(self.A, devices(a, b), 1), 1)
        self.assertEqual(q.jobs(), (('j', 32, 64),))
        # B has matching paper but may not take the partially printed job.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 0)
        self.assertEqual(b.calls, [])
        # A must finish it.
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 1)
        self.assertEqual([c[0] for c in a.calls], ['j', 'j'])
        self.assertEqual(a.progress('j'), 64)
        q.close()

    def test_owner_parks_on_stock_mismatch_then_resumes(self):
        q = self.make()
        pixels = lcg_pixels(32, 64, 7)
        q.submit('j', self.png(pixels, 32, 64), stock='coated')
        q.submit('p', self.png(lcg_pixels(32, 32, 2), 32, 32))  # plain
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B, stock='plain')
        self.assertEqual(q.run_on(self.A, devices(a, b), 1), 1)  # j band 0
        # A changes to plain: it may not send anything (its bound j is coated),
        # not even the waiting plain job.
        a.set_stock('plain')
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 0)
        self.assertEqual(len(a.calls), 1)
        # B handles the plain job meanwhile.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 1)
        self.assertEqual([c[0] for c in b.calls], ['p'])
        # A restocks coated and resumes from the real progress (second band).
        a.set_stock('coated')
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 1)
        self.assertEqual([(c[0], c[1]) for c in a.calls],
                         [('j', 0), ('j', 32)])
        self.assertEqual(a.progress('j'), 64)
        q.close()

    def test_failed_zero_row_attempt_is_reclaimable_by_other_press(self):
        q = self.make()
        pixels = lcg_pixels(32, 64, 7)
        q.submit('j', self.png(pixels, 32, 64), urgent=True, stock='coated')
        # A fails before accepting the very first band.
        a = FakePress(self.A, stock='coated', fail_before={('j', 0)})
        b = FakePress(self.B, stock='coated')
        with self.assertRaises(OSError):
            q.run_on(self.A, devices(a, b), 64)
        self.assertEqual(a.progress('j'), 0)
        # The attempt ended: its lease is gone, so B may now claim the job.
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 2)
        self.assertEqual(b.progress('j'), 64)
        self.assertEqual([(c[0], c[1]) for c in b.calls],
                         [('j', 0), ('j', 32)])
        q.close()

    def test_oserror_stops_send_and_keeps_binding(self):
        q = self.make()
        pixels = lcg_pixels(32, 64, 7)
        q.submit('j', self.png(pixels, 32, 64), stock='coated')
        a = FakePress(self.A, stock='coated',
                      fail_before={('j', 32)})
        b = FakePress(self.B, stock='coated')
        self.assertEqual(q.run_on(self.A, devices(a, b), 1), 1)
        with self.assertRaises(OSError):
            q.run_on(self.A, devices(a, b), 64)
        # The failed band never advanced the press; B still can't steal it.
        self.assertEqual(a.progress('j'), 32)
        self.assertEqual(q.run_on(self.B, devices(a, b), 64), 0)
        a.fail_before.clear()
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 1)
        self.assertEqual(a.progress('j'), 64)
        q.close()

    def test_short_read_submit_and_band_bytes_on_two_press_queue(self):
        q = self.make()
        q.submit('short', OneByteAtATime(sample_proof()), stock='coated')
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B)
        self.assertEqual(q.run_on(self.A, devices(a, b), 8), 1)
        name, y, w, rows, data = a.calls[0]
        self.assertEqual((name, y, w, rows), ('short', 0, 3, 5))
        self.assertEqual(data, SAMPLE_PIXELS)
        self.assertEqual(q.jobs(), (('short', 5, 5),))
        q.close()

    def test_capacity_and_six_mib_budget_shared_across_processes(self):
        q = self.make()
        for i in range(16):
            q.submit(f'job-{i:02d}', self.png(bytes([i]), 1, 1))
        with self.assertRaises(ValueError):
            q.submit('job-16', self.png(b'\x01', 1, 1))
        big = lcg_pixels(2048, 1024, 1)  # 2 MiB
        big_dir = os.path.join(self._tmp.name, 'big')
        os.mkdir(big_dir)
        bq = PressQueue.create(big_dir, presses=[self.A, self.B])
        png = encode_png(big, 2048, 1024)
        bq.submit('a', BytesIO(png))
        bq.submit('b', BytesIO(png))
        bq.submit('c', BytesIO(png))
        with self.assertRaises(BufferError):
            bq.submit('d', BytesIO(png))
        # A confirms one full job (2 MiB frees); d fits exactly.
        a = FakePress(self.A, stock='plain')
        b = FakePress(self.B, stock='plain')
        a.progress_state['a'] = 1024
        bq.run_on(self.A, devices(a, b), 0)
        bq.submit('d', BytesIO(png))
        self.assertEqual([n for n, _c, _h in bq.jobs()],
                         ['a', 'b', 'c', 'd'])
        self.assertLessEqual(bq.directory_size(), 6.5 * 1024 * 1024)
        bq.close()
        q.close()

    def test_slow_submit_does_not_block_other_intake_then_retry(self):
        q = self.make()
        png = encode_png(lcg_pixels(64, 64, 5), 64, 64)

        class SlowStream(BytesIO):
            def __init__(self, data, gate):
                super().__init__(data)
                self.gate = gate
                self.waited = False

            def read(self, size=-1):
                if not self.waited:
                    self.waited = True
                    if not self.gate.wait(timeout=10):
                        raise OSError('slow stream timeout')
                return super().read(size)

        gate = threading.Event()
        slow = SlowStream(png, gate)
        result = {}

        def slow_submit():
            try:
                q.submit('slow', slow, stock='coated')
                result['ok'] = True
            except BaseException as exc:  # pragma: no cover - diagnostics
                result['err'] = repr(exc)

        t = threading.Thread(target=slow_submit)
        t.start()
        deadline = time.time() + 10
        while not slow.waited and time.time() < deadline:
            time.sleep(0.01)
        # The other intake completes while the first is parked in read().
        q.submit('fast', self.png(lcg_pixels(32, 32, 9), 32, 32),
                 stock='coated')
        self.assertEqual([n for n, _c, _h in q.jobs()], ['fast'])
        gate.set()
        t.join(timeout=10)
        self.assertEqual(result, {'ok': True})
        self.assertEqual([n for n, _c, _h in q.jobs()], ['fast', 'slow'])
        # Both jobs are printable: fast is 1 band, slow is 2 bands.
        a = FakePress(self.A, stock='coated')
        b = FakePress(self.B)
        self.assertEqual(q.run_on(self.A, devices(a, b), 64), 3)
        self.assertTrue(all(c == h for _n, c, h in q.jobs()))
        q.close()


class DualPressProcessTests(unittest.TestCase):
    """Real separate processes sharing one Linux queue directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.qdir = os.path.join(self.root, 'queue')
        os.mkdir(self.qdir)
        self.A, self.B = 'press-a', 'press-b'

    def tearDown(self):
        self._tmp.cleanup()

    def _spawn(self, target):
        pid = os.fork()
        if pid == 0:
            try:
                target()
                os._exit(0)
            except BaseException:
                os._exit(2)
        return pid

    def _wait(self, pid):
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 2:
            raise AssertionError('worker child failed')

    def test_two_intakes_and_two_presses_share_one_queue(self):
        PressQueue.create(self.qdir, presses=[self.A, self.B]).close()
        # Every job is 64x64 (2 bands).  Half coated, half plain, interleaved.
        specs = [(f'job-{i:02d}', 64, 64,
                  'coated' if i % 2 else 'plain', i % 3 == 0)
                 for i in range(12)]

        def intake(offset):
            q = PressQueue.open(self.qdir)
            for i in range(offset, len(specs), 2):
                name, w, h, stock, urgent = specs[i]
                q.submit(name, BytesIO(encode_png(
                    lcg_pixels(w, h, 100 + i), w, h)),
                    urgent=urgent, stock=stock)
            q.close()

        pdir = os.path.join(self.root, 'press')
        os.mkdir(pdir)

        def printer(name, stock):
            for _ in range(200):
                q = PressQueue.open(self.qdir)
                drivers = {
                    self.A: _FileDualPress(pdir, self.A, None),
                    self.B: _FileDualPress(pdir, self.B, None),
                }
                drivers[name].set_stock(stock)
                q.run_on(name, drivers, 8)
                done = all(c == h for _n, c, h in q.jobs())
                q.close()
                if done:
                    break

        children = [
            self._spawn(lambda: intake(0)),
            self._spawn(lambda: intake(1)),
            self._spawn(lambda: printer(self.A, 'coated')),
            self._spawn(lambda: printer(self.B, 'plain')),
        ]
        for pid in children:
            self._wait(pid)

        q = PressQueue.open(self.qdir)
        jobs = q.jobs()
        # Two concurrent intakes interleave commits; jobs() must report the
        # actual commit order, which contains every submitted name exactly once.
        self.assertEqual(sorted(n for n, _c, _h in jobs),
                         sorted(s[0] for s in specs))
        self.assertEqual(len({n for n, _c, _h in jobs}), len(specs))
        self.assertTrue(all(c == h for _n, c, h in jobs))
        # No lease/temp leftovers and the directory stays within budget.
        leftovers = [n for n in os.listdir(self.qdir)
                     if n.startswith('press.l.') or n.startswith('press.tmp')]
        self.assertEqual(leftovers, [])
        self.assertLessEqual(q.directory_size(), 6.5 * 1024 * 1024)
        # Each band was accepted exactly once and never crossed stock lines.
        a = _FileDualPress(pdir, self.A, 'coated')
        b = _FileDualPress(pdir, self.B, 'plain')
        all_records = [('coated', r) for r in a.bands()] + \
                      [('plain', r) for r in b.bands()]
        seen = set()
        stock_by_name = {s[0]: s[3] for s in specs}
        for stock, rec in all_records:
            key = (rec['name'], rec['y'])
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(stock, stock_by_name[rec['name']])
        # 12 jobs x 2 bands = 24 unique bands.
        self.assertEqual(len(seen), 24)
        q.close()


class DualPressCrashTests(unittest.TestCase):
    """Fork/SIGKILL scenarios from the acceptance story."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.qdir = os.path.join(self.root, 'queue')
        self.pdir = os.path.join(self.root, 'press')
        os.mkdir(self.qdir)
        os.mkdir(self.pdir)
        self.A, self.B = 'press-a', 'press-b'
        self.small = lcg_pixels(32, 64, 11)       # 2 bands
        self.other = lcg_pixels(32, 32, 22)       # 1 band
        self.small_png = encode_png(self.small, 32, 64)
        self.other_png = encode_png(self.other, 32, 32)

    def tearDown(self):
        self._tmp.cleanup()

    def _file_press(self, name, stock, crash=None):
        return _FileDualPress(self.pdir, name, stock, crash=crash)

    def _fork_runner(self, press, stock, crash, max_bands=64, jobs=None):
        pid = os.fork()
        if pid == 0:
            try:
                queue = PressQueue.open(self.qdir)
                if jobs:
                    for spec in jobs:
                        queue.submit(*spec[:2], **spec[2])
                drivers = {
                    self.A: _FileDualPress(self.pdir, self.A, None),
                    self.B: _FileDualPress(self.pdir, self.B, None),
                }
                drivers[press].set_stock(stock)
                if crash is not None:
                    drivers[press].crash = crash
                queue.run_on(press, drivers, max_bands)
                queue.close()
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 2:
            raise AssertionError('runner child failed')
        return status

    def test_killed_mid_submit_then_same_name_retry_prints(self):
        q = PressQueue.create(self.qdir, presses=[self.A, self.B])
        q.close()
        import proof_png
        pid = os.fork()
        if pid == 0:
            try:
                queue = PressQueue.open(self.qdir)
                original = proof_png.PressQueue._write_job_bands

                def dying(self, job_id, width, height, pixels):
                    original(self, job_id, width, height, pixels)
                    if job_id == 1:
                        os.kill(os.getpid(), signal.SIGKILL)

                proof_png.PressQueue._write_job_bands = dying
                queue.submit(
                    'half', BytesIO(encode_png(
                        lcg_pixels(2048, 1024, 9), 2048, 1024)),
                    stock='coated')
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertTrue(os.WIFSIGNALED(status))
        q2 = PressQueue.open(self.qdir)
        self.assertEqual(q2.jobs(), ())
        # Same name retry succeeds and the reused id's bands print.
        q2.submit('half', BytesIO(self.small_png), stock='coated')
        a = self._file_press(self.A, 'coated')
        b = self._file_press(self.B, None)
        self.assertEqual(q2.run_on(self.A, {self.A: a, self.B: b}, 64), 2)
        self.assertEqual(a.progress('half'), 64)
        q2.close()

    def _setup_urgent_jobs(self):
        q = PressQueue.create(self.qdir, presses=[self.A, self.B])
        q.submit('u-coat', BytesIO(self.small_png),
                 urgent=True, stock='coated')
        q.submit('u-coat-2', BytesIO(self.other_png),
                 urgent=True, stock='coated')
        q.close()

    def test_kill_before_first_band_frees_job_for_other_press(self):
        self._setup_urgent_jobs()
        # A dies before accepting the first band of u-coat.
        self._fork_runner(self.A, 'coated',
                          {'phase': 'before', 'first': True}, max_bands=1)
        a = self._file_press(self.A, None)
        b = self._file_press(self.B, None)
        self.assertEqual(a.progress_map(), {})
        # B has no paper mounted: zero bands.
        q = PressQueue.open(self.qdir)
        self.assertEqual(q.run_on(self.B, {self.A: a, self.B: b}, 64), 0)
        self.assertEqual(b.bands(), [])
        # B loads coated: the untouched urgent job is claimable, and it takes
        # the other coated job first per urgent FIFO? Both are urgent; the
        # originally-attempted u-coat was submitted first -> FIFO picks it.
        b.set_stock('coated')
        # Actually exercise the required story: another coated job goes first
        # while A is gone -- both are legal; assert both print with no dup.
        sent = q.run_on(self.B, {self.A: a, self.B: b}, 64)
        self.assertEqual(sent, 3)
        names = sorted(r['name'] for r in b.bands())
        self.assertEqual(names, ['u-coat', 'u-coat', 'u-coat-2'])
        self.assertTrue(all(c == h for _n, c, h in q.jobs()))
        q.close()

    def test_kill_after_first_band_pins_job_to_original_press(self):
        self._setup_urgent_jobs()
        # A accepts the first band of u-coat (y=0) then dies.
        self._fork_runner(self.A, 'coated',
                          {'phase': 'after', 'first_after': True},
                          max_bands=1)
        a = self._file_press(self.A, None)
        b = self._file_press(self.B, 'coated')
        self.assertEqual(a.progress('u-coat'), 32)
        q = PressQueue.open(self.qdir)
        # B has matching coated paper but cannot take the started job.
        self.assertEqual(q.run_on(self.B, {self.A: a, self.B: b}, 64), 1)
        self.assertEqual(
            sorted(r['name'] for r in b.bands()), ['u-coat-2'])
        # A restocks coated and resumes at the second band (never resends).
        a.set_stock('coated')
        self.assertEqual(q.run_on(self.A, {self.A: a, self.B: b}, 64), 1)
        a_records = [r for r in a.bands() if r['name'] == 'u-coat']
        self.assertEqual([(r['y'], r['rows']) for r in a_records],
                         [(0, 32), (32, 32)])
        self.assertEqual(a.progress('u-coat'), 64)
        # Band payloads match the source pixels exactly, once each.
        for rec in a_records:
            y, rows = rec['y'], rec['rows']
            expected = self.small[y * 32:(y + rows) * 32]
            self.assertEqual(bytes.fromhex(rec['data']), expected)
        self.assertTrue(all(c == h for _n, c, h in q.jobs()))
        leftovers = [n for n in os.listdir(self.qdir)
                     if n.startswith('press.l.') or n.startswith('press.tmp')]
        self.assertEqual(leftovers, [])
        self.assertLessEqual(q.directory_size(), 6.5 * 1024 * 1024)
        q.close()

    def test_zero_progress_claim_lapses_only_after_death(self):
        # While a live lease exists (simulated by a blocked in-process press),
        # reopening elsewhere must not hand the job to the other press.
        q = PressQueue.create(self.qdir, presses=[self.A, self.B])
        q.submit('u', BytesIO(self.other_png), urgent=True, stock='coated')
        q.close()
        gate = threading.Event()
        q1 = PressQueue.open(self.qdir)
        a = FakePressLocal(self.A, 'coated', gate)
        b = FakePressLocal(self.B, 'coated', threading.Event())
        drv = {self.A: a, self.B: b}
        result = {}

        def run_a():
            result['a'] = q1.run_on(self.A, drv, 1)

        t = threading.Thread(target=run_a)
        t.start()
        while not a.calls and time.time() < time.time() + 10:
            time.sleep(0.01)
        # A second, independent operator sees the live lease and skips u.
        q2 = PressQueue.open(self.qdir)
        self.assertEqual(q2.run_on(self.B, drv, 64), 0)
        gate.set()
        t.join(timeout=10)
        self.assertEqual(result['a'], 1)
        q1.close()
        q2.close()


class FakePressLocal:
    def __init__(self, name, stock, gate):
        self.name = name
        self._stock = stock
        self.gate = gate
        self.progress_state = {}
        self.calls = []

    def stock(self):
        return self._stock

    def progress(self, name):
        return self.progress_state.get(name, 0)

    def write(self, name, y, width, rows, pixels):
        self.calls.append((name, y))
        if not self.gate.wait(timeout=10):
            raise OSError('blocked')
        self.progress_state[name] = y + rows
        return y + rows


class _FileDualPress:
    """File-backed two-press driver surviving fork/SIGKILL."""

    def __init__(self, state_dir, name, stock, crash=None):
        self.name = name
        self._stock = stock
        self.crash = crash
        self._progress = os.path.join(state_dir, f'progress.{name}.json')
        self._bands = os.path.join(state_dir, f'bands.{name}.jsonl')

    def set_stock(self, stock):
        self._stock = stock

    def stock(self):
        return self._stock

    def _load(self):
        try:
            with open(self._progress, 'rb') as handle:
                return json.loads(handle.read())
        except FileNotFoundError:
            return {}

    def progress(self, name):
        return self._load().get(name, 0)

    def progress_map(self):
        return self._load()

    def write(self, name, y, width, rows, pixels):
        crash = self.crash
        if crash and crash.get('phase') == 'before' and crash.get('first'):
            os.kill(os.getpid(), signal.SIGKILL)
        state = self._load()
        current = state.get(name, 0)
        if y != current:
            raise OSError(f'{self.name}: non-contiguous y={y}')
        total = y + rows
        state[name] = total
        tmp = self._progress + '.tmp'
        with open(tmp, 'w') as handle:
            json.dump(state, handle)
        os.rename(tmp, self._progress)
        with open(self._bands, 'ab') as handle:
            handle.write((json.dumps({
                'name': name, 'y': y, 'w': width, 'rows': rows,
                'data': bytes(pixels).hex()}) + '\n').encode('ascii'))
        if crash and crash.get('phase') == 'after' and (
                crash.get('first_after') or
                (crash.get('name') == name and crash.get('y') == y)):
            os.kill(os.getpid(), signal.SIGKILL)
        return total

    def bands(self):
        out = []
        if os.path.exists(self._bands):
            with open(self._bands, 'r') as handle:
                for line in handle:
                    out.append(json.loads(line))
        return out


if __name__ == '__main__':
    unittest.main()
