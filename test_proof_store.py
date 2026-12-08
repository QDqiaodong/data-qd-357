"""Functional tests for the revisioned ProofStore."""
from io import BytesIO
import os
import struct
import tempfile
import tracemalloc
import unittest
import zlib

from proof_png import ProofStore, InvalidPNG, MAX_REVISIONS, decode, Raster
from sample import PIXELS, proof as sample_proof


def _chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack(
        '>I', zlib.crc32(kind + data))


def encode_png(pixels, width, height):
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * width:(y + 1) * width])
    return (b'\x89PNG\r\n\x1a\n'
            + _chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
            + _chunk(b'IDAT', zlib.compress(bytes(scanlines)))
            + _chunk(b'IEND', b''))


class OneByteAtATime(BytesIO):
    def read(self, size=-1):
        return super().read(1 if size is None or size < 0 else min(size, 1))


class ProofStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.width = self.height = 64
        self.base = bytes((x * 7 + y * 13) & 255
                          for y in range(self.height) for x in range(self.width))
        with ProofStore.create(self.dir, BytesIO(encode_png(self.base, 64, 64))) as store:
            self.assertEqual(store.revision, 0)

    def tearDown(self):
        self._tmp.cleanup()

    def png(self, pixels, w, h):
        return BytesIO(encode_png(pixels, w, h))

    def window_pixels(self, pixels, left, top, w, h):
        out = bytearray()
        for y in range(top, top + h):
            out += pixels[y * self.width + left:y * self.width + left + w]
        return bytes(out)

    def test_create_requires_empty_directory(self):
        with open(os.path.join(self.dir, 'junk'), 'wb') as handle:
            handle.write(b'x')
        with self.assertRaises(ValueError):
            ProofStore.create(self.dir, self.png(self.base, 64, 64))

    def test_bad_png_and_validation_never_advance_revision(self):
        with ProofStore.open(self.dir) as store:
            rect = (0, 0, 8, 4)
            with self.assertRaises(InvalidPNG):
                store.apply(rect, BytesIO(b'not a png'))
            with self.assertRaisesRegex(ValueError, 'CRC'):
                bad = bytearray(encode_png(bytes(32), 8, 4))
                bad[-1] ^= 1
                store.apply(rect, BytesIO(bytes(bad)))
            with self.assertRaisesRegex(ValueError, 'outside|empty|exceeds 64'):
                store.apply((0, 0, 65, 1), self.png(bytes(65), 65, 1))
            with self.assertRaisesRegex(ValueError, 'empty'):
                store.apply((4, 4, 4, 8), self.png(b'', 0, 4))
            with self.assertRaisesRegex(ValueError, 'outside|exceeds 64'):
                store.apply((0, 0, 8, 65), self.png(bytes(8 * 65), 8, 65))
            with self.assertRaisesRegex(ValueError, 'dimensions do not match'):
                store.apply(rect, self.png(bytes(7 * 4), 7, 4))
            self.assertEqual(store.revision, 0)

    def test_apply_accepts_short_reads_and_tracks_noop_commits(self):
        with ProofStore.open(self.dir) as store:
            rect = (3, 2, 11, 6)
            same = self.window_pixels(self.base, 3, 2, 8, 4)
            self.assertEqual(store.apply(rect, OneByteAtATime(encode_png(same, 8, 4))), 1)
            self.assertEqual(store.revision, 1)
            view = store.view()
            self.assertEqual(view.read(rect), same)
            self.assertTrue(view.reusable(rect))
            new = bytes((v ^ 0x5a) for v in same)
            self.assertEqual(store.apply(rect, self.png(new, 8, 4)), 2)
            self.assertFalse(view.reusable(rect))
            self.assertEqual(view.read(rect), same)
            self.assertEqual(store.view().read(rect), new)
            view.close()

    def test_callback_exception_cancels_commit(self):
        with ProofStore.open(self.dir) as store:
            rect = (1, 1, 5, 3)
            pixels = bytes([9] * 12)

            class Boom(RuntimeError):
                pass

            def boom():
                raise Boom('crew abort')

            with self.assertRaises(Boom):
                store.apply(rect, self.png(pixels, 4, 2), before_publish=boom)
            self.assertEqual(store.revision, 0)
            self.assertEqual(store.view().read(rect),
                             self.window_pixels(self.base, 1, 1, 4, 2))

    def test_reader_during_callback_sees_only_committed_state(self):
        with ProofStore.open(self.dir) as store:
            old_view = store.view()
            rect = (2, 1, 10, 5)
            old = self.window_pixels(self.base, 2, 1, 8, 4)
            new = bytes((v + 11) & 255 for v in old)
            during = {}

            def callback():
                during['read'] = old_view.read(rect)
                during['reusable'] = old_view.reusable(rect)
                current = store.view()
                during['current'] = current.read(rect)
                current.close()
                self.assertEqual(store.revision, 0)

            self.assertEqual(
                store.apply(rect, self.png(new, 8, 4), before_publish=callback), 1)
            self.assertEqual(during['read'], old)
            self.assertTrue(during['reusable'])
            self.assertEqual(during['current'], old)
            self.assertFalse(old_view.reusable(rect))
            old_view.close()

    def test_reusable_rules_and_partial_overlap(self):
        with ProofStore.open(self.dir) as store:
            view = store.view()
            self.assertTrue(view.reusable((0, 0, 16, 16)))
            # A change fully outside the window does not invalidate it.
            outside = bytes([77] * 16)
            store.apply((40, 40, 48, 42), self.png(outside, 8, 2))
            self.assertTrue(view.reusable((0, 0, 16, 16)))
            self.assertFalse(view.reusable((40, 40, 48, 42)))
            # One overlapping pixel is enough to force resampling.
            touching = bytes([88] * 4)
            store.apply((15, 15, 17, 17), self.png(touching, 2, 2))
            self.assertFalse(view.reusable((0, 0, 16, 16)))
            # Rewriting the original values still counts as a real change.
            original = self.window_pixels(self.base, 15, 15, 2, 2)
            store.apply((15, 15, 17, 17), self.png(original, 2, 2))
            self.assertFalse(view.reusable((0, 0, 16, 16)))
            view.close()

    def test_reopen_after_callback_wait_and_after_success(self):
        rect = (4, 5, 12, 9)
        old = self.window_pixels(self.base, 4, 5, 8, 4)
        new = bytes((v ^ 0x33) for v in old)
        release_r, release_w = os.pipe()

        def wait_for_pipe():
            os.read(release_r, 1)

        pid = os.fork()
        if pid == 0:
            try:
                store = ProofStore.open(self.dir)
                store.apply(rect, BytesIO(encode_png(new, 8, 4)),
                            before_publish=wait_for_pipe)
                os._exit(0)
            except BaseException:
                os._exit(2)
        try:
            self._wait_for(lambda: self._writer_blocked(pid))
            with ProofStore.open(self.dir) as reader:
                self.assertEqual(reader.revision, 0)
                view = reader.view()
                self.assertEqual(view.read(rect), old)
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                self.assertEqual(view.read(rect), old)
                self.assertTrue(view.reusable(rect))
                view.close()
            with ProofStore.open(self.dir) as reopened:
                self.assertEqual(reopened.revision, 0)
                self.assertEqual(reopened.view().read(rect), old)
        finally:
            os.close(release_r)
            os.close(release_w)

        # Now let the commit finish, then kill the writer after success.
        pid = os.fork()
        if pid == 0:
            try:
                import time
                store = ProofStore.open(self.dir)
                rev = store.apply(rect, BytesIO(encode_png(new, 8, 4)))
                with open(os.path.join(self.dir, 'committed'), 'wb') as handle:
                    handle.write(str(rev).encode())
                while True:
                    time.sleep(60)
            except BaseException:
                os._exit(2)
        try:
            self._wait_for(lambda: os.path.exists(os.path.join(self.dir, 'committed')))
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        finally:
            committed = os.path.join(self.dir, 'committed')
            if os.path.exists(committed):
                os.unlink(committed)
        with ProofStore.open(self.dir) as store:
            self.assertEqual(store.revision, 1)
            self.assertEqual(store.view().read(rect), new)

    @staticmethod
    def _writer_blocked(pid):
        try:
            with open(f'/proc/{pid}/status') as handle:
                status = handle.read()
        except FileNotFoundError:
            return False
        return 'State:\tS' in status or 'State:\tD' in status

    @staticmethod
    def _wait_for(predicate, timeout=10.0):
        import time
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError('condition was not reached before timeout')

    def test_self_heals_when_writer_dies_after_pixel_flush(self):
        # Two crash windows must both reopen at the old revision.
        rect = (7, 8, 11, 10)
        original = self.window_pixels(self.base, 7, 8, 4, 2)
        changed = bytes((v ^ 0x77) for v in original)

        # Window A: no open view, die between the pixel flush and the
        # metadata publish; the delta is an orphan the sweep would remove.
        pid = os.fork()
        if pid == 0:
            try:
                class DyingStore(ProofStore):
                    def _publish_meta(self):
                        os._exit(9)

                store = DyingStore.open(self.dir)
                store.apply(rect, BytesIO(encode_png(changed, 4, 2)))
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.WEXITSTATUS(status), 9)
        with ProofStore.open(self.dir) as reopened:
            self.assertEqual(reopened.revision, 0)
            self.assertEqual(reopened.view().read(rect), original)
        # The recovered job must still accept further commits.
        with ProofStore.open(self.dir) as store:
            self.assertEqual(store.apply(rect, self.png(changed, 4, 2)), 1)
            self.assertEqual(store.view().read(rect), changed)

        # Window B: die during the callback, before any pixel write.
        release_r, release_w = os.pipe()

        pid = os.fork()
        if pid == 0:
            try:
                store = ProofStore.open(self.dir)
                store.apply(rect, BytesIO(encode_png(original, 4, 2)),
                            before_publish=lambda: os.read(release_r, 1))
                os._exit(0)
            except BaseException:
                os._exit(2)
        try:
            self._wait_for(lambda: self._writer_blocked(pid))
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        finally:
            os.close(release_r)
            os.close(release_w)
        with ProofStore.open(self.dir) as reopened:
            self.assertEqual(reopened.revision, 1)
            self.assertEqual(reopened.view().read(rect), changed)

    def test_restore_then_adjacent_window_reuse(self):
        with ProofStore.open(self.dir) as store:
            old_view = store.view()
            rect = (4, 5, 12, 9)
            neighbor = (12, 5, 20, 9)
            original = self.window_pixels(self.base, 4, 5, 8, 4)
            changed = bytes((v + 40) & 255 for v in original)
            store.apply(rect, self.png(changed, 8, 4))
            store.apply(rect, self.png(original, 8, 4))
            neighbor_png = self.png(self.window_pixels(self.base, 12, 5, 8, 4), 8, 4)
            store.apply(neighbor, neighbor_png)
            current = store.view()
            self.assertEqual(current.read(rect), original)
            self.assertEqual(old_view.read(rect), original)
            self.assertFalse(old_view.reusable(rect))
            self.assertTrue(old_view.reusable(neighbor))
            self.assertTrue(current.reusable(rect))
            old_view.close()
            current.close()

    def test_compact_preserves_open_views_and_reuse_conclusions(self):
        with ProofStore.open(self.dir) as store:
            view0 = store.view()
            rect = (2, 3, 10, 7)
            original = self.window_pixels(self.base, 2, 3, 8, 4)
            values = original
            for i in range(1, 12):
                values = bytes((v + i) & 255 for v in values)
                store.apply(rect, self.png(values, 8, 4))
            view_latest = store.view()
            pinned_latest = bytes(values)
            mid_rect = (20, 20, 24, 22)
            mid_before = self.window_pixels(self.base, 20, 20, 4, 2)
            store.apply(mid_rect, self.png(bytes([5] * 8), 4, 2))
            store.compact()
            self.assertEqual(store.revision, 12)
            self.assertEqual(view0.read(rect), original)
            self.assertEqual(view_latest.read(rect), pinned_latest)
            self.assertFalse(view0.reusable(rect))
            self.assertFalse(view0.reusable(mid_rect))
            self.assertFalse(view_latest.reusable(mid_rect))
            self.assertEqual(view_latest.read(mid_rect), mid_before)
            # More commits and another compact must keep both views valid.
            for i in range(3):
                values = bytes((v ^ (i + 1)) & 255 for v in values)
                store.apply(rect, self.png(values, 8, 4))
            store.compact()
            self.assertEqual(view0.read(rect), original)
            self.assertEqual(view_latest.read(rect), pinned_latest)
            self.assertEqual(store.view().read(rect), values)
            view0.close()
            view_latest.close()
            store.compact()

    def test_overlapping_windows_reconstruct_pixel_history(self):
        with ProofStore.open(self.dir) as store:
            view0 = store.view()
            # Two overlapping 64-limited windows, several interleaved edits.
            rect_a = (0, 0, 10, 10)
            rect_b = (5, 5, 15, 15)
            big = (0, 0, 20, 20)
            # The base pattern contains every byte value, so correctness is
            # checked against independent snapshots rather than fill values.
            snapshot_a = self.window_pixels(self.base, 0, 0, 10, 10)
            snapshot_b = self.window_pixels(self.base, 5, 5, 10, 10)
            fills = (101, 202, 66, 244)
            store.apply(rect_a, self.png(bytes([fills[0]]) * 100, 10, 10))
            store.apply(rect_b, self.png(bytes([fills[1]]) * 100, 10, 10))
            store.apply(rect_a, self.png(bytes([fills[2]]) * 100, 10, 10))
            view_mid = store.view()
            store.apply(rect_b, self.png(bytes([fills[3]]) * 100, 10, 10))
            expected0 = self.window_pixels(self.base, 0, 0, 20, 20)
            self.assertEqual(view0.read(big), expected0)
            self.assertEqual(view0.read(rect_a), snapshot_a)
            self.assertEqual(view0.read(rect_b), snapshot_b)

            def frame_with(fill_a, fill_b):
                frame = bytearray(self.base)
                # Paint B first, then A: at the mid pin A's commit is the
                # later one, so A wins their overlap.
                for y in range(5, 15):
                    for x in range(5, 15):
                        frame[y * 64 + x] = fill_b
                for y in range(10):
                    for x in range(10):
                        frame[y * 64 + x] = fill_a
                return self.window_pixels(bytes(frame), 0, 0, 20, 20)

            # Pin state for view_mid (rev 3): A holds the third fill and,
            # being the latest commit, wins the overlap (5..9, 5..9); B holds
            # the second fill outside A.
            expected_mid = frame_with(fills[2], fills[1])
            self.assertEqual(view_mid.read(big), expected_mid)
            # Current (rev 4): B's fourth fill now wins the overlap.
            frame = bytearray(self.base)
            for y in range(10):
                for x in range(10):
                    frame[y * 64 + x] = fills[2]
            for y in range(5, 15):
                for x in range(5, 15):
                    frame[y * 64 + x] = fills[3]
            current = self.window_pixels(bytes(frame), 0, 0, 20, 20)
            self.assertEqual(store.view().read(big), current)
            # Baselines after compact must reproduce the same pinned bytes.
            store.compact()
            self.assertEqual(view0.read(big), expected0)
            self.assertEqual(view_mid.read(big), expected_mid)
            self.assertTrue(view0.reusable((16, 16, 20, 20)))
            self.assertFalse(view0.reusable(big))
            view0.close()
            view_mid.close()

    def test_long_lived_store_observes_child_process_revision(self):
        with ProofStore.open(self.dir) as store:
            view = store.view()
            rect = (3, 4, 9, 8)
            new = bytes([123] * 24)
            pid = os.fork()
            if pid == 0:
                try:
                    child = ProofStore.open(self.dir)
                    child.apply(rect, BytesIO(encode_png(new, 6, 4)))
                    child.close()
                    os._exit(0)
                except BaseException:
                    os._exit(2)
            os.waitpid(pid, 0)
            # The parent instance must adopt the child's published revision.
            self.assertEqual(store.revision, 1)
            fresh = store.view()
            self.assertEqual(fresh.revision, 1)
            self.assertEqual(fresh.read(rect), new)
            # The previously pinned view still reads the old bytes.
            self.assertEqual(view.read(rect),
                             self.window_pixels(self.base, 3, 4, 6, 4))
            # And the parent's next commit continues numbering correctly.
            self.assertEqual(store.apply(rect, self.png(bytes([9]) * 24, 6, 4)), 2)
            self.assertEqual(store.revision, 2)
            view.close()
            fresh.close()

    def test_noop_commit_advances_revision_but_keeps_reuse(self):
        with ProofStore.open(self.dir) as store:
            view = store.view()
            rect = (1, 2, 5, 6)
            same = self.window_pixels(self.base, 1, 2, 4, 4)
            self.assertEqual(store.apply(rect, self.png(same, 4, 4)), 1)
            self.assertEqual(store.revision, 1)
            self.assertTrue(view.reusable(rect))
            self.assertEqual(view.read(rect), same)
            view.close()

    def test_revision_limit(self):
        with ProofStore.open(self.dir) as store:
            rect = (0, 0, 2, 2)
            for rev in range(1, MAX_REVISIONS + 1):
                store.apply(rect, self.png(bytes([rev & 255] * 4), 2, 2))
            self.assertEqual(store.revision, MAX_REVISIONS)
            with self.assertRaises(RuntimeError):
                store.apply(rect, self.png(bytes([1]) * 4, 2, 2))
            self.assertEqual(store.revision, MAX_REVISIONS)

    def test_closed_view_and_store(self):
        with ProofStore.open(self.dir) as store:
            view = store.view()
            view.close()
            with self.assertRaises(ValueError):
                view.read((0, 0, 1, 1))
            with self.assertRaises(ValueError):
                view.reusable((0, 0, 1, 1))
            view.close()

    def test_all_files_live_inside_job_directory(self):
        with ProofStore.open(self.dir) as store:
            store.apply((0, 0, 4, 4), self.png(bytes(range(16)), 4, 4))
            store.view().close()
            store.compact()
        for root, dirs, files in os.walk(self.dir):
            if root != self.dir:
                self.assertEqual(os.path.dirname(root), self.dir)
            for name in files:
                self.assertTrue(name.startswith('proof.'))


class DecodeContractTests(unittest.TestCase):
    def test_original_3x5_sample_still_decodes(self):
        raster = decode(BytesIO(sample_proof()))
        self.assertIsInstance(raster, Raster)
        self.assertEqual((raster.width, raster.height), (3, 5))
        self.assertEqual(raster.pixels, PIXELS)
        self.assertEqual(list(raster.pixels),
                         [10, 20, 30, 20, 25, 30, 40, 20, 25, 50, 20, 30, 52, 25, 35])


class LargeImageTests(unittest.TestCase):
    def test_2048_image_space_and_memory_budgets(self):
        size = 2048
        directory = tempfile.mkdtemp()
        try:
            rng = bytearray(size * size)
            seed = 1234567
            for i in range(len(rng)):
                seed = (1103515245 * seed + 12345) & 0x7fffffff
                rng[i] = (seed >> 16) & 255
            full = encode_png(bytes(rng), size, size)
            with ProofStore.create(directory, BytesIO(full)) as store:
                self.assertEqual(store.revision, 0)
                view = store.view()
                rect = (100, 200, 164, 264)
                old = b''.join(bytes(rng[(200 + y) * size + 100:(200 + y) * size + 164])
                               for y in range(64))
                self.assertEqual(view.read(rect), old)
                for rev in range(1, MAX_REVISIONS + 1):
                    new = bytes((v ^ (rev & 255)) for v in old)
                    store.apply(rect, BytesIO(encode_png(new, 64, 64)))
                    if rev % 97 == 0:
                        store.compact()
                self.assertEqual(store.revision, MAX_REVISIONS)
                self.assertFalse(view.reusable(rect))
                self.assertEqual(view.read(rect), old)
                current = store.view()
                self.assertEqual(current.read(rect),
                                 bytes((v ^ (MAX_REVISIONS & 255)) for v in old))
                store.compact()

                def directory_bytes():
                    total = 0
                    for name in os.listdir(directory):
                        total += os.lstat(os.path.join(directory, name)).st_blocks * 512
                    return total

                self.assertLessEqual(directory_bytes(), 6 * 1024 * 1024)

                tracemalloc.start()
                base, _ = tracemalloc.get_traced_memory()
                data = view.read(rect)
                _, peak = tracemalloc.get_traced_memory()
                self.assertLessEqual(peak - base, 384 * 1024)
                self.assertEqual(len(data), 64 * 64)
                tracemalloc.stop()

                tracemalloc.start()
                base, _ = tracemalloc.get_traced_memory()
                verdict = view.reusable(rect)
                _, peak = tracemalloc.get_traced_memory()
                self.assertFalse(verdict)
                self.assertLessEqual(peak - base, 384 * 1024)
                tracemalloc.stop()
                view.close()
                current.close()
                store.compact()
                self.assertLessEqual(directory_bytes(), 6 * 1024 * 1024)
        finally:
            import shutil
            shutil.rmtree(directory, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
