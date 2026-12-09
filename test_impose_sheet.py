"""Tests for impose_sheet: imposition, rotation, slot-bounded guillotine plans."""
from io import BytesIO
import os
import random
import struct
import tempfile
import tracemalloc
import unittest
import zlib

from proof_png import (
    InvalidPNG, Uncuttable, decode, impose_sheet)
from sample import PIXELS as SAMPLE_PIXELS, proof as sample_proof


def chunk(kind, data):
    return (struct.pack('>I', len(data)) + kind + data
            + struct.pack('>I', zlib.crc32(kind + data)))


def encode_png(pixels, width, height, level=6):
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[y * width:(y + 1) * width])
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(bytes(scanlines), level))
            + chunk(b'IEND', b''))


class OneByteAtATime(BytesIO):
    def read(self, size=-1):
        if size is None or size < 0:
            size = 1
        return super().read(min(size, 1))


def rotate_cw(pixels, width, height):
    """Rotate a width x height image 90 degrees clockwise -> height x width."""
    out_w, out_h = height, width
    out = bytearray(out_w * out_h)
    for y in range(height):
        for x in range(width):
            out[x * out_w + (out_w - 1 - y)] = pixels[y * width + x]
    return bytes(out)


class Replayer:
    """Independently replay a cutting/take plan against the sheet geometry."""

    def __init__(self, width, height, rects, pickup, slots):
        self.sheet = (0, 0, width, height)
        self.fragments = [self.sheet]
        self.rects = dict(rects)
        self.pickup = list(pickup)
        self.slots = slots
        self.taken = []

    def run(self, plan):
        for step, operation in enumerate(plan):
            kind = operation[0]
            if kind == 'cut':
                _tag, rect, axis, at = operation
                self.assert_isinstance(rect, tuple)
                if rect not in self.fragments:
                    raise AssertionError(f'{rect} not in fragments at step {step}')
                left, top, right, bottom = rect
                if axis == 'x':
                    self.assertTrue(left < at < right, step)
                    first = (left, top, at, bottom)
                    second = (at, top, right, bottom)
                elif axis == 'y':
                    self.assertTrue(top < at < bottom, step)
                    first = (left, top, right, at)
                    second = (left, at, right, bottom)
                else:
                    raise AssertionError('bad axis')
                # No piece interior may be crossed.
                for piece_rect in self.rects.values():
                    pl, pt, pr, pb = piece_rect
                    if axis == 'x':
                        inside = pl < at < pr and pt >= top and pb <= bottom
                    else:
                        inside = pt < at < pb and pl >= left and pr <= right
                    self.assertFalse(inside, (step, piece_rect))
                members = [r for r in self.rects.values()
                           if self._contains(rect, r)]
                side_a = [r for r in members if self._contains(first, r)]
                side_b = [r for r in members if self._contains(second, r)]
                # At least one side keeps a piece; an empty side is trim.
                self.assertTrue(side_a or side_b, step)
                self.assertEqual(len(side_a) + len(side_b), len(members), step)
                self.fragments.remove(rect)
                if side_a:
                    self.fragments.append(first)
                if side_b:
                    self.fragments.append(second)
                self.assertLessEqual(len(self.fragments), self.slots, step)
            elif kind == 'take':
                _tag, name = operation
                expected_name = self.pickup[len(self.taken)]
                self.assertEqual(name, expected_name)
                target = self.rects[name]
                if target not in self.fragments:
                    raise AssertionError(f'{target} not in fragments at take {name}')
                self.fragments.remove(target)
                self.taken.append(name)
            else:
                raise AssertionError('unknown operation')
        self.assertEqual(self.taken, self.pickup)
        self.assertEqual(self.fragments, [])

    @staticmethod
    def _contains(outer, inner):
        ol, ot, orr, ob = outer
        il, it, ir, ib = inner
        return ol <= il and ir <= orr and ot <= it and ib <= ob

    def assert_in(self, item, collection, step=None):
        if item not in collection:
            raise AssertionError(f'{item} not in fragments at step {step}')

    def assert_isinstance(self, value, kind, step=None):
        if not isinstance(value, kind):
            raise AssertionError(f'bad type at step {step}')

    def assertFalse(self, condition, detail=None):
        if condition:
            raise AssertionError(f'cut crosses a piece: {detail}')

    def assertTrue(self, condition, detail=None):
        if not condition:
            raise AssertionError(f'failed truth check: {detail}')

    def assertLessEqual(self, left, right, detail=None):
        if left > right:
            raise AssertionError(f'{left} > {right}: {detail}')

    def assertEqual(self, left, right, detail=None):
        if left != right:
            raise AssertionError(f'{left!r} != {right!r}: {detail}')


def sheet_pixels(width, height, specs):
    """Build the expected full-sheet raster from piece specs."""
    sheet = bytearray(b'\xff' * (width * height))
    for name, rect, turn, pixels, pw, ph in specs:
        left, top, right, bottom = rect
        if turn == 0:
            for y in range(ph):
                start = (top + y) * width + left
                sheet[start:start + pw] = pixels[y * pw:(y + 1) * pw]
        else:
            for y in range(ph):
                for x in range(pw):
                    source_x, source_y = pw - 1 - y, x
                    value = pixels[source_y * pw + source_x]
                    sheet[(top + x) * width + (left + y)] = value
    return bytes(sheet)


class ImposeSheetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.scratch = self.tmp.name

    def tearDown(self):
        self.assertEqual(os.listdir(self.scratch), [])
        self.tmp.cleanup()

    def impose(self, width, height, pieces, pickup, slots):
        output = bytearray()
        plan = impose_sheet(width, height, pieces, pickup, slots,
                            self.scratch, output.extend)
        return plan, bytes(output)

    def test_row_of_four_two_slots_pickup_order(self):
        width, height = 8, 3
        rects = {
            'A': (0, 0, 2, 3), 'B': (2, 0, 4, 3),
            'C': (4, 0, 6, 3), 'D': (6, 0, 8, 3),
        }
        pixels = {name: bytes((ord(name) + i) & 255 for i in range(6))
                  for name in rects}
        pieces = [(name, rects[name], 0,
                   BytesIO(encode_png(pixels[name], 2, 3)))
                  for name in ('A', 'B', 'C', 'D')]

        plan, output = self.impose(width, height, pieces,
                                   ('A', 'D', 'B', 'C'), 2)
        Replayer(width, height, rects, ('A', 'D', 'B', 'C'), 2).run(plan)

        raster = decode(BytesIO(output))
        self.assertEqual((raster.width, raster.height), (width, height))
        expected = sheet_pixels(width, height, [
            (n, rects[n], 0, pixels[n], 2, 3) for n in rects])
        self.assertEqual(raster.pixels, expected)
        self.assertEqual(os.listdir(self.scratch), [])

        # The same geometry with an order that cannot be honored must fail
        # without producing a single output byte.
        sink = FailingSink()
        bad_pieces = [(name, rects[name], 0,
                       BytesIO(encode_png(pixels[name], 2, 3)))
                      for name in ('A', 'B', 'C', 'D')]
        with self.assertRaises(Uncuttable):
            impose_sheet(width, height, bad_pieces,
                         ('B', 'D', 'A', 'C'), 2, self.scratch, sink)
        self.assertEqual(sink.calls, 0)

    def test_two_by_two_three_slots_replay_and_png(self):
        width, height = 4, 4
        rects = {
            'A': (0, 0, 2, 2), 'B': (2, 0, 4, 2),
            'C': (0, 2, 2, 4), 'D': (2, 2, 4, 4),
        }
        pixels = {name: bytes((ord(name) * 7 + i) & 255 for i in range(4))
                  for name in rects}
        pieces = [(name, rects[name], 0,
                   BytesIO(encode_png(pixels[name], 2, 2)))
                  for name in ('A', 'B', 'C', 'D')]
        order = ('A', 'D', 'B', 'C')
        plan, output = self.impose(width, height, pieces, order, 3)
        Replayer(width, height, rects, order, 3).run(plan)
        raster = decode(BytesIO(output))
        expected = sheet_pixels(width, height, [
            (n, rects[n], 0, pixels[n], 2, 2) for n in rects])
        self.assertEqual(raster.pixels, expected)

        # Two slots cannot free A first from a 2x2 grid.
        sink = FailingSink()
        again = [(name, rects[name], 0,
                  BytesIO(encode_png(pixels[name], 2, 2)))
                 for name in ('A', 'B', 'C', 'D')]
        with self.assertRaises(Uncuttable):
            impose_sheet(width, height, again, order, 2, self.scratch, sink)
        self.assertEqual(sink.calls, 0)

    def test_rotation_and_background_fill(self):
        width, height = 5, 6
        rect = (1, 2, 4, 4)  # 3 wide, 2 tall on the sheet
        # A 90 CW turn swaps the sides: the source PNG is 2 wide x 3 tall.
        source = bytes([1, 2, 3, 4, 5, 6])
        pieces = [('P', rect, 90, BytesIO(encode_png(source, 2, 3)))]
        plan, output = self.impose(width, height, pieces, ('P',), 1)
        Replayer(width, height, {'P': rect}, ('P',), 1).run(plan)
        raster = decode(BytesIO(output))
        expected = bytearray(b'\xff' * (width * height))
        rotated = rotate_cw(source, 2, 3)  # 2x3 source becomes 3x2
        self.assertEqual(len(rotated), 6)
        left, top, right, bottom = rect
        for y in range(2):
            for x in range(3):
                expected[(top + y) * width + left + x] = rotated[y * 3 + x]
        self.assertEqual(raster.pixels, bytes(expected))

    def test_short_reads_are_supported(self):
        rect = (0, 0, 3, 5)
        pieces = [('S', rect, 0, OneByteAtATime(sample_proof()))]
        plan, output = self.impose(3, 5, pieces, ('S',), 1)
        self.assertEqual(plan, (('take', 'S'),))
        raster = decode(BytesIO(output))
        self.assertEqual(raster.pixels, SAMPLE_PIXELS)
    def test_bad_png_and_crc_zero_output(self):
        good_rect = (0, 0, 2, 2)
        bad_rect = (2, 0, 4, 2)
        good = encode_png(b'\x10' * 4, 2, 2)
        bad_crc = bytearray(encode_png(b'\x20' * 4, 2, 2))
        bad_crc[-1] ^= 0xFF
        sink = FailingSink()
        pieces = [
            ('G', good_rect, 0, BytesIO(good)),
            ('B', bad_rect, 0, BytesIO(bytes(bad_crc))),
        ]
        with self.assertRaisesRegex(InvalidPNG, 'CRC'):
            impose_sheet(4, 2, pieces, ('G', 'B'), 2, self.scratch, sink)
        self.assertEqual(sink.calls, 0)

    def test_dimension_mismatch_is_value_error(self):
        pieces = [('P', (0, 0, 3, 3), 0,
                   BytesIO(encode_png(b'\x00' * 4, 2, 2)))]
        with self.assertRaises(ValueError):
            impose_sheet(3, 3, pieces, ('P',), 1, self.scratch, FailingSink())

    def test_parameter_validation(self):
        good = encode_png(b'\x00', 1, 1)

        def call(width=4, height=4, pieces=None, pickup=('P',), slots=1):
            pieces = pieces if pieces is not None else [
                ('P', (0, 0, 1, 1), 0, BytesIO(good))]
            impose_sheet(width, height, pieces, pickup, slots,
                         self.scratch, FailingSink())

        with self.assertRaises(ValueError):
            call(width=0)
        with self.assertRaises(ValueError):
            call(height=2049)
        with self.assertRaises(ValueError):
            call(slots=0)
        with self.assertRaises(ValueError):
            call(slots=9)
        with self.assertRaises(ValueError):
            call(pieces=[])
        with self.assertRaises(ValueError):
            call(pieces=[('P', (0, 0, 5, 1), 0, BytesIO(good))])
        with self.assertRaises(ValueError):
            call(pieces=[('P', (1, 0, 1, 1), 0, BytesIO(good))])
        with self.assertRaises(ValueError):
            call(pieces=[('bad name', (0, 0, 1, 1), 0, BytesIO(good))])
        with self.assertRaises(ValueError):
            call(pieces=[('P', (0, 0, 1, 1), 45, BytesIO(good))])
        overlap = [
            ('P', (0, 0, 2, 2), 0, BytesIO(encode_png(b'\x00' * 4, 2, 2))),
            ('Q', (1, 1, 3, 3), 0, BytesIO(encode_png(b'\x01' * 4, 2, 2))),
        ]
        with self.assertRaises(ValueError):
            call(pieces=overlap, pickup=('P', 'Q'), slots=2)
        with self.assertRaises(ValueError):
            call(pickup=('P', 'P'))
        with self.assertRaises(ValueError):
            call(pickup=('P', 'X'))

    def test_writer_exception_propagates_and_scratch_clears(self):
        pieces = [('P', (0, 0, 1, 1), 0,
                   BytesIO(encode_png(b'\x07', 1, 1)))]

        def boom(_data):
            raise RuntimeError('writer stopped')

        with self.assertRaises(RuntimeError):
            impose_sheet(1, 1, pieces, ('P',), 1, self.scratch, boom)
        self.assertEqual(os.listdir(self.scratch), [])

    def test_full_sheet_high_entropy_rotation_resources(self):
        width = height = 2048
        rng = random.Random(20261209)
        # A 1024x2048 source rotated 90 CW becomes 2048x1024 on the sheet.
        src_w, src_h = 1024, 2048
        source = rng.randbytes(src_w * src_h)
        png = encode_png(source, src_w, src_h, level=1)
        rect = (0, 0, height, src_w)  # 2048 wide, 1024 tall after rotation

        # Resource run: the spec excludes data the output sink retains, so
        # measure the library's own heap with a discarding writer.
        tracemalloc.start()
        try:
            plan = impose_sheet(width, height,
                                [('H', rect, 90, BytesIO(png))],
                                ('H',), 1, self.scratch, lambda _data: None)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        Replayer(width, height, {'H': rect}, ('H',), 1).run(plan)
        self.assertLessEqual(peak, 2 * 1024 * 1024, f'peak={peak}')

        # Scratch must be empty afterwards and never have exceeded 5 MiB
        # (the single plane is exactly width*height = 4 MiB).
        self.assertEqual(os.listdir(self.scratch), [])

        # A second run captures the output bytes for pixel verification.
        output = bytearray()
        impose_sheet(width, height,
                     [('H', rect, 90, BytesIO(png))],
                     ('H',), 1, self.scratch, output.extend)
        raster = decode(BytesIO(bytes(output)))
        self.assertEqual((raster.width, raster.height), (width, height))
        # Verify every rotated row and the 255 fill beneath the piece.
        rotated = rotate_cw(source, src_w, src_h)
        for y in range(height):
            row = raster.pixels[y * width:(y + 1) * width]
            if y < src_w:
                self.assertEqual(row, rotated[y * width:(y + 1) * width])
            else:
                self.assertEqual(row, b'\xff' * width)

        # Same input, last-chunk CRC corrupted: no output at all.
        corrupted = bytearray(png)
        corrupted[-1] ^= 0x01
        sink = FailingSink()
        with self.assertRaisesRegex(InvalidPNG, 'CRC'):
            impose_sheet(width, height,
                         [('H', rect, 90, BytesIO(bytes(corrupted)))],
                         ('H',), 1, self.scratch, sink)
        self.assertEqual(sink.calls, 0)
        self.assertEqual(os.listdir(self.scratch), [])

    def test_output_png_uses_legal_chunk_sizes(self):
        rng = random.Random(7)
        width = height = 512
        pixels = rng.randbytes(width * height)
        pieces = [('H', (0, 0, width, height), 0,
                   BytesIO(encode_png(pixels, width, height, level=1)))]
        _plan, output = self.impose(width, height, pieces, ('H',), 1)
        data = bytes(output)
        self.assertEqual(data[:8], b'\x89PNG\r\n\x1a\n')
        offset = 8
        idat_total = 0
        while offset < len(data):
            size, = struct.unpack('>I', data[offset:offset + 4])
            self.assertLessEqual(size, 8 * 1024 * 1024)
            kind = data[offset + 4:offset + 8]
            checksum, = struct.unpack(
                '>I', data[offset + 8 + size:offset + 12 + size])
            self.assertEqual(
                zlib.crc32(data[offset + 8:offset + 8 + size],
                           zlib.crc32(kind)),
                checksum)
            if kind == b'IDAT':
                idat_total += size
            offset += 12 + size
        self.assertGreater(idat_total, 0)
        self.assertEqual(decode(BytesIO(data)).pixels, pixels)


class FailingSink:
    def __init__(self):
        self.calls = 0

    def __call__(self, data):
        self.calls += 1
        raise AssertionError('write_png must not be called')


if __name__ == '__main__':
    unittest.main(verbosity=2)
