"""Acceptance and edge-case tests for the bounded TIFF reel delivery API."""
from io import BytesIO
import os
import random
import struct
import tempfile
import tracemalloc
import unittest
import zlib

from proof_png import InvalidTIFF, TIFFReel, decode
from sample import PIXELS as PNG_PIXELS
from sample import proof as png_proof


SHORT = 3
LONG = 4


class TrackingReader:
    def __init__(self, data, mode='normal'):
        self.data = data
        self.mode = mode
        self.calls = []

    def __call__(self, offset, count):
        self.calls.append((offset, count))
        if count > 64 * 1024:
            raise AssertionError('read_at request exceeds 64 KiB')
        if self.mode == 'one':
            return self.data[offset:offset + 1]
        if self.mode == 'short':
            return self.data[offset:offset + min(count, 13)]
        return self.data[offset:offset + count]


class TiffBuilder:
    def __init__(self, endian='<'):
        self.endian = endian
        self.chunks = [bytearray(8)]
        self.position = 8
        self.metadata = {'pages': [], 'ifd_offsets': {}}

    def add(self, data):
        offset = self.position
        self.chunks.append(bytes(data))
        self.position += len(data)
        return offset

    def pack(self, fmt, *values):
        return struct.pack(self.endian + fmt, *values)

    def scalar_field(self, tag, value, field_type=SHORT):
        if field_type == SHORT:
            raw = self.pack('H', value) + b'\x00\x00'
            count = 1
        else:
            raw = self.pack('I', value)
            count = 1
        return tag, field_type, count, raw

    def array_field(self, tag, values, field_type=LONG):
        if field_type == LONG:
            data = self.pack('I' * len(values), *values)
            type_size = 4
        else:
            data = self.pack('H' * len(values), *values)
            type_size = 2
        count = len(values)
        if len(data) <= 4:
            raw = data.ljust(4, b'\x00')
            return tag, field_type, count, raw, None
        offset = self.add(data)
        raw = self.pack('I', offset)
        return tag, field_type, count, raw, (offset, len(data))

    def build(self, specs, chain_order=None):
        specs_by_page = {spec['page']: spec for spec in specs}
        chain = chain_order or [spec['page'] for spec in specs]
        page_data = {}

        for spec in specs:
            width, height, rps = spec['w'], spec['h'], spec['rps']
            pixels = spec['pixels']
            compression = spec.get('compression', 1)
            strip_blobs = []
            for index in range((height + rps - 1) // rps):
                first_row = index * rps
                rows = min(rps, height - first_row)
                raw = pixels[first_row * width:(first_row + rows) * width]
                if compression == 1:
                    blob = raw
                else:
                    blob = zlib.compress(raw, level=spec.get('zlib_level', 6))
                if spec.get('bad_last_trailing') and index == len(
                        range((height + rps - 1) // rps)) - 1:
                    blob = blob + b'X'
                if spec.get('mutate_last') and index == len(
                        range((height + rps - 1) // rps)) - 1:
                    bad = bytearray(blob)
                    bad[len(bad) // 2] ^= 0xFF
                    blob = bytes(bad)
                strip_blobs.append(blob)

            strip_ranges = []
            offsets = []
            counts = []
            for blob in strip_blobs:
                offset = self.add(blob)
                offsets.append(offset)
                counts.append(len(blob))
                strip_ranges.append((offset, len(blob)))

            offset_field = self.array_field(
                273, offsets, spec.get('offset_type', LONG))
            count_field = self.array_field(
                279, counts, spec.get('count_type', LONG))
            fields = [
                self.scalar_field(256, width, LONG if width > 65535 else SHORT),
                self.scalar_field(257, height, LONG if height > 65535 else SHORT),
                self.scalar_field(258, 8),
                self.scalar_field(259, compression),
                self.scalar_field(262, 1),
                self.scalar_field(277, 1),
                self.scalar_field(278, rps, LONG if rps > 65535 else SHORT),
                offset_field[:4],
                count_field[:4],
                (297, SHORT, 2, self.pack('HH', spec['page'], spec['total'])),
            ]
            if spec.get('include_orientation', True):
                fields.append(self.scalar_field(
                    274, spec.get('orientation', 1)))
            if spec.get('include_predictor', True):
                fields.append(self.scalar_field(317, spec.get('predictor', 1)))

            page_data[spec['page']] = (fields, strip_ranges,
                                       offset_field[4], count_field[4])
            self.metadata['pages'].append({
                'page': spec['page'],
                'strips': strip_ranges,
                'offset_array': offset_field[4],
                'count_array': count_field[4],
            })

        entry_count = len(page_data[chain[0]][0])
        block_size = 2 + 12 * entry_count + 4
        ifd_offsets = {
            page: self.position + index * block_size
            for index, page in enumerate(chain)
        }
        self.metadata['ifd_offsets'] = ifd_offsets

        for chain_index, page in enumerate(chain):
            fields = page_data[page][0]
            entries = b''.join(
                self.pack('HHI', tag, field_type, count) + value
                for tag, field_type, count, value in sorted(fields, key=lambda x: x[0]))
            if chain_index + 1 < len(chain):
                next_page = chain[chain_index + 1]
                next_offset = ifd_offsets[next_page]
            else:
                next_offset = 0
            block = (self.pack('H', entry_count) + entries +
                     self.pack('I', next_offset))
            actual_offset = self.add(block)
            assert actual_offset == ifd_offsets[page]

        header = self.chunks[0]
        header[0:2] = b'II' if self.endian == '<' else b'MM'
        struct.pack_into(self.endian + 'H', header, 2, 42)
        struct.pack_into(self.endian + 'I', header, 4, ifd_offsets[chain[0]])
        data = b''.join(chunk if isinstance(chunk, bytes) else bytes(chunk)
                        for chunk in self.chunks)
        return data, self.metadata


def simple_pixels(width, height, seed=0):
    return bytes((x * 17 + y * 31 + seed * 7) & 255
                 for y in range(height) for x in range(width))


class TiffReelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.scratch = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def reel(self, data, reader=None):
        source = reader or TrackingReader(data)
        return TIFFReel(source, len(data), self.scratch), source

    def test_out_of_order_bad_back_then_other_rotated_pair(self):
        front0 = simple_pixels(8, 5, 1)
        bad_back0 = simple_pixels(8, 5, 2)
        front1 = bytes((x * 3 + y * 7 + 20) & 255
                       for y in range(4) for x in range(6))
        stored_back1 = bytes((x * 11 + y * 13 + 3) & 255
                             for y in range(6) for x in range(4))
        specs = [
            {'page': 0, 'total': 4, 'w': 8, 'h': 5, 'rps': 2,
             'compression': 1, 'pixels': front0},
            {'page': 1, 'total': 4, 'w': 8, 'h': 5, 'rps': 2,
             'compression': 8, 'pixels': bad_back0,
             'bad_last_trailing': True},
            {'page': 2, 'total': 4, 'w': 6, 'h': 4, 'rps': 2,
             'compression': 1, 'pixels': front1},
            {'page': 3, 'total': 4, 'w': 4, 'h': 6, 'rps': 2,
             'compression': 8, 'orientation': 6, 'pixels': stored_back1},
        ]
        builder = TiffBuilder('<')
        data, meta = builder.build(specs, chain_order=[3, 0, 2, 1])
        reel, reader = self.reel(data)

        self.assertEqual(reel.pages, (0, 1, 2, 3))
        self.assertEqual(meta['ifd_offsets'], {
            3: meta['ifd_offsets'][3], 0: meta['ifd_offsets'][0],
            2: meta['ifd_offsets'][2], 1: meta['ifd_offsets'][1]})
        self.assertEqual(reel.check(2), (6, 4))
        self.assertEqual(reel.check(3), (6, 4))

        with self.assertRaises(InvalidTIFF) as caught:
            reel.check(1)
        self.assertEqual(caught.exception.code, 'strip_data')
        self.assertEqual(caught.exception.page, 1)
        self.assertEqual(caught.exception.strip, 2)

        first_rows = []

        def first_emit(y, front, back):
            first_rows.append((y, bytes(front), bytes(back)))

        with self.assertRaises(InvalidTIFF) as caught:
            reel.deliver(0, first_emit)
        self.assertEqual(caught.exception.code, 'strip_data')
        self.assertEqual(caught.exception.page, 1)
        self.assertEqual(caught.exception.strip, 2)
        self.assertEqual(first_rows, [])
        self.assertEqual(os.listdir(self.scratch), [])

        second_rows = []

        def second_emit(y, front, back):
            second_rows.append((y, bytes(front), bytes(back)))

        result = reel.deliver(1, second_emit)
        self.assertEqual(result, (6, 4))
        self.assertEqual([y for y, _, _ in second_rows], [0, 1, 2, 3])
        for y, front, back in second_rows:
            self.assertEqual(front, front1[y * 6:(y + 1) * 6])
            expected_back = bytes(
                stored_back1[(5 - column) * 4 + y] for column in range(6))
            self.assertEqual(back, expected_back)
        self.assertEqual(os.listdir(self.scratch), [])

        # A failed paper does not poison later calls or another sheet.
        self.assertEqual(reel.check(2), (6, 4))
        self.assertEqual(os.listdir(self.scratch), [])
        self.assertTrue(reader.calls)

    def test_shape_mismatch_rejects_whole_sheet_without_emit(self):
        front = bytes(range(8 * 6))
        back = bytes((i * 3) & 255 for i in range(7 * 5))
        specs = [
            {'page': 0, 'total': 2, 'w': 8, 'h': 6, 'rps': 3,
             'compression': 1, 'pixels': front},
            {'page': 1, 'total': 2, 'w': 7, 'h': 5, 'rps': 5,
             'compression': 8, 'pixels': back},
        ]
        data, _ = TiffBuilder().build(specs)
        reel, _ = self.reel(data)
        self.assertEqual(reel.check(0), (8, 6))
        self.assertEqual(reel.check(1), (7, 5))

        emitted = []
        with self.assertRaises(InvalidTIFF) as caught:
            reel.deliver(0, lambda y, f, b: emitted.append(y))
        self.assertEqual(caught.exception.code, 'shape')
        self.assertEqual(caught.exception.page, 1)
        self.assertEqual(emitted, [])
        self.assertEqual(os.listdir(self.scratch), [])

    def test_emitter_exception_passes_through_and_reel_remains_usable(self):
        specs = [
            {'page': 0, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8))},
            {'page': 1, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8, 16))},
        ]
        data, _ = TiffBuilder().build(specs)
        reel, _ = self.reel(data)

        class ReceiverAbort(RuntimeError):
            pass

        def abort(_y, _front, _back):
            raise ReceiverAbort('receiver stopped')

        with self.assertRaises(ReceiverAbort):
            reel.deliver(0, abort)
        self.assertEqual(os.listdir(self.scratch), [])

        rows = []
        result = reel.deliver(0, lambda y, f, b: rows.append((y, bytes(f), bytes(b))))
        self.assertEqual(result, (4, 2))
        self.assertEqual(rows, [
            (0, bytes(range(0, 4)), bytes(range(8, 12))),
            (1, bytes(range(4, 8)), bytes(range(12, 16))),
        ])
        self.assertEqual(os.listdir(self.scratch), [])

    def test_profile_and_missing_page_errors(self):
        specs = [
            {'page': 0, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8))},
            {'page': 1, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8, 16))},
        ]
        data, meta = TiffBuilder('<').build(specs)
        data = bytearray(data)
        # Sorted tag 262 (PhotometricInterpretation) is IFD entry index 4.
        photometric_value = meta['ifd_offsets'][0] + 2 + 12 * 4 + 8
        struct.pack_into('<H', data, photometric_value, 2)
        reel, _ = self.reel(bytes(data))
        with self.assertRaises(InvalidTIFF) as caught:
            reel.check(0)
        self.assertEqual(caught.exception.code, 'profile')
        self.assertEqual(caught.exception.page, 0)

        with self.assertRaises(InvalidTIFF) as caught:
            reel.check(42)
        self.assertEqual(caught.exception.code, 'missing_face')
        self.assertEqual(caught.exception.page, 42)

        # The declared total has two paper pairs; page 2 is absent.
        sparse_specs = [
            {'page': 0, 'total': 4, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
            {'page': 1, 'total': 4, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
        ]
        sparse_data, _ = TiffBuilder().build(sparse_specs)
        sparse_reel, _ = self.reel(sparse_data)
        self.assertEqual(sparse_reel.pages, (0, 1))
        with self.assertRaises(ValueError):
            sparse_reel.deliver(2, lambda *args: None)
        with self.assertRaises(InvalidTIFF) as caught:
            sparse_reel.deliver(1, lambda *args: None)
        self.assertEqual(caught.exception.code, 'missing_face')
        self.assertEqual(caught.exception.page, 2)
        self.assertEqual(os.listdir(self.scratch), [])

    def test_big_endian_and_one_byte_short_reads(self):
        front = simple_pixels(5, 3, 4)
        back = simple_pixels(3, 5, 5)
        specs = [
            {'page': 0, 'total': 2, 'w': 5, 'h': 3, 'rps': 1,
             'compression': 1, 'pixels': front},
            {'page': 1, 'total': 2, 'w': 3, 'h': 5, 'rps': 2,
             'compression': 8, 'orientation': 6, 'pixels': back},
        ]
        data, _ = TiffBuilder('>').build(specs, chain_order=[1, 0])
        reader = TrackingReader(data, mode='one')
        reel = TIFFReel(reader, len(data), self.scratch)
        rows = []
        width, height = reel.deliver(0, lambda y, f, b: rows.append(
            (y, bytes(f), bytes(b))))
        self.assertEqual((width, height), (5, 3))
        self.assertEqual(len(rows), 3)
        for y, front_row, back_row in rows:
            self.assertEqual(front_row, front[y * 5:(y + 1) * 5])
            expected_back = bytes(back[(4 - c) * 3 + y] for c in range(5))
            self.assertEqual(back_row, expected_back)
        self.assertTrue(reader.calls)
        self.assertTrue(all(count <= 64 * 1024 for _, count in reader.calls))
        self.assertEqual(os.listdir(self.scratch), [])

    def test_directory_rejections(self):
        bad_header = b'not a tiff' + b'\0' * 10
        with self.assertRaises(InvalidTIFF) as caught:
            TIFFReel(TrackingReader(bad_header), len(bad_header), self.scratch)
        self.assertEqual(caught.exception.code, 'directory')

        specs = [
            {'page': 0, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
            {'page': 1, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
        ]
        data, _ = TiffBuilder().build(specs)
        truncated = data[:len(data) - 20]
        with self.assertRaises(InvalidTIFF) as caught:
            TIFFReel(TrackingReader(truncated), len(truncated), self.scratch)
        self.assertEqual(caught.exception.code, 'directory')

        # A one-IFD cycle: count=1, one inline PageNumber entry, next=itself.
        cycle = bytearray(26)
        cycle[0:2] = struct.pack('<H', 1)
        entry = struct.pack('<HHI', 297, 3, 2) + struct.pack('<HH', 0, 2)
        cycle[2:14] = entry
        struct.pack_into('<I', cycle, 22, 8)
        cycle[0:2] = b'II'
        struct.pack_into('<H', cycle, 2, 42)
        struct.pack_into('<I', cycle, 4, 8)
        with self.assertRaises(InvalidTIFF) as caught:
            TIFFReel(TrackingReader(bytes(cycle)), len(cycle), self.scratch)
        self.assertEqual(caught.exception.code, 'directory')

        duplicate_specs = [
            {'page': 0, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
            {'page': 1, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
        ]
        duplicate_data, duplicate_meta = TiffBuilder().build(duplicate_specs)
        duplicate_data = bytearray(duplicate_data)
        second_ifd = duplicate_meta['ifd_offsets'][1]
        page_number_value = second_ifd + 2 + 12 * 10 + 8
        struct.pack_into('<HH', duplicate_data, page_number_value, 0, 2)
        with self.assertRaises(InvalidTIFF) as caught:
            TIFFReel(TrackingReader(bytes(duplicate_data)),
                     len(duplicate_data), self.scratch)
        self.assertEqual(caught.exception.code, 'directory')

        invalid_page = [
            {'page': 2, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
            {'page': 3, 'total': 2, 'w': 2, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': b'\0' * 4},
        ]
        invalid_data, _ = TiffBuilder().build(invalid_page)
        with self.assertRaises(InvalidTIFF) as caught:
            TIFFReel(TrackingReader(invalid_data), len(invalid_data),
                     self.scratch)
        self.assertEqual(caught.exception.code, 'directory')

    def test_strip_overlap_with_directory_is_strip_data(self):
        specs = [
            {'page': 0, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8))},
            {'page': 1, 'total': 2, 'w': 4, 'h': 2, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(8))},
        ]
        data, meta = TiffBuilder().build(specs)
        data = bytearray(data)
        # Page 0 has one strip; its StripOffsets LONG is inline in the IFD.
        ifd0 = meta['ifd_offsets'][0]
        # Entries are sorted by tag: 256,257,258,259,262,273,...
        # Each entry starts at IFD+2+12*index; tag 273 is the 6th entry.
        entry_offset = ifd0 + 2 + 12 * 5 + 8
        struct.pack_into('<I', data, entry_offset, ifd0)
        reel, _ = self.reel(bytes(data))
        with self.assertRaises(InvalidTIFF) as caught:
            reel.check(0)
        self.assertEqual(caught.exception.code, 'strip_data')
        self.assertEqual(caught.exception.page, 0)
        self.assertEqual(caught.exception.strip, 0)

    def test_overlapping_strip_ranges_are_strip_data(self):
        specs = [
            {'page': 0, 'total': 2, 'w': 4, 'h': 4, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(16))},
            {'page': 1, 'total': 2, 'w': 4, 'h': 4, 'rps': 2,
             'compression': 1, 'pixels': bytes(range(16, 32))},
        ]
        data, meta = TiffBuilder().build(specs)
        data = bytearray(data)
        page_meta = meta['pages'][0]
        array_offset, array_length = page_meta['offset_array']
        first_offset = page_meta['strips'][0][0]
        self.assertEqual(array_length, 8)
        # Point both strip indices at the same eight source bytes.
        struct.pack_into('<II', data, array_offset,
                         first_offset, first_offset)
        reel, _ = self.reel(bytes(data))
        with self.assertRaises(InvalidTIFF) as caught:
            reel.check(0)
        self.assertEqual(caught.exception.code, 'strip_data')
        self.assertEqual(caught.exception.page, 0)
        self.assertIn(caught.exception.strip, (0, 1))
        self.assertEqual(os.listdir(self.scratch), [])

    def test_high_entropy_2048_pair_ranges_peak_and_order(self):
        width = height = 2048
        rng = random.Random(35720261208)
        front = rng.randbytes(width * height)
        back = rng.randbytes(width * height)
        expected_back_rows = [
            bytes(back[(height - 1 - column) * width + row]
                  for column in range(width))
            for row in range(width)
        ]
        specs = [
            {'page': 0, 'total': 2, 'w': width, 'h': height, 'rps': 64,
             'compression': 8, 'orientation': 1, 'pixels': front},
            {'page': 1, 'total': 2, 'w': width, 'h': height, 'rps': 64,
             'compression': 8, 'orientation': 6, 'pixels': back},
        ]
        data, meta = TiffBuilder().build(specs, chain_order=[1, 0])
        reader = TrackingReader(data)
        reel = TIFFReel(reader, len(data), self.scratch)
        reader.calls.clear()

        tracemalloc.start()
        row_count = 0
        scratch_logical = []

        def emit(row, front_row, back_row):
            nonlocal row_count
            self.assertEqual(row, row_count)
            self.assertEqual(front_row, front[row * width:(row + 1) * width])
            self.assertEqual(back_row, expected_back_rows[row])
            row_count += 1
            if row == 0:
                names = os.listdir(self.scratch)
                self.assertEqual(len(names), 2)
                scratch_logical.append(sum(
                    os.stat(os.path.join(self.scratch, name)).st_size
                    for name in names))

        try:
            result = reel.deliver(0, emit)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(result, (2048, 2048))
        self.assertEqual(row_count, 2048)
        self.assertLessEqual(peak, 2 * 1024 * 1024,
                             f'tracemalloc peak was {peak} bytes')
        self.assertLessEqual(scratch_logical[0], 9 * 1024 * 1024)
        self.assertEqual(os.listdir(self.scratch), [])

        for offset, count in reader.calls:
            self.assertLessEqual(count, 64 * 1024)

        # Every declared strip range was read exactly once, with no overlap.
        for page_meta in meta['pages']:
            for strip_index, (start, size) in enumerate(page_meta['strips']):
                end = start + size
                inside = [(offset, count) for offset, count in reader.calls
                          if start <= offset and offset + count <= end]
                self.assertEqual(sum(count for _, count in inside), size,
                                 (page_meta['page'], strip_index))
                cursor = start
                for offset, count in sorted(inside):
                    self.assertEqual(offset, cursor)
                    cursor += count
                self.assertEqual(cursor, end)

        # Repeated checks work and still clean their scratch files.
        self.assertEqual(reel.check(0), (2048, 2048))
        self.assertEqual(reel.check(1), (2048, 2048))
        self.assertEqual(os.listdir(self.scratch), [])

    def test_original_3x5_png_still_decodes(self):
        raster = decode(BytesIO(png_proof()))
        self.assertEqual((raster.width, raster.height), (3, 5))
        self.assertEqual(raster.pixels, PNG_PIXELS)


if __name__ == '__main__':
    unittest.main(verbosity=2)
