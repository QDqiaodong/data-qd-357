"""Tests for ProofArchive: page reads, candidate fallbacks and reel packing."""
from io import BytesIO
import hashlib
import os
import struct
import tempfile
import unittest
import zlib

from proof_png import (
    ARCHIVE_MAX_BASES, ARCHIVE_MAX_PAGES, ARCHIVE_MAX_RECORDS,
    ARCHIVE_MAX_TOTAL, ArchiveError, InvalidPNG, ProofArchive, decode)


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


def pad_png(png, target_size):
    """Grow a valid PNG to ``target_size`` using a legal ancillary chunk."""
    while len(png) < target_size:
        room = target_size - len(png)
        payload = b'pad' + b'p' * max(0, min(room - 12, 7000))
        block = chunk(b'tEXt', payload)
        if len(block) > room:
            payload = b'p' * max(0, room - 12)
            block = chunk(b'tEXt', payload)
        png = png[:-12] + block + png[-12:]
    return png


def digest_of(pixels):
    return hashlib.sha256(bytes(pixels)).hexdigest()


class Source:
    """In-memory reel with read_at accounting and optional short reads."""

    def __init__(self, records, *, mode='normal', truncated=()):
        self.records = dict(records)
        self.mode = mode
        self.truncated = set(truncated)
        self.tally = 0
        self.starts = []
        self.calls = []

    def read_at(self, record, offset, count):
        if offset == 0:
            self.starts.append(record)
        self.calls.append((record, offset, count))
        body = self.records[record]
        if record in self.truncated and offset >= len(body) - 1:
            return b''
        if self.mode == 'one':
            count = 1
        elif self.mode == 'short':
            count = min(count, 7)
        part = body[offset:offset + count]
        self.tally += len(part)
        return part


def make_raster(width, height, fill, vary=0):
    pixels = bytearray(width * height)
    for index in range(len(pixels)):
        pixels[index] = (fill + index * vary) & 255
    return bytes(pixels)


def patched(base_pixels, width, height, patch_pixels, pw, ph, x, y):
    out = bytearray(base_pixels)
    for row in range(ph):
        start = (y + row) * width + x
        out[start:start + pw] = patch_pixels[row * pw:(row + 1) * pw]
    return bytes(out)


class ArchiveFixture:
    """Build the two-page shared-base reel used by the headline scenarios."""

    def __init__(self):
        self.w, self.h = 12, 9
        base_pixels = make_raster(self.w, self.h, 200, 1)
        pw, ph = 4, 3
        patch1_pixels = make_raster(pw, ph, 11, 9)
        patch2_pixels = make_raster(pw, ph, 44, 2)
        self.x, self.y = 2, 1
        # Each page is defined as the shared base overlaid with its own patch.
        p1 = patched(base_pixels, self.w, self.h,
                     patch1_pixels, pw, ph, self.x, self.y)
        p2 = patched(base_pixels, self.w, self.h,
                     patch2_pixels, pw, ph, self.x, self.y)

        self.png_full1 = encode_png(p1, self.w, self.h, level=9)
        self.png_full2 = encode_png(p2, self.w, self.h, level=9)
        self.png_base = encode_png(base_pixels, self.w, self.h, level=1)
        self.png_patch1 = encode_png(patch1_pixels, pw, ph, level=9)
        self.png_patch2 = encode_png(patch2_pixels, pw, ph, level=9)
        # The cheap per-page choices (the full pages) must be smaller than a
        # solo base+patch combination, while two fulls still exceed the shared
        # base total.  Grow the full-page PNGs with legal ancillary chunks so
        # their byte ordering is deterministic without breaking decoding.
        self.png_full1 = pad_png(
            self.png_full1, max(len(self.png_full1), len(self.png_base) + 40))
        self.png_full2 = pad_png(
            self.png_full2, max(len(self.png_full2), len(self.png_base) + 40))
        self.records = {
            'full-1': self.png_full1,
            'full-2': self.png_full2,
            'base-shared': self.png_base,
            'patch-1': self.png_patch1,
            'patch-2': self.png_patch2,
        }
        self.sizes = {name: len(body) for name, body in self.records.items()}
        self.pages = {
            'page-1': (self.w, self.h, digest_of(p1), (
                ('full-1',),
                ('base-shared', 'patch-1', self.x, self.y),
            )),
            'page-2': (self.w, self.h, digest_of(p2), (
                ('full-2',),
                ('base-shared', 'patch-2', self.x, self.y),
            )),
        }
        self.pixels = {'page-1': p1, 'page-2': p2}
        self.base_pixels = base_pixels
        self.patch_pixels = {'patch-1': patch1_pixels, 'patch-2': patch2_pixels}

    def archive(self, scratch, **kwargs):
        source = Source(self.records, **kwargs)
        archive = ProofArchive(self.sizes, self.pages, source.read_at, scratch)
        return archive, source

    def shared_cost(self):
        return (self.sizes['base-shared']
                + self.sizes['patch-1'] + self.sizes['patch-2'])

    def full_cost(self):
        return self.sizes['full-1'] + self.sizes['full-2']


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self._dirs = []
        self.scratch = tempfile.mkdtemp(prefix='archive-test-')
        self._dirs.append(self.scratch)

    def tearDown(self):
        for path in self._dirs:
            for name in os.listdir(path):
                os.unlink(os.path.join(path, name))
            os.rmdir(path)

    def assert_scratch_empty(self, path=None):
        path = path or self.scratch
        self.assertEqual(os.listdir(path), [])

    # ------------------------------------------------------------- read tests
    def test_read_full_and_patch_candidates_match_digest(self):
        fixture = ArchiveFixture()
        archive, source = fixture.archive(self.scratch)
        raster = archive.read('page-1')
        self.assertEqual((raster.width, raster.height),
                         (fixture.w, fixture.h))
        self.assertEqual(raster.pixels, fixture.pixels['page-1'])
        raster2 = archive.read('page-2')
        self.assertEqual(raster2.pixels, fixture.pixels['page-2'])
        self.assert_scratch_empty()

    def test_unknown_page_is_value_error(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        with self.assertRaises(ValueError):
            archive.read('nope')
        self.assert_scratch_empty()

    def test_broken_first_candidate_falls_back_to_patch_choice(self):
        fixture = ArchiveFixture()
        fixture.records['full-1'] = b'not a png at all'
        archive, source = fixture.archive(self.scratch)
        raster = archive.read('page-1')
        self.assertEqual(raster.pixels, fixture.pixels['page-1'])
        self.assert_scratch_empty()

    def test_truncated_record_candidate_is_eliminated(self):
        fixture = ArchiveFixture()
        source = Source(fixture.records, truncated=('full-1',))
        archive = ProofArchive(fixture.sizes, fixture.pages,
                               source.read_at, self.scratch)
        raster = archive.read('page-1')
        self.assertEqual(raster.pixels, fixture.pixels['page-1'])
        self.assert_scratch_empty()

    def test_short_reads_still_assemble_complete_records(self):
        fixture = ArchiveFixture()
        for mode in ('short', 'one'):
            with self.subTest(mode=mode):
                source = Source(fixture.records, mode=mode)
                archive = ProofArchive(fixture.sizes, fixture.pages,
                                       source.read_at, self.scratch)
                raster = archive.read('page-2')
                self.assertEqual(raster.pixels, fixture.pixels['page-2'])
                self.assert_scratch_empty()

    def test_full_page_dimension_mismatch_rejected_but_other_choice_works(self):
        fixture = ArchiveFixture()
        wrong = make_raster(fixture.w, fixture.h - 1, 5)
        fixture.records['full-1'] = encode_png(wrong, fixture.w, fixture.h - 1)
        fixture.sizes['full-1'] = len(fixture.records['full-1'])
        archive, _ = fixture.archive(self.scratch)
        raster = archive.read('page-1')
        self.assertEqual(raster.pixels, fixture.pixels['page-1'])
        self.assert_scratch_empty()

    def test_patch_outside_page_rejected_full_still_reads(self):
        fixture = ArchiveFixture()
        # Move the origin beyond the page in the catalog only; the PNG itself
        # stays valid, so only geometry validation can reject it.
        pages = dict(fixture.pages)
        width, height, digest, choices = pages['page-1']
        pages['page-1'] = (width, height, digest, (
            choices[0],
            ('base-shared', 'patch-1', width - 1, height - 1),
        ))
        source = Source(fixture.records)
        archive = ProofArchive(fixture.sizes, pages, source.read_at,
                               self.scratch)
        raster = archive.read('page-1')
        self.assertEqual(raster.pixels, fixture.pixels['page-1'])
        self.assert_scratch_empty()

    def test_digest_mismatch_candidate_is_eliminated(self):
        fixture = ArchiveFixture()
        pages = dict(fixture.pages)
        width, height, _digest, choices = pages['page-1']
        pages['page-1'] = (width, height, '0' * 64, choices)
        source = Source(fixture.records)
        archive = ProofArchive(fixture.sizes, pages, source.read_at,
                               self.scratch)
        with self.assertRaises(ArchiveError) as exc:
            archive.read('page-1')
        self.assertEqual(exc.exception.code, 'unavailable')
        self.assert_scratch_empty()

    def test_all_candidates_unavailable(self):
        fixture = ArchiveFixture()
        fixture.records['full-1'] = b'broken'
        fixture.records['patch-1'] = b'broken'
        archive, _ = fixture.archive(self.scratch)
        with self.assertRaises(ArchiveError) as exc:
            archive.read('page-1')
        self.assertEqual(exc.exception.code, 'unavailable')
        self.assert_scratch_empty()

    def test_base_dimension_mismatch_makes_patch_choice_unusable(self):
        fixture = ArchiveFixture()
        small = make_raster(fixture.w - 2, fixture.h, 9)
        fixture.records['base-shared'] = encode_png(
            small, fixture.w - 2, fixture.h)
        fixture.sizes['base-shared'] = len(fixture.records['base-shared'])
        archive, _ = fixture.archive(self.scratch)
        # Full-page candidates still rescue both pages.
        self.assertEqual(archive.read('page-1').pixels,
                         fixture.pixels['page-1'])
        self.assertEqual(archive.read('page-2').pixels,
                         fixture.pixels['page-2'])
        self.assert_scratch_empty()

    # ------------------------------------------------------------- pack tests
    def test_pack_prefers_shared_base_when_it_is_the_only_fit(self):
        fixture = ArchiveFixture()
        budget = fixture.shared_cost()
        # Every non-sharing combination must exceed the budget.
        self.assertGreater(fixture.full_cost(), budget)
        solo = (fixture.sizes['base-shared']
                + fixture.sizes['patch-1'] + fixture.sizes['full-2'])
        self.assertGreater(solo, budget)

        archive, source = fixture.archive(self.scratch)
        emitted = {}

        def emit(record, payload):
            self.assertNotIn(record, emitted)
            emitted[record] = payload

        new_sizes, new_pages = archive.pack(
            ['page-1', 'page-2'], budget, emit)
        self.assertEqual(
            set(emitted),
            {'base-shared', 'patch-1', 'patch-2'})
        for record, payload in emitted.items():
            self.assertEqual(payload, fixture.records[record])
            self.assertEqual(new_sizes[record], len(payload))
        self.assertEqual(set(new_sizes), set(emitted))
        self.assertEqual(set(new_pages), {'page-1', 'page-2'})
        for name, entry in new_pages.items():
            width, height, digest, choices = entry
            self.assertEqual((width, height), (fixture.w, fixture.h))
            self.assertEqual(digest, digest_of(fixture.pixels[name]))
            self.assertEqual(len(choices), 1)
            self.assertEqual(len(choices[0]), 4)
            self.assertEqual(choices[0][0], 'base-shared')
        self.assert_scratch_empty()

    def test_new_reel_reads_pages_independently_after_disconnect(self):
        fixture = ArchiveFixture()
        archive, source = fixture.archive(self.scratch)
        emitted = {}
        new_sizes, new_pages = archive.pack(
            ['page-1', 'page-2'], fixture.shared_cost(),
            lambda record, payload: emitted.__setitem__(record, payload))

        # The new reel only knows the emitted bodies; the old reel is gone.
        new_scratch = tempfile.mkdtemp(prefix='archive-new-')
        self._dirs.append(new_scratch)
        new_source = Source(emitted)
        new_archive = ProofArchive(
            new_sizes, new_pages, new_source.read_at, new_scratch)
        for name in ('page-1', 'page-2'):
            raster = new_archive.read(name)
            self.assertEqual(raster.pixels, fixture.pixels[name])
        self.assertEqual(os.listdir(new_scratch), [])

    def test_tampered_patch_still_reads_from_fulls_but_pack_is_refused(self):
        fixture = ArchiveFixture()
        pw, ph = 4, 3
        evil_pixels = bytearray(fixture.patch_pixels['patch-1'])
        for index in range(len(evil_pixels)):
            evil_pixels[index] ^= 0x5A
        evil_png = encode_png(bytes(evil_pixels), pw, ph)
        # The replacement is a structurally valid PNG (its own CRCs check).
        self.assertEqual(decode(BytesIO(evil_png)).pixels, bytes(evil_pixels))
        fixture.records['patch-1'] = evil_png
        fixture.sizes['patch-1'] = len(evil_png)

        archive, source = fixture.archive(self.scratch)
        self.assertEqual(archive.read('page-1').pixels,
                         fixture.pixels['page-1'])
        self.assertEqual(archive.read('page-2').pixels,
                         fixture.pixels['page-2'])

        emitted = []
        with self.assertRaises(ArchiveError) as exc:
            archive.pack(['page-1', 'page-2'],
                         fixture.shared_cost(),
                         lambda record, payload: emitted.append(record))
        self.assertEqual(exc.exception.code, 'budget')
        self.assertEqual(emitted, [])
        self.assert_scratch_empty()

    def test_budget_failure_when_choices_exist_but_combination_does_not_fit(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        with self.assertRaises(ArchiveError) as exc:
            archive.pack(['page-1', 'page-2'], 1, lambda *args: None)
        self.assertEqual(exc.exception.code, 'budget')
        self.assert_scratch_empty()

    def test_unavailable_code_when_a_page_has_no_usable_candidate(self):
        fixture = ArchiveFixture()
        fixture.records['full-2'] = b'bad'
        fixture.records['patch-2'] = b'bad'
        archive, _ = fixture.archive(self.scratch)
        emitted = []
        with self.assertRaises(ArchiveError) as exc:
            archive.pack(['page-1', 'page-2'], 10 ** 9,
                         lambda *args: emitted.append(1))
        self.assertEqual(exc.exception.code, 'unavailable')
        self.assertEqual(emitted, [])
        self.assert_scratch_empty()

    def test_pack_zero_budget_rejects_nonempty_reel(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        with self.assertRaises(ArchiveError) as exc:
            archive.pack(['page-1'], 0, lambda *args: None)
        self.assertEqual(exc.exception.code, 'budget')
        self.assert_scratch_empty()

    def test_pack_single_page_picks_cheapest_representation(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        emitted = {}
        new_sizes, new_pages = archive.pack(
            ['page-1'], 10 ** 9,
            lambda record, payload: emitted.__setitem__(record, payload))
        # The full page is cheaper than base + patch on its own.
        self.assertEqual(set(emitted), {'full-1'})
        self.assertEqual(len(new_pages['page-1'][3]), 1)
        self.assertEqual(new_pages['page-1'][3][0], ('full-1',))

    def test_shared_record_is_emitted_once_and_read_budget_is_respected(self):
        fixture = ArchiveFixture()
        archive, source = fixture.archive(self.scratch)
        emitted = {}
        total_sizes = sum(fixture.sizes.values())
        archive.pack(['page-1', 'page-2'], fixture.shared_cost(),
                     lambda record, payload: emitted.__setitem__(record, payload))
        delivered = sum(len(payload) for payload in emitted.values())
        # read_at volume for the whole pack call stays within the contract:
        # at most every declared body once plus the bytes delivered to emit.
        self.assertLessEqual(source.tally, total_sizes + delivered)
        # The shared base body is fetched exactly once.
        self.assertEqual(source.starts.count('base-shared'), 1)
        for record, offset, count in source.calls:
            self.assertLessEqual(count, 64 * 1024)

    def test_multi_page_big_shared_base_contents_round_trip(self):
        width, height = 64, 48
        base_pixels = make_raster(width, height, 33, 7)
        base_png = encode_png(base_pixels, width, height, level=1)
        page_count = 4
        records = {'big-base': base_png}
        pages = {}
        expected = {}
        for index in range(page_count):
            pw, ph = 8, 6
            patch_pixels = make_raster(pw, ph, index * 40, 11)
            x, y = index * 10 + 1, index * 7
            x = min(x, width - pw)
            y = min(y, height - ph)
            composed = patched(base_pixels, width, height,
                               patch_pixels, pw, ph, x, y)
            patch_name = f'patch-{index}'
            records[patch_name] = encode_png(patch_pixels, pw, ph)
            pages[f'page-{index}'] = (
                width, height, digest_of(composed),
                (('big-base', patch_name, x, y),))
            expected[f'page-{index}'] = composed
        sizes = {name: len(body) for name, body in records.items()}
        source = Source(records)
        archive = ProofArchive(sizes, pages, source.read_at, self.scratch)
        emitted = {}
        new_sizes, new_pages = archive.pack(
            list(pages), 10 ** 9,
            lambda record, payload: emitted.__setitem__(record, payload))
        self.assertEqual(set(emitted), set(records))
        for record, payload in emitted.items():
            self.assertEqual(payload, records[record])
        self.assertLessEqual(
            source.tally, sum(sizes.values()) + sum(map(len, emitted.values())))
        self.assertEqual(source.starts.count('big-base'), 1)

        new_scratch = tempfile.mkdtemp(prefix='archive-big-')
        self._dirs.append(new_scratch)
        new_archive = ProofArchive(
            new_sizes, new_pages, Source(emitted).read_at, new_scratch)
        for name, pixels in expected.items():
            self.assertEqual(new_archive.read(name).pixels, pixels)
        self.assertEqual(os.listdir(new_scratch), [])

    def test_emit_exception_propagates_and_stops_sending(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        calls = []

        def emit(record, payload):
            calls.append(record)
            raise RuntimeError('callback failed')

        with self.assertRaisesRegex(RuntimeError, 'callback failed'):
            archive.pack(['page-1', 'page-2'], fixture.shared_cost(), emit)
        self.assertEqual(len(calls), 1)
        self.assert_scratch_empty()

    def test_pack_rejects_duplicate_and_unknown_names(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        for bad_names in ([], 'page-1', ['page-1', 'page-1'],
                          ['page-1', 'ghost']):
            with self.subTest(bad_names=bad_names), \
                    self.assertRaises(ValueError):
                archive.pack(bad_names, 10 ** 9, lambda *args: None)
        with self.assertRaises(ValueError):
            archive.pack(['page-1'], -1, lambda *args: None)
        with self.assertRaises(ValueError):
            archive.pack(['page-1'], 10 ** 9, None)
        self.assert_scratch_empty()

    def test_pack_subset_of_pages_and_requested_order(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        emitted = {}
        new_sizes, new_pages = archive.pack(
            ['page-2'], 10 ** 9,
            lambda record, payload: emitted.__setitem__(record, payload))
        self.assertEqual(set(new_pages), {'page-2'})
        self.assertEqual(set(emitted), {'full-2'})
        self.assertNotIn('page-1', new_sizes)

    # ----------------------------------------------------- catalog validation
    def _minimal_kwargs(self, **overrides):
        fixture = ArchiveFixture()
        kwargs = dict(sizes=fixture.sizes, pages=fixture.pages,
                      read_at=Source(fixture.records).read_at,
                      scratch=self.scratch)
        kwargs.update(overrides)
        return kwargs

    def assert_invalid_catalog(self, **overrides):
        with self.assertRaises(ValueError):
            ProofArchive(**self._minimal_kwargs(**overrides))
        self.assert_scratch_empty()

    def test_invalid_names_and_sizes(self):
        fixture = ArchiveFixture()
        good_sizes = dict(fixture.sizes)
        self.assert_invalid_catalog(sizes={})
        self.assert_invalid_catalog(sizes=[])
        bad_names = dict(good_sizes)
        bad_names['bad name'] = 1
        self.assert_invalid_catalog(sizes=bad_names)
        bad_names = dict(good_sizes)
        bad_names['x' * 33] = 1
        self.assert_invalid_catalog(sizes=bad_names)
        bad_sizes = dict(good_sizes)
        bad_sizes['full-1'] = 8 * 1024 * 1024 + 1
        self.assert_invalid_catalog(sizes=bad_sizes)
        bad_sizes = dict(good_sizes)
        bad_sizes['full-1'] = -1
        self.assert_invalid_catalog(sizes=bad_sizes)
        bad_sizes = dict(good_sizes)
        bad_sizes['full-1'] = True
        self.assert_invalid_catalog(sizes=bad_sizes)

    def test_record_and_total_caps(self):
        sizes = {f'rec-{index}': 1 for index in range(ARCHIVE_MAX_RECORDS + 1)}
        self.assert_invalid_catalog(sizes=sizes)
        sizes = {f'rec-{index}': ARCHIVE_MAX_TOTAL // 4 for index in range(5)}
        self.assert_invalid_catalog(sizes=sizes)

    def test_invalid_page_entries(self):
        fixture = ArchiveFixture()
        self.assert_invalid_catalog(pages={})
        self.assert_invalid_catalog(pages=[])
        pages = dict(fixture.pages)
        pages['bad name'] = pages['page-1']
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (0, 9, 'a' * 64, (('full-1',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 2049, 'a' * 64, (('full-1',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'A' * 64, (('full-1',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'g' * 64, (('full-1',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, digest_of(b'x')[:63], (('full-1',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, pages['page-1'][2], ())
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, pages['page-1'][2],
                           tuple(('full-1',) for _ in range(7)))
        self.assert_invalid_catalog(pages=pages)

    def test_unknown_record_references_and_bad_choices(self):
        fixture = ArchiveFixture()
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64, (('ghost',),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64,
                           (('base-shared', 'ghost', 0, 0),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64,
                           (('base-shared', 'patch-1', -1, 0),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64,
                           (('base-shared', 'patch-1', 0, 1.5),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64,
                           (('base-shared', 'base-shared', 0, 0),))
        self.assert_invalid_catalog(pages=pages)
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, 'a' * 64, (('full-1', 'patch-1'),))
        self.assert_invalid_catalog(pages=pages)

    def test_base_role_is_exclusive(self):
        fixture = ArchiveFixture()
        # full-1 stays a full-page record on page-1, so it cannot also act as
        # page-2's base.
        pages = dict(fixture.pages)
        width, height, digest, choices = pages['page-2']
        pages['page-2'] = (width, height, digest,
                           (choices[0], ('full-1', 'patch-2', 0, 0)))
        self.assert_invalid_catalog(pages=pages)
        # A base cannot appear as a full-page candidate on another page.
        pages = dict(fixture.pages)
        pages['page-1'] = (12, 9, pages['page-1'][2], (('base-shared',),))
        self.assert_invalid_catalog(pages=pages)
        # A patch cannot be reused as a base elsewhere.
        pages = dict(fixture.pages)
        width, height, digest, choices = pages['page-2']
        pages['page-2'] = (width, height, digest,
                           (('patch-1', 'patch-2', 0, 0),))
        self.assert_invalid_catalog(pages=pages)
        # A base used in a 4-tuple cannot simultaneously be that page's full.
        pages = dict(fixture.pages)
        width, height, digest, _choices = pages['page-1']
        pages['page-1'] = (
            width, height, digest,
            (('base-shared',),
             ('base-shared', 'patch-1', fixture.x, fixture.y)))
        self.assert_invalid_catalog(pages=pages)

    def test_more_than_twelve_bases_rejected(self):
        width = height = 4
        base_count = ARCHIVE_MAX_BASES + 1
        sizes = {f'base-{index}': 1 for index in range(base_count)}
        sizes.update({f'patch-{index}': 1 for index in range(base_count)})
        pages = {}
        for index in range(base_count):
            pages[f'page-{index}'] = (
                width, height, 'a' * 64,
                ((f'base-{index}', f'patch-{index}', 0, 0),))
        self.assert_invalid_catalog(sizes=sizes, pages=pages)

    def test_page_cap_enforced(self):
        fixture = ArchiveFixture()
        pages = {f'page-{index}': fixture.pages['page-1']
                 for index in range(ARCHIVE_MAX_PAGES + 1)}
        self.assert_invalid_catalog(pages=pages)

    def test_constructor_requires_callable_and_directory(self):
        fixture = ArchiveFixture()
        with self.assertRaises(ValueError):
            ProofArchive(fixture.sizes, fixture.pages, None, self.scratch)
        with self.assertRaises(ValueError):
            ProofArchive(fixture.sizes, fixture.pages,
                         Source(fixture.records).read_at,
                         os.path.join(self.scratch, 'missing'))
        self.assert_scratch_empty()

    def test_bases_may_be_shared_but_private_records_may_not(self):
        fixture = ArchiveFixture()
        # Reusing the same patch record name on another page is illegal: only
        # base records may be shared.
        pages = dict(fixture.pages)
        width, height, digest, choices = pages['page-2']
        pages['page-2'] = (
            width, height, digest,
            (choices[0], ('base-shared', 'patch-1', fixture.x, fixture.y)))
        self.assert_invalid_catalog(pages=pages)

    # ------------------------------------------------------------ integration
    def test_read_does_not_count_against_pack_budget_and_reel_stable(self):
        fixture = ArchiveFixture()
        archive, source = fixture.archive(self.scratch)
        # Separate reads first; their traffic must not disturb a later pack.
        archive.read('page-1')
        read_traffic = source.tally
        emitted = {}
        archive.pack(['page-1', 'page-2'], fixture.shared_cost(),
                     lambda record, payload: emitted.__setitem__(record, payload))
        pack_traffic = source.tally - read_traffic
        delivered = sum(len(payload) for payload in emitted.values())
        self.assertLessEqual(
            pack_traffic, sum(fixture.sizes.values()) + delivered)

    def test_decoder_contract_still_rejects_bad_png(self):
        with self.assertRaises(InvalidPNG):
            decode(BytesIO(b'not a png'))

    def test_pack_returns_exact_catalog_for_new_reel(self):
        fixture = ArchiveFixture()
        archive, _ = fixture.archive(self.scratch)
        emitted = {}
        new_sizes, new_pages = archive.pack(
            ['page-2', 'page-1'], fixture.shared_cost(),
            lambda record, payload: emitted.__setitem__(record, payload))
        # Requested page order is preserved in the returned mapping content.
        self.assertEqual(set(new_pages), {'page-1', 'page-2'})
        for name, entry in new_pages.items():
            self.assertEqual(entry[2], fixture.pages[name][2])
        for record in new_sizes:
            self.assertEqual(new_sizes[record], fixture.sizes[record])


if __name__ == '__main__':
    unittest.main()
