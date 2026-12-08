from io import BytesIO
import unittest
import zlib

from proof_png import decode, InvalidPNG
from sample import chunk, header, PIXELS, proof, SCANLINES


class ShortReads(BytesIO):
    def read(self, size=-1):
        return super().read(min(size, 1))


class DecodeTests(unittest.TestCase):
    def test_short_reads_split_zlib_and_all_filters(self):
        raster = decode(ShortReads(proof()))
        self.assertEqual((raster.width, raster.height, raster.pixels), (3, 5, PIXELS))

    def test_every_prefix_fails_and_next_input_is_usable(self):
        png = proof()
        for length in range(len(png)):
            with self.subTest(length=length), self.assertRaises(InvalidPNG):
                decode(BytesIO(png[:length]))
        self.assertEqual(decode(BytesIO(png)).pixels, PIXELS)

    def test_corruption_or_bad_filter(self):
        bad_crc = bytearray(proof())
        bad_crc[-1] ^= 1
        with self.assertRaisesRegex(InvalidPNG, 'CRC mismatch in IEND'):
            decode(BytesIO(bad_crc))
        with self.assertRaisesRegex(InvalidPNG, 'invalid scanline filter'):
            decode(BytesIO(proof(bytes([5]) + SCANLINES[1:])))

    def test_expansion_and_extra_members_rejected(self):
        for data in (proof(SCANLINES + bytes(2**18)), proof(trailing_zlib=zlib.compress(b'x'))):
            with self.subTest(size=len(data)), self.assertRaisesRegex(InvalidPNG, 'surplus'):
                decode(BytesIO(data))

    def test_dimensions_and_format(self):
        with self.assertRaisesRegex(InvalidPNG, 'dimensions'):
            decode(BytesIO(header(2**24, 1)))
        with self.assertRaisesRegex(InvalidPNG, 'unsupported PNG profile'):
            decode(BytesIO(header(interlace=1)))

    def test_idat_order_and_early_or_late_bytes(self):
        data = chunk(b'IDAT', zlib.compress(SCANLINES))
        with self.assertRaisesRegex(InvalidPNG, 'nonconsecutive'):
            decode(BytesIO(header() + data + chunk(b'tEXt', b'Note\0proof') + data))
        with self.assertRaisesRegex(InvalidPNG, 'trailing data'):
            decode(BytesIO(proof() + b'x'))
        with self.assertRaisesRegex(InvalidPNG, 'incomplete PNG image data'):
            decode(BytesIO(proof(SCANLINES[:-1])))
