"""Synthetic 3 by 5 test proof, with literal filtered scanlines."""
import struct
import zlib

SIGNATURE = b'\x89PNG\r\n\x1a\n'
PIXELS = bytes([10, 20, 30, 20, 25, 30, 40, 20, 25, 50, 20, 30, 52, 25, 35])
SCANLINES = bytes([0, 10, 20, 30, 1, 20, 5, 5, 2, 20, 251, 251,
                   3, 30, 241, 8, 4, 2, 5, 5])


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def header(width=3, height=5, interlace=0):
    return SIGNATURE + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, interlace))


def proof(scanlines=SCANLINES, trailing_zlib=b''):
    zipped = zlib.compress(scanlines) + trailing_zlib
    return header() + chunk(b'IDAT', zipped[:3]) + chunk(b'IDAT', zipped[3:]) + chunk(b'IEND', b'')
