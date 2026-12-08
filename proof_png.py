"""Decode raw grayscale samples for print-proof ingestion."""
from dataclasses import dataclass
import struct
import zlib

SIGNATURE = b'\x89PNG\r\n\x1a\n'
MAX_FILE = 16 * 1024 * 1024
MAX_CHUNK = 8 * 1024 * 1024
MAX_PIXELS = 4 * 1024 * 1024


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
