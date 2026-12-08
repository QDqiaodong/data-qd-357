from tempfile import TemporaryDirectory
from pathlib import Path

from proof_png import decode, InvalidPNG
from sample import PIXELS, proof


with TemporaryDirectory() as tmp:
    incoming = Path(tmp) / 'proof.png'
    incoming.write_bytes(proof())
    with incoming.open('rb') as stream:
        raster = decode(stream)
    assert raster.pixels == PIXELS
    print(f'{raster.width}x{raster.height} grayscale pixels: {list(raster.pixels)}')
    incoming.write_bytes(proof()[:-1])
    with incoming.open('rb') as stream:
        try:
            decode(stream)
        except InvalidPNG as exc:
            print(f'Truncated proof rejected: {exc}')
        else:
            raise AssertionError('truncated proof was accepted')
