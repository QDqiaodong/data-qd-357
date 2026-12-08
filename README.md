# Grayscale PNG proof intake

The print proof viewer can use `proof_png.decode(binary_stream)` to obtain width, height, and row-major grayscale bytes from an incoming PNG. It returns a raster once the signature, PNG chunk CRCs, zlib stream and all rows have been checked. Invalid input raises `InvalidPNG` with the violated boundary. The profile is non-interlaced 8-bit grayscale. The output contains raw sample values and ignores ancillary metadata, including color adjustments and transparency. The decoder caps the input at 16 MiB, a single chunk at 8 MiB, and decoded pixels at 4 MiB. It holds one raster and its reconstruction buffers in memory.

Use Python 3.11 and its standard library. The repository contains a hand-authored synthetic proof with literal filtered scanlines and an independent pixel expectation. No install step is needed.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo decodes a temporary file and prints `3x5 grayscale pixels: [10, 20, 30, 20, 25, 30, 40, 20, 25, 50, 20, 30, 52, 25, 35]`, then rejects a truncated copy.
