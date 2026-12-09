# Grayscale PNG proof intake

The print proof viewer can use `proof_png.decode(binary_stream)` to obtain width, height, and row-major grayscale bytes from an incoming PNG. It returns a raster once the signature, PNG chunk CRCs, zlib stream and all rows have been checked. Invalid input raises `InvalidPNG` with the violated boundary. The profile is non-interlaced 8-bit grayscale. The output contains raw sample values and ignores ancillary metadata, including color adjustments and transparency. The decoder caps the input at 16 MiB, a single chunk at 8 MiB, and decoded pixels at 4 MiB. It holds one raster and its reconstruction buffers in memory.

Use Python 3.11 and its standard library. The repository contains a hand-authored synthetic proof with literal filtered scanlines and an independent pixel expectation. No install step is needed.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo decodes a temporary file and prints `3x5 grayscale pixels: [10, 20, 30, 20, 25, 30, 40, 20, 25, 50, 20, 30, 52, 25, 35]`, then rejects a truncated copy.

## Revisioned proof store

`ProofStore.create(directory, stream)` builds revision 0 from a whole-image
PNG in an empty directory (each side at most 2048); `ProofStore.open(directory)`
reopens the same job. All library and working files live inside the job
directory and carry the `proof.` prefix.

`apply(rect, stream, *, before_publish=None)` replaces the grayscale bytes of
a non-empty in-image half-open rectangle `(left, top, right, bottom)` whose
width and height never exceed 64. The PNG must match the window exactly; bad
PNGs raise `InvalidPNG` (CRC failures mention `CRC`), while dimension or
rectangle problems raise `ValueError`, and neither advances the revision.
Byte-identical commits still consume a revision number. The optional
`before_publish` callback runs after validation, once writing has started but
while the new revision is still invisible; raising from it cancels the commit.

`view()` pins the revision current at call time and exposes `revision`,
`read(rect)` (row-major raw grayscale bytes), `reusable(rect)` and `close()`.
A window is not reusable when any successful commit between the view's
revision and the current revision actually changed a pixel inside it;
out-of-window changes, uncommitted writes and original-value rewrites do not
count. At most two views need be open at once. `compact()` reclaims history
that no open view still needs while preserving every open view's pixels and
reuse conclusions. A job accepts at most 768 successful commits.

Revisions are published through an atomic metadata rename; the full-size
pixel file is memory mapped and updated in place, and per-window delta and
pinned-baseline records hold historical bytes. If a writer is terminated
after the pixel flush but before publication, reopening rolls the unfinished
commit back so the old revision remains visible; after a successful return,
reopening always shows the complete new revision. When every rescan stays in
one 64×64 window the job's logical size never exceeds 6 MiB, and a single
`read` or `reusable` adds under 384 KiB of Python heap per `tracemalloc`.

## Durable continuous-feed press queue

`PressQueue.create(directory)` creates a queue in an empty directory and
`PressQueue.open(directory)` reopens it; all queue and temporary files live
inside the directory with the `press.` prefix (`press.meta` is the atomically
published JSON ledger, `press.lock` the initialization lock, and
`press.b<id>.<band>` the raw 32-row band payloads).

`submit(name, stream, *, urgent=False)` decodes one non-interlaced 8-bit gray
PNG from a `read(n)` stream that may return short reads by reusing
`decode` (same format, CRC, zlib and single-image errors); each side is at
most 2048. `name` is 1–32 ASCII letters, digits or hyphens. A queue holds at
most 16 jobs and names are unique for the life of the queue, including
completed jobs; invalid names/dimensions, duplicates and overflow raise
`ValueError`. The raw sample bytes of rows not yet durably confirmed by the
queue total at most 6 MiB; exceeding it raises `BufferError` without changing
existing jobs or order, and the limit frees as reconciliation confirms
printed prefixes. Band files are fsynced and the ledger is published by atomic
rename, so a killed submit never leaves a half job visible; orphans and
temporaries are swept on open. The caller owns and closes the stream.

`jobs()` returns `((name, confirmed_rows, height), ...)` in submission order,
including completed jobs; `confirmed_rows` counts only ledger-durable rows.

`run(device, max_bands)` first reconciles every job against the press's own
`progress(name)` and durably adopts that count (unlinking the already printed
band files), then sends at most `max_bands` (0–64; `0` only reconciles)
bands through `device.write(name, y, width, height, pixels)` — 32 rows per
band, a shorter final band, row-major raw bytes — and returns the number of
bands acknowledged this call. A job the press has actually started but not
finished is always completed first, even if the ledger never recorded its
first band; otherwise urgent jobs precede normal ones and ties keep
submission order. An `OSError` from the press propagates unchanged and stops
sending; a band the press accepted but the queue did not durably record is
picked up by the next reconciliation, so killing the process before or after
the first band is accepted and reopening never loses a job, duplicates a
band, or prints an urgent job ahead of an already-started normal job. At every
point from `create` return the directory's logical file size (including
transients and crash leftovers) stays within 6.5 MiB.

### Two-press shared queue

`PressQueue.create(directory, *, presses=[name_a, name_b])` opens a shared
two-press queue. The two names follow the same 1–32 ASCII
letter/digit/hyphen rule as job names, must differ, and fix the device
identity for the life of the queue; `PressQueue.open` restores it. A queue
created without `presses` stays a single-press queue and keeps using `run`,
and `submit(..., stock=...)` only accepts the default `'plain'` there.

On a two-press queue `submit(name, stream, *, urgent=False, stock='plain')`
also accepts `stock='coated'`. All other intake rules are unchanged: the same
PNG format, short-read handling, 2048-side limit, unique names, 16-job cap and
6 MiB unconfirmed-payload budget (`BufferError`), which is shared across both
intake processes. The PNG is decoded before any cross-process lock is taken,
so an intake whose stream is parked in `read` never blocks the other intake;
the ledger is re-read inside the lock before a job id is allocated, so two
concurrent submits never collide on a band file and a failed submit never
reuses or blocks an id. `jobs()` still lists `(name, confirmed_rows, height)`
in the actual durable commit order.

Output uses `run_on(press, devices, max_bands)`, where `devices` maps both
press names to drivers. Each driver provides `write(name, y, width, rows,
pixels)` (32 rows per band, shorter final band), `progress(name)` and a new
`stock()` returning the currently mounted `'plain'`/`'coated'` stock or
`None` when nothing is loaded. The same `max_bands` 0–64 limit and
acknowledged-band return value apply; `max_bands=0` only reconciles both
presses' real progress and durably records it, sending nothing. One output
call per device runs at a time, enforced by a per-device `flock`; either
device's `progress` stays readable while the other is blocked inside
`write`. Driver `OSError`s propagate unchanged and stop that call.

Selection: a job not yet started may be claimed by either device currently
mounting its stock, urgent first and FIFO among equals. A per-job lease file
(`press.l.<id>`, `flock`-locked while an operator is attempting the job) means
the other press cannot steal a job that is being sent even before its first
row is accepted, while other suitable jobs still go out. A job with any
accepted rows is bound to its original press forever and that press must
finish it first; if the press changes to a non-matching stock it sends
nothing until the matching stock is remounted, then resumes from the real
progress. If a process is killed, reopening reconciles from both presses'
durable progress: a zero-row claim whose lease died returns to the unclaimed
pool, while any accepted rows pin the job to its original press. Accepted
bands are never resent and confirmed prefixes release the payload budget.
Unknown press names, bad stock values and mode mismatches raise
`ValueError`.


## Imposed sheets with slot-bounded guillotine pickup

`impose_sheet(width, height, pieces, pickup, slots, scratch, write_png)` imposes
1–8 grayscale proofs onto one sheet of at most 2048×2048 and returns an
executable cutting/pickup sequence. Each piece is
`(name, rect, turn, stream)`: `rect=(left, top, right, bottom)` is a
non-empty, in-sheet, pairwise non-overlapping half-open rectangle; `turn` is
`0` or `90` (a 90° clockwise turn, so the rotated PNG dimensions must match the
rect); the stream only needs `read(n)` and may short-read. Areas outside the
piece rectangles stay at grayscale 255.

The returned tuple holds `('cut', rect, axis, at)` guillotine cuts (in sheet
coordinates, `axis='x'` for an edge-to-edge vertical cut) and
`('take', name)` pickups in the exact `pickup` order. Empty trim cut off a
fragment is discarded without using a slot; every fragment still holding a
piece occupies one of the `slots` (1–8), and the count never exceeds it after
any cut. When the pieces are valid but no such sequence exists,
`impose_sheet` raises `Uncuttable` (a `ValueError` subclass).

All input PNGs are fully validated and a legal plan must exist before
`write_png` is called even once. Bad PNGs raise `InvalidPNG` (CRC failures
mention `CRC`); other parameter or dimension problems raise `ValueError`; none
of these failures call the writer, and an exception from the writer propagates
unchanged. Decoded samples are reconstructed row by row straight into a single
memory-mapped scratch plane that is removed before return, so a full
2048×2048 sheet adds under 2 MiB of Python heap (per `tracemalloc`, excluding
the caller's fixtures and the bytes the writer retains) while the scratch
directory stays within 5 MiB and is restored empty.

## Proof archive reels and reel changes

`ProofArchive(sizes, pages, read_at, scratch)` opens a page-oriented archive
whose record bodies live on an external reel. `sizes` maps record names (1–32
ASCII letters, digits or hyphens) to declared body byte counts: at most 112
records, 8 MiB each and 16 MiB in total. `pages` maps page names (same name
rule, at most 16) to `(width, height, digest, choices)` where each side is
1–2048 and `digest` is the lowercase-hex SHA-256 of the page's row-major raw
grayscale bytes. Each page lists 1–6 candidates: `(full,)` names one
whole-page PNG, or `(base, patch, x, y)` names a whole-page base PNG plus a
patch PNG that overwrites the base at origin `(x, y)` starting from zero.
Only base records may be shared (across any pages); there are at most 12 of
them, and a base never also acts as a full page or a patch. Bad catalog
fields, out-of-range values and illegal or unknown record references raise
`ValueError` while opening, before any body is read.

`read_at(record, offset, count)` is the caller-owned source; it may return
short reads, and an empty result means that record ended early. Every fetched
body and decoded raster is spilled into `scratch`, which must be an existing
directory and is restored empty when a call returns or fails.

`read(page)` returns the `Raster` whose dimensions and SHA-256 digest match
the catalog. Candidate PNGs use `decode`'s profile and checks; a bad or
truncated PNG, a full-page dimension mismatch, a patch that runs past the
paper, or a composite whose digest does not match only eliminates that
candidate — the remaining candidates are still tried. An unknown page name
raises `ValueError`; a page with no surviving candidate raises
`ArchiveError` with `code == 'unavailable'`.

`pack(names, budget, emit)` chooses one usable representation per requested
page (known, non-repeating names; `budget` a non-negative integer of bytes).
On success it calls `emit(record, body)` exactly once for every record the
chosen representations need — shared records only once, byte-identical to the
old reel — and returns a self-contained `(sizes, pages)` catalog holding only
the requested pages, their chosen candidates and the records they need, so a
fresh `ProofArchive` over the emitted reel reads every page without the old
source. The tape length counts only delivered bodies; the exact minimum-tape
search enumerates the subsets of the at most 12 shared bases, so any
combination that fits is delivered. A page without a usable candidate raises
`ArchiveError(code='unavailable')`; usable pages whose smallest combined size
exceeds the budget raise `ArchiveError(code='budget')`; neither failure calls
`emit`. An exception from `emit` propagates unchanged and stops further
emission without retracting bodies already delivered. Across one `pack` call
the bytes `read_at` returns total at most the sum of all declared record
sizes plus the bytes handed to `emit`; standalone `read` traffic does not
count against that bound. The original `decode` contract is unchanged.
