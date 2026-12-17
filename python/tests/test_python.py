"""Smoke test for the cpp-tiff Python wheel.

Writes small volumes, reads them back, and checks the data survives the round
trip -- across every supported dtype, each compression, 2D and 3D, striped and
tiled, grayscale, RGB and RGBA, plus z-range reads and planar color files. Run
automatically by cibuildwheel against the freshly
built+installed wheel, so it also verifies the wheel imports and bundles its
native library. Exits non-zero on any failure.

Only numpy is available here (see test-requires in pyproject.toml), so file
layout is checked with the small TIFF tag reader below.
"""
import os
import re
import struct
import sys
import tempfile
import time
import zlib

import numpy as np
import cpptiff
from cpptiff import cpptiffwrappers


DTYPES = [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
          np.float32, np.uint64, np.int64, np.float64]
COMPRESSIONS = ["none", "lzw", "zstd"]

_failures = []


def check(cond, msg):
    if not cond:
        _failures.append(msg)
    return cond


def first_tag(path, tag):
    """First value of a SHORT, LONG or LONG8 tag in the first IFD, or None if
    the file does not have it.

    Handles the classic and BigTIFF headers libtiff writes. Only little-endian
    files are decoded (every platform cpp-tiff targets is little-endian); a
    big-endian file returns None so the caller simply skips the layout check.
    """
    with open(path, "rb") as fh:
        head = fh.read(16)
        if head[:2] != b"II":
            return None
        magic = struct.unpack("<H", head[2:4])[0]
        # The IFD usually sits after the image data, so seek to it rather than
        # assuming it is near the start of the file.
        if magic == 42:      # classic TIFF: 12-byte entries, 4-byte offsets
            fh.seek(struct.unpack("<I", head[4:8])[0])
            count, entry = struct.unpack("<H", fh.read(2))[0], 12
        elif magic == 43:    # BigTIFF: 20-byte entries, 8-byte offsets
            fh.seek(struct.unpack("<Q", head[8:16])[0])
            count, entry = struct.unpack("<Q", fh.read(8))[0], 20
        else:
            return None
        if count > 4096:     # not a directory we understand
            return None
        table = fh.read(count * entry)
        for i in range(count):
            e = table[i * entry:(i + 1) * entry]
            if len(e) < entry:
                break
            t, typ = struct.unpack("<HH", e[:4])
            if t != tag:
                continue
            # Value field: BigTIFF is tag(2)+type(2)+count(8) then 8 bytes of value,
            # classic is tag(2)+type(2)+count(4) then 4. Little-endian, so left-aligned.
            n = int.from_bytes(e[4:12] if entry == 20 else e[4:8], "little")
            value = e[12:20] if entry == 20 else e[8:12]
            width = {3: 2, 4: 4, 16: 8}.get(typ)
            if width is None or n == 0:
                return None
            if n * width > len(value):       # stored elsewhere; the field holds its offset
                fh.seek(int.from_bytes(value, "little"))
                value = fh.read(width)
            return int.from_bytes(value[:width], "little")
    return None


def tile_width(path):
    """TileWidth (tag 322) of the first IFD, or None if the file is striped."""
    return first_tag(path, 322)


def strip_location(path, page, strip):
    """(offset, byte count) of one strip, for damaging it on purpose.

    Little-endian classic and BigTIFF, as written by this library.
    """
    with open(path, "rb") as fh:
        head = fh.read(16)
        big = struct.unpack("<H", head[2:4])[0] == 43
        cnt_fmt, ent, off_fmt = ("<Q", 20, "<Q") if big else ("<H", 12, "<I")
        cnt_sz, off_sz = struct.calcsize(cnt_fmt), struct.calcsize(off_fmt)
        ifd = struct.unpack(off_fmt, head[8:16] if big else head[4:8])[0]
        for _ in range(page):
            fh.seek(ifd)
            n = struct.unpack(cnt_fmt, fh.read(cnt_sz))[0]
            fh.seek(ifd + cnt_sz + n * ent)
            ifd = struct.unpack(off_fmt, fh.read(off_sz))[0]
        fh.seek(ifd)
        n = struct.unpack(cnt_fmt, fh.read(cnt_sz))[0]
        table = fh.read(n * ent)
        found = {}
        for i in range(n):
            e = table[i * ent:(i + 1) * ent]
            tag, typ = struct.unpack("<HH", e[:4])
            if tag not in (273, 279):
                continue
            count = struct.unpack("<Q" if big else "<I", e[4:12] if big else e[4:8])[0]
            size = {3: 2, 4: 4, 16: 8}[typ]
            field = e[12:20] if big else e[8:12]
            if count * size <= off_sz:
                raw = field[strip * size:(strip + 1) * size]
            else:
                fh.seek(struct.unpack(off_fmt, field[:off_sz])[0] + strip * size)
                raw = fh.read(size)
            found[tag] = int.from_bytes(raw, "little")
    return found[273], found[279]


def make(shape, dt, rng):
    n = int(np.prod(shape))
    if np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        arr = (np.arange(n) % min(int(info.max), 4000)).astype(dt).reshape(shape)
        arr.flat[0] = info.min          # extremes catch sign/width mistakes
        arr.flat[1] = info.max
        return arr
    return (rng.standard_normal(shape) * 1000).astype(dt)


def write_imagej_crafted(path, arr, big, images, offset=0, pad=0):
    """An ImageJ stack of uint16 (z, y, x) slices, little-endian, classic or BigTIFF, whose description says
    images=images and whose StripOffsets is offset (0: where the slices are, pad bytes after the description): the
    crafted stacks of check_imagej_crafted."""
    z, y, x = arr.shape
    desc = f"ImageJ=1.11a\nimages={images}\nslices={images}\n".encode() + b"\x00"
    n, ew, cw, ow = 9, (20 if big else 12), (8 if big else 2), (8 if big else 4)
    ifd = 16 if big else 8
    desc_off = ifd + cw + n * ew + ow
    pix_off = desc_off + len(desc) + pad
    o = "Q" if big else "I"

    def entry(tag, typ, count, value):
        return struct.pack("<HH" + o + o, tag, typ, count, value)

    ents = [entry(256, 3, 1, x), entry(257, 3, 1, y), entry(258, 3, 1, 16), entry(259, 3, 1, 1), entry(262, 3, 1, 1),
            entry(270, 2, len(desc), desc_off), entry(273, 16 if big else 4, 1, offset or pix_off),
            entry(278, 3, 1, y), entry(279, 16 if big else 4, 1, x * y * 2)]
    head = b"II" + (struct.pack("<HHHQ", 43, 8, 0, ifd) if big else struct.pack("<HI", 42, ifd))
    body = head + struct.pack("<" + ("Q" if big else "H"), n) + b"".join(ents) + struct.pack("<" + o, 0) + desc
    with open(path, "wb") as f:
        f.write(body + b"\x00" * (pix_off - len(body)) + arr.astype("<u2").tobytes())


def check_imagej_crafted(tmp):
    """ImageJ stacks whose data cannot be in the file, where the end of the data asked for overflowed 64 bits in the
    ImageJ reader's check and wrapped to a place inside the file: each read must raise, the library must say that the
    file "ends before its image data does", and out= must be left as it was. A BigTIFF stack with its data at 2^64
    less two slices (slice 2 wrapped to offset 16 and was read from the header), a classic one with its data at 4 GB,
    and images= counts whose bytes do not fit in 64 bits (2^52 + 1 slices of 4 KB, whose bytes wrapped to one slice's,
    so that the read wrote five slices past its output, and -1), and 2^40 slices, whose 4 PB fit in 64 bits but not
    in the file (they were allocated first, and the read failed without a word when they could not be). The reads run
    in a child process, which prints what the library says; the slices that are in the file still read."""
    import json
    import subprocess
    z, y, x = 6, 64, 32
    arr = ((np.arange(z * y * x, dtype=np.uint64) * 37 + 3) % 65000 + 1).astype(np.uint16).reshape(z, y, x)
    slice_bytes = y * x * 2
    cases = [
        ("big 2^64", True, "6", (1 << 64) - 2 * slice_bytes + 16, [[2, 3], [1, 2], None]),
        ("classic 4 GB", False, "6", 0xFFFFF000, [[2, 3], None]),
        ("images 2^52+1", False, str((1 << 52) + 1), 0, [None, [6, 7], [5, 7]]),
        ("images -1", False, "-1", 0, [None, [6, 7]]),
        ("images 2^40", False, str(1 << 40), 0, [None, [6, 7], [5, 7]]),
    ]
    code = r"""
import json, sys
import numpy as np
import cpptiff
path, ranges, z, y, x = sys.argv[1], json.loads(sys.argv[2]), 6, 64, 32
res = []
for zr in ranges:
    for order in ("C", "F"):
        for use_out in ((False, True) if zr else (False,)):
            n = zr[1] - zr[0] if zr else 0
            out = None
            if use_out:
                out = np.full((n, y, x), 0xABAB, np.uint16) if order == "C" else np.full((y, x, n), 0xABAB, np.uint16, order="F")
            try:
                cpptiff.read_tiff(path, zr, out=out, order=order)
                got = "read"
            except (RuntimeError, ValueError, IndexError, MemoryError) as e:
                got = "raised" if out is None or bool((out == 0xABAB).all()) else "raised, out written"
            res.append([str(zr), order, use_out, got])
sys.stdout.flush()
print("RESULT " + json.dumps(res), flush=True)
"""
    for name, big, images, offset, ranges in cases:
        path = os.path.join(tmp, "ij_crafted.tif")
        write_imagej_crafted(path, arr, big, images, offset)
        said, res, why = "", None, "timed out"
        try:
            child = subprocess.run([sys.executable, "-c", code, path, json.dumps(ranges)], capture_output=True,
                                   text=True, timeout=300)
            said, why = child.stdout, f"exit {child.returncode}: {(child.stdout + child.stderr)[-300:]}"
            lines = [ln for ln in said.splitlines() if ln.startswith("RESULT ")]
            res = json.loads(lines[-1][7:]) if lines else None
        except subprocess.TimeoutExpired:
            pass
        if not check(res is not None, f"crafted imagej {name}: the child died or hung ({why})"):
            os.remove(path)
            continue
        for zr, order, use_out, got in res:
            check(got == "raised", f"crafted imagej {name}: z_range {zr} order {order} out={use_out}: {got}")
        check(said.count("ends before its image data does") >= len(res),
              f"crafted imagej {name}: the library said \"ends before its image data does\" "
              f"{said.count('ends before its image data does')} times for {len(res)} reads")
        # (the data's slices, where the stack's offset is where they are)
        if not offset:
            check(np.array_equal(cpptiff.read_tiff(path, [0, z]), arr), f"crafted imagej {name}: its slices in the file")
        os.remove(path)


def write_imagej_tiff(path, arr, byteorder="<"):
    """Minimal single-IFD ImageJ-format TIFF: one IFD describing slice 0, every
    slice's raw data contiguous after it, and an ImageJ description carrying
    images=Z. This is the layout ImageJ's fast save produces, which cpp-tiff
    reads through its ImageJ fast path -- the library's own writer cannot
    produce it, hence this hand-rolled fixture writer. arr is (z, y, x) or
    (z, y, x, 3)."""
    e = byteorder
    z, y, x = arr.shape[:3]
    spp = arr.shape[3] if arr.ndim == 4 else 1
    bits = arr.dtype.itemsize * 8
    desc = f"ImageJ=1.11a\nimages={z}\nslices={z}\n".encode() + b"\x00"
    if len(desc) % 2:
        desc += b"\x00"

    def entry(tag, typ, count, value_field):
        return struct.pack(e + "HHI", tag, typ, count) + value_field

    def short_v(v):
        return struct.pack(e + "H", v) + b"\x00\x00"

    def long_v(v):
        return struct.pack(e + "I", v)

    nentries = 11
    aux_off = 8 + 2 + nentries * 12 + 4
    bps_blob = struct.pack(e + f"{spp}H", *([bits] * spp)) if spp > 1 else b""
    desc_off = aux_off + len(bps_blob)
    pixel_off = desc_off + len(desc)
    pixel_off += pixel_off % 2

    ents = [
        entry(256, 3, 1, short_v(x)),                        # ImageWidth
        entry(257, 3, 1, short_v(y)),                        # ImageLength
        entry(258, 3, spp, short_v(bits) if spp == 1 else long_v(aux_off)),
        entry(259, 3, 1, short_v(1)),                        # Compression: none
        entry(262, 3, 1, short_v(2 if spp == 3 else 1)),     # Photometric
        entry(270, 2, len(desc), long_v(desc_off)),          # ImageDescription
        entry(273, 4, 1, long_v(pixel_off)),                 # StripOffsets
        entry(277, 3, 1, short_v(spp)),                      # SamplesPerPixel
        entry(278, 3, 1, short_v(y)),                        # RowsPerStrip
        entry(279, 4, 1, long_v(x * y * spp * (bits // 8))), # StripByteCounts
        entry(284, 3, 1, short_v(1)),                        # PlanarConfig: chunky
    ]
    with open(path, "wb") as f:
        f.write((b"II" if e == "<" else b"MM") + struct.pack(e + "HI", 42, 8))
        f.write(struct.pack(e + "H", nentries) + b"".join(ents) + struct.pack(e + "I", 0))
        f.write(bps_blob + desc)
        if f.tell() < pixel_off:
            f.write(b"\x00" * (pixel_off - f.tell()))
        f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder(e)).tobytes())


def _append_ifd(out, entries, e):
    """Append an IFD of (tag, type, values) entries to out, with values that do
    not fit in an entry stored just before it. Types are 2 (ASCII, values a
    bytes object), 3 (SHORT) and 4 (LONG). Returns where its next-IFD offset
    is, for linking the next IFD."""
    fields = []
    for tag, typ, vals in sorted(entries):
        raw = bytes(vals) if typ == 2 else struct.pack(e + ("H" if typ == 3 else "I") * len(vals), *vals)
        if len(raw) > 4:
            out += b"\x00" * (len(out) % 2)
            fields.append((tag, typ, len(vals), struct.pack(e + "I", len(out))))
            out += raw
        else:
            fields.append((tag, typ, len(vals), raw.ljust(4, b"\x00")))
    out += b"\x00" * (len(out) % 2)
    ifd = len(out)
    out += struct.pack(e + "H", len(fields))
    for tag, typ, n, value in fields:
        out += struct.pack(e + "HHI", tag, typ, n) + value
    out += struct.pack(e + "I", 0)
    return ifd, len(out) - 4


def write_described_tiff(path, arr, desc, compression=1, tile=0):
    """A little-endian uint16 TIFF of one directory a slice of arr (z, y, x), in strips of 8 rows or tiles of
    tile x tile, compression 1 (none) or 8 (deflate), with desc as the first directory's ImageDescription: files with
    an ImageJ description that the ImageJ reader does not read."""
    z, y, x = arr.shape
    out = bytearray(b"II" + struct.pack("<HI", 42, 0))
    link = 4
    for k in range(z):
        img = arr[k].astype("<u2")
        if tile:
            pieces = []
            for ty in range(0, y, tile):
                for tx in range(0, x, tile):
                    t = np.zeros((tile, tile), "<u2")
                    part = img[ty:ty + tile, tx:tx + tile]
                    t[:part.shape[0], :part.shape[1]] = part
                    pieces.append(t.tobytes())
        else:
            pieces = [img[r:r + 8].tobytes() for r in range(0, y, 8)]
        offsets, counts = [], []
        for raw in pieces:
            data = zlib.compress(raw) if compression == 8 else raw
            offsets.append(len(out))
            counts.append(len(data))
            out += data
        entries = [(256, 4, [x]), (257, 4, [y]), (258, 3, [16]), (259, 3, [compression]), (262, 3, [1])]
        if tile:
            entries += [(322, 4, [tile]), (323, 4, [tile]), (324, 4, offsets), (325, 4, counts)]
        else:
            entries += [(273, 4, offsets), (278, 4, [8]), (279, 4, counts)]
        if k == 0:
            entries.append((270, 2, desc.encode() + b"\x00"))
        ifd, nxt = _append_ifd(out, entries, "<")
        out[link:link + 4] = struct.pack("<I", ifd)
        link = nxt
    with open(path, "wb") as f:
        f.write(out)


def write_planar_tiff(path, arr, rps, compression=1, byteorder="<", desc=None):
    """Planar (PLANARCONFIG=2) RGB or RGBA TIFF: each color stored as its own
    image, every strip of the first color, then of the next. arr is
    (z, y, x, c); compression is 1 (none) or 8 (deflate, with zlib). The
    library's writer only writes chunky color, hence this fixture writer."""
    e = byteorder
    z, y, x, spp = arr.shape
    rps = min(rps, y)
    nstrips = -(-y // rps)
    out = bytearray((b"II" if e == "<" else b"MM") + struct.pack(e + "HI", 42, 0))
    link = 4                                 # where the next IFD's offset goes
    for k in range(z):
        offsets, counts = [], []
        for p in range(spp):
            plane = arr[k, :, :, p].astype(arr.dtype.newbyteorder(e))
            for s in range(nstrips):
                raw = plane[s * rps:(s + 1) * rps].tobytes()
                data = zlib.compress(raw) if compression == 8 else raw
                offsets.append(len(out))
                counts.append(len(data))
                out += data
        entries = [
            (256, 4, [x]), (257, 4, [y]), (258, 3, [arr.dtype.itemsize * 8] * spp),
            (259, 3, [compression]), (262, 3, [2]),                  # RGB
            (273, 4, offsets), (277, 3, [spp]), (278, 4, [rps]), (279, 4, counts),
            (284, 3, [2]),                                           # PlanarConfig: separate
            (339, 3, [{"u": 1, "i": 2, "f": 3}[arr.dtype.kind]] * spp),
        ]
        if spp == 4:
            entries.append((338, 3, [2]))     # ExtraSamples: unassociated alpha
        if desc is not None and k == 0:
            entries.append((270, 2, desc.encode() + b"\x00"))   # ImageDescription
        ifd, nxt = _append_ifd(out, entries, e)
        out[link:link + 4] = struct.pack(e + "I", ifd)
        link = nxt
    with open(path, "wb") as f:
        f.write(out)


def test_gpu_capture(tmp, have_torch):
    """GPU reads and writes beside CUDA graph captures, in a process of its own (main's GPU block). With PyTorch: beside
    torch.cuda.graph in its default mode (global, which forbids other threads the CUDA calls it holds unsafe and is
    invalidated when one is tried), a thread's read into a tensor (its default stream), write, write of a strided tensor
    (copied by the wrapper first), gpu_release_buffers(), read given a stream and read with gpu=True (with CuPy) all
    work, and the graph is captured and replays; inside a capture on the calling thread, thread-local and global, a read
    given the capturing stream, a read given no stream (its default: out's library's current stream, the one being
    captured), a write given no stream and a write of a tensor the wrapper would copy first raise GpuError before
    anything is queued (work_may_still_run False, out untouched, nothing written), and a read given another stream
    works. With CuPy: beside a capture on a CuPy Stream() (a blocking stream), in another thread a read given no stream
    (the legacy default stream, which CUDA lets nobody use then) and a write of a broadcast array (copied on that
    stream first) raise GpuError in the same way, while reads given a non-blocking stream (gpu=True's too) and a write of
    a contiguous array work; inside a capture on a non-blocking CuPy stream current on this thread, a write of a
    broadcast array and a read given no stream raise GpuError, reads given another stream work; the graphs are captured
    and launch right; and while that stream's capture is invalidated, a read and a write given no stream raise GpuError
    saying so. A write that copies its data first, given a stream other than the data's current one that is being
    captured (CuPy data inside torch.cuda.graph given PyTorch's capturing stream; a PyTorch tensor inside a CuPy capture
    given that stream), raises GpuError before it copies, nothing written and the capture valid. PyTorch's cases are
    skipped, with a note, without PyTorch"""
    import json
    import subprocess
    if not have_torch:
        print("  (no PyTorch: the torch.cuda.graph cases skipped)")
    shape = (16, 256, 256)
    want = ((np.arange(np.prod(shape), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(shape)
    path = os.path.join(tmp, "gpu_capture.tif")
    cpptiff.write_tiff(path, want, "zstd")
    code = r"""
import inspect, json, os, sys, threading
import numpy as np, cpptiff, cupy
path, tmp, have_torch = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
want = cpptiff.read_tiff(path)
res = {}
def attempt(call):
    try:
        call()
        return 'ok'
    except cpptiff.GpuError as e:
        return ['GpuError', e.work_may_still_run, str(e)[:300]]
    except Exception as e:
        return [type(e).__name__, str(e)[:300]]
def in_thread(calls):
    out = []
    t = threading.Thread(target=lambda: out.extend(attempt(c) for c in calls), daemon=True)
    t.start()
    t.join(300)
    return out if len(out) == len(calls) else out + ['no answer in 300 s']
def back(name):
    p = os.path.join(tmp, name)
    return os.path.exists(p) and bool(np.array_equal(cpptiff.read_tiff(p), want))
def gone(*names):
    return not any(os.path.exists(os.path.join(tmp, n)) for n in names)
if have_torch:
    import torch
    x, y = torch.zeros(1000, device='cuda'), torch.zeros(1000, device='cuda')
    y.copy_(x * 2 + 1)
    y.add_(x)
    t1, t2 = (torch.full(want.shape, 7, dtype=torch.int16, device='cuda') for _ in range(2))
    td = torch.as_tensor(want, device='cuda')
    # (a strided tensor of the data: every second column of one twice as wide)
    tstr = torch.as_tensor(np.repeat(want, 2, axis=2), device='cuda')[:, :, ::2]
    side = torch.cuda.Stream()
    modes = 'capture_error_mode' in inspect.signature(torch.cuda.graph.__init__).parameters
    def graph(body, mode=None):
        g = torch.cuda.CUDAGraph()
        r = None
        try:
            with torch.cuda.graph(g, **({'capture_error_mode': mode} if mode else {})):
                y.copy_(x * 2 + 1)
                r = body()
                y.add_(x)
            x.fill_(3)
            y.zero_()
            g.replay()
            torch.cuda.synchronize()
            x.zero_()
            return r, 'ok' if bool((y == 10).all()) else 'the replayed graph gave other values'
        except Exception as e:
            return r, f'{type(e).__name__}: {str(e)[:300]}'
    held = {}
    calls = [lambda: cpptiff.read_tiff(path, out=t1),
             lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w1.tif'), td, 'zstd', stream=side),
             lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w2.tif'), tstr, 'zstd', stream=side),
             cpptiff.gpu_release_buffers,
             lambda: cpptiff.read_tiff(path, out=t2, stream=side),
             lambda: held.update(g=cpptiff.read_tiff(path, gpu=True))]
    r, cap = graph(lambda: in_thread(calls))
    torch.cuda.synchronize()
    res['torch_global'] = dict(calls=r, capture=cap, t1=bool((t1.cpu().numpy() == want).all()), t2=bool((t2.cpu().numpy() == want).all()),
                               w1=back('gpu_capture_w1.tif'), w2=back('gpu_capture_w2.tif'),
                               gpu_true='g' in held and bool((cupy.asnumpy(held['g']) == want).all()))
    # (inside a capture on this thread)
    one = torch.full((1, 1, 1), 5, dtype=torch.int16, device='cuda')
    for mode in ('thread_local', 'global'):
        if mode == 'thread_local' and not modes:
            res['torch_same_thread_' + mode] = 'skipped'
            continue
        t3, t4 = (torch.full(want.shape, 7, dtype=torch.int16, device='cuda') for _ in range(2))
        r, cap = graph(lambda: [attempt(lambda: cpptiff.read_tiff(path, out=t3, stream=torch.cuda.current_stream())),
                                attempt(lambda: cpptiff.read_tiff(path, out=t3)),
                                attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w3.tif'), td, 'zstd')),
                                attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w4.tif'), one.expand(*want.shape), 'zstd', stream=side)),
                                attempt(lambda: cpptiff.read_tiff(path, out=t4, stream=side))], mode if modes else None)
        torch.cuda.synchronize()
        w4 = os.path.join(tmp, 'gpu_capture_w4.tif')
        res['torch_same_thread_' + mode] = dict(calls=r, capture=cap, t3_untouched=bool((t3.cpu().numpy() == 7).all()),
                                                t4=bool((t4.cpu().numpy() == want).all()), not_written=gone('gpu_capture_w3.tif', 'gpu_capture_w4.tif'),
                                                w4=None if not os.path.exists(w4) else 'fives' if bool((cpptiff.read_tiff(w4) == 5).all()) else 'other values')
        for n in ('gpu_capture_w3.tif', 'gpu_capture_w4.tif'):
            if os.path.exists(os.path.join(tmp, n)):
                os.remove(os.path.join(tmp, n))
a, b = cupy.zeros(1000, dtype=cupy.float32), cupy.zeros(1000, dtype=cupy.float32)
cupy.multiply(a, 2, out=b)
cupy.add(b, a, out=b)
c1, c2 = (cupy.full(want.shape, 7, dtype=cupy.int16) for _ in range(2))
cone, cwant = cupy.full((1, 1, 1), 5, dtype=cupy.int16), cupy.asarray(want)
cside = cupy.cuda.Stream(non_blocking=True)
def launched(s, body):
    r, cap = None, 'ok'
    try:
        with s:
            s.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = body()
                cupy.add(b, a, out=b)
            finally:
                g = s.end_capture()
            a.fill(3)
            b.fill(0)
            g.launch()
        s.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:300]}'
    cupy.cuda.Device().synchronize()
    a.fill(0)
    return r, cap
# (a write that copies its data first, given a stream other than the data's current one that is being captured: refused
# before it copies, nothing written, the capture valid; through the code that waited for the copy on the given stream with
# an event recorded outside its capture, the capture was invalidated)
if have_torch:
    cstr = cupy.asarray(np.repeat(want, 2, axis=2))[:, :, ::2]
    cupy.cuda.Device().synchronize()
    ra, capa = graph(lambda: attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w9.tif'), cstr, 'zstd',
                                                                stream=torch.cuda.current_stream())))
    torch.cuda.synchronize()
    sb = cupy.cuda.Stream(non_blocking=True)
    rb, capb = launched(sb, lambda: attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w10.tif'), tstr, 'zstd', stream=sb)))
    res['write_given_captured'] = dict(a=ra, capture_a=capa, b=rb, capture_b=capb, not_written=gone('gpu_capture_w9.tif', 'gpu_capture_w10.tif'))
held = {}
r, cap = launched(cupy.cuda.Stream(), lambda: in_thread([
    lambda: cpptiff.read_tiff(path, out=c1),
    lambda: cpptiff.read_tiff(path, out=c2, stream=cside),
    lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w5.tif'), cupy.broadcast_to(cone, want.shape), 'zstd', stream=cside),
    lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w6.tif'), cwant, 'zstd', stream=cside),
    lambda: held.update(g=cpptiff.read_tiff(path, gpu=True, stream=cside))]))
res['cupy_blocking'] = dict(calls=r, capture=cap, c1_untouched=bool((c1 == 7).all()), c2=bool((cupy.asnumpy(c2) == want).all()),
                            not_written=gone('gpu_capture_w5.tif'), w6=back('gpu_capture_w6.tif'),
                            gpu_true='g' in held and bool((cupy.asnumpy(held['g']) == want).all()))
c3 = cupy.full(want.shape, 7, dtype=cupy.int16)
held = {}
r, cap = launched(cupy.cuda.Stream(non_blocking=True), lambda: [
    attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w7.tif'), cupy.broadcast_to(cone, want.shape), 'zstd', stream=cside)),
    attempt(lambda: cpptiff.read_tiff(path, out=c3, stream=cside)),
    attempt(lambda: held.update(g=cpptiff.read_tiff(path, gpu=True, stream=cside))),
    attempt(lambda: cpptiff.read_tiff(path, out=c3))])
res['cupy_same_thread'] = dict(calls=r, capture=cap, c3=bool((cupy.asnumpy(c3) == want).all()),
                               gpu_true='g' in held and bool((cupy.asnumpy(held['g']) == want).all()), not_written=gone('gpu_capture_w7.tif'))
# (a capture on a non-blocking CuPy stream current on this thread, invalidated by a wait on it inside the capture, which
# CUDA refuses: CuPy's is_capturing then raises a plain RuntimeError; a read and a write given no stream are refused with
# a GpuError that says the capture was invalidated, out untouched, nothing written; then a read on that stream works)
c4 = cupy.full(want.shape, 7, dtype=cupy.int16)
s3 = cupy.cuda.Stream(non_blocking=True)
r, ended = None, 'no error'
with s3:
    s3.begin_capture()
    try:
        s3.synchronize()
    except Exception:
        pass
    try:
        r = [attempt(lambda: cpptiff.read_tiff(path, out=c4)),
             attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, 'gpu_capture_w8.tif'), cwant, 'zstd'))]
    finally:
        try:
            s3.end_capture()
        except Exception as e:
            ended = type(e).__name__
cupy.cuda.Device().synchronize()
untouched = bool((c4 == 7).all())
after = attempt(lambda: cpptiff.read_tiff(path, out=c4, stream=s3))
res['cupy_invalidated'] = dict(calls=r, end=ended, c4_untouched=untouched, after=after, c4=bool((cupy.asnumpy(c4) == want).all()),
                               not_written=gone('gpu_capture_w8.tif'))
print(json.dumps(res))
"""
    label = "GPU reads and writes beside CUDA graph captures (torch.cuda.graph, CuPy's begin_capture)"
    try:
        child = subprocess.run([sys.executable, "-c", code, path, tmp, "1" if have_torch else "0"], capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired as e:
        check(False, f"{label}: the child gave no answer in 900 s: {str(e.stderr or '')[-800:]}")
        return
    except (ValueError, IndexError):
        check(False, f"{label}: the child failed ({child.returncode}): {child.stderr[-800:]}")
        return
    before = len(_failures)

    def refused(x, words):
        return isinstance(x, list) and x[0] == 'GpuError' and x[1] is False and x[2].startswith('GPU: ') and words in x[2]

    data_lib, out_lib = "the current stream of the data's library", "the current stream of out's library"
    if have_torch:
        g = r.get('torch_global', {})
        check(g.get('capture') == 'ok' and g.get('calls') and all(c == 'ok' for c in g['calls']) and g.get('t1') and g.get('t2')
              and g.get('w1') and g.get('w2') and g.get('gpu_true'), f"beside torch.cuda.graph (global) in another thread: {g}")
        for mode in ('thread_local', 'global'):
            t = r.get('torch_same_thread_' + mode, {})
            if t == 'skipped':
                print(f"  (this PyTorch's torch.cuda.graph takes no capture_error_mode: the {mode} case skipped)")
                continue
            c = t.get('calls') or [None] * 5
            check(t.get('capture') == 'ok' and refused(c[0], 'is being captured into a CUDA graph') and refused(c[1], out_lib)
                  and refused(c[2], data_lib) and refused(c[3], data_lib) and c[4] == 'ok' and t.get('t3_untouched') and t.get('t4')
                  and t.get('not_written'), f"inside torch.cuda.graph ({mode}), on its thread: {t}")
    b = r.get('cupy_blocking', {})
    c = b.get('calls') or [None] * 5
    check(b.get('capture') == 'ok' and refused(c[0], 'legacy default stream') and c[1] == 'ok' and refused(c[2], 'legacy default stream')
          and c[3] == 'ok' and c[4] == 'ok' and b.get('c1_untouched') and b.get('c2') and b.get('not_written') and b.get('w6') and b.get('gpu_true'),
          f"beside a capture on a CuPy Stream(), in another thread: {b}")
    b = r.get('cupy_same_thread', {})
    c = b.get('calls') or [None] * 4
    check(b.get('capture') == 'ok' and refused(c[0], data_lib) and c[1] == 'ok' and c[2] == 'ok' and refused(c[3], out_lib) and b.get('c3')
          and b.get('gpu_true') and b.get('not_written'), f"inside a capture on a non-blocking CuPy stream, on its thread: {b}")
    if have_torch:
        b = r.get('write_given_captured', {})
        given = 'the stream given to this write (stream=)'
        check(refused(b.get('a'), given) and b.get('capture_a') == 'ok' and refused(b.get('b'), given) and b.get('capture_b') == 'ok'
              and b.get('not_written'), f"a write that copies its data first, given a stream being captured (inside torch.cuda.graph "
                                        f"with CuPy data, inside a CuPy capture with a PyTorch tensor): {b}")
    b = r.get('cupy_invalidated', {})
    c = b.get('calls') or [None] * 2
    check(refused(c[0], out_lib) and refused(c[0], 'a capture that an earlier error has invalidated') and refused(c[1], data_lib)
          and refused(c[1], 'a capture that an earlier error has invalidated') and b.get('c4_untouched') and b.get('not_written')
          and b.get('after') == 'ok' and b.get('c4'), f"a call given no stream while its CuPy stream's capture is invalidated: {b}")
    print(f"{label} {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_read_streams(tmp, have_torch):
    """The cases of _gpu_read_streams_cases, in a process of its own (its streams, kernels and CuPy pool apart from the
    suite's; main's GPU block)"""
    import subprocess
    label = "GPU reads given no stream, on out's current stream (and batches of outs on different streams)"
    code = ("import sys; sys.path.insert(0, sys.argv[3]); import test_python as t; "
            "print('RESULT', t._gpu_read_streams_cases(sys.argv[1], sys.argv[2] == '1'))")
    try:
        child = subprocess.run([sys.executable, "-c", code, tmp, "1" if have_torch else "0", os.path.dirname(os.path.abspath(__file__))],
                               capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired as e:
        check(False, f"{label}: the child gave no answer in 1200 s: {str(e.stderr or '')[-800:]}")
        return
    lines = child.stdout.splitlines()
    for l in lines:
        if not l.startswith("RESULT"):
            print(l)
    if not any(l.startswith("RESULT") for l in lines):
        check(False, f"{label}: the child failed ({child.returncode}): {child.stderr[-800:]}")
        return
    check("RESULT True" in lines, label)
    print(f"{label} {'OK' if 'RESULT True' in lines else 'FAIL'}")


def _gpu_read_streams_cases(tmp, have_torch):
    """A GPU read given no stream goes on out's library's current stream, after the work queued there (cpp-zarr's
    test_gpu_read_streams, ported). Each race queues on an out's stream a kernel of one thread that spins (about 0.3 s)
    and one that then fills the out with 7s, then reads with no stream given: a read that does not wait for that stream
    runs first and the 7s overwrite it. The mixed-stream batches: read_tiff_batch with no stream of outs on different
    streams, each filled late on its own, the later outs' streams spinning twice as long as the first's (or a batch on
    the first out's stream that did not wait for them would still find their fills done): two memories naming two
    streams; a CuPy array, a PyTorch tensor and memory naming a third stream, in two orders; a first out naming no stream
    (version 2) and a late CuPy array; a PyTorch out first and gpu=True's array from a block still being filled; and, in
    a child in which CuPy cannot be imported, PyTorch outs on two streams and memory naming stream 1 filled late on
    PyTorch's default stream. Every out must hold the data once all streams are done. Refused with GpuError, the outs
    untouched and the capture valid: a batch with an out naming a stream being captured, and beside a capture on a CuPy
    Stream() one whose first out names no stream (saying so). Memory naming a stream's handle as a NumPy integer reads
    right; naming -5 or a NumPy bool (and 0, main's block) raises GpuError, out untouched. With CuPy's MemoryAsyncPool:
    gpu=True given no stream inside a capture of CuPy's current stream raises GpuError before CuPy allocates anything (an
    allocator that counts: 0 calls), and given stream= another stream there makes its array on that stream and reads
    right, the capture valid (skipped, with a note, where this GPU or CuPy has no MemoryAsyncPool). With two GPUs, a
    batch of outs on both raises the library's error ("the reads' outputs are on more than one GPU"), not a failed wait,
    and strided CuPy data on GPU 1 written with GPU 0 current is
    copied on GPU 1. Writes that copy their data first (strided CuPy data, a strided PyTorch tensor, big-endian CuPy
    data, whole and strided), filled late on the data's current stream and given another stream, write the fill. With
    neither CuPy nor PyTorch, one out of the driver's memory reads right and a batch of such outs naming two streams
    raises GpuError ("needs CuPy or PyTorch"). PyTorch's cases are skipped, with a note, without PyTorch"""
    import contextlib
    import cupy
    torch = None
    if have_torch:
        import torch
    good = True

    def ok(cond, what):
        nonlocal good
        if not cond:
            good = False
            print(f"  {what}: FAIL")

    shape = (64, 64, 64)
    data = ((np.arange(np.prod(shape), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(shape)
    path = os.path.join(tmp, "gpu_streams.tif")
    cpptiff.write_tiff(path, data, "zstd")
    want = cpptiff.read_tiff(path)
    # (the library's first GPU read, its setup, before the timed cases)
    cpptiff.read_tiff(path, out=cupy.empty(shape, dtype=np.int16), stream=cupy.cuda.Stream.null)
    cupy.cuda.Device().synchronize()
    cycles = 400_000_000
    # (one thread spins, as torch.cuda._sleep does, then another kernel fills: behind a spin of 64 blocks of 256 threads
    # that then filled, a read on the legacy default stream got the right data 8 times of 8 on cpp-zarr's A100)
    kernels = cupy.RawModule(code=r"""
extern "C" __global__ void spin(long long cycles){
    const long long t0 = clock64();
    while(clock64() - t0 < cycles){}
}
extern "C" __global__ void fill(short* p, long long n){
    for(long long i = blockIdx.x*(long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x*blockDim.x) p[i] = 7;
}
extern "C" __global__ void fillv(short* p, long long n, short v){
    for(long long i = blockIdx.x*(long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x*blockDim.x) p[i] = v;
}""")
    spin, fill, fillv = kernels.get_function("spin"), kernels.get_function("fill"), kernels.get_function("fillv")

    def spin_fill(ptr, n, stream=None, times=1):
        # (on stream, a CuPy stream; by default CuPy's current one; a spin of times x cycles)
        kw = {} if stream is None else dict(stream=stream)
        spin((1,), (1,), (np.int64(times * cycles),), **kw)
        fill((64,), (256,), (np.uint64(ptr), np.int64(n)), **kw)

    def right(a):
        if type(a).__module__.split(".")[0] == "torch":
            return bool(np.array_equal(a.cpu().numpy(), want))
        return bool(np.array_equal(cupy.asnumpy(a), want))

    class CAI:
        # GPU memory known only by its __cuda_array_interface__ (version 3, naming stream st; or version 2, naming none)
        def __init__(self, arr, st, version=3):
            self.arr = arr
            self.__cuda_array_interface__ = dict(arr.__cuda_array_interface__, version=version, stream=st)
            if version < 3:
                del self.__cuda_array_interface__["stream"]

    def attempt(call):
        try:
            call()
            return "ok"
        except cpptiff.GpuError as e:
            return ["GpuError", e.work_may_still_run, str(e)[:400]]
        except Exception as e:
            return [type(e).__name__, str(e)[:300]]

    def in_thread(call):
        # attempt(call) in another thread (whose CuPy current stream is the legacy default stream), within 300 s
        import threading
        out = []
        t = threading.Thread(target=lambda: out.append(attempt(call)), daemon=True)
        t.start()
        t.join(300)
        return out[0] if out else "no answer in 300 s"

    def captured(s, body):
        # body() inside a capture on CuPy stream s, current on this thread; (body's result, 'ok' when the graph was
        # captured and launches right)
        a, b = cupy.zeros(1000, dtype=cupy.float32), cupy.zeros(1000, dtype=cupy.float32)
        cupy.multiply(a, 2, out=b)
        cupy.cuda.Device().synchronize()
        r, cap = None, "ok"
        try:
            with s:
                s.begin_capture()
                try:
                    cupy.multiply(a, 2, out=b)
                    r = body()
                    cupy.add(b, a, out=b)
                finally:
                    gr = s.end_capture()
                a.fill(3)
                b.fill(0)
                gr.launch()
            s.synchronize()
            if not bool((b == 9).all()):
                cap = "the launched graph gave other values"
        except Exception as e:
            cap = f"{type(e).__name__}: {str(e)[:200]}"
        cupy.cuda.Device().synchronize()
        return r, cap

    cs = cupy.cuda.Stream(non_blocking=True)
    # (PyTorch's streams: the second it hands out, as behind the first a read on the legacy default stream got the right
    # data 2 times of 2 on cpp-zarr's A100, behind the next ones it lost the race 14 times of 14)
    ts = None
    if torch is not None:
        torch.cuda.Stream()
        ts = torch.cuda.Stream()
    else:
        print("  (no PyTorch: its cases skipped)")
    # (memory naming a stream's handle as a NumPy integer, as some libraries give it)
    into = cupy.empty(shape, dtype=np.int16)
    spin_fill(into.data.ptr, into.size, cs)
    r = attempt(lambda: cpptiff.read_tiff(path, out=CAI(into, np.int64(cs.ptr))))
    cupy.cuda.Device().synchronize()
    ok(r == "ok" and right(into), f"a read into memory whose __cuda_array_interface__ names a stream's handle as a NumPy "
                                  f"integer, after the work there ({r})")
    into = cupy.full(shape, 7, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    for st in (-5, np.bool_(True), True):
        r = attempt(lambda: cpptiff.read_tiff(path, out=CAI(into, st)))
        ok(isinstance(r, list) and r[0] == "GpuError" and r[1] is False and r[2].startswith("GPU: ") and f"names the stream {st!r}" in r[2]
           and bool((into == 7).all()), f"a read into memory whose __cuda_array_interface__ names the stream {st!r} refused ({r})")

    # The mixed-stream batch: outs on different streams, each filled late on its own; no stream given
    hs, hs2 = cupy.cuda.Stream(non_blocking=True), cupy.cuda.Stream(non_blocking=True)

    def mixed(kinds):
        # kinds: 'cupy' (CuPy's current stream, cs), 'torch' (PyTorch's current stream, ts), 'cai' (memory naming hs),
        # 'cai2' (memory naming hs2); whether each out holds the data. (The later outs' streams spin twice as long as the
        # first's, so that a batch on the first out's stream that did not wait for them would find their fills still to
        # come)
        outs, keep = [], []
        cupy.cuda.Device().synchronize()
        with cs, (torch.cuda.stream(ts) if torch is not None else contextlib.nullcontext()):
            for i, k in enumerate(kinds):
                times = 1 if i == 0 else 2
                if k == "torch":
                    t = torch.empty(shape, dtype=torch.int16, device="cuda")
                    torch.cuda._sleep(times * cycles)
                    t.fill_(7)
                    outs.append(t)
                    keep.append(t)
                else:
                    a = cupy.empty(shape, dtype=np.int16)
                    spin_fill(a.data.ptr, a.size, {"cupy": None, "cai": hs, "cai2": hs2}[k], times)
                    outs.append(a if k == "cupy" else CAI(a, (hs if k == "cai" else hs2).ptr))
                    keep.append(a)
            r = attempt(lambda: cpptiff.read_tiff_batch([(path, None, o) for o in outs]))
        # (once every stream's work is done: an out whose fill the batch did not wait for holds 7s)
        cupy.cuda.Device().synchronize()
        if torch is not None:
            torch.cuda.synchronize()
        return [right(k) for k in keep] if r == "ok" else r

    cases = [["cai", "cai2"]]
    cases += [["cupy", "torch", "cai"], ["cai", "torch", "cupy"]] if torch is not None else [["cupy", "cai"], ["cai", "cupy"]]
    for kinds in cases:
        got = mixed(kinds)
        ok(isinstance(got, list) and all(x is True for x in got),
           f"RACE batch {'+'.join(kinds)}: a batch given no stream of outs on different streams, each filled late on its own: {got}")
    # (a batch whose first out names no stream (version 2: the legacy default stream, nothing queued) and whose second, a
    # CuPy array, is filled late on CuPy's current stream)
    a0 = cupy.zeros(shape, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    with cs:
        c = cupy.empty(shape, dtype=np.int16)
        spin_fill(c.data.ptr, c.size)
        r = attempt(lambda: cpptiff.read_tiff_batch([(path, None, CAI(a0, None, version=2)), (path, None, c)]))
    cupy.cuda.Device().synchronize()
    ok(r == "ok" and right(a0) and right(c), f"RACE batch nostream+cupy: a batch given no stream whose first out names no stream "
                                             f"and whose CuPy out is filled late ({r}, {right(c)})")
    # (a batch of a PyTorch out first, on a stream with nothing queued, and gpu=True's new array, made by CuPy's pool on
    # its current stream from a block still being filled there)
    if torch is not None:
        t0 = torch.empty(shape, dtype=torch.int16, device="cuda")
        torch.cuda.synchronize()
        default_pool = cupy.cuda.get_allocator() == cupy.get_default_memory_pool().malloc
        with cs, torch.cuda.stream(torch.cuda.Stream()):
            junk = cupy.empty(shape, dtype=np.int16)
            spin_fill(junk.data.ptr, junk.size)
            ptr = junk.data.ptr
            del junk
            got = []
            r = attempt(lambda: got.extend(cpptiff.read_tiff_batch([(path, None, t0), (path, None)], gpu=True)))
        cupy.cuda.Device().synchronize()
        torch.cuda.synchronize()
        if default_pool:
            ok(r == "ok" and got[1].data.ptr == ptr, f"gpu=True's array in a batch made from the block freed while still being filled ({r})")
        else:
            print("  (CuPy's allocator is not its default pool: whether gpu=True's array reused the block not checked)")
        ok(r == "ok" and right(t0) and right(got[1]), f"RACE batch torch+gpuTrue: a batch given no stream of a PyTorch out and "
                                                      f"gpu=True's array from a block still being filled ({r})")
    # (an out whose __cuda_array_interface__ names a stream being captured: refused, the outs untouched, the capture valid)
    o1, o2 = cupy.full(shape, 7, dtype=np.int16), cupy.full(shape, 7, dtype=np.int16)
    sc = cupy.cuda.Stream(non_blocking=True)
    r, cap = captured(sc, lambda: in_thread(lambda: cpptiff.read_tiff_batch([(path, None, o1), (path, None, CAI(o2, sc.ptr))])))
    ok(cap == "ok" and isinstance(r, list) and r[0] == "GpuError" and r[1] is False and "is being captured" in r[2]
       and "__cuda_array_interface__ names" in r[2] and bool((o1 == 7).all()) and bool((o2 == 7).all()),
       f"a batch given no stream with an out whose __cuda_array_interface__ names a stream being captured (capture: {cap}; {r})")
    # (beside a capture on a blocking CuPy Stream(), in another thread, a batch whose first out names no stream, the legacy
    # default stream, and whose second names a non-blocking stream: refused, saying that out names no stream)
    o1, o2 = cupy.full(shape, 7, dtype=np.int16), cupy.full(shape, 7, dtype=np.int16)
    r, cap = captured(cupy.cuda.Stream(), lambda: in_thread(lambda: cpptiff.read_tiff_batch(
        [(path, None, CAI(o1, None, version=2)), (path, None, CAI(o2, hs.ptr))])))
    ok(cap == "ok" and isinstance(r, list) and r[0] == "GpuError" and r[1] is False and "names no stream" in r[2]
       and bool((o1 == 7).all()) and bool((o2 == 7).all()),
       f"beside a capture on a CuPy Stream(), a batch given no stream whose first out names no stream (capture: {cap}; {r})")

    # gpu=True inside a capture of CuPy's current stream with CuPy's stream-ordered pool, MemoryAsyncPool, which allocates
    # on the current stream, so into the capture: given no stream, refused before CuPy allocates anything; given stream=
    # another stream, the array is made on that stream, not in the capture, and the read works
    pool, why = None, ""
    try:
        if not cupy.cuda.runtime.deviceGetAttribute(cupy.cuda.runtime.cudaDevAttrMemoryPoolsSupported, cupy.cuda.Device().id):
            why = "this GPU or driver has no stream-ordered memory pools"
        else:
            pool = cupy.cuda.MemoryAsyncPool()
            pool.malloc(1024)
            cupy.cuda.Device().synchronize()
    except Exception as e:
        pool, why = None, f"{type(e).__name__}: {str(e)[:200]}"
    if pool is None:
        print(f"  (no MemoryAsyncPool ({why}): gpu=True's cases inside a capture of CuPy's current stream skipped)")
    else:
        before = cupy.cuda.get_allocator()
        asked = []

        def counted(n):
            asked.append(n)
            return pool.malloc(n)
        n_asked = []

        def body():
            cupy.cuda.set_allocator(counted)
            try:
                return attempt(lambda: cpptiff.read_tiff(path, gpu=True))
            finally:
                n_asked.append(len(asked))
                cupy.cuda.set_allocator(before)
        r, cap = captured(cupy.cuda.Stream(non_blocking=True), body)
        ok(cap == "ok" and isinstance(r, list) and r[0] == "GpuError" and r[1] is False and "is being captured" in r[2]
           and n_asked == [0], f"BUG1 gpu=True given no stream inside a capture of CuPy's current stream with MemoryAsyncPool "
                               f"(capture: {cap}; allocations asked {n_asked}; {r})")
        side = cupy.cuda.Stream(non_blocking=True)
        held = {}

        def body2():
            cupy.cuda.set_allocator(pool.malloc)
            try:
                return attempt(lambda: held.update(g=cpptiff.read_tiff(path, gpu=True, stream=side)))
            finally:
                cupy.cuda.set_allocator(before)
        r, cap = captured(cupy.cuda.Stream(non_blocking=True), body2)
        ok(cap == "ok" and r == "ok" and "g" in held and right(held["g"]),
           f"BUG2 gpu=True given stream= another stream inside a capture of CuPy's current stream with MemoryAsyncPool "
           f"(capture: {cap}; {r})")
        # (and given stream= the stream being captured: refused before CuPy allocates anything on it)
        asked.clear()
        n_asked.clear()
        sa = cupy.cuda.Stream(non_blocking=True)

        def body3():
            cupy.cuda.set_allocator(counted)
            try:
                return attempt(lambda: cpptiff.read_tiff(path, gpu=True, stream=sa))
            finally:
                n_asked.append(len(asked))
                cupy.cuda.set_allocator(before)
        r, cap = captured(sa, body3)
        ok(cap == "ok" and isinstance(r, list) and r[0] == "GpuError" and r[1] is False and "is being captured" in r[2]
           and n_asked == [0], f"gpu=True given stream= the stream being captured, with MemoryAsyncPool (capture: {cap}; "
                               f"allocations asked {n_asked}; {r})")
        del held
    # Writes that copy their data first (strided data; CuPy data in the other byte order), given stream= another stream:
    # the copy goes on the data's library's current stream, behind the late fill there, and the write's stream waits for
    # it on the GPU. Each write is made once first, the same way but filled at once with 5, then raced behind a spin of
    # about 0.9 s with the data filled with 9: the copy's memory comes from a pool, which hands out again the block the
    # first call's copy left its values in, so a write that does not wait for the copy reads 5s (with one fill value for
    # both calls, a write that did not wait read the right values from that block: 12 of 12 raced writes on a TITAN V)
    other = cupy.cuda.Stream(non_blocking=True)
    pw = os.path.join(tmp, "gpu_streams_w.tif")

    def write_race(label, make, fill_late, write, want):
        # make(): the data's storage (zeroed); fill_late(storage, times, write, value): queues on the data's current
        # stream a spin of times x cycles (0: none) and a fill with value, then calls write(storage); want(value): the
        # value the file must then hold. Done once with no spin and 5, then raced with 9
        for times, value in ((0, 5), (3, 9)):
            st = make()
            cupy.cuda.Device().synchronize()
            if torch is not None:
                torch.cuda.synchronize()
            r = fill_late(st, times, write, value)
            cupy.cuda.Device().synchronize()
            if torch is not None:
                torch.cuda.synchronize()
            got = cpptiff.read_tiff(pw) if r == "ok" else None
            if not (r == "ok" and got.dtype == np.int16 and bool((got == want(value)).all())):
                ok(False, f"WRITE {label}{' (raced)' if times else ' (first, not raced)'}: a write of data filled late on its "
                          f"current stream with {value}, given another stream, must hold {want(value)} "
                          f"({r}; {None if got is None else np.unique(got)[:5]})")

    def cupy_fill(st, times, write, value):
        with cs:
            if times:
                spin((1,), (1,), (np.int64(times * cycles),))
            fillv((64,), (256,), (np.uint64(st.data.ptr), np.int64(st.size), np.int16(value)))
            return attempt(lambda: write(st))
    write_race("strided cupy", lambda: cupy.zeros((48, 64, 128), dtype=np.int16), cupy_fill,
               lambda st: cpptiff.write_tiff(pw, st[:, :, ::2], "zstd", stream=other), lambda v: v)
    # (CuPy holds data in the other byte order only as a view, and cannot slice one: a strided one is a view of strided
    # data. A value stored as this machine's int16, seen as big-endian, is that value times 256)
    write_race("bigendian cupy", lambda: cupy.zeros((48, 64, 64), dtype=np.int16), cupy_fill,
               lambda st: cpptiff.write_tiff(pw, st.view(np.dtype(">i2")), "zstd", stream=other), lambda v: v * 256)
    write_race("bigendian cupy strided", lambda: cupy.zeros((48, 64, 128), dtype=np.int16), cupy_fill,
               lambda st: cpptiff.write_tiff(pw, st[:, :, ::2].view(np.dtype(">i2")), "zstd", stream=other), lambda v: v * 256)
    if torch is not None:
        tother = torch.cuda.Stream()

        def torch_fill(st, times, write, value):
            with torch.cuda.stream(ts):
                if times:
                    torch.cuda._sleep(times * cycles)
                st.fill_(value)
                return attempt(lambda: write(st))
        write_race("strided torch", lambda: torch.zeros((48, 64, 128), dtype=torch.int16, device="cuda"), torch_fill,
                   lambda st: cpptiff.write_tiff(pw, st[:, :, ::2], "zstd", stream=tother), lambda v: v)
    # (big-endian CuPy data of other types, ranks and layouts, not raced: each must write its values. CuPy makes such data
    # only as a view of data in this machine's order holding the big-endian bytes)
    def be_cupy(vals, order_):
        big = np.ascontiguousarray(vals).astype(vals.dtype.newbyteorder('>'))
        host = big.view(vals.dtype.newbyteorder('='))
        dev_ = cupy.asfortranarray(cupy.asarray(host)) if order_ == 'F' else cupy.asarray(host)
        return dev_.view(vals.dtype.newbyteorder('>'))
    vals3 = (np.arange(6 * 40 * 24) % 5003).reshape(6, 40, 24)
    be_cases = [("int32", vals3.astype(np.int32) - 2000, "C", other), ("float32", vals3.astype(np.float32) / 7, "C", other),
                ("float64", vals3.astype(np.float64) / 7, "C", other),
                ("uint16 order='F' (y, x, z)", np.asfortranarray(np.moveaxis(vals3.astype(np.uint16), 0, -1)), "F", other),
                ("int16 2D", vals3[0].astype(np.int16), "C", other), ("int16, no stream given", vals3.astype(np.int16), "C", None)]
    for name, vals, order_, st in be_cases:
        pb = os.path.join(tmp, "gpu_streams_be.tif")
        r = attempt(lambda: cpptiff.write_tiff(pb, be_cupy(vals, order_), "zstd", order=order_, stream=st))
        cupy.cuda.Device().synchronize()
        got = cpptiff.read_tiff(pb, order=order_) if r == "ok" else None
        ok(r == "ok" and got.dtype == vals.dtype and np.array_equal(got, vals),
           f"BEWRITE big-endian CuPy {name}: written with its values ({r}; "
           f"{None if got is None else (got.dtype, got.ravel()[:3], vals.ravel()[:3])})")
    # (a big-endian complex view: refused as complex data is, before anything is swapped)
    r = attempt(lambda: cpptiff.write_tiff(os.path.join(tmp, "gpu_streams_c8.tif"),
                                           cupy.zeros((4, 8, 8), dtype=np.complex64).view(np.dtype(">c8")), "zstd"))
    ok(isinstance(r, list) and r[0] == "TypeError" and "<c8" in r[1], f"BEWRITE big-endian complex CuPy data refused ({r})")
    # (a big-endian CuPy view as out: refused with ValueError, out untouched, in a fresh process and after a GPU write in
    # it, after which CuPy's __cuda_array_interface__ can give such a view this machine's order (seen with CuPy 14.2), so
    # that the library's own check of the type let the read write this machine's bytes into it, its values swapped)
    import json
    import subprocess
    pu = os.path.join(tmp, "gpu_streams_u16.tif")
    cpptiff.write_tiff(pu, data.astype(np.uint16), "zstd")
    code_be = r"""
import json, sys
import numpy as np, cupy, cpptiff
path, pw = sys.argv[1], sys.argv[2]
want = cpptiff.read_tiff(path)
def be_out():
    return cupy.full(want.shape, 3, dtype=np.uint16).view(np.dtype('>u2'))
def attempt(call):
    out = be_out()
    try:
        call(out)
        r = 'no error'
    except ValueError as e:
        r = 'ValueError: ' + str(e)[:200]
    except Exception as e:
        r = type(e).__name__ + ': ' + str(e)[:200]
    cupy.cuda.Device().synchronize()
    return [r, bool((out.view(np.uint16) == 3).all())]
res = {'fresh': attempt(lambda o: cpptiff.read_tiff(path, out=o))}
cpptiff.write_tiff(pw, cupy.zeros(want.shape, dtype=np.uint16), 'zstd')
res['typestr_after_write'] = be_out().__cuda_array_interface__['typestr']
res['after_write'] = attempt(lambda o: cpptiff.read_tiff(path, out=o))
res['batch_after_write'] = attempt(lambda o: cpptiff.read_tiff_batch([(path, None, o)]))
print('RESULT', json.dumps(res))
"""
    try:
        child = subprocess.run([sys.executable, "-c", code_be, pu, os.path.join(tmp, "gpu_streams_be_w.tif")],
                               capture_output=True, text=True, timeout=600)
        line = [l for l in child.stdout.splitlines() if l.startswith("RESULT ")]
        be = json.loads(line[0][7:]) if line else {}
        good_be = bool(line) and all(be.get(k, [''])[0].startswith("ValueError") and "byte order" in be[k][0] and be[k][1]
                                     for k in ("fresh", "after_write", "batch_after_write"))
        ok(good_be, f"BEOUT a big-endian CuPy view as out refused, out untouched, fresh and after a GPU write "
                    f"({be or child.stderr[-600:]})")
        print(f"  (a big-endian CuPy view's __cuda_array_interface__ typestr after a GPU write: {be.get('typestr_after_write')})")
    except subprocess.TimeoutExpired:
        ok(False, "BEOUT a big-endian CuPy view as out (no answer in 600 s)")
    # (outs on two GPUs, of different streams: the library's error, not a failed wait)
    if cupy.cuda.runtime.getDeviceCount() >= 2 and torch is not None:
        t1 = torch.zeros(shape, dtype=torch.int16, device="cuda:0")
        with cupy.cuda.Device(1):
            c1 = cupy.zeros(shape, dtype=np.int16)
            s1 = cupy.cuda.Stream(non_blocking=True)
        with cupy.cuda.Device(1), s1, torch.cuda.stream(torch.cuda.Stream(device="cuda:0")):
            r = attempt(lambda: cpptiff.read_tiff_batch([(path, None, t1), (path, None, c1)]))
        ok(isinstance(r, list) and "on more than one GPU" in r[-1], f"a batch given no stream of outs on two GPUs ({r})")
        # (a write of strided CuPy data on GPU 1 while GPU 0 is current: copied on GPU 1, on its current stream)
        with cupy.cuda.Device(1):
            d1 = cupy.asarray(np.repeat(want, 2, axis=2))[:, :, ::2]
            cupy.cuda.Device(1).synchronize()
        with cupy.cuda.Device(0):
            r = attempt(lambda: cpptiff.write_tiff(pw, d1, "zstd"))
        ok(r == "ok" and bool(np.array_equal(cpptiff.read_tiff(pw), want)),
           f"a write of strided CuPy data on GPU 1 with GPU 0 current ({r})")
        print("  (two GPUs: the batch of outs on both checked)")
    else:
        print("  (fewer than 2 GPUs, or no PyTorch: the batch of outs on two GPUs skipped)")

    # (with neither CuPy nor PyTorch: memory of the driver's own known only by its __cuda_array_interface__; one out reads
    # right, a batch of outs naming two streams raises GpuError saying that waiting for them needs one)
    import subprocess
    code0 = r"""
import ctypes, sys
sys.modules['cupy'] = None
sys.modules['torch'] = None
import numpy as np, cpptiff
path = sys.argv[1]
want = cpptiff.read_tiff(path)
cu = ctypes.CDLL('libcuda.so.1')
def must(r, what):
    if r != 0:
        raise SystemExit(f'{what}: CUDA error {r}')
must(cu.cuInit(0), 'cuInit')
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
must(cu.cuDeviceGet(ctypes.byref(dev), 0), 'cuDeviceGet')
must(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), 'cuDevicePrimaryCtxRetain')
must(cu.cuCtxSetCurrent(ctx), 'cuCtxSetCurrent')
ptrs, streams = [ctypes.c_uint64() for _ in range(2)], [ctypes.c_void_p() for _ in range(2)]
for p, s in zip(ptrs, streams):
    must(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(want.nbytes)), 'cuMemAlloc')
    must(cu.cuStreamCreate(ctypes.byref(s), 1), 'cuStreamCreate')
class CAI:
    def __init__(self, ptr, st):
        self.__cuda_array_interface__ = dict(shape=want.shape, typestr='<i2', data=(ptr.value, False), version=3, strides=None, stream=st.value)
cpptiff.read_tiff(path, out=CAI(ptrs[0], streams[0]))
back = np.empty_like(want)
must(cu.cuMemcpyDtoH_v2(back.ctypes.data_as(ctypes.c_void_p), ptrs[0], ctypes.c_size_t(want.nbytes)), 'cuMemcpyDtoH')
try:
    cpptiff.read_tiff_batch([(path, None, CAI(ptrs[0], streams[0])), (path, None, CAI(ptrs[1], streams[1]))])
    r = 'no error'
except cpptiff.GpuError as e:
    r = 'GpuError ' + str(e.work_may_still_run) + ' ' + str('needs CuPy or PyTorch' in str(e))
except Exception as e:
    r = type(e).__name__ + ' ' + str(e)[:200]
print('RESULT', bool(np.array_equal(back, want)), r)
"""
    try:
        child = subprocess.run([sys.executable, "-c", code0, path], capture_output=True, text=True, timeout=600)
        line = [l for l in child.stdout.splitlines() if l.startswith("RESULT")]
        ok(line == ["RESULT True GpuError False True"], f"without CuPy and PyTorch, one out read right and a batch of outs on "
                                                         f"two streams refused ({line or child.stderr[-600:]})")
    except subprocess.TimeoutExpired:
        ok(False, "without CuPy and PyTorch (no answer in 600 s)")
    # (without CuPy, the waits go through PyTorch's streams: a tensor on PyTorch's current stream and one known by a
    # __cuda_array_interface__ naming another PyTorch stream, filled late there; and memory naming 1, the legacy default
    # stream, PyTorch's default stream, filled late there)
    if torch is not None:
        import subprocess
        code = r"""
import sys
sys.modules['cupy'] = None
import numpy as np, torch, cpptiff
path, cycles = sys.argv[1], int(sys.argv[2])
want = cpptiff.read_tiff(path)
class CAI:
    def __init__(self, t, st):
        self.t = t
        self.__cuda_array_interface__ = dict(t.__cuda_array_interface__, version=3, stream=st)
warm = torch.empty(want.shape, dtype=torch.int16, device='cuda')
cpptiff.read_tiff(path, out=warm)
torch.cuda.synchronize()
torch.cuda.Stream()
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
t1, t2 = (torch.empty(want.shape, dtype=torch.int16, device='cuda') for _ in range(2))
# (the second out's stream spins twice as long as the first's, the batch's own)
with torch.cuda.stream(s1):
    torch.cuda._sleep(cycles)
    t1.fill_(7)
with torch.cuda.stream(s2):
    torch.cuda._sleep(2 * cycles)
    t2.fill_(7)
with torch.cuda.stream(s1):
    cpptiff.read_tiff_batch([(path, None, t1), (path, None, CAI(t2, s2.cuda_stream))])
torch.cuda.synchronize()
r1, r2 = bool(np.array_equal(t1.cpu().numpy(), want)), bool(np.array_equal(t2.cpu().numpy(), want))
t3 = torch.empty(want.shape, dtype=torch.int16, device='cuda')
torch.cuda.synchronize()
torch.cuda._sleep(2 * cycles)
t2.fill_(7)
with torch.cuda.stream(s1):
    cpptiff.read_tiff_batch([(path, None, t3), (path, None, CAI(t2, 1))])
torch.cuda.synchronize()
print('RESULT', r1, r2, bool(np.array_equal(t2.cpu().numpy(), want)), bool(np.array_equal(t3.cpu().numpy(), want)))
"""
        try:
            child = subprocess.run([sys.executable, "-c", code, path, str(cycles)], capture_output=True, text=True, timeout=600)
            line = [l for l in child.stdout.splitlines() if l.startswith("RESULT")]
            ok(line == ["RESULT True True True True"], f"RACE batch nocupy: a batch given no stream of PyTorch outs on two "
                                                      f"streams, without CuPy ({line or child.stderr[-600:]})")
        except subprocess.TimeoutExpired:
            ok(False, "RACE batch nocupy: a batch given no stream of PyTorch outs on two streams, without CuPy (no answer in 600 s)")
    return good


def test_gpu_memory(tmp, have_torch):
    """GPU reads and writes with too little free GPU memory, in a process of its own that fills the GPU with raw CUDA
    allocations (CuPy's runtime, no pool), on a 256 MiB stack in zstd: reads with 0.99 to 0.05 of what one takes at ease,
    and with 4 MiB, give the same values, in smaller parts, or (below half of it) raise cpptiff.GpuError
    (work_may_still_run False) that says what they need, what is free and what gives memory back, keeping no GPU memory,
    and the read after is right; a read frees the library's own kept buffers (a write's) rather than fail; two reads at
    once with room for little more than one both work, and four with room for little more than one read's smallest
    parts take turns and all work; memory that CuPy's pool (and PyTorch's cache) holds is named in the error, and the
    read works once it is emptied; a write with 0.6 of what it takes works, and with 4 MiB too (its zstd strips
    compressed on the host when nvCOMP compresses them at ease), keeping no GPU memory, while with CPPTIFF_GPU_STRICT=1
    it fails as a read does and makes no file; read_tiff(gpu=True) with next to nothing free raises GpuError from CuPy's
    own allocation; at the end gpu_release_buffers() gives back everything. Skipped, with a note, with less than 6 GiB of
    the GPU free."""
    import json
    import subprocess
    code = r"""
import json, os, sys, threading
import numpy as np, cupy, cpptiff
tmp, have_torch = sys.argv[1], sys.argv[2] == '1'
MiB = 1 << 20
SHAPE = (128, 1024, 1024)
res = {}

def free():
    cupy.cuda.Device().synchronize()
    return cupy.cuda.runtime.memGetInfo()[0]

if free() < 6 * 1024 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free'}))
    sys.exit(0)

def fill_to(target):
    # raw allocations that leave about target bytes of the device free (blocks from 1 GiB down to 1 MiB)
    blocks, step = [], 1 << 30
    while step >= MiB:
        if free() < target + step:
            step //= 2
            continue
        try:
            blocks.append(cupy.cuda.runtime.malloc(step))
        except cupy.cuda.runtime.CUDARuntimeError:
            step //= 2
    return blocks

def unfill(blocks):
    for p in blocks:
        cupy.cuda.runtime.free(p)
    blocks.clear()

def reset():
    cpptiff.gpu_release_buffers()
    cupy.get_default_memory_pool().free_all_blocks()
    if have_torch:
        import torch
        torch.cuda.empty_cache()

def sized(e, what):
    # the error of a call the GPU lacks the memory for: sizes, what gives memory back, nothing left running
    m = str(e)
    return (f'Not enough GPU memory for this {what} (' in m and (what != 'read' or m.startswith(f'GPU: Not enough GPU memory for this read ('))
            and (' MiB more needed, ' in m or ' MiB needed; the driver reported ' in m) and ' MiB free' in m and 'torch.cuda.empty_cache()' in m and 'free_all_blocks()' in m
            and 'cuMemAlloc' not in m and e.work_may_still_run is False)

x = np.arange(SHAPE[0], dtype=np.uint32)[:, None, None] * 3 + np.arange(SHAPE[1], dtype=np.uint32)[None, :, None] * 5 + \
    np.arange(SHAPE[2], dtype=np.uint32)[None, None, :] * 7
ref = (x % 3000).astype(np.uint16) + np.random.default_rng(1).integers(0, 16, SHAPE, dtype=np.uint8)
src = os.path.join(tmp, 'gpu_mem_src.tif')
cpptiff.write_tiff(src, ref, 'zstd')
out = cupy.empty(SHAPE, dtype=np.uint16)
data = cupy.asarray(ref)
# (the context, the kernels and nvCOMP loaded, CuPy's own kernels too, before memory is counted)
small = cupy.empty((4, 1024, 1024), dtype=np.uint16)
cpptiff.read_tiff(src, [0, 4], out=small)
cpptiff.write_tiff(os.path.join(tmp, 'gpu_mem_w0.tif'), small, 'zstd')
out.fill(0xabab)
cupy.asnumpy(small)
reset()
f_start = free()
nvcomp = cpptiff.gpu_nvcomp_version()[0] is not None

def read_ok():
    out.fill(0xabab)
    cpptiff.read_tiff(src, out=out)
    return bool(np.array_equal(cupy.asnumpy(out), ref))

def write_ok(tag, check=True):
    p = os.path.join(tmp, f'gpu_mem_{tag}.tif')
    if os.path.exists(p):
        os.remove(p)
    try:
        cpptiff.write_tiff(p, data, 'zstd')
        return bool(np.array_equal(cpptiff.read_tiff(p), ref))
    finally:
        if os.path.exists(p):
            os.remove(p)

# what a read and a write take at ease (their kept buffers, from none)
f = free()
good = read_ok()
need_r = f - free()
reset()
f = free()
good = write_ok('ease') and good
need_w = f - free()
reset()
# (a zstd write compressed on the CPU, without nvCOMP, keeps only its tables: a few MiB)
res['at ease'] = [good and need_r > 16 * MiB and (need_w > 16 * MiB or not nvcomp), f'read {need_r >> 20} MiB, write {need_w >> 20} MiB']

# reads at levels of free memory: right values, or (below half of it) the sized error and no memory kept
bad = []
for frac in (0.99, 0.75, 0.5, 0.3, 0.15, 0.05, 0):
    blocks = fill_to(int(need_r * frac) if frac else 4 * MiB)
    f = free()
    try:
        if not read_ok():
            bad.append(f'{frac}: wrong values')
    except cpptiff.GpuError as e:
        if frac >= 0.5 or not sized(e, 'read'):
            bad.append(f'{frac}: {str(e)[:200]}')
        if f - free() > 2 * MiB:
            bad.append(f'{frac}: {(f - free()) >> 20} MiB kept after the failure')
    unfill(blocks)
    if not read_ok():
        bad.append(f'{frac}: the next read is wrong')
    reset()
res['reads short of memory'] = [not bad, str(bad)]

# a read with a write's buffers kept and 32 MiB free besides: the library frees them
f = free()
good = write_ok('kept')
kept = f - free()
blocks = fill_to(32 * MiB)
why = ''
try:
    good = read_ok() and good
    why = '' if good else 'wrong values'
except cpptiff.GpuError as e:
    good, why = False, str(e)[:200]
unfill(blocks)
reset()
res['kept buffers freed'] = [good or kept < need_r * 0.3, why if kept >= need_r * 0.3 else f'left out: the write kept {kept >> 20} MiB']

# reads at once: two with room for little more than one at ease, and four with room for little more than one's
# smallest parts (the least free memory one read works with, found by halving, and 1.3 times that: they take turns)
def at_once(outs, level):
    blocks = fill_to(level)
    got = [None] * len(outs)
    bar = threading.Barrier(len(outs))

    def one(i, o):
        bar.wait()
        try:
            o.fill(0xabab)
            cpptiff.read_tiff(src, out=o)
            got[i] = 'ok' if np.array_equal(cupy.asnumpy(o), ref) else 'wrong values'
        except Exception as e:
            got[i] = str(e)[:200]

    ths = [threading.Thread(target=one, args=(i, o), daemon=True) for i, o in enumerate(outs)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(180)
    if any(t.is_alive() for t in ths):
        res['reads at once'] = [False, f'hung with {level >> 20} MiB free: {got}']
        print(json.dumps(res))
        os._exit(0)
    unfill(blocks)
    reset()
    return got

more = [cupy.empty_like(out) for _ in range(3)]
two = at_once([out, more[0]], int(need_r * 1.15))
lo, hi = 2 * MiB, need_r
while hi - lo > 8 * MiB:
    mid = (lo + hi) // 2 // (2 * MiB) * 2 * MiB
    blocks = fill_to(mid)
    try:
        fits = read_ok()
    except cpptiff.GpuError:
        fits = False
    unfill(blocks)
    reset()
    lo, hi = (lo, mid) if fits else (mid, hi)
four = at_once([out] + more, max(int(hi * 1.3), 8 * MiB))
res['reads at once'] = [two == ['ok'] * 2 and four == ['ok'] * 4, f'two: {two}; least {hi >> 20} MiB; four with {int(hi * 1.3) >> 20} MiB free: {four}']
del more
reset()

# memory in CuPy's pool (and PyTorch's cache): the error says what empties it, and the read works after that (as
# little left free as the search above found too little for a read)
def cache(make, empty, name):
    big = make(int((free() - lo) // (2 * MiB) * 2 * MiB))
    del big
    try:
        # (without nvCOMP the read's smallest part may fit)
        good, why = read_ok() and not nvcomp, f'it worked with {lo >> 20} MiB free'
    except cpptiff.GpuError as e:
        good, why = sized(e, 'read'), str(e)[:300]
    empty()
    good = read_ok() and good
    reset()
    return good, f'{name}: {why}'

goods, whys = [], []
g, w = cache(lambda n: cupy.empty(n, dtype=np.uint8), lambda: cupy.get_default_memory_pool().free_all_blocks(), 'CuPy')
goods.append(g); whys.append(w)
if have_torch:
    import torch
    g, w = cache(lambda n: torch.empty(n, dtype=torch.uint8, device='cuda'), torch.cuda.empty_cache, 'PyTorch')
    goods.append(g); whys.append(w)
res["the caller's cache"] = [all(goods), '; '.join(whys)]

# writes: with 0.6 of what one takes at ease, and with 4 MiB (on the host when nvCOMP compresses at ease), they work,
# keeping no more than 8 MiB; with CPPTIFF_GPU_STRICT=1 and 4 MiB a write that nvCOMP compresses fails with its sizes
bad = []
for frac in (0.6, 0):
    blocks = fill_to(int(need_w * frac) if frac else 4 * MiB)
    f = free()
    try:
        if not write_ok('short'):
            bad.append(f'{frac}: wrong values')
        elif not frac and f - free() > 8 * MiB:
            bad.append(f'{frac}: {(f - free()) >> 20} MiB kept')
    except cpptiff.GpuError as e:
        bad.append(f'{frac}: {str(e)[:200]}')
    unfill(blocks)
    reset()
if nvcomp:
    blocks = fill_to(4 * MiB)
    f = free()
    p = os.path.join(tmp, 'gpu_mem_strict.tif')
    os.environ['CPPTIFF_GPU_STRICT'] = '1'
    try:
        cpptiff.write_tiff(p, data, 'zstd')
        bad.append('strict: it worked')
    except cpptiff.GpuError as e:
        if not sized(e, 'write') or 'CPPTIFF_GPU_STRICT is set' not in str(e):
            bad.append(f'strict: {str(e)[:300]}')
        if f - free() > 2 * MiB:
            bad.append(f'strict: {(f - free()) >> 20} MiB kept after the failure')
    finally:
        del os.environ['CPPTIFF_GPU_STRICT']
    if os.path.exists(p):
        bad.append('strict: the file was made')
        os.remove(p)
    unfill(blocks)
    reset()
if not write_ok('after'):
    bad.append('the write after is wrong')
res['writes short of memory'] = [not bad, str(bad)]

# read_tiff(gpu=True) with next to nothing free: CuPy's own allocation fails first, as GpuError
blocks = fill_to(0)
if blocks:
    cupy.cuda.runtime.free(blocks.pop())
try:
    a = cpptiff.read_tiff(src, gpu=True)
    good, why = bool(np.array_equal(cupy.asnumpy(a), ref)), 'it worked'
    del a
except cpptiff.GpuError as e:
    good, why = e.work_may_still_run is False, str(e)[:200]
except Exception as e:
    good, why = False, f'{type(e).__name__}: {str(e)[:200]}'
unfill(blocks)
reset()
res['gpu=True'] = [good, why]

reset()
f_end = free()
res['all given back'] = [abs(f_start - f_end) <= 2 * MiB, f'{(f_start - f_end) >> 20} MiB less free than at the start']
print(json.dumps(res))
"""
    label = "GPU reads and writes short of GPU memory"
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_PART_MAX_MB', 'CPPTIFF_GPU_WRITE_PART_MB',
                                                             'PYTORCH_CUDA_ALLOC_CONF')}
    try:
        child = subprocess.run([sys.executable, "-c", code, tmp, "1" if have_torch else "0"], env=env, capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired as e:
        check(False, f"{label}: the child gave no answer in 900 s: {str(e.stderr or '')[-800:]}")
        print(f"{label}  FAIL")
        return
    except (ValueError, IndexError):
        check(False, f"{label}: the child failed ({child.returncode}): {child.stderr[-800:]}")
        print(f"{label}  FAIL")
        return
    if 'skip' in r:
        print(f"{label}  skipped (needs 6 GiB of GPU memory free: {r['skip']})")
        return
    before = len(_failures)
    for name in ('at ease', 'reads short of memory', 'kept buffers freed', 'reads at once', "the caller's cache", 'writes short of memory',
                 'gpu=True', 'all given back'):
        v = r.get(name)
        if not check(bool(v and v[0]), f"{label}: {name}: {v if v else 'not run'}"):
            print(f"  {name}: {v if v else 'not run'}")
    notes = '; '.join(f'{k}: {v[1]}' for k, v in r.items() if k in ('at ease', 'reads at once') or 'left out' in str(v[1]))
    print(f"{label} ({notes})  {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_driver_once():
    """Without the NVIDIA driver (ctypes asked for a name that does not exist in place of libcuda.so.1, as on a machine
    with none, and CuPy not importable): the device of memory known only by its __cuda_array_interface__, asked 200
    times with the collector off, is a GpuError each time and leaves nothing for the collector (each ctypes.CDLL that
    fails leaves a class it made in a reference cycle: the driver is tried once a process, here by a first call before
    the count). No GPU, driver or CuPy is needed."""
    import ctypes
    import gc
    wr = cpptiffwrappers

    class Cai:
        __cuda_array_interface__ = {'shape': (2, 3, 4), 'typestr': '<u2', 'data': (1 << 40, False), 'version': 3, 'strides': None}

    cdll0 = ctypes.CDLL.__init__

    def no_driver(self, name, *a, **k):
        cdll0(self, 'libcuda_not_here.so.1' if name == 'libcuda.so.1' else name, *a, **k)

    def one():
        try:
            wr._device_of(Cai())
            return 'no error'
        except cpptiff.GpuError as e:
            return 'GpuError' if not e.work_may_still_run and "libcuda.so.1, could not be loaded" in str(e) else f'GpuError: {e}'
        except Exception as e:
            return f'{type(e).__name__}: {e}'[:120]
    cached = getattr(wr, '_gpu_cuda', None)
    saved = list(cached) if cached is not None else None
    had_cupy = 'cupy' in sys.modules
    was_cupy = sys.modules.get('cupy')
    if cached is not None:
        cached.clear()
    sys.modules['cupy'] = None
    ctypes.CDLL.__init__ = no_driver
    got, unreachable = [], None
    try:
        gc.collect()
        got.append(one())
        gc.collect()
        gc.disable()
        got += [one() for _ in range(199)]
        unreachable = gc.collect()
    finally:
        gc.enable()
        ctypes.CDLL.__init__ = cdll0
        if had_cupy:
            sys.modules['cupy'] = was_cupy
        else:
            del sys.modules['cupy']
        if cached is not None:
            cached[:] = saved
    kinds = sorted(set(got))
    check(len(got) == 200 and kinds == ['GpuError'] and unreachable == 0,
          f"no driver: the device of interface-only memory 200 times: {kinds[:3]}, {unreachable} objects for the collector")


def main():
    rng = np.random.default_rng(1234567)
    tmp = tempfile.mkdtemp()

    # 1. Every dtype x compression, 3D and 2D, striped and tiled.
    for dt in DTYPES:
        name = np.dtype(dt).name
        for comp in COMPRESSIONS:
            for tile in (0, 16):
                for shape in ((3, 24, 40), (24, 40)):
                    data = make(shape, dt, rng)
                    tag = f"{name}/{comp}/tile{tile}/{len(shape)}D"
                    path = os.path.join(tmp, f"rt_{name}_{comp}_{tile}_{len(shape)}.tif")
                    cpptiff.write_tiff(path, data, comp, tile)

                    back = cpptiff.read_tiff(path)
                    check(back.dtype == data.dtype, f"{tag}: dtype {back.dtype}")
                    check(back.shape == data.shape, f"{tag}: shape {back.shape}")
                    check(np.array_equal(back, data), f"{tag}: data mismatch")

                    # A garbage z (the 2D shape[2] bug) blew the file up ~250 MB.
                    raw = int(np.prod(shape)) * data.dtype.itemsize
                    check(os.path.getsize(path) < raw * 10 + 100_000,
                          f"{tag}: file size {os.path.getsize(path)} vs raw {raw}")

                    tw = tile_width(path)
                    if tw is not None or tile:
                        check(tw == (tile or None), f"{tag}: TileWidth={tw}")
                    os.remove(path)

    # 2. z-range reads, striped and tiled. read_tiff squeezes a single slice.
    vol = (np.arange(6 * 40 * 50, dtype=np.uint16) % 4000).reshape(6, 40, 50)
    for tile in (0, 16):
        path = os.path.join(tmp, f"zr_{tile}.tif")
        cpptiff.write_tiff(path, vol, "lzw", tile)
        check(np.array_equal(cpptiff.read_tiff(path), vol), f"zrange tile{tile}: full")
        for a, b in ((0, 2), (2, 5), (4, 6), (3, 4)):
            want = vol[a:b]
            want = want[0] if want.shape[0] == 1 else want
            check(np.array_equal(cpptiff.read_tiff(path, [a, b]), want),
                  f"zrange tile{tile}: [{a},{b})")
        check(cpptiff.get_image_shape(path) == (6, 40, 50), f"zrange tile{tile}: shape")
        os.remove(path)

    # 3. A ragged tiled volume, so the padded edge tiles are exercised.
    ragged = (np.arange(2 * 70 * 90, dtype=np.uint16) % 4000).reshape(2, 70, 90)
    for tile in (16, 64):
        path = os.path.join(tmp, f"ragged_{tile}.tif")
        cpptiff.write_tiff(path, ragged, "zstd", tile)
        check(tile_width(path) == tile, f"ragged tile{tile}: not tiled")
        check(np.array_equal(cpptiff.read_tiff(path), ragged), f"ragged tile{tile}: data")
        os.remove(path)

    # 4. ImageJ-format files (single IFD + contiguous slices). Covers the ImageJ
    #    fast path: RGB scaling by samples, z-range start offset, and byte-order
    #    dependent swapping (ImageJ writes big-endian, other programs little-endian).
    yy, xx = np.meshgrid(np.arange(24), np.arange(40), indexing="ij")
    ij_rgb = np.zeros((5, 24, 40, 3), np.uint8)
    for k in range(5):
        ij_rgb[k, ..., 0] = (xx * 3 + k * 7) % 250
        ij_rgb[k, ..., 1] = (yy * 5 + k * 11) % 250
        ij_rgb[k, ..., 2] = (xx + yy * 2 + k * 13) % 250
    ij_g16 = (np.arange(4 * 24 * 40, dtype=np.uint16) % 6000).reshape(4, 24, 40)
    cases = [("ij_rgb", ij_rgb, "<"), ("ij_g16_le", ij_g16, "<"), ("ij_g16_be", ij_g16, ">")]
    for name, arr, bo in cases:
        path = os.path.join(tmp, name + ".tif")
        write_imagej_tiff(path, arr, bo)
        back = cpptiff.read_tiff(path)
        check(back.dtype == arr.dtype and back.shape == arr.shape
              and np.array_equal(back, arr), f"imagej {name}: full read")
        sub = cpptiff.read_tiff(path, [1, 3])
        check(np.array_equal(sub, arr[1:3]), f"imagej {name}: z-range [1,3)")
        os.remove(path)

    # 5. RGB and RGBA writes: (z, y, x, c) stacks, and single (y, x, c) images
    #    with rgb=True. They read back as written, with the tags RGB, chunky,
    #    and unassociated alpha for RGBA.
    for dt in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        name = np.dtype(dt).name
        for spp in (3, 4):
            for comp in COMPRESSIONS:
                for tile in (0, 16):
                    for shape in ((3, 24, 40, spp), (24, 40, spp)):
                        data = make(shape, dt, rng)
                        tag = f"rgb {name}/spp{spp}/{comp}/tile{tile}/{len(shape)}D"
                        path = os.path.join(tmp, f"rgb_{name}_{spp}_{comp}_{tile}_{len(shape)}.tif")
                        if len(shape) == 4:
                            cpptiff.write_tiff(path, data, comp, tile)        # 4D is color by default
                        else:
                            cpptiff.write_tiff(path, data, comp, tile, rgb=True)
                        back = cpptiff.read_tiff(path)
                        check(back.dtype == data.dtype and back.shape == data.shape
                              and np.array_equal(back, data), f"{tag}: read back {back.dtype} {back.shape}")
                        z = shape[0] if len(shape) == 4 else 1
                        check(cpptiff.get_image_shape(path) == (z, 24, 40, spp), f"{tag}: shape")
                        check(first_tag(path, 262) == 2 and first_tag(path, 277) == spp
                              and first_tag(path, 284) == 1
                              and first_tag(path, 338) == (2 if spp == 4 else None), f"{tag}: tags")
                        os.remove(path)
    # A Fortran-order color stack is written by its values, not its memory order.
    rgb = make((2, 24, 40, 3), np.uint16, rng)
    path = os.path.join(tmp, "rgb_f_order.tif")
    cpptiff.write_tiff(path, np.asfortranarray(rgb))
    check(np.array_equal(cpptiff.read_tiff(path), rgb), "rgb: Fortran-order input")
    os.remove(path)
    # 3D data stays a grayscale stack unless rgb=True, even with 3 columns.
    gray = make((4, 8, 3), np.uint16, rng)
    path = os.path.join(tmp, "gray_x3.tif")
    cpptiff.write_tiff(path, gray)
    check(cpptiff.read_tiff(path).shape == (4, 8, 3) and first_tag(path, 277) == 1, "gray stack with x == 3")
    os.remove(path)
    # Color data that is not RGB or RGBA is refused, and nothing is written.
    path = os.path.join(tmp, "bad_rgb.tif")
    bad = (("4D with 2 samples", np.zeros((2, 8, 8, 2), np.uint8), None),
           ("(y, x, 5) with rgb=True", np.zeros((8, 8, 5), np.uint8), True),
           ("2D with rgb=True", np.zeros((8, 8), np.uint8), True),
           ("4D with rgb=False", np.zeros((2, 8, 8, 3), np.uint8), False))
    for label, arr, as_rgb in bad:
        try:
            cpptiff.write_tiff(path, arr, rgb=as_rgb)
            check(False, f"{label}: did not raise")
        except Exception:
            pass
        check(not os.path.exists(path), f"{label}: left a file")

    # 6. Planar color (PLANARCONFIG=2): each color stored as its own image. It
    #    reads channel-last like chunky color, uncompressed and deflate, little-
    #    and big-endian, 2D and 3D, whole or a z-range.
    planar = (("u8-none", make((3, 24, 40, 3), np.uint8, rng), 5, 1, "<"),
              ("u16-deflate-rgba", make((4, 24, 40, 4), np.uint16, rng), 7, 8, "<"),
              ("u16-none-be", make((3, 24, 40, 3), np.uint16, rng), 3, 1, ">"),
              ("f32-deflate-2d", make((1, 24, 40, 3), np.float32, rng), 24, 8, "<"))
    for name, arr, rps, comp, bo in planar:
        path = os.path.join(tmp, f"planar_{name}.tif")
        write_planar_tiff(path, arr, rps, comp, bo)
        z = arr.shape[0]
        want = arr[0] if z == 1 else arr
        back = cpptiff.read_tiff(path)
        check(back.dtype == arr.dtype and back.shape == want.shape
              and np.array_equal(back, want), f"planar {name}: full read {back.shape}")
        check(cpptiff.get_image_shape(path) == arr.shape, f"planar {name}: shape")
        if z > 2:
            check(np.array_equal(cpptiff.read_tiff(path, [1, 3]), arr[1:3]), f"planar {name}: z-range [1,3)")
            check(np.array_equal(cpptiff.read_tiff(path, 2), arr[2]), f"planar {name}: slice 2")
        os.remove(path)

    # 7. Unreadable and damaged files raise instead of crashing the interpreter.
    missing = os.path.join(tmp, "missing.tif")
    not_tiff = os.path.join(tmp, "not_a_tiff.tif")
    with open(not_tiff, "wb") as fh:
        fh.write(b"this is not a tiff file\n" * 100)
    for label, path in (("missing file", missing), ("non-TIFF file", not_tiff)):
        for fn_name, fn in (("read_tiff", lambda p=path: cpptiff.read_tiff(p)),
                            ("get_image_shape", lambda p=path: cpptiff.get_image_shape(p))):
            try:
                fn()
                check(False, f"{label}: {fn_name} did not raise")
            except Exception:
                pass
    os.remove(not_tiff)

    # Damage one LZW strip of page 2. Reading it must raise, through the 3D and
    # single-slice paths, while the undamaged pages still read correctly.
    vol = rng.integers(0, 65536, (4, 48, 64), dtype=np.uint16)
    path = os.path.join(tmp, "corrupt.tif")
    cpptiff.write_tiff(path, vol, "lzw")
    off, cnt = strip_location(path, page=2, strip=0)
    with open(path, "r+b") as fh:
        fh.seek(off + cnt // 4)
        fh.write(b"\xff" * min(256, cnt // 2))
    for label, zr in (("full read", None), ("damaged slice", [2, 3])):
        try:
            cpptiff.read_tiff(path, zr)
            check(False, f"corrupt strip: {label} did not raise")
        except RuntimeError:
            pass
    check(np.array_equal(cpptiff.read_tiff(path, [0, 2]), vol[0:2]), "corrupt strip: undamaged pages")
    os.remove(path)

    # An ImageJ stack cut short, as an interrupted copy leaves it. Reading past
    # the end must raise, while the complete slices still read.
    path = os.path.join(tmp, "ij_truncated.tif")
    write_imagej_tiff(path, ij_g16)
    with open(path, "r+b") as fh:
        fh.truncate(os.path.getsize(path) - ij_g16[0].nbytes // 2)
    for label, zr in (("full read", None), ("last slice", [3, 4])):
        try:
            cpptiff.read_tiff(path, zr)
            check(False, f"truncated imagej: {label} did not raise")
        except RuntimeError:
            pass
    check(np.array_equal(cpptiff.read_tiff(path, [0, 3]), ij_g16[0:3]), "truncated imagej: complete slices")
    os.remove(path)

    # ImageJ stacks whose data cannot be in the file (see check_imagej_crafted)
    check_imagej_crafted(tmp)

    # Writes that cannot succeed raise instead of returning normally (the path
    # runs through a regular file, so its folder can never be created).
    blocker = os.path.join(tmp, "not_a_folder.txt")
    with open(blocker, "w") as fh:
        fh.write("x")
    try:
        cpptiff.write_tiff(os.path.join(blocker, "sub", "out.tif"), vol)
        check(False, "write below a regular file did not raise")
    except RuntimeError:
        pass
    os.remove(blocker)

    # 8. num_threads, reads into out=, read_tiff_batch, and reads and writes from
    #    several Python threads at once (the GIL is released while they run).
    vol = make((5, 24, 40), np.uint16, rng)
    rgbv = make((3, 24, 40, 3), np.uint8, rng)
    paths = []
    for k, (arr, comp) in enumerate(((vol, "lzw"), (vol, "none"), (rgbv, "zstd"), (vol[0], "lzw"))):
        path = os.path.join(tmp, f"par{k}.tif")
        cpptiff.write_tiff(path, arr, comp)
        paths.append((path, arr))
    for path, arr in paths:
        name = os.path.basename(path)
        for nt in (1, 2, 3):
            check(np.array_equal(cpptiff.read_tiff(path, num_threads=nt), arr), f"num_threads={nt}: {name}")
        out = np.empty_like(arr)
        back = cpptiff.read_tiff(path, out=out)
        check(back is out and np.array_equal(out, arr), f"out=: {name}")
    p0 = paths[0][0]
    o1 = np.empty((24, 40), np.uint16)
    cpptiff.read_tiff(p0, 2, out=o1)
    check(np.array_equal(o1, vol[2]), "out=: one slice, (y, x)")
    o2 = np.empty((1, 24, 40), np.uint16)
    cpptiff.read_tiff(p0, [2, 3], out=o2)
    check(np.array_equal(o2[0], vol[2]), "out=: one slice, (1, y, x)")
    o3 = np.empty((2, 24, 40), np.uint16)
    cpptiff.read_tiff(p0, [1, 3], out=o3)
    check(np.array_equal(o3, vol[1:3]), "out=: z-range")
    readonly = np.empty((5, 24, 40), np.uint16)
    readonly.flags.writeable = False
    for label, bad in (("data type", np.empty((5, 24, 40), np.int16)),
                       ("shape", np.empty((5, 40, 24), np.uint16)),
                       ("layout", np.empty((5, 24, 40), np.uint16, order="F")),
                       ("kind of object", [0] * 10),
                       ("writeability", readonly)):
        try:
            cpptiff.read_tiff(p0, out=bad)
            check(False, f"out= with the wrong {label} did not raise")
        except Exception:
            pass
    for bad in (0, -1, 1.5, True):
        try:
            cpptiff.read_tiff(p0, num_threads=bad)
            check(False, f"num_threads={bad!r} did not raise")
        except Exception:
            pass
    reqs = [paths[0][0], (paths[1][0], [1, 4]), (paths[2][0], None),
            (paths[3][0], None, np.empty((24, 40), np.uint16))]
    got = cpptiff.read_tiff_batch(reqs * 3, num_threads=4)
    want = [vol, vol[1:4], rgbv, vol[0]] * 3
    check(len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want)), "read_tiff_batch: results")
    check(cpptiff.read_tiff_batch([]) == [], "read_tiff_batch: empty batch")
    try:
        cpptiff.read_tiff_batch([p0, os.path.join(tmp, "missing.tif")])
        check(False, "read_tiff_batch: a missing file did not raise")
    except Exception:
        pass
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda i: cpptiff.read_tiff(paths[i % 4][0], num_threads=2), range(32)))
    check(all(np.array_equal(r, paths[i % 4][1]) for i, r in enumerate(res)), "reads from several threads")

    def write_one(i):
        path = os.path.join(tmp, f"thr{i}.tif")
        cpptiff.write_tiff(path, vol, "lzw", num_threads=2)
        return path
    with ThreadPoolExecutor(4) as ex:
        written = list(ex.map(write_one, range(8)))
    with open(p0, "rb") as fh:
        ref = fh.read()
    for path in written:
        with open(path, "rb") as fh:
            check(fh.read() == ref, f"writes from several threads: {os.path.basename(path)} differs")
        os.remove(path)
    for path, _ in paths:
        os.remove(path)

    # 9. order='F', MATLAB's (y, x[, c], z) layout: reads fill it as they decode,
    #    and F-contiguous data is written as it is, to the same file as the
    #    (z, y, x) array. Then what was taken wrongly before: float16, empty and
    #    big-endian data, compression names, slice ranges past the end, ImageJ
    #    stack shapes, path-like names, and tuple, NumPy and range slice ranges.
    def fortran(a, color):
        # the array read_tiff(order='F') returns for read_tiff's (z, y, x[, c])
        return np.asfortranarray(a if a.ndim == (3 if color else 2) else np.moveaxis(a, 0, -1))

    def same_file(p, q):
        with open(p, "rb") as fp, open(q, "rb") as fq:
            return fp.read() == fq.read()

    def raises(kind, f, what):
        try:
            f()
        except kind:
            return True
        except Exception as e:
            check(False, f"{what}: raised {type(e).__name__} ({e}), not {kind.__name__}")
            return False
        check(False, f"{what}: did not raise {kind.__name__}")
        return False

    from cpptiff.cpptiff import pybind11_write_tiff
    fcases = [("gray", make((5, 24, 40), np.uint16, rng), False, "lzw", 0),
              ("gray-tiled", make((4, 40, 50), np.int32, rng), False, "zstd", 16),
              ("2d", make((24, 40), np.float32, rng), False, "none", 0),
              ("thin", make((30, 6, 9), np.uint8, rng), False, "lzw", 0),
              ("rgb", make((3, 24, 40, 3), np.uint8, rng), True, "lzw", 0),
              ("rgba-image", make((24, 40, 4), np.uint16, rng), True, "zstd", 0),
              ("f16", make((3, 24, 40), np.float16, rng), False, "lzw", 0)]
    for name, a, color, comp, tile in fcases:
        tag = f"order='F' {name}"
        f = fortran(a, color)
        pc = os.path.join(tmp, f"oc_{name}.tif")
        pf = os.path.join(tmp, f"of_{name}.tif")
        cpptiff.write_tiff(pc, a, comp, tile, rgb=color)
        cpptiff.write_tiff(pf, f, comp, tile, rgb=color, order="F")
        check(same_file(pc, pf), f"{tag}: write_tiff(order='F') wrote a different file")
        # Not F-contiguous (y, x, z) data is copied first, to the same file
        pf2 = os.path.join(tmp, f"of2_{name}.tif")
        cpptiff.write_tiff(pf2, np.ascontiguousarray(f), comp, tile, rgb=color, order="F")
        check(same_file(pc, pf2), f"{tag}: C-contiguous (y, x, z) data wrote a different file")
        back = cpptiff.read_tiff(pc, order="F")
        check(back.dtype == a.dtype and back.shape == f.shape and back.flags["F_CONTIGUOUS"]
              and np.array_equal(back, f), f"{tag}: read {back.shape} F={back.flags['F_CONTIGUOUS']}")
        stack = a.ndim == (4 if color else 3)
        want_shape = f.shape if stack else f.shape + (1,)
        check(cpptiff.get_image_shape(pc, order="F") == want_shape,
              f"{tag}: get_image_shape {cpptiff.get_image_shape(pc, order='F')}")
        out = np.empty(f.shape, a.dtype, order="F")
        check(cpptiff.read_tiff(pc, out=out, order="F") is out and np.array_equal(out, f), f"{tag}: out=")
        if stack and a.shape[0] > 2:
            check(np.array_equal(cpptiff.read_tiff(pc, [1, 3], order="F"), fortran(a[1:3], color)), f"{tag}: [1, 3)")
            one = cpptiff.read_tiff(pc, 2, order="F")
            check(one.flags["F_CONTIGUOUS"] and np.array_equal(one, np.asfortranarray(a[2])), f"{tag}: slice 2")
            for shape in (a[2].shape, a[2].shape + (1,)):
                o = np.empty(shape, a.dtype, order="F")
                cpptiff.read_tiff(pc, 2, out=o, order="F")
                check(np.array_equal(o.reshape(a[2].shape, order="F"), a[2]), f"{tag}: slice 2 into out of {shape}")
            # An out in the other layout is refused, with the order that fits it named
            raises(ValueError, lambda: cpptiff.read_tiff(pc, out=np.empty(a.shape, a.dtype), order="F"),
                   f"{tag}: a C-contiguous (z, y, x) out with order='F'")
            raises(ValueError, lambda: cpptiff.read_tiff(pc, out=np.empty(f.shape, a.dtype, order="F")),
                   f"{tag}: an F-contiguous (y, x, z) out with order='C'")
            raises(ValueError, lambda: cpptiff.read_tiff(pc, out=np.empty(f.shape, a.dtype), order="F"),
                   f"{tag}: a C-contiguous (y, x, z) out with order='F'")
        got = cpptiff.read_tiff_batch([pc, (pf, None, np.empty(f.shape, a.dtype, order="F"))], num_threads=2, order="F")
        check(all(g.flags["F_CONTIGUOUS"] and np.array_equal(g, f) for g in got), f"{tag}: read_tiff_batch")
        for path in (pc, pf, pf2):
            os.remove(path)

    # MATLAB's layout through the reader's other paths: an ImageJ stack, planar color
    path = os.path.join(tmp, "of_imagej.tif")
    write_imagej_tiff(path, ij_g16)
    check(np.array_equal(cpptiff.read_tiff(path, order="F"), fortran(ij_g16, False)), "order='F' ImageJ stack")
    check(np.array_equal(cpptiff.read_tiff(path, [1, 3], order="F"), fortran(ij_g16[1:3], False)), "order='F' ImageJ [1, 3)")
    # An ImageJ stack is one directory, but read_tiff reads its slices: the shape says so
    check(cpptiff.get_image_shape(path) == ij_g16.shape, f"ImageJ stack shape {cpptiff.get_image_shape(path)}")
    check(cpptiff.get_image_shape(path, order="F") == fortran(ij_g16, False).shape, "ImageJ stack shape, order='F'")
    os.remove(path)
    # Files with an ImageJ description that the ImageJ reader does not read (more than one directory, compressed,
    # tiled): their shape is their directories, the slices read_tiff reads, not the description's images= count
    dz = make((4, 30, 40), np.uint16, rng)
    for name, n, comp, tile in (("dirs", 3, 1, 0), ("deflate", 1, 8, 0), ("deflate dirs", 4, 8, 0), ("tiled", 1, 1, 16),
                                ("tiled dirs", 2, 1, 16)):
        path = os.path.join(tmp, "described.tif")
        write_described_tiff(path, dz[:n], "ImageJ=1.11a\nimages=7\nslices=7\n", comp, tile)
        back = cpptiff.read_tiff(path)
        back = back.reshape((n,) + back.shape[-2:])
        check(cpptiff.get_image_shape(path) == (n, 30, 40) and np.array_equal(back, dz[:n]),
              f"ImageJ description, {name}: shape {cpptiff.get_image_shape(path)}, {n} slices read: {np.array_equal(back, dz[:n])}")
        os.remove(path)
    # (planar RGB, one uncompressed directory: not a stack the ImageJ reader reads, so 1 slice)
    pz = make((1, 24, 40, 3), np.uint16, rng)
    path = os.path.join(tmp, "described_planar.tif")
    write_planar_tiff(path, pz, 7, 1, desc="ImageJ=1.11a\nimages=7\nslices=7\n")
    back = cpptiff.read_tiff(path)
    check(cpptiff.get_image_shape(path) == (1, 24, 40, 3) and np.array_equal(back.reshape(pz.shape), pz),
          f"ImageJ description, planar: shape {cpptiff.get_image_shape(path)}, read {back.shape}")
    os.remove(path)
    pl = make((4, 24, 40, 3), np.uint16, rng)
    path = os.path.join(tmp, "of_planar.tif")
    write_planar_tiff(path, pl, 7, 8)
    check(np.array_equal(cpptiff.read_tiff(path, order="F"), fortran(pl, True)), "order='F' planar color")
    os.remove(path)

    # The extension's own write entry still takes MATLAB's memory as the port
    # uses it, and refuses memory laid out otherwise (it reads it directly)
    g = fcases[0][1]
    pc, pd = os.path.join(tmp, "entry_c.tif"), os.path.join(tmp, "entry_direct.tif")
    cpptiff.write_tiff(pc, g)
    pybind11_write_tiff(pd, fortran(g, False).transpose(1, 0, 2), True, "lzw", 0, 0)
    check(same_file(pc, pd), "pybind11_write_tiff with MATLAB's memory wrote a different file")
    raises(ValueError, lambda: pybind11_write_tiff(pd, np.ascontiguousarray(g.transpose(2, 1, 0)), True, "lzw", 0, 0),
           "pybind11_write_tiff with memory in another layout")
    for path in (pc, pd):
        os.remove(path)

    # float16: written as 16-bit floats, read back as float16 (it came back uint16)
    h = np.array([[[0.5, -2.25, 65504.0], [np.inf, -0.0, 1e-4]]], np.float16)
    path = os.path.join(tmp, "f16.tif")
    for comp in COMPRESSIONS:
        cpptiff.write_tiff(path, h, comp)
        back = cpptiff.read_tiff(path)
        check(back.dtype == np.float16 and np.array_equal(back, h[0]), f"float16 {comp}: {back.dtype}")
        check(first_tag(path, 339) == 3 and first_tag(path, 258) == 16, f"float16 {comp}: tags")
    os.remove(path)

    # Empty arrays: refused, and nothing written (they were written as one slice
    # read from past the end of the data)
    path = os.path.join(tmp, "empty.tif")
    for shape, kw in (((0, 4, 5), {}), ((3, 0, 5), {}), ((3, 4, 0), {}), ((0, 5), {}),
                      ((0, 4, 5, 3), {}), ((4, 5, 0), {"order": "F"}), ((4, 0), {"order": "F"})):
        raises(ValueError, lambda: cpptiff.write_tiff(path, np.zeros(shape, np.uint16), **kw), f"empty {shape} {kw}")
        check(not os.path.exists(path), f"empty {shape} {kw}: a file was written")

    # Data in the other byte order: converted (it was written unswapped)
    for dt in (">u2", ">i4", ">f4", ">f8"):
        a = make((3, 24, 40), np.dtype(dt).newbyteorder("="), rng)
        pn, pb, pbf = (os.path.join(tmp, f"bo_{k}.tif") for k in ("native", "big", "big_f"))
        cpptiff.write_tiff(pn, a)
        cpptiff.write_tiff(pb, a.astype(dt))
        cpptiff.write_tiff(pbf, fortran(a, False).astype(dt), order="F")
        check(same_file(pn, pb) and same_file(pn, pbf), f"byte order {dt}: different files")
        check(np.array_equal(cpptiff.read_tiff(pb), a), f"byte order {dt}: values")
        for p_ in (pn, pb, pbf):
            os.remove(p_)

    # Compression names in any case (None is 'none'); others refused, no file left
    a = fcases[0][1]
    ref = {}
    for comp in ("lzw", "zstd", "none"):
        ref[comp] = os.path.join(tmp, f"cn_{comp}.tif")
        cpptiff.write_tiff(ref[comp], a, comp)
    path = os.path.join(tmp, "cn.tif")
    for given, comp in (("ZSTD", "zstd"), ("Zstd", "zstd"), ("LZW", "lzw"), ("None", "none"),
                        ("NONE", "none"), (None, "none"), ("", "none")):
        cpptiff.write_tiff(path, a, given)
        check(same_file(path, ref[comp]), f"compression {given!r}: not the {comp} file")
        os.remove(path)
    for given in ("jpeg", "deflate", "lzw ", 5):
        raises(ValueError, lambda: cpptiff.write_tiff(path, a, given), f"compression {given!r}")
        check(not os.path.exists(path), f"compression {given!r}: a file was written")
    for p_ in ref.values():
        os.remove(p_)

    # Slice ranges: past the end, empty, reversed, negative, too long, not whole
    # numbers. (Past the end they failed as damaged files, with the readers'
    # errors printed.) Tuples, NumPy arrays and ranges work like lists.
    v6 = make((6, 5, 7), np.uint16, rng)
    path = os.path.join(tmp, "zr6.tif")
    cpptiff.write_tiff(path, v6)
    for zr in ([0, 7], 6, [6, 7], [5, 9]):
        raises(IndexError, lambda: cpptiff.read_tiff(path, zr), f"z_range {zr!r} past the end")
        raises(IndexError, lambda: cpptiff.read_tiff(path, zr, order="F"), f"z_range {zr!r} past the end, order='F'")
    for zr in ([3, 3], [4, 2], [-1, 2], -1, [1, 2, 3], range(3, 3), range(0, 6, 2)):
        raises(ValueError, lambda: cpptiff.read_tiff(path, zr), f"z_range {zr!r}")
    for zr in ([1.0, 2.0], 1.5, "ab", True, [0, True], {"a": 1}):
        raises(TypeError, lambda: cpptiff.read_tiff(path, zr), f"z_range {zr!r}")
    for zr in ((1, 3), np.array([1, 3]), [np.int64(1), np.uint8(3)], range(1, 3)):
        check(np.array_equal(cpptiff.read_tiff(path, zr), v6[1:3]), f"z_range {zr!r}")
    check(np.array_equal(cpptiff.read_tiff(path, np.int64(5)), v6[5]), "z_range np.int64(5)")
    check(np.array_equal(cpptiff.read_tiff(path, (5,)), v6[5]), "z_range (5,)")
    check(np.array_equal(cpptiff.read_tiff(path, []), v6), "z_range [] (every slice, as before)")

    # Folders whose names hold a ~, spaces, parentheses, $ and backquotes are
    # used as named (the library expands nothing)
    for nm in ("til~de (x)", "run~2 copy", "a~b $HOME `id`", "~c"):
        p_ = os.path.join(tmp, nm, "a.tif")
        cpptiff.write_tiff(p_, v6)
        check(os.path.isfile(p_) and np.array_equal(cpptiff.read_tiff(p_), v6)
              and cpptiff.get_image_shape(p_) == v6.shape, f"folder named {nm!r}")
        os.remove(p_)

    # Folders named in other scripts (paths are UTF-8; on Windows the library
    # opened them in the ANSI code page): written where named, as Python sees
    # them, and read, one slice, the shape, and in a batch
    for nm in ("caf\u00e9 \u00b5m", "\u65e5\u672c"):
        p_ = os.path.join(tmp, nm, "a.tif")
        cpptiff.write_tiff(p_, v6, "zstd")
        check(os.path.isfile(p_), f"folder named {nm!r}: not written where named")
        check(np.array_equal(cpptiff.read_tiff(p_), v6) and np.array_equal(cpptiff.read_tiff(p_, 2), v6[2])
              and cpptiff.get_image_shape(p_) == v6.shape, f"folder named {nm!r}: read")
        got = cpptiff.read_tiff_batch([p_, os.fsencode(p_)])
        check(all(np.array_equal(g, v6) for g in got), f"folder named {nm!r}: batch, str and bytes")
        os.remove(p_)

    # Path-like and bytes names
    import pathlib
    pp = pathlib.Path(path)
    check(np.array_equal(cpptiff.read_tiff(pp), v6) and cpptiff.get_image_shape(pp) == v6.shape, "pathlib.Path read")
    check(np.array_equal(cpptiff.read_tiff(os.fsencode(path)), v6), "bytes name read")
    pw = pathlib.Path(tmp) / "pathlib_written.tif"
    cpptiff.write_tiff(pw, v6)
    check(same_file(path, pw), "pathlib.Path write")
    got = cpptiff.read_tiff_batch([pp, (pw, (1, 3))])
    check(np.array_equal(got[0], v6) and np.array_equal(got[1], v6[1:3]), "pathlib.Path batch")
    raises(TypeError, lambda: cpptiff.read_tiff(5), "file_name=5")
    raises(TypeError, lambda: cpptiff.read_tiff_batch([path, 5]), "read_tiff_batch file_name=5")

    # A leading ~ or ~name is that home folder on Linux and macOS (as the MEX
    # files and cpp-zarr expand it), and nothing else in a name is expanded:
    # written there (into a new folder too), read, one slice, the shape, and in a
    # batch, named as str, bytes and pathlib.Path; an unknown ~name, and on
    # Windows any ~, is used as named
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    old_home, old_cwd = os.environ.get("HOME"), os.getcwd()
    os.environ["HOME"] = home
    os.chdir(tmp)
    try:
        for given, under_home in (("~/b.tif", "b.tif"), ("~/d (1)/e~f g.tif", os.path.join("d (1)", "e~f g.tif")),
                                  ("~cpptiff_no_such_user/a.tif", None)):
            real = os.path.join(tmp, given) if os.name == "nt" or under_home is None else os.path.join(home, under_home)
            cpptiff.write_tiff(given, v6)
            check(os.path.isfile(real), f"{given!r}: not written at {real!r}")
            check(np.array_equal(cpptiff.read_tiff(given), v6) and np.array_equal(cpptiff.read_tiff(given, 2), v6[2])
                  and cpptiff.get_image_shape(given) == v6.shape, f"{given!r}: read")
            got = cpptiff.read_tiff_batch([given, os.fsencode(given), (pathlib.Path(given), (1, 3))])
            check(np.array_equal(got[0], v6) and np.array_equal(got[1], v6) and np.array_equal(got[2], v6[1:3]),
                  f"{given!r}: batch, as str, bytes and pathlib.Path")
            if os.path.isfile(real):
                os.remove(real)
    finally:
        os.chdir(old_cwd)
        if old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old_home

    for bad in ("c", "A", "K", "f"):
        raises(ValueError, lambda: cpptiff.read_tiff(path, order=bad), f"read_tiff order={bad!r}")
        raises(ValueError, lambda: cpptiff.write_tiff(pw, v6, order=bad), f"write_tiff order={bad!r}")
        raises(ValueError, lambda: cpptiff.get_image_shape(path, order=bad), f"get_image_shape order={bad!r}")
        raises(ValueError, lambda: cpptiff.read_tiff_batch([path], order=bad), f"read_tiff_batch order={bad!r}")
    for bad in (np.zeros((2, 3, 4), np.bool_), np.zeros((2, 3, 4), np.complex64)):
        raises(TypeError, lambda: cpptiff.write_tiff(pw, bad), f"write_tiff {bad.dtype}")
    os.remove(path)
    os.remove(pw)

    # GPU reads, where an NVIDIA GPU, nvCOMP and CuPy are (copied back as they are
    # laid out: a C-contiguous copy of an F-ordered CuPy array compiles a kernel,
    # which needs CUDA's headers): what the CPU reads, for
    # every codec the writer writes, every data type, color, both orders, slice
    # ranges and single slices, as new CuPy arrays (gpu=True) and into CuPy arrays
    # and PyTorch CUDA tensors (out=), in a batch, ImageJ stacks in both byte
    # orders and planar color; outs of the wrong type or shape refused
    test_gpu_driver_once()
    gpu_ok, gpu_why = cpptiff.gpu_available()
    try:
        import cupy
    except ImportError:
        cupy = None
        gpu_why = gpu_why or "no CuPy"
    if gpu_ok and cupy is not None:
        try:
            import torch
            if not torch.cuda.is_available():
                torch = None
        except ImportError:
            torch = None
        rng_g = np.random.default_rng(7)
        gpu_files = []
        for comp in ("lzw", "zstd", "none"):
            for dt in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
                for shape in ((5, 37, 50), (3, 20, 30, 3)):
                    a = (rng_g.random(shape)*200).astype(dt)
                    p_ = os.path.join(tmp, f"gpu_{comp}_{np.dtype(dt).name}_{len(shape)}.tif")
                    cpptiff.write_tiff(p_, a, comp, rgb=len(shape) == 4)
                    gpu_files.append(p_)
        ij_be = os.path.join(tmp, "gpu_ij_be.tif")
        write_imagej_tiff(ij_be, ij_g16, ">")
        ij_le = os.path.join(tmp, "gpu_ij_le.tif")
        write_imagej_tiff(ij_le, ij_g16, "<")
        gpu_files += [ij_be, ij_le]
        for p_ in gpu_files:
            for o in ("C", "F"):
                for zr in (None, [1, 3], 2):
                    want = cpptiff.read_tiff(p_, zr, order=o)
                    got = cpptiff.read_tiff(p_, zr, order=o, gpu=True)
                    good = isinstance(got, cupy.ndarray) and got.shape == want.shape and got.dtype == want.dtype \
                        and (got.flags.f_contiguous if o == "F" else got.flags.c_contiguous) \
                        and np.array_equal(cupy.asnumpy(got, order="A"), want)
                    check(good, f"GPU read {os.path.basename(p_)} order={o} z_range={zr}")
                    into = cupy.empty(want.shape, dtype=want.dtype, order=o)
                    back = cpptiff.read_tiff(p_, zr, order=o, out=into)
                    check(back is into and np.array_equal(cupy.asnumpy(into, order="A"), want), f"GPU read into CuPy {os.path.basename(p_)} {o} {zr}")
                    # (PyTorch's uint16 and other unsigned types are partly supported: left out)
                    if torch is not None and o == "C" and np.dtype(want.dtype).name in ("uint8", "int16", "float32", "float64"):
                        tt = torch.empty(want.shape, dtype=getattr(torch, np.dtype(want.dtype).name), device="cuda")
                        cpptiff.read_tiff(p_, zr, out=tt)
                        check(np.array_equal(tt.cpu().numpy(), want), f"GPU read into PyTorch {os.path.basename(p_)} {zr}")
        # Into a PyTorch tensor on a stream of PyTorch's (the work ordered on that stream); with
        # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True the tensor's memory belongs to no CUDA context
        if torch is not None:
            want = cpptiff.read_tiff(gpu_files[2])
            side = torch.cuda.Stream()
            tt = torch.empty(want.shape, dtype=torch.int16, device="cuda")
            with torch.cuda.stream(side):
                cpptiff.read_tiff(gpu_files[2], out=tt.view(torch.uint16) if hasattr(torch, "uint16") else tt, stream=side)
            side.synchronize()
            check(np.array_equal(tt.cpu().numpy().view(np.uint16), want), "GPU read into PyTorch on a side stream")
        # The read's GPU work after the work queued for its out, with no stream given: on the current stream of out's
        # library (here: a kernel on it that spins for about 0.1 s, then fills out with 7s; read on another stream, the
        # read's data was overwritten by the 7s), and on the stream out's __cuda_array_interface__ names
        want = cpptiff.read_tiff(gpu_files[2])
        if torch is not None:
            s_ = torch.cuda.Stream()
            tt = torch.empty(want.shape, dtype=torch.int16, device="cuda")
            with torch.cuda.stream(s_):
                torch.cuda._sleep(200_000_000)
                tt.fill_(7)
                cpptiff.read_tiff(gpu_files[2], out=tt.view(torch.uint16) if hasattr(torch, "uint16") else tt)
                got_t = tt.clone()
            s_.synchronize()
            check(np.array_equal(got_t.cpu().numpy().view(np.uint16), want), "GPU read into PyTorch inside torch.cuda.stream(), after the work there")
        spin = cupy.RawKernel(r"""
extern "C" __global__ void spin_fill(unsigned short* p, long long n, long long cycles){
    const long long t0 = clock64();
    while(clock64() - t0 < cycles){}
    for(long long i = blockIdx.x*(long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x*blockDim.x) p[i] = 7;
}""", "spin_fill")
        def spin_fill(arr):
            spin((64,), (256,), (arr, np.int64(arr.size), np.int64(200_000_000)))
        cs = cupy.cuda.Stream(non_blocking=True)
        with cs:
            into = cupy.empty(want.shape, dtype=want.dtype)
            spin_fill(into)
            cpptiff.read_tiff(gpu_files[2], out=into)
            got_c = into.copy()
            got_g = cpptiff.read_tiff(gpu_files[2], gpu=True)
        cs.synchronize()
        check(np.array_equal(cupy.asnumpy(got_c), want), "GPU read into CuPy under a non-default CuPy stream, after the work there")
        check(np.array_equal(cupy.asnumpy(got_g), want), "GPU read with gpu=True under a non-default CuPy stream")

        class CAI:
            # GPU memory known only by its __cuda_array_interface__, naming stream st
            def __init__(self, arr, st):
                self.arr = arr
                self.__cuda_array_interface__ = dict(arr.__cuda_array_interface__, version=3, stream=st)
        into = cupy.empty(want.shape, dtype=want.dtype)
        with cs:
            spin_fill(into)
        cpptiff.read_tiff(gpu_files[2], out=CAI(into, cs.ptr))
        check(np.array_equal(cupy.asnumpy(into), want), "GPU read into memory whose __cuda_array_interface__ names a stream, after the work there")
        for st in (1, 2, None):
            into = cupy.zeros(want.shape, dtype=want.dtype)
            cupy.cuda.Device().synchronize()
            cpptiff.read_tiff(gpu_files[2], out=CAI(into, st))
            check(np.array_equal(cupy.asnumpy(into), want), f"GPU read into memory whose __cuda_array_interface__ names stream {st}")
        raises(cpptiff.GpuError, lambda: cpptiff.read_tiff(gpu_files[2], out=CAI(cupy.empty(want.shape, dtype=want.dtype), 0)),
               "GPU out whose __cuda_array_interface__ names stream 0")
        raises(cpptiff.GpuError, lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_cai0.tif"), CAI(cupy.zeros(want.shape, dtype=want.dtype), 0)),
               "GPU data whose __cuda_array_interface__ names stream 0")
        # (a write: its data made by the work on the stream the data's __cuda_array_interface__ names)
        src = cupy.zeros(want.shape, dtype=want.dtype)
        cupy.cuda.Device().synchronize()
        with cs:
            spin_fill(src)
        pw_ = os.path.join(tmp, "gw_cai.tif")
        cpptiff.write_tiff(pw_, CAI(src, cs.ptr), "zstd")
        check(np.array_equal(cpptiff.read_tiff(pw_), np.full(want.shape, 7, want.dtype)), "GPU write of data whose __cuda_array_interface__ names a stream, after the work there")
        os.remove(pw_)
        # A batch: several files, ranges and outs, in one GPU call
        # (gpu_files[2]: LZW uint16 (5, 37, 50); gpu_files[3]: LZW uint16 RGB (3, 20, 30, 3))
        reqs = [gpu_files[3], (gpu_files[2], [1, 4]), (gpu_files[-1], None, cupy.empty(ij_g16.shape, dtype=ij_g16.dtype))]
        got = cpptiff.read_tiff_batch(reqs, gpu=True)
        want = [cpptiff.read_tiff(gpu_files[3]), cpptiff.read_tiff(gpu_files[2], [1, 4]), ij_g16]
        check(len(got) == 3 and all(np.array_equal(cupy.asnumpy(g, order="A"), w) for g, w in zip(got, want)) and got[2] is reqs[2][2],
              "GPU batch read")
        # Planar color (a fixture the writer cannot make)
        pp = os.path.join(tmp, "gpu_planar.tif")
        plan = (rng_g.random((3, 16, 20, 3))*60000).astype(np.uint16)
        write_planar_tiff(pp, plan, 5)
        check(np.array_equal(cupy.asnumpy(cpptiff.read_tiff(pp, gpu=True), order="A"), cpptiff.read_tiff(pp)), "GPU read planar color")
        # Outs of the wrong type or shape
        raises(ValueError, lambda: cpptiff.read_tiff(gpu_files[2], out=cupy.empty((5, 37, 50), dtype=np.float32)), "GPU out of the wrong type")
        raises(ValueError, lambda: cpptiff.read_tiff(gpu_files[2], out=cupy.empty((5, 37, 51), dtype=np.uint16)), "GPU out of the wrong shape")
        raises(ValueError, lambda: cpptiff.read_tiff(gpu_files[2], out=cupy.empty((5, 37, 50), dtype=np.uint16, order="F")), "GPU out not C-contiguous")
        # An ImageJ stack claiming 2^40 slices: gpu=True gives the reader's error before it makes an array of 4 PB for it
        # (it failed for want of GPU memory)
        ijp = os.path.join(tmp, "gpu_ij_claims.tif")
        write_imagej_crafted(ijp, (np.arange(2 * 64 * 32) % 999).astype(np.uint16).reshape(2, 64, 32), False, str(1 << 40))
        try:
            cpptiff.read_tiff(ijp, gpu=True)
            check(False, "GPU read of an ImageJ stack claiming 2^40 slices: no error")
        except Exception as e:
            check('ends before its image data does' in str(e), f"GPU read of an ImageJ stack claiming 2^40 slices: {type(e).__name__}: {str(e)[:100]}")
        os.remove(ijp)
        print(f"GPU reads checked{' (and into PyTorch tensors)' if torch is not None else ''}")

        # GPU writes: CuPy arrays (and PyTorch tensors) written from the GPU, every data type, gray and color, one
        # slice and several, both orders; LZW and uncompressed files are the CPU writer's byte for byte, zstd ones
        # (compressed by nvCOMP) read back as the CPU writer's do; data that is not contiguous (copied); a tensor
        # made on a side stream, written on it (the data's current stream, by default); data types refused
        def to_f(a_, rgb_):
            # the layout order='F' takes, of C-order data
            if a_.ndim == 2 or (rgb_ and a_.ndim == 3):
                return a_
            return np.transpose(a_, (1, 2, 3, 0) if rgb_ else (1, 2, 0))

        pg = os.path.join(tmp, "gw_gpu.tif")
        pc = os.path.join(tmp, "gw_cpu.tif")
        for comp in ("lzw", "zstd", "none"):
            for dt in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
                for shape, rgb_ in (((5, 37, 50), False), ((37, 50), False), ((3, 20, 30, 3), True), ((20, 30, 4), True)):
                    a = (rng_g.random(shape)*200).astype(dt)
                    for o in ("C", "F"):
                        h = a if o == "C" else to_f(a, rgb_)
                        g = cupy.array(h, order=o)
                        cpptiff.write_tiff(pg, g, comp, rgb=rgb_, order=o)
                        cpptiff.write_tiff(pc, h, comp, rgb=rgb_, order=o)
                        good = np.array_equal(cpptiff.read_tiff(pg), cpptiff.read_tiff(pc)) and np.array_equal(cpptiff.read_tiff(pg), a)
                        if comp != "zstd":
                            good = good and same_file(pg, pc)
                        check(good, f"GPU write {comp} {np.dtype(dt).name} {shape} order={o}")
        # (not contiguous: copied by CuPy first)
        a = (rng_g.random((4, 30, 40))*200).astype(np.uint16)
        cpptiff.write_tiff(pg, cupy.asarray(a)[:, ::2, :], "zstd")
        check(np.array_equal(cpptiff.read_tiff(pg), a[:, ::2, :]), "GPU write of a strided CuPy array")
        if torch is not None:
            for dt in ("uint8", "int16", "float32", "float64"):
                a = (rng_g.random((3, 25, 33))*100).astype(dt)
                for comp in ("lzw", "zstd"):
                    cpptiff.write_tiff(pg, torch.from_numpy(a).cuda(), comp)
                    check(np.array_equal(cpptiff.read_tiff(pg), a), f"GPU write of a PyTorch tensor {dt} {comp}")
                # (F-contiguous: a permuted view of a C-contiguous tensor)
                cpptiff.write_tiff(pg, torch.from_numpy(np.ascontiguousarray(to_f(a, False).T)).cuda().permute(2, 1, 0), "zstd", order="F")
                check(np.array_equal(cpptiff.read_tiff(pg), a), f"GPU write of an F-contiguous PyTorch tensor {dt}")
            # A tensor made on a side stream and written there (its work is waited for): 64 MB of int16
            side = torch.cuda.Stream()
            with torch.cuda.stream(side):
                t = torch.arange(32*1024*1024, device="cuda", dtype=torch.int32).remainder(30000)
                for _ in range(20):
                    t = (t*3 + 7).remainder(30000)
                t = t.to(torch.int16).reshape(32, 1024, 1024)
                cpptiff.write_tiff(pg, t, "zstd")
                want_t = t.cpu().numpy()
            check(np.array_equal(cpptiff.read_tiff(pg), want_t), "GPU write of a tensor made on a side stream")
            raises(TypeError, lambda: cpptiff.write_tiff(pg, torch.zeros((4, 4), dtype=torch.bfloat16, device="cuda")), "GPU write of bfloat16")
        raises(TypeError, lambda: cpptiff.write_tiff(pg, cupy.zeros((4, 4), dtype=cupy.bool_)), "GPU write of booleans")
        raises(ValueError, lambda: cpptiff.write_tiff(pg, cupy.zeros((0, 4), dtype=cupy.uint8)), "GPU write of an empty array")
        raises(ValueError, lambda: cpptiff.write_tiff(pg, cupy.zeros((2, 3, 4, 5), dtype=cupy.uint8)), "GPU write of 4D data of 5 samples")
        # The buffers kept between calls freed (gpu_release_buffers): the reads and writes after make new ones
        cpptiff.gpu_release_buffers()
        check(np.array_equal(cupy.asnumpy(cpptiff.read_tiff(gpu_files[2], gpu=True), order="A"), cpptiff.read_tiff(gpu_files[2])),
              "GPU read after gpu_release_buffers")
        a = (rng_g.random((4, 64, 64))*200).astype(np.uint16)
        cpptiff.gpu_release_buffers()
        cpptiff.write_tiff(pg, cupy.asarray(a), "zstd")
        check(np.array_equal(cpptiff.read_tiff(pg), a), "GPU write after gpu_release_buffers")
        cpptiff.gpu_release_buffers()
        print(f"GPU writes checked{' (and from PyTorch tensors)' if torch is not None else ''}")
        # A read and a write whose GPU work outlasts CPPTIFF_GPU_TIMEOUT (1 ms, 64 MB of LZW; 64 MB of zstd from a
        # strided array, which is copied first): the error says that the work may still use the memory, and the arrays
        # cpp-tiff made (gpu=True's, the write's copy) are kept for the life of the process
        big_a = (np.arange(8*2048*2048) % 3001).astype(np.uint16).reshape(8, 2048, 2048)
        big_p = os.path.join(tmp, "gpu_timeout.tif")
        cpptiff.write_tiff(big_p, big_a, 'lzw')
        kept = cpptiffwrappers._kept_after_lost_work
        n0 = len(kept)
        # (the limit restored however the calls end)
        os.environ['CPPTIFF_GPU_TIMEOUT'] = '0.001'
        try:
            try:
                cpptiff.read_tiff(big_p, gpu=True)
                check(False, "GPU read with a timeout of 1 ms: did not fail")
            except RuntimeError as e:
                check('its work may still write into out' in str(e) and len(kept) == n0 + 1 and isinstance(kept[-1], cupy.ndarray) and
                      isinstance(e, cpptiff.GpuError) and e.work_may_still_run and str(e).startswith('GPU: '),
                      f"GPU read with a timeout of 1 ms keeps its array: {type(e).__name__} {str(e)[:120]} (kept {len(kept) - n0})")
            g_big = cupy.zeros((8, 2048, 4096), dtype=cupy.uint16)[:, :, ::2]
            n1 = len(kept)
            try:
                cpptiff.write_tiff(os.path.join(tmp, "gw_timeout.tif"), g_big, 'zstd')
                check(False, "GPU write with a timeout of 1 ms: did not fail")
            except RuntimeError as e:
                check('its work may still read the data' in str(e) and len(kept) == n1 + 2 and kept[n1] is g_big and kept[n1 + 1] is not g_big and
                      isinstance(e, cpptiff.GpuError) and e.work_may_still_run and str(e).startswith('GPU: '),
                      f"GPU write with a timeout of 1 ms keeps the data and its copy: {type(e).__name__} {str(e)[:120]} (kept {len(kept) - n1})")
            # (the data given, written as it is, kept too: here to a path of bytes that are not UTF-8, which the error
            # names, and whose words then came back as a UnicodeDecodeError)
            if os.name != 'nt':
                g_c = cupy.zeros((8, 2048, 2048), dtype=cupy.uint16)
                time.sleep(3)
                n2 = len(kept)
                try:
                    cpptiff.write_tiff(os.fsencode(tmp) + b'/gw_\xff\xfe.tif', g_c, 'zstd')
                    check(False, "GPU write to a bytes path with a timeout of 1 ms: did not fail")
                except RuntimeError as e:
                    check('its work may still read the data' in str(e) and '\udcff\udcfe' in str(e) and len(kept) == n2 + 1 and kept[-1] is g_c,
                          f"GPU write to a path that is not UTF-8, with a timeout of 1 ms, keeps the data: {type(e).__name__} (kept {len(kept) - n2})")
        finally:
            del os.environ['CPPTIFF_GPU_TIMEOUT']
        time.sleep(3)
        check(np.array_equal(cupy.asnumpy(cpptiff.read_tiff(big_p, gpu=True)), big_a), "GPU read after a timed-out read")
        # What a GPU read or write keeps when it ends in an exception: the memory its GPU work may still use, for the life
        # of the process, only when that work may still run. The interrupts are made deterministic by standing in for
        # the binding (cpptiffwrappers' module global): the real binding runs, and a KeyboardInterrupt is raised as it
        # returns, which is where a Ctrl-C that came while the call ran (the GIL released) is raised, at the first
        # bytecode after it; in place of its RuntimeError when the call failed, as one that comes in the wrapper's
        # handler. (cpptiffwrappers._in_gpu_calls: the calls under way, empty once each has ended)
        under_way = lambda: len(getattr(cpptiffwrappers, '_in_gpu_calls', {}))
        real_read, real_write = cpptiffwrappers.pybind11_read_tiff_gpu, cpptiffwrappers.pybind11_write_tiff_gpu

        def interrupted(real, on_error, run=True):
            def call(*args):
                if run:
                    try:
                        real(*args)
                    except RuntimeError:
                        if not on_error:
                            raise
                        raise KeyboardInterrupt from None
                raise KeyboardInterrupt
            return call

        def interrupt(f):
            try:
                f()
            except KeyboardInterrupt:
                return 'KeyboardInterrupt'
            except BaseException as e:
                return f'{type(e).__name__}: {str(e)[:120]}'
            return 'returned'
        small_p = gpu_files[2]
        small_a = cpptiff.read_tiff(small_p)
        pool = cupy.get_default_memory_pool()
        # (a) 20 reads refused by the binding's own checks (an out of the wrong data type or shape) and 20 32 MB
        # writes refused by the library (a tile size that is not a multiple of 16, a folder under a file): no
        # array kept, nothing left under way, and the outs' and data's GPU memory given back to CuPy's pool
        not_dir = os.path.join(tmp, "gw_not_a_folder.txt")
        open(not_dir, 'w').close()
        n0, used0 = len(kept), pool.used_bytes()
        wrong = []
        for i in range(20):
            out = (cupy.empty(small_a.shape, dtype=cupy.float32) if i % 2 == 0 else
                   cupy.empty((small_a.shape[0] + 1,) + small_a.shape[1:], dtype=small_a.dtype))
            try:
                cpptiff.read_tiff(small_p, out=out)
                wrong.append(f'read {i} did not fail')
            except Exception as e:
                if not isinstance(e, ValueError):
                    wrong.append(f'read {i}: {type(e).__name__} {str(e)[:120]}')
            del out
        for i in range(20):
            g = cupy.ones((16, 1024, 1024), dtype=cupy.uint16)
            try:
                if i % 2 == 0:
                    cpptiff.write_tiff(os.path.join(tmp, "gw_bad.tif"), g, 'zstd', tile=17)
                else:
                    cpptiff.write_tiff(os.path.join(not_dir, "sub", "gw_bad.tif"), g, 'lzw')
                wrong.append(f'write {i} did not fail')
            except Exception as e:
                if not isinstance(e, (RuntimeError, ValueError)) or getattr(e, 'work_may_still_run', False):
                    wrong.append(f'write {i}: {type(e).__name__} {str(e)[:120]}')
            del g
        check(not wrong and len(kept) == n0 and under_way() == 0 and pool.used_bytes() <= used0,
              f"20 bad GPU reads and 20 bad GPU writes keep nothing: {wrong[:3]}, kept {len(kept) - n0}, under way "
              f"{under_way()}, CuPy pool in use {pool.used_bytes() - used0} bytes more")
        # (b) A KeyboardInterrupt as a call that worked returns: nothing kept, and the read's out holds the file
        n0 = len(kept)
        got = []
        try:
            cpptiffwrappers.pybind11_read_tiff_gpu = interrupted(real_read, False)
            out = cupy.zeros(small_a.shape, dtype=small_a.dtype)
            got.append(interrupt(lambda: cpptiff.read_tiff(small_p, out=out)))
            got.append(np.array_equal(cupy.asnumpy(out), small_a))
            got.append(interrupt(lambda: cpptiff.read_tiff(small_p, gpu=True)))
            cpptiffwrappers.pybind11_write_tiff_gpu = interrupted(real_write, False)
            got.append(interrupt(lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_int.tif"), cupy.asarray(small_a), 'zstd')))
            got.append(interrupt(lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_int.tif"), cupy.asarray(small_a)[:, :, ::-1], 'lzw')))
        finally:
            cpptiffwrappers.pybind11_read_tiff_gpu, cpptiffwrappers.pybind11_write_tiff_gpu = real_read, real_write
        check(got == ['KeyboardInterrupt', True, 'KeyboardInterrupt', 'KeyboardInterrupt', 'KeyboardInterrupt'] and
              len(kept) == n0 and under_way() == 0,
              f"a KeyboardInterrupt as a GPU read or write that worked returns keeps nothing: {got}, kept {len(kept) - n0}, "
              f"under way {under_way()}")
        # (c) A Ctrl-C that comes while the binding runs, made deterministic: the stand-in marks SIGINT pending
        # (PyErr_SetInterrupt) and then calls the real binding, with no bytecode between them (both called from C by map),
        # so that the KeyboardInterrupt is raised at the first bytecode after the binding returns or raises, as a real
        # Ctrl-C is: for a binding that raises, on entering the wrapper's handler, which then does not run. Its
        # __context__ is the binding's error. A plain failure (CPPTIFF_GPU_TEST_FAIL's part:0 and writepart:0, once a
        # part's GPU work is queued, its work then waited for) keeps nothing and leaves nothing under way; a 1 ms timeout
        # keeps the read's array, and the write's data and its copy; a call that works keeps nothing.
        import ctypes, functools, operator, signal
        # (Python's SIGINT handler set for the cases, so that PyErr_SetInterrupt acts: a run started in the background from
        # a non-interactive shell has SIGINT ignored, where it does nothing)
        prev_int = signal.signal(signal.SIGINT, signal.default_int_handler)

        def pending_interrupt(real):
            return lambda *a: list(map(operator.methodcaller('__call__'),
                                       [ctypes.pythonapi.PyErr_SetInterrupt, functools.partial(real, *a)]))

        def interrupted_by(f):
            # ('KeyboardInterrupt' or what else ended f, the text of the error it interrupted ('' if none))
            try:
                f()
            except KeyboardInterrupt as e:
                return 'KeyboardInterrupt', str(e.__context__ or '')
            except BaseException as e:
                return f'{type(e).__name__}: {str(e)[:120]}', ''
            return 'returned', ''
        g_big = cupy.zeros((8, 2048, 4096), dtype=cupy.uint16)[:, :, ::2]
        g_small = cupy.asarray(small_a)
        out = cupy.zeros(small_a.shape, dtype=small_a.dtype)
        got = []
        try:
            cpptiffwrappers.pybind11_read_tiff_gpu = pending_interrupt(real_read)
            cpptiffwrappers.pybind11_write_tiff_gpu = pending_interrupt(real_write)
            for name, env, call, phrase, more in (
                    ('plain read error', {'CPPTIFF_GPU_TEST_FAIL': 'part:0'},
                     lambda: cpptiff.read_tiff(small_p, out=out), 'a failure for tests', 0),
                    ('plain write error', {'CPPTIFF_GPU_TEST_FAIL': 'writepart:0'},
                     lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_int.tif"), g_small, 'zstd'), 'a failure for tests', 0),
                    ('timed-out read', {'CPPTIFF_GPU_TIMEOUT': '0.001'},
                     lambda: cpptiff.read_tiff(big_p, gpu=True), 'its work may still write into out', 1),
                    ('timed-out write', {'CPPTIFF_GPU_TIMEOUT': '0.001'},
                     lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_timeout.tif"), g_big, 'zstd'), 'its work may still read the data', 2),
                    ('read that works', {}, lambda: cpptiff.read_tiff(small_p, out=out), '', 0),
                    ('write that works', {}, lambda: cpptiff.write_tiff(os.path.join(tmp, "gw_int.tif"), g_small, 'zstd'), '', 0)):
                n0 = len(kept)
                os.environ.update(env)
                try:
                    r, said = interrupted_by(call)
                finally:
                    for k_ in env:
                        del os.environ[k_]
                plain = phrase == 'a failure for tests'
                good = (r == 'KeyboardInterrupt' and (phrase in said if phrase else said == '') and
                        (not plain or 'may still' not in said) and len(kept) - n0 == more and under_way() == 0)
                if more == 1:
                    good = good and isinstance(kept[-1], cupy.ndarray) and kept[-1].shape == big_a.shape
                if more == 2:
                    good = good and kept[n0] is g_big and kept[n0 + 1] is not g_big
                if name == 'read that works':
                    good = good and np.array_equal(cupy.asnumpy(out), small_a)
                got.append((name, good, r, said[:100], len(kept) - n0, under_way()))
                if more:
                    time.sleep(3)
                # (an entry left under way, at the tree this fixes, cleared so that the next case is checked alone)
                getattr(cpptiffwrappers, '_in_gpu_calls', {}).clear()
        finally:
            cpptiffwrappers.pybind11_read_tiff_gpu, cpptiffwrappers.pybind11_write_tiff_gpu = real_read, real_write
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
        check(all(g_[1] for g_ in got), "a Ctrl-C while a GPU read or write runs keeps only what work that may still run uses: "
              + '; '.join(f'{g_[0]}: {"ok" if g_[1] else "WRONG"} ({g_[2]}, "{g_[3]}", kept {g_[4]}, under way {g_[5]})' for g_ in got))
        del out
        # (d) A KeyboardInterrupt before the binding stored an outcome (here: before it ran): kept, as nothing says the
        # work is not under way
        n0 = len(kept)
        out = cupy.zeros(small_a.shape, dtype=small_a.dtype)
        try:
            cpptiffwrappers.pybind11_read_tiff_gpu = interrupted(real_read, False, run=False)
            r = interrupt(lambda: cpptiff.read_tiff(small_p, out=out))
        finally:
            cpptiffwrappers.pybind11_read_tiff_gpu = real_read
        check(r == 'KeyboardInterrupt' and len(kept) == n0 + 1 and kept[-1] is out and under_way() == 0,
              f"a KeyboardInterrupt before a GPU read's outcome is known keeps its out: {r}, kept {len(kept) - n0}, "
              f"under way {under_way()}")
        del out
        check(np.array_equal(cupy.asnumpy(cpptiff.read_tiff(big_p, gpu=True)), big_a), "GPU read after the interrupted calls")
        os.remove(big_p)
        # The nvCOMP in use: (version, '') or (None, why); CPPTIFF_TEST_NVCOMP_VERSION, when set, says which to expect
        # ('none', or a version such as 6.1.0)
        nv, nv_why = cpptiff.gpu_nvcomp_version()
        check((nv is None and isinstance(nv_why, str) and nv_why != '') or
              (isinstance(nv, str) and re.fullmatch(r'\d+\.\d+\.\d+', nv) is not None and nv_why == ''), f"gpu_nvcomp_version() = {(nv, nv_why)}")
        expect_nv = os.environ.get('CPPTIFF_TEST_NVCOMP_VERSION')
        if expect_nv:
            check(nv == (None if expect_nv == 'none' else expect_nv), f"gpu_nvcomp_version() = {(nv, nv_why)}, expected {expect_nv}")
        check(cpptiff.gpu_nvcomp_version() == (nv, nv_why), "gpu_nvcomp_version() the same the second time")
        print(f"GPU nvCOMP: {nv if nv else 'none: ' + nv_why}")
        # Errors of the GPU path itself are cpptiff.GpuError (above: timeouts); without nvCOMP, a strict read and write
        # of zstd strips; a damaged file stays a plain RuntimeError, as on the CPU; CuPy's own failure (an array too big
        # for any GPU, gpu=True) is a GpuError too
        kinds = []
        za = (np.arange(4*64*64) % 999).astype(np.uint16).reshape(4, 64, 64)
        zp = os.path.join(tmp, "gpu_kinds.tif")
        if nv is None:
            cpptiff.write_tiff(zp, za, 'zstd')
            os.environ['CPPTIFF_GPU_STRICT'] = '1'
            try:
                for f in (lambda: cpptiff.read_tiff(zp, gpu=True), lambda: cpptiff.write_tiff(zp + 'w.tif', cupy.asarray(za), 'zstd')):
                    try:
                        f()
                        kinds.append('no error')
                    except Exception as e:
                        kinds.append('strict ' + ('GpuError' if isinstance(e, cpptiff.GpuError) and not e.work_may_still_run else
                                                  f'{type(e).__name__} {e}'))
            finally:
                del os.environ['CPPTIFF_GPU_STRICT']
        cpptiff.write_tiff(zp, za, 'lzw')
        with open(zp, 'r+b') as f:
            f.truncate(os.path.getsize(zp)//2)
        try:
            cpptiff.read_tiff(zp, gpu=True)
            kinds.append('damaged: no error')
        except Exception as e:
            kinds.append('damaged ' + ('RuntimeError' if type(e) is RuntimeError else type(e).__name__))
        huge = os.path.join(tmp, "gpu_huge.tif")
        # (a file of 2^20 x 2^20 16-bit pixels, one LZW strip of 8 bytes: read_tiff(gpu=True) makes a CuPy array of 2 TiB
        # for it first, which CuPy cannot)
        n_e, x_e = 8, 1 << 20
        ents = [(256, 4, 1, x_e), (257, 4, 1, x_e), (258, 3, 1, 16), (259, 3, 1, 5), (262, 3, 1, 1),
                (273, 4, 1, 8 + 2 + n_e * 12 + 4), (278, 4, 1, x_e), (279, 4, 1, 8)]
        with open(huge, 'wb') as f:
            f.write(b'II' + struct.pack('<HI', 42, 8) + struct.pack('<H', n_e) +
                    b''.join(struct.pack('<HHII', t, ty, c, v) if ty == 4 else struct.pack('<HHIHH', t, ty, c, v, 0) for t, ty, c, v in ents) +
                    struct.pack('<I', 0) + b'\x80\x00\x20\x40\x00\x00\x00\x00')
        try:
            cpptiff.read_tiff(huge, gpu=True)
            kinds.append('huge: no error')
        except Exception as e:
            kinds.append('huge ' + ('GpuError' if isinstance(e, cpptiff.GpuError) and not e.work_may_still_run else type(e).__name__))
        os.remove(zp)
        os.remove(huge)
        want_kinds = (['strict GpuError', 'strict GpuError'] if nv is None else []) + ['damaged RuntimeError', 'huge GpuError']
        check(kinds == want_kinds, f"GPU error kinds: {kinds}")
        print(f"GPU errors (cpptiff.GpuError: timeouts{', strict' if nv is None else ''}, CuPy's out of memory; a damaged file not) OK")
        test_gpu_capture(tmp, torch is not None)
        test_gpu_read_streams(tmp, torch is not None)
        test_gpu_memory(tmp, torch is not None)
    else:
        # (nothing kept: freeing is nothing)
        if not gpu_ok:
            nv, nv_why = cpptiff.gpu_nvcomp_version()
            check(nv is None and nv_why != '', f"gpu_nvcomp_version() without a GPU = {(nv, nv_why)}")
            # (a read into and a write from an object that says it is GPU memory: a cpptiff.GpuError, nothing of whose
            # work may run)
            class FakeGpu:
                __cuda_array_interface__ = {'shape': (2, 3, 4), 'typestr': '<u2', 'data': (1 << 40, False), 'version': 3, 'strides': None}
            fp = os.path.join(tmp, "nogpu.tif")
            cpptiff.write_tiff(fp, np.zeros((2, 3, 4), np.uint16))
            got = []
            for f in (lambda: cpptiff.read_tiff(fp, out=FakeGpu()), lambda: cpptiff.write_tiff(fp + 'w.tif', FakeGpu())):
                try:
                    f()
                    got.append('no error')
                except Exception as e:
                    got.append('GpuError' if isinstance(e, cpptiff.GpuError) and not e.work_may_still_run and str(e).startswith('GPU: ')
                               else f'{type(e).__name__}: {e}')
            check(got == ['GpuError', 'GpuError'], f"GPU read and write without a GPU: {got}")
            os.remove(fp)
        # (the functions the wrapper sets a thread's CUDA stream capture mode with, there on every system: -1 when there
        # is no driver that works)
        from cpptiff.cpptiff import pybind11_gpu_relax_capture_mode, pybind11_gpu_restore_capture_mode
        m = pybind11_gpu_relax_capture_mode()
        check(m in (-1, 0, 1, 2), f"pybind11_gpu_relax_capture_mode() = {m}")
        pybind11_gpu_restore_capture_mode(m)
        cpptiff.gpu_release_buffers()
        print(f"GPU reads and writes skipped: {gpu_why}")

    # A child made by fork() (a multiprocessing pool's or a data loader's worker) reads and writes on the thread
    # that forked with the threads num_threads gives it, or the process's default (here OMP_NUM_THREADS=3), after
    # its parent read with 4 threads: GCC's OpenMP then keeps a team for the parent's thread, whose threads the
    # child does not have, and there a read or write of more than one thread hung. The library runs the forking
    # thread's parallel regions of more than one thread on a thread of the child's, which takes the caller's
    # number of threads on; calls of one thread stay on the forking thread. Each child writes, reads the stack
    # and one slice back, writes uncompressed, and reads a batch; it is killed after 120 s if it hangs. On Linux
    # with GCC's OpenMP alone its threads are counted, one at its start, then after the write the forking thread,
    # the child's thread for regions and the rest of the producers' team (one fewer than the threads when they
    # fill every CPU), and after the read the forking thread, the child's thread and the rest of its team: 1 and
    # 1 for num_threads 1 (no thread started at all), 5 after a read with 4 and 4 with the default of 3. With
    # CPPTIFF_FORK_DIRECT=0 a read of one thread takes the child's thread too (2 threads).
    if hasattr(os, "fork") and sys.platform != "win32":
        import json
        import shutil
        import subprocess
        fork_dir = tempfile.mkdtemp()
        code = """
import json, os, signal, sys, time, warnings
import numpy as np, cpptiff
d = sys.argv[1]
def threads():
    return len(os.listdir('/proc/self/task')) if sys.platform.startswith('linux') else 0
def settled(want):
    # (the count once it is want, or after 2 s: a thread a call joined just before it returned, as the writer's
    # std::async thread, can still be listed in /proc/self/task for a moment, since pthread_join returns once the
    # kernel has cleared the thread's id, before the thread is taken off the process's list)
    c, t0 = threads(), time.monotonic()
    while want is not None and c != want and time.monotonic() - t0 < 2:
        time.sleep(0.001)
        c = threads()
    return c
a = (np.random.default_rng(5).random((24, 200, 180)) * 50000).astype(np.uint16)
src = os.path.join(d, 'src.tif')
cpptiff.write_tiff(src, a, compression='lzw', num_threads=1)
res = {'parent': bool(np.array_equal(cpptiff.read_tiff(src, num_threads=4), a)
                      and all(np.array_equal(b, a) for b in cpptiff.read_tiff_batch([src, src], num_threads=4)))}
res['cpus'] = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
if sys.platform.startswith('linux'):
    res['runtimes'] = sorted({os.path.basename(l.split()[-1]) for l in open('/proc/self/maps')
                              if 'omp' in os.path.basename(l.split()[-1]) and '.so' in l})
# (the threads expected after the write and after the read, as the parent checks them: only with GCC's OpenMP alone)
gomp = sys.platform.startswith('linux') and bool(res['runtimes']) and all('gomp' in r for r in res['runtimes'])
for n in (1, 4, None):
    kw = {} if n is None else {'num_threads': n}
    k = n or int(os.environ.get('OMP_NUM_THREADS', '1'))
    producers = max(1, k - 1) if k >= res['cpus'] else k
    want_write = (1 if k == 1 else 1 + producers) if gomp else None
    want_read = ((2 if os.environ.get('CPPTIFF_FORK_DIRECT') == '0' else 1) if k == 1 else 1 + k) if gomp else None
    r, wr = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        os.close(r)
        out = 'no result'
        try:
            signal.alarm(120)
            start = threads()
            w = os.path.join(d, 'child.tif')
            cpptiff.write_tiff(w, a, compression='zstd', **kw)
            after_write = settled(want_write)
            b = cpptiff.read_tiff(w, **kw)
            after_read = settled(want_read)
            good = np.array_equal(a, b) and np.array_equal(cpptiff.read_tiff(w, 5, **kw), a[5])
            cpptiff.write_tiff(w, a, compression='none', **kw)
            good = good and np.array_equal(cpptiff.read_tiff(w, **kw), a)
            got = cpptiff.read_tiff_batch([src, (src, (2, 9))], **kw)
            good = good and np.array_equal(got[0], a) and np.array_equal(got[1], a[2:9])
            out = [start, after_write, after_read, bool(good)]
        except BaseException as e:
            out = repr(e)[:120]
        os.write(wr, json.dumps(out).encode())
        os._exit(0)
    os.close(wr)
    data = b''
    while True:
        part = os.read(r, 65536)
        if not part:
            break
        data += part
    os.close(r)
    os.waitpid(pid, 0)
    res[str(n)] = json.loads(data) if data else 'no answer (the child hung or died)'
res['after'] = bool(np.array_equal(cpptiff.read_tiff(src, num_threads=4), a))
print(json.dumps(res))
"""

        def forked(extra):
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith("CPPTIFF_FORK") and k not in ("OMP_DYNAMIC", "OMP_THREAD_LIMIT")}
            env["OMP_NUM_THREADS"] = "3"
            env.update(extra)
            try:
                child = subprocess.run([sys.executable, "-c", code, fork_dir], env=env, capture_output=True, text=True,
                                       timeout=900)
                return json.loads(child.stdout), child.stdout.strip() or child.stderr.strip()[-300:]
            except (ValueError, subprocess.TimeoutExpired) as e:
                return {}, repr(e)[:300]

        for extra in ({}, {"CPPTIFF_FORK_DIRECT": "0"}):
            got, seen = forked(extra)
            label = "a forked child" + (", CPPTIFF_FORK_DIRECT=0" if extra else "")
            check(got.get("parent") is True and got.get("after") is True, f"{label}: the parent's reads ({seen})")
            cpus = got.get("cpus", 1)
            # (the producers of a write: one fewer than its threads when they fill every CPU)
            producers = lambda n: max(1, n - 1) if n >= cpus else n
            # (counted only where every OpenMP runtime the process has mapped is GCC's)
            counted = sys.platform.startswith("linux") and bool(got.get("runtimes")) and all("gomp" in r for r in got["runtimes"])
            for key, n in (("1", 1), ("4", 4), ("None", 3)):
                r = got.get(key)
                if not check(isinstance(r, list) and len(r) == 4 and r[3] is True, f"{label}, num_threads={key}: {r!r} ({seen})"):
                    continue
                if counted:
                    want = [1, 1, 2 if extra else 1] if n == 1 else [1, 1 + producers(n), 1 + n]
                    check(r[:3] == want, f"{label}, num_threads={key}: {r[:3]} threads at its start, after the write and "
                                         f"after the read, not {want} ({seen})")
        shutil.rmtree(fork_dir, ignore_errors=True)

    if _failures:
        for f in _failures[:20]:
            print("FAIL:", f)
        sys.exit(f"cpptiff Python tests FAILED ({len(_failures)} checks)")
    print("cpptiff Python tests PASSED")


if __name__ == "__main__":
    main()
