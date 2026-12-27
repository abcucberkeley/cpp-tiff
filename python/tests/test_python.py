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
import itertools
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
# (what a process gets whose reads are to borrow with CPPTIFF_GPU_LEND not set, whatever the forecast says)
BORROWS = {'CPPTIFF_GPU_TEST_FAIL': 'borrow:1'}


def check(cond, msg):
    if not cond:
        _failures.append(msg)
    return cond


def run_child(args, expect=0, **kw):
    """subprocess.run, for every child process of the tests: a child that does not end with exit code expect (None: any) is a failure,
    whatever it printed before (a crash as the process exits comes after its result). A test whose child is to end otherwise says so.
    So is one still running at its timeout: it is ended, what it had said and its threads' stacks are printed, and the tests go on with
    what it had said, like those of any child that failed."""
    import signal
    import subprocess
    timeout, late = kw.pop('timeout', None), False
    if kw.pop('capture_output', False):
        kw.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # (faulthandler answers SIGABRT with the stacks of all threads, wherever they are. Windows has no such signal: there the words alone)
    stacks = sys.platform != 'win32' and args[0] == sys.executable
    with subprocess.Popen([args[0], '-X', 'faulthandler', *args[1:]] if stacks else args, **kw) as p:
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            late = True
            for stop in (lambda: p.send_signal(signal.SIGABRT), p.kill) if stacks else (p.kill,):
                stop()
                try:
                    out, err = p.communicate(timeout=30)
                    break
                except subprocess.TimeoutExpired as e:
                    # (a process that the child started may hold its pipes still)
                    out, err = ((x or b'').decode(errors='replace') if kw.get('text') and not isinstance(x, str) else x for x in (e.stdout, e.stderr))
        except BaseException:
            p.kill()
            raise
    child = subprocess.CompletedProcess(args, p.returncode, out, err)
    if late or expect is not None and child.returncode != expect:
        try:
            how = f"signal {signal.Signals(-child.returncode).name}"
        except ValueError:
            how = f"exit code {child.returncode}" + (f" ({child.returncode:#x})" if child.returncode > 255 else "")
        caller = sys._getframe(1)
        out, err = ((x if isinstance(x, str) else (x or b'').decode(errors="replace")).strip() for x in (out, err))
        # (its own last words, and the start of faulthandler's. One that said nothing on stderr said it on stdout, as gpu_lender_tiff.py does, which passes
        # on there all that its own child says)
        words, fatal, stack = (err or out).partition("Fatal Python error")
        last = "\n    ".join(words.strip().splitlines()[-8:])[-1500:] + ("\n    " + "\n    ".join((fatal + stack).splitlines()[:12])[:1500] if fatal else "")
        where = 'stderr' if err or not out else 'stdout (none on stderr)'
        said = f"{caller.f_code.co_name}, line {caller.f_lineno}: a child process " + (f"was still running after {timeout} s" if late else
                                                                                       f"ended with {how}, not {expect}") + f"; its last lines on {where}:\n    {last or '(none)'}"
        check(False, said)
        print("FAIL:", said, flush=True)
        if late:
            print(f"All that the child had said:\n{out[-60000:]}\nand on stderr:\n{err[-60000:]}", flush=True)
    return child


def test_run_child():
    """run_child itself: children that print their result and then abort, crash in an exit handler, exit with code 3 or never end are failures,
    one that exits with the code its test expects is none."""
    import contextlib
    import io
    result = "import atexit, ctypes, os, sys\ntry:\n    import resource\n    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\nexcept ImportError:\n    pass\n" \
             "print('{}', flush=True)\nprint('last words', file=sys.stderr, flush=True)\n"
    cases = {"aborts": (result + "os.abort()", 0, True), "exits with code 3": (result + "sys.exit(3)", 0, True),
             "exits with code 3, as expected": (result + "sys.exit(3)", 3, False), "ends well": (result, 0, False),
             "never ends": (result + "import time\ndef stands_still():\n    time.sleep(600)\nstands_still()", 0, True)}
    if sys.platform != "win32":      # (there ctypes turns the access violation into an exception)
        cases["crashes in an exit handler"] = (result + "atexit.register(ctypes.string_at, 0)", 0, True)
    for name, (code, expect, wrong) in cases.items():
        before, said = len(_failures), io.StringIO()
        with contextlib.redirect_stdout(said):
            child = run_child([sys.executable, "-c", code], expect=expect, capture_output=True, text=True, timeout=10 if name == "never ends" else 120)
        found = _failures[before:]
        del _failures[before:]
        check(child.stdout.strip() == "{}" and len(found) == wrong and all("last words" in f for f in found) and ("FAIL:" in said.getvalue()) == wrong,
              f"run_child, a child that prints its result and {name}: {child.returncode}, {child.stdout!r}, failures {found}")
        if name == "never ends":
            check("still running after 10 s" in found[0] and (sys.platform == "win32" or "in stands_still" in said.getvalue()),
                  f"run_child, a child that never ends: its last words and its stack: {said.getvalue()}")
    # (one that says why on stdout alone, as gpu_lender_tiff.py passes on what its own child says)
    before = len(_failures)
    with contextlib.redirect_stdout(io.StringIO()):
        run_child([sys.executable, "-c", "import sys; print('why it failed'); sys.exit(1)"], capture_output=True, text=True, timeout=120)
    found = _failures[before:]
    del _failures[before:]
    check(len(found) == 1 and "on stdout" in found[0] and "why it failed" in found[0], f"run_child, a child that says why it fails on stdout: {found}")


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


def set_tag_value(path, page, tag, value):
    """Set the value of a tag of one directory that holds one SHORT.

    Little-endian classic and BigTIFF, as written by this library.
    """
    with open(path, "r+b") as fh:
        head = fh.read(16)
        big = head[2] == 43
        cnt_sz, ent, off_sz = (8, 20, 8) if big else (2, 12, 4)

        def at(pos, n):
            fh.seek(pos)
            return int.from_bytes(fh.read(n), "little")
        ifd = at(off_sz, off_sz)
        for _ in range(page):
            ifd = at(ifd + cnt_sz + at(ifd, cnt_sz) * ent, off_sz)
        found = [e for e in (ifd + cnt_sz + i * ent for i in range(at(ifd, cnt_sz))) if at(e, 2) == tag]
        assert len(found) == 1 and at(found[0] + 2, 2) == 3, (tag, found)
        fh.seek(found[0] + 4 + off_sz)
        fh.write(struct.pack("<H", value))


def check_odd_directories(tmp):
    """A directory cpp-tiff would read wrong fails the reads that hold it, with a RuntimeError that names it and says what it holds."""
    vol = np.random.default_rng(8).integers(0, 60000, (7, 32, 48), dtype=np.uint16)
    rgb = np.random.default_rng(9).integers(0, 255, (7, 32, 48, 3), dtype=np.uint8)
    path = os.path.join(tmp, "odd.tif")
    for data, tag, value, says in ((vol.astype(np.uint32), 339, 5, "complex samples"), (vol, 339, 3, "samples of another type"),
                                   (rgb, 262, 6, "subsampled chroma")):
        for kw in ({}, {"tile": 16}):
            cpptiff.write_tiff(path, data, **kw)
            set_tag_value(path, 3, tag, value)
            for threads in (1, 4):
                for order in "CF":
                    for zr in ([], [3, 4], [2, 5]):
                        try:
                            cpptiff.read_tiff(path, zr, order=order, num_threads=threads)
                            said = "read"
                        except RuntimeError as e:
                            said = str(e)
                        check(f'"{path}"' in said and "Directory 3 holds" in said and says in said and "does not read" in said,
                              f"odd directory: {says}, {kw}, slices {zr}: {said}")
                    got = cpptiff.read_tiff(path, [4, 7], order=order, num_threads=threads)
                    check(np.array_equal(got if order == "C" else np.moveaxis(got, -1, 0), data[4:7]), f"odd directory: {says}, {kw}: the slices after it")
    os.remove(path)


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


def test_two_copies(tmp):
    """A second copy of the package in one process, under another name: it imports, and both read. (pybind11's types are
    known to the whole process unless they are module_local: the second copy's import failed at one that was not.)"""
    import shutil
    import subprocess
    path, second = os.path.join(tmp, "two_copies.tif"), os.path.join(tmp, "two_copies", "cpptiff_again")
    cpptiff.write_tiff(path, make((3, 20, 30), np.uint16, np.random.default_rng(5)), "zstd")
    # (files of their own: a module loaded twice from one file is one module)
    shutil.copytree(os.path.dirname(cpptiff.__file__), second, ignore=shutil.ignore_patterns("__pycache__"))
    child = """
import sys
import numpy as np
import cpptiff
sys.path.insert(0, sys.argv[1])
import cpptiff_again
one, two = (m.read_tiff(sys.argv[2]) for m in (cpptiff, cpptiff_again))
assert one.shape == (3, 20, 30) and np.array_equal(one, two)
for m in (cpptiff, cpptiff_again):
    w = m.cpptiffwrappers
    assert tuple(w.pybind11_read_shape(sys.argv[2], [], "C", w.TiffInfos())[0]) == (3, 20, 30), m.__name__
print("both read")
"""
    done = subprocess.run([sys.executable, "-c", child, os.path.dirname(second), path], capture_output=True, text=True, timeout=300)
    check(done.returncode == 0 and "both read" in done.stdout, f"two copies of cpptiff in one process: {done.stderr[-600:]}")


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
            child = run_child([sys.executable, "-c", code, path, json.dumps(ranges)], capture_output=True,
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


def test_deflate_ends(tmp):
    """Deflate strips and tiles by how their data end, read on the CPU alone (into NumPy arrays: never give these files to a
    GPU). Damaged data that are longer than their strip and then stop, have a wrong checksum or break are an error
    (through 1.9.1 the read gave the wrong pixels), as a wrong checksum is; the pixels are read where longer data have a right
    checksum, where a short last strip is stored with all its rows and where there is no checksum. The documented limit: a strip
    that could hold over 2 % more rows than the image has (the last one, or the only one) is read as before, also with a wrong
    checksum or damaged, where its data go on for more than 2 % of the image. Gray, and planar color."""
    path = os.path.join(tmp, "deflate_ends.tif")
    # (how it ends, a short last strip stored whole, read right; whole and wrong: an error for 1152 rows by 14 alone)
    ends = (("sound", False, True), ("wrong checksum", False, False), ("no checksum", False, True),
            ("sound, longer", False, True), ("more, no end", False, False), ("more, wrong checksum", False, False), ("more, broken", False, False),
            ("more, over 2 %, no end", False, False), ("sound", True, True), ("no checksum", True, True), ("wrong checksum", True, False), ("more, no end", True, False))
    rng = np.random.default_rng(5)

    def stored(raw, end):
        if end == "sound, longer":
            return zlib.compress(raw + rng.bytes(240))
        if not end.startswith("more"):
            data = zlib.compress(raw)
            return data[:-4] + bytes([data[-4] ^ 255]) + data[-3:] if end == "wrong checksum" else data[:-4] if end == "no checksum" else data
        c = zlib.compressobj()                       # (wrong pixels, then more bytes than the strip holds: 2 % of the 44 rows are 70)
        data = c.compress(bytes(b ^ 1 for b in raw) + rng.bytes(300 if "over" in end else 40))
        if end == "more, wrong checksum":
            data += c.flush()
            return data[:-1] + bytes([data[-1] ^ 1])
        data += c.flush(zlib.Z_FULL_FLUSH)
        return data + b"\x07" * 8 if end == "more, broken" else data

    for (end, whole, good), (y, x, rps, tile), (predictor, spp), z in itertools.product(
            ends, ((44, 40, 7, 0), (44, 40, 43, 0), (44, 40, 60, 0), (1025, 8, 1024, 0), (1153, 8, 128, 0), (1152, 8, 14, 0), (44, 40, 0, 16)),
            ((1, 1), (2, 1), (2, 3)), (1, 3)):
        if tile and whole:
            continue
        unseen = not good and (whole and (y, rps) != (1152, 14) or rps == 60 and "over" in end)
        if end == "no checksum" and (tile or y % rps == 1 and not whole):   # (such a tile, or strip of one row, is an error, as before)
            continue
        a = (rng.poisson(200, (z, y, x, spp)) * 7).astype("<u2")
        out = bytearray(b"II" + struct.pack("<HI", 42, 0))
        link = 4
        h, w = (tile, tile) if tile else (rps, x)
        corners = [(p, r, c) for p in range(spp) for r in range(0, y, h) for c in range(0, x, w)]   # (color: planar)
        for k in range(z):
            offsets, counts = [], []
            for i, (p, r, c) in enumerate(corners):
                part = a[k, r:r + h, c:c + w, p]
                px = np.zeros((h if tile or whole else part.shape[0], w), "<u2")
                px[:part.shape[0], :part.shape[1]] = part
                if predictor == 2:
                    px[:, 1:] = px[:, 1:] - px[:, :-1]
                # (in the last slice: the last strip or tile; one that is longer and not stored whole: one in the middle, or the
                # first of an image of two strips)
                at = len(corners) - 1 if whole or end in ("sound", "wrong checksum", "no checksum") else len(corners) // 2 if rps not in (43, 1024) else 0
                data = stored(px.tobytes(), end if k == z - 1 and i == at else "sound")
                offsets.append(len(out))
                counts.append(len(data))
                out += data
            entries = [(256, 4, [x]), (257, 4, [y]), (258, 3, [16] * spp), (259, 3, [8]), (262, 3, [2 if spp == 3 else 1]),
                       (277, 3, [spp]), (284, 3, [2 if spp == 3 else 1]), (317, 3, [predictor])]
            if tile:
                entries += [(322, 4, [tile]), (323, 4, [tile]), (324, 4, offsets), (325, 4, counts)]
            else:
                entries += [(273, 4, offsets), (278, 4, [rps]), (279, 4, counts)]
            ifd, nxt = _append_ifd(out, sorted(entries), "<")
            out[link:link + 4] = struct.pack("<I", ifd)
            link = nxt
        with open(path, "wb") as f:
            f.write(out)
        want = a if spp == 3 else a[..., 0]
        want = want if z > 1 else want[0]
        for order, threads in itertools.product("CF", (1, 4)):
            what = (f"deflate data that end with {end}{', last strip whole' if whole else ''}, {'tiles' if tile else f'strips of {rps}'}, {y} rows, "
                    f"predictor {predictor}, {spp} colors, {z} slices, order {order}, {threads} threads")
            try:
                got = cpptiff.read_tiff(path, num_threads=threads, order=order)
            except RuntimeError as e:
                check(not good and not unseen, f"{what}: {e}")
                continue
            right = np.array_equal(got, want if order == "C" or z == 1 else np.moveaxis(want, 0, -1))
            if unseen:
                check(right == (end == "wrong checksum"), f"{what}: {'read right' if right else 'wrong pixels'}")
            else:
                check(good and right, f"{what}: {'read right' if right else 'wrong pixels'}{'' if good else ', not an error'}")
    # A strip whose sound data are longer by more than 16 strips and 64 KiB is an error, so that a small file keeps no reader
    # busy for long (2 and 16 strips: read)
    y, x = 44, 40
    for n, good in ((2, True), (16, True), (60, False)):
        px = np.arange(y * x, dtype="<u2").reshape(y, x)
        data = zlib.compress(px.tobytes() + bytes(n * px.nbytes))
        out = bytearray(b"II" + struct.pack("<HI", 42, 0)) + data
        ifd, _ = _append_ifd(out, [(256, 4, [x]), (257, 4, [y]), (258, 3, [16]), (259, 3, [8]), (262, 3, [1]), (273, 4, [8]),
                                   (278, 4, [y]), (279, 4, [len(data)])], "<")
        out[4:8] = struct.pack("<I", ifd)
        with open(path, "wb") as f:
            f.write(out)
        try:
            got = np.array_equal(cpptiff.read_tiff(path, num_threads=1), px)
        except RuntimeError:
            got = "an error"
        check(got is True if good else got == "an error",
              f"a deflate strip whose data are {n} strips longer: {got}")
    os.remove(path)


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
        child = run_child([sys.executable, "-c", code, path, tmp, "1" if have_torch else "0"], capture_output=True, text=True, timeout=900)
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
        child = run_child([sys.executable, "-c", code, tmp, "1" if have_torch else "0", os.path.dirname(os.path.abspath(__file__))],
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
        child = run_child([sys.executable, "-c", code_be, pu, os.path.join(tmp, "gpu_streams_be_w.tif")],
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
        child = run_child([sys.executable, "-c", code0, path], capture_output=True, text=True, timeout=600)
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
            child = run_child([sys.executable, "-c", code, path, str(cycles)], capture_output=True, text=True, timeout=600)
            line = [l for l in child.stdout.splitlines() if l.startswith("RESULT")]
            ok(line == ["RESULT True True True True"], f"RACE batch nocupy: a batch given no stream of PyTorch outs on two "
                                                      f"streams, without CuPy ({line or child.stderr[-600:]})")
        except subprocess.TimeoutExpired:
            ok(False, "RACE batch nocupy: a batch given no stream of PyTorch outs on two streams, without CuPy (no answer in 600 s)")
    # (this runs in a child itself, whose failures of run_child nobody else sees)
    return good and not _failures


def test_gpu_cold_reads(tmp, have_torch):
    """8 and 16 first reads into GPU memory at once, each of a file of its own: every pixel right and every call over within
    60 s, 4 rounds each. A process of its own for each count, so that the first round is its first use of the GPU; before
    each later round the library's buffers and the caches of PyTorch and CuPy are freed. Files of 96 and 8 MiB, zstd, LZW and
    uncompressed, into new CuPy arrays, CuPy arrays and PyTorch tensors, with CPPTIFF_GPU_LEND unset and 1. Needs 6 GiB of
    free GPU memory (skipped otherwise)."""
    import json
    import shutil
    import subprocess
    code = r"""
import json, os, sys, threading, time
import numpy as np, cupy, cpptiff
if sys.argv[3] == '1':
    import torch
else:
    torch = None
tmp, n = sys.argv[1], int(sys.argv[2])
def say(**r):
    print(json.dumps(r), flush=True)
    os._exit(0)
free = cupy.cuda.runtime.memGetInfo()[0]
if free < 6 << 30:
    say(skip=f'{free >> 20} MiB of GPU memory free, 6144 needed')
files = [os.path.join(tmp, f'cold_{i}.tif') for i in range(n)]
want = [np.load(f[:-4] + '.npy') for f in files]
bad, slowest, calls = [], 0.0, 0
for rnd in range(4):
    if rnd:
        cpptiff.gpu_release_buffers()
        cupy.get_default_memory_pool().free_all_blocks()
        if torch is not None:
            torch.cuda.empty_cache()
    # (which kind of memory a file goes into changes from round to round; filled with a value no file holds)
    outs = []
    for i, w in enumerate(want):
        kind = (i // 2 + rnd) % 3
        if kind == 0 or (kind == 2 and torch is None):
            outs.append(None)
        elif kind == 1:
            outs.append(cupy.full(w.shape, -1, dtype=cupy.int16))
        else:
            outs.append(torch.full(w.shape, -1, dtype=torch.int16, device='cuda'))
    got, took, go = [None] * n, [None] * n, threading.Barrier(n + 1)
    def read(i, outs=outs, got=got, took=took, go=go):
        go.wait()
        t = time.monotonic()
        try:
            if outs[i] is None:
                got[i] = cpptiff.read_tiff(files[i], gpu=True, num_threads=2)
            else:
                cpptiff.read_tiff(files[i], out=outs[i], num_threads=2)
                got[i] = outs[i]
        except BaseException as e:
            got[i] = f'{type(e).__name__}: {e}'[:200]
        took[i] = time.monotonic() - t
    threads = [threading.Thread(target=read, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    go.wait()
    end = time.monotonic() + 60
    for t in threads:
        t.join(max(0, end - time.monotonic()))
    if any(t.is_alive() for t in threads):
        say(calls=calls, slowest=60, bad=bad + [f'round {rnd}: calls of files {[i for i, t in enumerate(threads) if t.is_alive()]} not over after 60 s'])
    slowest, calls = max(slowest, max(took)), calls + n
    for i, g in enumerate(got):
        if isinstance(g, str):
            bad.append(f'round {rnd}, file {i}: {g}')
            continue
        g = cupy.asnumpy(g) if isinstance(g, cupy.ndarray) else g.cpu().numpy()
        if g.dtype != want[i].dtype or not np.array_equal(g, want[i]):
            wrong = int((g != want[i]).sum()) if g.shape == want[i].shape else 'all'
            bad.append(f'round {rnd}, file {i}: {wrong} pixels wrong, {g.dtype} {g.shape}')
    del got, outs, threads, read, g
say(calls=calls, slowest=round(slowest, 2), bad=bad)
"""
    label = "8 and 16 first GPU reads at once of different files"
    folder = os.path.join(tmp, "cold_reads")
    os.makedirs(folder)
    before, said = len(_failures), []
    try:
        for i in range(16):
            shape = (48 if i % 2 == 0 else 4, 1024, 1024)
            x = ((np.arange(np.prod(shape), dtype=np.int64) // (3 + i) + 1009 * i) % 2999).astype(np.int16).reshape(shape)
            np.save(os.path.join(folder, f"cold_{i}.npy"), x)
            cpptiff.write_tiff(os.path.join(folder, f"cold_{i}.tif"), x, ("zstd", "lzw", "none")[i // 2 % 3])
        for value in (None, '1'):
            for n in (8, 16):
                env = dict({k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_TIMEOUT')}, **BORROWS)
                if value is not None:
                    env['CPPTIFF_GPU_LEND'] = value
                name, child = f"CPPTIFF_GPU_LEND {value or 'unset'}, {n} reads", None
                try:
                    child = run_child([sys.executable, '-c', code, folder, str(n), '1' if have_torch else '0'], env=env,
                                           capture_output=True, text=True, timeout=400)
                    r = json.loads(child.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
                    check(False, f"{label}, {name}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
                    continue
                if 'skip' in r:
                    print(f"{label}  skipped: {r['skip']}")
                    return
                said.append(f"{name}: slowest call {r['slowest']} s")
                check(not r['bad'] and r['calls'] == 4 * n, f"{label}, {name}: {len(r['bad'])} calls wrong, {r['calls']} of {4 * n} over: {r['bad'][:4]}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({'; '.join(said)})")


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
    own allocation, and with room for its array only in the library's kept buffers works; at the end gpu_release_buffers() gives back everything. Skipped, with a note, with less than 6 GiB of
    the GPU free. Run with CPPTIFF_GPU_LEND=0: the library's own buffers, kept between calls, which these cases measure
    (lent, a read beside a full cache works: test_gpu_lending)."""
    import json
    import subprocess
    code = r"""
import json, os, re, sys, threading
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
# (four reads at once, as below: the driver keeps memory for each further call at work at the same time, once: 6 MiB for
# these on a B200, and none in three more rounds of the calls below)
ts = [threading.Thread(target=cpptiff.read_tiff, args=(src,), kwargs={'out': cupy.empty(SHAPE, dtype=np.uint16)}) for _ in range(4)]
for t in ts:
    t.start()
for t in ts:
    t.join()
del ts, t
# (and CuPy's and PyTorch's kernels for the fills and comparisons of cache() below: their code keeps GPU memory for good, and there
# is none left to load it in where cache() runs them)
outF = cupy.empty((SHAPE[1], SHAPE[2], SHAPE[0]), dtype=np.uint16, order='F')
for o in (out, outF):
    o[...] = 0
cupy.asnumpy(outF.T)
del outF, o
if have_torch:
    import torch
    if hasattr(torch, 'uint16'):
        o = torch.empty(SHAPE, dtype=torch.uint16, device='cuda')
        o[...] = 0
        o.cpu()
        del o
        torch.cuda.empty_cache()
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

# memory idle in CuPy's pool (and PyTorch's cache) and 2 MiB of the device free: a read into that library's memory is right with
# CPPTIFF_GPU_LEND=0, where the CPU decodes the strips and they are placed from pinned memory, and with the variable unset, where it
# borrows idle memory; the library holds no GPU buffer after either. In order='F', which the kernels have to place, too. With
# CPPTIFF_GPU_STRICT=1, which goes neither way, the error says what empties the cache, and the read works after that
from cpptiff import cpptiffwrappers as wr

def told(f):
    # What f returns, and what the library says on stderr meanwhile with CPPTIFF_GPU_PROFILE=1
    path, profile = os.path.join(tmp, 'gpu_mem_told.txt'), os.environ.get('CPPTIFF_GPU_PROFILE')
    sys.stderr.flush()
    was, to = os.dup(2), os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    os.dup2(to, 2)
    os.close(to)
    os.environ['CPPTIFF_GPU_PROFILE'] = '1'
    try:
        got = f()
    finally:
        if profile is None:
            del os.environ['CPPTIFF_GPU_PROFILE']
        else:
            os.environ['CPPTIFF_GPU_PROFILE'] = profile
        sys.stderr.flush()
        os.dup2(was, 2)
        os.close(was)
    with open(path) as q:
        return got, q.read()

def lend(value):
    # (the wrapper reads the variable, and CPPTIFF_GPU_PROFILE with it, once a process)
    if value is None:
        os.environ.pop('CPPTIFF_GPU_LEND', None)
    else:
        os.environ['CPPTIFF_GPU_LEND'] = value
    wr._lend_off = None

def cache(outs, make, empty, name):
    # outs: by order, an output of that library and what gives its data as a NumPy array in (z, y, x)
    strict, good, ways = os.environ.pop('CPPTIFF_GPU_STRICT', None), True, []
    cpptiff.gpu_release_buffers()
    big = make(int((free() - 2 * MiB) // (2 * MiB) * 2 * MiB))
    del big
    left = free()
    for order, (o, host) in outs.items():
        for value in ('0', None):
            lend(value)
            o[...] = 0
            # (a block taken as worth borrowing however many CPUs there are: GpuTiffScratch's point 13)
            if value is None:
                os.environ['CPPTIFF_GPU_TEST_FAIL'] = 'shortread:0,borrow:1'
            try:
                _, text = told(lambda: cpptiff.read_tiff(src, out=o, order=order))
                right = bool(np.array_equal(host(o), ref))
            except cpptiff.GpuError as e:
                right, text = False, str(e)[:200]
            os.environ.pop('CPPTIFF_GPU_TEST_FAIL', None)
            way = 'borrowed' if f'MiB that {name} held idle' in text else 'pinned memory' if 'placed from pinned memory' in text else 'NEITHER WAY'
            held = re.findall(r"the library's buffers: (\d+) bytes of GPU memory", text)
            # (without nvCOMP the CPU decodes the zstd strips anyway: with order='C' nothing is left to borrow memory for)
            want = ('pinned memory',) if value is not None else ('borrowed',) if nvcomp else ('borrowed', 'pinned memory')
            good = good and right and way in want and held[-1:] == ['0']
            ways.append(f"order {order}, {'unset' if value is None else value}: {'right' if right else 'WRONG ' + text[:200]}, {way}, {(held or ['?'])[-1]} bytes held")
    lend('0')
    os.environ['CPPTIFF_GPU_STRICT'] = '1'
    if nvcomp:
        try:
            good, why = read_ok() and False, 'it worked'
        except cpptiff.GpuError as e:
            good, why = sized(e, 'read') and good, str(e)[:200]
        empty()
        good = read_ok() and good
        ways.append(f'CPPTIFF_GPU_STRICT=1: {why}')
    del os.environ['CPPTIFF_GPU_STRICT']
    if strict is not None:
        os.environ['CPPTIFF_GPU_STRICT'] = strict
    reset()
    return good, f'{name}, {left >> 20} MiB free: ' + '; '.join(ways)

goods, whys = [], []
outF = cupy.empty((SHAPE[1], SHAPE[2], SHAPE[0]), dtype=np.uint16, order='F')
g, w = cache({'C': (out, cupy.asnumpy), 'F': (outF, lambda o: cupy.asnumpy(o.T).transpose(0, 2, 1))},
             lambda n: cupy.empty(n, dtype=np.uint8), lambda: cupy.get_default_memory_pool().free_all_blocks(), 'CuPy')
goods.append(g); whys.append(w)
del outF
if have_torch:
    import torch
    if hasattr(torch, 'uint16'):
        g, w = cache({'C': (torch.empty(SHAPE, dtype=torch.uint16, device='cuda'), lambda o: o.cpu().numpy())},
                     lambda n: torch.empty(n, dtype=torch.uint8, device='cuda'), torch.cuda.empty_cache, 'PyTorch')
        goods.append(g); whys.append(w)
res["the caller's cache"] = [all(goods), '; '.join(whys)]

# writes: with 0.6 of what one takes at ease, and with 4 MiB (on the host when nvCOMP compresses at ease), they work,
# keeping no more than 8 MiB; with CPPTIFF_GPU_STRICT=1 and 4 MiB a write that nvCOMP compresses fails with its sizes
# (a CPPTIFF_GPU_STRICT that the suite runs with is put aside for the write with 4 MiB, which goes to the host)
bad = []
for frac in (0.6, 0):
    strict = None if frac else os.environ.pop('CPPTIFF_GPU_STRICT', None)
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
if strict is not None:
    os.environ['CPPTIFF_GPU_STRICT'] = strict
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

# read_tiff(gpu=True) with room for its array only where the library's buffers of the read before are: they are given back
cpptiff.read_tiff(src, out=out)
blocks = fill_to(ref.nbytes // 2)
try:
    left = free()
    a = cpptiff.read_tiff(src, gpu=True)
    good, why = left < ref.nbytes and bool(np.array_equal(cupy.asnumpy(a), ref)), f'{left >> 20} MiB free before'
    del a
except Exception as e:
    good, why = False, f'{type(e).__name__}: {str(e)[:200]}'
unfill(blocks)
reset()
res['gpu=True, room in the buffers kept'] = [good, why]

reset()
f_end = free()
res['all given back'] = [abs(f_start - f_end) <= 2 * MiB, f'{(f_start - f_end) >> 20} MiB less free than at the start']
print(json.dumps(res))
"""
    label = "GPU reads and writes short of GPU memory"
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_PART_MAX_MB', 'CPPTIFF_GPU_WRITE_PART_MB',
                                                             'PYTORCH_CUDA_ALLOC_CONF')}
    env['CPPTIFF_GPU_LEND'] = '0'
    try:
        child = run_child([sys.executable, "-c", code, tmp, "1" if have_torch else "0"], env=env, capture_output=True, text=True, timeout=900)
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
                 'gpu=True', 'gpu=True, room in the buffers kept', 'all given back'):
        v = r.get(name)
        if not check(bool(v and v[0]), f"{label}: {name}: {v if v else 'not run'}"):
            print(f"  {name}: {v if v else 'not run'}")
    notes = '; '.join(f'{k}: {v[1]}' for k, v in r.items() if k in ('at ease', 'reads at once') or 'left out' in str(v[1]))
    print(f"{label} ({notes})  {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_lending(tmp, have_torch):
    """GPU reads and writes of PyTorch and CuPy memory borrow their GPU buffers from that library's allocator (a child
    process, CPPTIFF_GPU_LEND=1; cpp-zarr's test_gpu_lending on a 128 MiB zstd stack of 128 slices of 512 x 1024):
    A after reads of 128 MiB the caller gets all that was free before them but 64 MiB (PyTorch, then CuPy), and the read
    after is right; 8 a read of 64 slices with PyTorch's cache holding all but about 16 MiB of the device works, as a
    first read of its kind and with its kind seen (nvCOMP started first); 9 a tensor freed with work queued on stream s
    that writes it, then a read on s at once, 20 times: right, and the block is that tensor's memory at times; 10 a read
    whose block must be allocated while another thread holds a torch.cuda.graph capture open: the capture stays valid
    and replays right; 14 reads whose size jumps up within one size class (33 to 63 slices) are right, the jump lent
    too little once and the next lent enough, and the block comes back down within 16 calls; 15 reads on the per-thread
    default stream (handle 2) in two threads, each right after a temporary written for 50 ms on that thread's stream was
    freed: 20 of 20 right, PyTorch and CuPy lending; 16 the same on a CuPy stream given to reads into a tensor: 20 of 20;
    17 a capture begun on a read's stream while it waits in line: the read raises the wrapper's capture error, takes no
    block, and the capture replays right; 18 a read given a stream that another thread captures: GpuError, no block from
    that capture's pool, the capture replays right; 19 reads the binding refuses (an out of the wrong shape): nothing
    kept, the block given back; P7 a batch with outs on two streams (32 tensors on one, 32 CuPy arrays on another), each
    stream's temporary written for 50 ms and freed first: 20 of 20 right; P8 a big-endian CuPy out is refused before any
    block is asked for, and a big-endian CuPy write (copied into this machine's order on the GPU) is lent and reads right;
    P9 a process's first zstd read on the GPU (nvCOMP not started) beside a full PyTorch cache: "Not enough GPU memory"
    naming nvCOMP's start (it needs memory free on the device, which no block gives), and the read works after
    torch.cuda.empty_cache(); P10 PyTorch's cache asked with one call of its statistics, unflattened, none of
    memory_stats, memory_reserved and memory_allocated called; 20 strips whose zstd frames take twice what nvCOMP names, read three
    times: right, and the third makes no GPU buffer beside its block. Without nvCOMP, where these reads need less than the 64 MiB from which calls are lent,
    every call is lent. Needs CuPy and PyTorch and a GPU with 4 GiB free; skipped, with a note, otherwise."""
    import json
    import subprocess
    label = "GPU reads and writes lent GPU memory"
    if not have_torch:
        print(f"{label}  skipped (needs PyTorch with CUDA)")
        return
    code = r"""
import json, os, sys, threading, time
import numpy as np, torch, cupy, cpptiff
from cpptiff import cpptiffwrappers as wr
tmp, part = sys.argv[1], sys.argv[2]
MiB = 1 << 20
res = {}

def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]

if free() < 4 * 1024 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'}))
    sys.exit(0)
taken = []
_take = wr._Lend.take
def take(self, n, *a):
    r = _take(self, n, *a)
    taken.append((n, self.ptr if r else 0))
    return r
wr._Lend.take = take
rng = np.random.default_rng(5)
SHAPE = (128, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE) + rng.integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(tmp, f'lend_a_{part}.tif')
cpptiff.write_tiff(p, x, 'zstd')
nv, _ = cpptiff.gpu_nvcomp_version() if part != 'first' else (None, '')
if part != 'first' and nv is None:
    wr._LEND_MIN = 0
xh = x[:64]

def tout(shape):
    return torch.empty(shape, dtype=torch.uint16, device='cuda')

def back(o):
    return o.cpu().numpy() if isinstance(o, torch.Tensor) else cupy.asnumpy(o)

def reset():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cupy.get_default_memory_pool().free_all_blocks()
    cpptiff.gpu_release_buffers()

def fill_cache(leave=16 * MiB):
    blocks, step = [], 1024 * MiB
    while step:
        if free() < leave + step:
            step = step // 2 if step > 32 * MiB else 22 * MiB if step > 22 * MiB else 0
            continue
        blocks.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
    left = free()
    del blocks
    return left

if part == 'counted':
    # 20: strips whose zstd frames take twice the work memory nvCOMP names from their sizes, as levels 16 to 22 make them: a slow
    # ramp with noise in strips of 4 MiB at level 19, by the libtiff in the library. Read three times beside idle memory of
    # PyTorch's: the third borrows what the first two said they needed
    import ctypes
    lib = ctypes.CDLL(sys.modules['cpptiff.cpptiff'].__file__)
    if not hasattr(lib, 'TIFFOpen'):
        # (Windows: a library's functions are not found through the module that uses it)
        res['20 frames that take more than nvCOMP names'] = [True, 'not written: no libtiff to write level 19 with', False]
        print(json.dumps(res))
        sys.exit(0)
    tif, i32 = ctypes.c_void_p, ctypes.c_int
    lib.TIFFOpen.restype, lib.TIFFOpen.argtypes = tif, [ctypes.c_char_p, ctypes.c_char_p]
    lib.TIFFSetField.argtypes = [tif, ctypes.c_uint32]
    lib.TIFFWriteEncodedStrip.restype, lib.TIFFWriteEncodedStrip.argtypes = ctypes.c_ssize_t, [tif, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_ssize_t]
    lib.TIFFWriteDirectory.argtypes = [tif]
    lib.TIFFClose.restype, lib.TIFFClose.argtypes = None, [tif]
    q = os.path.join(tmp, 'lend_counted.tif')
    t = lib.TIFFOpen(q.encode(), b'w8')
    ramp = np.arange(4096*512)//20
    for z in range(8):
        # (width, length, bits, samples, zstd, black is zero, rows a strip, zstd's level)
        for tag, v in ((256, 512), (257, 4096), (258, 16), (277, 1), (259, 50000), (262, 1), (278, 4096), (65564, 19)):
            assert lib.TIFFSetField(t, tag, i32(v))
        page = (ramp + rng.integers(0, 16, ramp.size)).astype(np.uint16).tobytes()
        assert lib.TIFFWriteEncodedStrip(t, 0, page, len(page)) == len(page) and lib.TIFFWriteDirectory(t)
    lib.TIFFClose(t)
    truth = np.asarray(cpptiff.read_tiff(q))
    out = tout(truth.shape)
    cpptiff.read_tiff(q, out=out)
    reset()
    idle = torch.empty(1024 * MiB, dtype=torch.uint8, device='cuda')
    del idle
    good = []
    for i in range(3):
        out.zero_()
        sys.stderr.flush()
        os.write(2, f'\nREAD {i}\n'.encode())
        cpptiff.read_tiff(q, out=out)
        good.append(np.array_equal(back(out), truth))
    os.write(2, b'\nREADS DONE\n')
    res['20 frames that take more than nvCOMP names'] = [all(good), f'right {good}', nv is not None]
    print(json.dumps(res))
    sys.exit(0)

if part == 'first':
    # P9: this process's first zstd read on the GPU (nvCOMP not started), beside a full PyTorch cache
    out = tout(xh.shape)
    torch.zeros(1, device='cuda')
    left = fill_cache()
    try:
        cpptiff.read_tiff(p, [0, 64], out=out)
        e1 = 'read'
    except cpptiff.GpuError as e:
        e1 = str(e)
    torch.cuda.empty_cache()
    try:
        cpptiff.read_tiff(p, [0, 64], out=out)
        ok2 = np.array_equal(back(out), xh)
    except cpptiff.GpuError as e:
        ok2 = str(e)[:200]
    nv = cpptiff.gpu_nvcomp_version()[0]
    sized = "MiB of it for nvCOMP's start on this GPU" in e1 and 'Not enough GPU memory for this read (' in e1
    res['P9 first zstd read beside a full cache'] = [(sized or nv is None or e1 == 'read') and ok2 is True,
                                                     f'{left >> 20} MiB free: {e1[:300]}; after torch.cuda.empty_cache(): {ok2}' +
                                                     ('' if sized else ' (the start had its room: nothing to show)')]
    print(json.dumps(res))
    sys.exit(0)

# A: after reads of 128 MiB, the caller asks for all that was free before them, but 64 MiB (a read first: what the first
# one takes for good, the kernels and nvCOMP's start, is not the calls' buffers: 76 MiB on a B200)
for lib in ('torch', 'cupy'):
    out = tout(SHAPE) if lib == 'torch' else cupy.empty(SHAPE, dtype=np.uint16)
    cpptiff.read_tiff(p, out=out)
    reset()
    f0 = free()
    for _ in range(2):
        cpptiff.read_tiff(p, out=out)
    n = (f0 - 64 * MiB) // (2 * MiB) * (2 * MiB)
    try:
        big = torch.empty(n, dtype=torch.uint8, device='cuda') if lib == 'torch' else cupy.empty(n, dtype=np.uint8)
        got, why = True, f'{n >> 20} MiB'
        del big
    except (torch.OutOfMemoryError, cupy.cuda.memory.OutOfMemoryError) as e:
        got, why = False, f'{n >> 20} MiB: {type(e).__name__}: {str(e)[:160]}'
    cpptiff.read_tiff(p, out=out)
    right = np.array_equal(back(out), x)
    res[f'A {lib}'] = [got and right, why + ('' if right else '; the read after it wrong')]
    del out
    reset()

# 8: PyTorch's cache holds all but about 16 MiB of the device; a read into a tensor, first of its kind, then again
out = tout(xh.shape)
for how in ('first of its kind', 'kind seen'):
    left = fill_cache()
    try:
        cpptiff.read_tiff(p, [0, 64], out=out)
        good, why = np.array_equal(back(out), xh), f'{left >> 20} MiB free beside {torch.cuda.memory_reserved() >> 20} MiB cached'
    except cpptiff.GpuError as e:
        good, why = False, str(e)[:300]
    res[f'8 {how}'] = [good, why]
    torch.cuda.empty_cache()
reset()

# 9: a tensor freed with 0.3 s of work queued on s and more that writes it, then a read on s at once
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    out = tout(xh.shape)
cpptiff.read_tiff(p, [0, 64], out=out, stream=s)
cpptiff.read_tiff(p, [0, 64], out=out, stream=s)
s.synchronize()
hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == 'torch' and k[3] == xh.nbytes.bit_length())
cycles = int(0.3 * cupy.cuda.runtime.getDeviceProperties(torch.cuda.current_device())['clockRate'] * 1e3)
wrong, same = 0, 0
for i in range(20):
    with torch.cuda.stream(s):
        out.zero_()
        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
        torch.cuda._sleep(cycles)
        for k in range(40):
            t.fill_(k + 1)
        ptr = t.data_ptr()
        del t
    taken.clear()
    cpptiff.read_tiff(p, [0, 64], out=out, stream=s)
    s.synchronize()
    same += bool(taken) and taken[-1][1] == ptr
    wrong += not np.array_equal(back(out), xh)
res['9 stream'] = [wrong == 0 and same > 0, f'{20 - wrong} of 20 right; the block was the freed tensor\'s memory {same} times']
del out
reset()

# 10: a block allocated while another thread holds a torch.cuda.graph capture open
out = tout(xh.shape)
cpptiff.read_tiff(p, [0, 64], out=out)
cpptiff.read_tiff(p, [0, 64], out=out)
torch.cuda.synchronize()
torch.cuda.empty_cache()
started, done, cap = threading.Event(), threading.Event(), {}
def capture():
    try:
        g = torch.cuda.CUDAGraph()
        a = torch.ones(1 << 20, device='cuda')
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            b = a * 2
            started.set()
            done.wait(60)
            c = b + 1
        a.fill_(2)
        g.replay()
        torch.cuda.synchronize()
        cap['ok'] = bool((c == 5).all())
    except Exception as e:
        cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
        started.set()
th = threading.Thread(target=capture)
th.start()
started.wait(60)
taken.clear()
try:
    cpptiff.read_tiff(p, [0, 64], out=out)
    rd = True
except Exception as e:
    rd = f'{type(e).__name__}: {str(e)[:200]}'
done.set()
th.join(120)
if rd is True:
    torch.cuda.synchronize()
    rd = np.array_equal(back(out), xh)
res['10 capture'] = [rd is True and cap.get('ok') is True and bool(taken) and taken[0][1] != 0, f'read {rd}; capture {cap}; block {taken[:1]}']
del out
reset()

# 14: the size jumps up within one size class (33 to 63 slices), then down
xl, xb = x[:33], x[:63]
out, outb = tout(xl.shape), tout(xb.shape)
def timed(o, want):
    taken.clear()
    t0 = time.perf_counter()
    cpptiff.read_tiff(p, [0, want.shape[0]], out=o)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, np.array_equal(back(o), want), taken[0][0] if taken else 0
for _ in range(3):
    timed(out, xl)
low = [timed(out, xl) for _ in range(3)]
jump = timed(outb, xb)
high = [timed(outb, xb) for _ in range(3)]
key = [k for k in wr._lend_hints if k[0] == 'r' and k[1] == 'torch' and k[3] == xl.nbytes.bit_length()][0]
need_hi = wr._lend_hints[key][1]
down = [timed(out, xl) for _ in range(20)]
right = all(r[1] for r in low + [jump] + high + down)
back_at = next((i + 1 for i, r in enumerate(down) if r[2] == low[-1][2]), None)
grew = need_hi > low[-1][2]
res['14 jump'] = [right and xb.nbytes.bit_length() == xl.nbytes.bit_length() and
                  ((jump[2] < high[0][2] and high[0][2] >= need_hi and back_at is not None and back_at <= 16) or
                   (not grew and all(r[2] == low[-1][2] for r in high + down))),
                  f'lent {low[-1][2] >> 20} MiB, the jump lent {jump[2] >> 20} MiB in {1e3 * jump[0]:.1f} ms against '
                  f'{1e3 * min(r[0] for r in high):.1f} ms after it, lent {high[0][2] >> 20} MiB (it needed {need_hi >> 20}); back to '
                  f'{low[-1][2] >> 20} MiB at call {back_at}; values {"right" if right else "WRONG"}' + ('' if grew else ' (no jump)')]
del out, outb
reset()

# 15: the per-thread default stream (handle 2): two threads, each 10 times fills a temporary for about 50 ms on its own
# per-thread default stream, frees it, and reads at once on handle 2, PyTorch's and then CuPy's allocator lending; 16: a
# CuPy stream given to reads into a tensor, the same, one thread
spin = cupy.RawModule(code=r'''extern "C" __global__ void spin(unsigned long long ns, unsigned char* p, unsigned long long n){
    unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); unsigned long long t = t0;
    while(t - t0 < ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    for(unsigned long long i = threadIdx.x; i < n; i += blockDim.x) p[i] = 0x5a; }''').get_function('spin')
def slow_fill(ptr, n, h):
    spin((1,), (256,), (np.uint64(50_000_000), np.uint64(ptr), np.uint64(n)), stream=cupy.cuda.ExternalStream(h))
for lib in ('torch', 'cupy'):
    outs = [tout(xh.shape) if lib == 'torch' else cupy.empty(xh.shape, dtype=np.uint16) for _ in range(2)]
    for o in outs:
        cpptiff.read_tiff(p, [0, 64], out=o, stream=2)
        cpptiff.read_tiff(p, [0, 64], out=o, stream=2)
    torch.cuda.synchronize()
    hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == lib and k[3] == xh.nbytes.bit_length())
    counts = {'wrong': 0, 'calls': 0, 'errors': []}
    def ptds(o):
        for i in range(10):
            try:
                if lib == 'torch':
                    with torch.cuda.stream(torch.cuda.ExternalStream(2)):
                        o.zero_()
                        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
                        slow_fill(t.data_ptr(), hint, 2)
                        del t
                else:
                    with cupy.cuda.Stream.ptds:
                        o.fill(0)
                        t = cupy.empty(hint, dtype=np.uint8)
                        slow_fill(t.data.ptr, hint, 2)
                        del t
                cpptiff.read_tiff(p, [0, 64], out=o, stream=2)
                cupy.cuda.Stream.ptds.synchronize()
                good = np.array_equal(back(o), xh)
            except Exception as e:
                good = False
                counts['errors'].append(f'{type(e).__name__}: {str(e)[:120]}')
            counts['calls'] += 1
            counts['wrong'] += not good
    th = [threading.Thread(target=ptds, args=(o,)) for o in outs]
    [t.start() for t in th]; [t.join(300) for t in th]
    res[f'15 handle 2, {lib}'] = [counts['calls'] == 20 and counts['wrong'] == 0,
                                  f"{counts['calls'] - counts['wrong']} of {counts['calls']} right {counts['errors'][:2]}"]
    del outs
    reset()
cs = cupy.cuda.Stream(non_blocking=True)
out = tout(xh.shape)
for _ in range(2):
    cpptiff.read_tiff(p, [0, 64], out=out, stream=cs.ptr)
cs.synchronize()
hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == 'torch' and k[3] == xh.nbytes.bit_length())
wrong, same = 0, 0
for i in range(20):
    with torch.cuda.stream(torch.cuda.ExternalStream(cs.ptr)):
        out.zero_()
        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
        slow_fill(t.data_ptr(), hint, cs.ptr)
        ptr = t.data_ptr()
        del t
    taken.clear()
    cpptiff.read_tiff(p, [0, 64], out=out, stream=cs.ptr)
    cs.synchronize()
    same += bool(taken) and taken[-1][1] == ptr
    wrong += not np.array_equal(back(out), xh)
res['16 a CuPy stream given to reads into a tensor'] = [wrong == 0 and same > 0, f'{20 - wrong} of 20 right; the block was the freed '
                                                         f'tensor\'s memory {same} times']
del out
reset()

# P7: a batch with outs on two streams (32 tensors on a PyTorch stream, 32 CuPy arrays on a CuPy stream), each stream's
# temporary written for 50 ms and freed first, 20 times
ts1, cs1 = torch.cuda.Stream(), cupy.cuda.Stream(non_blocking=True)
x64 = x[:64]
with torch.cuda.stream(ts1):
    tb = tout((32, 512, 1024))
with cs1:
    cb = cupy.empty((32, 512, 1024), np.uint16)
reqs = [(p, [i, i + 1], tb[i:i + 1]) for i in range(32)] + [(p, [32 + i, 33 + i], cb[i:i + 1]) for i in range(32)]
with torch.cuda.stream(ts1), cs1:
    for _ in range(2):
        cpptiff.read_tiff_batch(reqs)
torch.cuda.synchronize(); cs1.synchronize()
hint = max([v[1] for k, v in wr._lend_hints.items() if k[0] == 'r'] or [64 * MiB])
wrong, errs = 0, []
for i in range(20):
    with torch.cuda.stream(ts1), cs1:
        tb.zero_()
        cb.fill(0)
        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
        slow_fill(t.data_ptr(), hint, ts1.cuda_stream)
        del t
        c = cupy.empty(hint, dtype=np.uint8)
        slow_fill(c.data.ptr, hint, cs1.ptr)
        del c
        try:
            cpptiff.read_tiff_batch(reqs)
        except Exception as e:
            errs.append(f'{type(e).__name__}: {str(e)[:120]}')
    torch.cuda.synchronize(); cs1.synchronize()
    wrong += not (np.array_equal(back(tb), x64[:32]) and np.array_equal(back(cb), x64[32:]))
res['P7 a batch of outs on two streams'] = [wrong == 0 and not errs, f'{20 - wrong} of 20 right {errs[:2]}']
del tb, cb, reqs
reset()

# 17: a capture begun on the call's stream while it waits in line: the read raises the GpuError it would have raised
# without the wait, takes no block, and the capture stays valid and replays right. (The line held by a stand-in call at its
# head, let go once the capture has begun)
out = tout(xh.shape)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(2):
        cpptiff.read_tiff(p, [0, 64], out=out)
s.synchronize()
turn = wr._lend_turn(torch.cuda.current_device())
class Holder:
    done, expires, owner = False, None, wr._lend_me()
holder = Holder()
turn.queue.append(holder)
got, cap = {}, {}
def reader():
    taken.clear()
    try:
        with torch.cuda.stream(s):
            cpptiff.read_tiff(p, [0, 64], out=out)
        got['r'] = 'read'
    except cpptiff.GpuError as e:
        got['r'] = str(e)
    got['taken'] = list(taken)
th = threading.Thread(target=reader)
th.start()
time.sleep(0.3)
g = torch.cuda.CUDAGraph()
a = torch.ones(1 << 20, device='cuda')
torch.cuda.synchronize()
lined = len(turn.queue)
try:
    with torch.cuda.graph(g, stream=s, capture_error_mode='relaxed'):
        b = a * 2
        turn.queue.remove(holder)
        turn.wake()
        th.join(60)
        c = b + 1
    a.fill_(2)
    g.replay()
    torch.cuda.synchronize()
    cap['ok'] = bool((c == 5).all())
except Exception as e:
    cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
    th.join(60)
res['17 a capture begun during a wait in line'] = [lined == 2 and "the current stream of out's library (torch)" in got.get('r', '') and
                                                   'being captured' in got.get('r', '') and not got.get('taken') and
                                                   cap.get('ok') is True, f"lined up {lined}; the read: {got.get('r', '')[:160]}; "
                                                   f"blocks {got.get('taken')}; capture {cap}"]
del out
reset()

# 18: a read given stream=S while another thread captures S (relaxed): GpuError, no block from the capture's private pool,
# and the capture replays right
out = tout(xh.shape)
S = torch.cuda.Stream()
for _ in range(2):
    cpptiff.read_tiff(p, [0, 64], out=out, stream=S)
S.synchronize()
torch.cuda.empty_cache()
started, done, cap, got = threading.Event(), threading.Event(), {}, {}
def capture_s():
    try:
        g = torch.cuda.CUDAGraph()
        a = torch.ones(1 << 20, device='cuda')
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=S, capture_error_mode='relaxed'):
            b = a * 2
            started.set()
            done.wait(60)
            c = b + 1
        a.fill_(2)
        g.replay()
        torch.cuda.synchronize()
        cap['ok'] = bool((c == 5).all())
    except Exception as e:
        cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
        started.set()
th = threading.Thread(target=capture_s)
th.start()
started.wait(60)
taken.clear()
try:
    cpptiff.read_tiff(p, [0, 64], out=out, stream=S)
    got['r'] = 'read'
except Exception as e:
    got['r'] = f'{type(e).__name__}: {str(e)[:160]}'
graph_pool = [(str(sg.get('segment_pool_id')), sg['total_size'] >> 20) for sg in torch.cuda.memory_snapshot()
              if tuple(sg.get('segment_pool_id') or (0, 0)) != (0, 0) and sg['total_size'] >= 64 * MiB]
done.set()
th.join(120)
res['18 a read given a stream another thread captures'] = [got['r'].startswith('GpuError') and 'being captured' in got['r'] and
                                                         not any(ok for _, ok in taken) and not graph_pool and cap.get('ok') is True,
                                                         f"the read: {got['r'][:120]}; blocks {taken}; big segments in a graph's pool "
                                                         f"{graph_pool}; capture {cap}"]
del out
reset()

# 19: a read the binding refuses (an out of the wrong shape) after warm lent reads: nothing kept, the block given back
out, bad = tout(xh.shape), tout((64, 64, 64))
for _ in range(2):
    cpptiff.read_tiff(p, [0, 64], out=out)
torch.cuda.synchronize()
k0, a0 = len(wr._kept_after_lost_work), torch.cuda.memory_allocated()
errs = []
for _ in range(3):
    try:
        cpptiff.read_tiff(p, [0, 64], out=bad)
    except Exception as e:
        errs.append(f'{type(e).__name__}: {str(e)[:80]}')
kept, held = len(wr._kept_after_lost_work) - k0, (torch.cuda.memory_allocated() - a0) >> 20
res['19 reads the binding refuses'] = [len(errs) == 3 and kept == 0 and held == 0, f'{errs[:1]}; {kept} kept, {held} MiB still allocated']
del out, bad
reset()

# P8: a big-endian CuPy out is refused before any block is asked for; a big-endian CuPy write is lent (the native copy
# the wrapper made) and reads right
asked = []
_admit = wr._Lend.admit
def admit(self):
    asked.append(1)
    return _admit(self)
wr._Lend.admit = admit
raw = cupy.asarray(x[:64].astype('>u2').view(np.uint8))
bigo = raw.view('>u2').reshape(xh.shape)
try:
    cpptiff.read_tiff(p, [0, 64], out=bigo)
    e8 = 'read'
except ValueError as e:
    e8 = f'ValueError: {e}'
except Exception as e:
    e8 = f'{type(e).__name__}: {e}'
refused = e8.startswith('ValueError') and not asked
q = os.path.join(tmp, 'lend_be.tif')
for _ in range(2):
    cpptiff.write_tiff(q, bigo, 'zstd')
wrote = np.array_equal(cpptiff.read_tiff(q), xh)
wr._Lend.admit = _admit
res['P8 big-endian out and write'] = [refused and wrote, f'the read: {e8[:120]} ({len(asked)} blocks asked); the write {"right" if wrote else "WRONG"}']
del raw, bigo
# P10 PyTorch's cache asked once, unflattened (no kernel): with torch.cuda.memory_stats, memory_reserved and
# memory_allocated counting their calls, _lend_cached and _lend_rooms call none of them, and give what
# memory_reserved() - memory_allocated() gave (and that plus the device's free memory)
dv = torch.cuda.current_device()
keep10 = torch.empty(3 * MiB, dtype=torch.uint8, device='cuda')
del keep10
want10 = torch.cuda.memory_reserved(dv) - torch.cuda.memory_allocated(dv)
n10 = {'memory_stats': 0, 'memory_reserved': 0, 'memory_allocated': 0}
orig10 = {k: getattr(torch.cuda, k) for k in n10}
def counting(k):
    def f(*a, **kw):
        n10[k] += 1
        return orig10[k](*a, **kw)
    return f
for k in n10:
    setattr(torch.cuda, k, counting(k))
try:
    c10 = wr._lend_cached('torch', dv)
    r10 = wr._lend_rooms(('torch',), dv).get('torch')
    f10 = torch.cuda.mem_get_info(dv)[0]
finally:
    for k in n10:
        setattr(torch.cuda, k, orig10[k])
res['P10 the cache asked once'] = [c10 == want10 and want10 > 0 and r10 == f10 + want10 and not any(n10.values()),
                                   f'cached {c10} (memory_reserved - memory_allocated {want10}), room {r10} (free {f10}), calls {n10}']
reset()
print(json.dumps(res))
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_PART_MAX_MB', 'CPPTIFF_GPU_WRITE_PART_MB',
                                                             'PYTORCH_CUDA_ALLOC_CONF')}
    env['CPPTIFF_GPU_LEND'] = '1'
    names = ['A torch', 'A cupy', '8 first of its kind', '8 kind seen', '9 stream', '10 capture', '14 jump', '15 handle 2, torch',
             '15 handle 2, cupy', '16 a CuPy stream given to reads into a tensor', 'P7 a batch of outs on two streams',
             '17 a capture begun during a wait in line', '18 a read given a stream another thread captures', '19 reads the binding refuses',
             'P8 big-endian out and write', 'P10 the cache asked once']
    r = {}
    for part in ('main', 'first', 'counted'):
        child = None
        try:
            child = run_child([sys.executable, '-c', code, tmp, part], env=dict(env, CPPTIFF_GPU_PROFILE='1') if part == 'counted' else env,
                              capture_output=True, text=True, timeout=1200)
            got = json.loads(child.stdout.strip().splitlines()[-1])
            if part == 'counted' and 'skip' not in got:
                # (the buffers the third read made beside its block, from its profile line: none)
                import re
                name20 = '20 frames that take more than nvCOMP names'
                last = child.stderr.split('READ 2\n')[-1].split('READS DONE')[0]
                own = re.findall(r'lent (\d+) MiB[^:]*: used (\d+), needed (\d+), made its own (\d+) MiB', last)
                good, why, onGpu = got[name20]
                got[name20] = [good and (not onGpu or len(own) == 1 and int(own[0][0]) > 0 and int(own[0][3]) == 0),
                               why + '; the third: ' + (f'lent {own[0][0]} MiB, needed {own[0][2]}, made its own {own[0][3]}' if own else last[-600:])]
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{label} ({part}): the child failed ({type(e).__name__}): {(child.stderr[-1500:] if child is not None else '')}")
            print(f"{label}  FAIL")
            return
        if 'skip' in got:
            print(f"{label}  skipped (needs 4 GiB of GPU memory free: {got['skip']})")
            return
        r.update(got)
    names += ['P9 first zstd read beside a full cache', '20 frames that take more than nvCOMP names']
    before = len(_failures)
    for name in names:
        v = r.get(name)
        ok = check(bool(v and v[0]), f"{label}: {name}: {v[1] if v else 'not run'}")
        print(f"  {name}: {'OK' if ok else 'FAIL'} {v[1] if v else 'not run'}"[:600])
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_lend_default(tmp, have_torch):
    """Lending off by default, on the GPU (a child process for each value of CPPTIFF_GPU_LEND and each library, PyTorch where it
    is there, and CuPy): reads and writes of 128 MiB with the variable unset or 0 ask that allocator for nothing; with
    the device full but for about 2 MiB, such a read is right beside live memory, beside 512 MiB of the device cached free by the
    allocator and beside 384 MiB left as the rest of a block in use, on the CPU where nothing is lent, which is said once; with
    CPPTIFF_GPU_STRICT=1 the last fails "Not enough GPU memory", its error ending with the hint at the variable, and with
    CPPTIFF_GPU_LEND unset or 1 it is right."""
    import json
    import subprocess
    code = r"""
import json, os, sys
import numpy as np, cupy, cpptiff
from cpptiff import cpptiffwrappers as wr
tmp, lib = sys.argv[1:]
MiB = 1 << 20
SHAPE = (128, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.int64) // 3) % 2999).astype(np.int16).reshape(SHAPE)
p = os.path.join(tmp, 'lend_default.tif')
cpptiff.write_tiff(p, x, 'zstd')
if lib == 'torch':
    import torch
    new = lambda n: torch.empty(n, dtype=torch.uint8, device='cuda')
    out = torch.empty(SHAPE, dtype=torch.int16, device='cuda')
    back = lambda: out.cpu().numpy()
    total, empty = lambda: torch.cuda.memory_stats().get('allocation.all.allocated', 0), torch.cuda.empty_cache
    sync = lambda: torch.cuda.synchronize()
else:
    pool = cupy.get_default_memory_pool()
    asked = [0]
    class Count(cupy.cuda.MemoryHook):
        name = 'count'
        def malloc_preprocess(self, **k):
            asked[0] += 1
    # (only at ease: a read with the variable unset borrows nothing beside a hook)
    counting = Count()
    counting.__enter__()
    new = lambda n: cupy.empty(n, cupy.uint8)
    out = cupy.empty(SHAPE, cupy.int16)
    back = lambda: cupy.asnumpy(out)
    total, empty = lambda: asked[0], pool.free_all_blocks
    sync = lambda: cupy.cuda.get_current_stream().synchronize()
free = lambda: cupy.cuda.Device(0).mem_info[0]
def read():
    try:
        cpptiff.read_tiff(p, out=out)
        sync()
        return 'right' if np.array_equal(back(), x) else 'WRONG'
    except Exception as e:
        return f'{type(e).__name__}: {e}'
res = {}
n0 = total()
res['at ease'] = [read(), read()]
cpptiff.write_tiff(os.path.join(tmp, 'lend_default_w.tif'), out, 'zstd')
res['asked'] = total() - n0
if lib == 'cupy':
    counting.__exit__()
cpptiff.gpu_release_buffers()
empty()
room, held, step = new(512 * MiB), [], 1 << 30
# (steps of 2 MiB at least of the driver's own: the allocators round theirs up)
from cupy.cuda import runtime
while step >= 2 * MiB:
    if free() < 2 * MiB + step:
        step //= 2
        continue
    try:
        held.append(runtime.malloc(step))
    except Exception:
        step //= 2
res['free'] = free() >> 20
res['live'] = read()
cpptiff.gpu_release_buffers()
del room
res['idle'] = read()
cpptiff.gpu_release_buffers()
part = new(128 * MiB)
res['rest'] = read()
cpptiff.gpu_release_buffers()
os.environ['CPPTIFF_GPU_STRICT'] = '1'
res['strict'] = read()
print(json.dumps(res), flush=True)
os._exit(0)
"""
    label = "which values lend, on the GPU"
    before = len(_failures)
    for lib in (('torch', 'cupy') if have_torch else ('cupy',)):
        for value in (None, '0', '1'):
            env = dict({k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_TIMEOUT', 'PYTORCH_CUDA_ALLOC_CONF')}, **BORROWS)
            if value is not None:
                env['CPPTIFF_GPU_LEND'] = value
            child = None
            try:
                child = run_child([sys.executable, '-c', code, tmp, lib], env=env, capture_output=True, text=True, timeout=600)
                r = json.loads(child.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
                check(False, f"{label}, {lib}, {value!r}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
                continue
            check(r['at ease'] == ['right', 'right'] and (r['asked'] > 0) == (value == '1'),
                  f"{label}, {lib}, CPPTIFF_GPU_LEND {value!r}: at ease {r['at ease']}, {r['asked']} requests of the allocator")
            # (with no room for its smallest part the read is made on the CPU, whatever the variable says)
            check(r['live'] == 'right',
                  f"{label}, {lib}, {value!r}, {r['free']} MiB free and live memory beside it: {r['live']}")
            check(r['idle'] == 'right',
                  f"{label}, {lib}, {value!r}, {r['free']} MiB free and 512 cached: {r['idle']}")
            check(r['rest'] == 'right' and child.stderr.count("has no room for a read's buffers") == 1,
                  f"{label}, {lib}, {value!r}, {r['free']} MiB free and 384 of a block of 512 in use: {r['rest']}; {child.stderr[-300:]}")
            hinted = r['strict'].startswith('GpuError: GPU: Not enough GPU memory for this read (') and r['strict'].endswith(cpptiffwrappers._LEND_ADVICE)
            check(r['strict'] == 'right' if value != '0' else hinted, f"{label}, {lib}, {value!r}, the same with CPPTIFF_GPU_STRICT=1: {r['strict']}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_lend_step(tmp, have_torch):
    """Why lending is off by default: a small training step (a weight of 512 MiB, its forward and backward pass) beside four
    threads that read 64 MiB zstd stacks, on a GPU filled but for 64 MiB, the step's memory in PyTorch's cache. With
    CPPTIFF_GPU_LEND unset no step is refused memory and every read is right; with 1, the control, steps are refused, as the
    reads' blocks come out of that cache. A child process for each, 2 s of steps. Needs PyTorch, nvCOMP and 6 GiB free
    (skipped otherwise)."""
    import json
    import subprocess
    code = r"""
import gc, json, os, sys, threading, time
import numpy as np, torch, cupy, cpptiff
from cupy.cuda import runtime as rt
tmp = sys.argv[1]
MiB = 1 << 20
free = lambda: rt.memGetInfo()[0]
def say(**r):
    print(json.dumps(r), flush=True)
    os._exit(0)
if free() < 6 << 30:
    say(skip=f'{free() >> 20} MiB of GPU memory free, 6144 needed')
if cpptiff.gpu_nvcomp_version()[0] is None:
    say(skip='no nvCOMP')
x = ((np.arange(64 * 512 * 1024, dtype=np.int64) // 3) % 2999).astype(np.int16).reshape(64, 512, 1024)
p = os.path.join(tmp, 'lend_step.tif')
cpptiff.write_tiff(p, x, 'zstd')
outs = [torch.empty(x.shape, dtype=torch.int16, device='cuda') for _ in range(4)]
want = torch.from_numpy(x).cuda()
w = torch.ones(128 * MiB, device='cuda', requires_grad=True)
def step():
    w.grad = None
    (w * 1.5).relu().pow(2).mean().backward()
def steps(n):
    for _ in range(n):
        step()
    w.grad = None
    torch.cuda.synchronize()
stop, go = threading.Event(), threading.Event()
warm = threading.Barrier(5)
reads, errors = [0] * 4, []
def reader(i):
    # (four reads at once, three times: with lending off the library then keeps the buffers of four)
    for _ in range(3):
        cpptiff.read_tiff(p, out=outs[i], num_threads=2)
    warm.wait()
    go.wait()
    while not stop.is_set():
        try:
            cpptiff.read_tiff(p, out=outs[i], num_threads=2)
            reads[i] += 1
        except Exception as e:
            errors.append(f'{type(e).__name__}: {e}'[:200])
threads = [threading.Thread(target=reader, args=(i,), daemon=True) for i in range(4)]
for t in threads:
    t.start()
warm.wait()
# (the cache the step's own, and the rest of the GPU taken)
gc.collect()
torch.cuda.empty_cache()
steps(2)
cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
size = 1 << 30
while size >= 2 * MiB:
    if free() < 64 * MiB + size:
        size //= 2
        continue
    try:
        rt.malloc(size)
    except rt.CUDARuntimeError:
        size //= 2
left = free()
steps(2)
go.set()
done = refused = 0
t0 = time.monotonic()
while time.monotonic() - t0 < 2 or (sum(reads) + len(errors) < 8 and time.monotonic() - t0 < 5):
    try:
        steps(1)
        done += 1
    except torch.cuda.OutOfMemoryError:
        refused += 1
        w.grad = None
stop.set()
for t in threads:
    t.join(60)
torch.cuda.synchronize()
right = all(torch.equal(o, want) for o in outs)
say(cached=cached >> 20, left=left >> 20, done=done, refused=refused, reads=sum(reads), right=right, errors=errors[:2], failed=len(errors))
"""
    label = "a training step beside four readers on a nearly full GPU"
    if not have_torch:
        print(f"{label}  skipped: no PyTorch")
        return
    before, said = len(_failures), []
    for value in (None, '1'):
        env = dict({k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_TIMEOUT', 'PYTORCH_CUDA_ALLOC_CONF')}, **BORROWS)
        if value is not None:
            env['CPPTIFF_GPU_LEND'] = value
        child = None
        try:
            child = run_child([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=120)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{label}, CPPTIFF_GPU_LEND {value!r}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            continue
        if 'skip' in r:
            print(f"{label}  skipped: {r['skip']}")
            return
        said.append(f"CPPTIFF_GPU_LEND {value or 'unset'}: {r['refused']} of {r['refused'] + r['done']} steps refused, {r['reads']} reads")
        if value is None:
            check(r['refused'] == 0 and r['done'] > 0 and r['reads'] > 0 and not r['failed'] and r['right'], f"{label}, CPPTIFF_GPU_LEND unset: {r}")
        else:
            check(r['refused'] > 0, f"{label}, CPPTIFF_GPU_LEND=1: no step refused, so that the case shows nothing: {r}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({'; '.join(said)})")


def test_gpu_behind_caller(tmp, have_torch):
    """A read into, and a write of, an array that work queued on the caller's stream still writes, on a GPU filled but for 24 MiB
    with 200 MiB idle in PyTorch's cache: the read borrows those, whose bytes that work writes too, and goes through pinned memory
    in pieces, and what it queues first must wait for that work as well as what it queues last (once it did not: every value
    wrong, and no error). A child process, about 1 s of GPU work in all; needs PyTorch and 4 GiB free (skipped otherwise)."""
    import json
    import subprocess
    code = r"""
import json, os, sys, tempfile, time
import numpy as np, torch, cpptiff
tmp, MiB = sys.argv[1], 1 << 20
free = lambda: torch.cuda.mem_get_info()[0]
if free() < 4 << 30:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free, 4096 needed'}))
    sys.exit()
i = np.arange(80 * 512 * 1024, dtype=np.uint64)
x = (((i // 3 + i % 13) * 2654435761 & 0xffffffff) >> 20).astype(np.uint16).reshape(80, 512, 1024)
p, w = os.path.join(tmp, 'behind.tif'), os.path.join(tmp, 'behind_w.tif')
cpptiff.write_tiff(p, x, 'lzw')
s = torch.cuda.Stream()
torch.cuda.set_stream(s)
m = torch.rand(4096, 4096, device='cuda')
r = torch.empty_like(m)
def kernels(n):
    for _ in range(n):
        torch.matmul(m, m, out=r)
kernels(2)
s.synchronize()
t = time.monotonic()
kernels(10)
s.synchronize()
n = max(2, min(2000, int(5 / (time.monotonic() - t))))      # (half a second of them)
want = torch.from_numpy(x).cuda()
a = torch.empty_like(want)
def read():
    cpptiff.read_tiff(p, out=a, num_threads=2)
def write():
    cpptiff.write_tiff(w, a, 'lzw', num_threads=2)
read()
write()
# (PyTorch loads a kernel at its first use, which takes GPU memory: each before the GPU is filled)
a.zero_()
a.fill_(7)
torch.empty(8, dtype=torch.uint8, device='cuda').fill_(9)
cpptiff.gpu_release_buffers()
torch.cuda.empty_cache()
idle = lambda: torch.empty(200 * MiB, dtype=torch.uint8, device='cuda')
block = idle()
hold = torch.empty((free() // MiB - 24) // 2 * 2 * MiB, dtype=torch.uint8, device='cuda')
del block
res = {'free': free() >> 20}
# (the GPU decodes the read's strips, however many CPUs there are, and borrows for LZW as for zstd: this needs no nvCOMP then)
os.environ['CPPTIFF_GPU_TEST_FAIL'] = 'shortread:0,lzwborrows:0,borrow:1'
for name, call in (('read', read), ('write', write)):
    # (once with nothing ahead: what a first call makes may wait for the GPU by itself)
    a.copy_(want)
    call()
    a.zero_()
    s.synchronize()
    block = idle()
    kernels(n)
    a.copy_(want) if name == 'write' else a.fill_(7)
    block.fill_(9)
    del block
    ahead = not s.query()
    with tempfile.TemporaryFile() as f:
        # (the read's profile line says whether it went in pieces)
        os.environ['CPPTIFF_GPU_PROFILE'] = '1'
        was = os.dup(2)
        os.dup2(f.fileno(), 2)
        try:
            call()
        finally:
            os.dup2(was, 2)
            os.close(was)
        f.seek(0)
        said = f.read().decode(errors='replace')
    s.synchronize()
    got = a.cpu().numpy() if name == 'read' else cpptiff.read_tiff(w)
    res[name] = {'ahead': ahead, 'wrong': int((got != x).sum()), 'pieces': 'through pinned memory in' in said}
print(json.dumps(res))
"""
    label = "a read in pieces and a write behind the caller's own GPU work"
    if not have_torch:
        print(f"{label}  skipped: no PyTorch")
        return
    before, child, r = len(_failures), None, {}
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'PYTORCH_CUDA_ALLOC_CONF'}
    env.update(BORROWS)
    try:
        child = run_child([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=120)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        check(False, f"{label}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
        return
    if 'skip' in r:
        print(f"{label}  skipped: {r['skip']}")
        return
    check(r['read']['ahead'] and r['write']['ahead'], f"{label}: the caller's work had ended before the call, so that the case shows nothing: {r}")
    check(r['read']['pieces'], f"{label}: the read did not go in pieces, so that the case shows nothing: {r}")
    check(not r['read']['wrong'] and not r['write']['wrong'], f"{label}: WRONG values: {r}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({r['free']} MiB free)")


def test_gpu_borrowed_back(tmp, have_torch):
    """With CPPTIFF_GPU_LEND not set, what reads borrow of PyTorch's and of CuPy's idle memory is all back: on a GPU filled but for 40 MiB, with 512 MiB idle
    in the allocator's cache, 30 reads of 128 MiB of zstd leave torch.cuda.memory_allocated() and the CuPy pool's used_bytes() what they were, to the byte, and,
    once gpu_release_buffers() has run before and after them, the GPU's free memory too. A child process for each allocator, as the library decides by itself
    (where that is to borrow for none of the reads, the check says "not judged") and with borrowing switched on (CPPTIFF_GPU_TEST_FAIL=borrow:1). Needs CuPy,
    PyTorch for its own, nvCOMP and 3 GiB free (skipped otherwise)."""
    import json
    import subprocess
    code = r"""
import json, os, sys, tempfile
import numpy as np, cupy, cpptiff
tmp, lib, MiB = sys.argv[1], sys.argv[2], 1 << 20
torch = __import__('torch') if lib == 'PyTorch' else None
runtime, pool = cupy.cuda.runtime, cupy.get_default_memory_pool()
free = lambda: runtime.memGetInfo()[0]
if cpptiff.gpu_nvcomp_version()[0] is None or free() < 3 << 30:
    print(json.dumps({'skip': f'no nvCOMP, or less than 3 GiB of GPU memory free ({free() >> 20} MiB)'}))
    sys.exit()
x = ((np.arange(128 * 512 * 1024, dtype=np.int64) // 3) % 2999).astype(np.int16).reshape(128, 512, 1024)
p = os.path.join(tmp, 'borrowed_back.tif')
cpptiff.write_tiff(p, x, 'zstd')
new = (lambda n: torch.empty(n, dtype=torch.uint8, device='cuda')) if torch else (lambda n: cupy.empty(n, np.uint8))
out = torch.empty(x.shape, dtype=torch.int16, device='cuda') if torch else cupy.empty(x.shape, np.int16)
value = lambda: out.cpu().numpy() if torch else cupy.asnumpy(out)
used = lambda: [torch.cuda.memory_allocated() if torch else 0, pool.used_bytes()]
def settled():
    cpptiff.gpu_release_buffers()
    return free()
# (with room: nvCOMP starts, and what the allocators and CUDA make once is made)
for i in range(3):
    cpptiff.read_tiff(p, out=out)
    right = np.array_equal(value(), x)
settled()
idle = new(512 * MiB)
hold = [runtime.malloc((free() - 40 * MiB) // (2 * MiB) * 2 * MiB)]
del idle
os.environ['CPPTIFF_GPU_PROFILE'] = '1'
def reads(n):
    with tempfile.TemporaryFile() as f:
        was = os.dup(2)
        os.dup2(f.fileno(), 2)
        try:
            for i in range(n):
                cpptiff.read_tiff(p, out=out)
        finally:
            os.dup2(was, 2)
            os.close(was)
        f.seek(0)
        return f.read().decode(errors='replace').count('borrowed: yes')
# (from before the first read that borrows on: a block that only that one kept would else be in both)
before = used(), settled()
lent = reads(30)
after = used(), settled()
print(json.dumps({'before': before, 'after': after, 'lent': lent, 'right': bool(right and np.array_equal(value(), x))}), flush=True)
os._exit(0)
"""
    label = "what reads borrowed is back"
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'PYTORCH_CUDA_ALLOC_CONF'}
    for lib in ('PyTorch', 'CuPy') if have_torch else ('CuPy',):
        for more in ({}, BORROWS):
            name, child = f"{label}, {lib}, {'borrowing switched on' if more else 'nothing set'}", None
            try:
                child = run_child([sys.executable, '-c', code, tmp, lib], env=dict(env, **more), capture_output=True, text=True, timeout=300)
                r = json.loads(child.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
                check(False, f"{name}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
                continue
            if 'skip' in r:
                print(f"{name}  skipped: {r['skip']}")
                continue
            said = f"{r['lent']} of 30 reads borrowed; in use of PyTorch's and CuPy's memory, and free on the GPU, before {r['before']}, after {r['after']}"
            ok = check(r['right'] and r['before'] == r['after'], f"{name}: values right {r['right']}; {said}")
            print(f"{name}  {'FAIL' if not ok else 'OK' if r['lent'] else 'not judged: no read borrowed'} ({said})")


# (the program of test_gpu_never: <folder> <steps> <seed>)
NEVER = r"""
import json, os, random, re, sys, tempfile, time, zlib
import numpy as np, torch, cupy, cpptiff
tmp, steps, MiB = sys.argv[1], int(sys.argv[2]), 1 << 20
free = lambda: torch.cuda.mem_get_info()[0]
last, queries = [0], [0]
def asked(m):
    # (the free-memory queries of this step, not all so far: one more in one step is that step's only)
    n = int(m[1]) - queries[0]
    queries[0] += n
    return f'{n} free-memory queries'
def threads():
    # (one that has been joined can still be listed for a moment: one more than after the last step is counted once it has had 0.2 s)
    for k in range(200):
        n = len(os.listdir('/proc/self/task'))
        if n <= last[0]:
            break
        time.sleep(0.001)
    last[0] = n
    return n
if free() < 2560 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free, 2560 needed'}))
    sys.exit()
runtime, pool = cupy.cuda.runtime, cupy.get_default_memory_pool()
files = [(os.path.join(tmp, f'never_{codec}{z}.tif'), z) for codec in ('zstd', 'lzw', 'none') for z in (8, 100)]
outs = {}
for z in (8, 100):
    outs[z] = (torch.empty((z, 512, 1024), dtype=torch.int16, device='cuda'), cupy.empty((z, 512, 1024), np.int16))
filler = runtime.malloc((free() - 1600 * MiB) // (2 * MiB) * 2 * MiB) if free() > 1700 * MiB else 0
g, hold, log = random.Random(int(sys.argv[3])), 0, []
os.environ['CPPTIFF_GPU_PROFILE'] = '1'
f = tempfile.TemporaryFile()
was = os.dup(2)
os.dup2(f.fileno(), 2)
for i in range(steps):
    cap, new, kind, strict, (p, z), cp, gone = (g.choice((0, 2, 8, 20, 40, 90, 200, 900)), g.random() < 0.7, g.random(), g.random() < 0.2, g.choice(files), g.random() < 0.5,
                                                g.random() < 0.05)
    if new:
        if hold:
            runtime.free(hold)
        hold = 0
        # (what each allocator then has idle)
        a, b = torch.empty(300 * MiB, dtype=torch.uint8, device='cuda'), cupy.empty(300 * MiB, np.uint8)
        del a, b
        n = (free() - cap * MiB) // (2 * MiB) * 2 * MiB
        if n > 0:
            try:
                hold = runtime.malloc(n)
            except Exception:
                hold = 0
    os.environ['CPPTIFF_GPU_STRICT'] = '1' if strict else '0'
    out = outs[z][cp]
    got = 'right'
    try:
        if kind < 0.05:
            cpptiff.gpu_release_buffers()
        elif kind < 0.1:
            cpptiff.write_tiff(os.path.join(tmp, f'never_w_{os.getpid()}.tif'), outs[8][cp], g.choice(('none', 'zstd')))
        else:
            out[...] = 1
            cpptiff.read_tiff(p + ('x' if gone else ''), out=out, num_threads=2)
            got = zlib.crc32((cupy.asnumpy(out) if cp else out.cpu().numpy()).tobytes())
    except Exception as e:
        got = f'{type(e).__name__}: {e}'.replace(str(os.getpid()), 'PID')
    f.seek(0)
    said = f.read().decode(errors='replace')
    f.seek(0)
    f.truncate()
    said = re.sub(r'(\d+) free-memory queries so far', asked, said)
    said = re.sub(r'free memory (\d+) bytes', lambda m: f'free memory {int(m[1]) // (2 * MiB)} blocks', said)
    log.append([i, [os.path.basename(p), cp, cap, strict], got, free() // (2 * MiB), torch.cuda.memory_reserved(), torch.cuda.memory_allocated(), pool.total_bytes(), pool.used_bytes(),
                threads(), re.sub(r'[0-9.]+ s\b|, thread \d+', '', said).replace(str(os.getpid()), 'PID')])
    # (for a second after a call found no room for nvCOMP's start, the next ones do not look again: none begins within it, however slow the machine)
    if any(w in said + str(got) for w in ("start short of GPU memory", "zstd strips compressed on the host", "too short for nvCOMP's start")):
        time.sleep(1.1)
os.dup2(was, 2)
print(json.dumps({'log': log}), flush=True)
os._exit(0)
"""
NEVER_WAYS = (('borrow:0', {'CPPTIFF_GPU_TEST_FAIL': 'borrow:0'}), ('0', {'CPPTIFF_GPU_LEND': '0'}))


def never_files(tmp):
    for codec in ('zstd', 'lzw', 'none'):
        for z in (8, 100):
            i = np.arange(z * 512 * 1024, dtype=np.uint64)
            cpptiff.write_tiff(os.path.join(tmp, f'never_{codec}{z}.tif'), ((i // 3 + i % 13) * 2654435761 % 4001).astype(np.int16).reshape(z, 512, 1024), codec)


def never_log(tmp, seed, more):
    """What one child leaves after each step, or {'skip': why} or {'failed': why}."""
    import json
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'PYTORCH_CUDA_ALLOC_CONF'}
    child = None
    try:
        child = run_child([sys.executable, '-c', NEVER, tmp, '200', str(seed)], env=dict(env, **more), capture_output=True, text=True, timeout=600)
        return json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        return {'failed': f"{type(e).__name__}: {(child.stderr[-800:] if child is not None else '')}"}


def never_apart(first, second):
    """Two pairs of logs of equal children: the steps in which each pair agrees, and those of them where the pairs differ."""
    judged = [i for i in range(min(map(len, first + second))) if first[0][i] == first[1][i] and second[0][i] == second[1][i]]
    return judged, [i for i in judged if first[0][i] != second[0][i]]


def test_gpu_never(tmp, have_torch, seed=5, ways=NEVER_WAYS, borrows=True):
    """With CPPTIFF_GPU_LEND not set and the library's switch at never (borrow:0) a program goes as with 0, step for step: 200 steps
    made at random (reads into PyTorch tensors and CuPy arrays, some of a file that is not there and some that
    CPPTIFF_GPU_STRICT=1 makes fail, with the GPU filled down to nothing free and 300 MiB idle in each allocator's cache; writes; releases), by two
    processes for each: the same results, error texts, values, free GPU memory, memory that the allocators hold, host threads, and lines on stderr but for
    the times, those of CPPTIFF_GPU_PROFILE with the library's pinned bytes and each step's free-memory queries among them. Two processes that do the same
    can differ: 64 KiB of the GPU's free memory come and go by themselves, and the library sizes its buffers by what is free. So the free memory is counted
    in the blocks of 2 MiB that a GPU gives, and a step is compared where the two processes of each way agree: 150 steps at least, or the test fails for that.
    On a failure all logs go to test_gpu_never.json in the working directory. And with borrowing switched on
    (CPPTIFF_GPU_TEST_FAIL=borrow:1) the same program borrows. Needs PyTorch and CuPy and 2.5 GiB free (skipped otherwise)."""
    import json
    label = f"with the library's switch at never as with CPPTIFF_GPU_LEND=0{'' if seed == 5 else f', seed {seed}'}"
    if not have_torch:
        print(f"{label}  skipped: no PyTorch")
        return
    before, logs = len(_failures), {}
    never_files(tmp)
    for k, more in [(f'{name} {n}', more) for n in (1, 2) for name, more in ways] + [('borrow:1', BORROWS)] * borrows:
        r = never_log(tmp, seed, more)
        if 'skip' in r:
            print(f"{label}  skipped: {r['skip']}")
            return
        check('failed' not in r, f"{label}, {k}: the child failed ({r.get('failed')})")
        if 'failed' in r:
            return
        logs[k] = r['log']
    a, b = ([logs[f'{name} {n}'] for n in (1, 2)] for name, _ in ways)
    judged, apart = never_apart(a, b)
    check(all(len(x) == 200 for x in logs.values()), f"{label}: {[len(x) for x in logs.values()]} steps, not 200 each")
    check(not apart, f"{label}: {len(apart)} of {len(judged)} steps compared leave something else, the first: {[(a[0][i], b[0][i]) for i in apart[:1]]}")
    check(len(judged) >= 150, f"{label}: only {len(judged)} of 200 steps could be compared: in the others two processes that do the same differ")
    short, failed = (sum(w in str(x[k]) for x in b[0]) for w, k in (('short: yes', 9), ('Error', 2)))
    borrowed = sum('borrowed: yes' in x[9] for x in logs.get('borrow:1', []))
    said = sum('borrowed: yes' in x[9] for x in a[0] + a[1] + b[0] + b[1])
    check(not said, f"{label}: {said} reads say that they borrowed")
    check(not borrows or (short >= 20 and failed >= 5 and borrowed >= 3), f"{label}: the program shows too little: {short} reads short, {failed} failed, {borrowed} borrow with borrowing switched on")
    if len(_failures) != before:
        path = os.path.abspath('test_gpu_never.json')
        with open(path, 'w') as f:
            json.dump(logs, f)
        print(f"  the logs of its {len(logs)} processes: {path}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({len(judged)} of 200 steps compared, {short} reads short of memory, {failed} failed; {borrowed} borrow with borrowing switched on)")


def test_gpu_lending_contexts(tmp, have_torch):
    """GPU memory known only by its __cuda_array_interface__ in a CUDA context of its own (not the device's primary one,
    where PyTorch's allocator gives its memory), a child process: reads into it are right before any call has lent on that
    GPU, after PyTorch has lent there (a block of PyTorch's, which the library refuses before it queues anything: the read
    runs on the library's own buffers, at most once taken), and again; reads into interface-only memory of the primary
    context are still lent. CuPy lending managed memory (its pool on malloc_managed): reads into CuPy arrays are right. A
    small read into memory of another context, short of memory, run once more with a block of PyTorch's, which the
    library refuses: it fails with the memory error, not "(GpuTiffScratch)" (S3). Needs PyTorch (and CuPy); skipped, with a
    note, otherwise."""
    import json
    import subprocess
    label = "GPU reads into memory of another CUDA context"
    if not have_torch:
        print(f"{label}  skipped (needs PyTorch with CUDA)")
        return
    code = r"""
import ctypes, json, os, re, sys
import numpy as np, torch, cpptiff
from cpptiff import cpptiffwrappers as wr
d, mode = sys.argv[1], sys.argv[2]
MiB = 1 << 20
SHAPE = (64, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE) + np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(d, f'ctx_{mode}.tif')
cpptiff.write_tiff(p, x, 'zstd')
taken = []
_take = wr._Lend.take
def take(self, n, *a):
    r = _take(self, n, *a)
    taken.append((n >> 20, bool(r), getattr(self, 'frm', None)))
    return r
wr._Lend.take = take
def ck(r, what):
    if r:
        raise SystemExit(f'{what} failed: {r}')
res = []
if mode == 'contexts':
    torch.zeros(1, device='cuda')
    cu = ctypes.CDLL('libcuda.so.1')
    ctx, ptr, popped = ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_void_p()
    nb = int(np.prod(SHAPE)) * 2
    ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0), 'cuCtxCreate')
    ck(cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nb)), 'cuMemAlloc')
    ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
    class Mem:
        def __init__(self, ptr, shape):
            self.__cuda_array_interface__ = {'shape': shape, 'typestr': '<u2', 'data': (ptr, False), 'version': 3, 'strides': None}
    def back():
        out = np.empty(SHAPE, dtype=np.uint16)
        ck(cu.cuCtxPushCurrent_v2(ctx), 'cuCtxPushCurrent')
        ck(cu.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), ptr, ctypes.c_size_t(nb)), 'cuMemcpyDtoH')
        ck(cu.cuMemsetD8_v2(ptr, ctypes.c_ubyte(0), ctypes.c_size_t(nb)), 'cuMemsetD8')
        ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
        return out
    def read(label):
        taken.clear()
        try:
            cpptiff.read_tiff(p, out=Mem(ptr.value, SHAPE))
            ok = np.array_equal(back(), x)
            why = 'values right' if ok else 'VALUES WRONG'
        except Exception as e:
            ok, why = False, f'{type(e).__name__}: {str(e)[:300]}'
        res.append([label, ok, f'asked of the allocators {taken}; {why}'])
        return ok
    read('X1 other context, before any lent call (PyTorch holds memory on the GPU)')
    read('X1b the same again')
    t = torch.empty(SHAPE, dtype=torch.uint16, device='cuda')
    for i in range(3):
        cpptiff.read_tiff(p, out=t)
    torch.cuda.synchronize()
    tright = bool(np.array_equal(t.cpu().numpy(), x))
    read('X2 other context, after PyTorch has lent')
    read('X3 the same again')
    class Cai:
        def __init__(self, t):
            self.t = t
            self.__cuda_array_interface__ = dict(t.__cuda_array_interface__)
    taken.clear()
    t.zero_()
    cpptiff.read_tiff(p, out=Cai(t))
    torch.cuda.synchronize()
    ok = bool(np.array_equal(t.cpu().numpy(), x)) and tright
    res.append(['X4 interface-only memory of the primary context, lent', ok and any(g for _, g, _ in taken), f'asked of the allocators {taken}'])
    refused = sum(1 for l in res[:4] for _ in re.findall(r'True', l[2]))
    res.append(['at most one block taken for memory of the other context', refused <= 1, f'{refused}'])
elif mode == 'managed':
    import cupy
    out = cupy.empty(SHAPE, dtype=np.uint16)
    pool = cupy.cuda.MemoryPool(cupy.cuda.malloc_managed)
    cupy.cuda.set_allocator(pool.malloc)
    errs, right = [], 0
    for i in range(4):
        out.fill(0)
        try:
            cpptiff.read_tiff(p, out=out)
            right += bool(np.array_equal(cupy.asnumpy(out), x))
        except Exception as e:
            errs.append(f'{type(e).__name__}: {str(e)[:200]}')
    res.append(['CuPy lending managed memory: reads into CuPy arrays', right == 4 and not errs, f'{right} of 4 right {errs[:2]}; taken {taken}'])
else:
    cu = ctypes.CDLL('libcuda.so.1')
    torch.zeros(1, device='cuda')
    small = (1, 512, 1024)
    nb = 512 * 1024 * 2
    ctx, ptr, popped = ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_void_p()
    ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0), 'cuCtxCreate')
    ck(cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nb)), 'cuMemAlloc')
    ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
    class Mem:
        def __init__(self):
            self.__cuda_array_interface__ = {'shape': small, 'typestr': '<u2', 'data': (ptr.value, False), 'version': 3, 'strides': None}
    # (PyTorch lends on the GPU; the small reads' kind learnt, never lent a block)
    t = torch.empty(SHAPE, dtype=torch.uint16, device='cuda')
    for _ in range(3):
        cpptiff.read_tiff(p, out=t)
    for _ in range(3):
        cpptiff.read_tiff(p, [0, 1], out=Mem())
    torch.cuda.synchronize()
    del t
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
    # (PyTorch's cache holds 256 MiB; the device's free memory 2 MiB)
    room = torch.empty(256 * MiB, dtype=torch.uint8, device='cuda')
    held, step = [], 1 << 30
    while step >= MiB:
        if torch.cuda.mem_get_info()[0] < 2 * MiB + step:
            step //= 2
            continue
        try:
            held.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
        except Exception:
            step //= 2
    del room
    taken.clear()
    try:
        cpptiff.read_tiff(p, [0, 1], out=Mem())
        got = 'read'
    except Exception as e:
        got = f'{type(e).__name__}: {str(e)[:300]}'
    del held
    res.append(['S3 a small read into memory of another context, short of memory, run once more',
                '(GpuTiffScratch)' not in got and (got == 'read' or 'Not enough GPU memory' in got), f'{got}; taken {taken}'])
print(json.dumps(res), flush=True)
os._exit(0)
"""
    env = dict(os.environ, CPPTIFF_GPU_LEND='1')
    before = len(_failures)
    for mode in ('contexts', 'managed', 'refused'):
        child = None
        try:
            child = run_child([sys.executable, '-c', code, tmp, mode], env=env, capture_output=True, text=True, timeout=600)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            r = [[mode, False, f'the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else "")}']]
        for name, ok, why in r:
            check(ok, f"{label}: {name}: {why}")
            print(f"  {name}: {'OK' if ok else 'FAIL'} {why}"[:500])
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'}")


def test_gpu_nvcomp_start(tmp, have_torch):
    """nvCOMP's start short of GPU memory, child processes with nvCOMP and PyTorch (skipped, with a note, otherwise, and
    with CPPTIFF_NVCOMP=0); no kernel is run before the reads (torch.empty only), so that nothing has enlarged the
    context's kernel memory. PyTorch's cache filled until about 25 MiB of the GPU are free, then the process's first zstd
    read into a tensor: the library asks once for the cache back (the give-back), the wrapper makes PyTorch give it back
    (num_ooms up by one) and calls once more: right and nvCOMP's at the first read, no error raised, the GPU in
    _lend_gave_back (P9b). The same with 80 MiB free (the start's room, not the read's buffers: the sized error, the run
    once more, then the give-back if still short): right and nvCOMP's. The same with live tensors holding the device: right,
    decoded on the CPU, the note once; a second read within the second asks the driver nothing more and gives nothing back
    (num_ooms unchanged); after the tensors are freed and 1.1 s: right, nvCOMP's (P9). Two GPUs (else skipped): a read on
    GPU 1 short of the start's room while a read's work on GPU 0 is set aside behind a spinning kernel: the CPU route at
    once, nothing given back, num_ooms of GPU 1 unchanged (P9c); with CPPTIFF_GPU_STRICT=1 the error, or, where it lends,
    GPU 1's cache given back all the same and nvCOMP's: in every case it ends while the kernel on GPU 0 still spins. A kind
    found small on LZW reads at ease, then the cache filled: the first zstd read of that kind, a small call (the library's
    slots), is given back too, and nvCOMP's (Y2).
    Two GPUs (else skipped): a kind found small on GPU 0, where PyTorch then caches nothing, and PyTorch's cache on GPU 1
    filled: the first zstd read of that kind on GPU 1 is given back there, and nvCOMP's. PyTorch's cache filled, a read of too
    few strips for its 3 threads to be worth it: on the CPU in one call, the cache untouched; then on 2: given back.
    All of it with CPPTIFF_GPU_LEND=1, and with the variable unset, where nothing is lent or given back."""
    import json
    import subprocess
    label = "nvCOMP's start short of GPU memory"
    if not have_torch:
        print(f"{label}  skipped (needs PyTorch with CUDA)")
        return
    if os.environ.get('CPPTIFF_NVCOMP') == '0' or cpptiff.gpu_nvcomp_version()[0] is None:
        print(f"{label}  skipped (needs nvCOMP)")
        return
    code = r"""
import json, os, re, sys, time
import numpy as np, torch, cpptiff
from cpptiff import cpptiffwrappers as wr
d, mode = sys.argv[1], sys.argv[2]
MiB = 1 << 20
SHAPE = (16, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(SHAPE)
p = os.path.join(d, f'nvstart_{mode}.tif')
cpptiff.write_tiff(p, x, 'zstd')
if mode in ('smallkind', 'smallgpu1'):
    # (Y2: the kind found small on LZW reads of the same size at ease, before the cache is filled)
    pl = os.path.join(d, 'nvstart_lzw.tif')
    cpptiff.write_tiff(pl, x, 'lzw')
dev = 1 if mode in ('twogpu', 'smallgpu1') else 0
res = {}
if dev == 1 and torch.cuda.device_count() < 2:
    print(json.dumps({'skipped': 'one GPU'}), flush=True)
    os._exit(0)
if mode == 'smallgpu1':
    # (the kind found small on GPU 0, where PyTorch is then left with nothing cached and no answer kept)
    out0 = torch.empty(SHAPE, dtype=torch.int16, device='cuda:0')
    for _ in range(3):
        cpptiff.read_tiff(pl, out=out0)
    torch.cuda.synchronize(0)
    # (the tensor let go first: with expandable segments the rest of its last 20 MiB page would stay cached)
    del out0
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
    wr._lend_nothing.clear()
    res['small kind'] = any(k[0] == 'r' for k in wr._lend_small)
    res['cached on GPU 0'] = wr._lend_cached_known('torch', 0)
if mode == 'twogpu':
    import cupy
    # (GPU 0: a read's work set aside behind a kernel that spins for 20 s)
    sms = cupy.cuda.Device(0).attributes['MultiProcessorCount']
    spin = cupy.RawKernel(r'''
extern "C" __global__ void spin(unsigned long long ns){
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while(t - t0 < ns);
}''', 'spin')
    with cupy.cuda.Device(0):
        o0 = cupy.empty(SHAPE, cupy.int16)
        cpptiff.read_tiff(p, out=o0)
        s0 = cupy.cuda.Stream(non_blocking=True)
        with s0:
            spin((sms * 32,), (64,), (np.uint64(20 * 10**9),))
        time.sleep(0.3)
        os.environ['CPPTIFF_GPU_TIMEOUT'] = '0.000001'
        try:
            cpptiff.read_tiff(p, out=o0)
            res['set aside'] = 'it worked'
        except Exception as e:
            res['set aside'] = str(e)[:120]
        del os.environ['CPPTIFF_GPU_TIMEOUT']
out = torch.empty(SHAPE, dtype=torch.int16, device=f'cuda:{dev}')
if mode == 'smallkind':
    for _ in range(3):
        cpptiff.read_tiff(pl, out=out)
    torch.cuda.synchronize(dev)
    res['small kind'] = any(k[0] == 'r' for k in wr._lend_small)
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
want = 80 * MiB if mode == 'cache80' else 25 * MiB
if mode == 'live25':
    # (short of the start, 16 MiB and 0.5 a multiprocessor, but with room for the read's own buffers when it decodes on the
    # host, 27 MiB at the most seen: with less it makes room and cuts its parts, and asks the driver as it does so: 4 times
    # more with 24 MiB free on an RTX 6000 Ada. No exact figure: an A100 with as much free once asked no more than allowed)
    want = min(40 * MiB, (12 + torch.cuda.get_device_properties(dev).multi_processor_count // 2) * MiB)
# (steps of 16 MiB at least: PyTorch rounds smaller requests up to segments of 20 MiB, and with expandable segments it takes
# whole 20 MiB of the device for any: 64 MiB took 80. So PyTorch leaves 40 MiB more than wanted, and raw allocations of
# 2 MiB take the rest: the level is the one wanted on every GPU and with either kind of segments)
held, step = [], 256 * MiB
while step >= 16 * MiB:
    free = torch.cuda.mem_get_info(dev)[0]
    if free - step < want + 40 * MiB:
        step //= 2
        continue
    try:
        held.append(torch.empty(step, dtype=torch.uint8, device=f'cuda:{dev}'))
    except Exception:
        step //= 2
if mode == 'live25':
    # (what PyTorch took beyond the tensors asked for is no cache here: made tensors too. With a third argument the caller's
    # own code fills a cache before each of the two reads: a tensor of that many KiB let go, whose 2 MiB PyTorch keeps, and
    # the wrapper asks afresh what is cached, as it does after a second)
    for _ in range(8):
        n = wr._lend_cached_known('torch', dev)
        if n:
            held.append(torch.empty(n, dtype=torch.uint8, device=f'cuda:{dev}'))
def fill_cache():
    if len(sys.argv) > 3:
        torch.empty(int(sys.argv[3]) << 10, dtype=torch.uint8, device=f'cuda:{dev}')
        wr._lend_nothing.pop(dev, None)
fill_cache()
import ctypes
cuda = ctypes.CDLL('libcuda.so.1')
with torch.cuda.device(dev):
    while torch.cuda.mem_get_info(dev)[0] - 2 * MiB >= want and not cuda.cuMemAlloc_v2(ctypes.byref(ctypes.c_uint64()), ctypes.c_size_t(2 * MiB)):
        pass
if mode != 'live25':
    del held
res['free'] = torch.cuda.mem_get_info(dev)[0] >> 20
# (what PyTorch's cache says it holds free now, as the wrapper asks it: 0 is what sets lend's bit 4, nothingCached)
res['cached before'] = wr._lend_cached_known('torch', dev)
if mode == 'smallkind':
    # (the wrapper's answer "nothing cached", kept from the LZW reads at ease, made as fresh as if the cache had been
    # filled within its second: the case where it is stale)
    e = wr._lend_nothing.get(dev)
    res['kept bit'] = e[0] if e else None
    if e:
        wr._lend_nothing[dev] = (e[0], wr._now(), e[2])
def ooms():
    return torch.cuda.memory_stats(dev).get('num_ooms', 0)
# (mode notworth: 256 zstd strips read on 3 threads, 85 a CPU, then on 2, 128, and on 3 again)
threads = {'first': 3, 'second': 2, 'third': 3} if mode == 'notworth' else {}
res['reserved'] = [torch.cuda.memory_reserved(dev)]
def read(tag):
    sys.stderr.write(f'@@ {tag}\n'); sys.stderr.flush()
    o = ooms()
    try:
        cpptiff.read_tiff(p, out=out, num_threads=threads.get(tag))
        torch.cuda.synchronize(dev)
        got = 'right' if np.array_equal(out.cpu().numpy(), x) else 'WRONG'
    except Exception as e:
        got = f'{type(e).__name__}: {str(e)[:1200]}'
    return got, ooms() - o
_bind_f, bound_f = wr.pybind11_read_tiff_gpu, []
def bind_f(*a, **k):
    bound_f.append(time.monotonic())
    return _bind_f(*a, **k)
wr.pybind11_read_tiff_gpu = bind_f
def spins():
    with cupy.cuda.Device(0):
        return not s0.done
res['spins'] = [spins()] if mode == 'twogpu' else []
res['first'] = read('first')
if mode == 'twogpu':
    res['spins'].append(spins())
wr.pybind11_read_tiff_gpu = _bind_f
res['first calls'] = len(bound_f)
res['reserved'].append(torch.cuda.memory_reserved(dev))
res['gave back'] = sorted(str(k) for k in wr._lend_gave_back)
# (what the wrapper asks its allocators for in the second read: (MiB, given), to tell its block's request from a run
# once more's)
_alloc_s, asked_s = wr._lend_alloc, []
def alloc_s(m, n, device, stream, grant=None):
    try:
        r = _alloc_s(m, n, device, stream)
        asked_s.append((n >> 20, True))
        return r
    except Exception:
        asked_s.append((n >> 20, False))
        raise
wr._lend_alloc = alloc_s
# (and how many times the binding is called: 2 would be a run once more)
if mode == 'live25' and os.environ.get('CPPTIFF_GPU_LEND') != '1':
    # (the first read, short of the start's room, gave its buffers back as it ended: this one makes them again and keeps them)
    fill_cache()
    res['between'] = read('between')
_bind_s, bound_s = wr.pybind11_read_tiff_gpu, []
def bind_s(*a, **k):
    bound_s.append(1)
    return _bind_s(*a, **k)
wr.pybind11_read_tiff_gpu = bind_s
fill_cache()
res['cached between'] = wr._lend_cached_known('torch', dev)
res['second'] = read('second')
# (from the start of the first read's last library call, in which the short second began, to the second read's end)
res['apart'] = round(time.monotonic() - bound_f[-1], 3) if bound_f else 0
wr._lend_alloc, wr.pybind11_read_tiff_gpu = _alloc_s, _bind_s
res['second asks'] = asked_s
res['second calls'] = len(bound_s)
res['whole MiB'] = wr._lend_total('torch', dev) >> 20
res['gave back after'] = sorted(str(k) for k in wr._lend_gave_back)
if mode == 'live25':
    del held
    torch.cuda.empty_cache()
    time.sleep(1.1)
    res['third'] = read('third')
if mode == 'notworth':
    res['third'] = read('third')
print(json.dumps(res), flush=True)
os._exit(0)
"""
    # (both values here, whatever this process has: with the variable unset the calls lend nothing, so nothing is given back,
    # and in the short second no call asks the driver)
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_PROFILE', 'CPPTIFF_GPU_LEND')}
    env['CPPTIFF_GPU_PROFILE'] = '1'
    strict = os.environ.get('CPPTIFF_GPU_STRICT') == '1'
    host = "nvCOMP's start short of GPU memory: its strips decoded on the host"
    # (these reads are too small for what the CPUs here decode to be worth asking for the start's room, GpuTiffScratch's
    # point 12: taken as worth it (CPPTIFF_GPU_TEST_FAIL=startworth:0), but in mode notworth, which looks at that. And shortread:2:
    # kept to the GPU for the rest, what the start's room decides being the matter here)
    # (live25 twice: with nothing cached by PyTorch, where the read is told so and no call of the short second looks at the
    # free memory for the start, and with 2 MiB cached before each read, a tensor of 512 KiB let go, where each such call
    # looks once)
    for lend0, mode in itertools.product((True, False), ('cache25', 'cache80', 'live25', 'live25 512', 'twogpu', 'smallkind', 'smallgpu1', 'notworth')):
        mode, *cached = mode.split()
        env.pop('CPPTIFF_GPU_LEND', None)
        if not lend0:
            env['CPPTIFF_GPU_LEND'] = '1'
        if mode == 'notworth' and len(os.sched_getaffinity(0)) < 3:
            print(f"{label} {mode}, {'lending off' if lend0 else 'CPPTIFF_GPU_LEND=1'}  skipped (needs 3 CPUs)")
            continue
        if mode == 'notworth':
            env['CPPTIFF_GPU_TEST_FAIL'] = 'shortread:2'
        else:
            env['CPPTIFF_GPU_TEST_FAIL'] = 'startworth:0,shortread:2'
        child = None
        try:
            # (live25's second read is to come within the second that the first one started: on a machine where other
            # programs hold the driver up it may come later, and the child is run again, 3 times in all, but not one that
            # read wrong data, which the checks below are to see)
            for _ in range(3 if mode == 'live25' else 1):
                child = run_child([sys.executable, '-c', code, tmp, mode] + cached, env=env, capture_output=True, text=True, timeout=600)
                r = json.loads(child.stdout.strip().splitlines()[-1])
                if r.get('apart', 0) < 1 or any(r.get(k, [''])[0] == 'WRONG' for k in ('first', 'second', 'third')):
                    break
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{label} {mode}, {'lending off' if lend0 else 'CPPTIFF_GPU_LEND=1'}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            continue
        if 'skipped' in r:
            print(f"{label} {mode}, {'lending off' if lend0 else 'CPPTIFF_GPU_LEND=1'}  skipped ({r['skipped']})")
            continue
        # (each read's profile lines, after its marker; the last one's count of free-memory queries)
        lines, at = {}, None
        for ln in child.stderr.splitlines():
            if ln.startswith('@@ '):
                at = ln[3:]
            elif at is not None and ln.startswith('cpp-tiff GPU read:'):
                lines.setdefault(at, []).append(ln)
        last = lambda t: (lines.get(t) or [''])[-1]
        def queries(ln):
            m = re.search(r'; (\d+) free-memory queries so far', ln or '')
            return int(m.group(1)) if m else -1
        nv = lambda ln: bool(re.search(r'[1-9][0-9.]* MB for nvCOMP', ln or ''))
        notes = child.stderr.count('cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP')
        first, second = r['first'], r['second']
        if mode == 'live25':
            check(bool(r.get('cached before')) == bool(r.get('cached between')) == bool(cached), f"{label}, live tensors holding the GPU: PyTorch caches "
                  f"{r.get('cached before')} bytes before the first read, {r.get('cached between')} before the second, wanted {'some' if cached else 'none'}")
        if lend0 and mode != 'twogpu':
            # (no call lends: nothing given back, no out-of-memory event of PyTorch's; each read right, or the sized error
            # naming what frees GPU memory, on the host where nvCOMP's start is short)
            okr = lambda x: x[0] == 'right' or 'Not enough GPU memory' in x[0] or (strict and '(CPPTIFF_GPU_STRICT)' in x[0])
            check(okr(first) and first[1] == 0 and r['gave back'] == [] and (mode != 'live25' or strict or second[0] == 'right'),
                  f"{label}, {mode}, lending off ({r['free']} MiB free): the first read {first[0][:160]}, num_ooms +{first[1]}, given back "
                  f"{r['gave back']}; the second {second[0][:100]}")
            if mode == 'live25' and not strict:
                # (the read between them makes the buffers again that the first gave back: one query before, one after)
                between = r['between']
                check(host in last('first') and between[0] == 'right' and 0 <= queries(last('between')) - queries(last('first')) <= 2 and
                      queries(last('second')) == queries(last('between')) and between[1] == second[1] == 0 and not nv(last('second')),
                      f"{label}, lending off: the first read {'on the host' if host in last('first') else 'NOT on the host'}; two more within "
                      f"the second: free-memory queries {queries(last('first'))}, then {queries(last('between'))}, then {queries(last('second'))}, "
                      f"num_ooms +{between[1]} and +{second[1]}; the first of them {between[0][:100]}")
            if mode == 'live25':
                check(r['third'][0] == 'right' and nv(last('third')),
                      f"{label}, lending off: with the tensors freed and 1.1 s later: {r['third'][0][:200]}")
        elif mode == 'smallgpu1':
            check(r.get('small kind') and r.get('cached on GPU 0') == 0 and (r.get('cached before') or 0) > 0 and first[0] == 'right' and
                  nv(last('first')) and r['gave back'] == ["(1, 'zstd decompressor')"] and first[1] == 1 and second[0] == 'right' and second[1] == 0,
                  f"{label}, a kind found small on GPU 0 ({r.get('cached on GPU 0')} bytes cached there), then PyTorch's cache holding GPU 1 "
                  f"({r['free']} MiB free, {r.get('cached before')} bytes cached): the first zstd read there {first[0][:200]}, "
                  f"{'nvCOMP' if nv(last('first')) else 'NOT nvCOMP'}'s, num_ooms +{first[1]}, given back {r['gave back']}; the next "
                  f"{second[0][:120]}, num_ooms +{second[1]} (small: {r.get('small kind')})")
        elif mode == 'smallkind' and r.get('kept bit') == 4 and not strict:
            # (the answer "nothing cached" kept from the LZW reads, stale once the cache was filled: the first zstd read
            # is sent the bit and decodes on the host with nothing given back; it reports that (startShort), the wrapper
            # asks PyTorch again, finds its cache, and the next read is asked for the give-back and starts nvCOMP)
            check(r.get('small kind') and first[0] == 'right' and host in last('first') and not nv(last('first')) and r['gave back'] == []
                  and first[1] == 0 and second[0] == 'right' and nv(last('second')) and r['gave back after'] == ["(0, 'zstd decompressor')"]
                  and second[1] == 1,
                  f"{label}, a kind found small on LZW reads, then PyTorch's cache holding the GPU ({r['free']} MiB free, {r.get('cached before')} "
                  f"bytes cached) with the wrapper's \"nothing cached\" kept: the first zstd read {first[0][:120]}, "
                  f"{'on the host' if host in last('first') else 'NOT on the host'}, num_ooms +{first[1]}, given back {r['gave back']}; the next "
                  f"{second[0][:120]}, {'nvCOMP' if nv(last('second')) else 'NOT nvCOMP'}'s, num_ooms +{second[1]}, given back {r['gave back after']} "
                  f"(small: {r.get('small kind')})")
        elif mode == 'smallkind':
            # (the LZW reads' answer was not "nothing cached", or is not used, as with CPPTIFF_GPU_STRICT: the first zstd read is
            # asked for the give-back)
            check(r.get('small kind') and first[0] == 'right' and nv(last('first')) and r['gave back'] == ["(0, 'zstd decompressor')"] and first[1] == 1,
                  f"{label}, a kind found small on LZW reads, then PyTorch's cache holding the GPU ({r['free']} MiB free): the first zstd read "
                  f"{first[0][:200]}, {'nvCOMP' if nv(last('first')) else 'NOT nvCOMP'}'s; num_ooms +{first[1]}, given back {r['gave back']} (small: "
                  f"{r.get('small kind')}, kept bit {r.get('kept bit')})")
        elif mode == 'notworth' and not strict:
            # (the cache as it was, seen from outside: PyTorch's reserved memory, its out-of-memory events; the second
            # read, worth it, has it given back; the third, not worth it, is decoded on the CPU still)
            check(first[0] == 'right' and host in last('first') and not nv(last('first')) and r['gave back'] == [] and first[1] == 0 and
                  r['reserved'][1] == r['reserved'][0] and r.get('first calls') == 1 and second[0] == 'right' and nv(last('second')) and
                  second[1] == 1 and r['gave back after'] == ["(0, 'zstd decompressor')"] and r['third'] == ['right', 0] and not nv(last('third')),
                  f"{label}, PyTorch's cache holding the GPU ({r['free']} MiB free), a read that is not worth asking for (256 zstd strips on 3 "
                  f"threads): {first[0][:200]}, {'on the host' if host in last('first') else 'NOT on the host'}, in {r.get('first calls')} call(s), "
                  f"num_ooms +{first[1]}, reserved {r['reserved'][0] >> 20} MiB before and {r['reserved'][1] >> 20} after, given back {r['gave back']}; "
                  f"on 2 threads: {second[0][:200]}, {'nvCOMP' if nv(last('second')) else 'NOT nvCOMP'}'s, num_ooms +{second[1]}, given back "
                  f"{r['gave back after']}; on 3 again: {r['third'][0][:200]}, {'nvCOMP' if nv(last('third')) else 'NOT nvCOMP'}'s")
        elif mode in ('cache25', 'cache80', 'notworth'):
            check(first[0] == 'right' and nv(last('first')) and r['gave back'] in ([], ["(0, 'zstd decompressor')"]) and
                  (first[1] == 1) == bool(r['gave back']) and (mode == 'cache80' or r['gave back']),
                  f"{label}, PyTorch's cache holding the GPU ({r['free']} MiB free): the first zstd read into a tensor {first[0][:200]}, "
                  f"{'nvCOMP' if nv(last('first')) else 'NOT nvCOMP'}'s; num_ooms +{first[1]}, given back {r['gave back']}")
            check(second[0] == 'right' and second[1] == 0, f"{label}, {mode}: the next read {second[0][:120]}, num_ooms +{second[1]}")
        elif mode == 'live25':
            if strict:
                # (where the read's smallest part has no room beside the start either, as on GPUs with more multiprocessors: its sizes)
                ok = (('would be decoded on the host, since GPU memory is too short for nvCOMP' in first[0] and '(CPPTIFF_GPU_STRICT)' in first[0]) or
                      ('Not enough GPU memory for this read' in first[0] and "for nvCOMP's start on this GPU" in first[0]))
                check(ok, f"{label}, strict, live tensors holding the GPU ({r['free']} MiB free): {first[0][:200]}")
            elif r.get('cached before') == 0:
                # (live tensors are not cache: PyTorch says it caches nothing, the read is sent lend's bit 4
                # (nothingCached) and decodes on the host in one library call, nothing given back)
                check(first[0] == 'right' and host in last('first') and notes == 1 and r['gave back'] == [] and r.get('first calls') == 1
                      and first[1] == 0,
                      f"{label}, live tensors holding the GPU ({r['free']} MiB free, nothing cached): the first read {first[0][:200]}, "
                      f"{'on the host' if host in last('first') else 'NOT on the host'}, the note {notes} time(s), given back {r['gave back']}, "
                      f"library calls {r.get('first calls')}, num_ooms +{first[1]}")
                # (the second read: its kind small (the first reported the host route's need), so a keep call with the bit:
                # in the short second it takes the CPU route with no look at the free memory for the start, no allocator
                # asked, one library call. Its queries: those of the slots' own buffers, which this keep call makes since
                # the first read, lent nothing (keep false), freed its own at its end; at most 2)
                asks2 = r.get('second asks') or []
                dq = queries(last('second')) - queries(last('first'))
                print(f"{label}: the second read's profile line: {last('second')[:400]}")
                check(second[0] == 'right' and r['gave back after'] == [] and r.get('second calls') == 1 and asks2 == [] and second[1] == 0 and
                      0 <= dq <= 2 and not nv(last('second')),
                      f"{label}: a second read within the second ({r.get('apart')} s; nothing cached): {second[0][:200]}, given back {r['gave back after']}, num_ooms "
                      f"+{second[1]}, free-memory queries {queries(last('first'))} then {queries(last('second'))}, the wrapper's asks (MiB, given) "
                      f"{asks2}, library calls {r.get('second calls')}")
            else:
                check(first[0] == 'right' and host in last('first') and notes == 1 and r['gave back'] == ["(0, 'zstd decompressor')"],
                      f"{label}, live tensors holding the GPU ({r['free']} MiB free): the first read {first[0][:200]}, "
                      f"{'on the host' if host in last('first') else 'NOT on the host'}, the note {notes} time(s), given back {r['gave back']}")
                # (no second give-back: nothing more in _lend_gave_back and no whole-device request; in the short second a
                # lending call asks the free memory once (shortSecondRule) and, the start still short, takes the CPU route at
                # once: no sized error, so one library call (no run once more). Its queries: that one, and the slots' own
                # buffers' (at most 2, as with nothing cached: its kind is small); a call let through to the start asks
                # more. Of a kind not small, the wrapper's own block request at admit can
                # be refused once (as for any lent call; with PyTorch's expandable segments it is), then a smaller block of
                # its ladder: at most one refusal, never of the device's whole memory, num_ooms up by at most that)
                asks2 = r.get('second asks') or []
                refused2 = [a for a in asks2 if not a[1]]
                check(second[0] == 'right' and r['gave back after'] == r['gave back'] and r.get('second calls') == 1 and
                      len(refused2) <= 1 and all(a[0] < r.get('whole MiB', 0) for a in asks2) and second[1] <= len(refused2) and
                      1 <= queries(last('second')) - queries(last('first')) <= 3 and not nv(last('second')),
                      f"{label}: a second read within the second ({r.get('apart')} s, {r['free']} MiB free): {second[0][:200]}, given back {r['gave back after']}, num_ooms +{second[1]}, free-memory queries "
                      f"{queries(last('first'))} then {queries(last('second'))}, the wrapper's asks (MiB, given) {r.get('second asks')}, library calls "
                      f"{r.get('second calls')} (whole memory {r.get('whole MiB')} MiB)")
            check(r['third'][0] == 'right' and nv(last('third')),
                  f"{label}: with the tensors freed and 1.1 s later: {r['third'][0][:200]}, {'nvCOMP' if nv(last('third')) else 'NOT nvCOMP'}'s")
        else:
            # (in every case the read ends while GPU 0's kernel spins: it waits neither for that work nor for its end)
            aside = f"{label}, GPU 1 while GPU 0 has set-aside work ({r.get('set aside', '')[:60]})"
            check('may still' in r.get('set aside', '') and r['spins'] == [True, True],
                  f"{aside}: GPU 0's kernel {'spins' if r['spins'][0] else 'HAS ENDED'} before the first read and "
                  f"{'spins' if r['spins'][1] else 'HAS ENDED'} after it")
            if strict and not lend0:
                # (CPPTIFF_GPU_STRICT=1 where the call lends: it would fail for want of the start, so it has GPU 1's cache given
                # back, whatever GPU 0 does, once, and runs once more, decoded by nvCOMP; the next read borrows, refused nothing)
                check(first[0] == 'right' and nv(last('first')) and host not in last('first') and first[1] == 1 and r['gave back'] == [] and
                      r['reserved'][1] < r['reserved'][0] and second[0] == 'right' and nv(last('second')) and second[1] == 0,
                      f"{aside}, strict: {first[0][:160]}, {'nvCOMP' if nv(last('first')) else 'NOT nvCOMP'}'s, num_ooms of GPU 1 +{first[1]}, reserved "
                      f"{r['reserved'][0] >> 20} MiB before and {r['reserved'][1] >> 20} after; the next {second[0][:120]}, "
                      f"{'nvCOMP' if nv(last('second')) else 'NOT nvCOMP'}'s, num_ooms +{second[1]}")
            else:
                # (with CPPTIFF_GPU_STRICT=1 the read fails instead, naming nvCOMP's start or, short of its buffers too, its sizes)
                ended = (('its zstd or deflate strips would be decoded on the host, since GPU memory is too short for nvCOMP' in first[0] or
                          'Not enough GPU memory for this read' in first[0]) if strict else first[0] == 'right' and host in last('first'))
                check(ended and first[1] == 0 and r['gave back'] == [],
                      f"{aside}: {first[0][:160]}, num_ooms of GPU 1 +{first[1]}, given back {r['gave back']}, "
                      f"{'on the host' if host in last('first') else 'NOT on the host'}")
    print(f"{label}  done")


def test_gpu_lend_short(tmp, have_torch):
    """A lent call that the wrapper cannot lend what it needs, child processes with nvCOMP, CuPy and PyTorch (skipped,
    with a note, otherwise, and with CPPTIFF_NVCOMP=0): the out (or the data) made first, of raw memory (CuPy: by cudaMalloc,
    no pool) or a PyTorch tensor, the device then filled by raw cudaMalloc blocks until nvCOMP's start and a part of the
    call's buffers are free (the start's room plus 32 or 128 MiB), so that no allocator has anything to lend, then the
    process's first zstd read of 64 slices of 512 x 1024 int16 (or zstd write), lent and with CPPTIFF_GPU_LEND=0: the lent
    call ends as the one with CPPTIFF_GPU_LEND=0 does (right, or the same error), and at a level at least the read with
    CPPTIFF_GPU_LEND=0 is right on the CPU route (its strips decoded on the host), the case a lent read raised the sized error
    in before (its run once more, with no block, still a lending call)."""
    import json
    label = "a lent call that cannot be lent what it needs"
    if not have_torch:
        print(f"{label}  skipped (needs PyTorch with CUDA)")
        return
    try:
        import cupy  # noqa: F401
    except ImportError:
        print(f"{label}  skipped (needs CuPy)")
        return
    if os.environ.get('CPPTIFF_NVCOMP') == '0' or cpptiff.gpu_nvcomp_version()[0] is None:
        print(f"{label}  skipped (needs nvCOMP)")
        return
    code = r"""
import json, os, re, sys
import numpy as np, cupy, torch, cpptiff
d, mode, what, extra = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
MiB = 1 << 20
SHAPE = (64, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(SHAPE)
p = os.path.join(d, f'short_{mode}_{what}_{os.getpid()}.tif')
if what == 'read':
    cpptiff.write_tiff(p, x, 'zstd')
rt = cupy.cuda.runtime
sms = cupy.cuda.Device(0).attributes['MultiProcessorCount']
reserve = 16 * MiB + sms * MiB // 2
if mode == 'cupy':
    ptr = rt.malloc(x.nbytes)
    arr = cupy.ndarray(SHAPE, np.int16, cupy.cuda.MemoryPointer(cupy.cuda.UnownedMemory(ptr, x.nbytes, None, 0), 0))
    if what == 'write':
        arr.set(x)
else:
    arr = torch.empty(SHAPE, dtype=torch.int16, device='cuda')
    if what == 'write':
        arr.copy_(torch.from_numpy(x))
torch.cuda.synchronize()
cupy.cuda.Device(0).synchronize()
def free():
    return rt.memGetInfo()[0]
target = reserve + int(extra * MiB)
blocks = []
step = 1 << 30
while step >= MiB:
    if free() < target + step:
        step //= 2
        continue
    try:
        blocks.append(rt.malloc(step))
    except cupy.cuda.runtime.CUDARuntimeError:
        step //= 2
f0 = free()
err = ''
try:
    if what == 'read':
        cpptiff.read_tiff(p, out=arr, num_threads=8)
    else:
        cpptiff.write_tiff(p, arr, 'zstd', num_threads=8)
except Exception as e:
    err = f'{type(e).__name__}: {e}'
torch.cuda.synchronize()
for b in blocks:
    rt.free(b)
right = None
if not err:
    if what == 'read':
        right = bool((arr.cpu().numpy() if mode == 'torch' else cupy.asnumpy(arr)).tobytes() == x.tobytes())
    else:
        right = bool((cpptiff.read_tiff(p) == x).all())
print(json.dumps({'free_MiB': round(f0 / MiB, 1), 'right': right, 'error': re.sub(r'\(\d+ MiB[^)]*\)|\d+ MiB', 'N MiB', err)[:300]}), flush=True)
os._exit(0)
"""
    cf = os.path.join(tmp, 'lend_short_child.py')
    with open(cf, 'w') as f:
        f.write(code)
    got = {}
    for mode in ('cupy', 'torch'):
        for what in ('read', 'write'):
            for extra in (32, 128):
                pair = {}
                for lend in ('lent', '0'):
                    env = dict(os.environ, CPPTIFF_GPU_PROFILE='1')
                    env['CPPTIFF_GPU_LEND'] = '1'
                    # (the case is the CPU route: not strict, also where the suite runs with it)
                    env.pop('CPPTIFF_GPU_STRICT', None)
                    if lend == '0':
                        env['CPPTIFF_GPU_LEND'] = '0'
                    r = run_child([sys.executable, cf, tmp, mode, what, str(extra)], capture_output=True, text=True, env=env,
                                       timeout=600)
                    res = next((json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith('{')), None)
                    prof = ' '.join(ln for ln in r.stderr.splitlines() if ln.startswith(('cpp-tiff GPU', 'cpptiff GPU')))
                    if res is None:
                        res = {'right': None, 'error': f'child exit {r.returncode}: {r.stderr[-300:]}'}
                    res['host'] = 'decoded on the host' in prof or 'on the host' in prof
                    pair[lend] = res
                got[f'{mode} {what} +{extra}'] = pair
    same = all(v['lent']['right'] == v['0']['right'] and (v['lent']['error'] == '') == (v['0']['error'] == '') for v in got.values())
    case = any(v['0']['right'] and v['0']['host'] for k, v in got.items() if ' read ' in k)
    check(same and case, f"{label}: the lent call ends as with CPPTIFF_GPU_LEND=0 ({'yes' if same else 'NO'}), the CPU route case "
          f"seen ({'yes' if case else 'NO'}): " + '; '.join(f"{k}: lent {'right' if v['lent']['right'] else v['lent']['error'][:90]}"
                                                           f"{' (host)' if v['lent']['host'] else ''}, LEND=0 "
                                                           f"{'right' if v['0']['right'] else v['0']['error'][:90]}"
                                                           f"{' (host)' if v['0']['host'] else ''}" for k, v in got.items()))
    # (a shortfall that does not name nvCOMP's start, its allocators unable to lend what the call needs: the run once more
    # has no block and goes as with CPPTIFF_GPU_LEND=0, its buffers kept for the next read (lend 1, GpuTiffScratch::keep, and 4 where no
    # allocator caches anything), as docs/gpu-memory.md says under "Refusals", until the next read that is lent a block frees them: a 128 MiB
    # zstd read into a CuPy array, its kind warmed, its first run answered by a stand-in with "Not enough GPU memory" and a need
    # of twice the device's memory, which the allocators refuse. The device's free memory, the library's buffers released and both allocators'
    # caches emptied before (PyTorch gives its own back as it refuses, which would count as the read's), CuPy's pool emptied
    # after, is within 8 MiB of what the same read leaves with CPPTIFF_GPU_LEND=0, and after the next loan, for which the library may wait
    # a minute after a question in vain, within 8 MiB of before; the data right)
    if os.environ.get('CPPTIFF_GPU_LEND') == '1':
        import cupy
        shp = (128, 512, 1024)
        y = ((np.arange(np.prod(shp), dtype=np.int64) // 3) % 2999).astype(np.int16).reshape(shp)
        pn = os.path.join(tmp, 'lend_short_ns.tif')
        cpptiff.write_tiff(pn, y, 'zstd')
        o = cupy.empty(shp, np.int16)
        for _ in range(2):
            cpptiff.read_tiff(pn, out=o)
        cupy.cuda.Device().synchronize()
        real = cpptiffwrappers.pybind11_read_tiff_gpu
        seen = []
        too_much = 2 * cupy.cuda.runtime.memGetInfo()[1]
        short = True
        def first_short(*a):
            book = a[4]
            outcome, keep, kept, calls = book
            seen.append(tuple(a[5:8]))
            if short and len(seen) == 1:
                outcome[0] = False
                outcome[0], outcome[1] = (f'GPU: Not enough GPU memory for this read ({too_much >> 20} MiB more needed, 1 MiB free): '
                                          'a stand-in', too_much)
                calls.pop(id(outcome), None)
                raise RuntimeError(outcome[0])
            return real(*a)
        def settled(release=False):
            cupy.cuda.Device().synchronize()
            if release:
                cpptiff.gpu_release_buffers()
                torch.cuda.empty_cache()
            cupy.get_default_memory_pool().free_all_blocks()
            return cupy.cuda.runtime.memGetInfo()[0]
        def one_read():
            # (its error, or '', and what it left free on the device)
            del seen[:]
            try:
                o.fill(0)
                cpptiff.read_tiff(pn, out=o)
                err = ''
            except Exception as e:
                err = f'{type(e).__name__}: {e}'
            left = settled()
            return err or ('' if np.array_equal(cupy.asnumpy(o), y) else 'wrong values'), left
        import torch
        cpptiffwrappers.pybind11_read_tiff_gpu = first_short
        try:
            f0 = settled(True)
            err, f1 = one_read()
            second = seen[1] if len(seen) > 1 else None
            short, tries, end = False, 0, time.monotonic() + 90
            lent = False
            while not err and not lent and time.monotonic() < end:
                err, f2 = one_read()
                tries, lent = tries + 1, any(len(a) > 1 and a[1] for a in seen)
                time.sleep(0.05)
            # (the same read with CPPTIFF_GPU_LEND=0, which the wrapper reads once a process)
            os.environ['CPPTIFF_GPU_LEND'], cpptiffwrappers._lend_off = '0', None
            z0 = settled(True)
            zero, z1 = one_read()
            with_0 = [a[0] for a in seen]
        finally:
            os.environ['CPPTIFF_GPU_LEND'], cpptiffwrappers._lend_off = '1', None
            cpptiffwrappers.pybind11_read_tiff_gpu = real
        mib = 1 << 20
        check(not err and second in ((1, 0, 0), (5, 0, 0)) and not zero and with_0 == [-1] and abs((f0 - f1) - (z0 - z1)) <= 8 * mib and lent and f2 >= f0 - 8 * mib,
              f"{label}, a shortfall not of nvCOMP's start: the run once more {second} (as with 0, no block), "
              f"{'right' if not err else 'WRONG ' + err[:120]}, {(f0 - f1) / mib:.0f} MiB of the device's memory kept, {(z0 - z1) / mib:.0f} by the same read with CPPTIFF_GPU_LEND=0 "
              f"({zero[:120] or 'right'}, {with_0}); {(f0 - f2) / mib if tries else -1:.0f} after the next {tries} reads, the last of them {'' if lent else 'NOT '}lent a block")
        print(f"{label}, a shortfall not of nvCOMP's start: {(f0 - f1) / mib:.0f} MiB kept, as with 0 {(z0 - z1) / mib:.0f}, and {(f0 - f2) / mib if tries else -1:.0f} after the next loan")
        cpptiff.gpu_release_buffers()
        del o
    else:
        print(f"{label}, a shortfall not of nvCOMP's start  skipped (CPPTIFF_GPU_LEND is not 1)")
    print(f"{label} checked: " + '; '.join(f"{k}: lent {'right' if v['lent']['right'] else 'error'}{' (host)' if v['lent']['host'] else ''}, "
                                          f"CPPTIFF_GPU_LEND=0 {'right' if v['0']['right'] else 'error'}{' (host)' if v['0']['host'] else ''}"
                                          for k, v in got.items()))


def test_gpu_current_stream(tmp, have_torch):
    """CuPy's current stream and device, and PyTorch's, are after a GPU call what they were, however the program chose them: short
    reads that borrow from CuPy's pool and that do not, new arrays, with stream= too, writes, and an allocator that fails, with
    CPPTIFF_GPU_LEND not set, 1 and 0. (Once a "with stream:" in the wrapper left the default stream current after use(), with
    CuPy up to 14.2: the program's next work went there, not behind what it had queued.) A child process for each value, 5
    to 30 s, most of it the driver's giving out the GPU's memory; needs CuPy and 2 GiB free (skipped otherwise); the calls for the
    second GPU's arrays only where there is one. The files are LZW, whose reads borrow nothing with CPPTIFF_GPU_LEND not set, as one
    of the processes checks; the others have them borrow as zstd's do (CPPTIFF_GPU_TEST_FAIL=lzwborrows:0)."""
    import json
    import subprocess
    code = r"""
import contextlib, json, os, sys, tempfile, warnings
import numpy as np, cupy as cp, cpptiff
tmp, have_torch, MiB, cuda = sys.argv[1], sys.argv[2] == '1', 1 << 20, cp.cuda
free = lambda: cuda.Device().mem_info[0]
if free() < 2 << 30:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free, 2048 needed'}))
    sys.exit()
if have_torch:
    import torch
    torch.cuda.set_stream(torch.cuda.Stream())
i = np.arange(16 * 1024 * 1024, dtype=np.uint64)
x = (((i // 3 + i % 13) * 2654435761 & 0xffffffff) >> 20).astype(np.uint16).reshape(16, 1024, 1024)
p, w = os.path.join(tmp, 'current.tif'), os.path.join(tmp, 'current_w.tif')
cpptiff.write_tiff(p, x, 'lzw')
gpus = range(min(2, cuda.runtime.getDeviceCount()))
def state():
    here = cuda.Device()
    got = [here.id]
    for d in gpus:
        cuda.Device(d).use()
        got.append(cuda.get_current_stream())
    here.use()
    return got + ([torch.cuda.current_device()] + [torch.cuda.current_stream(d) for d in gpus] if have_torch else [])
def same(a, b):
    # (CuPy's streams: the same objects)
    return all(s is t if isinstance(s, (cuda.Stream, cuda.ExternalStream)) else s == t for s, t in zip(a, b))
outs = []
for d in gpus:
    with cuda.Device(d):
        outs.append(cp.empty(x.shape, np.uint16))
other = cuda.Stream(non_blocking=True)
cpptiff.read_tiff(p, out=outs[0])
cpptiff.write_tiff(w, outs[0], 'lzw')
pool = cp.get_default_memory_pool()
def scene(short, idle):
    # (the first GPU full but for 24 MiB, with idle MiB in the pool for the current stream)
    if short:
        cpptiff.gpu_release_buffers()
    pool.free_all_blocks()
    if idle:
        block = cp.empty(idle * MiB, np.uint8)
    held = cuda.runtime.malloc((free() // MiB - 24) // 2 * 2 * MiB) if short else 0
    if idle:
        del block
    return held
def refuse(n):
    raise cuda.memory.OutOfMemoryError(n, 0, 0)
def call(what):
    if what == 'an allocator that fails':
        was = cuda.get_allocator()
        cuda.set_allocator(refuse)
        try:
            cpptiff.read_tiff(p, gpu=True, stream=other)
        except cpptiff.GpuError:
            return True
        finally:
            cuda.set_allocator(was)
        return False
    if what == 'write':
        cpptiff.write_tiff(w, outs[0], 'lzw')
        return bool((cpptiff.read_tiff(w) == x).all())
    out = outs[-1] if what == "the second GPU's array" else outs[0]
    if what.startswith('gpu=True'):
        with warnings.catch_warnings():
            # (CuPy 14 warns of its ExternalStream)
            warnings.simplefilter('error')
            out = cpptiff.read_tiff(p, gpu=True, stream=other.ptr if 'handle' in what else other if 'stream=' in what else None)
    else:
        cpptiff.read_tiff(p, out=out, stream=other if 'stream=' in what else None)
    return bool((out.get() == x).all())
res = {'cupy': cp.__version__, 'gpus': len(gpus), 'borrowed': 0, 'changed': [], 'wrong': [], 'calls': 0}
default = [cuda.Stream.null, cuda.Stream.ptds]
@contextlib.contextmanager
def chosen(how):
    # (what is entered here is left as the calls are done; use() is undone by the next one's)
    streams = [cuda.Stream(non_blocking=True) for _ in range(2)]
    if how == 'none':
        yield
    elif how == 's.use()':
        streams[0].use()
        yield
    elif how == 'with s:':
        with streams[0]:
            yield
    elif how == 'with s: t.use()':
        with streams[0]:
            streams[1].use()
            yield
    elif how == 's.use(); with t:':
        streams[0].use()
        with streams[1]:
            yield
    else:
        default[how == 'Stream.ptds.use()'].use()
        yield
for how in sys.argv[3:]:
    with chosen(how):
        for what, short, idle in (('short', True, 256), ('short, stream=', True, 256), ('short, nothing idle', True, 0), ('with room', False, 0), ('gpu=True', False, 0),
                                  ('gpu=True, stream=', False, 0), ('gpu=True, stream=a handle', False, 0), ('write', False, 0), ('write', True, 256), ('an allocator that fails', False, 0)) + (
                                  (("the second GPU's array", False, 0),) if len(gpus) > 1 else ()):
            before = state()
            if idle and 'stream=' in what:
                # (the pool keeps what is idle by stream; not by "with other:" here, which would change the stream itself)
                other.use()
                held = scene(short, idle)
                before[1].use()
            else:
                held = scene(short, idle)
            if not same(before, state()):
                res['wrong'].append([how, what, 'the test itself changed the stream'])
            with tempfile.TemporaryFile() as f:
                os.environ['CPPTIFF_GPU_PROFILE'] = '1'
                was = os.dup(2)
                os.dup2(f.fileno(), 2)
                try:
                    right = call(what)
                finally:
                    os.dup2(was, 2)
                    os.close(was)
                    if held:
                        cuda.runtime.free(held)
                f.seek(0)
                said = f.read().decode(errors='replace')
            res['calls'] += 1
            # (with CPPTIFF_GPU_LEND not set, and with 1)
            res['borrowed'] += what.startswith('short') and ('MiB that CuPy held idle' in said or '| lent ' in said)
            after = state()
            if not same(before, after):
                res['changed'].append([how, what, repr(before), repr(after)])
                # (for the next one)
                before[1].use()
            if not right:
                res['wrong'].append([how, what, said[-300:]])
# An array made on a stream given by its handle, by CuPy's stream-ordered pool, which goes after that stream: CuPy frees it on the
# object that the wrapper made for the handle, if there still is one, and so on a stream that is gone (the process crashed)
cuda.Stream.null.use()
cuda.set_allocator(cuda.MemoryAsyncPool().malloc)
for _ in range(4):
    s = cuda.Stream(non_blocking=True)
    out = cpptiff.read_tiff(p, gpu=True, stream=s.ptr)
    if not (out.get() == x).all():
        res['wrong'].append("an array that outlives its stream")
    s.synchronize()
    del s
    del out
print(json.dumps(res))
"""
    label = "the program's current CuPy stream and device after GPU calls"
    before, seen, calls = len(_failures), '', 0
    try:
        import cupy                                     # noqa: F401
    except ImportError:
        print(f"{label}  skipped: no CuPy")
        return
    some = ('none', 's.use()', 'with s: t.use()')
    for value, ptds, hows, lzw in ((None, '', some + ('with s:', 's.use(); with t:', 'Stream.null.use()', 'Stream.ptds.use()'), True), ('1', '', some, True), ('0', '', some, True),
                                   (None, '1', some, True), (None, '', some[:1], False)):
        child, r = None, {}
        name = f"{label}, CPPTIFF_GPU_LEND {value or 'not set'}{', CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1' if ptds else ''}{'' if lzw else ', LZW as it is'}"
        env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM'}
        env.update({'CPPTIFF_GPU_LEND': value} if value else {}, **({'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM': '1'} if ptds else {}),
                   **{'CPPTIFF_GPU_TEST_FAIL': 'shortread:0,lzwborrows:0,borrow:1' if lzw else 'borrow:2'})
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, str(int(have_torch)), *hows], env=env, capture_output=True, text=True, timeout=300)
            check(child.returncode == 0, f"{name}: the child ended with {child.returncode}: {child.stderr[-800:]}")
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{name}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            return
        if 'skip' in r:
            print(f"{label}  skipped: {r['skip']}")
            return
        check(not r['changed'], f"{name}, CuPy {r['cupy']}: CHANGED by {len(r['changed'])} of {r['calls']} calls: {r['changed'][:3]}")
        check(not r['wrong'], f"{name}: WRONG {r['wrong'][:3]}")
        # (not set: from CuPy only on its legacy default stream, which one of the two short reads with memory idle is on, not on the one it has for
        # each thread: the library asks on a thread of its own, where that is another stream; 1: on the others too. LZW as it is: a kind that the
        # library's forecast, which borrow:2 switches on, never borrows for)
        least = 0 if value == '0' or not lzw else len(hows) if value else 0 if ptds else sum(how in ('none', 'Stream.null.use()') for how in hows)
        check(r['borrowed'] == least or value == '1' and r['borrowed'] > least, f"{name}: {r['borrowed']} reads borrowed, {least} expected")
        calls += r['calls']
        seen = f"CuPy {r['cupy']}, {r['gpus']} GPU(s), {calls} calls"
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({seen})")


def test_gpu_own_context(tmp, have_torch):
    """A program that has a CUDA context of its own (cuCtxCreate) current: reads into and writes from a CuPy array of that context, and
    gpu=True, with CuPy's default stream, with a stream of that context current, and with it as stream=, and a read short of GPU
    memory, give the right values, and the context stays current. gpu=True with a stream of the GPU's primary context there, given or
    current, makes its array in that one. (Calls that make the device current although it is so already
    put its primary context there: gpu=True's array was then made in that one, and the read on the program's stream failed with
    "cuEventRecord: invalid resource handle".) The same into and from PyTorch tensors of that context, and with data on a second GPU,
    where a thread that has no context has none afterwards. A child process for each of
    CPPTIFF_GPU_LEND not set, 1 and 0, a few seconds each; needs CuPy and 2 GiB free (skipped otherwise)."""
    import json
    import subprocess
    code = r"""
import ctypes, json, os, sys, threading
import numpy as np, cupy as cp, cpptiff
tmp, have_torch = sys.argv[1], sys.argv[2] == '1'
cu, V, U, Z = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1'), ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
def ok(r):
    assert r == 0, r
def current():
    c = V()
    ok(cu.cuCtxGetCurrent(ctypes.byref(c)))
    return c.value
def context(at):
    c = V()
    ok(cu.cuPointerGetAttribute(ctypes.byref(c), 1, U(at)))
    return c
cp.cuda.Device(0).use()
cp.cuda.runtime.deviceSynchronize()
if cp.cuda.runtime.memGetInfo()[0] < 2 << 30:
    print(json.dumps({'skip': 'less than 2048 MiB of GPU memory free'}))
    sys.exit()
if have_torch:
    import torch
    torch.zeros(1, device='cuda:0')
    torch.cuda.empty_cache()
primary, own = current(), V()
ok(cu.cuCtxCreate_v2(ctypes.byref(own), 0, 0))
own = own.value
x = (np.arange(1 << 24) // 7 % 999).astype('u2').reshape(16, 1024, 1024)
p, w = os.path.join(tmp, 'own.tif'), os.path.join(tmp, 'own_w.tif')
cpptiff.write_tiff(p, x, 'lzw')
def copy(at, host, there):
    # (between host and the array at, in the array's context, once the work of both is done; the current context stays)
    for c in (primary, own):
        ok(cu.cuCtxPushCurrent_v2(V(c)))
        ok(cu.cuCtxSynchronize())
        ok(cu.cuCtxPopCurrent_v2(ctypes.byref(V())))
    ok(cu.cuCtxPushCurrent_v2(context(at)))
    ok(cu.cuMemcpyHtoD_v2(U(at), V(host.ctypes.data), Z(host.nbytes)) if there else cu.cuMemcpyDtoH_v2(V(host.ctypes.data), U(at), Z(host.nbytes)))
    ok(cu.cuCtxPopCurrent_v2(ctypes.byref(V())))
ok(cu.cuCtxSetCurrent(V(own)))
bad, calls = [], 0
for lib in ('cupy', 'torch') if have_torch else ('cupy',):
    s = cp.cuda.Stream(non_blocking=True) if lib == 'cupy' else torch.cuda.Stream()
    where = (lambda a: a.data.ptr) if lib == 'cupy' else (lambda a: a.data_ptr())
    make = (lambda: cp.empty(x.shape, 'u2')) if lib == 'cupy' else (lambda: torch.empty(x.shape, dtype=torch.uint16, device='cuda:0') if hasattr(torch, 'uint16') else None)
    if make() is None:
        # (a PyTorch without uint16)
        continue
    for stream in ('default', 'given', 'current'):
        if stream == 'current':
            s.use() if lib == 'cupy' else torch.cuda.set_stream(s)
        for call in ('out', 'gpu=True', 'write', 'short') if lib == 'cupy' else ('out', 'write'):
            ok(cu.cuCtxSetCurrent(V(own)))
            held, k = 0, {'stream': s} if stream == 'given' else {}
            try:
                a = None if call == 'gpu=True' else make()
                if a is not None:
                    copy(where(a), x if call == 'write' else x * 0, True)
                    if context(where(a)).value != own:
                        bad.append([lib, stream, call, 'the test itself: the array is not in the own context'])
                if call == 'short':
                    # (the GPU full but for 24 MiB, and 256 MiB idle in the pool)
                    cpptiff.gpu_release_buffers()
                    idle = cp.empty(256 << 20, 'u1')
                    held = cp.cuda.runtime.malloc((cp.cuda.runtime.memGetInfo()[0] >> 20) - 24 >> 1 << 21)
                    del idle
                if call == 'write':
                    cpptiff.write_tiff(w, a, 'lzw', **k)
                    y = cpptiff.read_tiff(w)
                else:
                    a, y = cpptiff.read_tiff(p, **(dict(gpu=True) if a is None else dict(out=a)), **k), np.empty_like(x)
                    copy(where(a), y, False)
                if not (y == x).all():
                    bad.append([lib, stream, call, 'WRONG VALUES'])
                if context(where(a)).value != own:
                    bad.append([lib, stream, call, 'the new array is not in the own context'])
            except Exception as e:
                bad.append([lib, stream, call, f'{type(e).__name__}: {e}'[:200]])
            if current() != own:
                bad.append([lib, stream, call, 'another context current afterwards' + (': the primary one' if current() == primary else '')])
            ok(cu.cuCtxSetCurrent(V(own)))
            if held:
                cp.cuda.runtime.free(held)
            calls += 1
# (gpu=True on a stream of the primary context: the array is that context's)
ok(cu.cuCtxSetCurrent(V(primary)))
cp.cuda.Stream.null.use()
t = cp.cuda.Stream(non_blocking=True)
for stream in ('given', 'current'):
    a = None
    cp.get_default_memory_pool().free_all_blocks()
    ok(cu.cuCtxSetCurrent(V(own)))
    if stream == 'current':
        t.use()
    for again in range(2):
        name = ['cupy', f'{stream}, of the primary context', 'gpu=True', again]
        try:
            a, y = cpptiff.read_tiff(p, gpu=True, **({'stream': t} if stream == 'given' else {})), np.empty_like(x)
            copy(a.data.ptr, y, False)
            if not (y == x).all():
                bad.append(name + ['WRONG VALUES'])
            if context(a.data.ptr).value != primary:
                bad.append(name + ['the new array is not in the primary context'])
        except Exception as e:
            bad.append(name + [f'{type(e).__name__}: {e}'[:200]])
        if current() != own:
            bad.append(name + ['another context current afterwards'])
            ok(cu.cuCtxSetCurrent(V(own)))
        calls += 1
a = None
cp.cuda.Stream.null.use()
cp.get_default_memory_pool().free_all_blocks()
# (data on another GPU: cudaSetDevice and back would leave this one's primary context current)
for lib in () if cp.cuda.runtime.getDeviceCount() < 2 else ('cupy', 'torch') if have_torch and hasattr(torch, 'uint16') else ('cupy',):
    with cp.cuda.Device(1):
        a = cp.asarray(x) if lib == 'cupy' else torch.from_numpy(x).to('cuda:1')
        s = cp.cuda.Stream(non_blocking=True) if lib == 'cupy' else torch.cuda.Stream(device=1)
        cp.cuda.runtime.deviceSynchronize()
    for call, k in (('write', {}), ('write', {'stream': s}), ('out', {}), ('out', {'stream': s})):
        ok(cu.cuCtxSetCurrent(V(own)))
        name = [lib, 'given' if k else 'default', call + ' on GPU 1']
        try:
            if call == 'write':
                cpptiff.write_tiff(w, a, 'lzw', **k)
                y = cpptiff.read_tiff(w)
            else:
                # (zeros first, on the array's own GPU: CuPy refuses to fill it from another)
                with cp.cuda.Device(1):
                    a[:] = 0
                    cp.cuda.runtime.deviceSynchronize()
                ok(cu.cuCtxSetCurrent(V(own)))
                cpptiff.read_tiff(p, out=a, **k)
                y = None
        except Exception as e:
            bad.append(name + [f'{type(e).__name__}: {e}'[:200]])
            y = x
        if current() != own:
            bad.append(name + ['another context current afterwards' + (': the primary one' if current() == primary else '')])
        if y is None:
            y = a.get() if lib == 'cupy' else a.cpu().numpy()
        if not (y == x).all():
            bad.append(name + ['WRONG VALUES'])
        # (the same call from a new thread, which has no context, and none afterwards)
        left = []
        def work():
            try:
                cpptiff.write_tiff(w, a, 'lzw', **k) if call == 'write' else cpptiff.read_tiff(p, out=a, **k)
            except Exception as e:
                bad.append(name + ['a new thread', f'{type(e).__name__}: {e}'[:200]])
            left.append(current())
        t = threading.Thread(target=work)
        t.start()
        t.join()
        if left != [None]:
            bad.append(name + ['a new thread', 'has a context afterwards'])
        calls += 2
print(json.dumps({'bad': bad, 'calls': calls, 'cupy': cp.__version__}))
sys.stdout.flush()
# (not Python's own end: CuPy's streams would be destroyed in whatever context is current then)
os._exit(0)
"""
    label = "GPU calls with a CUDA context of the program's own current"
    try:
        import cupy                                     # noqa: F401
    except ImportError:
        print(f"{label}  skipped: no CuPy")
        return
    before, seen, calls = len(_failures), '', 0
    if have_torch and cupy.cuda.runtime.getDeviceCount() > 1:
        # (PyTorch then only notes that GPU 0 is current; set_device would make a context there, and take the note away)
        alone = r"""
import ctypes, os, sys
import numpy as np, torch, cpptiff
if not hasattr(torch, 'uint16'):
    print('right, 0, 0, 1')
    sys.exit()
x = (np.arange(1 << 22) // 7 % 999).astype('u2').reshape(4, 1024, 1024)
p, a = os.path.join(sys.argv[1], 'alone.tif'), torch.from_numpy(x.copy()).to('cuda:1')
cpptiff.write_tiff(p, a, 'lzw')
b = torch.zeros(x.shape, dtype=torch.uint16, device='cuda:1')
cpptiff.read_tiff(p, out=b)
cu, active = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1'), ctypes.c_int()
assert cu.cuDevicePrimaryCtxGetState(0, ctypes.byref(ctypes.c_uint()), ctypes.byref(active)) == 0
print(f"{'right' if (b.cpu().numpy() == x).all() else 'WRONG'}, {torch.cuda.current_device()}, {active.value}, {b.device.index}")
"""
        env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_')}
        child = run_child([sys.executable, '-c', alone, tmp], expect=None, env=env, capture_output=True, text=True, timeout=300)
        check(child.stdout.split() == ['right,', '0,', '0,', '1'], f"a read and a write of tensors on cuda:1 in a program that has not used cuda:0: the values, PyTorch's current "
              f"device, whether GPU 0 has a context, the tensor's device: {child.stdout.strip() or child.stderr[-600:]} (want right, 0, 0, 1)")
    for value in (None, '1', '0'):
        child, name = None, f"{label}, CPPTIFF_GPU_LEND {value or 'not set'}"
        env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM'}
        env.update({'CPPTIFF_GPU_LEND': value} if value else {}, **BORROWS)
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, str(int(have_torch))], env=env, capture_output=True, text=True, timeout=300)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{name}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            return
        if 'skip' in r:
            print(f"{label}  skipped: {r['skip']}")
            return
        check(not r['bad'], f"{name}, CuPy {r['cupy']}: {len(r['bad'])} faults in {r['calls']} calls: {r['bad'][:4]}")
        calls += r['calls']
        seen = f"CuPy {r['cupy']}, {calls} calls"
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({seen}{'' if cupy.cuda.runtime.getDeviceCount() > 1 else '; data on a second GPU skipped: one GPU'})")


def test_gpu_copy_after_given(tmp, have_torch):
    """A write given stream= whose data has to be copied first (reversed, F order, the other byte order, PyTorch's), with work queued on
    that stream alone that takes 0.3 s and then changes the data: the file gets the new values, three times in a row, with the stream as
    an object or a handle, the legacy default (0) and the per-thread default (2) among them. With PyTorch alone also of contiguous
    data, without loading CuPy, and where CuPy is not installed. (Through 1.9.1 the copy, on the library's current stream, did not wait for it.) A process each for the
    libraries, a few seconds; needs CuPy or PyTorch."""
    import json
    import subprocess
    code = r"""
import ctypes, json, os, sys
import numpy as np
tmp, lib = sys.argv[1], sys.argv[2]
if lib == 'torch alone':
    sys.modules['cupy'] = None
import cpptiff
if lib == 'cupy':
    import cupy as cp
    cp.cuda.runtime.deviceSynchronize()
    make, where = lambda: cp.empty(new.shape, 'f4'), lambda a: a.data.ptr
    streams = [('object', cp.cuda.Stream(non_blocking=True)), ('0', cp.cuda.Stream.null), ('2', 2)]
    views = {'reversed': lambda a: a[:, ::-1], 'F order': lambda a: a.transpose(0, 2, 1), 'big-endian': lambda a: a.view('>f4')}
    current = cp.cuda.Stream(non_blocking=True)
    current.use()
    handle = lambda s: s if isinstance(s, int) else s.ptr
else:
    import torch
    torch.cuda.init()
    make, where = lambda: torch.empty(new.shape, dtype=torch.float32, device='cuda'), lambda a: a.data_ptr()
    streams = [('object', torch.cuda.Stream()), ('0', torch.cuda.default_stream()), ('2', 2)]
    views = {'F order': lambda a: a.transpose(0, 2, 1) if isinstance(a, np.ndarray) else a.permute(0, 2, 1), 'every second': lambda a: a[:, ::2], 'contiguous': lambda a: a}
    torch.cuda.set_stream(torch.cuda.Stream())
    handle = lambda s: s if isinstance(s, int) else s.cuda_stream
streams.insert(1, ('handle', handle(streams[0][1])))
win = sys.platform == 'win32'
cu, V, U, Z = ctypes.CDLL('nvcuda.dll' if win else 'libcuda.so.1'), ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
sleep = ctypes.WinDLL('kernel32').Sleep if win else ctypes.CDLL(None).usleep
def ok(r):
    assert r == 0, r
new = (np.arange(1 << 20) // 7 % 999).astype('f4').reshape(4, 512, 512)
old, w, bad, calls = new[::-1] + 1000, os.path.join(tmp, 'after.tif'), [], 0
source, a = make(), make()
def put(at, host):
    ok(cu.cuMemcpyHtoD_v2(U(at), V(host.ctypes.data), Z(host.nbytes)))
put(where(source), new)
for name, view in views.items():
    for kind, s in streams:
        for again in range(3):
            ok(cu.cuCtxSynchronize())
            put(where(a), old)
            ok(cu.cuLaunchHostFunc(V(handle(s)), sleep, V(300 if win else 300000)))
            ok(cu.cuMemcpyDtoDAsync_v2(U(where(a)), U(where(source)), Z(new.nbytes), V(handle(s))))
            try:
                cpptiff.write_tiff(w, view(a), 'lzw', stream=s)
                got = cpptiff.read_tiff(w)
                if not (got == view(new)).all():
                    bad.append([name, kind, again, 'THE OLD VALUES' if (got == view(old)).all() else 'WRONG VALUES'])
            except Exception as e:
                bad.append([name, kind, again, f'{type(e).__name__}: {e}'[:200]])
            calls += 1
if lib != 'cupy' and sys.modules.get('cupy'):
    bad.append(['CuPy was loaded'])
print(json.dumps({'bad': bad, 'calls': calls}))
sys.stdout.flush()
os._exit(0)
"""
    label, before, calls = "Writes given a stream whose GPU data is copied first, after the work on that stream", len(_failures), 0
    libs = ['torch', 'torch alone'] if have_torch else []
    try:
        import cupy                                     # noqa: F401
        libs.insert(0, 'cupy')
    except ImportError:
        pass
    if not libs:
        print(f"{label}  skipped: neither CuPy nor PyTorch")
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM'}
    for lib in libs:
        p = run_child([sys.executable, '-c', code, tmp, lib], expect=None, env=env, capture_output=True, text=True, timeout=300)
        try:
            got = json.loads(p.stdout.splitlines()[-1])
        except (IndexError, ValueError):
            got = {'bad': [f'exit {p.returncode}: {p.stderr[-600:]}']}
        check(not got['bad'], f"{label}, {lib}: {len(got['bad'])} faults in {got.get('calls')} calls: {got['bad'][:4]}")
        calls += got.get('calls', 0)
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({calls} calls)")


def test_gpu_negated(have_torch):
    """PyTorch's negated views, whose values are those of their memory with the other sign (z.conj().imag of a complex z, torch._neg_view(x)):
    a write gives their values, in both orders and where the view is contiguous too (through 1.9.1 that got the memory's), and a read
    into one is refused, before the memory changes. Needs PyTorch."""
    label = "GPU writes and reads of PyTorch's negated views"
    if not have_torch:
        print(f"{label}  skipped: no PyTorch")
        return
    import shutil
    import torch
    before, tmp, calls = len(_failures), tempfile.mkdtemp(), 0
    try:
        p = os.path.join(tmp, 'negated.tif')
        x = torch.arange(1, 1 + (4 * 64 * 96), dtype=torch.float32, device='cuda').view(4, 64, 96)
        z = torch.complex(x * 2, x)
        for name, v in (('z.conj().imag', z.conj().imag), ('torch._neg_view(x)', torch._neg_view(x)), ('its F order', torch._neg_view(x).permute(2, 1, 0)), ('a slice', torch._neg_view(x)[1:3, 5])):
            check(v.is_neg() and bool((v < 0).all()), f"{name}: the test itself: not a negated view")
            for order in ('C', 'F'):
                cpptiff.write_tiff(p, v, 'lzw', order=order)
                got = np.squeeze(cpptiff.read_tiff(p, order=order))
                check(np.array_equal(got, v.cpu().numpy()), f"{label}: {name}, order {order}: a write gave {'the values of the memory' if np.array_equal(got, -v.cpu().numpy()) else 'WRONG values'}")
                was, refused = v.clone(), ''
                try:
                    cpptiff.read_tiff(p, out=v, order=order)
                except ValueError as e:
                    refused = str(e)
                check('negated view' in refused and torch.equal(v, was), f"{label}: {name}, order {order}: a read into it: {refused or 'no error'}, the memory {'as before' if torch.equal(v, was) else 'CHANGED'}")
                calls += 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({calls} calls)")


def test_gpu_torch_alone(tmp, have_torch):
    """PyTorch without CuPy, in the GPU's primary CUDA context and in one of the program's own: after reads and writes given stream=, of
    data that must be copied first, too, the current stream and the CUDA context are what they were, also where Ctrl+C comes as
    PyTorch has just made another stream current (once "with torch.cuda.stream" left that one current then). A child process for each
    context, with CPPTIFF_GPU_LEND not set and 1, a few seconds each; needs PyTorch with uint16."""
    import json
    import subprocess
    code = r"""
import ctypes, json, os, sys, _thread
sys.modules['cupy'] = None
import numpy as np, torch, cpptiff
tmp = sys.argv[1]
if not hasattr(torch, 'uint16'):
    print(json.dumps({'skip': 'a PyTorch without uint16'}))
    sys.exit()
cu, V = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1'), ctypes.c_void_p
def ok(r):
    assert r == 0, r
def current():
    c = V()
    ok(cu.cuCtxGetCurrent(ctypes.byref(c)))
    return c.value
x = (np.arange(1 << 22) // 7 % 999).astype('u2').reshape(4, 1024, 1024)
p, w = os.path.join(tmp, 'alone.tif'), os.path.join(tmp, 'alone_w.tif')
cpptiff.write_tiff(p, x, 'lzw')
torch.zeros(1, device='cuda:0')
primary, own = current(), V()
ok(cu.cuCtxCreate_v2(ctypes.byref(own), 0, 0))
real, sets, at = torch.cuda.set_stream, [], 0
def set_stream(s):
    real(s)
    sets.append(1)
    if len(sets) == at:
        _thread.interrupt_main()
torch.cuda.set_stream = set_stream
bad, calls, asked, per_thread = [], 0, 0, 0
# (one context a process: PyTorch makes the streams that it gives out at the first one asked for, all in the context current then)
for name, c in ((sys.argv[2], own.value if sys.argv[2] == 'own' else primary),):
    ok(cu.cuCtxSetCurrent(V(c)))
    torch.cuda.empty_cache()
    mine, given = torch.cuda.Stream(), torch.cuda.Stream()
    for call in ('read', 'write', 'write of a copy'):
        for times in range(6):
            # (three times as it is, then with Ctrl+C as the stream is set for the first, second and third time)
            ok(cu.cuCtxSetCurrent(V(c)))
            t = torch.from_numpy(x if call != 'read' else x * 0).cuda()
            real(mine)
            torch.cuda.synchronize()
            data = t.flip(0).mT if call == 'write of a copy' else t
            at, got = max(0, times - 2), ''
            # (PyTorch's own first calls in a process can make the primary context current)
            ok(cu.cuCtxSetCurrent(V(c)))
            del sets[:]
            try:
                if call == 'read':
                    cpptiff.read_tiff(p, out=t, stream=given)
                else:
                    cpptiff.write_tiff(w, data, 'lzw', stream=given)
            except KeyboardInterrupt:
                got = 'interrupted'
            calls += 1
            asked += len(sets) > 0
            here, stream = current(), torch.cuda.current_stream()
            ok(cu.cuCtxSetCurrent(V(c)))
            if here != c or stream != mine:
                bad.append([name, call, at, got, 'another context' if here != c else 'another stream'])
            if at and (got == 'interrupted') != (len(sets) >= at):
                bad.append([name, call, at, got, 'the interrupt'])
            if not got:
                right = (t.cpu().numpy() == x).all() if call == 'read' else (cpptiff.read_tiff(w) == (x if call == 'write' else x[::-1].swapaxes(1, 2))).all()
                ok(cu.cuCtxSetCurrent(V(c)))
                if not right:
                    bad.append([name, call, 'other values'])
    # (the per-thread default stream current, which not every PyTorch takes, and a write that must copy its data first)
    try:
        real(torch.cuda.ExternalStream(2))
        own_way = torch.cuda.current_stream().cuda_stream == 2
    except Exception:
        own_way = False
    for h in (given, mine) if own_way else ():
        ok(cu.cuCtxSetCurrent(V(c)))
        data = torch.from_numpy(x).cuda().flip(0).mT
        ok(cu.cuCtxSetCurrent(V(c)))
        at, said = 0, ''
        try:
            cpptiff.write_tiff(w, data, 'lzw', stream=h)
        except cpptiff.GpuError as e:
            said = str(e)[:200]
        calls, per_thread = calls + 1, per_thread + 1
        here, stream = current(), torch.cuda.current_stream().cuda_stream
        if said or here != c or stream != 2 or not (cpptiff.read_tiff(w) == x[::-1].swapaxes(1, 2)).all():
            bad.append([name, call, 'the per-thread default stream current', said or 'other values, context or stream'])
        ok(cu.cuCtxSetCurrent(V(c)))
    real(mine)
print(json.dumps({'bad': bad, 'calls': calls, 'asked': asked, 'per_thread': per_thread, 'torch': torch.__version__}))
"""
    label = "PyTorch without CuPy: its current stream and the CUDA context after GPU calls with stream="
    if not have_torch:
        print(f"{label}  skipped: no PyTorch")
        return
    before, calls, r = len(_failures), 0, {}
    for value, context in ((None, 'primary'), (None, 'own'), ('1', 'primary'), ('1', 'own')):
        child, env = None, {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_')}
        env.update({'CPPTIFF_GPU_LEND': value} if value else {}, **BORROWS)
        name = f"{label}, {context} context, CPPTIFF_GPU_LEND {value or 'not set'}"
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, context], env=env, capture_output=True, text=True, timeout=300)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{name}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            return
        if 'skip' in r:
            print(f"{label}  skipped: {r['skip']}")
            return
        check(not r['bad'], f"{name}: {len(r['bad'])} of {r['calls']} calls: {r['bad'][:5]}")
        # (the wrapper asked PyTorch about the stream given, by making it current: else nothing was tested)
        check(r['asked'] > 0, f"{name}: PyTorch was never asked about the stream")
        calls += r['calls']
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} (PyTorch {r['torch']}, {calls} calls{'' if r['per_thread'] else ', none with the per-thread default stream current: not taken by this PyTorch'})")


def test_gpu_crossed_contexts(tmp, have_torch):
    """Data that a write has to copy first (reversed, F order, the other byte order; PyTorch's too) beside a CUDA context of the program's own
    (cuCtxCreate): in the GPU's primary context or in the program's, with either current, and with work queued on the data's stream that takes
    0.3 s and then changes it. The file gets the new values, also at the second and third such write, the program's context stays current,
    and a batch into memory of two streams reads after the work of both. (The libraries' own copies there wrote the old values without an
    error, PyTorch's through 1.9.1 too, or failed at the second write.) A process each for which copy comes first, a few seconds each;
    needs CuPy and 2 GiB free (skipped otherwise)."""
    import json
    import subprocess
    code = r"""
import ctypes, json, os, sys
import numpy as np, cupy as cp, cpptiff
tmp, have_torch, first = sys.argv[1], sys.argv[2] == '1', sys.argv[3]
# (PyTorch's expandable segments, for which the driver names no context: then PyTorch's tensors alone, made with the primary one current)
segments = 'expandable_segments:True' in os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')
win = sys.platform == 'win32'
cu, V, U, Z = ctypes.CDLL('nvcuda.dll' if win else 'libcuda.so.1'), ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
sleep = ctypes.WinDLL('kernel32').Sleep if win else ctypes.CDLL(None).usleep
def ok(r):
    assert r == 0, r
def current():
    c = V()
    ok(cu.cuCtxGetCurrent(ctypes.byref(c)))
    return c.value
def enter(c):
    ok(cu.cuCtxSetCurrent(V(c)))
cp.cuda.Device(0).use()
cp.cuda.runtime.deviceSynchronize()
if cp.cuda.runtime.memGetInfo()[0] < 2 << 30:
    print(json.dumps({'skip': 'less than 2048 MiB of GPU memory free'}))
    sys.exit()
if have_torch:
    import torch
    torch.cuda.init()
    have_torch = hasattr(torch, 'uint16')
cp.cuda.Device(0).use()
primary, own = current(), V()
ok(cu.cuCtxCreate_v2(ctypes.byref(own), 0, 0))
own = own.value
second = V()
ok(cu.cuCtxCreate_v2(ctypes.byref(second), 0, 0))
second = second.value
new = (np.arange(1 << 22) // 7 % 999).astype('u2').reshape(4, 1024, 1024)
old = new[::-1] + np.uint16(1000)
r, w = os.path.join(tmp, 'crossed.tif'), os.path.join(tmp, 'crossed_w.tif')
cpptiff.write_tiff(r, new, 'lzw')
def put(at, host):
    ok(cu.cuMemcpyHtoD_v2(U(at), V(host.ctypes.data), Z(host.nbytes)))
def get(at):
    host = np.empty_like(new)
    ok(cu.cuCtxSynchronize())
    ok(cu.cuMemcpyDtoH_v2(V(host.ctypes.data), U(at), Z(host.nbytes)))
    return host
def later(at, stream=None):
    # (on stream, in the current context: nothing for 0.3 s, then the new values)
    ok(cu.cuLaunchHostFunc(V(stream), sleep, V(300 if win else 300000)))
    ok(cu.cuMemcpyDtoDAsync_v2(U(at), U(source[current()]), Z(new.nbytes), V(stream)))
# (a kernel of about 0.3 s that then writes the new values, on the current context's default stream: with the sleep above, a wait that is left out
# in a context of neither the array nor the thread did not show)
slow = cp.cuda.compiler.compile_using_nvrtc('extern "C" __global__ void slow(unsigned short* p, const unsigned short* q) { long long t = clock64(); while (clock64() - t < 400000000); '
                                            'for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < %d; i += gridDim.x * blockDim.x) p[i] = q[i]; }' % new.size)[0]
slow = slow if isinstance(slow, bytes) else slow.encode()
def kernel(at):
    module, f, values = V(), V(), [U(at), U(source[current()])]
    ok(cu.cuModuleLoadData(ctypes.byref(module), slow + bytes(1)))
    ok(cu.cuModuleGetFunction(ctypes.byref(f), module, b'slow'))
    ok(cu.cuLaunchKernel(f, 64, 1, 1, 256, 1, 1, 0, None, (V * 2)(*map(ctypes.addressof, values)), None))
def memory(c, host):
    # (of the driver's own, in context c)
    at = U()
    enter(c)
    ok(cu.cuMemAlloc_v2(ctypes.byref(at), Z(host.nbytes)))
    put(at.value, host)
    return at.value
where = lambda a: a.data.ptr if isinstance(a, cp.ndarray) else a.data_ptr()
make = {'cupy': lambda: cp.empty(new.shape, 'u2'), 'torch': lambda: torch.empty(new.shape, dtype=torch.uint16, device='cuda:0')}
source, given = {c: memory(c, new) for c in (primary, own, second)}, {}
for c in (primary, own, second):
    enter(c)
    given[c] = cp.cuda.Stream(non_blocking=c != second)
views = {'reversed': ('cupy', lambda a: a[:, ::-1]), 'F order': ('cupy', lambda a: a.transpose(0, 2, 1)), 'big-endian': ('cupy', lambda a: a.view('>u2')),
         'torch': ('torch', lambda a: a.transpose(0, 2, 1) if isinstance(a, np.ndarray) else a.permute(0, 2, 1))}
bad, calls = [], 0
for name in sorted(views, key=lambda v: v != first):
    lib, view = views[name]
    if lib == 'torch' and not have_torch or segments and lib != 'torch':
        continue
    for of, now, streams in ((primary, own, ('default', 'given', 'current', 'thread', 'per-thread')), (own, own, ('default', 'given', 'primary', 'second')), (own, primary, ('default', 'given', 'thread', 'per-thread')), (own, None, ('thread',)), (primary, primary, ('block',)))[:1 if segments else 5]:
        for stream in streams:
            # (neither library's cache gives out memory of the other context)
            a = None
            enter(primary)
            cp.get_default_memory_pool().free_all_blocks()
            if have_torch:
                torch.cuda.empty_cache()
            enter(of)
            a, s = make[lib](), given[of]
            label = [name, 'primary' if of == primary else 'own', {primary: 'primary current', own: 'own current', None: 'none current'}[now], stream]
            c = V()
            got = cu.cuPointerGetAttribute(ctypes.byref(c), 1, U(where(a)))
            if not segments:
                ok(got)
            if c.value != of and not (segments and not c.value):
                bad.append(label + ['the test itself: the array is in the other context'])
            put(where(a), old)
            ok(cu.cuCtxSynchronize())
            held = []
            if stream == 'block':
                # (a block of the program's context idle in the library's cache, for the library's copy: the write then runs in that one)
                enter(own)
                while c.value != own and len(held) < 9:
                    held.append(make[lib]())
                    ok(cu.cuPointerGetAttribute(ctypes.byref(c), 1, U(where(held[-1]))))
                if c.value != own:
                    bad.append(label + ['the test itself: no block in the other context'])
                put(where(held[-1]), old)
                ok(cu.cuCtxSynchronize())
                held.pop()
                enter(of)
            if stream == 'current':
                t = s if lib == 'cupy' else torch.cuda.Stream()
                t.use() if lib == 'cupy' else torch.cuda.set_stream(t)
                later(where(a), t.ptr if lib == 'cupy' else t.cuda_stream)
            else:
                # (thread: on the default stream of the thread's context, the primary one where it has none, with another stream the library's current one)
                if stream == 'thread':
                    s.use() if lib == 'cupy' else torch.cuda.set_stream(torch.cuda.Stream())
                    enter(now or primary)
                # (primary: on the default stream of the primary context, neither the array's nor the thread's. second: of another one of the
                # program's, with an idle stream of that one given)
                if stream in ('primary', 'second'):
                    enter(primary if stream == 'primary' else second)
                    kernel(where(a))
                # (per-thread: on that default stream of the array's context, given as 2)
                else:
                    later(where(a), 2 if stream == 'per-thread' else None)
            enter(now)
            for again in range(3 if stream == 'default' else 1):
                try:
                    cpptiff.write_tiff(w, view(a), 'lzw', **({'stream': s} if stream == 'given' else {'stream': 2} if stream == 'per-thread' else {'stream': given[second]} if stream == 'second' else {}))
                    got = cpptiff.read_tiff(w)
                    if not (got == view(new)).all():
                        bad.append(label + [again, 'THE OLD VALUES' if (got == view(old)).all() else 'WRONG VALUES'])
                except Exception as e:
                    bad.append(label + [again, f'{type(e).__name__}: {e}'[:200]])
                # (a thread without a context may keep the primary one)
                if current() != now and now:
                    bad.append(label + [again, 'another context current afterwards'])
                    enter(now)
                calls += 1
            held = None
            enter(primary)
            cp.cuda.Stream.null.use()
            if have_torch:
                torch.cuda.set_stream(torch.cuda.default_stream())
if have_torch:
    # (a view whose values PyTorch negates only as it reads them)
    z = np.arange(1 << 15, dtype='f4').view('c8').reshape(4, 64, 64)
    for of, now in ((primary, primary), (primary, own), (own, own), (own, primary))[:2 if segments else 4]:
        a = None
        torch.cuda.empty_cache()
        enter(of)
        a = torch.empty(z.shape, dtype=torch.complex64, device='cuda:0')
        put(a.data_ptr(), z)
        enter(now)
        label = ['torch, z.conj().imag', 'primary' if of == primary else 'own', 'primary current' if now == primary else 'own current']
        # (then all of the same memory as floats, contiguous)
        for v, host in ((a.conj().imag, -z.imag), (torch._neg_view(torch.view_as_real(a).view(4, 64, 128)), -z.view('f4'))):
            try:
                cpptiff.write_tiff(w, v, 'lzw')
                if not (cpptiff.read_tiff(w) == host).all():
                    bad.append(label + ['WRONG VALUES', 'contiguous' if v.is_contiguous() else 'strided'])
            except Exception as e:
                bad.append(label + [f'{type(e).__name__}: {e}'[:200]])
            if current() != now:
                bad.append(label + ['another context current afterwards'])
                enter(now)
            calls += 1
    enter(primary)
class Named:
    # (memory known by its interface alone, which names a stream)
    def __init__(self, a, stream):
        self.a, self.__cuda_array_interface__ = a, dict(a.__cuda_array_interface__, stream=stream)
# (in the primary context: the pool may hold blocks of the other one)
a = None
enter(primary)
cp.get_default_memory_pool().free_all_blocks()
outs = [make['cupy'](), make['cupy']()]
for a in outs:
    c = V()
    ok(cu.cuPointerGetAttribute(ctypes.byref(c), 1, U(where(a))))
    if c.value != primary:
        bad.append(['batch', 'the test itself: an array is in the other context'])
put(source[primary], old)
later(outs[1].data.ptr)
enter(own)
try:
    cpptiff.read_tiff_batch([(r, None, Named(outs[0], given[primary].ptr)), (r, None, Named(outs[1], 1))])
except Exception as e:
    bad.append(['batch', f'{type(e).__name__}: {e}'[:200]])
if current() != own:
    bad.append(['batch', 'another context current afterwards'])
enter(primary)
if not all((get(a.data.ptr) == new).all() for a in outs):
    bad.append(['batch', 'WRONG VALUES'])
print(json.dumps({'bad': bad, 'calls': calls + 1}))
sys.stdout.flush()
os._exit(0)
"""
    label, before, calls = "Writes of GPU data that is copied first beside a CUDA context of the program's own", len(_failures), 0
    try:
        import cupy                                     # noqa: F401
    except ImportError:
        print(f"{label}  skipped: no CuPy")
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_GPU_') and k != 'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM'}
    for first in ('reversed', 'big-endian') + (('torch', 'expandable segments') if have_torch else ()):
        env.update({'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'} if first == 'expandable segments' else {})
        p = run_child([sys.executable, '-c', code, tmp, '1' if have_torch else '0', first], expect=None, env=env, capture_output=True, text=True, timeout=300)
        try:
            got = json.loads(p.stdout.splitlines()[-1])
        except (IndexError, ValueError):
            got = {'bad': [f'exit {p.returncode}: {p.stderr[-600:]}']}
        if 'skip' in got:
            print(f"{label}  skipped: {got['skip']}")
            return
        check(not got['bad'], f"{label}, {first} first: {len(got['bad'])} faults in {got.get('calls')} calls: {got['bad'][:4]}")
        calls += got.get('calls', 0)
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'} ({calls} calls)")


def test_gpu_lending_pressure(tmp, have_torch):
    """GPU reads lent GPU memory when the GPU is short of it (child processes; CuPy fills the device with raw allocations;
    a 64 MiB zstd stack of 64 slices of 512 x 1024, reads of 32 slices from a random start): 8 threads, 6 reads each into
    PyTorch tensors with 200 MiB free, lent and with CPPTIFF_GPU_LEND=0: the lent reads all right, and at least as many as
    the kept ones; small reads (2 MiB, kept on the library's buffers) with PyTorch's cache holding all but 2 MiB of the
    device: all 4 right (each run once more, lent memory from that cache); a first 64 MiB read with the device full and
    PyTorch's cache holding less than it needs, in 16 MiB pieces: it works; with PYTORCH_CUDA_ALLOC_CONF=
    expandable_segments:True, reads and writes lent blocks are right; the line's acceptance bar, suite-sized (all right
    lent, and at least as many as with CPPTIFF_GPU_LEND=0): all lent at 400 MiB free, 4 threads on tensors and 4 on the
    same memory known only by its interface at 200, 4 on tensors and 4 on CuPy arrays at 200; and 8 threads writing 3
    times each with room for about two writes at once (P6), both arms at the lent arm's level (never below 64 MiB), and at
    1.5 times a write's need, where no lent write waits in the line and they take at most 1.5 times as long, the median
    of 5 rounds whose arms alternate, or of 15 where the 5 are over it (P14); the same writes with their plan kept at one part, where those that find no
    block report more than the block's size, which stays as it is; and
    8 threads' first tiny writes, whose setups need device memory, with the device full beside a CuPy pool holding three
    reads' blocks: 24 of 24 lent (the setup's give-back) as with CPPTIFF_GPU_LEND=0 (P13). Needs
    CuPy and PyTorch and a GPU with 4 GiB free; skipped,
    with a note, otherwise."""
    import json
    import subprocess
    label = "GPU reads lent GPU memory, short of it"
    if not have_torch:
        print(f"{label}  skipped (needs PyTorch with CUDA)")
        return
    code = r"""
import json, os, sys, threading, time
import numpy as np, torch, cupy, cpptiff
from cpptiff import cpptiffwrappers as wr
tmp, mode = sys.argv[1], sys.argv[2]
groups, FREE = (sys.argv[3].split(','), sys.argv[4]) if len(sys.argv) > 4 else (['torch'], '200')
SCALE = float(FREE[:-1]) if FREE.endswith('N') else None
FREE = 0 if SCALE is not None else int(FREE)
MiB = 1 << 20
def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]
if free() < 4096 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'}))
    sys.exit(0)
taken = []
_take = wr._Lend.take
def take(self, n, *a):
    r = _take(self, n, *a)
    taken.append((n >> 20, bool(r)))
    return r
wr._Lend.take = take
SHAPE = (64, 512, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE)
x += np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(tmp, f'press_{mode}_{os.getpid()}.tif')
cpptiff.write_tiff(p, x, 'zstd')
def tout(shape):
    return torch.empty(shape, dtype=torch.uint16, device='cuda')
class Cai:
    def __init__(self, t):
        self.t = t
        self.__cuda_array_interface__ = dict(t.__cuda_array_interface__)
def gout(g, shape):
    return cupy.empty(shape, dtype=np.uint16) if g == 'cupy' else tout(shape)
def host(o):
    return cupy.asnumpy(o) if isinstance(o, cupy.ndarray) else o.cpu().numpy()
def raw_fill(leave):
    # (a block the driver refuses though its free figure has room, as the last few MiB of an A100: the next size down)
    blocks, step = [], 1 << 30
    while step >= 2 * MiB:
        if free() < leave + step:
            step //= 2
            continue
        try:
            blocks.append(cupy.cuda.runtime.malloc(step))
        except cupy.cuda.runtime.CUDARuntimeError:
            step //= 2
    return blocks
def raw_free(blocks):
    for b in blocks:
        cupy.cuda.runtime.free(b)
res = {}
if mode == 'press':
    NT, N = 8, 6
    gs = [groups[i * len(groups) // NT] for i in range(NT)]
    outs = [gout(g, (32, 512, 1024)) for g in gs]
    for g in set(gs):
        w = gout(g, (32, 512, 1024))
        for _ in range(2):
            cpptiff.read_tiff(p, [0, 32], out=Cai(w) if g == 'cai' else w)
        del w
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cupy.get_default_memory_pool().free_all_blocks()
    cpptiff.gpu_release_buffers()
    blocks = raw_fill(FREE * MiB)
    counts = {g: [0, 0] for g in groups}
    lock = threading.Lock()
    errs = []
    def reader(i):
        rng = np.random.default_rng(300 + i)
        for k in range(N):
            z = int(rng.integers(0, 4)) * 8
            try:
                cpptiff.read_tiff(p, [z, z + 32], out=Cai(outs[i]) if gs[i] == 'cai' else outs[i])
                cupy.cuda.Device().synchronize()
                good = np.array_equal(host(outs[i]), x[z:z + 32])
            except cpptiff.GpuError as e:
                good = False
                errs.append(str(e)[:200])
            with lock:
                counts[gs[i]][0 if good else 1] += 1
    th = [threading.Thread(target=reader, args=(i,)) for i in range(NT)]
    t0 = time.monotonic()
    [t.start() for t in th]
    [t.join(300) for t in th]
    secs = time.monotonic() - t0
    raw_free(blocks)
    res = {'ok': sum(v[0] for v in counts.values()), 'total': NT * N, 'by': {g: v[0] for g, v in counts.items()}, 'secs': round(secs, 1),
           'errors': errs[:2]}
elif mode == 'writes':
    NT, N = 8, 3
    xs = [torch.as_tensor(x[8 * (i % 4):8 * (i % 4) + 32].astype(np.int16), device='cuda') for i in range(NT)]
    q = os.path.join(tmp, f'press_w_{os.getpid()}')
    for _ in range(2):
        cpptiff.write_tiff(q + '_warm.tif', xs[0], 'zstd')
    need = max([v[1] for k, v in wr._lend_hints.items() if k[0] == 'w'] or [0])
    # (the level: given, or from what a lent write needed (SCALE times it, 2.5 by default), never below 64 MiB; the arm
    # with lending off has no hints and must be given the lent arm's level)
    if not FREE and os.environ.get('CPPTIFF_GPU_LEND') != '1':
        raise SystemExit('a writes child with lending off needs the lent arm\'s level')
    room = FREE * MiB if FREE else max(int((SCALE or 2.5) * need), 64 * MiB)
    # (what each write taught of its need: the block it held, and the need it reported; the kind's size in use before)
    taught, learn0 = [], wr._Lend.learn
    def learn(self, needed):
        taught.append((self.bytes, needed))
        return learn0(self, needed)
    wr._Lend.learn = learn
    in_use = lambda: sorted(v[3] >> 20 for k, v in wr._lend_hints.items() if k[0] == 'w' and len(v) > 3)
    before = in_use()
    taken.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
    blocks = raw_fill(room)
    left = free()
    counts, errs, lock = [0, 0], [], threading.Lock()
    def writer(i):
        for k in range(N):
            try:
                cpptiff.write_tiff(f'{q}_{i}_{k}.tif', xs[i], 'zstd')
                good = True
            except Exception as e:
                good = False
                errs.append(('' if isinstance(e, cpptiff.GpuError) else type(e).__name__ + ': ') + str(e)[:200])
            with lock:
                counts[0 if good else 1] += 1
    th = [threading.Thread(target=writer, args=(i,)) for i in range(NT)]
    t0 = time.monotonic()
    [t.start() for t in th]
    [t.join(300) for t in th]
    secs = time.monotonic() - t0
    raw_free(blocks)
    right, bad = 0, []
    for i in range(NT):
        for k in range(N):
            try:
                y, w = cpptiff.read_tiff(f'{q}_{i}_{k}.tif'), xs[i].cpu().numpy()
                if np.array_equal(y, w):
                    right += 1
                    continue
                d = np.argwhere(y != w) if y.shape == w.shape else []
                bad.append(f'write {k} of thread {i}: ' + (f'{len(d)} values wrong, the first at {d[0].tolist()}, the last at {d[-1].tolist()}' if len(d) else f'shape {y.shape}'))
            except Exception as e:
                bad.append(f'write {k} of thread {i} does not read back: {type(e).__name__}: {str(e)[:160]}')
    res = {'ok': right, 'total': NT * N, 'room': room >> 20, 'left': round(left / MiB, 1), 'need_kib': need >> 10,
           'borrows': need >= wr._LEND_MIN, 'secs': round(secs, 3), 'errors': errs[:2], 'bad': bad[:3],
           'temp free': os.statvfs(tmp).f_bavail * os.statvfs(tmp).f_frsize >> 20, 'in use': [before, in_use()],
           'lent': sum(1 for b, _ in taught if b), 'planned more': sum(1 for b, n in taught if not b and before and n > before[0] * MiB)}
elif mode == 'emptied':
    # (a write's block given back, PyTorch's cache then emptied by the caller, and the device left with the block's
    # size and 6 MiB: the next write asks for no block, as less than _LEND_WRITE_SPARE would stay beside it)
    xt = torch.as_tensor(x[:32].astype(np.int16), device='cuda')
    q = os.path.join(tmp, f'press_e_{os.getpid()}.tif')
    for _ in range(3):
        cpptiff.write_tiff(q, xt, 'zstd')
    block = max([n for n, ok in taken if ok] or [0])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
    blocks = raw_fill((block + 6) * MiB) if block else []
    left = free()
    taken.clear()
    cpptiff.write_tiff(q, xt, 'zstd')
    raw_free(blocks)
    res = {'block': block, 'left': round(left / MiB, 1), 'taken': list(taken), 'right': bool(np.array_equal(cpptiff.read_tiff(q), xt.cpu().numpy()))}
elif mode == 'setupcache':
    # (P13: three 128 MiB zstd reads into a CuPy array, whose blocks then lie in CuPy's pool when lent (the library keeps
    # its buffers otherwise), the device then filled, and 8 threads x 3 tiny uncompressed writes from tensors, whose
    # first writes set up new slots)
    NT = 8
    big = os.path.join(tmp, f'press_s_{os.getpid()}.tif')
    y = (np.arange(128 * 1024 * 1024, dtype=np.uint32) % 2048).astype(np.uint16).reshape(128, 1024, 1024)
    cpptiff.write_tiff(big, y, 'zstd')
    tiny = [torch.as_tensor(x[i].astype(np.int16), device='cuda') for i in range(NT)]
    q = os.path.join(tmp, f'press_t_{os.getpid()}')
    for _ in range(3):
        cpptiff.write_tiff(q + '_warm.tif', tiny[0], 'none')
    o = cupy.empty(y.shape, np.uint16)
    for _ in range(3):
        cpptiff.read_tiff(big, out=o)
    cupy.cuda.Device().synchronize()
    blocks = raw_fill(0)
    left = free()
    good, errs, lock = [0], [], threading.Lock()
    def tw(i):
        for k in range(3):
            try:
                cpptiff.write_tiff(f'{q}_{i}_{k}.tif', tiny[i], 'none')
                with lock:
                    good[0] += 1
            except Exception as e:
                errs.append(str(e)[:200])
    th = [threading.Thread(target=tw, args=(i,)) for i in range(NT)]
    [t.start() for t in th]
    [t.join(300) for t in th]
    raw_free(blocks)
    right = sum(np.array_equal(cpptiff.read_tiff(f'{q}_{i}_{k}.tif'), tiny[i].cpu().numpy()) for i in range(NT) for k in range(3)
                if os.path.exists(f'{q}_{i}_{k}.tif'))
    res = {'ok': int(min(good[0], right)), 'total': NT * 3, 'left': round(left / MiB, 1), 'errors': errs[:2]}
elif mode == 'small':
    o = tout((2, 512, 1024))
    cpptiff.read_tiff(p, [0, 2], out=o)
    cpptiff.read_tiff(p, [0, 2], out=o)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cpptiff.gpu_release_buffers()
    held = [torch.empty(32 * MiB, dtype=torch.uint8, device='cuda') for _ in range(64)]
    blocks = raw_fill(2 * MiB)
    del held
    good = 0
    for i in range(4):
        try:
            cpptiff.read_tiff(p, [0, 2], out=o)
            torch.cuda.synchronize()
            good += np.array_equal(o.cpu().numpy(), x[:2])
        except cpptiff.GpuError as e:
            res['error'] = str(e)[:200]
    raw_free(blocks)
    res['right'] = good
elif mode == 'refused':
    # (nvCOMP started first, by a read of 2 slices: its start needs memory free on the device, which no block gives:
    # test_gpu_lending's P9)
    o = tout(SHAPE)
    cpptiff.read_tiff(p, [0, 2], out=o[:2])
    torch.cuda.synchronize()
    held = [torch.empty(16 * MiB, dtype=torch.uint8, device='cuda') for _ in range(12)]
    blocks = raw_fill(2 * MiB)
    del held
    try:
        cpptiff.read_tiff(p, out=o)
        torch.cuda.synchronize()
        res['right'] = bool(np.array_equal(o.cpu().numpy(), x))
    except cpptiff.GpuError as e:
        res['right'], res['error'] = False, str(e)[:300]
    raw_free(blocks)
    res['taken'] = taken
elif mode == 'expandable':
    o = tout(SHAPE)
    ok = True
    for i in range(4):
        o.zero_()
        cpptiff.read_tiff(p, out=o)
        torch.cuda.synchronize()
        ok = ok and np.array_equal(o.cpu().numpy(), x)
    xt = torch.as_tensor(x.astype(np.int16), device='cuda')
    q = os.path.join(tmp, f'press_w_{os.getpid()}.tif')
    for i in range(3):
        cpptiff.write_tiff(q, xt, 'zstd')
    res = {'right': bool(ok and np.array_equal(cpptiff.read_tiff(q), x.astype(np.int16))), 'taken': taken}
print(json.dumps(res))
"""
    base = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_PART_MAX_MB', 'CPPTIFF_GPU_WRITE_PART_MB',
                                                              'PYTORCH_CUDA_ALLOC_CONF')}
    base.update(CPPTIFF_GPU_TIMEOUT='10', CPPTIFF_GPU_LEND='1')

    def child(*args, **env):
        r = None
        try:
            r = run_child([sys.executable, '-c', code, tmp] + list(args), env=dict(base, **env), capture_output=True, text=True, timeout=900)
            out = json.loads(r.stdout.strip().splitlines()[-1])
            # (CPPTIFF_GPU_PROFILE's lines of the wrapper: calls that waited in its line for GPU memory)
            out['waited'] = r.stderr.count('in line for GPU memory')
            return out
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            return {'failed': f'{type(e).__name__}: {(r.stderr[-800:] if r is not None else "")}'}
    lent, kept = child('press'), child('press', CPPTIFF_GPU_LEND='0')
    if 'skip' in lent:
        print(f"{label}  skipped (needs 4 GiB of GPU memory free: {lent['skip']})")
        return
    bars = {}
    for name, groups, free in (('all lent at 400 MiB free', 'torch', '400'), ('tensors and interface-only memory at 200 MiB free', 'torch,cai', '200'),
                               ('PyTorch and CuPy at 200 MiB free', 'torch,cupy', '200')):
        bars[name] = (child('press', groups, free), child('press', groups, free, CPPTIFF_GPU_LEND='0'))
    wl = child('writes', 'torch', '0')
    wk = child('writes', 'torch', str(wl.get('room', 0)), CPPTIFF_GPU_LEND='0') if wl.get('room') else {'failed': 'no room measured'}
    # (P14: writes at 1.5 times what a write needs, lent and with lending off at the lent arm's level, the wrapper's
    # profile lines on, in 5 rounds, the arms' order alternating from round to round so that anything else on the
    # machine slows both alike: every lent write right and none waited in the line, and the lent arm's median seconds
    # within 1.5 times the other's. Where 5 rounds are over that, 10 more, and all 15 count: a round can take twice as
    # long as the one before it on a machine that other jobs share, in either arm, and 3 such in one arm fail 5 rounds;
    # an arm that is slower is slower in the 10 too)
    import statistics
    p14_secs = lambda xs: statistics.median(x['secs'] for x in xs) if all('secs' in x for x in xs) else None
    pls, pks = [], []
    for rnd in range(15):
        if rnd == 5:
            m5 = p14_secs(pls), p14_secs(pks)
            if None in m5 or m5[0] <= 1.5 * m5[1]:
                break
        for arm in (('l', 'k') if rnd % 2 == 0 else ('k', 'l')):
            if arm == 'l':
                pls.append(child('writes', 'torch', '1.5N', CPPTIFF_GPU_PROFILE='1'))
            else:
                room14 = next((x['room'] for x in pls if x.get('room')), None)
                if room14 is None:
                    room14 = child('writes', 'torch', '1.5N').get('room')
                pks.append(child('writes', 'torch', str(room14), CPPTIFF_GPU_LEND='0', CPPTIFF_GPU_PROFILE='1') if room14
                           else {'failed': 'no room measured'})
    def p14_all(xs):
        return all('total' in x and x['ok'] == x['total'] for x in xs)
    pl, pk = pls[0], pks[0]
    # (writes at 1.5 times their need, their plan one part whatever is free (CPPTIFF_GPU_WRITE_PART_MB): one write at a
    # time holds a block, and those beside it go to the host and report the need they planned, more than the block's size;
    # the kind keeps the size it had, so that the block goes from write to write: more than two of the 24 hold one)
    size = child('writes', 'torch', '1.5N', CPPTIFF_GPU_WRITE_PART_MB='256')
    emptied = child('emptied')
    small, refused = child('small'), child('refused')
    sl, sk = child('setupcache'), child('setupcache', CPPTIFF_GPU_LEND='0')
    expandable = child('expandable', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    rows = {'8 threads at 200 MiB free': ('total' in lent and 'total' in kept and lent['ok'] >= kept['ok'] and lent['ok'] == lent['total'],
                                         f'lent {lent.get("ok")} of {lent.get("total")} right in {lent.get("secs")} s, with CPPTIFF_GPU_LEND=0 '
                                         f'{kept.get("ok")} of {kept.get("total")} in {kept.get("secs")} s {lent.get("errors", "")}'
                                         f'{lent.get("failed", "")}{kept.get("failed", "")}'),
            'small reads, the room in the cache': (small.get('right') == 4, f'{small.get("right")} of 4 right {small.get("error", "")}'
                                                   f'{small.get("failed", "")}'),
            'a refused retry': (refused.get('right') is True, f'{refused}'),
            'expandable segments': (expandable.get('right') is True and any(ok for _, ok in expandable.get('taken', [])), f'{expandable}')}
    for name, (bl, bk) in bars.items():
        rows[name] = ('total' in bl and 'total' in bk and bl['ok'] == bl['total'] and bl['ok'] >= bk['ok'],
                      f'lent {bl.get("ok")} of {bl.get("total")} right {bl.get("by", "")} in {bl.get("secs")} s, with CPPTIFF_GPU_LEND=0 '
                      f'{bk.get("ok")} {bk.get("by", "")} in {bk.get("secs")} s {bl.get("errors", "")}{bl.get("failed", "")}{bk.get("failed", "")}')
    def level_note(a, b):
        return (f'{a.get("left")} and {b.get("left")} MiB free after the fills (the level {a.get("room")} MiB), a write needed '
                f'{a.get("need_kib")} KiB' + ('' if a.get('borrows') else ', a write borrows nothing here'))
    same_level = lambda a, b: 'left' in a and 'left' in b and abs(a['left'] - b['left']) <= 4
    rows['writes, room for about two (P6)'] = ('total' in wl and 'total' in wk and wl['ok'] >= wk['ok'] and wl['ok'] == wl['total'] and same_level(wl, wk),
                                               f'lent {wl.get("ok")} of {wl.get("total")} in {wl.get("secs")} s, with CPPTIFF_GPU_LEND=0 {wk.get("ok")} in '
                                               f'{wk.get("secs")} s ({level_note(wl, wk)}) {wl.get("errors", "")}'
                                               f'{wk.get("errors", "")}{wl.get("failed", "")}{wk.get("failed", "")}')
    rows['setups short of memory beside a full cache (P13)'] = (
        'total' in sl and 'total' in sk and sl['ok'] == sl['total'] and sk['ok'] == sk['total'],
        f'lent {sl.get("ok")} of {sl.get("total")} ({sl.get("left")} MiB free after the fill), with CPPTIFF_GPU_LEND=0 {sk.get("ok")} '
        f'({sk.get("left")} MiB) {sl.get("errors", "")}{sk.get("errors", "")}{sl.get("failed", "")}{sk.get("failed", "")}')
    ml, mk = p14_secs(pls), p14_secs(pks)
    # (the rounds with a write that is not right, or not at the first round's level of free memory, said by round: the text's
    # figures are the first round's)
    odd14 = [f"{arm}, round {i + 1}: {x.get('ok')} of {x.get('total')} right, {x.get('left')} MiB free after the fill, {x.get('temp free')} MiB in the temp folder {x.get('errors', '')}{x.get('bad', '')}{x.get('failed', '')}"
             for arm, xs in (('lent', pls), ('LEND=0', pks)) for i, x in enumerate(xs)
             if 'total' not in x or x['ok'] != x['total'] or not same_level(x, pl)]
    # (with CPPTIFF_GPU_STRICT=1 the writes may wait: one that finds no block at once, and no room for nvCOMP's compressor
    # beside its buffers, may not go to the CPU: it fails, and its run once more waits in the line, as any call's)
    strict14 = os.environ.get('CPPTIFF_GPU_STRICT', '0') not in ('', '0')
    rows['writes at 1.5 times their need, no wait in line (P14)'] = (
        p14_all(pls) and p14_all(pks) and all(same_level(a, b) for a, b in zip(pls, pks)) and (strict14 or all(x.get('waited') == 0 for x in pls))
        and ml is not None and mk is not None and ml <= 1.5 * mk,
        f'lent {pl.get("ok")} of {pl.get("total")} a round, the median of {len(pls)} rounds {ml} s ({[x.get("secs") for x in pls]}, '
        f'{[x.get("waited") for x in pls]} waited in line), with CPPTIFF_GPU_LEND=0 {pk.get("ok")}, the median {mk} s '
        f'({[x.get("secs") for x in pks]}) ({level_note(pl, pk)}){f", rounds not as the first: {odd14}" if odd14 else ""} {pl.get("errors", "")}{pk.get("errors", "")}{pl.get("failed", "")}'
        f'{pk.get("failed", "")}')
    rows["a write with no block leaves its kind's block size as it is"] = (
        'total' in size and size['ok'] == size['total'] and (not size['borrows'] or (size['in use'][0] == size['in use'][1] and
                                                                                     size['planned more'] > 0 and size['lent'] > 2)),
        f'{size}')
    rows['a write after empty_cache() keeps the spare beside its block'] = (
        emptied.get('right') is True and (not emptied['block'] or (emptied['taken'] == [] and emptied['left'] < emptied['block'] + 16)), f'{emptied}')
    before = len(_failures)
    for name, (ok, why) in rows.items():
        check(ok, f"{label}: {name}: {why}")
        print(f"  {name}: {'OK' if ok else 'FAIL'} {str(why)[:400]}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'}")


def test_lend_line():
    """The Python wrapper's line of lent GPU calls short of GPU memory, without a GPU (a child process, which imports
    neither PyTorch nor CuPy): stand-ins in place of PyTorch's and CuPy's allocators (_lend_alloc, _lend_free, _lend_rooms,
    _lend_capturing), each with a byte budget, and of the binding (a sleep, with GpuBook's bookkeeping as
    python/cpptiff.cpp keeps it: outcome None, then False as the library is called, then True or the error's text, keep
    added to kept when the error says work may still run, the entry taken out of _in_gpu_calls once settled). As cpp-zarr's
    test_lend_line: calls that find no room wait in order of arrival and take nothing while a call waits, never more
    blocks out than fit (reads and writes in one line); a call alone and refused takes the biggest smaller block and holds
    the line to its end; the run once more after "Not enough GPU memory" (a read's, and a write's with its file's name
    first) is two binding calls, the second lent what it needed with the line held; the limit of a wait
    (CPPTIFF_GPU_TIMEOUT=0: 30 s, never none; a short one: the call goes on); a refusal not asked again at once; after a
    wait, the call's own checks run again and their error is raised; the pause after an error that says work may still
    run is per GPU; how a call's binding ended decides what is kept (its block, and a read's outs and a write's data
    through _read_gpu and _write_gpu, CPPTIFF_GPU_LEND=0 too); a call whose give() raises still leaves the line; entries
    of calls that have gone are dropped; who lends to memory known only by its interface; a small call decided by one
    lookup; without the driver, nothing for the collector; 16 threads x 200 calls of random sizes and holds all end, the
    line empty after, and gc.collect() finds nothing. And the cases of cpp-tiff's own: a first
    call of its kind lent nothing, the next lent what it needed; a small kind that turns big lent from the call after;
    CPPTIFF_GPU_LEND=0 calls the binding with no scratch; a block the library refuses ("(GpuTiffScratch)") makes the call
    once more with none, and none for that type on that GPU after; 500 calls, 100 of them failing, nothing for the
    collector. The lean path (P11): a small call decided inline in _read_gpu and _write_gpu (no _Lend, its memory's GPU looked up once,
    os.environ not read after the first call, the binding called once with lend 1), CPPTIFF_GPU_LEND read once a process,
    a small call short of memory run once more, lent. A write's first run beside a full line takes no block and does not
    wait, takes its block at once where there is room, asks for none where there is not, and its run once more waits
    and is lent (1w); a kind's block keeps its size for needs of 100, 90 and 76 per cent of it and moves at 74 and 101
    (3b); a write whose block the wrapper gave back to that allocator takes it without asking, and the count of such blocks
    (6b) is emptied by a refusal, and not gone by once the user has emptied the cache behind it; one write at a time asks its allocator,
    so that two at once are not told of the same room (6c); a call is under way before it looks at the line, so that
    a call that comes to its head meanwhile waits for it (6d); PyTorch's cache asked with one call of
    unflattened statistics (6a); a write made inside another's allocator request lends nothing (6e): it runs once, neither
    waits in the line nor asks an allocator (6o); so
    also just after a write's turn to ask has come and just before it is let go (6p), and inside a read's request of CuPy's
    pool (6s); a block the device must give leaves 16 MiB of the device's own free memory beside it (6q); a zstd write
    after LZW writes of its size is lent its own need (6r); a count left behind by an emptied CuPy pool is not gone
    by while the pool asks the device (6w), nor one left
    by PyTorch's empty_cache() (6x); a write lent no block does not grow
    the size its kind's blocks have (6u), and a block given back that its kind has outgrown ends the second in which no
    room is looked for (6v); a lent call made by a signal handler while its thread waits
    for CuPy's asking lock does not wait for it nor lend anything (6t); a read or write made inside any of a call's work with an
    allocator (a request, a block or a cache given back, an array made) that holds its lock through it, beside another
    thread's lent call: lends nothing and waits for nothing, so that all three end at once (start 40 to 45). Kept blocks released (P12): by a call begun after the block was
    kept, on a tensor, also one that failed short of memory, and not by one begun before or on interface-only memory;
    a tensor out kept after lost work let go the same way, one known only by its interface kept."""
    import json
    import subprocess
    code = r"""
import gc, json, os, sys, threading, time, random
os.environ['CPPTIFF_GPU_LEND'] = '1'
os.environ.pop('CPPTIFF_GPU_TIMEOUT', None)
from cpptiff import cpptiffwrappers as wr
if os.environ.get('CPPTIFF_TEST_COARSE_CLOCK'):
    # (the wrapper's clock in steps of 15.6 ms, as Windows' time.monotonic() before Python 3.13, and with an origin of its own: most calls here take 0 s by it)
    wr._now = lambda: 1e6 + time.perf_counter() // 0.0156 * 0.0156
_lend_device_of0 = wr._lend_device_of
# (start 5: every bit _lend_nothing_cached gives, noted from here: no case before the start cases sees one set, as their
# allocators say nothing of what they cache)
_lnc0 = wr._lend_nothing_cached
lnc_seen = []
def _lnc_rec(device, chain):
    b = _lnc0(device, chain)
    lnc_seen.append((device, chain, b))
    return b
wr._lend_nothing_cached = _lnc_rec
_lend_rooms0, _lend_cached0 = wr._lend_rooms, wr._lend_cached
MiB = 1 << 20
NEED = 100 * MiB
res = {}
lock = threading.Lock()
budget = {'torch': 0, 'cupy': 0}
used = {'torch': 0, 'cupy': 0}
asks, most = [], {'out': 0}
# (what PyTorch's stand-in caches free, by device: a block given back stays in its cache, a refusal empties it)
torch_cache = {}
class Held:
    def __init__(self, m, n):
        self.m, self.n = m, n
gave_back = {'torch': 0, 'cupy': 0}
def alloc(m, n, device, stream, grant=None):
    with lock:
        asks.append((m, n >> 20, used[m] + n <= budget[m]))
        if used[m] + n > budget[m]:
            gave_back[m] += 1
            if m == 'torch':
                torch_cache.pop(device, None)
            raise RuntimeError('CUDA out of memory (a stand-in)')
        used[m] += n
        if m == 'torch':
            torch_cache[device] = max(0, torch_cache.get(device, 0) - n)
        most['out'] = max(most['out'], used['torch'] + used['cupy'])
        h = Held(m, n)
        h.device = device
        return h, 4096 * (len(asks) + 1)
def free(m, held):
    with lock:
        used[held.m] -= held.n
        if held.m == 'torch':
            torch_cache[held.device] = torch_cache.get(held.device, 0) + held.n
wr._lend_alloc, wr._lend_free = alloc, free
# (the hook of a request for what CuPy's pool holds: there is no CuPy here to have one. gpu_ask.py has what it does)
wr._lend_idle_hook = __import__('contextlib').nullcontext
def _cached_stand(m, device):
    return torch_cache.get(device, 0) if m == 'torch' else _lend_cached0(m, device)
wr._lend_cached = _cached_stand
# (the library's query, gpuTiffSetAsideOn, a stand-in: qv[device] while that device's lost work "runs", 1 (an exception
# object is raised); a lost call (lent(lost=True)) sets it to 1, a test sets 0 when that work "ends", or -1; qasks: the
# devices asked)
qv, qasks = {}, []
def set_aside_on(device):
    qasks.append(device)
    r = qv.get(device, 0)
    if isinstance(r, Exception):
        raise r
    return r
wr.pybind11_gpu_set_aside_on = set_aside_on
# (gpuTiffNothingSetAside, a stand-in: 1 while no device's work "runs" (qv all 0); nothing_asks counts its calls)
nothing_asks = []
def nothing_set_aside():
    nothing_asks.append(1)
    return 0 if any(v != 0 for v in qv.values()) else 1
wr.pybind11_gpu_nothing_set_aside = nothing_set_aside
# (gpuTiffGaveBack, a stand-in: the devices the library was told of, with the asks made of the allocators before)
told = []
wr.pybind11_gpu_gave_back = lambda device: told.append((device, len(asks)))
# (each refusal gave something back: none of these is made with nothing cached)
wr._lend_holds = lambda m, device: (0, gave_back[m])
wr._lend_rooms = lambda chain, device: {m: budget[m] - used[m] for m in chain}
wr._lend_capturing = lambda m, device: False
wr._lend_stream_captured = lambda h, device: False
# (the memory of these stand-ins has no address whose CUDA context a driver, where there is one, could be asked for; gpu_idle.py tests that)
wr._lend_crossed = lambda mem, device: False
wr._lend_torch_native[:] = [True]
class Dev:
    def __init__(self, i):
        self.index = self.id = i
class T:
    __module__ = 'torch'
    def __init__(self, dev=0):
        self.device = Dev(dev)
class C:
    __module__ = 'cupy'
    def __init__(self, dev=0):
        self.device = Dev(dev)
class Cai:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (4096, False), 'shape': (1,), 'typestr': '<u2', 'version': 3}
wr._lend_standard_allocator = lambda m: True
log = []
def kept_blocks(start=0):
    return [h for h in wr._kept_after_lost_work[start:] if isinstance(h, Held)]
def error_and_ctrl_c(e):
    # (the library's error e with a Ctrl+C pending that came while it ran, as the real binding ends: its exception raised, no
    # bytecode run since the signal (all of it called from C by map), so that KeyboardInterrupt comes in the wrapper's
    # handler, not at its call of the binding, which a stand-in raising KeyboardInterrupt itself would test)
    import ctypes, functools, operator, signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    list(map(operator.methodcaller('__call__'), [ctypes.pythonapi.PyErr_SetInterrupt,
                                                 functools.partial((lambda: (yield))().throw, e)]))
def make_call(name, hold, need=NEED, fail_first=None, lost=False, ends=None, write=False, refuse=False):
    # (a stand-in binding: call(lend, ptr, nbytes, book), keeping GpuBook's bookkeeping as python/cpptiff.cpp does.
    # ends: 'argument' its own check refuses the call (ValueError, the entry taken out, nothing called), 'interrupt-before'
    # KeyboardInterrupt before the library is called, 'entered' KeyboardInterrupt with the outcome not stored, 'convert'
    # UnicodeDecodeError with the outcome not stored, 'interrupt' a Ctrl+C while the library ran (its outcome stored). refuse: the
    # library refuses a block lent ("(GpuTiffScratch)"); seen: (lend, whether a block, its MiB) of each library call)
    n = {'runs': 0, 'seen': []}
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        if ends == 'argument':
            calls.pop(id(outcome), None)
            raise ValueError('out has data type <u2, not the file\'s <i2 (a stand-in)')
        if ends == 'interrupt-before':
            raise KeyboardInterrupt
        outcome[0] = False
        if ends == 'entered':
            raise KeyboardInterrupt
        if ends == 'convert':
            raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'a stand-in')
        n['runs'] += 1
        n['seen'].append((lend, ptr != 0, nbytes >> 20))
        with lock:
            log.append(('start', name, nbytes >> 20, time.monotonic(), n['runs']))
        time.sleep(hold)
        with lock:
            log.append(('end', name, nbytes >> 20, time.monotonic(), n['runs']))
        what = 'write' if write else 'read'
        if refuse and ptr:
            text = f'GPU {what}: the GPU memory lent to this {what} (GpuTiffScratch) is not on the GPU of the call\'s memory (another CUDA context)'
        elif lost:
            text = f'GPU: the GPU did not finish this {what} within CPPTIFF_GPU_TIMEOUT (1 s); its work may still ' + ('read the data' if write else 'write into out')
        elif fail_first is not None and n['runs'] == 1:
            text = ('GPU: GPU write of "a b.tif": ' if write else 'GPU: ') + f'Not enough GPU memory for this {what} (9 MiB more needed, 1 MiB free): ' + fail_first
        else:
            text = ''
        outcome[1] = need
        if text:
            if wr._work_may_run(text):
                kept.extend(keep)
            outcome[0] = text
        else:
            outcome[0] = True
        calls.pop(id(outcome), None)
        if ends == 'interrupt' and text:
            error_and_ctrl_c(RuntimeError(text))
        if ends == 'interrupt':
            raise KeyboardInterrupt
        if text:
            raise RuntimeError(text)
    call.n = n
    return call
def lent(name, mem, hold=0.05, kind='r', need=NEED, recheck=None, nb=64 * MiB, **kw):
    call = make_call(name, hold, need, write=kind == 'w', **kw)
    if kw.get('lost'):
        # (its work "runs" on its GPU: the library's query says 1 there until a test says it ended)
        dv = getattr(getattr(mem, 'device', None), 'index', None)
        if dv is not None:
            qv[dv] = 1
    try:
        wr._lent_call(call, mem, kind, nb, 0, [mem], None, None, False, recheck)
        return call.n['runs'], ''
    except Exception as e:
        return call.n['runs'], f'{type(e).__name__}: {e}'
# (the pause after a read that nobody lent to: off here, where each case reads again at once. Its own checks: gpu_ask.py, the group "last")
if hasattr(wr, '_lend_in_vain'):
    wr._lend_in_vain = lambda *a: None
def reset(b_torch, b_cupy=0, keep_idle=False):
    # (keep_idle: the count of blocks given back kept, as when the user empties the cache behind it)
    budget['torch'], budget['cupy'] = b_torch, b_cupy
    log.clear(); asks.clear(); most['out'] = 0
    qv.clear()
    wr._lend_refused.clear()
    wr._lend_short.clear()
    wr._lend_unlent.clear()
    if not keep_idle and hasattr(wr, '_lend_idle'):
        wr._lend_idle.clear()
        torch_cache.clear()
    time.sleep(0.01)
def starts(name=None):
    return [(e[1], e[2]) for e in log if e[0] == 'start' and (name is None or e[1] == name)]
def at(ev, name, run=1):
    return [e[3] for e in log if e[0] == ev and e[1] == name and e[4] == run][0]
# (the kinds' needs learnt: two calls of each alone)
reset(10 * NEED)
warm_first = [lent('warm r', T(), kind='r'), lent('warm w', T(), kind='w'), lent('warm r1', T(1), kind='r')]
lent('warm r', T(), kind='r'); lent('warm w', T(), kind='w'); lent('warm r1', T(1), kind='r')
# self 1. a first call of its kind is lent nothing; the next is lent what it needed, with what holds the block kept with
# its memory for the call, and given back
reset(10 * NEED)
c = make_call('first', 0.0); wr._lent_call(c, T(5), 'r', 64 * MiB, 0, [1], None, None); s1 = list(c.n['seen'])
keeps = []
def noting(lend, ptr, nbytes, book):
    keeps.append(len(book[1]))
    return c2(lend, ptr, nbytes, book)
c2 = make_call('second', 0.0); wr._lent_call(noting, T(5), 'r', 64 * MiB, 0, [1], None, None); s2 = list(c2.n['seen'])
res['self first of its kind'] = {'first': s1, 'second': s2, 'keep': keeps, 'used': used['torch'] >> 20,
                                 'ok': s1 == [(0, False, 0)] and s2 == [(0, True, 100)] and keeps == [2] and used['torch'] == 0}
# self 3. a small kind (needing 3 MiB) decided by one lookup, which turns big (80 MiB) once: lent from the call after
reset(10 * NEED)
seen3 = []
for need in (3 * MiB, 3 * MiB, 3 * MiB, 80 * MiB, 80 * MiB):
    c = make_call('small', 0.0, need=need); wr._lent_call(c, T(6), 'r', MiB, 0, [1], None, None); seen3.append(c.n['seen'][0])
res['self small turns big'] = {'seen': seen3, 'ok': seen3[2] == (1, False, 0) and seen3[3] == (1, False, 0) and seen3[4] == (0, True, 80)}
# self 4. CPPTIFF_GPU_LEND=0, read at the process's first GPU call (here once more, with _lend_off set to None): _read_gpu
# calls the binding with no scratch (lend -1) and nothing else, and its "Not enough GPU memory" is raised as it is, not
# run once more
import tempfile
ldir = tempfile.mkdtemp()
lname = os.path.join(ldir, 'l.tif')
open(lname, 'wb').close()
class CaiR:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (8, 8, 8), 'typestr': '<u2', 'version': 3,
                                         'strides': None}
_rb0, _wb0, _nv0 = wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu, wr._find_nvcomp
wr._find_nvcomp = lambda: None
def stand_in(seen, fail=None):
    # (the binding of _read_gpu and _write_gpu: reads (reqs, order, threads, handle, book, lend[, ptr, nbytes]), writes
    # 12 arguments before book; seen: (lend, whether a block) of each call; fail(n): the n-th call fails short of memory)
    def b(*a):
        k = 4 if len(a) <= 8 else 12
        outcome, keep, kept, calls = a[k]
        seen.append((a[k + 1], len(a) > k + 2 and a[k + 2] != 0))
        outcome[0] = False
        if fail is not None and fail(len(seen)):
            outcome[0], outcome[1] = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', 2 * MiB
            calls.pop(id(outcome), None)
            raise RuntimeError(outcome[0])
        outcome[0], outcome[1] = True, 2 * MiB
        calls.pop(id(outcome), None)
    return b
os.environ['CPPTIFF_GPU_LEND'] = '0'
wr._lend_off = None
s4, s4e = [], []
wr.pybind11_read_tiff_gpu = stand_in(s4)
wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
wr.pybind11_read_tiff_gpu = stand_in(s4e, lambda n: True)
try:
    wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
    e4 = 'no error'
except Exception as e:
    e4 = str(e)
os.environ['CPPTIFF_GPU_LEND'] = '1'
wr._lend_off = None
wr.pybind11_read_tiff_gpu = _rb0
res['self LEND=0'] = {'seen': s4 + s4e, 'error': e4[:120],
                      'ok': s4 == [(-1, False)] and s4e == [(-1, False)] and 'once more' not in e4 and 'Not enough GPU' in e4}
# self 5. a read's and a write's "Not enough GPU memory" (the write's with its file's name first): run once more, then the
# error with the wrapper's note
reset(10 * NEED)
five = {}
for kind in 'rw':
    c_always = make_call('again ' + kind, 0.0, fail_first='x', write=kind == 'w')
    def both_fail(lend, ptr, nbytes, book, c=c_always):
        c.n['runs'] = 0
        return c(lend, ptr, nbytes, book)
    try:
        wr._lent_call(both_fail, T(), kind, 64 * MiB, 0, [1], None, None)
        five[kind] = ('no error', c_always.n['seen'])
    except RuntimeError as e:
        five[kind] = (str(e), c_always.n['seen'])
res['self run once more'] = {'got': {k: (v[0][-120:], v[1]) for k, v in five.items()},
                             'ok': all(v[1][1][:2] == (0, True) and 'ran it once more in its turn' in v[0] and
                                       v[0].startswith('GPU: ') for v in five.values()) and used['torch'] == 0 and
                                   # (a read's last run: with no scratch, where the library reads on the CPU)
                                   [v[:2] for v in five['r'][1][2:]] == [(-1, False)] and len(five['w'][1]) == 2}
# self 6. a block the library refuses: the call made once more with no scratch, and none for that type on that GPU after
class Other(T):
    __module__ = 'torch'
reset(10 * NEED)
lent('other', Other(7))
c = make_call('refused', 0.0, refuse=True); wr._lent_call(c, Other(7), 'r', 64 * MiB, 0, [1], None, None); s6 = list(c.n['seen'])
c = make_call('refused after', 0.0); wr._lent_call(c, Other(7), 'r', 64 * MiB, 0, [1], None, None); s7 = list(c.n['seen'])
res['self refused block'] = {'calls': s6, 'after': s7, 'ok': [x[0] for x in s6] == [0, -1] and s6[0][1] and s7 == [(-1, False, 0)]
                             and used['torch'] == 0}
# 1. room for one block, 8 reads at once: order of arrival, one block out at a time, no block taken while a call waits
# (calls 30 ms apart, each holding its block 0.3 s; the order of arrival is the order in which they took their block or
# joined the line). 1w: writes beside them do not wait (see below)
reset(NEED)
arrived = []
_take0, _line0 = wr._Lend.take, wr._Lend.line_up
def take_noted(self, n, *a):
    r = _take0(self, n, *a)
    if r and not self.queued:
        with lock:
            arrived.append(threading.current_thread().name)
    return r
import collections as _collections
class NotingQueue(_collections.deque):
    # (a call's arrival in line noted as it joins the queue, not before: the order the line keeps)
    def append(self, x):
        with lock:
            name = threading.current_thread().name
            if name not in arrived:
                arrived.append(name)
            with self.own:
                _collections.deque.append(self, x)
    # (a copy of a subclass's goes through it item by item, which raises where another thread changes it without the GIL,
    # as a plain deque's own copy, made in one step, does not)
    own = threading.Lock()
    def copy(self):
        with self.own:
            return _collections.deque(self)
    def remove(self, x):
        with self.own:
            _collections.deque.remove(self, x)
t1 = wr._lend_turn(0)
t1.queue = NotingQueue(t1.queue)
def line_noted(self, *a, **k):
    return _line0(self, *a, **k)
wr._Lend.take, wr._Lend.line_up = take_noted, line_noted
th = [threading.Thread(target=lent, name=f'c{i}', args=(f'c{i}', T()), kwargs={'hold': 0.3}) for i in range(8)]
for t in th:
    t.start()
    time.sleep(0.03)
[t.join(60) for t in th]
wr._Lend.take, wr._Lend.line_up = _take0, _line0
t1.queue = _collections.deque(t1.queue)
order = [s[0] for s in starts()]
res['one'] = {'arrived': arrived, 'ran': order, 'blocks': [s[1] for s in starts()], 'most': most['out'] >> 20,
              'ok': order == arrived and all(s[1] == NEED >> 20 for s in starts()) and most['out'] <= NEED and len(order) == 8}
# 1w. (3a) a write's first run does not wait in the line: with room for one block, a read holding it and two reads
# lined up, a write takes no block and runs at once (no wait in line, its library call before the waiting reads');
# with the line empty and the room there, a write takes its block whole; with no room (the allocator's cache and the
# device's free memory together less than its block and the spare the device keeps beside it, 3d), it takes none and
# asks for none; its run once more after "Not enough GPU memory" waits in the line and is lent its block whole
reset(NEED)
w1 = {}
tr = [threading.Thread(target=lent, args=(f'r{i}', T()), kwargs={'hold': 0.4}) for i in range(3)]
for t in tr:
    t.start()
    time.sleep(0.05)
t0w = time.monotonic()
wr_seen = []
def wcall(lend, ptr, nbytes, book):
    outcome, keep, kept, calls = book
    outcome[0] = False
    wr_seen.append((lend, ptr != 0, nbytes >> 20, round(time.monotonic() - t0w, 3)))
    with lock:
        log.append(('start', 'w', nbytes >> 20, time.monotonic(), 1))
    outcome[0], outcome[1] = True, NEED
    calls.pop(id(outcome), None)
wr._lent_call(wcall, T(), 'w', 64 * MiB, 0, [1], None, None)
w1['beside a full line'] = list(wr_seen)
[t.join(30) for t in tr]
reads_started = [at('start', f'r{i}') for i in range(3)]
w1['before the waiting reads'] = all(log_t >= 0 for log_t in reads_started) and max(reads_started) > t0w + wr_seen[0][3]
reset(NEED + wr._LEND_WRITE_SPARE)
wr_seen.clear(); t0w = time.monotonic()
wr._lent_call(wcall, T(), 'w', 64 * MiB, 0, [1], None, None)
w1['line empty, room'] = list(wr_seen)
# (3d: a block that the device must give is asked for only where the spare stays beside it: with room for the block and
# one byte less than the spare, none is asked for and none taken)
asks.clear()
reset(NEED + wr._LEND_WRITE_SPARE - 1)
wr_seen.clear(); t0w = time.monotonic()
wr._lent_call(wcall, T(), 'w', 64 * MiB, 0, [1], None, None)
w1['room without the spare'] = (list(wr_seen), list(asks))
asks.clear()
reset(NEED // 2)
wr_seen.clear(); t0w = time.monotonic()
wr._lent_call(wcall, T(), 'w', 64 * MiB, 0, [1], None, None)
w1['no room'] = (list(wr_seen), list(asks))
reset(10 * NEED)
c_w = make_call('w again', 0.0, fail_first='x', write=True)
wr._lent_call(c_w, T(), 'w', 64 * MiB, 0, [1], None, None)
w1['run once more'] = c_w.n['seen']
res['write does not wait'] = {'got': w1, 'ok': w1['beside a full line'][0][:2] == (0, False) and w1['beside a full line'][0][3] < 0.1
                              and w1['before the waiting reads'] and w1['line empty, room'][0][:3] == (0, True, NEED >> 20)
                              and w1['no room'][0][0][:2] == (0, False) and not w1['no room'][1]
                              and w1['room without the spare'][0][0][:2] == (0, False) and not w1['room without the spare'][1]
                              and len(w1['run once more']) == 2 and w1['run once more'][1][:3] == (0, True, NEED >> 20) and used['torch'] == 0}
# 3b. a kind's block keeps its size: needs of 100, 90 and 76 per cent of it keep it; 74 per cent moves it down, 101 up
# (the size in use, the hint's fourth entry: what _Lend asks for)
key3b = ('r', 'torch', 9, 27)
sizes3b = []
for pct in (100, 90, 76, 74, 101):
    wr._lend_hints[key3b] = [1, pct * MiB, 0, wr._lend_hints.get(key3b, [0, 0, 0, 0])[3]]
    L3 = wr._Lend(T(9), 'r', 64 * MiB, 0)
    sizes3b.append((pct, L3.want >> 20))
first3b = sizes3b[0][1]
res['size in use'] = {'sizes': sizes3b, 'ok': [s for _, s in sizes3b] == [100, 100, 100, 74, 101]}
# 2. room for two: two at a time, all whole
reset(2 * NEED)
th = [threading.Thread(target=lent, args=(f'd{i}', T())) for i in range(8)]
[t.start() for t in th]; [t.join(30) for t in th]
res['two'] = {'most': most['out'] >> 20, 'blocks': [s[1] for s in starts()],
              'ok': most['out'] == 2 * NEED and all(s[1] == NEED >> 20 for s in starts()) and len(starts()) == 8}
# 3. alone and refused: the biggest smaller block; the line held to its end (a call that comes meanwhile starts after it)
reset(NEED // 2 + MiB)
ta = threading.Thread(target=lent, args=('alone', T()), kwargs={'hold': 1.0}); ta.start()
time.sleep(0.5)
tb = threading.Thread(target=lent, args=('after', T()), kwargs={'hold': 0.01}); tb.start()
ta.join(30); tb.join(30)
res['alone'] = {'blocks': starts(), 'ok': starts('alone') == [('alone', NEED // 2 >> 20)] and at('start', 'after') >= at('end', 'alone')}
# 4. the run once more: two binding calls, the second lent what it needed whole, the line held (a call meanwhile waits);
# a write's error, with its file's name first, too
reset(10 * NEED)
ra = {}
ta = threading.Thread(target=lambda: ra.update(r=lent('again', T(), hold=1.0, fail_first='x', need=2 * NEED, nb=32 * MiB))); ta.start()
time.sleep(1.5)
tb = threading.Thread(target=lent, args=('beside', T()), kwargs={'hold': 0.01}); tb.start()
ta.join(30); tb.join(30)
rw = lent('again w', T(), hold=0.0, kind='w', fail_first='x', need=2 * NEED)
res['again'] = {'runs': ra.get('r'), 'write': rw, 'blocks': starts(), 'ok': ra.get('r') == (2, '') and starts('again')[1][1] == 2 * NEED >> 20 and
                at('start', 'beside') >= at('end', 'again', 2) and rw == (2, '') and starts('again w')[1][1] == 2 * NEED >> 20}
# 4s. cpp-zarr's lost work in the same process (its wrapper's _gpu_lost_work): with a stand-in
# cppzarr.cppzarrwrappers whose _gpu_lost_work says True, a lent call asks no allocator for anything and runs with no
# block; one whose _gpu_lost_work raises: read as False, the call lent its block; no such module: lent as before. And
# cpp-tiff's own _gpu_lost_work: True from a lent call whose work may still run, False once a call begun after it works
import types as _types_s
def sib_case(fn):
    reset(10 * NEED)
    had = sys.modules.get('cppzarr.cppzarrwrappers')
    if fn is not None:
        sys.modules['cppzarr.cppzarrwrappers'] = _types_s.SimpleNamespace(_gpu_lost_work=fn)
    try:
        asks.clear()
        got = lent('sib', T(), hold=0.0)
        return [got, list(asks), starts('sib')]
    finally:
        if had is None:
            sys.modules.pop('cppzarr.cppzarrwrappers', None)
        else:
            sys.modules['cppzarr.cppzarrwrappers'] = had
def sib_raises(device):
    raise RuntimeError('a stand-in')
sib = {'lost': sib_case(lambda device: device == 0), 'raises': sib_case(sib_raises), 'none': sib_case(None)}
reset(10 * NEED)
own0 = wr._gpu_lost_work(0)
lent('own lost', T(), hold=0.0, lost=True)
own1 = (wr._gpu_lost_work(0), wr._gpu_lost_work(None), wr._gpu_lost_work(5))
qv[0] = 0
lent('own after', T(), hold=0.0)
own2 = wr._gpu_lost_work(0)
wr._lend_lost.clear(); del wr._lend_kept[:]
wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
used['torch'] = 0
res['cpp-zarr lost work'] = {'got': sib, 'own': [own0, own1, own2],
                             'ok': sib['lost'][0] == (1, '') and sib['lost'][1] == [] and sib['lost'][2] == [('sib', 0)]
                                   and sib['raises'][1] == [('torch', NEED >> 20, True)] and sib['raises'][2] == [('sib', NEED >> 20)]
                                   and sib['none'][1] == [('torch', NEED >> 20, True)]
                                   and own0 is False and own1 == (True, True, False) and own2 is False}
# 4t. the pause after lost work ends when the library says the device's set-aside work has ended, in every
# context (its query: 0), asked after a later call there and while a call waits for lending: a call after a loss leaves
# the pause on 1 (the work runs), -1 (cannot tell) and an exception from the query, and ends it on 0; a loss between the
# generation read and the pop keeps its own pause; a call while paused is lent once the query says 0 (asked at its admit);
# _gpu_lost_work follows; the blocks of a loss in any context are kept on 1 and released on 0
def q_case(answer):
    reset(10 * NEED)
    k0 = len(wr._kept_after_lost_work)
    lent('q lost', T(), hold=0.0, lost=True)
    blk = kept_blocks(k0)
    qv[0] = answer
    asks.clear()
    lent('q after', T(), hold=0.0)
    out = {'paused': bool(wr._lend_lost_on(0)), 'lost work': wr._gpu_lost_work(0), 'block kept': [any(h is b for h in wr._kept_after_lost_work) for b in blk],
           'lent': [a for a in asks if a[2]]}
    wr._lend_lost.clear(); del wr._lend_kept[:]
    for b in blk:
        if any(h is b for h in wr._kept_after_lost_work):
            free(b.m, b)
    wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
    used['torch'] = 0
    return out
qc = {'1': q_case(1), '-1': q_case(-1), 'exception': q_case(RuntimeError('a stand-in')), '0': q_case(0)}
# (a loss between the generation read and the pop: the query itself records one, as another thread would)
reset(10 * NEED)
lent('g lost', T(), hold=0.0, lost=True)
def q_new_loss(device):
    wr._lend_lose(device)
    return 0
wr.pybind11_gpu_set_aside_on = q_new_loss
lent('g after', T(), hold=0.0)
wr.pybind11_gpu_set_aside_on = set_aside_on
g_kept = bool(wr._lend_lost_on(0))
wr._lend_lost.clear(); del wr._lend_kept[:]
wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
used['torch'] = 0
# (_gpu_lost_work's fast answer: with a pause recorded and the library's counts at 0, False, and the pause left as it is
# (no state changed); while work runs there, True; when the library's answer fails, the dict's: True)
reset(10 * NEED)
wr._lend_lose(0)
qv[0] = 1
fast_running = wr._gpu_lost_work(0)
qv[0] = 0
del nothing_asks[:]
fast_clear = wr._gpu_lost_work(0), wr._gpu_lost_work(None), bool(wr._lend_lost_on(0)), len(nothing_asks)
def nothing_fails():
    raise RuntimeError('a stand-in')
wr.pybind11_gpu_nothing_set_aside = nothing_fails
fast_fails = wr._gpu_lost_work(0)
wr.pybind11_gpu_nothing_set_aside = nothing_set_aside
wr._lend_lost.clear()
# (a forked child: the wrapper's fork reset takes the parent's pauses out, so that _gpu_lost_work is False there however
# the library's counts read; the kept references stay)
wr._lend_lose(0)
qv[0] = 1
kept_before = len(wr._kept_after_lost_work)
# (the batch reads' pools, whose threads the child does not have: it makes its own)
parents_pool = wr._pool(3)
wr._lend_forked()
lock_new = wr._pool(3) is not parents_pool
fork_answer = (wr._gpu_lost_work(0), wr._gpu_lost_work(None), len(wr._kept_after_lost_work) == kept_before, bool(lock_new))
qv[0] = 0
res['lost work in a forked child'] = {'got': fork_answer, 'ok': fork_answer == (False, False, True, True)}
# (6f: another thread of the parent asking an allocator for its block as it forks: in the child nobody is in that
# allocator's line, and no thread is noted as asking)
ka = ('torch', 9)
wr._lend_asker(ka).begin(object())
wr._lend_inside.add(-1)
wr._lend_forked()
asker_free = not wr._lend_asker(ka).queue
res['6f a forked child asks anew'] = {'got': {'lock free': asker_free, 'noted': [str(x) for x in wr._lend_inside]},
                                     'ok': asker_free and not wr._lend_inside}
res['lost work, fast answer'] = {'running': fast_running, 'clear': fast_clear, 'failing': fast_fails,
                                 'ok': fast_running is True and fast_clear == (False, False, True, 2) and fast_fails is True}
res['pause ended by the library'] = {'got': qc, 'new loss kept': g_kept,
    'ok': all(qc[k]['paused'] and qc[k]['lost work'] and qc[k]['block kept'] == [True] and qc[k]['lent'] == [] for k in ('1', '-1', 'exception'))
          and not qc['0']['paused'] and not qc['0']['lost work'] and qc['0']['block kept'] == [False]
          and len(qc['0']['lent']) == 1 and g_kept}
# 4u. the give-back words after a stale pause on another GPU (work lost there that has ended, the query 0): the
# pause cleared at the decision, and the give-back made
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
wr._lend_gave_back.clear()
reset(10 * NEED)
wr._lend_lose(5)
qv[5] = 0
WORDS_U = ("; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: a caller "
           "whose allocator caches GPU memory gives that back to the device and calls once more (asked once for this GPU)")
SIZED_U = 'GPU: Not enough GPU memory for this read (73 MiB more needed (56 MiB of it for nvCOMP\'s start on this GPU), 40 MiB free): x'
cu = make_call('stale', 0.0)
def stale_words(lend, ptr, nbytes, book):
    if not cu.n['seen']:
        outcome, keep, kept, calls = book
        outcome[0] = False
        cu.n['seen'].append((lend, ptr != 0, nbytes >> 20))
        outcome[0], outcome[1] = SIZED_U + WORDS_U, NEED
        calls.pop(id(outcome), None)
        raise RuntimeError(outcome[0])
    return cu(lend, ptr, nbytes, book)
try:
    wr._lent_call(stale_words, T(), 'r', 64 * MiB, 0, [1], None, None)
    eu = ''
except Exception as x:
    eu = f'{type(x).__name__}: {x}'
wr._lend_total = _total
res['give back after a stale pause'] = {'whole asks': [a for a in asks if a[1] == (1 << 40) >> 20], 'stale pause': bool(wr._lend_lost_on(5)),
                                        'error': eu[:100],
                                        'ok': len([a for a in asks if a[1] == (1 << 40) >> 20]) == 1 and not wr._lend_lost_on(5) and not eu}
wr._lend_gave_back.clear()
wr._lend_lost.clear()
# 4u2. a run once more after a shortfall not of the start, lending with no block (its
# need refused), whose call made again after a give-back still ends with the sized error naming nvCOMP's start and no
# block (other code took the memory given back meanwhile): once more as with CPPTIFF_GPU_LEND=0 (a read: lend 5, see
# start 20), which works
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
wr._lend_gave_back.clear()
reset(NEED // 2)
PLAIN_U = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x'
seq = [PLAIN_U, SIZED_U + WORDS_U, SIZED_U]
cl = {'seen': []}
def leftover(lend, ptr, nbytes, book):
    outcome, keep, kept, calls = book
    outcome[0] = False
    cl['seen'].append((lend, ptr != 0, nbytes >> 20))
    k = len(cl['seen']) - 1
    if k < len(seq):
        outcome[0], outcome[1] = seq[k], NEED
        calls.pop(id(outcome), None)
        raise RuntimeError(outcome[0])
    outcome[0], outcome[1] = True, NEED
    calls.pop(id(outcome), None)
try:
    wr._lent_call(leftover, T(), 'r', 64 * MiB, 0, [1], None, None)
    el = ''
except Exception as x:
    el = f'{type(x).__name__}: {x}'
wr._lend_total = _total
wr._lend_gave_back.clear()
res['give back, then the start short with no block'] = {'calls': cl['seen'], 'error': el[:120],
    'ok': not el and len(cl['seen']) == 4 and cl['seen'][1][:2] == (1, False) and cl['seen'][2][:2] == (1, False)
          and cl['seen'][3] == (5, False, 0)}
# 4u3. a run once more that lends with no block (its need refused, and not nvCOMP's start): what the call keeps
# alive while it runs, and after it should its work be lost, holds no None for the block it does not have
reset(NEED // 2)
cn = {'seen': [], 'none kept': []}
def no_block_keep(lend, ptr, nbytes, book):
    outcome, keep, kept, calls = book
    outcome[0] = False
    cn['seen'].append((lend, ptr != 0, nbytes >> 20))
    cn['none kept'].append(any(k is None for k in keep))
    if len(cn['seen']) == 1:
        outcome[0], outcome[1] = PLAIN_U, NEED
        calls.pop(id(outcome), None)
        raise RuntimeError(outcome[0])
    outcome[0], outcome[1] = True, NEED
    calls.pop(id(outcome), None)
try:
    wr._lent_call(no_block_keep, T(), 'r', 64 * MiB, 0, [1], None, None)
    en = ''
except Exception as x:
    en = f'{type(x).__name__}: {x}'
res['no block, no None kept'] = {'calls': cn['seen'], 'None kept': cn['none kept'], 'error': en[:120],
    'ok': not en and len(cn['seen']) == 2 and cn['seen'][1][:2] == (1, False) and cn['none kept'] == [False, False]}
# 4a. a run once more after "Not enough GPU memory" waiting in line behind another lent call on its GPU whose work
# is lost meanwhile (its error says the work may still run, and lending pauses there): at its turn nothing is asked of
# any allocator, and it runs once more with no block
def lost_while_waiting(texts_a, hold_b=0.6, lose=True):
    reset(10 * NEED)
    def a_call(texts):
        n = {'seen': []}
        def call(lend, ptr, nbytes, book):
            outcome, keep, kept, calls = book
            outcome[0] = False
            n['seen'].append((lend, ptr != 0, nbytes >> 20))
            text = texts[min(len(n['seen']), len(texts)) - 1]
            if len(n['seen']) == 1:
                # (what was asked before A's first run ended, A's and B's first blocks, is not counted)
                with lock:
                    del asks[:]
            outcome[1] = NEED
            outcome[0] = text or True
            calls.pop(id(outcome), None)
            if text:
                raise RuntimeError(text)
        call.n = n
        return call
    ca = a_call(texts_a)
    rb = {}
    tb = threading.Thread(target=lambda: rb.setdefault('b', lent('b', T(), hold=hold_b, lost=lose)))
    tb.start()
    time.sleep(0.1)
    try:
        wr._lent_call(ca, T(), 'r', 64 * MiB, 0, [1], None, None)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'
    tb.join(30)
    out = {'a calls': ca.n['seen'], 'asked after its first run': list(asks), 'a error': e[:120], 'b': list(rb.get('b', ()))[:1],
           'paused': bool(wr._lend_lost_on(0))}
    wr._lend_lost.clear()
    del wr._lend_kept[:]
    wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
    used['torch'] = 0
    return out
i4a = lost_while_waiting(['GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', ''])
res['run once more after a loss while it waited'] = {'got': i4a, 'ok': i4a['a calls'] == [(0, True, NEED >> 20), (1, False, 0)]
                                                     and i4a['asked after its first run'] == [] and not i4a['a error'] and i4a['paused']}
# 4a1. the run once more after "Not enough GPU memory" when the allocator cannot lend what the call needs (its
# budget below the need the library reported): where the error names nvCOMP's start, the call made once more with no
# scratch at all (lend -1), as with CPPTIFF_GPU_LEND=0, so that the library's rules for a call that lends nothing decide
# it; where it does not, lending with no block (a write lend 0, its own buffers freed at its end; a read lend 1, which keeps them); where the allocator can lend
# it, lent that block (lend 0); the reads and writes alike
c11 = {}
START = "(56 MiB of it for nvCOMP's start on this GPU)"
for kind in ('r', 'w'):
    for name, room, words in (('start refused', NEED // 2, START), ('refused', NEED // 2, 'x'), ('start lent', 10 * NEED, START)):
        reset(room)
        c = make_call(f'c11 {kind} {name}', 0.0, need=NEED, fail_first=words, write=kind == 'w')
        try:
            wr._lent_call(c, T(), kind, 64 * MiB, 0, [1], None, None)
            e = ''
        except Exception as x:
            e = f'{type(x).__name__}: {x}'
        c11[f'{kind} {name}'] = {'calls': c.n['seen'], 'error': e[:80], 'used': used['torch'] >> 20}
res['run once more lending nothing'] = {'got': c11,
    'ok': all(len(v['calls']) == 2 and not v['error'] and v['used'] == 0 for v in c11.values())
          and all(c11[f'{k} start refused']['calls'][-1] == (5 if k == 'r' else -1, False, 0) and c11[f'{k} refused']['calls'][-1] == (1 if k == 'r' else 0, False, 0)
                  and c11[f'{k} start lent']['calls'][-1][:2] == (0, True) for k in ('r', 'w'))}
# 4a2. a plain call lined up behind a lent call whose work is lost while it waits (room for less than its block):
# at its turn nothing is asked of any allocator, neither its block nor the ladder's, and it runs on its own buffers (its
# admit, before the loss, may ask: the asks made while the GPU was paused are counted)
reset(NEED * 3 // 2)
paused_asks = []
_alloc_plain = wr._lend_alloc
def alloc_noting(m, n, device, stream, grant=None):
    if bool(wr._lend_lost_on(device)):
        paused_asks.append((m, n >> 20))
    return _alloc_plain(m, n, device, stream)
wr._lend_alloc = alloc_noting
rb2 = {}
tb2 = threading.Thread(target=lambda: rb2.setdefault('b', lent('b2', T(), hold=0.6, lost=True)))
tb2.start()
time.sleep(0.1)
asks.clear()
rc2 = lent('c2', T(), hold=0.0)
tb2.join(30)
wr._lend_alloc = _alloc_plain
i4a2 = {'c': rc2, 'asked while paused': paused_asks, 'c blocks': starts('c2'), 'paused': bool(wr._lend_lost_on(0))}
wr._lend_lost.clear()
del wr._lend_kept[:]
wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
used['torch'] = 0
res['plain call after a loss while it waited'] = {'got': i4a2, 'ok': rc2 == (1, '') and i4a2['asked while paused'] == []
                                                  and i4a2['c blocks'] == [('c2', 0)] and i4a2['paused']}
# 4b. the give-back: an error with the library's give-back words is answered by calling once more at once, never
# raised and not counted as the run once more; the first time for a GPU and start the allocators are first asked for
# the device's whole memory (which they refuse, giving their caches back), in its turn; the same start on that GPU
# again: no such ask; while work may still run on a GPU of the process (_lend_lost): none either; a call whose first run
# is short of memory (case a), then gets the words in its run once more (case b): three library calls, no error
WORDS = ("; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: a caller "
         "whose allocator caches GPU memory gives that back to the device and calls once more (asked once for this GPU)")
SIZED = 'GPU: Not enough GPU memory for this read (73 MiB more needed (56 MiB of it for nvCOMP\'s start on this GPU), 40 MiB free): x'
def seq_call(texts):
    # (a stand-in binding whose n-th call ends with texts[n] ('' : it works), each needing NEED)
    n = {'seen': []}
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        n['seen'].append((lend, ptr != 0, nbytes >> 20))
        text = texts[min(len(n['seen']), len(texts)) - 1]
        outcome[1] = NEED
        outcome[0] = text or True
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    call.n = n
    return call
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
wr._lend_gave_back.clear()
gb = {}
for name, texts, lost in (('first', [SIZED + WORDS, ''], False), ('same start again', [SIZED + WORDS, ''], False),
                          ('stale pause elsewhere', [SIZED + WORDS.replace('zstd decompressor', 'deflate decompressor'), ''], True),
                          ('case a then b', [SIZED, SIZED + WORDS.replace('zstd decompressor', 'zstd compressor'), ''], False)):
    reset(10 * NEED)
    if lost:
        # (a pause entry of another GPU, never called again, does not keep this one from the give-back)
        wr._lend_lost[9, 0] = None
    c = seq_call(texts)
    del told[:]
    try:
        wr._lent_call(c, T(3), 'r', 64 * MiB, 0, [1], None, None)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'
    wr._lend_lost.pop((9, 0), None)
    # (told of a give-back once it was made, after the ask for the whole device)
    whole = [i for i, a in enumerate(asks) if a[1] == (1 << 40) >> 20]
    gb[name] = {'calls': c.n['seen'], 'whole asks': [asks[i] for i in whole], 'error': e[:160],
                'told': [d for d, n in told] == [3] * len(whole) and all(n > i for (d, n), i in zip(told, whole))}
# (the setup's words: no codec named; given back at most once a second and GPU)
SETUP_WORDS = ("; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the "
               "device and calls once more (asked at most once a second for this GPU)")
SETUP = 'GPU: Not enough GPU memory for this read (1 MiB free, for its setup): x'
for name, wait in (('setup', 0), ('setup at once', 0), ('setup a second later', 1.05)):
    time.sleep(wait)
    reset(10 * NEED)
    c = seq_call([SETUP + SETUP_WORDS, ''])
    try:
        wr._lent_call(c, T(3), 'r', 64 * MiB, 0, [1], None, None)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'
    gb[name] = {'calls': c.n['seen'], 'whole asks': [a for a in asks if a[1] == (1 << 40) >> 20], 'error': e[:160]}
# (a small call (lend 1, the library's slots) whose error has the words: the give-back, then called again lent)
reset(10 * NEED)
nb_small = 2 * MiB + 3
wr._lend_hints[('r', 'torch', 3, nb_small.bit_length())] = [1, 2 * MiB, 0, 0]
c = seq_call([SIZED + WORDS.replace('zstd decompressor', 'deflate decompressor and zstd compressor'), ''])
try:
    wr._lent_call(c, T(3), 'r', nb_small, 0, [1], None, None)
    e = ''
except Exception as x:
    e = f'{type(x).__name__}: {x}'
gb['small call'] = {'calls': c.n['seen'], 'whole asks': [a for a in asks if a[1] == (1 << 40) >> 20], 'error': e[:160]}
wr._lend_total = _total
res['give back'] = {'got': gb, 'gave back': sorted(map(str, wr._lend_gave_back)),
                    'ok': all(not v['error'] and v.get('told', True) for v in gb.values()) and len(gb['first']['calls']) == 2 and len(gb['first']['whole asks']) == 1
                    and len(gb['same start again']['calls']) == 2 and gb['same start again']['whole asks'] == []
                    and len(gb['stale pause elsewhere']['whole asks']) == 1 and len(gb['case a then b']['calls']) == 3
                    and len(gb['case a then b']['whole asks']) == 1 and used['torch'] == 0
                    and {(3, 'zstd decompressor'), (3, 'deflate decompressor'), (3, 'zstd compressor')} <= wr._lend_gave_back
                    and len(gb['setup']['whole asks']) == 1 and gb['setup at once']['whole asks'] == []
                    and len(gb['setup a second later']['whole asks']) == 1 and all(len(gb[k]['calls']) == 2 for k in ('setup', 'setup at once'))
                    and [x[0] for x in gb['small call']['calls']] == [1, 0] and len(gb['small call']['whole asks']) == 1
                    and not gb['small call']['error']}
# 4c. the give-back never made once work was lost on its GPU after the library said its words: a call with the words
# waiting in line while another lent call there loses its work asks nothing of any allocator (no give-back, no whole
# request) and runs once more with no block; and no give-back while another lent call is under way: a call with the
# words whose wait reaches its limit beside one makes its whole request only
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
wr._lend_gave_back.clear()
i4c = lost_while_waiting([SIZED + WORDS, ''])
wr._lend_gave_back.clear()
os.environ['CPPTIFF_GPU_TIMEOUT'] = '1'
i4d = lost_while_waiting([SIZED + WORDS, ''], hold_b=2.5, lose=False)
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
wr._lend_total = _total
res['give back after a loss while it waited'] = {'got': i4c, 'ok': i4c['a calls'] == [(0, True, NEED >> 20), (1, False, 0)]
                                                 and i4c['asked after its first run'] == [] and not i4c['a error'] and i4c['paused']}
res['no give back beside a call under way'] = {'got': i4d, 'ok': i4d['a calls'] == [(0, True, NEED >> 20), (0, True, NEED >> 20)]
                                               and i4d['asked after its first run'] == [('torch', NEED >> 20, True)] and not i4d['a error']
                                               and not i4d['paused']}
# 4d. the give-back words while cpp-zarr's calls in this process have lost work on any GPU: no give-back (no
# whole-device request, and the give-back not counted as made; the words themselves are said once a codec and context,
# so it is not asked again), the call made again (as
# with no sibling, it would have been given back); and cpp-zarr's work lost after the decision, while the call waits for
# its turn: no give-back at the head of the line either
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
gbs = {}
sib_n = {'n': 0}
def sib_later(device):
    sib_n['n'] += 1
    return sib_n['n'] >= 3
for name, fn in (('cpp-zarr lost', lambda device: True), ('cpp-zarr fine', lambda device: False), ('cpp-zarr lost while it waits', sib_later)):
    wr._lend_gave_back.clear()
    reset(10 * NEED)
    sys.modules['cppzarr.cppzarrwrappers'] = __import__('types').SimpleNamespace(_gpu_lost_work=fn)
    try:
        c = seq_call([SIZED + WORDS, ''])
        try:
            wr._lent_call(c, T(), 'r', 64 * MiB, 0, [1], None, None)
            e = ''
        except Exception as x:
            e = f'{type(x).__name__}: {x}'
    finally:
        sys.modules.pop('cppzarr.cppzarrwrappers', None)
    gbs[name] = {'calls': len(c.n['seen']), 'whole asks': [a for a in asks if a[1] == (1 << 40) >> 20], 'error': e[:120],
                 'gave back': sorted(map(str, wr._lend_gave_back))}
wr._lend_total = _total
wr._lend_gave_back.clear()
res['no give back while cpp-zarr lost work'] = {'got': gbs, 'ok': gbs['cpp-zarr lost']['whole asks'] == [] and gbs['cpp-zarr lost']['calls'] == 2
                                                and gbs['cpp-zarr lost']['gave back'] == [] and gbs['cpp-zarr lost while it waits']['whole asks'] == []
                                                and len(gbs['cpp-zarr fine']['whole asks']) == 1 and not gbs['cpp-zarr lost']['error']}
# 4e. a loss while the words come back: a binding call that returns the give-back words while work is
# lost on another GPU meanwhile (the losses' count moved since before that call): no give-back; one whose GPU was paused
# already (its admit took no block): no give-back either; cpp-zarr's work lost on another GPU: no give-back (the give-back
# looks at any GPU) while the call's block request on its own GPU is made (block requests look at that GPU only)
_total = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
def words_then(effect):
    n = {'seen': 0}
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        n['seen'] += 1
        text = (SIZED + WORDS) if n['seen'] == 1 else ''
        if n['seen'] == 1 and effect is not None:
            effect()
        outcome[1] = NEED
        outcome[0] = text or True
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    call.n = n
    return call
i2 = {}
for name, effect, pre, sib in (('lost elsewhere while the words came back', lambda: wr._lend_lose(1), None, None),
                               ('its own GPU paused before', None, lambda: (wr._lend_lose(0), qv.__setitem__(0, 1)), None),
                               ('cpp-zarr lost elsewhere', None, None, lambda device: device is None or device == 1)):
    wr._lend_gave_back.clear()
    reset(10 * NEED)
    if pre is not None:
        pre()
    if sib is not None:
        sys.modules['cppzarr.cppzarrwrappers'] = __import__('types').SimpleNamespace(_gpu_lost_work=sib)
    c = words_then(effect)
    try:
        wr._lent_call(c, T(), 'r', 64 * MiB, 0, [1], None, None)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'
    finally:
        sys.modules.pop('cppzarr.cppzarrwrappers', None)
    i2[name] = {'calls': c.n['seen'], 'whole asks': [a for a in asks if a[1] == (1 << 40) >> 20], 'block asks': [a for a in asks if a[1] == NEED >> 20],
                'error': e[:100]}
    wr._lend_lost.clear(); del wr._lend_kept[:]
    wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
    used['torch'] = 0
wr._lend_total = _total
wr._lend_gave_back.clear()
res['no give back after a loss while the words came back'] = {
    'got': i2, 'ok': all(v['whole asks'] == [] and v['calls'] == 2 and not v['error'] for v in i2.values())
                     and len(i2['cpp-zarr lost elsewhere']['block asks']) >= 1}
# 5. the limit: CPPTIFF_GPU_TIMEOUT=0 waits at most 30 s (a read), 30 s and 1 s per 50 MB (a write); a short limit: the
# call goes on without its turn
os.environ['CPPTIFF_GPU_TIMEOUT'] = '0'
lim0 = (wr._lend_wait_seconds('r', 0), wr._lend_wait_seconds('w', 500e6))
os.environ['CPPTIFF_GPU_TIMEOUT'] = '1'
reset(NEED)
ta = threading.Thread(target=lent, args=('holder', T()), kwargs={'hold': 3.0}); ta.start()
time.sleep(0.5)
t0 = time.monotonic(); rb = lent('late', T(), hold=0.01); waited = time.monotonic() - t0
ta.join(30)
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['limit'] = {'timeout0': lim0, 'waited': round(waited, 3), 'late': rb, 'ok': lim0 == (30.0, 40.0) and 0.9 < waited < 2.0 and rb == (1, '')}
# 6. a refusal remembered: a call alone refused, then 5 calls back to back within the second: the whole block asked once
reset(NEED // 2)
del told[:]
for i in range(5):
    lent(f'r{i}', T(), hold=0.0)
whole = [a for a in asks if a[1] == NEED >> 20]
# (and the library told of each refusal: the allocator empties its cache first)
res['refusals'] = {'asks': asks[:12], 'told': told[:], 'ok': len(whole) == 1 and not whole[0][2] and len(told) == sum(not a[2] for a in asks) > 0}
# 7. after a wait in line the call's own checks run again: a capture begun meanwhile raises their error, nothing taken
reset(NEED)
class Capturing(Exception):
    pass
seen = {'n': 0}
def recheck():
    seen['n'] += 1
    raise Capturing('the stream is being captured (a stand-in)')
ta = threading.Thread(target=lent, args=('first', T()), kwargs={'hold': 1.0}); ta.start()
time.sleep(0.5)
rb = lent('checked', T(), recheck=recheck)
ta.join(30)
t = wr._lend_turn(0)
res['recheck'] = {'got': rb, 'seen': seen['n'], 'ok': rb[0] == 0 and 'Capturing' in rb[1] and seen['n'] == 1 and not t.queue and not t.flying
                  and starts('checked') == []}
# 8. the pause after an error that says work may still run is per GPU, and ends at a call there once the library says
# the work ended (the query 0; while it runs, 1, a call there is lent nothing); the
# block of the call that said so kept once (by the binding, with its memory)
reset(10 * NEED)
k8 = len(wr._kept_after_lost_work)
r_lost = lent('lost', T(0), lost=True)
lost_blocks = kept_blocks(k8)
asks.clear(); lent('gpu1', T(1)); other_gpu = [a for a in asks if a[2]]
asks.clear(); lent('gpu0', T(0)); paused = list(asks); s0 = starts('gpu0')
qv[0] = 0
asks.clear(); lent('gpu0 again', T(0)); after = [a for a in asks if a[2]]
res['pause'] = {'lost': r_lost, 'kept blocks': len(lost_blocks), 'gpu1': other_gpu, 'gpu0': (paused, s0), 'after': after,
                'ok': 'may still' in r_lost[1] and len(lost_blocks) == 1 and len(other_gpu) == 1 and paused == [] and s0 == [('gpu0', 0)]
                and len(after) == 1 and not wr._lend_lost_on(0)}
# 8b. the block kept after lost work goes back to its allocator once the library says the device's set-aside
# work has ended (the query 0): a call that works while that work runs (1) leaves it, and a call that fails "Not enough GPU
# memory" with no work left running, once the work has ended, releases it before its run once more
for h in kept_blocks():
    free(h.m, h)
wr._kept_after_lost_work.clear(); del wr._lend_kept[:]; wr._lend_lost.clear()
reset(10 * NEED)
k8b = len(wr._kept_after_lost_work)
lent('lost 8b', T(0), lost=True)
lost_blocks = kept_blocks(k8b)
held_lost = lost_blocks[0] if lost_blocks else None
def still_kept():
    return any(h is held_lost for h in wr._kept_after_lost_work) and any(e[3] is held_lost for e in wr._lend_kept)
c = make_call('while it runs', 0.0)
wr._lent_call(c, T(0), 'r', 64 * MiB, 0, [1], None, None)
before = still_kept()
qv[0] = 0
c = make_call('after it ended', 0.0, fail_first='x')
used_before = used['torch']
wr._lent_call(c, T(0), 'r', 64 * MiB, 0, [1], None, None)
after_fail = still_kept()
res['released'] = {'while it runs': before, 'after a failed call': after_fail, 'runs': c.n['seen'],
                   'used': (used_before >> 20, used['torch'] >> 20),
                   'ok': held_lost is not None and before and not after_fail and not wr._lend_kept and
                   used['torch'] == used_before - held_lost.n and len(c.n['seen']) == 2}
for h in kept_blocks():
    free(h.m, h)
wr._kept_after_lost_work.clear()
del wr._lend_kept[:]
# 8d. the pause after lost work: (K2) a call that entered the library before the loss and works while
# the lost work runs (the query 1) ends neither the pause nor releases the block; once the work has ended (0) the next
# call does both. (K5) an outcome not known (an
# interrupt with the library entered, nothing stored): the block kept, not entered for release, still kept after later
# calls that work. (K6) the allocator's whole budget is the kept block: the next call (paused: lent nothing) fails "Not
# enough GPU memory", which ends the pause and releases the block before its run once more, lent what it needed: it works
reset(NEED)
wr._lend_lost.clear(); del wr._lend_kept[:]
k2 = {}
inside, go = threading.Event(), threading.Event()
def slow_call(lend, ptr, nbytes, book):
    outcome, keep, kept, calls = book
    outcome[0] = False
    inside.set()
    go.wait(10)
    outcome[0], outcome[1] = True, NEED
    calls.pop(id(outcome), None)
# (work lost on another GPU before)
wr._lend_lose(9)
lent('warm 4', T(4)); lent('warm 4', T(4))
ta = threading.Thread(target=lambda: wr._lent_call(slow_call, T(4), 'r', 3 * MiB + 5, 0, [1], None, None, False, None))
ta.start()
inside.wait(10)
lost4 = lent('lost on 4', T(4), lost=True)
held4 = [e[3] for e in wr._lend_kept if e[1] == 4]
go.set(); ta.join(10)
k2['still paused after the earlier call'] = bool(wr._lend_lost_on(4))
k2['block still kept'] = bool(held4) and any(k is held4[0] for k in wr._kept_after_lost_work)
qv[4] = 0
after4 = lent('after on 4', T(4))
k2['pause ended by a later call'] = not wr._lend_lost_on(4)
k2['block released'] = not any(e[1] == 4 for e in wr._lend_kept)
res['pause by generation'] = {'got': {k: v for k, v in k2.items()}, 'lost': lost4[1][:60],
                              'ok': all(k2.values()) and after4 == (1, '')}
reset(10 * NEED)
k0 = len(wr._kept_after_lost_work)
wr._lend_lost.clear()
try:
    lent('unknown', T(), ends='entered')
except KeyboardInterrupt:
    pass
unk = [h for h in wr._kept_after_lost_work[k0:] if isinstance(h, Held)]
lent('after unknown', T()); lent('after unknown 2', T())
res['unknown outcome kept'] = {'kept': len(unk), 'entered': sum(1 for e in wr._lend_kept if any(e[3] is h for h in unk)),
                               'ok': len(unk) == 1 and not any(e[3] is unk[0] for e in wr._lend_kept)
                               and any(k is unk[0] for k in wr._kept_after_lost_work)}
for h in unk:
    free(h.m, h)
del wr._kept_after_lost_work[k0:]
reset(NEED)
wr._lend_lost.clear(); del wr._lend_kept[:]
lent('warm 6', T(6)); lent('warm 6', T(6))
lent('lost 6', T(6), lost=True)
paused6 = bool(wr._lend_lost_on(6))
k6 = make_call('k6', 0.0, fail_first='x')
def k6_ends(lend, ptr, nbytes, book):
    # (the lost work ends while the first run (paused: lent nothing) runs)
    qv[6] = 0
    return k6(lend, ptr, nbytes, book)
try:
    wr._lent_call(k6_ends, T(6), 'r', 64 * MiB, 0, [1], None, None)
    e6 = ''
except Exception as x:
    e6 = f'{type(x).__name__}: {x}'
res['run once more after lost work'] = {'paused': paused6, 'calls': k6.n['seen'], 'error': e6[:160], 'left': used['torch'] >> 20,
                                        'ok': paused6 and e6 == '' and len(k6.n['seen']) == 2 and k6.n['seen'][0][:2] == (1, False)
                                        and k6.n['seen'][1][:2] == (64, True) and not wr._lend_lost_on(6) and used['torch'] == 0}
wr._lend_lost.clear(); del wr._lend_kept[:]
# 8c. (outs and data) the out of a call whose work may still run, a tensor, kept by the binding: entered for release
# (allocator None: let go, not freed) and let go by a call that worked there once the library says the work ended; an
# out known only by its interface stays kept
reset(10 * NEED)
m_out, m_cai = T(0), Cai()
k8c = len(wr._kept_after_lost_work)
lent('lost out', m_out, lost=True)
lent('lost cai', m_cai, lost=True, nb=3 * MiB + 7)
entered = [e for e in wr._lend_kept if e[3] is m_out and e[2] is None]
c = make_call('after out', 0.0)
qv[0] = 0
wr._lent_call(c, T(0), 'r', 64 * MiB, 0, [1], None, None)
res['outs released'] = {'entered': len(entered), 'out still kept': any(k is m_out for k in wr._kept_after_lost_work),
                        'interface-only still kept': any(k is m_cai for k in wr._kept_after_lost_work),
                        'ok': len(entered) == 1 and not any(k is m_out for k in wr._kept_after_lost_work)
                        and any(k is m_cai for k in wr._kept_after_lost_work) and used['torch'] == 0}
for h in kept_blocks():
    free(h.m, h)
wr._kept_after_lost_work.clear()
del wr._lend_kept[:]
wr._lend_lost.clear()
# 9. who lends to memory known only by its interface
reset(10 * NEED, 10 * NEED)
devs = {'n': 0}
def dev_of(mem):
    devs['n'] += 1
    return 0
wr._lend_device_of = dev_of
wr._lend_lenders.clear(); wr._lend_boot.clear()
none = wr._Lend(Cai(), 'r', 64 * MiB, 0)
wr._lend_lenders[0] = ('cupy',)
one = wr._Lend(Cai(), 'r', 64 * MiB, 0)
wr._lend_lenders[0] = ('torch', 'cupy')
both = wr._Lend(Cai(), 'r', 64 * MiB, 0)
tensor_chain = wr._Lend(T(), 'r', 64 * MiB, 0).chain
cupy_chain = wr._Lend(C(), 'r', 64 * MiB, 0).chain
res['who'] = {'none': none.mode, 'one': one.chain, 'both': both.chain, 'tensor': tensor_chain, 'cupy': cupy_chain,
              'imported': [m for m in ('torch', 'cupy') if m in sys.modules],
              'ok': none.mode == -1 and one.chain == ('cupy',) and both.chain == ('torch', 'cupy') and tensor_chain == ('torch', 'cupy')
              and cupy_chain == ('cupy', 'torch') and not any(m in sys.modules for m in ('torch', 'cupy'))}
# 10. the lean path (P11): a call of a kind known to be small is decided inline in _read_gpu and _write_gpu by one
# lookup: no _Lend made, its memory's GPU looked up once, os.environ not read after the process's first GPU call, the binding called
# once with lend 1; CPPTIFF_GPU_LEND set after the first call changes nothing until _lend_off is None; a small call that
# fails "Not enough GPU memory" with no work left running is run once more, lent a block
reset(10 * NEED)
wr._lend_lenders[0] = ('torch', 'cupy')
bits = (8 * 8 * 8 * 2).bit_length()
for kind in 'rw':
    # (a write's key has its compression, order and tiling too: see _Lend)
    wr._lend_hints[(kind, 'torch', 0, bits) + (('none', 'C', False) if kind == 'w' else ())] = [1, 2 * MiB, 0]
made = {'n': 0}
_Lend0 = wr._Lend
class CountedLend(_Lend0):
    def __init__(self, *a, **k):
        made['n'] += 1
        _Lend0.__init__(self, *a, **k)
wr._Lend = CountedLend
class EnvCount:
    def __init__(self, env):
        self.env, self.n = env, 0
    def get(self, *a):
        self.n += 1
        return self.env.get(*a)
    def __getitem__(self, k):
        self.n += 1
        return self.env[k]
    def __contains__(self, k):
        self.n += 1
        return k in self.env
class OsProxy:
    def __init__(self, env):
        self.environ = env
    def __getattr__(self, name):
        return getattr(os, name)
env_count = EnvCount(os.environ)
first, warm, wfirst, wwarm = [], [], [], []
wr.pybind11_read_tiff_gpu = stand_in(first)
wr.pybind11_write_tiff_gpu = stand_in(wfirst)
wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
wr._write_gpu(os.path.join(ldir, 'w.tif'), CaiR(), 'none', 0, None, 1, 'C', None)
made0, devs0 = made['n'], devs['n']
wr.os = OsProxy(env_count)
wr.pybind11_read_tiff_gpu = stand_in(warm)
wr.pybind11_write_tiff_gpu = stand_in(wwarm)
for _ in range(20):
    wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
    wr._write_gpu(os.path.join(ldir, 'w.tif'), CaiR(), 'none', 0, None, 1, 'C', None)
wr.os = os
inline = {'first': first + wfirst, 'made': (made0, made['n']), 'device lookups': (devs0, devs['n']), 'environ reads': env_count.n}
# (P11's last part, below, makes a _Lend and looks the device up: the inline path's counts are the ones above)
os.environ['CPPTIFF_GPU_LEND'] = '0'
late, reread = [], []
wr.pybind11_read_tiff_gpu = stand_in(late)
wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
wr._lend_off = None
wr.pybind11_read_tiff_gpu = stand_in(reread)
wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
os.environ['CPPTIFF_GPU_LEND'] = '1'
wr._lend_off = None
again_seen = []
wr.pybind11_read_tiff_gpu = stand_in(again_seen, lambda n: n == 1)
try:
    wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
    e10 = ''
except Exception as e:
    e10 = str(e)
wr._Lend = _Lend0
wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = _rb0, _wb0
res['small'] = {**inline, 'warm': sorted(set(warm + wwarm)), 'calls': (len(warm), len(wwarm)), 'LEND=0 late': late, 'reread': reread,
                'again': again_seen, 'error': e10[:120], 'left': used['torch'],
                'ok': first == [(1, False)] and wfirst == [(1, False)] and inline['made'][1] == made0 and inline['device lookups'][1] == devs0 + 40
                and env_count.n == 0
                and set(warm + wwarm) == {(1, False)} and len(warm) == len(wwarm) == 20 and late == [(1, False)] and reread == [(-1, False)]
                and again_seen == [(1, False), (0, True)] and e10 == '' and used['torch'] == 0}
# 10b. memory known only by its interface, in a process with neither PyTorch nor CuPy loaded and no allocator
# lending: decided inline (lend -1, no _Lend made) after its type's first call, reads and writes; once PyTorch is loaded (a
# stand-in module) such a call takes the slow path again (a _Lend made), and a tensor's call is lent its block
class CaiN(CaiR):
    pass
reset(10 * NEED)
lenders0 = dict(wr._lend_lenders)
wr._lend_lenders.clear(); wr._lend_boot.clear()
wr._Lend = CountedLend
made['n'] = 0
seen_never = []
wr.pybind11_read_tiff_gpu = stand_in(seen_never)
wr.pybind11_write_tiff_gpu = stand_in(seen_never)
for _ in range(3):
    wr._read_gpu([(lname, [], CaiN())], 'C', 1, None)
    wr._write_gpu(os.path.join(ldir, 'w.tif'), CaiN(), 'none', 0, None, 1, 'C', None)
made_never = made['n']
import types as _types
sys.modules['torch'] = _types.ModuleType('torch')
try:
    made['n'] = 0
    wr._read_gpu([(lname, [], CaiN())], 'C', 1, None)
    made_after = made['n']
    asks.clear()
    lent_after = lent('tensor after the import', T(), hold=0.0)
    asks_after = list(asks)
finally:
    sys.modules.pop('torch', None)
wr._Lend = _Lend0
wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = _rb0, _wb0
wr._lend_lenders.update(lenders0)
res['interface only, nothing loaded'] = {'made': made_never, 'seen': seen_never, 'made after the import': made_after,
                                         'tensor after the import': [lent_after, asks_after],
                                         'ok': made_never == 1 and seen_never == [(-1, False)] * 7 and made_after == 1
                                               and lent_after == (1, '') and asks_after == [('torch', NEED >> 20, True)] and used['torch'] == 0}
# 12. a call's end as the binding reports it, and what is kept (the block, and the call's memory, here a stand-in): an
# interrupt once a clean outcome is stored keeps nothing and gives the block back; once an error that says work may still
# run is stored, the binding keeps both (once each); with the outcome not stored (an interrupt or an error converting
# it), both are kept; an interrupt before the library is called keeps the memory (cfbe5a8: unknown) and gives the block
# back; the binding's own refusal keeps nothing
reset(10 * NEED)
ended = {}
for how, lost_, want in (('interrupt', False, (0, 0, 0)), ('interrupt', True, (1, 1, 1)), ('interrupt-before', False, (1, 0, 0)),
                         ('entered', False, (1, 1, 1)), ('convert', False, (1, 1, 1)), ('argument', False, (0, 0, 0))):
    k0 = len(wr._kept_after_lost_work)
    m = T()
    try:
        lent(f'ends {how} {lost_}', m, ends=how, lost=lost_)
        got = 'no exception'
    except KeyboardInterrupt:
        got = 'KeyboardInterrupt'
    except UnicodeDecodeError:
        got = 'UnicodeDecodeError'
    new = wr._kept_after_lost_work[k0:]
    blocks = [h for h in new if isinstance(h, Held)]
    mems = [h for h in new if h is m]
    have = (len(mems), len(blocks), used['torch'] // NEED)
    ended[f'{how}{" (work may run)" if lost_ else ""}'] = (got, have, have == want)
    for h in blocks:
        free(h.m, h)
    del wr._kept_after_lost_work[k0:]
    # (the blocks freed here by hand: out of the release list too)
    del wr._lend_kept[:]
    wr._lend_lost.clear()
    wr._in_gpu_calls.clear()
res['ends'] = {'got': ended, 'ok': all(v[2] for v in ended.values())}
# 14. a read's outs and a write's data, through _read_gpu and _write_gpu, by how their binding ended: kept once it was
# called and its outcome is not known (an interrupt or an error converting it), or its error says work may still run,
# and after an interrupt before the library was called (unknown: cfbe5a8); not after a clean outcome, nor after the
# binding's own refusal; the same with CPPTIFF_GPU_LEND=0
class Mem:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (8, 8, 8), 'typestr': '<u2', 'version': 3,
                                         'strides': None}
def binding(how):
    def b(*a):
        book = a[4] if len(a) <= 8 else a[12]
        outcome, keep, kept, calls = book
        if how == 'argument':
            calls.pop(id(outcome), None)
            raise ValueError('out must have the shape read_tiff returns (a stand-in)')
        if how == 'interrupt-before':
            raise KeyboardInterrupt
        outcome[0] = False
        if how == 'entered':
            raise KeyboardInterrupt
        if how == 'convert':
            raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'a stand-in')
        if how == 'interrupt-lost':
            kept.extend(keep)
            outcome[0] = 'GPU: the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (1 s); its work may still write into out'
        else:
            outcome[0] = True
        calls.pop(id(outcome), None)
        if how == 'interrupt-lost':
            error_and_ctrl_c(RuntimeError(outcome[0]))
        raise KeyboardInterrupt
    return b
_rb, _wb, _nv = wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu, wr._find_nvcomp
wr._find_nvcomp = lambda: None
wr._lend_lenders.clear()
outs, tdir = {}, __import__('tempfile').mkdtemp()
fname = os.path.join(tdir, 'none.tif')
open(fname, 'wb').close()
want_outs = {'interrupt-before': True, 'entered': True, 'convert': True, 'interrupt-lost': True, 'interrupt': False, 'argument': False}
for how, lend0 in [(h, False) for h in want_outs] + [('interrupt-lost', True), ('entered', True), ('interrupt', True)]:
    wr.pybind11_read_tiff_gpu = wr.pybind11_write_tiff_gpu = binding(how)
    if lend0:
        os.environ['CPPTIFF_GPU_LEND'] = '0'
        wr._lend_off = None
    for what in ('read', 'write'):
        m = Mem()
        k0 = len(wr._kept_after_lost_work)
        try:
            if what == 'read':
                wr._read_gpu([(fname, [], m)], 'C', 1, None)
            else:
                wr._write_gpu(os.path.join(tdir, 'w.tif'), m, 'none', 0, None, 1, 'C', None)
            g = 'no exception'
        except KeyboardInterrupt:
            g = 'KeyboardInterrupt'
        except Exception as e:
            g = type(e).__name__
        outs[f'{what} {how}{" LEND=0" if lend0 else ""}'] = (g, any(x is m for x in wr._kept_after_lost_work[k0:]))
        del wr._kept_after_lost_work[k0:]
        wr._in_gpu_calls.clear()
    os.environ['CPPTIFF_GPU_LEND'] = '1'
    wr._lend_off = None
wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu, wr._find_nvcomp = _rb, _wb, _nv
res['outs kept'] = {'got': outs, 'ok': all(v[1] == want_outs[k.split(' ')[1]] for k, v in outs.items())}
# 14d. (N3) an interrupt raised as a call whose error says its work may still run returns: lending paused on its GPU all
# the same, on the slow path (a lent call), the inline small path (lend 1) and the inline path of memory that found no
# allocator (lend -1)
wr._lend_lost.clear(); del wr._lend_kept[:]
n3 = {}
reset(10 * NEED)
try:
    lent('n3 slow', T(), ends='interrupt', lost=True)
except KeyboardInterrupt:
    pass
n3['slow'] = bool(wr._lend_lost_on(0)) and wr._gpu_lost_work(0)
wr._lend_lost.clear(); del wr._lend_kept[:]
wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
used['torch'] = 0
# (an interrupt with the outcome not known, the library entered: paused too, as cpp-zarr's wrapper does)
try:
    lent('n3 unknown', T(), ends='entered')
except KeyboardInterrupt:
    pass
n3['unknown'] = wr._gpu_lost_work(0)
wr._lend_lost.clear(); del wr._lend_kept[:]
wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held)]
used['torch'] = 0
for name, mk in (('small', CaiR), ('no allocator', Mem)):
    wr.pybind11_read_tiff_gpu = binding('interrupt-lost')
    try:
        wr._read_gpu([(fname, [], mk())], 'C', 1, None)
    except KeyboardInterrupt:
        pass
    wr.pybind11_read_tiff_gpu = _rb
    n3[name] = bool(wr._lend_lost_on(0))
    wr._lend_lost.clear(); del wr._lend_kept[:]
    wr._kept_after_lost_work[:] = []
    wr._in_gpu_calls.clear()
# (the same order as cpp-zarr's wrapper, an interrupt raised at the binding's call site once the library stored
# "work may still run": _gpu_lost_work True after it; with CPPTIFF_GPU_LEND=0 too, and False once a call begun after it
# on PyTorch memory works there)
os.environ['CPPTIFF_GPU_LEND'] = '0'
wr._lend_off = None
wr.pybind11_read_tiff_gpu = binding('interrupt-lost')
try:
    wr._read_gpu([(fname, [], Mem())], 'C', 1, None)
except KeyboardInterrupt:
    pass
wr.pybind11_read_tiff_gpu = _rb
os.environ['CPPTIFF_GPU_LEND'] = '1'
wr._lend_off = None
n3['LEND=0 lost'] = wr._gpu_lost_work(0)
wr._kept_after_lost_work[:] = []
wr._in_gpu_calls.clear()
reset(10 * NEED)
lent('n3 after', T(), hold=0.0)
n3['after a call that works'] = wr._gpu_lost_work(0)
wr._lend_lost.clear(); del wr._lend_kept[:]
used['torch'] = 0
res['interrupt as a lost call returns'] = {'got': n3, 'ok': n3 == {'slow': True, 'unknown': True, 'small': True, 'no allocator': True, 'LEND=0 lost': True,
                                                                     'after a call that works': False}}
# 14e. the out of a lost call (a tensor, so entered for release whatever context it ran in) stays kept while the
# library says the work runs (1) and is let go once it says it ended (0)
i5o = {}
for name, ans in (('while it runs', 1), ('after it ended', 0)):
    reset(10 * NEED)
    wr._lend_lost.clear(); del wr._lend_kept[:]
    m5 = T()
    lent('i5o lost', m5, hold=0.0, lost=True)
    qv[0] = ans
    lent('i5o after', T(), hold=0.0)
    i5o[name] = any(h is m5 for h in wr._kept_after_lost_work)
    wr._lend_lost.clear(); del wr._lend_kept[:]
    wr._kept_after_lost_work[:] = [h for h in wr._kept_after_lost_work if not isinstance(h, Held) and h is not m5]
    used['torch'] = 0
res['out of a lost call kept until the work ends'] = {'got': i5o, 'ok': i5o == {'while it runs': True, 'after it ended': False}}
# 14b. the registry entry made before the binding (the fail-safe keep): a binding that raises KeyboardInterrupt
# before it stores an outcome, and the wrapper's handler (_gpu_call_ended) interrupted at once, as an interrupt raised
# when its except block is entered: the out (or the data) is still held, in _in_gpu_calls, at each place that makes
# the entry (_gpu_bound, and _read_gpu's and _write_gpu's inline paths)
def kb_binding(*a):
    raise KeyboardInterrupt
def kb_ended(*a):
    raise KeyboardInterrupt
_ended0 = wr._gpu_call_ended
held_by_place = {}
for place in ('slow', 'read inline', 'write inline'):
    wr._in_gpu_calls.clear()
    m = Mem()
    wr._gpu_call_ended = kb_ended
    try:
        if place == 'slow':
            wr._gpu_bound(lambda lend, ptr, nb, book: kb_binding(), [m], 0, 0, 0)
        else:
            wr.pybind11_read_tiff_gpu = wr.pybind11_write_tiff_gpu = kb_binding
            os.environ['CPPTIFF_GPU_LEND'] = '0'
            wr._lend_off = None
            if place == 'read inline':
                wr._read_gpu([(fname, [], m)], 'C', 1, None)
            else:
                wr._write_gpu(os.path.join(tdir, 'w.tif'), m, 'none', 0, None, 1, 'C', None)
    except KeyboardInterrupt:
        pass
    finally:
        wr._gpu_call_ended = _ended0
        os.environ['CPPTIFF_GPU_LEND'] = '1'
        wr._lend_off = None
        wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = _rb, _wb
    held_by_place[place] = any(any(o is m for o in v[1]) for v in list(wr._in_gpu_calls.values()))
    wr._in_gpu_calls.clear()
res['registry before the binding'] = {'held': held_by_place, 'ok': all(held_by_place.values())}
# 14c. no allocator asked while the call's own stream is being captured (_lend_stream_captured true for it): a lent
# read's admit, a write's admit and the run once more at the head of the line (again) ask _lend_alloc nothing, and the
# calls run with no block; with it answering false the same calls ask
_captured0 = wr._lend_stream_captured
cap = {}
for captured in (True, False):
    wr._lend_stream_captured = lambda h, device, c=captured: c
    got = {}
    for name, kind, ff in (('read', 'r', None), ('write', 'w', None), ('again', 'r', 'x')):
        reset(10 * NEED)
        c = make_call('cap ' + name, 0.0, fail_first=ff, write=kind == 'w')
        try:
            wr._lent_call(c, T(), kind, 64 * MiB, 0, [1], None, None)
        except Exception:
            pass
        got[name] = (len(asks), [x[1] for x in c.n['seen']])
    cap[captured] = got
wr._lend_stream_captured = _captured0
res['capture before a block'] = {'captured': cap[True], 'not': cap[False],
                                 'ok': all(v[0] == 0 and not any(v[1]) for v in cap[True].values())
                                 and all(v[0] >= 1 for v in cap[False].values())}
# 11b. without the NVIDIA driver (ctypes asked for a name that does not exist in place of libcuda.so.1, as on a machine
# with none): 200 calls on memory known only by its interface leave nothing for the collector (each ctypes.CDLL that
# fails leaves a class in a reference cycle; the driver is tried once a process, here by a first call before the count),
# the collector off meanwhile
import ctypes
_cdll0 = ctypes.CDLL.__init__
def _no_driver(self, name, *a, **k):
    _cdll0(self, 'libcuda_not_here.so.1' if name == 'libcuda.so.1' else name, *a, **k)
saved = (list(wr._gpu_cuda), list(wr._lend_gpus), dict(wr._lend_lenders), wr._lend_device_of)
wr._gpu_cuda.clear(); wr._lend_gpus.clear()
# (the wrapper's own device lookup, which case 9 stood in for: it is what asks the driver)
wr._lend_device_of = _lend_device_of0
reset(10 * NEED)
wr._lend_lenders[0] = ('torch',)
gc.collect()
ctypes.CDLL.__init__ = _no_driver
try:
    first = lent('no driver, first', Cai(), hold=0)
    gc.collect()
    gc.disable()
    nd = [first] + [lent('no driver', Cai(), hold=0) for _ in range(199)]
    unreachable_nd = gc.collect()
finally:
    gc.enable()
    ctypes.CDLL.__init__ = _cdll0
    wr._gpu_cuda[:], wr._lend_gpus[:] = saved[0], saved[1]
    wr._lend_lenders.clear(); wr._lend_lenders.update(saved[2])
    wr._lend_device_of = saved[3]
res['no driver'] = {'calls': len(nd), 'errors': sorted(set(e for _, e in nd if e))[:3], 'unreachable': unreachable_nd,
                    'ok': len(nd) == 200 and not any(e for _, e in nd) and unreachable_nd == 0}
# self 10. nothing for the collector: 300 calls that work, 100 that fail and are run once more, 100 with
# CPPTIFF_GPU_LEND=0. (Every function this count's calls make is made inside a function: a free-threaded build (3.13t
# on) counts each function made by top-level code, such as this one's, with deferred reference counting, so that only
# the collector frees it, with what it holds, though it is in no cycle; in check 11 too)
def always_failing(c):
    def always(lend, ptr, nbytes, book):
        c.n['runs'] = 0
        return c(lend, ptr, nbytes, book)
    return always
reset(10 * NEED)
lent('gc', T(), hold=0)
gc.collect()
gc.disable()
for _ in range(300):
    lent('gc', T(), hold=0)
for _ in range(100):
    c = make_call('gc fail', 0.0, fail_first='x')
    try:
        wr._lent_call(always_failing(c), T(), 'r', 64 * MiB, 0, [1], None, None)
    except RuntimeError:
        pass
os.environ['CPPTIFF_GPU_LEND'] = '0'
wr._lend_off = None
gc0 = []
wr.pybind11_read_tiff_gpu = stand_in(gc0)
for _ in range(100):
    wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
wr.pybind11_read_tiff_gpu = _rb0
os.environ['CPPTIFF_GPU_LEND'] = '1'
wr._lend_off = None
n10 = gc.collect()
gc.enable()
t = wr._lend_turn(0)
res['self collector'] = {'unreachable': n10, 'left': (len(t.queue), len(t.flying), used['torch']),
                         'ok': n10 == 0 and not t.queue and not t.flying and used['torch'] == 0}
# 11. 16 threads x 200 calls, random sizes and holds, both allocators: all end, never over budget, nothing left after
reset(3 * NEED, 2 * NEED)
wr._lend_lenders[0] = ('torch', 'cupy')
gc.collect()
errors = []
def worker(i):
    rnd = random.Random(i)
    for k in range(200):
        mem = (T(), C(), Cai())[rnd.randrange(3)]
        need = rnd.choice((NEED // 2, NEED, 2 * NEED))
        r = lent(f'w{i}', mem, hold=rnd.random() * 0.002, kind='rw'[k % 2], need=need,
                 fail_first='x' if rnd.random() < 0.02 else None)
        if r[1]:
            errors.append(r[1][:100])
t0 = time.monotonic()
th = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
[t.start() for t in th]; [t.join(120) for t in th]
alive = sum([t.is_alive() for t in th])
del th
t = wr._lend_turn(0)
unreachable = gc.collect()
res['many'] = {'seconds': round(time.monotonic() - t0, 2), 'alive': alive, 'errors': errors[:3], 'most': most['out'] >> 20,
               'left': (len(t.queue), len(t.flying), used['torch'], used['cupy']), 'unreachable': unreachable,
               'ok': alive == 0 and not errors and most['out'] <= 5 * NEED and not t.queue and not t.flying and used == {'torch': 0, 'cupy': 0}
               and unreachable == 0}
# 15. (near the end: with the fault it blocks the line for the rest of the process) an entry left in the line by a call
# that has gone (its thread ended): the next call does not wait for its limit
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
reset(NEED)
gone_owner = []
gone_thread = threading.Thread(target=lambda: gone_owner.append(wr._lend_me()))
gone_thread.start(); gone_thread.join()
class Gone:
    done, expires, owner = False, None, gone_owner[0]
t = wr._lend_turn(0)
ghost = Gone()
t.queue.append(ghost)
t.flying[ghost] = None
used['torch'] = NEED
t0 = time.monotonic(); rb = lent('after a ghost', T(), hold=0.01); waited = time.monotonic() - t0
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['dead entry'] = {'waited': round(waited, 3), 'next': rb, 'left': (len(t.queue), len(t.flying)),
                     'ok': waited < 1.0 and rb == (1, '') and not t.queue and not t.flying}
used['torch'] = 0
# 15b. an entry left by an earlier call of this very thread (a second interrupt in its leave()), with
# CPPTIFF_GPU_TIMEOUT=0 (no expiry): the thread's next call does not wait for it (a watchdog takes it out after 5 s)
os.environ['CPPTIFF_GPU_TIMEOUT'] = '0'
reset(NEED)
class Mine:
    done, expires, owner = False, None, wr._lend_me()
mine = Mine()
t.queue.append(mine)
t.flying[mine] = None
used['torch'] = NEED
rescued = []
def rescue():
    if mine in t.queue or mine in t.flying:
        rescued.append(1)
        if mine in t.queue:
            t.queue.remove(mine)
        t.flying.pop(mine, None)
        t.wake()
dog = threading.Timer(5, rescue)
dog.start()
t0 = time.monotonic(); rb = lent('after its own thread\'s entry', T(), hold=0.01); waited = time.monotonic() - t0
dog.cancel()
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['own thread\'s entry'] = {'waited': round(waited, 3), 'next': rb, 'rescued': bool(rescued), 'left': (len(t.queue), len(t.flying)),
                              'ok': waited < 1.0 and rb == (1, '') and not rescued and not t.queue and not t.flying}
used['torch'] = 0
# 15c. an entry without the attributes the pruning reads: taken as live, the call behind it waits and goes on once it
# is taken out, with no AttributeError
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
reset(NEED)
class Bare:
    pass
bare = Bare()
t.queue.append(bare)
got_b = {}
thb = threading.Thread(target=lambda: got_b.setdefault('r', lent('behind a bare entry', T(), hold=0.01)))
thb.start()
time.sleep(0.3)
lined = len(t.queue)
t.queue.remove(bare)
t.wake()
thb.join(30)
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['bare entry'] = {'lined': lined, 'next': got_b.get('r'), 'left': (len(t.queue), len(t.flying)),
                     'ok': lined == 2 and got_b.get('r') == (1, '') and not t.queue and not t.flying}
# 15d. a live waiter dropped from the line by another thread's waiting call (here its expiry set past while it waits):
# it goes back in line and gets its turn, no IndexError once the line empties. 15e: a stale expiry from admit (a long
# first run) is counted again when the call waits, so it is not dropped. (A live call under way, a stand-in, keeps
# both waiting until it is let go)
os.environ['CPPTIFF_GPU_TIMEOUT'] = '5'
_exp0 = wr._lend_expiry
for case in ('15d', '15e'):
    reset(NEED)
    used['torch'] = NEED
    t = wr._lend_turn(0)
    stop = threading.Event()
    holder_owner, holder_up = [], threading.Event()
    holder_th = threading.Thread(target=lambda: (holder_owner.append(wr._lend_me()), holder_up.set(), stop.wait()))
    holder_th.start()
    holder_up.wait(10)
    class Busy:
        done, expires, owner = False, None, holder_owner[0]
    busy = Busy()
    t.flying[busy] = None
    got_w = {}
    if case == '15e':
        calls_e = {'n': 0}
        def stale(kind, nbytes):
            calls_e['n'] += 1
            return wr._now() - 1.0 if calls_e['n'] == 1 else _exp0(kind, nbytes)
        wr._lend_expiry = stale
    tha = threading.Thread(target=lambda: got_w.setdefault('a', lent('waiter a', T(), hold=0.01)))
    tha.start()
    t0 = time.monotonic()
    while not t.queue and time.monotonic() - t0 < 5:
        time.sleep(0.005)
    wr._lend_expiry = _exp0
    if case == '15d' and t.queue:
        t.queue[0].expires = wr._now() - 1.0
    thb = threading.Thread(target=lambda: got_w.setdefault('b', lent('waiter b', T(), hold=0.01)))
    thb.start()
    time.sleep(0.5)
    in_line = len(t.queue)
    t.flying.pop(busy, None)
    used['torch'] = 0
    stop.set()
    t.wake()
    tha.join(30); thb.join(30); holder_th.join(5)
    res[case + (' pruned live waiter' if case == '15d' else ' stale expiry')] = {
        'in line before': in_line, 'a': got_w.get('a'), 'b': got_w.get('b'), 'left': (len(t.queue), len(t.flying)),
        'ok': got_w.get('a') == (1, '') and got_w.get('b') == (1, '') and not t.queue and not t.flying}
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
used['torch'] = 0
# 13. (last: with the fault it leaves the line blocked for the rest of the process) S1: give() raises (its free fails):
# the call still leaves the line, and a later call does not wait for its limit
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
reset(NEED)
_free0 = wr._lend_free
def free_fails(m, held):
    raise KeyboardInterrupt
wr._lend_free = free_fails
try:
    lent('give fails', T(), hold=0.01)
    g1 = 'no exception'
except KeyboardInterrupt:
    g1 = 'KeyboardInterrupt'
wr._lend_free = _free0
t = wr._lend_turn(0)
left = (len(t.queue), len(t.flying))
t0 = time.monotonic(); rb = lent('after give fails', T(), hold=0.01); waited = time.monotonic() - t0
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['give fails'] = {'got': g1, 'left in line': left, 'next waited': round(waited, 3), 'next': rb,
                     'ok': g1 == 'KeyboardInterrupt' and left == (0, 0) and waited < 1.0 and rb == (1, '')}
used['torch'] = 0
res['first calls'] = {'got': warm_first, 'ok': all(r == (1, '') for r in warm_first)}
# 6b. a write whose block the wrapper gave back to that allocator takes it with one look at its cache: the questions (the
# device's free memory; the cache apart) counted by thread; a block given back, then the same write: nothing asked, the block whole; two
# writes at once with one block given back and room for one: one takes it unasked, the other asks, takes none and is
# refused nothing; the cache emptied behind a count of two (its stand-in's cache cleared): the count not gone by, the
# room asked and found short, no block and no refusal, the short second started, and in it no question; after it, the
# next write asks again
questions = []
cache_asked = []
def cached_q(m, device):
    with lock:
        cache_asked.append(threading.current_thread().name)
    return _cached_stand(m, device)
_rooms_stand = wr._lend_rooms
def rooms_q(chain, device):
    with lock:
        questions.append(threading.current_thread().name)
    return _rooms_stand(chain, device)
wr._lend_cached, wr._lend_rooms = cached_q, rooms_q
idle = getattr(wr, '_lend_idle', {})
W = [NEED]
def nidle(dev=0, n=None):
    return len(idle.get(('torch', dev, W[0] if n is None else n), []))
b6 = {}
def wseen(name, hold=0.0):
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        with lock:
            b6.setdefault(name, []).append((lend, ptr != 0, nbytes >> 20))
        time.sleep(hold)
        # (the need reported is the block's size, so that the kind's block keeps its size through these cases)
        outcome[0], outcome[1] = True, (nbytes if ptr else W[0])
        calls.pop(id(outcome), None)
    return call
reset(10 * NEED)
wr._lent_call(wseen('given'), T(), 'w', 64 * MiB, 0, [1], None, None)
W[0] = (b6.get('given') or [(0, True, NEED >> 20)])[0][2] * MiB
after_given = nidle()
questions.clear(); asks.clear(); cache_asked.clear()
wr._lent_call(wseen('again'), T(), 'w', 64 * MiB, 0, [1], None, None)
res['6b given back, taken unasked'] = {'got': [b6.get('given'), b6.get('again'), after_given, list(questions), len(cache_asked), list(asks), nidle()],
                                       'ok': after_given == 1 and b6.get('again') == [(0, True, W[0] >> 20)] and not questions and len(cache_asked) == 1
                                       and asks == [('torch', W[0] >> 20, True)] and nidle() == 1 and used['torch'] == 0}
def pair(b):
    reset(b, keep_idle=True)
    questions.clear()
    b6.pop('a', None); b6.pop('b', None)
    th = [threading.Thread(target=wr._lent_call, name=nm, args=(wseen(nm, 0.3), T(), 'w', 64 * MiB, 0, [1], None, None))
          for nm in ('a', 'b')]
    for t in th:
        t.start()
        time.sleep(0.05)
    [t.join(30) for t in th]
    return {'a': b6.get('a'), 'b': b6.get('b'), 'asked by': sorted(set(questions)), 'asks': list(asks), 'count after': nidle()}
p1 = pair(W[0])
p2 = pair(10 * W[0])
res['6b two writes, one block given back'] = {
    'room for one': p1, 'room for both': p2,
    'ok': p1['a'] == [(0, True, W[0] >> 20)] and p1['b'] == [(0, False, 0)] and p1['asked by'] == ['b']
          and p1['asks'] == [('torch', W[0] >> 20, True)] and p1['count after'] == 1
          and p2['a'] == [(0, True, W[0] >> 20)] and p2['b'] == [(0, True, W[0] >> 20)] and p2['asked by'] == ['b']
          and p2['count after'] == 2 and used['torch'] == 0}
idle.setdefault(('torch', 0, 7 * MiB), []).append(1)
idle.setdefault(('torch', 1, W[0]), []).append(1)
reset(W[0] // 2, keep_idle=True)
torch_cache.clear()
before6b = (nidle(), nidle(0, 7 * MiB), nidle(1))
questions.clear(); b6.pop('stale', None); b6.pop('in the second', None); b6.pop('after it', None)
t_ref = time.monotonic()
wr._lent_call(wseen('stale'), T(), 'w', 64 * MiB, 0, [1], None, None)
counts = (nidle(), nidle(0, 7 * MiB), nidle(1))
short = wr._lend_short.get(('torch', 0))
q1, a1 = list(questions), list(asks)
questions.clear(); asks.clear()
wr._lent_call(wseen('in the second'), T(), 'w', 64 * MiB, 0, [1], None, None)
q2, a2 = list(questions), list(asks)
time.sleep(max(0.0, 1.05 - (time.monotonic() - t_ref)))
questions.clear(); asks.clear()
wr._lent_call(wseen('after it'), T(), 'w', 64 * MiB, 0, [1], None, None)
q3 = list(questions)
res['6b cache emptied behind the count'] = {
    'first': [b6.get('stale'), q1, a1, counts, short is not None], 'in the second': [b6.get('in the second'), q2, a2],
    'after it': [b6.get('after it'), q3],
    'ok': b6.get('stale') == [(0, False, 0)] and not a1 and len(q1) == 1 and counts == before6b == (2, 1, 1)
          and short is not None and short[0] == W[0] and b6.get('in the second') == [(0, False, 0)] and not q2 and not a2
          and b6.get('after it') == [(0, False, 0)] and len(q3) >= 1 and used['torch'] == 0}
# 6c. one write at a time asks its allocator: two writes at once with no block given back, the room for one block and
# the spare, and a question about the room that takes 0.2 s (as the driver's beside allocations): the second waits for
# the first's question and request, is told the room without that block and asks for none, so that no request is
# refused (both were told of the same room, and the second was refused the block the first took)
def rooms_slow(chain, device):
    r = _rooms_stand(chain, device)
    time.sleep(0.2)
    return r
wr._lend_rooms = rooms_slow
idle.clear()
reset(W[0] + wr._LEND_WRITE_SPARE)
b6.pop('c1', None); b6.pop('c2', None)
th = [threading.Thread(target=wr._lent_call, name=nm, args=(wseen(nm, 0.3), T(), 'w', 64 * MiB, 0, [1], None, None))
      for nm in ('c1', 'c2')]
for t in th:
    t.start()
    time.sleep(0.05)
[t.join(30) for t in th]
res['6c one write asks at a time'] = {
    'got': [b6.get('c1'), b6.get('c2'), list(asks)],
    'ok': b6.get('c1') == [(0, True, W[0] >> 20)] and b6.get('c2') == [(0, False, 0)]
          and asks == [('torch', W[0] >> 20, True)] and used['torch'] == 0 and not any(t.is_alive() for t in th)}
wr._lend_cached, wr._lend_rooms = _cached_stand, _rooms_stand
idle.clear()
# 6d. a call is under way before it looks at the line: a read that is held up for 0.3 s between its look at the line and
# its block (its capture check slowed), and a call whose first run fails "Not enough GPU memory" meanwhile, so that its
# run once more comes to the head of the line: that run waits for the read's end (entered only after its look at the
# line, the read was not seen, and the run once more took its turn as if alone, beside the read)
_cap0 = wr._Lend.capturing
def cap_slow(self, m):
    if threading.current_thread().name == 'gapA':
        time.sleep(0.3)
    return _cap0(self, m)
wr._Lend.capturing = cap_slow
reset(10 * NEED)
ta = threading.Thread(target=lent, name='gapA', args=('gapA', T()), kwargs={'hold': 0.3})
ta.start()
time.sleep(0.1)
c_h = make_call('gapH', 0.0, fail_first='x')
wr._lent_call(c_h, T(), 'r', 64 * MiB, 0, [1], None, None)
ta.join(30)
wr._Lend.capturing = _cap0
res['6d under way before the line is looked at'] = {
    'got': {'the read ended': round(at('end', 'gapA') - at('start', 'gapA'), 2), 'the run once more began after it by': round(at('start', 'gapH', 2) - at('end', 'gapA'), 3),
            'runs': c_h.n['runs']},
    'ok': c_h.n['runs'] == 2 and at('start', 'gapH', 2) >= at('end', 'gapA') and not ta.is_alive() and used['torch'] == 0}
# 6e. a lent write made on the thread of another lent write that is asking its allocator (the caller's own code run
# inside the request, as an out-of-memory observer or a finalizer, or inside the question about the room): it lends
# nothing, as with CPPTIFF_GPU_LEND=0, and returns, and so does the write it was made in (it waited for ever on its own thread's lock). On GPU 6, the
# outer write on a thread of its own, given 5 s, so that a hang fails this check and leaves the rest alone
reset(10 * NEED)
b6e = {}
def wseen6(name):
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        with lock:
            b6e.setdefault(name, []).append((lend, ptr != 0, nbytes >> 20))
        time.sleep(0.01)
        outcome[0], outcome[1] = True, NEED
        calls.pop(id(outcome), None)
    return call
def write6(name):
    wr._lent_call(wseen6(name), T(6), 'w', 64 * MiB, 0, [1], None, None)
    return 'returned'
write6('warm1'); write6('warm2')
armed6 = {'alloc': False, 'rooms': False}
nested6 = {}
_alloc6, _rooms6 = wr._lend_alloc, wr._lend_rooms
def alloc6(m, n, device, stream, grant=None):
    if armed6['alloc'] and device == 6:
        armed6['alloc'] = False
        nested6['alloc'] = write6('inner alloc')
    return _alloc6(m, n, device, stream)
def rooms6(chain, device):
    if armed6['rooms'] and device == 6:
        armed6['rooms'] = False
        nested6['rooms'] = write6('inner rooms')
    return _rooms6(chain, device)
wr._lend_alloc, wr._lend_rooms = alloc6, rooms6
got6 = {}
for where in ('alloc', 'rooms'):
    reset(10 * NEED)
    if where == 'rooms':
        # (no block given back to take unasked: the outer write asks the room)
        wr._lend_idle.clear()
    armed6[where] = True
    t0 = time.monotonic()
    th6 = threading.Thread(target=write6, args=('outer ' + where,), daemon=True)
    th6.start()
    th6.join(5)
    got6[where] = {'returned': not th6.is_alive(), 's': round(time.monotonic() - t0, 2), 'nested': nested6.get(where),
                   'inner': b6e.get('inner ' + where), 'outer': b6e.get('outer ' + where)}
wr._lend_alloc, wr._lend_rooms = _alloc6, _rooms6
res['6e a lent write made inside another one\'s request'] = {
    'got': got6,
    'ok': all(g['returned'] and g['nested'] == 'returned' and g['inner'] == [(-1, False, 0)] and g['outer'] is not None
              and g['s'] < 5 for g in got6.values())}
# 6g. CuPy's pool is asked only for a block it holds: with the device holding half a block and nothing given back, a read
# of CuPy memory is not refused its whole block first (the pool would ask the device, free its chunks and collect garbage
# before it refused): it asks for the half at once; with a block of its size given back, it asks for that
reset(0, 10 * NEED)
lent('g warm', C(), kind='r'); lent('g warm', C(), kind='r')
reset(0, NEED // 2)
r_g1 = lent('g half', C(), hold=0.0, kind='r')
a_g1 = list(asks)
reset(0, NEED)
r_g2 = lent('g whole', C(), hold=0.0, kind='r')
asks.clear()
r_g3 = lent('g again', C(), hold=0.0, kind='r')
a_g3 = list(asks)
res['6g CuPy asked only for what it holds'] = {
    'got': {'half': [r_g1, a_g1], 'whole then again': [r_g2, r_g3, a_g3]},
    'ok': r_g1[1] == '' and a_g1 == [('cupy', (NEED // 2) >> 20, True)] and r_g2[1] == '' and r_g3[1] == ''
          and a_g3 == [('cupy', NEED >> 20, True)] and used['cupy'] == 0}
# 6h. A counted block that the pool no longer holds is not asked for: after a block was given back, CuPy's pool emptied
# behind the count (its free bytes 0) and the device holding half a block, a read asks for the half at once and is
# refused nothing (gone by the count alone, the whole block was asked for and refused)
# (reads of a size of their own, 3 MiB, so that the block asked for is what these cases' calls need: learnt at ease)
_cached_real = wr._lend_cached
pool_free = {'n': 0}
wr._lend_cached = lambda m, device: pool_free['n'] if m == 'cupy' else _cached_real(m, device)
NBH = 3 * MiB
reset(0, 10 * NEED)
lent('h warm', C(), hold=0.0, kind='r', nb=NBH); lent('h warm', C(), hold=0.0, kind='r', nb=NBH)
reset(0, NEED)
r_h0 = lent('h whole', C(), hold=0.0, kind='r', nb=NBH)
budget['cupy'] = NEED // 2
asks.clear()
r_h1 = lent('h emptied', C(), hold=0.0, kind='r', nb=NBH)
a_h1 = list(asks)
# (and with the pool's free bytes holding it, the counted block is asked for although the device has no room for it)
reset(0, NEED)
r_h2 = lent('h whole', C(), hold=0.0, kind='r', nb=NBH)
pool_free['n'] = NEED
_rooms_h = wr._lend_rooms
wr._lend_rooms = lambda chain, device: {m: pool_free['n'] for m in chain}
asks.clear()
r_h3 = lent('h counted', C(), hold=0.0, kind='r', nb=NBH)
a_h3 = list(asks)
wr._lend_rooms = _rooms_h
pool_free['n'] = 0
res['6h a counted block the pool no longer holds is not asked for'] = {
    'got': {'emptied': [r_h0, r_h1, a_h1], 'held': [r_h2, r_h3, a_h3]},
    'ok': r_h0[1] == '' and r_h1[1] == '' and a_h1 == [('cupy', (NEED // 2) >> 20, True)] and r_h2[1] == '' and r_h3[1] == ''
          and a_h3 == [('cupy', NEED >> 20, True)] and used['cupy'] == 0}
# 6i. A block given back while the pool was refusing another request is not forgotten: a request of twice the block is
# refused (the stand-in gives a block back, as a call that ended meanwhile, before it refuses); the next read is lent
# that block whole, the device having no room for it (forgotten, the block was never asked for again while the device
# was short: every later read took a part of it, for good)
reset(0, NEED)
r_i0 = lent('i whole', C(), hold=0.0, kind='r', nb=NBH)
_alloc_i = wr._lend_alloc
def alloc_i(m, n, device, stream, grant=None):
    if n > NEED:
        # (a call's end during the refusal: its block back in the pool, counted)
        wr._lend_idle.setdefault(('cupy', device, NEED), []).append(wr._now())
        pool_free['n'] = NEED
        asks.append((m, n >> 20, False))
        raise RuntimeError('CUDA out of memory (a stand-in)')
    return _alloc_i(m, n, device, stream)
wr._lend_alloc = alloc_i
ld = wr._Lend(C(), 'r', NBH, 0)
ld.frm = 'cupy'
took_i = ld.take(2 * NEED)
wr._lend_alloc = _alloc_i
wr._lend_rooms = lambda chain, device: {m: pool_free['n'] for m in chain}
asks.clear()
wr._lend_refused.clear()
r_i1 = lent('i after', C(), hold=0.0, kind='r', nb=NBH)
a_i1 = list(asks)
wr._lend_rooms = _rooms_h
pool_free['n'] = 0
res['6i a block given back during a refusal is not forgotten'] = {
    'got': [r_i0, took_i, r_i1, a_i1],
    'ok': r_i0[1] == '' and took_i is False and r_i1[1] == '' and a_i1 == [('cupy', NEED >> 20, True)] and used['cupy'] == 0}
# 6j. One call at a time asks whether CuPy's pool holds its block and takes it: of two reads that start together with
# the device holding one block (the stand-in takes 0.1 s to give it to the first; the second would hold it 0.3 s), one
# is lent it and the other asks for nothing it is refused; and a read made on the asking thread from inside the request
# (as by a finalizer) returns, with no wait
reset(0, NEED)
slow_j, nested_j = {'on': True}, {}
def alloc_j(m, n, device, stream, grant=None):
    if slow_j['on'] and n == NEED:
        slow_j['on'] = False
        t0 = time.monotonic()
        nested_j['r'] = lent('j nested', C(), hold=0.0, kind='r', nb=NBH)
        nested_j['s'] = time.monotonic() - t0
        time.sleep(0.1)
    return _alloc_i(m, n, device, stream)
wr._lend_alloc = alloc_j
got_j = {}
tj = [threading.Thread(target=lambda k=k: got_j.__setitem__(k, lent(f'j {k}', C(), hold=0.3 if k else 0.05, kind='r', nb=NBH))) for k in range(2)]
tj[0].start(); time.sleep(0.02); tj[1].start()
[t.join(30) for t in tj]
wr._lend_alloc = _alloc_i
a_j = list(asks)
res['6j one call at a time asks CuPy for its block'] = {
    'got': [got_j, a_j, nested_j],
    'ok': all(got_j.get(k, (0, '?'))[1] == '' for k in range(2)) and not any(not ok for _, _, ok in a_j)
          and nested_j.get('r', (0, '?'))[1] == '' and nested_j.get('s', 9) < 1 and used['cupy'] == 0}
# 6l. An interrupt inside take's CuPy rule leaves neither the lock held nor the thread among the askers: one that comes
# just after the lock is taken (a lock whose acquire takes it and then raises KeyboardInterrupt, as a signal handler run
# before acquire's answer is stored), and one in the thread's entry among the askers (a set whose add raises after it
# has added), and one at the end of the first call the rule's finally makes (a lock whose release, and whose _is_owned,
# raise KeyboardInterrupt once done, as a signal handled at that call's end: a check of the hold before the release let
# such an interrupt skip the release). After each, another thread takes the lock at once, and the thread is not among
# the askers (it was, and a later call on it would skip the lock: so it is for nested calls only)
reset(0, NEED)
ld_l = wr._Lend(C(), 'r', NBH, 0)
ld_l.frm = 'cupy'
dev_l = ld_l.device
real_l = wr._lend_cupy_lock(dev_l)
class _LockL:
    def acquire(self, *a, **k):
        real_l.acquire(*a, **k)
        raise KeyboardInterrupt
    def release(self):
        real_l.release()
    def _is_owned(self):
        return real_l._is_owned()
class _LockL3:
    def acquire(self, *a, **k):
        return real_l.acquire(*a, **k)
    def release(self):
        real_l.release()
        raise KeyboardInterrupt
    def _is_owned(self):
        owned = real_l._is_owned()
        raise KeyboardInterrupt
class _SetL(set):
    def add(self, x):
        set.add(self, x)
        raise KeyboardInterrupt
def lock_free_l():
    got = []
    def other():
        ok = real_l.acquire(blocking=False)
        got.append(ok)
        if ok:
            real_l.release()
    th = threading.Thread(target=other)
    th.start(); th.join(10)
    return got == [True]
got_l = {}
for where in ('acquire', 'add', 'first call in the finally'):
    if where == 'acquire':
        wr._lend_cupy_locks[dev_l] = _LockL()
    elif where == 'add':
        wr._lend_cupy_asking[dev_l] = _SetL()
    else:
        wr._lend_cupy_locks[dev_l] = _LockL3()
    try:
        ld_l.take(NEED, False, True)
        raised = 'nothing'
    except KeyboardInterrupt:
        raised = 'KeyboardInterrupt'
    # (a block taken before the interrupt given back)
    ld_l.give()
    wr._lend_cupy_locks[dev_l] = real_l
    free_l = lock_free_l()
    asking_l = threading.get_ident() in wr._lend_cupy_asking.get(dev_l, set())
    got_l[where] = {'raised': raised, 'lock free': free_l, 'still asking': asking_l}
    # (as it was, for the cases after: a lock left held let go, the askers emptied)
    if not free_l:
        try:
            real_l.release()
        except Exception:
            pass
    wr._lend_cupy_asking[dev_l] = set()
res['6l an interrupt in the CuPy rule leaves no lock held'] = {
    'got': got_l,
    'ok': all(g['raised'] == 'KeyboardInterrupt' and g['lock free'] and not g['still asking'] for g in got_l.values())
          and used['cupy'] == 0}
# 6m. A write's first run trusts a counted block of CuPy's pool only where the pool's free bytes hold it: with a block
# given back and counted, the pool emptied behind the count (its free bytes 0) and the device short of the block and its
# spare, the write asks for nothing, is refused nothing and runs with no block, the item kept (gone by the count alone,
# the pool was asked for the block and refused it, which collects garbage); with the pool's free bytes holding it, the
# write takes the counted block without asking the device's room (and gives it back: one item again)
reset(0, 10 * NEED)
lent('m warm', C(), hold=0.0, kind='w', nb=NBH); lent('m warm', C(), hold=0.0, kind='w', nb=NBH)
wm = [n for m, n, ok in asks if m == 'cupy' and ok]
WM = (wm[-1] if wm else NEED >> 20) * MiB
km = ('cupy', 0, WM)
reset(0, WM // 2, keep_idle=True)
wr._lend_idle[km] = [wr._now()]
pool_free['n'] = 0
r_m1 = lent('m stale', C(), hold=0.0, kind='w', nb=NBH)
a_m1 = list(asks)
n_m1 = len(wr._lend_idle.get(km, []))
reset(0, WM, keep_idle=True)
wr._lend_idle[km] = [wr._now()]
pool_free['n'] = WM
_rooms_m = wr._lend_rooms
rooms_m = []
def rooms_mq(chain, device):
    rooms_m.append(device)
    return {m: 0 for m in chain}
wr._lend_rooms = rooms_mq
r_m2 = lent('m held', C(), hold=0.0, kind='w', nb=NBH)
a_m2 = list(asks)
n_m2 = len(wr._lend_idle.get(km, []))
wr._lend_rooms = _rooms_m
pool_free['n'] = 0
res['6m a write trusts a counted CuPy block only where the pool holds it'] = {
    'got': {'block MiB': WM >> 20, 'emptied': [r_m1, a_m1, n_m1], 'held': [r_m2, a_m2, n_m2, len(rooms_m)]},
    'ok': r_m1[1] == '' and not any(not ok for _, _, ok in a_m1) and a_m1 == [] and n_m1 == 1
          and r_m2[1] == '' and a_m2 == [('cupy', WM >> 20, True)] and n_m2 == 1 and used['cupy'] == 0}
# 6n. A run once more does not ask CuPy's pool for a block it must refuse: after a sized error, with nothing cached in
# the pool and no room on the device for the call's whole need, the pool is asked for nothing and gives its cache back
# itself (a refused request ran Python's garbage collector, 97 to 133 ms a request); with the block counted and held by
# the pool it is asked, and gives it
backs = []
_back_real = wr._lend_cupy_back
wr._lend_cupy_back = lambda device: (backs.append(device), True)[1]
_rooms_n = wr._lend_rooms
wr._lend_rooms = lambda chain, device: {m: pool_free['n'] for m in chain}
pool_free['n'] = 0
reset(0, 0)
asks.clear()
r_n1 = lent('n short', C(), hold=0.0, kind='r', nb=NBH, fail_first='free it (a stand-in)')
a_n1, b_n1 = list(asks), list(backs)
# (the pool holds the whole need, counted as given back: asked, and granted)
reset(0, NEED)
pool_free['n'] = NEED
wr._lend_idle.setdefault(('cupy', 0, NEED), []).append(wr._now())
asks.clear(); del backs[:]
r_n2 = lent('n held', C(), hold=0.0, kind='r', nb=NBH, fail_first='free it (a stand-in)')
a_n2, b_n2 = list(asks), list(backs)
wr._lend_rooms = _rooms_n
wr._lend_cupy_back = _back_real
pool_free['n'] = 0
res['6n a run once more does not ask CuPy for a block it must refuse'] = {
    'got': {'short': [r_n1, a_n1, b_n1], 'held': [r_n2, a_n2, b_n2]},
    'ok': r_n1 == (2, '') and not any(m == 'cupy' and not ok for m, _, ok in a_n1) and b_n1 == [0]
          and r_n2 == (2, '') and ('cupy', NEED >> 20, True) in a_n2 and not any(not ok for _, _, ok in a_n2) and b_n2 == [] and used['cupy'] == 0}
wr._lend_cached = _cached_real
# 6o. a lent write made inside another one's allocator request (as an out-of-memory observer would), while a
# write of another thread is under way and waits for its turn to ask, which the first thread has, where a call that lends would
# fail "Not enough GPU memory" (or with the give-back words) at its first run and run once more: it lends nothing, so that
# it runs once, at once, as with CPPTIFF_GPU_LEND=0, and neither waits in the line (where the waiting write counts as
# under way: the line's whole limit, here CPPTIFF_GPU_TIMEOUT=3) nor asks an allocator from inside the outer's request. On
# GPU 6, the outer write on a thread of its own
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
def write6o(name, fail=None):
    seen = []
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        seen.append((lend, ptr != 0, nbytes >> 20))
        time.sleep(0.01)
        outcome[1] = NEED
        if fail is not None and lend != -1 and len(seen) == 1:
            outcome[0] = 'GPU: GPU write of "a b.tif": Not enough GPU memory for this write (9 MiB more needed, 1 MiB free): ' + fail
            calls.pop(id(outcome), None)
            raise RuntimeError(outcome[0])
        outcome[0] = True
        calls.pop(id(outcome), None)
    try:
        wr._lent_call(call, T(6), 'w', 64 * MiB, 0, [1], None, None)
        return seen, ''
    except Exception as e:
        return seen, str(e)[:200]
armed6o, got6o = {'fail': None}, {}
_alloc6o = wr._lend_alloc
def alloc6o(m, n, device, stream, grant=None):
    fail = armed6o['fail']
    if fail is not None and device == 6:
        armed6o['fail'] = None
        tb = threading.Thread(target=write6o, args=('beside',), daemon=True)
        tb.start()
        time.sleep(0.2)
        a0 = len(asks)
        t0 = time.monotonic()
        seen, err = write6o('inner', fail)
        got6o['inner'] = {'runs': seen, 'error': err, 's': round(time.monotonic() - t0, 2), 'asks': asks[a0:]}
        got6o['beside'] = tb
    return _alloc6o(m, n, device, stream)
wr._lend_alloc = alloc6o
r6o = {}
for case, fail in (('short', 'x'), ('give back', "x; nvCOMP's zstd compressor has not started on this GPU: " + wr._GIVE_BACK)):
    reset(10 * NEED)
    got6o.clear()
    armed6o['fail'] = fail
    th = threading.Thread(target=write6o, args=('outer',), daemon=True)
    th.start()
    th.join(10)
    tb = got6o.get('beside')
    if tb is not None:
        tb.join(10)
    r6o[case] = {**got6o.get('inner', {}), 'outer returned': not th.is_alive(),
                 'beside returned': tb is not None and not tb.is_alive()}
wr._lend_alloc = _alloc6o
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
res['6o a nested write runs at once, with no scratch'] = {
    'got': r6o,
    'ok': all(g.get('runs') == [(-1, False, 0)] and g.get('error') == '' and g.get('s', 9) < 1.0 and g.get('asks') == []
              and g['outer returned'] and g['beside returned'] for g in r6o.values()) and used['torch'] == 0}
# 6p. a lent write made on the asking thread just after its turn to ask has come, and just before it is let go (made there by
# a stand-in, as a signal handler or a finalizer could): it sees its thread noted, lends nothing and returns, and so does
# the outer write (noted only once the turn had come and taken out before it was let go, the nested write waited for ever
# on its own thread's turn). On GPU 6, the outer write on a thread of its own, given 5 s
_begin0, _end0 = wr._LendTurn.begin, wr._LendTurn.end
armed6p, got6p = {'at': None}, {}
def begin6p(self, me):
    _begin0(self, me)
    if armed6p['at'] == 'after it came' and me.device == 6:
        armed6p['at'] = None
        got6p['after it came'] = write6o('inner after it came')
def end6p(self, me):
    try:
        if armed6p['at'] == 'before the end' and me.device == 6:
            armed6p['at'] = None
            got6p['before the end'] = write6o('inner before the end')
    finally:
        _end0(self, me)
wr._LendTurn.begin, wr._LendTurn.end = begin6p, end6p
r6p = {}
for where in ('after it came', 'before the end'):
    reset(10 * NEED)
    armed6p['at'] = where
    t0 = time.monotonic()
    th = threading.Thread(target=write6o, args=('outer ' + where,), daemon=True)
    th.start()
    th.join(5)
    r6p[where] = {'returned': not th.is_alive(), 's': round(time.monotonic() - t0, 2), 'inner': got6p.get(where)}
wr._LendTurn.begin, wr._LendTurn.end = _begin0, _end0
res['6p a write nested in the turn to ask'] = {
    'got': r6p,
    'ok': all(g['returned'] and g['s'] < 5 and g['inner'] == ([(-1, False, 0)], '') for g in r6p.values()) and used['torch'] == 0}
# 6q. a block the device must give is asked for only where 16 MiB of the device's free memory stay beside it:
# with the allocator's cache holding 50 MiB in pieces (less than the block), the device's free memory and the cache
# together hold the block and the spare, but the device's free memory alone holds the block and only 8 MiB more: no
# block, nothing asked; with 24 MiB more the block is asked for and lent
_cached6q, _rooms6q = wr._lend_cached, wr._lend_rooms
free6q = {'n': 0}
wr._lend_cached = lambda m, device: 50 * MiB
wr._lend_rooms = lambda chain, device: {m: free6q['n'] + 50 * MiB for m in chain}
b6q = {}
def w6q(name):
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        b6q.setdefault(name, []).append((lend, ptr != 0, nbytes >> 20))
        outcome[0], outcome[1] = True, NEED
        calls.pop(id(outcome), None)
    wr._lent_call(call, T(4), 'w', 64 * MiB, 0, [1], None, None)
reset(10 * NEED)
w6q('warm'); w6q('warm')
r6q = {}
for extra in (8, 24):
    reset(10 * NEED)
    free6q['n'] = NEED + extra * MiB
    w6q(f'{extra}')
    r6q[f'free = block + {extra} MiB'] = [b6q.get(f'{extra}'), list(asks)]
wr._lend_cached, wr._lend_rooms = _cached6q, _rooms6q
res['6q the spare kept in the device\'s free memory'] = {
    'got': r6q,
    'ok': r6q['free = block + 8 MiB'] == [[(0, False, 0)], []]
          and r6q['free = block + 24 MiB'] == [[(0, True, NEED >> 20)], [('torch', NEED >> 20, True)]] and used['torch'] == 0}
# 6v. a read's block that the allocator made of the device's free memory (holding that much more than before) is said to be one
# (8 more in lend), and so when that block, given back, is lent again; one taken from what the allocator
# caches is not, nor one made once the allocator had given its cache back by itself, which the library is told of, each time. A
# second later the size is looked at once more: the answer stays where the block came from the cache, and changes where the
# caller had emptied that
_holds6v = wr._lend_holds
# (PyTorch says what it gave back: a part of a block's size more held, none given back, is its expandable segments')
r6v, looks6v, pool6v, idle6v, other6v = {}, [], {'grows': 0, 'gave': 0}, {}, ('torch', 7, MiB)
def holds6v(m, device):
    looks6v.append(m)
    after = len(looks6v) % 2 == 0
    return 2 * NEED + (pool6v['grows'] if after else 0), pool6v['gave'] if after and m == 'torch' else 0
wr._lend_holds = holds6v
def v6(name, kind, mem, nb):
    seen = []
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        seen.append((lend, ptr != 0))
        outcome[0], outcome[1] = True, NEED
        calls.pop(id(outcome), None)
    del looks6v[:], told[:]
    wr._lent_call(call, mem, kind, nb, 0, [1], None, None)
    r6v[name] = (seen, len(looks6v), len(told))
for m, mem in (('torch', T(7)), ('cupy', C())):
    for nb, grows, gave, what in ((5 * MiB, NEED, 0, 'the device'), (6 * MiB, 0, 0, 'its cache'), (7 * MiB, NEED - MiB, MiB, 'given back'),
                                  (9 * MiB, NEED - MiB, 0, 'a part')):
        if what == 'a part' and m == 'cupy':
            continue
        pool6v.update(grows=grows, gave=gave)
        reset(10 * NEED, 10 * NEED)
        v6('warm', 'r', mem, nb); v6('warm', 'r', mem, nb)
        reset(10 * NEED, 10 * NEED)
        wr._lend_looked.clear()
        # (another block counted as cached there: no longer once PyTorch had given its cache back)
        wr._lend_idle[other6v] = [0.0]
        v6(f'{m} {what}', 'r', mem, nb)
        idle6v[f'{m} {what}'] = len(wr._lend_idle[other6v])
        v6(f'{m} {what} again', 'r', mem, nb)
        for later, more in (('later', 0), ('emptied', NEED), ('stays', 0)):
            pool6v.update(grows=more, gave=0)
            for k in wr._lend_looked:
                wr._lend_looked[k] -= 1.0
            v6(f'{m} {what} {later}', 'r', mem, nb)
wr._lend_holds = _holds6v
r6v.pop('warm')
res['6v a block made of the device\'s free memory said to be one'] = {
    'got': r6v, 'idle': idle6v,
    'ok': idle6v == {k: int(k != 'torch given back') for k in idle6v} and r6v['torch a part'] == ([(0, True)], 2, 0) and
          all(r6v[f'{m} the device'] == ([(8, True)], 2, 0) and r6v[f'{m} the device again'] == ([(8, True)], 2, 0)
              and r6v[f'{m} its cache'] == ([(0, True)], 2, 0) and r6v[f'{m} its cache again'] == ([(0, True)], 2, 0)
              and r6v[f'{m} given back'] == ([(0, True)], 2, 1) and r6v[f'{m} given back again'] == ([(0, True)], 2, 1)
              and all(r6v[f'{m} {w} later'] == ([(8 * (w == 'the device'), True)], 2, 0) and r6v[f'{m} {w} emptied'] == ([(8, True)], 2, 0)
                      and r6v[f'{m} {w} stays'] == ([(8, True)], 2, 0) for w in ('the device', 'its cache', 'given back')) for m in ('torch', 'cupy'))}
# 6r. a write's need is keyed by its compression (and order and tiling) too: after LZW writes of a size that
# need 8 MiB (decided small, kept on the library's slots), the first zstd write of that size is not decided small inline
# (it is the first of its kind, lent nothing) and the next one is lent the 430 MiB a zstd write of that size needs; an
# LZW write after them is still decided small. Through _write_gpu, with a stand-in binding that reports those needs
lenders6r = dict(wr._lend_lenders)
wr._lend_lenders[0] = ('torch',)
class CaiK(CaiR):
    # (a type of its own: no earlier case has decided calls of it)
    pass
seen6r = []
def b6r(*a):
    outcome, keep, kept, calls = a[12]
    seen6r.append((a[7], a[13], len(a) > 14 and a[14] != 0, (a[15] >> 20) if len(a) > 15 else 0))
    outcome[0] = False
    outcome[0], outcome[1] = True, (430 if a[7] == 'zstd' else 8) * MiB
    calls.pop(id(outcome), None)
_wb6r = wr.pybind11_write_tiff_gpu
wr.pybind11_write_tiff_gpu = b6r
reset(10 * NEED)
for comp in ('lzw', 'lzw', 'lzw', 'zstd', 'zstd', 'lzw'):
    wr._write_gpu(os.path.join(ldir, 'k.tif'), CaiK(), comp, 0, None, 1, 'C', None)
wr.pybind11_write_tiff_gpu = _wb6r
wr._lend_lenders.clear(); wr._lend_lenders.update(lenders6r)
res['6r a zstd write after LZW writes of its size lent its own need'] = {
    'got': seen6r,
    'ok': seen6r == [('lzw', 0, False, 0), ('lzw', 1, False, 0), ('lzw', 1, False, 0), ('zstd', 0, False, 0), ('zstd', 0, True, 430),
                     ('lzw', 1, False, 0)] and used['torch'] == 0}
# 6u. a write lent no block does not grow the size its kind's blocks have: on GPU 60, with the kind at 100 MiB and room for
# one block, a write made while another holds the block finds no room and reports 105 (what it planned: its packed strips
# counted at their data's size); the next write takes the block of 100 given back. A need of 120 from such a write is learnt all the same, and so
# is one of 105 from a write that held a block; and a first call of a kind, which has no size yet, is always learnt from
b6u = []
def w6u(dev, need, hold=0.0, before=None, mem=T):
    # (one write that reports need MiB; before: run while it holds what it was lent)
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        b6u.append((ptr != 0, nbytes >> 20))
        if before is not None:
            before()
        time.sleep(hold)
        outcome[0], outcome[1] = True, need * MiB
        calls.pop(id(outcome), None)
    b6u.clear()
    wr._lent_call(call, mem(dev), 'w', 64 * MiB, 0, [1], None, None)
    return b6u[-1]
reset(10 * NEED)
r6u = {'first, then lent': [w6u(60, 100), w6u(60, 100)]}
reset(NEED + 24 * MiB)
seen6u = []
def beside6u():
    # (another write while the block is out: no room beside it, no block; it reports 105)
    c = make_call('beside', 0.0, need=105 * MiB, write=True)
    t = threading.Thread(target=wr._lent_call, args=(c, T(60), 'w', 64 * MiB, 0, [1], None, None))
    t.start(); t.join(10)
    seen6u.append(c.n['seen'][-1][1:])
r6u['holds the block'] = w6u(60, 100, before=beside6u)
r6u['given back'] = nidle(60, NEED)
r6u['no block, plans 105'] = seen6u[0]
wr._lend_short.clear()
asks.clear()
r6u['the next'] = (w6u(60, 100), list(asks))
budget['torch'] = 0
idle.clear(); wr._lend_short.clear()
r6u['no block, needs 120'] = w6u(60, 120)
reset(10 * NEED)
r6u['then'] = w6u(60, 100)
r6u['holds a block, needs 105 on GPU 61'] = [w6u(61, 100), w6u(61, 105), w6u(61, 105)]
res['6u a no-block write does not grow the size in use'] = {
    'got': r6u,
    'ok': r6u['first, then lent'] == [(False, 0), (True, 100)] and r6u['holds the block'] == (True, 100) and r6u['given back'] == 1 and r6u['no block, plans 105'] == (False, 0)
          and r6u['the next'] == ((True, 100), [('torch', 100, True)]) and r6u['no block, needs 120'] == (False, 0)
          and r6u['then'] == (True, 120) and r6u['holds a block, needs 105 on GPU 61'] == [(False, 0), (True, 100), (True, 105)]
          and used['torch'] == 0}
# 6v. a block given back that its kind has outgrown ends the short second: on GPU 62, a write holds a block of 100 MiB,
# another finds the room short (the second begins), and the first then reports 105 and gives its block back: the next
# write, at once, is lent 105 (before, no write was lent anything until the second had passed). A block of the size in
# use given back leaves the second as it is. For CuPy's memory (GPU 63) the pool's free chunks go back to the device
# (_lend_cupy_back), once, as the pool is asked only for what the device has free. (The pool's stand-in caches the blocks
# counted as given back to it)
r6v = {}
_captured6z = wr._lend_stream_captured
_back6v, backs6v, _cached6v = wr._lend_cupy_back, [], wr._lend_cached
def back6v(device):
    backs6v.append(device)
    for k in [k for k in wr._lend_idle if k[:2] == ('cupy', device)]:
        wr._lend_idle[k].clear()
    return True
wr._lend_cupy_back = back6v
wr._lend_cached = lambda m, device: (sum(k[2] * len(v) for k, v in list(wr._lend_idle.items()) if k[:2] == ('cupy', device)) if m == 'cupy'
                                     else _cached6v(m, device))
for name, mem, dev, grown in (('grown', T, 62, 105), ('same', T, 64, 100), ('CuPy grown', C, 63, 105), ('CuPy same', C, 65, 100)):
    m6v = 'torch' if mem is T else 'cupy'
    reset(10 * NEED, 10 * NEED)
    w6u(dev, 100, mem=mem); w6u(dev, 100, mem=mem)
    reset(NEED + 24 * MiB, NEED + 24 * MiB)
    backs6v.clear()
    mid6v = []
    def beside():
        # (another write meanwhile: no room beside the block out, the short second begun)
        c6v = make_call('beside', 0.0, need=100 * MiB, write=True)
        t6v = threading.Thread(target=wr._lent_call, args=(c6v, mem(dev), 'w', 64 * MiB, 0, [1], None, None))
        t6v.start(); t6v.join(10)
        mid6v.append((c6v.n['seen'][-1][1:], (m6v, dev) in wr._lend_short))
    first6v = w6u(dev, grown, before=beside, mem=mem)
    after6v = (m6v, dev) in wr._lend_short
    idle.clear()
    r6v[name] = [first6v, mid6v, after6v, list(backs6v), w6u(dev, grown, mem=mem)]
# 6z. the pool is emptied so only where the bigger block cannot be had without it: not on a GPU with room, at each of five new
# sizes; nor where the block's own bytes are free there but not the spare a write leaves too (else no write of the kind was
# lent a block again); and not while lending is paused for lost work on that GPU, nor while a stream is captured: the next
# write after that does it, and is lent its block. A forked child has none of the parent's to do
r6z = {}
reset(10 * NEED, 20 * NEED)
w6u(110, 100, mem=C)
backs6v.clear()
r6z['room'] = [w6u(110, n, mem=C) for n in (100, 105, 110, 115, 120)] + [list(backs6v)]
for name, dev, beside in (('the spare short', 111, 110), ('paused', 112, 24), ('capturing', 113, 24)):
    reset(10 * NEED, 10 * NEED)
    w6u(dev, 100, mem=C); w6u(dev, 100, mem=C)
    reset(0, NEED + beside * MiB)
    backs6v.clear()
    def before6z():
        if name == 'paused':
            qv[dev] = 1
            wr._lend_lose(dev)
        elif name == 'capturing':
            wr._lend_stream_captured = lambda h, device: True
    first6z = [w6u(dev, 105, before=before6z, mem=C), list(backs6v)]
    if name != 'the spare short':
        first6z += [w6u(dev, 105, mem=C), list(backs6v)]
    qv[dev] = 0
    wr._lend_stream_captured = _captured6z
    wr._lend_short.clear()
    r6z[name] = first6z + [w6u(dev, 105, mem=C), list(backs6v), dev in wr._lend_outgrown]
# (another kind's bigger need still to be done, as after a pause: not forgotten for this one's, which has room)
reset(10 * NEED, 10 * NEED)
w6u(116, 100, mem=C); w6u(116, 100, mem=C)
backs6v.clear()
w6u(116, 105, before=lambda: wr._lend_outgrown.update({116: 950 * MiB}), mem=C)
r6z['another kind waiting'] = list(backs6v)
wr._lend_outgrown[114] = NEED
wr._lend_forked()
r6z['a forked child'] = len(wr._lend_outgrown)
wr._lend_cached = _cached6v
wr._lend_cupy_back = _back6v
none6z = (False, 0)
res["6z CuPy's pool emptied only for a block that cannot be had without it"] = {
    'got': r6z,
    'ok': r6z['room'] == [(True, 100), (True, 100), (True, 105), (True, 110), (True, 115), []]
          and r6z['the spare short'] == [(True, 100), [111], (True, 105), [111], False]
          and r6z['paused'] == [(True, 100), [], none6z, [], (True, 105), [112], False]
          and r6z['capturing'] == [(True, 100), [], none6z, [], (True, 105), [113], False]
          and r6z['another kind waiting'] == [116] and r6z['a forked child'] == 0 and used['cupy'] == 0}
res['6v an outgrown block given back ends the short second'] = {
    'got': r6v,
    'ok': r6v['grown'] == [(True, 100), [((False, 0), True)], False, [], (True, 105)]
          and r6v['same'] == [(True, 100), [((False, 0), True)], True, [], (False, 0)]
          and r6v['CuPy grown'] == [(True, 100), [((False, 0), True)], False, [63], (True, 105)]
          and r6v['CuPy same'] == [(True, 100), [((False, 0), True)], True, [], (False, 0)] and used['torch'] == 0 and used['cupy'] == 0}
# 6w. a block that CuPy's pool no longer holds is not counted while the pool asks the device: on GPU 66, a block given
# back, the pool emptied behind the count, room for one block and a request that takes 0.15 s, during which the pool's free
# bytes hold the bytes asked for (as CuPy's do): of two writes 0.05 s apart, the first is lent its block and the second
# asks for none (it asked, and was refused). A block is counted only once what held it is let go
import weakref
pool6w = {'free': 0, 'asking': 0}
_cached6w, _alloc6w = wr._lend_cached, wr._lend_alloc
def alloc6w(m, n, device, stream, grant=None):
    if device != 66:
        return _alloc6w(m, n, device, stream)
    pool6w['asking'] += n
    try:
        time.sleep(0.15)
        return _alloc6w(m, n, device, stream)
    finally:
        pool6w['asking'] -= n
wr._lend_cached = lambda m, device: pool6w['free'] + pool6w['asking'] if m == 'cupy' and device == 66 else _cached6w(m, device)
wr._lend_alloc = alloc6w
k6w = ('cupy', 66, NEED)
reset(0, 10 * NEED)
make6w = lambda name, hold=0.0: make_call(name, hold, need=100 * MiB, write=True)
write6w = lambda c: wr._lent_call(c, C(66), 'w', 64 * MiB, 0, [1], None, None)
write6w(make6w('w first')); write6w(make6w('w second'))
r6w = {'counted, the pool empty': len(wr._lend_idle.get(k6w, []))}
reset(0, NEED + 24 * MiB, keep_idle=True)
c6w = [make6w('w one', 0.3), make6w('w two')]
t6w = [threading.Thread(target=write6w, args=(c,)) for c in c6w]
for t in t6w:
    t.start()
    time.sleep(0.05)
[t.join(10) for t in t6w]
r6w['two writes'] = ([c.n['seen'] for c in c6w], list(asks))
gone6w, refs6w = [], []
class Counted(list):
    def append(self, v):
        gone6w.append(refs6w[-1]() is None)
        list.append(self, v)
_alloc6w2 = wr._lend_alloc
def alloc6w2(m, n, device, stream, grant=None):
    held, ptr = _alloc6w2(m, n, device, stream)
    refs6w.append(weakref.ref(held))
    return held, ptr
wr._lend_alloc = alloc6w2
wr._lend_idle[k6w] = Counted()
reset(0, 10 * NEED, keep_idle=True)
write6w(make6w('w three'))
r6w['let go before it is counted'] = gone6w
wr._lend_cached, wr._lend_alloc = _cached6w, _alloc6w
wr._lend_idle.pop(k6w, None)
res['6w a count left behind is not gone by while CuPy\'s pool asks the device'] = {
    'got': r6w,
    'ok': r6w['counted, the pool empty'] == 1 and r6w['two writes'] == ([[(0, True, 100)], [(0, False, 0)]], [('cupy', 100, True)])
          and r6w['let go before it is counted'] == [True] and used['cupy'] == 0}
# 6y. a block keeps its count while the caller holds a piece of it: on GPU 68, a write's block of 100 MiB idle in CuPy's
# pool and the device with no more room; the caller takes 40 MiB of it, a read is lent its block of 70 meanwhile (from the
# device, which has the room then), and the caller lets its piece go: the next write is lent the block (its count was
# dropped at the read's request, and no write of the kind was lent one again). A request noted as under way and left
# behind (an interrupt) stops no write for more than 10 s, none is left after a request that was served or refused, and
# a forked child has none of the parent's
pool6y = {'free': NEED}
wr._lend_cached = lambda m, device: pool6y['free'] if m == 'cupy' and device == 68 else _cached6w(m, device)
k6y = ('cupy', 68, NEED)
make6y = lambda name, kind='w': make_call(name, 0.0, need=(100 if kind == 'w' else 70) * MiB, write=kind == 'w')
def call6y(name, kind='w', nb=64 * MiB):
    c = make6y(name, kind)
    wr._lent_call(c, C(68), kind, nb, 0, [1], None, None)
    return c.n['seen']
reset(0, 10 * NEED)
pool6y['free'] = 0
call6y('y w'); call6y('y r', 'r', 32 * MiB)
wr._lend_idle.clear(); wr._lend_idle[k6y] = [1.0]
pool6y['free'] = 60 * MiB
r6y = {'the read': call6y('y r2', 'r', 32 * MiB)}
reset(0, NEED, keep_idle=True)
pool6y['free'] = NEED
r6y['the write after'] = call6y('y w2')
r6y['left under way, served'] = list(wr._lend_cupy_requested.get(68, []))
reset(0, 0)
held6y = wr._Lend(C(68), 'w', 64 * MiB, 0)
held6y.frm = 'cupy'
r6y['refused'] = (held6y.take_now(NEED), list(wr._lend_cupy_requested.get(68, [])))
wr._lend_idle[k6y] = [1.0]
for tag, age in (('one of 0 s', 0), ('one of 11 s', 11)):
    wr._lend_cupy_requested[68] = [(NEED, wr._now() - age)]
    r6y[tag] = wr._lend_has('cupy', 68, NEED)
wr._lend_forked()
r6y['a forked child'] = len(wr._lend_cupy_requested)
wr._lend_cached = _cached6w
wr._lend_idle.clear()
res['6y a block keeps its count while the caller holds a piece of it'] = {
    'got': r6y,
    'ok': r6y == {'the read': [(0, True, 70)], 'the write after': [(0, True, 100)], 'left under way, served': [], 'refused': (False, []),
                  'one of 0 s': False, 'one of 11 s': True, 'a forked child': 0} and used['cupy'] == 0}
# 6x. a block counted as given back that PyTorch's cache no longer holds is not gone by: on GPU 67, a write's block back
# in the cache, then the cache emptied by the caller: with room for the block and 4 MiB, a write asks for none (it took the
# block, with 4 MiB left beside it and not _LEND_WRITE_SPARE), with 24 MiB more it is lent it; and with the cache holding the
# block it is lent it whatever the room beside it
r6x = {}
for name, extra, emptied in (('emptied, 4 MiB beside', 4, True), ('emptied, 24 MiB beside', 24, True), ('in the cache, 4 MiB beside', 4, False)):
    reset(10 * NEED)
    w6u(67, 100); w6u(67, 100)
    reset(NEED + extra * MiB, keep_idle=True)
    if emptied:
        torch_cache.clear()
    r6x[name] = [nidle(67, NEED), w6u(67, 100), list(asks)]
res['6x a count left behind by empty_cache() is not gone by'] = {
    'got': r6x,
    'ok': r6x['emptied, 4 MiB beside'] == [1, (False, 0), []] and r6x['emptied, 24 MiB beside'] == [1, (True, 100), [('torch', 100, True)]]
          and r6x['in the cache, 4 MiB beside'] == [1, (True, 100), [('torch', 100, True)]] and used['torch'] == 0}
# 6yb. A block of a write's of which the caller holds a piece keeps its count while CuPy's pool gives its free chunks back,
# asked to (_lend_cupy_back, with a stand-in cupy module) or in refusing a request: it stays in the pool, and once the
# piece is let go the next write is lent it, though the device has no room (its kind was lent no block again). PyTorch's
# counts go with a refusal: its allocator is asked by what its cache holds
import types as _t6yb
pool6yb = {'free': 0}
_cached6yb = wr._lend_cached
wr._lend_cached = lambda m, device: pool6yb['free'] if m == 'cupy' and device in (117, 118) else _cached6yb(m, device)
class _Dev6yb:
    # (Device() is the current one, which use() sets; no CUDA context, as the wrapper asks for it)
    at = 0
    def __init__(self, d=None):
        self.id = _Dev6yb.at if d is None else d
    def use(self):
        _Dev6yb.at = self.id
class _Pool6yb:
    def malloc(self, n):
        return None
    def free_all_blocks(self):
        pass
fc6yb = _t6yb.ModuleType('cupy')
fc6yb.cuda = _t6yb.SimpleNamespace(Device=_Dev6yb, driver=_t6yb.SimpleNamespace(ctxGetCurrent=lambda: 0, ctxSetCurrent=lambda c: None), get_allocator=lambda: _pool6yb.malloc)
_pool6yb, had6yb = _Pool6yb(), sys.modules.get('cupy')
r6yb = {}
for how, dev in (('asked to', 117), ('a refusal', 118)):
    reset(0, 10 * NEED)
    pool6yb['free'] = 0
    w6u(dev, 100, mem=C)
    wr._lend_idle[('cupy', dev, NEED)] = [1.0]
    pool6yb['free'] = 60 * MiB
    if how == 'asked to':
        sys.modules['cupy'] = fc6yb
        try:
            done6yb = wr._lend_cupy_back(dev)
        finally:
            if had6yb is None:
                sys.modules.pop('cupy', None)
            else:
                sys.modules['cupy'] = had6yb
    else:
        l6yb = wr._Lend(C(dev), 'r', 64 * MiB, 0)
        l6yb.frm = 'cupy'
        done6yb = not l6yb.take_now(50 * NEED)
    reset(0, NEED, keep_idle=True)
    pool6yb['free'] = NEED
    r6yb[how] = [done6yb, w6u(dev, 100, mem=C)]
wr._lend_cached = _cached6yb
reset(NEED)
wr._lend_idle[('torch', 118, NEED)] = [1.0]
l6yb = wr._Lend(T(118), 'r', 64 * MiB, 0)
r6yb['PyTorch, a refusal'] = [l6yb.take_now(50 * NEED), len(wr._lend_idle[('torch', 118, NEED)])]
wr._lend_idle.clear()
res["6yb a give-back or a refusal leaves CuPy's counts"] = {
    'got': r6yb, 'ok': r6yb == {'asked to': [True, (True, 100)], 'a refusal': [True, (True, 100)], 'PyTorch, a refusal': [False, 0]} and used['cupy'] == 0}
# 6za. CuPy's pool, no block counted: a write leaves its spare on the device whatever the pool says it has free (pieces, or
# the bytes of a request under way): on GPU 115, 100 MiB needed, 160 free in the pool in pieces, and 104 on the device: no
# block (it took the device's last pages); 124 on the device: lent
_cached6za = wr._lend_cached
wr._lend_cached = lambda m, device: 160 * MiB if m == 'cupy' and device == 115 else _cached6za(m, device)
r6za = []
reset(0, 10 * NEED)
w6u(115, 100, mem=C)
for free in (104, 124):
    reset(0, (160 + free) * MiB)
    budget['cupy'] = (160 + free) * MiB
    r6za.append((w6u(115, 100, mem=C), list(asks)))
wr._lend_cached = _cached6za
res["6za a write's spare beside a pool with pieces free"] = {
    'got': r6za, 'ok': r6za == [((False, 0), []), ((True, 100), [('cupy', 100, True)])] and used['cupy'] == 0}
# 7a. a call made inside another call's work with an allocator does not ask the library about lost work (what it finds
# ended it frees, inside that work), whether it works or fails; the same call made outside does
r7a, asked7a = {}, []
_check7a = wr._lend_check
wr._lend_check = lambda mem, device: asked7a.append(device) or False
wr._lend_lost[198, 0] = None
for how, text in (('works', ''), ('fails', 'GPU: x')):
    for where in ('nested', 'outside'):
        asked7a.clear()
        def call7a(lend, ptr, nbytes, book, text=text):
            outcome, keep, kept, calls = book
            outcome[0] = text or True
            calls.pop(id(outcome), None)
            if text:
                raise RuntimeError(text)
        go7a = lambda: wr._lent_call(call7a, T(170), 'r', 64 * MiB, 0, [1], None, None)
        try:
            (wr._lend_noted(go7a) if where == 'nested' else go7a)()
        except RuntimeError:
            pass
        r7a[f'{how}, {where}'] = len(asked7a) > 0
wr._lend_check = _check7a
wr._lend_lost.pop((198, 0), None)
res['7a a nested call does not ask about lost work'] = {
    'got': r7a, 'ok': r7a == {'works, nested': False, 'works, outside': True, 'fails, nested': False, 'fails, outside': True}}
# 7b. the bigger block that a kind of CuPy writes has outgrown its own for, the device having the room as the write that
# grew ends: other code then takes that room, and the next write of the kind has the pool emptied and is lent its block (it
# was lent none any more, the note dropped with the room there). Where the room stays the pool is not emptied, and the note
# goes once the block has been taken
r7b, backs7b = {}, []
_cached7b, _back7b = wr._lend_cached, wr._lend_cupy_back
def back7b(device):
    backs7b.append(device)
    for k in [k for k in wr._lend_idle if k[:2] == ('cupy', device)]:
        wr._lend_idle[k].clear()
    return True
wr._lend_cupy_back = back7b
wr._lend_cached = lambda m, device: (sum(k[2] * len(v) for k, v in list(wr._lend_idle.items()) if k[:2] == ('cupy', device)) if m == 'cupy'
                                     else _cached7b(m, device))
for how, dev in (('the room taken', 171), ('the room there', 172)):
    reset(0, 10 * NEED)
    w6u(dev, 100, mem=C); w6u(dev, 100, mem=C)
    backs7b.clear()
    r7b[how] = [w6u(dev, 105, mem=C), list(backs7b)]
    wr._lend_short.clear()
    if how == 'the room taken':
        budget['cupy'] = 180 * MiB
    r7b[how] += [w6u(dev, 105, mem=C), list(backs7b), dev in wr._lend_outgrown]
wr._lend_cached, wr._lend_cupy_back = _cached7b, _back7b
res['7b the note of an outgrown block stays until it is had'] = {
    'got': r7b, 'ok': r7b == {'the room taken': [(True, 100), [], (True, 105), [171], False], 'the room there': [(True, 100), [], (True, 105), [], False]}}
# 7c to 7f. interrupts: real signals (SIGINT, raised by the test at the point it means, and by a timer), in a second copy of
# the wrapper with its own state and none of the stand-ins above. Every wait here has a limit: a line left stuck is reported, and
# where this thread itself would hang the child ends after 60 s, saying where
import faulthandler as _fh7, importlib.util as _iu7, signal as _s7
_fh7.dump_traceback_later(60, exit=True)
_spec7 = _iu7.spec_from_file_location(wr.__name__ + '_7', wr.__file__)
w7 = _iu7.module_from_spec(_spec7)
_spec7.loader.exec_module(w7)
_int7 = _s7.signal(_s7.SIGINT, _s7.default_int_handler)
hit7 = lambda: _s7.raise_signal(_s7.SIGINT)
class Other7:
    pass
def lined7(device, key=None):
    # (a lent call of the wrapper's on device, another call in the line before it)
    lend, t = w7._Lend(Other7(), 'r', 64 * MiB, 0), w7._lend_turn(device)
    lend.device, lend.turn, lend.chain, lend.frm, lend.key, lend.seconds = device, t, ('torch',), 'torch', key, 0.002
    t.queue.clear(); t.flying.clear()
    ahead = w7._Lend(Other7(), 'r', 64 * MiB, 0)
    ahead.expires = wr._now() + 1000.0
    t.queue.append(ahead)
    return lend, t, ahead
w7._lend_paused = lambda device: False
w7_prune = w7._lend_prune
w7._lend_prune = lambda t, me: None
w7._lend_capturing = lambda module, device: False
w7._lend_stream_captured = lambda h, device: False
w7._lend_crossed = lambda mem, device: False
w7._lend_cached = lambda m, device: 0
w7._lend_rooms = lambda chain, device: {m: 1 << 40 for m in chain}
_alloc7k = w7._lend_alloc
w7._lend_alloc = lambda m, n, device, stream, grant=None: (_ for _ in ()).throw(RuntimeError('CUDA out of memory (a stand-in)'))
# 7c. an interrupt at every point of a call's wait and of the waking of the calls in line (each call and return in them, and in
# what they call): it comes out as itself, and the line goes on: another thread wakes a third that waits, both in their time
turn7 = {f.__code__ for f in (w7._LendTurn.wake, w7._LendTurn.wait)}
def interrupted7(f, at):
    n = [0]
    def prof(frame, event, arg):
        while frame is not None and frame.f_code not in turn7:
            frame = frame.f_back
        if frame is not None:
            n[0] += 1
            if n[0] == at:
                sys.setprofile(None)
                hit7()
    sys.setprofile(prof)
    try:
        f()
        return 'not reached'
    except BaseException as e:
        return type(e).__name__
    finally:
        sys.setprofile(None)
def goes_on7(t):
    # (whether a thread that waits for up to 8 s is woken by another within 4)
    g, ended = t.gen, []
    a = threading.Thread(target=lambda: (t.wait(g, 8.0), ended.append('woken')), daemon=True)
    def wakes():
        time.sleep(0.005)
        t.wake()
        ended.append('woke')
    b = threading.Thread(target=wakes, daemon=True)
    a.start(); b.start(); b.join(4); a.join(4)
    return len(ended) == 2
def held7(lend, t):
    # (a call in line, with another one's lock there to be let go of)
    lk = threading.Lock(); lk.acquire()
    t.waits.append(lk)
    lend.unfly()
r7c = {}
for name, f in (('wake', held7), ('wait', lambda lend, t: lend.line_up(0))):
    out, at = set(), 0
    while 'not reached' not in out and at < 200 and len(out) < 2:
        at += 1
        lend7, t7, ahead7 = lined7(180)
        out.add(interrupted7(lambda: f(lend7, t7), at))
        if not goes_on7(t7):
            out.add(f'the line stuck after point {at}')
    r7c[name] = [sorted(out), at > 5, len(getattr(t7, 'waits', ()))]
res['7c an interrupt in the line leaves it to the others'] = {
    'got': r7c, 'ok': r7c == {k: [['KeyboardInterrupt', 'not reached'], True, 0] for k in ('wake', 'wait')}}
# 7d. a change made since a call looked at the line is not waited for, also one made right as it goes to wait; and calls whose
# waits run out leave nothing behind
class Late7(type(w7._lend_turn(181).waits)):
    def append(self, x):
        t7.wake()
        super().append(x)
lend7, t7, ahead7 = lined7(181)
r7d = []
for late in (False, True):
    g7 = t7.gen
    if late:
        t7.waits = Late7()
    else:
        t7.wake()
    t0 = time.monotonic()
    t7.wait(g7, 5.0)
    r7d.append(time.monotonic() - t0 < 2.0)
t7.waits = type(w7._lend_turn(183).waits)()
for _ in range(3):
    t7.wait(t7.gen, 0.002)
r7d.append(len(t7.waits))
res['7d a change made before the wait, and waits that run out'] = {'got': r7d, 'ok': r7d == [True, True, 0]}
# 7e. interrupts at any point, by a timer (where there is one), the main thread going through the line, waits and all, and
# through a write's turn to ask, with three others: nothing but KeyboardInterrupt comes out, and the others go on to their
# end. Until the interrupted thread has finished 20 calls, and 20 interrupts have come in the line's own functions outside
# a wait, for 60 s at most: with less it would pass without having tested anything
r7e = 'no timer'
if hasattr(_s7, 'setitimer'):
    on7, n7, odd7, stop7, done7 = [False], [0], [], [False], []
    def alarm7(sig, frame):
        if on7[0]:
            on7[0] = False
            while frame is not None and frame.f_code.co_filename != w7.__file__:
                frame = frame.f_back
            if frame is not None and frame.f_code.co_name != 'wait':
                n7[0] += 1
            raise KeyboardInterrupt
    lend7, t7, ahead7 = lined7(182)
    t7.queue.clear()
    prune7e, w7._lend_prune = w7._lend_prune, wr._lend_prune
    def through7():
        lend = lined_like7()
        try:
            try:
                t7.begin(lend)
            finally:
                t7.end(lend)
            lend.unfly()
            lend.line_up(0)
            lend.unqueue()
        finally:
            lend.done = True
            lend.leave()
    def lined_like7():
        lend = w7._Lend(Other7(), 'r', 64 * MiB, 0)
        lend.device, lend.turn, lend.chain, lend.frm, lend.seconds = 182, t7, ('torch',), 'torch', 0.0005
        return lend
    def others7():
        try:
            while not stop7[0]:
                through7()
        except BaseException as e:
            odd7.append(f'another thread: {type(e).__name__}: {e}'[:80])
        done7.append(1)
    th7 = [threading.Thread(target=others7, daemon=True) for _ in range(3)]
    [t.start() for t in th7]
    _alrm7 = _s7.signal(_s7.SIGALRM, alarm7)
    import random as _r7
    end7, full7 = time.monotonic() + 60.0, 0
    while (n7[0] < 20 or full7 < 20) and time.monotonic() < end7:
        try:
            on7[0] = True
            _s7.setitimer(_s7.ITIMER_REAL, _r7.uniform(2e-5, 3e-3))
            through7()
            on7[0] = False
            full7 += 1
        except KeyboardInterrupt:
            pass
        except BaseException as e:
            odd7.append(f'{type(e).__name__}: {e}'[:80])
    on7[0] = False
    _s7.setitimer(_s7.ITIMER_REAL, 0)
    _s7.signal(_s7.SIGALRM, _alrm7)
    stop7[0] = True
    [t.join(10) for t in th7]
    w7._lend_prune = prune7e
    r7e = {'interrupts': min(n7[0], 20), 'finished': min(full7, 20), 'odd': odd7[:3], 'others ended': len(done7)}
res['7e interrupts by a timer in the line'] = {
    'got': r7e, 'ok': r7e == 'no timer' or r7e == {'interrupts': 20, 'finished': 20, 'odd': [], 'others ended': 3}}
# 7i. a call whose thread runs keeps its place whatever Thread.is_alive() says of it (an interrupt inside that marks a
# running thread as ended, in Python 3.9 to 3.12); one whose thread has ended loses it
class Marked7(threading.Thread):
    def is_alive(self):
        return False
stay7 = threading.Event()
lend7, t7, ahead7 = lined7(186)
t7.queue.clear()
calls7 = {}
def makes7(name, then):
    calls7[name] = w7._Lend(Other7(), 'r', 64 * MiB, 0)
    then()
for th in (Marked7(target=makes7, args=('Marked7', stay7.wait), daemon=True), threading.Thread(target=makes7, args=('Thread', int), daemon=True)):
    th.start()
th.join(10)
for name7 in ('Marked7', 'Thread'):
    until7 = time.monotonic() + 10
    while name7 not in calls7 and time.monotonic() < until7:
        time.sleep(0.001)
    t7.queue.append(calls7[name7])
w7_prune(t7, lend7)
r7i = [n for n, c in calls7.items() if c in t7.queue]
stay7.set()
res['7i a running thread keeps its place'] = {'got': r7i, 'ok': r7i == ['Marked7']}
# 7g. what threads change together with no lock: at every line of one thread's work another thread does its own, whole (a lock
# held there would keep it waiting: given 2 s): the kept objects let go are those asked for and no other; and a loss of
# work entered while the library is asked about an earlier one keeps its GPU paused, the earlier one alone taken out
import types as _t7g
def each_line7(f, names, other, limit=60, same=False):
    # (f run again and again, with other run by another thread at the next line of the functions named each time, until f
    # ends before that line; whether each other ended in time. same: other run on f's own thread, there and then, as a
    # finalizer or a signal handler that makes a GPU call is)
    at, slow = 0, []
    while at < limit:
        at += 1
        n = [0]
        def trace(frame, event, arg):
            if frame.f_code.co_filename != w7.__file__ or frame.f_code.co_name not in names:
                return None
            if event == 'line':
                n[0] += 1
                if n[0] == at and same:
                    other()
                elif n[0] == at:
                    t = threading.Thread(target=other, daemon=True)
                    t.start(); t.join(2)
                    if t.is_alive():
                        slow.append(at)
            return trace
        reached = f(trace, n, lambda: at)
        if not reached or slow:
            break
    return [at > 2, slow]
bad7g = []
def forget7(trace, n, at):
    x, a, y = _t7g.SimpleNamespace(), _t7g.SimpleNamespace(), _t7g.SimpleNamespace()
    objs7.update(x=x, y=y)
    w7._kept_after_lost_work[:] = [x, a, y]
    sys.settrace(trace)
    try:
        w7._kept_forget(a)
    finally:
        sys.settrace(None)
    left = [o for o in w7._kept_after_lost_work if o is not None]
    want = [y] if n[0] >= at() else [x, y]
    if len(left) != len(want) or any(p is not q for p, q in zip(left, want)):
        bad7g.append(f'forget, line {at()}')
    return n[0] >= at()
objs7 = {}
r7g = {'forget': each_line7(forget7, ('_kept_forget',), lambda: w7._kept_forget(objs7['x']))}
w7._kept_after_lost_work.clear()
lost7 = [False]
w7.pybind11_gpu_set_aside_on = lambda device: 1 if lost7[0] else 0
def lose7():
    lost7[0] = True
    w7._lend_lose(184)
def check7(trace, n, at):
    w7._lend_lost.clear(); w7._lend_kept.clear()
    lost7[0] = False
    w7._lend_lose(184)
    sys.settrace(trace)
    try:
        ended = w7._lend_check(None, 184)
    finally:
        sys.settrace(None)
    hit = n[0] >= at()
    if hit and not w7._lend_lost_on(184) or not hit and not ended:
        bad7g.append(f'check, line {at()}')
    return hit
r7g['check'] = each_line7(check7, ('_lend_check', '_lend_lost_on'), lose7)
def same7():
    r7g['forget, same thread'] = each_line7(forget7, ('_kept_forget',), lambda: w7._kept_forget(objs7['x']), same=True)
    r7g['check, same thread'] = each_line7(check7, ('_lend_check', '_lend_lost_on'), lose7, same=True)
t7g = threading.Thread(target=same7, daemon=True)
t7g.start(); t7g.join(20)
w7._lend_lost.clear(); w7._kept_after_lost_work.clear()
res['7g what threads change together, at every line'] = {
    'got': [r7g, bad7g], 'ok': len(r7g) == 4 and all(x == [True, []] for x in r7g.values()) and not bad7g}
# 7j. the pools of read_tiff_batch, at every line of one thread's look for its pool: another thread gets it at once, and both
# the same one
made7j = []
def pool7(trace, n, at):
    w7._pools.clear(); made7j.clear()
    sys.settrace(trace)
    try:
        mine = w7._pool(2)
    finally:
        sys.settrace(None)
    if made7j and made7j[0] is not mine:
        bad7g.append(f'two pools, line {at()}')
    return n[0] >= at()
r7j = each_line7(pool7, ('_pool',), lambda: made7j.append(w7._pool(2)))
res['7j the pools of batch reads take no lock'] = {'got': [r7j, bad7g], 'ok': r7j == [True, []] and not bad7g}
# 7o. a process's first GPU calls made by two threads together: neither goes on to the library before nvCOMP's path is set there
# (the library looks for it once); a search that an interrupt or an exception ended is made again, one that fails each time
# twice and no more
from importlib import metadata as _md7
_dist7, _env7o = _md7.distribution, os.environ.pop('CPPTIFF_NVCOMP_LIBRARY', None)
lib7o = os.path.join(tempfile.mkdtemp(), 'libnvcomp.so.5')
open(lib7o, 'w').close()
import pathlib as _p7
class Dist7:
    files = [_p7.PurePosixPath('nvidia/libnvcomp.so.5')]
    def locate_file(self, f):
        return lib7o
set7o, looks7o, raise7o = [], [], []
def dist7(name):
    looks7o.append(name)
    time.sleep(0.2)
    if raise7o:
        raise raise7o.pop()
    return Dist7()
_md7.distribution, _set7 = dist7, w7.pybind11_gpu_set_nvcomp if hasattr(w7, 'pybind11_gpu_set_nvcomp') else None
w7.pybind11_gpu_set_nvcomp = set7o.append
r7o, seen7o, both7o = {}, [], threading.Barrier(2)
def first7(wait):
    both7o.wait()
    time.sleep(wait)
    w7._find_nvcomp()
    seen7o.append(len(set7o) > 0)
def fresh7():
    w7._nvcomp_looked = w7._nvcomp_failed = False
    set7o.clear(); looks7o.clear(); seen7o.clear(); raise7o.clear()
for wait in (0, 0.05):
    fresh7()
    th7o = [threading.Thread(target=first7, args=(x,)) for x in (0, wait)]
    [t.start() for t in th7o]; [t.join(10) for t in th7o]
    n7o = len(looks7o)
    w7._find_nvcomp()
    r7o[f'two threads, {wait} s apart'] = [seen7o[:], set7o == [lib7o] * len(set7o), len(looks7o) == n7o]
for exc in (KeyboardInterrupt, TimeoutError, ValueError):
    fresh7()
    raise7o.extend(exc() for _ in range(3 if exc is ValueError else 1))
    got = []
    for _ in range(4):
        try:
            w7._find_nvcomp()
            got.append('')
        except BaseException as e:
            got.append(type(e).__name__)
    r7o[exc.__name__] = [got, len(set7o), len(looks7o)]
# 7x. sixteen first calls at once make one search and go on once the path is set; where it raises, one more is made and no
# more. (The lock's limit is noted here and made 20 s, so that a slow machine changes nothing.) The lock held by somebody else,
# as an interrupt can leave it, or in a child forked while a thread held it: each call searches after the wrapper's own limit
real7x, limits7x, r7x = w7._nvcomp_lock, [], {}
class Lock7x:
    def acquire(self, timeout=-1):
        limits7x.append(timeout)
        return real7x.acquire(timeout=20)
    def release(self):
        real7x.release()
def many7x(count, search=0.05, raises=0):
    fresh7()
    raise7o.extend(ValueError() for _ in range(raises))
    start, ended = threading.Barrier(count), []
    def first():
        start.wait()
        t = time.monotonic()
        try:
            w7._find_nvcomp()
            ended.append(['', len(set7o) > 0, time.monotonic() - t])
        except ValueError:
            ended.append(['ValueError', len(set7o) > 0, time.monotonic() - t])
    pause7x[0] = search
    ts = [threading.Thread(target=first, daemon=True) for _ in range(count)]
    [t.start() for t in ts]; [t.join(25) for t in ts]
    return ended
pause7x = [0.05]
def dist7x(name):
    looks7o.append(name)
    time.sleep(pause7x[0])
    if raise7o:
        raise raise7o.pop()
    return Dist7()
_md7.distribution = dist7x
w7._nvcomp_lock = Lock7x()
e7x = many7x(16)
r7x['16 at once'] = [len(e7x), all(e[:2] == ['', True] for e in e7x), len(looks7o), len(set7o)]
e7x = many7x(16, raises=3)
r7x['16 at once, a search that raises'] = [len(e7x), sorted(e[0] for e in e7x)[-3:], len(looks7o), real7x.locked()]
r7x['a limit each time'] = bool(limits7x) and all(0 < x <= 1 for x in limits7x)
w7._nvcomp_lock = real7x
real7x.acquire()
e7x = many7x(4)
r7x['4 at once, the lock held'] = [len(e7x), all(e[:2] == ['', True] and 0.15 < e[2] < 20 for e in e7x), 1 <= len(looks7o) <= 4, real7x.locked()]
if hasattr(os, 'fork'):
    fresh7()
    pid7x = os.fork()
    if not pid7x:
        t7x = time.monotonic()
        try:
            w7._find_nvcomp()
            w7._find_nvcomp()
            os._exit(0 if len(looks7o) == 1 and set7o == [lib7o] and 0.15 < time.monotonic() - t7x < 20 else 3)
        finally:
            os._exit(4)
    end7x, how7x = time.monotonic() + 25, (0, None)
    while how7x[0] == 0 and time.monotonic() < end7x:
        time.sleep(0.02)
        how7x = os.waitpid(pid7x, os.WNOHANG)
    if how7x[0] == 0:
        os.kill(pid7x, 9); os.waitpid(pid7x, 0)
    r7x['a child forked while it is held'] = how7x[1]
real7x.release()
want7x = {'16 at once': [16, True, 1, 1], '16 at once, a search that raises': [16, ['', 'ValueError', 'ValueError'], 2, False],
          'a limit each time': True, '4 at once, the lock held': [4, True, True, True]}
if hasattr(os, 'fork'):
    want7x['a child forked while it is held'] = 0
res['7x one search for nvCOMP by many first calls, and none waits without a limit'] = {'got': r7x, 'ok': r7x == want7x}
_md7.distribution = _dist7
if _set7 is not None:
    w7.pybind11_gpu_set_nvcomp = _set7
if _env7o is not None:
    os.environ['CPPTIFF_NVCOMP_LIBRARY'] = _env7o
want7o = {'two threads, 0 s apart': [[True, True], True, True], 'two threads, 0.05 s apart': [[True, True], True, True],
          'KeyboardInterrupt': [['KeyboardInterrupt', '', '', ''], 1, 2], 'TimeoutError': [['TimeoutError', '', '', ''], 1, 2],
          'ValueError': [['ValueError', 'ValueError', '', ''], 0, 2]}
res["7o a process's first GPU calls from two threads find nvCOMP"] = {'got': r7o, 'ok': r7o == want7o}
# 7h. an interrupt at every line of a write's turn to ask its allocator: the next write of another thread has its turn at
# once all the same, also where the interrupt kept the first from leaving the line (its call has left by then)
_prune7, w7._lend_prune = w7._lend_prune, wr._lend_prune
def write7():
    lend = w7._Lend(Other7(), 'w', 64 * MiB, 0)
    lend.device, lend.chain, lend.frm, lend.key, lend.want = 185, ('torch',), 'torch', ('w', 'torch', 185, 27), 64 * MiB
    w7._lend_short.clear()
    try:
        lend.admit()
    finally:
        lend.leave()
r7h, at = {'points': 0, 'slow': [], 'raised': set()}, 0
while at < 80 and not r7h['slow']:
    at += 1
    n7h = [0]
    def trace7h(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__ or frame.f_code.co_name not in ('begin', 'end', 'admit'):
            return None
        if event == 'line':
            n7h[0] += 1
            if n7h[0] == at:
                hit7()
        return trace7h
    sys.settrace(trace7h)
    try:
        write7()
        r7h['raised'].add('nothing')
    except BaseException as e:
        r7h['raised'].add(type(e).__name__)
    finally:
        sys.settrace(None)
    t = threading.Thread(target=write7, daemon=True)
    t.start(); t.join(2)
    if t.is_alive():
        r7h['slow'].append(at)
    if n7h[0] < at:
        break
    r7h['points'] = at
w7._lend_prune = _prune7
r7h['raised'] = sorted(r7h['raised'])
res["7h an interrupt in a write's turn to ask"] = {
    'got': r7h, 'ok': r7h['points'] > 20 and not r7h['slow'] and r7h['raised'] == ['KeyboardInterrupt', 'nothing']}
# 7f. an interrupt at each line of the give-back of a call's block. PyTorch: freed once, never twice and
# never lost. CuPy: let go by the wrapper. Where the call's work may still run: kept,
# entered for release once, and not given back. All of them after a call that worked, or whose error said so
import types as _t7
freed7, out7 = [], set()
class Block7:
    # (a block of CuPy's pool: it goes back as the last reference goes)
    def __init__(self, p):
        self.ptr = p
        out7.add(p)
    def __del__(self):
        out7.discard(self.ptr)
def delete7(p):
    freed7.append(p)
    out7.discard(p)
_torch7 = sys.modules.get('torch')
sys.modules['torch'] = _t7.SimpleNamespace(cuda=_t7.SimpleNamespace(caching_allocator_delete=delete7))
src7 = open(w7.__file__).read().splitlines()
import itertools as _i7
adr7 = _i7.count(4096)
class Give7:
    # (what _lent_call does with a call it has lent a block: this wrapper's own _lent_call, its request and binding stood in)
    def __init__(self, lib, text):
        self.lib, self.text = lib, text
    def __call__(self, at):
        w7._kept_after_lost_work.clear(); w7._lend_kept.clear(); w7._lend_lost.clear(); w7._lend_idle.clear()
        freed7.clear(); out7.clear()
        n = {'k': 0, 'line': None}
        ran = [False]
        def alloc(m, nb, device, stream, grant=None):
            p = next(adr7)
            if m == 'cupy':
                return Block7(p), p
            out7.add(p)
            return w7._TorchBlock([p]), p
        def trace(frame, event, arg):
            c = frame.f_code
            if c.co_filename != w7.__file__ or c.co_name not in ('give', '_kept_forget', '_lend_free') or not ran[0]:
                return None
            if event == 'line' and not src7[frame.f_lineno - 1].lstrip().startswith('with '):
                # (not at a with: that line is traced again as its block ends, before the lock is let go, where only
                # Python 3.9 and 3.14 look for signals)
                n['k'] += 1
                if n['k'] == at:
                    n['line'] = src7[frame.f_lineno - 1].strip()
                    sys.settrace(None)
                    hit7()
            return trace
        def run(lend, ptr, nbytes, book):
            outcome, keep, kept, calls = book
            outcome[0] = False
            outcome[1] = 100 * MiB
            if self.text:
                kept.extend(keep)
            outcome[0] = self.text or True
            calls.pop(id(outcome), None)
            ran[0] = ptr != 0
            if self.text:
                raise RuntimeError(self.text)
        w7._lend_alloc = alloc
        e = ''
        sys.settrace(trace)
        try:
            w7._lent_call(run, (T if self.lib == 'torch' else C)(190), 'r', 64 * MiB, 0, [1], None, None)
        except (KeyboardInterrupt, RuntimeError) as x:
            e = type(x).__name__
        finally:
            sys.settrace(None)
        gc.collect()
        blocks = sum(isinstance(x, (w7._TorchBlock, Block7)) for x in w7._kept_after_lost_work)
        entered = sum(x[2] is not None for x in w7._lend_kept)
        return n['line'], n['k'], e, len(out7), len(freed7), blocks, entered
import gc
w7._lend_standard_allocator = lambda module: True
_check7m = w7._lend_check
w7._lend_check = lambda mem, device: not w7._lend_lost_on(device)
w7._lend_hints.clear()
r7f = {}
for lib in ('torch', 'cupy'):
    for name, text in (('worked', ''), ('may still run', 'GPU: x; its work may still write into out')):
        g7 = Give7(lib, text)
        g7.text = ''
        g7(-1)
        g7.text = text
        lines7 = g7(-1)[1]
        lost7, bad7f, seen7 = [], [], 0
        for at in range(1, lines7 + 1):
            line, _, e, out, freed, blocks, entered = g7(at)
            seen7 += e == 'KeyboardInterrupt'
            if text:
                if (out, freed, blocks, entered) != (1, 0, 1, 1):
                    bad7f.append((line, out, freed, blocks, entered))
            elif freed > 1 or blocks or entered:
                bad7f.append((line, out, freed, blocks, entered))
            elif out:
                lost7.append(line)
        r7f[f'{lib} {name}'] = [lines7 >= 8 and seen7 == lines7, lost7, bad7f]
# 7m. a KeyboardInterrupt at each line of leave() leaves no entry in the line or among the calls under way that the calls
# that wait take for a live one. 7n. an exception that a signal handler raises (an alarm's TimeoutError) at each line of the
# request after the allocator gave the block is no refusal: it reaches the caller, and the block goes back
def one7m(lib, names, exc, at):
    freed7.clear(); out7.clear(); w7._lend_kept.clear(); w7._kept_after_lost_work.clear(); w7._lend_lost.clear()
    st = {'on': False, 'k': 0}
    def alloc(m, nb, device, stream, grant=None):
        p = next(adr7)
        st['on'] = True
        if m == 'cupy':
            return Block7(p), p
        out7.add(p)
        return w7._TorchBlock([p]), p
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__ or frame.f_code.co_name not in names:
            return None
        if event == 'line' and st['on']:
            st['k'] += 1
            if st['k'] == at:
                sys.settrace(None)
                raise exc('a stand-in')
        return trace
    def run(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0], outcome[1] = True, 100 * MiB
        calls.pop(id(outcome), None)
    w7._lend_alloc = alloc
    e = ''
    sys.settrace(trace)
    try:
        w7._lent_call(run, (T if lib == 'torch' else C)(190), 'r', 64 * MiB, 0, [1], None, None)
    except (KeyboardInterrupt, TimeoutError) as x:
        e = type(x).__name__
    finally:
        sys.settrace(None)
    gc.collect()
    t = w7._lend_turn(190)
    live = sum(not c.done for c in list(t.flying) + list(t.queue))
    t.flying.clear(); t.queue.clear()
    return st['k'] >= at, e, len(out7), len(freed7) <= 1, live
r7m = {}
for lib in ('torch', 'cupy'):
    for names, exc in ((('leave',), KeyboardInterrupt), (('take_now', 'take_asked'), TimeoutError)):
        one7m(lib, names, exc, -1)
        bad, at = [], 0
        while at < 80:
            at += 1
            x = one7m(lib, names, exc, at)
            if not x[0]:
                break
            if x != (True, exc.__name__, 0, True, 0):
                bad.append((at,) + x)
        r7m[f'{lib} {names[0]}'] = [at > 5, bad]
res['7m an interrupt as a call leaves, 7n an exception of a signal handler as a block is taken'] = {
    'got': r7m, 'ok': len(r7m) == 4 and all(x == [True, []] for x in r7m.values())}
w7._lend_check = _check7m
# 7k. an interrupt at every bytecode of the wrapper's from PyTorch's giving a block to the end of the call: the block goes
# back once, whatever PyTorch's allocator is asked by (its own function, or, where a PyTorch lacks that or it takes other
# arguments, caching_allocator_alloc, whose address is stored in more than one step and so not looked at)
class Dev7k:
    def __init__(self, d):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *a):
        if at7k.pop('first', None):
            raise KeyboardInterrupt
        return False
at7k = {}
def raw7k(n, stream):
    p = next(adr7)
    out7.add(p)
    at7k['on'] = True
    at7k['args'] = (n >= 64 * MiB, stream)
    return p
gap7k = []
def gap7(at):
    # (not reached: a run of fewer steps; or the few steps between _lent_call's try and the one inside its finally, which
    # no finally can cover: an interrupt there, not one raised by the calls before it, loses the block still)
    if at7k['k'] < at:
        return True
    x = at7k.get('fn') == '_lent_call' and len(out7) == 1 and not freed7
    gap7k.append(x)
    return x
def few7k(n):
    pass
def one7k(at, raw, exc=KeyboardInterrupt, first=False, on=False):
    w7._kept_after_lost_work.clear(); w7._lend_kept.clear(); w7._lend_lost.clear(); w7._lend_idle.clear()
    w7._lend_short.clear(); w7._lend_nothing.clear(); w7._lend_unlent.clear(); w7._lend_vain.clear()
    # (a call that an interrupt cut off before its own try: a later one would go as beside it)
    w7._in_gpu_calls.clear()
    # (what the kind's calls needed: this one is the eighth, which takes the longer way through _lend_learn)
    for h7 in w7._lend_hints.values():
        h7[0] = 7
    freed7.clear(); out7.clear(); at7k.clear(); at7k.update(on=on, k=0, ran=0, first=first)
    torch7k = _t7.SimpleNamespace(cuda=_t7.SimpleNamespace(caching_allocator_delete=delete7, device=Dev7k, current_device=lambda: 0,
                                  _exchange_device=lambda d: 0, _maybe_exchange_device=lambda d: 0,
                                  caching_allocator_alloc=lambda n, device, stream: raw7k(n, stream)), _C=_t7.SimpleNamespace())
    if raw is not None:
        torch7k._C._cuda_cudaCachingAllocator_raw_alloc = raw
        torch7k._C._cuda_cudaCachingAllocator_raw_delete = delete7
    sys.modules['torch'] = torch7k
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and at7k['on']:
            at7k['k'] += 1
            if at7k['k'] == at:
                at7k['line'] = src7[frame.f_lineno - 1].strip() if frame.f_lineno else None
                at7k['fn'] = frame.f_code.co_name
                sys.settrace(None)
                raise exc('a stand-in')
        return trace
    def run(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        at7k['ran'] += ptr != 0
        outcome[0], outcome[1] = True, 100 * MiB
        calls.pop(id(outcome), None)
    w7._lend_alloc = _alloc7k
    e = ''
    sys.settrace(trace if at else None)
    try:
        w7._lent_call(run, T(190), 'r', 64 * MiB, 0, [1], None, None)
    except (KeyboardInterrupt, TimeoutError) as x:
        e = type(x).__name__
    finally:
        sys.settrace(None)
    return e, len(out7), len(freed7), sum(isinstance(k, w7._TorchBlock) for k in w7._kept_after_lost_work)
g7 = Give7('torch', '')
g7(-1)
# 7l. an interrupt at every bytecode of the wrapper's in a whole call, from its start: no block stays out, and the next
# call borrows as before
for _ in range(2):   # (Python 3.12 traces no bytecode in a first run)
    one7k(-1, raw7k, on=True)
steps7l, bad7l = at7k['k'], []
for at in range(1, steps7l + 1):
    e, out, freed, kept = one7k(at, raw7k, on=True)
    line, gap = at7k.get('line'), out == 1 and gap7(at)
    after = one7k(0, raw7k) + (at7k['ran'],)
    if (e, out - gap, kept) != ('KeyboardInterrupt', 0, 0) or freed > 1 or after != ('', 0, 1, 0, 1):
        bad7l.append((at, line, e, out, freed, kept, after))
        w7._lend_inside.clear()
res['7l an interrupt anywhere in a call, and the next call'] = {'got': [steps7l, len(bad7l), sorted({str(b[1:]) for b in bad7l})[:20]],
                                                               'ok': steps7l > 500 and not bad7l}
whole7k = [one7k(0, raw) + (at7k['ran'], at7k.get('args')) for raw in (raw7k, None, few7k)]
for _ in range(2):   # (Python 3.12 traces no bytecode in a first run)
    one7k(-1, raw7k)
steps7k, bad7k = at7k['k'], []
for at in range(1, steps7k + 1):
    e, out, freed, kept = one7k(at, raw7k)
    if (e, out, freed, kept) != ('KeyboardInterrupt', 0, 1, 0) and not gap7(at):
        bad7k.append((at, at7k.get('line'), e, out, freed, kept))
# (the same with an exception of a signal handler's: where a question to PyTorch takes any error for no answer it ends
# there, and the block goes back all the same; and with a first interrupt as PyTorch's function returns: then a second one,
# but for the few steps before the first give-back is under way, whose line no finally covers yet)
ended7k = set()
for at in range(1, steps7k + 1):
    e, out, freed, kept = one7k(at, raw7k, TimeoutError)
    if (out, freed, kept) != (0, 1, 0) and not gap7(at):
        bad7k.append((at, at7k.get('line'), 'TimeoutError', e, out, freed, kept))
    if not e:
        ended7k.add(at7k.get('line'))
one7k(-1, raw7k, first=True)
two7k = at7k['k']
for at in range(1, two7k + 1):
    e, out, freed, kept = one7k(at, raw7k, first=True)
    if (e, out, freed, kept) != ('KeyboardInterrupt', 0, 1, 0) and not gap7(at):
        bad7k.append((at, at7k.get('line'), 'second', e, out, freed, kept))
res["7k an interrupt from PyTorch's giving a block to the end of the call"] = {
    'got': [whole7k, steps7k, two7k, sum(gap7k), len(bad7k), sorted({str(b[1:]) for b in bad7k})[:20], sorted(map(str, ended7k))],
    'ok': whole7k == [('', 0, 1, 0, 1, (True, 0))] * 3 and steps7k > 300 and two7k > 100 and not bad7k and sum(gap7k) <= 30}
# 7p. an interrupt at every bytecode of the release of a kept block, whose work has ended: the next look releases it, once
def one7p(at):
    freed7.clear(); out7.clear(); at7k.clear(); at7k.update(on=False, k=0)
    p = next(adr7)
    out7.add(p)
    b = w7._TorchBlock([p])
    w7._kept_after_lost_work[:] = [b]
    w7._lend_kept[:] = [(next(w7._lend_gen), 190, 'torch', b)]
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode':
            at7k['k'] += 1
            if at7k['k'] == at:
                sys.settrace(None)
                raise KeyboardInterrupt
        return trace
    sys.settrace(trace)
    try:
        w7._lend_release(190, 1 << 60)
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
    w7._lend_release(190, 1 << 60)
    return at7k['k'], len(out7), freed7 == [p], len(w7._lend_kept), sum(bool(k.grant) for k in w7._kept_after_lost_work if k)
steps7p, bad7p = one7p(-1)[0], []
for at in range(1, steps7p + 1):
    x = one7p(at)
    if x[1:] != (0, True, 0, 0):
        bad7p.append((at,) + x)
w7._kept_after_lost_work.clear()
res['7p an interrupt as a kept block is released'] = {'got': [steps7p, bad7p[:20]], 'ok': steps7p > 50 and not bad7p}
# 7q. two threads that release the kept memory of a GPU at once, the second one whole at every bytecode of the first: each
# block is freed once, each entry taken out once, and an out kept for two calls, one of them with an outcome that is not
# known, stays kept for that one; so does what a later call kept
class Out7:
    pass
def one7q(at):
    freed7.clear(); out7.clear(); at7k.clear(); at7k.update(k=0)
    ps = [next(adr7) for _ in range(2)]
    out7.update(ps)
    b, x, y, z = [w7._TorchBlock([q]) for q in ps], Out7(), Out7(), Out7()
    w7._kept_after_lost_work[:] = [y, x, b[0], x, b[1], z]
    w7._lend_kept[:] = [(1, 190, 'torch', b[0]), (2, 190, None, x), (3, 190, 'torch', b[1]), (9, 190, None, z)]
    ended = [True]
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode':
            at7k['k'] += 1
            if at7k['k'] == at:
                t = threading.Thread(target=w7._lend_release, args=(190, 5), daemon=True)
                t.start(); t.join(5)
                ended[0] = not t.is_alive()
        return trace
    sys.settrace(trace)
    try:
        w7._lend_release(190, 5)
    finally:
        sys.settrace(None)
    left = [k for k in w7._kept_after_lost_work if k is not None]
    return (ended[0], sorted(freed7) == ps, [e[0] for e in w7._lend_kept], [sum(k is o for k in left) for o in (x, y, z)],
            sum(isinstance(k, w7._TorchBlock) for k in left))
for _ in range(2):
    want7q = one7q(-1)
steps7q, bad7q = at7k['k'], []
for at in range(1, steps7q + 1):
    got = one7q(at)
    if got != want7q:
        bad7q.append((at,) + got)
w7._kept_after_lost_work.clear(); w7._lend_kept.clear()
res['7q two releases of kept memory at once'] = {
    'got': [want7q, steps7q, len(bad7q), bad7q[:5]],
    'ok': want7q == (True, True, [9], [1, 1, 1], 0) and steps7q > 100 and not bad7q}
# 7r. an interrupt at every bytecode of the wrapper's after a call decided inline (a small one, or CPPTIFF_GPU_LEND=0) whose
# work is lost, the first as its except clause begins, where Python raises a Ctrl+C that came while the library ran: lending
# is paused on its GPU, the out or data kept and entered for release, and both end once that work has; the few bytecodes of
# the finally clause itself aside, which nothing covers, with the one that begins it as a handler (PUSH_EXC_INFO, Python 3.11
# and later: it has no line of the clause's, and Python looks for no signal there). An interrupt raised as a generator that
# was not run to its end is closed (Python 3.12 and later run its last bytecodes then) is ignored by Python: the call ends as
# with none. With no interrupt the library's own error, no slow path
import dis, linecache
class Mem7r:
    __cuda_array_interface__ = {'data': (1 << 32, False), 'shape': (8, 8, 8), 'typestr': '<u2', 'version': 3, 'strides': None}
Mem7r.__module__ = 'torch'
Mem7r.device = type('Dev7r', (), {'index': 191, 'type': 'cuda'})()
said7r = 'GPU: the GPU did not finish this call within CPPTIFF_GPU_TIMEOUT (1 s); its work may still write into out'
def lose7r(*a):
    outcome, keep, kept, calls = next(x for x in a if type(x) is tuple and len(x) == 4 and type(x[0]) is list)
    if at7k['known']:
        kept.extend(keep)
        outcome[0] = said7r
        calls.pop(id(outcome), None)
        at7k['on'] = True
        raise RuntimeError(said7r)
    outcome[0] = False
    at7k['on'] = True
    raise MemoryError
def one7r(kind, off, at, known=True):
    w7._kept_after_lost_work.clear(); w7._lend_kept.clear(); w7._lend_lost.clear(); w7._in_gpu_calls.clear()
    w7._lend_nothing[191] = (0, w7._now(), ('torch',))
    w7._lend_off = off
    m = Mem7r()
    w7._lend_small[('r', Mem7r, 11)] = w7._lend_small[('w', Mem7r, 11, 'none', 'C', False)] = (kind, 'torch', 191)
    at7k.clear(); at7k.update(k=0, on=False, known=known, slow=0, final=False, op='', begins=0, where='', ignored=False)
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and at7k['on']:
            # (the read's clause begins with the second of these lines, the write's with both in one)
            line = linecache.getline(w7.__file__, frame.f_lineno or 0)
            if '_outcome_lost(outcome):' in line or 'if outcome[0] is not True' in line:
                if not at7k['final'] and at7k['op'] == 'PUSH_EXC_INFO':
                    at7k['begins'] = at7k['k']
                at7k['final'] = True
            at7k['op'] = dis.opname[frame.f_code.co_code[frame.f_lasti]]
            at7k['k'] += 1
            if at7k['k'] == at:
                sys.settrace(None)
                at7k['where'] = f"{frame.f_code.co_name} {at7k['op']}"
                raise KeyboardInterrupt
        return trace
    def ignored(u):
        # (Python 3.14 names the generator in the message only)
        at7k['ignored'] = (u.exc_type is KeyboardInterrupt and
                           (type(u.object).__name__ == 'generator' or 'while closing generator' in (u.err_msg or '')))
    e, hook = None, sys.unraisablehook
    sys.unraisablehook = ignored
    sys.settrace(trace)
    try:
        if kind == 'r':
            w7._read_gpu([('f', [], m)], 'C', 1, 2)
        else:
            w7._write_gpu('f', m, 'none', 0, None, 1, 'C', 2)
    except BaseException as x:
        e = (type(x).__name__, str(x))
    finally:
        sys.settrace(None)
        sys.unraisablehook = hook
    final, steps, slow = at7k['final'], at7k['k'], at7k['slow']
    held = any(k is m for k in w7._kept_after_lost_work) or any(any(k is m for k in c[1]) for c in list(w7._in_gpu_calls.values()))
    got = (held, w7._gpu_lost_work(191), sum(k[3] is m for k in w7._lend_kept))
    w7.pybind11_gpu_set_aside_on = lambda d: 0
    w7._lend_check(None, 191)
    w7.pybind11_gpu_set_aside_on = lambda d: 1
    return e, got, (len(w7._lend_lost), sum(k is m for k in w7._kept_after_lost_work)), slow, final, steps
def slow7r(*a, **k):
    at7k['slow'] += 1
    raise RuntimeError(said7r)
names7r = ('pybind11_read_tiff_gpu', 'pybind11_write_tiff_gpu', '_find_nvcomp', '_check_current_stream', '_lent_call',
           'pybind11_gpu_set_aside_on', 'pybind11_gpu_nothing_set_aside', '_lend_off')
was7r = {n: getattr(w7, n) for n in names7r}
w7.pybind11_read_tiff_gpu = w7.pybind11_write_tiff_gpu = lose7r
w7._find_nvcomp = lambda: None
w7._check_current_stream = lambda *a, **k: None
w7._lent_call = slow7r
w7.pybind11_gpu_set_aside_on = lambda d: 1
w7.pybind11_gpu_nothing_set_aside = lambda: 0
got7r, ok7r = {}, True
for kind in 'rw':
    for off in (False, True):
        for _ in range(2):   # (Python 3.12 traces no bytecode in a first run)
            whole = one7r(kind, off, -1)
        begins = at7k['begins']
        unknown = one7r(kind, off, -1, known=False)
        bad, last, before, dropped = [], 0, 0, 0
        for at in range(1, whole[5] + 1):
            e, got, after, slow, final, _ = one7r(kind, off, at)
            final = final or at == begins
            before += not final
            dropped += at7k['ignored']
            last += final and not got[1]
            if e != (('GpuError', said7r) if at7k['ignored'] else ('KeyboardInterrupt', '')) or not got[0] or slow or (not final and (got != (True, True, 1) or after != (0, 0))):
                bad.append((at, at7k['where'], e, got, after, slow, final))
        good = (whole[:4] == (('GpuError', said7r), (True, True, 1), (0, 0), 0) and unknown[:4] == (('MemoryError', ''), (True, True, 0), (0, 1), 0)
                and before > 10 and last < 150 and dropped < 20 and not bad)
        ok7r = ok7r and good
        got7r[kind + (' lending off' if off else ' small')] = [good, whole, unknown, before, begins, last, dropped, len(bad), bad[:3]]
for n in names7r:
    setattr(w7, n, was7r[n])
for d in (w7._lend_small, w7._kept_after_lost_work, w7._lend_kept, w7._lend_lost, w7._in_gpu_calls, w7._lend_nothing):
    d.clear()
res['7r an interrupt after a call decided inline whose work is lost'] = {'got': got7r, 'ok': ok7r}
# 7s. the same for a lent call whose work is lost: at every bytecode from the binding's raise on lending is paused, the out or
# data kept, and entered for release once or (an interrupt after the pause, before its entry) not at all, and the block kept, or
# entered too, and never freed before that work has ended. And a real
# Ctrl+C that is pending as the binding raises, with the outcome known and not (a MemoryError), on each path, for PyTorch's
# memory and for memory of no allocator: paused, the memory kept. (Line by line on Python 3.9 and 3.10, which crash after some
# hundred exceptions raised from a trace of bytecodes. But for the NOT_TAKEN bytecodes that Python 3.14 leaves
# out of its exception table, so that no try covers them, and where it looks for no signal: each looked up in the table)
step7s = 'opcode' if sys.version_info >= (3, 11) else 'line'
def bare7s(frame):
    return (dis.opname[frame.f_code.co_code[frame.f_lasti]] == 'NOT_TAKEN' and
            not any(x.start <= frame.f_lasti < x.end for x in dis.Bytecode(frame.f_code).exception_entries))
class Mem7n:
    __cuda_array_interface__ = Mem7r.__cuda_array_interface__
def ok7s(lend, ptr, nbytes, book):
    book[0][0], book[0][1] = True, 100 * MiB
    book[3].pop(id(book[0]), None)
def one7s(kind, how, at, known=True, cls=Mem7r, signal=False):
    for x in (w7._kept_after_lost_work, w7._lend_kept, w7._lend_lost, w7._in_gpu_calls, w7._lend_idle, w7._lend_short, w7._lend_inside,
              w7._lend_small):
        x.clear()
    t = w7._lend_turn(191)
    t.flying.clear(); t.queue.clear()
    if ('torch', 191) in w7._lend_askers:
        w7._lend_askers['torch', 191].queue.clear()
    w7._lend_nothing[191] = (0, w7._now(), ('torch',))
    w7._lend_off = how == 'lending off'
    m = cls()
    at7k.clear(); at7k.update(k=0, on=False, where='', ignored=False, bare=False)
    if how == 'lent':
        for _ in range(2):
            lent_call7s(ok7s, m, kind, 64 * MiB, 0, [m], None, None)
    w7._lend_small[('r', cls, 11)] = w7._lend_small[('w', cls, 11, 'none', 'C', False)] = (kind, 'torch', 191)
    freed7.clear(); out7.clear()
    def lose(*a):
        outcome, keep, kept, calls = next(x for x in a if type(x) is tuple and len(x) == 4 and type(x[0]) is list)
        outcome[0], x = False, MemoryError()
        if known:
            kept.extend(keep)
            outcome[0], x = said7r, RuntimeError(said7r)
            calls.pop(id(outcome), None)
        if signal:
            error_and_ctrl_c(x)
        at7k['lost'] = True
        raise x
    def trace(frame, event, arg):
        if frame.f_code.co_filename != w7.__file__:
            return None
        frame.f_trace_opcodes = step7s == 'opcode'
        if event == step7s and at7k.get('lost'):
            at7k['k'] += 1
            if at7k['k'] == at:
                sys.settrace(None)
                at7k['bare'] = bare7s(frame)
                at7k['where'] = f"{frame.f_code.co_name} {frame.f_lineno} {dis.opname[frame.f_code.co_code[frame.f_lasti]]}"
                raise KeyboardInterrupt
        return trace
    def ignored(u):
        # (Python 3.14 names the generator in the message only)
        at7k['ignored'] = (u.exc_type is KeyboardInterrupt and
                           (type(u.object).__name__ == 'generator' or 'while closing generator' in (u.err_msg or '')))
    w7.pybind11_read_tiff_gpu = w7.pybind11_write_tiff_gpu = lose
    e, hook = None, sys.unraisablehook
    sys.unraisablehook = ignored
    if at:
        sys.settrace(trace)
    try:
        if how == 'lent':
            lent_call7s(lambda lend, ptr, nbytes, book: lose(book), m, kind, 64 * MiB, 0, [m], None, None)
        elif kind == 'r':
            w7._read_gpu([('f', [], m)], 'C', 1, 2)
        else:
            w7._write_gpu('f', m, 'none', 0, None, 1, 'C', 2)
    except BaseException as x:
        e = type(x).__name__
    finally:
        sys.settrace(None)
        sys.unraisablehook = hook
    def blocks():
        return sum(isinstance(k, w7._TorchBlock) for k in w7._kept_after_lost_work)
    def held():
        return (any(k is m for k in w7._kept_after_lost_work)
                or any(any(k is m for k in c[1]) for c in list(w7._in_gpu_calls.values())))
    got = (held(), w7._gpu_lost_work(191), sum(k[3] is m for k in w7._lend_kept), blocks(), len(freed7))
    entered = sum(k[2] == 'torch' for k in w7._lend_kept)
    w7.pybind11_gpu_set_aside_on = lambda d: 0
    w7._lend_check(None, 191)
    w7.pybind11_gpu_set_aside_on = lambda d: 1
    return e, got, (len(w7._lend_lost), int(held())), (entered, blocks(), len(freed7))
for n, x in (('_find_nvcomp', lambda: None), ('_check_current_stream', lambda *a, **k: None), ('_lend_device_of', lambda mem: 191),
             ('_lent_call', slow7r), ('pybind11_gpu_set_aside_on', lambda d: 1), ('pybind11_gpu_nothing_set_aside', lambda: 0)):
    was7r[n] = getattr(w7, n)
    setattr(w7, n, x)
lent_call7s = was7r['_lent_call']
got7s, ok7s_ = {}, True
for kind in 'rw':
    for _ in range(2):   # (Python 3.12 traces no bytecode in a first run)
        whole = one7s(kind, 'lent', -1)
    steps, bad, stays, dropped, unentered, uncovered = at7k['k'], [], 0, 0, 0, 0
    for at in range(1, steps + 1):
        x = one7s(kind, 'lent', at)
        if at7k['bare'] and x[1:] == ((True, False, 0, 1, 0), (0, 1), (0, 1, 0)):
            uncovered += 1
            continue
        dropped += at7k['ignored']
        stays += x[3] == (0, 1, 0)
        out0 = x[1:3] == ((True, True, 0, 1, 0), (0, 1))
        unentered += out0
        # (a block not entered: an interrupt in the few bytecodes before its give-back is under way, it stays kept)
        if (x[0] != ('RuntimeError' if at7k['ignored'] else 'KeyboardInterrupt') or x[1:3] != ((True, True, 1, 1, 0), (0, 0)) and not out0
                or x[3] not in ((1, 0, 1), (0, 1, 0))):
            bad.append((at, at7k['where']) + x)
    good = whole == ('RuntimeError', (True, True, 1, 1, 0), (0, 0), (1, 0, 1)) and steps > (200 if step7s == 'opcode' else 50) and stays < 40 and unentered < 150 and dropped < 40 and not bad
    ok7s_ = ok7s_ and good
    got7s[f'{kind} lent'] = [good, steps, stays, unentered, uncovered, dropped, len(bad), bad[:4], whole]
    for how in ('small', 'lending off', 'lent'):
        for known in (True, False):
            for cls in (Mem7r, Mem7n):
                x = one7s(kind, how, 0, known, cls, True)
                b7 = x[1][3]
                good = (x[0] == 'KeyboardInterrupt' and x[1] == (True, True, int(known and cls is Mem7r), b7, 0) and
                        x[2] == (0, int(not (known and cls is Mem7r))) and b7 == (how == 'lent') and x[3][2] == (b7 if known else 0))
                ok7s_ = ok7s_ and good
                if not good:
                    got7s[f'{kind} {how} {"known" if known else "unknown"} {cls.__name__}'] = x
for n, x in was7r.items():
    setattr(w7, n, x)
for d in (w7._lend_small, w7._kept_after_lost_work, w7._lend_kept, w7._lend_lost, w7._in_gpu_calls, w7._lend_nothing):
    d.clear()
res['7s an interrupt after a lent call whose work is lost'] = {'got': got7s, 'ok': ok7s_}
if _torch7 is None:
    sys.modules.pop('torch', None)
else:
    sys.modules['torch'] = _torch7
_s7.signal(_s7.SIGINT, _int7)
_fh7.cancel_dump_traceback_later()
want7f = {'torch worked': [True, [], []], 'torch may still run': [True, [], []],
          'cupy worked': [True, [], []], 'cupy may still run': [True, [], []]}
res['7f an interrupt as a block is given back'] = {'got': r7f, 'ok': r7f == want7f}
# 6s. a lent write made inside a lent read's question or request of CuPy's pool (the read holding the pool's asking lock
# for its GPU, as a finalizer that the pool's garbage collection runs could): nested as inside a write's request, it
# takes neither lock, asks no allocator and lends nothing; the read takes its block. On GPU 3, the read on a
# thread of its own, given 5 s
reset(0, 10 * NEED)
lent('o warm', C(3), kind='r'); lent('o warm', C(3), kind='r')
seen6s = []
def w6s(lend, ptr, nbytes, book):
    outcome, keep, kept, calls = book
    outcome[0] = False
    seen6s.append((lend, ptr != 0, nbytes >> 20))
    outcome[0], outcome[1] = True, NEED
    calls.pop(id(outcome), None)
wr._lent_call(w6s, C(3), 'w', 64 * MiB, 0, [1], None, None)
wr._lent_call(w6s, C(3), 'w', 64 * MiB, 0, [1], None, None)
armed6s, got6s = {'on': False}, {}
_alloc6s = wr._lend_alloc
def alloc6s(m, n, device, stream, grant=None):
    if armed6s['on'] and device == 3:
        armed6s['on'] = False
        seen6s.clear()
        a0 = len(asks)
        wr._lent_call(w6s, C(3), 'w', 64 * MiB, 0, [1], None, None)
        got6s['inner'] = list(seen6s)
        got6s['asks inside'] = asks[a0:]
    return _alloc6s(m, n, device, stream)
wr._lend_alloc = alloc6s
reset(0, 10 * NEED)
armed6s['on'] = True
th = threading.Thread(target=lambda: got6s.setdefault('read', lent('o read', C(3), hold=0.0, kind='r')), daemon=True)
th.start()
th.join(5)
wr._lend_alloc = _alloc6s
res['6s a write nested in a read\'s CuPy request'] = {
    'got': {**got6s, 'returned': not th.is_alive()},
    'ok': not th.is_alive() and got6s.get('inner') == [(-1, False, 0)] and got6s.get('asks inside') == [] and got6s.get('read') == (1, '')
          and used['cupy'] == 0}
# 6t. A lent call made by a signal handler while its thread waits in take's CuPy rule for the pool's asking lock, which
# another thread holds for 0.5 s (POSIX: SIGALRM at 0.1 s; skipped where signal.setitimer is missing): the thread is
# noted, so the nested call lends nothing: it neither waits for that lock (the other thread's hold, about 0.35 s) nor asks
# the pool from inside the waiting call's request, a read as a write. Each returns within 0.2 s; the waiting read then
# takes its block. GPU 8
import signal
r6t = {}
if hasattr(signal, 'setitimer') and threading.current_thread() is threading.main_thread():
    reset(0, 10 * NEED)
    lent('s warm', C(8), kind='r'); lent('s warm', C(8), kind='r')
    seen6t = []
    def w6t(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        seen6t.append((lend, ptr != 0, nbytes >> 20))
        outcome[0], outcome[1] = True, NEED
        calls.pop(id(outcome), None)
    wr._lent_call(w6t, C(8), 'w', 64 * MiB, 0, [1], None, None)
    wr._lent_call(w6t, C(8), 'w', 64 * MiB, 0, [1], None, None)
    for kind in ('r', 'w'):
        reset(0, 10 * NEED)
        lk6t = wr._lend_cupy_lock(8)
        held6t = threading.Event()
        def holder6t():
            with lk6t:
                held6t.set()
                time.sleep(0.5)
        got6t = {}
        def handler6t(sig, frm, kind=kind):
            got6t['at'] = round(time.monotonic() - t6t, 3)
            a0 = len(asks)
            t1 = time.monotonic()
            if kind == 'r':
                got6t['nested'] = lent('s nested', C(8), hold=0.0, kind='r')
            seen6t.clear()
            wr._lent_call(w6t, C(8), kind, 64 * MiB, 0, [1], None, None)
            got6t['nested runs'] = list(seen6t)
            got6t['s'] = round(time.monotonic() - t1, 3)
            got6t['asks inside'] = asks[a0:]
        th6t = threading.Thread(target=holder6t, daemon=True)
        th6t.start()
        held6t.wait(5)
        old6t = signal.signal(signal.SIGALRM, handler6t)
        t6t = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        try:
            got6t['outer'] = lent('s outer', C(8), hold=0.0, kind='r')
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old6t)
        th6t.join(5)
        r6t[kind] = got6t
    res['6t a lent call made by a signal handler while its thread waits for CuPy\'s asking lock'] = {
        'got': r6t,
        'ok': r6t['r'].get('nested') == (1, '')
              and all(g.get('nested runs') == [(-1, False, 0)] and g.get('s', 9) < 0.2 and g.get('asks inside') == []
                      and g.get('outer') == (1, '') for g in r6t.values()) and used['cupy'] == 0}
else:
    print('lend line 6t skipped: no signal.setitimer here, or not the main thread', file=sys.stderr)
# start 5. no case before these saw lend's bit 4 (GpuTiffScratch::nothingCached): their allocators say nothing of what
# they cache, so their lend values are what they were (0, 1, -1)
before_start = [x for x in lnc_seen if x[2]]
res['start 5 earlier cases sent no bit'] = {'answers': len(lnc_seen), 'with the bit': before_start[:5],
                                            'ok': len(lnc_seen) > 0 and not before_start}
# The start cases: a stand-in of what each allocator says it caches free on a GPU ((allocator, device): bytes, None: it
# cannot say), the times it was asked counted by GPU
known_cache, known_asks = {}, {}
_known0 = wr._lend_cached_known
def known_q(m, device):
    known_asks[device] = known_asks.get(device, 0) + 1
    return known_cache.get((m, device))
wr._lend_cached_known = known_q
def lends(name, dev, n, need, kind='r', nb=MiB):
    # (n calls of one kind on GPU dev, each needing need: (lend, a block, its MiB) of each binding call)
    out = []
    for i in range(n):
        c = make_call(name, 0.0, need=need)
        wr._lent_call(c, T(dev), kind, nb, 0, [1], None, None)
        out.extend(c.n['seen'])
    return out
# start 1. every allocator of the call's chain on its GPU says 0 cached: a first call is sent lend 4 (lent nothing, 0
# | 4), a small call 5 (1 | 4); an allocator that cannot say, or one that caches 5 MiB, or a chain with one allocator
# that caches: 0 and 1, as before
reset(10 * NEED)
wr._lend_nothing.clear()
known_cache.update({('torch', 20): 0, ('cupy', 20): 0, ('torch', 22): 5 * MiB, ('torch', 23): 0, ('cupy', 23): 5 * MiB})
wr._lend_lenders[23] = ('torch', 'cupy')
s1 = {d: lends('start1', d, 2, 3 * MiB) for d in (20, 21, 22, 23)}
res['start 1 the bit where every allocator says 0'] = {
    'got': {str(d): v for d, v in s1.items()},
    'ok': s1[20] == [(4, False, 0), (5, False, 0)] and all(s1[d] == [(0, False, 0), (1, False, 0)] for d in (21, 22, 23))
          and used['torch'] == 0}
# start 2. a block given back clears the bit for its GPU at once; a second later, 0 cached, it is set again; the
# allocators asked at most once a second for a GPU: a kind that needs a block on GPU 24 (its first call lent nothing,
# then lent: no bit while it holds its block, see start 11), another kind's first call (lent nothing) at once after a block
# was given back, a third's 1.05 s later; and 10 small calls on GPU 25 in a row
reset(10 * NEED)
wr._lend_nothing.clear(); known_asks.clear()
known_cache.update({('torch', 24): 0, ('cupy', 24): 0, ('torch', 25): 0, ('cupy', 25): 0})
s2a = lends('start2', 24, 3, NEED) + lends('start2', 24, 1, NEED, nb=2 * MiB)
asks24a = known_asks.get(24, 0)
time.sleep(1.05)
s2b = lends('start2', 24, 1, NEED, nb=4 * MiB)
asks24b = known_asks.get(24, 0)
s2c = lends('start2s', 25, 11, 3 * MiB)
res['start 2 cleared by a give-back, refreshed after a second'] = {
    'got': {'GPU 24': s2a + s2b, 'asked then': [asks24a, asks24b], 'GPU 25 small': sorted(set(s2c)), 'asked 25': known_asks.get(25, 0)},
    'ok': s2a == [(4, False, 0), (0, True, NEED >> 20), (0, True, NEED >> 20), (0, False, 0)] and s2b == [(4, False, 0)]
          and asks24a == 1 and asks24b == 2 and s2c[0] == (4, False, 0) and set(s2c[1:]) == {(5, False, 0)}
          and known_asks.get(25, 0) == 1 and used['torch'] == 0}
# start 3. a return with the give-back words teaches the wrapper nothing: a kind's first call returns the words with
# needed 155 MiB, and its call made again works with needed 32 MiB: the next call of the kind is small (lend 1), not lent
# the 155 MiB block
def words_then(needs):
    n = {'seen': []}
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        n['seen'].append((lend, ptr != 0, nbytes >> 20))
        i = len(n['seen']) - 1
        text, need = needs[min(i, len(needs) - 1)]
        outcome[1] = need
        outcome[0] = text or True
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    call.n = n
    return call
reset(10 * NEED)
_total3 = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
c3 = words_then([(SIZED + WORDS, 155 * MiB), ('', 32 * MiB)])
try:
    wr._lent_call(c3, T(26), 'r', MiB, 0, [1], None, None)
    e3 = ''
except Exception as x:
    e3 = f'{type(x).__name__}: {x}'
wr._lend_total = _total3
c3b = make_call('start3 next', 0.0, need=32 * MiB)
wr._lent_call(c3b, T(26), 'r', MiB, 0, [1], None, None)
res['start 3 the give-back words not learnt'] = {
    'got': {'first': c3.n['seen'], 'error': e3[:120], 'next': c3b.n['seen']},
    'ok': not e3 and len(c3.n['seen']) == 2 and c3b.n['seen'] == [(1, False, 0)] and used['torch'] == 0}
# start 4. the answer is kept by GPU: a block given back on GPU 27 clears its bit and not GPU 28's
reset(10 * NEED)
wr._lend_nothing.clear()
known_cache.update({('torch', 27): 0, ('cupy', 27): 0, ('torch', 28): 0, ('cupy', 28): 0})
s4a = lends('start4', 27, 1, NEED) + lends('start4', 28, 1, NEED)
s4b = lends('start4', 27, 1, NEED)
s4c = lends('start4', 28, 1, NEED, nb=2 * MiB) + lends('start4', 27, 1, NEED, nb=2 * MiB)
res['start 4 kept by GPU'] = {
    'got': {'firsts': s4a, 'GPU 27 lent': s4b, 'then 28, 27': s4c},
    'ok': s4a == [(4, False, 0), (4, False, 0)] and s4b == [(0, True, NEED >> 20)]
          and s4c == [(4, False, 0), (0, False, 0)] and used['torch'] == 0}
# start 6. a call that reports the CPU route for want of nvCOMP's start (startShort, its outcome's item 3) has the
# allocators asked again at once: on GPU 30, whose answer "nothing cached" is kept from a call before the caller's own
# code filled PyTorch's cache (5 MiB), the next call is sent no bit (asked for the give-back); on GPU 31, where nothing
# is cached still, the bit stays. A second such report asks GPU 31's allocators once more, and not GPU 30's, which were
# said to cache something: that call was sent no bit, and went to the CPU for its strips' sake
def start_short_call(flag):
    n = {'seen': []}
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        n['seen'].append((lend, ptr != 0, nbytes >> 20))
        outcome[1] = 3 * MiB
        if len(outcome) > 3:
            outcome[3] = flag
        outcome[0] = True
        calls.pop(id(outcome), None)
    call.n = n
    return call
reset(10 * NEED)
wr._lend_nothing.clear(); known_asks.clear()
got6s = {}
for dv in (30, 31):
    known_cache.update({('torch', dv): 0, ('cupy', dv): 0})
    seen = []
    for i, flag in enumerate((False, False, True, True, False)):
        if i == 2 and dv == 30:
            # (the caller's own code fills PyTorch's cache after the answer was kept)
            known_cache[('torch', dv)] = 5 * MiB
        c = start_short_call(flag)
        wr._lent_call(c, T(dv), 'r', MiB, 0, [1], None, None)
        seen.extend(c.n['seen'])
    got6s[dv] = {'seen': seen, 'asked': known_asks.get(dv, 0)}
res['start 6 a CPU route for the start asks the allocators again'] = {
    'got': {str(k): v for k, v in got6s.items()},
    'ok': [x[0] for x in got6s[30]['seen']] == [4, 5, 5, 1, 1] and [x[0] for x in got6s[31]['seen']] == [4, 5, 5, 5, 5]
          and got6s[30]['asked'] == 2 and got6s[31]['asked'] == 3 and used['torch'] == 0}
# start 7. an emptied cache is asked about again at once: on GPU 32 (CuPy's memory), the pool caching 5 MiB (no bit), the
# wrapper's own free_all_blocks (_lend_cupy_back, with a stand-in cupy module whose pool then caches 0): the next call,
# within the second, carries the bit; on GPU 33 (PyTorch's), its cache 5 MiB, a call whose block PyTorch refuses (its
# cache then emptied, 0 left), as the smaller ones after it, so that it holds none: that same call is sent the bit (its
# request's refusal comes before its binding call)
import types as _t7
reset(10 * NEED)
wr._lend_nothing.clear()
known_cache.update({('cupy', 32): 5 * MiB, ('torch', 32): 0})
s7a = []
c = make_call('start7 c1', 0.0, need=3 * MiB); wr._lent_call(c, C(32), 'r', MiB, 0, [1], None, None); s7a += c.n['seen']
class _Pool7:
    def malloc(self, n):
        return None
    def free_all_blocks(self):
        known_cache[('cupy', 32)] = 0
        mode7.append(relaxed7[0])
_pool7 = _Pool7()
# (the thread's capture mode is relaxed while the pool frees, and set back: another thread's capture stays valid)
mode7, relaxed7 = [], [False]
_relaxed7 = wr.pybind11_gpu_relaxed
def relaxed_in7(f):
    relaxed7[0] = True
    try:
        return f()
    finally:
        relaxed7[0] = False
wr.pybind11_gpu_relaxed = relaxed_in7
class _Dev7:
    # (Device() is the current one, which use() sets; no CUDA context, as the wrapper asks for it)
    at = 0
    def __init__(self, d=None):
        self.id = _Dev7.at if d is None else d
    def use(self):
        _Dev7.at = self.id
fc7 = _t7.ModuleType('cupy')
fc7.cuda = _t7.SimpleNamespace(Device=_Dev7, driver=_t7.SimpleNamespace(ctxGetCurrent=lambda: 0, ctxSetCurrent=lambda c: None), get_allocator=lambda: _pool7.malloc)
had7 = sys.modules.get('cupy')
sys.modules['cupy'] = fc7
try:
    back7 = wr._lend_cupy_back(32)
finally:
    wr.pybind11_gpu_relaxed = _relaxed7
    if had7 is None:
        sys.modules.pop('cupy', None)
    else:
        sys.modules['cupy'] = had7
c = make_call('start7 c2', 0.0, need=3 * MiB); wr._lent_call(c, C(32), 'r', MiB, 0, [1], None, None); s7a += c.n['seen']
known_cache.update({('torch', 33): 5 * MiB, ('cupy', 33): 0})
_alloc7 = wr._lend_alloc
def alloc7(m, n, device, stream, grant=None):
    if device == 33 and m == 'torch':
        known_cache[('torch', 33)] = 0
        asks.append((m, n >> 20, False))
        raise RuntimeError('CUDA out of memory (a stand-in)')
    return _alloc7(m, n, device, stream)
s7b = []
c = make_call('start7 t1', 0.0); wr._lent_call(c, T(33), 'r', MiB, 0, [1], None, None); s7b += c.n['seen']
wr._lend_alloc = alloc7
c = make_call('start7 t2', 0.0); wr._lent_call(c, T(33), 'r', MiB, 0, [1], None, None); s7b += c.n['seen']
wr._lend_alloc = _alloc7
res['start 7 an emptied cache asked again at once'] = {
    'got': {'CuPy, free_all_blocks': [back7, s7a], 'PyTorch, a refusal': s7b, 'relaxed, then': [mode7, relaxed7]},
    'ok': back7 is True and mode7 == [True] and relaxed7 == [False] and [x[0] for x in s7a] == [0, 5] and len(s7b) >= 2 and s7b[0][0] == 0 and s7b[1][0] & 4 == 4 and used['torch'] == 0}
# start 9. the call made again after the give-back words carries no bit 4, though the give-back has just left the
# allocators saying 0 cached: it was asked, and must plan nvCOMP's start as a lender's (with the bit it took the CPU
# route in the short second)
reset(10 * NEED)
wr._lend_nothing.clear()
known_cache.update({('torch', 35): 0, ('cupy', 35): 0})
_total9 = wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
c9 = words_then([(SIZED + WORDS, 32 * MiB), ('', 32 * MiB)])
try:
    wr._lent_call(c9, T(35), 'r', MiB, 0, [1], None, None)
    e9 = ''
except Exception as x:
    e9 = f'{type(x).__name__}: {x}'
wr._lend_total = _total9
res['start 9 the call made again after a give-back carries no bit'] = {
    'got': {'calls': c9.n['seen'], 'error': e9[:120]},
    'ok': not e9 and len(c9.n['seen']) == 2 and c9.n['seen'][1][0] & 4 == 0 and used['torch'] == 0}
# start 10. a small call asks about the GPU of its own memory: a kind found small on GPU 40, then calls of it on GPU 41, read
# and written through _read_gpu and _write_gpu: GPU 40 caches nothing and GPU 41 5 MiB: no bit on 41, the bit on 40; GPU
# 40 5 MiB and GPU 41 nothing: the other way round; a call on 41 that took the CPU route for the start (startShort) has
# GPU 41's allocators asked again, not GPU 40's, and none once they are known to cache something; memory whose GPU cannot
# be told: no bit, nothing asked
class Cai10(CaiR):
    def __init__(self, dev):
        CaiR.__init__(self)
        self.dev = dev
_devof10, _rb10, _wb10 = wr._lend_device_of, wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu
wr._lend_device_of = lambda mem: mem.dev
flag10 = {'short': False}
def binding10(seen):
    def b(*a):
        k = 4 if len(a) <= 8 else 12
        outcome, keep, kept, calls = a[k]
        seen.append(a[k + 1])
        outcome[0], outcome[1], outcome[3] = True, 2 * MiB, flag10['short']
        calls.pop(id(outcome), None)
    return b
def one10(kind, dev):
    seen = []
    wr.pybind11_read_tiff_gpu = wr.pybind11_write_tiff_gpu = binding10(seen)
    if kind == 'r':
        wr._read_gpu([(lname, [], Cai10(dev))], 'C', 1, None)
    else:
        wr._write_gpu(os.path.join(ldir, 's10.tif'), Cai10(dev), 'none', 0, None, 1, 'C', None)
    return seen
reset(10 * NEED)
wr._lend_nothing.clear()
wr._lend_lenders[40] = wr._lend_lenders[41] = ('torch',)
got10 = {}
for kind in 'rw':
    known_cache.update({('torch', 40): 0, ('torch', 41): 5 * MiB})
    wr._lend_nothing.clear()
    g = got10[kind] = {'found small on 40': one10(kind, 40) + one10(kind, 40)}
    wr._lend_nothing.clear()
    g['41 caches'] = one10(kind, 41) + one10(kind, 40)
    known_cache.update({('torch', 40): 5 * MiB, ('torch', 41): 0})
    wr._lend_nothing.clear()
    g['40 caches'] = one10(kind, 41) + one10(kind, 40)
    # (the caller's own code fills the cache on GPU 41 after its answer was kept)
    known_cache[('torch', 41)] = 5 * MiB
    known_asks.clear()
    flag10['short'] = True
    g['startShort'] = one10(kind, 41)
    flag10['short'] = False
    g['asked again'] = {str(d): n for d, n in known_asks.items()}
    g['after it'] = one10(kind, 41)
    known_asks.clear()
    flag10['short'] = True
    g['startShort, cached'] = one10(kind, 41) + [dict(known_asks)]
    flag10['short'] = False
    g['no GPU told'] = one10(kind, None) + [dict(known_asks)]
wr._lend_device_of, wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = _devof10, _rb10, _wb10
wr._lend_lenders.pop(40, None); wr._lend_lenders.pop(41, None)
want10 = {'found small on 40': [4, 5], '41 caches': [1, 5], '40 caches': [5, 1], 'startShort': [5], 'asked again': {'41': 1},
          'after it': [1], 'startShort, cached': [1, {}], 'no GPU told': [1, {}]}
res["start 10 a small call asks about its own memory's GPU"] = {'got': got10, 'ok': all(g == want10 for g in got10.values())}
# start 11. a call that holds a block carries no bit, and its allocators are not asked: what they say leaves the block out
# (PyTorch's only cached segment given out whole reads 0 cached), though given back it may be what nvCOMP's start needs
reset(10 * NEED)
wr._lend_nothing.clear(); known_asks.clear()
known_cache[('torch', 42)] = 0
s11a = lends('start11', 42, 1, NEED)
wr._lend_nothing.clear(); known_asks.clear()
s11b = lends('start11', 42, 1, NEED)
res['start 11 no bit while a block is held'] = {
    'got': {'first': s11a, 'lent a block': s11b, 'asked': known_asks.get(42, 0)},
    'ok': s11a == [(4, False, 0)] and s11b == [(0, True, NEED >> 20)] and known_asks.get(42, 0) == 0 and used['torch'] == 0}
# start 12. with CPPTIFF_GPU_STRICT=1, looked at by each call, no call is sent the bit and no allocator is asked, whatever is
# cached, also from the first call after it is set, within the second of a kept "nothing cached"; without it again, the
# answers as before
reset(10 * NEED)
wr._lend_nothing.clear()
strict12 = os.environ.pop('CPPTIFF_GPU_STRICT', None)
known_cache[('torch', 43)] = 0
s12 = {'first': lends('start12', 43, 2, 3 * MiB)}
def strict_lends(tag, strict):
    if strict:
        os.environ['CPPTIFF_GPU_STRICT'] = '1'
    known_asks.clear()
    try:
        s12[tag] = [x[0] for x in lends('start12', 43, 1, 3 * MiB)] + [known_asks.get(43, 0)]
    finally:
        os.environ.pop('CPPTIFF_GPU_STRICT', None)
strict_lends('strict within the second', True)
strict_lends('kept, no longer strict', False)
time.sleep(1.05)
strict_lends('strict, 0 cached', True)
known_cache[('torch', 43)] = 5 * MiB
strict_lends('strict, cache filled', True)
strict_lends('cache filled', False)
if strict12 is not None:
    os.environ['CPPTIFF_GPU_STRICT'] = strict12
res['start 12 STRICT uses no kept bit'] = {
    'got': s12,
    'ok': [x[0] for x in s12['first']] == [4, 5] and s12['kept, no longer strict'] == [5, 0]
          and s12['strict within the second'] == s12['strict, 0 cached'] == s12['strict, cache filled'] == [1, 0] and s12['cache filled'] == [1, 1]}
# start 13. every allocator of the call's own chain is asked: memory known only by its interface on GPU 44, where nothing has
# lent yet, borrows from PyTorch's and CuPy's allocators (_lend_bootstrap): PyTorch caches 0 and CuPy's pool 5 MiB: no
# bit, also with an answer kept that was asked of PyTorch's alone, and also asked again after a CPU route for the start;
# both 0: the bit
_devof13 = wr._lend_device_of
wr._lend_device_of = lambda mem: 44
def boot_call(flag=False, nb=MiB):
    c = start_short_call(flag)
    wr._lent_call(c, Cai(), 'r', nb, 0, [1], None, None)
    return [x[0] for x in c.n['seen']]
reset(10 * NEED, 10 * NEED)
wr._lend_lenders.pop(44, None)
wr._lend_boot[44] = (wr._now() + 60, ('torch', 'cupy'))
known_cache.update({('torch', 44): 0, ('cupy', 44): 5 * MiB})
wr._lend_nothing.clear()
s13 = {'CuPy caches': boot_call()}
wr._lend_nothing[44] = (4, wr._now(), ('torch',))
s13['an answer of PyTorch alone kept'] = boot_call(nb=2 * MiB)
known_cache[('cupy', 44)] = 0
wr._lend_nothing.clear()
s13['nothing cached'] = boot_call(nb=4 * MiB)
known_cache[('cupy', 44)] = 5 * MiB
s13['startShort, then the next'] = boot_call(True, nb=8 * MiB) + boot_call(nb=16 * MiB)
wr._lend_device_of = _devof13
wr._lend_boot.pop(44, None)
res["start 13 the call's whole chain asked"] = {
    'got': s13,
    'ok': s13 == {'CuPy caches': [0], 'an answer of PyTorch alone kept': [0], 'nothing cached': [4], 'startShort, then the next': [4, 0]}}
# start 14. a forked child keeps none of the parent's answers
wr._lend_nothing[45] = (4, wr._now(), ('torch',))
wr._lend_forked()
res['start 14 a forked child keeps no answer'] = {'got': [str(k) for k in wr._lend_nothing], 'ok': not wr._lend_nothing}
# start 15. nvCOMP's start looked at again between a call's two runs: the first fails short of GPU memory for the CPU route's
# 31 MiB, its error not naming the start; the second, lent those 31 MiB, fails needing 152 MiB, its error naming the start.
# With PyTorch's pool and the device modelled (1 MiB free on the device, 164 cached; a refusal puts the cache on the
# device; a block given back goes to the cache): what it needs now asked for once more: served, the third run holds the 152
# MiB and works; refused (the cache in pieces of at most 100 MiB), the third has no scratch and works, the cache being on
# the device by then; every run failing: a bounded number of runs, the last with no scratch, and its error raised, also
# where each run needs more than the one before (one more block, not two), and with CPPTIFF_GPU_STRICT=1. With that set a
# bigger block is no help, as it leaves the device no room for the start, and nothing goes to the CPU ('strict served':
# the cache whole, the call works where the device itself has room): the caches go back to the device instead, once, and
# the last run has no block; not while the device is paused for lost work ('strict paused': no scratch then). One
# extra request a call, whose wait in the line is what is left of the call's limit; another lent call that stays under way
# is waited for no longer than that limit in all
STRICT15 = 'GPU: "a.tif": its zstd or deflate strips would be decoded on the host, since x (CPPTIFF_GPU_STRICT)'
strict15 = os.environ.pop('CPPTIFF_GPU_STRICT', None)
_alloc15, _free15, _again15, _total15 = wr._lend_alloc, wr._lend_free, wr._Lend.again, wr._lend_total
dev15, asks15, agains15 = {}, [], []
def alloc15(m, n, device, stream, grant=None):
    if n <= min(dev15['cache'], dev15['piece']):
        dev15['cache'] -= n
        asks15.append((n >> 20, True))
        return Held(m, n), 4096
    dev15['free'] += dev15['cache']
    dev15['cache'] = 0
    asks15.append((n >> 20, False))
    raise RuntimeError('CUDA out of memory (a stand-in)')
def free15(m, held):
    dev15['cache'] += held.n
def again15(self, needed, give_back=None):
    agains15.append(None if needed is None else needed >> 20)
    return _again15(self, needed, give_back)
def run15(kind, how, limit=None):
    what = 'GPU: Not enough GPU memory for this read (' if kind == 'r' else 'GPU: GPU write of "a b.tif": Not enough GPU memory for this write ('
    dev15.update({'free': MiB, 'cache': 164 * MiB, 'piece': (100 if how in ('refused', 'refused, all fail', 'strict') else 1 << 30) * MiB})
    if how == 'growing':
        dev15['cache'] = 2000 * MiB
    asks15.clear(); agains15.clear()
    seen = []
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        seen.append((lend, nbytes >> 20))
        n = len(seen)
        start = "(56 MiB of it for nvCOMP's start on this GPU)"
        if n == 1:
            text, need = what + '31 MiB more needed, 1 MiB free): x', 31
        elif n == 2:
            text, need = what + f'152 MiB more needed {start}, 1 MiB free): x', 152
            if how == 'strict paused':
                # (another call's work lost on that GPU meanwhile)
                qv[46] = 1
                wr._lend_lose(46)
        elif n > 8:
            text, need = '', 31   # (no limit on its runs: ended here)
        elif how == 'growing':
            text, need = what + f'{100 * n} MiB more needed {start}, 1 MiB free): x', 100 * n
        elif how == 'strict':
            text, need = STRICT15, 31
        elif how == 'strict served':
            # (its start is refused beside a block it holds, with 1 MiB free on the device)
            ok = dev15['free'] >= (56 if nbytes >= 152 * MiB else 152) * MiB
            text, need = ('', 152) if ok else (what + f'152 MiB more needed {start}, 1 MiB free): x' if n == 2 else STRICT15, 152)
        elif how in ('refused, all fail', 'strict paused'):
            text, need = what + f'152 MiB more needed {start}, 1 MiB free): x', 152
        else:
            # (it works with the block it needs, and with no scratch where the device itself has room)
            ok = nbytes >= 152 * MiB or (lend == -1 and dev15['free'] >= 152 * MiB)
            text, need = ('', 152) if ok else (what + f'152 MiB more needed {start}, 1 MiB free): x', 152)
        outcome[0], outcome[1] = text or True, need * MiB
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    if how.startswith('strict'):
        os.environ['CPPTIFF_GPU_STRICT'] = '1'
    t = time.monotonic()
    try:
        wr._lent_call(call, T(46), kind, 3 * MiB, 0, [1], None, None)
        e = ''
    except Exception as x:
        e = str(x)
    os.environ.pop('CPPTIFF_GPU_STRICT', None)
    qv[46] = 0
    [wr._lend_lost.pop(e, None) for e in wr._lend_lost_on(46)]
    return {'calls': seen, 'asks': list(asks15), 'agains': list(agains15), 'error': e[:200], 'device free': dev15['free'] >> 20,
            's': round(time.monotonic() - t, 2)}
got15 = {}
for kind in 'rw':
    for how in ('served', 'refused', 'refused, all fail', 'growing', 'strict', 'strict served', 'strict paused', 'line held'):
        reset(10 * NEED)
        wr._lend_hints.pop((kind, 'torch', 46, (3 * MiB).bit_length()), None)
        wr._lend_start.clear(); wr._lend_unlent.clear()
        wr._lend_alloc, wr._lend_free, wr._Lend.again = alloc15, free15, again15
        wr._lend_total = lambda m, device: 1 << 40
        other15 = None
        if how == 'line held':
            # (another lent call under way on that GPU all along, and a limit of 0.5 s)
            os.environ['CPPTIFF_GPU_TIMEOUT'] = '0.5'
            other15 = Dev(46)
            wr._lend_turn(46).flying[other15] = None
        got15[f'{kind} {how}'] = run15(kind, 'served' if how == 'line held' else how)
        os.environ.pop('CPPTIFF_GPU_TIMEOUT', None)
        wr._lend_turn(46).flying.pop(other15, None)
        wr._lend_alloc, wr._lend_free, wr._Lend.again, wr._lend_total = _alloc15, _free15, _again15, _total15
if strict15 is not None:
    os.environ['CPPTIFF_GPU_STRICT'] = strict15
runs15 = {'served': [(0, 0), (0, 31), (0, 152)], 'refused': [(0, 0), (0, 31), (-1, 0)], 'refused, all fail': [(0, 0), (0, 31), (-1, 0)],
          'growing': [(0, 0), (0, 31), (0, 152), (-1, 0)], 'strict': [(0, 0), (0, 31), (0, 0)],
          'strict served': [(0, 0), (0, 31), (0, 0)], 'strict paused': [(0, 0), (0, 31), (-1, 0)], 'line held': [(0, 0), (0, 31), (0, 152)]}
def ok15(k, g):
    how = k[2:]
    # (a read goes with lend 5 before it goes with no scratch, see start 20; this library answers that as any lend)
    strict = how.startswith('strict')
    runs = runs15[how] if k[0] == 'w' or strict else [y for x in runs15[how] for y in (((5, 0), x) if x[0] == -1 else (x,))]
    err = {'refused, all fail': '152 MiB more needed', 'growing': ('500' if k[0] == 'r' else '400') + ' MiB more needed', 'strict': STRICT15, 'strict paused': '152 MiB more needed'}.get(how)
    return (g['calls'] == runs and g['agains'] == [31, None if strict else 152]
            and (how != 'strict served' or (g['device free'] == 165 and [ok for _, ok in g['asks']] == [True, False]))
            and (how != 'strict paused' or (g['device free'] == 1 and len(g['asks']) == 1)) and (err in g['error'] if err else g['error'] == '')
            and (how != 'refused' or g['device free'] == 165) and (how != 'line held' or 0.4 < g['s'] < 0.9))
res["start 15 the start short at a call's second run"] = {
    'got': got15, 'bad': [k for k, g in got15.items() if not ok15(k, g)], 'ok': all(ok15(k, g) for k, g in got15.items())}
# start 20 to 29. reads whose nvCOMP start has no room beside their buffers (_lend_start). A GPU modelled for them: its free
# memory and what the allocator caches (MiB; the allocator serves a block from its cache, else from the device, else gives
# its cache back to the device and tries again; one given back goes to the cache), and the library's rules for a 32 MiB
# zstd read: 155 MiB of buffers, 56 more on the device for nvCOMP's start, 32 on the CPU route. A read that starts nvCOMP
# in a block that holds only part of its buffers decodes in small parts from then on ('parts')
class Gpu20:
    # (need, cpu: a read's buffers on the GPU and on the CPU route; pieces: what the allocator caches in pieces between
    # live blocks, which serve no block and cannot be given back: PyTorch says so (lie: it does not), CuPy's pool counts
    # them as free; setup: the read's slot is not set up yet, which takes 2 MiB of the device)
    def __init__(self, dev, free, cache, most=1 << 30, name='torch', need=155, cpu=32, pieces=0, lie=False):
        self.dev, self.free, self.cache, self.most, self.name = dev, free, cache, most, name
        self.need, self.cpu, self.pieces, self.lie, self.setup, self.setup_asked = need, cpu, pieces, lie, False, False
        self.started = self.asked = False
        self.runs, self.asks, self.looks, self.lk = [], [], 0, threading.RLock()
        self.mine = threading.local()   # (its runs list: those of this thread's read, as others run beside it)
        self.after = {}   # (after so many runs of the library: what is free on the device from then on)
        gpus20[dev] = self
    def alloc(self, n):
        with self.lk:
            self.asks.append(n)
            for _ in range(2):
                if n <= self.most and self.cache >= n:
                    self.cache -= n
                    return
                if n <= self.most and self.free >= n:
                    self.free -= n
                    return
                self.free, self.cache = self.free + self.cache, 0
            raise RuntimeError('CUDA out of memory (a stand-in)')
    def lib(self, lend, block):
        # (the way the read went, what it says it needs, its startShort, its error; 64 more in lend: idle buffers let go of first, no other rule)
        lend = lend if lend < 0 else lend & ~64
        head = 'GPU: Not enough GPU memory for this read ('
        G, H = self.need, self.cpu
        named = head + f"{G + 56} MiB more needed (56 MiB of it for nvCOMP's start on this GPU), x MiB free): x"
        if self.setup and self.free < 2:
            asked, self.setup_asked = self.setup_asked, self.setup_asked or lend in (0, 1)
            return 'error', 0, False, head + '1 MiB free, for its setup): x' + ('; its setup takes memory from the GPU itself: a caller whose allocator caches '
                                             'GPU memory ' + wr._GIVE_BACK if lend in (0, 1) and not asked else '')
        self.setup = False
        whole = block >= G or self.free >= G
        if self.started:
            return ('gpu' if whole else 'parts'), G, False, ''
        if (block >= G and self.free >= 56) or self.free >= G + 56 or (0 < block < G and self.free >= 56 + block):
            self.started = True
            return ('gpu' if block >= G or self.free >= G + 56 else 'parts'), G, False, ''
        if os.environ.get('CPPTIFF_GPU_STRICT') == '1':
            return 'error', G, False, named
        if self.free >= 56 and lend == 0:
            return 'error', G, False, named
        # (a small call that does not say its caches are empty is asked for them wherever the start is short)
        if ((lend == 0 and self.free < 56) or lend == 1) and not self.asked:
            self.asked = True
            return 'error', G, False, named + WORDS
        if block >= H or self.free >= H:
            return 'cpu', H, True, ''
        return 'error', H, False, head + '8 MiB more needed, x MiB free, for its smallest part): x'
    def call(self, lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        with self.lk:
            way, need, short, text = self.lib(lend, nbytes >> 20)
            self.runs.append((lend, nbytes >> 20, way))
            getattr(self.mine, 'runs', []).append(self.runs[-1])
            self.free = self.after.get(len(self.runs), self.free)
        outcome[1], outcome[3] = (0, False) if lend == -1 else (need * MiB, short)
        outcome[0] = text or True
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    def read(self, n=1, nb=32 * MiB, kind='r'):
        # (n reads: each one's library runs; an error that reaches the caller as its text)
        out = []
        for _ in range(n):
            self.mine.runs = mine = []
            try:
                wr._lent_call(self.call, (T if self.name == 'torch' else C)(self.dev), kind, nb, 0, [1], None, None)
                out.append(mine)
            except Exception as x:
                out.append(mine + [str(x)[:90]])
        return out
gpus20 = {}
class Held20:
    def __init__(self, g, n):
        self.g, self.n = g, n
def alloc20(m, n, device, stream, grant=None):
    gpus20[device].alloc(n >> 20)
    return Held20(gpus20[device], n >> 20), 4096
def free20(m, held):
    with held.g.lk:
        held.g.cache += held.n
def rooms20(chain, device):
    g = gpus20[device]
    g.looks += 1
    return {m: (g.free + g.cache + g.pieces) * MiB for m in chain}
saved20 = (wr._lend_alloc, wr._lend_free, wr._lend_rooms, wr._lend_cached, wr._lend_cached_known, wr._lend_total, wr._lend_cupy_back)
def cupy_back20(device):
    g = gpus20[device]
    g.free, g.cache = g.free + g.cache, 0
    wr._lend_nothing.pop(device, None)
    return True
strict20 = os.environ.pop('CPPTIFF_GPU_STRICT', None)
wr._lend_alloc, wr._lend_free, wr._lend_rooms, wr._lend_cupy_back = alloc20, free20, rooms20, cupy_back20
wr._lend_cached = lambda m, device: (gpus20[device].cache + gpus20[device].pieces) * MiB
wr._lend_cached_known = lambda m, device: (gpus20[device].cache + (gpus20[device].pieces if m == 'cupy' or gpus20[device].lie else 0)) * MiB
wr._lend_total = lambda m, device: 1 << 40
reset(10 * NEED)
wr._lend_start.clear(); wr._lend_unlent.clear(); wr._lend_nothing.clear()
FULL, OFF = (0, 0, 'error'), (5, 0, 'cpu')
# start 20. 80 MiB free, 32 cached: a kind's first read runs twice (the sized error, then the CPU route with lend 5), the
# next 29 once each, the allocator asked for nothing and its cache left as it is, also once the kind's last 16 needed little
# (it does not turn small: a small read would have the cache given back, and here nvCOMP started in small parts with it); a
# second later one looks at the room and goes on so
g = Gpu20(50, 80, 64)
a20 = g.read(30)
looks20 = g.looks
time.sleep(1.05)
b20 = g.read(5)
res['start 20 a read runs once while the start is short'] = {
    'got': {'first': a20[0], 'then': sorted(set(map(tuple, a20[1:]))), 'later': b20, 'asks': g.asks, 'cache': g.cache, 'looks': g.looks - looks20},
    'ok': a20 == [[FULL, OFF]] + [[OFF]] * 29 and b20 == [[OFF]] * 5 and not g.asks and g.cache == 64 and g.looks - looks20 == 1}
# start 21. the device's memory comes free within the second: the next read starts nvCOMP by itself, and the one after is
# lent its block as ever
g = Gpu20(51, 80, 32)
g.read(3)
g.free = 400
b21 = g.read(3)
res['start 21 room on the device within the second'] = {
    'got': {'runs': b21, 'entries': [k for k in wr._lend_start if k[2] == 51]},
    'ok': b21 == [[(5, 0, 'gpu')], [(64, 155, 'gpu')], [(0, 155, 'gpu')]] and not [k for k in wr._lend_start if k[2] == 51]}
# start 22. the give-back that pays: a full device and a big cache. A first read has the cache given back once and starts
# nvCOMP; so does a kind that was short before the cache filled, once its second is over
g = Gpu20(52, 20, 2048)
a22 = g.read(3)
h = Gpu20(53, 80, 32)
h.read(2)
h.free, h.cache = 20, 2048
b22 = h.read(2)
time.sleep(1.05)
c22 = h.read(3)
res['start 22 the give-back that pays'] = {
    'got': {'fresh': a22, 'within the second': b22, 'after': c22, 'started': [g.started, h.started]},
    'ok': a22[0][0] == FULL and a22[0][-1][2] == 'gpu' and a22[1:] == [[(0, 155, 'gpu')]] * 2 and g.started
          and [r[-1] for r in b22] == [(68, 32, 'cpu'), (4, 32, 'cpu')] and len(b22[1]) == 1 and c22[0][-1][2] == 'gpu'
          and c22[1:] == [[(0, 155, 'gpu')]] * 2 and h.started}
# start 23. by GPU, allocator and size: a kind short on GPU 54 leaves another GPU's, CuPy's and a bigger read's first run as
# it was
g = Gpu20(54, 80, 32)
g.read(2)
o = Gpu20(55, 600, 0)
d23 = {'GPU 55': o.read(1), 'bigger': g.read(1, nb=64 * MiB), 'same again': g.read(1)}
g.name = 'cupy'
d23['CuPy'] = g.read(1)
res['start 23 by GPU, allocator and size'] = {
    'got': d23, 'ok': d23 == {'GPU 55': [[(4, 0, 'gpu')]], 'bigger': [[FULL, OFF]], 'same again': [[OFF]], 'CuPy': [[FULL, OFF]]}}
# start 24. no block that keeps the start out: half of one with 128 MiB free and 32 cached (nvCOMP then started in small
# parts), a whole one with 160 and 8, or after the give-back with 40 and 130; nor half of one where the allocator refuses
# the whole after all. A block that leaves the start its room is taken: 160 and 64
got24 = {}
for dv, fr, ca, mo in ((56, 128, 32, 1 << 30), (57, 160, 8, 1 << 30), (58, 40, 130, 1 << 30), (59, 160, 64, 1 << 30)):
    g = Gpu20(dv, fr, ca, most=mo)
    r = g.read(4)
    time.sleep(1.05)
    r += g.read(4)
    got24[f'{fr} free, {ca} cached'] = {
        'ways': sorted({x[2] for q in r for x in q}), 'blocks': sorted({x[1] for q in r for x in q}), 'most runs after the first': max(len(q) for q in r[1:4]),
        'left on the device': g.free}
v24 = list(got24.values())
res['start 24 no block that keeps the start out'] = {
    'got': got24, 'ok': all('parts' not in v['ways'] for v in v24) and [v['blocks'] for v in v24[:3]] == [[0]] * 3
                        and v24[3]['ways'] == ['error', 'gpu'] and v24[3]['blocks'] == [0, 155] and all(v['most runs after the first'] == 1 for v in v24)
                        and v24[1]['left on the device'] == 160 and v24[2]['left on the device'] == 170}
# (room for both, but the allocator refuses a block of the whole: none of half its size either while nvCOMP has not started)
g = Gpu20(60, 80, 32, most=100)
g.read(2)
g.free, g.cache = 60, 170
time.sleep(1.05)
r24 = g.read(1)
res['start 24b a refused block is not halved'] = {'got': {'runs': r24, 'asks': g.asks}, 'ok': g.asks and set(g.asks) == {155} and not [x for q in r24 for x in q if 0 < x[1] < 155]
                                                                                       and 'parts' not in [x[2] for q in r24 for x in q]}
# start 25. with CPPTIFF_GPU_STRICT=1 nothing is remembered and nothing goes with lend 5: such a read's runs, and one with no scratch at the end
g = Gpu20(61, 80, 32)
os.environ['CPPTIFF_GPU_STRICT'] = '1'
a25 = g.read(2)
os.environ.pop('CPPTIFF_GPU_STRICT', None)
n25 = [k for k in wr._lend_start if k[2] == 61]
h = Gpu20(62, 80, 32)
h.read(1)
os.environ['CPPTIFF_GPU_STRICT'] = '1'
b25 = h.read(1)
os.environ.pop('CPPTIFF_GPU_STRICT', None)
res['start 25 not with CPPTIFF_GPU_STRICT'] = {
    'got': {'strict': a25, 'entries': n25, 'short before': b25},
    'ok': not n25 and all(q[-3][0] == 0 and q[-2][0] == -1 and '211 MiB more needed' in q[-1] for q in a25 + b25) and not [x for q in a25 + b25 for x in q[:-1] if x[0] in (4, 5)]}
# start 26. 8 readers of one kind at once: every read of theirs one run, before its second is over and after, when one of
# them alone looks at the room
g = Gpu20(63, 80, 32)
g.read(1)
def readers26(n):
    out = [None] * 8
    go = threading.Barrier(8)
    def one(i):
        go.wait(30)
        out[i] = g.read(n)
    th = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    [t.start() for t in th]
    [t.join(60) for t in th]
    return [q for r in out for q in (r or [['no answer']])]
a26 = readers26(5)
time.sleep(1.05)
looks26 = g.looks
b26 = readers26(1)
res['start 26 eight readers at once'] = {
    'got': {'before': len(a26), 'after': len(b26), 'other runs': [q for q in a26 + b26 if q != [OFF]][:3], 'looks': g.looks - looks26, 'asks': g.asks},
    'ok': len(a26) == 40 and len(b26) == 8 and all(q == [OFF] for q in a26 + b26) and not g.asks and
          # (without the GIL, which cpptiff's module turns on, two can take the look together)
          (g.looks - looks26 == 1 or not getattr(sys, '_is_gil_enabled', lambda: True)())}
# start 27. a write whose error names the start (none does without CPPTIFF_GPU_STRICT) runs once more as before: no scratch,
# nothing remembered
g = Gpu20(64, 80, 32)
a27 = g.read(2, kind='w')
res['start 27 reads only'] = {'got': a27, 'ok': a27[0][-1] == (-1, 0, 'cpu') and all(x[0] != 5 for q in a27 for x in q)
                                               and not [k for k in wr._lend_start if k[2] == 64]}
# start 28. a forked child remembers none (what the child runs called here, as Windows has no os.fork)
wr._lend_start[('r', 'torch', 65, 26)] = wr._LendStart()
n28 = len(wr._lend_start)
wr._lend_forked()
res['start 28 a forked child remembers none'] = {'got': [n28, len(wr._lend_start)], 'ok': n28 > 0 and not wr._lend_start}
# start 29. too little left on the device for the CPU route, which the cache holds (6 MiB free, 64 cached): once more with a
# block of what that route needs, and the reads after it with that block at once
g = Gpu20(66, 80, 64)
g.free, g.cache = 60, 64
g.read(1)
g.free = 6
a29 = g.read(3)
res['start 29 the CPU route lent what it needs'] = {
    'got': a29, 'ok': a29 == [[(5, 0, 'error'), (68, 32, 'cpu')], [(4, 32, 'cpu')], [(4, 32, 'cpu')]]}
# (the same where the device fills up between a first read's sized error and its run once more)
g = Gpu20(67, 60, 64)
g.after = {1: 6}
b29 = g.read(3)
res['start 29b the device filled between the two runs'] = {'got': b29, 'ok': b29 == [[FULL, (5, 0, 'error'), (4, 32, 'cpu')], [(4, 32, 'cpu')], [(4, 32, 'cpu')]]}
# start 50. a cache in pieces between live blocks is no room: 75 MiB free, 80 cached whole and 500 in pieces: a read goes
# with lend 5 also when it looks, the allocator asked for nothing and its cache left as it is (its block was asked for and
# refused, the 80 MiB went to the device and nvCOMP started there in small parts). From CuPy's pool, which counts the pieces
# as free, a block is expected only where one is counted as given back to it: with 60 MiB free it is then lent
got50 = {}
for dv, name in ((70, 'torch'), (71, 'cupy')):
    g = Gpu20(dv, 75, 80, name=name, pieces=500)
    a50 = g.read(3)
    time.sleep(1.05)
    got50[name] = [a50 + g.read(3), list(g.asks), g.cache]
g = Gpu20(72, 60, 0, name='cupy', pieces=500)
g.read(2)
g.cache = 155
wr._lend_idle[('cupy', 72, 155 * MiB)] = [1.0]
time.sleep(1.05)
got50['counted'] = g.read(1)
res['start 50 a cache in pieces is no room'] = {
    'got': got50, 'ok': all(got50[m] == [[[FULL, OFF]] + [[OFF]] * 5, [], 80] for m in ('torch', 'cupy')) and got50['counted'] == [[(64, 155, 'gpu')]]}
# start 51. the read that looks is lent what the start's error said a read needs, not what the last ones needed on the CPU:
# after 20 reads that needed 32 MiB, 100 MiB free and 400 cached: one run, its whole block (lent 32, nvCOMP started in
# small parts)
g = Gpu20(73, 80, 32)
g.read(20)
g.free, g.cache = 100, 400
time.sleep(1.05)
a51 = g.read(2)
res['start 51 the read that looks is lent the whole'] = {'got': a51, 'ok': a51 == [[(64, 155, 'gpu')], [(0, 155, 'gpu')]]}
# start 52. looks that do not help come 1, 2, 4, ... seconds apart, at most 60 (the wrapper's clock moved on by the test),
# where the room is found short and where it is found, asked for and refused each time (an allocator that counts its
# pieces as whole: one refused request a look). Memory that comes free on the device meanwhile is found by the next read,
# lend 5's, though the next look is most of a minute away: that ends the entry, and the next shortage starts at 1 s again
class Clock52:
    def __init__(self):
        self.by = 0.0
    def now(self):
        return now52() + self.by
clock52, now52 = Clock52(), wr._now
wr._now = clock52.now
def looks52(g):
    # (the seconds, after the first read, at which one looked: a read each half second)
    at, b0 = [], clock52.by
    g.read(1)
    for i in range(1, 401):
        clock52.by = b0 + i * 0.5 + 0.1
        n, a = g.looks, len(g.asks)
        g.read(1)
        if (g.looks > n) if not g.lie else (len(g.asks) > a):
            at.append(i / 2)
    return at
g = Gpu20(74, 80, 32)
got52 = {'short': looks52(g)}
e52 = [e for k, e in wr._lend_start.items() if k[2] == 74][0]
got52['the next look, s'] = round(e52.look - clock52.now())
g.free = 400
got52['memory free'] = [g.read(1), [k for k in wr._lend_start if k[2] == 74]]
g.started, g.free = False, 80
wr._lend_hints.clear()
g.read(1)
e52 = [e for k, e in wr._lend_start.items() if k[2] == 74][0]
got52['short again'] = [round(e52.look - clock52.now(), 1), e52.wait]
got52['refused'] = looks52(Gpu20(75, 75, 0, pieces=500, lie=True))
wr._now = now52
wr._lend_start.clear(); wr._lend_unlent.clear(); wr._lend_nothing.clear()
res['start 52 looks in vain come ever later'] = {
    'got': got52, 'ok': got52['short'] == got52['refused'] == [1, 3, 7, 15, 31, 63, 123, 183] and got52['the next look, s'] > 30
                        and got52['memory free'] == [[[(5, 0, 'gpu')]], []] and got52['short again'] == [1.0, 2.0]}
# start 53. the entry of a kind that needs less than 64 MiB on the GPU ends too: a 6 MiB read (29 MiB of buffers) that met a
# short start, then memory free: its next read decodes on the GPU and ends it, also one of the kind that needs 18, and the
# kind turns small (its entry stayed for the life of the process, and it was lent blocks)
got53 = {}
for dv, then in ((76, 29), (77, 18)):
    g = Gpu20(dv, 60, 8, need=29, cpu=12)
    a53 = g.read(2, nb=6 * MiB)
    g.free, g.need = 400, then
    got53[then] = [a53, g.read(1, nb=6 * MiB), [k for k in wr._lend_start if k[2] == dv], g.read(1, nb=6 * MiB)]
res['start 53 the entry of a kind of small reads ends'] = {
    'got': got53, 'ok': all(v == [[[FULL, OFF], [OFF]], [[(5, 0, 'gpu')]], [], [[(1, 0, 'gpu')]]] for v in got53.values())}
# start 54. a read decoded on the CPU for want of the start does not end the entry, also where that takes 64 MiB or more: 80
# here (each read after it ran twice)
g = Gpu20(78, 100, 8, need=400, cpu=80)
a54 = g.read(4)
res['start 54 a big read decoded on the CPU ends nothing'] = {'got': a54, 'ok': a54 == [[FULL, OFF]] + [[OFF]] * 3}
# start 55. another thread's read ends the entry while this one's run once more is prepared (forced: a dict whose entry goes
# as soon as it has been looked up): the read goes on (it raised KeyError)
class Ends55(dict):
    armed = False
    def __contains__(self, k):
        r = dict.__contains__(self, k)
        if self.armed and sys._getframe(1).f_code.co_name == '_lent_call':
            dict.pop(self, k, None)
        return r
    def get(self, k, d=None):
        r = dict.get(self, k, d)
        if self.armed and sys._getframe(1).f_code.co_name == '_lent_call':
            dict.pop(self, k, None)
        return r
start55, wr._lend_start = wr._lend_start, Ends55()
g = Gpu20(79, 80, 64)
g.read(1)
g.free = 6
wr._lend_start.armed = True
a55 = g.read(1)
wr._lend_start = start55
res['start 55 an entry ended by another thread'] = {'got': a55, 'ok': a55 == [[(5, 0, 'error'), (68, 32, 'cpu')]]}
# start 56. a call's waits in the line are taken off its limit once: with a limit of 30 s and three waits, 8 s in each of
# the first two (added by the test), they start with 30, 22 and 14 s left (the third had 6)
limits56, _line56 = [], wr._Lend.line_up
def line56(self, want, whole=False, below=None):
    limits56.append(round(30.0 if self.seconds is None else self.seconds))
    _line56(self, want, whole, below)
    if len(limits56) < 3:
        self.lined += 8.0
wr._Lend.line_up = line56
Gpu20(80, 400, 0)
plain56 = 'GPU: Not enough GPU memory for this read (30 MiB more needed, 3 MiB free, for its smallest part): x'
named56 = "GPU: Not enough GPU memory for this read (211 MiB more needed (56 MiB of it for nvCOMP's start on this GPU), 80 MiB free): x"
wr._lent_call(words_then([(plain56, 90 * MiB), (named56, 155 * MiB), (named56, 300 * MiB), (plain56, 32 * MiB), ('', 32 * MiB)]),
              T(80), 'r', 32 * MiB, 0, [1], None, None)
wr._Lend.line_up = _line56
res['start 56 a wait taken off the limit once'] = {'got': limits56, 'ok': limits56 == [30, 22, 14]}
# start 57. a read with lend 5 whose slot is not set up yet, the device full by now and 300 MiB idle in its allocator's cache:
# the setup's error does not ask for the give-back, as the read said that nothing is cached; its run once more says what is
# so, is asked, and works once the cache has gone back to the device (the read failed)
got57 = {}
for dv, name in ((81, 'torch'), (82, 'cupy')):
    g = Gpu20(dv, 80, 32, name=name)
    g.read(1)
    g.free, g.cache, g.setup = 1, 300, True
    got57[name] = g.read(1)[0]
res["start 57 the setup's give-back in the second of lend 5"] = {
    'got': got57, 'ok': all(v[0] == (5, 0, 'error') and v[-1][2] == 'gpu' and len(v) <= 4 for v in got57.values())}
# start 58. with CPPTIFF_GPU_STRICT=1, the library's one request for the give-back spent: a call short of the start's room, 2
# GiB idle in its allocator's cache, gives that back and works in one run more, reads and writes; with nothing cached it
# fails after one run and one with no scratch; so it does while the device is paused for lost work, while its stream is captured, made inside an
# allocator's work, without STRICT, and where the error is that nvCOMP is missing; one that stays short runs once more,
# not twice, and then with no scratch; two first reads made together both work, and one in a second CUDA context of the GPU (asked again by the
# library, though the wrapper has made that give-back)
class Gpu58(Gpu20):
    # (a strict library: its request once a context; missing: no nvCOMP)
    # (whole: the free memory the start and the library's own buffers need; looked: the start's room was found short in the
    # last second, in which a call that lends nothing does not look again)
    ctx, spent, write, missing, meet, whole, looked = 0, (), False, False, None, 211, False
    def lib(self, lend, block):
        lend = lend if lend < 0 else lend & ~64
        what = 'GPU write of "a.tif": Not enough GPU memory for this write (' if self.write else 'Not enough GPU memory for this read ('
        named = 'GPU: ' + what + "211 MiB more needed (56 MiB of it for nvCOMP's start on this GPU), x MiB free): x"
        if self.missing:
            return 'error', 155, False, 'GPU: "a.tif": its zstd or deflate strips would be decoded on the host, since nvCOMP is not available (x) (CPPTIFF_GPU_STRICT)'
        if self.started or self.free >= (56 if block >= 155 else self.whole) and not (lend == -1 and self.looked):
            self.started = True
            return 'gpu', 155, False, ''
        self.looked = self.looked or lend >= 0
        if lend == 0 and self.free >= 56:
            return 'error', 155, False, named
        if lend in (0, 1) and self.ctx not in self.spent:
            self.spent = self.spent + (self.ctx,)
            return 'error', 155, False, named + WORDS
        if self.write:
            return 'error', 155, False, named + '; CPPTIFF_GPU_STRICT is set: x'
        return 'error', 155, False, ('GPU: "a.tif": its zstd or deflate strips would be decoded on the host, since GPU memory is too short for '
                                     "nvCOMP's start on this GPU (x MiB free) (CPPTIFF_GPU_STRICT)")
    def call(self, lend, ptr, nbytes, book):
        if self.meet is not None and len(self.runs) < 2:
            self.meet.wait(10)
        Gpu20.call(self, lend, ptr, nbytes, book)
dev58 = [120]
def gpu58(name='torch', cache=2048, **k):
    dev58[0] += 1
    g = Gpu58(dev58[0], 30, cache, name=name)
    g.spent = (0,)
    for a, v in k.items():
        setattr(g, a, v)
    return g
def ways58(rs):
    return [[x[::2] if isinstance(x, tuple) else 'raised' for x in r] for r in rs]
os.environ['CPPTIFF_GPU_STRICT'] = '1'
r58 = {}
for name in ('torch', 'cupy'):
    g = gpu58(name)
    r58[f'{name} read'] = ways58(g.read(1)) + [g.started]
    g = gpu58(name, write=True)
    r58[f'{name} write'] = [ways58(g.read(1, kind='w'))[0][-1], g.started]
    g = gpu58(name, cache=0)
    r58[f'{name} nothing cached'] = ways58(g.read(1)) + [len(g.asks)]
    g = gpu58(name, cache=100)
    r58[f'{name} stays short'] = ways58(g.read(1))
    g = gpu58(name, missing=True)
    r58[f'{name} no nvCOMP'] = ways58(g.read(1)) + [g.cache]
    g = gpu58(name)
    qv[g.dev] = 1
    wr._lend_lose(g.dev)
    r58[f'{name} paused'] = ways58(g.read(1)) + [g.cache]
    qv[g.dev] = 0
    [wr._lend_lost.pop(e, None) for e in wr._lend_lost_on(g.dev)]
    g = gpu58(name)
    captured58, wr._lend_stream_captured = wr._lend_stream_captured, lambda h, device: True
    r58[f'{name} captured'] = ways58(g.read(1)) + [g.cache]
    wr._lend_stream_captured = captured58
    g = gpu58(name)
    r58[f'{name} nested'] = ways58(wr._lend_noted(g.read)(1)) + [g.cache]
    os.environ.pop('CPPTIFF_GPU_STRICT')
    g = gpu58(name)
    r58[f'{name} not strict'] = ways58(g.read(1)) + [g.cache]
    os.environ['CPPTIFF_GPU_STRICT'] = '1'
    g = gpu58(name, spent=(), meet=threading.Barrier(2))
    both58 = []
    th58 = [threading.Thread(target=lambda: both58.append(g.read(1)[0][-1][-1])) for _ in range(2)]
    [t.start() for t in th58]
    [t.join(30) for t in th58]
    r58[f'{name} two at once'] = both58
    g = gpu58(name, spent=())
    first58 = g.read(1)[0][-1][-1]
    g.started, g.ctx, g.free, g.cache = False, 1, 30, 2048
    # (another kind: a first call, lent nothing; and one of the first's, lent its block)
    r58[f'{name} a second context'] = [first58, g.read(1, nb=8 * MiB)[0][-1][-1]]
    g.started, g.ctx, g.free, g.cache = False, 2, 30, 2048
    r58[f'{name} a second context'].append(g.read(1)[0][-1][-1])
    # (all that its allocator can give back is the block that the call holds)
    g.started, g.ctx, g.free, g.cache, g.whole = False, 0, 30, 155, 185
    r58[f'{name} its own block'] = ways58(g.read(1)) + [g.runs[-2][1]]
os.environ.pop('CPPTIFF_GPU_STRICT')
want58 = {'read': [[(0, 'error'), (0, 'gpu')], True], 'write': [(0, 'gpu'), True], 'nothing cached': [[(0, 'error'), (-1, 'error'), 'raised'], 0],
          'stays short': [[(0, 'error'), (0, 'error'), (-1, 'error'), 'raised']], 'no nvCOMP': [[(0, 'error'), 'raised'], 2048], 'paused': [[(0, 'error'), (-1, 'error'), 'raised'], 2048],
          'captured': [[(0, 'error'), (-1, 'error'), 'raised'], 2048], 'nested': [[(-1, 'error'), 'raised'], 2048], 'not strict': [[(0, 'error'), 'raised'], 2048],
          'two at once': ['gpu', 'gpu'], 'a second context': ['gpu'] * 3, 'its own block': [[(64, 'error'), (0, 'gpu')], 155]}
bad58 = {k: v for k, v in r58.items() if v != want58[k.split(' ', 1)[1]]}
res["start 58 STRICT's own give-back once the library's request is spent"] = {'got': bad58 or 'as wanted', 'ok': not bad58 and len(r58) == 24}
# start 59. conditions of the start's rules: an allocator that cannot say its room is asked, not gone by; with
# CPPTIFF_GPU_STRICT=1 no give-back after an error that says the call's work may still run; a call's waits are taken off its
# limit before each of STRICT's give-backs too (30 s, 8 s waited in each: 30, 22, 14); and STRICT's run once more is made
# only where its own give-back was, not for one made earlier in the call (a loss on another GPU meanwhile: none is made); the third run is the one with no scratch
r59 = {}
_rooms59 = wr._lend_rooms
wr._lend_rooms = lambda chain, device: {m: None for m in chain}
r59['room not known'] = wr._lend_start_fits('torch', 160, MiB, 56 * MiB)
wr._lend_rooms = _rooms59
os.environ['CPPTIFF_GPU_STRICT'] = '1'
STRICT59 = ('GPU: "a.tif": its zstd or deflate strips would be decoded on the host, since GPU memory is too short for '
            "nvCOMP's start on this GPU (x MiB free) (CPPTIFF_GPU_STRICT)")
for name, dv in (('torch', 161), ('cupy', 162)):
    g = Gpu20(dv, 30, 2048, name=name)
    c = words_then([(STRICT59 + '; its work may still write into out', 155 * MiB), ('', 155 * MiB)])
    qv[dv] = 1
    try:
        wr._lent_call(c, (T if name == 'torch' else C)(dv), 'r', 32 * MiB, 0, [1], None, None)
    except RuntimeError:
        pass
    qv[dv] = 0
    wr._lend_check(None, dv)
    r59[f'{name} work may run'] = [len(c.n['seen']), g.cache]
    g = Gpu20(dv + 2, 80, 2048, name=name)
    limits56.clear()
    wr._Lend.line_up = line56
    try:
        c = words_then([(plain56, 90 * MiB), (named56, 155 * MiB), (named56, 155 * MiB), ('', 155 * MiB)])
        def filled59(*a):
            # (the caller's allocator caches memory again before the third run)
            if len(c.n['seen']) == 2:
                g.cache = 2048
            c(*a)
        wr._lent_call(filled59, (T if name == 'torch' else C)(dv + 2), 'r', 32 * MiB, 0, [1], None, None)
    except RuntimeError as e:
        limits56.append(str(e)[:60])
    wr._Lend.line_up = _line56
    r59[f'{name} limits'] = list(limits56)
    g = Gpu20(dv + 4, 30, 2048, name=name)
    n59 = []
    def again59(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        n59.append(lend)
        if len(n59) == 2:
            # (the caller's allocator caches memory again, and a call on another GPU loses its work)
            g.cache = 2048
            wr._lend_lose(199)
        # (more than the GPU has: refused, so that the call takes no block after its give-back, which stays noted)
        outcome[1] = 4000 * MiB if len(n59) == 1 else 155 * MiB
        outcome[0] = STRICT59 + WORDS if len(n59) == 1 else STRICT59
        calls.pop(id(outcome), None)
        raise RuntimeError(outcome[0])
    wr._lend_gave_back.clear()
    try:
        wr._lent_call(again59, (T if name == 'torch' else C)(dv + 4), 'r', 32 * MiB, 0, [1], None, None)
    except RuntimeError:
        pass
    r59[f'{name} gave before'] = [len(n59), g.cache >= 2048]
    [wr._lend_lost.pop(e, None) for e in wr._lend_lost_on(199)]
os.environ.pop('CPPTIFF_GPU_STRICT')
want59 = {'room not known': True, 'work may run': [1, 2048], 'limits': [30, 22, 14], 'gave before': [3, True]}
bad59 = {k: v for k, v in r59.items() if v != want59[k if k in want59 else k.split(' ', 1)[1]]}
res["start 59 the start's rules where the room is not known, work may run, a call has waited or given back"] = {
    'got': bad59 or 'as wanted', 'ok': not bad59 and len(r59) == 7}
wr._lend_alloc, wr._lend_free, wr._lend_rooms, wr._lend_cached, wr._lend_cached_known, wr._lend_total, wr._lend_cupy_back = saved20
if strict20 is not None:
    os.environ['CPPTIFF_GPU_STRICT'] = strict20
wr._lend_start.clear(); wr._lend_unlent.clear(); wr._lend_nothing.clear()
reset(10 * NEED)
wr._lend_cached_known = _known0
wr._lend_nothing.clear()
wr._lend_lenders.pop(23, None)
# start 40 to 43. A read or a write made inside another call's work with an allocator, on its thread, while another
# thread's lent call is under way: the caller's own code run there (an out-of-memory observer of PyTorch's, a memory hook
# of CuPy's, a finalizer). The stand-in allocator holds a lock of its own through each request and each block given back,
# as PyTorch's does, and one that its thread can take again: so the other call cannot give its block back while the outer
# call is inside, and a nested call that waited in the line for that call to end waited out its whole limit
# (CPPTIFF_GPU_TIMEOUT=3 here), and the outer call with it. Without the other thread's call such a nested call returns at
# once whatever it does. The nested call would fail "Not enough GPU memory" at its first run if it lent: it lends nothing,
# runs once and at once, and asks no allocator, and all three calls end at once. Each outer call on a thread of its own
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
def call40(seen, hold=0.0, first=None, short=False, then=None):
    # (first: the error of its first run; short: any run that lends fails for want of memory; then: called as it runs)
    def call(lend, ptr, nbytes, book):
        outcome, keep, kept, calls = book
        outcome[0] = False
        seen.append((lend, ptr != 0, nbytes >> 20))
        if then is not None:
            then()
        time.sleep(hold)
        outcome[1] = NEED
        text = first if len(seen) == 1 else None
        if short and lend != -1 and len(seen) == 1:
            text = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x'
        outcome[0] = text or True
        calls.pop(id(outcome), None)
        if text:
            raise RuntimeError(text)
    return call
_alloc40, _free40, _back40, _total40 = wr._lend_alloc, wr._lend_free, wr._lend_cupy_back, wr._lend_total
wr._lend_total = lambda m, device: 1 << 40
lock40 = threading.RLock()
armed40 = {'at': None}
def inside40(at):
    # (the caller's code, run at the point armed: the nested call)
    if armed40['at'] == at and threading.current_thread() is armed40['thread']:
        armed40['at'] = None
        armed40['nest']()
def alloc40(m, n, device, stream, grant=None):
    with lock40:
        inside40('the give-back' if n >= 1 << 39 else 'the request')
        return _alloc40(m, n, device, stream)
def free40(m, held):
    with lock40:
        inside40('the free')
        _free40(m, held)
def back40(device):
    with lock40:
        inside40('the give-back')
    return True
wr._lend_alloc, wr._lend_free, wr._lend_cupy_back = alloc40, free40, back40
dev40 = [90]
def case40(m, outer, nested, at):
    # (the outer call, its nested call made at the point at, and another thread's lent call under way meanwhile: with its
    # block, from before the outer call; or, for the give-back, which is made only with no other call under way, come
    # while the outer call is making it)
    dev40[0] += 1
    dev, M = dev40[0], T if m == 'torch' else C
    reset(10 * NEED, 10 * NEED)
    for kind in 'rw':
        for _ in range(2):
            wr._lent_call(call40([]), M(dev), kind, 64 * MiB, 0, [1], None, None)
    reset(10 * NEED, 10 * NEED)
    asks.clear()
    got = {'nested': []}
    running = threading.Event()
    def other():
        got['other'] = []
        wr._lent_call(call40(got['other'], 0.3, then=running.set), M(dev), 'r', 64 * MiB, 0, [1], None, None)
    tb = threading.Thread(target=other, daemon=True)
    def nest():
        if at == 'the give-back':
            tb.start()
            time.sleep(0.15)
        a0, me = len(asks), threading.get_ident()
        t1 = time.monotonic()
        try:
            wr._lent_call(call40(got['nested'], short=True), M(dev), nested, 64 * MiB, 0, [1], None, None)
        except Exception as e:
            got['error'] = str(e)[:200]
        got['s'] = round(time.monotonic() - t1, 2)
        # (the lock held by this thread: every request since is its own)
        got['asks inside'] = asks[a0:]
    seen = []
    def run_outer():
        words = ('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x; nvCOMP\'s zstd decompressor has not '
                 'started on this GPU: ' + wr._GIVE_BACK) if at == 'the give-back' else None
        wr._lent_call(call40(seen, first=words), M(dev), outer, 64 * MiB, 0, [1], None, None)
    if at != 'the give-back':
        tb.start()
        running.wait(5)
    th = threading.Thread(target=run_outer, daemon=True)
    armed40.update(at=at, thread=th, nest=nest)
    t0 = time.monotonic()
    th.start()
    th.join(15); tb.join(15)
    armed40['at'] = None
    got.update({'all s': round(time.monotonic() - t0, 2), 'returned': not th.is_alive() and not tb.is_alive(), 'outer': seen,
                'noted after': len(wr._lend_inside)})
    got['ok'] = (got['returned'] and got['nested'] == [(-1, False, 0)] and 'error' not in got and got.get('s', 9) < 1.0
                 and got.get('asks inside') == [] and got['all s'] < 2.0 and got['noted after'] == 0 and used[m] == 0)
    return got
def cases40(outers, nested, at):
    g = {f'{m} {o}': case40(m, o, nested, at) for m in ('torch', 'cupy') for o in outers}
    bad = {k: v for k, v in g.items() if not v['ok']}
    return {'got': bad or {k: [v['s'], v['all s']] for k, v in g.items()}, 'ok': not bad}
res["start 40 a read nested in a write's or a read's request"] = cases40('wr', 'r', 'the request')
res["start 41 a write nested in a write's or a read's request"] = cases40('wr', 'w', 'the request')
res['start 42 a read or write nested in a block given back'] = {k: v for k, v in zip(('got', 'ok'), (lambda a, b: ([a['got'], b['got']], a['ok'] and b['ok']))(
    cases40('wr', 'r', 'the free'), cases40('wr', 'w', 'the free')))}
res['start 43 a read or write nested in a cache given back'] = {k: v for k, v in zip(('got', 'ok'), (lambda a, b: ([a['got'], b['got']], a['ok'] and b['ok']))(
    cases40('wr', 'r', 'the give-back'), cases40('wr', 'w', 'the give-back')))}
wr._lend_alloc, wr._lend_free, wr._lend_cupy_back, wr._lend_total = _alloc40, _free40, _back40, _total40
os.environ.pop('CPPTIFF_GPU_TIMEOUT')
# start 44. The inline path (_read_gpu, _write_gpu): a call of a kind known to be small, made where the wrapper has CuPy
# or PyTorch make an array or a copy (_gpu_library_call with the capture mode relaxed), lends nothing (lend -1 where it is
# 1 elsewhere), and one made by a call whose work holds nothing of an allocator's (not relaxed) goes on as before; so do
# kept blocks that go back after lost work (_lend_release)
s44 = []
_rb44, _wb44 = wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu
wr.pybind11_read_tiff_gpu = wr.pybind11_write_tiff_gpu = stand_in(s44)
wr._lend_lenders[0] = ('torch', 'cupy')
for kind in 'rw':
    key44 = (kind, 'torch', 0, bits) + (('none', 'C', False) if kind == 'w' else ())
    wr._lend_hints[key44] = [1, 2 * MiB, 0]
def both44():
    wr._read_gpu([(lname, [], CaiR())], 'C', 1, None)
    wr._write_gpu(os.path.join(ldir, 'w.tif'), CaiR(), 'none', 0, None, 1, 'C', None)
    got = [x if x == -1 else x & 3 for x, _ in s44]
    s44.clear()
    return got
both44()
g44 = {'alone': both44(), 'relaxed': wr._gpu_library_call('x', both44, relaxed=True), 'not relaxed': wr._gpu_library_call('x', both44)}
class Kept44:
    pass
k44 = Kept44()
wr._kept_after_lost_work.append(k44)
wr._lend_kept.append((0, 99, 'torch', k44))
wr._lend_free = lambda m, held: g44.setdefault('release', both44())
wr._lend_release(99, 1 << 60)
wr._lend_free = _free40
wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = _rb44, _wb44
res['start 44 small calls nested in the wrapper\'s own arrays, copies and releases'] = {
    'got': g44, 'ok': g44 == {'alone': [1, 1], 'relaxed': [-1, -1], 'not relaxed': [1, 1], 'release': [-1, -1]}}
# start 46. An exception as an allocator is asked for a block: a signal handler's own (an alarm's TimeoutError, a class of the
# program's own, one derived from AssertionError, ValueError or RuntimeError too) reaches the caller, and no block is lost; an
# allocator's (its out-of-memory errors, any MemoryError, a class of its own, a built-in error or warning of a function or name
# changed in a later PyTorch) is a refusal: the call goes on without a block. (Its key set directly: _Lend.take_now, then a whole call)
def class46(name, base, module='__main__'):
    c = type(name, (base,), {})
    c.__module__ = module
    return c
theirs46 = [TimeoutError, class46('TimeoutException', Exception), class46('TimedOut', AssertionError), class46('Other', ValueError),
            class46('Timeout', RuntimeError), OSError, Exception]
own46 = [class46('OutOfMemoryError', RuntimeError, 'torch'), class46('OutOfMemoryError', MemoryError, 'cupy.cuda.memory'),
         class46('CudaError', Exception, 'torch.cuda'), RuntimeError, MemoryError, AttributeError, TypeError, ValueError,
         ImportError, ModuleNotFoundError, AssertionError, KeyError, FutureWarning, SystemError, class46('Full', MemoryError),
         class46('OutOfMemoryError', Exception, 'other')]
got46, _alloc46 = {}, wr._lend_alloc
reset(10 * NEED)
lent('46 warm', T(), kind='r'); lent('46 warm', T(), kind='r')
for c in theirs46 + own46:
    def alloc46(*a, **k):
        raise c('a stand-in')
    wr._lend_alloc = alloc46
    ld = wr._Lend(T(), 'r', 64 * MiB, 0)
    try:
        x = ld.take_now(NEED)
    except Exception as e:
        x = type(e) is c
        x = 'raised' if x else repr(e)
    y = lent('46', T(), kind='r') if c in theirs46 else None
    wr._lend_alloc = _alloc46
    wr._lend_refused.clear(); wr._lend_short.clear()
    log.clear()
    z = lent('46 after', T(), kind='r')
    got46[f'{c.__module__}.{c.__name__}'] = [x, y and [y[0], y[1].split(':')[0]], z, starts('46 after'), used['torch'], len(wr._lend_turn(0).flying)]
res["start 46 an exception as an allocator is asked"] = {'got': got46, 'ok': all(
    got46[f'{c.__module__}.{c.__name__}'] == ['raised' if c in theirs46 else False, [0, c.__name__] if c in theirs46 else None, (1, ''),
                                              [('46 after', 100)], 0, 0] for c in theirs46 + own46)}
# start 50. A TimeoutError (and a KeyboardInterrupt) as an allocator is asked for a block it is counted to hold, on a GPU with no
# other room: all is as before the call, and the next call borrows that block
got50, _alloc50, rooms50, cached50 = {}, wr._lend_alloc, wr._lend_rooms, wr._lend_cached
room50 = [0]
wr._lend_rooms = lambda chain, device: {m: room50[0] for m in chain}
wr._lend_cached = lambda m, device: NEED
def state50(m):
    t, a, lk = wr._lend_turn(50), wr._lend_asker((m, 50)), wr._lend_cupy_lock(50)
    free = []
    th = threading.Thread(target=lambda: free.append(lk.acquire(timeout=0.5) and lk.release() is None))
    th.start(); th.join(5)
    return [len(wr._lend_idle.get((m, 50, NEED), ())), len(t.queue), len(t.flying), len(a.queue), free, len(wr._lend_cupy_asking.get(50, ())),
            len(wr._lend_cupy_requested.get(50, ())), (m, 50) in wr._lend_short, bool(wr._lend_refused.get((m, 50))), used[m]]
for m in ('torch', 'cupy'):
    for kind in 'rw':
        for c in (TimeoutError, KeyboardInterrupt):
            reset(NEED, NEED)
            room50[0] = 10 * NEED
            mem = (T if m == 'torch' else C)(50)
            for _ in range(3):
                lent('50 warm', mem, kind=kind, hold=0.0)
            room50[0] = NEED   # (all of it the block the allocator caches)
            before = state50(m)
            def alloc50(*a, **k):
                raise c('a stand-in')
            wr._lend_alloc = alloc50
            try:
                x = lent('50', mem, kind=kind)[1].split(':')[0]
            except KeyboardInterrupt:
                x = 'KeyboardInterrupt'
            wr._lend_alloc = _alloc50
            after = state50(m)
            log.clear()
            lent('50 after', mem, kind=kind, hold=0.0)
            got50[f'{m} {kind} {c.__name__}'] = [x == c.__name__, before, after, starts('50 after')]
wr._lend_rooms, wr._lend_cached = rooms50, cached50
res['start 50 a request that an exception of a signal handler ends'] = {'got': got50, 'ok': all(
    x and b == a and b[0] == 1 and s == [('50 after', 100)] for x, b, a, s in got50.values())}
# start 47. An entry left in the line by an interrupt (its call gone): the next write takes its block all the same
class Gone47:
    done, expires, owner = True, None, None
reset(10 * NEED)
lent('47 warm', T(), kind='w'); lent('47 warm', T(), kind='w')
log.clear()
wr._lend_turn(0).queue.append(Gone47())
lent('47', T(), kind='w')
res['start 47 a write beside an entry left in the line'] = {'got': [starts('47'), len(wr._lend_turn(0).queue)],
                                                           'ok': starts('47') == [('47', 100)] and not wr._lend_turn(0).queue}
wr._lend_turn(0).queue.clear()
# start 48. CuPy's asking lock held for good by another thread: the first request waits its 2 s and goes on, the next has a
# new lock and does not wait; the lock stays its holder's
reset(0, 10 * NEED)
lock48, let48, got48 = wr._lend_cupy_lock(48), threading.Event(), []
def hold48():
    lock48.acquire()
    got48.append('held')
    let48.wait(30)
    try:
        lock48.release()
        got48.append('its own')
    except RuntimeError:
        got48.append('let go by another')
th48 = threading.Thread(target=hold48, daemon=True)
th48.start()
while not got48:
    time.sleep(0.01)
took48 = []
for _ in range(2):
    ld = wr._Lend(C(48), 'r', 64 * MiB, 0)
    ld.frm = 'cupy'
    t0 = time.monotonic()
    ld.take(NEED, False, True)
    took48.append(round(time.monotonic() - t0, 2))
    ld.give()
free48 = []
th = threading.Thread(target=lambda: free48.append(wr._lend_cupy_lock(48).acquire(timeout=0.5)))
th.start(); th.join(5)
let48.set(); th48.join(5)
res["start 48 CuPy's asking lock held for good"] = {'got': [took48, got48, free48, len(wr._lend_cupy_asking.get(48, ()))],
    'ok': took48[0] >= 1.9 and took48[1] < 1 and got48 == ['held', 'its own'] and free48 == [True] and not wr._lend_cupy_asking.get(48)}
# start 49. A lent call does not go through all that was ever kept as it gives its block back
class List49(list):
    looks = 0
    def __getitem__(self, i):
        List49.looks += 1
        return list.__getitem__(self, i)
kept49, wr._kept_after_lost_work = wr._kept_after_lost_work, List49([None] * 5000)
reset(10 * NEED)
r49 = [lent('49', T(), kind='r') for _ in range(2)]
n49, looks49 = len(wr._kept_after_lost_work), List49.looks
wr._kept_after_lost_work = kept49
res['start 49 a lent call beside many slots of kept memory'] = {'got': [r49, n49, looks49, starts('49')],
    'ok': r49 == [(1, '')] * 2 and n49 == 5000 and looks49 < 50 and starts('49') == [('49', 100)] * 2}
# start 45. An interrupt as a thread is noted leaves it not noted (a set whose add raises KeyboardInterrupt once it has
# added): noted for good, every later call of that thread would lend nothing
class Set45(set):
    def add(self, x):
        set.add(self, x)
        raise KeyboardInterrupt
inside45, wr._lend_inside = wr._lend_inside, Set45()
try:
    wr._lend_noted(lambda: None)()
    r45 = 'nothing'
except KeyboardInterrupt:
    r45 = 'KeyboardInterrupt'
n45 = len(wr._lend_inside)
wr._lend_inside = inside45
res['start 45 an interrupt as a thread is noted'] = {'got': [r45, n45, len(inside45)], 'ok': r45 == 'KeyboardInterrupt' and n45 == 0 and not inside45}
reset(10 * NEED)
# start 8. PyTorch's "nothing cached" is what empty_cache() could give back: reserved less active less the free parts of
# split segments (inactive_split), from memory_stats_as_nested_dict (a stand-in torch module): 300 MiB reserved, 120
# allocated and active, 180 in split segments' free parts: 0, and lend's bit 4 set; with 100 of them in split segments:
# 80 MiB, no bit (reserved less allocated, 180 both times, never set it)
import types as _t8
st8 = {'inactive': 180 * MiB}
def nested8(device=None):
    a = {'current': 120 * MiB}
    return {'reserved_bytes': {'all': {'current': 300 * MiB}}, 'allocated_bytes': {'all': a}, 'active_bytes': {'all': a},
            'inactive_split_bytes': {'all': {'current': st8['inactive']}}}
ft8 = _t8.ModuleType('torch')
ft8.cuda = _t8.SimpleNamespace(memory_stats_as_nested_dict=nested8)
had8 = sys.modules.get('torch')
sys.modules['torch'] = ft8
try:
    wr._lend_nothing.clear()
    m8a, b8a = wr._lend_cached_known('torch', 36), wr._lend_nothing_cached(36, ('torch',))
    st8['inactive'] = 100 * MiB
    wr._lend_nothing.clear()
    m8b, b8b = wr._lend_cached_known('torch', 36), wr._lend_nothing_cached(36, ('torch',))
finally:
    if had8 is None:
        sys.modules.pop('torch', None)
    else:
        sys.modules['torch'] = had8
    wr._lend_nothing.clear()
res['start 8 PyTorch caches what empty_cache could free'] = {
    'got': {'split covers it': [m8a, b8a], '80 MiB releasable': [m8b >> 20 if m8b else m8b, b8b]},
    'ok': m8a == 0 and b8a == 4 and m8b == 80 * MiB and b8b == 0}
# 6a. PyTorch's cache asked once, unflattened: with a stand-in torch module whose memory_stats, memory_reserved and
# memory_allocated count their calls, _lend_cached and the wrapper's own _lend_rooms call none of them and give what
# memory_reserved - memory_allocated gives (and that plus the device's free memory)
import types
cnt = {'memory_stats': 0, 'memory_reserved': 0, 'memory_allocated': 0, 'memory_stats_as_nested_dict': 0}
def nested(device=None):
    cnt['memory_stats_as_nested_dict'] += 1
    return {'reserved_bytes': {'all': {'current': 300 * MiB}}, 'allocated_bytes': {'all': {'current': 120 * MiB}}}
def flat(device=None):
    cnt['memory_stats'] += 1
    return {'reserved_bytes.all.current': 300 * MiB, 'allocated_bytes.all.current': 120 * MiB}
def reserved(device=None):
    cnt['memory_reserved'] += 1
    return 300 * MiB
def allocated(device=None):
    cnt['memory_allocated'] += 1
    return 120 * MiB
ft = types.ModuleType('torch')
ft.cuda = types.SimpleNamespace(current_device=lambda: 0, _exchange_device=lambda d: 0, _maybe_exchange_device=lambda d: 0,
                                memory_stats_as_nested_dict=nested, memory_stats=flat, memory_reserved=reserved,
                                memory_allocated=allocated, mem_get_info=lambda device=None: (50 * MiB, 1000 * MiB))
had = sys.modules.get('torch')
sys.modules['torch'] = ft
try:
    c6 = _lend_cached0('torch', 0)
    r6 = _lend_rooms0(('torch',), 0).get('torch')
finally:
    if had is None:
        sys.modules.pop('torch', None)
    else:
        sys.modules['torch'] = had
res['6a the cache asked once'] = {'cached': c6 >> 20, 'room': (r6 >> 20) if r6 is not None else None, 'calls': cnt,
                                  'ok': c6 == 180 * MiB and r6 == 230 * MiB and cnt['memory_stats'] == 0
                                        and cnt['memory_reserved'] == 0 and cnt['memory_allocated'] == 0}
print(json.dumps(res))
"""
    # (CPPTIFF_GPU_STRICT too, also where the suite runs with it: the cases that need it, start 12 and 15, set it themselves)
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_STRICT', 'CPPTIFF_TEST_COARSE_CLOCK')}
    # (the second time by a clock in steps of 15.6 ms: a call that no allocator lent to is one of two runs or more, not one that took more than 0 s)
    coarse = ('start 21 ', 'start 22 ', 'start 29 ', 'start 50 a cache', 'start 51 ', 'start 55 ')
    for how, only in ((None, ('',)), ('1', coarse)):
        child, e2 = None, dict(env, CPPTIFF_TEST_COARSE_CLOCK=how) if how else env
        words = 'lend line, a coarse clock,' if how else 'lend line'
        try:
            # (the child's code from a file, run as -c runs it: as a -c argument it is longer than a Windows command line,
            # 32,767 characters)
            with tempfile.TemporaryDirectory() as tmp:
                script = os.path.join(tmp, 'lend_line.py')
                with open(script, 'w', encoding='utf-8') as f:
                    f.write(code)
                child = run_child([sys.executable, '-c', "import sys; p = sys.argv.pop(1); "
                                   "exec(compile(open(p, encoding='utf-8').read(), p, 'exec'))", script],
                                  env=e2, capture_output=True, text=True, timeout=900)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{words}: the child failed ({type(e).__name__}): {(child.stderr[-1500:] if child is not None else '')}")
            print(f"{words}: the child failed")
            return
        r = {name: v for name, v in r.items() if name.startswith(only)}
        check(not how or len(r) == len(coarse), f"{words}: {len(r)} cases, not {len(coarse)}")
        for name, v in r.items():
            print(f"{words} {name}: {'OK' if v['ok'] else 'FAIL'} {json.dumps({k: x for k, x in v.items() if k != 'ok'})[:600]}")
            check(v['ok'], f"{words} {name}: {json.dumps({k: x for k, x in v.items() if k != 'ok'})[:600]}")


def test_lend_default():
    """Which values of CPPTIFF_GPU_LEND lend, and what the error of a call short of GPU memory then says, with stand-ins
    for the binding, PyTorch and CuPy (no GPU needed), a child process for each value: 0, "false", "off", "01" and "1 " lend
    nothing (the binding called with no scratch, lend -1, and neither allocator asked anything), for reads and writes of
    PyTorch's and CuPy's memory and of others'; so do unset and empty, call for call, but for reads into PyTorch's and CuPy's
    memory: they give the library a lender to ask where they are short (what such a read then borrows: test_idle), but not where its switch
    is at never (CPPTIFF_GPU_TEST_FAIL=borrow:0); 1 takes such a call to the lending path; the value is read
    once a process.
    With lending off, "Not enough GPU memory" for the call's own buffers ends with the fixed hint at CPPTIFF_GPU_LEND=1 where
    PyTorch or CuPy is loaded, for any memory. It stays as the library made it for nvCOMP's start, a setup, pinned memory and
    another error (a write's file name that holds the words included), while timed-out work may still run, and with neither
    loaded. The hint asks nobody: the stand-ins' figures, allocators, contexts and streams are noted when asked and the
    first answer takes 5 s (as PyTorch's can behind another thread's empty_cache()), nothing is imported, and each error comes within 2 s. A
    GpuError in every case."""
    import json
    import subprocess
    code = r"""
import json, os, sys, tempfile, time, types
from cpptiff import cpptiffwrappers as wr
import cpptiff
import numpy as np
asked, slow = [], [5]
def asks(what):
    # (whatever of PyTorch or CuPy is asked: noted, the first time slow too, as behind another thread's empty_cache())
    def ask(*a, **k):
        asked.append(what)
        time.sleep(slow.pop() if slow else 0)
        return 1 << 30
    return ask
class Dev:
    def __init__(self, i):
        self.index = self.id = i
    def __enter__(self):
        return self
    def __exit__(self, *a):
        pass
class Library(types.ModuleType):
    # (any attribute looked up is one that is slow to answer, but PyTorch's own word on whether backward() runs, asked before each read that may borrow)
    def __init__(self, name):
        super().__init__(name)
        self.__version__ = {'torch': '2.9.0', 'cupy': '14.3.0'}[name]      # (one that lends: gpu_idle.py has the others)
        if name == 'torch':
            self._C = types.SimpleNamespace(_current_autograd_node=lambda: None)
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        asks(f'{self.__name__}.{name}')()
class Importer:
    # (an import of either is noted, and fails)
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('torch', 'cupy'):
            asked.append('import ' + name)
sys.meta_path.insert(0, Importer())
sys.modules['torch'], sys.modules['cupy'] = Library('torch'), Library('cupy')
class Interface:
    def __init__(self, device=1):
        self.device = Dev(device)
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (8, 8, 8), 'typestr': '<u2', 'version': 3, 'strides': None}
class Tensor(Interface):
    __module__ = 'torch'
class Array(Interface):
    __module__ = 'cupy'
    dtype = np.dtype('<u2')
class Other(Interface):
    __module__ = 'elsewhere'
wr._find_nvcomp = lambda: None
wr._check_current_stream = wr._check_library_stream = lambda *a, **k: None
wr._default_read_stream = lambda *a, **k: 0
wr._stream_of = lambda *a, **k: 0
wr._lend_device_of = lambda mem: mem.device.id
calls, fail = [], [None]
def binding(k):
    def b(*a):
        outcome, keep, kept, held = a[k]
        calls.append((a[k + 1], [len(a) - k - 2, *a[k + 2:k + 4], callable(a[k + 4][0])] if len(a) > k + 2 else False))
        held.pop(id(outcome), None)
        outcome[0] = True
        if fail[0]:
            outcome[0] = fail[0]
            raise RuntimeError(fail[0])
    return b
wr.pybind11_read_tiff_gpu, wr.pybind11_write_tiff_gpu = binding(4), binding(12)
class Lends(Exception):
    pass
def lends(*a, **k):
    raise Lends
wr._lent_slow_read = wr._lent_call = lends
d = tempfile.mkdtemp()
name = os.path.join(d, 'a.tif')
open(name, 'wb').close()
def one(mem, write, text=None, name_w='w.tif'):
    del asked[:], calls[:]
    fail[0] = text
    try:
        if write:
            wr._write_gpu(name_w, mem, 'none', 0, None, 1, 'C', None)
        else:
            wr._read_gpu([(name, [], mem)], 'C', 1, None)
        return 'worked'
    except Lends:
        return 'lends'
    except cpptiff.GpuError as e:
        return str(e)
    except Exception as e:
        return f'{type(e).__name__}: {e}'
res = {'route': {}, 'said': []}
for i in range(2):
    for cls in (Tensor, Array, Other):
        for write in (False, True):
            got = one(cls(), write)
            res['route'][f"{cls.__name__} {'write' if write else 'read'}{' again' if i else ''}"] = [got, list(calls), list(asked)]
    # (read once a process: another value changes nothing after the first call)
    os.environ['CPPTIFF_GPU_LEND'] = '0' if os.environ.get('CPPTIFF_GPU_LEND') == '1' else '1'
if wr._lend_off:
    words = 'Not enough GPU memory for this read (57 MiB more needed, 1 MiB free, for its smallest part): cpp-tiff freed its own'
    hint = ("; if PyTorch or CuPy holds memory idle on this GPU, CPPTIFF_GPU_LEND=1, set before the process's first GPU read or write, "
            'lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves '
            'some free: see README.md')
    def case(what, mem, said, text=words, names=('a b.tif',), paused=False):
        for given in (None,) + names:
            name_w = given if given is None else os.fsdecode(given)
            t = 'GPU: ' + text if name_w is None else f'GPU: GPU write of "{name_w}": ' + text.replace('this read', 'this write')
            # (a read that may borrow: a lender, and no block. paused: the work of the case before may still run, and lending is paused)
            lent = [4, 0, 0, True] if wr._idle_on and name_w is None and not paused and not isinstance(mem, Other) else False
            t0 = time.monotonic()
            got = one(mem, given is not None, t, given)
            took = time.monotonic() - t0
            ok = got == (t + hint if said else t) and asked == [] and calls == [(-1, lent)] and took < 2
            res['said'].append([f"{what}, {'read' if name_w is None else 'write of ' + repr(given)}", ok, got, list(asked), round(took, 1)])
    # (names that hold the words looked for, or end what stands before them, and one given as bytes, which python -bb, as
    # this child runs, lets nothing format as text)
    odd = ('x (57 MiB more needed).tif', 'x": Not enough GPU memory for this write (5 MiB more needed, 1 MiB free).tif', "of it for nvCOMP's start.tif",
           'may still.tif', 'work is stuck.tif', 'until that work ends.tif', '\u00e9 \u6f22.tif', '\u00e9 b.tif'.encode(), '')
    case('a tensor', Tensor(), True, names=('a b.tif',) + odd)
    case('a CuPy array', Array(2), True)
    case('other memory', Other(), True)
    case('a need the driver could not serve', Tensor(), True, words.replace('57 MiB more needed, 1 MiB free', '57 MiB needed; the driver reported 60 '
         'MiB free but could not allocate it'))
    case("nvCOMP's start", Tensor(), False, words.replace('needed,', "needed (56 MiB of it for nvCOMP's start on this GPU),"))
    case('a setup', Tensor(), False, words.replace('57 MiB more needed, 1 MiB free, for its smallest part', '1 MiB free, for its setup'))
    case('pinned memory', Tensor(), False, words.replace('GPU memory', 'pinned host memory'))
    case('another error', Tensor(), False, 'nvCOMP could not decompress strip 3 (57 MiB more needed)', names=('a b.tif',) + odd)
    case('its own work may still run', Tensor(), False, words + '; its work may still write into out')
    case('its own work may still run, a write', Tensor(), False, words + '; its work may still read the data', paused=True)
    case("an earlier call's work may still run", Tensor(), False, words.replace('cpp-tiff freed its own', 'cpp-tiff could not free its own kept GPU '
         'buffers while the work of a call that timed out may still run'), paused=True)
    case("another context's work is stuck", Tensor(), False, words + " (PyTorch's cache cannot be given back while another CUDA context's work is stuck)")
    case("another call's work still runs, this one's buffers freed before it", Tensor(), False, words + ' kept GPU buffers first; GPU memory that '
         'PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there waits for it)')
    del sys.modules['torch']
    case('CuPy loaded alone', Other(), True)
    del sys.modules['cupy']
    case('neither loaded', Other(), False)
    sys.modules['torch'] = Library('torch')
    case('PyTorch loaded alone', Other(), True)
print(json.dumps(res))
"""
    label = "which values lend"
    before = len(_failures)
    for value, hook in [(v, h) for h in ('borrow:0', 'borrow:1', 'borrow:2', '') for v in ((None, '', '0', 'false', 'off', '01', '1 ', '1') if h in ('borrow:0', 'borrow:1') else (None, '', '0') if not h else (None,))]:
        env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_STRICT', 'CPPTIFF_GPU_TEST_FAIL', 'CPPTIFF_GPU_KEEP_MB')}
        if hook:
            env['CPPTIFF_GPU_TEST_FAIL'] = hook
        if value is not None:
            env['CPPTIFF_GPU_LEND'] = value
        child = None
        try:
            child = run_child([sys.executable, '-bb', '-c', code], env=env, capture_output=True, text=True, timeout=300)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            check(False, f"{label}, CPPTIFF_GPU_LEND {value!r}: the child failed ({type(e).__name__}): {(child.stderr[-800:] if child is not None else '')}")
            continue
        want = lambda k: (['lends', [], []] if value == '1' else
                          ['worked', [[-1, [4, 0, 0, True] if not value and hook != 'borrow:0' and ' read' in k and 'Other' not in k else False]], []])
        bad = {k: v for k, v in r['route'].items() if v != want(k)}
        check(len(r['route']) == 12 and not bad, f"{label}: CPPTIFF_GPU_LEND {value!r}, {hook}: not {want('')}, reads {want('Tensor read')}: {bad}")
        wrong = [s for s in r['said'] if not s[1]]
        check(len(r['said']) == (0 if value == '1' else 50) and not wrong,
              f"{label}: CPPTIFF_GPU_LEND {value!r}, {hook}: what the error says: {len(wrong)} of {len(r['said'])} wrong: {wrong[:3]}")
    print(f"{label}  {'OK' if len(_failures) == before else 'FAIL'}")


def test_idle():
    """Reads that borrow idle memory while CPPTIFF_GPU_LEND is not set: gpu_idle.py, in a process of its own (no GPU needed)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_idle.py')
    child = run_child([sys.executable, path], capture_output=True, text=True, timeout=300)
    bad = [x for x in child.stdout.splitlines() if x.startswith('FAIL')]
    check(not bad, f"idle memory: {bad[:3]}")
    # (how late alarms come on this machine, also where all is well: the interrupted reads hang on it)
    for x in child.stdout.splitlines():
        if 'alarms here come' in x:
            print(f"idle memory  {x[:300]}")
    print(f"idle memory  {'OK' if child.returncode == 0 and not bad else 'FAIL'}")


def test_lender():
    """The tests of that question and of the threads beside it that cpp-tiff and cpp-zarr share, on this binding: gpu_lender_tiff.py, in a process of
    its own (no GPU needed; Linux, g++ and a clone, else skipped)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_lender_tiff.py')
    child = run_child([sys.executable, path], capture_output=True, text=True, timeout=2000)
    lines = child.stdout.splitlines()
    skipped = [x for x in lines if x.startswith('skipped')]
    # (each failed check's own line, with what it got: the last line only names them)
    bad = [x for x in lines if x.startswith('FAIL')]
    check(child.returncode == 0, f"idle memory beside other threads: exit code {child.returncode}, {lines[-1:]} {bad[:5]} {child.stderr[-400:]}")
    print("idle memory beside other threads  " + (skipped[0] if skipped and child.returncode == 0 else 'OK' if child.returncode == 0 else 'FAIL') + ''.join([f'  {x}' for x in lines[-1:] if ';' in x]))


def test_ask():
    """The same on the library's real question: gpu_ask.py, in a process of its own (no GPU needed, but the C++ tests' stand-in for the driver:
    CPPTIFF_TEST_STANDINS, its folder in the build; skipped without)."""
    folder = os.environ.get('CPPTIFF_TEST_STANDINS')
    if not folder:
        print("a read's question, on the stand-in for the driver  skipped: CPPTIFF_TEST_STANDINS is not set")
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_ask.py')
    child = run_child([sys.executable, path], capture_output=True, text=True, timeout=900)
    bad = [x for x in child.stdout.splitlines() if x.startswith('FAIL')]
    check(child.returncode == 0 and not bad, f"a read's question: exit code {child.returncode}, {bad[:3]} {child.stderr[-400:]}")
    print(f"a read's question, on the stand-in for the driver  {'OK' if child.returncode == 0 and not bad else 'FAIL'}")


def test_gpu_profile_values():
    """CPPTIFF_GPU_PROFILE unset, empty or 0 is off in the Python wrapper, as in the library, and any other value on: the wrapper's own lines, and
    whether a read whose output nobody lends to takes a lender along that says why (with the profile on; none with it off). In a child process; needs no GPU."""
    code = r'''
import os, numpy
from cpptiff import cpptiffwrappers as wr
for value, on in ((None, False), ('', False), ('0', False), ('1', True), ('on', True)):
    os.environ.pop('CPPTIFF_GPU_PROFILE', None)
    if value is not None:
        os.environ['CPPTIFF_GPU_PROFILE'] = value
    wr._lend_env()
    got = wr._profile_on(), wr._idle_told, wr._idle_lender(numpy.zeros(1), False) is not None
    print('right' if got == (on, on, on) else 'wrong', repr(value), got)
# (and no other place of the wrapper reads the variable by a rule of its own, as the line of a call that waited for GPU memory)
with open(wr.__file__) as f:
    reads = [q.strip() for q in f if 'environ' in q and 'CPPTIFF_GPU_PROFILE' in q]
print('right' if len(reads) == 1 else 'wrong', reads)
'''
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_GPU_PROFILE', 'CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_KEEP_MB')}
    r = run_child([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=120)
    ok = r.returncode == 0 and [q.split()[0] for q in r.stdout.splitlines()] == ['right']*6
    check(ok, f"CPPTIFF_GPU_PROFILE's values in the wrapper: {r.stdout[-600:]} {r.stderr[-600:]}")
    return ok


def test_gpu_load(tmp, what):
    """While one thread loads nvCOMP (what: 'nvcomp') or the NVIDIA driver ('driver', by the first call that relaxes the
    capture mode), held inside the load (the file is a FIFO, opened for writing here and left empty), in a child process:
    Python's other threads run whatever a further thread calls meanwhile (the GIL held at the library's lock would stop
    them all until the load ends, and here for good: a watchdog then ends the child); the calls that take no lock return
    at once, the others as the load ends. Needs Linux; 'nvcomp' the NVIDIA driver too, 'driver' neither it nor a GPU."""
    import json
    code = r'''
import errno, faulthandler, json, os, sys, threading, time
from cpptiff import cpptiffwrappers as wr
fifo = sys.argv[1]
os.mkfifo(fifo)
driver = sys.argv[2] == 'driver'
if not driver:
    wr.pybind11_gpu_set_nvcomp(fifo)
    wr.pybind11_gpu_available()
faulthandler.dump_traceback_later(30, exit=True)
class Call(threading.Thread):
    # (its thread started before the load: the C library starts no thread while another one is inside dlopen, and
    # Thread.start() waits for that with the GIL held)
    def __init__(self, f):
        super().__init__(daemon=True)
        self.f, self.go, self.done = f, threading.Event(), threading.Event()
        self.start()
    def run(self):
        self.go.wait()
        try:
            self.f()
        except BaseException as e:
            errors.append(f'{type(e).__name__}: {e}')
        self.done.set()
errors = []
calls = {'relax': lambda: wr.pybind11_gpu_restore_capture_mode(wr.pybind11_gpu_relax_capture_mode()),
         'restore': lambda: wr.pybind11_gpu_restore_capture_mode(0),
         'nothing set aside': wr.pybind11_gpu_nothing_set_aside, 'set aside': lambda: wr.pybind11_gpu_set_aside_on(0),
         'set': lambda: wr.pybind11_gpu_set_nvcomp('/nowhere/libnvcomp.so'), 'available': wr.pybind11_gpu_available,
         'version': wr.pybind11_gpu_nvcomp_version, 'release': wr.pybind11_gpu_release_buffers}
threads = {name: Call(f) for name, f in calls.items()}
load = Call(wr.pybind11_gpu_relax_capture_mode if driver else wr.pybind11_gpu_nvcomp_version)
load.go.set()
fd, end = -1, time.monotonic() + 15
while fd < 0 and time.monotonic() < end:
    try:
        fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    except OSError as e:
        if e.errno != errno.ENXIO:
            raise
        time.sleep(0.01)
at_once = []
for name, t in threads.items():
    print('calling', name, file=sys.stderr, flush=True)
    t.go.set()
    if t.done.wait(0.5):
        at_once.append(name)
loading = fd >= 0 and not load.done.is_set()
os.unlink(fifo)
if fd >= 0:
    os.close(fd)
left = [t for t in [*threads.values(), load] if not t.done.wait(10)]
print(json.dumps([loading, at_once, len(left), errors]), flush=True)
os._exit(0)
'''
    label = f"GPU: calls while another thread loads {'the driver' if what == 'driver' else 'nvCOMP'}"
    if not sys.platform.startswith('linux'):
        print(f"{label}  skipped (needs Linux)")
        return
    env = {k: v for k, v in os.environ.items() if k not in ('CPPTIFF_NVCOMP', 'CPPTIFF_NVCOMP_LIBRARY')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in sys.path if p)
    held = tempfile.mkdtemp(dir=tmp)
    if what == 'driver':
        env['LD_LIBRARY_PATH'] = os.pathsep.join(p for p in (held, env.get('LD_LIBRARY_PATH')) if p)
    fifo = os.path.join(held, 'libcuda.so.1' if what == 'driver' else 'libnvcomp_fifo.so')
    r = run_child([sys.executable, '-c', code, fifo, what], env=env, capture_output=True, text=True, timeout=120)
    got = json.loads(r.stdout.splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    called = re.findall(r'^calling (.*)$', r.stderr, re.M)
    if got:
        said = f"{got} (loading, returned at once, not returned 10 s after the load, errors)"
    elif 'Timeout (0:00:30)!' in r.stderr and called:
        said = f"ALL OF PYTHON STOOD STILL, ended by the watchdog, from the call of {called[-1]!r} on: {r.stderr[-600:]}"
    elif 'Timeout (0:00:30)!' in r.stderr:
        said = f"the test's own setup did not end (the watchdog ended it before any call): {r.stderr[-600:]}"
    else:
        said = f"the test's child failed, no standstill (exit {r.returncode}): {r.stderr[-600:]}"
    check(got == [True, ['relax'] * (what == 'nvcomp') + ['restore', 'nothing set aside', 'set aside'], 0, []], f"{label}: {said}")


def test_gpu_library_errors():
    """An exception of CuPy's or PyTorch's around a GPU read or write is a GpuError with its text, and says that the process can
    use the GPU no more, and to start a new one, for the CUDA errors of that kind only, once, however the library writes them.
    No GPU, driver, CuPy or PyTorch is needed."""
    wr = cpptiffwrappers
    ended = ['an illegal memory access was encountered', 'the launch timed out and was terminated', 'device-side assert triggered', 'hardware stack error',
             'an illegal instruction was encountered', 'misaligned address', 'operation not supported on global/shared address space', 'invalid program counter',
             'unspecified launch failure', 'Invalid access of peer GPU memory over nvlink or a hardware error', 'tensor memory not completely freed',
             'the MPS client has been terminated by the server', 'an async error has occured in external entity outside of CUDA']
    names = ['IllegalAddress', 'LaunchTimeout', 'Assert', 'HardwareStackError', 'IllegalInstruction', 'MisalignedAddress', 'InvalidAddressSpace', 'InvalidPc',
             'LaunchFailure', 'Contained', 'TensorMemoryLeak', 'MpsClientTerminated', 'ExternalDevice']
    driver = ['ILLEGAL_ADDRESS', 'LAUNCH_TIMEOUT', 'ASSERT', 'HARDWARE_STACK_ERROR', 'ILLEGAL_INSTRUCTION', 'MISALIGNED_ADDRESS', 'INVALID_ADDRESS_SPACE',
              'INVALID_PC', 'LAUNCH_FAILED', 'CONTAINED', 'TENSOR_MEMORY_LEAK', 'MPS_CLIENT_TERMINATED', 'EXTERNAL_DEVICE']
    hint = "\nCompile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n"
    texts = ([(f'CUDA error: {t}{hint}', True) for t in ended] + [(f'cudaError{n}: {t}', True) for n, t in zip(names, ended)] +
             [(f'cudaError{n}: ', True) for n in names] + [(f'CUDA_ERROR_{n}: ', True) for n in driver] +
             [(f'CUDA error: out of memory{hint}', False), ('cudaErrorMemoryAllocation: out of memory', False), ('CUDA_ERROR_INVALID_VALUE: invalid argument', False),
              ('CUDA error: initialization error', False), ('CUDA_ERROR_ECC_UNCORRECTABLE: uncorrectable ECC error encountered', False),
              ('CUDA_ERROR_STREAM_CAPTURE_IMPLICIT: operation would result in a merge of separate capture sequences', False)])
    said = 'after this error nothing in this process can use the GPU any more: start a new process'
    for text, over in texts:
        def fails():
            raise RuntimeError(text if 'CUDA' in text else 'CUDA: ' + text)
        try:
            wr._gpu_library_call('the array could not be made', fails)
            got = 'nothing raised'
        except cpptiff.GpuError as e:
            got = str(e)
        check(text in got and 'the array could not be made' in got and got.count(said) == over, f"error of a GPU library {text!r}: {got}")


def test_gpu_array_refused():
    """read_tiff(gpu=True) whose array CuPy refuses for want of memory: the library's buffers are given back, once, and CuPy is asked
    once more; a second refusal is CuPy's own error, and another error is raised at once. A stand-in for CuPy: no GPU is needed
    (test_gpu_memory has the same on a GPU)."""
    import types
    wr = cpptiffwrappers

    class OutOfMemoryError(MemoryError):   # (as CuPy's)
        pass

    pool, driver = OutOfMemoryError('allocating 5 bytes'), RuntimeError('cudaErrorMemoryAllocation: out of memory')
    names = ('pybind11_gpu_release_buffers', '_stream_context', '_stream_handle')
    was = {n: getattr(wr, n) for n in names}
    try:
        for what, raised, want in (('nothing refused', [], 'array, 1 asked, 0 given back'),
                                   ("the pool's refusal", [pool], 'array, 2 asked, 1 given back'),
                                   ("the driver's refusal", [driver], 'array, 2 asked, 1 given back'),
                                   ('refused twice', [driver, pool], 'the last error, 2 asked, 1 given back'),
                                   ('another error', [ValueError('no such dtype')], 'the last error, 1 asked, 0 given back')):
            asked, given, left = [], [], list(raised)

            def empty(shape, dtype=None, order=None):
                asked.append((shape, dtype, order))
                if left:
                    raise left.pop(0)
                return 'array'

            wr.pybind11_gpu_release_buffers = lambda: given.append(1)
            wr._stream_context = wr._stream_handle = lambda s: 0
            cupy = types.SimpleNamespace(empty=empty, cuda=types.SimpleNamespace(get_current_stream=lambda: None))
            try:
                got = wr._cupy_empty_on(cupy, None, (2, 3), 'u2', 'C')
            except Exception as e:
                got = 'the last error' if raised and e is raised[-1] and e.__context__ is None else repr(e)
            got = f'{got}, {len(asked)} asked, {len(given)} given back'
            check(got == want and set(asked) == {((2, 3), 'u2', 'C')}, f"gpu=True's array, {what}: {got}, not {want}")
    finally:
        for n, f in was.items():
            setattr(wr, n, f)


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


# A program that ends (exit code 7) while two daemon threads make one of the binding's calls again and again: arguments the folder, the
# call, the seconds from the threads' first calls to the end of the main thread, and the seconds Python then takes to end, in which
# those calls return. The GPU calls go to the binding, which lets go of the GIL also where there is no GPU and they fail. 'write_first'
# and 'relaxed_first' are each process's first call: pybind11 looks up NumPy's functions at a first one, and only the first relaxed
# call lets go of the GIL.
END_CODE = r"""
import atexit, os, sys, threading, time
# (for one call, as Python's own functions at its end have run, of which this is the last as the first one registered: the main
# thread waits for the GIL there, gets it as the call lets go of it, and Python ends)
once, ending_now, calling = sys.argv[2].endswith('_first'), [], []
def at_end():
    ending_now.append(1)
    while not calling:
        time.sleep(0)
if once:
    sys.setswitchinterval(5)
    atexit.register(at_end)
import numpy as np
import cpptiff
from cpptiff import cpptiffwrappers as w
d, what, wait, ending = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
src, a = os.path.join(d, 'end.tif'), np.arange(4*64*64, dtype=np.uint16).reshape(4, 64, 64)
def book():
    return [None], [], [], {}
def own(n):
    return os.path.join(d, f'end_{what}_{os.getpid()}_{n}.tif')
def refused(*fs, text='data type', kinds=(ValueError, TypeError)):
    for f in fs:
        try:
            f()
        except kinds as e:
            if text not in str(e): raise
        else:
            raise RuntimeError('not refused')
calls = {
    'read': lambda n: cpptiff.read_tiff(src, num_threads=1),
    'read_threads': lambda n: cpptiff.read_tiff(src, num_threads=3),
    'read_out': lambda n: cpptiff.read_tiff(src, out=np.empty_like(a), num_threads=1),
    'read_batch': lambda n: cpptiff.read_tiff_batch([src]*3, num_threads=2),
    'write': lambda n: cpptiff.write_tiff(own(n), a, num_threads=1),
    'write_first': lambda n: cpptiff.write_tiff(own(n), a, num_threads=1),
    'refused': lambda n: refused(lambda: w.pybind11_read_tiff(src, [], 1, np.empty(a.shape, np.float32)), lambda: w.pybind11_write_tiff(own(n), a.astype(bool).T, False, 'lzw')),
    'damaged': lambda n: refused(lambda: cpptiff.read_tiff(os.path.join(d, 'end_damaged.tif'), num_threads=1), text='Failed to read', kinds=RuntimeError),
    'shape': lambda n: cpptiff.get_image_shape(src),
    'read_shape': lambda n: w.pybind11_read_shape(src, [], 'C', w.TiffInfos()),
    'gpu_read': lambda n: w.pybind11_read_tiff_gpu([(src, [], 0, '<u2', a.shape)], 'C', 1, 0, book()),
    'gpu_write': lambda n: w.pybind11_write_tiff_gpu(own(n), 0, '<u2', 64, 64, 4, 1, 'lzw', False, 0, 1, 0, book()),
    'gpu_available': lambda n: cpptiff.gpu_available(),
    'gpu_nvcomp_version': lambda n: cpptiff.gpu_nvcomp_version(),
    'gpu_release': lambda n: cpptiff.gpu_release_buffers(),
    'gpu_set_nvcomp': lambda n: w.pybind11_gpu_set_nvcomp(''),
    'gpu_set_aside_on': lambda n: w.pybind11_gpu_set_aside_on(0),
    'gpu_gave_back': lambda n: w.pybind11_gpu_gave_back(0),
    'relaxed': lambda n: w.pybind11_gpu_relaxed(lambda: sum(range(3000))),
    'relaxed_first': lambda n: w.pybind11_gpu_relaxed(lambda: 1),
}
if what == 'names':
    print(*calls)
    sys.exit(0)
class Slow:
    def __del__(self, sleep=time.sleep, ending=ending):
        if ending: sleep(ending)
# (in a module of its own: what a daemon thread runs keeps this one's dictionary, and what is in it, until the process is gone)
sys.modules['end_slow'] = type(sys)('end_slow')
sys.modules['end_slow'].slow = Slow()
begun = threading.Barrier(3)
def again(n, call=calls[what]):
    first = True
    if once:
        begun.wait()
        while not ending_now or n:
            time.sleep(0.0001)
        calling.append(1)
        call(n)
        time.sleep(60)
    while True:
        try:
            call(n)
        except (RuntimeError, ValueError) as e:
            if 'shutdown' in str(e):            # (read_batch's pool takes no more work once the main thread has ended)
                return
            if not what.startswith('gpu'):      # (no GPU)
                raise
            # (two threads whose calls fail at once can pass the GIL to and fro, the main thread never getting it: on macOS for up to 40 s)
            time.sleep(0.0002)
        if first:
            begun.wait()
            first = False
for n in range(2):
    threading.Thread(target=again, args=(n,), daemon=True).start()
begun.wait(60)
time.sleep(wait)
sys.exit(7)
"""


def test_end_beside_calls(tmp):
    """Programs that end while daemon threads (a loader's often are) make a call, one for every call of the binding that lets go of the
    GIL, end with their own exit code and nothing on stderr. Python before 3.13.8 ends such a thread as it asks for the GIL again,
    which in the binding's C++ code ended the process (SIGABRT)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    cpptiff.write_tiff(os.path.join(tmp, "end.tif"), np.arange(4*64*64, dtype=np.uint16).reshape(4, 64, 64))
    # (sound directories, and a first slice with 64 bytes that are no LZW data: an eighth into a file of four slices, those
    # lie in its strips with the directories in front, as on Linux, and behind each slice, as on macOS)
    damaged = os.path.join(tmp, "end_damaged.tif")
    cpptiff.write_tiff(damaged, np.arange(4*64*64, dtype=np.uint16).reshape(4, 64, 64), "lzw")
    size = os.path.getsize(damaged)
    with open(damaged, "r+b") as f:
        f.seek(size//8)
        f.write(b"\xff"*64)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    # (-W: what a free-threaded Python says of a module that turns the GIL on)
    program = [sys.executable, "-W", "ignore:The global interpreter lock:RuntimeWarning", "-c", END_CODE, tmp]
    names = run_child(program + ["names", "0", "0"], env=env, capture_output=True, text=True, timeout=120).stdout.split()
    check(len(names) == 20, f"programs that end beside calls: {names}")

    def one(case):
        what, wait, ending = case
        try:
            child = subprocess.run(program + [what, str(wait), str(ending)], env=env, capture_output=True, text=True, timeout=120)
            return case, child.returncode, child.stderr.strip()[-300:]
        except subprocess.TimeoutExpired:
            return case, "no end within 120 s", ""

    with ThreadPoolExecutor(4) as pool:
        for (what, wait, ending), code, said in pool.map(one, [(n, *t) for n in names for t in
                                                               (((0, 0.1),)*8 if n.endswith("_first") else ((0, 0.1), (0.004, 0.1), (0.002, 0)))]):
            # (libtiff says on stderr what is wrong with a damaged file)
            check(code == 7 and (not said or what == "damaged" and "terminate" not in said), f"a program that ends {wait} s after threads began {what}, in {ending} s: {code}, not 7 ({said})")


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

    # A stack whose list of directories breaks off was read as the slices up to there. Whole reads, batches and
    # get_image_shape raise CutShortError, whose slices says how many can be read; z_range reads those.
    vol = rng.integers(0, 65536, (20, 24, 40), dtype=np.uint16)
    path, sound = os.path.join(tmp, "cut_short.tif"), os.path.join(tmp, "cut_short_whole.tif")
    cpptiff.write_tiff(sound, vol, "lzw")
    for left in (13, 1, 19):   # (19: the last directory, without its strip offsets)
        cpptiff.write_tiff(path, vol, "lzw")
        with open(path, "r+b") as fh:
            head = fh.read(16)
            big = head[2] == 43
            at = struct.unpack("<Q", head[8:16])[0] if big else struct.unpack("<I", head[4:8])[0]
            for k in range(left):
                fh.seek(at)
                n = struct.unpack("<Q", fh.read(8))[0] if big else struct.unpack("<H", fh.read(2))[0]
                link = at + (8 + n*20 if big else 2 + n*12)
                fh.seek(link)
                at = struct.unpack("<Q", fh.read(8))[0] if big else struct.unpack("<I", fh.read(4))[0]
            if left == 19:
                tags = at + (8 if big else 2)
                fh.seek(at)
                for i in range(struct.unpack("<Q", fh.read(8))[0] if big else struct.unpack("<H", fh.read(2))[0]):
                    fh.seek(tags + i*(20 if big else 12))
                    if fh.read(2) == struct.pack("<H", 273):
                        fh.seek(-2, 1)
                        fh.write(struct.pack("<H", 65000))
            else:
                fh.seek(link)
                fh.write(struct.pack("<Q" if big else "<I", os.path.getsize(path) + 1000))
        for label, fn in (("read_tiff", lambda: cpptiff.read_tiff(path)), ("order='F'", lambda: cpptiff.read_tiff(path, order="F")),
                          ("out=", lambda: cpptiff.read_tiff(path, out=np.empty((left, 24, 40), np.uint16))),
                          ("read_tiff_batch", lambda: cpptiff.read_tiff_batch([sound, path])),
                          ("get_image_shape", lambda: cpptiff.get_image_shape(path))):
            try:
                fn()
                check(False, f"cut short after {left}: {label} did not raise")
            except RuntimeError as e:
                want = (f'"{path}" is cut short or damaged: only its first {"slice" if left == 1 else f"{left} slices"} can be read. '
                        f'Pass z_range=(0, {left}) to read {"it" if left == 1 else "those"}.')
                check(type(e) is getattr(cpptiff, "CutShortError", None) and e.slices == left and str(e) == want,
                      f"cut short after {left}: {label} raised {e!r}")
        check(np.array_equal(np.atleast_3d(cpptiff.read_tiff(path, (0, left))), np.atleast_3d(vol[:left].squeeze())),
              f"cut short after {left}: the slices there are")
        check(np.array_equal(cpptiff.read_tiff_batch([(path, [left - 1])])[0], vol[left - 1]), f"cut short after {left}: a batch's range")
        try:
            cpptiff.read_tiff(path, left)
            check(False, f"cut short after {left}: the slice behind the break did not raise")
        except IndexError:
            pass
    os.remove(path)
    os.remove(sound)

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

    test_two_copies(tmp)

    # A directory whose samples would read wrong (see check_odd_directories)
    check_odd_directories(tmp)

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
    test_deflate_ends(tmp)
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
    test_gpu_library_errors()
    test_gpu_array_refused()
    test_run_child()
    test_gpu_load(tmp, 'driver')
    test_gpu_profile_values()
    # (the wrapper's line of GPU calls lent GPU memory, with stand-ins for the allocators and the binding: no GPU needed)
    test_lend_line()
    if sys.platform != "win32":
        test_end_beside_calls(tmp)
    else:
        print("Programs that end beside calls skipped: Windows ends the other threads first")
    test_lend_default()
    test_idle()
    test_lender()
    test_ask()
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
        # A batch looks at each file once, however many of its reads name it: a GPU call opens a file once for the arrays it
        # makes, once for the ranges and once in the library, where it did so for each read (16 looks, 24 with arrays to make).
        # Besides, it opens each read's file to plan it and once more to read it, as a thread keeps 4 open (inotify counts opens
        # with no close between them as one: 13 for these 8 reads, at most 16). Its values, and its errors, are those of single reads
        crop = [(gpu_files[2], [k % 4, k % 4 + 1 + (k > 3)]) for k in range(8)]
        import ctypes
        inotify = getattr(ctypes.CDLL(None), "inotify_init1", None) if sys.platform.startswith("linux") else None
        for given in (False, True):
            outs = [cupy.empty(cpptiff.read_tiff(f, z).shape, dtype=np.uint16) if given else None for f, z in crop]
            watch = inotify(os.O_NONBLOCK) if inotify else -1
            if watch < 0 or ctypes.CDLL(None).inotify_add_watch(watch, os.fsencode(gpu_files[2]), 0x20 | 0x8 | 0x10) < 0:   # (IN_OPEN, IN_CLOSE_WRITE, IN_CLOSE_NOWRITE)
                print("GPU batch of 8 crops of one file: how often it is opened SKIPPED (no inotify here)")
            got = cpptiff.read_tiff_batch([(f, z, o) for (f, z), o in zip(crop, outs)], num_threads=1, gpu=True)
            if watch >= 0:
                try:
                    seen = os.read(watch, 1 << 16)
                except BlockingIOError:   # (no event: the watch was refused, said above)
                    seen = None
                os.close(watch)
                if seen is not None:
                    opens = sum(struct.unpack_from("iIII", seen, at)[1] == 0x20 for at in range(0, len(seen), 16))
                    check(2 + (not given) < opens <= 18 + (not given), f"GPU batch of 8 crops of one file, outs {'given' if given else 'made'}: the file opened {opens} times")
            check(all(np.array_equal(cupy.asnumpy(g), cpptiff.read_tiff(f, z)) for g, (f, z) in zip(got, crop)), "GPU batch of 8 crops of one file: values")
        # (one name with and without a range, two names of one file, and other files between)
        other = os.path.join(os.path.dirname(gpu_files[2]), ".", os.path.basename(gpu_files[2]))
        mixed = [(gpu_files[2], [1, 3]), gpu_files[3], gpu_files[2], (other, [2]), (gpu_files[3], [0]), other, (gpu_files[2], [4])]
        got = cpptiff.read_tiff_batch(mixed, gpu=True)
        want = [cpptiff.read_tiff(*(r if isinstance(r, tuple) else (r,))) for r in mixed]
        check(all(np.array_equal(cupy.asnumpy(g, order="A"), w) and g.dtype == w.dtype for g, w in zip(got, want)), "GPU batch naming files again: values")
        raises(IndexError, lambda: cpptiff.read_tiff_batch([(gpu_files[2], [1, 3]), (gpu_files[2], [4, 6])], gpu=True), "GPU batch: a range past the end of a file named before")
        # (one object that names another file each time it is asked)
        class Turns:
            names = [gpu_files[2], gpu_files[3], gpu_files[2]]

            def __fspath__(self):
                return self.names.pop(0)

        turns = Turns()
        got = cpptiff.read_tiff_batch([(turns, [1]), (turns, [0]), (turns, [2, 4])], gpu=True)
        want = [cpptiff.read_tiff(gpu_files[2], [1]), cpptiff.read_tiff(gpu_files[3], [0]), cpptiff.read_tiff(gpu_files[2], [2, 4])]
        check(not turns.names and all(np.array_equal(cupy.asnumpy(g, order="A"), w) for g, w in zip(got, want)), "GPU batch of a path that names another file each time")
        # (a file cut short: its good slices by a range, and the error for the whole of it, whichever is asked first)
        sound = os.environ.get('CPPTIFF_TEST_SOUND') == '1'
        if sound:
            print("CPPTIFF_TEST_SOUND=1: left out on the GPU: a file cut short in a batch, an ImageJ stack claiming 2^40 slices, and "
                  "of GPU errors the damaged file and the one claiming 2^20 x 2^20 pixels")
        cutp = os.path.join(tmp, "gpu_cut.tif")
        data = np.arange(6*40*50, dtype=np.uint16).reshape(6, 40, 50)
        if not sound:
            cpptiff.write_tiff(cutp, data, "lzw")
            with open(cutp, "r+b") as fh:
                head = fh.read(16)
                big = head[2] == 43
                at = struct.unpack("<Q", head[8:16])[0] if big else struct.unpack("<I", head[4:8])[0]
                for k in range(4):
                    fh.seek(at)
                    link = at + (8 + struct.unpack("<Q", fh.read(8))[0]*20 if big else 2 + struct.unpack("<H", fh.read(2))[0]*12)
                    fh.seek(link)
                    at = struct.unpack("<Q", fh.read(8))[0] if big else struct.unpack("<I", fh.read(4))[0]
                fh.seek(link)
                fh.write(struct.pack("<Q" if big else "<I", os.path.getsize(cutp) + 1000))
            got = cpptiff.read_tiff_batch([(cutp, [0]), (cutp, [0, 4])], gpu=True)
            check(np.array_equal(cupy.asnumpy(got[1]), data[:4]), "GPU batch of a file cut short: the slices there are")
            texts = []
            for read in (lambda: cpptiff.read_tiff(cutp), lambda: cpptiff.read_tiff_batch([(cutp, [0]), cutp], gpu=True), lambda: cpptiff.read_tiff_batch([cutp, (cutp, [0])], gpu=True)):
                try:
                    read()
                    check(False, "GPU batch of a file cut short did not raise")
                except cpptiff.CutShortError as e:
                    texts.append((e.slices, str(e)))
            check(len(texts) == 3 and texts[0][0] == 4 and len(set(texts)) == 1, f"GPU batch of a file cut short: its errors {texts}")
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
        if not sound:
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
        # cpp-tiff made (gpu=True's, the write's copy) are kept, the data too, until the library says that work has ended
        # (asked at a later call on that GPU)
        big_a = (np.arange(8*2048*2048) % 3001).astype(np.uint16).reshape(8, 2048, 2048)
        big_p = os.path.join(tmp, "gpu_timeout.tif")
        cpptiff.write_tiff(big_p, big_a, 'lzw')
        real_kept = cpptiffwrappers._kept_after_lost_work

        def is_block(k):
            # (GPU memory lent to a call: a block of CuPy's pool or of PyTorch's allocator)
            return type(k).__name__ in ('MemoryPointer', '_TorchBlock')

        class KeptView:
            # (what is kept for the life of the process but the GPU memory lent to the calls, which the checks of the
            # blocks look at on their own: the outs, the data and the copies the checks below count; an entry let go is None)
            def __len__(self):
                return sum(1 for k in real_kept if k is not None and not is_block(k))

            def __getitem__(self, i):
                return [k for k in real_kept if k is not None and not is_block(k)][i]
        kept = KeptView()

        def added(before):
            # (what was kept since the list before was taken: by identity, as the arrays of earlier timed-out calls go
            # while a call runs, once the library says their work has ended, as it asks at the call's start)
            return [k for k in real_kept if k is not None and not is_block(k) and not any(k is b for b in before)]
        b0 = list(kept)
        timed_out = []
        # (zeros written once without the limit: where the write's slots hold no pinned memory for the packed strips, it is
        # pinned between the start of the GPU's work and the wait for it, which the limit counts, and as much as the last
        # data took could take longer to pin than this work takes the GPU)
        cpptiff.write_tiff(os.path.join(tmp, "gw_before.tif"), cupy.zeros((8, 2048, 2048), dtype=cupy.uint16), 'zstd')
        # (the limit restored however the calls end)
        os.environ['CPPTIFF_GPU_TIMEOUT'] = '0.001'
        try:
            try:
                cpptiff.read_tiff(big_p, gpu=True)
                check(False, "GPU read with a timeout of 1 ms: did not fail")
            except RuntimeError as e:
                new = added(b0)
                timed_out.extend(new)
                check('its work may still write into out' in str(e) and len(new) == 1 and isinstance(new[0], cupy.ndarray) and
                      isinstance(e, cpptiff.GpuError) and e.work_may_still_run and str(e).startswith('GPU: '),
                      f"GPU read with a timeout of 1 ms keeps its array: {type(e).__name__} {str(e)[:120]} (kept {len(new)})")
                del new
            del b0
            g_big = cupy.zeros((8, 2048, 4096), dtype=cupy.uint16)[:, :, ::2]
            b1 = list(kept)
            try:
                cpptiff.write_tiff(os.path.join(tmp, "gw_timeout.tif"), g_big, 'zstd')
                check(False, "GPU write with a timeout of 1 ms: did not fail")
            except RuntimeError as e:
                new = added(b1)
                timed_out.extend(new)
                check('its work may still read the data' in str(e) and len(new) == 2 and new[0] is g_big and new[1] is not g_big and
                      isinstance(e, cpptiff.GpuError) and e.work_may_still_run and str(e).startswith('GPU: '),
                      f"GPU write with a timeout of 1 ms keeps the data and its copy: {type(e).__name__} {str(e)[:120]} (kept {len(new)})")
                del new
            del b1
            # (the data given, written as it is, kept too: here to a path of bytes that are not UTF-8, which the error
            # names, and whose words then came back as a UnicodeDecodeError)
            if os.name != 'nt':
                g_c = cupy.zeros((8, 2048, 2048), dtype=cupy.uint16)
                time.sleep(3)
                b2 = list(kept)
                try:
                    cpptiff.write_tiff(os.fsencode(tmp) + b'/gw_\xff\xfe.tif', g_c, 'zstd')
                    check(False, "GPU write to a bytes path with a timeout of 1 ms: did not fail")
                except RuntimeError as e:
                    new = added(b2)
                    check('its work may still read the data' in str(e) and '\udcff\udcfe' in str(e) and len(new) == 1 and new[0] is g_c,
                          f"GPU write to a path that is not UTF-8, with a timeout of 1 ms, keeps the data: {type(e).__name__} (kept {len(new)})")
                    del new
                del b2
        finally:
            del os.environ['CPPTIFF_GPU_TIMEOUT']
        time.sleep(3)
        check(np.array_equal(cupy.asnumpy(cpptiff.read_tiff(big_p, gpu=True)), big_a), "GPU read after a timed-out read")
        # (that read worked on that GPU: the arrays kept for the timed-out calls before it are let go)
        still = sum(1 for t in timed_out if any(k is t for k in real_kept))
        check(len(timed_out) >= 3 and still == 0,
              f"the arrays kept for the timed-out read and write ({len(timed_out)}) let go once a later read there worked: {still} still kept")
        del timed_out
        # What a GPU read or write keeps when it ends in an exception: the memory its GPU work may still use, until a later
        # call on that GPU gets past that work (for the life of the process when the outcome is not known), only when that
        # work may still run. The interrupts are made deterministic by standing in for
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
        # (the blocks lent to each call: a timed-out call keeps its block once, with its out or data; any other gives it
        # back, and CuPy's pool hands the same pointer out again for that size)
        taken = []
        lend_take = getattr(cpptiffwrappers, '_Lend', None)
        lend_take = lend_take.take if lend_take is not None else None

        def take_noted(self, n, *a):
            r = lend_take(self, n, *a)
            if r:
                taken.append((n, self.ptr))
            return r
        if lend_take is not None:
            cpptiffwrappers._Lend.take = take_noted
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
                before, r0 = list(kept), len(real_kept)
                taken.clear()
                os.environ.update(env)
                try:
                    r, said = interrupted_by(call)
                finally:
                    for k_ in env:
                        del os.environ[k_]
                plain = phrase == 'a failure for tests'
                blocks = [k_ for k_ in real_kept[r0:] if is_block(k_)]
                new = added(before)
                del before
                good = (r == 'KeyboardInterrupt' and (phrase in said if phrase else said == '') and
                        (not plain or 'may still' not in said) and len(new) == more and under_way() == 0 and
                        len(blocks) == (len(taken) if more else 0) and
                        (not more or bool(getattr(cpptiffwrappers, '_lend_lost', True))))
                if taken and not more:
                    # (the block given back: CuPy's pool hands the same memory out again for that size and stream)
                    again = cupy.cuda.alloc(taken[-1][0])
                    good = good and int(again.ptr) == taken[-1][1]
                    del again
                if more == 1:
                    good = good and isinstance(new[0], cupy.ndarray) and new[0].shape == big_a.shape
                if more == 2:
                    good = good and new[0] is g_big and new[1] is not g_big
                if name == 'read that works':
                    good = good and np.array_equal(cupy.asnumpy(out), small_a)
                got.append((name, good, r, said[:100], len(new), under_way(), len(taken), len(blocks)))
                del new
                if more:
                    time.sleep(3)
                # (an entry left under way, at the tree this fixes, cleared so that the next case is checked alone)
                getattr(cpptiffwrappers, '_in_gpu_calls', {}).clear()
        finally:
            cpptiffwrappers.pybind11_read_tiff_gpu, cpptiffwrappers.pybind11_write_tiff_gpu = real_read, real_write
            if lend_take is not None:
                cpptiffwrappers._Lend.take = lend_take
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
        check(all(g_[1] for g_ in got), "a Ctrl-C while a GPU read or write runs keeps only what work that may still run uses: "
              + '; '.join(f'{g_[0]}: {"ok" if g_[1] else "WRONG"} ({g_[2]}, "{g_[3]}", kept {g_[4]}, under way {g_[5]}, blocks lent '
                          f'{g_[6]}, kept {g_[7]})' for g_ in got))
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
        if not sound:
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
        want_kinds = (['strict GpuError', 'strict GpuError'] if nv is None else []) + ([] if sound else ['damaged RuntimeError', 'huge GpuError'])
        check(kinds == want_kinds, f"GPU error kinds: {kinds}")
        rest = "the rest left out" if sound else "CuPy's out of memory; a damaged file not"
        print(f"GPU errors (cpptiff.GpuError: timeouts{', strict' if nv is None else ''}, {rest}) OK")
        test_gpu_load(tmp, 'nvcomp')
        test_gpu_capture(tmp, torch is not None)
        test_gpu_read_streams(tmp, torch is not None)
        test_gpu_memory(tmp, torch is not None)
        test_gpu_lend_default(tmp, torch is not None)
        test_gpu_lend_step(tmp, torch is not None)
        test_gpu_behind_caller(tmp, torch is not None)
        test_gpu_never(tmp, torch is not None)
        test_gpu_borrowed_back(tmp, torch is not None)
        test_gpu_lending(tmp, torch is not None)
        test_gpu_lending_contexts(tmp, torch is not None)
        test_gpu_nvcomp_start(tmp, torch is not None)
        test_gpu_cold_reads(tmp, torch is not None)
        test_gpu_lend_short(tmp, torch is not None)
        test_gpu_current_stream(tmp, torch is not None)
        test_gpu_own_context(tmp, torch is not None)
        test_gpu_torch_alone(tmp, torch is not None)
        test_gpu_crossed_contexts(tmp, torch is not None)
        test_gpu_negated(torch is not None)
        test_gpu_copy_after_given(tmp, torch is not None)
        test_gpu_lending_pressure(tmp, torch is not None)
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
    # (the count once it is want, or after 2 s; one below want at once, as no thread comes later. A thread a call joined
    # just before it returned, as the writer's std::async thread, can still be listed in /proc/self/task for a moment,
    # since pthread_join returns once the kernel has cleared the thread's id, before the thread is taken off the
    # process's list)
    c, t0 = threads(), time.monotonic()
    while want is not None and c > want and time.monotonic() - t0 < 2:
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
    how = os.waitpid(pid, 0)[1]
    res[str(n)] = f'the child ended with wait status {how}' if how else json.loads(data) if data else 'no answer (the child hung or died)'
res['after'] = bool(np.array_equal(cpptiff.read_tiff(src, num_threads=4), a))
print(json.dumps(res))
"""

        def forked(extra):
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith("CPPTIFF_FORK") and k not in ("OMP_DYNAMIC", "OMP_THREAD_LIMIT")}
            env["OMP_NUM_THREADS"] = "3"
            env.update(extra)
            try:
                child = run_child([sys.executable, "-c", code, fork_dir], env=env, capture_output=True, text=True,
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
