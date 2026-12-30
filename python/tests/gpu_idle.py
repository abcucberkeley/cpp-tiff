"""Reads that borrow idle memory while CPPTIFF_GPU_LEND is not set (_idle_lend in cpptiffwrappers.py), without a GPU: PyTorch,
CuPy and the binding are stand-ins, the first two with a model of their allocators over a device of a few GiB, the last with the
library's question in the middle of a read (gpu_ask.py has the real binding and library). Run by
test_python.py, or by hand: PYTHONPATH=python python python/tests/gpu_idle.py [programs]. With a GPU, the random programs of 3
run on the real allocators: ... gpu_idle.py real torch|cupy [programs], for PyTorch also with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, and some that read LZW and deflate files alone, which borrow nothing as shipped. The checks without a GPU:
 1 a read with room: one call of the binding, and neither allocator is asked anything
 2 a short read borrows the whole need, or what the largest idle piece holds: nothing new from the device, no cache emptied,
   and what PyTorch holds is afterwards what it was, piece for piece; the same for CuPy's pool
 3 random programs, whose requests include sizes that repeat, with PyTorch and with CuPy, a quarter of them short from their first
   read: none has a request refused that CPPTIFF_GPU_LEND=0 serves, nor finds other memory free at any step until a request of its
   goes otherwise
 4 what forbids borrowing: whatever could run the program's code meanwhile (_idle_alone: other threads, shown or not, a call from
   one, backward(), Qt), a memory history, settings, captures, allocators and pools of the program's, a small piece; and what does
   not, as signal handlers, trace functions and hooks of CuPy's, which are the calling thread's
 5 a block that is not from an idle piece: given back, borrowing ends on that GPU, said once; a plain "no" says nothing; memory of
   another stream that has come back beside the piece meanwhile changes nothing
 6 a read with room asks no allocator (how often a short one asks that found nothing is the library's: tests/gpuask.cpp)
 7 after an error that says work may still run the block is kept until the library says that work ended; after an interrupt or
   another error it is back, though the program keeps the exception; no garbage collection and no line on stderr while it is out,
   and collections as the program has them otherwise. An interrupt at any moment leaves no block out, collections on and the
   capture mode as it was
 8 CPPTIFF_GPU_LEND=0, and any other value but 1, borrows nothing; not set, reads borrow, with CPPTIFF_GPU_KEEP_MB set too
 9 a read keeps no reference to its output
10 as Python ends, in processes of their own (gpu_idle.py end ...): a read in an exit function borrows as before; one in a finalizer
   that Python's last garbage collection runs, when other threads no longer go on, borrows nothing, and with CPPTIFF_GPU_LEND=1
   waits for no other thread's call; every such process ends by itself, with exit code 0
11 CuPy's current stream on every device, and its current device, are after a call what they were, however the program chose them: a
   short read, borrowing or not, a new array made on a stream given (gpu=True, stream=), an allocator that fails, Ctrl+C at every
   step. CuPy's stand-in keeps them as CuPy's source does
12 beside other Python threads: a read borrows beside threads that wait, never beside one that works or that is not known, for a part whose bytes have
   been read, for less than it saves and less than 200 ms; what ends that for good, and is said once; outputs of the program's own classes, versions,
   audit hooks, a Python without the GIL, a forked child; and CPPTIFF_GPU_LEND=0 loads and runs none of it (gpu_lender_tiff.py has the real threads)
In 2 to 9 the PyTorch model also has idle memory of another stream, GPU and pool, and memory still in use by one, all larger than
what the reads may borrow."""
import _thread
import atexit
import bisect
import collections
import contextlib
import contextvars
import ctypes
import functools
import gc
import io
import itertools
import math
import operator
import os
import random
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import types
import warnings
import weakref
import zlib

K, M = 1024, 1024 * 1024


def program(seed, place, value, only=None):
    # One random program in place (Real or Model), with CPPTIFF_GPU_LEND value: its requests refused, by number, how many of its
    # reads borrowed, and how many failed. only: the kind of file that it reads, else one by its number
    g = random.Random(seed)
    cap = g.choice((600, 1000, 1500, 3000)) * M
    # (every second program: read from a zstd file, with all but 0 to 16 MiB of the memory left idle by the allocator, where a read is short)
    kind, tight = g.randrange(5), seed % 2 == 0
    place.start(cap, only if only is not None else (0, 3, 4)[seed // 2 % 3] if tight else kind, value)
    sizes = [int(g.uniform(0.2, 200) * M) for _ in range(g.choice((3, 6, 40)))]
    if g.random() < 0.5:
        # (a few sizes in whole pages, as equal layers and batches have)
        sizes = [g.choice((20, 32, 32, 64, 128, 256)) * M for _ in range(4)]
    if tight:
        place.free(next(p for p in (place.malloc(cap - t * M) for t in range(seed // 2 % 17, 99)) if p is not None))
    # (the program's first requests come before its first read, as a model's do)
    empties, held, refused, lent, failed, start = g.choice((0, 0, 0.02)), {}, [], 0, 0, g.choice((0, 30, 60))
    for i in range(g.choice((80, 200))):
        r, size, k = g.random() if i > start else g.uniform(0.35, 1), g.choice(sizes), g.random()
        if r < 0.2:
            borrowed, error = place.read()
            lent += borrowed
            failed += error
        elif r < 0.7:
            held[i] = place.malloc(size)
            if held[i] is None:
                del held[i]
                refused.append(i)
        elif r < 0.7 + empties:
            place.empty_cache()
        elif held:
            place.free(held.pop(sorted(held)[int(k * len(held))]))
    while held:
        place.free(held.popitem()[1])
    place.end()
    return refused, lent, failed


def worse_than(a, b):
    # Whether a program's first request to go otherwise was refused (a) where it had been served (b). What follows the first
    # differs anyway, as the program holds other memory
    first = min(set(a) ^ set(b), default=None)
    return first is not None and first in a


def other_memory(a, b):
    # Whether two runs of a program (Model.log) found other memory free before a request of theirs went otherwise
    return next((isinstance(x, int) and isinstance(y, int) for x, y in zip(a, b) if x != y), False)


def followed(log):
    # CuPy's pool, followed from Real.log: after each step the sizes of its used and of its idle blocks, and where a request's block is: (segment,
    # offset, the size of the idle block it was cut from). The pool cuts a request from an idle block that holds it. Only where none does it asks the
    # driver for a new segment, and gives its wholly idle ones back first where the driver refuses: its sum is then the same where those took as much
    # as the request. A step after which the pool's own sums are others, or a block where the pool puts none, is an error
    segs, n, out, others, total = {}, 0, [], log[0][2], log[0][2]

    def idle(s):
        ends = [0] + [e for o in sorted(s[2]) for e in (o, o + s[2][o])] + [s[1]]
        return [(a, b - a) for a, b in zip(ends[::2], ends[1::2]) if b > a]

    def home(p):
        a = next((a for a in segs if a <= p < a + segs[a][1]), None)
        assert a is not None, f'the pool went otherwise than followed at step {step}: a block in no segment of its'
        return a
    for step, (_, _, now, used, got, size, gone) in enumerate(log):
        place = None
        if gone:
            a = home(gone)
            del segs[a][2][gone - a]
        new = got and all(b < size for s in segs.values() for _, b in idle(s))
        if now != total + (size if new else 0):
            # (its idle segments went back to the driver)
            segs = {a: s for a, s in segs.items() if s[2]}
        if new:
            segs[got], n = [n, size, {}], n + 1
        if got:
            a = home(got)
            place = segs[a][0], got - a, dict(idle(segs[a])).get(got - a, 0)
            assert place[2] >= size, f'the pool went otherwise than followed at step {step}: a block of {size} bytes where {place[2]} are idle'
            segs[a][2][got - a] = size
        blocks = sorted(x for s in segs.values() for x in s[2].values()), sorted(b for s in segs.values() for _, b in idle(s))
        total = now
        assert (now, used) == (others + sum(map(sum, blocks)), others + sum(blocks[0])), f'the pool went otherwise than followed at step {step}'
        out.append((blocks, place))
    return out


def tie(a, b):
    # Whether two runs of a program went otherwise first by where CuPy's pool took a request's block alone: of idle blocks of one size, any.
    # Until then the same steps, sizes of blocks, pool and (to a page of 2 MiB) memory free on the device: what the program finds later
    # then differs by chance. And that step
    for i, (x, y, p, q) in enumerate(zip(a, b, followed(a), followed(b))):
        if x[0] != y[0] or x[2:4] != y[2:4] or p[0] != q[0] or abs(x[1] - a[0][1] - y[1] + b[0][1]) >= 2 * M:
            return False, i
        if p[1] != q[1]:
            return p[1][2] == q[1][2], i
    return False, min(len(a), len(b))


class Real:
    # The real allocators on a GPU with a set amount of memory free (the rest taken from the driver), and real reads
    def __init__(self, name, folder):
        import numpy as np
        import cpptiff
        from cpptiff import cpptiffwrappers as wr
        self.torch = __import__('torch') if name == 'torch' else None
        self.cupy = __import__('cupy') if name == 'cupy' else None
        self.log, self.borrows = [], []
        self.wr, self.release, self.read_tiff, self.GpuError = wr, cpptiff.gpu_release_buffers, cpptiff.read_tiff, cpptiff.GpuError
        self.calls, self.moved, self.wrong, self.files, self.taken = [], 0, 0, [], ctypes.c_uint64()
        # (how many reads of each codec's files borrowed)
        self.borrowed = collections.Counter()
        library = wr.pybind11_read_tiff_gpu

        def noting(reqs, order, threads, handle, book, lend=-1, *rest):
            try:
                return library(reqs, order, threads, handle, book, lend, *rest)
            finally:
                # (36: the read ran in what it had borrowed)
                self.calls.append(36 if len(book[0]) == 5 and book[0][4] and book[0][4][0] == 3 else lend)
        wr.pybind11_read_tiff_gpu = noting
        for codec, mb in (('zstd', 32), ('lzw', 96), ('none', 128), ('zstd', 160), ('zstd', 256), ('deflate', 96)):
            n = np.arange(mb * M, dtype=np.uint32)
            v = ((n // 3 + n % 13) * np.uint32(2654435761) >> np.uint32(24)).astype(np.uint8).reshape(-1, 512, 512)
            path = os.path.join(folder, f'{codec}{mb}.tif')
            if codec == 'deflate':
                write_deflate(path, v)
            else:
                cpptiff.write_tiff(path, v, compression=codec)
            out = (self.torch.zeros(v.shape, dtype=self.torch.uint8, device='cuda') if self.torch else
                   self.cupy.zeros(v.shape, dtype='uint8'))
            # (with room: nvCOMP's start and the kernels are made here, as for both of the runs compared)
            self.read_tiff(path, out=out)
            self.files.append((path, out, v))
        self.driver = ctypes.CDLL('libcuda.so.1')
        self.name = self.torch.cuda.get_device_name() if self.torch else 'the GPU'
        # (one read in four inside use_mem_pool, where PyTorch has it: the program's pool must stay empty)
        self.pool = self.torch.cuda.MemPool() if self.torch and hasattr(self.torch.cuda, 'use_mem_pool') else None

    def note(self, what, got=None, size=0, gone=0):
        # (each step of a program with CuPy, for tie)
        if self.cupy:
            pool = self.cupy.get_default_memory_pool()
            self.log.append((what, self.free_bytes(), pool.total_bytes(), pool.used_bytes(), got.ptr if got else 0, (size + 511) // 512 * 512, gone))
        return got

    def free_bytes(self):
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        assert self.driver.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)) == 0
        return f.value

    def start(self, cap, kind, value):
        self.file, self.did, self.reads = self.files[kind], False, 0
        self.empty_cache()
        self.release()
        n = (self.free_bytes() - cap) // (2 * M) * (2 * M)
        assert n >= 0 and (n == 0 or self.driver.cuMemAlloc_v2(ctypes.byref(self.taken), ctypes.c_size_t(n)) == 0), 'too little GPU memory is free'
        os.environ.pop('CPPTIFF_GPU_LEND', None)
        if value is not None:
            os.environ['CPPTIFF_GPU_LEND'] = value
        self.wr._lend_off = None
        self.log, self.borrows = [], []
        self.note('start')

    def end(self):
        if self.taken.value:
            assert self.driver.cuMemFree_v2(self.taken) == 0
            self.taken.value = 0
        path, out, v = self.file
        self.wrong += self.did and not ((out.cpu().numpy() if self.torch else out.get()) == v).all()

    def malloc(self, n):
        try:
            return (self.torch.empty(n, dtype=self.torch.uint8, device='cuda') if self.torch else
                    self.note(f'request {n}', self.cupy.get_default_memory_pool().malloc(n), n))
        except (self.torch.cuda.OutOfMemoryError if self.torch else self.cupy.cuda.memory.OutOfMemoryError):
            return self.note(f'request {n} refused')

    def free(self, held):
        # (the caller's was the last reference)
        gone = held.ptr if self.cupy else 0
        del held
        self.note('free', gone=gone)

    def empty_cache(self):
        if self.torch:
            self.torch.cuda.empty_cache()
        else:
            self.cupy.get_default_memory_pool().free_all_blocks()
            self.note('emptied')

    def holds(self):
        # (what the allocator has from the device; PyTorch's counts of refusals and of emptied caches too)
        if self.torch:
            s = self.torch.cuda.memory_stats()
            return s['reserved_bytes.all.current'], s['num_ooms'], s['num_alloc_retries']
        return self.cupy.get_default_memory_pool().total_bytes()

    def codec(self):
        return re.match('[a-z]+', os.path.basename(self.file[0]))[0]

    def read(self):
        before = self.holds()
        del self.calls[:]
        self.reads += 1
        try:
            with self.torch.cuda.use_mem_pool(self.pool) if self.pool and self.reads % 4 == 0 else contextlib.nullcontext():
                self.read_tiff(self.file[0], out=self.file[1])
            error, self.did = False, True
        except self.GpuError:
            error = True
        self.moved += self.holds() != before
        if 36 in self.calls:
            self.borrowed[self.codec()] += 1
            self.borrows.append(len(self.log))
        self.note('read')
        return 36 in self.calls, error


def write_deflate(path, v):
    # v (z, y, x) of one byte a sample in strips of 64 KiB of deflate, which the library's writer has not
    rows, link, out = max(1, 65536 // v.shape[2]), 4, bytearray(b'II*\0\0\0\0\0')
    for page in v:
        strips = [zlib.compress(page[y:y + rows].tobytes(), 1) for y in range(0, v.shape[1], rows)]
        at = [len(out) + sum(map(len, strips[:i])) for i in range(len(strips))]
        out += b''.join(strips)
        out += bytes(len(out) % 2)
        tables, many = len(out), len(strips) > 1
        out += struct.pack(f'<{2 * len(strips)}I', *at, *map(len, strips)) if many else b''
        out[link:link + 4] = struct.pack('<I', len(out))
        tags = ((256, 4, 1, v.shape[2]), (257, 4, 1, v.shape[1]), (258, 3, 1, 8), (259, 3, 1, 8), (262, 3, 1, 1), (273, 4, len(strips), tables if many else at[0]),
                (277, 3, 1, 1), (278, 4, 1, rows), (279, 4, len(strips), tables + 4 * len(strips) if many else len(strips[0])))
        out += struct.pack('<H', len(tags)) + b''.join(struct.pack('<HHII', *t) for t in tags) + bytes(4)
        link = len(out) - 4
    with open(path, 'wb') as f:
        f.write(out)


def as_shipped(place, n):
    # Programs that read LZW and deflate files alone, each with the question at always (HOOK), where such reads borrow too, as with CPPTIFF_GPU_LEND=1,
    # which shows that there was something to borrow, and as shipped, where none may
    ok = True
    for kind, codec in ((1, 'lzw'), (5, 'deflate')):
        got = []
        for hook in (HOOK, None):
            before, reads, failed = place.borrowed[codec], 0, 0
            os.environ.pop('CPPTIFF_GPU_TEST_FAIL', None)
            if hook:
                os.environ['CPPTIFF_GPU_TEST_FAIL'] = hook
            for seed in range(n):
                failed += program(seed, place, None, kind)[2]
                reads += place.reads
            got.append((place.borrowed[codec] - before, reads, failed))
        os.environ['CPPTIFF_GPU_TEST_FAIL'] = HOOK
        right = got[0][0] > 0 and got[1][0] == 0 and not got[1][2]
        ok = ok and right
        print(f'{"ok  " if right else "FAIL"} {n} random programs that read {codec} files, nothing set: {got[1][0]} of {got[1][1]} reads borrowed, {got[1][2]} failed; '
              f'with the question at always {got[0][0]} of {got[0][1]}', flush=True)
    return ok


def real(name, n):
    import shutil
    import tempfile
    folder = tempfile.mkdtemp()
    try:
        place = Real(name, folder)
        worse = more = lent = reads = again = checked = redone = 0
        failed, chance = [0, 0], [[0, 0], [0, 0]]

        def both(seed):
            # (a program with nothing set and with 0; how the two parted, with CuPy; and the steps at which reads of the first borrowed)
            a, log, borrows = program(seed, place, None), place.log, place.borrows
            b = program(seed, place, '0')
            return a, b, tie(log, place.log) if place.cupy and a[0] != b[0] else None, borrows

        for seed in range(n):
            a, b, parted, borrows = both(seed)
            lent, reads = lent + (a[1] > 0), reads + a[1]
            if not parted[0] if parted else worse_than(a[0], b[0]):
                # (the first of two runs can find less memory free by what the program before it left, whatever CPPTIFF_GPU_LEND is: on a TITAN V 16 MiB less after
                # its first read, with 0 as well when that ran first. So both once more, each now after a run of the same program: what comes from borrowing
                # comes again, and these two are judged)
                redone += 1
                print(f'program {seed}: refused {a[0]}, with 0 {b[0]}: both run once more', flush=True)
                a, b, parted, borrows = both(seed)
            if parted and parted[0]:
                # (by chance: over many programs about as many come off better as worse. Those that had borrowed before are judged by themselves)
                group, came = any(i < parted[1] for i in borrows), worse_than(a[0], b[0])
                chance[group][came] += 1
                print(f'program {seed}: came off {"worse" if came else "better"} by which of two equal blocks the pool took at step {parted[1]}, '
                      f'{"after" if group else "without"} a read that borrowed', flush=True)
            elif parted or worse_than(a[0], b[0]):
                if parted:
                    print(f'program {seed}: more than the place of a block differs, at step {parted[1]}', flush=True)
                worse += 1
                print(f'program {seed}: refused {a[0]}, with 0 {b[0]}', flush=True)
            more += len(b[0]) > len(a[0])
            failed = [failed[0] + a[2], failed[1] + b[2]]
            if seed % 5 == 0:
                # (0 against 0: what comes from the machine)
                checked += 1
                again += program(seed, place, '0')[0] != b[0]
            if seed % 50 == 49:
                print(f'{seed + 1} programs: {lent} borrowed, {worse} worse', flush=True)
        lzw, shipped = place.borrowed['lzw'], as_shipped(place, max(4, n // 30))
        ok = not worse and chance[1][1] - chance[1][0] <= 2 * sum(chance[1]) ** 0.5 and not place.moved and not place.wrong and shipped and lent > n // 10 and redone <= max(1, n // 50) and not place.wr._idle_off
        print(f'{"ok  " if ok else "FAIL"} {n} random programs on {place.name}, {name} {sys.modules[name].__version__}: {lent} borrowed, in {reads} reads; {worse} had a request refused that '
              f'CPPTIFF_GPU_LEND=0 serves, {more} had fewer refused; {chance[1][1]} came off worse and {chance[1][0]} better by where the pool took a block after a read that borrowed, {chance[0][1]} and {chance[0][0]} without one (0 against 0 differed in {again} of {checked}); {redone} were run once more; {place.moved} reads changed what the '
              f'allocator holds; {place.wrong} programs ended with wrong values; reads that failed {failed[0]}, with 0 {failed[1]}; '
              f'LZW reads that borrowed {lzw}, as they do with the question at always, and as shipped {"none" if shipped else "NOT AS THEY SHOULD"}; borrowing ended on {place.wr._idle_off or "no GPU"}')
        return ok
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# (the library's switch at the question tested here, not as shipped)
HOOK = 'borrow:1'
os.environ['CPPTIFF_GPU_TEST_FAIL'] = HOOK
if sys.argv[1:2] == ['real']:
    sys.exit(not real(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300))

for v in ('CPPTIFF_GPU_LEND', 'CPPTIFF_GPU_KEEP_MB', 'CPPTIFF_GPU_PROFILE', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
    os.environ.pop(v, None)


class Device:
    # (a device's memory: how much is free, and what was asked of it. first: its addresses begin at first << 40)
    def __init__(self, free, first=1):
        self.free, self.asked, self.at = free, 0, itertools.count(first)

    def alloc(self, n):
        self.asked += 1
        if n > self.free:
            return 0
        self.free -= n
        return next(self.at) << 40

    def release(self, a, n):
        self.free += n


class Block:
    __slots__ = ('a', 'n', 'seg', 'prev', 'next', 'used')


class Allocator:
    # PyTorch's caching allocator (malloc, free_block, get_free_block of 2.10, one stream): the smallest idle piece that holds the
    # request, else a new segment, else its cache emptied and once more
    def __init__(self, dev):
        self.dev, self.idle, self.used, self.segs, self.emptied = dev, {True: [], False: []}, {}, {}, 0
        # (what PyTorch counts: blocks given and taken back, segments made and given back, requests refused)
        self.took = self.gave = self.new = self.gone = self.short = 0

    def take_out(self, b):
        pool = self.idle[b.seg[1]]
        del pool[bisect.bisect_left(pool, (b.n, b.a))]

    def fit(self, n, small):
        pool = self.idle[small]
        i = bisect.bisect_left(pool, (n, 0))
        return pool.pop(i)[2] if i < len(pool) else None

    def segment(self, n, small):
        size = 2 * M if n <= M else 20 * M if n < 10 * M else (n + 2 * M - 1) // (2 * M) * (2 * M)
        a = self.dev.alloc(size)
        if not a:
            return None
        b = Block()
        b.a, b.n, b.seg, b.prev, b.next, b.used = a, size, (a, small, size), None, None, False
        self.segs[a] = b
        self.new += 1
        return b

    def empty_cache(self):
        self.emptied += 1
        for pool in self.idle.values():
            for _, _, b in list(pool):
                if b.prev is None and b.next is None:
                    self.take_out(b)
                    del self.segs[b.a]
                    self.gone += 1
                    self.dev.release(b.a, b.n)

    def malloc(self, n):
        n = max(512, (n + 511) // 512 * 512)
        small = n <= M
        b = self.fit(n, small) or self.segment(n, small)
        if b is None:
            self.empty_cache()
            b = self.segment(n, small)
        if b is None:
            self.short += 1
            raise OutOfMemoryError('CUDA out of memory')
        self.took += 1
        left = b.n - n
        if left >= 512 if small else left > M:
            r = Block()
            r.a, r.n, r.seg, r.prev, r.next, r.used = b.a + n, left, b.seg, b, b.next, False
            if b.next:
                b.next.prev = r
            b.next, b.n = r, n
            bisect.insort(self.idle[small], (r.n, r.a, r))
        b.used = True
        self.used[b.a] = b
        return b.a

    def free(self, a):
        b = self.used.pop(a)
        self.gave += 1
        b.used = False
        for other, first in ((b.prev, True), (b.next, False)):
            if other is not None and not other.used:
                self.take_out(other)
                x, y = (other, b) if first else (b, other)
                x.n += y.n
                x.next = y.next
                if y.next:
                    y.next.prev = x
                b = x
        b.used = False
        bisect.insort(self.idle[b.seg[1]], (b.n, b.a, b))

    def state(self):
        return self.dev.free, sorted(self.segs), {k: [x[:2] for x in v] for k, v in self.idle.items()}

    def snapshot(self):
        got = []
        for a, b in sorted(self.segs.items()):
            blocks = []
            while b is not None:
                blocks.append({'size': b.n, 'state': 'active_allocated' if b.used else 'inactive'})
                b = b.next
            got.append({'device': 0, 'address': a, 'stream': 0, 'segment_type': 'small' if self.segs[a].seg[1] else 'large',
                        'segment_pool_id': (0, 0), 'total_size': self.segs[a].seg[2], 'blocks': blocks})
        return got


class OutOfMemoryError(RuntimeError):
    __module__ = 'torch'


# PyTorch: what the wrapper uses of it. world: the allocator at work, and what was asked of it
# (capturing: the stream that is being captured into a CUDA graph; settings: the allocator's in force, None where the snapshot does not have them; slow: seconds a snapshot takes)
plain = {'max_split_size': -1, 'roundup_power2_divisions': {1: 0, 2: 0}, 'expandable_segments': False}
world = types.SimpleNamespace(A=None, asks=[], node=None, history=False, capturing=None, elsewhere=False, settings=plain, slow=0, expandable=False,
                              pool=None, B=None, relaxed=[], backend='native', hit=False, uncached=None, held=[], managed=0)


def noted(what, f):
    def g(*a):
        world.asks.append(what)
        return f(*a)
    return g


OTHER = 7      # (a stream of the program's, whose memory is world.B's)


def others(n):
    # Idle memory of n bytes that a read on GPU 0's default stream must not borrow
    for i, own in enumerate((dict(device=1), dict(segment_pool_id=(0, 3)), dict(state='active_pending_free'), dict(segment_type='small'))):
        state = own.pop('state', 'inactive')
        yield dict(dict(device=0, address=(900 + i) << 40, stream=0, segment_type='large', segment_pool_id=(0, 0), total_size=n,
                        is_expandable=False, blocks=[{'size': n, 'state': state}]), **own)


def raw_alloc(n, stream):
    assert threading.get_ident() in world.relaxed, "this thread's capture mode is as it was"
    if stream == OTHER:
        return world.B.malloc(n)
    assert stream == 0, stream
    if world.uncached is not None:
        # (caching_allocator_enable(False): past the cache, from the device)
        a = world.A.dev.alloc(n)
        if not a:
            raise OutOfMemoryError('CUDA out of memory')
        world.uncached[a] = n
        return a
    if world.elsewhere or world.pool == threading.get_ident() or Binding.opened:
        # (as if the allocator took a new segment, although a piece is idle, of memory another process has just freed; or for the
        # program's pool that use_mem_pool named on this thread)
        world.A.dev.free += n
        b = world.A.segment(n, False)
        b.used = True
        world.A.used[b.a] = b
        return b.a
    return world.A.malloc(n)


def raw_delete(a):
    if world.uncached and a in world.uncached:
        return world.A.dev.release(a, world.uncached.pop(a))
    (world.A if a in world.A.used else world.B).free(a)


def snapshot():
    clock.sleep(world.slow)
    return dict(segments=[*others(8192 * M), *(dict(s, stream=OTHER - (1 << 64)) for s in world.B.snapshot()),
                          *(dict(s, is_expandable=world.expandable) for s in world.A.snapshot())], device_traces=[], **({} if world.settings is None else {'allocator_settings': world.settings}))


def stats(device):
    # (_cuda_memoryStats: all that the allocator holds on the GPU, of every stream)
    assert device == 0, device
    blocks = [b for x in (world.A, world.B) for s in x.snapshot() for b in s['blocks']]
    held, used = sum(b['size'] for b in blocks), sum(b['size'] for b in blocks if b['state'] != 'inactive')
    made = {k: sum(getattr(x, k) for x in (world.A, world.B)) for k in ('took', 'gave', 'new', 'gone', 'emptied', 'short')}
    return {'reserved_bytes': {'all': {'current': held}}, 'allocated_bytes': {'all': {'current': used}}, 'num_alloc_retries': made['emptied'], 'num_ooms': made['short'],
            'segment': {'all': {'allocated': made['new'], 'freed': made['gone']}}, 'allocation': {'all': {'allocated': made['took'], 'freed': made['gave']}}}


on_stream = threading.local()


class Binding:
    # (PyTorch 2.5 to 2.7: on each thread it says which pool that thread opened, while every thread's requests go there. torch._C has it, as _MemPoolContext, in the tests of those
    # versions alone. elsewhere: how many objects ended on another thread than their own, whose pool PyTorch would then change;
    # asked: how often active_pool was called, which would end a pool that has gone a second time: no read may)
    __slots__ = 'before', 'thread', '__weakref__'
    here, opened, elsewhere, asked = threading.local(), 0, 0, 0

    def __init__(self, pool):
        self.before, self.here.pool, self.thread = getattr(self.here, 'pool', None), pool, threading.get_ident()

    def __del__(self):
        self.here.pool = self.before
        Binding.elsewhere += self.thread != threading.get_ident()

    @staticmethod
    def active_pool():
        Binding.asked += 1
        return getattr(Binding.here, 'pool', None)


def pytorchs_class():
    # (as PyTorch makes it: two of its modules have it by name, and nothing else. No line of this file may keep it)
    class MemPoolContext(Binding):
        def __init__(self, pool):
            super().__init__(pool)

        @staticmethod
        def active_pool():
            return Binding.active_pool()
    torch.cuda.MemPoolContext = torch.cuda.memory.MemPoolContext = MemPoolContext


@contextlib.contextmanager
def use_mem_pool(pool):
    ctx = torch.cuda.memory.MemPoolContext(pool)
    Binding.opened += 1
    try:
        yield
    finally:
        Binding.opened -= 1
        del ctx


class UntypedStorage:
    # (a thread's own request, on its current stream)
    a = 0

    def __new__(cls, n, device):
        world.asks.append('storage')
        got = object.__new__(cls)
        got.a = raw_alloc(n, getattr(on_stream, 'now', 0))
        return got

    def data_ptr(self):
        return self.a

    def __del__(self):
        if self.a:
            raw_delete(self.a)


class Anything:
    def __init__(self, stream=0, *a, **k):
        self.cuda_stream = stream if isinstance(stream, int) else 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


torch = types.ModuleType('torch')
torch.__version__ = '2.9.0+cu128'
torch.UntypedStorage, torch.device = UntypedStorage, lambda kind, n: types.SimpleNamespace(type=kind, index=n)
torch.cuda = types.SimpleNamespace(
    device=Anything, stream=Anything, current_stream=lambda *a: Anything(getattr(on_stream, 'now', 0)), set_stream=lambda s: setattr(on_stream, 'now', s.cuda_stream if isinstance(s, Anything) else 0),
    default_stream=lambda *a: Anything(), ExternalStream=lambda h, device: Anything(h), current_device=lambda: current.torch_device(),
    _exchange_device=lambda d: current.exchange(d), _maybe_exchange_device=lambda d: current.maybe_exchange(d),
    set_device=lambda d: (setattr(current, 'note', None), CupyDevice(d).use()),
    is_current_stream_capturing=lambda: world.capturing == 0, get_allocator_backend=lambda: world.backend,
    memory=types.SimpleNamespace(_snapshot=noted('snapshot', snapshot)), is_initialized=lambda: True,
    caching_allocator_delete=lambda a: raw_delete(a))
torch._C = types.SimpleNamespace(
    _current_autograd_node=lambda: world.node, _cuda_isHistoryEnabled=lambda: world.history, _cuda_memoryStats=stats,
    _cuda_cudaCachingAllocator_raw_alloc=noted('block', raw_alloc), _cuda_cudaCachingAllocator_raw_delete=lambda a: raw_delete(a))
pytorchs_class()


class Tensor:
    __module__ = 'torch'
    is_cuda, dtype, shape, device = True, 'torch.uint8', (1, 8, 8), types.SimpleNamespace(index=0)

    def __init__(self, at=1 << 30):
        self.at = at

    def stride(self):
        return (64, 8, 1)

    def data_ptr(self):
        return self.at


# CuPy: its pool with the same model (its pieces, as PyTorch's, are cut and merged again), and hooks as its own calls them
class OutOfMemory(Exception):
    __module__ = 'cupy'


class Hooks(threading.local):
    def __init__(self):
        self.d = {}

    def __getattr__(self, name):
        return getattr(self.d, name)

    def __len__(self):
        return len(self.d)

    def __contains__(self, name):
        return name in self.d


class MemoryHook:
    # (as CuPy's: the thread's own dict, by the hooks' names)
    name, active = 'MemoryHook', Hooks()

    def __enter__(self):
        if self.name in MemoryHook.active:
            raise KeyError(f'memory hook {self.name} already exists')
        MemoryHook.active.d[self.name] = self
        return self

    def __exit__(self, *a):
        del MemoryHook.active.d[self.name]


class MemoryPool:
    # (managed: whether its memory is, as with malloc_managed)
    __slots__ = ('A', 'limit', 'managed', '__weakref__')

    def __init__(self, A=None, managed=False):
        self.A, self.limit, self.managed = A, 0, managed

    def malloc(self, n):
        world.asks.append('pool')
        n = max(n, 2 * M)
        if not any(p[0] >= n for p in self.A.idle[False]):
            # (elsewhere: a pool that does not call its hooks, with memory that another process has just freed)
            world.A.dev.free += n if world.elsewhere else 0
            for h in [] if world.elsewhere else list(MemoryHook.active.values()):
                h.alloc_preprocess(device_id=0, mem_size=n)
        return Chunk(self.A, self.A.malloc(n), self.managed)

    def get_limit(self):
        return self.limit

    def total_bytes(self):
        return sum(b.seg[2] for b in self.A.segs.values())

    def free_bytes(self):
        return sum(p[0] for p in self.A.idle[False])

    def n_free_blocks(self):
        return len(self.A.idle[False])


class PooledMemory:
    def __init__(self, A, a, managed=False):
        self.A, self.ptr, self.identity = A, a, 'ManagedMemory' if managed else 'Memory'
        kinds[a] = managed

    def free(self):
        a, self.ptr = self.ptr, 0
        if a:
            self.A.free(a)

    __del__ = free


# (what the driver says of a block of the pool's: whether it is managed memory)
kinds = {}


class Chunk:
    # (CuPy's MemoryPointer)
    def __init__(self, A, a, managed=False):
        self.mem, self.ptr = PooledMemory(A, a, managed), a


class Current(threading.local):
    # (a thread's current device and, for each of two devices, its current stream and those of the "with" blocks around it, as CuPy
    # keeps them: use() sets the current one alone, and the end of a "with" makes the stream current that the "with" around it entered,
    # or the default one)
    def __init__(self):
        # (context: the CUDA context, a device's primary one, its ordinal + 1, until a program makes its own; 0 for none)
        # (chose: the device of cudaSetDevice, the thread's own where no context is current; whole: compare it, too, which PyTorch's way to
        # another device changes)
        self.whole = True
        # (made: the devices that have a primary context. note: the device that PyTorch only notes as current, CUDA being on another)
        self.context, self.made, self.kept, self.note, self.device, self.chose, self.streams, self.stacks, self.entered = 1, {0}, [], None, 0, 0, [Stream.null] * 2, [[Stream.null], [Stream.null]], []

    def state(self):
        return self.context, len(self.made), len(self.kept), self.note, self.device, self.chose if self.whole else None, *map(id, self.streams), *([*map(id, k)] for k in self.stacks), *self.entered


    def torch_device(self):
        return self.device if self.note is None else self.note

    def exchange(self, d):
        # (PyTorch's _exchange_device and _maybe_exchange_device, as c10/cuda/CUDAFunctions.cpp has them)
        was, noted, self.note = self.torch_device(), self.note, None
        if was != d or noted is not None:
            CupyDevice(d).use()
        return was

    def maybe_exchange(self, d):
        if d in self.made and d != self.device:
            CupyDevice(d).use()
        elif d != self.device:
            self.note = d

    def set_context(self, c):
        # (cuCtxSetCurrent: a context's device is current with it, and with none the one that cudaSetDevice last chose)
        self.context = c
        self.device = c % OWN if c >= OWN else c - 1 if c else self.chose


OWN = 1000      # (a context of the program's own, on device context % OWN)


class Stream:
    # (device: the one it was made on; -1: used on whichever is current)
    null = ptds = None

    def __init__(self, ptr=0, device=-1):
        self.ptr, self.device_id = ptr, device

    @classmethod
    def from_external(cls, s):
        return cls(s.__cuda_stream__()[1])

    def on(self):
        if self.device_id not in (-1, current.device):
            raise RuntimeError(f'The device that the stream is created on ({self.device_id}) does not match with the current device ({current.device})')
        return current.device

    def use(self):
        current.streams[self.on()] = self
        return self

    def __enter__(self):
        d = self.on()
        current.stacks[d].append(self)
        current.entered.append(d)
        current.streams[d] = self
        return self

    def __exit__(self, *a):
        d = current.entered.pop()
        current.stacks[d].pop()
        current.streams[d] = current.stacks[d][-1]

    def is_capturing(self):
        return world.capturing == self.ptr

    def synchronize(self):
        noting('sync')(self.ptr)


class ExternalStream(Stream):
    # (deprecated from CuPy 14 on)
    def __init__(self, ptr=0, device=-1):
        warnings.warn('ExternalStream is deprecated', DeprecationWarning, stacklevel=2)
        Stream.__init__(self, ptr, device)


class CupyDevice:
    made_current = 0

    def __init__(self, d=None):
        self.id, self.before = current.device if d is None else int(d), []

    def __int__(self):
        return self.id

    def use(self):
        # (cudaSetDevice, also where the device is current: it would take a context of the program's own away)
        CupyDevice.made_current += 1
        current.device, current.context = self.id, self.id + 1
        current.chose = self.id
        current.made.add(self.id)
        return self

    def __enter__(self):
        self.before.append(current.device)
        return self.use()

    def __exit__(self, *a):
        CupyDevice(self.before.pop()).use()


Stream.null, Stream.ptds = Stream(0), Stream(2)
current = Current()


pool = MemoryPool(None)
cupy = types.ModuleType('cupy')
cupy.__version__ = '14.3.0'
cupy.cuda = types.SimpleNamespace(
    Device=CupyDevice, MemoryPool=MemoryPool, MemoryHook=MemoryHook, Stream=Stream, ExternalStream=ExternalStream, get_current_stream=lambda: current.streams[current.device],
    get_allocator=lambda: pool.malloc, alloc=lambda n: cupy.cuda.get_allocator()(n),
    memory_hook=types.SimpleNamespace(get_memory_hooks=lambda: MemoryHook.active),
    driver=types.SimpleNamespace(ctxGetCurrent=lambda: current.context, ctxSetCurrent=lambda c: current.set_context(c)),
    runtime=types.SimpleNamespace(streamIsCapturing=lambda h: int(world.capturing == h)))

# (where the real CuPy has it, and only there: not in cupy.cuda)
sys.modules['cupy.cuda.memory'] = types.ModuleType('cupy.cuda.memory')
sys.modules['cupy.cuda.memory'].PooledMemory = PooledMemory
# (CuPy 13.5's and later: the class says that its blocks tell what memory they are of)
PooledMemory.identity = 'Memory'


class Array:
    __module__ = 'cupy'
    device = CupyDevice(0)
    __cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (1, 8, 8), 'typestr': '|u1', 'version': 3, 'strides': None}


sys.modules['torch'] = torch


class NotInstalled:
    # Here PyTorch and CuPy are the stand-ins alone: where a check takes one out of sys.modules, an import finds none, as on a machine without them. (An
    # installed CuPy would be loaded in the middle of a check, for as long as its files take to read)
    asked = []

    def find_spec(self, name, *a):
        if name in ('torch', 'cupy'):
            f = sys._getframe(1)
            while f and 'importlib' in f.f_code.co_filename:
                f = f.f_back
            NotInstalled.asked.append((name, f and f.f_code.co_name))
            raise ModuleNotFoundError(f'No module named {name!r}', name=name)


sys.meta_path.insert(0, NotInstalled())
import numpy as np                                      # noqa: E402
import cpptiff                                          # noqa: E402
from cpptiff import cpptiffwrappers as wr               # noqa: E402
wr._find_nvcomp = lambda: None
# (the driver, which the wrapper asks for the thread's context beside PyTorch)
def interrupt(number, frame):
    # (a signal handler: as no handler of Python's runs in the driver or the library, one that comes in retain or in the binding is raised after it. Python can run it
    # some time after the alarm, also when the call that the alarm was for is over: it raises only while armed, and once each time)
    if not armed[0]:
        return
    if frame.f_code is retain.__code__ or in_library(frame):
        signal.setitimer(signal.ITIMER_REAL, 1e-5)
    else:
        armed[0] = False
        raise KeyboardInterrupt


armed = [False]


def alarms_end(before):
    # (the handler of alarms before the test again. Ignored first: that drops one still on its way, which would end this process)
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    signal.signal(signal.SIGALRM, before)


def alarms_late(n=30):
    # How late alarms come here, in seconds: the middle one and the latest of n, each waited for by a loop of Python's as the reads are
    late, came = [], []
    before = signal.signal(signal.SIGALRM, lambda number, frame: came.append(time.perf_counter()))
    for _ in range(n):
        del came[:]
        began = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, 1e-5)
        while not came and time.perf_counter() - began < 1:
            pass
        late.append((came or [time.perf_counter()])[0] - began - 1e-5)
    alarms_end(before)
    return sorted(late)[n // 2], max(late)


def in_library(frame):
    while frame is not None and not isinstance(frame.f_locals.get('self'), Library):
        frame = frame.f_back
    return frame is not None


def retain(context, d):
    # (a primary context, made if it is not there. kept: what is not let go yet. An interrupt in it, which cannot come in the driver's:
    # nothing kept)
    before = len(current.kept)
    try:
        context._obj.value = d + 1
        current.made.add(d)
        current.kept.append(d)
        return 0
    except BaseException:
        del current.kept[before:]
        raise


def context_of(context, what, ptr):
    # (cuPointerGetAttribute for the context (1) of memory; an error for memory that it does not know. 8: whether it is managed)
    if what == 8:
        context.value = int(kinds.get(ptr.value, 0))
        return int(ptr.value not in kinds)
    questions.append(what)
    context.value = memory.get(ptr.value, 0)
    return 0 if what == 1 and context.value else 1


# (cuDevicePrimaryCtxRelease: one call of C, as the driver's, so that no interrupt comes in it)
# (the contexts of the arrays and the streams of the tests in more than one context, and each such question about an array)
memory, questions, stream_of = {}, [], {}
driver_itself = wr._gpu_driver
wr._gpu_driver = lambda: types.SimpleNamespace(cuPointerGetAttribute=lambda c, what, ptr: context_of(c._obj, what, ptr), cuStreamSynchronize=lambda s: noting('sync', 0)(s),
                                             cuMemcpyDtoH_v2=lambda to, ptr, n: driver_copy(to, ptr, n), cuCtxGetCurrent=lambda c: setattr(c._obj, 'value', current.context) or 0, cuCtxSetCurrent=lambda c: current.set_context(c.value or 0) or 0,
                                             cuCtxGetDevice=lambda d: setattr(d._obj, 'value', current.device) or 0, cuStreamGetCtx=lambda s, c: setattr(c._obj, 'value', stream_of.get(s.value, 0)) or int(s.value not in stream_of),
                                             cuDevicePrimaryCtxGetState=lambda d, f, a: setattr(a._obj, 'value', d in current.made) or 0,
                                             cuDevicePrimaryCtxRetain=retain, cuDevicePrimaryCtxRelease=current.kept.remove)
# (both are tested here, whichever of them reads borrow from by themselves)
wr._IDLE_FROM = ('torch', 'cupy')
# (the places of the modules loaded so far, which a program's first read beside other threads has looked up after it)
wr._lend_env()
wr._threads_at_rest.learn([])


class Clock:
    # (the wrapper's time, which only the stand-ins' sleeps move on: how long a look takes decides whether the next read looks, and
    # on a busy machine the start of a thread alone can take 10 ms)
    now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s


clock = Clock()
wr._now = clock.monotonic


def relax():
    # (a thread's own)
    world.relaxed.append(threading.get_ident())
    if world.hit:
        # (Ctrl+C as the mode has just been relaxed)
        world.hit = False
        signal.raise_signal(signal.SIGINT)
    return 5


def restore(mode):
    assert mode == 5
    world.relaxed.remove(threading.get_ident())


def relaxed(f):
    n = len(world.relaxed)
    try:
        relax()
        return f()
    finally:
        del world.relaxed[n:]


wr.pybind11_gpu_relax_capture_mode, wr.pybind11_gpu_restore_capture_mode, wr.pybind11_gpu_relaxed = relax, restore, relaxed
check_named_stream = wr._check_named_stream
wr._check_named_stream = lambda *a, **k: None


# ---- the library's own threads: Python runs no signal handler while the calling thread waits for them, as in C++, and neither _thread nor threading counts them
def c_threads():
    # (looked up once: each ctypes.CDLL leaves a class in a reference cycle) What a thread runs, as C sees it, how one is started, with the GIL kept, and how it is waited for
    if sys.platform == 'win32':
        code, lib = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p), ctypes.WinDLL('kernel32')
        lib.CreateThread.argtypes, lib.CreateThread.restype = [ctypes.c_void_p, ctypes.c_void_p, code, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p
        lib.WaitForSingleObject.argtypes, lib.CloseHandle.argtypes = [ctypes.c_void_p, ctypes.c_ulong], [ctypes.c_void_p]
        return code, lib.CreateThread, lambda thread: (lib.WaitForSingleObject(thread, 0xffffffff), lib.CloseHandle(thread))
    code, join, create = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p), ctypes.CDLL(None).pthread_join, ctypes.PyDLL(None).pthread_create
    join.argtypes, create.argtypes = [ctypes.c_ulong, ctypes.c_void_p], [ctypes.c_void_p, ctypes.c_void_p, code, ctypes.c_void_p]
    return code, create, join


as_c, create_thread, join_thread = c_threads()


def on_another(f):
    # f() on a thread that Python did not start, while this one waits in C, and what it returned
    raised, begins, got = [], [], []

    def run(p):
        try:
            for begin in begins:
                begin()
            got.append(f())
        except BaseException as e:
            raised.append(e)
        return 0
    # (not with ctypes.cast: what it makes is a reference cycle, which would keep the read's output)
    call = as_c(run)
    if sys.platform == 'win32':
        thread = create_thread(None, None, call, None, None, None)
        assert thread
        join_thread(thread)
    else:
        # (with the GIL kept until this one waits, else the new one could be far enough by then to interrupt it outside of C, which the library's caller never is)
        thread, interval = ctypes.c_ulong(), sys.getswitchinterval()
        begins.append(lambda: sys.setswitchinterval(interval))
        sys.setswitchinterval(1)
        assert create_thread(ctypes.byref(thread), None, call, None) == 0
        join_thread(thread, None)
    if raised:
        raise raised.pop()
    return got.pop()


def at_rest(question, caller, library=0):
    # (threads_at_rest.h's look, but for a collection under way and what runs in C; gpu_lender.py tests the real one. library: the thread that waits for the one that
    # looks, in C code where it is the library's)
    table, unknown, frames, count, less, main, bootstrap, *_ = question
    seen, others = 0, frames()
    # (this one's own frame holds others: a cycle, which would keep the program's arrays)
    for i in {threading.get_ident(), caller, library}:
        others.pop(i, None)
    for i, f in others.items():
        seen += i != main
        own, places = table.get(id(f.f_code), (None, {}))
        outer = f
        while outer.f_back is not None:
            outer = outer.f_back
        if own is not f.f_code or f.f_lasti not in places or i != main and outer.f_code is not bootstrap:
            unknown.append(f.f_code)
            return False
    return seen == count() - less


def keeper(plan, box, in_it, state, caller, begins):
    # (lender.h's keep and hold, on another thread that Python did not start: its answers, one for each request)
    said, library = [], threading.get_ident()

    def go(takes, counts, before, resting, grant, at, giver, miss, taken):
        end = time.monotonic() + 0.001
        while not at_rest(resting, caller, library):
            time.sleep(0.0001)
            if time.monotonic() > end:
                said.append(-1)
                return -1

        def numbers():
            return [functools.reduce(operator.getitem, path, f()) for f, paths in counts for path in paths or ((),)]
        for number, take, changes, address in takes:
            was = numbers()
            if before is not None and counts[0][0]() != before:
                said.append(-2)
                return -2
            try:
                block = take()
            except BaseException as e:
                if miss is None or not isinstance(e, miss):
                    raise
                continue
            grant.append(block)
            if taken is not None:
                taken()
            if isinstance(at, tuple):
                # (a CuPy whose blocks do not say what they are)
                where = at[0](block)
                where = where, 'Memory' if at[1](where) == 0 and not at[2].value else 'another'
            else:
                where = at(block)
            where, kind = where if isinstance(where, tuple) else (where, 'Memory')
            gives = giver(block) if giver else None
            fine = [a + b for a, b in zip(was, changes)] == numbers() and kind == 'Memory'
            del block
            if fine:
                assert not address or address == where, 'another piece than the one foreseen'
                in_it(number, where)
            if not (fine and state() == 5):
                if gives:
                    gives()
                del grant[:]
                if fine:
                    del box[:]
            said.append(number if fine else -4)
            return said[-1]
        said.append(-3)
        return -3

    def run():
        begins()
        plan(go)
    on_another(run)
    return said


class Library:
    # The library's reads: need bytes with plenty of memory, least for the smallest parts. Its own buffers taken from the device and kept.
    # calls: 16 a read with a lender, -1 one that goes by itself (after 16: that asked and got nothing, or could not use it), 36 one that runs in
    # the block it borrowed, with its bytes; the rest CPPTIFF_GPU_LEND=1's
    def __init__(self, dev, need, least=40 * M):
        self.dev, self.need, self.least, self.own, self.calls, self.fail, self.set_aside, self.out = dev, need, least, 0, [], None, 0, []
        # (worth: the smallest block that is worth borrowing, where that is more than a quarter more than it has; itself: a read that is
        # short goes on by itself and asks nobody. own_fail: how one ends that goes by itself: an error's text, or 'unknown', an interrupt before
        # its outcome is stored; reached: it did)
        self.worth, self.itself, self.own_fail, self.reached = 0, False, None, False
        # (looks: how often it only looks before it asks; looked: the answers, and what the allocator holds and the blocks left out before and after them)
        self.looks, self.looked = 0, []
        # (what else happens in a call, by its number above; goes_back: as the block is to go back, on the asking thread)
        self.meanwhile, self.goes_back = {}, lambda: None
        # (beside other threads. rest: whether the read's bytes are still to be read as it asks first; still, ms: for how long they may stand still, and how long each
        # offer takes; served: the bytes told with each answer -1; kept: what keepers were answered; asked: how often it asked in all; long, late: see lender.h's outcome)
        self.rest, self.still, self.ms, self.served, self.kept, self.asked, self.long, self.late = 0, math.inf, 1.0, [], [], 0, False, 0

    def offers(self, room):
        # What it asks for: its need, and up to three less, down to what is worth it
        most = (self.need + 2 * M - 1) // (2 * M)
        low = min(most, (max(self.worth, room + room // 4, 16 * M) + 2 * M - 1) // (2 * M))
        return [n * 2 * M for n in sorted({most, most - (most - low) // 3, most - 2 * (most - low) // 3, low}, reverse=True)]

    def step(self, what, nbytes=0):
        self.calls.append((what, nbytes))
        # (blocks out, whether a garbage collection could run, and whether the thread's capture mode is left relaxed)
        self.out.append((len(world.A.used), gc.isenabled() and gc.get_threshold()[0] > 0, len(world.relaxed)))
        self.meanwhile.get(what, lambda: None)()

    def __call__(self, *a, **k):
        # (Ctrl+C meanwhile: raised as it returns)
        if threading.get_ident() != threading.main_thread().ident or signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
            return self.run(*a, **k)
        came = []
        signal.signal(signal.SIGINT, lambda *a: came.append(True))
        try:
            return self.run(*a, **k)
        finally:
            time.sleep(0)
            signal.signal(signal.SIGINT, signal.default_int_handler)
            if came:
                signal.raise_signal(signal.SIGINT)

    def run(self, reqs, order, threads, handle, book, lend=-1, ptr=0, nbytes=0, who=None, box=None):
        outcome, keep, kept, held = book
        clock.sleep(1e-3)
        self.step(16 if who is not None else lend, nbytes)

        def fails(text, needed=0, used=0, said=False):
            outcome[:4] = [text, needed, used, said]
            if 'may still' in text:
                kept.extend(keep)
            held.pop(id(outcome), None)
            raise RuntimeError(text)
        if self.own < self.need:
            if self.dev.free >= self.need - self.own:
                self.dev.free -= self.need - self.own
                self.own = self.need
            elif not self.itself:
                # (short: the buffers it kept go, and it keeps none)
                room = self.dev.free + self.own
                self.dev.free, self.own = room, 0
                if who is not None and self.asks(who, box, keep, kept, outcome, reqs, handle, self.offers(room), fails):
                    held.pop(id(outcome), None)
                    outcome[0] = True
                    return
                if who is not None:
                    self.step(-1)
                if room < self.least:
                    fails('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part)')
        if self.own_fail:
            self.reached = True
            if self.own_fail == 'unknown':
                # (the call's entry stays, which holds the output)
                outcome[0] = False
                raise KeyboardInterrupt('at work')
            fails(self.own_fail)
        held.pop(id(outcome), None)
        outcome[0] = True

    def asks(self, who, box, keep, kept, outcome, reqs, handle, offers, fails):
        # As lender.h and the library: whether the read ran in a block of the lender's
        if sys.is_finalizing() or threading.get_ident() != threading.main_thread().ident:
            return False
        outs, asked, main, now = keep, [0, 0, 0, 0, 0.0, 0.0, None, False, False, self.long, self.late], threading.get_ident(), current.context
        # (the output's: the primary one of its device, where the program did not make another. made: the process's, not a thread's)
        device, made = outs[0].device, current.made
        context = memory.get(reqs[0][2]) or (device.index if hasattr(device, 'index') else device.id) + 1

        def on_library_thread(f):
            def g():
                current.made = made
                current.set_context(context)
                mode = relax()
                try:
                    return f()
                except Exception as e:
                    asked[6], asked[8] = f'{type(e).__name__}: {e}', isinstance(e, (TypeError, AttributeError, NameError, LookupError))
                finally:
                    restore(mode)
            return on_another(g)

        def give(state, reason):
            asked[0:2] = [state, reason]
            self.goes_back()
            for _ in range(2):
                if box:
                    on_library_thread(lambda: who[1](box, state, reason))
            if box:
                asked[7] = asked[8] = True
                kept.extend(box)
                del box[:]
        def alone(question):
            return question is None or at_rest(question, main)

        def ask(offers, rest, look=0):
            self.asked += 1
            return on_library_thread(lambda: who[0](box, keep, handle, context, now, tuple((n, 1, self.ms) for n in offers), 0, rest, look, main, self.still, alone))

        def bare():
            # (a new thread: no context is current on it)
            current.made = made
            current.set_context(0)

        def block_at(k, ptr):
            A = world.A if ptr in world.A.used else world.B
            assert ptr in A.used and A.used[ptr].n >= offers[k - 1], "the block is not the allocator's"
            self.step(36, offers[k - 1])

        def in_it(k, ptr):
            block_at(k, ptr)
            f = self.fail
            state[:] = (3, 0) if f is None or isinstance(f, BaseException) else (2, 2) if 'not on the GPU' in f else (2, 3) if 'Not enough' in f else (5, 0) if 'may still' in f else (4, 0)
        collects, state = gc.get_threshold(), []
        gc.set_threshold(0)
        try:
            if self.looks:
                before, answers = world.A.state(), set()
                for _ in range(self.looks):
                    answers.add(ask(offers, 1, 1))
                    assert not box, 'a look left something out'
                self.looked = answers, before == world.A.state(), len(world.A.used), len(wr._idle_notes)
            del wr_served[:]
            got = ask(offers, self.rest)
            assert (got == -1) == bool(wr_served), 'the bytes of a piece are told with the answer -1, and only with it'
            if got == -1:
                # (the library reads the part's bytes, and asks once more, for what will serve)
                assert not box, 'a block is left as nothing is lent'
                self.served.append(wr_served.pop())
                offers = [n for n in offers if n <= self.served[-1]][:1]
                got = ask(offers, 0)
                assert got != -1 and not wr_served, 'a second answer -1'
            if callable(got):
                self.kept.append(keeper(got, box, in_it, lambda: state[0], main, bare))
                if box:
                    on_library_thread(lambda: who[1](box, *(state or (2, 8))))
                assert not box, 'a block is left'
                asked[0:2] = state or (1, 0)
                if state and state[0] == 3 and self.fail is None:
                    return True
                if state and isinstance(self.fail, BaseException):
                    raise type(self.fail)(*self.fail.args)
                if not state or state[0] == 2:
                    return False
                self.reached = True
                fails(self.fail)
            if not got or got == -2:
                if box:
                    give(2, 8)
                asked[0:2] = [1, 13 if got else 0]
                return False
            k, ((ptr, nbytes),) = got
            assert nbytes == offers[k - 1]
            block_at(k, ptr)
            if self.fail is None:
                give(3, 0)
                return True
            if isinstance(self.fail, BaseException):
                give(3, 0)
                raise type(self.fail)(*self.fail.args)
            if 'not on the GPU' in self.fail or 'Not enough' in self.fail:
                # (of no use to it: it goes on by itself)
                give(2, 2 if 'not on' in self.fail else 3)
                return False
            self.reached = True
            give(5 if 'may still' in self.fail else 4, 0)
            fails(self.fail)
        finally:
            gc.set_threshold(*collects)
            outcome[4] = tuple(asked)


would_serve, wr_served = wr.pybind11_gpu_would_serve, []
wr.pybind11_gpu_would_serve = wr_served.append


def new(free, need, value=None, cls=Allocator):
    # (a program's start: its device, PyTorch's allocator, the library and the wrapper's memory of all calls before)
    dev = Device(free)
    world.B = Allocator(Device(6144 * M, 500))
    world.B.free(world.B.malloc(6144 * M))
    world.relaxed = []
    world.A, world.asks, world.node, world.history, world.capturing, world.elsewhere = cls(dev), [], None, False, None, False
    world.settings, world.slow, world.expandable, world.hit, world.uncached = plain, 0, False, False, None
    pool.A, pool.limit = world.A, 0
    lib = wr.pybind11_read_tiff_gpu = Library(dev, need)
    wr.pybind11_gpu_set_aside_on = lambda device: lib.set_aside
    if value is None:
        os.environ.pop('CPPTIFF_GPU_LEND', None)
    else:
        os.environ['CPPTIFF_GPU_LEND'] = value
    wr._lend_off = None
    wr._idle_off.clear()
    wr._idle_shut.clear()
    wr._idle_keeps, wr._idle_given_up = True, False
    del wr._idle_notes[:], wr._idle_strange[:]
    wr._lend_lost.clear()
    wr._lend_unlendable.clear()
    wr._lend_torch_native.clear()
    del wr._lend_kept[:], wr._kept_after_lost_work[:]
    return dev, world.A, lib


def read(out, stream=None):
    # The binding's calls of one read, and its error
    lib = wr.pybind11_read_tiff_gpu
    del lib.calls[:], lib.out[:], world.asks[:]
    try:
        wr._read_gpu([('a.tif', [], out)], 'C', 1, stream)
        return list(lib.calls), ''
    except (RuntimeError, KeyboardInterrupt) as e:
        return list(lib.calls), f'{type(e).__name__}: {e}'


bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print('ok  ' if ok else 'FAIL', what, flush=True)


def idle(A, *sizes):
    # (pieces of these sizes left idle: tensors made and deleted)
    for b in [A.malloc(n) for n in sizes]:
        A.free(b)


def last_read(out):
    # (what it did, in one line: whether Python's last garbage collection has begun, the binding's calls, blocks left out and the time)
    begun = time.monotonic()
    calls, error = read(out)
    os.write(1, f'ending {sys.is_finalizing()}, lend {[c[0] for c in calls]}, blocks left {len(world.A.used) - len(world.held)}, '
                f'{"at once" if time.monotonic() - begun < 10 else "after a wait"}{error and ", " + error}\n'.encode())


class Last:
    # An object of the program's that reads a file as it goes
    def __init__(self, out):
        self.out = out

    def __del__(self):
        last_read(self.out)


class Reports(Library):
    # (what a read needed told too, so that the next ones of its kind are lent it)
    def __call__(self, *args, **kw):
        super().__call__(*args, **kw)
        args[4][0][1] = self.need


def as_python_ends(how, value, name):
    # A program whose last read is made as Python ends. how: 'exit', in an exit function; 'garbage', by the finalizer of an object in a
    # reference cycle that it let go; 'line', the same, while a call of a daemon thread has the memory; 'local', by the finalizer of an
    # object in such a thread's own storage
    wr._now = time.perf_counter
    dev, A, lib = new(1088 * M, 600 * M, None if value == 'unset' else value)
    idle(A, 1024 * M)
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    out, inside = (Tensor if name == 'PyTorch' else Array)(), threading.Event()
    if how in ('line', 'local'):
        def stays():
            world.held.extend(world.A.used)
            lib.meanwhile.clear()
            inside.set()
            time.sleep(1000)
        lib.__class__ = Reports
        read(out)

        def other(own):
            own.last = Last(out) if how == 'local' else None
            read((Tensor if name == 'PyTorch' else Array)())
        lib.meanwhile.update({0: stays})
        threading.Thread(target=other, args=(threading.local(),), daemon=True).start()
        inside.wait(30)
    # (no collection before Python's last one)
    gc.collect()
    gc.disable()
    atexit.register(gc.enable)
    if how == 'exit':
        atexit.register(last_read, out)
    elif how in ('garbage', 'line'):
        last = Last(out)
        last.me = last
if sys.argv[1:2] == ['end']:
    as_python_ends(*sys.argv[2:])
    sys.exit()

# 10 (first: these are processes of their own)
borrowed, not_borrowed = 'ending False, lend [16, 36], blocks left 0, at once', 'ending True, lend [16, -1], blocks left 0, at once'
for how, value, name, want in (('exit', 'unset', 'PyTorch', borrowed), ('exit', 'unset', 'CuPy', borrowed),
                               ('garbage', 'unset', 'PyTorch', not_borrowed), ('garbage', 'unset', 'CuPy', not_borrowed),
                               ('garbage', '0', 'PyTorch', 'ending True, lend [-1], blocks left 0, at once'),
                               ('garbage', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once'),
                               ('garbage', '1', 'CuPy', 'ending True, lend [0], blocks left 0, at once'),
                               ('line', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once'),
                               ('local', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once')):
    try:
        got = subprocess.run([sys.executable, os.path.abspath(__file__), 'end', how, value, name], capture_output=True, text=True, timeout=300)
        # (a free-threaded Python says once that it turns its GIL on for a module that does not declare it can do without)
        said = ''.join(line for line in got.stderr.splitlines(True) if 'RuntimeWarning: The global interpreter lock (GIL)' not in line)
        got = f'exit code {got.returncode}, {got.stdout.strip()}{said[-600:]}'
    except subprocess.TimeoutExpired as e:
        got = f'still there after {e.timeout} s'
    check(got == f'exit code 0, {want}', f'10 {name}, CPPTIFF_GPU_LEND {value}, {how}: {got}')

for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    # 1
    dev, A, lib = new(4096 * M, 600 * M)
    idle(A, 2048 * M)
    del world.asks[:]
    got = [read(out) for _ in range(2)]
    check(got == [([(16, 0)], '')] * 2 and not world.asks, f'1 {name}, a read with room: {got}, asked {world.asks}')
    # 2
    for need, pieces in ((600 * M, (2048 * M,)), (2474 * M, (2048 * M,)), (600 * M + 5, (100 * M, 656 * M, 656 * M)), (1200 * M, (100 * M, 658 * M, 30 * M)), (300 * M, (290 * M,))):
        dev, A, lib = new(sum(pieces) + 24 * M + 40 * M, need)
        idle(A, *pieces)
        before, asked = A.state(), dev.asked
        got = [read(out) for _ in range(2)]
        sizes = [c[1] for g in got for c in g[0] if c[0] == 36]
        # (the first of its offers that the largest piece holds)
        want = next(n for n in lib.offers(dev.free) if n <= max(pieces))
        near = all(s == want for s in sizes)
        check(all(e == '' for _, e in got) and [c[0] for g in got for c in g[0]] == [16, 36] * 2 and near and A.state() == before and dev.asked == asked and
              not A.emptied, f'2 {name}, {need / M:.0f} MiB needed, {dev.free >> 20} free, idle {[p >> 20 for p in pieces]}: {got}, the device asked '
              f'{dev.asked - asked} times, blocks out {len(A.used)}, its pieces and the device\'s free memory {"as before" if A.state() == before else "CHANGED"}')
    # 2: an idle piece that the library says is not worth borrowing, and one that just is (lib.worth)
    got, err = [], io.StringIO()
    for piece in (300, 402):
        dev, A, lib = new((piece + 64) * M, 600 * M)
        idle(A, piece * M)
        lib.worth = 400 * M
        os.environ['CPPTIFF_GPU_PROFILE'] = '1'
        with contextlib.redirect_stderr(err):
            got.append(read(out))
        del os.environ['CPPTIFF_GPU_PROFILE']
    check([c[0] for c in got[0][0]] == [16, -1] and [c[0] for c in got[1][0]] == [16, 36] and got[1][0][-1][1] >= 400 * M and not A.used and
          'is not worth borrowing' in err.getvalue().splitlines()[0], f'2 {name}, worth borrowing from 400 MiB, 300 idle, then 402: {got}, {err.getvalue()!r}')
    # 2: worth borrowing from more than the read needs: a piece that holds the need is borrowed
    dev, A, lib = new(666 * M, 600 * M)
    idle(A, 602 * M)
    lib.worth = 640 * M
    got = read(out)
    check([c[0] for c in got[0]] == [16, 36] and not A.used, f'2 {name}, 600 MiB needed, said to be worth borrowing from 640, 602 idle: {got}')
    # 2: a short read that the library finishes by itself, asking nobody: made once, no allocator asked, and the next short read asks
    dev, A, lib = new((300 + 64) * M, 600 * M)
    idle(A, 300 * M)
    asked, before, got, asks = dev.asked, A.state(), [], []
    for lib.itself in (True, True):
        got.append(read(out))
        asks += world.asks
    same = A.state() == before and dev.asked == asked and not A.used and not asks
    lib.itself = False
    got.append(read(out))
    check([[c[0] for c in g[0]] for g in got] == [[16]] * 2 + [[16, 36]] and all(e == '' for _, e in got) and same,
          f'2 {name}, short reads that the library finishes by itself, 300 MiB idle, then one it does not: {got}')
    # 2: from this library nothing is to be borrowed (_IDLE_FROM): the read goes as with 0, and its allocator is not asked
    dev, A, lib = new((300 + 64) * M, 600 * M)
    idle(A, 300 * M)
    asked, before, wr._IDLE_FROM = dev.asked, A.state()[1:], ('cupy' if name == 'PyTorch' else 'torch',)
    got = read(out)
    wr._IDLE_FROM = ('torch', 'cupy')
    check([c[0] for c in got[0]] == [-1] and got[1] == '' and A.state()[1:] == before and dev.asked == asked and not A.used,
          f'2 {name}, switched off for it, 300 MiB idle: {got}, the device asked {dev.asked - asked} times')
    # 5
    dev, A, lib = new(600 * M + 64 * M, 2000 * M)
    idle(A, 300 * M, 300 * M)
    if name == 'CuPy':
        # (whose pool is asked only for what it says is idle in all, more than its largest piece)
        lib.need, lib.worth = 540 * M, 400 * M
    world.elsewhere, err = True, io.StringIO()
    got, behind = [], []
    with contextlib.redirect_stderr(err):
        for _ in range(3):
            got.append(read(out))
            # (blocks out as the read without one begins)
            behind.append([o[0] for c, o in zip(lib.calls, lib.out) if c[0] == -1])
    said = err.getvalue()
    check(all(e == '' for _, e in got) and not A.used and said.count('\n') == 1 and f'no longer borrow idle memory from {name}' in said and not world.asks and
          all(c[0] != 36 for g in got for c in g[0]) and all(b and not any(b) for b in behind),
          f'5 {name}, a block from elsewhere: {[[c[0] for c in g[0]] for g in got]}, blocks out {len(A.used)}, as the read without one began {behind}, said {said!r}')
    # 7
    for fail, kept in (('GPU: the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (1 s); its work may still write into out', True),
                       ('GPU: nvCOMP could not decompress strip 3', False), (KeyboardInterrupt('now'), False)):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        before = A.state()
        lib.fail, lib.set_aside = fail, 1
        got = read(out)
        out_now = len(A.used)
        paused = read(out)[0] if kept else []
        lib.fail, lib.set_aside = None, 0
        read(out)
        check((str(fail) in got[1]) and out_now == int(kept) and all(c[0] != 36 for c in paused) and bool(paused) == kept and A.state()[1:] == before[1:],
              f'7 {name}, {str(fail)[:40]!r}: blocks out {out_now}, meanwhile {paused}, then {"as before" if A.state()[1:] == before[1:] else "CHANGED"}')
    # 7: the block given back before the read without it; an output that the library does not take a block for; an exception kept
    for fail, again in (('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part)', [16, 36, -1]),
                        ('GPU: the memory passed is not on the GPU of this read (GpuTiffScratch)', [-1])):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        lib.fail = fail
        got = read(out)
        blocks = list(lib.out)
        # (the next one asks again, but where the library took no block for such an output)
        second = [c[0] for c in read(out)[0]]
        check([c[0] for c in got[0]] == [16, 36, -1] and not got[1] and [b[0] for b in blocks] == [0, 1, 0] and second == again and not A.used,
              f'7 {name}, a block of no use ({fail[5:40]}): {[c[0] for c in got[0]]}, blocks out {[b[0] for b in blocks]}, then {second}')
    for fail in (KeyboardInterrupt('now'), TimeoutError('late'), 'GPU: nvCOMP could not decompress strip 3'):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        lib.fail, keep = fail, None
        try:
            wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
        except BaseException as e:
            keep = e
        check(keep is not None and not A.used and gc.isenabled(), f'7 {name}, {type(keep).__name__} kept by the program: {len(A.used)} blocks out')
    keep = None
    for on in (True, False):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        gc.enable() if on else gc.disable()
        got, after = read(out), gc.isenabled()
        gc.enable()
        check([c[0] for c in got[0]] == [16, 36] and [b for b in lib.out if b[0]] == [(1, False, 0)] and after == on and not world.relaxed,
              f'7 {name}, garbage collection {"on" if on else "off"}: {lib.out}, {"on" if after else "off"} afterwards')

    class Err(io.StringIO):
        out = []

        def write(self, text):
            Err.out.append(len(world.A.used))
            return super().write(text)

    class Full:
        # (a disk that is full, a terminal that is gone)
        def write(self, text):
            Err.out.append(len(world.A.used))
            raise OSError(28, 'No space left on device')

        flush = write

    class NoFlush:
        def write(self, text):
            Err.out.append(len(world.A.used))
    for what, err in (('replaced', Err()), ('closed', Err()), ('full', Full()), ('simple', NoFlush())):
        for off in (False, True):
            # (off: the line that says that nothing is borrowed any more, see 5, else that of CPPTIFF_GPU_PROFILE)
            dev, A, lib = new(664 * M, 2000 * M) if off else new(1088 * M, 600 * M)
            idle(A, *((300 * M, 300 * M) if off else (1024 * M,)))
            Err.out[:] = []
            if off and name == 'CuPy':
                lib.need, lib.worth = 540 * M, 400 * M
            if off:
                world.elsewhere = True
            else:
                os.environ['CPPTIFF_GPU_PROFILE'] = '1'
            if what == 'closed':
                err.close()
            with contextlib.redirect_stderr(err):
                got = read(out)
            os.environ.pop('CPPTIFF_GPU_PROFILE', None)
            check([c[0] for c in got[0]] == [16, -1 if off else 36] and not got[1] and not any(Err.out) and not A.used and gc.isenabled() and
                  (what != 'replaced' or ('no longer borrow' if off else 'borrowed 600 MiB') in err.getvalue()),
                  f'7 {name}, its line {"on no more borrowing " if off else ""}on a {what} stderr: {got}, blocks out as it is written {sorted(set(Err.out))}')
    # 8
    for value in ('0', 'off', 'false', '01'):
        dev, A, lib = new(1088 * M, 600 * M, value)
        idle(A, 1024 * M)
        del world.asks[:]
        got = read(out)
        check(got == ([(-1, 0)], '') and not world.asks, f'8 {name}, CPPTIFF_GPU_LEND={value}: {got}, asked {world.asks}')
    for mb, lend in (('0', None), ('128', None), ('128', ''), ('', None), ('128', '1')):
        os.environ['CPPTIFF_GPU_KEEP_MB'] = mb
        dev, A, lib = new(1088 * M, 600 * M, lend)
        idle(A, 1024 * M)
        del world.asks[:]
        got = read(out)
        del os.environ['CPPTIFF_GPU_KEEP_MB']
        check(not got[1] and [c[0] for c in got[0]] == ([0] if lend == '1' else [16, 36]) and bool(world.asks) == (lend != '1'),
              f'8 {name}, CPPTIFF_GPU_KEEP_MB={mb!r}, CPPTIFF_GPU_LEND {lend!r}: {got}, asked {world.asks}')

# 4
def forbidden(what, setup, out=Tensor, calls=(16, -1), stream=None, warned=0, pieces=(1024 * M,)):
    # (calls: see Library; a lender is given where nothing on the calling thread forbids it. warned: how many warnings)
    # (a read before learns where the program's threads stand: the next one knows)
    dev, A, lib = new(sum(pieces) + 64 * M, 600 * M)
    idle(A, *pieces)
    before, err = A.state(), io.StringIO()
    undo = setup() or (lambda: None)
    try:
        with contextlib.redirect_stderr(err), warnings.catch_warnings(record=True) as said:
            warnings.simplefilter('always')
            got = read(out(), stream)
            if -1 in [k for ks in lib.kept for k in ks]:
                got = read(out(), stream)
    finally:
        undo()
    check(got[1] == '' and len(said) == warned and [c[0] for c in got[0]] == list(calls) and not err.getvalue() and A.state()[1:] == before[1:], f"4 {what}: {[c[0] for c in got[0]]} {err.getvalue()}")


def with_thread(make):
    def setup():
        go = threading.Event()
        t = make(go)
        t.daemon = True
        t.start()
        # (without the GIL start() can return before the thread is in threading's own list, and cpptiff borrows beside no thread that is not)
        until = time.monotonic() + 5
        while t.ident not in threading._active and time.monotonic() < until:
            time.sleep(0.001)

        def undo():
            go.set()
            t.join(5)
        return undo
    return setup


class TMonitor(threading.Thread):
    __module__ = 'tqdm._monitor'

    def __init__(self, go):
        super().__init__()
        self.go = go

    def run(self):
        self.go.wait(5)


class _AsyncWriterThread(TMonitor):
    __module__ = 'tensorboard.summary.writer.event_file_writer'


class Mine(TMonitor):
    __module__ = 'mine'


def env(name, value):
    def setup():
        os.environ[name] = value
        return lambda: os.environ.pop(name)
    return setup


def put(where, name, value):
    if where is sys.modules:
        return lambda: (where.__setitem__(name, value), lambda: where.pop(name))[1]

    def setup():
        was = getattr(where, name)
        setattr(where, name, value)
        return lambda: setattr(where, name, was)
    return setup


def both(a, b):
    def setup():
        u, v = a(), b()
        return lambda: (u(), v())
    return setup


def compiled():
    # (what it compiled runs in a function of its module)
    global read
    name, plain_read = 'torch._inductor.cudagraph_trees', read
    module = sys.modules[name] = types.ModuleType(name)
    exec('def run(f, *a):\n    return f(*a)\n', module.__dict__)
    read = lambda *a: module.run(plain_read, *a)

    def undo():
        global read
        read = plain_read
        del sys.modules[name]
    return undo


def hidden_thread():
    undo = with_thread(lambda go: threading.Thread(target=go.wait, args=(5,)))()
    shown = put(threading, 'enumerate', lambda: [threading.main_thread()])()
    return lambda: (shown(), undo())


def native_thread():
    go, up, thread = threading.Event(), threading.Event(), ctypes.c_ulong()
    callback = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda p: (up.set(), go.wait(5), None)[2])
    lib = ctypes.CDLL(None)
    lib.pthread_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    assert lib.pthread_create(ctypes.byref(thread), None, ctypes.cast(callback, ctypes.c_void_p), None) == 0
    up.wait(5)
    assert _thread._count() == 0
    return lambda: (go.set(), lib.pthread_join(thread, None), callback)


def handler(number, f):
    return lambda: (lambda was: lambda: signal.signal(number, was))(signal.signal(number, f))


def raw_thread():
    go, up = threading.Event(), threading.Event()
    _thread.start_new_thread(lambda: (up.set(), go.wait(5)), ())
    up.wait(5)

    def undo():
        go.set()
        while _thread._count():
            time.sleep(0.001)
    return undo


forbidden('nothing in the way', lambda: None, calls=(16, 36))


def first_question(name, out, beside):
    # (the same where the wrapper has not asked the driver anything yet, as in a program whose reads have all had room: neither an import nor the lookup of the driver's
    # library comes on the library's thread)
    import builtins
    import ctypes
    here, found, was = threading.get_ident(), [], (wr._gpu_driver, list(wr._gpu_cuda), builtins.__import__, ctypes.CDLL)
    driver = was[0]()
    # (one for all threads here, where the stand-in is made at every use: what a thread keeps is its own)
    driver.cuDevicePrimaryCtxRelease = lambda d: current.kept.remove(d)

    def told(f, only=None):
        def g(what, *a, **k):
            if threading.get_ident() != here and (only is None or what == only):
                found.append(what)
            return driver if what == only else f(what, *a, **k)
        return g

    def setup():
        undo = with_thread(Mine)() if beside else lambda: None
        wr._gpu_driver, wr._gpu_cuda[:], builtins.__import__, ctypes.CDLL = driver_itself, [], told(was[2]), told(was[3], 'libcuda.so.1')

        def back():
            wr._gpu_driver, wr._gpu_cuda[:], builtins.__import__, ctypes.CDLL = was
            undo()
        return back
    what = f"the process's first question of {name}{', beside a thread' if beside else ''}"
    forbidden(what, setup, out, (16, 36))
    check(not found, f"4 {what}: looked up on the library's thread {found}")


for beside in (False, True):
    first_question('PyTorch', Tensor, beside)
    first_question('CuPy', Array, beside)


def contexts(now, of):
    # (now: the thread's CUDA context; of: the one that the outputs and what is borrowed are in, 0 where the driver names none)
    def setup():
        if of:
            memory[1 << 30] = of
        current.set_context(now)

        def undo():
            current.set_context(1)
            memory.pop(1 << 30, None)
        return undo
    return setup


# (OWN and 2 * OWN: contexts of the program's own on GPU 0; 1 its primary one; 2 GPU 1's)
for now, of, lends in ((1, 1, True), (OWN, OWN, False), (0, 1, True), (0, 0, True), (1, 0, True), (2, 1, True),
                       (OWN, 1, False), (OWN, 0, False), (1, OWN, False), (0, OWN, False), (2, OWN, False), (OWN, 2 * OWN, False)):
    for k in (Tensor, Array):
        what = f'context {now} current, the output in {of}, {k.__name__}'
        forbidden(what, contexts(now, of), k, (16, 36 if lends else -1))
        # (CPPTIFF_GPU_LEND=1: a kind of read that is lent a block, by its fourth one)
        dev, A, lib = new(1088 * M, 600 * M, '1')
        lib = wr.pybind11_read_tiff_gpu = Reports(dev, 600 * M)
        idle(A, 1024 * M)
        out = k()
        for _ in range(3):
            read(out)
        undo = contexts(now, of)()
        try:
            got = read(out)
        finally:
            undo()
        check(not got[1] and [c[0] in (-1, 0) and not c[1] for c in got[0]] == [not lends] and bool(world.asks) == lends and not A.used,
              f'4 {what}, CPPTIFF_GPU_LEND=1: {got}, asked {world.asks}')
forbidden("tqdm's monitor", with_thread(TMonitor), calls=(16, 36))
forbidden("TensorBoard's writer", with_thread(_AsyncWriterThread), calls=(16, 36))
forbidden('a thread of a class of the same name, which waits', with_thread(Mine), calls=(16, 36))
forbidden('any other thread that waits', with_thread(lambda go: threading.Thread(target=go.wait, args=(5,))), calls=(16, 36))
forbidden('a thread not made with threading', raw_thread)
forbidden('a thread hidden from threading.enumerate, as a debugger hides its, which waits', hidden_thread, calls=(16, 36))
if sys.platform != 'win32':
    forbidden('a thread of C++ code in a Python callback', native_thread)
# (whose code a keeper keeps from running)
forbidden('PyQt5 loaded', put(sys.modules, 'PyQt5', types.ModuleType('PyQt5')), calls=(16, 36))
forbidden('gevent loaded', put(sys.modules, 'gevent', types.ModuleType('gevent')), calls=(16, 36))
def sibling(says):
    # (cpp-zarr's wrapper, some of whose GPU work may still run, or not)
    def setup():
        had = sys.modules.get('cppzarr.cppzarrwrappers')
        sys.modules['cppzarr.cppzarrwrappers'] = types.SimpleNamespace(_gpu_lost_work=lambda device=None: says)
        return lambda: sys.modules.pop('cppzarr.cppzarrwrappers') if had is None else sys.modules.update({'cppzarr.cppzarrwrappers': had})
    return setup


forbidden('GPU work of a cpp-zarr call that may still run', sibling(True), calls=(-1,))
forbidden('a trace function', lambda: (sys.settrace(lambda *a: None), lambda: sys.settrace(None))[1], calls=(16, 36))
forbidden('a profile function', lambda: (sys.setprofile(lambda *a: None), lambda: sys.setprofile(None))[1], calls=(16, 36))
if hasattr(sys, 'monitoring'):
    forbidden('a tool of sys.monitoring', lambda: (sys.monitoring.use_tool_id(4, 'a tool'), lambda: sys.monitoring.free_tool_id(4))[1], calls=(16, -1))
forbidden('a signal handler', handler(signal.SIGTERM, lambda *a: None), calls=(16, 36))
forbidden('a handler for Ctrl+C', handler(signal.SIGINT, lambda *a: None), calls=(16, 36))
forbidden('a read on another stream than the current one, which is being captured', put(world, 'capturing', 0), calls=(-1,), stream=OTHER)
forbidden('the same, CuPy', put(world, 'capturing', 0), Array, (-1,), OTHER)
for h in (0, 1, 2, 77):
    forbidden(f'a CuPy read on stream {h}', lambda: None, Array, (16, 36 if h < 2 else -1), h)
forbidden('another allocator', put(world, 'backend', 'cudaMallocAsync'), calls=(16, -1))
forbidden("another allocator of CuPy's", put(cupy.cuda, 'get_allocator', lambda: print), Array, (16, -1))
forbidden('inside backward()', put(world, 'node', object()), calls=(-1,))
forbidden("a PyTorch that cannot say so", put(torch, '_C', types.SimpleNamespace()), warned=1)
forbidden('a memory history', put(world, 'history', True), calls=(16, -1))
forbidden('max_split_size_mb in force', put(world, 'settings', dict(plain, max_split_size=128 * M)), calls=(16, -1))
forbidden('roundup_power2_divisions in force', put(world, 'settings', dict(plain, roundup_power2_divisions={1: 0, 64 * M: 4})), calls=(16, -1))
forbidden('max_split_size_mb set, and taken back since', env('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128'), calls=(16, 36))
forbidden('settings not known, max_split_size_mb set', both(put(world, 'settings', None), env('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')),
          calls=(16, -1))
forbidden('settings not known, roundup_power2_divisions set', both(put(world, 'settings', None), env('PYTORCH_ALLOC_CONF', 'roundup_power2_divisions:4')),
          calls=(16, -1))
forbidden('expandable segments', both(put(world, 'expandable', True), put(world, 'settings', dict(plain, expandable_segments=True))), calls=(16, 36))
forbidden('inside use_mem_pool, PyTorch 2.8 and later', put(world, 'pool', threading.get_ident()), calls=(16, 36))


class Pooled:
    # PyTorch 2.5 to 2.7: reads, each with the binding's calls wanted, and what the program does between them
    def __init__(self, what, free=1088 * M, held=1024 * M):
        self.what, self.lib, self.got = what, new(free, 600 * M)[2], []
        if held:
            idle(world.A, held)
        self.before, self.inside = world.A.state()[1:], None
        torch._C._MemPoolContext = Binding
        vars(wr._idle_pools).update(refs=None, of=None, free=None)

    def read(self, *calls):
        got = read(Tensor())
        if -1 in [k for ks in self.lib.kept for k in ks]:
            # (a read before learns where the program's threads stand: the next one knows)
            del self.lib.kept[:]
            got = read(Tensor())
        self.got.append(([c[0] for c in got[0]], list(calls), got[1]))
        return self

    def open(self):
        # (a thread opens a pool, and waits inside)
        up, self.go = threading.Event(), threading.Event()

        def run():
            with use_mem_pool(object()):
                up.set()
                self.go.wait(20)
        self.inside = threading.Thread(target=run, daemon=True)
        self.inside.start()
        up.wait(5)
        return self

    def late(self):
        # (a thread calls the class, and waits before it has the pool to call it with; made: it goes on, and waits inside)
        up, self.makes, self.there, self.go = [threading.Event() for _ in range(4)]

        def pool():
            up.set()
            self.makes.wait(20)
            return object()

        def run():
            it = torch.cuda.memory.MemPoolContext(pool())  # noqa: F841
            Binding.opened += 1
            self.there.set()
            self.go.wait(20)
            Binding.opened -= 1
        self.inside = threading.Thread(target=run, daemon=True)
        self.inside.start()
        up.wait(5)
        return self

    def made(self):
        self.makes.set()
        self.there.wait(5)
        return self

    def close(self):
        self.go.set()
        self.inside.join(5)
        self.inside = None
        return self

    def end(self):
        if self.inside is not None:
            self.close()
        del torch._C._MemPoolContext
        check(all(got == want and not error for got, want, error in self.got) and world.A.state()[1:] == self.before and not wr._idle_off,
              f"4 use_mem_pool, PyTorch 2.5 to 2.7, {self.what}: {[got for got, _, _ in self.got]} (wanted {[want for _, want, _ in self.got]}), "
              f'PyTorch\'s memory {"as it was" if world.A.state()[1:] == self.before else "CHANGED"}, off: {bool(wr._idle_off)}')


NOT, YES, ROOM = (16, -1), (16, 36), (16,)
abi = getattr(sys, 'abiflags', None)


def pooled(own=lambda: None):
    # Whether the library's thread takes a pool of the program's own to be open, nothing remembered. own: what the program does before, and has as long as it is asked
    torch._C._MemPoolContext, wr._idle_pools.free = Binding, None
    try:
        has = own()
        return wr._idle_other_pool(torch)
    finally:
        del torch._C._MemPoolContext
        has = None


def an_object():
    return torch.cuda.memory.MemPoolContext(object())


if 't' not in (abi or ''):
    Pooled('never used').read(*YES).read(*YES).end()
    t = Pooled('the reading thread inside, before the first read')
    with use_mem_pool(object()):
        t.read(*NOT).read(*NOT)
    t.read(*YES).end()
    t = Pooled('the reading thread inside later, and out again').read(*YES)
    with use_mem_pool(object()):
        t.read(*NOT)
    t.read(*YES).end()
    Pooled('another thread inside since before the first read').open().read(*NOT).read(*NOT).close().read(*YES).end()
    Pooled('another thread inside later').read(*YES).open().read(*NOT).read(*NOT).close().read(*YES).open().read(*NOT).close().read(*YES).end()
    Pooled('another thread inside for a while between two reads').read(*YES).open().close().read(*YES).end()
    # (no object yet, but its thread has the class in hand)
    Pooled('another thread about to make an object').read(*YES).late().read(*NOT).read(*NOT).made().read(*NOT).close().read(*YES).end()
    Pooled('reads with room', 4096 * M, 0).read(*ROOM).read(*ROOM).end()
    # (the class by a name of the program's own, wherever that is: nothing, as long as it is there)
    t, names = Pooled('the class by a name of its own').read(*YES), [torch.cuda.memory.MemPoolContext]
    t.read(*NOT).read(*NOT).open().read(*NOT).close().read(*NOT)
    names.clear()
    t.read(*YES).end()
    t = Pooled("the class in a local variable of a function's")

    def by_a_local():
        it = torch.cuda.memory.MemPoolContext  # noqa: F841
        t.read(*NOT).read(*NOT)
    by_a_local()
    t.read(*YES).end()

    class Own(torch.cuda.memory.MemPoolContext):
        pass
    t = Pooled('a class of its own made from it').read(*NOT).read(*NOT)
    del Own
    gc.collect()
    t.read(*YES).end()
    # (another class in its place, as after a reload: nothing any more, as a pool of the old one's would not be seen. With two references of the program's in place of PyTorch's
    # two names, the old one has as many as the new one has in PyTorch's places)
    t, names = Pooled('another class in its place').read(*YES), [torch.cuda.memory.MemPoolContext] * 2
    pytorchs_class()
    t.read(*NOT).read(*NOT).open().read(*NOT).close().read(*NOT).end()
    torch.cuda.MemPoolContext = torch.cuda.memory.MemPoolContext = names.pop()
    names.clear()
    # (what gc.freeze() sets aside is seen all the same)
    t = Pooled('another thread inside, and gc.freeze()').open()
    gc.freeze()
    t.read(*NOT).read(*NOT).close().read(*YES)
    gc.unfreeze()
    t.read(*YES).end()

    # (whatever holds the object, the class has one more reference)
    class Slot:
        __slots__ = ('it',)

        def __init__(self):
            self.it = an_object()

    def in_a_frame():
        def frames():
            it = an_object()  # noqa: F841
            yield
        g = frames()
        next(g)
        return g

    def on_a_thread():
        up, go = threading.Event(), threading.Event()

        def run():
            it = an_object()  # noqa: F841
            up.set()
            go.wait(20)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        up.wait(5)
        return types.SimpleNamespace(t=t, go=go)

    def twice(inside):
        # (one namespace under both names of PyTorch's: the other one has the class no more)
        was, one = torch.cuda.memory, torch.cuda
        one.memory = one
        del was.MemPoolContext
        try:
            return pooled(an_object if inside else lambda: None)
        finally:
            one.memory, was.MemPoolContext = was, one.MemPoolContext

    def by_two_names(inside):
        torch.cuda.memory.Another = torch.cuda.memory.MemPoolContext
        try:
            return pooled(an_object if inside else lambda: None)
        finally:
            del torch.cuda.memory.Another

    def meanwhile():
        # (a pool that another thread opens while PyTorch's own references are counted)
        asked, has = gc.get_referents, []

        def opens(*what):
            if not has:
                has.append(an_object())
            return asked(*what)
        gc.get_referents = opens
        try:
            return pooled()
        finally:
            gc.get_referents = asked
            has.clear()

    def threads_object():
        held = on_a_thread()
        try:
            return pooled()
        finally:
            held.go.set()
            held.t.join(5)

    def traced(own):
        # (with a trace function Python before 3.13 has one more reference to each local variable)
        def traces(*a):
            return traces
        sys.settrace(traces)
        try:
            return pooled(own)
        finally:
            sys.settrace(None)

    kinds = {'an object in a container': lambda: pooled(lambda: [{'it': an_object()}]), 'in a slot': lambda: pooled(Slot), "in a generator's frame": lambda: pooled(in_a_frame),
             "in a local variable of a thread's": threads_object, 'on its own': lambda: pooled(an_object), 'three': lambda: pooled(lambda: [an_object() for _ in range(3)]),
             'with a trace function': lambda: traced(an_object), 'one module under both names': lambda: twice(True), 'two names in one module': lambda: by_two_names(True),
             'made while the places are counted': meanwhile}
    none = {'': pooled, 'with a trace function': lambda: traced(lambda: None), 'one module under both names': lambda: twice(False), 'two names in one module': lambda: by_two_names(False)}
    for what, f in kinds.items():
        got = [f(), pooled()]
        check(got == [True, False], f'4 use_mem_pool, {what}: a pool is open {got[0]}, after it {got[1]}')
    for what, f in none.items():
        got = f()
        check(got is False, f'4 use_mem_pool, no object, {what or "nothing else"}: a pool is open {got}')
    # (cpp-zarr asks the same way in the same process: neither may have a reference to the class that the other one finds)
    def in_turn(states, own=lambda: None):
        first, said = wr._idle_pools, []
        torch._C._MemPoolContext = Binding
        try:
            has = own()  # noqa: F841
            for wr._idle_pools in states * 2:
                said.append(wr._idle_other_pool(torch))
        finally:
            del torch._C._MemPoolContext
            wr._idle_pools = first
        return said

    def nothing_known():
        return types.SimpleNamespace(refs=None, of=None, free=None)

    def two_libraries():
        states = nothing_known(), nothing_known()
        said = [in_turn(states), in_turn(states, an_object), in_turn(states)]
        check(said == [[False] * 4, [True] * 4, [False] * 4], f'4 use_mem_pool, two libraries that ask in turn: a pool is open {said[0]}, with one open {said[1]}, after it {said[2]}')
    two_libraries()

    # (a class that has gone, as after a reload: the function goes on counting, as the keeper calls it in the middle of its question)
    def a_class_that_goes():
        first, state = [torch.cuda.memory.MemPoolContext], nothing_known()
        pytorchs_class()
        said = in_turn((state,))
        torch.cuda.MemPoolContext = torch.cuda.memory.MemPoolContext = first.pop()
        gc.collect()
        said += [state.of(), type(next(iter(state.refs, None), None)), *in_turn((state,)), pooled()]
        check(said == [False, False, None, int, True, True, False], f'4 use_mem_pool, a class that has gone: {said}')
    a_class_that_goes()

    # (one thread inside, while another one opens and closes pools)
    on, interval, held = [True], sys.getswitchinterval(), on_a_thread()

    def comes_and_goes():
        while on[0]:
            an_object()
    other = threading.Thread(target=comes_and_goes, daemon=True)
    sys.setswitchinterval(1e-4)
    other.start()
    until, n, wrong = time.monotonic() + 1, 0, 0
    while time.monotonic() < until or n < 1000:
        n, wrong = n + 1, wrong + (pooled() is not True)
    on[0] = False
    other.join()
    sys.setswitchinterval(interval)
    held.go.set()
    held.t.join(5)
    check(not wrong, f'4 use_mem_pool, a thread inside beside one that opens and closes pools: taken for none {wrong} times of {n}')

    # (Ctrl+C at each line of the question: the next answer is right)
    def cut(k):
        at = [0]

        def traces(frame, what, _):
            if what == 'line' and frame.f_code.co_filename == wr.__file__:
                at[0] += 1
                if at[0] == k:
                    sys.settrace(None)
                    raise KeyboardInterrupt
            return traces
        sys.settrace(traces)
        try:
            wr._idle_other_pool(torch)
        except KeyboardInterrupt:
            return True
        finally:
            sys.settrace(None)
        return False

    lines, wrong = [], []
    torch._C._MemPoolContext = Binding
    for inside in (False, True):
        held = on_a_thread() if inside else None
        for k in range(1, 1000):
            vars(wr._idle_pools).update(refs=None, of=None, free=None)
            came, got = cut(k), wr._idle_other_pool(torch)
            if got is not inside:
                wrong.append((inside, k, got))
            if not came:
                lines.append(k - 1)
                break
        if held:
            held.go.set()
            held.t.join(5)
    del torch._C._MemPoolContext
    check(not wrong and len(lines) == 2 and min(lines) > 20, f'4 use_mem_pool, Ctrl+C at each of {lines} lines of the question: {wrong[:4] or "then answered right"}')

    # (a pool that another thread opens once the piece has been chosen, and waits inside: what the keeper compares has changed)
    t, real_snapshot = Pooled('another thread that goes inside between the choice and the request').read(*YES), torch.cuda.memory._snapshot

    def opens():
        got = real_snapshot()
        if t.inside is None:
            t.open()
        return got
    with contextlib.ExitStack() as last:
        last.callback(with_thread(Mine)())
        t.read(*YES)
        torch.cuda.memory._snapshot = opens
        last.callback(setattr, torch.cuda.memory, '_snapshot', real_snapshot)
        t.read(*NOT)
    kept = [k for ks in t.lib.kept for k in ks]
    t.close().read(*YES).end()
    check(kept[-1:] == [-2] and -4 not in kept, f'4 use_mem_pool, the keeper there: {kept}')
    # (beside a thread, a pool that is open as the keeper takes its first numbers and left before it looks, and another one at the request)
    t, steps = Pooled('one pool left and another opened within a question').read(*YES), []
    real_snapshot, real_stats, real_history = torch.cuda.memory._snapshot, torch._C._cuda_memoryStats, torch._C._cuda_isHistoryEnabled

    def step(n, change):
        # (once each, in this order, and on the library's thread)
        if len(steps) == n and threading.current_thread() is not threading.main_thread():
            steps.append(('numbers', 'look', 'pieces')[n])
            change()

    def numbers(*a):
        step(0, t.open)
        return real_stats(*a)

    def look():
        step(1, t.close)
        return real_history()

    def pieces():
        got = real_snapshot()
        step(2, t.open)
        return got
    with contextlib.ExitStack() as last:
        last.callback(with_thread(Mine)())
        t.read(*YES)
        torch.cuda.memory._snapshot, torch._C._cuda_memoryStats, torch._C._cuda_isHistoryEnabled = pieces, numbers, look
        last.callback(setattr, torch.cuda.memory, '_snapshot', real_snapshot)
        last.callback(setattr, torch._C, '_cuda_memoryStats', real_stats)
        last.callback(setattr, torch._C, '_cuda_isHistoryEnabled', real_history)
        t.read(*NOT)
    check(steps == ['numbers', 'look', 'pieces'], f'4 use_mem_pool, one pool left and another opened within a question: what the row did: {steps}')
    t.close().read(*YES).end()


def imports_nothing(beside):
    # (nothing is imported on the library's thread: a program may have put a function of its own in place of __import__, one that takes a lock, and read while it holds that lock, as in
    # a module that reads as it is imported. There the lock is waited for up to 2 s, not for good)
    import builtins
    real, lock, here, found, stuck = builtins.__import__, threading.RLock(), threading.get_ident(), [], []

    def locking(name, *a, **k):
        if threading.get_ident() != here:
            found.append(name)
        got = lock.acquire(timeout=2)
        try:
            return real(name, *a, **k)
        finally:
            lock.release() if got else stuck.append(name)
    t = Pooled(f'nothing imported on the library\'s thread{", beside a thread" if beside else ""}')
    with contextlib.ExitStack() as last:
        if beside:
            last.callback(with_thread(Mine)())
            t.read(*YES)
        last.callback(setattr, builtins, '__import__', real)
        builtins.__import__ = locking
        for _ in range(3):
            # (each time as at a program's first question, where PyTorch's own references are counted)
            vars(wr._idle_pools).update(refs=None, of=None, free=None)
            with lock:
                t.read(*YES)
        counted = wr._idle_pools.free
    check(counted is not None and not found and not stuck, f'4 use_mem_pool{", beside a thread" if beside else ""}: imports on the library\'s thread {found}, waited for the lock in vain {stuck}, '
          f'references counted {counted}')
    t.end()


if 't' not in (abi or ''):
    imports_nothing(False)
    imports_nothing(True)
sys.abiflags = 't'
Pooled('a free-threaded Python').read(*NOT).read(*NOT).end()
check(Binding.asked == Binding.elsewhere == 0, f'4 use_mem_pool: active_pool() called {Binding.asked} times, {Binding.elsewhere} objects ended on another thread than their own')
if abi is None:
    del sys.abiflags
else:
    sys.abiflags = abi
forbidden("inside torch.compile's graphs", compiled, calls=(-1,))
forbidden('expandable segments, turned off since', put(world, 'expandable', True), calls=(16, -1))
# (beside another thread, with two pieces that hold the block)
mapped = both(both(put(world, 'expandable', True), put(world, 'settings', dict(plain, expandable_segments=True))), with_thread(Mine))
forbidden('expandable segments, two pieces that hold the block, beside a thread', mapped, calls=(16, 36), pieces=(1024 * M, 900 * M))
forbidden('settings not known, none set', put(world, 'settings', None), calls=(16, 36))
forbidden("a CuPy pool with a limit", put(pool, 'limit', 1 << 40), Array, (16, -1))
for managed in (False, True):
    # (get_allocator() as CuPy's: a method of the pool)
    other = MemoryPool(managed=managed)
    forbidden(f'a pool of the program\'s, {"of managed memory" if managed else "as CuPy makes it"}', both(put(cupy.cuda, 'get_allocator', lambda: other.malloc),
                                                                                                       lambda: (setattr(other, 'A', world.A), lambda: None)[1]), Array, (16, -1 if managed else 36))
forbidden("a CuPy pool with the caller's hook", lambda: (lambda h: (h.__enter__(), lambda: h.__exit__())[1])(type('H', (MemoryHook,), {'alloc_preprocess': lambda s, **k: None})()), Array, (16, 36))
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
got = []
t = threading.Thread(target=lambda: got.append(read(Tensor())))
t.start()
t.join()
check([c[0] for c in got[0][0]] == [-1] and not got[0][1], f'4 a read made on another thread: {got[0]}')
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
got = []
t = type('TMonitor', (threading.Thread,), {'__module__': 'tqdm._monitor', 'run': lambda self: got.append(read(Tensor()))})()
t.start()
t.join()
check([c[0] for c in got[0][0]] == [-1] and not got[0][1], f"4 a read made on tqdm's own thread: {got}")
for stream, where in ((1, 'A'), (OTHER, 'B')):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    B = world.B.state()
    got = read(Tensor(), stream)
    check([c[0] for c in got[0]] == [16, 36] and not got[1] and (lib.out[-1][0] == 1) == (where == 'A') and not A.used and world.B.state() == B,
          f"4 a read on stream {stream}: {got[0]}, from the memory of {'the default stream' if lib.out[-1][0] else 'that stream'}")
dev, A, lib = new(130 * M + 200 * M, 600 * M)
idle(A, 200 * M)
got = read(Tensor())
check([c[0] for c in got[0]] == [16, 36] and not got[1], f'4 200 MiB idle, 130 free: lent {got[0]}')
dev, A, lib = new(180 * M + 200 * M, 600 * M)
idle(A, 200 * M)
got = read(Tensor())
check([c[0] for c in got[0]] == [16, -1] and not got[1], f'4 200 MiB idle, 180 free, no quarter more: {got[0]}')

# (and what a look in CuPy's pool leaves: nothing that waits for a garbage collection)
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
out = Array()
gc.collect()
gc.disable()
got, gone = [c[0] for c in read(out)[0]], weakref.ref(out)
del out, lib.calls[:]
left = gc.collect()
gc.enable()
check(got == [16, 36] and gone() is None and not left, f"6 a read into a CuPy array that borrows: {got}, the array {'kept' if gone() else 'gone'} without a collection, which finds {left}")
# (a read with room: only who may lend is looked up, before the call, and no allocator is asked)
dev, A, lib = new(1088 * M, 600 * M)
wr._lend_env()
looks, were = [], {k: v for k, v in vars(wr).items() if k.startswith('_idle_') and callable(v)}
for k, v in were.items():
    setattr(wr, k, lambda *a, _k=k, _v=v: (looks.append(_k), _v(*a))[1])
got = [read(Tensor()) for _ in range(2)]
quiet = list(looks)
idle(A, 1088 * M - lib.own)
lib.need = 1500 * M
got.append(read(Tensor()))
vars(wr).update(were)
check(set(quiet) <= {'_idle_lender', '_idle_traced'} and '_idle_alone' in looks and [[c[0] for c in g[0]] for g in got] == [[16], [16], [16, -1]] and not any(g[1] for g in got),
      f'6 a read with room looks at {quiet}, a short one at {len(looks)} things')

# 12: beside other Python threads. The look at them, and the lock of Python's that is kept meanwhile, are stand-ins here (at_rest, keeper): gpu_lender_tiff.py has the real ones
NOT_KNOWN = 'another thread runs, or waits in a way that is not known'


def beside(make=None, out=Tensor, outs=None, reads=3, profile=True, of=(1088 * M, 600 * M, 1024 * M), **how):
    # Up to so many reads beside the threads that make starts, until one runs in a block: (the calls of the last one, what each keeper was answered, the library, what it
    # said on stderr, the outcomes). how: the library's still, rest, ms, long, late, fail
    dev, A, lib = new(*of[:2])
    idle(A, of[2])
    for k, v in how.items():
        setattr(lib, k, v)
    err, before, outcomes, after = io.StringIO(), A.state(), [], wr._idle_after
    if profile:
        os.environ['CPPTIFF_GPU_PROFILE'] = '1'
    ends = [m() for m in make or ()]
    wr._idle_after = lambda asked, mem: (outcomes.append(asked), after(asked, mem))[1]
    try:
        with contextlib.redirect_stderr(err):
            for _ in range(reads):
                got = read(out(), None) if outs is None else read_all(outs())
                if 36 in [c[0] for c in got[0]]:
                    break
    finally:
        wr._idle_after = after
        for end in ends:
            end()
        os.environ.pop('CPPTIFF_GPU_PROFILE', None)
    check(how.get('fail') or A.state()[1:] == before[1:], '12 (what the allocator holds is what it was)')
    return [c[0] for c in got[0]], [k for ks in lib.kept for k in ks], lib, err.getvalue(), outcomes


def read_all(outs):
    # (one call of the binding for several files)
    lib = wr.pybind11_read_tiff_gpu
    del lib.calls[:], lib.out[:], world.asks[:]
    try:
        wr._read_gpu([(f'{i}.tif', [], out) for i, out in enumerate(outs)], 'C', 1, None)
        return list(lib.calls), ''
    except (RuntimeError, KeyboardInterrupt) as e:
        return list(lib.calls), f'{type(e).__name__}: {e}'


def naps(go):
    # (a function of the program's own that sleeps)
    while not go.is_set():
        time.sleep(0.05)


def computes(go):
    while not go.is_set():
        pass


def of(f, n=1):
    return [with_thread(lambda go: threading.Thread(target=f, args=(go,)))] * n


waits = of(lambda go: go.wait(20))
for name, out in (('PyTorch', Tensor), ('CuPy', Array)):
    for what, make in (('one that waits', waits), ('one that sleeps in a function of the program\'s', of(naps)), ('two, one of each kind', waits + of(naps)), ('five that wait', waits * 5)):
        calls, kept, lib, said, outcomes = beside(make, out)
        check(calls == [16, 36] and kept[-1] == 1 and set(kept[:-1]) <= {-1} and outcomes[-1][:2] == (3, 0) and lib.out[-1][:2] == (1, False) and
              said.count(f'borrowed 600 MiB that {name} held idle') == 1, f'12 {name}, beside {what}: calls {calls}, the keepers {kept}, {said!r}')
    # (never beside one that works, nor one that Python's threading module does not know)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    for what, make in (('one that computes', of(computes)), ('one that computes and one that waits', of(computes) + waits), ('one that the raw _thread module started, which waits', [raw_thread])):
        calls, kept, lib, said, outcomes = beside(make, out)
        check(calls == [16, -1] and set(kept) <= {-1} and len(kept) == 3 and all(o[:2] == (1, 0) for o in outcomes) and said.count(f'nothing borrowed ({NOT_KNOWN})') == 3,
              f'12 {name}, beside {what}: calls {calls}, the keepers {kept}, {said!r}')
    sys.setswitchinterval(interval)
    # (a part whose bytes are still to be read: no block, but how much a piece has; then lent for it)
    calls, kept, lib, said, outcomes = beside(waits, out, rest=1)
    check(calls == [16, 36] and lib.served == [1024 * M if name == 'PyTorch' else 600 * M] and lib.asked == 2 and kept == [1] and 'nothing borrowed' not in said,
          f'12 {name}, the bytes still to be read: told {[n >> 20 for n in lib.served]} MiB, asked {lib.asked} times, {calls}, {said!r}')
    calls, kept, lib, said, outcomes = beside(waits, out, rest=1, of=(116 * M, 600 * M, 16 * M))
    check(calls == [16, -1] and not lib.served and lib.asked == 3 and not kept, f'12 {name}, the bytes still to be read, no piece that is worth it: told {lib.served}, {calls}')
    calls, kept, lib, said, outcomes = beside(None, out, rest=1)
    check(calls == [16, 36] and not lib.served and not kept, f'12 {name}, the bytes still to be read, no other thread: lent at once, {calls}')
    # (by time: for less than what it saves, by the library's forecast, and for less than 200 ms. In one part of 600 MiB: the bytes say nothing)
    for ms, still, want, why in ((150.0, 151.0, 36, ''), (150.0, 150.0, -1, ''), (1.0, 0.0, -1, ''), (199.0, math.inf, 36, ''), (200.0, math.inf, -1, 'the read is too long for them to stand still')):
        calls, kept, lib, said, outcomes = beside(waits, out, ms=ms, still=still)
        check(calls == [16, want] and (kept[-1:] == [1]) == (want == 36) and outcomes[-1][:2] == ((3, 0) if want == 36 else (1, 0 if why else 13)) and
              (why in said if why else 'nothing borrowed' not in said), f'12 {name}, a loan of {ms} ms where {still} are allowed: {calls}, {outcomes[-1][:2]}, {said!r}')
        calls, kept, lib, said, outcomes = beside(None, out, ms=ms, still=still)
        check(calls == [16, 36] and not kept, f'12 {name}, the same without another thread: {calls}')
    # (every way out of a read that borrowed beside another thread)
    for fail, state, held in (('GPU: chunk 3 is damaged', 4, 0), ('GPU: x: its work may still write into out', 5, 1), ('GPU: Not enough GPU memory', 2, 0), (KeyboardInterrupt('x'), 3, 0)):
        calls, kept, lib, said, outcomes = beside(waits, out, fail=fail, reads=1)
        blocks = [len(world.A.used), sum(e[2] is not None for e in wr._lend_kept)]
        # (what is kept goes back once the library says that the work has ended, and not before)
        lib.fail, lib.set_aside = None, 1
        for lib.set_aside in (1, 0):
            read(out())
            blocks += [len(world.A.used), sum(e[2] is not None for e in wr._lend_kept)]
        check(calls[:2] == [16, 36] and kept == [1] and blocks == [held] * 4 + [0, 0] and outcomes[-1][0] == state, f'12 {name}, beside a thread, {fail!r}: {calls}, state {outcomes[-1][0]}, out and kept {blocks}')
    # (another thread that used GPU memory between the look at the pieces and the request)
    hit = [0]

    def uses(f):
        def g(*a):
            got = f(*a)
            hit[0] += 1
            world.A.free(world.A.malloc(4 * M))
            return got
        return g
    if name == 'PyTorch':
        was, torch.cuda.memory._snapshot = torch.cuda.memory._snapshot, uses(torch.cuda.memory._snapshot)
        calls, kept, lib, said, outcomes = beside(waits, out)
        torch.cuda.memory._snapshot = was
        check(calls == [16, -1] and kept == [-2] * 3 and said.count('another thread used GPU memory meanwhile') == 3 and hit[0], f'12 {name}, used by another thread meanwhile: {calls}, {kept}, {said!r}')
    # (what the library says once: the lock of Python's kept for 2 s; a question, or the block's way back, that took longer than a second)
    for how, text in ((dict(long=True), 'kept the other Python threads from running for 2 s'), (dict(late=1), 'waited longer than 1 s for the answer'), (dict(late=2), 'took longer than 1 s'),
                      (dict(late=3), 'took longer than 1 s')):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        vars(lib).update(how)
        err, end = io.StringIO(), waits[0]()
        with contextlib.redirect_stderr(err):
            first = [c[0] for c in read(out())[0]]
            lib.long, lib.late = False, 0
            next_ = [[c[0] for c in read(out())[0]] for _ in range(2)]
            end()
            alone = [c[0] for c in read(out())[0]]
        said = err.getvalue()
        want = [[16, -1]] * 2 + [[16, 36]] if 'long' in how else [[-1]] * 3
        check(first == [16, 36] and next_ + [alone] == want and said.count(text) == 1 and said.count('(Said once.)') == 1 and said.count('\n') == 1,
              f'12 {name}, {how}: {first}, then {next_}, alone {alone}, {said!r}')
    # (of a class of the program's own: nothing of it is asked on the library's thread, its size neither; beside another thread nothing is lent for it, whatever it has)
    asked_on = []

    class Mine_:
        __module__ = 'mine'
        device, __cuda_array_interface__ = CupyDevice(0), Array.__cuda_array_interface__

        @property
        def nbytes(self):
            asked_on.append(threading.get_ident())
            return 64

        def __getattr__(self, attr):
            asked_on.append(threading.get_ident())
            raise AttributeError(attr)
    for what, last, make, want in (('another of the same library, beside a thread', out, waits, 36), ('one of a class of its own, beside a thread', Mine_, waits, -1), ('one of a class of its own', Mine_, None, 36)):
        del asked_on[:]
        calls, kept, lib, said, outcomes = beside(make, outs=lambda: [out(), last()])
        check(calls == [16, want] and set(asked_on) <= {threading.get_ident()} and ("an output is of a class of the program's own" in said) == (want == -1),
              f'12 {name}, a batch into its own and {what}: {calls}, {said!r}, asked on another thread: {set(asked_on) - {threading.get_ident()}}')
    # (the first versions that are asked)
    module = sys.modules[out.__module__]
    was = module.__version__
    for version, want in ((('2.2.2', -1), ('2.3.0', 36), ('2.10.1+cu130', 36), ('3.0a0', 36), ('none', -1)) if name == 'PyTorch' else (('12.3.0', -1), ('13.0.0', 36), ('14.0.0rc1', 36), ('none', -1))):
        module.__version__ = version
        for make in (None, waits):
            wr._idle_known.clear()
            calls, kept, lib, said, outcomes = beside(make, out)
            check(calls == [16, want] and ((f'memory is borrowed from {name} ' in said) == (want == -1)), f'12 {name} {version}, {"beside a thread" if make else "alone"}: {calls}, {said!r}')
    module.__version__ = was
    wr._idle_known.clear()
    # (no lender at all: an audit hook; a Python that is told to run without the GIL)
    for what, attr, value, text in (('an audit hook', 'pybind11_gpu_audited', lambda: True, 'the program has an audit hook'), ('a Python without the GIL', '_gil_enabled', lambda: False, 'runs without the GIL')):
        was = getattr(wr, attr)
        setattr(wr, attr, value)
        del wr._idle_unlocked[:]
        for profile in (True, False):
            calls, kept, lib, said, outcomes = beside(None, out, profile=profile)
            told = profile and attr != '_gil_enabled'
            check(calls == ([16, -1] if told else [-1]) and not world.asks and said.count(text) == (3 if told else profile), f'12 {name}, {what}, CPPTIFF_GPU_PROFILE {profile}: {calls}, asked {world.asks}, {said!r}')
        setattr(wr, attr, was)

# (CuPy before 13.5, whose blocks do not say what memory they are of: the driver is asked)
del PooledMemory.identity
was, wr._idle_kind = wr._idle_kind, lambda: lambda value, what, ptr: (setattr(value._obj, 'value', kinds.get(ptr, 0)), 0 if what == 8 and ptr in kinds else 1)[1]
for managed in (False, True):
    kept_pool, pool.managed = pool.managed, managed
    calls, kept, lib, said, outcomes = beside(waits, Array)
    pool.managed = kept_pool
    check(calls == [16, -1 if managed else 36] and kept[0] == (-4 if managed else 1), f'12 CuPy, whose blocks do not say what they are, {"managed" if managed else "its own"} memory: {calls}, {kept}')
wr._idle_kind = was
PooledMemory.identity = 'Memory'

# (a forked child has none of its parent's threads, though Python goes on counting them)
if hasattr(os, 'fork') and sys.platform.startswith('linux'):
    ends = [m() for m in waits * 3]
    with warnings.catch_warnings():
        # (Python 3.12 and later warn of a fork beside threads)
        warnings.simplefilter('ignore')
        pid = os.fork()
    if not pid:
        right = False
        try:
            calls, kept, lib, said, outcomes = beside(None)
            right = calls == [16, 36] and not kept
            calls, kept, lib, said, outcomes = beside(waits)
            right = right and calls == [16, 36] and kept[-1] == 1
            if not right:
                print('child:', calls, kept, said, flush=True)
        finally:
            os._exit(0 if right else 1)
    code = os.waitpid(pid, 0)[1]
    for end in ends:
        end()
    check(code == 0, f'12 a child of a fork beside three threads: borrows alone, and beside a thread of its own (exit status {code})')

# (CPPTIFF_GPU_LEND=0, beside a thread that waits: none of it is loaded or run, and the process keeps Python's switches)
loaded = sys.modules.pop('cpptiff._threads_at_rest'), vars(cpptiff).pop('_threads_at_rest'), wr._threads_at_rest
wr._threads_at_rest, looks = None, []
were = {k: v for k, v in vars(wr).items() if (k.startswith('_idle_') or k in ('pybind11_gpu_others', 'pybind11_gpu_audited', 'pybind11_gpu_would_serve')) and callable(v)}
end = waits[0]()
switches = gc.get_threshold(), sys.getswitchinterval()
for value in ('0', 'off'):
    dev, A, lib = new(1088 * M, 600 * M, value)
    idle(A, 1024 * M)
    for k, v in were.items():
        setattr(wr, k, lambda *a, _k=k, _v=v: (looks.append(_k), _v(*a))[1])
    got = [read(Tensor()) for _ in range(3)]
    vars(wr).update(were)
    check([[c[0] for c in g[0]] for g in got] == [[-1]] * 3 and not looks and not world.asks and wr._threads_at_rest is None and 'cpptiff._threads_at_rest' not in sys.modules and
          (gc.get_threshold(), sys.getswitchinterval()) == switches, f'12 CPPTIFF_GPU_LEND={value} beside a thread: {got}, run {sorted(set(looks))}')
end()
sys.modules['cpptiff._threads_at_rest'], cpptiff._threads_at_rest, wr._threads_at_rest = loaded

# (the binding's own function, which the wrapper calls with a piece's bytes: 0 says nothing, and no number below it gets in)
for value, error in ((0, None), (1 << 40, None), (-1, TypeError), (-(1 << 63), TypeError), (1 << 64, TypeError), (1.5, TypeError)):
    try:
        would_serve(value)
        got = None
    except Exception as e:
        got = type(e)
    check(got is error, f'12 pybind11_gpu_would_serve({value}): {got}')
would_serve(0)

# 5
class Pending(Allocator):
    # (memory that another stream had used comes back as the allocator is asked)
    late = None

    def malloc(self, n):
        if self.late:
            self.free(self.late)
            self.late = None
        return super().malloc(n)


dev, A, lib = new(1064 * M, 900 * M, cls=Pending)
idle(A, 1000 * M)
A.late, err = A.malloc(300 * M), io.StringIO()
with contextlib.redirect_stderr(err):
    got = [read(Tensor()) for _ in range(2)]
check([[c[0] for c in g[0]] for g in got] == [[16, 36]] * 2 and not A.used and not err.getvalue() and dev.asked == 1,
      f'5 memory of another stream that comes back meanwhile: {[[c[0] for c in g[0]] for g in got]} {err.getvalue()}')

# 5: PyTorch's cache switched off as the program runs: no idle memory, whether the device has room for the request or not, and
# borrowed from again once it is on
for served in (False, True):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    world.uncached, before, err, got = {}, A.state(), io.StringIO(), []
    if served:
        # (the device has room for the request by the time PyTorch makes it: another program's memory has come back)
        dev.alloc = lambda n: (setattr(dev, 'free', max(dev.free, 700 * M)), Device.alloc(dev, n))[1]
    with contextlib.redirect_stderr(err):
        got.append(read(Tensor()))
        out_now, asked = dict(world.uncached), dev.asked
        world.uncached, dev.free, lib.own = None, 64 * M, 0
        got.append(read(Tensor()))
    check([[c[0] for c in g[0]] for g in got] == [[16, -1], [16, 36]] and not any(g[1] for g in got) and not out_now and not err.getvalue() and
          A.state()[1:] == before[1:], f"5 PyTorch's cache switched off, the device {'serves' if served else 'refuses'} the request: {got}, the device asked {asked} times, blocks out {len(out_now)}, said {err.getvalue()!r}")

# 6: a damaged file, read while nvCOMP's start was short (its item 3 True, no seconds): the library's error, and no second read
dev, A, lib = new(4096 * M, 600 * M)
idle(A, 1024 * M)


def damaged(reqs, order, threads, handle, book, lend=-1, ptr=0, nbytes=0, who=None, box=None):
    lib.calls.append((16 if who else lend, nbytes))
    book[3].pop(id(book[0]), None)
    book[0][:4] = ['GPU read: strip 3 is damaged', 0, 0, True]
    raise RuntimeError(book[0][0])


damaged.calls, damaged.out, wr.pybind11_read_tiff_gpu = lib.calls, lib.out, damaged
got = read(Tensor())
check([c[0] for c in got[0]] == [16] and 'strip 3 is damaged' in got[1], f"6 a damaged file, nvCOMP's start short: {got}")

# 7: garbage collection: on while nothing is borrowed, and as the program set it meanwhile
for what, setup, want in (('nothing may be borrowed', put(world, 'history', True), [16, -1]),
                          ('no room in the block', lambda: setattr(lib, 'fail', 'GPU: Not enough GPU memory for this read (9 MiB more needed)'), [16, 36, -1])):
    for off in (False, True):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        if off:
            lib.meanwhile[-1] = gc.disable
        undo = setup() or (lambda: None)
        got, on = read(Tensor()), gc.isenabled()
        gc.enable()
        undo()
        check([c[0] for c in got[0]] == want and all(o[1] == (c[0] != 36) for o, c in zip(lib.out, got[0])) and on != off, f'7 {what}: collections on in each call '
              f"{[o[1] for o in lib.out]}, {'turned off by the program in the last, ' if off else ''}then {'on' if on else 'off'}")

# 7: Ctrl+C. As the block goes back, as the capture mode has been relaxed, and at random moments
for what in ('as the block goes back', 'as the capture mode is relaxed'):
    for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        before, keep = A.state(), None
        if 'back' in what:
            lib.goes_back = lambda: signal.raise_signal(signal.SIGINT)
        else:
            lib.meanwhile[16] = lambda: setattr(world, 'hit', True)
        try:
            wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
        except KeyboardInterrupt as e:
            keep = e
        # (without the GIL, an object let go on another thread ends at this one's next call)
        time.sleep(0)
        check(keep is not None and not A.used and gc.isenabled() and not world.relaxed and A.state()[1:] == before[1:],
              f"7 {name}, Ctrl+C {what}: {'raised' if keep else 'NOT raised'}, blocks out {len(A.used)}, collections {'on' if gc.isenabled() else 'OFF'}, "
              f"capture mode {'RELAXED' if world.relaxed else 'as before'}")
        keep = None
        gc.enable()
if hasattr(signal, 'setitimer'):
    # (a number of alarms, and no more than 5 s of them. An alarm can come later than a read of these takes, by milliseconds on a busy machine: so there is one read after
    # another until it comes, and it falls anywhere in one of them, in its first and last steps too)
    late = alarms_late()
    late_text = f'alarms here come {1e3 * late[0]:.3f} ms late, {1e3 * late[1]:.3f} at most'
    g, hits, left, until, real_alarm = random.Random(1), 0, [], time.monotonic() + 5, signal.signal(signal.SIGALRM, interrupt)
    took = reads = between = lent = 0

    # (a function of its own: on Python 3.13 an exception that arrives just at the jump back of a loop directly inside "try" is not caught by it)
    def read_on():
        global reads, inside
        while time.monotonic() < until + 1:
            reads, inside = reads + 1, True
            wr._read_gpu([('a.tif', [], Tensor())], 'C', 1, None)
            inside = False
    for i in range(1000):
        if time.monotonic() > until:
            break
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        try:
            began = time.perf_counter()
            if i < 20:
                # (how long a read takes here)
                wr._read_gpu([('a.tif', [], Tensor())], 'C', 1, None)
                took = min(took or 9, time.perf_counter() - began)
                continue
            inside = False
            try:
                armed[0] = True
                signal.setitimer(signal.ITIMER_REAL, g.uniform(1e-5, 1.3 * took))
                read_on()
            finally:
                armed[0] = False
                signal.setitimer(signal.ITIMER_REAL, 0)
        except KeyboardInterrupt:
            hits, between = hits + inside, between + (not inside)
        lent += sum(c[0] == 36 for c in lib.calls)
        if A.used or not gc.isenabled() or current.kept:
            left.append((i, len(A.used), gc.isenabled(), current.kept[:]))
            gc.enable()
    alarms_end(real_alarm)
    check(hits and not left, f'7 {reads} reads of {1e3 * took:.3f} ms, {lent} of them lent to, {hits} interrupted at random moments ({between} alarms between two; {late_text}): '
          f'a block out or collections off after {len(left)} {left[:3]}')
    # (CPPTIFF_GPU_LEND=1, an allocator that refuses beside many refusals noted before, old and recent: the thread's capture mode is put back)
    mode, hits, left, asked, until = [0], 0, 0, 0, time.monotonic() + 3

    # (the binding's pybind11_gpu_relaxed runs its function in one call of C and sets the mode back in it: so does Context.run. The other two
    # functions are for a wrapper that sets it back itself)
    relaxed_there, as_relaxed, strict = contextvars.ContextVar('relaxed', default=False), contextvars.copy_context(), []
    as_relaxed.run(relaxed_there.set, True)

    def no_memory(*a):
        if not (mode[0] or relaxed_there.get()):
            strict.append(True)
        raise MemoryError('out of memory')
    real_alarm, none = signal.signal(signal.SIGALRM, interrupt), lambda *a: None
    take_now = types.FunctionType(wr._Lend.take_now.__code__, dict(
        vars(wr), pybind11_gpu_relaxed=as_relaxed.run, pybind11_gpu_relax_capture_mode=lambda: mode.__setitem__(0, 1) or 0, pybind11_gpu_restore_capture_mode=lambda m: mode.__setitem__(0, m), _lend_alloc=no_memory, _lend_refusal=lambda e: isinstance(e, MemoryError),
        _lend_idle_clear=none, pybind11_gpu_gave_back=none, _lend_holds=lambda *a: (0, 0), _lend_idle_pop=none, _lend_cupy_requested={}, _lend_refused={}), 'take_now', wr._Lend.take_now.__defaults__)
    take_asked = types.FunctionType(wr._Lend.take_asked.__code__, take_now.__globals__)
    # (one request after another until the alarm comes, as above, each with its refusals noted anew)
    noted = {i: (0.0 if i % 2 else 1e12, 0) for i in range(1000)}

    def ask_on():
        global asked, inside
        while time.monotonic() < until + 1:
            take_now.__globals__['_lend_refused'][('cupy', 0)] = noted.copy()
            mode[0] = 0
            asks = types.SimpleNamespace(frm='cupy', device=0, stream=0, held=None, grant=None, room=0, refusals=0, asked=[])
            asks.take_asked = lambda n, known: take_asked(asks, n, known)
            asked, inside = asked + 1, True
            take_now(asks, M)
            inside = False
    while time.monotonic() < until:
        inside = False
        try:
            armed[0] = True
            signal.setitimer(signal.ITIMER_REAL, g.uniform(3e-5, 3e-4))
            ask_on()
            armed[0] = False
        except KeyboardInterrupt:
            armed[0] = False
            hits, left = hits + inside, left + mode[0]
    alarms_end(real_alarm)
    check(hits > 100 and not left and not strict, f'7 {hits} of {asked} refused requests of CPPTIFF_GPU_LEND=1 interrupted at random moments ({late_text}): the capture mode left relaxed after {left}, '
          f'not relaxed in {len(strict)}')

# 7: Ctrl+C just as the thread's capture mode has been relaxed, planted there: pending as a function of C returns, before what it returned is
# kept (on every Python). Each function of the wrapper that relaxes it leaves it as it was
modes, stubs = [], (wr.pybind11_gpu_relax_capture_mode, wr.pybind11_gpu_restore_capture_mode, wr.pybind11_gpu_relaxed, wr._lend_alloc, wr._lend_total)


def relax_c():
    # (one call of C that relaxes the mode and has Ctrl+C come before it returns)
    steps = (functools.partial(modes.append, 1),), (functools.partial(_thread.interrupt_main),)
    return functools.partial(collections.deque, itertools.starmap(functools.partial.__call__, steps), 0)


def relaxed_c(f):
    modes.append(1)
    try:
        _thread.interrupt_main()
        return f()
    finally:
        modes.clear()


wr.pybind11_gpu_restore_capture_mode, wr.pybind11_gpu_relaxed = lambda mode: modes.clear(), relaxed_c
wr._lend_alloc, wr._lend_total = lambda *a: (None, 0), lambda *a: M
lends = lambda **k: types.SimpleNamespace(chain=('torch',), capturing=lambda m: False, frm='torch', device=0, stream=0, gave=False, held=None, grant=(), asked=[], room=0, refusals=0, **k)
for name, call in (('CuPy or PyTorch work around a read or a write', lambda: wr._gpu_library_call('x', lambda: None, relaxed=True)),
                   ("CuPy's cache given back", lambda: wr._lend_cupy_back(0)), ("an allocator's cache given back", lambda: wr._Lend.caches_back(lends())),
                   ('a block asked for', lambda: wr._Lend.take_now(lends(take_asked=lambda n, known: None), M))):
    del modes[:]
    wr.pybind11_gpu_relax_capture_mode, got = relax_c(), 'nothing raised'
    try:
        call()
        time.sleep(0)
    except KeyboardInterrupt:
        got = 'interrupted'
    check(got == 'interrupted' and not modes, f"7 Ctrl+C as the capture mode has been relaxed, {name}: {got}, the mode {'LEFT RELAXED' if modes else 'as before'}")
wr.pybind11_gpu_relax_capture_mode, wr.pybind11_gpu_restore_capture_mode, wr.pybind11_gpu_relaxed, wr._lend_alloc, wr._lend_total = stubs


# 7: what a signal handler of the program's raises is the program's, whatever the wrapper is asking just then, and no read goes on as if
# nothing had come; what is raised comes through the binding as the same object
class Alarm(Exception):
    pass


def raising_once(e, then=lambda *a: None):
    # (e the first time, as a handler that runs in the call)
    left = [e]

    def f(*a, **k):
        if left:
            raise left.pop()
        return then(*a, **k)
    return f


class Stderr:
    def __init__(self, e):
        self.write = raising_once(e, len)
        self.flush = lambda: None


for error in (TimeoutError('alarm'), Alarm('alarm')):
    for name, where, attr, then in (('whether to borrow', wr, '_idle_lender', wr._idle_lender), ('the driver for the current context', wr, '_gpu_driver', wr._gpu_driver),
                                    ('the memory for its context', wr, '_lend_crossed', wr._lend_crossed)):
        lend = '1' if attr == '_lend_crossed' else None
        dev, A, lib = new(1088 * M, 600 * M, lend)
        idle(A, 1024 * M)
        was, caught = getattr(where, attr), None
        stand = raising_once(error, then)
        setattr(where, attr, stand)
        try:
            if attr == '_gpu_driver':
                wr._driver_context()
            elif attr == '_lend_crossed':
                wr._Lend(Tensor(), 'r', 600 * M, 0)
            else:
                wr._read_gpu([('a.tif', [], Tensor())], 'C', 1, None)
        except Exception as e:
            caught = e
        finally:
            setattr(where, attr, was)
        check(caught is error and not A.used and gc.isenabled(), f'7 {type(error).__name__} of a signal handler as the wrapper asks {name}: {caught!r}, blocks out {len(A.used)}')
    real, got = cpptiff.cpptiff.pybind11_gpu_relaxed, []
    for e in (error, wr.GpuError('mine'), KeyboardInterrupt('mine')):
        was, wr.pybind11_gpu_relaxed = wr.pybind11_gpu_relaxed, real
        try:
            wr._gpu_library_call('x', raising_once(e), relaxed=True)
        except BaseException as x:
            got.append(x is e)
        wr.pybind11_gpu_relaxed = was
    check(got == [True] * 3, f'7 exceptions through the binding that relaxes the capture mode, the same objects: {got}')
    # (CPPTIFF_GPU_LEND=1: the error comes as an allocator is made to give back what it caches, and the library is told of what it gave until then.
    # An allocator's own refusal there is none of the program's: the call goes on)
    for e, wants in ((error, True), (MemoryError('refused'), False)):
        for name, holder, attr, call in (("an allocator is asked for all the device holds", wr, '_lend_alloc', lambda: wr._Lend.caches_back(lends())),
                                         ("CuPy's pool frees its cache", MemoryPool, 'free_all_blocks', lambda: wr._lend_cupy_back(0))):
            told, caught, was = [], None, getattr(holder, attr, None)
            kept = {n: getattr(wr, n) for n in ('_lend_told', '_lend_holds', '_lend_total')}
            cupy_was = sys.modules.get('cupy')
            setattr(holder, attr, raising_once(e))
            wr._lend_told, wr._lend_holds, wr._lend_total, sys.modules['cupy'] = lambda *a: told.append(a), lambda *a: (0, 0), lambda *a: M, cupy
            try:
                call()
            except Exception as x:
                caught = x
            finally:
                if was is None:
                    delattr(holder, attr)
                else:
                    setattr(holder, attr, was)
                for n, f in kept.items():
                    setattr(wr, n, f)
                if cupy_was is None:
                    del sys.modules['cupy']
                else:
                    sys.modules['cupy'] = cupy_was
            check(caught is (e if wants else None) and (len(told) == 1 or not wants and attr == 'free_all_blocks'),
                  f'7 {type(e).__name__} {"of a signal handler" if wants else "of the allocator"} as {name}: {caught!r}, told {len(told)}')
for error, raised in (TimeoutError('alarm'), True), (OSError(28, 'no space left'), False), (ValueError('closed'), False):
    was, sys.stderr, got = sys.stderr, Stderr(error), None
    try:
        wr._idle_say('a line')
    except Exception as e:
        got = e
    finally:
        sys.stderr = was
    check(got is (error if raised else None), f'7 {type(error).__name__} as a line is written to stderr: {got!r}')


# 7: PyTorch without CuPy: its current stream on each device, the current device and the CUDA context are what they were, wherever Ctrl+C comes
class TorchStream:
    # (PyTorch's, and "with torch.cuda.stream(s)" as PyTorch has it: Python code)
    def __init__(self, h, d):
        self.cuda_stream, self.device = h, d


class StreamContext:
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.was = torch.cuda.current_stream(None)
        if self.was.device != self.s.device:
            was = current.exchange(self.s.device)
            self.there = torch.cuda.current_stream(self.s.device)
            current.maybe_exchange(was)
        torch.cuda.set_stream(self.s)

    def __exit__(self, *a):
        if self.was.device != self.s.device:
            torch.cuda.set_stream(self.there)
        torch.cuda.set_stream(self.was)


def set_stream(s):
    # (it makes the stream's device current where it is not. Ctrl+C comes as it returns)
    if current.torch_device() != s.device:
        current.note = None
        CupyDevice(s.device).use()
    torch_streams[s.device] = s
    sets.append(s.cuda_stream)
    if len(sets) == at:
        _thread.interrupt_main()


torch_was, driver_was = dict(vars(torch.cuda)), wr._gpu_driver
vars(torch.cuda).update(stream=StreamContext, set_stream=set_stream, current_stream=lambda d=None: torch_streams[current.torch_device() if d is None else getattr(d, 'index', d)],
                        default_stream=lambda d=None: TorchStream(0, current.torch_device() if d is None else d), ExternalStream=lambda h, device: TorchStream(h, device),
                        is_current_stream_capturing=lambda: seen.append(torch.cuda.current_stream(None).cuda_stream) or False)
# (whole: PyTorch's way to another GPU chooses it for the thread, too)
current.whole, sys.modules['cupy'], had = False, None, sys.modules['cupy']
wrong, tried, current.made = [], 0, {0, 1}
for device in (0, 1):
    for now in (1, 2, OWN, OWN + 1):
        for inside in (0, 2 * OWN + device):
            for name, call in (('_check_named_stream', lambda: check_named_stream(77, device, 'given', inside)), ('_lend_stream_captured', lambda: wr._lend_stream_captured(77, device))):
                for at in range(5):
                    current.note = None
                    current.set_context(now)
                    torch_streams, sets, seen = [TorchStream(100, 0), TorchStream(101, 1)], [], []
                    was, streams, got = current.state(), torch_streams[:], ''
                    try:
                        call()
                        time.sleep(0)
                    except KeyboardInterrupt:
                        got = 'interrupted'
                    tried += 1
                    if (torch_streams != streams or current.state() != was or (at != 1) and seen != [77] or
                            (got == 'interrupted') != (0 < at <= len(sets))):
                        wrong.append((name, device, now, inside, at, got, [s.cuda_stream for s in torch_streams], current.state()[:6], was[:6], seen))
sys.modules['cupy'] = had
vars(torch.cuda).clear()
vars(torch.cuda).update(torch_was)
current.__init__()
check(not wrong and tried == 160, f"7 PyTorch without CuPy, a stream asked about, on two devices, with a context of the program's own, and Ctrl+C as the stream is set: "
      f"{'CHANGED in ' + str(len(wrong)) + ': ' + str(wrong[:3]) if wrong else 'all as before'}")


# 7: Ctrl+C at every point where Python raises one in the wrapper's own functions (one entered or left, a C function returned), one a read, the
# exception kept by the program, as an interactive session keeps its last one: no block is out. A block taken at once, one searched for among
# smaller pieces, one that the library finds too small, and with CPPTIFF_GPU_LEND=1
def interrupted(k, out, pieces, fail, value):
    # (one read with an interrupt at its k-th point: where, the blocks still out, whether the rest is as before, whether it was raised, and
    # the binding's calls)
    dev, A, lib = new(1088 * M, 600 * M, value)
    idle(A, *pieces)
    if value:
        lib = wr.pybind11_read_tiff_gpu = Lent(dev, 600 * M)
    # (CuPy's current stream as use() sets it)
    mine = Stream(77 if value else 0, 0).use()
    lib.fail, n, came, keep, before = fail, 0, [], None, (A.state()[1:], current.state())

    def prof(frame, event, arg):
        nonlocal n
        if came or event in ('c_call', 'c_exception') or frame.f_code.co_filename != wr.__file__:
            return
        n += 1
        if n == k:
            came.append((frame.f_code.co_name, event if event != 'c_return' else getattr(arg, '__name__', '')))
            raise KeyboardInterrupt(f'point {k}')
    # (Python drops an interrupt that comes as it closes a generator
    # that was not run to its end, as any()'s, with a line on stderr)
    hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
    sys.setprofile(prof)
    try:
        wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
    except KeyboardInterrupt as e:
        keep = e
    finally:
        sys.setprofile(None)
        sys.unraisablehook = hook
    # (without the GIL, an object let go on another thread ends at this one's next call)
    time.sleep(0)
    fine = gc.isenabled() and not world.relaxed and (value or A.state()[1:] == before[0]) and current.state() == before[1] and current.streams[0] is mine
    Stream.null.use()
    gc.enable()
    del world.relaxed[:]
    MemoryHook.active.clear()
    return came, len(A.used), fine, keep is not None, list(lib.calls)


# (Lent is made below)
interrupted_cases = [('a block of the whole need', (1024 * M,), None, None), ('the size searched for', (520 * M, 300 * M), None, None),
                     ('a block of no use', (1024 * M,), 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part)', None),
                     ('CPPTIFF_GPU_LEND=1', (1024 * M,), None, '1')]


# 7: the same where the read's work may still run: also at each instruction there. No block is out but one that such work may use, collections are on, the
# GPU is paused, the output is kept once and entered for release once; and all of it goes once that work has ended
LOST = 'GPU: the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (1 s); its work may still write into out'


class Ends(Library):
    # (how the read's calls end, by their number: with an error, or 'unknown', an interrupt before the outcome is stored)
    def ending(self, ends):
        self.fail, self.own_fail = ends.get(36), ends.get(-1)


def ended(k, out, pieces, ends, each):
    # (one read with an interrupt at its k-th point, or as each at the k-th instruction of its end: where, and what is not as it should be)
    dev, A, _ = new((1088 if pieces else 64) * M, 600 * M)
    idle(A, *pieces)
    dev.free = 64 * M
    lib = wr.pybind11_read_tiff_gpu = Ends(dev, 600 * M)
    lib.ending(ends)
    lib.set_aside = 1
    wr.pybind11_gpu_set_aside_on = lambda device: lib.set_aside
    wr._lend_env()
    n, came = 0, []

    def hit(name, what):
        nonlocal n
        n += 1
        if n == k:
            came.append((name, what))
            raise KeyboardInterrupt(f'point {k}')

    def prof(frame, event, arg):
        if not came and event not in ('c_call', 'c_exception') and frame.f_code.co_filename == wr.__file__:
            hit(frame.f_code.co_name, event if event != 'c_return' else getattr(arg, '__name__', ''))

    def step(frame, event, arg):
        if came or frame.f_code.co_filename != wr.__file__ or frame.f_code.co_name not in ('over', 'finish', '_lend_kept_memory', '_gpu_call_lost', 'give', 'put_back', '_lend_lose_mem', '_kept_forget', '_idle_after', '_idle_heard'):
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode':
            hit(frame.f_code.co_name, frame.f_lineno)
        return step
    hook, keep = sys.unraisablehook, None
    sys.unraisablehook = lambda u: None
    (sys.settrace if each else sys.setprofile)(step if each else prof)
    try:
        wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
    except (RuntimeError, KeyboardInterrupt) as e:
        keep = e
    finally:
        sys.settrace(None)
        sys.setprofile(None)
        sys.unraisablehook = hook
    time.sleep(0)
    said, block, wrong = 'unknown' not in ends.values(), int(lib.reached and 36 in ends), []
    got = len(A.used), gc.isenabled(), bool(wr._lend_lost_on(0)), sum(x is out for x in wr._kept_after_lost_work) or sum(x is out for _, c in wr._in_gpu_calls.values() for x in c), sum(e[3] is out for e in wr._lend_kept), len(wr._lend_kept)
    want = block, True, lib.reached, int(lib.reached), int(lib.reached and said), (1 + block) * (lib.reached and said)
    # (an interrupt as the binding is called: the wrapper keeps the output, as it cannot tell whether the call began)
    if got != want and not (not lib.reached and came and came[0][0] == '<lambda>' and got == (0, True, False, 1, 0, 0)):
        wrong.append(('blocks out, collections on, GPU paused, output kept, entered, all entered', got, want))
    gc.enable()
    del world.relaxed[:], keep
    MemoryHook.active.clear()
    wr._in_gpu_calls.clear()
    if lib.reached and said:
        # (the work has ended: the next read there asks)
        lib.ending({})
        lib.set_aside, lib.own, dev.free = 0, 0, 64 * M
        read(out)
        got = len(A.used), len(wr._lend_kept), len(wr._lend_lost), sum(x is not None for x in wr._kept_after_lost_work)
        if any(got):
            wrong.append(('blocks out, entered, paused, kept once the work has ended', got))
    return came, lib.reached or bool(came), wrong


loaded = sys.modules.get('cupy')
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    sys.modules['cupy'] = cupy
    # (Python 3.12 tells a process's first trace function of no instructions)
    ended(0, out, (1024 * M,), {}, True)
    for what, pieces, ends in (('a borrowed block', (1024 * M,), {}), ('a block of no use', (1024 * M,), {36: 'GPU: Not enough GPU memory for this read (9 MiB more needed, no room)'}),
                                       ('a borrowed block, its work may still run', (1024 * M,), {36: LOST}),
                                       ('nothing borrowed, its work may still run', (), {-1: LOST}), ('nothing borrowed, its outcome not known', (), {-1: 'unknown'})):
        wrong, points = [], [0, 0]
        for each in (False, True):
            for k in range(1, 2000):
                came, _, no = ended(k, out, pieces, ends, each)
                wrong += [(*(came[0] if came else ('no interrupt', k)), *x) for x in no]
                if not came:
                    break
                points[each] = k
        check(not wrong and points[0] > 30 and points[1] > 30, f'7 {name}, {what}: Ctrl+C at each of {points[0]} points and {points[1]} instructions of its end: '
              f'not as it should be after {len(wrong)} {wrong[:3]}')
# 7: a call that timed out on GPU 1: reads borrow nothing on GPU 0 either, until its work has ended and one more call has run on GPU 1
TensorThere = type('Tensor', (Tensor,), dict(device=types.SimpleNamespace(index=1), __module__='torch'))
ArrayThere = type('Array', (Array,), dict(device=CupyDevice(1), __module__='cupy'))


for name, here, there in (('PyTorch', Tensor(), TensorThere()), ('CuPy', Array(), ArrayThere())):
    got = {}
    for called in (True, False):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        # (GPU 1: its own memory, with room for the read)
        far = Ends(Device(1024 * M, 700), 600 * M)
        far.ending({-1: LOST})
        far.set_aside = 1
        wr.pybind11_read_tiff_gpu = lambda reqs, order, threads, handle, book, *a: (far if book[1][0] is there else lib)(reqs, order, threads, handle, book, *a)
        wr.pybind11_read_tiff_gpu.calls, wr.pybind11_read_tiff_gpu.out = [], []
        wr.pybind11_gpu_set_aside_on = lambda device: far.set_aside if device == 1 else 0

        def short():
            # (a short read on GPU 0: how its calls went)
            lib.own, dev.free = 0, 64 * M
            del lib.calls[:]
            error = read(here)[1]
            return [c[0] for c in lib.calls], error
        said = [short(), read(there)[1], short()]
        far.ending({})
        far.set_aside = 0
        # (the work has ended, which no call has asked yet)
        said.append(short())
        if called:
            said.append(read(there)[1])
        got[called] = [*said, short(), len(A.used)]
    lost, borrows, none = 'GpuError: ' + LOST, ([16, 36], ''), ([-1], '')
    check(got == {True: [borrows, lost, none, none, '', borrows, 0], False: [borrows, lost, none, none, none, 0]},
          f'7 {name}, a call timed out on GPU 1: reads on GPU 0 before it, after it, after its work has ended, and with one more call on GPU 1: {got[True]}; without that call: {got[False]}')

if loaded is None:
    del sys.modules['cupy']


# 7: Ctrl+C exactly as _Lend.leave is entered, so that nothing of it runs: with CPPTIFF_GPU_LEND=1 the call's entry stays among those
# under way (and its place in the line, a first read of its kind). The next read, with no other call between, borrows what it did
# before, one on another thread that waits in line behind the interrupted read gets its block at once, and so does a read with the
# variable unset, whose own way does not come through leave() at all
class Lent(Library):
    # (a read lent a block, CPPTIFF_GPU_LEND=1. short: threads whose next one has too little memory)
    short = {}

    def run(self, reqs, order, threads, handle, book, lend=-1, ptr=0, nbytes=0, who=None, box=None):
        if lend == -1:
            return super().run(reqs, order, threads, handle, book, lend, ptr, nbytes, who, box)
        outcome, keep, kept, held = book
        self.calls.append((lend, nbytes))
        held.pop(id(outcome), None)
        assert not ptr or world.A.used[ptr].n >= nbytes
        self.meanwhile.pop('lent', lambda: None)()
        if max(nbytes, self.dev.free) < self.need or self.short.pop(threading.get_ident(), False):
            outcome[:] = [f'GPU: Not enough GPU memory for this read ({(self.need - nbytes) >> 20} MiB more needed, 1 MiB free, for its smallest part)',
                          self.need, 0, False]
            raise RuntimeError(outcome[0])
        outcome[:] = [True, self.need, self.need, False]


def lent(value, reads):
    # (a program's start, and as many reads made before)
    dev, A, _ = new(1088 * M, 600 * M, value)
    lib = wr.pybind11_read_tiff_gpu = Lent(dev, 600 * M)
    idle(A, 1024 * M)
    # (nor has an allocator lent yet: one that a check before took out of sys.modules is not to be asked)
    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_lenders):
        d.clear()
    for _ in range(reads):
        read(out)
    return A, lib


def left():
    return [(len(t.flying), len(t.queue)) for t in wr._lend_turns.values()]


def counted():
    # (without the GIL, a look at the threads' frames can keep what their functions hold)
    world.frames += 1
    return frames()


frames = sys._current_frames
world.leaving, entered, whole_leave, main = False, [], wr._Lend.leave, threading.get_ident()


def interrupted_leave(self):
    if world.leaving and threading.get_ident() == main:
        world.leaving = False
        entered.append(self.queued)
        raise KeyboardInterrupt('as leave() is entered')
    return whole_leave(self)


for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    for what, pieces, fail, value in interrupted_cases:
        wrong, points, raised = [], 0, 0
        for points in range(1000):
            came, blocks, fine, kept, calls = interrupted(points + 1, out, pieces, fail, value)
            if not came:
                break
            raised += kept
            if blocks or not fine:
                wrong.append((came[0], blocks, fine))
        # (calls: those of the last run, which no interrupt came to: it borrowed)
        lent_mb = max(n >> 20 for _, n in calls)
        check(50 < points < 999 and points - 10 <= raised and not wrong and (400 <= lent_mb < 600 if len(pieces) > 1 else lent_mb >= 600),
              f'7 {name}, {what} ({lent_mb} MiB): Ctrl+C at each of {points} points, the exception kept ({raised}): a block out, or not as before, after {len(wrong)} {wrong[:3]}')
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'PyTorch':
        sys.modules.pop('cupy', None)
    else:
        sys.modules['cupy'] = cupy
    for value, then, before in ((None, None, 0), (None, None, 1), ('1', '1', 0), ('1', '1', 1), ('1', None, 0), ('1', None, 1)):
        A, lib = lent(then, before + 1 if then else 0)
        want = read(out)
        A, lib = lent(value, before)
        wr._Lend.leave = interrupted_leave
        del entered[:]
        world.leaving = True
        first = read(out)
        world.leaving = False
        now, stays = len(A.used), left()
        if value and not then:
            os.environ.pop('CPPTIFF_GPU_LEND')
            wr._lend_off = None
        second = read(out)
        wr._Lend.leave = whole_leave
        came = ('KeyboardInterrupt' in first[1] and entered == [before == 0] and stays == [(0, 0)]) if value else not (entered or first[1] or stays)
        check(came and now == 0 and second == want and not want[1] and want[0][-1][1] == 600 * M and not A.used and gc.isenabled(),
              f"7 {name}, CPPTIFF_GPU_LEND {value or 'unset'}, {before} reads before, Ctrl+C as leave() is entered (it was {len(entered)} times): {first}, left "
              f"behind (under way, in line) {stays}, blocks out {now}; the next read, {then or 'unset'}: {second}, without an interrupt {want}")
    for before in (0, 1) * 5:
        A, lib = lent('1', before)
        wr._Lend.leave, wr._now = interrupted_leave, time.perf_counter
        del entered[:]
        got, took, waited = [], [], []

        def other():
            began = time.monotonic()
            try:
                wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
                got.append('')
            except BaseException as e:
                got.append(f'{type(e).__name__}: {e}')
            took.append(time.monotonic() - began)
        world.frames, sys._current_frames = 0, counted
        behind = threading.Thread(target=other, daemon=True)

        def meanwhile():
            # (inside the first read, which holds the block: the other one starts, and lines up)
            behind.start()
            until = time.monotonic() + 20
            while time.monotonic() < until and not any(c.owner is not wr._lend_me() for t in wr._lend_turns.values() for c in t.queue.copy()):
                time.sleep(0.001)
            waited.append(time.monotonic() < until)
            lib.calls.append('the other is in line')
            world.leaving = True
        if before:
            lib.meanwhile['lent'] = meanwhile
        else:
            # (the first read of its kind holds its block in its second run)
            lib.meanwhile['lent'] = lambda: lib.meanwhile.update(lent=meanwhile)
        first = read(out)
        behind.join(20)
        world.leaving = False
        wr._Lend.leave, wr._now, sys._current_frames = whole_leave, clock.monotonic, frames
        after = lib.calls[lib.calls.index('the other is in line') + 1:] if 'the other is in line' in lib.calls else None
        check('KeyboardInterrupt' in first[1] and entered == [before == 0] and waited == [True] and got == [''] and took[0] < 10 and after == [(0, 600 * M)] and
              not A.used and left() == [(0, 0)] and not world.frames,
              f"7 {name}, CPPTIFF_GPU_LEND 1, {before} reads before, two threads, Ctrl+C as the first one's leave() is entered: {first[1]}, the other in line "
              f"{waited}, its calls {after}, its error {got}, {'at once' if took and took[0] < 10 else f'NOT DONE: {took}'}, left behind (under way, in line) {left()}, frames asked for {world.frames} times")


# 7: Ctrl+C, or an error, just as the end of a call whose work may still run pauses lending on its GPU, CPPTIFF_GPU_LEND=1: the GPU is
# paused before the call leaves the line, since the next one in it then asks its allocator, whose frees would wait for that work; and
# where it cannot be paused at all, the block is kept and the call leaves the line all the same
class Ending:
    device, turn, mark, lent = 0, None, None, False

    def give(self, lost=False, said=False):
        ending.append(('block', lost, said))

    def leave(self):
        ending.append('left')


def loses(device):
    if raises:
        raise raises.pop()
    ending.append('paused')


ending, lose = [], wr._lend_lose
wr._lend_lose = loses
for raises in ([], [KeyboardInterrupt()], [MemoryError()], [MemoryError(), MemoryError()]):
    what, n = ', '.join(type(e).__name__ for e in raises) or 'nothing', len(raises)
    del ending[:]
    a = Ending(), [[f'GPU: {wr._WORK_MAY_RUN[0]}', 1, 0, False]], False, None, []
    try:
        wr._lent_end(*a)
    except BaseException:
        with contextlib.suppress(MemoryError):
            wr._lent_end(*a, True)
    check(ending == ['paused'] * (n < 2) + [('block', True, True), 'left'], f'7 the end of a call whose work may still run, {what} raised as its GPU is paused: {ending}')
wr._lend_lose = lose

# 7: an interrupt at every point where Python raises one (a Python function entered or left, a C function returned) of the line's own
# functions, one a run: a read that waits while another holds the only block, with one that comes behind it, without and with a
# run once more. As the interrupted read ends nothing of it is left in the line, waiting or under
# way; then the other two end. The other lets go of its block once the two are in line, not after a time
methods = ('admit', 'line_up', 'unqueue', 'leave', 'again', 'wake', 'wait')


def in_the_line(k, again, only=None):
    # (only: the k-th point of this function alone)
    A, lib = lent('1', 1)
    wr._now = time.perf_counter
    n, me, entry, kept, go, gone, over = 0, [], [], [], threading.Event(), threading.Event(), threading.Event()
    errors = {}

    def prof(frame, event, arg):
        nonlocal n
        name = frame.f_code.co_name
        if event in ('c_call', 'c_exception') or me or name not in methods or frame.f_code.co_filename != wr.__file__:
            return
        own = frame.f_locals.get('self')
        if isinstance(own, wr._Lend) and own not in entry:
            entry.append(own)
        if only not in (None, name):
            return
        n += 1
        if n == k:
            me.append((name, event if event != 'c_return' else getattr(arg, '__name__', '')))
            raise KeyboardInterrupt(f'point {k}')

    def reader(name):
        errors[name] = ''
        try:
            if name == 'interrupted':
                if again:
                    lib.short[threading.get_ident()] = True
                sys.setprofile(prof)
            wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
        except BaseException as e:
            errors[name] = f'{type(e).__name__}: {e}'
        finally:
            sys.setprofile(None)
        if name == 'interrupted':
            kept.extend(w for t in wr._lend_turns.values() for w, c in (('waiting', t.queue.copy()), ('under way', list(t.flying))) if any(e is o for e in entry for o in c))
            gone.set()
            # (alive to the end: what this thread left behind is not taken for a thread's that has ended)
            over.wait(20)

    def until(f):
        end = time.monotonic() + 10
        while not f() and time.monotonic() < end:
            time.sleep(0.001)

    def line():
        return sum(len(t.queue) for t in list(wr._lend_turns.values()))
    holds = threading.Event()
    lib.meanwhile['lent'] = lambda: (holds.set(), go.wait(15))
    th = [threading.Thread(target=reader, args=(x,), daemon=True) for x in ('holds', 'interrupted', 'behind')]
    th[0].start()
    holds.wait(10)
    th[1].start()
    until(lambda: line() or gone.is_set())
    th[2].start()
    until(lambda: line() >= (1 if gone.is_set() else 2))
    go.set()
    for t in (th[0], th[2]):
        t.join(10)
    gone.wait(10)
    stuck = [t.name for t in th if t.is_alive() and t is not th[1]]
    ok = not stuck and not kept and left() == [(0, 0)] and not A.used and not errors['holds'] and not errors['behind']
    over.set()
    th[1].join(10)
    lib.short.clear()
    wr._now = clock.monotonic
    return me, None if ok else (me, kept, stuck, left(), len(A.used), errors)


sys.modules.pop('cupy', None)
out = Tensor()
points, wrong = set(), []
for again in (False, True):
    for k in range(1, 400):
        me, no = in_the_line(k, again)
        points.update(me)
        if no:
            wrong.append((again, k, no))
        if not me or len(wrong) > 5:
            break
# (how many points a run comes through goes by how often it looked while it waited: a function that the counting missed is interrupted
# as it is entered)
for name in sorted(set(methods) - {a for a, _ in points}):
    me, no = in_the_line(1, True, name)
    points.update(me)
    if no:
        wrong.append((name, no))
check(not wrong and '__eq__' not in vars(wr._Lend) and {a for a, _ in points} == set(methods), f'7 an interrupt at {len(points)} points of the line, a read before it and one behind: something left '
      f'behind after {len(wrong)} {wrong[:2]}, not reached: {sorted(set(methods) - {a for a, _ in points})}')
sys.modules['cupy'] = cupy


# 7: the block goes back to its allocator as the read ends, whoever still refers to what held it (without the GIL a list of the
# wrapper's can, for a while); one of a class of CuPy's without a free() of its own as it is let go
for value in (None, '1'):
    for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
        A, lib = lent(value, 1)
        kept, alloc = [], wr._lend_alloc
        wr._lend_alloc = lambda *a: (kept.append(alloc(*a)), kept[-1])[1]
        got = read(out)
        wr._lend_alloc = alloc
        kept = [held for held, _ in kept]
        blocks = [k for k in kept if isinstance(k, (Chunk, wr._TorchBlock))]
        now, state = len(A.used), A.state()
        del kept[:]
        some = len(blocks)
        del blocks[:]
        check(some and not got[1] and got[0][-1][1] == 600 * M and now == 0 and A.state() == state,
              f"7 {name}, CPPTIFF_GPU_LEND {value or 'unset'}, what held the block still referred to ({some} times): blocks out {now}, once it is let go "
              f"{'the same' if A.state() == state else 'CHANGED'}")
    A, lib = lent(value, 1)
    del sys.modules['cupy.cuda.memory'].PooledMemory
    got = read(out)
    sys.modules['cupy.cuda.memory'].PooledMemory = PooledMemory
    check(not got[1] and got[0][-1][1] == 600 * M and not A.used, f"7 CuPy, CPPTIFF_GPU_LEND {value or 'unset'}, a block with no free() of its own: blocks out {len(A.used)}")


# 7: a read that an allocator's own work makes, as a program's memory hook can: it borrows nothing, and the read it came in goes on
A, lib = lent(None, 1)
whole_malloc, inner = MemoryPool.malloc, []


def malloc_reads(self, n):
    MemoryPool.malloc = whole_malloc
    at = len(world.lib.calls)
    wr._read_gpu([('a.tif', [], Array())], 'C', 1, None)
    inner.extend(c[0] for c in world.lib.calls[at:])
    return self.malloc(n)


world.lib, MemoryPool.malloc = wr.pybind11_read_tiff_gpu, malloc_reads
got = read(Array())
MemoryPool.malloc = whole_malloc
check(inner == [-1] and not got[1] and not A.used and gc.isenabled(), f"7 CuPy, a read inside the pool's own work: {inner}; the read around it {got}")


# 7: CPPTIFF_GPU_LEND=1, a read under way on a thread that the raw _thread module or C++ code started, whose block another read
# waits for: it is not taken for ended, however often the other looks; and an entry of such a thread that has ended is
def raw(f):
    done = threading.Event()
    _thread.start_new_thread(lambda: (f(), done.set()), ())
    return lambda: done.wait(20)


def native(f):
    thread, callback = ctypes.c_ulong(), ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda p: (f(), None)[1])
    lib = ctypes.CDLL(None)
    lib.pthread_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    assert lib.pthread_create(ctypes.byref(thread), None, ctypes.cast(callback, ctypes.c_void_p), None) == 0
    return lambda: lib.pthread_join(thread, None) == 0 and callback is not None


out = Tensor()
for start in (raw,) if sys.platform == 'win32' else (raw, native):
    A, lib = lent('1', 1)
    t, wr._now, holds, looks = wr._lend_turn(0), time.perf_counter, threading.Event(), []
    real_prune = wr._lend_prune
    wr._lend_prune = lambda *a: (looks.append(threading.get_ident()), real_prune(*a))[1]

    def meanwhile():
        # (until the other read has looked 5 times)
        holds.set()
        until = time.monotonic() + 20
        while time.monotonic() < until and looks.count(main) < 5:
            time.sleep(0.001)
        lib.calls.append('the first ends')
    lib.meanwhile['lent'] = meanwhile
    ended = start(lambda: wr._read_gpu([('a.tif', [], out)], 'C', 1, None))
    holds.wait(20)
    wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
    ends, calls = ended(), lib.calls[lib.calls.index('the first ends') - 1:]
    check(ends and looks.count(main) >= 5 and calls == [(0, 600 * M), 'the first ends', (0, 600 * M)] and not A.used and left() == [(0, 0)],
          f'7 a read under way on a thread of {"_thread" if start is raw else "C++ code"}, another in line behind it: {calls}, looks {looks.count(main)}, left behind {left()}')

    class Entry:
        done, expires = False, None
    entry = Entry()
    start(lambda: (setattr(entry, 'owner', wr._lend_me()), t.queue.append(entry), t.flying.update({entry: None})))()
    until = time.monotonic() + 5
    while entry.owner() is not None and time.monotonic() < until:
        time.sleep(0.001)
    del lib.calls[:]
    began = time.monotonic()
    wr._read_gpu([('a.tif', [], out)], 'C', 1, None)
    took, wr._now, wr._lend_prune = time.monotonic() - began, clock.monotonic, real_prune
    check(lib.calls == [(0, 600 * M)] and took < 5 and not t.queue and not A.used,
          f'7 an entry left by a thread of {"_thread" if start is raw else "C++ code"} that has ended: the next read {lib.calls}, {"at once" if took < 5 else took}')

# 4: another thread of the program's makes tensors, hands them to a function and drops them, while reads on the main thread are
# short: each goes at once, as with CPPTIFF_GPU_LEND=0
class Made:
    def __init__(self, ends):
        self.ends = ends

    def __del__(self):
        self.ends.append(threading.get_ident())


def step(batch):
    end = time.perf_counter() + 1e-4
    while time.perf_counter() < end:
        pass


late = {}
for value in ('0', None):
    dev, A, lib = new(1088 * M, 600 * M, value)
    idle(A, 1024 * M)
    stop, count, sys._current_frames = threading.Event(), [0, 0], counted
    world.frames = 0

    def program_():
        while not stop.is_set():
            ends = []
            tensor = Made(ends)
            step([tensor])
            del tensor
            count[0] += 1
            count[1] += not ends
    other = threading.Thread(target=program_, daemon=True)
    other.start()
    until, reads = time.monotonic() + 1.0, 0
    while time.monotonic() < until or count[0] < 200:
        got = read(Tensor())
        reads += 1
        assert not got[1] and all(c[0] != 36 for c in got[0]), got
    stop.set()
    other.join()
    sys._current_frames = frames
    late[value or 'unset'] = (count[1], world.frames)
# (that the frames are looked at, and none is kept: the real look is threads_at_rest.h's, in one step of C)
check(all(v[0] == 0 for v in late.values()) and late['0'] == (0, 0) and late['unset'][1] > 0,
      f'4 tensors that another thread made and dropped as short reads went on, those that did not go at once and the looks at the threads\' frames, by CPPTIFF_GPU_LEND: {late}')

# 9
gc.disable()
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
out = Tensor()
ref = weakref.ref(out)
got = [[c[0] for c in read(out)[0]] for _ in range(3)]
del out
check(got == [[16, 36]] * 3 and ref() is None, f'9 {got}: the output is {"gone" if ref() is None else "KEPT"} once the program lets it go')
gc.enable()



# 3
class Model:
    # The models of the allocator, the device and the library, as Real
    def __init__(self, name):
        self.name = name

    def step(self):
        # (as the step before left it: a CuPy piece goes back once the program's last reference to it is gone)
        self.log.append(self.A.dev.free)

    def start(self, cap, kind, value):
        self.log = []
        self.A = new(cap, (100, 300, 609, 1200, 2474)[kind] * M, value)[1]

    def end(self):
        self.step()

    def malloc(self, n):
        self.step()
        try:
            return self.A.malloc(n) if self.name == 'PyTorch' else pool.malloc(n)
        except OutOfMemoryError:
            self.log.append('refused')
            return None

    def free(self, held):
        # (CuPy's: the caller's was the last reference)
        self.step()
        if self.name == 'PyTorch':
            self.A.free(held)

    def empty_cache(self):
        self.step()
        self.A.empty_cache()

    def read(self):
        self.step()
        calls, error = read(Tensor() if self.name == 'PyTorch' else Array())
        return any(c[0] == 36 for c in calls), bool(error)


# 11: CuPy's current stream and device as the program chose them, on two devices, the output on either
class There(Array):
    __module__ = 'cupy'
    device = CupyDevice(1)


def chosen(device, *how):
    # (on each device its own streams: used, entered, or used inside an entered one; then device made current, and on it a context of
    # the program's own. What undoes it)
    undo = []
    for d in (1, 0):
        CupyDevice(d).use()
        for i, (kind, s) in enumerate(how):
            s = s if s is not None else Stream(100 * (d + 1) + i, d)
            kept.append(s)
            if kind == 'use':
                s.use()
            else:
                s.__enter__()
                undo.append(s)
    CupyDevice(device).use()
    current.context = OWN + device

    def back():
        for s in reversed(undo):
            s.__exit__()
        for d in (1, 0):
            CupyDevice(d).use()
            Stream.null.use()
    return back


def refuses(n):
    raise OutOfMemory('the allocator failed')


def one_step(f, k, passed=None):
    # (f() with Ctrl+C before instruction k of the wrapper's own functions: where it came, or None where f() ran to its end. passed: gets
    # each instruction before it: its place, which is its function and its offset there, and its line)
    left, came = k, None

    def step(frame, event, arg):
        nonlocal left, came
        if frame.f_code.co_filename != wr.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and came is None:
            if left == 0:
                came = frame.f_code.co_name, frame.f_lineno
                raise KeyboardInterrupt('step')
            left -= 1
            if passed is not None:
                passed.append(((frame.f_code.co_name, frame.f_code.co_firstlineno, frame.f_lasti), frame.f_lineno))
        return step
    sys.settrace(step)
    try:
        f()
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
    return came


def at_each_step(f):
    # (f() with Ctrl+C before each instruction of the wrapper's own functions in turn, until it runs to its end: how many, and those
    # after which the streams or the device are not what they were)
    was, wrong = current.state(), []
    for k in range(5000):
        came = one_step(f, k)
        if current.state() != was:
            wrong.append(came or ('at its end', 0))
        if came is None:
            return k, wrong


def some_steps(f, kind, seen, g, most):
    # (as many instructions of f() as keep each place of the code, where trying all takes minutes, as most are the same ones in another
    # pass of a loop or in another call of the same kind: the first, the second and the last time that f() comes to a place, for each place
    # that no f() of this kind came to as often before (seen: how often, by kind and place), and up to most of the others, which g draws.
    # With each the function and line where Ctrl+C must then come. How many instructions f() has in all, too)
    passed, at = [], {}
    if one_step(f, -1, passed) is not None:
        raise AssertionError('stopped before its end')
    for k, (place, _) in enumerate(passed):
        at.setdefault(place, []).append(k)
    steps = set()
    for place, ks in at.items():
        if len(ks) > seen.get((kind, place), 0):
            seen[kind, place] = len(ks)
            steps.update((*ks[:2], ks[-1]))
    others = [k for k in range(len(passed)) if k not in steps]
    steps.update(g.sample(others, min(most, len(others))))
    return len(passed), [(k, (passed[k][0][0], passed[k][1])) for k in sorted(steps)] + [(len(passed), None)]


sys.modules['cupy'], kept, made_on, made_with = cupy, [], [], []
cupy.empty = lambda shape, dtype=None, order='C': (made_on.append((current.device, current.streams[current.device].ptr)), made_with.append(weakref.ref(current.streams[current.device]))) and 'array'
for what, how in (('no stream chosen', ()), ('s.use()', [('use', None)]), ('with s:', [('with', None)]), ('with s: t.use()', [('with', None), ('use', None)]),
                  ('s.use(); with t:', [('use', None), ('with', None)]), ('with s: with t:', [('with', None)] * 2), ('Stream.null.use()', [('use', Stream.null)]),
                  ('Stream.ptds.use()', [('use', Stream.ptds)]), ('with Stream.ptds:', [('with', Stream.ptds)]), ('with s: Stream.null.use()', [('with', None), ('use', Stream.null)])):
    wrong, borrowed, steps = [], 0, 0
    for device in (0, 1):
        for out in (Array(), There()):
            for value, pieces in ((None, (1024 * M,)), (None, (520 * M, 300 * M)), (None, ()), ('1', (1024 * M,)), ('0', (1024 * M,))):
                for own in (True, False):
                    A, lib = (lent(value, 0) if value == '1' else new(64 * M + sum(pieces), 600 * M, value)[1:])
                    if value != '1':
                        idle(A, *pieces)
                    back = chosen(device, *how)
                    if not own:
                        current.set_context(device + 1)
                    was, CupyDevice.made_current = current.state(), 0
                    got = read(out)
                    if out.device.id == device and CupyDevice.made_current:
                        wrong.append((device, value, pieces, own, 'the current device made current again'))
                    # (not beside a context of the program's own on the output's device, and by default on the default streams alone)
                    lends = pieces and value != '0' and not (own and out.device.id == device) and (value == '1' or current.streams[out.device.id].ptr < 2)
                    if any(n for _, n in got[0]) != bool(lends):
                        wrong.append((device, out.device.id, value, pieces, own, 'borrowed' if not lends else 'nothing borrowed', got))
                    borrowed += bool(lends)
                    if current.state() != was or got[1] or A.used:
                        wrong.append((device, out.device.id, value, pieces, own, got))
                    back()
        for stream in (None, 0, 2, 77, Stream(78, device), types.SimpleNamespace(cuda_stream=79)):
            back = chosen(device, *how)
            was, own = current.state(), current.streams[device].ptr
            del made_on[:]
            CupyDevice.made_current = 0
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                try:
                    wr._cupy_empty_on(cupy, stream, (1,), 'u1', 'C')
                except Warning as e:
                    wrong.append((device, 'a new array', stream, repr(e)))
            if (stream == 77 or hasattr(stream, 'cuda_stream')) and made_with[-1]() is not None:
                # (CuPy's MemoryAsync frees on that object while it lives, and the program's stream may be gone by then)
                wrong.append((device, 'a new array', stream, "the object made for the stream's handle is kept"))
            if CupyDevice.made_current:
                wrong.append((device, 'a new array', stream, 'the current device made current again'))
            want = own if stream is None else stream if isinstance(stream, int) else getattr(stream, 'cuda_stream', None) or stream.ptr
            if current.state() != was or made_on != [(device, want)]:
                wrong.append((device, 'a new array', stream, made_on[:]))
            back()
        # (an allocator that fails, and Ctrl+C at every step)
        A, lib = new(1088 * M, 600 * M)[1:]
        idle(A, 1024 * M)
        whole, whole_empty, back = cupy.cuda.alloc, cupy.empty, chosen(device, *how)
        was = current.state()
        for there in (0, 1):
            cupy.cuda.alloc, CupyDevice.made_current = refuses, 0
            try:
                wr._lend_alloc('cupy', 64 * M, there, 77)
                wrong.append('no error')
            except OutOfMemory:
                pass
            cupy.cuda.alloc = whole
            if there == device and CupyDevice.made_current:
                wrong.append((device, 'a block', 'the current device made current again'))
            if current.state() != was:
                wrong.append((device, there, 'after an error of the allocator'))
        cupy.empty = lambda *a, **k: refuses(1)
        try:
            wr._cupy_empty_on(cupy, 77, (1,), 'u1', 'C')
        except OutOfMemory:
            pass
        cupy.empty = whole_empty
        if current.state() != was:
            wrong.append((device, 'a new array, after an error of the allocator'))

        def borrow():
            grant = []
            try:
                wr._lend_alloc('cupy', 64 * M, 1 - device, 77, grant)
            finally:
                for held in grant:
                    held.mem.free()
        for f in (borrow, lambda: wr._cupy_empty_on(cupy, 77, (1,), 'u1', 'C')):
            k, at = at_each_step(f)
            steps += k
            wrong += [(device, 'Ctrl+C', *x) for x in at]
        if A.used:
            wrong.append('blocks out')
        back()
    check(not wrong and borrowed in (6, 18) and steps > 200, f"11 CuPy, {what}: its current streams and device after reads ({borrowed} borrowed), new arrays, errors and Ctrl+C at "
          f"{steps} steps: {'as before' if not wrong else f'CHANGED in {len(wrong)}: {wrong[:4]}'}")
# (gpu=True's array: in the context of the stream that the read goes on, given or CuPy's current one, where it is another one of the same GPU
# than the current; for a default stream, and a stream of another GPU, in the current one)
wrong, steps, whole_empty, made_in = [], 0, cupy.empty, []
stream_of.update({70: 1, 71: OWN, 72: 2})
cupy.empty = lambda *a, **k: made_in.append(current.context)
for now in (1, OWN):
    for h, want in ((70, 1), (71, OWN), (72, now), (0, now), (1, now), (2, now), (73, now)):
        for given in (True, False):
            back = chosen(0, ('use', None))
            current.set_context(now)
            if not given:
                Stream(h, 0).use()
            was, f = current.state(), lambda: wr._cupy_empty_on(cupy, h if given else None, (1,), 'u1', 'C')
            del made_in[:]
            f()
            if made_in != [want] or current.state() != was:
                wrong.append((now, h, given, made_in[:], was, current.state()))
            k, at = at_each_step(f)
            steps += k
            wrong += [(now, h, given, 'Ctrl+C', *x) for x in at]
            back()
stream_of.clear()
cupy.empty = whole_empty
check(not wrong and steps > 100, f"11 CuPy, a new array for a read on a stream of the GPU's own context or the program's, and Ctrl+C at {steps} steps: "
      f"{'in the context of the stream' if not wrong else f'WRONG in {len(wrong)}: {wrong[:4]}'}")
del cupy.empty
# (the questions a call asks on its memory's device: the device, the context and the streams afterwards as before, whatever comes in
# them, Ctrl+C at every step too, also for memory on another device; on a thread that has no context yet its device's)
for name, module, here, there in (('CuPy', 'cupy', Array(), There()), ('PyTorch', 'torch', Tensor(), TensorThere())):
    wrong, steps, current.whole = [], 0, name == 'CuPy'
    for device, out, own in ((0, here, True), (0, there, True), (1, here, True), (1, there, True), (0, here, False)):
        back, d = chosen(device, ('use', None)), out.device.id if name == 'CuPy' else out.device.index
        was = current.state()
        asked = [lambda: wr._check_library_stream(module, out.device, 'read'), lambda: wr._lend_capturing(module, d)]
        if name == 'CuPy':
            asked += [lambda: wr._stream_of(out), lambda: wr._lend_cached('cupy', d), lambda: wr._lend_stream_captured(77, d)]
        else:
            # (PyTorch's own copy goes to the tensor's device and back)
            moved = type('Moved', (type(out),), dict(__module__='torch', dim=lambda self: 3, contiguous=lambda self: torch.cuda._maybe_exchange_device(
                torch.cuda._exchange_device(self.device.index))))()
            asked.append(lambda: wr._gpu_copy(moved, 'C'))
        for f in asked:
            if own:
                CupyDevice.made_current = 0
                k, w = at_each_step(f)
                steps += k
                wrong += [(device, d, *x) for x in w]
                if d == device and CupyDevice.made_current:
                    wrong.append((device, 'the current device made current again'))
            elif name == 'CuPy':
                current.context = 0
                f()
                if current.context != device + 1:
                    wrong.append((device, 'no context made', current.context))
        current.context = OWN + device

        def fails():
            assert current.device == d
            raise OutOfMemory('in it')
        try:
            wr._on_cupy(cupy, d, fails) if name == 'CuPy' else wr._on_torch(torch, d, fails)
            wrong.append('no error')
        except OutOfMemory:
            pass
        if current.state() != was:
            wrong.append((device, d, 'after an error'))
        back()
    # (a program that uses GPU 1 alone and has not made it current: PyTorch notes that 0 is current, and GPU 0 has no context; a program
    # with a context of its own on GPU 0, which has no other. None is made there)
    for context, note in ((2, 0), (OWN, None)) if name == 'PyTorch' else ((OWN, None),):
        back = chosen(1, ('use', None))
        current.set_context(context)
        current.note, current.made = note, {1}
        was = current.state()
        for f in (lambda: wr._check_library_stream(module, there.device, 'read'), lambda: wr._lend_capturing(module, 1)):
            k, w = at_each_step(f)
            steps += k
            wrong += [('GPU 0 not used', context, *x) for x in w]
        if current.state() != was:
            wrong.append(('GPU 0 not used', context, was, current.state()))
        current.note = None
        current.made = {0, 1}
        back()
    # (a thread that has no context yet and whose device is GPU 0, which the program has not used: none is made there, and the
    # thread has none afterwards and is on GPU 0)
    back = chosen(1, ('use', None))
    for f in (lambda: wr._check_library_stream(module, there.device, 'read'), lambda: wr._lend_capturing(module, 1)):
        k = 0
        while k is not None:
            CupyDevice(0).use()
            current.set_context(0)
            current.note, current.made = None, {1}
            came = one_step(f, k)
            if current.torch_device() != 0 or current.made != {1} or current.kept or current.context or current.device:
                wrong.append(('a new thread', came, current.torch_device(), current.made, current.kept, current.context))
            k, steps = k + 1 if came else None, steps + 1
    current.note, current.made = None, {0, 1}
    back()
    # (and what is asked is asked with GPU 1 current for CUDA, too, where PyTorch only notes that it is, and with GPU 0's context current
    # where a thread had none and is on GPU 0)
    for d, context, note in ((1, 1, 1), (0, 0, None)) if name == 'PyTorch' else ((0, 0, None),):
        back = chosen(1, ('use', None))
        CupyDevice(0).use()
        current.set_context(context)
        current.note, seen = note, []
        (wr._on_cupy if name == 'CuPy' else wr._on_torch)(cupy if name == 'CuPy' else torch, d, lambda: seen.append((current.device, current.context)))
        if seen != [(d, d + 1)] or current.torch_device() != (0 if note is None else note):
            wrong.append(('current in it', d, context, note, seen, current.torch_device()))
        current.note = None
        back()
    # (a system whose driver cannot be asked by the wrapper itself: the device comes back, and with CuPy the program's own context)
    driver, wr._gpu_driver = wr._gpu_driver, lambda: None
    for context in (0, 1, OWN):
        back = chosen(1, ('use', None))
        for f in (lambda: wr._check_library_stream(module, there.device, 'read'), lambda: wr._lend_capturing(module, 1)):
            k = 0
            while k is not None:
                CupyDevice(0).use()
                current.set_context(context)
                came = one_step(f, k)
                if current.torch_device() != 0 or name == 'CuPy' and context and current.context != context:
                    wrong.append(('no driver', context, came, current.torch_device(), current.context))
                k, steps = k + 1 if came else None, steps + 1
        back()
    wr._gpu_driver = driver
    # (a PyTorch without the first of these two names, which are its own, or without both: a context may be made on a GPU not used, as its
    # own "with" does there; the current device and the program's own context come back all the same)
    for gone in (('_maybe_exchange_device',), ('_exchange_device', '_maybe_exchange_device')) if name == 'PyTorch' else ():
        names = {n: vars(torch.cuda).pop(n) for n in gone}
        for context, note, made in ((2, 0, {1}), (1, None, {0, 1}), (OWN, None, {1}), (OWN, None, {0, 1})):
            back = chosen(1, ('use', None))
            for f in (lambda: wr._check_library_stream(module, there.device, 'read'), lambda: wr._lend_capturing(module, 1)):
                k = 0
                while k is not None:
                    current.set_context(context)
                    current.note, current.made = note, set(made)
                    came = one_step(f, k)
                    if current.torch_device() != 0 or context >= OWN and current.context != context:
                        wrong.append((gone, context, note, came, current.torch_device(), current.context))
                    k, steps = k + 1 if came else None, steps + 1
            current.note, current.made = None, {0, 1}
            back()
        vars(torch.cuda).update(names)
    current.whole = True
    check(not wrong and steps > 100, f"11 {name}, questions on two devices, with a context of the program's own, an error in them and Ctrl+C at {steps} steps: "
          f"{'as before' if not wrong else f'CHANGED in {len(wrong)}: {wrong[:4]}'}")
# (data to write that must be copied first, in the device's primary context or one of the program's, with either current. With another than
# the primary one the libraries copy nothing: the host waits for the default stream of the data's context, the library's current one and
# the write's, and NumPy gets the bytes that the data spans, in its context, as the driver copies them. Else they copy it as ever. The
# context, the device and the streams are the program's afterwards, whatever came in it, Ctrl+C at every step too. Contiguous data in any
# context: no question at all. A batch's waits are made in the outs' context)
def noting(what, value=None):
    def f(*a, **k):
        did.append((what, current.context, *(getattr(x, 'value', x) for x in a if what in ('sync', 'asked'))))
        if what == raising[0]:
            raise OutOfMemory('in it')
        return value
    return f


def driver_copy(to, ptr, n):
    did.append(('to host', current.context))
    if raising[0] == 'to host':
        return 1
    ctypes.memmove(to.value, ptr.value, n.value)
    return 0


class Data(Array):
    # (seen: NumPy's view of the bytes in the data's place)
    __module__ = 'cupy'

    def __init__(self, view, device=0):
        self.seen, self.device, self.dtype, self.shape, self.strides = view, CupyDevice(device), view.dtype, view.shape, view.strides
        self.__cuda_array_interface__ = dict(view.__array_interface__, data=(view.__array_interface__['data'][0], False), strides=view.strides, version=3)


class TensorData(Tensor):
    __module__ = 'torch'

    def __init__(self, view, device=0):
        self.seen, self.device, self.dtype, self.shape = view, types.SimpleNamespace(index=device), f'torch.{view.dtype}', view.shape

    def stride(self):
        return tuple(n // self.seen.itemsize for n in self.seen.strides)

    def data_ptr(self):
        return self.seen.__array_interface__['data'][0]

    def dim(self):
        return self.seen.ndim

    def contiguous(self):
        return gpu_copy(self)


def gpu_copy(a):
    noting('copy')()
    return type(a)(copies)


did, raising, OTHER, got_host, only, stream_asks = [], [''], 2 * OWN, [], [None], Stream.is_capturing
Stream.is_capturing = lambda self: only[0] in (None, current.context) and stream_asks(self)
runtime, library_write, host_write, runtime_asks = cupy.cuda.runtime, wr.pybind11_write_tiff_gpu, wr.write_tiff, cupy.cuda.runtime.streamIsCapturing
vars(runtime).update(eventDisableTiming=2, eventCreateWithFlags=noting('event', 5), eventRecord=noting('record'), streamWaitEvent=noting('wait'), eventDestroy=noting('destroy'),
                     streamIsCapturing=lambda h: noting('asked', int(h == world.capturing and only[0] in (None, current.context)))(h))
wr.pybind11_write_tiff_gpu, wr.write_tiff = noting('write'), lambda name, data, *a: got_host.append((name, data, *a))
cupy.ascontiguousarray = gpu_copy
wr._check_named_stream, named_stub = check_named_stream, wr._check_named_stream
torch_asks = torch.cuda.current_stream, torch.cuda.is_current_stream_capturing
torch.cuda.current_stream, torch.cuda.is_current_stream_capturing = lambda d=None: types.SimpleNamespace(cuda_stream=100, synchronize=lambda: noting('sync')(100)), lambda: world.capturing == 100 and only[0] in (None, current.context)
cube, copies = np.arange(4 * 6 * 8, dtype='u2').reshape(4, 6, 8), np.zeros((4, 6, 8), 'u2')
views = [cube[:, ::-1], cube[::-1, ::-1, ::-1], cube.transpose(2, 0, 1), cube[1:3, ::2, ::-3], cube[2, ::-1], cube.T[::-1]]
# (current, the memory's, the memory's device. A thread without a context gets the primary one of its device by the questions before, as ever)
places = [(now, of, 0) for now in (1, OWN, OTHER) for of in (1, OWN)] + [(1, 2, 1), (OWN, 2, 1), (1, OWN + 1, 1), (0, 2, 1), (0, OWN, 0)]
# (Ctrl+C at a part of the steps, see some_steps. GPU_IDLE_SEED: another draw; GPU_IDLE_STEPS: another number a write, all from 5000 on)
draw, drawn = int(os.environ.get('GPU_IDLE_SEED') or random.randrange(10 ** 6)), int(os.environ.get('GPU_IDLE_STEPS') or 60)
for name, make in (('CuPy', Data), ('PyTorch', TensorData)):
    wrong, steps, of_all, seen, draws = [], 0, 0, {}, random.Random(draw)
    for alone in (False, True) if name == 'PyTorch' else (False,):
        # (alone: PyTorch without CuPy, whose streams then wait)
        if alone:
            sys.modules['cupy'] = None
            torch.cuda.Event = lambda: types.SimpleNamespace(record=noting('record'))
            torch.cuda.default_stream = lambda d: types.SimpleNamespace(wait_event=noting('wait'))
            torch.cuda.ExternalStream = lambda h, device: types.SimpleNamespace(wait_event=noting('wait'))
            torch.cuda.stream = lambda s: contextlib.nullcontext()
        for now, of, device in places:
            if name == 'PyTorch' and device and of < OWN:
                # (PyTorch's own way for a tensor on another GPU)
                continue
            if name == 'CuPy' and (now, device) == (0, 0):
                # (the thread has got the primary one by then: as (1, OWN, 0))
                continue
            new(64 * M, 600 * M, '0')
            whole = [cube, cube[2]]
            memory.clear()
            memory.update({v.__array_interface__['data'][0]: of for v in views + whole + [copies, cube[::-1]]})
            wr._gpu_primary.clear()
            back = chosen(0, ('use', None))
            current.made = {0, 1}
            current.set_context(now)
            # (the library's current stream on the data's device; PyTorch's in this test is one for all)
            # (whole: PyTorch's way to another GPU chooses it for the thread, too)
            current.whole = name == 'CuPy' or not device
            was, crossed = current.state(), of >= OWN or now >= OWN and not device
            own = current.streams[device].ptr if name == 'CuPy' else 100

            def write(view, stream=None, order='C'):
                del did[:], questions[:], got_host[:]
                wr._write_gpu('x.tif', make(view, device), 'zstd', 32, False, 3, order, stream)

            def is_as_before(*what):
                if (now, device) == (0, 0) and current.context == 1:
                    # (a thread without a context may keep the primary one, as ever)
                    current.set_context(0)
                if current.state() != was:
                    wrong.append((now, of, alone, *what, was[:6], current.state()[:6]))
                    CupyDevice(0).use()
                    current.set_context(now)
            # (2: the per-thread default stream, which is a context's too: waited for in each. 79: one of a second context of the program's own,
            # whose default stream is waited for as well)
            stream_of[79] = 3 * OWN
            for stream in (None, 0, 78) + ((2, 79) if crossed else ()):
                there_too = {now or 1, device + 1, of} | ({3 * OWN} if stream == 79 else set())
                for v in whole:
                    write(v, stream)
                    if questions or got_host or {'copy', 'record', 'wait', 'event', 'to host', 'sync'} & {x[0] for x in did}:
                        wrong.append((now, of, stream, 'contiguous data', did[:], questions[:]))
                    is_as_before('contiguous data')
                for v in views + ([cube.view('>u2')[::-1], cube.view('>u2')] if name == 'CuPy' and crossed else []):
                    write(v, stream)
                    where = {x[0]: x[1] for x in did}
                    if len(questions) != (1 if crossed else 3):
                        wrong.append((now, of, stream, 'questions', questions[:]))
                    if crossed:
                        waited = {x[2] for x in did if x[0] == 'sync' and x[1] == of}
                        # (in the current context and in the primary one, if those are others: for their default streams too)
                        there = [{x[2] for x in did if x[0] == 'sync' and x[1] == c} for c in there_too]
                        if (where.keys() & {'copy', 'record', 'wait', 'event', 'write'} or where.get('to host') != of or waited != {1, own or 1, (own if stream is None else stream) or 1}
                                or any(x != waited for x in there) or {x[1] for x in did if x[0] == 'sync'} != there_too
                                or len(got_host) != 1 or got_host[0][0] != 'x.tif' or got_host[0][2:] != ('zstd', 32, False, 3, 'C') or
                                got_host[0][1].dtype != v.dtype or not np.array_equal(got_host[0][1], v) or did.index(('to host', of)) != len(did) - 1):
                            wrong.append((now, of, stream, alone, 'copied data', did[:], got_host[:]))
                    elif {c for what, c, *_ in did if what in ('copy', 'event', 'record', 'wait', 'destroy')} != {of} or 'write' not in where or got_host:
                        wrong.append((now, of, stream, alone, 'copied data', did[:]))
                    else:
                        # (given another stream than the library's current one: that waits for its work before the copy, and it for the copy)
                        order = [x[0] for x in did if x[0] in ('record', 'wait', 'copy', 'write')]
                        want = ['copy', 'write'] if stream is None or (stream or 1) == (own or 1) else ['record', 'wait', 'copy', 'record', 'wait', 'write']
                        if [w for w, _ in itertools.groupby(order)] != want:
                            wrong.append((now, of, stream, alone, 'the order', order))
                    is_as_before('copied data')
                if not crossed:
                    # (the library's copy in a block that its pool kept from another context, where the write then runs: the host waits for the copy)
                    at = copies.__array_interface__['data'][0]
                    memory[at] = OTHER
                    write(views[0], stream)
                    if [x for x in did if x[0] in ('copy', 'sync', 'write')] != [('copy', of), ('sync', of, own), ('write', now)]:
                        wrong.append((now, of, stream, alone, "a copy in another context's block", did[:]))
                    memory[at] = of
                    is_as_before("a copy in another context's block")
                if name == 'CuPy' and stream is None:
                    # (a batch into memory of two streams: both asked about, and the one waited for on the other, in the memory's context)
                    first = types.SimpleNamespace(__cuda_array_interface__=dict(make(cube, device).__cuda_array_interface__, stream=55))
                    stream_of[own] = of
                    for outs in [first, make(cube, device)], [make(cube, device), first]:
                        del did[:]
                        asks_device, wr._device_of, asks_stream = wr._device_of, lambda out: device, Stream.is_capturing
                        Stream.is_capturing = lambda self: noting("CuPy's asked")() or asks_stream(self)
                        try:
                            wr._default_read_stream(outs, {})
                        finally:
                            wr._device_of, Stream.is_capturing = asks_device, asks_stream
                        if {x[1] for x in did} != {of} or not {'asked', 'record', 'wait'} <= {x[0] for x in did}:
                            wrong.append((now, of, 'a batch of two streams', did[:]))
                        is_as_before('a batch of two streams')
                    del stream_of[own]
                    # (a CuPy array and a PyTorch tensor, the second one's stream in another context than theirs: the host waits for it, once
                    # every stream has been asked about, and nothing is queued; none is waited for beside a capture on it)
                    mixed = [make(cube, device), TensorData(cube, device)]
                    current.streams[device].ptr = 177
                    for outs, h in ((mixed, 100), (mixed[::-1], 177)) if not device else ():
                        stream_of[h] = OTHER
                        for world.capturing in (None, h):
                            del did[:]
                            asks_device, wr._device_of = wr._device_of, lambda out: device
                            try:
                                wr._default_read_stream(outs, {})
                                refused = False
                            except wr.GpuError:
                                refused = True
                            finally:
                                wr._device_of = asks_device
                            if [x for x in did if x[0] != 'asked'] != ([] if refused else [('sync', now, h)]) or refused and world.capturing is None:
                                wrong.append((now, of, "a batch of two libraries' streams", h, world.capturing, refused, did[:]))
                            is_as_before("a batch of two libraries' streams")
                        world.capturing = None
                        del stream_of[h]
                    # (each library's default stream, CuPy's the per-thread one: that of the current context, for which the host waits where the
                    # memory is in another; and in the memory's the one waits for the other on the GPU. With both the same, that alone)
                    current.streams[device].ptr, torch_stream = 2, torch.cuda.current_stream
                    torch.cuda.current_stream = lambda d=None: types.SimpleNamespace(cuda_stream=0, synchronize=lambda: noting('sync')(0))
                    for outs, h in ((mixed, 0), (mixed[::-1], 2)) if not device else ():
                        del did[:]
                        asks_device, wr._device_of = wr._device_of, lambda out: device
                        try:
                            wr._default_read_stream(outs, {})
                        finally:
                            wr._device_of = asks_device
                        if [x for x in did if x[0] in ('sync', 'record', 'wait')] != [('sync', now, h)] * (now != of) + [('record', of), ('wait', of)]:
                            wrong.append((now, of, "a batch of two libraries' default streams", h, did[:]))
                        is_as_before("a batch of two libraries' default streams")
                    current.streams[device].ptr, torch.cuda.current_stream = own, torch_stream
                if name == 'PyTorch' and not device and of == 1:
                    # (memory that the driver names no context for, as PyTorch's expandable segments: the primary one's)
                    at = views[0].__array_interface__['data'][0]
                    named = memory.pop(at)
                    for _ in range(2):
                        write(views[0], stream)
                        where = {x[0]: x[1] for x in did}
                        if where.get('to host' if crossed else 'copy') != 1 or bool(got_host) != crossed or crossed and not np.array_equal(got_host[0][1], views[0]):
                            wrong.append((now, of, stream, alone, 'memory of no context', did[:], got_host[:]))
                        is_as_before('memory of no context')
                    memory[at] = named
                if name == 'PyTorch' and crossed:
                    # (values that PyTorch negates as it reads them)
                    for floats in np.arange(192, dtype='f4').reshape(4, 6, 8)[:, ::-1], np.arange(192, dtype='f4').reshape(4, 6, 8):
                        memory[floats.__array_interface__['data'][0]] = of
                        negated = type('Negated', (TensorData,), dict(__module__='torch', is_neg=lambda self: True))(floats, device)
                        del did[:], questions[:], got_host[:]
                        wr._write_gpu('x.tif', negated, 'zstd', 32, False, 3, 'C', stream)
                        if len(got_host) != 1 or not np.array_equal(got_host[0][1], -floats):
                            wrong.append((now, of, stream, alone, 'negated data', got_host[:]))
                        del did[:]
                        try:
                            wr._read_gpu([('x.tif', None, negated)], 'C', 1, stream)
                            wrong.append((now, of, stream, alone, 'read into a negated view'))
                        except ValueError as e:
                            if did or 'negated view' not in str(e):
                                wrong.append((now, of, stream, alone, 'read into a negated view', str(e), did[:]))
                for raising[0] in ('to host', 'sync') if crossed else ('copy',):
                    try:
                        write(views[1], stream)
                        wrong.append((now, of, stream, raising[0], 'no error'))
                    except (OutOfMemory, wr.GpuError):
                        pass
                    is_as_before('an error in the ' + raising[0])
                raising[0] = ''
                # (a stream that is being captured: nothing waited for, nothing copied)
                # (0: the default stream of the data's context. only: the library's current stream is one that is being captured in the
                # data's context alone, as a default stream is that context's: with PyTorch on another GPU asked for as that)
                for world.capturing, only[0] in {(own, None), (78 if stream == 78 else own, None), (0, None)} | ({(own, of)} if of != now and not (name == 'PyTorch' and device) else set()) if crossed and not alone else ():
                    try:
                        write(views[1], stream)
                        wrong.append((now, of, stream, 'captured', world.capturing, 'no error'))
                    except wr.GpuError as e:
                        if 'being captured' not in str(e) or got_host or {'sync', 'to host'} & {x[0] for x in did}:
                            wrong.append((now, of, stream, 'captured', world.capturing, str(e)[:200], did[:]))
                    is_as_before('captured')
                # (the default stream of the current context alone, of the primary one or of the stream's: whether work waits there cannot be told, so an error too)
                for only[0] in there_too - {of} if crossed and not alone else ():
                    world.capturing = 0
                    try:
                        write(views[1], stream)
                        wrong.append((now, of, stream, 'captured in', only[0], 'no error'))
                    except wr.GpuError as e:
                        if 'being captured' not in str(e) or got_host or {'sync', 'to host'} & {x[0] for x in did}:
                            wrong.append((now, of, stream, 'captured in', only[0], str(e)[:200], did[:]))
                    is_as_before('captured in another context')
                world.capturing, only[0] = None, None
                if stream not in (0, 2, 79):
                    def anew():
                        # (each run from the same state)
                        wr._gpu_primary.clear()
                        wr._lend_inside.discard(threading.get_ident())
                        write(views[1], stream)
                    in_all, tried = some_steps(anew, (crossed, alone), seen, draws, drawn)
                    is_as_before('all of its steps')
                    for k, expected in tried:
                        came = one_step(anew, k)
                        if came != expected:
                            wrong.append((now, of, stream, alone, 'step', k, came, 'not', expected))
                        is_as_before(came)
                    steps, of_all = steps + len(tried) - 1, of_all + in_all
            # (a number that is no handle, which crashed where a library was asked about it: refused with the same words on each way, before
            # anything is copied, waited for or queued)
            for way in (lambda: write(whole[0], -5), lambda: write(views[0], -5), lambda: wr._read_gpu([('x.tif', None, make(cube, device))], 'C', 1, -5)):
                del did[:], got_host[:]
                try:
                    way()
                    said = 'no error'
                except Exception as e:
                    said = f'{type(e).__name__}: {e}'
                if said != 'TypeError: stream must be a PyTorch or CuPy stream, or a CUDA stream handle, not -5' or got_host or {x[0] for x in did} - {'asked'}:
                    wrong.append((now, of, alone, 'a negative handle', said[:200], did[:]))
                is_as_before('a negative handle')
            if alone and not crossed:
                # (PyTorch's current stream the per-thread default one, which its events aren't sure to take: the driver makes it wait for
                # the stream given, and the host waits for the copy on it)
                torch_stream, by_driver = torch.cuda.current_stream, wr._driver_wait
                torch.cuda.current_stream = lambda d=None: types.SimpleNamespace(cuda_stream=2, synchronize=lambda: noting('sync')(2))
                wr._driver_wait = lambda driver, waiter, waited: did.append(('driver', current.context, waiter, waited))
                try:
                    for stream in (None, 2, 0, 78):
                        said = ''
                        try:
                            write(views[0], stream)
                        except wr.GpuError as e:
                            said = str(e)[:200]
                        want = [('copy', of), ('write', now)] if stream in (None, 2) else [('driver', of, 2, stream), ('copy', of), ('sync', of, 2), ('write', now)]
                        if said or [x for x in did if x[0] not in ('asked', 'destroy')] != want:
                            wrong.append((now, of, stream, 'the per-thread default stream current', said, did[:]))
                        is_as_before('the per-thread default stream current')
                finally:
                    torch.cuda.current_stream, wr._driver_wait = torch_stream, by_driver
            # (a batch's outs on two streams)
            if not (name == 'PyTorch' and device):
                del did[:]
                wr._wait_on_gpu(78, 0, device, of)
                if {c for what, c, *_ in did} != {of}:
                    wrong.append((now, of, 'a wait', did[:]))
                is_as_before('a wait')
            current.whole = True
            back()
        sys.modules['cupy'] = cupy
    came_to = len({place for _, place in seen})
    check(not wrong and came_to >= 1500, f"11 {name}, writes of data that must be copied, in the GPU's own or the program's CUDA context, and Ctrl+C at {came_to} places, "
          f"at {steps} of {of_all} steps (GPU_IDLE_SEED={draw}): "
          f"{'right' if not wrong else f'WRONG in {len(wrong)}: {wrong[:3]}'}")
wr.pybind11_write_tiff_gpu, wr.write_tiff, runtime.streamIsCapturing = library_write, host_write, runtime_asks
torch.cuda.current_stream, torch.cuda.is_current_stream_capturing = torch_asks
Stream.is_capturing = stream_asks
# (a program that uses PyTorch alone does not get CuPy loaded, where that is installed, for the streams and the devices of memory, but
# for the one stream that PyTorch has none for; and a CuPy that is broken makes no call fail that can do without it)
class NoCupy:
    asked = 0

    def find_spec(self, name, *a):
        if name == 'cupy':
            NoCupy.asked += 1
            raise RuntimeError('a broken CuPy')


memory.clear()
named, got = types.SimpleNamespace(__cuda_array_interface__=dict(Array.__cuda_array_interface__)), []
memory[1 << 30], finder = 1, NoCupy()
sys.meta_path.insert(0, finder)
del sys.modules['cupy']
try:
    driver, wr._gpu_driver = wr._gpu_driver, lambda: types.SimpleNamespace(cuPointerGetAttribute=lambda i, what, ptr: setattr(i._obj, 'value', 0) or 0 if what == 9 else 1)
    got.append((wr._device_of(named), NoCupy.asked))
    wr._gpu_driver = driver
    wr._check_named_stream(78, 0)
    wr._wait_on_gpu(78, 0, 0)
    got.append((NoCupy.asked, 'record' in dict(x[:2] for x in did[-2:])))
    try:
        wr._wait_on_gpu(78, 2, 0)
    except wr.GpuError as e:
        got.append(('without CuPy' in str(e), NoCupy.asked))
finally:
    sys.meta_path.remove(finder)
    sys.modules['cupy'] = cupy
check(got == [(0, 0), (0, True), (True, 1)], f'11 PyTorch alone, a broken CuPy installed: {got}')
# (a CuPy that another thread is just importing is waited for, not found half made)
import tempfile                                         # noqa: E402
with tempfile.TemporaryDirectory() as folder:
    os.mkdir(os.path.join(folder, 'cupy'))
    with open(os.path.join(folder, 'cupy', '__init__.py'), 'w') as f:
        f.write("import time, types\ntime.sleep(1)\nclass Device:\n    id = 0\n    def __init__(self, *a): pass\n    def use(self): pass\n"
                "cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(streamIsCapturing=lambda h: 0), Device=Device, driver=types.SimpleNamespace(ctxGetCurrent=lambda: 1))\n")
    p = subprocess.run([sys.executable, '-c', "import sys, threading, time, types\nsys.path.insert(0, sys.argv[1]); sys.modules['torch'] = types.ModuleType('torch')\n"
                        "from cpptiff import cpptiffwrappers as wr\nthreading.Thread(target=__import__, args=('cupy',)).start(); time.sleep(0.3)\nwr._check_named_stream(5, 0); print('answered')",
                        folder], capture_output=True, text=True, timeout=300)
check(p.stdout.split() == ['answered'], f'11 a stream asked about while another thread imports CuPy: {p.stdout.strip() or p.stderr.strip()[-200:]}')
wr._check_named_stream = named_stub
# (and no other way to another device in the wrapper's text than _cupy_on, _on_torch and _on_cupy: each of these calls cudaSetDevice. use()
# is looked for whatever it is called on, since a CuPy device may have any name)
with open(wr.__file__) as f:
    lines, where = [], ''
    for i, line in enumerate(f, 1):
        where = line.split('(')[0] if re.match(r'(def|class) ', line) else where
        if not line.lstrip().startswith('#'):
            lines.append((i, line.strip(), where))
found = [x[:2] for x in lines if re.search(r"\bwith\b.*\b[dD]evice(\([^()]*\))?\s*(as \w+\s*)?[,:]|\.mem_info\b|\bsetDevice\b", x[1])
         or x[2] not in ('def _cupy_on', 'def _on_torch') and re.search(r"\.use\(|\bset_device\b|_exchange_device\b", x[1])]
check(not found, f'11 the wrapper makes a device current in its helpers alone, not in these lines: {found[:5]}')


n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for name in ('CuPy', 'PyTorch'):
    if name == 'PyTorch':
        del sys.modules['cupy']
    runs, other = [], 0
    for seed in range(n):
        x, y = Model(name), Model(name)
        runs.append((program(seed, x, None), program(seed, y, '0')))
        other += other_memory(x.log, y.log)
    lent, worse = sum(a[1] > 0 for a, b in runs), sum(worse_than(a[0], b[0]) for a, b in runs)
    more, failed = sum(len(b[0]) > len(a[0]) for a, b in runs), [sum(r[i][2] for r in runs) for i in (0, 1)]
    check(not worse and not other and lent > n // 6 and failed[0] <= failed[1], f'3 {name}, {n} random programs, {lent} of them lent something: {worse} had a request '
          f'refused that CPPTIFF_GPU_LEND=0 serves, {more} had fewer refused, {other} found other memory free; reads that failed {failed[0]}, with 0 {failed[1]}')

# 9: 100 questions that only look: the same answer as the question after them, the allocator as it was, nothing out and nothing said
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    sys.modules['cupy'] = cupy
    for held, want in ((2048, 36), (200, 36), (8, -1)):
        dev, A, lib = new((held + 64) * M, 1024 * M)
        idle(A, held * M)
        lib.looks = 100
        calls, error = read(out)
        answers, same, used, notes = lib.looked
        took = [c[1] for c in calls if c[0] == 36]
        check(not error and calls[-1][0] == want and len(answers) == 1 and same and not used and not notes and ([a and a[1][0] for a in answers] == [(0, took[0])] if took else answers == {0}),
              f'9 {name}, {held} MiB idle: 100 looks said {answers}, then {calls}, the allocator as before: {same}, {used} blocks out, {notes} notes{error}')
# 9: the judge of two real runs with CuPy (tie): of two idle blocks of one size either may be taken, and nothing else may differ before
def steps(second, size=64 * M, lost=0):
    # (two blocks made and freed, the second one of size bytes, and half of one of them asked for; lost: gone from the device meanwhile)
    x, y, free, both = 1 << 30, 1 << 40, 836 * M - size, 64 * M + size
    return [('start', 900 * M, 0, 0, 0, 0, 0), ('request', 836 * M, 64 * M, 64 * M, x, 64 * M, 0), ('request', free, both, both, y, size, 0), ('free', free, both, size, 0, 0, x),
            ('free', free - lost, both, 0, 0, 0, y), ('request', free - lost, both, 32 * M, y if second else x, 32 * M, 0), ('refused', free - lost, both, 32 * M, 0, 0, 0)]


served = steps(False)[:-1] + [('served', *steps(False)[-1][1:])]
for what, a, b, want in (('two blocks of one size', steps(False), steps(True), (True, 5)), ('a block of another size', steps(False), steps(True, 96 * M), (False, 2)),
                         ('blocks of two sizes, the other one taken', steps(False, 96 * M), steps(True, 96 * M), (False, 5)),
                         ('memory gone from the device before', steps(False), steps(True, lost=4 * M), (False, 4)), ('a refusal alone', steps(False), served, (False, 6))):
    check(tie(a, b) == want, f'9 {what}: {tie(a, b)}')
# 9: and what it goes by (followed): a request that no idle block holds, for which two idle segments of its size together went back to the driver, so that the
# pool holds as much as before, wherever the new one lies; and a pool that asked the driver although an idle block holds the request, or that put a block
# where none is idle, is an error
idle_two = steps(False)[:5]
for what, step, want in (('a new segment for two that went', ('request', 772 * M, 128 * M, 128 * M, 1 << 50, 128 * M, 0), (2, 0, 128 * M)),
                         ('a new segment where one of the two was', ('request', 772 * M, 128 * M, 128 * M, 1 << 30, 128 * M, 0), (2, 0, 128 * M)),
                         ('a new segment beside an idle block that holds it', ('request', 772 * M, 128 * M, 64 * M, 1 << 50, 64 * M, 0), None),
                         ('a segment more beside an idle block that holds it', ('request', 708 * M, 192 * M, 64 * M, 1 << 50, 64 * M, 0), None),
                         ('a new segment, the pool larger by less', ('request', 772 * M, 160 * M, 128 * M, 1 << 50, 128 * M, 0), None),
                         ('a block not wholly in its segment', ('request', 772 * M, 128 * M, 64 * M, (1 << 30) + 32 * M, 64 * M, 0), None)):
    try:
        got = followed([*idle_two, step])[-1][1]
    except AssertionError as e:
        got = None if 'went otherwise' in str(e) else e
    check(got == want, f'9 {what}: {got}')

# 8: the threads that read_tiff_batch keeps are none of the program's: beside them a short read borrows as it does alone. While a batch runs, and ever after
# one was interrupted, whose requests go on there, and run code of the program's, they are threads like any others. What the requests held is let go of by the
# caller's thread
sys.modules['cupy'], wr._now = cupy, clock.monotonic
let_go, go, inside, on_host = [], threading.Event(), threading.Event(), wr.read_tiff


class Path:
    def __init__(self, waits=False):
        self.waits = waits

    def __fspath__(self):
        if self.waits and threading.current_thread() is not threading.main_thread():
            inside.set()
            go.wait(20)
        return __file__

    def __del__(self):
        let_go.append(threading.get_ident())


def reads_short(what, last):
    forbidden(what, lambda: None, calls=(16, last))


wr.read_tiff = lambda f, *a, **k: os.fspath(f)
many = max(2, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 2)
for i in range(200):
    wr.read_tiff_batch([(Path(), None) for _ in range(4)], num_threads=min(4, many))
reads_short('after read_tiff_batch into host memory, whose threads stay', 36)
check(set(let_go) == {threading.get_ident()} and len(let_go) == 800, f"8 the requests of 200 batches let go of on {'this thread' if len(set(let_go)) == 1 else 'OTHER threads'}")
# (as if a thread of the pool still held its task)
own_pool, tasks = wr._pool, []
wr._pool = lambda each: types.SimpleNamespace(submit=lambda f, *a: (tasks.append(f), own_pool(each).submit(f, *a))[1])
del let_go[:]
wr.read_tiff_batch([Path(), Path()], num_threads=2)
check(len(let_go) == 2 and tasks, f'8 let go of with the batch: {len(let_go)} of 2 requests, a thread of the pool still holding its task')
del tasks[:]
wr._pool = own_pool
wr.read_tiff = raising_once(ValueError('a damaged file'), wr.read_tiff)
try:
    wr.read_tiff_batch([Path(), Path()], num_threads=2)
except ValueError:
    reads_short('after a batch that failed', 36)
forbidden("a thread of the program's with the name of one of them, which waits", with_thread(lambda go: threading.Thread(target=go.wait, args=(5,), name='cpptiff1_0')), calls=(16, 36))
waiting, wr.wait = wr.wait, lambda futures: (inside.wait(20), _thread.interrupt_main(), time.sleep(1), waiting(futures))
wr.read_tiff = lambda f, *a, **k: os.fspath(f)
got = ''
try:
    wr.read_tiff_batch([Path(True), Path(True)], num_threads=2)
except KeyboardInterrupt:
    got = 'interrupted'
reads_short('after an interrupted batch, whose requests go on, and wait', 36)
go.set()
wr.wait, wr.read_tiff = waiting, on_host
wr.read_tiff_batch([])
time.sleep(0.2)
reads_short('later on, all of them done', 36)
check(got == 'interrupted', f'8 a batch interrupted: {got}')
check(not NotInstalled.asked, f'no check here had the wrapper import PyTorch or CuPy anew: {NotInstalled.asked[:3]}')
print('cpptiff idle memory tests', f'FAILED ({bad} checks)' if bad else 'PASSED')
sys.exit(bad > 0)
