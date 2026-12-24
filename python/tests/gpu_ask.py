"""GPU reads that ask PyTorch or CuPy for idle memory in the middle of their call (python/lender.h, _idle_lend in cpptiffwrappers.py), without a
GPU: the real binding and library on the stand-ins of the C++ tests for the driver and nvCOMP (tests/fakecuda.cpp, tests/fakenvcomp6.cpp), and
stand-ins for PyTorch and CuPy here, whose caches take their memory from that driver. Run by test_python.py where CPPTIFF_TEST_STANDINS names the
folder of both (build/fakecuda of a build with BUILD_TESTS), or by hand: CPPTIFF_TEST_STANDINS=build/fakecuda PYTHONPATH=python python
python/tests/gpu_ask.py [group ...]. Linux only. Exit code 0: every check of the groups passed, as many as there must be."""
import atexit
import builtins
import collections
import contextlib
import ctypes
import gc
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import warnings
import weakref

M = 1 << 20
HERE = os.path.abspath(__file__)
if 'CPPTIFF_ASK_CHILD' not in os.environ:
    # (the stand-ins are found as the process starts)
    folder = os.path.abspath(os.environ['CPPTIFF_TEST_STANDINS'])
    env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_') and not k.startswith('PYTORCH_')}
    env.update(CPPTIFF_ASK_CHILD='1', LD_LIBRARY_PATH=folder + ':' + os.environ.get('LD_LIBRARY_PATH', ''), CPPTIFF_GPU_STRICT='0',
               CPPTIFF_NVCOMP_LIBRARY=os.path.join(folder, 'libfakeNvcomp6.so'), OMP_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='', CPPTIFF_GPU_PROFILE='1')
    # (one process a group: what a group switches off stays so)
    GROUPS = 'values loop never binding conditions errors text back lost gc threads ends narrow last held given after little steady told uncounted late ending'.split()
    # (how many checks each has)
    WANT = dict(values=12, loop=4, never=4, binding=11, conditions=21, errors=23, text=5, back=9, lost=6, gc=6, threads=2, ends=2, narrow=14, last=36, held=8, given=12, after=2, little=4, steady=2, told=2, uncounted=6, late=8, ending=2)
    bad = 0
    # (these beside a list in a file of their own: a group that a merge of two changes to this file leaves out fails)
    if sys.argv[1:] in ([], ['list']):
        listed = {x.split()[0]: int(x.split()[1]) for x in open(os.path.join(os.path.dirname(HERE), 'gpu_ask_groups.txt'))}
        same = bool(listed) and listed == {g: WANT.get(g) for g in GROUPS} == WANT
        bad += not same
        print('ok  ' if same else 'FAIL', f'the {len(listed)} groups of gpu_ask_groups.txt' + ('' if same else f': {sorted(set(listed.items()) ^ set(WANT.items()))}, {sorted(set(listed) ^ set(GROUPS))}'))
    for g in [x for x in sys.argv[1:] if x != 'list'] or ([] if sys.argv[1:] else GROUPS):
        try:
            r = subprocess.run([sys.executable, HERE, g], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=640 if g == 'narrow' else 240)
            out, err, code = r.stdout, r.stderr, r.returncode
        except subprocess.TimeoutExpired as e:
            out, err, code = (e.stdout or b'').decode(errors='replace'), (e.stderr or b'').decode(errors='replace'), 'none: it did not end'
        n = sum(x.startswith('ok  ') for x in out.splitlines())
        print(out, end='')
        if code != 0 or n != WANT[g]:
            bad += 1
            print(f'FAIL {g}: exit code {code}, {n} of {WANT[g]} checks passed; {err[-1500:]}')
    sys.exit(bad != 0)

cuda = ctypes.CDLL('libcuda.so.1')
cuda.fake_free.argtypes = [ctypes.c_uint64]
cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
cuda.fake_used.restype = ctypes.c_uint64
PRIMARY = ctypes.c_void_p()
cuda.cuDevicePrimaryCtxRetain(ctypes.byref(PRIMARY), 0)


class OutOfMemoryError(RuntimeError):
    __module__ = 'torch'


class Cache:
    # An allocator: segments of the driver's, and which bytes of them are used. A request is served from the smallest idle piece that holds it, else
    # the device is asked
    def __init__(self):
        self.segs, self.used, self.made, self.gone = {}, {}, 0, 0

    def idle(self):
        got = []
        for a, n in self.segs.items():
            at = a
            for u in sorted(x for x in self.used if a <= x < a + n):
                if u > at:
                    got.append((u - at, at))
                at = u + self.used[u]
            if at < a + n:
                got.append((a + n - at, at))
        return sorted(got)

    def malloc(self, n, piece_only=None):
        fits = [p for p in self.idle() if p[0] >= n]
        if not fits:
            if piece_only is not None:
                piece_only()
            a = ctypes.c_uint64()
            if cuda.cuMemAlloc_v2(ctypes.byref(a), ctypes.c_size_t(n)):
                raise OutOfMemoryError('CUDA out of memory')
            self.made += 1
            self.segs[a.value] = n
            fits = [(n, a.value)]
        self.used[fits[0][1]] = n
        return fits[0][1]

    def free(self, a):
        del self.used[a]

    def give_back(self):
        # (its segments with nothing in use, to the device: what a refusal makes PyTorch's allocator and CuPy's pool do first)
        for a, n in list(self.segs.items()):
            if not any(a <= u < a + n for u in self.used):
                assert cuda.cuMemFree_v2(a) == 0
                self.gone += self.segs.pop(a)

    def state(self):
        return dict(self.segs), self.idle(), self.made


cache = Cache()
world = types.SimpleNamespace(node=None, history=False, capturing=False, active=None, hits={}, seen=[], freed=[], settings={'max_split_size': -1, 'roundup_power2_divisions': {}, 'expandable_segments': False})


def at(place, *what):
    # (what a check has happen at a place of the stand-ins, on the thread that is there; and that it was there)
    world.seen.append((place, threading.get_ident()))
    f = world.hits.get(place)
    if f is not None:
        f()


def raw_alloc(n, stream):
    at('alloc')
    assert stream == 0
    a = cache.malloc(n)
    at('had')
    return a


def raw_delete(a):
    at('free')
    cache.free(a)
    world.freed.append(a)
    at('gone')


def snapshot():
    at('snapshot')
    segs = []
    for a, n in cache.segs.items():
        blocks = sorted([(u, cache.used[u], 'active_allocated') for u in cache.used if a <= u < a + n] + [(b, m, 'inactive') for m, b in cache.idle() if a <= b < a + n])
        segs.append({'device': 0, 'address': a, 'stream': 0, 'segment_type': 'large', 'segment_pool_id': (0, 0), 'total_size': n, 'is_expandable': False,
                     'blocks': [{'size': m, 'state': s} for _, m, s in blocks]})
    return {'segments': segs, 'allocator_settings': world.settings}


def counted():
    # (PyTorch's counts: what it took from the device, what of that is in use, and the idle pieces beside something in use)
    whole = {a for a, n in cache.segs.items() if not any(a <= u < a + n for u in cache.used)}
    count = {'reserved_bytes': sum(cache.segs.values()), 'active_bytes': sum(cache.used.values()), 'inactive_split_bytes': sum(n for n, a in cache.idle() if a not in whole)}
    return {k: {'all': {'current': v, 'freed': cache.gone}} for k, v in count.items()}


class Anything:
    def __init__(self, *a, **k):
        self.cuda_stream = 0


def capturing():
    at('capturing')
    return world.capturing


trace = types.ModuleType('torch.cuda._gpu_trace')
trace.MemoryAllocationCallbacks, trace.StreamCreationCallbacks = types.SimpleNamespace(callback_list=[]), types.SimpleNamespace(callback_list=[])
torch = types.ModuleType('torch')
torch.cuda = types.SimpleNamespace(
    current_stream=Anything, set_stream=lambda s: None, default_stream=Anything, ExternalStream=Anything, Stream=Anything, current_device=lambda: 0, _exchange_device=lambda d: 0,
    _maybe_exchange_device=lambda d: 0, set_device=lambda d: None, memory_stats_as_nested_dict=lambda d=None: counted(), is_current_stream_capturing=capturing, get_allocator_backend=lambda: 'native',
    memory=types.SimpleNamespace(_snapshot=snapshot), is_initialized=lambda: True, caching_allocator_delete=raw_delete,
    caching_allocator_alloc=lambda n, device=None, stream=None: raw_alloc(n, stream))
torch._C = types.SimpleNamespace(
    _MemPoolContext=types.SimpleNamespace(active_pool=lambda: world.active), _current_autograd_node=lambda: world.node, _cuda_isHistoryEnabled=lambda: world.history,
    _cuda_cudaCachingAllocator_raw_alloc=raw_alloc, _cuda_cudaCachingAllocator_raw_delete=raw_delete)
sys.modules['torch'], sys.modules['torch.cuda._gpu_trace'] = torch, trace

import numpy as np                                      # noqa: E402
import cpptiff                                          # noqa: E402
from cpptiff import cpptiffwrappers as wr               # noqa: E402

# ---- the file, and its output on the stand-in's device
Z, Y, X = 64, 512, 1024
state = np.arange(Z * Y * X, dtype=np.uint32)
VALUES = ((state // 7 + state % 11) * np.uint32(2654435761) >> np.uint32(18)).astype(np.uint16).reshape(Z, Y, X)
del state
tmp = tempfile.TemporaryDirectory()
PATH = os.path.join(tmp.name, 'a.tif')
cpptiff.write_tiff(PATH, VALUES, compression='zstd')


class Tensor:
    __module__ = 'torch'
    is_cuda, dtype, shape, device = True, 'torch.uint16', (Z, Y, X), types.SimpleNamespace(index=0)

    def __init__(self):
        a = ctypes.c_uint64()
        cuda.fake_free(4096 * M)
        assert cuda.cuMemAlloc_v2(ctypes.byref(a), ctypes.c_size_t(VALUES.nbytes)) == 0
        self.at = a.value
        self.data = np.frombuffer((ctypes.c_char * VALUES.nbytes).from_address(self.at), dtype=np.uint16).reshape(VALUES.shape)

    def stride(self):
        return (Y * X, X, 1)

    def data_ptr(self):
        return self.at


class Array(Tensor):
    __module__ = 'cupy'
    device = types.SimpleNamespace(id=0)
    is_cuda = False

    @property
    def __cuda_array_interface__(self):
        return {'data': (self.at, False), 'shape': VALUES.shape, 'typestr': '<u2', 'version': 3, 'strides': None}


# ---- CuPy: a pool, with hooks that are a thread's own
class MemoryHook:
    name, own = 'MemoryHook', threading.local()

    def __enter__(self):
        self.hooks()[self.name] = self
        return self

    def __exit__(self, *a):
        del self.hooks()[self.name]

    @classmethod
    def hooks(cls):
        return cls.own.__dict__.setdefault('hooks', {})


class PooledMemory:
    def __init__(self, a):
        self.ptr = a

    def free(self):
        if self.ptr:
            at('freeing')
        a, self.ptr = self.ptr, 0
        if a:
            raw_delete(a)

    __del__ = free


class Chunk:
    def __init__(self, a):
        self.mem, self.ptr = PooledMemory(a), a


def plain(n):
    pass


class MemoryPool:
    __slots__ = ('over', 'limit', '__weakref__')

    def __init__(self, over=plain):
        self.over, self.limit = over, 0

    def malloc(self, n):
        at('alloc')

        def missed():
            for h in list(MemoryHook.hooks().values()):
                h.alloc_preprocess(device_id=0, mem_size=n)
        return Chunk(cache.malloc(n, missed))

    def get_limit(self):
        return self.limit

    def total_bytes(self):
        at('total')
        return sum(cache.segs.values())

    def free_bytes(self):
        at('snapshot')
        return sum(n for n, _ in cache.idle())


class Stream:
    def __init__(self, ptr=0):
        self.ptr = ptr

    def __enter__(self):
        return self

    __exit__ = use = lambda self, *a: None

    def is_capturing(self):
        return capturing()


class Device:
    def __init__(self, d=0):
        self.id = 0

    def __int__(self):
        return 0

    def use(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


Stream.null = Stream()


def current_context():
    c = ctypes.c_void_p()
    cuda.cuCtxGetCurrent(ctypes.byref(c))
    return c.value or 0


def make_cupy():
    global cupy, pool
    pool, cupy = MemoryPool(), types.ModuleType('cupy')
    cupy.cuda = types.SimpleNamespace(
        Device=Device, MemoryPool=MemoryPool, MemoryHook=MemoryHook, Stream=Stream, ExternalStream=Stream, get_current_stream=lambda: Stream.null,
        get_allocator=lambda: pool.malloc, alloc=lambda n: pool.malloc(n), driver=types.SimpleNamespace(ctxGetCurrent=current_context, ctxSetCurrent=lambda c: cuda.cuCtxSetCurrent(ctypes.c_void_p(c))),
        runtime=types.SimpleNamespace(streamIsCapturing=lambda h: int(world.capturing)))
    sys.modules['cupy'], sys.modules['cupy.cuda.memory'] = cupy, types.ModuleType('cupy.cuda.memory')
    sys.modules['cupy.cuda.memory'].PooledMemory = PooledMemory


def check(ok, what):
    print('ok  ' if ok else 'FAIL', what, flush=True)


# ---- a read
SHORT, PIECE = 40 * M, 256 * M
cuda.cuCtxSetCurrent(PRIMARY)
ME = threading.get_ident()


def hooks(text):
    os.environ['CPPTIFF_GPU_TEST_FAIL'] = text
    wr._lend_off = None


class Said:
    # What the library (its descriptor) and the wrapper wrote to stderr meanwhile
    def __enter__(self):
        sys.stderr.flush()
        self.kept, self.file = os.dup(2), tempfile.TemporaryFile()
        os.dup2(self.file.fileno(), 2)
        return self

    def __exit__(self, *a):
        sys.stderr.flush()
        os.dup2(self.kept, 2)
        os.close(self.kept)
        self.file.seek(0)
        self.text = self.file.read().decode(errors='replace')
        self.file.close()


def read(out, free=SHORT, path=PATH, **more):
    # One read of the file: (whether the values are right, its error, what was written to stderr, the warnings)
    out.data[:] = 0
    cuda.fake_free(free)
    del world.seen[:], world.freed[:]
    error = ''
    ending = sys.is_finalizing()    # (then the modules are gone that the warnings need)
    with contextlib.nullcontext([]) if ending else warnings.catch_warnings(record=True) as warned, Said() as said:
        if not ending:
            warnings.simplefilter('always')
        try:
            cpptiff.read_tiff(path, out=out, num_threads=2, **more)
        except Exception as e:
            error = f'{type(e).__name__}: {e}'
            at_, where = e.__traceback__, []
            while ending and at_:
                where.append(f'{at_.tb_frame.f_code.co_name}:{at_.tb_lineno}')
                at_ = at_.tb_next
            error += ' ' + ' '.join(where) if ending else ''
    warned = [str(w.message) for w in warned]
    return bool((out.data == VALUES).all()), error, said.text, warned


def borrowed(r):
    return r[0] and not r[1] and 'borrowed: yes' in r[2]


def none(r):
    # (right, and nothing borrowed; whether an allocator was asked is world.seen's)
    return r[0] and not r[1] and 'borrowed: no' in r[2]


def asked():
    return [p for p, _ in world.seen]


def fill(*pieces):
    # Pieces of these sizes left idle in the cache, from a device that has room for them
    cuda.fake_free(4096 * M)
    for a in [cache.malloc(n) for n in pieces]:
        cache.free(a)


def begin(kind=Tensor, switch='borrow:1', piece=PIECE):
    # A program that has read before, with room, so that nvCOMP has started, and whose allocator holds an idle piece
    hooks('')
    out = kind()
    for i in range(3):
        r = read(out, SHORT if i else 4096 * M)
        assert r[0] and 'borrowed: no' in r[2], r
        if not i:
            cpptiff.gpu_release_buffers()
    if piece:
        fill(piece)
    if switch:
        hooks(switch)
    return out


def values():
    make_cupy()
    for kind, name in ((Tensor, 'PyTorch'), (Array, 'CuPy')):
        cache.segs.clear()
        out = begin(kind)
        before = cache.state()
        for i in range(2):
            r = read(out)
            check(borrowed(r) and cache.state() == before and len(world.freed) == 1 and f'that {name} held idle' in r[2] and not cache.used and not r[3],
                  f'values: {name}, a short read borrows, right, and the block is back: {r[1:]}, {asked()}')
        check(all(t != ME for p, t in world.seen if p in ('alloc', 'free', 'snapshot')), f'values: {name} is asked on another thread')
        r = read(out, 4096 * M)
        check(r[0] and not r[1] and 'short: no' in r[2] and not world.seen or kind is Array and asked() == ['capturing'] or asked() == ['capturing'],
              f'values: {name}, a read with room asks no allocator: {asked()}, {r[1:]}')
        # (a piece too small for the whole read: a smaller offer. The read with room kept buffers that hold it: given up)
        cpptiff.gpu_release_buffers()
        cache.segs.clear()
        fill(100 * M)
        r = read(out)
        check(borrowed(r) and not cache.used, f'values: {name}, 100 MiB idle: {r[1:]}')
        cache.segs.clear()
        fill(4 * M)
        before = cache.state()
        r = read(out)
        check(none(r) and cache.state() == before and 'not worth borrowing' in r[2], f'values: {name}, 4 MiB idle: nothing borrowed, the device not asked: {r[1:]}')


def loop():
    # (the forecast decides, told what each way takes)
    out = begin(switch='borrow:2,fixzero:60,fixlent:10,lendsays:0,countcold:1,waits:0')
    got = [read(out) for _ in range(40)]
    said = [r[2] for r in got]
    n = sum(map(borrowed, got))
    check(all(r[0] and not r[1] for r in got) and n >= 1 and not cache.used and cache.made == 1, f'loop: 40 reads that win by it: {n} borrowed, all right, the device asked {cache.made} times for the cache')
    out = begin(switch='borrow:2,sayslend:0,lendsays:0,countcold:1,waits:0')
    got = [read(out) for _ in range(40)]
    said += [r[2] for r in got]
    check(all(map(none, got)) and not cache.used, f'loop: 40 reads that the forecast says no of: {sum(map(borrowed, got))} borrowed, all right {all(r[0] for r in got)}')
    # (the file is in memory: hardly a read may count as one that waited for its storage, which teaches the forecast nothing)
    if PATH.startswith('/dev/shm/'):
        waited = sum('it waited for its storage' in s for s in said)
        check(all('cpp-tiff lending' in s for s in said) and waited <= len(said) // 20, f'loop: {waited} of {len(said)} reads from memory waited for their storage, {sum("| taught |" in s for s in said)} taught')
    else:
        check(True, 'loop: (the files are not in memory here)')
    # (another thread there: none may)
    hooks('borrow:1')
    end = threading.Event()
    t = threading.Thread(target=end.wait)
    t.start()
    got = [read(out) for _ in range(40)]
    end.set()
    t.join()
    check(all(map(none, got)) and any('other thread' in r[2] for r in got) and not cache.used, f'loop: 40 reads beside a thread: {sum(map(borrowed, got))} borrowed, all right {all(r[0] for r in got)}')


def never():
    # (as shipped, with CPPTIFF_GPU_LEND=0, and with borrow:3, the library's old question: no lender is given or none is asked)
    calls, real = [], wr.pybind11_read_tiff_gpu

    def noting(*a):
        calls.append(a[5:])
        return real(*a)
    out = begin(switch='')
    wr.pybind11_read_tiff_gpu = noting
    for what, hook, value in (('as shipped', '', None), ('0', 'borrow:1', '0'), ('borrow:3', 'borrow:3', None)):
        if value:
            os.environ['CPPTIFF_GPU_LEND'] = value
        hooks(hook)
        del calls[:]
        r = read(out)
        os.environ.pop('CPPTIFF_GPU_LEND', None)
        check(none(r) and not cache.used and 'snapshot' not in asked() and calls and (what == 'borrow:3' or calls == [(-1,)]), f'never: {what}: {r[1:]}, {calls}')
    # (CPPTIFF_GPU_KEEP_MB no longer turns it off)
    os.environ['CPPTIFF_GPU_KEEP_MB'] = '1024'
    hooks('borrow:1')
    r = read(out)
    check(borrowed(r), f'never: CPPTIFF_GPU_KEEP_MB set: {r[1:]}')


def request(out, path=PATH):
    return [(path, [], out.at, '<u2', list(VALUES.shape))]


def raw(out, lender, box, lend=-1, mem=0, size=0, path=PATH):
    # The binding by itself: its outcome, and the error
    outcome, calls = [None, 0, 0, False, None], {}
    calls[id(outcome)] = outcome
    kept, error = [], None
    cuda.fake_free(SHORT)
    with Said():
        try:
            wr.pybind11_read_tiff_gpu(request(out, path), 'C', 2, 0, (outcome, [out], kept, calls), lend, mem, size, lender, box)
        except Exception as e:
            error = e.with_traceback(None)
    return outcome, calls, kept, error


def binding():
    # (what belongs to the call is given by value: temporaries that nothing else holds)
    out = begin()
    got = []
    for _ in range(3):
        o, calls, kept, error = raw(out, (lambda *a: wr._idle_lend('torch', *a), lambda *a: wr._idle_back(*a), int('0')), [])
        got.append((o[0], o[4] and o[4][:2], calls, kept, error))
    check(got == [(True, (3, 0), {}, [], None)] * 3 and not cache.used, f'binding: temporaries for lender and box: {got}')
    o, calls, kept, error = raw(out, None, None)
    check(o[0] is True and o[4] is None and not calls, f'binding: None for both: {o}, {error}')
    # (one that is none: refused before the library, nothing kept)
    wrong = [((lambda: 0,), []), ((1, 2, 3, 4, 5), []), (5, []), ((len, len), None), ((len, len), [1]), ((len, len, 'x'), [])]
    left = []
    for lender, box in wrong:
        mine = Tensor()
        gone = weakref.ref(mine)
        o, calls, kept, error = raw(mine, lender, box)
        left.append((o[0], calls, kept, error is not None and type(error).__name__ in ('ValueError', 'RuntimeError', 'TypeError')))
        del mine, error
        left[-1] += (gone() is None,)
    check(all(x == (None, {}, [], True, True) for x in left), f'binding: a lender that is none is refused, and no output kept: {left}')
    # (a kind that the library does not have: nobody lends)
    o, calls, kept, error = raw(out, (len, len, 4), [])
    check(o[0] is True and o[4][0] == 0 and not calls, f'binding: a lender of kind 4: {o}, {error}')
    # (a file exchanged for one of fewer slices once the binding has looked at it, by the lender's kind, which is taken after that: the library refuses the
    # read by the output's bytes, nothing written and nobody asked, also where a block was lent before the read)
    class Kind:
        def __index__(self):
            os.replace(PATH + '.other', PATH + '.named')
            return 0
    left = []
    for lend in (-1, 0):
        shutil.copy(PATH, PATH + '.named')
        cpptiff.write_tiff(PATH + '.other', VALUES[:-1], compression='zstd')
        out.data[:] = 7
        block = cache.malloc(PIECE) if lend == 0 else None
        heard = []
        o, calls, kept, error = raw(out, (lambda *a: heard.append(a) or 0, len, Kind()), [], lend, *((block, PIECE) if block else ()), path=PATH + '.named')
        left.append((o[0], calls, kept, heard, error, bool((out.data == 7).all())))
        if block:
            cache.free(block)
    os.remove(PATH + '.named')
    check(all('was changed while it was read' in str(x[0]) and x[1:4] == ({}, [], []) and type(x[4]) is RuntimeError and x[5] for x in left) and not cache.used, f'binding: a file exchanged after the binding looked at it: {left}')
    # (a read that fails after a question: its own error, the block back; as the pieces are looked at, and as the read is laid out in them)
    for k in (0, 1):
        hooks(f'borrow:1,lent:{k}')
        o, calls, kept, error = raw(out, wr._IDLE_LENDERS['torch'], [])
        check(not cache.used and not calls and not kept and o[4] is not None and o[4][0] in (2, 4), f'binding: a failure once the block is had ({k}): {o}, {error}')
    hooks('borrow:1')
    r = read(out)
    check(borrowed(r), f'binding: the read after it borrows: {r[1:]}')
    # (-1 once pybind11_gpu_would_serve was told a piece's bytes: it would serve once the read's bytes are there: they are read, and the same lender is asked
    # again. -1 alone: no, whatever an earlier question said)
    for says, times in ((True, 2), (-1, 1), ((-1, 'x'), 1)):
        heard, serve = [], sys.modules['cpptiff.cpptiff'].pybind11_gpu_would_serve

        def lend(*a):
            heard.append((len(a[5]), a[7]))
            if says is True and a[7]:
                serve(a[5][0][0])
            return 0 if not a[7] else -1 if says is True else says
        o, calls, kept, error = raw(out, (lend, lambda *a: heard.append('back')), [])
        check(o[0] is True and heard[0][0] > 1 and heard[0][1] and heard[1:] == [(1, 0)] * (times - 1) and o[4][:2] == ((1, 0) if times == 2 else (1, 10) if says == -1 else (1, 8)),
              f'binding: the answer {says}: {heard}, {o}, {error}')


def conditions():
    make_cupy()
    out = begin()

    def off(what, set_, unset, kind=None, where='', asks=None, **more):
        set_()
        try:
            r = read(kind or out, **more)
            which = asked()
        finally:
            unset()
        check(none(r) and not cache.used and where in r[2] and 'alloc' not in which and (asks is None or asks == ('snapshot' in which)),
              f'conditions: {what}: nothing borrowed: {r[1:]}, {which}')
        hooks('borrow:1')

    def setting(o, name, value):
        was = getattr(o, name)
        return (lambda: setattr(o, name, value)), (lambda: setattr(o, name, was))
    # (d8) a list of callbacks
    for name in ('MemoryAllocationCallbacks', 'StreamCreationCallbacks'):
        off(f'a callback in {name}', lambda: getattr(trace, name).callback_list.append(len), lambda: getattr(trace, name).callback_list.clear(), where='_gpu_trace', asks=False)
    off('inside backward()', *setting(world, 'node', object()), where='backward()', asks=False)
    off('a memory history', *setting(world, 'history', True), where='history', asks=False)
    off("a pool of the program's", *setting(world, 'active', (1, 0)), where='memory pool', asks=False)
    off('a setting of the allocator', *setting(world, 'settings', dict(world.settings, max_split_size=64 * M)), where='max_split_size_mb')
    # (d6) a CUDA context of the program's own is current, on that GPU
    mine = ctypes.create_string_buffer(64)
    off("a context of the program's own", lambda: cuda.cuCtxSetCurrent(ctypes.cast(mine, ctypes.c_void_p)), lambda: cuda.cuCtxSetCurrent(PRIMARY), where='CUDA context', asks=False)
    check(current_context() == PRIMARY.value, "conditions: the calling thread's context is as it was")
    # (Qt, a monitoring tool, a thread of C++ code)
    off('Qt is loaded', lambda: sys.modules.__setitem__('PyQt6', types.ModuleType('PyQt6')), lambda: sys.modules.pop('PyQt6'), where='PyQt6', asks=False)
    if hasattr(sys, 'monitoring'):
        off('a monitoring tool', lambda: sys.monitoring.use_tool_id(3, 'mine'), lambda: sys.monitoring.free_tool_id(3), where='monitoring', asks=False)
    else:
        check(True, 'conditions: (no sys.monitoring)')
    go, there = threading.Event(), threading.Event()
    CALL = ctypes.CFUNCTYPE(None)

    @CALL
    def held():
        there.set()
        go.wait(60)
    threads = []

    def start():
        # (pthread_create: Python does not count it)
        t = ctypes.c_ulong()
        libc = ctypes.CDLL(None)
        entry = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda p: held() or None)
        threads.append((t, entry, libc))
        assert libc.pthread_create(ctypes.byref(t), None, entry, None) == 0
        there.wait(30)

    def stop():
        go.set()
        t, _, libc = threads[0]
        libc.pthread_join(t, None)
    off('a thread that Python did not start', start, stop, where='did not start', asks=False)
    # (a read on another thread: the main one runs beside it, so no allocator is asked)
    got = []
    t = threading.Thread(target=lambda: got.append((read(out), asked())))
    t.start()
    t.join()
    check(none(got[0][0]) and got[0][1] in ([], ['capturing']) and '1 other thread running' in got[0][0][2], f'conditions: a read off the main thread asks no allocator: {got}')
    # (inside an allocator's work)
    noted = []
    wr._lend_noted(lambda: noted.append((read(out), asked())))()
    check(none(noted[0][0]) and 'snapshot' not in noted[0][1], f'conditions: a read inside an allocator: {noted}')
    # CuPy
    array = Array()
    r = read(array)
    check(borrowed(r), f'conditions: CuPy borrows: {r[1:]}')

    # (two pieces: what the pool says is idle is more than any piece holds, and the device is not asked)
    kept = dict(cache.segs)
    cache.segs.clear()
    fill(80 * M, 80 * M)
    made = cache.made
    r = read(array)
    check(borrowed(r) and cache.made == made and not cache.used and not wr._idle_off, f'conditions: CuPy, two pieces of 80 MiB: {r[1:]}, the device asked {cache.made - made} times')
    cache.segs.clear()
    cache.segs.update(kept)

    # (d7) a pool of a class of the program's, which calls it
    class Own(MemoryPool):
        __slots__ = ()

        def malloc(self, n):
            at('own')
            return MemoryPool.malloc(self, n)
    global pool
    was = pool
    pool = Own()
    r = read(array)
    check(none(r) and not {'own', 'alloc', 'snapshot'} & set(asked()) and "class of the program's own" in r[2], f"conditions: a pool of a class of the program's: not asked: {r[1:]}, {asked()}")
    pool = MemoryPool(lambda n: None)
    r = read(array)
    check(none(r) and 'alloc' not in asked() and "CuPy's own allocator" in r[2], f"conditions: a pool over the program's allocator: {r[1:]}, {asked()}")
    pool = was
    pool.limit = 1
    r = read(array)
    check(none(r) and 'limit' in r[2], f'conditions: a pool with a limit: {r[1:]}')
    pool.limit = 0

    # (d8) a hook of the program's on the main thread keeps it away no longer, and is not called
    class Mine(MemoryHook):
        name, called = 'mine', []

        def alloc_preprocess(self, **k):
            self.called.append(threading.get_ident())
    with Mine():
        r = read(array)
    check(borrowed(r) and not Mine.called, f'conditions: a CuPy hook on the main thread: the piece borrowed, the hook not called: {r[1:]}, {Mine.called}')
    # (a stream of CuPy's own: its handle can be a new stream's)
    s = ctypes.c_void_p()
    cuda.cuStreamCreate(ctypes.byref(s), 1)
    r = read(array, stream=s.value)
    check(none(r) and "CuPy's default one" in r[2] and 'alloc' not in asked(), f'conditions: a stream of CuPy: {r[1:]}')
    # (a signal handler and a trace function are the calling thread's: they keep nothing away, and do not run while the block is out)
    sys.settrace(lambda *a: None)
    try:
        r = read(out)
    finally:
        sys.settrace(None)
    check(borrowed(r), f"conditions: a trace function on the main thread: {r[1:]}")


def errors():
    # (d1, d2, d5) an error that says that the allocator is not as known: one warning, that allocator off on that GPU, the values right
    make_cupy()
    out, array = begin(), Array()
    fake = type('TypeError', (Exception,), {})

    def raising(e, place=''):
        def f():
            # (total: the pool's own sum, asked for once more with the block out)
            if place != 'total' or cache.used:
                raise e
        return f
    # (PyTorch's snapshot and its request; CuPy's pool once the block is had)
    for place, to in (('snapshot', out), ('alloc', out), ('total', array)):
        for e in (TypeError('x'), AttributeError('x'), NameError('x'), KeyError('x'), IndexError('x')):
            world.hits[place] = raising(e, place)
            one = read(to)
            two = read(to)
            world.hits.clear()
            off = dict(wr._idle_shut)
            check(one[0] and two[0] and not one[1] + two[1] and len(one[3]) == 1 and type(e).__name__ in one[3][0] and not two[3] and off == {(type(to).__module__, 0): True} and not cache.used and
                  'borrowed: no' in one[2] and 'snapshot' not in asked(), f'errors: {type(e).__name__} at {place}: one warning, nothing asked after it: {one[1:]}, {two[1:]}, {off}')
            wr._idle_shut.clear()
            hooks('borrow:1')
    # (a class of the program's own of that name, or a refusal)
    for e in (fake('x'), OutOfMemoryError('x'), RuntimeError('x')):
        world.hits['alloc'] = raising(e)
        r = read(out)
        world.hits.clear()
        check(none(r) and not r[3] and not wr._idle_shut and not cache.used and 'nothing borrowed' in r[2], f'errors: {type(e).__module__}.{type(e).__name__} as it is asked: no warning: {r[1:]}')
    hooks('borrow:1')
    # (in the question for a capture, asked only where a stream is given)
    s = ctypes.c_void_p()
    cuda.cuStreamCreate(ctypes.byref(s), 1)
    seen = []

    def second():
        # (the first question is the wrapper's own check of the stream given)
        seen.append(1)
        raise AttributeError('capture')
    was, wr._check_named_stream = wr._check_named_stream, lambda *a, **k: None
    del sys.modules['cupy']
    world.hits['capturing'] = second
    r = read(out, stream=s.value)
    world.hits.clear()
    wr._check_named_stream = was
    check(r[0] and not r[1] and len(r[3]) == 1 and 'AttributeError: capture' in r[3][0] and seen and ('torch', 0) in wr._idle_shut, f'errors: in the question for a capture: {r[1:]}, {seen}')
    # (in the look at the threads, before any allocator is asked)
    wr._idle_shut.clear()
    was, wr._idle_alone = wr._idle_alone, lambda caller: caller.x
    one = read(out)
    wr._idle_alone = was
    two = read(out)
    check(none(one) and len(one[3]) == 1 and 'AttributeError' in one[3][0] and none(two) and not two[3] and 'snapshot' not in asked(), f'errors: as the threads are looked at: {one[1:]}, {two[1:]}')
    # (d5) CuPy's error leaves PyTorch on that GPU as it was
    wr._idle_shut.clear()
    sys.modules['cupy'] = cupy
    world.hits['alloc'] = raising(TypeError('x'))
    one = read(array)
    world.hits.clear()
    two, three = read(array), read(out)
    check(len(one[3]) == 1 and 'CuPy on GPU 0' in one[3][0] and none(two) and borrowed(three), f"errors: CuPy's: PyTorch still borrows there, CuPy not: {one[1:]}, {two[1:]}, {three[1:]}")
    # (where warnings are errors the read is still done)
    wr._idle_shut.clear()
    world.hits['alloc'] = raising(TypeError('x'))
    out.data[:] = 0
    cuda.fake_free(SHORT)
    error = None
    with warnings.catch_warnings(), Said():
        warnings.simplefilter('error')
        try:
            cpptiff.read_tiff(PATH, out=out, num_threads=2)
        except Exception as e:
            error = e
    world.hits.clear()
    check(error is None and (out.data == VALUES).all() and not cache.used, f'errors: warnings as errors: {error!r}')
    wr._idle_shut.clear()
    hooks('borrow:1')
    r = read(out)
    check(borrowed(r), f'errors: and it borrows again: {r[1:]}')


def text():
    # (d9) an error's text is asked for once the block is back
    make_cupy()
    out, array = begin(), Array()
    out_as_asked = []

    class Tells(RuntimeError):
        def __str__(self):
            out_as_asked.append(len(cache.used))
            with open(PATH, 'rb') as f:
                return f'read {len(f.read(4))}'

    class Unknown(Tells, TypeError):
        pass

    def fails(e, place):
        def f():
            if place != 'total' or cache.used:
                world.hits.pop(place, None)
                raise e
        return f
    # (once the block is had; as it goes back: once it is back, and before, so that it goes back at the second try)
    for place, e, to in (('total', Tells(), array), ('total', Unknown(), array), ('gone', Tells(), out), ('freeing', Tells(), array)):
        world.hits[place] = fails(e, place)
        r = read(to)
        world.hits.clear()
        wr._idle_shut.clear()
        cache.used.clear()
        hooks('borrow:1')
        check(r[0] and not r[1] and out_as_asked and not any(out_as_asked) and 'read 4' in r[2] + ''.join(r[3]), f'text: {type(e).__name__} at {place}: blocks out as it was asked for {out_as_asked}: {r[1:]}')
        del out_as_asked[:]
    # (and nothing on stderr from the thread that asks: closed, or replaced by one that needs the calling thread)
    real, sys.stderr, wrote = sys.stderr, None, []

    class Mine(io.StringIO):
        def write(self, s):
            wrote.append((threading.get_ident(), len(cache.used)))
            return len(s)
    out.data[:] = 0
    cuda.fake_free(SHORT)
    cpptiff.read_tiff(PATH, out=out, num_threads=2)
    ok = (out.data == VALUES).all()
    sys.stderr = Mine()
    cuda.fake_free(SHORT)
    cpptiff.read_tiff(PATH, out=out, num_threads=2)
    sys.stderr = real
    check(ok and wrote and all(w == (ME, 0) for w in wrote) and not cache.used, f'text: stderr closed, and one of the program: written {set(wrote)}')


def back():
    # (d4) an allocator that does not take its block back: said once, one block kept, and no second question
    # (CuPy's, which can be asked again; PyTorch's, whose address is given out of hand first, so that it is never freed twice, below)
    make_cupy()
    for e in (RuntimeError('no'), AttributeError('no')):
        out = begin(Array)
        kept = len(wr._kept_after_lost_work)

        def fails():
            raise e
        world.hits['freeing'] = fails
        got = [read(out) for _ in range(3)]
        world.hits.clear()
        check([borrowed(got[0]), none(got[1]), none(got[2])] == [True] * 3 and [len(r[3]) for r in got] == [1, 0, 0] and 'could not be given back' in got[0][3][0] and 'no' in got[0][3][0],
              f'back: {type(e).__name__}, three reads: said once: {[r[1:] for r in got]}')
        check(len(cache.used) == 1 and len(wr._kept_after_lost_work) == kept + 1 and 'snapshot' not in asked(), f'back: one block kept, nobody asked again: {len(cache.used)}, {len(wr._kept_after_lost_work) - kept}')
        cache.used.clear()
        wr._idle_shut.clear()
    # (once only: it is given back at the second try, and the allocator is off all the same)
    out = begin(Array)

    def once():
        world.hits.clear()
        raise RuntimeError('once')
    world.hits['freeing'] = once
    one, two = read(out), read(out)
    check(borrowed(one) and not cache.used and len(one[3]) == 1 and 'stays in use' not in one[3][0] and none(two), f'back: raises once: back at the second try: {one[1:]}, {two[1:]}')
    wr._idle_shut.clear()
    out = begin()
    kept = len(cache.used)

    def refuses():
        raise RuntimeError('no')
    world.hits['free'] = refuses
    got = [read(out) for _ in range(3)]
    world.hits.clear()
    check([borrowed(got[0]), none(got[1]), none(got[2])] == [True] * 3 and [len(r[3]) for r in got] == [1, 0, 0] and 'RuntimeError: no' in got[0][3][0] and len(cache.used) == kept + 1 and
          'snapshot' not in asked(), f'back: PyTorch does not take it: said once, one block lost, nobody asked again: {[r[1:] for r in got]}, {len(cache.used)}')
    cache.used.clear()
    wr._idle_shut.clear()
    # (a block of memory that is not an idle piece: given back, said once, off)
    hooks('borrow:1')
    real = cache.malloc

    def elsewhere(n, piece_only=None):
        idle = [cache.used.setdefault(a, m) and a for m, a in cache.idle()]
        a = real(n)
        for i in idle:
            del cache.used[i]
        return a
    cache.malloc = elsewhere
    cuda.fake_free(1024 * M)
    out.data[:] = 0
    one = read(out, 160 * M)
    cache.malloc = real
    two = read(out)
    check(one[0] and not one[1] and not cache.used and 'no longer borrow idle memory from PyTorch' in one[2] and none(two) and 'alloc' not in asked(), f'back: a block from elsewhere: {one[1:]}, {two[1:]}')
    wr._idle_off.clear()
    # (what the library does not take)
    hooks('borrow:1')
    cache.segs.clear()
    fill(PIECE)
    alloc = torch._C._cuda_cudaCachingAllocator_raw_alloc
    own = np.zeros(PIECE + 4096, np.uint8)
    base = (own.ctypes.data + 4095) // 4096 * 4096
    cache.segs[base] = PIECE
    cache.segs.pop(next(a for a in cache.segs if a != base))
    one, two = read(out), read(out)
    check(one[0] and not one[1] and not cache.used and 'of no use' in one[2] and none(two) and 'alloc' not in asked() and alloc, f'back: memory that is not the GPU\'s: {one[1:]}, {two[1:]}')
    check(wr._lend_unlendable == {(0, Tensor)}, f'back: and not tried again: {wr._lend_unlendable}')


def lost():
    # Work that may still run: the block is kept until the library says that it has ended
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '1'
    out = begin()

    def hang():
        cuda.fake_hang(1)
    world.hits['had'] = hang
    r = read(out)
    world.hits.clear()
    check('may still write into out' in r[1] and len(cache.used) == 1 and not world.freed, f'lost: the block is kept: {r[1:]}, {len(cache.used)} out')
    check(sum(k is out for k in wr._kept_after_lost_work) >= 1 and any(e[2] == 'torch' for e in wr._lend_kept), f'lost: and the output: {wr._lend_kept}')
    check(not r[3] and not wr._idle_shut and gc.isenabled() and gc.get_threshold()[0] > 0, f'lost: no warning, collection as it was: {r[3]}, {gc.get_threshold()}')
    r = read(out)
    check('snapshot' not in asked() and len(cache.used) == 1, f'lost: the next read asks nobody: {r[1:]}')
    cuda.fake_hang(0)
    end = time.monotonic() + 20
    while cache.used and time.monotonic() < end:
        r = read(out)
        time.sleep(0.05)
    check(not cache.used and r[0] and not wr._lend_kept, f'lost: back once the work has ended: {r[1:]}, {wr._lend_kept}')
    check(not any(k is not None for k in wr._kept_after_lost_work), f'lost: nothing kept then: {wr._kept_after_lost_work}')


def collection():
    out = begin()
    ran, on = [], []

    class Finalizer:
        def __init__(self):
            self.me = self

        def __del__(self):
            ran.append((len(cache.used), threading.get_ident()))

    def litter():
        on.append((gc.get_threshold()[0], gc.isenabled()))
        for _ in range(60):
            Finalizer()
            [[] for _ in range(20)]
    was = gc.get_threshold()
    for places in (('snapshot', 'had', 'free'), ('gone',)):
        gc.collect()
        for p in places:
            world.hits[p] = litter
        gc.set_threshold(5, 1, 1)
        asked_for = gc.get_threshold()      # (Python 3.14 answers 0 for the third)
        try:
            r = read(out)
            after = gc.get_threshold(), gc.isenabled()
        finally:
            gc.set_threshold(*was)
        world.hits.clear()
        gc.collect()
        check(borrowed(r) and ran and all(x == (0, ME) for x in ran) and all(x == (0, True) for x in on) and after == (asked_for, True),
              f'gc: finalizers at {places}: {len(ran)} ran, on {set(ran)}; collection {set(on)}, after it {after}')
        del ran[:], on[:]
    # (as the program has it: off, a threshold of 0, and one that it sets meanwhile)
    gc.disable()
    r = read(out)
    ok = borrowed(r) and not gc.isenabled() and gc.get_threshold() == was
    gc.enable()
    check(ok, f'gc: off by the program stays off: {gc.get_threshold()}')
    gc.set_threshold(0)
    r = read(out)
    ok = borrowed(r) and gc.get_threshold()[0] == 0
    gc.set_threshold(*was)
    check(ok, 'gc: a threshold of 0 stays')
    # (no import, and nothing asked of threading.current_thread, on the thread that asks)
    real, imports = builtins.__import__, []

    def noting(name, *a, **k):
        if threading.get_ident() != ME:
            imports.append(name)
        return real(name, *a, **k)
    before = set(threading._active)
    builtins.__import__ = noting
    try:
        r = read(out)
    finally:
        builtins.__import__ = real
    check(borrowed(r) and not imports and set(threading._active) == before, f'gc: imports on the thread that asks: {imports}')
    # (nothing of the call is left: its output goes as its last name does)
    gone = weakref.ref(out)
    gc.disable()
    del out
    left = gone() is not None
    gc.enable()
    check(not left, 'gc: the output goes with its last name')


def threads():
    # (d3) two threads that end reads at once
    failed = []
    said, wr._idle_say = [], lambda text: said.append(text)

    def ends(k):
        try:
            for i in range(20000):
                wr._idle_notes.append(f'{k} {i}')
                wr._idle_heard()
        except Exception as e:
            failed.append(e)
    was = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    ts = [threading.Thread(target=ends, args=(k,)) for k in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    sys.setswitchinterval(was)
    check(not failed and len(said) == 40000 and not wr._idle_notes, f'threads: two that empty the notes at once: {failed}, {len(said)}')
    # (a list that another thread empties between the look and the step)

    class Emptied(list):
        def __len__(self):
            return 1

        __bool__ = __len__
    notes, wr._idle_notes = wr._idle_notes, Emptied()
    try:
        wr._idle_heard()
        ok = True
    except IndexError:
        ok = False
    wr._idle_notes = notes
    check(ok, 'threads: the note gone before it was taken')


def ends():
    # As Python ends (d4): a read in an exit function borrows; one in a finalizer that the last collection calls asks nobody; both processes end
    code = r"""
import sys, os
sys.argv, __file__ = ['gpu_ask.py'], %r
exec(compile(open(__file__).read().split('# ---- the ' + 'groups')[0], 'gpu_ask.py', 'exec'))
out = begin()
# (its folder must be there to the end: the test removes it)
tmp._finalizer.detach()
# (whether the library got a lender to ask: a thread that asks for the GIL as Python ends is ended there, unheard)
hooks('borrow:1,lendsays:0')
class Last:
    def __del__(self):
        r = read(out)
        asked_it = 'questions 1' in r[2]
        os.write(1, f'{sys.is_finalizing()} {r[0]} {borrowed(r)} {asked_it} {len(cache.used)}\n'.encode())
        os.write(2, r[1].encode())
last = Last()
if sys.argv and %r == 'exit':
    import atexit
    atexit.register(last.__del__)
    Last.__del__ = lambda self: None
else:
    # (in a cycle, so that the last collection ends it, while the modules are there; later no read can import torch)
    last.me = last
    del last
"""
    for how, want in (('exit', 'False True True True 0'), ('last', 'True True False False 0')):
        try:
            with tempfile.TemporaryDirectory() as there:
                r = subprocess.run([sys.executable, '-c', code % (HERE, how)], env=dict(os.environ, TMPDIR=there), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=60)
            got = r.returncode, r.stdout.strip(), r.stderr[-600:]
        except subprocess.TimeoutExpired:
            got = 'it did not end', '', ''
        check(got[:2] == (0, want), f'ends: {how}: {got}')


def sweep():
    # Two reads of 16 MiB one after the other, in a context of their own, over the free memory in steps of a page: a line for each. nvCOMP not started, its
    # start's memory taken by the module that the library loads for that (the sign 1) or not (0), and started
    nv = ctypes.CDLL(os.environ['CPPTIFF_NVCOMP_LIBRARY'])
    nv.fake_start.argtypes = cuda.fake_moduletakes.argtypes = [ctypes.c_size_t]
    cuda.fake_pinnedheld.restype = ctypes.c_uint64
    nv.fake_decodes.restype = ctypes.c_long
    part = VALUES[:16]
    file = os.path.join(tmp.name, 'part.tif')
    cpptiff.write_tiff(file, part, compression='zstd')

    class Small(Tensor):
        __module__, shape = 'torch', part.shape

        def __init__(self):
            a = ctypes.c_uint64()
            cuda.fake_free(4096 * M)
            assert cuda.cuMemAlloc_v2(ctypes.byref(a), ctypes.c_size_t(part.nbytes)) == 0
            self.at = a.value
            self.data = np.frombuffer((ctypes.c_char * part.nbytes).from_address(self.at), dtype=np.uint16).reshape(part.shape)

    # (an allocator that has nothing idle and gets nothing from the device)
    def nothing():
        raise OutOfMemoryError('CUDA out of memory')

    world.hits['alloc'] = nothing
    for state in range(3):
        for free in range(2 if state == 2 else 10, 102 if state == 2 else 192, 2):
            cuda.fake_reset()
            cuda.cuCtxSetCurrent(PRIMARY)
            cache.segs.clear()
            nv.fake_start((2 if state == 1 else 40) * M)
            cuda.fake_moduletakes(40 * M if state == 1 else 0)
            out = Small()
            if state == 2:
                cpptiff.read_tiff(file, out=out, num_threads=2)
                cpptiff.gpu_release_buffers()
            cuda.fake_free(free * M)
            # (the first two reads, and at every tenth amount the 40th too)
            for i in range(40 if free % 20 == 10 else 2):
                out.data[:] = 0
                nv.fake_decodes()
                error = ''
                with Said() as said:
                    try:
                        cpptiff.read_tiff(file, out=out, num_threads=2)
                    except Exception as e:
                        error = f'{type(e).__name__}: {e}'
                if 1 < i < 39:
                    continue
                # (of a read that the wrapper calls more than once, the last call's line)
                n = [x.split(',')[0] for x in said.text.split('batches: ')[1:]]
                print('S', state, free, i, '|', nv.fake_decodes(), 'by nvCOMP,', n[-1] if n else 'no', 'parts,', (cuda.fake_used() - part.nbytes) >> 10, 'KiB,', cuda.fake_pinnedheld() >> 10, 'pinned,',
                      'started' if nv.fake_started() else 'not started', 'BORROWED' if 'borrowed: yes' in said.text else '', '' if (out.data == part).all() else 'WRONG', error, '|', len(n), 'calls')


def narrow():
    # A read that is lent nothing goes as with 0, over the amounts of free memory around what nvCOMP's start needs beside its buffers: with 1 and an allocator
    # that has nothing idle, and with nothing set, every loan refused
    got = {}
    code = 'import sys\nsys.argv, __file__ = ["gpu_ask.py"], %r\nexec(compile(open(__file__).read().split("# ---- the " + "groups")[0], "gpu_ask.py", "exec"))\nos.environ["CPPTIFF_GPU_TEST_FAIL"] = %r\nsweep()\n'
    for arm, switch, hook in (('0', '0', ''), ('1', '1', ''), ('nothing set', None, 'borrow:2,sayslend:1'), ('0 strict', '0', ''), ('1 strict', '1', '')):
        env = {k: v for k, v in os.environ.items() if k != 'CPPTIFF_GPU_LEND'}
        strict = arm.endswith('strict')
        if strict:
            env['CPPTIFF_GPU_STRICT'] = '1'
        if switch:
            env['CPPTIFF_GPU_LEND'] = switch
        r = subprocess.run([sys.executable, '-c', code % (HERE, hook)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=200)
        got[arm] = {tuple(x.split('|')[0].split()[1:]): x.split('|')[1:] for x in r.stdout.splitlines() if x.startswith('S ')}
        check(r.returncode == 0 and len(got[arm]) == 2 * (91 + 91 + 50) + 10 + 10 + 5 and not any('BORROWED' in x[0] or ('WRONG' in x[0]) != ('GpuError' in x[0]) or 'Error' in x[0] and not strict for x in got[arm].values()), f'narrow: {arm}: {len(got[arm])} reads, right: {r.stderr[-900:]}')
    def said(arm, k, like):
        # (what a read left and said, less what the wrapper adds to an error; of the first read with 1 not the memory held after it: a kind's first read, whose
        # need is not known yet, frees what it made)
        t = got[arm].get(k, ['none'])[0].split('; the Python wrapper ran it')[0].split('; if PyTorch or CuPy holds')[0].strip()
        t = re.sub(r"[^ ]*part[.]tif", 'part.tif', t)
        return re.sub(r'[0-9]+ KiB', 'KiB', t) if like.startswith('1') and k[2] == '0' else t

    for arm in ('1', 'nothing set', '1 strict'):
        zero = '0 strict' if arm.endswith('strict') else '0'
        for state, name in enumerate(('nvCOMP not started, the sign 0', 'the sign 1', 'started')):
            cells = [k for k in got['0'] if k[0] == str(state)]
            other = [k for k in cells if said(arm, k, arm) != said(zero, k, arm)]
            ways = {got[zero][k][0] for k in cells}
            check(cells and not other and len(ways) > 2, f'narrow: {arm}, {name}: {len(other)} of {len(cells)} reads otherwise than with 0, whose go in {len(ways)} ways'
                  + ''.join(f'\n     {k[1]} MiB free, read {k[2]}: {zero}:{got[zero][k][0]}; {arm}:{got[arm].get(k, ["none"])}' for k in other[:12]))



SIZED = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): cpp-tiff freed its own kept GPU buffers first'
START = "GPU: Not enough GPU memory for this read (90 MiB more needed (40 MiB of it for nvCOMP's start on this GPU), 1 MiB free): cpp-tiff freed its own kept GPU buffers first"
STRICT = ('GPU: "a.tif": its zstd or deflate strips would be decoded on the host, since GPU memory is too short for nvCOMP\'s start on this GPU (10 MiB free of the '
          '40 MiB its first use there needs once, which nvCOMP takes from the GPU itself, not from memory that PyTorch or CuPy caches); it is tried again once that much is free (CPPTIFF_GPU_STRICT)')
# (every way in which the library says that a read lacks GPU memory with no work left running)
SHORTS = {
    'sized': SIZED, 'the start': START, 'strict': STRICT,
    'the smallest part': SIZED.replace(' free)', ' free, for its smallest part)'),
    'the driver said otherwise': 'GPU: Not enough GPU memory for this read (9 MiB needed; the driver reported 20 MiB free but could not allocate it): cpp-tiff freed its own kept GPU buffers first',
    'its setup': 'GPU: Not enough GPU memory for this read (1 MiB free, for its setup): cpp-tiff has made no GPU buffers of its own in this CUDA context yet'}


def last():
    # A read that nobody lends to is made a last time as with CPPTIFF_GPU_LEND=0, out of the line, and those like it go so at once for a while: the wrapper with a
    # stand-in for the binding, which notes how the library was called each time and answers as a check wants
    seen, lock = [], threading.Lock()

    def library(answer):
        def run(lend, ptr, nbytes, book):
            outcome, keep, kept, calls = book
            outcome[0] = False
            with lock:
                seen.append((lend, nbytes >> 20))
            err, outcome[1] = answer(lend, nbytes)
            outcome[0] = err or True
            calls.pop(id(outcome), None)
            if err:
                raise RuntimeError(err)
        return run

    out = Tensor()
    NEED = 100 * M

    def read(answer, nbytes=64 * M):
        del seen[:]
        try:
            wr._lent_call(library(answer), out, 'r', nbytes, 0, [out], None)
            return ''
        except RuntimeError as e:
            return str(e)

    def refuse():
        raise OutOfMemoryError('CUDA out of memory')

    known = wr._lend_nothing_cached

    def anew(lends, holds=False):
        # (holds: its allocator has idle memory, too little for a loan. One that has none is told so to the library, whose run is as with 0 then,
        # and is not made again)
        wr._lend_nothing_cached = (lambda device, chain: 0) if holds else known
        cache.segs.clear()
        cuda.fake_free(4096 * M)
        for d in (wr._lend_vain, wr._lend_hints, wr._lend_small, wr._lend_start, wr._lend_short, wr._lend_nothing, wr._lend_refused):
            d.clear()
        world.hits.pop('alloc', None)
        if not lends:
            world.hits['alloc'] = refuse
        os.environ['CPPTIFF_GPU_STRICT'] = '0'

    # (how long: 50 times its own work up to a minute, 50 times all up to 5 s, twice the last one up to 5 s)
    now = wr._now

    def left(k):
        return round(wr._lend_vain[k].until - now(), 1)
    key = ('r', 'torch', 0, 27)
    anew(True)
    got = []
    for own, whole in ((1, 1), (2, 2), (0, 3), (0, 0.02)):
        wr._lend_vain.clear()
        wr._lend_in_vain(key, own, whole, now())
        got.append(left(key))
    check(got == [50.0, 60.0, 5.0, 1.0], f'last: the pause after 1 s and 2 s of its own work, 3 s and 20 ms of waits: {got}')
    wr._lend_vain.clear()
    got = []
    for i in range(6):
        wr._lend_in_vain(key, 0.004, 0.01, now())
        got.append(left(key))
    check(got == [0.5, 1.0, 2.0, 4.0, 5.0, 5.0], f'last: one after another in vain: {got}')
    wr._lend_vain.clear()
    began = now()
    got = []
    for own in (0.02, 0.004, 0.004, 0.004, 0.04):
        wr._lend_in_vain(key, own, own, began)
        got.append(left(key))
    check(got == [1.0, 1.0, 1.0, 1.0, 2.0], f'last: five in vain at once: {got}')
    small, other = ('r', 'torch', 0, 24), ('r', 'cupy', 0, 24)
    wr._lend_vain.clear()
    for k in (small, other, key):
        wr._lend_in_vain(k, 0.02, 0.02, now())
    wr._lend_vain_over(key)
    first = (key in wr._lend_vain, left(small) <= 0, left(other))
    wr._lend_in_vain(small, 0.02, 0.02, now())
    second = left(small)
    wr._lend_vain_over(key)
    third = left(small)
    check(first == (False, True, 1.0) and second == third == 2.0, f'last: a loan to a larger read ends a pause once, its length kept, not that of another allocator: {first}, {second}, {third}')
    # (one of eight reads that come as it ends asks; once its answer is there, the next one)
    wr._lend_vain.clear()
    wr._lend_in_vain(key, 0, 0, now())
    reads = [types.SimpleNamespace(key=key, mark=None) for _ in range(8)]
    got, go = [], threading.Barrier(8)

    def comes(q):
        go.wait()
        got.append(wr._lend_vain_waits(q))
    each = [threading.Thread(target=comes, args=(q,)) for q in reads]
    for t in each:
        t.start()
    for t in each:
        t.join()
    asks = [q for q in reads if q.mark]
    later = types.SimpleNamespace(key=key, mark=None)
    waits = wr._lend_vain_waits(later)
    for q in asks:
        del q.mark[:]
    then = wr._lend_vain_waits(later)
    check(sorted(got) == [False] + 7 * [True] and len(asks) == 1 and waits and not then, f'last: eight reads as a pause ends: {got}, one more before the answer {waits}, after it {then}')

    # (interrupted as its mark was put in: the read's end empties it, and the next one asks)
    class Interrupted(list):
        def append(self, x):
            list.append(self, x)
            raise KeyboardInterrupt

    anew(True)
    wr._lend_in_vain(key, 0, 0, now())
    e = wr._lend_vain[key]
    e.asking = Interrupted()
    try:
        read(lambda lend, n: ('', NEED))
        said = 'not interrupted'
    except KeyboardInterrupt:
        said = ''
    stay = [m for m in e.asking if m]
    e.asking = list(e.asking)
    then = wr._lend_vain_waits(types.SimpleNamespace(key=key, mark=None))
    check(said == '' and not stay and not then, f'last: interrupted as it was to ask: {said}, marks left {len(stay)}, the next read waits: {then}')
    # (lending paused on that GPU: nothing asked, nothing in vain)
    anew(False, True)
    paused = wr._lend_paused
    wr._lend_paused = lambda device: True
    ran = []
    for i in range(2):
        del world.seen[:]
        said = read(lambda lend, n: ('', NEED) if lend < 0 else (SIZED, NEED))
        ran.append((said, seen[-1], any(w == 'alloc' for w, _ in world.seen)))
    wr._lend_paused = paused
    check(ran == 2 * [('', (-1, 0), False)] and not wr._lend_vain, f'last: lending paused on that GPU: {ran}, pauses {len(wr._lend_vain)}')

    # (nobody lends: a last run as with 0, and the next read that way at once)
    for name, text in SHORTS.items():
        anew(False, True)
        if name == 'strict':
            os.environ['CPPTIFF_GPU_STRICT'] = '1'
        said, ran = read(lambda lend, n: ('', NEED) if n or lend < 0 else (text, NEED)), list(seen)
        said2, ran2 = read(lambda lend, n: ('', NEED) if n or lend < 0 else (text, NEED)), list(seen)
        check(said == said2 == '' and ran[-1] == (-1, 0) and 1 < len(ran) <= 4 and ran2 == [(-1, 0)], f'last: {name}: lent nothing {ran}, the next read {ran2} {said}{said2}')
        # (in the pause a read that fails without a loan as well asks, and gets one)
        world.hits.pop('alloc')
        wr._lend_refused.clear()
        said, ran = read(lambda lend, n: ('', NEED) if n >= NEED else (text, NEED)), list(seen)
        check(said == '' and ran[0] == (-1, 0) and ran[-1][1] >= NEED >> 20, f'last: {name}: in the pause, only a loan helps: {ran} {said[:200]}')
    # (the same error every time ends, with that error; one after which work may still run is not made again)
    anew(False)
    said, ran = read(lambda lend, n: (SIZED, NEED)), list(seen)
    check(said.startswith(SIZED) and 'lent no GPU memory' in said and 1 < len(ran) <= 3, f'last: always short: {ran} {said[-200:]}')
    anew(False)
    said, ran = read(lambda lend, n: (SIZED + '; its work may still write into out', NEED)), list(seen)
    check(len(ran) == 1 and 'may still write' in said and not wr._lend_vain, f'last: work that may still run: {ran}')
    wr._lend_lost.clear()
    del wr._lend_kept[:]
    # (when a read began and when the last one in vain was booked are times of one clock, the wrapper's, here with an origin of its own: a read in vain once
    # the pause is over is another one, whose pause is twice the last)
    anew(False, True)
    real, ahead, got = wr._now, [1e6], []
    wr._now = lambda: real() + ahead[0]
    try:
        for i in range(2):
            said = read(lambda lend, n: ('', NEED) if n or lend < 0 else (SIZED, NEED))
            e = wr._lend_vain[key]
            got.append((said, len(seen) > 1, i and e.lasted))
            e.lasted, ahead[0] = 2.2, ahead[0] + 60
    finally:
        wr._now = real
    check(got == [('', True, 0), ('', True, 4.4)], f'last: two reads in vain a minute apart, the pause of the first set to 2.2 s: {got}')
    # (and one that began before the last was booked, as beside another thread's, belongs to that one: the pause isn't doubled)
    anew(False, True)
    got, beside = [], []

    def besides(lend, n):
        if not beside:
            beside.append(wr._lend_in_vain(key, 0, 0.01, wr._now()))
            wr._lend_vain[key].lasted = 2.2
        return ('', NEED) if n or lend < 0 else (SIZED, NEED)
    wr._now = lambda: real() + 1e6
    try:
        got = [read(besides), wr._lend_vain[key].lasted]
    finally:
        wr._now = real
    check(got[0] == '' and got[1] < 4.4, f'last: a read in vain in which another was booked, whose pause is set to 2.2 s: {got}')
    # (a loan: no pause left)
    anew(True)
    wr._lend_in_vain(key, 0, 0, now())
    ran = []
    for i in range(2):
        said = read(lambda lend, n: ('', NEED))
        ran += seen
    check(said == '' and ran[-1][1] >= NEED >> 20 and not wr._lend_vain, f'last: lent to again: {ran}, pauses {len(wr._lend_vain)} {said}')

    # (eight threads, a read each that nobody lends to and that takes 0.2 s on the CPU: side by side. reported: such a read made again with no block that
    # reports what it needs, which is its last run then; a write, which reports nothing)
    # (all eight fail their first run together. a block: the run once more has one and fails all the same)
    for name in ('sized', 'sized, a block', 'the start', 'the start, reported', 'the start, a write', 'sized, known, reported'):
        anew('block' in name, True)
        wr._lend_unlent.clear()
        together, ran = threading.Barrier(8), set()
        if 'known' in name:
            # (what such a read needs is known: each asks before its first run, and is refused)
            read(lambda lend, n: ('', NEED))
            wr._lend_vain.clear()
        kind = 'w' if 'write' in name else 'r'

        def slow(lend, n):
            if 'known' not in name and threading.get_ident() not in ran:
                ran.add(threading.get_ident())
                together.wait(20)
            if lend >= 0 and not ('reported' in name and lend & 1):
                return (START.replace('this read', 'this write') if kind == 'w' else SHORTS[name.split(',')[0]]), NEED
            time.sleep(0.2)
            return '', NEED
        bad, go = [], threading.Barrier(9)

        def one():
            go.wait()
            try:
                wr._lent_call(library(slow), out, kind, 64 * M, 0, [out], None)
            except Exception as e:
                bad.append(repr(e))
        each = [threading.Thread(target=one) for _ in range(8)]
        for t in each:
            t.start()
        go.wait()
        t0 = now()
        for t in each:
            t.join()
        took = now() - t0
        check(not bad and took < 0.8, f'last: {name}: 8 threads whose reads of 0.2 s nobody lends to: {took:.2f} s {bad}')
        lines = [(len(t.queue), len(t.flying)) for t in wr._lend_turns.values()]
        check(bool(lines) and not any(a or b for a, b in lines), f'last: {name}: nobody left in the line: {lines}')
    wr._lend_nothing_cached = known



def held():
    # What stays taken after reads with CPPTIFF_GPU_LEND=1, beside the output and the allocator's own cache: nothing where the allocator lends, also after a first
    # read whose need is not known; what 0 keeps after reads that were refused; and nothing again once one of them is lent to
    cuda.fake_frees.restype = ctypes.c_long
    out = Tensor()

    def empty():
        for a in list(cache.segs):
            assert cuda.cuMemFree_v2(a) == 0
        cache.segs.clear()

    def refuse():
        raise OutOfMemoryError('CUDA out of memory')

    def lends(yes):
        empty()
        cuda.fake_free(3000 * M)
        world.hits.pop('alloc', None)
        if not yes:
            world.hits['alloc'] = refuse
        wr._lend_refused.clear()
        wr._lend_vain.clear()

    def reads(n):
        # (after each: MiB of the library's own, whether it ran in a block; the buffers freed in all)
        got = []
        cuda.fake_frees()
        for i in range(n):
            out.data[:] = 0
            with Said() as said:
                cpptiff.read_tiff(PATH, out=out, num_threads=2)
            assert (out.data == VALUES).all()
            got.append(((cuda.fake_used() - VALUES.nbytes - sum((n + 2 * M - 1) // (2 * M) * 2 * M for n in cache.segs.values())) >> 20, bool(re.search(r'lent [1-9]', said.text))))
        return got, cuda.fake_frees()

    os.environ['CPPTIFF_GPU_LEND'] = '0'
    zero = subprocess.run([sys.executable, '-c', 'import sys\nsys.argv, __file__ = ["gpu_ask.py"], %r\nexec(compile(open(__file__).read().split("# ---- the " + "groups")[0], "gpu_ask.py", "exec"))\n'
                           'out = Tensor()\ncuda.fake_free(3000 * M)\nfor i in range(3): cpptiff.read_tiff(PATH, out=out, num_threads=2)\nprint("HELD", (cuda.fake_used() - VALUES.nbytes) >> 20)\n' % HERE],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=120)
    zero = int(zero.stdout.split('HELD')[1])
    os.environ['CPPTIFF_GPU_LEND'] = '1'
    wr._lend_env()
    check(zero > 100, f'held: with 0, {zero} MiB of the library\'s own after three reads')
    lends(True)
    got, freed = reads(4)

    # (what a first read leaves: small buffers, a page of the driver's at most)
    least = got[0][0]

    def little(n, *lent):
        return [x[1] for x in got] == list(lent) and len(got) == n and least <= 2 and all(x[0] == least for x in got)
    check(little(4, False, True, True, True) and freed <= 8, f'held: never refused: {got}, {freed} buffers freed')
    lends(False)
    got, freed = reads(3)
    check(got == 3 * [(zero, False)] and not freed, f'held: refused three times: {got}, as with 0 {zero}, {freed} buffers freed')
    lends(True)
    got, freed = reads(3)
    check(little(3, True, True, True) and 0 < freed <= 8, f'held: lent to again: {got}, {freed} buffers freed')
    got, freed = reads(3)
    check(little(3, True, True, True) and not freed, f'held: and again: {got}, {freed} buffers freed')
    # (the same in turn)
    turns = []
    for i in range(6):
        lends(i % 2)
        turns.append(reads(1)[0][0])
    check(all(x == (zero, False) for x in turns[0::2]) and all(x == (least, True) for x in turns[1::2]), f'held: refused and lent to in turn: {turns}')
    # (beside another read a loan frees nothing of what the refused ones left: the next one that ends alone does)
    other = Tensor()
    failed = []

    def beside():
        cuda.cuCtxSetCurrent(PRIMARY)
        cuda.fake_hold(1)
        try:
            outcome = [None, 0, 0, False]
            wr._in_gpu_calls[id(outcome)] = (outcome, [other])
            wr.pybind11_read_tiff_gpu([(PATH, [], other.at, '<u2', [Z, Y, X])], 'C', 1, 0, (outcome, [other], [], wr._in_gpu_calls), -1, 0, 0)
        except Exception as e:
            failed.append(repr(e))
    # (first two refused ones at once, which leave buffers in slots of their own: the other read of the second round has those of one of them, the other's are idle)
    for gives in (False, True):
        lends(gives)
        cuda.fake_free(3000 * M)
        t = threading.Thread(target=beside)
        t.start()
        for _ in range(2000):
            if cuda.fake_held() or failed:
                break
            time.sleep(0.005)
        was = cuda.fake_held()
        got, freed = reads(1)
        cuda.fake_hold(0)
        t.join()
    cuda.cuMemFree_v2(other.at)
    then = reads(2)[0]
    check(was and not failed and got[0][1] and not freed and all(x == (least, True) for x in then), f'held: a loan beside another read: {got}, {freed} buffers freed then; the next two: {then} {failed}')
    # (a first read of a kind whose buffers come to lie where smaller ones lay, which were let go for them)
    cuda.fake_places(1)
    cpptiff.gpu_release_buffers()
    file = os.path.join(tmp.name, 'part.tif')
    cpptiff.write_tiff(file, VALUES[:16], compression='zstd')
    part = Tensor()
    part.shape = VALUES[:16].shape

    def own():
        return (cuda.fake_used() - 2 * VALUES.nbytes - sum((n + 2 * M - 1) // (2 * M) * 2 * M for n in cache.segs.values())) >> 20
    lefts = []
    for more in range(-160, 41, 20):
        cpptiff.gpu_release_buffers()
        lends(False)
        for i in range(2):
            cpptiff.read_tiff(file, out=part, num_threads=2)
        kept = own()
        lends(True)
        wr._lend_hints.clear()
        cuda.fake_free((zero + more - kept) * M)
        cpptiff.read_tiff(PATH, out=out, num_threads=2)
        lefts.append((more, kept, own(), bool((out.data == VALUES).all())))
    cuda.fake_places(0)
    check(all(kept > 20 and left <= least and right for _, kept, left, right in lefts), f'held: a first read in room that smaller buffers held, over the free memory: (MiB more than its need, MiB kept, left after, right) {lefts}')



def given():
    # The library is told that an allocator gave memory back to the device where it did, and only then; and a question for that in vain leaves the reads after
    # it as they are with CPPTIFF_GPU_LEND=0
    told = []
    wr.pybind11_gpu_gave_back = told.append
    wr._lend_total = lambda m, device: 1 << 40
    make_cupy()

    def refuse():
        cache.give_back()
        raise OutOfMemoryError('CUDA out of memory')

    def fresh(idle):
        cuda.fake_free(3000 * M)
        cache.give_back()
        world.hits.clear()
        if idle:
            fill(idle)
        world.hits['alloc'] = refuse
        del told[:]

    def back(m):
        wr._Lend.caches_back(types.SimpleNamespace(chain=[m], device=0, stream=0, capturing=lambda m: False))
        return list(told)
    MemoryPool.free_all_blocks = lambda self: cache.give_back()
    for m in ('torch', 'cupy'):
        fresh(64 * M)
        got = back(m), sum(cache.segs.values())
        check(got == ([0], 0), f'given: {m} asked for all it holds idle, 64 MiB: {got}')
        fresh(0)
        got = back(m)
        check(got == [], f'given: {m}, which holds nothing: {got}')
    counts = torch.cuda.memory_stats_as_nested_dict
    torch.cuda.memory_stats_as_nested_dict = lambda d=None: 1 // 0
    fresh(0)
    got = back('torch')
    torch.cuda.memory_stats_as_nested_dict = counts
    check(got == [0], f'given: torch, whose counts cannot be had: {got}')
    # (a block that is refused)
    os.environ['CPPTIFF_GPU_LEND'] = '1'
    wr._lend_env()
    out = Tensor()
    for idle in (0, 8 * M):
        fresh(idle)
        wr._lend_refused.clear()
        wr._lend_vain.clear()
        cpptiff.read_tiff(PATH, out=out, num_threads=2)
        check(bool(told) == bool(idle) and any(w == 'alloc' for w, _ in world.seen), f'given: a read that is refused its block by an allocator with {idle >> 20} MiB idle: told {told}')
    # (idle below 0: pieces that the allocator cannot give back, as those between blocks in use.)
    # (nvCOMP's start short in a read worth it, whose caller is asked; then memory comes free, and a read that is not worth it)
    code = 'import sys\nsys.argv, __file__ = ["gpu_ask.py"], %r\nexec(compile(open(__file__).read().split("# ---- the " + "groups")[0], "gpu_ask.py", "exec"))\nlater(%r)\n'
    ways = {}
    for arm, idle in (('0', 0), ('1', 0), ('1', -64), ('1', 64)):
        r = subprocess.run([sys.executable, '-c', code % (HERE, idle)], env=dict(os.environ, CPPTIFF_GPU_LEND=arm), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=120)
        ways[arm, idle] = [x.split()[1:] for x in r.stdout.splitlines() if x.startswith('LATER ')]
        check(r.returncode == 0 and len(ways[arm, idle]) == 1 and ways[arm, idle][0][0] == '0' and ways[arm, idle][0][2] == ('0' if arm == '0' or not idle else '1'),
              f'given: with {arm}, {idle} MiB idle: nvCOMP decoded {ways[arm, idle]} (a read short for its start, one with room later, questions for memory given back): {r.stderr[-600:]}')
    got = {k: int(v[0][1]) for k, v in ways.items() if v}
    check(got.get(('0', 0), 0) > 0 and got.get(('1', -64)) == got['0', 0] and got.get(('1', 64)) == 0, f'given: that later read by nvCOMP as with 0 where nothing was given back, by the CPU where it has the room only with the 64 MiB that were: {got}')


def little():
    # With CPPTIFF_GPU_LEND=1, an allocator that holds idle memory, but not enough for a block, and gets none from the device, and little free: each read is
    # served, right and by the way it goes with 0. (By the library itself: the wrapper's last run as with 0 is for a library that ends such a read with an error, see last)
    make_cupy()

    def refuse():
        raise OutOfMemoryError('CUDA out of memory')

    for kind, name in ((Tensor, 'PyTorch'), (Array, 'CuPy')):
        for free in (4, 100):
            ways = {}
            for switch in ('0', '1'):
                for d in (wr._lend_hints, wr._lend_small, wr._lend_vain, wr._lend_unlent, wr._lend_refused, wr._lend_start, wr._lend_short, wr._lend_nothing):
                    d.clear()
                os.environ.pop('CPPTIFF_GPU_LEND', None)
                cache.give_back()
                world.hits.clear()
                out = begin(kind, piece=0, switch='')
                os.environ['CPPTIFF_GPU_LEND'] = switch
                wr._lend_env()
                cpptiff.gpu_release_buffers()
                fill(32 * M)
                world.hits['alloc'] = refuse
                got, tried = [], 0
                for i in range(4):
                    # (the pause after a question in vain over)
                    wr._lend_vain.clear()
                    wr._lend_refused.clear()
                    x = read(out, free * M)
                    tried += 'alloc' in asked()
                    m = re.search(r'reads in [0-9]+ parts; .*? read on the CPU instead', x[2])
                    got.append((x[0], x[1][:300], m and m[0]))
                world.hits.clear()
                ways[switch] = got
            check(tried and all(x[0] and not x[1] and x[2] for x in ways['0'] + ways['1']) and ways['0'] == ways['1'],
                  f'little: {name}, 32 MiB idle, {free} MiB free, an allocator asked in {tried} of 4 reads: with 1 {ways["1"]}, with 0 {ways["0"]}')


def uncounted():
    # With CPPTIFF_GPU_LEND=1, a device with 4 MiB free and a pool of CuPy's with 400 MiB idle from the program's own arrays, which the wrapper counts no block of: each
    # read borrows of them, also with CPPTIFF_GPU_STRICT=1 and beside a block in use, and the pool gives nothing back. With no piece big enough each read is right, by the way it
    # goes with 0, and the pool holds what it held
    make_cupy()
    # (the program has CuPy alone: PyTorch's allocator would lend here)
    del sys.modules['torch']
    MemoryPool.free_all_blocks = lambda self: cache.give_back()

    def room():
        # (what the device has free: without it the wrapper asks the pool whatever it holds)
        free, whole = ctypes.c_size_t(), ctypes.c_size_t()
        assert cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(whole)) == 0
        return free.value, whole.value
    cupy.cuda.runtime.memGetInfo, gone = room, [0]

    def scene(switch, split, strict, idle=400, n=3):
        for d in (wr._lend_hints, wr._lend_small, wr._lend_vain, wr._lend_unlent, wr._lend_refused, wr._lend_start, wr._lend_short, wr._lend_nothing, wr._lend_idle):
            d.clear()
        os.environ.pop('CPPTIFF_GPU_LEND', None)
        cache.give_back()
        out = begin(Array, piece=0, switch='')
        os.environ['CPPTIFF_GPU_LEND'] = switch
        os.environ.update({'CPPTIFF_GPU_STRICT': '1'} if strict else {})
        wr._lend_env()
        cpptiff.gpu_release_buffers()
        # (a kind's first read asks for nothing: what it needs is not known yet)
        read(out, 4096 * M)
        cpptiff.gpu_release_buffers()
        cache.give_back()
        wr._lend_idle.clear()
        fill((idle + 64 * split) * M)
        block = cache.malloc(64 * M) if split else 0
        gone[0] = cache.gone
        got, free = [], 4 * M
        for i in range(n):
            wr._lend_vain.clear()
            held = sum(cache.segs.values())
            x = read(out, free)
            free += held - sum(cache.segs.values())
            m = re.search(r'([0-9.]+) MB for nvCOMP', x[2])
            got.append((x[0], x[1][:200], bool(m and float(m[1])), 'borrowed: yes' in x[2]))
        if split:
            cache.free(block)
        os.environ.pop('CPPTIFF_GPU_STRICT', None)
        return got
    for split, strict in ((0, False), (0, True), (1, False), (1, True)):
        got = scene('1', split, strict)
        check(got == [(True, '', True, True)] * 3 and sum(cache.segs.values()) == (400 + 64 * split) * M and not cache.gone - gone[0],
              f"uncounted: 400 MiB idle{' beside a block in use' if split else ''}{', CPPTIFF_GPU_STRICT=1' if strict else ''}: (right, error, by nvCOMP, borrowed) {got}, {sum(cache.segs.values()) >> 20} MiB held after, {cache.gone - gone[0]} bytes given back")
    # The hook that keeps the pool from asking the device ends the read's own request alone: what a signal's handler asks for meanwhile is served by the device, and so is what
    # the program asks for later where an interrupt left the hook registered
    left, said = {}, []

    def ask(what, n):
        try:
            pool.malloc(n).mem.free()
            said.append(f'{what} served')
        except Exception as e:
            said.append(f'{what} {type(e).__name__}')

    def handler():
        if MemoryHook.hooks() and not left:
            left.update(MemoryHook.hooks())
            cuda.fake_free(4096 * M)
            ask('meanwhile', 1000 * M)
    world.hits['alloc'] = handler
    scene('1', 0, False, n=1)
    world.hits.clear()
    MemoryHook.hooks().update(left)
    cuda.fake_free(4096 * M)
    cache.give_back()
    for h in left.values():
        ask('later', h.n)
    MemoryHook.hooks().clear()
    check(said == ['meanwhile served', 'later served'], f"uncounted: the program's own requests beside the read's hook: {said}")
    ways = [scene(switch, 0, False, 12) for switch in '01'][::-1]
    check(all(x[0] and not x[1] for x in ways[0]) and ways[0] == ways[1] and sum(cache.segs.values()) == 12 * M and not cache.gone - gone[0], f'uncounted: 12 MiB idle: with 1 {ways[0]}, with 0 {ways[1]}, {sum(cache.segs.values()) >> 20} MiB held after')


def after():
    # A loan after 0, 1 and 20 reads that were lent nothing, with CPPTIFF_GPU_LEND=1 and with nothing set: the same block each time
    took, refused, malloc = [], [], cache.malloc

    def refuse():
        refused.append(1)
        raise OutOfMemoryError('CUDA out of memory')

    def noted(n, *a, **k):
        took.append(n)
        return malloc(n, *a, **k)
    for switch in ('1', None):
        seen, why, asks = {}, [], []
        for refusals in (0, 1, 20):
            for d in (wr._lend_hints, wr._lend_small, wr._lend_vain, wr._lend_unlent, wr._lend_refused):
                d.clear()
            os.environ.pop('CPPTIFF_GPU_LEND', None)
            wr._lend_env()
            cache.give_back()
            out = begin(piece=0, switch='' if switch else 'lendsays:0,borrow:2,sayslend:1,fixzero:60,fixlent:10')
            if switch:
                os.environ['CPPTIFF_GPU_LEND'] = switch
            wr._lend_env()
            cpptiff.gpu_release_buffers()
            # (with 1 a kind's first read asks for nothing: what it needs is not known yet)
            # (and the device has no block for the allocator meanwhile: with 1 a small one would be lent)
            del refused[:]
            world.hits['alloc'] = refuse
            did = [read(out) for _ in range(refusals + (switch == '1'))]
            world.hits.clear()
            wr._lend_vain.clear()
            # (as much as the read needs in all)
            fill(400 * M)
            cache.malloc = noted
            until, r = time.monotonic() + 15, None
            while r is None or r[0] and 'borrowed: no' in r[2] and time.monotonic() < until:
                # (nothing set: the pause after a question in vain)
                time.sleep(0.02 if r else 0)
                del took[:]
                r = read(out)
            cache.malloc = malloc
            # (the reads before did ask, but where a pause kept them from it: one at least, and more than one of the 20. With 1 the device refused them; with nothing set nobody asks
            # it, since only idle memory is lent, and the library's line says that a read asked)
            asked = len(refused) if switch else sum('questions 1,' in x[2] for x in did)
            seen[refusals] = all(none(x) for x in did) and asked >= min(refusals, 2) and borrowed(r) and list(took)
            asks.append(f'{asked} of {refusals}')
            if not seen[refusals]:
                why.append((switch, refusals, asked, [none(x) or x[1:] for x in did], took[:], r[1:]))
        check(seen[0] and len(seen[0]) == 1 and seen[0][0] >= (300 * M if switch else 100 * M) and seen[1] == seen[0] == seen[20], f"after: {'CPPTIFF_GPU_LEND=1' if switch else 'nothing set'}, the block of the first loan after 0, 1 and 20 reads lent nothing ({', '.join(asks)} of them asked {'the device, which refused' if switch else 'their lender, which had nothing idle'}): {seen}{why or str()}")


def steady():
    # CPPTIFF_GPU_LEND=1, 20 reads short of memory, their allocator with one idle piece a little above what they need: each borrows it, and the device is never
    # asked, which would empty the allocator's cache. The file is read in two parts of unequal size: a block has a front for each, both as big as the
    # larger part's, so that it takes 310 MiB, where the parts by themselves take 286. If that figure grows, reads that found their block idle find none
    make_cupy()
    malloc = cache.malloc
    for kind, name in ((Tensor, 'PyTorch'), (Array, 'CuPy')):
        for d in (wr._lend_hints, wr._lend_small, wr._lend_vain, wr._lend_unlent, wr._lend_refused, wr._lend_start, wr._lend_short, wr._lend_nothing):
            d.clear()
        os.environ.pop('CPPTIFF_GPU_LEND', None)
        cache.give_back()
        out = begin(kind, piece=0, switch='')
        os.environ['CPPTIFF_GPU_LEND'] = '1'
        wr._lend_env()
        cpptiff.gpu_release_buffers()
        # (the first read of a kind: what it needs is not known yet)
        fill(312 * M)
        first, made, took = read(out), cache.made, []

        def noted(n, *a, **k):
            took.append(n >> 20)
            return malloc(n, *a, **k)
        cache.malloc = noted
        got = [read(out) for _ in range(20)]
        cache.malloc = malloc
        check(first[0] and all(map(borrowed, got)) and cache.made == made and len(took) == 20 and max(took) <= 310,
              f'steady: {name}, 312 MiB idle: {sum(map(borrowed, got))} of 20 reads borrow, blocks of {sorted(set(took))} MiB asked for, {cache.made - made} of the device')
    os.environ.pop('CPPTIFF_GPU_LEND', None)


def late():
    # A lender that takes longer than a second: the read goes on without it, right, says so once, and no read of the process asks again; what it took goes back
    # once it can. The same as it gives the block back. Beside an audit hook nobody is asked
    for place, what in (('alloc', 'asked for idle memory waited'), ('free', 'giving back the idle memory')):
        out = begin()
        sys.modules['cpptiff.cpptiff'].pybind11_gpu_asking(200.0, True)
        wr._idle_given_up = False
        go = threading.Event()
        world.hits[place] = lambda: go.wait(20)
        t = time.monotonic()
        r = read(out)
        took = time.monotonic() - t
        check(r[0] and not r[1] and 0.2 <= took < 10 and r[2].count(what) == 1 and sys.modules['cpptiff.cpptiff'].pybind11_gpu_asking(200.0, False), f'late: {place}: right, after {took:.2f} s, said once: {r[1:]}')
        go.set()
        end = time.monotonic() + 20
        while cache.used and time.monotonic() < end:
            time.sleep(0.01)
        world.hits.clear()
        two = read(out)
        seen, why = asked(), wr._idle_lender(out, False)[0].args[0]
        check(not cache.used and none(two) and seen in ([], ['capturing']) and what not in two[2] and why == 'an earlier one took too long',
              f'late: {place}: the block back with its allocator, the next read asks nobody: {why}, {seen}, {two[1:]}')
        sys.modules['cpptiff.cpptiff'].pybind11_gpu_asking(1000.0, True)
        wr._idle_given_up = False
    out = begin()
    r = read(out)
    check(borrowed(r), f'late: allowed again, a read borrows: {r[1:]}')
    # (with CPPTIFF_GPU_LEND=1 also a loan that is told to take longer than the read does without it)
    hooks('borrow:1,sayslend:1,fixzero:300,fixlent:900')
    r = read(out)
    check(borrowed(r), f'late: always: a loan told to be slower is taken: {asked()}, {r[1:]}')
    hooks('borrow:1')
    # (a child made by fork() while a question is under way: none of it is there, and collection is as the program has it)
    was, codes = gc.get_threshold()[0], []

    def forks():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pid = os.fork()
        if not pid:
            os._exit(0 if gc.get_threshold()[0] == was > 0 else 1)
        codes.append((gc.get_threshold()[0], os.waitpid(pid, 0)[1]))
    world.hits['alloc'] = forks
    r = read(out)
    world.hits.clear()
    check(borrowed(r) and codes == [(0, 0)], f'late: a child forked during a question has its own threshold: {codes}, {r[1:]}')
    sys.addaudithook(lambda *a: None)
    r = read(out)
    seen, why = asked(), wr._idle_lender(out, False)[0].args[0]
    check(none(r) and seen in ([], ['capturing']) and why == 'the program has an audit hook', f'late: beside an audit hook nobody is asked: {why}, {seen}, {r[1:]}')


def ending():
    # A daemon thread's read is inside lend, or back, as Python ends: from 3.13.8 on that thread of the library's sleeps for good then, before it is ended. A
    # call goes on without it (it calls the driver again), a read in a finalizer of the main thread has its turn, its values are right, and the process ends
    code = r"""
import sys, os
sys.argv, __file__ = ['gpu_ask.py'], %r
exec(compile(open(__file__).read().split('# ---- the ' + 'groups')[0], 'gpu_ask.py', 'exec'))
out = begin()
tmp._finalizer.detach()
os.environ['CPPTIFF_GPU_TIMEOUT'] = '0'
hooks('borrow:1,sayslend:1')
own = {}
exec('import threading, time\nthere, end = threading.Event(), []\ndef f():\n    there.set()\n    while True: time.sleep(.05)', own)
place, last = %r, Tensor()
last.data[:] = 0
box = []

# (the main thread is one beside the read's: that it is there keeps a read of the wrapper's from asking, and is not the matter here)
wr._idle_alone = lambda caller: None
# (nor is the second after which a read goes on without its lender)
from cpptiff.cpptiff import pybind11_gpu_asking
pybind11_gpu_asking(1e6, False)

def lend(*a, f=own['f'], at=out.at + 0, free=cuda.fake_free, place=place, give=wr._idle_lend, box=box):
    if place == 'lend':
        f()
        return 0
    return give('torch', *a)

def back(*a, f=own['f'], place=place, give=wr._idle_back):
    f()
    give(*a)

class Last:
    def __init__(self):
        self.read, self.request, self.data, self.values, self.write, self.free, self.short = wr.pybind11_read_tiff_gpu, request(last), last.data, VALUES, os.write, cuda.fake_free, SHORT
        self.out, self.calls = last, {}
        self.sleep, self.driver, self.driver.restype = time.sleep, cuda.fake_drivercalls, ctypes.c_long

    def __del__(self):
        outcome = [None, 0, 0, False, None]
        self.calls[id(outcome)] = outcome
        self.sleep(0.5)
        went = self.driver()
        self.free(self.short)
        self.read(self.request, 'C', 2, 0, (outcome, [self.out], [], self.calls), -1, 0, 0, None, None)
        self.write(1, b'LAST ' + (b'right' if (self.data == self.values).all() else b'WRONG') + (b', the call went on' if went else b', the call STAYS') + b'\n')

sys.modules['the last'] = Last()
threading.Thread(target=raw, args=(out, (lend, back), []), daemon=True).start()
assert own['there'].wait(20)
time.sleep(0.2)
cuda.fake_drivercalls()
"""
    for place in ('lend', 'back'):
        t = time.monotonic()
        try:
            r = subprocess.run([sys.executable, '-c', code % (HERE, place)], env=os.environ, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=60)
            # (inside back the read is done: nothing is left that calls the driver)
            got = r.returncode, ('LAST right, the call went on' if place == 'lend' else 'LAST right') in r.stdout, r.stdout[-200:], r.stderr[-600:]
        except subprocess.TimeoutExpired as e:
            got = None, False, 'it did not end', (e.stderr or b'')[-600:]
        check(got[:2] == (0, True), f'ending: Python ends with a read inside {place}: after {time.monotonic() - t:.1f} s {got}')


def later(idle):
    nv = ctypes.CDLL(os.environ['CPPTIFF_NVCOMP_LIBRARY'])
    nv.fake_start.argtypes = cuda.fake_moduletakes.argtypes = [ctypes.c_size_t]
    nv.fake_decodes.restype = ctypes.c_long
    nv.fake_start(40 * M)
    file = os.path.join(tmp.name, 'part.tif')
    cpptiff.write_tiff(file, VALUES[:8], compression='zstd')
    out = Tensor()
    out.shape = VALUES[:8].shape
    cuda.fake_free(3000 * M)
    cache.segs.clear()
    if idle:
        fill(abs(idle) * M)

    def refuse():
        if idle > 0:
            cache.give_back()
        raise OutOfMemoryError('CUDA out of memory')
    world.hits['alloc'] = refuse
    wr._lend_total = lambda m, device: 1 << 40
    asked, was = [], wr._Lend.caches_back
    wr._Lend.caches_back = lambda self: (asked.append(1), was(self))[1]
    ways = []
    # (160 MiB: enough for the later read and nvCOMP's start, less 64 not. A read of so few strips is not worth the start by itself)
    for free, hook in ((20, 'startworth:0'), (160, '')):
        cuda.fake_free(free * M)
        os.environ['CPPTIFF_GPU_TEST_FAIL'] = hook
        nv.fake_decodes()
        cpptiff.read_tiff(file, out=out, num_threads=2)
        assert (out.data[:8] == VALUES[:8]).all()
        ways.append(nv.fake_decodes())
        # (the next read asks as if the pause after this one were over)
        wr._lend_vain.clear()
        wr._lend_refused.clear()
        time.sleep(1.2)
    print('LATER', *ways, len(asked))


def told():
    # The block that a read asks for with CPPTIFF_GPU_LEND=1 is what the first one of its kind, which had none, was told that it needs. nvCOMP not started, over the
    # amounts of free memory: where its start had no room and the CPU did the work, what that takes, twice the biggest of its two parts of 64 MiB at most, else the GPU's parts
    nv = ctypes.CDLL(os.environ['CPPTIFF_NVCOMP_LIBRARY'])
    nv.fake_start.argtypes = [ctypes.c_size_t]
    nv.fake_decodes.restype = ctypes.c_long
    # (the whole stack, whose 64 MiB is the least that a block is asked for)
    part, file = VALUES, PATH
    took, malloc, got = [], cache.malloc, []

    def refuse():
        raise OutOfMemoryError('CUDA out of memory')

    def noted(n, *a, **k):
        took.append(n)
        return malloc(n, *a, **k)

    os.environ['CPPTIFF_GPU_LEND'] = '1'
    wr._lend_env()
    for free in range(16, 480, 16):
        for d in (wr._lend_hints, wr._lend_small, wr._lend_vain, wr._lend_unlent, wr._lend_refused, wr._lend_start, wr._lend_short, wr._lend_nothing):
            d.clear()
        cuda.fake_reset()
        cuda.cuCtxSetCurrent(PRIMARY)
        cache.segs.clear()
        nv.fake_start(40 * M)
        cuda.fake_free(4096 * M)
        a = ctypes.c_uint64()
        assert cuda.cuMemAlloc_v2(ctypes.byref(a), ctypes.c_size_t(part.nbytes)) == 0
        out = Tensor.__new__(Tensor)
        out.at, out.shape = a.value, part.shape
        out.data = np.frombuffer((ctypes.c_char * part.nbytes).from_address(a.value), dtype=np.uint16).reshape(part.shape)
        cuda.fake_free(free * M)
        world.hits['alloc'] = refuse
        nv.fake_decodes()
        out.data[:] = 0
        cpptiff.read_tiff(file, out=out, num_threads=2)
        gpu, right = nv.fake_decodes() > 0, bool((out.data == part).all())
        world.hits.clear()
        wr._lend_vain.clear()
        wr._lend_refused.clear()
        fill(800 * M)
        cuda.fake_free(free * M)
        del took[:]
        cache.malloc = noted
        out.data[:] = 0
        cpptiff.read_tiff(file, out=out, num_threads=2)
        cache.malloc = malloc
        got.append((free, gpu, right and bool((out.data == part).all()), took[0] if took else 0))
    for way, name in ((False, 'the CPU, the start short'), (True, 'the GPU')):
        cells = [x for x in got if x[1] == way]
        bad = [(x[0], x[2], x[3] / M) for x in cells if not x[2] or not (x[3] > 2 * part.nbytes + 3 * M if way else part.nbytes <= x[3] <= 2 * part.nbytes + 3 * M)]
        check(len(cells) > 2 and not bad, f'told: a first read by {name}, {len(cells)} amounts of free memory: the next asks for {sorted(set(x[3] >> 20 for x in cells))} MiB, the output {part.nbytes >> 20}; '
              f'(MiB free, right, MiB asked for) otherwise: {bad}')
    os.environ.pop('CPPTIFF_GPU_LEND', None)


# ---- the groups
{'values': values, 'loop': loop, 'never': never, 'binding': binding, 'conditions': conditions, 'errors': errors, 'text': text, 'back': back, 'lost': lost, 'gc': collection,
 'threads': threads, 'ends': ends, 'narrow': narrow, 'last': last, 'held': held, 'given': given, 'after': after, 'little': little, 'steady': steady, 'told': told, 'uncounted': uncounted, 'late': late, 'ending': ending}[sys.argv[1]]()
