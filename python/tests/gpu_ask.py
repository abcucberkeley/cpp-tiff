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
    GROUPS = 'values loop never binding conditions errors text back lost gc threads ends'.split()
    # (how many checks each has)
    WANT = dict(values=12, loop=4, never=4, binding=10, conditions=21, errors=23, text=5, back=9, lost=6, gc=6, threads=2, ends=2)
    bad = 0
    # (these beside a list in a file of their own: a group that a merge of two changes to this file leaves out fails)
    if sys.argv[1:] in ([], ['list']):
        listed = {x.split()[0]: int(x.split()[1]) for x in open(os.path.join(os.path.dirname(HERE), 'gpu_ask_groups.txt'))}
        same = bool(listed) and listed == {g: WANT.get(g) for g in GROUPS} == WANT
        bad += not same
        print('ok  ' if same else 'FAIL', f'the {len(listed)} groups of gpu_ask_groups.txt' + ('' if same else f': {sorted(set(listed.items()) ^ set(WANT.items()))}, {sorted(set(listed) ^ set(GROUPS))}'))
    for g in [x for x in sys.argv[1:] if x != 'list'] or ([] if sys.argv[1:] else GROUPS):
        try:
            r = subprocess.run([sys.executable, HERE, g], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace', timeout=240)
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
        self.segs, self.used, self.made = {}, {}, 0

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
    _maybe_exchange_device=lambda d: 0, set_device=lambda d: None, is_current_stream_capturing=capturing, get_allocator_backend=lambda: 'native',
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
    wrong = [((lambda: 0,), []), ((1, 2, 3, 4, 5), []), (5, []), ((len, len), None), ((len, len), [1]), ((len, len, 4), []), ((len, len, 'x'), [])]
    left = []
    for lender, box in wrong:
        mine = Tensor()
        gone = weakref.ref(mine)
        o, calls, kept, error = raw(mine, lender, box)
        left.append((o[0], calls, kept, error is not None and type(error).__name__ in ('ValueError', 'RuntimeError', 'TypeError')))
        del mine, error
        left[-1] += (gone() is None,)
    check(all(x == (None, {}, [], True, True) for x in left), f'binding: a lender that is none is refused, and no output kept: {left}')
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
    # ((-1, bytes): a piece would serve once the read's bytes are there: they are read, and the same lender is asked again. -1 alone: no)
    for says, times in (((-1, None), 2), (-1, 1), ((-1, 'x'), 1)):
        heard = []

        def lend(*a):
            heard.append((len(a[5]), a[7]))
            return 0 if not a[7] else (-1, a[5][0][0]) if says == (-1, None) else says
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
    # (a read on another thread: the binding gives no lender, whatever the wrapper passes)
    got = []
    t = threading.Thread(target=lambda: got.append((read(out), asked())))
    t.start()
    t.join()
    check(none(got[0][0]) and 'snapshot' not in got[0][1] and 'nothing borrowed' not in got[0][0][2], f'conditions: a read off the main thread asks nobody: {got}')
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


# ---- the groups
{'values': values, 'loop': loop, 'never': never, 'binding': binding, 'conditions': conditions, 'errors': errors, 'text': text, 'back': back, 'lost': lost, 'gc': collection,
 'threads': threads, 'ends': ends}[sys.argv[1]]()
