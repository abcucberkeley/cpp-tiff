# GPU reads and writes after one that timed out with its work still queued (Linux, an NVIDIA GPU, CuPy, PyTorch; run
# by hand: python gpu_lost_work.py <dir>; about 8 minutes, with nvCOMP or without). A kernel on a stream of its own
# fills every SM for SPIN seconds, so that a read's or write's GPU work cannot run:
# (i)   a read on a non-blocking stream S with CPPTIFF_GPU_TIMEOUT=3 fails after about 3 s ("its work may still write
#       into out"); the caller's own copy on S right after it is done at once (the read's work is on the library's
#       streams); reads right after it, a small one, one bigger than it (whose buffers would have to grow) and one on
#       another non-blocking stream, fail within 0.1 s with "the GPU is still running the work of an earlier call that
#       timed out" and touch nothing; gpu_release_buffers() returns at once; once the kernel and the lost work end, a
#       read reads the file as the CPU does;
# (ii)  the same for a write ("its work may still read the data"), then a write that reads back right (order='F'
#       writes, whose strips the GPU puts in the file's order, so that they wait behind the kernel without nvCOMP too);
# (iii) reads right after a lost read on stream 0 and with stream=None under the default CuPy stream, and the caller's
#       copy on the legacy default stream right after it;
# (iv)  two threads on one stream (S, then stream 0), the second's call started 0.5 s after the first's, before the
#       first times out: the second, already under way, ends on its own clock (its own limit of 3 s), never waiting for
#       the first's work; for reads and for writes;
# (v)   pinned buffers of reads decoded on the host from overlapping threads stay one per slot (see below).
# (vi)  with two GPUs visible (skipped with one): while a read's work is set aside on GPU 0, reads and writes there
#       fail at once as in (i), and those on GPU 1, the first ones the process makes there (its context is set up
#       then), work, give the right data, hold as much GPU memory after each step and take as long as with nothing
#       stuck; gpu_release_buffers() frees GPU 1's buffers and leaves GPU 0's; once the kernel has ended GPU 0 works
#       again. Work set aside holds up its own GPU (CUDA context) only. With CPPTIFF_GPU_LEND=1 (CuPy's pool
#       lends to reads into CuPy arrays), GPU 1's calls borrow from CuPy's pool on GPU 1 while GPU 0's do not,
#       and the library keeps no large buffer there; without it, gpu_release_buffers() frees GPU 1's buffers.
# (vii) lending (skipped without CPPTIFF_GPU_LEND=1): a read lent a block of CuPy's pool that times out keeps that block,
#       with its out, once each, while its work may run; CuPy's pool then gives another block for that size and
#       stream; no call on that GPU is lent anything while that work runs; the first call there after it ended gives the
#       block back to the pool (its used memory down by the block); then calls are lent again.
# (viii) losses in contexts of cuCtxCreate (lent and with CPPTIFF_GPU_LEND=0), each behind a kernel of its own context:
#       a read into CuPy memory, a read into a PyTorch tensor and a write of CuPy data, each made while its context (one
#       for each: a call in a context with work set aside fails at once) is current, time out, so their work runs there
#       (each context warmed first with its call: its first nvCOMP use waits for the context's own work, outside the time
#       limit); while it runs, reads in the primary context (into a
#       CuPy array and a PyTorch tensor) work, ask nothing of the allocators, and lending on that GPU stays paused,
#       _gpu_lost_work stays True and the lost calls' outs and data stay kept (the library's query says 1); once the
#       kernel has ended, the next read ends the pause (the query 0) and lets them go; a child forked while the work
#       runs says nothing is set aside there. cpp-zarr is not loaded, so its _gpu_lost_work plays no part.
# (ix)  gpu_query_capture.py, in a process of its own: the library's query, asked while work is set aside, leaves a CUDA
#       graph capture of another thread valid.
# The process's first GPU calls on the stuck GPU are made before the kernel: CUDA's setup (loading kernels, first allocations) can wait
# while other work fills the GPU, which CPPTIFF_GPU_TIMEOUT does not bound.
import os, subprocess, sys, threading, time
import numpy as np
import cupy
import cpptiff
from cpptiff import cpptiffwrappers as wr

LENDING = os.environ.get('CPPTIFF_GPU_LEND') == '1'
# (the blocks lent: (device, bytes, pointer or 0) of each take)
taken = []
_take = wr._Lend.take
def take(self, n, *a):
    r = _take(self, n, *a)
    taken.append((self.device, n, self.ptr if r else 0))
    return r
wr._Lend.take = take

SPIN = 40
d = sys.argv[1]
dev = cupy.cuda.Device()
sms = dev.attributes['MultiProcessorCount']
spin = cupy.RawKernel(r'''
extern "C" __global__ void spin(unsigned long long ns){
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while(t - t0 < ns);
}''', 'spin')
spin_stream = cupy.cuda.Stream(non_blocking=True)
def start_spinner():
    # (64 threads a block, 32 blocks an SM: every resident slot of Volta and later GPUs)
    with spin_stream:
        spin((sms*32,), (64,), (np.uint64(int(SPIN*1e9)),))
    time.sleep(0.3)

failures = 0
def check(cond, what):
    global failures
    print(('ok    ' if cond else 'FAIL  ') + what, flush=True)
    failures += not cond

def attempt(f):
    t = time.perf_counter()
    try:
        f()
        return time.perf_counter() - t, ''
    except RuntimeError as e:
        return time.perf_counter() - t, str(e)

LOST = 'GPU: the GPU is still running the work of an earlier call that timed out'
def refused(m):
    # (a read's error is LOST; a write's says which file first: 'GPU: GPU write of "<file>": the GPU is still ...')
    return m.startswith(LOST) or (m.startswith('GPU: GPU write of ') and LOST[5:] in m)
def until_free(f):
    # (retried while the lost work runs, at most 2 minutes)
    t = time.perf_counter()
    while True:
        dt, m = attempt(f)
        if not refused(m) or time.perf_counter() - t > 120:
            return dt, m
        time.sleep(0.5)

big = (np.arange(16*2048*2048) % 4093).astype(np.uint16).reshape(16, 2048, 2048)       # 128 MB
bigger = (np.arange(24*2048*2048) % 4091).astype(np.uint16).reshape(24, 2048, 2048)    # 192 MB
small = (np.arange(4*512*512) % 4093).astype(np.uint16).reshape(4, 512, 512)
pb, pg, ps = (os.path.join(d, n) for n in ('big_zstd.tif', 'bigger_zstd.tif', 'small_zstd.tif'))
cpptiff.write_tiff(pb, big, 'zstd'); cpptiff.write_tiff(pg, bigger, 'zstd'); cpptiff.write_tiff(ps, small, 'zstd')
g_big = cupy.asarray(big)
# ((y, x, z) F-contiguous, written with order='F': the file holds big)
g_bigF = cupy.asfortranarray(cupy.asarray(big.transpose(1, 2, 0)))
g_smallF = cupy.asfortranarray(cupy.asarray(small.transpose(1, 2, 0)))
def write_f(p, a, **kw):
    cpptiff.write_tiff(p, a, 'zstd', order='F', **kw)
# (CUDA's setup and nvCOMP's first use, before the kernel)
cpptiff.read_tiff(pb, gpu=True); write_f(os.path.join(d, 'warm.tif'), g_bigF)
cupy.cuda.Device().synchronize()
S = cupy.cuda.Stream(non_blocking=True)
B = cupy.cuda.Stream(non_blocking=True)
host_bytes = np.full(small.shape, 7, dtype=small.dtype)

# (i) reads (the outputs made, and zeroed, before the kernel: work queued on the read's stream before it, which a
# kernel filling the GPU holds up, is waited for and not timed)
with S:
    o1 = cupy.empty(big.shape, big.dtype); o2 = cupy.zeros(small.shape, small.dtype); o3 = cupy.zeros(bigger.shape, bigger.dtype)
    # (the caller's own copy's target, made before the kernel too: zeroing it is a kernel of its own, which waits for it)
    o4 = cupy.zeros(small.shape, small.dtype)
S.synchronize()
start_spinner()
with S:
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 6 and 'may still write into out' in m, f"(i) read 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
    t = time.perf_counter(); o4.set(host_bytes, stream=S); S.synchronize(); dt = time.perf_counter() - t
    check(dt < 0.5, f"(i) the caller's own copy on S right after: done in {dt:.3f} s")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, stream=S))
    check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(i) read 2, small, right after: {dt:.3f} s, {m[:100]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(pg, out=o3, stream=S))
    check(dt < 0.1 and m.startswith(LOST), f"(i) read 2, bigger than read 1, right after: {dt:.3f} s, {m[:100]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(pg, out=o3, stream=B))
    check(dt < 0.1 and m.startswith(LOST), f"(i) read 2, bigger, on another non-blocking stream: {dt:.3f} s, {m[:100]}")
    t = time.perf_counter(); cpptiff.gpu_release_buffers(); dt = time.perf_counter() - t
    check(dt < 0.1, f"(i) gpu_release_buffers() while the lost work runs: {dt:.3f} s")
    check(not bool(o2.any()) and not bool(o3.any()), "(i) the refused reads wrote nothing")
spin_stream.synchronize()
with S:
    dt, m = until_free(lambda: cpptiff.read_tiff(pg, out=o3, stream=S))
    S.synchronize()
    check(m == '' and np.array_equal(cupy.asnumpy(o3), bigger), f"(i) read 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'the data'}")

# (ii) writes
start_spinner()
with S:
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = attempt(lambda: write_f(os.path.join(d, 'w1.tif'), g_bigF, stream=S))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 8 and 'may still read the data' in m, f"(ii) write 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
    dt, m = attempt(lambda: write_f(os.path.join(d, 'w2.tif'), g_smallF, stream=S))
    check(dt < 0.1 and refused(m) and 'may still' not in m, f"(ii) write 2 right after: {dt:.3f} s, {m[:120]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, stream=S))
    check(dt < 0.1 and m.startswith(LOST), f"(ii) a read right after: {dt:.3f} s, {m[:100]}")
    t = time.perf_counter(); cpptiff.gpu_release_buffers(); dt = time.perf_counter() - t
    check(dt < 0.1, f"(ii) gpu_release_buffers() while the lost work runs: {dt:.3f} s")
spin_stream.synchronize()
with S:
    pw = os.path.join(d, 'w3.tif')
    dt, m = until_free(lambda: write_f(pw, g_bigF, stream=S))
    check(m == '' and np.array_equal(cpptiff.read_tiff(pw), big), f"(ii) write 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'reads back right'}")

# (iii) after a lost read: stream 0, and stream=None under the default CuPy stream
for name, kw in (('stream=0', {'stream': 0}), ('stream=None, default CuPy stream', {})):
    o1 = cupy.empty(big.shape, big.dtype); o2 = cupy.zeros(small.shape, small.dtype); o4 = cupy.zeros(small.shape, small.dtype)
    cupy.cuda.Device().synchronize()
    start_spinner()
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, **kw))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 6 and 'may still write into out' in m, f"(iii) {name}: read 1, timeout 3 s: {dt:.2f} s, {m[:80]}")
    t = time.perf_counter(); o4.set(host_bytes, stream=cupy.cuda.Stream.null); cupy.cuda.Stream.null.synchronize(); dt = time.perf_counter() - t
    check(dt < 0.5, f"(iii) {name}: the caller's own copy on the legacy default stream right after: done in {dt:.3f} s")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, **kw))
    check(dt < 0.1 and m.startswith(LOST), f"(iii) {name}: read 2 right after: {dt:.3f} s, {m[:80]}")
    spin_stream.synchronize()
    dt, m = until_free(lambda: cpptiff.read_tiff(ps, out=o2, **kw))
    cupy.cuda.Device().synchronize()
    check(m == '' and np.array_equal(cupy.asnumpy(o2), small), f"(iii) {name}: read 3 once it ended: {dt:.2f} s, {m[:80] or 'the data'}")

# (iv) two threads on one stream: the second already under way when the first times out
for name, st in (('stream S', S), ('stream 0', 0)):
    for kind in ('read', 'write'):
        outs = [cupy.empty(big.shape, big.dtype) for _ in range(2)]
        cupy.cuda.Device().synchronize()
        res = [None, None]

        def call(k):
            if kind == 'read':
                res[k] = attempt(lambda: cpptiff.read_tiff(pb, out=outs[k], stream=st))
            else:
                res[k] = attempt(lambda: write_f(os.path.join(d, f'iv{k}.tif'), g_bigF, stream=st))

        start_spinner()
        os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
        th = [threading.Thread(target=call, args=(k,)) for k in range(2)]
        th[0].start()
        time.sleep(0.5)
        th[1].start()
        th[0].join(SPIN + 60)
        th[1].join(SPIN + 60)
        del os.environ['CPPTIFF_GPU_TIMEOUT']
        if th[1].is_alive() or th[0].is_alive():
            check(False, f"(iv) {name}, {kind}s: a call still waits {SPIN + 60} s later")
            os._exit(1)
        phrase = 'its work may still write into out' if kind == 'read' else 'its work may still read the data'
        (dt1, m1), (dt2, m2) = res
        check(2.5 < dt1 < 8 and phrase in m1, f"(iv) {name}, {kind} 1: {dt1:.2f} s, {m1[:90]}")
        check(dt2 < 8 and m2 != '' and (phrase in m2 or refused(m2)),
              f"(iv) {name}, {kind} 2, under way when {kind} 1 timed out: ended on its own clock, {dt2:.2f} s, {m2[:90]}")
        spin_stream.synchronize()
        if kind == 'read':
            dt, m = until_free(lambda: cpptiff.read_tiff(pb, out=outs[0], stream=st))
            cupy.cuda.Device().synchronize()
            ok = m == '' and np.array_equal(cupy.asnumpy(outs[0]), big)
        else:
            pw = os.path.join(d, 'iv_after.tif')
            dt, m = until_free(lambda: write_f(pw, g_bigF, stream=st))
            ok = m == '' and np.array_equal(cpptiff.read_tiff(pw), big)
        check(ok, f"(iv) {name}, a {kind} once the kernel and the lost work ended: {dt:.2f} s, {m[:80] or 'right'}")
# (what CuPy's pool has in use after (i) to (iv): with lending, the blocks kept after lost work are given back once a
# call works there, so at most one block more is in use than with CPPTIFF_GPU_LEND=0, whose figure the job passes in
# LW_USED_LEND0_MIB from a run of that first; the pool's total also counts the blocks given back to it, free in its
# cache, which lending leaves there by design)
cupy.cuda.Device().synchronize()
used_mib = cupy.get_default_memory_pool().used_bytes() >> 20
print(f"note  after (iv): CuPy's pool holds {cupy.get_default_memory_pool().total_bytes() >> 20} MiB, "
      f"{used_mib} MiB of it in use, {len(wr._lend_kept)} lent block(s) kept after lost work", flush=True)
if os.environ.get('LW_USED_LEND0_MIB') and getattr(wr, '_lend_hints', None) is not None:
    block_mib = max([max(h[1], h[2]) for h in wr._lend_hints.values()] + [0]) >> 20
    lend0 = int(os.environ['LW_USED_LEND0_MIB'])
    check(used_mib <= lend0 + block_mib, f"after (iv) CuPy's pool has {used_mib} MiB in use, with CPPTIFF_GPU_LEND=0 {lend0} MiB "
          f"(at most one block, {block_mib} MiB, more)")

# (v) pinned buffers of reads decoded on the host, from threads that overlap, stay one per slot: a child process with
# CPPTIFF_NVCOMP=0 and CPPTIFF_GPU_KEEP_MB=64 (so that the slots' pinned buffers, about 40 MiB, are above the half of
# the cap a read keeps) reads a 32 MiB zstd file 20 times from each of 1 and 2 threads; its resident memory may grow by
# less than 256 MiB from thread 0's 5th read to its 20th (a new buffer a slot each read would grow it about 80 MiB a
# read)
LEAK = r"""
import os, sys, threading
import numpy as np, cupy, cpptiff
p, nth = sys.argv[1], int(sys.argv[2])
def rss():
    with open('/proc/self/status') as f:
        return [int(l.split()[1]) >> 10 for l in f if l.startswith('VmRSS')][0]
a = cpptiff.read_tiff(p)
outs = [cupy.empty(a.shape, dtype=a.dtype) for _ in range(nth)]
cpptiff.read_tiff(p, out=outs[0]); cupy.cuda.Device().synchronize()
at = {}
def loop(k):
    for i in range(20):
        cpptiff.read_tiff(p, out=outs[k])
        if k == 0 and i + 1 in (5, 20): at[i + 1] = rss()
th = [threading.Thread(target=loop, args=(k,)) for k in range(nth)]
[t.start() for t in th]; [t.join() for t in th]
cupy.cuda.Device().synchronize()
print('RSS', at[5], at[20], int(np.array_equal(cupy.asnumpy(outs[-1]), a)))
"""
pl = os.path.join(d, 'leak_zstd.tif')
cpptiff.write_tiff(pl, ((np.arange(16 * 1024 * 1024, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(16, 1024, 1024), 'zstd')
for nth in (1, 2):
    env = dict(os.environ, CPPTIFF_NVCOMP='0', CPPTIFF_GPU_KEEP_MB='64')
    env.pop('CPPTIFF_GPU_TIMEOUT', None)
    r = subprocess.run([sys.executable, '-c', LEAK, pl, str(nth)], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith('RSS')]
    if r.returncode or not line:
        check(False, f"(v) {nth} thread(s): the child failed (exit code {r.returncode}): {r.stderr[-300:]}")
        continue
    r5, r20, right = (int(v) for v in line[0].split()[1:])
    check(r20 - r5 < 256 and right == 1, f"(v) reads decoded on the host from {nth} thread(s), CPPTIFF_GPU_KEEP_MB=64: resident memory "
                                         f"{r5} MiB after the 5th read, {r20} MiB after the 20th, the data {'right' if right else 'wrong'}")

# (vi) two GPUs: work set aside on GPU 0 holds up GPU 0 only
two_gpus = cupy.cuda.runtime.getDeviceCount() >= 2
if cupy.cuda.runtime.getDeviceCount() < 2:
    print('note  (vi) skipped: it needs two GPUs', flush=True)
else:
    import statistics
    MiB = 1 << 20
    D0, D1 = cupy.cuda.Device(0), cupy.cuda.Device(1)
    pl = os.path.join(d, 'big_lzw.tif')
    cpptiff.write_tiff(pl, big, 'lzw')

    def on(dev, f, limit=120):
        # f() on a thread with dev current, (seconds, error or ''); a call that does not return in limit s ends the test
        box = {}

        def run():
            with dev:
                box['dt'], box['m'] = attempt(f)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(limit)
        if th.is_alive():
            check(False, f"(vi) a call did not return within {limit} s")
            os._exit(1)
        return box['dt'], box['m']

    def free_on(dev):
        with dev:
            return cupy.cuda.runtime.memGetInfo()[0]

    def gpu1_calls(tag):
        # GPU 1's reads and writes from nothing kept: whether all were right, what the library held after each step,
        # the warm calls' medians, and what a release gave back (the free memory counted with what CuPy's pool caches on
        # GPU 1: blocks lent to the calls go back there, and are not the library's)
        def free_on(dev):
            with dev:
                return cupy.cuda.runtime.memGetInfo()[0] + cupy.get_default_memory_pool().free_bytes()
        with D1:
            o_small = cupy.zeros(small.shape, small.dtype); o_big = cupy.zeros(big.shape, big.dtype)
            o_bigger = cupy.zeros(bigger.shape, bigger.dtype)
            g1F = cupy.asfortranarray(cupy.asarray(big.transpose(1, 2, 0)))
            D1.synchronize()
        pw = os.path.join(d, f'vi_{tag}.tif')
        f_start = free_on(D1)
        ok, after = True, []
        for name, f, right in (
                ('LZW read', lambda: cpptiff.read_tiff(pl, out=o_big), lambda: np.array_equal(cupy.asnumpy(o_big), big)),
                ('small zstd read', lambda: cpptiff.read_tiff(ps, out=o_small), lambda: np.array_equal(cupy.asnumpy(o_small), small)),
                ('zstd read', lambda: cpptiff.read_tiff(pb, out=o_big), lambda: np.array_equal(cupy.asnumpy(o_big), big)),
                ('zstd write', lambda: write_f(pw, g1F), lambda: np.array_equal(cpptiff.read_tiff(pw), big)),
                ('bigger zstd read', lambda: cpptiff.read_tiff(pg, out=o_bigger), lambda: np.array_equal(cupy.asnumpy(o_bigger), bigger))):
            dt, m = on(D1, f)
            with D1:
                good = m == '' and right()
            ok = ok and good
            after.append(free_on(D1))
            print(f"      (vi) {tag}: GPU 1 {name}: {dt:.4f} s, {'right' if good else m[:100] or 'WRONG'}", flush=True)
        warm = []
        for f, n in ((lambda: cpptiff.read_tiff(ps, out=o_small), 20), (lambda: cpptiff.read_tiff(pb, out=o_big), 5),
                     (lambda: cpptiff.read_tiff(pl, out=o_big), 5), (lambda: write_f(pw, g1F), 3)):
            runs = [on(D1, f) for _ in range(n)]
            ok = ok and all(m == '' for _, m in runs)
            warm.append(statistics.median(dt for dt, _ in runs))
        f_kept = free_on(D1)
        dt_rel, _ = on(D1, cpptiff.gpu_release_buffers)
        f_rel = free_on(D1)
        del o_small, o_big, o_bigger, g1F
        with D1:
            cupy.get_default_memory_pool().free_all_blocks()
        # (what a release does not give back, the first time: GPU 1's setup)
        setup = f_start - f_rel
        return ok, [f_start - f - setup for f in after[2:]], warm, (f_start - f_kept, f_rel - f_kept, dt_rel)

    with D0:
        o1 = cupy.empty(big.shape, big.dtype); o2 = cupy.zeros(small.shape, small.dtype)
        D0.synchronize()
        f0 = free_on(D0)
    start_spinner()
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = on(D0, lambda: cpptiff.read_tiff(pb, out=o1))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    before_vi = list(taken)
    check(2.5 < dt < 6 and 'may still write into out' in m, f"(vi) GPU 0: read 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
    dt, m = on(D0, lambda: cpptiff.read_tiff(ps, out=o2))
    check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(vi) GPU 0: read 2 right after: {dt:.3f} s, {m[:100]}")
    ok1, held1, warm1, (kept1, back1, rel1) = gpu1_calls('stuck')
    with D0:
        still = not spin_stream.done
    check(ok1 and still, f"(vi) GPU 1: its first reads and writes, beside GPU 0's set-aside work, all gave the right data (the kernel still running after: {still})")
    if LENDING:
        lent1 = [t for t in taken if t[0] == 1 and t[2]]
        lent0 = [t for t in taken if t[0] == 0 and t[2] and t[1] and t not in before_vi]
        check(lent1 and not lent0 and back1 < 64 * MiB and rel1 < 2,
              f"(vi) GPU 1: its calls lent {len(lent1)} blocks of CuPy's pool on GPU 1, none on GPU 0 meanwhile ({len(lent0)}); the library kept "
              f"{back1 / MiB:.0f} MiB there, which gpu_release_buffers() freed in {rel1:.3f} s")
    else:
        check(kept1 > 100 * MiB and back1 > kept1 - 100 * MiB and rel1 < 2,
              f"(vi) GPU 1: gpu_release_buffers() freed its buffers meanwhile ({back1 / MiB:.0f} of {kept1 / MiB:.0f} MiB, {rel1:.3f} s)")
    dt, m = on(D0, lambda: cpptiff.read_tiff(ps, out=o2))
    check(dt < 0.1 and m.startswith(LOST), f"(vi) GPU 0: a read after GPU 1's calls still fails at once: {dt:.3f} s, {m[:100]}")
    dt, m = on(D0, lambda: write_f(os.path.join(d, 'vi_w0.tif'), g_smallF))
    check(dt < 0.1 and refused(m) and 'may still' not in m, f"(vi) GPU 0: a write fails at once: {dt:.3f} s, {m[:120]}")
    f0_now = free_on(D0)
    check(abs(f0_now - f0) <= 2 * MiB, f"(vi) GPU 0: the releases left its buffers alone ({f0 / MiB:.0f} MiB free before, {f0_now / MiB:.0f} now)")
    spin_stream.synchronize()
    check(not bool(o2.any()), "(vi) GPU 0: the refused reads wrote nothing")
    dt, m = until_free(lambda: cpptiff.read_tiff(ps, out=o2))
    cupy.cuda.Device().synchronize()
    check(m == '' and np.array_equal(cupy.asnumpy(o2), small), f"(vi) GPU 0: a read once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'the data'}")
    ok2, held2, warm2, _ = gpu1_calls('after')
    check(ok2, "(vi) GPU 1: the same calls with nothing stuck worked")
    check(all(abs(a - b) <= 8 * MiB for a, b in zip(held1, held2)),
          "(vi) GPU 1: the library held as much GPU memory after each step beside the set-aside work as after it (MiB: " +
          ', '.join(f'{a / MiB:.0f}/{b / MiB:.0f}' for a, b in zip(held1, held2)) + "): the buffers outgrown were freed as its calls ended")
    check(all(0.7 < a / b < 1.3 for a, b in zip(warm1, warm2)),
          "(vi) GPU 1: its warm calls took their usual time beside the set-aside work (ms: " +
          ', '.join(f'{a * 1e3:.2f}/{b * 1e3:.2f}' for a, b in zip(warm1, warm2)) + ")")

# (vii) lending: a lent read that times out keeps its block and its out; no lending on that GPU until a call works there
if not LENDING:
    print('note  (vii) skipped: CPPTIFF_GPU_LEND is not 1', flush=True)
else:
    with S:
        o1 = cupy.empty(big.shape, big.dtype)
        for _ in range(2):
            cpptiff.read_tiff(pb, out=o1, stream=S)
    S.synchronize()
    lent = [t for t in taken if t[2]]
    check(bool(lent), f"(vii) warm reads into a CuPy array lent blocks of CuPy's pool: {len(lent)} ({lent[-1][1] >> 20 if lent else 0} MiB)")
    start_spinner()
    taken.clear()
    k0 = len(wr._kept_after_lost_work)
    with S:
        os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
        dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
        del os.environ['CPPTIFF_GPU_TIMEOUT']
    block = taken[-1] if taken else (0, 0, 0)
    kept = wr._kept_after_lost_work[k0:]
    ptrs = [int(getattr(k, 'ptr', 0)) for k in kept]
    check('may still write into out' in m and block[2] != 0 and ptrs.count(block[2]) == 1 and sum(1 for k in kept if k is o1) == 1,
          f"(vii) a lent read that timed out: {m[:80]}; its block ({block[1] >> 20} MiB) kept {ptrs.count(block[2])} time(s), its out "
          f"{sum(1 for k in kept if k is o1)} time(s)")
    # (the test's own references to what was kept let go: they would hold the block)
    del kept, ptrs
    with S:
        again = cupy.cuda.alloc(block[1] or 1)
    check(int(again.ptr) != block[2], f"(vii) CuPy's pool gives another block for that size and stream ({int(again.ptr) != block[2]})")
    del again
    taken.clear()
    with S:
        dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
    check(refused(m) and not any(t[2] for t in taken), f"(vii) a read right after: no block asked or lent ({taken}): {m[:80]}")
    # (vii) the give-back's guard, with two GPUs: while that work is pending on GPU 0, eight threads' small reads on GPU 1
    # whose new slots' setup is made to fail (CPPTIFF_GPU_TEST_FAIL=setupoom:0) make no give-back (the library says no
    # words while any context has set-aside work) and release nothing kept on GPU 0; once the work there has ended, the
    # same burst makes the give-back (once a second)
    if two_gpus:
        def still_lost():
            # (the premise, after the burst: GPU 0's work still pending)
            with S:
                return refused(attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))[1])
        backs = [0]
        _cb = wr._Lend.caches_back
        def counted(self):
            backs[0] += 1
            return _cb(self)
        wr._Lend.caches_back = counted
        def burst():
            errs = []
            def one(i):
                with D1:
                    o = cupy.empty(small.shape, small.dtype)
                    try:
                        cpptiff.read_tiff(ps, out=o)
                    except Exception as e:
                        errs.append(str(e)[:80])
            th = [threading.Thread(target=one, args=(i,)) for i in range(8)]
            [t.start() for t in th]
            [t.join(60) for t in th]
            return errs
        kept0 = [k for k in wr._kept_after_lost_work]
        lk0 = [e for e in wr._lend_kept if e[1] == 0]
        os.environ['CPPTIFF_GPU_TEST_FAIL'] = 'setupoom:0'
        wr._lend_setup_gave.clear()
        e1 = burst()
        os.environ.pop('CPPTIFF_GPU_TEST_FAIL', None)
        same = len(wr._kept_after_lost_work) == len(kept0) and all(a is b for a, b in zip(wr._kept_after_lost_work, kept0)) and \
            [e for e in wr._lend_kept if e[1] == 0] == lk0
        check(backs[0] == 0 and same and still_lost(),
              f"(vii) while GPU 0's work is pending, GPU 1's setups short of memory make no give-back ({backs[0]}) and nothing kept on GPU 0 "
              f"is released ({'unchanged' if same else 'CHANGED'}); {len(e1)} of 8 failed for their setup")
        # (the test's own references to what was kept let go: they would hold the block)
        del kept0, lk0
    spin_stream.synchronize()
    taken.clear()
    used0 = cupy.get_default_memory_pool().used_bytes()
    with S:
        dt, m = until_free(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
    first_lent = [t for t in taken if t[2]]
    still = sum(1 for k in wr._kept_after_lost_work if int(getattr(k, 'ptr', 0)) == block[2])
    back = used0 - cupy.get_default_memory_pool().used_bytes()
    check(m == '' and still == 0 and block[2] != 0 and back >= block[1],
          f"(vii) the first read that works there gives the kept block back: kept {still} time(s) after it, CuPy's pool's used "
          f"memory down by {back >> 20} MiB (the block {block[1] >> 20} MiB)")
    if two_gpus:
        backs[0] = 0
        time.sleep(1.1)
        wr._lend_setup_gave.clear()
        os.environ['CPPTIFF_GPU_TEST_FAIL'] = 'setupoom:0'
        e2 = burst()
        os.environ.pop('CPPTIFF_GPU_TEST_FAIL', None)
        wr._Lend.caches_back = _cb
        check(backs[0] >= 1, f"(vii) once GPU 0's work has ended, GPU 1's setups short of memory make the give-back ({backs[0]}; "
                             f"{len(e2)} of 8 failed)")
    taken.clear()
    with S:
        dt2, m2 = attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
        S.synchronize()
    # (the first read that works may be lent already: the library's query, asked as it is admitted, ends the pause)
    check(m == '' and m2 == '' and any(t[2] for t in taken) and np.array_equal(cupy.asnumpy(o1), big),
          f"(vii) once the work ended: the first read that works is lent {first_lent[-1:] or 'nothing'}, the next is lent again "
          f"({taken[-1:]}), the data {'right' if np.array_equal(cupy.asnumpy(o1), big) else 'WRONG'}")

# (viii) losses in a context of cuCtxCreate
import ctypes
import torch
cu = ctypes.CDLL('libcuda.so.1')
def cuck(r, what):
    if r:
        raise RuntimeError(f'{what}: CUDA error {r}')
spin_ptx = (b".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            b" .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            b"L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n\0")
# (float32 stacks for the tensors: a small one for the other context's read, a big one for the primary context's)
f_small = (np.arange(3*2048*2048) % 2039).astype(np.float32).reshape(3, 2048, 2048)    # 48 MB
f_big = (np.arange(8*2048*2048) % 2053).astype(np.float32).reshape(8, 2048, 2048)      # 128 MB
pfs, pfb = os.path.join(d, 'f_small_zstd.tif'), os.path.join(d, 'f_big_zstd.tif')
cpptiff.write_tiff(pfs, f_small, 'zstd'); cpptiff.write_tiff(pfb, f_big, 'zstd')
w_data = (np.arange(4*1024*2048) % 4091).astype(np.uint16).reshape(4, 1024, 2048)     # 16 MB
# (the primary context's outs, made first: PyTorch set up there)
t_p = torch.empty(f_big.shape, dtype=torch.float32, device='cuda')
o_p = cupy.empty(big.shape, big.dtype)
# (each read twice: a kind and size known, so that these reads, of 128 MB, are lent a block at admit, as they would be
# beside the lost work were lending not paused)
for _ in range(2):
    cpptiff.read_tiff(pfb, out=t_p); cpptiff.read_tiff(pb, out=o_p)
torch.cuda.synchronize(); cupy.cuda.Device(0).synchronize()
# (the allocators' caches emptied, so that what they hand out while the other context is current is that context's)
torch.cuda.empty_cache(); cupy.get_default_memory_pool().free_all_blocks()
dev0 = ctypes.c_int()
cuck(cu.cuDeviceGet(ctypes.byref(dev0), 0), 'cuDeviceGet')
popped = ctypes.c_void_p()
def ctx_of(ptr):
    a = ctypes.c_void_p()
    cuck(cu.cuPointerGetAttribute(ctypes.byref(a), 1, ctypes.c_uint64(int(ptr))), 'cuPointerGetAttribute')
    return a.value
def cupy_in_c(shape, dtype):
    # (CuPy memory made while the context is current, by cudaMalloc, not from the pool)
    m_ = cupy.cuda.memory.Memory(int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return cupy.ndarray(shape, dtype, cupy.cuda.MemoryPointer(m_, 0))
class Other:
    # (a context of cuCtxCreate with its spinning kernel and its stream; current between enter and leave)
    def __init__(self):
        self.ctx, self.mod, self.fn, self.hog = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        cuck(cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev0), 'cuCtxCreate')
        cuck(cu.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(spin_ptx)), 'cuModuleLoadData')
        cuck(cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b'spin'), 'cuModuleGetFunction')
        cuck(cu.cuStreamCreate(ctypes.byref(self.hog), 1), 'cuStreamCreate')
        self.leave()
    def enter(self):
        cuck(cu.cuCtxPushCurrent_v2(self.ctx), 'cuCtxPushCurrent')
    def leave(self):
        cuck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
        cupy.cuda.Device(0).use()
    def spin(self, sec):
        ns = ctypes.c_uint64(int(sec * 1e9))
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(ns), ctypes.c_void_p))
        cuck(cu.cuLaunchKernel(self.fn, sms*32, 1, 1, 64, 1, 1, 0, self.hog, args, None), 'cuLaunchKernel')
    def running(self):
        self.enter()
        r = cu.cuStreamQuery(self.hog) == 600
        self.leave()
        return r
    def finish(self):
        self.enter()
        cuck(cu.cuCtxSynchronize(), 'cuCtxSynchronize')
        self.leave()
pw = os.path.join(d, 'w_ctx.tif')
oth = [Other(), Other(), Other()]
# (each context's memory made, and its call warmed, while it is current)
oth[0].enter(); o_c = cupy_in_c(small.shape, small.dtype); cpptiff.read_tiff(ps, out=o_c, stream=None); oth[0].leave()
oth[1].enter(); t_c = torch.empty(f_small.shape, dtype=torch.float32, device='cuda'); cpptiff.read_tiff(pfs, out=t_c); oth[1].leave()
oth[2].enter(); g_c = cupy_in_c(w_data.shape, w_data.dtype); g_c.set(w_data); cpptiff.write_tiff(pw, g_c, 'zstd'); oth[2].leave()
for o_ in oth:
    o_.finish()
in_c = [ctx_of(o_c.data.ptr) == oth[0].ctx.value, ctx_of(t_c.data_ptr()) == oth[1].ctx.value, ctx_of(g_c.data.ptr) == oth[2].ctx.value]
for o_ in oth:
    o_.enter(); o_.spin(40); o_.leave()
time.sleep(0.3)
taken.clear()
os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
lost = []
oth[0].enter(); lost.append(attempt(lambda: cpptiff.read_tiff(ps, out=o_c, stream=None))); oth[0].leave()
oth[1].enter(); lost.append(attempt(lambda: cpptiff.read_tiff(pfs, out=t_c))); oth[1].leave()
oth[2].enter(); lost.append(attempt(lambda: cpptiff.write_tiff(pw, g_c, 'zstd'))); oth[2].leave()
del os.environ['CPPTIFF_GPU_TIMEOUT']
lent_c = list(taken)
mine = (o_c, t_c, g_c)
def kept_n():
    return [sum(1 for k in wr._kept_after_lost_work if k is x) for x in mine]
check(all(in_c) and all('may still' in m_ for _, m_ in lost) and all(n_ >= 1 for n_ in kept_n()) and bool(wr._lend_lost_on(0))
      and wr._gpu_lost_work(0),
      f"(viii) a read into CuPy memory, a read into a PyTorch tensor and a write of CuPy data, each made in a cuCtxCreate context "
      f"(theirs: {in_c}), behind that context's kernel time out ({', '.join(f'{t_:.1f} s' for t_, _ in lost)}: "
      f"{' | '.join(m_[:45] for _, m_ in lost)}); kept {kept_n()}, lending paused there; blocks lent to them: {lent_c}")
# (back to the primary context: reads there work while the other context's work runs)
taken.clear()
beside = [attempt(lambda: cpptiff.read_tiff(pb, out=o_p)), attempt(lambda: cpptiff.read_tiff(pfb, out=t_p))]
asked = list(taken)
running = all(o_.running() for o_ in oth)
# (the library's query, None where the library has none, as before it)
set_aside_on = getattr(wr, 'pybind11_gpu_set_aside_on', lambda device: None)
q = set_aside_on(0)
torch.cuda.synchronize()
right = np.array_equal(cupy.asnumpy(o_p), big) and bool(torch.equal(t_p.cpu(), torch.from_numpy(f_big)))
check(q == 1, f"(viii) the library's query while that work runs: {q}")
check(all(m_ == '' for _, m_ in beside) and right and running and not asked and wr._lend_lost_on(0) and wr._gpu_lost_work(0)
      and all(n_ >= 1 for n_ in kept_n()),
      f"(viii) while that work runs ({'yes' if running else 'NO'}), reads in the primary context into a CuPy array and a PyTorch "
      f"tensor work ({[m_[:40] for _, m_ in beside]}, the data {'right' if right else 'WRONG'}) and ask nothing of the "
      f"allocators ({asked}): lending stays paused ({bool(wr._lend_lost_on(0))}), _gpu_lost_work {wr._gpu_lost_work(0)}, the lost calls' "
      f"outs and data still kept ({kept_n()})")
check('cppzarr' not in sys.modules and not wr._sibling_lost(0), "(viii) cpp-zarr not loaded: its lost-work answer plays no part")
# (a child made by fork() while that work runs: it has nothing set aside and cannot use the parent's CUDA, so the counts
# say nothing is set aside, the query says 0 and _gpu_lost_work False there; asked without touching CUDA)
rfd, wfd = os.pipe()
pid = os.fork()
if pid == 0:
    try:
        ans = (wr._gpu_lost_work(0), wr.pybind11_gpu_nothing_set_aside(), wr.pybind11_gpu_set_aside_on(0))
        os.write(wfd, repr(ans).encode())
    finally:
        os._exit(0)
os.close(wfd)
child = os.read(rfd, 200).decode()
os.close(rfd)
how = os.waitpid(pid, 0)[1]
check(child == '(False, 1, 0)' and how == 0 and wr._gpu_lost_work(0),
      f"(viii) in a child forked while that work runs: _gpu_lost_work, nothing set aside, the query: {child} ((False, 1, 0)), its wait status {how}; "
      f"the parent still says its work may run ({wr._gpu_lost_work(0)})")
# (the kernel ended: the next read ends the pause and lets them go)
for o_ in oth:
    o_.finish()
t = time.perf_counter()
while set_aside_on(0) == 1 and time.perf_counter() - t < 10:
    time.sleep(0.05)
taken.clear()
dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o_p))
lent_after = [t_ for t_ in taken if t_[2]]
check(m == '' and not wr._lend_lost_on(0) and not wr._gpu_lost_work(0) and kept_n() == [0, 0, 0] and (bool(lent_after) or not LENDING),
      f"(viii) once that work ended, the next read ({m[:60] or 'worked'}) ends the pause ({not wr._lend_lost_on(0)}), is lent at "
      f"its admit ({lent_after[-1:] if LENDING else 'CPPTIFF_GPU_LEND=0'}) and lets the outs and data go (still kept {kept_n()})")
del o_c, t_c, g_c, mine
torch.cuda.synchronize()
torch.cuda.empty_cache()

# (ix) the library's query beside a CUDA graph capture of another thread: gpu_query_capture.py, in a process of its own
# (a capture that fails can break later ones in the same process)
qc = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_query_capture.py'), d],
                    capture_output=True, text=True, timeout=600)
for line in qc.stdout.splitlines():
    if line.startswith(('ok ', 'FAIL ')):
        print('(ix) ' + line, flush=True)
check(qc.returncode == 0, f"(ix) gpu_query_capture.py exit {qc.returncode}{'' if qc.returncode == 0 else ': ' + (qc.stderr or qc.stdout)[-300:]}")

print('GPU LOST WORK TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.stdout.flush()
os._exit(1 if failures else 0)
