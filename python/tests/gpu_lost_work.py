# GPU reads and writes after one that timed out with its work still queued (Linux, an NVIDIA GPU, CuPy; run by hand:
# python gpu_lost_work.py <dir>; about 6 minutes, with nvCOMP or without). A kernel on a stream of its own fills every
# SM for SPIN seconds, so that a read's or write's GPU work cannot run:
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
# The process's first GPU calls are made before the kernel: CUDA's setup (loading kernels, first allocations) can wait
# while other work fills the GPU, which CPPTIFF_GPU_TIMEOUT does not bound.
import os, subprocess, sys, threading, time
import numpy as np
import cupy
import cpptiff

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
        check(False, f"(v) {nth} thread(s): the child failed: {r.stderr[-300:]}")
        continue
    r5, r20, right = (int(v) for v in line[0].split()[1:])
    check(r20 - r5 < 256 and right == 1, f"(v) reads decoded on the host from {nth} thread(s), CPPTIFF_GPU_KEEP_MB=64: resident memory "
                                         f"{r5} MiB after the 5th read, {r20} MiB after the 20th, the data {'right' if right else 'wrong'}")

print('GPU LOST WORK TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.stdout.flush()
os._exit(1 if failures else 0)
