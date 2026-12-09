# GPU reads and writes after one that timed out with its work still queued (Linux, an NVIDIA GPU, CuPy; run by hand:
# python gpu_lost_work.py <dir>; about 4 minutes). A kernel on a stream of its own fills every SM for SPIN seconds, so
# that a read's or write's GPU work cannot run:
# (i)   a read with CPPTIFF_GPU_TIMEOUT=3 fails after about 3 s ("its work may still write into out"); reads right after
#       it, a small one and one bigger than it (whose buffers would have to grow), fail within 0.1 s with "the GPU is
#       still running the work of an earlier call that timed out" and touch nothing; gpu_release_buffers() returns at
#       once; once the kernel and the lost work end, a read reads the file as the CPU does;
# (ii)  the same for a write ("its work may still read the data"), then a write that reads back right;
# (iii) reads right after a lost read on stream 0 and with stream=None under the default CuPy stream.
# The process's first GPU calls are made before the kernel: CUDA's setup (loading kernels, first allocations) can wait
# while other work fills the GPU, which CPPTIFF_GPU_TIMEOUT does not bound.
import os, sys, time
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

LOST = 'the GPU is still running the work of an earlier call that timed out'
def until_free(f):
    # (retried while the lost work runs, at most 2 minutes)
    t = time.perf_counter()
    while True:
        dt, m = attempt(f)
        if LOST not in m or time.perf_counter() - t > 120:
            return dt, m
        time.sleep(0.5)

big = (np.arange(16*2048*2048) % 4093).astype(np.uint16).reshape(16, 2048, 2048)       # 128 MB
bigger = (np.arange(24*2048*2048) % 4091).astype(np.uint16).reshape(24, 2048, 2048)    # 192 MB
small = (np.arange(4*512*512) % 4093).astype(np.uint16).reshape(4, 512, 512)
pb, pg, ps = (os.path.join(d, n) for n in ('big_zstd.tif', 'bigger_zstd.tif', 'small_zstd.tif'))
cpptiff.write_tiff(pb, big, 'zstd'); cpptiff.write_tiff(pg, bigger, 'zstd'); cpptiff.write_tiff(ps, small, 'zstd')
g_big = cupy.asarray(big)
# (CUDA's setup and nvCOMP's first use, before the kernel)
cpptiff.read_tiff(pb, gpu=True); cpptiff.write_tiff(os.path.join(d, 'warm.tif'), g_big, 'zstd')
cupy.cuda.Device().synchronize()
S = cupy.cuda.Stream(non_blocking=True)

# (i) reads (the outputs made, and zeroed, before the kernel: work queued on the read's stream before it, which a
# kernel filling the GPU holds up, is waited for and not timed)
with S:
    o1 = cupy.empty(big.shape, big.dtype); o2 = cupy.zeros(small.shape, small.dtype); o3 = cupy.zeros(bigger.shape, bigger.dtype)
S.synchronize()
start_spinner()
with S:
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, stream=S))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 6 and 'may still write into out' in m, f"(i) read 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, stream=S))
    check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(i) read 2, small, right after: {dt:.3f} s, {m[:100]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(pg, out=o3, stream=S))
    check(dt < 0.1 and m.startswith(LOST), f"(i) read 2, bigger than read 1, right after: {dt:.3f} s, {m[:100]}")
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
    dt, m = attempt(lambda: cpptiff.write_tiff(os.path.join(d, 'w1.tif'), g_big, 'zstd', stream=S))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 8 and 'may still read the data' in m, f"(ii) write 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
    dt, m = attempt(lambda: cpptiff.write_tiff(os.path.join(d, 'w2.tif'), cupy.asarray(small), 'zstd', stream=S))
    check(dt < 0.1 and LOST in m and 'may still' not in m, f"(ii) write 2 right after: {dt:.3f} s, {m[:120]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, stream=S))
    check(dt < 0.1 and m.startswith(LOST), f"(ii) a read right after: {dt:.3f} s, {m[:100]}")
    t = time.perf_counter(); cpptiff.gpu_release_buffers(); dt = time.perf_counter() - t
    check(dt < 0.1, f"(ii) gpu_release_buffers() while the lost work runs: {dt:.3f} s")
spin_stream.synchronize()
with S:
    pw = os.path.join(d, 'w3.tif')
    dt, m = until_free(lambda: cpptiff.write_tiff(pw, g_big, 'zstd', stream=S))
    check(m == '' and np.array_equal(cpptiff.read_tiff(pw), big), f"(ii) write 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'reads back right'}")

# (iii) after a lost read: stream 0, and stream=None under the default CuPy stream
for name, kw in (('stream=0', {'stream': 0}), ('stream=None, default CuPy stream', {})):
    o1 = cupy.empty(big.shape, big.dtype); o2 = cupy.zeros(small.shape, small.dtype)
    cupy.cuda.Device().synchronize()
    start_spinner()
    os.environ['CPPTIFF_GPU_TIMEOUT'] = '3'
    dt, m = attempt(lambda: cpptiff.read_tiff(pb, out=o1, **kw))
    del os.environ['CPPTIFF_GPU_TIMEOUT']
    check(2.5 < dt < 6 and 'may still write into out' in m, f"(iii) {name}: read 1, timeout 3 s: {dt:.2f} s, {m[:80]}")
    dt, m = attempt(lambda: cpptiff.read_tiff(ps, out=o2, **kw))
    check(dt < 0.1 and m.startswith(LOST), f"(iii) {name}: read 2 right after: {dt:.3f} s, {m[:80]}")
    spin_stream.synchronize()
    dt, m = until_free(lambda: cpptiff.read_tiff(ps, out=o2, **kw))
    cupy.cuda.Device().synchronize()
    check(m == '' and np.array_equal(cupy.asnumpy(o2), small), f"(iii) {name}: read 3 once it ended: {dt:.2f} s, {m[:80] or 'the data'}")

print('GPU LOST WORK TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.exit(1 if failures else 0)
