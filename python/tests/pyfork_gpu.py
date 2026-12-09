# GPU reads and writes from Python in a child made by os.fork() after the parent read with 4 CPU threads (Linux; run
# by hand on a GPU node: python pyfork_gpu.py <dir> clean|cudaparent).
# clean: the parent never used CUDA before forking (CuPy imported, no CUDA call): the child must read into CuPy and
# write from CuPy with num_threads 4, 1 and the default. cudaparent: the parent read on the GPU before forking: the
# child's calls must end (an exception), not hang, and cpp-tiff's must say that CUDA cannot be used in a child made by
# fork() (gpu_available() too, and a read into the parent's GPU memory). Each child is killed by alarm(120) if it hangs.
import json, os, signal, sys, warnings
import numpy as np
import cpptiff
import cupy
d, mode = sys.argv[1], sys.argv[2]
a = (np.random.default_rng(3).random((24, 600, 700)) * 4000).astype(np.uint16)
lzw, zst = os.path.join(d, 'pf_lzw.tif'), os.path.join(d, 'pf_zstd.tif')
cpptiff.write_tiff(lzw, a, 'lzw', num_threads=4)
cpptiff.write_tiff(zst, a, 'zstd', num_threads=4)
assert np.array_equal(cpptiff.read_tiff(lzw, num_threads=4), a)
print(f'parent ({mode}): 4-thread CPU write and read done, {len(os.listdir("/proc/self/task"))} threads', flush=True)
if mode == 'cudaparent':
    g = cpptiff.read_tiff(lzw, gpu=True, num_threads=4)
    assert np.array_equal(cupy.asnumpy(g), a)
    parent_cai = dict(g.__cuda_array_interface__, stream=None)
    print('parent: GPU read done before the fork', flush=True)
r, w = os.pipe()
with warnings.catch_warnings():
    warnings.simplefilter('ignore', DeprecationWarning)
    pid = os.fork()
if pid == 0:
    os.close(r)
    signal.alarm(120)
    out = []
    bad = 0
    if mode == 'cudaparent':
        # cpp-tiff's own messages (CuPy's calls fail before cpp-tiff's below)
        ok_, why_ = cpptiff.gpu_available()
        good = not ok_ and 'child made by fork()' in why_
        bad += not good
        out.append(f'child: gpu_available() = {(ok_, why_)}' + ('' if good else '  <- WRONG'))

        class CAI:
            def __init__(self, cai):
                self.__cuda_array_interface__ = cai
        try:
            cpptiff.read_tiff(lzw, out=CAI(parent_cai))
            bad += 1
            out.append('child: read into the parent\'s GPU memory: returned  <- WRONG')
        except Exception as e:
            good = 'child made by fork()' in str(e)
            bad += not good
            out.append(f'child: read into the parent\'s GPU memory: {type(e).__name__}: {str(e)[:300]}' + ('' if good else '  <- WRONG'))
    for n in (4, 1, None):
        kw = {} if n is None else {'num_threads': n}
        for f in (lzw, zst):
            try:
                g = cpptiff.read_tiff(f, gpu=True, **kw)
                ok = np.array_equal(cupy.asnumpy(g), a)
                bad += not ok
                out.append(f'child: read_tiff(gpu=True) {os.path.basename(f)} num_threads={n}: {"OK" if ok else "DIFFERENT"}')
            except BaseException as e:
                bad += mode == 'clean'
                out.append(f'child: read_tiff(gpu=True) {os.path.basename(f)} num_threads={n}: {type(e).__name__}: {str(e)[:200]}')
        for comp in ('lzw', 'zstd', 'none'):
            p = os.path.join(d, f'pf_gw_{comp}_{n}.tif')
            try:
                cpptiff.write_tiff(p, cupy.asarray(a), comp, **kw)
                ok = np.array_equal(cpptiff.read_tiff(p, num_threads=1), a)
                if ok and comp != 'zstd':
                    pc = os.path.join(d, f'pf_cw_{comp}.tif')
                    cpptiff.write_tiff(pc, a, comp, num_threads=1)
                    ok = open(p, 'rb').read() == open(pc, 'rb').read()
                bad += not ok
                out.append(f'child: write_tiff(CuPy) {comp} num_threads={n}: {"OK" if ok else "WRONG"}')
            except BaseException as e:
                bad += mode == 'clean'
                out.append(f'child: write_tiff(CuPy) {comp} num_threads={n}: {type(e).__name__}: {str(e)[:200]}')
    out.append(f'child: {len(os.listdir("/proc/self/task"))} threads at the end, failures {bad}')
    os.write(w, json.dumps(out).encode())
    os._exit(1 if bad else 0)
os.close(w)
data = b''
while True:
    part = os.read(r, 65536)
    if not part:
        break
    data += part
_, st = os.waitpid(pid, 0)
for l in (json.loads(data) if data else ['no answer from the child']):
    print(l)
if os.WIFSIGNALED(st):
    print(f'RESULT {mode}: child killed by signal {os.WTERMSIG(st)}' + (' (HUNG: alarm)' if os.WTERMSIG(st) == signal.SIGALRM else ''))
    sys.exit(1)
print(f'RESULT {mode}: child exited {os.WEXITSTATUS(st)}')
print('parent after the fork: 4-thread CPU read', 'OK' if np.array_equal(cpptiff.read_tiff(lzw, num_threads=4), a) else 'FAILED')
sys.exit(os.WEXITSTATUS(st))
