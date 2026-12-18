# The library's query of set-aside work (gpuTiffSetAsideOn, through the wrapper's pybind11_gpu_set_aside_on) beside a
# CUDA graph capture of another thread (Linux, an NVIDIA GPU, CuPy and PyTorch; run in a process of its own, as
# gpu_lost_work.py does: a capture that fails can break later ones in the same process): python gpu_query_capture.py
# <dir>. A read behind a kernel that fills every SM times out, so that its work is set aside: (A) in the primary
# context, (B) in a context of cuCtxCreate, behind that context's kernel, which holds it to the kernel's end. While it
# runs, the main thread captures a graph with PyTorch's CUDAGraph (the global capture mode) and, inside the capture,
# another thread in the default capture mode asks the query: the capture stays valid (its replay gives the values) and
# the answer is 1; once the work has ended, the same again answers 0.
import os, sys, threading, time
import numpy as np
import cupy
import torch
import cpptiff
from cpptiff import cpptiffwrappers as wr

SPIN = 20
d = sys.argv[1]
failures = 0
def check(cond, what):
    global failures
    print(('ok    ' if cond else 'FAIL  ') + what, flush=True)
    failures += not cond

p = os.path.join(d, 'qc_lzw.tif')
a = (np.arange(8 * 2048 * 2048) % 3001).astype(np.uint16).reshape(8, 2048, 2048)
cpptiff.write_tiff(p, a, 'lzw')
out = cupy.empty(a.shape, a.dtype)
cpptiff.read_tiff(p, out=out)
cupy.cuda.Device(0).synchronize()
x = torch.ones(1 << 20, device='cuda')
# (made, and PyTorch's kernels run once, before any spinning kernel: a process's first torch.cuda.Stream() waits for the
# primary context's running kernels, which would hold the capture until the work set aside there had ended)
SIDE = torch.cuda.Stream()
_ = (x * 3) + 1
torch.cuda.synchronize()
sms = cupy.cuda.Device().attributes['MultiProcessorCount']
spin = cupy.RawKernel(r'''
extern "C" __global__ void spin(unsigned long long ns){
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while(t - t0 < ns);
}''', 'spin')
spin_stream = cupy.cuda.Stream(non_blocking=True)

def capture_beside():
    # (the main thread captures on a side stream in the global capture mode, with CUDAGraph's capture_begin and
    # capture_end, which unlike torch.cuda.graph do not synchronize the device first (that would wait for the set-aside
    # work); inside the capture, another thread in the default capture mode asks the query. The replay is checked by
    # the caller, once the kernel has ended)
    go, done, got = threading.Event(), threading.Event(), {}
    def asker():
        go.wait(30)
        try:
            got['q'] = wr.pybind11_gpu_set_aside_on(0)
        except Exception as e:
            got['q'] = f'{type(e).__name__}: {e}'
        finally:
            done.set()
    th = threading.Thread(target=asker)
    th.start()
    g = torch.cuda.CUDAGraph()
    side = SIDE
    err, z2 = '', None
    try:
        with torch.cuda.stream(side):
            g.capture_begin()
            try:
                z = x * 3
                go.set()
                done.wait(30)
                z2 = z + 1
            finally:
                g.capture_end()
    except Exception as e:
        err = f'{type(e).__name__}: {str(e)[:150]}'
    go.set()
    th.join(30)
    return got.get('q'), err, g, z2

def replayed(g, z2):
    # (the captured graph replayed: its values right)
    try:
        g.replay()
        torch.cuda.synchronize()
        return '' if bool((z2 == 4).all()) else 'the replay gave wrong values'
    except Exception as e:
        return f'{type(e).__name__}: {str(e)[:150]}'

kept = []
# (A) work set aside in the primary context: a read behind a kernel there times out; the query beside a capture answers
# 1 while the kernel runs, and 0 once it and the read's work have ended
with spin_stream:
    spin((sms * 32,), (64,), (np.uint64(int(SPIN * 1e9)),))
time.sleep(0.3)
os.environ['CPPTIFF_GPU_TIMEOUT'] = '1'
o = cupy.empty(a.shape, a.dtype)
try:
    cpptiff.read_tiff(p, out=o)
    lost = 'worked'
except Exception as e:
    lost = str(e)
del os.environ['CPPTIFF_GPU_TIMEOUT']
kept.append(o)
running = not spin_stream.done
q, err, g, z2 = capture_beside()
running = running and not spin_stream.done
spin_stream.synchronize()
if not err:
    err = replayed(g, z2)
check('may still' in lost and running and q == 1 and err == '',
      f"(A) while a timed-out read's work set aside in the primary context runs ({'yes' if running else 'NO'}), the query beside "
      f"a capture: {q} (1), the capture {err or 'valid, its replay right'}; the read: {lost[:70]}")
t = time.perf_counter()
while wr.pybind11_gpu_set_aside_on(0) == 1 and time.perf_counter() - t < 10:
    time.sleep(0.05)
q, err, g, z2 = capture_beside()
if not err:
    err = replayed(g, z2)
check(q == 0 and err == '', f"(A) once that work has ended, the query beside a capture: {q} (0), the capture {err or 'valid, its replay right'}")
# (B) work set aside in a context of cuCtxCreate, behind that context's kernel, which holds it until the kernel ends (the
# GPU runs one context's work at a time): while it runs, the query beside a capture in the primary context answers 1
# and the capture stays valid; once it has ended, 0, the capture valid
import ctypes
cu = ctypes.CDLL('libcuda.so.1')
def cuck(r, what):
    if r:
        raise RuntimeError(f'{what}: CUDA error {r}')
spin_ptx = (b".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            b" .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            b"L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n\0")
dev0, ctx_c, mod_c, fn_c, hog_c, popped = (ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(),
                                           ctypes.c_void_p(), ctypes.c_void_p())
cuck(cu.cuDeviceGet(ctypes.byref(dev0), 0), 'cuDeviceGet')
cuck(cu.cuCtxCreate_v2(ctypes.byref(ctx_c), 0, dev0), 'cuCtxCreate')
cuck(cu.cuModuleLoadData(ctypes.byref(mod_c), ctypes.c_char_p(spin_ptx)), 'cuModuleLoadData')
cuck(cu.cuModuleGetFunction(ctypes.byref(fn_c), mod_c, b'spin'), 'cuModuleGetFunction')
cuck(cu.cuStreamCreate(ctypes.byref(hog_c), 1), 'cuStreamCreate')
mem_c = cupy.cuda.memory.Memory(a.nbytes)
o_c = cupy.ndarray(a.shape, a.dtype, cupy.cuda.MemoryPointer(mem_c, 0))
# (warmed: the read once, before the kernel)
cpptiff.read_tiff(p, out=o_c, stream=None)
cuck(cu.cuCtxSynchronize(), 'cuCtxSynchronize')
ns = ctypes.c_uint64(int(SPIN * 1e9))
args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(ns), ctypes.c_void_p))
cuck(cu.cuLaunchKernel(fn_c, sms * 32, 1, 1, 64, 1, 1, 0, hog_c, args, None), 'cuLaunchKernel')
time.sleep(0.3)
os.environ['CPPTIFF_GPU_TIMEOUT'] = '1'
try:
    cpptiff.read_tiff(p, out=o_c, stream=None)
    lost = 'worked'
except Exception as e:
    lost = str(e)
del os.environ['CPPTIFF_GPU_TIMEOUT']
kept.append(o_c)
cuck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
cupy.cuda.Device(0).use()
q, err, g, z2 = capture_beside()
cuck(cu.cuCtxPushCurrent_v2(ctx_c), 'cuCtxPushCurrent')
running = cu.cuStreamQuery(hog_c) == 600
cuck(cu.cuStreamSynchronize(hog_c), 'cuStreamSynchronize')
cuck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
cupy.cuda.Device(0).use()
if not err:
    err = replayed(g, z2)
check('may still' in lost and running and q == 1 and err == '',
      f"(B) while a timed-out read's work runs in a cuCtxCreate context ({'yes' if running else 'NO'}), the query beside a "
      f"capture: {q} (1), the capture {err or 'valid, its replay right'}; the read: {lost[:70]}")
t = time.perf_counter()
while wr.pybind11_gpu_set_aside_on(0) == 1 and time.perf_counter() - t < 10:
    time.sleep(0.05)
q, err, g, z2 = capture_beside()
if not err:
    err = replayed(g, z2)
check(q == 0 and err == '', f"(B) once that work has ended, the query beside a capture: {q} (0), the capture {err or 'valid, its replay right'}")
print('GPU QUERY CAPTURE TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.stdout.flush()
os._exit(1 if failures else 0)
