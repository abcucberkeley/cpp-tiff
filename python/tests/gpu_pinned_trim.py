# Pinned host memory GPU reads keep (Linux, an NVIDIA GPU, CuPy; run by hand: python gpu_pinned_trim.py <dir>), with
# nvCOMP turned off, each case in a child process of its own:
# - kept: an uncompressed 32 MiB stack is read into GPU memory through a slot's pinned staging (about 40 MiB; no strip of
#   it is decoded on the host), then a small zstd stack is decoded on the host and ends alone. With CPPTIFF_GPU_KEEP_MB=64
#   the staging is above half of the cap, but a read decoded on the GPU grew it, so it stays: resident memory drops by
#   less than 16 MiB more than with CPPTIFF_GPU_KEEP_MB=4096.
# - trimmed: a 128 MiB zstd stack decoded on the host. With a cap of 64 MiB its parts are not cut (3/8 of the cap is under
#   64 MB), its staging is above half of the cap and it grew it, so the read lets it go as it ends; with a cap of 256 MiB
#   its parts stage at most 96 MiB (2 parts), its two buffers stay under 128 MiB, and it keeps them: resident memory grows
#   by at least 64 MiB more over the read with the cap of 256 MiB.
# - parts: the same read in 1 part with CPPTIFF_GPU_KEEP_MB=0, 0.5, 1G (warned about, the default used) and unset, and in
#   2 with 256 (CPPTIFF_GPU_PROFILE's count).
import os
import subprocess
import sys

import numpy as np
import cpptiff

CHILD = r"""
import sys
import numpy as np, cupy, cpptiff
mode, p, small, big = sys.argv[1:5]
def rss():
    with open('/proc/self/status') as f:
        return [int(l.split()[1]) for l in f if l.startswith('VmRSS')][0] >> 10
s_out = cupy.empty((64, 64), dtype=np.uint16)
cpptiff.read_tiff(small, out=s_out); cupy.cuda.Device().synchronize()
if mode == 'kept':
    a = cpptiff.read_tiff(p)
    out = cupy.empty(a.shape, dtype=a.dtype)
    cpptiff.read_tiff(p, out=out); cupy.cuda.Device().synchronize()
    r0 = rss()
    cpptiff.read_tiff(small, out=s_out); cupy.cuda.Device().synchronize()
    print('RSS', r0, rss(), int(np.array_equal(cupy.asnumpy(out), a)))
else:
    b = cpptiff.read_tiff(big)
    out = cupy.empty(b.shape, dtype=b.dtype)
    cupy.cuda.Device().synchronize()
    r0 = rss()
    cpptiff.read_tiff(big, out=out); cupy.cuda.Device().synchronize()
    print('RSS', r0, rss(), int(np.array_equal(cupy.asnumpy(out), b)))
"""

d = sys.argv[1]
os.makedirs(d, exist_ok=True)
p, small, big = (os.path.join(d, n) for n in ('trim_none.tif', 'trim_small.tif', 'trim_big.tif'))
cpptiff.write_tiff(p, ((np.arange(16 * 1024 * 1024, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(16, 1024, 1024), 'none')
cpptiff.write_tiff(small, np.zeros((64, 64), np.uint16), 'zstd')
cpptiff.write_tiff(big, ((np.arange(64 * 1024 * 1024, dtype=np.uint64) * 2654435761 >> 7) % 65536).astype(np.uint16).reshape(64, 1024, 1024), 'zstd')
failed = False


def child(mode, cap, profile=False):
    env = dict(os.environ, CPPTIFF_NVCOMP='0')
    env.pop('CPPTIFF_GPU_TIMEOUT', None)
    env.pop('CPPTIFF_GPU_PART_MAX_MB', None)
    env.pop('CPPTIFF_GPU_KEEP_MB', None)
    if cap is not None:
        env['CPPTIFF_GPU_KEEP_MB'] = cap
    if profile:
        env['CPPTIFF_GPU_PROFILE'] = '1'
    r = subprocess.run([sys.executable, '-c', CHILD, mode, p, small, big], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith('RSS')]
    if r.returncode or not line:
        print(f'FAIL  {mode}, CPPTIFF_GPU_KEEP_MB={cap}: the child failed: {r.stderr[-300:]}')
        sys.exit(1)
    r0, r1, right = (int(v) for v in line[0].split()[1:])
    print(f'{mode}, CPPTIFF_GPU_KEEP_MB={cap}: resident memory {r0} MiB before the read, {r1} MiB after it, the data {"right" if right else "WRONG"}')
    if not right:
        sys.exit(1)
    return r1 - r0, r.stderr


def report(ok, what):
    global failed
    print(('ok    ' if ok else 'FAIL  ') + what)
    failed = failed or not ok


grew = {cap: child('kept', cap)[0] for cap in ('64', '4096')}
report(grew['64'] > grew['4096'] - 16,
       "a read decoded on the host that ends alone keeps an idle slot's pinned buffer that a read decoded on the GPU grew, above half of "
       f"the cap: resident memory changed {grew['64']} MiB with a cap of 64 MiB, {grew['4096']} MiB with one of 4096 MiB")
grew = {cap: child('trimmed', cap)[0] for cap in ('64', '256')}
report(grew['256'] >= grew['64'] + 64,
       "a read decoded on the host lets the staging it grew above half of the cap go (cap 64 MiB) and keeps its own staging of parts "
       f"of 3/8 of the cap (cap 256 MiB): resident memory grew {grew['64']} and {grew['256']} MiB")
for cap, want in (('0', 1), ('0.5', 1), ('1G', 1), (None, 1), ('256', 2)):
    _, err = child('trimmed', cap, profile=True)
    counts = [int(l.split(' in ')[1].split()[0]) for l in err.splitlines() if l.startswith('cpp-tiff GPU read: ') and ' in ' in l]
    warned = 'CPPTIFF_GPU_KEEP_MB="1G" is not a number' in err
    report(counts[-1:] == [want] and (warned == (cap == '1G')),
           f'CPPTIFF_GPU_KEEP_MB={cap}: the 128 MiB read decoded on the host in {counts[-1:]} parts (want {want})' +
           ('' if cap != '1G' else ', warned' if warned else ', NOT warned'))
print('GPU PINNED TRIM TEST ' + ('FAILED' if failed else 'PASSED'), flush=True)
sys.exit(1 if failed else 0)
