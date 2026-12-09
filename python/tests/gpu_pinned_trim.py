# Pinned host memory a GPU read decoded on the host lets go (Linux, an NVIDIA GPU, CuPy; run by hand: python
# gpu_pinned_trim.py <dir>): an uncompressed 32 MiB stack is read into GPU memory through a slot's pinned staging (about
# 40 MiB, kept for the next read: no strip of it is decoded on the host), then, with nvCOMP turned off, a small zstd stack
# is decoded on the host. In a child process of its own each, that read, which ends alone, lets the staging go with
# CPPTIFF_GPU_KEEP_MB=64 (it is above half of the cap) and keeps it with CPPTIFF_GPU_KEEP_MB=4096: the first child's
# resident memory drops by at least 24 MiB more over the second read than the second's. (A read decoded on the host stages
# at most 3/8 of the cap a part, and so keeps its own staging.)
import os
import subprocess
import sys

import numpy as np
import cpptiff

CHILD = r"""
import sys
import numpy as np, cupy, cpptiff
p, small = sys.argv[1], sys.argv[2]
def rss():
    with open('/proc/self/status') as f:
        return [int(l.split()[1]) for l in f if l.startswith('VmRSS')][0] >> 10
a = cpptiff.read_tiff(p)
out, s_out = cupy.empty(a.shape, dtype=a.dtype), cupy.empty((64, 64), dtype=np.uint16)
cpptiff.read_tiff(p, out=out); cupy.cuda.Device().synchronize()
r0 = rss()
cpptiff.read_tiff(small, out=s_out); cupy.cuda.Device().synchronize()
print('RSS', r0, rss(), int(np.array_equal(cupy.asnumpy(out), a)))
"""

d = sys.argv[1]
os.makedirs(d, exist_ok=True)
p, small = os.path.join(d, 'trim_none.tif'), os.path.join(d, 'trim_small.tif')
cpptiff.write_tiff(p, ((np.arange(16 * 1024 * 1024, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(16, 1024, 1024), 'none')
cpptiff.write_tiff(small, np.zeros((64, 64), np.uint16), 'zstd')
grew = {}
for cap in ('64', '4096'):
    env = dict(os.environ, CPPTIFF_NVCOMP='0', CPPTIFF_GPU_KEEP_MB=cap)
    env.pop('CPPTIFF_GPU_TIMEOUT', None)
    r = subprocess.run([sys.executable, '-c', CHILD, p, small], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith('RSS')]
    if r.returncode or not line:
        print(f'FAIL  CPPTIFF_GPU_KEEP_MB={cap}: the child failed: {r.stderr[-300:]}')
        sys.exit(1)
    r0, r1, right = (int(v) for v in line[0].split()[1:])
    grew[cap] = r1 - r0
    print(f'CPPTIFF_GPU_KEEP_MB={cap}: resident memory {r0} MiB before the small read, {r1} MiB after it, the data {"right" if right else "WRONG"}')
    if not right:
        sys.exit(1)
ok = grew['64'] + 24 <= grew['4096']
print(('ok    ' if ok else 'FAIL  ') + f"the read decoded on the host that ends alone lets an idle slot's pinned buffer above half of the cap go: "
      f"resident memory changed {grew['64']} MiB with a cap of 64 MiB, {grew['4096']} MiB with one of 4096 MiB")
print('GPU PINNED TRIM TEST ' + ('PASSED' if ok else 'FAILED'), flush=True)
sys.exit(0 if ok else 1)
