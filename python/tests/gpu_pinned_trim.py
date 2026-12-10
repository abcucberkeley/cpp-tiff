# Pinned host memory GPU reads keep (Linux, an NVIDIA GPU, CuPy; run by hand: python gpu_pinned_trim.py <dir>), with
# nvCOMP turned off, each case in a child process of its own:
# - kept: an uncompressed 32 MiB stack is read into GPU memory through a slot's pinned staging (about 40 MiB; no strip of
#   it is decoded on the host), then a small zstd stack is decoded on the host and ends alone. With CPPTIFF_GPU_KEEP_MB=64
#   the staging is above half of the cap, but a read decoded on the GPU grew it, so it stays: resident memory drops by
#   less than 16 MiB more than with CPPTIFF_GPU_KEEP_MB=4096.
# - trimmed: a 128 MiB zstd stack decoded on the host. With a cap of 64 MiB its parts stage 64 MiB (3/8 of the cap is
#   under 64 MiB), its staging is above half of the cap and it grew it, so the read lets it go as it ends; with a cap of 256 MiB
#   its parts stage at most 96 MiB (2 parts), its two buffers stay under 128 MiB, and it keeps them: resident memory grows
#   by at least 64 MiB more over the read with the cap of 256 MiB.
# - big unit: a zstd tile of 128 MiB (one unit, staging more than the parts may) decoded on the host. With a cap of 200
#   MiB, which its buffer (160 MiB) fits, the read keeps it (resident memory grows by at least 128 MiB over it), and a
#   read of the 128 MiB stack after it, whose units are small, lets it go (resident memory drops by at least 50 MiB,
#   net of the stack's own staging of under half the cap); with a cap of 64 MiB, which it does not fit, and of 0, the
#   read keeps none of it (resident memory grows by less than 32 MiB).
# - parts: the same read in the parts the library's rule gives (CPPTIFF_GPU_PROFILE's count), staging at most 3/8 of
#   the cap and at least 64 MiB (of at most the parts other reads take, 256 MiB here), with CPPTIFF_GPU_KEEP_MB=0, 0.5,
#   1G (warned about, the default used), unset (the default: 1024 MiB or an eighth of the memory the process may use,
#   as the library finds it) and 256.
# CPPTIFF_GPU_STRICT, CPPTIFF_GPU_TIMEOUT, CPPTIFF_GPU_PART_MAX_MB and CPPTIFF_GPU_KEEP_MB are cleared for the children.
import os
import resource
import struct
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
if mode == 'bigunit':
    u = cpptiff.read_tiff(p)
    out = cupy.empty(u.shape, dtype=u.dtype)
    cupy.cuda.Device().synchronize()
    r0 = rss()
    cpptiff.read_tiff(p, out=out); cupy.cuda.Device().synchronize()
    r1 = rss()
    right = np.array_equal(cupy.asnumpy(out), u)
    del out
    b = cpptiff.read_tiff(big)
    bout = cupy.empty(b.shape, dtype=b.dtype)
    cupy.cuda.Device().synchronize()
    r2a = rss()
    cpptiff.read_tiff(big, out=bout); cupy.cuda.Device().synchronize()
    print('RSS', r0, r1, int(right and np.array_equal(cupy.asnumpy(bout), b)), r2a, rss())
elif mode == 'kept':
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
p, small, big, unit = (os.path.join(d, n) for n in ('trim_none.tif', 'trim_small.tif', 'trim_big.tif', 'trim_unit.tif'))
cpptiff.write_tiff(p, ((np.arange(16 * 1024 * 1024, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(16, 1024, 1024), 'none')
cpptiff.write_tiff(small, np.zeros((64, 64), np.uint16), 'zstd')
cpptiff.write_tiff(big, ((np.arange(64 * 1024 * 1024, dtype=np.uint64) * 2654435761 >> 7) % 65536).astype(np.uint16).reshape(64, 1024, 1024), 'zstd')
cpptiff.write_tiff(unit, ((np.arange(8192 * 8192, dtype=np.uint64) * 2654435761 >> 9) % 65536).astype(np.uint16).reshape(8192, 8192), 'zstd', tile=8192)
failed = False
MB = 1 << 20


def first_tag(path, tag):
    """The first value of a SHORT or LONG tag of the first directory of a little-endian classic TIFF or BigTIFF."""
    with open(path, 'rb') as f:
        head = f.read(16)
        big_tiff = struct.unpack('<H', head[2:4])[0] == 43
        f.seek(struct.unpack('<Q', head[8:16])[0] if big_tiff else struct.unpack('<I', head[4:8])[0])
        n = struct.unpack('<Q' if big_tiff else '<H', f.read(8 if big_tiff else 2))[0]
        size = 20 if big_tiff else 12
        table = f.read(n * size)
    for i in range(n):
        e = table[i * size:(i + 1) * size]
        t, typ = struct.unpack('<HH', e[:4])
        if t == tag:
            v = e[12:20] if big_tiff else e[8:12]
            return int.from_bytes(v[:2] if typ == 3 else v[:4], 'little')
    return None


def memory_budget():
    """The memory the process may use, as the library's memoryBudget finds it: the machine's, its cgroups' limits (v2's
    memory.max, v1's memory.limit_in_bytes), its address-space limit, the least of them."""
    b = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')

    def number(fn):
        try:
            with open(fn) as f:
                w = f.read().split()
            return float(w[0]) if w and w[0] != 'max' else None
        except (OSError, ValueError):
            return None
    with open('/proc/self/cgroup') as f:
        lines = f.read().splitlines()
    for line in lines:
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        if parts[1] == '':
            base = '/sys/fs/cgroup'
        elif 'memory' in parts[1].split(','):
            base = '/sys/fs/cgroup/memory'
        else:
            continue
        path = parts[2]
        while True:
            folder = base + path
            v = number(folder + '/memory.max')
            if v is not None and v > 0:
                b = min(b, int(v))
            v = number(folder + '/memory.limit_in_bytes')
            if v is not None and 0 < v < 1e18:
                b = min(b, int(v))
            if path in ('', '/'):
                break
            k = path.rfind('/')
            path = '/' if k <= 0 else path[:k]
    soft = resource.getrlimit(resource.RLIMIT_AS)[0]
    if soft != resource.RLIM_INFINITY:
        b = min(b, soft)
    return b


def cap_for(text):
    """CPPTIFF_GPU_KEEP_MB's cap in bytes for its text, as keptPinnedCapFrom reads it."""
    default = min(1024 * MB, memory_budget() // 8)
    try:
        return default if text is None else int(max(0.0, float(text)) * MB)
    except ValueError:
        return default


def expected_parts(cap, part_max):
    """The parts the 128 MiB zstd stack decoded on the host goes in: units of RowsPerStrip rows, each staging its decoded
    bytes and 64, in parts staging at most min(part_max, max(3/8 of the cap, 64 MiB))."""
    rps = min(first_tag(big, 278) or 1024, 1024)
    units = []
    for _ in range(64):
        units += [min(rps, 1024 - r) * 1024 * 2 + 64 for r in range(0, 1024, rps)]
    most = min(part_max, max(cap // 8 * 3, 64 * MB))
    parts, st = 0, 0
    for i, sb in enumerate(units):
        if i == 0 or st + sb > most:
            parts, st = parts + 1, 0
        st += sb
    return parts


def child(mode, cap, profile=False):
    env = dict(os.environ, CPPTIFF_NVCOMP='0')
    for v in ('CPPTIFF_GPU_STRICT', 'CPPTIFF_GPU_TIMEOUT', 'CPPTIFF_GPU_PART_MAX_MB', 'CPPTIFF_GPU_KEEP_MB'):
        env.pop(v, None)
    if cap is not None:
        env['CPPTIFF_GPU_KEEP_MB'] = cap
    if profile:
        env['CPPTIFF_GPU_PROFILE'] = '1'
    r = subprocess.run([sys.executable, '-c', CHILD, mode, unit if mode == 'bigunit' else p, small, big], env=env,
                       capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith('RSS')]
    if r.returncode or not line:
        print(f'FAIL  {mode}, CPPTIFF_GPU_KEEP_MB={cap}: the child failed: {r.stderr[-300:]}')
        sys.exit(1)
    vals = [int(v) for v in line[0].split()[1:]]
    r0, r1, right = vals[:3]
    print(f'{mode}, CPPTIFF_GPU_KEEP_MB={cap}: resident memory {r0} MiB before the read, {r1} MiB after it, the data {"right" if right else "WRONG"}' +
          (f'; {vals[3]} MiB before the read of the stack after it, {vals[4]} MiB after that' if len(vals) > 3 else ''))
    if not right:
        sys.exit(1)
    if mode == 'bigunit':
        return (r1 - r0, vals[4] - vals[3]), r.stderr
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
(kept, dropped), _ = child('bigunit', '200')
report(kept >= 128 and dropped <= -50,
       "a read whose one 128 MiB tile stages more than its parts may keeps the staging it needs where the cap (200 MiB) holds it, "
       f"and a read of small strips after it lets it go: resident memory changed {kept} MiB over the first, {dropped} MiB over the second")
for cap in ('64', '0'):
    (kept, _), _ = child('bigunit', cap)
    report(kept < 32, f"a read of that tile keeps none of its staging where the cap ({cap} MiB) does not hold it: resident memory "
                      f"changed {kept} MiB over it")
# (the parts other reads take: 256 MiB, or an eighth of the GPU's free memory and at least 64 MiB, the less)
import cupy  # noqa: E402  (after the children above, which the parent's CUDA does not touch: they are new processes)
free_mem = cupy.cuda.runtime.memGetInfo()[0]
part_max = min(256 * MB, max(free_mem // 8, 64 * MB)) if free_mem else 256 * MB
print(f'memory budget {memory_budget() // MB} MiB, default cap {cap_for(None) // MB} MiB, parts of other reads at most {part_max // MB} MiB, '
      f'RowsPerStrip {first_tag(big, 278)}')
for cap in ('0', '0.5', '1G', None, '256'):
    want = expected_parts(cap_for(cap), part_max)
    _, err = child('trimmed', cap, profile=True)
    counts = [int(l.split(' in ')[1].split()[0]) for l in err.splitlines() if l.startswith('cpp-tiff GPU read: ') and ' in ' in l]
    warned = 'CPPTIFF_GPU_KEEP_MB="1G" is not a number' in err
    report(counts[-1:] == [want] and (warned == (cap == '1G')),
           f'CPPTIFF_GPU_KEEP_MB={cap}: the 128 MiB read decoded on the host in {counts[-1:]} parts (want {want})' +
           ('' if cap != '1G' else ', warned' if warned else ', NOT warned'))
print('GPU PINNED TRIM TEST ' + ('FAILED' if failed else 'PASSED'), flush=True)
sys.exit(1 if failed else 0)
