import atexit
import collections
import functools
import gc
import itertools
import math
import numpy as np
import operator
import os
import re
import sys
import _thread
import threading
import time
import types
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from .cpptiff import CutShortError
from .cpptiff import pybind11_read_tiff, pybind11_write_tiff, pybind11_get_image_shape, pybind11_default_threads
from .cpptiff import TiffInfos, pybind11_read_shape, pybind11_read_tiff_gpu, pybind11_gpu_available, pybind11_gpu_set_nvcomp
from .cpptiff import pybind11_write_tiff_gpu, pybind11_gpu_release_buffers, pybind11_gpu_nvcomp_version
from .cpptiff import pybind11_gpu_relax_capture_mode, pybind11_gpu_restore_capture_mode, pybind11_gpu_relaxed, pybind11_gpu_forked, pybind11_gpu_audited
from .cpptiff import pybind11_gpu_set_aside_on, pybind11_gpu_nothing_set_aside, pybind11_gpu_gave_back, pybind11_gpu_borrows
from .cpptiff import pybind11_gpu_others, pybind11_gpu_would_serve, pybind11_gpu_ends, pybind11_threads_why_not

# The one clock of everything here that measures or waits. Not time.monotonic(): on Windows that moves on in steps of 15.6 ms before Python 3.13, so that
# a call of a few ms took none by it; on Linux and macOS the two are the same clock
_now = time.perf_counter

# The item of a GPU call's outcome (see _gpu_bound) that says whether nvCOMP's start was short of GPU memory, or, of a read asked to
# say where it is short, the seconds until it said so
_LEND_START_ITEM = 3


def _threads(num_threads):
    # A call's number of threads: None (0 to the module) for the default,
    # OpenMP's (OMP_NUM_THREADS, or every CPU)
    if num_threads is None:
        return 0
    if isinstance(num_threads, bool) or int(num_threads) != num_threads or num_threads < 1:
        raise ValueError(f'num_threads must be a whole number of at least 1, not {num_threads!r}')
    return int(num_threads)


def _file_name(file_name):
    # A path as str or bytes (os.PathLike names, such as pathlib.Path, too), with a leading ~ or ~name expanded to
    # that home folder on Linux and macOS, as the MEX files and cpp-zarr expand it (os.path.expanduser): nothing else
    # in the path is expanded, and on Windows it is used as named
    try:
        file_name = os.fspath(file_name)
    except TypeError:
        raise TypeError(f'file_name must be a str, bytes or os.PathLike path, not {type(file_name).__name__}') from None
    return file_name if os.name == 'nt' else os.path.expanduser(file_name)


def _order(order):
    # 'C' (or None) for (z, y, x[, c]) arrays, 'F' for MATLAB's (y, x[, c], z)
    if order is None:
        return 'C'
    if order not in ('C', 'F'):
        raise ValueError(f"order must be 'C' or 'F', not {order!r}")
    return order


def _slice_number(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'a z_range value must be a whole number, not {value!r}')
    n = operator.index(value)
    if n < 0:
        raise ValueError(f'z_range values must be at least 0, not {n}')
    return n


def _z_range(z_range):
    # [] for every slice (None, or an empty sequence), [s] for slice s, or
    # [start, end) from any sequence of two whole numbers (a list, tuple, range or
    # NumPy array)
    if z_range is None:
        return []
    wrong = f'z_range must be a slice number or a sequence of two, [start, end), not {z_range!r}'
    if isinstance(z_range, (str, bytes)):
        raise TypeError(wrong)
    # range(1, 3) is slices 1 and 2: as a list, [1, 2], it would be slice 1 alone
    if isinstance(z_range, range):
        if z_range.step != 1 or not len(z_range):
            raise ValueError(f'z_range {z_range!r} must be a non-empty range with a step of 1')
        z_range = [z_range.start, z_range.stop]
    try:
        return [_slice_number(z_range)]
    except TypeError:
        if isinstance(z_range, (bool, np.bool_)):
            raise
    try:
        values = list(z_range)
    except TypeError:
        raise TypeError(wrong) from None
    if not values:
        return []  # (as before: every slice)
    if len(values) > 2:
        raise ValueError(f'z_range must be a slice number or a sequence of two, [start, end), not {len(values)} values')
    try:
        values = [_slice_number(v) for v in values]
    except TypeError:
        raise TypeError(f'z_range values must be whole numbers, not {z_range!r}') from None
    if len(values) == 2 and values[0] >= values[1]:
        raise ValueError(f'z_range [{values[0]}, {values[1]}] is empty: its start must be less than its end')
    return values


_COMPRESSIONS = {'lzw': 'lzw', 'zstd': 'zstd', 'none': 'none', '': 'none'}


def _compression(compression):
    # A compression name in any case, or None for 'none'. Other names were
    # written as LZW, and 'ZSTD' and 'NONE' too.
    if compression is None:
        return 'none'
    name = _COMPRESSIONS.get(compression.lower()) if isinstance(compression, str) else None
    if name is None:
        raise ValueError(f"compression must be 'lzw', 'zstd' or 'none', not {compression!r}")
    return name


def read_tiff(file_name, z_range=None, num_threads=None, out=None, order='C', gpu=False, stream=None):
    """Read a TIFF file into a NumPy array, one slice per page.

    order='C' (the default) returns (z, y, x), or (z, y, x, c) for RGB and RGBA
    files, C-contiguous. order='F' returns the array MATLAB's parallelReadTiff
    returns: (y, x, z), or (y, x, c, z), F-contiguous, filled in that layout as
    the file is decoded (no copy). Either way a single slice comes back without
    its z axis: (y, x[, c]).

    z_range: one slice, or [start, end) as a list, tuple, range or NumPy array;
    0-based, end excluded. By default every slice: a file cut short or damaged
    so that not every slice can be found then raises CutShortError (a
    RuntimeError), whose slices is the number that can be read, with
    z_range=(0, slices).
    num_threads: the threads this call uses (by default OMP_NUM_THREADS, or
    every CPU). The GIL is released while reading, so reads from several Python
    threads run at once: give each a share of the CPUs.
    out: a NumPy array to read into instead of a new one, of the shape read_tiff
    returns (or with a z axis of 1 for a single slice) and the file's data type,
    writeable and C-contiguous (F-contiguous for order='F'). It is returned.

    GPU memory (Linux, an NVIDIA GPU and its driver; see gpu_available()):
    out can also be a CuPy array, a PyTorch tensor on a CUDA device, or anything
    with __cuda_array_interface__, in this machine's byte order (a big-endian
    CuPy view raises ValueError). gpu=True returns a new CuPy array.
    The file's stored bytes are copied to the GPU and decompressed there: zstd
    and deflate with nvCOMP (pip install "cpp-tiff[gpu]"), LZW with cpp-tiff's
    own decoder. Other codecs, zstd and deflate without nvCOMP, and LZW with
    CPPTIFF_GPU_LZW=0 are decompressed on the CPU.
    stream: the PyTorch or CuPy stream, or CUDA stream handle, whose queued work
    the read waits for; the read is done when this returns. By default it is the
    current stream of out's library on out's device (CuPy's on the current device
    for gpu=True, whose array is made on stream). For other GPU memory it is the
    stream that __cuda_array_interface__ names ('stream': 1 the legacy default
    stream, 2 the per-thread default stream, or a handle), else the legacy default
    stream; a value that is not None or a positive integer raises GpuError.

    GPU memory the read needs beside out: the library's own buffers, kept for the
    next call (gpu_release_buffers() frees them). With CPPTIFF_GPU_LEND not set, a
    read that the GPU has too little free memory for can borrow memory that PyTorch
    (out a tensor) or CuPy (a CuPy array) holds idle, where the library expects that
    to be faster and nothing else in the program can ask for it meanwhile; it gives
    that back as it ends. Such a read keeps no GPU buffers, whether it borrowed or
    not. With 1 every read may borrow (README.md says when not to set it), with 0
    none.

    When the GPU could not do the read, it raises cpptiff.GpuError; reading the
    file on the CPU may well work. If the error's work_may_still_run is True
    (after CPPTIFF_GPU_TIMEOUT, by default 30 seconds plus 1 per 50 MB, or a CUDA
    error while waiting), the GPU may still write into out:
    - Do not reuse out. cpp-tiff keeps a reference to it until a later GPU call
      on that GPU finds the work ended (for the life of the process, if out is
      known only by its __cuda_array_interface__). It does so too when a
      KeyboardInterrupt or SystemExit comes during the read, and then for the life
      of the process if it cannot tell how the read ended.
    - GPU reads and writes on that GPU that begin before the work has ended fail
      at once. Those on other GPUs go on.
    - Read that file on the CPU, not on another GPU: nvCOMP can hang on damaged
      data.
    CPPTIFF_GPU_TIMEOUT does not count work queued on stream before the read, CUDA's
    setup at the process's first GPU call, nor freeing buffers the read outgrew.

    GPU reads can run beside CUDA graph captures (torch.cuda.graph, CuPy's
    begin_capture). A read raises GpuError, and queues nothing, if its stream is
    being captured, or is the legacy default stream while a blocking stream (a
    CuPy Stream()) is: give it a non-blocking stream that is not being captured.

    Details: README.md and docs/gpu-memory.md on cpp-tiff's GitHub page.
    """
    file_name = _file_name(file_name)
    order = _order(order)
    z_range = _z_range(z_range)
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f'{os.fsdecode(file_name)} does not exist!')
    if gpu or (out is not None and _is_gpu_memory(out)):
        return _read_gpu([(file_name, z_range, out)], order, num_threads, stream)[0]
    if out is not None:
        return pybind11_read_tiff(file_name, z_range, _threads(num_threads), out, order)
    im = pybind11_read_tiff(file_name, z_range, _threads(num_threads), None, order)
    if order == 'F':
        # (y, x[, c], z)
        return np.squeeze(im, axis=-1) if im.shape[-1] == 1 else im
    if im.ndim == 4:
        im = np.transpose(im, (2, 1, 0, 3))  # (x,y,z,c) -> (z,y,x,c) for RGB
    else:
        im = np.transpose(im, (2, 1, 0))     # (x,y,z) -> (z,y,x)
    if im.shape[0] == 1:
        im = np.squeeze(im, axis=0)
    return im


def write_tiff(file_name, data, compression='lzw', tile=0, rgb=None, num_threads=None, order='C', stream=None):
    """Write data as a new TIFF file, one page per slice.

    data: integers of 8, 16, 32 or 64 bits, or floats of 16, 32 or 64 bits (masks
    as mask.astype('uint8')). A file of that name is replaced, and folders that
    are missing are made.

    order='C' (the default): grayscale data is (z, y, x) or (y, x); RGB and RGBA
    data has its 3 or 4 color samples last, (z, y, x, c), or (y, x, c) for one
    image. order='F': the layout MATLAB's parallelWriteTiff takes, (y, x, z) or
    (y, x), and (y, x, c, z) or (y, x, c) for color; F-contiguous data is written
    as it is, without a copy. The same values give the same file either way.
    rgb=None treats 4D data as color and anything else as grayscale, so a single
    color image needs rgb=True.

    compression: 'lzw' (the default), 'zstd' or 'none', in any case (None is
    'none'). Data in the other byte order is converted first: NumPy data, and
    of GPU memory CuPy arrays (swapped on the GPU); other GPU memory must be in
    this machine's byte order (ValueError).
    num_threads: the threads this call uses, as for read_tiff (the GIL is
    released while writing).

    Every slice's directory goes at the start of the file, before the image
    data, and a write cut short holds only whole slices: those finished by
    then, of which the last few can be missing.
    On macOS the file has the classic layout instead, each slice's directory
    after its data: there, linking each finished slice made the write wait for
    the disk at its end.

    data in GPU memory (Linux: a CuPy array, a PyTorch tensor on a CUDA device, or
    anything with __cuda_array_interface__) is written from the GPU:
    - 'zstd' is compressed there with nvCOMP (pip install "cpp-tiff[gpu]"). The
      file reads the same as the CPU writer's, but its bytes differ. Without
      nvCOMP, or with too little GPU memory for it, the CPU compresses instead;
      with CPPTIFF_GPU_STRICT=1 the write then raises GpuError, normally with the
      file untouched.
    - 'lzw' and 'none' give the CPU writer's file, byte for byte. These, and tiled
      files, are compressed on the CPU.
    stream: as for read_tiff; by default the current stream of the data's library
    on the data's device, where the work that made the data most likely went. The
    write starts after the work queued there and is done when this returns.
    GPU memory it needs beside data: the library's own buffers, kept for the next
    call. Writes borrow from PyTorch or CuPy only with CPPTIFF_GPU_LEND=1.

    When the GPU could not do the write, it raises cpptiff.GpuError. If the error's
    work_may_still_run is True, the GPU may still read data: keep it alive and
    unchanged. cpp-tiff keeps a reference to it, and later calls on that GPU fail
    at once until the work has ended, as for read_tiff. A write that failed can
    leave a file with only the slices finished before: write it again.

    Data that is not contiguous in the order asked for, or not in this machine's
    byte order, is copied first, on its library's current stream. Beside CUDA graph
    captures: a write raises GpuError, and queues nothing, while the current stream
    of the data's library is being captured, whatever stream it is given, and, if
    the data has to be copied first, while the stream given is being captured (or
    is the legacy default stream while a blocking stream is being captured).
    """
    file_name = _file_name(file_name)
    order = _order(order)
    compression = _compression(compression)
    if _cuda_array(data, 'data') is not None:
        _write_gpu(file_name, data, compression, tile, rgb, num_threads, order, stream)
        return
    data = np.asarray(data)
    ndims = data.ndim
    if rgb is None:
        rgb = ndims == 4
    if order == 'F':
        if rgb:
            if ndims not in (3, 4):
                raise ValueError("RGB data must be (y, x, c) or (y, x, c, z) with order='F'!")
            if data.shape[2] not in (3, 4):
                raise ValueError(f"RGB data must have 3 (RGB) or 4 (RGBA) samples on its third axis with order='F', not {data.shape[2]}!")
        elif ndims not in (2, 3):
            raise ValueError("data must be (y, x, z) or (y, x), or 4D (y, x, c, z) color data, with order='F'!")
    elif rgb:
        if ndims not in (3, 4):
            raise ValueError('RGB data must be (y, x, c) or (z, y, x, c)!')
        if data.shape[-1] not in (3, 4):
            raise ValueError(f'RGB data must have 3 (RGB) or 4 (RGBA) samples on its last axis, not {data.shape[-1]}!')
    elif ndims not in (2, 3):
        raise ValueError('data must be 3D or 2D, or 4D (z, y, x, c) color data!')
    # An empty array was written as one slice read from past its end
    if data.size == 0:
        raise ValueError(f'cannot write an empty array of shape {data.shape}: a TIFF image has at least one pixel')
    if data.dtype.kind not in 'uif' or data.dtype.itemsize not in (1, 2, 4, 8) or data.dtype.kind + str(data.dtype.itemsize) == 'f1':
        raise TypeError(f'data type {data.dtype} cannot be written: use integers of 8, 16, 32 or 64 bits, '
                        'or floats of 16, 32 or 64 bits')
    # The file's bytes are the data's: big-endian data was written with every
    # value wrong
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder('='))
    if order == 'F':
        # The writer transposes MATLAB's column-major data as it compresses it,
        # as the mex does: no copy for F-contiguous data
        if rgb and ndims == 3:
            data = data[:, :, :, np.newaxis]
        data = np.asfortranarray(data)
        if rgb:
            view = np.transpose(data, (1, 0, 3, 2))  # (y,x,c,z) -> (x,y,z,c), the module's view
        elif ndims == 3:
            view = np.transpose(data, (1, 0, 2))     # (y,x,z) -> (x,y,z)
        else:
            view = data.T                            # (y,x) -> (x,y)
        pybind11_write_tiff(file_name, view, True, compression, tile, _threads(num_threads))
        return
    transpose = False
    if data.flags['F_CONTIGUOUS'] or not data.flags['C_CONTIGUOUS']:
        data = np.ascontiguousarray(data)
    if rgb:
        if ndims == 3:
            data = data[np.newaxis]
        data = np.transpose(data, (2, 1, 0, 3))
    elif ndims == 3:
        data = np.transpose(data, (2, 1, 0))
    else:
        data = np.transpose(data, (1, 0))
    pybind11_write_tiff(file_name, data, transpose, compression, tile, _threads(num_threads))
    return


# The threads that run batches of reads, one pool per number of threads each read
# uses: a thread keeps its OpenMP team at one size (OpenMP runtimes end and
# recreate threads when a thread's team changes size, which made small reads
# several times slower). By process too: a forked child has its parent's pools but
# none of their threads, and makes its own. No lock: an interrupt at the end of a
# "with lock" can leave it held for good on Python 3.9 and 3.14, and every later
# batch would wait for it (ThreadPoolExecutor's own locks have that hole still)
_pools = {}
# Those threads, by process and ident, and a mark for each batch under way: beside the threads a short GPU read may borrow
# (_idle_alone), but not while a batch runs, whose requests run code of the program's there (a path's __fspath__, an array's
# last reference). An interrupted batch goes on with its requests, and its mark stays: nothing is borrowed any more
_pool_threads = set()
_batches_open = []


def _pool(threads_per_read):
    k = (os.getpid(), threads_per_read)
    pool = _pools.get(k)
    if pool is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        # (of two made at once the first stays; the other has no thread yet)
        pool = _pools.setdefault(k, ThreadPoolExecutor(max_workers=max(cpus, 1),
                                                       thread_name_prefix=f'cpptiff{threads_per_read}',
                                                       initializer=lambda: _pool_threads.add((os.getpid(), threading.get_ident()))))
    return pool


# Bytes of file a read's thread works on: files up to this size are read with one
# thread each, larger ones with a thread per this many. (A file's size is known
# without opening it, unlike its dimensions.)
_BYTES_PER_THREAD = 16 << 20


def read_tiff_batch(requests, num_threads=None, order='C', gpu=False, stream=None):
    """
    Read many files, or slice ranges of them, at once, and return the arrays in the
    order of the requests. Much faster than one read_tiff after another when each
    file is small or the storage is slow.

    requests: a list of file names, or of (file_name, z_range) or
    (file_name, z_range, out) tuples; z_range and out may be None (see read_tiff).
    num_threads: the threads the whole batch uses (by default OMP_NUM_THREADS, or
    every CPU). Each read gets one thread per 16 MB of file, at least one, and as
    many reads as the threads allow run at once.
    order: as for read_tiff.

    gpu=True, or GPU memory as outs: the batch goes to the GPU together, which
    decompresses all of its strips at once. The outs must all be on one GPU.
    stream: by default the first out's (see read_tiff). The batch waits on the GPU
    for the work queued on the other outs' streams (outs known only by their
    __cuda_array_interface__ need CuPy or PyTorch for this, and CuPy if one names
    the per-thread default stream). GpuError is raised, as in read_tiff, if one of
    these streams is being captured into a CUDA graph.
    When an error's work_may_still_run is True, keep all the outs alive and do not
    reuse them.
    """
    order = _order(order)
    reqs = []
    for r in requests:
        if isinstance(r, (str, bytes, os.PathLike)):
            r = (r,)
        r = tuple(r)
        if not 1 <= len(r) <= 3:
            raise Exception('Each request is a file name, (file_name, z_range) or (file_name, z_range, out)')
        reqs.append(r + (None,) * (3 - len(r)))
    if not reqs:
        return []
    if gpu or any(r[2] is not None and _cuda_array(r[2]) is not None for r in reqs):
        return _read_gpu([(_file_name(r[0]), _z_range(r[1]), r[2]) for r in reqs], order, num_threads, stream)
    total = _threads(num_threads) or pybind11_default_threads()
    names = [_file_name(r[0]) for r in reqs]
    sizes = sorted(os.path.getsize(f) if os.path.isfile(f) else 0 for f in names)
    per_read = min(total, max(1, round(sizes[len(sizes) // 2] / _BYTES_PER_THREAD)))
    at_once = max(1, min(len(reqs), round(total / per_read)))
    # (the threads split as evenly as they go: some reads may get one more)
    threads = [total // at_once + (i < total % at_once) for i in range(at_once)]
    results = [None] * len(reqs)
    following = itertools.count()
    lock = threading.Lock()
    failed = []

    def reader(each):
        # (each task takes the next request until none are left, or a read has failed)
        while not failed:
            with lock:
                i = next(following)
            if i >= len(reqs):
                return
            file_name, z_range, out = reqs[i]
            try:
                results[i] = read_tiff(file_name, z_range, num_threads=each, out=out, order=order)
            except BaseException:
                failed.append(True)
                raise

    _batches_open.append(True)
    futures = [_pool(each).submit(reader, each) for each in threads]
    # (a failed read's error is raised once the reads under way have ended)
    wait(futures)
    _batches_open.pop()
    try:
        for f in futures:
            f.result()
        return results[:]
    finally:
        # (let go of here: a thread of the pool can hold its task, and with it these lists, for a moment longer)
        reqs.clear()
        results.clear()


def get_image_shape(file_name, order='C'):
    """The shape read_tiff returns for the whole file, without reading it:
    (z, y, x), or (z, y, x, c) for RGB and RGBA files, and with order='F'
    MATLAB's (y, x, z) or (y, x, c, z). z is 1 for a single image, whose z axis
    read_tiff leaves out. A file cut short or damaged so that not every slice
    can be found raises CutShortError, as read_tiff does."""
    shape = pybind11_get_image_shape(_file_name(file_name))
    if _order(order) == 'F':
        shape = shape[1:3] + shape[3:] + shape[:1]  # (z,y,x[,c]) -> (y,x[,c],z)
    return shape


# ---- GPU reads (adapted from cpp-zarr's Python package)

_TORCH_TYPES = {'uint8': '|u1', 'int8': '|i1', 'uint16': '<u2', 'int16': '<i2', 'uint32': '<u4', 'int32': '<i4',
                'uint64': '<u8', 'int64': '<i8', 'float16': '<f2', 'float32': '<f4', 'float64': '<f8'}


def _contiguous(shape, strides):
    # (C-contiguous, F-contiguous) for element strides
    def ok(axes):
        expect = 1
        for d in axes:
            if shape[d] != 1 and strides[d] != expect:
                return False
            expect *= shape[d]
        return True
    n = len(shape)
    return ok(range(n - 1, -1, -1)), ok(range(n))


def _cuda_array(a, role='out'):
    # (device pointer, NumPy type string, shape, C-contiguous, F-contiguous) of GPU memory a (a PyTorch tensor
    # on a CUDA device, or anything with __cuda_array_interface__, such as a CuPy array), or None when a is not
    # GPU memory. role: 'out' (memory to read into, which must be writeable) or 'data' (data to write).
    if type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_cuda', False):
        name = str(a.dtype).replace('torch.', '')
        if name not in _TORCH_TYPES:
            raise TypeError(f'{role} has the data type {a.dtype}, which cpp-tiff does not ' + ('read' if role == 'out' else 'write'))
        shape = tuple(int(v) for v in a.shape)
        c, f = _contiguous(shape, tuple(a.stride()))
        return int(a.data_ptr()), _TORCH_TYPES[name], shape, c, f
    cai = getattr(a, '__cuda_array_interface__', None)
    if cai is None:
        return None
    shape = tuple(int(v) for v in cai['shape'])
    dt = np.dtype(cai['typestr'])
    strides = cai.get('strides')
    if strides is None:
        c, f = True, len([v for v in shape if v != 1]) <= 1
    else:
        if any(st % dt.itemsize for st in strides):
            raise ValueError(f'{role} must be C- or F-contiguous')
        c, f = _contiguous(shape, tuple(st // dt.itemsize for st in strides))
    if role == 'out' and (cai.get('readonly', False) or (len(cai['data']) > 1 and cai['data'][1])):
        raise ValueError('out must be writeable')
    return int(cai['data'][0]), dt.str if dt.itemsize > 1 else '|' + dt.str[1:], shape, c, f


def _is_negated(a):
    # Whether a is a PyTorch tensor whose values are its memory's with the other sign, such as z.conj().imag of a complex z: PyTorch
    # makes that a view with a mark, and negates as it reads
    return type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_neg', bool)()


def _is_gpu_memory(a):
    # Whether a is GPU memory as _cuda_array takes it (a PyTorch CUDA tensor, or anything with __cuda_array_interface__),
    # without its work: its refusals (a data type cpp-tiff does not read, strides) are raised where it is called
    if type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_cuda', False):
        return True
    return getattr(a, '__cuda_array_interface__', None) is not None


def _stream_handle(stream):
    # A CUDA stream's handle: of a PyTorch stream (cuda_stream), a CuPy stream (ptr), or an int
    if stream is None:
        return 0
    for attr in ('cuda_stream', 'ptr'):
        if hasattr(stream, attr):
            return int(getattr(stream, attr))
    if isinstance(stream, int) and stream >= 0:
        return stream
    raise TypeError(f'stream must be a PyTorch or CuPy stream, or a CUDA stream handle, not {stream!r}')


def _cai_stream(a, what='out'):
    # The stream __cuda_array_interface__ (version 3 and later) names for GPU memory a, whose work a consumer must order
    # its own after: a handle (any integer, NumPy's too), 1 the legacy default stream, 2 the per-thread default stream
    # (which the driver API takes as they are); None when it names none. 0, which version 3 forbids (it would not say
    # which default stream), negative numbers and anything else (a bool among them) are refused with GpuError (nothing
    # queued). what: 'out' or 'the data'
    cai = getattr(a, '__cuda_array_interface__', None)
    if not cai or cai.get('version', 0) < 3:
        return None
    st = cai.get('stream')
    if st is None:
        return None
    try:
        h = None if isinstance(st, (bool, np.bool_)) else operator.index(st)
    except TypeError:
        h = None
    if h is None or h <= 0:
        whose = "out's" if what == 'out' else "the data's"
        raise GpuError(f"{_GPU_ERROR_PREFIX}{whose} __cuda_array_interface__ names the stream {st!r}, which is not None, 1 (the "
                       "legacy default stream), 2 (the per-thread default stream) or a stream's handle (0 and negative numbers "
                       "are not allowed): nothing was queued; pass stream=")
    return h


def _stream_of(a, what='out'):
    # The stream the work on GPU memory a goes after, by default: a stream object of its library (PyTorch's current
    # stream on the tensor's device, CuPy's on the array's device), or a handle (what its __cuda_array_interface__
    # names), or None (the legacy default stream)
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        return torch.cuda.current_stream(a.device)
    if module == 'cupy':
        import cupy
        return _on_cupy(cupy, a.device.id, cupy.cuda.get_current_stream)
    return _cai_stream(a, what)


def _library_key(a):
    # (library, device) of a PyTorch tensor or CuPy array, whose current stream is one per pair; None for other memory
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        return module, a.device.index if a.device.index is not None else torch.cuda.current_device()
    if module == 'cupy':
        return module, a.device.id
    return None


_gpu_cuda = []


def _gpu_driver():
    # The NVIDIA driver's library (libcuda.so.1), for the wrapper's own lookups of memory known only by its
    # __cuda_array_interface__, loaded once a process; None when it cannot be (no driver, or a system that names it
    # otherwise), and then not tried again: each ctypes.CDLL that fails leaves a class it made in a reference cycle,
    # garbage for the collector at every such call (cpp-zarr's 686111f)
    if not _gpu_cuda:
        import ctypes
        try:
            lib = ctypes.CDLL('libcuda.so.1')
        except OSError:
            lib = None
        _gpu_cuda.append(lib)
    return _gpu_cuda[0]


def _device_of(a):
    # The CUDA device of GPU memory a: a PyTorch tensor's or a CuPy array's, else the device its pointer is on (asked of
    # CuPy where it is loaded, else of the driver: cuPointerGetAttribute; GpuError when neither can say)
    key = _library_key(a)
    if key is not None:
        return key[1]
    ptr, lib = int(a.__cuda_array_interface__['data'][0]), _gpu_driver()
    # (see _stream_cupy)
    cupy = _module('cupy') if sys.modules.get('cupy') is not None or lib is None else None
    if cupy is not None:
        return cupy.cuda.runtime.pointerGetAttributes(ptr).device
    import ctypes
    if lib is None:
        raise GpuError(f"{_GPU_ERROR_PREFIX}the GPU of memory known only by its __cuda_array_interface__ could not be found (the "
                       "NVIDIA driver's library, libcuda.so.1, could not be loaded)")
    ordinal = ctypes.c_int(-1)
    # (CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, 9)
    if lib.cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_uint64(ptr)) != 0:
        raise GpuError(f"{_GPU_ERROR_PREFIX}the GPU of memory known only by its __cuda_array_interface__ could not be found")
    return ordinal.value


def _context_of(ptr):
    # The CUDA context that the GPU memory at ptr is in (its address), or 0 where the driver cannot say
    ctypes = _loaded('ctypes')
    driver, context = _gpu_driver(), ctypes.c_void_p()
    # (CU_POINTER_ATTRIBUTE_CONTEXT, 1)
    if driver is None or driver.cuPointerGetAttribute(ctypes.byref(context), 1, ctypes.c_uint64(ptr)):
        return 0
    return context.value or 0


def _stream_context(h):
    # The CUDA context of stream h (a handle), or 0 for the default streams (up to 2), which are those of whichever context is current, and
    # where the driver cannot say
    import ctypes
    driver, context = _gpu_driver(), ctypes.c_void_p()
    if h < 3 or driver is None or driver.cuStreamGetCtx(ctypes.c_void_p(h), ctypes.byref(context)):
        return 0
    return context.value or 0


def _primary_context(device):
    # The primary CUDA context of device (its address), or 0 where it has none: none is made for the question
    ctypes = _loaded('ctypes')
    driver, context, active, held = _gpu_driver(), ctypes.c_void_p(), ctypes.c_int(), []
    if driver.cuDevicePrimaryCtxGetState(device, ctypes.byref(ctypes.c_uint()), ctypes.byref(active)) or not active.value:
        return 0
    # (only cuDevicePrimaryCtxRetain names it: kept for that, and let go. Twice: see _cupy_on)
    try:
        try:
            held.extend(map(driver.cuDevicePrimaryCtxRetain, (ctypes.byref(context),), (device,)))
            if held[-1]:
                held.pop()
        finally:
            _primary_free(device, held)
    finally:
        _primary_free(device, held)
    return context.value or 0


# The primary context of each device, as last asked for
_gpu_primary = {}


def _other_context(device, ptr):
    # The CUDA context of the GPU memory at ptr on device where that, or the one current on this thread for the same device, is not the
    # device's primary one, but one that the program made (cuCtxCreate); else 0, or where the driver cannot say
    of, (current, on) = _context_of(ptr), _driver_context()
    if not of and on == device:
        # (none named, as for PyTorch's expandable segments, which are mapped for the device: PyTorch works on them in the primary one)
        of = _gpu_primary.get(device)
        if of is None or of != current:
            of = _gpu_primary[device] = _primary_context(device)
    if not of or of == _gpu_primary.get(device) and (of == current or on != device):
        return 0
    _gpu_primary[device] = primary = _primary_context(device)
    return 0 if of == primary and (of == current or on != device) else of


def _host_copy(a, ptr, context, handle):
    # NumPy's view of a copy in host memory of all that CuPy or PyTorch data a spans (its first element at ptr, in context), for a write
    # that has to copy its data beside a context of the program's own (_other_context). Neither library can do it on the GPU there: both
    # keep their kernels and their idle memory by device, whichever context those are in, and a copy in another context than the data's
    # doesn't wait for the work on the data's default stream, so that the file got the old values. The host waits for the streams that
    # the copy would have followed: that default one, the library's current one and the write's (handle); none may be being captured. And
    # for the default streams of the thread's context, of the primary one and of that of each stream named, on which the program may have
    # filled the data: where a capture forbids the use of one, whether such work is pending cannot be told, and the write is refused. (Each
    # by itself: a wait for a stream doesn't cover the default one. All through the driver, and the program's context current again
    # afterwards)
    import ctypes
    (module, device), driver, (current, on) = _library_key(a), _gpu_driver(), _driver_context()
    refused = _check_library_stream(module, a.device, 'write', context)
    if refused is not None:
        raise refused
    _check_copy_stream(a, handle)
    streams = {_stream_handle(_stream_of(a)) or 1, handle or 1}
    # (context: its device, None where it was not asked for)
    contexts = dict.fromkeys(filter(None, map(_stream_context, streams)))
    contexts.update((c, d) for c, d in ((context, device), (current, on), (_gpu_primary.get(device), device)) if c)
    for c, d in contexts.items():
        _check_named_stream(0, d, 'default', c)
    dt = np.dtype(a.dtype) if module == 'cupy' else np.dtype(_cuda_array(a)[1])
    shape, strides = tuple(a.shape), tuple(a.strides) if module == 'cupy' else tuple(n * dt.itemsize for n in a.stride())
    ends = [n * (m - 1) for n, m in zip(strides, shape)]
    first = sum(n for n in ends if n < 0)
    host = np.empty(sum(n for n in ends if n > 0) - first + dt.itemsize, np.uint8)

    def ok(status):
        if status:
            raise GpuError(f"{_GPU_ERROR_PREFIX}the data, which this write has to copy first, could not be copied to host memory (CUDA "
                           f"error {status}), as it is beside a CUDA context of the program's own")
    # (twice: see _cupy_on)
    try:
        try:
            for c in contexts:
                ok(driver.cuCtxSetCurrent(ctypes.c_void_p(c)))
                for h in streams | {1}:
                    ok(driver.cuStreamSynchronize(ctypes.c_void_p(h)))
            ok(driver.cuCtxSetCurrent(ctypes.c_void_p(context)))
            ok(driver.cuMemcpyDtoH_v2(ctypes.c_void_p(host.ctypes.data), ctypes.c_uint64(ptr + first), ctypes.c_size_t(host.nbytes)))
        finally:
            driver.cuCtxSetCurrent(ctypes.c_void_p(current))
    finally:
        driver.cuCtxSetCurrent(ctypes.c_void_p(current))
    view = np.ndarray(shape, dt, host, -first, strides)
    return np.negative(view) if _is_negated(a) else view


def _same_stream(h1, h2):
    # (0 and 1 are both the legacy default stream)
    return (h1 or 1) == (h2 or 1)


def _module(name):
    # The module name (cupy or torch), or None when it cannot be imported, whatever the reason: a broken one that is installed is no
    # reason for a call that can do without it to fail
    try:
        return __import__(name)
    except Exception:
        return None


def _stream_cupy(*handles):
    # CuPy, to ask about streams of these handles or wait for them, or None: then PyTorch does. Where CuPy isn't loaded, only when
    # PyTorch isn't either, or has no stream for one of them (2, see _torch_stream): a program that uses PyTorch alone doesn't load CuPy
    # (imported again where it is loaded: that waits for another thread's import of it, which sys.modules alone would give half done)
    loaded = sys.modules.get('cupy') is not None
    return _module('cupy') if loaded or 2 in handles or sys.modules.get('torch') is None else None


_NO_WAIT_LIBRARY = ("waiting for outs on different streams needs CuPy or PyTorch: install one, or pass stream= (with the "
                    "outs' work ordered before it)")


def _check_named_stream(h, device, what='read', inside=0):
    # For a stream only a handle names: GpuError (nothing queued) when it is being captured, or is the legacy default
    # stream beside a capture that forbids it, as _check_current_stream says for CuPy's and PyTorch's streams (asking
    # leaves the capture as it was). what: 'read' (a stream an out's __cuda_array_interface__ names, that a read given no
    # stream waits for or on), 'given' (the stream given to a read, on which gpu=True would make its CuPy arrays) or
    # 'write' (the stream given to a write, which would wait on the GPU for the wrapper's copy of the data), 'read on given'
    # and 'write on given' (the stream given to a read or a write, checked before GPU memory is lent to the call: see
    # _lent_call; the library's own words, and the legacy default stream left to the library). Asked of CuPy's runtime,
    # else (without CuPy, or a CuPy without streamIsCapturing) of PyTorch; for the stream given to a call, only of those the
    # process has loaded (nothing imported for it: with neither, the library checks the stream). inside: see _on_cupy. 'default': the
    # default stream of context inside, which a write waits for (_host_copy)
    given = what in ('read on given', 'write on given')
    if given:
        cupy, torch = sys.modules.get('cupy'), sys.modules.get('torch')
        if cupy is None and torch is None:
            return
    else:
        cupy = _stream_cupy(h)
    query = getattr(cupy.cuda.runtime, 'streamIsCapturing', None) if cupy is not None else None
    if not given:
        torch = _module('torch') if query is None else None
    try:
        if query is not None:
            # (cudaStreamCaptureStatus: 0 none, 1 active, 2 invalidated)
            status = _on_cupy(cupy, device, lambda: query(h), inside)
            capturing = 'invalidated' if status == 2 else bool(status)
        elif torch is not None and not (h == 2 and what in ('write', 'given', 'read on given', 'write on given')):
            # (False with a PyTorch that cannot say, as for a CuPy without is_capturing. The per-thread default stream (2),
            # which PyTorch has no stream for, given to a write or to gpu=True's read with a CuPy that cannot say: not
            # asked, as with CuPy alone; a read's waits need PyTorch's stream for it and refuse it, _torch_stream)
            ask = getattr(torch.cuda, 'is_current_stream_capturing', None)

            capturing = _on_torch(torch, device, lambda: _on_torch_stream(
                torch, _torch_stream(h, device), lambda: ask() if ask is not None else False), inside)
        elif cupy is not None or torch is not None:
            capturing = False
        else:
            raise GpuError(f"{_GPU_ERROR_PREFIX}{_NO_WAIT_LIBRARY}: nothing was queued")
    except GpuError:
        raise
    except Exception as e:
        if 'legacy stream' in str(e) or 'Implicit' in str(e) or 'IMPLICIT' in str(e):
            capturing = 'legacy'
        elif 'invalidated the capture' in str(e) or 'Invalidated' in str(e) or 'INVALIDATED' in str(e):
            capturing = 'invalidated'
        else:
            raise
    if capturing and given:
        # (the library's own words, capturingStreamText in src/gpu/gpucommon.cpp)
        if capturing == 'legacy':
            return
        w = what.split()[0]
        raise GpuError(f"{_GPU_ERROR_PREFIX}the stream given to this {w} is being captured into a CUDA graph (cuStreamBeginCapture, "
                       "torch.cuda.graph, CuPy's begin_capture)" + (", a capture that an earlier error has invalidated"
                                                                    if capturing == 'invalidated' else '') +
                       f": a GPU {w} runs at once and cannot be captured. Nothing was queued, and the capture is as it was: give "
                       f"the {w} a stream that is not being captured, or call it once the capture has ended")
    if capturing:
        how = ("is the legacy default stream, which CUDA lets nobody use while a stream that is not non-blocking is being "
               "captured into a CUDA graph in the same context" if capturing == 'legacy' else
               "is being captured into a CUDA graph (cuStreamBeginCapture, torch.cuda.graph, CuPy's begin_capture" +
               (", a capture that an earlier error has invalidated)" if capturing == 'invalidated' else ")"))
        if what == 'given':
            raise GpuError(f"{_GPU_ERROR_PREFIX}the stream given to this read (stream=), on which gpu=True would make its CuPy "
                           f"array, {how}. Nothing was allocated or queued, and the capture is as it was: pass stream= a "
                           "non-blocking stream that is not being captured, or read once the capture has ended")
        if what == 'default':
            raise GpuError(f"{_GPU_ERROR_PREFIX}the default stream of a CUDA context whose work this write waits for before it copies the "
                           f"data (the data's, the current one, the GPU's primary one or a stream's), {how}. Nothing was queued or written, and the "
                           "capture is as it was: write once the capture has ended")
        if what == 'write':
            raise GpuError(f"{_GPU_ERROR_PREFIX}the stream given to this write (stream=), which would wait on the GPU for the "
                           f"copy the wrapper makes of the data first, {how}. Nothing was queued or written, and the capture is "
                           "as it was: pass stream= a non-blocking stream that is not being captured, or write once the capture "
                           "has ended")
        which = (f"the stream {h} that an out's __cuda_array_interface__ names" if h not in (0, 1) else
                 "the legacy default stream, an out's stream as its __cuda_array_interface__ names no stream (or names 1)")
        raise GpuError(f"{_GPU_ERROR_PREFIX}{which}, which this read given no stream would wait for or on, {how}. Nothing was "
                       "queued, and the capture is as it was: pass stream= a non-blocking stream that is not being captured, or "
                       "read once the capture has ended")


def _torch_stream(h, device):
    # A PyTorch stream for handle h on device (PyTorch's ExternalStream isn't sure to take 1 and 2: 0 and 1, the legacy default
    # stream, are PyTorch's default stream; 2, the per-thread default stream, has none)
    torch = _loaded('torch')
    if h in (0, 1):
        return torch.cuda.default_stream(device)
    if h == 2:
        raise GpuError(f"{_GPU_ERROR_PREFIX}a __cuda_array_interface__ names the per-thread default stream (2), which cannot be "
                       "waited for here without CuPy (PyTorch has no handle for it): nothing was queued; install CuPy, or pass "
                       "stream= (with the memory's work ordered before it)")
    return torch.cuda.ExternalStream(h, device=device)


def _wait_on_gpu(waiter, waited, device, inside=0):
    # Make the work queued on stream waiter from now on wait, on the GPU, for the work queued on stream waited so far
    # (handles; an event recorded on waited, waited for on waiter: nothing waits on the host). With CuPy's runtime (it takes
    # any handle; _stream_cupy), else PyTorch's streams (_torch_stream). (An event may be destroyed while
    # waits for it are queued: CUDA lets it go once its work is done.) inside: the context of waited (see _on_cupy), in which alone an
    # event can be recorded on it, and which says whose default stream 0 and 1 are
    cupy = _stream_cupy(waiter, waited)
    if cupy is not None:
        rt = cupy.cuda.runtime

        def wait_there():
            event = rt.eventCreateWithFlags(rt.eventDisableTiming)
            try:
                rt.eventRecord(event, waited)
                rt.streamWaitEvent(waiter, event, 0)
            finally:
                rt.eventDestroy(event)
        return _on_cupy(cupy, device, wait_there, inside)
    import torch

    def wait_event():
        event = torch.cuda.Event()
        event.record(_torch_stream(waited, device))
        _torch_stream(waiter, device).wait_event(event)
    _on_torch(torch, device, wait_event, inside)


def _default_read_stream(outs, seen):
    # The stream a GPU read given no stream goes on (a handle): the first out's (_stream_of), after the work queued on the
    # other outs' streams, waited for on the GPU. The outs' current streams must have been checked first
    # (_check_current_stream): this asks and queues on them. seen: {(library, device): handle}, each library's current
    # stream on a device looked up once a call. Outs on different GPUs: no waits, the first out's stream, and the library
    # refuses the read ("the reads' outputs are on more than one GPU (CUDA context)")
    def handle(out):
        key = _library_key(out)
        if key is None:
            return _stream_handle(_stream_of(out))
        if key not in seen:
            seen[key] = _stream_handle(_stream_of(out))
        return seen[key]
    first = handle(outs[0])
    others = []
    for out in outs[1:]:
        h = handle(out)
        if not _same_stream(h, first) and not any(_same_stream(h, o) for o, _ in others):
            others.append((h, out))
    if others:
        device = _device_of(outs[0])
        if any(_device_of(out) != device for out in outs[1:]):
            return first
        if _stream_cupy(first, *(h for h, _ in others)) is None and _module('torch') is None:
            raise GpuError(f"{_GPU_ERROR_PREFIX}{_NO_WAIT_LIBRARY}: nothing was queued")
        # (all in the outs' context, where it is another one than the current: their streams are that one's. The library refuses outs
        # of different contexts)
        current, on = _driver_context()
        inside = _context_of(_cuda_array(outs[0])[0]) or (_primary_context(device) if on == device else 0)
        if inside == current:
            inside = 0
        # (streams that only __cuda_array_interface__ names, which _check_current_stream could not check)
        for h, out in [(first, outs[0])] + others:
            if _library_key(out) is None:
                _check_named_stream(h, device, inside=inside)
            elif inside:
                # (_check_current_stream asked in the current context)
                refused = _check_library_stream(_library_key(out)[0], out.device, 'read', inside)
                if refused is not None:
                    raise refused
        for h, out in others:
            of, ours = _stream_context(h), _library_key(out) is not None
            if ours and (of != (inside or current) if of else inside):
                # (a stream of another context than the outs', or a library's default stream, which is the current context's, beside outs in
                # another: no event of the outs' context stands for its work, so the host waits)
                _wait_for_stream(out)
            if not of or not ours or of == (inside or current):
                _wait_on_gpu(first, h, device, inside)
    return first


# ---- GPU memory lent to GPU reads and writes (GpuTiffScratch in gpureadtiff.h), with CPPTIFF_GPU_LEND=1 only
# (Off by default: every call then uses the library's own buffers, kept between calls, as through 1.9.1. While a call
# holds what it borrowed, the caller's own allocations can fail for want of it, on a GPU that is nearly full.)
# A read into a PyTorch tensor or a CuPy array (gpu=True's among them), or a write from one, borrows its GPU buffers
# for the length of the call from the allocator of that memory's library and device (PyTorch's caching allocator,
# CuPy's memory pool), and gives them back before it returns, so that the library keeps no large GPU buffer between
# such calls: the memory stays in that allocator's cache, where the caller's own allocations reuse it, and which the
# allocator empties before it refuses a request. Memory with no allocator the wrapper knows borrows from another one: see "who
# lends", below.
# How much a call is lent: the most that the last 8 to 16 calls of its kind (read, or write of its compression, order
# and tiling), allocator, device and size of memory (a power of two) needed, which every call reports; the block keeps its size while that need stays within a
# quarter below it (a need that moves a little, or drops when a call is cut for want of memory, would otherwise ask the
# allocator for blocks its cache cannot serve, and a refusal empties the cache), and follows a need above it at once. A call of a kind whose calls needed less than _LEND_MIN
# keeps its buffers in the library's slots (small calls: a lent one-chunk read took 2-3% longer), which one lookup
# decides (_lend_small: by the kind, a write's compression, order and tiling, the type of the memory's object and its
# size), before anything else is looked for;
# a first call of a kind and size is lent nothing and frees the buffers it makes at its end (a write's, made in the
# library's slots, serve the writes with no block that overlap it and are freed by the first call that ends alone). The block is taken on the
# stream the call runs on, after the wrapper's capture checks, before the GIL is let go, with the thread's capture mode
# relaxed: a block freed on that stream is handed out again by the allocator at once, while work queued there may still
# use it, and the library's work starts after that work. No block while the calling thread's current stream of that
# allocator's library is being captured, or after an error that said work may still run on that GPU, until the library
# says that no work set aside on that GPU may still run, in any CUDA context of the process (asked after a later call
# there and while a call waits to be lent there; see _lend_check) (the call makes and frees its own buffers).
_LEND_MIN = 64 << 20
_LEND_LEAST = 16 << 20
_lend_hints = {}
_lend_small = {}
_lend_refused = {}
# (allocator, device): (bytes, when) of a write's room found short of that block, not asked of the driver again for a
# second for as much or more (see admit)
_lend_short = {}
# (allocator, device, bytes): one item for each block of that size the wrapper gave back to that allocator and has not
# taken again, the time it was given back (0.0: put back by a write that did not take it), so that a write that finds
# one takes its block without asking (see admit; CuPy's only where the pool's free bytes hold it); each list is changed
# by append, pop and clearing alone, each one operation on the list, with no lock. A refusal of PyTorch's allocator on that
# device empties its lists (the refusal emptied its cache); CuPy's stay (see _lend_idle_clear)
_lend_idle = {}
# device: the lock a call holds while it asks whether CuPy's pool holds its block and takes it (see _Lend.take; an
# RLock, so that the call can tell whether it holds it, see there), and the threads that are asking, or about to,
# there: a call made on such a thread meanwhile (by a finalizer that the pool's garbage collection runs, or a signal
# handler) does not wait for its own thread's lock, and does not take it
_lend_cupy_locks = {}
_lend_cupy_asking = {}
# device: what a kind of write needs that has outgrown the block it gave back to CuPy's pool there, until the pool has been
# looked at for it: see _Lend.outgrown
_lend_outgrown = {}
# device: the wrapper's requests of CuPy's pool under way there, a (bytes, when made) each: see _lend_has
_lend_cupy_requested = {}
# (allocator, device): the line of the writes that ask that allocator for their blocks, one at a time (see admit, 6c)
_lend_askers = {}
# The threads that are inside a call's work with an allocator (see _lend_noted): its question, its request and its wait
# for either, a block given back, a cache given back, gpu=True's array or a copy of the data to write made. The caller's
# own code can run there, on that thread: an allocator's out-of-memory observer or memory hook, a finalizer, a signal
# handler. A GPU read or write it makes there lends nothing, as with CPPTIFF_GPU_LEND=0: it asks no allocator and waits
# neither for a lock nor in the line. The allocator can hold its own lock meanwhile, which another thread's lent call
# needs to give its block back: a nested call that waited in the line for that call waited out its whole limit, and the
# outer one with it
_lend_inside = set()
# ((device, generation): a call's work lost there: no lending on that GPU until the library finds the work set aside on
# that device ended, in every CUDA context of the process, see _lend_check)
_lend_lost = {}
_lend_torch_native = []
# CPPTIFF_GPU_LEND, read once a process, at its first GPU read or write (None: not read yet; True: lending is off, as it is
# unless the variable is 1). Tests
# set _lend_off = None to have it read again
_lend_off = None
# (the bytes of an element by NumPy type string)
_ITEMSIZE = {}
# The blocks kept after lost work, and the outs and data of PyTorch and CuPy kept then (allocator None), for their
# release (see _lend_release): (generation, device, allocator, what holds it)
_lend_kept = []
# (the types of memory known only by its interface whose calls found no allocator to lend, PyTorch and CuPy not
# loaded: decided inline, as with CPPTIFF_GPU_LEND=0, while neither is loaded)
_lend_never = {}
# (the generation of the last loss of work on any GPU (_lend_lose): a give-back decided before a loss is not made after it)
_lend_losses = [0]
# These, _lend_lost and _kept_after_lost_work are changed by several threads with no lock, by single operations on a list or
# dict alone: an interrupt can leave a lock held for good (see _LendTurn), and a finalizer or signal handler that made a
# lent call while its own thread held it waited for ever


def _lend_noted(f):
    # f with its thread noted in _lend_inside for as long as it runs (entered inside the try, so that an interrupt cannot
    # leave it there; taken out by the call that entered it, not by one inside that)
    def noted(*a, **k):
        me = threading.get_ident()
        own = me not in _lend_inside
        try:
            _lend_inside.add(me)
            return f(*a, **k)
        finally:
            if own:
                _lend_inside.discard(me)
    return noted


_lend_noted_code = _lend_noted(None).__code__


def _lend_nested():
    # Whether this call is made inside another call's work with an allocator, on its thread (see _lend_inside)
    if not _lend_inside or threading.get_ident() not in _lend_inside:
        return False
    f = sys._getframe(1)
    while f is not None:
        if f.f_code is _lend_noted_code:
            return True
        f = f.f_back
    # (an interrupt as noted ended left the thread there: none of its later calls would have borrowed)
    _lend_inside.discard(threading.get_ident())
    return False


def _profile_on():
    # Whether CPPTIFF_GPU_PROFILE is on, by the library's rule (profileOn): not where it is unset, empty or 0
    return os.environ.get('CPPTIFF_GPU_PROFILE', '') not in ('', '0')


def _lend_env():
    # (1: lending as described above; not set, or empty: only what _idle_lend borrows, and nothing where the library's own switch says
    # never, as with CPPTIFF_GPU_TEST_FAIL=borrow:0 in tests; anything else, as 0: none)
    global _lend_off, _idle_on, _idle_told, _threads_at_rest
    how = os.environ.get('CPPTIFF_GPU_LEND') or ''
    _idle_on, _idle_told = not how and pybind11_gpu_borrows(), _profile_on()
    if _idle_on:
        # (nothing is imported on the library's thread, see _idle_lend: what its questions ask the driver is looked up here, ctypes with it)
        import ctypes  # noqa: F401
        from . import _threads_at_rest as at_rest
        _threads_at_rest = at_rest
        _gpu_driver()
    _lend_off = how != '1'
    return _lend_off


def _itemsize(typestr):
    n = _ITEMSIZE[typestr] = int(typestr[2:])
    return n


def _lend_grew(small, needed):
    # A call of a kind kept small needed _LEND_MIN or more: learnt, and its kind is lent from the next call on
    key = _lend_small.get(small)
    if key is not None:
        _lend_learn(key, needed, small)


def _lend_lose(device):
    # A call's work lost on device (its error said it may still run): lending paused there, by an entry of its own
    g = next(_lend_gen)
    _lend_lost[device, g] = None
    _lend_losses[0] = g


def _lend_lost_on(device):
    # The pauses of device, each loss's
    return [e for e in list(_lend_lost) if e[0] == device] if _lend_lost else []


def _lend_lose_mem(mem):
    # _lend_lose on the GPU of memory mem, when it can be found (never raises)
    try:
        d = _lend_device(mem)
        if d is not None:
            _lend_lose(d)
    except Exception:
        pass


def _gpu_lost_work(device=None):
    # For the GPU wrapper of another library in this process (cpp-zarr's asks it, as cpp-tiff asks cpp-zarr's, see
    # _lend_paused): whether a cpptiff call's GPU work may still run on GPU device (an ordinal; None: any GPU), from the
    # moment a call ends with an outcome that says so (lent or not, CPPTIFF_GPU_LEND=0 too, an interrupted call whose
    # stored outcome says so, or whose outcome is not known, the library entered) until cpp-tiff's library, asked after a
    # later call on that GPU or while lending waits there (_lend_check), says no set-aside work may still run on that
    # device in any CUDA context; a stale True is allowed. A dict read, and while it says True, the library's two
    # process-wide counts (gpuTiffNothingSetAside: atomic loads, changing nothing): False when nothing is set aside or
    # marked anywhere. Never raises, imports, blocks or takes a lock (a failure of the library's answer: the dict's)
    try:
        lost = bool(_lend_lost if device is None else _lend_lost_on(device))
    except Exception:
        return False
    if not lost:
        return False
    try:
        return not pybind11_gpu_nothing_set_aside()
    except Exception:
        return True


def _sibling_lost(device):
    # cpp-zarr's _gpu_lost_work(device), when cpp-zarr's wrapper is loaded and has it; anything it raises read as False
    m = sys.modules.get('cppzarr.cppzarrwrappers')
    f = getattr(m, '_gpu_lost_work', None) if m is not None else None
    if f is None:
        return False
    try:
        return bool(f(device))
    except Exception:
        return False


def _lend_paused(device):
    # Lending paused on device: work lost there by a cpptiff call (_lend_lost; the library asked first, which ends the
    # pause when that work has ended, see _lend_check) or by cpp-zarr's in this process, whose frees and refusals would
    # wait for that work as well (asked on lent paths only, never on the inline small calls)
    if _lend_lost and _lend_lost_on(device) and not _lend_check(None, device):
        return True
    return _sibling_lost(device)


def _lend_check(mem, device):
    # After a call on GPU memory mem (device: its ordinal, or None to look it up only when needed) that ended without
    # an outcome that says its work may still run, and while lending is paused there: the library asked whether work set
    # aside on that device may still run, in any CUDA context of the process (gpuTiffSetAsideOn, the GIL released). On 0
    # the pauses read before the question are taken out (a loss meanwhile keeps its own), and the
    # blocks, outs and data kept on that device after lost work, up to a generation taken then, go back to their
    # allocators or are let go; on 1, -1 (cannot tell) or an exception, both stay. Returns whether nothing holds the
    # device paused now (never raises)
    try:
        if device is None:
            device = _lend_device(mem) if mem is not None else None
        if device is None:
            return False
        lost = _lend_lost_on(device)
        if not lost and not any(e[1] == device for e in list(_lend_kept)):
            return True
        kept_gen = next(_lend_gen)
        try:
            r = pybind11_gpu_set_aside_on(device)
        except Exception:
            r = -1
        if r != 0:
            return False
        for e in lost:
            _lend_lost.pop(e, None)
        if _lend_kept:
            _lend_release(device, kept_gen)
        return not _lend_lost_on(device)
    except Exception:
        return False


def _lend_kept_memory(keep, once=None):
    # The outs or data (and the wrapper's copies) of a call whose error says its work may still run, kept by the binding:
    # those of PyTorch or CuPy entered for release as the blocks are, let go rather than freed once the library finds
    # that work ended (_lend_check), in whatever CUDA context it ran; memory known only by its interface stays kept for
    # the life of the process. once[0] is taken away in the same step of C as the entries are added, so that a caller that an
    # interrupt has call this again never enters them twice: the second would take out the keep of another call that lost work
    # on the same memory (never raises)
    try:
        entries = []
        for obj in keep:
            if type(obj).__module__.split('.')[0] not in ('torch', 'cupy') or not any(k is obj for k in list(_kept_after_lost_work)):
                continue
            d = _lend_device(obj)
            if d is None:
                continue
            entries.append((next(_lend_gen), d, None, obj))
        _lend_kept.extend(itertools.chain(entries, filter(None, map((once or [None]).__setitem__, (0,), (None,)))))
    except Exception:
        pass


def _kept_forget(obj, start=0):
    # One entry of obj let go in _kept_after_lost_work, the last, if there is one: None in its place, as nothing is ever
    # deleted there, so that an index found stays its entry's whatever other threads, a finalizer or a signal handler do
    # meanwhile. (Two threads that let go of the same object at once can clear one entry of its two: it stays kept.
    # The list so keeps a slot of 8 bytes for each object once kept: under 1 MB after a week of one timeout after another.
    # start: where the search ends, the list's length from before obj was kept, as 125,000 such slots take
    # 4 ms to go through)
    for i in range(len(_kept_after_lost_work) - 1, start - 1, -1):
        if _kept_after_lost_work[i] is obj:
            _kept_after_lost_work[i] = None
            return


@_lend_noted
def _lend_release(device, started):
    # The blocks kept on device up to generation started (read before the library said the device is clear), back to
    # their allocators, and the outs and data kept there up to it let go (allocator None) (never raises)
    for entry in [e for e in list(_lend_kept) if e[1] == device and e[0] <= started]:
        # (the block first, freed once whoever asks: after an interrupt there the next look frees it. Then the entry, and
        # only the call that takes it out, of two at once, lets go of what it kept: the same out can be kept for another
        # call too, whose work may still run)
        try:
            held = entry[3]
            if entry[2] is not None:
                _lend_free(entry[2], held)
            _lend_kept.remove(entry)
            _kept_forget(held)
        except Exception:
            pass
_lend_cupy_streams = {}


def _lend_standard_allocator(module):
    # Whether the library's allocator is the one lending knows: PyTorch's native caching allocator, CuPy's MemoryPool
    if module == 'torch':
        if not _lend_torch_native:
            torch = _loaded('torch')
            _lend_torch_native.append(torch.cuda.get_allocator_backend() == 'native')
        return _lend_torch_native[0]
    cupy = _loaded('cupy')
    # (an allocator that is no method, and the class that an object says it has, would be code of the program's)
    f = cupy.cuda.get_allocator()
    return type(f) in (types.MethodType, types.BuiltinMethodType) and issubclass(type(f.__self__), cupy.cuda.MemoryPool)


def _lend_captures(module, device):
    # Whether the calling thread's current stream of the library on device is being captured into a CUDA graph (a block
    # would come from the graph's pool, or be refused)
    if module == 'torch':
        import torch
        return bool(_on_torch(torch, device, torch.cuda.is_current_stream_capturing))
    import cupy
    query = getattr(_on_cupy(cupy, device, cupy.cuda.get_current_stream), 'is_capturing', None)
    return bool(_on_cupy(cupy, device, query)) if query is not None else False


def _lend_capturing(module, device):
    # The same, and yes where the library cannot say
    try:
        return _lend_captures(module, device)
    except Exception:
        return True


class _CudaStreamHandle:
    # (a stream handle, for CuPy's Stream.from_external)
    __slots__ = ('h',)

    def __init__(self, h):
        self.h = h

    def __cuda_stream__(self):
        return (0, self.h)


def _cupy_external_stream(cupy, h):
    # A new CuPy stream object for handle h. (For a new array not one that is kept, as _lend_cupy_stream's: CuPy's MemoryAsync has a
    # weak reference to the stream and frees on it while the object lives, else on the current stream. An array that outlives the
    # program's stream would be freed on a destroyed handle)
    from_external = getattr(cupy.cuda.Stream, 'from_external', None)
    if from_external is not None:
        return from_external(_CudaStreamHandle(h))
    return cupy.cuda.ExternalStream(h)


def _lend_cupy_stream(cupy, h, device):
    # A CuPy stream for handle h on device, on which CuPy's pool hands out and takes back the block
    if h in (0, 1):
        return cupy.cuda.Stream.null
    if h == 2:
        return cupy.cuda.Stream.ptds
    key = (device, h)
    s = _lend_cupy_streams.get(key)
    if s is None:
        if len(_lend_cupy_streams) > 64:
            _lend_cupy_streams.clear()
        s = _lend_cupy_streams[key] = _cupy_external_stream(cupy, h)
    return s


def _cuda_context(cupy):
    # The CUDA context current on this thread (its address), or 0 for none, or where it cannot be asked (none is made for the question)
    try:
        return cupy.cuda.driver.ctxGetCurrent()
    except Exception:
        # (CUDA not started yet)
        return 0


def _on_cupy(cupy, device, f, inside=0):
    # f(), with device (its ordinal) current for CuPy, and the thread's device and CUDA context afterwards what they were. Nothing is
    # done where that is the current device already and a context is current: cudaSetDevice, and with it CuPy's "with Device", puts the
    # device's primary context in the place of one that the program made (cuCtxCreate) and has current. What was then made for the call
    # was in another context than the program's stream, and the library's cuEventRecord failed with "invalid resource handle".
    # inside: f() runs in this context of device instead
    if not inside and cupy.cuda.Device().id == device and _cuda_context(cupy):
        return f()
    return _cupy_on(cupy, device, None, f, inside)


def _primary_current(device, held):
    # Makes device's primary context current on this thread through the driver, and says whether it did: cudaSetDevice would change the
    # thread's device, too, for good where no context is current. held: gets an item, 0, for each time that the context is kept for this
    # (cuDevicePrimaryCtxRetain), for _primary_free. (A context that wasn't there, which no memory of PyTorch's or CuPy's can be in,
    # stays, as cudaSetDevice would leave it: their runtimes know it now)
    ctypes = _loaded('ctypes')
    driver, context, flags, active = _gpu_driver(), ctypes.c_void_p(), ctypes.c_uint(), ctypes.c_int()
    if driver is None or driver.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)):
        return False
    # (kept and noted in one step of the interpreter, as it is let go in one: an interrupt between the two would keep it for good, or let
    # it go twice, once for the program)
    kept = held if active.value else []
    kept.extend(map(driver.cuDevicePrimaryCtxRetain, (ctypes.byref(context),), (device,)))
    if kept[-1]:
        kept.pop()
        return False
    return not driver.cuCtxSetCurrent(context)


def _primary_free(device, held):
    # What _primary_current kept of device's context, let go (once another context is current)
    if held:
        driver = _gpu_driver()
        # (_v2, the one that programs built with CUDA 11 or later call, where the driver has it)
        release = getattr(driver, 'cuDevicePrimaryCtxRelease_v2', None) or driver.cuDevicePrimaryCtxRelease
        list(map(release, map(device.__add__, map(held.pop, (0,) * len(held)))))


def _cupy_on(cupy, device, on, f, inside=0):
    # f(), with CuPy's stream on current on device (None: the current one; on None: its current stream), and the thread's current stream
    # there, its current device and its CUDA context afterwards what they were, whatever f raised and wherever Ctrl+C came. Not "with
    # on:": as that ends, CuPy makes the stream of the program's innermost "with" current, or the default one, and not what use() had
    # set (seen with CuPy 14.2, and so in the source from 11 on; 14.3 puts back what was current). Not "with device:" either: an
    # interrupt between its entry and its block would leave it entered, and it ends with the primary context of the device before (see
    # _on_cupy), which it makes on a GPU that the program has not used, as for a thread that has no context yet. So the other device's
    # context alone is made current, by which CuPy goes, and then what was current before, none too (use() where the driver cannot). A thread without a context whose
    # device this is already gets the primary one, and keeps it. inside: this context of device (its address) in place of the primary one
    here = cupy.cuda.Device()
    there = here if device is None else cupy.cuda.Device(device)
    context, other = _cuda_context(cupy), there.id != here.id
    stream, held, done = None, [], False

    def enter():
        if inside:
            ctypes = _loaded('ctypes')
            if not _gpu_driver().cuCtxSetCurrent(ctypes.c_void_p(inside)):
                return
        if not (_primary_current(there.id, held) and cupy.cuda.Device().id == there.id if other else context):
            there.use()

    def back():
        # (CuPy has a current stream for each device, set and asked for with that device current)
        nonlocal done
        if not done:
            if stream is not None:
                enter()
                stream.use()
            if other or inside:
                cupy.cuda.driver.ctxSetCurrent(context)
                _primary_free(there.id, held)
                if cupy.cuda.Device().id != here.id:
                    # (what f called made the other device the thread's own, as CuPy's kernels do)
                    here.use()
            done = True
    # (back() twice: an interrupt that keeps the first from its end does not keep the second from it)
    try:
        try:
            enter()
            if on is not None:
                stream = cupy.cuda.get_current_stream()
                on.use()
            return f()
        finally:
            back()
    finally:
        back()


def _driver_context():
    # The CUDA context current on this thread (its address) and its device, or (0, -1) for none, or where it cannot be asked (without CuPy)
    try:
        ctypes = _loaded('ctypes')
        driver, context, device = _gpu_driver(), ctypes.c_void_p(), ctypes.c_int(-1)
        if driver.cuCtxGetCurrent(ctypes.byref(context)) or not context.value or driver.cuCtxGetDevice(ctypes.byref(device)):
            return 0, -1
        return context.value, device.value
    except Exception as e:
        # (an exception of the program's own signal handler is the caller's)
        if not _lend_refusal(e):
            raise
        return 0, -1


def _on_torch(torch, device, f, inside=0):
    # f(), with device (a PyTorch device or its ordinal) current for PyTorch, and as _on_cupy the thread's device and CUDA context
    # afterwards what they were. As "with torch.cuda.device", which an interrupt could leave entered, and which ends with the primary
    # context of the device before: into the device with _exchange_device, back with _maybe_exchange_device. That makes no context on
    # a GPU that the process has not used: PyTorch only notes that it is current, while CUDA stays on the other, whose context is then
    # current here too. (set_device, and _maybe_exchange_device where that GPU has one, make the primary context current: so the
    # program's own goes back by itself, which brings its device back too.) On a thread that has no context yet the other device's is made
    # current through the driver instead, as in _cupy_on, by which PyTorch goes while it has noted nothing, and the thread has none
    # afterwards: PyTorch's way would leave it on the other GPU. inside: this context of device (its address) in place of the current one,
    # where device is current already, or no context is (else as without it)
    here, there = torch.cuda.current_device(), getattr(device, 'index', device)
    context, on = _driver_context()
    crossed = inside not in (0, context) and there in (None, here) and on in (here, -1)
    if not crossed and (there is None or there == here == on):
        return f()
    enter = getattr(torch.cuda, '_exchange_device', None) or torch.cuda.set_device
    leave, held, done = getattr(torch.cuda, '_maybe_exchange_device', None) or enter, [], False

    def back():
        nonlocal done
        if not done:
            if on in (here, -1) and _gpu_driver() is not None:
                ctypes = _loaded('ctypes')
                _gpu_driver().cuCtxSetCurrent(ctypes.c_void_p(context))
                _primary_free(there, held)
            if torch.cuda.current_device() != here or on not in (here, -1):
                leave(here)
            done = True
    # (back() twice: see _cupy_on)
    try:
        try:
            if crossed:
                ctypes = _loaded('ctypes')
                _gpu_driver().cuCtxSetCurrent(ctypes.c_void_p(inside))
            elif context or not _primary_current(there, held) or torch.cuda.current_device() != there:
                enter(there)
            return f()
        finally:
            back()
    finally:
        back()


def _on_torch_stream(torch, on, f):
    # f(), with the stream on current for PyTorch, and afterwards the one that was: on the current device, as _on_torch has made it. Not
    # "with torch.cuda.stream(on)": an interrupt between its entry and its block would leave on current
    was = torch.cuda.current_stream()
    # (twice: see _cupy_on)
    try:
        try:
            torch.cuda.set_stream(on)
            return f()
        finally:
            torch.cuda.set_stream(was)
    finally:
        torch.cuda.set_stream(was)


class _TorchBlock:
    # A block of PyTorch's caching allocator (which gives a bare address, here in a list: grant): an object, so that it can
    # be among the objects a binding keeps (GpuBook's keep) when the call's work may still run. Letting go of it frees
    # nothing: only _lend_free gives the block back.
    __slots__ = ('grant',)

    def __init__(self, grant):
        self.grant = grant


def _lend_refusal(e):
    # Whether exception e, raised as an allocator was asked for a block, is its own refusal, and the call goes on without one:
    # one of a class of PyTorch's or CuPy's, any MemoryError or class named OutOfMemoryError, or a built-in error or warning,
    # as those that a function changed in a later version of theirs would raise (a FutureWarning with Python's -W error).
    # Not Exception itself, nor an OSError: that, a class of the program's own, whatever else it derives from, and what is
    # no Exception come from a signal handler and are the caller's (an alarm's TimeoutError). (A handler that raises a
    # RuntimeError, or another built-in error, still passes for a refusal: nothing tells the two apart)
    t = type(e)
    module = (t.__module__ or '').split('.')[0]
    return isinstance(e, Exception) and (
        module in ('torch', 'cupy', 'cupy_backends') or isinstance(e, MemoryError) or t.__name__ == 'OutOfMemoryError' or
        module == 'builtins' and t is not Exception and not isinstance(e, OSError))


def _lend_alloc(m, n, device, stream, grant=None):
    # A block of n bytes of allocator m ('torch' or 'cupy') on device, on stream (a handle): (what holds it, its pointer);
    # raises when the allocator refuses. (The wrapper's only requests of an allocator, with _lend_free, _lend_rooms and
    # _lend_capturing: a test puts stand-ins for them)
    # (into the caller's list, grant, in one step of the interpreter: an interrupt that comes as the allocator works is raised
    # after it, and "p = alloc()" would lose PyTorch's block, or leave CuPy's to this function's frame, which an exception that
    # the program keeps holds. The caller finds it with _lend_granted)
    grant = [] if grant is None else grant
    if m == 'torch':
        torch = _loaded('torch')
        # (what caching_allocator_alloc calls, a Python function itself)
        try:
            _on_torch(torch, device, lambda: grant.extend(map(torch._C._cuda_cudaCachingAllocator_raw_alloc, (n,), (stream,))))
        except (AttributeError, TypeError):
            # (a PyTorch without it, or with other arguments; with a block given out already the error is another's)
            if grant:
                raise
            grant.append(int(torch.cuda.caching_allocator_alloc(n, device, stream)))
        return _TorchBlock(grant), grant[0]
    cupy = _loaded('cupy')
    _cupy_on(cupy, device, _lend_cupy_stream(cupy, stream, device), lambda: grant.extend(map(cupy.cuda.alloc, (n,))))
    return grant[0], int(grant[0].ptr)


def _lend_granted(m, grant):
    # What holds the block that _lend_alloc put into grant, for a caller that an interrupt kept from getting it; None: none there
    return None if not grant else _TorchBlock(grant) if m == 'torch' else grant[0]


def _lend_total(m, device):
    # The bytes device holds in all, as allocator m's library says (caches_back asks for that much)
    if m == 'torch':
        import torch
        return int(_on_torch(torch, device, lambda: torch.cuda.mem_get_info(device))[1])
    import cupy
    # (not Device.mem_info, which calls cudaSetDevice also where the device is current)
    return int(_on_cupy(cupy, device, cupy.cuda.runtime.memGetInfo)[1])


def _lend_free(m, held):
    # A block of _lend_alloc back to allocator m
    if m == 'cupy':
        # (now, by its own free(), which does nothing the second time, nor when the object goes: without the GIL a list that a
        # function of this thread held can outlive that function, where another thread has asked for the threads' frames
        # meanwhile, and the block with it. Memory of another class goes back as held is let go)
        pooled, mem = getattr(sys.modules.get('cupy.cuda.memory'), 'PooledMemory', None), getattr(held, 'mem', None)
        if pooled is not None and isinstance(mem, pooled):
            mem.free()
        return
    if m == 'torch':
        if held.grant and type(held.grant[0]) is not int:
            # (a keeper's, an UntypedStorage, see _Idle.keep_torch: back as it is let go of)
            del held.grant[:]
            return
        torch = _loaded('torch')
        free = getattr(getattr(torch, '_C', None), '_cuda_cudaCachingAllocator_raw_delete', torch.cuda.caching_allocator_delete)
        # (its address taken off it and freed in one step, if it is still there: a give-back made again after an interrupt
        # neither frees it twice nor misses it)
        list(map(free, map(list.pop, filter(None, (held.grant,)))))


def _lend_sizes(n, below=None):
    # The blocks asked for, in turn, for a call that needs n bytes: n, then halves down to _LEND_LEAST (n alone when it is
    # less), each rounded up to a MiB; only those less than below, when it is given (a size the allocator just refused)
    sizes, s = [], int(n)
    while True:
        m = (s + (1 << 20) - 1) >> 20 << 20
        if below is None or m < below:
            sizes.append(m)
        if s // 2 < _LEND_LEAST:
            return sizes
        s //= 2


# ---- Who lends, and the line of lent calls short of GPU memory
# Who lends. A call borrows from the allocator of its memory's library (PyTorch's native caching allocator for a
# tensor, CuPy's MemoryPool for an array). Memory with no allocator the wrapper knows (known only by its
# __cuda_array_interface__, or of a library whose allocator is not the standard one) borrows from the allocators that
# have lent on its GPU in this process, the last first (_lend_lenders); before any has: PyTorch's when torch is loaded,
# its CUDA initialized, its allocator the native one and memory of that GPU reserved by it, else CuPy's when cupy is
# loaded with its standard pool holding memory of that GPU (_lend_bootstrap); else it keeps the library's own buffers,
# as before. Nothing is imported for this: only modules already in sys.modules are asked. So the room lent calls leave
# in an allocator's cache serves every Python call on that GPU. A call's other allocators (the others that have lent on
# its GPU) are asked only by a call that has its turn alone (below). Such memory in a CUDA context of its own gets a
# block the library refuses before it queues anything: the call then runs on the library's own buffers, and so do the
# later ones of that type of object on that GPU (_lend_unlendable).
# The line. The allocators are the only ones that can reach their caches and the blocks other lent calls hold, so a call
# short of GPU memory waits for room here, before it takes a block, not in the library holding one. Per GPU: flying, the
# lent calls under way (with a block, or making their own buffers; a call enters itself before it looks at the line, and a
# call that lines up puts itself in the line before it counts them); queue, the calls that wait, in order of arrival. A
# call whose allocator refuses the block it needs while other lent calls are under way lines up; while any call is lined
# up, new ones line up behind it and take no block. The first in line asks again as the others give their blocks back
# (only when the GPU's free memory and its allocators' caches together hold the block: a request that must be refused
# empties the caller's cache for nothing). Given its block, it leaves the line and runs beside the others. Refused with
# no other lent call under way, it asks its other allocators for the block, then takes the biggest block of the ladder
# (half, a quarter, ... down to _LEND_LEAST) the allocator with the most room gives, or none, and keeps its place at the
# head of the line to its end: the calls behind it wait, so that the library's own ladder (smaller parts, its own
# buffers, its turn among the context's calls) has all the room there is. A call that still fails "Not enough GPU
# memory" with no work left running (a small call kept on the slots among them) runs once more: it waits at the head of
# the line until no other lent call is under way, asks each of its allocators for what it needed whole (a refusal gives
# that allocator's cache back to the GPU), and runs with that block, the line held, or with none: lending with no block,
# except where its error named nvCOMP's start, which runs with no scratch at all, as with CPPTIFF_GPU_LEND=0, so that the
# library's rules for a call that lends nothing decide it (see _lent_call). Every wait has a
# limit (_lend_wait_seconds: never none); a call whose wait runs out goes on as it would
# have without the line. A write's first run does not wait in the line: it takes its block when it can have it at once
# (a block of its size that the wrapper gave back to that allocator, counted in _lend_idle, it takes without asking)
# (no call lined up, its stream not being captured, and its allocator's cache with the device's free memory holding it
# and _LEND_WRITE_SPARE more: asked once), else it runs with no block on what the device has, and a zstd write short of
# GPU memory compresses on the CPU as it does without lending; its run once more waits in the line as any call's. After a wait, the call's own stream and capture checks run again (recheck, from the call's
# site), and no block is asked of an allocator whose current stream is being captured. Nothing is added to a call when
# no call is lined up but a dict insert and delete, and for a call that lends from CuPy's pool what its rule asks (see
# take: a read's first run takes a lock and asks the pool's free bytes and, short of them or of a counted block, the
# device's free memory; a write's first run with a counted block asks the pool's free bytes). One line per GPU and
# process for cpp-tiff's calls: the sibling library cpp-zarr's wrapper keeps its own.
# What a write's first run leaves on the device beside a block the device must give (3d). The writes that get no block
# need a little device memory all the same, whatever compresses their strips: a write slot of the library that is not set
# up yet makes its stream and its events there, and a write that cannot have that fails "Not enough GPU memory ... for
# its setup" and runs once more in the line, one at a time. In a new process, with the blocks of three writes filling a
# TITAN V's free memory to within 2 MiB, four of a round's eight threads did, in every round (the round took 1.63 times
# as long as with CPPTIFF_GPU_LEND=0); with 4 MiB or more left none did.
_LEND_WRITE_SPARE = 16 << 20
_lend_turns = {}
_lend_lenders = {}
_lend_boot = {}
_lend_unlendable = set()
# (device, kinds) of each give-back the wrapper made (nvCOMP's start short of GPU memory: see _lent_call), once each
_lend_gave_back = set()
# (device: when the wrapper last made the setup's give-back there, for a call whose setup found no room)
_lend_setup_gave = {}
_lend_gpus = []
_lend_gen = itertools.count(1)


class _LendTurn:
    __slots__ = ('waits', 'queue', 'flying', 'gen')

    def __init__(self):
        # (waits: a lock of each waiting call's own, held until wake() lets go of it. No lock is shared: an interrupt
        # could leave one held for good, and every other thread's lent calls waiting for it, in Condition's __enter__
        # and __exit__ on every Python, and at the end of a plain "with lock" on Python 3.9 and 3.14)
        self.waits = collections.deque()
        self.queue = collections.deque()
        self.flying = {}
        # (gen: changes with every change the calls in line wait for)
        self.gen = 0

    def wake(self):
        # The calls in line look again
        self.gen = next(_lend_gen)
        for _ in range(len(self.waits)):
            try:
                self.waits.popleft().release()
            except IndexError:
                break

    def wait(self, gen, seconds):
        # Until wake(), for seconds at most; not at all where it was called since gen was read (its lock is in waits
        # before that is looked at, so that a wake() between the two is not missed)
        mine = threading.Lock()
        mine.acquire()
        try:
            self.waits.append(mine)
            if self.gen == gen:
                mine.acquire(timeout=seconds)
        finally:
            # (one that an interrupt leaves behind goes with the next wake(): nobody waits for it, which does no harm)
            try:
                self.waits.remove(mine)
            except (ValueError, IndexError):
                pass

    def head(self):
        # (in one step: between a look whether the queue is empty and one at its first entry another call can leave)
        q = self.queue.copy()
        return q[0] if q else None

    def begin(self, me):
        # Until call me is first in the queue. A place left behind by an interrupt goes once its call has left
        # (_lend_prune); a call whose own place was dropped so, at its expiry, goes on
        self.queue.append(me)
        while True:
            g = self.gen
            ahead = self.queue.copy()
            if me not in ahead or ahead[0] is me:
                return
            _lend_prune(self, me)
            if self.head() is ahead[0]:
                self.wait(g, 0.05)

    def end(self, me):
        try:
            self.queue.remove(me)
        except ValueError:
            pass
        self.wake()


def _lend_turn(device):
    t = _lend_turns.get(device)
    if t is None:
        t = _lend_turns.setdefault(device, _LendTurn())
    return t


def _loaded(name):
    # The module of that name, with no import where it is loaded: the library's thread that asks an allocator imports nothing (_idle_lend)
    return sys.modules.get(name) or __import__(name)


def _lend_forked():
    # (a forked child has none of the parent's calls, and cannot use its CUDA: no pause of the parent's either, so that
    # _gpu_lost_work says False there; the parent's kept outs, data and blocks are no longer entered for release (the
    # child never asks the library) and stay referenced in _kept_after_lost_work, as the parent's memory the child has;
    # the lines go with _lend_turns and _lend_askers, made anew as a GPU's line is)
    global _idle_gone
    _idle_gone = _thread._count()
    _pools.clear()
    _batches_open.clear()
    pybind11_gpu_forked()
    del _idle_notes[:], _idle_strange[:]
    _lend_vain.clear()
    _lend_unlent.clear()
    _lend_turns.clear()
    _lend_lenders.clear()
    _lend_boot.clear()
    _lend_lost.clear()
    del _lend_kept[:]
    _lend_idle.clear()
    _lend_made_new.clear()
    _lend_looked.clear()
    _lend_cupy_locks.clear()
    _lend_cupy_asking.clear()
    _lend_cupy_requested.clear()
    _lend_outgrown.clear()
    _lend_askers.clear()
    _lend_inside.clear()
    _lend_short.clear()
    _lend_gave_back.clear()
    _lend_setup_gave.clear()
    _lend_nothing.clear()
    _lend_start.clear()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_lend_forked)


def _lend_ends():
    # (a daemon thread's read may still be under way as Python ends: the library's threads must not ask for the GIL once Python is gone, see Door in lender.h.
    # Its 5 s hold only while the GIL can be had: where the program's C code holds it for longer, the end comes once that lets go)
    if not pybind11_gpu_ends() and _idle_told:
        _idle_say('cpp-tiff: a thread that lends memory to a GPU read was still waiting for the GIL 5 s after Python began to end')


atexit.register(_lend_ends)
if getattr(threading, '_SHUTTING_DOWN', True) and (threading.current_thread().daemon or threading.current_thread() is threading.main_thread()):
    # (first imported in a function of atexit's: too late for one more to be called, and nobody would wait for the library's threads as Python ends. So no read borrows. While a thread that is no daemon still
    # runs, atexit's functions are yet to come. A Python without that name does not say: W32 in tests/gpu_lender.py tells)
    pybind11_gpu_ends()


# (each thread's own: me, for _lend_me)
_lend_thread = threading.local()


class _LendToken:
    __slots__ = ('__weakref__',)


def _lend_me():
    # The calling thread, as its calls note it (owner): a weak reference to a token that only the thread's own storage
    # holds, and so dead once the thread has ended, whatever started it. Not threading's is_alive(): on Python 3.9 to 3.12
    # an interrupt inside it can mark a thread that still runs as ended for good, for its join() too; nor
    # threading.enumerate(), which takes a lock; nor sys._current_frames(), which without the GIL can keep what another
    # thread's functions hold after they have returned (see _lend_free)
    try:
        return _lend_thread.me[1]
    except AttributeError:
        token = _LendToken()
        me = weakref.ref(token)
        _lend_thread.me = (token, me)
        return me


def _lend_prune(t, me):
    # Entries of GPU t's line and calls under way whose call has gone: it has left, its thread has ended or is this
    # call's (a thread makes one call at a time), or its expiry has passed (none with CPPTIFF_GPU_TIMEOUT=0: three times
    # its wait in line and its GPU work's limit, and a minute; a call under way longer has returned). Such an entry is
    # left only by an interrupt at the start of leave()'s finally. A live call dropped at its expiry loses only its place
    # in the line: its block stays its own, kept or given by its own finally. (getattr: an entry without these is taken
    # as live)
    # (As Python ends, in a finalizer that its last garbage collection runs, no other thread goes on: every other call is gone)
    now = _now()
    here = _lend_me()
    ending = sys.is_finalizing()

    def gone(c):
        if c is me:
            return False
        if ending:
            return True
        owner, expires = getattr(c, 'owner', None), getattr(c, 'expires', None)
        return (getattr(c, 'done', False) or (owner is not None and (owner is here or owner() is None))
                or (expires is not None and now > expires))
    # (copy(): list() of a deque raises where another thread changes it meanwhile without the GIL)
    for c in [c for c in t.queue.copy() if gone(c)]:
        try:
            t.queue.remove(c)
        except ValueError:
            pass
    for c in [c for c in list(t.flying) if gone(c)]:
        t.flying.pop(c, None)


def _lend_expiry(kind, nbytes):
    # (when a call that counts from now has surely returned: three times its limits and a minute, its GPU work's limit
    # being CPPTIFF_GPU_TIMEOUT or the library's default; None with CPPTIFF_GPU_TIMEOUT=0, its GPU work's wait unbounded)
    e = os.environ.get('CPPTIFF_GPU_TIMEOUT', '')
    try:
        v = float(e) if e else None
    except ValueError:
        v = None
    if v is not None and v <= 0:
        return None
    own = v if v is not None and v <= 1e9 else 30.0 + nbytes / 50e6
    return _now() + 3 * (own + _lend_wait_seconds(kind, nbytes)) + 60.0


def _lend_wait_seconds(kind, nbytes):
    # The most a call waits in line: CPPTIFF_GPU_TIMEOUT when it is a number above 0, else a read 30 s, a write 30 s
    # and 1 s per 50 MB of its data; never without a limit (CPPTIFF_GPU_TIMEOUT=0 leaves only the call's own GPU work
    # without one)
    dflt = 30.0 if kind == 'r' else 30.0 + nbytes / 50e6
    try:
        v = float(os.environ.get('CPPTIFF_GPU_TIMEOUT', ''))
    except ValueError:
        return dflt
    return v if 0 < v <= 1e9 else dflt


def _lend_rooms(chain, device):
    # For each allocator of chain, the most GPU memory it could give in one block: the device's free memory and what it
    # caches itself (asked only by calls in line and after a refusal: a driver call); None for one that cannot say
    # (then it is asked)
    rooms, free = {}, None
    for m in chain:
        try:
            if m == 'torch':
                import torch
                if free is None:
                    free = _on_torch(torch, device, lambda: torch.cuda.mem_get_info(device))[0]
                rooms[m] = free + _lend_torch_cached(torch, device)
            else:
                import cupy
                if free is None:
                    free = _on_cupy(cupy, device, cupy.cuda.runtime.memGetInfo)[0]
                rooms[m] = free + _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_bytes())
        except Exception:
            rooms[m] = None
    return rooms


def _lend_torch_cached(torch, device):
    # (what PyTorch caches free on device: one call, the statistics as PyTorch keeps them; memory_reserved() and
    # memory_allocated() each flatten and sort every statistic: 0.11 to 0.14 ms a call, the GIL held)
    s = torch.cuda.memory_stats_as_nested_dict(device)
    return (s.get('reserved_bytes', {}).get('all', {}).get('current', 0) -
            s.get('allocated_bytes', {}).get('all', {}).get('current', 0))


def _lend_torch_releasable(torch, device):
    # (what empty_cache() could give back to the device from PyTorch's cache on device: its reserved bytes less those of
    # live blocks and of the free parts of split segments that hold a live block, which it cannot release. Reserved less
    # allocated counts those free parts too, so that with live tensors the cache never read 0 and lend's bit 4 was never
    # set. The same expression as cpp-zarr's)
    s = torch.cuda.memory_stats_as_nested_dict(device)
    cur = lambda k: s.get(k, {}).get('all', {}).get('current', 0)
    return max(0, cur('reserved_bytes') - cur('active_bytes') - cur('inactive_split_bytes'))


def _lend_asker(k):
    # The line of the writes that ask allocator k[0] on device k[1] for their blocks (see admit, 6c)
    t = _lend_askers.get(k)
    if t is None:
        t = _lend_askers.setdefault(k, _LendTurn())
    return t


def _lend_idle_pop(m, device, n):
    # One item of the count of blocks of n bytes given back to allocator m on device taken, if there is one
    lst = _lend_idle.get((m, device, n))
    if lst:
        try:
            lst.pop()
            return True
        except IndexError:
            pass
    return False


def _lend_has(m, device, n):
    # Whether a block of n bytes is counted as given back to allocator m on device and m's cache holds as much now. After
    # the caller's own empty_cache() (or free_all_blocks()) the count is of blocks that are gone: a write that went by it
    # took its block from the device's last pages, with no look at the spare beside it (_LEND_WRITE_SPARE). The cache is
    # asked only where one is counted. Such a count stays: the caller may hold only a piece of the block for a while, and
    # with the count dropped the block, whole again, was lent to no write any more on a device short of memory.
    # While CuPy's pool waits for the device, its free bytes count the bytes asked for as free: the wrapper's own requests
    # under way are left out, else a write that looked then, with a block counted that was gone, asked for one as well and
    # was refused (125 ms on one GPU, the others held up). (One of more than 10 s, longer than a request takes, was left
    # by an interrupt: no longer left out, or no counted block would be gone by any more)
    if not _lend_idle.get((m, device, n)):
        return False
    cached = _lend_cached(m, device)
    if m == 'cupy':
        now = _now()
        cached -= sum(b for b, when in list(_lend_cupy_requested.get(device, ())) if now - when < 10.0)
    return cached >= n


def _lend_counted(m, device, n):
    # _lend_has, with the block's item taken, so that no other call counts on it: a write then takes the block with
    # nothing more asked
    return _lend_has(m, device, n) and _lend_idle_pop(m, device, n)


def _lend_idle_clear(m, device):
    # Allocator m gave its cache on device back to the device (a refusal, or asked to): the answer "nothing cached" kept
    # for that GPU forgotten (asked again by the next call there, see _lend_nothing_cached), and PyTorch's counts emptied.
    # CuPy's stay: a block the caller holds a piece of then stays in the pool and is whole again once that is let go, and
    # uncounted it was lent to no write any more on a device short of memory. A count of a block that is gone is not gone
    # by unless the pool's free bytes hold as much (_lend_has), and then costs one request, ended before the pool asks the
    # device (take_held)
    _lend_nothing.pop(device, None)
    if m == 'cupy':
        return
    for k in [k for k in list(_lend_idle) if k[0] == m and k[1] == device]:
        lst = _lend_idle.get(k)
        if lst is not None:
            del lst[:]


def _lend_cached(m, device):
    # What allocator m caches free on device, as its library counts it (no driver call, and nothing imported); 0 when it
    # cannot say
    try:
        if m == 'torch':
            torch = sys.modules.get('torch')
            return _lend_torch_cached(torch, device) if torch is not None else 0
        cupy = sys.modules.get('cupy')
        if cupy is None:
            return 0
        return _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_bytes())
    except Exception:
        return 0


# (allocator, device, bytes) of the blocks that the allocator made of the device's free memory rather than of what
# it cached (GpuTiffScratch::fromDevice, the 8 of _Lend.sent), by what it holds in all before and after (_lend_holds), and
# when each was looked at: for a size of which _lend_idle counts no block, and once a second for one of which it does (the
# wrapper's own, given back before, its size's answer known; the caller's own empty_cache() leaves it counted)
_lend_made_new, _lend_looked = set(), {}


def _lend_holds(m, device):
    # What allocator m holds of device's memory, lent out or cached, as its library counts it (no driver call), and what it
    # has given back to the device so far (CuPy does not say: 0); None when it cannot say
    try:
        if m == 'torch':
            # (no counts before PyTorch's first use of a GPU)
            r = sys.modules['torch'].cuda.memory_stats_as_nested_dict(device)
            r = r['reserved_bytes']['all'] if r else {'current': 0, 'freed': 0}
            return r['current'], r['freed']
        cupy = sys.modules['cupy']
        return _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.total_bytes()), 0
    except Exception as e:
        if not _lend_refusal(e):
            raise
        return None


def _lend_told(m, device, had):
    # The library told that allocator m gave memory on device back to it, where it did since had (_lend_holds before), or where that cannot be
    # known: small reads then go on as with nothing given back (see gpuTiffGaveBack). The library counts nothing as given back by itself, so that
    # one that was asked in vain leaves the reads after it as they were. (Missed: what CuPy's pool gave back while another thread had it take as
    # much, and the memory that the library sees free in between, by another thread's read, counts as the program's own. Small reads may then start
    # nvCOMP in that memory and take longer; none fails)
    holds = _lend_holds(m, device) if had else None
    if holds is None or holds[1] != had[1] or (m == 'cupy' and holds[0] < had[0]):
        pybind11_gpu_gave_back(device)


# device: (the bit, when, the allocators asked) of the wrapper's last answer to "does no allocator a call borrows from
# cache free GPU memory there": see _lend_nothing_cached
_LEND_NOTHING_CACHED = 4
_lend_nothing = {}


# Reads whose nvCOMP start the device has no room for beside their buffers: by kind (_Lend.key), a _LendStart. The library
# answers a read that
# lends, and whose buffers do not fit beside the start, with a sized error, for its caller to lend it more. With less than
# both together in the device's free memory and the allocator's cache no block helps: each read ran twice (1.2 to 1.6 times
# as long as with CPPTIFF_GPU_LEND=0; 32 MiB zstd reads on a TITAN V with 80 to 98 MiB free and 8 or 32 cached); or nvCOMP
# started beside a block of half the size, and every read after it was decoded in three small parts on the GPU (60 ms, 13.7
# on the CPU); or a block taken whole kept the start out and stayed in the cache, idle, while the reads made do with the
# rest of the device. So such a read takes no block, its caller's cache is left as it is, and it goes as with
# CPPTIFF_GPU_LEND=0 (lend 5: the library's own kept buffers, nothing asked back, what it needs reported), as those of its
# kind do for a second. Then one of them looks whether an allocator has room for both by now (_lend_start_fits): with room
# the whole path is tried again. A look that did not help is followed by the next one twice as long after it, up to a
# minute: one that found room which was not there had its request refused, and the caller's cache emptied for nothing.
# Memory that comes free on the device meanwhile is not missed: the library, asked by every read with lend 5, tries the
# start again itself once a second. A read that comes back having decoded on the GPU ends it, and with it the longer waits;
# until then the kind does not turn small. Reads only: a write short of
# the compressor's start goes to the CPU by itself. Not with CPPTIFF_GPU_STRICT, where such a read must fail or get its block
_lend_start = {}
_LEND_LOOK_MOST = 60.0


# The GPUs on which reads that were refused memory may have left buffers of the library's own, which go with the next read in a lent block
_lend_unlent = set()


# {a read's key: _LendVain}: how long the reads of its kind and size there go as with CPPTIFF_GPU_LEND=0 at once, as one of them asked in
# vain (the library's own rule for reads that ask it for a part: LendKept). One of them that fails so for want of memory asks all the same
_lend_vain = {}


class _LendVain:
    # until: when (_now) the pause ends; lasted: how long it was; noted: when the last read in vain was booked; asking: the marks of the
    # reads that ask as it ends (the first one still under way does, the others wait for its answer); above: 1 once a loan of a larger
    # read has ended it, 2 when the question after that was in vain as well: no such loan ends it any more
    __slots__ = ('until', 'lasted', 'noted', 'asking', 'above')

    def __init__(self):
        self.until, self.lasted, self.noted, self.asking, self.above = 0.0, 0.0, 0.0, [], 0


def _lend_vain_waits(lend):
    # Whether a read goes as with CPPTIFF_GPU_LEND=0 at once, see _lend_vain
    e = _lend_vain.get(lend.key)
    if e is None:
        return False
    if _now() < e.until:
        return True
    # (its mark is put in first and the marks looked at then, so that one of two threads sees the other's; a mark is emptied at its
    # call's end, _lent_end, and holds nothing of the call)
    mark = [None]
    # (the call's own first: an interrupt right after the next line leaves none that no call's end empties)
    lend.mark = mark
    e.asking.append(mark)
    first = next((m for m in list(e.asking) if m), mark)
    if first is not mark:
        del mark[:]
        return True
    e.asking[:] = [m for m in e.asking if m]
    return False


def _lend_in_vain(key, own, whole, began):
    # The pause after a read that nobody lent to: the longest of 50 times what it lost of its own work (own, seconds), a minute at most,
    # 50 times all that it lost (whole: waits for other calls and its allocators too), 5 s at most, and twice the last one, 5 s at most.
    # began: when it did. One that began before the last one was booked counts as the same: it doubles nothing, and only makes the pause
    # longer where its own loss asks for that
    if len(_lend_vain) > 256:
        _lend_vain.clear()
    now, e = _now(), _lend_vain.setdefault(key, _LendVain())
    same = began < e.noted
    wait = max(min(60.0, 50 * own), min(5.0, 50 * whole), 0.0 if same else min(5.0, 2 * e.lasted))
    if same and now + wait <= e.until:
        return
    if not same:
        e.noted = now
    if e.above == 1:
        e.above = 2
    e.lasted, e.until = wait, now + wait


def _lend_vain_over(key):
    # A block given back to its allocator after a read of that key: no pause for its kind and size, and those for smaller ones over, with
    # their lengths kept, but not again where the question after that was in vain too
    _lend_vain.pop(key, None)
    for k, e in list(_lend_vain.items()):
        if k[:3] == key[:3] and k[3] <= key[3] and e.above != 2:
            e.above, e.until = 1, 0.0


class _LendStart:
    # look: when (_now) the next read looks at the room; wait: how long after it the one after that; need: what the
    # library said a read needs; start: the start's part of it, on the device; cpu: what one needed on the CPU route
    # where it had too little without a block (0: it had enough)
    __slots__ = ('look', 'wait', 'need', 'start', 'cpu')

    def __init__(self):
        self.look, self.wait, self.need, self.start, self.cpu = _now() + 1.0, 2.0, 0, 0, 0


def _short_of_memory(err):
    # Whether the library's error err says that the call lacked GPU memory, with no work of it left that may still run: the sized error (also
    # one for a setup), and with CPPTIFF_GPU_STRICT a read's own for want of the room of nvCOMP's start
    return bool(err) and (_NO_MEMORY.match(err) is not None or _START_WANT in err) and not _work_may_run(err)


_START_MIB = re.compile(r"\((\d+) MiB of it for nvCOMP's start")


def _lend_start_beside(lend, err):
    # What a block for a read must leave on the device, by its sized error err: nvCOMP's start (0: the error does not
    # name it, a write, or CPPTIFF_GPU_STRICT)
    m = _START_MIB.search(err) if lend.key and lend.key[0] == 'r' else None
    return int(m.group(1)) << 20 if m and not _lend_strict() else 0


def _lend_start_fits(m, device, want, start):
    # Whether allocator m can give a block of want bytes on device with start bytes left free on the device itself, for
    # nvCOMP's start; True where it cannot say (then it is asked). What an allocator caches in pieces between live blocks
    # is no room: no such block comes from it, and it cannot be given back. PyTorch: the device's free memory and what
    # empty_cache() could give back. CuPy's pool cannot say what it holds whole: only a block counted as given back to it
    # is taken to be there (_lend_has), else both must fit in the device's own free memory
    room = _lend_rooms((m,), device).get(m)
    if room is None:
        return True
    room -= _lend_cached(m, device)
    if m == 'torch':
        room += _lend_cached_known(m, device) or 0
    elif _lend_has(m, device, want):
        want = 0
    return room >= want + start


def _lend_start_waits(lend):
    # Whether a read about to be lent goes with no block, as with CPPTIFF_GPU_LEND=0: see _lend_start
    e = _lend_start.get(lend.key)
    if e is None or _lend_strict():
        return False
    now = _now()
    if now >= e.look:
        # (one read looks, the others of its kind going on meanwhile)
        e.look, e.wait = now + e.wait, min(2 * e.wait, _LEND_LOOK_MOST)
        # (its block: what the library said it needs, not the little that the kind's last reads needed on the CPU)
        want = max(lend.want, (e.need + (1 << 20) - 1) >> 20 << 20)
        if any(_lend_start_fits(m, lend.device, want, e.start) for m in lend.chain):
            lend.want, lend.beside = want, e.start
            return False
    lend.off = True
    if e.cpu:
        # (lent what the CPU route needs, as the device alone has too little)
        lend.want = (e.cpu + (1 << 20) - 1) >> 20 << 20
        return False
    lend.mode, lend.want = 1, 0
    return True


def _lend_cached_known(m, device):
    # What allocator m caches free on device, as its library counts it, or None when it cannot say (its library not
    # loaded, or it raised): no driver call, nothing imported
    try:
        if m == 'torch':
            torch = sys.modules.get('torch')
            return _lend_torch_releasable(torch, device) if torch is not None else None
        cupy = sys.modules.get('cupy')
        if cupy is None:
            return None
        return _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_bytes())
    except Exception:
        return None


def _lend_small_chain(device, first):
    # The allocators a small call on device is asked about (it is lent nothing, and makes no _Lend): first, the allocator
    # its kind was found small with, and those that have lent on device
    lenders = _lend_lenders.get(device)
    return (first,) if not lenders or lenders == (first,) else (first,) + tuple(m for m in lenders if m != first)


# (os.environ's own dict, looked up by the encoded name: every small call looks, in 0.1 us where os.environ.get takes 0.8;
# os.environ itself where a Python has no such dict)
try:
    _strict_env, _strict_key = os.environ._data, os.environ.encodekey('CPPTIFF_GPU_STRICT')
except AttributeError:
    _strict_env, _strict_key = os.environ, 'CPPTIFF_GPU_STRICT'
_STRICT_NOT = (None, '', '0') if isinstance(_strict_key, str) else (None, b'', b'0')


def _lend_strict():
    # Whether CPPTIFF_GPU_STRICT is set now (the library reads it at each call: 1; another value but 0 taken as set only
    # has a call short of nvCOMP's start asked for the give-back)
    return _strict_env.get(_strict_key) not in _STRICT_NOT


def _lend_nothing_cached(device, chain):
    # The bit a lent or small call's lend carries (GpuTiffScratch::nothingCached): 4 when every allocator of chain (those
    # the call on device borrows from; a small call's: _lend_small_chain) is loaded and says it caches nothing free there
    # now, else 0. The library then asks the call for no give-back where nvCOMP's start is short of GPU memory, and treats
    # it there as a call with no scratch: a fresh process whose GPU is full made its first read twice, the wrapper
    # asking each allocator for the whole device in between to empty a cache that held nothing. The answer is kept for
    # a second at most (PyTorch's statistics take 0.11 to 0.14 ms), for calls whose whole chain it was asked of, and is
    # "no" from the moment the wrapper gives a block back to an allocator there (_Lend.give). With CPPTIFF_GPU_STRICT,
    # looked at by each call, never the bit, and nothing asked: a call sent one gone stale fails there, where it else does
    # its codec work on the CPU, and asking at every call cost small calls 2 to 11 % more time. Without the bit the bit's
    # saving goes: a call short of the start is asked for the give-back though there may be nothing to give, and runs again
    if _lend_strict():
        return 0
    e = _lend_nothing.get(device)
    now = _now()
    if e is not None and now - e[1] < 1.0 and all(m in e[2] for m in chain):
        return e[0]
    bit = _LEND_NOTHING_CACHED if all(_lend_cached_known(m, device) == 0 for m in chain) else 0
    _lend_nothing[device] = (bit, now, chain)
    return bit


def _lend_nothing_refresh(device, chain):
    # A call on device that did its codec work on the CPU for want of GPU memory for nvCOMP's start (the library's
    # startShort, item 3 of its outcome): the allocators asked again at once whether they cache nothing there, so that an
    # answer kept from before the caller's own code filled a cache (kept for up to a second) does not keep the next call
    # from being asked for the give-back. Only where that answer is "nothing": a read that is not worth asking for goes to
    # the CPU whatever they cache, every time (GpuTiffScratch's point 12), and PyTorch's statistics take 0.11 to 0.14 ms
    e = _lend_nothing.get(device)
    if e is None or e[0]:
        _lend_nothing.pop(device, None)
        _lend_nothing_cached(device, chain)


def _lend_learnt(lend, got):
    # What a lent call's return teaches (its needed, got[1]): nothing where its error carries the give-back words, as
    # the call is made again at once and that return is the one learnt: the first return's need is the GPU route's,
    # which kept the kind lent, and its allocator asked for that block, for the next 8 to 16 calls
    if not (got[0] and _GIVE_BACK in got[0]):
        lend.learn(got[1])
    # (and a return that did its codec work on the CPU for want of nvCOMP's start: the allocators asked again at once,
    # see _lend_nothing_refresh)
    if len(got) > _LEND_START_ITEM and got[_LEND_START_ITEM] and lend.device is not None and lend.chain:
        _lend_nothing_refresh(lend.device, lend.chain)


def _lend_cupy_lock(device):
    lk = _lend_cupy_locks.get(device)
    if lk is None:
        # (an RLock: take's finally lets it go only when this thread holds it, which a plain Lock cannot say)
        lk = _lend_cupy_locks.setdefault(device, threading.RLock())
    return lk


def _lend_cupy_cannot(device, n, spare=0):
    # Whether CuPy's pool must refuse a block of n bytes on device, as far as the wrapper can tell without asking
    # (_lend_cupy_holds's rule, with nothing taken): no block of n bytes counted as given back to it there that its free
    # bytes still hold, and fewer than n bytes (and spare) free on the device itself. False where the pool or the device
    # cannot say
    try:
        if _lend_has('cupy', device, n):
            return False
        room = _lend_rooms(('cupy',), device).get('cupy')
        return room is not None and room - _lend_cached('cupy', device) < n + spare
    except Exception:
        return False


def _lend_cupy_back(device):
    # CuPy's pool gives what it caches on device back to the device itself (free_all_blocks: that GPU's free chunks only,
    # no garbage collection, no other GPU's work waited for): what a refused request makes it do, without the request. The
    # wrapper's count of blocks given back to it there stays (see _lend_idle_clear). A run once more used to ask it for the call's
    # whole need, and nvCOMP's start for as much as the device holds, to be refused: in a new process whose device had
    # 64 MiB free before its first read (nvCOMP's start needs 56), a zstd read into CuPy memory took 197 ms and the next
    # 360 ms, with three refused requests of 97 to 133 ms, where they took 54 and 18 ms with CPPTIFF_GPU_LEND=0; with
    # 160 MiB free the first took 178 ms against 57. False where the pool is not CuPy's own or cannot do it (it is then
    # asked, as before)
    had = None
    try:
        cupy = sys.modules.get('cupy')
        if cupy is None:
            return False
        # (as every call of the wrapper's that can reach the driver: a free on a thread in the default capture mode ends
        # another thread's capture of a CUDA graph with an error)
        had = _lend_holds('cupy', device)
        pybind11_gpu_relaxed(lambda: _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_all_blocks()))
        _lend_told('cupy', device, had)
        # (asked again once the pool has freed: see _lend_nothing_cached)
        _lend_nothing.pop(device, None)
        return True
    except Exception as e:
        # (an exception of the program's own signal handler is the caller's. The pool may have given its cache back by then)
        if not _lend_refusal(e):
            if had is not None:
                _lend_told('cupy', device, had)
            raise
        return False


def _lend_cupy_holds(device, n):
    # Whether CuPy's pool gives a block of n bytes on device without being refused by the device: 1 for a block of
    # exactly n bytes that the wrapper gave back to it (counted in _lend_idle; its item taken here, so that no other call
    # counts on it), 2 for n bytes free on the device itself, else 0. Its free bytes do not say: a chunk that a smaller
    # block split serves no whole one, and a pool that finds none asks the device, is refused, frees every free chunk,
    # runs Python's garbage collector and asks again, which took 68 ms for a thread's first request and 11 ms for later
    # ones (the most 408 ms), the other threads held up meanwhile, where PyTorch's allocator answers in 0.05 to 0.7 ms.
    # They do say when a counted block is not there: with fewer than n bytes free in the pool (its chunks freed behind
    # the count, by the pool itself or its user, or the block's chunk split for a smaller block that is still out) the
    # count is left as it is and not gone by.
    if _lend_counted('cupy', device, n):
        return 1
    # (the device's own free memory: the room CuPy's pool has, less what it caches; one that cannot say is asked)
    room = _lend_rooms(('cupy',), device).get('cupy')
    return 2 if room is None or room - _lend_cached('cupy', device) >= n else 0


def _lend_refusals(m, device, want):
    # The blocks of no more than want bytes that allocator m refused in the last second, each with the room it had then
    # (_lend_refused: per allocator and device, {bytes: (when, room)}; room 0 when it was not measured)
    d = _lend_refused.get((m, device))
    if not d:
        return ()
    now = _now()
    return [(n, room) for n, (when, room) in list(d.items()) if n <= want and now - when < 1.0]


def _lend_refused_still(m, device, want, room):
    # Whether allocator m would refuse want bytes again: it refused no more than that in the last second with as much
    # room as it has now (its free device memory and its cache together, which emptying the cache does not change). A
    # cache can hold the bytes in pieces that give no such block, and every refusal empties it: such a request is not
    # made again until a block has come back, or a second has passed (then it is asked again, as without the line)
    return room is not None and any(room <= had + (1 << 20) for _, had in _lend_refusals(m, device, want))


def _lend_one_gpu():
    # Whether the process sees one GPU (then memory known only by its interface is on device 0, with nothing asked); asked
    # once, of CuPy or PyTorch when loaded, else of the driver
    if not _lend_gpus:
        n = None
        try:
            cupy, torch = sys.modules.get('cupy'), sys.modules.get('torch')
            if cupy is not None:
                n = cupy.cuda.runtime.getDeviceCount()
            elif torch is not None and torch.cuda.is_initialized():
                n = torch.cuda.device_count()
            else:
                import ctypes
                lib = _gpu_driver()
                count = ctypes.c_int(0)
                if lib is not None and lib.cuDeviceGetCount(ctypes.byref(count)) == 0:
                    n = count.value
        except Exception:
            n = None
        if n is None:
            return False
        _lend_gpus.append(n == 1)
    return _lend_gpus[0]


def _lend_device_of(mem):
    # The device of memory known only by its __cuda_array_interface__, with nothing imported for it: 0 when the process
    # sees one GPU, else asked of CuPy when it is loaded, else of the driver (cuPointerGetAttribute); None when it cannot
    # be found
    try:
        if _lend_one_gpu():
            return 0
        ptr = int(mem.__cuda_array_interface__['data'][0])
        cupy = sys.modules.get('cupy')
        if cupy is not None:
            return int(cupy.cuda.runtime.pointerGetAttributes(ptr).device)
        import ctypes
        lib = _gpu_driver()
        if lib is None:
            return None
        ordinal = ctypes.c_int(-1)
        # (CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, 9)
        if lib.cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_uint64(ptr)) != 0 or ordinal.value < 0:
            return None
        return ordinal.value
    except Exception:
        return None


def _lend_stream_captured(h, device):
    # Whether stream h (a handle; 0 the legacy default stream) on device is being captured into a CUDA graph by any
    # thread, or cannot be used beside a capture (the legacy default stream beside a blocking stream's), or cannot be
    # asked: then no block is asked for on it. Asked of CuPy's runtime when CuPy is loaded, else of PyTorch, without
    # changing either's current stream; neither loaded: no allocator could lend
    try:
        cupy = sys.modules.get('cupy')
        query = getattr(cupy.cuda.runtime, 'streamIsCapturing', None) if cupy is not None else None
        if query is not None:
            return _on_cupy(cupy, device, lambda: query(h)) != 0
        torch = sys.modules.get('torch')
        if torch is not None:
            ask = getattr(torch.cuda, 'is_current_stream_capturing', None)
            if ask is None:
                return False

            return _on_torch(torch, device, lambda: _on_torch_stream(torch, _torch_stream(h, device), lambda: bool(ask())))
        return False
    except Exception:
        return True


def _lend_device(mem):
    # The device of any GPU memory of a call (None when it cannot be found)
    try:
        module = type(mem).__module__.split('.')[0]
        if module == 'torch':
            return mem.device.index
        if module == 'cupy':
            return mem.device.id
    except Exception:
        return None
    return _lend_device_of(mem)


def _lend_crossed(mem, device):
    # Whether a call into or from GPU memory mem on device borrows nothing for its CUDA context: mem in another one than the device's primary
    # one, or such a one current on this thread. The library waits for the default stream of mem's context alone, while the program's work may
    # be on another one's, where a kernel may still use an array that it has just freed, which is the block that the call would get. (Also
    # with mem in the context that is current: that kernel may have been queued while the primary one was)
    if _gpu_driver() is None:
        return False
    # (of is 0 for PyTorch's expandable segments, which it works on in the primary one)
    primary, of, (current, on) = _primary_context(device), _context_of(_cuda_array(mem)[0]), _driver_context()
    return (of or primary) != primary or on == device and current != primary


def _lend_bootstrap(device):
    # The allocators that memory of no known allocator borrows from on device before any has lent there (see above),
    # PyTorch's first; () when the process uses neither there. Looked for at most once a second while there is none.
    now = _now()
    when, found = _lend_boot.get(device, (-10.0, ()))
    if now - when < 1.0:
        return found
    found = []
    torch = sys.modules.get('torch')
    try:
        if (torch is not None and torch.cuda.is_initialized() and _lend_standard_allocator('torch') and
                torch.cuda.memory_reserved(device) > 0):
            found.append('torch')
    except Exception:
        pass
    cupy = sys.modules.get('cupy')
    try:
        if cupy is not None and _lend_standard_allocator('cupy'):
            if _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.total_bytes()) > 0:
                found.append('cupy')
    except Exception:
        pass
    found = tuple(found)
    _lend_boot[device] = (now, found)
    return found


def _lend_learn(key, needed, small=None):
    # What a call of hint key needed, for the next calls of its kind: the most of the last 8 to 16. small: the call's
    # entry in _lend_small, dropped once its kind needs _LEND_MIN or more
    if key is None or not needed:
        return
    hint = _lend_hints.get(key)
    if hint is None:
        hint = _lend_hints[key] = [0, 0, 0, 0]
    hint[0] += 1
    if hint[0] % 8 == 0:
        hint[2], hint[1] = hint[1], 0
    hint[1] = max(hint[1], int(needed))
    if small is not None and max(hint[1], hint[2]) >= _LEND_MIN:
        _lend_small.pop(small, None)


class _Lend:
    # GPU memory lent to one library call (see above): mode -1 none (no GpuTiffScratch), 0 lent (keep false; ptr and
    # bytes the block, 0 for none), 1 keep (a small call: its buffers kept in the library's slots). asked: the blocks
    # asked for and whether the allocator gave them (for the call's error, see note); refusals: how many it refused.
    # own: the allocator of the memory's library (None: none the wrapper knows); chain: the allocators it may borrow
    # from, its first first; frm: the one take asks; by: the one that gave its block. want: the block a lent call asks
    # for (0: none, a first call of its kind); turn, queued: its GPU's line, and whether it is in it; waited: whether it
    # has waited in line (a capture may have begun since the wrapper's checks: recheck runs them again); small: its key
    # in _lend_small; give_back: its run once more first makes its allocators give their caches back (caches_back);
    # nested: made inside another call's work with an allocator, it lends nothing (mode -1, see _lend_inside); lined: the
    # seconds it has waited in line, until they are taken off its limit (seconds)
    __slots__ = ('mark', 'lent', 'mode', 'ptr', 'bytes', 'held', 'device', 'stream', 'key', 'asked', 'refusals', 'want', 'turn', 'queued',
                 'seconds', 'check_capture', 'recheck', 'own', 'chain', 'frm', 'by', 'waited', 'room', 'small', 'nbytes',
                 'owner', 'expires', 'done', 'give_back', 'nested', 'lined', 'beside', 'off', 'gave', 'grant',
                 'kept0')

    def __init__(self, mem, kind, nbytes, stream, check_capture=False, recheck=None, small=None, variant=()):
        # (small: the call's key in _lend_small, as _lent_call made it; CPPTIFF_GPU_LEND=0 is _lent_call's to look at;
        # variant: what else of the call changes its need, in its key: a write's compression, order and whether it is
        # tiled (8): a zstd write after LZW writes of its size was decided small, or lent the LZW block)
        self.mode, self.ptr, self.bytes, self.held, self.key, self.device, self.small = -1, 0, 0, None, None, None, None
        self.give_back, self.nested, self.lined = None, _lend_nested(), 0.0
        # (kept0: how long the list of what is kept was before the call: its block comes after, see _kept_forget)
        self.kept0 = len(_kept_after_lost_work)
        # (beside: what its block must leave free on the device, for nvCOMP's start; off: it goes as with
        # CPPTIFF_GPU_LEND=0, but reports what it needs: see _lend_start)
        # (gave: its allocators have given their caches back to the device, and it has taken no block since)
        # (grant: the block that the allocator gave, which held may not have yet: see _lend_alloc)
        self.beside, self.off, self.gave, self.grant = 0, False, False, ()
        # (mark: among those of a pause's end, see _lend_vain_waits; lent: its read worked in a block)
        self.mark, self.lent = None, False
        self.asked, self.refusals, self.nbytes, self.stream = [], 0, nbytes, 0
        self.want, self.turn, self.queued, self.seconds = 0, None, False, None
        self.check_capture, self.recheck = check_capture, recheck
        self.own, self.chain, self.frm, self.by, self.waited, self.room = None, (), None, None, False, 0
        # (owner, its thread (_lend_me), and expires: for _lend_prune; done: the call has left)
        self.owner, self.expires, self.done = _lend_me(), None, False
        if self.nested:
            return
        module = type(mem).__module__.split('.')[0]
        own = device = None
        try:
            if module == 'torch':
                device = mem.device.index
                own = module if _lend_standard_allocator(module) else None
            elif module == 'cupy':
                device = mem.device.id
                own = module if _lend_standard_allocator(module) else None
            if own is None:
                if not _lend_lenders and 'torch' not in sys.modules and 'cupy' not in sys.modules:
                    # (no allocator could lend: such memory's calls decided inline from now on (lend -1), while neither
                    # PyTorch nor CuPy is loaded)
                    _lend_never[type(mem)] = None
                    return
                if device is None:
                    device = _lend_device_of(mem)
            # (memory of a type for which the library refused a block on that GPU: see _lend_refused_scratch)
            if device is None or (device, type(mem)) in _lend_unlendable or _lend_crossed(mem, device):
                return
        except Exception as e:
            # (an exception of the program's own signal handler is the caller's)
            if not _lend_refusal(e):
                raise
            return
        lenders = _lend_lenders.get(device)
        if own is not None:
            chain = (own,) if not lenders or lenders == (own,) else (own,) + tuple(m for m in lenders if m != own)
        else:
            chain = lenders or _lend_bootstrap(device)
            if not chain:
                return
        # (handle 1, the legacy default stream as __cuda_array_interface__ names it, is the default stream's cache: 0)
        self.own, self.chain, self.frm, self.device = own, chain, chain[0], device
        self.stream = 0 if stream == 1 else stream
        bits = max(int(nbytes), 1).bit_length()
        self.key = (kind, chain[0], device, bits) + tuple(variant)
        hint = _lend_hints.get(self.key)
        want = max(hint[1], hint[2]) if hint else 0
        # (not one short of memory for nvCOMP's start, whatever little its last calls needed: decided inline it would be asked
        # for its allocator's cache once more, which can be just enough for a start in small parts, see _lend_start)
        if hint is not None and want < _LEND_MIN and not (_lend_start and self.key in _lend_start):
            self.mode = 1
            # (the next such call decided by one lookup: _lent_call)
            self.small = small if small is not None else (kind, type(mem), bits) + tuple(variant)
            if len(_lend_small) > 256:
                _lend_small.clear()
            _lend_small[self.small] = self.key
            return
        self.mode = 0
        want = (want + (1 << 20) - 1) >> 20 << 20
        # (the size in use, hint[3]: kept while the need is no more than it and no less than three quarters of it)
        if hint is not None and len(hint) > 3:
            if hint[3] and hint[3] * 3 // 4 <= want <= hint[3]:
                want = hint[3]
            else:
                hint[3] = want
        self.want = want

    def capturing(self, m):
        # Whether no block may be asked of allocator m: the call's own stream (the stream given, the one an interface
        # names, or out's library's current one) is being captured, by any thread (an allocator gives a block on a
        # stream being captured from that capture's private pool); or the calling thread's current stream of that
        # library is, looked for when that stream is not known to be the call's own, checked by the wrapper before: an
        # allocator that is not the memory's own, a read given stream=, and after a wait in line (a capture may have
        # begun meanwhile)
        if _lend_stream_captured(self.stream, self.device):
            return True
        return (m != self.own or self.check_capture or self.waited) and _lend_capturing(m, self.device)

    def checked(self):
        # After a wait in line, before a block is asked for: the call's own stream and capture checks run again, so that a
        # capture begun meanwhile gives the error the call would have had without the wait (GpuError, nothing queued)
        if self.waited and self.recheck is not None:
            self.recheck()

    def outgrown(self):
        # A kind of write has outgrown the block it gave back to CuPy's pool on this GPU: the pool is asked only for what
        # the device has free, so it gives its free chunks back to the device, as a refused request makes it do. Only
        # where the bigger block, with the spare a write leaves, cannot be had without that (the caller's cache is left
        # alone on a GPU with room), and not while lending is paused there (the free would wait for the lost work) or a
        # stream is being captured: then a later write does it (admit), else none of the kind was lent a block again
        if _lend_paused(self.device) or self.capturing('cupy'):
            return
        # The note stays until the pool is emptied for it or such a block has been taken: dropped where the device had the
        # room, which other code then took, it left the kind lent no block any more
        need = _lend_outgrown.get(self.device, 0)
        if need and _lend_cupy_cannot(self.device, need, _LEND_WRITE_SPARE):
            _lend_outgrown.pop(self.device, None)
            _lend_cupy_back(self.device)

    @_lend_noted
    def admit(self):
        # A lent call's block, and its place among the lent calls on its GPU (see "the line", above)
        if _lend_paused(self.device):
            return
        t = self.turn = _lend_turn(self.device)
        self.expires = _lend_expiry(self.key[0] if self.key else 'r', self.nbytes)
        want = self.want
        if want and self.key and self.key[0] == 'w':
            # (a write's first run does not wait in the line, see "the line": its block when it can be had at once, asked
            # once, else none, and the library's own ladder decides; the driver asked only when the allocator's cache
            # alone does not hold the block)
            # (3c: a room found short of as much in the last second is not asked of the driver again; the capture is
            # asked only when a block is about to be asked for)
            # (6b: a block of its size that the wrapper gave back to the allocator is asked for with no question, its item
            # of the count taken first, so that two writes cannot count on one block)
            # (6c: the allocator is asked, and the block taken, by one write at a time for each allocator and GPU, a write
            # that waits for another's question or request having let the GIL go: two writes that asked at once were both
            # told of the room for the last block, and the second was refused it, which empties the allocator's cache; and
            # a write that asked PyTorch's statistics while another's block came from the device waited for it inside
            # PyTorch with the GIL held, which kept every other thread from starting its call)
            known = False
            k = (self.frm, self.device)
            # (under way before the line is looked at, as below; a write's first run never lines up)
            t.flying[self] = None
            if self.frm == 'cupy' and self.device in _lend_outgrown and not _lend_has(self.frm, self.device, want):
                self.outgrown()
            # (a counted block of CuPy's pool is gone by only where the pool's free bytes hold it, as _lend_cupy_holds
            # has it, and then asked for so that a pool without it, its chunk split behind the count, asks no device: see
            # take_held. Else the item stays, and the write asks as for a block not counted; here and below)
            if t.queue:
                # (an entry left by an interrupt goes: otherwise only a call that lines up drops it, and no write would
                # borrow until then)
                _lend_prune(t, self)
            if t.queue:
                want = 0
            else:
                known = _lend_counted(self.frm, self.device, want)
                short = None if known else _lend_short.get(k)
                if short is not None and want >= short[0] and _now() - short[1] < 1.0:
                    # (a room found short, or a refusal, in the last second: nothing asked)
                    want = 0
            if not want:
                return
            asker = _lend_asker(k)
            try:
                asker.begin(self)
                if not known:
                    # (looked at again, once it is this write's turn to ask: the write before it may have given a
                    # block back, or found the room short)
                    short = _lend_short.get(k)
                    if _lend_counted(self.frm, self.device, want):
                        known = True
                    elif short is not None and want >= short[0] and _now() - short[1] < 1.0:
                        want = 0
                    else:
                        cached = _lend_cached(self.frm, self.device)
                        # (CuPy's pool whatever it says it has free: that counts pieces, and the bytes of a request under
                        # way, and without a counted block the pool is asked only for what the device has free)
                        if cached < want or self.frm == 'cupy':
                            # (3d: a block that the device must give is asked for only where _LEND_WRITE_SPARE stays
                            # beside it: in the device's free memory and the allocator's cache together, and in the
                            # device's free memory alone where that holds the block, as the allocator then takes it
                            # from there (its cache serves no block from pieces): free memory of the block and up to
                            # _LEND_WRITE_SPARE more would give it the device's last pages)
                            room = _lend_rooms((self.frm,), self.device).get(self.frm)
                            if room is not None and (room < want + _LEND_WRITE_SPARE or
                                                     want <= room - cached < want + _LEND_WRITE_SPARE):
                                _lend_short[k] = (want, _now())
                                want = 0
                if want and self.capturing(self.frm):
                    if known:
                        _lend_idle.setdefault((self.frm, self.device, want), []).append(0.0)
                    want = 0
                if want and not self.take(want, known, True):
                    # (a refusal: the short second starts; it gave the allocator's cache back to the device: the
                    # head of the line looks again)
                    _lend_short[k] = (want, _now())
                    if t.queue:
                        t.wake()
            finally:
                asker.end(self)
            return
        # (under way before the line is looked at, and out again where the call lines up: a call that comes to the head
        # of the line puts itself in the line first and then counts the calls under way, so that one of the two sees
        # the other. Entered only after its look at the line, a call was missed by a head that came in between, which
        # took its turn as if alone, and then lost the room it had counted on to this call's block: cpp-zarr's finding.
        # Only this order does it, with the GIL, and no lock; without the GIL, where a look can miss an entry just made,
        # that room is what a miss costs: nothing waits for more than 0.05 s before it looks again)
        t.flying[self] = None
        if t.queue:
            self.unfly()
            self.line_up(want)
            return
        if want and self.capturing(self.frm):
            want = 0
        if not want:
            return
        # (for a second after a refusal, the allocator is not asked for as much again at once: it emptied its cache
        # before it refused, and would again; the call lines up, where it asks only when there is more room than then)
        refused = _lend_refusals(self.frm, self.device, want)
        if refused:
            self.unfly()
            self.line_up(want, below=min(n for n, _ in refused))
            return
        if not self.take(want, False, True):
            # (the refusal gave the allocator's cache back to the device: the head of the line looks again)
            self.unfly()
            self.line_up(want)

    def sent(self):
        # The lend the binding is called with: the mode, and for a call with a scratch the bit that says the allocators
        # it borrows from cache nothing on its GPU (_lend_nothing_cached). No bit for a call that holds a block: the
        # allocators' answer leaves that block out (and PyTorch's the rest of its segment), though given back it may be
        # what nvCOMP's start needs
        fresh = 8 if self.held is not None and (self.by, self.device, self.bytes) in _lend_made_new else 0
        if self.held is not None and self.key and self.key[0] == 'r' and self.device in _lend_unlent:
            # (reads refused before left the library's own buffers there: they go with this one's end. Where another call ends between
            # that and the look in _lent_call, they stay until the next refusal and loan)
            fresh |= 64
        if self.off and self.mode >= 0:
            return _LEND_NOTHING_CACHED | (fresh if self.held is not None else 1)
        if self.mode < 0 or self.device is None or not self.chain or self.held is not None:
            return self.mode | fresh
        # (a read that its allocators lent nothing: on the library's kept buffers, as with CPPTIFF_GPU_LEND=0, GpuTiffScratch's point 5)
        return self.mode | self.unlent() | _lend_nothing_cached(self.device, self.chain)

    def unlent(self):
        # 1 (GpuTiffScratch::keep) for a read that its allocators were asked for and lent nothing, else 0: the first read of a kind,
        # whose need is not known, frees what it makes
        if self.mode or self.held is not None or not self.key or self.key[0] != 'r' or not self.want and self.seconds is None:
            return 0
        _lend_unlent.add(self.device)
        return 1

    def unfly(self):
        # No longer under way (a call about to line up): the head of the line looks again
        t = self.turn
        t.flying.pop(self, None)
        if t.queue:
            t.wake()

    def take_from(self, m, n, room=0, fits=False):
        # A block of n bytes of allocator m (not while its current stream is being captured); room: the room m had just
        # before, noted with a refusal; fits: as take's
        if self.capturing(m):
            return False
        self.frm, self.room = m, room or 0
        try:
            return self.take(n, False, fits)
        finally:
            self.frm, self.room = self.chain[0], 0

    def line_up(self, want, whole=False, below=None):
        # In line for GPU memory (see "the line", above). below: the ladder's blocks are smaller than this; whole: the run
        # once more after "Not enough GPU memory"
        t = self.turn
        if self.seconds is None:
            self.seconds = _lend_wait_seconds(self.key[0] if self.key else 'r', self.nbytes)
        start = _now()
        deadline = start + self.seconds
        # (its expiry counted from this wait: a call that waits again after a long first run is not taken for gone)
        self.expires = _lend_expiry(self.key[0] if self.key else 'r', self.nbytes)
        if not self.queued:
            t.queue.append(self)
            self.queued = True
        first = self.chain[0]
        late = False
        while True:
            g = t.gen
            late = _now() >= deadline
            _lend_prune(t, self)
            if self.queued and self not in t.queue:
                # (dropped from the line while it waited, by another call's pruning (a call of its own thread made
                # meanwhile, from a finalizer or an out-of-memory observer, takes it for gone): back in line, at its end)
                t.queue.append(self)
            if late or t.head() is self:
                others = len(t.flying)
                self.checked()
                if _lend_paused(self.device):
                    # (work lost on its GPU since it lined up: lending is paused there, no block for any request (a
                    # refusal would make the allocator free its cache, and that free would wait for the lost work))
                    want = 0
                if want and not whole and self.capturing(first):
                    # (no block may be asked for: as a first call of its kind)
                    want = 0
                if whole:
                    if not others or late:
                        gen, self.give_back = self.give_back, None
                        if (gen is not None and not others and gen == _lend_losses[0] and not _lend_lost_on(self.device) and
                                not _sibling_lost(None)):
                            # (nvCOMP's start short of GPU memory: the caches given back to the device first; never once
                            # work was lost on a GPU since the library said its words, nor beside another lent call under
                            # way, whose work could be lost meanwhile)
                            self.caches_back()
                        # (what it needed, asked of each of its allocators: a refusal gives that one's cache back)
                        if want:
                            for m in self.chain:
                                # (no room for nvCOMP's start beside it: not asked, its cache left as it is)
                                if self.beside and not _lend_start_fits(m, self.device, want, self.beside):
                                    continue
                                # (CuPy's pool where it must refuse: not asked, its cache given back without the
                                # refusal, see _lend_cupy_back)
                                if m == 'cupy' and _lend_cupy_cannot(self.device, want):
                                    _lend_cupy_back(self.device)
                                    continue
                                if self.take_from(m, want):
                                    break
                        break
                elif not want:
                    # (a first call of its kind: its own buffers, in its turn)
                    self.unqueue()
                    break
                else:
                    # (each of its allocators asked for the block whole, its own first, when the GPU's free memory and
                    # that allocator's cache together hold it and it has more room than a refusal of the last second
                    # left it: see _lend_refused_still)
                    rooms = _lend_rooms(self.chain, self.device)
                    given = False
                    for m in self.chain:
                        if rooms[m] is not None and (rooms[m] < want or _lend_refused_still(m, self.device, want, rooms[m])):
                            continue
                        if self.take_from(m, want, rooms[m], True):
                            given = True
                            break
                        rooms = _lend_rooms(self.chain, self.device)
                    if given:
                        # (its block whole: under way, then the next in line has its turn at once)
                        t.flying[self] = None
                        self.unqueue()
                        break
                    if not others or late:
                        # (alone: the biggest block of the ladder, of the allocator with the most room, or none; the
                        # line held to its end)
                        m = max(self.chain, key=lambda k: rooms[k] if rooms[k] is not None else 1 << 62)
                        room = rooms[m]
                        sizes = [n for n in _lend_sizes(want, want if below is None else below) if room is None or n <= room]
                        if self.beside:
                            # (nvCOMP not started yet: no smaller block, see _lend_start)
                            sizes = []
                        if sizes and not self.capturing(m):
                            self.frm, self.room = m, room or 0
                            try:
                                for n in sizes:
                                    if self.take(n, False, True):
                                        break
                            finally:
                                self.frm, self.room = first, 0
                        break
            self.waited = True
            t.wait(g, min(0.05, max(0.001, deadline - _now())))
        self.lined += _now() - start
        if self.queued and t.head() is not self:
            # (out of time: on without its turn)
            self.unqueue()
        if self.waited and _profile_on():
            sys.stderr.write(f"cpptiff GPU {'read' if not self.key or self.key[0] == 'r' else 'write'}: waited "
                             f"{_now() - start:.3f} s in line for GPU memory (other calls lent GPU memory under way"
                             f"{', its limit reached' if late else ''}), then lent {self.bytes >> 20} MiB\n")
        t.flying[self] = None

    def unqueue(self):
        # Out of the line (its turn passed on)
        t = self.turn
        if not self.queued:
            return
        self.queued = False
        try:
            t.queue.remove(self)
        except ValueError:
            pass
        if t.queue:
            t.wake()

    def aside(self):
        # Out of the line and no longer under way, before a run that borrows nothing: it held up every other call that borrows on that
        # GPU for as long as it decoded on the CPU. leave() still follows at the call's end
        if self.turn is not None:
            self.unqueue()
            self.unfly()

    def leave(self):
        # The call's end: no longer under way, and out of the line (both before anything that can call into Python)
        t = self.turn
        if t is None:
            return
        # (each removal in a finally of the one before, so that an interrupt in one still lets the next run; an
        # interrupt at the very start of a finally can still leave an entry behind, as can one raised as this function is
        # entered: _lent_call's finally then runs this again (after a whole run it changes nothing, and wakes only calls
        # that wait). An entry left all the same, by a second interrupt there, has done set before, and is dropped by
        # the next call that lines up (_lend_prune), not by one that finds the line empty)
        try:
            was, self.queued = self.queued, False
            if was:
                try:
                    t.queue.remove(self)
                except ValueError:
                    pass
        finally:
            try:
                t.flying.pop(self, None)
            finally:
                self.done = True
                if t.queue:
                    t.wake()

    @_lend_noted
    def again(self, needed, give_back=None):
        # After "Not enough GPU memory" with no work left running: the call's block given back, its turn waited for at
        # the head of the line until no other lent call is under way, then what it needed asked for whole of each of
        # its allocators (a refusal gives that allocator's cache back to the GPU, where the library's own buffers can
        # use it); it runs once more with that block, or with none (lending with no block, or with no scratch where its
        # error named nvCOMP's start: see _lent_call), the line held to its end. give_back: before that, at
        # the head of the line, each allocator gives its cache on that GPU back to the device (caches_back). needed None: no
        # block asked for
        self.give()
        self.mode, self.asked = 0, []
        # (give_back: None, or the count of losses taken before the binding call that returned the words, for line_up to
        # compare: a loss after it, while the words came back, keeps the give-back from being made)
        self.give_back = give_back
        t = self.turn
        if t is None:
            t = self.turn = _lend_turn(self.device)
        t.flying.pop(self, None)
        if t.queue:
            t.wake()
        self.line_up(0 if needed is None or _lend_paused(self.device) else (max(int(needed), 1) + (1 << 20) - 1) >> 20 << 20,
                     whole=True)

    def caches_back(self):
        # Each allocator the call borrows from, asked once for as much as the device holds in all, which it must refuse:
        # it gives what it caches on that GPU back to the device first, where nvCOMP's start finds it (a refusal frees
        # only that GPU's cache, and waits for no other GPU's work). Asked once for each start of nvCOMP and GPU in a
        # process, and never while work may still run on a GPU of the process (the library's own check, which asks). With
        # CPPTIFF_GPU_STRICT (_lend_strict_back) once a call, held back by this library's lost work on its own GPU only, and
        # by cpp-zarr's on any (line_up)
        self.gave = True
        for m in self.chain:
            if self.capturing(m):
                continue
            # (its cache there emptied: PyTorch's count of blocks given back to it there too, see _lend_idle_clear)
            _lend_idle_clear(m, self.device)
            # (CuPy's pool gives its cache back itself, where it can: see _lend_cupy_back)
            if m == 'cupy' and _lend_cupy_back(self.device):
                continue
            had = _lend_holds(m, self.device)
            try:
                held, _ = pybind11_gpu_relaxed(lambda: _lend_alloc(m, _lend_total(m, self.device), self.device, self.stream))
            except Exception as e:
                _lend_told(m, self.device, had)
                # (an exception of the program's own signal handler is the caller's)
                if not _lend_refusal(e):
                    raise
                continue
            # (given after all: handed back at once)
            _lend_free(m, held)
            del held
            _lend_told(m, self.device, had)

    def take_any(self, sizes):
        # The first block of sizes the allocator gives, on the call's stream; False when it gives none
        if sizes and self.capturing(self.frm):
            return False
        for n in sizes:
            if self.take(n):
                return True
        return False

    def take(self, n, known=False, fits=False):
        # (known and fits are passed by place: the tests' stand-ins for take are (self, n, *a))
        # A block of n bytes of the allocator frm, on the call's stream; False when it has none to give (a refusal:
        # noted, so that for a second it is not asked for as much again at once, and the count of blocks given back to
        # that allocator there emptied). known: admit took an item of the count for it already
        if not fits or self.frm != 'cupy':
            return self.take_now(n, known)
        if known:
            got = self.take_held(n, True)
            if got is not None:
                return got
        # (fits, a call's first run and its turn in the line: CuPy's pool is asked only for a block it holds, see
        # _lend_cupy_holds, or a read's of what else it holds idle, see take_idle; else it has refused nothing and freed nothing. The run once more
        # asks whatever it holds, as its refusal is what gives the pool's memory back to the device)
        # (one call at a time on a GPU asks whether the pool holds its block and takes it: of two that asked at once,
        # both were told of the device's room for one block, and the second was refused it, which is what the rule is
        # there to avoid. Not a call made on a thread that is asking already, which goes on without the lock; and a wait
        # for the lock of more than 2 s is given up, the call going on without it)
        # (an interrupt in here leaves neither the lock held nor the thread among the askers, but for one instant: the
        # thread is entered inside the try, and the finally lets the lock go wherever this thread holds it, not where
        # acquire said so, as an interrupt can come after acquire has taken it and before its answer is stored. Its first
        # call is the release itself, which raises RuntimeError where this thread does not hold the lock (an acquire that
        # gave up, an interrupt before it): a check of the hold first was a call at whose end a KeyboardInterrupt skipped
        # the release. What is left is an interrupt raised in the bytecodes that lead to that call. The release never
        # lets go of a hold this call did not take: a call made on a thread that is asking already (a nested one, or one
        # made between an outer call's acquire and its release) has no lock here and neither takes nor lets go of it)
        me = threading.get_ident()
        asking = _lend_cupy_asking.get(self.device)
        if asking is None:
            asking = _lend_cupy_asking.setdefault(self.device, set())
        lk = None if me in asking else _lend_cupy_lock(self.device)
        try:
            if lk is not None:
                asking.add(me)
                if not lk.acquire(timeout=2.0) and _lend_cupy_locks.get(self.device) is lk:
                    # (left held by an interrupt, which Python 3.9 can do, or a very slow request: the calls after this one
                    # get a new lock, rather than wait 2 s each for the life of the process)
                    _lend_cupy_locks.pop(self.device, None)
            return self.take_cupy(n)
        finally:
            try:
                if lk is not None:
                    try:
                        lk.release()
                    except RuntimeError:
                        pass
            finally:
                if lk is not None:
                    asking.discard(me)

    def take_cupy(self, n):
        # A block that CuPy's pool holds or the device has room for (see _lend_cupy_holds). One counted as given back that is not there whole any more
        # (its chunk split for a smaller block that is still out, while the pool's other free bytes add up to as much) is off the count, and looked again
        while True:
            holds = _lend_cupy_holds(self.device, n)
            got = self.take_held(n, True) if holds == 1 else self.take_now(n) if holds else self.take_idle(n)
            if got is not None:
                return got

    def take_idle(self, n):
        # A block for a read of what CuPy's pool holds idle otherwise, such as the program's own freed arrays (see take_held). Not of a pool with a
        # limit: a request beyond that is refused, and what the pool holds idle given back, before it would ask the device, where the hook acts
        if self.key and self.key[0] == 'r' and _lend_cached('cupy', self.device) >= n and not _lend_cupy_limit(self.device) and self.take_held(n):
            return True
        self.asked.append((n, False))
        return False

    def take_held(self, n, known=False):
        # take_now of what CuPy's pool holds: with a hook that ends the request before the pool asks the device, so that a miss (None) gives nothing
        # back, collects nothing, and is no refusal to go by for a second
        try:
            with _lend_idle_hook():
                return self.take_now(n, known)
        except _IdleMiss:
            return None

    def take_now(self, n, known=False):
        # (take's request of the allocator, with the thread's capture mode relaxed, which the binding sets back)
        return pybind11_gpu_relaxed(lambda: self.take_asked(n, known))

    def take_asked(self, n, known):
        m = self.frm
        # (noted among the requests of CuPy's pool under way, see _lend_has)
        under, mine = _lend_cupy_requested.setdefault(self.device, []) if m == 'cupy' else None, (n, _now())
        had = None
        try:
            if under is not None:
                under.append(mine)
            size = (m, self.device, n)
            counted = _lend_idle.get(size)
            look = not known and (not counted or mine[1] - _lend_looked.get(size, 0.0) >= 1.0)
            had = None if known else _lend_holds(m, self.device)
            self.by, self.grant = m, []
            self.held, self.ptr = _lend_alloc(m, n, self.device, self.stream, self.grant)
            self.bytes, self.gave = n, False
            if under is not None and _lend_outgrown.get(self.device, n + 1) <= n:
                # (the bigger block that a kind of writes has outgrown its own for: had)
                _lend_outgrown.pop(self.device, None)
            holds = None if known else _lend_holds(m, self.device)
            if look:
                _lend_looked[size] = mine[1]
                grew = holds[0] - had[0] if holds and had else 0
                if grew >= n:
                    _lend_made_new.add(size)
                elif grew or not counted:
                    _lend_made_new.discard(size)
            if not known and (not (holds and had) or holds[1] != had[1] or (m == 'cupy' and 0 != holds[0] - had[0] < n)):
                # (made only once it had given its cache back to the device by itself, as before a refusal; or that cannot be known)
                if holds and had:
                    _lend_idle_clear(m, self.device)
                pybind11_gpu_gave_back(self.device)
            if not known:
                _lend_idle_pop(m, self.device, n)
            self.asked.append((n, True))
            lenders = _lend_lenders.get(self.device)
            if lenders is None or lenders[0] != m:
                _lend_lenders[self.device] = (m,) + tuple(x for x in (lenders or ()) if x != m)
            return True
        except BaseException as e:
            if self.held is not None or self.grant or not _lend_refusal(e):
                # (not a refusal: the block is here, or no allocator raises this: it came from a signal handler, as an
                # alarm's TimeoutError does)
                if known and self.held is None and not self.grant and type(e) is not _IdleMiss:
                    # (the block counted on is still the allocator's: back in the count, else on a full GPU the calls after
                    # this one would find no block there to ask for)
                    _lend_idle.setdefault((m, self.device, n), []).append(0.0)
                raise
            self.ptr, self.bytes, self.held = 0, 0, None
            self.asked.append((n, False))
            if 'out of memory' in str(e).lower() or type(e).__name__ == 'OutOfMemoryError':
                # (noted with the room it had when a call in line asked: see _lend_refused_still)
                d = _lend_refused.get((m, self.device))
                if d is None:
                    d = _lend_refused.setdefault((m, self.device), {})
                now = _now()
                # (no comprehension: on Python 3.13 and 3.14 an interrupt at its jump back skips the outer finally below)
                for k, _ in list(filter(lambda e: now - e[1][0] >= 1.0, list(d.items()))):
                    d.pop(k, None)
                d[n] = (now, self.room)
                self.refusals += 1
                _lend_idle_clear(m, self.device)
                _lend_told(m, self.device, had)
            return False
        finally:
            if under is not None and mine in under:
                under.remove(mine)

    def note(self):
        # What the wrapper asked the allocators for in its run of the call once more, for the call's error
        refused = [n >> 20 for n, ok in self.asked if not ok]
        given = [n >> 20 for n, ok in self.asked if ok]
        t = ('; the Python wrapper ran it once more in its turn, having waited in line until no other call lent GPU memory '
             'was under way on that GPU')
        if refused:
            who = ' and '.join("PyTorch's" if m == 'torch' else "CuPy's" for m in self.chain)
            t += f", {who} allocator having refused {', '.join(map(str, refused))} MiB (it frees what it caches before it refuses)"
        t += f', lent {given[-1]} MiB of it' if given else ', lent no GPU memory'
        return t

    def learn(self, needed):
        # (a write lent no block, once its kind's blocks have a size: a need up to an eighth above that size teaches
        # nothing. Such a write is mostly compressed on the host for want of GPU memory and reports what it planned, its
        # packed strips counted at the size of its data, where a write that packs on the GPU reports what they took. On a
        # GPU of 80 GB (32 MiB zstd writes: 982 MiB packed, 995 planned) the first such write of a process moved its kind
        # to blocks of 995 MiB: each block of 982 MiB given back served no write any more, and none of 995 was asked for
        # until the room found short was a second old (see _lend_short), so that a new process's first 24 writes from 8
        # threads took 1.12 to 1.25 times as long as with CPPTIFF_GPU_LEND=0. A need that has grown is learnt from the
        # writes that hold a block)
        if not self.bytes and self.key and self.key[0] == 'w':
            hint = _lend_hints.get(self.key)
            size = hint[3] if hint is not None and len(hint) > 3 else 0
            if size and size < needed <= size + size // 8:
                return
        _lend_learn(self.key, needed, self.small)

    @_lend_noted
    def give(self, lost=False, said=False):
        # The block back to its allocator, or (lost: the call's work may still use it) kept: for release once the library
        # finds the device's set-aside work ended (_lend_check), in whatever context the call ran, only when the library's
        # own error said its work may still run (said: its slots are set aside, or its context marked cannot tell, then),
        # else (the outcome not known: an exception escaped the library) for the life of the process
        if self.held is None and self.grant:
            # (an interrupt came between the allocator's giving the block and its being stored)
            self.held = _lend_granted(self.by, self.grant)
        held = self.held
        if held is not None and lost:
            # (kept before the call lets go of it: an interrupt in between cannot hand it back)
            if not any(k is held for k in _kept_after_lost_work):
                _kept_after_lost_work.append(held)
            if said and not any(e[3] is held for e in list(_lend_kept)):
                _lend_kept.append((next(_lend_gen), self.device, self.by, held))
        if held is not None and not lost:
            # (a block the binding kept after an interrupt before the library ran, see _gpu_call_ended: given back here)
            _kept_forget(held, self.kept0)
            _lend_free(self.by, held)
        # (the call lets go of it only now: after an interrupt in the lines above, _lent_call's end gives it back)
        n = self.bytes
        self.grant, self.held, self.ptr, self.bytes = (), None, 0, 0
        if held is not None and not lost:
            # (a block that _lend_free could not give back goes back as held is let go: before it is counted, below, so that a
            # count is of a block there)
            held = None
            # (that allocator caches a block there now: see _lend_nothing_cached)
            _lend_nothing[self.device] = (0, _now(), self.chain)
            # (one more block of that size in that allocator's cache, and when: see _lend_idle, _lend_idle_clear)
            _lend_idle.setdefault((self.by, self.device, n), []).append(_now())
            hint = _lend_hints.get(self.key) if self.key and self.key[0] == 'w' else None
            if hint is not None and n < max(hint[1], hint[2]):
                # (its kind needs more now: no write asks for a block of n bytes again, and the room found short in the
                # last second was found with this one out. The next write looks again: PyTorch's allocator, asked for the
                # bigger block, frees this one for it; for CuPy's pool see outgrown)
                _lend_short.pop((self.by, self.device), None)
                if self.by == 'cupy':
                    # (the most, where another kind's is still to be done)
                    _lend_outgrown[self.device] = max(_lend_outgrown.get(self.device, 0),
                                                      (max(hint[1], hint[2]) + (1 << 20) - 1) >> 20 << 20)
                    self.outgrown()
        del held


# A "Not enough GPU memory" error of the library with no work left running: a read's starts with it, a write's has the
# file's name first ("GPU: GPU write of "<file>": Not enough GPU memory for this write (...")
# (the words of the library's sized error where nvCOMP's start is part of what the call needs, shared with cpp-zarr)
_START_SHORT = "of it for nvCOMP's start"
# (in the sized error and in a strict read's own error for want of the start's room, a write's strict error being sized)
_START_WANT = "for nvCOMP's start on this GPU"
_NO_MEMORY = re.compile(r'GPU: (?:GPU write of ".*": )?Not enough GPU memory for this (?:read|write) \(', re.S)
# (the library's words asking a caller that lends to give its allocator's cache back for nvCOMP's start, and their kinds)
_GIVE_BACK = 'gives that back to the device and calls once more'
_GIVE_BACK_KINDS = re.compile(r"; nvCOMP's ([a-z0-9 ]+) has not started on this GPU")


def _work_may_run(err):
    return bool(err) and any(p in err for p in _WORK_MAY_RUN)


def _outcome_said(outcome):
    # Whether the library's own error for outcome said that its work may still run (then it has set the call's slots
    # aside, or marked its context "cannot tell", and the library's query says when that work has ended: _lend_check)
    return outcome is not None and type(outcome[0]) is str and _work_may_run(outcome[0])


def _outcome_lost(outcome):
    # Whether the GPU work of the binding call that outcome belongs to (GpuBook: outcome[0] None until the library is
    # called, False from then until its outcome is stored, then True or its error's text) may still run, as far as is
    # known: None (no call begun, or the library not called) and True: no; False (called, outcome not stored): yes; an
    # error: as it says
    if outcome is None:
        return False
    said = outcome[0]
    if said is None or said is True:
        return False
    if said is False:
        return True
    return _work_may_run(said)


def _gpu_bound(run, keep, lend, ptr, nbytes, last=None):
    # One call of a GPU binding: run(lend, ptr, nbytes, book), book as GpuBook takes it, the call entered in _in_gpu_calls
    # first (see there). keep: the objects its GPU work may use (the outs, or the data and its copy; with a block lent,
    # what holds it). Returns the outcome's items (error, needed, used, ...): '' when it worked, else the library's own error (stored
    # by the binding as the error's text; the RuntimeError itself is not kept: held in a local of the caller it would make
    # a reference cycle with the frames of its traceback, garbage for the collector at every failed call). Anything else
    # the binding raises (its own checks, an interrupt) is raised on, after _gpu_call_ended. last: a list whose item 0 is
    # set to the call's outcome list before the binding runs, for the caller's finally (an interrupt can skip everything
    # after the binding).
    outcome = [None, 0, 0, False]
    if last is not None:
        # (item 1: the seconds of the runs before this one, item 2: this one's; item 3: how many runs were begun, which the seconds do not say)
        last[0], last[1], last[2], last[3] = outcome, last[1] + last[2], 0.0, last[3] + 1
    began = _now()
    _in_gpu_calls[id(outcome)] = (outcome, keep)
    try:
        try:
            run(lend, ptr, nbytes, (outcome, keep, _kept_after_lost_work, _in_gpu_calls))
        finally:
            if last is not None:
                last[2] = _now() - began
    except BaseException as e:
        _gpu_call_ended(e, outcome, keep)
        if isinstance(e, RuntimeError) and type(outcome[0]) is str:
            return tuple(outcome)
        raise
    return ('', *outcome[1:])


def _lend_refused_scratch(run, keep, lend, mem, got, last):
    # A block the library refused before it queued anything ("... (GpuTiffScratch) ...": not device memory of the call's
    # CUDA context), whatever the memory's allocator (S3): the block given back, no block for memory of that type on that
    # GPU from now on, and the call made once more with no scratch. got: the call's (error, needed, used)
    err = got[0]
    if not (err and lend.bytes and '(GpuTiffScratch)' in err):
        return got
    _lend_unlendable.add((lend.device, type(mem)))
    try:
        lend.give()
    finally:
        lend.leave()
    lend.mode, lend.key = -1, None
    return _gpu_bound(run, keep, -1, 0, 0, last)


def _lend_start_short(lend, got):
    # Whether a run once more ended with a sized error naming nvCOMP's start, its block (or none) less than it says it needs
    return (got[0] and _START_SHORT in got[0] and _NO_MEMORY.match(got[0]) and not _work_may_run(got[0])
            and (lend.held is None or lend.bytes < got[1]))


def _lent_call(run, mem, kind, nbytes, stream, keep, small, got=None, check_capture=False, recheck=None, variant=()):
    # The slow path of a GPU read or write with lending on (its callers decide lending off and the small calls
    # themselves, inline: see _read_gpu): a call of a kind not known to be small, lent GPU memory for GPU memory mem (a
    # read's first out, or the data) of nbytes on stream (a handle); or a small call that failed (got: its (error,
    # needed, used)), for its run once more. run(lend, ptr, nbytes, book): the binding call. keep: the outs, or the data
    # and its copy. small: the call's key in _lend_small; variant: see _Lend. The library's own error is raised
    # here as a new RuntimeError of its text, after the run once more with what the allocators refused and lent.
    last = [None, 0.0, 0.0, 0]
    lend = None
    settled = False
    # (began: when the read began to ask, None for one that does not; bare: the outcome of a run that went as with CPPTIFF_GPU_LEND=0
    # already, which is not made once more)
    began = bare = None
    # (the count of losses before the binding call whose words a give-back answers, see again; for a small call that
    # failed inline, taken here, after that call returned: a loss on another GPU in the few bytecodes between its return
    # and this count is missed, the same known limit as a pause recorded after the binding returns; a loss on its own GPU
    # is caught by the pause test at the head of the line)
    gen = [_lend_losses[0]]
    try:
        lend = _Lend(mem, kind, nbytes, stream, check_capture, recheck, small, variant)
        if got is None and lend.mode == 0 and kind == 'r' and _lend_vain and _lend_vain_waits(lend):
            got = _gpu_bound(run, keep, -1, 0, 0, last)
            if _short_of_memory(got[0]):
                # (one that fails without memory lent to it asks all the same)
                got, last[1:] = None, [0.0, 0.0, 0]
            else:
                lend.mode = -1
                _lend_unlent.add(lend.device)
        if got is None:
            began = _now() if lend.mode == 0 and kind == 'r' else None
            if lend.mode == 0 and not (_lend_start and _lend_start_waits(lend)):
                lend.admit()
            gen[0] = _lend_losses[0]
            sent = lend.sent()
            if lend.held is None and sent > 0 and sent & 1:
                # (refused: where the library has nothing to ask either, this run is the read's last, by the CPU too)
                lend.aside()
            got = _gpu_bound(run, keep + [lend.held] if lend.held is not None else keep, sent, lend.ptr, lend.bytes, last)
            _lend_learnt(lend, got)
            got = _lend_refused_scratch(run, keep, lend, mem, got, last)
        got = _lend_give_back(run, keep, lend, mem, got, last, gen)
        note, plain = '', False
        if got[0] and lend.mode >= 0 and _NO_MEMORY.match(got[0]) and not _work_may_run(got[0]):
            # (the call got past the library's check of set-aside work: blocks kept after lost work on its GPU go back
            # first, as they may be what holds the device; then once more, in its turn: see "the line"; a small call kept
            # on the slots is lent this time)
            if _lend_kept or _lend_lost:
                _lend_check(mem, lend.device)
            needed = got[1]
            start = _START_SHORT in got[0]
            lend.beside = _lend_start_beside(lend, got[0])
            # (looked up once: another thread's read can end the entry meanwhile)
            e = _lend_start.get(lend.key) if lend.off and not start else None
            if e is not None and needed:
                e.cpu = needed
            if 'MiB free, for its setup' in got[0]:
                # (lend 5 told the library that nothing is cached, which was not asked: the run once more says what is so,
                # and is asked for the setup's give-back where an allocator caches memory)
                lend.off = False
            lend.again(needed)
            gen[0] = _lend_losses[0]
            if start and (lend.held is None or lend.bytes < needed):
                # (an error naming nvCOMP's start, and no block, or one short of what the library said the call needs: the
                # run once more lends nothing, with no scratch at all, as with CPPTIFF_GPU_LEND=0, so that the library's
                # rules for a call that lends nothing decide it (the CPU route where only the start is short, the sized
                # error where the call's buffers do not fit even without it), not its sized error for a lending caller,
                # which asks for a block it cannot have. In any other case the call lends with no block: it then ends as
                # with no scratch, but makes its own buffers rather than grow and keep the library's slots, and frees them
                # at its end (a write's, in the slots, once a call ends alone), which is what lending is for)
                # (a read: the same, but what it needs reported, and those of its kind after it likewise: see _lend_start)
                lend.give()
                got = _lend_start_off(run, keep, lend, mem, got, last)
                plain = not _lend_strict() or _lend_paused(lend.device)
            else:
                sent = lend.sent()
                if lend.held is None and sent > 0 and sent & 1:
                    lend.aside()
                got = _gpu_bound(run, keep + [lend.held] if lend.held is not None else keep, sent, lend.ptr, lend.bytes, last)
                if lend.held is None and sent & _LEND_NOTHING_CACHED:
                    bare = last[0]
                _lend_learnt(lend, got)
                got = _lend_refused_scratch(run, keep, lend, mem, got, last)
                got = _lend_give_back(run, keep, lend, mem, got, last, gen)
                if _lend_start_short(lend, got):
                    # (the same rule where the call made again ends with a sized error naming nvCOMP's start and no block
                    # that holds what it needs now, as when the start is looked at again between its two runs, or other
                    # code took the memory given back meanwhile. First, once a call, what it needs now asked for whole: the
                    # block it held goes back to its allocator, not to the device, where a run with no scratch would find
                    # no more than before; an allocator that refuses gives its cache back to the device. Its wait in the
                    # line is what the call's waits have left of its limit. With CPPTIFF_GPU_STRICT no bigger block: held,
                    # it leaves the device no more room for the start than before, and the call fails for it; the caches
                    # given back to the device instead, if they have not been since it last held a block)
                    if lend.mode >= 0 and _lend_strict():
                        if not lend.gave:
                            lend.seconds, lend.lined = max(0.0, lend.seconds - lend.lined), 0.0
                            lend.again(None, give_back=gen[0])
                            gen[0] = _lend_losses[0]
                    elif lend.mode >= 0:
                        lend.beside = _lend_start_beside(lend, got[0])
                        lend.seconds, lend.lined = max(0.0, lend.seconds - lend.lined), 0.0
                        lend.again(got[1])
                        gen[0] = _lend_losses[0]
                        if lend.held is not None and lend.bytes >= got[1]:
                            got = _gpu_bound(run, keep + [lend.held], lend.sent(), lend.ptr, lend.bytes, last)
                            _lend_learnt(lend, got)
                            got = _lend_refused_scratch(run, keep, lend, mem, got, last)
                            got = _lend_give_back(run, keep, lend, mem, got, last, gen)
                    if _lend_start_short(lend, got):
                        # (once more with no scratch, as with CPPTIFF_GPU_LEND=0)
                        lend.give()
                        got = _lend_start_off(run, keep, lend, mem, got, last)
                        plain = not _lend_strict() or _lend_paused(lend.device)
            if kind == 'r' and not plain and last[0] is not bare and lend.mode >= 0 and _short_of_memory(got[0]) and not _lend_strict():
                # (no room for its smallest part, in buffers of its own or in a block: with no scratch, as with CPPTIFF_GPU_LEND=0,
                # the library reads it on the CPU, which needs no GPU memory. plain: that was its last run already. Its block and its
                # place in the line given back first: it borrows no more)
                lend.give()
                lend.aside()
                got = _gpu_bound(run, keep, -1, 0, 0, last)
            if got[0] and lend.mode >= 0:
                note = lend.note()
        if got[0] and _lend_strict() and _START_WANT in got[0] and not _work_may_run(got[0]):
            got, note2 = _lend_strict_back(run, keep, lend, got, last, gen)
            note = note2 or note
        if kind == 'r' and not plain and lend.mode >= 0 and lend.key is not None and _lend_strict() and _short_of_memory(got[0]):
            # (the same last run with CPPTIFF_GPU_STRICT, where it may be made in smaller parts on the GPU, or ends with the error of such a call)
            lend.give()
            lend.aside()
            got = _gpu_bound(run, keep, -1, 0, 0, last)
            note = note or lend.note()
        if began is not None and lend.key is not None and not _work_may_run(got[0]):
            if lend.held is not None and not got[0]:
                lend.lent = True
                if not _in_gpu_calls:
                    # (beside another call the library frees none of its idle buffers: the next lent read asks for it again)
                    _lend_unlent.discard(lend.device)
            elif lend.held is None and (last[3] > 1 or lend.want and not lend.off):
                _lend_unlent.add(lend.device)
                # (what it did beside other calls may have been a wait for them: not counted as its own work. While lending is paused on that GPU
                # no allocator was asked: nothing was in vain)
                if not _lend_paused(lend.device):
                    _lend_in_vain(lend.key, 0.0 if lend.waited else last[1], max(0.0, _now() - began - last[2]), began)
        # (work that may still run: settled only once its GPU's pause is noted, below, else an interrupt in between left none)
        settled = not got[0] or not _work_may_run(got[0])
        e = _lend_start.get(lend.key) if _lend_start and not got[0] and not (len(got) > _LEND_START_ITEM and got[_LEND_START_ITEM]) else None
        if e is not None and got[1] >= min(_LEND_MIN, e.need // 2):
            # (decoded on the GPU: nvCOMP has started, see _lend_start. Half of what the entry's read needed, as the reads
            # of a kind differ by up to twice in size: with _LEND_MIN alone the entry of a kind that needs less stayed for
            # the life of the process, and the kind was never small again)
            _lend_start.pop(lend.key, None)
        if got[0]:
            if _work_may_run(got[0]):
                if lend.device is not None:
                    _lend_lose(lend.device)
                else:
                    _lend_lose_mem(mem)
                settled = True
                _lend_kept_memory(keep)
            elif (_lend_lost or _lend_kept) and not lend.nested:
                # (a call that failed for another reason with no work left running: the device asked, as after one that
                # worked)
                _lend_check(mem, lend.device)
            raise RuntimeError(got[0] + note)
        if (_lend_lost or _lend_kept) and not lend.nested:
            # (_lend_check looks the device up only when it needs it; not from inside an allocator's work: it frees)
            _lend_check(mem, lend.device)
    finally:
        # (all of it in a function, run once more when an interrupt came in it: Python 3.9 can raise one just before a try whose
        # code is longer than 255 bytes, and as a try ends, so that nothing may follow what must run)
        try:
            _lent_end(lend, last, settled, mem, keep)
        except BaseException:
            _lent_end(lend, last, settled, mem, keep, True)
            raise


def _lent_end(lend, last, settled, mem, keep, again=False):
    # The end of a call of _lent_call: its GPU's lending paused where its work may still run, its block back, and the call out of the
    # line. Run again (again), it does what is left to do
    if lend is None:
        return
    if not settled and not again:
        # (before the try: where an interrupt comes here, all the rest is the second run's, so that the call never leaves the line, and
        # lets the next one ask its allocator for memory, before its GPU is paused)
        _lent_lost(lend, last, mem, keep)
    try:
        if not settled and again:
            # (inside it: whatever is raised here now, the block is kept and the call leaves the line)
            _lent_lost(lend, last, mem, keep)
    finally:
        try:
            lend.give(_outcome_lost(last[0]), _outcome_said(last[0]))
        finally:
            # (first: an interrupt as leave() begins leaves its entries, and it is run again)
            lend.done = True
            if lend.mark is not None:
                del lend.mark[:]
            if lend.lent:
                lend.lent = False
                _lend_vain_over(lend.key)
            try:
                lend.leave()
            finally:
                t = lend.turn
                if t is not None and (lend in t.flying or lend in t.queue):
                    # (an interrupt as leave() was entered, or in it, left the call in the line: out of it now.
                    # "in" a deque that another thread changes cannot raise, as list() of one can, so long as
                    # _Lend has no __eq__ of its own)
                    lend.queued = True
                    lend.leave()


def _lent_lost(lend, last, mem, keep):
    # The lending of a call's GPU paused where its work may still run: an interrupt was raised as a call whose error says so returned,
    # or its outcome was not known yet, as cpp-zarr's wrapper does; the outs or data entered for release only where the library said so
    if _outcome_lost(last[0]):
        if lend.device is not None:
            _lend_lose(lend.device)
        else:
            _lend_lose_mem(mem)
        if _outcome_said(last[0]):
            _lend_kept_memory(keep)


def _lend_start_off(run, keep, lend, mem, got, last):
    # The run once more of a call whose sized error got named nvCOMP's start, with no block that helps: with no scratch at
    # all, as with CPPTIFF_GPU_LEND=0. A read's with lend 5 instead, the same but that it reports what it needs, and those of
    # its kind go so until one that looks finds room (see _lend_start); where the device alone has too little for its CPU
    # route, once more with a block of what that needs, and then with no scratch
    beside = _lend_start_beside(lend, got[0])
    if beside:
        lend.beside, lend.off, lend.mode = 0, True, 1
        lend.aside()
        # (an entry there stays, with its next look: this read was one that looked in vain)
        e = _lend_start.setdefault(lend.key, _LendStart())
        e.need, e.start, e.cpu = got[1], beside, 0
        got = _gpu_bound(run, keep, lend.sent(), 0, 0, last)
        _lend_learnt(lend, got)
        if got[0] and _NO_MEMORY.match(got[0]) and _START_SHORT not in got[0] and not _work_may_run(got[0]):
            e.cpu = got[1]
            lend.seconds, lend.lined = max(0.0, lend.seconds - lend.lined), 0.0
            lend.again(got[1])
            got = _gpu_bound(run, keep + [lend.held] if lend.held is not None else keep, lend.sent(), lend.ptr, lend.bytes, last)
            _lend_learnt(lend, got)
            got = _lend_refused_scratch(run, keep, lend, mem, got, last)
        if not (got[0] and _NO_MEMORY.match(got[0]) and not _work_may_run(got[0])):
            return got
        lend.give()
    # (with STRICT it lends still, with no block, as in _lend_strict_back: the library looks at the start's room again only
    # for a caller that lends, and a call with no scratch failed in the second after its first look, the caches given back
    # to the device by then. Not while lending is paused: its buffers freed at its end would wait for the lost work)
    # (out of the line: it borrows no more)
    lend.aside()
    return _gpu_bound(run, keep, 0 if _lend_strict() and not _lend_paused(lend.device) else -1, 0, 0, last)


def _lend_strict_back(run, keep, lend, got, last, gen):
    # With CPPTIFF_GPU_STRICT, a call that ends in an error for want of nvCOMP's start (got): the library asks for the
    # caches once a start and context, so that every later call failed with GBs idle in its allocator's cache, as did the
    # second of two first calls made together. Where an allocator it borrows from caches something (its own block given
    # back first), the caches go back to the device, in its turn, and it runs once more with no block, once a call. Not
    # while lending is paused (line_up makes no give-back then, and there is no run without one) or the allocator's stream
    # is being captured, and not a nested call (its chain is empty). Returns got and the note for its error
    lend.give()
    if any(_lend_cached_known(m, lend.device) and not lend.capturing(m) for m in lend.chain):
        if lend.seconds is not None:
            lend.seconds, lend.lined = max(0.0, lend.seconds - lend.lined), 0.0
        lend.gave = False
        lend.again(None, give_back=gen[0])
        if lend.gave:
            return _gpu_bound(run, keep, 0, 0, 0, last), lend.note()
    return got, ''


def _lend_give_back(run, keep, lend, mem, got, last, gen):
    # The library's words asking the call to give its allocators' caches back for nvCOMP's start (said once a start and
    # GPU) or for its setup (once a second and GPU): the call made again at once, every time, not counted as its run once
    # more and never seen by its caller; the caches given back first (in its turn, at the head of the line) when the
    # wrapper has not made that give-back for that GPU and start before (the library says the words only while no GPU of
    # the process has work that may still run), else none (the call made again then does that codec's work on the CPU)
    n = 0
    while got[0] and lend.mode >= 0 and _GIVE_BACK in got[0] and not _work_may_run(got[0]) and n < 3:
        n += 1
        m = _GIVE_BACK_KINDS.search(got[0])
        what = (lend.device, m.group(1) if m else '')
        if _lend_kept or _lend_lost:
            _lend_check(mem, lend.device)
        # (a stale pause of another GPU of cpp-tiff's, whose work has ended, taken out first, asking the library, so that
        # it does not keep the give-back from being made)
        for d in {e[0] for e in list(_lend_lost)} - {lend.device}:
            _lend_check(None, d)
        # (a codec's start: once a GPU and process; the setup's (no codec named): once a second and GPU)
        now = _now()
        lend.beside = _lend_start_beside(lend, got[0])
        fresh = what not in _lend_gave_back if m else now - _lend_setup_gave.get(lend.device, -2.0) >= 1.0
        # (no test of _lend_lost here: the library says the words only when it has asked every CUDA context with
        # set-aside work whether that work has ended and none is pending, while an entry of _lend_lost can be stale, a GPU
        # that lost work and was never called again, and would keep every GPU from the give-back)
        # (but none while cpp-zarr's calls in this process have lost work on any GPU, as the library's own check covers
        # any GPU of cpp-tiff's: the call made again then takes the CPU route, see the short second in gpureadtiff.cpp)
        if fresh and not _sibling_lost(None):
            if m:
                _lend_gave_back.add(what)
            else:
                _lend_setup_gave[lend.device] = now
            lend.again(got[1], give_back=gen[0])
        else:
            lend.again(got[1])
        gen[0] = _lend_losses[0]
        # (with lend's mode alone, not bit 4: the give-back just emptied the caches, so the allocators say 0 now, and a
        # call made again with the bit took the CPU route in the short second instead of trying nvCOMP's start)
        got = _gpu_bound(run, keep + [lend.held] if lend.held is not None else keep, lend.mode | lend.unlent(), lend.ptr, lend.bytes, last)
        _lend_learnt(lend, got)
        got = _lend_refused_scratch(run, keep, lend, mem, got, last)
    return got


def _lent_slow_read(reqs, order, threads, handle, outs, nbytes, small, failed, stream):
    # _read_gpu's slow path (see _lent_call). recheck: the wrapper's own stream and capture checks, run again after a
    # wait in line: given no stream, the current stream of each library among the outs; given one, that stream, checked
    # before anything is lent too (one being captured by any thread raises GpuError as the library would, with nothing
    # taken from the capture's pool)
    if stream is None:
        def recheck():
            checked = set()
            for out in outs:
                key = _library_key(out)
                if key is None or key in checked:
                    continue
                checked.add(key)
                refused = _check_current_stream(out, 'read')
                if refused is not None:
                    raise refused
    else:
        device = _lend_device(outs[0])

        def recheck():
            if device is not None:
                _gpu_library_call('the stream given could not be checked',
                                  lambda: _check_named_stream(handle, device, 'read on given'), relaxed=True)
        recheck()

    def run(lend, ptr, nb, book):
        pybind11_read_tiff_gpu(reqs, order, threads, handle, book, lend, ptr, nb)
    _lent_call(run, outs[0], 'r', nbytes, handle, outs, small, failed, stream is not None, recheck)


_nvcomp_looked = False
_nvcomp_failed = False
_nvcomp_lock = threading.Lock()


def _find_nvcomp():
    # nvCOMP from its pip package, for the library to load, found from pip's record of the files it installed
    # (importing the package fails where another package named nvidia hides it, as in NVIDIA's PyTorch
    # containers): the CUDA 12 build first, which the gpu extra installs and which runs on every GPU from Volta
    # on (CUDA 13 builds need a Turing or newer one), then the CUDA 13 one and the older nvidia-nvcomp layout.
    # CPPTIFF_NVCOMP_LIBRARY, when set, comes first.
    # Noted as done only after it: the library looks for nvCOMP once, so a call of another thread that went on while the
    # first was still searching would leave the process without it. One that an exception ended is made once more, in case
    # a signal handler raised it, and then no more.
    # One thread searches while the others wait for it: 8 first calls that all searched at once took 23-69 ms, one 5 ms.
    # They wait 0.2 s at most and then search too, since the lock can stay held: by an interrupt that comes as it is taken
    # or let go, and in a child made by fork() while another thread searched
    global _nvcomp_looked, _nvcomp_failed
    if _nvcomp_looked:
        return
    got = _nvcomp_lock.acquire(timeout=0.2)
    try:
        if _nvcomp_looked:
            return
        try:
            _look_for_nvcomp()
        except Exception:
            _nvcomp_looked, _nvcomp_failed = _nvcomp_failed, True
            raise
        _nvcomp_looked = True
    finally:
        if got:
            _nvcomp_lock.release()


def _look_for_nvcomp():
    if os.environ.get('CPPTIFF_NVCOMP_LIBRARY'):
        return
    from importlib import metadata
    for name in ('nvidia-libnvcomp-cu12', 'nvidia-libnvcomp-cu13', 'nvidia-nvcomp-cu12', 'nvidia-nvcomp-cu13'):
        dist = None
        for spelling in (name, name.replace('-', '_')):
            try:
                dist = metadata.distribution(spelling)
                break
            except metadata.PackageNotFoundError:
                pass
        if dist is None:
            continue
        libs = sorted(str(dist.locate_file(f)) for f in (dist.files or [])
                      if (f.name.startswith('libnvcomp.so') or (f.name.startswith('nvcomp') and f.name.endswith('.dll')))
                      and 'cpu' not in f.name)
        libs = [p for p in libs if os.path.exists(p)]
        if libs:
            pybind11_gpu_set_nvcomp(libs[-1])
            return


def gpu_available():
    """(True, '') when GPU reads and writes can run here: an NVIDIA GPU of compute capability 7.0 (Volta) or newer
    and a driver that works. (False, why) when not. (A call whose memory is on an older GPU fails and says so.)
    This starts CUDA, so a child made by fork() afterwards cannot use the GPU.
    nvCOMP is not needed for True: without it zstd and deflate are done on the CPU, see gpu_nvcomp_version()."""
    _find_nvcomp()
    return pybind11_gpu_available()


def gpu_nvcomp_version():
    """(version, ''), such as ('6.1.0', ''), when GPU reads and writes can use nvCOMP, else (None, why).
    Reasons are: no usable NVIDIA driver, nvCOMP not found, a version other than 5 or 6, functions missing, turned off by
    CPPTIFF_NVCOMP=0, a child made by fork() after its parent used CUDA, or a build for CUDA 13 (nvidia-libnvcomp-cu13)
    that does not run on device 0 (it needs compute capability 7.5, Turing) or under the driver.
    This finds and loads nvCOMP as a read of a zstd file would (the gpu extra's package, or CPPTIFF_NVCOMP_LIBRARY), and
    starts CUDA (see gpu_available()). It is tried once: the answer stays the same for the process.
    Without nvCOMP GPU reads and writes still work, but zstd and deflate are done on the CPU, often much more slowly; the
    first such call says so once on stderr. CPPTIFF_GPU_STRICT=1 makes such calls fail instead, and also zstd writes that
    the GPU has too little memory to compress, and reads that have no room there even in small parts. Calls that go to the
    CPU for other reasons, such as damaged data, still do."""
    _find_nvcomp()
    return pybind11_gpu_nvcomp_version()


def gpu_release_buffers():
    """Free the GPU memory and pinned host memory that this process's GPU reads and writes keep for the next call,
    which can be several GB after big zstd writes. (A read that found the GPU short of memory has kept no GPU buffers, nor
    have calls that borrowed with CPPTIFF_GPU_LEND=1.)
    - The next GPU read or write makes new buffers, which can wait for seconds beside another process that frees and
      allocates much GPU memory: do not call this in a loop, unless your own code runs out of GPU memory after a read (then
      after each read; CPPTIFF_GPU_LEND=1 helps there too).
    - While another GPU read or write is under way in another thread, this frees nothing and returns at once. A call that
      starts while it frees waits for it.
    - On a GPU where the work of a timed-out call may still run (GpuError.work_may_still_run), it leaves the buffers, and
      the arrays kept for that call, as they are. It frees the buffers of the other GPUs.
    A call short of GPU memory frees the library's idle buffers by itself."""
    pybind11_gpu_release_buffers()


def _cupy_empty_on(cupy, stream, shape, dtype, order):
    # cupy.empty, with stream (a read's stream= given: a CuPy or PyTorch stream, or a handle) current if one is given, so
    # that a stream-ordered pool (CuPy's MemoryAsyncPool) allocates on the read's stream. In the context of the stream that the read goes
    # on: a read into memory of another one fails with "invalid resource handle", as with a stream of the GPU's primary context beside
    # one of the program's own that is current
    # (not for a stream of another GPU than the current, nor where no context is current)
    inside = _stream_context(_stream_handle(cupy.cuda.get_current_stream() if stream is None else stream))
    if inside and (_cuda_context(cupy) in (0, inside) or _cupy_on(cupy, None, None, _driver_context, inside)[1] != cupy.cuda.Device().id):
        inside = 0

    def empty():
        try:
            return cupy.empty(shape, dtype=dtype, order=order)
        except Exception as e:
            # (CuPy's OutOfMemoryError is a MemoryError; a refusal by the driver says so only in its text)
            if not isinstance(e, MemoryError) and 'out of memory' not in str(e).lower():
                raise
        # (no memory for it, CuPy's own cache emptied already: the buffers this library keeps between calls given back, which does
        # nothing while another call is under way, and once more. A second refusal is CuPy's own error)
        pybind11_gpu_release_buffers()
        return cupy.empty(shape, dtype=dtype, order=order)

    if stream is None:
        return _cupy_on(cupy, None, None, empty, inside) if inside else empty()
    if isinstance(stream, cupy.cuda.Stream):
        on = stream
    else:
        h = _stream_handle(stream)
        on = cupy.cuda.Stream.null if h in (0, 1) else cupy.cuda.Stream.ptds if h == 2 else _cupy_external_stream(cupy, h)
    return _cupy_on(cupy, None, on, empty, inside)


# ---- A read with too little GPU memory borrows what PyTorch or CuPy has idle, in the middle of its call (CPPTIFF_GPU_LEND not set)
# (The rule is cpp-zarr's too, whose wrapper has these functions by the same names. CPPTIFF_GPU_LEND=1 has the rules above instead, 0 none.) A read
# goes with the library's own buffers, as with 0, unless the library finds, before it changes or queues anything on the GPU, that the read's parts have
# too little room, and that lent memory would make it faster (GpuTiffScratch's point 15). Then it asks, on a thread of its own (_idle_lend), goes
# on in what it gets, or as with 0, and gives it back before it returns (_idle_back). What is lent is an idle piece of PyTorch's allocator,
# for a tensor, or of CuPy's pool, for a CuPy array: they are never made to ask the device for memory or to empty their cache (but with
# PyTorch's cache switched off, which cannot be seen beforehand: that request goes back at once, see from_torch). A block
# cut from an idle piece leaves the piece as it was once it is back, so that only an allocation made during the call could
# miss it. None is where no other thread of the process can make one (_idle_alone): the calling thread waits in the library, where it
# runs no Python, no signal handler of the program's either. Where there are other Python threads, none runs while the block is out: one more thread of
# the library's, the keeper, has Python's lock (the GIL) from a look at where each of them waits until the block is back (hold in lender.h). It lends only for
# a part whose bytes have been read from storage, and only for as long as that saves the read more than it costs those threads (threads_at_rest.h).
# And after the call the library's own buffers are those it would have with 0.
# So a program has no allocation refused that it would have with 0. (C++ threads that allocate on the GPU by themselves cannot be seen:
# README says so.) How often a read asks that found nothing is the library's: it pauses by itself.
# On the library's threads nothing here runs code of the program's: no output is asked for anything there, no allocator or handler that is not
# known by its class alone, no garbage collection starts, and with an audit hook in the program nobody is asked at all. Such code may wait for the
# calling thread, which waits for the answer.
# (the libraries whose idle memory is borrowed so: for an output of another one a short read goes as with 0. An allocator's place here is
# its kind for the library, by which looks in vain pause)
_IDLE_FROM = ('torch', 'cupy')
_IDLE_NAMES = {'torch': 'PyTorch', 'cupy': 'CuPy'}
# (errors of a question that say that an allocator's functions, or what they return, are not as this wrapper knows them)
_IDLE_NOT_KNOWN = (TypeError, AttributeError, NameError, LookupError)
# (the first versions that are asked, and whether those loaded are)
_IDLE_SINCE = {'torch': (2, 3), 'cupy': (13, 0)}
_idle_known = {}
_idle_kinds = []
# (CPPTIFF_GPU_LEND not set and the library's switch on: set by _lend_env)
_idle_on = False
# (whether CPPTIFF_GPU_PROFILE is on: a read short of memory that asked then says what it borrowed, or why nothing)
_idle_told = False
# (where Python's threads may stand, for the keeper's look at them: imported by _lend_env, only where reads borrow)
_threads_at_rest = None
# The allocators and GPUs, (module, device), where a block came from elsewhere than an idle piece, or none came: no borrowing there any more (_idle_switch_off)
_idle_off = {}
# The same, where an allocator's functions are not as this wrapper knows them, as after an update (_idle_shut_off)
_idle_shut = {}
# (what there is to say once the call has returned: a line on stderr, or, in a tuple, a warning)
_idle_notes = []
# (of a forked child: the threads of its parent's that Python counts, see _lend_forked)
_idle_gone = 0
# The threads that never allocate GPU memory, nor run the program's own code, by their class
_IDLE_THREADS = {('tqdm._monitor', 'TMonitor'), ('tensorboard.summary.writer.event_file_writer', '_AsyncWriterThread')}
# (what a thread of a ThreadPoolExecutor runs between two pieces of work)
_POOL_WAITS = getattr(getattr(sys.modules['concurrent.futures.thread'], '_worker', None), '__code__', None)
# What runs the program's Python code in a way that cannot be seen beforehand: Qt's threads, between two events, and greenlets. (A keeper keeps them out)
_IDLE_UNSEEN = ('PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'gevent', 'eventlet')
# (a question's states and reasons: GpuTiffScratch's; and where the binding's outcome has what became of it)
_IDLE_UNUSED, _IDLE_AGAIN, _IDLE_MAY_RUN = 2, 4, 5
# (and the reason OthersRun)
_IDLE_OTHERS = 13
_IDLE_NO_USE = (1, 2)   # (OtherContext, NotGpuMemory: no block of that allocator will do for such an output. After another one the library pauses by itself)
_IDLE_ASKED = 4
# Beside other Python threads: one block is out for less than this (milliseconds), by the library's forecast, as they stand still meanwhile. A forecast is no
# promise: one that is wrong is ended after 2 s by lender.h (limitMs), and then no read of the process keeps other threads from running any more.
# A longer read that borrows for one part after the other (at most 64 MiB each) asks for each of them. This bounds each loan, and threads_at_rest.h's rule their
# sum: a loan must be shorter than the time that it saves its part, less what the other threads had to do lately in the time of a whole read, and less what
# the question takes. Between two loans they can run: the block is back, and the next part's bytes are read from storage, before the next question
_IDLE_KEPT_MS = 200
# By device, the smallest size that a keeper did not find in CuPy's pool, which says only how much it holds in all: (bytes, how much it held idle then, until
# when that is believed). For ten minutes: the library's pause after such a miss is a minute at most, and one that lasts as long would end in the next miss
# (Several threads can write it at once, with no lock: each entry is one tuple of numbers, put in and read whole under the GIL, and nothing is lent without the GIL)
_IDLE_MISSED_SECONDS = 600
_idle_missed = {}
# (whether that is still done: not once a read has kept the GIL for those 2 s)
_idle_keeps = True
# (whether a question, or the giving back of a block, took longer than a second: then no read of this process borrows any more)
_idle_given_up = False
# (the reasons of a read that would borrow once it has read its part, and of one for which it is not worth it now; and what a keeper's go answers besides
# an offer's number: see hold in lender.h)
_IDLE_UNREAD = 'a piece fits, but beside other threads only a part that has been read borrows'
_IDLE_OTHERS_RUN = 'not worth asking now: borrowing would save less than it costs the program (its other threads, or the question itself)'
_IDLE_GO = {-1: 'another thread runs, or waits in a way that is not known', -2: 'another thread used GPU memory meanwhile', -3: '',
            -4: 'another thread ran as the piece was taken', -5: 'a read had to wait too long before'}
# (what a block of an idle piece changes in PyTorch's counts, and what it does not, by how much)
_IDLE_TORCH_COUNTS = ((('num_alloc_retries',), 0), (('num_ooms',), 0), (('segment', 'all', 'allocated'), 0), (('segment', 'all', 'freed'), 0),
                      (('allocation', 'all', 'allocated'), 1), (('allocation', 'all', 'freed'), 0))
# (code objects of the program's functions in which threads were found to stand, for _threads_at_rest.learn)
_idle_strange = []
_IDLE_OWN_POOL = "PyTorch's requests go to a memory pool of the program's own"
# (for _idle_other_pool: a function that says how many references PyTorch's class MemPoolContext has, a weak one to that class, and their number when they were last seen to be PyTorch's own alone)
_idle_pools = types.SimpleNamespace(refs=None, of=None, free=None)
# Whether reads off the main thread borrow. While the main thread waits in the library no pending call and no signal handler can run, and Python cannot
# begin to end; beside a read of another thread it can: the library's thread then waits for the GIL for good, and the read with it
_IDLE_OFF_MAIN = False


def _idle_alone(caller):
    # Whether no code of the program's is seen that can run, and so ask for GPU memory, while a block is out: (why not, or '', whether a keeper can keep it from
    # running, what lender.h's alone is to look at the harmless threads with, or None). On the library's thread, before anything else; caller: the thread
    # that made the read, which waits in the library
    # (sys._current_frames: every thread that runs Python code, those that C++ code started too; _thread._count: those that
    # Python started, without the threading module too, but the main one. Where the two differ, a thread of C++ code runs a
    # callback, or a thread starts or ends. threading._active read as it is, not with threading.enumerate, whose lock an
    # interrupt can leave held, and from which a debugger hides its threads; by its keys, as a thread's ident can be code of a class of the
    # program's. The frames are asked for only where no other thread of Python's is left but the harmless ones)
    # (A program's own promise that its other threads allocate no GPU memory would be asked here)
    # (_idle_gone: a forked child has none of its parent's threads, but Python counts them for good. Should it be wrong, the two numbers differ)
    # (a tool of sys.monitoring runs at every line of this file on every thread. A trace or profile function, and a signal handler, are the
    # calling thread's, and none of them runs before the library returns)
    watched = getattr(sys, 'monitoring', None)
    if watched is not None and any(map(watched.get_tool, range(6))):
        return 'a tool of sys.monitoring is in use, as of a debugger or a profiler', False, None
    n, ours, quiet = _thread._count() - _idle_gone, (), ()
    if n:
        # (ours: the threads of read_tiff_batch's pools, but while a batch runs, whose requests run code of the program's there)
        pid, active = os.getpid() if not _batches_open else None, list(threading._active.items())
        ours = tuple([i for i, _ in active if (pid, i) in _pool_threads])
        quiet = tuple([i for i, t in active if (type(t).__module__, type(t).__qualname__) in _IDLE_THREADS])
        n -= len(ours)
    if n > len(quiet):
        n -= len(quiet)
        return f"{n} other thread{'s' if n > 1 else ''} running", _idle_keeps, None
    # (those of the pools idle where they wait for work, not in one of the program's requests)
    seen = pybind11_gpu_others(sys._current_frames, caller, quiet, ours, _POOL_WAITS)
    if seen == -1:
        return 'a thread of a batch read into host memory still runs', _idle_keeps, None
    if seen != n:
        return 'a thread that Python did not start runs Python code, or one is starting or ending', _idle_keeps, None
    for name in _IDLE_UNSEEN:
        if name in sys.modules:
            return f'{name} is loaded, whose work cannot be seen beforehand', _idle_keeps, None
    # (the harmless ones by where they stand: a collection that runs one's finalizer of the program's can be under way there)
    question = _threads_at_rest.question(caller, _idle_gone) if ours or quiet else None
    if question is None and (ours or quiet):
        return "a signal handler is no function of Python's", False, None
    return '', _idle_keeps, question


def _idle_say(text):
    # (a line on stderr, which a program can have closed or replaced, or whose disk can be full, none of which makes a read fail:
    # never while a block is out)
    try:
        if sys.stderr is not None:
            print(text, file=sys.stderr, flush=True)
    except TimeoutError:
        # (an alarm of the program's: a write to stderr does not end so)
        raise
    except Exception:
        pass


def _idle_warn(text):
    # (a warning at the program's line that made the call. Where warnings are errors it is none: the read is done)
    try:
        f, n = sys._getframe(), 1
        while f.f_back is not None and f.f_globals is globals():
            f, n = f.f_back, n + 1
        warnings.warn(text, RuntimeWarning, stacklevel=n)
    except TimeoutError:
        raise
    except Exception:
        pass


def _idle_shut_off(module, device, error):
    # No more borrowing from this allocator on this GPU in this process, warned of once
    if (module, device) not in _idle_shut:
        _idle_shut[module, device] = True
        _idle_notes.append((f'cpp-tiff: borrowing idle GPU memory from {_IDLE_NAMES[module]} on GPU {device} failed ({error}) and is off for this '
                            'process; reads go on without it.',))


def _idle_switch_off(module, device):
    # A request that an idle piece should have served was not: no more there, and said once
    if (module, device) not in _idle_off:
        _idle_off[module, device] = True
        _idle_notes.append(f'cpp-tiff: reads on GPU {device} no longer borrow idle memory from {_IDLE_NAMES[module]}, whose allocator did not hand out an '
                           "idle piece as expected. They go on with the library's own buffers, with the same values. (Said once.)")


# (each list of callbacks of torch.cuda._gpu_trace, by that module)
_idle_traces = {}


def _idle_traced():
    # Whether a function of the program's, or of PyTorch's CUDA sanitizer, follows what PyTorch does on the GPU: it would run on the thread that asks
    trace = sys.modules.get('torch.cuda._gpu_trace')
    if trace is None:
        return False
    lists = _idle_traces.get(trace)
    if lists is None:
        lists = _idle_traces[trace] = [v for v in list(vars(trace).values()) if hasattr(v, 'callback_list')]
    return any([v.callback_list for v in lists])


_gil_enabled, _idle_unlocked = getattr(sys, '_is_gil_enabled', None), []


def _idle_lender(mem, given):
    # Who lends a read into mem idle memory in the middle of its call: (lend, back, kind) for the binding; None: nobody. On the calling
    # thread, before every read: what belongs to that thread and cannot change while it waits in the library, in about a microsecond. The rest is asked
    # by _idle_lend, once the read is short. given: a stream was given, so that the thread's current one has not been looked at
    if _gil_enabled is not None and not _gil_enabled():
        # (a free-threaded Python told to stay so, PYTHON_GIL=0: whether other threads are at rest cannot be seen, and lender.h counts under the GIL. No lender at
        # all then, not one that says why either)
        if _idle_told and not _idle_unlocked:
            _idle_unlocked.append(True)
            _idle_say('cpp-tiff: GPU reads borrow no idle memory, as this Python runs without the GIL (PYTHON_GIL=0 or -X gil=0). (Said once.)')
        return None
    module = type(mem).__module__.split('.')[0]
    if module not in _IDLE_FROM:
        why = f"memory is borrowed only for outputs of {' and '.join(_IDLE_FROM)}, and this one is {module}'s"
    elif not (_idle_known[module] if module in _idle_known else _idle_knows(module)):
        why = f"memory is borrowed from {_IDLE_NAMES[module]} {'.'.join(map(str, _IDLE_SINCE[module]))} on"
    elif not _IDLE_OFF_MAIN and threading.get_ident() != threading.main_thread().ident:
        why = 'the read was not made on the main thread'
    elif _idle_given_up or pybind11_gpu_audited():
        why = 'a question took too long before' if _idle_given_up else "the program has an audit hook (sys.addaudithook), which would run on the library's threads"
    elif _idle_shut and (module, _lend_device(mem)) in _idle_shut:
        why = f'borrowing from {_IDLE_NAMES[module]} is off for this process'
    elif _lend_lost or _lend_kept or _sibling_lost(None) or _lend_inside and _lend_nested():
        why = 'work of an earlier call may still run on the GPU, or the read was made inside an allocator'
    elif _lend_unlendable and (_lend_device(mem), type(mem)) in _lend_unlendable:
        why = 'the library did not take a block for such an output before'
    else:
        try:
            # (a hook inside backward(), whose C++ threads go on meanwhile)
            torch = sys.modules.get('torch')
            if torch is not None and torch._C._current_autograd_node() is not None:
                why = 'the read was made inside backward()'
            elif module == 'torch' and _idle_traced():
                why = "a callback follows PyTorch's work (torch.cuda._gpu_trace)"
            elif module == 'torch' and 'torch._inductor.cudagraph_trees' in sys.modules and _idle_compiled():
                why = "PyTorch's requests go to a memory pool of a compiled graph's"
            elif given and _lend_captures(module, _lend_device(mem)):
                why = 'a CUDA graph is being captured'
            else:
                return _IDLE_LENDERS[module]
        except Exception as e:
            # (an exception of the program's own signal handler is the caller's)
            if not _lend_refusal(e):
                raise
            # (an answer to the library's question, which a read with room does not get)
            return functools.partial(_idle_failed, module, e.with_traceback(None)), _idle_back, _IDLE_FROM.index(module)
    # (said only of a read that asks)
    return (functools.partial(_idle_refused, why), _idle_back, 0) if _idle_told else None


def _idle_knows(module):
    # Whether the library's version is one that is asked
    text = re.match(r'(\d+)\.(\d+)', str(getattr(sys.modules.get(module), '__version__', '')))
    _idle_known[module] = text is not None and tuple(map(int, text.groups())) >= _IDLE_SINCE[module]
    return _idle_known[module]


def _idle_kind():
    # The driver's cuPointerGetAttribute, for _idle_managed's question, called with the GIL kept; None without a driver. Made once: each ctypes.PyDLL leaves a class in a cycle
    if not _idle_kinds:
        ctypes, driver = _loaded('ctypes'), _gpu_driver()
        if driver is None:
            return None
        kind = ctypes.PyDLL(None, handle=driver._handle).cuPointerGetAttribute
        kind.argtypes = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
        _idle_kinds.append(kind)
    return _idle_kinds[0]


def _idle_managed(ptr):
    # Whether a block that CuPy's pool gave is managed memory (a pool on malloc_managed), whose idle bytes are no room on the GPU
    # and which the library cannot tell from the GPU's own, or the driver cannot say. Asked for every block: a program can change its
    # allocator as it runs, and CuPy does not say what a pool takes its memory from
    ctypes, driver = _loaded('ctypes'), _gpu_driver()
    managed = ctypes.c_uint()
    # (CU_POINTER_ATTRIBUTE_IS_MANAGED, 8)
    return driver is None or driver.cuPointerGetAttribute(ctypes.byref(managed), 8, ctypes.c_uint64(ptr)) != 0 or managed.value != 0


class _IdleMiss(Exception):
    # (raised by _idle_hook inside CuPy's pool)
    pass


_idle_hooks = []


def _idle_hook(cupy):
    # A hook that ends a request of CuPy's pool that finds no idle piece before the pool asks the device: hooks are a thread's
    # own, here the library's, and the pool, told by an exception that is not the driver's, neither frees nor collects anything
    if not _idle_hooks:
        class NoNewMemory(cupy.cuda.MemoryHook):
            name = 'cpp-tiff: idle memory only'

            def alloc_preprocess(self, **kwargs):
                raise _IdleMiss()
            # (called for every request, with keywords: by a function in C, so that a keeper's take runs no line of Python)
            malloc_preprocess = malloc_postprocess = free_preprocess = free_postprocess = dict
        _idle_hooks.append(NoNewMemory)
    return _idle_hooks[0]()


_lend_hooks = []


def _lend_cupy_limit(device):
    # The most that CuPy's pool may hold on device (set_limit), 0: no limit
    cupy = _loaded('cupy')
    return _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.get_limit())


def _lend_idle_hook():
    # The same for a request that _Lend.take_held makes on the call's own thread: it ends such a request alone, by the frames that made it (CuPy's own code
    # is in none), so that what a signal handler asks for meanwhile is served, of any size, and a hook which an interrupt left registered does nothing to
    # the program's requests and holds nothing of the call's (its name its own, else CuPy refuses the next one)
    if not _lend_hooks:
        class NoNewBlock(_loaded('cupy').cuda.MemoryHook):
            def __init__(self):
                self.name = f'cpp-tiff: idle memory only, {id(self)}'

            def alloc_preprocess(self, **kwargs):
                f = sys._getframe(1)
                while f is not None and f.f_globals is globals():
                    if f.f_code is _Lend.take_held.__code__:
                        raise _IdleMiss()
                    f = f.f_back
        _lend_hooks.append(NoNewBlock)
    return _lend_hooks[0]()


def _idle_pool_refs(torch):
    # How many references PyTorch's class MemPoolContext has, by a function in C that is made once, so that it counts the same wherever it is called; None: PyTorch
    # has no such class (before 2.5, and since 2.8). It keeps only a weak reference: cpp-zarr asks the same way, and in a program with both each would take the other's for one of the
    # program's own. (Once the class has gone it counts None's, where a function that ends there would end the keeper's question)
    if '_MemPoolContext' not in torch._C.__dict__:
        return None
    if _idle_pools.refs is None:
        _idle_pools.of = weakref.ref(torch.cuda.memory.MemPoolContext)
        _idle_pools.refs = map(sys.getrefcount, iter(_idle_pools.of, ...)).__next__
    return _idle_pools.refs


def _idle_pool_alone(torch, refs):
    # How many references that class has, if they are PyTorch's own alone, so that there is no object of it; None: there are others. PyTorch has it in its __mro__, by name in two modules, and
    # in descriptors and methods of its own; each of these places is counted once, by what it tells the garbage collector it holds. refs() itself holds as many as it says of
    # an object that is nowhere else. It takes microseconds. The number is taken last, so that a pool that opens meanwhile is in it; and no local variable
    # has the class: a trace function would have one more reference to it
    memory = torch.cuda.memory
    own = [memory.MemPoolContext.__mro__, vars(torch.cuda), vars(memory)]
    for x in list(vars(memory.MemPoolContext).values()):
        if type(x) is types.GetSetDescriptorType:
            own.append(x)
        elif type(x) is types.FunctionType:
            own.extend(x.__closure__ or ())
    own = {id(x): x for x in own}.values()
    known = sum(map(operator.is_, itertools.chain.from_iterable(map(gc.get_referents, own)), itertools.repeat(memory.MemPoolContext)))
    known += map(sys.getrefcount, iter(object, ...)).__next__()
    n = refs()
    return n if n == known else None


def _idle_other_pool(torch):
    # Whether PyTorch sends this process's requests to a memory pool of the program's own, as far as can be told: from 2.5 to 2.7 it does so with every thread's while one
    # thread is inside torch.cuda.use_mem_pool (since 2.8 with that thread's alone, while the library's makes the read's request). It says so on that thread only, but
    # use_mem_pool holds an object of the class MemPoolContext until it ends, and each object holds its class: while the class has no references but PyTorch's own there is
    # none. Where the program has the class by a name of its own, or a class made from it, that never shows, and nothing is borrowed. (Not asked: active_pool(), on the
    # calling thread. Where that thread's pool has gone, which PyTorch does not know, its binding would end it a second time. The graphs of torch.compile have pools too:
    # _idle_compiled)
    refs = _idle_pool_refs(torch)
    if refs is None:
        return False
    if 't' in getattr(sys, 'abiflags', '') or _idle_pools.of() is not torch.cuda.memory.MemPoolContext:
        # (a free-threaded Python's references to a class are not exact; another class in its place, as after a reload: an open pool of the old one's would not be seen)
        return True
    n = refs()
    if n != _idle_pools.free:
        _idle_pools.free = None
        _idle_pools.free = _idle_pool_alone(torch, refs)
    return _idle_pools.free is None


def _idle_compiled():
    # Whether a graph of torch.compile made the read, which runs what it compiled with a memory pool of its own. On the calling thread
    f = sys._getframe()
    while f is not None and f.f_globals.get('__name__') != 'torch._inductor.cudagraph_trees':
        f = f.f_back
    return f is not None


def _idle_pieces(segments, device, stream, expandable):
    # (address, bytes) of the pieces that PyTorch's allocator holds idle on device for work on stream, those of CUDA graphs'
    # and the program's own pools aside. segments: of its snapshot; expandable: whether it uses pieces of expandable segments
    got = []
    for s in segments:
        if (s['device'] != device or s['segment_type'] != 'large' or (s['stream'] ^ stream) & (2 ** 64 - 1) or
                tuple(s.get('segment_pool_id', (0, 0))) != (0, 0) or s.get('is_expandable') and not expandable):
            continue
        at = s['address']
        for b in s['blocks']:
            if b['state'] == 'inactive':
                got.append((at, b['size']))
            at += b['size']
    return got


def _idle_apart(context, device, caller):
    # Whether a read borrows nothing for its CUDA context: it goes on in another one than the device's primary one (context), or such a one of that
    # device is current on the calling thread (caller; 0: none). The library waits for the stream of the read's context alone, while the
    # program's work may be on another one's, where a kernel may still use an array that it has just freed, which is the block that the read would
    # get. (Also with the output in the context that is current: that kernel may have been queued while the primary one was)
    primary = _primary_context(device)
    if (context or primary) != primary:
        return True
    if caller in (0, primary):
        return False
    ctypes, driver, here = _loaded('ctypes'), _gpu_driver(), _driver_context()[0]
    on = ctypes.c_int(-1)
    try:
        # (one that cannot be asked, as a context that is gone, is taken for the program's own)
        return bool(driver.cuCtxSetCurrent(ctypes.c_void_p(caller)) or driver.cuCtxGetDevice(ctypes.byref(on))) or on.value == device
    finally:
        driver.cuCtxSetCurrent(ctypes.c_void_p(here))


def _idle_in(context, f, *args):
    # f(*args) on a thread of the library's, with CUDA context current (0: as it is), then what was current before. (No interrupt comes on such a thread)
    ctypes, driver, before = _loaded('ctypes'), _gpu_driver(), _driver_context()[0]
    if context in (0, before):
        return f(*args)
    if driver is None or driver.cuCtxSetCurrent(ctypes.c_void_p(context)):
        raise RuntimeError("the output's CUDA context cannot be made current")
    try:
        return f(*args)
    finally:
        driver.cuCtxSetCurrent(ctypes.c_void_p(before))


class _Idle:
    # The block of one read: taken with take, or by a keeper with keep_torch or keep_cupy, given back with give. module: whose allocator is asked; stream,
    # context: the read's; code: what a keeper's go answered
    __slots__ = ('module', 'device', 'stream', 'context', 'grant', 'held', 'ptr', 'bytes', 'code')

    def __init__(self, module, stream, context):
        self.module, self.device, self.stream, self.context = module, _driver_context()[1], 0 if stream == 1 else stream, context
        self.grant, self.held, self.ptr, self.bytes, self.code = [], None, 0, 0, 0

    def take(self, sizes, caller, callerContext, rest, look, why):
        # The first of sizes, whole pages of 2 MiB, that an idle piece holds, taken: 0 and '', or 1 and '', ...; or None and why none. Beside other threads (why:
        # _idle_alone's): None and None, a keeper is to take it; or, where parts of the read are still to be read from storage (rest), None and _IDLE_UNREAD, with
        # how many bytes the piece has in self.bytes. look: only whether there is a piece, and where
        name = _IDLE_NAMES[self.module]
        if (self.module, self.device) in _idle_off:
            return None, f'{name} did not hand out an idle piece before'
        if _lend_lost or _sibling_lost(None):
            # (beside other threads a call of theirs may have lost it since _idle_lender looked. Neither takes a lock or waits)
            return None, 'work of an earlier call may still run on the GPU'
        if self.module == 'cupy' and self.stream:
            # (the pool keeps idle memory by the stream's handle, and CuPy destroys a stream without a wait: a new one can get the handle
            # of one whose work still uses that memory. And the per-thread default stream, 2, is another one on this thread)
            return None, "the read is on a stream other than CuPy's default one"
        if _idle_apart(self.context, self.device, callerContext):
            return None, "the output is not in the GPU's primary CUDA context, or a context of the program's own is current"
        if not _lend_standard_allocator(self.module):
            return None, f"{name}'s allocator is not its own"
        if _lend_stream_captured(self.stream, self.device):
            return None, 'a CUDA graph is being captured'
        if why and not rest:
            return None, None
        # (beside other threads: whether a piece is there is all that is asked before the part has been read)
        which, no = (self.from_torch if self.module == 'torch' else self.from_cupy)(name, sizes, look, bool(why))
        return (which, no) if which is None or not why else (None, _IDLE_UNREAD)

    def torch_choice(self, torch, name, sizes):
        # Which of sizes PyTorch's allocator would serve from an idle piece, or None; why none; its idle pieces, and its segments
        # The allocator serves a request from the smallest idle piece of its stream that holds it, so a request that the
        # largest holds is served from one (get_free_block, PyTorch 2.4 to 2.16), but with the two settings below. The block
        # is looked up in the pieces all the same
        if torch._C._cuda_isHistoryEnabled():
            return None, 'PyTorch is recording its memory history', (), None
        if _idle_traced():
            # (once more: another thread can have added one since _idle_lender looked)
            return None, "a callback follows PyTorch's work (torch.cuda._gpu_trace)", (), None
        if _idle_other_pool(torch):
            return None, _IDLE_OWN_POOL, (), None
        # (what it holds at most: two numbers, where a snapshot of many pieces takes milliseconds)
        now = torch._C._cuda_memoryStats(self.device)
        most = now['reserved_bytes']['all']['current'] - now['allocated_bytes']['all']['current']
        if most < min(sizes):
            return None, f'{name} holds {max(most, 0) >> 20} MiB idle, and less than {min(sizes) >> 20} is not worth borrowing', (), None
        # (memory_snapshot's segments, with the settings in force, which a program can change as it runs)
        snap = torch.cuda.memory._snapshot()
        now = snap.get('allocator_settings')
        if (any(w in os.environ.get(v, '') for v in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')
                for w in ('max_split_size_mb', 'roundup_power2_divisions')) if now is None else
                0 <= now['max_split_size'] < 1 << 62 or any(now['roundup_power2_divisions'].values())):
            return None, "PyTorch's allocator has max_split_size_mb or roundup_power2_divisions set", (), None
        pieces = _idle_pieces(snap['segments'], self.device, self.stream, now is None or now['expandable_segments'])
        largest = max((b for _, b in pieces), default=0)
        which = next((i for i, n in enumerate(sizes) if n <= largest), None)
        if which is None:
            return None, f"{name}'s largest idle piece has {largest >> 20} MiB, and less than {min(sizes) >> 20} is not worth borrowing", (), None
        return which, '', pieces, snap

    def from_torch(self, name, sizes, look, beside):
        torch = _loaded('torch')
        which, why, pieces, snap = self.torch_choice(torch, name, sizes)
        if which is None:
            return None, why
        n, ptr, refused = sizes[which], 0, ''
        if look or beside:
            # (beside: all that the largest one has, by which the library cuts the parts that it asks for next)
            self.ptr, self.bytes = self.torch_at(pieces, n), max([b for _, b in pieces]) if beside else n
            return which, ''
        try:
            # (since 2.8 use_mem_pool sends the requests of the thread that opened it to the program's pool, where no idle
            # piece may be: this thread's go to the allocator's own)
            self.held, ptr = _lend_alloc('torch', n, self.device, self.stream, self.grant)
        except _IDLE_NOT_KNOWN:
            raise
        except Exception as e:
            refused = f' ({type(e).__name__})'

        def segments(snap):
            return {(s['device'], s['address'], s['total_size']) for s in snap['segments']}
        # (from elsewhere than a piece that was idle: where the device was asked, or a cache emptied, a segment came or went. Else
        # it is of idle memory all the same: beside a piece, memory that another stream had used has come back meanwhile)
        if not any(a <= ptr and ptr + n <= a + b for a, b in pieces):
            held = segments(torch.cuda.memory._snapshot())
            if held != segments(snap):
                self.put_back()
                _idle_switch_off(self.module, self.device)
                return None, f'{name} did not hand out an idle piece{refused}'
            # (refused, or memory of no segment, and the cache untouched: as after caching_allocator_enable(False), which sends
            # requests past the cache to the device and which PyTorch cannot be asked about. The program can turn it on again, so
            # each look asks the device once, at the pauses that any look in vain has, and gives back what it got)
            if not ptr or not any(a <= ptr and ptr + n <= a + b for _, a, b in held):
                self.put_back()
                return None, f'{name} handed out no idle piece{refused}, as with its cache switched off'
        self.ptr, self.bytes = ptr, n
        return which, ''

    def torch_at(self, pieces, n):
        # Where n bytes come from: the smallest piece that holds them, the first of several
        return min([(b, a) for a, b in pieces if b >= n])[1]

    def keep_torch(self, name, sizes, caller, look, resting, go):
        # As from_torch, by a keeper's go. The request is made as the program's own are, on the stream that is current: the function of _lend_alloc lets the
        # GIL go. PyTorch counts its requests: what go compares says whether another one came between, or a pool of the program's own was opened (_idle_other_pool; both
        # asked by functions in C alone)
        torch = _loaded('torch')
        stats, refs, inside = functools.partial(torch._C._cuda_memoryStats, self.device), _idle_pool_refs(torch), ()
        if refs is not None:
            stats, inside = map(dict, map(zip, itertools.repeat(('stats', 'pools')), zip(iter(stats, None), iter(refs, None)))).__next__, ('stats',)
        before = stats()
        which, why, pieces, _ = self.torch_choice(torch, name, sizes)
        if which is None:
            return None, why
        if refs is not None and before['pools'] != _idle_pools.free:
            # (a pool was open as the numbers were taken, and has been left since: another one could open, and the numbers agree)
            return None, _IDLE_OWN_POOL
        n, storage = sizes[which], torch.UntypedStorage
        take = None if look else functools.partial(storage.__new__, storage, n, device=torch.device('cuda', self.device))
        takes = ((which + 1, take, tuple([d for _, d in _IDLE_TORCH_COUNTS]), self.torch_at(pieces, n)),)

        def asked():
            self.go(go, takes, ((stats, tuple([(*inside, *path) for path, _ in _IDLE_TORCH_COUNTS])),), before, resting, storage.data_ptr, None, None, None)
        _on_torch(torch, self.device, lambda: _on_torch_stream(torch, _torch_stream(self.stream, self.device), asked))
        return self.went(name, sizes)

    def keep_cupy(self, name, sizes, caller, look, resting, go):
        # As from_cupy, by a keeper's go. (With look too the piece is taken, and goes back at once: the pool does not say what it has)
        cupy = _loaded('cupy')

        def asked():
            pool, why = self.cupy_pool(cupy)
            if why:
                return None, why
            most = pool.free_bytes()
            takes = tuple([(i + 1, functools.partial(pool.malloc, n), (0, -n), 0) for i, n in enumerate(sizes) if n <= most])
            if not takes:
                self.code = -3
                return self.went(name, sizes)

            # (CuPy says what kind of memory a block is only since 13.5: else the driver does, by a call that keeps the GIL, as no Python may run then)
            at = operator.attrgetter('ptr', 'mem.identity')
            if not hasattr(sys.modules['cupy.cuda.memory'].PooledMemory, 'identity'):
                ctypes, kind = _loaded('ctypes'), _idle_kind()
                if kind is None:
                    return None, f"the kind of {name}'s memory cannot be asked"
                managed = ctypes.c_uint()
                at = operator.attrgetter('ptr'), functools.partial(kind, ctypes.byref(managed), 8), managed

            def ask():
                # (the hook is for the request alone: with one the pool calls id() as a block comes back, an event for the interpreter's audit hooks. So it goes, by a function in
                # C, as soon as there is a block)
                hook, hooks = _idle_hook(cupy), cupy.cuda.memory_hook.get_memory_hooks()
                off = functools.partial(hooks.pop, hook.name, None)
                hook.__enter__()
                try:
                    self.go(go, takes, ((pool.total_bytes, ()), (pool.free_bytes, ())), None, resting, at,
                            operator.attrgetter('mem.free'), _IdleMiss, off)
                finally:
                    off()
            _cupy_on(cupy, self.device, _lend_cupy_stream(cupy, self.stream, self.device), ask)
            if self.code == -3:
                _idle_missed[self.device] = min([n for n in sizes if n <= most]), most, _now() + _IDLE_MISSED_SECONDS
            return self.went(name, sizes)
        return _on_cupy(cupy, self.device, asked)

    def go(self, go, takes, counts, before, resting, *how):
        self.code = go(takes, counts, before, resting, self.grant, *how)
        if self.code == -1:
            # (studied once the read is over, for the next one)
            _idle_strange.append(resting[1])

    def went(self, name, sizes):
        # go's answer, in from_torch's words. (That a request was disturbed cannot be, as far as is known: an alarm)
        if self.code == -4:
            _idle_switch_off(self.module, self.device)
        if self.code > 0:
            self.bytes = sizes[self.code - 1]
            return self.code - 1, ''
        said = self.code == -1 and pybind11_threads_why_not()
        return None, (f'nothing is borrowed beside other threads: {said}' if said else _IDLE_GO[self.code]) or f'{name} has no idle piece of {min(sizes) >> 20} MiB, and less is not worth borrowing'

    def cupy_pool(self, cupy):
        pool = cupy.cuda.get_allocator().__self__
        if type(pool) is not cupy.cuda.MemoryPool:
            # (its methods would be the program's code)
            return None, "CuPy's pool is of a class of the program's own"
        return pool, "CuPy's pool has a limit" if pool.get_limit() else ''

    def from_cupy(self, name, sizes, look, beside):
        # The pool does not say how large its pieces are: asked for one size after the other, each request ended before the device is asked.
        # (Its hooks, and using_allocator, are a thread's own: here the process's own pool is asked, and the program's hooks do not run)
        cupy = _loaded('cupy')

        def asked():
            pool, no = self.cupy_pool(cupy)
            if no:
                return None, no
            total, most, which = pool.total_bytes(), pool.free_bytes(), None
            none = f'{name} has no idle piece of {min(sizes) >> 20} MiB, and less is not worth borrowing'
            if beside:
                # (other threads run: nothing is taken, not for a moment. Whether one piece holds it, the keeper finds out)
                fits = [n for n in sizes if n <= most]
                missed, had, until = _idle_missed.get(self.device, (0, 0, 0))
                if most < had + missed and _now() < until:
                    # (no piece held so much, and none so large can have come since: a smaller one, first what the largest of so many pieces has at the least)
                    fits = [n for n in fits if n < missed]
                    fits = [n for n in fits if n <= most // max(pool.n_free_blocks(), 1)] or fits
                self.bytes = fits[0] if fits else 0
                return (sizes.index(fits[0]), '') if fits else (None, none)
            for i, n in enumerate(sizes):
                if n <= most:
                    try:
                        with _idle_hook(cupy):
                            self.held, self.ptr = _lend_alloc('cupy', n, self.device, self.stream, self.grant)
                        which, self.bytes = i, n
                        break
                    except _IdleMiss:
                        pass
            if pool.total_bytes() > total:
                self.put_back()
                _idle_switch_off(self.module, self.device)
                return None, f'{name} did not hand out an idle piece'
            if which is not None and _idle_managed(self.ptr):
                self.put_back()
                return None, "CuPy's pool holds managed memory"
            return which, none if which is None else ''
        return _on_cupy(cupy, self.device, asked)

    def put_back(self):
        held = self.held if self.held is not None else _lend_granted(self.module, self.grant)
        if held is not None:
            _lend_free(self.module, held)
        # (let go of only now: put back once more after an error in the line above, it is found again)
        self.grant, self.held, self.ptr, self.bytes = [], None, 0, 0

    def give(self, lost):
        # Back to its allocator, or, where the read's work may still use it (lost: as the library says), kept as _Lend.give keeps one
        if not lost:
            return self.put_back()
        # (noted here, so that it is kept once also where this is called again after an error)
        held = self.held = self.held if self.held is not None else _lend_granted(self.module, self.grant)
        if held is None:
            return
        if not any(k is held for k in _kept_after_lost_work):
            _kept_after_lost_work.append(held)
        if not any(e[3] is held for e in list(_lend_kept)):
            _lend_kept.append((next(_lend_gen), self.device, self.module, held))


# The two functions with which a read borrows, called by the library on a thread of its own, on which Python runs no signal handler, with
# garbage collection off and the GPU's context of the read current, its capture mode relaxed (lender.h, which catches what they raise).
# On that thread nothing here asks for threading.current_thread(), logs or imports: all three take locks that the calling thread may
# hold while it waits, and nothing is written to stderr: what there is to say goes into _idle_notes, for _idle_heard
@_lend_noted
def _idle_lend(module, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone):
    # The first of offers, (bytes, pieces, milliseconds) with the fastest first, that an idle piece of the allocator holds: 0, or its number from 1 on and its
    # piece. What is taken is in box from before the allocator is asked. Beside other threads -1 where a piece is there and the part is still to be
    # read (restReads): the library reads it and asks again; then what a keeper is to do
    asked = box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still
    why, kept, question = _idle_alone(caller)
    if not why and not alone(question):
        if question is not None:
            _idle_strange.append(question[1])
        why = 'a thread that is harmless as it waits was not seen to wait' if question is not None else 'another Python interpreter is there'
    if why and not kept:
        return _idle_refused(why, *asked)
    block = _Idle(module, stream, context)
    box.append(block)
    # (one piece a part as yet)
    which = [i for i, (n, pieces, ms) in enumerate(offers) if pieces == 1]
    try:
        got, why = block.take([offers[i][0] for i in which], caller, callerContext, restReads != 0, onlyLook, why) if which else (None, 'more than one piece asked for')
        if got is None and why is None:
            # (the other threads stand still for as long as the block is out)
            short = [i for i in which if offers[i][2] < _IDLE_KEPT_MS]
            # (an output of another class than the library's own, as a later one of a batch can be. Nothing is asked of any of them here, not their bytes either: that can
            # be the program's code, which may wait for a lock that the calling thread holds)
            known = all([type(o).__module__.split('.')[0] in _IDLE_FROM for o in outs])
            which = [i for i in short if offers[i][2] < still]
            if known and which:
                return functools.partial(_idle_keep, module, block, which, asked)
            why = (_IDLE_OTHERS_RUN if known and short else 'other threads are there, and ' +
                   ('the read is too long for them to stand still' if known else "an output is of a class of the program's own"))
        elif onlyLook:
            # (a piece of CuPy's was taken for it, and goes back at once. No address: nothing is out)
            nbytes = block.bytes
            block.put_back()
            block.bytes = nbytes
    except Exception as e:
        block.put_back()
        return _idle_failed(module, e, *asked)
    if why is _IDLE_UNREAD:
        # (with how much the piece has, said on this thread, right before the answer that it belongs to)
        del box[:]
        pybind11_gpu_would_serve(block.bytes)
        return -1
    if got is None:
        return _idle_refused(why, *asked)
    return _idle_lent(module, block, which[got], *asked), ((block.ptr, block.bytes),)


@_lend_noted
def _idle_keep(module, block, which, asked, go):
    # What _idle_lend leaves to a keeper, on that thread (lender.h, which has the answer from go). The library made the GPU's context current, and the capture
    # mode relaxed, only on its own
    offers, look, caller = asked[5], asked[8], asked[9]
    resting = _threads_at_rest.question(caller, _idle_gone)
    if resting is None:
        return _idle_refused("a signal handler is no function of Python's", *asked)
    try:
        got, why = pybind11_gpu_relaxed(lambda: _idle_in(block.context, block.keep_torch if module == 'torch' else block.keep_cupy, _IDLE_NAMES[module],
                                                         [offers[i][0] for i in which], caller, look, resting, go))
    except Exception as e:
        if block.code > 0:
            raise
        block.put_back()
        _idle_failed(module, e, *asked)
    else:
        if got is None:
            _idle_refused(why, *asked)
        else:
            _idle_lent(module, block, which[got], *asked)


def _idle_lent(module, block, k, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still):
    # The answer yes: the number of the offer
    if onlyLook:
        del box[:]
    elif _idle_told:
        _idle_note(f'cpp-tiff: a GPU read short of GPU memory: borrowed {block.bytes >> 20} MiB that {_IDLE_NAMES[module]} held idle')
    return k + 1


def _idle_refused(why, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone=None):
    # The answer no, and why. (alone: where it is the lender itself)
    del box[:]
    if _idle_told and not onlyLook and why != _IDLE_OTHERS_RUN:
        _idle_note(f'cpp-tiff: a GPU read short of GPU memory: nothing borrowed ({why})')
    return -2 if why == _IDLE_OTHERS_RUN else 0


def _idle_note(text):
    # (once a read, which may ask for each of its parts)
    if text not in _idle_notes:
        _idle_notes.append(text)


def _idle_failed(module, e, box, *asked):
    # The answer no where the question ended in an error: out of memory and the like, or a function of the allocator's that is not as known.
    # (Its text, which is the error's own code, only once what it had taken is back)
    if isinstance(e, _IDLE_NOT_KNOWN):
        _idle_shut_off(module, _driver_context()[1], f'{type(e).__name__}: {e}')
    return _idle_refused(f'{_IDLE_NAMES[module]} could not say what it holds idle ({type(e).__name__}: {e})' if _idle_told else '', box, *asked)


@_lend_noted
def _idle_back(box, state, reason):
    # What lend took, back to its allocator, or, where the read's work may still use it, kept until the library says that this work has ended
    # (_Idle.give). Each block leaves box only once that is done
    while box:
        box[-1].give(state == _IDLE_MAY_RUN)
        del box[-1]


_IDLE_LENDERS = {m: (functools.partial(_idle_lend, m), _idle_back, i) for i, m in enumerate(_IDLE_FROM)}


def _idle_after(asked, mem):
    # What became of a read's question (asked: PyLender::outcome in lender.h), for the next ones into memory such as mem
    global _idle_keeps, _idle_given_up
    if _idle_strange:
        try:
            _threads_at_rest.learn([c for codes in [_idle_strange.pop() for _ in range(len(_idle_strange))] for c in codes])
        except Exception as e:
            # (the read is done: what cannot be learnt stays unknown, and beside such a thread nothing is borrowed. An exception of the
            # program's own signal handler is the caller's)
            if not _lend_refusal(e):
                raise
    state, reason, wrong, stuck, unknown, long, late = asked[0], asked[1], asked[6] or '', asked[7], asked[8], asked[9], asked[10]
    if late and not _idle_given_up:
        _idle_given_up = True
        name = _IDLE_NAMES.get(type(mem).__module__.split('.')[0], 'its allocator')
        _idle_notes.append(('cpp-tiff: a GPU read that asked for idle memory waited longer than 1 s for the answer' if late == 1 else
                            'cpp-tiff: giving back the idle memory that a GPU read had borrowed took longer than 1 s') +
                           ", probably because code of the program's (a finalizer, a hook) waited for the reading thread" +
                           {1: f". Any memory that it had taken is {name}'s again once that has ended", 2: f". The memory is {name}'s again once that has ended"}.get(late, '') +
                           '. Reads no longer borrow in this process. (Said once.)')
    if long and _idle_keeps:
        _idle_keeps = False
        _idle_notes.append('cpp-tiff: a GPU read that borrowed idle memory kept the other Python threads from running for 2 s, then let them run. Reads '
                           'beside other threads no longer borrow in this process. (Said once.)')
    if state == _IDLE_UNUSED and reason in _IDLE_NO_USE:
        _lend_unlendable.add((_lend_device(mem), type(mem)))
    if unknown or stuck:
        # (else every further read that is short would lose a block)
        _idle_shut_off(type(mem).__module__.split('.')[0], _lend_device(mem),
                       wrong + ('; what the read had borrowed could not be given back, and stays in use until the process ends' if stuck else ''))
    elif _idle_told and wrong:
        _idle_notes.append(f'cpp-tiff: a GPU read short of GPU memory could not borrow idle memory ({wrong})')
    elif _idle_told and state in (_IDLE_UNUSED, _IDLE_AGAIN):
        _idle_notes.append(f"cpp-tiff: what a GPU read had borrowed was of no use to it (state {state}, reason {reason}: GpuTiffScratch's)")
    elif _idle_told and reason == _IDLE_OTHERS and '/proc/' in pybind11_threads_why_not():
        # (what the others lose is never known then, and no look at them says so)
        _idle_notes.append(f'cpp-tiff: a GPU read short of GPU memory: nothing is borrowed beside other threads: {pybind11_threads_why_not()}')


def _idle_heard():
    # On the calling thread, with nothing out: what is noted said
    while True:
        try:
            text = _idle_notes.pop(0)
        except IndexError:
            # (another thread's read said the last one)
            return
        if type(text) is tuple:
            _idle_warn(*text)
        else:
            _idle_say(text)


def _read_gpu(requests, order, num_threads, stream):
    # requests: (file_name, z_range, out) with out GPU memory, or None for a new CuPy array; read in one GPU
    # batch. Returns the outs.
    _find_nvcomp()
    new, cupy = [], None
    # (arrs: _cuda_array of each out given, asked once; keys: _library_key of each)
    arrs, keys = [None] * len(requests), [None] * len(requests)
    for i, (file_name, z_range, out) in enumerate(requests):
        if out is None:
            if cupy is None:
                infos = TiffInfos()
                try:
                    import cupy
                except ImportError:
                    raise ImportError('gpu=True makes CuPy arrays, and CuPy is not installed (pip install cupy-cuda12x); or '
                                      'pass GPU memory to read into as out= (a PyTorch tensor on a CUDA device, for one)') from None
            new.append((i, pybind11_read_shape(file_name, z_range or [], order, infos)))
        else:
            # (every refusal of an out before any GPU work: the capture check, gpu=True's arrays, the batch's waits)
            got = arrs[i] = _cuda_array(out)
            if got is None:
                raise TypeError('out must be GPU memory for a read into GPU memory (a CuPy array, a PyTorch CUDA tensor, ...)')
            keys[i] = _library_key(out)
            # (told by its dtype: CuPy, which holds such data only as a view, can give this machine's order in its
            # __cuda_array_interface__ for it, after which the read wrote this machine's bytes into it, its values swapped)
            if type(out).__module__.split('.')[0] != 'torch' and hasattr(out, 'dtype'):
                try:
                    dt = np.dtype(out.dtype)
                except TypeError:
                    dt = None
                if dt is not None and not dt.isnative:
                    raise ValueError(f"out must be in this machine's byte order: it has the data type {dt.str}")
            if _is_negated(out):
                raise ValueError('out must not be a negated view (is_neg()), whose values are those of its memory with the other sign: '
                                 'read into the tensor it is a view of, or into out.resolve_neg(), a copy')
            if order == 'C' and not got[3]:
                raise ValueError("out must be C-contiguous (or pass order='F' for a (y, x, z) F-contiguous out)")
            if order == 'F' and not got[4]:
                raise ValueError("out must be F-contiguous for order='F'")
    # (the current stream of each library and device among the outs, and CuPy's on the current device for gpu=True's
    # arrays, checked once, before anything is made, asked or queued on them: none may be being captured, nor be the
    # legacy default stream beside a capture that forbids it. CuPy makes gpu=True's arrays on its current stream, where
    # its stream-ordered pool, MemoryAsyncPool, would allocate into a capture of it. Given a stream, gpu=True's arrays are
    # made on that stream instead, which is checked first in the same way; the library checks the stream given)
    seen = {}
    if stream is None:
        checked = set()
        for i, (_, _, out) in enumerate(requests):
            key = keys[i]
            if key is None or key in checked:
                continue
            checked.add(key)
            refused = _check_library_stream(key[0], out.device, 'read')
            if refused is not None:
                raise refused
        if new:
            device = _gpu_library_call("CuPy's current device could not be found", lambda: cupy.cuda.Device().id)
            if ('cupy', device) not in checked:
                refused = _check_library_stream('cupy', cupy.cuda.Device(device), 'read')
                if refused is not None:
                    raise refused
    elif new:
        _gpu_library_call('the stream given could not be checked', lambda: _check_named_stream(
            _stream_handle(stream), cupy.cuda.Device().id, 'given'), relaxed=True)
    outs = [out for _, _, out in requests]
    for i, (shape, dtype) in new:
        outs[i] = _gpu_library_call('the CuPy array to read into could not be made',
                                    lambda: _cupy_empty_on(cupy, stream, tuple(shape), dtype, order), relaxed=True)
    if stream is None:
        # (the first out's stream, its library's current one or what its __cuda_array_interface__ names; the others'
        # work waited for first, on the GPU)
        if len(outs) == 1:
            # (one out: its stream is only looked up, nothing is queued or allocated, so the capture mode stays)
            try:
                handle = _stream_handle(_stream_of(outs[0]))
            except GpuError:
                raise
            except Exception as e:
                if _from_gpu_library(e):
                    raise GpuError(f'{_GPU_ERROR_PREFIX}the stream to read on could not be found ({_library_error(e)})') from e
                raise
        else:
            handle = _gpu_library_call('the stream to read on could not be found', lambda: _default_read_stream(outs, seen),
                                       relaxed=True)
    else:
        handle = _stream_handle(stream)
    reqs = []
    for i, ((file_name, z_range, _), out) in enumerate(zip(requests, outs)):
        ptr, typestr, shape, _, _ = arrs[i] if arrs[i] is not None else _cuda_array(out)
        reqs.append((file_name, list(z_range or []), ptr, typestr, list(shape)))
    # (the read's GPU work may still write into the outs after an error that says so: kept until the library finds that
    # work ended (_lend_kept_memory, _lend_check), for the life of the process when an interrupt skips that,
    # so that no pool hands their memory on, the arrays made here for gpu=True included. Held in _in_gpu_calls from
    # before the call; the binding keeps them or not and removes the entry as it returns or raises: see _gpu_call_ended.
    # Everything that raises before the library runs is done first)
    threads = _threads(num_threads)
    # GPU memory lent to the call (see "GPU memory lent to GPU reads and writes"). Decided here, inline, with nothing
    # else looked for: off (unless CPPTIFF_GPU_LEND=1, read once a process: the binding called as at 1.9.1, lend -1), or a call
    # of a kind known to need less than _LEND_MIN (one lookup by the kind, the type of the first out's object and the
    # outs' size class: lend 1, the library's own kept buffers, and what it needed reported). Anything else is the slow
    # path's (_lent_call): a first call of its kind, a call that is lent a block, a small call that failed.
    off = _lend_off
    if off is None:
        off = _lend_env()
    nbytes, small, failed = 0, None, None
    if off:
        # (not set, and the library's switch on: who may lend it idle memory in the middle of the call, see _idle_lender)
        lend, who = -1, _idle_lender(outs[0], stream is not None) if _idle_on else None
    else:
        who = None
        if len(reqs) == 1:
            nbytes = math.prod(shape) * (_ITEMSIZE.get(typestr) or _itemsize(typestr))
        else:
            for r in reqs:
                nbytes += math.prod(r[4]) * (_ITEMSIZE.get(r[3]) or _itemsize(r[3]))
        small = ('r', type(outs[0]), nbytes.bit_length())
        key = _lend_small.get(small)
        # (one made inside another call's work with an allocator: the slow path's, which lends it nothing)
        lend = 1 if key is not None and not _lend_nested() else None
        if lend is None and type(outs[0]) in _lend_never and 'torch' not in sys.modules and 'cupy' not in sys.modules:
            lend = -1
    if lend is not None:
        # (a small call's own GPU, not key's: a kind found small on one GPU is small on all; None: it cannot be told)
        device = _lend_device(outs[0]) if lend == 1 else None
        outcome = [None, 0, 0, False] if who is None else [None, 0, 0, False, None]
        _in_gpu_calls[id(outcome)] = (outcome, outs)
        try:
            if who is not None:
                pybind11_read_tiff_gpu(reqs, order, threads, handle, (outcome, outs, _kept_after_lost_work, _in_gpu_calls), lend, 0, 0, who, [])
            else:
                pybind11_read_tiff_gpu(reqs, order, threads, handle, (outcome, outs, _kept_after_lost_work, _in_gpu_calls),
                                       lend if device is None else lend | _lend_nothing_cached(device, _lend_small_chain(device, key[1])))
        except BaseException as e:
            _gpu_call_ended(e, outcome, outs)
            # (its own error from the library, no work left running: a small call's is the slow path's, for its run once
            # more; else the call got past the library's check of set-aside work, as one that worked)
            own = type(outcome[0]) is str and not _work_may_run(outcome[0])
            if own and (lend != 1 or not isinstance(e, RuntimeError)) and (_lend_kept or _lend_lost):
                _lend_check(outs[0], None)
            if own and lend == 1 and isinstance(e, RuntimeError):
                failed = (outcome[0], outcome[1], outcome[2])
            else:
                if isinstance(e, RuntimeError):
                    _raise_gpu_error(e, off)
                raise
        else:
            if lend == 1:
                if outcome[_LEND_START_ITEM] and device is not None:
                    _lend_nothing_refresh(device, _lend_small_chain(device, key[1]))
                if outcome[1] >= _LEND_MIN:
                    _lend_grew(small, outcome[1])
                if _lend_lost or _lend_kept:
                    _lend_check(outs[0], None)
            elif _lend_kept or _lend_lost:
                _lend_check(outs[0], None)
            return outs
        finally:
            if outcome[0] is not True:
                # (its work may still run, or its outcome is not known: see _gpu_call_lost. Here and not above: an interrupt that came while the
                # library ran is raised as the except clause begins, which then does nothing. After one in it, what is left to do is done now)
                once = [True]
                try:
                    _gpu_call_lost(outcome, outs, once)
                except BaseException:
                    _gpu_call_lost(outcome, outs, once)
                    raise
            if who is not None:
                asked = outcome[_IDLE_ASKED]
                if asked is not None and asked[0]:
                    _idle_after(asked, outs[0])
                if _idle_notes:
                    _idle_heard()
    try:
        _lent_slow_read(reqs, order, threads, handle, outs, nbytes, small, failed, stream)
    except GpuError:
        raise
    except RuntimeError as e:
        _raise_gpu_error(e, off)
        raise
    return outs

def _gpu_copy(a, order):
    # A C- (or F-) contiguous copy of GPU data, made by its library on its current stream (_wait_for_copy then orders the
    # write after it, when the write goes on another stream); other GPU data must be contiguous already
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        dims = list(range(a.dim() - 1, -1, -1))

        def copy():
            b = (a if order == 'C' else a.permute(dims)).contiguous()
            b = b.resolve_neg() if _is_negated(b) else b
            return b if order == 'C' else b.permute(dims)
        # (on another GPU than the current one PyTorch would leave that one's primary context current, not the program's own)
        return copy() if torch.cuda.current_device() == a.device.index else _on_torch(torch, a.device, copy)
    if module == 'cupy':
        import cupy
        # (on the array's device, where its current stream, which _wait_for_copy waits for, is that device's)
        return _on_cupy(cupy, a.device.id, lambda: cupy.ascontiguousarray(a) if order == 'C' else cupy.asfortranarray(a))
    raise ValueError(f"data must be {'C' if order == 'C' else 'F'}-contiguous" + (" (or pass order='F' for (y, x, z) "
                     "F-contiguous data)" if order == 'C' else ''))


def _wait_for_stream(a):
    # The host waits for the current stream of the library of CuPy or PyTorch data a, on a's device
    module, device = _library_key(a)
    (_on_cupy if module == 'cupy' else _on_torch)(_module(module), device, lambda: _stream_of(a).synchronize())


def _copy_wait(a, handle):
    # How a write on stream handle waits for a copy the wrapper makes of CuPy or PyTorch data a on its library's current
    # stream: None (the write is on that stream: no wait), 'host' (one of them the per-thread default stream (2) where CuPy isn't loaded,
    # see _torch_stream: that current stream synchronized), or 'gpu' (an event, waited for by the write's stream)
    current = _stream_handle(_stream_of(a))
    if _same_stream(current, handle):
        return None
    if 2 in (current, handle) and sys.modules.get('cupy') is None:
        return 'host'
    return 'gpu'


def _check_copy_stream(a, handle):
    # Before the wrapper copies or converts data a for a write given stream handle: that stream, which will wait on the
    # GPU for the copy, checked as _check_named_stream does ('write'): a stream being captured cannot wait for an event
    # recorded outside its capture, nor the legacy default stream while a blocking stream is captured, and either would
    # invalidate the capture. (The data's current stream, where the copy goes, is checked by _check_current_stream.)
    if _copy_wait(a, handle) == 'gpu':
        _check_named_stream(handle, _library_key(a)[1], 'write')


def _wait_for_given(a, handle):
    # Before the wrapper copies or converts CuPy or PyTorch data a on its library's current stream, for a write given stream handle: that
    # current stream made to wait, on the GPU, for the work queued on the stream given (where they differ, see _copy_wait), after which
    # the caller expects the write to start. Both streams have been checked (_check_current_stream, _check_copy_stream)
    how, device = _copy_wait(a, handle), _library_key(a)[1]
    if how == 'gpu':
        _wait_on_gpu(_stream_handle(_stream_of(a)), handle, device)
    elif how == 'host':
        # (the per-thread default stream, which PyTorch has none for: by the driver)
        import torch
        driver, current = _gpu_driver(), _stream_handle(_stream_of(a))
        _on_torch(torch, device, torch.cuda.synchronize if driver is None else lambda: _driver_wait(driver, current, handle))


def _driver_wait(driver, waiter, waited):
    # _wait_on_gpu in the current context, by the driver. Nothing where waited is being captured: the library then refuses the write
    import ctypes
    event, status = ctypes.c_void_p(), ctypes.c_int()

    def ok(code):
        if code:
            raise GpuError(f"{_GPU_ERROR_PREFIX}the copy of the data could not wait for the stream given to this write (CUDA error {code})")
    ok(driver.cuStreamIsCapturing(ctypes.c_void_p(waited), ctypes.byref(status)))
    if not status.value:
        # (CU_EVENT_DISABLE_TIMING, 2)
        ok(driver.cuEventCreate(ctypes.byref(event), 2))
        try:
            ok(driver.cuEventRecord(event, ctypes.c_void_p(waited)))
            ok(driver.cuStreamWaitEvent(ctypes.c_void_p(waiter), event, 0))
        finally:
            driver.cuEventDestroy_v2(event)


def _wait_for_copy(a, handle):
    # After the wrapper copied or converted CuPy or PyTorch data a on its library's current stream: the write's stream
    # (handle) made to wait for that copy (see _copy_wait)
    how = _copy_wait(a, handle)
    if how == 'host':
        _stream_of(a).synchronize()
    elif how == 'gpu':
        _wait_on_gpu(handle, _stream_handle(_stream_of(a)), _library_key(a)[1])


def _native_copy(a):
    # CuPy data a in the other byte order (which CuPy holds only as a view) as a C-contiguous array in this machine's
    # order, its bytes swapped on the GPU on its library's current stream, on its device. (CuPy's astype to the native
    # type copies the stored bytes as they are without swapping them, and CuPy refuses most work on such arrays, a copy
    # among them: the data is copied as the native type, then each element's bytes reversed through a uint8 view)
    import cupy
    dt = a.dtype.newbyteorder('=')

    def swapped():
        n = cupy.ascontiguousarray(a.view(dt))
        b = n.view(cupy.uint8).reshape(n.shape + (dt.itemsize,))[..., ::-1]
        return cupy.ascontiguousarray(b).view(dt).reshape(n.shape)
    return _on_cupy(cupy, a.device.id, swapped)


def _gpu_copy_call(a, order, relaxed=False):
    # _gpu_copy, its failures of CuPy or PyTorch raised as GpuError (relaxed: see _gpu_library_call)
    return _gpu_library_call('the data could not be copied on the GPU', lambda: _gpu_copy(a, order), relaxed)


# The phrases of an error after which a GPU read's or write's work may still run (a timeout, or a CUDA error while
# waiting for it), and the memory that work may still use, kept for the life of the process
_WORK_MAY_RUN = ('its work may still write into out', 'its work may still read the data')
_kept_after_lost_work = []

# The GPU reads and writes under way, by the id of their outcome list: (that list, the memory their GPU work may use).
# Each call enters itself before the library runs. The binding (GpuBook in cpptiff.cpp), under the GIL with no bytecode
# between it and its return or raise, adds that memory to _kept_after_lost_work when the call's error says its work may
# still run, and removes the entry once its outcome is stored, or when its own checks refuse the call before the library
# runs; a KeyboardInterrupt that came while the call ran is raised only after that, at the first bytecode (for a call
# that raises, on entering the wrapper's handler, which then does not run). An entry left here keeps its memory for the
# life of the process.
_in_gpu_calls = {}


def _gpu_call_ended(e, outcome, keep):
    # A GPU read or write that raised e, when the binding did not settle it (see _in_gpu_calls). outcome[0]: None (the
    # library was not called: the binding was not reached, or refused the call), False (it was, and its outcome could not
    # be stored, as for want of memory: unknown), else stored, and settled by the binding. Unknown, or None with a
    # KeyboardInterrupt or SystemExit, which may have come at any point: keep is kept for the life of the process.
    # An Exception with None (the binding's own checks, before anything ran) keeps nothing: a loop that catches bad
    # calls' errors keeps nothing.
    said = outcome[0]
    if said is False or (said is None and not isinstance(e, Exception)):
        _kept_after_lost_work.extend(keep)
    # (also when settled: the binding's removal can fail for want of memory, and the pop is then a no-op)
    _in_gpu_calls.pop(id(outcome), None)


def _gpu_call_lost(outcome, keep, once):
    # The end of a call whose work may still run, or whose outcome is not known: lending paused on its GPU, as on the slow path, with
    # CPPTIFF_GPU_LEND=0 too, for _gpu_lost_work, and the outs or data entered for release where the library said so. (once: see _lend_kept_memory)
    if _outcome_lost(outcome):
        _lend_lose_mem(keep[0])
        if once[0] and _outcome_said(outcome):
            _lend_kept_memory(keep, once)


# The start of the library's errors of a GPU read or write that failed because the GPU path could not run
# (CPPTIFF_GPU_ERROR_PREFIX in gpureadtiff.h)
_GPU_ERROR_PREFIX = 'GPU: '


class GpuError(RuntimeError):
    """A GPU read or write (read_tiff, read_tiff_batch or write_tiff with GPU memory) that failed because the GPU
    could not do the work. The same file may well be read or written on the CPU. The message starts with 'GPU: '.

    work_may_still_run: True when the call returned while its GPU work may still run, usually after a timeout (the message
    says "its work may still write into out" or "its work may still read the data"). Do not reuse that out or change that
    data, and retry into a new output; cpptiff keeps it alive meanwhile (see read_tiff). False otherwise.

    Reasons are:
    - no NVIDIA driver or GPU, a GPU older than compute capability 7.0, or a child made by fork() after its parent used CUDA;
    - a CUDA error, or a failure of CuPy or PyTorch in cpptiff's calls of them;
    - too little GPU or pinned host memory, after smaller parts and the CPU were tried where they can help ("GPU: Not enough
      GPU memory for this read (..." says what was needed and free, and what gives memory back);
    - the GPU work did not finish within CPPTIFF_GPU_TIMEOUT, or that of an earlier call that timed out still runs there;
    - CPPTIFF_GPU_STRICT=1, where nvCOMP is missing, or GPU memory is too short even in small parts, and the CPU would have
      done the work;
    - a stream that is being captured into a CUDA graph, or cannot be used beside a capture (nothing was queued, and the
      capture is as it was);
    - a __cuda_array_interface__ whose stream is not None or a positive integer, or outs of a batch on different streams that
      cpptiff cannot make wait for one another without CuPy or PyTorch.
    Damaged files and bad arguments raise other exceptions, but damaged data that makes nvCOMP hang or fail with a CUDA error
    raises this one. Details: docs/gpu-memory.md on cpp-tiff's GitHub page.
    """

    def __init__(self, message):
        super().__init__(message)
        self.work_may_still_run = any(p in message for p in _WORK_MAY_RUN)


def _from_gpu_library(e):
    # Whether an exception came from CuPy or PyTorch (or the CUDA they use): no GPU, out of GPU memory, a child made by
    # fork() after the parent used CUDA, ...
    return (type(e).__module__.split('.')[0] in ('cupy', 'cupy_backends', 'torch') or
            (isinstance(e, RuntimeError) and 'CUDA' in str(e)))


# The CUDA errors after which nothing in the process can use the GPU any more, by CUDA's texts, which PyTorch and CuPy give, and as
# CuPy names them, the runtime's (cudaErrorLaunchFailure) and the driver's (CUDA_ERROR_LAUNCH_FAILED): endsContext in
# src/gpu/cudaapi.cpp tells the library's own by their numbers
_CONTEXT_ENDED = re.compile(
    'illegal memory access|launch timed out|device-side assert triggered|hardware stack error|illegal instruction|misaligned address|'
    'not supported on global/shared address space|invalid program counter|unspecified launch failure|MPS client has been terminated|'
    'async error has occur|Invalid access of peer GPU memory over nvlink|tensor memory not completely freed|'
    'error_?(contained|tensor_?memory_?leak|illegal_?address|launch_?timeout|assert|hardware_?stack_?error|illegal_?instruction|misaligned_?address|'
    'invalid_?address_?space|invalid_?pc|launch_?fail(ed|ure)|mps_?client_?terminated|external_?device)\\b', re.IGNORECASE)


def _library_error(e):
    # What a GpuError says of an exception of CuPy's or PyTorch's
    text = f'{type(e).__name__}: {e}'
    return text + ('; after this error nothing in this process can use the GPU any more: start a new process' if _CONTEXT_ENDED.search(text) else '')


def _gpu_library_call(what, call, relaxed=False):
    # call() (CuPy's or PyTorch's work before or around a GPU read or write), its failures from the GPU library raised
    # as GpuError (nothing of cpptiff's ran: work_may_still_run False), others as they are.
    # relaxed (for calls on GPU memory that allocate or wait: making gpu=True's array, finding and waiting for the outs'
    # streams, copying the data to write or putting it in this machine's byte order): with the thread's CUDA stream
    # capture mode relaxed, as the library's own CUDA calls run. While another thread captures a CUDA graph in global
    # mode (torch.cuda.graph's default), CUDA refuses a thread in the default mode such calls and invalidates the
    # capture; the call is part of this read or write, not of that graph.
    # (noted too while it runs: CuPy's or PyTorch's allocator can be asked there, see _lend_inside. The binding sets the mode
    # back: an interrupt between a call that relaxed it and the try after it would leave it relaxed)
    try:
        return pybind11_gpu_relaxed(_lend_noted(call)) if relaxed else call()
    except GpuError:
        raise
    except Exception as e:
        if _from_gpu_library(e):
            raise GpuError(f'{_GPU_ERROR_PREFIX}{what} ({_library_error(e)})') from e
        raise


def _check_current_stream(a, what):
    # Before a GPU read given no stream or a GPU write does any GPU work of the wrapper's own (making gpu=True's arrays,
    # looking up or waiting for the outs' streams, copying, converting or waiting for a write's data, all on out's or the
    # data's library's current stream, the call's default stream): GpuError (nothing queued: work_may_still_run False)
    # when that stream is being captured into a CUDA graph (inside torch.cuda.graph on this thread: a copy would be
    # recorded into the caller's graph instead of run, and the call's own event there would be captured). When that
    # stream is the legacy default stream while a stream that is not non-blocking is being captured (which CUDA lets
    # nobody use then), the GpuError is returned instead, for the caller to raise before the wrapper's first GPU work on
    # it, if it does any (a read given no stream always does; data written as it is, on a stream given, needs none).
    # what: 'read' or 'write'. Asking is allowed beside a capture and leaves it as it was. (The stream asked about is the
    # current one on the memory's device, the one _stream_of gives.) Other GPU memory than CuPy's and PyTorch's: None
    # (the library, or _default_read_stream for the outs a read waits for, checks the stream its
    # __cuda_array_interface__ names).
    module = type(a).__module__.split('.')[0]
    if module not in ('torch', 'cupy'):
        return None
    return _check_library_stream(module, a.device, what)


def _check_library_stream(module, device, what, inside=0):
    # _check_current_stream for the current stream of library module ('torch' or 'cupy') on device (a PyTorch device or a
    # CuPy Device): also for gpu=True's arrays before CuPy makes them on its current stream. inside: asked in this context (see _on_cupy)
    whose = "the data's library" if what == 'write' else "out's library"
    # (invalidated: the stream's capture is one an earlier error has invalidated, which CuPy's is_capturing raises a plain
    # RuntimeError for, "the stream was capturing, but an error has invalidated the capture sequence"; PyTorch says
    # capturing; it is still being captured, until the capture is ended)
    invalidated = None
    try:
        if module == 'torch':
            import torch
            # (False with a PyTorch that cannot say, as for a CuPy without is_capturing)
            query = getattr(torch.cuda, 'is_current_stream_capturing', None)
            if query is None:
                capturing = False
            else:
                capturing = _on_torch(torch, device, query, inside)
        else:
            import cupy
            query = getattr(_on_cupy(cupy, device.id, cupy.cuda.get_current_stream), 'is_capturing', None)
            capturing = _on_cupy(cupy, device.id, query, inside) if query is not None else False
    except Exception as e:
        if 'invalidated the capture' in str(e):
            capturing, invalidated = True, e
        elif 'legacy stream' in str(e) or 'Implicit' in str(e):
            if what == 'write':
                return GpuError(f"{_GPU_ERROR_PREFIX}the current stream of the data's library ({module}), on which this write would "
                                "copy or wait for the data, is the legacy default stream, which CUDA lets nobody use while a stream "
                                "that is not non-blocking is being captured into a CUDA graph in the same context (CuPy's Stream() is "
                                "such a stream; PyTorch's streams are non-blocking). Nothing was queued, and the capture is as it was: "
                                f"make a non-blocking stream current, or write once the capture has ended ({type(e).__name__}: {e})")
            return GpuError(f"{_GPU_ERROR_PREFIX}the current stream of out's library ({module}), which is this read's default stream, "
                            "is the legacy default stream, which CUDA lets nobody use while a stream that is not non-blocking is being "
                            "captured into a CUDA graph in the same context (CuPy's Stream() is such a stream; PyTorch's streams are "
                            "non-blocking). Nothing was queued, and the capture is as it was: pass stream= a non-blocking stream, make "
                            f"one current, or read once the capture has ended ({type(e).__name__}: {e})")
        elif _from_gpu_library(e):
            raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of {whose} could not be checked ({_library_error(e)})") from e
        else:
            raise
    if capturing:
        how = ("(cuStreamBeginCapture, torch.cuda.graph, CuPy's begin_capture)" +
               (", a capture that an earlier error has invalidated" if invalidated is not None else ''))
        said = f" ({type(invalidated).__name__}: {invalidated})" if invalidated is not None else ''
        if what == 'write':
            raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of the data's library ({module}), on which this write would copy "
                           f"or wait for the data and which is its default stream, is being captured into a CUDA graph {how}: a GPU "
                           "write runs at once and cannot be captured. Nothing was queued, and the capture is as it was: write once the "
                           f"capture has ended{said}")
        raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of out's library ({module}), which is this read's default stream, is "
                       f"being captured into a CUDA graph {how}: a GPU read runs at once and cannot be captured. Nothing was queued, "
                       "and the capture is as it was: pass stream= a non-blocking stream that is not being captured, or read once the "
                       f"capture has ended{said}")
    return None


# With lending off, what the error of a GPU read or write short of GPU memory for its own buffers ends with where PyTorch or
# CuPy is loaded (cpp-zarr's words too): a hint that asks nobody, since the libraries' own figures can wait for another
# thread's empty_cache() with the GIL held, and asking CuPy changes the calling thread's CUDA context
_LEND_ADVICE = ("; if PyTorch or CuPy holds memory idle on this GPU, CPPTIFF_GPU_LEND=1, set before the process's first GPU read or "
                "write, lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run "
                "and leaves some free: see README.md")
# (that error's start, after the prefix and a write's file name; a setup's names no need, pinned memory's another memory)
_BUFFERS_SHORT = re.compile(r'Not enough GPU memory for this (?:read|write) \(\d+ MiB (?:more )?needed')
# (the library's words for GPU work that has not ended: this call's, an earlier one's here, or in another CUDA context)
_WORK_LEFT = ('may still', 'work is stuck', 'until that work ends')


def _lend_advice(err, name):
    # What err, the library's error of a call made with lending off, gets added: _LEND_ADVICE, or '' where the call lacked
    # memory for nvCOMP's start or a setup too, where work may still run, or with neither library loaded. From the words
    # of err and sys.modules alone. name: a write's file name, which stands in err and is not looked at; None for a read
    start = _GPU_ERROR_PREFIX if name is None else f'{_GPU_ERROR_PREFIX}GPU write of "{name}": '
    said = err[len(start):] if err.startswith(start) else ''
    if (_BUFFERS_SHORT.match(said) and _START_SHORT not in said and not any(w in said for w in _WORK_LEFT) and
            ('torch' in sys.modules or 'cupy' in sys.modules)):
        return _LEND_ADVICE
    return ''


def _raise_gpu_error(e, off=False, name=None):
    # e (a RuntimeError from the library) raised again as a GpuError when its message says the GPU path could not run (off:
    # the call was made with lending off; name: a write's file name; see _lend_advice)
    message = str(e)
    if message.startswith(_GPU_ERROR_PREFIX):
        raise GpuError(message + _lend_advice(message, name) if off else message) from None


def _write_gpu(file_name, data, compression, tile, rgb, num_threads, order, stream):
    # write_tiff of GPU memory (see write_tiff)
    given, stream_given = data, stream is not None
    _find_nvcomp()
    # (raised before the wrapper's first GPU work, if it does any)
    legacy = _check_current_stream(data, 'write')
    if stream is None:
        stream = _gpu_library_call('the stream to write on could not be found', lambda: _stream_of(data, 'the data'))
    handle = _stream_handle(stream)
    checked = []

    def before_copy():
        # (before the wrapper's first copy or conversion of the data: its current stream usable, and the stream given,
        # which will wait for the copy, too; and the copy made to wait for the work on
        # the stream given. True: written already, from a copy in host memory)
        if legacy is not None:
            raise legacy
        if not checked:
            other = _other_context(_library_key(given)[1], ptr)
            if other:
                host = _gpu_library_call('the data could not be copied to host memory', lambda: _host_copy(given, ptr, other, handle), relaxed=True)
                write_tiff(file_name, host, compression, tile, rgb, num_threads, order)
                return True
            if stream_given:
                _gpu_library_call('the stream given to this write could not be checked',
                                  lambda: _check_copy_stream(given, handle), relaxed=True)
                _gpu_library_call('the copy of the data could not wait for the stream given to this write',
                                  lambda: _wait_for_given(given, handle), relaxed=True)
            checked.append(True)
    ptr, typestr, shape, c, f = _cuda_array(data, 'data')
    # (CuPy data in the other byte order, which CuPy holds only as a view: told by its dtype, as its
    # __cuda_array_interface__ can give this machine's order for it, which wrote its bytes unswapped. Its type and shape
    # are checked as those of the data in this machine's order before the wrapper swaps it on the GPU)
    swap = type(data).__module__.split('.')[0] == 'cupy' and not np.dtype(data.dtype).isnative
    if swap:
        native = np.dtype(data.dtype).newbyteorder('=')
        typestr = native.str if native.itemsize > 1 else '|' + native.str[1:]
    if typestr[1] not in 'uif' or typestr[2:] not in ('1', '2', '4', '8') or typestr[1:] == 'f1':
        raise TypeError(f'data type {typestr} cannot be written: use integers of 8, 16, 32 or 64 bits, '
                        'or floats of 16, 32 or 64 bits')
    ndims = len(shape)
    if rgb is None:
        rgb = ndims == 4
    if order == 'F':
        if rgb:
            if ndims not in (3, 4):
                raise ValueError("RGB data must be (y, x, c) or (y, x, c, z) with order='F'!")
            if shape[2] not in (3, 4):
                raise ValueError(f"RGB data must have 3 (RGB) or 4 (RGBA) samples on its third axis with order='F', not {shape[2]}!")
        elif ndims not in (2, 3):
            raise ValueError("data must be (y, x, z) or (y, x), or 4D (y, x, c, z) color data, with order='F'!")
    elif rgb:
        if ndims not in (3, 4):
            raise ValueError('RGB data must be (y, x, c) or (z, y, x, c)!')
        if shape[-1] not in (3, 4):
            raise ValueError(f'RGB data must have 3 (RGB) or 4 (RGBA) samples on its last axis, not {shape[-1]}!')
    elif ndims not in (2, 3):
        raise ValueError('data must be 3D or 2D, or 4D (z, y, x, c) color data!')
    if any(n == 0 for n in shape):
        raise ValueError(f'cannot write an empty array of shape {shape}: a TIFF image has at least one pixel')
    if swap:
        if before_copy():
            return
        data = _gpu_library_call('the data could not be put in this machine\'s byte order on the GPU',
                                 lambda: _native_copy(data), relaxed=True)
        _, typestr, shape, c, f = _cuda_array(data, 'data')
    # (a negated view is copied too, where it is contiguous: its memory has the other sign)
    if not (c if order == 'C' else f) or _is_negated(data):
        if _library_key(data) is not None and before_copy():
            return
        data = _gpu_copy_call(data, order, relaxed=True)
    if data is not given and stream_given:
        # (the wrapper's copy, on the data's library's current stream, waited for on the GPU by the write's stream, if that is another)
        _gpu_library_call('the stream to write on could not wait for the copy of the data',
                          lambda: _wait_for_copy(given, handle), relaxed=True)
    # (the data's interface read again only for the wrapper's copy or swapped view: else the first read's pointer)
    if data is not given:
        was = ptr
        ptr, typestr, shape, c, f = _cuda_array(data, 'data')
        if _context_of(ptr) != _context_of(was):
            # (a block that the library's pool kept from another context, in which the write then runs, so that its stream, where it is a
            # default one, is not the one of the copy: the host waits for the copy)
            _gpu_library_call('the copy of the data could not be waited for', lambda: _wait_for_stream(given), relaxed=True)
    if order == 'F':
        y, x = shape[0], shape[1]
        spp = shape[2] if rgb else 1
        z = shape[3] if rgb and ndims == 4 else shape[2] if not rgb and ndims == 3 else 1
    else:
        spp = shape[-1] if rgb else 1
        y, x = (shape[-3], shape[-2]) if rgb else (shape[-2], shape[-1])
        z = shape[0] if (rgb and ndims == 4) or (not rgb and ndims == 3) else 1
    # (the write's GPU work may still read the data after an error that says so: the data given and any copy made of it
    # here kept until the library finds that work ended (as a read's outs), so that no pool hands their memory
    # on meanwhile, and the GPU memory lent to it; held as
    # a read's outs are, see _read_gpu. GPU memory is lent for the data the write takes, after the copy and its wait)
    threads = _threads(num_threads)
    keep = [given] if data is given else [given, data]
    # (GPU memory lent to the call: decided inline, as in _read_gpu)
    off = _lend_off
    if off is None:
        off = _lend_env()
    nbytes, small, failed, variant = 0, None, None, ()
    if off:
        lend = -1
    else:
        nbytes = x * y * z * spp * (_ITEMSIZE.get(typestr) or _itemsize(typestr))
        # (the compression, the order and whether it is tiled change a write's need, in its keys too: see _Lend)
        variant = (compression, order, bool(tile))
        small = ('w', type(data), nbytes.bit_length()) + variant
        key = _lend_small.get(small)
        # (one made inside another call's work with an allocator: the slow path's, which lends it nothing)
        lend = 1 if key is not None and not _lend_nested() else None
        if lend is None and type(data) in _lend_never and 'torch' not in sys.modules and 'cupy' not in sys.modules:
            lend = -1
    if lend is not None:
        # (a small call's own GPU, not key's: a kind found small on one GPU is small on all; None: it cannot be told)
        device = _lend_device(data) if lend > 0 else None
        outcome = [None, 0, 0, False]
        _in_gpu_calls[id(outcome)] = (outcome, keep)
        try:
            pybind11_write_tiff_gpu(file_name, ptr, typestr, x, y, z, spp, compression, order == 'F', tile, threads, handle,
                                    (outcome, keep, _kept_after_lost_work, _in_gpu_calls),
                                    lend if device is None else lend | _lend_nothing_cached(device, _lend_small_chain(device, key[1])))
        except BaseException as e:
            _gpu_call_ended(e, outcome, keep)
            # (its own error from the library, no work left running: a small call's is the slow path's, for its run once
            # more; else the call got past the library's check of set-aside work, as one that worked)
            own = type(outcome[0]) is str and not _work_may_run(outcome[0])
            if own and (lend == -1 or not isinstance(e, RuntimeError)) and (_lend_kept or _lend_lost):
                _lend_check(data, None)
            if own and lend == 1 and isinstance(e, RuntimeError):
                failed = (outcome[0], outcome[1], outcome[2])
            else:
                if isinstance(e, RuntimeError):
                    _raise_gpu_error(e, off, os.fsdecode(file_name))
                raise
        else:
            if lend == 1:
                if outcome[_LEND_START_ITEM] and device is not None:
                    _lend_nothing_refresh(device, _lend_small_chain(device, key[1]))
                if outcome[1] >= _LEND_MIN:
                    _lend_grew(small, outcome[1])
                if _lend_lost or _lend_kept:
                    _lend_check(data, None)
            elif _lend_kept or _lend_lost:
                _lend_check(data, None)
            return
        finally:
            if outcome[0] is not True and _outcome_lost(outcome):
                # (its work may still run, or its outcome is not known: lending paused on its GPU, as on the slow path, with
                # CPPTIFF_GPU_LEND=0 too, for _gpu_lost_work, and the outs or data entered for release where the library
                # said so. Here and not above: an interrupt that came while the library ran is raised as the except
                # clause begins, which then does nothing. One that comes in this clause before the pause is noted, some 100
                # bytecodes, still leaves none: the memory stays kept, and the library itself refuses the calls after it)
                _lend_lose_mem(data)
                if _outcome_said(outcome):
                    _lend_kept_memory(keep)

    def recheck():
        # (after a wait in line: the data's library's current stream, and the stream given, as _read_gpu)
        _check_current_stream(given, 'write')
        if stream_given:
            device = _lend_device(data)
            if device is not None:
                _gpu_library_call('the stream given could not be checked',
                                  lambda: _check_named_stream(handle, device, 'write on given'), relaxed=True)
    if stream_given:
        recheck()

    def run(lend, lptr, nb, book):
        pybind11_write_tiff_gpu(file_name, ptr, typestr, x, y, z, spp, compression, order == 'F', tile, threads, handle, book,
                                lend, lptr, nb)
    try:
        _lent_call(run, data, 'w', nbytes, handle, keep, small, failed, False, recheck, variant)
    except GpuError:
        raise
    except RuntimeError as e:
        _raise_gpu_error(e)
        raise
