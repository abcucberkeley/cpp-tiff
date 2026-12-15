import itertools
import numpy as np
import operator
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from .cpptiff import pybind11_read_tiff, pybind11_write_tiff, pybind11_get_image_shape, pybind11_default_threads
from .cpptiff import pybind11_read_shape, pybind11_read_tiff_gpu, pybind11_gpu_available, pybind11_gpu_set_nvcomp
from .cpptiff import pybind11_write_tiff_gpu, pybind11_gpu_release_buffers, pybind11_gpu_nvcomp_version
from .cpptiff import pybind11_gpu_relax_capture_mode, pybind11_gpu_restore_capture_mode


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
    """Read a TIFF file into a NumPy array.

    order='C' (the default) returns (z, y, x), or (z, y, x, c) for RGB and RGBA
    files, C-contiguous. order='F' returns the array MATLAB's parallelReadTiff
    returns: (y, x, z), or (y, x, c, z), F-contiguous, filled in that layout as
    the file is decoded (no copy). Either way a single slice comes back without
    its z axis: (y, x[, c]).

    z_range: one slice, or [start, end) as a sequence of two (a list, tuple or
    NumPy array); 0-based, end excluded. By default every slice.
    num_threads: the threads this call uses (by default OMP_NUM_THREADS, or
    every CPU). The GIL is released while reading, so reads from several Python
    threads run at once: give each a share of the CPUs.
    out: a NumPy array to read into instead of a new one, of the shape read_tiff
    returns (or with a z axis of 1 for a single slice) and the file's data type,
    writeable and C-contiguous (F-contiguous for order='F'). It is returned.
    out can also be GPU memory: a CuPy array, a PyTorch tensor on a CUDA device,
    or anything with __cuda_array_interface__. The strips' stored bytes are then
    read, copied to the GPU and decompressed there (zstd and deflate with nvCOMP,
    LZW with cpp-tiff's own GPU decoder, or on the CPU with CPPTIFF_GPU_LZW=0;
    other codecs on the CPU; without nvCOMP, zstd and deflate on the CPU too),
    with the GPU work on stream (a PyTorch or CuPy stream, or a CUDA stream
    handle), after the work queued there before, and done when this returns. By
    default stream is the current stream of out's library: PyTorch's on the
    tensor's device for a tensor, CuPy's on the array's device for a CuPy array
    and for gpu=True; for other GPU memory the stream its
    __cuda_array_interface__ names (version 3's 'stream': 1 the legacy default
    stream, 2 the per-thread default stream), and the default stream when it
    names none. gpu=True returns a new CuPy array read that way. Needs an NVIDIA
    GPU and its driver; nvCOMP (pip install "cpp-tiff[gpu]") decompresses zstd
    and deflate on the GPU. See gpu_available(). An error that says "its work
    may still write into out" (after "the GPU did not finish this read within
    CPPTIFF_GPU_TIMEOUT", seconds of the read's own GPU work, by default 30 plus
    1 per 50 MB, or after "could not confirm that the GPU finished this read" and
    a CUDA error) means that its GPU work may still write into out: keep out alive
    and do not reuse it. Failures of the GPU path itself (these, no GPU, CUDA and
    nvCOMP errors, and others: see GpuError) raise cpptiff.GpuError, whose
    work_may_still_run says whether out may still be written. cpp-tiff keeps a reference to such outs itself (gpu=True's
    too), for the life of the process. That work runs on cpp-tiff's own streams
    (the read queues nothing on stream but an event, and for a file read on the
    CPU instead, its copy, which the read waits for with no limit). Until it ends, GPU reads
    and writes begun after the read returned fail at once with "the GPU is still
    running the work of an earlier call that timed out, ..." (they touch no GPU
    memory), and then work again; reads and writes already under way in other
    threads end on their own clock. CPPTIFF_GPU_TIMEOUT bounds a read's own GPU
    work, not the work queued on stream before it, CUDA's setup on the process's
    first GPU read or write (loading the kernels, first allocations) nor
    freeing, at the read's end, the buffers it outgrew (not done while another
    GPU call is under way or the work of one that timed out may run), which can
    wait while other work fills the GPU. GPU reads run beside CUDA graph
    captures (torch.cuda.graph, CuPy's begin_capture) in any thread and leave
    them valid; one whose stream (by default out's library's current stream) is
    being captured, or is the legacy default stream while a stream that is not
    non-blocking is being captured (a CuPy Stream()), raises GpuError before it
    queues anything: pass stream= a non-blocking stream that is not being
    captured (README.md).
    """
    file_name = _file_name(file_name)
    order = _order(order)
    z_range = _z_range(z_range)
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f'{os.fsdecode(file_name)} does not exist!')
    if gpu or (out is not None and _cuda_array(out) is not None):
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
    """Write data as a TIFF file, one page per slice.

    order='C' (the default): grayscale data is (z, y, x) or (y, x); RGB and RGBA
    data has its 3 or 4 color samples last, (z, y, x, c), or (y, x, c) for one
    image. order='F': the layout MATLAB's parallelWriteTiff takes, (y, x, z) or
    (y, x), and (y, x, c, z) or (y, x, c) for color; F-contiguous data is written
    as it is, without a copy. The same values give the same file either way.
    rgb=None treats 4D data as color and anything else as grayscale, so a single
    color image needs rgb=True.

    compression: 'lzw' (the default), 'zstd' or 'none', in any case (None is
    'none'). Data in the other byte order is converted first.
    num_threads: the threads this call uses, as for read_tiff (the GIL is
    released while writing).

    Every slice's directory goes at the start of the file, before the image
    data, and a write cut short holds exactly the slices that were finished.
    On macOS the file has the classic layout instead, each slice's directory
    after its data: there, linking each finished slice made the write wait for
    the disk at its end.

    data in GPU memory (a CuPy array, a PyTorch tensor on a CUDA device, or
    anything with __cuda_array_interface__) is written from the GPU: zstd strips
    are compressed there (with nvCOMP: pip install "cpp-tiff[gpu]"), and the file
    reads as the CPU writer's (LZW and uncompressed files are the CPU writer's,
    byte for byte; without nvCOMP zstd strips are compressed on the CPU). The GPU
    work goes on stream (a PyTorch or CuPy stream, or a CUDA stream handle; by
    default the current stream of the data's library, on the data's device,
    where the work that made the data most likely went, or for other GPU memory
    the stream its __cuda_array_interface__ names, as for read_tiff), after the
    work queued there before, and is done when this returns. An error that says
    "its work may still read the data" (a timeout, or a CUDA error while waiting,
    as for read_tiff; later GPU calls then fail at once until that work ends)
    means that its GPU work may still read the data: keep it
    alive and unchanged (cpp-tiff keeps a reference to it, and to a copy it made
    of it, for the life of the process). Failures of the GPU path itself raise cpptiff.GpuError (see
    read_tiff). GPU writes run beside CUDA graph captures as GPU reads do
    (read_tiff); one whose data's library's current stream is being captured
    (inside torch.cuda.graph on this thread) raises GpuError before it copies,
    waits for or queues anything, whatever stream it is given.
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
# several times slower)
_pools = {}
_pools_lock = threading.Lock()
_pools_pid = os.getpid()


def _pool(threads_per_read):
    global _pools_pid
    with _pools_lock:
        # (a forked child has the pools but none of their threads: it makes its own)
        if os.getpid() != _pools_pid:
            _pools.clear()
            _pools_pid = os.getpid()
        pool = _pools.get(threads_per_read)
        if pool is None:
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
            pool = _pools[threads_per_read] = ThreadPoolExecutor(max_workers=max(cpus, 1),
                                                                 thread_name_prefix=f'cpptiff{threads_per_read}')
        return pool


# Bytes of file a read's thread works on: files up to this size are read with one
# thread each, larger ones with a thread per this many. (A file's size is known
# without opening it, unlike its dimensions.)
_BYTES_PER_THREAD = 16 << 20


def read_tiff_batch(requests, num_threads=None, order='C', gpu=False, stream=None):
    # Read many files (or slice ranges of them) at once, as reading them one after
    # another with read_tiff does, but with the reads overlapping (the GIL is
    # released while reading): the way to read a batch of files when each is small
    # or the storage is slow. requests: a list of file names, or of
    # (file_name, z_range) or (file_name, z_range, out) tuples, where z_range and
    # out may be None. Returns the arrays, in the order of the requests, in the
    # layout order gives (as for read_tiff).
    # num_threads: the threads the batch uses (by default, as for read_tiff,
    # OMP_NUM_THREADS, or every CPU). Each read gets a thread per 16 MB of file (at
    # least one, at most all of them), and as many reads as the threads allow run
    # at once.
    # With gpu=True, or GPU memory as outs (see read_tiff), the batch goes to the GPU
    # together, which decompresses all of its strips at once, on stream: by default
    # the first out's stream as read_tiff picks it (CuPy's current stream for
    # gpu=True), after which the work on the other outs' streams is waited for. On an
    # error that says "its work may still write into out", keep the outs alive and
    # do not reuse them (see read_tiff; cpp-tiff keeps references to them too).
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

    futures = [_pool(each).submit(reader, each) for each in threads]
    # (a failed read's error is raised once the reads under way have ended)
    wait(futures)
    for f in futures:
        f.result()
    return results


def get_image_shape(file_name, order='C'):
    """The shape read_tiff returns for the whole file, without reading it:
    (z, y, x), or (z, y, x, c) for RGB and RGBA files, and with order='F'
    MATLAB's (y, x, z) or (y, x, c, z). z is 1 for a single image, whose z axis
    read_tiff leaves out."""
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


def _stream_handle(stream):
    # A CUDA stream's handle: of a PyTorch stream (cuda_stream), a CuPy stream (ptr), or an int
    if stream is None:
        return 0
    for attr in ('cuda_stream', 'ptr'):
        if hasattr(stream, attr):
            return int(getattr(stream, attr))
    if isinstance(stream, int):
        return stream
    raise TypeError(f'stream must be a PyTorch or CuPy stream, or a CUDA stream handle, not {stream!r}')


def _cai_stream(a):
    # The stream __cuda_array_interface__ (version 3 and later) names for GPU memory a, whose work the consumer must
    # order its own after: a handle, 1 the legacy default stream, 2 the per-thread default stream (which the driver
    # API takes as they are); None when it names none
    cai = getattr(a, '__cuda_array_interface__', None)
    if not cai or cai.get('version', 0) < 3:
        return None
    st = cai.get('stream')
    if st is None:
        return None
    if isinstance(st, bool) or not isinstance(st, int) or st == 0:
        raise ValueError(f"__cuda_array_interface__ names stream {st!r}: it must be None, 1, 2 or a stream's handle, not 0")
    return st


def _stream_of(a):
    # The stream the work on GPU memory a goes after, by default: a stream object of its library (PyTorch's current
    # stream on the tensor's device, CuPy's on the array's device), or a handle (what its __cuda_array_interface__
    # names), or None (the default stream)
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        return torch.cuda.current_stream(a.device)
    if module == 'cupy':
        import cupy
        with a.device:
            return cupy.cuda.get_current_stream()
    return _cai_stream(a)


def _same_stream(h1, h2):
    # (0 and 1 are both the legacy default stream)
    return (h1 or 1) == (h2 or 1)


def _wait_stream(a, stream):
    # The work queued for GPU memory a done (its library's stream waited for), where the call's GPU work goes on another
    # stream; a stream only __cuda_array_interface__ names cannot be waited for from here
    module = type(a).__module__.split('.')[0]
    if module in ('torch', 'cupy'):
        stream.synchronize()
    else:
        raise ValueError('outs whose __cuda_array_interface__ names different streams: read them in batches of one stream, '
                         'or pass stream= (and order the outs\' work before it yourself)')


_nvcomp_looked = False


def _find_nvcomp():
    # nvCOMP from its pip package, for the library to load, found from pip's record of the files it installed
    # (importing the package fails where another package named nvidia hides it, as in NVIDIA's PyTorch
    # containers): the CUDA 12 build first, which the gpu extra installs and which runs on every GPU from Volta
    # on (CUDA 13 builds need a Turing or newer one), then the CUDA 13 one and the older nvidia-nvcomp layout.
    # CPPTIFF_NVCOMP_LIBRARY, when set, comes first.
    global _nvcomp_looked
    if _nvcomp_looked:
        return
    _nvcomp_looked = True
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
    """(True, '') when reads into GPU memory and writes from it can run here: there is an NVIDIA GPU of compute
    capability 7.0 (Volta) or newer and a driver that works (it is started, so a child made by fork() after this call
    cannot use the GPU); (False, why) when not (a read or write whose memory is on an older GPU fails saying so).
    nvCOMP (pip install "cpp-tiff[gpu]") is not needed for this: GPU reads and writes load it when they first have
    zstd or deflate strips to decompress, or zstd strips to compress, and without it (or with a version other than 5
    or 6) do those on the CPU, which the first such read or write in a process says once on stderr
    (CPPTIFF_GPU_STRICT=1 makes them fail instead, CPPTIFF_GPU_PROFILE=1 shows it); gpu_nvcomp_version() tells whether
    it is in use."""
    _find_nvcomp()
    return pybind11_gpu_available()


def gpu_nvcomp_version():
    """The nvCOMP that reads into GPU memory and writes from it use: (version, '') with its version as
    'major.minor.patch' (from nvcompGetProperties, e.g. '6.1.0'), or (None, why) when there is none, with why saying
    which: no usable NVIDIA driver, nvCOMP not found, a version other than 5 or 6, functions missing, turned off by
    CPPTIFF_NVCOMP=0 (read once, at the first load: nvCOMP is then not loaded even where it is installed), a child
    made by fork() after the parent used CUDA, or a build for CUDA 13 (nvidia-libnvcomp-cu13) that does not run on
    device 0 (CUDA's first device of those the process sees: a GPU older than Turing, compute capability 7.5) or under
    the driver (one for an older CUDA), where reads and writes on that GPU do without it. It finds and loads nvCOMP as a read with zstd strips would (the gpu extra's
    nvidia-libnvcomp-cu12 package, or CPPTIFF_NVCOMP_LIBRARY), and starts CUDA (see gpu_available()); the load is
    tried once, so the answer stays the same for the process. With None, zstd and deflate strips are decoded, and zstd
    strips compressed, on the CPU (GPU reads and writes still work, often much more slowly), and the first read or
    write in the process that does so prints one line saying so to stderr ("cpp-tiff: nvCOMP is not available
    (why), ..."); CPPTIFF_GPU_STRICT=1 makes such reads and writes fail instead (and only those: reads and writes that
    go to the CPU for other reasons, such as damaged data, still do)."""
    _find_nvcomp()
    return pybind11_gpu_nvcomp_version()


def gpu_release_buffers():
    """Free the GPU memory (and pinned host memory) that reads into GPU memory and writes from it keep for the next
    call: buffers for two parts of a read or write, which after writes of zstd strips are several GB of GPU memory. The
    next GPU read or write makes new ones, and asks the driver for the GPU's free memory, which can wait for seconds
    beside another process that frees and allocates much GPU memory (README.md): do not call this in a loop. While
    another GPU read or write is under way in another thread, this frees nothing and returns at once (a free could wait
    for that call's GPU work). Buffers set aside after a read or write whose GPU work may still run (an error saying
    "its work may still write into out" or "its work may still read the data") are not freed but used again once that
    work ends; while it runs, this frees nothing and returns at once too. A GPU call that starts while it frees waits
    for it. The arrays cpp-tiff kept for such a call (gpu=True's, outs, the data of a write and the copies a write
    makes) stay allocated for the life of the process."""
    pybind11_gpu_release_buffers()


def _read_gpu(requests, order, num_threads, stream):
    # requests: (file_name, z_range, out) with out GPU memory, or None for a new CuPy array; read in one GPU
    # batch. Returns the outs.
    _find_nvcomp()
    outs = []
    for file_name, z_range, out in requests:
        if out is None:
            try:
                import cupy
            except ImportError:
                raise ImportError('gpu=True makes CuPy arrays, and CuPy is not installed (pip install cupy-cuda12x); or '
                                  'pass GPU memory to read into as out= (a PyTorch tensor on a CUDA device, for one)') from None
            shape, dtype = pybind11_read_shape(file_name, z_range or [], order)
            out = _gpu_library_call('the CuPy array to read into could not be made',
                                    lambda: cupy.empty(tuple(shape), dtype=dtype, order=order), relaxed=True)
        elif _cuda_array(out) is None:
            raise TypeError('out must be GPU memory for a read into GPU memory (a CuPy array, a PyTorch CUDA tensor, ...)')
        outs.append(out)
    if stream is None:
        # (the first out's stream, or CuPy's current stream for a new array; the others' work waited for first. None
        # of them may be being captured, nor be the legacy default stream beside a capture that forbids it: checked
        # before anything waits on them)
        for out in outs:
            refused = _check_current_stream(out, 'read')
            if refused is not None:
                raise refused

        def streams():
            first = _stream_of(outs[0])
            h = _stream_handle(first)
            for out in outs[1:]:
                other = _stream_of(out)
                if other is not None and not _same_stream(_stream_handle(other), h):
                    _wait_stream(out, other)
            return first
        stream = _gpu_library_call('the stream to read on could not be found', streams, relaxed=True)
    reqs = []
    for (file_name, z_range, _), out in zip(requests, outs):
        ptr, typestr, shape, c, f = _cuda_array(out)
        if order == 'C' and not c:
            raise ValueError("out must be C-contiguous (or pass order='F' for a (y, x, z) F-contiguous out)")
        if order == 'F' and not f:
            raise ValueError("out must be F-contiguous for order='F'")
        reqs.append((file_name, list(z_range or []), ptr, typestr, list(shape)))
    try:
        pybind11_read_tiff_gpu(reqs, order, _threads(num_threads), _stream_handle(stream))
    except RuntimeError as e:
        # (the read's GPU work may still write into the outs: kept for the life of the process, so that no pool hands
        # their memory on, the arrays made here for gpu=True included)
        if _WORK_MAY_RUN[0] in str(e):
            _kept_after_lost_work.extend(outs)
        _raise_gpu_error(e)
        raise
    return outs


def _current_stream(a):
    # The current stream of GPU data's library (PyTorch's on the tensor's device, or CuPy's on the array's), which the
    # work that made the data most likely went on; None (the default stream) for other data
    return _stream_of(a) if type(a).__module__.split('.')[0] in ('torch', 'cupy') else None


def _gpu_copy(a, order):
    # A C- (or F-) contiguous copy of GPU data, made by its library on its current stream, which is then waited
    # for (the write may go on another stream); other GPU data must be contiguous already
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        dims = list(range(a.dim() - 1, -1, -1))
        b = a.contiguous() if order == 'C' else a.permute(dims).contiguous().permute(dims)
    elif module == 'cupy':
        import cupy
        b = cupy.ascontiguousarray(a) if order == 'C' else cupy.asfortranarray(a)
    else:
        raise ValueError(f"data must be {'C' if order == 'C' else 'F'}-contiguous" + (" (or pass order='F' for (y, x, z) "
                         "F-contiguous data)" if order == 'C' else ''))
    stream = _current_stream(a)
    if stream is not None:
        stream.synchronize()
    return b


def _gpu_copy_call(a, order, relaxed=False):
    # _gpu_copy, its failures of CuPy or PyTorch raised as GpuError (relaxed: see _gpu_library_call)
    return _gpu_library_call('the data could not be copied on the GPU', lambda: _gpu_copy(a, order), relaxed)


# The phrases of an error after which a GPU read's or write's work may still run (a timeout, or a CUDA error while
# waiting for it), and the memory that work may still use, kept for the life of the process
_WORK_MAY_RUN = ('its work may still write into out', 'its work may still read the data')
_kept_after_lost_work = []

# The start of the library's errors of a GPU read or write that failed because the GPU path could not run
# (CPPTIFF_GPU_ERROR_PREFIX in gpureadtiff.h)
_GPU_ERROR_PREFIX = 'GPU: '


class GpuError(RuntimeError):
    """A GPU read or write (read_tiff, read_tiff_batch or write_tiff with GPU memory) that failed because the GPU path
    could not run: no NVIDIA driver or GPU, a GPU older than compute capability 7.0, a child made by fork() after the
    parent used CUDA, a CUDA error, too little GPU or pinned host memory, nvCOMP failing to run, its GPU work not
    finished within CPPTIFF_GPU_TIMEOUT (or a wait for it that ended in a CUDA error), the work of an earlier call that
    timed out still running, CPPTIFF_GPU_STRICT=1 without a usable nvCOMP (a CUDA 13 build on an unsupported GPU or
    driver among them), a stream that cannot be followed beside a CUDA graph capture (the stream being captured, or the
    legacy default stream while a stream that is not non-blocking is being captured, a call's default stream, the
    current stream of out's or the data's library, among them: nothing was queued, and the capture is as it was), or
    CuPy's or PyTorch's own failures in the wrapper (making the CuPy array for gpu=True, finding
    the stream, copying the data of a write). The same file read or written on the CPU may well work. Errors about the
    data (a damaged strip, a file that cannot be read) and the arguments stay plain RuntimeErrors or other exceptions,
    but damaged data that makes nvCOMP fail with a CUDA error or hang comes back as a GpuError. The message starts with
    'GPU: '.
    work_may_still_run: True when the call returned while its GPU work may still run (the message says "its work may
    still write into out" or "its work may still read the data"): that work may still write into out (a read) or read
    the data (a write), which cpptiff then keeps alive for the life of the process; a caller must not reuse that out or
    change that data, so that a retry on the CPU needs a new output. False otherwise."""

    def __init__(self, message):
        super().__init__(message)
        self.work_may_still_run = any(p in message for p in _WORK_MAY_RUN)


def _from_gpu_library(e):
    # Whether an exception came from CuPy or PyTorch (or the CUDA they use): no GPU, out of GPU memory, a child made by
    # fork() after the parent used CUDA, ...
    return (type(e).__module__.split('.')[0] in ('cupy', 'cupy_backends', 'torch') or
            (isinstance(e, RuntimeError) and 'CUDA' in str(e)))


def _gpu_library_call(what, call, relaxed=False):
    # call() (CuPy's or PyTorch's work before or around a GPU read or write), its failures from the GPU library raised
    # as GpuError (nothing of cpptiff's ran: work_may_still_run False), others as they are.
    # relaxed (for calls on GPU memory that allocate or wait: making gpu=True's array, finding and waiting for the outs'
    # streams, copying the data to write or putting it in this machine's byte order): with the thread's CUDA stream
    # capture mode relaxed, as the library's own CUDA calls run. While another thread captures a CUDA graph in global
    # mode (torch.cuda.graph's default), CUDA refuses a thread in the default mode such calls and invalidates the
    # capture; the call is part of this read or write, not of that graph.
    mode = pybind11_gpu_relax_capture_mode() if relaxed else -1
    try:
        return call()
    except GpuError:
        raise
    except Exception as e:
        if _from_gpu_library(e):
            raise GpuError(f'{_GPU_ERROR_PREFIX}{what} ({type(e).__name__}: {e})') from e
        raise
    finally:
        if mode >= 0:
            pybind11_gpu_restore_capture_mode(mode)


def _check_current_stream(a, what):
    # Before a GPU read given no stream or a GPU write does any GPU work of the wrapper's own (waiting for, copying or
    # converting the data on its library's current stream, the call's default stream): GpuError (nothing queued:
    # work_may_still_run False) when that stream is being captured into a CUDA graph (inside torch.cuda.graph on this
    # thread: a copy would be recorded into the caller's graph instead of run, and the call's own event there would be
    # captured). When that stream is the legacy default stream while a stream that is not non-blocking is being captured
    # (which CUDA lets nobody use then), the GpuError is returned instead, for the caller to raise before the wrapper's
    # first GPU work on it, if it does any (data written as it is, on a stream given, needs none). what: 'read' or
    # 'write'. Asking is allowed beside a capture and leaves it as it was. Other GPU memory than CuPy's and PyTorch's:
    # None (the library checks the stream its __cuda_array_interface__ names).
    module = type(a).__module__.split('.')[0]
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
            with torch.cuda.device(a.device):
                capturing = query() if query is not None else False
        elif module == 'cupy':
            import cupy
            with a.device:
                query = getattr(cupy.cuda.get_current_stream(), 'is_capturing', None)
                capturing = query() if query is not None else False
        else:
            return None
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
                            "non-blocking). Nothing was queued, and the capture is as it was: pass stream= a non-blocking stream, or "
                            f"read once the capture has ended ({type(e).__name__}: {e})")
        elif _from_gpu_library(e):
            raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of {whose} could not be checked ({type(e).__name__}: {e})") from e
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


def _raise_gpu_error(e):
    # e (a RuntimeError from the library) raised again as a GpuError when its message says the GPU path could not run
    message = str(e)
    if message.startswith(_GPU_ERROR_PREFIX):
        raise GpuError(message) from None


def _write_gpu(file_name, data, compression, tile, rgb, num_threads, order, stream):
    # write_tiff of GPU memory (see write_tiff)
    given = data
    _find_nvcomp()
    # (raised before the wrapper's first GPU work, if it does any)
    legacy = _check_current_stream(data, 'write')
    if stream is None:
        stream = _gpu_library_call('the stream to write on could not be found', lambda: _stream_of(data))
    _, typestr, shape, c, f = _cuda_array(data, 'data')
    if typestr[0] == '>' and type(data).__module__.split('.')[0] == 'cupy':
        if legacy is not None:
            raise legacy
        data = _gpu_library_call('the data could not be put in this machine\'s byte order on the GPU',
                                 lambda: data.astype(data.dtype.newbyteorder('=')), relaxed=True)
        _, typestr, shape, c, f = _cuda_array(data, 'data')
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
    if not (c if order == 'C' else f):
        if legacy is not None:
            raise legacy
        data = _gpu_copy_call(data, order, relaxed=True)
    ptr, typestr, shape, c, f = _cuda_array(data, 'data')
    if order == 'F':
        y, x = shape[0], shape[1]
        spp = shape[2] if rgb else 1
        z = shape[3] if rgb and ndims == 4 else shape[2] if not rgb and ndims == 3 else 1
    else:
        spp = shape[-1] if rgb else 1
        y, x = (shape[-3], shape[-2]) if rgb else (shape[-2], shape[-1])
        z = shape[0] if (rgb and ndims == 4) or (not rgb and ndims == 3) else 1
    try:
        pybind11_write_tiff_gpu(file_name, ptr, typestr, x, y, z, spp, compression, order == 'F', tile,
                                _threads(num_threads), _stream_handle(stream))
    except RuntimeError as e:
        # (the write's GPU work may still read the data: the data given and any copy made of it here kept for the life
        # of the process, so that no pool hands their memory on)
        if _WORK_MAY_RUN[1] in str(e):
            _kept_after_lost_work.extend([given] if data is given else [given, data])
        _raise_gpu_error(e)
        raise
