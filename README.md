# cpp-tiff
An efficient parallel Tiff reader/writer that utilizes LibTIFF and OpenMP.

Coding agents (and people) building, testing or changing cpp-tiff: see [AGENTS.md](AGENTS.md).

## Python

A Python version of cpp-tiff is available through pip

### Prerequisites

#### Python
1. Python version 3.9-3.15

#### OS
Linux: x86-64 with glibc 2.26 or newer (`ldd --version` shows it)

Mac Apple Silicon (M1, M2, etc.): macOS 13 or newer is required

Mac Intel: Support has been discontinued as of v1.5.0

Windows: Windows 10 or newer is required

### Installation
````
pip install cpp-tiff
````

#### With GPU reads and writes
Reading straight into GPU memory and writing from it need Linux, an NVIDIA GPU (Volta or newer) and its driver. The gpu extra also installs nvCOMP (version 5 or 6), which decompresses zstd and deflate and compresses zstd on the GPU. Without it those are done on the CPU. LZW and uncompressed files do not need it (see "Read straight into GPU memory" and "Write from GPU memory" below)
````
pip install "cpp-tiff[gpu]"
# gpu=True returns CuPy arrays, so it also needs CuPy (reading into PyTorch tensors does not)
pip install cupy-cuda12x
````

### Usage

#### Read and Write a tiff file
````
import cpptiff
im = cpptiff.read_tiff('filename.tif')
# Do some processing here
cpptiff.write_tiff('outputFilename.tif', im)
````

The reader returns a zyx numpy array for the given tiff file (zyxc for RGB/RGBA tiffs, with the color channel last, whether the file stores the colors interleaved or as separate planes). A single slice has no z axis: yx, or yxc

**What it reads**
- Samples of 8, 16, 32 or 64 bits: not 1-bit masks, not packed 12-bit camera data.
- Uncompressed files and LZW, zstd, deflate or PackBits compression: not JPEG, JPEG XL, PNG, WebP or LZMA.
- Every page of the file becomes one slice, in the file's order, so all pages must have the same size and data type. An ImageJ or OME hyperstack comes back as one z axis: reshape it to its channels and times yourself.
- Only the pixels, as they are stored (a color-mapped image gives its indices). Axes, pixel sizes and other metadata are neither returned nor written.

A page that does not fit the first one, or that it would read wrong, raises an error that names it by its number, from 0 ("Directory 3 holds ..."): complex numbers (complex128 gives a more general error), YCbCr colors with subsampled chroma, a volume in one page (ImageDepth or TileDepth above 1), another data type than the first page's, or strips or tiles that were never written (offset 0, as in sparse files). Reads of other slices still work.

In deflate files the checksum of each strip or tile is checked, since 1.10.0 also where damaged data are longer than their strip, and a wrong one raises an error, as do data longer than 16 strips. Not checked are strips stored without a checksum, and a strip that could hold over 2 % more rows than the image has (the last one, or the only one) if its data go on for more than 2 % of the image, as where a writer fills it up. LZW, zstd and uncompressed data as cpp-tiff writes them hold no checksum, so small damage there can go unnoticed.

An image that is read while another program rewrites the file in place can hold bytes of both versions, or zeros, or be shorter or longer, without an error. (A stack that another program only makes longer reads with the slices it had when the read began, or also some of those added since. Only where the read meets the link to a new slice just as it is being written can it fail, or, more rarely, end early or hold a wrong slice without an error: read the file again once it is finished where that matters.) On macOS a file that another program cuts short while it is being read can end the process. Write a new file and rename it into place instead, and not while the old one is being read: such a read can hold slices of both. A GPU read also doesn't notice an image of another shape or type if it takes as many bytes. (In C++, `readTiffParallel`, `readTiffParallel2D` and the other functions that take only x, y and bits go by the samples per pixel of the image they find first, so size their output for that image.)

**What it writes:** a zyx (or yx) array of integers of 8, 16, 32 or 64 bits or floats of 16, 32 or 64 bits. Convert masks first: `mask.astype('uint8')`. A zyxc array is written as RGB or RGBA (3 or 4 colors last); a single yxc color image needs rgb=True, since a 3D array is otherwise written as a stack of grayscale images. It always makes a new file (a BigTIFF, which can pass 4 GB): a file of that name is replaced, and folders that are missing are made.

The compression is 'lzw' by default, or 'zstd' or 'none' (in any case) as the third argument. Not every program reads zstd files: MATLAB's imread does not. Passing a tile size (a multiple of 16) writes square tiles instead of strips

File names can be strings or path objects such as pathlib.Path. On Linux and macOS a name that starts with ~ or ~name is in that home folder, as a shell expands it; nothing else in a name is expanded

#### Write with zstd compression, or in tiles
````
import cpptiff
im = cpptiff.read_tiff('filename.tif')
cpptiff.write_tiff('outputFilename.tif', im, 'zstd')
cpptiff.write_tiff('tiledFilename.tif', im, tile=256)
````
The writer puts every slice's directory at the start of the file, before the image data, so that a stack of many slices opens with one read of its directories instead of one read per slice: cold from network storage, a stack of 256 slices opened 67 to 101 times as fast and one of 10,000 slices 59 to 260 times (read whole, 5 to 17 times as fast), and stacks of many small slices are written faster too. It is the same TIFF to every reader: libtiff, MATLAB, Fiji and Bio-Formats read it as they read the classic layout.

A write cut short holds only whole slices: those finished by then, of which the last few can be missing. (The C++ and MATLAB writers write the classic layout, each slice's directory after its data, in mode 'wc'. In that layout, reading such a file takes a slice range: without one, cpp-tiff says that the file is cut short and how many slices it holds.) On macOS the writer writes the classic layout, because there linking each finished slice into the directories made the write wait for the disk at its end; the C++ and MATLAB writers put the directories first there in mode 'wf'.

#### Write an RGB or RGBA tiff file
````
import numpy as np
import cpptiff
# A stack of RGB images is zyxc with 3 colors (4 for RGBA)
im = np.zeros((10, 512, 512, 3), dtype=np.uint8)
cpptiff.write_tiff('rgbStack.tif', im)
# A single RGB image is yxc
cpptiff.write_tiff('rgbImage.tif', im[0], rgb=True)
````

#### Read a single slice of a tiff file
````
import cpptiff
# Read the first slice: (y, x), or (y, x, c) for RGB/RGBA
im = cpptiff.read_tiff('filename.tif', 0)
# The file's data type
dtype = im.dtype
````

#### Read a specified slice range of a tiff file
The range is [start, end): 0-based, with the end excluded, as a list, tuple, range or NumPy array
````
import cpptiff
# Read the first two slices
im = cpptiff.read_tiff('filename.tif', [0, 2])
````

#### Read and write MATLAB's (y, x, z) layout
order='F' reads into the column-major (y, x, z) array MATLAB's parallelReadTiff returns ((y, x, c, z) for RGB/RGBA), filled in that layout as the file is read, with no copy. write_tiff with order='F' takes that layout, and writes the same file as for the (z, y, x) array, without a copy when the array is Fortran-ordered
````
import cpptiff
im = cpptiff.read_tiff('filename.tif', order='F')   # (y, x, z), Fortran-ordered
cpptiff.write_tiff('outputFilename.tif', im, order='F')
````

#### Get the shape of a tiff file without reading the image
The shape is (z, y, x) or (z, y, x, c), or with order='F' (y, x, z) or (y, x, c, z)
````
import cpptiff
im_shape = cpptiff.get_image_shape('filename.tif')
````

#### Files that are cut short
A file that is cut short, such as a copy that stopped or a recording that crashed, raises `cpptiff.CutShortError` (a `RuntimeError`) in `read_tiff` and `get_image_shape`, instead of giving a shorter stack. Its `slices` attribute says how many slices can still be read, and `read_tiff(file, z_range=(0, e.slices))` reads them (if `e.slices` is 0, there are none). If the missing end is filled with zeros, as when space was reserved for the whole file before the copy stopped, a shorter stack can still come back without an error in a few cases.

#### Read many files at once
read_tiff_batch reads a list of files (or slice ranges of them) with the reads overlapping, which is much faster than reading them one after another when each file is small. It returns the arrays in the order of the requests
````
import cpptiff
ims = cpptiff.read_tiff_batch(['a.tif', ('b.tif', [0, 2])])
````

#### Threads and reading into an existing array
By default every call uses all CPUs (or OMP_NUM_THREADS). num_threads sets the threads of one call, and since reads and writes release the GIL, calls from several Python threads run at once. out reads into an existing array (of the shape read_tiff returns and the file's data type, C-ordered, or Fortran-ordered with order='F') instead of a new one

**Several processes on the same CPUs** (multiprocessing, PyTorch DataLoader workers, several scripts): pass `num_threads`, the CPUs they share divided by the number of processes (more of them for a process that reads or writes much more than the others). Otherwise, on Linux, their threads wait for one another: four processes reading 512 x 512 LZW images on 8 CPUs read 143 images a second in all, where one process alone read 4,880 and four with `num_threads=2` read 5,700; with 50-slice stacks they fell a third below one process alone. With 2, 4 and 8 processes on 16 and 24 CPUs (an Intel and an AMD machine), dividing the CPUs this way made them 80 to 260 times faster in all on 512 x 512 LZW reads, 2.3 to 11 times on 50-slice stacks and 8 to 46 times on 512 x 512 LZW writes. Count the CPUs with `len(os.sched_getaffinity(0))`, not `os.cpu_count()`, and don't divide them when each process has CPUs of its own (`srun` tasks, `taskset`).

**PyTorch DataLoader workers:** pass `num_threads` there too. Without it, on Linux, a worker's calls use one thread if your program imported torch before cpptiff, as PyTorch's own do, and every CPU if it imported cpptiff first. Workers cannot use the GPU if they are forked, the default on Linux before Python 3.14, after your program has used it: give the DataLoader `multiprocessing_context='spawn'` when they read into GPU memory (see "Processes made by fork()" below).

**Free-threaded Python** (3.14t, 3.15t): importing cpptiff turns the GIL on again, and Python says so in a RuntimeWarning, unless you start it with `PYTHON_GIL=0` or `-X gil=0`. With the GIL off, cpp-tiff is tested only in part.

**Several interpreters in one process:** on Python 3.9 to 3.11 cpptiff can't be imported only in a second interpreter of a process: the import waits for good, as with any pybind11 module.

**Before the program ends,** join the threads that read or write. A call that a daemon thread is still in is cut off as the process ends, and a write then leaves an unfinished file. A GPU call that is still in nvCOMP at that moment can crash. On Windows, let running reads and writes finish before the program ends: ending it while the compiler's thread libraries start or end threads can hang the process.
````
import numpy as np
import cpptiff
im = cpptiff.read_tiff('filename.tif', num_threads=4)
cpptiff.read_tiff('filename.tif', out=im)
cpptiff.write_tiff('outputFilename.tif', im, num_threads=4)
````

#### Read straight into GPU memory
Use this for data you need on the GPU anyway. The file's compressed bytes are copied to the GPU and decompressed there, which saves decompressing on the CPU and copying the full-size image. The values are the same as read_tiff's, in either order. Linux only for now
````
import cpptiff
# A CuPy array instead of a NumPy array (needs CuPy: pip install cupy-cuda12x)
im = cpptiff.read_tiff('filename.tif', gpu=True)
im = cpptiff.read_tiff('filename.tif', [0, 2], order='F', gpu=True)

# Or read into GPU memory you have: a CuPy array, a PyTorch CUDA tensor, or anything with __cuda_array_interface__
import torch
# (dtype: the file's data type, here uint16; any other raises ValueError)
out = torch.empty(cpptiff.get_image_shape('filename.tif'), dtype=torch.uint16, device='cuda')
cpptiff.read_tiff('filename.tif', out=out)

# A batch goes to the GPU together, which is what GPUs do best
ims = cpptiff.read_tiff_batch(['a.tif', ('b.tif', [0, 10])], gpu=True)

# Whether GPU reads and writes can run here (a working driver, compute capability 7.0 or newer), and if not, why
ok, why = cpptiff.gpu_available()
# The nvCOMP they use, e.g. ('6.1.0', ''), or (None, why)
version, why = cpptiff.gpu_nvcomp_version()
````
- **Where the work is done.** A TIFF slice is stored in strips (or tiles), each compressed on its own. zstd and deflate strips are decompressed with nvCOMP, NVIDIA's compression library, and LZW strips with cpp-tiff's own GPU decoder. Other compressions, and zstd and deflate without nvCOMP, are decompressed on the CPU.
- **out** must be in this machine's byte order (a big-endian CuPy view raises ValueError). The outs of a batch must all be on one GPU.
- **Order of GPU work.** A CUDA stream is a queue of GPU work. A read starts after the work already queued on the current stream of out's library: PyTorch's for a tensor, CuPy's for a CuPy array and for gpu=True. For other memory it is the stream its `__cuda_array_interface__` names. Pass `stream=` to choose another; gpu=True then makes its array on that stream. A batch goes on its first out's stream and waits on the GPU for the other outs' streams.
- **Damaged files** fail as they do in read_tiff, as far as the checks find the damage. zstd strips usually hold no checksum (libtiff's and cpp-tiff's do not), so a damaged zstd file often gives wrong values without an error, on the CPU too, and on the GPU somewhat more often still; the wrong values can differ between the two. Sound files are not affected.

#### Write from GPU memory
write_tiff also takes data in GPU memory: a CuPy array, a PyTorch CUDA tensor, or anything with `__cuda_array_interface__`. Linux only for now
````
import cupy
import torch
import cpptiff
im = cupy.random.randint(0, 1000, (100, 512, 512), dtype=cupy.uint16)
cpptiff.write_tiff('filename.tif', im, 'zstd')
# The write starts after the work queued on the current stream of the data's library, or on stream=
torch_tensor = torch.zeros((100, 512, 512), dtype=torch.uint16, device='cuda')
cpptiff.write_tiff('filename.tif', torch_tensor, 'zstd', stream=torch.cuda.current_stream())
````
- **zstd** strips are compressed on the GPU with nvCOMP, which has one compression level. The file reads the same as one written from the CPU, but its compressed bytes differ.
- **LZW and uncompressed** strips are copied back a part at a time and written by the CPU. These files are the same, byte for byte, as write_tiff's of the same data in host memory.
- **Tiled** writes are copied back whole and written by the CPU.

#### nvCOMP
The gpu extra installs nvCOMP, and cpptiff finds it by itself. Without it GPU reads and writes still work, but zstd and deflate are done on the CPU, often much more slowly. The first such call says so once on stderr ("cpp-tiff: nvCOMP is not available (why), ...").

`CPPTIFF_GPU_STRICT=1` makes such calls fail instead, also where nvCOMP has too little GPU memory. Damaged files still go to the CPU. The extra installs nvCOMP's CUDA 12 build. The CUDA 13 build (nvidia-libnvcomp-cu13) needs a Turing GPU (compute capability 7.5) or newer and a driver for CUDA 13.

#### When a GPU read or write fails
If the GPU could not do the work, the call raises `cpptiff.GpuError`, a RuntimeError whose message starts with "GPU: ". Reasons are, for example, no usable GPU or driver, a CUDA error, too little GPU memory or a timeout. The same file may well work on the CPU:
````
try:
    im = cpptiff.read_tiff('filename.tif', out=out)
except cpptiff.GpuError as e:
    if e.work_may_still_run:
        print('do not use out again: the GPU may still write into it')
    im = cpptiff.read_tiff('filename.tif')   # on the CPU, into a new NumPy array
````
- **work_may_still_run** is True when the GPU may still be working for the failed call, usually after a timeout. Keep out (or the data being written) alive, and do not reuse or change it.
- **After a timeout** GPU calls on that GPU fail at once until the stuck work ends, and then work again. Calls on other GPUs go on. If the work never ends, only restarting the process helps.
- **After a timeout, read that file on the CPU,** not on another GPU: nvCOMP can hang on damaged data.
- **While a GPU is stuck** do not free memory on it, and do not call `torch.cuda.empty_cache()` at all: both wait for that work.
- **A failed write** can leave a file with only the slices finished before the error, which opens normally if any slice was finished. Write it again. A write that fails with "Not enough GPU memory" has not touched the file.
- **Errors about the file or the arguments** are ordinary exceptions, not GpuError. Damaged data that makes nvCOMP hang or fail with a CUDA error does raise GpuError.
- **An error that says "nothing in this process can use the GPU any more"** means that a CUDA error ended the GPU for the whole process, PyTorch, CuPy and MATLAB included. Start a new process. To find the cause, read the file there on the CPU, or with `CPPTIFF_NVCOMP=0`.
- **A damaged deflate file can make the GPU unusable for the whole process,** PyTorch and CuPy included: only a new process helps, and `CPPTIFF_NVCOMP=0` avoids it (see [Damaged files](docs/gpu-memory.md#damaged-files)).

#### GPU memory
GPU reads and writes need working memory on the GPU beside your arrays. The library keeps these buffers for the next call, along with some pinned host memory (memory the GPU can copy from directly). On a TITAN V with nvCOMP 6.0 it kept 1.5 GiB after reading a 256 MiB zstd stack and 1.2 GiB after writing it; after big zstd writes it can be several GB. PyTorch and CuPy cannot use that memory. What your program already holds, its cache included, is not touched, unless a call borrows it (see the next section).

- **To free it,** call `cpptiff.gpu_release_buffers()`. It frees nothing while another GPU read or write is running. Do not call it in a loop, as making the buffers again takes time, unless your own code runs out of GPU memory after a read: then call it after each read, or set `CPPTIFF_GPU_LEND=1` ([details](docs/gpu-memory.md#in-short-does-this-take-gpu-memory-from-my-program)). `CPPTIFF_GPU_KEEP_MB` does not help there: it limits only pinned host memory.
- **To use less,** set `CPPTIFF_GPU_PART_MAX_MB` (reads) or `CPPTIFF_GPU_WRITE_PART_MB` (writes) lower. The work is then done in smaller parts.
- **Make the first GPU read or write early,** before your program fills the GPU: one read and one write for each compression you use, with your largest file or batch. nvCOMP takes GPU memory when it starts; if it finds too little, zstd and deflate are done on the CPU until there is enough. A process's first GPU read on a GPU also needs about 4 MiB for its setup, and fails without them.
- **Several processes on one GPU** (`DataLoader` workers, several scripts) each keep buffers of their own, and `gpu_release_buffers()` frees only those of the process that calls it. So count what one process keeps once for each of them, or read in one process.

When the GPU is short of memory, a call does not fail at once. It frees the library's idle buffers and works in smaller parts. Without room for even its smallest part, or where the CPU is quicker than such small parts, a read is done on the CPU and copied into the output. A zstd write without room for nvCOMP compresses on the CPU. Both say so once on stderr. Other writes wait for other GPU reads and writes to end, up to `CPPTIFF_GPU_TIMEOUT`, and only then fail with "Not enough GPU memory for this write (...)". If several threads read LZW files on the GPU and its free memory has room for only one read at a time (with 32 MiB files, about 120 MiB or less), put a lock around the read: otherwise some of the reads are decoded by the CPU, and most of them when very little memory is free. With room for two reads, the lock costs speed.

Memory that PyTorch or CuPy cache counts as used. To give it back, call `torch.cuda.empty_cache()` or `cupy.get_default_memory_pool().free_all_blocks()`, but free no GPU memory while a GPU is stuck after a timeout (see above). With gpu=True the new CuPy array needs room too.

PyTorch loads its own GPU kernels at the first operation that needs them, which takes up to about 75 MiB of GPU memory outside its allocator. If less is free at that moment, it fails with "CUDA error: out of memory", and its kernels stay unusable in that process, even after memory is freed. So run one GPU operation before the memory fills up, for example `torch.zeros(1, device='cuda').add_(1)`, or leave about 80 MiB free.

If home folders are on network storage, set `CUDA_CACHE_PATH` to a folder on a local disk or in memory (`/dev/shm`). CUDA keeps small compiled GPU programs in `~/.nv`, and loading them from a slow home folder adds to a process's first GPU calls.

[docs/gpu-memory.md](docs/gpu-memory.md) has the details: how parts are sized, who waits for whom and how long, what nvCOMP's start needs, the error texts, and the measurements.

#### Borrow GPU memory from PyTorch or CuPy
An allocator is the part of PyTorch or CuPy that hands out GPU memory; it caches freed memory for the next request. `CPPTIFF_GPU_LEND`, read at the process's first GPU read or write, says whether calls borrow from that cache. **With nothing set, the library borrows only where it expects that to be faster.**

- **Not set:** calls use the library's own buffers and keep them for the next call, as through 1.9.1. Only a Python read that the GPU has too little free memory for borrows, and only memory that is already idle in the cache, for the length of the call. Such a read keeps no GPU buffers, whether it borrowed or not, so your program finds as much memory free after it as with `0`, but for [a few cases](docs/gpu-memory.md#when-your-program-can-have-less-memory-than-with-0). Reads of LZW or deflate files never borrow, and those of zstd files only where it makes them faster. So that later zstd reads can borrow, the library may start nvCOMP as such a read ends, which takes [some GPU memory for good](docs/gpu-memory.md#when-your-program-can-have-less-memory-than-with-0).
- **`1`:** reads and writes borrow whenever they can (see below). That is not always faster than leaving it unset, and with CuPy a program should make one zstd read before it fills the GPU ([why](docs/gpu-memory.md#nvcomps-start-1)).
- **`0`,** or any other value: nothing is borrowed. (An empty value counts as not set.)

**With the variable not set,** a read into a PyTorch tensor (PyTorch 2.3 or later) or CuPy array (CuPy 13.0 or later) borrows only where none of your program's code can ask for GPU memory before the borrowed memory is back:

- **Who borrows:** a program that reads on its main thread, such as a training loop that reads between its steps. Reads made on another thread than the main one, such as napari's workers, borrow only with `CPPTIFF_GPU_LEND=1`.
- **Beside other Python threads,** as those of tqdm, Jupyter or a `DataLoader`, a read borrows only while each of them waits in a way that cpp-tiff knows to run nothing: in `queue.get`, `Event.wait`, a lock, a socket, `time.sleep` and other functions of Python's, or in one of a few libraries' (as ZeroMQ's in Jupyter). None of them runs until the memory is back: the read keeps the GIL (Python's lock) for that time. A longer read borrows and gives back once for each of its parts, and the threads run between them. Nothing is borrowed beside a thread that runs Python code and was not started by the `threading` module, such as one of `_thread` or a Qt `QThread`.
- **What the other threads lose:** a part borrows only if that is expected to take less than 200 ms, and to save more time than the other threads worked lately for each read. So nothing is borrowed beside a thread that computes for about as long as a read takes. A program that then waits for one of them can take longer by up to that read's time; `CPPTIFF_GPU_LEND=0` turns borrowing off. If a part takes more than 2 s, the others run again, a message says so once, and the process borrows beside other threads no more.
- **Who doesn't borrow:** reads on another thread than the main one, inside `backward()`, under a debugger or profiler that uses `sys.monitoring`, with an audit hook (`sys.addaudithook`), or while a callback of PyTorch's `torch.cuda._gpu_trace` is set; any read with `CPPTIFF_GPU_PART_MAX_MB` set; and any in a Python that runs without the GIL (`PYTHON_GIL=0`).
- **`DataLoader`:** its workers are processes of their own and read there. The threads that it runs in your process wait most of the time, and your own reads can borrow beside them.
- **What cannot be seen:** threads that C++ code starts, while they run no Python code (`torch.jit.fork`, `torch.distributed.rpc`, a C library's callback threads); and code run by a C library through `Py_AddPendingCall`, or by `sys.remote_exec`. A C library's thread that sleeps in C and calls back into Python during the read isn't seen. Set `CPPTIFF_GPU_LEND=0` if any of these allocates through PyTorch or CuPy.
- **If it takes too long:** when asking for the memory or giving it back takes longer than a second, as when a finalizer of the program's waits for a lock that the reading thread holds, the read goes on without it, a message says so once, and reads of the process borrow nothing any more.
- **After a timeout:** memory that a read borrowed stays taken until a later cpp-tiff call finds that the read's GPU work has ended. Reads on that GPU don't borrow again in that process.

As with any request to the pool, free no array that work on another stream or in another context still uses (PyTorch: `record_stream`): the pool counts its memory as free at once, and a read may borrow it.

`CPPTIFF_GPU_PROFILE=1` prints for each read whether it was short of GPU memory and whether its GPU work used borrowed memory. `torch.cuda.max_memory_allocated()` counts what a read borrowed.

The library's own buffers are made in whatever GPU memory is free at that moment: a program that gives its cache back between its steps (`torch.cuda.empty_cache()`) while other threads read or write can find that memory taken at its next step, as through 1.9.1.

Set `CPPTIFF_GPU_LEND=1` only for a program that allocates no GPU memory while reads or writes run and leaves some free on the device beside what it caches (60 MiB were enough in our test, 24 were not), or for a process that only loads data. What can go wrong otherwise, and what it costs:

- **Your own code can run out of memory.** A training step beside reading threads can fail with an out-of-memory error although it had the room without them. In our test, with 220 MiB free on the GPU, a program that at each step allocated as much memory as PyTorch held idle in its cache (2 GiB), while four threads kept reading, was refused every time (2,518 of 2,518 steps); without borrowing it never was (0 of 4,416), but the reads ran at a fifth of the speed.
- **Emptying the cache gets expensive.** On an A100, a program that emptied PyTorch's or CuPy's cache after every burst of calls took 1.02 to 1.30 times as long in most cases as without borrowing, and 4.3 times for eight 4 MiB zstd writes at once.
- **Small zstd writes take a little longer.** On A100s, zstd writes of one 64 x 64 or 512 x 512 slice took 1.02 to 1.12 times as long as with 1.9.1, 0.05 to 0.13 ms more a call.
- **A call can pass its time limit** (`CPPTIFF_GPU_TIMEOUT`) by the time it takes to pin host memory, up to about 0.2 s in our tests with 256 MiB writes.
- **A zstd write can be slower the first time** after data that compress much less well, for example a constant image right after ordinary ones: it then pins more host memory than it needs, once for each buffer it makes. In our test on an A100, with writes from C++, 256 MiB took 70 ms instead of 25 ms, and 32 MiB 11 ms instead of 9 ms.
- **C++ calls and the MATLAB functions** do not borrow from these allocators by themselves. Leave borrowing off in a process that mixes them with Python calls.

`1` helps where PyTorch or CuPy hold memory idle that a read or write lacks. If your program has loaded one of them, the error of a call short of GPU memory names this setting. The [details](docs/gpu-memory.md#borrowing-from-pytorch-or-cupy) say how much a call borrows, and how calls wait for one another.

#### GPU calls beside torch.cuda.graph
GPU reads and writes can run in one thread while another captures a CUDA graph (`torch.cuda.graph`, CuPy's `Stream.begin_capture`), and the graph stays valid. So a reader thread can feed a training loop that captures and replays graphs.

A call on the stream that is being captured raises GpuError. Inside `torch.cuda.graph` that is the default stream of a read or write. Make the call after the capture, or give a read a stream of its own: `stream=torch.cuda.Stream()`, or `stream=cupy.cuda.Stream(non_blocking=True)`. A write of data whose library's current stream is being captured raises whatever stream it is given. The [details](docs/gpu-memory.md#cuda-graph-captures) list the other cases, such as CuPy's blocking `Stream()`.

#### Upgrading from 1.9.1
With no variable set, GPU reads and writes use the library's own buffers and keep them between calls, as before. What changes:

- **A Python read with too little free GPU memory** borrows memory that PyTorch or CuPy hold idle if that makes it faster (never for LZW or deflate), where nothing else in the program can need it meanwhile (see above). `CPPTIFF_GPU_LEND=0` turns that off.
- **Short of GPU memory,** a call goes on in smaller parts, and a read on the CPU if need be, where it failed at once. Such a read keeps no GPU buffers. If a write still fails, the text of the GpuError is new: "Not enough GPU memory for this write (...)".
- **Without room for nvCOMP to start,** zstd and deflate are done on the CPU, with a line on stderr, where the call failed or went to the CPU without saying so. `CPPTIFF_GPU_STRICT=1`, which made calls fail only where nvCOMP was missing, now makes these fail too.
- **GPU reads of zstd data** check more before the GPU decodes it. Images with many repeats, such as labels and masks in strips or tiles of 1 MiB or more, can take longer with few CPU threads.
- **After a timeout,** calls on the process's other GPUs go on, where all GPU calls failed.
- **A call on a stream that is being captured** into a CUDA graph raises GpuError, where it ran and made the capture invalid.
- **Memory whose `__cuda_array_interface__` names stream 0,** as out or as the data to write, raises GpuError, where it raised ValueError.
- **A big-endian CuPy view as out** raises ValueError, where it was filled with bytes in the wrong order.

#### GPU settings
Environment variables. Set them before the process's first GPU call, `gpu_nvcomp_version()` included: in the shell, with `os.environ` in Python or with `setenv` in MATLAB. Some are read only once. Sizes are in MB. A size or time that is not a number is ignored, with a warning except for `CPPTIFF_GPU_ROOM`.

| Variable | What it does |
|---|---|
| `CPPTIFF_NVCOMP_LIBRARY` | Path of the libnvcomp file to use. By default the gpu extra's is found |
| `CPPTIFF_NVCOMP` | `0`: do not use nvCOMP, even if it is installed |
| `CPPTIFF_GPU_STRICT` | `1`: fail instead of doing zstd or deflate on the CPU for want of nvCOMP or of memory for it, or a read for want of GPU memory |
| `CPPTIFF_GPU_LZW` | `0`: decompress LZW on the CPU |
| `CPPTIFF_GPU_TIMEOUT` | Seconds a call waits for each part's GPU work, so a call with two parts under way can take up to twice that before it fails. Default: 30, plus 1 for each 50 MB; `0`: no limit (some waits for other calls keep the default) |
| `CPPTIFF_GPU_PART_MAX_MB` | The most a read sends to the GPU at once, at least 1. Default: 256 to 1024, less on a full GPU |
| `CPPTIFF_GPU_WRITE_PART_MB` | The most a write takes from the GPU at once, at least 1. Default: 256, for zstd up to 2048, less on a full GPU |
| `CPPTIFF_GPU_KEEP_MB` | Limits the pinned host memory kept by reads that decompress on the CPU. Default: 1024, or an eighth of the memory if that is less. |
| `CPPTIFF_GPU_LEND` | Not set: only a Python read short of GPU memory borrows, from what PyTorch or CuPy hold idle, where that is expected to be faster, never for LZW or deflate files; `1`: calls borrow whenever they can; `0`: never (see above) |
| `CPPTIFF_GPU_ROOM` | Linux: how many MiB of GPU addresses each GPU buffer for zstd parts may reserve on top of its size, which saves time in later reads. Takes 16 or 64 MiB of GPU memory, once a GPU for the process. Default: 2048; `0`: none |
| `CPPTIFF_GPU_PROFILE` | `1`, or any other value but `0`: print on stderr where each call's time went, how big its parts were, and whether a read was short of GPU memory |

#### Processes made by fork()
Processes made by fork() (multiprocessing's default on Linux before Python 3.14, PyTorch's DataLoader workers) can read and write with several threads, also after their parent did. Import cpptiff before forking: a child that imports it only after the fork, from a parent that ran OpenMP code with several threads on the same OpenMP runtime, can still hang at its first call with several threads. On macOS, fork only while no other thread reads or writes. In a forked child, calls with several threads run on a thread the child starts for them, which costs a little per call; calls with one thread run where they are called.

Give each worker its share of the CPUs as num_threads (see "Several processes on the same CPUs" above), or 1 for workers that make many small reads. CPPTIFF_FORK_DIRECT=0 sends the reads of one thread to the child's thread too.

GPU reads and writes take the same route, but a child can use the GPU only if its parent had not used CUDA before forking (CUDA's rule, for any library): otherwise they fail with an error that says so. `cpptiff.gpu_available()` starts CUDA too, so children forked after it cannot use the GPU. Use the spawn or forkserver start method for workers that use the GPU
````
import multiprocessing as mp
import os
import cpptiff

workers = 2
threads = max(1, len(os.sched_getaffinity(0)) // workers)   # (Linux; each worker's share of the CPUs)

def load(name):
    return cpptiff.read_tiff(name, num_threads=threads).mean()

if __name__ == '__main__':
    with mp.get_context('fork').Pool(workers) as p:
        means = p.map(load, ['a.tif', 'b.tif'])
````

## CMake

The C++ library can be compiled using the CMakeLists.txt file

### Prerequisites
1. CMake downloads the dependencies (LibTIFF, zlib, libdeflate and zstd) when it configures the build, so the first configure needs internet access. CMake must be 3.18 or newer (`pip install cmake` installs one)
2. Currently the only officially supported compiler is gcc on Linux and Mac and MinGW on Windows but others may work. On a Mac install Homebrew's (`brew install gcc@13`) and set `CC=gcc-13 CXX=g++-13` before the first cmake command, since Apple's own compiler has no OpenMP

### Download and Install
````
git clone https://github.com/abcucberkeley/cpp-tiff
cd cpp-tiff
cmake -S . -B build
cmake --build build --parallel 8
cmake --install build --prefix install
````
The library and its headers are then in the folder install. Another --prefix puts them elsewhere

### What the library exports
On Linux, macOS and Windows the library exports cpp-tiff's own functions and the functions of the libtiff built into it, so a program can call libtiff through it (tiffio.h is installed with cpp-tiff's headers). Since 1.9.1 the Windows DLL exports cpp-tiff's functions and libtiff's API as libtiff's libtiff.def lists it (175 names with libtiff 4.7.1: the 197 it lists less those of parts of libtiff the library does not link), and nothing else: none of the zstd, libdeflate and zlib built into it, of libgcc or of cpp-tiff's internals, which the DLLs up to 1.9.0 exported with every other name in them (938 names in 1.9.0).

Apart from TIFFOpenW and TIFFOpenWExt, which only Windows has, that is a subset of what the Linux and macOS libraries export, which also export about 100 other libtiff names (102 with libtiff 4.7.1, such as TIFFFillStrip, _TIFFGetOffsetFromDirNumber, the codecs' TIFFInit functions, LogL16toY, uv_decode and the fax tables): a program that calls one of those links on Linux and macOS but not against the DLL. A program that was linked to an earlier DLL must be linked again for this one: the linker may have given it names such as libgcc's _Unwind_Resume from the DLL, which it now takes from its own libraries. cmake -DCPPTIFF_WINDOWS_EXPORTS=OFF builds a DLL that exports every name, as up to 1.9.0

### Files that are cut short
getTiffInfo (helperfunctions.h) returns 2 for a file that is cut short. The z it gives says how many slices can still be read: a read with a slice range within them works, and one without a range fails.

### Reading into GPU memory and writing from it
gpureadtiff.h reads files straight into GPU memory, decompressing on the GPU, and gpuwritetiff.h writes them from GPU memory, compressing zstd strips on the GPU (see the Python section; Linux only for now). The two headers say how to call them, and errors of the GPU path start with CPPTIFF_GPU_ERROR_PREFIX.

- **Building** needs nothing more. The library loads the NVIDIA driver when a GPU read or write first needs it, and nvCOMP (version 5 or 6) when one first has zstd or deflate strips to decompress or zstd strips to compress. It builds and runs without either; without nvCOMP those are done on the CPU.
- **nvCOMP:** `pip install "nvidia-libnvcomp-cu12>=5,<7"`, or set CPPTIFF_NVCOMP_LIBRARY to its libnvcomp file.
- **GPU memory:** the library keeps its GPU buffers for the next call, and gpuReleaseTiffBuffers() frees them. A program whose own allocator caches GPU memory can lend a call some of it instead (GpuTiffScratch, gpureadtiff.h).
- **Before the program ends:** A C or C++ program should end or join its threads that read or write GPU memory before main returns: nvCOMP can't be used any more once the program is exiting, and a call still in it can crash. The same holds for daemon threads in Python: join them before the program ends. On Linux, do not unload the library (dlclose) after a call with several threads.
- **Bindings** whose own GPU calls belong to a read or write set the calling thread's CUDA stream capture mode to relaxed around them with gpuTiffRelaxCaptureMode() and set it back with gpuTiffRestoreCaptureMode(), as the Python wrapper does.
- **In a child made by fork()** a stream given as CU_STREAM_PER_THREAD (2) is waited for before the call, which runs on another thread. The call then orders its work after the legacy default stream.

## MATLAB

### Prerequisites
1. None! The parallel reader and writer mex files will work with the most recent version of Matlab.

### Download and Install
1. Download the latest release for your OS from here: https://github.com/abcucberkeley/cpp-tiff/releases
2. Unzip the folder
3. You can now put the mex files wherever you'd like and add them to your path if needed
4. Note for Mac Users: You may need to restart Matlab before using the Mex files if you have an open session

### Usage

On Linux and macOS a path that starts with ~ or ~name is in that home folder, as a shell expands it; nothing else in a path is expanded: spaces, parentheses, $ and a ~ further on are kept as they are

#### getImageSizeMex - Get the dimensions of a Tiff image
````
% [y x z], or [y x z c] for RGB/RGBA
sz = getImageSizeMex('path/to/file.tif');
````
`[sz, whole] = getImageSizeMex(file)` gives the size of what can be read, and `whole` is false if the file is cut short. With one output, such a file gives the error `tiff:cutShort`.

#### parallelReadTiff - Read a Tiff image into an array
````
% (y, x, z), or (y, x, c, z) for RGB/RGBA
im = parallelReadTiff('path/to/file.tif');
% Read slices 1 through 10
im = parallelReadTiff('path/to/file.tif',[1 10]);
% Read slice 5 alone
im = parallelReadTiff('path/to/file.tif',[5 5]);
````
It reads and refuses what the Python reader does (see "What it reads" in the Python section). 16-bit floats, for which MATLAB has no class, give an error; Python reads them. A file that is cut short gives the error `tiff:cutShort`, which names the range that can be read, such as `[1 19]`.

#### parallelReadTiffGPU - Read a Tiff image into a gpuArray
For data needed on the GPU anyway: parallelReadTiff's values, read straight into GPU memory (see "Read straight into GPU memory" in the Python section). Needs Linux, the Parallel Computing Toolbox and an NVIDIA GPU. zstd and deflate are decompressed on the GPU with nvCOMP (pip install "nvidia-libnvcomp-cu12>=5,<7"), whose library file CPPTIFF_NVCOMP_LIBRARY names, and on the CPU without it, which the warning tiff:noNvcomp says once in a MATLAB session.

The release archives do not include parallelReadTiffGPU and parallelWriteTiffGPU: build them from source. In a clone, with [patchelf](https://github.com/NixOS/patchelf) installed:
````
cmake -S . -B jenkinsBuild -DCMAKE_INSTALL_LIBDIR=lib64
cmake --build jenkinsBuild --parallel 8
cmake --install jenkinsBuild --prefix jenkinsBuild/install
cd mexSrc
matlab -batch "compile_parallelReadTiffGPU; compile_parallelWriteTiffGPU"
cp ../jenkinsBuild/install/lib64/libcppTiff.so ../linux/
cp "$(g++ -print-file-name=libstdc++.so.6)" ../linux/libstdc++.so.6.0.32
````
The functions are then in the folder linux of the clone: add it to MATLAB's path.

Failures of the GPU path are the error tiff:gpuError, and the settings and the behavior on a full GPU are those of the Python section. Both functions keep GPU memory for the next call; clear parallelReadTiffGPU and parallelWriteTiffGPU frees it. After an error that says "its work may still ...", the function stays locked and keeps its gpuArray until MATLAB exits.

After such an error do not call `reset(gpuDevice)`, and do not select another GPU with `gpuDevice`: MATLAB then waits for the GPU's stuck work, forever if it never ends. If it does not end, save your data and restart MATLAB.
````
setenv('CPPTIFF_NVCOMP_LIBRARY', '/path/to/libnvcomp.so.6');
im = parallelReadTiffGPU('path/to/file.tif');
im = parallelReadTiffGPU('path/to/file.tif',[1 10]);
````

#### parallelWriteTiff - Write an array out as a Tiff image
````
im = rand(100,100,100);
parallelWriteTiff('path/to/file.tif',im);
````

The data can be of any integer class, single or double: convert logical masks first, as in uint8(mask). Sparse matrices and complex data give an error: pass full(data) or real(data). Folders that are missing are made. Text arguments are one 'char' vector or one "string". If a write fails, for example on a full disk, the error usually says why (but not when memory runs out, for one). The optional third to fifth arguments are the mode ('w' writes a new file, 'wc' a new file of the classic layout, 'a' appends slices to an existing one), the compression ('lzw' by default, 'zstd' or 'none') and the tile size (0 by default for strips, or a multiple of 16 for square tiles). 'w' writes every slice's directory at the start of the file, before the image data, so that readers find them all at once instead of one after each slice's data (much faster to open a stack of many slices from network storage); the file is the same TIFF to every reader (libtiff, MATLAB, Fiji and Bio-Formats read it as they read the classic layout), and a write cut short holds only whole slices: those finished by then, of which the last few can be missing.

'wc' writes each directory after its slice's data, as cpp-tiff wrote 'w' before. On macOS 'w' writes the classic layout, as 'wc' does, because there linking each finished slice made the write wait for the disk at its end; 'wf' puts the directories first there.

'a' adds the slices after those the file holds. The file can be cpp-tiff's or another program's (MATLAB's imwrite, tifffile), classic TIFF or BigTIFF, and stays what it is; a file that is empty or not there becomes a BigTIFF. The new slices should have the file's size, type and samples per pixel: others are added too, but the file can then no longer be read whole. The new slices are linked to the old ones last, so an append that fails or is killed leaves the slices the file held.

- **Refused with an error, and the file stays as it was:** samples of more than 8 bits to a file in the other byte order (big-endian); slices that would make a classic TIFF grow past 4 GB; slices to a stack with a directory for its first slice only (as ImageJ saves stacks), or to a file that is cut short or damaged.
- **Metadata of other programs is not changed:** where a description says how many slices there are (OME-TIFF, ImageJ), programs that go by it, such as tifffile, show only the old ones.
- **Before 1.10.0, 'a' damaged classic TIFFs,** which cpp-tiff itself does not write, and reported success: 8 bytes near the start of the file were overwritten, and the new slices were not found. Such a file has fewer slices than expected, and its first slice has a few wrong pixels or cannot be read, or the file cannot be opened. The slices of the last such append are still in it: in a copy of the file, replace the first 8 bytes with 49 49 2B 00 08 00 00 00 (hexadecimal), or with 4D 4D 00 2B 00 08 00 00 if the file starts with 4D 4D (as ImageJ's do), and the copy opens as a BigTIFF of those slices. In the second case the bytes of each sample of more than 8 bits are in reverse order: swapbytes puts them right. The 8 overwritten bytes are lost.
````
parallelWriteTiff('path/to/file.tif',im,'w','zstd');
parallelWriteTiff('path/to/tiled.tif',im,'w','lzw',256);
````

RGB/RGBA data is (y, x, c, z) with 3 or 4 colors. A single (y, x, c) color image needs the sixth argument set to true, since a 3D array is otherwise written as a stack of grayscale images
````
rgbStack = zeros(512,512,3,10,'uint8');
parallelWriteTiff('path/to/rgbStack.tif',rgbStack);
rgbImage = zeros(512,512,3,'uint8');
parallelWriteTiff('path/to/rgbImage.tif',rgbImage,'w','lzw',0,true);
````

#### parallelWriteTiffGPU - Write a gpuArray out as a Tiff image
parallelWriteTiff's write of a gpuArray, with the same arguments (see "Write from GPU memory" in the Python section: zstd strips are compressed on the GPU, and LZW and uncompressed files are parallelWriteTiff's, byte for byte). Needs what parallelReadTiffGPU needs. A zstd write without the GPU memory for nvCOMP compresses on the CPU, which it says on stderr with no MATLAB warning, unless CPPTIFF_GPU_STRICT=1
````
setenv('CPPTIFF_NVCOMP_LIBRARY', '/path/to/libnvcomp.so.6');
parallelWriteTiffGPU('path/to/file.tif',gpuArray(im),'w','zstd');
````

#### Threads
On Linux the mex files run on MATLAB's own threads, so maxNumCompThreads sets how many they use and OMP_NUM_THREADS has no effect. On Mac and Windows it is the other way around: they use every CPU unless OMP_NUM_THREADS is set before MATLAB starts, and maxNumCompThreads has no effect
````
% Linux: read with 8 threads
maxNumCompThreads(8);
im = parallelReadTiff('path/to/file.tif');
````

#### Unloading on Windows
clear mex unloads the mex files, but once one has run, libcppTiff.dll and the GCC runtime DLLs it loads (libgomp-1.dll, libgcc_s_seh-1.dll and libwinpthread-1.dll) stay loaded until MATLAB exits, so replacing them needs a restart of MATLAB: unloaded, they left a thread that had run a mex file to crash as it exited

## Reference

Please cite our software if you find it useful in your work:

Xiongtao Ruan, Matthew Mueller, Gaoxiang Liu, Frederik Görlitz, Tian-Ming Fu, Daniel E. Milkie, Joshua L. Lillvis, Alexander Kuhn, Chu Yi Aaron Herr, Wilmene Hercule, Marc Nienhaus, Alison N. Killilea, Eric Betzig, Srigokul Upadhyayula. Image processing tools for petabyte-scale light sheet microscopy data. Nature Methods (2024). https://doi.org/10.1038/s41592-024-02475-4
