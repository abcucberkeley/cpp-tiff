# cpp-tiff
An efficient parallel Tiff reader/writer that utilizes LibTIFF and OpenMP.

Coding agents (and people) building, testing or changing cpp-tiff: see [AGENTS.md](AGENTS.md).

## Python

A Python version of cpp-tiff is available through pip

### Prerequisites

#### Python
1. Python version 3.9-3.15

#### OS
Linux: All Linux distros made within the past 10 years should work

Mac Apple Silicon (M1, M2, etc.): macOS 13 or newer is required

Mac Intel: Support has been discontinued as of v1.5.0 (macOS 12 or newer is required)

Windows: Windows 10 or newer is required

### Installation
````
pip install cpp-tiff
````

#### With GPU reads and writes
Reading straight into GPU memory and writing from it need Linux, an NVIDIA GPU (Volta or newer) and its driver. The gpu extra also installs nvCOMP (version 5 or 6), which decompresses zstd and deflate and compresses zstd on the GPU and which cpptiff finds by itself; without it those are done on the CPU, and LZW and uncompressed files need it not at all (see "Read straight into GPU memory" and "Write from GPU memory" below)
````
pip install "cpp-tiff[gpu]"
# gpu=True returns CuPy arrays, so it also needs CuPy (reading into PyTorch tensors does not)
pip install cupy-cuda12x
````

### Usage

The reader returns a zyx numpy array for the given tiff file (zyxc for RGB/RGBA tiffs, with the color channel last, whether the file stores the colors interleaved or as separate planes)

The writer takes an output filename and a zyx numpy array, or a zyxc array for RGB/RGBA (3 or 4 colors last). A single yxc color image needs rgb=True, since a 3D array is otherwise written as a stack of grayscale images

By default, the writer uses lzw compression but you can also pass 'zstd' or 'none' (in any case) as the third argument. Passing a tile size (a multiple of 16) writes square tiles instead of strips

File names can be strings or path objects such as pathlib.Path. On Linux and macOS a name that starts with ~ or ~name is in that home folder, as a shell expands it; nothing else in a name is expanded

#### Read and Write a tiff file
````
import cpptiff
im = cpptiff.read_tiff('filename.tif')
# Do some processing here
cpptiff.write_tiff('outputFilename.tif', im)
````

#### Write with zstd compression, or in tiles
````
import cpptiff
cpptiff.write_tiff('outputFilename.tif', im, 'zstd')
cpptiff.write_tiff('tiledFilename.tif', im, tile=256)
````
The writer puts every slice's directory at the start of the file, before the image data, so that a stack of many slices opens with one read of its directories instead of one read per slice: cold from network storage, a stack of 256 slices opened 67 to 101 times as fast and one of 10,000 slices 59 to 260 times (read whole, 5 to 17 times as fast), and stacks of many small slices are written faster too. It is the same TIFF to every reader: libtiff, MATLAB, Fiji and Bio-Formats read it as they read the classic layout. A write cut short holds exactly the slices that were finished. (The C++ and MATLAB writers write the classic layout, each slice's directory after its data, in mode 'wc'.) On macOS the writer writes the classic layout, because there linking each finished slice into the directories made the write wait for the disk at its end; the C++ and MATLAB writers put the directories first there in mode 'wf'.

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
# Read the first slice
im = cpptiff.read_tiff('filename.tif', 0)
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

#### Read many files at once
read_tiff_batch reads a list of files (or slice ranges of them) with the reads overlapping, which is much faster than reading them one after another when each file is small. It returns the arrays in the order of the requests
````
import cpptiff
ims = cpptiff.read_tiff_batch(['a.tif', ('b.tif', [0, 2])])
````

#### Threads and reading into an existing array
By default every call uses all CPUs (or OMP_NUM_THREADS). num_threads sets the threads of one call, and since reads and writes release the GIL, calls from several Python threads run at once. out reads into an existing array (of the shape read_tiff returns and the file's data type, C-ordered, or Fortran-ordered with order='F') instead of a new one
````
import numpy as np
import cpptiff
im = cpptiff.read_tiff('filename.tif', num_threads=4)
cpptiff.read_tiff('filename.tif', out=im)
cpptiff.write_tiff('outputFilename.tif', im, num_threads=4)
````

#### Read straight into GPU memory
For data needed on the GPU anyway, the strips' stored bytes are read, copied to the GPU and decompressed there: zstd and deflate with nvCOMP, LZW (which nvCOMP does not have) with cpp-tiff's own GPU decoder, and the other codecs on the CPU, into the same copy (zstd and deflate too when nvCOMP is not installed). The GPU then undoes the predictor, swaps the bytes of big-endian files and puts the slices in place, in either order. The values are the same as read_tiff's, and damaged files fail as read_tiff fails as far as these checks find the damage: zstd frames' structure is checked before nvCOMP is given them, and frames with a content checksum are read on the CPU, which checks it (nvCOMP does not); deflate strips' Adler-32 checksums are checked on the GPU (nvCOMP checks none); byte counts and offsets past the end of the file send the read to the CPU reader, which reports them, and byte counts larger than any encoder makes of a strip send it to the host's decoder. zstd strips without a content checksum (libtiff's and cpp-tiff's have none) can decode to wrong values without an error when damaged inside their entropy-coded data: on the CPU too when the damaged data still decodes, and on the GPU possibly also where zstd's own decoder would stop, since nvCOMP checks less as it decodes. Linux only for now
````
import cpptiff
# A CuPy array instead of a NumPy array (needs CuPy: pip install cupy-cuda12x)
im = cpptiff.read_tiff('filename.tif', gpu=True)
im = cpptiff.read_tiff('filename.tif', [0, 2], order='F', gpu=True)

# Or read into GPU memory you have: a CuPy array, a PyTorch CUDA tensor, or anything with __cuda_array_interface__, in
# this machine's byte order (a big-endian CuPy view raises ValueError).
# The GPU work goes after the work on out's library's current stream (PyTorch's for a tensor, CuPy's for a CuPy array
# and for gpu=True; the stream __cuda_array_interface__ names for other memory: 1, 2 or a stream's handle, while anything
# but None or a positive integer raises cpptiff.GpuError), or on stream= (gpu=True then makes its CuPy array on that stream)
import torch
out = torch.empty(cpptiff.get_image_shape('filename.tif'), dtype=torch.uint16, device='cuda')
cpptiff.read_tiff('filename.tif', out=out)

# A batch goes to the GPU together (one decompression for all of its strips, which is what GPUs do best). Given no
# stream, it goes on its first out's stream, after the work queued on the other outs' streams, which it waits for on
# the GPU (an event on each, nothing waits on the host; with CuPy, or without it PyTorch: outs of other memory on
# different streams need one of them); outs on different GPUs are not waited for, and are refused
ims = cpptiff.read_tiff_batch(['a.tif', ('b.tif', [0, 10])], gpu=True)

# Whether GPU reads and writes can run here (a GPU of compute capability 7.0 or newer and a driver that works: nvCOMP is
# not needed), and if not, why
ok, why = cpptiff.gpu_available()
# The nvCOMP they use, e.g. ('6.1.0', ''), or (None, why): without it zstd and deflate are decoded (and zstd compressed)
# on the CPU, which the first such read or write in a process says once on stderr ("cpp-tiff: nvCOMP is not
# available (why), so GPU reads and writes decode and encode zstd and deflate strips on the CPU ..."), and
# CPPTIFF_GPU_PROFILE=1 shows. CPPTIFF_GPU_STRICT=1 makes them fail instead (only those: damaged data and the like still
# go to the CPU; it also makes a zstd write fail where it would compress on the CPU for want of GPU memory, below), and CPPTIFF_NVCOMP=0 turns nvCOMP off even where it is installed (read once, at the first load). A
# build of nvCOMP for CUDA 13 (nvidia-libnvcomp-cu13) runs only on GPUs of compute capability 7.5 (Turing) or newer
# under a driver for CUDA 13: elsewhere reads and writes on that GPU do without it, and the reason says to install the
# CUDA 12 build, which the gpu extra installs
version, why = cpptiff.gpu_nvcomp_version()
````
CPPTIFF_GPU_PROFILE=1 prints where each GPU read's or write's time went, ending with the most its parts took, the GPU's free memory that limit was sized by and the process's free-memory queries so far; CPPTIFF_GPU_PART_MAX_MB sets the most a read sends to the GPU at once (a bigger read goes in parts, the next one read while the GPU works on the one before; by default sized to the GPU and the file's strips, 256 MB to 1 GB and at most an eighth of the GPU's free memory as the library last asked it, below, and for a read that decodes strips on the host its staging at most 3/8 of CPPTIFF_GPU_KEEP_MB's cap and at least 64 MB, below), CPPTIFF_GPU_TIMEOUT the seconds a read or write waits for each part's GPU work, counted from when the work queued before it on its stream is done (nvCOMP can hang on damaged data; by default 30 plus 1 per 50 MB of the read's output or the write's data; 0: no limit; text that is not a number is warned about and the default used; a read that fails returns once its GPU work has ended, unless that wait times out too). That work runs on the library's own streams: a call queues nothing on the caller's stream but an event (a read also queues there the copy of a file the GPU path does not take, read on the CPU, and waits for it with no limit), so the caller's other work there goes on. After such an error, GPU reads and writes on that GPU (in its CUDA context: PyTorch, CuPy and MATLAB use one for each GPU) begun after the failed call returned fail at once, touching no GPU memory, with a message containing "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes cannot run until it ends" until that work ends, and then work again (and `gpu_release_buffers()` frees nothing on that GPU meanwhile); calls already under way there in other threads at that moment end on their own clock, and if that work never ends (a hung kernel) only restarting the process frees that GPU's path again: MATLAB's `reset(gpuDevice)` waits for that work as well (behind kernels of 8, 25 and 60 s it returned 0.2 s after the kernel ended, and the GPU reads and writes then worked again), so it does not return while a kernel hangs. Reads and writes on the process's other GPUs go on meanwhile, set up, free their buffers and take their time as usual, and so do those in another CUDA context of the same GPU, whose GPU work then shares the GPU with the stuck work (it took twice as long); up to 1.9.1 they failed too. What does wait for the stuck work, with no limit, is a free of that GPU's own memory, whoever makes it (memory that PyTorch's or CuPy's pools give back to the driver included), and the tearing down of a CUDA context of the process, on that GPU or on another: cpp-tiff makes neither (measured with NVIDIA's driver 580). So `torch.cuda.empty_cache()` gives back every GPU's cache, the stuck one's too, and waits as well (it returned only when a kernel on the other GPU ended, 96 s later, and `torch.cuda.memory_reserved()` waited behind it): while a GPU is stuck, use `cupy.get_default_memory_pool().free_all_blocks()` with the device you need current (it returned at once with another GPU current, and waited with the stuck one current), or free nothing. In MATLAB, selecting another GPU with `gpuDevice(2)` waits as well (it returned only when the kernel on the first GPU ended, 37 s later; reads and writes on the second GPU then worked): use another MATLAB process, such as a parpool worker, for the other GPU. A call whose GPU work did not end because of its data (nvCOMP can hang on damaged data) would hang on another GPU too and hold that one up as well: read that file on the CPU, do not send it to the next GPU. CPPTIFF_GPU_TIMEOUT bounds the wait for the call's own GPU work, not the caller's work queued on the stream before the call, CUDA's setup on a process's first GPU call on a GPU, and again after a failed setup (loading the kernels, first allocations; a setup that failed is not tried again for 3 s, its error returned meanwhile with a note that it is an earlier attempt's, and one that cannot succeed, as kernels the driver cannot load or compile, is not tried again), a tiled write's copy of the data to host memory, nor freeing, at a call's end, the buffers it outgrew, which waits for the other GPU work in its CUDA context (for PyTorch's, CuPy's and MATLAB's memory: on its GPU), the caller's own on other streams included (it is not done while another call is under way on that GPU, or the work of a call that timed out may run on it: the buffers are then kept for later; calls on that GPU that start meanwhile wait for it, those on other GPUs do not). Each of a call's waits for its GPU work has a limit of its own, the host's work between them is not timed, and after an error the call waits for its GPU work once more, up to the limit (one limit for both of its streams). A read that decodes strips on the host (zstd and deflate without nvCOMP, LZW with CPPTIFF_GPU_LZW=0, other codecs) keeps each of its two pinned staging buffers for the next read only up to half of CPPTIFF_GPU_KEEP_MB (MB, fractions taken; by default 1024 or an eighth of the memory the process may use, whichever is less, as cpp-zarr's CPPZARR_KEEP_MB; text that is not a number, as "1G", is warned about and the default used), its parts staging at most 3/8 of that cap and at least 64 MB, so that its own buffers stay under half of it (with a cap under about 171 MB, as 0, its parts stage 64 MB and it lets its staging go as it ends alone; a strip or tile that alone stages more than its parts may is a part of its own, and the buffer it needs (its staging and a quarter), when that is no more than the cap, is kept in each of the two buffers it grew, as the next read of such a file needs it again: each buffer keeps at most the cap (two buffers for each GPU read under way at once, on each GPU), a cap of 0 keeps nothing, and a strip or tile that needs more than the cap is pinned anew each read); when it ends with no other GPU call under way on that GPU and no work set aside there, it lets go of bigger ones that reads decoding on the host grew, while those that reads decoded on the GPU grew stay for the next read. When a read's GPU work may still run as it returns, its error says "its work may still write into out" (a write's: "its work may still read the data"), after "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (n s)" or, when waiting ended in a CUDA error, "could not confirm that the GPU finished this read (error)": match on that phrase (or on cpptiff.GpuError's work_may_still_run, below), and keep out (or the data) alive and do not reuse it then (the MATLAB GPU functions keep the arrays they made, and the outs, for the life of the process; the Python functions keep them until the library finds that the GPU's timed-out work has ended, in every CUDA context of the process (the wrapper asks it after each later call on that GPU), whatever context the lost call ran in (a call whose error said its work may still run with none of it set aside where the library can ask, or from which an exception escaped once it had its CUDA context, marks that context "cannot tell": that GPU's answer stays so, and the outs, the memory lent and that context's own buffers stay kept, until the context is reset or destroyed; later calls there that are lent no room grow and keep the library's own buffers, and no call there lets them go, short of GPU memory or not); outs known only by their __cuda_array_interface__ for the life of the process; the Python functions also when a KeyboardInterrupt or SystemExit comes as the call runs or returns, unless the call had worked, or failed without saying so, by then; a call refused for its arguments keeps nothing), and CPPTIFF_GPU_LZW=0 decodes LZW on the CPU instead of the GPU

#### Write from GPU memory
write_tiff writes GPU data (a CuPy array, a PyTorch CUDA tensor, or anything with __cuda_array_interface__) from the GPU, which puts MATLAB's layout in the file's order and compresses zstd strips with nvCOMP (without nvCOMP they are copied back and compressed here, as write_tiff does), at nvCOMP's one level: the file reads as write_tiff's of the same data does, with other compressed bytes. LZW (which nvCOMP does not have) and uncompressed strips are copied back a part at a time and compressed here as write_tiff compresses them, so those files are write_tiff's, byte for byte. The file is written here while the GPU works on the next part. Tiled writes are copied back whole and written by the CPU writer. Linux only for now
````
import cupy
import cpptiff
im = cupy.random.randint(0, 1000, (100, 512, 512), dtype=cupy.uint16)
cpptiff.write_tiff('filename.tif', im, 'zstd')
# The GPU work goes after the work on the data's library's current stream (by default; for other memory the stream
# its __cuda_array_interface__ names), or on stream=, which then waits on the GPU for a copy the wrapper made first
cpptiff.write_tiff('filename.tif', torch_tensor, 'zstd', stream=torch.cuda.current_stream())
````
A GPU read or write that fails because the GPU path could not run (no NVIDIA driver or GPU, a GPU older than compute capability 7.0, a child made by fork() after the parent used CUDA, a CUDA error, too little GPU or pinned host memory ("Not enough GPU memory ...", below), nvCOMP failing to run, a timeout, the work of an earlier call that timed out still running on that GPU, CPPTIFF_GPU_STRICT=1 without a usable nvCOMP or for a zstd write without the GPU memory for nvCOMP, a stream that cannot be followed beside a CUDA graph capture (below), or CuPy's or PyTorch's own failures around the call) raises `cpptiff.GpuError`, a subclass of RuntimeError whose message starts with "GPU: " (C++: CPPTIFF_GPU_ERROR_PREFIX at the start of errString; MATLAB's GPU functions: the error tiff:gpuError), and whose `work_may_still_run` is True when the call's GPU work may still use out or the data (the message then says "its work may still ..."); the same file read or written on the CPU may well work, as long as it does not reuse that out. Errors about the data (a damaged strip, a file that cannot be read) and the arguments stay plain RuntimeErrors, but damaged data that makes nvCOMP fail with a CUDA error or hang comes back as a GpuError.

GPU reads and writes run beside CUDA graph captures (`torch.cuda.graph`, CuPy's `Stream.begin_capture`, cuStreamBeginCapture) and leave them valid: a reader thread can feed a training loop that captures and replays graphs. While a stream is captured in global mode (CUDA's default, and `torch.cuda.graph`'s), CUDA refuses the process's other threads the calls it holds unsafe beside a capture (allocating and freeing GPU and pinned memory, asking whether a stream's or an event's work is done, waiting for it) and invalidates the capture when one is tried; cpp-tiff makes its CUDA calls, and the wrapper its own calls of CuPy and PyTorch (`gpu=True`'s CuPy array, the events by which a batch waits for its outs' streams, copying data to write), with the calling thread's capture mode set to relaxed, and sets the thread's mode back before it returns; so do `gpu_release_buffers()`, `gpu_available()` and `gpu_nvcomp_version()`. Its GPU work is on its own streams and never becomes part of a graph: a call made while its own thread captures runs at once too. Two things CUDA forbids in every mode make a call fail before it queues anything, with a `GpuError` whose `work_may_still_run` is False and the capture left as it was. A call whose stream is being captured ("the stream given to this read is being captured into a CUDA graph ..."): a call's default stream is the current stream of out's or the data's library, so inside `torch.cuda.graph` on the calling thread a read or write given no stream raises too ("the current stream of out's library ... is being captured into a CUDA graph ..."; a write: "the current stream of the data's library ..."). A read given no stream checks the current stream of each library and GPU among its outs once, and for `gpu=True` CuPy's current stream before CuPy makes the array (CuPy's stream-ordered `MemoryAsyncPool` would otherwise allocate it into the capture); a batch checks a stream only an out's `__cuda_array_interface__` names ("the stream ... that an out's __cuda_array_interface__ names ...") before it waits for or on it; `gpu=True` given `stream=` makes its array on that stream, checked first ("the stream given to this read (stream=), on which gpu=True would make its CuPy array ..."); and a write that copies its data first, given a stream other than the data's current one, checks that stream before it copies, since it would wait there for the copy ("the stream given to this write (stream=), which would wait on the GPU for the copy ..."). And a call whose stream is the legacy default stream while a stream that is not non-blocking is being captured ("this read was given the legacy default stream (or none), which CUDA lets nobody use while ..."): a CuPy `Stream()` is such a stream, PyTorch's streams are non-blocking, and a thread's current stream in CuPy and PyTorch is the legacy default stream unless it was set. Give such a call a non-blocking stream that is not being captured (`stream=torch.cuda.Stream()`, `stream=cupy.cuda.Stream(non_blocking=True)`), or make it once the capture has ended. The wrapper copies some data to write before the library sees it (data not contiguous in the order asked for, or not in this machine's byte order), on the data's library's current stream; so a write whose data's library's current stream is being captured raises `GpuError` before it copies, waits for or queues anything, whatever stream it is given (such a copy would be recorded into the caller's graph instead of run), and a write that needs such a copy while that stream is the legacy default stream and a blocking stream is being captured raises it in the same way. The stream is checked as the call starts: a capture begun on it during a read can still be invalidated by the copy there of a file the GPU path does not take, read on the CPU, and the read then fails. Memory the caller allocates itself beside a capture (a tensor for `out=`) is its own library's business.

By default GPU reads and writes borrow nothing: they use the library's own GPU buffers and keep them for the next call, as through 1.9.1. `CPPTIFF_GPU_LEND=1` lets Python's borrow from PyTorch's or CuPy's allocator instead; it is read at the process's first GPU read or write, and any other value leaves borrowing off, as does none. Set it only for a program that allocates no GPU memory while reads or writes run and leaves some GPU memory free beside what PyTorch or CuPy cache, or for a process that only loads data. What a call borrows comes out of the memory they cache for the program's own next requests, so on a nearly full GPU a training step beside reading threads can fail with an out-of-memory error although it had the room without them; and with next to no GPU memory free the steps of one thread that reads and then computes can fail too, although no call holds borrowed memory by then. It helps where that allocator holds idle what the calls lack, which the error of a call short of GPU memory says. nvCOMP's start needs memory free on the device itself: without borrowing, make a process's first GPU read or write of each codec before the program fills the GPU, or give the cache back once before it: in a process whose cache fills the GPU before its first zstd read, such reads are decoded on the CPU until that memory is free (said once on stderr), and with CPPTIFF_GPU_STRICT=1 each of them fails. With borrowing off the program's own requests can still find no memory, as before: after its cache was emptied, or where they are larger than the cache. The next paragraph is about calls with `CPPTIFF_GPU_LEND=1`, as is what is said further below of calls that borrow.

GPU reads into PyTorch tensors and CuPy arrays (`gpu=True`'s among them), and GPU writes from them, borrow their GPU buffers for the length of the call from that library's allocator (PyTorch's caching allocator, CuPy's memory pool) and give them back before they return: cpp-tiff keeps no big GPU buffer of its own between such calls (but for reads short of memory for nvCOMP's start, which go as with `CPPTIFF_GPU_LEND=0`: below). Memory known only by its `__cuda_array_interface__` (or under another allocator) borrows from PyTorch's or CuPy's allocator when the process already uses one on that GPU (the ones that have lent there, the last first, else PyTorch's, then CuPy's; nothing is imported for it), and keeps the library's own buffers otherwise. The memory stays in that allocator's cache, where your own allocations reuse it, which the allocator empties before it raises an out-of-memory error, and which `torch.cuda.empty_cache()` or `cupy.get_default_memory_pool().free_all_blocks()` gives back to the device; PyTorch's and CuPy's memory statistics count it (reserved between calls, allocated during one). It is about what such a call kept through 1.9.1: on a TITAN V with nvCOMP 6.0, 1.5 GiB for a read of a 256 MiB zstd stack and 1.2 GiB for its write (nvCOMP's own work memory is most of it); a lower CPPTIFF_GPU_PART_MAX_MB or CPPTIFF_GPU_WRITE_PART_MB makes it smaller. A call borrows what the last calls of its kind (read, or write of its compression, order and tiling) and size needed (up to twice a call's need, as sizes are grouped by powers of two); the block keeps its size while that need stays within a quarter below it, on the stream it runs on: the first call of a new kind or size borrows nothing and makes and frees its buffers itself (once slower), and so does the part of a call that needs more than it was lent; a zstd write that compressed its strips on the CPU for want of GPU memory (below) reports what its GPU route needed, so that the next one is lent that, as cpp-tiff cannot ask the allocator for more itself (but a need up to an eighth above the size its kind's blocks have changes nothing, as such a write reports what it planned, which is a little more than a write on the GPU takes). Calls of a kind that needs less than 64 MiB borrow nothing and keep the library's buffers, which one lookup decides. It is taken as the call starts and given back as it ends, also while another thread captures a CUDA graph (the allocator is asked with the thread's capture mode relaxed); a call whose own thread's current stream, or the stream given to it, is being captured borrows nothing (the call then raises its capture error, as without borrowing). When the GPU is short of memory, calls that borrow wait for one another in the order they came, each up to its time limit, so that every call gets the memory in its turn (but a write that cannot have its block at once, with 16 MiB left beside it, of the device's free memory and its allocator's cache, and of the device's free memory alone where that holds it, when that cache alone does not hold the block (CuPy's pool cannot say what it holds whole: there only a block that such a call gave back to it counts), does not wait: it runs on what the device has, in buffers the library makes and keeps for the writes with no block that follow it until a call ends alone, and, for zstd, compresses on the CPU where the device has no room for them, with 8 MiB to spare, even in parts of half their size limit (with CPPTIFF_GPU_STRICT=1 it leaves no such spare and cuts its parts as other writes do, failing where they do not fit, as with CPPTIFF_GPU_LEND=0); only its run once more waits): a call whose allocator cannot give it what it needs waits in the Python wrapper, one line per GPU, and calls that start while one waits take nothing and wait behind it; the first in line asks again (its own allocator, then the GPU's other one that has lent) as the others give their memory back. A call that cannot have it even alone takes half of it, a quarter, ..., down to 16 MiB, or nothing, keeps its place at the head of the line to its end, and works in smaller parts that fit what it got (below). The wait has a limit: CPPTIFF_GPU_TIMEOUT if set above 0, else (also where it is 0) 30 s for a read and 30 s plus 1 s per 50 MB for a write; then the call goes on as it would have. For a second after the allocator refused a block (it empties its cache first) it is not asked for as much again unless more memory has come back; under an artificial cap (`torch.cuda.set_per_process_memory_fraction`) calls can so be slower: leave CPPTIFF_GPU_LEND unset there. A request of the wrapper's that PyTorch's allocator refuses counts there as an out-of-memory event: it adds to `torch.cuda.memory_stats()['num_ooms']`, runs the OOM observers registered with PyTorch, and PyTorch empties its own cache before it refuses (CuPy's pool frees its free blocks). The line is cpp-tiff's own: the calls of its sibling library cpp-zarr in the same process wait in a line of their own, so a call of one can be refused memory a call of the other holds (it then runs once more, below). After a call's error that says its work may still run (or a call whose outcome is not known, as when an interrupt comes as it returns), calls on that GPU borrow nothing, and the memory lent to that call is kept with its out or data, until the library finds that the GPU's timed-out work has ended, in every CUDA context of the process (the wrapper asks it after each later call on that GPU and while a call waits to borrow there, which costs two atomic loads while no work is set aside anywhere; where a CUDA context is marked "cannot tell", as under Read straight into GPU memory above, that GPU stays paused and its memory kept until the context is reset or destroyed): the memory then goes back to its allocator, whatever context the lost call ran in; memory known only by its `__cuda_array_interface__` stays kept for the life of the process. The same holds while cpp-zarr's calls in the process have such work on that GPU. Memory of a call whose outcome is not known (an interrupt as it ran) stays kept for the life of the process.

The library keeps the GPU buffers (and pinned host memory) of the calls that do not borrow for the next call: every call without CPPTIFF_GPU_LEND=1, and with it calls that need less than 64 MiB, reads that go as with CPPTIFF_GPU_LEND=0 for want of memory for nvCOMP's start (below; those buffers stay until a call short of GPU memory or `gpu_release_buffers()` frees them), calls on other GPU memory where the process uses neither allocator on that GPU or whose memory is in a CUDA context of its own, C++ calls that lend it no memory (GpuTiffScratch in gpureadtiff.h), and the MATLAB functions; pinned host memory is kept in every case. After big zstd writes that is several GB of GPU memory. C++ callers and the MATLAB functions keep the library's own buffers; in a process whose Python calls borrow, they cannot use what those calls leave in PyTorch's or CuPy's cache and can fail for want of GPU memory sooner than before: leave CPPTIFF_GPU_LEND unset in such a process, or lend the C++ calls memory of the same allocator (GpuTiffScratch). `cpptiff.gpu_release_buffers()` frees them (in C++ gpuReleaseTiffBuffers(), in MATLAB clearing parallelReadTiffGPU and parallelWriteTiffGPU; after an error of one of them that says its work may still run, that MEX file keeps the gpuArray and stays locked for the rest of the session, so that clearing it does not unload it nor free anything), and the next call makes new ones; when another GPU read or write is under way in another thread as it is called, it frees nothing and returns at once, and it leaves the buffers of a GPU on which the work of a call that timed out may still run as they are, freeing those of the other GPUs (its frees wait for the other GPU work in their own CUDA context; a call that starts while it frees waits for it).

When the GPU is short of memory, a read or a write does not fail at once. A call whose next part has no room for its GPU buffers first lets its GPU work so far end, then goes on with one part in flight instead of two (a read), frees the library's own kept buffers that no call is using (when no other GPU read or write is under way on that GPU: a free waits for the GPU work in its context), and cuts its parts down to what the free memory holds, down to 8 MB or one strip or tile. The values and the files are the same, more slowly (CPPTIFF_GPU_PROFILE=1 says when a call did so: its line ends "| short of GPU memory: ..."). If its smallest part still has no room while other GPU reads or writes are under way on that GPU, it waits for them to end, up to its time limit (CPPTIFF_GPU_TIMEOUT), and tries once more (a read once for each such part, within one limit); while it waits, a GPU read or write that starts on that GPU meanwhile waits before it begins, until that call has made its room and its buffers (or has failed) or the new call's own time limit has passed (CPPTIFF_GPU_TIMEOUT, by default 30 s for a read and a write's own limit for a write, and those also where CPPTIFF_GPU_TIMEOUT is 0: never unlimited), and then runs as usual: it never fails for it, and a call is held so only while another is short of GPU memory and waiting. Calls on other GPUs are neither waited for nor held. Then it fails with a `cpptiff.GpuError`, "GPU: Not enough GPU memory for this read (57 MiB more needed, 17 MiB free, for its smallest part): ..." (or "(57 MiB needed; the driver reported 60 MiB free but could not allocate it, ..." where the free memory the driver reported could not be had), with no GPU work left running (`work_may_still_run` False) and none of its GPU buffers kept (while other GPU reads or writes are under way on that GPU, they are freed later); a write that fails so has not touched the file. On a 12 GB GPU a read of a 512 MiB zstd stack that keeps 3.1 GiB at ease worked with 37 MiB free. nvCOMP's compressor needs its own memory however small the part (about 380 MiB on that GPU), so a zstd write that cannot have it compresses its strips on the CPU instead, as a write without nvCOMP does, with the same values (said once in a process on stderr, "cpp-tiff: a GPU write compressed its zstd strips on the CPU, ...", and by CPPTIFF_GPU_PROFILE=1; the 512 MiB stack, whose zstd write keeps 1.8 GiB at ease, was so written with next to no GPU memory free in 0.58 s, where nvCOMP took 1.16 s at ease); CPPTIFF_GPU_STRICT=1 makes such a write fail with the message instead (a write that borrows and is the first of its kind borrowed nothing: it compresses on the CPU too where the allocator's cache could have lent the memory, and the next such write borrows it). Each zstd write so compressed on the CPU while others that borrowed fill the GPU sends one later write of the process there too, two at a time at most, although that one has borrowed its memory (not with CPPTIFF_GPU_STRICT=1): about as many of them are then compressed on the CPU as with `CPPTIFF_GPU_LEND=0`. A Python call that borrows and still fails "Not enough GPU memory" with none of its work left running is run once more by the wrapper: it waits at the head of its GPU's line until no other borrowing call is under way, asks its allocators for what it needed whole (a refusal gives that allocator's cache back to the device, where the library's own buffers can use it), and runs with that or, where they cannot lend it, as with CPPTIFF_GPU_LEND=0 (it lends the library nothing, so that it ends as the same call with CPPTIFF_GPU_LEND=0 would: on the CPU where only nvCOMP's start is short of memory, with the sized error where its buffers do not fit even without it); a read short of memory for nvCOMP's start takes no block that would leave the start no room on the device, and the reads like it go as with `CPPTIFF_GPU_LEND=0` at once, until nvCOMP has started: the library tries that again itself once a second, and after 1 s, then 2, 4, ... up to 60 s apart, one of them looks whether its allocator has the room by now (each look makes the next wait longer, also one that finds no room); its error then ends with what the allocators refused and lent. The library cannot free what other code holds: memory that PyTorch's or CuPy's allocator caches counts as used until `torch.cuda.empty_cache()` or `cupy.get_default_memory_pool().free_all_blocks()` gives it back (in MATLAB, clearing gpuArrays that are no longer needed), which the error says, with borrowing off also what PyTorch or CuPy holds idle there, if it is as much as the call lacked (while the work of a call that timed out may still run it leaves torch.cuda.empty_cache() out, which would wait for that work, and on that work's own GPU advises no free at all; the same for a CUDA context marked "cannot tell": in that context it advises no free, nor asking an allocator again, and in any other context of the process it leaves torch.cuda.empty_cache() out); `gpu=True` reads also need the output array's memory, which CuPy makes before the read. A process's first GPU read or write on a GPU that is nearly full can still fail outside this handling, in the GPU's setup ("GPU: Could not allocate GPU memory (cuMemAlloc): out of memory") or at a first kernel launch ("cuLaunchKernel: out of memory"): make a process's first GPU read or write before filling the GPU. nvCOMP's own start on a GPU is inside it: nvCOMP sets itself up at its first use of each codec on each GPU (2 MiB of GPU memory, and at its first zstd decompression 0.445 MiB more for each of the GPU's multiprocessors: 38 MiB on a TITAN V, 50 on an A100) and keeps a start that found no memory for the rest of the process (its status 1000, also once memory is free again; nvCOMP 6.0 and 6.1 on a TITAN V, 5.3 and 6.1 on an A100), so a call that would be a GPU's first use of an nvCOMP codec with less than 16 MiB free beyond its own buffers, and 0.5 MiB a multiprocessor more for zstd's decompressor (56 MiB on a TITAN V, 70 on an A100; 24 more, for whichever codec comes first, with CUDA_MODULE_LOADING=EAGER), makes room like any call short of GPU memory, and if the start is still short it does that codec's work on the CPU: a read decodes those zstd or deflate strips on the host (said once in a process on stderr, "cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP's start on this GPU (...)", and by CPPTIFF_GPU_PROFILE=1), a zstd write compresses on the CPU, nvCOMP is not called, and, where the start alone has no room, for a second the calls on that GPU do the same without asking the driver (a write that borrows, and a read that borrows and would ask for the give-back below, ask it once, unless they hold no borrowed block and their allocators cache nothing on that GPU, and use nvCOMP where its start now has room, as after that give-back), and where it has room but the buffers of a read made alone do not fit beside it, for a second the reads that borrow and decompress as much or more do; then the start is tried again. In a CUDA context your own code made with cuCtxCreate (PyTorch, CuPy and MATLAB use the GPU's primary context), nvCOMP's start also makes the primary context if it is not active, 308 MiB more on a TITAN V and 422 on an A100, which that reserve does not count: with less free, zstd or deflate reads there decode on the CPU until the process ends. With nvCOMP 5, whose compressor starts at a write's first compression, after the write has begun, a start that fails there also fails the writes compressing for the first time on that GPU at that moment, once; such a write leaves the slices it finished before the error, each right: write the file again. That reserve must be free on the device, beside any memory a call borrows, which cannot hold it. A Python call that borrows, or keeps the library's buffers as a small call does, and finds it short there has its allocator (PyTorch's caching allocator or CuPy's pool, the ones it borrows from) give what it caches on that GPU back to the device, and runs once more, where nvCOMP starts (where those allocators cache nothing there, a give-back would free nothing: the call does that codec's work on the CPU at once, in one run; and so does a read that the GPU would not decode enough faster than the call's CPU threads, its allocator's cache left as it is: a read asks for the give-back only with at least 128 zstd strips, or 64 deflate strips, for each CPU its threads can run on, a zstd strip counting once for each 128 KiB it decodes to, and with no more CPUs than its strips' size allows: for zstd 8 below 64 KiB, else 4; for deflate 8 below 256 KiB, 4 below 768 KiB, 1 below 3 MiB, else none; any other read still uses nvCOMP where the GPU has the room for its start and the read by itself, and once it has started; once it has started on memory an allocator gave back, for this or to make or refuse a block, or where only borrowed buffers left room for its start, such a read that borrows still goes to the CPU, until the GPU has room for that start and the read without it): once for each nvCOMP codec, GPU and process, never while a call's timed-out work may still run on any GPU of the process, nor while any CUDA context of the process is marked "cannot tell" (the codec's work then goes to the CPU), never once a call's work was lost on any GPU since the library asked, and never while another borrowing call is under way on that GPU (cpp-zarr's calls in the same process included: no give-back while either library's work may still run on any GPU of the process, as no block is asked for on a GPU while either's may still run there). With CPPTIFF_GPU_STRICT=1 a call that would otherwise fail for want of the start's room makes it too, whenever an allocator it borrows from caches GPU memory, and runs once more. This is one of two places where cpp-tiff makes an allocator empty its cache on purpose; the other is a write that needs a bigger block than the one it gave back to CuPy's pool, where the GPU has no room for it (and 16 MiB) beside what the pool caches: the pool then gives its free blocks on that GPU back to the device. (An allocator also empties its cache when it refuses a block, as a borrowing call's run once more can make it do.) For the give-back it asks for the device's whole memory, which the allocator refuses after emptying its cache on that GPU only (on a TITAN V 0.04 s for PyTorch's and 0.11 s for CuPy's, a time that grows with what the allocator caches, about 28 ms a GiB for PyTorch's on an A100 (0.67 s with 24 GiB cached), waiting for the GPU work under way on that GPU, not on others), and it counts as one more out-of-memory event in `torch.cuda.memory_stats()['num_ooms']` and runs the out-of-memory observers registered with PyTorch. Where memory that other code holds still leaves too little, the call does the codec's work on the CPU as above; where the device has the start's room but not the call's buffers beside it, the run once more lends it those, or where its allocators cannot lend them, runs as with CPPTIFF_GPU_LEND=0: on the CPU. Without `CPPTIFF_GPU_LEND=1` there is no such give-back. The same give-back is made for a call whose setup (the streams and events a slot makes at its first use) finds no GPU memory, at most once a second for each GPU, as with CPPTIFF_GPU_LEND=0 the library would have freed its own buffers for it. A C++ caller that passes GPU memory lent (GpuTiffScratch, keep or not) gets the request as an error, once a codec and GPU (a setup's: once a second): see gpureadtiff.h. CPPTIFF_GPU_STRICT=1 makes such calls fail instead (a read: "... its zstd or deflate strips would be decoded on the host, since GPU memory is too short for nvCOMP's start on this GPU ... (CPPTIFF_GPU_STRICT)"). Up to 1.9.1 such a read failed with "Not enough GPU memory ..." for as long as other code held the GPU. The reserve is asked also where other GPU work of the process, such as PyTorch's kernels, has already made the room nvCOMP's start takes, which cpp-tiff cannot tell: there a first zstd read with between its buffers and its buffers plus 56 MiB free (70 on an A100) decodes on the CPU, where nvCOMP could have started. While nvCOMP starts, the library's other calls on that GPU allocate no GPU memory, so that they cannot take the start's room between its check and the start: they wait, up to CPPTIFF_GPU_TIMEOUT (by default 30 s), and then go on. Where a start fails all the same, as where something else took that room, that call and later reads or writes on that GPU do that codec's work on the CPU, said once on stderr as for a missing nvCOMP (with CPPTIFF_GPU_STRICT=1 they fail, the first with "GPU: nvCOMP's zstd decompressor could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and nvCOMP does not let it start there again in this process: ..."). Such a first use also waits, inside nvCOMP and outside CPPTIFF_GPU_TIMEOUT, for the GPU work already under way in its CUDA context (5.7 s behind a kernel of 6 s, measured on an A100), and other calls' first uses of that codec there wait for it; the driver holds up every GPU memory allocation in that context meanwhile, the caller's own too.

A GPU read or write asks the driver for the GPU's free memory, which sizes its parts, only when it has to allocate: a process's first call on a GPU, a call whose kept buffers are too small for its parts (a bigger file, more files at once), the first call after `gpu_release_buffers()` or after a reset of the GPU's context, a call that runs short of GPU memory (above); and it asks again as such a call ends, after its frees. A call that allocated nothing and only frees buffers as it ends (such as those left from calls that overlapped it) adds what they gave back to the free memory it knows, and asks nothing; of reads that overlap only the last to end asks, or a call that starts before that, and calls that ask at the same moment share an answer. A call whose kept buffers are big enough asks nothing and takes the free memory found then, so its parts are those 1.9.1 chose unless other memory on that GPU was taken or given back since (by the caller's CuPy or PyTorch pools, another process, or another context of the process), which it sees once a buffer next grows: parts a little bigger than 1.9.1 would choose, which it already has the buffers for, or smaller ones until then, after memory was given back. The driver answers that query, and every allocation and free of GPU and pinned memory, one process at a time for the whole machine: beside a process that frees and allocates tens of GB of GPU memory, on any GPU of the machine, such calls can wait for seconds, as every GPU read and write could up to 1.9.1 (beside a process that freed 11 GB on another GPU of a machine with four 12 GB GPUs and allocated it again, NVIDIA's driver 580: reads and writes of 64 MB each that asked on every call, as 1.9.1's do, waited once, 0.18 to 0.35 s, in that query; warm calls of this version made no query and waited in no driver call). Calls that still allocate, and so can wait: those above; a read that decodes strips on the host under a CPPTIFF_GPU_KEEP_MB of less than about 171 MB (0 too), which pins its staging and lets it go every call, and a read of a strip or tile whose staging and a quarter is more than the cap; a zstd write on the GPU whose compressed strips outgrow the buffers kept for them (a zstd write whose packed strips find no GPU memory left copies them back one by one instead of failing). To keep calls from waiting: make the first call on each GPU with the largest file or batch, keep CPPTIFF_GPU_KEEP_MB at its default, and do not call `gpu_release_buffers()` in a loop.

CPPTIFF_GPU_WRITE_PART_MB sets the most a write takes from the GPU at once (by default 256 MB, and for zstd about 6 strips for each of the GPU's multiprocessors, up to 2 GB: nvCOMP compresses a part's strips side by side; at most a 24th of the GPU's free memory as the library last asked it, above)

#### Processes made by fork()
Processes made by fork() (multiprocessing's default on Linux before Python 3.14, PyTorch's DataLoader workers) can read and write with several threads, also after their parent did. Import cpptiff before forking: a child that imports it only after the fork, from a parent that ran OpenMP code with several threads on the same OpenMP runtime, can still hang at its first call with several threads. In such a child, calls with several threads run on a thread the child starts for them, which costs a little per call; calls with one thread run where they are called. Give each worker num_threads (the CPUs divided among the workers, or 1 for workers that make many small reads): workers that each use every CPU make one another's calls several times slower. CPPTIFF_FORK_DIRECT=0 sends the reads of one thread to the child's thread too. GPU reads and writes take the same route, but a child can use the GPU only if its parent had not used CUDA before forking (CUDA's rule, for any library): otherwise they fail with an error that says so. `cpptiff.gpu_available()` starts CUDA too, so children forked after it cannot use the GPU. Use the spawn or forkserver start method for workers that use the GPU
````
import multiprocessing as mp
import cpptiff

def load(name):
    return cpptiff.read_tiff(name, num_threads=4).mean()

if __name__ == '__main__':
    with mp.get_context('fork').Pool(8) as p:
        means = p.map(load, ['a.tif', 'b.tif'])
````

## CMake

The C++ library can be compiled using the CMakeLists.txt file

### Prerequisites
1. CMake downloads the dependencies (LibTIFF, zlib, libdeflate and zstd) when it configures the build, so the first configure needs internet access
2. Currently the only officially supported compiler is gcc on Linux and Mac and MinGW on Windows but others may work

### Download and Install
````
git clone https://github.com/abcucberkeley/cpp-tiff
cd cpp-tiff
mkdir build
cd build
cmake ..
make -j
make install
````

### What the library exports
On Linux, macOS and Windows the library exports cpp-tiff's own functions and the functions of the libtiff built into it, so a program can call libtiff through it (tiffio.h is installed with cpp-tiff's headers). Since 1.9.1 the Windows DLL exports cpp-tiff's functions and libtiff's API as libtiff's libtiff.def lists it (175 names with libtiff 4.7.1: the 197 it lists less those of parts of libtiff the library does not link), and nothing else: none of the zstd, libdeflate and zlib built into it, of libgcc or of cpp-tiff's internals, which the DLLs up to 1.9.0 exported with every other name in them (938 names in 1.9.0). Apart from TIFFOpenW and TIFFOpenWExt, which only Windows has, that is a subset of what the Linux and macOS libraries export, which also export about 100 other libtiff names (102 with libtiff 4.7.1, such as TIFFFillStrip, _TIFFGetOffsetFromDirNumber, the codecs' TIFFInit functions, LogL16toY, uv_decode and the fax tables): a program that calls one of those links on Linux and macOS but not against the DLL. A program that was linked to an earlier DLL must be linked again for this one: the linker may have given it names such as libgcc's _Unwind_Resume from the DLL, which it now takes from its own libraries. cmake -DCPPTIFF_WINDOWS_EXPORTS=OFF builds a DLL that exports every name, as up to 1.9.0

### Reading into GPU memory and writing from it
gpureadtiff.h reads files straight into GPU memory, decompressing on the GPU, and gpuwritetiff.h writes them from GPU memory, compressing zstd strips on the GPU (see the Python section; Linux only for now). An overload of each takes GPU memory lent for the call's GPU buffers (a GpuTiffScratch, gpureadtiff.h: the block, whether buffers the call makes itself are kept, and what the call needed and used; gpuTiffGaveBack, to say that the allocator gave cached memory back to the GPU), so that a caller whose allocator caches GPU memory, as PyTorch's and CuPy's do, has the library keep no large GPU buffer between calls; given none, the library keeps its own buffers, as up to 1.9.1. Building needs nothing more: the library loads the NVIDIA driver when a GPU read or write first needs it, and nvCOMP (version 5 or 6: pip install "nvidia-libnvcomp-cu12>=5,<7", or set CPPTIFF_NVCOMP_LIBRARY to its libnvcomp file) when one first has zstd or deflate strips to decompress or zstd strips to compress, and builds and runs without either (without nvCOMP, those are done on the CPU). Bindings whose own GPU calls belong to a read or write set the calling thread's CUDA stream capture mode to relaxed around them with gpuTiffRelaxCaptureMode() and set it back with gpuTiffRestoreCaptureMode(), as the Python wrapper does (gpureadtiff.h). A stream given as CU_STREAM_PER_THREAD (2) in a child made by fork(), where the call runs on another thread, is waited for before the call (the call then orders its work after the legacy default stream)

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
size = getImageSizeMex('path/to/file.tif');
````

#### parallelReadTiff - Read a Tiff image into an array
````
% (y, x, z), or (y, x, c, z) for RGB/RGBA
im = parallelReadTiff('path/to/file.tif');
% Read slices 1 through 10
im = parallelReadTiff('path/to/file.tif',[1 10]);
````

#### parallelReadTiffGPU - Read a Tiff image into a gpuArray
For data needed on the GPU anyway: parallelReadTiff's values, read straight into GPU memory (see "Read straight into GPU memory" in the Python section). Needs Linux, the Parallel Computing Toolbox and an NVIDIA GPU; zstd and deflate are decompressed on the GPU with nvCOMP (pip install "nvidia-libnvcomp-cu12>=5,<7"), whose library file CPPTIFF_NVCOMP_LIBRARY names, and on the CPU without it, which the warning tiff:noNvcomp says once in a MATLAB session. Short of GPU memory it frees the library's idle buffers and reads in smaller parts before it fails with the error tiff:gpuError ("GPU: Not enough GPU memory for this read ..."), as the Python section says. The release archives do not include parallelReadTiffGPU and parallelWriteTiffGPU: build cpp-tiff from source and install it into jenkinsBuild/install (`cmake -DCMAKE_INSTALL_PREFIX=install ..` and `make install` in a folder jenkinsBuild), then run compile_parallelReadTiffGPU.m and compile_parallelWriteTiffGPU.m from mexSrc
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

The optional third to fifth arguments are the mode ('w' writes a new file, 'wc' a new file of the classic layout, 'a' appends slices to an existing one), the compression ('lzw' by default, 'zstd' or 'none') and the tile size (0 by default for strips, or a multiple of 16 for square tiles). 'w' writes every slice's directory at the start of the file, before the image data, so that readers find them all at once instead of one after each slice's data (much faster to open a stack of many slices from network storage); the file is the same TIFF to every reader (libtiff, MATLAB, Fiji and Bio-Formats read it as they read the classic layout), and a write cut short holds exactly the slices that were finished. 'wc' writes each directory after its slice's data, as cpp-tiff wrote 'w' before. On macOS 'w' writes the classic layout, as 'wc' does, because there linking each finished slice made the write wait for the disk at its end; 'wf' puts the directories first there.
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
parallelWriteTiff's write of a gpuArray, with the same arguments (see "Write from GPU memory" in the Python section: zstd strips are compressed on the GPU, and LZW and uncompressed files are parallelWriteTiff's, byte for byte). Needs what parallelReadTiffGPU needs. Short of GPU memory it writes as parallelReadTiffGPU reads; a zstd write without the GPU memory for nvCOMP's compressor compresses on the CPU (said on stderr, with no MATLAB warning) unless CPPTIFF_GPU_STRICT=1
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
