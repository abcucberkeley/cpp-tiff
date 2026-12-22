# GPU reads and writes in detail

This page gives the exact behavior of cpp-tiff's GPU reads and writes: GPU memory, time limits, waiting, error texts and measurements. The [README](../README.md) says what most users need. The C++ interface is described in [src/gpureadtiff.h](../src/gpureadtiff.h) and [src/gpuwritetiff.h](../src/gpuwritetiff.h).

Unless a paragraph says otherwise, it is about the default, where calls do not borrow GPU memory (`CPPTIFF_GPU_LEND` not set to `1`).

Some words used below:

- **Strip:** a piece of a slice that the file stores, and compresses, on its own. What is said of strips holds for tiles.
- **Part:** the strips a call sends to the GPU at once. A big read or write is done in several parts.
- **Pinned memory:** host memory that the GPU can copy from and to directly.
- **Stream:** a queue of GPU work. The work in one stream runs in order.
- **CUDA context:** what holds a process's memory and kernels on a GPU. PyTorch, CuPy and MATLAB all use one, the GPU's primary context.
- **Multiprocessors:** the GPU's processing units. A TITAN V has 80, an A100 108.

## Buffers the library keeps

The library keeps the GPU buffers and the pinned memory of a call for the next one. A read or write has buffers for two parts, so that one can be read or written while the GPU works on the other.

| GPU | Call | GPU memory kept |
|---|---|---|
| TITAN V, nvCOMP 6.0 | read of a 256 MiB zstd stack | 1.5 GiB |
| TITAN V, nvCOMP 6.0 | write of a 256 MiB zstd stack | 1.2 GiB |
| a 12 GB GPU | read of a 512 MiB zstd stack | 3.1 GiB |
| a 12 GB GPU | write of a 512 MiB zstd stack | 1.8 GiB |

Most of it is nvCOMP's own work memory. Smaller parts need less.

`cpptiff.gpu_release_buffers()` frees the buffers (C++: `gpuReleaseTiffBuffers()`; MATLAB: clear parallelReadTiffGPU and parallelWriteTiffGPU). The next call makes new ones.

- While another GPU read or write is under way, it frees nothing and returns at once.
- It leaves the buffers of a GPU where the work of a timed-out call may still run, and frees those of the other GPUs.
- A free waits for the other GPU work in its CUDA context. A call that starts while the buffers are being freed waits for that.

After a reset of the GPU's context, which frees the buffers itself, the next call makes new ones too.

## Size of the parts

The defaults, without the environment variables:

| | Size of a part | On a full GPU |
|---|---|---|
| Read | 4 strips for each multiprocessor, between 256 MB and 1 GB | at most an eighth of the free memory, but not below 64 MB |
| Write, zstd on the GPU | 6 strips for each multiprocessor, between 256 MB and 2 GB | at most a 24th of the free memory, but not below 16 MB |
| Other writes | 256 MB | at most a 24th of the free memory, but not below 16 MB |

nvCOMP works on a part's strips side by side, so it needs many of them at once. `CPPTIFF_GPU_PART_MAX_MB` and `CPPTIFF_GPU_WRITE_PART_MB` set the size instead; `0` means 1 MB, not "no limit". A call short of GPU memory makes its parts smaller still (below).

A read that decompresses strips on the CPU also limits the pinned memory of a part, see "Pinned memory" below.

`CPPTIFF_GPU_PROFILE` prints a line for each call with the size limit of its parts, the free memory that limit came from, and how often the process has asked the driver for it. Any value turns it on, `0` too.

## When the driver is asked

The driver answers a query for free memory, and makes every allocation and free of GPU and pinned memory, one process at a time for the whole machine. Beside a process that allocates and frees tens of GB on any of the machine's GPUs, a call that does one of these can wait for seconds.

So a call asks for the free memory only when it has to allocate, or when more free memory could help it:

- a process's first call on a GPU;
- a call whose kept buffers are too small for its parts, as for a bigger file or more files at once;
- the first call after `gpu_release_buffers()` or after a reset of the GPU's context;
- a call that runs short of GPU memory;
- a call that works in more parts than it would with the whole GPU free, going by the free memory found earlier.

A call that allocated asks again as it ends. Of reads that overlap, only the last to end does, or the next call that starts. A last read that allocated and freed nothing asks nothing; the next call that needs to allocate asks then. Calls that ask at the same moment share an answer.

A call that allocated nothing, but frees buffers that other calls left, adds their size to the free memory it knows and asks nothing.

Any other call uses the free memory found earlier. If other code has taken GPU memory since, this does no harm, as the call allocates nothing. If other code has given memory back, the first call that this can help asks, and then works in bigger parts.

While most of the GPU is in use, by other code or by cpp-tiff's own kept buffers, calls that work in more parts for it ask every time, as all of 1.9.1's calls did, and so can wait. On a GPU of 12 GB this is common for writes of 256 MB and more.

Measured on a machine with four 12 GB GPUs and NVIDIA's driver 580, beside a process that freed 11 GB on another GPU and allocated it again: 64 MB reads and writes that asked on every call, as 1.9.1's did, waited once for 0.18 to 0.35 s. Calls that found their buffers big enough did not wait.

These calls still allocate each time, and so can wait:

- a read that decompresses on the CPU with `CPPTIFF_GPU_KEEP_MB` below about 171, or with a strip too big for that limit;
- a zstd write whose compressed strips outgrow the buffers kept for them.

To keep calls from waiting, make the first call on each GPU with the largest file or batch, leave `CPPTIFF_GPU_KEEP_MB` at its default, and do not call `gpu_release_buffers()` in a loop.

## When the GPU is short of memory

A call whose next part has no room does the following, in this order:

1. It lets its GPU work so far end. A read then works on one part at a time instead of two.
2. It frees the library's kept buffers that no call is using, if no other GPU read or write is under way on that GPU.
3. It makes its parts smaller, down to 8 MB (or a quarter of the size limit, if that is less) or one strip.
4. A zstd write whose smallest part still has no room compresses on the CPU, without waiting for other calls.
5. If there is still no room, the call waits for the other GPU reads and writes on that GPU to end, and tries once more. All such waits of a call share one time limit, `CPPTIFF_GPU_TIMEOUT` or its default; with `0` they have none.
6. It fails with "Not enough GPU memory".

The values and the files are the same, more slowly. The line of `CPPTIFF_GPU_PROFILE` then ends with "| short of GPU memory: ...".

While a call waits in step 5, other GPU reads and writes that start on that GPU wait before they begin. They go on when that call has its memory or has failed, or when their own limit has passed: `CPPTIFF_GPU_TIMEOUT`, by default 30 s for a read, and 30 s plus 1 s per 50 MB for a write. This limit also holds with `CPPTIFF_GPU_TIMEOUT=0`. A call never fails because of this wait. Calls on other GPUs neither wait nor are waited for.

On a 12 GB GPU a read of a 512 MiB zstd stack, which keeps 3.1 GiB when there is room, worked with 37 MiB free.

### zstd writes

nvCOMP's compressor needs its own GPU memory however small the part is, about 380 MiB on a 12 GB GPU. A zstd write that cannot have it compresses its strips on the CPU, with the same values. The process says so once on stderr: "cpp-tiff: a GPU write compressed its zstd strips on the CPU, ...".

On that GPU a 512 MiB stack was written so in 0.58 s with next to no GPU memory free. With room, nvCOMP took 1.16 s.

With `CPPTIFF_GPU_STRICT=1` such a write fails instead. A write whose compressed strips find no GPU memory copies them back one by one instead of failing.

### The error

A call that fails for want of GPU memory raises `cpptiff.GpuError`. No GPU work is left running (`work_may_still_run` is False), and none of its GPU buffers are kept; they are freed later if other calls are under way. A write that fails so has not touched the file. The message says what was needed and what was free:

- "GPU: Not enough GPU memory for this read (57 MiB more needed, 17 MiB free, for its smallest part): ..."
- "... (57 MiB needed; the driver reported 60 MiB free but could not allocate it, ..." if the free memory could not be had, for example because other code took it.
- "... (17 MiB free, for its setup): ..." if there was no room for the library's kernels, streams or events. "Not enough pinned host memory for this read (cuMemHostAlloc, for its setup)" is the same for pinned memory.

A write's message has the file's name before "Not enough GPU memory for this write".

The message goes on with what gives memory back: `torch.cuda.empty_cache()`, `cupy.get_default_memory_pool().free_all_blocks()`, or in MATLAB clearing gpuArrays. While the work of a timed-out call may still run it leaves out the frees that would wait for that work.

The message ends with a hint if the call lacked memory for its own buffers (the first two messages above, but not for nvCOMP's start), the program has loaded PyTorch or CuPy, borrowing is off, and no timed-out work may still run: "; if PyTorch or CuPy holds memory idle on this GPU, CPPTIFF_GPU_LEND=1, set before the process's first GPU read or write, lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves some free: see README.md".

### The kernels' memory

The driver keeps some GPU memory for kernels to run in: 250 MiB on a TITAN V, 338 MiB on an A100. When a kernel needs more of it and there is no room, the driver lets go of all of it. This can also be a kernel of your own code.

cpp-tiff takes that memory back before it allocates. If other code has taken it meanwhile, a call tries for 0.1 s more and then fails with "cuLaunchKernel: out of memory; the GPU memory the driver keeps for running kernels was given up when the GPU ran out, and other code has taken it: ...". A write that fails so may have begun; its file then holds the slices finished before.

## nvCOMP's start

nvCOMP sets itself up at its first use on each GPU, separately for zstd decompression, deflate decompression and zstd compression. This start takes GPU memory that is never given back: 2 MiB, and for zstd decompression 0.445 MiB more for each multiprocessor.

If a start finds no memory, nvCOMP stays unusable for that codec in the process (its status 1000), even after memory is freed. This was measured with nvCOMP 6.0 and 6.1 on a TITAN V and 5.3 and 6.1 on an A100.

So cpp-tiff starts nvCOMP only when enough GPU memory is free beside the call's own buffers:

| | Rule | TITAN V | A100 |
|---|---|---|---|
| zstd decompression takes | 2 MiB and 0.445 MiB per multiprocessor | 38 MiB | 50 MiB |
| cpp-tiff wants free for it | 16 MiB and 0.5 MiB per multiprocessor | 56 MiB | 70 MiB |
| wanted for deflate or zstd compression | 16 MiB | 16 MiB | 16 MiB |

With `CUDA_MODULE_LOADING=EAGER` the first codec to start, whichever it is, takes the zstd row and 24 MiB more.

A call that finds less makes room as described above, but does not wait for other calls (with `CPPTIFF_GPU_STRICT=1` it does). If the start is still short, that codec's work is done on the CPU: a read decompresses its strips there, a write compresses them there. For a second the other calls on that GPU do the same without asking the driver; then the start is tried again.

The process says so once on stderr: "cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP's start on this GPU (...)". With `CPPTIFF_GPU_STRICT=1` such calls fail instead.

Memory that PyTorch or CuPy cache does not count as free. In a process whose cache fills the GPU before its first zstd read, such reads run on the CPU until that memory is given back. So make the first GPU read or write of each codec before the program fills the GPU, or give the cache back once before it.

Some special cases:

- **Other kernels** of the process may already have made the room that a start takes. cpp-tiff cannot tell, so a first zstd read may use the CPU where nvCOMP could have started.
- **Waiting.** A first use waits, inside nvCOMP, for the GPU work already under way in its context. `CPPTIFF_GPU_TIMEOUT` does not count this: it took 5.7 s behind a kernel of 6 s on an A100. The driver holds up all GPU memory allocations in that context meanwhile, your own too.
- **Other calls** of the library take no GPU memory on that GPU while a start is made. They wait up to `CPPTIFF_GPU_TIMEOUT`, by default 30 s, and then go on.
- **A start that fails all the same** leaves that codec to the CPU on that GPU for the rest of the process. This can happen even where memory was plentiful when the call looked, if the program or another process fills the GPU while the start waits for running GPU work. With `CPPTIFF_GPU_STRICT=1` the calls fail, the first with "GPU: nvCOMP's zstd decompressor could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and nvCOMP does not let it start there again in this process: ...".
- **nvCOMP 5** starts its compressor after a write has begun. If that fails, the zstd writes compressing for the first time on that GPU at that moment fail once. Such a file holds the slices finished before the error, each right. Write it again.
- **A context your own code made** with cuCtxCreate: nvCOMP's start there also makes the GPU's primary context if there is none, 308 MiB more on a TITAN V and 422 MiB on an A100. cpp-tiff does not count this. With less free, zstd or deflate reads there use the CPU until the process ends.

## Time limits

`CPPTIFF_GPU_TIMEOUT` is the number of seconds a call waits for each part's GPU work. By default it is 30, plus 1 for each 50 MB of a read's output or a write's data. With `0` there is no limit. The limit exists because nvCOMP can hang on damaged data.

Each wait has the limit for itself, and it starts when the work queued before the call on its stream is done. The work of the CPU between the waits is not timed. After an error the call waits for its GPU work once more, up to the limit. So a read that fails normally returns only once its GPU work has ended.

The limit does not count:

- the work you queued on the stream before the call;
- CUDA's setup at a process's first GPU call on a GPU: loading the kernels and the first allocations;
- a tiled write's copy of the data to host memory;
- the copy of a file that the GPU could not decompress and that was read on the CPU instead;
- freeing, at a call's end, the buffers it outgrew. This waits for the other GPU work in the CUDA context, your own too. It is left for later while another call is under way on that GPU. Calls that start there meanwhile wait for it.

A setup that failed is not tried again for 3 s. Calls in that time get its error, with a note that it is an earlier attempt's. A setup that failed for want of GPU memory is tried again at the next call. One that cannot succeed, because the driver cannot load the kernels, is not tried again.

## After a timeout

A call that gives up while its GPU work may still be running raises `cpptiff.GpuError` with `work_may_still_run` True. The message says "its work may still write into out" for a read, or "its work may still read the data" for a write. It comes after one of these:

- "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (n s)"
- "could not confirm that the GPU finished this read (error)", if waiting ended in a CUDA error

Keep out, or the data, alive and do not reuse it. In C++ and MATLAB, look for "its work may still" in the message.

A write that fails so leaves a file with the slices finished before the error, each right. It opens normally, so write it again.

One error is different: "could not confirm that the streams of this read are idle (...); it had queued no GPU work, so nothing of it writes into out". `work_may_still_run` is False there, and out can be used again. But GPU calls on that GPU fail, as below, until those streams answer.

### Other calls

Until that work ends, GPU reads and writes that begin on the same GPU fail at once, touching no GPU memory. Their message contains "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes cannot run until it ends". Then they work again. Calls that were already under way end on their own clock.

Calls on the process's other GPUs go on as usual. So do calls in another CUDA context of the same GPU; they share it with the stuck work (they took twice as long). Up to 1.9.1 they all failed.

If the timeout came from the data, the file would hang another GPU too. Read it on the CPU.

### What waits for the stuck work

These wait for it without a limit, whoever makes them (measured with NVIDIA's driver 580). cpp-tiff makes none of them.

- **A free of that GPU's own memory,** also by PyTorch's or CuPy's allocator.
- **`torch.cuda.empty_cache()`,** because it empties the cache of every GPU. It returned 96 s later, when a kernel on the other GPU ended, and `torch.cuda.memory_reserved()` waited behind it.
- **Tearing down a CUDA context** of the process, on any GPU.
- **MATLAB's `reset(gpuDevice)`.** Behind kernels of 8, 25 and 60 s it returned 0.2 s after the kernel ended, and GPU reads and writes then worked again.
- **MATLAB's `gpuDevice(2)`,** which selects another GPU. It returned when the kernel on the first GPU ended, 37 s later.

So to free memory on another GPU, make that GPU CuPy's current device and call `cupy.get_default_memory_pool().free_all_blocks()`, which returned at once. To use another GPU from MATLAB, use another MATLAB process, such as a parpool worker.

If the work never ends, only restarting the process makes that GPU usable again.

### What cpp-tiff keeps alive

After such an error cpp-tiff keeps its own reference to out or the data, so that the memory is not handed on while the GPU may use it.

- **Python** lets go of it when the library finds that the timed-out work on that GPU has ended. It looks after each later call there. Memory known only by its `__cuda_array_interface__` is kept for the life of the process.
- **An interrupt** (KeyboardInterrupt, SystemExit) during a call has the same effect, unless the call had already worked, or had failed without its work still running. If the outcome is not known, the memory is kept for the life of the process.
- **MATLAB** functions keep the arrays for the life of the process. The MEX file stays locked, so clearing it neither unloads it nor frees anything.
- **A call refused for its arguments** keeps nothing.

In rare cases the library cannot find out whether the work has ended, for example when host memory ran out as the call failed. It then marks that CUDA context "cannot tell". Its buffers and the kept arrays stay until the context is reset or destroyed. Later calls there still work, but never free the library's buffers.

## Pinned memory

A read that decompresses strips on the CPU does so into pinned memory, in two buffers, one for each part. This concerns zstd and deflate without nvCOMP, LZW with `CPPTIFF_GPU_LZW=0`, and other compressions.

`CPPTIFF_GPU_KEEP_MB` is the limit for what is kept of it, in MB; fractions are allowed. The default is 1024, or an eighth of the memory the process may use if that is less. cpp-zarr's `CPPZARR_KEEP_MB` follows the same rule.

- Each of the two buffers is kept up to half of the limit.
- Such a read's parts use at most 3/8 of the limit, but at least 64 MB, so their buffers normally fit it.
- With a limit under about 171 MB, `0` too, the parts use 64 MB, and the buffers are freed as the read ends alone.
- A strip that needs more than a part may use is a part of its own. Its buffer is a quarter bigger than the strip, and is kept if it is no more than the whole limit. Otherwise it is made anew for each read.
- With `0` nothing is kept.

The limit is for each buffer: every GPU read that runs at the same time has two of its own on its GPU.

The read frees bigger buffers as it ends, if no other GPU call is under way on that GPU and no timed-out work is left there. Bigger buffers made by reads that decompress on the GPU stay.

## Borrowing from PyTorch or CuPy

This section is about `CPPTIFF_GPU_LEND=1`. The [README](../README.md#borrow-gpu-memory-from-pytorch-or-cupy) says when to set it, and when not to. Only the exact value `1` turns it on, read at the process's first GPU read or write.

### Who borrows, and from whom

- A read into a PyTorch tensor, or a write from one, borrows from PyTorch's caching allocator. With CuPy arrays, gpu=True's too, it is CuPy's memory pool.
- Other GPU memory, known only by its `__cuda_array_interface__`, borrows from the allocator that last lent on that GPU, else from PyTorch's or CuPy's if the process already uses one there. Nothing is imported for this.
- Only PyTorch's own caching allocator and CuPy's `MemoryPool` lend. With another one, such as RMM for CuPy or PyTorch's cudaMallocAsync, that library lends nothing.
- Calls that need less than 64 MiB borrow nothing and use the library's kept buffers.
- C++ calls borrow only what the caller lends them (`GpuTiffScratch` in gpureadtiff.h). The MATLAB functions never borrow. In a process whose Python calls borrow, they cannot use what those leave in PyTorch's or CuPy's cache, and can run short of GPU memory sooner.
- A call made from inside an allocator's own work, such as an out-of-memory observer, a memory hook or a finalizer, borrows nothing.

The memory is borrowed as the call starts and given back as it ends. It then stays in the allocator's cache, where your own allocations reuse it. The memory statistics of PyTorch and CuPy count it: as allocated during a call, as reserved between calls. Pinned memory is always the library's own.

### How much

A call borrows what the last calls of its kind needed. A kind is a read or a write, for a write also its compression, order and tiling, and a size, where sizes are grouped by powers of two. So a call can borrow up to twice what it needs. The size stays the same while the need is no more than a quarter below it.

The first call of a kind borrows nothing. It makes and frees its own buffers, once more slowly. So does a part that needs more than was borrowed. A write that borrows nothing does not move its kind's size for a need up to an eighth above it.

CuPy's pool cannot say whether it holds a block whole. A call that runs for the first time asks it only for a block that an earlier call gave back, or for what is free on the GPU itself. Memory that only your own CuPy arrays left in the pool is therefore used only by a call that has failed for want of memory and runs once more.

### Waiting in line

Reads that cannot have what they need wait in line, one line for each GPU, in the order they came. While one waits, calls that start take nothing and wait behind it. The first in line asks again as others give memory back: its own allocator, then the other one if it has lent on that GPU.

A read that cannot have the memory even with no other borrowing call under way takes half of it, a quarter, and so on down to 16 MiB, or nothing. It then works in smaller parts and keeps its place at the head of the line to its end. If nvCOMP has not started yet and the read's buffers do not fit beside its start, it takes no smaller block.

Writes do not wait at first. If a write cannot have its memory at once, with 16 MiB left free on the GPU, it uses what the GPU has. A zstd write then compresses on the CPU if there is no room for nvCOMP with 8 MiB to spare. While the GPU is full of such writes, one or two at a time may be compressed on the CPU although they have borrowed. With `CPPTIFF_GPU_STRICT=1` neither happens: the write needs no spare, and fails where its buffers do not fit.

A wait in line is limited to `CPPTIFF_GPU_TIMEOUT` if that is above 0, else to 30 s for a read, and 30 s plus 1 s per 50 MB for a write. Then the call goes on without its turn. cpp-zarr's calls in the same process have a line of their own, so a call of one library can be refused memory that the other holds.

### A second run

A call that borrows, or a small one that uses the kept buffers, and fails with "Not enough GPU memory" runs once more by itself. It waits at the head of the line until no other borrowing call is under way, and asks its allocators for all it needed. An allocator that refuses gives its cache back to the GPU, where the library's own buffers can use it. If the call fails again, the error ends with what the allocators refused and lent.

### Refusals

An allocator empties its cache before it refuses a request. For PyTorch a refusal also counts as an out-of-memory event: it adds to `torch.cuda.memory_stats()['num_ooms']` and runs the out-of-memory observers registered with PyTorch.

For a second after a refusal the allocator is not asked for as much again, unless it has more room by then. Under an artificial limit (`torch.cuda.set_per_process_memory_fraction`) calls can therefore be slower: leave borrowing off there.

### nvCOMP's start

nvCOMP's start needs memory that is free on the GPU itself; borrowed memory does not help. If a borrowing call finds it short, its allocators give what they cache on that GPU back, and the call runs once more. This happens once in a process for each codec and GPU. The same is done at most once a second for a call whose setup finds no GPU memory.

- CuPy's pool frees its unused blocks. PyTorch's allocator is asked for the GPU's whole memory, which it refuses after emptying its cache on that GPU. That is one more out-of-memory event.
- For PyTorch it took about 30 ms per GiB cached (2.2 s with 79 GiB on an A100, 0.35 s with 11 GiB on a TITAN V). It waits for the GPU work under way on that GPU.
- It is not done while the work of a timed-out call may still run on any GPU of the process, cpp-zarr's calls included, nor when the allocators cache nothing there. The codec's work then runs on the CPU.
- With `CPPTIFF_GPU_STRICT=1` every call that would fail for want of the start's memory does it, if its allocators cache anything. It does so also while the work of a timed-out cpp-tiff call may still run on another GPU.

A read asks for this only if the GPU would be clearly faster than the CPU threads the call can use. It needs at least 128 zstd strips or 64 deflate strips for each CPU; a zstd strip counts once for each 128 KiB it decompresses to. And it must not have more CPUs than this:

| Compression | Size of a strip, decompressed | Most CPUs |
|---|---|---|
| zstd | below 64 KiB | 8 |
| zstd | 64 KiB or more | 4 |
| deflate | below 256 KiB | 8 |
| deflate | below 768 KiB | 4 |
| deflate | below 3 MiB | 1 |
| deflate | 3 MiB or more | none |

Other reads use nvCOMP if the GPU has room for its start by itself. If nvCOMP started only in memory that an allocator gave back, such reads stay on the CPU until the GPU has room for the start and the read without that memory.

A read whose buffers do not fit beside nvCOMP's start borrows nothing, and the reads like it go on as without borrowing. After 1 s, then 2 s, 4 s and so on up to 60 s, one of them looks whether there is room by now. Their buffers are the library's own and are kept until a call short of GPU memory or `gpu_release_buffers()` frees them.

cpp-tiff empties a cache on purpose in two more cases, both for CuPy's pool: when it has no room for what a call needs in its second run, and when it has none for a write that needs a bigger block than before.

### After a timeout, and beside captures

After a call whose work may still run, calls on that GPU borrow nothing until the work has ended, and the memory that call borrowed is kept until then. The same holds while cpp-zarr's calls in the process have such work there.

A call borrows also while another thread captures a CUDA graph. If the call's own stream is being captured, or the current stream of its thread, it borrows nothing.

### What it costs

- On an A100 a program that emptied PyTorch's or CuPy's cache after every burst of calls took 1.02 to 1.30 times as long in most cases as without borrowing. Eight 4 MiB zstd writes at once took 4.3 times as long.
- A call's time limit can be passed by the time it takes to pin host memory, up to about 0.2 s in our tests with 256 MiB writes. A zstd write that has borrowed pins it while the GPU compresses, before the wait that the limit is for. Without borrowing it does so between two waits.

## CUDA graph captures

While a stream is captured in CUDA's default mode, which `torch.cuda.graph` uses, CUDA refuses other threads the calls it holds unsafe, such as allocating GPU memory, and ends the capture with an error when one is tried. cpp-tiff sets the capture mode of the calling thread to relaxed around its CUDA calls and sets it back before it returns. So does the Python wrapper around its calls of CuPy and PyTorch.

The library's GPU work is on streams of its own and never becomes part of a graph. A call made while its own thread captures runs at once.

CUDA forbids two things in every mode. A call that would do one raises `cpptiff.GpuError` before it queues anything. `work_may_still_run` is then False, and the capture is left as it was.

- **The call's stream is being captured:** "the stream given to this read is being captured into a CUDA graph ...", or "the current stream of out's library ..." if no stream was given.
- **The call's stream is the legacy default stream while a blocking stream is being captured:** "this read was given the legacy default stream (or none), which CUDA lets nobody use while ...". In PyTorch and CuPy a thread's current stream is the legacy default stream unless it was set. CuPy's `Stream()` is a blocking stream; PyTorch's streams are not.

Give such a call a non-blocking stream that is not being captured, `torch.cuda.Stream()` or `cupy.cuda.Stream(non_blocking=True)`, or make it after the capture.

Which streams are checked:

- **A read or batch without `stream=`:** the current stream of each library and GPU among its outs. A stream that only an out's `__cuda_array_interface__` names is checked before the batch waits for it.
- **`gpu=True`:** the stream on which CuPy makes the array, before it is made.
- **A write:** the current stream of the data's library, whatever stream it is given. If the data has to be copied first (not contiguous in the order asked for, or not in this machine's byte order), also the stream given, which waits for the copy.

The check is made as the call starts. If a capture begins on that stream during a read, and the file has to be read on the CPU and copied, that copy can still end the capture, and the read fails. Memory you allocate yourself beside a capture, such as a tensor for out, is a matter of its own library.

## Streams

A call's GPU work runs on the library's own streams. On your stream it queues only an event (a mark that other work can wait for), so your other work there goes on. A file that the GPU could not decompress is read on the CPU and copied on your stream, and the read waits for that copy without a limit.

- **`__cuda_array_interface__`** may name a stream: 1 (the legacy default stream), 2 (the thread's default stream) or a stream's handle. Without one the legacy default stream is used. Anything but None or a positive integer raises `cpptiff.GpuError`.
- **A batch without `stream=`** runs on its first out's stream, after the work queued on the other outs' streams. It waits for them on the GPU with events, not on the CPU. Outs of other libraries on different streams need CuPy or PyTorch for this.
- **A write whose data is copied first** makes the copy on the current stream of the data's library. The stream given waits for it on the GPU.

## Damaged files

- **zstd:** the structure of each frame is checked before nvCOMP is given it. Frames with a content checksum are read on the CPU, which checks it; nvCOMP does not. Without a checksum, damage inside the compressed data can give wrong values without an error, on the GPU possibly also where the CPU's decoder would stop.
- **deflate:** each strip's Adler-32 checksum is checked on the GPU, since nvCOMP checks none.
- **Damaged deflate data on GPUs where nvCOMP uses a hardware decoder for deflate:** a damaged file can make the CUDA context unusable, for PyTorch and CuPy too. Only a new process helps. This was seen on a B200 with driver 595.91 and nvCOMP 5.3, 6.0 and 6.1, where CUDA reported "unspecified launch failure", and not on an A100 with driver 580. For deflate files that may be damaged, set `CPPTIFF_NVCOMP=0` before the process's first GPU call: zstd and deflate strips are then decompressed on the CPU, which reports the damage.
- **Sizes and offsets** past the end of the file send the read to the CPU reader, which reports them. A stored size bigger than any encoder makes of a strip sends the strip to the CPU's decoder.

## Messages on stderr

Each of these is printed once in a process. `CPPTIFF_GPU_PROFILE` shows the same for each call.

- "cpp-tiff: nvCOMP is not available (why), so GPU reads and writes decode and encode zstd and deflate strips on the CPU, ...": `cpptiff.gpu_nvcomp_version()` gives the reason too.
- "cpp-tiff: a GPU write compressed its zstd strips on the CPU, since the GPU had too little memory for nvCOMP's compressor (...)"
- "cpp-tiff: a GPU read decoded its zstd strips on the CPU, since ..."
- "cpp-tiff: a GPU read was made again on the CPU, since nvCOMP could not decompress a strip (...)"

`CPPTIFF_GPU_STRICT=1` makes the calls of all four fail instead. Calls that go to the CPU for other reasons, such as damaged data or tiled writes, still do.

## Settings for tests only

`CPPTIFF_GPU_TEST_FAIL` makes chosen steps fail, `CPPTIFF_GPU_TEST_NO_CPU=1` makes calls fail that would go to the CPU, and `CPPTIFF_GPU_WRITE_HOST=1` compresses a GPU write's zstd strips on the CPU. Do not set them in a program. The other settings are in the README's [table](../README.md#gpu-settings).
