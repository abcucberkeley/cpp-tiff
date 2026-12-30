# GPU reads and writes in detail

This page gives the exact behavior of cpp-tiff's GPU reads and writes: GPU memory, time limits, waiting, error texts and measurements. The [README](../README.md) says what most users need. The C++ interface is described in [src/gpureadtiff.h](../src/gpureadtiff.h) and [src/gpuwritetiff.h](../src/gpuwritetiff.h).

## In short: does this take GPU memory from my program?

By default a call takes only GPU memory that is free on the device, and keeps it for the next call:

- **What it leaves alone:** memory that PyTorch or CuPy hold, in use or cached. The one exception gives it back: a read that finds too little free memory may use an idle piece of that cache until it returns (after a timeout, until a later cpp-tiff call finds that its GPU work has ended), where nothing else in your program can ask for it meanwhile ([details](#idle-memory-for-a-read-that-is-short)). `CPPTIFF_GPU_LEND=0` turns that off.
- **What it keeps:** its working buffers, for example 1.5 GiB after a read of a 256 MiB zstd stack ([more figures](#buffers-the-library-keeps)). Your program has that much less until `cpptiff.gpu_release_buffers()` frees them. With `gpu=True` a read frees them itself when CuPy has no memory for its array, and asks CuPy once more. Each process has buffers of its own.
- **What stays taken until the process ends:** the memory of its setup (about 4 MiB were enough) and of [nvCOMP's start](#nvcomps-start) (2 MiB for each codec; for reading zstd 38 to 70 MiB on the GPUs we measured, unless the program has already run a kernel that can print, such as a PyTorch sum), once for each process and GPU. The process's CUDA context comes on top, but it is not cpp-tiff's: PyTorch or CuPy make it with the array you pass, or that `gpu=True` returns.
- **When the GPU is nearly full:** a read works in smaller parts or on the CPU, with the same values, and then keeps no GPU buffers. A write works in smaller parts too; if even the smallest has no room, a zstd write compresses on the CPU, and any other raises `GpuError` ([details](#when-the-gpu-is-short-of-memory)).

**If your own code runs out of GPU memory after a read,** it may lack what the library keeps for the next one. Then do one of these:

- Call `cpptiff.gpu_release_buffers()` after each read. In our tests that added 73 to 97 ms to a read of a 256 MiB zstd stack and 12 to 13 ms to one of 32 MiB (A100 and TITAN V), most of it for making the buffers again. Beside another process that frees and allocates much GPU memory it can be seconds.
- Set `CPPTIFF_GPU_LEND=1`: calls then [borrow](#borrowing-from-pytorch-or-cupy) from PyTorch's or CuPy's allocator what they would keep. Beside threads that read while your code allocates, it can still run out.

`CPPTIFF_GPU_KEEP_MB` does not help: it limits only pinned host memory.

For a training that needs nearly the whole GPU: make one read for each compression you use, and one zstd write if you write zstd from the GPU, before the memory fills up, then call `cpptiff.gpu_release_buffers()`. Later calls take free memory again, while there is some, and keep it: set `CPPTIFF_GPU_PART_MAX_MB` (reads) or `CPPTIFF_GPU_WRITE_PART_MB` (writes) lower if that is too much. (With the first set, reads borrow only with `CPPTIFF_GPU_LEND=1`.)

## About this page

The sections below describe calls that borrow nothing, unless they say otherwise. Two sections are about borrowing: [with `CPPTIFF_GPU_LEND` not set](#idle-memory-for-a-read-that-is-short), and [with `1`](#borrowing-from-pytorch-or-cupy).

Some words used below:

- **Strip:** a piece of a slice that the file stores, and compresses, on its own. What is said of strips holds for tiles.
- **Part:** the strips a call sends to the GPU at once. A big read or write is done in several parts.
- **Pinned memory:** host memory that the GPU can copy from and to directly.
- **Stream:** a queue of GPU work. The work in one stream runs in order.
- **CUDA context:** what holds a process's memory and kernels on a GPU. PyTorch, CuPy and MATLAB all use one, the GPU's primary context.
- **Multiprocessors:** the GPU's processing units. A TITAN V has 80, an A100 108.

## Buffers the library keeps

The library keeps the GPU buffers and the pinned memory of a call for the next one. A read or write has buffers for two parts, so that one can be read or written while the GPU works on the other. Making and freeing GPU buffers can take 0.2 s and more while other programs use the machine's GPUs, so the first calls of a program vary most. On a machine whose other cards are busy, the driver can hold up the calls that make a buffer, in rare cases for some hundred milliseconds, once a process.

On Linux, a program that reads zstd files may get slightly larger buffers for its zstd parts: in its first read if that is big enough, or after a while. The read that makes such a buffer keeps the one it replaces until it ends. All such buffers of a process together take 16 or 64 MiB more on each GPU, or both amounts while an older buffer still uses the smaller one. Each worker process takes its own. They are made only if enough GPU memory is free: four times that amount plus three times the part's buffers. They also reserve up to 2 GiB of GPU addresses each, which take no memory. `cpptiff.gpu_release_buffers()` gives this memory back with the buffers; `CPPTIFF_GPU_KEEP_MB` does not cover it, as it limits only pinned host memory. `CPPTIFF_GPU_ROOM=0` turns it off. After a reset of the CUDA context, such buffers stay taken until the process ends if their read had timed out or was still running.

| GPU | Call | GPU memory kept |
|---|---|---|
| TITAN V, nvCOMP 6.0 | read of a 256 MiB zstd stack | 1.5 GiB |
| TITAN V, nvCOMP 6.0 | write of a 256 MiB zstd stack | 1.2 GiB |
| a 12 GB GPU | read of a 512 MiB zstd stack | 3.1 GiB |
| a 12 GB GPU | write of a 512 MiB zstd stack | 1.8 GiB |

Most of it is nvCOMP's own work memory. zstd files of level 16 and higher can need about twice as much of it. With an nvCOMP that cpp-tiff does not know, such as a newer version, a read counts half as much again, which can also raise it for ordinary files. Smaller parts need less.

A read that is short of GPU memory keeps no GPU buffers: it frees its own as it ends, and the library's idle ones (see [below](#when-the-gpu-is-short-of-memory)). It keeps its pinned memory.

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

A read of compressed strips keeps the bigger parts on a full GPU in two cases: where the buffers from an earlier read still hold them (not for most files of many small strips, see the next paragraph), and where they fit and take at most 8 MB more than two smaller parts at a time. The first part of a read is read and uploaded with no other work beside it, so a first part that is most of the file is slower. So a first read of deflate or LZW strips that would go in one part or two goes in two halves instead, if no buffers are held and two things are true. An eighth of the memory left beside its own buffers is less than its biggest part. And its buffers would hold the parts of a read with plenty of memory, so that the next reads can use them again; for LZW it is enough that the next reads would go in two halves again. Any other first read of such strips is cut by the free memory as it is. Halves ask for at most 8 MB more GPU memory, and each buffer is then made in whole pages of 2 MiB. Each half must decode 64 MiB and hold 4 strips for each multiprocessor. Two parts stay as they are if the second decodes 64 MiB or more. In a later read, three or more parts stay too, if the held buffers take them and each has 4 strips for each multiprocessor. With more memory free the parts stay as they are too. A later read also goes in two halves where the buffers held, of these files or others, take them, and the free memory would cut it or they do not take its bigger part. A read of zstd strips with 5 threads or more goes in two halves whatever its buffers would hold. Each half must decode 80 MiB, or 64 MiB on GPUs of compute capability 7.0 and 8.9. On 10.0 it does so only if it would go in two parts with plenty of memory, and the second has 16 MiB or more.

A later read whose parts the free memory cuts first goes by the buffers held, so that it makes and frees none. Parts with 4 strips for each multiprocessor, and parts of uncompressed strips, stay as cut where the buffers take them, since one part is then read and uploaded while the GPU works on the other. Where the buffers do not take them, each part is as big as the buffers it goes to, unless one of the two would get less than a quarter of a part. Zstd strips with 5 threads or more, and deflate strips on compute capability 10.0, gain nothing from this and keep the bigger parts. Files of fewer, bigger strips go in few parts: LZW in two, zstd and deflate in as few as the buffers take.

nvCOMP works on a part's strips side by side, so it needs many of them at once. `CPPTIFF_GPU_PART_MAX_MB` and `CPPTIFF_GPU_WRITE_PART_MB` set the size instead; `0` means 1 MB, not "no limit". A call short of GPU memory makes its parts smaller still (below).

A read that decompresses strips on the CPU also limits the pinned memory of a part, see "Pinned memory" below.

`CPPTIFF_GPU_PROFILE` prints a line for each call with the size limit of its parts, the free memory that limit came from, and how often the process has asked the driver for it. A read's line also says how often it planned its parts, and how much GPU memory and pinned memory the library's buffers take after it. Any value but `0` turns it on. The profile is written while the read runs. Leave it off when you time reads: where stderr goes into a file on a network disk, writing it can add milliseconds to a read.

Each read prints a second, short line when it ends, also when it failed or went to the CPU: `cpptiff GPU memory: short: yes (wants 1225 MiB, 361 counted, 400 MiB free), borrowed: no, batches: 4, thread 4242`. It says whether the read was short of GPU memory, whether its GPU work used [borrowed memory](#borrowing-from-pytorch-or-cupy) ("yes, again": it did, failed with it, and the read was made once more without it), how many parts it sent, and which thread made the call. "wants" goes by the memory that nvCOMP asks for. "counted" is there only for a read [planned by the count](#zstd-reads-planned-by-the-count). `short: no (not asked)` means that nothing was compared: the kept buffers were enough, the call lent the read memory (`CPPTIFF_GPU_LEND=1`), the CPU read the file, or the read failed before that. The numbers above are an example. Where the library [started nvCOMP for later reads](#when-your-program-can-have-less-memory-than-with-0) as the read ended, the line ends with `started nvCOMP for later reads in 7.2 ms`; where it could not, once a process, with `could not start nvCOMP for later reads: ` and the reason.

## When the driver is asked

The driver answers a query for free memory, and makes every allocation and free of GPU and pinned memory, one process at a time for the whole machine. Beside a process that allocates and frees tens of GB on any of the machine's GPUs, a call that does one of these can wait for seconds.

So a call asks for the free memory only when it has to allocate GPU memory, or when more free memory could help it:

- a process's first call on a GPU;
- a call whose kept GPU buffers are too small for its parts, as for a bigger file or more files at once;
- the first call after `gpu_release_buffers()` or after a reset of the GPU's context;
- a call that runs short of GPU memory;
- a call that works in more parts than it would with the whole GPU free, going by the free memory found earlier.

A call that allocated GPU memory asks again as it ends. One that only made pinned memory anew does not, since the driver takes at most about 2 MiB of the GPU for each GiB of that. Of several reads that overlap, only the last one to end asks. If a call starts before that, it asks instead. If the last read to end has itself allocated and freed no GPU memory, it does not ask: the next call that has to allocate some does. Calls that ask at the same moment share an answer.

A call that allocated nothing, but frees buffers that other calls left, adds their size to the free memory it knows and asks nothing.

Any other call uses the free memory found earlier. If other code has taken GPU memory since, this does no harm, as the call allocates no GPU memory. If other code has given memory back, the first call that this can help asks, and then works in bigger parts.

While most of the GPU is in use, by other code or by cpp-tiff's own kept buffers, calls that work in more parts for it ask every time, as all of 1.9.1's calls did, and so can wait. On a GPU of 12 GB this is common for writes of 256 MB and more.

Measured on a machine with four 12 GB GPUs and NVIDIA's driver 580, beside a process that freed 11 GB on another GPU and allocated it again: 64 MB reads and writes that asked on every call, as 1.9.1's did, waited once for 0.18 to 0.35 s. Calls that found their buffers big enough did not wait.

These calls still allocate each time, and so can wait:

- a read that decompresses on the CPU with `CPPTIFF_GPU_KEEP_MB` below about 171, or with a strip too big for that limit;
- a zstd write whose compressed strips outgrow the buffers kept for them.

To keep calls from waiting, make the first call on each GPU with the largest file or batch, leave `CPPTIFF_GPU_KEEP_MB` at its default, and do not call `gpu_release_buffers()` in a loop, unless your own code [runs out of GPU memory](#in-short-does-this-take-gpu-memory-from-my-program) without it.

## When the GPU is short of memory

A call whose next part has no room does the following, in this order:

1. It lets its GPU work so far end. A read then works on one part at a time instead of two.
2. It frees the library's kept buffers that no call is using, if no other GPU read or write is under way on that GPU.
3. It makes its parts smaller, down to 8 MB (or a quarter of the size limit, if that is less) or one strip.
4. If the smallest part still has no room, a read goes to the CPU (see below), and a zstd write compresses there, without waiting for other calls. With `CPPTIFF_GPU_STRICT=1` neither does.
5. Any other write, and with `CPPTIFF_GPU_STRICT=1` every read and write, waits for the other GPU reads and writes on that GPU to end, and tries once more. All such waits of a call share one time limit, `CPPTIFF_GPU_TIMEOUT` or its default; with `0` they have none.
6. It fails with "Not enough GPU memory".

The values and the files are the same, more slowly. The line of `CPPTIFF_GPU_PROFILE` then has "| short of GPU memory: ...".

A read usually finds out before its first part that its parts do not fit. If the GPU decompresses its strips, it then makes them just small enough for two to fit, so that one is read and copied while the GPU works on the other. These parts go through the one pinned buffer that a read with one part at a time uses.

- **Zstd:** each of the two parts must hold at least 100 strips, and every 128 KiB of a big strip counts as one. The GPU takes about as long for fewer, so otherwise the read sends one part at a time, as big as fits.
- **LZW:** always two at a time where two parts of 8 MB or one strip fit. If all the strips are LZW, a part holds at most 64 MB, since bigger parts are no faster.
- **One part at a time** is also what a read does with `CPPTIFF_GPU_STRICT=1`, for deflate, and where it starts nvCOMP. So does one whose buffers the driver refuses although it reports enough memory free.
- **A read that just fits** goes as with plenty of memory. Where its parts have room, but not with the quarter that the library adds to each buffer, the buffers are made without it, and kept.
- **Borrowing** ([below](#idle-memory-for-a-read-that-is-short)): a read of LZW strips never borrows. A read of zstd strips doesn't if two parts of 410 strips or more fit this way, counted the same way: bigger parts would gain too little.

While a call waits in step 5, other GPU reads and writes that start on that GPU wait before they begin. They go on when that call has its memory or has failed, or when their own limit has passed: `CPPTIFF_GPU_TIMEOUT`, by default 30 s for a read, and 30 s plus 1 s per 50 MB for a write. This limit also holds with `CPPTIFF_GPU_TIMEOUT=0`. A call never fails because of this wait. Calls on other GPUs neither wait nor are waited for.

A process's first GPU read on a GPU needs about 4 MiB of free memory there for its setup, with `CPPTIFF_GPU_LEND=0` as well. Below that it fails with "for its setup" in [the error](#the-error), also where the CPU could do the work, and so do later reads until there is room. So in a program that fills the GPU, make one small read before that. (Measured on three GPUs with the CUDA context and the output already there: 2 MiB that can be allocated were enough, and a full GPU still reports 1 to 2 MiB as free. A first write needs its setup too, which we did not measure.)

A read that is short of GPU memory takes some of it for good in two cases: where decompressing on the GPU is clearly faster, and where the library [starts nvCOMP for later reads](#when-your-program-can-have-less-memory-than-with-0). Both take the 38 to 70 MiB of [nvCOMP's start](#nvcomps-start), once for each process and GPU.

### zstd reads planned by the count

nvCOMP asks for about 3 bytes of working memory for each decompressed byte of zstd, whatever the strips hold. Most strips need much less. For the nvCOMP builds that the library knows, it counts the need of each strip from the strip itself.

Whether a read that is short of GPU memory goes to the GPU or to the CPU is settled by nvCOMP's figure ([below](#reads-without-room)); the count does not change it. A read that goes to the GPU, and whose GPU strips are all zstd, then looks at up to 16 of its strips. From them it estimates what its parts need:

- **If the whole read then fits,** it goes in parts of the usual size, two at a time. Its buffers are made without the extra quarter, and none are kept.
- **Otherwise** its parts are cut to the free memory by the estimate, so they are bigger than nvCOMP's figure would allow.

**Short last strips:** the file does not say whether a slice's short last strip is stored with all the rows of the others, so each gets the room of a whole one, and nvCOMP asks for work memory for all of that room. If that is 256 MiB more for a part than the image's rows would take, the read is planned by the count from the start, with plenty of memory too, and whether it is short goes by the count. Its buffers are then made with the extra quarter and kept, as usual.

If the strips' room is at least 1.25 times the bytes of the image (slices of two strips, the second with few rows), zstd and deflate parts are cut by the image's rows, as long as they fit the free memory with all of the room. A part's decompressed strips can then take up to twice the size limit. If they do not fit, the parts are cut by the room.

If the read is short of GPU memory and these short strips hold at most 1/512 of the image for each CPU that the read may use (one row of 1,025, for example), the host decodes them, and the read is planned as one of a file without them. The profile line then counts them as decoded on the host. Beside the other zstd strips of such a part, the GPU decodes 256 small frames of the library's own, since nvCOMP takes 1 to 5 ms less a call with them where a part has few strips. They take about 0.1 MB of GPU memory. This never happens with `CPPTIFF_GPU_STRICT=1`, with `CPPTIFF_GPU_PART_MAX_MB`, or in memory that the caller passes.

The estimate only sets the size of the parts. nvCOMP always gets at least what the strips of a call were counted to need. If a part needs more than was planned for it, its strips go to nvCOMP in several calls, one after the other in the same memory.

The read is planned by nvCOMP's figure, as before, if the file is not in the page cache, nvCOMP has not started yet (except for a file with short last strips, see above), its build is not known, `CPPTIFF_GPU_PART_MAX_MB` is set, or the strips are stored almost uncompressed. A read in borrowed memory is planned so too.

### Reads without room

Such a read needs no GPU memory beside its output. The CPU reads or decompresses the strips into pinned host memory, and they go into the output from there: any data type, layout and output, with the same values. The read frees its own GPU buffers and the library's idle ones, and keeps none.

Which reads go this way depends on how their strips get into the output:

- **Copied:** strips of whole rows, in this machine's byte order once they are decompressed, into a row-major output. The copies leave the GPU's processors to your program's own work.
- **Placed by kernels:** MATLAB's layout (`order='F'`), tiles narrower than the image, planar color, and big-endian uncompressed data. Kernels that read over the bus slow your program's own GPU work, so these reads work in small parts in GPU memory. They go this way only if even the smallest part has no room. Zstd and deflate strips of one sample a pixel in MATLAB's layout are the exception: they go as copied ones do, since the CPU's decompression leaves the GPU to your program for long enough.

A read whose strips are copied and are uncompressed goes this way whenever it is short of GPU memory, as the GPU has nothing to do there. So does one whose strips the CPU decompresses anyway.

A read of deflate strips that are copied, or of one sample a pixel in MATLAB's layout, goes this way whenever it is short of GPU memory: the CPU is quicker than the GPU with small parts, also with one thread. A read of such zstd strips goes this way at once if its parts, cut to the free memory, would hold so few strips for each CPU that the CPUs are quicker. Every 128 KiB of a big zstd strip counts as one. Where nvCOMP has not started, the memory for its start is not counted as free. A read whose parts hold enough starts it, if there is room for that and a part of 8 MB. After any other zstd read the library may [start it for later reads](#when-your-program-can-have-less-memory-than-with-0), only with `CPPTIFF_GPU_LEND` not set.

The process says so once for each GPU on stderr: "cpp-tiff: GPU 0 has no room for a read's buffers, so such reads are done on the CPU and copied into the output: slower, with the same values. (Said once.)". With `CPPTIFF_GPU_STRICT=1` such a read stays on the GPU in small parts, and fails if even the smallest has no room.

### zstd writes

nvCOMP's compressor needs its own GPU memory however small the part is, about 380 MiB on a 12 GB GPU. A zstd write that cannot have it compresses its strips on the CPU, with the same values. The process says so once on stderr: "cpp-tiff: a GPU write compressed its zstd strips on the CPU, ...".

On that GPU a 512 MiB stack was written so in 0.58 s with next to no GPU memory free. With room, nvCOMP took 1.16 s.

With `CPPTIFF_GPU_STRICT=1` such a write fails instead. A write whose compressed strips find no GPU memory copies them back one by one instead of failing.

### The error

A call that fails for want of GPU memory raises `cpptiff.GpuError`. No GPU work is left running (`work_may_still_run` is False), and none of its GPU buffers are kept; they are freed later if other calls are under way. A write that fails so has not touched the file. The message says what was needed and what was free:

- "GPU: Not enough GPU memory for this read (57 MiB more needed, 17 MiB free, for its smallest part): ..." (a read only with `CPPTIFF_GPU_STRICT=1`)
- "... (57 MiB needed; the driver reported 60 MiB free but could not allocate it, ..." if the free memory could not be had, for example because other code took it.
- "... (17 MiB free, for its setup): ..." if there was no room for the library's kernels, streams or events. "Not enough pinned host memory for this read (cuMemHostAlloc, for its setup)" is the same for pinned memory.

A write's message has the file's name before "Not enough GPU memory for this write".

The message goes on with what gives memory back: `torch.cuda.empty_cache()`, `cupy.get_default_memory_pool().free_all_blocks()`, or in MATLAB clearing gpuArrays. While the work of a timed-out call may still run it leaves out the frees that would wait for that work.

The message ends with a hint if the call lacked memory for its own buffers (the first two messages above, but not for nvCOMP's start), the program has loaded PyTorch or CuPy, `CPPTIFF_GPU_LEND` is not `1`, and no timed-out work may still run: "; if PyTorch or CuPy holds memory idle on this GPU, CPPTIFF_GPU_LEND=1, set before the process's first GPU read or write, lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves some free: see README.md".

### The kernels' memory

The driver keeps some GPU memory for kernels to run in: 250 MiB on a TITAN V, 338 MiB on an A100. When a kernel needs more of it and there is no room, the driver lets go of all of it. This can also be a kernel of your own code.

cpp-tiff takes that memory back before it allocates. If other code has taken it meanwhile, a call tries for 0.1 s more and then fails with "cuLaunchKernel: out of memory; the GPU memory the driver keeps for running kernels was given up when the GPU ran out, and other code has taken it: ...". So does a call whose kernels lose that memory a second time. A write that fails so may have begun; its file then holds the slices finished before.

## nvCOMP's start

nvCOMP sets itself up at its first use on each GPU, separately for zstd decompression, deflate decompression and zstd compression. This start takes GPU memory that is never given back: 2 MiB, and for zstd decompression up to 0.5 MiB more for each multiprocessor. The driver keeps that second amount for kernels that can print or check, and once for each process and GPU. So a program that has run such a kernel, for example a sum or a conversion to float in PyTorch, has it already, and the start takes 2 MiB.

If a start finds no memory, nvCOMP stays unusable for that codec in the process (its status 1000), even after memory is freed. This was measured with nvCOMP 6.0 and 6.1 on a TITAN V and 5.3 and 6.1 on an A100.

So cpp-tiff starts nvCOMP only when enough GPU memory is free beside the call's own buffers:

| | Rule | TITAN V | RTX 6000 Ada | A100 | B200 |
|---|---|---|---|---|---|
| zstd decompression takes | 2 MiB and up to 0.5 MiB per multiprocessor | 38 MiB | 46 MiB | 50 MiB | 70 MiB |
| cpp-tiff wants free for it | 16 MiB and 0.5 MiB per multiprocessor | 56 MiB | 87 MiB | 70 MiB | 90 MiB |
| wanted for deflate or zstd compression | 16 MiB | 16 MiB | 16 MiB | 16 MiB | 16 MiB |

**A read that gains clearly from the GPU** needs less: 4 MiB in place of 16, and 0.5 MiB per multiprocessor only where no kernel that can print has run in the program yet. Such a read

- goes in one part;
- has at least 60 zstd or 24 deflate strips for each CPU thread it uses, where every 128 KiB of a big strip counts as one, up to 4 for each strip (without that limit on GPUs of compute capability 8.9);
- is lent no memory.

Before such a start the library makes sure that the memory is there: it takes a piece of that size from the driver and gives it back. If the driver refuses it, the read goes to the CPU as below, and later reads try again; after three refusals in a process only with the amounts in the table free. After such a start later reads go as if nvCOMP had not started, until as much memory is free as the table asks for beside the read's own buffers.

With `CUDA_MODULE_LOADING=EAGER` the first codec to start, whichever it is, takes the zstd row and 24 MiB more, and every read needs the amounts in the table.

A call that finds less makes room as described above, but does not wait for other calls (with `CPPTIFF_GPU_STRICT=1` it does). If the start is still short, that codec's work is done on the CPU: a read decompresses its strips there, a write compresses them there. For a second the other calls on that GPU do the same without asking the driver; then the start is tried again.

The process says so once on stderr: "cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP's start on this GPU (...)". With `CPPTIFF_GPU_STRICT=1` such calls fail instead.

Memory that PyTorch or CuPy cache does not count as free. In a process whose cache fills the GPU before its first zstd read, such reads run on the CPU until that memory is given back. So make the first GPU read or write of each codec before the program fills the GPU, or give the cache back once before it.

Some special cases:

- **A PyTorch program that has run no kernel yet, or only certain ones** such as inference or simple arithmetic, and has little more GPU memory free than the first start needs can have its zstd reads done on the CPU, where 1.9.1 used the GPU, until it runs another kernel such as a sum or a conversion to float. For a stack of 16 MiB in strips of 32 KiB, read with 5 CPU threads, that is with about 102 to 126 MiB free on a TITAN V, 102 to 158 on an RTX 6000 Ada, 101 to 140 on an A100 of 80 GB and 106 to 162 on a B200. One such kernel is enough, for example `torch.ones(1, device="cuda").sum()`.
- **In a CuPy program** none of the computing we tried changes this: such reads stay on the CPU until more GPU memory is free, for that stack about 128 MiB on a TITAN V, 160 on an RTX 6000 Ada, 141 on an A100 of 80 GB and 164 on a B200. 1.9.1 ran out of memory there with less than about 140, 148, 151 and 176 MiB free and used the GPU with more, so on the RTX 6000 Ada from about 12 MiB less than now.
- **Other calls under way:** a read near these limits can then go to the CPU although one with a little less memory free went to the GPU.
- **Waiting.** A first use waits, inside nvCOMP, for the GPU work already under way in its context. `CPPTIFF_GPU_TIMEOUT` does not count this: it took 5.7 s behind a kernel of 6 s on an A100. The driver holds up all GPU memory allocations in that context meanwhile, your own too.
- **Other calls** of the library take no GPU memory on that GPU while a start is made. They wait up to `CPPTIFF_GPU_TIMEOUT`, by default 30 s, and then go on.
- **A start that fails all the same** leaves that codec to the CPU on that GPU for the rest of the process. This can happen even where memory was plentiful when the call looked, if the program or another process fills the GPU while the start waits for running GPU work. Only a new process, begun with GPU memory free, uses nvCOMP for that codec again. With `CPPTIFF_GPU_STRICT=1` the calls fail, the first with "GPU: nvCOMP's zstd decompressor could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and nvCOMP does not let it start there again in this process: ...".
- **nvCOMP 5** starts its compressor after a write has begun. If that fails, the zstd writes compressing for the first time on that GPU at that moment fail once. Such a file holds the slices finished before the error, each right. Write it again.
- **A context your own code made** with cuCtxCreate: nvCOMP's start there also makes the GPU's primary context if there is none, 308 MiB more on a TITAN V and 422 MiB on an A100. cpp-tiff does not count this. With less free, zstd or deflate reads there use the CPU until the process ends.

## Time limits

`CPPTIFF_GPU_TIMEOUT` is the number of seconds a call waits for each part's GPU work, so a call with two parts under way can take up to twice that before it fails. By default it is 30, plus 1 for each 50 MB of a read's output or a write's data. With `0` there is no limit. The limit exists because nvCOMP can hang on damaged data. On Linux, a process's first larger buffer for zstd strips is checked once, and that check has the limit too (30 without the setting): on a GPU that hangs just then, that call can take up to twice its limit before it fails.

Each wait has the limit for itself, and it starts when the work queued before the call on its stream is done. The work of the CPU between the waits is not timed. Programs on the machine's other GPUs can hold up the driver's calls, in rare cases for seconds at a time. A call that waits for others then reaches its limit sooner. After an error the call waits for its GPU work once more, up to the limit. So a read that fails normally returns only once its GPU work has ended.

The limit does not count:

- the work you queued on the stream before the call;
- CUDA's setup at a process's first GPU call on a GPU: loading the kernels and the first allocations;
- a tiled write's copy of the data to host memory;
- allocating pinned host memory for a call's buffers, which can take longer while other programs use the machine;
- the waits and the copy of a write whose data is copied first beside [a CUDA context of your own](#streams);
- the copy of a file that the GPU could not decompress and that was read on the CPU instead;
- freeing buffers, as a call makes room or ends. The call waits for its own GPU work first, and that wait has the limit. But the driver then holds a free until all other GPU work in the CUDA context is done, your own on any stream too: a call that gives memory back waits for a kernel of yours however long it runs, and never returns behind one that never ends. `cpptiff.gpu_release_buffers()` waits in the same way, and so does the first GPU call of a forked child, for its default stream. A read short of GPU memory gives back at its end the GPU buffers it made. Frees are left for later while another call is under way on that GPU. Calls that start there meanwhile wait for them. With `CPPTIFF_GPU_LEND` not set, a read short of GPU memory can free pinned buffers it outgrew before its GPU work. Behind a kernel of yours that never ends and keeps the GPU busy, it then waits for good. With `0` it fails with the timeout error, except where the driver refused it a GPU buffer: then it frees the GPU buffers it had before its GPU work, and waits too.

A setup that failed is not tried again for 3 s. Calls in that time get its error, with a note that it is an earlier attempt's. A setup that failed for want of GPU memory is tried again at the next call. One that cannot succeed, because the driver cannot load the kernels, is not tried again.

## After a timeout

A call that gives up while its GPU work may still be running raises `cpptiff.GpuError` with `work_may_still_run` True. The message says "its work may still write into out" for a read, or "its work may still read the data" for a write. It comes after one of these:

- "the GPU did not finish this read within CPPTIFF_GPU_TIMEOUT (n s)"
- "could not confirm that the GPU finished this read (error)", if waiting ended in a CUDA error
- "this read ended with a CUDA error (error) after which nothing in this process can use the GPU any more", if the error ended the CUDA context (an illegal memory access, a failed launch). What PyTorch, CuPy and MATLAB hold in GPU memory is lost too. Start a new process: nothing below helps then. Later calls fail with the driver's error and "(after this error nothing in this process can use the GPU any more: start a new process)"

Keep out, or the data, alive and do not reuse it. In C++ and MATLAB, look for "its work may still" in the message.

A write that fails so leaves a file with the slices finished before the error, each right. If any slice was finished, the file opens normally, so do not take it for complete: write it again.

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

## Idle memory for a read that is short

This section is about `CPPTIFF_GPU_LEND` not set. With nothing set, the library borrows only where it expects that to be faster. The [README](../README.md#borrow-gpu-memory-from-pytorch-or-cupy) says which reads may borrow.

- **When:** the parts the read would use do not fit in the free memory. The library finds this out before it makes or queues anything. A read with room goes on at once.
- **How much:** a read short of GPU memory names up to 16 sizes of block, those with the fewest parts first. The lender takes the first that idle memory holds. The largest block holds the whole read as one part. In smaller ones the read goes in two parts one after the other, or in three or more, of which two overlap: one is read and set up while the GPU works on the one before it. A size is asked for only where the library's forecast says that the read gets faster with it than it is with `0`, on the GPU in small parts or on the CPU, by more than asking costs. Where the CPU would decode the read, a kind of read that has not borrowed yet does so only if the forecast says about 20 % faster (on an A100 about 10 %, once two reads of the same data took about the same time). With less, or right at that limit, it may never borrow, although borrowing would be somewhat faster; `CPPTIFF_GPU_LEND=1` borrows there. The forecast goes by the file's strips, the GPU, your CPUs and how long the process's earlier reads took.
- **How it learns:** the first reads of a process are also how it learns: one of them, usually the second, can take longer than with `CPPTIFF_GPU_LEND=0`; over ten reads of the same kind this evens out. The same GPU in another computer can be a few milliseconds faster or slower, mostly because the file is read at another speed; the library corrects its forecast from the first read that goes each way. A program whose CPUs were busy at its first reads and are free later can keep borrowing for up to 32 reads where the CPU would be faster by then.
- **From whom:** PyTorch's caching allocator for a tensor, CuPy's `MemoryPool` for a CuPy array, if its blocks are GPU memory (not managed memory). Older versions than PyTorch 2.3 and CuPy 13.0 are never asked. No cache is emptied, and the piece is whole again after the call. The device is not asked for memory, except where the program has switched PyTorch's cache off: then each question asks it once, and what it gives goes back at once. During the read `torch.cuda.memory_allocated()` counts the borrowed block, which can raise `torch.cuda.max_memory_allocated()`.
- **Not while the program's own code could run:** see the README. Finalizers are held off meanwhile: Python's garbage collection is off while the memory is out, if it was on.
- **Beside other Python threads** a read asks twice: first whether a piece is there, then, once a part's bytes have been read from storage, for the piece itself. So the other threads stand still only while the GPU works, not while the file is read. CuPy says only how much it holds idle in all, so a read there can ask for a size that no single piece holds: it goes on as with `0`, and for ten minutes the reads after it ask for smaller ones. What they are known to wait in is learnt as the program runs: beside a thread that waits in a function of the program's own the first read borrows nothing. With `CPPTIFF_GPU_PROFILE=1` a line says why a read borrowed nothing, as "another thread runs, or waits in a way that is not known". Outputs of classes of your own, made from a tensor or known by their `__cuda_array_interface__`, are not lent for beside other threads.
  - While a thread that `threading` did not start (Qt's, `_thread`'s, a C library's) is inside a Python function, nothing is borrowed.
  - On Python 3.11 and 3.12 a thread that was ended from outside inside a function (`QThread.terminate()`) switches borrowing beside others off for the rest of the process. From 3.14 on, any program that ends threads so can crash at any lock afterwards, with a read or without: that is Python's own, not cpp-tiff's.
  - From Python 3.11 on a thread that waits straight in a generator's body (`time.sleep` there) counts as working.
  - In containers whose filter does not let a process read its own memory by `process_vm_readv` (Docker before 23.0 and containerd before 1.7, by default), a program with other Python threads borrows only with `CPPTIFF_GPU_LEND=1`; the profile line says so.
  - A program's first loan beside other Python threads comes by about its fifth read: what the others use is learnt once for each power of two of the milliseconds that a read takes.
  - Beside a thread that uses much CPU time, some runs of a program borrow in most reads and others hardly at all.
  - If reads now and then stand still, for example while other programs start on the machine's other GPUs, the library borrows less often than it could.
  - Where borrowing holds up a thread that your loop then waits for, the library finds that out within some 10 reads and stops. After such a stretch it can take some hundred reads, in rare cases more than a thousand, until the library borrows again. The same can happen once a thread that was busy computing has stopped: a trial made while it was busy can count as one that did not help, and the next one then waits twenty times as long as it took. In 9 of 24 runs of a test of cpp-zarr, which borrows in the same way, reads borrowed again only 0.7 to 1.3 s after that thread had stopped.
- **Not in the finalizers that run as Python ends:** a read in an `atexit` function borrows as any other, if that function was registered after `cpptiff` was imported, but one in a `__del__` that Python's last garbage collection calls doesn't. As Python ends, the library waits for its own threads that are just asking for Python's lock to borrow memory: as a rule not noticeably, at most 5 seconds (10 with cpp-zarr in the same process). A read that asks later goes on without borrowed memory. Where `cpptiff` is first imported in an `atexit` function, reads borrow nothing. If such a function starts a thread that imports it, set `CPPTIFF_GPU_LEND=0` before that.
- **Nor in these cases:**
  - a CUDA graph is being captured;
  - PyTorch records its memory history, or has `max_split_size_mb` or `roundup_power2_divisions` in its settings, or a graph of `torch.compile` makes the read;
  - in PyTorch 2.5 to 2.7: while any thread of the program is inside `torch.cuda.use_mem_pool`; in a program that has PyTorch's class `MemPoolContext` under a name of its own, or a class made from it; and in a free-threaded Python;
  - CuPy's pool has a limit, or is a class of the program's own made from `MemoryPool`;
  - `CPPTIFF_GPU_PART_MAX_MB` is set, or the read needs less than 16 MiB;
  - work of a timed-out call may still run. After a call that timed out, reads in this process borrow nothing more on that GPU, and nothing on its other GPUs until the work has ended and one more call has run on that GPU.
- **nvCOMP's start** takes GPU memory for good, so a read that borrows never makes it. Until nvCOMP has started for zstd or deflate, short reads of such files go as with `0`: on the CPU, or, where the GPU is clearly faster, whole or in small parts that start nvCOMP. The next zstd reads can then borrow; after a start with less free than [the table](#nvcomps-start) asks for, only once that much is free. So make one zstd read before your program fills the GPU. Otherwise it may borrow nothing, or only after some time in short zstd reads, when the library may [start nvCOMP for later reads](#when-your-program-can-have-less-memory-than-with-0).
- **What stays free for your program** is the same as with `0` after every call, but for the cases [below](#when-your-program-can-have-less-memory-than-with-0): a short read keeps none of the library's GPU buffers, whether it borrowed or not.
- **What never borrows:** a read whose strips the GPU neither decompresses nor rearranges, such as uncompressed ones read into a row-major output. It needs no GPU memory ([above](#reads-without-room)). Nor does a read of LZW or deflate strips alone: more memory did not make the GPU decompress them faster in our tests. Memory is borrowed only for arrays in the GPU's primary CUDA context, and not while a context of the program's own is current on that GPU. With CuPy, memory is borrowed by default only on its legacy default stream; with `CPPTIFF_GPU_LEND=1` on the others too, so delete no CuPy stream whose work still runs. As with any request to the pool, free no array that work on another stream or in another context still uses (PyTorch: `record_stream`): the pool counts its memory as free at once, and a read may borrow it.
- **If an allocator does not hand out an idle piece as expected,** the block is given back and reads on that GPU stop borrowing, with one line on stderr. If it fails in a way cpp-tiff does not know, as after an update of PyTorch or CuPy, borrowing from it ends the same way, with one Python warning.
- **Pinned memory:** a read that borrows uses the same pinned buffers as with `0`, made at the same moment. Its strips pass through them in pieces where they are smaller than its parts.
- **Cost:** only a short read that memory could make faster asks: once, or once for each part where it borrows for its parts one by one.
  - After a question in vain, reads of about its size do not ask that allocator again for 50 times what the question cost, a minute at most. After each further one the pause doubles, up to 5 s. Then one read asks, and until it has its answer the others go on without borrowing. A loan to a read of that size or a larger one ends the pause.
  - In a program whose other threads never rest, a short read's question for idle memory is in vain every time. The library waits before it asks again only after the second such answer in a row, not the first, which costs such a program one question more, once: 1 ms if a question takes 1 ms, 3 ms if it takes 3. This pause does not double.
  - Where the last question took longer than a read can win, as with an allocator that holds very many idle pieces, reads of any size ask only once in 50 times what it took, a minute at most.
  - All that borrowing costs in vain goes into one account: refused questions, loans that took longer, runs that failed. The library borrows only while the account stays within 20 ms or 2 % of the time spent reading. After dear refusals the next loan can therefore come later than the pause ends; one question counts for at most 1 s, which takes 50 s of reading to make up for.
  - With room, a read makes one system call (getpid) more than with `0`. In the 32 reads after a short one, its threads also ask the system how often they waited (getrusage).
- **Forks with `tracemalloc` on, before Python 3.12:** a fork made just as a thread of the library's asks for Python's lock for the first time can take about 0.3 s longer (0.5 s with cpp-zarr borrowing in the same process).
- **Kinds of data not borrowed for before:** where the program's threads refuse about every second question, and each costs about 12 ms (more busy threads than cores), a kind of data that has not been borrowed for before can wait very long for its first loan, or never get one. It is then read as with `CPPTIFF_GPU_LEND=0`; a read that would fail without borrowing asks in any case.

A read that borrows nothing goes on with the library's own buffers in smaller parts, as with `0`.

### When your program can have less memory than with 0

With the variable not set, borrowing takes no memory that your program would have had with `CPPTIFF_GPU_LEND=0`, except in these cases:

- **Code that cannot be seen.** The [README](../README.md#borrow-gpu-memory-from-pytorch-or-cupy) lists it under "What cannot be seen", such as a C library's threads. If such code allocates through PyTorch or CuPy during a read that borrows, it does not find the borrowed memory. Set `0` there.
- **After a read that failed with its GPU work still running,** such as [after a timeout](#after-a-timeout). What it borrowed, or the library's buffers for the part it waited for, stay taken until a later cpp-tiff call finds that work ended. The calls after it find other amounts of memory free than with `0`, so they may keep more of their buffers, until the next read that is short. Reads on that GPU no longer borrow in that process.
- **nvCOMP started for later reads.** Reads borrow only once nvCOMP's zstd decompressor has started. A program whose reads are all short and go to the CPU would never start it, so the library may start it as such a read ends. It does so only if all of this holds:
  - The program has spent enough time in such reads that the cost is at most 2 % of it. That is after 1.5 s at the earliest; until shortly before that, such a read only notes its time.
  - PyTorch or CuPy hold enough idle for a read's memory and for the start together.
  - The GPU has nothing to do, as the library looks at the end of two such reads. The time of these looks is part of the 2 %, so on a computer whose CPUs are overloaded, where a look takes longer, nvCOMP starts later, or in rare cases not at all.

  In loops of 200 short reads on an A100 (80 GB, SXM4) and a TITAN V, such a program took 24 to 91 % of its time without this start in 23 of 26 cases where a block is faster, about 100 % in the other three, and 100 to 102 % where no block is faster.

  The first start of nvCOMP keeps about 40 to 70 MiB of GPU memory, on the GPUs measured, for the life of the process, and up to 2 MiB more until a read runs that would have started nvCOMP with `0` too. A program that later needs nearly all of the GPU's memory can then be refused a request that it would get with `CPPTIFF_GPU_LEND=0`, where most reads short of GPU memory go to the CPU, and nvCOMP starts only if small parts on the GPU are faster. If the start fails, nothing of it stays taken, but zstd is left to the CPU for the rest of the process, as after [any start that fails](#nvcomps-start), and such reads then keep GPU buffers of their own for the next ones. It never happens with `0`, `1`, `CPPTIFF_GPU_STRICT=1` or `CUDA_MODULE_LOADING=EAGER`.
- **Calls that overlap.** Borrowing never happens while another call runs; what the library holds after calls that overlap depends on their order, with or without borrowing.

## Borrowing from PyTorch or CuPy

This section is about `CPPTIFF_GPU_LEND=1`. The [README](../README.md#borrow-gpu-memory-from-pytorch-or-cupy) says when to set it, and when not to. Only the exact value `1` turns it on, read at the process's first GPU read or write.

### Who borrows, and from whom

- A read into a PyTorch tensor, or a write from one, borrows from PyTorch's caching allocator. With CuPy arrays, gpu=True's too, it is CuPy's memory pool.
- Other GPU memory, known only by its `__cuda_array_interface__`, borrows from the allocator that last lent on that GPU, else from PyTorch's or CuPy's if the process already uses one there. Nothing is imported for this.
- Only PyTorch's own caching allocator and CuPy's `MemoryPool` lend. With another one, such as RMM for CuPy or PyTorch's cudaMallocAsync, that library lends nothing.
- Calls that need less than 64 MiB borrow nothing and use the library's kept buffers.
- C++ calls borrow only what the caller lends them (`GpuTiffScratch` in gpureadtiff.h). The MATLAB functions never borrow. In a process whose Python calls borrow, they cannot use what those leave in PyTorch's or CuPy's cache, and can run short of GPU memory sooner.
- A call made from inside an allocator's own work, such as an out-of-memory observer, a memory hook or a finalizer, borrows nothing.
- Memory is borrowed only for arrays in the GPU's primary CUDA context, and not while a context of the program's own is current on that GPU. As with any request to the pool, free no array that work on another stream or in another context still uses (PyTorch: `record_stream`): the pool counts its memory as free at once, and a read may borrow it.

The memory is borrowed as the call starts and given back as it ends. It then stays in the allocator's cache, where your own allocations reuse it. The memory statistics of PyTorch and CuPy count it: as allocated during a call, as reserved between calls. Pinned memory is always the library's own.

### How much

A call borrows what the last calls of its kind needed. A kind is a read or a write, for a write also its compression, order and tiling, and a size, where sizes are grouped by powers of two. So a call can borrow up to twice what it needs. The size stays the same while the need is no more than a quarter below it.

The first call of a kind borrows nothing. It makes and frees its own buffers, once more slowly. So does a part that needs more than was borrowed. If a write borrowed nothing and needed at most an eighth more than its kind's size, that size stays.

CuPy's pool cannot say whether it holds a block whole. A call that runs for the first time asks it for a block that an earlier call gave back, or for what is free on the GPU itself. A read also asks for memory that only your own CuPy arrays left in the pool, but a zstd read only once [nvCOMP has started](#nvcomps-start-1). Such a request ends before the pool would ask the GPU. So where the block is not there, a pool without a limit neither refuses it nor gives its cache back. A read does not ask a pool with a limit (`set_limit`) for what your arrays left, which would empty its cache where it holds no piece that is large enough. A write uses such memory only once it has failed for want of memory and runs once more.

### Waiting in line

Reads that cannot have what they need wait in line, one line for each GPU, in the order they came. While one waits, calls that start take nothing and wait behind it. The first in line asks again as others give memory back: its own allocator, then the other one if it has lent on that GPU.

A read that cannot have the memory even with no other borrowing call under way takes half of it, a quarter, and so on down to 16 MiB, or nothing. It then works in smaller parts and keeps its place at the head of the line to its end. If nvCOMP has not started yet and the read's buffers do not fit beside its start, it takes no smaller block.

Writes do not wait at first. If a write cannot have its memory at once, with 16 MiB left free on the GPU, it uses what the GPU has. A zstd write then compresses on the CPU if there is no room for nvCOMP with 8 MiB to spare. While the GPU is full of such writes, one or two at a time may be compressed on the CPU although they have borrowed. With `CPPTIFF_GPU_STRICT=1` neither happens: the write needs no spare, and fails where its buffers do not fit.

A wait in line is limited to `CPPTIFF_GPU_TIMEOUT` if that is above 0, else to 30 s for a read, and 30 s plus 1 s per 50 MB for a write. Then the call goes on without its turn. cpp-zarr's calls in the same process have a line of their own, so a call of one library can be refused memory that the other holds.

### A second run

A call that borrows, or a small one that uses the kept buffers, and fails with "Not enough GPU memory" runs once more by itself. It waits at the head of the line until no other borrowing call is under way, and asks its allocators for all it needed. An allocator that refuses gives its cache back to the GPU, where the library's own buffers can use it. If the call fails again, the error ends with what the allocators refused and lent. A read is first made a last time as with `0`, in smaller parts or on the CPU, and mostly works then.

### Refusals

An allocator empties its cache before it refuses a request. For PyTorch a refusal also counts as an out-of-memory event: it adds to `torch.cuda.memory_stats()['num_ooms']` and runs the out-of-memory observers registered with PyTorch.

For a second after a refusal the allocator is not asked for as much again, unless it has more room by then. Under an artificial limit (`torch.cuda.set_per_process_memory_fraction`) calls can therefore be slower: leave borrowing off there.

A read that is lent nothing goes as with `0`, and the library's buffers stay for the next one, also as with `0`. The next read on that GPU that borrows frees them as it ends, or a later one if other GPU calls are under way then.

After such a read, those of its size go as with `0` at once for a while, without asking or waiting in line. This pause is the longest of three times: 50 times what the read lost of its own work (a minute at most), 50 times all it lost, waits included (5 s at most), and twice the last pause (5 s at most). Then one read asks again. A read that would fail without memory always asks, and a block lent to a read of that size or a larger one ends the pause.

With `CPPTIFF_GPU_LEND=1`, the first read of a kind takes some ms longer and a read whose question is refused 3 to 8 ms. A lent read can be faster or slower than with `0`. With files in the page cache and reads of 64 MiB or more, it was faster on one GPU with 8 CPUs, and took 1.7 to 2.4 times as long on another with 16 CPUs. The same holds for memory that is free on the GPU. With nothing set, the library borrows only where it expects that to be faster.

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

With CuPy this can last for the whole program. What PyTorch's cache could give back counts as room here, but what CuPy's pool holds idle does not, as the pool cannot say what it holds in one piece. If the GPU is nearly full before the process's first zstd read, `1` can then borrow nothing, however much the pool holds idle. In our test on one GPU, with 100 and with 191 MiB free, 240 such reads in a row took as long as with `0`. There are two ways round it:

- Leave `CPPTIFF_GPU_LEND` unset. The library then starts nvCOMP after some reads and borrows from there on: in the same test from read 14 to 18, and the 240 reads took about a third of the time.
- Make one zstd read before the program fills the GPU. `1` then borrowed from the first read on.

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

Work on one stream can wait for a long kernel on another, since the driver spreads streams over a limited number of queues. The data is right then, and the call takes longer.

- **`__cuda_array_interface__`** may name a stream: 1 (the legacy default stream), 2 (the thread's default stream) or a stream's handle. Without one the legacy default stream is used. Anything but None or a positive integer raises `cpptiff.GpuError`.
- **A batch without `stream=`** runs on its first out's stream, after the work queued on the other outs' streams. It waits for them on the GPU with events, not on the CPU, with one exception: beside outs in another CUDA context than the current one, the CPU waits for PyTorch's or CuPy's stream if it is not of the outs' context, or is a default stream. Outs of other libraries on different streams need CuPy or PyTorch for this.
- **A write whose data is copied first** makes the copy on the current stream of the data's library. That stream first waits for the work queued on the stream given, and the stream given then waits for the copy, both on the GPU.
- **CuPy's `MemoryAsyncPool`, and `gpu=True` with `stream=` as a handle or a PyTorch stream:** let go of the array only when that stream's work is done, or pass a CuPy stream. CuPy frees such an array on the current stream, so a new array could get its memory while the stream still writes to it.
- **A CUDA context that your own code made** (`cuCtxCreate`) and has current stays current, and new memory for the array of `gpu=True` is allocated in it, or in the context of the stream that the read goes on, if that is another one. A write whose data has to be copied first, such as a reversed view or an array in another order, waits for the work on the data's streams and on the default streams of the data's context, the current one, the GPU's primary one and those of the streams. Then it copies the data to host memory and is compressed on the CPU. This can take several times as long as on the GPU, and more than 20 times for a small piece of a large array. Writing a contiguous copy avoids it: `x.contiguous()` with PyTorch, or `cupy.ascontiguousarray(x)` with CuPy, made while the GPU's primary context is current (`cupy.cuda.Device(0).use()`), since CuPy's own kernels fail in another one. That copy takes GPU memory of its own size. A write goes through host memory in this way if the data is in your own context, or if your own context is current on the data's GPU, since the copies that PyTorch and CuPy make there can miss work queued on the data, or fail. The host copy takes all the memory from the view's first element to its last. In a program with a CUDA context of its own, a single read into `out=` or a write that has to copy its data first (reversed, repeated or converted, for example) can raise `GpuError` while a graph is being captured in one of the contexts, since it can't tell whether work on that memory is still pending. In a program with a CUDA context of its own, a read or write isn't sure to wait for work on the default stream of another context than its memory's, as in earlier versions. Wait for that work first.

## Damaged files

- **zstd:** the structure of each frame is checked before nvCOMP is given it. Frames with a content checksum are read on the CPU, which checks it; nvCOMP does not. A file with a frame whose need of memory cpp-tiff cannot tell is read on the CPU too. A damaged zstd file without checksums often gives wrong values without an error, on the CPU too, and on the GPU somewhat more often still; the wrong values can differ between the two. Sound files are not affected. GPU reads of zstd data check more before the GPU decodes it. Images with many repeats, such as labels and masks in strips or tiles of 1 MiB or more, can take longer with few CPU threads. A damaged strip can make a GPU read wait for its time limit before it reports the error, and later GPU reads of that program on that GPU then fail until that work has ended, which can be only when the program ends, as in 1.9.1. Damage inside the compressed data can also make the GPU unusable for the process, as in earlier versions; only a new process helps.
- **deflate:** each strip's Adler-32 checksum is checked on the GPU, since nvCOMP checks none.
- **nvCOMP's output is checked before it is used:** for zstd and deflate strips the library checks each strip's status, size and output. If a check fails, every file of the call is read again on the CPU. If the CPU cannot read a file either, the error says that the file is damaged and that a new process should be started. The same advice comes with "The GPU decoder failed on ...".
- **`CPPTIFF_GPU_TIMEOUT` and nvCOMP:** the time limit cannot end a read whose nvCOMP work is the process's first and does not come back, which a damaged file can cause. After a read that the limit ended, the process may not end by itself either: end it with `os._exit()` in Python, or stop it with SIGTERM. SIGTERM also ends the first case.
- **For zstd and deflate files from a source you do not trust,** set `CPPTIFF_NVCOMP=0`, which decodes them on the CPU. LZW files need no such setting.
- **Damaged deflate data on GPUs where nvCOMP uses a hardware decoder for deflate:** a damaged file can make the CUDA context unusable, for PyTorch and CuPy too. Only a new process helps. For deflate files that may be damaged, set `CPPTIFF_NVCOMP=0` before the process's first GPU call: zstd and deflate strips are then decompressed on the CPU, which reports the damage.
- **Sizes and offsets** past the end of the file send the read to the CPU reader, which reports them. A stored size bigger than any encoder makes of a strip sends the strip to the CPU's decoder.

## Messages on stderr

Each of these is printed once in a process, those with a GPU's number once for each GPU. `CPPTIFF_GPU_PROFILE` shows the same for each call.

- "cpp-tiff: nvCOMP is not available (why), so GPU reads and writes decode and encode zstd and deflate strips on the CPU, ...": `cpptiff.gpu_nvcomp_version()` gives the reason too.
- "cpp-tiff: a GPU write compressed its zstd strips on the CPU, since the GPU had too little memory for nvCOMP's compressor (...)"
- "cpp-tiff: a GPU read decoded its zstd strips on the CPU, since ..."
- "cpp-tiff: a GPU read was made again on the CPU, since nvCOMP could not decompress a strip (...)"
- "cpp-tiff: GPU 0 has no room for a read's buffers, so such reads are done on the CPU and copied into the output: ...": see [Reads without room](#reads-without-room).
- "cpp-tiff: reads on GPU 0 no longer borrow idle memory from PyTorch, ...": see [Idle memory](#idle-memory-for-a-read-that-is-short). The reads go on without it.
- "cpp-tiff: borrowing idle GPU memory from PyTorch on GPU 0 failed (...) and is off for this process; ...", a Python `RuntimeWarning`: the allocator, or what it returned, was not as cpp-tiff knows it, as after an update. The reads go on without it.
- "cpp-tiff: a GPU read that asked for idle memory waited longer than 1 s for the answer, ..." or "cpp-tiff: giving back the idle memory that a GPU read had borrowed took longer than 1 s, ...": no read of the process borrows any more.
- "cpp-tiff: a GPU read that borrowed idle memory kept the other Python threads from running for 2 s, then let them run. ...": reads beside other threads no longer borrow in this process.
- "cpp-tiff: CPPTIFF_GPU_... is not a number ...": the setting is ignored, and the default is used.

`CPPTIFF_GPU_STRICT=1` makes the calls of the first four fail instead; a read of the fifth then stays on the GPU in small parts, and fails if even the smallest has no room. Calls that go to the CPU for other reasons, such as damaged data or tiled writes, still do.

## Settings for tests only

`CPPTIFF_GPU_TEST_FAIL` makes chosen steps fail, `CPPTIFF_GPU_TEST_NO_CPU=1` makes calls fail that would go to the CPU, and `CPPTIFF_GPU_WRITE_HOST=1` compresses a GPU write's zstd strips on the CPU. Do not set them in a program. The other settings are in the README's [table](../README.md#gpu-settings).
