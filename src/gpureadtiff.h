#ifndef GPUREADTIFF_H
#define GPUREADTIFF_H
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

// Reading TIFF files straight into GPU memory (NVIDIA GPUs, CUDA): each strip's (or tile's) stored bytes
// are read on the host, copied to the GPU as they are and decompressed there (zstd and deflate with
// nvCOMP, LZW, which nvCOMP does not have, with cpp-tiff's own decoder; the other codecs are decoded on
// the host, into the same copy), and the GPU undoes the horizontal predictor, swaps the bytes of
// big-endian files and puts each strip in its place: what readTiffParallelInfo gives, in GPU memory, for
// when the data is needed on the GPU anyway. Damaged files fail as readTiffParallelInfo fails, as far as
// these checks find the damage: a zstd frame's structure (headers, block sizes and layouts) is checked on
// the host before nvCOMP is given it, a frame with a content checksum is read on the CPU (which checks it;
// nvCOMP does not), deflate strips' Adler-32 is checked on the GPU, a strip that is not all inside the file,
// or that claims more stored bytes than any encoder makes of it, goes to the CPU reader or the host decoder.
// Without a content checksum (libtiff's and cpp-tiff's zstd strips have none), damage inside a frame's
// entropy-coded data can decode to wrong values without an error: on the CPU too, when the damaged data
// still decodes, and on the GPU possibly also where zstd's own decoder would stop at it, since nvCOMP checks
// less of the data as it decodes.
//
// Needs, at run time only, an NVIDIA driver, which cpp-tiff loads on the first GPU read, and for zstd and
// deflate strips nvCOMP 5 or 6 (pip install "nvidia-libnvcomp-cu12>=5,<7", or set CPPTIFF_NVCOMP_LIBRARY to
// its libnvcomp file), which it loads when a read first has such strips: without it they are decoded on the
// host. cpp-tiff builds and runs without either. Supported on Linux for now; macOS has no NVIDIA GPUs
// (gpuReadTiffAvailable says why a machine cannot read). In a child made by fork() after the parent used
// CUDA, CUDA cannot be used: the reads fail and say so.
//
// Environment variables: CPPTIFF_NVCOMP_LIBRARY (nvCOMP's library file); CPPTIFF_GPU_TIMEOUT (seconds a
// read waits for each part's GPU work before it fails, counted from when the work the caller queued on its
// stream before the call is done, 0 for no limit; by default 30 plus 1 per 50 MB of the read's outputs:
// nvCOMP can hang on damaged data; it bounds the read's own GPU work, not the caller's work queued before the call,
// CUDA's setup on a process's first GPU read or write (loading the kernels, first allocations) nor freeing, at the
// read's end, the buffers it outgrew, which waits for the other GPU work in the read's CUDA context and is not done
// while another GPU call is under way in it or the work of a call that timed out may run in it (they are kept for later then); each of a read's
// waits has a limit of its own, the host's work between them is not timed, and after an error the read waits for its
// GPU work once more, up to the limit; it also bounds a call's wait at its start while another call short of GPU memory
// waits for room, see gpuReleaseTiffBuffers: 30 s by default for a read there, and 30 s with 0 too); CPPTIFF_GPU_KEEP_MB (a read that decodes strips on the host keeps each of its
// two pinned staging buffers for the next read only up to half of this many MB, fractions taken, by default 1024 or an
// eighth of the memory the process may use, whichever is less, as cpp-zarr's CPPZARR_KEEP_MB; such a read's parts stage
// at most 3/8 of it and at least 64 MB, so that its own buffers stay under half of it (with a cap under about 171 MB,
// as 0, they do not, and are let go as it ends alone); bigger ones that reads decoding on the host grew, not those
// GPU-decoded reads grew, are let go when it ends with no other GPU call under way and no slot set aside in its context, except the
// staging a strip or tile needs that alone stages more than the read's parts may, kept for the next read of such a
// file in each buffer it grew when its buffer (staging and a quarter) is no more than the cap: each at most the cap, none with a
// cap of 0, a strip or tile that needs more pinned anew each read); CPPTIFF_GPU_PART_MAX_MB (a read goes to the GPU
// in parts of at most this many MB of stored and decoded bytes, so that reading the next part overlaps the GPU's work on the one before and a
// read's own buffers stay small next to its output; by default about 4 compressed strips for each of the
// GPU's multiprocessors, 256 MB to 1 GB and at most an eighth of its free memory, the free memory found when the
// library's buffers in that context last changed: a call asks the driver for it only when it has to allocate, or when that
// figure cuts it into more parts than the whole GPU's memory would, as the query waits behind other processes' driver
// calls on any GPU of the machine (see gpuReleaseTiffBuffers);
// CPPTIFF_GPU_PROFILE's line ends with the limit, that free memory and the process's queries; a read short of GPU memory
// cuts its parts below it, see gpuReleaseTiffBuffers); CPPTIFF_GPU_LZW=0 (LZW
// strips are decoded on the host instead); CPPTIFF_GPU_ROOM (Linux, MiB, 0: none; see README.md); CPPTIFF_GPU_STRICT=1 (a read whose zstd or deflate strips would be
// decoded on the host for want of nvCOMP, not found, refused, turned off, lacking deflate decompression, not running
// on this GPU or under this driver (a CUDA 13 build) or unable to start on this GPU (see gpuReleaseTiffBuffers), or
// that nvCOMP said it had decoded without writing anything about them, fails instead; reads that go to the
// CPU for other reasons, such as damaged data, still do); CPPTIFF_NVCOMP=0 (nvCOMP is not loaded even where it is
// installed: zstd and deflate are decoded on the host; read once, when nvCOMP would first be loaded; any other
// value means on).

// The start of the error of a GPU read or write (gpuwritetiff.h) that failed because the GPU path could not run, where
// the same file read or written on the CPU may well work: no NVIDIA driver or GPU, a GPU older than compute capability
// 7.0, a child made by fork() after the parent used CUDA, a CUDA error, too little GPU or pinned host memory, the
// kernels not loading, nvCOMP failing to run, too little GPU memory even for a call's smallest part ("Not enough GPU
// memory for this read (...", see gpuReleaseTiffBuffers), the call's GPU work not finished within CPPTIFF_GPU_TIMEOUT or a wait for
// it that ended in a CUDA error ("its work may still write into out"; a write's "... read the data"), the work of an
// earlier call that timed out still running, CPPTIFF_GPU_STRICT=1 without a usable nvCOMP, or for a zstd write without
// the GPU memory for nvCOMP's compressor, and a stream that cannot be
// followed beside a CUDA graph capture (see gpuReadTiff). The rest of the message
// is as before. Errors about the data (a damaged strip, a file that cannot be read) and the arguments do not have it,
// but damaged data that makes nvCOMP fail with a CUDA error or hang comes back as such a failure. Python raises
// cpptiff.GpuError for these, MATLAB's GPU functions the error tiff:gpuError.
#define CPPTIFF_GPU_ERROR_PREFIX "GPU: "

// Whether GPU reads (and writes) can run here: an NVIDIA GPU of compute capability 7.0 (Volta) or newer among those
// CUDA shows the process and a driver that works, which this starts (a child made by fork() after it cannot use CUDA;
// a read or write whose memory is on an older GPU fails saying so); if not, why. nvCOMP is not needed for this (see above): without it
// (or with a version other than 5 or 6) zstd and deflate are decoded, and zstd compressed, on the host, which the
// first such read or write in a process says once on stderr ("cpp-tiff: nvCOMP is not available (why), ..."), and
// CPPTIFF_GPU_PROFILE shows (CPPTIFF_GPU_STRICT fails instead, as it does for a zstd write that would compress on the host
// for want of GPU memory, gpuwritetiff.h); gpuTiffNvcompVersion tells whether it is in use
// ("turned off by CPPTIFF_NVCOMP=0" when that turned it off).
bool gpuReadTiffAvailable(std::string &why);

// The nvCOMP GPU reads and writes use: true with its version ("major.minor.patch", from nvcompGetProperties) in
// version, after loading it as a read with zstd strips would (and the driver: see gpuReadTiffAvailable), or false
// with why (no usable driver, nvCOMP not found, a version other than 5 or 6, functions missing, a child made by
// fork() after the parent used CUDA, or a build for CUDA 13 that does not run on device 0, CUDA's first device of those
// the process sees, or under this driver: a GPU older than Turing, compute capability 7.5, or a driver for an older
// CUDA, where GPU reads and writes on that GPU do without it). The load is tried once: the answer stays the same for
// the process.
bool gpuTiffNvcompVersion(std::string &version, std::string &why);
// The same, and with load false what the process's GPU reads and writes have found, loading nothing and checking no
// device: false with why once one has decoded or encoded zstd or deflate strips on the CPU for want of nvCOMP (the note's
// reason), true with the version when nvCOMP is loaded and none has, false with why empty otherwise (for callers such as
// the MATLAB GPU functions, which warn after a call that went to the CPU)
bool gpuTiffNvcompVersion(std::string &version, std::string &why, bool load);

// Whether the GPU work of a read or write that ended saying it may still run ("its work may still write into out" or
// "read the data") may still run on CUDA device device (an ordinal), in any CUDA context of the process: 1 when some
// context of that device has such work set aside and it may still run, 0 when none has, -1 when cpp-tiff cannot tell
// (a call there said so with nothing set aside, or an exception left a call there, until that context is found reset or
// destroyed; or the query failed). It waits for no GPU work, and costs two atomic loads while nothing is set aside or
// marked anywhere (and in a child made by fork() after its parent loaded the driver, which has nothing set aside: 0);
// else it takes the lock every call takes at its start, so it can wait behind gpuReleaseTiffBuffers' frees and a
// context's first setup, as any call does (on Windows also behind a first load of nvCOMP), and makes its driver calls
// with the thread's capture mode relaxed. A caller that pauses its use of a GPU (lending it memory, freeing memory a
// timed-out call may still use) after such an error ends the pause on 0
int gpuTiffSetAsideOn(int device);
// 1 when no work is set aside and no context is marked "cannot tell" anywhere in the process (then gpuTiffSetAsideOn says 0
// for every device), else 0: two atomic loads, no lock, no driver call, changing nothing
int gpuTiffNothingSetAside();
// For a caller that lends GPU memory (GpuTiffScratch) from an allocator that caches it: tells cpp-tiff that this allocator has
// just given memory it cached on CUDA device device (an ordinal) back to the device, because a call here asked for it
// (GpuTiffScratch's point 9) or by itself, as many do to make a block that their cache has no room for, or before they refuse it. Call it after each such time: small reads then
// go on as if that memory were still taken, on the CPU, which is faster for them (point 12). Without it nothing goes wrong; nvCOMP
// may start in that memory and the GPU decode small reads more slowly. Not for memory the program frees for its own ends. It
// makes no driver call, does nothing for a device cpp-tiff has not used yet, where the driver is not loaded, and in a child made by
// fork() after its parent loaded it, and takes the lock every call takes at its start
void gpuTiffGaveBack(int device);

// Where to load nvCOMP from (a libnvcomp file), before a GPU read or write first loads it
void gpuReadTiffSetNvcompLibrary(const std::string &path);

// Frees the GPU memory and pinned host memory that GPU reads and writes (gpuwritetiff.h) keep for the next call: a
// read's or a write's buffers for two of its parts (after a write of zstd strips, several GB of GPU memory; parts are
// sized to the GPU), and those calls outgrew. Calls lent GPU memory for their buffers (GpuTiffScratch, keep false) keep
// none: the lent memory is the caller's, and buffers they make are freed at their end. The next call makes new ones. While another GPU read or write is under
// way in the process it frees nothing and returns at once (a free can wait for that call's work); a CUDA context in
// which the work of an earlier call that timed out may still run keeps its buffers, as a free there would wait for
// that work, and the other contexts' are freed all the same; a context marked "cannot tell" (see gpuTiffSetAsideOn)
// keeps its buffers too, until it is reset or destroyed; a call that starts while it frees waits for it.
// After a context is reset (MATLAB's reset(gpuDevice), cudaDeviceReset) or destroyed, the next call sees that its
// buffers went with it and makes new ones: nothing is to be freed then.
// A call asks the driver for the GPU's free memory (which sizes its parts) when it allocates: a process's first call on a
// GPU, one whose kept buffers are too small for its parts, the first after this or after a reset, and again as such a
// call ends. A call whose buffers fit asks nothing, except one that the free memory last found cuts into more parts than
// the whole GPU's memory would: more may be free since. The driver answers that query, and every allocation and free,
// one process at a time for the whole machine: beside a process that frees and allocates much GPU memory such calls can
// wait for seconds, so do not call this in a loop (README.md).
// GPU memory: a read or write short of GPU memory (its next part has no room for its GPU buffers, which a call makes
// together before any of that part's GPU work is queued) lets its GPU work so far end, goes on
// with one part in flight (a read), frees the library's own kept GPU buffers that no call is using (when no other GPU
// read or write is under way on that GPU, in its CUDA context, and no slot of it is set aside: those frees wait for the GPU
// work in that context) and cuts its parts down to what the free memory holds, not below 8 MB (or a quarter of its
// limit) nor one strip or tile: the same values, more slowly (CPPTIFF_GPU_PROFILE's line then ends "| short of GPU
// memory: ..."), its buffers made of the bytes asked, without the quarter more calls at ease add. A read that is short only by the
// working memory nvCOMP names for zstd, and has nothing else for the GPU to decode, is planned by what its strips are counted to take
// where that can be told (docs/gpu-memory.md, "zstd reads planned by the count"): whole if it then fits. If its smallest part
// still has no room, a read is made with no GPU buffers: the host reads or decodes its strips into pinned memory, from where the
// driver copies them into the output, or, where they are not whole rows only to be copied (MATLAB's layout, tiles, planes, the other
// byte order), the kernels place them; and the GPU buffers it had are freed, or kept in the context's list while other calls are
// under way. So is, from its start, a short read of strips that are only copied, where the GPU would have nothing to do for them
// (uncompressed), or where its parts of zstd or deflate strips, cut to the free memory, would be too small for the GPU to decode
// sooner than the CPUs it may use (partWorth in gpu/gpucommon.h); and, by the same measure, one of zstd or deflate strips of one
// sample a pixel in MATLAB's layout. Said once a process and GPU on stderr ("cpp-tiff: GPU <n> has no room for a
// read's buffers, ..."). Not a read with CPPTIFF_GPU_STRICT=1 nor one whose caller lends (GpuTiffScratch): such a read, and
// a write, waits for the other GPU reads and writes under way on that GPU to end (calls on other GPUs
// are neither waited for nor held), up to its time limit (CPPTIFF_GPU_TIMEOUT), and tries again (once a part, one limit for
// all of a call's waits; while it waits, a GPU
// read or write that starts on that GPU meanwhile waits before it begins, until that call has made its room and its
// buffers (or has failed) or the new call's own time limit has passed (30 s by default, and also where CPPTIFF_GPU_TIMEOUT is 0), and then runs as usual:
// it never fails for it); then it fails with "Not enough GPU memory for this read (<n> MiB more needed, <n> MiB free,
// for its smallest part): ..." (after CPPTIFF_GPU_ERROR_PREFIX; "(<n> MiB needed; the driver reported <n> MiB free but
// could not allocate it, ..." where the driver's free memory could not be had), which says whether the library freed
// its own kept buffers first and what gives memory back, with none of its GPU work left running and none of its GPU
// buffers kept (freed later while other calls are under way; in a context marked "cannot tell", which frees nothing,
// the slots keep theirs). A call whose
// setup (the streams and events of its buffers' slots, made as it starts) finds no GPU memory makes room the same way
// and tries once more, else fails with "Not enough GPU memory for this read (<n> MiB free, for its setup)" (so does a CUDA
// context's first call that finds no room for the library's kernels; the next call tries again) (a read whose
// setup finds no pinned host memory for its checks: "Not enough pinned host memory for this read (cuMemHostAlloc, for
// its setup)").
// nvCOMP's start: nvCOMP sets itself up in a CUDA context at its first use of each codec there (2 MiB of GPU memory,
// and at its first zstd decompression up to 0.5 MiB a multiprocessor more, which the driver keeps for kernels that can
// print, unless one has run there already: 38 MiB on a TITAN V, 50 on an A100, 70 on a B200), and it keeps a start that found no GPU memory for the rest of the process (status 1000, also once memory is free; nvCOMP
// 6.0 and 6.1 on a TITAN V, 5.3 and 6.1 on an A100). So a call that would be a context's first use of an nvCOMP
// codec with less than 16 MiB free beyond its own buffers, and 0.5 MiB a multiprocessor more for zstd's decompressor
// (56 MiB on a TITAN V, 70 on an A100; 24 more, for whichever codec comes first, where the driver loads modules eagerly,
// as with CUDA_MODULE_LOADING=EAGER), is short of GPU memory as above: it makes room, and if the start is still
// short it decodes that codec's strips on the host (a zstd write compresses them there), said once a process on stderr
// ("cpp-tiff: a GPU read decoded its zstd strips on the CPU, since GPU memory is too short for nvCOMP's start on this
// GPU (...)") and in CPPTIFF_GPU_PROFILE's line; nvCOMP is not called, and, where the start alone has no room, for a
// second the calls in that context do the same without asking the driver (a call passed lent memory asks it once, unless its
// caller says nothingCached or it is a read not worth the start, GpuTiffScratch's point 12, and plans nvCOMP where its start
// now has room), then try the start again. With CPPTIFF_GPU_STRICT=1 such a read fails instead
// ("... its zstd or deflate strips would be decoded on the host, since GPU memory is too short for nvCOMP's start on this
// GPU ... (CPPTIFF_GPU_STRICT)"). A call lent GPU memory (GpuTiffScratch, keep false) where the device has the start's
// room but not the call's buffers beside it fails with the sized error instead, as its caller can lend it more (not one
// whose caller says nothingCached, nor one that the CPUs decode about as fast, GpuTiffScratch's point 12: those go to the
// CPU). Such a first use also waits, inside nvCOMP and outside CPPTIFF_GPU_TIMEOUT, for the
// GPU work already under way in its context, as the driver then does every GPU memory allocation there. While a start is
// made, the library's other calls in that context take no GPU memory (they wait up to CPPTIFF_GPU_TIMEOUT, by default 30
// s, and then go on). A read that goes in one part, with no lent memory, and whose strips the GPU decodes clearly sooner
// than its CPUs (60 zstd or 24 deflate streams a CPU) starts nvCOMP with less: 4 MiB in place of 16, and zstd's share only
// where no kernel that can print has run in the context (not where modules load eagerly). The share is then first taken by
// loading a small module of the library's own, whose kernel is never launched, and a piece of the size of the start's need
// is taken from the driver and given back: where either is refused, the strips are decoded on the host, and later reads try
// again (once three such pieces were refused, only with the amounts above). The reads after such a start are planned as if
// nvCOMP had not started, until as much is free as those amounts and that read needed. In a context the caller made with cuCtxCreate, while the device's primary one is not
// active, nvCOMP's start also makes the primary one (308 MiB on a TITAN V, 422 on an A100), which is not in those figures.
// Where a start fails all the same, that call and the later ones in that context do without that part of nvCOMP, as where
// it is not installed (said once on stderr); with CPPTIFF_GPU_STRICT=1 they fail, the first with "nvCOMP's zstd
// decompressor could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and
// nvCOMP does not let it start there again in this process: ...".
// The kernels' memory: the driver keeps GPU memory in a context for its kernels to run in (250 MiB on a TITAN V, 338 on
// an A100), and lets go of it where a kernel, the caller's own too, makes it enlarge it and there is no room. The library
// takes it back before it allocates; a call whose kernels find it taken by others takes it back and tries once more, for
// 0.1 s, and else fails with "cuLaunchKernel: out of memory; the GPU memory the driver keeps for running kernels was given
// up when the GPU ran out, and other code has taken it: ..." (or the same after nvCOMP's status 1000), with none of its GPU
// work left running.
void gpuReleaseTiffBuffers();

// For bindings whose own calls of the GPU's library belong to a read or a write (the Python wrapper makes gpu=True's
// CuPy arrays, and copies data the writer cannot take as it is): gpuTiffRelaxCaptureMode sets the calling thread's CUDA
// stream capture mode to relaxed, as GPU reads and writes do around their own CUDA calls (see "CUDA graphs" at
// gpuReadTiff), and returns the mode the thread had, which gpuTiffRestoreCaptureMode sets back; -1, which
// gpuTiffRestoreCaptureMode ignores, when nothing was changed (no driver that works, which this loads and starts as
// gpuReadTiffAvailable does, so that a child made by fork() after it cannot use CUDA; a driver without capture modes;
// a child made by fork() after the parent used CUDA).
int gpuTiffRelaxCaptureMode();
void gpuTiffRestoreCaptureMode(int mode);

// One file to read: its slices (all of them, or zRange: {first} or {first, end}, as for
// readTiffParallelInfo) and the GPU memory they go to, every read's in one CUDA context (the device's
// primary context for memory that CUDA runtime users such as PyTorch, CuPy and MATLAB allocate)
struct GpuTiffRead {
    std::string fileName;
    std::vector<uint64_t> zRange;
    void* out;
};

// Reads the files' slices into their GPU memory, row-major (z, y, x[, c]), or with flipXY column-major
// (y, x[, c], z) as MATLAB has it, with the GPU work on stream (a CUstream / cudaStream_t, nullptr for the
// default stream, CU_STREAM_PER_THREAD for the calling thread's) after the work queued on it before, and returns
// once it is done: 0, or 1 with the reason in errString. After an error too none of its GPU work writes into the
// outputs once it has returned, unless waiting for that work timed out (CPPTIFF_GPU_TIMEOUT, which does not count
// waiting behind the work the caller queued on stream before the call) or ended in a CUDA error: then errString says
// "its work may still write into out" (match on that), after "the GPU did not finish this read within
// CPPTIFF_GPU_TIMEOUT (<n> s)" or "could not confirm that the GPU finished this read (<CUDA error>)" ("this read ended with a CUDA error (<error>) after which
// nothing in this process can use the GPU any more, ..." where the error ended the CUDA context), and the
// outputs must be kept alive and not reused (the read's buffers are set aside).
// The read's GPU work runs on the library's own streams: it queues nothing on stream but an event (and the copy of a
// file the GPU path does not take, read on the CPU, which the read then waits for, without a time limit), so the caller's
// other work there goes on. After such an error, GPU reads and writes in that CUDA context (for PyTorch's, CuPy's and
// MATLAB's memory: on that GPU) begun after it returned
// fail at once with "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes
// cannot run until it ends (see CPPTIFF_GPU_TIMEOUT)", touching no GPU memory, until that work ends; then they work
// again (the set-aside buffers are used again). Calls already under way there then end on their own clock. Calls in
// other contexts, on other GPUs or on the same one, go on meanwhile: nothing they do waits for that work (their setup,
// allocations, copies, kernels and frees took their usual time beside a kernel that did not end in another context,
// NVIDIA's driver 580; a free of the stuck context's own memory does wait for it, from any context, and so does the
// tearing down of a context, on any GPU: the library makes neither). If that work
// never ends (a hung kernel), only a new process frees that GPU's path: a reset of the context waits for that work too
// (MATLAB's reset(gpuDevice) returned 0.2 s after a kernel of up to 60 s ended, and reads and writes worked again after
// it; cuDevicePrimaryCtxReset waited likewise), so it does not return while a kernel hangs, and selecting another GPU
// with gpuDevice waits for it too (gpuDevice(2) returned only when the kernel on GPU 1 ended): use another MATLAB
// process (a parpool worker) for the other GPU. After a timeout, read that file on the CPU, not on another GPU: if its
// data made the GPU hang (nvCOMP can hang on damaged data), it would hold that GPU up as well. threads: the host
// threads that read and decode (0: the call's threads, as for readTiffParallelInfo). The reads go to the GPU together,
// which does its work best in big batches. A file the GPU does not decode (strips nvCOMP
// rejects or the checks above refuse, or a layout the GPU path does not take) is read on the CPU and copied.
// CUDA graphs: reads and writes run beside stream captures (cuStreamBeginCapture, torch.cuda.graph, CuPy's
// begin_capture) and leave them valid. While a stream is captured in global mode, CUDA's default and PyTorch's, the
// driver refuses the process's other threads the calls it holds potentially unsafe beside a capture (cuMemAlloc,
// cuMemFree, cuMemHostAlloc, cuMemFreeHost, cuEventQuery, cuEventSynchronize, cuStreamQuery, cuStreamSynchronize: each
// fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, and the capture is invalidated), and a thread whose own capture is
// open in global or thread-local mode is refused them too. The library makes its CUDA calls with the calling thread's
// capture mode set to relaxed (cuThreadExchangeStreamCaptureMode), which lifts that, and sets the thread's mode back
// before it returns; so do gpuReleaseTiffBuffers, gpuReadTiffAvailable and gpuTiffNvcompVersion. Its work is on its own
// streams, and none of it becomes part of a graph: a call made while its own thread captures runs at once as well.
// Two things CUDA forbids in every mode make a read or write fail before it queues or allocates anything, with the
// capture left as it was and an error that does not say that work may still run: stream is being captured ("the
// stream given to this read is being captured into a CUDA graph ..."; its event there would join the library's
// streams to the capture), or stream is the legacy default stream while a stream that synchronizes with it (one not
// made with CU_STREAM_NON_BLOCKING, a per-thread default stream among them) is being captured in the context ("this
// read was given the legacy default stream (or none), which CUDA lets nobody use while ..."): give the call a
// non-blocking stream that is not being captured, or make it once the capture has ended. That is checked as the call
// starts: a capture begun on such a stream during a read can still be invalidated by the copy on stream of a file read
// on the CPU, and the read then fails. (Measured with NVIDIA's driver 580: tests/gputest.cpp has the cases.) An error
// that says "could not confirm that the streams of this read are idle (...); it had queued no GPU work, so nothing of
// it writes into out" is a wait that failed before the read had queued work of its own: its buffers are set aside as
// after a timeout, and out is not written to. (The Python wrapper also refuses a call whose default stream, the current
// stream of out's or the data's library, is being captured, before it copies, waits for or queues anything: README.md.)
// Exceptions: a read reports its errors in errString, but where host memory runs out (std::bad_alloc) so that a text
// cannot be made, the exception can leave the call: before its context is known (nothing queued, nothing marked), and
// once it had its context, from its work or from the making of its error's text (that context then marked "cannot
// tell", see gpuTiffSetAsideOn, whether or not work of it may still run). Treat any exception from it as an error that
// says its work may still write into out.
// (It does not know the outputs' sizes: let no other program change a file between the making of its output and this
// call. The call with outBytes, at the end of this file, checks that.)
uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threads,
                    std::string &errString);

// GPU memory lent to one GPU read or write (gpuWriteTiff, gpuwritetiff.h) for its GPU buffers, and what the call
// needed. A caller whose allocator keeps freed GPU memory for its own later use (the Python wrapper lends from PyTorch's
// caching allocator and CuPy's memory pool) lends a block for the length of the call, so that the library keeps no large
// GPU buffer between calls: the memory stays in the caller's cache, where its own allocations reuse it.
//  base, bytes (in): device memory in the CUDA context of the call's outputs (a write: its data); nullptr or 0: none.
//  keep (in): whether GPU buffers the call makes itself stay in the library's slots for the next call (as a call
//    with no scratch keeps them), or are freed at its end.
//  needed (out): the most GPU buffer memory the call wanted at one time, laid out as in a block, padding included:
//    a block of this size would have held all of it.
//  used (out): the most of the block the call had in use at one time (0: none of it).
// The contract:
// 1. No scratch (nullptr): as through 1.9; the library's own buffers, kept in its slots.
// 2. With a scratch, a read's part's GPU buffers, its tables among them, are laid out in the block when they fit it,
//    whatever the library's slots hold; two parts in flight, one from the block's start and one from its end. A write's
//    buffers its parts share and both slots' tables are laid out together from the block's start, and the packed strips
//    of the part that is packing from its end; packed strips the block has no room for go to a buffer of the write's
//    own, or are copied back one by one as when the GPU has no memory for them. A part the block cannot hold: with keep
//    false, uses the slot's own buffers when they already hold it, and otherwise buffers the call makes and frees at its
//    end (later, while another call is under way or work is set aside), the slots' own buffers as they were (but that a
//    call short of GPU memory frees the library's idle buffers, as without a scratch, before it works in smaller parts,
//    the block counted as room it has); with keep true, uses the slot's own buffers, grown and kept as with no scratch.
//    A write passed no block at all (keep false) makes its buffers in its slots instead, where the slots hold none but
//    such buffers and its parts are no smaller than a plan for a device short of memory has them (16 MiB, or the limit
//    set): there they serve the writes like it that overlap it (each takes the slots that hold them first, and a write
//    with a block the others), and are freed, with the buffers kept for later, by the first call that ends alone in
//    that context. So where the device has room for one more write's buffers but the caller has no block of that
//    size, that write is compressed on the GPU by one call after another, as with no scratch, and nothing of it is
//    kept between calls that do not overlap. With its parts cut smaller such a write makes buffers of its own (what it
//    made in its slots before the cut becoming its own first), and a zstd write cuts them to half their limit at most
//    (8 MiB of 16) before it compresses on the host, where a write with no scratch cuts to a quarter. A write passed a
//    scratch (keep false) leaves 8 MiB of the device free beside the buffers it makes itself for the GPU's compressor,
//    in its slots or its own, for the calls beside it (none with CPPTIFF_GPU_STRICT=1, under which it also cuts its parts
//    to a quarter).
//    The library never frees or registers any part of the block, and no pointer into it enters a slot, nor any buffer a
//    read, or a write that holds a block, made for itself. In a context marked "cannot tell" (see gpuTiffSetAsideOn),
//    which frees nothing, a part the
//    block cannot hold uses the slot's own buffers, grown and kept, whatever keep says. A tiled write uses none of it
//    (needed 0). A zstd write that goes to the host's compressor for want of GPU memory after it planned the GPU route
//    reports that route's needed; one that the route check sends
//    there before it plans it (nvCOMP's start short of GPU memory) reports the host route's. The next call is then
//    lent too little, at most once: the parts the block cannot hold go as above (with keep false, the slots' own buffers
//    where they already hold them, else buffers the call makes and frees), and it reports the GPU route's needed.
//    A zstd write passed a block (keep false) may be compressed on the host all the same: while the GPU is as full of such
//    writes as when one of them was last refused memory, one or two at a time go there, in the slots refused ones used (not
//    with CPPTIFF_GPU_STRICT=1). It reports needed 0, which says nothing of what the next write needs.
// 3. The block is one range of device memory in the outputs' context, of any alignment (the library aligns inside
//    it; needed counts that). Its contents are ignored and left undefined. Nothing else reads or writes it during the
//    call. It may still be in use by work queued on stream before the call, which the library's work starts after;
//    work on any other stream must have ended.
// 4. The library touches the block only between the call's start and its return, on its own streams. After a return
//    of 0, or of 1 with an error that does not say that work may still run, nothing of the library uses it. After an
//    error that says "its work may still write into out" (a write: "read the data"), that work may still use the
//    block too: keep it alive and do not reuse it, as out.
// 5. needed and used are set on every return, errors included. {nullptr, 0, keep = true} is a call that behaves as
//    with no scratch and reports needed: what its parts take as planned by the size nvCOMP names, before they are cut to the free memory. So does a read with keep false and no block, but that the GPU buffers it made are freed as it ends. Not
//    a read that has something to ask its caller for (point 9): it takes the smaller count of its parts, and may end with the sized error
// 6. A block that is not device memory of the outputs' context fails the call before anything is queued ("GPU read:
//    the GPU memory lent to this read (GpuTiffScratch) is not ...", a write's after its file's name; its context found
//    as the outputs' is: memory of PyTorch's expandable segments or CuPy's async pool counts as the device's primary
//    context).
// 7. One block serves one call at a time. The layout inside it is the library's own and can change.
// 8. Pinned host memory, streams and events stay the library's. nvCOMP's start on a GPU (see gpuReleaseTiffBuffers)
//    needs its reserve free on the device, beside the block: no block can give it.
// 9. A call with a GpuTiffScratch, keep or not, whose nvCOMP start in its context finds too little GPU memory, while no
//    context of the process has a call's set-aside work or is marked "cannot tell" (see gpuTiffSetAsideOn), fails once
//    for each codec and context with the sized error and these words after it: "; nvCOMP's zstd decompressor has not
//    started on this GPU, and its start takes memory
//    from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and calls once more
//    (asked once for this GPU)" ("deflate decompressor", "zstd compressor" for the others, joined by " and "). The
//    caller is expected to give the GPU memory its allocator caches back to the device and call again; a call made
//    again without that decodes those strips on the CPU (a write compresses them there), as every other call does.
//    Where the device has the start's room but not the buffers of a call with keep false beside it, the sized error
//    comes without those words: lending the call more is the answer. A read's caller is asked for either only where the
//    read is worth it: point 12. A call with a GpuTiffScratch (keep or not) whose slot setup (its streams and events, made
//    at a slot's first use) finds no GPU memory, while no context has set-aside work or is marked "cannot tell", gets the
//    setup's error with "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives
//    that back to the device and calls once more (asked at most once a second for this GPU)" after it, at most once a
//    second for each context.
// 10. nothingCached (keep or not): the call is not asked to give anything back. Where nvCOMP's start or a slot's setup
//    finds too little GPU memory it goes on as a call with no scratch does: in the short second the CPU route with the
//    driver not asked; a start found short once all room is made, its parts cut as for a call with no scratch (but
//    a zstd write passed no block keeps to point 2: half its limit at most, 8 MiB of the device left free), then
//    the CPU route for the codecs not started (a write: the host's compressor) and the short second, with no sized
//    error for a caller that lends and the asked-once state of point 9 untouched; a setup's error without the give-back
//    words. And whatever the caller says, a read decoded on the CPU for want of nvCOMP's start reports as needed what
//    that route needed, not the GPU route's plan, as a write does: no block gives the start its memory (point 8).
//    Such a read with no block goes the way of one with no scratch, and saves only its look at the free memory: reads of one size
//    after two that found no room for the start plan for a second by what the second of those found. The second itself looks once, and so does
//    each read worth the start (point 12) whose caller did not say nothingCached: more than before, and it goes on as with no scratch.
// 11. startShort (set by the call, keep or not, on every return): the call sent its zstd or deflate work to the CPU
//    because nvCOMP's start found too little GPU memory (a read's strips decoded on the host, a write's compressed on the
//    host), whether it then worked or failed. Not set where nvCOMP's start had failed there for good, or where
//    CPPTIFF_GPU_STRICT=1 made the call fail instead. A caller that
//    said nothingCached can then look at its allocators again: one whose cache has filled since it said so should be
//    asked for the give-back by its next call.
// 12. A read asks its caller for memory for nvCOMP's start (point 9: the give-back, and the sized error where the start has
//    room but not the read's buffers beside it) only where the GPU then decodes its strips enough faster than its CPUs do:
//    where it brings at least 128 streams of zstd or 64 of deflate for each CPU its threads can run on (a stream: a strip
//    or tile, or 128 KiB of a bigger zstd one), on no more CPUs than its strips' size allows: with zstd 8 below 64 KiB,
//    else 4; with deflate 8 below 256 KiB, 4 below 768 KiB, 1 below 3 MiB, else none. Any
//    other read, any caller's and keep or not, goes as in point 10: in one call, with nothing asked, its strips decoded on
//    the CPU into the block it was lent, unless the device by itself has the room that a read with no scratch needs for the
//    start. Not with CPPTIFF_GPU_STRICT=1, where every read asks. Once nvCOMP has started there, the GPU decodes every read,
//    but where it started on memory given back (asked for as above, but not of a caller that tellsGivenBack, or said with gpuTiffGaveBack), or with room there for the
//    start alone, the read's buffers in the block (point 9): a read with a GpuTiffScratch that is not worth it still goes to the CPU then, startShort not set, as it would without that memory. That ends once the
//    start and the read's buffers, as much as they can take, fit in the free memory beside all that was given back, less what
//    has been taken of it since, looked at once a second at most. What is taken counts as taken of it whoever takes it, and a
//    program that afterwards empties its allocator's cache itself has nothing more come free by it: such reads then stay on the
//    CPU, where a program that lends nothing may have room for them on the GPU, until as much other memory comes free.
// 13. askShort (answered only under a test hook, see point 15; a read; a block passed with it is ignored): the read goes as one with no scratch, at the same cost, but where
//    its parts as planned, two in flight, have no room (what they need is more than the device has free with the library's idle
//    buffers let go, which they are then). It then returns 1 before it makes a GPU buffer or queues any work, with isShort set, in
//    needed what a read like it with plenty of memory needs (point 14's parts), in used the memory it would have had for its
//    buffers, and in least the least block worth lending it: a caller whose allocator has a block idle that holds as much calls
//    again with it, any other with no scratch. least is a quarter more than used, or what its smallest part takes in a block if that is
//    more, but for a read that goes to the CPU without a block: there parts of a small block, like those of little free memory, can take the GPU longer than the CPU, and least is what
//    the GPU needs to be faster (partWorth), up to needed. It asks the driver nothing that a read with no scratch does not ask.
//    Not said, and the read goes on, where needed is under 16 MiB, where no block would make it faster (too few strips for each
//    CPU, see borrowCpuStreams, deflate, LZW, or parts that hold enough strips in the memory there is, see borrowStreams),
//    where the GPU has nothing to do (uncompressed strips of whole rows for a row-major output: such a read short of memory goes
//    from pinned memory into the output, with no GPU buffer), where nvCOMP has not started for such a file, with
//    CPPTIFF_GPU_PART_MAX_MB set, and in a context where the work of a call that timed out was ever left running.
//    So a program finds as much GPU memory free after its calls whether they borrow this way or not. The library's state after a
//    read decides what the next ones make and keep, so it is not enough that a read that borrows leaves less: it must leave the
//    same. Every read short of memory, borrowing or not, ends with none of the library's GPU buffers kept, and nvCOMP starts in the
//    same reads, but for a start made for later loans (docs/gpu-memory.md, "When your program can have less memory than with 0"). Two more limits: borrowing never happens while another call runs; what the library holds after calls that overlap
//    depends on their order, with or without borrowing. After a read that failed with its GPU work still running the two
//    differ until that work ends, and later calls, which find other amounts of memory free, may keep more of their buffers until
//    the next read that is short.
//    Pinned host memory takes GPU memory too: nothing up to about 880 MiB in the whole process, then 2 MiB for each further GiB. So a
//    read short of memory makes its pinned buffers before it returns isShort, those of a read with no scratch, and the call with the
//    block makes no other: it sends the strips of its bigger parts through them in pieces. pinning: the seconds that making them took.
//    The caller's next read with no scratch, on the same thread and into the same output, plans with the free memory that this one
//    found, which those buffers can have taken 2 MiB of: so it is the read that a caller which never asks would have made.
//    Borrowing or not, a context's first call needs memory for its setup (the kernels, the first allocations), a read that ends
//    up on the CPU too: 2 MiB that can be allocated were enough for a read on a TITAN V, an RTX 6000 and an A100.
// 14. fillBlock (a read passed a block, with keep false): its parts are planned as for a device with plenty of memory, not for
//    the free memory there is, and then cut to the largest that fit the block two in flight (not below 8 MiB, a quarter of
//    their limit, or one strip or tile; no more than lzwPartMax where the GPU decodes only LZW). So a block of any size up to needed is used whole. It ends as a read short of memory does
//    (point 13), and starts no part of nvCOMP, whose start takes memory for good: where the part it needs has not started its
//    strips are decoded on the CPU, into the block (with CPPTIFF_GPU_STRICT=1 it fails with "Not enough GPU memory for this read
//    (", nothing made or queued).
// 15. lender (a read; a write ignores it, and a read passed a block uses the block): whom a read that is short may ask for memory
//    itself, in the middle of the call (GpuTiffScratch::Lender says how). When it asks, the lender's when says: with ByForecast, the
//    default, only where the library expects a block to be faster. A read that asks nobody goes as one with no scratch (with AskAlways as
//    if lender were null), but that a read with a lender first asks the driver for its thread's context (one cuCtxGetCurrent more).
//    askShort (point 13) is not answered: a read that sets it goes in every step as one with no scratch. (For tests, CPPTIFF_GPU_TEST_FAIL=
//    borrow:0: no read asks, state is NotAsked and reason Off; borrow:1: wherever there is an offer; borrow:3: askShort answered, no lender asked.)
//    A read that was given a block runs in it, holds nothing while it is out, frees and asks for no GPU memory until it is back, and keeps no
//    GPU buffers after, as one that is short and was given nothing. If it fails in the block, or before it used it, and nothing of its work may
//    still run, it is made once more without one, by the way it would have gone; so its errors are those of a read that borrows nothing.
//    used stays 0 for such a read, and needed says what the read's own way needs.
struct GpuTiffScratch {
    void* base = nullptr;
    uint64_t bytes = 0;
    bool keep = false;
    uint64_t needed = 0;
    uint64_t used = 0;
    // (the caller's word that no allocator it borrows from caches free GPU memory on this GPU now, so that a give-back
    // would free nothing: see point 10)
    bool nothingCached = false;
    // (the caller's word that its allocator made the block of memory the device had free, not of memory it cached: a program
    // that lends nothing would have it free. Only for a read not worth nvCOMP's start, point 12)
    bool fromDevice = false;
    // (set by the call: it sent its zstd or deflate work to the CPU, a read's strips decoded or a write's compressed on
    // the host, because nvCOMP's start found too little GPU memory: see point 11)
    bool startShort = false;
    // (a read's only: see points 13 and 14; isShort is set by the call, on every return)
    bool askShort = false;
    bool isShort = false;
    bool fillBlock = false;
    uint64_t least = 0;
    // (set by the call, with isShort: the seconds of it that went into the read's pinned buffers, which stay: see point 13)
    double pinning = 0;
    // A piece of idle GPU memory lent; one way to run in lent memory (so many pieces, each of so many bytes, sure to serve; ms: how
    // long the pieces would be out, as the library expects); and what a read asks for. Need is the library's, valid until lend returns.
    // A piece begins at a multiple of 256 and has the offer's bytes at least. It may be bigger: nothing behind the offer's bytes is used
    // The pieces of an answer do not overlap
    struct Piece { void* base; uint64_t bytes; };
    struct Offer { uint64_t bytes, pieces; double ms; };
    struct Need {
        uint64_t size;               // sizeof(Need) as the library was built: read no field behind it
        void* stream;                // the caller's stream: the pieces must be idle for work queued there
        void* context;               // the CUDA context they must be in; current on the thread that asks
        void* callerContext;         // the one current on the thread that called the library, noted before anything else; null: none
        const Offer* offers;         // the order in which the lender tries them, fewest parts first: it takes the first that idle memory serves
        uint64_t count;              // how many, 1 to 16
        uint64_t part;               // which part of the read, from 0 on; above 0 only where each is asked for by itself, the one before being done and its block back
        uint64_t restReads;          // the parts still to be read from storage after this question. 0 also says that the caller's stream was
                                     // empty when the question was put, and that until back the library waits for nothing but its own work
                                     // in the pieces: a lender that must hold up the program's other threads meanwhile gives only then, and
                                     // else, if a piece would serve, says Unread
        uint64_t onlyLook;           // 1: answer as if you took, but take nothing, change nothing and promise nothing: nothing is out after
                                     // it, back is not called, no thread of the program is held up, and the question itself is asked anew
        double zeroMs;               // what the read takes with borrowing off, as the library expects, from its beginning to its end; where each
                                     // part is asked for by itself, the part's share of it. 0: it would fail, it is not known, or it borrows whatever the time (CPPTIFF_GPU_LEND=1). For a lender
                                     // that holds up the program's other threads while an offer's ms pass: they lose by it once the share of
                                     // a CPU they use is above 1 - ms/zeroMs
    };
    // What became of the call's last question. MayRun: the read's work may still use the pieces: keep them alive and unused for good. Off:
    // no read asks, which only a test hook says. Unread, which lend sets as it returns 0: a piece would serve, but only a read that has nothing left
    // to read from storage; the library then reads the first part and asks once more, or each part in turn, one question for each (see part). lend writes the bytes of the offer that would have fitted
    // into pieces[0], with no address: 0 there, or fewer than the first offer's, and the library neither reads nor asks again. Busy: other work came onto the caller's stream
    // during a question that said it was empty: the pieces go back unused. TakenBack: the lender took them back by itself, see claim.
    // Threw: lend or back did not return, see Lender. Ending: nor will it, see Lender::ending: the question counts as answered with nothing,
    // or the pieces as not given back, and the call asks no more. The library puts off its next question after one in vain, for twice as long each
    // time, until a read of that size or a larger one has borrowed: in vain are Nothing and Unused, Busy and TakenBack among them, and a
    // question that only looked and found nothing; not Unread, nor OthersRun, which lend sets as it returns 0 for what the program's other
    // threads do, before it has looked for any memory: they need the time, or that isn't known yet, or it sees too little to gain. From
    // the second OthersRun in a row on the library waits too, the same each time. It waits whatever the lender's when is (AskAlways too);
    // only a read that would fail without memory asks all the same.
    // NotAsked with OthersRun or NoRoom: the read was short of memory, but its question was put off, after such an answer or after one in vain
    enum State : uint64_t { NotAsked = 0, Nothing = 1, Unused = 2, Used = 3, Again = 4, MayRun = 5 };
    enum Reason : uint64_t { NoReason = 0, OtherContext = 1, NotGpuMemory = 2, TooSmall = 3, NoRoom = 4, Capture = 5, SetAside = 6, NoThread = 7, Threw = 8, Off = 9, Unread = 10, Busy = 11, TakenBack = 12, OthersRun = 13, Ending = 14 };
    enum Claim : uint64_t { Untouched = 0, InUse = 1, TakenByLender = 2 };
    // When to ask: where borrowing is faster; wherever there is an offer (CPPTIFF_GPU_LEND=1); only where the read would fail without
    enum When : uint64_t { ByForecast = 0, AskAlways = 1, ElseFails = 2 };
    // The caller's: alive and in one place until the call returns, and free to serve many calls, one after another (two at once would
    // share claim and what is marked out), each of which sets what is marked out anew. size: LenderLeast is the least; one that is smaller,
    // and one without lend or back or with a kind above 3, goes as no lender and is not written to, and a read with no block goes
    // as one with no scratch. Later fields come at the end, and one
    // is read or written only where size covers it. For lend and back:
    // - A call may ask several questions, one at a time, each with no piece out: one that only looks, one more after Unread, one for
    //   each part. back comes once for each that gave pieces, for all of them, before the next. An answer that names no offer counts as
    //   pieces given (unless the question only looked): back comes, with Threw. The library resets claim before each question.
    // - lend does not wait for GPU work: it gives what is idle already, or nothing.
    // - A lender that cannot give the pieces back keeps them for good, returns, and answers 0 from then on.
    // - They run on a thread of the library's, one for the whole call, and the thread that called the library waits meanwhile: it must
    //   hold no lock that they need (in Python: the GIL is released).
    // - No exception leaves them. One of the library's own C++ runtime is caught as a last resort: nothing was given then, or the pieces
    //   count as not given back, and the reason is Threw; one of another runtime (a program with a libgcc or a C++ library of its own)
    //   ends the process. What lend had taken by then, or before its thread ended, is the lender's to give back, before it leaves: back
    //   is not called for it.
    // - They return only once nothing of the lender's will touch claim again, whatever they answer: only while pieces are out may a
    //   thread of the lender's do so. One that came later would take the next question's pieces, or write into a Lender that is gone.
    // - A GPU read or write that they make themselves waits for no other call of this library: it goes with the memory there is, or on the
    //   CPU, or fails for want of memory. They must not wait for one that another thread makes, which may wait for the read that waits for
    //   them. lend and back must call nothing of the sibling library that takes a lock or waits (cpp-zarr's for cpp-tiff's, and the other way round): it does not know their
    //   thread, and may let it wait for a call that waits, through a lender of its own, for this one.
    struct Lender {
        uint64_t size = sizeof(Lender);
        void* arg = nullptr;
        uint64_t (*lend)(void* arg, const Need* need, Piece* pieces) = nullptr;   // 0: nothing; k: offers[k-1], its pieces in pieces[0 .. 8), cleared before
        void (*back)(void* arg, uint64_t state, uint64_t reason) = nullptr;       // once if lend gave any piece, for all of them, else never
        uint64_t kind = 0;                         // 0 to 3, which allocator is asked: looks in vain pause apart
        uint64_t when = ByForecast;
        uint64_t state = NotAsked, reason = NoReason;  // out, on every return
        uint64_t ownBatches = 0, batches = 0;      // out: the parts of the read's own plan, and those whose GPU work was begun
        double askMs = 0, backMs = 0;              // out: what lend and back took
        // Whose the pieces are while they are out; each side changes it from Untouched, by compare-exchange, so that one of them wins. The
        // library makes it InUse before it does anything with them: only then does it look at their context, kind, size and alignment, and
        // pieces that will not do go back at once (Unused; OtherContext, NotGpuMemory or TooSmall). A lender that holds up the program's
        // other threads, and has done so for longer than it will, may make it TakenByLender: it then takes the pieces back at once, and
        // lets the threads go on only after that. The library, which finds that out before it has touched them, still calls back (Unused,
        // TakenBack), and goes on by its plan for a read that was lent nothing, not with the pieces' layout in memory of its own.
        // So Unused comes with claim at any of the three. back tries the same exchange first, which stops a thread of its own, and then
        // returns the pieces, unless claim was TakenByLender already: only that means that nothing is left to return
        std::atomic<uint64_t> claim{Untouched};
        // true once lend and back may never return, as their thread may sleep for good: in Python, once it ends, for a thread that asks for
        // the GIL (from 3.13.8 on; before, the thread is ended there, which the library sees by itself where that unwinds its stack, as on
        // Linux with glibc: null then). Null: the library waits for them without a limit. The thread that called the library asks it, every
        // 20 ms while lend or back runs: without the GIL, so it takes no lock, waits for nothing and calls nothing that does. After a yes
        // the call goes on without them (reason Ending), and they may still be running when it has returned, or come back later: so whoever
        // has said yes keeps this struct, and all that arg leads to, for good. They write into this struct only while ending cannot begin
        // to say yes (in Python: with the GIL held). In size 112
        bool (*ending)(void* arg) = nullptr;
    };
    enum : uint64_t { LenderLeast = 104 };   // the size of Lender without `ending`
    // (it took the first of the places below. null: as without it. See point 15)
    Lender* lender = nullptr;
    // (1: a read passed a block ends with none of the library's GPU buffers held, the idle ones freed if no other call is under way in the
    // context then. For a caller whose reads before were lent nothing and went on kept buffers. 0, as reserved says: as without it)
    uint64_t letGo = 0;
    // (1: the caller tells of all memory that its allocators give back to the device, with gpuTiffGaveBack, and only of that. Asking for it (point 9)
    // then marks nothing by itself, so that a question in vain leaves no trace: see point 12. 0: what was asked for counts as given back. A caller that sets it and
    // does not call gpuTiffGaveBack has its small reads start nvCOMP in the memory that it gave back)
    uint64_t tellsGivenBack = 0;
    // Zero, and ignored for now: room for a later release's fields, which take its place, so that a caller built with this
    // header still passes a struct as big as the library reads and writes. Each such field's zero must mean what a call
    // does today. None goes in the padding after the bools above: a caller built with this header need not zero it
    uint64_t reserved[3] = {};
};
// gpuReadTiff with GPU memory lent for its GPU buffers (scratch; nullptr: none, as the call above), and with the outputs'
// numbers of bytes (outBytes: one for each of reads, as the caller made them by a look at the files of its own, getTiffInfo's
// say): a file that another program has changed since, so that its slices need another number, is an error, before anything
// is written. nullptr, a list that ends before the read, or 0: not checked
uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threads,
                    std::string &errString, GpuTiffScratch* scratch, const std::vector<uint64_t>* outBytes = nullptr);

#endif
