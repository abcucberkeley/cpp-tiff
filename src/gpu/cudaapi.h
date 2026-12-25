// The CUDA driver API and nvCOMP, loaded when a GPU read or write first needs them (internal to the
// library, not installed): cpp-tiff builds and runs without either, and only GPU reads and writes need them. Adapted
// from cpp-zarr's (src/gpu/cudaapi.h there), in a namespace of cpp-tiff's own, since both libraries
// are often loaded into one process.
// (The driver API works in whatever context the caller's GPU memory belongs to, the one CUDA runtime
// users such as PyTorch, CuPy and MATLAB share, whatever CUDA version they use.)
#ifndef CPPTIFF_CUDAAPI_H
#define CPPTIFF_CUDAAPI_H
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <string>
#include <vector>
#ifdef __linux__
#include <link.h>
#endif

// (hidden: not exported from the library, as nothing of the GPU internals is; .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
#define GPUROOM_NAMESPACE cpptiff_gpuroom
#include "gpuroom.h"
namespace ctcuda {

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef unsigned long long CUdeviceptr;

// nvCOMP's decompression options for each of its codecs: 64 bytes, all zeros the defaults
struct NvcompOpts { int backend; int a; int b; char reserved[52]; };
static_assert(sizeof(NvcompOpts) == 64, "nvCOMP's options are 64 bytes");
struct NvcompAlignments { size_t input, output, temp; };

// The codecs nvCOMP decompresses for cpp-tiff: TIFF's zstd strips are zstd frames, and its deflate
// strips (Adobe deflate and the old deflate) zlib streams, whose deflate data nvCOMP decompresses
enum Codec { Zstd = 0, Deflate = 1, NCodecs = 2 };

struct Api {
    // driver
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDriverGetVersion)(int*);
    CUresult (*cuGetErrorString)(CUresult, const char**);
    CUresult (*cuPointerGetAttribute)(void*, int, CUdeviceptr);
    CUresult (*cuCtxGetCurrent)(CUcontext*);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*cuCtxPushCurrent)(CUcontext);
    CUresult (*cuCtxPopCurrent)(CUcontext*);
    CUresult (*cuCtxGetDevice)(CUdevice*);
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, CUstream, void**, void**);
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemGetInfo)(size_t*, size_t*);
    // (optional, null in a driver without it: a buffer's start and size, which the driver's library knows by itself)
    CUresult (*cuMemGetAddressRange)(CUdeviceptr*, size_t*, CUdeviceptr);
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int);
    CUresult (*cuMemFreeHost)(void*);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamQuery)(CUstream);
    CUresult (*cuStreamCreate)(CUstream*, unsigned int);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuEventCreate)(CUevent*, unsigned int);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (*cuDevicePrimaryCtxReset)(CUdevice);   // (for tests; null when the driver lacks it)
    CUresult (*cuDeviceGetCount)(int*);              // (null when the driver lacks it)
    CUresult (*cuModuleUnload)(CUmodule);            // (null when the driver lacks it)
    CUresult (*cuModuleGetLoadingMode)(int*);        // (null when the driver lacks it, before CUDA 11.7)
    // Stream capture (CUDA graphs; null when the driver lacks them): the calling thread's capture mode exchanged (see
    // CaptureRelaxed), and whether a stream is being captured (see checkCallerStream in gpucommon.h)
    CUresult (*cuThreadExchangeStreamCaptureMode)(int*) = nullptr;
    CUresult (*cuStreamIsCapturing)(CUstream, int*) = nullptr;
    // (optional: physical memory that is mapped nowhere, all three or none, see roomProven; and the size of the driver's print buffer, both or
    // neither, see printMemoryThere)
    CUresult (*cuMemCreate)(unsigned long long*, size_t, const void*, unsigned long long) = nullptr;
    CUresult (*cuMemRelease)(unsigned long long) = nullptr;
    CUresult (*cuMemGetAllocationGranularity)(size_t*, const void*, unsigned int) = nullptr;
    // (optional: a copy on the GPU, see gpuFreeFor)
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuCtxGetLimit)(size_t*, int) = nullptr;
    CUresult (*cuCtxSetLimit)(int, size_t) = nullptr;
    // (for tests; null when the driver lacks them: a capture begun in a mode and ended, its graph instantiated,
    // launched and destroyed)
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, void**) = nullptr;
    CUresult (*cuGraphInstantiate)(void**, void*, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(void*, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(void*) = nullptr;
    CUresult (*cuGraphDestroy)(void*) = nullptr;
    // The driver's virtual memory calls, for the room around the decoded strips (gpuroom.h; null when the driver lacks them: no such room then)
    cpptiff_gpuroom::Calls room;
    // nvCOMP, per codec (null for one the loaded nvCOMP does not have)
    int (*decompressAsync[NCodecs])(const void* const*, const size_t*, const size_t*, size_t*, size_t, void*, size_t,
                                    void* const*, NvcompOpts, int*, void*);
    // (nvCOMP 6: ...GetTempSize, which takes a stream; nvCOMP 5: ...GetTempSizeAsync, which does not)
    int (*tempSize6[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t, void*);
    int (*tempSize5[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t);
    int (*alignments[NCodecs])(NvcompOpts, NvcompAlignments*);
    // nvCOMP's compression (GPU writes), per codec (null for one the loaded nvCOMP does not compress)
    int (*compressAsync[NCodecs])(const void* const*, const size_t*, size_t, size_t, void*, size_t, void* const*, size_t*,
                                  NvcompOpts, int*, void*);
    // (nvCOMP 6: ...CompressGetTempSize, which takes a stream; nvCOMP 5: ...CompressGetTempSizeAsync)
    int (*compTempSize6[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t, void*);
    int (*compTempSize5[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t);
    int (*compMaxOutput[NCodecs])(size_t, NvcompOpts, size_t*);
    int (*compAlignments[NCodecs])(NvcompOpts, NvcompAlignments*);
    int nvcompMajor = 0;
    uint32_t nvcompNumber = 0;                       // (its version as it reports it: 6000 for 6.0.0)
    uint64_t nvcompBuild = 0;                        // (which build of it: the first 8 bytes of its GNU build id; 0: none)
    // (the CUDA runtime version nvCOMP was built for, nvcompGetProperties': 12090 for 12.9, 13040 for 13.4; 0 when it
    // did not say)
    uint32_t nvcompCudaVersion = 0;
    // (the driver's CUDA version, cuDriverGetVersion's: 12080 for CUDA 12.8; 0 when it did not say)
    int driverVersion = 0;
    std::string nvcompPath, nvcompVersion;
};

// The calling thread's stream capture mode set to relaxed (CU_STREAM_CAPTURE_MODE_RELAXED) for the life of the object,
// and set back after it: every thread of the library that makes CUDA calls has one around them (GPU reads and writes,
// on the calling thread or, in a child made by fork(), on the thread they are handed to, and the wait for the
// per-thread default stream before that hand-off; gpuReleaseTiffBuffers, gpuReadTiffAvailable, gpuTiffNvcompVersion;
// nvCOMP's first load, on whichever thread asks first). While another thread captures a stream into a CUDA graph in
// global mode, which is CUDA's default and PyTorch's (torch.cuda.graph), a thread in the default mode is refused the
// calls the driver holds potentially unsafe beside a capture (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED from cuMemAlloc,
// cuMemFree, cuMemHostAlloc, cuMemFreeHost, cuEventQuery, cuEventSynchronize, cuStreamQuery, cuStreamSynchronize),
// and each refusal invalidates that capture; a thread whose own capture is open is refused them too (global and
// thread-local modes). In relaxed mode they run: the library's work is on streams of its own, which nobody captures,
// and none of it belongs in the caller's graph. What CUDA forbids in every mode is checked for before anything is
// queued (checkCallerStream in gpucommon.h). (A null, or a driver without the function: nothing is changed.)
struct CaptureRelaxed {
    explicit CaptureRelaxed(const Api* api);
    ~CaptureRelaxed();
    CaptureRelaxed(const CaptureRelaxed&) = delete;
    CaptureRelaxed& operator=(const CaptureRelaxed&) = delete;
private:
    const Api* a;
    int was = 0;
    bool set = false;
};

// The loaded driver API, or nullptr with the reason in why (no NVIDIA driver, or a child made by fork() after
// the parent had loaded it, where CUDA cannot be used). Loads once. nvCOMP is not loaded here (see nvcomp): its
// functions in the Api are null until nvcomp has returned true.
const Api* api(std::string* why);

// The API if a GPU read or write has loaded it, without loading it (nullptr in a child made by fork() after
// the parent loaded it)
const Api* apiIfLoaded();
// Whether the driver table was loaded by this process: false when none was loaded yet, and in a child made by fork()
// after its parent loaded it (getpid against the loader's, no lock: as api() and apiIfLoaded() tell a child from its
// parent); on Windows, which has no fork(), always true
bool driverOfThisProcess();
// apiIfLoaded() without its lock: for gpuTiffSetAsideOn and the two that Python calls with its GIL held
// (gpuTiffRelaxCaptureMode, gpuTiffRestoreCaptureMode), which must not wait behind another thread's first load of nvCOMP,
// made under that lock
const Api* apiLoadedHere();
// (for heldLocks: the lock under which the driver and nvCOMP are loaded)
std::mutex &loadLock();

// Whether nvCOMP (version 5 or 6) is loaded into a, loading it the first time it is asked for, when a GPU read
// has zstd or deflate strips to decompress or a GPU write zstd strips to compress; why: the reason when not.
// Only after it has returned true are a's nvCOMP functions set.
bool nvcomp(const Api* a, std::string* why);

// The first 8 bytes, as one number, of the GNU build id of the loaded object (a library or the program) that holds fn: what
// tells two builds of one version of nvCOMP apart. Read from its notes in memory; 0: it has none, or not on Linux
uint64_t buildOf(const void* fn);
#ifdef __linux__
// (the same from an object's program headers and the address it is loaded at)
uint64_t buildIdIn(uintptr_t addr, const ElfW(Phdr)* ph, size_t n);
#endif

// Whether nvCOMP is loaded, loading nothing
bool nvcompLoaded();

// Where to load nvCOMP from (a libnvcomp file), before it is first loaded: bindings that know where a
// pip-installed nvCOMP is (the nvidia-libnvcomp-cu12 package) set it. Otherwise CPPTIFF_NVCOMP_LIBRARY,
// then the system's library path.
void setNvcompLibrary(const std::string &path);

// Whether a driver error ends its context for good, so that nothing in the process can use the GPU any more
bool endsContext(CUresult r);

// What errorText says behind the text of such an error
extern const char* const contextEndedText;

// A driver error's text, with contextEndedText behind it where endsContext(r)
std::string errorText(const Api* a, CUresult r);

// Whether this process is a child made by fork() (Linux; false elsewhere)
bool inForkChild();

// What to say when CUDA fails with r, as it fails with CUDA_ERROR_NOT_INITIALIZED (3) in a child made by fork()
// after the parent used CUDA: that, in such a child, and the driver's error otherwise
std::string cudaUnusable(const Api* a, CUresult r);

}  // namespace ctcuda
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#endif
