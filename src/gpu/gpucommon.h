// What GPU reads and writes (gpureadtiff.cpp, gpuwritetiff.cpp) need of the GPU beyond the driver API: each
// CUDA context's kernels and reusable buffers, and the context GPU memory belongs to. Internal to the library
// (not installed); adapted from cpp-zarr's src/gpu/gpucommon.h.
#ifndef CPPTIFF_GPUCOMMON_H
#define CPPTIFF_GPUCOMMON_H
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "cudaapi.h"

// (hidden: not exported from the library, as nothing of the GPU internals is; .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
namespace ctcuda {

struct Fail : std::runtime_error { using std::runtime_error::runtime_error; };

// Throws Fail (what: the driver's error) unless r is 0
void ck(const Api* a, CUresult r, const char* what);

// A part of a GPU read's reusable buffers
struct Slot {
    bool busy = false;
    bool lost = false;               // (its GPU work never finished: its buffers are never reused)
    uint8_t* host = nullptr;         // pinned staging: stored bytes, units decoded on the host, tables
    size_t hostBytes = 0;
    uint8_t* small = nullptr;        // pinned: the decompression check's results
    CUdeviceptr comp = 0, dec = 0, temp = 0, work = 0;   // the staging's copy, nvCOMP's output and temporary memory, statuses
    size_t compBytes = 0, decBytes = 0, tempBytes = 0, workBytes = 0;
    CUevent done = nullptr;          // recorded after the part's GPU work
    CUstream stream = nullptr;       // its parts' GPU work: the copy, the decompression, the kernels (two slots' parts overlap)
};

// A part of a GPU write's reusable buffers
struct WriteSlot {
    bool busy = false;
    bool lost = false;               // (its GPU work never finished: its buffers are never reused)
    CUdeviceptr in = 0, out = 0, temp = 0, work = 0, packed = 0;   // gathered strips, nvCOMP's output and temporary
    size_t inBytes = 0, outBytes = 0, tempBytes = 0, workBytes = 0, packedBytes = 0;   // memory, tables, packed output
    uint8_t* host = nullptr;         // pinned: the part's strips as they go to the file (compressed or not)
    size_t hostBytes = 0;
    uint8_t* tab = nullptr;          // pinned: the tables copied to the GPU
    size_t tabBytes = 0;
    uint8_t* res = nullptr;          // pinned: compressed sizes, offsets and statuses copied back
    size_t resBytes = 0;
    uint8_t* enc = nullptr;          // strips compressed on the host (malloc'ed, touched only as far as they go)
    size_t encBytes = 0;
    CUevent done = nullptr;          // recorded after the part's GPU work (and its copy back)
    CUevent sharedDone = nullptr;    // recorded once the part is done with the buffers a write's parts share (see gpuwritetiff.cpp)
    CUstream stream = nullptr;
    ~WriteSlot(){ std::free(enc); }
};

// The kernels and reusable buffers of one CUDA context
struct Ctx {
    CUcontext ctx = nullptr;
    // A small allocation and its buffer ID: once the context is reset (MATLAB's reset(gpuDevice), cudaDeviceReset) or
    // destroyed, the allocation is gone or another's, and the kernels and buffers here with it (see context)
    CUdeviceptr sentinel = 0;
    unsigned long long sentinelId = 0;
    bool stale = false;
    CUmodule mod = nullptr;
    CUfunction placeC[4] = {nullptr, nullptr, nullptr, nullptr};   // (by element size: 1, 2, 4, 8 bytes)
    CUfunction placeF[4] = {nullptr, nullptr, nullptr, nullptr};
    CUfunction unpredict = nullptr, check = nullptr, lzw = nullptr;
    CUfunction gatherF[4] = {nullptr, nullptr, nullptr, nullptr};   // (GPU writes)
    CUfunction scan = nullptr, pack = nullptr;
    int sms = 1;
    NvcompAlignments align[NCodecs];
    std::mutex m;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<WriteSlot>> writeSlots;
};

// The context's kernels and buffers (loading its kernels the first time, and again after the context was reset); c
// must be current
Ctx& context(const Api* a, CUcontext c);

// Frees the buffers of every context's slots that no read or write is using (gpuReleaseBuffers)
void releaseBuffers(const Api* a);

// A slot of the context, free until given back
Slot& takeSlot(Ctx &c);
void giveSlot(Ctx &c, Slot &s);
WriteSlot& takeWriteSlot(Ctx &c);
void giveWriteSlot(Ctx &c, WriteSlot &s);

// Waits for the GPU's work up to ev, failing after timeout seconds (0: no limit)
void waitFor(const Api* a, CUevent ev, double timeout, const char* what);

// Launches f on a grid of gx x gy blocks of bx x by threads on stream s
void launch(const Api* a, CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, CUstream s, void** args);

// The environment variable name as a number (dflt when unset, empty or negative)
uint64_t envNumber(const char* name, uint64_t dflt);

// GPU memory of at least need bytes in p (have of them), its contents not kept
void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need);

// Pinned host memory of at least need bytes in p (have of them), its contents not kept
void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need);

// The CUDA context GPU memory belongs to: the one it was allocated in, or for memory that belongs to none
// (CUDA's virtual memory API or a stream-ordered pool, as PyTorch's expandable segments and CuPy's async pool
// are) its device's primary context, the one the CUDA runtime uses
CUcontext memoryContext(const Api* a, const void* p);

// Whether p is GPU memory (device or managed)
bool isGpuMemory(const Api* a, const void* p);

// c current on this thread for the scope's life
struct CtxScope {
    const Api* a;
    bool pushed = false;
    CtxScope(const Api* api, CUcontext c) : a(api){ pushed = a->cuCtxPushCurrent(c) == 0; }
    ~CtxScope(){ if(pushed){ CUcontext was = nullptr; a->cuCtxPopCurrent(&was); } }
    CtxScope(const CtxScope&) = delete;
    CtxScope& operator=(const CtxScope&) = delete;
};

inline uint64_t alignUp(uint64_t n, uint64_t a){ return a > 1 ? (n + a - 1)/a*a : n; }

}  // namespace ctcuda
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#endif
