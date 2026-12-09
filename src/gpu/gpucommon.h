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
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPending sees it ended)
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
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPending sees it ended)
    CUstream lostAlsoOn = nullptr;   // (set aside for another slot's work, on that slot's stream, which uses its buffers)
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
    CUfunction unpredict = nullptr, check = nullptr, lzw = nullptr, adler = nullptr;
    CUfunction gatherF[4] = {nullptr, nullptr, nullptr, nullptr};   // (GPU writes)
    CUfunction scan = nullptr, pack = nullptr;
    int sms = 1;
    NvcompAlignments align[NCodecs];   // (nvCOMP's, set once nvCOMP is loaded: alignsSet)
    bool alignsSet = false;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<WriteSlot>> writeSlots;
};

// The context's kernels and buffers (loading its kernels the first time, and again after the context was reset); c
// must be current
Ctx& context(const Api* a, CUcontext c);

// nvCOMP's alignments in c, once nvCOMP is loaded (nvcomp)
void setAlignments(const Api* a, Ctx &c);

// Frees the buffers of every context's slots that no read or write is using (gpuReleaseTiffBuffers); frees nothing, and
// returns at once, while the work of a slot set aside is still running in any context (a free could wait for it)
void releaseBuffers(const Api* a);

// Whether GPU work of an earlier call that timed out (a slot set aside) is still queued or running in c: such a call's
// slots whose work has ended (their streams idle) are put back to use first. Waits for nothing (cuStreamQuery).
bool lostWorkPending(const Api* a, Ctx &c);

// The error of a call made while lostWorkPending
extern const char* const lostWorkText;

// A slot of the context, free until given back
Slot& takeSlot(Ctx &c);
void giveSlot(Ctx &c, Slot &s);
WriteSlot& takeWriteSlot(Ctx &c);
void giveWriteSlot(Ctx &c, WriteSlot &s);

// Waits for the GPU's work up to ev, failing after timeout seconds (0: no limit) with timeoutText; with after, the
// clock starts once after has completed (the caller's work queued before the call: only the call's own work is timed).
// what: "read" or "write".
void waitFor(const Api* a, CUevent ev, double timeout, const char* what, CUevent after = nullptr);

// The error of a read or write ("read", "write") whose GPU work did not finish within timeout seconds: it starts with
// "the GPU did not finish this <what> within CPPTIFF_GPU_TIMEOUT (<timeout> s); its work may still write into out" (a
// write: "read the data")
std::string timeoutText(const char* what, double timeout);

// The error of a read or write whose wait for its GPU work ended in a CUDA error (cudaError) rather than the clock:
// "could not confirm that the GPU finished this <what> (<error>); its work may still write into out" (a write: "read
// the data"). Callers match either on "its work may still write into out" or "its work may still read the data".
std::string unconfirmedText(const char* what, const std::string &cudaError);

// Whether message says that a call's GPU work may still run (timeoutText, unconfirmedText)
bool saysWorkMayRun(const std::string &message);

// The seconds a GPU read or write waits for the GPU before it fails: CPPTIFF_GPU_TIMEOUT (0: no limit), or dflt when it
// is unset or empty, and also, with a warning, when it is not a number of seconds of 0 or more
double gpuTimeout(double dflt);

// Launches f on a grid of gx x gy blocks of bx x by threads on stream s
void launch(const Api* a, CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, CUstream s, void** args);

// The environment variable name as a whole number of at most most (dflt when unset or empty, and also, with a warning,
// when it is not a whole number of 0 or more; most when it is more)
uint64_t envNumber(const char* name, uint64_t dflt, uint64_t most = ~0ull);

// GPU memory of at least need bytes in p (have of them), its contents not kept
void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need);

// Pinned host memory of at least need bytes in p (have of them), its contents not kept
void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need);

// The CUDA context GPU memory belongs to: the one it was allocated in, or for memory that belongs to none
// (CUDA's virtual memory API or a stream-ordered pool, as PyTorch's expandable segments and CuPy's async pool
// are) its device's primary context, the one the CUDA runtime uses
CUcontext memoryContext(const Api* a, const void* p);

// Throws Fail unless p is GPU memory (device or managed): "<what> is not GPU memory", or, when CUDA cannot be used, why
// (as in a child made by fork() after the parent used CUDA: cudaUnusable)
void requireGpuMemory(const Api* a, const void* p, const std::string &what);

// The stream a call handed to another thread (the child's thread for parallel regions, see forksafety.h) runs its GPU
// work after: the caller's, but for the per-thread default stream (handle 2, CU_STREAM_PER_THREAD), which on another
// thread is that thread's: there the caller's per-thread stream is waited for first, and the call orders its work after
// the legacy default stream (nullptr) instead. The call is done when it returns, so work the caller queues after it
// stays after it.
void* streamForHandOff(void* stream);

// Prints, once in a process, that nvCOMP is not available (why) and that GPU reads and writes decode and encode zstd and
// deflate strips on the CPU instead: called when a read or write does so for that reason only
void noteNoNvcomp(const std::string &why);

// For tests (CPPTIFF_GPU_TEST_FAIL=<where>:<n>): throws Fail at the nth time (from 0) a read or write passes where
// (a GPU read's "part": after queuing part n's GPU work, before its event)
void testFailure(const char* where, uint64_t n);
// Whether CPPTIFF_GPU_TEST_FAIL is <where>:<n> (for tests: "writetimeout:n", a write's part n timing out)
bool testHook(const char* where, uint64_t n);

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
