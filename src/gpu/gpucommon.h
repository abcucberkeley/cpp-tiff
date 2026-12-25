// What GPU reads and writes (gpureadtiff.cpp, gpuwritetiff.cpp) need of the GPU beyond the driver API: each
// CUDA context's kernels and reusable buffers, and the context GPU memory belongs to. Internal to the library
// (not installed); adapted from cpp-zarr's src/gpu/gpucommon.h.
#ifndef CPPTIFF_GPUCOMMON_H
#define CPPTIFF_GPUCOMMON_H
#include <algorithm>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "cudaapi.h"
#include "lendkept.h"
#include "../gpureadtiff.h"
#if defined(__linux__) && defined(__GLIBCXX__)
#include <cxxabi.h>
// Rethrows glibc's forced unwinding (pthread_cancel, pthread_exit) ahead of a catch(...), which must not swallow it
#define CPPTIFF_RETHROW_FORCED_UNWIND catch(abi::__forced_unwind&){ throw; }
#else
#define CPPTIFF_RETHROW_FORCED_UNWIND
#endif

// (hidden: not exported from the library, as nothing of the GPU internals is; .github/scripts/check_exports.sh)
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
namespace ctcuda {

struct Fail : std::runtime_error { using std::runtime_error::runtime_error; };

// A failure of the GPU path itself (see CPPTIFF_GPU_ERROR_PREFIX): its message starts with the prefix
inline std::string gpuText(const std::string &m){ return CPPTIFF_GPU_ERROR_PREFIX+m; }
inline bool isGpuText(const std::string &m){ return m.rfind(CPPTIFF_GPU_ERROR_PREFIX, 0) == 0; }
struct GpuFail : Fail { explicit GpuFail(const std::string &m) : Fail(gpuText(m)){} };
// A kernel, ours or a started nvCOMP's, that found no GPU memory to run in: the memory the driver keeps for the context's
// kernels was let go and taken (see Ctx::roomM). The call takes it back and queues the part once more (kernelsBack)
struct NoKernelMemory : GpuFail { using GpuFail::GpuFail; };
// Pinned host memory that the driver has none of to give (growPinnedLater)
struct NoPinnedMemory : GpuFail { using GpuFail::GpuFail; };
// A start of nvCOMP's that failed for good in its context (nvStartRetry)
struct NvStartFailed : GpuFail { using GpuFail::GpuFail; };

// Throws GpuFail (what: the driver's error) unless r is 0. ckKernel: for what the driver runs as a kernel (a launch, a
// memset): NoKernelMemory where it found no GPU memory to run in
void ck(const Api* a, CUresult r, const char* what);
void ckKernel(const Api* a, CUresult r, const char* what);

// What nvCOMP writes about each strip of a part, its status and the bytes it made, all set to 0xFF on s before nvCOMP is
// asked. Were it to return 0 though its work did not run (not seen: a launch of its that found no GPU memory has come back
// as an error), the reports of the part before, in the same buffer, would pass for this one's, and that part's data with
// them. No status of nvCOMP's is nvNoReport, and no strip has nvNoSize bytes
constexpr int nvNoReport = -1;
constexpr uint64_t nvNoSize = ~(uint64_t)0;
void clearNvReports(const Api* a, CUdeviceptr at, size_t bytes, CUstream s);
// Why a strip that nvCOMP compressed into room for most bytes cannot be used, from what it reported (empty: it can)
std::string nvReportWhy(int status, uint64_t bytes, uint64_t most);
// Said once in a process: a read whose strips nvCOMP left with no report (nvNoReport), read again on the CPU
void noteNoReport();
// (the most room between the strips and the end mark of a part planned by the count of their temporary memory, see tempAsk in gpureadtiff.cpp)
const uint64_t reserveMost = (uint64_t)4 << 20;
// (nvCOMP's output is checked before it is used: kernels.cu's ct_mark and ct_check)
// (endGap: the least room between a part's strips and the end mark, since nvCOMP's output is checked before it is used)
const uint64_t markBytes = 16, endGap = (uint64_t)1 << 20;
// (the room in front of the decoded strips of a part with zstd strips, in a buffer of the library's own and in lent memory, by the biggest of them, of most bytes)
inline uint64_t frontGap(const uint64_t /*most*/){ return (uint64_t)1 << 20; }
void markKeys(uint64_t &a, uint64_t &b);
// What a read's error ends with where that check failed
const char* const startAnewText = "Don't rely on what this process holds on the GPU any more: start a new process.";

// A part of a GPU read's reusable buffers
struct Slot {
    bool busy = false;
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPendingLocked sees it ended)
    bool dead = false;               // (its stream could not be queried, or its context was reset: never used again)
    bool neverSeen = false;          // (set aside, and its work not seen to end since: its buffer with room stays for good where the context is then reset, see letGoStale)
    uint8_t* host = nullptr;         // pinned staging: stored bytes, units decoded on the host, tables
    size_t hostBytes = 0;
    bool hostGrown = false;          // (host last grown by a read's part that decodes units on the host: see freeOrKeep)
    uint8_t* small = nullptr;        // pinned: the decompression check's results
    CUdeviceptr comp = 0, dec = 0, temp = 0, work = 0;   // the staging's copy, nvCOMP's output and temporary memory, statuses
    size_t compBytes = 0, decBytes = 0, tempBytes = 0, workBytes = 0;
    CUevent done = nullptr;          // recorded after the part's GPU work
    CUstream stream = nullptr;       // its parts' GPU work: the copy, the decompression, the kernels (two slots' parts overlap)
    CUevent copied = nullptr;        // recorded after the last copy from host, where a read's parts go through it in pieces
    // (its stream has something beside a part, and no event recorded behind it: see CallSlots. Set and taken back by the
    // call that holds the slot; read also by a call that frees while that one waits for its turn)
    std::atomic<bool> beside{false};
};

// A part of a GPU write's reusable buffers
struct WriteSlot {
    bool busy = false;
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPendingLocked sees it ended)
    bool dead = false;               // (as Slot's)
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
    // (its stream has something beside a part, and no event recorded behind it: see CallSlots. Set and taken back by the
    // call that holds the slot; read also by a call that frees while that one waits for its turn)
    std::atomic<bool> beside{false};
    // (its GPU buffers are the ones a write lent GPU memory that got no block made there: set by such a write, before
    // it makes them, where both its slots hold no GPU buffers or only buffers left so, the context is not marked "cannot
    // tell" and its parts are not cut below writeSeatParts; it stays until the slot's buffers are let go (dropDevice,
    // gpuReleaseTiffBuffers), also when a write of another kind takes the slot and grows them. They serve the writes
    // like it that come before a call ends alone, and go then, with the buffers kept for later (freeOrKeep); set by the
    // write that holds the slot, read under the context's lock once it is given back)
    bool lentOwn = false;
    // (its pinned staging has held a part as it is, for the host to compress or to write, and so is as large as such a
    // part, where the staging of a part the GPU compressed holds only its packed strips: set by the write that holds
    // the slot as it stages such a part, read under the context's lock once the slot is given back, cleared when the
    // slot's buffers are freed. A write that holds a block and compresses on the GPU leaves such slots to the writes
    // that stage their parts as they are, see takeWriteSlot's stage0)
    bool rawStaging = false;
    // (its staging last held the packed strips of a write lent memory that got no block and made its GPU buffers in
    // this slot and its pair, WriteSlot::lentOwn: set by that write as it stages them (growWriteStaging), kept when
    // those buffers go as a call ends alone (dropDevice), cleared when the slot stages a part as it is and when its
    // buffers are freed; read under the context's lock once the slot is given back. The next write like it takes the
    // pair first and makes its buffers there again, and a write that holds a block leaves the pair to it: see
    // takeWriteSlot's seats)
    bool seatStaging = false;
    // (the place it had in the write that last took it, its second slot or its first, and the other slot of that write:
    // set as it is taken, under the context's lock (takeWriteSlot). A write's first slot holds its pinned staging and its
    // host compression buffers, and the GPU buffers its parts share; its second slot only what its odd parts need, nothing
    // at all for a write of one part)
    bool second = false;
    WriteSlot* mate = nullptr;
    ~WriteSlot(){ std::free(enc); }
};

// (6 ms: the elapsed time of following strips after which their buffer gets room, see roomAround; about what making it takes on the slowest GPU)
constexpr uint64_t roomDueNs = 6000000;
// The kernels and reusable buffers of one CUDA context
struct Ctx {
    CUcontext ctx = nullptr;
    // (the driver's functions it was set up with: for asking it later whether its set-aside work has ended, see
    // setAsideAnywhere)
    const Api* api = nullptr;
    // A small allocation and its buffer ID: once the context is reset (MATLAB's reset(gpuDevice), cudaDeviceReset) or
    // destroyed, the allocation is gone or another's, and the kernels and buffers here with it (see context)
    CUdeviceptr sentinel = 0;
    unsigned long long sentinelId = 0;
    // (the sentinel's allocation where the driver cannot tell a buffer's ID: no sentinel then, a reset goes unseen; the
    // 256 bytes kept, never freed, as a free could wait behind GPU work that never ends)
    CUdeviceptr unusedSentinel = 0;
    // (atomic: markCannotTell reads it with no lock)
    std::atomic<bool> stale{false};
    // The device's ordinal (gpuTiffSetAsideOn), and whether a call here ended saying its work may still run with no slot
    // set aside (cannot tell: the query says -1 for the device until the context is found reset or destroyed)
    // (set and read with no lock: see markCannotTell; it counts as work set aside for the context's frees, see setAsideIn)
    int device = -1;
    std::atomic<bool> cannotTell{false};
    CUmodule mod = nullptr;
    CUfunction placeC[4] = {nullptr, nullptr, nullptr, nullptr};   // (by element size: 1, 2, 4, 8 bytes)
    CUfunction placeF[4] = {nullptr, nullptr, nullptr, nullptr};
    CUfunction unpredict = nullptr, check = nullptr, mark = nullptr, lzw = nullptr, adler = nullptr;
    CUfunction gatherF[4] = {nullptr, nullptr, nullptr, nullptr};   // (GPU writes)
    CUfunction scan = nullptr, pack = nullptr;
    int sms = 1;
    int cc = 0;                      // (its device's compute capability, major * 10 + minor; 0 when not known)
    int dev = 0;                     // (its device's number)
    // (whether the driver loads a module's kernels all at once, as with CUDA_MODULE_LOADING=EAGER and in drivers before
    // 535, rather than each at its first use: the first of nvCOMP's codecs to start then loads the kernels of all)
    bool eager = false;
    NvcompAlignments align[NCodecs];   // (nvCOMP's, set once nvCOMP is loaded: alignsSet)
    bool alignsSet = false;
    // (its slots, taken, given back and set aside under it; held by the frees at a call's end, see freeOrKeep)
    std::mutex m;
    // (the turn to make a read's buffers, under m, see MakeTurn: the bytes the read that has it makes (0: nobody has it), the
    // reads that wait for it, and what wakes them: the turn, or a slot, given back)
    uint64_t making = 0;
    int makeWaits = 0;
    std::condition_variable makeCv;
    // (its slots set aside, changed under m: what holds this context's calls and frees back while that work may still
    // run, and no other context's (see context, freesNow, releaseBuffers). A context with none is not asked, nor its
    // lock taken, by the check every call in it makes first, which another call's frees under m would otherwise hold up)
    std::atomic<int> lostCount{0};
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<WriteSlot>> writeSlots;
    // (what ZstdPlace counts, under m: the zstd writes that hold lent memory for nvCOMP's compressor now, one that took an
    // offer among them, its block idle meanwhile; how many did when a write was last refused that memory, the GPU full;
    // those the host compresses now, refused or by an offer, and those of them by an offer; the most refused ones there at
    // once since the GPU was last free of such writes; the offers that stand; and whether a write was passed over)
    int zstdHeld = 0, zstdFull = 0, zstdOnHost = 0, zstdByOffer = 0, mostRefused = 0, hostOffers = 0;
    bool passedOver = false;
    // (buffers calls outgrew while a slot of this context was set aside or another call was under way in it, GPU and
    // pinned host memory: freed once neither is so, see freeOrKeep)
    std::vector<uint64_t> laterDev, laterHost;
    // (those with room around them, see roomAround, whose work had not ended when they were to be freed)
    std::vector<uint64_t> laterRooms;
    // The room around the decoded strips of zstd in this context's slots (see roomAround): the time that strips which room would have served took to follow, reckoned, since
    // room was last made or refused; after how much it is due; which length they needed (roomLengthFor; 0: none); whether one was made, the first of them
    // while no other call waits for it, and a stream of its own to check that one on
    std::atomic<uint64_t> followedNs{0}, roomDue{roomDueNs};
    std::atomic<int> roomWant{0};
    std::atomic<bool> roomTried{false}, roomTrying{false};
    CUstream roomStream = nullptr;
    std::atomic<uint64_t> roomTook{0};       // (ns that the last try or making took, for roomNow)
    // The GPU reads and writes under way in this context (CallInFlight::enter); those of them that wait for the others'
    // end for want of GPU memory, and the lock of the one that then goes on (RoomTurn); and the calls that wait for
    // room and have not yet tried again (the entry gate: roomWantedNow). Per context, since a free waits for the GPU
    // work of its own context only: calls in other contexts neither hold this context's frees back nor wait at its gate.
    std::atomic<int> callsInFlight{0}, callsWaiting{0}, roomWanted{0};
    std::mutex roomTurnM;
    // The GPU's free memory as cuMemGetInfo last reported it to the library in this context (0: none kept), which calls
    // size their parts by (see askFreeMemory): asked when a call allocates or frees, not by a call whose kept buffers
    // are big enough, since the query waits behind other processes' driver calls on any GPU of the machine. memM
    // orders the queries and their stores (a leaf lock, held only around the query: never with m or the contexts'
    // lock); a call that only reads the figure takes no lock.
    // (memOwn: since that answer the library itself took or let go GPU memory in c, its buffers or nvCOMP's start: see
    // nvOnGivenBack)
    std::atomic<uint64_t> freeKnown{0};
    std::atomic<bool> memOwn{false};
    // What the last part of a zstd write that the GPU compressed here packed to, in 1024ths of its bytes and rounded up (0:
    // none yet), as the next part is taken to: see stageAhead
    std::atomic<uint64_t> packedShare{0};
    std::mutex memM;
    // (the queries begun, and the last one's answer, stored under memM and kept when the figure is forgotten: see askFreeMemory,
    // freeMemoryLast)
    std::atomic<uint64_t> freeBegun{0};
    std::atomic<uint64_t> freeAnswer{0};
    // (the GPU's whole memory, as the driver said it with that answer, 0 before the first: see couldBeFewer)
    std::atomic<uint64_t> memTotal{0};
    // nvCOMP's start in this context: its zstd and deflate decompressors and its zstd compressor (NvNotUsed: not used
    // here yet; NvStarted; NvCannotStart). At a context's first decompression or compression there the driver enlarges
    // the context's kernel memory: 2 MiB for any first use, and for zstd's decompressor 0.445 MiB a multiprocessor
    // more (36 MiB of a TITAN V's 38 on its 80, 48 of an A100's 50 on its 108; nothing where other kernels of the
    // context had enlarged it already, which the driver does not tell). A first use that finds no room for it fails
    // (status 1000) and keeps failing so for that codec in that context for the rest of the process, memory free or
    // not: nvCOMP keeps the failed start in its own state (another context, and a second image of its library in the
    // same context, work; nvCOMP 6.0 and 6.1 on a TITAN V, 5.3 and 6.1 on an A100). So a context's first use is
    // made only with nvStartNeed free beyond the call's buffers (nvStartExtra: a call that finds less is short of GPU
    // memory like any other, and nvCOMP is left to start later), under the context's room lock and, for zstd's
    // decompressor where memory is short, with that memory taken by a module of our own first (roomM, startRoom); and a
    // start that fails all the same is remembered here (nvStartRetry): that call and the later ones in this context do
    // without that part of nvCOMP, as where nvCOMP is not installed. A first use also waits, inside nvCOMP and outside
    // CPPTIFF_GPU_TIMEOUT, for the GPU work under way in its context.
    std::atomic<int> nvZstd{0}, nvDeflate{0}, nvComp{0};
    // (one first use at a time of each of them, see NvStartGuard: zstd's decompressor, deflate's, the compressor)
    std::mutex nvStartM[3];
    // The room lock (RoomLock): one call at a time in a context asks what GPU memory is free and takes it (reserveDevice,
    // growDeviceLater), or starts a part of nvCOMP there (from the check of its room to nvCOMP's return). Asked and taken
    // with no such lock, a start's room was free at its check and gone by the time the driver wanted it, taken by the
    // other first calls of the process (the start takes 17 to 22 ms alone and up to 230 beside them): with 250 to 500 MiB
    // free on a TITAN V, a new process whose 8 threads each read a zstd file lost at least one read in half the runs.
    // And the driver keeps memory for a context's kernels (250 MiB on a TITAN V, 338 on an A100), which nvCOMP's zstd
    // decompressor makes it enlarge: an enlargement that fails lets go of all of it, other calls find it free and take
    // it, and until as much is free again no kernel of the context runs (cuLaunchKernel: out of memory). kernelsHere
    // takes it back, where it can, before a call takes memory; the start's enlargement is made by a module of our own
    // (startRoom).
    // Order: a call may hold NvStartGuard's locks and its turn (RoomTurn) as it takes this one, never a context's lock
    // (m) or the contexts' lock; under it only memM is taken, nothing is freed, no other call and no Python is waited
    // for, and the GPU only as nvCOMP's start itself waits: the driver enlarges the kernels' memory once the context's
    // GPU work under way has ended, 5.3 s beside a kernel of 5 s, and holds up every cuMemAlloc of the context meanwhile,
    // with this lock or without. So the wait for it has a limit (gateSeconds: CPPTIFF_GPU_TIMEOUT, else 30 s), after
    // which a call goes on without it
    std::mutex roomM;
    // (under roomM: the module whose load took the memory of zstd's start, kept for the context's life, and whether that
    // was tried: StartNotTaken, StartTaken, or StartOther where its load did not take that memory (other kernels had made
    // the room already, or a driver on which it does nothing) or the driver refused it for another reason than memory:
    // nvCOMP's own start takes it then, as before)
    CUmodule startModule = nullptr;
    std::atomic<int> startMemory{0};
    // (StartFree: a kernel that prints has run here, so the driver has that memory, see printMemoryThere. startRefused: the module's load was
    // refused: not tried again in this context. noSign: the driver refused memory to it, to our kernels or to nvCOMP's start: it can have let go
    // of that memory, which the sign wouldn't tell: not asked any more here, and the memory counted, see memoryRefused)
    std::atomic<bool> startRefused{false}, noSign{false};
    // By codec, for the reads after a start that the count in full would not have made (see SmallerStart): what they count beside their parts
    // (startMark; 0: nothing), as if nvCOMP had not started, until as much is free (startMarkUntil) as that count would have needed for the
    // read that started it
    // (startMarkLeast: the least that a read of that codec since needs beside its output, its buffers not counted as there: one of them for which there
    // was room beside the count in full would have started nvCOMP by that count)
    std::atomic<uint64_t> startMark[NCodecs]{}, startMarkUntil[NCodecs]{}, startMarkLeast[NCodecs]{};
    // (after a start that a read made only so that later ones can borrow, see startToLend, startMark is what a read that is lent nothing counts so till one of them
    // would have started nvCOMP with CPPTIFF_GPU_LEND=0, whatever is free: LendKept::onTrial. mostOwn: the most GPU memory a read has taken for buffers of its own; startWork:
    // memory for the first strips that such a start decodes, kept until a read ends that would have started it: a free waits for the program's work)
    std::atomic<uint64_t> mostOwn{0};
    std::atomic<CUdeviceptr> startWork{0};
    // The short second (nvShortNow, nvShortFor): until this steady-clock time (nanoseconds), a codec not started here is
    // taken as short of GPU memory for its start without asking the driver, its work done on the CPU (a strict call
    // fails); and the need and free memory last seen short, for the reason given
    std::atomic<int64_t> nvShortUntil{0};
    std::atomic<uint64_t> nvShortNeed{0}, nvShortFree{0};
    // The same for reads whose strips decode to nvBesideBytes or more, after one of that size found the start's room here
    // but not its buffers' beside it (nvBesideNow, nvBesideFor): its need in all, the start's part of it, the free memory
    std::atomic<int64_t> nvBesideUntil{0};
    std::atomic<uint64_t> nvBesideBytes{0}, nvBesideNeed{0}, nvBesideStart{0}, nvBesideFree{0};
    // The free memory that reads with a scratch and no block, whose strips decode to nvKeptBytes, went to the CPU by, as nvCOMP's start had no room (nvKeptNow,
    // nvKeptFor), until this steady-clock time; nvKeptSure: the last of them found the library's buffers made by the one before
    std::atomic<int64_t> nvKeptUntil{0};
    std::atomic<uint64_t> nvKeptBytes{0}, nvKeptFree{0};
    std::atomic<bool> nvKeptSure{false};
    // Whether a slot was ever set aside here: no read here borrows after that (GpuTiffScratch's point 13)
    std::atomic<bool> hadLost{false};
    // Whether a caller that lends was asked to give its allocator's cache back to the device for nvCOMP's start here
    // (giveBackWords), once a context for each: zstd's decompressor, deflate's, the compressor (see shortSecondRule)
    std::atomic<bool> nvGiveBackAsked[3]{};
    // GPU memory the caller's allocators gave back to the device (nvGaveBack), which a program that lends nothing would not have
    // here: when the free memory is next looked at for it (steady-clock nanoseconds; 0: none given back, or enough free without
    // it; 1 and 2: at once), never before nvGivenFrom, a second after a short start asked for it; what was free before it, the
    // most of it that can be left (all ones: not looked yet), and whether it is what zstd's or deflate's decompressor starts on
    // (not one that had started before). Also where one starts with room for the start alone, the read's buffers in lent memory:
    // nothing given back then, 0 left
    std::atomic<int64_t> nvGivenLook{0}, nvGivenFrom{0};
    std::atomic<uint64_t> nvGivenHad{0}, nvGivenLeft{0};
    std::atomic<bool> nvGivenFor[NCodecs]{};
    // When (steady-clock nanoseconds) a call here last asked its caller to give GPU memory back for its setup
    // (setupGiveBack): at most once a second
    std::atomic<int64_t> setupAskedAt{0};
    // What it keeps of its reads that may borrow from their caller
    LendKept lend;
};

enum : int { NvNotUsed = 0, NvStarted = 1, NvCannotStart = 2 };
enum : int { StartNotTaken = 0, StartTaken = 1, StartOther = 2, StartFree = 3 };
inline std::atomic<int>& nvDecState(Ctx &c, int codec){ return codec == Zstd ? c.nvZstd : c.nvDeflate; }
// The GPU memory a context's first use of nvCOMP must find free beyond the call's own buffers: 16 MiB (a first use
// takes 2, and with up to 5.9 MiB counted free one failed), and while zstd's decompressor is among the first uses 0.5
// MiB a multiprocessor more (it takes 0.445): 56 MiB on a TITAN V's 80, 70 on an A100's 108
// With eager module loading (Ctx::eager) the first codec to start, whichever, takes what zstd's takes and 12 to 20 MiB
// more for all of nvCOMP's kernels (62 to 70 MiB on an A100 with nvCOMP 5.3, 6.0 and 6.1, 58 on a TITAN V), and those
// after it nothing: 24 MiB more, and zstd's share, for the first; a context made after that has the kernels from its start.
// Not counted: in a context made by cuCtxCreate, while its device's primary one is not active, nvCOMP's start makes that
// one too (308 MiB on a TITAN V, 422 on an A100); a start that fails there leaves the codec to the host (NvStartFailed)
const uint64_t nvStartBase = (uint64_t)16 << 20, nvStartPerSm = (uint64_t)512 << 10, nvStartEager = (uint64_t)24 << 20;
// The smaller count of nvCOMP's start: 4 MiB in place of the 16, since a piece of memory as big as the count is taken from the driver and given back
// right before the start (roomProven), and nothing for the memory of kernels that print where a sign of the driver's says that it is there
// (printMemoryThere). Only while a read on this thread says so: one that goes whole, and whose strips the GPU decodes sooner than its CPUs. All
// else counts in full: other reads, those in lent memory, writes. on: set and taken back by the read
struct SmallerStart {
    bool on = false, pieceRefused = false;   // (pieceRefused: counted once a read, see roomProven)
    SmallerStart* before;
    SmallerStart();
    ~SmallerStart();
    SmallerStart(const SmallerStart&) = delete;
    SmallerStart& operator=(const SmallerStart&) = delete;
};
bool smallerStart();
void memoryRefused(Ctx &c);
// (16 MiB, or 4 by the smaller count where the driver can prove them)
uint64_t startBase(const Ctx &c);
// What the start is counted to need beside its base (fresh: as in a context where nvCOMP has started nothing yet)
inline uint64_t nvStartBeside(const Ctx &c, const bool zstdDecompressor, const bool fresh = false){
    const int has = c.startMemory.load(std::memory_order_relaxed);
    const uint64_t zstds = fresh || !(has == StartTaken || (has == StartFree && smallerStart())) ? nvStartPerSm*(uint64_t)std::max(c.sms, 1) : 0;
    if(c.eager){
        const bool first = c.nvZstd.load(std::memory_order_relaxed) != NvStarted && c.nvDeflate.load(std::memory_order_relaxed) != NvStarted &&
                           c.nvComp.load(std::memory_order_relaxed) != NvStarted;
        if(!first && !fresh) return 0;
        return nvStartEager + zstds;
    }
    // (zstd's share once: not again when the start's memory was taken, see startRoom)
    return zstdDecompressor ? zstds : 0;
}
// (the smaller count in whole pages, as the piece that proves it is made of them: with 75.6 MiB free for a count of 75 the driver refuses one of 76)
inline uint64_t nvStartNeed(const Ctx &c, const bool zstdDecompressor, const bool fresh = false){
    const uint64_t page = (uint64_t)2 << 20, base = startBase(c), need = base + nvStartBeside(c, zstdDecompressor, fresh);
    return base == nvStartBase ? need : (need + page - 1)/page*page;
}
// Whether nvCOMP's zstd decompressor has started in c only so that reads can borrow, which counts for those that are lent nothing as not started (LendKept::onTrial)
inline bool startedToLend(const Ctx &c){ return c.lend.onTrial.load() && c.startMark[Zstd].load(); }
// (while that holds: what such a read counts for a start by the smaller count, less what the start took, as startMark is it by the count in full)
inline uint64_t smallerMark(const Ctx &c){
    const uint64_t mark = c.startMark[Zstd].load(), less = nvStartBase - startBase(c) + (c.startMemory.load() == StartFree ? nvStartPerSm*(uint64_t)std::max(c.sms, 1) : 0);
    return mark - std::min(mark, less);
}
// What reserveDevice is given as extra for a part in c that uses nvCOMP's zstd decompressor (zstd), its deflate
// decompressor (deflate) or its zstd compressor (comp): nvStartNeed once for the part when any of those has not started
// in c, with the multiprocessors' share when zstd's decompressor is among them; 0 once they have (relaxed loads only),
// and for tests with CPPTIFF_GPU_TEST_FAIL=nvstart:0, so that a start can be made to fail
uint64_t nvStartExtra(Ctx &c, bool zstd, bool deflate, bool comp = false);
// After a call of nvCOMP's decompressor or compressor in a context (state: its Ctx's) returned status. 0: the state is
// NvStarted, false. nvCOMP's CUDA error (1000) before the state is NvStarted, or right after a start failed in the
// process (in any state, the flag then taken): true the first time (again false), for the caller to make the call once
// more, as nvCOMP reports an earlier call's error, another codec's and another context's too, at its next call. The
// second time (again true), before the state is NvStarted, it becomes NvCannotStart and NvStartFailed(nvStartFailedText)
// is thrown. Anything else is left to the caller: false.
bool nvStartRetry(std::atomic<int> &state, int status, bool again, const char* what);
// (whether a start failed in the process and nvCOMP's next call may report its error: set by nvStartRetry; tests)
bool nvStartStale();
// One first use at a time of each part of nvCOMP in a context, so that two calls do not both count on the same free
// memory for its start: take() locks Ctx::nvStartM of each part asked for (zstd's decompressor, deflate's, the
// compressor, in that order) that has not started in c, and keeps the lock only while it still has not once it is held
// (a call that waited for another's start then finds it made, and holds nothing). The locks are held from the reserve's
// last check through the nvCOMP call that starts the part (its state then set by nvStartRetry), and let go before any
// wait for other calls (release(), or the guard's end). A warm call takes none (relaxed loads only).
struct NvStartGuard {
    std::unique_lock<std::mutex> held[3];
    void take(Ctx &c, bool zstd, bool deflate, bool comp);
    void release(){ for(auto &l : held) if(l.owns_lock()) l.unlock(); }
    bool holds() const { return held[0].owns_lock() || held[1].owns_lock() || held[2].owns_lock(); }
};
// What the calling thread's GPU read or write has waited for other calls so far, in seconds: its waits for the room lock
// (RoomLock) and for its turn (RoomTurn) share one limit, each taking what the ones before it left, so that a call of
// many parts does not wait the whole limit at each. But a call waits for the lock up to 1 s in all however long it waited
// for its turn: a start of nvCOMP's holds it 17 to 230 ms, and a call that goes on without it can take that start's room.
// Made at the call's start, on its thread (as HookScope); a wait on a thread with none has its whole limit
struct WaitScope {
    double spent = 0;
    double lock = 0;                 // (of it, for the room lock)
    WaitScope* prev;
    WaitScope();
    ~WaitScope();
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;
};
// The slots of the calling thread's GPU read or write, for what it queues on their streams beside its parts: the look at
// the kernels' memory before each reservation (kernelsHere) and what nvCOMP may queue as it is asked for a size. A free
// (cuMemFree, cuMemFreeHost) waits for all GPU work of its context, and with no limit (see context). So such a stream
// (Slot::beside) is waited for before the call frees anything (makeRoom), before a module is loaded or nvCOMP starts
// behind a look (startRoom) and before its slot is given back, whose stream any later call's free would wait for:
// timeout seconds at most (0: no limit), counted once the caller's work before the call is done (after); a look before the
// slot's first part is not behind that work. A wait that runs out fails the call as one for its parts does (why), the slot
// set aside (lost), nothing freed. On a GPU that works the look has ended by then. Made on the call's thread, as WaitScope
struct CallSlots {
    const CUstream* stream[2] = {nullptr, nullptr};
    std::atomic<bool>* beside[2] = {nullptr, nullptr};
    bool lost[2] = {false, false};
    double timeout = 0;
    const char* what = "read";
    const CUevent* after = nullptr;
    std::string why;
    CallSlots* prev;
    CallSlots();
    ~CallSlots();
    CallSlots(const CallSlots&) = delete;
    CallSlots& operator=(const CallSlots&) = delete;
    template <typename S>
    void take(const int k, S &s){ stream[k] = &s.stream; beside[k] = &s.beside; }
};
// Something other than a part queued on s, a stream of one of the calling thread's slots
void queuedBeside(CUstream s);
// (its context current) Whether slot s's stream still has such work
template <typename S>
bool besideAtWork(const Api* a, const S &s){
    return s.beside.load() && s.stream && a->cuStreamQuery(s.stream) == 600 /* CUDA_ERROR_NOT_READY */;
}
// Waits until the streams of the calling thread's slots have no such work; throws where the limit runs out (CallSlots)
void besideEnds(const Api* a);
// For tests, CPPTIFF_GPU_TEST_FAIL=startslow:0: 0.1 s between the check of the room of nvCOMP's start and the start, with
// the room lock held, in which what the lock does not keep from that room takes it; startslow:<n>, n from 1 to 9, n tenths
// of a second, said on stderr as it begins and as it ends, with the steady clock's nanoseconds
void slowStartForTests();
// A context's room lock (Ctx::roomM, which says what may be held and taken around it) held from take to release or the
// object's end. take waits seconds at most (0 or less: gateSeconds(0)), less what the call has waited (WaitScope, which
// leaves it 1 s), and returns whether it has the lock: a call that does not get it goes on all the same. (It tries each
// 0.2 ms, as RoomTurn does each millisecond, rather than with a timed mutex, whose wait can bring in a function of glibc
// newer than the ones the wheels promise)
struct RoomLock {
    std::unique_lock<std::mutex> held;
    RoomLock() = default;
    explicit RoomLock(Ctx &c, double seconds = 0){ take(c, seconds); }
    bool take(Ctx &c, double seconds = 0);
    void release(){ if(held.owns_lock()) held.unlock(); }
    bool holds() const { return held.owns_lock(); }
};
// (under c's room lock, c current) Whether the memory the driver keeps for the context's kernels is there, taken back if
// it was let go (see Ctx::roomM): one of our kernels launched over no elements, on s (20 to 50 microseconds; true,
// launching nothing, for a context without its kernels, as in tests). s: the stream of a slot of the call's, made before it
// first allocates; the launch is waited for only as CallSlots says. Not a stream of the library's own for it: a full GPU has room for few (9
// more in a new process on an RTX 6000 Ada), and the call, or other code, that finds none for its stream fails.
// Made before a call that must allocate asks what is free: with the memory back, what is free no longer counts it.
// false: no room for it now. reserveDevice allocates all the same, its buffers then perhaps from what the kernels need:
// the launch that finds none says so (NoKernelMemory), and the call looks for it (kernelsBack)
bool kernelsHere(const Api* a, Ctx &c, CUstream s);
// After a launch found no memory for the kernels (NoKernelMemory), the call's own GPU work ended where it can: kernelsHere,
// again each 2 ms, for 0.1 s at most, the room lock let go in between
bool kernelsBack(const Api* a, Ctx &c, CUstream s);
// The text of a call that gives up as kernelsBack found none: what, its failure ("cuLaunchKernel: out of memory", nvCOMP's
// status 1000; the prefix of a GpuFail's taken off), then "; the GPU memory the driver keeps for running kernels was given
// up when the GPU ran out, and other code has taken it: free GPU memory that other code holds (for example ...) and try
// again", without the examples while work is set aside or a context marked "cannot tell" anywhere, as in noMemoryText:
// they would wait for that work
std::string kernelsTakenText(const std::string &what);
// (under c's room lock and its NvStartGuard) The room of nvCOMP's start in c: nvStartNeed free (else StartShort, freeB the
// free memory then). First this call's own GPU work and its caller's before it are waited for, with CPPTIFF_GPU_TIMEOUT
// (besideEnds), whatever is free: the start waits for all of the context's work inside nvCOMP, that on other streams too, with no
// limit (20 ms with none; 5.7 s behind a kernel of 6 s on an A100). With as much free as the
// count in full (16 MiB, and zstd's share unless it is known to be there) it is then made as in 1.9.1: safe unless other code
// takes that much between this look and its end; where other code does, it fails and the codec stays on the CPU for the rest of
// the process, as in 1.9.1 at any amount of free memory. With less, by the smaller count (SmallerStart): for zstd's
// decompressor the memory that its start makes the driver add to the kernels' taken by the load of a module of our own
// (startPtx in gpucommon.cpp), where it isn't there yet: a load that finds no room changes nothing for good, where nvCOMP
// keeps a start that found none for the rest of the process; then as much as the start is counted to need taken from the
// driver and given back (roomProven), and started only where the driver shows it as free again. StartRefused: the driver
// refused the module that memory although it reported enough free (freeB: after that). NoKernelMemory is thrown where the
// kernels' memory is gone. The module's load takes 1 to 40 ms, the latter where CUDA's compile cache is in a home folder on
// network storage
enum : int { StartReady = 0, StartShort = 1, StartRefused = 2 };
int startRoom(const Api* a, Ctx &c, CUstream s, bool zstdDecompressor, uint64_t &freeB);
// nvCOMP's start found too little GPU memory in c (need bytes, freeB free) after the call made room: for seconds from
// now, calls in c do not ask again and do the work of the codecs not started there on the CPU (nvShortFor); whether that
// second still runs (nvShortNow: one relaxed load and, when it is set, the clock). nvStartShortWhy: the reason said
// ("GPU memory is too short for nvCOMP's start on this GPU (F MiB free of the N MiB its first use there needs once,
// which nvCOMP takes from the GPU itself, not from memory that PyTorch or CuPy caches); it is tried again once that much
// is free", where freeB is below start; else, for a call whose buffers and the start (start bytes), need in all, do not fit
// together: "GPU memory is too short for nvCOMP's start on this GPU beside this call's buffers (F MiB free of the N MiB
// they need together, S MiB of it for nvCOMP's first use there, ...); it is tried again once that much is free"). noteHostDecodeForMemory: said once a process on stderr when a read decodes its zstd or deflate strips (codecs)
// on the CPU for that reason (nvcompNoted stays as it was: nvCOMP is there)
void nvShortFor(Ctx &c, double seconds, uint64_t need, uint64_t freeB);
// A read of bytes decoded by nvCOMP found freeB free in c, enough for nvCOMP's start (start) but not for its buffers too (need
// in all), with all room made and no other call under way: for seconds from now, reads as big or bigger that are passed lent
// memory (GpuTiffScratch) and ask their caller for nothing decode those strips on the CPU without looking (nvBesideFor);
// whether that goes for a read of bytes now (nvBesideNow: one relaxed load where it does not run). Each such read freed its
// buffers, asked for the free memory seven times and made them anew to find the same. What a caller gave back may have been
// just enough for the start: a read passed none is at the short second above there. Smaller reads, which may fit, reads
// passed no lent memory, and writes look for themselves
void nvBesideFor(Ctx &c, double seconds, uint64_t bytes, uint64_t need, uint64_t start, uint64_t freeB);
bool nvBesideNow(const Ctx &c, uint64_t bytes);
// A read passed a scratch and no block, whose strips decode to bytes, went to the CPU as one with no scratch by freeB, the free memory it found: for seconds
// from now those of the same size plan by that (nvKeptNow: the figure, 0 for none), and so go the same way without asking the driver, but
// for one look by the second, since the first may have made buffers after its own (sure: from the third on)
void nvKeptFor(Ctx &c, double seconds, uint64_t bytes, uint64_t freeB);
uint64_t nvKeptNow(const Ctx &c, uint64_t bytes, bool &sure);
// The words a call that lends gets, appended to noMemoryText's, when nvCOMP's start (kinds: "zstd decompressor", ...,
// joined by " and ") is short of GPU memory in its context and a caller's cache could hold it (said once a context and
// kind): "; nvCOMP's <kinds> has not started on this GPU, and its start takes memory from the GPU itself: a caller whose
// allocator caches GPU memory gives that back to the device and calls once more (asked once for this GPU)". The Python
// wrapper matches "gives that back to the device and calls once more"
std::string giveBackWords(const std::string &kinds);
// Case b of a call short of GPU memory for nvCOMP's start: a call that lends (lending), no context with set-aside work,
// and the give-back not yet asked in c for one of the kinds (0 zstd's decompressor, 1 deflate's, 2 the compressor) of
// want: those kinds marked asked, and their names; empty when the call is not to ask. tells: the caller says itself what it gave back
// (GpuTiffScratch::tellsGivenBack), else it counts as given back once asked for
std::string giveBackKinds(Ctx &c, bool lending, const bool want[3], bool tells = false);
// The caller's allocators gave GPU memory back to the device (or are asked to now), in c or in every context of device: a lent
// read that is not worth nvCOMP's start (startWorth) decodes on the CPU from here on where a program that lends nothing would
// still be short of it, whichever codecs have started on that memory
// (lent: nothing given back, but nvCOMP about to start in c where only lent buffers leave room for it)
void nvGaveBack(Ctx &c, bool lent = false);
void nvGaveBackOn(int device);
// The second of these, for a lent read about to start nvCOMP in c, its room just made sure of: said where less was free than need,
// the start and what the read lent
void nvStartsLent(Ctx &c, uint64_t need);
// Whether that holds in c for a read of codecs: until need bytes, the start's and the read's own, are free beside what can be left
// of the memory given back. That is all of it but what the least free memory seen since shows to be taken again, by whomever: so
// never too little, while what a program that lends nothing would have free may be more. Looked at once a second at most
bool nvOnGivenBack(const Api* a, Ctx &c, const bool* codecs, uint64_t need);
// What a call does about nvCOMP's start of codec k (0 zstd's decompressor, 1 deflate's, 2 the compressor), not started
// in c, while the short second (nvShortNow) is on there: ShortGoThrough, a call that lends whose caller has not been
// asked for the give-back for k in c, with no set-aside work in any context: as outside the short second (it gets the
// words once); ShortAsk, any other call that lends: the free memory asked once, nvCOMP planned where it holds the start
// (startFits: the call made again after a give-back), else the CPU route at once, with no room made, no ladder and no
// sized error (so its caller does not run it once more); ShortHost, a call that lends nothing: the CPU route, the
// driver not asked
enum : int { ShortGoThrough = 0, ShortAsk = 1, ShortHost = 2 };
int shortSecondRule(const Ctx &c, bool lending, int k);
inline bool startFits(uint64_t freeB, uint64_t start){ return !freeB || freeB >= start; }
// The setup's give-back (a call whose slot setup has no room, see setupWithRoom): for a caller that passed GPU memory
// lent (GpuTiffScratch, keep or not) while no context has set-aside work, at most once a second a context, the words
// appended to the setup's error: "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU
// memory gives that back to the device and calls once more (asked at most once a second for this GPU)"; else empty
std::string setupGiveBack(std::atomic<int64_t> &askedAt, bool scratch);
inline std::string setupGiveBack(Ctx &c, bool scratch){ return setupGiveBack(c.setupAskedAt, scratch); }
// Whether a context of the process is marked "cannot tell" (see markCannotTell): the give-back words are not said then,
// as while work is set aside anywhere (a cache given back on any GPU could wait for that context's work)
bool markedAnywhere();
bool nvShortNow(const Ctx &c);
std::string nvStartShortWhy(uint64_t need, uint64_t start, uint64_t freeB);
void noteHostDecodeForMemory(const std::string &why, const char* codecs);

// Why a part of nvCOMP (what: "zstd decompressor", "deflate decompressor", "zstd compressor") is not available in a
// context whose start of it failed, for "nvCOMP is not available (...)"; and the error of the call that met the failure
std::string nvCannotStartWhy(const char* what);
// (a read has ended, all of it, and c is current) Whether the GPU has nothing to do for the program: its work on the caller's stream done within 1 ms, and a small
// copy on a stream of the library's, which other work on the GPU holds up, within 3. Null, or what it was
const char* gpuFreeFor(const Api* a, Ctx &c, CUstream caller);
// (then) nvCOMP's zstd decompressor started, on two small frames of our own, so that later reads can borrow: only with the room that the smaller count asks,
// beside most bytes that reads of the program's need. It waits for no other call. Null: started; else why not. started: whether it has, whatever came after
constexpr uint64_t startWorkBytes = ((uint64_t)256 << 10) + endGap + markBytes;   // (what Ctx::startWork has)
const char* startToLend(const Api* a, Ctx &c, uint64_t most, double timeout, bool &started);
// (what it is reckoned to take of the free memory; more where the driver does not say that the memory for kernels that print is there)
uint64_t startToLendTakes(Ctx &c);
std::string nvStartFailedText(const char* what);

// The context's kernels and buffers (loading its kernels the first time, and again after the context was reset; a setup
// that failed fails the calls after at once with its error, for good when it will recur (the driver cannot load the
// kernels), else for 3 s, its error then saying it is an earlier attempt's, after which a call tries again: see
// failedCtxs; one for want of GPU memory throws NoGpuMemory, for noContextText, and the next call tries again); c must be
// current. First, under the
// contexts' lock, fails (GpuFail(lostWorkText)) while the work of a slot set aside in c may still run (lostWorkIn): every
// GPU read and write calls it before any allocation, free or queued work, since a free (cuMemFree, cuMemFreeHost) waits
// for the GPU work of the context its memory was made in, on every stream of it, and that work may never end. Work set
// aside in another context, on the same GPU or another, is not asked about and holds up nothing here: beside a kernel
// that did not end in one context (for 3 s and for 65 s, with work queued behind it), the setup of another context,
// its kernels' load, its streams, events, allocations, pinned allocations, copies, kernels, queries and frees all took
// their usual time, in the primary context of another GPU and in a second context of the same GPU, whose GPU work
// shared the GPU with the kernel and took twice as long (NVIDIA's driver 580.173.02). What does wait for that
// kernel is a free of its context's own memory, whichever context is current, and the tearing down of any context of
// the process: the library frees a context's buffers only in that context's own calls and in releaseBuffers, which
// leaves such a context alone, and it never destroys or resets a context.
Ctx& context(const Api* a, CUcontext c);

// nvCOMP's alignments in c, once nvCOMP is loaded (nvcomp)
void setAlignments(const Api* a, Ctx &c);

// The free memory of c's GPU the library knows (Ctx::freeKnown): the figure a GPU read or write sizes its parts by.
// A call asks the driver (askFreeMemory) only when it has no figure (a context's first call, after releaseBuffers or a
// reset), when its parts do not fit the buffers it holds (asked before its first allocation, and its parts planned
// again from the answer, as 1.9.1 planned every call), and as it ends when it allocated GPU or pinned memory (after its
// frees and its locks, so that the figure kept is the one the next call would have asked for); a call that only frees some
// as it ends adds what that gave back to the figure, and asks only where there is none or the driver does not tell the
// buffers' sizes. A call that ends while a slot of its context is set aside, and a read that ends while other calls are
// under way there, forgets the figure instead (forgetFreeMemory): the last of them to end asks, or a call that starts
// meanwhile. A call whose parts fit asks nothing, except where the figure cuts it into more parts than it need have (couldBeFewer).
// freeMemoryKnown: the figure kept (0: none). askFreeMemory: asks the driver (c current), under c.memM, counts the
// query (freeMemoryAsked) and keeps and returns the free memory (a call that waited there while a query ran that began after
// it asked takes that answer); 0, keeping nothing, when the driver lacks the function
// or the query fails (not known); 1, keeping nothing, when it reports none free.
// forgetFreeMemory: no figure. freeMemoryLast: the figure, or where it is forgotten the driver's last answer (0: none yet), for
// what was free before memory was given back or nvCOMP started, which the driver no longer tells: too low by what calls let go
// since that answer, too high by the buffers they made and kept. freeMemoryAsked: the process's count of
// askFreeMemory's queries (CPPTIFF_GPU_PROFILE prints it).
uint64_t freeMemoryKnown(const Ctx &c);
uint64_t freeMemoryLast(const Ctx &c);
uint64_t askFreeMemory(const Api* a, Ctx &c);
void forgetFreeMemory(Ctx &c);
uint64_t freeMemoryAsked();
// Whether a call planned by the figure kept, its bytes in parts parts of at most limit bytes, could have fewer with more memory
// free: with the limit the GPU's whole memory gives (best, for Ctx::memTotal). It then asks before it uses that plan, as 1.9.1's
// calls all did: the figure may be from a moment when other code held the memory, and small parts always fit the buffers kept,
// so that no call would ask again however much is free since. Not only once the figure has some age: memory is often given
// back right after a call that ran short of it. A call the free memory does not limit asks nothing for this: none below 256 MiB
// with 6 GiB free (a write) or 2 GiB (a read), nor a bigger one with the limit it has on an empty GPU. A GPU of 12 GB is short of
// that in ordinary use too: with a tenth of it taken and the buffers of 1 GiB calls kept, writes of 256 MiB and more in strips of
// 2 MiB and more ask each time. No margin spares them (such as asking only below half of best): it leaves smaller parts for good
bool couldBeFewer(size_t parts, uint64_t bytes, uint64_t limit, uint64_t best);

// The most a GPU read's part stages or decodes (CPPTIFF_GPU_PART_MAX_MB not set): 256 MiB, or 4 x the GPU's
// multiprocessors x the mean decoded size of the units the GPU decodes (codecBytes over codecUnits) if that is more, at
// most 1 GiB, and no more than an eighth of freeMem (64 MiB at least; freeMem 0: not limited by it)
uint64_t readPartLimit(uint64_t codecBytes, uint64_t codecUnits, int sms, uint64_t freeMem);
// Whether nvCOMP's start is worth asking a lending caller for GPU memory, for a read of strips strips or tiles of codec
// (Zstd or Deflate) that decode to bytes bytes, on cpus CPUs: whether the GPU decodes them clearly faster than those CPUs
// do. It takes about as long for one stream as for hundreds side by side, so a read must bring enough of them
// for each CPU (startStreams); and it decodes only so fast, so that above some number of CPUs no read is big enough, the
// sooner the bigger its streams (startCpus). A stream: a strip, or 128 KiB of a bigger zstd strip, whose blocks nvCOMP
// decodes side by side too. The figures are a TITAN V's, with strips of 8 KiB to 2 MiB, reads of 8 MiB to 1 GiB and 1 to 8
// CPUs: there the GPU took at most 0.8 times as long as the CPUs wherever this says yes, but 0.91 to 0.97 times for zstd
// strips of 2 MiB that only just bring enough streams. More CPUs were not measured without other work beside: never. Between
// two sizes measured, the fewer CPUs well before the bigger one
constexpr uint64_t startStreams[NCodecs] = {128, 64};
struct StartCpus { int codec; uint64_t belowKiB; int cpus; };   // (strips of codec below so many KiB: at most cpus CPUs)
constexpr StartCpus startCpus[] = {{Zstd, 64, 8}, {Zstd, ~0ull, 4}, {Deflate, 256, 8}, {Deflate, 768, 4}, {Deflate, 3072, 1}};
bool startWorth(int codec, uint64_t strips, uint64_t bytes, int cpus);
// Whether the GPU decodes a part of a read short of GPU memory, of so many strips of a kind (Codec, or LzwKind) and decoded bytes,
// sooner than cpus CPUs do: where it brings partStreams streams (as startWorth's) for each of them. The parts are as small as the
// memory left makes them, and a GPU takes about as long for a small part as for a big one, whose streams it decodes side by side:
// 6 to 9 ms for zstd strips of 128 KiB and more on an RTX 6000, 11 to 13 on an A100, 19 on a TITAN V, where a CPU decodes 560 to
// 870 MiB/s. Such a read goes to the CPUs otherwise, in parts that need no GPU memory (toPinned in gpureadtiff.cpp). borrowCpuStreams
// says the same of the parts in a block to borrow. A part counts as half of what the block holds, or of what the read's
// own memory does, so that both are counted alike. Counted so the GPU and 2 to 8 CPUs took as long for zstd at about 35 to 40 streams a
// CPU on an RTX 6000, and at 60 to 80 on an A100 and a TITAN V. 60 and not 75: of 590 other cases on an RTX 6000, an A100 and a B200, the
// worst then took 1.65 times as long as the best way, 1.78 times with 75. Deflate's number is for the reads whose strips the kernels have to place,
// such as tiles: the CPUs decode the others whatever the parts hold. One CPU took 0.81 to 0.86 times as long as the GPU with small parts there on
// a TITAN V, 0.86 to 0.90 on an RTX 6000 and 0.92 to 0.94 on a B200. (These numbers are nowhere else: the tests take their cases from them)
constexpr double partStreams[NCodecs + 1] = {60, 24, 0};   // (zstd, deflate, LZW: always)
// The most zstd streams that a strip counts for where a read that goes whole asks whether it may start nvCOMP by the smaller count (SmallerStart): big
// strips count for less there than their blocks of 128 KiB. Of whole reads in strips of 1 MiB on an A100 the GPU took 1.7 to 2 times as long as 4 and 5
// CPUs with 8 strips and more for each, where every block counted. No limit on GPUs of compute capability 8.9: on an RTX 6000 Ada reads of 8 and 12
// strips a CPU took 1.16 to 1.57 times as long as 1.9.1, which has no such question, with the limit and 0.99 to 1.00 without it. cc: major * 10 +
// minor; the limit for any that is not known. Reads in parts count every block: there the kind of data and the GPU decide, and with a limit of 4 more
// of the cells timed would have lost by it than gained
constexpr double startStripStreams(const int cc){ return cc == 89 ? 1e9 : 4; }
// How a read short of GPU memory uses what is free itself, where the GPU decodes it, and when it borrows instead (see cutToRoom and twoParts in
// gpureadtiff.cpp). It sends two parts at a time, as a read in a block does, so that one is read and copied while the other is decoded, but
// only where each of the two holds this many zstd streams: the GPU takes about as long for a part with fewer, and one part at a time of twice
// the size is then faster. (LZW: always. Its strips take as long each in small parts as in big ones)
constexpr double ownStreams = 100;
// The most that a part of a short read holds, its own or in a block, where all the GPU decodes is LZW: so that there are enough parts for one to be
// read while another is decoded, and a block borrowed for them need hold no more than two
constexpr uint64_t lzwPartMax = (uint64_t)64 << 20;
// It borrows only where one of its own two parts would hold fewer streams than this, by the kind of its strips (zstd, deflate, LZW; 0: never): with
// more, bigger parts gain too little. Zstd stacks of 256 MiB on an RTX 6000 Ada and two A100s: with up to 400 streams in such a part a read with a
// borrowed block took at most 1.01 times as long as one without, with 484 up to 1.06 and with 640 up to 1.15. A read that does not borrow never says
// that it is short: it goes on in the same call as with CPPTIFF_GPU_LEND=0. (Deflate: its strips took the GPU as long in small parts as with all the
// memory the read can use, 1.00 to 1.05 times on a TITAN V. LZW: in tiles of 128 KiB a borrowed block took 1.18 times as long as small parts on an
// A100 of 40 GB. For tests of a block with LZW strips, CPPTIFF_GPU_TEST_FAIL=lzwborrows:0, LZW as zstd)
constexpr double borrowStreams[NCodecs + 1] = {410, 0, 0};
double borrowsBelow(int kind);   // (borrowStreams, or what the hook makes of it)
// And one that would go to the CPU otherwise borrows only where a part in the block brings this many zstd streams for each CPU: more than its own parts
// have to (partStreams), since such a read still makes its pinned buffers for the CPU's way first. With 2 to 5 CPUs and 100 MiB free it took 0.87 to
// 0.95 times as long as the CPU with 128 streams a CPU, 1.09 to 1.24 with 102 and 1.17 to 1.19 with 85 on a TITAN V, the slowest card for it
constexpr double borrowCpuStreams = 110;
// What two parts at a time leave of the free memory: the driver refuses the last of what it reports free, and takes a page of 2 MiB for the buffers
// under 1 MiB where the process has no other so small. Buffers as such a read makes them were all granted with 7.31 MiB more reported free than
// their pages on an A100, 5.56 on a TITAN V and 2.62 on a B200 (the most of several processes, some beside another one; with less, 5.31, 3.56 and
// 0.62, one was refused). Parts that are as small as they may be leave half of it at least. Where the driver refuses a part's buffers all the
// same, the read goes on with one part at a time: slower, but it does not fail
constexpr uint64_t roomSpare = (uint64_t)8 << 20;
// A read of deflate or LZW strips with room is cut in two halves if what its buffers leave free would cut the next read of the same files, and these buffers
// would hold the parts of plenty of memory or, for LZW, the next read would go in halves again (see mayHalve and halvedAgain in gpureadtiff.cpp). halfLeast: the least half, in decoded bytes, by codec (0: never). halfRest: one that goes in two parts with plenty of memory, only where the
// second decodes less than this: with a bigger one, halves won on one card and lost on another. With as many strips on the GPU at once, two halves must gain more
// than the wait at the end of the first one's reading costs. Time with halves over the time without, strips of 64 KiB, plenty of memory:
//   deflate: 128 MiB for one part, 1, 5 and 16 threads: at most 0.816 on an RTX 6000 Ada, 0.867 on a TITAN V, 0.912 on an A100 and 1.012 on a B200
//   LZW: 128 MiB for one part: at most 0.86 on each of the four
//   zstd: 128 MiB for one part: 1.040 on the A100 and 1.136 on the B200; 160 MiB: 1.092 on the B200
//   halfRest: 352 MiB for parts of 256 and 96, 1 thread: deflate 0.945 and LZW 1.075 on the RTX 6000 Ada, 0.999 and 1.070 (two runs), and 1.034 on the B200
constexpr uint64_t halfLeast[NCodecs + 1] = {0, (uint64_t)64 << 20, (uint64_t)64 << 20};   // (zstd, deflate, LZW)
constexpr uint64_t halfRest = (uint64_t)64 << 20;
// zstd: a read that goes in two parts with plenty of memory, whose second one decodes this much or more and less than halfRest, by this many threads or more.
// Time with halves over the time without, 288 MiB for parts of 256 and 32, 5 threads, plenty of memory and 3,200 MiB free: 0.779 and 0.768 on an RTX 6000 Ada, 0.783 and
// 0.774 on a B200 (16 threads there 0.796 and 0.793). A second part of 0.25 MiB costs next to nothing (256 MiB, 16 threads: 1.031 and 1.020 on the B200). With few
// threads the reading takes most of the time, and the last part should be small
constexpr uint64_t zstdHalfRest = (uint64_t)16 << 20;
constexpr int zstdHalfThreads = 5;
// And, by as many threads, a zstd read that goes in one part with plenty of memory or whose second one is smaller than that, by the GPU's compute capability (major * 10 +
// minor; 0 when not known): the least half, as halfLeast; 0: never. Time with halves over the time without, plenty of memory, 5 and, where two are given, 16 threads:
//   7.0 (TITAN V): 128 MiB 0.918. 8.9 (RTX 6000 Ada): 128 MiB 0.853, 160 MiB 0.802
//   8.0 (A100): 128 MiB 1.006 and 1.040, 160 MiB 0.964 and 0.964
//   10.0 (B200): 192 MiB 1.046 and 1.124, 256 MiB 0.955 and 1.031
constexpr uint64_t zstdHalfLeast(const int cc){ return cc == 100 ? 0 : (uint64_t)(cc == 70 || cc == 89 ? 64 : 80) << 20; }
// The streams (as startWorth's) of so many strips of a kind and decoded bytes; whether they are worth a part, see partStreams (lent: in a
// block, see borrowStreams and borrowCpuStreams)
double partHolds(int kind, double strips, double bytes);
bool partWorth(int kind, double strips, double bytes, int cpus, bool lent = false);
// Said once a process and GPU on stderr: a read that goes this way
void noteReadFromPinned(const Ctx &c);
// The most a GPU write's part holds (CPPTIFF_GPU_WRITE_PART_MB not set): 256 MiB, for zstd on the GPU (onGpu) 6 x the
// multiprocessors x the biggest strip if that is more, at most 2 GiB, and no more than a 24th of freeMem (16 MiB at
// least; freeMem 0: not limited by it)
uint64_t writePartLimit(bool onGpu, int sms, uint64_t maxStrip, uint64_t freeMem);

// Frees the buffers of every context's slots that no read or write is using, and those calls outgrew
// (gpuReleaseTiffBuffers); frees nothing, and returns at once, while another GPU read or write is under way (before
// taking any lock). A context in which the work of a slot set aside may still run is left as it is, nothing of it
// freed (a free there would wait for that work), and the other contexts are freed all the same; once that work has
// ended, a later call frees that context too. Holds every context's lock from its check to its last free, so that no
// call takes or sets aside a slot in between.
void releaseBuffers(const Api* a);

// The error of a call made while set-aside work may still run
extern const char* const lostWorkText;

// A slot of the context, free until given back or set aside (under c.m): never one set aside or dead
// takeWriteSlot's pick, for a write lent GPU memory, whose route goes with its block and not with its slots (0, any other
// write: the first free slot, as before):
//  1, a write that got no block: of the free slots that hold no GPU buffers but those a write like it left there
//     (WriteSlot::lentOwn), the one that holds the most, among equals the one whose pinned staging is biggest (the first
//     of those); a slot that holds other GPU buffers, kept for the calls that keep theirs, only when no other is free.
//     Such a write compresses on the GPU with what its slots hold, else on the host when the device is short: so it
//     takes the slots in which a write like it left GPU buffers, where the write before it would otherwise be the only
//     one to have used them, and else the slots it compressed on the host with, where it was handed the slots that a
//     write which compressed on the GPU had just given back, whose pinned staging holds only that write's packed strips,
//     and made its pinned staging and its compression buffers anew (40 MiB pinned and 32 MiB of host memory for a 32 MiB
//     write) while the slots it had used before lay free
//  -1, a write that holds a block: its buffers are in its block, and the slots that hold what the writes with none use
//     (GPU buffers such a write left, WriteSlot::lentOwn, or the GPU buffers a write's parts share) are left to them: it
//     takes one only when no other is free (those with shared buffers last), as its first slot and as its second, its
//     pair's included; of the others, by the place each had (below), then the fewest GPU buffers, then the most pinned
//     staging (the first of equals)
// A write of any other kind (0) takes a slot whose GPU buffers a write with no block left only when no other is free:
// those buffers go when a call ends alone, and what it kept there would go with them.
// first: the write's first slot, as it takes its second (null: it takes its first). A write lent memory (pick 1 or -1)
// takes its two slots as the pair they were, each in the place it had (WriteSlot::second, mate):
//  - as its first slot, a slot that was a write's first before one that was a second; for a write that holds a block,
//    after the slots it leaves to the writes with none (-1, above: the GPU buffers a write's parts share, gathered
//    strips, nvCOMP's output and temporary memory, last), and before the count of all its GPU buffers; for one with no
//    block, after the slots kept for other calls and before the most GPU buffers;
//  - as its second slot, the slot its first was last paired with when that is free and has been paired with no other
//    since (for a write with no block, unless it holds GPU buffers kept for other calls; for one that holds a block,
//    unless it is one of the slots it leaves to the writes with none); else, after those same slots, a slot that was a
//    second before one that was a first, of the seconds the one with the most pinned staging, of the firsts the one
//    with the least.
// Chosen each by the same rule, a write's second slot was the free slot with the most pinned staging, another write's
// first: on an A100 with 2,764 to 2,889 MiB free (two blocks lent and 800 to 925 MiB left, where a write with no block
// compresses its 32 MiB on the host in one part, which needs 40 MiB of pinned staging in its first slot and nothing in
// its second), 7.3 of a round's 16 later writes took two slots that each held 40 MiB of staging, and 4.9 writes pinned
// 16 MiB or more again (170 MiB a round, where writes that lend nothing pinned 20 MiB): rounds took 1.10 times as long.
// A write that lends nothing takes the first free slots in their order, so its pairs stay as they were; it is not
// changed, but for the place and the pairing noted here for every write.
Slot& takeSlot(Ctx &c);
void giveSlot(Ctx &c, Slot &s);

// The turn to make a part's buffers, for reads at ease that start at once. The driver makes one buffer at a time whoever asks,
// so they wait for each other there anyway; here a read that waits takes the buffers of a read that has ended meanwhile,
// where they hold its part, instead of making its own: of 8 cold reads at once the last ones need none. (With 1.9.1, 8 such
// reads made 5 to 7 sets of buffers in most bursts, by how they happened to run, with nothing there to make them; without this
// turn they make 8 in nearly every burst, and the last one ended up to 1.17 times as late.)
// The turn is held while a read makes its pinned buffer, and its GPU buffers where it makes them first, and at no other time:
// not while it reads its file (a read at ease does so next, and then makes its GPU buffers with no turn), nor while it waits
// for the GPU, for memory or for another call; and it is given back however the read ends. The wait is for the turn, never for a
// read to end. It ends after makeTurnSeconds, or at once behind a read that makes more than twice as much, and the read then
// makes its buffers without the turn. A read that waits holds its two slots, of which there are as many as are asked for, and
// no lock. One turn a context, so none between GPUs; writes take none.
constexpr double makeTurnSeconds = 2;
struct MakeTurn {
    Ctx* ctx = nullptr;     // (whose turn it holds)
    bool late = false;      // (the last wait ended by its limit: what was free before it says nothing now)
    MakeTurn() = default;
    ~MakeTurn(){ leave(); }
    MakeTurn(const MakeTurn&) = delete;
    MakeTurn& operator=(const MakeTurn&) = delete;
    // Waits for the turn, or for an idle slot whose buffers hold the part and are no more than twice what the caller would
    // make: true when sl, the caller's slot, has those in place of its own, and the turn is not taken. staging: the pinned
    // bytes the part needs; need: the bytes of the staging's copy, the output, the statuses and nvCOMP's temporary memory;
    // pinned, device: what the caller would make for them
    bool take(Ctx &c, Slot &sl, size_t staging, const size_t need[4], uint64_t pinned, uint64_t device);
    void leave();
};
// stage0, stage1 (a write lent memory, pick 1 or -1; the same to both its takes): what the write would stage of its
// parts as they are, the largest of its even parts, in its first slot's pinned memory, and of its odd parts, in its
// second's. Given by a write with no block, which the host compresses unless it finds room for GPU buffers of its
// own, and by a write the GPU does not compress; a write that holds a block and compresses on the GPU stages only its
// packed strips, and gives none.
//  - A write that gives them takes as its first slot, of those equal by the rules above down to the count of GPU
//    buffers, the one for which the least pinned memory must be made anew, in it and in its pair when that is free
//    (a buffer too small is made anew whole, pinnedSizeFor); then the most pinned staging.
//  - A write that gives none leaves the slots whose staging has held parts as they are (WriteSlot::rawStaging) to the
//    writes that stage such parts: as its first slot, after the place each had and before the count of GPU buffers, it
//    takes a slot that holds other staging, then one of those, then one that holds none (where it would pin anew what
//    the others hold); as a second slot with no pairing to go by, one of those after the others.
// seats (a write with no block, pick 1, that the GPU compresses where the device has room for buffers of its own): it
// takes as its first slot, after a slot that holds such buffers and before the count of pinned memory to make anew, one
// in which a write like it last made them (WriteSlot::seatStaging), whose staging holds such a write's packed strips.
//  - Those buffers go when a call ends alone, and the pair then looks like any other that holds packed strips: the
//    write that made its buffers next sat in a pair the host had staged in (nothing to pin anew there), and a write
//    the host compressed was left the pair the first had had, and pinned its parts' staging anew (40 MiB for two
//    parts of 16 MiB, once in the burst after a burst from an empty pool, 8 threads, a TITAN V with 1,904 MiB free).
//  - A write that holds a block leaves that pair too: it takes a slot that holds other staging, then one of that
//    pair, then one whose staging has held parts as they are, then an empty one.
//  - Making the staging of such a write as large as the host would need it, so that every pair the writes with no
//    block take is alike, cost 16 MiB more to pin in the burst from an empty pool (44 against 28 MiB), while every
//    other write pins: that burst took 5 to 16 ms longer wherever a write was seated (1.022 to 1.027 of
//    CPPTIFF_GPU_LEND=0 at 1,904 MiB free).
// By the most staging alone, a write of two 16 MiB parts that the host compressed found the pairs that hold 20 and 20
// MiB, which writes like it had made, taken by writes that held a block, whose packed strips need 12 to 15 MiB, and
// pinned 40 MiB anew in a pair such a write had left (15 and 12): two or three writes did in the first burst of 24
// that followed a burst from an empty pool (8 threads, a TITAN V with 1,904 MiB free), each 55 to 100 ms longer for
// it, and that burst took 1.11 to 1.21 times as long as with CPPTIFF_GPU_LEND=0, where a route keeps its slots and
// no write pinned anything; the burst after it took 1.00 to 1.07 times.
WriteSlot& takeWriteSlot(Ctx &c, int pick = 0, WriteSlot* first = nullptr, uint64_t stage0 = 0, uint64_t stage1 = 0, bool seats = false);
// (the GPU buffers a write slot holds, bytes)
inline uint64_t deviceBytes(const WriteSlot &s){
    return (uint64_t)s.inBytes + s.outBytes + s.tempBytes + s.workBytes + s.packedBytes;
}
// The smallest parts a write short of GPU memory cuts to (its parts' limit partLimit): a quarter of the limit, 8 MiB at
// most; for a zstd write lent GPU memory that got no block (noBlock), half of it. What does not fit the device then is
// compressed on the host at once: such a write of 32 MiB that the device held only in 8 parts of 4 MiB waited for the GPU
// once for each, 431 ms in all where one compressed on the host took 221 ms and one in 4 parts of 8 MiB 309 ms.
inline uint64_t writeMinPart(const uint64_t partLimit, const bool noBlock){
    return std::min<uint64_t>((uint64_t)8 << 20, std::max<uint64_t>(1, partLimit/(noBlock ? 2 : 4)));
}
// Whether a write lent GPU memory that got no block, its parts cut to partCap (0: as planned), leaves the buffers it makes
// in its slots (WriteSlot::lentOwn): only with parts no smaller than a plan for a device short of memory has them, 16 MiB
// or the limit set. Kept with smaller parts, they made the next write like it wait for the GPU once for each small part.
inline bool writeSeatParts(const uint64_t partCap, const uint64_t partLimit){
    return !partCap || partCap >= std::min<uint64_t>((uint64_t)16 << 20, std::max<uint64_t>(1, partLimit));
}
void giveWriteSlot(Ctx &c, WriteSlot &s);

// The place of a zstd write lent GPU memory (GpuTiffScratch, keep false) among those of its context, and the offers that
// send one of them to the host while the GPU is full of them. A write refused memory for nvCOMP's compressor is compressed
// on the host, and its pair of slots then has all such a write needs: pinned staging, tables, compression buffers. With no
// lent memory the route goes with the slots, so that a later write that takes that pair by its place goes to the host too,
// although the GPU has room for it again: a GPU full of writes then runs one fewer, and each of the others ends sooner. A
// lent write's route goes with its block, so that the pair lay unused: 8 threads that wrote 3 stacks of 32 MiB each with
// 3600 MiB of a TITAN V free took 1.07 to 1.10 times as long as with no lent memory. So a write refused memory leaves an
// offer as it ends, and one later write that holds a block takes it, and that pair, instead of filling the GPU again. Such a write
// allocates nothing, on the GPU or pinned. Its block lies idle until it ends: a write that starts meanwhile and is refused
// a block for want of room is compressed on the host, as it would be with that block in use.
// An offer is left only by a write that was refused memory and then worked, while others hold memory; 4 stand at most. It
// is taken by a write that would fill the GPU again (one fewer holds memory than when it was full) while the host
// compresses no other of them (each takes a team of threads). That alone sends fewer to the host than the slots' order
// does with no lent memory, by two cases, so that an offer is also taken
//   - beside one other write on the host, once, after a write that would have filled the GPU was passed over because the
//     host compressed refused writes, and none by an offer (passedOver): by its slots that write had gone to the host;
//   - by a write that leaves the GPU one short of full, where no two writes were refused at once (mostRefused): only one
//     pair has the host's buffers then, and with no lent memory the write that takes it goes to the host however many
//     others are on the GPU.
// So the host compresses two of them at most, beside those refused. The pair must be free, whole and without GPU buffers,
// and the context not marked "cannot tell". All offers go, and what was noted of a write passed over, once none holds
// memory any more or more do than when the GPU was full (there is room again), and when a slot of a write is set aside.
// Counts and offers are the context's own, so that they end with one found reset; a child made by fork() makes no GPU call
// and so takes none.
class ZstdPlace {
public:
    // A write that holds a block and that nvCOMP is to compress: counted, or, where it may go to the host (mayHost) and an
    // offer stands for it, given the offer's pair (true: pair's two slots taken, the first the one with the host buffers)
    bool enter(Ctx &c, bool mayHost, WriteSlot** pair);
    // The pair did not hold what the write needs (the caller has given it back): counted as compressed by nvCOMP after all
    void onGpu();
    // The write was refused memory, and the host compresses it
    void refused(Ctx &c);
    // The write has ended, its slots given back, or nvCOMP does not compress it after all; worked: it wrote its file (one
    // refused memory then leaves an offer)
    void leave(bool worked = false);
    ZstdPlace() = default;
    ~ZstdPlace(){ leave(); }
    ZstdPlace(const ZstdPlace&) = delete;
    ZstdPlace& operator=(const ZstdPlace&) = delete;
private:
    void out(bool worked);   // (under the context's lock)
    Ctx* ctx = nullptr;
    bool held = false, host = false, wasRefused = false;
    int heldThen = 0;        // (how many held memory as it was refused)
};

// Sets a slot aside whose GPU work, on its stream (a write slot's also on alsoOn, the other slot's stream, whose work
// uses its buffers), may still run, and gives it back, both under c.m: no call takes it, and every GPU read and write
// in c fails at once until that work has ended (see context), however long it runs; calls in other contexts go on. A
// slot of a context found reset is dead instead: its work went with the reset.
void setAside(const Api* a, Ctx &c, Slot &s);
void setAside(const Api* a, Ctx &c, WriteSlot &s, CUstream alsoOn = nullptr);

// (under c.m, c current) Whether GPU work of an earlier call that timed out (a slot set aside) is still queued or
// running in c: its slots whose work has ended (their streams idle) are put back to use first, their buffers kept. A
// slot whose stream query fails with an error of a stream capture (900-907) counts as running; with any other error (a
// sticky error of the context) it is dead: no longer counted, so that it holds up nothing, and never used again.
// Waits for nothing (cuStreamQuery).
bool lostWorkPendingLocked(const Api* a, Ctx &c);

// Whether a slot of c is set aside (its work may still run): one atomic load, a hint unless made under c's lock. And
// the GPU reads and writes under way in the process.
bool setAsideIn(const Ctx &c);
// Whether the work of a slot set aside may still run in any context of the process: each context with a slot set aside
// is asked (under the contexts' lock and then its own, with it current), its slots whose work has ended go back to use,
// and a context found destroyed or reset is marked stale and no longer counts. A process with none set aside looks at
// each context's count only. Must not be called holding a context's lock.
bool setAsideAnywhere();
int callsInFlightCount();

// A GPU read or write under way: counted in the process from its start (releaseBuffers' test), and in its context from
// enter (freesNow, RoomTurn: the calls whose GPU work a free in that context would wait for), both to its end. enter:
// once, before the call takes a slot or queues anything in c. end(): no longer under way, its GPU work done for good (a
// tiled write, whose CPU writing then holds back no other call's frees), once only (the destructor calls it)
struct CallInFlight {
    CallInFlight();
    ~CallInFlight();
    void enter(Ctx &c);
    void end();
    // (whether it is counted in c still: entered there and not ended)
    bool countedIn(const Ctx &c) const { return counted && in == &c; }
    CallInFlight(const CallInFlight&) = delete;
    CallInFlight& operator=(const CallInFlight&) = delete;
private:
    bool counted = true;
    Ctx* in = nullptr;
};

// A buffer of a call's slot grown to at least need bytes (GPU memory, pinned host memory; the pinned one keeping its
// first keep bytes): the one it outgrew is not freed now but put in later, which freeOrKeep frees once the call's GPU
// work has ended, since a free waits for the GPU's work, an earlier part's of the same call too, which may never end.
// Both return whether the buffer had to grow (false: it was big enough). growDeviceLater makes it of grownBytes(need,
// exact) (exact: a call short of GPU memory). The old buffer goes to later only once the new one is made: a cuMemAlloc
// that fails leaves p and have as they were. With failed: such a failure stores its error there and returns true,
// throwing nothing; without it, one that fails for want of memory (CUDA_ERROR_OUT_OF_MEMORY) throws NoGpuMemory(its
// bytes, 0), and other errors GpuFail. marked: the call's context is marked "cannot tell" (see markCannotTell), where
// nothing in later is ever freed: the buffer grows to at least twice its size (exact or not), so that what its
// growth leaves in later stays under its own size (growPinnedLater too). Room for the old buffer in later is made
// before the allocation (roomFor), so that a std::bad_alloc there cannot lose the new buffer. room: the context whose room
// lock is taken for the allocation, the kernels' memory first (Ctx::roomM; s: kernelsHere's).
// (room for n more elements in v without a reallocation at the pushes: v's capacity at least doubled when short; a
// std::bad_alloc here comes before anything is changed)
void roomFor(std::vector<uint64_t> &v, size_t n);
bool growDeviceLater(const Api* a, CUdeviceptr &p, size_t &have, const size_t need, std::vector<uint64_t> &later,
                     CUresult* failed = nullptr, bool exact = false, bool marked = false, Ctx* room = nullptr, CUstream s = nullptr);
// The size of the pinned buffer growPinnedLater makes for need bytes (a quarter more, 1 MiB at least)
size_t pinnedSizeFor(const size_t need);
bool growPinnedLater(const Api* a, uint8_t* &p, size_t &have, const size_t need, std::vector<uint64_t> &later,
                     const size_t keep = 0, bool marked = false);
// A write slot's pinned staging grown to hold need bytes of a part (growPinnedLater's later and marked; returns whether it
// was grown). raw: the part's bytes as they are, which the host stages to compress or to write it. as: 1, the part is
// staged as it is (need is raw then): the slot is marked once it holds raw bytes (WriteSlot::rawStaging), and is no
// longer marked as a seated write's; 2, the packed strips of a write lent memory that got no block, which the GPU
// compressed in buffers it made in its slots: the slot is marked as such a write's (WriteSlot::seatStaging); 0, the
// packed strips of any other write: no mark is changed. The staging is made for need in every case.
bool growWriteStaging(const Api* a, WriteSlot &sl, uint64_t need, uint64_t raw, int as, std::vector<uint64_t> &later, bool marked);

// The staging of the packed strips of a write that holds a block, made once a part's compression is queued, for a slot that
// has none yet (as after gpuReleaseTiffBuffers); true when it was made. Made only once the compressed sizes were known, the
// staging of writes that started together was made one after another, as the driver makes one buffer at a time, with the GPU
// idle: 38 to 65 ms of a first burst of 24 writes of 32 MiB by 8 threads that took 490 to 650 ms on a TITAN V. beside: what the
// block holds beside the compressor's five buffers (Lent::beside), which is what the packed strips of a write like it took;
// never more than a part of raw bytes packs to at share 1024ths (Ctx::packedShare), and none while that is not known (0): of
// the whole part, it took 120 ms to make for 256 MiB that packed to next to nothing and took 19 ms in all to write. Where
// that is too little, or the driver has no room for it (nothing is thrown then), growWriteStaging makes it once the sizes
// are known.
bool stageAhead(const Api* a, WriteSlot &sl, uint64_t beside, uint64_t raw, uint64_t share, std::vector<uint64_t> &later, bool marked);

// Thrown where a part of a read or a write cannot have its GPU buffers: need more bytes of GPU memory, with freeB free
// (0: not asked). The call then makes room and works in smaller parts (see reserveDevice, makeRoom, RoomTurn and the
// calls' "again"), and fails with noMemoryText when that is not enough either.
struct NoGpuMemory : GpuFail {
    // (extra: the part of need that is nvCOMP's start, see reserveDevice; host: what had no room was pinned host memory of
    // a call's setup, see ckSetupHost)
    uint64_t need, freeB, extra;
    bool host;
    NoGpuMemory(uint64_t n, uint64_t f, uint64_t x = 0, bool h = false) : GpuFail("Not enough GPU memory"), need(n), freeB(f), extra(x), host(h){}
};

// The bytes a GPU buffer for need bytes is made with: a quarter more (1 MiB at least), so that calls that each need a
// little more than the last do not make their buffers anew each time; exact (a call short of GPU memory): need (16
// bytes at least)
size_t grownBytes(size_t need, bool exact);

// A call's count of the GPU's free memory, for the checks before its buffers are made: what it last asked of the
// driver, less what it has allocated since (known false: not asked in this call, or changed by frees since)
// found: what calls like this one found just before, 0 for none (nvKeptNow): where that has no room for the buffers and nvCOMP's start, the driver is not asked. Where
// it has, it is, so that no start goes by that figure
// looksAgain: the call looks at the room for nvCOMP's start once more, right before the start (startRoom, reads)
struct FreeCount { bool known = false; uint64_t bytes = 0; bool looksAgain = false; double lookMs = 0; uint64_t found = 0; bool made = false; };   // (lookMs: what the looks at the free memory took in all; made: a buffer was made)
// Whether that count holds bytes 8 times over for each call under way in c: memory at ease, where a call relies on its count
// and asks the driver nothing more (reserveDevice), and a read makes its buffers in turn (MakeTurn). (The calls counted: of 16
// first reads at once, each found 8 times its own buffers and nvCOMP's start free, which all of them together did not have)
bool atEase(const Ctx &c, const FreeCount &fc, uint64_t bytes);

// A GPU buffer a part needs: p of *have bytes, need of them asked (0: not needed), made of make bytes when it must
// grow and memory is at ease (a call short of memory makes it of need bytes, 16 at least)
// whole: a buffer made of the bytes asked is made in whole ones of this size (0: of the bytes)
struct Want {
    CUdeviceptr* p; size_t* have; size_t need; size_t make; size_t whole;
    Want(CUdeviceptr* p_, size_t* have_, size_t need_, size_t make_, size_t whole_ = 0) : p(p_), have(have_), need(need_), make(make_), whole(whole_) {}
};

// Whether the frees of freeOrKeep and makeRoom in c would be made now: no slot of c is set aside and no other call
// is under way in c (calls that wait for the others' end for want of GPU memory do not count: see RoomTurn). Only a
// hint, unless made under the contexts' lock. othersUnderWay: whether calls other than the caller (and those that wait)
// are under way in c.
bool freesNow(const Ctx &c);
bool othersUnderWay(const Ctx &c);

// A slot's GPU buffers let go into dev, for freeOrKeep or makeRoom to free (its pinned host memory, its stream and its
// events stay: pinning again takes far longer than making GPU buffers again); for a slot the call holds with none of
// its work queued, or an idle one under its context's lock
void dropDevice(Slot &s, std::vector<uint64_t> &dev);
void dropDevice(WriteSlot &s, std::vector<uint64_t> &dev);

// ---- Room around the buffer that nvCOMP decodes a part's zstd strips to (gpuroom.h): a long range of addresses behind it, and a shorter one in front,
// with one small block of the device's memory mapped there again and again. A strip that has the room that its headers ask for needs no following (zstdFollowed).
// Only a slot's own buffer has it, made so once following such strips in the context's reads took roomDueNs, reckoned (8 ns a sequence and 1.3 us a block, shared by the threads that follow them, as the program loses the time that passes:
// not timed, so that the same reads always go the same way), with memory at ease, and after a refusal, or once a read short of memory let it go, when it took twice as
// long as before, up to 1.28 s: reads short of memory now and then do not have it made and let go again and again. Elsewhere, and
// where the driver does not take it, such strips are followed. The buffer goes by the driver's unmapping, which waits for no work (freeAll).
// CPPTIFF_GPU_ROOM: 0, none; a number, at most so many MiB behind
constexpr uint64_t roomMost = (uint64_t)2048 << 20;
// The room around c's buffer whose first byte is p (all 0: none)
cpptiff_gpuroom::Room roomOf(const Ctx &c, CUdeviceptr p);
// The most behind a buffer that is made here (0: none is)
uint64_t roomAtMost();
// Which of the lengths that a buffer's room can have holds so many bytes in front and behind (0: none)
int roomLengthFor(uint64_t front, uint64_t behind);
// (after a part's strips were followed: the reckoned time of those that room would have served, and the longest length that one needed)
void noteFollowed(Ctx &c, uint64_t ns, int length);
// Before reserveDevice, none of the part's work queued, for a part in slot sl that needs need bytes of its buffers comp, dec, work and temp, where such room is due: sl's buffer for the
// decoded strips made anew with room, or with a longer one, or where it has room and must grow; the old one goes to dev. extra: nvCOMP's start (nvStartExtra). first: also the context's
// first, which gpuroom.h may check and which can take long: only before the part's turn to make buffers, and it is made with no lock held.
// after: the event behind the caller's work before the call, which can hold up the check's work too: the check's time limit starts only once it is done, as a read's own does. False, with everything as it was, where nothing is to be made or it cannot be
bool roomAround(const Api* a, Ctx &c, Slot &sl, const size_t need[4], uint64_t extra, FreeCount &fc, std::vector<uint64_t> &dev, CUevent after, bool first, bool now = false);
// Whether the strips of one part that are about to be followed take so long, ns by the clock and reckoned, that the room is worth making for this part alone (now, above): more than
// roomNowTimes what the room takes, whatever the buffer's size (a TITAN V: 0.3 ms once a process to check the first one, 1.2 ms to make it, 0.9 ms to let it go).
// Where the last try or making in the context took longer than that, that time: on a busy machine it can be many times as long. After refusals as much longer as the time after which it is due
constexpr uint64_t roomTryNs = 300000, roomMakeNs = 2100000, roomNowTimes = 1;
bool roomNow(const Ctx &c, uint64_t ns);

// Whether the context's slots that no call has, or its lists of buffers let go, hold GPU buffers: what makeRoom would free
bool holdsIdle(Ctx &c);
// The bytes of the buffers of the context's slots, for CPPTIFF_GPU_PROFILE: GPU memory and pinned. Not those let go but not freed yet
void heldBytes(Ctx &c, uint64_t &device, uint64_t &pinned);

// Where a call short of GPU memory makes room, with none of its GPU work queued (c current): the buffers in dev and
// host, those c kept for later and the GPU buffers of every slot of c that no call holds, reads' and writes', are
// freed now, when no slot of c is set aside and no other call is under way in c but waiting ones (freeOrKeep's test and
// locks; else dev and host are kept in c for later). Returns whether the frees were made now. Asks the driver nothing:
// the caller asks after. Throws, nothing freed, where the wait for what is queued beside the call's parts runs out (see
// CallSlots).
bool makeRoom(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host);

// GPU buffers of a call's slot made together, before any of the GPU work that uses them is queued. Returns false, with
// no driver call, when none of the n must grow (every part of a warm call); true when it allocated. tight (a call
// short of GPU memory, none of its GPU work queued): the buffers that are too small are let go first and makeRoom is
// called (freedIdle: whether it freed). Then the bytes to allocate are counted against fc; the driver is asked
// (askFreeMemory) only when fc is not known or says they do not fit. If they fit with their quarter (make) they are
// made so; if only the exact bytes fit, exact is set and they are made exactly, as they are once exact or tight is
// set; if not even those, NoGpuMemory(the exact bytes, the free memory) is thrown before any is made. An allocation
// that fails for want of memory all the same throws NoGpuMemory(its bytes, 0): the buffers made before it stay.
// Outgrown buffers go to dev. extra: bytes that must be free beyond the buffers (nvStartExtra: nvCOMP's start at a
// context's first use of it), counted with them in every comparison and thrown with them in NoGpuMemory; with extra
// the driver is asked also when no buffer must grow, and false is returned when none did. A buffer's old one goes to dev
// only once its new one is made (room for it in dev made before the allocation). In a context marked "cannot tell",
// where nothing in dev is ever freed: no buffer is let go before the new ones are made (tight sets exact only), and
// each grows to at least twice its size, exactly or not as elsewhere (else NoGpuMemory of those sizes).
// The free memory is asked, and the buffers made, under c's room lock, the kernels' memory taken back first (kernelsHere, on s).
// spare: bytes of the device that must stay free beside the buffers and extra (lentWriteSpare), counted with them in
// every comparison and thrown with them in NoGpuMemory; with spare the driver is asked whenever a buffer must grow.
bool reserveDevice(const Api* a, Ctx &c, CUstream s, const Want* w, size_t n, bool tight, bool &exact, FreeCount &fc,
                   std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool &freedIdle, uint64_t extra = 0, uint64_t spare = 0);
// What a write lent GPU memory leaves free on the device beside the buffers it makes itself for the GPU's compressor (in
// its slots or its own: a write that got no block, or more than its block holds). The other calls under way need a
// little device memory whatever compresses their strips: a write slot that is not set up yet makes its stream and events
// there, and each write its strip tables. A write that took the device's last pages for its own buffers (394 of 397.6
// MiB free, in a new process) left four of the other seven writes of its round short for their setup: each waited for
// its turn alone, and the calls behind them at the gate (rounds of 0.9 to 1.4 s where others took 0.55 s). With 8 MiB
// left, as with 4 and with 16, no call waited so in 33 new processes of 3 rounds each where the buffers just fit; a
// bigger spare only widens the range of free memory in which such a write compresses on the host instead. None with
// CPPTIFF_GPU_STRICT, where such a write would fail rather than compress on the host. The Python wrapper leaves 16 MiB
// beside a block the device must give (_LEND_WRITE_SPARE).
constexpr uint64_t lentWriteSpare = (uint64_t)8 << 20;

// The turn of a call that found too little GPU memory even for its smallest part while other calls were under way in its
// context: it waits (wait(c, ...)), with none of its GPU work queued and its slots' GPU buffers let go, until every other
// call in c has ended or waits too, and then goes on alone in c (calls in other contexts are neither waited for nor
// held); the others that wait go on one by one as it ends, in no set order. A call that
// has its turn keeps it to its end (the object outlives the call's frees and ends before its CallInFlight). Calls
// that find the memory they need never come here. While it waits, and until madeRoom (called once a reservation of the
// call has made its buffers; else as the call ends), new calls in c wait at their entry (waitAtGate), so
// that the calls under way end and the waiting call, alone, frees the library's idle buffers and makes its own before
// they take the memory freed.
struct RoomTurn {
    bool held = false;
    bool wanting = false;   // (it raised the gate's counter, see roomWantedNow)
    size_t waitedAt = 0;    // (the first unit of the part the call last waited for, see mayWait)
    Ctx* ctx = nullptr;
    RoomTurn() = default;
    ~RoomTurn();
    RoomTurn(const RoomTurn&) = delete;
    RoomTurn& operator=(const RoomTurn&) = delete;
    // Waits up to seconds (0: no limit), less what the call has waited (WaitScope), for the other calls in c; false when
    // they were still under way then (the gate's counter lowered again)
    bool wait(Ctx &c, double seconds);
    // Whether a call may wait (again) for the part whose first unit is first (waited: it has waited before): the first
    // time, and once it has its turn, for a part past the one it last waited for. "Past", not "another": a call can then
    // never go back and forth between two parts and wait at each, however its parts are planned anew (as cpp-zarr's)
    bool mayWait(const bool waited, const size_t first) const { return !waited || (held && first > waitedAt); }
    // The call has tried again after its wait: new calls no longer wait at their entry for it (a test of one bool of the
    // call's own when it did not wait)
    void madeRoom(){ if(wanting) lower(); }
private:
    void lower();
};

// For tests, in reserveDevice: CPPTIFF_GPU_TEST_FAIL=devalloc:<i> refuses buffer i of every reservation (99: every
// buffer) as the driver does a device with no memory, although it reports the memory free, and says each refusal on
// stderr; busythen:0 has each reservation that makes room while the call is tight (it lets its too small buffers go
// and makes room: reserveDevice's own makeRoom) find another call under way (nothing freed), which is gone when the
// call's ladder makes room itself; it does nothing to other reservations. With them a call's ladder is walked to its end (tests/gpulendtest.cpp, L10).
// For tests (CPPTIFF_GPU_TEST_FAIL=turndelay:0): a call that holds its turn sleeps 0.3 s where a reservation of its has
// just failed, before it tries again, so that a call at the gate would pass it then if the gate were down (2.5a)
void turnDelay(const RoomTurn &turn);

// The entry gate, per context. roomWantedNow(c): whether a call short of GPU memory in c waits for the calls under way
// there to end, or has not yet tried again after that wait (see RoomTurn): one relaxed atomic load. waitAtGate(c, s):
// before a call counts as under way in c, when roomWantedNow(c), waits until no call in c wants room any more, or s
// seconds have passed (0: no limit), so that the calls under way end and the waiting call, alone, frees the library's
// idle buffers and makes its own; then the call goes on as before. It never fails a call and makes no CUDA call. The
// call's limit at the gate is gateSeconds(bytes): CPPTIFF_GPU_TIMEOUT, or 30 s plus 1 per 50 MB of the call's bytes
// when known (a write's data; a read's files are not opened yet: 0, so 30 s), and that default too where
// CPPTIFF_GPU_TIMEOUT is 0: the gate always has a limit (the waiting call's own wait has none then).
bool roomWantedNow(const Ctx &c);
void waitAtGate(const Ctx &c, double seconds);
double gateSeconds(uint64_t bytes);

// The error (without CPPTIFF_GPU_ERROR_PREFIX: throw it as GpuFail) of a read or write ("read", "write") in c that the
// GPU lacks the memory for: what is needed more, what is free, whether the library freed its own idle buffers first
// (freed; if not, why: a slot of c set aside, else other calls under way; c null, a call that failed before it had its
// context: other calls, or with setup that it has made none there), and what gives memory back (torch.cuda.empty_cache() left out while work is set aside in any
// context of the process: it frees every GPU's cache and would wait for that work). smallest: its parts
// were cut down to the smallest (false: memory a smaller part would not help with). several: a read of several files.
// setup: the call's slot setup had no room (see setupWithRoom): "(<freeB> MiB free, for its setup)", need not said.
// startExtra: the part of need that is nvCOMP's start ("(<n> MiB of it for nvCOMP's start on this GPU)"), 0: none.
// host (with setup): what the setup had no room for was pinned host memory (ckSetupHost): "Not enough pinned host
// memory for this read (cuMemHostAlloc, for its setup): ...", and what gives host memory back. lent: the call had a
// GpuTiffScratch with keep false (in Python, a read into or a write from PyTorch or CuPy memory, which the wrapper may
// run once more with memory from that library's allocator), and lentBytes bytes lent (0: none): ", <n> MiB lent to it"
// inside the parentheses, and in place of the cache advice that such a caller can ask its allocator again.
std::string noMemoryText(const Ctx* c, const char* what, uint64_t need, uint64_t freeB, bool freed, bool smallest, bool several,
                         bool setup = false, uint64_t startExtra = 0, bool host = false, bool lent = false, uint64_t lentBytes = 0);
// The same of a call whose context could not be set up for want of GPU memory (context()'s NoGpuMemory, with freeB free):
// the setup's text, and for a caller that lends the setup's give-back words, at most once a second a process, as there is
// no Ctx to keep the time in
std::string noContextText(const char* what, uint64_t freeB, bool several, bool lending);

// ---------------------------------------------------------------- GPU memory lent to a call (GpuTiffScratch)
// (cpp-zarr's, with its layOut named placeLent here: gpureadtiff.cpp has a layOut of its own)
// 4 KiB aligned (the buffers laid out in lent memory)
inline uint64_t al4k(uint64_t n){ return (n + 4095) & ~uint64_t(4095); }

// A part's GPU buffers as the call uses them: pointers and their bytes, which point into the call's lent memory, at the
// slot's own buffers, or at buffers made for the call alone (freed at its end). The call's own: never put in a slot's
// fields, which the library's own frees and lists reach (growDeviceLater, the later lists, dropDevice, releaseBuffers).
struct PartBufs {
    CUdeviceptr p[7] = {0, 0, 0, 0, 0, 0, 0};
    size_t b[7] = {0, 0, 0, 0, 0, 0, 0};
    // (where they are: 0 the slot's own, 1 the lent memory, 2 the call's own)
    int from = 0;
};

// The bytes buffers of n sizes take laid out in lent memory, each 4 KiB aligned (0: a buffer not needed)
inline uint64_t lentBytes(const size_t* need, const size_t n){
    uint64_t t = 0;
    for(size_t i = 0; i < n; i++) if(need[i]) t += al4k(need[i]);
    return t;
}
// The buffers of n sizes laid out from at (each 4 KiB aligned; 0: a buffer not needed, left 0)
inline void placeLent(PartBufs &v, const CUdeviceptr at, const size_t* need, const size_t n){
    CUdeviceptr q = at;
    for(size_t i = 0; i < n; i++){
        v.p[i] = need[i] ? q : 0;
        v.b[i] = need[i];
        q += need[i] ? al4k(need[i]) : 0;
    }
    v.from = 1;
}

// What a read's part takes of lent memory: its front, which holds what the library itself reads and goes by (the statuses and sizes that nvCOMP reports,
// the stored bytes, the tables and nvCOMP's pointers), and the rest, its decoded strips, the end room and nvCOMP's work memory. need: the
// bytes of its staging, decoded strips, work and temporary buffers
struct LentPart {
    uint64_t front = 0, rest = 0;
    LentPart() = default;
    LentPart(const uint64_t f, const uint64_t r) : front(f), rest(r) {}
};
inline LentPart lentPart(const size_t need[4]){
    LentPart p;
    p.front = al4k(need[0]) + al4k(need[2]);
    p.rest = al4k(need[1]) + al4k(need[3]);
    return p;
}
// The bytes of a block for n parts of a read, two next to each other in flight, or one after another (inTurn), each as big a front as the
// biggest: THE one sum, by which blocks are asked for, planned for and told as needed (with the alignment inside a block of any alignment, up
// to 4 KiB at each end). 0 for no parts
inline uint64_t lentBlock(const LentPart* p, const size_t n, const bool inTurn){
    uint64_t front = 0, rest = 0, prev = 0;
    for(size_t i = 0; i < n; i++){
        front = std::max(front, p[i].front);
        rest = std::max(rest, p[i].rest + (inTurn ? 0 : prev));
        prev = p[i].rest;
    }
    return front || rest ? (n > 1 && !inTurn ? 2 : 1)*front + rest + 8192 : 0;
}
// A read's part in its place: its front at one address, the rest at another
inline void placePart(PartBufs &v, const CUdeviceptr front, const CUdeviceptr rest, const size_t need[4]){
    v.p[0] = front;
    v.p[2] = front + al4k(need[0]);
    v.p[1] = rest;
    v.p[3] = need[3] ? rest + al4k(need[1]) : 0;
    for(int i = 0; i < 4; i++) v.b[i] = need[i];
    v.from = 1;
}

// The GPU memory lent to one call (GpuTiffScratch), and what the call needed: the places in flight (up to two; an owner
// each, a read's slot (1, 2), a write's buffers its parts share (1) and the packed strips of the part packing (2)) laid
// out in it, the first from its start and the second from its end, so that the two fit whenever their bytes do together,
// whichever ends first. A read's block has the fronts of its parts (LentPart) before both places, as many as it has parts in flight, so that
// what it goes by lies before all strips: front 1 | front 2 | strips 1, end room, work 1 | (free) | strips 2, end room, work 2
struct Lent {
    CUdeviceptr lo = 0, hi = 0;      // (the block's room, 4 KiB aligned inside it: none when lo == hi; a read's: behind its fronts)
    CUdeviceptr front0 = 0;          // (a read's: where its fronts begin, how many there are, and the bytes of each)
    int fronts = 0;
    uint64_t frontEach = 0;
    CUdeviceptr endLo = 0, startHi = 0;
    uint64_t ownerLo = 0, ownerHi = 0;
    uint64_t used = 0, needed = 0;
    // (what each place in flight needs, laid out: the most of their sum is needed)
    uint64_t wantOwner[2] = {0, 0}, wantBytes[2] = {0, 0}, wantFront[2] = {0, 0};
    void set(const void* base, const uint64_t bytes){
        if(!base || !bytes) return;
        const CUdeviceptr b = (CUdeviceptr)(uintptr_t)base, e = (b + bytes) & ~CUdeviceptr(4095);
        lo = al4k(b);
        hi = e > lo ? e : lo;
    }
    bool has() const { return hi > start(); }
    uint64_t room() const { return hi - start(); }
    CUdeviceptr start() const { return fronts ? front0 : lo; }
    // A read's: n fronts of each bytes put off the block's beginning. Only while no place is out (empty); false where the block does not hold them
    bool empty() const { return !ownerLo && !ownerHi; }
    bool setFronts(const int n, const uint64_t each){
        const CUdeviceptr at = start();
        if(!empty() || hi < at || (uint64_t)n*each > hi - at) return false;
        front0 = at;
        fronts = n;
        frontEach = each;
        endLo = lo = at + (uint64_t)n*each;
        startHi = hi;
        return true;
    }
    // A read's part in the block, as take: where its front and its rest go. With one front there is one part at a time in the block, whatever room
    // the strips of another would have
    bool takePart(const uint64_t owner, const LentPart &p, CUdeviceptr &front, CUdeviceptr &rest){
        leave(owner);
        if(!fronts || p.front > frontEach || (fronts == 1 && !empty())) return false;
        rest = take(owner, p.rest);
        front = front0 + (fronts > 1 && ownerHi == owner ? frontEach : 0);
        return rest != 0;
    }
    void wantPart(const uint64_t owner, const LentPart &p){ count(owner, p.rest, p.front); }
    // A place of owner needs n bytes (laid out): counted, beside the other place in flight, in needed
    void want(const uint64_t owner, const uint64_t n){ count(owner, n, 0); }
    void count(const uint64_t owner, const uint64_t n, const uint64_t front){
        int k = wantOwner[0] == owner ? 0 : wantOwner[1] == owner ? 1 : wantOwner[0] == 0 ? 0 : 1;
        wantOwner[k] = owner;
        wantBytes[k] = n;
        wantFront[k] = front;
        needed = std::max<uint64_t>(needed, wanted());
    }
    uint64_t wanted() const {
        const LentPart p[2] = {{wantFront[0], wantBytes[0]}, {wantFront[1], wantBytes[1]}};
        const int from = wantOwner[0] ? 0 : 1, n = (wantOwner[0] != 0) + (wantOwner[1] != 0);
        return lentBlock(p + from, (size_t)n, false);
    }
    // Where n bytes for owner go in the block, or 0 when they do not fit beside the other place in it (a place owner
    // held before is let go first: its part has ended; what owner wants stays counted)
    CUdeviceptr take(const uint64_t owner, const uint64_t n){
        leave(owner);
        if(!has() || !n) return 0;
        const CUdeviceptr top = ownerHi ? startHi : hi, bottom = ownerLo ? endLo : lo;
        if(!ownerLo && n <= top - lo){
            ownerLo = owner;
            endLo = lo + n;
            note();
            return lo;
        }
        if(!ownerHi && hi >= bottom + n){
            ownerHi = owner;
            startHi = hi - n;
            note();
            return startHi;
        }
        return 0;
    }
    // Whether owner's place got n bytes more (laid out): at its end where it is at the block's start, at its start where it is at the
    // block's end, so what is in it stays where it is; false where the other place leaves no room for them
    bool grow(const uint64_t owner, const uint64_t n){
        if(owner && ownerLo == owner && n <= (ownerHi ? startHi : hi) - endLo) endLo += n;
        else if(owner && ownerHi == owner && n <= startHi - (ownerLo ? endLo : lo)) startHi -= n;
        else return false;
        note();
        return true;
    }
    // Whether owner's place is the one at the block's end
    bool atEnd(const uint64_t owner) const { return owner && ownerHi == owner; }
    // owner's place in the block let go
    void leave(const uint64_t owner){
        if(!owner) return;
        if(ownerLo == owner){ ownerLo = 0; endLo = lo; }
        if(ownerHi == owner){ ownerHi = 0; startHi = hi; }
    }
    // owner's part has ended: its place, and its count in needed, given back
    void give(const uint64_t owner){
        if(!owner) return;
        leave(owner);
        for(int k = 0; k < 2; k++) if(wantOwner[k] == owner){ wantOwner[k] = 0; wantBytes[k] = wantFront[k] = 0; }
    }
    // The call turned to another route (a read to the CPU for want of nvCOMP's start): needed counts from the places in
    // flight now on, and no longer what the parts of the route it left wanted
    void restart(){ needed = wanted(); }
    // What the block holds beside owner's place at its start, whoever uses it now (0 when owner has none there)
    uint64_t beside(const uint64_t owner) const { return owner && ownerLo == owner ? hi - endLo : 0; }
    void note(){ used = std::max<uint64_t>(used, (uint64_t)fronts*frontEach + (ownerLo ? endLo - lo : 0) + (ownerHi ? hi - startHi : 0)); }
};

// Whether lent memory (base, bytes) is GPU device memory of context ctx (made current), at its first and its last byte;
// if not, why (said before anything of the call is queued): "is not GPU device memory", "is not GPU memory of a CUDA
// context (...)", "is not on the GPU of the call's memory (another CUDA context)"
bool lentMemoryOk(const Api* a, const void* base, uint64_t bytes, CUcontext ctx, std::string &why);

// What CPPTIFF_GPU_PROFILE's line says of a call's lent memory (scratch null: nothing): " | lent <n> MiB[ (keep)]: used
// <n>, needed <n>, made its own <n> MiB; its slots hold <n> MiB" (own: the buffers the call made for itself alone; slots:
// the GPU buffers its two slots hold as it ends)
std::string lentProfile(const GpuTiffScratch* scratch, const Lent &lent, uint64_t needed, uint64_t own, uint64_t slots);

// For a call's slot setup (its streams, events and pinned check buffer): ck, but CUDA_ERROR_OUT_OF_MEMORY throws
// NoGpuMemory(0, 0), which setupWithRoom takes as a shortage. ckSetupHost: the same for the setup's pinned host memory
// (cuMemHostAlloc), whose shortage is taken the same way (the library's kept pinned buffers are freed with its GPU
// buffers) and whose error names pinned host memory (cpp-zarr's c15b38d)
void ckSetup(const Api* a, CUresult r, const char* what);
void ckSetupHost(const Api* a, CUresult r, const char* what);

// A call's slot setup (setup: the streams, events and the pinned check buffer it makes before its first reservation,
// with ckSetup; nothing of its part work queued), short of GPU memory like a reservation: when setup runs out of memory,
// what it made stays in the slots (they keep their streams and events for later calls) and room is made as for a part:
// the call's own slots' GPU buffers (dropOwn) and the library's idle ones freed when no other call is under way, else,
// once, a wait for the other calls (turn, up to timeout) and then the frees; then setup runs once more, and if it still
// has no room the call fails (noMemory set: it keeps no GPU buffer) with noMemoryText's setup text (its pinned host
// memory's, when that is what had no room: ckSetupHost), and for a caller that passed lent memory (scratch) the
// setup's give-back words (setupGiveBack). Other errors of setup are thrown as they are. what: "read" or
// "write"; several: a read of several files.
template <typename Setup, typename Drop>
void setupWithRoom(const Api* a, Ctx &c, Setup setup, Drop dropOwn, RoomTurn &turn, double timeout, const char* what, bool several,
                   std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool &freedIdle, bool &noMemory, bool &memChanged,
                   bool scratch = false){
    try{ setup(); return; }
    catch(const NoGpuMemory&){}
    memChanged = true;
    dropOwn(dev);
    freedIdle = makeRoom(a, c, dev, host);
    if(!freedIdle && turn.wait(c, timeout)) freedIdle = makeRoom(a, c, dev, host);
    bool pinned = false;
    try{
        setup();
        turn.madeRoom();
        return;
    }
    catch(const NoGpuMemory &e){ pinned = e.host; turn.madeRoom(); }
    noMemory = true;
    // (a caller that lends can give its allocator's cache back for the setup: setupGiveBack)
    throw GpuFail(noMemoryText(&c, what, 0, pinned ? 0 : askFreeMemory(a, c), freedIdle, false, several, true, 0, pinned) +
                  (pinned ? std::string() : setupGiveBack(c, scratch)));
}

// At a call's end (c current), once its GPU work has ended or its slots are set aside: the buffers it let go (dev,
// host) freed, with those c kept before, unless a slot of c is set aside or another call is under way in c (a free
// waits for the GPU work of its context, theirs too, which may be stuck: then they are kept in c, and freed by a later call in c that ends
// alone with none set aside, or by releaseBuffers). Slots set aside in other contexts do not matter: their work is not
// waited for here. The check is made under the contexts' lock, which every call takes
// in context() before any of its GPU work, and c's lock, which is held through the frees, so that a call in c that
// starts meanwhile waits for a slot until they are done, while calls on other GPUs go on (the contexts' lock is let go
// before the frees). When c's lock is not free (another call's frees hold it), the contexts' lock is let go, c's waited
// for, and the buffers kept in c for later, freed by a call that ends alone. trimPinned (a read decoded on the host):
// also the pinned buffers above half of keptPinnedCap() of every idle slot of c that a part decoding on the host last
// grew (Slot::hostGrown), its own and those overlapping reads left, when the frees are made now; those GPU-decoded
// parts grew stay, as 1.8.2 kept every one. keepUpTo (soloPinnedKeep's): the buffers up to this many bytes, and never
// more than keptPinnedCap(), stay too. Then, after both locks are let go: when the call allocated (changed) or this
// freed anything, the free memory is asked again and kept (askFreeMemory), or forgotten while a slot of c is set
// aside (its work may still run), or as a read ends (read) while another call is under way in c; a read that only freed
// asks nothing where none is kept. Where the call allocated nothing, what the frees gave back is added to the figure kept,
// the driver not asked, if it says the buffers' sizes; a context found reset asks nothing. Calls that wait for the others' end for want
// of GPU memory (RoomTurn) do not count as under way here. idle (a call that failed for want of GPU memory): when the
// frees are made now, the GPU buffers of c's idle slots, reads' and writes', are freed with them.
// ending: the call's own entry in the counts, for the frees at its end. The frees are made when no other call is under
// way, and the call leaves the counts here, under the context's lock: after its frees, or as it keeps its buffers for
// later. Left to leave them once it had returned, a call that ended in the same moment as another saw that one under
// way, as that one saw it, and neither freed: what they left, up to a write's whole set of GPU buffers, stayed until a
// later call ended alone. It stays counted through its frees, so that a call that waits for the others' end (RoomTurn)
// goes on only once they are made; where the context's lock was held it looks once more, counted still; and a call that
// has left the counts already and comes here again frees only when no call at all is under way.
void freeOrKeep(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool trimPinned = false,
                uint64_t keepUpTo = 0, bool changed = false, bool idle = false, CallInFlight* ending = nullptr, bool read = false);

// The pinned buffer a read keeps for a part of one unit (strip or tile), staging staging bytes, as it ends alone (the
// keepUpTo of freeOrKeep): where that unit is decoded on the host and alone stages more than the read's parts may
// (partLimit), the buffer it needs (pinnedSizeFor), up to the whole of the cap, not half of it, as the next read of such
// a file needs it again; 0 otherwise, for a unit that needs more than the cap (pinned anew each call, as in 1.9.0) and
// with a cap of 0.
uint64_t soloPinnedKeep(bool decodedOnHost, size_t units, uint64_t staging, uint64_t partLimit, uint64_t cap);

// The pinned host memory a GPU read decoded on the host keeps for the next read: each slot's buffer only up to half of
// it (two slots are in flight), or up to all of it for a strip or tile that alone stages more than the read's parts
// may (soloPinnedKeep), so that each buffer kept is at most the cap (two for each read under way at once); none with a
// cap of 0. CPPTIFF_GPU_KEEP_MB (MB, read once; fractions taken, below 0 meaning 0), by default 1024
// MB or an eighth of the memory the process may use, whichever is less (cpp-zarr's CPPZARR_KEEP_MB's rule); text that is
// not a number (as "1G") is warned about once and the default used.
// keptPinnedCapFrom: the cap for the variable's text e (nullptr or empty: the default), read anew.
uint64_t keptPinnedCap();
uint64_t keptPinnedCapFrom(const char* e);
// The memory the process may use: the machine's, its cgroup's limit and its address-space limit, the least of them
uint64_t memoryBudget();

// Waits for the GPU's work up to ev, failing after timeout seconds (0: no limit) with timeoutText; with after, the
// clock starts once after has completed (the caller's work queued before the call: only the call's own work is timed).
// what: "read" or "write". waitForAll: every one of ev[0..n) (null ones left out), with one clock for all of them.
void waitFor(const Api* a, CUevent ev, double timeout, const char* what, CUevent after = nullptr);
void waitForAll(const Api* a, const CUevent* ev, size_t n, double timeout, const char* what, CUevent after = nullptr);

// The error of a read or write ("read", "write") whose GPU work did not finish within timeout seconds: it starts with
// "the GPU did not finish this <what> within CPPTIFF_GPU_TIMEOUT (<timeout> s); its work may still write into out" (a
// write: "read the data")
std::string timeoutText(const char* what, double timeout);

// The error of a read or write whose wait for its GPU work ended in a CUDA error (cudaError) rather than the clock:
// "could not confirm that the GPU finished this <what> (<error>); its work may still write into out" (a write: "read
// the data"). Callers match either on "its work may still write into out" or "its work may still read the data".
// work false, for a call that had queued no part work on its slots' streams (only their waits for the caller's event),
// so that nothing of it can touch the caller's memory: "could not confirm that the streams of this <what> are idle
// (<error>); it had queued no GPU work, so nothing of it writes into out" (a write: "reads the data"), which does not
// say that work may run; its buffers are set aside all the same.
// An error that ended the context (errorText's contextEndedText in cudaError) is said so: "this <what> ended with a CUDA error
// (<error>) after which nothing in this process can use the GPU any more, ...", with "(its work may still write into out)" (a
// write: "read the data") at its end; with work false "this <what> found a CUDA error (<error>) of other GPU work of this program, after which ...".
std::string unconfirmedText(const char* what, const std::string &cudaError, bool work = true);

// The errors of a read or write ("read", "write") given a stream it cannot follow, said before anything is queued
// (checkCallerStream): the stream is being captured into a CUDA graph (invalidated: a capture an earlier error has
// invalidated); or it is the legacy default stream while a stream that synchronizes with it (one not made
// non-blocking) is being captured in its context. The words are cpp-zarr's, so that one pattern matches both libraries.
std::string capturingStreamText(const char* what, bool invalidated);
std::string legacyCaptureText(const char* what);

// Before a call records its event on the caller's stream (the first thing it puts there): throws GpuFail, with nothing
// queued and without touching a capture under way, when CUDA would refuse that event in every capture mode and
// invalidate the capture. cuStreamIsCapturing only looks: it says that stream is being captured (its status: 1 active, 2
// invalidated), and for the legacy default stream it fails with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906) while a stream
// that synchronizes with the legacy stream is being captured in the context. (An event recorded on a stream that is
// being captured is a captured event, and a stream that waits for one joins the capture: the call's work on its slots'
// streams would be captured instead of run, and the capture invalidated. The legacy default stream takes nothing while
// it would depend on a captured stream.) Anything else it answers is left to cuEventRecord, as before. The context must
// be current. what: "read" or "write".
void checkCallerStream(const Api* a, CUstream stream, const char* what);
// The same as a question: whether neither is so
bool streamFree(const Api* a, CUstream stream);

// Whether message says that a call's GPU work may still run (timeoutText, unconfirmedText)
bool saysWorkMayRun(const std::string &message);

// The error a GPU read or write ("read", "write") returns: err, after "<lostWhy>: " when the call's GPU work may still
// run (lost) and err does not say so already, with CPPTIFF_GPU_ERROR_PREFIX in front when err had it or lost is set
std::string gpuCallError(std::string err, const std::string &lostWhy, bool lost, const char* what);

// The seconds a GPU read or write waits for its own GPU work before it fails: CPPTIFF_GPU_TIMEOUT (0: no limit), or dflt
// when it is unset or empty, and also when it is not a number of seconds of 0 or more (said once in a process on
// stderr)
double gpuTimeout(double dflt);
// For its life, on this thread: the event after which the time limit of gpuroom.h's check starts (null: at once)
struct RoomWaitAfter { explicit RoomWaitAfter(CUevent after); ~RoomWaitAfter(); };

// Launches f on a grid of gx x gy blocks of bx x by threads on stream s (NoKernelMemory: no GPU memory for it to run in)
void launch(const Api* a, CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, CUstream s, void** args);

// The environment variable name as a whole number of at most most (dflt when unset or empty, and also, with a warning,
// when it is not a whole number of 0 or more; most when it is more)
uint64_t envNumber(const char* name, uint64_t dflt, uint64_t most = ~0ull);

// Whether calls say on stderr where their time went (CPPTIFF_GPU_PROFILE, read at each call): not where it is unset, empty or 0
bool profileOn();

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
// stays after it. That wait runs with the thread's capture mode relaxed (CaptureRelaxed), and is refused, with
// checkCallerStream's error for what ("read", "write"), while that per-thread stream is being captured.
void* streamForHandOff(void* stream, const char* what);

// Prints, once in a process, that nvCOMP is not available (why) and that GPU reads and writes decode and encode zstd and
// deflate strips on the CPU instead: called when a read or write does so for that reason only
// (what: what goes to the CPU, by default "GPU reads and writes decode and encode zstd and deflate strips")
void noteNoNvcomp(const std::string &why, const char* what = nullptr);

// Prints, once in a process, that a GPU write compressed its zstd strips on the CPU because the GPU had too little
// memory for nvCOMP's compressor (need more bytes needed, freeB free), and that CPPTIFF_GPU_STRICT=1 makes such writes
// fail instead. nvcompNoted stays as it was: nvCOMP is there.
void noteHostForMemory(uint64_t need, uint64_t freeB);

// Whether a GPU read or write of the process has gone to the CPU for want of nvCOMP (noteNoNvcomp), and why
bool nvcompNoted(std::string* why);

// Whether the loaded nvCOMP runs on a GPU of compute capability cc (major * 10 + minor; 0 when not known) under this
// driver: a build of it for CUDA 13 or later (nvcompGetProperties' CUDA version) needs 7.5 (Turing) or newer, the oldest
// CUDA 13 supports (on a Volta GPU, TITAN V or V100, it failed at its first call), and a driver for that CUDA version or
// a later one; why says so when not, and how to get one that runs. (Where it does not run, GPU reads and writes on that
// GPU do without nvCOMP. A later CUDA version that drops Turing too would pass this check and fail at its first call, as
// an error: its floor is not known yet.)
bool nvcompRunsOn(const Api* a, int cc, std::string &why);

// The compute capability of device ordinal dev (major * 10 + minor), 0 when the driver does not say
int computeCapability(const Api* a, CUdevice dev);

// Why a GPU of compute capability cc cannot run cpp-tiff's GPU code: its kernels are PTX for compute capability 7.0
// (Volta), which an older GPU cannot load
std::string oldGpuText(int cc);

// For tests (CPPTIFF_GPU_TEST_FAIL=<where>:<n>): throws Fail at the nth time (from 0) a read or write passes where
// (a GPU read's "part": after queuing part n's GPU work, before its event)
void testFailure(const char* where, uint64_t n);
// Whether CPPTIFF_GPU_TEST_FAIL is <where>:<n>, or holds it among hooks separated by commas (for tests: "writetimeout:n",
// a write's part n timing out; "nvsilent:n", nvCOMP's calls for part n of a read or a write not made and taken as 0;
// "nvcount:0", nvCOMP taken for a build zstdwork.h was not compared with, see zstdCountVersion;
// "nvcount:1", every zstd frame taken for one whose need is not known;
// "trees:0", every zstd frame refused whose Huffman trees are followed to the end (a part in lent memory);
// "countestimate:<percent>", "countreserve:<KiB>" and "countcold:0", ":1" or ":2", for a read planned by the count: tempAsk and zstdNeedPerByte in gpureadtiff.cpp; "halfcpus:<n>", as if its
// threads could run on n CPUs, for the halves of a zstd read: mayHalve there;
// "lendsays:0", "sayslend:0" or ":1", "fixzero:<ms>", "fixlent:<ms>", "sleepcount:0", "readin:0", "memory:0" or ":1", "nap:<us>", "slowread:<ms>" and "paused:0", for a read that may ask its lender:
// askToLend in gpureadtiff.cpp and lendask.h)
bool testHook(const char* where, uint64_t n);
// The number n of a hook <where>:<n> that is set, dflt where none is
uint64_t testHookNumber(const char* where, uint64_t dflt);
// The library's switch for reads that borrow GPU memory from their caller (GpuTiffScratch's points 13 and 15): where a forecast says that borrowing is faster. For tests,
// CPPTIFF_GPU_TEST_FAIL=borrow:<n>: 0 never, 1 always, 2 as shipped, 3 the question of point 13
enum Borrow { BorrowNever = 0, BorrowAlways = 1, BorrowForecast = 2, BorrowOldQuestion = 3 };
int borrowSwitch();
// Whether this thread is one that a read asks its caller on, and is in the caller's lend or back now (lender_form.h): a read made there asks nobody
bool &insideQuestion();
// For tests: the locks that calls in c and the process hold now, by name, each tried for a second at most (from a thread that holds none). A lock
// that a GPU read or write takes must be here: no read may hold one while it asks its caller for memory
std::string heldLocks(Ctx &c);
// The number the system gives the calling thread (Linux: gettid's)
uint64_t threadNumber();
// Whether work set aside in any context of device may still run (gpuTiffSetAsideOn): 1 yes, 0 no, -1 cannot tell (a
// context of the device marked so, or a query failed). Two atomic loads when nothing is set aside or marked anywhere;
// else, under the contexts' lock, each context of the device with a slot set aside is checked valid (else marked stale
// and passed over), made current and its streams asked (stillLost) with its lock tried, never waited for: waiting for no
// GPU work
// a: the driver table, its capture mode exchanged first (CaptureRelaxed) and given back as the query ends, so that a CUDA
// graph capture in another thread stays valid; null: -1 once past the counts
int setAsideOn(const Api* a, int device);
// A context marked "cannot tell" for setAsideOn (cleared when the context is found reset or destroyed): no lock taken,
// the process's count of marks raised on the first mark only
void markCannotTell(Ctx &c);
// Whether nothing is set aside or marked anywhere in the process (gpuTiffNothingSetAside): two atomic loads
bool nothingSetAside();
// What a read's or write's body tells its entry point (gpuReadTiff, gpuWriteTiff, which every call reaches): its context,
// once known, and how many of its slots it set aside. The entry point marks that context "cannot tell" when the call's
// error says its work may still run and it set no slot aside (untold), or when an exception leaves the body after the
// context was known (escaped, then rethrown)
struct CallMark {
    Ctx* ctx = nullptr;
    int setAside = 0;
};
void markUntold(const CallMark &mk, uint8_t result, const std::string &err);
void markEscaped(const CallMark &mk);
// (for tests: how many queries went past the atomic read)
uint64_t setAsideOnSlowQueries();
// CPPTIFF_GPU_TEST_FAIL read once for a GPU read or write call: made at the call's start, on its thread, testHook and
// testFailure there read the copy it holds and never the environment (a hook asked on another thread, with no such
// scope, reads the environment). Tests that set the variable between calls are seen by the next call
// (made in the read's inner function, on the thread that runs it: a forked child's on the thread its call is handed to)
struct HookScope {
    std::string hooks;
    const std::string* prev;
    HookScope();
    ~HookScope();
    HookScope(const HookScope&) = delete;
    HookScope& operator=(const HookScope&) = delete;
};

// c current on this thread for the scope's life
struct CtxScope {
    const Api* a;
    bool pushed = false;
    CtxScope(const Api* api, CUcontext c) : a(api){ pushed = a->cuCtxPushCurrent(c) == 0; }
    ~CtxScope(){ if(pushed){ CUcontext was = nullptr; a->cuCtxPopCurrent(&was); } }
    CtxScope(const CtxScope&) = delete;
    CtxScope& operator=(const CtxScope&) = delete;
};

// A T made later than the place it has, which ends with that place
template <class T> struct Late {
    template <class... Args> T &make(Args&&... args){ return *(it = new (&room) T(std::forward<Args>(args)...)); }
    T* it = nullptr;
    Late() = default;
    ~Late(){ if(it) it->~T(); }
    Late(const Late&) = delete;
    Late& operator=(const Late&) = delete;
private:
    typename std::aligned_storage<sizeof(T), alignof(T)>::type room;
};

// (by a mask where a is a power of two, as nearly every a is: a plan that is only tried rounds up twice a strip, and the divisions were half of its time)
inline uint64_t alignUp(uint64_t n, uint64_t a){ return a < 2 ? n : a & (a - 1) ? (n + a - 1)/a*a : (n + a - 1) & ~(a - 1); }

}  // namespace ctcuda
#if defined(__GNUC__) && !defined(_WIN32)
#pragma GCC visibility pop
#endif
#endif
