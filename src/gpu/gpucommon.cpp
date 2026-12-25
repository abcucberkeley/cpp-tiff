#include "gpucommon.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <cstdio>
#include <thread>
#include "kernels_ptx.h"
#include <array>
#include <atomic>
#include <new>
#include <random>
#include <limits>
#include <string>
#include <vector>
#include <utility>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace ctcuda {
namespace {
// (the contexts' list, taken by every GPU read and write in context(), by the frees at a call's end (and let go there
// when the context's lock is not free) and by releaseBuffers; a context's own lock (Ctx::m) is taken under it, never it
// under one)
// (never destroyed, its contexts and their Ctx::makeCv with it. As the process ends through exit(), reads in other threads
// may still run: destroying a condition variable waits for those that wait on it, and they went on into slots already
// freed, a crash in most such exits; with only the condition variable kept, still in some. And in a child made by fork()
// while a read waited for its turn to make buffers (MakeTurn), exit() never returned: the child has no such read)
std::mutex ctxMutex;
std::vector<std::unique_ptr<Ctx>> &ctxs = *new std::vector<std::unique_ptr<Ctx>>;
// (the GPU reads and writes under way in the process: see CallInFlight; releaseBuffers' test. Each context counts its
// own, and those of them that wait for room: Ctx::callsInFlight, Ctx::callsWaiting)
std::atomic<int> callsInFlight{0};
// (the contexts whose setup failed, and why, under ctxMutex: a failure that will recur for good, others for a few
// seconds, so that calls on a GPU another library has filled do not each load the kernels again, under the contexts'
// lock, which calls on other GPUs wait for)
struct FailedCtx { CUcontext ctx; std::string why; bool forGood; std::chrono::steady_clock::time_point at; };
std::vector<FailedCtx> &failedCtxs = *new std::vector<FailedCtx>;   // (never destroyed, like ctxs)
const double retryAfterSeconds = 3;
// (each device's primary context, retained once; never destroyed, like ctxs)
std::mutex primaryMutex;
std::map<int, CUcontext> &primary = *new std::map<int, CUcontext>;
// In a child made by fork(), these locks unlocked anew, as another thread of the parent may have held them (not held
// across fork() as the library's other tables' are, see forksafety.h: the driver forks from inside its own calls, such
// as cuInit, which nvidia-modprobe runs from where the device files are missing, while a lock here is held around the
// call, and the fork handler would wait for it forever). Their tables are left as they were: in a child of a parent
// that loaded the driver, CUDA cannot be used and api() refuses every GPU call before they are reached; in a child of
// one that did not, they were never taken. (The contexts' own locks are left alone: a child that can use CUDA has no
// context in the table, and walking the table could meet it half grown by another thread of the parent.)
#if !defined(_WIN32)
struct UnlockInChild {
    UnlockInChild(){
        pthread_atfork(nullptr, nullptr, [](){
            new (&ctxMutex) std::mutex();
            new (&primaryMutex) std::mutex();
        });
    }
} unlockInChild;
#endif
}  // namespace

void ck(const Api* a, CUresult r, const char* what){
    if(r) throw GpuFail(std::string(what)+": "+errorText(a, r));
}

void ckKernel(const Api* a, CUresult r, const char* what){
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoKernelMemory(std::string(what)+": "+errorText(a, r));
    ck(a, r, what);
}

// (the process's count of set-aside slots, every context's lostCount changes with it, and of contexts and devices
// marked "cannot tell": while both are 0, setAsideOn is two atomic loads)
static std::atomic<int> setAsideTotal{0};
static std::atomic<int> cannotTellTotal{0};
static std::atomic<uint64_t> setAsideSlow{0};

// Whether the context's kernels and buffers are still its own: not after it was reset or destroyed (its handle can
// come back for a new one), when its sentinel allocation is gone or belongs to another allocation
static bool stillValid(const Api* a, const Ctx &x){
    if(!x.sentinel) return true;
    unsigned long long id = 0;
    return !a->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel) && id == x.sentinelId;
}

namespace {
// The buffers with room around them (gpuroom.h), each marked with the context it was made for (its Ctx, which is never freed): by its address alone one could be
// taken for a plain one that went with a context's reset, whose address the driver has given again. owners: the same ones, for letGoStale. Never destroyed: nothing
// is let go as the process ends
struct RoomOwner { CUdeviceptr p; const Ctx* c; };
struct RoomList { cpptiff_gpuroom::Rooms rooms; std::mutex m; std::vector<RoomOwner> owners; };
RoomList &roomList(){ static RoomList &r = *new RoomList; return r; }
// ended: as Rooms::letGo's
cpptiff_gpuroom::Let letGoRoom(const Api* a, const Ctx &c, const CUdeviceptr p, const bool ended){
    RoomList &r = roomList();
    // (its entry goes first: once it is let go its address can be another buffer's of c's)
    bool had = false;
    {
        std::lock_guard<std::mutex> g(r.m);
        for(size_t i = 0; i < r.owners.size() && !had; i++) if(r.owners[i].p == p && r.owners[i].c == &c){ r.owners[i] = r.owners.back(); r.owners.pop_back(); had = true; }
    }
    const cpptiff_gpuroom::Let l = r.rooms.letGo(a->room, p, &c, [&]{ return ended; });
    if(l == cpptiff_gpuroom::Let::Kept && had){
        std::lock_guard<std::mutex> g(r.m);
        // (a want of host memory here: it is not let go at a reset, that is all)
        try{ r.owners.push_back({p, &c}); } catch(...){}
    }
    return l;
}
// (under x.m) Those of a context found reset: their memory is the device's and outlives it, and the work that used them went with it. Not where the driver answers the
// question for its sentinel with another error, as after one that ended the context, whose work may still run; not a slot's that a call holds: that goes when this
// is next asked, by gpuReleaseTiffBuffers; and never a slot's that was set aside and whose work was not seen to end: whether a reset ends work that does not end by
// itself is not known, and nothing else may be at those addresses meanwhile
void letGoStale(Ctx &x){
    if(!x.api || !x.api->room.all() || !x.sentinel) return;
    unsigned long long id = 0;
    const CUresult r = x.api->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel);
    if(r ? r != 1 /* CUDA_ERROR_INVALID_VALUE */ : id == x.sentinelId) return;
    x.laterRooms.clear();
    for(;;){
        CUdeviceptr p = 0;
        {
            RoomList &l = roomList();
            std::lock_guard<std::mutex> g(l.m);
            for(const RoomOwner &o : l.owners){
                bool held = o.c != &x;
                for(auto &s : x.slots) held = held || ((s->busy || s->neverSeen) && s->dec == o.p);
                if(!held){ p = o.p; break; }
            }
        }
        if(!p || letGoRoom(x.api, x, p, true) != cpptiff_gpuroom::Let::Gone) return;
    }
}
}  // namespace

cpptiff_gpuroom::Room roomOf(const Ctx &c, const CUdeviceptr p){ return p ? roomList().rooms.of(p, &c) : cpptiff_gpuroom::Room{0, 0, 0}; }

// A context found reset: kept, not freed, in case a call still holds it (its kernels and buffers went with the reset,
// and are never used again); its set-aside slots' work went with the reset too, and holds nothing up (dead), and the
// buffers kept for later are gone. (Under ctxMutex.)
static void markStale(Ctx &x){
    std::lock_guard<std::mutex> g(x.m);
    x.stale = true;
    for(auto &s : x.slots) if(s->lost){ s->lost = false; s->dead = true; x.lostCount--; setAsideTotal--; }
    for(auto &s : x.writeSlots) if(s->lost){ s->lost = false; s->dead = true; s->lostAlsoOn = nullptr; x.lostCount--; setAsideTotal--; }
    if(x.cannotTell.exchange(false)) cannotTellTotal--;
    letGoStale(x);
    x.laterDev.clear();
    x.laterHost.clear();
}

// (under ctxMutex, x current and found valid) Whether a slot set aside in x may still be running
// (lostWorkPendingLocked). Only x is asked: the work set aside in other contexts holds up nothing in x (see context in
// gpucommon.h). A context with no slot set aside is neither asked nor locked, as a call's frees at its end hold its
// lock while they wait for its GPU work.
static bool lostWorkIn(const Api* a, Ctx &x){
    if(x.lostCount.load() <= 0) return false;
    std::lock_guard<std::mutex> gs(x.m);
    return lostWorkPendingLocked(a, x);
}

// Whether a failure to load the kernels will recur: the driver cannot take their PTX (too old for its version, no
// JIT compiler, an invalid image) or a kernel is missing; others, such as too little memory on a full GPU, may not
static bool permanentLoadError(CUresult r){
    return r == 200 /* INVALID_IMAGE */ || r == 209 /* NO_BINARY_FOR_GPU */ || r == 218 /* INVALID_PTX */ ||
           r == 221 /* JIT_COMPILER_NOT_FOUND */ || r == 222 /* UNSUPPORTED_PTX_VERSION */ || r == 223 /* JIT_COMPILATION_DISABLED */ ||
           r == 500 /* NOT_FOUND */;
}

Ctx& context(const Api* a, CUcontext c){
    std::unique_lock<std::mutex> g(ctxMutex);
    for(auto &x : ctxs){
        if(x->ctx != c || x->stale) continue;
        if(!stillValid(a, *x)){
            markStale(*x);
            continue;
        }
        // (first: a call fails at once, touching no GPU memory, while the work of an earlier call that timed out may
        // still run in its own context, since a free there would wait for it with no limit; that of other contexts,
        // on this GPU or another, is not asked about: nothing this call does waits for it)
        if(lostWorkIn(a, *x)) throw GpuFail(lostWorkText);
        return *x;
    }
    for(size_t i = 0; i < failedCtxs.size(); i++){
        const FailedCtx &f = failedCtxs[i];
        if(f.ctx != c) continue;
        const double ago = std::chrono::duration<double>(std::chrono::steady_clock::now() - f.at).count();
        if(f.forGood) throw GpuFail(f.why);
        // (a failure that may not recur, returned as it was: said to be an earlier attempt's, which this call did not
        // make again, so that its error, as out of memory, is not read as this call's)
        if(ago < retryAfterSeconds){
            char t[160];
            std::snprintf(t, sizeof t, " (the error of an earlier attempt to set up this GPU, %.1f s ago, not tried again "
                          "until %g s after it)", ago, retryAfterSeconds);
            throw GpuFail(f.why+t);
        }
        failedCtxs.erase(failedCtxs.begin() + (std::ptrdiff_t)i);
        break;
    }
    std::unique_ptr<Ctx> x(new Ctx());
    x->api = a;
    x->ctx = c;
    // (the device's compute capability: below 7.0 the kernels cannot load, and the read or write fails saying so)
    {
        CUdevice d = 0;
        if(!a->cuCtxGetDevice(&d)){
            x->cc = computeCapability(a, d);
            x->dev = (int)d;
        }
        if(x->cc > 0 && x->cc < 70) throw GpuFail(oldGpuText(x->cc));
    }
    // (the kernels, and the sentinel allocation, whose failure, as on a full GPU, fails the setup too: kept without it, a
    // reset of the context would go unseen. Where the setup fails, the module and the sentinel are let go, after the
    // contexts' lock, as a free can wait for the GPU's work; a failure that will recur is kept for the calls after, which
    // fail with it at once, and others for retryAfterSeconds, after which a call tries again; one for want of GPU memory
    // is not kept, as below)
    CUresult code = 0;
    std::string why;
    bool failed = false;
    // (a sentinel the driver cannot tell the ID of: kept, unused, for the context's life (Ctx::unusedSentinel) where the
    // setup works, as its free could wait for GPU work of an earlier call that may never end, which the frees at a call's
    // end are guarded against and this one could not be; freed after the contexts' lock where the setup fails)
    CUdeviceptr noIdSentinel = 0;
    try{
        const CUresult ra = a->cuMemAlloc(&x->sentinel, 256);
        if(ra){
            x->sentinel = 0;
            code = ra;
            throw GpuFail("Could not allocate GPU memory (cuMemAlloc): "+errorText(a, ra));
        }
        // (a driver that cannot tell a buffer's ID: no sentinel, a reset goes unseen, as before)
        if(a->cuPointerGetAttribute(&x->sentinelId, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x->sentinel)){
            noIdSentinel = x->sentinel;
            x->sentinel = 0;
        }
        auto fn = [&](CUfunction &f, const std::string &name){
            const CUresult r = a->cuModuleGetFunction(&f, x->mod, name.c_str());
            if(r){
                code = r;
                throw GpuFail("cuModuleGetFunction ("+name+"): "+errorText(a, r));
            }
        };
        std::string ptx;
        for(const char* p : cpptiffKernelsPtx) ptx += p;
        char log[4096] = {0};
        int opts[2] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
        void* vals[2] = {log, (void*)(uintptr_t)sizeof(log)};
        const CUresult r = a->cuModuleLoadDataEx(&x->mod, ptx.c_str(), 2, opts, vals);
        if(r){
            x->mod = nullptr;
            code = r;
            throw GpuFail("The GPU kernels could not be loaded ("+errorText(a, r)+(log[0] ? ": "+std::string(log) : "")+
                          "): the NVIDIA driver may be too old");
        }
        const char* names[4] = {"8", "16", "32", "64"};
        for(int i = 0; i < 4; i++){
            fn(x->placeC[i], std::string("ct_place_c")+names[i]);
            fn(x->placeF[i], std::string("ct_place_f")+names[i]);
        }
        fn(x->unpredict, "ct_unpredict");
        fn(x->check, "ct_check");
        fn(x->mark, "ct_mark");
        fn(x->adler, "ct_adler");
        fn(x->lzw, "ct_lzw");
        for(int i = 0; i < 4; i++) fn(x->gatherF[i], std::string("ct_gather_f")+names[i]);
        fn(x->scan, "ct_scan");
        fn(x->pack, "ct_pack");
        CUdevice dev = 0;
        ck(a, a->cuCtxGetDevice(&dev), "cuCtxGetDevice");
        a->cuDeviceGetAttribute(&x->sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dev);
        // (a driver that cannot say loads eagerly)
        int mode = 1 /* CU_MODULE_EAGER_LOADING */;
        x->eager = !a->cuModuleGetLoadingMode || a->cuModuleGetLoadingMode(&mode) || mode == 1;
        x->device = (int)dev;
    }
    catch(const std::exception &e){
        failed = true;
        try{ why = e.what(); } catch(...){}
    }
    catch(...){
        failed = true;
    }
    if(failed){
        if(why.empty()) why = "The GPU kernels could not be loaded (unknown error)";
        if(isGpuText(why)) why.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
        // (no GPU memory for the sentinel, 2 MiB in a context without any, or for the kernels: the next call tries again, as
        // memory may be back by then (kept, it failed every call of the process for 3 s after a moment with the GPU full),
        // which costs a refused cuMemAlloc on a GPU that stays full, the kernels being loaded only once that is there)
        const bool noRoom = code == 2 /* CUDA_ERROR_OUT_OF_MEMORY */;
        if(!noRoom) try{ failedCtxs.push_back({c, why, permanentLoadError(code), std::chrono::steady_clock::now()}); } catch(...){}
        g.unlock();
        if(x->mod && a->cuModuleUnload) a->cuModuleUnload(x->mod);
        if(x->sentinel) a->cuMemFree(x->sentinel);
        if(noIdSentinel) a->cuMemFree(noIdSentinel);
        size_t f = 0, t = 0;
        if(noRoom) throw NoGpuMemory(0, !a->cuMemGetInfo || a->cuMemGetInfo(&f, &t) ? 0 : f);
        throw GpuFail(why);
    }
    for(int k = 0; k < NCodecs; k++) x->align[k] = {1, 1, 1};
    x->unusedSentinel = noIdSentinel;
    try{ ctxs.push_back(std::move(x)); }
    catch(...){
        g.unlock();
        if(noIdSentinel) a->cuMemFree(noIdSentinel);
        throw;
    }
    // (the context stays in the list, and at this address, for the life of the process: see markStale)
    return *ctxs.back();
}

void setAlignments(const Api* a, Ctx &c){
    std::lock_guard<std::mutex> g(ctxMutex);
    if(c.alignsSet) return;
    for(int k = 0; k < NCodecs; k++){
        c.align[k] = {1, 1, 1};
        if(a->alignments[k]){
            NvcompOpts o{};
            if(a->alignments[k](o, &c.align[k])) c.align[k] = {1, 1, 1};
        }
    }
    c.alignsSet = true;
}

namespace {
// (askFreeMemory's driver calls in the process)
std::atomic<uint64_t> freeQueries{0};
}  // namespace

uint64_t freeMemoryKnown(const Ctx &c){ return c.freeKnown.load(); }

uint64_t freeMemoryLast(const Ctx &c){
    const uint64_t f = c.freeKnown.load();
    return f ? f : c.freeAnswer.load(std::memory_order_relaxed);
}

uint64_t askFreeMemory(const Api* a, Ctx &c){
    uint64_t v = 0;
    // (the queries begun before this call asked: one that began later answers this call too. Of calls that ask at once, as
    // a process's first ones do, the first and one more go to the driver, where each made its own behind the others')
    const uint64_t begun = c.freeBegun.load();
    {
        std::lock_guard<std::mutex> g(c.memM);
        const uint64_t last = c.freeAnswer.load(std::memory_order_relaxed);
        if(c.freeBegun.load() != begun && last > 1) return last;
        c.freeBegun++;
        freeQueries++;
        size_t f = 0, t = 0;
        // (nothing free is an answer too, 1 byte: taken for no answer, a call lent all its buffers started nvCOMP there with
        // no room, which loses that codec for the process. Not kept: the next call asks again)
        if(a->cuMemGetInfo && !a->cuMemGetInfo(&f, &t)) v = std::max<uint64_t>(f, 1);
        // (the answer first: a figure forgotten right after is this one)
        c.freeAnswer.store(v, std::memory_order_relaxed);
        if(v) c.memTotal.store(t, std::memory_order_relaxed);
        c.freeKnown.store(f ? v : 0);
        // (beside memory given back, see nvOnGivenBack: what is free changed by others' doing, or by what the library took or let
        // go (memOwn), which comes out of what was given back. That is first told apart where it is known to be back (2): the words
        // that ask for it (1) come before it is)
        const bool ours = c.memOwn.exchange(false);
        const uint64_t left = c.nvGivenLeft.load();
        const int64_t look = c.nvGivenLook.load();
        if(v && look && (left != ~(uint64_t)0 || (ours && look == 2))){
            if(ours) c.nvGivenLeft.store(v - std::min(v, c.nvGivenHad.load()));
            else c.nvGivenHad.store(v - std::min(v, left));
        }
    }
    // (for tests, CPPTIFF_GPU_TEST_FAIL=freeslow:0: each answer 50 ms old as the call acts on it, so that other calls
    // take or give back memory in between)
    if(testHook("freeslow", 0)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    return v;
}

void forgetFreeMemory(Ctx &c){ c.freeKnown.store(0); }

uint64_t freeMemoryAsked(){ return freeQueries.load(); }

bool couldBeFewer(const size_t parts, const uint64_t bytes, const uint64_t limit, const uint64_t best){
    return limit < best && (bytes + best - 1)/best < parts;
}

uint64_t readPartLimit(uint64_t codecBytes, uint64_t codecUnits, int sms, uint64_t freeMem){
    uint64_t partMax = (uint64_t)256 << 20;
    if(codecUnits) partMax = std::max<uint64_t>(partMax, 4*(uint64_t)std::max(1, sms)*(codecBytes/codecUnits));
    partMax = std::min<uint64_t>(partMax, (uint64_t)1 << 30);
    if(freeMem) partMax = std::min<uint64_t>(partMax, std::max<uint64_t>(freeMem/8, (uint64_t)64 << 20));
    return partMax;
}

bool startWorth(const int codec, const uint64_t strips, const uint64_t bytes, const int cpus){
    if(!strips) return false;
    const uint64_t streams = codec == Zstd ? std::max(strips, bytes >> 17) : strips, kib = bytes/strips >> 10;
    if(streams < startStreams[codec]*(uint64_t)std::max(cpus, 1)) return false;
    for(const StartCpus &q : startCpus) if(q.codec == codec && kib < q.belowKiB) return cpus <= q.cpus;
    return false;
}

double partHolds(const int kind, const double strips, const double bytes){ return kind == Zstd ? std::max(strips, bytes/131072) : strips; }

double borrowsBelow(const int kind){ return borrowStreams[kind == NCodecs && testHook("lzwborrows", 0) ? (int)Zstd : kind]; }

bool partWorth(const int kind, const double strips, const double bytes, const int cpus, const bool lent){
    if(lent && borrowsBelow(kind) <= 0) return false;
    return strips > 0 && partHolds(kind, strips, bytes) >= (lent && kind == Zstd ? borrowCpuStreams : partStreams[kind])*std::max(cpus, 1);
}

uint64_t writePartLimit(bool onGpu, int sms, uint64_t maxStrip, uint64_t freeMem){
    uint64_t partMax = (uint64_t)256 << 20;
    if(onGpu) partMax = std::min<uint64_t>((uint64_t)2 << 30, std::max<uint64_t>(partMax, 6*(uint64_t)std::max(1, sms)*maxStrip));
    if(freeMem) partMax = std::min<uint64_t>(partMax, std::max<uint64_t>(freeMem/24, (uint64_t)16 << 20));
    return partMax;
}

Slot& takeSlot(Ctx &c){
    std::lock_guard<std::mutex> g(c.m);
    for(auto &s : c.slots) if(!s->busy && !s->lost && !s->dead){ s->busy = true; return *s; }
    c.slots.emplace_back(new Slot());
    c.slots.back()->busy = true;
    return *c.slots.back();
}

void giveSlot(Ctx &c, Slot &s){
    std::lock_guard<std::mutex> g(c.m);
    s.busy = false;
    if(c.makeWaits) c.makeCv.notify_all();
}

// One more in n while it lives: around a wait, in which a thread that the program ends from outside (pthread_cancel) is unwound, and a count taken down by hand
// after the wait would stay one too high for good
template<class N> class OneMore {
public:
    explicit OneMore(N &n) : of(n) { of++; }
    ~OneMore(){ of--; }
    OneMore(const OneMore&) = delete;
    OneMore& operator=(const OneMore&) = delete;
private:
    N &of;
};

bool MakeTurn::take(Ctx &c, Slot &sl, const size_t staging, const size_t need[4], const uint64_t pinned, const uint64_t device){
    leave();
    if(insideQuestion()) return false;
    // (the smallest idle set that will do. The buffers alone change places: each slot keeps its stream, its event and its
    // check's results. An idle slot's GPU work has ended, see giveSlot's callers, so another stream may use them at once)
    auto takeIdle = [&]{
        if(c.stale || c.cannotTell.load()) return false;
        Slot* best = nullptr;
        for(auto &q : c.slots){
            Slot &o = *q;
            if(o.busy || o.lost || o.dead) continue;
            if(o.hostBytes < staging || o.compBytes < need[0] || o.decBytes < need[1] || o.workBytes < need[2] || o.tempBytes < need[3]) continue;
            if(o.hostBytes > 2*pinned || (uint64_t)o.compBytes + o.decBytes + o.workBytes + o.tempBytes > 2*device) continue;
            if(!best || o.hostBytes < best->hostBytes) best = &o;
        }
        if(!best) return false;
        std::swap(best->host, sl.host);
        std::swap(best->hostBytes, sl.hostBytes);
        std::swap(best->hostGrown, sl.hostGrown);
        std::swap(best->comp, sl.comp);
        std::swap(best->compBytes, sl.compBytes);
        std::swap(best->dec, sl.dec);
        std::swap(best->decBytes, sl.decBytes);
        std::swap(best->work, sl.work);
        std::swap(best->workBytes, sl.workBytes);
        std::swap(best->temp, sl.temp);
        std::swap(best->tempBytes, sl.tempBytes);
        return true;
    };
    const uint64_t mine = std::max<uint64_t>(pinned + device, 1);
    bool got = false;
    late = false;
    const auto from = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> g(c.m);
    {
    // (under the lock at both its ends: the wait comes back with it, also as its thread is unwound)
    const OneMore<int> waits(c.makeWaits);
    while(!(got = takeIdle()) && c.making && c.making <= 2*mine){
        const double left = makeTurnSeconds - std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        late = left <= 0;
        if(late) break;
        // (by the system's clock, 0.1 s at a time: a wait by the steady one can bring in a function of glibc newer than the
        // ones the wheels promise, as a timed mutex's can, see RoomLock)
        c.makeCv.wait_until(g, std::chrono::system_clock::now() + std::chrono::microseconds((int64_t)(1e6*std::min(left, 0.1)) + 1));
    }
    }
    if(!got && !c.making){
        c.making = mine;
        ctx = &c;
    }
    return got;
}

void MakeTurn::leave(){
    if(!ctx) return;
    std::lock_guard<std::mutex> g(ctx->m);
    ctx->making = 0;
    if(ctx->makeWaits) ctx->makeCv.notify_all();
    ctx = nullptr;
}

WriteSlot& takeWriteSlot(Ctx &c, const int pick, WriteSlot* const first, const uint64_t stage0, const uint64_t stage1, const bool seats){
    std::lock_guard<std::mutex> g(c.m);
    // (taken: the place it has in this write noted, and the pair it makes with the write's first slot)
    auto took = [&](WriteSlot &s) -> WriteSlot& {
        s.busy = true;
        s.second = first != nullptr;
        if(first){ s.mate = first; first->mate = &s; }
        return s;
    };
    // (a write lent memory: as its second slot the one its first was last paired with, when it is free and has been
    // paired with no other slot since; for a write with no block, unless it holds GPU buffers kept for other calls, and
    // for one that holds a block, unless it holds what the writes with none use: GPU buffers such a write left, or those
    // a write's parts share)
    if(pick && first && first->mate && first->mate != first && first->mate->mate == first){
        WriteSlot &m = *first->mate;
        if(!m.busy && !m.lost && !m.dead && (pick < 0 ? !m.lentOwn && !(m.inBytes + m.outBytes + m.tempBytes) : m.lentOwn || !deviceBytes(m)))
            return took(m);
    }
    // (the GPU buffers a write's parts share: a slot that holds them is a write's whole set, see gpuwritetiff.cpp)
    auto shared = [](const WriteSlot &s){ return (uint64_t)s.inBytes + s.outBytes + s.tempBytes; };
    // (the pinned memory to make anew for a write's parts staged as they are, in a slot and in its pair when that is
    // free: see stage0)
    auto pinAnew = [&](const WriteSlot &x) -> uint64_t {
        const WriteSlot* m = x.mate;
        const uint64_t h1 = m && m != &x && m->mate == &x && !m->busy && !m->lost && !m->dead ? m->hostBytes : 0;
        return (stage0 > x.hostBytes ? pinnedSizeFor((size_t)stage0) : 0) + (stage1 > h1 ? pinnedSizeFor((size_t)stage1) : 0);
    };
    // (a write that holds a block and compresses on the GPU leaves the slots whose staging has held parts as they are
    // to the writes that stage such parts, and the pair in which a write with no block last made GPU buffers of its own
    // to the next such write, which can sit in any pair where the first cannot: for it, a slot that holds other staging
    // (0) before one of that pair (1), then one that has held parts as they are (2), and a slot that holds none (3)
    // last)
    const bool leaves = pick < 0 && !(stage0 || stage1);
    auto left = [](const WriteSlot &x){ return x.rawStaging ? 2 : x.seatStaging ? 1 : x.hostBytes ? 0 : 3; };
    // (whether a is to be taken before b, by a write lent memory; equals stay in their order)
    auto before = [&](const WriteSlot &a, const WriteSlot &b){
        const uint64_t da = deviceBytes(a), db = deviceBytes(b);
        // (a slot a write with no block may leave GPU buffers in: one that holds none, or only such buffers)
        const bool oa = a.lentOwn || !da, ob = b.lentOwn || !db;
        if(pick > 0 && oa != ob) return oa;
        if(pick < 0 && (shared(a) != 0) != (shared(b) != 0)) return shared(a) == 0;
        // (a write that holds a block: the slots that hold what the writes with none use, after the others)
        if(pick < 0 && (a.lentOwn || shared(a)) != (b.lentOwn || shared(b))) return !(a.lentOwn || shared(a));
        if(first){
            // (its second slot, with no pairing to go by: a slot that was a second, with the most pinned staging, for its
            // odd parts; else the first that holds the least)
            if(leaves && a.rawStaging != b.rawStaging) return !a.rawStaging;
            if(leaves && a.seatStaging != b.seatStaging) return !a.seatStaging;
            if(a.second != b.second) return a.second;
            return a.second ? a.hostBytes > b.hostBytes : a.hostBytes < b.hostBytes;
        }
        if(a.second != b.second) return !a.second;
        if(leaves && left(a) != left(b)) return left(a) < left(b);
        if(da != db) return pick > 0 ? da > db : da < db;
        if(seats && pick > 0 && a.seatStaging != b.seatStaging) return a.seatStaging;
        if(stage0 || stage1){
            const uint64_t ga = pinAnew(a), gb = pinAnew(b);
            if(ga != gb) return ga < gb;
        }
        return a.hostBytes > b.hostBytes;
    };
    WriteSlot* best = nullptr;
    for(auto &s : c.writeSlots) if(!s->busy && !s->lost && !s->dead){
        if(!pick){
            // (the first free slot, but one whose GPU buffers a write with no block left only when no other is free)
            if(!s->lentOwn) return took(*s);
            if(!best) best = s.get();
            continue;
        }
        if(!best || before(*s, *best)) best = s.get();
    }
    if(best) return took(*best);
    c.writeSlots.emplace_back(new WriteSlot());
    return took(*c.writeSlots.back());
}

void giveWriteSlot(Ctx &c, WriteSlot &s){
    std::lock_guard<std::mutex> g(c.m);
    s.busy = false;
}

namespace {
// (under c.m) A pair whose first slot last staged a part as it is and has the host's compression buffers, free, the two
// still each other's mates, and with none of the GPU buffers a write's parts share
bool isHostPair(const WriteSlot &s){
    auto idle = [](const WriteSlot &x){ return !x.busy && !x.lost && !x.dead && !(x.inBytes + x.outBytes + x.tempBytes); };
    const WriteSlot* const m = s.mate;
    return idle(s) && !s.second && s.rawStaging && s.hostBytes && s.encBytes && m && m != &s && m->mate == &s && idle(*m);
}
const int mostHostOffers = 4;
// (under c.m) No offer stands any more, nor what was noted for one
void endOffers(Ctx &c){
    c.hostOffers = 0;
    c.passedOver = false;
}
}  // namespace

bool ZstdPlace::enter(Ctx &c, const bool mayHost, WriteSlot** const pair){
    leave();
    std::lock_guard<std::mutex> g(c.m);
    ctx = &c;
    held = true;
    if(mayHost && c.hostOffers > 0 && !c.cannotTell.load()){
        // (fills: this write would fill the GPU again; second: beside one other on the host, for the write passed over)
        const bool fills = c.zstdHeld == c.zstdFull - 1, oneShort = c.zstdHeld == c.zstdFull - 2 && c.mostRefused == 1,
                   second = fills && c.zstdOnHost == 1 && c.passedOver;
        if(second || (!c.zstdOnHost && (fills || oneShort))) for(auto &s : c.writeSlots){
            if(!isHostPair(*s)) continue;
            s->busy = s->mate->busy = true;
            pair[0] = s.get();
            pair[1] = s->mate;
            host = true;
            c.hostOffers--;
            c.zstdOnHost++;
            c.zstdByOffer++;
            if(second) c.passedOver = false;
            break;
        }
        if(fills && !host && c.zstdOnHost && !c.zstdByOffer) c.passedOver = true;
    }
    if(++c.zstdHeld > c.zstdFull) endOffers(c);
    return host;
}

void ZstdPlace::onGpu(){
    if(!ctx || !host) return;
    std::lock_guard<std::mutex> g(ctx->m);
    ctx->zstdOnHost--;
    ctx->zstdByOffer--;
    host = false;
}

void ZstdPlace::refused(Ctx &c){
    leave();
    std::lock_guard<std::mutex> g(c.m);
    ctx = &c;
    host = wasRefused = true;
    heldThen = c.zstdHeld;
    c.zstdOnHost++;
    c.mostRefused = std::max(c.mostRefused, c.zstdOnHost - c.zstdByOffer);
}

void ZstdPlace::leave(const bool worked){
    if(!ctx) return;
    std::lock_guard<std::mutex> g(ctx->m);
    out(worked);
}

void ZstdPlace::out(const bool worked){
    Ctx &c = *ctx;
    if(host) c.zstdOnHost--;
    if(host && !wasRefused) c.zstdByOffer--;
    if(held) c.zstdHeld--;
    if(worked && wasRefused){
        c.zstdFull = std::max(heldThen, c.zstdHeld);
        c.hostOffers = std::min(c.hostOffers + 1, mostHostOffers);
    }
    if(!c.zstdHeld){
        endOffers(c);
        c.mostRefused = 0;
    }
    ctx = nullptr;
    held = host = wasRefused = false;
}

namespace {
void notSeenToEnd(Slot &s, const bool yes){ s.neverSeen = yes; }
void notSeenToEnd(WriteSlot&, bool){}
template <typename S>
void setAsideLocked(Ctx &c, S &s){
    notSeenToEnd(s, true);
    // (a slot of a context found reset meanwhile: its work went with the reset, and the slot is never used again)
    if(c.stale) s.dead = true;
    else if(!s.lost){
        s.lost = true;
        c.hadLost.store(true);
        c.lostCount++;
        setAsideTotal++;
    }
    s.busy = false;
}

// (under the slot's context's lock) Whether a set-aside slot's work may still run: its stream, and for a write slot
// set aside for the other slot's work that stream, not idle; a slot whose work has ended goes back to use, its pinned
// buffers kept, and one whose stream cannot be queried is dead
template <typename S>
bool stillLost(const Api* a, Ctx &c, S &s, CUstream also){
    if(!s.lost) return false;
    for(CUstream st : {s.stream, also}){
        if(!st) continue;
        const CUresult r = a->cuStreamQuery(st);
        if(r == 600 /* CUDA_ERROR_NOT_READY */) return true;
        // (an error of a stream capture in another thread, 900-907: the work may still run, and the stream answers
        // once the capture has ended)
        if(r >= 900 && r <= 907) return true;
        // (any other error, a sticky error of the context: every call there fails anyway; the slot holds up nothing
        // elsewhere, and is never used again)
        if(r){ s.dead = true; break; }
    }
    s.lost = false;
    s.beside.store(false);
    c.lostCount--;
    setAsideTotal--;
    // (its GPU buffers freed by the next call that ends alone: with a block lent it had none, see hadLost. A want of host memory
    // leaves them the slot's)
    if(!s.dead){
        notSeenToEnd(s, false);
        try{ dropDevice(s, c.laterDev); } catch(...){}
    }
    return false;
}
}  // namespace

void setAside(const Api* a, Ctx &c, Slot &s){
    (void)a;
    std::lock_guard<std::mutex> g(c.m);
    setAsideLocked(c, s);
}

void setAside(const Api* a, Ctx &c, WriteSlot &s, CUstream alsoOn){
    (void)a;
    std::lock_guard<std::mutex> g(c.m);
    if(alsoOn && !c.stale) s.lostAlsoOn = alsoOn;
    setAsideLocked(c, s);
    endOffers(c);
}

bool lostWorkPendingLocked(const Api* a, Ctx &c){
    bool pending = false;
    for(auto &s : c.slots) if(stillLost(a, c, *s, nullptr)) pending = true;
    for(auto &s : c.writeSlots){
        if(stillLost(a, c, *s, s->lostAlsoOn)) pending = true;
        else s->lostAlsoOn = nullptr;
    }
    return pending;
}

const char* const lostWorkText = "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes "
                                 "cannot run until it ends (see CPPTIFF_GPU_TIMEOUT)";

bool setAsideIn(const Ctx &c){ return c.lostCount.load() > 0 || c.cannotTell.load(); }

bool setAsideAnywhere(){
    std::lock_guard<std::mutex> g(ctxMutex);
    for(auto &x : ctxs){
        if(x->stale || x->lostCount.load() <= 0) continue;
        const Api* a = x->api;
        if(!a) return true;
        // (a sentinel that is gone or another allocation's is a context destroyed or reset, whose work went with it: looked
        // at before the context is made current, which a destroyed one must never be; then its streams asked with it
        // current, a push that fails taken the same way)
        if(!stillValid(a, *x)){
            markStale(*x);
            continue;
        }
        // (pushed here, not by CtxScope, to see why a push failed: only an invalid or destroyed context (201, 709) is
        // stale; another failure leaves the context as it is, its set-aside work counted as still pending)
        const int pr = (int)a->cuCtxPushCurrent(x->ctx);
        if(pr){
            if(pr == 201 /* CUDA_ERROR_INVALID_CONTEXT */ || pr == 709 /* CUDA_ERROR_CONTEXT_IS_DESTROYED */) markStale(*x);
            else return true;
            continue;
        }
        bool lost = false;
        try{ lost = lostWorkIn(a, *x); }
        catch(...){ CUcontext was = nullptr; a->cuCtxPopCurrent(&was); throw; }
        CUcontext was = nullptr;
        a->cuCtxPopCurrent(&was);
        if(lost) return true;
    }
    return false;
}
bool nothingSetAside(){
    if(setAsideTotal.load() <= 0 && cannotTellTotal.load() <= 0) return true;
    // (in a child made by fork() after its parent loaded the driver, the counts are the parent's copied ones: the child
    // has nothing set aside, and cannot use that driver)
    return !driverOfThisProcess();
}

int setAsideOn(const Api* a0, const int device){
    if(setAsideTotal.load() <= 0 && cannotTellTotal.load() <= 0) return 0;
    if(!a0) return -1;
    // (the thread's capture mode relaxed before any driver call of the query, and given back as it ends)
    const CaptureRelaxed relaxed(a0);
    setAsideSlow++;
    std::lock_guard<std::mutex> g(ctxMutex);
    int res = 0;
    for(auto &x : ctxs){
        // (the mark read with no lock; a context's lock tried only where slots are set aside, see below)
        if(x->stale || x->device != device || (!x->cannotTell.load() && x->lostCount.load() <= 0)) continue;
        const Api* a = x->api;
        if(!a){ res = -1; continue; }
        // (as setAsideAnywhere: a context found reset or destroyed is passed over and marked stale, never made current,
        // which also clears its "cannot tell")
        if(!stillValid(a, *x)){
            markStale(*x);
            continue;
        }
        if(x->cannotTell.load()){ res = -1; continue; }
        const int pr = (int)a->cuCtxPushCurrent(x->ctx);
        if(pr){
            if(pr == 201 /* CUDA_ERROR_INVALID_CONTEXT */ || pr == 709 /* CUDA_ERROR_CONTEXT_IS_DESTROYED */) markStale(*x);
            else res = -1;
            continue;
        }
        // (the context's lock tried, never waited for under ctxMutex: a call holds it through frees that wait for GPU
        // work, and every GPU call of the process would then wait for ctxMutex behind this one. Held: its set-aside work
        // counted as still running, 1)
        bool lost = true;
        {
            std::unique_lock<std::mutex> gs(x->m, std::try_to_lock);
            if(gs.owns_lock()){
                try{ lost = lostWorkPendingLocked(a, *x); }
                catch(...){ lost = false; res = -1; }
            }
        }
        CUcontext was = nullptr;
        a->cuCtxPopCurrent(&was);
        if(lost) return 1;
    }
    return res;
}

void markCannotTell(Ctx &c){
    // (never a context already found stale, whose mark nothing would clear: the process's count would stay raised and
    // the query's fast path off for good. One found stale meanwhile: markStale sets stale before it clears the mark, so
    // either it sees this mark and clears it or this sees stale and takes the mark back, exactly one lowering the count)
    // (the count raised before the mark is set, and lowered again if it was set already: never below the marks, as it
    // could be for a moment were markStale to clear the new mark before the count rose, and another context's -1 read
    // as 0 on the fast path then)
    if(c.stale.load()) return;
    cannotTellTotal++;
    bool was = false;
    if(!c.cannotTell.compare_exchange_strong(was, true)){
        cannotTellTotal--;
        return;
    }
    if(c.stale.load() && c.cannotTell.exchange(false)) cannotTellTotal--;
}

void markUntold(const CallMark &mk, const uint8_t result, const std::string &err){
    if(!result || !mk.ctx || mk.setAside > 0) return;
    try{ if(saysWorkMayRun(err)) markCannotTell(*mk.ctx); } catch(...){}
}

void markEscaped(const CallMark &mk){
    if(!mk.ctx) return;
    try{ markCannotTell(*mk.ctx); } catch(...){}
}

std::string heldLocks(Ctx &c){
    std::string held;
    const auto look = [&](std::mutex &m, const char* what){
        for(int i = 0; i < 1000; i++){
            if(m.try_lock()){ m.unlock(); return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        held += (held.empty() ? "" : ", ")+std::string(what);
    };
    look(c.m, "Ctx::m");
    look(c.roomTurnM, "Ctx::roomTurnM");
    look(c.memM, "Ctx::memM");
    for(std::mutex &m : c.nvStartM) look(m, "Ctx::nvStartM");
    look(c.roomM, "Ctx::roomM");
    look(ctxMutex, "ctxMutex");
    look(primaryMutex, "primaryMutex");
    look(loadLock(), "loadMutex");
    look(roomList().m, "RoomList::m");
    bool making;
    { std::lock_guard<std::mutex> g(c.m); making = c.making != 0; }
    if(making) held += (held.empty() ? "" : ", ")+std::string("Ctx::making");
    return held;
}

uint64_t setAsideOnSlowQueries(){ return setAsideSlow.load(); }

int callsInFlightCount(){ return callsInFlight.load(); }
bool freesNow(const Ctx &c){ return !setAsideIn(c) && c.callsInFlight.load() - c.callsWaiting.load() <= 1; }
bool othersUnderWay(const Ctx &c){ return c.callsInFlight.load() - c.callsWaiting.load() > 1; }
CallInFlight::CallInFlight(){ callsInFlight++; }
void CallInFlight::enter(Ctx &c){ if(counted && !in){ in = &c; c.callsInFlight++; } }
void CallInFlight::end(){ if(counted){ counted = false; if(in) in->callsInFlight--; callsInFlight--; } }
CallInFlight::~CallInFlight(){ end(); }

size_t grownBytes(const size_t need, const bool exact){
    return exact ? std::max<size_t>(need, 16) : std::max<size_t>(need + need/4, 1 << 20);
}

// (room for every buffer made in dev first, so that no push in the loop can throw, and each size cleared with its
// buffer: a std::bad_alloc leaves the slot as it was)
void dropDevice(Slot &s, std::vector<uint64_t> &dev){
    roomFor(dev, 4);
    const std::pair<CUdeviceptr*, size_t*> b[] = {{&s.comp, &s.compBytes}, {&s.dec, &s.decBytes}, {&s.temp, &s.tempBytes},
                                                   {&s.work, &s.workBytes}};
    for(const auto &x : b){
        if(*x.first) dev.push_back((uint64_t)*x.first);
        *x.first = 0;
        *x.second = 0;
    }
}
void dropDevice(WriteSlot &s, std::vector<uint64_t> &dev){
    roomFor(dev, 5);
    const std::pair<CUdeviceptr*, size_t*> b[] = {{&s.in, &s.inBytes}, {&s.out, &s.outBytes}, {&s.temp, &s.tempBytes},
                                                   {&s.work, &s.workBytes}, {&s.packed, &s.packedBytes}};
    for(const auto &x : b){
        if(*x.first) dev.push_back((uint64_t)*x.first);
        *x.first = 0;
        *x.second = 0;
    }
    s.lentOwn = false;
}

namespace {
// (counted from the start again; after a refusal, or once it was let go for want of memory, room is due after twice as much as before, which stays so)
void roomAnswer(Ctx &c, const bool made){
    c.followedNs.store(0);
    if(!made) c.roomDue.store(std::min<uint64_t>(2*c.roomDue.load(), 1280000000));
}
// (c current, c.m held) Whether the work on the streams of all of c's slots has ended, those set aside among them. A stream can say for a moment after its event that it is not
// ready: asked again for 2 ms at most, all of them together. Any answer but that it has ended is a no
bool streamsEnded(const Api* a, Ctx &c){
    if(!stillValid(a, c)) return false;
    const auto from = std::chrono::steady_clock::now();
    const auto ended = [&](const CUstream s){
        if(!s) return true;
        for(;;){
            const CUresult r = a->cuStreamQuery(s);
            if(r != 600 /* CUDA_ERROR_NOT_READY */) return !r;
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
            if(t > 2e-3) return false;
            if(t > 100e-6) std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    };
    for(auto &s : c.slots) if(!ended(s->stream)) return false;
    for(auto &s : c.writeSlots) if(!ended(s->stream)) return false;
    return true;
}
// (c current, c.m held, no part under way in c) The GPU buffers in dev freed: plain ones by cuMemFree, which waits for the context's work, and those with room around them, with any
// kept before, once the work on all of c's streams has ended: the one place where these go, but for a context found reset. Those whose work has not ended are kept for the next
// free (c.laterRooms; for a want of host memory left as they are, until the context is reset). dev is cleared. some: whether any was freed, all: whether none was kept
void freeAll(const Api* a, Ctx &c, std::vector<uint64_t> &dev, bool &some, bool &all){
    bool listed = true;
    try{ c.laterRooms.reserve(c.laterRooms.size() + dev.size()); } catch(...){ listed = false; }
    some = false;
    for(const uint64_t d : dev){
        if(roomOf(c, (CUdeviceptr)d).own){ if(listed) c.laterRooms.push_back(d); continue; }
        a->cuMemFree((CUdeviceptr)d);
        some = true;
    }
    dev.clear();
    const bool ended = !c.laterRooms.empty() && streamsEnded(a, c);
    size_t kept = 0;
    for(const uint64_t d : c.laterRooms){
        if(letGoRoom(a, c, (CUdeviceptr)d, ended) == cpptiff_gpuroom::Let::Kept) c.laterRooms[kept++] = d;
        else some = true;
    }
    c.laterRooms.resize(kept);
    all = !kept;
}
// The idle slots' buffers of a context (c current, c.m held), and those kept for later, freed
void freeIdle(const Api* a, Ctx &x){
    for(const uint64_t h : x.laterHost) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
    x.laterHost.clear();
    // (a slot no call holds has finished its GPU work: slots are given back once it has, or set aside)
    for(auto &s : x.slots){
        if(s->busy || s->lost || s->dead) continue;
        // (for a want of host memory it keeps them)
        try{ dropDevice(*s, x.laterDev); } catch(...){ continue; }
        if(s->host){ a->cuMemFreeHost(s->host); s->host = nullptr; }
        s->hostBytes = 0;
    }
    bool some, all;
    freeAll(a, x, x.laterDev, some, all);
    for(auto &s : x.writeSlots){
        if(s->busy || s->lost || s->dead) continue;
        for(CUdeviceptr* p : {&s->in, &s->out, &s->temp, &s->work, &s->packed}) if(*p){ a->cuMemFree(*p); *p = 0; }
        for(uint8_t** p : {&s->host, &s->tab, &s->res}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
        std::free(s->enc);
        s->enc = nullptr;
        s->inBytes = s->outBytes = s->tempBytes = s->workBytes = s->packedBytes = 0;
        s->hostBytes = s->tabBytes = s->resBytes = s->encBytes = 0;
        s->lentOwn = false;
        s->rawStaging = false;
        s->seatStaging = false;
    }
}
}  // namespace

namespace {
thread_local CallSlots* callSlots = nullptr;
// Waits as CallSlots says until at() is false, which asks whether some stream still has such work. Where the limit runs
// out left() asks that once more, marking the call's own slots lost. The caller's work before the call is waited for here
// too, by asking: what comes next would wait for it in the driver
template <typename At, typename Left>
bool waitBeside(const Api* a, const At &at, const Left &left){
    const double limit = callSlots ? callSlots->timeout : gateSeconds(0);
    const auto begin = std::chrono::steady_clock::now();
    auto t0 = begin;
    const auto since = [](const std::chrono::steady_clock::time_point t){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
    const auto callers = [&](){ return callSlots && callSlots->after && *callSlots->after && a->cuEventQuery(*callSlots->after) == 600 /* CUDA_ERROR_NOT_READY */; };
    bool before = callers();
    while(before || at()){
        if(before){
            before = callers();
            t0 = std::chrono::steady_clock::now();
        }
        else if(limit > 0 && since(t0) > limit) return !left();
        // (asked without a pause at first: a look at the kernels' memory ends within microseconds)
        if(since(begin) > 100e-6) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}
bool ownAtWork(const Api* a, const bool lost){
    bool some = false;
    for(int k = 0; callSlots && k < 2; k++){
        if(!callSlots->beside[k] || !callSlots->beside[k]->load() || callSlots->lost[k] || !*callSlots->stream[k]) continue;
        if(a->cuStreamQuery(*callSlots->stream[k]) != 600 /* CUDA_ERROR_NOT_READY */){ callSlots->beside[k]->store(false); continue; }
        some = true;
        if(lost) callSlots->lost[k] = true;
    }
    return some;
}
[[noreturn]] void besideTimedOut(){
    const std::string why = timeoutText(callSlots ? callSlots->what : "read", callSlots ? callSlots->timeout : gateSeconds(0));
    if(callSlots) callSlots->why = why;
    throw GpuFail(why);
}
// (c current, c.m held, no part under way in c) The same for all of c's slots, for a free: calls that wait for their turn
// keep theirs meanwhile, perhaps with a look on their streams. Not for a slot set aside: nothing is freed beside one
bool allBesideEnd(const Api* a, Ctx &c){
    const auto at = [&](){
        for(auto &s : c.slots) if(!s->lost && !s->dead && besideAtWork(a, *s)) return true;
        for(auto &s : c.writeSlots) if(!s->lost && !s->dead && besideAtWork(a, *s)) return true;
        return false;
    };
    return waitBeside(a, at, [&](){ ownAtWork(a, true); return at(); });
}
}  // namespace
CallSlots::CallSlots() : prev(callSlots){ callSlots = this; }
CallSlots::~CallSlots(){ callSlots = prev; }

void queuedBeside(const CUstream s){
    for(int k = 0; s && callSlots && k < 2; k++) if(callSlots->stream[k] && *callSlots->stream[k] == s) callSlots->beside[k]->store(true);
}

void besideEnds(const Api* a){
    if(!waitBeside(a, [&](){ return ownAtWork(a, false); }, [&](){ return ownAtWork(a, true); })) besideTimedOut();
}

void releaseBuffers(const Api* a){
    // (back at once while another GPU read or write is under way, before taking any lock: it may hold the lock of a
    // context whose frees wait for its GPU work)
    if(callsInFlight.load() > 0) return;
    std::lock_guard<std::mutex> g(ctxMutex);
    // (nothing freed, and back at once, when a GPU read or write has started meanwhile: a free waits for the GPU work
    // of its context, that call's too. A call that starts now waits for ctxMutex in context(); every context's lock is
    // held to the end, released on every path, so that no call takes or sets aside a slot in between: a call takes one
    // context's lock at a time, and never ctxMutex under it.)
    if(callsInFlight.load() > 0) return;
    struct AllLocked {
        AllLocked(){ for(auto &x : ctxs) x->m.lock(); }
        ~AllLocked(){ for(auto &x : ctxs) x->m.unlock(); }
    } locked;
    for(auto &x : ctxs){
        if(x->stale) letGoStale(*x);
        if(x->stale || !stillValid(a, *x)) continue;
        CtxScope scope(a, x->ctx);
        // (a context whose set-aside work may still run keeps everything: a free there would wait for that work, which
        // may never end. Its slots whose work has ended go back to use first, and once none is left running its
        // buffers are freed like any other's. The other contexts are freed all the same: their frees wait for no
        // work of this one.)
        if(x->cannotTell.load() || (x->lostCount.load() > 0 && lostWorkPendingLocked(a, *x))) continue;
        freeIdle(a, *x);
        x->memOwn.store(true);
        // (the next call in this context asks the free memory first)
        forgetFreeMemory(*x);
    }
}

namespace {
#if defined(__linux__)
// The folders of the process's cgroups for a controller, innermost first (cgroup v1 and v2), as cpp-zarr finds them
// (read with C's stdio: iostreams would pull much of the C++ runtime's locale code into the library, which links it
// statically)
std::vector<std::string> cgroupFolders(const std::string &controller){
    std::vector<std::string> out;
    FILE* f = std::fopen("/proc/self/cgroup", "re");
    if(!f) return out;
    char buf[4096];
    while(std::fgets(buf, sizeof buf, f)){
        std::string line(buf);
        while(!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        // (hierarchy:controllers:path; v2's controllers are empty)
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a+1);
        if(b == std::string::npos) continue;
        const std::string ctl = line.substr(a+1, b-a-1);
        std::string base;
        if(ctl.empty()) base = "/sys/fs/cgroup";
        else if((","+ctl+",").find(","+controller+",") != std::string::npos) base = "/sys/fs/cgroup/"+controller;
        else continue;
        for(std::string path = line.substr(b+1); ; ){
            out.push_back(base+path);
            if(path.empty() || path == "/") break;
            const size_t k = path.find_last_of('/');
            path = k == 0 || k == std::string::npos ? "/" : path.substr(0, k);
        }
    }
    std::fclose(f);
    return out;
}
// The first number in a file (false for none, or "max")
bool firstNumber(const std::string &file, double &v){
    FILE* f = std::fopen(file.c_str(), "re");
    if(!f) return false;
    char w[64] = {0};
    const bool got = std::fscanf(f, "%63s", w) == 1;
    std::fclose(f);
    if(!got || !std::strcmp(w, "max")) return false;
    char* end = nullptr;
    v = std::strtod(w, &end);
    return end != w;
}
#endif
}  // namespace

// (as cpp-zarr's processMemoryBudget)
uint64_t memoryBudget(){
    uint64_t b = std::numeric_limits<uint64_t>::max();
#if defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    if(pages > 0 && page > 0) b = (uint64_t)pages*(uint64_t)page;
    double v;
    for(const std::string &d : cgroupFolders("memory")){
        // (v2's memory.max; v1's memory.limit_in_bytes, a huge number for no limit)
        if(firstNumber(d+"/memory.max", v) && v > 0) b = std::min(b, (uint64_t)v);
        if(firstNumber(d+"/memory.limit_in_bytes", v) && v > 0 && v < 1e18) b = std::min(b, (uint64_t)v);
    }
    struct rlimit r;
    if(getrlimit(RLIMIT_AS, &r) == 0 && r.rlim_cur != RLIM_INFINITY) b = std::min(b, (uint64_t)r.rlim_cur);
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if(sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) b = mem;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if(GlobalMemoryStatusEx(&st)) b = (uint64_t)st.ullTotalPhys;
#endif
    return b;
}

uint64_t keptPinnedCapFrom(const char* e){
    // (a number of MB, fractions taken and below 0 meaning 0; by default 1024 MB or an eighth of the memory the process
    // may use, whichever is less: cpp-zarr's CPPZARR_KEEP_MB's rule)
    const uint64_t dflt = std::min<uint64_t>(uint64_t(1024) << 20, memoryBudget()/8);
    if(!e || !*e) return dflt;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    // (text that is not a number of MB, such as "1G", which atof took as 1 MB: warned about once a process, the default
    // used)
    if(end == e || *end || v != v){
        static std::atomic<bool> warned{false};
        if(!warned.exchange(true))
            std::fprintf(stderr, "cpp-tiff: CPPTIFF_GPU_KEEP_MB=\"%s\" is not a number of MB: %.0f MB is used\n", e,
                         (double)dflt/(1 << 20));
        return dflt;
    }
    return (uint64_t)std::min(1e18, std::max(0.0, v)*(1 << 20));
}

uint64_t keptPinnedCap(){
    static const uint64_t cap = keptPinnedCapFrom(std::getenv("CPPTIFF_GPU_KEEP_MB"));
    return cap;
}

namespace {
// (a list's entries moved whole to the end of another, the source cleared at once: an insert at the end that throws
// std::bad_alloc leaves both as they were, so that no buffer is ever in two lists, to be freed twice)
void moveAll(std::vector<uint64_t> &from, std::vector<uint64_t> &to){
    to.insert(to.end(), from.begin(), from.end());
    from.clear();
}
// The most that freeing these buffers gives the device back: each GPU buffer's size to the 2 MiB the driver hands memory
// out by, and 2 MiB for a pinned buffer's page tables. 0 where the driver does not say a size
uint64_t givenBack(const Api* a, const Ctx &c, const std::vector<uint64_t> &dev, const std::vector<uint64_t> &host){
    const uint64_t two = (uint64_t)2 << 20;
    uint64_t t = two*host.size();
    for(const uint64_t d : dev){
        CUdeviceptr at = 0;
        size_t n = 0;
        // (the block behind the room goes with the last buffer that has it: not told here)
        if(roomOf(c, (CUdeviceptr)d).own) return 0;
        if(!a->cuMemGetAddressRange || a->cuMemGetAddressRange(&at, &n, (CUdeviceptr)d) || !n) return 0;
        t += alignUp(n, two);
    }
    return t;
}
// n bytes added to the free memory c keeps; false where it keeps none, or n is 0
bool addFreeMemory(Ctx &c, const uint64_t n){
    uint64_t f = c.freeKnown.load();
    while(n && f) if(c.freeKnown.compare_exchange_weak(f, f + n)) return true;
    return false;
}
void keepLater(Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host){
    moveAll(dev, c.laterDev);
    moveAll(host, c.laterHost);
}
// The frees of freeOrKeep (see there), under its locks; whether any were made now, and whether c was found reset.
// ending: the call's own entry in the counts, at its end (null: a call under way that makes room, or one that has none).
// It leaves the counts here, under the context's lock and after its frees. last (with ending): where the context's lock
// was not free the call leaves the counts once it has kept its buffers; else it stays counted, for freeOrKeep to look
// once more (contended set). given: what the frees made give the device back at most (givenBack). stuck: set where the
// wait for what is queued beside parts ran out (see CallSlots), nothing freed then
void freeOrKeepLocked(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool trimPinned,
                      uint64_t keepUpTo, bool &freed, bool &stale, bool idle, bool &now, CallInFlight* ending = nullptr,
                      bool last = true, bool* contended = nullptr, uint64_t* given = nullptr, bool* stuck = nullptr){
    // (the cap read before any lock: its first read asks the system)
    const uint64_t cap = keptPinnedCap();
    std::unique_lock<std::mutex> g(ctxMutex);
    // (c's lock while holding the contexts' lock only if it is free: another call's frees may hold it, waiting for c's
    // GPU work, and every call takes the contexts' lock first. Else that lock is let go, c's waited for, and the
    // buffers kept for later, freed by a call that ends alone.)
    std::unique_lock<std::mutex> gc(c.m, std::try_to_lock);
    // (buffers with room that a read short of memory lets go, its own and, looked at, the idle slots')
    const auto roomShort = [&](const bool slots){
        bool some = false;
        if(idle) for(const uint64_t d : dev) some = some || roomOf(c, (CUdeviceptr)d).own;
        if(idle && slots) for(auto &s : c.slots) some = some || (!s->busy && !s->lost && !s->dead && roomOf(c, s->dec).own);
        if(some) roomAnswer(c, false);
    };
    if(!gc.owns_lock()){
        g.unlock();
        gc.lock();
        roomShort(false);
        stale = c.stale;
        if(!c.stale) keepLater(c, dev, host);
        else letGoStale(c);
        dev.clear();
        host.clear();
        if(contended) *contended = true;
        // (a call that ends: counted still, its buffers in the lists, when freeOrKeep looks once more; else out of the
        // counts here, under the context's lock)
        if(ending && (last || stale)) ending->end();
        return;
    }
    // (a context found reset: its buffers went with it, and their addresses may be new allocations'. A read short of memory, idle, frees
    // all it has each time it ends, and looks once more right before: it leaves them alone then, and the next call finds the context so)
    stale = c.stale || (idle && !stillValid(a, c));
    if(stale){
        letGoStale(c);
        dev.clear();
        host.clear();
        if(ending) ending->end();
        return;
    }
    roomShort(true);
    // (whether no other call is under way: beside the caller itself, which is counted, but a call at its end that has
    // left the counts already (one that comes here a second time): that one frees only with no call at all under way)
    const int self = ending && !ending->countedIn(c) ? 0 : 1;
    if(setAsideIn(c) || c.callsInFlight.load() - c.callsWaiting.load() > self){
        keepLater(c, dev, host);
        // (out of the counts under the context's lock: the next call to end finds it gone, and frees, see freeOrKeep)
        if(ending) ending->end();
        return;
    }
    // (the GPU buffers that writes lent memory with no block left in idle slots go now, with the buffers kept for later:
    // they were the slots' only for the calls that overlapped those writes, see WriteSlot::lentOwn; a want of host memory
    // leaves a slot as it was, for the next call that ends alone)
    for(auto &s : c.writeSlots) if(!s->busy && !s->lost && !s->dead && s->lentOwn){ try{ dropDevice(*s, dev); } catch(...){} }
    moveAll(c.laterDev, dev);
    moveAll(c.laterHost, host);
    if(trimPinned){
        for(auto &s : c.slots){
            if(s->busy || s->lost || s->dead || !s->host || !s->hostGrown || s->hostBytes <= std::max<uint64_t>(cap/2, std::min(keepUpTo, cap))) continue;
            host.push_back((uint64_t)(uintptr_t)s->host);
            s->host = nullptr;
            s->hostBytes = 0;
        }
    }
    if(idle){
        for(auto &s : c.slots) if(!s->busy && !s->lost && !s->dead) dropDevice(*s, dev);
        for(auto &s : c.writeSlots) if(!s->busy && !s->lost && !s->dead) dropDevice(*s, dev);
    }
    // (the frees under c's lock alone: they wait for c's GPU work, and calls on other GPUs go on)
    g.unlock();
    if((!dev.empty() || !host.empty()) && !allBesideEnd(a, c)){
        keepLater(c, dev, host);
        if(stuck) *stuck = true;
        if(ending) ending->end();
        return;
    }
    now = true;
    // (for tests, CPPTIFF_GPU_TEST_FAIL=freedelay:0: frees that take 4 s, as behind other GPU work)
    if(testHook("freedelay", 0)) std::this_thread::sleep_for(std::chrono::seconds(4));
    // (CPPTIFF_GPU_TEST_FAIL=roomdelay:0: the frees of a call short of GPU memory (idle) take 1 s, so that calls that
    // start meanwhile meet the entry gate)
    if(idle && testHook("roomdelay", 0)) std::this_thread::sleep_for(std::chrono::seconds(1));
    // (pinned buffers alone leave the figure of the free memory as it is: they take next to none of it)
    if(given) *given = givenBack(a, c, dev, host);
    bool all = true;
    freeAll(a, c, dev, freed, all);
    // (one kept is not freed: what the caller then says and counts on is as beside other calls)
    if(!all) now = false;
    for(const uint64_t h : host) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
    if(freed) c.memOwn.store(true);
    host.clear();
    // (a call that ends leaves the counts only now, its frees made and the context's lock still held: a call that waits
    // for the others' end (RoomTurn) goes on once the memory is back and its own frees can have the lock. Out of the
    // counts before its frees, it let that call take its turn while they were still being made: the call then found
    // the lock held, kept its own buffers for later, freed nothing, and went on with what was free)
    if(ending) ending->end();
}
}  // namespace

void freeOrKeep(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool trimPinned, uint64_t keepUpTo,
                bool changed, bool idle, CallInFlight* ending, bool read){
    bool freed = false, stale = false, now = false, contended = false;
    uint64_t given = 0;
    freeOrKeepLocked(a, c, dev, host, trimPinned, keepUpTo, freed, stale, idle, now, ending, !ending, &contended, changed ? nullptr : &given);
    // (the context's lock was held, by another call's frees or for a moment by a call that took or gave a slot: this
    // call's buffers are in the lists and it is counted still; looked at once more, so that the last call to end frees
    // also then, and out of the counts there)
    if(ending && contended && !stale) freeOrKeepLocked(a, c, dev, host, trimPinned, keepUpTo, freed, stale, idle, now, ending, true, nullptr, changed ? nullptr : &given);
    // (the free memory asked again, with neither lock held, when the call allocated or this freed: the figure the next
    // call sizes its parts by is then the one its own query would have had. While a slot of c is set aside its work
    // may still run, and the figure is forgotten instead: the next call asks)
    // (a call that allocated nothing and frees what others left, as the last of several calls lent memory at once does:
    // every call that allocated has asked since, and what the frees give back is added to that figure instead. The query
    // waits behind other processes' driver calls, 10 ms at a time on a busy machine, and with no other call under way the
    // caller waits for it. The figure is then too high by less than 2 MiB a buffer, or by what they gave back where another
    // call's query saw them first; that can only make parts too large, which costs nothing: the figure kept only sizes
    // parts, and a call asks the driver before it allocates (askAgain, reserveDevice), which then cuts them. It is too low by
    // what they gave back where another call's query was answered before them and kept only after, until a call next asks,
    // and by what another process gave back since the last query, as where that is given back between two calls: parts that
    // a call's buffers hold may then be smaller than they could be)
    // (nor by a read while other calls are under way: the last of them to end asks, or the next call to start, where it is
    // not known. Eight first reads each asked as they ended, one behind another. A read that only freed has nothing to put
    // right then. A write asks as it ends: the writes of the next burst would all wait for it as they start)
    // (nor by a read short of memory, idle: with none of the library's buffers held the next read asks before it makes any, whatever is
    // known, so that forgotten here the figure is asked for once a read and not twice. Beside memory given back, see nvOnGivenBack, it is
    // asked all the same: there each answer is told apart by whose doing it is)
    if(stale || (!changed && !freed)) return;
    if(setAsideIn(c) || (read && ((idle && !c.nvGivenLook.load()) || c.callsInFlight.load() - c.callsWaiting.load() > (ending ? 0 : 1)))) forgetFreeMemory(c);
    else if(changed || (!(read && !freeMemoryKnown(c)) && !addFreeMemory(c, given))) askFreeMemory(a, c);
}

bool holdsIdle(Ctx &c){
    std::lock_guard<std::mutex> g(c.m);
    bool some = !c.laterDev.empty() || !c.laterRooms.empty();
    for(auto &s : c.slots) some = some || (!s->busy && !s->lost && !s->dead && (s->comp || s->dec || s->temp || s->work));
    for(auto &s : c.writeSlots) some = some || (!s->busy && !s->lost && !s->dead && (s->in || s->out || s->temp || s->work || s->packed));
    return some;
}

void heldBytes(Ctx &c, uint64_t &device, uint64_t &pinned){
    std::lock_guard<std::mutex> g(c.m);
    device = pinned = 0;
    for(auto &s : c.slots){ device += s->compBytes + s->decBytes + s->tempBytes + s->workBytes; pinned += s->hostBytes; }
    for(auto &s : c.writeSlots){
        device += s->inBytes + s->outBytes + s->tempBytes + s->workBytes + s->packedBytes;
        pinned += s->hostBytes + s->tabBytes + s->resBytes;
    }
}

bool makeRoom(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host){
    bool freed = false, stale = false, now = false, stuck = false;
    freeOrKeepLocked(a, c, dev, host, false, 0, freed, stale, true, now, nullptr, true, nullptr, nullptr, &stuck);
    if(stuck) besideTimedOut();
    return now && !stale;
}

void roomFor(std::vector<uint64_t> &v, const size_t n){
    if(v.capacity() - v.size() < n) v.reserve(std::max<size_t>(8, 2*v.size() + n));
}

bool growDeviceLater(const Api* a, CUdeviceptr &p, size_t &have, const size_t need, std::vector<uint64_t> &later, CUresult* failed,
                     const bool exact, const bool marked, Ctx* room, const CUstream s){
    if(need <= have) return false;
    const size_t n = marked ? std::max(grownBytes(need, exact), 2*have) : grownBytes(need, exact);
    // (room for the old buffer in later made before the allocation, so that a want of host memory there cannot lose the
    // new one)
    if(p) roomFor(later, 1);
    CUdeviceptr q = 0;
    CUresult r = 0;
    {
        RoomLock lock;
        if(room){
            lock.take(*room);
            kernelsHere(a, *room, s);
        }
        r = a->cuMemAlloc(&q, n);
    }
    if(r && failed){
        *failed = r;
        return true;
    }
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(n, 0);
    ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
    // (the old buffer let go only once the new one is made)
    if(p) later.push_back((uint64_t)p);
    p = q;
    have = n;
    if(room) room->memOwn.store(true);
    return true;
}

bool atEase(const Ctx &c, const FreeCount &fc, const uint64_t bytes){
    return fc.known && bytes <= fc.bytes/8/(uint64_t)std::max(1, c.callsInFlight.load());
}

bool reserveDevice(const Api* a, Ctx &c, const CUstream s, const Want* w, const size_t n, const bool tight, bool &exact, FreeCount &fc,
                   std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool &freedIdle, const uint64_t extra, const uint64_t spare){
    bool grows = false;
    for(size_t i = 0; i < n; i++) grows = grows || w[i].need > *w[i].have;
    if(!grows && !extra) return false;
    // (a context marked "cannot tell", where nothing let go is ever freed: nothing let go before the new buffers are
    // made, and each grows to at least twice its size, exactly or with its quarter as elsewhere)
    const bool marked = c.cannotTell.load();
    auto exactOf = [](const Want &x){ return (size_t)alignUp(grownBytes(x.need, true), x.whole); };
    auto sizeOf = [&](const Want &x){
        const size_t b = exact ? exactOf(x) : std::max(x.make, x.need);
        return marked ? std::max(b, 2*(size_t)*x.have) : b;
    };
    auto leastOf = [&](const Want &x){
        return marked ? std::max(exactOf(x), 2*(size_t)*x.have) : exactOf(x);
    };
    if(tight && marked) exact = true;
    if(tight && !marked){
        // (the buffers that are too small let go first, and freed with the idle slots' when no other call is under
        // way: none of the call's GPU work is queued. Not for the reserve alone, checked where the call's work may
        // be queued: see nvStartExtra)
        if(grows){
            for(size_t i = 0; i < n; i++){
                if(w[i].need <= *w[i].have || !*w[i].p) continue;
                dev.push_back((uint64_t)*w[i].p);
                *w[i].p = 0;
                *w[i].have = 0;
            }
            freedIdle = makeRoom(a, c, dev, host);
            // (for tests, CPPTIFF_GPU_TEST_FAIL=busythen:0: as if another call had been under way here, so that nothing
            // was freed, and gone by the time the call's ladder makes room itself)
            if(testHook("busythen", 0)) freedIdle = false;
            fc.known = false;
        }
        exact = true;
    }
    // (from the question to the last buffer under the context's room lock, so that what one call finds free no other of
    // the library's takes meanwhile, nor takes it from nvCOMP's start; taken after makeRoom, whose locks and frees must not
    // come under it. The kernels' memory first: where it was let go, the free memory counts it)
    RoomLock room(c);
    kernelsHere(a, c, s);
    uint64_t more = 0, least = 0;
    for(size_t i = 0; i < n; i++){
        if(w[i].need <= *w[i].have) continue;
        least += leastOf(w[i]);
        more += sizeOf(w[i]);
    }
    // (extra: what must stay free beyond the buffers, nvCOMP's start at a context's first use of it; the driver is
    // asked then whatever the call's own count says, unless memory is at ease and the call looks once more right before the
    // start, see FreeCount: a process's first reads asked here one after another, under this lock)
    // (spare: what must stay free beside them for the other calls, see lentWriteSpare; asked as with extra)
    if(extra && fc.found && least + extra + spare > fc.found) throw NoGpuMemory(least + extra + spare, fc.found, extra);
    if(!fc.known || more > fc.bytes || spare || (extra && !(fc.looksAgain && atEase(c, fc, more + extra)))){
        const auto asked = std::chrono::steady_clock::now();
        const uint64_t f = askFreeMemory(a, c);
        fc.lookMs += 1e3*std::chrono::duration<double>(std::chrono::steady_clock::now() - asked).count();
        fc.known = f != 0;
        fc.bytes = f;
        // (a driver that does not say: the allocations decide)
        if(f && more + extra + spare > f){
            if(least + extra + spare > f) throw NoGpuMemory(least + extra + spare, f, extra);
            exact = true;
        }
    }
    for(size_t i = 0; i < n; i++){
        if(w[i].need <= *w[i].have) continue;
        const size_t bytes = sizeOf(w[i]);
        // (the old buffer let go only once the new one is made: one that cannot be leaves the slot as it was; room for it
        // in dev made first, so that a want of host memory there cannot lose the new one)
        if(*w[i].p) roomFor(dev, 1);
        CUdeviceptr q = 0;
        // (for tests, CPPTIFF_GPU_TEST_FAIL=devalloc:<i>: the driver refuses buffer i of every reservation (99: every
        // buffer), although it reports the memory free; each refusal said on stderr, for the tests to count)
        const bool refuse = testHook("devalloc", i) || testHook("devalloc", 99);
        if(refuse) std::fprintf(stderr, "cpptiff test hook devalloc: a reservation's buffer refused\n");
        const CUresult r = refuse ? 2 : a->cuMemAlloc(&q, bytes);
        if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */){
            fc.known = false;
            throw NoGpuMemory(bytes, 0);
        }
        ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
        if(*w[i].p) dev.push_back((uint64_t)*w[i].p);
        *w[i].p = q;
        *w[i].have = bytes;
        c.memOwn.store(true);
        fc.made = true;
        fc.bytes -= std::min<uint64_t>(fc.bytes, bytes);
    }
    return grows;
}

static thread_local SmallerStart* smaller = nullptr;
SmallerStart::SmallerStart() : before(smaller) { smaller = this; }
SmallerStart::~SmallerStart(){ smaller = before; }
bool smallerStart(){ return smaller && smaller->on; }
void memoryRefused(Ctx &c){
    c.noSign.store(true);
    int was = StartFree;
    c.startMemory.compare_exchange_strong(was, StartNotTaken);
}
// (a driver that gives no such piece isn't asked again in this process, and 16 MiB are counted)
static std::atomic<bool> noPiece{false};
uint64_t startBase(const Ctx &c){
    return smallerStart() && !noPiece.load(std::memory_order_relaxed) && c.api && c.api->cuMemCreate ? (uint64_t)4 << 20 : nvStartBase;
}

// Whether the driver has the memory for kernels that print already, so that nvCOMP's zstd decompressor finds it there: 1 yes, 0 no or not known,
// -1 not to be told. The driver is asked to set the size of its print buffer to what it is, which it refuses once such a kernel has run. 1 has
// always meant that the memory is there; 0 often stands where it is, too
static int printMemoryThere(const Api* a){
    static std::atomic<bool> stop{false};
    // (outside the relaxed mode the second call spoils a CUDA graph capture under way in any thread: not asked where the driver has no such mode)
    if(!a || !a->cuCtxGetLimit || !a->cuThreadExchangeStreamCaptureMode || stop.load()) return -1;
    const CaptureRelaxed relaxed(a);
    size_t n = 0, now = 0;
    if(a->cuCtxGetLimit(&n, 1 /* CU_LIMIT_PRINTF_FIFO_SIZE */) || !n) return -1;
    const CUresult r = a->cuCtxSetLimit(1, n);
    if(r) return r == 1 /* CUDA_ERROR_INVALID_VALUE */ ? 1 : -1;
    // (it was set: read back, as a driver may round it. Not the size it had: that one set again, and not asked any more)
    if(a->cuCtxGetLimit(&now, 1) || now != n){
        a->cuCtxSetLimit(1, n);
        stop.store(true);
        return -1;
    }
    return 0;
}

uint64_t roomAtMost(){
#ifdef __linux__
    // (tried on Linux alone)
    const char* const e = std::getenv("CPPTIFF_GPU_ROOM");
    if(!e || !*e) return roomMost;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(e, &end, 10);
    return *end || n > roomMost >> 20 ? roomMost : (uint64_t)n << 20;
#else
    return 0;
#endif
}

namespace {
// The lengths a buffer's room can have, each in 16 or 32 pieces, as every piece costs the driver a call: the block behind them all is 16, 64 and 64 MiB
struct RoomLength { uint64_t front, behind; size_t pieces; };
const RoomLength roomLengths[3] = {{(uint64_t)16 << 20, (uint64_t)256 << 20, 16}, {(uint64_t)64 << 20, (uint64_t)1024 << 20, 16}, {(uint64_t)64 << 20, roomMost, 32}};
}  // namespace

int roomLengthFor(const uint64_t front, const uint64_t behind){
    const uint64_t most = roomAtMost();
    for(int i = 0; i < 3 && most; i++) if(front <= roomLengths[i].front && behind <= std::min(roomLengths[i].behind, most)) return i + 1;
    return 0;
}

void noteFollowed(Ctx &c, const uint64_t ns, const int length){
    if(!length) return;
    c.followedNs += ns;
    int was = c.roomWant.load();
    while(was < length && !c.roomWant.compare_exchange_weak(was, length)){}
}

namespace {
// What is made next of the slot's buffer for decoded strips, where a part needs need of its four (its staging's copy, the strips, statuses, nvCOMP's): how many bytes, and with which
// length of room. false: nothing. Made anew once following took long enough (roomMark), or where the buffer has room and must grow. The block of memory behind a longer room is a
// quarter at most of what the slot's four buffers hold with the part's, else the room is the shortest, whose 16 MiB a part of any size may have: small files are read again and again. Not where work was ever set aside, since whether that ended
// may never have been known, nor without a sentinel (a reset goes unseen)
struct RoomPlan { size_t bytes; uint64_t part, front, behind; size_t pieces; };
bool roomPlan(const Api* a, Ctx &c, const Slot &sl, const size_t need[4], const bool now, RoomPlan &w){
    const int want = c.roomWant.load();
    const uint64_t most = roomAtMost();
    if(!want || !most || !a->room.all() || !c.sentinel || c.cannotTell.load() || c.hadLost.load() || setAsideIn(c)) return false;
    const cpptiff_gpuroom::Room there = roomOf(c, sl.dec);
    const bool due = now || c.followedNs.load() > c.roomDue.load() || testHook("room", 0), grows = there.own && need[1] > sl.decBytes;
    if(!due && !grows) return false;
    const auto after = [](const size_t have, const size_t n){ return n > have ? grownBytes(n, false) : have; };
    w.bytes = after(sl.decBytes, need[1]);
    w.part = (uint64_t)after(sl.compBytes, need[0]) + w.bytes + after(sl.workBytes, need[2]) + after(sl.tempBytes, need[3]);
    for(int i = want - 1; i >= 0; i--){
        const RoomLength &l = roomLengths[i];
        w.front = l.front;
        w.behind = std::min(l.behind, most);
        w.pieces = l.pieces;
        if(!grows && there.behind >= w.behind && there.front >= w.front) return false;
        if(!i || 3*(std::max(w.front, w.behind)/w.pieces) <= w.part) return true;
    }
    return false;
}
// (free memory for the block four times over, the part's buffers three times, the other part's and those that go only as the read ends among them, and nvCOMP's start)
bool roomEase(const Api* a, Ctx &c, const RoomPlan &w, const uint64_t extra, FreeCount &fc){
    fc.bytes = askFreeMemory(a, c);
    fc.known = fc.bytes != 0;
    return fc.known && fc.bytes >= 4*(uint64_t)roomList().rooms.takes(a->room, c.device, w.front, w.behind, w.pieces) + 3*w.part + extra;
}
}  // namespace

bool roomNow(const Ctx &c, const uint64_t ns){
    const uint64_t takes = std::max(roomMakeNs + (c.roomTried.load() ? 0 : roomTryNs), std::min<uint64_t>(testHookNumber("roomtook", c.roomTook.load()/1000000)*1000000, 1000000000));
    // (for tests, roomnow:0: always; roomtook:<ms> in place of the time measured)
    return testHook("roomnow", 0) || ns/1000*(roomDueNs/1000) > roomNowTimes*takes/1000*(c.roomDue.load()/1000);
}

bool roomAround(const Api* a, Ctx &c, Slot &sl, const size_t need[4], const uint64_t extra, FreeCount &fc, std::vector<uint64_t> &dev, const CUevent after, const bool first, const bool now){
    RoomPlan w;
    const bool tried = c.roomTried.load();
    // (not in a read that goes by what the reads before it found: the driver is not asked)
    if(fc.found || (!tried && !first) || !roomPlan(a, c, sl, need, now, w)) return false;
    RoomList &r = roomList();
    roomFor(dev, 1);
    {
        // (its entry's place first)
        std::lock_guard<std::mutex> g(r.m);
        if(r.owners.size() + 8 > r.owners.capacity()) r.owners.reserve(2*r.owners.size() + 16);
    }
    bool made = false;
    struct Trying { std::atomic<bool>* of; ~Trying(){ if(of) of->store(false); } } trying{nullptr};
    {
        // (tried alone: another call makes its buffers, and the next part asks again)
        RoomLock room;
        room.held = std::unique_lock<std::mutex>(c.roomM, std::try_to_lock);
        if(!room.holds() || (!tried && c.roomTrying.exchange(true))) return false;
        if(!tried) trying.of = &c.roomTrying;
        kernelsHere(a, c, sl.stream);
        bool ease = roomEase(a, c, w, extra, fc);
        if(!tried){
            // (the first without the lock: it can take 0.4 s, and other calls make their buffers meanwhile)
            room.release();
            if(ease && !c.roomStream){
                std::lock_guard<std::mutex> g(c.m);
                ease = !a->cuStreamCreate(&c.roomStream, 1 /* CU_STREAM_NON_BLOCKING */);
            }
        }
        if(ease){
            CUdeviceptr q = 0;
            const auto t0 = std::chrono::steady_clock::now();
            const RoomWaitAfter behind(after);
            try{ made = !r.rooms.make(a->room, c.device, &c, w.bytes, w.front, w.behind, w.pieces, q) && r.rooms.fit(a->room, c.device, &c, q, c.roomStream); }
            catch(const std::bad_alloc&){}
            c.roomTook.store((uint64_t)std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count());
            // (what was free before it says nothing now)
            fc.known = false;
            if(made){
                {
                    std::lock_guard<std::mutex> g(r.m);
                    try{ r.owners.push_back({q, &c}); } catch(...){}
                }
                if(sl.dec) dev.push_back((uint64_t)sl.dec);
                sl.dec = q;
                sl.decBytes = w.bytes;
                c.memOwn.store(true);
                fc.made = true;
                c.roomTried.store(true);
            }
        }
    }
    roomAnswer(c, made);
    return made;
}

uint64_t nvStartExtra(Ctx &c, const bool zstd, const bool deflate, const bool comp){
    const bool z = zstd && c.nvZstd.load(std::memory_order_relaxed) == NvNotUsed;
    const bool any = z || (deflate && c.nvDeflate.load(std::memory_order_relaxed) == NvNotUsed) ||
                     (comp && c.nvComp.load(std::memory_order_relaxed) == NvNotUsed);
    // (the test hook asked only where there is a reserve to give: a warm call reads the states and nothing else)
    if(!any || testHook("nvstart", 0)) return 0;
    // (the sign asked where the smaller count depends on it)
    if(smallerStart() && (c.nvZstd.load() == NvCannotStart || c.nvDeflate.load() == NvCannotStart || c.nvComp.load() == NvCannotStart)) memoryRefused(c);
    if(smallerStart() && z && !c.noSign.load() && (c.startMemory.load() == StartNotTaken || c.startMemory.load() == StartOther) &&
       printMemoryThere(c.api) == 1){
        c.startMemory.store(StartFree);
        // (memory refused in another thread since noSign was looked at: that takes the sign back)
        if(c.noSign.load()) memoryRefused(c);
    }
    return nvStartNeed(c, z);
}

void NvStartGuard::take(Ctx &c, const bool zstd, const bool deflate, const bool comp){
    std::atomic<int>* state[3] = {&c.nvZstd, &c.nvDeflate, &c.nvComp};
    const bool want[3] = {zstd, deflate, comp};
    for(int i = 0; i < 3; i++){
        if(!want[i] || held[i].owns_lock() || state[i]->load(std::memory_order_relaxed) != NvNotUsed) continue;
        held[i] = std::unique_lock<std::mutex>(c.nvStartM[i]);
        if(state[i]->load() != NvNotUsed) held[i].unlock();
    }
}

static thread_local WaitScope* callWaits = nullptr;
WaitScope::WaitScope() : prev(callWaits){ callWaits = this; }
WaitScope::~WaitScope(){ callWaits = prev; }
namespace {
// (a wait's time added to the call's as it ends, however it ends; forLock: a wait for the room lock)
struct WaitNoted {
    const bool forLock;
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit WaitNoted(const bool lock = false) : forLock(lock){}
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    ~WaitNoted(){
        if(!callWaits) return;
        const double s = seconds();
        callWaits->spent += s;
        if(forLock) callWaits->lock += s;
    }
};
}  // namespace

void slowStartForTests(){
    if(testHook("startslow", 0)) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for(int n = 1; n < 10; n++){
        if(!testHook("startslow", n)) continue;
        const auto say = [](const char* when){
            std::fprintf(stderr, "cpptiff test hook startslow: a start held %s %lld\n", when, (long long)
                         std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
        };
        say("from");
        std::this_thread::sleep_for(std::chrono::milliseconds(100*n));
        say("until");
    }
}

bool RoomLock::take(Ctx &c, const double seconds){
    release();
    held = std::unique_lock<std::mutex>(c.roomM, std::defer_lock);
    // (free, as nearly always: no clock read)
    if(held.try_lock()) return true;
    const double limit = seconds > 0 ? seconds : gateSeconds(0);
    // (a call that waited its limit out for its turn, whose limit can be the longer one, has 1 s for the lock still)
    const double s = callWaits ? std::max(limit - callWaits->spent, std::min(limit, 1.0) - callWaits->lock) : limit;
    const WaitNoted waited(true);
    while(!held.try_lock()){
        if(waited.seconds() > s) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

bool kernelsHere(const Api* a, Ctx &c, const CUstream s){
    if(!c.check || !a->cuLaunchKernel) return true;
    // (ct_check over no statuses: it reads and writes nothing)
    CUdeviceptr none = 0;
    uint32_t n = 0;
    uint64_t zero = 0;
    void* args[] = {&none, &none, &none, &n, &none, &none, &none, &n, &none, &zero, &zero, &none};
    const CUresult r = a->cuLaunchKernel(c.check, 1, 1, 1, 256, 1, 1, 0, s, args, nullptr);
    if(!r) queuedBeside(s);
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) memoryRefused(c);
    return r != 2;
}

bool kernelsBack(const Api* a, Ctx &c, const CUstream s){
    for(int i = 0; ; i++){
        {
            RoomLock room(c);
            if(kernelsHere(a, c, s)) return true;
        }
        if(i == 50) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

std::string kernelsTakenText(const std::string &what){
    const bool advise = !setAsideAnywhere() && !markedAnywhere();
    return (isGpuText(what) ? what.substr(std::strlen(CPPTIFF_GPU_ERROR_PREFIX)) : what)+
           "; the GPU memory the driver keeps for running kernels was given up when the GPU ran out, and other code has taken "
           "it: free GPU memory that other code holds"+
           (advise ? " (for example torch.cuda.empty_cache(), or CuPy's memory pool's free_all_blocks())" : "")+" and try again";
}

namespace {
// A module whose load makes the driver add to the memory it keeps for a context's kernels what nvCOMP's zstd decompressor
// needs there: nvCOMP's kernels can print (vprintf), and it is for a kernel that can print that the driver makes this room,
// as its module is loaded. With it loaded, nvCOMP's starts found all they need with 1.6 MiB free on a TITAN V and 0.9 on
// an A100 (nvCOMP 5.3, 6.0 and 6.1, NVIDIA's driver 580.173.02; with eager module loading 12 to 20 MiB more, see
// nvStartNeed). It takes what zstd's start takes without it, 38 and 50 MiB in all, and 4 to 37 ms once a context, and is
// loaded only where less is free than the start is counted to need in full (startRoom). Its kernel is never launched, so it prints nothing, and the output and
// the buffer of a caller's own printf stay as they were. A driver on which it does nothing, or that refuses it, leaves
// nvCOMP's start as it was: made under the room lock, with nvStartNeed free
const char* const startPtx = R"CTPTX(
.version 7.0
.target sm_70
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.global .align 1 .b8 ct_start_format[1] = {0};
.visible .entry ct_start_room(.param .u32 ct_start_room_param_0)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<2>;
	.reg .b64 	%rd<3>;
	ld.param.u32 	%r1, [ct_start_room_param_0];
	setp.eq.u32 	%p1, %r1, 0;
	@%p1 bra 	DONE;
	mov.u64 	%rd1, ct_start_format;
	cvta.global.u64 	%rd2, %rd1;
	{
	.param .b64 param0;
	st.param.b64 	[param0+0], %rd2;
	.param .b64 param1;
	st.param.b64 	[param1+0], 0;
	.param .b32 retval0;
	call.uni (retval0), vprintf, (param0, param1);
	}
DONE:
	ret;
}
)CTPTX";
}  // namespace

// Whether the memory that nvCOMP's start is counted to need can really be had: as much taken from the driver and given back at once, as physical
// memory that is mapped nowhere, which waits for no GPU work, where cuMemFree waits for all of the context's. Then looked at once more: started only
// where the driver shows it as free again. Refused for memory, or not shown again, three times in a process, once a call at most, or any other answer:
// not asked for any more, and the count takes 16 MiB (startBase)
static bool roomProven(const Api* a, Ctx &c, const uint64_t need, uint64_t &freeB){
    struct { int type, handleTypes, at, device; void* handleMeta; unsigned char compression, rdma; unsigned short usage; unsigned char reserved[4]; } p = {};   // (CUmemAllocationProp)
    p.type = p.at = 1;   // (pinned, on a device)
    CUdevice d = 0;
    size_t unit = 0;
    unsigned long long h = 0;
    // (for tests, CPPTIFF_GPU_TEST_FAIL=startpiece:<error>: refused so; startrelease:1: not given back; startback:0: not shown as free after)
    CUresult r = a->cuCtxGetDevice(&d);
    p.device = (int)d;
    if(!r) r = a->cuMemGetAllocationGranularity(&unit, &p, 0 /* minimum */);
    if(!r && !unit) r = 1;
    if(!r) r = testHook("startpiece", 2) ? 2 : testHook("startpiece", 801) ? 801 : a->cuMemCreate(&h, (size_t)((need + unit - 1)/unit*unit), &p, 0);
    const bool had = !r;
    if(!r) r = a->cuMemRelease(h);
    if(!r && testHook("startrelease", 1)) r = 1;
    if(!r) freeB = testHook("startback", 0) ? 1 : askFreeMemory(a, c);
    static std::atomic<int> putOff{0};
    if(r && (had || r != 2 /* CUDA_ERROR_OUT_OF_MEMORY */)) noPiece.store(true);
    else if((r || freeB < need) && smaller && !smaller->pieceRefused){
        smaller->pieceRefused = true;
        if(++putOff >= 3) noPiece.store(true);
    }
    return !r && freeB >= need;
}

int startRoom(const Api* a, Ctx &c, const CUstream s, const bool zstdDecompressor, uint64_t &freeB){
    const char* const gone = "cuLaunchKernel: out of memory";
    if(!kernelsHere(a, c, s)) throw NoKernelMemory(gone);
    // (what follows waits for the context's GPU work, the look too, and with no limit: a module's load, nvCOMP's start)
    besideEnds(a);
    freeB = askFreeMemory(a, c);
    // (scarce: less than the start as counted in full)
    const auto close = [&](){ return !freeB || freeB < nvStartBase + nvStartBeside(c, zstdDecompressor); };
    bool scarce = close();
    // (a failed query (0) is not taken as short: unknown, as elsewhere)
    if(freeB && freeB < nvStartNeed(c, zstdDecompressor)) return StartShort;
    // (only where memory is scarce: else the start has room for that memory too)
    if(zstdDecompressor && scarce && c.startMemory.load() == StartNotTaken && !c.startRefused.load()){
        CUmodule m = nullptr;
        // (for tests, CPPTIFF_GPU_TEST_FAIL=startmodule:<error>: the driver refuses the module with that error)
        const CUresult r = testHook("startmodule", 2) ? 2 : testHook("startmodule", 218) ? 218 : a->cuModuleLoadDataEx(&m, startPtx, 0, nullptr, nullptr);
        if(!r){
            c.startModule = m;
            c.memOwn.store(true);
            // (whether it took that memory: half of it at least gone from what was free. Else it can be there already, or come only as such a kernel
            // runs, or something else took what is gone: counted on, until the sign says that it is there)
            const uint64_t now = askFreeMemory(a, c);
            c.startMemory.store(freeB && now && freeB >= now + nvStartPerSm*(uint64_t)std::max(c.sms, 1)/2 ? StartTaken : StartOther);
            freeB = now;
        }
        else{
            // (a load that failed can have let go of the kernels' memory: taken back at once, and not tried again in this context)
            c.startRefused.store(true);
            memoryRefused(c);
            if(!kernelsHere(a, c, s)) throw NoKernelMemory(gone);
            besideEnds(a);
            freeB = askFreeMemory(a, c);
            if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) return StartRefused;
            c.startMemory.store(StartOther);
        }
        scarce = close();
        if(freeB && freeB < nvStartNeed(c, zstdDecompressor)) return StartShort;
    }
    return !scarce || !freeB || roomProven(a, c, nvStartNeed(c, zstdDecompressor), freeB) ? StartReady : StartShort;
}

// (a slot of a call that queues little beside, given back at its end, or set aside where its work is not known to have ended)
namespace {
struct OneSlot {
    const Api* a; Ctx &c; Slot &sl; CallSlots of; bool lost = false;
    OneSlot(const Api* api, Ctx &ctx, const double timeout) : a(api), c(ctx), sl(takeSlot(ctx)) { of.take(0, sl); of.timeout = timeout; }
    ~OneSlot(){ if(lost || of.lost[0]) setAside(a, c, sl); else giveSlot(c, sl); }
    bool there() const { return sl.stream && sl.done; }
};
}
const char* gpuFreeFor(const Api* a, Ctx &c, const CUstream caller){
    if(!a->cuMemcpyDtoDAsync || !c.sentinel) return "no copy can be made on the GPU";
    OneSlot one(a, c, 0);
    if(!one.there()) return "no stream of the library's";
    // (an event of its own: a slot whose event is not done yet counts as one with work of the library's in it)
    struct Own { const Api* a; CUevent e = nullptr; explicit Own(const Api* x) : a(x) {} ~Own(){ if(e) a->cuEventDestroy(e); } } own(a);
    if(a->cuEventCreate(&own.e, 2 /* CU_EVENT_DISABLE_TIMING */)){ own.e = nullptr; return "no event"; }
    const auto within = [&](const double ms){
        const auto from = std::chrono::steady_clock::now();
        for(;;){
            const CUresult r = a->cuEventQuery(own.e);
            if(!r) return true;
            if(r != 600 /* CUDA_ERROR_NOT_READY */ || std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count() > 1e-3*ms) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    };
    // (by an event: cuStreamQuery calls a blocking stream empty while kernels run on the default one)
    if(a->cuEventRecord(own.e, caller) || !within(1)) return "the program's work goes on";
    if(a->cuMemcpyDtoDAsync(c.sentinel + 128, c.sentinel, 128, one.sl.stream)) return "no copy can be made on the GPU";
    // (one still held up as the slot goes back is looked for by whoever waits for the library's work: see besideAtWork)
    queuedBeside(one.sl.stream);
    if(a->cuEventRecord(own.e, one.sl.stream) || !within(3)) return "the GPU has other work";
    one.sl.beside.store(false);
    return nullptr;
}

uint64_t startToLendTakes(Ctx &c){
    SmallerStart small;
    small.on = true;
    // (asks for the sign, see printMemoryThere)
    nvStartExtra(c, true, false);
    const int has = c.startMemory.load();
    return has == StartFree || has == StartTaken ? startBase(c) : nvStartBase + nvStartPerSm*(uint64_t)std::max(c.sms, 1);
}

const char* startToLend(const Api* a, Ctx &c, const uint64_t most, const double timeout, bool &started){
    // (the call's lists and the frames, nvCOMP's own memory, what they are decoded to, and behind that as much of our own as behind any other batch's strips, see endGap)
    const uint64_t tempAt = 4096, outAt = (uint64_t)244 << 10, outEnd = (uint64_t)256 << 10;
    const size_t bytes = (size_t)startWorkBytes;
    started = false;
    try{
        NvStartGuard guard;
        guard.held[0] = std::unique_lock<std::mutex>(c.nvStartM[0], std::try_to_lock);
        if(!guard.held[0].owns_lock() || c.nvZstd.load() != NvNotUsed) return "another call starts it";
        RoomLock room;
        if(!room.take(c, 0.01)) return "another call takes GPU memory";
        OneSlot one(a, c, timeout);
        if(!one.there()) return "no stream of the library's";
        // (the memory for its first frames goes back where it does not start: a read that ends the trial of a start, and lets go of that memory, comes only after one)
        struct Back { const Api* a; Ctx &c; const OneSlot &one; const bool &started; ~Back(){ if(started || one.lost) return; if(const CUdeviceptr w = c.startWork.exchange(0)){ a->cuMemFree(w); c.memOwn.store(true); } } } back{a, c, one, started};
        const uint64_t takes = startToLendTakes(c), inFull = nvStartNeed(c, true);
        SmallerStart small;
        small.on = true;
        const uint64_t before = askFreeMemory(a, c);
        uint64_t device = 0, pinned = 0;
        heldBytes(c, device, pinned);
        if(before < nvStartNeed(c, true) || (most && before + device < takes + most)) return "too little GPU memory is free";
        CUdeviceptr w = c.startWork.load();
        if(!w){
            CUdeviceptr p = 0;
            if(a->cuMemAlloc(&p, bytes)) return "too little GPU memory is free";
            c.startWork.store(w = p);
            c.memOwn.store(true);
        }
        uint64_t f = 0;
        const int got = startRoom(a, c, one.sl.stream, true, f);
        if(got != StartReady) return got == StartRefused ? "the driver refused the memory" : "too little GPU memory is free";
        slowStartForTests();
        const auto* const q = cpptiff_forecast::probe();
        // (from the slot's pinned buffer, which its last part has left: a copy from pageable memory may wait for other work of the program's, on any stream)
        std::vector<uint64_t> none;
        if(one.sl.host && one.sl.hostBytes < 4096) return "its pinned buffer is too small";
        growPinnedLater(a, one.sl.host, one.sl.hostBytes, 4096, none, 0, false);
        uint8_t* const up = one.sl.host;
        std::memset(up, 0, 4096);
        uint64_t in = 1024, out = outAt, biggest = 0, sum = 0;
        for(int i = 0; i < 2; i++){
            const uint64_t t[4] = {w + in, q[i].size, q[i].decoded, w + out};
            if(in + q[i].size > tempAt || out + q[i].decoded > outEnd) return "its first frames are too big";
            std::memcpy(up + in, q[i].bytes, q[i].size);
            for(int k = 0; k < 4; k++) std::memcpy(up + 16*k + 8*i, &t[k], 8);
            in += alignUp(q[i].size, 256); out += alignUp(q[i].decoded, 256);
            biggest = std::max<uint64_t>(biggest, q[i].decoded); sum += q[i].decoded;
        }
        const NvcompOpts o{};
        size_t temp = 0;
        if(a->tempSize6[Zstd] ? a->tempSize6[Zstd](2, biggest, o, &temp, sum, one.sl.stream) : a->tempSize5[Zstd](2, biggest, o, &temp, sum)) return "nvCOMP does not say what its first frames need";
        if(temp > outAt - tempAt) return "its first frames need more memory";
        if(a->cuMemcpyHtoDAsync(w, up, 4096, one.sl.stream)) return "the copy of its first frames failed";
        one.lost = true;
        const auto first = [&]{ return a->decompressAsync[Zstd]((const void* const*)w, (const size_t*)(w + 16), (const size_t*)(w + 32), (size_t*)(w + 512), 2, (void*)(w + tempAt),
                                                                outAt - tempAt, (void* const*)(w + 48), o, (int*)(w + 768), one.sl.stream); };
        const char* const which = "zstd decompressor";
        std::string failed;
        try{
            int r = first();
            if(nvStartRetry(c.nvZstd, r, false, which)){ r = first(); nvStartRetry(c.nvZstd, r, true, which); }
            if(r) failed = "nvCOMP";
        }
        catch(const NvStartFailed&){ failed = "nvCOMP"; }
        started = c.nvZstd.load() == NvStarted;
        uint64_t atFirst = std::max<uint64_t>(inFull, 1);
        // (counted as not started from here on, before any other read sees it started: what the start took is known only below)
        if(started){
            c.startMarkUntil[Zstd].store(~(uint64_t)0);
            c.startMark[Zstd].store(atFirst);
            c.lend.onTrial.store(true);
        }
        c.memOwn.store(true);
        if(a->cuEventRecord(one.sl.done, one.sl.stream)) return "its end cannot be waited for";
        waitFor(a, one.sl.done, timeout, "read", nullptr);
        one.lost = false;
        one.sl.beside.store(false);
        const uint64_t after = askFreeMemory(a, c), took = std::min(takes + ((uint64_t)2 << 20), before - std::min(before, after));
        // (unless a read of another thread has ended the trial by now)
        if(started) c.startMark[Zstd].compare_exchange_strong(atFirst, std::max<uint64_t>(inFull - std::min(inFull, took), 1));
        return failed.empty() ? nullptr : "nvCOMP could not start";
    }
    catch(const std::exception&){ return "it failed"; }
}

// (a start failed in the process: nvCOMP's next call, of any codec and in any context, may return its error once)
static std::atomic<bool> nvStale{false};
bool nvStartStale(){ return nvStale.load(); }

bool nvStartRetry(std::atomic<int> &state, const int status, const bool again, const char* what){
    if(!status){
        int was = NvNotUsed;
        if(state.load(std::memory_order_relaxed) == NvNotUsed) state.compare_exchange_strong(was, NvStarted);
        return false;
    }
    if(status != 1000 /* nvcompErrorCudaError */) return false;
    const bool starting = state.load() != NvStarted;
    if(!again){
        if(starting) return true;
        return nvStale.exchange(false);
    }
    if(!starting) return false;
    int was = NvNotUsed;
    state.compare_exchange_strong(was, NvCannotStart);
    nvStale.store(true);
    throw NvStartFailed(nvStartFailedText(what));
}

std::string nvCannotStartWhy(const char* what){
    return std::string("its ")+what+" could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and "
           "nvCOMP does not let it start there again in this process";
}

std::string nvStartFailedText(const char* what){
    return std::string("nvCOMP's ")+what+" could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), "
           "and nvCOMP does not let it start there again in this process: GPU reads and writes on this GPU do its work on the CPU from "
           "now on (with CPPTIFF_GPU_STRICT=1 they fail), and a process started with GPU memory free uses nvCOMP again";
}

bool roomWantedNow(const Ctx &c){ return c.roomWanted.load(std::memory_order_relaxed) > 0; }
void waitAtGate(const Ctx &c, const double seconds){
    // (a call that a lender makes waits for none: the one that waits here may wait for the read that asks that lender)
    if(insideQuestion()) return;
    const auto t0 = std::chrono::steady_clock::now();
    while(c.roomWanted.load() > 0){
        if(seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
double gateSeconds(const uint64_t bytes){
    const double dflt = 30.0 + (double)bytes/50e6;
    const double t = gpuTimeout(dflt);
    return t > 0 ? t : dflt;
}
void turnDelay(const RoomTurn &turn){
    if(turn.held && testHook("turndelay", 0)) std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

void RoomTurn::lower(){ wanting = false; ctx->roomWanted--; }
RoomTurn::~RoomTurn(){
    madeRoom();
    if(held) ctx->roomTurnM.unlock();
}
bool RoomTurn::wait(Ctx &c, const double limit){
    // (nor here)
    if(insideQuestion()) return false;
    ctx = &c;
    // (what the call's waits before this one left of the limit; none left: looked for once)
    const double seconds = limit > 0 ? std::max(1e-3, limit - (callWaits ? callWaits->spent : 0)) : 0;
    const WaitNoted waited;
    // (the gate up from now until the call has tried again: madeRoom)
    if(!wanting){ wanting = true; c.roomWanted++; }
    auto late = [&](){ return seconds > 0 && waited.seconds() > seconds; };
    if(!held){
        {
        const OneMore<std::atomic<int>> waits(c.callsWaiting);
        for(;;){
            if(c.callsInFlight.load() - c.callsWaiting.load() <= 0 && c.roomTurnM.try_lock()){ held = true; break; }
            if(late()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        }
        if(!held){
            madeRoom();
            return false;
        }
    }
    // (its turn: calls that began meanwhile end, or come to wait for this one)
    while(c.callsInFlight.load() - c.callsWaiting.load() > 1){
        if(late()){
            madeRoom();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // (the context's lock taken and let go once: a call that ends leaves the counts under that lock, after its frees, so
    // that a call that saw it leave them in that moment makes its room only once that lock is free, rather than find it
    // held and keep for later what it would have freed. Only a call that waited for its turn comes here)
    { std::lock_guard<std::mutex> g(c.m); }
    return true;
}

void ckSetup(const Api* a, const CUresult r, const char* what){
    // (CPPTIFF_GPU_TEST_FAIL=setupoom:0, for the tests: every setup step taken as short of GPU memory; what it made is
    // lost, a few streams or events a call)
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */ || testHook("setupoom", 0)) throw NoGpuMemory(0, 0);
    ck(a, r, what);
}

void ckSetupHost(const Api* a, const CUresult r, const char* what){
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(0, 0, 0, true);
    ck(a, r, what);
}

std::string noMemoryText(const Ctx* c, const char* what, const uint64_t need, const uint64_t freeB, const bool freed, const bool smallest,
                         const bool several, const bool setup, const uint64_t startExtra, const bool host, const bool lent,
                         const uint64_t lentBytes){
    const bool read = !std::strcmp(what, "read");
    // (an allocation can fail although the driver reported enough free memory, as another process or pool took it
    // meanwhile: said so, rather than more needed than free)
    const std::string needMiB = std::to_string((need + ((1 << 20) - 1)) >> 20), freeMiB = std::to_string(freeB >> 20);
    const std::string startPart = startExtra ? " ("+std::to_string((startExtra + ((1 << 20) - 1)) >> 20)+" MiB of it for nvCOMP's start on this GPU)" : "";
    const bool pinned = setup && host;
    std::string t = std::string(pinned ? "Not enough pinned host memory for this " : "Not enough GPU memory for this ")+what+" ("+
                    (pinned ? std::string("cuMemHostAlloc, for its setup")
                     : setup ? freeMiB+" MiB free, for its setup"
                           : (need <= freeB ? needMiB+" MiB needed"+startPart+"; the driver reported "+freeMiB+" MiB free but could not allocate it"
                                            : needMiB+" MiB more needed"+startPart+", "+freeMiB+" MiB free")+
                             (smallest ? ", for its smallest part" : ""))+
                    (lent && lentBytes && !pinned ? ", "+std::to_string(lentBytes >> 20)+" MiB lent to it" : std::string())+"): ";
    // (the contexts with set-aside work asked first whether it has ended: see setAsideAnywhere)
    // (a context marked "cannot tell" anywhere counts as set-aside work elsewhere: torch.cuda.empty_cache() gives back every
    // GPU's cache and would wait for its work too)
    const bool setAsideSomewhere = setAsideAnywhere() || markedAnywhere();
    const bool setAsideHere = c && setAsideIn(*c);
    // (a context marked "cannot tell": its buffers kept until it is reset or destroyed, the words shared with cpp-zarr)
    const bool marked = c && c->cannotTell.load();
    t += freed ? "cpp-tiff freed its own kept GPU buffers first"
       : marked ? "cpp-tiff keeps its own GPU buffers in this CUDA context, where work it cannot ask about may still run (a free there "
                  "would wait for it), until the context is reset or destroyed"
       : setAsideHere ? "cpp-tiff could not free its own kept GPU buffers while the work of a call that timed out may still run"
       : setup && !c ? "cpp-tiff has made no GPU buffers of its own in this CUDA context yet"
       : "cpp-tiff could not free its own kept GPU buffers while other GPU reads or writes were under way (gpu_release_buffers() frees "
         "them between calls)";
    if(pinned) return t+"; free host memory that other code holds or pins (pinned memory is also limited by the system's limit on "
                        "locked memory)";
    // (a context marked "cannot tell": no advice to free memory there, nor to ask an allocator again, whose refusal would
    // give its cache back and wait for that work: the own context's clause, as where work is set aside here)
    if(marked){
        t += "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there waits for "
             "it)";
        if(read && several) t += ", or read fewer files at a time";
        if(!read) t += ", or write on the CPU from a copy of the data in host memory";
        return t;
    }
    // (a call lent memory by its caller: that caller can ask its allocator again, which gives its cache back before it refuses)
    if(lent) t += "; free GPU memory that other code holds (a caller that lends GPU memory to its calls, as the Python wrapper does from "
                  "PyTorch's or CuPy's allocator, can ask that allocator again for what this call needed)";
    // (torch.cuda.empty_cache() frees every GPU's cache, a stuck GPU's too, and so waits for its work, which may never
    // end: not advised while work is set aside in any context of the process)
    if(!lent) t += setAsideHere
         ? "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there waits for "
           "it)"
         : setAsideSomewhere
         ? "; free GPU memory that other code holds: memory cached by CuPy counts as used until "
           "cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot "
           "be given back while another CUDA context's work is stuck: torch.cuda.empty_cache() would wait for it) (in MATLAB, clear "
           "gpuArrays that are no longer needed)"
         : "; free GPU memory that other code holds: memory cached by PyTorch or CuPy counts as used until torch.cuda.empty_cache() or "
           "cupy.get_default_memory_pool().free_all_blocks() gives it back (in MATLAB, clear gpuArrays that are no longer needed)";
    if(read && several) t += ", or read fewer files at a time";
    if(!read) t += ", or write on the CPU from a copy of the data in host memory";
    return t;
}

uint64_t soloPinnedKeep(bool decodedOnHost, size_t units, uint64_t staging, uint64_t partLimit, uint64_t cap){
    if(!decodedOnHost || units != 1 || staging <= partLimit || !cap) return 0;
    const uint64_t n = pinnedSizeFor((size_t)staging);
    return n <= cap ? n : 0;
}

size_t pinnedSizeFor(const size_t need){
    return std::max<size_t>(need+need/4, 1 << 20);
}

bool growPinnedLater(const Api* a, uint8_t* &p, size_t &have, const size_t need, std::vector<uint64_t> &later, const size_t keep,
                     const bool marked){
    if(need <= have) return false;
    size_t n = marked ? std::max(pinnedSizeFor(need), 2*have) : pinnedSizeFor(need);
    if(p) roomFor(later, 1);
    void* q = nullptr;
    const char* const what = "Could not allocate pinned host memory (cuMemHostAlloc)";
    CUresult r = a->cuMemHostAlloc(&q, n, 0);
    // (refused with the spare bytes: without them)
    if(r == 2 && !marked && need < n) r = a->cuMemHostAlloc(&q, n = need, 0);
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoPinnedMemory(std::string(what)+": "+errorText(a, r));
    ck(a, r, what);
    if(keep && p) std::memcpy(q, p, std::min(keep, have));
    if(p) later.push_back((uint64_t)(uintptr_t)p);
    p = static_cast<uint8_t*>(q);
    have = n;
    return true;
}

bool growWriteStaging(const Api* a, WriteSlot &sl, const uint64_t need, const uint64_t raw, const int as, std::vector<uint64_t> &later,
                      const bool marked){
    const bool grown = growPinnedLater(a, sl.host, sl.hostBytes, (size_t)need, later, 0, marked);
    if(as == 1 && sl.hostBytes >= raw) sl.rawStaging = true;
    if(as == 1) sl.seatStaging = false;
    if(as == 2) sl.seatStaging = true;
    return grown;
}

bool stageAhead(const Api* a, WriteSlot &sl, const uint64_t beside, const uint64_t raw, const uint64_t share, std::vector<uint64_t> &later,
                const bool marked){
    const uint64_t likely = std::min(raw, (raw/1024 + 1)*share);
    // (not made: no failure of the write, whose staging is then made once the sizes are known, of the bytes its strips need)
    try{ return share && !sl.hostBytes && growWriteStaging(a, sl, std::min(beside, likely + 16), raw, 0, later, marked); }
    catch(const GpuFail&){ return false; }
}

std::string timeoutText(const char* what, double timeout){
    char t[64];
    std::snprintf(t, sizeof t, "%g", timeout);
    const bool read = !std::strcmp(what, "read");
    return std::string("the GPU did not finish this ")+what+" within CPPTIFF_GPU_TIMEOUT ("+t+" s); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, and GPU reads and writes fail until that work ends; damaged data can make "
           "nvCOMP hang)";
}

std::string unconfirmedText(const char* what, const std::string &cudaError, const bool work){
    const bool read = !std::strcmp(what, "read");
    const size_t at = cudaError.find(contextEndedText);
    if(at != std::string::npos){
        std::string error = cudaError;
        error.erase(at, std::strlen(contextEndedText));
        const std::string gone = "nothing in this process can use the GPU any more, PyTorch, CuPy and MATLAB included; what they hold in GPU "
                                 "memory is lost. Start a new process.";
        if(!work)
            return std::string("this ")+what+" found a CUDA error ("+error+") of other GPU work of this program, after which "+gone+
                   " This "+what+" had queued no GPU work, so nothing of it "+(read ? "writes into out" : "reads the data");
        return std::string("this ")+what+" ended with a CUDA error ("+error+") after which "+gone+" The cause can be "+
               (read ? "a damaged file or other GPU work of this program: to find out, read the file in a new process on the CPU, or with "
                       "CPPTIFF_NVCOMP=0. (its work may still write into out)"
                     : "other GPU work of this program. (its work may still read the data)");
    }
    if(!work)
        return std::string("could not confirm that the streams of this ")+what+" are idle ("+cudaError+"); it had queued no GPU work, so "
               "nothing of it "+(read ? "writes into out" : "reads the data")+" (the "+what+"'s GPU buffers are set aside, and GPU reads "
               "and writes fail until those streams answer)";
    return std::string("could not confirm that the GPU finished this ")+what+" ("+cudaError+"); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, and GPU reads and writes fail until that work ends)";
}

std::string capturingStreamText(const char* what, const bool invalidated){
    return std::string("the stream given to this ")+what+" is being captured into a CUDA graph (cuStreamBeginCapture, torch.cuda.graph, "
           "CuPy's begin_capture)"+(invalidated ? ", a capture that an earlier error has invalidated" : "")+": a GPU "+what+
           " runs at once and cannot be captured. Nothing was queued, and the capture is as it was: give the "+what+
           " a stream that is not being captured, or call it once the capture has ended";
}

std::string legacyCaptureText(const char* what){
    return std::string("this ")+what+" was given the legacy default stream (or none), which CUDA lets nobody use while a stream that "
           "is not non-blocking is being captured into a CUDA graph in the same context (CuPy's Stream() is such a stream; "
           "PyTorch's streams are non-blocking). Nothing was queued, and the capture is as it was: give the "+what+
           " a non-blocking stream of your own, capture on a non-blocking stream, or call it once the capture has ended";
}

void checkCallerStream(const Api* a, CUstream stream, const char* what){
    if(!a->cuStreamIsCapturing) return;
    int status = 0;
    const CUresult r = a->cuStreamIsCapturing(stream, &status);
    if(r == 906 /* CUDA_ERROR_STREAM_CAPTURE_IMPLICIT */) throw GpuFail(legacyCaptureText(what));
    if(!r && status != 0 /* CU_STREAM_CAPTURE_STATUS_NONE */) throw GpuFail(capturingStreamText(what, status == 2));
}

bool streamFree(const Api* a, const CUstream stream){
    int status = 0;
    return !a->cuStreamIsCapturing || (!a->cuStreamIsCapturing(stream, &status) && !status);
}

std::string gpuCallError(std::string err, const std::string &lostWhy, bool lost, const char* what){
    bool gpu = lost;
    if(isGpuText(err)){
        gpu = true;
        err.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
    }
    // (lostWhy is a failure's text, which may have the prefix itself: kept once, in front)
    std::string why = lostWhy.empty() ? unconfirmedText(what, "unknown error") : lostWhy;
    if(isGpuText(why)) why.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
    if(lost && !saysWorkMayRun(err)){
        // (that the context has ended said once)
        const size_t at = why.find("nothing in this process can use the GPU any more") != std::string::npos ? err.find(contextEndedText) : std::string::npos;
        if(at != std::string::npos) err.erase(at, std::strlen(contextEndedText));
        err = why+": "+err;
    }
    return gpu ? gpuText(err) : err;
}

bool saysWorkMayRun(const std::string &message){
    return message.find("its work may still write into out") != std::string::npos ||
           message.find("its work may still read the data") != std::string::npos;
}

void waitForAll(const Api* a, const CUevent* ev, size_t n, double timeout, const char* what, CUevent after){
    auto t0 = std::chrono::steady_clock::now();
    bool started = after == nullptr;
    size_t done = 0;
    for(;;){
        // (the events in order: each one's work is waited for once those before it are done)
        while(done < n){
            if(!ev[done]){ done++; continue; }
            const CUresult r = a->cuEventQuery(ev[done]);
            if(r == 0){ done++; continue; }
            // (a CUDA error, not the clock: whether the work has ended is not known)
            if(r != 600 /* CUDA_ERROR_NOT_READY */) throw GpuFail(unconfirmedText(what, errorText(a, r)));
            break;
        }
        if(done == n) return;
        // (the clock starts once the caller's work before the call is done: only the call's own work is timed)
        if(!started){
            const CUresult q = a->cuEventQuery(after);
            if(q == 0){ started = true; t0 = std::chrono::steady_clock::now(); }
            else if(q != 600) throw GpuFail(unconfirmedText(what, errorText(a, q)));
        }
        else if(timeout > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout)
            throw GpuFail(timeoutText(what, timeout));
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void waitFor(const Api* a, CUevent ev, double timeout, const char* what, CUevent after){
    waitForAll(a, &ev, 1, timeout, what, after);
}

void launch(const Api* a, CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, CUstream s, void** args){
    ckKernel(a, a->cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, s, args, nullptr), "cuLaunchKernel");
}

uint64_t envNumber(const char* name, uint64_t dflt, uint64_t most){
    const char* e = std::getenv(name);
    if(!e || !*e) return dflt;
    const char* p = e;
    while(*p == ' ' || *p == '\t') p++;
    char* end = nullptr;
    const unsigned long long v = *p == '-' ? 0 : std::strtoull(p, &end, 10);
    if(*p == '-' || end == p || !end || *end){
        std::fprintf(stderr, "cpp-tiff: %s=\"%s\" is not a whole number of 0 or more: %llu is used\n", name, e, (unsigned long long)dflt);
        return dflt;
    }
    return v > most ? most : (uint64_t)v;
}

bool profileOn(){
    const char* e = std::getenv("CPPTIFF_GPU_PROFILE");
    return e && *e && std::strcmp(e, "0");
}

void* streamForHandOff(void* stream, const char* what){
    if(stream != (void*)2) return stream;
    std::string why;
    const Api* a = api(&why);
    if(!a) throw GpuFail("GPU work cannot run here: "+why);
    // (the wait with the thread's capture mode relaxed, beside a capture in another thread; refused while that per-thread
    // stream itself is captured, which the wait would invalidate)
    const CaptureRelaxed relaxed(a);
    CUcontext cur = nullptr;
    if(!a->cuCtxGetCurrent(&cur) && cur){
        // (said with where the call goes: in a child made by fork() it runs on the child's thread for parallel regions,
        // after the legacy default stream)
        try{ checkCallerStream(a, (CUstream)2, what); }
        catch(const GpuFail &e){
            std::string m = e.what();
            m.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
            throw GpuFail(m+" (it was given the per-thread default stream in a child made by fork(), where it runs on another thread, "
                          "after the legacy default stream, once that per-thread stream's work is done)");
        }
        ck(a, a->cuStreamSynchronize((CUstream)2), "cuStreamSynchronize (the per-thread default stream)");
    }
    return nullptr;
}

namespace {
// (the reason of the note, written once by the thread that prints it, before notedBy says so; never destroyed, like ctxs)
std::atomic<long> notedBy{0}, printedBy{0};
std::string &notedWhy = *new std::string;
long thisProcess(){
#if defined(_WIN32)
    return 1;
#else
    return (long)getpid();
#endif
}
}  // namespace

void noteNoNvcomp(const std::string &why, const char* what){
    // (once a process: by the process's id, so that a child made by fork() after its parent printed it prints it too)
    const long me = thisProcess();
    long was = printedBy.load();
    if(was == me || !printedBy.compare_exchange_strong(was, me)) return;
    notedWhy = why;
    notedBy.store(me, std::memory_order_release);
    // (the reason says how to get an nvCOMP that works, but when nvCOMP was turned off)
    std::fprintf(stderr, "cpp-tiff: nvCOMP is not available (%s), so %s on the CPU, which can be much slower; CPPTIFF_GPU_STRICT=1 "
                 "makes them fail instead\n", why.c_str(), what ? what : "GPU reads and writes decode and encode zstd and deflate strips");
}

void noteHostForMemory(const uint64_t need, const uint64_t freeB){
    // (once a process, as noteNoNvcomp's note)
    static std::atomic<long> saidBy{0};
    const long me = thisProcess();
    long was = saidBy.load();
    if(was == me || !saidBy.compare_exchange_strong(was, me)) return;
    std::fprintf(stderr, "cpp-tiff: a GPU write compressed its zstd strips on the CPU, since the GPU had too little memory for nvCOMP's "
                 "compressor (%llu MiB more needed, %llu MiB free); CPPTIFF_GPU_STRICT=1 makes such writes fail instead\n",
                 (unsigned long long)((need + ((1 << 20) - 1)) >> 20), (unsigned long long)(freeB >> 20));
}

void clearNvReports(const Api* a, const CUdeviceptr at, const size_t bytes, const CUstream s){
    ckKernel(a, a->cuMemsetD8Async(at, 0xFF, bytes, s), "cuMemsetD8Async");
}

void markKeys(uint64_t &a, uint64_t &b){
    static const std::array<uint64_t, 2> random = []{
        std::random_device source;
        std::array<uint64_t, 2> r{};
        for(uint64_t &v : r) v = (uint64_t)source() << 32 | (uint32_t)source();
        return r;
    }();
    static std::atomic<uint64_t> parts{0};
    const uint64_t n = parts.fetch_add(1)*0xD1B54A32D192ED03ull;
    a = random[0] ^ n;
    b = random[1] + n;
}

static const char* const nvNothingRun = "written although it returned success: its work on the GPU did not run, as where that found no GPU memory";

std::string nvReportWhy(const int status, const uint64_t bytes, const uint64_t most){
    if(status == nvNoReport) return std::string("no status ")+nvNothingRun;
    if(status) return "status "+std::to_string(status);
    if(bytes == nvNoSize) return std::string("no size ")+nvNothingRun;
    if(!bytes || bytes > most) return "status 0, but "+std::to_string(bytes)+" bytes in room for "+std::to_string(most);
    return "";
}

void noteNoReport(){
    // (once a process, as the write's note)
    static std::atomic<long> saidBy{0};
    const long me = thisProcess();
    long was = saidBy.load();
    if(was == me || !saidBy.compare_exchange_strong(was, me)) return;
    std::fprintf(stderr, "cpp-tiff: a GPU read was made again on the CPU, since nvCOMP could not decompress a strip (%s); CPPTIFF_GPU_STRICT=1 "
                 "makes such reads fail instead\n", nvReportWhy(nvNoReport, 0, 0).c_str());
}

void noteHostDecodeForMemory(const std::string &why, const char* codecs){
    // (once a process, as the write's note)
    static std::atomic<long> saidBy{0};
    const long me = thisProcess();
    long was = saidBy.load();
    if(was == me || !saidBy.compare_exchange_strong(was, me)) return;
    std::fprintf(stderr, "cpp-tiff: a GPU read decoded its %s strips on the CPU, since %s; CPPTIFF_GPU_STRICT=1 makes such reads fail instead\n",
                 codecs, why.c_str());
}

void noteReadFromPinned(const Ctx &c){
    static std::atomic<long> saidBy[64];
    const int dev = std::max(0, c.dev);
    const long me = thisProcess();
    std::atomic<long> &said = saidBy[dev % 64];
    long was = said.load();
    if(was == me || !said.compare_exchange_strong(was, me)) return;
    std::fprintf(stderr, "cpp-tiff: GPU %d has no room for a read's buffers, so such reads are done on the CPU and copied into the output: slower, "
                 "with the same values. (Said once.)\n", dev);
}

void nvShortFor(Ctx &c, const double seconds, const uint64_t need, const uint64_t freeB){
    c.nvShortNeed.store(need, std::memory_order_relaxed);
    c.nvShortFree.store(freeB, std::memory_order_relaxed);
    const int64_t until = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() +
                          (int64_t)(seconds*1e9);
    c.nvShortUntil.store(until, std::memory_order_relaxed);
}

bool nvShortNow(const Ctx &c){
    const int64_t until = c.nvShortUntil.load(std::memory_order_relaxed);
    if(!until) return false;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() < until;
}

void nvBesideFor(Ctx &c, const double seconds, const uint64_t bytes, const uint64_t need, const uint64_t start, const uint64_t freeB){
    c.nvBesideBytes.store(bytes, std::memory_order_relaxed);
    c.nvBesideNeed.store(need, std::memory_order_relaxed);
    c.nvBesideStart.store(start, std::memory_order_relaxed);
    c.nvBesideFree.store(freeB, std::memory_order_relaxed);
    const int64_t until = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() +
                          (int64_t)(seconds*1e9);
    c.nvBesideUntil.store(until, std::memory_order_relaxed);
}

bool nvBesideNow(const Ctx &c, const uint64_t bytes){
    const int64_t until = c.nvBesideUntil.load(std::memory_order_relaxed);
    if(!until || !bytes || bytes < c.nvBesideBytes.load(std::memory_order_relaxed)) return false;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() < until;
}

uint64_t nvKeptNow(const Ctx &c, const uint64_t bytes, bool &sure){
    sure = c.nvKeptSure.load(std::memory_order_relaxed);
    const int64_t until = c.nvKeptUntil.load(std::memory_order_relaxed);
    if(!until || !bytes || bytes != c.nvKeptBytes.load(std::memory_order_relaxed)) return 0;
    if(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() >= until) return 0;
    return c.nvKeptFree.load(std::memory_order_relaxed);
}

void nvKeptFor(Ctx &c, const double seconds, const uint64_t bytes, const uint64_t freeB){
    // (a read that planned by the figure found nothing itself: the second goes on from the last look)
    bool sure = false;
    const bool again = nvKeptNow(c, bytes, sure) != 0;
    if(!bytes || !freeB || (again && sure)) return;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    c.nvKeptSure.store(again, std::memory_order_relaxed);
    c.nvKeptBytes.store(bytes, std::memory_order_relaxed);
    c.nvKeptFree.store(freeB, std::memory_order_relaxed);
    c.nvKeptUntil.store(now + (int64_t)(seconds*1e9), std::memory_order_relaxed);
}

std::string giveBackWords(const std::string &kinds){
    return "; nvCOMP's "+kinds+" has not started on this GPU, and its start takes memory from the GPU itself: a caller whose "
           "allocator caches GPU memory gives that back to the device and calls once more (asked once for this GPU)";
}

bool markedAnywhere(){ return cannotTellTotal.load() > 0; }

std::string setupGiveBack(std::atomic<int64_t> &askedAt, const bool scratch){
    if(!scratch || markedAnywhere() || setAsideAnywhere()) return "";
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t was = askedAt.load();
    if(was && now - was < 1000000000) return "";
    if(!askedAt.compare_exchange_strong(was, now)) return "";
    return "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and "
           "calls once more (asked at most once a second for this GPU)";
}

std::string noContextText(const char* what, const uint64_t freeB, const bool several, const bool lending){
    static std::atomic<int64_t> askedAt{0};
    return noMemoryText(nullptr, what, 0, freeB, false, false, several, true) + setupGiveBack(askedAt, lending);
}

int shortSecondRule(const Ctx &c, const bool lending, const int k){
    if(!lending) return ShortHost;
    if(!c.nvGiveBackAsked[k].load() && !markedAnywhere() && !setAsideAnywhere()) return ShortGoThrough;
    return ShortAsk;
}

static int64_t steadyNow(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string giveBackKinds(Ctx &c, const bool lending, const bool want[3], const bool tells){
    if(!lending || !(want[0] || want[1] || want[2]) || markedAnywhere() || setAsideAnywhere()) return "";
    static const char* const names[3] = {"zstd decompressor", "deflate decompressor", "zstd compressor"};
    bool ask = false;
    std::string kinds;
    for(int k = 0; k < 3; k++){
        if(!want[k]) continue;
        if(!c.nvGiveBackAsked[k].exchange(true)) ask = true;
        kinds += std::string(kinds.empty() ? "" : " and ")+names[k];
    }
    if(ask){
        // (looked at a second from now: where a read with no scratch found the start short, those after it do not look till then,
        // see nvShortFor)
        if(!tells) nvGaveBack(c);
        c.nvGivenFrom.store(steadyNow() + 1000000000);
    }
    return ask ? kinds : "";
}

void nvGaveBack(Ctx &c, const bool lent){
    for(const int k : {Zstd, Deflate}) if(nvDecState(c, k).load() != NvStarted) c.nvGivenFor[k].store(true);
    if(lent){
        // (0 left, also of what the start and the read's buffers let go: they come out of what was free here)
        if(!c.nvGivenLook.load()) c.nvGivenHad.store(freeMemoryLast(c));
        int64_t none = 0;
        c.nvGivenLook.compare_exchange_strong(none, 1);
        return;
    }
    // (what was free without it: given back again, less what can be left of the last; not looked since, as before that)
    const uint64_t f = freeMemoryLast(c), left = c.nvGivenLeft.load();
    if(left != ~(uint64_t)0) c.nvGivenHad.store(f - std::min(f, left));
    c.nvGivenLeft.store(~(uint64_t)0);
    c.nvGivenLook.store(1);
}

void nvStartsLent(Ctx &c, const uint64_t need){
    if(freeMemoryLast(c) < need) nvGaveBack(c, true);
}

void nvGaveBackOn(const int device){
    std::lock_guard<std::mutex> g(ctxMutex);
    for(auto &x : ctxs) if(!x->stale && x->device == device){
        nvGaveBack(*x);
        x->nvGivenLook.store(2);
    }
}

bool nvOnGivenBack(const Api* a, Ctx &c, const bool* codecs, const uint64_t need){
    const int64_t now = steadyNow();
    int64_t look = c.nvGivenLook.load();
    if(!look || now < look || now < c.nvGivenFrom.load() || !c.nvGivenLook.compare_exchange_strong(look, now + 1000000000)) return look != 0;
    const uint64_t f = askFreeMemory(a, c), was = c.nvGivenLeft.load();
    if(!f) return true;
    const uint64_t left = std::min(f, was == ~(uint64_t)0 ? f - std::min(f, c.nvGivenHad.load()) : was);
    c.nvGivenLeft.store(left);
    if(f - left < need) return true;
    for(const int k : {Zstd, Deflate}) if(codecs[k]) c.nvGivenFor[k].store(false);
    // (a read of the other codec looks at once)
    const bool other = c.nvGivenFor[Zstd].load() || c.nvGivenFor[Deflate].load();
    if(!other) c.nvGivenLeft.store(0);
    c.nvGivenLook.store(other);
    return false;
}

std::string nvStartShortWhy(const uint64_t need, const uint64_t start, const uint64_t freeB){
    const auto mib = [](uint64_t b){ return std::to_string((b + ((1 << 20) - 1)) >> 20); };
    // (the start alone: where the free memory is less than the start, or the need is the start's alone)
    if(freeB < start || need == start)
        return "GPU memory is too short for nvCOMP's start on this GPU ("+std::to_string(freeB >> 20)+" MiB free of the "+mib(start)+
               " MiB its first use there needs once, which nvCOMP takes from the GPU itself, not from memory that PyTorch or CuPy "
               "caches); it is tried again once that much is free";
    return "GPU memory is too short for nvCOMP's start on this GPU beside this call's buffers ("+std::to_string(freeB >> 20)+" MiB free of "
           "the "+mib(need)+" MiB they need together, "+mib(start)+" MiB of it for nvCOMP's first use there, which nvCOMP takes from the "
           "GPU itself, not from memory that PyTorch or CuPy caches); it is tried again once that much is free";
}

bool nvcompNoted(std::string* why){
    if(notedBy.load(std::memory_order_acquire) != thisProcess()) return false;
    if(why) *why = notedWhy;
    return true;
}

bool nvcompRunsOn(const Api* a, int cc, std::string &why){
    if(a->nvcompCudaVersion < 13000) return true;
    const int built = (int)(a->nvcompCudaVersion/1000);
    const char* const hint = ": install the CUDA 12 build (pip install \"cpp-tiff[gpu]\", or set CPPTIFF_NVCOMP_LIBRARY to a CUDA 12 build)";
    if(a->driverVersion > 0 && a->driverVersion/1000 < built){
        why = "nvCOMP "+a->nvcompVersion+" (a CUDA "+std::to_string(built)+" build) needs an NVIDIA driver for CUDA "+std::to_string(built)+
              " or newer, and this one is for CUDA "+std::to_string(a->driverVersion/1000)+"."+std::to_string(a->driverVersion % 1000/10)+hint;
        return false;
    }
    if(cc <= 0 || cc >= 75) return true;
    why = "nvCOMP "+a->nvcompVersion+" (a CUDA "+std::to_string(built)+" build) does not run on this GPU (compute capability "+
          std::to_string(cc/10)+"."+std::to_string(cc % 10)+"; it needs 7.5 or newer)"+hint;
    return false;
}

int computeCapability(const Api* a, CUdevice dev){
    int major = 0, minor = 0;
    if(a->cuDeviceGetAttribute(&major, 75 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */, dev) ||
       a->cuDeviceGetAttribute(&minor, 76 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */, dev)) return 0;
    return major*10 + minor;
}

std::string oldGpuText(int cc){
    return "the NVIDIA GPU (compute capability "+std::to_string(cc/10)+"."+std::to_string(cc % 10)+") is older than cpp-tiff's GPU "
           "code needs (compute capability 7.0, Volta, or newer)";
}

static thread_local const std::string* callHooks = nullptr;


HookScope::HookScope() : prev(callHooks){
    const char* e = std::getenv("CPPTIFF_GPU_TEST_FAIL");
    if(e) hooks = e;
    callHooks = &hooks;
}

HookScope::~HookScope(){ callHooks = prev; }

bool testHook(const char* where, uint64_t n){
    const char* e = callHooks ? callHooks->c_str() : std::getenv("CPPTIFF_GPU_TEST_FAIL");
    if(!e || !*e) return false;
    const size_t k = std::strlen(where);
    // (several hooks at once, separated by commas)
    for(const char* q = e; q; q = std::strchr(q, ',') ? std::strchr(q, ',') + 1 : nullptr)
        if(!std::strncmp(q, where, k) && q[k] == ':' && std::strtoull(q + k + 1, nullptr, 10) == n) return true;
    return false;
}

uint64_t testHookNumber(const char* where, const uint64_t dflt){
    const char* e = callHooks ? callHooks->c_str() : std::getenv("CPPTIFF_GPU_TEST_FAIL");
    const size_t k = std::strlen(where);
    for(const char* q = e && *e ? e : nullptr; q; q = std::strchr(q, ',') ? std::strchr(q, ',') + 1 : nullptr)
        if(!std::strncmp(q, where, k) && q[k] == ':') return std::strtoull(q + k + 1, nullptr, 10);
    return dflt;
}

int borrowSwitch(){
    for(const int n : {BorrowNever, BorrowAlways, BorrowOldQuestion}) if(testHook("borrow", n)) return n;
    return BorrowForecast;
}

bool &insideQuestion(){
    static thread_local bool inside = false;
    return inside;
}

uint64_t threadNumber(){
#if defined(_WIN32)
    return GetCurrentThreadId();
#elif defined(__APPLE__)
    uint64_t n = 0;
    pthread_threadid_np(nullptr, &n);
    return n;
#elif defined(__linux__)
    // (gettid() came with glibc 2.30; the wheels are built for 2.28)
    return (uint64_t)syscall(SYS_gettid);
#else
    return 0;
#endif
}

void testFailure(const char* where, uint64_t n){
    // (several hooks at once, separated by commas, as testHook reads them)
    if(!testHook(where, n)) return;
    const char* e = callHooks ? callHooks->c_str() : std::getenv("CPPTIFF_GPU_TEST_FAIL");
    throw Fail(std::string("a failure for tests (CPPTIFF_GPU_TEST_FAIL=")+(e ? e : "")+")");
}

CUcontext memoryContext(const Api* a, const void* p){
    CUcontext c = nullptr;
    ck(a, a->cuPointerGetAttribute(&c, 1 /* CU_POINTER_ATTRIBUTE_CONTEXT */, (CUdeviceptr)(uintptr_t)p), "cuPointerGetAttribute");
    if(c) return c;
    int ordinal = -1;
    ck(a, a->cuPointerGetAttribute(&ordinal, 9 /* CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL */, (CUdeviceptr)(uintptr_t)p),
       "cuPointerGetAttribute (device)");
    // (each device's primary context retained once: the runtime keeps it anyway)
    std::lock_guard<std::mutex> g(primaryMutex);
    auto it = primary.find(ordinal);
    if(it != primary.end()) return it->second;
    CUdevice dev = 0;
    ck(a, a->cuDeviceGet(&dev, ordinal), "cuDeviceGet");
    ck(a, a->cuDevicePrimaryCtxRetain(&c, dev), "cuDevicePrimaryCtxRetain");
    primary[ordinal] = c;
    return c;
}

bool lentMemoryOk(const Api* a, const void* base, const uint64_t bytes, CUcontext ctx, std::string &why){
    for(const uint64_t off : {uint64_t(0), bytes - 1}){
        const void* p = static_cast<const char*>(base) + off;
        unsigned int mt = 0;
        if(a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p) || mt != 2 /* DEVICE */){
            why = "is not GPU device memory";
            return false;
        }
        CUcontext c = nullptr;
        try{ c = memoryContext(a, p); }
        catch(const std::exception &e){ why = std::string("is not GPU memory of a CUDA context (")+e.what()+")"; return false; }
        if(c != ctx){
            why = "is not on the GPU of the call's memory (another CUDA context)";
            return false;
        }
    }
    return true;
}

std::string lentProfile(const GpuTiffScratch* scratch, const Lent &lent, const uint64_t needed, const uint64_t own, const uint64_t slots){
    if(!scratch) return "";
    char t[240];
    std::snprintf(t, sizeof t, " | lent %.0f MiB%s: used %.0f, needed %.0f, made its own %.0f MiB; its slots hold %.0f MiB",
                  (double)lent.room()/1048576.0, scratch->keep ? " (keep)" : "", (double)lent.used/1048576.0, (double)needed/1048576.0,
                  (double)own/1048576.0, (double)slots/1048576.0);
    return t;
}

void requireGpuMemory(const Api* a, const void* p, const std::string &what){
    unsigned int mt = 0;
    const CUresult r = p ? a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p) : 0;
    // (CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_DEINITIALIZED: as in a child made by fork() after the parent used CUDA)
    if(r == 3 || r == 4) throw GpuFail(cudaUnusable(a, r));
    if(!p || r || (mt != 2 /* DEVICE */ && mt != 4 /* UNIFIED */)) throw Fail(what+" is not GPU memory");
}

}  // namespace ctcuda
