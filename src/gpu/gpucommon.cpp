#include "gpucommon.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <cstdio>
#include <thread>
#include "kernels_ptx.h"
#include <atomic>
#include <new>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

namespace ctcuda {
namespace {
std::mutex ctxMutex;
std::vector<std::unique_ptr<Ctx>> ctxs;
// (the contexts' slots: taken and given back under it)
std::mutex slotMutex;
// (each device's primary context, retained once)
std::mutex primaryMutex;
std::map<int, CUcontext> primary;
// In a child made by fork(), these locks unlocked anew, as another thread of the parent may have held them (not held
// across fork() as the library's other tables' are, see forksafety.h: the driver forks from inside its own calls, such
// as cuInit, which nvidia-modprobe runs from where the device files are missing, while a lock here is held around the
// call, and the fork handler would wait for it forever). Their tables are left as they were: in a child of a parent
// that loaded the driver, CUDA cannot be used and api() refuses every GPU call before they are reached; in a child of
// one that did not, they were never taken.
#if !defined(_WIN32)
struct UnlockInChild {
    UnlockInChild(){
        pthread_atfork(nullptr, nullptr, [](){
            new (&ctxMutex) std::mutex();
            new (&slotMutex) std::mutex();
            new (&primaryMutex) std::mutex();
        });
    }
} unlockInChild;
#endif
}  // namespace

void ck(const Api* a, CUresult r, const char* what){
    if(r) throw Fail(std::string(what)+": "+errorText(a, r));
}

// Whether the context's kernels and buffers are still its own: not after it was reset or destroyed (its handle can
// come back for a new one), when its sentinel allocation is gone or belongs to another allocation
static bool stillValid(const Api* a, const Ctx &x){
    if(!x.sentinel) return true;
    unsigned long long id = 0;
    return !a->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel) && id == x.sentinelId;
}

Ctx& context(const Api* a, CUcontext c){
    std::lock_guard<std::mutex> g(ctxMutex);
    for(auto &x : ctxs){
        if(x->ctx != c || x->stale) continue;
        if(stillValid(a, *x)) return *x;
        // (reset: its kernels and buffers went with it; kept, not freed, in case a call still holds it)
        x->stale = true;
    }
    std::unique_ptr<Ctx> x(new Ctx());
    x->ctx = c;
    if(!a->cuMemAlloc(&x->sentinel, 256) &&
       a->cuPointerGetAttribute(&x->sentinelId, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x->sentinel)){
        a->cuMemFree(x->sentinel);
        x->sentinel = 0;
    }
    std::string ptx;
    for(const char* p : cpptiffKernelsPtx) ptx += p;
    char log[4096] = {0};
    int opts[2] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
    void* vals[2] = {log, (void*)(uintptr_t)sizeof(log)};
    const CUresult r = a->cuModuleLoadDataEx(&x->mod, ptx.c_str(), 2, opts, vals);
    if(r) throw Fail("The GPU kernels could not be loaded ("+errorText(a, r)+(log[0] ? ": "+std::string(log) : "")+
                     "): the NVIDIA driver may be too old");
    const char* names[4] = {"8", "16", "32", "64"};
    for(int i = 0; i < 4; i++){
        ck(a, a->cuModuleGetFunction(&x->placeC[i], x->mod, (std::string("ct_place_c")+names[i]).c_str()), "cuModuleGetFunction");
        ck(a, a->cuModuleGetFunction(&x->placeF[i], x->mod, (std::string("ct_place_f")+names[i]).c_str()), "cuModuleGetFunction");
    }
    ck(a, a->cuModuleGetFunction(&x->unpredict, x->mod, "ct_unpredict"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->check, x->mod, "ct_check"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->adler, x->mod, "ct_adler"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->lzw, x->mod, "ct_lzw"), "cuModuleGetFunction");
    for(int i = 0; i < 4; i++)
        ck(a, a->cuModuleGetFunction(&x->gatherF[i], x->mod, (std::string("ct_gather_f")+names[i]).c_str()), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->scan, x->mod, "ct_scan"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->pack, x->mod, "ct_pack"), "cuModuleGetFunction");
    CUdevice dev = 0;
    ck(a, a->cuCtxGetDevice(&dev), "cuCtxGetDevice");
    a->cuDeviceGetAttribute(&x->sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dev);
    for(int k = 0; k < NCodecs; k++) x->align[k] = {1, 1, 1};
    ctxs.push_back(std::move(x));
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

Slot& takeSlot(Ctx &c){
    std::lock_guard<std::mutex> g(slotMutex);
    for(auto &s : c.slots) if(!s->busy && !s->lost){ s->busy = true; return *s; }
    c.slots.emplace_back(new Slot());
    c.slots.back()->busy = true;
    return *c.slots.back();
}

void giveSlot(Ctx &c, Slot &s){
    (void)c;
    std::lock_guard<std::mutex> g(slotMutex);
    s.busy = false;
}

WriteSlot& takeWriteSlot(Ctx &c){
    std::lock_guard<std::mutex> g(slotMutex);
    for(auto &s : c.writeSlots) if(!s->busy && !s->lost){ s->busy = true; return *s; }
    c.writeSlots.emplace_back(new WriteSlot());
    c.writeSlots.back()->busy = true;
    return *c.writeSlots.back();
}

void giveWriteSlot(Ctx &c, WriteSlot &s){
    (void)c;
    std::lock_guard<std::mutex> g(slotMutex);
    s.busy = false;
}

namespace {
// (under slotMutex) Whether a set-aside slot's work may still run: its stream, and for a write slot set aside for the
// other slot's work that stream, not idle; a slot whose work has ended goes back to use
template <typename S>
bool stillLost(const Api* a, S &s, CUstream also){
    if(!s.lost) return false;
    for(CUstream st : {s.stream, also}){
        if(!st) continue;
        const CUresult r = a->cuStreamQuery(st);
        // (an error: the context is unusable, and every call fails anyway; the slot stays set aside, waiting for nothing)
        if(r == 600 /* CUDA_ERROR_NOT_READY */) return true;
        if(r) return false;
    }
    s.lost = false;
    return false;
}
bool pendingIn(const Api* a, Ctx &c){
    bool pending = false;
    for(auto &s : c.slots) if(!s->busy && s->lost && stillLost(a, *s, nullptr)) pending = true;
    for(auto &s : c.writeSlots) if(!s->busy && s->lost){
        if(stillLost(a, *s, s->lostAlsoOn)) pending = true;
        else if(!s->lost) s->lostAlsoOn = nullptr;
    }
    // (an error left a slot set aside: never reused, but not waited for)
    return pending;
}
}  // namespace

const char* const lostWorkText = "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes "
                                 "cannot run until it ends (see CPPTIFF_GPU_TIMEOUT)";

bool lostWorkPending(const Api* a, Ctx &c){
    std::lock_guard<std::mutex> g(slotMutex);
    return pendingIn(a, c);
}

void releaseBuffers(const Api* a){
    std::lock_guard<std::mutex> g(ctxMutex);
    // (nothing freed while set-aside work may still run anywhere: a free can wait for the GPU's work)
    {
        std::lock_guard<std::mutex> gs(slotMutex);
        for(auto &x : ctxs){
            if(x->stale || !stillValid(a, *x)) continue;
            CtxScope scope(a, x->ctx);
            if(pendingIn(a, *x)) return;
        }
    }
    for(auto &x : ctxs){
        if(x->stale || !stillValid(a, *x)) continue;
        CtxScope scope(a, x->ctx);
        std::lock_guard<std::mutex> gs(slotMutex);
        // (a slot no call holds has finished its GPU work: slots are given back once it has, or marked lost)
        for(auto &s : x->slots){
            if(s->busy || s->lost) continue;
            for(CUdeviceptr* p : {&s->comp, &s->dec, &s->temp, &s->work}) if(*p){ a->cuMemFree(*p); *p = 0; }
            if(s->host){ a->cuMemFreeHost(s->host); s->host = nullptr; }
            s->compBytes = s->decBytes = s->tempBytes = s->workBytes = s->hostBytes = 0;
        }
        for(auto &s : x->writeSlots){
            if(s->busy || s->lost) continue;
            for(CUdeviceptr* p : {&s->in, &s->out, &s->temp, &s->work, &s->packed}) if(*p){ a->cuMemFree(*p); *p = 0; }
            for(uint8_t** p : {&s->host, &s->tab, &s->res}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
            std::free(s->enc);
            s->enc = nullptr;
            s->inBytes = s->outBytes = s->tempBytes = s->workBytes = s->packedBytes = 0;
            s->hostBytes = s->tabBytes = s->resBytes = s->encBytes = 0;
        }
    }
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

std::string unconfirmedText(const char* what, const std::string &cudaError){
    const bool read = !std::strcmp(what, "read");
    return std::string("could not confirm that the GPU finished this ")+what+" ("+cudaError+"); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, and GPU reads and writes fail until that work ends)";
}

bool saysWorkMayRun(const std::string &message){
    return message.find("its work may still write into out") != std::string::npos ||
           message.find("its work may still read the data") != std::string::npos;
}

void waitFor(const Api* a, CUevent ev, double timeout, const char* what, CUevent after){
    auto t0 = std::chrono::steady_clock::now();
    bool started = after == nullptr;
    for(;;){
        const CUresult r = a->cuEventQuery(ev);
        if(r == 0) return;
        // (a CUDA error, not the clock: whether the work has ended is not known)
        if(r != 600 /* CUDA_ERROR_NOT_READY */) throw Fail(unconfirmedText(what, errorText(a, r)));
        // (the clock starts once the caller's work before the call is done: only the call's own work is timed)
        if(!started){
            const CUresult q = a->cuEventQuery(after);
            if(q == 0){ started = true; t0 = std::chrono::steady_clock::now(); }
            else if(q != 600) throw Fail(unconfirmedText(what, errorText(a, q)));
        }
        else if(timeout > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout)
            throw Fail(timeoutText(what, timeout));
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void launch(const Api* a, CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, CUstream s, void** args){
    ck(a, a->cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, s, args, nullptr), "cuLaunchKernel");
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

double gpuTimeout(double dflt){
    const char* e = std::getenv("CPPTIFF_GPU_TIMEOUT");
    if(!e || !*e) return dflt;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    if(end == e || *end || !(v >= 0) || v > 1e9){
        std::fprintf(stderr, "cpp-tiff: CPPTIFF_GPU_TIMEOUT=\"%s\" is not a number of seconds of 0 (no limit) or more: %.0f s is used\n", e, dflt);
        return dflt;
    }
    return v;
}

void* streamForHandOff(void* stream){
    if(stream != (void*)2) return stream;
    std::string why;
    const Api* a = api(&why);
    if(!a) throw Fail("GPU work cannot run here: "+why);
    CUcontext cur = nullptr;
    if(!a->cuCtxGetCurrent(&cur) && cur) ck(a, a->cuStreamSynchronize((CUstream)2), "cuStreamSynchronize (the per-thread default stream)");
    return nullptr;
}

void noteNoNvcomp(const std::string &why){
    // (once a process: by the process's id, so that a child made by fork() after its parent printed it prints it too)
#if defined(_WIN32)
    const long me = 1;
#else
    const long me = (long)getpid();
#endif
    static std::atomic<long> printedBy{0};
    long was = printedBy.load();
    if(was == me || !printedBy.compare_exchange_strong(was, me)) return;
    std::fprintf(stderr, "cpp-tiff: nvCOMP is not available (%s), so GPU reads and writes decode and encode zstd and deflate "
                 "strips on the CPU, which can be much slower; install it with pip install \"cpp-tiff[gpu]\"\n", why.c_str());
}

bool testHook(const char* where, uint64_t n){
    const char* e = std::getenv("CPPTIFF_GPU_TEST_FAIL");
    if(!e || !*e) return false;
    const size_t k = std::strlen(where);
    return !std::strncmp(e, where, k) && e[k] == ':' && std::strtoull(e + k + 1, nullptr, 10) == n;
}

void testFailure(const char* where, uint64_t n){
    const char* e = std::getenv("CPPTIFF_GPU_TEST_FAIL");
    if(!e || !*e) return;
    const size_t k = std::strlen(where);
    if(std::strncmp(e, where, k) || e[k] != ':') return;
    if(std::strtoull(e + k + 1, nullptr, 10) == n) throw Fail(std::string("a failure for tests (CPPTIFF_GPU_TEST_FAIL=")+e+")");
}

void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need){
    if(need <= have) return;
    if(p) a->cuMemFree(p);
    p = 0;
    have = 0;
    const size_t n = std::max<size_t>(need+need/4, 1 << 20);
    ck(a, a->cuMemAlloc(&p, n), "Could not allocate GPU memory (cuMemAlloc)");
    have = n;
}

void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need){
    if(need <= have) return;
    if(p) a->cuMemFreeHost(p);
    p = nullptr;
    have = 0;
    const size_t n = std::max<size_t>(need+need/4, 1 << 20);
    void* q = nullptr;
    ck(a, a->cuMemHostAlloc(&q, n, 0), "Could not allocate pinned host memory (cuMemHostAlloc)");
    p = static_cast<uint8_t*>(q);
    have = n;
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

void requireGpuMemory(const Api* a, const void* p, const std::string &what){
    unsigned int mt = 0;
    const CUresult r = p ? a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p) : 0;
    // (CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_DEINITIALIZED: as in a child made by fork() after the parent used CUDA)
    if(r == 3 || r == 4) throw Fail(cudaUnusable(a, r));
    if(!p || r || (mt != 2 /* DEVICE */ && mt != 4 /* UNIFIED */)) throw Fail(what+" is not GPU memory");
}

}  // namespace ctcuda
