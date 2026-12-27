// The bookkeeping of GPU reads' and writes' slots set aside after a timeout (src/gpu/gpucommon.cpp, built into this
// test, with a stand-in driver table): needs no GPU. A set-aside slot whose stream cannot be queried (a sticky CUDA
// error of its context: here a cuStreamQuery that fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no longer counted as set
// aside, so that it holds up no free elsewhere, and is never used again; one whose stream is captured into a graph in
// another thread (errors 900-907) still counts as running; a slot set aside in a context found reset is dead and not
// counted; a write slot set aside for the other slot's work counts until both streams are idle, and an idle slot goes
// back to use, its buffers kept. Work set aside holds up its own context only (L1 to L6): in another context the frees
// at a call's end, the room a call makes, the free-memory figure and the reason an error gives are as with nothing set
// aside, the check a call makes first fails that context's calls and no other's (a context set up meanwhile too), and
// releaseBuffers frees the other contexts and leaves that one. Also CPPTIFF_GPU_KEEP_MB's numbers, a context's setup and its failures (a failure kept
// for 3 s says it is an earlier attempt's, one for want of GPU memory is not kept and its error is the setup's sized one; a sentinel the driver cannot tell the ID of is kept where the setup works and
// freed after the contexts' lock where it fails), which idle slots' pinned buffers a read decoded on the host lets go
// as it ends alone (CPPTIFF_GPU_KEEP_MB=64), and the buffer it keeps for a strip or tile that alone stages more than its
// parts may (soloPinnedKeep). And beside CUDA graph captures: checkCallerStream's answers to a stream being captured or
// the legacy default stream beside a capture, CaptureRelaxed's exchange of the thread's mode, and the text of a wait
// that failed before the call had queued work of its own. And the turn to make a read's buffers (MakeTurn): who gets it, that a
// read that waits takes the buffers of one that has ended, of what size, that no wait is without an end, and that neither a
// child made by fork() nor the process itself waits in exit() for a read that waits.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <cstdlib>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "gpu/gpucommon.h"
#define ZSTDCHECK_NAMESPACE cpptiff_zstdcheck
#include "gpu/zstdcheck.h"
#if defined(__linux__)
#include <pthread.h>
#endif
#if !defined(_WIN32)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace ctcuda;
// (the stream these tests give the look for the kernels' memory, see kernelsHere: a read or a write gives a slot's of its own)
static const CUstream onStream = (CUstream)(uintptr_t)0x5100, onOther = (CUstream)(uintptr_t)0x5200;
static bool reserveDevice(const Api* a, Ctx &c, const Want* w, size_t n, bool tight, bool &exact, FreeCount &fc, std::vector<uint64_t> &dev,
                          std::vector<uint64_t> &host, bool &freedIdle, uint64_t extra = 0, uint64_t spare = 0){
    return reserveDevice(a, c, onStream, w, n, tight, exact, fc, dev, host, freedIdle, extra, spare);
}
static bool kernelsBack(const Api* a, Ctx &c){ return kernelsBack(a, c, onStream); }
static int startRoom(const Api* a, Ctx &c, bool zstd, uint64_t &freeB){ return startRoom(a, c, onStream, zstd, freeB); }

static int failures = 0, total = 0;
static void check(bool ok, const std::string &w){
    const char* what = w.c_str();
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if(!ok) failures++;
}

// (each stand-in stream's answer to cuStreamQuery, by its handle: 0x1000 + the answer)
// (each context's count of set-aside slots, which the check every call makes first reads, equals its slots set aside)
template <typename C>
static bool counted(C &c){
    int n = 0;
    for(auto &s : c.slots) n += s->lost;
    for(auto &s : c.writeSlots) n += s->lost;
    return c.lostCount.load() == n;
}

// (this thread's allocations through operator new: failIn >= 0 lets that many through and fails the next with
// std::bad_alloc, then lets all through again; -1, the default: none fails)
static thread_local int failIn = -1;
// (never inlined: GCC, seeing free() in place of a delete but the call of new, warns that they do not match)
#if defined(__GNUC__)
#define OUT_OF_LINE __attribute__((noinline))
#else
#define OUT_OF_LINE
#endif
OUT_OF_LINE void* operator new(std::size_t n){
    if(failIn == 0){
        failIn = -1;
        throw std::bad_alloc();
    }
    if(failIn > 0) failIn--;
    if(void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
OUT_OF_LINE void operator delete(void* p) noexcept { std::free(p); }
OUT_OF_LINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static CUresult query(CUstream s){ return (CUresult)((uintptr_t)s - 0x1000); }
static CUstream streamAnswering(CUresult r){ return (CUstream)(uintptr_t)(0x1000 + r); }
// An environment variable set, or unset with value nullptr (Windows has no setenv)
static void setEnv(const char* name, const char* value){
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if(value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

#if !defined(_WIN32)
// (T9, T10: a context as a GPU call sets one up, in the contexts' list, with a driver that only that needs)
static Ctx* listed(){
    static Api d{};
    d.cuCtxGetDevice = [](CUdevice* v) -> CUresult { *v = 0; return 0; };
    d.cuDeviceGetAttribute = [](int* v, int, CUdevice) -> CUresult { *v = 8; return 0; };
    d.cuMemAlloc = [](CUdeviceptr* p, size_t) -> CUresult { *p = 0x7000; return 0; };
    d.cuPointerGetAttribute = [](void* v, int, CUdeviceptr) -> CUresult { *(unsigned long long*)v = 5; return 0; };
    d.cuModuleLoadDataEx = [](CUmodule* m, const void*, unsigned int, int*, void**) -> CUresult { *m = (CUmodule)(uintptr_t)0x7100; return 0; };
    d.cuModuleGetFunction = [](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7200; return 0; };
    try{ return &context(&d, (CUcontext)(uintptr_t)0x9900); }
    catch(const std::exception &e){ std::printf("(no context: %s)\n", e.what()); return nullptr; }
}
// (T10's process: eight threads that take and give back slots and the turn in a listed context, as reads do, for as long as the
// process runs, which ends through exit(7) ms after the first turn, or exit(8) where 4 s bring none. Its two times on stdout, by the clock that all processes share:
// when it began and when it called exit(). A program file on network storage can take seconds to load, which is no wait of exit()'s)
static double nowSeconds(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int exitBesideReads(const int ms){
    double at[2] = {nowSeconds(), 0};
    Ctx* const c = listed();
    if(!c) return 8;
    static std::atomic<int> turns{0};
    for(int i = 0; i < 8; i++) std::thread([c]{
        static const size_t need[4] = {4000, 8000, 100, 0};
        for(;;){
            Slot &mine = takeSlot(*c);
            {
                MakeTurn t;
                t.take(*c, mine, 4000, need, 5000, 15000);
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
            turns++;
            giveSlot(*c, mine);
        }
    }).detach();
    // (a busy machine may start the threads only after the shortest ms, 3: one of 40 children did so on a Mac)
    for(int i = 0; i < 2000 && !turns; i++) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    const int code = turns ? 7 : 8;
    at[1] = nowSeconds();
    if(write(1, at, sizeof at) != (ssize_t)sizeof at) return 9;
    std::exit(code);
}
// (how a child ended, -1 where it had not after limit seconds and was killed; s: the seconds it took)
static int endOf(const pid_t pid, const double limit, double &s){
    const auto t0 = std::chrono::steady_clock::now();
    for(int st = 0;; std::this_thread::sleep_for(std::chrono::milliseconds(2))){
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const pid_t w = waitpid(pid, &st, WNOHANG);
        if(w == pid) return st;
        if(w < 0 || s > limit){
            kill(pid, SIGKILL);
            waitpid(pid, &st, 0);
            return -1;
        }
    }
}
#endif

#if defined(__linux__) && defined(__GLIBC__)
// Runs f(arg) on a thread that is ended from outside (pthread_cancel, taking effect where it waits) once there() says it waits: whether it was, and is gone within 5 s
static bool endedInside(void* (*f)(void*), void* arg, const std::function<bool()> &there){
    pthread_t t;
    if(pthread_create(&t, nullptr, f, arg)) return false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(!there() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    pthread_cancel(t);
    timespec end;
    clock_gettime(CLOCK_REALTIME, &end);
    end.tv_sec += 5;
    void* how = nullptr;
    return !pthread_timedjoin_np(t, &how, &end) && how == PTHREAD_CANCELED;
}
#endif

int main(int argc, char** argv){
#if !defined(_WIN32)
    if(argc > 2 && std::string(argv[1]) == "exit-beside-reads") return exitBesideReads(std::atoi(argv[2]));
#endif
    // (the cap the frees at a call's end trim pinned buffers by, read once, before any thread: half of it 32 MiB)
#ifdef _WIN32
    _putenv_s("CPPTIFF_GPU_KEEP_MB", "64");   // (Windows has no setenv)
#else
    setenv("CPPTIFF_GPU_KEEP_MB", "64", 1);
#endif
    // Q0 gpuTiffSetAsideOn with nothing set aside or marked anywhere: 0 from the process-wide counts alone, no lock taken
    // and no driver call made (no driver table is loaded in this test; the slow path's count stays 0)
    check(setAsideOn(nullptr, 0) == 0 && setAsideOn(nullptr, 3) == 0 && setAsideOnSlowQueries() == 0,
          "Q0 nothing set aside: 0 from the counts alone (" + std::to_string(setAsideOnSlowQueries()) + " queries past them)");
    {
        // (zstdcheck.h: trees that zstd wrote, each whole, then cut short at every length and with an empty last byte. The bytes in memory of
        // their own size, so that a sanitizer sees a read past them)
        const std::vector<std::vector<uint8_t>> trees = {
            {0xE0, 0xE9, 0x00, 0x20, 0x00, 0x28, 0xA8, 0x33, 0x05}, {0xE0, 0x69, 0x0C, 0xD0, 0xA1, 0x43, 0x17, 0x0C, 0x1D, 0x3A, 0x34, 0x4E, 0x01},
            {0xD0, 0x67, 0x0D, 0x94, 0x5C, 0x97, 0xEB, 0x72, 0xB9, 0x2E, 0xD7, 0xE5, 0x72, 0x9D, 0x80, 0x0E, 0xA7}, {0x50, 0xEB, 0x01, 0x64, 0x40, 0x74, 0xAA, 0x24},
            {0xE0, 0x0F, 0x80, 0x18, 0x29}, {0x10, 0x50, 0xDD, 0x18, 0xEB, 0x45, 0x10, 0x72, 0xD5, 0x78, 0xE2, 0x86, 0xDA, 0x73, 0x0A},
            {0x80, 0x90, 0xB6, 0x35, 0x94, 0x26, 0xD1, 0x37, 0x53, 0xFD, 0x27, 0xA1, 0x54, 0xFF, 0x49, 0x28, 0xD5, 0x7F, 0x12, 0x4A, 0xF5, 0x9F, 0x84, 0xD2,
             0x13, 0x15, 0x71, 0x13, 0xFA, 0x37, 0xCF, 0x37, 0xFF, 0xE8, 0xB4, 0x02, 0x4C, 0xF1, 0x5E, 0x45, 0xF3, 0x8D, 0x37, 0x3A, 0xAD, 0x00, 0x53, 0xBC,
             0x57, 0xD1, 0x7C, 0xE3, 0x8D, 0x67, 0x01, 0xDA, 0xC8, 0x8E, 0x26, 0x70, 0x82, 0x37, 0x1A, 0x01, 0xD0, 0x46, 0x76, 0x34, 0xC1, 0x6C, 0xC6, 0x70}};
        bool whole = true, noEnd = true;
        int cut = 0, changed = 0;
        for(const auto &t : trees){
            const auto takes = [&](const size_t n){ std::unique_ptr<uint8_t[]> x(new uint8_t[n]); std::copy(t.begin(), t.begin() + n, x.get()); return cpptiff_zstdcheck::fseWeightsOk(x.get(), n); };
            whole = whole && takes(t.size());
            for(size_t n = 1; n < t.size(); n++) cut += takes(n);
            std::vector<uint8_t> z = t;
            z.back() = 0;
            noEnd = noEnd && !cpptiff_zstdcheck::fseWeightsOk(z.data(), z.size());
        }
        // (and the longest with each byte changed to every other value: as many taken as by a walk written after the RFC, one weight at a time)
        for(size_t i = 0; i < trees.back().size(); i++) for(int b = 1; b < 256; b++){
            std::vector<uint8_t> z = trees.back();
            z[i] = (uint8_t)(z[i] ^ b);
            changed += cpptiff_zstdcheck::fseWeightsOk(z.data(), z.size());
        }
        check(whole && noEnd && !cpptiff_zstdcheck::fseWeightsOk(nullptr, 0) && cut == 10 && changed == 961,
              "zstd's Huffman trees taken, those without an end mark not (" + std::to_string(cut) + " cut short taken, " + std::to_string(changed) + " with a byte changed)");
    }
    {
        // (what the errors that end the context say, and that no other error says it)
        const std::string gone = "nothing in this process can use the GPU any more", first = "after which "+gone+", PyTorch, CuPy and MATLAB included";
        const auto count = [](const std::string &t, const std::string &w){ int n = 0; for(size_t at = 0; (at = t.find(w, at)) != std::string::npos; at += w.size()) n++; return n; };
        bool all = true, others = true, once = true, unqueued = true;
        for(int e = 1; e < 1000; e++){
            const bool ends = e == 226 || e == 700 || e == 702 || e == 710 || (e >= 714 && e <= 719) || e == 721 || e == 810 || e == 911;
            const std::string t = errorText(nullptr, (CUresult)e), r = unconfirmedText("read", t), w = unconfirmedText("write", "cuStreamSynchronize: "+t), n = unconfirmedText("read", t, false);
            if(ends){
                all = all && count(t, gone) == 1 && r.rfind("this read ended with a CUDA error (CUDA error "+std::to_string(e)+") "+first, 0) == 0 && count(r, gone) == 1 &&
                      r.find("The cause can be a damaged file or other GPU work of this program") != std::string::npos && r.find(" (its work may still write into out)") != std::string::npos &&
                      count(w, gone) == 1 && w.find("The cause can be other GPU work of this program. (its work may still read the data)") != std::string::npos && saysWorkMayRun(r) && saysWorkMayRun(w);
                const std::string both = gpuCallError("GPU: cuLaunchKernel: "+t, r, true, "read");
                once = once && count(both, gone) == 1 && isGpuText(both) && saysWorkMayRun(both) && count(gpuCallError("GPU: cuEventCreate: "+t, "", false, "read"), gone) == 1;
                unqueued = unqueued && count(n, gone) == 1 && !saysWorkMayRun(n) && n.find("had queued no GPU work, so nothing of it writes into out") != std::string::npos;
            }
            else others = others && !count(t+r+w+n, gone) && r.rfind("could not confirm that the GPU finished this read (CUDA error ", 0) == 0;
        }
        check(all, "the errors that end the context: the read's and the write's texts");
        check(others, "no other error says that the context has ended");
        check(once, "said once in one text");
        check(unqueued, "a call that had queued nothing: its work cannot run");
    }
    Api fake{};
    fake.cuStreamQuery = query;
    {
        Ctx c;
        c.slots.emplace_back(new Slot());
        Slot &sl = *c.slots.back();
        sl.stream = streamAnswering(700);   // (CUDA_ERROR_ILLEGAL_ADDRESS)
        sl.busy = true;
        setAside(&fake, c, sl);
        check(c.lostCount.load() == 1 && setAsideIn(c) && sl.lost && !sl.busy, "a slot set aside is counted in its context and given back");
        const bool pending = lostWorkPendingLocked(&fake, c);
        check(!pending && sl.dead && !sl.lost && c.lostCount.load() == 0 && !setAsideIn(c), "a set-aside slot whose stream query fails is dead and not counted");
        check(&takeSlot(c) != &sl, "a dead slot is not taken again");
        check(counted(c), "the context's count of set-aside slots is right (dead)");
    }
    {
        Ctx c;
        c.slots.emplace_back(new Slot());
        Slot &sl = *c.slots.back();
        sl.stream = streamAnswering(901);   // (CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)
        sl.busy = true;
        setAside(&fake, c, sl);
        check(lostWorkPendingLocked(&fake, c) && sl.lost && !sl.dead && counted(c) && c.lostCount.load() == 1,
              "a slot whose stream is being captured still counts, in its context too");
        check(&takeSlot(c) != &sl, "a set-aside slot is not taken");
        sl.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY)
        check(lostWorkPendingLocked(&fake, c) && c.lostCount.load() == 1, "a slot whose stream is busy still counts");
        sl.stream = streamAnswering(0);
        uint8_t pinned[64];
        sl.comp = 0x1000;
        sl.compBytes = 1 << 20;
        sl.host = pinned;
        sl.hostBytes = sizeof pinned;
        check(!lostWorkPendingLocked(&fake, c) && !sl.lost && !sl.dead && counted(c) && c.lostCount.load() == 0,
              "a slot whose stream is idle goes back to use, counted no more");
        c.slots.back()->busy = false;
        Slot &again = takeSlot(c);
        // (its GPU buffers go, to be freed by the next call that ends alone: a read in a block had none, and what is held after the two is
        // to be the same)
        check(&again == &sl && !sl.comp && !sl.compBytes && c.laterDev == std::vector<uint64_t>{0x1000} && sl.host == pinned && sl.hostBytes == sizeof pinned,
              "it is taken again, its pinned buffer kept and its GPU buffer in the list of those to be freed");
        c.laterDev.clear();
        sl.host = nullptr;
        sl.hostBytes = 0;
    }
    // A write lent GPU memory that got no block takes the free slot with the most pinned staging (takeWriteSlot's
    // mostPinned): the slots it compressed on the host with before, not the ones a write that compressed on the GPU has
    // just given back; any other write takes the first free slot, as before
    {
        Ctx c;
        for(int i = 0; i < 4; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot* w[4] = {c.writeSlots[0].get(), c.writeSlots[1].get(), c.writeSlots[2].get(), c.writeSlots[3].get()};
        check(&takeWriteSlot(c, true) == w[0] && &takeWriteSlot(c, true) == w[1], "with no pinned staging anywhere, a write with no block takes the first free slots");
        giveWriteSlot(c, *w[0]);
        giveWriteSlot(c, *w[1]);
        w[0]->hostBytes = (size_t)12 << 20;   // (a slot that served the GPU route: its packed strips)
        w[1]->hostBytes = (size_t)20 << 20;
        w[1]->busy = true;                    // (in use by another write)
        w[2]->hostBytes = (size_t)20 << 20;
        w[3]->hostBytes = (size_t)20 << 20;
        WriteSlot &a = takeWriteSlot(c, true);
        WriteSlot &b = takeWriteSlot(c, true);
        check(&a == w[2] && &b == w[3], "a write with no block takes the free slots with the most pinned staging, the first of equals first");
        WriteSlot &d = takeWriteSlot(c, true);
        check(&d == w[0], "and the slot with less when no other is free");
        WriteSlot &e = takeWriteSlot(c, true);
        check(&e != w[0] && &e != w[1] && &e != w[2] && &e != w[3] && c.writeSlots.size() == 5 && e.busy, "and a new slot when none is free");
        for(auto &s : c.writeSlots) s->busy = false;
        w[3]->hostBytes = (size_t)64 << 20;
        w[3]->lost = true;                    // (set aside: never taken)
        w[2]->dead = true;
        check(&takeWriteSlot(c, true) == w[1], "a slot set aside or dead is not taken for its pinned staging");
        for(auto &s : c.writeSlots) s->busy = false;
        check(&takeWriteSlot(c) == w[0] && &takeWriteSlot(c, false) == w[1], "any other write takes the first free slot, as before");
        w[3]->lost = false;
    }
    // A write that holds a block does not take, through the pairing, a slot that holds what the writes with no block use
    // while a slot without it is free: a write with no block took X as its first and Y as its second and left its set in
    // them (X the GPU buffers its parts share, Y its tables); a write that holds a block, with only X and Y free, takes Y
    // as its first; then a slot Z that holds nothing comes free, and it takes Z as its second, not X, Y's pair, which the
    // next write with no block uses whole. Where its first's pair holds none of them, it takes that pair, as any write
    // lent memory does
    {
        Ctx c;
        const size_t mb = (size_t)1 << 20;
        for(int i = 0; i < 3; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &X = *c.writeSlots[0], &Y = *c.writeSlots[1], &Z = *c.writeSlots[2];
        X.second = false; X.mate = &Y; X.lentOwn = true;
        X.out = 1301; X.outBytes = 16*mb; X.temp = 1302; X.tempBytes = 392*mb; X.work = 1303; X.workBytes = mb; X.hostBytes = 12*mb;
        Y.second = true; Y.mate = &X; Y.lentOwn = true; Y.work = 1304; Y.workBytes = mb; Y.hostBytes = 12*mb;
        Z.second = true; Z.busy = true;   // (in use by another write)
        WriteSlot &f = takeWriteSlot(c, -1);
        Z.busy = false;                   // (that write has ended)
        WriteSlot &g = takeWriteSlot(c, -1, &f);
        check(&f == &Y && &g == &Z && !X.busy && g.mate == &f && f.mate == &g,
              std::string("a write that holds a block takes as its second a free slot that holds nothing, not its first's pair that holds the GPU ") +
              "buffers a write with no block's parts share (first " + (&f == &Y ? "Y" : &f == &X ? "X" : "Z") + ", second " +
              (&g == &Z ? "Z" : &g == &X ? "X" : "Y") + ")");
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (P and Q a pair that holds no GPU buffer, R a second with more pinned staging than Q: the pair is taken)
        Ctx d;
        for(int i = 0; i < 3; i++) d.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &P = *d.writeSlots[0], &Q = *d.writeSlots[1], &R = *d.writeSlots[2];
        P.second = false; P.mate = &Q; P.hostBytes = 24*mb;
        Q.second = true; Q.mate = &P;
        R.second = true; R.hostBytes = 8*mb;
        WriteSlot &p0 = takeWriteSlot(d, -1);
        WriteSlot &p1 = takeWriteSlot(d, -1, &p0);
        check(&p0 == &P && &p1 == &Q, "a write that holds a block takes its first's pair that holds no GPU buffer, before a second with more pinned staging");
    }
    // A write lent GPU memory takes its two slots as the pair they were, each in the place it had (takeWriteSlot's first,
    // WriteSlot::second and mate): its second slot is the one its first was last paired with, not the free slot with the
    // most pinned staging, which is another write's first; a write that lends nothing takes the first free slots as before
    {
        Ctx c;
        const size_t mb = (size_t)1 << 20;
        for(int i = 0; i < 8; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot* w[8];
        for(int i = 0; i < 8; i++) w[i] = c.writeSlots[i].get();
        // (four writes took their slots at once, each its first and then its second, in this order: 0 with 1, 2 with 3, 6
        // with 4 and 5 with 7; then gave them back)
        const int pairs[4][2] = {{0, 1}, {2, 3}, {6, 4}, {5, 7}};
        for(const auto &pr : pairs){ w[pr[0]]->busy = true; w[pr[0]]->second = false; }
        for(const auto &pr : pairs){ w[pr[1]]->busy = true; w[pr[1]]->second = true; w[pr[1]]->mate = w[pr[0]]; w[pr[0]]->mate = w[pr[1]]; }
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (what they left: 0 the 24 MiB of pinned staging of a write that compressed on the GPU in its block; 2, 6 and 5
        // the 40 MiB and the tables of writes with no block that compressed on the host in one part; their seconds nothing)
        w[0]->hostBytes = 24*mb;
        for(const int i : {2, 6, 5}){ w[i]->hostBytes = 40*mb; w[i]->work = 2000 + i; w[i]->workBytes = mb; w[i]->lentOwn = true; }
        WriteSlot &h0 = takeWriteSlot(c, 1);
        WriteSlot &h1 = takeWriteSlot(c, 1, &h0);
        check(&h0 == w[2] && &h1 == w[3] && !h0.second && h1.second && h1.mate == &h0 && h0.mate == &h1,
              "a write with no block takes a slot with pinned staging as its first, and as its second the slot that one was paired with, "
              "not the next slot with pinned staging (slots " + std::to_string(&h0 == w[2] ? 2 : -1) + ", " +
              std::to_string(&h1 == w[3] ? 3 : &h1 == w[6] ? 6 : &h1 == w[5] ? 5 : -1) + ")");
        // (a write that holds a block: the first slot of the pair that served the GPU route, which holds no GPU buffer,
        // before the firsts that hold tables, and never a slot that was a second while a first is free; then its pair)
        WriteSlot &b0 = takeWriteSlot(c, -1);
        WriteSlot &b1 = takeWriteSlot(c, -1, &b0);
        check(&b0 == w[0] && &b1 == w[1], "a write that holds a block takes the first slot that holds no GPU buffer and the most pinned staging, and its pair");
        for(auto &sl : c.writeSlots) sl->busy = false;
        w[0]->busy = true;   // (another write has that slot)
        WriteSlot &b2 = takeWriteSlot(c, -1);
        WriteSlot &b3 = takeWriteSlot(c, -1, &b2);
        check(&b2 == w[1] && &b3 == w[3] && !w[2]->busy && !w[5]->busy && !w[6]->busy,
              "with that one in use it takes a free slot that holds no GPU buffer, a second, before another write's first that holds GPU buffers a "
              "write with no block left, and as its second a free second that holds none (slots " + std::to_string(&b2 == w[1] ? 1 : &b2 == w[2] ? 2 : -1) +
              ", " + std::to_string(&b3 == w[3] ? 3 : &b3 == w[2] ? 2 : -1) + ")");
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (the pairs as they were before this case, for the cases below)
        w[1]->second = true; w[1]->mate = w[0]; w[3]->mate = w[2];
        // (a first whose pair is in use: a slot that was a second before one that was a first, of the seconds the one
        // with the most pinned staging)
        w[0]->busy = w[2]->busy = w[7]->busy = true;
        w[1]->hostBytes = 4*mb;
        WriteSlot &n0 = takeWriteSlot(c, 1);
        WriteSlot &n1 = takeWriteSlot(c, 1, &n0);
        check(&n0 == w[5] && &n1 == w[1] && n1.mate == &n0 && n0.mate == &n1,
              "a first slot whose pair is in use gets a slot that was a second, the one with the most pinned staging, and is paired with it from then on");
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (no slot that was a second is free: of the firsts the one that holds the least pinned staging)
        for(const int i : {1, 3, 4, 7}) w[i]->busy = true;
        WriteSlot &m0 = takeWriteSlot(c, 1);
        WriteSlot &m1 = takeWriteSlot(c, 1, &m0);
        check(&m0 == w[2] && &m1 == w[0], "with no slot that was a second free, a second slot is the first that holds the least pinned staging");
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (a write with no block does not take as its second a pair that holds GPU buffers kept for other calls: 0, the
        // pair of 2 since the last case)
        w[0]->work = 2000; w[0]->workBytes = mb;
        WriteSlot &k0 = takeWriteSlot(c, 1);
        WriteSlot &k1 = takeWriteSlot(c, 1, &k0);
        check(&k0 == w[2] && &k1 == w[1] && k1.second, "a write with no block passes over a pair that holds GPU buffers kept for other calls");
        w[0]->work = 0; w[0]->workBytes = 0;
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (a pairing that the other slot has left is not gone by: 5 was paired with 1, which has been 2's second since;
        // 5 gets the free second with the most pinned staging, 0, and 1 stays for 2)
        w[2]->busy = w[6]->busy = true;
        WriteSlot &s0 = takeWriteSlot(c, 1);
        WriteSlot &s1 = takeWriteSlot(c, 1, &s0);
        check(&s0 == w[5] && s0.mate == &s1 && &s1 == w[0] && w[1]->mate == w[2],
              "a slot whose pair has been paired with another since does not take it: it gets the free second with the most pinned staging");
        for(auto &sl : c.writeSlots) sl->busy = false;
        // (a write that lends nothing: the first free slots in their order, whatever was paired, as before)
        for(const int i : {2, 6, 5}){ w[i]->work = 0; w[i]->workBytes = 0; w[i]->lentOwn = false; }
        w[0]->mate = w[3];
        WriteSlot &p0 = takeWriteSlot(c);
        WriteSlot &p1 = takeWriteSlot(c, 0, &p0);
        check(&p0 == w[0] && &p1 == w[1] && !p0.second && p1.second && p0.mate == &p1,
              "a write that lends nothing takes the first free slots in their order, and is noted as a pair");
    }
    // The offers that send one zstd write lent memory to the host while the GPU is full of them (ZstdPlace, gpucommon.h)
    {
        const size_t mb = (size_t)1 << 20;
        // (a context with the pair of slots a write refused memory leaves, and n more pairs without host buffers)
        struct Full {
            Ctx c;
            std::vector<std::unique_ptr<ZstdPlace>> held;
            WriteSlot* pair[2] = {nullptr, nullptr};
            void addPair(bool host){
                for(int k = 0; k < 2; k++){
                    c.writeSlots.emplace_back(new WriteSlot());
                    WriteSlot &w = *c.writeSlots.back();
                    w.second = k == 1;
                    if(host){ w.hostBytes = (size_t)20 << 20; w.rawStaging = true; w.enc = (uint8_t*)std::malloc(16); w.encBytes = 16; }
                }
                WriteSlot &a = *c.writeSlots[c.writeSlots.size() - 2], &b = *c.writeSlots.back();
                a.mate = &b;
                b.mate = &a;
                if(host && !pair[0]){ pair[0] = &a; pair[1] = &b; }
            }
            // (n writes that hold memory; one more refused it, which then ends: well (worked) or not)
            explicit Full(int n, bool worked = true, int refusals = 1){
                addPair(false);
                addPair(true);
                for(int i = 0; i < n; i++) hold();
                for(int i = 0; i < refusals; i++) refuse(worked);
            }
            bool hold(bool mayHost = false, WriteSlot** out = nullptr){
                WriteSlot* got[2] = {nullptr, nullptr};
                held.emplace_back(new ZstdPlace());
                const bool r = held.back()->enter(c, mayHost, got);
                if(out){ out[0] = got[0]; out[1] = got[1]; }
                return r;
            }
            void refuse(bool worked){ ZstdPlace p; p.refused(c); p.leave(worked); }
            void end(){ held.pop_back(); }
        };
        // O1 no offer without a refusal, and none taken while the GPU is as full as it was
        {
            Full f(3, true, 0);
            const bool none = !f.hold(true) && f.c.hostOffers == 0 && f.c.zstdHeld == 4;
            Full g(3);
            const bool full = g.c.hostOffers == 1 && g.c.zstdFull == 3 && !g.hold(true) && g.c.hostOffers == 0;
            check(none && full, "O1 a write goes to the host by an offer only: none without a refused write, none beside as many as when the GPU was full, "
                  "and more than that ends the offers (there is room again)");
        }
        // O2 the write that would fill the GPU again takes the offer and the refused write's pair
        {
            Full f(3);
            f.end();
            WriteSlot* got[2];
            const bool r = f.hold(true, got);
            check(r && got[0] == f.pair[0] && got[1] == f.pair[1] && got[0]->busy && got[1]->busy && f.c.hostOffers == 0 && f.c.zstdHeld == 3 && f.c.zstdOnHost == 1,
                  "O2 a write that would fill the GPU again takes the offer and the pair of the refused write, its first slot first, and counts as "
                  "holding its memory and as the host's");
            f.end();
            check(f.c.zstdHeld == 2 && f.c.zstdOnHost == 0, "O2 and as neither once it has ended");
        }
        // (two writes refused memory at once, which then work)
        auto refuseTwo = [](Full &f){
            ZstdPlace a, b;
            a.refused(f.c);
            b.refused(f.c);
            a.leave(true);
            b.leave(true);
        };
        // O3 not two short of full where two writes were refused at once, and not when it may not (CPPTIFF_GPU_STRICT=1): the
        // offers stand
        {
            Full f(4, true, 0);
            refuseTwo(f);
            f.c.hostOffers = 1;
            f.end();
            f.end();
            const bool two = !f.hold(true) && f.c.hostOffers == 1;
            f.end();
            f.hold();
            const bool may = !f.hold(false) && f.c.hostOffers == 1;
            check(two && may, "O3 a write two short of a full GPU where two were refused at once, or one that may not go to the host, leaves the offer as it is");
        }
        // (a GPU full with 4, offers for all, three pairs with the host's buffers; with beside, two of the 4 end while two refused
        // writes are compressed and the two after them, which may go to the host, are passed over. Then three times one of the 4
        // ends and the next starts: H on the host, G on the GPU)
        auto four = [](Full &f, const bool beside){
            f.addPair(true);
            f.addPair(true);
            bool over = true;
            {
                ZstdPlace a, b;
                if(beside){
                    a.refused(f.c);
                    b.refused(f.c);
                    f.end();
                    over = !f.hold(true) && f.c.passedOver;
                    f.held.erase(f.held.begin());
                    over = over && !f.hold(true);
                }
            }
            f.end();
            return over;
        };
        auto next = [](Full &f){
            const bool r = f.hold(true);
            f.held.erase(f.held.begin());
            return r;
        };
        // O4 one at a time on the host: not while a refused write, or one that took an offer, is compressed there
        {
            Full f(4, true, 4);
            four(f, false);
            std::string got;
            for(int i = 0; i < 3; i++) got += next(f) ? 'H' : 'G';
            const bool none = f.c.hostOffers == 3 && f.c.zstdOnHost == 1 && f.c.zstdByOffer == 1 && !f.c.passedOver;
            Full g(4, true, 2);
            g.end();
            ZstdPlace refused;
            refused.refused(g.c);
            const bool beside = !g.hold(true) && g.c.hostOffers == 2;
            check(got == "HGG" && none && beside, "O4 no offer is taken while the host compresses another zstd write of the context, by an offer (" + got +
                  ", and none is noted as passed over) or refused (" + std::to_string(beside) + ")");
        }
        // O13 a second write at once, one only, after one was passed over while the host compressed refused writes alone
        {
            Full f(4, true, 4);
            const bool over = four(f, true);
            std::string got;
            for(int i = 0; i < 3; i++) got += next(f) ? 'H' : 'G';
            const bool two = f.c.zstdOnHost == 2 && f.c.zstdByOffer == 2 && f.c.hostOffers == 2;
            // (one of the two on the host ends, and the GPU is one short of full again beside the other)
            f.held.erase(f.held.begin());
            f.hold();
            const bool once = f.c.zstdOnHost == 1 && !f.hold(true);
            f.held.clear();
            check(over && got == "HHG" && two && once && !f.c.zstdOnHost && !f.c.zstdByOffer && !f.c.mostRefused,
                  "O13 a write passed over beside refused ones on the host lets one more take an offer beside another later, once (" + got + "), every count 0 at the end");
        }
        // O14 what was noted of a write passed over goes with the offers: with the last write that holds memory, once there is room
        // again, and when a slot is set aside after a timeout
        {
            std::string got;
            for(int how = 0; how < 3; how++){
                Full f(4, true, 4);
                const bool over = four(f, true);
                if(how == 0){ f.held.clear(); for(int i = 0; i < 4; i++) f.hold(); }
                else if(how == 1){ f.hold(); f.hold(); f.end(); }
                else{
                    WriteSlot &lost = *f.c.writeSlots[0];
                    lost.busy = true;
                    lost.stream = streamAnswering(600);
                    setAside(&fake, f.c, lost, nullptr);
                    lost.stream = streamAnswering(0);
                    lostWorkPendingLocked(&fake, f.c);
                    f.hold();
                }
                const bool gone = !f.c.hostOffers && !f.c.passedOver;
                for(int i = 0; i < 3; i++) f.refuse(true);
                f.end();
                got += over && gone ? "" : "!";
                for(int i = 0; i < 2; i++) got += next(f) ? 'H' : 'G';
                got += how < 2 ? " " : "";
            }
            check(got == "HG HG HG", "O14 a write passed over is forgotten with the offers of its time (" + got + ")");
        }
        // O15 two short of full where writes were refused one at a time only, since the GPU was last free of them
        {
            auto two = [&](const bool both, const bool freeBetween){
                Full f(4, true, both ? 0 : 2);
                if(both){
                    refuseTwo(f);
                    f.refuse(true);
                }
                if(freeBetween){
                    f.held.clear();
                    for(int i = 0; i < 4; i++) f.hold();
                    f.refuse(true);
                }
                f.end();
                f.end();
                return f.hold(true);
            };
            // (refused beside one that went to the host by an offer: still one refused at a time)
            Full f(4, true, 2);
            f.end();
            const bool taken = f.hold(true);
            f.refuse(true);
            const bool one = two(false, false), both = two(true, false), later = two(true, true);
            check(one && !both && later && taken && f.c.mostRefused == 1, "O15 an offer is taken two short of a full GPU where no two writes were refused at once (" + std::to_string(one) +
                  std::to_string(both) + std::to_string(later) + "), one by an offer not counted (" + std::to_string(f.c.mostRefused) + ")");
        }
        // O5 only a write that worked leaves an offer: not one that failed, one whose thread was ended, nor one nvCOMP cannot start for
        {
            Full f(3, false);
            const bool failed = f.c.hostOffers == 0 && f.c.zstdOnHost == 0;
            try{ ZstdPlace p; p.refused(f.c); throw 1; } catch(int){}
            const bool thrown = f.c.hostOffers == 0 && f.c.zstdOnHost == 0;
            { ZstdPlace p; WriteSlot* got[2]; p.enter(f.c, true, got); p.leave(true); }
            check(failed && thrown && f.c.hostOffers == 0 && f.c.zstdHeld == 3, "O5 a refused write that fails leaves no offer, nor does a write that was not refused; the counts are right after both");
        }
        // O9 one that held memory ended while the refused write was still compressed: the GPU was full with as many as then
        {
            Full f(3, true, 0);
            ZstdPlace p;
            p.refused(f.c);
            f.end();
            p.leave(true);
            check(f.c.zstdFull == 3 && f.hold(true), "O9 the GPU counts as full with the writes that held memory as one was refused it, also where one of them ended before the refused one did");
        }
        // O6 the offers end with the writes that filled the GPU, and a refusal with nothing else there leaves none
        {
            Full f(2);
            f.end();
            const bool stands = f.c.hostOffers == 1;
            f.end();
            const bool gone = f.c.hostOffers == 0;
            f.refuse(true);
            const bool alone = f.c.hostOffers == 0;
            Full g(3, true, 9);
            check(stands && gone && alone && g.c.hostOffers == 4, "O6 the offers go with the last write that holds memory; a write refused beside none leaves none; 4 stand at most");
        }
        // O7 the pair: not one in use, set aside, dead, paired anew, without its host buffers or with GPU buffers in it
        {
            auto taken = [&](const std::function<void(Full&)> &change){
                Full f(3);
                f.end();
                change(f);
                WriteSlot* got[2];
                const bool r = f.hold(true, got);
                return r || f.c.hostOffers != 1 || f.c.zstdOnHost != 0 || got[0] || got[1];
            };
            std::string bad;
            const std::pair<const char*, std::function<void(Full&)>> cases[] = {
                {"first in use", [](Full &f){ f.pair[0]->busy = true; }}, {"second in use", [](Full &f){ f.pair[1]->busy = true; }},
                {"first set aside", [](Full &f){ f.pair[0]->lost = true; }}, {"second set aside", [](Full &f){ f.pair[1]->lost = true; }},
                {"first dead", [](Full &f){ f.pair[0]->dead = true; }}, {"second dead", [](Full &f){ f.pair[1]->dead = true; }},
                {"paired anew", [](Full &f){ f.pair[1]->mate = f.c.writeSlots[0].get(); }}, {"now a second slot", [](Full &f){ f.pair[0]->second = true; }},
                {"staging freed", [](Full &f){ f.pair[0]->hostBytes = 0; f.pair[0]->rawStaging = false; }}, {"compression buffers freed", [](Full &f){ f.pair[0]->encBytes = 0; }},
                {"packed strips' staging", [](Full &f){ f.pair[0]->rawStaging = false; }},
                {"GPU buffers in the first", [&](Full &f){ f.pair[0]->outBytes = mb; }}, {"GPU buffers in the second", [&](Full &f){ f.pair[1]->tempBytes = mb; }}};
            for(const auto &x : cases) if(taken(x.second)) bad += std::string(bad.empty() ? "" : ", ") + x.first;
            check(bad.empty() && !Full(1).pair[0]->busy, "O7 an offer is taken only with a pair that is free, whole and as the refused write left it, else it stands" + (bad.empty() ? "" : " (taken: " + bad + ")"));
        }
        // O8 after a timeout: a slot set aside ends the offers; a context marked "cannot tell" gives none out
        {
            Full f(3);
            f.end();
            WriteSlot &lost = *f.c.writeSlots[0];
            lost.busy = true;
            lost.stream = streamAnswering(600);
            setAside(&fake, f.c, lost, nullptr);
            const bool aside = f.c.hostOffers == 0 && !f.hold(true);
            lost.stream = streamAnswering(0);
            lostWorkPendingLocked(&fake, f.c);
            Full g(3);
            g.end();
            g.c.cannotTell = true;
            const bool mark = !g.hold(true) && g.c.hostOffers == 1;
            g.c.cannotTell = false;
            check(aside && mark && counted(f.c), "O8 a write's slot set aside after a timeout ends the offers, and a context marked \"cannot tell\" gives none out");
        }
        // O10 the contexts' own: an offer in one is not taken in another, whose writes are as many
        {
            Full f(3), g(3, true, 0);
            g.c.zstdFull = 3;
            f.end();
            g.end();
            const bool other = !g.hold(true);
            check(other && f.c.hostOffers == 1 && f.hold(true), "O10 an offer is its context's own");
        }
        // O11 the pair did not hold the write: given back, it counts as the GPU's
        {
            Full f(3);
            f.end();
            WriteSlot* got[2];
            const bool r = f.hold(true, got);
            for(WriteSlot* x : got) if(x) giveWriteSlot(f.c, *x);
            f.held.back()->onGpu();
            check(r && f.c.zstdOnHost == 0 && f.c.zstdByOffer == 0 && f.c.zstdHeld == 3 && f.c.hostOffers == 0, "O11 a write whose offer's pair does not hold it goes on on the GPU, the offer gone");
        }
        // O12 many threads at once: no pair given to two writes, never three on the host by an offer, and every count 0 at the end.
        // An offer stands only while other writes are under way, so threads that ran one after the other would take none: they
        // start together, in up to 50 rounds until one took an offer, each round checked whole
        {
            std::string wrong;
            int rounds = 0, takenIn = 0;
            while(rounds < 50 && !takenIn && wrong.empty()){
                rounds++;
                Full f(0, true, 0);
                for(int i = 0; i < 3; i++) f.addPair(true);
                Ctx &x = f.c;
                std::atomic<int> byOffer{0}, thrice{0}, taken{0}, ready{0};
                std::vector<std::thread> th;
                for(int t = 0; t < 8; t++) th.emplace_back([&, t](){
                    ready++;
                    while(ready.load() < 8) std::this_thread::yield();
                    for(int i = 0; i < 4000; i++){
                        ZstdPlace p;
                        if((i*7 + t) % 5 == 0){
                            p.refused(x);
                            if(i % 3) std::this_thread::yield();
                            p.leave(i % 11 != 0);
                            continue;
                        }
                        WriteSlot* got[2] = {nullptr, nullptr};
                        if(p.enter(x, true, got)){
                            taken++;
                            if(byOffer.fetch_add(1) > 1) thrice++;
                            std::this_thread::yield();
                            for(WriteSlot* sl : got) giveWriteSlot(x, *sl);
                            byOffer--;
                        }
                        else std::this_thread::yield();
                        p.leave(true);
                    }
                });
                for(auto &q : th) q.join();
                int busy = 0;
                for(auto &sl : x.writeSlots) busy += sl->busy;
                takenIn = taken.load();
                auto none = [&](const int n, const char* what){ if(n) wrong += std::string(wrong.empty() ? "" : ", ") + what + " " + std::to_string(n); };
                none(thrice.load(), "times three writes were on the host by an offer at once:");
                none(busy, "slots not given back:");
                none(x.zstdHeld, "zstdHeld at the end:");
                none(x.zstdOnHost, "zstdOnHost at the end:");
                none(x.zstdByOffer, "zstdByOffer at the end:");
                none(x.mostRefused, "mostRefused at the end:");
                none(x.hostOffers, "hostOffers at the end:");
                none(x.passedOver, "passedOver at the end:");
            }
            if(!takenIn) wrong += std::string(wrong.empty() ? "" : ", ") + "offers taken: 0";
            check(wrong.empty(), "O12 8 threads: never three writes on the host by an offer at once, every slot given back and every count 0 at the end (" +
                  std::to_string(takenIn) + " offers taken in round " + std::to_string(rounds) + ")" + (wrong.empty() ? "" : "; WRONG: " + wrong));
        }
    }
    // The pinned staging a write lent memory finds in its slots (takeWriteSlot's stage0, stage1; WriteSlot::rawStaging).
    // Four pairs: 0 and 1, of a write the GPU compressed in its block (24 and 12 MiB of packed strips); 2 and 3, of a
    // write the host compressed in two parts of 16 MiB (20 and 20, marked); 4 and 5, of another the GPU compressed (15
    // and 12); 6 and 7, with nothing
    {
        Ctx c;
        const size_t mb = (size_t)1 << 20;
        for(int i = 0; i < 8; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot* v[8];
        for(int i = 0; i < 8; i++) v[i] = c.writeSlots[i].get();
        for(int i = 0; i < 8; i += 2){ v[i + 1]->second = true; v[i]->mate = v[i + 1]; v[i + 1]->mate = v[i]; }
        v[0]->hostBytes = 24*mb; v[1]->hostBytes = 12*mb;
        v[2]->hostBytes = v[3]->hostBytes = 20*mb; v[2]->rawStaging = v[3]->rawStaging = true;
        v[4]->hostBytes = 15*mb; v[5]->hostBytes = 12*mb;
        auto idx = [&](const WriteSlot &s){ for(int i = 0; i < 8; i++) if(v[i] == &s) return std::to_string(i); return std::string("?"); };
        auto freeAll = [&](){ for(auto &sl : c.writeSlots) sl->busy = false; };
        // (a write with no block, two parts of 16 MiB: the pair that holds 20 and 20, where nothing is pinned anew; with
        // that pair in use the pair that holds 24 and 12, where 20 MiB are, before the pairs where 40 are)
        WriteSlot &t0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb);
        WriteSlot &t1 = takeWriteSlot(c, 1, &t0, 16*mb, 16*mb);
        WriteSlot &t2 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb);
        WriteSlot &t3 = takeWriteSlot(c, 1, &t2, 16*mb, 16*mb);
        freeAll();
        check(&t0 == v[2] && &t1 == v[3] && &t2 == v[0] && &t3 == v[1],
              "a write with no block takes the pair for which the least pinned staging must be made anew for its parts (slots " + idx(t0) + ", " +
              idx(t1) + ", then " + idx(t2) + ", " + idx(t3) + ")");
        // (one part of 32 MiB: 40 MiB to pin anew in every pair, and the most staging decides; with nothing said of its
        // parts the most staging too, as before)
        WriteSlot &o0 = takeWriteSlot(c, 1, nullptr, 32*mb, 0);
        freeAll();
        WriteSlot &o1 = takeWriteSlot(c, 1);
        freeAll();
        check(&o0 == v[0] && &o1 == v[0], "with as much to pin anew in every pair, or nothing said of its parts, it takes the most staging (slots " +
              idx(o0) + ", " + idx(o1) + ")");
        // (what counts is the memory pinned anew, not the bytes a buffer is short: of a pair that holds 15 and 15, where
        // both buffers are made anew for two parts of 16 MiB, 20 MiB each, and one that holds 20 and none, the latter)
        v[2]->busy = v[3]->busy = true;
        v[0]->hostBytes = v[1]->hostBytes = 15*mb; v[4]->hostBytes = 20*mb; v[5]->hostBytes = 0;
        WriteSlot &a0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb);
        freeAll();
        v[0]->hostBytes = 24*mb; v[1]->hostBytes = 12*mb; v[4]->hostBytes = 15*mb; v[5]->hostBytes = 12*mb;
        check(&a0 == v[4], "a buffer too small counts whole, as it is made anew whole (slot " + idx(a0) + ")");
        // (a pair whose second slot is in use lends its staging to nobody: of 2, which holds 20 but whose pair 3 is busy, so
        // that 20 MiB must be made anew for the second part, and 4, whose pair holds 20 and 20, the latter, though 2 comes
        // first)
        v[0]->busy = v[1]->busy = v[3]->busy = true;
        v[4]->hostBytes = v[5]->hostBytes = 20*mb;
        WriteSlot &j0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb);
        freeAll();
        v[4]->hostBytes = 15*mb; v[5]->hostBytes = 12*mb;
        check(&j0 == v[4], "a second slot in use does not count as holding staging for the write's second part (slot " + idx(j0) + ")");
        // (a write that holds a block and compresses on the GPU: the pairs that hold packed strips, the most staging
        // first, then the pair marked as holding parts as they are, and the pair with nothing last)
        std::string got;
        for(int i = 0; i < 4; i++){
            WriteSlot &b0 = takeWriteSlot(c, -1);
            WriteSlot &b1 = takeWriteSlot(c, -1, &b0);
            got += idx(b0) + idx(b1) + " ";
        }
        freeAll();
        check(got == "01 45 23 67 ", "a write that holds a block and compresses on the GPU leaves the staging that has held parts as they are to the "
              "writes that stage such parts, and takes it before it would pin anew (pairs " + got + ")");
        // (one that holds a block and is not compressed on the GPU says what it stages, and takes that pair)
        WriteSlot &u0 = takeWriteSlot(c, -1, nullptr, 16*mb, 16*mb);
        WriteSlot &u1 = takeWriteSlot(c, -1, &u0, 16*mb, 16*mb);
        freeAll();
        check(&u0 == v[2] && &u1 == v[3], "a write that holds a block and stages its parts as they are takes the pair that holds such staging (slots " +
              idx(u0) + ", " + idx(u1) + ")");
        // (a second slot with no pairing to go by, for a write that holds a block and compresses on the GPU: 0's pair
        // is in use, and of the free seconds it takes the one that holds packed strips, 5, not the marked one with more
        // staging, 3)
        v[1]->busy = true;
        WriteSlot &f0 = takeWriteSlot(c, -1);
        WriteSlot &f1 = takeWriteSlot(c, -1, &f0);
        freeAll();
        check(&f0 == v[0] && &f1 == v[5], "its second slot with no pairing to go by is not one whose staging has held parts as they are (slots " +
              idx(f0) + ", " + idx(f1) + ")");
        // (a write that lends nothing: the first free slots in their order, as before, whatever staging they hold, however
        // it is marked and whatever sizes are given; 0 is marked for it, and 2 and 3 stay free)
        v[0]->rawStaging = true;
        WriteSlot &z0 = takeWriteSlot(c, 0, nullptr, 16*mb, 16*mb);
        WriteSlot &z1 = takeWriteSlot(c, 0, &z0, 16*mb, 16*mb);
        WriteSlot &z2 = takeWriteSlot(c);
        freeAll();
        check(&z0 == v[0] && &z1 == v[1] && &z2 == v[2], "a write that lends nothing takes the first free slots in their order, whatever staging they hold "
              "and however it is marked (slots " + idx(z0) + ", " + idx(z1) + ", " + idx(z2) + ")");
    }
    // The pair in which a write with no block last made GPU buffers of its own (WriteSlot::seatStaging), once those
    // buffers have gone. Four pairs: 0 and 1, of a write that held a block (15 and 12 MiB of packed strips); 2 and 3,
    // of a write the host compressed (20 and 20, marked as holding parts as they are); 4 and 5, of the seated write (15
    // and 12, marked as its pair); 6 and 7, of another write that held a block (14 and 11)
    {
        Ctx c;
        const size_t mb = (size_t)1 << 20;
        for(int i = 0; i < 8; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot* v[8];
        for(int i = 0; i < 8; i++) v[i] = c.writeSlots[i].get();
        for(int i = 0; i < 8; i += 2){ v[i + 1]->second = true; v[i]->mate = v[i + 1]; v[i + 1]->mate = v[i]; }
        v[0]->hostBytes = 15*mb; v[1]->hostBytes = 12*mb;
        v[2]->hostBytes = v[3]->hostBytes = 20*mb; v[2]->rawStaging = v[3]->rawStaging = true;
        v[4]->hostBytes = 15*mb; v[5]->hostBytes = 12*mb; v[4]->seatStaging = v[5]->seatStaging = true;
        v[6]->hostBytes = 14*mb; v[7]->hostBytes = 11*mb;
        auto idx = [&](const WriteSlot &s){ for(int i = 0; i < 8; i++) if(v[i] == &s) return std::to_string(i); return std::string("?"); };
        auto freeAll = [&](){ for(auto &sl : c.writeSlots) sl->busy = false; };
        // (a burst as it starts: two writes that hold a block, then one with no block that the GPU may compress, then
        // one the host is to compress: the first two take the pairs of writes like them, the third the seated write's
        // pair, where nothing is pinned for packed strips, and the last the pair that has held parts as they are)
        std::string got;
        for(int i = 0; i < 2; i++){
            WriteSlot &b0 = takeWriteSlot(c, -1);
            WriteSlot &b1 = takeWriteSlot(c, -1, &b0);
            got += idx(b0) + idx(b1) + " ";
        }
        WriteSlot &s0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb, true);
        WriteSlot &s1 = takeWriteSlot(c, 1, &s0, 16*mb, 16*mb, true);
        WriteSlot &h0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb, true);
        WriteSlot &h1 = takeWriteSlot(c, 1, &h0, 16*mb, 16*mb, true);
        freeAll();
        check(got == "01 67 ", "a write that holds a block leaves the pair in which a write with no block made its GPU buffers (pairs " + got + ")");
        check(&s0 == v[4] && &s1 == v[5], "a write with no block that the GPU may compress takes the pair in which a write like it last made its GPU "
              "buffers (slots " + idx(s0) + ", " + idx(s1) + ")");
        check(&h0 == v[2] && &h1 == v[3], "and the next one the pair for which the least pinned staging must be made anew (slots " + idx(h0) + ", " + idx(h1) + ")");
        // (a write with no block that the GPU does not compress, LZW or none: it stages its parts as they are whatever
        // the device holds, and takes the pair that has held such parts, not the seated write's)
        WriteSlot &l0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb);
        freeAll();
        check(&l0 == v[2], "a write with no block that the GPU does not compress takes the staging that has held parts as they are (slot " + idx(l0) + ")");
        // (a third write that holds a block, the two pairs of writes like it in use: the seated write's pair before the
        // one that has held parts as they are, since the seated write fits that one and the host fits only that one)
        v[0]->busy = v[1]->busy = v[6]->busy = v[7]->busy = true;
        WriteSlot &b4 = takeWriteSlot(c, -1);
        WriteSlot &b5 = takeWriteSlot(c, -1, &b4);
        freeAll();
        check(&b4 == v[4] && &b5 == v[5], "a write that holds a block takes that pair before one whose staging has held parts as they are (slots " +
              idx(b4) + ", " + idx(b5) + ")");
        // (its second slot with no pairing to go by: 0's pair in use, and of the free slots the second of a write like
        // it, 7; with that pair in use too the seated write's second, 5, before one that has held parts as they are, 3)
        v[1]->busy = true;
        WriteSlot &f0 = takeWriteSlot(c, -1);
        WriteSlot &f1 = takeWriteSlot(c, -1, &f0);
        freeAll();
        v[7]->busy = v[6]->busy = v[1]->busy = true;
        WriteSlot &f2 = takeWriteSlot(c, -1);
        WriteSlot &f3 = takeWriteSlot(c, -1, &f2);
        freeAll();
        check(&f0 == v[0] && &f1 == v[7] && &f2 == v[0] && &f3 == v[5], "its second slot with no pairing to go by is the seated write's only after those of "
              "writes like it, and before one that has held parts as they are (slots " + idx(f0) + ", " + idx(f1) + ", then " + idx(f2) + ", " + idx(f3) + ")");
        // (a pair that still holds such buffers comes before the marked one whose buffers have gone)
        v[6]->work = 3001; v[6]->workBytes = mb; v[6]->lentOwn = true;
        WriteSlot &g0 = takeWriteSlot(c, 1, nullptr, 16*mb, 16*mb, true);
        freeAll();
        v[6]->work = 0; v[6]->workBytes = 0; v[6]->lentOwn = false;
        check(&g0 == v[6], "a slot that holds the GPU buffers of a write with no block comes before the pair such a write sat in (slot " + idx(g0) + ")");
        // (a write that lends nothing: the first free slots in their order, as before)
        WriteSlot &z0 = takeWriteSlot(c, 0, nullptr, 16*mb, 16*mb, true);
        freeAll();
        check(&z0 == v[0], "a write that lends nothing takes the first free slot, whatever is marked (slot " + idx(z0) + ")");
    }
    // The staging a write makes in a slot (growWriteStaging), by the stand-in driver: a part of 16 MiB staged as it is gets
    // 20 MiB and marks the slot as holding such parts; 12 MiB of packed strips get 15 MiB, with no mark for a write that
    // holds a block or lends nothing, and the mark of a seated write's staging for a write with no block that the GPU
    // compressed in buffers it made in its slots; staging that holds a part already is left as it is, and its marks
    // follow what it last held: a seated write's packed strips, or a part as it is
    {
        static std::vector<size_t> made;
        Api t{};
        t.cuMemHostAlloc = +[](void** p, size_t n, unsigned) -> CUresult { made.push_back(n); *p = (void*)(uintptr_t)(0xC000 + made.size()); return 0; };
        const size_t mb = (size_t)1 << 20;
        std::vector<uint64_t> later;
        WriteSlot h, g, n, k, big;
        const bool gh = growWriteStaging(&t, h, 16*mb, 16*mb, 1, later, false);
        const bool gg = growWriteStaging(&t, g, 12*mb, 16*mb, 0, later, false);
        const bool gn = growWriteStaging(&t, n, 12*mb, 16*mb, 2, later, false);
        check(gh && h.hostBytes == 20*mb && h.rawStaging && !h.seatStaging, "a part staged as it is marks its slot's staging (" + std::to_string(h.hostBytes/mb) + " MiB)");
        check(gg && g.hostBytes == 15*mb && !g.rawStaging && !g.seatStaging, "the packed strips of a write that holds a block or lends nothing get staging of "
              "their size, not marked (" + std::to_string(g.hostBytes/mb) + " MiB)");
        check(gn && n.hostBytes == 15*mb && n.seatStaging && !n.rawStaging, "the packed strips of a write with no block that made its GPU buffers in its slots get "
              "staging of their size, marked as such a write's (" + std::to_string(n.hostBytes/mb) + " MiB)");
        // (staging that holds the part already: a seated write's packed strips in 15 MiB that a write with a block left,
        // marked as its own from then on and not grown; a part of 16 MiB as it is in 24 MiB that a seated write marked,
        // marked as holding such parts and no longer as a seated write's; packed strips of a write that holds a block in
        // a seated write's staging, the mark kept)
        k.host = (uint8_t*)(uintptr_t)0xD000; k.hostBytes = 15*mb;
        big.host = (uint8_t*)(uintptr_t)0xD001; big.hostBytes = 24*mb; big.seatStaging = true;
        const bool gk = growWriteStaging(&t, k, 12*mb, 16*mb, 2, later, false);
        const bool gb = growWriteStaging(&t, big, 16*mb, 16*mb, 1, later, false);
        const bool gl = growWriteStaging(&t, n, 12*mb, 16*mb, 0, later, false);
        check(!gk && k.hostBytes == 15*mb && k.seatStaging && !k.rawStaging, "staging that holds a seated write's packed strips is left as it is, and marked as "
              "such a write's");
        check(!gb && big.hostBytes == 24*mb && big.rawStaging && !big.seatStaging, "staging that holds a part as it is is marked so, and no longer as a seated "
              "write's");
        check(!gl && n.seatStaging && made.size() == 3 && later.empty(), "a write that holds a block leaves the mark of a seated write's staging as it is");
        // A1 the staging of a write's packed strips made ahead (stageAhead), for a part of 16 MiB: of the 12 MiB its block holds
        // beside the five (15 MiB, a quarter more); of the part where the block holds more; none in a slot that has some,
        // however little, nor for a write with no block or whose five are not in it; no mark is changed
        made.clear();
        WriteSlot s1, s2, s3, s4;
        s3.host = (uint8_t*)(uintptr_t)0xD002; s3.hostBytes = mb;
        s2.seatStaging = true;
        const bool a1 = stageAhead(&t, s1, 12*mb, 16*mb, 1024, later, false), a2 = stageAhead(&t, s2, 40*mb, 16*mb, 1024, later, false);
        const bool a3 = stageAhead(&t, s3, 12*mb, 16*mb, 1024, later, false), a4 = stageAhead(&t, s4, 0, 16*mb, 1024, later, false);
        check(a1 && s1.hostBytes == 15*mb && a2 && s2.hostBytes == 20*mb + 20 && !a3 && s3.hostBytes == mb && !a4 && !s4.hostBytes && made.size() == 2 &&
              later.empty() && !s1.rawStaging && !s1.seatStaging && s2.seatStaging && !s2.rawStaging,
              "A1 the packed strips' staging is made ahead of what the block holds beside the five, the part's at most, only in a slot with none (" +
              std::to_string(s1.hostBytes/mb) + ", " + std::to_string(s2.hostBytes/mb) + " MiB, " + std::to_string(made.size()) + " made)");
        // A2 what the block holds beside the five (Lent::beside): all of the rest, also where the strips of the part before
        // are still in it; none where the five are not at its start
        Lent l, no;
        l.set((void*)(uintptr_t)0x100000, 100*mb);
        const uint64_t before = l.beside(1);
        l.take(1, 60*mb);
        const uint64_t alone = l.beside(1);
        l.take(2, 10*mb);
        const uint64_t both = l.beside(1), other = l.beside(2);
        l.give(1);
        check(!no.beside(1) && !no.beside(0) && !l.beside(0) && !before && alone == 40*mb && both == 40*mb && !other && !l.beside(1),
              "A2 the block's room beside the five: the rest of it, whatever else is in use there, none without them (" + std::to_string(alone/mb) + ", " +
              std::to_string(both/mb) + " MiB)");
        // A3 staging the driver has no room for ahead: nothing is thrown, the slot is as it was, and the smaller staging the
        // strips turn out to need is made as ever
        auto* const works = t.cuMemHostAlloc;
        t.cuMemHostAlloc = +[](void**, size_t, unsigned) -> CUresult { return 2; };
        WriteSlot s5;
        bool threw = false, ahead = true;
        try{ ahead = stageAhead(&t, s5, 12*mb, 16*mb, 1024, later, false); } catch(const std::exception&){ threw = true; }
        const bool asWas = !s5.host && !s5.hostBytes && !s5.rawStaging && !s5.seatStaging && later.empty();
        t.cuMemHostAlloc = works;
        const bool then = growWriteStaging(&t, s5, 4*mb, 16*mb, 0, later, false);
        check(!threw && !ahead && asWas && then && s5.hostBytes == 5*mb,
              "A3 staging that cannot be made ahead does not fail the write: it is made for what the strips need (" + std::to_string(s5.hostBytes/mb) + " MiB)");
        // A4 a write whose GPU work is lost (a timeout) after its staging was made ahead: the staging stays in the slot set
        // aside with it, taken by no other write and not freed while that work may run; once it has ended the next write has it
        static std::vector<uintptr_t> freed4;
        t.cuMemFreeHost = +[](void* p) -> CUresult { freed4.push_back((uintptr_t)p); return 0; };
        t.cuStreamQuery = query;
        Ctx c4;
        c4.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &s6 = *c4.writeSlots.back();
        s6.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY)
        s6.busy = true;
        std::vector<uint64_t> dev4, host4;
        const bool made4 = stageAhead(&t, s6, 12*mb, 16*mb, 1024, host4, false);
        const uintptr_t p6 = (uintptr_t)s6.host;
        setAside(&t, c4, s6);
        const bool held4 = lostWorkPendingLocked(&t, c4), roomThen = makeRoom(&t, c4, dev4, host4);
        const bool kept4 = &takeWriteSlot(c4) != &s6 && (uintptr_t)s6.host == p6 && s6.hostBytes == 15*mb && freed4.empty();
        for(auto &s : c4.writeSlots) s->busy = false;
        s6.stream = streamAnswering(0);
        const bool ended4 = !lostWorkPendingLocked(&t, c4), again4 = &takeWriteSlot(c4) == &s6 && (uintptr_t)s6.host == p6 && s6.hostBytes == 15*mb;
        check(made4 && p6 && held4 && !roomThen && kept4 && ended4 && again4 && !stageAhead(&t, s6, 12*mb, 16*mb, 1024, host4, false) && host4.empty() && freed4.empty(),
              "A4 staging made ahead of a write whose work is lost stays with its slot, no other write's until that work has ended, then the next one's");
        // A5 staging made ahead is of what the part would pack to as the last one did: none while that is not known, 1 MiB for a
        // part of 256 MiB of which a thousandth was left, 15 MiB for one of 16 MiB of which three quarters were, what the
        // block holds beside the five where that is less
        WriteSlot s7, s8, s9, s10;
        const bool a7 = stageAhead(&t, s7, 300*mb, 256*mb, 0, later, false), a8 = stageAhead(&t, s8, 300*mb, 256*mb, 1, later, false);
        const bool a9 = stageAhead(&t, s9, 300*mb, 16*mb, 768, later, false), a10 = stageAhead(&t, s10, 4*mb, 16*mb, 768, later, false);
        check(!a7 && !s7.host && a8 && s8.hostBytes == mb && a9 && s9.hostBytes >= 15*mb && s9.hostBytes < 15*mb + 4096 && a10 && s10.hostBytes == 5*mb,
              "A5 the staging made ahead is of what the part would pack to as the last one did, none where that is not known (" + std::to_string(s7.hostBytes/mb) + ", " +
              std::to_string(s8.hostBytes/mb) + ", " + std::to_string(s9.hostBytes/mb) + ", " + std::to_string(s10.hostBytes/mb) + " MiB)");
    }
    // A write lent GPU memory that got no block keeps the GPU buffers it makes in its slots for the calls that overlap it
    // (WriteSlot::lentOwn): the next write like it takes those slots first (takeWriteSlot's pick 1: the most GPU buffers,
    // then the most pinned staging; a slot whose GPU buffers are kept for other calls last), a write that holds a block
    // leaves them alone (pick -1: the slots that hold none first), a write of another kind takes one only when no other is free,
    // and they are freed, with the buffers kept for later, by the first call that ends alone, and not before; buffers a
    // slot keeps for calls that lend nothing stay
    {
        static std::string freed;
        Api t{};
        t.cuStreamQuery = query;
        t.cuMemFree = +[](CUdeviceptr p) -> CUresult { freed += std::to_string((unsigned long long)p) + " "; return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { freed += "h "; return 0; };
        Ctx c;
        for(int i = 0; i < 5; i++) c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot* w[5];
        for(int i = 0; i < 5; i++) w[i] = c.writeSlots[i].get();
        const size_t mb = (size_t)1 << 20;
        // (0 and 1: a write with a block used them, 12 MiB pinned, no GPU buffer; 2: the shared buffers of a write with
        // no block that compressed on the GPU; 3: its second slot, tables and packed strips; 4: a write with no block
        // that compressed on the host, its tables and 20 MiB pinned)
        w[0]->hostBytes = w[1]->hostBytes = 12*mb;
        w[2]->out = 1002; w[2]->outBytes = 16*mb; w[2]->temp = 1003; w[2]->tempBytes = 392*mb; w[2]->work = 1004; w[2]->workBytes = mb;
        w[2]->hostBytes = 12*mb; w[2]->lentOwn = true;
        w[3]->work = 1005; w[3]->workBytes = mb; w[3]->packed = 1006; w[3]->packedBytes = 10*mb; w[3]->hostBytes = 12*mb; w[3]->lentOwn = true;
        w[4]->work = 1007; w[4]->workBytes = mb; w[4]->hostBytes = 20*mb; w[4]->lentOwn = true;
        WriteSlot &b0 = takeWriteSlot(c, -1);
        WriteSlot &b1 = takeWriteSlot(c, -1);
        check(&b0 == w[0] && &b1 == w[1], "a write that holds a block takes the free slots with the fewest GPU buffers, the first of equals first");
        WriteSlot &n0 = takeWriteSlot(c, 1);
        WriteSlot &n1 = takeWriteSlot(c, 1);
        check(&n0 == w[2] && &n1 == w[3], "a write with no block takes the slots in which a write like it left the most GPU buffers, in that order");
        WriteSlot &n2 = takeWriteSlot(c, 1);
        check(&n2 == w[4], "then the slot with fewer");
        for(auto &s : c.writeSlots) s->busy = false;
        w[0]->hostBytes = 24*mb;
        w[2]->busy = w[3]->busy = true;
        check(&takeWriteSlot(c, 1) == w[4] && &takeWriteSlot(c, 1) == w[0],
              "among slots with fewer GPU buffers the most GPU buffers still come first, and with none the most pinned staging");
        for(auto &s : c.writeSlots) s->busy = false;
        w[2]->busy = w[3]->busy = true;
        check(&takeWriteSlot(c, -1) == w[0] && &takeWriteSlot(c, -1) == w[1] && &takeWriteSlot(c, -1) == w[4],
              "a write that holds a block takes a slot with GPU buffers only when no other is free");
        for(auto &s : c.writeSlots) s->busy = false;
        w[0]->work = 1001; w[0]->workBytes = mb;
        check(&takeWriteSlot(c, -1) == w[1], "and passes over a first free slot that holds GPU buffers for one that holds none");
        w[0]->work = 0; w[0]->workBytes = 0;
        for(auto &s : c.writeSlots) s->busy = false;
        // (a slot that holds GPU buffers kept for the calls that keep theirs: the last a write with no block takes)
        w[1]->work = 1009; w[1]->workBytes = 4*mb;
        w[2]->busy = w[3]->busy = true;
        check(&takeWriteSlot(c, 1) == w[4] && &takeWriteSlot(c, 1) == w[0] && &takeWriteSlot(c, 1) == w[1],
              "a write with no block takes a slot that holds GPU buffers kept for other calls only when no other is free");
        w[1]->work = 0; w[1]->workBytes = 0;
        for(auto &s : c.writeSlots) s->busy = false;
        // (a write of any other kind: the first free slot that holds no buffers a write with no block left, and one that
        // does only when no other is free)
        w[0]->work = 1011; w[0]->workBytes = mb; w[0]->lentOwn = true;
        WriteSlot &k0 = takeWriteSlot(c);
        WriteSlot &k1 = takeWriteSlot(c);
        check(&k0 == w[1] && &k1 == w[0],
              "a write of another kind passes over a slot whose GPU buffers a write with no block left, and takes it when no other is free");
        w[0]->work = 0; w[0]->workBytes = 0; w[0]->lentOwn = false;
        for(auto &s : c.writeSlots) s->busy = false;
        // (the frees: slot 1 now holds a buffer kept for calls that lend nothing)
        w[1]->work = 1008; w[1]->workBytes = mb;
        std::vector<uint64_t> dev, host;
        {
            CallInFlight other, self; other.enter(c); self.enter(c);
            freeOrKeep(&t, c, dev, host, false, 0, false);
            check(freed.empty() && w[2]->temp == 1003 && w[2]->lentOwn && w[3]->packed == 1006 && w[4]->work == 1007,
                  "while another call is under way, the buffers a write with no block left in its slots stay (freed: " + freed + ")");
        }
        w[3]->busy = true;
        w[4]->lost = true;
        w[2]->seatStaging = true;
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(w[2]->seatStaging && !w[2]->lentOwn, "a slot whose GPU buffers go as a call ends alone keeps the mark of the pair a write with no block sat in");
        w[2]->seatStaging = false;
        check(freed == "1002 1003 1004 " && !w[2]->temp && !w[2]->tempBytes && !w[2]->outBytes && !w[2]->workBytes && !w[2]->lentOwn &&
              w[2]->hostBytes == 12*mb && w[3]->packed == 1006 && w[3]->lentOwn && w[4]->work == 1007 && w[1]->work == 1008,
              "the call that ends alone frees those of idle slots, their pinned staging kept, and not those of a slot in use or set aside, "
              "nor what a slot keeps for calls that lend nothing (freed: " + freed + ")");
        freed.clear();
        w[3]->busy = false;
        w[4]->lost = false;
        dev = {900};
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(freed == "900 1005 1006 1007 " && !w[3]->lentOwn && !w[4]->lentOwn && w[1]->work == 1008,
              "the next call that ends alone frees the rest, with its own (freed: " + freed + ")");
        freed.clear();
        // (a read short of memory frees all it has as it ends, and asks right before whether the context is still the one its buffers are
        // in: reset by the program during the call, their addresses may be others' by now)
        {
            static unsigned long long idNow = 7;
            const auto was = t.cuPointerGetAttribute;
            t.cuPointerGetAttribute = +[](void* v, int, CUdeviceptr) -> CUresult { *(unsigned long long*)v = idNow; return 0; };
            c.sentinel = 0x50; c.sentinelId = 7;
            std::string seen[2];
            for(int i = 0; i < 2; i++){
                idNow = i ? 7 : 8;
                w[2]->temp = 1020; w[2]->tempBytes = mb;
                dev = {920}; host = {921};
                freed.clear();
                freeOrKeep(&t, c, dev, host, false, 0, true, true);
                seen[i] = freed;
            }
            check(seen[0].empty() && seen[1] == "920 1008 1020 h " && dev.empty() && host.empty() && !w[2]->temp,
                  "the frees of a read short of memory whose context was reset meanwhile are left out, and made where it was not (freed: " + seen[0] + "/ " + seen[1] + ")");
            c.sentinel = 0; c.sentinelId = 0;
            t.cuPointerGetAttribute = was;
            freed.clear();
        }
        w[2]->temp = 1010; w[2]->tempBytes = mb; w[2]->lentOwn = true;
        c.cannotTell = true;
        freeOrKeep(&t, c, dev, host, false, 0, false);
        const bool markedKept = freed.empty() && w[2]->temp == 1010;
        c.cannotTell = false;
        std::vector<uint64_t> into;
        dropDevice(*w[2], into);
        check(markedKept && into.size() == 1 && into[0] == 1010 && !w[2]->lentOwn,
              "in a context marked \"cannot tell\" they stay the slots', and a slot whose buffers are let go is marked no more");
        w[1]->work = 0; w[1]->workBytes = 0;
        // (two calls that end together: the first finds the second under way, keeps what it has for later and leaves the
        // counts under the context's lock; the second then finds no other call and frees both calls' buffers and what a
        // write with no block left in an idle slot. Left to leave the counts once they had returned, each saw the other
        // and neither freed)
        {
            freed.clear();
            w[2]->temp = 1012; w[2]->tempBytes = mb; w[2]->lentOwn = true;
            CallInFlight e1, e2;
            e1.enter(c); e2.enter(c);
            std::vector<uint64_t> d1{910}, d2{911}, h1, h2;
            freeOrKeep(&t, c, d1, h1, false, 0, false, false, &e1);
            const bool kept1 = freed.empty() && c.callsInFlight.load() == 1;
            freeOrKeep(&t, c, d2, h2, false, 0, false, false, &e2);
            check(kept1 && c.callsInFlight.load() == 0 && freed == "911 1012 910 " && !w[2]->temp && c.laterDev.empty(),
                  "of two calls that end together the first keeps its buffers for later and the second frees both calls' and an idle slot's (freed: " +
                  freed + ")");
            freed.clear();
        }
        // (a call that ends stays counted until its frees are made: a call that waits for the others' end (RoomTurn) has
        // its turn only then, and the room it makes next finds the context's lock free. Each free here takes 150 ms; the
        // waiter notes when its turn came and what its makeRoom did, the stand-in when the first free ended. Out of the
        // counts before its frees, the ending call let the waiter go on while they were being made: its makeRoom found
        // the lock held, and freed nothing)
        {
            static std::atomic<long long> freeEnd{0};
            static std::atomic<int> slowFrees{0};
            auto nowMs = []() -> long long {
                return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            };
            Api slow{};
            slow.cuStreamQuery = query;
            slow.cuMemFree = +[](CUdeviceptr) -> CUresult {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                slowFrees++;
                // (when the first free of a case ended: the ending call's)
                long long none = 0;
                freeEnd.compare_exchange_strong(none, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                          std::chrono::steady_clock::now().time_since_epoch()).count());
                return 0;
            };
            slow.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
            // (held: a holder of the context's lock for the first 60 ms, so that the ending call finds it held, keeps its
            // buffer, looks once more and frees then, counted all the while)
            for(const bool held : {false, true}){
                Ctx x;
                x.writeSlots.emplace_back(new WriteSlot());
                WriteSlot &idleSlot = *x.writeSlots.back();
                idleSlot.work = 1100; idleSlot.workBytes = mb;   // (a buffer kept for calls that lend nothing: freed only by a call that makes room)
                slowFrees = 0; freeEnd = 0;
                CallInFlight ending;
                ending.enter(x);
                std::atomic<long long> turnAt{0};
                std::atomic<int> waiterMade{-1}, countedAtTurn{-1};
                std::thread waiter([&](){
                    CallInFlight w; w.enter(x);
                    RoomTurn rt;
                    const bool turn = rt.wait(x, 10);
                    turnAt = turn ? nowMs() : -1;
                    countedAtTurn = x.callsInFlight.load();
                    std::vector<uint64_t> wd{1101}, wh;
                    waiterMade = makeRoom(&slow, x, wd, wh) ? 1 : 0;
                });
                const auto t0 = std::chrono::steady_clock::now();
                while(x.callsWaiting.load() < 1 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::thread holder;
                std::atomic<bool> holding{false};
                if(held){
                    holder = std::thread([&](){
                        std::unique_lock<std::mutex> g(x.m);
                        holding = true;
                        std::this_thread::sleep_for(std::chrono::milliseconds(60));
                    });
                    while(!holding.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::vector<uint64_t> ed{1102}, eh;
                freeOrKeep(&slow, x, ed, eh, false, 0, false, false, &ending);
                const long long endedAt = freeEnd.load();
                const int freesOfEnd = slowFrees.load();
                waiter.join();
                if(holder.joinable()) holder.join();
                // (the ending call freed its buffer, one free; the waiter had its turn after that free was done, alone in
                // the counts, and its makeRoom then freed its own buffer and the idle slot's: three frees in all)
                check(freesOfEnd >= 1 && turnAt.load() > 0 && turnAt.load() >= endedAt && countedAtTurn.load() == 1 && waiterMade.load() == 1 &&
                      slowFrees.load() == 3 && !idleSlot.work && x.laterDev.empty() && x.callsInFlight.load() == 0,
                      std::string("a call that waits for the others' end has its turn only once an ending call's frees are made") +
                      (held ? ", also where that call found the context's lock held and looked once more" : "") + ", and then makes its room (turn " +
                      std::to_string(turnAt.load() - endedAt) + " ms after the free ended, " + std::to_string(slowFrees.load()) + " frees, its makeRoom " +
                      std::to_string(waiterMade.load()) + ")");
            }
            // (a call that waits for the others' end and sees the ending call leave the counts, in the moment between that
            // and its letting go of the context's lock: its turn comes once that lock is free, and the room it makes
            // then frees. Here a holder of the lock takes the ending call out of the counts and keeps the lock 200 ms.
            // Back from its wait at once, the waiter found the lock held, kept its buffers for later and freed nothing)
            {
                Ctx x;
                x.writeSlots.emplace_back(new WriteSlot());
                WriteSlot &idleSlot = *x.writeSlots.back();
                idleSlot.work = 1200; idleSlot.workBytes = mb;
                slowFrees = 0;
                CallInFlight ending;
                ending.enter(x);
                std::atomic<long long> turnAt{0}, releasedAt{0};
                std::atomic<int> waiterMade{-1};
                std::thread waiter([&](){
                    CallInFlight w; w.enter(x);
                    RoomTurn rt;
                    const bool turn = rt.wait(x, 10);
                    turnAt = turn ? nowMs() : -1;
                    std::vector<uint64_t> wd{1201}, wh;
                    waiterMade = makeRoom(&slow, x, wd, wh) ? 1 : 0;
                });
                const auto t0 = std::chrono::steady_clock::now();
                while(x.callsWaiting.load() < 1 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                {
                    std::unique_lock<std::mutex> g(x.m);
                    ending.end();
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    releasedAt = nowMs();
                }
                waiter.join();
                check(turnAt.load() > 0 && turnAt.load() >= releasedAt.load() && waiterMade.load() == 1 && slowFrees.load() == 2 && !idleSlot.work &&
                      x.laterDev.empty() && x.callsInFlight.load() == 0,
                      "a call that waits for the others' end and sees one leave the counts before it lets go of the context's lock has its turn once "
                      "that lock is free, and then makes its room (turn " + std::to_string(turnAt.load() - releasedAt.load()) + " ms after the lock was let go, " +
                      std::to_string(slowFrees.load()) + " frees, its makeRoom " + std::to_string(waiterMade.load()) + ")");
            }
            // (a call that has left the counts and comes to the frees at its end again, as after an exception past them:
            // beside a call under way it frees nothing and keeps its buffers for later; with none under way it frees)
            {
                Ctx x;
                slowFrees = 0;
                CallInFlight gone, running;
                gone.enter(x); running.enter(x);
                gone.end();
                std::vector<uint64_t> gd{1103}, gh;
                freeOrKeep(&slow, x, gd, gh, false, 0, false, false, &gone);
                const bool kept = slowFrees.load() == 0 && x.laterDev.size() == 1 && x.callsInFlight.load() == 1 && !gone.countedIn(x) && running.countedIn(x);
                running.end();
                std::vector<uint64_t> gd2{1104}, gh2;
                freeOrKeep(&slow, x, gd2, gh2, false, 0, false, false, &gone);
                check(kept && slowFrees.load() == 2 && x.laterDev.empty() && x.callsInFlight.load() == 0,
                      "a call that has left the counts and comes to its end's frees again frees nothing beside a call under way, and frees with none (" +
                      std::to_string(slowFrees.load()) + " frees)");
            }
        }
        // (the parts of a write with no block: cut to half their limit at most, and its buffers left in its slots only
        // with parts no smaller than a plan for a device short of memory has)
        check(writeMinPart(16*mb, false) == 4*mb && writeMinPart(16*mb, true) == 8*mb && writeMinPart(256*mb, false) == 8*mb &&
              writeMinPart(256*mb, true) == 8*mb && writeMinPart(8*mb, false) == 2*mb && writeMinPart(8*mb, true) == 4*mb &&
              writeMinPart(1, true) == 1,
              "a zstd write with no block cuts its parts to half their limit at most (8 MiB of 16), another write to a quarter, 8 MiB at most");
        check(writeSeatParts(0, 16*mb) && writeSeatParts(16*mb, 16*mb) && writeSeatParts(16*mb, 64*mb) && !writeSeatParts(8*mb, 16*mb) &&
              !writeSeatParts(8*mb, 64*mb) && writeSeatParts(8*mb, 8*mb) && !writeSeatParts(4*mb, 8*mb),
              "a write with no block leaves its buffers in its slots with parts of 16 MiB or its limit, and not with smaller ones");
    }
    {
        Ctx stale;
        stale.stale = true;
        stale.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &ws = *stale.writeSlots.back();
        ws.stream = streamAnswering(600);
        ws.busy = true;
        setAside(&fake, stale, ws);
        check(ws.dead && !ws.lost && !ws.busy && stale.lostCount.load() == 0 && counted(stale), "a slot set aside in a context found reset is dead and not counted");
    }
    {
        Ctx c;
        c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &w0 = *c.writeSlots.back();
        w0.stream = streamAnswering(0);
        w0.busy = true;
        setAside(&fake, c, w0, streamAnswering(600));
        check(lostWorkPendingLocked(&fake, c) && w0.lost && c.lostCount.load() == 1 && counted(c), "a write slot set aside for the other slot's busy stream counts");
        w0.lostAlsoOn = streamAnswering(0);
        check(!lostWorkPendingLocked(&fake, c) && !w0.lost && !w0.lostAlsoOn && c.lostCount.load() == 0 && counted(c), "once both streams are idle it goes back to use");
    }
    // CPPTIFF_GPU_KEEP_MB: MB, fractions taken, below 0 meaning 0; unset, empty or not a number (as "1G"), 1024 MB or an
    // eighth of the memory the process may use, whichever is less
    {
        const uint64_t mb = (uint64_t)1 << 20, dflt = std::min<uint64_t>(1024*mb, memoryBudget()/8);
        check(keptPinnedCapFrom("64") == 64*mb && keptPinnedCapFrom("0.5") == mb/2 && keptPinnedCapFrom("-3") == 0 &&
              keptPinnedCapFrom("0") == 0 && keptPinnedCapFrom("1e30") == (uint64_t)1e18, "CPPTIFF_GPU_KEEP_MB's numbers");
        check(keptPinnedCapFrom("abc") == dflt && keptPinnedCapFrom("1G") == dflt && keptPinnedCapFrom("64 ") == dflt,
              "CPPTIFF_GPU_KEEP_MB that is not a number: the default (warned about once)");
        check(keptPinnedCapFrom(nullptr) == dflt && keptPinnedCapFrom("") == dflt && dflt > 0 && dflt <= 1024*mb,
              "CPPTIFF_GPU_KEEP_MB's default: " + std::to_string(dflt/mb) + " MB (memory budget " + std::to_string(memoryBudget()/mb) + " MB)");
    }
    // A context's setup (a stand-in driver table). One that finds no GPU memory (kernels or the sentinel allocation out of
    // memory) is not kept: the next call tries again. Another failure that may not recur is kept for 3 s, the calls
    // meanwhile failing at once without trying again, and then tried again by the next
    // call, which works; one that will (invalid PTX, a kernel missing) is kept for good. The module (once loaded) and the
    // sentinel allocation are let go each time. A context found reset drops its set-aside slots from both counts.
    {
        static int loads, frees, unloads, loadFails, allocs, allocFails;
        static CUresult failWith;
        static unsigned long long sentinelIdNow = 77;
        static const char* missingFn = nullptr;
        // (a driver that cannot tell a buffer's ID; and whether the contexts' lock was held as the sentinel was freed: a
        // thread that takes it, through setAlignments, did not get it within 1 s)
        static bool noIds = false, probeLock = false;
        static std::atomic<int> freedUnderLock{0}, freedFree{0};
        static Ctx alignsDone;
        alignsDone.alignsSet = true;
        static std::vector<std::thread> probes;
        Api d{};
        d.cuStreamQuery = query;
        d.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 0; return 0; };
        d.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult { *v = what == 75 ? 7 : what == 76 ? 0 : 80; return 0; };
        d.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult {
            allocs++;
            if(allocFails > 0){ allocFails--; return failWith; }
            *p = 0x5000;
            return 0;
        };
        static Api* dp = &d;
        d.cuMemFree = +[](CUdeviceptr) -> CUresult {
            frees++;
            if(probeLock){
                std::shared_ptr<std::atomic<bool>> got(new std::atomic<bool>(false));
                probes.emplace_back([got](){ setAlignments(dp, alignsDone); *got = true; });
                const auto t0 = std::chrono::steady_clock::now();
                while(!*got && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1))
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                (*got ? freedFree : freedUnderLock)++;
            }
            return 0;
        };
        d.cuPointerGetAttribute = +[](void* v, int what, CUdeviceptr) -> CUresult {
            if(noIds && what == 7) return (CUresult)1;   // (CUDA_ERROR_INVALID_VALUE)
            *(unsigned long long*)v = sentinelIdNow;
            return 0;
        };
        d.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned, int*, void**) -> CUresult {
            loads++;
            *m = (CUmodule)(uintptr_t)0x6000;
            if(loadFails > 0){ loadFails--; return failWith; }
            return 0;
        };
        d.cuModuleUnload = +[](CUmodule) -> CUresult { unloads++; return 0; };
        d.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char* name) -> CUresult {
            if(missingFn && std::string(name) == missingFn) return (CUresult)500;   // (CUDA_ERROR_NOT_FOUND)
            *f = (CUfunction)(uintptr_t)0x7000;
            return 0;
        };
        auto fails = [&](uintptr_t ctx){
            try{ context(&d, (CUcontext)ctx); } catch(const Fail&){ return true; }
            return false;
        };
        auto works = [&](uintptr_t ctx){
            try{ return context(&d, (CUcontext)ctx).ctx == (CUcontext)ctx; } catch(const Fail&){ return false; }
        };
        // (the error of a call that fails)
        auto error = [&](uintptr_t ctx){
            try{ context(&d, (CUcontext)ctx); } catch(const Fail &e){ return std::string(e.what()); }
            return std::string();
        };
        const std::string earlier = "the error of an earlier attempt to set up this GPU";
        // (out of memory: the sentinel, the kernels, then neither; the error is NoGpuMemory with what the driver says is
        // free, for the setup's text, which the calls give with the give-back words to a caller that lends, once a second)
        {
            d.cuMemGetInfo = +[](size_t* f, size_t* t) -> CUresult { *f = (size_t)3 << 20; *t = (size_t)8 << 30; return 0; };
            failWith = 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
            allocFails = loadFails = 1;
            auto short3 = [&](){
                try{ context(&d, (CUcontext)(uintptr_t)0x900); } catch(const NoGpuMemory &e){ return e.freeB == (uint64_t)3 << 20; } catch(const Fail&){}
                return false;
            };
            const bool o1 = short3(), first = allocs == 1 && loads == 0 && frees == 0, o2 = short3();
            check(o1 && first && o2 && allocs == 2 && loads == 1 && frees == 1 && unloads == 0 && works(0x900) && allocs == 3 && loads == 2,
                  "a setup out of GPU memory, at its sentinel and at its kernels, is tried again by the next call, which then works (allocations " +
                  std::to_string(allocs) + ", loads " + std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ")");
            const std::string tr = noContextText("read", (uint64_t)3 << 20, true, true), again = noContextText("write", 0, false, true),
                              words = "gives that back to the device and calls once more";
            check(tr.rfind("Not enough GPU memory for this read (3 MiB free, for its setup): cpp-tiff has made no GPU buffers of its own in this CUDA "
                           "context yet; free GPU memory", 0) == 0 && tr.find(words) != std::string::npos &&
                  again.rfind("Not enough GPU memory for this write (0 MiB free, for its setup): ", 0) == 0 && again.find(words) == std::string::npos,
                  "its error, with the give-back words for a caller that lends, once a second: \"" + tr + "\"");
            loads = frees = unloads = allocs = 0;
        }
        // (kernels that fail to load for another reason, which may not recur)
        failWith = 999;   // (CUDA_ERROR_UNKNOWN)
        loadFails = 1;
        const std::string e1 = error(0x100);
        const int loads1 = loads, frees1 = frees, unloads1 = unloads;
        const std::string e1b = error(0x100);
        check(!e1.empty() && loads1 == 1 && frees1 == 1 && unloads1 == 0 && !e1b.empty() && loads == 1 && allocs == 1,
              "kernels that failed to load: the sentinel let go, no module to unload, the next call within 3 s failing at once (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ", unloads " + std::to_string(unloads) + ")");
        check(e1.find(earlier) == std::string::npos && e1b.find(earlier) != std::string::npos && e1b.find(e1) == 0,
              "the failure the next call returns says it is an earlier attempt's, the first call's not: \"" + e1b + "\"");
        // (the sentinel allocation failed)
        loads = frees = unloads = allocs = 0;
        allocFails = 1;
        const bool s1 = fails(0x400), s1b = fails(0x400);
        check(s1 && s1b && allocs == 1 && loads == 0 && frees == 0 && unloads == 0,
              "a sentinel allocation that failed fails the setup, the next call within 3 s failing at once (allocations " +
              std::to_string(allocs) + ", loads " + std::to_string(loads) + ")");
        std::this_thread::sleep_for(std::chrono::milliseconds(3100));
        loads = frees = unloads = allocs = 0;
        const bool w1 = works(0x100), w4 = works(0x400);
        check(w1 && w4 && loads == 2 && allocs == 2 && frees == 0, "after 3 s, the next calls set both up again, and work (loads " +
              std::to_string(loads) + ")");
        // (invalid PTX)
        failWith = 218;   // (CUDA_ERROR_INVALID_PTX)
        loadFails = 1;
        loads = frees = unloads = 0;
        const std::string p1 = error(0x200), p2 = error(0x200);
        check(!p1.empty() && p1 == p2 && loads == 1 && frees == 1 && unloads == 0, "kernels that cannot be loaded (invalid PTX) are not tried again, the next call failing at once with the same error (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ")");
        // (a kernel missing from the module)
        missingFn = "ct_lzw";
        loads = frees = unloads = 0;
        const bool m1 = fails(0x500), m2 = fails(0x500);
        missingFn = nullptr;
        check(m1 && m2 && loads == 1 && unloads == 1 && frees == 1, "a kernel missing from the loaded module: the module unloaded and the sentinel let go, not tried again (loads " +
              std::to_string(loads) + ", unloads " + std::to_string(unloads) + ", sentinel frees " + std::to_string(frees) + ")");
        // (a context found reset while a slot is set aside in it: its count drops it, and the call sets up a new one)
        Ctx &c3 = context(&d, (CUcontext)(uintptr_t)0x300);
        Slot &sl = takeSlot(c3);
        sl.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY: its work still runs)
        setAside(&d, c3, sl);
        c3.freeKnown = (uint64_t)5 << 30;   // (the free memory it kept)
        const bool counted1 = c3.lostCount.load() == 1;
        sentinelIdNow = 78;   // (the sentinel's buffer is another: the context was reset)
        loads = 0;
        Ctx* fresh = nullptr;
        try{ fresh = &context(&d, (CUcontext)(uintptr_t)0x300); } catch(const Fail&){}
        check(counted1 && fresh && fresh != &c3 && c3.stale && sl.dead && !sl.lost && c3.lostCount.load() == 0 &&
              loads == 1, "a context found reset: its set-aside slot dead, the context's count 0, a new context set up");
        check(fresh && freeMemoryKnown(*fresh) == 0, "the context set up after a reset keeps no free memory: its first call asks");
        // (a driver that cannot tell a buffer's ID: the sentinel freed, after the contexts' lock, in a setup that works and
        // in one that fails)
        noIds = probeLock = true;
        frees = 0;
        Ctx* noId = nullptr;
        try{ noId = &context(&d, (CUcontext)(uintptr_t)0x600); } catch(const Fail&){}
        failWith = 2;
        loadFails = 1;
        const bool f7 = fails(0x700);
        noIds = probeLock = false;
        for(auto &t : probes) t.join();
        check(noId && !noId->sentinel && noId->unusedSentinel == 0x5000 && frees == 1 && freedFree.load() == 1 && freedUnderLock.load() == 0,
              "a driver without buffer IDs: no sentinel; its allocation kept for the context's life where the setup works, freed after the "
              "contexts' lock where it fails (" + std::to_string(frees) + " frees, " + std::to_string(freedFree.load()) + " with the lock free)");
        check(f7, "that setup failed (kernels out of memory)");
        // (releaseBuffers forgets the free memory of each context it frees: their next calls ask)
        d.cuCtxPushCurrent = +[](CUcontext) -> CUresult { return 0; };
        d.cuCtxPopCurrent = +[](CUcontext* c) -> CUresult { if(c) *c = nullptr; return 0; };
        d.cuMemGetInfo = +[](size_t* f, size_t* t) -> CUresult { *f = (size_t)3 << 30; *t = (size_t)8 << 30; return 0; };
        Ctx* c8 = nullptr;
        try{ c8 = &context(&d, (CUcontext)(uintptr_t)0x800); } catch(const Fail&){}
        const bool had = c8 && askFreeMemory(&d, *c8) == (uint64_t)3 << 30 && freeMemoryKnown(*c8) == (uint64_t)3 << 30;
        // (and the mark of a write slot whose staging had held parts as they are goes with its buffers)
        if(c8){ c8->writeSlots.emplace_back(new WriteSlot()); c8->writeSlots.back()->rawStaging = c8->writeSlots.back()->seatStaging = true; }
        releaseBuffers(&d);
        check(had && freeMemoryKnown(*c8) == 0 && c8->memOwn.load(), "releaseBuffers forgets the free memory a context kept, and notes that it let go of its own");
        check(c8 && !c8->writeSlots.empty() && !c8->writeSlots.back()->rawStaging, "releaseBuffers clears a write slot's mark of staging that held parts as they are");
        check(c8 && !c8->writeSlots.empty() && !c8->writeSlots.back()->seatStaging, "releaseBuffers clears a write slot's mark of the pair a write with no block sat in");
    }
    // The pinned buffers a read decoded on the host lets go as it ends alone (freeOrKeep with trimPinned): those of idle
    // slots that a part decoding on the host grew, above half of CPPTIFF_GPU_KEEP_MB's cap (64 MiB here) and above
    // keepUpTo (the buffer a unit that alone stages more than the read's parts may needs); not those of slots in use,
    // set aside or grown by GPU-decoded parts, nothing while another call is under way, and nothing without trimPinned
    {
        static std::vector<uintptr_t> freedHost;
        static int freedDev = 0;
        Api t{};
        t.cuMemFreeHost = +[](void* p) -> CUresult { freedHost.push_back((uintptr_t)p); return 0; };
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { freedDev++; return 0; };
        const size_t mb = (size_t)1 << 20;
        struct S { size_t bytes; bool grown, busy, lost; };
        // 0: freed (above keepUpTo and the cap too); 1: under half the cap; 2: grown by a GPU-decoded part; 3: in use; 4: set
        // aside; 5: between half the cap and the cap, at most keepUpTo (60 MiB) when that is given
        const S want[] = {{120*mb, true, false, false}, {30*mb, true, false, false}, {100*mb, false, false, false},
                          {100*mb, true, true, false}, {100*mb, true, false, true}, {60*mb, true, false, false}};
        auto make = [&](Ctx &c){
            for(size_t i = 0; i < 6; i++){
                c.slots.emplace_back(new Slot());
                Slot &sl = *c.slots.back();
                sl.host = (uint8_t*)(uintptr_t)(0x10000 + 0x100*i);
                sl.hostBytes = want[i].bytes;
                sl.hostGrown = want[i].grown;
                sl.busy = want[i].busy;
                sl.lost = want[i].lost;
            }
        };
        auto left = [&](Ctx &c){
            std::string k;
            for(auto &sl : c.slots) k += sl->host ? '1' : '0';
            return k;
        };
        auto freed = [&](){
            std::string k;
            for(size_t i = 0; i < 6; i++)
                k += std::find(freedHost.begin(), freedHost.end(), (uintptr_t)(0x10000 + 0x100*i)) != freedHost.end() ? '1' : '0';
            return k;
        };
        const bool none = callsInFlightCount() == 0;
        {
            Ctx c;
            make(c);
            std::vector<uint64_t> dev{0x9000}, host{0x20000};
            freeOrKeep(&t, c, dev, host, true, 60*mb);
            check(none && left(c) == "011111" && freed() == "100000" && freedHost.size() == 2 && freedDev == 1 && dev.empty() && host.empty(),
                  "trim with keepUpTo 60 MiB: only the idle slot grown on the host above 32 MiB and 60 MiB freed, with the call's own buffers (slots left " +
                  left(c) + ", " + std::to_string(freedHost.size()) + " pinned frees)");
            freedHost.clear();
            freedDev = 0;
            freeOrKeep(&t, c, dev, host, true);
            check(left(c) == "011110" && freed() == "000001" && freedHost.size() == 1,
                  "trim without keepUpTo: the slot of 60 MiB freed too (slots left " + left(c) + ")");
        }
        freedHost.clear();
        freedDev = 0;
        {
            Ctx c;
            make(c);
            std::vector<uint64_t> dev, host;
            freeOrKeep(&t, c, dev, host, false);
            check(left(c) == "111111" && freedHost.empty(), "no trim without trimPinned (slots left " + left(c) + ")");
            {
                CallInFlight other, self; other.enter(c); self.enter(c);
                std::vector<uint64_t> host2{0x30000};
                freeOrKeep(&t, c, dev, host2, true);
                check(left(c) == "111111" && freedHost.empty() && c.laterHost.size() == 1,
                      "no trim, and the call's buffers kept for later, while another call is under way (slots left " + left(c) + ")");
            }
            freeOrKeep(&t, c, dev, host, true);
            check(left(c) == "011110" && freed() == "100001" && freedHost.size() == 3 && c.laterHost.empty(),
                  "a call that ends alone then trims, and frees the buffers kept for later (slots left " + left(c) + ")");
        }
    }
    // The buffer a read keeps for a part of one strip or tile (soloPinnedKeep, freeOrKeep's keepUpTo): only for a unit
    // decoded on the host, alone in its part, staging more than the read's parts may, and needing no more than the
    // cap (a quarter more than its staging): then up to the whole cap, not half; nothing with a cap of 0. And
    // freeOrKeep holds any keepUpTo to the cap.
    {
        const uint64_t mb = (uint64_t)1 << 20, cap = 64*mb, part = 24*mb;
        check(soloPinnedKeep(true, 1, 40*mb, part, cap) == pinnedSizeFor(40*mb) && pinnedSizeFor(40*mb) == 50*mb,
              "a unit decoded on the host whose buffer (50 MiB) is between half the cap and the cap: kept");
        check(soloPinnedKeep(true, 1, 60*mb, part, cap) == 0, "a unit whose buffer (75 MiB) is above the cap: not kept, pinned anew each read");
        check(soloPinnedKeep(true, 1, 40*mb, part, 0) == 0 && soloPinnedKeep(true, 1, mb, 0, 0) == 0, "a cap of 0: nothing kept");
        check(soloPinnedKeep(false, 1, 40*mb, part, cap) == 0, "a big unit decoded on the GPU, alone in its part: keepUpTo stays 0");
        check(soloPinnedKeep(true, 2, 40*mb, part, cap) == 0 && soloPinnedKeep(true, 1, 20*mb, part, cap) == 0,
              "a part of several units, and a unit within the parts' limit: keepUpTo stays 0");
        static std::vector<uintptr_t> freedSolo;
        Api t{};
        t.cuMemFreeHost = +[](void* p) -> CUresult { freedSolo.push_back((uintptr_t)p); return 0; };
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        Ctx c;
        for(size_t i = 0; i < 2; i++){
            c.slots.emplace_back(new Slot());
            c.slots.back()->host = (uint8_t*)(uintptr_t)(0x40000 + 0x100*i);
            c.slots.back()->hostBytes = i ? 100*mb : 60*mb;
            c.slots.back()->hostGrown = true;
        }
        std::vector<uint64_t> dev, host;
        freeOrKeep(&t, c, dev, host, true, 200*mb);
        check(c.slots[0]->host && !c.slots[1]->host && freedSolo.size() == 1,
              "freeOrKeep holds keepUpTo (200 MiB) to the cap (64 MiB): the 60 MiB buffer kept, the 100 MiB one freed");
    }
    // Beside CUDA graph captures (no driver: stand-in answers). checkCallerStream: a stream not being captured passes; one
    // being captured (status 1) fails with a GPU error that says so, without "invalidated", and one whose capture an
    // earlier error invalidated (2) says that too; the legacy default stream beside a capture of a stream that
    // synchronizes with it (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, 906) fails with its own text; another answer (here 400)
    // and a driver without cuStreamIsCapturing pass, left to cuEventRecord; none says that work may still run, and a
    // write's says "this write"
    {
        static CUresult isResult = 0;
        static int isStatus = 0;
        Api t{};
        t.cuStreamIsCapturing = +[](CUstream, int* st) -> CUresult { *st = isStatus; return isResult; };
        auto thrown = [&](const char* what) -> std::string {
            try{ checkCallerStream(&t, nullptr, what); }
            catch(const GpuFail &e){ return e.what(); }
            catch(const std::exception &e){ return std::string("another exception: ") + e.what(); }
            return "";
        };
        auto has = [](const std::string &m, const char* w){ return m.find(w) != std::string::npos; };
        isResult = 0; isStatus = 0;
        check(thrown("read").empty(), "checkCallerStream: a stream not being captured passes");
        isStatus = 1;
        std::string m = thrown("read");
        check(isGpuText(m) && has(m, "the stream given to this read is being captured into a CUDA graph") && !has(m, "invalidated") && !saysWorkMayRun(m),
              "checkCallerStream: a stream being captured fails with a GPU error that says so (" + m.substr(0, 90) + "...)");
        isStatus = 2;
        m = thrown("read");
        check(isGpuText(m) && has(m, "is being captured into a CUDA graph") && has(m, "a capture that an earlier error has invalidated") && !saysWorkMayRun(m),
              "checkCallerStream: a capture an earlier error invalidated says so");
        isResult = 906; isStatus = 0;
        m = thrown("read");
        check(isGpuText(m) && has(m, "this read was given the legacy default stream") && !saysWorkMayRun(m),
              "checkCallerStream: the legacy default stream beside a capture of a blocking stream fails with its own text");
        m = thrown("write");
        check(isGpuText(m) && has(m, "this write was given the legacy default stream") && has(m, "give the write a non-blocking stream") && !saysWorkMayRun(m),
              "checkCallerStream: a write's text says write");
        isResult = 0; isStatus = 1;
        m = thrown("write");
        check(has(m, "the stream given to this write is being captured") && !saysWorkMayRun(m), "checkCallerStream: a write given a stream being captured");
        isResult = 400; isStatus = 1;
        check(thrown("read").empty(), "checkCallerStream: another answer of cuStreamIsCapturing is left to cuEventRecord");
        t.cuStreamIsCapturing = nullptr;
        check(thrown("read").empty(), "checkCallerStream: a driver without cuStreamIsCapturing changes nothing");
    }
    // CaptureRelaxed: the thread's mode relaxed (2) for the object's life and its starting mode (0 global, 1 thread-local,
    // 2 relaxed) after; an exchange that fails is not undone by the destructor; a null Api and a driver without the
    // function make no call
    {
        static int threadMode = 0, calls = 0;
        static bool failing = false;
        Api t{};
        t.cuThreadExchangeStreamCaptureMode = +[](int* m) -> CUresult {
            calls++;
            if(failing) return 1;
            std::swap(*m, threadMode);
            return 0;
        };
        for(const int start : {0, 1, 2}){
            threadMode = start;
            int inside = -1;
            {
                const CaptureRelaxed relaxed(&t);
                inside = threadMode;
            }
            check(inside == 2 && threadMode == start, "CaptureRelaxed from mode " + std::to_string(start) + ": relaxed (2) inside, " +
                  std::to_string(start) + " after (" + std::to_string(inside) + ", " + std::to_string(threadMode) + ")");
        }
        failing = true;
        calls = 0;
        threadMode = 0;
        { const CaptureRelaxed relaxed(&t); }
        check(calls == 1 && threadMode == 0, "CaptureRelaxed: an exchange that failed is not called again by the destructor (" + std::to_string(calls) + " calls)");
        failing = false;
        calls = 0;
        { const CaptureRelaxed relaxed(nullptr); }
        Api none{};
        { const CaptureRelaxed relaxed(&none); }
        check(calls == 0, "CaptureRelaxed: a null Api and a driver without cuThreadExchangeStreamCaptureMode make no call");
    }
    // The text of a wait that failed before the call had queued work of its own (work false): it says that nothing of
    // the call touches the memory, not that work may still run, so that the error the call returns keeps its GPU prefix
    // and does not say so either; with work it does
    {
        const std::string r0 = unconfirmedText("read", "operation not permitted when stream is capturing", false);
        const std::string w0 = unconfirmedText("write", "x", false), r1 = unconfirmedText("read", "x");
        const std::string e0 = gpuCallError("The file x could not be read", r0, true, "read");
        const std::string e1 = gpuCallError("The file x could not be read", r1, true, "read");
        check(r0.find("could not confirm that the streams of this read are idle (operation not permitted when stream is capturing); it had queued "
                      "no GPU work, so nothing of it writes into out") == 0 && !saysWorkMayRun(r0) &&
              w0.find("it had queued no GPU work, so nothing of it reads the data") != std::string::npos && !saysWorkMayRun(w0),
              "unconfirmedText without work of the call's own: says nothing of it writes into out (reads the data), not that work may run");
        check(isGpuText(e0) && !saysWorkMayRun(e0) && e0.find(": The file x could not be read") != std::string::npos,
              "gpuCallError with that text: a GPU error, the error kept after it, work not said to run (" + e0.substr(0, 60) + "...)");
        check(saysWorkMayRun(r1) && isGpuText(e1) && saysWorkMayRun(e1), "unconfirmedText with work, and gpuCallError with it: work may still run");
    }
    // When a call's end asks the free memory again (freeOrKeep's changed, a stand-in cuMemGetInfo, the order of the frees
    // and the query logged): a call that allocated and frees nothing asks once and keeps the answer; one that neither
    // allocated nor frees anything asks nothing; one that frees asks once, after its frees; one that allocated while
    // another call is under way (its buffers kept for later) still asks once, and the call that ends alone and frees them
    // asks after its frees; one that allocated while a slot of its context is set aside asks nothing and forgets the
    // figure, and one beside a slot set aside in another context frees and asks as usual. (The
    // checks above, whose tables have no cuMemGetInfo, pass as before.)
    {
        static std::string order;
        static size_t freeNow = 0;
        Api t{};
        t.cuStreamQuery = query;
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { order += 'd'; return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { order += 'h'; return 0; };
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { order += 'q'; *f = freeNow; *tot = (size_t)16 << 30; return 0; };
        Ctx c;
        std::vector<uint64_t> dev, host;
        freeNow = (size_t)7 << 30;
        freeOrKeep(&t, c, dev, host, false, 0, true);
        check(order == "q" && freeMemoryKnown(c) == (uint64_t)7 << 30, "a call that allocated and frees nothing asks once as it ends, and keeps the answer (" + order + ")");
        order.clear();
        freeNow = (size_t)6 << 30;
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(order.empty() && freeMemoryKnown(c) == (uint64_t)7 << 30, "a call that neither allocated nor frees anything asks nothing (" + order + ")");
        dev = {0x9000};
        host = {0x20000};
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(order == "dhq" && freeMemoryKnown(c) == (uint64_t)6 << 30, "a call that frees asks once, after its frees (" + order + ")");
        order.clear();
        host = {0x20000};
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(order == "h" && freeMemoryKnown(c) == (uint64_t)6 << 30, "a call that frees pinned memory alone asks nothing, and the figure stays (" + order + ")");
        order.clear();
        // (idle and read: one that was short of GPU memory)
        dev = {0x9200};
        freeOrKeep(&t, c, dev, host, false, 0, true, true, nullptr, true);
        check(order == "d" && !freeMemoryKnown(c), "a read short of memory asks nothing as it ends, and forgets the figure: the next asks before it makes any buffer (" + order + ")");
        order.clear();
        askFreeMemory(&t, c);
        order.clear();
        {
            CallInFlight other, self; other.enter(c); self.enter(c);
            dev = {0x9100};
            freeOrKeep(&t, c, dev, host, false, 0, true);
            check(order == "q" && c.laterDev.size() == 1, "a call that allocated while another is under way keeps its buffers for later and asks once (" + order + ")");
        }
        order.clear();
        freeOrKeep(&t, c, dev, host, false, 0, false);
        check(order == "dq" && c.laterDev.empty(), "the call that then ends alone frees them and asks after its frees (" + order + ")");
        Ctx elsewhere;
        elsewhere.slots.emplace_back(new Slot());
        Slot &sl = *elsewhere.slots.back();
        sl.stream = streamAnswering(600);
        sl.busy = true;
        setAside(&t, elsewhere, sl);
        order.clear();
        dev = {0x9200};
        freeNow = (size_t)5 << 30;
        freeOrKeep(&t, c, dev, host, false, 0, true);
        check(order == "dq" && freeMemoryKnown(c) == (uint64_t)5 << 30 && elsewhere.lostCount.load() == 1 && c.laterDev.empty(),
              "L2 a call that ends alone while a slot is set aside in another context frees and asks as usual (" + order + ")");
        // (a slot of its own context set aside: kept for later, the figure forgotten)
        c.slots.emplace_back(new Slot());
        Slot &own = *c.slots.back();
        own.stream = streamAnswering(600);
        own.busy = true;
        setAside(&t, c, own);
        order.clear();
        dev = {0x9300};
        freeOrKeep(&t, c, dev, host, false, 0, true);
        check(order.empty() && freeMemoryKnown(c) == 0 && c.lostCount.load() == 1 && c.laterDev.size() == 1,
              "a call that allocated while a slot of its context is set aside asks nothing and forgets the figure (" + order + ")");
        own.stream = streamAnswering(0);
        sl.stream = streamAnswering(0);
        lostWorkPendingLocked(&t, c);
        lostWorkPendingLocked(&t, elsewhere);
        c.laterDev.clear();
        check(c.lostCount.load() == 0 && elsewhere.lostCount.load() == 0, "(those slots back to use)");
    }
    // A call that ends alone, allocated nothing and frees what others left adds what it freed to the free memory kept, and
    // does not ask the driver (freeOrKeep, givenBack), where the driver says the buffers' sizes: not where it does not, where
    // no figure is kept, where the call allocated, nor where a slot is set aside
    {
        static std::string order;
        static CUresult sizeResult = 0;
        const uint64_t mb = (uint64_t)1 << 20, gb = (uint64_t)1 << 30;
        Api t{};
        t.cuStreamQuery = query;
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { order += 'd'; return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { order += 'h'; return 0; };
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { order += 'q'; *f = (size_t)9 << 30; *tot = (size_t)16 << 30; return 0; };
        // (sizes by address: 0x5000 5000 bytes, 0x6000 3 MiB, others 4 MiB; each asked before any free)
        t.cuMemGetAddressRange = +[](CUdeviceptr* at, size_t* n, CUdeviceptr p) -> CUresult {
            order += 's';
            *at = p;
            *n = p == 0x5000 ? 5000 : p == 0x6000 ? (size_t)3 << 20 : (size_t)4 << 20;
            return sizeResult;
        };
        auto endsAlone = [&](Ctx &c, std::vector<uint64_t> dev, std::vector<uint64_t> host, bool changed){
            order.clear();
            CallInFlight self;
            self.enter(c);
            freeOrKeep(&t, c, dev, host, false, 0, changed, false, &self);
            return c.freeKnown.load();
        };
        Ctx c;
        c.freeKnown = 2*gb;
        const uint64_t a1 = endsAlone(c, {0x5000, 0x6000}, {}, false);
        const std::string o1 = order;
        check(a1 == 2*gb + 6*mb && o1 == "ssdd", "F1 a call that ends alone and only frees adds what it freed to the free memory kept, each buffer to 2 MiB, and asks nothing (" + o1 + ", " + std::to_string((a1 - 2*gb)/mb) + " MiB)");
        // (what another call kept for later, and pinned memory)
        c.freeKnown = 2*gb;
        c.laterDev = {0x7000};
        c.laterHost = {0x20000};
        const uint64_t a2 = endsAlone(c, {}, {}, false);
        check(a2 == 2*gb + 6*mb && order == "sdh", "F1 also where another call kept them for later, 2 MiB for a pinned buffer (" + order + ")");
        c.freeKnown = 2*gb;
        const uint64_t a3 = endsAlone(c, {0x5000}, {}, true);
        const std::string o3 = order;
        c.freeKnown = 0;
        const uint64_t a4 = endsAlone(c, {0x5000}, {}, false);
        const std::string o4 = order;
        c.freeKnown = 2*gb;
        sizeResult = 1;
        const uint64_t a5 = endsAlone(c, {0x5000}, {}, false);
        const std::string o5 = order;
        sizeResult = 0;
        t.cuMemGetAddressRange = nullptr;
        c.freeKnown = 2*gb;
        const uint64_t a6 = endsAlone(c, {0x5000}, {}, false);
        check(a3 == 9*gb && o3 == "dq" && a4 == 9*gb && o4 == "sdq" && a5 == 9*gb && o5 == "sdq" && a6 == 9*gb && order == "dq",
              "F2 it asks where the call allocated (and there not the buffers' sizes, which it has no use for), where no figure is kept, and where the driver does not say a size (" + o3 + ", " + o4 + ", " + o5 + ", " + order + ")");
        // (another call's query sees the frees before they are added: counted twice, the figure is too high, and a
        // reservation that it would hold and the device does not asks the driver and is refused)
        static Ctx* asker = nullptr;
        t.cuMemGetAddressRange = +[](CUdeviceptr* at, size_t* n, CUdeviceptr p) -> CUresult { *at = p; *n = (size_t)4 << 20; return 0; };
        t.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { order += 'a'; *p = 0x9000; return 0; };
        t.cuMemFree = +[](CUdeviceptr) -> CUresult {
            order += 'd';
            Api other{};
            other.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)3 << 30; *tot = (size_t)16 << 30; return 0; };
            askFreeMemory(&other, *asker);
            return 0;
        };
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { order += 'q'; *f = (size_t)3 << 30; *tot = (size_t)16 << 30; return 0; };
        asker = &c;
        c.freeKnown = 2*gb;
        const uint64_t twice = endsAlone(c, {0x7000}, {}, false);
        order.clear();
        CUdeviceptr w4 = 0;
        size_t have4 = 0;
        const Want want4[1] = {{&w4, &have4, (size_t)(3*gb + 2*mb), (size_t)(3*gb + 2*mb)}};
        bool exact4 = false, idle4 = false, refused4 = false;
        FreeCount fc4;
        std::vector<uint64_t> dev4, host4;
        try{ reserveDevice(&t, c, want4, 1, false, exact4, fc4, dev4, host4, idle4); }
        catch(const NoGpuMemory &){ refused4 = true; }
        check(twice == 3*gb + 4*mb && refused4 && order == "q" && c.freeKnown.load() == 3*gb,
              "F4 frees counted twice, as another call's query saw them first, leave the figure too high; a reservation asks the driver, is refused what the device lacks, and the figure is right again (" + order + ")");
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { order += 'd'; return 0; };
        // (another call still under way: nothing freed, asked or added)
        c.freeKnown = 2*gb;
        {
            CallInFlight other;
            other.enter(c);
            const uint64_t a7 = endsAlone(c, {0x5000}, {}, false);
            check(a7 == 2*gb && order.empty() && c.laterDev.size() == 1, "F3 beside another call it frees and adds nothing (" + order + ")");
        }
        c.laterDev.clear();
    }
    // growDeviceLater and growPinnedLater say whether they allocated; growDeviceLater given failed keeps a failed
    // cuMemAlloc's error there, throwing nothing, and throws GpuFail without it; either way a failed allocation leaves the
    // buffer as it was and puts nothing in later (the old buffer goes there only once the new one is made); marked (a
    // context marked "cannot tell"): the buffer grows to at least twice its size
    {
        static CUresult allocResult = 0;
        static int allocs = 0;
        Api t{};
        t.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { allocs++; if(allocResult) return allocResult; *p = 0xA000; return 0; };
        t.cuMemHostAlloc = +[](void** p, size_t, unsigned) -> CUresult { *p = (void*)(uintptr_t)0xB000; return 0; };
        const size_t mb = (size_t)1 << 20;
        CUdeviceptr p = 0x7000;
        size_t have = 4*mb;
        std::vector<uint64_t> later;
        const bool g0 = growDeviceLater(&t, p, have, 2*mb, later);
        const bool g1 = growDeviceLater(&t, p, have, 8*mb, later);
        uint8_t* hp = nullptr;
        size_t hhave = 0;
        std::vector<uint64_t> hlater;
        const bool h1 = growPinnedLater(&t, hp, hhave, mb, hlater), h0 = growPinnedLater(&t, hp, hhave, mb, hlater);
        check(!g0 && g1 && p == 0xA000 && have == 10*mb && later.size() == 1 && later[0] == 0x7000 && allocs == 1 && h1 && !h0,
              "growDeviceLater and growPinnedLater return false for a buffer big enough, true when they allocated");
        allocResult = 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
        bool threw = false;
        try{ growDeviceLater(&t, p, have, 64*mb, later); } catch(const GpuFail&){ threw = true; }
        check(threw && p == 0xA000 && have == 10*mb && later.size() == 1,
              "growDeviceLater without failed: a failed cuMemAlloc throws GpuFail, the buffer and later as they were");
        p = 0x7100;
        have = 4*mb;
        later.clear();
        CUresult r = 0;
        bool grew = false;
        threw = false;
        try{ grew = growDeviceLater(&t, p, have, 64*mb, later, &r); } catch(...){ threw = true; }
        check(!threw && grew && r == 2 && p == 0x7100 && have == 4*mb && later.empty(),
              "growDeviceLater with failed: the error kept (2), nothing thrown, the buffer and later as they were");
        allocResult = 0;
        later.clear();
        const bool gm = growDeviceLater(&t, p, have, 5*mb, later, nullptr, false, true);
        uint8_t* mp = reinterpret_cast<uint8_t*>((uintptr_t)0xC000);
        size_t mhave = 8*mb;
        std::vector<uint64_t> mlater;
        const bool hm = growPinnedLater(&t, mp, mhave, 9*mb, mlater, 0, true);
        check(gm && have == 8*mb && later.size() == 1 && later[0] == 0x7100 && hm && mhave == 16*mb && mlater.size() == 1,
              "marked: growDeviceLater grows 4 MiB to " + std::to_string(have/mb) + " MiB for 5, growPinnedLater 8 MiB to " +
              std::to_string(mhave/mb) + " MiB for 9 (twice the size, at least), the old ones in later");
        // reserveDevice: a cuMemAlloc that fails for want of memory, the driver's free figure having room, throws
        // NoGpuMemory and leaves the slot's buffer as it was, nothing in dev; in a context marked "cannot tell" a buffer
        // grows to at least twice its size (4 MiB to 8 MiB for 5 MiB, also with exact set)
        {
            static bool failAlloc = false;
            Api u = t;
            u.cuMemGetInfo = +[](size_t* f, size_t* tt) -> CUresult { *f = (size_t)1 << 34; *tt = (size_t)1 << 35; return 0; };
            u.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult { if(failAlloc) return (CUresult)2; *q = 0xD000; return 0; };
            Ctx rc;
            CUdeviceptr rp = 0x9000;
            size_t rhave = mb;
            const Want rw{&rp, &rhave, 4*mb, 5*mb};
            bool exact = false, freedIdle = false;
            FreeCount fc;
            std::vector<uint64_t> rdev, rhost;
            failAlloc = true;
            bool threwR = false;
            try{ reserveDevice(&u, rc, &rw, 1, false, exact, fc, rdev, rhost, freedIdle); } catch(const NoGpuMemory&){ threwR = true; }
            const bool kept = threwR && rp == 0x9000 && rhave == mb && rdev.empty();
            failAlloc = false;
            rc.cannotTell = true;
            rhave = 4*mb;
            const Want mw{&rp, &rhave, 5*mb, 5*mb};
            exact = true;
            reserveDevice(&u, rc, &mw, 1, true, exact, fc, rdev, rhost, freedIdle);
            const bool twice = rp == 0xD000 && rhave == 8*mb && rdev.size() == 1 && rdev[0] == 0x9000;
            check(kept && twice, std::string("reserveDevice: a failed allocation leaves the slot as it was (") + (kept ? "yes" : "NO") +
                  "); marked, 4 MiB grows to " + std::to_string(rhave/mb) + " MiB for 5 MiB with exact set and tight, the old one in dev");
            // (spare: bytes that must stay free beside the buffers. With 100 MiB free a buffer that needs 80 (90 at ease) is
            // made exactly with 16 MiB of spare (80 + 16 fit, 90 + 16 do not), and of 90 with none; with 95 MiB free it
            // throws NoGpuMemory for 96 MiB before any allocation with the spare, and is made with none; and with the
            // spare the driver is asked although the call's own count says the buffer fits)
            {
                static size_t freeS = 0, lastS = 0;
                static int allocsS = 0, asksS = 0;
                Api sv = u;
                sv.cuMemGetInfo = +[](size_t* f, size_t* tt) -> CUresult { asksS++; *f = freeS; *tt = (size_t)1 << 35; return 0; };
                sv.cuMemAlloc = +[](CUdeviceptr* q, size_t nb) -> CUresult { allocsS++; lastS = nb; *q = 0xC000; return 0; };
                Ctx sc;
                std::vector<uint64_t> sdev, shost;
                bool sFreed = false;
                auto one = [&](size_t freeNow, uint64_t spare, bool known, uint64_t &thrown, size_t &made, bool &ex, int &asked){
                    CUdeviceptr sp = 0;
                    size_t shave = 0;
                    const Want sw{&sp, &shave, 80*mb, 90*mb};
                    FreeCount sfc;
                    sfc.known = known;
                    sfc.bytes = (uint64_t)1 << 34;
                    freeS = freeNow; allocsS = 0; asksS = 0; lastS = 0; ex = false; thrown = 0;
                    try{ reserveDevice(&sv, sc, &sw, 1, false, ex, sfc, sdev, shost, sFreed, 0, spare); } catch(const NoGpuMemory &e){ thrown = e.need; }
                    made = allocsS ? lastS : 0;
                    asked = asksS;
                };
                uint64_t t1, t2, t3, t4, t5; size_t m1, m2, m3, m4, m5; bool e1, e2, e3, e4, e5; int q1, q2, q3, q4, q5;
                one(100*mb, 16*mb, false, t1, m1, e1, q1);
                one(100*mb, 0, false, t2, m2, e2, q2);
                one(95*mb, 16*mb, false, t3, m3, e3, q3);
                one(95*mb, 0, false, t4, m4, e4, q4);
                one(200*mb, 16*mb, true, t5, m5, e5, q5);
                check(!t1 && m1 == 80*mb && e1 && !t2 && m2 == 90*mb && !e2 && t3 == 96*mb && m3 == 0 && !t4 && m4 == 90*mb && !t5 && m5 == 90*mb && q5 == 1,
                      "reserveDevice's spare: 80 MiB (90 at ease) with 100 MiB free is made of " + std::to_string(m1/mb) + " MiB with 16 MiB of spare and of " +
                      std::to_string(m2/mb) + " with none; with 95 MiB free it throws for " + std::to_string(t3/mb) + " MiB with the spare (" +
                      std::to_string(m3/mb) + " made) and is made of " + std::to_string(m4/mb) + " with none; with the spare the driver is asked " +
                      std::to_string(q5) + " time where the call's count says it fits");
            }
            // (marked: the free-memory check counts what the growth asks for, twice the size: with 6 MiB free a 4 MiB buffer
            // that needs 5 throws NoGpuMemory for 8 MiB before any allocation, the slot as it was)
            static int allocsM = 0;
            static size_t freeM = 0;
            Api v = u;
            v.cuMemGetInfo = +[](size_t* f, size_t* tt) -> CUresult { *f = freeM; *tt = (size_t)1 << 35; return 0; };
            v.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult { allocsM++; *q = 0xE000; return 0; };
            freeM = 6*mb;
            rp = 0xF000;
            rhave = 4*mb;
            const Want nw{&rp, &rhave, 5*mb, 5*mb};
            FreeCount fc2;
            uint64_t thrownNeed = 0;
            try{ reserveDevice(&v, rc, &nw, 1, false, exact, fc2, rdev, rhost, freedIdle); } catch(const NoGpuMemory &e){ thrownNeed = e.need; }
            check(thrownNeed == 8*mb && allocsM == 0 && rp == 0xF000 && rhave == 4*mb,
                  "reserveDevice, marked: with 6 MiB free a 4 MiB buffer needing 5 throws NoGpuMemory for " + std::to_string(thrownNeed/mb) +
                  " MiB (the doubled size), " + std::to_string(allocsM) + " allocations made, the slot as it was");
            // (marked, a buffer far smaller than the need (1 MiB for 512): with 600 MiB free, room for the exact need but
            // not its quarter (640 MiB), it is made exactly, as where nothing is marked, and exact is set)
            freeM = 600*mb;
            allocsM = 0;
            rp = 0xF100;
            rhave = mb;
            const Want ew{&rp, &rhave, 512*mb, 640*mb};
            FreeCount fc3;
            bool exactE = false, threwE = false;
            try{ reserveDevice(&v, rc, &ew, 1, false, exactE, fc3, rdev, rhost, freedIdle); } catch(const NoGpuMemory &e){ threwE = true; thrownNeed = e.need; }
            check(!threwE && exactE && allocsM == 1 && rp == 0xE000 && rhave == grownBytes(512*mb, true),
                  "reserveDevice, marked: a 1 MiB buffer needing 512 with 600 MiB free is made exactly (" + std::to_string(rhave/mb) + " MiB" +
                  (threwE ? ", NoGpuMemory for " + std::to_string(thrownNeed/mb) + " MiB" : "") + ")");
            // (the old buffer's room in dev made before the allocation: at the cuMemAlloc dev has a free place)
            static std::vector<uint64_t>* watched = nullptr;
            static bool roomAtAlloc = false;
            Api w2 = v;
            w2.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult {
                roomAtAlloc = watched && watched->capacity() > watched->size(); *q = 0xE100; return 0; };
            freeM = (size_t)1 << 34;
            std::vector<uint64_t> tdev(4, 1);
            tdev.shrink_to_fit();
            watched = &tdev;
            rp = 0xF200;
            rhave = mb;
            const Want tw{&rp, &rhave, 4*mb, 5*mb};
            FreeCount fc4;
            bool exactT = false;
            reserveDevice(&w2, rc, &tw, 1, false, exactT, fc4, tdev, rhost, freedIdle);
            const bool roomR = roomAtAlloc;
            std::vector<uint64_t> tlater(4, 1);
            tlater.shrink_to_fit();
            watched = &tlater;
            roomAtAlloc = false;
            CUdeviceptr gp = 0xF300;
            size_t ghave = mb;
            growDeviceLater(&w2, gp, ghave, 4*mb, tlater);
            const bool roomG = roomAtAlloc;
            watched = nullptr;
            check(roomR && roomG && tdev.size() == 5 && tlater.size() == 5,
                  std::string("reserveDevice and growDeviceLater make the old buffer's room in their list before the allocation (") +
                  (roomR ? "yes" : "NO") + ", " + (roomG ? "yes" : "NO") + ")");
        }
        // (marked growDeviceLater with exact: max(the exact size, twice the buffer), 1 MiB to 5 MiB for 5)
        {
            static int allocsX = 0;
            Api x = t;
            x.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult { allocsX++; *q = 0xA100; return 0; };
            CUdeviceptr xp = 0x7200;
            size_t xhave = mb;
            std::vector<uint64_t> xlater;
            growDeviceLater(&x, xp, xhave, 5*mb, xlater, nullptr, true, true);
            check(allocsX == 1 && xhave == grownBytes(5*mb, true) && xlater.size() == 1,
                  "marked: growDeviceLater with exact grows 1 MiB to " + std::to_string(xhave) + " bytes for 5 MiB (exact " +
                  std::to_string(grownBytes(5*mb, true)) + ")");
        }
        allocResult = 0;
    }
    // dropDevice where host memory runs out (operator new failing): the list's room made before anything moves, so that
    // a std::bad_alloc leaves the slot as it was, each buffer with its size; a list with room for one more, whose second
    // push would reallocate, left 1.9.1's loop with a buffer gone and its size kept (a later call then used address 0)
    {
        auto slotFull = [](Slot &s){
            s.comp = 0x100; s.dec = 0x200; s.temp = 0x300; s.work = 0x400;
            s.compBytes = 1; s.decBytes = 2; s.tempBytes = 3; s.workBytes = 4;
        };
        Slot s;
        slotFull(s);
        std::vector<uint64_t> d;
        d.reserve(2);
        d.resize(d.capacity() - 1, 9);
        const size_t before = d.size();
        bool threw = false;
        failIn = 0;
        try{ dropDevice(s, d); } catch(const std::bad_alloc&){ threw = true; }
        failIn = -1;
        const bool same = s.comp == 0x100 && s.dec == 0x200 && s.temp == 0x300 && s.work == 0x400 && s.compBytes == 1 &&
                          s.decBytes == 2 && s.tempBytes == 3 && s.workBytes == 4 && d.size() == before;
        const bool paired = (!s.comp == !s.compBytes) && (!s.dec == !s.decBytes) && (!s.temp == !s.tempBytes) && (!s.work == !s.workBytes);
        WriteSlot w;
        w.in = 0x500; w.out = 0x600; w.temp = 0x700; w.work = 0x800; w.packed = 0x900;
        w.inBytes = 5; w.outBytes = 6; w.tempBytes = 7; w.workBytes = 8; w.packedBytes = 9;
        std::vector<uint64_t> e;
        e.reserve(2);
        e.resize(e.capacity() - 1, 9);
        const size_t beforeW = e.size();
        bool threwW = false;
        failIn = 0;
        try{ dropDevice(w, e); } catch(const std::bad_alloc&){ threwW = true; }
        failIn = -1;
        const bool sameW = w.in == 0x500 && w.out == 0x600 && w.temp == 0x700 && w.work == 0x800 && w.packed == 0x900 &&
                           w.inBytes == 5 && w.outBytes == 6 && w.tempBytes == 7 && w.workBytes == 8 && w.packedBytes == 9 && e.size() == beforeW;
        const bool pairedW = (!w.in == !w.inBytes) && (!w.out == !w.outBytes) && (!w.temp == !w.tempBytes) && (!w.work == !w.workBytes) &&
                             (!w.packed == !w.packedBytes);
        check(threw && same && paired && threwW && sameW && pairedW,
              std::string("dropDevice with host memory run out: the read slot ") + (same ? "as it was" : paired ? "CHANGED" : "with a size and NO BUFFER") +
              ", the write slot " + (sameW ? "as it was" : pairedW ? "CHANGED" : "with a size and NO BUFFER") + (threw && threwW ? "" : " (NOTHING THROWN)"));
        dropDevice(s, d);
        dropDevice(w, e);
        check(!s.comp && !s.dec && !s.temp && !s.work && !s.compBytes && !s.decBytes && !s.tempBytes && !s.workBytes && d.size() == before + 4 &&
              !w.in && !w.out && !w.temp && !w.work && !w.packed && !w.inBytes && !w.outBytes && !w.tempBytes && !w.workBytes && !w.packedBytes &&
              e.size() == beforeW + 5, "dropDevice with host memory: every buffer in the list, the slots empty");
    }
    // freeOrKeep keeping a call's buffers in its context (another call under way) where host memory runs out at the
    // second list's move: each list moved whole or not at all, so that no buffer is in two lists (1.9.1's two inserts
    // then two clears left the call's GPU buffers in both its list and the context's, to be freed twice)
    {
        Api t{};
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        Ctx c;
        c.callsInFlight = 2;
        c.laterDev.reserve(16);
        c.laterHost.assign(1, 0xB100);
        c.laterHost.shrink_to_fit();
        std::vector<uint64_t> dev{0xA200, 0xA300}, host{0xB200};
        bool threw = false;
        (void)keptPinnedCap();   // (its first read, which asks the system, made before allocations fail)
        failIn = 0;
        try{ freeOrKeep(&t, c, dev, host, false); } catch(const std::bad_alloc&){ threw = true; }
        failIn = -1;
        auto inBoth = [](const std::vector<uint64_t> &x, const std::vector<uint64_t> &y){
            int n = 0;
            for(uint64_t v : x) for(uint64_t w : y) n += v == w;
            return n;
        };
        const int twice = inBoth(dev, c.laterDev) + inBoth(host, c.laterHost);
        const size_t listed = dev.size() + c.laterDev.size() + host.size() + c.laterHost.size();
        check(threw && twice == 0 && listed == 4,
              "freeOrKeep with host memory run out at the second move: " + std::to_string(twice) + " buffers in two lists, " +
              std::to_string(listed) + " entries in all (4)" + (threw ? "" : " (NOTHING THROWN)"));
        c.callsInFlight = 0;
        // (the branch that frees, no other call under way: the context's lists moved into the call's, where host memory
        // runs out at the second move; the first list moved whole and cleared, the second not moved: 1.9.1's two inserts
        // then two clears left the context's GPU buffers in both lists)
        {
            Ctx f;
            f.laterDev = {0xC100, 0xC200};
            f.laterHost.assign(1, 0xD100);
            std::vector<uint64_t> fdev, fhost{0xD200};
            fdev.reserve(16);
            fhost.shrink_to_fit();
            bool threwF = false;
            failIn = 0;
            try{ freeOrKeep(&t, f, fdev, fhost, false); } catch(const std::bad_alloc&){ threwF = true; }
            failIn = -1;
            const int twiceF = inBoth(fdev, f.laterDev) + inBoth(fhost, f.laterHost);
            const size_t listedF = fdev.size() + f.laterDev.size() + fhost.size() + f.laterHost.size();
            check(threwF && f.laterDev.empty() && twiceF == 0 && listedF == 4,
                  "freeOrKeep's freeing branch with host memory run out at the second move: the context's GPU list " +
                  std::string(f.laterDev.empty() ? "empty" : "NOT EMPTY") + ", " + std::to_string(twiceF) + " buffers in two lists, " +
                  std::to_string(listedF) + " entries in all (4)" + (threwF ? "" : " (NOTHING THROWN)"));
        }
        // (the branch taken when the context's lock is held by another thread: the call's buffers kept in the context
        // once it has the lock, where host memory runs out at the second move)
        {
            Ctx h;
            h.laterDev.reserve(16);
            h.laterHost.assign(1, 0xF100);
            h.laterHost.shrink_to_fit();
            std::vector<uint64_t> hdev{0xE100, 0xE200}, hhost{0xF200};
            std::atomic<int> phase{0};
            std::thread holder([&](){
                std::lock_guard<std::mutex> lk(h.m);
                phase = 1;
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            });
            while(phase.load() != 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            bool threwH = false;
            failIn = 0;
            try{ freeOrKeep(&t, h, hdev, hhost, false); } catch(const std::bad_alloc&){ threwH = true; }
            failIn = -1;
            holder.join();
            const int twiceH = inBoth(hdev, h.laterDev) + inBoth(hhost, h.laterHost);
            const size_t listedH = hdev.size() + h.laterDev.size() + hhost.size() + h.laterHost.size();
            // (the call's GPU list moved into the context's: only this branch does that, so that a main thread held up
            // past the holder's 300 ms, which then takes the freeing branch, fails here rather than passing unchecked)
            check(threwH && twiceH == 0 && listedH == 4 && h.laterDev.size() == 2,
                  "freeOrKeep with the context's lock held elsewhere and host memory run out at the second move: " +
                  std::to_string(twiceH) + " buffers in two lists, " + std::to_string(listedH) + " entries in all (4), " +
                  std::to_string(h.laterDev.size()) + " in the context's GPU list (2)" + (threwH ? "" : " (NOTHING THROWN)"));
        }
    }
    // The parts' limits (readPartLimit, writePartLimit) against 1.9.1's expressions, typed out here, over a grid of
    // multiprocessors, unit or strip sizes and free memory (0: none known)
    {
        const uint64_t K = 1024, M = K*K, G = K*M;
        auto read191 = [](uint64_t codecBytes, uint64_t codecUnits, int sms, uint64_t freeMem){
            uint64_t partMax = (uint64_t)256 << 20;
            if(codecUnits) partMax = std::max<uint64_t>(partMax, 4*(uint64_t)std::max(1, sms)*(codecBytes/codecUnits));
            partMax = std::min<uint64_t>(partMax, (uint64_t)1 << 30);
            if(freeMem) partMax = std::min<uint64_t>(partMax, std::max<uint64_t>(freeMem/8, (uint64_t)64 << 20));
            return partMax;
        };
        auto write191 = [](bool onGpu, int sms, uint64_t maxStrip, uint64_t freeMem){
            uint64_t partMax = (uint64_t)256 << 20;
            if(onGpu) partMax = std::min<uint64_t>((uint64_t)2 << 30, std::max<uint64_t>(partMax, 6*(uint64_t)std::max(1, sms)*maxStrip));
            if(freeMem) partMax = std::min<uint64_t>(partMax, std::max<uint64_t>(freeMem/24, (uint64_t)16 << 20));
            return partMax;
        };
        int n = 0, bad = 0;
        for(int sms : {0, 1, 80, 108, 148})
            for(uint64_t unit : {(uint64_t)0, 64*K, 2*M, 64*M})
                for(uint64_t fr : {(uint64_t)0, 100*M, 512*M - 1, 512*M, 2*G, 8*G, 11*G + G/2, 80*G}){
                    for(uint64_t units : {(uint64_t)0, (uint64_t)1, (uint64_t)7, (uint64_t)1000}){
                        n++;
                        if(readPartLimit(unit*units, units, sms, fr) != read191(unit*units, units, sms, fr)) bad++;
                    }
                    for(bool onGpu : {false, true}){
                        n++;
                        if(writePartLimit(onGpu, sms, unit, fr) != write191(onGpu, sms, unit, fr)) bad++;
                    }
                }
        check(bad == 0, "the parts' limits equal 1.9.1's expressions (" + std::to_string(n - bad) + " of " + std::to_string(n) + " cases)");
        check(readPartLimit(0, 0, 80, 1*G) == 128*M && writePartLimit(false, 80, 512*K, 3*G) == 128*M &&
              writePartLimit(true, 108, 512*K, 0) == 324*M && readPartLimit(0, 0, 80, 100*M) == 64*M,
              "the parts' limits: a read with 1 GiB free 128 MiB, a write with 3 GiB free 128 MiB, a zstd write of 512 KiB strips on 108 "
              "multiprocessors 324 MiB, a read with 100 MiB free 64 MiB");
    }
    // Whether nvCOMP's start is worth asking a lending caller for (startWorth): each line of its table on both sides, typed
    // out here: the streams a CPU needs (one fewer: not), the CPUs a strip's size allows (one more: not, however big the
    // read), the sizes where that changes, a zstd strip's 128 KiB blocks, and no strips
    {
        const uint64_t K = 1024, many = 1 << 20;
        struct Case { int codec; uint64_t strips, strip; int cpus; bool want; };
        std::vector<Case> cs;
        for(const int n : {1, 3, 4}){
            // (enough streams a CPU, and one stream fewer)
            cs.push_back({Zstd, 128*(uint64_t)n, 128*K, n, true});
            cs.push_back({Zstd, 128*(uint64_t)n - 1, 128*K, n, false});
            cs.push_back({Zstd, 128*(uint64_t)n, 8*K, n, true});
            cs.push_back({Zstd, 128*(uint64_t)n - 1, 8*K, n, false});
            cs.push_back({Zstd, 8*(uint64_t)n, 2048*K, n, true});
            cs.push_back({Zstd, 8*(uint64_t)n - 1, 2048*K, n, false});
            cs.push_back({Deflate, 64*(uint64_t)n, 8*K, n, true});
            cs.push_back({Deflate, 64*(uint64_t)n - 1, 8*K, n, false});
        }
        // (the CPUs by strip size: codec, a size below which so many CPUs are allowed)
        struct Line { int codec; uint64_t below; int cpus, after; };
        for(const Line &l : {Line{Zstd, 64*K, 8, 4}, Line{Deflate, 256*K, 8, 4}, Line{Deflate, 768*K, 4, 1}, Line{Deflate, 3072*K, 1, 0}}){
            cs.push_back({l.codec, many, l.below - 1, l.cpus, true});
            cs.push_back({l.codec, many, l.below - 1, l.cpus + 1, false});
            if(l.after) cs.push_back({l.codec, many, l.below, l.after, true});
            cs.push_back({l.codec, many, l.below, l.after + 1, false});
        }
        cs.push_back({Zstd, many, 8*K, 8, true});
        cs.push_back({Zstd, many, 8*K, 9, false});
        cs.push_back({Deflate, many, 8*K, 8, true});
        cs.push_back({Deflate, many, 8*K, 9, false});
        cs.push_back({Zstd, many, 64*K*K, 4, true});
        cs.push_back({Zstd, many, 64*K*K, 5, false});
        cs.push_back({Zstd, 0, 0, 1, false});
        cs.push_back({Deflate, 0, 0, 1, false});
        // (a count of CPUs that cannot be had: taken as one)
        cs.push_back({Zstd, 128, 8*K, 0, true});
        cs.push_back({Zstd, 127, 8*K, 0, false});
        // (a deflate strip counts once however big it is)
        cs.push_back({Deflate, 63, 2048*K, 1, false});
        cs.push_back({Deflate, 64, 2048*K, 1, true});
        std::string wrong;
        for(const Case &q : cs)
            if(startWorth(q.codec, q.strips, q.strips*q.strip, q.cpus) != q.want)
                wrong += " " + std::to_string(q.strips) + (q.codec == Zstd ? " zstd" : " deflate") + " strips of " + std::to_string(q.strip) + " bytes on " +
                         std::to_string(q.cpus) + " CPUs (" + (q.want ? "worth it" : "not") + ")";
        check(wrong.empty(), "startWorth: " + std::to_string(cs.size()) + " cases on both sides of each line of the table" + (wrong.empty() ? "" : "; WRONG:" + wrong));
    }
    // Memory given back to the device by the caller's allocators (nvGaveBack, nvOnGivenBack), a start and a read that need 72 MiB:
    // while what was free before and what has come free since do not hold them, asked once a second at most
    {
        static uint64_t freeMiB = 0;
        static int asked = 0;
        Api t{};
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { asked++; *f = (size_t)freeMiB << 20; *tot = (size_t)16 << 30; return freeMiB == 9999 ? 1 : 0; };
        const uint64_t need = (uint64_t)72 << 20;
        bool codecs[NCodecs] = {};
        codecs[Deflate] = true;
        std::string wrong;
        // (the free memory now in MiB; due: a second after the last look; on: what to say, asking ask times)
        auto look = [&](Ctx &c, const char* what, uint64_t mib, bool due, bool on, int ask){
            if(due) c.nvGivenLook.store(1);
            freeMiB = mib;
            asked = 0;
            const bool got = nvOnGivenBack(&t, c, codecs, need);
            if(got != on || asked != ask) wrong += std::string("; ") + what + ": " + (got ? "on" : "off") + ", asked " + std::to_string(asked);
        };
        // (a context whose free memory was mib before its caller's allocator gave some back, zstd started before)
        auto given = [&](Ctx &c, uint64_t mib){
            c.nvZstd.store(NvStarted);
            freeMiB = mib;
            askFreeMemory(&t, c);
            nvGaveBack(c);
        };
        {
            Ctx c;
            look(c, "nothing given back", 20, false, false, 0);
            given(c, 20);
            if(c.nvGivenFor[Zstd].load() || !c.nvGivenFor[Deflate].load()) wrong += "; which codecs start on it";
            look(c, "2000 MiB given back", 2000, false, true, 1);
            look(c, "within the second", 4000, false, true, 0);
            look(c, "the start took 100", 1900, true, true, 1);
            look(c, "the allocator took the rest again", 40, true, true, 1);
            look(c, "71 more than the least", 111, true, true, 1);
            look(c, "72 more", 112, true, false, 1);
            look(c, "after it ended", 20, false, false, 0);
        }
        {
            Ctx c;
            given(c, 20);
            look(c, "300 MiB free", 300, false, true, 1);
            nvGaveBack(c);
            look(c, "given back again", 600, false, true, 1);
            look(c, "a query that fails", 9999, true, true, 1);
            look(c, "51 more", 651, true, true, 1);
            look(c, "52 more", 652, true, false, 1);
        }
        {
            Ctx c;
            given(c, 72);
            nvGaveBack(c);
            look(c, "enough free before", 2000, false, false, 1);
            given(c, 71);
            look(c, "1 MiB less", 2000, false, true, 1);
            look(c, "1000 taken, of what was given back", 1000, true, true, 1);
        }
        // (zstd not started before either: each codec's own, a read of the other leaves it)
        {
            Ctx c;
            freeMiB = 100;
            askFreeMemory(&t, c);
            nvGaveBack(c);
            look(c, "a deflate read, enough free before", 1100, false, false, 1);
            if(!c.nvGivenFor[Zstd].load() || c.nvGivenFor[Deflate].load()) wrong += "; ended for the codec of the read alone";
            codecs[Zstd] = true;
            look(c, "a zstd read once other code took 80", 20, false, true, 1);
            look(c, "72 more", 92, true, false, 1);
            if(c.nvGivenLook.load()) wrong += "; ended for both";
        }
        // (a start that only lent buffers leave room for: all that is free counts; one already marked stays as it was)
        {
            Ctx c;
            freeMiB = 60;
            askFreeMemory(&t, c);
            nvGaveBack(c, true);
            look(c, "started beside lent buffers", 40, false, true, 1);
            nvGaveBack(c);
            look(c, "then 2000 given back", 2040, false, true, 1);
            nvGaveBack(c, true);
            look(c, "marked again", 2071, true, true, 1);
            look(c, "72 in all beside it", 2072, true, false, 1);
        }
        {
            Ctx c;
            freeMiB = 60;
            askFreeMemory(&t, c);
            nvGaveBack(c, true);
            freeMiB = 20;
            c.memOwn.store(true);
            askFreeMemory(&t, c);
            look(c, "started beside lent buffers, 40 taken by the start, then 51 freed by others", 71, true, true, 1);
            look(c, "72 in all then", 72, true, false, 1);
        }
        // (the figure forgotten, as when a read ends beside others, before the memory is given back: what was free before it is
        // still the driver's last answer, 20 here, and 52 more than what was given back end it)
        {
            Ctx c;
            c.nvZstd.store(NvStarted);
            freeMiB = 20;
            askFreeMemory(&t, c);
            forgetFreeMemory(c);
            nvGaveBack(c);
            look(c, "forgotten, then 2000 given back", 2020, false, true, 1);
            look(c, "forgotten, 51 more", 2071, true, true, 1);
            forgetFreeMemory(c);
            nvGaveBack(c);
            look(c, "forgotten, 500 more given back", 2571, false, true, 1);
            look(c, "forgotten, 1 more", 2572, true, false, 1);
        }
        // (and before a start beside lent buffers)
        {
            Ctx c;
            freeMiB = 60;
            askFreeMemory(&t, c);
            forgetFreeMemory(c);
            nvGaveBack(c, true);
            freeMiB = 20;
            c.memOwn.store(true);
            askFreeMemory(&t, c);
            look(c, "forgotten, started beside lent buffers, 40 taken by the start, then 51 freed by others", 71, true, true, 1);
            look(c, "forgotten, 72 in all then", 72, true, false, 1);
        }
        // (a lent read about to start nvCOMP says so only where the start and what it lent did not fit, forgotten or not)
        for(const bool forgotten : {false, true}) for(const uint64_t mib : {2000, 72, 71, 0}){
            Ctx c;
            freeMiB = mib;
            askFreeMemory(&t, c);
            if(forgotten) forgetFreeMemory(c);
            nvStartsLent(c, need);
            if((c.nvGivenLook.load() != 0) != (mib < 72))
                wrong += "; a lent start with " + std::to_string(mib) + " MiB free" + (forgotten ? ", forgotten" : "") + (mib < 72 ? ": not said" : ": said");
        }
        // (given back at a call's words, its start found short: not looked at for a second, whatever is free)
        {
            Ctx c;
            const bool want[3] = {true, false, false};
            freeMiB = 100;
            askFreeMemory(&t, c);
            if(giveBackKinds(c, true, want).empty()) wrong += "; the words not said";
            c.nvGivenLook.store(2);
            look(c, "in the second after the words", 2100, false, true, 0);
            c.nvGivenFrom.store(1);
            look(c, "after it, 100 free before them", 2100, false, false, 1);
        }
        // (idle buffers of the library's that a call short of memory frees come out of it too)
        {
            Ctx c;
            given(c, 20);
            look(c, "all but 10 taken again", 10, false, true, 1);
            Api u = t;
            u.cuMemFree = +[](CUdeviceptr) -> CUresult { freeMiB += 100; return 0; };
            u.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult { *q = 0xD000; return 0; };
            CUdeviceptr p = 0x9000;
            size_t have = 1;
            const Want w{&p, &have, 2, 2};
            bool exact = false, freedIdle = false;
            FreeCount fc;
            std::vector<uint64_t> dev, host;
            reserveDevice(&u, c, &w, 1, true, exact, fc, dev, host, freedIdle);
            if(!freedIdle || freeMiB != 110) wrong += "; the idle buffer not freed";
            look(c, "100 of the library's freed by a call short of memory", 110, true, true, 1);
            look(c, "52 of others' freed", 162, true, false, 1);
        }
        // (so do buffers a call makes between two answers, and lets go again)
        {
            Ctx c;
            given(c, 20);
            look(c, "1000 given back", 1020, false, true, 1);
            Api u = t;
            u.cuMemFree = +[](CUdeviceptr) -> CUresult { freeMiB += 30; return 0; };
            u.cuMemAlloc = +[](CUdeviceptr* q, size_t) -> CUresult { *q = 0xD000; freeMiB -= 30; return 0; };
            CUdeviceptr p = 0;
            size_t have = 0;
            const Want w{&p, &have, 2, 2};
            bool exact = false, freedIdle = false;
            FreeCount fc;
            std::vector<uint64_t> dev, host;
            reserveDevice(&u, c, &w, 1, false, exact, fc, dev, host, freedIdle);
            askFreeMemory(&u, c);
            look(c, "30 for a buffer, 51 of others' freed", 1041, true, true, 1);
            freeMiB = 1041;
            dev.push_back(p);
            freeOrKeep(&u, c, dev, host, false, 0, true);
            look(c, "the buffer let go", 1071, true, true, 1);
            look(c, "1 more of others'", 1072, true, false, 1);
        }
        // (what a call of the library's took, its buffers or a start, comes out of what was given back; what others took or freed
        // since the last look does not)
        {
            Ctx c;
            std::vector<uint64_t> dev, host;
            auto ends = [&](uint64_t mib){
                freeMiB = mib;
                c.memOwn.store(true);
                freeOrKeep(&t, c, dev, host, false, 0, true);
            };
            given(c, 20);
            ends(25);
            look(c, "the call that asked ended before 2000 were given back", 2000, false, true, 1);
            given(c, 20);
            c.nvGivenLeft.store(~(uint64_t)0);
            c.nvGivenHad.store((uint64_t)20 << 20);
            c.nvGivenLook.store(2);
            ends(1980);
            look(c, "a start that took 40 of 2000 given back, and 51 more free later", 2031, false, true, 1);
            freeMiB = 2030;
            askFreeMemory(&t, c);
            ends(2000);
            look(c, "30 for a call's buffers, others having taken 1", 2000, true, true, 1);
            look(c, "1 more", 2001, true, true, 1);
            ends(2101);
            look(c, "100 let go by a call", 2101, true, true, 1);
            look(c, "1 more after them", 2102, true, false, 1);
        }
        nvGaveBackOn(0);
        nvGaveBackOn(-1);
        check(wrong.empty(), "V7 memory given back by the caller's allocators" + wrong);
    }
    // The free memory a context keeps (askFreeMemory, a stand-in cuMemGetInfo): none in a new context; asked, kept and
    // counted; read without a query; a driver error and a table without the function give 0 (not known), a free figure of
    // 0 gives 1 (nothing free): each keeps nothing and is counted; forgotten
    {
        static int infoCalls = 0;
        static CUresult infoResult = 0;
        static size_t infoFree = 0;
        Api t{};
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { infoCalls++; *f = infoFree; *tot = (size_t)16 << 30; return infoResult; };
        Ctx c;
        const uint64_t q0 = freeMemoryAsked();
        check(freeMemoryKnown(c) == 0, "a new context keeps no free memory");
        infoFree = (size_t)5 << 30;
        const uint64_t got = askFreeMemory(&t, c);
        check(got == (uint64_t)5 << 30 && freeMemoryKnown(c) == got && infoCalls == 1 && freeMemoryAsked() == q0 + 1,
              "askFreeMemory asks the driver once, keeps the figure and counts the query");
        const uint64_t again = freeMemoryKnown(c);
        check(again == got && infoCalls == 1 && freeMemoryAsked() == q0 + 1, "freeMemoryKnown asks nothing");
        infoResult = 1;
        const uint64_t e = askFreeMemory(&t, c);
        check(e == 0 && freeMemoryKnown(c) == 0 && infoCalls == 2 && freeMemoryAsked() == q0 + 2,
              "a query that fails gives 0, keeps nothing, and is counted");
        infoResult = 0;
        infoFree = 0;
        const uint64_t z = askFreeMemory(&t, c);
        check(z == 1 && freeMemoryKnown(c) == 0 && infoCalls == 3 && freeMemoryAsked() == q0 + 3,
              "a free figure of 0 gives 1, unlike a query that fails, and keeps nothing");
        Api none{};
        const uint64_t nn = askFreeMemory(&none, c);
        check(nn == 0 && freeMemoryKnown(c) == 0 && freeMemoryAsked() == q0 + 4, "a table without cuMemGetInfo gives 0, keeps nothing, and is counted");
        infoFree = (size_t)3 << 30;
        askFreeMemory(&t, c);
        forgetFreeMemory(c);
        check(freeMemoryKnown(c) == 0 && freeMemoryAsked() == q0 + 5, "forgetFreeMemory forgets the figure, asking nothing");
        const uint64_t kept = freeMemoryLast(c);
        c.freeKnown.store((uint64_t)4 << 30);
        const uint64_t known = freeMemoryLast(c);
        askFreeMemory(&none, c);
        Ctx fresh;
        check(kept == (uint64_t)3 << 30 && known == (uint64_t)4 << 30 && freeMemoryLast(c) == 0 && freeMemoryLast(fresh) == 0,
              "freeMemoryLast is the last answer then, the figure while there is one, and 0 after a query that fails or before the first");
    }
    // When a call planned by the figure kept asks before it uses its plan (couldBeFewer): 1 GiB free of 16 as last asked, a zstd
    // write of 512 MiB in strips of 2 MiB on 84 multiprocessors, so parts of 42 MiB where the whole GPU's memory gives 682
    {
        Api t{};
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)1 << 30; *tot = (size_t)16 << 30; return 0; };
        Ctx c;
        const uint64_t mb = 1 << 20;
        const bool none = c.memTotal.load() == 0;
        askFreeMemory(&t, c);
        const uint64_t low = writePartLimit(true, 84, 2*mb, freeMemoryKnown(c)), best = writePartLimit(true, 84, 2*mb, c.memTotal.load());
        check(none && c.memTotal.load() == (uint64_t)16 << 30 && low < 43*mb && best > 682*mb,
              "askFreeMemory keeps the GPU's whole memory, which tells a call the biggest parts it could have");
        check(couldBeFewer(13, 512*mb, low, best), "a call the figure kept cuts into more parts than it need have asks");
        check(couldBeFewer(2, 512*mb, 300*mb, 512*mb) && !couldBeFewer(2, 512*mb + 1, 300*mb, 512*mb) && !couldBeFewer(1, 40*mb, low, best),
              "a call that would have as many parts with all of the GPU's memory free asks nothing");
        check(!couldBeFewer(13, 512*mb, best, best) && !couldBeFewer(13, 512*mb, best, low), "nor does one whose parts the free memory does not limit");
        Api failing{};
        failing.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = *tot = 0; return 1; };
        askFreeMemory(&failing, c);
        check(c.memTotal.load() == (uint64_t)16 << 30, "a query that fails leaves the GPU's whole memory known");
    }
    // askFreeMemory from several threads at once: one takes another's answer only from a query that began after it asked.
    // Query n answers n GiB, and the first one runs until three more threads have asked: its answer is older than their
    // question, so that none of them may have it; one of them asks, and the others, still waiting then, take that answer
    // (tried up to 5 times, as a thread can be held up between its note and its question; the answers right in every one)
    {
        static std::atomic<int> calls{0};
        static std::atomic<bool> hold{false};
        Api t{};
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult {
            const int n = ++calls;
            for(int i = 0; n == 1 && hold.load() && i < 10000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            *f = (size_t)n << 30;
            *tot = (size_t)16 << 30;
            return 0;
        };
        bool never = true, shared = false;
        std::string seen;
        for(int go = 0; go < 5 && never && !shared; go++){
            Ctx c;
            calls = 0;
            hold = true;
            const uint64_t q0 = freeMemoryAsked();
            uint64_t got[4] = {0, 0, 0, 0};
            std::atomic<int> asking{0};
            std::vector<std::thread> v;
            v.emplace_back([&]{ got[0] = askFreeMemory(&t, c); });
            for(int i = 0; calls.load() < 1 && i < 10000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            for(int k = 1; k < 4; k++) v.emplace_back([&, k]{ asking++; got[k] = askFreeMemory(&t, c); });
            for(int i = 0; asking.load() < 3 && i < 10000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            hold = false;
            for(auto &x : v) x.join();
            seen = std::to_string(calls.load()) + " queries, answers";
            for(const uint64_t g : got) seen += " " + std::to_string(g >> 30);
            never = got[0] == (uint64_t)1 << 30 && freeMemoryAsked() == q0 + (uint64_t)calls.load();
            for(int k = 1; k < 4; k++) never = never && got[k] >= (uint64_t)2 << 30;
            shared = calls.load() == 2;
        }
        check(never, "askFreeMemory never gives a call the answer of a query that began before it asked (" + seen + ")");
        check(shared, "three calls that wait behind a query share the next one (" + seen + ")");
        // (an answer of nothing free, or none, is not shared: each of them asks, as each did)
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult {
            const int n = ++calls;
            for(int i = 0; n == 1 && hold.load() && i < 10000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            *f = 0;
            *tot = (size_t)16 << 30;
            return 0;
        };
        Ctx c;
        calls = 0;
        hold = true;
        std::atomic<int> asking{0};
        std::vector<std::thread> v;
        for(int k = 0; k < 3; k++) v.emplace_back([&]{ asking++; askFreeMemory(&t, c); });
        for(int i = 0; asking.load() < 3 && i < 10000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        hold = false;
        for(auto &x : v) x.join();
        check(calls.load() == 3, "an answer of nothing free is shared with no call (" + std::to_string(calls.load()) + " queries by 3 calls)");
    }
    // Short of GPU memory (a stand-in device: allocations beyond its capacity fail with CUDA_ERROR_OUT_OF_MEMORY, frees
    // give their bytes back, cuMemGetInfo answers what is left and counts; the order of allocations (a), frees (f),
    // queries (q), pinned frees (h) and failed allocations (x) logged)
    {
        static uint64_t capacity = 0, used = 0, nextAddr = 0x1000000;
        static std::map<uint64_t, uint64_t> live;
        static std::string log;
        Api t{};
        t.cuStreamQuery = query;
        t.cuMemAlloc = +[](CUdeviceptr* p, size_t n) -> CUresult {
            if(used + n > capacity){ log += 'x'; return (CUresult)2; }
            *p = (CUdeviceptr)nextAddr;
            nextAddr += n + 0x1000;
            live[(uint64_t)*p] = n;
            used += n;
            log += 'a';
            return 0;
        };
        t.cuMemFree = +[](CUdeviceptr p) -> CUresult {
            auto it = live.find((uint64_t)p);
            if(it != live.end()){ used -= it->second; live.erase(it); }
            log += 'f';
            return 0;
        };
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { log += 'q'; *f = (size_t)(capacity - used); *tot = (size_t)capacity; return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { log += 'h'; return 0; };
        const size_t mb = (size_t)1 << 20;
        // (a device of cap bytes with used of them taken by others, nothing of the library's on it, the log empty)
        auto device = [&](uint64_t cap, uint64_t taken){ capacity = cap; used = taken; live.clear(); log.clear(); };
        auto give = [&](size_t n){ CUdeviceptr p = 0; t.cuMemAlloc(&p, n); return p; };
        const int calls0 = callsInFlightCount();
        // M1 grownBytes
        check(grownBytes(1, false) == mb && grownBytes(1, true) == 16 && grownBytes(8*mb, false) == 10*mb && grownBytes(8*mb, true) == 8*mb,
              "M1 grownBytes: a quarter more (1 MiB at least) at ease, the bytes asked (16 at least) once exact");
        // M2 reserveDevice at ease
        {
            Ctx c;
            Slot s;
            std::vector<uint64_t> dev, host;
            bool exact = false, freedIdle = false;
            FreeCount fc;
            device((uint64_t)1 << 30, 0);
            s.comp = give(4*mb);
            s.compBytes = 4*mb;
            log.clear();
            Want w[2] = {{&s.comp, &s.compBytes, 2*mb, grownBytes(2*mb, false)}, {&s.dec, &s.decBytes, 0, 0}};
            const bool grew = reserveDevice(&t, c, w, 2, false, exact, fc, dev, host, freedIdle);
            check(!grew && log.empty() && !exact, "M2a reserveDevice with nothing to grow: false, no driver call (" + log + ")");
            Want w2[2] = {{&s.comp, &s.compBytes, 8*mb, grownBytes(8*mb, false)}, {&s.dec, &s.decBytes, 16*mb, grownBytes(16*mb, false)}};
            const bool grew2 = reserveDevice(&t, c, w2, 2, false, exact, fc, dev, host, freedIdle);
            check(grew2 && log == "qaa" && s.compBytes == 10*mb && s.decBytes == 20*mb && fc.known && fc.bytes == ((uint64_t)1 << 30) - 4*mb - 30*mb &&
                  dev.size() == 1 && !exact, "M2b two buffers that grow, the free memory not known: one query, made with their quarter, the count lowered by them, "
                  "the outgrown buffer let go (" + log + ")");
            log.clear();
            Want w3 = {&s.work, &s.workBytes, 4*mb, grownBytes(4*mb, false)};
            const bool grew3 = reserveDevice(&t, c, &w3, 1, false, exact, fc, dev, host, freedIdle);
            check(grew3 && log == "a" && s.workBytes == 5*mb, "M2b a second reservation that fits the call's count asks nothing (" + log + ")");
            // (room for the exact bytes only)
            Slot e;
            FreeCount fe;
            bool ex = false;
            device((uint64_t)1 << 30, ((uint64_t)1 << 30) - 9*mb);
            Want we = {&e.comp, &e.compBytes, 8*mb, grownBytes(8*mb, false)};
            bool threw = false;
            try{ reserveDevice(&t, c, &we, 1, false, ex, fe, dev, host, freedIdle); } catch(const NoGpuMemory&){ threw = true; }
            check(!threw && ex && e.compBytes == 8*mb && log == "qa", "M2c room for the exact bytes only: exact set, the buffer made of them (" + log + ")");
            // (no room)
            Slot n0;
            FreeCount fn;
            bool exn = false;
            device((uint64_t)1 << 30, ((uint64_t)1 << 30) - 5*mb);
            Want wn[2] = {{&n0.comp, &n0.compBytes, 4*mb, grownBytes(4*mb, false)}, {&n0.dec, &n0.decBytes, 4*mb, grownBytes(4*mb, false)}};
            uint64_t needB = 0, freeB = 1;
            threw = false;
            try{ reserveDevice(&t, c, wn, 2, false, exn, fn, dev, host, freedIdle); }
            catch(const NoGpuMemory &x){ threw = true; needB = x.need; freeB = x.freeB; }
            check(threw && needB == 8*mb && freeB == 5*mb && log == "q" && !n0.comp && !n0.dec,
                  "M2d no room: NoGpuMemory with the exact bytes (" + std::to_string(needB >> 20) + " MiB) and the free memory (" + std::to_string(freeB >> 20) +
                  " MiB), nothing made (" + log + ")");
            // (the call's count too high: the allocation decides)
            Slot h;
            FreeCount fh;
            fh.known = true;
            fh.bytes = (uint64_t)1 << 30;
            bool exh = false;
            device((uint64_t)1 << 30, ((uint64_t)1 << 30) - 12*mb);
            Want wh[2] = {{&h.comp, &h.compBytes, 8*mb, grownBytes(8*mb, false)}, {&h.dec, &h.decBytes, 8*mb, grownBytes(8*mb, false)}};
            needB = 0; freeB = 1;
            threw = false;
            try{ reserveDevice(&t, c, wh, 2, false, exh, fh, dev, host, freedIdle); }
            catch(const NoGpuMemory &x){ threw = true; needB = x.need; freeB = x.freeB; }
            check(threw && needB == 10*mb && freeB == 0 && h.compBytes == 10*mb && h.comp && !h.dec && !fh.known && log == "ax",
                  "M2e a count higher than the device has: the failed allocation throws NoGpuMemory(its bytes, 0), the buffer made before it kept, the count "
                  "forgotten (" + log + ")");
            // (a driver without cuMemGetInfo: the allocations decide)
            // (nvCOMP's start, 64 MiB beyond a buffer of 8: the driver is asked, also where the call's own count holds both,
            // but for a call that looks again before the start and whose count holds them 8 times over; spare: always)
            {
                std::string how;
                const struct { bool looks, known; uint64_t bytes, spare; const char* want; } cs[] = {
                    {true, true, 1024*mb, 0, "a"}, {false, true, 1024*mb, 0, "qa"}, {true, true, 8*74*mb - 1, 0, "qa"}, {true, true, 8*74*mb, 0, "a"},
                    {true, false, 0, 0, "qa"}, {true, true, 1024*mb, 1, "qa"}};
                bool all = true;
                for(const auto &x : cs){
                    Slot b;
                    FreeCount fb;
                    fb.known = x.known; fb.bytes = x.bytes; fb.looksAgain = x.looks;
                    bool ex = false;
                    device((uint64_t)1 << 30, 0);
                    Want wb = {&b.comp, &b.compBytes, 8*mb, grownBytes(8*mb, false)};
                    reserveDevice(&t, c, &wb, 1, false, ex, fb, dev, host, freedIdle, 64*mb, x.spare);
                    all = all && log == x.want;
                    how += " " + log;
                }
                check(all, "M2g the reserve of nvCOMP's start asks the driver unless the call looks again and its count holds all 8 times over (" + how.substr(1) + ")");
            }
            Api u = t;
            u.cuMemGetInfo = nullptr;
            Slot g;
            FreeCount fg;
            bool exg = false;
            device((uint64_t)1 << 30, 0);
            Want wg = {&g.comp, &g.compBytes, 8*mb, grownBytes(8*mb, false)};
            const bool grewG = reserveDevice(&u, c, &wg, 1, false, exg, fg, dev, host, freedIdle);
            Slot g2;
            device((uint64_t)1 << 30, ((uint64_t)1 << 30) - 4*mb);
            Want wg2 = {&g2.comp, &g2.compBytes, 8*mb, grownBytes(8*mb, false)};
            threw = false;
            try{ reserveDevice(&u, c, &wg2, 1, false, exg, fg, dev, host, freedIdle); } catch(const NoGpuMemory &x){ threw = x.freeB == 0; }
            check(grewG && g.compBytes == 10*mb && threw && !fg.known, "M2f a driver without cuMemGetInfo: the allocations decide");
        }
        // M2h reads that allocated and end while others are under way ask nothing and leave no figure; the last one asks. A last
        // one that only freed leaves none where there is none, and puts right the one that is kept. Writes ask, each of them
        {
            Ctx c;
            std::vector<uint64_t> dev, host;
            device((uint64_t)1 << 30, 0);
            askFreeMemory(&t, c);
            log.clear();
            CallInFlight e[5];
            for(int i = 0; i < 3; i++) e[i].enter(c);
            std::string how;
            bool all = true;
            for(int i = 0; i < 3; i++){
                freeOrKeep(&t, c, dev, host, false, 0, true, false, &e[i], true);
                all = all && log == (i < 2 ? "" : "q") && (freeMemoryKnown(c) != 0) == (i == 2);
                how += (i ? ", " : "") + (log.empty() ? std::string("none") : log);
            }
            check(all, "M2h of three reads that allocated the last to end asks for the free memory, once (" + how + ")");
            for(int i = 3; i < 5; i++) e[i].enter(c);
            log.clear();
            freeOrKeep(&t, c, dev, host, false, 0, true, false, &e[3], true);
            dev = {(uint64_t)give(mb)};
            log.clear();
            freeOrKeep(&t, c, dev, host, false, 0, false, false, &e[4], true);
            const bool none = log == "f" && !freeMemoryKnown(c);
            askFreeMemory(&t, c);
            dev = {(uint64_t)give(mb)};
            log.clear();
            freeOrKeep(&t, c, dev, host, false, 0, false, false, nullptr, true);
            check(none && log == "fq" && freeMemoryKnown(c) == (uint64_t)1 << 30,
                  "M2h a last read that only freed: no question while no figure is kept, one where one is (" + log + ")");
            CallInFlight w[2];
            for(auto &x : w) x.enter(c);
            std::string asked;
            for(auto &x : w){
                log.clear();
                freeOrKeep(&t, c, dev, host, false, 0, true, false, &x);
                asked += log;
            }
            forgetFreeMemory(c);
            dev = {(uint64_t)give(mb)};
            log.clear();
            freeOrKeep(&t, c, dev, host, false, 0, false);
            check(asked == "qq" && log == "fq", "M2h writes that allocated each ask as they end, also beside another, and one that only freed where no figure is kept (" + asked + ", " + log + ")");
        }
        // M3 reserveDevice tight and makeRoom: the buffers that are too small and the idle slots' GPU buffers freed before the
        // query and the allocations, pinned buffers and busy, set-aside and dead slots untouched
        {
            Ctx c;
            device((uint64_t)1 << 30, 0);
            auto readSlot = [&](bool busy, bool lost, bool dead){
                c.slots.emplace_back(new Slot());
                Slot &s = *c.slots.back();
                s.comp = give(8*mb); s.compBytes = 8*mb;
                s.dec = give(8*mb); s.decBytes = 8*mb;
                s.host = (uint8_t*)(uintptr_t)0x50000; s.hostBytes = 8*mb;
                s.busy = busy; s.lost = lost; s.dead = dead;
                return &s;
            };
            Slot* idle = readSlot(false, false, false);
            Slot* busy = readSlot(true, false, false);
            Slot* dead = readSlot(false, false, true);
            c.writeSlots.emplace_back(new WriteSlot());
            WriteSlot* widle = c.writeSlots.back().get();
            widle->in = give(4*mb); widle->inBytes = 4*mb;
            widle->out = give(4*mb); widle->outBytes = 4*mb;
            widle->tab = (uint8_t*)(uintptr_t)0x60000; widle->tabBytes = mb;
            Slot own;
            own.busy = true;
            own.comp = give(16*mb); own.compBytes = 16*mb;
            const uint64_t ownOld = (uint64_t)own.comp;
            std::vector<uint64_t> dev, host;
            bool exact = false, freedIdle = false;
            FreeCount fc;
            fc.known = true;
            fc.bytes = 1;
            log.clear();
            {
                CallInFlight self; self.enter(c);
                Want w = {&own.comp, &own.compBytes, 64*mb, grownBytes(64*mb, false)};
                reserveDevice(&t, c, &w, 1, true, exact, fc, dev, host, freedIdle);
            }
            const size_t q = log.find('q');
            check(q != std::string::npos && log.find('f') < q && log.find('a') > q && std::count(log.begin(), log.end(), 'f') == 5 &&
                  log.find('h') == std::string::npos && freedIdle && exact && own.compBytes == 64*mb && !idle->comp && !idle->dec && idle->host &&
                  !widle->in && !widle->out && widle->tab && busy->comp && dead->comp && !live.count(ownOld),
                  "M3 tight, alone: the buffer too small and the idle slots' GPU buffers (read and write) freed before the query, then the buffer made of "
                  "the bytes asked; pinned buffers, a busy and a dead slot untouched (" + log + ")");
            // (beside another call under way: nothing freed, the buffers kept for later)
            idle->comp = give(8*mb); idle->compBytes = 8*mb;
            Slot own2;
            own2.comp = give(16*mb); own2.compBytes = 16*mb;
            log.clear();
            freedIdle = true;
            {
                CallInFlight self, other; self.enter(c); other.enter(c);
                Want w = {&own2.comp, &own2.compBytes, 32*mb, grownBytes(32*mb, false)};
                reserveDevice(&t, c, &w, 1, true, exact, fc, dev, host, freedIdle);
            }
            check(log.find('f') == std::string::npos && !freedIdle && idle->comp && c.laterDev.size() == 1 && own2.compBytes == 32*mb,
                  "M3 tight beside another call: nothing freed, the outgrown buffer kept in the context for later, freedIdle false (" + log + ")");
            // (with a slot of the context set aside: nothing freed)
            c.slots.emplace_back(new Slot());
            Slot &sa = *c.slots.back();
            sa.stream = streamAnswering(600);
            sa.busy = true;
            setAside(&t, c, sa);
            log.clear();
            {
                CallInFlight self; self.enter(c);
                const bool made = makeRoom(&t, c, dev, host);
                check(!made && log.empty() && idle->comp && c.lostCount.load() == 1, "M3 makeRoom while a slot of its context is set aside: nothing freed (" + log + ")");
            }
            sa.stream = streamAnswering(0);
            lostWorkPendingLocked(&t, c);
            // (beside a call that waits for room: freed)
            log.clear();
            {
                CallInFlight self; self.enter(c);
                std::atomic<bool> inside{false};
                std::thread waiter([&](){
                    CallInFlight other; other.enter(c);
                    RoomTurn rt;
                    inside = true;
                    rt.wait(c, 5);
                });
                const auto t0 = std::chrono::steady_clock::now();
                while(c.callsWaiting.load() < 1 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const bool made = makeRoom(&t, c, dev, host);
                check(made && !idle->comp && log.find('f') != std::string::npos && freesNow(c),
                      "M3 makeRoom beside a call that waits for room: the frees are made (" + log + ")");
                self.end();
                waiter.join();
            }
            // (with a slot set aside in another context: the frees are made all the same)
            Ctx elsewhere;
            elsewhere.slots.emplace_back(new Slot());
            Slot &sb = *elsewhere.slots.back();
            sb.stream = streamAnswering(600);
            sb.busy = true;
            setAside(&t, elsewhere, sb);
            idle->comp = give(8*mb); idle->compBytes = 8*mb;
            log.clear();
            {
                CallInFlight self; self.enter(c);
                const bool made = makeRoom(&t, c, dev, host);
                check(made && !idle->comp && log.find('f') != std::string::npos && elsewhere.lostCount.load() == 1 && freesNow(c),
                      "L3 makeRoom while a slot is set aside in another context: the frees are made (" + log + ")");
            }
            sb.stream = streamAnswering(0);
            lostWorkPendingLocked(&t, elsewhere);
            check(c.lostCount.load() == 0 && elsewhere.lostCount.load() == 0 && callsInFlightCount() == calls0, "M3 the counts back to where they were");
        }
        // V1 reserveDevice's extra (nvCOMP's start at a context's first use of it): the driver is asked also when no
        // buffer must grow; a call that finds less than its buffers and the extra free is short of GPU memory, the extra
        // in what it needs, and nothing of its buffers is touched
        {
            Ctx c;
            device((uint64_t)1 << 30, 0);
            Slot own;
            own.busy = true;
            own.comp = give(16*mb); own.compBytes = 16*mb;
            std::vector<uint64_t> dev, host;
            bool exact = false, freedIdle = false;
            FreeCount fc;
            fc.known = true;
            fc.bytes = (uint64_t)1 << 30;
            Want w = {&own.comp, &own.compBytes, 8*mb, grownBytes(8*mb, false)};
            log.clear();
            bool r0 = true, r1 = true;
            { CallInFlight self; self.enter(c); r0 = reserveDevice(&t, c, &w, 1, false, exact, fc, dev, host, freedIdle); }
            const std::string l0 = log;
            log.clear();
            { CallInFlight self; self.enter(c); r1 = reserveDevice(&t, c, &w, 1, false, exact, fc, dev, host, freedIdle, 56*mb); }
            const std::string l1 = log;
            // (the device nearly full: 40 MiB left)
            const CUdeviceptr fill = give(((size_t)1 << 30) - 16*mb - 40*mb);
            log.clear();
            uint64_t need = 0, freeB = 0, need2 = 0;
            try{ CallInFlight self; self.enter(c); reserveDevice(&t, c, &w, 1, false, exact, fc, dev, host, freedIdle, 56*mb); }
            catch(const NoGpuMemory &e){ need = e.need; freeB = e.freeB; }
            const std::string l2 = log;
            Want w2 = {&own.comp, &own.compBytes, 24*mb, grownBytes(24*mb, false)};
            try{ CallInFlight self; self.enter(c); reserveDevice(&t, c, &w2, 1, false, exact, fc, dev, host, freedIdle, 56*mb); }
            catch(const NoGpuMemory &e){ need2 = e.need; }
            check(!r0 && l0.empty() && !r1 && l1 == "q" && need == 56*mb && freeB == 40*mb && l2 == "q" && need2 == 24*mb + 56*mb &&
                  own.compBytes == 16*mb && own.comp && dev.empty(),
                  "V1 reserveDevice's extra: asked for when nothing grows (" + l0 + "|" + l1 + "), short of memory with less than it free (" +
                  std::to_string(need >> 20) + " MiB needed, " + std::to_string(freeB >> 20) + " free), counted with a buffer that grows (" +
                  std::to_string(need2 >> 20) + " MiB)");
            t.cuMemFree(fill);
            t.cuMemFree(own.comp);
        }
        // V2 nvCOMP's start in a context (nvStartExtra, nvStartRetry): the reserve once for a part whose codecs have not
        // all started, 16 MiB and 0.5 MiB a multiprocessor more while zstd's decompressor is among them; nvCOMP's CUDA
        // error at a first use is tried once more, a success then starts it, a second such error keeps it as unable to
        // start and throws the error that says so; once started, and for other statuses, nothing changes
        {
            Ctx c;
            c.sms = 80;
            device((uint64_t)1 << 30, 0);
            const uint64_t mib = (uint64_t)1 << 20;
            bool ok = c.nvZstd.load() == NvNotUsed && nvStartExtra(c, true, false) == 56*mib && nvStartExtra(c, true, true) == 56*mib &&
                      nvStartExtra(c, false, true) == 16*mib && nvStartExtra(c, false, false, true) == 16*mib && nvStartExtra(c, false, false) == 0 &&
                      nvStartNeed(c, true) == 56*mib && nvStartNeed(c, false) == 16*mib;
            {
                Ctx big;
                big.sms = 148;
                ok = ok && nvStartExtra(big, true, true, true) == 90*mib && nvStartExtra(big, false, true, true) == 16*mib;
            }
            // (each step made whatever the ones before gave, so that the state they leave is the same)
            const bool s1 = !nvStartRetry(c.nvZstd, 10, false, "zstd decompressor") && c.nvZstd.load() == NvNotUsed;
            const bool s2 = nvStartRetry(c.nvZstd, 1000, false, "zstd decompressor") && c.nvZstd.load() == NvNotUsed;
            const bool s3 = !nvStartRetry(c.nvZstd, 0, true, "zstd decompressor") && c.nvZstd.load() == NvStarted &&
                            nvStartExtra(c, true, false) == 0 && nvStartExtra(c, true, true) == 16*mib && nvStartExtra(c, true, false, true) == 16*mib;
            const bool s4 = !nvStartStale() && !nvStartRetry(c.nvZstd, 1000, false, "zstd decompressor") && c.nvZstd.load() == NvStarted;
            ok = ok && s1 && s2 && s3 && s4;
            std::string e;
            bool again = false;
            try{ again = nvStartRetry(c.nvComp, 1000, false, "zstd compressor"); nvStartRetry(c.nvComp, 1000, true, "zstd compressor"); }
            catch(const GpuFail &f){ e = f.what(); }
            ok = ok && again && c.nvComp.load() == NvCannotStart && c.nvDeflate.load() == NvNotUsed && &nvDecState(c, Deflate) == &c.nvDeflate &&
                 &nvDecState(c, Zstd) == &c.nvZstd && nvStartExtra(c, true, false, true) == 0;
            check(ok && e.rfind("GPU: nvCOMP's zstd compressor could not start on this GPU (status 1000 at its first use there, as when GPU "
                                "memory is short), and nvCOMP does not let it start there again in this process", 0) == 0 && !saysWorkMayRun(e) &&
                  nvCannotStartWhy("zstd decompressor").rfind("its zstd decompressor could not start on this GPU (status 1000 at its first use there", 0) == 0,
                  "V2 nvCOMP's start: the reserve once a part, scaled by the multiprocessors for zstd's decompressor (56 MiB on 80, 90 on "
                  "148), one more try after its CUDA error, started by a success, kept as unable to start after a second (\"" + e.substr(0, 90) + "...\")");
            // V3 after that failed start nvCOMP may hand its error to its next call, of any codec: a status 1000 of a
            // decompressor that has started is tried once more (once: the flag is taken), and a second one is the
            // caller's error, the decompressor still started
            const bool stale = nvStartStale();
            bool r1 = false, r2 = true, r3 = true;
            c.nvZstd.store(NvStarted);
            try{
                r1 = nvStartRetry(c.nvZstd, 1000, false, "zstd decompressor");
                r2 = nvStartRetry(c.nvZstd, 1000, true, "zstd decompressor");
                r3 = nvStartRetry(c.nvZstd, 1000, false, "zstd decompressor");
            }
            catch(const GpuFail &){}
            check(stale && r1 && !r2 && !r3 && !nvStartStale() && c.nvZstd.load() == NvStarted,
                  "V3 a status 1000 right after a failed start is tried once more although the decompressor has started (" +
                  std::to_string(stale) + std::to_string(r1) + std::to_string(r2) + std::to_string(r3) + ")");
        }
        // V4 one first use at a time of each part of nvCOMP in a context (NvStartGuard): a second call's guard for the same
        // decompressor waits until the first's start is made and its lock let go, and then holds nothing; a guard for a
        // part already started, or for another part, takes its lock at once or none
        {
            Ctx c;
            NvStartGuard g1;
            g1.take(c, true, false, false);
            const bool held1 = g1.held[0].owns_lock();
            std::atomic<bool> bDone{false};
            bool bHolds = true;
            double bWaited = 0;
            std::thread b([&](){
                const auto t = std::chrono::steady_clock::now();
                NvStartGuard g2;
                g2.take(c, true, false, false);
                bWaited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
                bHolds = g2.holds();
                bDone = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const bool waiting = !bDone.load();
            NvStartGuard g3;
            g3.take(c, false, true, true);   // (deflate's and the compressor's: other locks, at once)
            const bool other = g3.held[1].owns_lock() && g3.held[2].owns_lock() && !g3.held[0].owns_lock();
            g3.release();
            nvStartRetry(c.nvZstd, 0, false, "zstd decompressor");   // (the start made)
            g1.release();
            b.join();
            NvStartGuard g4;
            g4.take(c, true, false, false);
            check(held1 && waiting && other && bDone && !bHolds && bWaited >= 0.25 && !g4.holds() && !g1.holds(),
                  "V4 NvStartGuard: a second first use of zstd's decompressor in a context waits for the first's start (" +
                  std::to_string((int)(bWaited*1000)) + " ms) and then holds nothing; other parts' locks are taken at once");
        }
        // K1 to K6: the room lock of a context (Ctx::roomM), the memory its kernels need and the room of nvCOMP's start, with
        // a stand-in driver: a launch (l) that finds the kernels' memory let go takes kernelRoom bytes of the device back, and
        // fails with CUDA_ERROR_OUT_OF_MEMORY (o) where they are not free; a module's load (m, of the start's module) adds
        // moduleRoom to it, or is refused with moduleFails (n), when it lets go of the kernels' memory (letsGo), as the driver does
        {
            static uint64_t kernelRoom = 0, moduleRoom = 0;
            static bool kernelsThere = true, letsGo = false;
            static int moduleFails = 0, moduleError = 2;
            static std::atomic<int> allocMs{0};
            static std::string loadedPtx;
            static CUstream launchedOn = nullptr;
            Api k = t;
            k.cuStreamCreate = +[](CUstream*, unsigned) -> CUresult { log += 's'; return 1; };
            k.cuLaunchKernel = +[](CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream on, void**, void**) -> CUresult {
                launchedOn = on;
                if(!kernelsThere){
                    if(used + kernelRoom > capacity){ log += 'o'; return (CUresult)2; }
                    used += kernelRoom;
                    kernelsThere = true;
                }
                log += 'l';
                return 0;
            };
            k.cuModuleLoadDataEx = +[](CUmodule* m, const void* ptx, unsigned, int*, void**) -> CUresult {
                loadedPtx = (const char*)ptx;
                const bool room = moduleError != 2 || used + moduleRoom <= capacity;
                if(moduleFails > 0 || !room){
                    if(moduleFails > 0) moduleFails--;
                    if(letsGo && kernelsThere){ used -= kernelRoom; kernelsThere = false; }
                    log += 'n';
                    return (CUresult)moduleError;
                }
                used += moduleRoom;
                // (another one with each load, as a driver gives them)
                static uintptr_t loads = 0;
                *m = (CUmodule)(0x6000 + 0x10*loads++);
                log += 'm';
                return 0;
            };
            k.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult {
                log += 'q';
                *f = (size_t)(capacity - used);
                *tot = (size_t)capacity;
                return 0;
            };
            static CUresult (*plainAlloc)(CUdeviceptr*, size_t) = nullptr;
            plainAlloc = t.cuMemAlloc;
            k.cuMemAlloc = +[](CUdeviceptr* p, size_t n) -> CUresult {
                if(allocMs.load()) std::this_thread::sleep_for(std::chrono::milliseconds(allocMs.load()));
                return plainAlloc(p, n);
            };
            // (the size of the print buffer: set to what it is, or refused with signError once a kernel that prints has run; rounded: read back otherwise. The
            // piece (p) that a short start takes first, refused with pieceError (P), and its release (r), refused with backError (R), after which it stays
            // taken; or given back only later, with pieceStays)
            static int signError = 0, pieceError = 0, backError = 0;
            static uint64_t pieceTaken = 0;
            static bool pieceStays = false;
            static size_t printSize = 0, printRounded = 0;
            k.cuThreadExchangeStreamCaptureMode = +[](int*) -> CUresult { return 0; };
            k.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 0; return 0; };
            k.cuCtxGetLimit = +[](size_t* n, int) -> CUresult { *n = printSize; return 0; };
            k.cuCtxSetLimit = +[](int, size_t n) -> CUresult { log += 'g'; if(!signError) printSize = printRounded && n == 1048576 ? printRounded : n; return (CUresult)signError; };
            k.cuMemGetAllocationGranularity = +[](size_t* n, const void*, unsigned) -> CUresult { *n = (size_t)2 << 20; return 0; };
            k.cuMemCreate = +[](unsigned long long* h, size_t n, const void*, unsigned long long) -> CUresult {
                if(pieceError || used + n > capacity){ log += 'P'; return (CUresult)(pieceError ? pieceError : 2); }
                used += n;
                pieceTaken = n;
                *h = 1;
                log += 'p';
                return 0;
            };
            k.cuMemRelease = +[](unsigned long long) -> CUresult {
                log += backError ? 'R' : 'r';
                if(!backError && !pieceStays) used -= pieceTaken;
                return (CUresult)backError;
            };
            auto kernels = [](Ctx &c){ c.sms = 80; c.check = (CUfunction)(uintptr_t)0x7000; kernelsThere = true; letsGo = false; moduleFails = 0; moduleError = 2; };
            // K1 a reservation takes the kernels' memory back before it asks what is free, and so leaves it: of 281 MiB free
            // once it was let go, 250 of them the kernels', a buffer of 100 MiB is not made; one of 20 is. So does
            // growDeviceLater given the context
            {
                Ctx c;
                kernels(c);
                device((uint64_t)281 << 20, 0);
                kernelRoom = (uint64_t)250 << 20;
                kernelsThere = false;
                std::vector<uint64_t> dev, host;
                bool exact = false, freedIdle = false, threw = false;
                FreeCount fc;
                CUdeviceptr p = 0, q = 0;
                size_t have = 0, have2 = 0;
                const Want big{&p, &have, 100*mb, 100*mb}, small{&p, &have, 20*mb, 20*mb};
                try{ reserveDevice(&k, c, &big, 1, false, exact, fc, dev, host, freedIdle); } catch(const NoGpuMemory &e){ threw = e.freeB == 31*mb; }
                const std::string l1 = log;
                log.clear();
                fc = FreeCount();
                reserveDevice(&k, c, &small, 1, false, exact, fc, dev, host, freedIdle);
                const std::string l2 = log;
                log.clear();
                kernelsThere = false;
                used -= kernelRoom;
                CUresult failed = 0;
                const bool on1 = launchedOn == onStream;
                growDeviceLater(&k, q, have2, 100*mb, dev, &failed, true, false, &c, onOther);
                check(on1 && launchedOn == onOther && threw && l1 == "lq" && l2 == "lqa" && have == 20*mb && log == "lx" && failed == 2 && !q && kernelsThere,
                      "K1 a call that allocates takes the kernels' memory back before it asks what is free, never for its buffers, on the stream it is given (" + l1 + " " + l2 + " " + log + ")");
                k.cuMemFree(p);
            }
            // K2 one call at a time asks and takes: two at once that each find room for one alone, the driver slow to
            // give it: one is made, the other finds it too little, and the driver is asked for no buffer it lacks (x)
            {
                Ctx c;
                kernels(c);
                device((uint64_t)100 << 20, 0);
                allocMs = 60;
                std::atomic<int> made{0}, shortOf{0};
                std::vector<std::thread> two;
                for(int i = 0; i < 2; i++) two.emplace_back([&](){
                    std::vector<uint64_t> dev, host;
                    bool exact = false, freedIdle = false;
                    FreeCount fc;
                    CUdeviceptr p = 0;
                    size_t have = 0;
                    const Want w{&p, &have, 60*mb, 60*mb};
                    try{ reserveDevice(&k, c, &w, 1, false, exact, fc, dev, host, freedIdle); made++; }
                    catch(const NoGpuMemory &e){ if(e.freeB == 40*mb) shortOf++; }
                });
                for(auto &th : two) th.join();
                allocMs = 0;
                check(made == 1 && shortOf == 1 && log.find('x') == std::string::npos,
                      "K2 two reservations at once that each find room for one: one made, the other short at its question (" + log + ")");
            }
            // K3 the wait for the lock has a limit, after which the call goes on without it: a reservation made while
            // another thread holds the lock ends after CPPTIFF_GPU_TIMEOUT (0.4 s here), its buffer made; a call that finds
            // the lock let go in time has it; free, it is had at once
            {
                Ctx c;
                kernels(c);
                device((uint64_t)1 << 30, 0);
                const char* const was = std::getenv("CPPTIFF_GPU_TIMEOUT");
                const std::string kept = was ? was : "";
                setEnv("CPPTIFF_GPU_TIMEOUT", "0.4");
                RoomLock first(c);
                const bool had = first.holds();
                double waited = 0;
                bool made = false;
                std::thread b([&](){
                    std::vector<uint64_t> dev, host;
                    bool exact = false, freedIdle = false;
                    FreeCount fc;
                    CUdeviceptr p = 0;
                    size_t have = 0;
                    const Want w{&p, &have, 8*mb, 8*mb};
                    const auto t0 = std::chrono::steady_clock::now();
                    reserveDevice(&k, c, &w, 1, false, exact, fc, dev, host, freedIdle);
                    waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    made = have == 8*mb;
                });
                b.join();
                // (one limit for a call's waits: the second reservation of a call that has waited it out waits no more, and
                // its turn, beside another call under way, only what the lock's wait left)
                double both[2] = {0, 0}, turnS = 0;
                bool turned = true;
                std::thread w([&](){
                    WaitScope call;
                    for(double &secs : both){
                        RoomLock l;
                        const auto t0 = std::chrono::steady_clock::now();
                        l.take(c);
                        secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    }
                    CallInFlight self, other;
                    self.enter(c);
                    other.enter(c);
                    RoomTurn turn;
                    const auto t0 = std::chrono::steady_clock::now();
                    turned = turn.wait(c, 0.6);
                    turnS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                });
                w.join();
                // (a call that waited longer than the limit for its turn: 1 s for the lock still, once)
                setEnv("CPPTIFF_GPU_TIMEOUT", "3");
                double after[2] = {0, 0};
                std::thread u([&](){
                    WaitScope call;
                    call.spent = 35;
                    for(double &secs : after){
                        RoomLock l;
                        const auto t0 = std::chrono::steady_clock::now();
                        l.take(c);
                        secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    }
                });
                u.join();
                check(after[0] >= 0.95 && after[0] < 2.5 && after[1] < 0.1, "K3 a call that waited its limit out for its turn has 1 s for the lock still: " +
                      std::to_string((int)(after[0]*1000)) + " ms, then " + std::to_string((int)(after[1]*1000)));
                const bool one = both[0] >= 0.35 && both[1] < 0.1 && !turned && turnS < 0.45 && turnS > 0.05;
                bool got = false, still = true;
                std::thread d([&](){ RoomLock l; got = l.take(c, 5); });
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                first.release();
                d.join();
                still = first.holds();
                setEnv("CPPTIFF_GPU_TIMEOUT", was ? kept.c_str() : nullptr);
                check(one, "K3 one limit for all of a call's waits: " + std::to_string((int)(both[0]*1000)) + " ms for the lock, then " + std::to_string((int)(both[1]*1000)) +
                      ", and " + std::to_string((int)(turnS*1000)) + " of 600 for its turn");
                check(had && made && waited >= 0.35 && waited < 5 && got && !still && RoomLock(c).holds(),
                      "K3 a call that waits for the room lock goes on without it after its limit (" + std::to_string((int)(waited*1000)) + " ms), and has it where it is let go before");
            }
            // (a context whose kernels print or not: the sign; and what a start is counted to need, the sign asked where it is)
            auto fresh = [&](Ctx &c, const int sign){ kernels(c); c.api = &k; signError = sign; pieceError = backError = 0; pieceStays = false; printSize = 1048576; printRounded = 0; };
            const uint64_t mib = (uint64_t)1 << 20;
            // K4 the room of nvCOMP's start. In full: 16 MiB, and 40 more (80 multiprocessors) for zstd's decompressor; with as much free it is made at
            // once, a look and no module. By the smaller count (SmallerStart, on): 4 in place of the 16, and the 40 not where the sign says that they are
            // there; else our module's load takes them; then a piece as big as the need is had and given back, and the start made where it shows as free
            {
                kernelRoom = 250*mib;
                moduleRoom = 38*mib;
                uint64_t f = 0;
                Ctx c;
                fresh(c, 0);
                device(55*mib, 0);
                const bool a1 = startRoom(&k, c, true, f) == StartShort && f == 55*mib && log == "lq" && nvStartNeed(c, true) == 56*mib;
                device(56*mib, 0);
                const bool a2 = startRoom(&k, c, true, f) == StartReady && log == "lq" && !c.startModule && c.startMemory.load() == StartNotTaken;
                device(15*mib, 0);
                const bool a3 = startRoom(&k, c, false, f) == StartShort && log == "lq";
                device(16*mib, 0);
                const bool a4 = startRoom(&k, c, false, f) == StartReady && log == "lq" && nvStartExtra(c, false, false, true) == 16*mib;
                check(a1 && a2 && a3 && a4, "K4 nvCOMP's start counted in full: short with 55 MiB free, made at once with 56, deflate's with 16, no module loaded");
                // (no sign: 44, our module, then 4 of the 6 left)
                SmallerStart small;
                small.on = true;
                device(43*mib, 0);
                const bool b1 = nvStartExtra(c, true, false) == 44*mib && startRoom(&k, c, true, f) == StartShort && log == "glq";
                device(44*mib, 0);
                const bool b2 = startRoom(&k, c, true, f) == StartReady && log == "lqmqprq" && c.startMemory.load() == StartTaken && c.startModule && f == 6*mib &&
                                nvStartNeed(c, true) == 4*mib && loadedPtx.find("vprintf") != std::string::npos;
                const std::string l2 = log;
                // (a start again in that context: the module is there, no second one is loaded)
                const CUmodule its = c.startModule;
                device(6*mib, 0);
                const bool b4 = startRoom(&k, c, true, f) == StartReady && log == "lqprq" && c.startModule == its && c.startMemory.load() == StartTaken;
                check(b4, "K4 a second start after our module took its memory: a piece and no second module (" + log + ")");
                // (with room for the count in full nothing of it)
                Ctx d;
                fresh(d, 0);
                device(56*mib, 0);
                const bool b3 = startRoom(&k, d, true, f) == StartReady && log == "lq" && !d.startModule;
                check(b1 && b2 && b3, "K4 zstd's start by the smaller count, no sign: short with 43 MiB free, with 44 after our module and a piece of memory (" + l2 + "), with 56 at once");
                // (the sign: 4, no module; only while the count is the smaller one)
                Ctx e;
                fresh(e, 1);
                device(3*mib, 0);
                const bool c1 = nvStartExtra(e, true, false) == 4*mib && e.startMemory.load() == StartFree && startRoom(&k, e, true, f) == StartShort && log == "glq";
                device(4*mib, 0);
                const bool c2 = startRoom(&k, e, true, f) == StartReady && log == "lqprq" && !e.startModule;
                const std::string l3 = log;
                small.on = false;
                const bool c3 = nvStartNeed(e, true) == 56*mib && nvStartNeed(e, false) == 16*mib && nvStartExtra(e, false, false, true) == 16*mib;
                small.on = true;
                check(c1 && c2 && c3, "K4 with the sign: short with 3 MiB free, made with 4, a piece and no module (" + l3 + "); all else counts 56 and 16 there");
                // (deflate's: 4, no sign asked and no module)
                Ctx g;
                fresh(g, 0);
                device(4*mib, 0);
                const bool d1 = nvStartExtra(g, false, true) == 4*mib && startRoom(&k, g, false, f) == StartReady && log == "lqprq" && g.startMemory.load() == StartNotTaken;
                check(d1, "K4 deflate's start by the smaller count: with 4 MiB free, a piece and neither the sign nor the module (" + log + ")");
                // (a load that takes less than half of the 40: counted on, until the sign says that they are there)
                Ctx h;
                fresh(h, 0);
                moduleRoom = 0;
                device(44*mib, 0);
                const bool e1 = startRoom(&k, h, true, f) == StartReady && log == "lqmqprq" && h.startMemory.load() == StartOther && nvStartExtra(h, true, false) == 44*mib;
                const CUmodule itsH = h.startModule;
                device(44*mib, 0);
                const bool e3 = startRoom(&k, h, true, f) == StartReady && log == "lqprq" && h.startModule == itsH && h.startMemory.load() == StartOther;
                check(e3, "K4 a second start after a module whose load took nothing: a piece and no second module (" + log + ")");
                signError = 1;
                const bool e2 = nvStartExtra(h, true, false) == 4*mib && h.startMemory.load() == StartFree;
                moduleRoom = 38*mib;
                check(e1 && e2, "K4 a module whose load takes nothing: the 40 MiB counted on, until the sign says that they are there");
                // (memory refused after the sign: the driver can have let go of it, so it is counted again and a load takes it back. Once: the sign
                // isn't asked any more in that context)
                memoryRefused(h);
                const bool e4 = h.startMemory.load() == StartNotTaken && nvStartExtra(h, true, false) == 44*mib;
                device(44*mib, 0);
                const bool e5 = startRoom(&k, h, true, f) == StartReady && log == "lqmqprq" && h.startModule != itsH && h.startMemory.load() == StartTaken;
                const std::string l5 = log;
                const CUmodule second = h.startModule;
                memoryRefused(h);
                device(6*mib, 0);
                const bool e6 = nvStartExtra(h, true, false) == 4*mib && startRoom(&k, h, true, f) == StartReady && log == "lqprq" && h.startModule == second;
                check(e4 && e5 && e6, "K4 memory refused after the sign: counted again and taken by one more load (" + l5 + "), and by no third (" + log + ")");
                // (another error than CUDA_ERROR_INVALID_VALUE is no sign; nor is any asked where the driver has no relaxed capture mode)
                Ctx x, y;
                fresh(x, 400);
                const bool g1 = nvStartExtra(x, true, false) == 44*mib && x.startMemory.load() == StartNotTaken;
                Api old = k;
                old.cuThreadExchangeStreamCaptureMode = nullptr;
                fresh(y, 1);
                y.api = &old;
                log.clear();
                const bool g2 = nvStartExtra(y, true, false) == 44*mib && log.empty();
                check(g1 && g2, "K4 the sign is one error alone, and not asked for without the relaxed capture mode");
                // (eager module loading, which reads leave in full: 24 MiB more and zstd's 40 for the first codec, deflate's too; then 16)
                small.on = false;
                Ctx eager;
                fresh(eager, 0);
                eager.eager = true;
                const bool n1 = nvStartNeed(eager, true) == 80*mib && nvStartNeed(eager, false) == 80*mib && nvStartExtra(eager, false, true) == 80*mib &&
                                nvStartExtra(eager, false, false, true) == 80*mib;
                device(79*mib, 0);
                const int g8 = startRoom(&k, eager, false, f);
                device(80*mib, 0);
                const int g9 = startRoom(&k, eager, false, f);
                eager.nvDeflate.store(NvStarted);
                check(n1 && g8 == StartShort && g9 == StartReady && log == "lq" && nvStartNeed(eager, true) == 16*mib && nvStartNeed(eager, false) == 16*mib,
                      "K4 modules loaded eagerly: 80 MiB for the first start, 16 for the next");
            }
            // K5 memory refused. Our module's load: the kernels' memory, which it let go of, back at once, the start put off, the load not tried again in this
            // context, nor the sign asked: the 40 MiB can be gone. So after our kernels found no room, or a start of nvCOMP's failed. An error that is not want of
            // memory: the start goes on, the 40 counted
            {
                kernelRoom = 250*mib;
                moduleRoom = 38*mib;
                uint64_t f = 0;
                SmallerStart small;
                small.on = true;
                Ctx c;
                fresh(c, 0);
                device(300*mib, 250*mib);
                letsGo = true;
                moduleFails = 1;
                const int g1 = startRoom(&k, c, true, f);
                const std::string l1 = log;
                const bool ok1 = g1 == StartRefused && l1 == "lqnlq" && c.startMemory.load() == StartNotTaken && kernelsThere && used == 250*mib && f == 50*mib;
                letsGo = false;
                log.clear();
                const bool ok2 = startRoom(&k, c, true, f) == StartReady && log == "lqprq" && !c.startModule;
                const std::string l2 = log;
                signError = 1;
                log.clear();
                const bool ok3 = nvStartExtra(c, true, false) == 44*mib && log.empty();
                check(ok1 && ok2 && ok3, "K5 our module refused: the kernels' memory back at once, the start put off (" + l1 + "), then made without it (" + l2 + "), the sign not asked any more");
                Ctx e;
                fresh(e, 0);
                device(300*mib, 250*mib);
                moduleFails = 1;
                moduleError = 218;
                const bool ok4 = startRoom(&k, e, true, f) == StartReady && log == "lqnlqprq" && e.startMemory.load() == StartOther && nvStartNeed(e, true) == 44*mib;
                moduleError = 2;
                check(ok4, "K5 our module refused with another error than want of memory: the start goes on, its 40 MiB counted");
                // (the kernels' memory gone, taken by others: NoKernelMemory; and what the sign had said is forgotten)
                Ctx g;
                fresh(g, 1);
                const bool there = nvStartExtra(g, true, false) == 4*mib;
                device(300*mib, 250*mib);
                kernelsThere = false;
                bool gone = false;
                try{ startRoom(&k, g, true, f); } catch(const NoKernelMemory &x){ gone = std::string(x.what()) == "GPU: cuLaunchKernel: out of memory"; }
                const bool ok5 = there && gone && nvStartExtra(g, true, false) == 44*mib;
                kernelsThere = true;
                // (deflate's start failed here for good: zstd's counts the 40 again)
                Ctx h;
                fresh(h, 1);
                const bool was = nvStartExtra(h, true, false) == 4*mib;
                h.nvDeflate.store(NvCannotStart);
                const bool ok6 = was && nvStartExtra(h, true, false) == 44*mib;
                check(ok5 && ok6, "K5 after our kernels found no room, or a start failed, the sign counts no more");
            }
            // K8 the piece taken and given back before a short start: refused for want of memory, or not shown as free afterwards: the start put off, counted once a
            // read; the third in a process ends the asking, and 16 MiB are counted. A driver without one of the calls: 16. Refused with another error, or its
            // release refused: 16 from then on, each in a child process, as it lasts. The count in whole pages
            {
                uint64_t f = 0;
#if !defined(_WIN32)
                auto child = [&](const std::function<bool()> &does){
                    const pid_t pid = fork();
                    if(!pid) _exit(does() ? 0 : 1);
                    int how = 1;
                    return pid > 0 && waitpid(pid, &how, 0) == pid && WIFEXITED(how) && !WEXITSTATUS(how);
                };
                auto lasts = [&](const int refused, const int back){
                    Ctx c;
                    fresh(c, 0);
                    pieceError = refused;
                    backError = back;
                    SmallerStart small;
                    small.on = true;
                    device(100*mib, 90*mib);
                    const bool off = startRoom(&k, c, false, f) == StartShort && nvStartNeed(c, false) == 16*mib;
                    pieceError = backError = 0;
                    device(100*mib, 84*mib);
                    return off && startRoom(&k, c, false, f) == StartReady && log == "lq";
                };
                const bool other = child([&](){ return lasts(801, 0); }), release = child([&](){ return lasts(0, 1); });
                check(other && release, "K8 the piece refused with another error than want of memory, or its release: put off, and 16 MiB counted from then on");
                const bool rounded = child([&](){
                    Ctx c, d;
                    fresh(c, 0);
                    printRounded = 2097152;
                    SmallerStart small;
                    small.on = true;
                    log.clear();
                    const bool back = nvStartExtra(c, true, false) == 44*mib && log == "gg";
                    log.clear();
                    d.sms = 80;
                    d.api = &k;
                    return back && nvStartExtra(d, true, false) == 44*mib && log.empty();
                });
                check(rounded, "K8 a driver that rounds the print buffer's size: the size asked for again, and the sign not asked for any more");
#endif
                {
                    // (142 multiprocessors: 4 + 71 MiB, and the piece is made of pages of 2: 76. Counted as 75 it was asked for with 75 free, and refused)
                    Ctx odd;
                    fresh(odd, 0);
                    odd.sms = 142;
                    const uint64_t full = nvStartNeed(odd, true);
                    SmallerStart small;
                    small.on = true;
                    device(200*mib, 125*mib);
                    const bool off = startRoom(&k, odd, true, f) == StartShort && log == "lq";
                    device(200*mib, 124*mib);
                    check(full == 87*mib && nvStartNeed(odd, true) == 76*mib && off && startRoom(&k, odd, true, f) == StartReady,
                          "K8 the smaller count in whole pages, as its piece is: with a MiB less free nothing is loaded and no piece asked for (" + log + ")");
                }
                Ctx c;
                fresh(c, 0);
                auto read = [&](const bool twice){
                    SmallerStart small;
                    small.on = true;
                    device(100*mib, 94*mib);   // (6 free: 2 while the piece is taken)
                    const int g = startRoom(&k, c, false, f);
                    if(twice) startRoom(&k, c, false, f);
                    return g;
                };
                {
                    // (loadApi leaves cuMemCreate out where one of the other two is missing)
                    Api none = k;
                    none.cuMemCreate = nullptr;
                    Ctx w;
                    fresh(w, 0);
                    w.api = &none;
                    SmallerStart small;
                    small.on = true;
                    device(100*mib, 84*mib);
                    check(nvStartNeed(w, false) == 16*mib && startRoom(&none, w, false, f) == StartReady && log == "lq", "K8 a driver without the piece: 16 MiB counted, and none asked for");
                }
                pieceError = 2;
                const bool one_ = read(true) == StartShort && log == "lqPlqP";
                pieceError = 0;
                const bool made = read(false) == StartReady && log == "lqprq";
                pieceStays = true;
                const bool two = read(false) == StartShort && log == "lqprq";
                pieceStays = false;
                const bool still = read(false) == StartReady;
                pieceError = 2;
                const bool three = read(false) == StartShort;
                pieceError = 0;
                const bool over = read(false) == StartShort && log == "lq";
                SmallerStart small;
                small.on = true;
                check(one_ && made && two && still && three && over && nvStartNeed(c, false) == 16*mib,
                      "K8 the piece refused, twice in one read, then not shown as free, then refused: the start put off each time and made in between; after the third 16 MiB counted (" +
                      std::to_string(one_) + std::to_string(made) + std::to_string(two) + std::to_string(still) + std::to_string(three) + std::to_string(over) + ")");
            }
            // K6 launch: CUDA_ERROR_OUT_OF_MEMORY is NoKernelMemory, another error a plain GpuFail. kernelsBack: true once
            // the memory is there again, looked for each 2 ms with the lock let go in between; false after 0.1 s
            {
                Ctx c;
                kernels(c);
                kernelRoom = (uint64_t)250 << 20;
                device((uint64_t)300 << 20, (uint64_t)200 << 20);
                kernelsThere = false;
                bool noMem = false, other = false;
                try{ launch(&k, c.check, 1, 1, 1, 1, nullptr, nullptr); } catch(const NoKernelMemory&){ noMem = true; } catch(const GpuFail&){}
                Api bad = k;
                bad.cuLaunchKernel = +[](CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**) -> CUresult { return (CUresult)400; };
                try{ launch(&bad, c.check, 1, 1, 1, 1, nullptr, nullptr); } catch(const NoKernelMemory&){} catch(const GpuFail&){ other = true; }
                const auto t0 = std::chrono::steady_clock::now();
                const bool never = !kernelsBack(&k, c);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::atomic<bool> locked{false};
                std::thread th([&](){
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    RoomLock l;
                    locked = l.take(c, 0.05);
                    used = 0;
                });
                const bool back = kernelsBack(&k, c);
                th.join();
                check(noMem && other && never && s >= 0.09 && s < 5 && back && locked && kernelsThere,
                      "K6 a launch that finds no memory for the kernels: told apart, and that memory looked for for 0.1 s (" + std::to_string((int)(s*1000)) + " ms)");
                // (the text of a call that gives up then, once with the prefix; while work is set aside: L7, Q5b)
                std::string text;
                try{ throw NoKernelMemory("cuLaunchKernel: out of memory"); } catch(const NoKernelMemory &e){ text = NoKernelMemory(kernelsTakenText(e.what())).what(); }
                check(text == "GPU: cuLaunchKernel: out of memory; the GPU memory the driver keeps for running kernels was given up when the GPU ran out, and other code "
                              "has taken it: free GPU memory that other code holds (for example torch.cuda.empty_cache(), or CuPy's memory pool's free_all_blocks()) and try "
                              "again" && kernelsTakenText("x").rfind("x; the GPU memory ", 0) == 0,
                      "K6 the text of a call whose kernels' memory stays taken: \"" + text + "\"");
            }
            // K9 with nothing free (0 bytes, an answer and not a failed query) each of nvCOMP's starts is short, also for a
            // call lent all its buffers, which reserves the start's room alone: zstd's decompressor (no module loaded), deflate's
            // and the zstd compressor's
            {
                const char* const names[3] = {"zstd's decompressor", "deflate's decompressor", "the zstd compressor"};
                for(int i = 0; i < 3; i++){
                    Ctx c;
                    kernels(c);
                    kernelRoom = (uint64_t)250 << 20;
                    device(kernelRoom, kernelRoom);
                    const uint64_t need = nvStartExtra(c, i == 0, i == 1, i == 2);
                    std::vector<uint64_t> dev, host;
                    bool exact = false, freedIdle = false, shortOf = false;
                    FreeCount fc;
                    CUdeviceptr p = 0;
                    size_t have = 0;
                    const Want w{&p, &have, 0, 0};
                    try{ reserveDevice(&k, c, &w, 1, false, exact, fc, dev, host, freedIdle, need); }
                    catch(const NoGpuMemory &e){ shortOf = e.need == need && e.extra == need && !(e.freeB >> 20); }
                    // (and at the start itself, for a call that asked before the memory went)
                    uint64_t f = 0;
                    const bool start = i == 2 ? !startFits(askFreeMemory(&k, c), nvStartNeed(c, false)) : startRoom(&k, c, i == 0, f) == StartShort;
                    check(need && shortOf && start && !c.startModule && kernelsThere,
                          std::string("K9 nothing free: the start of ") + names[i] + " is short (" + (shortOf ? "" : "not ") + "at the reservation, " +
                          (start ? "" : "not ") + "at the start)");
                }
            }
        }
        // K7 a call that asks to wait at the parts that begin at units 5, 7, 5, 7, 5, 7 (back and forth, as no read does)
        // may wait at the first 5 and the first 7 and never again; without its turn at the first 5 alone
        {
            auto asked = [](const bool turnHad){
                RoomTurn t;
                std::string got;
                bool waited = false;
                t.held = turnHad;
                for(const size_t first : {5, 7, 5, 7, 5, 7}){
                    const bool may = t.mayWait(waited, first);
                    got += may ? '1' : '0';
                    if(may){
                        waited = true;
                        t.waitedAt = first;
                    }
                }
                t.held = false;
                return got;
            };
            const std::string with = asked(true), without = asked(false);
            check(with == "110000" && without == "100000", "K7 a call asking at units 5, 7, 5, 7, 5, 7 may wait " + with + " with its turn, " + without + " without");
        }
        // V5 the error of a call short of memory for nvCOMP's start says how much of what it needs is the start's
        {
            Ctx here;
            const uint64_t mb = (uint64_t)1 << 20;
            const std::string t = noMemoryText(&here, "read", 73*mb, 40*mb, true, true, false, false, 56*mb);
            const std::string w = noMemoryText(&here, "write", 16*mb, 3*mb, true, false, false, false, 16*mb);
            const std::string none = noMemoryText(&here, "read", 73*mb, 40*mb, true, true, false);
            check(t.find("Not enough GPU memory for this read (73 MiB more needed (56 MiB of it for nvCOMP's start on this GPU), 40 MiB free, "
                         "for its smallest part): ") == 0 &&
                  w.find("Not enough GPU memory for this write (16 MiB more needed (16 MiB of it for nvCOMP's start on this GPU), 3 MiB free): ") == 0 &&
                  none.find("nvCOMP") == std::string::npos,
                  "V5 noMemoryText names nvCOMP's start's share: \"" + t.substr(0, 110) + "\"");
        }
        // V6 the short second of a start found short of GPU memory (nvShortFor, nvShortNow) and its reason's words
        {
            Ctx here;
            const uint64_t mb = (uint64_t)1 << 20;
            const bool before = nvShortNow(here);
            nvShortFor(here, 0.2, 56*mb, 40*mb);
            const bool during = nvShortNow(here);
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const bool after = nvShortNow(here);
            const std::string why = nvStartShortWhy(here.nvShortNeed.load(), here.nvShortNeed.load(), here.nvShortFree.load());
            // (a call whose buffers and the start do not fit together where the start alone would: the combined need)
            const std::string both = nvStartShortWhy(136*mb, 56*mb, 100*mb);
            check(!before && during && !after && why == "GPU memory is too short for nvCOMP's start on this GPU (40 MiB free of the 56 MiB its first use "
                  "there needs once, which nvCOMP takes from the GPU itself, not from memory that PyTorch or CuPy caches); it is tried again once that "
                  "much is free", "V6 the short second: not before, set for 0.2 s, over after it; the reason: \"" + why.substr(0, 90) + "...\"");
            // (the same second for a read's buffers beside the start: for reads as big or bigger alone, not for smaller ones, nor
            // for writes, which look at nvShortNow)
            Ctx beside;
            const bool none = nvBesideNow(beside, 32*mb);
            nvBesideFor(beside, 0.2, 32*mb, 136*mb, 56*mb, 100*mb);
            const bool same = nvBesideNow(beside, 32*mb), bigger = nvBesideNow(beside, 64*mb), smaller = nvBesideNow(beside, 32*mb - 1), plain = nvShortNow(beside);
            const std::string said = nvStartShortWhy(beside.nvBesideNeed.load(), beside.nvBesideStart.load(), beside.nvBesideFree.load());
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const bool over = !nvBesideNow(beside, 32*mb);
            nvBesideFor(beside, 0.2, 0, 136*mb, 56*mb, 100*mb);
            check(!none && same && bigger && !smaller && !plain && over && said == both && !nvBesideNow(beside, 0),
                  "V6 the short second beside a read's buffers: for reads of its size and bigger, not for smaller ones nor for writes, over after it");
            // (a need that is the start's alone, with more free than it, as the short second reports it: the start-alone form)
            const std::string alone = nvStartShortWhy(56*mb, 56*mb, 100*mb);
            check(alone.find("(100 MiB free of the 56 MiB its first use there needs once") != std::string::npos,
                  "V6 a need that is the start's alone gives the start-alone reason: \"" + alone.substr(0, 120) + "...\"");
            check(both.find("100 MiB free of the 56 MiB") == std::string::npos && both.find("100 MiB free of the 136 MiB they need together, 56 MiB of it") != std::string::npos,
                  "V6 the reason where the start alone has room but not beside the call's buffers names the combined need: \"" + both.substr(0, 150) + "...\"");
        }
        // V7 the short second's rules (shortSecondRule): a lending call not yet asked for the give-back goes
        // through, and is asked once (giveBackKinds); after that, a lending call asks the free memory once (ShortAsk),
        // nvCOMP where it holds the start (startFits: a failed query, 0, counts as room); a call that lends nothing takes
        // the host without asking (ShortHost); each codec on its own
        {
            Ctx here;
            const bool want[3] = {true, false, false};
            const int r0 = shortSecondRule(here, true, 0);
            const std::string k1 = giveBackKinds(here, true, want);
            const std::string k2 = giveBackKinds(here, true, want);
            const int r1 = shortSecondRule(here, true, 0), rd = shortSecondRule(here, true, 1), rn = shortSecondRule(here, false, 0);
            const bool fits = startFits(0, 56) && startFits(56, 56) && startFits(80, 56) && !startFits(40, 56);
            check(r0 == ShortGoThrough && k1 == "zstd decompressor" && k2.empty() && r1 == ShortAsk && rd == ShortGoThrough && rn == ShortHost && fits,
                  "V7 the short second: a lending call before the give-back " + std::to_string(r0) + " (0: through), the words \"" + k1 + "\" then \"" +
                  k2 + "\", after it " + std::to_string(r1) + " (1: asks once), deflate's still " + std::to_string(rd) + ", a call lending nothing " +
                  std::to_string(rn) + " (2: host); startFits " + (fits ? "right" : "WRONG"));
        }
        // M4 dropDevice: the GPU buffers let go, the pinned ones, the stream and the events kept
        {
            Slot s;
            s.comp = 0x10; s.dec = 0x20; s.temp = 0x30; s.work = 0x40;
            s.compBytes = s.decBytes = s.tempBytes = s.workBytes = mb;
            s.host = (uint8_t*)(uintptr_t)0x50; s.small = (uint8_t*)(uintptr_t)0x60;
            s.stream = (CUstream)(uintptr_t)0x70; s.done = (CUevent)(uintptr_t)0x80;
            std::vector<uint64_t> dev;
            dropDevice(s, dev);
            WriteSlot w;
            w.in = 0x11; w.out = 0x21; w.temp = 0x31; w.work = 0x41; w.packed = 0x51;
            w.inBytes = w.outBytes = w.tempBytes = w.workBytes = w.packedBytes = mb;
            w.host = (uint8_t*)(uintptr_t)0x61; w.tab = (uint8_t*)(uintptr_t)0x71; w.res = (uint8_t*)(uintptr_t)0x81;
            w.stream = (CUstream)(uintptr_t)0x91; w.done = (CUevent)(uintptr_t)0xA1; w.sharedDone = (CUevent)(uintptr_t)0xB1;
            std::vector<uint64_t> wdev;
            dropDevice(w, wdev);
            check(!s.comp && !s.dec && !s.temp && !s.work && !s.compBytes && !s.decBytes && !s.tempBytes && !s.workBytes && dev.size() == 4 &&
                  s.host && s.small && s.stream && s.done && !w.in && !w.out && !w.temp && !w.work && !w.packed && !w.inBytes && !w.packedBytes &&
                  wdev.size() == 5 && w.host && w.tab && w.res && w.stream && w.done && w.sharedDone,
                  "M4 dropDevice (read and write slots): the GPU buffers in dev, pointers and sizes 0, pinned buffers, stream and events kept");
            w.host = w.tab = w.res = nullptr;   // (stand-in addresses: the destructor frees only enc)
        }
        // M5 freeOrKeep with idle; freesNow
        {
            Ctx c;
            device((uint64_t)1 << 30, 0);
            c.slots.emplace_back(new Slot());
            Slot &s = *c.slots.back();
            s.comp = give(8*mb); s.compBytes = 8*mb;
            std::vector<uint64_t> dev{(uint64_t)give(mb)}, host;
            freeOrKeep(&t, c, dev, host, false, 0, false, false);
            const bool kept = s.comp != 0;
            dev = {(uint64_t)give(mb)};
            freeOrKeep(&t, c, dev, host, false, 0, false, true);
            check(kept && !s.comp && !s.compBytes && live.empty(), "M5 freeOrKeep: an idle slot's GPU buffers stay without idle, and are freed with the call's with it");
            const bool f0 = freesNow(c);
            bool f1 = false, f2 = true;
            {
                CallInFlight one; one.enter(c);
                f1 = freesNow(c);
                {
                    CallInFlight two; two.enter(c);
                    f2 = freesNow(c);
                }
            }
            check(f0 && f1 && !f2, "M5 freesNow: true with no call or one under way, false with two");
        }
        // M6 RoomTurn
        {
            Ctx m6;
            {
                CallInFlight self, stays; self.enter(m6); stays.enter(m6);
                RoomTurn rt;
                const auto t0 = std::chrono::steady_clock::now();
                const bool got = rt.wait(m6, 0.2);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                check(!got && dt >= 0.2 && m6.callsWaiting.load() == 0, "M6 RoomTurn::wait(0.2) beside a call that stays: false after " + std::to_string(dt) +
                      " s, no call counted as waiting after");
            }
            {
                CallInFlight self; self.enter(m6);
                std::thread ends([&](){ CallInFlight other; other.enter(m6); std::this_thread::sleep_for(std::chrono::milliseconds(50)); });
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                RoomTurn rt;
                const bool got = rt.wait(m6, 5);
                ends.join();
                check(got, "M6 RoomTurn::wait beside a call that ends after 50 ms: its turn");
            }
            {
                // (two waiters and no other call: one gets its turn, the other only once the first's RoomTurn is gone)
                std::atomic<int> turns{0};
                std::chrono::steady_clock::time_point gotAt[2], releasedAt[2];
                bool got[2] = {false, false};
                std::atomic<int> ready{0};
                auto waiter = [&](int i){
                    CallInFlight self; self.enter(m6);
                    ready++;
                    while(ready.load() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    {
                        RoomTurn rt;
                        got[i] = rt.wait(m6, 5);
                        gotAt[i] = std::chrono::steady_clock::now();
                        turns++;
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        releasedAt[i] = std::chrono::steady_clock::now();
                    }
                };
                std::thread a(waiter, 0), b(waiter, 1);
                a.join();
                b.join();
                const int first = gotAt[0] < gotAt[1] ? 0 : 1;
                check(got[0] && got[1] && gotAt[1 - first] >= releasedAt[first] && m6.callsWaiting.load() == 0,
                      "M6 two waiters and no other call: both get their turn, the second only after the first's RoomTurn is gone");
            }
#if defined(__linux__) && defined(__GLIBC__)
            {
                // (a thread that the program ends from outside in either wait: nothing it counted stays, and two calls go beside each other as before)
                struct In { Ctx &c; std::atomic<bool> on{false}; } in{m6};
                CallInFlight stays; stays.enter(m6);
                const bool gone = endedInside([](void* a) -> void* { In &i = *(In*)a; CallInFlight self; self.enter(i.c); RoomTurn rt; rt.wait(i.c, 30); return nullptr; }, &in, [&]{ return m6.callsWaiting.load() > 0; });
                CallInFlight self; self.enter(m6);
                RoomTurn rt;
                const bool frees = freesNow(m6), got = rt.wait(m6, 0.2);
                check(gone && !m6.callsWaiting.load() && !frees && !got, std::string("M6 a call whose thread is ended from outside in RoomTurn::wait: ")+(gone ? "gone" : "still there")+", "+std::to_string(m6.callsWaiting.load())+
                      " counted as waiting; of two calls after it one "+(frees ? "takes itself to be alone" : "sees the other")+(got ? " and has the turn beside it" : ""));
            }
#endif
            {
                const int before = callsInFlightCount();
                CallInFlight cf;
                cf.end();
                cf.end();
                check(callsInFlightCount() == before, "M6 CallInFlight::end() twice counts the call off once");
            }
            check(callsInFlightCount() == calls0, "M6 the count of calls back to where it was");
        }
        // M7 noMemoryText
        {
            const std::string want = "Not enough GPU memory for this read (57 MiB more needed, 17 MiB free, for its smallest part): cpp-tiff freed its own "
                                     "kept GPU buffers first; free GPU memory that other code holds: memory cached by PyTorch or CuPy counts as used until "
                                     "torch.cuda.empty_cache() or cupy.get_default_memory_pool().free_all_blocks() gives it back (in MATLAB, clear gpuArrays "
                                     "that are no longer needed)";
            Ctx here;
            const std::string r = noMemoryText(&here, "read", 57*mb, 17*mb, true, true, false);
            const std::string busyT = noMemoryText(&here, "read", 57*mb, 17*mb, false, true, false);
            const std::string notSmallest = noMemoryText(&here, "read", 57*mb, 17*mb, true, false, false);
            const std::string several = noMemoryText(&here, "read", 57*mb, 17*mb, true, true, true);
            const std::string w = noMemoryText(&here, "write", 57*mb - 5, 17*mb + 5, true, true, true);
            Ctx elsewhere;
            elsewhere.slots.emplace_back(new Slot());
            Slot &sa = *elsewhere.slots.back();
            sa.stream = streamAnswering(600);
            sa.busy = true;
            setAside(&t, elsewhere, sa);
            // (the reason is the call's own context's: a slot set aside elsewhere is not why its buffers were not freed)
            const std::string lostT = noMemoryText(&elsewhere, "read", 57*mb, 17*mb, false, true, false);
            const std::string besideLost = noMemoryText(&here, "read", 57*mb, 17*mb, false, true, false);
            const std::string noCtx = noMemoryText(nullptr, "read", 57*mb, 17*mb, false, true, false);
            sa.stream = streamAnswering(0);
            lostWorkPendingLocked(&t, elsewhere);
            check(besideLost == busyT && noCtx == busyT && lostT != busyT,
                  "L4 noMemoryText gives a slot set aside as the reason only for the context it is set aside in");
            check(r == want, "M7 noMemoryText of a read that freed: \"" + r + "\"");
            check(busyT.find("cpp-tiff could not free its own kept GPU buffers while other GPU reads or writes were under way (gpu_release_buffers() frees them "
                             "between calls); free GPU memory") != std::string::npos &&
                  lostT.find("cpp-tiff could not free its own kept GPU buffers while the work of a call that timed out may still run; GPU memory that "
                             "PyTorch or CuPy cache on this GPU cannot be given back until that work ends") != std::string::npos &&
                  notSmallest.find("(57 MiB more needed, 17 MiB free): ") != std::string::npos && several == want + ", or read fewer files at a time" &&
                  w.rfind("Not enough GPU memory for this write (57 MiB more needed, 17 MiB free, for its smallest part): ", 0) == 0 &&
                  w.find(", or write on the CPU from a copy of the data in host memory") == w.size() - std::strlen(", or write on the CPU from a copy of the data in host memory") &&
                  w.find("fewer files") == std::string::npos &&
                  noMemoryText(&here, "read", 5*mb - 3, 5*mb + 7, true, true, false).find(
                      "(5 MiB needed; the driver reported 5 MiB free but could not allocate it, for its smallest part): ") != std::string::npos,
                  "M7 noMemoryText's variants: not freed beside other calls, with a slot set aside, not its smallest part, several files, a write, an allocation that failed with enough reported free");
            bool any = false;
            for(const std::string &x : {r, busyT, notSmallest, several, w, lostT}) any = any || saysWorkMayRun(x) || isGpuText(x);
            check(!any, "M7 none of them says that work may still run, nor has the GPU prefix (it is thrown as GpuFail)");
        }
        // M8 growDeviceLater: out of memory without failed throws NoGpuMemory (a GpuFail); another error a GpuFail naming
        // cuMemAlloc; exact makes the bytes asked
        {
            device((uint64_t)1 << 30, ((uint64_t)1 << 30) - 2*mb);
            CUdeviceptr p = 0;
            size_t have = 0;
            std::vector<uint64_t> later;
            bool noMem = false, gpu = false;
            uint64_t n = 0;
            try{ growDeviceLater(&t, p, have, 8*mb, later); }
            catch(const NoGpuMemory &x){ noMem = true; n = x.need; }
            try{ growDeviceLater(&t, p, have, 8*mb, later); } catch(const GpuFail&){ gpu = true; }
            Api e = t;
            e.cuMemAlloc = +[](CUdeviceptr*, size_t) -> CUresult { return (CUresult)1; };
            bool other = false, otherNoMem = false;
            try{ growDeviceLater(&e, p, have, 8*mb, later); }
            catch(const NoGpuMemory&){ otherNoMem = true; }
            catch(const GpuFail &x){ other = std::string(x.what()).find("cuMemAlloc") != std::string::npos; }
            device((uint64_t)1 << 30, 0);
            const bool grew = growDeviceLater(&t, p, have, 8*mb + 3, later, nullptr, true);
            check(noMem && n == 10*mb && gpu && other && !otherNoMem && grew && have == 8*mb + 3,
                  "M8 growDeviceLater: out of memory throws NoGpuMemory (" + std::to_string(n >> 20) + " MiB), still a GpuFail; another error a GpuFail naming "
                  "cuMemAlloc; exact makes the bytes asked");
        }
#if !defined(_WIN32)
        // M9 noteHostForMemory: one line, once
        {
            std::string why0;
            const bool noted0 = nvcompNoted(&why0);
            std::fflush(stderr);
            FILE* tf = std::tmpfile();
            const int saved = dup(2);
            if(tf) dup2(fileno(tf), 2);
            noteHostForMemory(123*mb - 7, 45*mb + 9);
            noteHostForMemory(1, 1);
            std::fflush(stderr);
            dup2(saved, 2);
            close(saved);
            std::string text;
            if(tf){
                std::rewind(tf);
                char buf[1024];
                size_t k;
                while((k = std::fread(buf, 1, sizeof buf, tf)) > 0) text.append(buf, k);
                std::fclose(tf);
            }
            std::string why1;
            const bool noted1 = nvcompNoted(&why1);
            check(std::count(text.begin(), text.end(), '\n') == 1 &&
                  text.find("cpp-tiff: a GPU write compressed its zstd strips on the CPU, since the GPU had too little memory for nvCOMP's compressor "
                            "(123 MiB more needed, 45 MiB free); CPPTIFF_GPU_STRICT=1 makes such writes fail instead") == 0 && noted0 == noted1 && why0 == why1,
                  "M9 noteHostForMemory says it once, with both sizes, and leaves nvcompNoted as it was: \"" + text + "\"");
        }
#endif
    }
    // X1 to X4, X6: calls under way, the frees and the turn per context (two Ctx, A and B, with stand-in tables; "a call
    // in X" = a CallInFlight that entered X)
    {
        using clk = std::chrono::steady_clock;
        auto secs = [](clk::time_point t0){ return std::chrono::duration<double>(clk::now() - t0).count(); };
        const int p0 = callsInFlightCount();
        // X1 CallInFlight
        {
            Ctx A;
            bool ok = true;
            {
                CallInFlight cf;
                ok = ok && callsInFlightCount() == p0 + 1 && A.callsInFlight.load() == 0;
                cf.enter(A);
                ok = ok && A.callsInFlight.load() == 1;
                cf.enter(A);
                ok = ok && A.callsInFlight.load() == 1;
                cf.end();
                ok = ok && A.callsInFlight.load() == 0 && callsInFlightCount() == p0;
            }
            ok = ok && A.callsInFlight.load() == 0 && callsInFlightCount() == p0;
            { CallInFlight never; ok = ok && callsInFlightCount() == p0 + 1; }
            check(ok && callsInFlightCount() == p0 && A.callsInFlight.load() == 0,
                  "X1 CallInFlight: counted in the process when made, in A from enter (once), both lowered once by end; one that never entered lowers only the process's");
        }
        // X2 freesNow per context
        {
            static Api t{};
            t.cuStreamQuery = query;
            Ctx A, B;
            bool ok;
            {
                CallInFlight a1, b1; a1.enter(A); b1.enter(B);
                ok = freesNow(A) && freesNow(B);
                CallInFlight a2; a2.enter(A);
                ok = ok && !freesNow(A) && freesNow(B);
            }
            bool withWaiter = false;
            {
                CallInFlight a1; a1.enter(A);
                std::atomic<bool> go{false};
                std::thread w([&](){ CallInFlight cf; cf.enter(A); RoomTurn rt; go = true; rt.wait(A, 0.3); });
                const auto t0 = clk::now();
                while(A.callsWaiting.load() < 1 && secs(t0) < 5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                withWaiter = freesNow(A);
                a1.end();
                w.join();
            }
            B.slots.emplace_back(new Slot());
            Slot &sa = *B.slots.back();
            sa.stream = streamAnswering(600);
            sa.busy = true;
            setAside(&t, B, sa);
            const bool setAsideInB = freesNow(A) && !freesNow(B) && setAsideIn(B) && !setAsideIn(A);
            sa.stream = streamAnswering(0);
            lostWorkPendingLocked(&t, B);
            check(ok && withWaiter && setAsideInB && B.lostCount.load() == 0 && freesNow(B),
                  "X2 freesNow: a call in A and one in B: true for both; a second in A: false for A, true for B; a waiting call in A does not count; "
                  "L1 a slot set aside in B makes it false for B and leaves it true for A");
        }
        // X3 freeOrKeep at the end of a call in A beside calls in B (frees now) and in A (kept for later)
        {
            static int frees = 0;
            Api t{};
            t.cuMemFree = +[](CUdeviceptr) -> CUresult { frees++; return 0; };
            Ctx A, B;
            frees = 0;
            {
                CallInFlight self, other; self.enter(A); other.enter(B);
                std::vector<uint64_t> dev{0x77}, host;
                freeOrKeep(&t, A, dev, host);
            }
            const bool freedBesideB = frees == 1 && A.laterDev.empty();
            {
                CallInFlight self, other; self.enter(A); other.enter(A);
                std::vector<uint64_t> dev{0x78}, host;
                freeOrKeep(&t, A, dev, host);
            }
            check(freedBesideB && frees == 1 && A.laterDev.size() == 1, "X3 freeOrKeep in A: frees now beside a call in B, keeps for later beside another call in A");
            A.laterDev.clear();
        }
        // X4 RoomTurn per context
        {
            Ctx A, B;
            std::atomic<bool> stop{false};
            std::thread busyB([&](){ while(!stop.load()){ CallInFlight cf; cf.enter(B); std::this_thread::sleep_for(std::chrono::milliseconds(2)); } });
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            double tA = 0;
            bool gotA = false;
            {
                CallInFlight cf; cf.enter(A);
                RoomTurn rt;
                const auto t0 = clk::now();
                gotA = rt.wait(A, 5);
                tA = secs(t0);
            }
            stop = true;
            busyB.join();
            bool stays = true;
            double tStay = 0;
            {
                CallInFlight self, other; self.enter(A); other.enter(A);
                RoomTurn rt;
                const auto t0 = clk::now();
                stays = rt.wait(A, 0.2);
                tStay = secs(t0);
            }
            // (waiters in A and in B, each alone in its context and holding its turn for 200 ms: both get their turns at once,
            // neither held by the other's; the bars leave room for timers of 15.6 ms, as Windows' default)
            bool both[2] = {false, false};
            std::thread wa([&](){ CallInFlight cf; cf.enter(A); RoomTurn rt; both[0] = rt.wait(A, 5); std::this_thread::sleep_for(std::chrono::milliseconds(200)); });
            std::thread wb([&](){ CallInFlight cf; cf.enter(B); RoomTurn rt; both[1] = rt.wait(B, 5); std::this_thread::sleep_for(std::chrono::milliseconds(200)); });
            const auto t1 = clk::now();
            wa.join();
            wb.join();
            const double tBoth = secs(t1);
            check(gotA && tA < 0.2 && !stays && tStay >= 0.2 && both[0] && both[1] && tBoth < 0.39,
                  "X4 RoomTurn in A: its turn in " + std::to_string(tA) + " s beside back-to-back calls in B; false after " + std::to_string(tStay) +
                  " s beside another call in A; waiters in A and B both get their turns at once (" + std::to_string(tBoth) + " s for both)");
        }
        // X6 releaseBuffers: back at once while a call is under way in A or in B; else A's and B's buffers freed, each with
        // its own context current
        {
            static CUcontext current = nullptr;
            static std::vector<std::pair<uintptr_t, uintptr_t>> freed;   // (context current, address)
            static uintptr_t nextAddr = 0;
            Api x{};
            x.cuStreamQuery = query;
            x.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 0; return 0; };
            x.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult { *v = what == 75 ? 7 : what == 76 ? 0 : 80; return 0; };
            x.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { *p = (CUdeviceptr)(((uintptr_t)current << 8) | ++nextAddr); return 0; };
            x.cuMemFree = +[](CUdeviceptr p) -> CUresult { freed.push_back({(uintptr_t)current, (uintptr_t)p}); return 0; };
            x.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
            x.cuPointerGetAttribute = +[](void* v, int, CUdeviceptr p) -> CUresult { *(unsigned long long*)v = (unsigned long long)p; return 0; };
            x.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned, int*, void**) -> CUresult { *m = (CUmodule)(uintptr_t)0x6000; return 0; };
            x.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7000; return 0; };
            x.cuCtxPushCurrent = +[](CUcontext c) -> CUresult { current = c; return 0; };
            x.cuCtxPopCurrent = +[](CUcontext* c) -> CUresult { if(c) *c = current; current = nullptr; return 0; };
            current = (CUcontext)(uintptr_t)0xA1;
            Ctx* A = nullptr;
            Ctx* B = nullptr;
            try{ A = &context(&x, current); } catch(const Fail&){}
            current = (CUcontext)(uintptr_t)0xB1;
            try{ B = &context(&x, current); } catch(const Fail&){}
            current = nullptr;
            bool ok = A && B;
            if(ok){
                for(Ctx* c : {A, B}){
                    c->slots.emplace_back(new Slot());
                    c->slots.back()->comp = (CUdeviceptr)(((uintptr_t)c->ctx << 8) | 0xF1);
                    c->slots.back()->compBytes = 1;
                    c->writeSlots.emplace_back(new WriteSlot());
                    c->writeSlots.back()->in = (CUdeviceptr)(((uintptr_t)c->ctx << 8) | 0xF2);
                    c->writeSlots.back()->inBytes = 1;
                }
                for(Ctx* c : {A, B}){
                    CallInFlight cf; cf.enter(*c);
                    freed.clear();
                    releaseBuffers(&x);
                    ok = ok && freed.empty() && A->slots.back()->comp && B->slots.back()->comp;
                }
                freed.clear();
                releaseBuffers(&x);
                int own = 0;
                for(const auto &f : freed) own += (f.second >> 8) == f.first;
                ok = ok && freed.size() == 4 && own == 4 && !A->slots.back()->comp && !B->slots.back()->comp && !A->writeSlots.back()->in;
            }
            check(ok, "X6 releaseBuffers: nothing while a call is under way in A or in B; else A's and B's buffers freed, each with its own context current (" +
                  std::to_string(freed.size()) + " frees)");
            // L5, L6: work set aside in A holds up A only (a slot of A set aside whose stream stays busy, buffers in both)
            bool l5 = false, l6 = false;
            std::string eA, tB1, tB2, tA1, tBmid, tBd1, tBd2, tK1, tK2;
            bool dStale = false;
            size_t n1 = 0, n2 = 0;
            if(ok){
                for(Ctx* c : {A, B}){
                    c->slots.back()->comp = (CUdeviceptr)(((uintptr_t)c->ctx << 8) | 0xF3);
                    c->slots.back()->compBytes = 1;
                }
                A->slots.emplace_back(new Slot());
                Slot &sa = *A->slots.back();
                sa.stream = streamAnswering(600);
                sa.comp = (CUdeviceptr)(((uintptr_t)A->ctx << 8) | 0xF4);
                sa.compBytes = 1;
                sa.busy = true;
                setAside(&x, *A, sa);
                A->freeKnown = (uint64_t)1 << 30;
                B->freeKnown = (uint64_t)1 << 30;
                // L5 the check every call makes first: A's calls fail at once, B's and a new context's go on
                current = A->ctx;
                try{ context(&x, current); } catch(const Fail &e){ eA = e.what(); }
                current = B->ctx;
                Ctx* b2 = nullptr;
                try{ b2 = &context(&x, current); } catch(const Fail&){}
                current = (CUcontext)(uintptr_t)0xC1;
                Ctx* C = nullptr;
                try{ C = &context(&x, current); } catch(const Fail&){}
                current = nullptr;
                l5 = eA == gpuText(lostWorkText) && b2 == B && C && C != A && C != B && setAsideIn(*A) && !setAsideIn(*B) && !freesNow(*A) && freesNow(*B);
                // (L7: the error of a call short of memory in B leaves out torch.cuda.empty_cache(), which would wait for A)
                tB1 = noMemoryText(B, "read", 57 << 20, 17 << 20, false, true, false);
                // (L7: a call short of memory in A itself, whose work is still pending: the advice for its own context)
                tA1 = noMemoryText(A, "read", 57 << 20, 17 << 20, false, true, false);
                tK1 = kernelsTakenText("x");
                // L6 releaseBuffers: B's buffers freed with B current and its free memory forgotten, nothing of A's
                freed.clear();
                releaseBuffers(&x);
                n1 = freed.size();
                int ofB = 0, ofA = 0;
                for(const auto &f : freed){
                    ofB += f.first == (uintptr_t)B->ctx && (f.second >> 8) == f.first;
                    ofA += (f.second >> 8) == (uintptr_t)A->ctx;
                }
                const bool part = ofB == 1 && ofA == 0 && n1 == 1 && A->slots[0]->comp && sa.comp && sa.lost && !B->slots.back()->comp &&
                                  freeMemoryKnown(*B) == 0 && freeMemoryKnown(*A) == (uint64_t)1 << 30;
                // (once A's work has ended: its slot back to use, and its buffers freed like any other's)
                sa.stream = streamAnswering(0);
                // (L7: the error asks A whether its work has ended, before anything else looks at A)
                tBmid = noMemoryText(B, "read", 57 << 20, 17 << 20, false, true, false);
                freed.clear();
                releaseBuffers(&x);
                n2 = freed.size();
                int ofA2 = 0;
                for(const auto &f : freed) ofA2 += f.first == (uintptr_t)A->ctx && (f.second >> 8) == f.first;
                current = A->ctx;
                Ctx* a2 = nullptr;
                try{ a2 = &context(&x, current); } catch(const Fail&){}
                current = nullptr;
                l6 = part && a2 == A && !sa.lost && !sa.dead && !setAsideIn(*A) && ofA2 == 2 && n2 == 2 && !sa.comp && freeMemoryKnown(*A) == 0;
                tB2 = noMemoryText(B, "read", 57 << 20, 17 << 20, false, true, false);
                tK2 = kernelsTakenText("x");
                // (L7: a context D with a slot set aside whose work is pending, then D destroyed (its sentinel another
                // allocation's): it counts until then, and not after, and is marked stale)
                current = (CUcontext)(uintptr_t)0xD1;
                Ctx* D = nullptr;
                try{ D = &context(&x, current); } catch(const Fail&){}
                current = nullptr;
                if(D){
                    D->slots.emplace_back(new Slot());
                    Slot &sd = *D->slots.back();
                    sd.stream = streamAnswering(600);
                    sd.busy = true;
                    setAside(&x, *D, sd);
                    tBd1 = noMemoryText(B, "read", 57 << 20, 17 << 20, false, true, false);
                    D->sentinelId ^= 1;
                    tBd2 = noMemoryText(B, "read", 57 << 20, 17 << 20, false, true, false);
                    dStale = D->stale;
                }
            }
            check(l5, "L5 work set aside in A: a call in A fails at once with the lost-work error, calls in B and in a context set up now go on (\"" + eA + "\")");
            check(l6, "L6 releaseBuffers beside work set aside in A: B's buffers freed, B current, nothing of A's (" + std::to_string(n1) +
                  " frees); once A's work has ended, A's too (" + std::to_string(n2) + " frees)");
            const std::string cupyFree = "until cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot";
            check(!tB1.empty() && tB1.find("until torch.cuda.empty_cache()") == std::string::npos &&
                  tB1.find("torch.cuda.empty_cache() would wait for it") != std::string::npos && tB1.find(cupyFree) != std::string::npos &&
                  tB2.find("until torch.cuda.empty_cache() or cupy.get_default_memory_pool().free_all_blocks() gives it back") != std::string::npos,
                  "L7 while work is set aside in A, the error of a call short of memory in B leaves out torch.cuda.empty_cache() (it frees every "
                  "GPU's cache, A's too, and waits for it); once A's work has ended it is advised again");
            check(tK1.find("taken it: free GPU memory that other code holds and try again") != std::string::npos && tK1.find("empty_cache") == std::string::npos &&
                  tK1.find("free_all_blocks") == std::string::npos && tK2.find("holds (for example torch.cuda.empty_cache(), or CuPy's") != std::string::npos,
                  "L7 nor does the error of a call whose kernels' memory stays taken name them while work is set aside in A (\"" + tK1 + "\")");
            const std::string advised = "until torch.cuda.empty_cache() or cupy.get_default_memory_pool().free_all_blocks() gives it back";
            check(tBmid.find(advised) != std::string::npos,
                  "L7 once A's work has ended, the next error of a call in B advises torch.cuda.empty_cache() again, asking A itself (before any "
                  "call or release looks at A): \"" + tBmid.substr(tBmid.find("): ") + 3, 120) + "\"");
            check(tBd1.find(advised) == std::string::npos && tBd2.find(advised) != std::string::npos && dStale,
                  "L7 a context D with work set aside counts while it is pending, and not once D is destroyed (marked stale: " +
                  std::string(dStale ? "yes" : "NO") + ")");
            const std::string ownAdvice = "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free "
                                          "there waits for it)";
            check(tA1.find("another GPU's") == std::string::npos && tA1.find("another CUDA context's") == std::string::npos &&
                  tA1.find("gives it back") == std::string::npos && tA1.find("MATLAB") == std::string::npos &&
                  tA1.size() >= ownAdvice.size() && tA1.compare(tA1.size() - ownAdvice.size(), ownAdvice.size(), ownAdvice) == 0,
                  "L7 a call short of memory in A while A's own work is pending is told that PyTorch's and CuPy's caches on this GPU cannot be "
                  "given back until that work ends: \"" + tA1.substr(tA1.find("): ") + 3, 160) + "\"");
        }
        check(callsInFlightCount() == p0, "X the process's count back to where it was");
    }
    // V1 what nvCOMP reports of a part's strips, cleared before it is asked (clearNvReports, a stand-in memset over host
    // memory that holds the part before's reports): a strip whose status or size, or both, nvCOMP did not write is refused
    // in words of its own, never by the old ones passing; one with both is taken
    {
        auto has = [](const std::string &s, const char* w){ return s.find(w) != std::string::npos; };
        Api m{};
        m.cuMemsetD8Async = +[](CUdeviceptr p, unsigned char v, size_t n, CUstream) -> CUresult { std::memset((void*)(uintptr_t)p, v, n); return 0; };
        struct { uint64_t size[3]; int32_t status[3]; int32_t after; } t;
        auto after = [&](const bool size, const bool status, const bool clears = true){
            for(int i = 0; i < 3; i++){ t.size[i] = 900 + i; t.status[i] = 0; }
            t.after = 7;
            if(clears) clearNvReports(&m, (CUdeviceptr)(uintptr_t)&t, offsetof(decltype(t), after), nullptr);
            if(size) t.size[1] = 500;
            if(status) t.status[1] = 0;
            return nvReportWhy(t.status[1], t.size[1], 1000);
        };
        const std::string none = after(false, false), noStatus = after(true, false), noSize = after(false, true), both = after(true, true),
                          stale = after(false, false, false);
        check(none.rfind("no status written although it returned success", 0) == 0 && noStatus == none &&
              noSize.rfind("no size written although it returned success", 0) == 0 && both.empty() && t.after == 7,
              "V1 a strip nvCOMP wrote nothing about: \"" + none + "\", no status: " + (noStatus == none ? "the same" : "\"" + noStatus + "\"") + ", no size: \"" +
              noSize.substr(0, 45) + "...\", both written: \"" + both + "\"");
        check(stale.empty(), "V1 and with the reports not cleared, the part before's pass");
        check(nvReportWhy(12, 500, 1000) == "status 12" && nvReportWhy(12, nvNoSize, 1000) == "status 12" && has(nvReportWhy(0, 0, 1000), "0 bytes in room for 1000") &&
              has(nvReportWhy(0, 1001, 1000), "1001 bytes in room for 1000") && nvReportWhy(0, 1000, 1000).empty() && nvReportWhy(0, 1, 1000).empty(),
              "V1 a status of nvCOMP's own, no bytes and too many are refused, 1 to all that fit taken");
        m.cuMemsetD8Async = +[](CUdeviceptr, unsigned char, size_t, CUstream) -> CUresult { return 2; };
        bool kernels = false;
        try{ clearNvReports(&m, (CUdeviceptr)(uintptr_t)&t, 8, nullptr); } catch(const NoKernelMemory&){ kernels = true; } catch(const Fail&){}
        check(kernels, "V1 no GPU memory for the clearing itself: as a kernel that finds none, the part queued once more");
    }
    // M12 a call's slot setup short of GPU memory (setupWithRoom, a stand-in cuStreamCreate): an out-of-memory error is
    // taken as a shortage, room made (the call's own slots' GPU buffers and the idle ones freed when it is alone, else after
    // a wait for the other calls) and the setup tried once more; twice out of memory: the sized error, the call keeping no
    // buffer; another error is thrown as before, not retried
    {
        static std::string log;
        static std::vector<CUresult> answers;
        Api t{};
        t.cuStreamQuery = query;
        t.cuMemFree = +[](CUdeviceptr) -> CUresult { log += 'f'; return 0; };
        t.cuMemFreeHost = +[](void*) -> CUresult { log += 'h'; return 0; };
        t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)3 << 20; *tot = (size_t)1 << 30; return 0; };
        t.cuStreamCreate = +[](CUstream* s, unsigned) -> CUresult {
            const CUresult r = answers.empty() ? (CUresult)0 : answers.front();
            if(!answers.empty()) answers.erase(answers.begin());
            log += r ? 'X' : 'S';
            if(!r) *s = (CUstream)(uintptr_t)0x4321;
            return r;
        };
        // (host: the stand-in's answer taken as a read's pinned check buffer's, cuMemHostAlloc's: ckSetupHost)
        auto run = [&](std::vector<CUresult> a, bool otherCall, std::string &err, bool &noMemory, double &secs, bool pinnedSetup = false){
            Ctx c;
            c.slots.emplace_back(new Slot());
            c.slots.back()->comp = 0x100; c.slots.back()->compBytes = 1;   // (an idle slot's GPU buffer)
            Slot own;
            own.busy = true;
            own.dec = 0x200; own.decBytes = 1;
            answers = a;
            log.clear();
            err.clear();
            noMemory = false;
            bool freedIdle = false, memChanged = false;
            std::vector<uint64_t> dev, host;
            CallInFlight self; self.enter(c);
            std::thread other;
            std::atomic<bool> started{false};
            if(otherCall) other = std::thread([&](){ CallInFlight cf; cf.enter(c); started = true; std::this_thread::sleep_for(std::chrono::milliseconds(60)); });
            while(otherCall && !started.load()) std::this_thread::yield();
            RoomTurn turn;
            const auto t0 = std::chrono::steady_clock::now();
            try{
                setupWithRoom(&t, c, [&](){
                                  CUstream s = nullptr;
                                  const CUresult r = t.cuStreamCreate(&s, 1);
                                  if(pinnedSetup) ckSetupHost(&t, r, "cuMemHostAlloc");
                                  else ckSetup(&t, r, "cuStreamCreate");
                              },
                              [&](std::vector<uint64_t> &d){ dropDevice(own, d); }, turn, 5, "read", false, dev, host, freedIdle, noMemory, memChanged);
            }
            catch(const std::exception &e){ err = e.what(); }
            secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if(other.joinable()) other.join();
            return std::make_pair(memChanged, !c.slots.back()->comp && !own.dec);
        };
        std::string err;
        bool noMemory = false;
        double secs = 0;
        auto r1 = run({(CUresult)2}, false, err, noMemory, secs);
        check(err.empty() && log.find('X') == 0 && log.rfind('S') == log.size() - 1 && log.find('f') != std::string::npos && log.find('f') < log.find('S') &&
              r1.first && r1.second && !noMemory, "M12 a slot setup out of memory once, alone: room made (the call's and the idle slots' GPU buffers freed), "
              "then the setup tried again and done (" + log + ")");
        auto r2 = run({(CUresult)2}, true, err, noMemory, secs);
        check(err.empty() && log.rfind('S') == log.size() - 1 && secs >= 0.04 && r2.second && !noMemory,
              "M12 the same beside another call: it waits for that call's end (" + std::to_string(secs) + " s), frees, and the setup is done (" + log + ")");
        run({(CUresult)2, (CUresult)2}, false, err, noMemory, secs);
        check(log == std::string("X") + std::string(std::count(log.begin(), log.end(), 'f'), 'f') + "X" && noMemory && isGpuText(err) &&
              err.find("Not enough GPU memory for this read (3 MiB free, for its setup): cpp-tiff freed its own kept GPU buffers first") != std::string::npos &&
              !saysWorkMayRun(err), "M12 out of memory twice: the sized error, the call keeping nothing: \"" + err.substr(0, 110) + "...\" (" + log + ")");
        run({(CUresult)2, (CUresult)2}, false, err, noMemory, secs, true);
        check(noMemory && isGpuText(err) && err.find("Not enough GPU memory") == std::string::npos &&
              err.find("Not enough pinned host memory for this read (cuMemHostAlloc, for its setup): cpp-tiff freed its own kept GPU buffers "
                       "first; free host memory that other code holds or pins") != std::string::npos && !saysWorkMayRun(err),
              "M12 a read's pinned check buffer refused twice: the error names pinned host memory: \"" + err.substr(0, 150) + "...\"");
        run({(CUresult)1}, false, err, noMemory, secs);
        check(log == "X" && !noMemory && err.find("cuStreamCreate") != std::string::npos && err.find("Not enough") == std::string::npos,
              "M12 another error of the setup is thrown as before, not tried again: \"" + err + "\"");
        check(callsInFlightCount() == 0, "M12 the counts back to 0");
    }
    // LE the layout of GPU memory lent to a call (GpuTiffScratch): lentBytes and placeLent (4 KiB aligned places, 0 for a
    // buffer not needed), and Lent: a block of any alignment used 4 KiB aligned inside, two places from its two ends, a
    // place refused beside the other, given back, needed counting both places in flight, used the most in use at once
    {
        const uint64_t M = (uint64_t)1 << 20;
        const size_t need[4] = {5000, 0, 4096, 1};
        PartBufs v;
        placeLent(v, 0x100000, need, 4);
        check(lentBytes(need, 4) == 8192 + 4096 + 4096 && v.p[0] == 0x100000 && v.p[1] == 0 && v.p[2] == 0x100000 + 8192 &&
              v.p[3] == 0x100000 + 8192 + 4096 && v.b[0] == 5000 && v.b[1] == 0 && v.b[2] == 4096 && v.b[3] == 1 && v.from == 1,
              "LE lentBytes and placeLent: 4 KiB aligned places, none for a buffer not needed");
        // (a read's parts: their fronts before both places; one front: one part at a time, whatever room another's strips would have)
        const size_t MB = 1 << 20;
        const size_t needA[4] = {5*MB, 20*MB, 100, 9*MB}, needB[4] = {3*MB, 30*MB, 5000, 8*MB};
        const LentPart pa = lentPart(needA), pb = lentPart(needB), both[2] = {pa, pb};
        const uint64_t sum = lentBlock(both, 2, false), turns = lentBlock(both, 2, true);
        check(pa.front == 5*MB + 4096 && pa.rest == 29*MB && pb.front == 3*MB + 8192 && pb.rest == 38*MB && sum == 2*(5*MB + 4096) + 67*MB + 8192 && turns == 5*MB + 4096 + 38*MB + 8192 &&
              lentBlock(&pa, 1, false) == 34*MB + 4096 + 8192 && !lentBlock(both, 0, false), "LE a read's parts: what a block for them takes");
        for(const uint64_t off : {(uint64_t)0, (uint64_t)256, (uint64_t)4095}){
            Lent r;
            r.set((void*)(uintptr_t)(0x10000000 + off), sum);
            CUdeviceptr fa = 0, ra = 0, fb = 0, rb = 0, f = 0, q = 0;
            const CUdeviceptr at = al4k(0x10000000 + off);
            const bool two = r.setFronts(2, pa.front) && r.takePart(1, pa, fa, ra) && r.takePart(2, pb, fb, rb);
            PartBufs va, vb;
            placePart(va, fa, ra, needA);
            placePart(vb, fb, rb, needB);
            check(two && va.p[0] == at && vb.p[0] == at + pa.front && va.p[2] == at + 5*MB && va.p[1] == at + 2*pa.front && va.p[3] == va.p[1] + 20*MB && vb.p[1] == r.hi - pb.rest &&
                  vb.p[3] == vb.p[1] + 30*MB && va.p[3] + 9*MB <= vb.p[1] && vb.p[3] + 8*MB <= 0x10000000 + off + sum, "LE a read's two parts in a block at "+std::to_string(off)+": both fronts before all strips");
            r.give(1);
            check(!r.setFronts(1, pb.front) && r.takePart(1, pa, f, q) && f == fa && q == ra, "LE its fronts stay while a part is there, and the next part takes the first's place");
            r.give(1);
            r.give(2);
            check(r.setFronts(1, pa.front) && r.takePart(1, pa, f, q) && f == at && !r.takePart(2, LentPart(4096, 4096), f, q), "LE one front: no second part beside the first");
            r.give(1);
            check(r.takePart(2, pb, f, q) && f == at, "LE and the other once the first is over");
            r.give(2);
            check(!r.setFronts(2, sum), "LE no fronts bigger than the block");
        }
        Lent none;
        none.set(nullptr, 0);
        Lent l;
        l.set((void*)(uintptr_t)0x1000100, 10*M + 300);
        const bool aligned = l.has() && l.lo % 4096 == 0 && l.hi % 4096 == 0 && l.lo >= 0x1000100 && l.hi <= 0x1000100 + 10*M + 300 &&
                             l.room() + 8192 >= 10*M + 300;
        l.want(1, 4*M);
        l.want(2, 4*M);
        const CUdeviceptr a = l.take(1, 4*M), b = l.take(2, 4*M);
        const bool ends = a == l.lo && b == l.hi - 4*M && l.used == 8*M && l.needed == 8*M + 8192;
        // (owner 1 again with 7 MiB: its old place let go, 7 MiB does not fit beside owner 2's 4)
        l.want(1, 7*M);
        const CUdeviceptr c = l.take(1, 7*M);
        const bool refused = c == 0 && l.ownerLo == 0 && l.needed == 11*M + 8192;
        l.give(2);
        const CUdeviceptr d = l.take(1, 7*M);
        const bool after = d == l.lo && l.used == 8*M && l.wantBytes[0] + l.wantBytes[1] == 7*M;
        // (the start free: whichever owner asks first takes it, the other the end; one let go, the other's place stays, and
        // what is left beside it is all a new place can have)
        l.give(1);
        const CUdeviceptr e1 = l.take(2, 3*M), e2 = l.take(1, 5*M);
        l.give(2);
        const uint64_t left = (l.hi - 5*M) - l.lo;
        const bool kept = e1 == l.lo && e2 == l.hi - 5*M && l.ownerLo == 0 && l.ownerHi == 1 && l.take(2, left + 4096) == 0 && l.take(2, left) == l.lo;
        check(!none.has() && none.take(1, 1) == 0 && aligned && ends && refused && after,
              "LE Lent: no block takes nothing; a block of any alignment used 4 KiB aligned inside; two places from its two ends, "
              "used and needed counting both; a place refused beside the other, then had once that one is given back");
        check(kept, "LE Lent: the start taken by whichever owner asks first, the end by the other; one let go, the other's place stays");
    }
    // M10 the entry gate's functions
    {
        Ctx g;
        using clk = std::chrono::steady_clock;
        auto secs = [](clk::time_point t0){ return std::chrono::duration<double>(clk::now() - t0).count(); };
        const bool rest = roomWantedNow(g);
        auto t0 = clk::now();
        waitAtGate(g, 5);
        const double atRest = secs(t0);
        check(!rest && atRest < 0.005, "M10 at rest the gate is down and waitAtGate(g, 5) returns at once (" + std::to_string(atRest) + " s)");
        // (a thread inside RoomTurn::wait(5) beside a call that stays: the gate up; a gated call let through by its own
        // limit, and one released within 50 ms of madeRoom, in one run, and of the RoomTurn's end, in another)
        for(const bool byDestructor : {false, true}){
            std::atomic<bool> stay{true}, release{false};
            std::atomic<int> phase{0};
            clk::time_point releasedAt;
            std::thread stays([&](){ CallInFlight cf; cf.enter(g); while(stay.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1)); });
            std::thread waiter([&](){
                CallInFlight cf; cf.enter(g);
                std::unique_ptr<RoomTurn> rt(new RoomTurn());
                phase = 1;
                rt->wait(g, 5);
                phase = 2;
                while(!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                releasedAt = clk::now();
                if(byDestructor) rt.reset();
                else rt->madeRoom();
                phase = 3;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            });
            t0 = clk::now();
            while(!roomWantedNow(g) && secs(t0) < 5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool up = roomWantedNow(g);
            t0 = clk::now();
            bool threw = false;
            try{ waitAtGate(g, 0.2); } catch(...){ threw = true; }
            const double limited = secs(t0);
            stay = false;   // (the waiter gets its turn, and holds the gate up until it has tried again)
            while(phase.load() < 2 && secs(t0) < 10) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool stillUp = roomWantedNow(g);
            std::thread gated([&](){ waitAtGate(g, 10); });
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            release = true;
            gated.join();
            const double after = std::chrono::duration<double>(clk::now() - releasedAt).count();
            waiter.join();
            stays.join();
            check(up && limited >= 0.2 && limited < 1 && !threw && stillUp && after < 0.1 && !roomWantedNow(g),
                  std::string("M10 beside a call waiting for room the gate is up; a gated call leaves after its own limit (") + std::to_string(limited) +
                  " s), throwing nothing; one blocked until the waiting call " + (byDestructor ? "ends" : "calls madeRoom") + " leaves " +
                  std::to_string(after) + " s after it");
        }
        {
            // (a RoomTurn that gives up lowers the counter; two waits of one RoomTurn raise it once)
            CallInFlight self, stays; self.enter(g); stays.enter(g);
            RoomTurn rt;
            const bool g1 = rt.wait(g, 0.05);
            const bool downAfterGiveUp = !roomWantedNow(g);
            bool upInside = false;
            std::thread probe([&](){
                const auto t1 = clk::now();
                while(secs(t1) < 0.5 && !upInside) upInside = roomWantedNow(g);
            });
            const bool g2 = rt.wait(g, 0.1);
            probe.join();
            check(!g1 && !g2 && downAfterGiveUp && upInside && !roomWantedNow(g),
                  "M10 a RoomTurn whose wait gives up lowers the counter; while it waits again the gate is up, and down after");
        }
        check(!roomWantedNow(g) && g.callsWaiting.load() == 0, "M10 at the end the gate is down and no call waits");
    }
    // M11 the sequence without a GPU: thread B makes calls of 2 ms back to back, each through the gate; thread A, under
    // way, waits for room: it gets its turn within 100 ms, finds itself alone (freesNow), B makes no call until A has
    // tried again (madeRoom), and goes on after; 20 rounds
    {
        Ctx g;
        using clk = std::chrono::steady_clock;
        std::atomic<bool> stop{false};
        std::atomic<int> bCalls{0};
        std::thread b([&](){
            while(!stop.load()){
                if(roomWantedNow(g)) waitAtGate(g, 5);
                CallInFlight cf; cf.enter(g);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                bCalls++;
            }
        });
        int good = 0;
        double longest = 0;
        std::string bad;
        for(int round = 0; round < 20; round++){
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            CallInFlight cf; cf.enter(g);
            RoomTurn rt;
            const auto t0 = clk::now();
            const bool got = rt.wait(g, 5);
            const double waited = std::chrono::duration<double>(clk::now() - t0).count();
            longest = std::max(longest, waited);
            const bool alone = freesNow(g);
            const int n0 = bCalls.load();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const bool held = bCalls.load() == n0;
            rt.madeRoom();
            const auto t1 = clk::now();
            while(bCalls.load() == n0 && clk::now() - t1 < std::chrono::seconds(1)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool goesOn = bCalls.load() > n0;
            if(got && waited < 0.1 && alone && held && goesOn) good++;
            else if(bad.empty()) bad = " (round " + std::to_string(round) + ": turn " + std::to_string(got) + " in " + std::to_string(waited) + " s, alone " +
                                   std::to_string(alone) + ", B held " + std::to_string(held) + ", B on after " + std::to_string(goesOn) + ")";
        }
        stop = true;
        b.join();
        check(good == 20, "M11 a call waiting for room beside back-to-back calls through the gate: its turn, alone, the other held until it tried "
              "again, in " + std::to_string(good) + " of 20 rounds (longest wait " + std::to_string(longest) + " s)" + bad);
    }
    // X5 the gate per context: while a call in A waits for room, the gate of B stays down and B's calls through it go on
    // (as those of C, where nothing is asked, in the same time), while the same loop in A makes no round until A's waiter has tried again (madeRoom)
    {
        using clk = std::chrono::steady_clock;
        Ctx A, B, C;
        std::atomic<bool> stop{false};
        std::atomic<int> roundsA{0}, roundsB{0}, roundsC{0};
        std::atomic<double> longestA{0}, longestB{0}, longestC{0};
        std::atomic<int> gateUp{0};           // (how often a call in B or C found its gate up)
        auto loop = [&](Ctx &c, std::atomic<int> &rounds, std::atomic<double> &longest){
            while(!stop.load()){
                const auto t0 = clk::now();
                if(roomWantedNow(c)){ if(&c != &A) gateUp++; waitAtGate(c, 5); }
                CallInFlight cf;
                cf.enter(c);
                const double d = std::chrono::duration<double>(clk::now() - t0).count();   // (the way in, not the sleep, which a busy machine makes longer)
                if(d > longest.load()) longest = d;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                rounds++;
            }
        };
        CallInFlight self; self.enter(A);
        CallInFlight stays; stays.enter(A);   // (a call in A that stays under way, so that the waiter waits)
        std::atomic<int> phase{0};   // (the waiter: 1 its turn; main: 2 madeRoom now)
        std::thread waiter([&](){
            RoomTurn rt;   // (made, waited and ended on this thread: it holds A's turn lock)
            rt.wait(A, 5);
            phase = 1;
            while(phase.load() != 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            rt.madeRoom();
            phase = 3;
            while(phase.load() != 4) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
        const auto t0 = clk::now();
        while(!roomWantedNow(A) && std::chrono::duration<double>(clk::now() - t0).count() < 5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool downInB = !roomWantedNow(B);
        // (C's loop beside B's, in the same 0.3 s: how many rounds a loop makes then, about 150 with sleeps of 2 ms, or about 19 with the 15.6 ms timer
        // Windows has by default, or as few as a busy machine's sleeps leave)
        std::thread lb([&](){ loop(B, roundsB, longestB); }), la([&](){ loop(A, roundsA, longestA); }), lc([&](){ loop(C, roundsC, longestC); });
        while(!roundsC.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const int bFrom = roundsB.load(), cFrom = roundsC.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const int a0 = roundsA.load(), b0 = roundsB.load() - bFrom, c0 = roundsC.load() - cFrom;
        stays.end();                          // (the waiter gets its turn, the gate stays up until madeRoom)
        while(phase.load() != 1 && std::chrono::duration<double>(clk::now() - t0).count() < 10) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const int a1 = roundsA.load();
        phase = 2;
        while(phase.load() != 3 && std::chrono::duration<double>(clk::now() - t0).count() < 10) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const int a2 = roundsA.load();
        phase = 4;
        waiter.join();
        stop = true;
        lb.join();
        la.join();
        lc.join();
        check(downInB && !gateUp.load() && b0 > 0 && b0 >= c0/2 && longestB.load() < 0.1 && a0 == 0 && a1 == 0 && a2 > 0,
              "X5 while a call in A waits for room: B's gate down, B's calls go on (" + std::to_string(b0) + " rounds in 0.3 s, C's beside it " + std::to_string(c0) + ", the longest way in " +
              std::to_string(longestB.load()) + " s, C's " + std::to_string(longestC.load()) + " s, their gates found up " + std::to_string(gateUp.load()) + " times); A's calls wait at A's gate (" + std::to_string(a0) + ", " + std::to_string(a1) + " rounds) until "
              "its madeRoom, then go on (" + std::to_string(a2) + ")");
    }
    // Q1-Q5 gpuTiffSetAsideOn across contexts of one device (7 here, so that the contexts of the checks above, on device 0,
    // play no part): 1 while a slot set aside in either context (the first and a second, as one made by cuCtxCreate) has
    // work that runs, 0 once it has ended (the slot back to use); a context found reset with a slot set aside passed over
    // (marked stale, its slot dead) and 0; -1 after a context's "cannot tell" mark, cleared when that context is found
    // reset; other devices 0 throughout
    {
        static CUcontext current = nullptr;
        static uintptr_t nextAddr = 0;
        static std::map<uintptr_t, unsigned long long> ids;   // (sentinel address: the buffer ID the driver says now)
        static std::vector<uintptr_t> asked;                  // (the contexts current at each cuStreamQuery)
        Api x{};
        x.cuStreamQuery = +[](CUstream s) -> CUresult { asked.push_back((uintptr_t)current); return query(s); };
        x.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 7; return 0; };
        x.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult { *v = what == 75 ? 7 : what == 76 ? 0 : 80; return 0; };
        x.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { *p = (CUdeviceptr)(((uintptr_t)current << 8) | ++nextAddr); ids[(uintptr_t)*p] = (unsigned long long)*p; return 0; };
        x.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        x.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        x.cuPointerGetAttribute = +[](void* v, int, CUdeviceptr p) -> CUresult {
            auto it = ids.find((uintptr_t)p);
            *(unsigned long long*)v = it == ids.end() ? (unsigned long long)p : it->second;
            return 0;
        };
        x.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned, int*, void**) -> CUresult { *m = (CUmodule)(uintptr_t)0x6000; return 0; };
        x.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7000; return 0; };
        x.cuCtxPushCurrent = +[](CUcontext c) -> CUresult { current = c; return 0; };
        x.cuCtxPopCurrent = +[](CUcontext* c) -> CUresult { if(c) *c = current; current = nullptr; return 0; };
        Ctx* P = nullptr;
        Ctx* N = nullptr;
        current = (CUcontext)(uintptr_t)0xE1;
        try{ P = &context(&x, current); } catch(const Fail&){}
        current = (CUcontext)(uintptr_t)0xE2;
        try{ N = &context(&x, current); } catch(const Fail&){}
        current = nullptr;
        bool ok = P && N && P->device == 7 && N->device == 7;
        if(ok){
            for(Ctx* c : {P, N}) c->slots.emplace_back(new Slot());
            // (each context in turn: its slot set aside, its stream busy, then idle)
            for(Ctx* c : {P, N}){
                Slot &sl = *c->slots.back();
                sl.stream = streamAnswering((CUresult)600);
                sl.busy = true;
                setAside(&x, *c, sl);
                const uint64_t slow0 = setAsideOnSlowQueries();
                asked.clear();
                const int busy = setAsideOn(&x, 7), other = setAsideOn(&x, 6);
                const bool askedThere = !asked.empty() && asked[0] == (uintptr_t)c->ctx;
                sl.stream = streamAnswering((CUresult)0);
                const int ended = setAsideOn(&x, 7);
                const int after = setAsideOn(&x, 7);
                check(busy == 1 && other == 0 && askedThere && ended == 0 && after == 0 && !sl.lost && counted(*c) && setAsideOnSlowQueries() > slow0,
                      std::string("Q1 work set aside in the ") + (c == P ? "first" : "second") + " context of device 7: " + std::to_string(busy) +
                      " while it runs (asked with that context current), device 6 " + std::to_string(other) + "; " + std::to_string(ended) +
                      " once it ended, its slot back to use, " + std::to_string(after) + " after");
            }
            // Q2 a context found reset with a slot set aside: passed over, marked stale, its slot dead, 0
            {
                Slot &sl = *N->slots.back();
                sl.stream = streamAnswering((CUresult)600);
                sl.busy = true;
                setAside(&x, *N, sl);
                const int before = setAsideOn(&x, 7);
                ids[(uintptr_t)N->sentinel] = 1;   // (the sentinel's ID changed: the context was reset)
                asked.clear();
                const int reset = setAsideOn(&x, 7);
                check(before == 1 && reset == 0 && asked.empty() && N->stale && sl.dead && !sl.lost && N->lostCount.load() == 0,
                      "Q2 a context found reset with a slot set aside: passed over (" + std::to_string(before) + " before, " + std::to_string(reset) +
                      " after, never made current), marked stale, its slot dead");
            }
            // Q3 a context marked "cannot tell": -1, also with nothing set aside; cleared when it is found reset
            {
                markCannotTell(*P);
                const int marked = setAsideOn(&x, 7), other = setAsideOn(&x, 6);
                ids[(uintptr_t)P->sentinel] = 2;
                const int reset = setAsideOn(&x, 7);
                check(marked == -1 && other == 0 && reset == 0 && P->stale && !P->cannotTell,
                      "Q3 a context marked cannot tell: " + std::to_string(marked) + " (device 6 " + std::to_string(other) + "); " +
                      std::to_string(reset) + " once it is found reset");
            }
            // Q4 the entry points' rule (CallMark): a call's context marked only when its error says its work may still
            // run and it set no slot aside (markUntold), or when an exception left it once its context was known
            // (markEscaped); a call with no context known marks nothing
            {
                Ctx* U = nullptr;
                Ctx* E = nullptr;
                current = (CUcontext)(uintptr_t)0xE3;
                try{ U = &context(&x, current); } catch(const Fail&){}
                current = (CUcontext)(uintptr_t)0xE4;
                try{ E = &context(&x, current); } catch(const Fail&){}
                current = nullptr;
                if(U && E){
                    const std::string may = "GPU: could not confirm that the GPU finished this read (x); its work may still write into out";
                    CallMark none, aside, untold, escaped;
                    aside.ctx = U; aside.setAside = 1;
                    untold.ctx = U;
                    escaped.ctx = E;
                    markUntold(none, 1, may);
                    markUntold(aside, 1, may);
                    markUntold(untold, 0, may);
                    markUntold(untold, 1, "GPU: Not enough GPU memory for this read");
                    markEscaped(none);
                    const int quiet = setAsideOn(&x, 7);
                    markUntold(untold, 1, may);
                    const bool u = U->cannotTell && !E->cannotTell;
                    const int afterUntold = setAsideOn(&x, 7);
                    ids[(uintptr_t)U->sentinel] = 3;
                    const int cleared = setAsideOn(&x, 7);
                    markEscaped(escaped);
                    const int afterEscaped = setAsideOn(&x, 7);
                    check(quiet == 0 && u && afterUntold == -1 && cleared == 0 && E->cannotTell && afterEscaped == -1,
                          "Q4 marks: none for no context, a slot set aside, a call that worked, or an error that does not say its work "
                          "may still run (" + std::to_string(quiet) + "); the untold call's context " + std::to_string(afterUntold) +
                          ", " + std::to_string(cleared) + " once reset; the escaped call's " + std::to_string(afterEscaped));
                }
                else check(false, "Q4 the contexts set up");
            }
            // Q5 the query never waits for a context's lock: S (a slot set aside, its stream busy) and M (marked cannot tell,
            // nothing set aside) each held by another thread for 1 s, as a call's frees that wait for GPU work hold it;
            // the query answers at once (1: S's lock held, its work counted as running) and a context lookup on another
            // device beside it (ctxMutex) at once too; then releaseBuffers frees nothing of M's (a marked context keeps
            // everything, as one with set-aside work does)
            {
                using clk = std::chrono::steady_clock;
                auto secs = [](clk::time_point t0){ return std::chrono::duration<double>(clk::now() - t0).count(); };
                Ctx* S = nullptr;
                Ctx* M = nullptr;
                current = (CUcontext)(uintptr_t)0xE5;
                try{ S = &context(&x, current); } catch(const Fail&){}
                current = (CUcontext)(uintptr_t)0xE6;
                try{ M = &context(&x, current); } catch(const Fail&){}
                current = nullptr;
                if(S && M){
                    S->slots.emplace_back(new Slot());
                    Slot &ss = *S->slots.back();
                    ss.stream = streamAnswering((CUresult)600);
                    ss.busy = true;
                    setAside(&x, *S, ss);
                    M->slots.emplace_back(new Slot());
                    M->slots.back()->comp = (CUdeviceptr)(((uintptr_t)M->ctx << 8) | 0xF7);
                    M->slots.back()->compBytes = 1;
                    markCannotTell(*M);
                    std::atomic<int> holding{0};
                    std::thread holder([&](){
                        std::lock_guard<std::mutex> gs(S->m), gm(M->m);
                        holding = 1;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
                    });
                    while(!holding.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    double tLook = -1;
                    std::thread other([&](){
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                        const auto u = clk::now();
                        try{ context(&x, (CUcontext)(uintptr_t)0xE7); } catch(const Fail&){}
                        tLook = secs(u);
                    });
                    const auto t0 = clk::now();
                    const int q = setAsideOn(&x, 7);
                    const double tq = secs(t0);
                    other.join();
                    holder.join();
                    static std::vector<uintptr_t> freedQ;
                    freedQ.clear();
                    Api y = x;
                    y.cuMemFree = +[](CUdeviceptr p) -> CUresult { freedQ.push_back((uintptr_t)p); return 0; };
                    for(Ctx* c : {S, M}) c->api = &y;
                    releaseBuffers(&y);
                    const bool mKept = M->slots.back()->comp != 0;
                    for(Ctx* c : {S, M}) c->api = &x;
                    check(q == 1 && tq < 0.2 && tLook >= 0 && tLook < 0.2 && mKept,
                          "Q5 with S's and M's locks held 1 s: the query " + std::to_string(q) + " in " + std::to_string(tq) +
                          " s, a context lookup beside it in " + std::to_string(tLook) + " s; releaseBuffers kept M's buffers (" +
                          (mKept ? "yes" : "NO") + ")");
                    ss.stream = streamAnswering((CUresult)0);
                    setAsideOn(&x, 7);
                }
                else check(false, "Q5 the contexts set up");
            }
            // Q5b with a context of the process marked "cannot tell" (M, above, on device 7): an unmarked call's out-of-memory
            // advice, in a context on the same device and on another, leaves torch.cuda.empty_cache() out (the advice for
            // set-aside work elsewhere), and no give-back words are said (the nvCOMP start's, the setup's)
            {
                Ctx* same = nullptr;
                Ctx* other = nullptr;
                current = (CUcontext)(uintptr_t)0xE9;
                try{ same = &context(&x, current); } catch(const Fail&){}
                static int devOther = 3;
                Api z = x;
                z.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = devOther; return 0; };
                current = (CUcontext)(uintptr_t)0xEA;
                try{ other = &context(&z, current); } catch(const Fail&){}
                current = nullptr;
                bool ok5b = same && other && markedAnywhere() && !same->cannotTell.load() && !other->cannotTell.load() && other->device == 3;
                std::string texts;
                if(ok5b) for(Ctx* cc : {same, other}){
                    const std::string t = noMemoryText(cc, "read", 64u << 20, 8u << 20, false, false, false, false, 0, false, false, 0);
                    const bool want[3] = {true, true, true};
                    const std::string k = giveBackKinds(*cc, true, want), sg = setupGiveBack(*cc, true);
                    const int rule = shortSecondRule(*cc, true, 0);
                    ok5b = ok5b && t.find("PyTorch's cache cannot be given back while another CUDA context's work is stuck") != std::string::npos &&
                           t.find("torch.cuda.empty_cache() or") == std::string::npos && k.empty() && sg.empty() && rule == ShortAsk;
                    ok5b = ok5b && kernelsTakenText("x").find("empty_cache") == std::string::npos;
                    texts += (texts.empty() ? "" : " | ") + t.substr(t.find("; ") == std::string::npos ? 0 : t.find("; "), 120);
                }
                check(ok5b, "Q5b a context marked elsewhere: an unmarked call's advice on device 7 and on device 3 leaves empty_cache out, no "
                      "give-back words (" + texts + ")");
                if(other) other->api = &x;
            }
            // Q6 the query's driver calls with the thread's capture mode relaxed: the exchange to relaxed (2) is its first
            // driver call, before the sentinel's buffer ID is asked, the context made current or its streams asked, and the
            // mode the thread had (global, 0) is given back as it ends; the answer 1 while the slot's work runs, 0 after
            {
                static std::vector<std::string> calls;
                static int mode = 0;
                static const Api* inner = nullptr;
                inner = &x;
                Api y = x;
                y.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 9; return 0; };
                y.cuThreadExchangeStreamCaptureMode = +[](int* m) -> CUresult {
                    const int was = mode; mode = *m; *m = was; calls.push_back("mode " + std::to_string(mode)); return 0; };
                y.cuPointerGetAttribute = +[](void* v, int w, CUdeviceptr p) -> CUresult {
                    calls.push_back("pointer"); return inner->cuPointerGetAttribute(v, w, p); };
                y.cuCtxPushCurrent = +[](CUcontext c) -> CUresult { calls.push_back("push"); return inner->cuCtxPushCurrent(c); };
                y.cuCtxPopCurrent = +[](CUcontext* c) -> CUresult { calls.push_back("pop"); return inner->cuCtxPopCurrent(c); };
                y.cuStreamQuery = +[](CUstream st) -> CUresult { calls.push_back("query"); return query(st); };
                Ctx* G = nullptr;
                current = (CUcontext)(uintptr_t)0xE8;
                try{ G = &context(&y, current); } catch(const Fail&){}
                current = nullptr;
                if(G && G->device == 9){
                    G->slots.emplace_back(new Slot());
                    Slot &sg = *G->slots.back();
                    sg.stream = streamAnswering((CUresult)600);
                    sg.busy = true;
                    setAside(&y, *G, sg);
                    calls.clear();
                    const int q1 = setAsideOn(&y, 9);
                    const std::vector<std::string> seq = calls;
                    const int modeAfter = mode;
                    sg.stream = streamAnswering((CUresult)0);
                    calls.clear();
                    const int q0 = setAsideOn(&y, 9);
                    const bool order = seq.size() >= 4 && seq.front() == "mode 2" && seq.back() == "mode 0" &&
                                       std::count(seq.begin(), seq.end(), "mode 2") == 1 && std::count(seq.begin(), seq.end(), "query") >= 1;
                    const bool order0 = !calls.empty() && calls.front() == "mode 2" && calls.back() == "mode 0";
                    std::string list;
                    for(const auto &c : seq) list += (list.empty() ? "" : ", ") + c;
                    check(q1 == 1 && q0 == 0 && order && order0 && modeAfter == 0 && mode == 0,
                          "Q6 the query's driver calls: " + list + "; answers " + std::to_string(q1) + " then " + std::to_string(q0) +
                          ", the thread's mode after " + std::to_string(mode) + " (0: given back)");
                }
                else check(false, "Q6 the context set up");
            }
        }
        else check(false, "Q1 the contexts set up (" + std::to_string(P != nullptr) + std::to_string(N != nullptr) + " devices " + std::to_string(P ? P->device : -9) + " " + std::to_string(N ? N->device : -9) + ")");
    }
    // The turn to make a read's buffers (MakeTurn): T1 to T12
    {
        const size_t need[4] = {4000, 8000, 100, 0};
        const uint64_t pinned = 5000, device = 15000;
        // (a slot with buffers of n times what the part needs, by made-up addresses at + 1 to at + 5)
        auto slotOf = [](Ctx &c, const uint64_t at, const size_t n, const bool busy) -> Slot& {
            c.slots.emplace_back(new Slot());
            Slot &s = *c.slots.back();
            s.busy = busy;
            s.stream = (CUstream)(uintptr_t)(at*16);
            if(!n) return s;
            s.host = (uint8_t*)(uintptr_t)(at + 1); s.hostBytes = 4000*n;
            s.comp = at + 2; s.compBytes = 4000*n;
            s.dec = at + 3; s.decBytes = 8000*n;
            s.work = at + 4; s.workBytes = 100*n;
            s.temp = at + 5; s.tempBytes = 16;
            return s;
        };
        // (whether slot s has exactly the buffers slotOf made at at)
        auto has = [](const Slot &s, const uint64_t at, const size_t n){
            return s.host == (uint8_t*)(uintptr_t)(at + 1) && s.hostBytes == 4000*n && s.comp == at + 2 && s.compBytes == 4000*n &&
                   s.dec == at + 3 && s.decBytes == 8000*n && s.work == at + 4 && s.workBytes == 100*n && s.temp == at + 5 && s.tempBytes == 16;
        };
        const auto now = []{ return std::chrono::steady_clock::now(); };
        const auto since = [&](std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(now() - t0).count(); };
        const auto waiting = [&](Ctx &c, const int n){
            for(int i = 0; i < 2000; i++){
                { std::lock_guard<std::mutex> g(c.m); if(c.makeWaits == n) return true; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        {
            Ctx c;
            Slot &mine = slotOf(c, 0x1000, 0, true);
            bool held = false, back = false;
            try{
                MakeTurn t;
                const bool got = t.take(c, mine, 4000, need, pinned, device);
                held = !got && t.ctx == &c && c.making == pinned + device && !t.late;
                throw 1;
            }
            catch(int){ back = c.making == 0 && c.makeWaits == 0; }
            check(held && back, "T1 a turn nobody has is taken at once, and given back by a read that throws");
        }
        {
            Ctx c;
            Slot &mine = slotOf(c, 0x1000, 0, true), &other = slotOf(c, 0x2000, 1, true);
            MakeTurn first;
            Slot &ahead = slotOf(c, 0x3000, 0, true);
            first.take(c, ahead, 4000, need, pinned, device);
            bool got = false, turnless = false;
            std::thread th([&]{ MakeTurn t; got = t.take(c, mine, 4000, need, pinned, device); turnless = !t.ctx; });
            const bool waited = waiting(c, 1);
            const auto t0 = now();
            giveSlot(c, other);
            th.join();
            const double s = since(t0);
            check(waited && s < makeTurnSeconds/2 && got && turnless && c.making && has(mine, 0x2000, 1) && !other.host && !other.dec && !other.hostBytes &&
                  mine.stream == (CUstream)(uintptr_t)0x10000 && other.stream == (CUstream)(uintptr_t)0x20000,
                  "T2 a read that waits has the buffers of a read that ends, the streams staying, while the turn is another's still");
        }
        {
            Ctx c;
            std::unique_ptr<MakeTurn> first(new MakeTurn());
            first->take(c, slotOf(c, 0x1000, 0, true), 4000, need, pinned, device);
            std::vector<Slot*> own;
            for(int i = 0; i < 8; i++) own.push_back(&slotOf(c, 0x2000 + 0x1000*i, 0, true));
            std::atomic<int> had{0}, inside{0}, most{0};
            std::vector<std::thread> th;
            for(int i = 0; i < 8; i++) th.emplace_back([&, i]{
                try{
                    MakeTurn t;
                    if(!t.take(c, *own[i], 4000, need, pinned, device) && t.ctx) had++;
                    most = std::max(most.load(), ++inside);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    inside--;
                    if(i % 2) throw 1;
                }
                catch(int){}
            });
            const bool waited = waiting(c, 8);
            const auto t0 = now();
            first.reset();
            for(auto &t : th) t.join();
            const double s = since(t0);
            check(waited && had == 8 && most == 1 && s < 1 && !c.making && !c.makeWaits,
                  "T3 eight reads that wait have the turn one after another, half of them throwing (" + std::to_string(had.load()) + " had it, " +
                  std::to_string(most.load()) + " at a time)");
        }
#if defined(__linux__) && defined(__GLIBC__)
        {
            struct In { Ctx c; Slot* mine; const size_t* need; uint64_t pinned, device; } in;
            MakeTurn first;
            first.take(in.c, slotOf(in.c, 0x1000, 0, true), 4000, need, pinned, device);
            in.mine = &slotOf(in.c, 0x2000, 0, true); in.need = need; in.pinned = pinned; in.device = device;
            const bool gone = endedInside([](void* a) -> void* { In &i = *(In*)a; MakeTurn t; t.take(i.c, *i.mine, 4000, i.need, i.pinned, i.device); return nullptr; }, &in, [&]{ return waiting(in.c, 1); });
            int left = -1;
            const bool free = in.c.m.try_lock();
            if(free){ left = in.c.makeWaits; in.c.m.unlock(); }
            check(gone && free && !left && in.c.making, std::string("T3 a read whose thread is ended from outside as it waits for the turn: ")+(gone ? "gone" : "still there")+(free ? "" : ", the lock kept")+", "+std::to_string(left)+" counted as waiting");
        }
#endif
        {
            Ctx c;
            Slot &mine = slotOf(c, 0x1000, 0, true);
            slotOf(c, 0x2000, 3, false);
            MakeTurn t;
            const bool big = t.take(c, mine, 4000, need, pinned, device);
            Slot &small = slotOf(c, 0x3000, 1, false);
            small.decBytes = 7999;
            const bool little = t.take(c, mine, 4000, need, pinned, device);
            slotOf(c, 0x4000, 2, false);
            slotOf(c, 0x5000, 1, false);
            const bool fits = t.take(c, mine, 4000, need, pinned, device);
            check(!big && !little && fits && !t.ctx && !c.making && has(mine, 0x5000, 1),
                  "T4 an idle set more than twice as big, or a byte too small, is left alone, and the smallest that will do is taken");
        }
        {
            Ctx c;
            MakeTurn large;
            large.take(c, slotOf(c, 0x1000, 0, true), 100000, need, 125000, 400000);
            MakeTurn t;
            const auto t0 = now();
            const bool got = t.take(c, slotOf(c, 0x2000, 0, true), 4000, need, pinned, device);
            const double s = since(t0);
            t.leave();
            check(!got && !t.ctx && !t.late && s < 0.5 && c.making == 525000,
                  "T5 a read behind one that makes more than twice as much goes on at once, the turn staying the other's");
        }
        {
            Ctx c;
            MakeTurn stuck;
            stuck.take(c, slotOf(c, 0x1000, 0, true), 4000, need, pinned, device);
            MakeTurn t;
            const auto t0 = now();
            const bool got = t.take(c, slotOf(c, 0x2000, 0, true), 4000, need, pinned, device);
            const double s = since(t0);
            check(!got && !t.ctx && t.late && s >= makeTurnSeconds*0.99 && s < makeTurnSeconds + 2 && c.making && !c.makeWaits,
                  "T6 a read behind one that never gives the turn back goes on without it after " + std::to_string(s) + " s, and knows it");
        }
        {
            bool none = true;
            for(int i = 0; i < 5; i++){
                Ctx c;
                Slot &mine = slotOf(c, 0x1000, 0, true), &o = slotOf(c, 0x2000, 1, false);
                if(i == 0) o.busy = true;
                if(i == 1) o.lost = true;
                if(i == 2) o.dead = true;
                if(i == 3) c.stale = true;
                if(i == 4) c.cannotTell.store(true);
                MakeTurn t;
                none = none && !t.take(c, mine, 4000, need, pinned, device) && t.ctx && has(o, 0x2000, 1) && !mine.host;
            }
            check(none, "T7 no buffers from a slot in use, set aside or dead, nor in a context found reset or marked");
        }
        {
            Ctx c;
            FreeCount fc{true, 64000, true};
            const bool alone = atEase(c, fc, 8000) && !atEase(c, fc, 8001);
            c.callsInFlight = 8;
            const bool eight = atEase(c, fc, 1000) && !atEase(c, fc, 1001);
            fc.known = false;
            check(alone && eight && !atEase(c, fc, 1), "T8 at ease: 8 times the bytes free for each call under way, by a figure asked in the call");
        }
        {
            // (a read that waits looks again by itself 0.1 s after it last did, so one that nobody wakes goes on late, not never)
            std::vector<double> bySlot, byTurn;
            for(int i = 0; i < 22; i++){
                Ctx c;
                Slot &mine = slotOf(c, 0x1000, 0, true), &other = slotOf(c, 0x2000, 1, true);
                MakeTurn first;
                first.take(c, slotOf(c, 0x3000, 0, true), 4000, need, pinned, device);
                std::chrono::steady_clock::time_point woken;
                std::thread th([&]{ MakeTurn t; t.take(c, mine, 4000, need, pinned, device); woken = now(); });
                const bool waited = waiting(c, 1);
                const auto t0 = now();
                if(i % 2) first.leave();
                else giveSlot(c, other);
                th.join();
                (i % 2 ? byTurn : bySlot).push_back(waited ? std::chrono::duration<double>(woken - t0).count() : 9);
            }
            std::sort(bySlot.begin(), bySlot.end());
            std::sort(byTurn.begin(), byTurn.end());
            check(bySlot[5] < 0.03 && byTurn[5] < 0.03, "T11 a read that waits is woken as a slot is given back (after " + std::to_string(1000*bySlot[5]) +
                  " ms, the median of 11) and as the turn is (" + std::to_string(1000*byTurn[5]) + " ms)");
        }
        {
            // (every size of an idle set by itself: a set that holds the part to the byte is taken; one a byte short in one of its
            // buffers is not, as the read would then have to grow it, which it waited to be spared; nor one whose pinned memory, or whose GPU
            // buffers together, are a byte more than twice what the read would make)
            const size_t all[4] = {4000, 8000, 100, 50};
            const char* const names[8] = {"fits", "pinned", "copy", "output", "statuses", "temporary", "pinned twice", "GPU twice"};
            std::string bad;
            for(int i = 0; i < 8; i++){
                Ctx c;
                Slot &mine = slotOf(c, 0x1000, 0, true), &idle = slotOf(c, 0x2000, 1, false);
                idle.tempBytes = 50;
                idle.hostGrown = true;
                size_t* const sizes[5] = {&idle.hostBytes, &idle.compBytes, &idle.decBytes, &idle.workBytes, &idle.tempBytes};
                if(i >= 1 && i <= 5) (*sizes[i - 1])--;
                if(i == 6) idle.hostBytes = 2*pinned + 1;
                if(i == 7) idle.tempBytes = 2*device + 1 - 4000 - 8000 - 100;
                MakeTurn t;
                const bool got = t.take(c, mine, 4000, all, pinned, device);
                // (and with the pinned buffer goes whether a read that decodes on the host grew it, which freeOrKeep goes by)
                const bool moved = mine.host && mine.comp && mine.dec && mine.work && mine.temp && mine.hostGrown && !idle.hostGrown, kept = !mine.host && !mine.comp && !mine.dec && !mine.work && !mine.temp;
                if(i ? got || !kept || t.ctx != &c : !got || !moved || t.ctx) bad += std::string(bad.empty() ? "" : ", ") + names[i];
            }
            check(bad.empty(), "T12 an idle set that holds the part to the byte is taken, one a byte short in any one of its five buffers, or a byte over twice the "
                  "pinned or the GPU bytes, is left alone" + (bad.empty() ? std::string() : " (wrong: " + bad + ")"));
        }
#if !defined(_WIN32)
        {
            // (what each child inherits counts a read that waits, which the child does not have)
            Ctx* const c = listed();
            MakeTurn holds;
            std::atomic<bool> ended{false};
            std::thread th;
            if(c){
                holds.take(*c, takeSlot(*c), 4000, need, pinned, device);
                Slot &mine = takeSlot(*c);
                th = std::thread([c, &mine, &need, &ended]{ while(!ended){ MakeTurn t; t.take(*c, mine, 4000, need, 5000, 15000); } });
            }
            int good = 0;
            double longest = 0;
            for(int i = 0; i < 6 && c; i++){
                std::fflush(stdout);
                if(!waiting(*c, 1)) break;
                const pid_t pid = fork();
                if(!pid) std::exit(7);
                double s = 0;
                const int st = pid > 0 ? endOf(pid, 5, s) : -1;
                good += st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 7;
                longest = std::max(longest, s);
            }
            ended = true;
            holds.leave();
            if(th.joinable()) th.join();
            check(good == 6, "T9 a child made by fork() while a read waits for its turn ends through exit() (" + std::to_string(good) + " of 6, " +
                  std::to_string(longest) + " s at most)");
        }
        {
            // (three that fail are enough: each can take the whole limit)
            int good = 0, bad = 0;
            double longest = 0, start = 0;
            std::string how;
            for(int i = 0; i < 40 && bad < 3; i++){
                std::fflush(stdout);
                const std::string ms = std::to_string(3 + i % 20);
                int ends[2];
                if(pipe(ends)) break;
                const double from = nowSeconds();
                const pid_t pid = fork();
                if(!pid){
                    dup2(ends[1], 1);
                    close(ends[0]);
                    close(ends[1]);
                    execl(argv[0], argv[0], "exit-beside-reads", ms.c_str(), (char*)nullptr);
                    _exit(9);
                }
                close(ends[1]);
                double s = 0, at[2] = {0, 0};
                const int st = pid > 0 ? endOf(pid, 60, s) : -1;
                const double to = nowSeconds();
                const bool told = read(ends[0], at, sizeof at) == (ssize_t)sizeof at;
                close(ends[0]);
                const double took = told ? to - at[1] : -1;
                const bool ok = st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 7 && told && took < makeTurnSeconds/2;
                good += ok;
                bad += !ok;
                if(!ok) how += " " + std::to_string(st) + " (" + std::to_string(s) + " s, of them " + (told ? std::to_string(at[0] - from) + " to begin and " + std::to_string(took) + " in exit()" : "exit() not called") + ")";
                longest = std::max(longest, took);
                if(told) start = std::max(start, at[0] - from);
            }
            check(good == 40, "T10 a process ends through exit() beside eight threads' reads, unharmed and with no wait for them (" + std::to_string(good) + " of 40, exit() " +
                  std::to_string(longest) + " s at most; to begin " + std::to_string(start) + " s at most" + (how.empty() ? std::string() : "; status" + how) + ")");
        }
#endif
    }
    std::printf("%d of %d slot checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
