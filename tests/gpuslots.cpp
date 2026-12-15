// The bookkeeping of GPU reads' and writes' slots set aside after a timeout (src/gpu/gpucommon.cpp, built into this
// test, with a stand-in driver table): needs no GPU. A set-aside slot whose stream cannot be queried (a sticky CUDA
// error of its context: here a cuStreamQuery that fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no longer counted as set
// aside, so that it holds up no free elsewhere, and is never used again; one whose stream is captured into a graph in
// another thread (errors 900-907) still counts as running; a slot set aside in a context found reset is dead and not
// counted; a write slot set aside for the other slot's work counts until both streams are idle, and an idle slot goes
// back to use, its buffers kept. Also CPPTIFF_GPU_KEEP_MB's numbers, a context's setup and its failures (a failure kept
// for 3 s says it is an earlier attempt's; a sentinel the driver cannot tell the ID of is kept where the setup works and
// freed after the contexts' lock where it fails), which idle slots' pinned buffers a read decoded on the host lets go
// as it ends alone (CPPTIFF_GPU_KEEP_MB=64), and the buffer it keeps for a strip or tile that alone stages more than its
// parts may (soloPinnedKeep). And beside CUDA graph captures: checkCallerStream's answers to a stream being captured or
// the legacy default stream beside a capture, CaptureRelaxed's exchange of the thread's mode, and the text of a wait
// that failed before the call had queued work of its own.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include "gpu/gpucommon.h"

using namespace ctcuda;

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

static CUresult query(CUstream s){ return (CUresult)((uintptr_t)s - 0x1000); }
static CUstream streamAnswering(CUresult r){ return (CUstream)(uintptr_t)(0x1000 + r); }

int main(){
    // (the cap the frees at a call's end trim pinned buffers by, read once, before any thread: half of it 32 MiB)
#ifdef _WIN32
    _putenv_s("CPPTIFF_GPU_KEEP_MB", "64");   // (Windows has no setenv)
#else
    setenv("CPPTIFF_GPU_KEEP_MB", "64", 1);
#endif
    Api fake{};
    fake.cuStreamQuery = query;
    {
        Ctx c;
        c.slots.emplace_back(new Slot());
        Slot &sl = *c.slots.back();
        sl.stream = streamAnswering(700);   // (CUDA_ERROR_ILLEGAL_ADDRESS)
        sl.busy = true;
        setAside(&fake, c, sl);
        check(lostSlotCount() == 1 && sl.lost && !sl.busy, "a slot set aside is counted and given back");
        const bool pending = lostWorkPendingLocked(&fake, c);
        check(!pending && sl.dead && !sl.lost && lostSlotCount() == 0, "a set-aside slot whose stream query fails is dead and not counted");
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
        check(lostWorkPendingLocked(&fake, c) && sl.lost && !sl.dead && lostSlotCount() == 1 && counted(c) && c.lostCount.load() == 1,
              "a slot whose stream is being captured still counts, in its context too");
        check(&takeSlot(c) != &sl, "a set-aside slot is not taken");
        sl.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY)
        check(lostWorkPendingLocked(&fake, c) && lostSlotCount() == 1, "a slot whose stream is busy still counts");
        sl.stream = streamAnswering(0);
        sl.compBytes = 1 << 20;
        check(!lostWorkPendingLocked(&fake, c) && !sl.lost && !sl.dead && lostSlotCount() == 0 && counted(c) && c.lostCount.load() == 0,
              "a slot whose stream is idle goes back to use, counted no more");
        c.slots.back()->busy = false;
        Slot &again = takeSlot(c);
        check(&again == &sl && sl.compBytes == (size_t)1 << 20, "it is taken again, its buffers kept");
    }
    {
        Ctx stale;
        stale.stale = true;
        stale.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &ws = *stale.writeSlots.back();
        ws.stream = streamAnswering(600);
        ws.busy = true;
        setAside(&fake, stale, ws);
        check(ws.dead && !ws.lost && !ws.busy && lostSlotCount() == 0 && counted(stale), "a slot set aside in a context found reset is dead and not counted");
    }
    {
        Ctx c;
        c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &w0 = *c.writeSlots.back();
        w0.stream = streamAnswering(0);
        w0.busy = true;
        setAside(&fake, c, w0, streamAnswering(600));
        check(lostWorkPendingLocked(&fake, c) && w0.lost && lostSlotCount() == 1 && counted(c), "a write slot set aside for the other slot's busy stream counts");
        w0.lostAlsoOn = streamAnswering(0);
        check(!lostWorkPendingLocked(&fake, c) && !w0.lost && !w0.lostAlsoOn && lostSlotCount() == 0 && counted(c), "once both streams are idle it goes back to use");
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
    // A context's setup (a stand-in driver table). A failure that may not recur (kernels or the sentinel allocation out of
    // memory) is kept for 3 s, the calls meanwhile failing at once without trying again, and then tried again by the next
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
            if(allocFails > 0){ allocFails--; return (CUresult)2; }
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
        // (kernels out of memory)
        failWith = 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
        loadFails = 1;
        const std::string e1 = error(0x100);
        const int loads1 = loads, frees1 = frees, unloads1 = unloads;
        const std::string e1b = error(0x100);
        check(!e1.empty() && loads1 == 1 && frees1 == 1 && unloads1 == 0 && !e1b.empty() && loads == 1 && allocs == 1,
              "kernels that ran out of memory: the sentinel let go, no module to unload, the next call within 3 s failing at once (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ", unloads " + std::to_string(unloads) + ")");
        check(e1.find(earlier) == std::string::npos && e1b.find(earlier) != std::string::npos && e1b.find(e1) == 0,
              "the failure the next call returns says it is an earlier attempt's, the first call's not: \"" + e1b + "\"");
        // (the sentinel allocation out of memory)
        loads = frees = unloads = allocs = 0;
        allocFails = 1;
        const bool s1 = fails(0x400), s1b = fails(0x400);
        check(s1 && s1b && allocs == 1 && loads == 0 && frees == 0 && unloads == 0,
              "a sentinel allocation that ran out of memory fails the setup, the next call within 3 s failing at once (allocations " +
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
        // (a context found reset while a slot is set aside in it: both counts drop it, and the call sets up a new one)
        Ctx &c3 = context(&d, (CUcontext)(uintptr_t)0x300);
        Slot &sl = takeSlot(c3);
        sl.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY: its work still runs)
        setAside(&d, c3, sl);
        const bool counted1 = lostSlotCount() == 1 && c3.lostCount.load() == 1;
        sentinelIdNow = 78;   // (the sentinel's buffer is another: the context was reset)
        loads = 0;
        Ctx* fresh = nullptr;
        try{ fresh = &context(&d, (CUcontext)(uintptr_t)0x300); } catch(const Fail&){}
        check(counted1 && fresh && fresh != &c3 && c3.stale && sl.dead && !sl.lost && c3.lostCount.load() == 0 &&
              lostSlotCount() == 0 && loads == 1, "a context found reset: its set-aside slot dead, the process's and the context's counts 0, a new context set up");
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
        const bool none = lostSlotCount() == 0 && callsInFlightCount() == 0;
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
                CallInFlight other, self;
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
    std::printf("%d of %d slot checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
