// The bookkeeping of GPU reads' and writes' slots set aside after a timeout (src/gpu/gpucommon.cpp, built into this
// test, with a stand-in driver table): needs no GPU. A set-aside slot whose stream cannot be queried (a sticky CUDA
// error of its context: here a cuStreamQuery that fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no longer counted as set
// aside, so that it holds up no free elsewhere, and is never used again; one whose stream is captured into a graph in
// another thread (errors 900-907) still counts as running; a slot set aside in a context found reset is dead and not
// counted; a write slot set aside for the other slot's work counts until both streams are idle, and an idle slot goes
// back to use, its buffers kept.
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <string>
#include <thread>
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
        d.cuMemFree = +[](CUdeviceptr) -> CUresult { frees++; return 0; };
        d.cuPointerGetAttribute = +[](void* v, int, CUdeviceptr) -> CUresult { *(unsigned long long*)v = sentinelIdNow; return 0; };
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
        // (kernels out of memory)
        failWith = 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
        loadFails = 1;
        const bool t1 = fails(0x100);
        const int loads1 = loads, frees1 = frees, unloads1 = unloads;
        const bool t1b = fails(0x100);
        check(t1 && loads1 == 1 && frees1 == 1 && unloads1 == 0 && t1b && loads == 1 && allocs == 1,
              "kernels that ran out of memory: the sentinel let go, no module to unload, the next call within 3 s failing at once (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ", unloads " + std::to_string(unloads) + ")");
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
        const bool p1 = fails(0x200), p2 = fails(0x200);
        check(p1 && p2 && loads == 1 && frees == 1 && unloads == 0, "kernels that cannot be loaded (invalid PTX) are not tried again, the next call failing at once (loads " +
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
    }
    std::printf("%d of %d slot checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
