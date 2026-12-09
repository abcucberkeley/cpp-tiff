// The bookkeeping of GPU reads' and writes' slots set aside after a timeout (src/gpu/gpucommon.cpp, built into this
// test, with a stand-in driver table): needs no GPU. A set-aside slot whose stream cannot be queried (a sticky CUDA
// error of its context: here a cuStreamQuery that fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no longer counted as set
// aside, so that it holds up no free elsewhere, and is never used again; one whose stream is captured into a graph in
// another thread (errors 900-907) still counts as running; a slot set aside in a context found reset is dead and not
// counted; a write slot set aside for the other slot's work counts until both streams are idle, and an idle slot goes
// back to use, its buffers kept.
#include <algorithm>
#include <cstdio>
#include <string>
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
    // CPPTIFF_GPU_KEEP_MB: MB, fractions taken, below 0 and not a number meaning 0; unset or empty, 1024 MB or an eighth
    // of the memory the process may use, whichever is less
    {
        const uint64_t mb = (uint64_t)1 << 20, dflt = std::min<uint64_t>(1024*mb, memoryBudget()/8);
        check(keptPinnedCapFrom("64") == 64*mb && keptPinnedCapFrom("0.5") == mb/2 && keptPinnedCapFrom("-3") == 0 &&
              keptPinnedCapFrom("abc") == 0 && keptPinnedCapFrom("1e30") == (uint64_t)1e18, "CPPTIFF_GPU_KEEP_MB's numbers");
        check(keptPinnedCapFrom(nullptr) == dflt && keptPinnedCapFrom("") == dflt && dflt > 0 && dflt <= 1024*mb,
              "CPPTIFF_GPU_KEEP_MB's default: " + std::to_string(dflt/mb) + " MB (memory budget " + std::to_string(memoryBudget()/mb) + " MB)");
    }
    // Kernels that cannot be loaded (a stand-in driver table): a failure that may not recur (out of memory) is tried
    // again by the next call, which then works, and the module and sentinel allocation are let go each time; one that
    // will (invalid PTX) is kept, and the next call fails with it without loading again
    {
        static int loads, frees, unloads, loadFails;
        static CUresult failWith;
        Api d{};
        d.cuStreamQuery = query;
        d.cuCtxGetDevice = +[](CUdevice* v) -> CUresult { *v = 0; return 0; };
        d.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult { *v = what == 75 ? 7 : what == 76 ? 0 : 80; return 0; };
        d.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { *p = 0x5000; return 0; };
        d.cuMemFree = +[](CUdeviceptr) -> CUresult { frees++; return 0; };
        d.cuPointerGetAttribute = +[](void* v, int, CUdeviceptr) -> CUresult { *(unsigned long long*)v = 77; return 0; };
        d.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned, int*, void**) -> CUresult {
            loads++;
            *m = (CUmodule)(uintptr_t)0x6000;
            if(loadFails > 0){ loadFails--; return failWith; }
            return 0;
        };
        d.cuModuleUnload = +[](CUmodule) -> CUresult { unloads++; return 0; };
        d.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7000; return 0; };
        failWith = 2;   // (CUDA_ERROR_OUT_OF_MEMORY)
        loadFails = 1;
        bool threw = false;
        try{ context(&d, (CUcontext)(uintptr_t)0x100); } catch(const Fail&){ threw = true; }
        const bool freed = frees == 1 && loads == 1;
        bool second = false;
        try{ second = context(&d, (CUcontext)(uintptr_t)0x100).ctx == (CUcontext)(uintptr_t)0x100; } catch(const Fail&){}
        check(threw && freed && second && loads == 2, "kernels that ran out of memory are loaded again by the next call, which works (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ")");
        failWith = 218;   // (CUDA_ERROR_INVALID_PTX)
        loadFails = 1;
        loads = frees = unloads = 0;
        bool t1 = false, t2 = false;
        try{ context(&d, (CUcontext)(uintptr_t)0x200); } catch(const Fail&){ t1 = true; }
        try{ context(&d, (CUcontext)(uintptr_t)0x200); } catch(const Fail&){ t2 = true; }
        check(t1 && t2 && loads == 1 && frees == 1, "kernels that cannot be loaded (invalid PTX) are not tried again, the next call failing at once (loads " +
              std::to_string(loads) + ", sentinel frees " + std::to_string(frees) + ")");
    }
    std::printf("%d of %d slot checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
