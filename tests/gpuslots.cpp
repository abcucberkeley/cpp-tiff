// The bookkeeping of GPU reads' and writes' slots set aside after a timeout (src/gpu/gpucommon.cpp, built into this
// test, with a stand-in driver table): needs no GPU. A set-aside slot whose stream cannot be queried (a sticky CUDA
// error of its context: here a cuStreamQuery that fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no longer counted as set
// aside, so that it holds up no free elsewhere, and is never used again; one whose stream is captured into a graph in
// another thread (errors 900-907) still counts as running; a slot set aside in a context found reset is dead and not
// counted; a write slot set aside for the other slot's work counts until both streams are idle, and an idle slot goes
// back to use, its buffers kept.
#include <cstdio>
#include "gpu/gpucommon.h"

using namespace ctcuda;

static int failures = 0, total = 0;
static void check(bool ok, const char* what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if(!ok) failures++;
}

// (each stand-in stream's answer to cuStreamQuery, by its handle: 0x1000 + the answer)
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
    }
    {
        Ctx c;
        c.slots.emplace_back(new Slot());
        Slot &sl = *c.slots.back();
        sl.stream = streamAnswering(901);   // (CUDA_ERROR_STREAM_CAPTURE_INVALIDATED)
        sl.busy = true;
        setAside(&fake, c, sl);
        check(lostWorkPendingLocked(&fake, c) && sl.lost && !sl.dead && lostSlotCount() == 1, "a slot whose stream is being captured still counts");
        check(&takeSlot(c) != &sl, "a set-aside slot is not taken");
        sl.stream = streamAnswering(600);   // (CUDA_ERROR_NOT_READY)
        check(lostWorkPendingLocked(&fake, c) && lostSlotCount() == 1, "a slot whose stream is busy still counts");
        sl.stream = streamAnswering(0);
        sl.compBytes = 1 << 20;
        check(!lostWorkPendingLocked(&fake, c) && !sl.lost && !sl.dead && lostSlotCount() == 0, "a slot whose stream is idle goes back to use");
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
        check(ws.dead && !ws.lost && !ws.busy && lostSlotCount() == 0, "a slot set aside in a context found reset is dead and not counted");
    }
    {
        Ctx c;
        c.writeSlots.emplace_back(new WriteSlot());
        WriteSlot &w0 = *c.writeSlots.back();
        w0.stream = streamAnswering(0);
        w0.busy = true;
        setAside(&fake, c, w0, streamAnswering(600));
        check(lostWorkPendingLocked(&fake, c) && w0.lost && lostSlotCount() == 1, "a write slot set aside for the other slot's busy stream counts");
        w0.lostAlsoOn = streamAnswering(0);
        check(!lostWorkPendingLocked(&fake, c) && !w0.lost && !w0.lostAlsoOn && lostSlotCount() == 0, "once both streams are idle it goes back to use");
    }
    std::printf("%d of %d slot checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
