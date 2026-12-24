#include "gpuwritetiff.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <utility>
#include <thread>
#include <vector>
#include <omp.h>
#include <zstd.h>
#include "tiffio.h"
#include "lzwencode.h"
#include "parallelwritetiff.h"
#include "preparedwrite.h"
#include "forksafety.h"
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadtiff.h"
#include "apiexport.h"

using namespace ctcuda;

namespace {

// How a write's strips get to the file: copied as they are, compressed by nvCOMP, or copied and compressed on the host
enum How { AsTheyAre, OnGpu, OnHost };

// The biggest strips nvCOMP compresses in one zstd frame (16 MiB, as cpp-zarr finds)
const uint64_t zstdMaxStream = (uint64_t)1 << 24;
// The CPU writer's zstd level, for strips compressed on the host
const int hostZstdLevel = 1;

double secondsSince(std::chrono::steady_clock::time_point t0){
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The writer failed: its message (writerWhy, which the writer's thread sets) is read once that thread has ended
struct WriterFailed : Fail { WriterFailed() : Fail("the writer failed"){} };

bool envOn(const char* name){
    const char* e = std::getenv(name);
    return e && *e && std::atoi(e) == 1;
}

// A write's strips: strip i is strip i % perSlice of slice i / perSlice
struct Strips {
    uint64_t x = 0, y = 0, spp = 0, es = 0, rows = 0, perSlice = 0, rowBytes = 0, sliceBytes = 0;
    uint64_t rowsOf(uint64_t i) const { return std::min(rows, y - (i % perSlice)*rows); }
    uint64_t bytes(uint64_t i) const { return rowsOf(i)*rowBytes; }
    // where strip i starts in row-major data (the strips follow each other)
    uint64_t offset(uint64_t i) const { return (i / perSlice)*sliceBytes + (i % perSlice)*rows*rowBytes; }
};

// A run of strips that goes to the GPU and back at once
struct Part {
    uint64_t begin = 0, end = 0, bytes = 0;
};

// Each part's tables in its slot's work buffer, in 8-byte words: those the host fills (copied to the GPU at
// once), then those the GPU fills (copied back at once)
struct Tables {
    uint64_t n = 0;
    uint64_t gather = 0, src = 0, inOff = 0, inPtr = 0, inLen = 0, outPtr = 0, hostWords = 0;
    uint64_t outLen = 0, off = 0, total = 0, status = 0, words = 0;
    Tables(uint64_t strips, bool gathers){
        n = strips;
        uint64_t w = 0;
        gather = w; w += gathers ? 4*n : 0;
        src = w; w += n;
        inOff = w; w += n;
        inPtr = w; w += n;
        inLen = w; w += n;
        outPtr = w; w += n;
        hostWords = w;
        outLen = w; w += n;
        off = w; w += n;
        total = w; w += 1;
        status = w; w += (n + 1)/2;   // (statuses are 4 bytes)
        words = w;
    }
    uint64_t resultBytes() const { return 8*(words - hostWords); }
};

}  // namespace

CPPTIFF_API bool gpuWriteTiffAvailable(std::string &why){
    return gpuReadTiffAvailable(why);
}

CPPTIFF_API uint8_t gpuWriteTiff(const char* fileName, const void* data, const uint64_t x, const uint64_t y, const uint64_t z,
                     const uint64_t bits, const uint64_t samples, const uint16_t sampleFormat,
                     const std::string &compression, const char* modeGiven, const bool flipXY, const uint64_t tileSize,
                     void* stream, const int threadsGiven, std::string &errString){
    return gpuWriteTiff(fileName, data, x, y, z, bits, samples, sampleFormat, compression, modeGiven, flipXY, tileSize, stream,
                        threadsGiven, errString, nullptr);
}

// (the write itself; gpuWriteTiff, below, marks its context "cannot tell" where it must, see CallMark)
static uint8_t writeBody(const char* fileName, const void* data, const uint64_t x, const uint64_t y, const uint64_t z,
                         const uint64_t bits, const uint64_t samples, const uint16_t sampleFormat,
                         const std::string &compression, const char* modeGiven, const bool flipXY, const uint64_t tileSize,
                         void* stream, const int threadsGiven, std::string &errString, GpuTiffScratch* scratch, CallMark &mk){
    if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->startShort = false; }
    errString.clear();
    const std::string name = fileName ? fileName : "";
    std::string comp(compression);
    for(char &ch : comp) ch = (char)std::tolower((unsigned char)ch);
    if(comp.empty()) comp = "none";
    const char* mode = modeGiven ? modeGiven : "w";
    if(!fileName || !*fileName){ errString = "no file name was given"; return 1; }
    if(comp != "lzw" && comp != "zstd" && comp != "none"){
        errString = "unknown compression \""+compression+"\" (use lzw, zstd or none)";
        return 1;
    }
    if(strcmp(mode, "w") && strcmp(mode, "wc") && strcmp(mode, "wf") && strcmp(mode, "a")){
        errString = std::string("mode \"")+mode+"\" is not supported. Use w, wc or a for mode type";
        return 1;
    }
    if(bits != 8 && bits != 16 && bits != 32 && bits != 64){
        errString = std::to_string(bits)+"-bit samples are not supported";
        return 1;
    }
    if(samples != 1 && samples != 3 && samples != 4){
        errString = std::to_string(samples)+" samples per pixel are not supported (1 = grayscale, 3 = RGB, 4 = RGBA)";
        return 1;
    }
    if(!x || !y || !z){
        errString = "there is nothing to write ("+std::to_string(x)+" x "+std::to_string(y)+" pixels, "+std::to_string(z)+" slices)";
        return 1;
    }
    if(x > 0xFFFFFFFFull || y > 0xFFFFFFFFull){
        errString = "a TIFF image is at most 4294967295 pixels wide and high";
        return 1;
    }
    if(tileSize % 16){
        errString = "tile size "+std::to_string(tileSize)+" is not a multiple of 16";
        return 1;
    }
    // (the data's bytes, which every size below is a part of, in 64 bits)
    {
        uint64_t n = 0;
        if(__builtin_mul_overflow(x, y, &n) || __builtin_mul_overflow(n, samples*(bits/8), &n) || __builtin_mul_overflow(n, z, &n)){
            errString = std::to_string(x)+" x "+std::to_string(y)+" x "+std::to_string(z)+" pixels are more bytes than memory can hold";
            return 1;
        }
    }
    // (in a child made by fork(), on the thread that forked: the host's parallel region, of at least two threads, where
    // strips are compressed on the host (hostLoop), runs on the child's thread for parallel regions, see forksafety.h;
    // uncompressed strips need none, and a tiled write's CPU writer takes that route itself)
    if(comp != "none" && cpptiff_fork::needRegionThreadFor(std::max(2, threadsGiven > 0 ? threadsGiven : omp_get_max_threads()))){
        uint8_t r = 1;
        // (whether the call on the child's thread began: an exception out of it, which it does not throw, may have left
        // GPU work queued, and its error then says so, as gpuWriteTiff's own errors do)
        bool began = false;
        try{
            void* const s = streamForHandOff(stream, "write");
            std::string why;
            if(!cpptiff_fork::onRegionThread([&]{
                   began = true;
                   r = gpuWriteTiff(fileName, data, x, y, z, bits, samples, sampleFormat, compression, modeGiven, flipXY, tileSize,
                                    s, threadsGiven, errString, scratch);
               }, &why)){
                errString = "GPU write of \""+name+"\": "+why;
                return 1;
            }
        }
        catch(const std::exception &e){
            if(began){
                // (the call on the child's thread marked its own context as it ended, where it had to)
                errString = gpuText(std::string("could not confirm that the GPU finished this write (")+e.what()+"); its work may still read the data");
                return 1;
            }
            // (a failure of the GPU path, as CUDA unusable in this child, keeps CPPTIFF_GPU_ERROR_PREFIX in front)
            std::string m = e.what();
            const bool gpu = isGpuText(m);
            if(gpu) m.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
            errString = "GPU write of \""+name+"\": "+m;
            if(gpu) errString = gpuText(errString);
            return 1;
        }
        CPPTIFF_RETHROW_FORCED_UNWIND
        catch(...){
            errString = began ? gpuText("could not confirm that the GPU finished this write; its work may still read the data")
                              : "GPU write of \""+name+"\": an unknown exception";
            return 1;
        }
        return r;
    }
    std::string why;
    const Api* a = api(&why);
    if(!a){
        errString = gpuText("GPU writes cannot run here: "+why);
        return 1;
    }
    // (under way until its end, or a tiled write's copy to the host has ended: counted in the process from here
    // (releaseBuffers), and in its context once that is known (inFlight.enter, below), until it leaves the counts in the
    // frees at its end, after them or as it keeps its buffers (see freeOrKeep, RoomTurn), or else as it returns)
    CallInFlight inFlight;
    // (the thread's capture mode relaxed for the call, so that it runs beside a CUDA graph capture and leaves it valid:
    // see CaptureRelaxed; made before finish below, so that it outlives both its calls)
    const CaptureRelaxed relaxed(a);
    // (the turn of a write that waits for the other calls' end for want of GPU memory: see RoomTurn and the reservation
    // below; it outlives finish's frees and ends before inFlight)
    RoomTurn turn;
    const int threads = threadsGiven > 0 ? threadsGiven : std::max(1, omp_get_max_threads());
    const CUstream s = (CUstream)stream;
    const bool profile = std::getenv("CPPTIFF_GPU_PROFILE") && *std::getenv("CPPTIFF_GPU_PROFILE");
    // (CPPTIFF_GPU_STRICT=1: a zstd write that would be compressed on the host for want of nvCOMP fails instead;
    // CPPTIFF_GPU_TEST_NO_CPU=1, for the tests only: also one that would be compressed on the host for another reason,
    // but CPPTIFF_GPU_WRITE_HOST, or copied to the host whole for the CPU writer)
    const bool strict = envOn("CPPTIFF_GPU_STRICT"), noCpu = envOn("CPPTIFF_GPU_TEST_NO_CPU");
    const auto tStart = std::chrono::steady_clock::now();
    double tGpu = 0, tWriter = 0, tEncode = 0, tGate = 0;   // (tGate: the time it waited at its entry for a call short of GPU memory)
    const uint64_t es = bits/8;
    Strips g;
    g.x = x; g.y = y; g.spp = samples; g.es = es;
    g.rowBytes = x*samples*es;
    g.sliceBytes = y*g.rowBytes;
    const uint64_t totalBytes = g.sliceBytes*z;

    // The writer's state: its chunks, its progress, and whether either side failed
    std::unique_ptr<PreparedChunk[]> chunks;
    std::atomic<int64_t> writerChunk{0};
    std::atomic<bool> failed{false};
    std::string writerWhy;
    std::future<uint8_t> writer;
    WriteSlot* slots[2] = {nullptr, nullptr};
    Ctx* cx = nullptr;
    CUevent callerDone = nullptr;
    // At the end, and after an error: the writer ends (an error has set failed, which stops it), and the slots are
    // given back once their GPU work has finished (after an error, work may have been queued after the slot's last
    // event: an event recorded on each stream that has part work of the write is waited for, one limit for both; slots
    // whose work does not finish then, or that already timed out (lostW), are set aside until it ends, see context, and
    // the error says so: lostWhy). Every part's GPU work uses the buffers the first slot holds for the write (sh,
    // below), so when the second slot's work is lost the first slot is set aside too, for that work's stream; both are
    // decided before either is given back. Then the buffers the write outgrew are freed, or kept for later.
    double timeout = 0;
    std::string lostWhy;
    int setAsideN = 0;   // (slots set aside as the write ended, for its error)
    bool lostW[2] = {false, false}, queuedW[2] = {false, false};
    CallSlots ownSlots;
    ownSlots.what = "write";
    std::vector<uint64_t> laterDev, laterHost;
    // (whether the write allocated: it did not fit, or a buffer grew after all; it then asks the free memory again as it
    // ends, see freeOrKeep)
    bool memChanged = false;
    // A write that the GPU lacks the memory for (see the reservation below). exact: its buffers are made of the bytes
    // asked from now on; tight: room made and parts cut (to partCap); noMemory: it failed for want of GPU memory, and
    // gives back its slots' GPU buffers as it ends; freedIdle: whether the library's idle buffers were freed the last
    // time it made room; waited: it has waited for the other calls; hostForMemory: its zstd strips went to the host's
    // compressor for want of GPU memory for nvCOMP's. fc: its count of the free memory (see FreeCount).
    bool exact = false, tight = false, noMemory = false, freedIdle = false, waited = false, hostForMemory = false;
    // (the plan in hand was tried again as it is after a later shortfall: see the reservation's ladder)
    bool triedAgain = false;
    uint64_t partCap = 0;
    FreeCount fc;
    // GPU memory lent to the write (scratch, see GpuTiffScratch): the places in it of the buffers its parts share with
    // both slots' tables (owner 1, from the block's start) and of the packed strips of the part packing (owner 2, from
    // its end), and what they needed; B: those five buffers as the write uses them (0 in, 1 out, 2 temp, 3 and 4 the
    // slots' tables: the block's, the slots' own, or the write's own); mine: the buffers the write made for itself alone
    // (those five, and 5 and 6 the slots' packed strips; freed at its end, never put in a slot). planFive, planPacked: the
    // five's bytes laid out and the packed strips' estimate as the write first planned zstd on the GPU; packedSeen: the most
    // a part packed. needed and used are set on every return (report)
    Lent lent;
    PartBufs B, mine;
    mine.from = 2;
    uint64_t planFive = 0, planPacked = 0, packedSeen = 0, ownMade = 0;
    bool plannedGpu = false;
    // (its place among the zstd writes lent memory, and whether it went to the host by an offer: see ZstdPlace)
    ZstdPlace place;
    bool byOffer = false;
    // (what the write needed: a write that planned zstd on the GPU the five and its packed strips, as it packed them when
    // it packed on the GPU and cut no part, else the planned estimate (also after a switch to the host's compressor: the
    // GPU route's need, so that the next call is lent enough); else what its places needed (a write the route check sent
    // to the host before it planned the GPU route: the host route's, see gpureadtiff.h); a tiled write none, nor one that
    // went to the host by an offer, whose block was of the right size as far as it knows)
    auto report = [&](){
        if(!scratch) return;
        uint64_t n = byOffer ? 0 : lent.needed;
        if(plannedGpu) n = std::max(n, planFive + (packedSeen && !partCap ? al4k(packedSeen + 16) : planPacked) + 8192);
        scratch->needed = n;
        scratch->used = lent.used;
    };
    auto finish = [&](bool afterError){
        if(writer.valid()) writer.wait();
        if(!cx) return;
        CtxScope sc(a, cx->ctx);
        // (a write that took no slot, a tiled one or one that failed before, and outgrew nothing: nothing to free, nor
        // the contexts' lock to take)
        const bool tookSlots = slots[0] || slots[1];
        CUevent wait[2] = {nullptr, nullptr};
        for(int k = 0; k < 2; k++) lostW[k] = lostW[k] || ownSlots.lost[k];
        if(!ownSlots.why.empty()){ try{ lostWhy = ownSlots.why; } catch(...){} }
        CUresult broke = (CUresult)0;             // (the first error of the calls that ask for the slots' work, one that ends the context before others)
        const auto fails = [&](const CUresult r){ if(endsContext(r) ? !endsContext(broke) : r && !broke) broke = r; return r != 0; };
        for(int k = 0; k < 2; k++){
            WriteSlot* sl = slots[k];
            if(!sl || lostW[k] || !sl->done) continue;
            const bool work = afterError && queuedW[k] && sl->stream;
            // (or something beside its parts still on its stream: as a read's)
            const bool look = !work && besideAtWork(a, *sl);
            if(look && (lostW[0] || lostW[1])) lostW[k] = true;
            else if(work || look){
                if(fails(a->cuEventRecord(sl->done, sl->stream))) lostW[k] = true;
                else wait[k] = sl->done;
            }
            else if(fails(a->cuEventQuery(sl->done))) lostW[k] = true;
        }
        std::string waitWhy;
        if(wait[0] || wait[1]){
            bool waitFailed = false;
            try{ waitForAll(a, wait, 2, timeout, "write", callerDone); }
            catch(const std::exception &e){
                waitFailed = true;
                try{ waitWhy = e.what(); } catch(...){}
            }
            for(int k = 0; k < 2; k++) if(wait[k] && (waitFailed || a->cuEventQuery(wait[k]))) lostW[k] = true;
        }
        CUstream also = nullptr;
        if(slots[0] && slots[1] && lostW[1] && !lostW[0]){
            lostW[0] = true;
            also = slots[1]->stream;
        }
        for(int k = 0; k < 2; k++){
            WriteSlot* &sl = slots[k];
            if(!sl) continue;
            if(lostW[k]){
                setAsideN++;
                mk.setAside++;
                setAside(a, *cx, *sl, k == 0 ? also : nullptr);
            }
            else{
                // (a write that failed for want of GPU memory keeps none: its slots' GPU buffers go with the ones it
                // outgrew, freed with the idle slots' when it ends alone; not in a context marked "cannot tell", where
                // nothing let go is ever freed: there they stay the slot's, for the next call)
                // (a want of host memory there leaves the slot's buffers the slot's, dropDevice changing nothing when it
                // throws, and the slot is given back all the same)
                if(noMemory && !cx->cannotTell.load()){ try{ dropDevice(*sl, laterDev); } catch(...){} }
                giveWriteSlot(*cx, *sl);
            }
            sl = nullptr;
        }
        if(setAsideN && lostWhy.empty()){
            try{ lostWhy = !waitWhy.empty() ? waitWhy : unconfirmedText("write", endsContext(broke) ? errorText(a, broke) : "a CUDA error", queuedW[0] || queuedW[1]); }
            catch(...){}
        }
        // (the buffers the write made for itself alone go with the ones it outgrew: freed now when it ends alone, else kept
        // in the context's list, also while a slot is set aside, whose work may still use them)
        // (room for them made first; should even that fail for want of host memory, a buffer that cannot be put in the
        // list stays the write's, pointer and size, and is lost with it, never freed while work may use it)
        bool own = false;
        for(int i = 0; i < 7; i++) own = own || mine.p[i];
        if(own){ try{ roomFor(laterDev, 7); } catch(...){} }
        for(int i = 0; i < 7; i++) if(mine.p[i]){
            try{ laterDev.push_back((uint64_t)mine.p[i]); } catch(...){ continue; }
            ownMade += mine.b[i];
            mine.p[i] = 0;
            mine.b[i] = 0;
            memChanged = true;
        }
        if(tookSlots || !laterDev.empty() || !laterHost.empty()){
            try{ freeOrKeep(a, *cx, laterDev, laterHost, false, 0, memChanged, noMemory && setAsideN == 0, &inFlight); }
            catch(...){}
        }
        // (after the frees, which may still ask for it: see CallSlots)
        if(callerDone){ a->cuEventDestroy(callerDone); callerDone = nullptr; }
        // (for tests, CPPTIFF_GPU_TEST_FAIL=endlinger:0: the call stays 0.3 s after the frees at its end, so that another
        // call's end falls beside it)
        if(testHook("endlinger", 0)) std::this_thread::sleep_for(std::chrono::milliseconds(300));
    };
    size_t nParts = 0;
    uint64_t gpuBytes = 0, pinnedBytes = 0;   // (the slots' buffers, for CPPTIFF_GPU_PROFILE)
    // (for CPPTIFF_GPU_PROFILE: the parts' limit, the free memory it took and how that was had)
    uint64_t partLimit = 0, freeUsed = 0;
    const char* freeHow = "not asked";
    How how = AsTheyAre;
    try{
        requireGpuMemory(a, data, "the data");
        const CUcontext ctx = memoryContext(a, data);
        CtxScope scope(a, ctx);
        // (lent memory that is not device memory of the data's context: fails here, with nothing queued)
        if(scratch && scratch->base && scratch->bytes){
            std::string w;
            if(!lentMemoryOk(a, scratch->base, scratch->bytes, ctx, w)) throw Fail("the GPU memory lent to this write (GpuTiffScratch) "+w);
            lent.set(scratch->base, scratch->bytes);
        }
        // (a stream that is being captured into a CUDA graph, or the legacy default stream beside a capture of a stream
        // that synchronizes with it: fails here, with nothing set up or queued and the capture as it was)
        checkCallerStream(a, s, "write");
        // (an earlier call's work that timed out still running in this context: this call fails at once, before it
        // allocates, frees or queues anything, which could wait for that work; it queued nothing. Work set aside in
        // other contexts, on this GPU or another, does not hold it up)
        Ctx* found = &context(a, ctx);
        // (while a call short of GPU memory waits in this context for its calls under way to end, this one waits here,
        // not yet counted in it, until that call has made its room or this one's time limit has passed; then the
        // context is looked up again, in case it was reset meanwhile)
        if(roomWantedNow(*found)){
            const auto tg = std::chrono::steady_clock::now();
            waitAtGate(*found, gateSeconds(totalBytes));
            tGate = secondsSince(tg);
            // (a capture begun on its stream meanwhile is refused before anything is recorded there)
            checkCallerStream(a, s, "write");
            found = &context(a, ctx);
        }
        Ctx &c = *found;
        // (counted in c from here: before it takes a slot, sets anything up or queues anything in c)
        inFlight.enter(c);
        cx = &c;
        mk.ctx = &c;
        timeout = ownSlots.timeout = gpuTimeout(30.0 + (double)totalBytes/50e6);
        ownSlots.after = &callerDone;

        // A tiled write: copied to the host whole and written by the CPU writer
        if(tileSize){
            if(noCpu) throw Fail("CPPTIFF_GPU_TEST_NO_CPU is set, and a tiled write is written from a copy in host memory");
            std::unique_ptr<uint8_t, decltype(&std::free)> host((uint8_t*)std::malloc(totalBytes), &std::free);
            if(!host) throw Fail("out of host memory for a copy of the data ("+std::to_string(totalBytes >> 20)+" MiB)");
            ck(a, a->cuMemcpyDtoHAsync(host.get(), (CUdeviceptr)(uintptr_t)data, totalBytes, s), "cuMemcpyDtoHAsync");
            ck(a, a->cuStreamSynchronize(s), "cuStreamSynchronize");
            // (its GPU work done: the CPU writer's time holds back no other call's frees)
            inFlight.end();
            if(writeTiffParallelHelper(fileName, host.get(), bits, mode, x, y, z, 0, flipXY, comp, sampleFormat, tileSize, samples))
                throw Fail("the CPU writer could not write \""+name+"\" (its message is above)");
            finish(false);
            return 0;
        }

        // How the strips are made, and their rows: the CPU writer's, but for zstd strips bigger than nvCOMP compresses
        const uint64_t rowsCpu = preparedStripRows(x, y, z, samples*es);
        g.rows = rowsCpu;
        how = comp == "zstd" ? OnGpu : comp == "lzw" ? OnHost : AsTheyAre;
        std::string hostWhy, nvWhy;
        bool forWantOfNvcomp = false, cannotStart = false;
        // (what a zstd write that goes to the host's compressor for want of GPU memory says once: see toHost, below)
        uint64_t hostNeed = 0, hostFree = 0;
        if(how == OnGpu){
            // (nvCOMP loaded only now, when a write would compress zstd strips with it: without it they are compressed
            // on the host)
            if(envOn("CPPTIFF_GPU_WRITE_HOST")) hostWhy = "CPPTIFF_GPU_WRITE_HOST is set";
            // (and that it runs on this GPU: a CUDA 13 build does not on a Volta one)
            else if(!nvcomp(a, &nvWhy) || !nvcompRunsOn(a, c.cc, nvWhy)){ hostWhy = "nvCOMP is not available ("+nvWhy+")"; forWantOfNvcomp = true; }
            else if(!a->compressAsync[Zstd]){
                // (said once on stderr, and to MATLAB, as for an nvCOMP not found)
                nvWhy = "the nvCOMP loaded ("+a->nvcompPath+", version "+a->nvcompVersion+") does not compress zstd";
                hostWhy = "nvCOMP is not available ("+nvWhy+")";
                forWantOfNvcomp = true;
            }
            // (a compressor whose start failed in this context for want of GPU memory: nvCOMP keeps that, see Ctx::nvZstd)
            else if(c.nvComp.load() == NvCannotStart){
                nvWhy = nvCannotStartWhy("zstd compressor");
                hostWhy = "nvCOMP is not available ("+nvWhy+")";
                forWantOfNvcomp = cannotStart = true;
            }
            else if(g.rowBytes > zstdMaxStream) hostWhy = "a row is more than nvCOMP compresses in one zstd frame";
            else if(g.rows*g.rowBytes > zstdMaxStream) g.rows = std::max<uint64_t>(1, zstdMaxStream/g.rowBytes);
            if(!hostWhy.empty()){
                if(strict && forWantOfNvcomp)
                    throw GpuFail("CPPTIFF_GPU_STRICT is set, and the zstd strips would be compressed on the host: "+hostWhy);
                if(noCpu && !envOn("CPPTIFF_GPU_WRITE_HOST"))
                    throw Fail("CPPTIFF_GPU_TEST_NO_CPU is set, and the zstd strips would be compressed on the host: "+hostWhy);
                // (an nvCOMP that only lacks zstd compression: GPU reads still decompress with it)
                if(!nvWhy.empty()) noteNoNvcomp(nvWhy, cannotStart ? "GPU writes on that GPU compress zstd strips"
                                                       : a->compressAsync[Zstd] || !nvcompLoaded() ? nullptr : "GPU writes compress zstd strips");
                how = OnHost;
            }
        }
        // A context's first use of nvCOMP's compressor is its start there, which a GPU with no memory for it fails for
        // good (see Ctx::nvZstd): made only with nvStartNeed free. A write that finds less, also once the library's
        // idle buffers are freed, compresses on the host, as one whose parts find no room for the compressor's own
        // memory does (toHost, below), or fails with its sizes when CPPTIFF_GPU_STRICT is set; nvCOMP is left to start
        // in a later call.
        if(how == OnGpu && c.nvComp.load() == NvNotUsed && !testHook("nvstart", 0)){
            const uint64_t startNeed = nvStartNeed(c, false);
            // (within the second after a start was found short in c: short, the driver not asked, see nvShortFor)
            // (but not for a caller that lends while it may still be asked to give its cache back: see giveBackKinds)
            // (a call passed lent memory, keep or not, see giveBackKinds)
            // (and not one whose caller says its allocators cache nothing: as a call with no scratch, GpuTiffScratch's
            // point 10)
            const bool lending = scratch != nullptr && !scratch->nothingCached;
            // (in the short second, see shortSecondRule: a call that lends and was not asked yet goes through; one asked
            // already asks the free memory once, nvCOMP where it holds the start, else the host at once, no room made; a
            // call that lends nothing takes the host, the driver not asked)
            const int rule = nvShortNow(c) ? shortSecondRule(c, lending, 2) : ShortGoThrough;
            bool shortNow = rule == ShortHost;
            uint64_t f = 0;
            if(rule == ShortHost) f = std::max<uint64_t>(1, std::min<uint64_t>(c.nvShortFree.load(std::memory_order_relaxed), startNeed - 1));
            else if(rule == ShortAsk){
                const uint64_t q = askFreeMemory(a, c);
                if(startFits(q, startNeed)) f = q ? q : startNeed;
                else{ shortNow = true; f = q; }
            }
            else f = askFreeMemory(a, c);
            if(!shortNow && f && f < startNeed){
                memChanged = true;
                freedIdle = makeRoom(a, c, laterDev, laterHost);
                f = askFreeMemory(a, c);
            }
            // (strict: as the reservation's ladder does before it fails, the other calls under way in c end first, once)
            if(f && f < startNeed && strict && !waited && othersUnderWay(c)){
                waited = true;
                // (the gate stays up until the reservation below has made the write's buffers, or the write ends)
                if(turn.wait(c, gpuTimeout(30.0 + (double)totalBytes/50e6))){
                    freedIdle = makeRoom(a, c, laterDev, laterHost);
                    f = askFreeMemory(a, c);
                }
            }
            if(f && f < startNeed){
                // (b) a caller that lends, asked once a context to give its allocator's cache back: the sized error with
                // the give-back words, the short second not started
                const bool want[3] = {false, false, true};
                const std::string kinds = giveBackKinds(c, lending, want);
                if(!kinds.empty()){
                    noMemory = true;
                    throw GpuFail(noMemoryText(&c, "write", startNeed, f, freedIdle, false, false, false, startNeed, false, true, 0)+
                                  giveBackWords(kinds));
                }
                if(strict){
                    noMemory = true;
                    throw GpuFail(noMemoryText(&c, "write", startNeed, f, freedIdle, false, false, false, startNeed) +
                                  "; CPPTIFF_GPU_STRICT is set: without it this write would compress its zstd strips on the host");
                }
                if(noCpu) throw Fail("CPPTIFF_GPU_TEST_NO_CPU is set, and the zstd strips would be compressed on the host: too little GPU memory "
                                     "for nvCOMP's compressor to start");
                hostNeed = startNeed;
                hostFree = f;
                hostForMemory = true;
                how = OnHost;
                // (the caller told: GpuTiffScratch's point 11)
                if(scratch) scratch->startShort = true;
                // (the short second: the writes and reads in c for the next second do the same without asking)
                if(!shortNow) nvShortFor(c, 1.0, startNeed, f);
            }
        }
        // What follows from how and the strips' rows: set here, and once more when a zstd write goes to the host for want
        // of GPU memory (toHost, below), before anything of the write is queued and before its writer starts
        uint64_t nChunks = 0, maxStrip = 0, outSlot = 0, inAlign = 16, encBound = 0;
        NvcompOpts opts{};
        NvcompAlignments al{1, 1, 1};
        bool inPlace = false, gathers = false;
        auto derive = [&](){
            g.perSlice = (y + g.rows - 1)/g.rows;
            nChunks = z*g.perSlice;
            maxStrip = std::min(g.rows, y)*g.rowBytes;
            // nvCOMP's sizes and alignments
            al = {1, 1, 1};
            outSlot = 0;
            inAlign = 16;
            if(how == OnGpu){
                if(a->compAlignments[Zstd](opts, &al)) al = {1, 1, 1};
                inAlign = std::max<uint64_t>(16, al.input);
                size_t maxOut = 0;
                const int r = a->compMaxOutput[Zstd](maxStrip, opts, &maxOut);
                if(r) throw GpuFail("nvCOMP could not size its compressed strips (status "+std::to_string(r)+")");
                outSlot = alignUp(maxOut, std::max<uint64_t>(16, al.output));
            }
            // (room for a strip compressed on the host: the CPU writer's for LZW, zstd's bound)
            encBound = how != OnHost ? 0 : comp == "lzw" ? (maxStrip + 2000*es)*2 + 1 : (uint64_t)ZSTD_compressBound((size_t)maxStrip);
            // (C-order strips nvCOMP can take where they are: every one aligned as it needs)
            inPlace = !flipXY;
            if(how == OnGpu && inPlace && al.input > 1)
                for(uint64_t i = 0; i < g.perSlice && inPlace; i++)
                    inPlace = ((uintptr_t)data + g.offset(i)) % al.input == 0 && g.sliceBytes % al.input == 0;
            gathers = flipXY || (how == OnGpu && !inPlace);
        };
        derive();

        // The parts: runs of strips of at most partMax bytes. nvCOMP compresses a batch's strips side by side, so a part
        // of zstd strips holds about 6 of them for each of the GPU's multiprocessors (256 MB to 2 GB): writing 8 GB of
        // 2 MB strips to memory, parts of 256 MB took a B200 2.7 times as long as copying back and writing on the CPU,
        // parts of 1, 2 and 4 GB 0.79, 0.68 and 0.78 times as long (with 4 GB, the 2 parts overlapped little), and an
        // A100 0.51, 0.54 and 0.60 times. Other parts are 256 MB (LZW was as fast in parts of 1 GB). A part is at most
        // a 24th of the GPU's free memory, as a write takes four to five times a part there (the strips gathered,
        // nvCOMP's output and its temporary memory, about twice the part, and two parts' output packed): under a fifth
        // of it (writePartLimit). CPPTIFF_GPU_WRITE_PART_MB sets the size instead. The free memory is the one the
        // library knows, as for reads (gpureadtiff.cpp): a write whose parts fit the buffers its slots hold asks the
        // driver nothing; one that has no figure, or whose parts do not fit, or are more than need be (couldBeFewer), asks
        // before it allocates anything and plans its parts again from the answer, and one that allocates asks once more as
        // it ends. A write short of GPU memory makes room, cuts its
        // parts and, for zstd on the GPU, goes to the host's compressor (see the reservation below, before its writer
        // starts): one that fails for it has not touched the file. CPPTIFF_GPU_STRICT=1 makes a zstd write fail where it
        // would compress on the host for want of GPU memory.
        const bool limitSet = std::getenv("CPPTIFF_GPU_WRITE_PART_MB") && *std::getenv("CPPTIFF_GPU_WRITE_PART_MB");
        uint64_t partMax = 0;
        std::vector<Part> parts;
        auto plan = [&](uint64_t freeMem){
            partMax = limitSet ? std::max<uint64_t>(1, envNumber("CPPTIFF_GPU_WRITE_PART_MB", 256, (uint64_t)1 << 30)) << 20
                               : writePartLimit(how == OnGpu, c.sms, maxStrip, freeMem);
            partLimit = partMax;
            // (a write short of GPU memory: smaller parts)
            if(partCap) partMax = std::min(partMax, partCap);
            parts.clear();
            Part p;
            for(uint64_t i = 0; i < nChunks; i++){
                const uint64_t b = g.bytes(i);
                if(i > p.begin && p.bytes + b > partMax){
                    p.end = i;
                    parts.push_back(p);
                    p = Part();
                    p.begin = i;
                }
                p.bytes += b;
            }
            p.end = nChunks;
            parts.push_back(p);
            nParts = parts.size();
        };
        bool askedNow = false;
        uint64_t freeMem = limitSet ? 0 : freeMemoryKnown(c);
        if(!limitSet && !freeMem){
            freeMem = askFreeMemory(a, c);
            askedNow = true;
        }
        auto noteFree = [&](uint64_t f){
            freeUsed = f;
            freeHow = limitSet ? "not asked" : !f ? "asked, no answer" : askedNow ? "asked" : "as last asked";
            // (a figure asked in this call: what its reservation counts against, see reserveDevice)
            if(askedNow){ fc.known = f != 0; fc.bytes = f; }
        };
        noteFree(freeMem);
        plan(freeMem);
        // (a write whose parts do not fit its slots' buffers, which has not asked yet: asks now, before its first
        // allocation, and plans its parts again when the limit differs; returns whether it did)
        auto askAgain = [&](){
            if(limitSet || askedNow) return false;
            askedNow = true;
            freeMem = askFreeMemory(a, c);
            noteFree(freeMem);
            if(writePartLimit(how == OnGpu, c.sms, maxStrip, freeMem) == partMax) return false;
            plan(freeMem);
            return true;
        };
        // (and one that the figure kept cuts into more parts than it need have asks now: see couldBeFewer)
        if(couldBeFewer(parts.size(), totalBytes, partMax, writePartLimit(how == OnGpu, c.sms, maxStrip, c.memTotal.load()))) askAgain();

        // (a write lent memory takes the free slots that suit its route, which goes with its block: one that got no block
        // those that hold GPU buffers, then those with the most pinned staging; one with a block the others; and as its
        // second slot the one its first was last paired with: see takeWriteSlot)
        const bool noBlock = scratch && !scratch->keep && !lent.has();
        const int pick = !scratch || scratch->keep ? 0 : noBlock ? 1 : -1;
        // (what it would stage of its parts as they are, in each slot's pinned memory: said by a write with no block, which
        // the host compresses unless it finds room for GPU buffers of its own, and by one the GPU does not compress; a
        // write that holds a block and compresses on the GPU stages only its packed strips, and says nothing: see
        // takeWriteSlot's stage0)
        uint64_t stage[2] = {0, 0};
        if(pick > 0 || (pick < 0 && how != OnGpu))
            for(size_t pi = 0; pi < parts.size(); pi++) stage[pi % 2] = std::max(stage[pi % 2], parts[pi].bytes);
        // (and whether the GPU compresses it where the device has room for buffers of its own: it then takes the pair
        // in which a write like it last made them first, see takeWriteSlot's seats)
        const bool seats = noBlock && how == OnGpu;
        // (a zstd write that holds a block may be sent to the host by an offer, in the pair of slots that comes with it: its
        // strips' rows are the host's then, and its parts no bigger than the pair's staging and compression buffers hold,
        // so that it allocates nothing. One whose tables or gathered strips have no room there, which nothing but slots of
        // very different writes brings about, stays on the GPU, planned as it was)
        if(how == OnGpu && pick < 0 && place.enter(c, !strict && !noCpu, slots)){
            const uint64_t gpuRows = g.rows;
            how = OnHost;
            g.rows = rowsCpu;
            derive();
            partCap = std::min<uint64_t>(slots[0]->hostBytes, slots[0]->encBytes/encBound*maxStrip);
            if(slots[1]->hostBytes) partCap = std::min({partCap, (uint64_t)slots[1]->hostBytes, slots[1]->encBytes/encBound*maxStrip});
            if(partCap >= maxStrip){
                plan(freeMem);
                uint64_t most = 0;
                size_t tables[2] = {0, 0};
                byOffer = true;
                for(size_t pi = 0; pi < parts.size(); pi++){
                    const Part &p = parts[pi];
                    const WriteSlot &sl = *slots[pi % 2];
                    const Tables t(p.end - p.begin, flipXY);
                    most = std::max(most, p.bytes);
                    tables[pi % 2] = std::max<size_t>(tables[pi % 2], 8*t.words + 8);
                    byOffer = byOffer && p.bytes <= sl.hostBytes && (p.end - p.begin)*encBound <= sl.encBytes &&
                              8*t.hostWords + 8 <= sl.tabBytes && t.resultBytes() + 8 <= sl.resBytes;
                }
                const size_t n[3] = {gathers ? (size_t)(most + 16) : 0, tables[0], tables[1]};
                byOffer = byOffer && lentBytes(n, 3) + 8192 <= lent.room();
            }
            if(!byOffer){
                for(WriteSlot* &sl : slots){ giveWriteSlot(c, *sl); sl = nullptr; }
                place.onGpu();
                how = OnGpu;
                g.rows = gpuRows;
                partCap = 0;
                derive();
                plan(freeMem);
            }
        }
        if(!byOffer){
            slots[0] = &takeWriteSlot(c, pick, nullptr, stage[0], stage[1], seats);
            slots[1] = &takeWriteSlot(c, pick, slots[0], stage[0], stage[1], seats);
        }
        for(int k = 0; k < 2; k++) ownSlots.take(k, *slots[k]);
        // (whether a write with no block may make its GPU buffers in its slots, for the writes that overlap it
        // (WriteSlot::lentOwn): where the slots hold none, or only buffers left so, and not in a context marked "cannot
        // tell", where what a slot holds is kept for good)
        const bool seatOk = noBlock && !c.cannotTell.load() && (slots[0]->lentOwn || !deviceBytes(*slots[0])) &&
                            (slots[1]->lentOwn || !deviceBytes(*slots[1]));
        bool seated = false;
        // (a slot not set up yet allocates: the free memory asked before it does)
        bool cold = false;
        for(const WriteSlot* sl : slots) cold = cold || !sl->stream || !sl->done || !sl->sharedDone;
        if(cold) askAgain();
        // (the setup short of GPU memory as a part is: see setupWithRoom)
        setupWithRoom(a, c, [&](){
            // (each made into a local and kept only once made: a call that failed may leave its output set, and the setup
            // is tried again)
            if(!callerDone){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); callerDone = e; }
            ck(a, a->cuEventRecord(callerDone, s), "cuEventRecord");
            for(WriteSlot* sl : slots){
                if(!sl->stream){ CUstream st = nullptr; ckSetup(a, a->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate"); sl->stream = st; }
                if(!sl->done){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); sl->done = e; }
                if(!sl->sharedDone){ CUevent e = nullptr; ckSetup(a, a->cuEventCreate(&e, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"); sl->sharedDone = e; }
            }
        }, [&](std::vector<uint64_t> &dev){
            // (not in a context marked "cannot tell": nothing let go there is ever freed)
            if(c.cannotTell.load()) return;
            dropDevice(*slots[0], dev);
            dropDevice(*slots[1], dev);
        }, turn, timeout, "write", false,
           laterDev, laterHost, freedIdle, noMemory, memChanged, scratch != nullptr && !scratch->nothingCached);
        // The buffers the parts share, in the first slot: the strips gathered, nvCOMP's output and its temporary memory,
        // each sized once for the biggest part. Kept a pair for each slot, they held 17.6 GB of a B200's memory after
        // a write of zstd strips (nvCOMP's temporary memory is about twice a part); shared, a part's GPU work waits for
        // the part before to be done with them (to be packed), which costs nothing when the GPU is what the write waits
        // for, and the rest of its work (the copies back, the writing) overlaps as before.
        WriteSlot &sh = *slots[0];
        // (each strip's place in the shared input: packed, as they are copied back, or aligned for nvCOMP)
        auto inBytesOf = [&](const Part &p){
            uint64_t b = 0;
            for(uint64_t i = p.begin; i < p.end; i++) b += how == OnGpu ? alignUp(g.bytes(i), inAlign) : g.bytes(i);
            return b;
        };
        // (the shared buffers' sizes for the parts, nvCOMP's temporary memory asked here, before anything is allocated)
        size_t tempNeed = 0;
        uint64_t maxIn = 0, maxN = 0, maxBytes = 0;
        // (what the first sizing found after the compressor's guard: its reserve gone (the free memory then), see below)
        uint64_t startGap = 0;
        // (a compressor that cannot start in c, found where the write would size or start it, whether or not the write
        // holds a start reserve: the host route, as the route check takes for it, before anything of the
        // write is queued; with CPPTIFF_GPU_STRICT the write fails)
        auto lostToHost = [&](){
            const std::string why = nvCannotStartWhy("zstd compressor");
            if(strict) throw GpuFail("CPPTIFF_GPU_STRICT is set, and the zstd strips would be compressed on the host: nvCOMP is not available ("+why+")");
            if(noCpu) throw Fail("CPPTIFF_GPU_TEST_NO_CPU is set, and the zstd strips would be compressed on the host: nvCOMP is not available ("+why+")");
            noteNoNvcomp(why, "GPU writes on that GPU compress zstd strips");
            // (not for want of memory: no longer counted, and it leaves no offer)
            place.leave();
            how = OnHost;
            g.rows = rowsCpu;
            derive();
            plan(freeUsed);
        };
        std::function<void()> sizeShared;
        sizeShared = [&](){
            maxIn = maxN = maxBytes = 0;
            for(const Part &p : parts){
                if(gathers) maxIn = std::max(maxIn, inBytesOf(p));
                maxN = std::max(maxN, p.end - p.begin);
                maxBytes = std::max(maxBytes, p.bytes);
            }
            tempNeed = 0;
            if(how == OnGpu){
                auto ask = [&](){
                    if(a->compTempSize6[Zstd]) queuedBeside(sh.stream);
                    return a->compTempSize6[Zstd] ? a->compTempSize6[Zstd](maxN, maxStrip, opts, &tempNeed, maxBytes, sh.stream)
                                                  : a->compTempSize5[Zstd](maxN, maxStrip, opts, &tempNeed, maxBytes);
                };
                // (the compressor's first call in a context is its start there (nvCOMP 6's sizing, given the stream; nvCOMP
                // 5's asks nothing of the GPU, and its start is the first compression): a CUDA error of it is tried once
                // more, and then kept as a start that failed, see nvStartRetry. A CUDA error right after another start
                // failed is tried once more too)
                const bool sizes = a->compTempSize6[Zstd] != nullptr;
                // (one compressor start at a time in c, see NvStartGuard: nvCOMP 6's, whose sizing is its start; nvCOMP 5
                // starts at its first compression, which the guard does not cover, within the 16 MiB reserve's margin)
                // (for tests, CPPTIFF_GPU_TEST_FAIL=startlost:0: the compressor found failed to start, as the call that waited
                // at the guard while another's start failed finds it)
                if(testHook("startlost", 0) && c.nvComp.load() == NvNotUsed) c.nvComp.store(NvCannotStart);
                NvStartGuard startGuard;
                startGuard.take(c, false, false, true);
                // (after the guard, before nvCOMP is called: a start that failed meanwhile (startLost), or, where this
                // sizing is the start (nvCOMP 6's), its reserve gone meanwhile (startGap: the free memory, 1 MiB with the test
                // hook startgap:0): nvCOMP is not called, and the first sizing takes the host route, see below)
                if(c.nvComp.load() == NvCannotStart){
                    startGuard.release();
                    lostToHost();
                    sizeShared();
                    return;
                }
                // (the look and the start under the context's room lock, so that no other call of the library's takes the
                // start's room in between, the kernels' memory there first: see Ctx::roomM)
                RoomLock room;
                if(sizes && c.nvComp.load() == NvNotUsed && !testHook("nvstart", 0)){
                    room.take(c);
                    kernelsHere(a, c, sh.stream);
                    // (nvCOMP's start waits for the context's GPU work, the look's too, and with no limit)
                    besideEnds(a);
                    const uint64_t f = testHook("startgap", 0) ? ((uint64_t)1 << 20) : askFreeMemory(a, c);
                    // (a failed query (0) is not taken as short: unknown, as the route check takes it)
                    if(f && f < nvStartNeed(c, false)){ startGap = f; return; }
                    slowStartForTests();
                }
                // (nvCOMP 5's first sizing takes no memory there, but waits for that work as well)
                else if(c.nvComp.load() == NvNotUsed) besideEnds(a);
                // (nvCOMP 5's start is its first compression: see compress, under the guard too)
                int r = ask();
                try{
                    if((sizes || r) && nvStartRetry(c.nvComp, r, false, "zstd compressor")){
                        r = ask();
                        if(sizes || r) nvStartRetry(c.nvComp, r, true, "zstd compressor");
                    }
                }
                // (a start that failed all the same: the write goes on as the writes after it do, its strips compressed on
                // the host, nothing of it queued; strict: it fails)
                catch(const NvStartFailed&){
                    if(!room.holds()) room.take(c);
                    kernelsHere(a, c, sh.stream);
                    room.release();
                    startGuard.release();
                    if(strict) throw;
                    lostToHost();
                    sizeShared();
                    return;
                }
                // (a CUDA error of a compressor that has started: no memory for its kernels to run in, looked for as where a
                // part is queued (withKernels), and the sizing asked once more)
                if(r == 1000){
                    if(!kernelsBack(a, c, sh.stream)) throw GpuFail(kernelsTakenText("nvCOMP could not size its temporary memory (status 1000)"));
                    r = ask();
                }
                if(r) throw GpuFail("nvCOMP could not size its temporary memory (status "+std::to_string(r)+")");
            }
        };
        // (the write's own buffers let go, into laterDev, for freeOrKeep or makeRoom to free)
        auto dropMine = [&](){
            for(int i = 0; i < 7; i++) if(mine.p[i]){
                laterDev.push_back((uint64_t)mine.p[i]);
                ownMade += mine.b[i];
                mine.p[i] = 0;
                mine.b[i] = 0;
            }
        };
        // (the buffers a write with no block made in its slots for its five, made its own (mine), for parts cut below
        // writeSeatParts: one it already has of that place goes into laterDev; a slot that holds no GPU buffer then is no
        // longer marked as holding a no-block write's (its packed strips, made only once the writer runs, stay)
        auto unseat = [&](){
            WriteSlot &s0 = *slots[0], &s1 = *slots[1];
            CUdeviceptr* p[5] = {&s0.in, &s0.out, &s0.temp, &s0.work, &s1.work};
            size_t* b[5] = {&s0.inBytes, &s0.outBytes, &s0.tempBytes, &s0.workBytes, &s1.workBytes};
            roomFor(laterDev, 5);
            for(int i = 0; i < 5; i++){
                if(!*p[i]) continue;
                if(mine.p[i]){
                    laterDev.push_back((uint64_t)mine.p[i]);
                    ownMade += mine.b[i];
                }
                mine.p[i] = *p[i];
                mine.b[i] = *b[i];
                *p[i] = 0;
                *b[i] = 0;
            }
            for(WriteSlot* sl : slots) if(!deviceBytes(*sl)) sl->lentOwn = false;
        };
        // A zstd write whose smallest part has no room for nvCOMP's compressor goes to the host's, as one for want of
        // nvCOMP does: nothing of it is queued and its writer has not started
        // (full: it is short of memory for its buffers, not for nvCOMP's start alone; one lent memory, or asked to do with none,
        // leaves an offer then, see ZstdPlace)
        auto toHost = [&](uint64_t need, uint64_t freeB, bool full){
            if(noCpu) throw Fail("CPPTIFF_GPU_TEST_NO_CPU is set, and the zstd strips would be compressed on the host: too little GPU memory "
                                 "for nvCOMP's compressor");
            // (said once the host route's own buffers are made: see below)
            hostNeed = need;
            hostFree = freeB;
            hostForMemory = true;
            how = OnHost;
            if(full && scratch && !scratch->keep) place.refused(c);
            else place.leave();
            g.rows = rowsCpu;
            derive();
            // (the GPU route's buffers are of no use to it: let go when they can be freed now)
            if(freesNow(c)){ dropDevice(*slots[0], laterDev); dropDevice(*slots[1], laterDev); dropMine(); }
            freedIdle = makeRoom(a, c, laterDev, laterHost);
            fc.known = false;
            partCap = 0;
            const uint64_t f = askFreeMemory(a, c);
            askedNow = true;
            noteFree(f);
            plan(f);
            sizeShared();
        };
        sizeShared();
        // (the first sizing found the compressor's reserve gone after the guard: the same as the route check above does
        // for that, the host route, or with CPPTIFF_GPU_STRICT the failure; nothing queued yet)
        if(startGap){
            const uint64_t startNeed = nvStartNeed(c, false), f = startGap;
            if(strict){
                noMemory = true;
                throw GpuFail(noMemoryText(&c, "write", startNeed, f, freedIdle, false, false, false, startNeed) +
                              "; CPPTIFF_GPU_STRICT is set: without it this write would compress its zstd strips on the host");
            }
            nvShortFor(c, 1.0, startNeed, f);
            if(scratch) scratch->startShort = true;
            toHost(startNeed, f, false);
        }
        // (whether the parts fit the buffers the slots hold, the shared ones and each part's own: the conditions of the
        // allocations below and of queueA's; queueB's, which the compressed sizes decide, are not foreseen. If they do
        // not fit, the write asks the free memory now, and plans its parts again from it)
        auto workOf = [&](size_t k){
            uint64_t n = 0;
            for(size_t pi = k; pi < parts.size(); pi += 2) n = std::max<uint64_t>(n, 8*Tables(parts[pi].end - parts[pi].begin, flipXY).words + 8);
            return (size_t)n;
        };
        // (the five GPU buffers made before the writer starts: the strips gathered, nvCOMP's output and its temporary memory,
        // which the parts share, and each slot's tables, for the biggest part each takes)
        auto fiveNeed = [&](size_t* n){
            n[0] = gathers ? (size_t)(maxIn + 16) : 0;
            n[1] = how == OnGpu ? (size_t)(maxN*outSlot + 16) : 0;
            n[2] = how == OnGpu ? tempNeed + 16 : 0;
            n[3] = workOf(0);
            n[4] = workOf(1);
        };
        if(!cold && !scratch){
            bool fits = (!gathers || maxIn + 16 <= sh.inBytes) &&
                        (how != OnGpu || (maxN*outSlot + 16 <= sh.outBytes && tempNeed + 16 <= sh.tempBytes));
            for(size_t pi = 0; pi < parts.size() && fits; pi++){
                const Part &p = parts[pi];
                const WriteSlot &sl = *slots[pi % 2];
                const Tables t(p.end - p.begin, flipXY);
                fits = 8*t.hostWords + 8 <= sl.tabBytes && t.resultBytes() + 8 <= sl.resBytes && 8*t.words + 8 <= sl.workBytes &&
                       (how == OnGpu || p.bytes <= sl.hostBytes);
            }
            if(!fits){
                cold = true;
                if(askAgain()) sizeShared();
            }
        }
        else if(!cold){
            // (with a scratch, a write whose lent block holds the five and whose slots' pinned buffers hold its tables and
            // strips fits too: it asks nothing and allocates nothing (its packed strips go to the block's end when they fit)
            bool devFits = (!gathers || maxIn + 16 <= sh.inBytes) &&
                           (how != OnGpu || (maxN*outSlot + 16 <= sh.outBytes && tempNeed + 16 <= sh.tempBytes)), hostFits = true;
            for(size_t pi = 0; pi < parts.size(); pi++){
                const Part &p = parts[pi];
                const WriteSlot &sl = *slots[pi % 2];
                const Tables t(p.end - p.begin, flipXY);
                hostFits = hostFits && 8*t.hostWords + 8 <= sl.tabBytes && t.resultBytes() + 8 <= sl.resBytes && (how == OnGpu || p.bytes <= sl.hostBytes);
                devFits = devFits && 8*t.words + 8 <= sl.workBytes;
            }
            size_t n[5];
            fiveNeed(n);
            const bool blockFits = lent.has() && lentBytes(n, 5) + 8192 <= lent.room();
            if(!hostFits || (!devFits && !blockFits)){
                cold = true;
                if(askAgain()) sizeShared();
            }
        }
        // The write's GPU buffers but the packed output, all of them before the writer starts and before any part's work is
        // queued: the shared three (rounded up to 2 MiB) and both slots' tables (for the biggest part each takes). A GPU
        // that lacks the memory: the library's idle buffers freed when no other call is under way; then smaller parts
        // (half, or what the free memory holds, down to minPart or one strip); then, for zstd on the GPU, whose
        // compressor needs its own memory however small the part, the host's compressor instead (toHost; not with
        // CPPTIFF_GPU_STRICT); then once the end of the other calls under way; then the write fails, with the file
        // untouched. The file's values are the same whatever the parts and the route.
        for(;;){
            const uint64_t two = (uint64_t)2 << 20;
            // (a zstd write lent memory that got no block cuts its parts to half their limit at most, where others cut to
            // a quarter, and compresses on the host at once what does not fit the device then: see writeMinPart)
            const uint64_t minPart = writeMinPart(partLimit, noBlock && how == OnGpu && !strict);
            size_t need5[5];
            fiveNeed(need5);
            const size_t nIn = need5[0], nOut = need5[1], nTemp = need5[2], w0 = need5[3], w1 = need5[4];
            const Want w[5] = {{&sh.in, &sh.inBytes, nIn, (size_t)alignUp(nIn, two)}, {&sh.out, &sh.outBytes, nOut, (size_t)alignUp(nOut, two)},
                               {&sh.temp, &sh.tempBytes, nTemp, (size_t)alignUp(nTemp, two)},
                               {&slots[0]->work, &slots[0]->workBytes, w0, grownBytes(w0, false)},
                               {&slots[1]->work, &slots[1]->workBytes, w1, w1 ? grownBytes(w1, false) : 0}};
            // (the five laid out as in a block, and as the write first planned zstd on the GPU: the GPU route's need, see report)
            const uint64_t n5 = lentBytes(need5, 5);
            if(!plannedGpu && how == OnGpu){
                plannedGpu = true;
                planFive = n5;
                planPacked = al4k(maxBytes + 16);
            }
            try{
                // (a context's first use of nvCOMP's compressor: with nvStartNeed free beyond the part's buffers, else the
                // part is short of GPU memory, and nvCOMP's start is not tried: see Ctx::nvZstd)
                const uint64_t extra = how == OnGpu ? nvStartExtra(c, false, false, true) : 0;
                // (where the five are: with a scratch, the block's start when they fit it; else, with no scratch or keep, or
                // where the slots' own hold them, the slots' own (grown and kept); with a scratch and no block, its parts
                // no smaller than a plan for a device short of memory has, the slots' own, grown and kept for the calls
                // that overlap the write; else buffers of the write's own. Where no
                // buffer is made, the start reserve is still checked: a reservation of no buffers, see reserveDevice)
                if(scratch) lent.want(1, n5);
                const CUdeviceptr at = scratch ? lent.take(1, n5) : 0;
                // (what a write lent memory leaves free beside the GPU compressor's buffers it makes itself, in its slots or
                // its own: see lentWriteSpare; none for a write that keeps the slots' buffers, nor for the host's tables, nor
                // with CPPTIFF_GPU_STRICT, where a write that found its buffers' room but not the spare's would fail where
                // the same write with no scratch runs)
                const uint64_t spare = scratch && !scratch->keep && !c.cannotTell.load() && how == OnGpu && !strict ? lentWriteSpare : 0;
                // (whether what it makes goes in its slots, see below: not once it has a buffer of its own for the strips it
                // gathers, as a write of MATLAB's layout cut below writeSeatParts and then sent to the host has: it would
                // make a second one, its own unused until its end)
                const bool seat = seatOk && writeSeatParts(partCap, partLimit) && !(nIn && mine.p[0]);
                const bool held = nIn <= sh.inBytes && nOut <= sh.outBytes && nTemp <= sh.tempBytes && w0 <= slots[0]->workBytes &&
                                  w1 <= slots[1]->workBytes;
                if(at){
                    placeLent(B, at, need5, 5);
                    if(extra) reserveDevice(a, c, sh.stream, nullptr, 0, tight, exact, fc, laterDev, laterHost, freedIdle, extra);
                }
                // (a context marked "cannot tell" as keep: nothing is freed there, so buffers of the write's own would be
                // kept for good, see the read's partBuffers)
                // (a write lent memory that got no block as keep too, but only for the calls that overlap it and only with
                // parts no smaller than a plan for a device short of memory has (writeSeatParts): what it makes in its slots
                // serves the next write like it, where buffers of its own could be neither freed while other calls are
                // under way nor used by them, and goes once a call ends alone, see WriteSlot::lentOwn; marked before the
                // reservation, which can make some of the buffers and then find no room for the rest. With its parts cut
                // smaller it makes buffers of its own, as before: kept in the slots, they made the next write wait for
                // the GPU once for each small part)
                else if(!scratch || scratch->keep || c.cannotTell.load() || held || seat){
                    if(seat && !held) slots[0]->lentOwn = slots[1]->lentOwn = true;
                    memChanged |= reserveDevice(a, c, sh.stream, w, 5, tight, exact, fc, laterDev, laterHost, freedIdle, extra, seat ? spare : 0);
                    seated = seat;
                    const CUdeviceptr q[5] = {sh.in, sh.out, sh.temp, slots[0]->work, slots[1]->work};
                    const size_t b[5] = {sh.inBytes, sh.outBytes, sh.tempBytes, slots[0]->workBytes, slots[1]->workBytes};
                    for(int i = 0; i < 5; i++){ B.p[i] = q[i]; B.b[i] = b[i]; }
                    B.from = 0;
                }
                else{
                    const Want wm[5] = {{&mine.p[0], &mine.b[0], nIn, (size_t)alignUp(nIn, two)}, {&mine.p[1], &mine.b[1], nOut, (size_t)alignUp(nOut, two)},
                                        {&mine.p[2], &mine.b[2], nTemp, (size_t)alignUp(nTemp, two)},
                                        {&mine.p[3], &mine.b[3], w0, grownBytes(w0, false)},
                                        {&mine.p[4], &mine.b[4], w1, w1 ? grownBytes(w1, false) : 0}};
                    memChanged |= reserveDevice(a, c, sh.stream, wm, 5, tight, exact, fc, laterDev, laterHost, freedIdle, extra, spare);
                    for(int i = 0; i < 5; i++){ B.p[i] = mine.p[i]; B.b[i] = mine.b[i]; }
                    B.from = 2;
                }
                turn.madeRoom();
                break;
            }
            catch(const NoGpuMemory &e){
                // (the gate, raised by a turn, stays up until a reservation has made the buffers: cpp-zarr's 52f6ff5)
                lent.give(1);
                turnDelay(turn);
                const bool first = !tight;
                tight = exact = memChanged = true;
                uint64_t need = e.need, freeB = e.freeB;
                auto room = [&](){
                    freedIdle = makeRoom(a, c, laterDev, laterHost);
                    fc.known = false;
                    freeB = askFreeMemory(a, c);
                };
                if(first){
                    if(freesNow(c)){ dropDevice(*slots[0], laterDev); dropDevice(*slots[1], laterDev); dropMine(); }
                    room();
                    if(!freeB || need <= freeB) continue;
                }
                else{
                    // (later shortfalls: the GPU buffers the write holds and does not reserve, both slots' packed output
                    // and the second slot's in, out and temp of an earlier write, let go when frees can be made now, and
                    // room made again)
                    bool dropped = false;
                    if(freesNow(c)){
                        // (room for them in laterDev first, and each size cleared with its buffer, so that a std::bad_alloc
                        // leaves no slot with a size and no buffer)
                        roomFor(laterDev, 5);
                        for(int k = 0; k < 2; k++){
                            WriteSlot &sl = *slots[k];
                            const std::pair<CUdeviceptr*, size_t*> b[] = {{&sl.packed, &sl.packedBytes}, {&sl.in, &sl.inBytes},
                                                                           {&sl.out, &sl.outBytes}, {&sl.temp, &sl.tempBytes}};
                            for(const auto &x : b){
                                if(k == 0 && x.first != &sl.packed) continue;   // (the first slot's are the shared buffers reserved)
                                if(*x.first){ laterDev.push_back((uint64_t)*x.first); dropped = true; }
                                *x.first = 0;
                                *x.second = 0;
                            }
                        }
                        // (and the write's own, which a try that found no room may have made in part)
                        for(int i = 0; i < 7; i++) dropped = dropped || mine.p[i];
                        dropMine();
                    }
                    // (past the retry of the write's first shortfall, which stays as it was, the plan in hand tried
                    // again as it is once, not each time: the driver can refuse a buffer although
                    // it reports the memory free, as where the buffers add up to what is free and its own pages do not.
                    // A write lent memory that got no block then let its own half-made buffers go, found the memory
                    // free and tried the same plan again without end, with no wait a time limit could end, and, holding
                    // its turn, kept the context's other calls at the gate until theirs; any write tried it again each
                    // time another call had come and gone between its reservation and here. Once tried again, the
                    // plan is cut, below)
                    if(!freedIdle || dropped){
                        room();
                        if(freedIdle && (!freeB || need <= freeB) && !triedAgain){ triedAgain = true; continue; }
                    }
                }
                if(!freeB) freeB = askFreeMemory(a, c);
                // (only nvCOMP's start short of room, the part's buffers fitting: smaller parts do not help)
                const bool startOnly = e.extra && need - std::min(need, e.extra) <= freeB;
                // (smaller parts: what the free memory holds, at most half)
                uint64_t cap = maxBytes/2;
                // (lent memory counts as room: the five go in it whole when they fit, else in buffers of the write's own)
                uint64_t roomB = freeB, wantB = need;
                if(scratch && lent.room() > roomB){ roomB = lent.room(); wantB = n5; }
                if(wantB > 0 && roomB > 0 && roomB < wantB) cap = std::min<uint64_t>(cap, (uint64_t)((double)maxBytes*(double)roomB/(double)wantB*0.9));
                cap = std::max<uint64_t>(cap, minPart);
                if(!startOnly && maxN > 1 && maxBytes > minPart && cap < maxBytes){
                    // (a write with no block whose parts as planned had their buffers made in its slots, and are now cut
                    // below writeSeatParts, makes buffers of its own from here: what its reservations made in the slots
                    // before the cut, which could not be freed with other calls under way, becomes its own first, where
                    // the cut parts' reservations use it, rather than stay in the slots beside a second set of its own,
                    // which could send it to the host sooner. None of its work is queued yet)
                    if(seatOk && !c.cannotTell.load() && !writeSeatParts(cap, partLimit)) unseat();
                    partCap = cap;
                    triedAgain = false;
                    plan(freeUsed);
                    sizeShared();
                    continue;
                }
                // (zstd on the GPU whose smallest part still has no room: what is lacking is nvCOMP's compressor's own
                // memory, which smaller parts do not shrink. The strips are compressed on the host instead, at once,
                // unless CPPTIFF_GPU_STRICT says that such a write fails)
                if(how == OnGpu && !strict){
                    // (nvCOMP 5, whose start is its first compression: the start alone short here)
                    if(startOnly && scratch) scratch->startShort = true;
                    toHost(need, freeB, !startOnly);
                    triedAgain = false;
                    continue;
                }
                if(!waited && (!freedIdle || othersUnderWay(c))){
                    waited = true;
                    // (not while a slot of its context is set aside: nothing would free them then)
                    if(!setAsideIn(c)){
                        dropDevice(*slots[0], laterDev);
                        dropDevice(*slots[1], laterDev);
                        dropMine();
                    }
                    freedIdle = makeRoom(a, c, laterDev, laterHost);
                    fc.known = false;
                    if(turn.wait(c, timeout)){
                        // (its turn: room is about to be made, so the parts are planned at their planned size again)
                        partCap = 0;
                        triedAgain = false;
                        plan(freeUsed);
                        sizeShared();
                        continue;
                    }
                }
                noMemory = true;
                throw GpuFail(noMemoryText(&c, "write", need, freeB, freedIdle, !startOnly, false, false, e.extra, false,
                                           scratch && !scratch->keep, lent.room()) +
                              (how == OnGpu ? "; CPPTIFF_GPU_STRICT is set: without it this write would compress its zstd strips on the host" : ""));
            }
        }
        memChanged = memChanged || cold;
        // (a zstd write that went to the host's compressor for want of GPU memory, and whose host route has its buffers:
        // said once in a process)
        if(hostForMemory) noteHostForMemory(hostNeed, hostFree);

        // The writer, on a thread of its own, writing the strips as they become ready (its arguments checked above, so that
        // it does not refuse them: see preparedwrite.h)
        chunks.reset(new PreparedChunk[nChunks]);
        writer = std::async(std::launch::async, [&]{
            return writePreparedTiff(fileName, mode, x, y, z, bits, samples, sampleFormat, comp, g.rows, chunks.get(),
                                     writerChunk, failed, writerWhy);
        });
        // Waits until every strip before end is written
        auto waitWritten = [&](uint64_t end){
            const auto t0 = std::chrono::steady_clock::now();
            while(writerChunk.load(std::memory_order_acquire) < (int64_t)end){
                if(failed.load()) throw WriterFailed();
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            tWriter += secondsSince(t0);
        };
        auto waitGpu = [&](WriteSlot &sl){
            const auto t0 = std::chrono::steady_clock::now();
            try{ waitFor(a, sl.done, timeout, "write", callerDone); }
            catch(const std::exception &e){
                lostW[&sl == slots[0] ? 0 : 1] = true;
                lostWhy = e.what();
                throw;
            }
            tGpu += secondsSince(t0);
        };

        // A part's GPU work: its strips put in row order (MATLAB's layout), compressed and packed together by the GPU
        // (in two steps: the packed size is needed to copy them back), or copied back as they are
        auto queueA = [&](size_t pi){
            const Part &p = parts[pi];
            WriteSlot &sl = *slots[pi % 2];
            const uint64_t n = p.end - p.begin;
            const Tables t(n, flipXY);
            memChanged |= growPinnedLater(a, sl.tab, sl.tabBytes, 8*t.hostWords + 8, laterHost, 0, c.cannotTell.load());
            memChanged |= growPinnedLater(a, sl.res, sl.resBytes, t.resultBytes() + 8, laterHost, 0, c.cannotTell.load());
            // (made before the writer started, with the write's other GPU buffers, for the biggest part of the slot: this
            // one never grows)
            const CUdeviceptr w = B.p[3 + pi % 2];
            if(8*t.words + 8 > B.b[3 + pi % 2]) throw GpuFail("a part's tables do not fit the GPU buffer made for them (a bug)");
            uint64_t* tab = reinterpret_cast<uint64_t*>(sl.tab);
            // each strip's place in the shared input (see inBytesOf)
            uint64_t inBytes = 0;
            for(uint64_t k = 0; k < n; k++){
                const uint64_t i = p.begin + k, b = g.bytes(i);
                tab[t.inOff + k] = inBytes;
                inBytes += how == OnGpu ? alignUp(b, inAlign) : b;
            }
            for(uint64_t k = 0; k < n; k++){
                const uint64_t i = p.begin + k;
                if(flipXY){
                    tab[t.gather + 4*k] = i / g.perSlice;
                    tab[t.gather + 4*k + 1] = (i % g.perSlice)*g.rows;
                    tab[t.gather + 4*k + 2] = g.rowsOf(i);
                    tab[t.gather + 4*k + 3] = tab[t.inOff + k]/es;
                }
                tab[t.src + k] = (uint64_t)(uintptr_t)data + g.offset(i);
                tab[t.inPtr + k] = gathers ? (uint64_t)B.p[0] + tab[t.inOff + k] : tab[t.src + k];
                tab[t.inLen + k] = g.bytes(i);
                tab[t.outPtr + k] = (uint64_t)B.p[1] + k*outSlot;
            }
            // (behind the caller's work before the write, from the slot's first part on: as the read's behindCaller)
            if(!queuedW[pi % 2]) ck(a, a->cuStreamWaitEvent(sl.stream, callerDone, 0), "cuStreamWaitEvent");
            queuedW[pi % 2] = true;
            ck(a, a->cuMemcpyHtoDAsync(w, sl.tab, 8*t.hostWords, sl.stream), "cuMemcpyHtoDAsync");
            // (the shared buffers once the part before is done with them)
            if(pi >= 1) ck(a, a->cuStreamWaitEvent(sl.stream, slots[(pi - 1) % 2]->sharedDone, 0), "cuStreamWaitEvent");
            unsigned nn = (unsigned)n;
            if(flipXY){
                const int ei = es == 1 ? 0 : es == 2 ? 1 : es == 4 ? 2 : 3;
                CUdeviceptr tg = w + 8*t.gather, din = (CUdeviceptr)(uintptr_t)data, dout = B.p[0];
                unsigned ux = (unsigned)x, uy = (unsigned)y, us = (unsigned)samples;
                const uint64_t tiles = ((x + 31)/32)*((g.rows + 31)/32)*samples;
                const unsigned gy = (unsigned)std::min<uint64_t>({tiles, 65535, std::max<uint64_t>(4, (32*(uint64_t)c.sms + n - 1)/n)});
                void* args[] = {&tg, &nn, &din, &dout, &ux, &uy, &us};
                launch(a, c.gatherF[ei], nn, gy, 32, 8, sl.stream, args);
            }
            else if(gathers){
                // (C-order strips not aligned as nvCOMP needs them, copied to aligned places)
                CUdeviceptr ps = w + 8*t.src, pl = w + 8*t.inLen, po = w + 8*t.inOff, dst = B.p[0];
                void* args[] = {&ps, &pl, &po, &nn, &dst};
                launch(a, c.pack, (unsigned)std::min<uint64_t>(n, 65535), 1, 256, 1, sl.stream, args);
            }
            if(how == OnGpu){
                // (all that the GPU writes of the tables: nvCOMP's statuses and sizes, and what is made of the sizes)
                clearNvReports(a, w + 8*t.hostWords, t.resultBytes(), sl.stream);
                auto compress = [&](){
                    if(testHook("nvsilent", pi)) return 0;
                    return a->compressAsync[Zstd]((const void* const*)(uintptr_t)(w + 8*t.inPtr), (const size_t*)(uintptr_t)(w + 8*t.inLen),
                                                  maxStrip, n, (void*)(uintptr_t)B.p[2], tempNeed,
                                                  (void* const*)(uintptr_t)(w + 8*t.outPtr), (size_t*)(uintptr_t)(w + 8*t.outLen), opts,
                                                  (int*)(uintptr_t)(w + 8*t.status), (void*)sl.stream);
                };
                // (as for the compressor's sizing above: its first compression in a context, nvCOMP 5's start, one at a time in c
                // as nvCOMP 6's sizing is: see NvStartGuard)
                NvStartGuard compGuard;
                RoomLock room;
                if(c.nvComp.load() == NvNotUsed){
                    compGuard.take(c, false, false, true);
                    // (nvCOMP 5's start: under the context's room lock too, the kernels' memory there first)
                    if(c.nvComp.load() == NvNotUsed){
                        room.take(c);
                        kernelsHere(a, c, sl.stream);
                        slowStartForTests();
                    }
                }
                int cr = compress();
                if(nvStartRetry(c.nvComp, cr, false, "zstd compressor")){
                    cr = compress();
                    try{ nvStartRetry(c.nvComp, cr, true, "zstd compressor"); }
                    catch(const NvStartFailed&){ kernelsHere(a, c, sl.stream); throw; }
                }
                room.release();
                // (a CUDA error of a compressor that has started: as a kernel of ours that finds no memory to run in)
                if(cr == 1000) throw NoKernelMemory("nvCOMP could not compress (status 1000)");
                if(cr) throw GpuFail("nvCOMP could not compress (status "+std::to_string(cr)+")");
                CUdeviceptr pl = w + 8*t.outLen, po = w + 8*t.off, pt = w + 8*t.total;
                void* args[] = {&pl, &po, &nn, &pt};
                launch(a, c.scan, 1, 1, 1024, 1, sl.stream, args);
                // (the tables the GPU filled are copied back once this work is seen done, not behind it: see queueSizes)
            }
            else{
                // (staged as it is, and its slot marked so: see growWriteStaging)
                memChanged |= growWriteStaging(a, sl, p.bytes, p.bytes, 1, laterHost, c.cannotTell.load());
                if(how == OnHost && sl.encBytes < n*encBound){
                    std::free(sl.enc);
                    sl.encBytes = 0;
                    sl.enc = (uint8_t*)std::malloc(n*encBound);
                    if(!sl.enc) throw Fail("out of host memory for the compressed strips");
                    sl.encBytes = n*encBound;
                }
                const CUdeviceptr from = flipXY ? B.p[0] : (CUdeviceptr)(uintptr_t)data + g.offset(p.begin);
                ck(a, a->cuMemcpyDtoHAsync(sl.host, from, p.bytes, sl.stream), "cuMemcpyDtoHAsync");
                ck(a, a->cuEventRecord(sl.sharedDone, sl.stream), "cuEventRecord");
            }
            ck(a, a->cuEventRecord(sl.done, sl.stream), "cuEventRecord");
            sl.beside.store(false);
            // (its packed strips' staging, while the GPU compresses: see stageAhead)
            if(how == OnGpu) memChanged |= stageAhead(a, sl, lent.beside(1), p.bytes, c.packedShare.load(), laterHost, c.cannotTell.load());
            // (for tests: a failure once part pi's GPU work is queued, CPPTIFF_GPU_TEST_FAIL=writepart:pi)
            testFailure("writepart", pi);
        };
        // The tables the GPU filled for a part (its strips' compressed sizes, what queueB packs by) copied back, queued only
        // once the part's compression is seen done, never behind it: a copy that cannot start yet holds up other streams'
        // copies. The driver puts a context's copies to the host through four queues, the i-th copy issued in queue i mod
        // 4 (copies to the device through four of their own; TITAN V and A100, driver 580), each of them first in, first
        // out whatever the streams, so that a copy that waits for its own stream's kernels holds every copy issued behind
        // it in its queue until those kernels end. Queued behind each compression, the sizes' copies of four writes held
        // all four queues for as long as they compressed, and a write the host compresses, which needs the GPU only for
        // the copy of its part, waited for one of them: see the measurements in the commit. The copy is a few KiB on a
        // stream whose work is done: it ends within microseconds, and is looked for at once before the wait that sleeps
        // between its looks (waitGpu, which also bounds it by the write's time limit as it bounds the compression's).
        auto queueSizes = [&](size_t pi){
            const Part &p = parts[pi];
            WriteSlot &sl = *slots[pi % 2];
            const Tables t(p.end - p.begin, flipXY);
            // (for tests, CPPTIFF_GPU_TEST_FAIL=copyidle:0: the write fails if the copy would be queued behind work not done)
            if(testHook("copyidle", 0) && a->cuStreamQuery(sl.stream) != 0)
                throw GpuFail("a copy to the host would be queued behind GPU work that is not done (a bug)");
            ck(a, a->cuMemcpyDtoHAsync(sl.res, B.p[3 + pi % 2] + 8*t.hostWords, t.resultBytes(), sl.stream), "cuMemcpyDtoHAsync");
            ck(a, a->cuEventRecord(sl.done, sl.stream), "cuEventRecord");
            const auto t0 = std::chrono::steady_clock::now();
            while(a->cuEventQuery(sl.done) == 600 /* CUDA_ERROR_NOT_READY */ && secondsSince(t0) < 100e-6){}
            tGpu += secondsSince(t0);
            waitGpu(sl);
        };
        // The compressed strips packed together and copied back, once their sizes are known; returns the bytes
        auto queueB = [&](size_t pi){
            const Part &p = parts[pi];
            WriteSlot &sl = *slots[pi % 2];
            const uint64_t n = p.end - p.begin;
            const Tables t(n, flipXY);
            const uint64_t* res = reinterpret_cast<const uint64_t*>(sl.res);
            const int32_t* status = reinterpret_cast<const int32_t*>(res + (t.status - t.hostWords));
            for(uint64_t k = 0; k < n; k++){
                const std::string why = nvReportWhy(status[k], res[t.outLen - t.hostWords + k], outSlot);
                if(!why.empty())
                    throw GpuFail("nvCOMP could not compress strip "+std::to_string((p.begin + k) % g.perSlice)+" of slice "+
                               std::to_string((p.begin + k)/g.perSlice)+" ("+why+")");
            }
            const uint64_t total = res[t.total - t.hostWords];
            c.packedShare.store(total*1024/std::max<uint64_t>(1, p.bytes) + 1);
            // (packed on the GPU into one buffer and copied back at once; where no GPU memory is left for that buffer, as
            // when other memory on the GPU was taken since the free memory the parts were sized by was asked, each strip
            // is copied back from nvCOMP's output to the same place instead, the shared buffers in use until the last copy.
            // For tests, CPPTIFF_GPU_TEST_FAIL=packalloc:<part>: as if the GPU had no memory for this part's packed strips,
            // whether or not the buffer kept is big enough)
            bool packedOk = true;
            const bool noPacked = testHook("packalloc", pi);
            // (where they are packed: with a scratch, the block's end when they fit beside the five; else, with no scratch or
            // keep, the slot's own buffer, grown and kept; else the slot's own when it holds them, or, where a write with
            // no block has its five there, grown for the calls that overlap the write; else a buffer of the write's own, by
            // slot; and when no GPU memory is left for that, each strip is copied back as it is)
            CUdeviceptr packedAt = 0;
            if(scratch){
                lent.want(2, al4k(total + 16));
                packedSeen = std::max(packedSeen, total);
            }
            // (a write lent memory makes a buffer for them itself, in its slot or its own, only where the device keeps its
            // spare beside it (lentWriteSpare, none with CPPTIFF_GPU_STRICT, as for the five; the driver asked, where one
            // must be made): else each strip is copied back)
            auto packedRoom = [&](){
                const uint64_t f = askFreeMemory(a, c);
                return !f || grownBytes(total + 16, exact) + (strict ? 0 : lentWriteSpare) <= f;
            };
            if(noPacked) packedOk = false;
            else if(scratch && (packedAt = lent.take(2, al4k(total + 16)))){}
            else if(!scratch || scratch->keep || c.cannotTell.load() || total + 16 <= sl.packedBytes || seated){
                if(total + 16 > sl.packedBytes && seated && !packedRoom()) packedOk = false;
                else if(total + 16 > sl.packedBytes){
                    CUresult r = 0;
                    // (a write lent memory that got no block, whose five are in its slots: its slot's for the calls that
                    // overlap it, as they are)
                    if(seated) sl.lentOwn = true;
                    growDeviceLater(a, sl.packed, sl.packedBytes, total + 16, laterDev, &r, exact, c.cannotTell.load(), &c, sl.stream);
                    memChanged = true;
                    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) packedOk = false;
                    else ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
                }
                packedAt = sl.packed;
            }
            else if(total + 16 > mine.b[5 + (int)(pi % 2)] && !packedRoom()) packedOk = false;
            else{
                CUresult r = 0;
                const int i = 5 + (int)(pi % 2);
                growDeviceLater(a, mine.p[i], mine.b[i], total + 16, laterDev, &r, exact, false, &c, sl.stream);
                memChanged = true;
                if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) packedOk = false;
                else ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
                packedAt = mine.p[i];
            }
            // (the staging of its packed strips, of their size also for a write with no block that the GPU compressed in
            // buffers it made in its slots: its slot is marked as such a write's, for the next write like it, and a write
            // the host compresses keeps to the pairs that have held parts as they are: see WriteSlot::seatStaging)
            memChanged |= growWriteStaging(a, sl, total + 16, p.bytes, seated ? 2 : 0, laterHost, c.cannotTell.load());
            if(packedOk){
                const CUdeviceptr w = B.p[3 + pi % 2];
                CUdeviceptr ps = w + 8*t.outPtr, pl = w + 8*t.outLen, po = w + 8*t.off, dst = packedAt;
                unsigned nn = (unsigned)n;
                void* args[] = {&ps, &pl, &po, &nn, &dst};
                launch(a, c.pack, (unsigned)std::min<uint64_t>(n, 65535), 1, 256, 1, sl.stream, args);
                ck(a, a->cuEventRecord(sl.sharedDone, sl.stream), "cuEventRecord");
                ck(a, a->cuMemcpyDtoHAsync(sl.host, packedAt, total, sl.stream), "cuMemcpyDtoHAsync");
            }
            else{
                for(uint64_t k = 0; k < n; k++)
                    ck(a, a->cuMemcpyDtoHAsync(sl.host + res[t.off - t.hostWords + k], B.p[1] + k*outSlot, res[t.outLen - t.hostWords + k],
                                               sl.stream), "cuMemcpyDtoHAsync");
                ck(a, a->cuEventRecord(sl.sharedDone, sl.stream), "cuEventRecord");
            }
            ck(a, a->cuEventRecord(sl.done, sl.stream), "cuEventRecord");
            sl.beside.store(false);
        };
        // The part's strips handed to the writer (but strips compressed on the host: see hostLoop)
        auto publish = [&](size_t pi){
            const Part &p = parts[pi];
            WriteSlot &sl = *slots[pi % 2];
            const uint64_t n = p.end - p.begin;
            if(how == OnGpu){
                const Tables t(n, flipXY);
                const uint64_t* res = reinterpret_cast<const uint64_t*>(sl.res);
                for(uint64_t k = 0; k < n; k++){
                    PreparedChunk &ch = chunks[p.begin + k];
                    ch.data = sl.host + res[t.off - t.hostWords + k];
                    ch.size.store((int64_t)res[t.outLen - t.hostWords + k], std::memory_order_release);
                }
                return;
            }
            const uint64_t base = g.offset(p.begin);
            for(uint64_t k = 0; k < n; k++){
                PreparedChunk &ch = chunks[p.begin + k];
                ch.data = sl.host + (g.offset(p.begin + k) - base);
                ch.size.store((int64_t)g.bytes(p.begin + k), std::memory_order_release);
            }
        };

        // A part's work queued (queueA, queueB); where its kernels found no memory to run in, let go and taken (see
        // Ctx::roomM), that memory is taken back and the work queued once more, over what was queued of it: the same
        // buffers on the same stream, in order. The writer has begun: a write that still finds none fails
        auto withKernels = [&](const std::function<void(size_t)> &queue, size_t pi){
            try{ queue(pi); return; }
            catch(const NoKernelMemory &e){ if(!kernelsBack(a, c, slots[pi % 2]->stream)) throw NoKernelMemory(kernelsTakenText(e.what())); }
            // (taken once more: the write fails, with the same text)
            try{ queue(pi); }
            catch(const NoKernelMemory &e){ throw NoKernelMemory(kernelsTakenText(e.what())); }
        };
        // Strips compressed on the host (LZW): a team of threads takes them in order as their parts come back, with no
        // wait at the end of each part (a part's last strips left most threads idle: the write ran 5-7% slower than
        // copying back and writing with the CPU writer), and this thread, which copies the parts back, compresses one
        // whenever it would otherwise wait. Strips before readyEnd are in host memory; nextStrip is the next to take.
        auto hostLoop = [&](){
            const bool lzw = comp == "lzw";
            std::atomic<uint64_t> readyEnd{0}, nextStrip{0};
            std::atomic<int> bad{0};
            auto encode = [&](uint64_t k){
                const size_t pi = (size_t)(std::upper_bound(parts.begin(), parts.end(), k,
                                                            [](uint64_t v, const Part &q){ return v < q.begin; }) - parts.begin()) - 1;
                WriteSlot &sl = *slots[pi % 2];
                const uint64_t b = g.bytes(k);
                uint8_t* src = sl.host + (g.offset(k) - g.offset(parts[pi].begin));
                uint8_t* dst = sl.enc + (k - parts[pi].begin)*encBound;
                uint64_t m = 0;
                if(lzw) m = lzwEncode(src, dst, (tmsize_t)b);
                else{
                    const size_t r = ZSTD_compress(dst, (size_t)encBound, src, (size_t)b, hostZstdLevel);
                    m = ZSTD_isError(r) ? 0 : (uint64_t)r;
                }
                if(!m || m > encBound){ bad = 1; failed = true; return; }
                chunks[k].data = dst;
                chunks[k].size.store((int64_t)m, std::memory_order_release);
            };
            // (one ready strip compressed by this thread, if there is one not taken)
            auto helpOne = [&]() -> bool {
                uint64_t k = nextStrip.load();
                if(k >= readyEnd.load(std::memory_order_acquire)) return false;
                if(nextStrip.compare_exchange_strong(k, k + 1)) encode(k);
                return true;
            };
            auto idle = [&](){ if(!helpOne()) std::this_thread::sleep_for(std::chrono::microseconds(20)); };
            const auto t0 = std::chrono::steady_clock::now();
            std::exception_ptr makerError;
            const int encoders = std::max(1, threads - 1);
            #pragma omp parallel num_threads(encoders + 1)
            {
                if(omp_get_thread_num() == 0){
                    try{
                        withKernels(queueA, 0);
                        for(size_t pi = 0; pi < parts.size(); pi++){
                            WriteSlot &sl = *slots[pi % 2];
                            const auto tg0 = std::chrono::steady_clock::now();
                            auto tg = tg0;
                            // (timed from when the caller's work before the call is done, as waitFor times)
                            bool started = false;
                            for(;;){
                                const CUresult r = a->cuEventQuery(sl.done);
                                if(r == 0) break;
                                if(r != 600 /* CUDA_ERROR_NOT_READY */){ lostW[pi % 2] = true; throw GpuFail(unconfirmedText("write", errorText(a, r))); }
                                if(!started){
                                    const CUresult q = a->cuEventQuery(callerDone);
                                    if(q == 0){ started = true; tg = std::chrono::steady_clock::now(); }
                                    else if(q != 600){ lostW[pi % 2] = true; throw GpuFail(unconfirmedText("write", errorText(a, q))); }
                                }
                                else if(timeout > 0 && secondsSince(tg) > timeout){
                                    lostW[pi % 2] = true;
                                    throw GpuFail(timeoutText("write", timeout));
                                }
                                if(failed.load()) throw WriterFailed();
                                idle();
                            }
                            tGpu += secondsSince(tg0);
                            readyEnd.store(parts[pi].end, std::memory_order_release);
                            if(pi + 1 < parts.size()){
                                // (the other slot's last part written first: its buffers are the next part's)
                                const auto tw = std::chrono::steady_clock::now();
                                while(pi >= 1 && writerChunk.load(std::memory_order_acquire) < (int64_t)parts[pi - 1].end){
                                    if(failed.load()) throw WriterFailed();
                                    idle();
                                }
                                tWriter += secondsSince(tw);
                                withKernels(queueA, pi + 1);
                            }
                        }
                        while(nextStrip.load() < parts.back().end && !failed.load()) idle();
                    }
                    catch(...){
                        makerError = std::current_exception();
                        failed = true;
                    }
                }
                else{
                    for(;;){
                        const uint64_t k = nextStrip.fetch_add(1);
                        if(k >= parts.back().end) break;
                        while(readyEnd.load(std::memory_order_acquire) <= k && !failed.load())
                            std::this_thread::sleep_for(std::chrono::microseconds(20));
                        if(failed.load()) break;
                        encode(k);
                    }
                }
            }
            tEncode = secondsSince(t0);
            if(makerError) std::rethrow_exception(makerError);
            if(bad) throw Fail("a strip could not be compressed on the host");
            if(failed.load()) throw WriterFailed();
        };

        if(how == OnHost) hostLoop();
        else withKernels(queueA, 0);
        for(size_t pi = 0; how != OnHost && pi < parts.size(); pi++){
            WriteSlot &sl = *slots[pi % 2];
            waitGpu(sl);
            if(how == OnGpu){
                queueSizes(pi);
                withKernels(queueB, pi);
            }
            if(pi + 1 < parts.size()){
                // (the other slot's last part written first: its buffers are the next part's)
                if(pi >= 1) waitWritten(parts[pi - 1].end);
                withKernels(queueA, pi + 1);
            }
            // (for tests: part pi's GPU work timing out, CPPTIFF_GPU_TEST_FAIL=writetimeout:pi)
            if(how == OnGpu && testHook("writetimeout", pi)){ lostW[pi % 2] = true; throw GpuFail(timeoutText("write", timeout)); }
            if(how == OnGpu){
                waitGpu(sl);
                // (its packed strips copied back: their place in lent memory free for the next part's)
                lent.give(2);
            }
            if(failed.load()) throw WriterFailed();
            publish(pi);
        }
        const auto tw = std::chrono::steady_clock::now();
        const uint8_t werr = writer.get();
        tWriter += secondsSince(tw);
        if(werr) throw WriterFailed();
        for(const WriteSlot* sl : slots){
            gpuBytes += sl->inBytes + sl->outBytes + sl->tempBytes + sl->workBytes + sl->packedBytes;
            pinnedBytes += sl->hostBytes + sl->tabBytes + sl->resBytes;
        }
        finish(false);
        // (its slots given back first: an offer is of a pair that is free)
        place.leave(true);
    }
    CPPTIFF_RETHROW_FORCED_UNWIND
    catch(...){
        failed = true;
        finish(true);
        place.leave();
        // (the exception: every one thrown is a std::exception, but should another be, its error still says first that
        // GPU work may still read the data, below, rather than the exception leaving the call without that)
        const std::exception* e = nullptr;
        try{ throw; } catch(const std::exception &x){ e = &x; } catch(...){}
        // (the writer's message, once its thread has ended: it may have been setting it when this thread saw it fail)
        const bool writers = e && dynamic_cast<const WriterFailed*>(e) != nullptr;
        std::string m = writers && !writerWhy.empty() ? writerWhy : e ? std::string(e->what()) : std::string("an unknown exception");
        // (GPU memory for something other than the buffers made before the writer started, which smaller parts do not help
        // with: none is expected; or for the context's own setup, before the write was counted in it: see context)
        if(const NoGpuMemory* nm = e ? dynamic_cast<const NoGpuMemory*>(e) : nullptr)
            m = gpuText(!cx ? noContextText("write", nm->freeB, false, scratch != nullptr && !scratch->nothingCached)
                            : noMemoryText(cx, "write", nm->need, nm->freeB, false, false, false, false, nm->extra, false, scratch && !scratch->keep, lent.room()));
        // (GPU work that may still read the data: said first, whatever the error was; a failure of the GPU path starts
        // with CPPTIFF_GPU_ERROR_PREFIX, before the rest of the message)
        try{ m = gpuCallError(m, lostWhy, setAsideN > 0, "write"); }
        // (gpuCallError failing, for want of host memory: the words that the work may still run only where slots were
        // set aside or the error said so already, else a plain error, so that no context is marked cannot tell for this;
        // where even those words cannot be made and the work may still run, the exception leaves the write, which
        // gpuWriteTiff marks, see CallMark)
        catch(...){
            const bool may = setAsideN > 0 || saysWorkMayRun(m);
            try{
                m = may ? gpuText("could not confirm that the GPU finished this write; its work may still read the data")
                        : std::string("an error whose text could not be made");
            }
            catch(...){
                if(may) throw;
                m.clear();
            }
        }
        const bool gpu = isGpuText(m);
        if(gpu) m.erase(0, std::strlen(CPPTIFF_GPU_ERROR_PREFIX));
        errString = saysWorkMayRun(m) ? m+" (writing \""+name+"\"; "+std::to_string(setAsideN)+" of its 2 sets of GPU buffers set aside)"
                                      : std::string("GPU write of \"")+name+"\": "+m;
        if(gpu) errString = gpuText(errString);
        report();
        return 1;
    }
    // (the profile line: nothing it needs, as host memory for its text, may fail a write that worked)
    if(profile) try{
        const double total = secondsSince(tStart);
        std::fprintf(stderr, "cpptiff GPU write %s: %.1f MB, %s, %zu parts: %.3f s (waiting for the GPU %.3f s, for the writer "
                     "%.3f s, compressing on the host %.3f s); buffers kept: %.0f MB on the GPU, %.0f MB pinned; parts of at most %llu "
                     "bytes (free memory %llu bytes, %s); %llu free-memory queries so far%s%s%s\n", name.c_str(),
                     totalBytes/1e6, how == OnGpu ? "zstd on the GPU" : how == OnHost ? (comp+" on the host").c_str() : "uncompressed",
                     nParts, total, tGpu, tWriter, tEncode, gpuBytes/1e6, pinnedBytes/1e6, (unsigned long long)partLimit,
                     (unsigned long long)freeUsed, freeHow, (unsigned long long)freeMemoryAsked(),
                     byOffer ? " | on the host by choice: the GPU is full of other writes"
                     : hostForMemory ? " | short of GPU memory: zstd strips compressed on the host"
                     : tight ? " | short of GPU memory: idle buffers freed, in smaller parts where needed"
                     : exact ? " | short of GPU memory: buffers of the bytes asked" : "",
                     tGate > 0 ? (" | waited "+std::to_string(tGate).substr(0, 5)+" s at entry for a call short of GPU memory").c_str() : "",
                     lentProfile(scratch, lent, scratch ? (report(), scratch->needed) : 0, ownMade, gpuBytes).c_str());
    } catch(...){}
    report();
    return 0;
}

CPPTIFF_API uint8_t gpuWriteTiff(const char* fileName, const void* data, const uint64_t x, const uint64_t y, const uint64_t z,
                     const uint64_t bits, const uint64_t samples, const uint16_t sampleFormat,
                     const std::string &compression, const char* modeGiven, const bool flipXY, const uint64_t tileSize,
                     void* stream, const int threadsGiven, std::string &errString, GpuTiffScratch* scratch){
    // (the test hooks read once for the call, see HookScope)
    const HookScope hookScope;
    // (one limit for all its waits for other calls, see WaitScope)
    const WaitScope waitScope;
    CallMark mk;
    uint8_t r = 1;
    try{
        r = writeBody(fileName, data, x, y, z, bits, samples, sampleFormat, compression, modeGiven, flipXY, tileSize, stream,
                      threadsGiven, errString, scratch, mk);
        // (for tests, CPPTIFF_GPU_TEST_FAIL=escape:0: an exception out of the write once its context is known)
        if(mk.ctx && testHook("escape", 0)) throw std::runtime_error("a failure for tests (CPPTIFF_GPU_TEST_FAIL=escape:0)");
    }
    catch(...){
        markEscaped(mk);
        throw;
    }
    markUntold(mk, r, errString);
    return r;
}
