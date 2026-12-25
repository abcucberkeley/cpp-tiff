// GPU reads and writes with too little free GPU memory (Linux, an NVIDIA GPU; skipped without one, and with less than
// 6 GiB of the device free): gpuMemTest <dir> [host]
// The device is filled by the test's own allocations (blocks from 1 GiB down to 1 MiB that leave about so much free;
// "next to nothing": all of it, then the last block freed). A 512 MiB stack (256 slices of 1024 x 1024, 16 bits) in
// zstd, LZW and uncompressed, 8 files of 16 slices for a batch, a tiled zstd file, written by the CPU writer:
//   E1 a read of the zstd stack and a zstd write of its data at ease: what each keeps (needR, needW);
//   R1, R2 the read with 0.6 and 0.3 of needR free: right data, the profile line says it was short, or has room by the count of its strips (with nvCOMP; R1 always so with a build of it whose need of
//   working memory is known);
//   P1 right after R1, all the memory back: the first read asks, the second asks nothing and is at ease;
//   P2 a zstd write, an LZW read or a zstd read alone with 1 GiB free, as the first call or after two small ones, then the
//   memory back and three more: the first asks at once, and all have the parts of a call at ease;
//   R3 the least free memory the read works with (by halving), and a read with 1.5 times that, short of memory;
//   R4 next to nothing free: the sized error ("Not enough GPU memory for this read (...), for its smallest part:
//   cpp-tiff freed its own kept GPU buffers first; ..."), with no GPU work left running and no buffer kept (or the
//   right data where a part fits, as without nvCOMP); the read after it is right;
//   R4c, R4h such reads of all four files as a program has them (R1 to R4 and the rest keep to the GPU by a test hook): right, on the CPU;
//   R5 the LZW, uncompressed and tiled files with 0.3 of what each keeps;
//   I1 a zstd write's buffers kept and next to nothing else free: the read frees them and works;
//   B1 the batch with 0.3 of what it keeps, then with next to nothing ("or read fewer files at a time");
//   W1 a zstd write with 0.6 of needW; W2 with next to nothing and CPPTIFF_GPU_STRICT=1 (nvCOMP compressing): the
//   sized error with the strict words, the new file not made, a file appended to unchanged, nothing kept; W5 the
//   same writes without CPPTIFF_GPU_STRICT: compressed on the host, said once on stderr and in the profile line;
//   W6 a zstd write in MATLAB's layout with next to nothing (fails: the host route's own buffer has no room) and with
//   64 MiB (works); W3 an LZW write in MATLAB's layout with 0.1 of what it keeps; W4 a zstd write with 0.6 of needW
//   whose packed strips get no memory (CPPTIFF_GPU_TEST_FAIL=packalloc:0);
//   C7 a read short beside another call and again after it, whose unused slot must give its buffers back;
//   C1 two reads at once with 1.15 x needR free; C2 four (two zstd, two LZW) with 1.3 x the larger of R3's least and the
//   LZW file's; C3 a thread reading
//   a small file with 2 ms gaps beside a read with a write's buffers kept and next to nothing free (right data, or the
//   error saying other calls were under way); C4 (two GPUs) a thread reading back to back on the second GPU beside 10
//   such reads on this one, none slowed, both GPUs' memory given back; C5 C3
//   with no gaps, 10 rounds: the other thread's calls wait at the entry gate while the read makes room, and it always works;
//   C6 (two GPUs) C4 with a second thread on this GPU and the frees made slow: only this GPU's calls wait at its gate;
//   C8 C5's scene with the free memory such that after its turn the read's planned part does not fit and a cut one does:
//   the gate stays up until the cut part's buffers are made, and the read works in each of 10 rounds.
//   N1 to N3, nvCOMP's start in a nearly full context (a new context of the GPU each, cuCtxCreate, where nvCOMP starts
//   anew; a zstd file of 2 slices): N1 the context's first zstd read with 40 MiB free decodes its strips on the host
//   (nvCOMP's start, which would fail there for good, is not tried; also a file with the horizontal predictor and a
//   big-endian one), a second read at once asks the driver nothing, and with the memory back, a second later, the read
//   is nvCOMP's; N1s the same with CPPTIFF_GPU_STRICT=1 fails saying why; N1a a lending caller (a scratch, keep false)
//   with the start's room and 14 MiB (sized by its multiprocessors) but not its buffers' gets the sized error; N1b a
//   lending caller with 40 MiB free gets the sized error with the give-back words once, then the host, and none while
//   a slot is set aside in another context; N1k the same with keep true (a small call) gets the words too;
//   N9 a lending caller's setup short of memory (a test hook) gets the setup's give-back words at most once a second,
//   with keep true too, never without a scratch or beside set-aside work; N7 a batch of an LZW and a zstd file there: the LZW
//   file on the GPU, the zstd file on the host; N8 a deflate file's first read with 8 MiB that can be allocated left: on
//   the host; N10 a read
//   whose buffers and the start do not fit together where the start alone would: the CPU route naming the combined
//   need and no short second (strict: the sized error); N11 a codec found failed to start after the guard (startlost):
//   a read and a write on the host (strict: they fail); N12 the write's reserve gone after the guard (startgap): on the
//   host, and nvCOMP's a second later; N2 with the reserve off (CPPTIFF_GPU_TEST_FAIL=nvstart:0) the start fails: the read goes
//   on, right, its strips decoded on the host (strict: it fails, saying that nvCOMP cannot start again there), then with
//   the memory back a read is right, decoded on the host, a strict one
//   fails saying why, and the primary context's reads are nvCOMP's as before; N3 a zstd write as the context's first
//   use of the compressor with 6 MiB that can be allocated left is compressed on the host, and with the memory back by nvCOMP;
//   N4 a deflate file's first read in a context with 48 MiB free is nvCOMP's (deflate's start has its 16 MiB: the
//   reserve's large part is zstd's decompressor's alone); N5 a zstd write whose compressor's start fails (the reserve
//   off, 2 MiB that can be allocated left, or 4 where 2 do not hold its setup) goes to the host, the file right, a zstd read in the primary context right after is right and nvCOMP's
//   (the error nvCOMP hands its next call is tried once more), and a later write in that context is compressed on the
//   host; N6 with CPPTIFF_GPU_STRICT=1 such a write with 2 MiB that can be allocated left fails with the sized error
//   naming nvCOMP's start, the file not made, and with the memory back it is nvCOMP's. N2 fills to the read's own
//   buffers (from N1's error) and 1 MiB (and 8 MiB for the driver's 2 MiB pages), so that nvCOMP's start finds no room
//   on GPUs of about 18 multiprocessors or more, where it needs more than what is left (2 MiB and 0.445 MiB a
//   multiprocessor).
//   N14 the first reads of new contexts, eight at once with room for the buffers of one or two beside nvCOMP's start, in every
//   other context while another thread takes and gives back memory, of zstd files and in every third context of deflate
//   files beside LZW files, whose reads need no start and allocate meanwhile, each start 0.1 s after its check (startslow): none fails, and with the memory back nvCOMP decodes there; N15 the memory the driver keeps for a context's kernels let go by an
//   enlargement that failed (cuCtxSetLimit): four reads at once are right, and so are a read and a write whose kernels find it taken and
//   then free again (where it was back within 80 ms of the call's start, 3 rounds of at most 10: the driver can take a second to
//   give memory back), while one that finds none says so and the next, with memory, works; N16 a kernel of 5 s under way in a
//   new context, then eight first reads at once with CPPTIFF_GPU_TIMEOUT=2: right, soon after the kernel's end; N17 the
//   module that takes the start's memory refused (startmodule): for want of memory, on the host and nvCOMP's a second
//   later (strict: it fails); for another reason, nvCOMP's at once. N19 a read that allocates while another call starts
//   nvCOMP (a zstd read, a deflate read, a zstd write, each held for a while after its check) ends after that start was let
//   go (Ctx::roomM).
//   N21 a new context's first read and first write with no room for the library's own setup (its kernels): the sized error, with the
//   give-back words for a caller that lends, and the next read, the memory back, right at once.
//   N22 nvCOMP's calls not made and taken as done (nvsilent), in buffers that hold the reports of a file laid out the same: a zstd
//   and a deflate read give their own data, from the CPU, said once on stderr (strict: they fail in words of their own),
//   and a zstd write fails in those words, the next one right.
//   N18 eight threads' reads, eight each, in a context where nvCOMP has started and too little is free for them all: none fails.
//   N20 a new context's first zstd read beside three threads that read LZW files back to back, memory short: a part that
//   waited for its turn, and finds the start's room taken once it has its buffers, goes to the host, where it needs others
//   and may wait once more: none fails.
//   N23 reads at ease whose strips are read before their GPU buffers are made (MakeTurn): eight threads' first reads, at once and
//   up to 2.5 ms apart, 48 times, each its own file's data; and one read that finds no room for those buffers once its strips
//   are read (stripsroom), tried again with its parts as they were, and cut anew: its data, the file read again. Of
//   uncompressed files, whose pixels show a strip of another file or place (such LZW strips fail their check, and the read is
//   made on the CPU, right).
// host (CPPTIFF_NVCOMP=0 CPPTIFF_GPU_LZW=0 CPPTIFF_GPU_KEEP_MB=64, set by CTest): every strip decoded on the host;
// E1, R1 to R4, P1, I1, B1, W1 to W3 and W6.
// Every call's data is compared; a call short of memory may be slow, never wrong. CPPTIFF_GPU_TIMEOUT is 20 here.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "gpu/cudaapi.h"
#define ZSTDWORK_NAMESPACE cpptiff_forecast
#include "gpu/zstdwork.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "tiffio.h"

using namespace ctcuda;

namespace {
// (CPPTIFF_GPU_TEST_FAIL set to these hooks and, in every case, shortread:2: a read short of GPU memory then works in smaller parts
// on the GPU, down to the sized error, as one that lends or runs with CPPTIFF_GPU_STRICT=1 does. That it is right on the CPU instead
// is what gpushort.cpp checks, without a GPU, and here R4c and R4h)
const char* const onGpu = "shortread:2";
void hooks(const std::string &h){ setenv("CPPTIFF_GPU_TEST_FAIL", (h.empty() ? onGpu : h + "," + onGpu).c_str(), 1); }
// (a lending read taken as worth asking its caller for, GpuTiffScratch's point 12, as the reads here are too small to be:
// what it is asked, and does then, is what they look at; the hooks set already left as they are)
struct AllWorth {
    const bool mine = std::string(std::getenv("CPPTIFF_GPU_TEST_FAIL")) == onGpu;
    AllWorth(){ if(mine) hooks("startworth:0"); }
    ~AllWorth(){ if(mine) hooks(""); }
};
const Api* A = nullptr;
int failures = 0, total = 0;
void ck(CUresult r, const char* what){
    if(r){ std::printf("ERROR %s: %s\n", what, errorText(A, r).c_str()); std::fflush(stdout); std::_Exit(2); }
}
void check(bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if(!ok) failures++;
}
void note(const std::string &what){ std::printf("note  %s\n", what.c_str()); std::fflush(stdout); }
const uint64_t MiB = (uint64_t)1 << 20, GiB = (uint64_t)1 << 30;
std::string mib(uint64_t b){ return std::to_string(b >> 20) + " MiB"; }
bool has(const std::string &s, const char* w){ return s.find(w) != std::string::npos; }
double since(std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
std::string secs(double s){ char t[32]; std::snprintf(t, sizeof t, "%.2f s", s); return t; }

// ---- stderr, sent to a file for the whole run: the profile lines, and the note of a zstd write sent to the host
std::string errPath;
long errAt = 0;
int hostNotes = 0, readNotes = 0, silentNotes = 0;
// The last profile line written since the last call of this (empty: none), the other lines printed
std::string lastLine(){
    std::fflush(stderr);
    FILE* f = std::fopen(errPath.c_str(), "r");
    if(!f) return "";
    std::fseek(f, errAt, SEEK_SET);
    std::string all;
    char buf[8192];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    errAt = std::ftell(f);
    std::fclose(f);
    std::string last;
    size_t at = 0;
    while(at < all.size()){
        size_t e = all.find('\n', at);
        if(e == std::string::npos) e = all.size();
        const std::string ln = all.substr(at, e - at);
        at = e + 1;
        if(ln.rfind("cpp-tiff GPU read:", 0) == 0 || ln.rfind("cpptiff GPU write", 0) == 0) last = ln;
        else if(!ln.empty() && !has(ln, "cpptiff test hook startslow")){
            if(ln.rfind("cpp-tiff: a GPU write compressed its zstd strips on the CPU", 0) == 0) hostNotes++;
            if(ln.rfind("cpp-tiff: a GPU read decoded its ", 0) == 0) readNotes++;
            if(ln.rfind("cpp-tiff: a GPU read was made again on the CPU, since nvCOMP ", 0) == 0) silentNotes++;
            std::printf("stderr: %s\n", ln.c_str());
        }
    }
    return last;
}
long long steadyNs(){ return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// (when a start of nvCOMP's was held, CPPTIFF_GPU_TEST_FAIL=startslow:<n>, "from" or "until", steadyNs's clock, of the
// lines lastLine has not read yet; 0: not said)
long long heldAt(const std::string &when){
    FILE* f = std::fopen(errPath.c_str(), "r");
    if(!f) return 0;
    std::fseek(f, errAt, SEEK_SET);
    std::string all;
    char buf[8192];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    std::fclose(f);
    const std::string key = "startslow: a start held " + when + " ";
    const size_t p = all.find(key);
    return p == std::string::npos || all.find('\n', p) == std::string::npos ? 0 : std::strtoll(all.c_str() + p + key.size(), nullptr, 10);
}
// (the queries count at the end of a profile line: "...; <n> free-memory queries so far")
unsigned long long queriesOf(const std::string &ln){
    const size_t p = ln.find(" free-memory queries so far");
    if(p == std::string::npos) return 0;
    size_t b = ln.rfind("; ", p);
    return b == std::string::npos ? 0 : std::strtoull(ln.c_str() + b + 2, nullptr, 10);
}
std::string howOf(const std::string &ln){
    const size_t p = ln.find(" bytes, ", ln.find("(free memory "));
    if(p == std::string::npos) return "";
    const size_t e = ln.find(')', p);
    return ln.substr(p + 8, e - p - 8);
}
bool fileExists(const std::string &p){ struct stat st; return !stat(p.c_str(), &st); }
std::string fileBytes(const std::string &p){
    std::string s;
    FILE* f = std::fopen(p.c_str(), "rb");
    if(!f) return s;
    char buf[1 << 16];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}
void setEnv(const char* name, const std::string &v){ if(v.empty()) unsetenv(name); else setenv(name, v.c_str(), 1); }
}  // namespace

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    const bool hostMode = argc > 2 && std::string(argv[2]) == "host";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("GPU memory tests skipped: %s\n", why.c_str()); return 77; }
    A = api(&why);
    if(!A){ std::printf("GPU memory tests skipped: %s\n", why.c_str()); return 77; }
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    auto freeNow = [&](){
        size_t f = 0, t = 0;
        ck(A->cuMemGetInfo(&f, &t), "cuMemGetInfo");
        return (uint64_t)f;
    };
    size_t free0 = 0, totalMem = 0;
    ck(A->cuMemGetInfo(&free0, &totalMem), "cuMemGetInfo");
    if(free0 < 6*GiB){
        std::printf("GPU memory tests skipped: %s of %s free (another process is using the GPU; 6 GiB needed)\n", mib(free0).c_str(), mib(totalMem).c_str());
        return 77;
    }
    std::printf("GPU memory tests%s: %s of %s free\n", hostMode ? " (host)" : "", mib(free0).c_str(), mib(totalMem).c_str());
    hooks("");
    setenv("CPPTIFF_GPU_TIMEOUT", "20", 1);
    const char* strictWas = std::getenv("CPPTIFF_GPU_STRICT");
    const std::string strictRun = strictWas ? strictWas : "";

    // The files (the CPU writer)
    const uint64_t X = 1024, Y = 1024, Z = 256, slice = X*Y*2, bytes = Z*slice, ZS = 16, ZT = 64;
    std::vector<uint16_t> data(X*Y*Z);
    {
        uint32_t s = 12345;
        for(uint64_t z = 0; z < Z; z++)
            for(uint64_t y = 0; y < Y; y++)
                for(uint64_t x = 0; x < X; x++){
                    s = s*1664525u + 1013904223u;
                    data[(z*Y + y)*X + x] = (uint16_t)((z*3 + y*5 + x*7) % 3000 + ((s >> 24) & 15));
                }
    }
    const std::string pZ = dir + "/gm_zstd.tif", pL = dir + "/gm_lzw.tif", pU = dir + "/gm_none.tif", pT = dir + "/gm_tiled.tif",
                      pW = dir + "/gm_write.tif", pA = dir + "/gm_append.tif", pC = dir + "/gm_cpu.tif", errFile = dir + "/gm_stderr.txt";
    std::vector<std::string> pS;
    bool wrote = !writeTiffParallelHelper(pZ.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "zstd", 1, 0, 1) &&
                 !writeTiffParallelHelper(pT.c_str(), data.data(), 16, "w", X, Y, ZT, 0, false, "zstd", 1, 256, 1) &&
                 (hostMode || !writeTiffParallelHelper(pL.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "lzw", 1, 0, 1)) &&
                 (hostMode || !writeTiffParallelHelper(pU.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "none", 1, 0, 1));
    for(int i = 0; i < 8 && wrote; i++){
        pS.push_back(dir + "/gm_small" + std::to_string(i) + ".tif");
        wrote = !writeTiffParallelHelper(pS.back().c_str(), data.data() + (uint64_t)i*ZS*X*Y, 16, "w", X, Y, ZS, 0, false, i < 4 ? "zstd" : "lzw", 1, 0, 1);
    }
    const std::string pN = dir + "/gm_small_none.tif";
    wrote = wrote && !writeTiffParallelHelper(pN.c_str(), data.data(), 16, "w", X, Y, ZS, 0, false, "none", 1, 0, 1);
    if(!wrote){ std::printf("FAIL  the files could not be written\n"); return 1; }

    // Every GPU allocation of the test's own but the fills, before the first library call
    auto alloc = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); return p; };
    const CUdeviceptr out1 = alloc(bytes), out2 = alloc(bytes), out3 = hostMode ? 0 : alloc(bytes), out4 = hostMode ? 0 : alloc(bytes), dW = alloc(bytes);
    std::vector<CUdeviceptr> outS;
    for(int i = 0; i < 8; i++) outS.push_back(alloc(ZS*slice));
    ck(A->cuMemcpyHtoDAsync(dW, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    // (a second GPU, for C4)
    int ndev = 0;
    CUcontext ctx1 = nullptr;
    CUdeviceptr out1S = 0;
    // (the second GPU's device, for the cases that run beside set-aside work on this one: N1b, N9)
    CUdevice devSecond = 0;
    bool haveSecond = false;
    if(!hostMode && A->cuDeviceGetCount && !A->cuDeviceGetCount(&ndev) && ndev >= 2){
        CUdevice d1 = 0;
        ck(A->cuDeviceGet(&d1, 1), "cuDeviceGet");
        devSecond = d1;
        haveSecond = true;
        ck(A->cuDevicePrimaryCtxRetain(&ctx1, d1), "cuDevicePrimaryCtxRetain");
        ck(A->cuCtxSetCurrent(ctx1), "cuCtxSetCurrent");
        out1S = alloc(ZS*slice);
        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    }
    std::vector<uint8_t> back(bytes);
    // (an output compared with the data: z slices from slice z0)
    auto right = [&](CUdeviceptr out, uint64_t z, uint64_t z0 = 0, CUcontext c = nullptr){
        if(c) ck(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
        ck(A->cuMemcpyDtoHAsync(back.data(), out, z*slice, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        if(c) ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        return !std::memcmp(back.data(), data.data() + z0*X*Y, z*slice);
    };
    auto blank = [&](CUdeviceptr out, uint64_t n){
        ck(A->cuMemsetD8Async(out, 0xab, n, nullptr), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    };
    // (allocations that leave about target bytes of the device free: blocks from 1 GiB down to 1 MiB)
    auto fillTo = [&](uint64_t target){
        std::vector<CUdeviceptr> blocks;
        for(uint64_t step = GiB; step >= MiB; ){
            CUdeviceptr p = 0;
            if(freeNow() < target + step || A->cuMemAlloc(&p, step)){ step /= 2; continue; }
            blocks.push_back(p);
        }
        return blocks;
    };
    // (next to nothing free: all of it taken, then the last block freed)
    auto fillAll = [&](){
        std::vector<CUdeviceptr> b = fillTo(0);
        if(!b.empty()){ ck(A->cuMemFree(b.back()), "cuMemFree"); b.pop_back(); }
        return b;
    };
    // (allocations that leave keep bytes that can still be allocated, measured rather than read off the free figure the
    // driver reports, of which some GPUs cannot hand out the last few MiB (an A100 up to about 4 MiB): all of it taken
    // in blocks down to 1 MiB, then the last blocks given back until keep is, and 1 MiB blocks taken again past it)
    auto fillLeaving = [&](uint64_t keep){
        std::vector<std::pair<CUdeviceptr, uint64_t>> bs;
        for(uint64_t step = GiB; step >= MiB; ){
            CUdeviceptr p = 0;
            if(freeNow() < step || A->cuMemAlloc(&p, step)){ step /= 2; continue; }
            bs.push_back({p, step});
        }
        uint64_t back = 0;
        while(back < keep && !bs.empty()){
            ck(A->cuMemFree(bs.back().first), "cuMemFree");
            back += bs.back().second;
            bs.pop_back();
        }
        while(back >= keep + MiB){
            CUdeviceptr p = 0;
            if(A->cuMemAlloc(&p, MiB)) break;
            bs.push_back({p, MiB});
            back -= MiB;
        }
        std::vector<CUdeviceptr> blocks;
        for(const auto &b : bs) blocks.push_back(b.first);
        return blocks;
    };
    auto unfill = [&](std::vector<CUdeviceptr> &blocks){
        for(CUdeviceptr p : blocks) A->cuMemFree(p);
        blocks.clear();
    };
    // (what a short call's error says: its sizes, what gives memory back, nothing left running)
    auto sized = [&](const std::string &err, const char* what){
        const bool read = !std::strcmp(what, "read");
        return has(err, (std::string("Not enough GPU memory for this ") + what + " (").c_str()) &&
               (has(err, " MiB more needed, ") || has(err, " MiB more needed (") || has(err, " MiB needed; the driver reported ") ||
                has(err, " MiB of it for nvCOMP's start on this GPU); the driver reported ")) && has(err, " MiB free") && has(err, "torch.cuda.empty_cache()") && !has(err, "cuMemAlloc") && !has(err, "its work may still") &&
               err.rfind(read ? "GPU: Not enough" : "GPU: GPU write of \"", 0) == 0;
    };
    const char* strictWords = "CPPTIFF_GPU_STRICT is set: without it this write would compress its zstd strips on the host";

    // stderr to a file for the whole run (CPPTIFF_GPU_PROFILE's lines)
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    errPath = errFile;
    std::fflush(stderr);
    const int savedErr = dup(2);
    FILE* ef = std::fopen(errPath.c_str(), "w");
    if(!ef){ std::printf("FAIL  cannot write %s\n", errPath.c_str()); return 1; }
    dup2(fileno(ef), 2);

    std::string err, line;
    auto read = [&](const std::string &p, CUdeviceptr out, uint64_t z){
        blank(out, z*slice);
        err.clear();
        const uint8_t r = gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, false, nullptr, 8, err);
        line = lastLine();
        return r;
    };
    auto readZ = [&](){ return read(pZ, out1, Z); };
    auto write = [&](const std::string &p, const char* comp, const char* mode, bool flip = false){
        err.clear();
        const uint8_t r = gpuWriteTiff(p.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, comp, mode, flip, 0, nullptr, 8, err);
        line = lastLine();
        return r;
    };
    // (a written file read back on the CPU: slices from = data's 0..Z after `before` slices of data's start; MATLAB's
    // layout read back in it)
    auto readsBack = [&](const std::string &p, uint64_t before = 0, bool flip = false){
        void* b = flip ? readTiffParallelWrapper(p.c_str()) : readTiffParallelWrapperNoXYFlip(p.c_str());
        bool same = b != nullptr;
        if(same && before) same = !std::memcmp(b, data.data(), before*slice);
        if(same) same = !std::memcmp((uint8_t*)b + before*slice, data.data(), bytes);
        std::free(b);
        return same;
    };
    auto short_ = [&](){ return has(line, "| short of GPU memory"); };
    // (short by the size nvCOMP names, with room by the count of the zstd strips)
    auto counted_ = [&](){ return has(line, "| room by the count of its zstd strips"); };

    // E1
    gpuReleaseTiffBuffers();
    uint64_t f = freeNow();
    uint8_t r = readZ();
    const uint64_t needR = f - freeNow();
    const bool nvRead = has(line, "MB for nvCOMP") && !has(line, " 0.0 MB for nvCOMP");
    check(!r && right(out1, Z) && needR > 16*MiB && !short_(), "E1 a read of the zstd stack at ease keeps " + mib(needR) + (r ? ": " + err : "") +
          (short_() ? " (its line says short)" : ""));
    gpuReleaseTiffBuffers();
    f = freeNow();
    std::remove(pW.c_str());
    r = write(pW, "zstd", "w");
    const uint64_t needW = f - freeNow();
    const bool nvWrite = has(line, "zstd on the GPU");
    // (a zstd write compressed on the host keeps its tables only: a few MiB)
    check(!r && readsBack(pW) && (needW > 16*MiB || !nvWrite) && !short_(), "E1 a zstd write at ease keeps " + mib(needW) + (nvWrite ? " (zstd on the GPU)" : " (zstd on the host)") +
          (r ? ": " + err : ""));
    gpuReleaseTiffBuffers();
    // R1, R2 (and P1 right after R1)
    std::string whyNv;
    const bool countKnown = nvRead && nvcomp(A, &whyNv) && A->nvcompBuild && cpptiff_forecast::versionTried(A->nvcompNumber, A->nvcompBuild);
    for(const double frac : {0.6, 0.3}){
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)needR*frac));
        const uint64_t fb = freeNow();
        const auto t0 = std::chrono::steady_clock::now();
        r = readZ();
        const double dt = since(t0);
        unfill(blocks);
        const bool ok = !r && right(out1, Z);
        if(ok && !short_() && !counted_()) note(std::string(frac > 0.5 ? "R1" : "R2") + ": the read did not run short (" + (nvRead ? "with" : "without") + " nvCOMP): " + line.substr(line.find("parts of at most")));
        check(ok && (counted_() || (short_() && !(frac > 0.5 && countKnown)) || !nvRead), std::string(frac > 0.5 ? "R1" : "R2") + " a read with " + std::to_string(frac) + " of what it keeps free (" + mib(fb) + ") gives the data in " +
              secs(dt) + (counted_() ? ", with room by the count of its strips" : short_() ? ", short of memory" : "") + (r ? ": " + err : ok ? "" : ": DIFFERENT data"));
        if(frac > 0.5){
            // P1: everything unfilled, no release: the first read, whose buffers R1 made of the bytes asked for one part
            // in flight, grows them and asks; the second asks nothing and is at ease (in host mode, under
            // CPPTIFF_GPU_KEEP_MB=64, a read decoded on the host lets its pinned staging go as it ends and pins it again,
            // asking each time: only that both are at ease and right)
            const bool wasShort = short_() || counted_();
            r = readZ();
            const std::string l1 = line;
            const bool ok1 = !r && right(out1, Z) && !has(l1, "| short of GPU memory");
            r = readZ();
            const bool ok2 = !r && right(out1, Z);
            if(!wasShort) note("P1: R1 did not run short, so the first read after it need not grow (it says \"" + howOf(l1) + "\")");
            const bool asksNothing = howOf(line) == "as last asked" && queriesOf(line) == queriesOf(l1);
            if(hostMode && !asksNothing) note("P1 (host): the second read asks too (" + howOf(line) + "): its pinned staging is pinned anew each call under CPPTIFF_GPU_KEEP_MB=64");
            check(ok1 && ok2 && (!wasShort || howOf(l1) == "asked") && (asksNothing || hostMode) && !short_(),
                  "P1 after R1: the first read at ease (" + howOf(l1) + "), the second asks nothing (" + howOf(line) + ", queries " + std::to_string(queriesOf(l1)) +
                  " then " + std::to_string(queriesOf(line)) + ") and is at ease" + (r ? ": " + err : ""));
        }
        gpuReleaseTiffBuffers();
    }
    // P2: one kind of call alone, as a program makes that only writes or only reads: a zstd write, an LZW read, a zstd read. One while
    // the test holds all but 1 GiB, as the first call after a release or after two small ones at ease, then the memory back and
    // three more: the first asks at once, and all have the parts of those at ease, though small parts would fit the buffers kept.
    // (Host mode's calls ask each time, see P1)
    if(!hostMode){
        auto limitOf = [&](){ const size_t p = line.find("parts of at most "); return p == std::string::npos ? 0ull : std::strtoull(line.c_str() + p + 17, nullptr, 10); };
        const struct { const char* what; bool write; const std::string &big, &small; } kinds[3] = {
            {"zstd write", true, pW, pW}, {"LZW read", false, pL, pS[4]}, {"zstd read", false, pZ, pS[0]}};
        for(const auto &k : kinds){
            // (z slices; whether it worked and its data are right. Of the small LZW file the data start at slice 4*ZS)
            auto call = [&](uint64_t z){
                if(!k.write) return !read(z == Z ? k.big : k.small, out1, z) && right(out1, z, z == Z || k.small == pS[0] ? 0 : 4*ZS);
                err.clear();
                const uint8_t r = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dW, X, Y, z, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                line = lastLine();
                return !r && (z < Z || readsBack(pW));
            };
            gpuReleaseTiffBuffers();
            // (at ease: the smallest of three in a row, as the first one's buffers leave the next less free memory)
            bool ok = true;
            unsigned long long ease = ~0ull;
            for(int i = 0; i < 3; i++){ ok = call(Z) && ok; ease = std::min(ease, limitOf()); }
            for(const bool between : {false, true}){
                gpuReleaseTiffBuffers();
                if(between) ok = call(ZS) && call(ZS) && ok;
                std::vector<CUdeviceptr> blocks = fillTo(GiB);
                ok = call(Z) && ok;
                const unsigned long long low = limitOf();
                unfill(blocks);
                std::string said;
                bool good = true;
                for(int i = 0; i < 3; i++){
                    ok = call(Z) && ok;
                    good = good && limitOf() >= ease/4*3 && !short_() && (i || howOf(line) == "asked");
                    said += (i ? ", " : "") + mib(limitOf()) + " (" + howOf(line) + ")";
                }
                check(ok && good && low < ease, std::string("P2 a ") + k.what + " short of memory, " + (between ? "after two small ones at ease" : "the first after a release") + ", in parts of " +
                      mib(low) + "; the memory back, three more in parts of " + said + ", at ease " + mib(ease) + (ok ? "" : ": A CALL FAILED OR ITS DATA ARE WRONG: " + err));
            }
        }
        gpuReleaseTiffBuffers();
    }
    // R3: the least free memory the read works with (lo too little, hi enough), halved down to 4 MiB apart
    uint64_t lo = 0, hi = (uint64_t)((double)needR*0.3);
    while(hi - lo > 4*MiB){
        const uint64_t mid = lo + (hi - lo)/2;
        std::vector<CUdeviceptr> blocks = fillTo(mid);
        const bool fits = !readZ() && right(out1, Z);
        unfill(blocks);
        gpuReleaseTiffBuffers();
        (fits ? hi : lo) = mid;
    }
    {
        std::vector<CUdeviceptr> blocks = fillTo(hi + hi/2);
        const uint64_t fb = freeNow();
        const auto t0 = std::chrono::steady_clock::now();
        r = readZ();
        const double dt = since(t0);
        unfill(blocks);
        check(!r && right(out1, Z) && (short_() || !nvRead), "R3 the least free memory the read worked with: " + mib(hi) + " (of the " + mib(needR) + " it keeps at ease); with " + mib(fb) +
              " free it gives the data in " + secs(dt) + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // R4: next to nothing
    {
        std::vector<CUdeviceptr> blocks = fillAll();
        const uint64_t fb = freeNow();
        r = readZ();
        const uint64_t fa = freeNow();
        unfill(blocks);
        if(!r) check(right(out1, Z), "R4 a read with " + mib(fb) + " free works where its smallest part fits" + std::string(nvRead ? " (with nvCOMP)" : " (without nvCOMP)") +
                     " and gives the data");
        else check(sized(err, "read") && has(err, ", for its smallest part") && has(err, "cpp-tiff freed its own kept GPU buffers first") && fa + MiB >= fb,
                   "R4 a read with " + mib(fb) + " free fails with its sizes and keeps nothing (" + mib(fb) + " free before, " + mib(fa) + " after): " + err.substr(0, 200));
        r = readZ();
        check(!r && right(out1, Z), "R4 the read after it, at ease, gives the data" + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // R4c, R4h: next to nothing free without the hook: every file right, in both of the ways it can go (its parts on the CPU from the
    // start, R4c; turned to it once the smallest part on the GPU has no room, R4h), with no GPU buffer kept, as the library counts its own
    // (the free memory may be less by what the driver takes for pinned memory); the next read at ease
    if(strictRun.empty() || strictRun == "0"){
        for(const char* way : {"shortread:1", "shortread:0"}) for(const auto &fz : std::vector<std::pair<std::string, uint64_t>>{{pZ, Z}, {pL, Z}, {pU, Z}, {pT, ZT}}){
            // (gpumem_host makes no LZW and no uncompressed file)
            if(!fileExists(fz.first)) continue;
            gpuReleaseTiffBuffers();
            std::vector<CUdeviceptr> blocks = fillAll();
            const uint64_t fb = freeNow();
            setenv("CPPTIFF_GPU_TEST_FAIL", way, 1);
            const auto t0 = std::chrono::steady_clock::now();
            r = read(fz.first, out1, fz.second);
            const double dt = since(t0);
            hooks("");
            const uint64_t fa = freeNow();
            const std::string how = line;
            unfill(blocks);
            const bool ok = !r && right(out1, fz.second);
            r = read(fz.first, out1, fz.second);
            check(ok && has(how, "placed from pinned memory") && has(how, "the library's buffers: 0 bytes of GPU memory") && !r && right(out1, fz.second) && !short_(),
                  std::string(way[10] == '1' ? "R4c " : "R4h ") + fz.first.substr(fz.first.rfind('/') + 1) + " with " + mib(fb) + " free: " + (ok ? "right" : "WRONG: " + err) + " in " + secs(dt) + ", " +
                  mib(fa) + " free after; the next at ease" + (r ? ": " + err : ""));
        }
        gpuReleaseTiffBuffers();
    }
    // R5: the LZW, uncompressed and tiled files with 0.3 of what each keeps
    for(const auto &fz : std::vector<std::pair<std::string, uint64_t>>{{pL, Z}, {pU, Z}, {pT, ZT}}){
        if(hostMode && fz.first != pT) continue;
        gpuReleaseTiffBuffers();
        f = freeNow();
        r = read(fz.first, out1, fz.second);
        const uint64_t need = f - freeNow();
        bool ok = !r && right(out1, fz.second);
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)need*0.3));
        const uint64_t fb = freeNow();
        r = read(fz.first, out1, fz.second);
        unfill(blocks);
        ok = ok && !r && right(out1, fz.second);
        check(ok, "R5 " + fz.first.substr(fz.first.rfind('/') + 1) + " (keeps " + mib(need) + ") with " + mib(fb) + " free gives the data" + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // I1: a zstd write's buffers kept, and next to nothing else free: the read frees them
    {
        f = freeNow();
        std::remove(pW.c_str());
        const uint8_t w = write(pW, "zstd", "w");
        const uint64_t kept = f - freeNow();
        std::vector<CUdeviceptr> blocks = fillAll();
        const uint64_t fb = freeNow();
        r = readZ();
        unfill(blocks);
        if(kept < hi + hi/2) note("I1 left out: the write kept " + mib(kept) + ", less than 1.5 times the least the read works with (" + mib(hi) + ")");
        else check(!w && !r && right(out1, Z), "I1 a read with " + mib(fb) + " free and " + mib(kept) + " of a write's buffers kept frees them and gives the data" +
                   (w ? ": the write: " + err : r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // B1: the batch
    {
        auto batch = [&](){
            std::vector<GpuTiffRead> rd;
            for(int i = 0; i < 8; i++){ blank(outS[i], ZS*slice); rd.push_back(GpuTiffRead{pS[i], {}, (void*)(uintptr_t)outS[i]}); }
            err.clear();
            const uint8_t b = gpuReadTiff(rd, false, nullptr, 8, err);
            line = lastLine();
            return b;
        };
        auto batchRight = [&](){
            bool ok = true;
            for(int i = 0; i < 8; i++) ok = ok && right(outS[i], ZS, (uint64_t)i*ZS);
            return ok;
        };
        gpuReleaseTiffBuffers();
        f = freeNow();
        r = batch();
        const uint64_t need = f - freeNow();
        bool ok = !r && batchRight();
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)need*0.3));
        uint64_t fb = freeNow();
        r = batch();
        unfill(blocks);
        ok = ok && !r && batchRight();
        check(ok, "B1 a batch of 8 files (keeps " + mib(need) + ") with " + mib(fb) + " free gives the data" + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
        blocks = fillAll();
        fb = freeNow();
        r = batch();
        unfill(blocks);
        if(!r) check(batchRight(), "B1 the batch with " + mib(fb) + " free works where its smallest part fits, and gives the data");
        else check(sized(err, "read") && has(err, ", or read fewer files at a time"), "B1 the batch with " + mib(fb) + " free fails with its sizes, ending \"or read fewer "
                   "files at a time\": " + err.substr(0, 160) + "..." + err.substr(err.size() > 60 ? err.size() - 60 : 0));
        gpuReleaseTiffBuffers();
    }
    // W1: a zstd write with 0.6 of what it keeps
    {
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)needW*0.6));
        const uint64_t fb = freeNow();
        std::remove(pW.c_str());
        const auto t0 = std::chrono::steady_clock::now();
        r = write(pW, "zstd", "w");
        const double dt = since(t0);
        unfill(blocks);
        check(!r && readsBack(pW), "W1 a zstd write with 0.6 of what it keeps free (" + mib(fb) + ") writes the data in " + secs(dt) + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // W2 (strict, when nvCOMP compresses) and W5 (not strict): a write to a new name and one appended to a file, next to
    // nothing free
    const std::string appendBase = fileBytes(pS[0]);
    for(const bool strict : {true, false}){
        if(!strict && (!nvWrite || hostMode)){ note("W5 not run: zstd writes are not compressed by nvCOMP here"); break; }
        if(strict && nvWrite) setEnv("CPPTIFF_GPU_STRICT", "1");
        else if(!strict) setEnv("CPPTIFF_GPU_STRICT", "");
        const char* name = strict ? "W2" : "W5";
        for(const bool append : {false, true}){
            const std::string p = append ? pA : pW;
            std::remove(p.c_str());
            if(append){ FILE* af = std::fopen(p.c_str(), "wb"); if(af){ std::fwrite(appendBase.data(), 1, appendBase.size(), af); std::fclose(af); } }
            std::vector<CUdeviceptr> blocks = fillAll();
            const uint64_t fb = freeNow();
            const auto t0 = std::chrono::steady_clock::now();
            r = write(p, "zstd", append ? "a" : "w");
            const double dt = since(t0);
            const uint64_t fa = freeNow();
            unfill(blocks);
            const std::string what = std::string(name) + " a zstd write " + (append ? "appended to a file" : "to a new file") + " with " + mib(fb) + " free";
            if(strict && nvWrite){
                const bool untouched = append ? fileBytes(p) == appendBase : !fileExists(p);
                check(r && sized(err, "write") && has(err, strictWords) && untouched && fa + MiB >= fb,
                      what + " under CPPTIFF_GPU_STRICT=1 fails with its sizes and the strict words, the file " + (untouched ? "untouched" : "TOUCHED") +
                      ", nothing kept (" + mib(fa) + " free after): " + (r ? err.substr(0, 160) + "..." + err.substr(err.size() > 100 ? err.size() - 100 : 0) : "it worked"));
            }
            else if(strict){
                // (without nvCOMP, or in host mode: works, or fails with its sizes without the strict words)
                const bool ok = r ? sized(err, "write") && !has(err, strictWords) : readsBack(p, append ? ZS : 0);
                check(ok, what + (r ? " fails with its sizes: " + err.substr(0, 160) : " works and reads back") + " (" + secs(dt) + ")");
            }
            else{
                const bool ok = !r && readsBack(p, append ? ZS : 0);
                check(ok && has(line, "zstd on the host") && has(line, "short of GPU memory: zstd strips compressed on the host") && fb <= fa + 8*MiB && hostNotes == 1,
                      what + ": compressed on the host in " + secs(dt) + ", said once on stderr (" + std::to_string(hostNotes) + ") and in its profile line, " + mib(fb - std::min(fb, fa)) +
                      " kept" + (r ? ": " + err : ok ? "" : ": DIFFERENT"));
                if(!append){
                    // (the file against the CPU writer's: no bar, the answer printed)
                    std::remove(pC.c_str());
                    writeTiffParallelHelper(pC.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "zstd", 1, 0, 1);
                    note(std::string("W5 the host route's file is ") + (fileBytes(p) == fileBytes(pC) ? "byte for byte" : "NOT byte for byte") + " the CPU writer's");
                }
            }
            gpuReleaseTiffBuffers();
        }
        if(!strict){
            std::remove(pW.c_str());
            r = write(pW, "zstd", "w");
            check(!r && readsBack(pW) && has(line, "zstd on the GPU") && !short_(), "W5 a zstd write at ease after them is compressed on the GPU again" + (r ? ": " + err : ""));
            gpuReleaseTiffBuffers();
        }
        setEnv("CPPTIFF_GPU_STRICT", strictRun);
    }
    // W6: a zstd write in MATLAB's layout, CPPTIFF_GPU_STRICT unset: next to nothing (fails), 64 MiB (works)
    {
        setEnv("CPPTIFF_GPU_STRICT", "");
        for(const bool little : {true, false}){
            // (little: under the 5 MiB its smallest part takes, where fillAll's last block, given back, can be 8 or more)
            std::vector<CUdeviceptr> blocks = little ? fillLeaving(MiB) : fillTo(64*MiB);
            const uint64_t fb = freeNow();
            std::remove(pW.c_str());
            const auto t0 = std::chrono::steady_clock::now();
            r = write(pW, "zstd", "w", true);
            const double dt = since(t0);
            unfill(blocks);
            if(little)
                check(r && sized(err, "write") && !has(err, strictWords) && !fileExists(pW),
                      "W6 a zstd write in MATLAB's layout with " + mib(fb) + " free fails with its sizes, without the strict words, the file not made: " +
                      (r ? err.substr(0, 200) : "it worked"));
            else check(!r && readsBack(pW, 0, true) && has(line, "on the host"), "W6 a zstd write in MATLAB's layout with " + mib(fb) + " free writes on the host in " +
                       secs(dt) + (r ? ": " + err : "") + " | " + line.substr(line.find("parts of at most") == std::string::npos ? 0 : line.find("parts of at most")));
            gpuReleaseTiffBuffers();
        }
        setEnv("CPPTIFF_GPU_STRICT", strictRun);
    }
    // W3: an LZW write in MATLAB's layout with 0.1 of what it keeps
    {
        gpuReleaseTiffBuffers();
        f = freeNow();
        std::remove(pW.c_str());
        r = write(pW, "lzw", "w", true);
        const uint64_t need = f - freeNow();
        bool ok = !r && readsBack(pW, 0, true);
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)need*0.1));
        const uint64_t fb = freeNow();
        std::remove(pW.c_str());
        r = write(pW, "lzw", "w", true);
        unfill(blocks);
        ok = ok && !r && readsBack(pW, 0, true);
        check(ok, "W3 an LZW write in MATLAB's layout (keeps " + mib(need) + ") with " + mib(fb) + " free writes the data" + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // W4: packed strips with no GPU memory, 0.6 of needW free
    if(!hostMode && nvWrite){
        std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)needW*0.6));
        hooks("packalloc:0");
        std::remove(pW.c_str());
        r = write(pW, "zstd", "w");
        hooks("");
        unfill(blocks);
        check(!r && readsBack(pW), "W4 a zstd write with 0.6 of what it keeps free whose packed strips get no GPU memory writes the data" + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }
    // C1 to C4: calls at once
    if(!hostMode){
        auto atOnce = [&](const std::vector<std::pair<std::string, CUdeviceptr>> &calls, uint64_t level, const char* name){
            std::vector<CUdeviceptr> blocks = fillTo(level);
            const uint64_t fb = freeNow();
            for(const auto &cl : calls) blank(cl.second, bytes);
            std::vector<std::string> errs(calls.size());
            std::vector<uint8_t> rs(calls.size(), 1);
            std::atomic<int> doneN{0};
            std::vector<std::thread> ths;
            for(size_t i = 0; i < calls.size(); i++)
                ths.emplace_back([&, i](){
                    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                    rs[i] = gpuReadTiff({GpuTiffRead{calls[i].first, {}, (void*)(uintptr_t)calls[i].second}}, false, nullptr, 4, errs[i]);
                    doneN++;
                });
            const auto t0 = std::chrono::steady_clock::now();
            while(doneN.load() < (int)calls.size() && since(t0) < 120) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if(doneN.load() < (int)calls.size()){
                std::printf("FAIL  %s: %d of %zu reads at once still running after 120 s: hung\n", name, (int)calls.size() - doneN.load(), calls.size());
                std::fflush(stdout);
                std::_Exit(1);
            }
            for(auto &t : ths) t.join();
            lastLine();
            unfill(blocks);
            std::string seen;
            bool ok = true;
            for(size_t i = 0; i < calls.size(); i++){
                const bool good = !rs[i] && right(calls[i].second, Z);
                ok = ok && good;
                seen += good ? " ok" : rs[i] ? " [" + errs[i].substr(0, 160) + "]" : " [DIFFERENT data]";
            }
            check(ok, std::string(name) + " " + std::to_string(calls.size()) + " reads at once with " + mib(fb) + " free, in " + secs(since(t0)) + ":" + seen);
            gpuReleaseTiffBuffers();
        };
        atOnce({{pZ, out1}, {pZ, out2}}, needR + needR*15/100, "C1");
        // (the least free memory the LZW file's read works with too, found as R3 found the zstd stack's: without nvCOMP
        // an LZW read's smallest part can need more than a zstd one's, and four take turns with 1.3 times the larger)
        uint64_t loL = 0, hiL = std::max<uint64_t>(hi*4, GiB);
        while(hiL - loL > 4*MiB){
            const uint64_t mid = loL + (hiL - loL)/2;
            std::vector<CUdeviceptr> blocks = fillTo(mid);
            const bool fits = !read(pL, out1, Z) && right(out1, Z);
            unfill(blocks);
            gpuReleaseTiffBuffers();
            (fits ? hiL : loL) = mid;
        }
        const uint64_t least2 = std::max(hi, hiL);
        note("C2: the least free memory the LZW file's read works with: " + mib(hiL) + " (the zstd stack's " + mib(hi) + ")");
        atOnce({{pZ, out1}, {pZ, out2}, {pL, out3}, {pL, out4}}, least2 + least2*3/10, "C2");
        // C3: another thread reads a small file on this GPU with 2 ms gaps, from before the device is filled; the main
        // thread reads with a zstd write's buffers kept and next to nothing free
        for(const bool second : {false}){
            const char* name = second ? "C4" : "C3";
            const CUcontext oc = second ? ctx1 : ctx;
            const CUdeviceptr oo = second ? out1S : outS[1];
            std::remove(pW.c_str());
            const uint8_t w = write(pW, "zstd", "w");
            std::string oerr;
            ck(A->cuCtxSetCurrent(oc), "cuCtxSetCurrent");
            uint8_t o = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)oo}}, false, nullptr, 2, oerr);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> blocks = fillAll();
            const uint64_t fb = freeNow();
            std::atomic<bool> stop{false};
            std::atomic<int> calls{0}, bad{0};
            std::string firstBad;
            std::thread other([&](){
                ck(A->cuCtxSetCurrent(oc), "cuCtxSetCurrent");
                while(!stop.load()){
                    std::string e;
                    if(gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)oo}}, false, nullptr, 2, e)){ if(!bad++) firstBad = e; }
                    calls++;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const auto t0 = std::chrono::steady_clock::now();
            r = readZ();
            const double dt = since(t0);
            stop = true;
            other.join();
            lastLine();
            unfill(blocks);
            const bool mainOk = !r ? right(out1, Z) : sized(err, "read") && has(err, "while other GPU reads or writes were under way");
            const bool otherOk = !o && !bad && right(oo, ZS, 0, oc);
            check(!w && mainOk && otherOk && dt <= 30, std::string(name) + " a read with " + mib(fb) + " free and a write's buffers kept, beside a thread reading " +
                  (second ? "on the second GPU" : "on this GPU") + " with 2 ms gaps (" + std::to_string(calls.load()) + " calls, " + std::to_string(bad.load()) + " failed" +
                  (bad ? ": " + firstBad.substr(0, 160) : "") + "): " + (r ? err.substr(0, 200) : mainOk ? "it gives the data" : "DIFFERENT data") + " in " + secs(dt));
            gpuReleaseTiffBuffers();
        }
        // (a host function in stream st's order that returns once its flag is set, or after 30 s, noting that it gave up, so
        // that a read that waits for the held call fails its check instead of hanging: the stream's work after it waits)
        typedef CUresult (*LaunchHostFunc)(CUstream, void (*)(void*), void*);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const LaunchHostFunc launchHost = drv ? (LaunchHostFunc)dlsym(drv, "cuLaunchHostFunc") : nullptr;
        struct Gate { std::atomic<bool> open{false}, gaveUp{false}; };
        auto holdOn = [&](CUstream st, Gate &gt){
            ck(launchHost(st, [](void* p){
                Gate* g = static_cast<Gate*>(p);
                const auto t0 = std::chrono::steady_clock::now();
                while(!g->open.load()){
                    if(std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)){ g->gaveUp = true; return; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }, &gt), "cuLaunchHostFunc");
        };
        // (rounds of the main read of Z on this GPU with a zstd write's buffers kept and next to nothing free, beside
        // threads reading the small file back to back, no gaps: one on the second GPU when dev1, and n0 on this one; each
        // thread's calls, failures and longest call per round, and the main read's. held, a stream of the second GPU: its
        // thread's read is held on it until the main read has ended, which must be before the held one gives up)
        struct Beside { int calls = 0, bad = 0; double longest = 0, seconds = 0; std::vector<double> roundLongest; std::string firstBad; };
        struct Rounds { int good = 0; double mainLongest = 0; std::vector<double> mainTimes; std::string firstErr; Beside dev1; std::vector<Beside> dev0; };
        auto median = [](std::vector<double> v){ if(v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        auto freeOn = [&](CUcontext cx){
            ck(A->cuCtxSetCurrent(cx), "cuCtxSetCurrent");
            const uint64_t f = freeNow();
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            return f;
        };
        auto besideRounds = [&](int n, bool dev1, int n0, CUstream held = nullptr){
            Rounds R;
            R.dev0.resize(n0);
            for(int round = 0; round < n; round++){
                // (idle buffers the read must free: a zstd write's, or where zstd is compressed on the host and keeps only
                // its tables, an LZW read's at ease)
                std::remove(pW.c_str());
                const uint64_t fw = freeNow();
                const uint8_t w = nvWrite ? write(pW, "zstd", "w") : read(pL, out2, Z);
                const uint64_t keptW = fw > freeNow() ? fw - freeNow() : 0;
                // (each thread's slots warmed before the device is filled)
                std::vector<std::pair<CUcontext, CUdeviceptr>> where;
                if(dev1) where.push_back({ctx1, out1S});
                for(int i = 0; i < n0; i++) where.push_back({ctx, outS[1 + i]});
                for(const auto &wo : where){
                    std::string e;
                    ck(A->cuCtxSetCurrent(wo.first), "cuCtxSetCurrent");
                    if(gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)wo.second}}, false, nullptr, 2, e) && R.firstErr.empty()) R.firstErr = "warm-up: " + e;
                    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                }
                // (next to nothing free, or where the write keeps less than 1.5 times the least the read works with, as a
                // zstd write on the host does, that much with the write's buffers: the read must free them all the same)
                std::vector<CUdeviceptr> blocks = keptW >= hi + hi/2 ? fillAll() : fillTo(hi + hi/2 - keptW);
                std::atomic<bool> stop{false};
                Gate gate;
                std::vector<Beside> got(where.size());
                std::vector<std::thread> ths;
                for(size_t i = 0; i < where.size(); i++)
                    ths.emplace_back([&, i](){
                        ck(A->cuCtxSetCurrent(where[i].first), "cuCtxSetCurrent");
                        const CUstream on = dev1 && i == 0 ? held : nullptr;
                        if(on) holdOn(on, gate);
                        const auto ts = std::chrono::steady_clock::now();
                        while(!stop.load()){
                            std::string e;
                            const auto t0 = std::chrono::steady_clock::now();
                            if(gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)where[i].second}}, false, (void*)on, 2, e)){ if(!got[i].bad++) got[i].firstBad = e; }
                            got[i].longest = std::max(got[i].longest, since(t0));
                            got[i].calls++;
                        }
                        got[i].seconds = since(ts);
                    });
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                const auto t0 = std::chrono::steady_clock::now();
                r = readZ();
                const double dt = since(t0);
                stop = true;
                gate.open = true;
                for(auto &t : ths) t.join();
                lastLine();
                unfill(blocks);
                const bool ok = !w && !r && right(out1, Z) && !gate.gaveUp;
                if(ok) R.good++;
                else if(R.firstErr.empty()) R.firstErr = "round " + std::to_string(round) + ": " + (w ? "the keeper: " + err : r ? err : gate.gaveUp ?
                                                         "it waited for the held call" : "DIFFERENT data");
                R.mainLongest = std::max(R.mainLongest, dt);
                R.mainTimes.push_back(dt);
                for(size_t i = 0; i < where.size(); i++){
                    Beside &b = (dev1 && i == 0) ? R.dev1 : R.dev0[i - (dev1 ? 1 : 0)];
                    b.calls += got[i].calls;
                    b.bad += got[i].bad;
                    b.seconds += got[i].seconds;
                    b.longest = std::max(b.longest, got[i].longest);
                    b.roundLongest.push_back(got[i].longest);
                    if(b.firstBad.empty()) b.firstBad = got[i].firstBad;
                    if(!right(where[i].second, ZS, 0, where[i].first)){ b.bad++; if(b.firstBad.empty()) b.firstBad = "DIFFERENT data"; }
                }
                gpuReleaseTiffBuffers();
            }
            return R;
        };
        // C4: two GPUs: a thread reads the small file on the second back to back, no gaps; this GPU has a zstd write's
        // buffers kept and next to nothing else free, and the main thread reads Z here, 10 rounds. Calls on another GPU neither
        // hold back this GPU's frees nor are waited for: the rounds' median no longer than twice the same read's alone (the
        // median of 3); and 3 more rounds with the second GPU's read held on its stream until the main read has ended, which
        // it must do first: a read that waits for another GPU's calls waits for that one, 30 s, whatever else the machine
        // does (a limit on the longest round failed beside other programs, whose use of the driver can hold any call up,
        // alone or not, by a second or two); the second
        // GPU's reads right; after gpuReleaseTiffBuffers both GPUs' free memory back at its start (within 2 MiB)
        if(!ctx1) note("one GPU: C4 not run");
        else{
            // (the second GPU's context set up by the library first: loading its kernels takes memory it keeps)
            {
                std::string e;
                ck(A->cuCtxSetCurrent(ctx1), "cuCtxSetCurrent");
                gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)out1S}}, false, nullptr, 2, e);
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            }
            gpuReleaseTiffBuffers();
            const uint64_t s0 = freeNow(), s1 = freeOn(ctx1);
            const Rounds alone = besideRounds(3, false, 0);
            const double aloneMid = median(alone.mainTimes);
            const Rounds R = besideRounds(10, true, 0);
            Rounds H;
            if(!launchHost) note("C4's held rounds not run: the driver has no cuLaunchHostFunc");
            else{
                CUstream s1b = nullptr;
                ck(A->cuCtxSetCurrent(ctx1), "cuCtxSetCurrent");
                ck(A->cuStreamCreate(&s1b, 1), "cuStreamCreate");
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                H = besideRounds(3, true, 0, s1b);
            }
            const bool heldOk = !launchHost || (H.good == 3 && H.mainLongest < 10 && H.dev1.calls == 3 && !H.dev1.bad);
            gpuReleaseTiffBuffers();
            const uint64_t e0 = freeNow(), e1 = freeOn(ctx1);
            auto near = [](uint64_t a, uint64_t b){ return (a > b ? a - b : b - a) <= 2*MiB; };
            check(alone.good == 3 && R.good == 10 && median(R.mainTimes) <= 2*aloneMid && heldOk && !R.dev1.bad && near(s0, e0) && near(s1, e1),
                  "C4 a read with next to nothing free and a write's buffers kept, beside a thread reading back to back on the second GPU: it gives the "
                  "data in " + std::to_string(R.good) + " of 10 rounds, the median " + secs(median(R.mainTimes)) + ", the longest " + secs(R.mainLongest) +
                  " (alone, the median of 3: " + secs(aloneMid) +
                  "); the second GPU's " + std::to_string(R.dev1.calls) + " reads, " + std::to_string(R.dev1.bad) + " failed, the longest " +
                  secs(R.dev1.longest) + "; beside a read held there: the data in " + std::to_string(H.good) + " of 3 rounds, each before the held read's end, the "
                  "longest " + secs(H.mainLongest) + (H.firstErr.empty() ? "" : " (" + H.firstErr.substr(0, 200) + ")") + "; free after the release: this GPU " + mib(e0) + " (" + mib(s0) + " before), the second " + mib(e1) + " (" +
                  mib(s1) + ")" + (R.firstErr.empty() ? "" : "; " + R.firstErr.substr(0, 200)) + (R.dev1.firstBad.empty() ? "" : "; " + R.dev1.firstBad.substr(0, 200)));
        }
        // C7: a read whose slots hold an earlier read's buffers, first short of memory while another call is under way
        // in its context (it frees nothing, goes on with one part in flight, in smaller parts) and short again once that
        // call has ended, for a strip bigger than what is then free: before it gives up, the slot it no longer uses lets
        // its GPU buffers go, and the read works. The other call is held on its stream by a host function the test
        // releases (cuLaunchHostFunc), at 6 times after the read began, so that its end falls between the read's
        // shortfalls in some of them. (CPPTIFF_GPU_PART_MAX_MB=448)
        {
            // (H: one LZW strip of zeros that decodes to 512 MiB, which the GPU decodes whole: a part of its own, which no cut
            // makes smaller)
            const std::string pH = dir + "/gm_onestrip.tif";
            bool hOk = false;
            {
                std::vector<uint16_t> zeros((size_t)16384*16384, 0);
                TIFF* t = TIFFOpen(pH.c_str(), "w8");
                hOk = t && TIFFSetField(t, TIFFTAG_IMAGEWIDTH, 16384u) && TIFFSetField(t, TIFFTAG_IMAGELENGTH, 16384u) &&
                      TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16) && TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                      TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, 16384u) && TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_LZW) &&
                      TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) && TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
                      TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) &&
                      TIFFWriteEncodedStrip(t, 0, zeros.data(), (tmsize_t)bytes) == (tmsize_t)bytes && TIFFWriteDirectory(t);
                if(t) TIFFClose(t);
            }
            if(!launchHost) note("C7 not run: the driver has no cuLaunchHostFunc");
            else{
                CUstream s2 = nullptr, s3 = nullptr;
                ck(A->cuStreamCreate(&s2, 1), "cuStreamCreate");
                // (the test's own reads on s3, a non-blocking stream of their own, and its outputs cleared before a call is
                // held: work on the legacy default stream can wait while another stream holds kernels that cannot start,
                // as the held calls' slot streams do, and the scene would then not form; cpp-zarr's gate test lost its
                // scene so in 2 of 144 runs)
                ck(A->cuStreamCreate(&s3, 1), "cuStreamCreate");
                auto hold = [&](Gate &gt){ holdOn(s2, gt); };
                int goodC7 = 0;
                std::string seenC7;
                const double at[] = {0.02, 0.05, 0.1, 0.15, 0.25, 0.4};
                for(const double releaseAt : at){
                    gpuReleaseTiffBuffers();
                    // (the context's first two slots warmed by a 32 MiB read, held on s2 while the next two are warmed by
                    // the 512 MiB LZW read at ease, in parts of 256 MiB decoded)
                    blank(out1, Z*slice);
                    Gate gx;
                    std::atomic<bool> xIn{false};
                    std::string ex;
                    std::thread x([&](){
                        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                        hold(gx);
                        xIn = true;
                        gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)outS[1]}}, false, (void*)s2, 2, ex);
                    });
                    while(!xIn.load()) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    err.clear();
                    const uint8_t w0 = gpuReadTiff({GpuTiffRead{pL, {}, (void*)(uintptr_t)out1}}, false, (void*)s3, 8, err);
                    gx.open = true;
                    x.join();
                    lastLine();
                    setenv("CPPTIFF_GPU_PART_MAX_MB", "448", 1);
                    std::vector<CUdeviceptr> blocks = fillTo(8*MiB);
                    // (the other call: held on s2 until releaseAt after the main read began; the outputs cleared first)
                    blank(out1, bytes);
                    blank(out2, bytes);
                    Gate g2;
                    std::atomic<bool> t2In{false};
                    std::string e2;
                    uint8_t r2 = 1;
                    double t2End = 0;
                    auto tStart = std::chrono::steady_clock::now();
                    std::thread t2([&](){
                        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                        hold(g2);
                        t2In = true;
                        r2 = gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)outS[1]}}, false, (void*)s2, 2, e2);
                        t2End = since(tStart);
                    });
                    while(!t2In.load()) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));   // (it has taken its slots)
                    tStart = std::chrono::steady_clock::now();
                    std::thread opener([&](){ std::this_thread::sleep_for(std::chrono::duration<double>(releaseAt)); g2.open = true; });
                    err.clear();
                    r = gpuReadTiff({GpuTiffRead{pU, {}, (void*)(uintptr_t)out1}, GpuTiffRead{pH, {}, (void*)(uintptr_t)out2}}, false, (void*)s3, 8, err);
                    const double dt = since(tStart);
                    opener.join();
                    t2.join();
                    line = lastLine();
                    unsetenv("CPPTIFF_GPU_PART_MAX_MB");
                    unfill(blocks);
                    bool zero = false;
                    {
                        ck(A->cuMemcpyDtoHAsync(back.data(), out2, bytes, nullptr), "cuMemcpyDtoHAsync");
                        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                        zero = std::all_of(back.begin(), back.end(), [](uint8_t v){ return v == 0; });
                    }
                    const bool ok = hOk && ex.empty() && !w0 && !r && right(out1, Z) && zero && !r2 && right(outS[1], ZS) &&
                                    !gx.gaveUp && !g2.gaveUp;
                    goodC7 += ok;
                    const size_t sh = line.find(" | short of GPU memory");
                    seenC7 += " [the other call let go at " + secs(releaseAt) + ", ended at " + secs(t2End) + "; the read " + secs(dt) + ": " +
                              (gx.gaveUp || g2.gaveUp ? std::string("a held call was let go by its 30 s limit (a read waited for it); ") : std::string()) +
                              (r ? err.substr(0, 160) : ok ? "OK" : "DIFFERENT data, or the other call failed: " + e2 + ex) +
                              (sh != std::string::npos ? line.substr(sh, 60) : "") + "]";
                    gpuReleaseTiffBuffers();
                }
                check(goodC7 == 6, "C7 a read with little free memory whose second slot holds an earlier read's buffers, short beside another call "
                      "and again after it, for a 512 MiB strip: right in " + std::to_string(goodC7) + " of 6 timings:" + seenC7);
            }
            std::remove(pH.c_str());
        }
        // C6: C4 with a second no-gap thread reading on this GPU, and the frees of a call short of memory made to take 1 s
        // (CPPTIFF_GPU_TEST_FAIL=roomdelay:0), 10 rounds: the main read right in every round; the second GPU's thread at no
        // gate and waited for by nobody (at least half its calls a second alone, none over 0.5 s); this GPU's other thread
        // waits at this GPU's gate through the frees (a call of 0.9 s or more in every round), its reads all right
        if(!hostMode && ctx1){
            // (the second GPU's loop alone, 2 s: its calls a second)
            double base = 0;
            {
                std::atomic<bool> stop{false};
                int n = 0;
                std::thread t([&](){
                    ck(A->cuCtxSetCurrent(ctx1), "cuCtxSetCurrent");
                    std::string e;
                    gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)out1S}}, false, nullptr, 2, e);
                    const auto ts = std::chrono::steady_clock::now();
                    while(!stop.load()){ gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)out1S}}, false, nullptr, 2, e); n++; }
                    base = n/since(ts);
                });
                std::this_thread::sleep_for(std::chrono::seconds(2));
                stop = true;
                t.join();
            }
            hooks("roomdelay:0");
            const Rounds R = besideRounds(10, true, 1);
            hooks("");
            const double rate1 = R.dev1.seconds > 0 ? R.dev1.calls/R.dev1.seconds : 0;
            int heldRounds = 0;
            for(double l : R.dev0[0].roundLongest) heldRounds += l >= 0.9;
            check(R.good == 10 && rate1 >= base/2 && R.dev1.longest < 0.5 && !R.dev1.bad && heldRounds == 10 && !R.dev0[0].bad,
                  "C6 beside a thread on the second GPU and one on this GPU, the frees taking 1 s: the main read gives the data in " + std::to_string(R.good) +
                  " of 10 rounds; the second GPU's thread " + std::to_string((int)rate1) + " calls a second (alone " + std::to_string((int)base) +
                  "), the longest " + secs(R.dev1.longest) + ", " + std::to_string(R.dev1.bad) + " failed; this GPU's other thread held 0.9 s or more in " +
                  std::to_string(heldRounds) + " of 10 rounds (the longest " + secs(R.dev0[0].longest) + "), " + std::to_string(R.dev0[0].bad) + " failed" +
                  (R.firstErr.empty() ? "" : "; " + R.firstErr.substr(0, 200)) + (R.dev0[0].firstBad.empty() ? "" : "; " + R.dev0[0].firstBad.substr(0, 200)));
        }
        else if(!hostMode) note("one GPU: C6 not run");
    }
    // C5: C3 with no gaps (the other thread's reads back to back, each through the entry gate), 10 rounds: the main read
    // gives the data in every round, as the other thread waits at the gate while it makes room
    if(!hostMode){
        int good = 0, otherBad = 0, otherCalls = 0;
        double longest = 0, mainLongest = 0;
        std::string firstErr;
        for(int round = 0; round < 10; round++){
            std::remove(pW.c_str());
            const uint8_t w = write(pW, "zstd", "w");
            std::string oerr;
            const uint8_t o = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)outS[1]}}, false, nullptr, 2, oerr);
            std::vector<CUdeviceptr> blocks = fillAll();
            std::atomic<bool> stop{false};
            std::atomic<int> calls{0}, bad{0};
            double slowest = 0;
            std::string firstBad;
            std::thread other([&](){
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                while(!stop.load()){
                    std::string e;
                    const auto t0 = std::chrono::steady_clock::now();
                    if(gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)outS[1]}}, false, nullptr, 2, e)){ if(!bad++) firstBad = e; }
                    slowest = std::max(slowest, since(t0));
                    calls++;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const auto t0 = std::chrono::steady_clock::now();
            r = readZ();
            const double dt = since(t0);
            stop = true;
            other.join();
            lastLine();
            unfill(blocks);
            const bool ok = !w && !o && !r && right(out1, Z) && !bad && right(outS[1], ZS);
            if(ok) good++;
            else if(firstErr.empty()) firstErr = "round " + std::to_string(round) + ": " + (w ? "the write: " + err : o ? "the warm-up: " + oerr : r ? err : bad ? "the other thread: " + firstBad : "DIFFERENT data");
            otherBad += bad.load();
            otherCalls += calls.load();
            longest = std::max(longest, slowest);
            mainLongest = std::max(mainLongest, dt);
            gpuReleaseTiffBuffers();
        }
        check(good == 10, "C5 a read with next to nothing free and a write's buffers kept, beside a thread reading back to back: it gives the data in " +
              std::to_string(good) + " of 10 rounds (longest " + secs(mainLongest) + "); the other thread's " + std::to_string(otherCalls) + " reads, " +
              std::to_string(otherBad) + " failed, the longest " + secs(longest) + (firstErr.empty() ? "" : "; " + firstErr.substr(0, 300)));
    }
    // C8 (the gate held until a part's buffers are made, cpp-zarr's 52f6ff5): C5's scene without the write, the free
    // memory set so that after its turn (the other thread's idle slot freed) the read's planned part (448 MiB, as
    // CPPTIFF_GPU_PART_MAX_MB sets it) does not fit and a cut one does, while the other thread, let in, would take back
    // what its slot held and leave less than the read's smallest part: the main read right in every round, as the gate
    // stays up from its turn until its cut part's buffers are made (when it went down after the first try, made or not,
    // the other thread's next read could take that memory first). The window between the failed try and the cut part's
    // is widened to 0.3 s by CPPTIFF_GPU_TEST_FAIL=turndelay:0: without it the race is too narrow to show
    if(!hostMode){
        gpuReleaseTiffBuffers();
        std::string oerr;
        const uint64_t f0 = freeNow();
        const uint8_t o0 = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)outS[1]}}, false, nullptr, 2, oerr);
        const uint64_t needO = f0 > freeNow() ? f0 - freeNow() : 0;
        const uint64_t target = hi > needO/2 ? hi - needO/2 : 0;
        int good = 0, otherBad = 0, otherCalls = 0, shortRounds = 0;
        std::string firstErr;
        for(int round = 0; round < 10 && !o0; round++){
            gpuReleaseTiffBuffers();
            std::string e0;
            const uint8_t o = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)outS[1]}}, false, nullptr, 2, e0);
            std::vector<CUdeviceptr> blocks = fillTo(target);
            setenv("CPPTIFF_GPU_PART_MAX_MB", "448", 1);
            hooks("turndelay:0");
            std::atomic<bool> stop{false};
            std::atomic<int> calls{0}, bad{0};
            std::string firstBad;
            std::thread other([&](){
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                while(!stop.load()){
                    std::string e;
                    if(gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)outS[1]}}, false, nullptr, 2, e)){ if(!bad++) firstBad = e; }
                    calls++;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            r = readZ();
            stop = true;
            other.join();
            unsetenv("CPPTIFF_GPU_PART_MAX_MB");
            hooks("");
            lastLine();
            unfill(blocks);
            shortRounds += short_();
            const bool ok = !o && !r && right(out1, Z) && !bad && right(outS[1], ZS);
            good += ok;
            if(!ok && firstErr.empty()) firstErr = "round " + std::to_string(round) + ": " + (o ? "the warm-up: " + e0 : r ? err : bad ? "the other thread: " + firstBad : "DIFFERENT data");
            otherBad += bad.load();
            otherCalls += calls.load();
            gpuReleaseTiffBuffers();
        }
        check(!o0 && good == 10, "C8 a read short beside a thread reading back to back, whose turn frees that thread's slot: " + mib(target) +
              " free (the read's least " + mib(hi) + ", the other read keeps " + mib(needO) + "): right in " + std::to_string(good) + " of 10 rounds (" +
              std::to_string(shortRounds) + " short); the other thread's " + std::to_string(otherCalls) + " reads, " + std::to_string(otherBad) +
              " failed" + (o0 ? "; the warm-up: " + oerr : "") + (firstErr.empty() ? "" : "; " + firstErr.substr(0, 300)));
    }
    // N1 to N3: nvCOMP's start in a context that is nearly full
    if(!hostMode && nvRead){
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
        auto destroy = lib ? (CUresult (*)(CUcontext))dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        const std::string pV = dir + "/gm_nv.tif", pVw = dir + "/gm_nvw.tif";
        const uint64_t ZV = 2;
        if(!create || !destroy || writeTiffParallelHelper(pV.c_str(), data.data(), 16, "w", X, Y, ZV, 0, false, "zstd", 1, 0, 1))
            note("N1 to N3 not run: no cuCtxCreate, or the file could not be written");
        else{
            gpuReleaseTiffBuffers();
            auto strictAs = [&](const char* v){ if(v && *v) setenv("CPPTIFF_GPU_STRICT", v, 1); else unsetenv("CPPTIFF_GPU_STRICT"); };
            // (a new context, current from here: an output and the data of ZV slices in it)
            auto fresh = [&](CUcontext &cx, CUdeviceptr &o, CUdeviceptr &src, bool second = false){
                ck(create(&cx, 0, second ? devSecond : dev), "cuCtxCreate");
                o = alloc(ZV*slice);
                src = alloc(ZV*slice);
                ck(A->cuMemcpyHtoDAsync(src, data.data(), ZV*slice, nullptr), "cuMemcpyHtoDAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            };
            auto done = [&](CUcontext cx){
                gpuReleaseTiffBuffers();
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                destroy(cx);
            };
            auto byNvcomp = [&](){ return has(line, "MB for nvCOMP") && !has(line, " 0.0 MB for nvCOMP"); };
            const char* const cannot = "does not let it start there again in this process";
            // (N1's sized error: the read's own buffers (what it needed but nvCOMP's start), and what the context's setup
            // took of the memory left by the fill; N2 fills to those + 1 MiB, so that the read's buffers fit and nvCOMP's
            // start does not, on GPUs of about 18 multiprocessors or more)
            // N1: a context's first zstd read with 40 MiB free, no scratch: the CPU route (decoded on the host, nvCOMP not
            // tried), for a plain zstd file, one with the horizontal predictor and a big-endian one (each in a new context:
            // the units changed to the host after planning must lose the GPU's predictor and byte order); a second read at
            // once asks the driver nothing more; with the memory back, 1.1 s later: nvCOMP's. The note once a process
            const std::string pVp = dir + "/gm_nvp.tif", pVb = dir + "/gm_nvb.tif";
            bool madePB = true;
            for(const int which : {0, 1}){
                TIFF* tif = TIFFOpen((which ? pVb : pVp).c_str(), which ? "w8b" : "w8l");
                for(uint64_t z = 0; tif && madePB && z < ZV; z++){
                    madePB = TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)X) && TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)Y) &&
                             TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16) && TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                             TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) && TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
                             TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) && TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD) &&
                             TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 64) && (which || TIFFSetField(tif, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL));
                    std::vector<uint16_t> one(64*X);
                    for(uint64_t s0 = 0; s0 < Y/64 && madePB; s0++){
                        // (a copy: libtiff changes the buffer it is given, by the predictor or the byte swap)
                        std::memcpy(one.data(), data.data() + z*X*Y + s0*64*X, 64*X*2);
                        madePB = TIFFWriteEncodedStrip(tif, (uint32_t)s0, one.data(), (tmsize_t)(64*X*2)) >= 0;
                    }
                    madePB = madePB && TIFFWriteDirectory(tif);
                }
                if(tif) TIFFClose(tif);
                else madePB = false;
            }
            const int notes0 = readNotes;
            for(const std::string &pf : {pV, pVp, pVb}){
                if(pf != pV && !madePB){ note("N1 not run for the predictor and big-endian files: they could not be written"); continue; }
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                const uint64_t f = freeNow();
                const uint8_t r1 = read(pf, o, ZV);
                const std::string e1 = err, l1 = line;
                const bool ok1 = !r1 && right(o, ZV) && has(l1, "nvCOMP's start short of GPU memory: its strips decoded on the host") && !byNvcomp();
                const uint8_t r2 = read(pf, o, ZV);
                const std::string l2 = line;
                // (the first, short of the start's room, gave its buffers back as it ended: the second makes them again, one query before and
                // one after, and keeps them, and the third asks nothing)
                bool ok2 = !r2 && right(o, ZV) && queriesOf(l2) <= queriesOf(l1) + 2 && !byNvcomp();
                const uint8_t r2b = read(pf, o, ZV);
                const std::string l2b = line;
                ok2 = ok2 && !r2b && right(o, ZV) && queriesOf(l2b) == queriesOf(l2) && !byNvcomp();
                unfill(blocks);
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                const uint8_t r3 = read(pf, o, ZV);
                const bool ok3 = !r3 && right(o, ZV) && byNvcomp();
                strictAs(strictRun.c_str());
                check(ok1 && ok2 && ok3, "N1 a context's first zstd read" + std::string(pf == pVp ? " (horizontal predictor)" : pf == pVb ? " (big-endian)" : "") +
                      " with " + mib(f) + " free: " + (r1 ? e1.substr(0, 160) : ok1 ? std::string("right, decoded on the host") : "not right, or not on the host: " + l1.substr(0, 120)) +
                      "; two more at once: " + (ok2 ? "right" : "WRONG: " + err.substr(0, 100)) + " (queries " + std::to_string(queriesOf(l1)) + ", then " + std::to_string(queriesOf(l2)) +
                      " as the buffers are made again, then " + std::to_string(queriesOf(l2b)) + ")" + "; with the memory back after 1.1 s: " + (ok3 ? "right, nvCOMP's" : "WRONG: " + err.substr(0, 120)));
                done(cx);
            }
            check(readNotes - notes0 == 1, "N1 the read's note said once in the process: " + std::to_string(readNotes - notes0) + " times");
            // N1s: the same with CPPTIFF_GPU_STRICT=1: fails saying why, nothing left running; a CPU read of the file works
            {
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs("1");
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                const uint8_t r1 = read(pV, o, ZV);
                const std::string e1 = err;
                unfill(blocks);
                strictAs(strictRun.c_str());
                void* b = readTiffParallelWrapperNoXYFlip(pV.c_str());
                const bool cpu = b && !std::memcmp(b, data.data(), ZV*slice);
                std::free(b);
                check(r1 && has(e1, "would be decoded on the host, since GPU memory is too short for nvCOMP's start on this GPU") &&
                      has(e1, "(CPPTIFF_GPU_STRICT)") && !has(e1, "its work may still") && !has(e1, "Not enough GPU memory") && cpu,
                      "N1s strict, a context's first zstd read with 40 MiB free fails: " + e1.substr(0, 220) + (cpu ? "; the CPU read works" : "; the CPU read FAILED"));
                done(cx);
            }
            // N1a: a caller that lends (keep false, no block), with the start's room but not the read's buffers beside it:
            // the sized error (its allocator can lend those buffers), not the CPU route
            {
                CUcontext cx = nullptr;
                ck(create(&cx, 0, dev), "cuCtxCreate");
                const CUdeviceptr o = alloc(bytes);
                // (nvCOMP's start, 16 MiB and 0.5 MiB a multiprocessor, as N10 sizes it, and 14 MiB: 70 MiB on a TITAN V)
                int smsA = 1;
                A->cuDeviceGetAttribute(&smsA, 16 /* multiprocessors */, dev);
                std::vector<CUdeviceptr> blocks = fillTo(16*MiB + (uint64_t)smsA*MiB/2 + 14*MiB);
                const uint64_t f = freeNow();
                GpuTiffScratch sc;
                err.clear();
                blank(o, bytes);
                const AllWorth aw;
                const uint8_t r1 = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err, &sc);
                line = lastLine();
                const std::string e1 = err;
                unfill(blocks);
                check(r1 && has(e1, "GPU: Not enough GPU memory for this read (") && has(e1, "MiB of it for nvCOMP's start on this GPU)") &&
                      !has(e1, "gives that back to the device") && !has(e1, "its work may still"),
                      "N1a a lending call's first zstd read with " + mib(f) + " free (the start's room, not its buffers'): " + (r1 ? e1.substr(0, 200) : std::string("it worked")));
                done(cx);
            }
            // N1b: a caller that lends (keep false, no block), 40 MiB free: the sized error with the give-back words, once;
            // the call again: right on the host; and in another new context while a slot is set aside in a third (a read
            // timed out behind a spinning kernel there): no words, the host at once
            {
                const char* const words = "; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: "
                                          "a caller whose allocator caches GPU memory gives that back to the device and calls once more (asked once "
                                          "for this GPU)";
                auto lread = [&](const std::string &pf, CUdeviceptr o){
                    GpuTiffScratch sc;
                    err.clear();
                    blank(o, ZV*slice);
                    const AllWorth aw;
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pf, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err, &sc);
                    line = lastLine();
                    return r;
                };
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                const uint8_t r1 = lread(pV, o);
                const std::string e1 = err;
                const uint8_t r2 = lread(pV, o);
                const bool ok2 = !r2 && right(o, ZV) && has(line, "nvCOMP's start short of GPU memory") && !byNvcomp();
                const std::string e2 = err;
                unfill(blocks);
                done(cx);
                check(r1 && has(e1, "GPU: Not enough GPU memory for this read (") && has(e1, words) && !has(e1, "its work may still") && ok2,
                      "N1b a lending call's first zstd read with 40 MiB free: " + (r1 ? "the sized error" + std::string(has(e1, words) ? " with" : " WITHOUT") +
                      " the give-back words" : std::string("it worked")) + "; the call again: " + (ok2 ? std::string("right, on the host") : "WRONG: " + e2.substr(0, 160)));
                // (a slot set aside in context cxA: a kernel there fills every multiprocessor for 8 s on a stream of its own,
                // hog, and a read on another stream of cxA times out (CPPTIFF_GPU_TIMEOUT=0.05) with its work queued behind
                // it. The read must not be on hog: the time limit does not count the wait behind the caller's own work on
                // the call's stream, so such a read would not time out until the kernel ends)
                static const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
                    " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
                    "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
                const char* const lostText = "the GPU is still running the work of an earlier call that timed out";
                CUcontext cxA = nullptr;
                CUdeviceptr oA = 0, srcA = 0;
                fresh(cxA, oA, srcA);
                CUmodule mod = nullptr;
                CUfunction spin = nullptr;
                CUstream hog = nullptr, own = nullptr;
                ck(A->cuModuleLoadDataEx(&mod, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
                ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
                ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
                ck(A->cuStreamCreate(&own, 1), "cuStreamCreate");
                int sms = 0;
                A->cuDeviceGetAttribute(&sms, 16 /* multiprocessors */, dev);
                const uint8_t rA0 = read(pV, oA, ZV);
                auto spinFor = [&](unsigned long long ns){
                    void* args[] = {&ns};
                    ck(A->cuLaunchKernel(spin, 32*(unsigned)std::max(sms, 1), 1, 1, 64, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel");
                };
                auto readA = [&](CUstream st){
                    ck(A->cuCtxSetCurrent(cxA), "cuCtxSetCurrent");
                    err.clear();
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pV, {}, (void*)(uintptr_t)oA}}, false, (void*)st, 8, err);
                    lastLine();
                    return r;
                };
                // (the timed-out read: an LZW file, decoded by the library's own kernels, queued without a wait; nvCOMP's
                // zstd decompression would wait for the kernel inside nvCOMP, outside the time limit)
                ck(A->cuCtxSetCurrent(cxA), "cuCtxSetCurrent");
                const CUdeviceptr oL = alloc(ZS*slice);
                auto readL = [&](){
                    ck(A->cuCtxSetCurrent(cxA), "cuCtxSetCurrent");
                    err.clear();
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pS[4], {}, (void*)(uintptr_t)oL}}, false, (void*)own, 8, err);
                    lastLine();
                    return r;
                };
                const uint8_t rL0 = readL();
                spinFor(12000000000ull);
                const auto tSpin = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                setenv("CPPTIFF_GPU_TIMEOUT", "0.05", 1);
                const auto tRead = std::chrono::steady_clock::now();
                const uint8_t rA = readL();
                const double readSecs = since(tRead);
                const std::string eA = err;
                unsetenv("CPPTIFF_GPU_TIMEOUT");
                // (the premise, checked: a read in cxA now fails at once with the lost-work text)
                const uint8_t pre = readA(own);
                const bool preLost = pre && has(err, lostText);
                // (N9's set-aside case: a lending call's setup short of GPU memory in another new context, while that work
                // is pending: the setup's error without the give-back words)
                std::vector<CUcontext> later;
                auto setupIn = [&](bool second){
                    CUcontext cxC = nullptr;
                    CUdeviceptr oC = 0, srcC = 0;
                    fresh(cxC, oC, srcC, second);
                    hooks("setupoom:0");
                    const uint8_t rC = lread(pV, oC);
                    const std::string eC = err;
                    hooks("");
                    // (while the work is pending, the context kept to after it: destroying a context, and the frees of
                    // gpuReleaseTiffBuffers, wait for that kernel)
                    if(second){ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); later.push_back(cxC); }
                    else done(cxC);
                    return std::make_pair(rC, eC);
                };
                // (N1b's: in another new context, a lending call's first zstd read with 40 MiB free)
                auto startIn = [&](bool second){
                    CUcontext cxB = nullptr;
                    CUdeviceptr oB = 0, srcB = 0;
                    fresh(cxB, oB, srcB, second);
                    std::vector<CUdeviceptr> blocksB = fillTo(40*MiB);
                    const uint8_t rB = lread(pV, oB);
                    const std::string eB = err;
                    const bool host = !rB && right(oB, ZV) && has(line, "nvCOMP's start short of GPU memory") && !byNvcomp();
                    unfill(blocksB);
                    if(second){ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); later.push_back(cxB); }
                    else done(cxB);
                    return std::make_tuple(rB, eB, host);
                };
                // (the cases run on the second GPU: any GPU work of another context on this one waits for the kernel,
                // which holds every multiprocessor, so there they could only run once the work has ended)
                const auto sC = haveSecond ? setupIn(true) : std::make_pair((uint8_t)0, std::string());
                const auto sB = haveSecond ? startIn(true) : std::make_tuple((uint8_t)0, std::string(), false);
                // (the premise again, after the cases: the work still pending, else the kernel was too short for them)
                const double casesEnd = since(tSpin);
                const uint8_t post = readA(own);
                const bool postLost = post && has(err, lostText);
                const std::string postErr = err;
                // (the kernel ended and the read's work after it: the guard opens again without anything touching cxA
                // first; then cxA reads again)
                ck(A->cuCtxSetCurrent(cxA), "cuCtxSetCurrent");
                ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
                ck(A->cuStreamSynchronize(own), "cuStreamSynchronize");
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                for(CUcontext cx : later) done(cx);
                const auto aC = setupIn(false);
                const auto aB = startIn(false);
                const uint8_t rA2 = readA(own);
                // (the clock rule: a read on the kernel's own stream with a limit of 1 us returns no sooner than the
                // kernel's end, 2 s later)
                spinFor(2000000000ull);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                setenv("CPPTIFF_GPU_TIMEOUT", "0.000001", 1);
                const auto tHog = std::chrono::steady_clock::now();
                readA(hog);
                const double hogSecs = since(tHog);
                unsetenv("CPPTIFF_GPU_TIMEOUT");
                ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
                ck(A->cuStreamSynchronize(own), "cuStreamSynchronize");
                // (the streams and the module go with the context)
                done(cxA);
                strictAs(strictRun.c_str());
                const bool setAside = !rA0 && !rL0 && rA && has(eA, "its work may still write into out");
                const std::string why = !setAside ? "the read did NOT time out: " + eA.substr(0, 80)
                                      : !preLost ? "the premise does NOT hold: a read in cxA did not fail with the lost-work text"
                                      : !postLost ? "the set-aside work ended during the cases (the kernel too short?; the read timed out after " +
                                                    secs(readSecs) + "): " + secs(casesEnd) +
                                                    " into the kernel's 12 s, a read there " + (post ? "failed: " + postErr.substr(0, 100) : std::string("worked")) : "";
                if(!haveSecond) note("N9 and N1b beside set-aside work not run: they need a second GPU (on this one another context's GPU work "
                                     "waits for the kernel that holds the set-aside work)");
                else check(why.empty() && sC.first && has(sC.second, "for its setup") && !has(sC.second, "gives that back to the device"),
                      "N9 a lending call's setup short of GPU memory while a slot is set aside in another context: " +
                      (why.empty() ? sC.second.substr(0, 120) + (has(sC.second, "gives that back") ? " WITH the give-back words" : " (no give-back words)") : why));
                if(haveSecond) check(why.empty() && std::get<2>(sB) && !has(std::get<1>(sB), "gives that back"),
                      "N1b with a slot set aside in another context: a lending call's first zstd read in a new context with 40 MiB free: " +
                      (why.empty() ? (std::get<2>(sB) ? std::string("right, on the host at once, no words") : "WRONG: " + std::get<1>(sB).substr(0, 200)) : why));
                check(aC.first && has(aC.second, "gives that back to the device") && std::get<0>(aB) && has(std::get<1>(aB), "gives that back to the device") && !rA2,
                      "N1b/N9 once that work has ended, nothing touching that context first: the setup's words " +
                      std::string(has(aC.second, "gives that back") ? "said" : "NOT said") + ", the start's words " +
                      (has(std::get<1>(aB), "gives that back") ? "said" : "NOT said") + "; then the context reads again: " + (rA2 ? "NO: " + err.substr(0, 100) : std::string("yes")));
                check(hogSecs > 1.5, "N1b the clock rule: a read on the kernel's own stream with a limit of 1 us returned after " + secs(hogSecs) +
                      " (the kernel's 2 s), not before the caller's own work on its stream was done");
            }
            // N1k: the same with a scratch with keep true and no block (a small call's): the sized error with the
            // give-back words, once; the call again: right on the host
            {
                const char* const words = "; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: "
                                          "a caller whose allocator caches GPU memory gives that back to the device and calls once more (asked once "
                                          "for this GPU)";
                auto kread = [&](CUdeviceptr o){
                    GpuTiffScratch sc;
                    sc.keep = true;
                    err.clear();
                    blank(o, ZV*slice);
                    const AllWorth aw;
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pV, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err, &sc);
                    line = lastLine();
                    return r;
                };
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                const uint8_t r1 = kread(o);
                const std::string e1 = err;
                const uint8_t r2 = kread(o);
                const bool ok2 = !r2 && right(o, ZV) && has(line, "nvCOMP's start short of GPU memory") && !byNvcomp();
                const std::string e2 = err;
                unfill(blocks);
                done(cx);
                check(r1 && has(e1, "GPU: Not enough GPU memory for this read (") && has(e1, words) && ok2,
                      "N1k a small call's (keep true) first zstd read with 40 MiB free: " + (r1 ? "the sized error" + std::string(has(e1, words) ? " with" : " WITHOUT") +
                      " the give-back words" : std::string("it worked")) + "; the call again: " + (ok2 ? std::string("right, on the host") : "WRONG: " + e2.substr(0, 160)));
            }
            // N9: a setup short of GPU memory (CPPTIFF_GPU_TEST_FAIL=setupoom:0: every step of a new context's slot setup
            // taken as short) of a call lent memory (a scratch with keep false, and one with keep true): the setup's error
            // with the give-back words, once a second (the next call at once: without them; 1.1 s later: with them); a call
            // with no scratch: without them (the case beside set-aside work is in N1b's)
            {
                const char* const setupWords = "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and "
                                               "calls once more (asked at most once a second for this GPU)";
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                hooks("setupoom:0");
                std::string e[5];
                uint8_t r[5];
                for(int i = 0; i < 5; i++){
                    // (a second apart from the call before it: but the second call, made at once)
                    if(i >= 2) std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                    GpuTiffScratch sc;
                    sc.keep = i == 3;
                    err.clear();
                    r[i] = gpuReadTiff({GpuTiffRead{pV, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err, i == 4 ? nullptr : &sc);
                    lastLine();
                    e[i] = err;
                }
                hooks("");
                done(cx);
                bool allSetup = true;
                for(int i = 0; i < 5; i++) allSetup = allSetup && r[i] && has(e[i], "for its setup");
                check(allSetup && has(e[0], setupWords) && !has(e[1], "gives that back") && has(e[2], setupWords) && has(e[3], "gives that back") &&
                      !has(e[4], "gives that back"),
                      "N9 a lending call's setup short of GPU memory: the words " + std::string(has(e[0], "gives that back") ? "said" : "NOT said") +
                      "; at once again: " + (has(e[1], "gives that back") ? "said AGAIN" : "not said") + "; 1.1 s later: " +
                      (has(e[2], "gives that back") ? "said" : "NOT said") + "; keep true, a second later: " + (has(e[3], "gives that back") ? "said" : "NOT said") +
                      "; no scratch, a second later: " + (has(e[4], "gives that back") ? "said" : "not said") + " (" + e[0].substr(0, 120) + ")");
            }
            // N10: the device filled to nvCOMP's start + 44 MiB, a context's first zstd read whose one strip (64 MiB
            // decoded) needs more than 44 MiB of buffers, the start alone having room: not strict, right on the host, the
            // reason naming the combined need (its free figure below it), and a read of 4 MiB made at once is nvCOMP's (the
            // short second not started); strict: the sized error ("Not enough GPU memory for this read")
            {
                const std::string pB = dir + "/gm_onestrip.tif";
                const uint64_t BW = 4096, BH = 8192, BB = BW*BH*2;
                bool madeB = false;
                if(TIFF* tif = TIFFOpen(pB.c_str(), "w8")){
                    madeB = TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)BW) && TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)BH) &&
                            TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16) && TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                            TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) && TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
                            TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) && TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ZSTD) &&
                            TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)BH);
                    std::vector<uint16_t> one(data.begin(), data.begin() + BW*BH);
                    madeB = madeB && TIFFWriteEncodedStrip(tif, 0, one.data(), (tmsize_t)BB) >= 0 && TIFFWriteDirectory(tif);
                    TIFFClose(tif);
                }
                int smsHere = 1;
                A->cuDeviceGetAttribute(&smsHere, 16 /* multiprocessors */, dev);
                const uint64_t start = 16*MiB + (uint64_t)smsHere*MiB/2;
                if(!madeB) note("N10 not run: the one-strip file could not be written");
                else for(const char* st : {"", "1"}){
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const CUdeviceptr oB = alloc(BB);
                    strictAs(st);
                    const int notes0 = readNotes;
                    std::vector<CUdeviceptr> blocks = fillTo(start + 44*MiB);
                    const uint64_t f = freeNow();
                    err.clear();
                    blank(oB, BB);
                    const uint8_t r1 = gpuReadTiff({GpuTiffRead{pB, {}, (void*)(uintptr_t)oB}}, false, nullptr, 8, err);
                    const std::string l1 = lastLine(), e1 = err;
                    const bool right1 = !r1 && right(oB, BB/slice);
                    gpuReleaseTiffBuffers();
                    const uint8_t r2 = read(pV, o, ZV);
                    const bool nv2 = !r2 && right(o, ZV) && byNvcomp();
                    unfill(blocks);
                    strictAs(strictRun.c_str());
                    done(cx);
                    if(!*st)
                        check(right1 && has(l1, "nvCOMP's start short of GPU memory: its strips decoded on the host") && readNotes - notes0 <= 1 && nv2,
                              "N10 a first zstd read of one 64 MiB strip with " + mib(f) + " free (the start alone has room): " +
                              (r1 ? "FAILED: " + e1.substr(0, 160) : right1 ? std::string("right on the host") : "WRONG") + "; a 4 MiB read at once: " +
                              (nv2 ? "nvCOMP's (no short second)" : "NOT nvCOMP's: " + err.substr(0, 120) + line.substr(0, 100)));
                    else
                        check(r1 && has(e1, "GPU: Not enough GPU memory for this read (") && !has(e1, "(CPPTIFF_GPU_STRICT)"),
                              "N10 strict, the same read short for its buffers too: the sized error: " + e1.substr(0, 160));
                }
                std::remove(pB.c_str());
            }
            // N11: CPPTIFF_GPU_TEST_FAIL=startlost:0, the codec found failed to start after the guard (as the call
            // that waited there while another's start failed): a read is right with its strips decoded on the host, a zstd
            // write's file is right with "zstd on the host"; with CPPTIFF_GPU_STRICT=1 both fail naming nvCOMP's start
            for(const char* st : {"", "1"}){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(st);
                hooks("startlost:0");
                const uint8_t rr = read(pV, o, ZV);
                const std::string er = err, lr = line;
                const bool readOk = !rr && right(o, ZV) && !byNvcomp() && has(lr, "MB decoded on the host") && !has(lr, " 0.0 MB decoded on the host");
                err.clear();
                const uint8_t rw = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                const std::string ew = err, lw = lastLine();
                bool wroteOk = false;
                if(!rw){
                    void* b = readTiffParallelWrapperNoXYFlip(pVw.c_str());
                    wroteOk = b && !std::memcmp(b, data.data(), ZV*slice) && has(lw, "zstd on the host");
                    std::free(b);
                }
                hooks("");
                strictAs(strictRun.c_str());
                done(cx);
                if(!*st)
                    check(readOk && wroteOk, "N11 a codec's start found failed after the guard: the read " +
                          (readOk ? std::string("right on the host") : "NOT on the host or wrong: " + er.substr(0, 100) + lr.substr(0, 120)) + "; the write " +
                          (wroteOk ? std::string("right, zstd on the host") : "NOT on the host or wrong: " + ew.substr(0, 100) + lw.substr(0, 120)));
                else
                    check(rr && has(er, "(CPPTIFF_GPU_STRICT)") && has(er, "could not start") && rw && has(ew, "CPPTIFF_GPU_STRICT is set") && has(ew, "could not start"),
                          "N11 strict, the same: the read fails (" + er.substr(0, 120) + "), the write fails (" + ew.substr(0, 120) + ")");
            }
            // N13: the same with no start reserve held (CPPTIFF_GPU_TEST_FAIL=nvstart:0,startlost:0: the
            // reserve off, the codec then found failed to start): the read and the write still go to the host
            {
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                hooks("nvstart:0,startlost:0");
                const uint8_t rr = read(pV, o, ZV);
                const std::string er = err, lr = line;
                const bool readOk = !rr && right(o, ZV) && !byNvcomp() && has(lr, "MB decoded on the host") && !has(lr, " 0.0 MB decoded on the host");
                err.clear();
                const uint8_t rw = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                const std::string ew = err, lw = lastLine();
                bool wroteOk = false;
                if(!rw){
                    void* b = readTiffParallelWrapperNoXYFlip(pVw.c_str());
                    wroteOk = b && !std::memcmp(b, data.data(), ZV*slice) && has(lw, "zstd on the host");
                    std::free(b);
                }
                hooks("");
                strictAs(strictRun.c_str());
                done(cx);
                check(readOk && wroteOk, "N13 a codec found failed to start with no start reserve held: the read " +
                      (readOk ? std::string("right on the host") : "NOT on the host or wrong: " + er.substr(0, 100) + lr.substr(0, 120)) + "; the write " +
                      (wroteOk ? std::string("right, zstd on the host") : "NOT on the host or wrong: " + ew.substr(0, 100) + lw.substr(0, 120)));
            }
            // N12: CPPTIFF_GPU_TEST_FAIL=startgap:0, the write's look under the guard finding 1 MiB free: the write is
            // right with "zstd on the host", nvCOMP's compressor not tried, and the next write, 1.1 s later without the hook,
            // compresses on the GPU. nvCOMP 6 only: nvCOMP 5's compressor starts at the first compression, not at the sizing
            // that look guards (see gpuwritetiff.cpp)
            std::string nvVer, nvWhy;
            if(!gpuTiffNvcompVersion(nvVer, nvWhy) || nvVer.rfind("5.", 0) == 0) note("N12 not run: nvCOMP " + nvVer + " (6 only: its sizing is its start)");
            else{
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                hooks("startgap:0");
                err.clear();
                const uint8_t w1 = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                const std::string e1 = err, l1 = lastLine();
                bool ok1 = false;
                if(!w1){
                    void* b = readTiffParallelWrapperNoXYFlip(pVw.c_str());
                    ok1 = b && !std::memcmp(b, data.data(), ZV*slice) && has(l1, "zstd on the host");
                    std::free(b);
                }
                hooks("");
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                err.clear();
                const uint8_t w2 = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                const std::string l2 = lastLine();
                const bool ok2 = !w2 && has(l2, "zstd on the GPU");
                strictAs(strictRun.c_str());
                done(cx);
                check(ok1 && ok2, "N12 the write's reserve gone after the guard (1 MiB seen): " +
                      (ok1 ? std::string("right, zstd on the host") : "NOT on the host or wrong: " + e1.substr(0, 100) + l1.substr(0, 120)) +
                      "; 1.1 s later: " + (ok2 ? std::string("zstd on the GPU") : "NOT on the GPU: " + err.substr(0, 100) + l2.substr(0, 120)));
            }
            // N7: a batch of an LZW file and a zstd file as a context's first zstd read, 40 MiB free: right, the LZW file's
            // parts on the GPU and the zstd file's strips on the host
            {
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                const CUdeviceptr oL = alloc(ZS*slice);
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                err.clear();
                blank(o, ZV*slice);
                blank(oL, ZS*slice);
                const uint8_t r1 = gpuReadTiff({GpuTiffRead{pS[4], {}, (void*)(uintptr_t)oL}, GpuTiffRead{pV, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err);
                line = lastLine();
                unfill(blocks);
                double lzwMB = 0;
                const size_t at = line.find(" MB for the GPU's LZW decoder");
                if(at != std::string::npos){ size_t b0 = line.rfind(", ", at); lzwMB = std::atof(line.c_str() + b0 + 2); }
                bool rightL = false;
                {
                    std::vector<uint8_t> bl(ZS*slice);
                    ck(A->cuMemcpyDtoHAsync(bl.data(), oL, ZS*slice, nullptr), "cuMemcpyDtoHAsync");
                    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    rightL = !std::memcmp(bl.data(), data.data() + 4*ZS*X*Y, ZS*slice);
                }
                strictAs(strictRun.c_str());
                check(!r1 && rightL && right(o, ZV) && lzwMB > 0 && has(line, "nvCOMP's start short of GPU memory"),
                      "N7 a batch of an LZW file and a zstd file, the context's first zstd read, 40 MiB free: " +
                      (r1 ? err.substr(0, 160) : std::string("values ") + (rightL && right(o, ZV) ? "right" : "WRONG") + ", " +
                       std::to_string(lzwMB) + " MB for the GPU's LZW decoder; " + line.substr(0, 0)) + (has(line, "nvCOMP's start short") ? "zstd on the host" : "zstd NOT on the host"));
                done(cx);
            }
            // N2
            for(const char* st : {"", "1"}){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(st);
                hooks("nvstart:0");
                // (40 MiB free: room for the read's buffers and its setup, not for nvCOMP's start, which takes 2 MiB and
                // 0.445 MiB a multiprocessor beside them)
                std::vector<CUdeviceptr> blocks = fillTo(40*MiB);
                const uint64_t f2 = freeNow();
                const uint8_t r1 = read(pV, o, ZV);
                const std::string e1 = err;
                const bool host1 = !r1 && right(o, ZV) && !byNvcomp();
                hooks("");
                unfill(blocks);
                strictAs(nullptr);
                const uint8_t r2 = read(pV, o, ZV);
                const bool ok2 = !r2 && right(o, ZV) && !byNvcomp();
                const std::string e2 = err;
                strictAs("1");
                const uint8_t r3 = read(pV, o, ZV);
                const std::string e3 = err;
                strictAs(strictRun.c_str());
                // (the primary context's decompressor is as it was)
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                const uint8_t r4 = read(pS[0], outS[0], ZS);
                const bool ok4 = !r4 && right(outS[0], ZS) && byNvcomp();
                ck(A->cuCtxSetCurrent(cx), "cuCtxSetCurrent");
                if(!*st) check(host1, "N2 the reserve off, a context's first zstd read with " + mib(f2) + " free, nvCOMP's start failing: " +
                               (r1 ? "FAILED: " + e1.substr(0, 150) : host1 ? std::string("right, decoded on the host") : std::string("WRONG, or nvCOMP's")));
                else check(r1 && has(e1, "nvCOMP's zstd decompressor could not start on this GPU (status 1000 at its first use there, ") && has(e1, cannot) &&
                           e1.rfind("GPU: ", 0) == 0 && !has(e1, "its work may still"),
                           "N2 strict, the same: " + (r1 ? e1.substr(0, 150) : std::string("it worked")));
                check(ok2, "N2 with the memory back a zstd read there is right, decoded on the host" + (r2 ? ": " + e2.substr(0, 160) : ok2 ? std::string() : std::string(": not right, or nvCOMP's")));
                check(r3 && has(e3, "its zstd decompressor could not start on this GPU (status 1000 at its first use there") && has(e3, "(CPPTIFF_GPU_STRICT)"),
                      "N2 with CPPTIFF_GPU_STRICT=1 it fails saying why: " + (r3 ? e3.substr(0, 170) : std::string("it worked")));
                check(ok4, "N2 the primary context's zstd reads are nvCOMP's as before" + (r4 ? ": " + err.substr(0, 160) : std::string()));
                done(cx);
            }
            // N3
            if(nvWrite){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                auto writeV = [&](){
                    err.clear();
                    const uint8_t r = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                    line = lastLine();
                    return r;
                };
                auto backV = [&](){
                    void* b = readTiffParallelWrapperNoXYFlip(pVw.c_str());
                    const bool same = b && !std::memcmp(b, data.data(), ZV*slice);
                    std::free(b);
                    return same;
                };
                // (6 MiB left that can be allocated: a write in a new context that goes to the host takes 4 MiB of a B200's
                // memory in steps of 2 MiB (with 4 left, 4.56, 2.56 and 0.56 MiB free), 2 of an A100's, and fails for its
                // setup on a B200 with 2 left; less than the library asks for before the compressor's start, 2 MiB and 0.445
                // MiB a multiprocessor: 37 MiB or more with the 80 or more multiprocessors of the GPUs tried)
                std::vector<CUdeviceptr> blocks = fillLeaving(6*MiB);
                const uint64_t f = freeNow();
                const uint8_t r1 = writeV();
                const std::string e1 = err;
                const bool ok1 = !r1 && backV() && has(line, "zstd on the host");
                const unsigned long long q1 = queriesOf(line);
                // (N3b: a second zstd write within the second: short without asking the driver for the start, on the host)
                const uint8_t r1b = writeV();
                const bool ok1b = !r1b && backV() && has(line, "zstd on the host");
                const unsigned long long q1b = queriesOf(line);
                unfill(blocks);
                // (the second over: the start is tried again)
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                const uint8_t r2 = writeV();
                const bool ok2 = !r2 && backV() && has(line, "zstd on the GPU");
                strictAs(strictRun.c_str());
                check(ok1, "N3 a context's first zstd write with " + mib(f) + " free: " + (r1 ? e1.substr(0, 160) : ok1 ? std::string("compressed on the host, the file right") : std::string("not on the host, or the file wrong")));
                check(ok1b, "N3b a second zstd write within the second: " + std::string(ok1b ? "compressed on the host, the file right" : "WRONG: " + err.substr(0, 160)) +
                      " (free-memory queries " + std::to_string(q1) + " then " + std::to_string(q1b) + ")");
                check(ok2, "N3 with the memory back a zstd write there is nvCOMP's" + (r2 ? ": " + err.substr(0, 160) : ok2 ? std::string(", the file right") : std::string(": not nvCOMP's, or the file wrong")));
                done(cx);
            }
            // N4
            const std::string pD = dir + "/gm_nvd.tif";
            bool madeD = false;
            if(TIFF* tif = TIFFOpen(pD.c_str(), "w8l")){
                madeD = true;
                for(uint64_t z = 0; z < ZV && madeD; z++){
                    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)X);
                    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)Y);
                    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
                    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
                    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
                    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
                    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
                    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
                    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 64);
                    const uint8_t* sl = reinterpret_cast<const uint8_t*>(data.data()) + z*slice;
                    for(uint64_t s0 = 0; s0 < Y/64 && madeD; s0++)
                        madeD = TIFFWriteEncodedStrip(tif, (uint32_t)s0, (void*)(sl + s0*64*X*2), (tmsize_t)(64*X*2)) >= 0;
                    madeD = madeD && TIFFWriteDirectory(tif);
                }
                TIFFClose(tif);
            }
            if(!madeD) note("N4 not run: the deflate file could not be written");
            else{
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                std::vector<CUdeviceptr> blocks = fillTo(48*MiB);
                const uint64_t f = freeNow();
                const uint8_t r1 = read(pD, o, ZV);
                const std::string e1 = err;
                const bool ok1 = !r1 && right(o, ZV) && byNvcomp();
                unfill(blocks);
                strictAs(strictRun.c_str());
                check(ok1, "N4 a context's first deflate read with " + mib(f) + " free is right and nvCOMP's" +
                      (r1 ? ": " + e1.substr(0, 160) : ok1 ? std::string() : std::string(": not right, or not nvCOMP's")));
                done(cx);
            }
            // N8: a deflate file's first read in a context with 8 MiB free (the context set up and zstd's decompressor
            // started first, by a zstd read at ease, whose buffers are then freed, so that making room frees nothing):
            // right, decoded on the host
            if(madeD){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                const uint8_t r0 = read(pV, o, ZV);
                gpuReleaseTiffBuffers();
                std::vector<CUdeviceptr> blocks = fillLeaving(8*MiB);
                const uint64_t f = freeNow();
                const uint8_t r1 = read(pD, o, ZV);
                const std::string e1 = err, l1 = line;
                const bool ok1 = !r0 && !r1 && right(o, ZV) && has(l1, "nvCOMP's start short of GPU memory");
                unfill(blocks);
                strictAs(strictRun.c_str());
                // (the start is short below 16 MiB as the driver reports them: some A100s report 8 to 10 MiB that no allocation
                // gets, and with the 8 left here the read is not short then)
                if(f >= 16*MiB) note("N8 not run: the driver reports " + mib(f) + " free where 8 MiB can be allocated");
                else check(ok1, "N8 a context's first deflate read with " + mib(f) + " free: " + (r1 ? e1.substr(0, 160) : ok1 ? std::string("right, decoded on the host") :
                      "not right, or not on the host: " + l1.substr(0, 120)));
                done(cx);
            }
            std::remove(pD.c_str());
            // N5
            if(nvWrite){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs(nullptr);
                auto writeV = [&](){
                    err.clear();
                    const uint8_t r = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                    line = lastLine();
                    return r;
                };
                hooks("nvstart:0");
                // (2 MiB left that can be allocated, room for the write's own buffers and not for the compressor's start;
                // the free figure the driver reports is more by what it cannot hand out: about 0.3-2.3 MiB on a TITAN V
                // and up to 4 MiB on an A100. Where the write's setup does not fit there, as on a B200, once more in a new
                // context with 4 MiB: not with more at first, since the start itself takes little: with 6 MiB left it went
                // through on an A100, and the last check below then fails)
                std::vector<CUdeviceptr> blocks = fillLeaving(2*MiB);
                uint64_t f = freeNow();
                uint8_t r1 = writeV();
                if(r1 && has(err, "for its setup)")){
                    unfill(blocks);
                    done(cx);
                    fresh(cx, o, src);
                    blocks = fillLeaving(4*MiB);
                    f = freeNow();
                    r1 = writeV();
                }
                const std::string e1 = err;
                hooks("");
                unfill(blocks);
                void* b1 = r1 ? nullptr : readTiffParallelWrapperNoXYFlip(pVw.c_str());
                const bool ok1 = !r1 && b1 && !std::memcmp(b1, data.data(), ZV*slice) && has(line, "zstd on the host");
                std::free(b1);
                // (the primary context's decompressor, started before: nvCOMP's next call after the failed start)
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                const uint8_t r2 = read(pS[0], outS[0], ZS);
                const std::string e2 = err;
                const bool ok2 = !r2 && right(outS[0], ZS) && byNvcomp();
                ck(A->cuCtxSetCurrent(cx), "cuCtxSetCurrent");
                const uint8_t r3 = writeV();
                void* b = r3 ? nullptr : readTiffParallelWrapperNoXYFlip(pVw.c_str());
                const bool ok3 = !r3 && b && !std::memcmp(b, data.data(), ZV*slice) && has(line, "zstd on the host");
                std::free(b);
                strictAs(strictRun.c_str());
                check(ok1, "N5 the reserve off, a context's first zstd write with " + mib(f) + " free, the compressor's start failing: " +
                      (r1 ? "FAILED: " + e1.substr(0, 160) : ok1 ? std::string("on the host, the file right") : std::string("WRONG")));
                check(ok2, "N5 a zstd read in the primary context right after is right and nvCOMP's" + (r2 ? ": " + e2.substr(0, 160) : ok2 ? std::string() : std::string(": not right, or not nvCOMP's")));
                check(ok3, "N5 a later zstd write in that context is compressed on the host, the file right" + (r3 ? ": " + err.substr(0, 160) : ok3 ? std::string() : has(line, "zstd on the GPU") ? std::string(": on the GPU, so the start did not fail with " + mib(f) + " free") : std::string(": the file wrong")));
                done(cx);
            }
            // N6
            if(nvWrite){
                CUcontext cx = nullptr;
                CUdeviceptr o = 0, src = 0;
                fresh(cx, o, src);
                strictAs("1");
                std::remove(pVw.c_str());
                auto writeV = [&](){
                    err.clear();
                    const uint8_t r = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                    line = lastLine();
                    return r;
                };
                // (2 MiB left that can be allocated, as in N5)
                std::vector<CUdeviceptr> blocks = fillLeaving(2*MiB);
                const uint64_t f = freeNow();
                const uint8_t r1 = writeV();
                const std::string e1 = err;
                struct stat st;
                const bool untouched = stat(pVw.c_str(), &st) != 0;
                unfill(blocks);
                const uint8_t r2 = writeV();
                void* b = r2 ? nullptr : readTiffParallelWrapperNoXYFlip(pVw.c_str());
                const bool ok2 = !r2 && b && !std::memcmp(b, data.data(), ZV*slice) && has(line, "zstd on the GPU");
                std::free(b);
                strictAs(strictRun.c_str());
                check(r1 && has(e1, "Not enough GPU memory for this write (") && has(e1, " MiB of it for nvCOMP's start on this GPU), ") &&
                      !has(e1, "for its smallest part") && has(e1, strictWords) && !has(e1, "its work may still") && untouched,
                      "N6 with CPPTIFF_GPU_STRICT=1 a context's first zstd write with " + mib(f) + " free fails, naming nvCOMP's start, the file not made: " +
                      (r1 ? e1.substr(0, 170) : std::string("it worked")));
                check(ok2, "N6 with the memory back the strict write is nvCOMP's" + (r2 ? ": " + err.substr(0, 160) : ok2 ? std::string(", the file right") : std::string(": not nvCOMP's, or the file wrong")));
                done(cx);
            }
            // N14 to N17: the room of nvCOMP's start and of the kernels (Ctx::roomM in src/gpu/gpucommon.h)
            {
                int smsN = 1;
                A->cuDeviceGetAttribute(&smsN, 16 /* multiprocessors */, dev);
                const uint64_t startN = 16*MiB + (uint64_t)smsN*MiB/2;
                strictAs(nullptr);
                // (32 MiB files of deflate strips, the slices of pS[0] to pS[3])
                std::vector<std::string> pDs;
                bool madeDs = true;
                for(int i = 0; i < 4; i++){
                    pDs.push_back(dir + "/gm_defl" + std::to_string(i) + ".tif");
                    TIFF* tif = TIFFOpen(pDs.back().c_str(), "w");
                    for(uint64_t z = 0; tif && z < ZS && madeDs; z++){
                        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)X);
                        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)Y);
                        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
                        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
                        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
                        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
                        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
                        TIFFSetField(tif, TIFFTAG_ZIPQUALITY, 1);
                        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)(Y/16));
                        const uint64_t strip = X*(Y/16)*2;
                        for(uint32_t k = 0; k < 16 && madeDs; k++){
                            std::vector<uint8_t> one((const uint8_t*)(data.data() + ((uint64_t)i*ZS + z)*X*Y) + k*strip, (const uint8_t*)(data.data() + ((uint64_t)i*ZS + z)*X*Y) + (k + 1)*strip);
                            madeDs = TIFFWriteEncodedStrip(tif, k, one.data(), (tmsize_t)strip) >= 0;
                        }
                        madeDs = madeDs && TIFFWriteDirectory(tif);
                    }
                    if(tif) TIFFClose(tif);
                    else madeDs = false;
                }
                if(!madeDs) note("N14 without its deflate files: they could not be written");
                // (n reads at once in the current context cx, each of pS[i % 4] (32 MiB of zstd) into os[i], with deflate every
                // other one of a deflate file and of an LZW file (pS[4] to pS[7]), these 60 ms later; how many failed,
                // and how many were wrong; the first error. blanked: the outputs were blanked before, as the driver's memset
                // is a kernel too, which takes the kernels' memory back)
                auto burst = [&](CUcontext cx, const std::vector<CUdeviceptr> &os, std::string &e, int &wrong, bool blanked = false,
                                 bool deflate = false){
                    std::vector<std::string> es(os.size());
                    std::vector<uint8_t> rs(os.size(), 0);
                    std::atomic<int> ready{0};
                    std::vector<std::thread> th;
                    if(!blanked) for(const CUdeviceptr p : os) blank(p, ZS*slice);
                    for(size_t i = 0; i < os.size(); i++) th.emplace_back([&, i](){
                        A->cuCtxSetCurrent(cx);
                        ready++;
                        while(ready.load() < (int)os.size()) std::this_thread::yield();
                        if(deflate && i % 2) std::this_thread::sleep_for(std::chrono::milliseconds(60));
                        rs[i] = gpuReadTiff({GpuTiffRead{!deflate ? pS[i % 4] : i % 2 ? pS[4 + i % 4] : pDs[i % 4], {}, (void*)(uintptr_t)os[i]}}, false, nullptr, 4, es[i]);
                    });
                    for(auto &t : th) t.join();
                    lastLine();
                    int failed = 0;
                    wrong = 0;
                    for(size_t i = 0; i < os.size(); i++){
                        if(rs[i]){ failed++; if(e.empty()) e = es[i]; }
                        else wrong += !right(os[i], ZS, ((deflate && i % 2 ? 4 : 0) + i % 4)*ZS);
                    }
                    return failed;
                };
                auto outputs = [&](size_t n){ std::vector<CUdeviceptr> os; for(size_t i = 0; i < n; i++) os.push_back(alloc(ZS*slice)); return os; };
                // N14
                {
                    int failed = 0, wrong = 0, contexts = 0, later = 0;
                    std::string e;
                    for(int round = 0; round < 12; round++){
                        CUcontext cx = nullptr;
                        CUdeviceptr o = 0, src = 0;
                        fresh(cx, o, src);
                        const std::vector<CUdeviceptr> os = outputs(8);
                        const bool deflate = madeDs && round % 3 == 2;
                        std::vector<CUdeviceptr> blocks = fillTo(deflate ? (180 + 40*(uint64_t)(round/3))*MiB : startN + (180 + 60*(uint64_t)(round % 3))*MiB);
                        std::atomic<bool> stop{deflate || round % 2 == 0};
                        std::thread thief([&](){
                            A->cuCtxSetCurrent(cx);
                            for(int i = 0; !stop.load(); i++){
                                CUdeviceptr p = 0;
                                const bool took = A->cuMemAlloc(&p, 32*MiB) == 0;
                                std::this_thread::sleep_for(std::chrono::milliseconds(2 + (i*7) % 13));
                                if(took) A->cuMemFree(p);
                                std::this_thread::sleep_for(std::chrono::milliseconds(1 + (i*5) % 7));
                            }
                        });
                        int w = 0;
                        hooks("startslow:0");
                        const int f = burst(cx, os, e, w, false, deflate);
                        hooks("");
                        stop = true;
                        thief.join();
                        failed += f;
                        wrong += w;
                        contexts += f > 0;
                        unfill(blocks);
                        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                        const uint8_t r = deflate ? read(pDs[0], os[0], ZS) : read(pV, o, ZV);
                        later += !r && (deflate ? right(os[0], ZS) : right(o, ZV)) && byNvcomp();
                        done(cx);
                    }
                    check(!failed && !wrong, "N14 the first eight reads at once of 12 new contexts, memory short: " + std::to_string(failed) + " of 96 failed, in " +
                          std::to_string(contexts) + " contexts, " + std::to_string(wrong) + " wrong" + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                    check(later == 12, "N14 a second later, with memory free, nvCOMP decodes in " + std::to_string(later) + " of the 12");
                }
                // N21 (a context's first read and first write with less free than the library's own setup takes: the setup's sized
                // error, with the give-back words for a caller that lends, and the read made at once after the memory is
                // back is right: a setup that found no room was kept as failed for 3 s)
                for(const bool lends : {false, true}){
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const std::vector<CUdeviceptr> os = outputs(1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(lends ? 1100 : 0));
                    // (the driver keeps some of a freed block for the context: filled with blocks of the size its small
                    // allocations take, until one of 256 bytes is refused)
                    std::vector<CUdeviceptr> blocks = fillTo(0);
                    for(CUdeviceptr p = 0; blocks.size() < 200000 && !A->cuMemAlloc(&p, 256); ) blocks.push_back(p);
                    if(blocks.size() >= 200000){
                        note("N21 not run: 200,000 allocations of 256 bytes did not fill the GPU");
                        unfill(blocks);
                        done(cx);
                        continue;
                    }
                    GpuTiffScratch sc;
                    std::string er, ew, e2;
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pS[4], {}, (void*)(uintptr_t)os[0]}}, false, nullptr, 4, er, lends ? &sc : nullptr);
                    const uint8_t w = gpuWriteTiff((dir + "/gm_n21.tif").c_str(), (const void*)(uintptr_t)src, X, Y, 4, 16, 1, 1, "lzw", "w", false, 0, nullptr, 4, ew);
                    unfill(blocks);
                    const uint8_t r2 = gpuReadTiff({GpuTiffRead{pS[4], {}, (void*)(uintptr_t)os[0]}}, false, nullptr, 4, e2);
                    const bool rightNow = !r2 && right(os[0], ZS, 4*ZS);
                    lastLine();
                    done(cx);
                    check(r && w && er.rfind("GPU: Not enough GPU memory for this read (", 0) == 0 && has(ew, "Not enough GPU memory for this write (") &&
                          has(er, "free, for its setup): cpp-tiff has made no GPU buffers") && has(ew, "free, for its setup): cpp-tiff has made no GPU buffers") &&
                          has(er, "gives that back to the device") == lends && rightNow,
                          std::string("N21 a context's first read") + (lends ? " that lends" : "") + " and write with no room for the setup: " +
                          (r ? er.substr(0, 90) : std::string("the read WORKED")) + (w ? "" : "; the write WORKED") + "; the memory back, at once: " +
                          (rightNow ? "right" : "FAILED: " + e2.substr(0, 200)));
                }
                // N22 (every part of the call: a part's slot then holds the reports, and the output, of the file before, whose
                // strips are as many and as long: without the clearing the calls end well with that file's data)
                {
                    const char* const words = "no status written although it returned success";
                    const char* const silent = "nvsilent:0,nvsilent:1,nvsilent:2,nvsilent:3";
                    for(const int codec : {0, 1}){
                        const char* const what = codec ? "deflate" : "zstd";
                        if(codec && !madeDs) continue;
                        const std::vector<std::string> &f = codec ? pDs : pS;
                        const bool first = !read(f[0], outS[0], ZS) && right(outS[0], ZS) && byNvcomp();
                        hooks(silent);
                        const uint8_t r1 = read(f[1], outS[0], ZS);
                        const bool own = !r1 && right(outS[0], ZS, ZS), old = !r1 && right(outS[0], ZS);
                        const std::string e1 = err;
                        strictAs("1");
                        const uint8_t r2 = read(f[2], outS[0], ZS);
                        const std::string e2 = err;
                        strictAs(nullptr);
                        hooks("");
                        const bool later = !read(f[3], outS[0], ZS) && right(outS[0], ZS, 3*ZS) && byNvcomp();
                        check(first && own && r2 && e2.rfind("GPU: nvCOMP could not decompress a strip (", 0) == 0 && has(e2, words) && later && silentNotes == 1,
                              std::string("N22 a ") + what + " read whose nvCOMP calls did nothing: " + (own ? "right, from the CPU" : r1 ? "FAILED: " + e1.substr(0, 160) :
                              old ? "WRONG, the data of the read before" : "WRONG") + "; strict: " + (r2 ? e2.substr(0, 90) : std::string("it WORKED")) + "; said on stderr " +
                              std::to_string(silentNotes) + " times" + (first ? "" : "; the read before NOT nvCOMP's") + (later ? "" : "; the read after it NOT right"));
                    }
                    if(nvWrite){
                        const std::string pq = dir + "/gm_n22.tif";
                        auto part = [&](const uint64_t i){
                            err.clear();
                            return gpuWriteTiff(pq.c_str(), (const void*)(uintptr_t)(dW + i*ZS*slice), X, Y, ZS, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                        };
                        auto holds = [&](const uint64_t i){
                            void* b = readTiffParallelWrapperNoXYFlip(pq.c_str());
                            const bool same = b && !std::memcmp(b, data.data() + i*ZS*X*Y, ZS*slice);
                            std::free(b);
                            return same;
                        };
                        const bool first = !part(0) && holds(0);
                        hooks(silent);
                        const uint8_t r1 = part(1);
                        const std::string e1 = err;
                        hooks("");
                        const bool old = !r1 && holds(0);
                        const bool later = !part(2) && holds(2);
                        lastLine();
                        std::remove(pq.c_str());
                        check(first && r1 && has(e1, "nvCOMP could not compress strip 0 of slice 0 (") && has(e1, words) && later,
                              "N22 a zstd write whose nvCOMP calls did nothing: " + (r1 ? e1.substr(e1.find("nvCOMP") == std::string::npos ? 0 : e1.find("nvCOMP"), 130) :
                              std::string(old ? "it WORKED, the file with the data of the write before" : "it WORKED")) + "; the next one " + (later ? "right" : "FAILED: " + err.substr(0, 130)));
                    }
                }
                // N19 (the start held after its check, startslow:<n>, and said so on stderr; a read of an LZW file begun once it is
                // held, every kept buffer freed before, so that it must allocate, ends only after the start was let go: an
                // order, which a slow or busy machine cannot upset, where a difference of times was lost in the reads'
                // own. So that without the lock the read ends before that, the start is held for five times what the
                // read took alone just before, 0.1 to 0.9 s, and a round counts where the read began with twice that
                // time left: three that count, of ten at most)
                for(const int which : {0, 1, 2}){
                    const char* const what = which == 0 ? "zstd read" : which == 1 ? "deflate read" : "zstd write";
                    if((which == 1 && !madeDs) || (which == 2 && !nvWrite)){ note(std::string("N19 not run for a ") + what); continue; }
                    int rounds = 0, seen = 0, counted = 0, early = 0, bad = 0;
                    double slowest = 0;
                    std::string e;
                    for(; rounds < 10 && counted < 3; rounds++){
                        CUcontext cx = nullptr;
                        CUdeviceptr o = 0, src = 0;
                        fresh(cx, o, src);
                        const std::vector<CUdeviceptr> os = outputs(2);
                        long long began = 0, ended = 0;
                        auto one = [&](std::string &why){
                            began = steadyNs();
                            bad += gpuReadTiff({GpuTiffRead{pS[4], {}, (void*)(uintptr_t)os[1]}}, false, nullptr, 4, why) != 0;
                            ended = steadyNs();
                        };
                        gpuReleaseTiffBuffers();
                        one(e);
                        gpuReleaseTiffBuffers();
                        one(e);
                        const long long alone = ended - began;
                        slowest = std::max(slowest, (double)alone*1e-6);
                        gpuReleaseTiffBuffers();
                        lastLine();
                        const long long tenths = std::min<long long>(9, std::max<long long>(1, (5*alone + 99999999)/100000000));
                        hooks(("startslow:" + std::to_string(tenths)).c_str());
                        std::string e2;
                        std::atomic<bool> over{false};
                        bool held = false;
                        std::thread other([&](){
                            A->cuCtxSetCurrent(cx);
                            while(!(held = heldAt("from") != 0) && !over.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            if(held) one(e2);
                        });
                        const uint8_t r = which == 2 ? gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err)
                                                     : gpuReadTiff({GpuTiffRead{which ? pDs[0] : pV, {}, (void*)(uintptr_t)(which ? os[0] : o)}}, false, nullptr, 8, err);
                        over = true;
                        other.join();
                        hooks("");
                        const long long until = heldAt("until");
                        lastLine();
                        bad += r != 0 || (which == 0 && !right(o, ZV)) || (which == 1 && !right(os[0], ZS)) || (held && !right(os[1], ZS, 4*ZS));
                        if(e.empty()) e = r ? err : e2;
                        seen += held;
                        early += held && ended < until;
                        counted += held && (ended < until || until - began >= 2*alone);
                        done(cx);
                    }
                    check(seen && !bad && !early, std::string("N19 while a context's first ") + what + " starts nvCOMP, held for a while after its check, a read that allocates waits: it ended before the start "
                          "was let go in " + std::to_string(early) + " of " + std::to_string(seen) + " rounds, " + std::to_string(bad) + " wrong (alone it took " + std::to_string((int)slowest) +
                          " ms at most)" + (e.empty() ? std::string() : ": " + e.substr(0, 150)));
                    if(!counted) note(std::string("N19 says nothing for a ") + what + " here: in none of " + std::to_string(rounds) + " rounds was the read alone short enough beside the start's wait");
                }
                // N15
                void* cuda = dlopen("libcuda.so.1", RTLD_NOW);
                CUresult (*setLimit)(int, size_t) = nullptr;
                if(cuda) setLimit = reinterpret_cast<CUresult (*)(int, size_t)>(dlsym(cuda, "cuCtxSetLimit"));
                if(!setLimit) note("N15 not run: the driver has no cuCtxSetLimit");
                else for(const bool started : {true, false}){
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const std::vector<CUdeviceptr> os = outputs(4);
                    // (the context's kernels used, and nvCOMP started or not: a zstd or an LZW file)
                    const uint8_t r0 = read(started ? pV : pS[4], started ? o : os[0], started ? ZV : ZS);
                    gpuReleaseTiffBuffers();
                    for(const CUdeviceptr p : os) blank(p, ZS*slice);
                    // (room for each of the four reads alone, in small parts, but not for the kernels' memory beside them)
                    std::vector<CUdeviceptr> blocks = fillTo(120*MiB);
                    const uint64_t f0 = freeNow();
                    // (a stack of 64 KiB a thread for the kernels: more than the device has)
                    const CUresult grown = setLimit(0 /* CU_LIMIT_STACK_SIZE */, 65536);
                    const uint64_t f1 = freeNow();
                    std::string e;
                    int wrong = 0;
                    const int failed = burst(cx, os, e, wrong, true);
                    check(!r0 && grown == 2 && f1 > f0 + 64*MiB, "N15 the premise: an enlargement refused lets go of the kernels' memory (" + mib(f0) + " free, then " + mib(f1) + ")");
                    check(!failed && !wrong, std::string("N15 four reads at once after that, nvCOMP ") + (started ? "started" : "not started") + ": " + std::to_string(failed) + " failed, " +
                          std::to_string(wrong) + " wrong" + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                    unfill(blocks);
                    // (a warm read, which allocates nothing: its kernels find their memory taken, and free again 40 ms later;
                    // then taken for good; then free)
                    if(started){
                        gpuReleaseTiffBuffers();
                        const uint64_t f2 = freeNow();
                        const uint8_t w0 = read(pV, o, ZV);
                        const uint64_t own = f2 - std::min(f2, freeNow());
                        // (given back in two pieces, 20 ms apart: the first is too small for the kernels, but not together with
                        // the read's own buffers, for which no room would be left then)
                        const uint64_t piece = f1 > f0 + 64*MiB ? f1 - f0 - 20*MiB - own*6/10 : 0;
                        auto take = [&](){
                            std::vector<CUdeviceptr> b = fillTo(30*MiB), more;
                            setLimit(0, 65536);
                            CUdeviceptr p = 0;
                            if(piece && !A->cuMemAlloc(&p, piece)) more.push_back(p);
                            for(const CUdeviceptr q : fillTo(20*MiB)) more.push_back(q);
                            return std::make_pair(b, more);
                        };
                        // (it returns when the last piece was back)
                        auto giveBack = [&](std::vector<CUdeviceptr> &more){
                            A->cuCtxSetCurrent(cx);
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                            if(!more.empty()) A->cuMemFree(more.front());
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                            for(size_t i = 1; i < more.size(); i++) A->cuMemFree(more[i]);
                            const auto last = std::chrono::steady_clock::now();
                            more.clear();
                            return last;
                        };
                        // (the error of a call whose kernels' memory was let go and taken)
                        auto taken = [&](const std::string &e){
                            return (has(e, "out of memory; the GPU memory the driver keeps") || has(e, "(status 1000); the GPU memory the driver keeps")) &&
                                   has(e, "other code has taken it: free GPU memory that other code holds");
                        };
                        // (rounds of a warm call whose kernels' memory is taken before it and given back meanwhile. On a busy
                        // machine the driver can take a second to give memory back, longer than a call looks for it (0.1 s). So a
                        // round counts, and its call must work, where the last piece was back within 80 ms of the call's start; in
                        // another round the call may fail, with the sized error or that of the kernels' memory. Wrong data is a
                        // failure in every round, and so is no round that counts. 3 that count, or 10 in all.
                        // warm: the call at ease; call: true where it failed, its error in err; same: its data right; asMeant: its route)
                        auto givenBack = [&](const char* what, const std::function<void()> &warm, const std::function<uint8_t()> &call,
                                             const std::function<bool()> &same, const std::function<bool()> &asMeant, std::string &says){
                            int counted = 0, rounds = 0;
                            bool ok = true;
                            for(; rounds < 10 && counted < 3; rounds++){
                                warm();
                                auto held = take();
                                const bool took = !held.second.empty();
                                std::chrono::steady_clock::time_point last;
                                std::thread back([&](){ last = giveBack(held.second); });
                                const auto t0 = std::chrono::steady_clock::now();
                                const uint8_t r = call();
                                const std::string e = err;
                                back.join();
                                const double ms = std::chrono::duration<double, std::milli>(last - t0).count();
                                const bool counts = took && ms <= 80;
                                const bool data = r || same(), route = r || asMeant();
                                unfill(held.first);
                                counted += counts;
                                const bool fine = r ? !counts && (sized(e, what) || taken(e)) : data && (route || !counts);
                                ok = ok && fine;
                                says += std::string(rounds ? ", " : "") + std::to_string((int)std::ceil(ms)) + " ms" +
                                        (counts ? " " : took ? " (not counted) " : " (nothing taken, not counted) ") +
                                        (r ? (fine ? "short: " + e.substr(0, 90) : "FAILED: " + e.substr(0, 170)) : std::string(!data ? "WRONG" : route ? "right" : "right, by another route"));
                            }
                            says = std::to_string(counted) + " of " + std::to_string(rounds) + " rounds counted, the memory back after " + says;
                            if(!counted) says += "; the memory never came back in time";
                            return ok && counted > 0;
                        };
                        // (a read without the blanking of its output, a kernel too)
                        auto readNow = [&](){
                            err.clear();
                            const uint8_t r = gpuReadTiff({GpuTiffRead{pV, {}, (void*)(uintptr_t)o}}, false, nullptr, 8, err);
                            line = lastLine();
                            return r;
                        };
                        std::string says1;
                        const bool ok1 = givenBack("read", [&](){ read(pV, o, ZV); blank(o, ZV*slice); }, readNow,
                                                   [&](){ return right(o, ZV); }, [](){ return true; }, says1);
                        // (warm again, had it failed)
                        read(pV, o, ZV);
                        blank(o, ZV*slice);
                        auto held2 = take();
                        const uint8_t w2 = readNow();
                        const std::string e2 = err;
                        unfill(held2.second);
                        unfill(held2.first);
                        const uint8_t w3 = read(pV, o, ZV);
                        const bool ok3 = !w3 && right(o, ZV) && byNvcomp();
                        // (a write the same way: its first at ease, then a warm one)
                        if(nvWrite){
                            auto writeNow = [&](){
                                err.clear();
                                const uint8_t r = gpuWriteTiff(pVw.c_str(), (const void*)(uintptr_t)src, X, Y, ZV, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err);
                                line = lastLine();
                                return r;
                            };
                            uint8_t v0 = 0;
                            std::string says3;
                            const bool okW = givenBack("write", [&](){ v0 |= writeNow(); std::remove(pVw.c_str()); }, writeNow, [&](){
                                void* b = readTiffParallelWrapperNoXYFlip(pVw.c_str());
                                const bool same = b && !std::memcmp(b, data.data(), ZV*slice);
                                std::free(b);
                                return same;
                            }, [&](){ return has(line, "zstd on the GPU"); }, says3);
                            check(!v0 && okW, "N15 a warm write whose kernels' memory is taken and given back meanwhile: " + says3 + (v0 ? "; a write at ease FAILED" : ""));
                        }
                        check(!w0 && ok1, "N15 a warm read whose kernels' memory is taken and given back meanwhile: " + says1);
                        // (or the sized error, where the kernels' memory came back and the read's buffers found no room)
                        check(w2 && (taken(e2) || sized(e2, "read")) && e2.rfind("GPU: ", 0) == 0 && !has(e2, "its work may still") && ok3,
                              "N15 one that finds none: " + (w2 ? e2.substr(0, 300) : std::string("it worked")) + "; with the memory free: " + (ok3 ? "right, nvCOMP's" : "WRONG: " + err.substr(0, 120)));
                    }
                    done(cx);
                }
                // N16
                {
                    static const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
                        " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
                        "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const std::vector<CUdeviceptr> os = outputs(8);
                    for(const CUdeviceptr p : os) blank(p, ZS*slice);
                    CUmodule mod = nullptr;
                    CUfunction spin = nullptr;
                    CUstream hog = nullptr;
                    ck(A->cuModuleLoadDataEx(&mod, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
                    ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
                    ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
                    const char* const limitWas = std::getenv("CPPTIFF_GPU_TIMEOUT");
                    const std::string limit = limitWas ? limitWas : "";
                    setenv("CPPTIFF_GPU_TIMEOUT", "2", 1);
                    unsigned long long ns = 5000000000ull;
                    void* args[] = {&ns};
                    ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel");
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string e;
                    int wrong = 0;
                    const int failed = burst(cx, os, e, wrong);
                    const double took = since(t0);
                    setEnv("CPPTIFF_GPU_TIMEOUT", limit);
                    check(!failed && !wrong && took < 9, "N16 a kernel of 5 s under way in a new context, then eight first reads at once: " + std::to_string(failed) + " failed, " +
                          std::to_string(wrong) + " wrong, done after " + secs(took) + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                    done(cx);
                }
                // N17 (that module is asked for only by a read that starts nvCOMP by the smaller count: one that goes whole, of many strips for its 2 threads,
                // with less free beside its buffers than the count in full. scarce: the most free memory, in steps of 4 MiB, with which it goes to the CPU
                // as the module is refused, and to nvCOMP as it isn't)
                auto readTwo = [&](CUdeviceptr out){
                    blank(out, ZS*slice);
                    err.clear();
                    const uint8_t r = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err);
                    line = lastLine();
                    return r;
                };
                uint64_t scarce = 0;
                {
                    int tried = 0, wrong = 0;
                    bool goes = true, nv = false;
                    for(uint64_t t = startN + 260*MiB; goes && t > startN; t -= 4*MiB){
                        for(const int refused : {1, 0}){
                            if(!refused && goes) break;
                            CUcontext cx = nullptr;
                            CUdeviceptr o = 0, src = 0;
                            fresh(cx, o, src);
                            const std::vector<CUdeviceptr> os = outputs(1);
                            std::vector<CUdeviceptr> blocks = fillTo(t);
                            hooks(refused ? "startmodule:2" : "");
                            const uint8_t r = readTwo(os[0]);
                            hooks("");
                            (refused ? goes : nv) = !r && byNvcomp();
                            wrong += r || !right(os[0], ZS);
                            tried++;
                            scarce = t;
                            unfill(blocks);
                            done(cx);
                        }
                    }
                    check(!goes && nv && scarce < startN + 260*MiB && !wrong, "N17 the premise: a read that nvCOMP decodes with " + mib(scarce) + " free goes to the CPU where the start's module is refused, not with 4 MiB more: " +
                          std::to_string(tried) + " reads, " + std::to_string(wrong) + " failed or wrong" + (goes ? ", NEVER TO THE CPU" : nv ? "" : ", NOT NVCOMP'S EITHER"));
                }
                for(const char* st : {"", "1"}) for(const char* hook : {"startmodule:2", "startmodule:218"}){
                    const bool memory = hook[12] == '2' && !hook[13];
                    if(*st && !memory) continue;
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const std::vector<CUdeviceptr> os = outputs(1);
                    strictAs(st);
                    std::vector<CUdeviceptr> blocks = fillTo(scarce);
                    hooks(hook);
                    const uint8_t r1 = readTwo(os[0]);
                    const std::string e1 = err;
                    const bool v1 = !r1 && right(os[0], ZS), ok1 = v1 && byNvcomp() == !memory;
                    hooks("");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                    const uint8_t r2 = readTwo(os[0]);
                    const bool ok2 = !r2 && right(os[0], ZS) && byNvcomp();
                    strictAs(nullptr);
                    check((*st ? r1 && has(e1, "GPU memory is too short for nvCOMP's start on this GPU") && has(e1, "(CPPTIFF_GPU_STRICT)") : ok1) && ok2,
                          std::string("N17 the start's module refused (") + hook + (*st ? ", strict" : "") + "): " + (r1 ? e1.substr(0, 150) : ok1 ? std::string("right") : v1 ? std::string("NOT THE WAY EXPECTED, the values right") : std::string("WRONG VALUES")) +
                          "; a second later: " + (ok2 ? "nvCOMP's" : "WRONG: " + err.substr(0, 120)));
                    unfill(blocks);
                    done(cx);
                }
                // N18
                {
                    int failed = 0, wrong = 0, reads = 0;
                    std::string e;
                    for(const uint64_t level : {(uint64_t)110, (uint64_t)130, (uint64_t)150}){
                        CUcontext cx = nullptr;
                        CUdeviceptr o = 0, src = 0;
                        fresh(cx, o, src);
                        const std::vector<CUdeviceptr> os = outputs(8);
                        const uint8_t r0 = read(pV, o, ZV);
                        gpuReleaseTiffBuffers();
                        std::vector<CUdeviceptr> blocks = fillTo(level*MiB);
                        std::mutex em;
                        std::vector<std::thread> th;
                        std::atomic<int> bad{0};
                        for(int i = 0; i < 8; i++) th.emplace_back([&, i](){
                            A->cuCtxSetCurrent(cx);
                            for(int k = 0; k < 8; k++){
                                std::string why;
                                if(gpuReadTiff({GpuTiffRead{pS[i % 4], {}, (void*)(uintptr_t)os[i]}}, false, nullptr, 4, why)){
                                    bad++;
                                    std::lock_guard<std::mutex> g(em);
                                    if(e.empty()) e = why;
                                }
                            }
                        });
                        for(auto &t : th) t.join();
                        lastLine();
                        failed += bad + (r0 != 0);
                        reads += 64;
                        for(size_t i = 0; i < os.size(); i++) wrong += !right(os[i], ZS, (i % 4)*ZS);
                        unfill(blocks);
                        done(cx);
                    }
                    check(!failed && !wrong, "N18 eight threads' reads with nvCOMP started and 110, 130 and 150 MiB free: " + std::to_string(failed) + " of " + std::to_string(reads) +
                          " failed, " + std::to_string(wrong) + " outputs wrong" + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                }
                // N20
                {
                    int failed = 0, wrong = 0, others = 0, othersFailed = 0;
                    std::string e;
                    for(int round = 0; round < 16; round++){
                        CUcontext cx = nullptr;
                        CUdeviceptr o = 0, src = 0;
                        fresh(cx, o, src);
                        const std::vector<CUdeviceptr> os = outputs(4);
                        for(const CUdeviceptr p : os) blank(p, ZS*slice);
                        std::vector<CUdeviceptr> blocks = fillTo((230 + 20*(uint64_t)(round % 4))*MiB);
                        std::atomic<bool> stop{false};
                        std::atomic<int> n{0}, bad{0};
                        std::mutex em;
                        std::vector<std::thread> th;
                        for(int i = 1; i < 4; i++) th.emplace_back([&, i](){
                            A->cuCtxSetCurrent(cx);
                            while(!stop.load()){
                                std::string why;
                                n++;
                                if(gpuReadTiff({GpuTiffRead{pS[4 + i], {}, (void*)(uintptr_t)os[i]}}, false, nullptr, 2, why)){
                                    bad++;
                                    std::lock_guard<std::mutex> g(em);
                                    if(e.empty()) e = why;
                                }
                            }
                        });
                        std::this_thread::sleep_for(std::chrono::milliseconds(40 + 7*round));
                        std::string why;
                        const uint8_t r = gpuReadTiff({GpuTiffRead{pS[round % 4], {}, (void*)(uintptr_t)os[0]}}, false, nullptr, 2, why);
                        stop = true;
                        for(auto &t : th) t.join();
                        lastLine();
                        failed += r != 0;
                        if(r){ std::lock_guard<std::mutex> g(em); e = why; }
                        wrong += !r && !right(os[0], ZS, (uint64_t)(round % 4)*ZS);
                        others += n;
                        othersFailed += bad;
                        unfill(blocks);
                        done(cx);
                    }
                    check(!failed && !wrong && !othersFailed, "N20 a new context's first zstd read beside three threads' LZW reads, 230 to 290 MiB free: " + std::to_string(failed) + " of 16 failed, " +
                          std::to_string(wrong) + " wrong; of the others' " + std::to_string(others) + " reads " + std::to_string(othersFailed) + " failed" + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                }
                // N23
                {
                    const uint64_t ZN = 2;
                    std::vector<std::string> pNs;
                    bool made = true;
                    for(uint64_t i = 0; i < 8; i++){
                        pNs.push_back(dir + "/gm_none" + std::to_string(i) + ".tif");
                        made = made && !writeTiffParallelHelper(pNs.back().c_str(), data.data() + i*ZN*X*Y, 16, "w", X, Y, ZN, 0, false, "none", 1, 0, 1);
                    }
                    CUcontext cx = nullptr;
                    CUdeviceptr o = 0, src = 0;
                    fresh(cx, o, src);
                    const std::vector<CUdeviceptr> os = outputs(8);
                    int failed = 0, wrong = 0;
                    std::string e;
                    for(int round = 0; round < 48; round++){
                        gpuReleaseTiffBuffers();
                        for(const CUdeviceptr p : os) blank(p, ZN*slice);
                        std::vector<std::string> es(8);
                        std::vector<uint8_t> rs(8, 0);
                        std::atomic<int> ready{0};
                        std::vector<std::thread> th;
                        for(int i = 0; i < 8; i++) th.emplace_back([&, i](){
                            A->cuCtxSetCurrent(cx);
                            ready++;
                            while(ready.load() < 8) std::this_thread::yield();
                            if(round % 6) std::this_thread::sleep_for(std::chrono::microseconds(500*(round % 6)*i));
                            rs[i] = gpuReadTiff({GpuTiffRead{pNs[(i + round) % 8], {}, (void*)(uintptr_t)os[i]}}, false, nullptr, 2, es[i]);
                        });
                        for(auto &t : th) t.join();
                        for(int i = 0; i < 8; i++){
                            if(rs[i]){ failed++; if(e.empty()) e = es[i]; }
                            else wrong += !right(os[i], ZN, (uint64_t)((i + round) % 8)*ZN);
                        }
                    }
                    lastLine();
                    check(made && !failed && !wrong, "N23 eight threads' first reads at ease, 48 times: " + std::to_string(failed) + " of 384 failed, " + std::to_string(wrong) +
                          " wrong" + (e.empty() ? std::string() : ": " + e.substr(0, 170)));
                    for(const char* const hook : {"stripsroom:0", "stripsroom:1"}){
                        gpuReleaseTiffBuffers();
                        blank(os[0], ZS*slice);
                        std::string why;
                        hooks(hook);
                        const uint8_t r1 = gpuReadTiff({GpuTiffRead{pN, {}, (void*)(uintptr_t)os[0]}}, false, nullptr, 2, why);
                        hooks("");
                        const std::string said = lastLine();
                        const bool data = !r1 && right(os[0], ZS);
                        check(data && has(said, "short of GPU memory") && has(said, " in 1 parts") == (hook == std::string("stripsroom:0")),
                              std::string("N23 no room for the GPU buffers once the strips are read (") + hook + "): " +
                              (r1 ? why.substr(0, 170) : data ? std::string("right") : std::string("WRONG DATA")) + "; " + said.substr(0, 220));
                    }
                    for(const std::string &p : pNs) std::remove(p.c_str());
                    done(cx);
                }
                strictAs(strictRun.c_str());
                for(const std::string &p : pDs) std::remove(p.c_str());
            }
            std::remove(pV.c_str());
            std::remove(pVw.c_str());
        }
    }
    lastLine();
    if(nvWrite && !hostMode) check(hostNotes == 1, "the note of a zstd write compressed on the host is on stderr once in the run (" + std::to_string(hostNotes) + ")");
    std::fflush(stderr);
    dup2(savedErr, 2);
    std::fclose(ef);
    for(CUdeviceptr p : {out1, out2, out3, out4, dW}) if(p) A->cuMemFree(p);
    for(CUdeviceptr p : outS) A->cuMemFree(p);
    if(ctx1){
        A->cuCtxSetCurrent(ctx1);
        A->cuMemFree(out1S);
        A->cuCtxSetCurrent(ctx);
    }
    for(const std::string &p : {pZ, pL, pU, pT, pW, pA, pC}) std::remove(p.c_str());
    for(const std::string &p : pS) std::remove(p.c_str());
    std::remove(pN.c_str());
    std::printf("%d of %d GPU memory checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
