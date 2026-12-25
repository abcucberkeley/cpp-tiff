// GPU reads and writes whose kept buffers are big enough ("warm" calls) ask the driver for the GPU's free memory not
// at all, a query that waits behind other processes' driver calls on any GPU of the machine, while calls that
// allocate or free still ask, and size their parts as 1.9.1 did from the answer (Linux, an NVIDIA GPU; skipped
// without one): gpuWarmTest <dir> [keep0]
// The test cannot swap the library's table of driver functions (it has a copy of its own), so it counts the driver's
// control calls itself, two ways that must agree: this executable's own ioctl (exported, so that the driver library's
// calls of ioctl come here; x86-64 Linux), counted by device, request and command (found by 16 cuMemGetInfo calls of
// the test's own: the free-memory keys; by 8 allocations and frees of GPU and of pinned memory: the allocation keys),
// and the library's own count, which CPPTIFF_GPU_PROFILE's line ends with ("parts of at most <n> bytes (free memory
// <n> bytes, asked | as last asked | not asked); <n> free-memory queries so far"), with the limit its parts took. The
// expected limit is 1.9.1's formula of a query the test makes just before the call: min(pre, max(free/8, 64 MiB)) for a
// read, min(pre, max(free/24, 16 MiB)) for a write. On a GPU of at most 16 GiB a ballast allocation leaves about 1 GiB
// free for the reads RD3 to RD5 and 3 GiB for the writes WR1, WR2, so that the free term binds. There a warm call that the
// free memory cuts into more parts than it would need on an empty GPU asks once, as 1.9.1 did: more may be free since.
// Steps (files of 512 x 512 16-bit slices, a strip of 512 KiB each: A 512 slices, B 768, A also in LZW, zstd and
// deflate, the last written with libtiff):
//   RD1 the first read (asks); RD2 5 more (none ask, the limit that of the test's query after RD1); RD3 with the
//   ballast allocated (asks nothing: the limit of the figure kept, not of the free memory now); RD4 a read of B, whose
//   second slot must grow (asks, 1.9.1's plan); RD5 3 reads of B and 2 of A (with the ballast each asks once, else none); RD6 after the ballast's free
//   and gpuReleaseTiffBuffers (asks); RD7 2 reads at once on two threads, 5 rounds, then 2 alone (the second asks
//   nothing); RD8 with two GPUs, reads alternating between them (none ask, also after the other GPU's read grew).
//   The LZW, zstd and deflate files: RD1, RD2, RD6. WR1 to WR3 the writes of A's data (none, lzw, zstd), as RD1, RD2 (as RD5), RD6; WR4 a
//   zstd write whose packed strips find no GPU memory (CPPTIFF_GPU_TEST_FAIL=packalloc:<part>). CN: no allocation key
//   rose in the warm steps by as many as their calls.
// keep0 (CPPTIFF_GPU_KEEP_MB=0, CPPTIFF_NVCOMP=0): a read decoded on the host pins its staging anew each call, and asks
// nothing once its GPU buffers are kept: pinned memory takes next to none of the GPU's, and a read that borrows GPU memory
// makes other pinned buffers than one that does not, which must not change what is asked and planned after it. A read
// decoded on the GPU under that cap asks nothing once warm either.
// The test allocates its GPU memory before the first library call, and between a call and its query before the next
// makes no allocation and no copy from pageable memory; when two of its own queries around an idle moment differ,
// another process uses the GPU, and the limits are not checked (the counts are).
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include "gpu/cudaapi.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "tiffio.h"

using namespace ctcuda;

// ---- the driver's control calls, counted by key: (kind << 44) | (request number << 32) | command or class
#if defined(__linux__) && defined(__x86_64__)
#define CT_COUNT_IOCTL 1
namespace {
std::atomic<int> countOn{0};
const int NKeys = 4096;
struct KeyCount { std::atomic<uint64_t> key; std::atomic<uint64_t> n; };
KeyCount keyCounts[NKeys];
std::atomic<unsigned long long> uvmDev{0};
void countKey(uint64_t key){
    uint64_t h = (key*0x9E3779B97F4A7C15ull) >> 52;
    for(int i = 0; i < NKeys; i++){
        KeyCount &s = keyCounts[(h + (uint64_t)i) % NKeys];
        uint64_t k = s.key.load();
        if(k == 0){
            uint64_t zero = 0;
            if(s.key.compare_exchange_strong(zero, key)) k = key;
            else k = zero;
        }
        if(k == key){ s.n++; return; }
    }
}
}  // namespace
// (the driver library's calls of ioctl resolve to this one, the executable's, as cpp-zarr's LD_PRELOAD shim's did;
// every call is forwarded unchanged)
extern "C" int ioctl(int fd, unsigned long request, ...) noexcept {
    va_list ap;
    va_start(ap, request);
    void* arg = va_arg(ap, void*);
    va_end(ap);
    const long r = syscall(SYS_ioctl, fd, request, arg);
    const int err = errno;
    if(countOn.load(std::memory_order_relaxed)){
        // (/dev/nvidiactl: kind 255; /dev/nvidia<N>: N; /dev/nvidia-uvm: 256)
        int kind = -1;
        struct stat st;
        if(!fstat(fd, &st) && S_ISCHR(st.st_mode)){
            if(major(st.st_rdev) == 195) kind = minor(st.st_rdev) == 255 ? 255 : (int)(minor(st.st_rdev) & 0xff);
            else if(uvmDev.load() && st.st_rdev == (dev_t)uvmDev.load()) kind = 256;
            else if(!uvmDev.load()){
                char path[64], link[128];
                std::snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
                const ssize_t n = readlink(path, link, sizeof link - 1);
                if(n > 0){
                    link[n] = 0;
                    if(std::strstr(link, "nvidia-uvm")){ uvmDev = (unsigned long long)st.st_rdev; kind = 256; }
                }
            }
        }
        if(kind >= 0){
            unsigned nr = 0, sub = 0;
            if(kind <= 255){
                nr = (unsigned)(request & 0xff);
                const unsigned size = (unsigned)((request >> 16) & 0x3fff);
                const uint32_t* w = (const uint32_t*)arg;
                if(w && nr == 0x2A && size >= 12) sub = w[2];        // (RM_CONTROL: the command)
                else if(w && nr == 0x2B && size >= 16) sub = w[3];   // (RM_ALLOC: the class)
            }
            else nr = (unsigned)(request & 0xfff);
            countKey(((uint64_t)kind << 44) | ((uint64_t)nr << 32) | sub);
        }
    }
    errno = err;
    return (int)r;
}
#endif

namespace {
typedef std::map<uint64_t, uint64_t> Counts;
Counts snap(){
    Counts m;
#ifdef CT_COUNT_IOCTL
    for(int i = 0; i < NKeys; i++){
        const uint64_t k = keyCounts[i].key.load();
        if(k) m[k] = keyCounts[i].n.load();
    }
#endif
    return m;
}
Counts minus(const Counts &b, const Counts &a){
    Counts d;
    for(const auto &kv : b){
        auto it = a.find(kv.first);
        const uint64_t was = it == a.end() ? 0 : it->second;
        if(kv.second > was) d[kv.first] = kv.second - was;
    }
    return d;
}
std::string keyName(uint64_t k){
    const int kind = (int)((k >> 44) & 0x1ff);
    const unsigned nr = (unsigned)((k >> 32) & 0xfff), sub = (unsigned)(k & 0xffffffffu);
    char b[96];
    if(kind == 255) std::snprintf(b, sizeof b, "ctl 0x%x 0x%x", nr, sub);
    else if(kind == 256) std::snprintf(b, sizeof b, "uvm 0x%x", nr);
    else std::snprintf(b, sizeof b, "dev%d 0x%x 0x%x", kind, nr, sub);
    return b;
}
uint64_t sumOf(const Counts &d, const std::set<uint64_t> &keys){
    uint64_t n = 0;
    for(const auto &kv : d) if(keys.count(kv.first)) n += kv.second;
    return n;
}

const Api* A = nullptr;
int failures = 0, total = 0;
void ck(CUresult r, const char* what){
    if(r){ std::printf("ERROR %s: %s\n", what, errorText(A, r).c_str()); std::fflush(stdout); std::exit(2); }
}
void check(bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if(!ok) failures++;
}
void note(const std::string &what){ std::printf("note  %s\n", what.c_str()); std::fflush(stdout); }
const uint64_t MiB = (uint64_t)1 << 20, GiB = (uint64_t)1 << 30;
std::string mb(uint64_t b){ char t[32]; std::snprintf(t, sizeof t, "%.1f MiB", (double)b/MiB); return t; }

// ---- the profile lines (stderr, sent to a file for the whole run)
std::string errPath;
long errAt = 0;
struct Line {
    bool found = false, gpuZstdWrite = false;
    unsigned long long limit = 0, freeMem = 0, queries = 0;
    double nvMB = 0, lzwMB = 0, hostMB = 0;
    std::string how, text;
};
// The profile line of the call just made (the last one written since the call before), and anything else it wrote
Line lastLine(){
    std::fflush(stderr);
    Line L;
    FILE* f = std::fopen(errPath.c_str(), "r");
    if(!f) return L;
    std::fseek(f, errAt, SEEK_SET);
    std::string all;
    char buf[8192];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    errAt = std::ftell(f);
    std::fclose(f);
    size_t at = 0;
    while(at < all.size()){
        size_t e = all.find('\n', at);
        if(e == std::string::npos) e = all.size();
        const std::string ln = all.substr(at, e - at);
        at = e + 1;
        const size_t p = ln.find("; parts of at most ");
        if((ln.rfind("cpp-tiff GPU read:", 0) == 0 || ln.rfind("cpptiff GPU write", 0) == 0) && p != std::string::npos){
            Line x;
            char how[64] = {0};
            if(std::sscanf(ln.c_str() + p, "; parts of at most %llu bytes (free memory %llu bytes, %63[^)]); %llu free-memory queries so far",
                           &x.limit, &x.freeMem, how, &x.queries) == 4){
                x.found = true;
                x.how = how;
                x.text = ln;
                x.gpuZstdWrite = ln.find("zstd on the GPU") != std::string::npos;
                const size_t r = ln.find(" parts; ");
                if(r != std::string::npos)
                    std::sscanf(ln.c_str() + r, " parts; %*f MB stored as is, %lf MB for nvCOMP (%*f MB decoded), %lf MB for the GPU's LZW "
                                "decoder (%*f MB decoded), %lf MB decoded on the host", &x.nvMB, &x.lzwMB, &x.hostMB);
                L = x;
            }
        }
        else if(!ln.empty()) std::printf("stderr: %s\n", ln.c_str());
    }
    return L;
}

uint64_t pre(bool read, bool codec, int sms, uint64_t strip){
    if(read) return codec ? std::min<uint64_t>(GiB, std::max<uint64_t>(256*MiB, 4*(uint64_t)std::max(1, sms)*strip)) : 256*MiB;
    return codec ? std::min<uint64_t>(2*GiB, std::max<uint64_t>(256*MiB, 6*(uint64_t)std::max(1, sms)*strip)) : 256*MiB;
}
// 1.9.1's limits
uint64_t readFormula(uint64_t p, uint64_t f){ return f ? std::min<uint64_t>(p, std::max<uint64_t>(f/8, 64*MiB)) : p; }
uint64_t writeFormula(uint64_t p, uint64_t f){ return f ? std::min<uint64_t>(p, std::max<uint64_t>(f/24, 16*MiB)) : p; }
}  // namespace

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    const bool keep0 = argc > 2 && std::string(argv[2]) == "keep0";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("GPU warm-call tests skipped: %s\n", why.c_str()); return 77; }
    A = api(&why);
    if(!A){ std::printf("GPU warm-call tests skipped: %s\n", why.c_str()); return 77; }
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    int sms = 1;
    A->cuDeviceGetAttribute(&sms, 16, dev);
    auto query = [&](){
        size_t f = 0, t = 0;
        ck(A->cuMemGetInfo(&f, &t), "cuMemGetInfo");
        return (uint64_t)f;
    };
    size_t free0 = 0, totalMem = 0;
    ck(A->cuMemGetInfo(&free0, &totalMem), "cuMemGetInfo");
    std::printf("GPU warm-call tests%s: %d multiprocessors, %s of %s free\n", keep0 ? " (keep0)" : "", sms, mb(free0).c_str(), mb(totalMem).c_str());

    // Calibration: the keys of the driver's free-memory query, and of allocations and frees
    std::set<uint64_t> freeKeys, allocKeys;
    bool driverCounts = false;
#ifdef CT_COUNT_IOCTL
    countOn = 1;
    {
        Counts s0 = snap();
        for(int i = 0; i < 16; i++) query();
        const Counts dq = minus(snap(), s0);
        for(const auto &kv : dq) if(kv.second >= 16 && kv.second % 16 == 0 && kv.second <= 64) freeKeys.insert(kv.first);
        s0 = snap();
        for(int i = 0; i < 8; i++){
            CUdeviceptr p = 0;
            ck(A->cuMemAlloc(&p, 64*MiB), "cuMemAlloc");
            ck(A->cuMemFree(p), "cuMemFree");
        }
        const Counts da = minus(snap(), s0);
        s0 = snap();
        for(int i = 0; i < 8; i++){
            void* p = nullptr;
            ck(A->cuMemHostAlloc(&p, 16*MiB, 0), "cuMemHostAlloc");
            ck(A->cuMemFreeHost(p), "cuMemFreeHost");
        }
        const Counts dp = minus(snap(), s0);
        std::string fk, ak;
        for(uint64_t k : freeKeys) fk += " [" + keyName(k) + ": " + std::to_string(dq.at(k)) + "]";
        for(const Counts* d : {&da, &dp})
            for(const auto &kv : *d)
                if(kv.second >= 8 && !freeKeys.count(kv.first) && allocKeys.insert(kv.first).second)
                    ak += " [" + keyName(kv.first) + ": " + std::to_string(kv.second) + "]";
        std::printf("calibration: free-memory keys (16 queries):%s\n", fk.empty() ? " none" : fk.c_str());
        std::printf("calibration: allocation keys (8 GPU and 8 pinned allocations and frees):%s\n", ak.empty() ? " none" : ak.c_str());
        driverCounts = !freeKeys.empty();
    }
#endif
    if(!driverCounts) note("the driver's control calls are not visible to this test: counted by the library's own account only");

    // The files (the CPU writer), and every GPU allocation the test makes, before the first library call
    const uint64_t X = 512, Y = 512, ZA = 512, ZB = 768, slice = X*Y*2;
    std::vector<uint16_t> data(X*Y*ZB);
    uint32_t s = 12345;
    for(size_t i = 0; i < data.size(); i++){ s = s*1664525u + 1013904223u; data[i] = (uint16_t)((i/7) % 3000 + ((s >> 24) & 15)); }
    const std::string pA = dir + "/gw_a.tif", pB = dir + "/gw_b.tif", pAl = dir + "/gw_a_lzw.tif", pAz = dir + "/gw_a_zstd.tif",
                      pAd = dir + "/gw_a_deflate.tif", pW = dir + "/gw_write.tif", errFile = dir + "/gw_stderr.txt";
    if(writeTiffParallelHelper(pA.c_str(), data.data(), 16, "w", X, Y, ZA, 0, false, "none", 1, 0, 1) ||
       (!keep0 && writeTiffParallelHelper(pB.c_str(), data.data(), 16, "w", X, Y, ZB, 0, false, "none", 1, 0, 1)) ||
       (!keep0 && writeTiffParallelHelper(pAl.c_str(), data.data(), 16, "w", X, Y, ZA, 0, false, "lzw", 1, 0, 1)) ||
       writeTiffParallelHelper(pAz.c_str(), data.data(), 16, "w", X, Y, ZA, 0, false, "zstd", 1, 0, 1)){
        std::printf("FAIL  the files could not be written\n");
        return 1;
    }
    // (deflate, which the library's writer does not write: a strip a slice, with libtiff)
    if(!keep0){
        TIFF* t = TIFFOpen(pAd.c_str(), "w");
        bool ok = t != nullptr;
        for(uint64_t z = 0; ok && z < ZA; z++){
            ok = TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X) && TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y) &&
                 TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16) && TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                 TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)Y) && TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE) &&
                 TIFFSetField(t, TIFFTAG_ZIPQUALITY, 1) && TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
                 TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) && TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) &&
                 TIFFWriteEncodedStrip(t, 0, data.data() + z*X*Y, (tmsize_t)slice) == (tmsize_t)slice && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        if(!ok){ std::printf("FAIL  the deflate file could not be written\n"); return 1; }
    }
    uint64_t stripBytes = slice;
    {
        TIFF* t = TIFFOpen(pAz.c_str(), "r");
        uint32_t rps = 0;
        if(t && TIFFGetField(t, TIFFTAG_ROWSPERSTRIP, &rps) && rps) stripBytes = std::min<uint64_t>(rps, Y)*X*2;
        if(t) TIFFClose(t);
    }
    std::printf("files: A %s, B %s (uncompressed), A in LZW, zstd and deflate; strips of %s\n", mb(ZA*slice).c_str(), mb(ZB*slice).c_str(), mb(stripBytes).c_str());
    auto alloc = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); return p; };
    const CUdeviceptr outA = alloc(ZA*slice), outA2 = alloc(ZA*slice), outB = keep0 ? 0 : alloc(ZB*slice), dA = alloc(ZA*slice);
    void* pin = nullptr;
    ck(A->cuMemHostAlloc(&pin, ZB*slice, 1 /* CU_MEMHOSTALLOC_PORTABLE */), "cuMemHostAlloc");
    std::memcpy(pin, data.data(), ZA*slice);
    ck(A->cuMemcpyHtoDAsync(dA, pin, ZA*slice, nullptr), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    // (a second GPU, for RD8)
    int ndev = 0;
    CUcontext ctx1 = nullptr;
    CUdeviceptr outA_1 = 0, outB_1 = 0;
    if(!keep0 && A->cuDeviceGetCount && !A->cuDeviceGetCount(&ndev) && ndev >= 2){
        CUdevice d1 = 0;
        ck(A->cuDeviceGet(&d1, 1), "cuDeviceGet");
        ck(A->cuDevicePrimaryCtxRetain(&ctx1, d1), "cuDevicePrimaryCtxRetain");
        ck(A->cuCtxSetCurrent(ctx1), "cuCtxSetCurrent");
        outA_1 = alloc(ZA*slice);
        outB_1 = alloc(ZB*slice);
        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    }
    // (the right data: an output copied into the pinned buffer and compared)
    auto right = [&](CUcontext c, CUdeviceptr out, uint64_t z){
        ck(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
        ck(A->cuMemcpyDtoHAsync(pin, out, z*slice, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        const bool same = !std::memcmp(pin, data.data(), z*slice);
        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        return same;
    };
    // (whether another process uses the GPU: two queries around an idle moment)
    bool limits = true;
    auto idleCheck = [&](const char* where){
        const uint64_t f1 = query();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const uint64_t f2 = query();
        if(f1 != f2 && limits){
            limits = false;
            note(std::string("the GPU's free memory changed while the test was idle (") + where + ": " + std::to_string(f1) + " then " +
                 std::to_string(f2) + " bytes): another process uses it, and the limits are not checked");
        }
    };
    idleCheck("at the start");
    const bool ballastOk = totalMem <= 16*GiB;
    if(!ballastOk) note("a GPU of more than 16 GiB: no ballast, so the free term does not bind (the limits are the formula's first term)");

    // stderr to a file for the whole run (CPPTIFF_GPU_PROFILE's lines)
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    errPath = errFile;
    std::fflush(stderr);
    const int savedErr = dup(2);
    FILE* ef = std::fopen(errPath.c_str(), "w");
    if(!ef){ std::printf("FAIL  cannot write %s\n", errPath.c_str()); return 1; }
    dup2(fileno(ef), 2);
    unsigned long long lastQueries = 0;
    bool haveLast = false;

    // A call: its driver keys counted around it, its profile line read
    struct Call { uint8_t r = 1; std::string err; Line line; Counts d; uint64_t driverFree = 0, driverAlloc = 0; unsigned long long libQueries = 0; bool libKnown = false; };
    auto finishCall = [&](Call &c, const Counts &s0){
        c.d = minus(snap(), s0);
        c.driverFree = sumOf(c.d, freeKeys);
        c.driverAlloc = sumOf(c.d, allocKeys);
        c.line = lastLine();
        if(c.line.found){
            c.libKnown = haveLast;
            c.libQueries = haveLast ? c.line.queries - lastQueries : 0;
            lastQueries = c.line.queries;
            haveLast = true;
        }
    };
    auto readCall = [&](const std::string &p, CUdeviceptr out){
        Call c;
        const Counts s0 = snap();
        c.r = gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, false, nullptr, 4, c.err);
        finishCall(c, s0);
        return c;
    };
    auto writeCall = [&](const char* comp){
        Call c;
        const Counts s0 = snap();
        c.r = gpuWriteTiff(pW.c_str(), (void*)(uintptr_t)dA, X, Y, ZA, 16, 1, 1, comp, "w", false, 0, nullptr, 4, c.err);
        finishCall(c, s0);
        return c;
    };
    auto counts = [&](const Call &c){
        return std::string("driver ") + (driverCounts ? std::to_string(c.driverFree) : "-") + ", library " +
               (c.libKnown ? std::to_string(c.libQueries) : "-") + ", \"" + c.line.how + "\"";
    };
    // (no query: none on a free-memory key, the library's count unchanged, "as last asked")
    auto none = [&](const Call &c){
        return c.line.found && (!driverCounts || c.driverFree == 0) && c.libKnown && c.libQueries == 0 && c.line.how == "as last asked";
    };
    auto some = [&](const Call &c){
        return c.line.found && (!driverCounts || c.driverFree >= 1) && (!c.libKnown || c.libQueries >= 1);
    };
    // (a warm call whose limit is want: no query, or one where want, below best, the limit of the whole GPU's memory, cuts its n
    // strips of per bytes into more parts than best would, see couldBeFewer; either when the test's queries are not steady)
    auto once = [&](const Call &c){
        return c.line.found && (!driverCounts || c.driverFree >= 1) && c.libKnown && c.libQueries == 1 && c.line.how == "asked";
    };
    auto cut = [&](uint64_t n, uint64_t per, uint64_t want, uint64_t best){
        const uint64_t each = std::max<uint64_t>(1, want/per);
        return want < best && (n*per + best - 1)/best < (n + each - 1)/each;
    };
    auto asNeeded = [&](const Call &c, bool isCut){ return limits ? (isCut ? once(c) : none(c)) : none(c) || once(c); };
    // (whether the line's limit is the formula's of free memory f: checked only when the test's queries are steady)
    auto limitIs = [&](const Call &c, uint64_t want){ return !limits || c.line.limit == want; };
    auto readPre = [&](const Call &c){ return pre(true, c.line.nvMB > 0 || c.line.lzwMB > 0, sms, stripBytes); };
    auto lim = [&](const Call &c, uint64_t want){
        return "limit " + std::to_string(c.line.limit) + (c.line.limit == want ? " = " : " != ") + std::to_string(want);
    };
    // (the census of the warm steps: their keys and calls)
    Counts warmKeys;
    uint64_t warmCalls = 0;
    auto census = [&](const Call &c){ for(const auto &kv : c.d) warmKeys[kv.first] += kv.second; warmCalls++; };
    CUdeviceptr ballast = 0;
    auto addBallast = [&](uint64_t leave, const char* what){
        if(!ballastOk) return;
        const uint64_t f = query();
        if(f <= leave + 256*MiB){ note(std::string("no ballast for ") + what + ": only " + mb(f) + " free"); return; }
        ck(A->cuMemAlloc(&ballast, f - leave), "cuMemAlloc (ballast)");
        std::printf("ballast for %s: %s, %s left free\n", what, mb(f - leave).c_str(), mb(query()).c_str());
    };
    auto dropBallast = [&](){ if(ballast){ ck(A->cuMemFree(ballast), "cuMemFree (ballast)"); ballast = 0; } };

    if(keep0){
        // A zstd file decoded on the host under a cap of 0: its staging pinned and let go every call
        gpuReleaseTiffBuffers();
        // (known: the free memory as the first read, which makes its GPU buffers, asks for it at its end; the others plan by that)
        uint64_t known = 0;
        for(int i = 0; i < 4; i++){
            const uint64_t f = i ? known : query();
            const Call c = readCall(pAz, outA);
            if(!i) known = query();
            const bool ok = !c.r && right(ctx, outA, ZA);
            const uint64_t want = readFormula(readPre(c), f);
            check(ok && (i ? none(c) : some(c)) && (!driverCounts || c.driverAlloc >= 1) && limitIs(c, want) && c.line.hostMB > 0,
                  "keep0 read " + std::to_string(i + 1) + " of A_zstd, decoded on the host, pins its staging anew each call and " + (i ? "asks nothing" : "asks, the first") + " (" +
                  std::to_string(c.driverAlloc) + " driver memory calls a call; queries: " + counts(c) + "; " + lim(c, want) + ")" +
                  (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
        }
        for(int i = 0; i < 4; i++){
            const uint64_t f = query();
            const Call c = readCall(pA, outA);
            const bool ok = !c.r && right(ctx, outA, ZA);
            const uint64_t want = readFormula(readPre(c), f);
            if(i == 0) check(ok && some(c) && limitIs(c, want), "keep0 first read of A (decoded on the GPU): asks (" + counts(c) + "; " + lim(c, want) + ")" + (c.r ? ": " + c.err : ""));
            else check(ok && none(c) && limitIs(c, want), "keep0 read " + std::to_string(i + 1) + " of A (decoded on the GPU) under a cap of 0: no query (" +
                       counts(c) + "; " + lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
        }
    }
    else{
        // Reads of a kind of file: RD1, RD2, and RD6 (after a release); the uncompressed one also RD3 to RD5 and RD7
        auto group = [&](const std::string &p, const char* name, bool full){
            gpuReleaseTiffBuffers();
            // RD1
            uint64_t f = query();
            Call c = readCall(p, outA);
            bool ok = !c.r && right(ctx, outA, ZA);
            uint64_t want = readFormula(readPre(c), f);
            check(ok && some(c) && c.line.how == "asked" && limitIs(c, want),
                  std::string("RD1 ") + name + ": the first read asks (" + counts(c) + "; " + lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
            // RD2
            const uint64_t f1 = query();
            for(int i = 0; i < 5; i++){
                c = readCall(p, outA);
                ok = !c.r && right(ctx, outA, ZA);
                want = readFormula(readPre(c), f1);
                census(c);
                check(ok && none(c) && limitIs(c, want), std::string("RD2 ") + name + " warm read " + std::to_string(i + 1) + ": no query (" + counts(c) +
                      "; " + lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
            }
            if(full){
                // RD3
                addBallast(GiB, "the reads");
                const uint64_t fNow = query();
                c = readCall(p, outA);
                ok = !c.r && right(ctx, outA, ZA);
                want = readFormula(readPre(c), f1);
                check(ok && none(c) && limitIs(c, want),
                      std::string("RD3 ") + name + " with the ballast: no query, the limit of the figure kept (" + counts(c) + "; " + lim(c, want) +
                      "; the free memory now would give " + std::to_string(readFormula(readPre(c), fNow)) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
                // RD4
                f = query();
                c = readCall(pB, outB);
                ok = !c.r && right(ctx, outB, ZB);
                want = readFormula(readPre(c), f);
                check(ok && some(c) && c.line.how == "asked" && limitIs(c, want),
                      std::string("RD4 ") + "B, whose buffers must grow: asks, 1.9.1's plan (" + counts(c) + "; " + lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
                // RD5
                const uint64_t f2 = query();
                for(int i = 0; i < 5; i++){
                    const bool b = i < 3;
                    c = readCall(b ? pB : p, b ? outB : outA);
                    ok = !c.r && right(ctx, b ? outB : outA, b ? ZB : ZA);
                    want = readFormula(readPre(c), f2);
                    const bool isCut = cut(b ? ZB : ZA, stripBytes + 64, want, readFormula(readPre(c), totalMem));
                    census(c);
                    check(ok && asNeeded(c, isCut) && limitIs(c, want), std::string("RD5 warm read of ") + (b ? "B: " : "A: ") +
                          (isCut ? "one query, as the free memory cuts it into more parts (" : "no query (") + counts(c) + "; " +
                          lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
                }
                dropBallast();
            }
            // RD6
            gpuReleaseTiffBuffers();
            f = query();
            c = readCall(p, outA);
            ok = !c.r && right(ctx, outA, ZA);
            want = readFormula(readPre(c), f);
            check(ok && some(c) && limitIs(c, want), std::string("RD6 ") + name + " after gpuReleaseTiffBuffers: asks (" + counts(c) + "; " + lim(c, want) + ")" +
                  (c.r ? ": " + c.err : ok ? "" : ": DIFFERENT data"));
        };
        group(pA, "A", true);
        // RD7: two reads at once, 5 rounds; then two alone, the second asking nothing
        {
            bool allOk = true;
            for(int round = 0; round < 5; round++){
                std::string e1, e2;
                uint8_t r1 = 1, r2 = 1;
                std::thread t([&](){ r1 = gpuReadTiff({GpuTiffRead{pA, {}, (void*)(uintptr_t)outA2}}, false, nullptr, 4, e1); });
                r2 = gpuReadTiff({GpuTiffRead{pA, {}, (void*)(uintptr_t)outA}}, false, nullptr, 4, e2);
                t.join();
                allOk = allOk && !r1 && !r2 && right(ctx, outA, ZA) && right(ctx, outA2, ZA);
                if(r1 || r2) std::printf("RD7 round %d: %s %s\n", round, e1.c_str(), e2.c_str());
            }
            lastLine();
            haveLast = false;
            Call c1 = readCall(pA, outA);
            const uint64_t f = query();
            Call c2 = readCall(pA, outA);
            const bool ok = !c1.r && !c2.r && right(ctx, outA, ZA);
            const uint64_t want = readFormula(readPre(c2), f);
            check(allOk, "RD7 two reads at once on two threads, 5 rounds: every read right");
            check(ok && none(c2) && limitIs(c2, want), "RD7 then two reads alone: the first " + counts(c1) + ", the second asks nothing (" + counts(c2) + "; " +
                  lim(c2, want) + ")" + (c2.r ? ": " + c2.err : ""));
        }
        // RD8: two GPUs
        if(ctx1){
            gpuReleaseTiffBuffers();
            Call c0 = readCall(pA, outA), c1 = readCall(pA, outA_1);
            bool ok = !c0.r && !c1.r && right(ctx, outA, ZA) && right(ctx1, outA_1, ZA);
            int bad = 0;
            std::string seen;
            for(int i = 0; i < 6; i++){
                const bool second = i % 2;
                const Call c = readCall(pA, second ? outA_1 : outA);
                ok = ok && !c.r && right(second ? ctx1 : ctx, second ? outA_1 : outA, ZA);
                if(!none(c)) bad++;
                seen += " [" + counts(c) + "]";
            }
            check(ok && !bad, "RD8 reads of A alternating between two GPUs: no query" + seen);
            const Call g = readCall(pB, outB_1);
            const Call c = readCall(pA, outA);
            ok = !g.r && !c.r && right(ctx1, outB_1, ZB) && right(ctx, outA, ZA);
            check(ok && some(g) && none(c), "RD8 a read of B on the second GPU asks (" + counts(g) + "), the read of A on the first after it asks nothing (" +
                  counts(c) + ")" + (g.r ? ": " + g.err : "") + (c.r ? ": " + c.err : ""));
        }
        else note("one GPU: RD8 not run");
        group(pAl, "A_lzw", false);
        group(pAz, "A_zstd", false);
        group(pAd, "A_deflate", false);

        // Writes of A's data: WR1 (the first, asks), WR2 (5 more, none ask), WR3 (after a release, asks); the first two with
        // the free term binding
        bool zstdOnGpu = false;
        idleCheck("before the writes");
        for(const char* comp : {"none", "lzw", "zstd"}){
            auto readsBack = [&](){
                void* b = readTiffParallelWrapperNoXYFlip(pW.c_str());
                const bool same = b && !std::memcmp(b, data.data(), ZA*slice);
                std::free(b);
                return same;
            };
            auto wpre = [&](const Call &c){
                uint64_t strip = slice;
                TIFF* t = TIFFOpen(pW.c_str(), "r");
                uint32_t rps = 0;
                if(t && TIFFGetField(t, TIFFTAG_ROWSPERSTRIP, &rps) && rps) strip = std::min<uint64_t>(rps, Y)*X*2;
                if(t) TIFFClose(t);
                return pre(false, c.line.gpuZstdWrite, sms, strip);
            };
            gpuReleaseTiffBuffers();
            addBallast(3*GiB, "the writes");
            uint64_t f = query();
            Call c = writeCall(comp);
            bool ok = !c.r && readsBack();
            uint64_t want = writeFormula(wpre(c), f);
            zstdOnGpu = zstdOnGpu || c.line.gpuZstdWrite;
            check(ok && some(c) && c.line.how == "asked" && limitIs(c, want), std::string("WR1 ") + comp + ": the first write asks (" + counts(c) + "; " + lim(c, want) + ")" +
                  (c.r ? ": " + c.err : ok ? "" : ": the file reads back DIFFERENT"));
            const uint64_t f1 = query();
            for(int i = 0; i < 5; i++){
                c = writeCall(comp);
                ok = !c.r && readsBack();
                want = writeFormula(wpre(c), f1);
                const bool isCut = cut(ZA, slice, want, writeFormula(wpre(c), totalMem));
                census(c);
                check(ok && asNeeded(c, isCut) && limitIs(c, want), std::string("WR2 ") + comp + " warm write " + std::to_string(i + 1) + ": " +
                      (isCut ? "one query, as the free memory cuts it into more parts (" : "no query (") + counts(c) + "; " +
                      lim(c, want) + ")" + (c.r ? ": " + c.err : ok ? "" : ": the file reads back DIFFERENT"));
            }
            dropBallast();
            gpuReleaseTiffBuffers();
            f = query();
            c = writeCall(comp);
            ok = !c.r && readsBack();
            want = writeFormula(wpre(c), f);
            check(ok && some(c) && limitIs(c, want), std::string("WR3 ") + comp + " after gpuReleaseTiffBuffers: asks (" + counts(c) + "; " + lim(c, want) + ")" +
                  (c.r ? ": " + c.err : ok ? "" : ": the file reads back DIFFERENT"));
        }
        // WR4: zstd strips packed on the GPU, as if no GPU memory were left for them: copied back one by one
        if(zstdOnGpu){
            for(int k = 0; k < 2; k++){
                setenv("CPPTIFF_GPU_TEST_FAIL", k ? "packalloc:1" : "packalloc:0", 1);
                if(k) setenv("CPPTIFF_GPU_WRITE_PART_MB", "1", 1);
                const Call c = writeCall("zstd");
                unsetenv("CPPTIFF_GPU_TEST_FAIL");
                unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
                void* b = c.r ? nullptr : readTiffParallelWrapperNoXYFlip(pW.c_str());
                const bool same = b && !std::memcmp(b, data.data(), ZA*slice);
                std::free(b);
                check(!c.r && same, std::string("WR4 a zstd write whose part ") + (k ? "1 (parts of 1 MB)" : "0") + " gets no GPU memory for its packed strips: "
                      "they are copied back one by one, and the file reads back as the data" + (c.r ? ": " + c.err : same ? "" : ": DIFFERENT"));
            }
        }
        else note("zstd writes were not compressed on the GPU (no nvCOMP): WR4 not run");
        // CN: the census of the warm steps
        if(driverCounts){
            std::string bad, other;
            for(const auto &kv : warmKeys){
                if(allocKeys.count(kv.first)){
                    if(kv.second >= warmCalls) bad += " [" + keyName(kv.first) + ": " + std::to_string(kv.second) + "]";
                    else other += " [allocation key " + keyName(kv.first) + ": " + std::to_string(kv.second) + "]";
                }
                else other += " [" + keyName(kv.first) + ": " + std::to_string(kv.second) + "]";
            }
            check(bad.empty(), "CN census of " + std::to_string(warmCalls) + " warm calls: no allocation key rose by as many" + (bad.empty() ? "" : ":" + bad));
            note("CN the driver calls of the " + std::to_string(warmCalls) + " warm calls by key:" + (other.empty() ? " none" : other));
        }
    }
    std::fflush(stderr);
    dup2(savedErr, 2);
    std::fclose(ef);
    dropBallast();
    for(CUdeviceptr p : {outA, outA2, outB, dA}) if(p) A->cuMemFree(p);
    if(ctx1){
        A->cuCtxSetCurrent(ctx1);
        A->cuMemFree(outA_1);
        A->cuMemFree(outB_1);
        A->cuCtxSetCurrent(ctx);
    }
    A->cuMemFreeHost(pin);
    for(const std::string &p : {pA, pB, pAl, pAz, pAd, pW}) std::remove(p.c_str());
    std::printf("%d of %d warm-call checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
