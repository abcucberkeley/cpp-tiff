// GPU reads and writes given GPU memory lent for their GPU buffers (GpuTiffScratch, gpureadtiff.h), with blocks from
// cuMemAlloc (Linux, an NVIDIA GPU; skipped without one, and elsewhere): gpuLendTest <dir>. Reads and writes go in
// parts of 8 MB (CPPTIFF_GPU_PART_MAX_MB=8, CPPTIFF_GPU_WRITE_PART_MB=8, set here, but for X5): several parts, two in
// flight, laid out from both ends of a block. The files: a 128 MiB stack (64 slices of 1024 x 1024, 16 bits) in zstd,
// LZW and uncompressed, written by the CPU writer; the writes write its data from GPU memory.
//   L1 a read and a write with no block and keep false: the values, the device's free memory after as before (within
//      2 MiB: the buffers they made are freed at their end); needed reported, used 0
//   L2 5 warm reads and 5 warm writes (zstd, LZW in MATLAB's layout, none) with a block of what they needed: the values,
//      used > 0 and needed <= bytes, the free memory as before (within 1 MiB: see steady), no allocation key of the driver
//      risen
//   L3 a block a third of needed: the values, needed > bytes, the free memory as before
//   L9 a block of one part, not two, the device full: the values, nothing made of its own, no part cut (each part's
//      place given back once its work has ended, so the block is empty for the part after)
//   L4 keep true with no block: the device's free memory after as after a call with no scratch (the slots keep it)
//   L5 a small keep-true read, a lent read, the small read again: the slots' buffers as they were (the profile line's
//      "its slots hold"), and the second small read allocates nothing
//   L6 a block of pinned host memory, and of another CUDA context (cuCtxCreate): the read and the write fail before
//      anything is queued (out unchanged, the file not made, nothing allocated), saying why ("(GpuTiffScratch) is not ...")
//   L7 40 warm lent calls (20 reads, 20 writes) make no allocation, free or free-memory control call of the driver:
//      counted by this executable's own ioctl (exported, so that the driver library's calls of ioctl come here; x86-64
//      Linux), by request and command, calibrated by 16 cuMemGetInfo calls and 8 allocations and frees (as
//      tests/gpuwarm.cpp counts them), and by the library's own count of its queries (the profile line)
//   L8 a lent read that times out (CPPTIFF_GPU_TIMEOUT 1 us, behind a kernel that holds every multiprocessor): its error
//      says its work may still write into out; gpuReleaseTiffBuffers() then leaves the block readable and writable; once
//      the work has ended, reads work again with the same block
//   L10 calls whose reservations the driver refuses although it reports the memory free (test hooks) end, after few
//      tries: a zstd write refused nvCOMP's temporary memory compresses on the host; a write or a read refused every
//      buffer fails with the error for want of GPU memory; with no block and with no scratch, and with another call
//      found under way at each reservation (a write with no block tried its plan again without end); without nvCOMP
//      only the cases of every buffer refused
//   L11 a zstd write with no block made while a read is under way keeps the buffers it makes in its slots: the next
//      write like it allocates nothing and compresses on the GPU with them; once the read has ended they are free again,
//      and a write like them that ends alone leaves the free memory as it was
//   L16 what a write with no block says of itself as it takes its slots, by the pinned memory other writes then make (the
//      driver's control calls for pinned memory): (a) a write whose parts are staged as they are takes the pair that
//      holds such staging, not the one with the biggest buffer; (b) a zstd write that the GPU compressed in buffers it made
//      in its slots marks them, and the next one takes them again, so that a write staging its parts as they are, beside
//      it, finds its own pair free; neither pins anything
//   L12 one zstd write with no block at a time over 25 levels of free memory around what its GPU route needs: on the
//      GPU with its parts as planned (its buffers in its slots) or halved (buffers of its own), never smaller, 8 MiB of
//      the device left beside them, else on the host at once; every file right, nothing kept after
//   L13 two zstd writes with no block that end together (a test hook holds each 0.3 s after its frees): nothing of
//      theirs is left on the device once both have returned
//   L14 a zstd write with no block refused its third buffer (test hook) while a read is under way: its parts cut, what it
//      made in its slots becomes its own and serves the cut parts; it compresses on the host, its slots hold no GPU
//      memory at its end, the file is right, and a write alone after the read leaves the free memory as it found it; in
//      C order and in MATLAB's layout
//   L15 with CPPTIFF_GPU_STRICT=1, one zstd write with no block at a time over 18 levels of free memory around what its
//      GPU route needs: on the GPU (also with less than 8 MiB of the device left beside its buffers, as a write with no
//      scratch would be, its packed strips' buffer made too) or failing with the STRICT error, never on the host; every
//      file written right
//   L17 while two zstd writes hold lent blocks and the device is full, writes with no block are refused memory and
//      compress on the host; once one of the two has ended, a write lent a block compresses on the host too, by the offer a
//      refused one left, allocating nothing and reporting needed 0, its file right, in C order and in MATLAB's layout; not
//      with CPPTIFF_GPU_STRICT=1, which leaves the offer; and with no offer left the next one is on the GPU
//      (the two writes are held by kernels of the test's own; if the first stands behind the other's kernel, which the driver
//      may do to it (a note says so), all of it is run again, three times at most; if it is not back within 10 s of its kernel
//      being told to stop for any other reason, or a third time for that one, one failure says what the kernels saw and
//      which held it, and the rest of L17, and L19, are left out)
//   L18 a write lent a block that ends after a write with no block, whose GPU buffers it then frees: it does not ask the
//      driver for the free memory, and the figure the next write plans by is no less than what the driver says then, and at
//      most 2 MiB a buffer more
//   L19 strips taller than nvCOMP compresses in one frame (a file of 4.3 GB with rows of 32,800 bytes; where the GPU has
//      room for it), of a write refused memory and of one that takes its offer: the CPU writer's 512 rows, not the GPU's 511
//   L20 on a full GPU, a zstd write lent a block asks the free memory before it makes anything outside it, its packed
//      strips' room too, and makes nothing there is no room for; its file is the one a write in one part makes, byte for byte
//   L21 a zstd write lent a block that fails, or times out, once its packed strips' staging has been made ahead: the next
//      write is right and uses that staging
//   L22 a zstd write of zeros, lent a block that has room for its part as it is beside the five, once one like it has been
//      written: it pins ahead what its strips take, not the part, so that a write that stages 40 MiB next pins them anew
//   L23 a zstd write lent a block, its slots empty, while a kernel of 6 s on another stream fills the GPU, with a limit of
//      2 s: what it pins once its work is queued does not wait for the GPU, and it fails at the limit; the next write is right
//   X1 a new context's first zstd read (cuCtxCreate: nvCOMP starts anew there), lent a block of what it needs, with 40
//      MiB free on the device: the sized error with the give-back words (nvCOMP's start needs memory free on the device,
//      beside the block, and is not tried); the same call again: right, decoded on the host; a third: on the host, no
//      words; with the memory back, a second later, the read is right and nvCOMP's
//   X1n (n5) in X1's context, the memory back: a zstd write lent a block of the needed that the host-routed write X1w
//      reported (the host route's) runs right on the GPU, with no failure, wait or shortness, and reports more needed
//   X1c in another new context, with 40 MiB free: a lent read gets the give-back words, then a read that lends
//      nothing finds the start short and starts the short second; the memory given back (the wrapper's give-back), the
//      lent read again within that second plans nvCOMP's start, which it now has room for: right, and nvCOMP's
//   X2a in a new context with 40 MiB free, a read whose caller says its allocators cache nothing (nothingCached,
//      no block, keep false): right in one call, decoded on the host, needed less than the GPU route's; then a lent read
//      without it still gets the give-back words (nothing used up)
//   X2b the same with keep true
//   X2c a zstd write with nothingCached, 3 MiB free, the library set up in its context before (as X1w): compressed
//      on the host in one call; then one without it gets the compressor's give-back words
//   X2d in the short second a read with nothingCached asks no more free memory than a read with no scratch there
//   X2e a lent read without it: the give-back words, then made again on the host it reports that route's need, less
//      than the GPU route's
//   X2f the startShort each of X2a, X2b, X2c and X2e's read made again reported (true), and a read at ease's (false)
//   X2h a zstd write with nothingCached that finds the start's reserve gone after its route check (test hook startgap:0;
//      with nvCOMP 5, whose start is its first compression, the memory for its buffers there and the start's not):
//      compressed on the host, startShort said
//   X2i a read and a write with nothingCached that went to the CPU for want of nvCOMP's start and then fail (test hooks
//      part:0 and writepart:0): startShort said all the same; a read that fails at ease does not say it
//   X8 what a lent read asks for, by its strips and CPUs (GpuTiffScratch's point 12), each in a new context: a, 40 MiB
//      free, keep false and true: 256 zstd strips on 3 CPUs right on the host in one call, in the block, twice, nothing
//      asked; on 2 CPUs the give-back words; b, with CPPTIFF_GPU_STRICT=1 also on 3; c, room for the start and 8 MiB: on
//      3 CPUs on the host, on 2 nvCOMP's, and then on 3 too; d, the device free: nvCOMP's; e, 256 strips of 512 KiB: on 5
//      CPUs on the host, on 4 the words; f, a read once nvCOMP has started does not ask which CPUs it may run on; g, 8
//      threads on 3 CPUs and on 2; h, zstd and deflate in one call: asked where either is worth it; i, less free than its
//      parts need: in the block, no part cut, and no wait for a read under way beside it; j, kinds of read in one context, nvCOMP started by the give-back asked of one worth
//      it: those that are not stay on the CPU, of either codec, until other memory comes free; k, asked for nothing given: those
//      not worth it ask for no free memory in the short second, one worth it once; l, memory given back with nobody asked;
//      m, the room that ends that: what a read that lends nothing needs there, more than the start and the lent read's
//      part; n, memory given back while the free memory's figure is forgotten: what was free before it still counts
//   X9 lent reads that ask for nothing with room for nvCOMP's start but not for their buffers beside it: a, the third asks for
//      no free memory, one passed no scratch then and one 1.1 s later do; b, a strict one fails; c, one of a single slice
//      starts nvCOMP; d, after two beside a read under way the next asks too
//   X2 a zstd write lent what it needed: no allocation; lent 1 MiB less (the five fit, its packed strips not beside
//      them): a buffer of its own, the free memory after as before; that with CPPTIFF_GPU_TEST_FAIL=packalloc:0 (part
//      0's strips copied back one by one): the file reads right each time. Where the host compresses, whose write needs
//      its tables only, a few KiB: lent 4 KiB, which cannot hold them
//   X3 an LZW read decoded on the host (CPPTIFF_GPU_LZW=0) lent: the values, and warm calls allocate nothing, pinned
//      memory included
//   X4 a zstd write with next to nothing free and no block, which compresses on the host: its needed is at least what
//      the same write reports at ease, and at most that and its biggest part's bytes (the GPU route's need)
//   X5 a read of 262,144 one-row LZW strips of 1 KiB (64 slices of 4096 x 1024, 8 bits, written with libtiff), at its
//      parts' default limit, lent what it needed: right, and warm calls allocate nothing (needed holds its statuses' buffer)
//   X6 a tiled write with a scratch: needed 0 and used 0; a batch of 8 files lent one block: right, no allocation when
//      warm; a big-endian file lent: right
//   X7 a lent read in a child made by fork() after the parent used CUDA: the error a read without a block has there,
//      needed 0
#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#if defined(__linux__)
#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include "gpu/cudaapi.h"
#include "tiffio.h"

using namespace ctcuda;

// ---- the driver's control calls, counted by key: (kind << 44) | (request number << 32) | command or class
#if defined(__x86_64__)
#define CT_COUNT_IOCTL 1
namespace {
std::atomic<int> countOn{0};
const int NKeys = 4096;
struct KeyCount { std::atomic<uint64_t> key; std::atomic<uint64_t> n; };
KeyCount keyCounts[NKeys];
std::atomic<unsigned long long> uvmDev{0};
void countKey(uint64_t key){
    const uint64_t h = (key*0x9E3779B97F4A7C15ull) >> 52;
    for(int i = 0; i < NKeys; i++){
        KeyCount &s = keyCounts[(h + (uint64_t)i) % NKeys];
        uint64_t k = s.key.load();
        if(k == 0){
            uint64_t zero = 0;
            k = s.key.compare_exchange_strong(zero, key) ? key : zero;
        }
        if(k == key){ s.n++; return; }
    }
}
}  // namespace
// (which CPUs this process may run on, as omp_get_num_procs asks each time: OpenMP's calls resolve to this one, the
// executable's; counted, and answered with cpusGiven CPUs where that is not 0)
std::atomic<unsigned> cpuAsks{0}, cpusGiven{0};
// (a thread with holdHere set is held in it, holdState 1, until holdState is 2 or for 20 s)
std::atomic<int> holdState{0};
thread_local bool holdHere = false;
extern "C" int pthread_getaffinity_np(pthread_t t, size_t n, cpu_set_t* s) noexcept {
    cpuAsks++;
    if(holdHere){
        holdHere = false;
        holdState = 1;
        for(int i = 0; i < 20000 && holdState != 2; i++) usleep(1000);
        holdState = 2;
    }
    if(const unsigned give = cpusGiven){
        CPU_ZERO_S(n, s);
        for(unsigned i = 0; i < give; i++) CPU_SET_S(i, n, s);
        return 0;
    }
    typedef int (*Real)(pthread_t, size_t, cpu_set_t*);
    static const Real real = (Real)dlsym(RTLD_NEXT, "pthread_getaffinity_np");
    return real ? real(t, n, s) : ENOSYS;
}
// (the driver library's calls of ioctl resolve to this one, the executable's; every call is forwarded unchanged)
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
uint64_t risen(const Counts &b, const Counts &a, const std::set<uint64_t> &keys){
    uint64_t n = 0;
    for(const auto &kv : b){
        if(!keys.count(kv.first)) continue;
        auto it = a.find(kv.first);
        const uint64_t was = it == a.end() ? 0 : it->second;
        if(kv.second > was) n += kv.second - was;
    }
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
std::string mib(uint64_t b){ char t[32]; std::snprintf(t, sizeof t, "%.1f MiB", (double)b/MiB); return t; }
bool has(const std::string &s, const char* w){ return s.find(w) != std::string::npos; }

// ---- the profile lines (stderr, sent to a file for the whole run)
std::string errPath;
long errAt = 0;
struct Line {
    bool found = false, lentFound = false;
    unsigned long long queries = 0;
    double room = 0, used = 0, needed = 0, own = 0, slots = 0, nvMB = 0;
    std::string text;
};
// The profile line of the call just made (the last one written since the call before)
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
            x.found = true;
            x.text = ln;
            char how[64] = {0};
            unsigned long long lim = 0, fr = 0;
            std::sscanf(ln.c_str() + p, "; parts of at most %llu bytes (free memory %llu bytes, %63[^)]); %llu free-memory queries so far",
                        &lim, &fr, how, &x.queries);
            const size_t l = ln.find(" | lent ");
            if(l != std::string::npos){
                const size_t c = ln.find(": used ", l);
                x.lentFound = std::sscanf(ln.c_str() + l, " | lent %lf", &x.room) == 1 && c != std::string::npos &&
                              std::sscanf(ln.c_str() + c, ": used %lf, needed %lf, made its own %lf MiB; its slots hold %lf MiB",
                                          &x.used, &x.needed, &x.own, &x.slots) == 4;
            }
            const size_t r = ln.find(" parts; ");
            if(r != std::string::npos) std::sscanf(ln.c_str() + r, " parts; %*f MB stored as is, %lf MB for nvCOMP", &x.nvMB);
            L = x;
        }
        else if(!ln.empty() && ln.rfind("cpptiff test hook", 0) != 0) std::printf("stderr: %s\n", ln.c_str());
    }
    return L;
}
}  // namespace

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("GPU lending tests skipped: %s\n", why.c_str()); return 77; }
    A = api(&why);
    if(!A){ std::printf("GPU lending tests skipped: %s\n", why.c_str()); return 77; }
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    int sms = 1;
    A->cuDeviceGetAttribute(&sms, 16, dev);
    auto freeNow = [&](){
        size_t f = 0, t = 0;
        ck(A->cuMemGetInfo(&f, &t), "cuMemGetInfo");
        return (uint64_t)f;
    };
    size_t free0 = 0, totalMem = 0;
    ck(A->cuMemGetInfo(&free0, &totalMem), "cuMemGetInfo");
    if(free0 < 4*GiB){
        std::printf("GPU lending tests skipped: %s of %s free (another process is using the GPU; 4 GiB needed)\n", mib(free0).c_str(), mib(totalMem).c_str());
        return 77;
    }
    // (no context of the library's yet, and devices there are not: nothing happens)
    for(const int d : {0, -1, 99}) gpuTiffGaveBack(d);
    std::printf("GPU lending tests: %d multiprocessors, %s of %s free\n", sms, mib(free0).c_str(), mib(totalMem).c_str());
    setenv("CPPTIFF_GPU_PART_MAX_MB", "8", 1);
    setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
    setenv("CPPTIFF_GPU_TIMEOUT", "30", 1);

    // Calibration: the keys of the driver's free-memory query, and of allocations and frees (GPU and pinned memory)
    std::set<uint64_t> freeKeys, allocKeys;
    bool driverCounts = false;
#ifdef CT_COUNT_IOCTL
    countOn = 1;
    {
        Counts s0 = snap();
        for(int i = 0; i < 16; i++) freeNow();
        Counts s1 = snap();
        for(const auto &kv : s1){
            const uint64_t was = s0.count(kv.first) ? s0.at(kv.first) : 0;
            const uint64_t d = kv.second - was;
            if(d >= 16 && d % 16 == 0 && d <= 64) freeKeys.insert(kv.first);
        }
        s0 = snap();
        for(int i = 0; i < 8; i++){
            CUdeviceptr p = 0;
            ck(A->cuMemAlloc(&p, 64*MiB), "cuMemAlloc");
            ck(A->cuMemFree(p), "cuMemFree");
            void* h = nullptr;
            ck(A->cuMemHostAlloc(&h, 16*MiB, 0), "cuMemHostAlloc");
            ck(A->cuMemFreeHost(h), "cuMemFreeHost");
        }
        s1 = snap();
        for(const auto &kv : s1){
            const uint64_t was = s0.count(kv.first) ? s0.at(kv.first) : 0;
            if(kv.second - was >= 8 && !freeKeys.count(kv.first)) allocKeys.insert(kv.first);
        }
        driverCounts = !freeKeys.empty() && !allocKeys.empty();
        std::printf("calibration: %zu free-memory keys, %zu allocation keys\n", freeKeys.size(), allocKeys.size());
    }
#endif
    if(!driverCounts) note("the driver's control calls are not visible to this test: allocations counted by the free memory only");
    std::set<uint64_t> controlKeys = freeKeys;
    controlKeys.insert(allocKeys.begin(), allocKeys.end());

    // The files (the CPU writer)
    const uint64_t X = 1024, Y = 1024, Z = 64, slice = X*Y*2, bytes = Z*slice;
    std::vector<uint16_t> data(X*Y*Z);
    {
        uint32_t s = 12345;
        for(uint64_t i = 0; i < data.size(); i++){ s = s*1664525u + 1013904223u; data[i] = (uint16_t)((i % 3001) + ((s >> 24) & 15)); }
    }
    const std::string pZ = dir + "/gl_zstd.tif", pL = dir + "/gl_lzw.tif", pU = dir + "/gl_none.tif", pW = dir + "/gl_write.tif",
                      pV = dir + "/gl_nv.tif", pT = dir + "/gl_tiled.tif", pR = dir + "/gl_rows.tif", pBE = dir + "/gl_be.tif",
                      errFile = dir + "/gl_stderr.txt";
    std::vector<std::string> pS;
    bool wrote = !writeTiffParallelHelper(pZ.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "zstd", 1, 0, 1) &&
                 !writeTiffParallelHelper(pL.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "lzw", 1, 0, 1) &&
                 !writeTiffParallelHelper(pU.c_str(), data.data(), 16, "w", X, Y, Z, 0, false, "none", 1, 0, 1) &&
                 !writeTiffParallelHelper(pV.c_str(), data.data(), 16, "w", X, Y, 2, 0, false, "zstd", 1, 0, 1);
    for(int i = 0; i < 8 && wrote; i++){
        pS.push_back(dir + "/gl_small" + std::to_string(i) + ".tif");
        wrote = !writeTiffParallelHelper(pS.back().c_str(), data.data() + (uint64_t)i*8*X*Y, 16, "w", X, Y, 8, 0, false, i % 2 ? "lzw" : "zstd", 1, 0, 1);
    }
    // (X5: 64 slices of 4096 x 1024 8-bit pixels, one row a strip, LZW; X6: a big-endian zstd file, 8 slices)
    const uint64_t RX = 1024, RY = 4096, RZ = 64;
    std::vector<uint8_t> rows(RX*RY*RZ);
    for(uint64_t i = 0; i < rows.size(); i++) rows[i] = (uint8_t)((i*7 + i/RX) % 251);
    for(const int which : {0, 1}){
        if(!wrote) break;
        const bool big = which == 1;
        TIFF* t = TIFFOpen((big ? pBE : pR).c_str(), big ? "wb" : "w");
        const uint64_t x = big ? X : RX, y = big ? Y : RY, zz = big ? 8 : RZ;
        for(uint64_t z = 0; t && wrote && z < zz; z++){
            wrote = TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)x) && TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)y) &&
                    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, big ? 16 : 8) && TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                    TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, big ? (uint32_t)64 : (uint32_t)1) &&
                    TIFFSetField(t, TIFFTAG_COMPRESSION, big ? COMPRESSION_ZSTD : COMPRESSION_LZW) &&
                    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) && TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
                    TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
            const uint64_t strips = big ? (y + 63)/64 : y, sb = (big ? 64 : 1)*x*(big ? 2 : 1);
            std::vector<uint8_t> one(sb);
            for(uint64_t s = 0; wrote && s < strips; s++){
                // (a copy: libtiff swaps the bytes of a big-endian file's strips in the buffer it is given)
                const uint8_t* src = big ? (const uint8_t*)(data.data() + z*X*Y) + s*sb : rows.data() + (z*y + s)*x;
                std::memcpy(one.data(), src, sb);
                wrote = TIFFWriteEncodedStrip(t, (uint32_t)s, one.data(), (tmsize_t)sb) == (tmsize_t)sb;
            }
            wrote = wrote && TIFFWriteDirectory(t);
        }
        if(t) TIFFClose(t);
        else wrote = false;
    }
    if(!wrote){ std::printf("FAIL  the files could not be written\n"); return 1; }

    // Every GPU allocation of the test's own but the blocks and fills, before the first library call
    auto alloc = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); return p; };
    const CUdeviceptr out1 = alloc(bytes), dW = alloc(bytes), outR = alloc(RX*RY*RZ), outB = alloc(8*slice);
    std::vector<CUdeviceptr> outS;
    for(int i = 0; i < 8; i++) outS.push_back(alloc(8*slice));
    ck(A->cuMemcpyHtoDAsync(dW, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    std::vector<uint8_t> back(RX*RY*RZ > bytes ? RX*RY*RZ : bytes);
    auto right = [&](CUdeviceptr out, const void* want, uint64_t n){
        ck(A->cuMemcpyDtoHAsync(back.data(), out, n, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        return !std::memcmp(back.data(), want, n);
    };
    auto blank = [&](CUdeviceptr out, uint64_t n){
        ck(A->cuMemsetD8Async(out, 0xab, n, nullptr), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    };
    auto fillTo = [&](uint64_t target){
        std::vector<CUdeviceptr> blocks;
        for(uint64_t step = GiB; step >= MiB; ){
            CUdeviceptr p = 0;
            if(freeNow() < target + step || A->cuMemAlloc(&p, step)){ step /= 2; continue; }
            blocks.push_back(p);
        }
        return blocks;
    };
    auto unfill = [&](std::vector<CUdeviceptr> &blocks){ for(CUdeviceptr p : blocks) A->cuMemFree(p); blocks.clear(); };

    // stderr to a file for the whole run (CPPTIFF_GPU_PROFILE's lines)
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    errPath = errFile;
    std::fflush(stderr);
    FILE* ef = std::fopen(errPath.c_str(), "w");
    if(!ef){ std::printf("FAIL  cannot write %s\n", errPath.c_str()); return 1; }
    dup2(fileno(ef), 2);

    std::string err;
    Line line;
    // (a lent block of n bytes, of the test's own: 0 for none; freed by the caller)
    auto block = [&](uint64_t n){ return n ? alloc(n) : (CUdeviceptr)0; };
    auto scratchOf = [](CUdeviceptr b, uint64_t n, bool keep){
        GpuTiffScratch s;
        s.base = (void*)(uintptr_t)b;
        s.bytes = b ? n : 0;
        s.keep = keep;
        return s;
    };
    auto read = [&](const std::string &p, CUdeviceptr out, uint64_t n, GpuTiffScratch* s){
        blank(out, n);
        err.clear();
        const uint8_t r = gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, false, nullptr, 8, err, s);
        line = lastLine();
        return r;
    };
    // (the write kinds: zstd, LZW in MATLAB's layout, none)
    struct WK { const char* comp; bool flip; };
    const WK wks[3] = {{"zstd", false}, {"lzw", true}, {"none", false}};
    auto write = [&](const WK &k, GpuTiffScratch* s){
        std::remove(pW.c_str());
        err.clear();
        const uint8_t r = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, k.comp, "w", k.flip, 0, nullptr, 8, err, s);
        line = lastLine();
        return r;
    };
    // (a written file read back on the CPU; MATLAB's layout read back in it)
    auto readsBack = [&](const std::string &p, bool flip){
        void* b = flip ? readTiffParallelWrapper(p.c_str()) : readTiffParallelWrapperNoXYFlip(p.c_str());
        const bool same = b && !std::memcmp(b, data.data(), bytes);
        std::free(b);
        return same;
    };
    auto near = [](uint64_t a, uint64_t b){ return (a > b ? a - b : b - a) <= 2*MiB; };
    // (the free memory unchanged, for calls that must take and leave none: a buffer of the library's moves the figure by
    // 2 MiB or more, or not at all, and other programs of the machine can move it by 64 KiB steps)
    auto steady = [](uint64_t a, uint64_t b){ return (a > b ? a - b : b - a) < MiB; };
    const char* rk[3] = {"zstd", "lzw", "none"};
    const std::string rp[3] = {pZ, pL, pU};

    // Warm-up: the context set up, the kernels loaded and nvCOMP started, with no scratch; then the library's buffers freed
    if(read(pZ, out1, bytes, nullptr) || !right(out1, data.data(), bytes) || write(wks[0], nullptr) || !readsBack(pW, false)){
        std::printf("FAIL  the warm-up: %s\n", err.c_str());
        return 1;
    }
    const bool zstdOnGpu = has(line.text, "zstd on the GPU");
    if(read(pZ, out1, bytes, nullptr)){ std::printf("FAIL  the warm-up: %s\n", err.c_str()); return 1; }
    const bool nvRead = line.nvMB > 0;
    gpuReleaseTiffBuffers();

    // L1
    uint64_t needR[3] = {0, 0, 0}, needW[3] = {0, 0, 0};
    for(int i = 0; i < 3; i++){
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint64_t f0 = freeNow();
        const uint8_t r = read(rp[i], out1, bytes, &s);
        const uint64_t f1 = freeNow();
        needR[i] = s.needed;
        check(!r && right(out1, data.data(), bytes) && near(f0, f1) && s.needed > 0 && s.used == 0,
              std::string("L1 a ") + rk[i] + " read with no block, keep false: free " + mib(f0) + " before, " + mib(f1) + " after; needed " +
              mib(s.needed) + ", used " + mib(s.used) + (r ? ": " + err : ""));
    }
    for(int i = 0; i < 3; i++){
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint64_t f0 = freeNow();
        const uint8_t r = write(wks[i], &s);
        const uint64_t f1 = freeNow();
        needW[i] = s.needed;
        check(!r && readsBack(pW, wks[i].flip) && near(f0, f1) && s.needed > 0 && s.used == 0,
              std::string("L1 a ") + wks[i].comp + (wks[i].flip ? " (MATLAB's layout)" : "") + " write with no block, keep false: free " + mib(f0) +
              " before, " + mib(f1) + " after; needed " + mib(s.needed) + (r ? ": " + err : ""));
    }

    // L2: 5 warm calls of each kind with a block of what it needed (a first lent call of each, not counted)
    for(int i = 0; i < 3; i++){
        const CUdeviceptr b = block(needR[i]);
        GpuTiffScratch s = scratchOf(b, needR[i], false);
        read(rp[i], out1, bytes, &s);
        const uint64_t f0 = freeNow();
        const Counts c0 = snap();
        int good = 0;
        uint64_t used = 0, needed = 0;
        for(int k = 0; k < 5; k++){
            s = scratchOf(b, needR[i], false);
            good += !read(rp[i], out1, bytes, &s) && right(out1, data.data(), bytes);
            used = std::max(used, s.used);
            needed = std::max(needed, s.needed);
        }
        const uint64_t rose = risen(snap(), c0, allocKeys), f1 = freeNow();
        check(good == 5 && used > 0 && needed <= needR[i] && steady(f0, f1) && rose == 0,
              std::string("L2 5 warm ") + rk[i] + " reads lent " + mib(needR[i]) + ": right in " + std::to_string(good) + "; used " + mib(used) +
              ", needed " + mib(needed) + "; free " + mib(f0) + " before, " + mib(f1) + " after; " + std::to_string(rose) + " allocation control calls" +
              (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }
    for(int i = 0; i < 3; i++){
        const CUdeviceptr b = block(needW[i]);
        GpuTiffScratch s = scratchOf(b, needW[i], false);
        write(wks[i], &s);
        const uint64_t f0 = freeNow();
        const Counts c0 = snap();
        int good = 0;
        uint64_t used = 0, needed = 0;
        for(int k = 0; k < 5; k++){
            s = scratchOf(b, needW[i], false);
            good += !write(wks[i], &s) && readsBack(pW, wks[i].flip);
            used = std::max(used, s.used);
            needed = std::max(needed, s.needed);
        }
        const uint64_t rose = risen(snap(), c0, allocKeys), f1 = freeNow();
        check(good == 5 && used > 0 && needed <= needW[i] && steady(f0, f1) && rose == 0,
              std::string("L2 5 warm ") + wks[i].comp + (wks[i].flip ? " (MATLAB's layout)" : "") + " writes lent " + mib(needW[i]) + ": right in " +
              std::to_string(good) + "; used " + mib(used) + ", needed " + mib(needed) + "; free " + mib(f0) + " before, " + mib(f1) + " after; " +
              std::to_string(rose) + " allocation control calls" + (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }

    // L3: a block a third of needed
    {
        const CUdeviceptr b = block(needR[0]/3);
        GpuTiffScratch s = scratchOf(b, needR[0]/3, false);
        const uint64_t f0 = freeNow();
        const uint8_t r = read(pZ, out1, bytes, &s);
        const uint64_t f1 = freeNow();
        check(!r && right(out1, data.data(), bytes) && s.needed > s.bytes && near(f0, f1),
              "L3 a zstd read lent a third of what it needs (" + mib(s.bytes) + "): right, needed " + mib(s.needed) + "; free " + mib(f0) +
              " before, " + mib(f1) + " after" + (r ? ": " + err : ""));
        GpuTiffScratch w = scratchOf(b, needR[0]/3, false);
        const uint64_t g0 = freeNow();
        const uint8_t rw = write(wks[0], &w);
        const uint64_t g1 = freeNow();
        check(!rw && readsBack(pW, false) && near(g0, g1), "L3 a zstd write lent " + mib(w.bytes) + " (it needs " + mib(w.needed) + "): right; free " +
              mib(g0) + " before, " + mib(g1) + " after" + (rw ? ": " + err : ""));
        A->cuMemFree(b);
    }

    // L9: a zstd read of many parts lent a block that holds one part but not two, the device filled so that the read can
    // make no buffers of its own: once both slots' work has ended the block is empty (checkSlot gives each part's place
    // back), so the next part goes there whole, one part in flight: the values right, nothing made of its own, used
    // within the block, and no part cut
    {
        gpuReleaseTiffBuffers();
        const uint64_t nb = needR[0]*3/5;
        const CUdeviceptr b = block(nb);
        std::vector<CUdeviceptr> fill = fillTo(4*MiB);
        GpuTiffScratch s = scratchOf(b, nb, false);
        const uint8_t r = read(pZ, out1, bytes, &s);
        unfill(fill);
        const bool cut = has(line.text, "(down to");
        check(!r && right(out1, data.data(), bytes) && line.own == 0 && s.used <= nb && !cut,
              "L9 a zstd read lent a block of one part, not two (" + mib(nb) + " of the " + mib(needR[0]) + " two parts need), the device full: " +
              (r ? "FAILED: " + err.substr(0, 160) : std::string(right(out1, data.data(), bytes) ? "right" : "WRONG")) + ", made its own " +
              std::to_string(line.own) + " MiB, used " + mib(s.used) + (cut ? ", parts CUT" : ", no part cut"));
        A->cuMemFree(b);
    }

    // L4: keep true with no block keeps what a call with no scratch keeps
    {
        gpuReleaseTiffBuffers();
        uint64_t f0 = freeNow();
        const uint8_t r0 = read(pZ, out1, bytes, nullptr);
        const uint64_t keptNone = f0 - freeNow();
        gpuReleaseTiffBuffers();
        GpuTiffScratch s = scratchOf(0, 0, true);
        f0 = freeNow();
        const uint8_t r1 = read(pZ, out1, bytes, &s);
        const uint64_t keptKeep = f0 - freeNow();
        check(!r0 && !r1 && right(out1, data.data(), bytes) && near(keptNone, keptKeep) && keptKeep > 8*MiB && s.needed > 0,
              "L4 keep true, no block: the slots keep " + mib(keptKeep) + " (no scratch: " + mib(keptNone) + "); needed " + mib(s.needed) +
              ((r0 || r1) ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }

    // L5: a small keep-true read, a lent read, the small read again
    {
        GpuTiffScratch s = scratchOf(0, 0, true);
        read(pS[0], outS[0], 8*slice, &s);
        read(pS[0], outS[0], 8*slice, &s);
        const double hold0 = line.slots;
        const CUdeviceptr b = block(needR[0]);
        GpuTiffScratch l = scratchOf(b, needR[0], false);
        const uint8_t rl = read(pZ, out1, bytes, &l);
        const double hold1 = line.slots;
        const Counts c0 = snap();
        s = scratchOf(0, 0, true);
        const uint8_t r2 = read(pS[0], outS[0], 8*slice, &s);
        const uint64_t rose = risen(snap(), c0, allocKeys);
        const double hold2 = line.slots;
        check(!rl && !r2 && right(out1, data.data(), bytes) && right(outS[0], data.data(), 8*slice) && line.lentFound && hold0 > 0 &&
              hold1 == hold0 && hold2 == hold0 && rose == 0,
              "L5 a small keep-true read, a lent read, the small read again: its slots hold " + std::to_string(hold0) + ", " + std::to_string(hold1) +
              ", " + std::to_string(hold2) + " MiB; the second small read made " + std::to_string(rose) + " allocation control calls" + (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }

    // L6: a block of pinned host memory, and of another context
    {
        void* host = nullptr;
        ck(A->cuMemHostAlloc(&host, 64*MiB, 0), "cuMemHostAlloc");
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const CtxCreate create = drv ? (CtxCreate)dlsym(drv, "cuCtxCreate_v2") : nullptr;
        const CtxDestroy destroy = drv ? (CtxDestroy)dlsym(drv, "cuCtxDestroy_v2") : nullptr;
        CUcontext other = nullptr;
        CUdeviceptr ob = 0;
        if(create && destroy && !create(&other, 0, dev)){
            ck(A->cuMemAlloc(&ob, 64*MiB), "cuMemAlloc");
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        }
        else note("L6 another context: no cuCtxCreate");
        int good = 0, tried = 0;
        std::string seen;
        for(const int which : {0, 1}){
            if(which == 1 && !ob) continue;
            const void* base = which ? (const void*)(uintptr_t)ob : host;
            const char* word = which ? "(GpuTiffScratch) is not on the GPU of the call's memory (another CUDA context)" : "(GpuTiffScratch) is not GPU device memory";
            GpuTiffScratch s;
            s.base = const_cast<void*>(base);
            s.bytes = 64*MiB;
            blank(out1, bytes);
            const uint64_t f0 = freeNow();
            err.clear();
            const uint8_t r = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, nullptr, 8, err, &s);
            lastLine();
            std::vector<uint8_t> ab(bytes, 0xab);
            const bool untouched = right(out1, ab.data(), bytes);
            const bool readOk = r && untouched && has(err, word) && err.rfind("GPU read: the GPU memory lent to this read", 0) == 0 && steady(freeNow(), f0);
            std::remove(pW.c_str());
            std::string werr;
            s.base = const_cast<void*>(base);
            const uint8_t rw = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, werr, &s);
            lastLine();
            FILE* made = std::fopen(pW.c_str(), "rb");
            if(made) std::fclose(made);
            const bool writeOk = rw && !made && has(werr, word) && werr.rfind("GPU write of \"", 0) == 0 && has(werr, "the GPU memory lent to this write");
            tried++;
            good += readOk && writeOk;
            seen += " [" + err.substr(0, 150) + " | " + werr.substr(0, 180) + "]";
        }
        check(tried >= 1 && good == tried, "L6 a block of pinned host memory" + std::string(ob ? " and of another context" : "") +
              ": the read and the write fail before anything is queued, out unchanged, nothing allocated, the file not made:" + seen);
        if(ob){
            ck(A->cuCtxSetCurrent(other), "cuCtxSetCurrent");
            A->cuMemFree(ob);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(other);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        }
        A->cuMemFreeHost(host);
    }

    // L7: 40 warm lent calls make no allocation, free or free-memory control call
    {
        const uint64_t nb = std::max(needR[0], needW[0]);
        const CUdeviceptr b = block(nb);
        GpuTiffScratch s = scratchOf(b, nb, false);
        read(pZ, out1, bytes, &s);
        s = scratchOf(b, nb, false);
        write(wks[0], &s);
        const unsigned long long q0 = line.queries;
        const Counts c0 = snap();
        int good = 0;
        for(int k = 0; k < 20; k++){
            s = scratchOf(b, nb, false);
            good += !read(pZ, out1, bytes, &s);
            s = scratchOf(b, nb, false);
            good += !write(wks[0], &s);
        }
        const uint64_t rose = risen(snap(), c0, controlKeys);
        const unsigned long long q1 = line.queries;
        check(good == 40 && right(out1, data.data(), bytes) && readsBack(pW, false) && rose == 0 && q1 == q0,
              "L7 40 warm lent calls (20 zstd reads, 20 zstd writes, lent " + mib(nb) + "): " + std::to_string(good) + " worked; " + std::to_string(rose) +
              " allocation, free and free-memory control calls of the driver" + (driverCounts ? "" : " (not visible here)") + "; the library's queries " +
              std::to_string(q0) + " then " + std::to_string(q1) + (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }

    // L8: a lent read that times out
    {
        static const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        CUstream hog = nullptr, sa = nullptr;
        ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
        ck(A->cuStreamCreate(&sa, 1), "cuStreamCreate");
        const CUdeviceptr b = block(needR[0]);
        GpuTiffScratch s = scratchOf(b, needR[0], false);
        read(pZ, out1, bytes, &s);
        unsigned long long ns = 3000000000ull;
        void* args[] = {&ns};
        ck(A->cuLaunchKernel(spin, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        setenv("CPPTIFF_GPU_TIMEOUT", "0.000001", 1);
        s = scratchOf(b, needR[0], false);
        err.clear();
        const uint8_t r = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, (void*)sa, 8, err, &s);
        setenv("CPPTIFF_GPU_TIMEOUT", "30", 1);
        lastLine();
        const std::string terr = err;
        const bool timedOut = r && has(terr, "its work may still write into out");
        gpuReleaseTiffBuffers();
        // (the block still the test's: written and read back once the kernel, and the read's work behind it, have ended)
        ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        ck(A->cuMemsetD8Async(b, 0x5a, needR[0], sa), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(sa), "cuStreamSynchronize");
        ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
        std::vector<uint8_t> bb(needR[0]);
        ck(A->cuMemcpyDtoHAsync(bb.data(), b, needR[0], sa), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(sa), "cuStreamSynchronize");
        const bool blockOk = std::all_of(bb.begin(), bb.end(), [](uint8_t v){ return v == 0x5a; });
        // (reads again once the set-aside work is seen to have ended: tried for at most 30 s)
        uint8_t r2 = 1;
        const auto t0 = std::chrono::steady_clock::now();
        while(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 30){
            s = scratchOf(b, needR[0], false);
            r2 = read(pZ, out1, bytes, &s);
            if(!r2 || !has(err, "the GPU is still running the work of an earlier call that timed out")) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        check(timedOut && blockOk && !r2 && right(out1, data.data(), bytes),
              "L8 a lent read that times out behind a spinning kernel: \"" + terr.substr(0, 140) + "\"; the block readable and writable after "
              "gpuReleaseTiffBuffers(): " + (blockOk ? "yes" : "NO") + "; then reads work with the same block: " + (r2 ? err : std::string("yes")));
        A->cuMemFree(b);
        // (the streams and the module kept to the process's end, as tests/gpulosttest.cpp keeps its own)
        (void)mod;
    }

    // (X1, X4, L10, L12, L14 and L15 look at what a call short of memory does without CPPTIFF_GPU_STRICT, which makes such
    // calls fail: unset for them, as gpuMemTest does for its own, when the suite runs with it (L15 sets it itself, once it
    // has measured the write on the host))
    struct NoStrict {
        std::string was;
        bool had;
        NoStrict(): had(std::getenv("CPPTIFF_GPU_STRICT") != nullptr){ if(had){ was = std::getenv("CPPTIFF_GPU_STRICT"); unsetenv("CPPTIFF_GPU_STRICT"); } }
        ~NoStrict(){ if(had) setenv("CPPTIFF_GPU_STRICT", was.c_str(), 1); }
    };
    // (the reads of X1, X1c and X2 are too small to be worth asking their caller for (GpuTiffScratch's point 12): taken as worth
    // it there, as what such a call is asked, and does then, is what they look at. X8 looks at the rule itself)
    struct AllWorth {
        AllWorth(){ setenv("CPPTIFF_GPU_TEST_FAIL", "startworth:0", 1); }
        ~AllWorth(){ unsetenv("CPPTIFF_GPU_TEST_FAIL"); }
    };
    // X1: a new context's first zstd read, lent what it needs, with 40 MiB free
    if(nvRead){
        NoStrict ns;
        AllWorth aw;
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const CtxCreate create = drv ? (CtxCreate)dlsym(drv, "cuCtxCreate_v2") : nullptr;
        const CtxDestroy destroy = drv ? (CtxDestroy)dlsym(drv, "cuCtxDestroy_v2") : nullptr;
        // (what such a read needs, in the primary context)
        GpuTiffScratch s0 = scratchOf(0, 0, false);
        read(pV, out1, 2*slice, &s0);
        CUcontext nc = nullptr;
        if(!create || !destroy || create(&nc, 0, dev)) note("X1 not run: no cuCtxCreate");
        else{
            const CUdeviceptr o = alloc(2*slice), b = alloc(s0.needed);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill = fillTo(40*MiB);
            const uint64_t fb = freeNow();
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            // (the first call: the sized error with the give-back words, the start not tried; the same call again: right on
            // the host; a third: on the host, no words)
            GpuTiffScratch s = scratchOf(b, s0.needed, false);
            const uint8_t r0 = read(pV, o, 2*slice, &s);
            const std::string e0 = err;
            const bool ok0 = r0 && has(e0, "GPU: Not enough GPU memory for this read (") && has(e0, "MiB of it for nvCOMP's start on this GPU)") &&
                             has(e0, "; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: a "
                                     "caller whose allocator caches GPU memory gives that back to the device and calls once more (asked once for "
                                     "this GPU)") && !has(e0, "its work may still");
            s = scratchOf(b, s0.needed, false);
            const uint8_t r1 = read(pV, o, 2*slice, &s);
            const std::string e1 = err, l1 = line.text;
            const bool ok1 = !r1 && right(o, data.data(), 2*slice) && has(l1, "nvCOMP's start short of GPU memory: its strips decoded on the host") &&
                             line.nvMB == 0;
            s = scratchOf(b, s0.needed, false);
            const uint8_t r1c = read(pV, o, 2*slice, &s);
            const bool ok1c = !r1c && right(o, data.data(), 2*slice) && line.nvMB == 0;
            note("X1 the give-back error, whole: " + e0);
            // (X1w: the context's first zstd write, lent nothing (keep false), with 3 MiB free: the sized error with the
            // compressor's give-back words; the same write again: compressed on the host, the file right)
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> more = fillTo(3*MiB);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            const std::string pX = pW + ".x1w.tif";
            uint64_t wNeeded = 0;
            auto wr1 = [&](CUdeviceptr blk = 0, uint64_t blkBytes = 0){
                std::remove(pX.c_str());
                err.clear();
                GpuTiffScratch sw = scratchOf(blk, blkBytes, false);
                const uint8_t r = gpuWriteTiff(pX.c_str(), (const void*)(uintptr_t)o, X, Y, 2, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err, &sw);
                wNeeded = sw.needed;
                line = lastLine();
                return r;
            };
            const uint8_t w0 = wr1();
            const std::string ew = err;
            const uint8_t w1 = wr1();
            const std::string ew1 = err, lw1 = line.text;
            const uint64_t hostNeeded = wNeeded;
            bool wRight = false;
            if(!w1){
                void* rb = readTiffParallelWrapperNoXYFlip(pX.c_str());
                wRight = rb && !std::memcmp(rb, data.data(), 2*slice);
                std::free(rb);
            }
            std::remove(pX.c_str());
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(more);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            note("X1w the write's give-back error, whole: " + ew);
            check(w0 && has(ew, "Not enough GPU memory for this write (") && has(ew, "; nvCOMP's zstd compressor has not started on this GPU, and its start "
                  "takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and calls once more (asked "
                  "once for this GPU)") && !w1 && wRight && has(lw1, "zstd on the host"),
                  "X1w the context's first zstd write, lent (keep false), 3 MiB free: " + (w0 ? std::string("the sized error with the words") : "it worked") +
                  "; again: " + (w1 ? "FAILED: " + ew1.substr(0, 160) : std::string(wRight ? "the file right" : "the file WRONG") +
                  (has(lw1, "zstd on the host") ? ", on the host" : ", NOT on the host: " + lw1.substr(0, 120))));
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            // (the short second over: the start is tried again)
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            s = scratchOf(b, s0.needed, false);
            const uint8_t r2 = read(pV, o, 2*slice, &s);
            const bool ok2 = !r2 && right(o, data.data(), 2*slice) && line.nvMB > 0;
            // X1n (n5): the write the route check sent to the host reported the host route's needed; the next one, lent a
            // block of that size, too little for the GPU route, runs right on the GPU, the parts the block cannot hold on
            // the slots' own buffers (no failure, no run once more, no wait, nothing short of GPU memory), and reports the
            // GPU route's needed, more than that
            {
                const CUdeviceptr bh = hostNeeded ? alloc(hostNeeded) : 0;
                const uint8_t wn = wr1(bh, hostNeeded);
                const std::string en = err, ln = line.text;
                const uint64_t gpuNeeded = wNeeded;
                bool nRight = false;
                if(!wn){
                    void* rb = readTiffParallelWrapperNoXYFlip(pX.c_str());
                    nRight = rb && !std::memcmp(rb, data.data(), 2*slice);
                    std::free(rb);
                }
                std::remove(pX.c_str());
                if(bh) A->cuMemFree(bh);
                const bool clean = !has(ln, "short of GPU memory") && !has(ln, "waited") && en.empty();
                check(!wn && nRight && has(ln, "zstd on the GPU") && clean && gpuNeeded > hostNeeded,
                      "X1n the write after a host-routed one (needed " + mib(hostNeeded) + "), lent that: " +
                      (wn ? "FAILED: " + en.substr(0, 160) : std::string(nRight ? "right" : "WRONG") + (has(ln, "zstd on the GPU") ? ", on the GPU" : ", NOT on the GPU") +
                      (clean ? "" : ", NOT clean: " + ln.substr(0, 160)) + "; needed " + mib(gpuNeeded)));
            }
            check(ok0 && ok1 && ok1c && ok2, "X1 a new context's first zstd read lent " + mib(s0.needed) + ", with " + mib(fb) + " free: \"" +
                  e0.substr(0, 90) + "..." + (e0.size() > 200 ? e0.substr(e0.size() - 110) : std::string()) + "\"; the call again: " +
                  (r1 ? "\"" + e1.substr(0, 200) + "\"" : ok1 ? std::string("right, decoded on the host") : "WRONG: " + l1.substr(0, 160)) +
                  "; a third: " + (ok1c ? "right, on the host" : "WRONG: " + err.substr(0, 160)) +
                  "; with the memory back, 1.1 s later: " + (ok2 ? "right, nvCOMP's" : "WRONG: " + err));
            A->cuMemFree(o);
            A->cuMemFree(b);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(nc);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        }
    }
    else note("X1 not run: zstd reads do not use nvCOMP here");
    // X1c: a short second started by a call that lends nothing, between another call's give-back words and its call again
    if(nvRead){
        NoStrict ns;
        AllWorth aw;
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const CtxCreate create = drv ? (CtxCreate)dlsym(drv, "cuCtxCreate_v2") : nullptr;
        const CtxDestroy destroy = drv ? (CtxDestroy)dlsym(drv, "cuCtxDestroy_v2") : nullptr;
        GpuTiffScratch s0 = scratchOf(0, 0, false);
        read(pV, out1, 2*slice, &s0);
        CUcontext nc = nullptr;
        if(!create || !destroy || create(&nc, 0, dev)) note("X1c not run: no cuCtxCreate");
        else{
            const CUdeviceptr o = alloc(2*slice), o2 = alloc(2*slice), b = alloc(s0.needed);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill = fillTo(40*MiB);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            GpuTiffScratch s = scratchOf(b, s0.needed, false);
            const uint8_t ra = read(pV, o, 2*slice, &s);
            const std::string ea = err;
            const bool words = ra && has(ea, "gives that back to the device and calls once more");
            // (a call that lends nothing: no words for it; the start found short, the short second begun)
            const uint8_t rb = read(pV, o2, 2*slice, nullptr);
            const std::string lb = line.text;
            const bool bHost = !rb && right(o2, data.data(), 2*slice) && line.nvMB == 0;
            // (the give-back: the memory back on the device; the lent call again at once, within the short second)
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            s = scratchOf(b, s0.needed, false);
            const uint8_t ra2 = read(pV, o, 2*slice, &s);
            const std::string la2 = line.text;
            const bool aNv = !ra2 && right(o, data.data(), 2*slice) && line.nvMB > 0;
            check(words && bHost && aNv, std::string("X1c a lent read's give-back words, then a read lending nothing starts the short second, then the lent "
                  "read again with the memory back: ") + (words ? "the words" : "NO words: " + ea.substr(0, 160)) + "; the other read " +
                  (bHost ? "on the host" : "NOT on the host: " + lb.substr(0, 120)) + "; the lent read again " +
                  (aNv ? "right, nvCOMP's" : ra2 ? "FAILED: " + err.substr(0, 160) : "on the host or WRONG: " + la2.substr(0, 160)));
            A->cuMemFree(o);
            A->cuMemFree(o2);
            A->cuMemFree(b);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(nc);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        }
    }

    // X2a-X2e: a caller that says its allocators cache nothing (GpuTiffScratch::nothingCached), each in a new
    // context (nvCOMP not started there, nothing asked yet) with 40 MiB free (X2c's write: 3 MiB, as X1w)
    if(nvRead){
        NoStrict ns;
        AllWorth aw;
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const CtxCreate create = drv ? (CtxCreate)dlsym(drv, "cuCtxCreate_v2") : nullptr;
        const CtxDestroy destroy = drv ? (CtxDestroy)dlsym(drv, "cuCtxDestroy_v2") : nullptr;
        // (what such a read needs at ease, the GPU route's, in the primary context)
        GpuTiffScratch s0 = scratchOf(0, 0, false);
        read(pV, out1, 2*slice, &s0);
        const char* words = "gives that back to the device and calls once more";
        // (body(o, b) in a new context with o (2 slices, the data in it) and b (s0.needed), the device filled to free
        // bytes free from the primary context meanwhile; before(o) first, with the device's memory free)
        auto inNewCtx = [&](const char* name, uint64_t free, auto body, const std::function<void(CUdeviceptr)> &before = nullptr){
            CUcontext nc = nullptr;
            if(!create || !destroy || create(&nc, 0, dev)){ note(std::string(name) + " not run: no cuCtxCreate"); return; }
            const CUdeviceptr o = alloc(2*slice), b = alloc(s0.needed);
            ck(A->cuMemcpyHtoDAsync(o, data.data(), 2*slice, nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            if(before) before(o);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill = fillTo(free);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            body(o, b);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            A->cuMemFree(o);
            A->cuMemFree(b);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(nc);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        };
        auto bitOf = [&](bool keep){ GpuTiffScratch s = scratchOf(0, 0, keep); s.nothingCached = true; return s; };
        // (X2f: the calls' startShort, what each reported: X2a's and X2b's reads, X2c's write, X2e's read made again, and a
        // read at ease, which must not say it)
        int shortSaid[5] = {-1, -1, -1, -1, -1};
        {
            GpuTiffScratch se = scratchOf(0, 0, false);
            read(pV, out1, 2*slice, &se);
            shortSaid[4] = se.startShort;
        }
        // X2a, X2b: a read with the bit, keep false and true: right in one call, decoded on the host, no error, needed
        // less than the GPU route's; then a lent read without the bit still gets the give-back words (the asked-once state
        // untouched)
        for(const bool keep : {false, true}){
            const char* name = keep ? "X2b" : "X2a";
            inNewCtx(name, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b){
                GpuTiffScratch s = bitOf(keep);
                const uint8_t r = read(pV, o, 2*slice, &s);
                const std::string e = err, l = line.text;
                const bool wRight = !r && right(o, data.data(), 2*slice), cpu = line.nvMB == 0,
                           why = has(l, "nvCOMP's start short of GPU memory: its strips decoded on the host");
                shortSaid[keep ? 1 : 0] = s.startShort;
                GpuTiffScratch t = scratchOf(b, s0.needed, false);
                const uint8_t r2 = read(pV, o, 2*slice, &t);
                const std::string e2 = err;
                const bool asked = r2 && has(e2, words);
                check(wRight && cpu && why && s.startShort && s.needed > 0 && s.needed < s0.needed && asked,
                      std::string(name) + " a read with nothingCached, keep " + (keep ? "true" : "false") + ", 40 MiB free: " +
                      (r ? "FAILED: " + e.substr(0, 200) : std::string("values ") + (wRight ? "right" : "WRONG") + ", way: " + (cpu ? "the host" : "nvCOMP, NOT the host")) +
                      ", needed " + mib(s.needed) + (s.needed && s.needed < s0.needed ? " (less than" : " (NOT less than") + " the GPU route's " + mib(s0.needed) + "), startShort " +
                      (s.startShort ? "yes" : "NO") + (why ? "" : ", the profile line does NOT say why: " + l.substr(0, 160)) + "; then a lent read without it: " +
                      (asked ? std::string("the give-back words") : r2 ? "\"" + e2.substr(0, 160) + "\"" : std::string("NO words, it worked")));
            });
        }
        // X2c: a zstd write with the bit (keep false, no block), 3 MiB free: compressed on the host in one call, the file
        // right; then a write without the bit gets the compressor's give-back words. The library set up in that context
        // before the device is filled, by an LZW write (nvCOMP not started): a new context's first allocation, of 256
        // bytes, was refused by the driver itself with 3.3 MiB free, in some runs and not in others, before any call of
        // the library there, and such a refusal fails any call, lent or not
        inNewCtx("X2c", 3*MiB, [&](CUdeviceptr o, CUdeviceptr){
            const std::string pX = pW + ".x2c.tif";
            auto wr1 = [&](GpuTiffScratch* sw){
                std::remove(pX.c_str());
                err.clear();
                const uint8_t r = gpuWriteTiff(pX.c_str(), (const void*)(uintptr_t)o, X, Y, 2, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err, sw);
                line = lastLine();
                return r;
            };
            GpuTiffScratch s = bitOf(false);
            const uint8_t w = wr1(&s);
            const std::string e = err, l = line.text;
            shortSaid[2] = s.startShort;
            bool wRight = false;
            if(!w){
                void* rb = readTiffParallelWrapperNoXYFlip(pX.c_str());
                wRight = rb && !std::memcmp(rb, data.data(), 2*slice);
                std::free(rb);
            }
            GpuTiffScratch t = scratchOf(0, 0, false);
            const uint8_t w2 = wr1(&t);
            const std::string e2 = err;
            std::remove(pX.c_str());
            const bool asked = w2 && has(e2, words);
            check(!w && wRight && has(l, "zstd on the host") && asked,
                  std::string("X2c a zstd write with nothingCached, 3 MiB free: ") +
                  (w ? "FAILED: " + e.substr(0, 200) : std::string(wRight ? "right" : "WRONG") + (has(l, "zstd on the host") ? ", on the host, in one call" :
                  ", NOT on the host: " + l.substr(0, 120))) + "; then a write without it: " +
                  (asked ? std::string("the give-back words") : w2 ? "\"" + e2.substr(0, 160) + "\"" : std::string("NO words, it worked")));
        }, [&](CUdeviceptr o){
            const std::string pX = pW + ".x2c.tif";
            GpuTiffScratch s = scratchOf(0, 0, false);
            if(gpuWriteTiff(pX.c_str(), (const void*)(uintptr_t)o, X, Y, 2, 16, 1, 1, "lzw", "w", false, 0, nullptr, 8, err, &s))
                note("X2c the LZW write at ease before it FAILED: " + err.substr(0, 200));
            std::remove(pX.c_str());
        });
        // X2d: in the short second (begun by a read with no scratch) a read with the bit asks no more free memory than a
        // read with no scratch does there (the library's count of its queries): neither plans nvCOMP's start
        // (shortread:2, the reads with no scratch kept to the GPU: one that goes by pinned memory instead never looks at nvCOMP's start
        // and begins no such second, so that the read with the bit was the first to look)
        inNewCtx("X2d", 40*MiB, [&](CUdeviceptr o, CUdeviceptr){
            setenv("CPPTIFF_GPU_TEST_FAIL", "startworth:0,shortread:2", 1);
            const uint8_t ra = read(pV, o, 2*slice, nullptr);
            const bool aHost = !ra && line.nvMB == 0;
            const unsigned long long qa = line.queries;
            const uint8_t rb = read(pV, o, 2*slice, nullptr);
            const unsigned long long qb = line.queries;
            GpuTiffScratch s = bitOf(false);
            const uint8_t rc = read(pV, o, 2*slice, &s);
            const std::string ec = err, lc = line.text;
            const unsigned long long qc = line.queries;
            setenv("CPPTIFF_GPU_TEST_FAIL", "startworth:0", 1);   // (as AllWorth sets it for all of these)
            const bool cHost = !rc && right(o, data.data(), 2*slice) && line.nvMB == 0;
            check(aHost && !rb && cHost && qc - qb <= qb - qa,
                  "X2d in the short second a read with nothingCached asks " + std::to_string(qc - qb) + " free-memory queries, a read with no scratch " +
                  std::to_string(qb - qa) + " (the first read " + (aHost ? "on the host" : "NOT on the host") + "); the read " +
                  (rc ? "FAILED: " + ec.substr(0, 160) : cHost ? std::string("right, on the host") : "NOT on the host or WRONG: " + lc.substr(0, 160)));
        });
        // X2e: part 1 alone: a lent read without the bit gets the give-back words; made again it decodes on the host and
        // reports that route's need, less than the GPU route's (before: the GPU route's plan)
        inNewCtx("X2e", 40*MiB, [&](CUdeviceptr o, CUdeviceptr b){
            GpuTiffScratch s = scratchOf(b, s0.needed, false);
            const uint8_t r0 = read(pV, o, 2*slice, &s);
            const bool asked = r0 && has(err, words);
            const uint64_t n0 = s.needed;
            s = scratchOf(b, s0.needed, false);
            const uint8_t r1 = read(pV, o, 2*slice, &s);
            const std::string e1 = err;
            const bool host = !r1 && right(o, data.data(), 2*slice) && line.nvMB == 0;
            shortSaid[3] = s.startShort;
            check(asked && host && s.needed > 0 && s.needed < s0.needed,
                  std::string("X2e a lent read's give-back words (needed ") + mib(n0) + "), then the read again: " +
                  (r1 ? "FAILED: " + e1.substr(0, 160) : host ? std::string("on the host") : std::string("NOT on the host or WRONG")) +
                  ", needed " + mib(s.needed) + " (the GPU route's " + mib(s0.needed) + ")" + (asked ? "" : "; NO words first"));
        });
        // X2h, X2i: startShort where the write finds the start's reserve gone only after its route check, and where the call
        // fails after it went to the CPU
        const std::string pH = pW + ".x2h.tif";
        auto writeTo = [&](CUdeviceptr o, GpuTiffScratch* sw, const char* hook){
            std::remove(pH.c_str());
            err.clear();
            if(hook) setenv("CPPTIFF_GPU_TEST_FAIL", hook, 1);
            const uint8_t r = gpuWriteTiff(pH.c_str(), (const void*)(uintptr_t)o, X, Y, 2, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err, sw);
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            line = lastLine();
            return r;
        };
        if(zstdOnGpu){
            std::string nvVersion, nvWhy;
            const bool nv5 = gpuTiffNvcompVersion(nvVersion, nvWhy, false) && nvVersion.rfind("5", 0) == 0;
            GpuTiffScratch se = scratchOf(0, 0, false);
            writeTo(dW, &se, nullptr);
            // (nvCOMP 5: 10 MiB beside all its buffers, where the start asks 16 and the write leaves 8)
            inNewCtx("X2h", nv5 ? se.needed + 10*MiB : GiB, [&](CUdeviceptr o, CUdeviceptr){
                GpuTiffScratch s = bitOf(false);
                const uint8_t w = writeTo(o, &s, nv5 ? nullptr : "startgap:0");
                const std::string e = err, l = line.text;
                bool wRight = false;
                if(!w){
                    void* rb = readTiffParallelWrapperNoXYFlip(pH.c_str());
                    wRight = rb && !std::memcmp(rb, data.data(), 2*slice);
                    std::free(rb);
                }
                check(!w && wRight && has(l, "zstd on the host") && s.startShort,
                      "X2h a zstd write that finds the start's reserve gone after its route check: " +
                      (w ? "FAILED: " + e.substr(0, 200) : std::string(wRight ? "right" : "WRONG") + (has(l, "zstd on the host") ? ", on the host" :
                      ", NOT on the host: " + l.substr(0, 120))) + ", startShort " + (s.startShort ? "yes" : "NO"));
            });
        }
        else note("X2h not run: zstd strips are not compressed on the GPU here");
        {
            int said2[3] = {-1, -1, -1};
            std::string errs[3];
            auto failRead = [&](CUdeviceptr o, GpuTiffScratch* s, int i){
                setenv("CPPTIFF_GPU_TEST_FAIL", "part:0", 1);
                const uint8_t r = read(pV, o, 2*slice, s);
                unsetenv("CPPTIFF_GPU_TEST_FAIL");
                said2[i] = r ? s->startShort : -2;
                errs[i] = err;
            };
            GpuTiffScratch se = scratchOf(0, 0, false);
            failRead(out1, &se, 0);
            inNewCtx("X2i", 40*MiB, [&](CUdeviceptr o, CUdeviceptr){ GpuTiffScratch s = bitOf(false); failRead(o, &s, 1); });
            inNewCtx("X2i", 12*MiB, [&](CUdeviceptr o, CUdeviceptr){
                GpuTiffScratch s = bitOf(false);
                said2[2] = writeTo(o, &s, "writepart:0") ? s.startShort : -2;
                errs[2] = err;
            });
            auto how = [&](int i){ return said2[i] == -2 ? std::string("DID NOT FAIL") : said2[i] < 0 ? std::string("not run") : std::string(said2[i] ? "yes" : "no") + " (\"" + errs[i].substr(0, 80) + "\")"; };
            check(said2[0] == 0 && said2[1] == 1 && (said2[2] == 1 || !zstdOnGpu), "X2i startShort of calls that fail: a read at ease " + how(0) +
                  "; a read decoded on the host for the start " + how(1) + "; a write compressed there " + how(2));
        }
        std::remove(pH.c_str());
        // X2f: startShort said by every call above that did its codec work on the CPU for want of nvCOMP's start, and
        // not by a read at ease
        auto said = [&](int i){ return shortSaid[i] < 0 ? std::string("not run") : shortSaid[i] ? std::string("yes") : std::string("NO"); };
        check(shortSaid[0] == 1 && shortSaid[1] == 1 && shortSaid[2] == 1 && shortSaid[3] == 1 && shortSaid[4] == 0,
              "X2f startShort: X2a's read " + said(0) + ", X2b's " + said(1) + ", X2c's write " + said(2) + ", X2e's read made again " + said(3) +
              "; a read at ease " + (shortSaid[4] == 0 ? std::string("no") : std::string("YES")));
    }
    else note("X2a-X2f not run: zstd reads do not use nvCOMP here");

    // X2: a zstd write lent what it needed; lent less than that; that with packalloc:0
    {
        const bool gpuZstd = zstdOnGpu;
        const CUdeviceptr b = block(needW[0]);
        GpuTiffScratch s = scratchOf(b, needW[0], false);
        write(wks[0], &s);
        const Counts c0 = snap();
        s = scratchOf(b, needW[0], false);
        const uint8_t r1 = write(wks[0], &s);
        const uint64_t rose1 = risen(snap(), c0, allocKeys);
        const bool ok1 = !r1 && readsBack(pW, false) && line.own == 0 && s.needed <= needW[0];
        const uint64_t f0 = freeNow();
        // (less: 1 MiB less where the GPU compresses: the five fit, the packed strips get a buffer of the write's own. Where
        // the host compresses, the write needs its two tables only, of 4 KiB each at the least, and 1 MiB less than those
        // is no size: 4 KiB, which cannot hold them; they are then the write's own or its slots', whichever it finds)
        const CUdeviceptr lessAt = gpuZstd ? b : (b + 4095) & ~(CUdeviceptr)4095;
        const uint64_t less = gpuZstd ? needW[0] - MiB : 4096;
        s = scratchOf(lessAt, less, false);
        const uint8_t r2 = write(wks[0], &s);
        const uint64_t f1 = freeNow();
        const bool ok2 = !r2 && readsBack(pW, false) && near(f0, f1) && (gpuZstd ? line.own > 0 : s.used == 0 && s.needed > less && line.own + line.slots > 0);
        const double own2 = line.own, slots2 = line.slots;
        setenv("CPPTIFF_GPU_TEST_FAIL", "packalloc:0", 1);
        s = scratchOf(lessAt, less, false);
        const uint8_t r3 = write(wks[0], &s);
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        const bool ok3 = !r3 && readsBack(pW, false) && near(f0, freeNow());
        check(gpuZstd ? (ok1 && rose1 == 0 && ok2 && ok3) : (ok1 && ok2 && ok3),
              "X2 a zstd write lent what it needed (" + std::to_string(needW[0] >> 10) + " KiB): " + (ok1 ? "right, " : "WRONG, ") + std::to_string(rose1) +
              " allocation control calls; lent " + std::to_string(less >> 10) + " KiB: " + (ok2 ? "right" : "WRONG") + ", its own " + std::to_string(own2) +
              " MiB, its slots hold " + std::to_string(slots2) + " MiB, free " + mib(f0) + " before, " + mib(f1) + " after; with packalloc:0: " +
              (ok3 ? "right" : "WRONG") + (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }

    // X3: an LZW read decoded on the host, lent
    {
        setenv("CPPTIFF_GPU_LZW", "0", 1);
        GpuTiffScratch s = scratchOf(0, 0, false);
        read(pL, out1, bytes, &s);
        const uint64_t n = s.needed;
        const CUdeviceptr b = block(n);
        s = scratchOf(b, n, false);
        read(pL, out1, bytes, &s);
        const Counts c0 = snap();
        int good = 0;
        for(int k = 0; k < 3; k++){
            s = scratchOf(b, n, false);
            good += !read(pL, out1, bytes, &s) && right(out1, data.data(), bytes);
        }
        const uint64_t rose = risen(snap(), c0, allocKeys);
        unsetenv("CPPTIFF_GPU_LZW");
        check(good == 3 && rose == 0 && has(line.text, "MB decoded on the host"),
              "X3 3 warm LZW reads decoded on the host (CPPTIFF_GPU_LZW=0), lent " + mib(n) + ": right in " + std::to_string(good) + ", " +
              std::to_string(rose) + " allocation control calls (pinned memory included)" + (err.empty() ? "" : ": " + err));
        A->cuMemFree(b);
    }

    // X4: a zstd write with next to nothing free and no block
    {
        NoStrict ns;
        GpuTiffScratch e = scratchOf(0, 0, false);
        write(wks[0], &e);
        const uint64_t atEase = e.needed;
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> fill = fillTo(0);
        if(!fill.empty()){ A->cuMemFree(fill.back()); fill.pop_back(); }
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t r = write(wks[0], &s);
        const bool onHost = has(line.text, "zstd strips compressed on the host");
        unfill(fill);
        check(!r && readsBack(pW, false) && s.needed >= atEase && s.needed <= atEase + 8*MiB + 8192,
              "X4 a zstd write with next to nothing free and no block (" + std::string(onHost ? "compressed on the host" : "on the GPU") + "): needed " +
              mib(s.needed) + ", at ease " + mib(atEase) + (r ? ": " + err : ""));
        gpuReleaseTiffBuffers();
    }

    // X8 (GpuTiffScratch's point 12): what a lent read asks its caller for, by its strips and CPUs, each case in a new
    // context (nvCOMP not started there, nothing asked yet), without the hook the cases above take. The CPUs this process
    // may run on: 64 here, as this executable answers OpenMP (cpusGiven), so that a read's CPUs are its threads
    if(nvRead){
        NoStrict ns;
        struct Cpus { Cpus(){ cpusGiven = 64; } ~Cpus(){ cpusGiven = 0; } } cpus;
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        void* drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        const CtxCreate create = drv ? (CtxCreate)dlsym(drv, "cuCtxCreate_v2") : nullptr;
        const CtxDestroy destroy = drv ? (CtxDestroy)dlsym(drv, "cuCtxDestroy_v2") : nullptr;
        const char* words = "gives that back to the device and calls once more";
        typedef std::vector<std::string> Files;
        // (the files of one call, of size bytes each and side by side in out, each the first of data's)
        auto readOn = [&](const Files &fs, CUdeviceptr out, uint64_t size, int n, GpuTiffScratch* s){
            std::vector<GpuTiffRead> rs;
            for(size_t i = 0; i < fs.size(); i++) rs.push_back(GpuTiffRead{fs[i], {}, (void*)(uintptr_t)(out + i*size)});
            blank(out, fs.size()*size);
            err.clear();
            const uint8_t r = gpuReadTiff(rs, false, nullptr, n, err, s);
            line = lastLine();
            return r;
        };
        // (what a call did: right on the host in one call, right and nvCOMP's, asked for the give-back, or its error)
        auto did = [&](const Files &fs, CUdeviceptr out, uint64_t size, int n, GpuTiffScratch* s){
            if(readOn(fs, out, size, n, s)) return has(err, words) ? std::string("asked") : "\"" + err.substr(0, 160) + "\"";
            for(size_t i = 0; i < fs.size(); i++) if(!right(out + i*size, data.data(), size)) return std::string("WRONG");
            return std::string(line.nvMB > 0 ? "nvCOMP" : "host");
        };
        // (body(o, b, need) in a new context: o the output, b a block of need bytes, what the call needs on the GPU route; the
        // device filled to free bytes free meanwhile, 0: not filled)
        auto inCtx = [&](const Files &fs, uint64_t size, uint64_t free, auto body){
            GpuTiffScratch s0 = scratchOf(0, 0, false);
            readOn(fs, out1, size, 8, &s0);
            CUcontext nc = nullptr;
            if(!create || !destroy || create(&nc, 0, dev)){ note("X8 case not run: no cuCtxCreate"); return; }
            const CUdeviceptr o = alloc(fs.size()*size), b = alloc(s0.needed);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill;
            if(free) fill = fillTo(free);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            body(o, b, s0.needed);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(nc), "cuCtxSetCurrent");
            A->cuMemFree(o);
            A->cuMemFree(b);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(nc);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        };
        int sms = 1;
        A->cuDeviceGetAttribute(&sms, 16 /* multiprocessors */, dev);
        const uint64_t start = 16*MiB + (uint64_t)sms*MiB/2, size8 = 8*slice;
        // (z8: 256 zstd strips of 64 KiB, worth it on 2 CPUs, 128 a CPU, and not on 3)
        const Files z8 = {pS[0]};
        for(const bool keep : {false, true}) inCtx(z8, size8, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            auto lent = [&]{ return scratchOf(keep ? 0 : b, need, keep); };
            GpuTiffScratch s = lent();
            const std::string first = did(z8, o, size8, 3, &s);
            const uint64_t needed = s.needed;
            const bool said = s.startShort, less = needed > 0 && needed < need, used = keep || s.used > 0;
            // (again in the short second it began, once for what a second read still makes (its slots' pinned buffers) and once
            // counted, then one whose caller says its allocators cache nothing: neither asks the driver for the start)
            s = lent();
            did(z8, o, size8, 3, &s);
            unsigned long long q = line.queries;
            s = lent();
            const std::string second = did(z8, o, size8, 3, &s);
            const bool said2 = s.startShort;
            const unsigned long long q2 = line.queries - q;
            q = line.queries;
            s = lent();
            s.nothingCached = true;
            did(z8, o, size8, 3, &s);
            const unsigned long long qn = line.queries - q;
            // (then the read worth it, which must still be asked)
            s = lent();
            const std::string worth = did(z8, o, size8, 2, &s);
            check(first == "host" && said && less && used && second == "host" && said2 && q2 == 0 && qn == 0 && worth == "asked",
                  std::string("X8a 256 zstd strips lent memory, keep ") + (keep ? "true" : "false") + ", 40 MiB free: on 3 CPUs: way and values: " + first + ", startShort " + (said ? "yes" : "NO") +
                  ", needed " + mib(needed) + (less ? " (less than" : " (NOT less than") + " the GPU route's " + mib(need) + ")" + (used ? "" : ", the block NOT used") + "; again: " +
                  second + ", startShort " + (said2 ? "yes" : "NO") + " (" + std::to_string(q2) + " free-memory queries, " + std::to_string(qn) +
                  " with nothingCached); on 2 CPUs " + worth);
        });
        inCtx(z8, size8, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            GpuTiffScratch s = scratchOf(b, need, false);
            const std::string first = did(z8, o, size8, 3, &s);
            unsetenv("CPPTIFF_GPU_STRICT");
            check(first == "asked", "X8b the same on 3 CPUs with CPPTIFF_GPU_STRICT=1: " + first);
        });
        // X8c: room on the device for the start and 8 MiB, the block holding the part: a read not worth it does not start
        // nvCOMP beside its caller's memory; one worth it does, and those not worth it still go to the CPU then
        inCtx(z8, size8, start + 8*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            std::string how[3];
            const int on[3] = {3, 2, 3};
            for(int i = 0; i < 3; i++){
                GpuTiffScratch s = scratchOf(b, need, false);
                how[i] = did(z8, o, size8, on[i], &s);
            }
            check(how[0] == "host" && how[1] == "nvCOMP" && how[2] == "host", "X8c with room for the start and 8 MiB on the device: on 3 CPUs " +
                  how[0] + ", on 2 " + how[1] + ", then on 3 again (nvCOMP started) " + how[2]);
        });
        // (and where its caller says that the block was the device's free memory: nvCOMP's, as with no scratch before it was taken)
        inCtx(z8, size8, start + 8*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            GpuTiffScratch s = scratchOf(b, need, false);
            s.fromDevice = true;
            const std::string first = did(z8, o, size8, 3, &s);
            check(first == "nvCOMP" && !s.startShort, "X8c the same with a block made of the device's free memory, on 3 CPUs: " + first);
        });
        // X8d: the device's memory free: nvCOMP's start as ever
        inCtx(z8, size8, 0, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            GpuTiffScratch s = scratchOf(b, need, false);
            const unsigned a0 = cpuAsks;
            const std::string first = did(z8, o, size8, 3, &s);
            check(first == "nvCOMP" && !s.startShort, "X8d with the device's memory free, on 3 CPUs: " + first);
            // (deflate never used in this context: a warm zstd read looks at neither the rule nor its CPUs)
            const unsigned a1 = cpuAsks;
            s = scratchOf(b, need, false);
            did(z8, o, size8, 3, &s);
            const unsigned a2 = cpuAsks;
            check(a1 > a0 && a2 == a1, "X8f the CPUs it may run on asked by the read before nvCOMP's start " + std::to_string(a1 - a0) +
                  " times, by one after it " + std::to_string(a2 - a1));
        });
        // X8e: by the CPUs alone (pZ's 256 strips of 512 KiB, 1024 blocks: 4 CPUs at most)
        inCtx({pZ}, bytes, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            GpuTiffScratch s = scratchOf(b, need, false);
            const std::string five = did({pZ}, o, bytes, 5, &s);
            s = scratchOf(b, need, false);
            const std::string four = did({pZ}, o, bytes, 4, &s);
            check(five == "host" && four == "asked", "X8e 256 zstd strips of 512 KiB, 40 MiB free: on 5 CPUs " + five + ", on 4 " + four);
        });
        // X8i: less free on the device than the read's parts need: its block holds them, so none is cut
        inCtx(z8, size8, 10*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            GpuTiffScratch s = scratchOf(b, need, false);
            const std::string first = did(z8, o, size8, 3, &s);
            const bool cut = has(line.text, "(down to");
            check(first == "host" && !cut && s.used > 0 && line.own == 0, "X8i 256 zstd strips lent memory, 10 MiB free, on 3 CPUs: " + first +
                  (cut ? ", its parts CUT" : ", no part cut") + ", used " + mib(s.used) + ", made its own " + std::to_string(line.own) + " MiB");
        });
        // (that beside another read under way: only the start is short, so it does not wait for that one's end)
        inCtx(z8, size8, 10*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            std::string rerr;
            holdState = 0;
            std::thread other([&]{
                A->cuCtxSetCurrent(here);
                GpuTiffScratch so = scratchOf(0, 0, true);
                holdHere = true;
                gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)o}}, false, nullptr, 3, rerr, &so);
                holdHere = false;
            });
            for(int i = 0; i < 5000 && holdState != 1; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool held = holdState == 1;
            GpuTiffScratch s = scratchOf(b, need, false);
            const auto t0 = std::chrono::steady_clock::now();
            const std::string how = did(z8, o, size8, 3, &s);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const bool beside = holdState == 1;
            holdState = 2;
            other.join();
            check(held && beside && how == "host", "X8i the same beside a read under way: " + how + " in " + std::to_string(sec) + " s, " +
                  (held ? "" : "NOT held, ") + (beside ? "before that one's end" : "NOT before that one's end"));
        });
        // X8n: memory given back while the figure of the free memory is forgotten, as after a read that ends beside another one: what
        // was free before, 8 MiB less than the start takes, still counts, so that once other memory comes free, 40 MiB more than a
        // part takes, a read not worth the start uses nvCOMP
        inCtx(z8, size8, 0, [&](CUdeviceptr o, CUdeviceptr b, uint64_t two){
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            const CUdeviceptr cache = alloc(512*MiB), more = alloc(two/2 + 40*MiB);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill = fillTo(start - 8*MiB);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
            std::string rerr, said;
            auto rd = [&]{
                GpuTiffScratch s = scratchOf(b, two, false);
                said += " " + did(z8, o, size8, 3, &s);
            };
            holdState = 0;
            std::thread other([&]{
                A->cuCtxSetCurrent(here);
                GpuTiffScratch so = scratchOf(0, 0, true);
                holdHere = true;
                gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)o}}, false, nullptr, 3, rerr, &so);
                holdHere = false;
            });
            for(int i = 0; i < 5000 && holdState != 1; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool held = holdState == 1;
            rd();
            A->cuMemFree(cache);
            gpuTiffGaveBack(0);
            const bool beside = holdState == 1;
            holdState = 2;
            other.join();
            rd();
            A->cuMemFree(more);
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            rd();
            check(held && beside && said == " host host nvCOMP", "X8n 256 zstd strips lent memory on 3 CPUs beside a read under way, 512 MiB given back before that one's end, "
                  "again after it, and with " + mib(two/2 + 40*MiB) + " of other memory freed:" + said + (held && beside ? "" : " (NOT held)") +
                  (rerr.empty() ? "" : "; the read under way: " + rerr.substr(0, 160)));
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
        });
        // X8g: more threads than CPUs: the CPUs count
        inCtx(z8, size8, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            std::string how[2];
            for(const int n : {3, 2}){
                cpusGiven = n;
                GpuTiffScratch s = scratchOf(b, need, false);
                how[n - 2] = did(z8, o, size8, 8, &s);
            }
            cpusGiven = 64;
            check(how[1] == "host" && how[0] == "asked", "X8g 8 threads on 3 CPUs: " + how[1] + ", on 2 " + how[0]);
        });
        // X9: room on the device for the start, not for a read's buffers beside it, its caller caching nothing: the CPU, and for a
        // second the lent reads as big go there without a look at the free memory (the second read may still make what the first
        // left it to); one passed no scratch looks each time, as does one after that second; a strict read looks, and fails; a
        // smaller one looks, fits, and starts nvCOMP
        GpuTiffScratch s9 = scratchOf(0, 0, true);
        s9.nothingCached = true;
        inCtx(z8, size8, start + 20*MiB, [&](CUdeviceptr o, CUdeviceptr, uint64_t){
            std::string how[5];
            unsigned long long asked[5];
            for(int i = 0; i < 5; i++){
                if(i == 4) std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                const unsigned long long was = line.queries;
                how[i] = did(z8, o, size8, 8, i == 3 ? nullptr : &s9);
                asked[i] = line.queries - was;
            }
            bool host = true;
            std::string said;
            for(int i = 0; i < 5; i++){
                host = host && how[i] == "host";
                said += (i ? ", " : "") + how[i] + " " + std::to_string(asked[i]);
            }
            check(host && asked[0] > 0 && asked[2] == 0 && asked[3] > 0 && asked[4] > asked[1],
                  "X9a three lent reads with nothingCached, room for the start and 20 MiB, then one passed no scratch, then a lent one 1.1 s later, each with its free-memory queries: " + said);
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            const std::string loud = did(z8, o, size8, 8, &s9);
            unsetenv("CPPTIFF_GPU_STRICT");
            // (the whole error, which loud cuts short: it names the file first, whose path may be long)
            check(has(err, "would be decoded on the host"), "X9b the same within that second with CPPTIFF_GPU_STRICT=1: " + (err.empty() ? loud : err));
            did(z8, o, size8, 8, &s9);
            const uint8_t r = gpuReadTiff({GpuTiffRead{pS[0], {0, 1}, (void*)(uintptr_t)o}}, false, nullptr, 8, err, &s9);
            line = lastLine();
            check(!r && right(o, data.data(), slice) && line.nvMB > 0, "X9c then one slice of it: " + (r ? err.substr(0, 200) : std::string(line.nvMB > 0 ? "nvCOMP" : "NOT nvCOMP")));
        });
        // X9d: two of them beside a lent read under way (held where it asks which CPUs it may run on), whose buffers could be what
        // is short: the CPU, the second not begun, so the next one looks for the free memory too
        inCtx(z8, size8, start + 20*MiB, [&](CUdeviceptr o, CUdeviceptr, uint64_t){
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            std::string rerr;
            uint8_t rr = 1;
            holdState = 0;
            std::thread other([&]{
                A->cuCtxSetCurrent(here);
                GpuTiffScratch so = scratchOf(0, 0, false);
                holdHere = true;
                rr = gpuReadTiff({GpuTiffRead{pS[0], {}, (void*)(uintptr_t)o}}, false, nullptr, 8, rerr, &so);
                holdHere = false;
            });
            for(int i = 0; i < 5000 && holdState != 1; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool held = holdState == 1;
            const std::string first = did(z8, o, size8, 8, &s9), second = did(z8, o, size8, 8, &s9);
            const bool beside = holdState == 1;
            holdState = 2;
            other.join();
            line = lastLine();
            const unsigned long long was = line.queries;
            const std::string third = did(z8, o, size8, 8, &s9);
            const unsigned long long asked = line.queries - was;
            check(held && beside && !rr && first == "host" && second == "host" && third == "host" && asked > 0,
                  std::string("X9d two lent reads beside one under way") + (held && beside ? "" : " (NOT held)") + ": " + first + ", " + second + ", then one: " + third +
                  ", asking for the free memory " + std::to_string(asked) + " times" + (rr ? "; the read under way: " + rerr : ""));
        });
        // X8h: a call of the zstd file and one of 256 deflate strips of 64 KiB, which are worth it on 4 CPUs (64 a CPU): asked
        // where either codec's are
        const std::string pD = dir + "/gl_deflate.tif";
        bool made = true;
        if(TIFF* t = TIFFOpen(pD.c_str(), "w")){
            std::vector<uint8_t> one(64*1024);
            for(uint64_t z = 0; made && z < 8; z++){
                made = TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)X) && TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)Y) && TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16) &&
                       TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1) && TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)(one.size()/(2*X))) &&
                       TIFFSetField(t, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE) && TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
                       TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
                for(uint64_t k = 0; made && k < slice/one.size(); k++){
                    std::memcpy(one.data(), (const uint8_t*)data.data() + z*slice + k*one.size(), one.size());
                    made = TIFFWriteEncodedStrip(t, (uint32_t)k, one.data(), (tmsize_t)one.size()) >= 0;
                }
                made = made && TIFFWriteDirectory(t);
            }
            TIFFClose(t);
        }
        else made = false;
        check(made, "X8h's deflate file written");
        const Files both = {pS[0], pD};
        // (deflate strips decompressed by nvCOMP here, seen with memory to spare)
        const bool nvDeflate = !readOn({pD}, out1, size8, 8, nullptr) && line.nvMB > 0;
        if(!nvDeflate) note("X8h not run: deflate strips do not use nvCOMP here");
        else inCtx(both, size8, 40*MiB, [&](CUdeviceptr o, CUdeviceptr b, uint64_t need){
            GpuTiffScratch s = scratchOf(b, need, false);
            const std::string five = did(both, o, size8, 5, &s);
            s = scratchOf(b, need, false);
            const std::string four = did(both, o, size8, 4, &s);
            check(five == "host" && four == "asked", "X8h 256 zstd and 256 deflate strips in one call: on 5 CPUs " + five + ", on 4 " + four);
        });
        // X8j: kinds of read in one context, nvCOMP started by the give-back asked of the one worth it: the others stay on the CPU,
        // as they would with nobody asked (but one passed no scratch), of deflate, not started there, too, the free memory asked once
        // a second at most; until other memory comes free: never the 1 GiB given back, left free or 768 MiB of it taken again
        // (v 1), other memory being looked for from the start's own answer on where it came first (v 2)
        if(nvDeflate) for(int v = 0; v < 3; v++) inCtx(z8, size8, 0, [&](CUdeviceptr o, CUdeviceptr, uint64_t){
            const CUdeviceptr cache = alloc(GiB), other = alloc(640*MiB);
            CUdeviceptr again = 0;
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::vector<CUdeviceptr> fill = fillTo(24*MiB);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
            std::string said, want;
            unsigned long long asked = 0;
            // (kind 0 no scratch, 1 lent, 2 lent with nothingCached; must: what it has to do)
            auto rd = [&](const Files &fs, int n, int kind, const char* must){
                GpuTiffScratch s = scratchOf(0, 0, true);
                s.nothingCached = kind == 2;
                const unsigned long long was = line.queries;
                const std::string how = did(fs, o, size8, n, kind ? &s : nullptr);
                asked = line.queries - was;
                said += " " + how;
                want += std::string(" ") + must;
            };
            const auto second = []{ std::this_thread::sleep_for(std::chrono::milliseconds(1100)); };
            rd(z8, 3, 1, "host");
            rd(z8, 2, 1, "asked");
            A->cuMemFree(cache);
            if(v == 2) gpuTiffGaveBack(0);
            rd(z8, 2, 1, "nvCOMP");
            rd(z8, 3, 1, "host");
            rd(z8, 3, 2, "host");
            rd(z8, 3, 0, "nvCOMP");
            if(v == 1) again = alloc(768*MiB);
            if(v < 2){
                second();
                rd({pD}, 5, 1, "host");
                rd(z8, 3, 1, "host");
                rd(z8, 3, 1, "host");
            }
            const unsigned long long inSecond = asked;
            A->cuMemFree(other);
            second();
            rd(z8, 3, 1, "nvCOMP");
            rd({pD}, 5, 1, "nvCOMP");
            check(said == want && inSecond == 0, std::string("X8j 256 zstd strips lent memory on 3 CPUs, on 2 (its 1 GiB given back when asked), again, then on 3, that with nothingCached, "
                  "with no scratch") + (v == 1 ? ", 768 MiB taken again" : "") + (v < 2 ? ", 1.1 s later deflate's on 5, zstd's on 3 twice" : "") +
                  ", other code's 640 MiB freed and 1.1 s later zstd's on 3, deflate's on 5:" + said + (said == want ? "" : " (NOT" + want + ")") +
                  "; free-memory queries within the second " + std::to_string(inSecond));
            if(again) A->cuMemFree(again);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
        });
        // X8k: asked, and nothing given back: in the short second a read not worth it asks for no free memory (the third: its slots'
        // buffers made), one worth it once
        inCtx(z8, size8, 40*MiB, [&](CUdeviceptr o, CUdeviceptr, uint64_t){
            std::string said;
            unsigned long long asked[6];
            const int on[6] = {2, 2, 3, 3, 3, 2};
            for(int i = 0; i < 6; i++){
                GpuTiffScratch s = scratchOf(0, 0, true);
                const unsigned long long was = line.queries;
                said += " " + did(z8, o, size8, on[i], &s);
                asked[i] = line.queries - was;
            }
            check(said == " asked host host host host host" && asked[4] == 0 && asked[5] == 1, "X8k 256 zstd strips lent memory, 40 MiB free, on 2 CPUs twice, on 3 three times, on 2:" + said +
                  "; free-memory queries of the last on 3 " + std::to_string(asked[4]) + ", of the last " + std::to_string(asked[5]));
        });
        // X8l: memory given back with nobody asked (gpuTiffGaveBack), after a read found 40 MiB free: a read not worth it stays on the
        // CPU, twice given back too, one worth it starts nvCOMP; a codec started before it, or the memory free before it, changes
        // nothing (v 1: started; 2: not started, room for the start and the read free all along; 3: 4 MiB less than the start and
        // the read take). What nvCOMP's start and the library's buffers took is not charged to that other memory
        for(int v = 0; v < 4; v++) inCtx(z8, size8, 0, [&](CUdeviceptr o, CUdeviceptr, uint64_t two){
            // (what a read takes for one part: two of its three are laid out at a time)
            const uint64_t need = two/2;
            const CUdeviceptr cache[2] = {alloc(512*MiB), alloc(512*MiB)}, all = alloc(bytes), more[2] = {alloc(start + need - 52*MiB), alloc(40*MiB)};
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            std::vector<CUdeviceptr> fill;
            std::string said;
            // (a read on the CPU for the memory given back reports what that route needs, less than the GPU route)
            bool less = true;
            auto rd = [&](int n){
                GpuTiffScratch s = scratchOf(0, 0, true);
                const std::string how = did(z8, o, size8, n, &s);
                said += " " + how;
                less = less && s.needed > 0 && (how != "host" || s.needed < two);
            };
            auto fillUp = [&](uint64_t to){
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                fill = fillTo(to);
                ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
            };
            if(v == 1) rd(3);
            fillUp(v == 2 ? 512*MiB : v == 3 ? start + need - 4*MiB : 40*MiB);
            // (uncompressed strips: one that needs nvCOMP would start it)
            if(v > 1) readOn({pU}, all, bytes, 3, nullptr);
            else rd(3);
            for(int i = 0; i < 2; i++){
                A->cuMemFree(cache[i]);
                gpuTiffGaveBack(0);
                rd(3);
            }
            rd(2);
            rd(3);
            // (other memory that comes free then: 12 MiB less than the start and the read take, and 28 more)
            for(int i = 0; i < 2; i++){
                A->cuMemFree(more[i]);
                if(v) continue;
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                rd(3);
            }
            const std::string want = v == 0 ? " host host host nvCOMP host host nvCOMP" : v == 1 ? " nvCOMP nvCOMP nvCOMP nvCOMP nvCOMP nvCOMP" :
                                     v == 2 ? " nvCOMP nvCOMP nvCOMP nvCOMP" : " host host nvCOMP host";
            check(said == want && less, std::string("X8l 256 zstd strips lent memory on 3 CPUs") + (v == 1 ? " with nvCOMP started by itself, then" : v == 2 ? " with room for the start and the read free, " :
                  v == 3 ? " with 4 MiB less than the start and the read take free, " : " with 40 MiB free, ") +
                  "512 MiB given back twice with nobody asked, then on 2 and on 3" +
                  (v ? "" : ", then on 3 with other memory freed, 12 MiB less than the start and the read take, and 28 MiB more") + ":" + said + (said == want ? "" : " (NOT" + want + ")") +
                  (less ? "" : "; needed NOT less on the CPU"));
            A->cuMemFree(all);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
        });
        // X8m: the room that ends it is the one a read that lends nothing needs there, whose slots hold the CPU route's staging and
        // output, each a quarter bigger than the part, where nvCOMP starts (kept: those two less the lent read's own staging and
        // output): with half of kept more than the start and the lent read's part take, still on the CPU, with one and a half times
        // kept nvCOMP's. Parts of 64 MiB, whose kept is 32 to 96 MiB; the free memory measured, and the device filled again to each
        setenv("CPPTIFF_GPU_PART_MAX_MB", "64", 1);
        inCtx({pZ}, bytes, 0, [&](CUdeviceptr o, CUdeviceptr b, uint64_t two){
            const uint64_t need = two/2, part = 64*MiB;
            struct stat zs{};
            stat(pZ.c_str(), &zs);
            const uint64_t kept = 5*part/2 - part - std::min((uint64_t)zs.st_size/2, part);
            const CUdeviceptr cache = alloc(768*MiB);
            CUcontext here = nullptr;
            ck(A->cuCtxGetCurrent(&here), "cuCtxGetCurrent");
            std::vector<CUdeviceptr> fill;
            auto fillUp = [&](uint64_t to){
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                unfill(fill);
                fill = fillTo(to);
                ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
            };
            std::string said;
            auto rd = [&]{
                GpuTiffScratch s = scratchOf(b, two, false);
                said += " " + did({pZ}, o, bytes, 5, &s);
            };
            fillUp(start - 16*MiB);
            rd();
            const uint64_t had = freeNow();
            A->cuMemFree(cache);
            gpuTiffGaveBack(0);
            rd();
            const uint64_t gave = freeNow() - had;
            for(const uint64_t more : {kept/2, 3*kept/2}){
                fillUp(gave + start + need + more);
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                rd();
            }
            check(said == " host host host nvCOMP", "X8m 256 zstd strips of 512 KiB lent memory on 5 CPUs, " + mib(had) + " free, " + mib(gave) + " given back, then beside that " +
                  mib(kept/2) + " more than the start and the read's part take (" + mib(start) + " and " + mib(need) + "), then " + mib(3*kept/2) + " more:" + said);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            unfill(fill);
            ck(A->cuCtxSetCurrent(here), "cuCtxSetCurrent");
        });
        setenv("CPPTIFF_GPU_PART_MAX_MB", "8", 1);
        std::remove(pD.c_str());
    }
    else note("X8 not run: zstd reads do not use nvCOMP here");

    // X5: a read of 262,144 one-row LZW strips, at its parts' default limit
    {
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        GpuTiffScratch s = scratchOf(0, 0, false);
        read(pR, outR, RX*RY*RZ, &s);
        const uint64_t n = s.needed;
        const CUdeviceptr b = block(n);
        s = scratchOf(b, n, false);
        read(pR, outR, RX*RY*RZ, &s);
        const Counts c0 = snap();
        s = scratchOf(b, n, false);
        const uint8_t r = read(pR, outR, RX*RY*RZ, &s);
        const uint64_t rose = risen(snap(), c0, allocKeys);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "8", 1);
        check(!r && right(outR, rows.data(), RX*RY*RZ) && rose == 0 && line.own == 0,
              "X5 a read of 262,144 one-row LZW strips lent what it needed (" + mib(n) + "): " + (r ? err : std::string("right")) + ", " +
              std::to_string(rose) + " allocation control calls, its own " + std::to_string(line.own) + " MiB");
        A->cuMemFree(b);
    }

    // X6: a tiled write with a scratch; a batch of 8 files lent one block; a big-endian file lent
    {
        const CUdeviceptr b = block(64*MiB);
        GpuTiffScratch s = scratchOf(b, 64*MiB, false);
        err.clear();
        std::remove(pT.c_str());
        const uint8_t rt = gpuWriteTiff(pT.c_str(), (const void*)(uintptr_t)dW, X, Y, 8, 16, 1, 1, "zstd", "w", false, 256, nullptr, 8, err, &s);
        lastLine();
        void* tb = readTiffParallelWrapperNoXYFlip(pT.c_str());
        const bool tiledOk = !rt && tb && !std::memcmp(tb, data.data(), 8*slice) && s.needed == 0 && s.used == 0;
        std::free(tb);
        A->cuMemFree(b);
        std::vector<GpuTiffRead> batch;
        for(int i = 0; i < 8; i++) batch.push_back(GpuTiffRead{pS[(size_t)i], {}, (void*)(uintptr_t)outS[(size_t)i]});
        s = scratchOf(0, 0, false);
        gpuReadTiff(batch, false, nullptr, 8, err, &s);
        lastLine();
        const uint64_t n = s.needed;
        const CUdeviceptr bb = block(n);
        s = scratchOf(bb, n, false);
        gpuReadTiff(batch, false, nullptr, 8, err, &s);
        lastLine();
        for(int i = 0; i < 8; i++) blank(outS[(size_t)i], 8*slice);
        const Counts c0 = snap();
        s = scratchOf(bb, n, false);
        err.clear();
        const uint8_t rb = gpuReadTiff(batch, false, nullptr, 8, err, &s);
        lastLine();
        const uint64_t rose = risen(snap(), c0, allocKeys);
        bool batchOk = !rb && rose == 0;
        for(int i = 0; i < 8 && batchOk; i++) batchOk = right(outS[(size_t)i], data.data() + (uint64_t)i*8*X*Y, 8*slice);
        s = scratchOf(bb, n, false);
        const uint8_t re = read(pBE, outB, 8*slice, &s);
        const bool beOk = !re && right(outB, data.data(), 8*slice);
        check(tiledOk && batchOk && beOk, std::string("X6 a tiled write with a scratch: ") + (tiledOk ? "needed 0, used 0, right" : "WRONG: " + err) +
              "; a batch of 8 files lent " + mib(n) + ": " + (batchOk ? "right, no allocation" : "WRONG (" + std::to_string(rose) + " allocation control calls)") +
              "; a big-endian file lent: " + (beOk ? "right" : "WRONG: " + err));
        A->cuMemFree(bb);
    }

    // L10: calls whose reservations the driver refuses although it reports the memory free end, and after few tries
    // (CPPTIFF_GPU_TEST_FAIL=devalloc:<i>: buffer i of every reservation refused, 99: every buffer; busythen:0: each
    // reservation that makes room finds another call under way, which is gone when the ladder makes room itself). A
    // zstd write refused its third buffer, nvCOMP's temporary memory, compresses on the host and its file is right; a
    // write or a read refused every buffer fails with the library's error for want of GPU memory, a read with no scratch
    // only where a test hook keeps it to the GPU (shortread:2), else it is right, on the CPU. Each with no block
    // (lent memory, none given) and with no scratch; the write refused its third buffer and the read also with
    // busythen:0. (A write with no block tried its plan again without end; so did any write, and any read, whose
    // reservations found another call under way each time.) Without nvCOMP the cases of the third buffer, nvCOMP's
    // temporary memory, are skipped (noted); those of every buffer refused run wherever there is a GPU.
    {
        struct Case { const char* what; bool write, block; const char* hooks; bool ends; };
        const Case cs[11] = {{"a write with no block, its third buffer refused", true, true, "devalloc:2", true},
                            {"a write with no scratch, its third buffer refused", true, false, "devalloc:2", true},
                            {"a write with no block, every buffer refused", true, true, "devalloc:99", false},
                            {"a read with no block, every buffer refused", false, true, "devalloc:99", true},
                            {"a write with no scratch, its third buffer refused, another call each time", true, false, "devalloc:2,busythen:0", true},
                            {"a write with no block, its third buffer refused, another call each time", true, true, "devalloc:2,busythen:0", true},
                            {"a read with no scratch, every buffer refused, another call each time", false, false, "devalloc:99,busythen:0,shortread:2", false},
                            {"a read with no block, every buffer refused, another call each time", false, true, "devalloc:99,busythen:0", true},
                            {"such a read with no scratch, not kept to the GPU (shortread:2)", false, false, "devalloc:99,busythen:0", true},
                            {"a read with no block kept to the GPU, every buffer refused", false, true, "devalloc:99,shortread:2", false},
                            {"such a read with no block, another call each time", false, true, "devalloc:99,busythen:0,shortread:2", false}};
        // (what such a read is told it needs where no buffer is refused)
        GpuTiffScratch atEase = scratchOf(0, 0, false);
        const bool eased = !read(pZ, out1, bytes, &atEase) && atEase.needed > 0;
        // (the refusals said on stderr since the last count)
        static long hookAt = 0;
        auto refusals = [&](){
            std::fflush(stderr);
            int n = 0;
            if(FILE* f = std::fopen(errPath.c_str(), "r")){
                std::fseek(f, hookAt, SEEK_SET);
                char buf[512];
                while(std::fgets(buf, sizeof buf, f)) n += std::strstr(buf, "cpptiff test hook devalloc") != nullptr;
                hookAt = std::ftell(f);
                std::fclose(f);
            }
            return n;
        };
        gpuReleaseTiffBuffers();
        lastLine();
        refusals();
        std::string said;
        bool all = true;
        const int order[11] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        std::string skipped;
        int ran = 0;
        for(const int ci : order){
            const Case &q = cs[ci];
            if(q.ends && q.write && !zstdOnGpu){
                skipped += std::string(skipped.empty() ? "" : "; ") + q.what;
                continue;
            }
            ran++;
            uint8_t r = 1;
            std::string e;
            std::unique_ptr<NoStrict> ns(q.ends ? new NoStrict : nullptr);
            std::atomic<int> done{0};
            std::atomic<uint64_t> told{0};
            if(!q.write) blank(out1, bytes);
            setenv("CPPTIFF_GPU_TEST_FAIL", q.hooks, 1);
            // (on a thread of its own, given 30 s: a call that does not return fails the check and ends the test)
            std::thread t([&]{
                GpuTiffScratch s = scratchOf(0, 0, false);
                if(q.write){
                    std::remove(pW.c_str());
                    r = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, e, q.block ? &s : nullptr);
                }
                else r = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, nullptr, 8, e, q.block ? &s : nullptr);
                told = s.needed;
                done = 1;
            });
            for(int i = 0; i < 3000 && !done.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if(!done.load()){
                check(false, std::string("L10 ") + q.what + ": the call did not return within 30 s (" + std::to_string(refusals()) +
                      " buffers refused by then)" + (said.empty() ? "" : "; before it: " + said));
                std::printf("%d of %d GPU lending checks passed\n", total - failures, total);
                std::fflush(stdout);
                std::_Exit(1);
            }
            t.join();
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            line = lastLine();
            const int n = refusals();
            bool ok;
            std::string how;
            if(q.ends && !q.write){
                const bool values = !r && right(out1, data.data(), bytes), way = has(line.text, "placed from pinned memory"), needs = !q.block || told >= atEase.needed;
                ok = values && way && needs;
                how = r ? "failed: " + e.substr(0, 120) : std::string("values ") + (values ? "right" : "WRONG") + (way ? ", on the CPU" : ", NOT on the CPU") +
                      (q.block ? ", needed " + mib(told) + (needs ? " (at least" : " (LESS than") + " the " + mib(atEase.needed) + " told with memory)" : "");
            }
            else if(q.ends){
                const bool host = has(line.text, "zstd on the host"), back = !r && readsBack(pW, false);
                ok = !r && host && back;
                how = r ? "failed: " + e.substr(0, 120) : std::string(host ? "on the host" : "not on the host") + (back ? ", the file right" : ", the file wrong");
            }
            else{
                ok = r && has(e, "Not enough GPU memory") && !has(e, "may still");
                how = !r ? "did not fail" : "\"" + e.substr(e.find("Not enough") == std::string::npos ? 0 : e.find("Not enough"), 60) + "...\"";
            }
            ok = ok && n >= 1 && n <= 40;
            all = all && ok;
            said += std::string(said.empty() ? "" : "; ") + q.what + ": " + how + ", " + std::to_string(n) + " buffers refused" + (ok ? "" : " (WRONG)");
            gpuReleaseTiffBuffers();
        }
        // (and the library reads and writes as before after them)
        const bool after = !read(pZ, out1, bytes, nullptr) && right(out1, data.data(), bytes) && !write(wks[0], nullptr) && readsBack(pW, false);
        gpuReleaseTiffBuffers();
        check(all && eased && after && ran == (zstdOnGpu ? 11 : 7), "L10 calls whose reservations the driver refuses end (" + std::to_string(ran) + " of 11 cases): " + said +
              (after ? "; a read and a write after them right" : "; A CALL AFTER THEM FAILED: " + err));
        if(!skipped.empty()) note("L10 skipped, zstd strips not being compressed on the GPU here: " + skipped);
    }

    // L11: a write with no block made while another GPU call is under way (a read on a stream behind a kernel of one
    // thread that runs 5 s, the GPU otherwise free) keeps the buffers it makes in its slots; the next write like it
    // compresses on the GPU with them and allocates nothing; once the read has ended, what they held is free again, and
    // a write like them that then ends alone leaves the free memory as it was
    if(zstdOnGpu){
        static const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        CUstream slow = nullptr;
        ck(A->cuStreamCreate(&slow, 1), "cuStreamCreate");
        gpuReleaseTiffBuffers();
        GpuTiffScratch s = scratchOf(0, 0, false);
        write(wks[0], &s);
        unsigned long long ns = 5000000000ull;
        void* args[] = {&ns};
        ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, slow, args, nullptr), "cuLaunchKernel");
        std::string rerr;
        uint8_t rr = 1;
        std::thread other([&]{ rr = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, (void*)slow, 8, rerr, nullptr); });
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        const uint64_t fA = freeNow();
        s = scratchOf(0, 0, false);
        const uint8_t r1 = write(wks[0], &s);
        const bool gpu1 = has(line.text, "zstd on the GPU");
        const uint64_t fB = freeNow();
        const Counts c0 = snap();
        s = scratchOf(0, 0, false);
        const uint8_t r2 = write(wks[0], &s);
        const uint64_t rose = risen(snap(), c0, allocKeys), fC = freeNow();
        const bool gpu2 = has(line.text, "zstd on the GPU"), back = readsBack(pW, false);
        const double own2 = line.own, slots2 = line.slots;
        other.join();
        lastLine();
        const uint64_t fE = freeNow();
        s = scratchOf(0, 0, false);
        const uint8_t r3 = write(wks[0], &s);
        const uint64_t fD = freeNow();
        check(!r1 && !r2 && !r3 && !rr && gpu1 && gpu2 && back && fB + 8*MiB < fA && near(fB, fC) && rose == 0 && own2 == 0 && slots2 > 0 &&
              fE > fB + 8*MiB && near(fD, fE),
              "L11 a zstd write with no block beside a read under way: free " + mib(fA) + " before, " + mib(fB) + " after it (its buffers kept in "
              "its slots); the next one: " + std::to_string(rose) + " allocation control calls, its own " + std::to_string((long long)own2) + " MiB, its slots "
              "hold " + std::to_string((long long)slots2) + " MiB, free " + mib(fC) + "; the read ended: free " + mib(fE) + "; a write alone after: " + mib(fD) +
              (r1 || r2 || r3 ? ": " + err : "") + (rr ? ": the read: " + rerr : ""));
        (void)mod;
    }
    else note("L11 skipped: zstd strips are not compressed on the GPU here");

    // L16: what a write with no block says as it takes its slots (takeWriteSlot's stage0, stage1 and seats) and what it
    // marks (growWriteStaging's as), seen from outside by whether a write must make pinned memory anew. Writes that are
    // held take their slots and wait on a stream behind a kernel of one thread that runs 3 s, the GPU otherwise free
    {
        std::set<uint64_t> pinKeys;
#ifdef CT_COUNT_IOCTL
        // (the control calls of a pinned allocation that no allocation of GPU memory makes)
        {
            const Counts a0 = snap();
            for(int i = 0; i < 8; i++){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, 64*MiB), "cuMemAlloc"); ck(A->cuMemFree(p), "cuMemFree"); }
            const Counts a1 = snap();
            for(int i = 0; i < 8; i++){ void* h = nullptr; ck(A->cuMemHostAlloc(&h, 16*MiB, 0), "cuMemHostAlloc"); ck(A->cuMemFreeHost(h), "cuMemFreeHost"); }
            const Counts a2 = snap();
            auto rise = [](const Counts &b, const Counts &a, uint64_t k){ return (b.count(k) ? b.at(k) : 0) - (a.count(k) ? a.at(k) : 0); };
            for(const auto &kv : a2) if(rise(a2, a1, kv.first) >= 8 && !rise(a1, a0, kv.first)) pinKeys.insert(kv.first);
        }
#endif
        static const char* ptx16 = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx16, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        CUstream slow = nullptr;
        ck(A->cuStreamCreate(&slow, 1), "cuStreamCreate");
        const std::string pA = dir + "/gl_l16a.tif", pB = dir + "/gl_l16b.tif";
        std::string said;
        bool worked = true;
        // (zz slices of 1024 x yy from dW with no block; returns the pinned allocations' control calls)
        auto w16 = [&](const std::string &p, const char* comp, uint64_t yy, uint64_t zz, CUstream s){
            std::string e;
            GpuTiffScratch sc = scratchOf(0, 0, false);
            const Counts c0 = snap();
            const uint8_t r = gpuWriteTiff(p.c_str(), (const void*)(uintptr_t)dW, X, yy, zz, 16, 1, 1, comp, "w", false, 0, (void*)s, 8, e, &sc);
            const uint64_t rose = risen(snap(), c0, pinKeys);
            if(r){ worked = false; said += "; a " + std::string(comp) + " write failed: " + e.substr(0, 160); }
            std::remove(p.c_str());
            return rose;
        };
        // (held() under way with its slots taken while free() runs; what free() returned)
        auto beside = [&](auto held, auto free){
            unsigned long long ns = 3000000000ull;
            void* args[] = {&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, slow, args, nullptr), "cuLaunchKernel");
            std::thread other([&]{ held(); });
            std::this_thread::sleep_for(std::chrono::milliseconds(800));
            const uint64_t n = free();
            const bool still = A->cuStreamQuery(slow) != 0;
            other.join();
            if(!still){ worked = false; said += "; the held write was not held long enough"; }
            return n;
        };
        lastLine();
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "24", 1);
        // (a) an uncompressed write of 28 MiB (parts of 24 and 4 MiB: 30 and 5 pinned) and one of 40 MiB (24 and 16: 30
        // and 20), one beside the other; then one like the second alone: 20 more to pin in the first's pair, whose first
        // buffer is as big. Each in turn held, so that the first's pair comes first once
        uint64_t a1 = 0, a2 = 0;
        for(const bool first : {true, false}){
            gpuReleaseTiffBuffers();
            auto w28 = [&](CUstream s){ return w16(pB, "none", 1024, 14, s); };
            auto w40 = [&](CUstream s){ return w16(pA, "none", 10240, 2, s); };
            a1 += beside([&]{ first ? w28(slow) : w40(slow); }, [&]{ return first ? w40(nullptr) : w28(nullptr); });
            a2 += w40(nullptr);
        }
        // (b) a zstd write held, which makes its GPU buffers in its slots, and the uncompressed one beside it; then both
        // again: the zstd write takes the pair it sat in, and leaves the other its staging
        gpuReleaseTiffBuffers();
        uint64_t b1 = 1, b2 = 0;
        if(zstdOnGpu){
            auto pair = [&]{ return beside([&]{ w16(pB, "zstd", 1024, 20, slow); }, [&]{ return w16(pA, "none", 10240, 2, nullptr); }); };
            b1 = pair();
            b2 = pair();
        }
        // (L22: 40 MiB of zeros with no block, then in a block of what that needed and 40 MiB more, each with the slots empty)
        uint64_t z1 = 0;
        std::string saidZ;
        if(zstdOnGpu){
            setenv("CPPTIFF_GPU_WRITE_PART_MB", "256", 1);
            const std::vector<uint8_t> zeros(40*MiB, 0);
            const CUdeviceptr dZ = alloc(zeros.size());
            ck(A->cuMemcpyHtoDAsync(dZ, zeros.data(), zeros.size(), nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            auto wZ = [&](CUdeviceptr b, uint64_t n){
                std::string e;
                gpuReleaseTiffBuffers();
                GpuTiffScratch sc = scratchOf(b, n, false);
                if(gpuWriteTiff(pB.c_str(), (const void*)(uintptr_t)dZ, 1024, 1024, 20, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, e, &sc) || (b && !sc.used))
                    saidZ += "; the write of zeros failed or did not use its block: " + e.substr(0, 160);
                std::remove(pB.c_str());
                return sc.needed;
            };
            const uint64_t nZ = wZ(0, 0) + 40*MiB;
            const CUdeviceptr bZ = block(nZ);
            wZ(bZ, nZ);
            z1 = w16(pA, "none", 10240, 2, nullptr);
            A->cuMemFree(bZ);
            A->cuMemFree(dZ);
        }
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        gpuReleaseTiffBuffers();
        lastLine();
        if(!zstdOnGpu || pinKeys.empty()) note("L22 not counted: no zstd strips compressed on the GPU, or no control call tells pinned memory from GPU memory here");
        else check(z1 > 0 && saidZ.empty(), "L22 a write whose strips pack to next to nothing does not pin its whole part ahead: the write of 40 MiB after it makes its own staging (" +
                   std::to_string(z1) + " control calls for pinned memory)" + saidZ);
        if(pinKeys.empty()) note("L16 not counted: no control call tells pinned memory from GPU memory here");
        else check(worked && a1 > 0 && a2 == 0 && b1 > 0 && b2 == 0,
                   "L16 a write with no block that stages its parts as they are pins nothing anew where a pair like its own is free: " + std::to_string(a2) +
                   " control calls for pinned memory (its first: " + std::to_string(a1) + "); " + (zstdOnGpu ? "beside a zstd write that sat in its own pair before: " +
                   std::to_string(b2) + " (the first time: " + std::to_string(b1) + ")" : std::string("no zstd writes on the GPU here")) + said);
        (void)mod;
    }

    // L12: one zstd write with no block at a time (its parts' limit 16 MiB), the device's free memory stepped down in
    // 4 MiB steps from 16 MiB above what its GPU route needs to 80 MiB below: every file is right and nothing is kept
    // after any of them; a write compressed on the GPU has its parts as planned, its buffers then in its slots, or
    // halved, its buffers then its own, and never smaller; it leaves 8 MiB of the device free beside them; and where
    // that does not fit it compresses on the host at once
    if(zstdOnGpu){
        NoStrict ns;
        auto partsOf = [&](){
            const size_t at = line.text.find(" parts");
            size_t b = at;
            while(b != std::string::npos && b > 0 && std::isdigit((unsigned char)line.text[b - 1])) b--;
            return at == std::string::npos || b == at ? 0 : std::atoi(line.text.substr(b, at - b).c_str());
        };
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "16", 1);
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> fill = fillTo(64*MiB);
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t r1 = write(wks[0], &s);
        const bool host1 = has(line.text, "zstd on the host");
        const int parts1 = partsOf();
        const double need = line.needed;
        unfill(fill);
        gpuReleaseTiffBuffers();
        int seats = 0, halved = 0, hosts = 0, bad = 0, n12 = 0;
        std::string first, said;
        if(!r1 && host1 && need > 120){
            for(int d = 16; d >= -80; d -= 4){
                fill = fillTo((uint64_t)(need + d)*MiB);
                const uint64_t f0 = freeNow();
                s = scratchOf(0, 0, false);
                const uint8_t r = write(wks[0], &s);
                const bool gpu = has(line.text, "zstd on the GPU"), host = has(line.text, "zstd on the host"), back = !r && readsBack(pW, false);
                const int parts = partsOf();
                const double own = line.own, slots = line.slots;
                const uint64_t f1 = freeNow();
                gpuReleaseTiffBuffers();
                unfill(fill);
                n12++;
                const bool seat = gpu && parts == parts1 && slots > 100 && own == 0;
                const bool half = gpu && parts == 2*parts1 && own > 100 && slots == 0;
                const bool onHost = host && parts == parts1;
                // (what the write made beside the 8 MiB it leaves: the figures are whole MiB, so 2 MiB of leeway)
                const bool spare = !gpu || (double)f0/MiB - (seat ? slots : own) >= 6;
                const bool ok = back && near(f0, f1) && (seat || half || onHost) && spare;
                seats += seat; halved += half; hosts += onHost;
                const std::string one = mib(f0) + " free: " + (r ? "failed: " + err.substr(0, 80) : std::string(gpu ? "GPU" : host ? "host" : "?") + ", " +
                                        std::to_string(parts) + " parts, its own " + std::to_string((long long)own) + ", its slots " +
                                        std::to_string((long long)slots) + (back ? "" : ", THE FILE WRONG") + (near(f0, f1) ? "" : ", " + mib(f1) + " free after"));
                if(!ok){ bad++; if(first.empty()) first = one; }
                if(d == 16 || d == -80 || (seat && seats == 1) || (half && halved == 1) || (onHost && hosts == 1)) said += (said.empty() ? "" : "; ") + one;
            }
        }
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        check(!r1 && host1 && parts1 > 1 && n12 == 25 && !bad && seats >= 1 && hosts >= 1,
              "L12 a zstd write with no block whose " + std::to_string(parts1) + " parts need " + std::to_string((long long)need) + " MiB, at " +
              std::to_string(n12) + " levels of free memory: " + std::to_string(seats) + " on the GPU with its buffers in its slots, " + std::to_string(halved) +
              " on the GPU in twice the parts with buffers of its own, " + std::to_string(hosts) + " on the host, " + std::to_string(bad) +
              " otherwise" + (first.empty() ? "" : " (the first: " + first + ")") + "; " + said + (r1 ? ": " + err : ""));
    }
    else note("L12 skipped: zstd strips are not compressed on the GPU here");

    // L13: two zstd writes with no block that end together (CPPTIFF_GPU_TEST_FAIL=endlinger:0: each stays 0.3 s after
    // the frees at its end, so that each makes its frees with the other still there): once both have returned nothing of
    // theirs is left on the device. (Counted until it had left, each saw the other under way, and neither freed.)
    if(zstdOnGpu){
        gpuReleaseTiffBuffers();
        const uint64_t f0 = freeNow();
        setenv("CPPTIFF_GPU_TEST_FAIL", "endlinger:0", 1);
        uint8_t r13[2] = {1, 1};
        std::string e13[2];
        const std::string p13 = pW + ".b.tif";
        auto one = [&](int k, const std::string &p){
            GpuTiffScratch s = scratchOf(0, 0, false);
            std::remove(p.c_str());
            r13[k] = gpuWriteTiff(p.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, e13[k], &s);
        };
        std::thread t1([&]{ one(0, pW); });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::thread t2([&]{ one(1, p13); });
        t1.join();
        t2.join();
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        lastLine();
        const uint64_t f1 = freeNow();
        const bool back13 = !r13[0] && !r13[1] && readsBack(pW, false) && readsBack(p13, false);
        std::remove(p13.c_str());
        gpuReleaseTiffBuffers();
        check(back13 && near(f0, f1), "L13 two zstd writes with no block that end together: free " + mib(f0) + " before, " + mib(f1) +
              " once both have returned" + (back13 ? "" : "; A WRITE FAILED OR A FILE IS WRONG: " + e13[0] + e13[1]));
    }
    else note("L13 skipped: zstd strips are not compressed on the GPU here");

    // L14: a zstd write with no block whose reservation in its slots fails part way (CPPTIFF_GPU_TEST_FAIL=devalloc:2:
    // nvCOMP's temporary memory refused at every reservation, after the strips' and the output's buffers were made in its
    // slots) while a read is under way (on a stream behind a kernel that runs 5 s), so that nothing can be freed: its
    // parts are cut below what it keeps in its slots, and what it made there becomes its own, which the cut parts use,
    // rather than stay in its slots beside a second set of its own; the temporary memory refused again, it compresses on
    // the host. Its slots hold no GPU memory at its end, the file is right, and once the read has ended (what that read
    // keeps in its own slots counted then) a write alone leaves the free memory as it was. In C order, and in MATLAB's
    // layout, whose strips are gathered on the GPU on either route: there the host route goes on with the gather buffer
    // that became the write's own, rather than make a second one in its slots
    if(zstdOnGpu) for(const bool flip : {false, true}){
        NoStrict loose;
        const WK k14{"zstd", flip};
        static const char* ptx14 = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx14, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        CUstream slow = nullptr;
        ck(A->cuStreamCreate(&slow, 1), "cuStreamCreate");
        gpuReleaseTiffBuffers();
        lastLine();
        const uint64_t f0 = freeNow();
        unsigned long long ns = 5000000000ull;
        void* args[] = {&ns};
        ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, slow, args, nullptr), "cuLaunchKernel");
        std::string rerr;
        uint8_t rr = 1;
        std::thread other([&]{ rr = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, (void*)slow, 8, rerr, nullptr); });
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        setenv("CPPTIFF_GPU_TEST_FAIL", "devalloc:2", 1);
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t r1 = write(k14, &s);
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        const bool host1 = has(line.text, "zstd on the host"), back1 = !r1 && readsBack(pW, flip);
        const double slots1 = line.slots, own1 = line.own;
        const std::string e1 = err;
        other.join();
        lastLine();
        const uint64_t fE = freeNow();
        s = scratchOf(0, 0, false);
        const uint8_t r2 = write(k14, &s);
        const uint64_t f1 = freeNow();
        gpuReleaseTiffBuffers();
        check(!r1 && !r2 && !rr && host1 && back1 && line.found && slots1 == 0 && near(fE, f1),
              std::string("L14 a zstd write") + (flip ? " of MATLAB's layout" : "") + " with no block refused its third buffer beside a read under way: " +
              (r1 ? "failed: " + e1.substr(0, 160) : std::string(host1 ? "on the host" : "NOT ON THE HOST") + (back1 ? ", the file right" : ", THE FILE WRONG")) +
              ", its own " + std::to_string((long long)own1) + " MiB, its slots hold " + std::to_string((long long)slots1) + " MiB; free " + mib(f0) +
              " before the read, " + mib(fE) + " once it had ended, " + mib(f1) + " after a write alone then" + (rr ? "; the read: " + rerr : "") + (r2 ? "; that write: " + err : ""));
        (void)mod;
    }
    else note("L14 skipped: zstd strips are not compressed on the GPU here");

    // L15: with CPPTIFF_GPU_STRICT=1, one zstd write with no block at a time (its parts' limit 16 MiB), the device's free
    // memory stepped down in 2 MiB steps from 4 MiB above what its GPU route needs to 30 MiB below: each one compresses
    // on the GPU or fails with the STRICT error, never on the host, every file written is right, and at least one runs
    // on the GPU with less than 8 MiB of the device left beside its buffers, as the same write with no scratch would
    // (with the spare a write lent memory leaves under it, its first run failed there, where the wrapper's run once more
    // of a call with no block then failed too). Its packed strips' buffers need no spare
    // either: no write that made fewer of them than at ease leaves more than 8.6 MiB of the device besides what the driver
    // keeps, where each takes up to 8 (with the spare asked beside them up to 17 stayed free in all, the strips copied back
    // one by one). The driver keeps some of what it says is free, 1.6 MiB in one process and 3.6 in the next, and refuses a
    // buffer that needs it, so what it keeps here is measured first. What a write leaves is the least free memory seen while it
    // runs, not the free memory less its buffers' sizes: the driver takes 2 MiB at a time (408 MiB for buffers of 405), and a
    // buffer freed before the write ends is not among those it reports (414 MiB held, 405 reported). 4 MiB at most were left
    // besides what the driver keeps
    if(zstdOnGpu){
        NoStrict ns;
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "16", 1);
        gpuReleaseTiffBuffers();
        std::vector<CUdeviceptr> fill = fillTo(20*MiB);
        double kept15 = (double)freeNow()/MiB;
        for(uint64_t n = (uint64_t)(kept15/2)*2; n; n -= 2){
            CUdeviceptr p = 0;
            if(A->cuMemAlloc(&p, n*MiB)) continue;
            A->cuMemFree(p);
            kept15 -= (double)n;
            break;
        }
        unfill(fill);
        fill = fillTo(64*MiB);
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t r0 = write(wks[0], &s);
        const bool host0 = has(line.text, "zstd on the host");
        const double need = line.needed;
        unfill(fill);
        gpuReleaseTiffBuffers();
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        int gpus = 0, fails = 0, tight = 0, wide = 0, bad = 0, n15 = 0;
        double madeMost = 0;
        std::string first, said;
        if(!r0 && host0 && need > 120){
            for(int d = 4; d >= -30; d -= 2){
                fill = fillTo((uint64_t)(need + d)*MiB);
                const uint64_t fA = freeNow();
                s = scratchOf(0, 0, false);
                std::atomic<bool> done{false};
                uint64_t least = fA;
                std::thread watch([&]{
                    A->cuCtxSetCurrent(ctx);
                    for(size_t f = 0, t = 0; !done; std::this_thread::sleep_for(std::chrono::microseconds(200)))
                        if(!A->cuMemGetInfo(&f, &t)) least = std::min<uint64_t>(least, f);
                });
                const uint8_t r = write(wks[0], &s);
                done = true;
                watch.join();
                const bool gpu = !r && has(line.text, "zstd on the GPU"), host = has(line.text, "zstd on the host");
                const bool strictFail = r && has(err, "CPPTIFF_GPU_STRICT is set") && has(err, "Not enough GPU memory");
                const bool back = !r && readsBack(pW, false);
                const double made = line.slots > 0 ? line.slots : line.own;
                const bool left = gpu && (double)fA/MiB - made < 6;
                gpuReleaseTiffBuffers();
                unfill(fill);
                n15++;
                const bool ok = (gpu && back && !host) || strictFail;
                gpus += gpu; fails += strictFail; tight += left;
                madeMost = std::max(madeMost, made);
                wide += gpu && made < madeMost - 1 && (double)least/MiB - std::min(kept15, 6.0) > 8.6;
                const std::string one = mib(fA) + " free: " + (r ? "failed: " + err.substr(0, 100) : std::string(gpu ? "GPU" : host ? "host" : "?") +
                                        ", buffers " + std::to_string((long long)made) + " MiB, " + mib(least) + " left at least" + (back ? "" : ", THE FILE WRONG"));
                if(!ok){ bad++; if(first.empty()) first = one; }
                if(d == 4 || d == -30 || (left && tight == 1) || (strictFail && fails == 1)) said += (said.empty() ? "" : "; ") + one;
            }
        }
        unsetenv("CPPTIFF_GPU_STRICT");
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        check(!r0 && host0 && n15 == 18 && !bad && gpus >= 1 && tight >= 1 && !wide,
              "L15 with CPPTIFF_GPU_STRICT=1 a zstd write with no block that needs " + std::to_string((long long)need) + " MiB, at " + std::to_string(n15) +
              " levels of free memory: " + std::to_string(gpus) + " on the GPU (" + std::to_string(tight) + " of them with less than 8 MiB left beside its "
              "buffers, " + std::to_string(wide) + " with more than 8.6 left besides the " + std::to_string(kept15).substr(0, 4) + " the driver keeps and strips not packed for want of it), " + std::to_string(fails) + " failed with the STRICT error, " + std::to_string(bad) + " otherwise" +
              (first.empty() ? "" : " (the first: " + first + ")") + "; " + said + (r0 ? ": " + err : ""));
    }
    else note("L15 skipped: zstd strips are not compressed on the GPU here");

    // L17: two zstd writes lent blocks are held under way, each on a stream behind a kernel of one thread that runs until the
    // test lets it end (or for 4 minutes; the GPU otherwise free), and the device is filled: three writes with no block, and L19's,
    // are refused nvCOMP's memory, each leaving an offer. The first of the two ends; then, one at a time and with a block: a
    // write in C order and one in MATLAB's layout go to the host by offers, one with CPPTIFF_GPU_STRICT=1 stays on the GPU,
    // L19's and one more take the last offers, and the next is on the GPU. The driver spreads streams over a limited number of
    // queues, and work can wait there for a kernel of another stream: a first write that stood behind the second's kernel, and came
    // back right once that ended, says nothing about the library, and all of this is run again (three times at most)
    bool again17 = zstdOnGpu;
    for(int turn17 = 1; again17; turn17++){
        again17 = false;
        // (until the word at stop, or the one at all, is set; ns: at most. At say it writes 1 as it begins and 2 as it ends, and
        // with every 4096th look, some milliseconds apart, how often it has looked and what it read at stop)
        static const char* ptx17 = ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry spin(.param .u64 ns, .param .u64 stop, .param .u64 all, .param .u64 say){\n"
            " .reg .u64 %t0, %t1, %d, %n, %a, %b, %s;\n .reg .u32 %v, %w, %c, %m;\n .reg .pred %p, %q, %r;\n"
            " ld.param.u64 %n, [ns];\n ld.param.u64 %a, [stop];\n ld.param.u64 %b, [all];\n ld.param.u64 %s, [say];\n"
            " mov.u32 %c, 0;\n mov.u32 %m, 1;\n st.volatile.global.u32 [%s], %m;\n mov.u64 %t0, %globaltimer;\n"
            "L: ld.volatile.global.u32 %v, [%a];\n add.u32 %c, %c, 1;\n setp.ne.u32 %q, %v, 0;\n @%q bra E;\n"
            " and.b32 %m, %c, 4095;\n setp.ne.u32 %r, %m, 0;\n @%r bra K;\n"
            " st.volatile.global.u32 [%s+4], %c;\n st.volatile.global.u32 [%s+8], %v;\n"
            " ld.volatile.global.u32 %w, [%b];\n setp.ne.u32 %q, %w, 0;\n @%q bra E;\n"
            "K: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n"
            "E: st.volatile.global.u32 [%s+4], %c;\n st.volatile.global.u32 [%s+8], %v;\n mov.u32 %m, 2;\n st.volatile.global.u32 [%s], %m;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx17, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        gpuReleaseTiffBuffers();
        const WK flipped = {"zstd", true};
        // (what a write needs in each layout)
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t n0 = write(wks[0], &s);
        uint64_t need17 = s.needed;
        s = scratchOf(0, 0, false);
        const uint8_t n1 = write(flipped, &s);
        need17 = std::max<uint64_t>(need17, s.needed) + MiB;
        gpuReleaseTiffBuffers();
        const CUdeviceptr b17[2] = {block(need17), block(need17)};
        // (L19's data: 256 slices of 512 rows of 32,800 bytes, each a strip of the CPU writer's, 16.02 MiB, where nvCOMP
        // compresses 16 MiB in one frame at most, so that the GPU's strips are 511 rows: 4.3 GB of one value, which take
        // next to no room in the file; not where the GPU has no room for them)
        const uint64_t TX = 16400, TY = 512, TZ = 256, tall = TX*TY*TZ*2;
        const CUdeviceptr dT = freeNow() > tall + GiB ? block(tall) : 0;
        if(dT){
            ck(A->cuMemsetD8Async(dT, 0x5a, tall, nullptr), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        }
        CUstream st17[2] = {nullptr, nullptr};
        std::string e17[2];
        uint8_t r17[2] = {1, 1};
        std::atomic<bool> ended[2] = {{false}, {false}};
        std::thread held[2];
        const std::string p17[2] = {pW + ".h0.tif", pW + ".h1.tif"};
        void* pinned = nullptr;
        ck(A->cuMemHostAlloc(&pinned, 4096, 0), "cuMemHostAlloc");
        volatile uint32_t* const stop17 = (volatile uint32_t*)pinned;
        // (words 0 and 1: each kernel's stop; 32: both kernels'; from 64 and 80: what each says)
        for(int k = 0; k < 1024; k++) stop17[k] = 0;
        // (the held writes wait for as long as the kernels run)
        setenv("CPPTIFF_GPU_TIMEOUT", "300", 1);
        for(int k = 0; k < 2; k++){
            std::remove(p17[k].c_str());
            unsigned long long ns = 240000000000ull, at = (unsigned long long)(uintptr_t)(stop17 + k),
                               all = (unsigned long long)(uintptr_t)(stop17 + 32), say = (unsigned long long)(uintptr_t)(stop17 + 64 + 16*k);
            void* args[] = {&ns, &at, &all, &say};
            ck(A->cuStreamCreate(&st17[k], 1), "cuStreamCreate");
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, st17[k], args, nullptr), "cuLaunchKernel");
            held[k] = std::thread([&, k]{
                GpuTiffScratch h = scratchOf(b17[k], need17, false);
                r17[k] = gpuWriteTiff(p17[k].c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, (void*)st17[k], 8, e17[k], &h);
                ended[k] = true;
            });
        }
        // (each counts among the writes that hold memory, and has its buffers, before its file is made)
        bool inPlace = true;
        for(int k = 0; k < 2; k++){
            const auto t0 = std::chrono::steady_clock::now();
            while(access(p17[k].c_str(), F_OK) && !ended[k] && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            inPlace = inPlace && !access(p17[k].c_str(), F_OK) && !ended[k];
        }
        setenv("CPPTIFF_GPU_TIMEOUT", "30", 1);
        std::vector<CUdeviceptr> fill = fillTo(64*MiB);
        std::string bad;
        auto want = [&](bool ok, const std::string &what){ if(!ok) bad += (bad.empty() ? "" : "; ") + what + ": " + (err.empty() ? line.text.substr(0, 260) : err.substr(0, 200)); };
        const char* const choice = "on the host by choice";
        // (L19: a write of the strips above with no block, refused memory as well, and one with a block, which goes to the host
        // by an offer: the files of both have the strips the CPU writer makes, and the data's value)
        std::string said19;
        bool good19 = true;
        auto tallWrite = [&](bool byOffer){
            std::remove(pW.c_str());
            err.clear();
            s = byOffer ? scratchOf(b17[0], need17, false) : scratchOf(0, 0, false);
            const uint8_t r = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dT, TX, TY, TZ, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err, &s);
            line = lastLine();
            uint32_t rows = 0;
            uint64_t dirs = 0;
            bool value = false;
            if(TIFF* t = r ? nullptr : TIFFOpen(pW.c_str(), "r")){
                TIFFGetField(t, TIFFTAG_ROWSPERSTRIP, &rows);
                std::vector<uint8_t> strip(TX*TY*2);
                const tmsize_t got = TIFFReadEncodedStrip(t, 0, strip.data(), (tmsize_t)strip.size());
                value = got == (tmsize_t)(rows*TX*2) && std::all_of(strip.begin(), strip.begin() + got, [](uint8_t v){ return v == 0x5a; });
                dirs = TIFFNumberOfDirectories(t);
                TIFFClose(t);
            }
            const bool route = has(line.text, "zstd on the host") && has(line.text, choice) == byOffer;
            good19 = good19 && !r && route && rows == TY && dirs == TZ && value;
            said19 += std::string(byOffer ? "; by an offer: " : "with no block: ") + (r ? "FAILED " + err.substr(0, 200) : std::to_string(rows) + " rows a strip, " +
                      std::to_string(dirs) + " slices" + (value ? "" : ", THE VALUES WRONG") + (route ? "" : ", NOT BY THAT ROUTE: " + line.text.substr(line.text.find("zstd on"), 700)));
            std::remove(pW.c_str());
        };
        // (MATLAB's layout second: its tables are bigger, and the pair that takes them holds a write of either layout)
        for(const WK &k : {wks[0], flipped, wks[0]}){
            s = scratchOf(0, 0, false);
            const uint8_t r = write(k, &s);
            want(!r && has(line.text, "short of GPU memory: zstd strips compressed on the host") && readsBack(pW, k.flip), "a write with no block");
        }
        if(dT) tallWrite(false);
        const bool both = inPlace && !ended[0] && !ended[1];
        // (write 0 is back at once when its kernel has ended. If it is not within 10 s: what the kernels say, and which of them it
        // stood behind, kernel 1 let go first if kernel 0 has ended; the rest of the block is left out, and it has failed)
        stop17[0] = 1;
        const auto stopAt = std::chrono::steady_clock::now();
        const time_t stopTime = std::time(nullptr);
        auto since = [&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now() - stopAt).count(); };
        auto back = [&](double until){ while(!ended[0] && since() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1)); return ended[0].load(); };
        if(!back(10)){
            auto kernels = [&]{
                uint32_t was[2] = {stop17[65], stop17[81]};
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                std::string t;
                for(int k = 0; k < 2; k++){
                    const volatile uint32_t* const w = stop17 + 64 + 16*k;
                    t += std::string(k ? "; " : "") + "kernel " + std::to_string(k) + (w[0] == 0 ? " not begun" : w[0] == 1 ? " runs" : " has ended") + ", " + std::to_string(w[1]) + " looks, " +
                         std::to_string(w[1] - was[k]) + " of them in 0.2 s, its stop " + (stop17[k] ? "set" : "not set") + " and read as " + std::to_string(w[2]);
                }
                return t;
            };
            char at[16] = "";
            struct tm lt;
            if(localtime_r(&stopTime, &lt)) std::strftime(at, sizeof at, "%H:%M:%S", &lt);
            const std::string first = kernels();
            const bool ended0 = stop17[64] == 2;
            std::string then;
            if(ended0){
                stop17[1] = 1;
                const double t1 = since();
                then = back(t1 + 10) ? "back " + std::to_string((int)((since() - t1)*1000)) + " ms after kernel 1 was told to stop" : "not back 10 s after kernel 1 was told to stop as well";
            }
            const bool behind1 = ended[0];
            stop17[32] = 1;
            if(!ended0){
                const double t1 = since();
                then = back(t1 + 10) ? "back " + std::to_string((int)((since() - t1)*1000)) + " ms after both kernels were told to end by another word" : "not back 10 s after both kernels were told to end by another word";
            }
            const std::string last = kernels();
            for(std::thread &h : held) h.join();
            lastLine();
            unfill(fill);
            const std::string saw = std::string(". The stop of kernel 0 set at ") + at + ", 10 s later: " + first + "; the write " + then + "; at the end: " + last + "; the writes: ";
            // (only for this one reason, and only if both writes are right)
            const bool failed = r17[0] || r17[1], right = !failed && readsBack(p17[0], false) && readsBack(p17[1], false);
            again17 = ended0 && behind1 && inPlace && right && turn17 < 3;
            if(again17) note("L17 run again, for the " + std::string(turn17 == 1 ? "second" : "third") + " time: kernel 0 had ended, but its write stood behind kernel 1 (a hardware queue in common)" + saw + "right");
            else check(false, std::string("L17 ") + (!ended0 ? "the test's own kernel ran on: kernel 0 did not end when told to" :
                         behind1 ? "kernel 0 had ended, but its write stood behind kernel 1 (a hardware queue in common), in run " + std::to_string(turn17) :
                         "a held write did not come back though its kernel had ended, nor when the other was let go") +
                         "; the rest of L17, and L19, not run" + saw + (failed ? "FAILED " + e17[0] + e17[1] : right ? "right" : "A FILE IS WRONG"));
            for(int k = 0; k < 2; k++){ std::remove(p17[k].c_str()); A->cuMemFree(b17[k]); }
            if(dT) A->cuMemFree(dT);
            A->cuMemFreeHost(pinned);
            gpuReleaseTiffBuffers();
        }
        else{
            held[0].join();
            lastLine();
            const uint64_t f0 = freeNow();
            uint64_t rose = 0;
            auto next = [&](const WK &k, bool byOffer, const std::string &what){
                const Counts c0 = snap();
                s = scratchOf(b17[0], need17, false);
                const uint8_t r = write(k, &s);
                rose += risen(snap(), c0, allocKeys);
                want(!r && has(line.text, choice) == byOffer && has(line.text, byOffer ? "zstd on the host" : "zstd on the GPU") && line.own == 0 &&
                     s.used > 0 && (s.needed == 0) == byOffer && readsBack(pW, k.flip), what);
            };
            next(wks[0], true, "C order by an offer");
            next(flipped, true, "MATLAB's layout by an offer");
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            next(wks[0], false, "CPPTIFF_GPU_STRICT=1");
            unsetenv("CPPTIFF_GPU_STRICT");
            if(dT) tallWrite(true);
            // (a write sent to the host plans by the free memory, whatever its block holds: 16 MiB here at most)
            unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
            next(wks[0], true, "the last offer");
            want(has(line.text, "parts of at most 16777216 bytes"), "the last offer's parts");
            setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
            next(wks[0], false, "no offer left");
            const uint64_t f1 = freeNow();
            const bool during = !ended[1];
            if(dT)
                check(good19, "L19 strips taller than nvCOMP compresses in one frame (512 rows of 32,800 bytes), compressed on the host, are the CPU writer's: " + said19);
            else note("L19 not run: it needs 5.3 GiB free on the GPU");
            stop17[1] = 1;
            held[1].join();
            lastLine();
            const bool files = !r17[0] && !r17[1] && readsBack(p17[0], false) && readsBack(p17[1], false);
            unfill(fill);
            for(int k = 0; k < 2; k++){ std::remove(p17[k].c_str()); A->cuMemFree(b17[k]); }
            if(dT) A->cuMemFree(dT);
            A->cuMemFreeHost(pinned);
            gpuReleaseTiffBuffers();
            check(!n0 && !n1 && bad.empty() && both && during && files && near(f0, f1) && rose == 0,
                  "L17 while the GPU is full of zstd writes, one lent a block compresses on the host for each write refused memory before it: " +
                  std::to_string(rose) + " allocation control calls, free " + mib(f0) + " before, " + mib(f1) + " after" + (bad.empty() ? "" : "; WRONG: " + bad) +
                  (both && during ? "" : inPlace ? "; the writes held under way ended too soon" : "; the writes to be held were not under way within a minute") + (files ? "" : "; THE WRITES HELD: " + e17[0] + e17[1]));
        }
        (void)mod;
    }
    if(!zstdOnGpu) note("L17 skipped: zstd strips are not compressed on the GPU here");

    // L20: zstd writes of 128 MiB lent a block of what one in parts of 16 MiB needs, on a full device, with the library's own
    // parts' limit (16 MiB by the free memory here): in the block, the free memory asked before the slots' buffers are made,
    // then a second that asks and allocates nothing; in a block with no room for the packed strips beside the five, the free
    // memory asked before they are given memory of their own; in one that holds nothing of use, the host. The files of the
    // three on the GPU are, byte for byte, the one that a write in one part makes on a free GPU
    if(zstdOnGpu){
        unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
        gpuReleaseTiffBuffers();
        auto content = [&]{
            std::vector<char> v;
            if(FILE* f = std::fopen(pW.c_str(), "rb")){
                std::fseek(f, 0, SEEK_END);
                v.resize((size_t)std::ftell(f));
                std::fseek(f, 0, SEEK_SET);
                if(std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
                std::fclose(f);
            }
            return v;
        };
        std::string bad;
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t n0 = write(wks[0], &s);
        const bool whole = has(line.text, "zstd on the GPU, 1 parts:");
        std::vector<char> first = content();
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "16", 1);
        gpuReleaseTiffBuffers();
        s = scratchOf(0, 0, false);
        const uint8_t n1 = write(wks[0], &s);
        const uint64_t need20 = s.needed;
        unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
        gpuReleaseTiffBuffers();
        // (a small write first, which asks as it ends: the free memory known is then that of before the device is filled, and the
        // write in the block has to find out)
        s = scratchOf(0, 0, false);
        const uint8_t n2 = gpuWriteTiff(pW.c_str(), (const void*)(uintptr_t)dW, X, Y, 1, 16, 1, 1, "zstd", "w", false, 0, nullptr, 8, err, &s);
        const CUdeviceptr b20 = block(need20);
        std::vector<CUdeviceptr> fill = fillTo(12*MiB);
        unsigned long long q0 = 0;
        // (parts: how the write says it was cut; more: what else must hold)
        auto one = [&](const char* what, uint64_t room, const char* parts, auto more){
            const Counts c0 = snap();
            s = scratchOf(b20, room, false);
            const uint8_t r = write(wks[0], &s);
            const uint64_t rose = risen(snap(), c0, allocKeys);
            const bool onGpu = has(line.text, "zstd on the GPU");
            std::vector<char> now = content();
            const bool same = !onGpu || now == first, ok = !r && !now.empty() && has(line.text, parts) && same && readsBack(pW, false) && more(rose, line.queries - q0);
            if(!ok) bad += std::string(bad.empty() ? "" : "; ") + what + (same ? "" : " (ANOTHER FILE)") + ", " + std::to_string(rose) + " allocation control calls, " +
                           std::to_string(line.queries - q0) + " queries: " + (r ? err.substr(0, 300) : line.text.substr(line.text.find("MB, zstd"), 700));
            q0 = line.queries;
        };
        const char* const inParts = "zstd on the GPU, 8 parts:";
        one("in its block", need20, inParts, [&](uint64_t, unsigned long long){ return line.own == 0 && has(line.text, " bytes, asked)"); });
        // (one query: in 8 parts, where the whole GPU's memory would allow one, it asks whether more is free since)
        one("once more", need20, inParts, [&](uint64_t rose, unsigned long long asked){ return line.own == 0 && rose == 0 && asked == 1; });
        one("with no room for its packed strips", need20 - 64*1024, inParts, [&](uint64_t rose, unsigned long long asked){ return line.own == 0 && rose == 0 && asked >= 1; });
        one("in a block of 1 MiB", MiB, "zstd on the host", [&](uint64_t, unsigned long long){
            return has(line.text, "short of GPU memory: zstd strips compressed on the host") && has(line.text, "parts of at most 16777216 bytes"); });
        unfill(fill);
        A->cuMemFree(b20);
        gpuReleaseTiffBuffers();
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        check(!n0 && !n1 && !n2 && whole && !first.empty() && bad.empty(),
              "L20 a write lent a block on a full GPU asks the free memory before it makes anything outside it, and its file is the one it makes in one part: " +
              mib(need20) + " needed" + (whole ? "" : ", NOT ONE PART ON A FREE GPU") + (bad.empty() ? "" : "; WRONG: " + bad));
    }
    else note("L20 skipped: zstd strips are not compressed on the GPU here");

    // L21: a zstd write lent a block that fails once its part's compression is queued and its packed strips' staging made
    // (CPPTIFF_GPU_TEST_FAIL=writepart:0; its slots empty before), and one that times out there too: the next write waits for
    // that work's end, allocates nothing the failed one had made, and its file is right. The one that is to time out runs
    // while a kernel fills the GPU from another stream (3 s), so that its work cannot end before it looks: work seen done at
    // the first look is no timeout, whatever the limit, and with the CPUs busy it was done by then every time
    if(zstdOnGpu){
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "256", 1);
        gpuReleaseTiffBuffers();
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t n0 = write(wks[0], &s);
        const uint64_t need21 = s.needed;
        const CUdeviceptr b21 = block(need21);
        std::string bad;
        static const char* ptx21 = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream hog = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx21, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
        unsigned long long ns = 3000000000ull;
        void* args[] = {&ns};
        for(const bool late : {false, true}){
            gpuReleaseTiffBuffers();
            setenv("CPPTIFF_GPU_TEST_FAIL", "writepart:0", 1);
            if(late){
                setenv("CPPTIFF_GPU_TIMEOUT", "0.000001", 1);
                ck(A->cuLaunchKernel(spin, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel");
            }
            s = scratchOf(b21, need21, false);
            const uint8_t r = write(wks[0], &s);
            const std::string e = err;
            const bool runs = A->cuStreamQuery(hog) != 0;
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            setenv("CPPTIFF_GPU_TIMEOUT", "30", 1);
            uint8_t r2 = 1;
            uint64_t rose = 0;
            // (counted from here: a write refused while that work runs allocates nothing either)
            const Counts c0 = snap();
            const auto t0 = std::chrono::steady_clock::now();
            while(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 30){
                s = scratchOf(b21, need21, false);
                r2 = write(wks[0], &s);
                rose = risen(snap(), c0, allocKeys);
                if(!r2 || !has(err, "the GPU is still running the work of an earlier call that timed out")) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            const bool said = has(e, "its work may still read the data"), back = !r2 && readsBack(pW, false);
            if(!(r && has(e, "CPPTIFF_GPU_TEST_FAIL") && said == late && runs == late && !r2 && rose == 0 && back))
                bad += std::string(late ? "; timed out" : "; failed") + ": \"" + e.substr(0, 200) + "\"" + (said == late ? "" : late ? " (NOT TIMED OUT)" : " (TIMED OUT)") +
                       (runs == late ? "" : late ? " (the kernel had ended)" : " (THE KERNEL RUNS)") + ", then " +
                       (r2 ? err.substr(0, 200) : std::to_string(rose) + " allocation control calls" + (back ? "" : ", THE FILE WRONG"));
        }
        ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
        (void)mod;
        A->cuMemFree(b21);
        gpuReleaseTiffBuffers();
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        check(!n0 && bad.empty(), "L21 the write after one that failed, or timed out, once its staging was made ahead uses that staging, and is right" + (bad.empty() ? "" : "; WRONG" + bad));
    }
    else note("L21 skipped: zstd strips are not compressed on the GPU here");

    // L18: a write lent a block is held under way on a stream behind a kernel of one thread (3 s, the GPU otherwise free); a
    // write with no block made meanwhile keeps its GPU buffers for later; the held one ends alone and frees them. With the
    // library's own parts' limit (one part here): with CPPTIFF_GPU_WRITE_PART_MB set a write plans by no free memory
    {
        unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
        static const char* ptx18 = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, ptx18, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
        gpuReleaseTiffBuffers();
        GpuTiffScratch s = scratchOf(0, 0, false);
        const uint8_t n0 = write(wks[0], &s);
        const uint64_t need18 = s.needed + MiB;
        const CUdeviceptr b18 = block(need18);
        // (its slots made: the held write then allocates nothing)
        s = scratchOf(b18, need18, false);
        const uint8_t n1 = write(wks[0], &s);
        CUstream st18 = nullptr;
        ck(A->cuStreamCreate(&st18, 1), "cuStreamCreate");
        unsigned long long ns = 3000000000ull;
        void* args[] = {&ns};
        ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, st18, args, nullptr), "cuLaunchKernel");
        uint8_t r18 = 1;
        std::string e18;
        std::atomic<bool> ended{false};
        const std::string p18 = pW + ".h.tif";
        std::thread held([&]{
            GpuTiffScratch h = scratchOf(b18, need18, false);
            r18 = gpuWriteTiff(p18.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, (void*)st18, 8, e18, &h);
            ended = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        s = scratchOf(0, 0, false);
        const uint8_t r1 = write(wks[0], &s);
        // (its line, printed after its end's query, says how many the library had made)
        const unsigned long long q1 = line.queries;
        const bool during = !ended;
        const uint64_t f1 = freeNow();
        held.join();
        const unsigned long long q2 = lastLine().queries;
        const uint64_t f2 = freeNow();
        s = scratchOf(b18, need18, false);
        const uint8_t r2 = write(wks[0], &s);
        setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
        unsigned long long kept = 0;
        const size_t at18 = line.text.find("(free memory ");
        const bool asLast = at18 != std::string::npos && std::sscanf(line.text.c_str() + at18, "(free memory %llu bytes", &kept) == 1 && has(line.text, "as last asked");
        const unsigned long long q3 = line.queries;
        const bool files = !r18 && !r1 && !r2 && readsBack(p18, false) && readsBack(pW, false);
        std::remove(p18.c_str());
        A->cuMemFree(b18);
        gpuReleaseTiffBuffers();
        check(!n0 && !n1 && files && during && f2 > f1 && q2 == q1 && q3 == q2 && asLast && kept >= f2 && kept <= f2 + 32*MiB,
              "L18 a lent write that ends after a write with no block and frees its buffers: free " + mib(f1) + " before, " + mib(f2) + " after; " +
              std::to_string(q2 - q1) + " queries by its end, " + std::to_string(q3 - q2) + " more by the next write's, which plans by " + mib(kept) + (asLast ? " as last asked" : "") +
              (files ? "" : "; A WRITE FAILED OR A FILE IS WRONG: " + err + e18) + (during ? "" : "; the held write ended too soon"));

        // L23: a write lent a block, its slots empty, with a limit of 2 s, while the same kernel, of 6 s, fills the GPU from another stream
        // (the limit counts from the end of the caller's own earlier work, so not behind it on the write's stream): it fails at the limit while
        // the kernel runs, whatever it pins once its work is queued; the next write, once that work has ended, is right. It is back before
        // twice the limit: the time before the limit's clock starts is the driver's, which pins the staging, and not the limit's, and a pinning
        // took 0.5 s, not 0.04, beside other programs
        if(zstdOnGpu){
            unsetenv("CPPTIFF_GPU_WRITE_PART_MB");
            const CUdeviceptr b23 = block(need18);
            // (what its strips pack to known, and room in the block for them: its staging is made ahead)
            s = scratchOf(b23, need18, false);
            const uint8_t n23 = write(wks[0], &s);
            gpuReleaseTiffBuffers();
            setenv("CPPTIFF_GPU_TIMEOUT", "2", 1);
            unsigned long long ns23 = 6000000000ull;
            void* args23[] = {&ns23};
            CUstream hog = nullptr;
            ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
            ck(A->cuLaunchKernel(spin, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hog, args23, nullptr), "cuLaunchKernel");
            std::string e23;
            GpuTiffScratch h = scratchOf(b23, need18, false);
            const auto t0 = std::chrono::steady_clock::now();
            const uint8_t r23 = gpuWriteTiff(p18.c_str(), (const void*)(uintptr_t)dW, X, Y, Z, 16, 1, 1, "zstd", "w", false, 0, (void*)st18, 8, e23, &h);
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const bool runs = A->cuStreamQuery(hog) != 0;
            // (its staging: the pinned memory the write left in its slots, as the next one's line says it)
            setenv("CPPTIFF_GPU_TIMEOUT", "30", 1);
            ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
            uint8_t r24 = 1;
            uint64_t rose = 0;
            for(int i = 0; i < 100 && r24; i++){
                const Counts c0 = snap();
                s = scratchOf(b23, need18, false);
                r24 = write(wks[0], &s);
                rose = risen(snap(), c0, allocKeys);
                if(r24 && !has(err, "the GPU is still running the work of an earlier call that timed out")) break;
                if(r24) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::remove(p18.c_str());
            A->cuMemFree(b23);
            gpuReleaseTiffBuffers();
            setenv("CPPTIFF_GPU_WRITE_PART_MB", "8", 1);
            char said[96];
            std::snprintf(said, sizeof said, "%.2f s, then %llu allocation control calls", took, (unsigned long long)rose);
            // (the limit's error, not a CUDA error's, which ends with the same words; and once the limit, not twice)
            check(!n23 && r23 && has(e23, "within CPPTIFF_GPU_TIMEOUT (2 s); its work may still read the data") && runs && took >= 2 && took < 4 && !r24 && rose == 0 && readsBack(pW, false),
                  std::string("L23 a write whose work the GPU cannot start within its limit fails at the limit, its staging pinned meanwhile: ") + said +
                  (!r23 ? "; IT DID NOT FAIL" : has(e23, "within CPPTIFF_GPU_TIMEOUT (2 s)") ? "" : "; ANOTHER ERROR: " + e23) + (runs ? "" : "; the kernel had ended") + (r24 ? "; THE NEXT WRITE FAILED: " + err : ""));
        }
        else note("L23 skipped: zstd strips are not compressed on the GPU here");
        (void)mod;
    }

    // X7: a lent read in a child made by fork() after the parent used CUDA
    {
        const CUdeviceptr b = block(needR[0]);
        int fd[2];
        if(pipe(fd)) note("X7 not run: no pipe");
        else{
            const pid_t pid = fork();
            if(pid == 0){
                close(fd[0]);
                GpuTiffScratch s0 = scratchOf(0, 0, false), s = scratchOf(b, needR[0], false);
                std::string e0, e1;
                gpuTiffGaveBack(0);
                const uint8_t r0 = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, nullptr, 2, e0, nullptr);
                const uint8_t r1 = gpuReadTiff({GpuTiffRead{pZ, {}, (void*)(uintptr_t)out1}}, false, nullptr, 2, e1, &s);
                (void)s0;
                const std::string msg = std::to_string((int)r0) + "|" + std::to_string((int)r1) + "|" + std::to_string(s.needed) + "|" + e0 + "|" + e1;
                if(::write(fd[1], msg.data(), msg.size()) < 0){}
                close(fd[1]);
                _exit(0);
            }
            close(fd[1]);
            std::string got;
            char buf[4096];
            ssize_t k;
            while((k = ::read(fd[0], buf, sizeof buf)) > 0) got.append(buf, (size_t)k);
            close(fd[0]);
            int status = 0;
            waitpid(pid, &status, 0);
            std::vector<std::string> f;
            size_t at = 0;
            for(int i = 0; i < 4; i++){ const size_t e = got.find('|', at); if(e == std::string::npos) break; f.push_back(got.substr(at, e - at)); at = e + 1; }
            f.push_back(at <= got.size() ? got.substr(at) : "");
            const bool ok = WIFEXITED(status) && !WEXITSTATUS(status) && f.size() == 5 && f[0] == "1" && f[1] == "1" && f[2] == "0" && f[3] == f[4] && !f[3].empty();
            check(ok, "X7 a lent read in a child forked after the parent used CUDA: the error a read without a block has there, needed 0: \"" +
                  got.substr(0, 300) + "\", its wait status " + std::to_string(status));
        }
        A->cuMemFree(b);
    }

    std::fflush(stderr);
    std::printf("%d of %d GPU lending checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
#else
int main(){
    std::printf("GPU lending tests skipped: GPU reads and writes run on Linux only\n");
    return 77;
}
#endif
