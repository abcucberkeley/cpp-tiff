// The two fields of GpuTiffScratch behind the Python wrapper's borrowing without CPPTIFF_GPU_LEND (points 13 and 14 in
// gpureadtiff.h), on a stand-in for the driver (tests/fakecuda.cpp, with tests/fakenvcomp6.cpp for nvCOMP), so without a GPU:
// what is made, asked and refused, and the values; nothing here says how fast a read is.
//   S  before nvCOMP has started, with no room for its start: 1 the read is not said to be short, and right, 2 fillBlock is right,
//      makes nothing and does not start it, 3 but fails with CPPTIFF_GPU_STRICT=1, 4 a read with no scratch then starts it where it
//      does with no such read before it
//   A1 askShort with plenty of memory: the read of a caller with no scratch, that makes and asks as much, first and warm
//   A2 askShort where the parts have no room: 1 with isShort and what the read needs, nothing made for it, its output untouched;
//      the read with no scratch after it is right
//   L1 the least block worth lending a short read: a quarter more than it has, or what holds its smallest part; for zstd strips that are
//      only copied into the output or have one sample a pixel, which the CPU decodes otherwise, more: with 2 threads one whose parts bring each CPU as many
//      streams as partWorth asks (borrowCpuStreams); no block, and the read is right, where no part is worth it (CPPTIFF_GPU_TEST_FAIL=
//      shortread:1). With as much memory free as such a block, and nothing lent, the read goes by the GPU, with less by the CPU
//   L2 a read of few strips: no block is worth lending one whose strips are too few for the CPUs all together, and a bit more
//      only one that holds all that the read needs
//   L3 deflate strips: no block is worth lending (borrowStreams)
//   A3 a read that needs under 16 MiB is not said to be short
//   A4 nor is one of uncompressed strips, which needs no GPU memory: right, with nothing made or kept
//   F1 fillBlock with 2 MiB free and blocks of 24 MiB up to what the read needs: right, no device memory made, the block's use
//      growing with it
//   F2 after a read at ease, whose buffers the library keeps: right, and none of them kept after it
//   U  a directory that would read wrong (samples of another type, an offset of 0): an error that names it for the slices that
//      hold it, and the others right
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <omp.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "gpu/gpucommon.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
#include "tiffio.h"
#include "tifftag.h"
typedef unsigned long long Ptr;
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    // (LZW reads ask for a block as zstd's do: what is tried here with one is the same for both. P3 in gpuparts.cpp: that they never do otherwise)
    setenv("CPPTIFF_GPU_TEST_FAIL", "lzwborrows:0", 1);
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto fn = [&](const char* n){ return lib ? dlsym(lib, n) : nullptr; };
    const auto setFree = (void(*)(uint64_t))fn("fake_free");
    const auto used = (uint64_t(*)())fn("fake_used");
    const auto parts = (long(*)())fn("fake_launches"), refused = (long(*)())fn("fake_refused"), made = (long(*)())fn("fake_allocs"), asked = (long(*)())fn("fake_queries");
    const auto alloc = (int(*)(Ptr*, size_t))fn("cuMemAlloc_v2");
    const auto release = (int(*)(Ptr))fn("cuMemFree_v2");
    const auto retain = (int(*)(void**, int))fn("cuDevicePrimaryCtxRetain");
    const auto setCtx = (int(*)(void*))fn("cuCtxSetCurrent");
    if(!setFree){ std::printf("FAIL the driver found is not the stand-in, which CMakeLists.txt puts first in this test's LD_LIBRARY_PATH\n"); return 1; }
    std::string why, e;
    if(!gpuReadTiffAvailable(why)){ std::printf("FAIL the stand-in driver was not taken: %s\n", why.c_str()); return 1; }
    void* ctx = nullptr;
    retain(&ctx, 0);
    setCtx(ctx);
    const uint64_t MiB = 1 << 20, x = 1024, y = 512, ease = 6144*MiB;
    auto mb = [&](const uint64_t b){ return std::to_string(b/MiB); };
    for(const char* codec : {"zstd", "lzw", "none"}) for(const bool flip : {false, true}){
        const std::string name = std::string(codec) + (flip ? ", MATLAB layout" : ""), path = dir + "/gpuidle.tif", small = dir + "/gpuidle_small.tif";
        const uint64_t z = 160;                    // (160 MiB: one part with plenty of memory, three of 64 with little)
        std::vector<uint16_t> v(x*y*z);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> (20 + (i >> 24)%3));
        if(writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", x, y, z, 0, flip, codec, 1, 0, 1) ||
           writeTiffParallelHelper(small.c_str(), v.data(), 16, "w", x, y, 2, 0, flip, codec, 1, 0, 1)){ std::printf("FAIL no file\n"); return 1; }
        Ptr out = 0;
        alloc(&out, v.size()*2);
        auto read = [&](const std::string &p, const uint64_t n, GpuTiffScratch* s){
            std::memset((void*)out, 1, v.size()*2);
            return gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e, s) == 0 && !std::memcmp((void*)out, v.data(), n);
        };
        const uint64_t all = v.size()*2;
        if(codec[0] == 'z' && !flip){
            // (its start needs 80 MiB on the stand-in, with 80 multiprocessors and modules loaded whole)
            const char* const nv = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
            void* const nvcomp = nv ? dlopen(nv, RTLD_NOW) : nullptr;
            const auto decodes = nvcomp ? (long(*)())dlsym(nvcomp, "fake_decodes") : nullptr;
            check(decodes != nullptr, "S  the stand-in for nvCOMP");
            if(!decodes) return 1;
            Ptr block = 0;
            alloc(&block, 200*MiB);
            auto filled = [&](const std::string &p, const uint64_t n){
                GpuTiffScratch f;
                f.base = (void*)(uintptr_t)block;
                f.bytes = 200*MiB;
                f.nothingCached = f.fillBlock = true;
                return read(p, n, &f);
            };
            auto toldShort = [&](const std::string &p, const uint64_t n, bool &ok){
                GpuTiffScratch t;
                t.askShort = true;
                ok = read(p, n, &t);
                return t.isShort;
            };
            setFree(30*MiB);
            bool ok = false;
            const bool told = toldShort(path, all, ok);
            check(!told && ok && !decodes(), "S1 nvCOMP not started, 30 MiB free, askShort: " + std::string(told ? "said to be short" : ok ? "right" : e.substr(0, 200)));
            const uint64_t before = used();
            made(); decodes();
            ok = filled(path, all);
            long m = made(), d = decodes();
            check(ok && !m && !d && used() == before, "S2 the same, a block of 200 to fill: " + (ok ? "right" : e.substr(0, 200)) + ", " + std::to_string(m) + " buffers made, " +
                  std::to_string(d) + " batches decoded by nvCOMP");
            setenv("CPPTIFF_GPU_STRICT", "1", 1);
            ok = filled(path, all);
            setenv("CPPTIFF_GPU_STRICT", "0", 1);
            check(!ok && !made() && used() == before && e.find("Not enough GPU memory for this read (nvCOMP has not started") != std::string::npos, "S3 the same, CPPTIFF_GPU_STRICT=1: " + (ok ? "read" : e.substr(0, 140)));
            // (first in a context reset since, where nothing was lent)
            const auto reset = (void(*)())fn("fake_reset");
            for(const bool lent : {false, true}){
                reset();
                setFree(ease);
                alloc(&out, v.size()*2);
                alloc(&block, 200*MiB);
                setFree(30*MiB);
                ok = !lent || filled(path, all);
                setFree(104*MiB);
                decodes();
                ok = read(small, x*y*4, nullptr) && ok;
                d = decodes();
                check(ok && d > 0, "S4 a read of 2 MiB, none lent, 104 MiB free" + std::string(lent ? ", after one that filled a block: " : ", the first: ") + (ok ? "right" : e.substr(0, 200)) + ", " + std::to_string(d) + " batches decoded by nvCOMP");
            }
            gpuReleaseTiffBuffers();
            release(block);
        }
        setFree(ease);
        read(path, all, nullptr);
        long n[2][3];
        bool right = true, told = false;
        for(int i = 0; i < 2; i++){
            gpuReleaseTiffBuffers();
            setFree(ease);
            GpuTiffScratch s;
            s.askShort = true;
            made(); asked(); refused();
            right = read(path, all, i ? &s : nullptr) && right;
            n[i][0] = made(); n[i][1] = asked();
            right = read(path, all, i ? &s : nullptr) && right;
            n[i][2] = made() + 100*asked();
            told = told || s.isShort;
        }
        check(right && !told && n[0][0] == n[1][0] && n[0][1] == n[1][1] && !n[0][2] && !n[1][2], "A1 " + name + ": askShort with plenty of memory: " + (right ? "right" : "WRONG: " + e) + (told ? ", said to be short" : "") + ", " +
              std::to_string(n[1][0]) + " buffers and " + std::to_string(n[1][1]) + " questions (none lent: " + std::to_string(n[0][0]) + ", " + std::to_string(n[0][1]) + "), none for the second");
        if(codec[0] == 'n' && !flip){
            for(const uint64_t f : {6, 60, 120}) for(const bool kept : {false, true}){
                setFree(ease);
                gpuReleaseTiffBuffers();
                const uint64_t before = used();
                bool ok = !kept || read(small, x*y*4, nullptr);
                setFree(f*MiB);
                GpuTiffScratch s;
                s.askShort = true;
                made(); refused();
                ok = read(path, all, &s) && ok;
                const long m = made();
                check(ok && !s.isShort && !m && !refused() && used() == before, "A4 " + name + ", " + std::to_string(f) + " MiB free" + (kept ? ", a small read's buffers kept" : "") + ": " + (ok ? "right" : "WRONG: " + e.substr(0, 160)) +
                      (s.isShort ? ", said to be short, " : ", ") + std::to_string(m) + " buffers made, " + mb(used() - before) + " MiB kept after it");
            }
            release(out);
            unlink(path.c_str());
            unlink(small.c_str());
            continue;
        }
        uint64_t needed = 0;
        for(const uint64_t f : {6, 60, 120}){
            gpuReleaseTiffBuffers();
            setFree(f*MiB);
            GpuTiffScratch s;
            s.askShort = true;
            made(); refused();
            const uint64_t before = used();
            const bool ok = read(path, all, &s);
            const long m = made();
            bool untouched = true;
            for(size_t i = 0; i < all; i += 4097) untouched = untouched && ((uint8_t*)out)[i] == 1;
            check(!ok && s.isShort && s.needed > 160*MiB && s.used <= f*MiB && s.used + 4*MiB >= f*MiB && untouched && !m && used() == before && !refused(),
                  "A2 " + name + ", " + std::to_string(f) + " MiB free: said to be short, needs " + mb(s.needed) + " MiB, has " + mb(s.used) + ", " + std::to_string(m) + " buffers made" +
                  (untouched ? "" : ", its output WRITTEN"));
            needed = s.needed;
            const uint64_t quarter = s.used + s.used/4;
            uint64_t none[2] = {0, 0};
            for(const int hook : {0, 1}){
                setenv("CPPTIFF_GPU_TEST_FAIL", hook ? "shortread:1,lzwborrows:0" : "shortread:0,lzwborrows:0", 1);
                GpuTiffScratch t;
                t.askShort = true;
                const bool done = read(path, all, &t);
                none[hook] = done && !t.isShort ? 1 : t.least;
                gpuReleaseTiffBuffers();
            }
            setenv("CPPTIFF_GPU_TEST_FAIL", "lzwborrows:0", 1);
            const bool byCpu = codec[0] == 'z';
            check(none[0] >= quarter && none[1] == (flip && !byCpu ? none[0] : 1) && (byCpu ? s.least >= none[0] && s.least < s.needed : s.least == none[0]) && (f < 60 || none[0] == quarter),
                  "L1 " + name + ", " + std::to_string(f) + " MiB free: a block is worth lending from " + mb(s.least) + " MiB (a quarter more than it has: " + mb(quarter) +
                  "), where the GPU is always faster from " + mb(none[0]) + ", where never " + (none[1] == 1 ? "none, and the read is right" : "from " + mb(none[1])));
            if(f <= 6){
                // (more than a quarter more than it has: what its smallest part takes, and little less does not hold that)
                bool held[2] = {false, false};
                std::string said;
                for(const int less : {0, 1}){
                    Ptr block = 0;
                    setFree(ease);
                    alloc(&block, none[0]);
                    setFree(2*MiB);
                    GpuTiffScratch t;
                    t.base = (void*)(uintptr_t)block;
                    t.bytes = less ? none[0]*3/4 : none[0];
                    t.nothingCached = t.fillBlock = true;
                    held[less] = read(path, all, &t);
                    if(less) said = e;
                    release(block);
                    gpuReleaseTiffBuffers();
                }
                setFree(f*MiB);
                check(none[0] > quarter && held[0] && !held[1] && said.find("for its smallest part") != std::string::npos, "L1 " + name + ": a block of " + mb(none[0]) + " MiB holds its smallest part" + (held[0] ? "" : ": NO") +
                      ", one of " + mb(none[0]*3/4) + (held[1] ? " too" : " does not: " + said.substr(0, 110)));
            }
            if(byCpu && f <= 6) for(const bool more : {false, true}){
                // (the edge lies at most a 32nd of the read's need below the least)
                // (its own memory has to bring partStreams for each CPU, the block borrowCpuStreams)
                const uint64_t edge = (uint64_t)((double)s.least*ctcuda::partStreams[ctcuda::Zstd]/ctcuda::borrowCpuStreams), own = more ? edge/4*5 : std::min(edge/5*4, edge - s.needed/26);
                gpuReleaseTiffBuffers();
                setFree(own);
                made();
                const bool ok = read(path, all, nullptr);
                const long m = made();
                gpuReleaseTiffBuffers();
                setFree(f*MiB);
                check(ok && (m > 0) == more, "L1 " + name + ", " + mb(own) + " MiB free and nothing lent: " + (ok ? "right, " : "WRONG: " + e.substr(0, 160) + ", ") + (m ? "by the GPU" : "by the CPU"));
            }
            if(byCpu && f <= 6){
                // (streams of 128 KiB)
                const long cpus = std::min(2, omp_get_num_procs()), streams = (long)(all >> 17);
                const double per = ctcuda::borrowCpuStreams*(double)cpus;   // (what a part has to bring)
                long np[2];
                for(const int less : {0, 1}){
                    Ptr block = 0;
                    setFree(ease);
                    alloc(&block, s.least);
                    setFree(2*MiB);
                    GpuTiffScratch t;
                    t.base = (void*)(uintptr_t)block;
                    t.bytes = less ? s.least*3/4 : s.least;
                    t.nothingCached = t.fillBlock = true;
                    const long p = parts();
                    check(read(path, all, &t), "L1 " + name + ", in " + mb(t.bytes) + " MiB: right");
                    np[less] = parts() - p;
                    release(block);
                    gpuReleaseTiffBuffers();
                }
                setFree(f*MiB);
                // (a read of so many parts has all but the last as big as they may be)
                check((double)streams >= 0.88*per*(double)(np[0]-1) && (double)streams < per*(double)np[1], "L1 " + name + ": " + std::to_string(np[0]) + " parts of " + std::to_string(streams/np[0]/cpus) + " streams a CPU in " + mb(s.least) +
                      " MiB, " + std::to_string(np[1]) + " of " + std::to_string(streams/np[1]/cpus) + " in " + mb(s.least*3/4));
            }
            if(byCpu && f == 60) for(const double part : {0.8, 1.25}){
                // L2 (the first slices, of 8 streams each)
                const uint64_t some = (uint64_t)std::min(160.0, part*ctcuda::borrowCpuStreams*std::min(2, omp_get_num_procs())/8);
                setFree(6*MiB);
                GpuTiffScratch t;
                t.askShort = true;
                std::memset((void*)out, 1, all);
                const bool done = gpuReadTiff({GpuTiffRead{path, {0, some}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e, &t) == 0;
                check(part < 1 ? done && !t.isShort && !std::memcmp((void*)out, v.data(), some*x*y*2) : !done && t.isShort && t.least == t.needed,
                      "L2 " + name + ", " + std::to_string(some) + " slices, " + mb(6*MiB) + " MiB free: " + (done ? "read, no block worth lending" : "a block worth lending from " + mb(t.least) + " of " + mb(t.needed) + " MiB") + (e.empty() ? "" : ": " + e.substr(0, 100)));
                gpuReleaseTiffBuffers();
                setFree(f*MiB);
            }
            const bool alone = f <= 6 || read(path, all, nullptr);
            if(f > 6) check(alone, "A2 " + name + ", " + std::to_string(f) + " MiB free: the read with none lent after it is right" + (e.empty() ? "" : ": " + e.substr(0, 160)));
        }
        gpuReleaseTiffBuffers();
        setFree(16*MiB);
        GpuTiffScratch t;
        t.askShort = true;
        check(read(small, x*y*4, &t) && !t.isShort, "A3 " + name + ": 2 MiB with 16 free: right, not said to be short");
        long last = 1 << 20;
        for(uint64_t b : {(uint64_t)44, (uint64_t)100, (uint64_t)200, (uint64_t)400, needed/MiB + 2}){
            b = std::min(b, needed/MiB + 2) & ~(uint64_t)1;
            gpuReleaseTiffBuffers();
            Ptr block = 0;
            setFree(ease);
            alloc(&block, b*MiB);
            setFree(2*MiB);
            GpuTiffScratch s;
            s.base = (void*)(uintptr_t)block;
            s.bytes = b*MiB;
            s.nothingCached = s.fillBlock = true;
            const uint64_t before = used();
            made(); refused();
            const long p = parts();
            const bool ok = read(path, all, &s);
            const long np = parts() - p, m = made();
            check(ok && !m && used() == before && np <= last && s.used <= b*MiB && s.used*2 > std::min(b*MiB, s.needed), "F1 " + name + ", a block of " + std::to_string(b) + " MiB, 2 MiB free: " +
                  (ok ? "right" : "WRONG: " + e.substr(0, 200)) + ", " + std::to_string(np) + " parts, " + mb(s.used) + " MiB of it used, " + std::to_string(m) + " buffers made");
            last = np;
            release(block);
        }
        // (the buffers that a read at ease leaves)
        Ptr block = 0;
        setFree(ease);
        gpuReleaseTiffBuffers();
        alloc(&block, 100*MiB);
        const uint64_t none = used();
        bool ok = read(path, all, nullptr);
        const uint64_t kept = used() - none;
        GpuTiffScratch s;
        s.base = (void*)(uintptr_t)block;
        s.bytes = 100*MiB;
        s.nothingCached = s.fillBlock = true;
        ok = read(path, all, &s) && ok;
        check(ok && kept > 64*MiB && used() == none, "F2 " + name + ": after a read at ease that keeps " + mb(kept) + " MiB one that fills a block: " + (ok ? "right" : "WRONG: " + e.substr(0, 200)) + ", " + mb(used() - none) + " MiB kept after it");
        release(block);
        release(out);
        unlink(path.c_str());
        unlink(small.c_str());
    }
    for(const bool flip : {false, true}) for(const char* hook : {"", "shortread:0"}){
        // L3 (with shortread:0 every part counts as worth it, deflate's too)
        const std::string path = dir + "/gpuidle.tif";
        const uint64_t z = 40, rows = 128;
        std::vector<uint16_t> v(x*y*z), want(v.size());
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> (20 + (i >> 24)%3));
        for(uint64_t k = 0; k < z; k++) for(uint64_t j = 0; j < y; j++) for(uint64_t i = 0; i < x; i++) want[(k*y + j)*x + i] = v[flip ? (k*x + i)*y + j : (k*y + j)*x + i];
        // (want: the file's slices, row by row; v: what the read is to give)
        TIFF* const tif = TIFFOpen(path.c_str(), "w");
        bool wrote = tif;
        for(uint64_t k = 0; tif && k < z; k++){
            TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, (uint32_t)x);
            TIFFSetField(tif, TIFFTAG_IMAGELENGTH, (uint32_t)y);
            TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
            TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
            TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
            TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
            TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, (uint32_t)rows);
            TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
            TIFFSetField(tif, TIFFTAG_ZIPQUALITY, 1);
            for(uint64_t s = 0; s < y/rows; s++)
                wrote = TIFFWriteEncodedStrip(tif, (uint32_t)s, &want[(k*y + s*rows)*x], (tmsize_t)(rows*x*2)) > 0 && wrote;
            wrote = TIFFWriteDirectory(tif) && wrote;
        }
        if(tif) TIFFClose(tif);
        Ptr out = 0;
        setFree(ease);
        alloc(&out, v.size()*2);
        auto read = [&](GpuTiffScratch* s){
            std::memset((void*)out, 1, v.size()*2);
            return gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, flip, nullptr, 2, e, s) == 0 && !std::memcmp((void*)out, v.data(), v.size()*2);
        };
        const bool ease_ = read(nullptr);
        gpuReleaseTiffBuffers();
        setFree(16*MiB);
        setenv("CPPTIFF_GPU_TEST_FAIL", hook, 1);
        GpuTiffScratch t;
        t.askShort = true;
        const bool done = read(&t);
        setenv("CPPTIFF_GPU_TEST_FAIL", "lzwborrows:0", 1);
        check(wrote && ease_ && (hook[0] ? !done && t.isShort : done && !t.isShort), std::string("L3 deflate") + (flip ? ", MATLAB layout" : "") + (hook[0] ? ", every part taken as worth it" : "") + ", 16 MiB free: " +
              (t.isShort ? "a block worth lending from " + mb(t.least) + " MiB" : done ? "read, no block worth lending" : "WRONG: " + e.substr(0, 160)));
        gpuReleaseTiffBuffers();
        release(out);
        unlink(path.c_str());
    }
    for(const char* codec : {"zstd", "lzw", "none"}) for(const uint64_t tile : {0, 64}) for(const bool offset : {false, true}){
        const std::string path = dir + "/gpuidle_odd.tif", name = std::string(codec) + (tile ? ", tiles" : ", strips") + (offset ? ", an offset of 0" : ", samples of another type");
        std::vector<uint16_t> v(x*y*7);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/3 + i%13)*2654435761u >> 20);
        const uint16_t offsets = tile ? 324 : 273;
        const bool made = !writeTiffParallelHelper(path.c_str(), v.data(), 16, "w", x, y, 7, 0, false, codec, 1, tile, 1) &&
                          (offset ? patchTag(path, 3, offsets, offsets, 0, 0, 1) : patchTag(path, 3, 339, 339, 3, 3));
        setFree(ease);
        Ptr out = 0;
        alloc(&out, v.size()*2);
        const uint8_t whole = gpuReadTiff({GpuTiffRead{path, {}, (void*)(uintptr_t)out}}, false, nullptr, 2, e);
        const std::string said = e;
        const uint8_t one = gpuReadTiff({GpuTiffRead{path, {3, 4}, (void*)(uintptr_t)out}}, false, nullptr, 2, e);
        const bool rest = !gpuReadTiff({GpuTiffRead{path, {4, 7}, (void*)(uintptr_t)out}}, false, nullptr, 2, e) && !std::memcmp((void*)out, v.data() + x*y*4, x*y*3*2);
        check(made && whole && one && rest && said.find("Directory 3 holds") != std::string::npos,
              "U  " + name + ": " + (whole ? said.substr(0, 300) : "READ") + (one ? "" : ", that slice READ") + (rest ? "" : ", the others FAILED: " + e.substr(0, 200)));
        release(out);
        unlink(path.c_str());
    }
    std::printf("%d of %d GPU borrowing checks passed\n", total_ - failures, total_);
    return failures ? 1 : 0;
}
