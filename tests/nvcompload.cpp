// How GPU reads find nvCOMP, in a process of their own each (Linux): nvcompLoadTest <mode> <fake nvCOMP library> <dir>
// refused:  only a library that calls itself nvCOMP 4.0.0 is a candidate: gpuTiffNvcompVersion refuses it and says so.
// fallback: that library first (gpuReadTiffSetNvcompLibrary), then CPPTIFF_NVCOMP_LIBRARY's: the first is refused and
//           closed, and the second used.
// note:     no nvCOMP (CPPTIFF_NVCOMP_LIBRARY names no file): an LZW GPU read prints nothing, and two zstd GPU reads
//           print, once, that nvCOMP is not available and zstd is decoded on the CPU.
// off:      CPPTIFF_NVCOMP=0 with nvCOMP there (CPPTIFF_NVCOMP_LIBRARY): gpuTiffNvcompVersion says it is turned off,
//           zstd GPU reads decode on the host, as the CPU reads, and print the note once with that reason; with
//           CPPTIFF_GPU_STRICT=1 a zstd read fails and an LZW read does not.
// Skipped (exit 0) without a GPU, or when a mode needs CPPTIFF_NVCOMP_LIBRARY and it is not set, or when the system
// has an nvCOMP of its own.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include "gpu/cudaapi.h"
#include "gpureadtiff.h"
#include "parallelwritetiff.h"
using namespace ctcuda;

int main(int argc, char** argv){
    if(argc < 4){ std::fprintf(stderr, "usage: nvcompLoadTest refused|fallback|note <fake library> <dir>\n"); return 2; }
    const std::string mode = argv[1], fake = argv[2], dir = argv[3];
    const char* real = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
    const std::string realPath = real ? real : "";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("nvCOMP load test %s skipped: %s\n", mode.c_str(), why.c_str()); return 0; }
    std::string version;
    if(mode == "refused"){
        unsetenv("CPPTIFF_NVCOMP_LIBRARY");
        gpuReadTiffSetNvcompLibrary(fake);
        const bool ok = gpuTiffNvcompVersion(version, why);
        if(ok){ std::printf("nvCOMP load test refused skipped: the system's nvCOMP %s was found\n", version.c_str()); return 0; }
        const bool good = why.find("4.0.0") != std::string::npos && why.find("5 or 6") != std::string::npos;
        std::printf("%s  refused: %s\n", good ? "ok  " : "FAIL", why.c_str());
        return good ? 0 : 1;
    }
    if(mode == "fallback"){
        if(realPath.empty()){ std::printf("nvCOMP load test fallback skipped: CPPTIFF_NVCOMP_LIBRARY is not set\n"); return 0; }
        gpuReadTiffSetNvcompLibrary(fake);
        const bool ok = gpuTiffNvcompVersion(version, why);
        const bool good = ok && (version[0] == '5' || version[0] == '6');
        std::printf("%s  fallback: %s\n", good ? "ok  " : "FAIL", ok ? version.c_str() : why.c_str());
        return good ? 0 : 1;
    }
    if(mode == "note" || mode == "off"){
        if(mode == "off"){
            if(realPath.empty()){ std::printf("nvCOMP load test off skipped: CPPTIFF_NVCOMP_LIBRARY is not set\n"); return 0; }
            setenv("CPPTIFF_NVCOMP", "0", 1);
            const bool ok = gpuTiffNvcompVersion(version, why);
            if(ok || why != "turned off by CPPTIFF_NVCOMP=0"){
                std::printf("FAIL  off: gpuTiffNvcompVersion %s \"%s\"\n", ok ? "true" : "false", ok ? version.c_str() : why.c_str());
                return 1;
            }
        }
        else{
            setenv("CPPTIFF_NVCOMP_LIBRARY", (dir + "/no_such_libnvcomp.so.6").c_str(), 1);
            if(gpuTiffNvcompVersion(version, why)){ std::printf("nvCOMP load test note skipped: the system's nvCOMP %s was found\n", version.c_str()); return 0; }
        }
        const Api* A = api(&why);
        CUdevice dev = 0; CUcontext ctx = nullptr; CUdeviceptr d = 0;
        const uint64_t x = 300, y = 200, z = 3;
        std::vector<uint16_t> a(x*y*z);
        for(size_t i = 0; i < a.size(); i++) a[i] = (uint16_t)(i*7 % 5000);
        const std::string lzw = dir + "/nl_lzw.tif", zst = dir + "/nl_zstd.tif", log = dir + "/nl_stderr.txt";
        if(!A || A->cuDeviceGet(&dev, 0) || A->cuDevicePrimaryCtxRetain(&ctx, dev) || A->cuCtxSetCurrent(ctx) || A->cuMemAlloc(&d, a.size()*2) ||
           writeTiffParallelHelper(lzw.c_str(), a.data(), 16, "w", x, y, z, 0, false, "lzw", 1, 0, 1) ||
           writeTiffParallelHelper(zst.c_str(), a.data(), 16, "w", x, y, z, 0, false, "zstd", 1, 0, 1)){
            std::printf("FAIL  note: setup\n");
            return 1;
        }
        // (stderr to a file, counted after each read)
        std::fflush(stderr);
        const int saved = dup(2);
        FILE* f = std::fopen(log.c_str(), "w+");
        dup2(fileno(f), 2);
        auto notes = [&](){
            std::fflush(stderr);
            std::string all;
            char buf[4096];
            std::FILE* r = std::fopen(log.c_str(), "r");
            size_t n;
            while(r && (n = std::fread(buf, 1, sizeof buf, r)) > 0) all.append(buf, n);
            if(r) std::fclose(r);
            int c = 0;
            for(size_t at = 0; (at = all.find("nvCOMP is not available", at)) != std::string::npos; at++) c++;
            return c;
        };
        std::string e1, e2, e3;
        const int r1 = gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, e1);
        const int n1 = notes();
        const int r2 = gpuReadTiff({GpuTiffRead{zst, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, e2);
        const int r3 = gpuReadTiff({GpuTiffRead{zst, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, e3);
        const int n3 = notes();
        dup2(saved, 2);
        std::fclose(f);
        // (the zstd read's data, as the CPU reads it; and strict mode: a zstd read fails, an LZW read does not)
        std::vector<uint16_t> h(a.size());
        const bool same = !A->cuMemcpyDtoHAsync(h.data(), d, h.size()*2, nullptr) && !A->cuStreamSynchronize(nullptr) && h == a;
        setenv("CPPTIFF_GPU_STRICT", "1", 1);
        std::string e4, e5;
        const int r4 = gpuReadTiff({GpuTiffRead{zst, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, e4);
        const int r5 = gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, e5);
        unsetenv("CPPTIFF_GPU_STRICT");
        std::string all;
        {
            char buf[4096];
            std::FILE* r = std::fopen(log.c_str(), "r");
            size_t n;
            while(r && (n = std::fread(buf, 1, sizeof buf, r)) > 0) all.append(buf, n);
            if(r) std::fclose(r);
        }
        const bool reason = mode != "off" || all.find("nvCOMP is not available (turned off by CPPTIFF_NVCOMP=0)") != std::string::npos;
        const bool good = !r1 && !r2 && !r3 && n1 == 0 && n3 == 1 && same && reason && r4 && e4.find("(CPPTIFF_GPU_STRICT)") != std::string::npos && !r5;
        std::printf("%s  %s: LZW read %d (%d notes), two zstd reads %d %d (%d notes in all, %s), data %s; strict: zstd %s, LZW %d\n",
                    good ? "ok  " : "FAIL", mode.c_str(), r1, n1, r2, r3, n3, reason ? "the reason given" : "NOT the reason", same ? "right" : "WRONG",
                    r4 ? e4.c_str() : "did not fail", r5);
        return good ? 0 : 1;
    }
    return 2;
}
