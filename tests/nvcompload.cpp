// How GPU reads find nvCOMP, in a process of their own each (Linux): nvcompLoadTest <mode> <fake nvCOMP library> <dir>
// refused:  only a library that calls itself nvCOMP 4.0.0 is a candidate: gpuTiffNvcompVersion refuses it and says so.
// fallback: that library first (gpuReadTiffSetNvcompLibrary), then CPPTIFF_NVCOMP_LIBRARY's: the first is refused and
//           closed, and the second used.
// note:     no nvCOMP (CPPTIFF_NVCOMP_LIBRARY names no file): an LZW GPU read prints nothing, and two zstd GPU reads
//           print, once, that nvCOMP is not available and zstd is decoded on the CPU, with how to install it (the gpu
//           extra, or CPPTIFF_NVCOMP_LIBRARY); gpuTiffNvcompVersion without loading then gives that reason.
// off:      CPPTIFF_NVCOMP=0 with nvCOMP there (CPPTIFF_NVCOMP_LIBRARY): gpuTiffNvcompVersion says it is turned off,
//           zstd GPU reads decode on the host, as the CPU reads, and print the note once with that reason and no
//           install hint; with CPPTIFF_GPU_STRICT=1 a zstd read fails and an LZW read does not.
// device:   the nvCOMP CPPTIFF_NVCOMP_LIBRARY names, on the GPU at hand: gpuTiffNvcompVersion, a strict zstd read, a zstd
//           read and write, and the note agree with whether that nvCOMP runs there (a CUDA 13 build does not on a GPU
//           older than compute capability 7.5, nor under a driver for an older CUDA).
// Skipped (exit 77) without a GPU, or when a mode needs CPPTIFF_NVCOMP_LIBRARY and it is not set, or when the system
// has an nvCOMP of its own.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include "gpu/cudaapi.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
using namespace ctcuda;

int main(int argc, char** argv){
    if(argc < 4){ std::fprintf(stderr, "usage: nvcompLoadTest refused|fallback|note <fake library> <dir>\n"); return 2; }
    const std::string mode = argv[1], fake = argv[2], dir = argv[3];
    const char* real = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
    const std::string realPath = real ? real : "";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("nvCOMP load test %s skipped: %s\n", mode.c_str(), why.c_str()); return 77; }
    std::string version;
    if(mode == "refused"){
        unsetenv("CPPTIFF_NVCOMP_LIBRARY");
        gpuReadTiffSetNvcompLibrary(fake);
        const bool ok = gpuTiffNvcompVersion(version, why);
        if(ok){ std::printf("nvCOMP load test refused skipped: the system's nvCOMP %s was found\n", version.c_str()); return 77; }
        const bool good = why.find("4.0.0") != std::string::npos && why.find("5 or 6") != std::string::npos;
        std::printf("%s  refused: %s\n", good ? "ok  " : "FAIL", why.c_str());
        return good ? 0 : 1;
    }
    if(mode == "fallback"){
        if(realPath.empty()){ std::printf("nvCOMP load test fallback skipped: CPPTIFF_NVCOMP_LIBRARY is not set\n"); return 77; }
        gpuReadTiffSetNvcompLibrary(fake);
        const bool ok = gpuTiffNvcompVersion(version, why);
        const bool good = ok && (version[0] == '5' || version[0] == '6');
        std::printf("%s  fallback: %s\n", good ? "ok  " : "FAIL", ok ? version.c_str() : why.c_str());
        return good ? 0 : 1;
    }
    if(mode == "note" || mode == "off" || mode == "device"){
        bool runs = true;
        if(mode == "device"){
            if(realPath.empty()){ std::printf("nvCOMP load test device skipped: CPPTIFF_NVCOMP_LIBRARY is not set\n"); return 77; }
            // (whether it runs here, by this test's own load of it: a CUDA 13 build needs compute capability 7.5 and a
            // driver for CUDA 13)
            const Api* A0 = api(&why);
            std::string w;
            if(!A0 || !nvcomp(A0, &w)){ std::printf("FAIL  device: this test could not load %s: %s\n", realPath.c_str(), w.c_str()); return 1; }
            CUdevice dv = 0;
            int major = 0, minor = 0;
            A0->cuDeviceGet(&dv, 0);
            A0->cuDeviceGetAttribute(&major, 75, dv);
            A0->cuDeviceGetAttribute(&minor, 76, dv);
            runs = A0->nvcompCudaVersion < 13000 || (major*10 + minor >= 75 && (A0->driverVersion <= 0 || A0->driverVersion/1000 >= (int)(A0->nvcompCudaVersion/1000)));
            const bool ok = gpuTiffNvcompVersion(version, why);
            const bool good = ok == runs && (ok || why.find("CUDA 12 build") != std::string::npos);
            std::printf("%s  device: nvCOMP %s built for CUDA %u, GPU %d.%d, driver %d: %s; gpuTiffNvcompVersion %s\n", good ? "ok  " : "FAIL",
                        A0->nvcompVersion.c_str(), A0->nvcompCudaVersion, major, minor, A0->driverVersion, runs ? "runs" : "does not run",
                        ok ? version.c_str() : why.c_str());
            if(!good) return 1;
        }
        else if(mode == "off"){
            if(realPath.empty()){ std::printf("nvCOMP load test off skipped: CPPTIFF_NVCOMP_LIBRARY is not set\n"); return 77; }
            setenv("CPPTIFF_NVCOMP", "0", 1);
            const bool ok = gpuTiffNvcompVersion(version, why);
            if(ok || why != "turned off by CPPTIFF_NVCOMP=0"){
                std::printf("FAIL  off: gpuTiffNvcompVersion %s \"%s\"\n", ok ? "true" : "false", ok ? version.c_str() : why.c_str());
                return 1;
            }
        }
        else{
            setenv("CPPTIFF_NVCOMP_LIBRARY", (dir + "/no_such_libnvcomp.so.6").c_str(), 1);
            if(gpuTiffNvcompVersion(version, why)){ std::printf("nvCOMP load test note skipped: the system's nvCOMP %s was found\n", version.c_str()); return 77; }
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
        // (the reads that nvCOMP does not decode are decoded on the host: not strict, also where the suite runs with it)
        if(!(runs && mode == "device")) unsetenv("CPPTIFF_GPU_STRICT");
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
        // (the note's reason: turned off, with no install hint; not found, with one; a CUDA 13 build that does not run
        // here, with how to get the CUDA 12 one)
        const bool hint = all.find("pip install \"cpp-tiff[gpu]\"") != std::string::npos && all.find("CPPTIFF_NVCOMP_LIBRARY") != std::string::npos;
        const bool reason = mode == "off" ? all.find("nvCOMP is not available (turned off by CPPTIFF_NVCOMP=0)") != std::string::npos && !hint :
                            mode == "note" ? hint : runs || (hint && all.find("CUDA 12 build") != std::string::npos);
        // (gpuTiffNvcompVersion without loading: the note's reason)
        std::string v2, w2;
        const bool known = gpuTiffNvcompVersion(v2, w2, false);
        const bool told = runs && mode == "device" ? known && v2 == version : !known && !w2.empty() && all.find(w2) != std::string::npos;
        const int notesWant = runs && mode == "device" ? 0 : 1;
        // (in strict mode a zstd read fails exactly where nvCOMP is not used)
        const bool strictRight = runs && mode == "device" ? !r4 : r4 && e4.find("(CPPTIFF_GPU_STRICT)") != std::string::npos &&
                                 e4.rfind(CPPTIFF_GPU_ERROR_PREFIX, 0) == 0;
        // (and a zstd write from GPU memory reads back right either way)
        bool wrote = true;
        if(mode == "device"){
            std::string we;
            const std::string pw = dir + "/nl_w.tif";
            TiffInfo wi;
            std::vector<uint16_t> back(a.size());
            wrote = !A->cuMemcpyHtoDAsync(d, a.data(), a.size()*2, nullptr) && !A->cuStreamSynchronize(nullptr) &&
                    !gpuWriteTiff(pw.c_str(), (void*)(uintptr_t)d, x, y, z, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4, we) &&
                    !getTiffInfo(pw.c_str(), wi) && readTiffParallelInfo(pw.c_str(), wi, back.data(), 0, {}) && back == a;
            std::remove(pw.c_str());
        }
        const bool good = !r1 && !r2 && !r3 && n1 == 0 && n3 == notesWant && same && reason && told && strictRight && !r5 && wrote;
        std::printf("%s  %s: LZW read %d (%d notes), two zstd reads %d %d (%d notes in all, %s), data %s; strict: zstd %s, LZW %d; "
                    "without loading: %s \"%s\"; zstd write %s\n",
                    good ? "ok  " : "FAIL", mode.c_str(), r1, n1, r2, r3, n3, reason ? "the reason given" : "NOT the reason", same ? "right" : "WRONG",
                    r4 ? e4.c_str() : "did not fail", r5, known ? "true" : "false", known ? v2.c_str() : w2.c_str(), wrote ? "right" : "WRONG");
        if(!good) std::printf("stderr: %s\n", all.c_str());
        return good ? 0 : 1;
    }
    return 2;
}
