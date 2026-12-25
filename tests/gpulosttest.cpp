// GPU reads behind work set aside after a timeout, against a kernel that holds every SM of the GPU (32 blocks of 64
// threads a multiprocessor) on a stream of its own, so that the reads' kernels cannot start (Linux, an NVIDIA GPU;
// skipped without one): gpuLostTest <dir>
// grow:    a read whose slots must grow (they were made by a smaller read) ends on its own clock, 1 s, where freeing the
//          buffers it outgrew would wait for the kernel; those buffers are freed later, by a read that ends alone.
// frees behind: cuMemFree of memory that nothing uses, beside the kernel on another stream, waits for it: what the library reckons with before each free
//          (CallSlots in src/gpu/gpucommon.h). Were this to fail with a newer driver, the library would wait where it need not, no more.
// look:    a read and a write short of one GPU buffer (devalloc, a test hook) behind the kernel, which free those they have made: each ends on its own
//          clock, 1 s, where the free would wait for the kernel, and works once it has ended.
// release: gpuReleaseTiffBuffers from another thread while a read is under way behind the kernel returns at once (a
//          free would wait for the kernel), and that read reads the file right.
// context: a read in a second context of the same GPU (cuCtxCreate), set up while a read's set-aside work may still
//          run in the device's primary context, reads the file right (work set aside holds up its own context only),
//          while a read in the primary context fails at once.
// frees:   while a read's frees at its end hold its context's lock (4 s, a test hook: as behind other GPU work), a
//          small tiled write in that context ends, and then another context's read times out behind the kernel: a read
//          in that other context then fails at once, held up neither by the write (which took the contexts' lock to
//          free nothing, and then waited for that context's lock under it) nor by the context whose frees run (it has
//          nothing set aside, and is not asked), and a read in the context whose frees run waits for them and reads
//          the file right.
// query:   gpuTiffSetAsideOn, asked along the way: 0 before any loss; 1 while a read's timed-out work runs in the
//          primary context (context) and in a context of cuCtxCreate (frees), with the device's other contexts' calls
//          working, and 0 once that work has ended (asked again for at most 10 s); -1 after an exception left a read in
//          a context of cuCtxCreate (CPPTIFF_GPU_TEST_FAIL=escape:0), 0 again once that context is destroyed; 0 after a
//          read on the CPU route whose copy into out the driver refused (cpuread:0,callercopyq:0: a plain error, nothing
//          queued); -1 after one whose wait for that copy failed (cpuread:0,callercopy:0), which says its work may still
//          write into out with no slot set aside (last: the mark holds until the context is reset).
// marked:  in a context of cuCtxCreate marked so before any read made its slots' buffers, six reads and six writes
//          that lend with no block (a scratch, keep false) do not make the free memory fall: they use the slots' own
//          buffers; a read of a 512 MiB strip short of memory there, a read's and a write's setups short of it
//          (setupoom:0) each fail, with the marked context's words, and leave the free memory as it was for the warm read
//          and write after; a strict 512 MiB write with the device full works there (exact sizes), and six zstd reads
//          there keep the free memory flat too.
// The checks look for the words of the messages only, so that the test runs against any version of the library.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include "gpu/cudaapi.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "tiffio.h"

using namespace ctcuda;
static const Api* A = nullptr;
static int failures = 0, total = 0;
static void ck(CUresult r, const char* what){
    if(r){ std::printf("ERROR %s: %s\n", what, errorText(A, r).c_str()); std::exit(2); }
}
static void check(bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if(!ok) failures++;
}
static double since(std::chrono::steady_clock::time_point t0){
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static const char* const lostWords = "the GPU is still running the work of an earlier call that timed out";
static bool mayRun(const std::string &e){ return e.find("its work may still write into out") != std::string::npos; }
// (only while no other thread of the test runs: see frees)
static void setTimeout(const char* v){ if(v) setenv("CPPTIFF_GPU_TIMEOUT", v, 1); else unsetenv("CPPTIFF_GPU_TIMEOUT"); }
// (gpuTiffSetAsideOn(0) asked until it says 0, for at most 10 s: the set-aside work ends a little after the kernel)
static int clearWithin(double limit){
    const auto t0 = std::chrono::steady_clock::now();
    int q = gpuTiffSetAsideOn(0);
    while(q == 1 && since(t0) < limit){
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        q = gpuTiffSetAsideOn(0);
    }
    return q;
}

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    if(!gpuReadTiffAvailable(why)){ std::printf("GPU lost-work tests skipped: %s\n", why.c_str()); return 77; }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext primary = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&primary, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
    int sms = 1;
    A->cuDeviceGetAttribute(&sms, 16, dev);
    static const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n"
        " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
        "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
    CUmodule mod = nullptr;
    CUfunction spin = nullptr;
    ck(A->cuModuleLoadDataEx(&mod, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
    ck(A->cuModuleGetFunction(&spin, mod, "spin"), "cuModuleGetFunction");
    CUstream hog = nullptr, sa = nullptr, sb = nullptr;
    ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
    ck(A->cuStreamCreate(&sa, 1), "cuStreamCreate");
    ck(A->cuStreamCreate(&sb, 1), "cuStreamCreate");
    auto hogFor = [&](double s){
        unsigned long long ns = (unsigned long long)(s*1e9);
        void* args[] = {&ns};
        ck(A->cuLaunchKernel(spin, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    };
    auto syncAll = [&](){ for(CUstream s : {hog, sa, sb, (CUstream)nullptr}) ck(A->cuStreamSynchronize(s), "cuStreamSynchronize"); };
    // LZW stacks of 2048 x 2048 16-bit: 8 slices (64 MB) and 32 (256 MB), decoded by the GPU's kernel
    const uint64_t x = 2048, y = 2048;
    auto stack = [&](uint64_t z, const std::string &p, std::vector<uint16_t> &v){
        v.resize(x*y*z);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/7 + i % 13) % 4093);
        return !writeTiffParallelHelper(p.c_str(), v.data(), 16, "w", x, y, z, 0, false, "lzw", 1, 0, 1);
    };
    std::vector<uint16_t> d64, d256;
    const std::string p64 = dir + "/gl_64.tif", p256 = dir + "/gl_256.tif";
    if(!stack(8, p64, d64) || !stack(32, p256, d256)){ std::printf("FAIL could not write the stacks\n"); return 1; }
    auto alloc = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); return p; };
    auto read = [&](const std::string &p, CUdeviceptr out, CUstream s, std::string &err){
        return gpuReadTiff({GpuTiffRead{p, {}, (void*)(uintptr_t)out}}, false, s, 4, err);
    };
    auto right = [&](CUdeviceptr out, const std::vector<uint16_t> &want){
        std::vector<uint16_t> h(want.size());
        return !A->cuMemcpyDtoHAsync(h.data(), out, h.size()*2, nullptr) && !A->cuStreamSynchronize(nullptr) && h == want;
    };
    // (the same for memory of another context, current for the copy)
    auto rightIn = [&](CUcontext c, CUdeviceptr out, const std::vector<uint16_t> &want){
        ck(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
        const bool ok = right(out, want);
        ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
        return ok;
    };
    // (once the kernel has ended: retried while the set-aside work runs, for at most 60 s)
    auto readWhenFree = [&](const std::string &p, CUdeviceptr out, std::string &err){
        const auto t0 = std::chrono::steady_clock::now();
        uint8_t r = 1;
        do{
            r = read(p, out, sa, err);
            if(r && err.find(lostWords) != std::string::npos) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            else break;
        } while(since(t0) < 60);
        return r;
    };
    const CUdeviceptr o64 = alloc(d64.size()*2), o64b = alloc(d64.size()*2), o256 = alloc(d256.size()*2);
    std::string err;
    {
        const int q0 = gpuTiffSetAsideOn(0);
        check(q0 == 0, "query: nothing set aside before any loss: " + std::to_string(q0));
    }

    // grow
    {
        gpuReleaseTiffBuffers();
        if(read(p64, o64, sa, err)){ std::printf("FAIL grow: the first read: %s\n", err.c_str()); return 1; }
        syncAll();
        hogFor(8);
        setTimeout("1");
        const auto t0 = std::chrono::steady_clock::now();
        const uint8_t r = read(p256, o256, sa, err);
        const double sec = since(t0);
        setTimeout(nullptr);
        check(r && mayRun(err) && sec < 3, "grow: a read whose buffers must grow behind the kernel, limit 1 s: " +
              std::string(r ? "" : "it worked, ") + std::to_string(sec).substr(0, 5) + " s, " + err.substr(0, 90));
        ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
        size_t free0 = 0, free1 = 0, tot = 0;
        ck(A->cuMemGetInfo(&free0, &tot), "cuMemGetInfo");
        const uint8_t r2 = readWhenFree(p64, o64, err);
        syncAll();
        ck(A->cuMemGetInfo(&free1, &tot), "cuMemGetInfo");
        check(!r2 && right(o64, d64) && free1 >= free0 + ((size_t)64 << 20),
              "grow: once the kernel ended, a read that ends alone frees the buffers outgrown (" +
              std::to_string(((long long)free1 - (long long)free0) >> 20) + " MiB)" + (r2 ? ": " + err : ""));
    }
    // frees behind
    {
        syncAll();
        const CUdeviceptr spare = alloc((uint64_t)4 << 20);
        hogFor(3);
        const auto t0 = std::chrono::steady_clock::now();
        ck(A->cuMemFree(spare), "cuMemFree");
        const double sec = since(t0);
        check(sec > 2, "frees behind: a free of unused memory while a kernel of 3 s runs on another stream: " + std::to_string(sec).substr(0, 5) + " s");
    }
    // look
    for(const bool writes : {false, true}){
        syncAll();
        gpuReleaseTiffBuffers();
        const std::string pw = dir + "/gl_look.tif";
        auto call = [&](){
            return writes ? gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)o64, x, y, 8, 16, 1, 1, "lzw", "w", true, 0, sa, 4, err) : read(p64, o64b, sa, err);
        };
        hogFor(6);
        setTimeout("1");
        setenv("CPPTIFF_GPU_TEST_FAIL", writes ? "devalloc:3" : "devalloc:2", 1);
        const auto t0 = std::chrono::steady_clock::now();
        const uint8_t r = call();
        const double sec = since(t0);
        const std::string first = err;
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        setTimeout(nullptr);
        syncAll();
        const int q = clearWithin(10);
        const uint8_t r2 = call();
        check(r && first.find("within CPPTIFF_GPU_TIMEOUT") != std::string::npos && sec < 3 && q == 0 && !r2, std::string("look: a ") + (writes ? "write" : "read") + " short of a buffer behind the kernel, limit 1 s: " +
              (r ? "" : "it worked, ") + std::to_string(sec).substr(0, 5) + " s, " + first.substr(0, 90) + "; once it ended: " + (r2 ? err.substr(0, 120) : std::string("right")));
        std::remove(pw.c_str());
    }
    // release
    {
        syncAll();
        // (four slots with buffers, made by two reads at once, idle when the kernel starts)
        std::thread t([&](){ std::string e; read(p64, o64b, sb, e); });
        read(p64, o64, sa, err);
        t.join();
        syncAll();
        ck(A->cuMemsetD8Async(o64, 0xab, d64.size()*2, nullptr), "cuMemsetD8Async");
        syncAll();
        hogFor(5);
        uint8_t r = 1;
        std::string e2;
        std::thread reader([&](){ r = read(p64, o64, sa, e2); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const auto t0 = std::chrono::steady_clock::now();
        gpuReleaseTiffBuffers();
        const double sec = since(t0);
        reader.join();
        syncAll();
        check(sec < 0.1, "release: gpuReleaseTiffBuffers while a read is under way behind the kernel returns in " + std::to_string(sec).substr(0, 6) + " s");
        check(!r && right(o64, d64), "release: that read reads the file right" + (r ? ": " + e2 : std::string()));
    }
    // context
    {
        syncAll();
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
        auto destroy = lib ? (CUresult (*)(CUcontext))dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        if(!create || !destroy){ std::printf("FAIL context: no cuCtxCreate\n"); failures++; }
        else{
            CUcontext second = nullptr;
            ck(create(&second, 0, dev), "cuCtxCreate");
            const CUdeviceptr o2 = alloc(d64.size()*2);
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            hogFor(8);
            setTimeout("1");
            const uint8_t r1 = read(p64, o64, sa, err);
            setTimeout(nullptr);
            // (the second context's first call: its kernels loaded and its buffers made beside the set-aside work, its GPU
            // work sharing the GPU with the kernel)
            const auto t0 = std::chrono::steady_clock::now();
            std::string e2;
            const uint8_t r2 = read(p64, o2, nullptr, e2);
            const double sec = since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            std::string e3;
            const uint8_t r3 = read(p64, o64b, sb, e3);
            const double sec3 = since(t1);
            const int qRun = gpuTiffSetAsideOn(0);
            const bool still = A->cuStreamQuery(hog) == 600 /* CUDA_ERROR_NOT_READY */;
            check(r1 && mayRun(err), "context: a read in the primary context behind the kernel times out" + (r1 ? std::string() : std::string(": it worked")));
            check(qRun == 1 && still, "query: 1 while the primary context's timed-out work runs, after a second context's read worked: " + std::to_string(qRun));
            check(!r2 && rightIn(second, o2, d64) && still,
                  "context: a read in a second context of the GPU, set up while the primary's set-aside work runs, reads the file right (" +
                  std::to_string(sec).substr(0, 6) + " s, the kernel still running after: " + (still ? "yes" : "no") + ")" + (r2 ? ": " + e2.substr(0, 90) : std::string()));
            check(r3 && e3.find(lostWords) != std::string::npos && sec3 < 0.1,
                  "context: a read in the primary context then fails at once (" + std::to_string(sec3).substr(0, 6) + " s): " + e3.substr(0, 90));
            ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
            const int qEnd = clearWithin(10);
            check(qEnd == 0, "query: 0 once the primary context's set-aside work has ended: " + std::to_string(qEnd));
            readWhenFree(p64, o64, err);
            syncAll();
            ck(A->cuCtxSetCurrent(second), "cuCtxSetCurrent");
            A->cuMemFree(o2);
            destroy(second);
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
        }
    }
    // frees
    {
        syncAll();
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
        auto destroy = lib ? (CUresult (*)(CUcontext))dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        if(!create || !destroy){ std::printf("FAIL frees: no cuCtxCreate\n"); failures++; }
        else{
            // (context Y, with the kernel of its own, its stream and an output)
            CUcontext Y = nullptr;
            ck(create(&Y, 0, dev), "cuCtxCreate");
            CUmodule modY = nullptr;
            CUfunction spinY = nullptr;
            CUstream hogY = nullptr;
            ck(A->cuModuleLoadDataEx(&modY, ptx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
            ck(A->cuModuleGetFunction(&spinY, modY, "spin"), "cuModuleGetFunction");
            ck(A->cuStreamCreate(&hogY, 1), "cuStreamCreate");
            const CUdeviceptr oY = alloc(d64.size()*2), oY2 = alloc(d64.size()*2);
            std::string e0;
            if(read(p64, oY, nullptr, e0)){ std::printf("FAIL frees: a read in Y: %s\n", e0.c_str()); failures++; }
            // (X, the primary context: the data of a tiled write)
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            const CUdeviceptr wsrc = alloc(d64.size()*2);
            ck(A->cuMemcpyHtoDAsync(wsrc, d64.data(), d64.size()*2, nullptr), "cuMemcpyHtoDAsync");
            syncAll();
            // (the variables the calls read, set while no other thread runs and unset once every thread has been joined:
            // setenv while another thread calls getenv, as each read and write does, can crash it. T1 and T3, not behind
            // a kernel, read with the 1 s limit T2 needs too.)
            setenv("CPPTIFF_GPU_TEST_FAIL", "freedelay:0", 1);
            setTimeout("1");
            // T1: a read in X whose frees at its end take 4 s
            double sec1 = 0;
            std::thread t1([&](){
                const auto u0 = std::chrono::steady_clock::now();
                std::string e;
                read(p64, o64, sa, e);
                sec1 = since(u0);
            });
            // (the hook left set until T4 has been timed: the calls between keep their buffers, and do not reach it)
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            // T3: a small tiled write in X, which ends (and would free) while T1's frees run
            const std::string pw = dir + "/gl_tiled.tif";
            double sec3 = 0;
            std::thread t3([&](){
                const auto u0 = std::chrono::steady_clock::now();
                std::string e;
                gpuWriteTiff(pw.c_str(), (void*)(uintptr_t)wsrc, 256, 256, 1, 16, 1, 1, "lzw", "w", false, 16, sa, 4, e);
                sec3 = since(u0);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            // T2: a read in Y behind Y's kernel, limit 1 s, which times out and sets its slots aside
            ck(A->cuCtxSetCurrent(Y), "cuCtxSetCurrent");
            {
                unsigned long long ns = 8000000000ull;
                void* args[] = {&ns};
                ck(A->cuLaunchKernel(spinY, 32*(unsigned)sms, 1, 1, 64, 1, 1, 0, hogY, args, nullptr), "cuLaunchKernel");
            }
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            uint8_t r2 = 0;
            std::string e2;
            double sec2 = 0;
            std::thread t2([&](){
                const auto u0 = std::chrono::steady_clock::now();
                r2 = read(p64, oY, nullptr, e2);
                sec2 = since(u0);
            });
            t2.join();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            // T4: a read in Y, while Y's work is set aside and T1's frees still run in X
            const auto t0 = std::chrono::steady_clock::now();
            std::string e4;
            const uint8_t r4 = read(p64, oY2, nullptr, e4);
            const double sec = since(t0);
            // T5: a read in X then: it waits for T1's frees (a slot of X is taken under the lock they hold) and reads (its
            // own frees as it ends alone are delayed by the hook too: about 6 s in all)
            const auto t5 = std::chrono::steady_clock::now();
            std::string e5;
            const uint8_t r5 = read(p64, o64b, sb, e5);
            const double sec5 = since(t5);
            const int qY = gpuTiffSetAsideOn(0);
            const bool stillY = [&]{ ck(A->cuCtxSetCurrent(Y), "cuCtxSetCurrent"); const bool b = A->cuStreamQuery(hogY) == 600; ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent"); return b; }();
            check(qY == 1 && stillY, "query: 1 while the cuCtxCreate context's timed-out work runs, after a read in the primary context worked: " + std::to_string(qY));
            check(r2 && mayRun(e2) && sec2 < 3, "frees: the read in Y behind its kernel times out on its own clock (" + std::to_string(sec2).substr(0, 5) + " s)" +
                  (r2 ? std::string() : std::string(": it worked")));
            check(r4 && e4.find(lostWords) != std::string::npos && sec < 0.1,
                  "frees: a read in Y while X's frees run and Y's work is set aside fails at once (" + std::to_string(sec).substr(0, 6) + " s): " + e4.substr(0, 80));
            check(!r5 && right(o64b, d64),
                  "frees: a read in X meanwhile, beside Y's set-aside work, reads the file right (" + std::to_string(sec5).substr(0, 5) + " s)" +
                  (r5 ? ": " + e5.substr(0, 90) : std::string()));
            t1.join();
            t3.join();
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            setTimeout(nullptr);
            // (T1 must have made its delayed frees, else the checks above test nothing)
            check(sec1 >= 4, "frees: the read in X made its frees, delayed 4 s, while the others ran (" + std::to_string(sec1).substr(0, 5) + " s)");
            check(sec3 < 1, "frees: the tiled write ends at once, waiting for no other call's frees (" + std::to_string(sec3).substr(0, 5) + " s)");
            ck(A->cuCtxSetCurrent(Y), "cuCtxSetCurrent");
            ck(A->cuStreamSynchronize(hogY), "cuStreamSynchronize");
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            const int qYEnd = clearWithin(10);
            check(qYEnd == 0, "query: 0 once the cuCtxCreate context's set-aside work has ended: " + std::to_string(qYEnd));
            readWhenFree(p64, o64, err);
            syncAll();
            A->cuMemFree(wsrc);
            ck(A->cuCtxSetCurrent(Y), "cuCtxSetCurrent");
            A->cuMemFree(oY);
            A->cuMemFree(oY2);
            destroy(Y);
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            std::remove(pw.c_str());
        }
    }
    // query, escaped: an exception out of a read in a context of cuCtxCreate marks that context; destroyed, it is passed
    // over and its mark goes with it
    {
        syncAll();
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
        auto destroy = lib ? (CUresult (*)(CUcontext))dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        if(!create || !destroy){ std::printf("FAIL query, escaped: no cuCtxCreate\n"); failures++; }
        else{
            CUcontext Z = nullptr;
            ck(create(&Z, 0, dev), "cuCtxCreate");
            const CUdeviceptr oz = alloc(d64.size()*2);
            std::string e;
            const uint8_t warm = read(p64, oz, nullptr, e);
            setenv("CPPTIFF_GPU_TEST_FAIL", "escape:0", 1);
            std::string what;
            bool threw = false;
            try{ read(p64, oz, nullptr, e); } catch(const std::exception &x){ threw = true; what = x.what(); }
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            const int q = gpuTiffSetAsideOn(0);
            A->cuMemFree(oz);
            destroy(Z);
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            const int qGone = gpuTiffSetAsideOn(0);
            check(!warm && threw && q == -1 && qGone == 0, "query: -1 after an exception left a read in a context of cuCtxCreate (" +
                  std::to_string(q) + ", " + what.substr(0, 60) + "), " + std::to_string(qGone) + " once that context was destroyed" +
                  (warm ? ": the warm read failed: " + e.substr(0, 80) : std::string()));
        }
    }
    // marked, bounded: a context of cuCtxCreate marked "cannot tell" before any read there made the slots' buffers (a read
    // on the CPU route whose wait for its copy into out fails), where nothing is freed: reads that lend with no block (a
    // scratch, keep false) grow and use the slots' own buffers, as without a scratch, rather than make buffers of their
    // own each, which would be kept for good: the device's free memory does not fall from the second read to the sixth,
    // the data right; the context then destroyed (its mark with it)
    {
        syncAll();
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
        auto destroy = lib ? (CUresult (*)(CUcontext))dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        if(!create || !destroy){ std::printf("FAIL marked: no cuCtxCreate\n"); failures++; }
        else{
            CUcontext M = nullptr;
            ck(create(&M, 0, dev), "cuCtxCreate");
            const CUdeviceptr oM = alloc(d256.size()*2);
            setenv("CPPTIFF_GPU_TEST_FAIL", "cpuread:0,callercopy:0", 1);
            std::string e;
            const uint8_t r0 = read(p64, oM, nullptr, e);
            unsetenv("CPPTIFF_GPU_TEST_FAIL");
            const int q = gpuTiffSetAsideOn(0);
            std::vector<uint64_t> frees;
            bool allRight = true;
            for(int i = 0; i < 6; i++){
                GpuTiffScratch sc;
                const uint8_t r = gpuReadTiff({GpuTiffRead{p256, {}, (void*)(uintptr_t)oM}}, false, nullptr, 4, e, &sc);
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                allRight = allRight && !r && right(oM, d256);
                size_t f = 0, tot = 0;
                ck(A->cuMemGetInfo(&f, &tot), "cuMemGetInfo");
                frees.push_back(f);
            }
            std::string list;
            for(const uint64_t f : frees) list += (list.empty() ? "" : ", ") + std::to_string(f >> 20);
            check(r0 && q == -1 && allRight && frees.back() + (8ull << 20) >= frees[1],
                  "marked: six reads that lend with no block in a context marked cannot tell (" + std::to_string(q) +
                  "), the free memory after each (MiB): " + list + (allRight ? "" : "; a read FAILED or was wrong: " + e.substr(0, 100)));
            // (writes there, the same: six zstd writes of that stack from oM that lend with no block, the free memory flat
            // from the second on, every file right)
            {
                const std::string pw = dir + "/gl_marked_w.tif";
                std::vector<uint64_t> wf;
                bool wRight = true;
                std::string we;
                for(int i = 0; i < 6; i++){
                    GpuTiffScratch sc;
                    const uint8_t r = gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)oM, x, y, 32, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4,
                                                   we, &sc);
                    void* b = r ? nullptr : readTiffParallelWrapperNoXYFlip(pw.c_str());
                    wRight = wRight && b && !std::memcmp(b, d256.data(), d256.size()*2);
                    std::free(b);
                    size_t f = 0, tot = 0;
                    ck(A->cuMemGetInfo(&f, &tot), "cuMemGetInfo");
                    wf.push_back(f);
                }
                std::string wl;
                for(const uint64_t f : wf) wl += (wl.empty() ? "" : ", ") + std::to_string(f >> 20);
                check(wRight && wf.back() + (8ull << 20) >= wf[1],
                      "marked: six writes that lend with no block there, the free memory after each (MiB): " + wl +
                      (wRight ? "" : "; a write FAILED or was wrong: " + we.substr(0, 100)));
                std::remove(pw.c_str());
            }
            // (a read that runs short of memory there, of one LZW strip of 512 MiB decoded (a strip is decoded whole, in one
            // part), bigger than any part before,
            // with the device filled to 32 MiB free: it fails "Not enough GPU memory", and the slots' buffers stay the
            // slots', none let go into the list nothing there frees, nor any outgrown by a growth that failed; with the fill
            // freed, the warm read works and the device's free memory is as before that read, to 8 MiB: no growth is
            // possible at 32 MiB free, so none is allowed)
            {
                const std::string pB = dir + "/gl_onestrip.tif";
                const uint32_t BW = 16384, BH = 16384;
                bool madeB = false;
                {
                    std::vector<uint16_t> one((size_t)BW*BH, 7);
                    if(TIFF* tif = TIFFOpen(pB.c_str(), "w8")){
                        madeB = TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, BW) && TIFFSetField(tif, TIFFTAG_IMAGELENGTH, BH) &&
                                TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16) && TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1) &&
                                TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) && TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
                                TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) && TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_LZW) &&
                                TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, BH);
                        madeB = madeB && TIFFWriteEncodedStrip(tif, 0, one.data(), (tmsize_t)one.size()*2) >= 0 && TIFFWriteDirectory(tif);
                        TIFFClose(tif);
                    }
                }
                if(!madeB){ std::printf("FAIL marked: the one-strip file could not be written\n"); failures++; }
                else{
                    const CUdeviceptr oB = alloc((uint64_t)BW*BH*2);
                    size_t f0 = 0, tot = 0;
                    ck(A->cuMemGetInfo(&f0, &tot), "cuMemGetInfo");
                    std::vector<CUdeviceptr> fill;
                    for(uint64_t step = 1ull << 30; step >= (1ull << 20); ){
                        size_t f = 0;
                        ck(A->cuMemGetInfo(&f, &tot), "cuMemGetInfo");
                        CUdeviceptr pf = 0;
                        if(f < (32ull << 20) + step || A->cuMemAlloc(&pf, step)){ step /= 2; continue; }
                        fill.push_back(pf);
                    }
                    // (kept to the GPU, CPPTIFF_GPU_STRICT=1; without that the same read goes by the CPU: its values and what it is told below)
                    std::string eB;
                    GpuTiffScratch sc;
                    const char* const strictIs = std::getenv("CPPTIFF_GPU_STRICT");
                    const std::string strictThen = strictIs ? strictIs : "";
                    setenv("CPPTIFF_GPU_STRICT", "1", 1);
                    const uint8_t rB = gpuReadTiff({GpuTiffRead{pB, {}, (void*)(uintptr_t)oB}}, false, nullptr, 4, eB, &sc);
                    unsetenv("CPPTIFF_GPU_STRICT");
                    std::string eH;
                    GpuTiffScratch scH;
                    ck(A->cuMemsetD8Async(oB, 0, (size_t)BW*BH*2, nullptr), "cuMemsetD8Async");
                    const uint8_t rH = gpuReadTiff({GpuTiffRead{pB, {}, (void*)(uintptr_t)oB}}, false, nullptr, 4, eH, &scH);
                    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    if(strictIs) setenv("CPPTIFF_GPU_STRICT", strictThen.c_str(), 1);
                    for(CUdeviceptr pf : fill) A->cuMemFree(pf);
                    size_t fAfter = 0;
                    ck(A->cuMemGetInfo(&fAfter, &tot), "cuMemGetInfo");
                    GpuTiffScratch sc2;
                    std::string e2;
                    const uint8_t r2 = gpuReadTiff({GpuTiffRead{p256, {}, (void*)(uintptr_t)oM}}, false, nullptr, 4, e2, &sc2);
                    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    const bool ok2 = !r2 && right(oM, d256);
                    size_t f2 = 0;
                    ck(A->cuMemGetInfo(&f2, &tot), "cuMemGetInfo");
                    const bool okH = !rH && right(oB, std::vector<uint16_t>((size_t)BW*BH, 7)), toldH = scH.needed >= (uint64_t)BW*BH*2;
                    check(okH && toldH, "marked: the same read not kept to the GPU: " + (rH ? "FAILED: " + eH.substr(0, 120) : std::string("values ") + (okH ? "right" : "WRONG")) +
                          ", needed " + std::to_string(scH.needed >> 20) + " MiB" + (toldH ? "" : ", LESS than its strip of 512"));
                    // (the marked context's words, the own context's clause, and no advice to free memory or ask an allocator
                    // again, nor the give-back words: each would wait for that context's work)
                    const bool words = eB.find("cpp-tiff keeps its own GPU buffers in this CUDA context, where work it cannot ask about may "
                                               "still run (a free there would wait for it), until the context is reset or destroyed; GPU "
                                               "memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a "
                                               "free there waits for it)") != std::string::npos &&
                                       eB.find("free GPU memory that other code holds") == std::string::npos &&
                                       eB.find("empty_cache") == std::string::npos && eB.find("free_all_blocks") == std::string::npos &&
                                       eB.find("ask that allocator again") == std::string::npos && eB.find("gives that back") == std::string::npos;
                    check(rB && eB.find("Not enough GPU memory") != std::string::npos && words && ok2 && f2 + (8ull << 20) >= f0 && fAfter + (8ull << 20) >= f0,
                          "marked: a 512 MiB strip's read short of memory there fails (" + eB.substr(0, 70) + (words ? "..., the marked context's words" :
                          "..., NOT the marked context's words: " + eB.substr(0, 400)) + "); with the fill freed the "
                          "device's free memory " + std::to_string(fAfter >> 20) + " MiB, after the warm read " + std::to_string(f2 >> 20) +
                          " MiB, before " + std::to_string(f0 >> 20) + " MiB; the warm read " + (ok2 ? "right" : "FAILED: " + e2.substr(0, 80)));
                    // (the setups there short of memory (CPPTIFF_GPU_TEST_FAIL=setupoom:0: every setup step taken as short, the
                    // call's event among them) for a read and for a write: each fails for its setup, the slots' buffers stay
                    // the slots', and the warm read and write after take no more memory)
                    {
                        size_t s0 = 0;
                        ck(A->cuMemGetInfo(&s0, &tot), "cuMemGetInfo");
                        setenv("CPPTIFF_GPU_TEST_FAIL", "setupoom:0", 1);
                        std::string eS, eW;
                        GpuTiffScratch sc3, sc4;
                        const uint8_t rS = gpuReadTiff({GpuTiffRead{p256, {}, (void*)(uintptr_t)oM}}, false, nullptr, 4, eS, &sc3);
                        const std::string pw = dir + "/gl_marked_s.tif";
                        const uint8_t rW = gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)oM, x, y, 32, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4,
                                                        eW, &sc4);
                        unsetenv("CPPTIFF_GPU_TEST_FAIL");
                        std::string e3, e4;
                        GpuTiffScratch sc5, sc6;
                        const uint8_t r3 = gpuReadTiff({GpuTiffRead{p256, {}, (void*)(uintptr_t)oM}}, false, nullptr, 4, e3, &sc5);
                        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                        const bool ok3 = !r3 && right(oM, d256);
                        const uint8_t r4 = gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)oM, x, y, 32, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4,
                                                        e4, &sc6);
                        size_t s1 = 0;
                        ck(A->cuMemGetInfo(&s1, &tot), "cuMemGetInfo");
                        std::remove(pw.c_str());
                        check(rS && eS.find("for its setup") != std::string::npos && rW && eW.find("for its setup") != std::string::npos &&
                              ok3 && !r4 && s1 + (8ull << 20) >= s0,
                              "marked: a read's and a write's setups short of memory there fail (" + eS.substr(0, 60) + " | " + eW.substr(0, 60) +
                              "); the free memory before " + std::to_string(s0 >> 20) + " MiB, after the warm read and write " +
                              std::to_string(s1 >> 20) + " MiB" + (ok3 && !r4 ? "" : "; the warm read or write FAILED: " + e3.substr(0, 60) + e4.substr(0, 60)));
                    }
                    // (a strict write (CPPTIFF_GPU_STRICT=1: no CPU route) of 512 MiB there with the device filled to the last
                    // MiB: its parts cut down and its buffers grown to exact sizes, as where nothing is marked, it writes the
                    // data (with the doubled 1.25 times sizes it failed for want of memory), and with the fill freed the warm
                    // write after takes no more memory than before; without nvCOMP a strict zstd write is refused before it
                    // starts, so it is not tried)
                    std::string nvVer, nvWhy;
                    if(!gpuTiffNvcompVersion(nvVer, nvWhy))
                        check(true, "marked: no strict 512 MiB write without nvCOMP (" + nvWhy.substr(0, 60) + ")");
                    else{
                        size_t w0 = 0;
                        ck(A->cuMemGetInfo(&w0, &tot), "cuMemGetInfo");
                        std::vector<CUdeviceptr> fill2;
                        for(uint64_t step = 1ull << 30; step >= (1ull << 20); ){
                            size_t f = 0;
                            ck(A->cuMemGetInfo(&f, &tot), "cuMemGetInfo");
                            CUdeviceptr pf = 0;
                            if(f < step || A->cuMemAlloc(&pf, step)){ step /= 2; continue; }
                            fill2.push_back(pf);
                        }
                        const std::string pw = dir + "/gl_marked_big.tif";
                        // (the variable as the run set it put back after: a STRICT run stays strict)
                        const char* strictWas = std::getenv("CPPTIFF_GPU_STRICT");
                        const std::string strictKept = strictWas ? strictWas : "";
                        setenv("CPPTIFF_GPU_STRICT", "1", 1);
                        std::string eBW;
                        GpuTiffScratch sc7;
                        const uint8_t rBW = gpuWriteTiff(pw.c_str(), (const void*)(uintptr_t)oB, BW, BH, 1, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4,
                                                         eBW, &sc7);
                        if(strictWas) setenv("CPPTIFF_GPU_STRICT", strictKept.c_str(), 1);
                        else unsetenv("CPPTIFF_GPU_STRICT");
                        const char* strictNow = std::getenv("CPPTIFF_GPU_STRICT");
                        check(strictWas ? strictNow && strictKept == strictNow : !strictNow,
                              std::string("marked: CPPTIFF_GPU_STRICT as the run set it after the strict write (") +
                              (strictWas ? "\"" + strictKept + "\"" : std::string("unset")) + " before, " +
                              (strictNow ? "\"" + std::string(strictNow) + "\"" : std::string("unset")) + " after)");
                        for(CUdeviceptr pf : fill2) A->cuMemFree(pf);
                        bool bigRight = false;
                        if(!rBW){
                            std::vector<uint16_t> want((size_t)BW*BH);
                            ck(A->cuMemcpyDtoHAsync(want.data(), oB, want.size()*2, nullptr), "cuMemcpyDtoHAsync");
                            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                            void* b = readTiffParallelWrapperNoXYFlip(pw.c_str());
                            bigRight = b && !std::memcmp(b, want.data(), want.size()*2);
                            std::free(b);
                        }
                        const std::string pw2 = dir + "/gl_marked_w2.tif";
                        std::string e5;
                        GpuTiffScratch sc8;
                        const uint8_t r5 = gpuWriteTiff(pw2.c_str(), (const void*)(uintptr_t)oM, x, y, 32, 16, 1, 1, "zstd", "w", false, 0, nullptr, 4,
                                                        e5, &sc8);
                        size_t w1 = 0;
                        ck(A->cuMemGetInfo(&w1, &tot), "cuMemGetInfo");
                        std::remove(pw.c_str());
                        std::remove(pw2.c_str());
                        check(!rBW && bigRight && !r5 && w1 + (8ull << 20) >= w0,
                              "marked: a strict 512 MiB write with the device full writes the data (" + (rBW ? "FAILED: " + eBW.substr(0, 90) :
                              bigRight ? std::string("right") : std::string("WRONG")) + "); the free memory before " +
                              std::to_string(w0 >> 20) + " MiB, after the warm write " + std::to_string(w1 >> 20) + " MiB" +
                              (r5 ? "; the warm write FAILED: " + e5.substr(0, 80) : ""));
                    }
                    // (zstd reads there, decoded by nvCOMP, whose temporary memory grows the slot's own buffer as keep
                    // does: six that lend with no block leave the free memory flat from the second on)
                    {
                        const std::string pz = dir + "/gl_marked_z.tif";
                        const bool madeZ = !writeTiffParallelHelper(pz.c_str(), d256.data(), 16, "w", x, y, 32, 0, false, "zstd", 1, 0, 1);
                        std::vector<uint64_t> zf;
                        bool zRight = madeZ;
                        std::string ez;
                        for(int i = 0; i < 6 && madeZ; i++){
                            GpuTiffScratch sc9;
                            const uint8_t rz = gpuReadTiff({GpuTiffRead{pz, {}, (void*)(uintptr_t)oM}}, false, nullptr, 4, ez, &sc9);
                            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                            zRight = zRight && !rz && right(oM, d256);
                            size_t f = 0;
                            ck(A->cuMemGetInfo(&f, &tot), "cuMemGetInfo");
                            zf.push_back(f);
                        }
                        std::string zl;
                        for(const uint64_t f : zf) zl += (zl.empty() ? "" : ", ") + std::to_string(f >> 20);
                        std::string ver, why;
                        const bool nv = gpuTiffNvcompVersion(ver, why, false);
                        check(zRight && zf.size() == 6 && zf.back() + (8ull << 20) >= zf[1],
                              "marked: six zstd reads that lend with no block there (nvCOMP " + (nv ? ver : "not loaded: " + why.substr(0, 40)) +
                              "), the free memory after each (MiB): " + zl + (zRight ? "" : "; a read FAILED or was wrong: " + ez.substr(0, 80)));
                        std::remove(pz.c_str());
                    }
                    A->cuMemFree(oB);
                }
                std::remove(pB.c_str());
            }
            A->cuMemFree(oM);
            destroy(M);
            ck(A->cuCtxSetCurrent(primary), "cuCtxSetCurrent");
            const int qGone = gpuTiffSetAsideOn(0);
            check(qGone == 0, "marked: 0 once that context was destroyed: " + std::to_string(qGone));
        }
    }
    // query, a copy refused: a read on the CPU route whose copy into out the driver refuses (CPPTIFF_GPU_TEST_FAIL=
    // cpuread:0,callercopyq:0) queued nothing: a plain error, no mark, the query 0
    {
        syncAll();
        setenv("CPPTIFF_GPU_TEST_FAIL", "cpuread:0,callercopyq:0", 1);
        std::string e;
        const uint8_t r = read(p64, o64, sa, e);
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        const int q = gpuTiffSetAsideOn(0);
        check(r && !mayRun(e) && e.find("cuMemcpyHtoDAsync") != std::string::npos && q == 0,
              "query: 0 after a read on the CPU route whose copy into out was refused, a plain error (" + std::to_string(q) + "): " + e.substr(0, 120));
    }
    // query, cannot tell: a read on the CPU route whose copy into out fails (hook) says its work may still write into out,
    // with no slot set aside, and its context is marked: -1 from then on (last: until the context is reset)
    {
        syncAll();
        setenv("CPPTIFF_GPU_TEST_FAIL", "cpuread:0,callercopy:0", 1);
        std::string e;
        const uint8_t r = read(p64, o64, sa, e);
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
        const int q = gpuTiffSetAsideOn(0);
        check(r && mayRun(e) && q == -1, "query: -1 after a read on the CPU route whose copy into out failed (" + std::to_string(q) + "): " + e.substr(0, 120));
    }
    std::remove(p64.c_str());
    std::remove(p256.c_str());
    std::printf("%d of %d lost-work checks passed\n", total - failures, total);
    return failures ? 1 : 0;
}
