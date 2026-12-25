// GPU reads and writes in a child made by fork() after the parent read with 4 CPU threads (Linux).
// Case "clean": the parent never touched CUDA before forking; the child must read and write on the GPU (LZW
// decoded on the GPU, LZW encoded on the host by a team of >= 2 threads, zstd on the GPU), with threads 1, 4 and 0,
// and beside a CUDA graph capture of another thread of the child (the calls handed to its thread for parallel regions).
// The clean case's child also reads short of GPU memory (its own allocations filling the GPU).
// Case "cudaparent": the parent used CUDA (context, allocation, a GPU read) before forking; CUDA cannot be used in
// such a child, so every call must end with an error that says so (no hang).
// Case "nothreads": the child can start no thread (RLIMIT_NPROC 0): the calls of more than one thread, which run on a
// thread the child starts (src/forksafety.h), must fail with an error (GPU reads and writes say why), not throw, and
// a CPU read of one thread must still work.
// Case "failedparent": the parent's load of the driver failed (CUDA hidden with CUDA_VISIBLE_DEVICES, or no driver):
// the child must give the parent's reason, not that the parent used CUDA. Runs with or without a GPU.
// Each child is killed by alarm(120) if it hangs; the parent reports how it ended. Without a GPU, clean and
// cudaparent are skipped.
// usage: gpuFork <scratch dir> clean|cudaparent|nothreads|failedparent
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <omp.h>
#include <dirent.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include "gpu/cudaapi.h"
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
#include "tiffio.h"
using namespace ctcuda;

static std::vector<uint8_t> fileBytes(const std::string &p){
    std::vector<uint8_t> v; FILE* f = fopen(p.c_str(), "rb"); if(!f) return v;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); v.resize(n > 0 ? n : 0);
    if(n > 0 && fread(v.data(), 1, n, f) != (size_t)n) v.clear();
    fclose(f);
    return v;
}

// (this process's threads)
static int ntasks(){
    DIR* d = opendir("/proc/self/task");
    if(!d) return -1;
    int n = 0;
    while(const dirent* e = readdir(d)) if(e->d_name[0] != '.') n++;
    closedir(d);
    return n;
}

int main(int argc, char** argv){
    if(argc < 3){ fprintf(stderr, "usage: gpuFork <dir> clean|cudaparent\n"); return 2; }
    const std::string dir = argv[1], mode = argv[2];
    std::string whyNot;
    if(mode == "failedparent"){
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        std::string pw, cw;
        if(gpuReadTiffAvailable(pw)){ printf("GPU fork test failedparent skipped: the driver started with CUDA hidden\n"); return 77; }
        fflush(stdout);
        int fd[2];
        if(pipe(fd)) return 1;
        const pid_t c = fork();
        if(c == 0){
            close(fd[0]);
            alarm(120);
            const bool ok = gpuReadTiffAvailable(cw);
            const std::string line = std::string(ok ? "1" : "0") + cw;
            if(write(fd[1], line.data(), line.size()) < 0) _exit(3);
            _exit(0);
        }
        close(fd[1]);
        std::string got; char buf[4096]; ssize_t n;
        while((n = read(fd[0], buf, sizeof buf)) > 0) got.append(buf, n);
        int st = 0; waitpid(c, &st, 0);
        const bool good = WIFEXITED(st) && !WEXITSTATUS(st) && !got.empty() && got[0] == '0' && got.substr(1) == pw &&
                          got.find("child made by fork()") == std::string::npos;
        printf("parent: %s\nchild:  %s\nRESULT failedparent: %s\n", pw.c_str(), got.size() > 1 ? got.substr(1).c_str() : got.c_str(),
               good ? "the child gives the parent's reason" : "WRONG");
        return good ? 0 : 1;
    }
    // (RLIMIT_NPROC does not hold for root)
    if(mode == "nothreads" && geteuid() == 0){ printf("GPU fork test nothreads skipped: running as root\n"); return 77; }
    // (whether there is a GPU, asked in a child of its own: asked here, the driver would be started in this process,
    // and the clean case's child could not use it)
    if(mode != "nothreads" && mode != "failedparent"){
        const pid_t probe = fork();
        if(probe == 0) _exit(gpuReadTiffAvailable(whyNot) ? 0 : 1);
        int pst = 0;
        if(probe < 0 || waitpid(probe, &pst, 0) != probe || !WIFEXITED(pst) || WEXITSTATUS(pst) > 1){
            printf("FAIL GPU fork test %s: the child asked for a GPU ended with wait status %d\n", mode.c_str(), pst);
            return 1;
        }
        if(WEXITSTATUS(pst)){
            printf("GPU fork test %s skipped: no GPU or NVIDIA driver here\n", mode.c_str());
            return 77;
        }
    }
    const uint64_t x = 700, y = 600, z = 24;
    std::vector<uint16_t> a(x*y*z);
    uint32_t s = 12345;
    for(size_t i = 0; i < a.size(); i++){ s = s*1103515245u + 12345u; a[i] = (uint16_t)((s >> 16) % 4000 + (i % 700)); }
    const std::string lzw = dir + "/fk_lzw.tif", zst = dir + "/fk_zstd.tif";
    omp_set_num_threads(4);
    if(writeTiffParallelHelper(lzw.c_str(), a.data(), 16, "w", x, y, z, 0, false, "lzw", 1, 0, 1) ||
       writeTiffParallelHelper(zst.c_str(), a.data(), 16, "w", x, y, z, 0, false, "zstd", 1, 0, 1)){ printf("FAIL parent write\n"); return 1; }
    TiffInfo info;
    if(getTiffInfo(lzw.c_str(), info)){ printf("FAIL info\n"); return 1; }
    std::vector<uint16_t> back(a.size());
    if(!readTiffParallelInfo(lzw.c_str(), info, back.data(), 0, {}) || back != a){ printf("FAIL parent 4-thread CPU read\n"); return 1; }
    printf("parent: 4-thread CPU write and read done, %d threads in the process\n", ntasks());
    const Api* A = nullptr;
    CUdeviceptr parentPtr = 0;
    std::string why;
    if(mode == "cudaparent"){
        A = api(&why);
        if(!A){ printf("FAIL parent: no CUDA: %s\n", why.c_str()); return 1; }
        CUdevice dev; CUcontext ctx;
        if(A->cuDeviceGet(&dev, 0) || A->cuDevicePrimaryCtxRetain(&ctx, dev) || A->cuCtxSetCurrent(ctx) || A->cuMemAlloc(&parentPtr, a.size()*2)){ printf("FAIL parent CUDA setup\n"); return 1; }
        std::string err;
        if(gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)parentPtr}}, false, nullptr, 4, err)){ printf("FAIL parent GPU read: %s\n", err.c_str()); return 1; }
        printf("parent: GPU read done before the fork\n");
    }
    fflush(stdout);
    int pfd[2]; if(pipe(pfd)) return 1;
    const pid_t pid = fork();
    if(pid == 0){
        close(pfd[0]);
        alarm(120);
        std::string out;
        auto say = [&](const std::string &l){ out += l + "\n"; };
        int bad = 0;
        say("child: start, " + std::to_string(ntasks()) + " threads");
        if(mode == "nothreads"){
            struct rlimit none{0, 0};
            if(setrlimit(RLIMIT_NPROC, &none)) say("child: FAIL could not set RLIMIT_NPROC");
            const std::string want = "could not start a thread";
            std::vector<uint16_t> h(a.size());
            std::string err;
            // (a GPU read and write of 4 threads: refused before they need the GPU)
            uint8_t r = gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)1}}, false, nullptr, 4, err);
            const bool readOk = r && err.find(want) != std::string::npos;
            say("child: gpuReadTiff threads 4: " + std::string(r ? "error: " + err : "returned 0") + (readOk ? "" : "  <- WRONG"));
            err.clear();
            r = gpuWriteTiff((dir + "/fk_nt.tif").c_str(), (void*)(uintptr_t)1, x, y, z, 16, 1, 1, "lzw", "w", false, 0, nullptr, 4, err);
            const bool writeOk = r && err.find(want) != std::string::npos;
            say("child: gpuWriteTiff lzw threads 4: " + std::string(r ? "error: " + err : "returned 0") + (writeOk ? "" : "  <- WRONG"));
            omp_set_num_threads(4);
            const bool cpuRead4 = readTiffParallelInfo(lzw.c_str(), info, h.data(), 0, {}) != nullptr;
            say(std::string("child: 4-thread CPU read: ") + (cpuRead4 ? "returned the data  <- WRONG" : "failed"));
            const bool cpuWrite4 = writeTiffParallelHelper((dir + "/fk_nt_cpu.tif").c_str(), a.data(), 16, "w", x, y, z, 0, false, "lzw", 1, 0, 1) != 0;
            say(std::string("child: 4-thread CPU write: ") + (cpuWrite4 ? "failed" : "returned 0  <- WRONG"));
            omp_set_num_threads(1);
            std::fill(h.begin(), h.end(), 0);
            const bool cpuRead1 = readTiffParallelInfo(lzw.c_str(), info, h.data(), 0, {}) != nullptr && h == a;
            say(std::string("child: 1-thread CPU read: ") + (cpuRead1 ? "OK, equal to the data" : "FAILED"));
            bad = !readOk + !writeOk + cpuRead4 + !cpuWrite4 + !cpuRead1;
            say("child: " + std::string(bad ? "FAILURES " + std::to_string(bad) : "every call ended as it should"));
            if(write(pfd[1], out.data(), out.size()) < 0) _exit(3);
            _exit(bad ? 1 : 0);
        }
        const Api* C = api(&why);
        CUdeviceptr d = 0, d2 = 0;
        bool cudaOk = false;
        CUcontext ctx = nullptr;
        if(!C) say("child: api() failed: " + why);
        else{
            CUdevice dev;
            CUresult r = C->cuDeviceGet(&dev, 0);
            if(!r) r = C->cuDevicePrimaryCtxRetain(&ctx, dev);
            if(!r) r = C->cuCtxSetCurrent(ctx);
            if(!r) r = C->cuMemAlloc(&d, a.size()*2);
            if(!r) r = C->cuMemAlloc(&d2, a.size()*2);
            if(r) say("child: CUDA setup failed: " + errorText(C, r));
            else cudaOk = true;
        }
        if(!cudaOk && parentPtr) d = parentPtr;   // (the parent's pointer: the calls must fail, not hang)
        for(int t : {4, 1, 0}){
            for(const std::string &f : {lzw, zst}){
                std::string err;
                const uint8_t r = gpuReadTiff({GpuTiffRead{f, {}, (void*)(uintptr_t)d}}, false, nullptr, t, err);
                bool good = !r;
                if(good && cudaOk){
                    std::vector<uint16_t> h(a.size());
                    good = !C->cuMemcpyDtoHAsync(h.data(), d, h.size()*2, nullptr) && !C->cuStreamSynchronize(nullptr) && h == a;
                }
                if(cudaOk && !good) bad++;
                if(!cudaOk && (!r || err.find("child made by fork()") == std::string::npos)) bad++;
                say("child: gpuReadTiff " + f.substr(f.rfind('/')+1) + " threads " + std::to_string(t) + ": " +
                    (r ? "error: " + err : good ? "OK, equal to the data" : "returned 0 but DIFFERENT data") +
                    ", " + std::to_string(ntasks()) + " threads");
            }
            if(cudaOk){ C->cuMemcpyHtoDAsync(d2, a.data(), a.size()*2, nullptr); C->cuStreamSynchronize(nullptr); }
            for(const char* comp : {"lzw", "zstd", "none"}){
                const std::string pg = dir + "/fk_gw_" + comp + "_" + std::to_string(t) + ".tif";
                const std::string pc = dir + "/fk_cw_" + comp + ".tif";
                std::string err;
                const uint8_t r = gpuWriteTiff(pg.c_str(), (void*)(uintptr_t)(cudaOk ? d2 : d), x, y, z, 16, 1, 1, comp, "w", false, 0, nullptr, t, err);
                bool good = !r;
                if(good){
                    TiffInfo gi; std::vector<uint16_t> h(a.size());
                    good = !getTiffInfo(pg.c_str(), gi) && readTiffParallelInfo(pg.c_str(), gi, h.data(), 0, {}) && h == a;
                    if(good && std::string(comp) != "zstd"){
                        writeTiffParallelHelper(pc.c_str(), a.data(), 16, "w", x, y, z, 0, false, comp, 1, 0, 1);
                        good = fileBytes(pg) == fileBytes(pc);
                    }
                }
                if(cudaOk && !good) bad++;
                if(!cudaOk && (!r || err.find("child made by fork()") == std::string::npos)) bad++;
                say(std::string("child: gpuWriteTiff ") + comp + " threads " + std::to_string(t) + ": " +
                    (r ? "error: " + err : good ? (std::string(comp) == "zstd" ? "OK, reads back as the data" : "OK, the CPU writer's file byte for byte")
                                         : "returned 0 but WRONG file") + ", " + std::to_string(ntasks()) + " threads");
            }
        }
        // Warm reads in the child, handed to its thread (4 threads) and made where they are (1): their buffers kept, they
        // ask the driver for no free memory (CPPTIFF_GPU_PROFILE's count of free-memory queries, the same in the last two
        // lines of each group of three)
        if(cudaOk){
            const std::string log = dir + "/fk_profile.txt";
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            fflush(stderr);
            const int saved = dup(2);
            FILE* lf = fopen(log.c_str(), "w");
            if(lf) dup2(fileno(lf), 2);
            for(int t : {4, 1})
                for(int k = 0; k < 3; k++){
                    std::string err;
                    if(gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)d}}, false, nullptr, t, err)) say("child: warm read failed: " + err);
                }
            fflush(stderr);
            if(lf){ dup2(saved, 2); fclose(lf); }
            close(saved);
            unsetenv("CPPTIFF_GPU_PROFILE");
            std::vector<unsigned long long> q;
            FILE* r = fopen(log.c_str(), "r");
            char ln[4096];
            while(r && fgets(ln, sizeof ln, r)){
                // ("...; <n> free-memory queries so far")
                const std::string l(ln);
                const size_t at = l.find(" free-memory queries so far"), semi = at == std::string::npos ? at : l.rfind(';', at);
                if(semi != std::string::npos) q.push_back(std::strtoull(l.c_str() + semi + 1, nullptr, 10));
            }
            if(r) fclose(r);
            const bool warm = q.size() == 6 && q[1] == q[2] && q[4] == q[5];
            if(!warm) bad++;
            std::string seen;
            for(unsigned long long v : q) seen += " " + std::to_string(v);
            say(std::string("child: warm reads (3 of 4 threads, 3 of 1) asked the driver for no free memory after the first of each: ") +
                (warm ? "OK" : "WRONG") + " (queries so far:" + seen + ")");
        }
        // Beside a CUDA graph capture: a thread of the child captures a non-blocking stream in global mode (CUDA's default,
        // PyTorch's) while the forking thread reads (LZW, 4 threads) on the legacy default stream and on the per-thread
        // default stream (waited for on this thread first) and writes (LZW, 4 threads) on the legacy default stream, all
        // handed to the child's thread for parallel regions: they must work and leave the capture valid
        if(cudaOk && C->cuThreadExchangeStreamCaptureMode && C->cuStreamBeginCapture && C->cuStreamEndCapture && C->cuGraphDestroy){
            std::atomic<int> phase{0};   // (1: the capture is open; 2: the calls are done; -1: it could not begin)
            std::string capWhy;
            CUdeviceptr gbuf = 0, d3 = 0;
            // (the reads' outputs cleared first: d, and d3 for the read on the per-thread default stream)
            if(C->cuMemAlloc(&gbuf, 8192) || C->cuMemAlloc(&d3, a.size()*2) || C->cuMemsetD8Async(d, 0, a.size()*2, nullptr) ||
               C->cuMemsetD8Async(d3, 0, a.size()*2, nullptr) || C->cuStreamSynchronize(nullptr)){ say("child: FAIL the capture's setup"); bad++; }
            std::thread capturer([&](){
                CUstream cs = nullptr;
                CUresult r = C->cuCtxSetCurrent(ctx);
                if(!r) r = C->cuStreamCreate(&cs, 1 /* CU_STREAM_NON_BLOCKING */);
                if(!r) r = C->cuStreamBeginCapture(cs, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */);
                if(r){ capWhy = "the capture could not begin: " + errorText(C, r); phase = -1; return; }
                const CUresult m1 = C->cuMemsetD8Async(gbuf, 0x11, 4096, cs);
                phase = 1;
                while(phase.load() != 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                const CUresult m2 = C->cuMemsetD8Async(gbuf + 4096, 0x22, 4096, cs);
                void* graph = nullptr;
                const CUresult re = C->cuStreamEndCapture(cs, &graph);
                if(m1 || m2 || re) capWhy = "the capture did not stay valid (memsets: " + errorText(C, m1) + ", " + errorText(C, m2) +
                                            "; cuStreamEndCapture: " + errorText(C, re) + ")";
                if(graph) C->cuGraphDestroy(graph);
            });
            while(phase.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if(phase.load() == 1){
                for(int k = 0; k < 3; k++){
                    std::string err;
                    const char* what = k == 0 ? "gpuReadTiff lzw threads 4 on the legacy default stream" : k == 1 ? "gpuReadTiff lzw threads 4 on the per-thread default stream"
                                                                                                                  : "gpuWriteTiff lzw threads 4 on the legacy default stream";
                    uint8_t r = 1;
                    bool good = false;
                    if(k < 2){
                        // (the data copied back once the capture has ended, below: here the wait would be refused beside it)
                        r = gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)(k == 0 ? d : d3)}}, false, k == 0 ? nullptr : (void*)2, 4, err);
                        good = !r;
                    }
                    else{
                        const std::string pg = dir + "/fk_cap_lzw.tif";
                        r = gpuWriteTiff(pg.c_str(), (void*)(uintptr_t)d2, x, y, z, 16, 1, 1, "lzw", "w", false, 0, nullptr, 4, err);
                        TiffInfo gi; std::vector<uint16_t> h(a.size());
                        good = !r && !getTiffInfo(pg.c_str(), gi) && readTiffParallelInfo(pg.c_str(), gi, h.data(), 0, {}) && h == a;
                    }
                    if(!good) bad++;
                    say(std::string("child: beside a global capture in another thread, ") + what + ": " + (r ? "error: " + err : good ? "OK" : "returned 0 but WRONG file") +
                        (good ? "" : "  <- WRONG"));
                }
                phase = 2;
            }
            capturer.join();
            if(phase.load() == -1) bad++;
            bool same = true;
            for(CUdeviceptr p : {d, d3}){
                std::vector<uint16_t> h(a.size());
                same = same && p && !C->cuMemcpyDtoHAsync(h.data(), p, h.size()*2, nullptr) && !C->cuStreamSynchronize(nullptr) && h == a;
            }
            if(!capWhy.empty() || !same) bad++;
            say("child: the capture beside them: " + (capWhy.empty() ? std::string("valid") : capWhy) + "; the data read: " + (same ? "equal to the data" : "DIFFERENT"));
            if(gbuf) C->cuMemFree(gbuf);
            if(d3) C->cuMemFree(d3);
        }
        // Short of GPU memory in the child (its own allocations fill the GPU): the LZW file read with 4 threads (handed to
        // the child's thread) with half of what that read keeps free gives the data (its smallest part, of 8 MiB, needs
        // more than 0.3 of it: 17 of 56 MiB was too little on a 12 GB GPU); with next to nothing free, the sized error (or
        // the data)
        if(cudaOk){
            auto freeNow = [&](){ size_t f = 0, t = 0; C->cuMemGetInfo(&f, &t); return (uint64_t)f; };
            auto fillTo = [&](uint64_t target){
                std::vector<CUdeviceptr> blocks;
                for(uint64_t step = (uint64_t)1 << 30; step >= ((uint64_t)1 << 20); ){
                    CUdeviceptr p = 0;
                    if(freeNow() < target + step || C->cuMemAlloc(&p, step)){ step /= 2; continue; }
                    blocks.push_back(p);
                }
                return blocks;
            };
            auto readLzw = [&](std::string &err){
                C->cuMemsetD8Async(d, 0xab, a.size()*2, nullptr);
                C->cuStreamSynchronize(nullptr);
                const uint8_t r = gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)d}}, false, nullptr, 4, err);
                std::vector<uint16_t> h(a.size());
                return !r && !C->cuMemcpyDtoHAsync(h.data(), d, h.size()*2, nullptr) && !C->cuStreamSynchronize(nullptr) && h == a;
            };
            gpuReleaseTiffBuffers();
            std::string err;
            const uint64_t f0 = freeNow();
            const bool atEase = readLzw(err);
            const uint64_t keeps = f0 - freeNow();
            gpuReleaseTiffBuffers();
            for(const bool little : {false, true}){
                std::vector<CUdeviceptr> blocks = fillTo(little ? 0 : keeps/2);
                if(little && !blocks.empty()){ C->cuMemFree(blocks.back()); blocks.pop_back(); }
                const uint64_t fb = freeNow();
                err.clear();
                const bool ok = readLzw(err);
                for(CUdeviceptr p : blocks) C->cuMemFree(p);
                const bool good = little ? ok || (err.find("Not enough GPU memory for this read (") != std::string::npos && err.find("cuMemAlloc") == std::string::npos)
                                         : atEase && ok;
                if(!good) bad++;
                say(std::string("child: an LZW read of 4 threads (keeps ") + std::to_string(keeps >> 20) + " MiB at ease) with " + std::to_string(fb >> 20) +
                    " MiB free: " + (ok ? "OK, equal to the data" : "error: " + err.substr(0, 200)) + (good ? "" : "  <- WRONG"));
                gpuReleaseTiffBuffers();
            }
        }
        if(!cudaOk){
            // (a read and a write of 4 threads given the per-thread default stream, handed to another thread here: CUDA
            // cannot be used, a failure of the GPU path, CPPTIFF_GPU_ERROR_PREFIX in front)
            for(int k = 0; k < 2; k++){
                std::string err;
                const uint8_t r = k == 0 ? gpuReadTiff({GpuTiffRead{lzw, {}, (void*)(uintptr_t)d}}, false, (void*)2, 4, err)
                                         : gpuWriteTiff((dir + "/fk_pts.tif").c_str(), (void*)(uintptr_t)d, x, y, z, 16, 1, 1, "lzw", "w", false, 0,
                                                        (void*)2, 4, err);
                const bool ok = r && err.rfind(CPPTIFF_GPU_ERROR_PREFIX, 0) == 0 && err.find("child made by fork()") != std::string::npos;
                if(!ok) bad++;
                say(std::string("child: ") + (k == 0 ? "gpuReadTiff" : "gpuWriteTiff lzw") + " threads 4 on the per-thread default stream: " +
                    (r ? "error: " + err : "returned 0") + (ok ? "" : "  <- WRONG"));
            }
            std::string w;
            const bool avail = gpuReadTiffAvailable(w);
            if(avail || w.find("child made by fork()") == std::string::npos) bad++;
            say("child: gpuReadTiffAvailable: " + std::string(avail ? "true" : "false: " + w));
        }
        say(std::string("child: ") + (bad ? "FAILURES " + std::to_string(bad) : cudaOk ? "all GPU calls OK" : "CUDA unusable in this child; every call ended, saying why"));
        if(write(pfd[1], out.data(), out.size()) < 0) _exit(3);
        _exit(bad ? 1 : 0);
    }
    close(pfd[1]);
    std::string got; char buf[4096]; ssize_t n;
    while((n = read(pfd[0], buf, sizeof buf)) > 0) got.append(buf, n);
    int st = 0; waitpid(pid, &st, 0);
    printf("%s", got.c_str());
    if(WIFSIGNALED(st)){ printf("RESULT %s: child killed by signal %d%s\n", mode.c_str(), WTERMSIG(st), WTERMSIG(st) == SIGALRM ? " (HUNG: alarm)" : ""); return 1; }
    printf("RESULT %s: child exited %d\n", mode.c_str(), WEXITSTATUS(st));
    // The parent reads on after the fork
    std::fill(back.begin(), back.end(), 0);
    const bool after = readTiffParallelInfo(lzw.c_str(), info, back.data(), 0, {}) && back == a;
    printf("parent after the fork: 4-thread CPU read %s\n", after ? "OK" : "FAILED");
    return WEXITSTATUS(st) || !after;
}
