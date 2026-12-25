#include "gpucommon.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#ifdef _WIN32
// (without windows.h's min and max macros, which the std::min and std::max calls would expand)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#endif

namespace ctcuda {
double gpuTimeout(double dflt){
    const char* e = std::getenv("CPPTIFF_GPU_TIMEOUT");
    if(!e || !*e) return dflt;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    if(end == e || *end || !(v >= 0) || v > 1e9){
        // (once a process: a call reads it each time)
        static std::atomic<bool> warned{false};
        if(!warned.exchange(true)) std::fprintf(stderr, "cpp-tiff: CPPTIFF_GPU_TIMEOUT=\"%s\" is not a number of seconds of 0 (no limit) or more: %.0f s is used\n", e, dflt);
        return dflt;
    }
    return v;
}

namespace { thread_local CUevent roomAfter = nullptr; }
RoomWaitAfter::RoomWaitAfter(const CUevent after){ roomAfter = after; }
RoomWaitAfter::~RoomWaitAfter(){ roomAfter = nullptr; }

namespace {

void* openLibrary(const std::string &name){
#ifdef _WIN32
    return (void*)LoadLibraryA(name.c_str());
#else
    return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

// Why the last openLibrary failed (the loader's text)
std::string openError(){
#ifdef _WIN32
    return "error "+std::to_string((unsigned long)GetLastError());
#else
    const char* e = dlerror();
    return e ? e : "unknown error";
#endif
}

void closeLibrary(void* lib){
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

void* symbol(void* lib, const char* name){
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

// (what has a destructor here is never destroyed: as the process ends through exit(), GPU calls in other threads may
// still run, and read these)
std::mutex loadMutex;
std::string &nvcompPathSet = *new std::string;
std::atomic<bool> tried{false};
std::atomic<bool> loading{false};    // (api() is loading the driver, under loadMutex)
Api &loaded = *new Api();
std::atomic<const Api*> result{nullptr};
std::string &failure = *new std::string;
// nvCOMP: 0 not tried yet, 1 loaded into `loaded`, 2 not found or not usable (nvFailure says why)
std::atomic<int> nvState{0};
std::string &nvFailure = *new std::string;
#if !defined(_WIN32)
// The process that loaded the driver: in a child made by fork() after that, CUDA cannot be used
std::atomic<pid_t> loadedBy{0};
#endif

// Whether this process is a child made by fork(), and whether the parent was loading the driver then (it had started
// CUDA, or was starting it): set by a handler registered as the library loads, which also unlocks loadMutex anew in
// the child (another thread of the parent may have held it; it is not held across fork(), since the driver forks from
// inside cuInit where the device files are missing, to run nvidia-modprobe, while api() holds it). A load that had
// failed in the parent stays failed, with its reason. One window is left open, as unlikely and harmless enough: a
// child of a parent that never loaded the driver reading nvcompPathSet while a parent thread was setting it
// (setNvcompLibrary), which can leave the child with a damaged path.
std::atomic<bool> forkChild{false};
bool loadCutShort = false;
#if !defined(_WIN32)
struct ForkChildFlag {
    ForkChildFlag(){
        pthread_atfork(nullptr, nullptr, [](){
            forkChild.store(true, std::memory_order_relaxed);
            // (loading, or between api()'s marking it tried and starting: a load that failed has its reason)
            if(loading.load() || (tried.load() && !result && failure.empty())) loadCutShort = true;
            new (&loadMutex) std::mutex();
        });
    }
} forkChildFlag;
#endif

const char* const forkMessage = "CUDA cannot be used in a child made by fork() after the parent used CUDA (start such processes "
                                "with the spawn or forkserver method, or fork them before the parent's first use of the GPU)";

template <typename F>
bool get(void* lib, F &f, const char* name){
    f = reinterpret_cast<F>(symbol(lib, name));
    return f != nullptr;
}

const char* const codecNames[NCodecs] = {"Zstd", "Deflate"};

bool loadDriver(Api &a, std::string &why){
#ifdef _WIN32
    void* lib = openLibrary("nvcuda.dll");
#else
    void* lib = openLibrary("libcuda.so.1");
#endif
    if(!lib){
        why = "no NVIDIA driver (libcuda) was found";
        return false;
    }
    bool ok = get(lib, a.cuInit, "cuInit") && get(lib, a.cuDriverGetVersion, "cuDriverGetVersion") &&
              get(lib, a.cuGetErrorString, "cuGetErrorString") && get(lib, a.cuPointerGetAttribute, "cuPointerGetAttribute") &&
              get(lib, a.cuCtxGetCurrent, "cuCtxGetCurrent") && get(lib, a.cuCtxSetCurrent, "cuCtxSetCurrent") &&
              get(lib, a.cuDeviceGet, "cuDeviceGet") && get(lib, a.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              get(lib, a.cuCtxPushCurrent, "cuCtxPushCurrent_v2") &&
              get(lib, a.cuCtxPopCurrent, "cuCtxPopCurrent_v2") && get(lib, a.cuCtxGetDevice, "cuCtxGetDevice") &&
              get(lib, a.cuDeviceGetAttribute, "cuDeviceGetAttribute") && get(lib, a.cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
              get(lib, a.cuModuleGetFunction, "cuModuleGetFunction") && get(lib, a.cuLaunchKernel, "cuLaunchKernel") &&
              get(lib, a.cuMemAlloc, "cuMemAlloc_v2") && get(lib, a.cuMemFree, "cuMemFree_v2") &&
              get(lib, a.cuMemGetInfo, "cuMemGetInfo_v2") && get(lib, a.cuMemHostAlloc, "cuMemHostAlloc") &&
              get(lib, a.cuMemFreeHost, "cuMemFreeHost") && get(lib, a.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
              get(lib, a.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") &&
              get(lib, a.cuMemsetD8Async, "cuMemsetD8Async") && get(lib, a.cuStreamSynchronize, "cuStreamSynchronize") &&
              get(lib, a.cuStreamQuery, "cuStreamQuery") &&
              get(lib, a.cuStreamCreate, "cuStreamCreate") &&
              get(lib, a.cuStreamWaitEvent, "cuStreamWaitEvent") && get(lib, a.cuEventCreate, "cuEventCreate") &&
              get(lib, a.cuEventRecord, "cuEventRecord") && get(lib, a.cuEventSynchronize, "cuEventSynchronize") &&
              get(lib, a.cuEventQuery, "cuEventQuery") && get(lib, a.cuEventDestroy, "cuEventDestroy_v2") &&
              get(lib, a.cuEventElapsedTime, "cuEventElapsedTime");
    if(ok && !get(lib, a.cuDevicePrimaryCtxReset, "cuDevicePrimaryCtxReset_v2")) a.cuDevicePrimaryCtxReset = nullptr;
    if(ok && !get(lib, a.cuDeviceGetCount, "cuDeviceGetCount")) a.cuDeviceGetCount = nullptr;
    if(ok && !get(lib, a.cuMemGetAddressRange, "cuMemGetAddressRange_v2")) a.cuMemGetAddressRange = nullptr;
    if(ok && !get(lib, a.cuModuleUnload, "cuModuleUnload")) a.cuModuleUnload = nullptr;
    if(ok && !get(lib, a.cuModuleGetLoadingMode, "cuModuleGetLoadingMode")) a.cuModuleGetLoadingMode = nullptr;
    // (stream capture: optional, see cudaapi.h; a driver without them has nothing to guard against)
    if(ok){
        if(!get(lib, a.cuThreadExchangeStreamCaptureMode, "cuThreadExchangeStreamCaptureMode")) a.cuThreadExchangeStreamCaptureMode = nullptr;
        if(!get(lib, a.cuStreamIsCapturing, "cuStreamIsCapturing")) a.cuStreamIsCapturing = nullptr;
        if(!(get(lib, a.cuMemCreate, "cuMemCreate") && get(lib, a.cuMemRelease, "cuMemRelease") &&
             get(lib, a.cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity"))) a.cuMemCreate = nullptr;
        if(!get(lib, a.cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2")) a.cuMemcpyDtoDAsync = nullptr;
        if(!(get(lib, a.cuCtxGetLimit, "cuCtxGetLimit") && get(lib, a.cuCtxSetLimit, "cuCtxSetLimit"))) a.cuCtxGetLimit = nullptr;
        if(!get(lib, a.cuStreamBeginCapture, "cuStreamBeginCapture_v2")) a.cuStreamBeginCapture = nullptr;
        if(!get(lib, a.cuStreamEndCapture, "cuStreamEndCapture")) a.cuStreamEndCapture = nullptr;
        if(!get(lib, a.cuGraphInstantiate, "cuGraphInstantiateWithFlags")) a.cuGraphInstantiate = nullptr;
        if(!get(lib, a.cuGraphLaunch, "cuGraphLaunch")) a.cuGraphLaunch = nullptr;
        if(!get(lib, a.cuGraphExecDestroy, "cuGraphExecDestroy")) a.cuGraphExecDestroy = nullptr;
        if(!get(lib, a.cuGraphDestroy, "cuGraphDestroy")) a.cuGraphDestroy = nullptr;
        // (all of them or none, see gpuroom.h)
        if(!get(lib, a.room.reserve, "cuMemAddressReserve") || !get(lib, a.room.unreserve, "cuMemAddressFree") || !get(lib, a.room.create, "cuMemCreate") ||
           !get(lib, a.room.release, "cuMemRelease") || !get(lib, a.room.map, "cuMemMap") || !get(lib, a.room.unmap, "cuMemUnmap") ||
           !get(lib, a.room.access, "cuMemSetAccess") || !get(lib, a.room.granularity, "cuMemGetAllocationGranularity"))
            a.room = cpptiff_gpuroom::Calls();
        a.room.set = a.cuMemsetD8Async;
        a.room.back = a.cuMemcpyDtoHAsync;
        a.room.attribute = a.cuDeviceGetAttribute;
        a.room.pointer = [](void* v, int what, cpptiff_gpuroom::Ptr p){ return (int)loaded.cuPointerGetAttribute(v, what, p); };
        // (for gpuroom.h's check of a first buffer alone: for as long as a small read waits for its work, from the end of the caller's on, see RoomWaitAfter)
        a.room.wait = [](void* s) -> int {
            auto from = std::chrono::steady_clock::now();
            bool behind = roomAfter != nullptr;
            const double most = gpuTimeout(30.0);
            for(;;){
                const CUresult r = loaded.cuStreamQuery(s);
                if(r != 600 /* CUDA_ERROR_NOT_READY */) return r;
                const auto now = std::chrono::steady_clock::now();
                if(behind && loaded.cuEventQuery(roomAfter) != 600){ behind = false; from = now; }
                const double t = std::chrono::duration<double>(now - from).count();
                if(!behind && most > 0 && t > most) return r;
                if(t > 100e-6) std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        };
    }
    if(!ok){
        why = "the NVIDIA driver (libcuda) lacks functions cpp-tiff needs: it may be too old";
        return false;
    }
    const CUresult r = a.cuInit(0);
    if(!r && a.cuDriverGetVersion(&a.driverVersion)) a.driverVersion = 0;
    if(r){
        if((r == 3 || r == 4) && forkChild.load(std::memory_order_relaxed)){
            why = forkMessage;
            return false;
        }
        const char* s = nullptr;
        a.cuGetErrorString(r, &s);
        why = std::string("the NVIDIA driver could not start (") + (s ? s : "error "+std::to_string(r)) + ")";
        // (CUDA_ERROR_NOT_INITIALIZED where this library was loaded after the fork, so that its handler did not see it:
        // most likely the same cause)
        if(r == 3) why += ": if this process is a child made by fork() after its parent used CUDA, CUDA cannot be used in it "
                          "(start such processes with the spawn or forkserver method)";
        return false;
    }
    return true;
}

// nvCOMP's properties (nvcompProperties_t: its version as major * 1000 + minor * 100 + patch, then the CUDA runtime's
// version it was built with, 8 bytes in all: nvCOMP 6.0.0.12 writes 6000 and 12090; the room after them is for a
// version that writes more)
struct NvcompProperties { uint32_t version; uint32_t cudartVersion; uint8_t more[248]; };

bool useNvcomp(Api &a, void* lib, std::string &why);

bool loadNvcomp(Api &a, std::string &why){
    std::vector<std::string> names;
    if(!nvcompPathSet.empty()) names.push_back(nvcompPathSet);
    const char* env = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
    if(env && *env) names.push_back(env);
#ifdef _WIN32
    for(const char* n : {"nvcomp64_6.dll", "nvcomp_6.dll", "nvcomp64_5.dll", "nvcomp_5.dll", "nvcomp.dll"}) names.push_back(n);
#else
    for(const char* n : {"libnvcomp.so.6", "libnvcomp.so.5", "libnvcomp.so"}) names.push_back(n);
#endif
    // (each candidate that opens tried in turn: one that is refused is closed, and the next tried; a file named by a
    // path that is there but does not open is reported with the loader's reason; a name given twice is tried once)
    std::string refused;
    std::vector<std::string> seen;
    for(const auto &n : names){
        if(std::find(seen.begin(), seen.end(), n) != seen.end()) continue;
        seen.push_back(n);
        void* lib = openLibrary(n);
        if(!lib){
            const std::string err = openError();
            const bool path = n.find('/') != std::string::npos || n.find('\\') != std::string::npos;
#if defined(_WIN32)
            FILE* f = path ? std::fopen(n.c_str(), "rb") : nullptr;
#else
            FILE* f = path ? std::fopen(n.c_str(), "rbe") : nullptr;
#endif
            if(f){
                std::fclose(f);
                refused += (refused.empty() ? "" : "; ")+std::string("the nvCOMP at ")+n+" could not be loaded ("+err+")";
            }
            continue;
        }
        Api t = a;
        t.nvcompPath = n;
        std::string w;
        if(useNvcomp(t, lib, w)){
            a = t;
            return true;
        }
        closeLibrary(lib);
        refused += (refused.empty() ? "" : "; ")+w;
    }
    // (how to get one, whether none was found or those found were refused)
    const char* const hint = "pip install \"cpp-tiff[gpu]\", or without pip set CPPTIFF_NVCOMP_LIBRARY to the libnvcomp file of "
                             "nvCOMP 5 or 6";
    why = !refused.empty() ? refused+" ("+hint+")" : std::string("nvCOMP was not found (")+hint+")";
    return false;
}

// nvCOMP's functions from lib (opened from a.nvcompPath) into a, if it is a version cpp-tiff takes
bool useNvcomp(Api &a, void* lib, std::string &why){
    // Versions 5 and 6 only, the ones whose calls cpp-tiff makes (by the version it reports: the functions' names
    // alone do not tell nvCOMP 4's and 6's compression calls apart, nor a later version's)
    int (*getProperties)(NvcompProperties*) = nullptr;
    NvcompProperties props{};
    if(!get(lib, getProperties, "nvcompGetProperties") || getProperties(&props) || !props.version){
        why = "the nvCOMP found ("+a.nvcompPath+") does not report its version: cpp-tiff needs nvCOMP 5 or 6";
        return false;
    }
    const uint32_t major = props.version/1000;
    a.nvcompVersion = std::to_string(major)+"."+std::to_string(props.version/100 % 10)+"."+std::to_string(props.version % 100);
    a.nvcompCudaVersion = props.cudartVersion;
    if(major != 5 && major != 6){
        why = "the nvCOMP found ("+a.nvcompPath+") is version "+a.nvcompVersion+", and cpp-tiff needs nvCOMP 5 or 6";
        return false;
    }
    // Decompression: each codec's temporary memory size as the version asks for it (nvCOMP 6: ...GetTempSize, which
    // takes a stream; nvCOMP 5: ...GetTempSizeAsync)
    for(int c = 0; c < NCodecs; c++){
        const std::string n = std::string("nvcompBatched")+codecNames[c]+"Decompress";
        const bool ok = get(lib, a.alignments[c], (n+"GetRequiredAlignments").c_str()) && get(lib, a.decompressAsync[c], (n+"Async").c_str()) &&
                        (major >= 6 ? get(lib, a.tempSize6[c], (n+"GetTempSize").c_str()) : get(lib, a.tempSize5[c], (n+"GetTempSizeAsync").c_str()));
        if(!ok){
            a.decompressAsync[c] = nullptr;
            a.tempSize6[c] = nullptr;
            a.tempSize5[c] = nullptr;
        }
    }
    a.nvcompMajor = (int)major;
    a.nvcompNumber = props.version;
    a.nvcompBuild = buildOf(reinterpret_cast<const void*>(getProperties));
    if(!a.decompressAsync[Zstd]){
        why = "the nvCOMP found ("+a.nvcompPath+", version "+a.nvcompVersion+") lacks the functions cpp-tiff calls";
        return false;
    }
    // (compression, for GPU writes: each codec's temporary memory size as this nvCOMP version asks for it)
    for(int c = 0; c < NCodecs; c++){
        const std::string n = std::string("nvcompBatched")+codecNames[c]+"Compress";
        bool ok = get(lib, a.compressAsync[c], (n+"Async").c_str()) && get(lib, a.compMaxOutput[c], (n+"GetMaxOutputChunkSize").c_str()) &&
                  get(lib, a.compAlignments[c], (n+"GetRequiredAlignments").c_str());
        if(a.nvcompMajor >= 6) ok = ok && get(lib, a.compTempSize6[c], (n+"GetTempSize").c_str());
        else ok = ok && get(lib, a.compTempSize5[c], (n+"GetTempSizeAsync").c_str());
        if(!ok){
            a.compressAsync[c] = nullptr;
            a.compTempSize6[c] = nullptr;
            a.compTempSize5[c] = nullptr;
        }
    }
    return true;
}

}  // namespace

#ifdef __linux__
uint64_t buildIdIn(const uintptr_t addr, const ElfW(Phdr)* const ph, const size_t n){
    for(size_t i = 0; ph && i < n; i++){
        if(ph[i].p_type != PT_NOTE) continue;
        // (notes that are not loaded are not in memory)
        bool loaded = false;
        for(size_t k = 0; k < n; k++)
            loaded = loaded || (ph[k].p_type == PT_LOAD && ph[i].p_vaddr >= ph[k].p_vaddr && ph[i].p_filesz <= ph[k].p_filesz &&
                                ph[i].p_vaddr - ph[k].p_vaddr <= ph[k].p_filesz - ph[i].p_filesz);
        if(!loaded) continue;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(addr + ph[i].p_vaddr);
        for(uint64_t left = ph[i].p_filesz; left >= sizeof(ElfW(Nhdr)); ){
            ElfW(Nhdr) h;
            std::memcpy(&h, p, sizeof h);
            const uint64_t name = ((uint64_t)h.n_namesz + 3) & ~(uint64_t)3, desc = ((uint64_t)h.n_descsz + 3) & ~(uint64_t)3;
            if(sizeof h + name + desc > left) break;
            p += sizeof h;
            if(h.n_type == NT_GNU_BUILD_ID && h.n_namesz == 4 && !std::memcmp(p, "GNU", 4) && h.n_descsz >= 8){
                uint64_t id = 0;
                for(int k = 0; k < 8; k++) id = id << 8 | p[name + k];
                return id;
            }
            p += name + desc;
            left -= sizeof h + name + desc;
        }
    }
    return 0;
}
#endif

uint64_t buildOf(const void* fn){
#ifdef __linux__
    struct Look { uintptr_t fn; uint64_t id; } look = {reinterpret_cast<uintptr_t>(fn), 0};
    dl_iterate_phdr([](dl_phdr_info* o, size_t, void* arg) -> int {
        Look &l = *static_cast<Look*>(arg);
        for(int i = 0; i < o->dlpi_phnum; i++){
            const ElfW(Phdr) &p = o->dlpi_phdr[i];
            if(p.p_type != PT_LOAD || l.fn - (o->dlpi_addr + p.p_vaddr) >= p.p_memsz) continue;
            l.id = buildIdIn(o->dlpi_addr, o->dlpi_phdr, o->dlpi_phnum);
            return 1;
        }
        return 0;
    }, &look);
    return look.id;
#else
    (void)fn;
    return 0;
#endif
}

void setNvcompLibrary(const std::string &path){
    std::lock_guard<std::mutex> g(loadMutex);
    if(!nvState.load()) nvcompPathSet = path;
}

// (in a child made by fork() after this process loaded the driver: false)
static bool sameProcess(){
#if defined(_WIN32)
    return true;
#else
    return getpid() == loadedBy;
#endif
}

const Api* api(std::string* why){
    std::lock_guard<std::mutex> g(loadMutex);
    if(!tried){
        tried = true;
        Api a{};
        loading = true;
        const bool ok = loadDriver(a, failure);
        loading = false;
        if(ok){
            loaded = a;
            result = &loaded;
#if !defined(_WIN32)
            loadedBy = getpid();
#endif
        }
    }
    if(result && !sameProcess()){
        if(why) *why = forkMessage;
        return nullptr;
    }
    if(!result && why) *why = loadCutShort ? std::string(forkMessage) : failure;
    return result;
}

bool driverOfThisProcess(){
    return sameProcess();
}

const Api* apiLoadedHere(){
#if defined(_WIN32)
    return result.load();
#else
    // (loadedBy is stored after loaded and result, and read here by an atomic load: one that finds this process's pid
    // finds the table complete; its driver functions are never changed after, nvCOMP's fields are, but not read here)
    return sameProcess() ? &loaded : nullptr;
#endif
}

const Api* apiIfLoaded(){
    std::lock_guard<std::mutex> g(loadMutex);
    return result && sameProcess() ? result.load() : nullptr;
}

CaptureRelaxed::CaptureRelaxed(const Api* api) : a(api) {
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return;
    was = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
    set = a->cuThreadExchangeStreamCaptureMode(&was) == 0;
}

CaptureRelaxed::~CaptureRelaxed(){
    if(set) a->cuThreadExchangeStreamCaptureMode(&was);
}

bool nvcomp(const Api* a, std::string* why){
    int st = nvState.load(std::memory_order_acquire);
    if(!st){
        std::lock_guard<std::mutex> g(loadMutex);
        st = nvState.load(std::memory_order_relaxed);
        if(!st && a == &loaded){
            // (with the thread's capture mode relaxed, see CaptureRelaxed: nvCOMP's start may make calls a capture in
            // another thread refuses; once a process, on the calling thread or a read's OpenMP worker)
            const CaptureRelaxed relaxed(&loaded);
            // (into a copy, then into `loaded` field by field: the driver's pointers, which other threads read, stay put)
            Api n = loaded;
            // (CPPTIFF_NVCOMP=0: nvCOMP is not loaded, even where it is installed, as cpp-zarr's CPPZARR_NVCOMP=0; read
            // once, at the first load; any other value means on)
            const char* off = std::getenv("CPPTIFF_NVCOMP");
            if(off && !std::strcmp(off, "0")){
                nvFailure = "turned off by CPPTIFF_NVCOMP=0";
                st = 2;
            }
            else if(loadNvcomp(n, nvFailure)){
                for(int c = 0; c < NCodecs; c++){
                    loaded.decompressAsync[c] = n.decompressAsync[c];
                    loaded.tempSize6[c] = n.tempSize6[c];
                    loaded.tempSize5[c] = n.tempSize5[c];
                    loaded.alignments[c] = n.alignments[c];
                    loaded.compressAsync[c] = n.compressAsync[c];
                    loaded.compTempSize6[c] = n.compTempSize6[c];
                    loaded.compTempSize5[c] = n.compTempSize5[c];
                    loaded.compMaxOutput[c] = n.compMaxOutput[c];
                    loaded.compAlignments[c] = n.compAlignments[c];
                }
                loaded.nvcompMajor = n.nvcompMajor;
                loaded.nvcompCudaVersion = n.nvcompCudaVersion;
                loaded.nvcompNumber = n.nvcompNumber;
                loaded.nvcompBuild = n.nvcompBuild;
                loaded.nvcompPath = n.nvcompPath;
                loaded.nvcompVersion = n.nvcompVersion;
                st = 1;
            }
            else st = 2;
            nvState.store(st, std::memory_order_release);
        }
        else if(!st){
            if(why) *why = "the CUDA driver is not loaded";
            return false;
        }
    }
    if(st != 1 && why){
        std::lock_guard<std::mutex> g(loadMutex);
        *why = nvFailure;
    }
    return st == 1;
}

bool nvcompLoaded(){
    return nvState.load(std::memory_order_acquire) == 1;
}

bool inForkChild(){
    return forkChild.load(std::memory_order_relaxed);
}

std::string cudaUnusable(const Api* a, CUresult r){
    // (the parent's CUDA: in a child made by fork() after the parent loaded the driver here, which api() refuses before
    // anything reaches this; a child that loaded the driver itself had a parent that did not start CUDA through cpp-tiff,
    // and its errors are the driver's)
    if((r == 3 || r == 4) && !sameProcess()) return forkMessage;
    return "CUDA cannot be used here ("+errorText(a, r)+")";
}

bool endsContext(const CUresult r){
    // (contained; illegal address, launch timeout, assert; hardware stack error, illegal instruction, misaligned address, invalid
    // address space, invalid pc, launch failed; tensor memory leak; MPS client terminated; external device)
    const int e = (int)r;
    return e == 226 || e == 700 || e == 702 || e == 710 || (e >= 714 && e <= 719) || e == 721 || e == 810 || e == 911;
}

const char* const contextEndedText = " (after this error nothing in this process can use the GPU any more: start a new process)";

std::string errorText(const Api* a, CUresult r){
    const char* s = nullptr;
    if(a && a->cuGetErrorString) a->cuGetErrorString(r, &s);
    return (s ? std::string(s) : "CUDA error "+std::to_string(r))+(endsContext(r) ? contextEndedText : "");
}

std::mutex &loadLock(){ return loadMutex; }

}  // namespace ctcuda
