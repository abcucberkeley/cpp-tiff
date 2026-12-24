// Ordinary calls throw no C++ exception, not even one that the library catches itself (Linux). Before glibc 2.35 throwing
// takes the lock of the list of loaded libraries, which fork() leaves as it is: a child forked while another thread of its
// parent held it waits for ever at its own next throw.
// The unwinder's _Unwind_RaiseException, through which every throw goes, is counted here in place of the shared libgcc's (and
// that of an exception thrown again).
// Usage: noThrowTest <folder>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <pthread.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unwind.h>
#include <vector>
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"

typedef _Unwind_Reason_Code (*Raise)(_Unwind_Exception*);
static std::atomic<int> thrown{0};
extern "C" __attribute__((visibility("default"))) _Unwind_Reason_Code _Unwind_RaiseException(_Unwind_Exception* e){
    static const Raise raise = (Raise)dlsym(RTLD_NEXT, "_Unwind_RaiseException");
    thrown++;
    return raise(e);
}
extern "C" __attribute__((visibility("default"))) _Unwind_Reason_Code _Unwind_Resume_or_Rethrow(_Unwind_Exception* e){
    static const Raise raise = (Raise)dlsym(RTLD_NEXT, "_Unwind_Resume_or_Rethrow");
    thrown++;
    return raise(e);
}

// No thread to be had, when asked for: what the library throws (and catches) then shows that its throws are counted
static std::atomic<bool> noThreads{false};
typedef int (*Create)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
extern "C" __attribute__((visibility("default"))) int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*f)(void*), void* x){
    static const Create create = (Create)dlsym(RTLD_NEXT, "pthread_create");
    return noThreads ? EAGAIN : create(t, a, f, x);
}

static int failed = 0, checks = 0;
static void calls(const std::string &name, const std::function<bool()> &f){
    const int before = thrown;
    const bool ok = f();
    const int n = thrown - before;
    checks++;
    if(ok && !n) return;
    failed++;
    std::printf("FAIL  %s: %d exceptions%s\n", name.c_str(), n, ok ? "" : ", and the call failed");
}

static const uint64_t X = 70, Y = 50, Z = 6;
// Every kind of write, append and read with one and four threads; file names begin with dir
static void all(const std::string &dir, const std::string &where){
    std::vector<uint8_t> a(X*Y*(Z + 2)*8*3), b(a.size());
    for(size_t i = 0; i < a.size(); i++) a[i] = (uint8_t)((i*2654435761u >> 24) & 15);
    const std::string file = dir+"/nothrow.tif", folder = dir+"/nothrow_new/folder";
    for(const int threads : {1, 4}) for(const char* compression : {"lzw", "zstd", "none"}) for(const uint64_t bits : {8, 16, 32, 64})
    for(const uint64_t samples : {1, 3}) for(const uint64_t tile : {0, 32}) for(const char* mode : {"w", "wc", "wf"}) for(const bool transpose : {false, true}){
        setCallThreads(threads);
        const std::string kind = where+compression+", "+std::to_string(bits)+" bits, "+std::to_string(samples)+" samples, tiles of "+std::to_string(tile)+
                                 ", mode "+mode+(transpose ? ", MATLAB's order" : "")+", "+std::to_string(threads)+" threads: ";
        const uint16_t format = bits == 64 ? 3 : 1;
        const size_t slice = X*Y*samples*bits/8;
        const auto write = [&](const void* data, const uint64_t z, const char* how){
            return !writeTiffParallelWrapper(X, Y, z, file.c_str(), data, bits, 0, how[0] == 'a' ? 0 : 7, how, transpose, compression, format, tile, samples);
        };
        const auto same = [&](void* p, const size_t from, const size_t slices){
            const bool ok = p && !std::memcmp(p, a.data() + from*slice, slices*slice);
            free(p);
            return ok;
        };
        const auto read = [&](const std::vector<uint64_t> &range){
            return transpose ? readTiffParallelWrapper(file.c_str(), range) : readTiffParallelWrapperNoXYFlip(file.c_str(), range);
        };
        calls(kind+"write", [&]{ return write(a.data(), Z, mode); });
        calls(kind+"information", [&]{ TiffInfo info; return !getTiffInfo(file.c_str(), info) && info.z == Z && info.x == X; });
        calls(kind+"read", [&]{ return same(read({}), 0, Z); });
        calls(kind+"read of a range", [&]{ return same(read({2, 5}), 2, 3); });
        calls(kind+"read of a slice", [&]{ return same(read({3, 4}), 3, 1); });
        calls(kind+"append", [&]{ return write(a.data() + Z*slice, 2, "a"); });
        calls(kind+"read after it", [&]{ return same(read({}), 0, Z + 2); });
        std::remove(file.c_str());
    }
    setCallThreads(4);
    calls(where+"write to a new folder", [&]{ return !writeTiffParallelHelper((folder+"/a.tif").c_str(), a.data(), 16, "w", X, Y, Z, 0, false, "lzw", 1); });
    std::remove((folder+"/a.tif").c_str());
    rmdir(folder.c_str());
    rmdir((dir+"/nothrow_new").c_str());
    // Strips large enough for the encoder's table, and for a network folder's look-up
    std::vector<uint16_t> big(1024*1024*20);
    for(size_t i = 0; i < big.size(); i++) big[i] = (uint16_t)((i*2654435761u >> 24) & 63);
    for(const char* compression : {"lzw", "zstd", "none"}){
        calls(where+compression+", large strips: write", [&]{ return !writeTiffParallelWrapper(1024, 1024, 20, file.c_str(), big.data(), 16, 0, 128, "w", false, compression, 1); });
        calls(where+compression+", large strips: read", [&]{
            void* p = readTiffParallelWrapperNoXYFlip(file.c_str());
            const bool ok = p && !std::memcmp(p, big.data(), big.size()*2);
            free(p);
            return ok;
        });
    }
    std::remove(file.c_str());
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string dir = argv[1];
    all(dir, "");
    // The same in a child made by fork(), whose calls of several threads go to a thread of the library's
    std::fflush(stdout);
    const pid_t pid = fork();
    if(!pid){
        alarm(200);
        const int before = failed;
        // The control: this child's first call of several threads needs a thread of the library's own, and fails without
        setCallThreads(4);
        const uint8_t some[64] = {};
        const int at = thrown;
        noThreads = true;
        const bool ok = !writeTiffParallelWrapper(8, 8, 1, (dir+"/nothrow_control.tif").c_str(), some, 8, 0, 0, "w", false, "lzw", 1);
        noThreads = false;
        if(ok || thrown == at){
            failed++;
            std::printf("FAIL  the control: a call without a thread to be had %s, %d exceptions\n", ok ? "succeeded" : "failed", thrown - at);
        }
        std::remove((dir+"/nothrow_control.tif").c_str());
        all(dir, "in a forked child, ");
        std::printf("%d kinds of calls in a forked child, %d wrong\n", checks/2, failed - before);
        std::fflush(stdout);
        _exit(failed > before ? 1 : 0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if(!WIFEXITED(status) || WEXITSTATUS(status)){
        failed++;
        std::printf("FAIL  the forked child's calls (%s %d)\n", WIFEXITED(status) ? "exit code" : "signal", WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
    }
    std::printf("%d kinds of calls, %d wrong\n", checks, failed);
    return failed ? 1 : 0;
}
