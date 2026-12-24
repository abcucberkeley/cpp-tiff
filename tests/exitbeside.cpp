// A program may end, through exit() or by returning from main, while other threads of it are in the middle of reads
// and writes (Python's daemon threads, for one): exit() destroys the static objects of every library meanwhile, and
// nothing that a call may still touch can be among them. This program runs itself <runs> times for each case, each time
// ending at another moment: every one has to end with the exit code it was given, within 60 s. On Linux some also make calls
// once the library's own ends have run. (Only on Linux do these fail without the changes they are here for: macOS keeps freed
// memory readable.) Then children made by fork() fork again, and their children read, write and end.
// Usage: exitBesideTest <folder> [<runs>]          (Linux and macOS)
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <malloc.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"

#if defined(__linux__)
// The end takes 30 ms more once the library's static objects are gone, for the calls that go on to meet that, or makes calls
// itself (atLast): a handler that belongs to no library (atexit's belong to the program) and was registered before any was
// loaded runs last
extern "C" int __cxa_atexit(void (*)(void*), void*, void*);
static void (*atLast)() = nullptr;
static void linger(void*){
    if(atLast) atLast();
    usleep(30000);
}
static void lingerAtExit(){ __cxa_atexit(linger, nullptr, nullptr); }
__attribute__((section(".preinit_array"), used)) static void (*const early)() = lingerAtExit;
#endif

static const uint64_t X = 512, Y = 512, Z = 16;
// (never destroyed: the threads go on)
static std::vector<uint16_t> &data = *new std::vector<uint16_t>;

// (strips of 128 KB, which the LZW encoder encodes with the tables it keeps)
static bool writes(const std::string &name, const char* compression, const uint64_t z = Z){
    return !writeTiffParallelWrapper(X, Y, z, name.c_str(), data.data(), 16, 0, 128, "w", false, compression, 1);
}

static bool reads(const std::string &name){
    void* p = readTiffParallelWrapperNoXYFlip(name.c_str());
    const bool ok = p && !std::memcmp(p, data.data(), data.size()*2);
    free(p);
    return ok;
}

// Calls without end in this thread; ready counts it once it has made a few
static void again(const std::string &what, const std::string &file, const std::string &own, std::atomic<int>* ready){
    setCallThreads(2);
    for(int k = 0;; k++){
        if(!(what == "read" ? reads(file) : writes(own, what == "fork" ? "lzw" : what.c_str(), what == "lzw" ? 2 : Z))) _exit(3);
        // (short writes with pauses: some start once the static objects are gone, and take a table that lay idle. Calls
        // that never pause get back the tables they hold themselves)
        if(what == "lzw") usleep(k*1237 % 5000);
        if(k == 3 && ready) (*ready)++;
    }
}

static int ended(const pid_t pid){
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// A write and a read of a file of its own by the calling thread
static bool both(const std::string &name, const uint64_t z = Z){
    const bool ok = writes(name, "lzw", z);
    void* p = ok ? readTiffParallelWrapperNoXYFlip(name.c_str()) : nullptr;
    const bool same = p && !std::memcmp(p, data.data(), X*Y*z*2);
    free(p);
    std::remove(name.c_str());
    return same;
}

#if defined(__linux__)
static std::string &lastFile = *new std::string;
static void lastCalls(){
    setCallThreads(3);
    bool ok = true;
    for(int k = 0; k < 3; k++) ok = both(lastFile, 8) && ok;
    _exit(ok ? 7 : 9);
}

// A write long enough to ask whether its file lies on network storage: it asks once 16 MB of compressed data are written, and
// only if the file is on no disk (24 MB that do not compress, in memory if the folder is on a disk)
static std::vector<uint16_t> &large = *new std::vector<uint16_t>;
static bool asks(){
    const bool ok = !writeTiffParallelWrapper(1024, 1024, 12, lastFile.c_str(), large.data(), 16, 0, 64, "w", false, "zstd", 1);
    std::remove(lastFile.c_str());
    return ok;
}
static void asksLast(){ _exit(asks() ? 7 : 9); }

// Why there is no GPU, as said before and after the library's own ends
static std::string &noGpu = *new std::string;
static void saysLast(){
    std::string why;
    const bool gpu = gpuReadTiffAvailable(why);
    _exit(!gpu && !why.empty() && why == noGpu ? 7 : 9);
}
#endif

// Children that have made calls, with a thread of the library's own for the thread that forked, fork again
static int grandchildren(const std::string &file, const std::string &own, const int rounds){
    setCallThreads(4);
    if(!both(own+"0")) return 3;
    for(int k = 0; k < rounds; k++) for(int kind = 0; kind < 3; kind++){
        std::fflush(stdout);
        const pid_t pid = fork();
        if(!pid){
            alarm(60);
            setCallThreads(3);
            if(!reads(file) || !both(own+"0")) _exit(4);
            // (0: that thread at rest as the forking thread forks again)
            if(kind == 0){
                const pid_t grandchild = fork();
                if(!grandchild){
                    alarm(60);
                    exit(reads(file) && both(own+"1") ? 0 : 5);
                }
                const int code = ended(grandchild);
                exit(code ? code : reads(file) ? 0 : 6);
            }
            // (1: in a call as another thread forks, which then is the grandchild's forking thread)
            if(kind == 1){
                std::atomic<int> &code = *new std::atomic<int>(-1);
                std::thread([&code, &file, &own, k]{
                    usleep(3000 + k*700 % 9000);
                    const pid_t grandchild = fork();
                    if(!grandchild){
                        alarm(60);
                        setCallThreads(3);
                        exit(both(own+"1") && reads(file) ? 0 : 7);
                    }
                    code = ended(grandchild);
                }).detach();
                while(code < 0) if(!both(own+"0")) _exit(8);
                exit(code);
            }
            // (2: another thread ends the child between two short calls)
            std::thread([k]{ usleep(2000 + k*37 % 500); exit(0); }).detach();
            for(;;) if(!reads(file)) _exit(9);
        }
        const int code = ended(pid);
        if(code){
            std::printf("      a child that forks again, kind %d of round %d: ended with %d\n", kind, k, code);
            std::fflush(stdout);
            return code;
        }
    }
    return 7;
}

static int child(const std::string &what, const std::string &dir, const int wait){
    // (a child that hangs as it ends is ended by signal 14)
    alarm(what == "grandchild" ? 200 : 60);
#if defined(__GLIBC__)
    // (the encoder's tables of 2 MB in mappings of their own, so that using a freed one always crashes)
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
#endif
    const std::string file = dir+"/exitbeside.tif", own = file+"."+std::to_string(getpid())+".";
    if(what == "grandchild") return grandchildren(file, own, wait);
#if defined(__linux__)
    // Calls made when the library's own ends have run, in this process or in a child of it by the thread that forked
    if(what == "after" || what == "after fork"){
        lastFile = own+"0";
        setCallThreads(3);
        if(!both(own+"0", 8)) return 3;
        if(what == "after fork"){
            const pid_t pid = fork();
            if(pid) return ended(pid);
            alarm(60);
            setCallThreads(3);
            if(!both(own+"0", 8)) _exit(4);
        }
        atLast = lastCalls;
        exit(0);
    }
    if(what == "after network"){
        struct stat st;
        lastFile = own+"0";
        if(!stat(dir.c_str(), &st) && major(st.st_dev) && !access("/dev/shm", W_OK)) lastFile = "/dev/shm/exitbeside."+std::to_string(getpid())+".tif";
        large.resize(1024*1024*12);
        uint32_t x = 1;
        for(uint16_t &v : large) v = (uint16_t)((x = x*1664525u + 1013904223u) >> 16);
        setCallThreads(3);
        if(!asks()) return 3;
        atLast = asksLast;
        exit(0);
    }
    if(what == "after gpu"){
        // (with no GPU to be seen, on a machine that has one too)
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        if(gpuReadTiffAvailable(noGpu) || noGpu.empty()) return 3;
        atLast = saysLast;
        exit(0);
    }
#endif
    if(what == "fork"){
        // (a child made by fork() has a thread of the library's own for the calls of the thread that forked, which is
        // in one as another thread ends the child)
        const pid_t pid = fork();
        if(pid){
            const int code = ended(pid);
            std::remove((own+"0").c_str());
            return code;
        }
        alarm(60);
        std::thread([wait]{ usleep(100000 + wait); exit(7); }).detach();
        again(what, file, own+"0", nullptr);
    }
    // (more threads first, so that the encoder keeps more tables than the calls below use at once: some lie idle at the end)
    setCallThreads(8);
    for(int k = 0; k < 6 && what == "lzw"; k++) if(!writes(own+"0", "lzw")) return 3;
    std::atomic<int> &ready = *new std::atomic<int>(0);
    for(int t = 0; t < 3; t++) std::thread([=, &ready]{ again(what, file, own+std::to_string(t), &ready); }).detach();
    while(ready < 3) usleep(100);
    usleep(wait);
    exit(7);
}

int main(int argc, char** argv){
    if(argc < 2 || argc > 5){ std::printf("usage: exitBesideTest <folder> [<runs>]\n"); return 2; }
    data.resize(X*Y*Z);
    for(size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)((i*2654435761u >> 24) & 63);
    if(argc == 5) return child(argv[2], argv[1], std::atoi(argv[4]));
    const std::string dir = argv[1], file = dir+"/exitbeside.tif";
    const int runs = argc > 2 ? std::atoi(argv[2]) : 15;
    if(!writes(file, "lzw") || !reads(file)){ std::printf("FAIL  could not write and read %s\n", file.c_str()); return 1; }
    struct rlimit none = {0, 0};
    setrlimit(RLIMIT_CORE, &none);
    int failures = 0;
    std::vector<const char*> cases{"lzw", "zstd", "none", "read", "fork", "grandchild"};
#if defined(__linux__)
    cases.insert(cases.end(), {"after", "after fork", "after network", "after gpu"});
#endif
    for(const char* what : cases){
        // (one run of 40 rounds)
        const bool once = !std::strcmp(what, "grandchild");
        int wrong = 0, first = 0, done = 0;
        for(int i = 0; i < (once ? 1 : runs); i++){
            const std::string wait = std::to_string(once ? 40 : i*37 % 2000);
            std::fflush(stdout);
            const pid_t pid = fork();
            if(pid == 0){
                execl(argv[0], argv[0], argv[1], what, "wait", wait.c_str(), (char*)nullptr);
                _exit(127);
            }
            const int code = ended(pid);
            done++;
            for(int t = 0; t < 3; t++) std::remove((file+"."+std::to_string(pid)+"."+std::to_string(t)).c_str());
            if(code != 7 && !wrong++) first = code;
            if(code == 128 + SIGALRM) break;   // (it hung: once is enough)
        }
        if(wrong) std::printf("FAIL  a program that ends beside calls (%s): %d of %d runs, the first with %d, not 7\n", what, wrong, done, first);
        else std::printf("PASS  a program that ends beside calls (%s): %d runs\n", what, done);
        failures += wrong != 0;
    }
    std::remove(file.c_str());
    return failures ? 1 : 0;
}
