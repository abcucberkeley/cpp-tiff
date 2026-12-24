// A child forked while another thread of its parent makes the process's first read or write (Linux): its own first call ends
// too. A lock that the call holds while it finds out what the library keeps (whether a file lies on network storage) must not
// stay held in the child, by a thread that the child does not have (src/forksafety.cpp).
// The slow ones read files of /proc and /sys, so the process is forked in each of those openings in turn (fopen, counted and
// slowed here in place of the C library's), and at other times of the call.
// Then the process is forked as another thread of it holds each lock in turn that a write takes (pthread_mutex_lock, in place of
// the C library's too): the child writes and reads.
// Each try needs a process that has not used the library yet, so this one never calls it: it forks them.
// usage: firstForkTest <folder> [<processes of each kind forked at other times>]
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <pthread.h>
#include <set>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"

static std::atomic<bool> slowly{false};
static std::atomic<int> opened{0};
typedef FILE* (*Open)(const char*, const char*);
static void noted(const char* path){
    if(!slowly || (std::strncmp(path, "/proc/", 6) && std::strncmp(path, "/sys/", 5))) return;
    opened++;
    usleep(5000);
}
extern "C" __attribute__((visibility("default"))) FILE* fopen(const char* path, const char* mode){
    static const Open real = (Open)dlsym(RTLD_NEXT, "fopen");
    noted(path);
    return real(path, mode);
}
extern "C" __attribute__((visibility("default"))) FILE* fopen64(const char* path, const char* mode){
    static const Open real = (Open)dlsym(RTLD_NEXT, "fopen64");
    noted(path);
    return real(path, mode);
}

// (whether a file lies on network storage is asked once 16 MB of compressed data are written, and only if its file system is
// on no disk: the files are of 24 MB that do not compress, in memory if the folder is on a disk)
static const uint64_t X = 1024, Y = 1024, Z = 12;
static std::vector<uint16_t> data(X*Y*Z);
static std::string dir;

static bool writes(const std::string &path){
    return !writeTiffParallelWrapper(X, Y, Z, path.c_str(), data.data(), 16, 0, 64, "w", false, "zstd", 1);
}
static bool reads(){
    void* p = readTiffParallelWrapperNoXYFlip((dir+"/firstfork.tif").c_str());
    const bool ok = p && !std::memcmp(p, data.data(), data.size()*2);
    free(p);
    return ok;
}
// (0: it ended well)
static int ended(const pid_t p){
    int st = 0;
    if(waitpid(p, &st, 0) != p) return -1;
    return WIFSIGNALED(st) ? 1000+WTERMSIG(st) : WEXITSTATUS(st);
}
enum { well = 0, failed = 4, tooFew = 5, hung = 14 };
// A process that forks while another thread makes its first call: in the file-th opening of a file of /proc or /sys (tooFew if
// the call opens fewer), or us microseconds after the call began if file is 0. The child is ended by signal 14 after 15 s
static int tryOne(const bool write, const int file, const int us){
    const pid_t p = fork();
    if(p) return ended(p);
    // (dlsym now: the child of a fork in it could wait for its lock)
    if(FILE* f = fopen("/dev/null", "r")) fclose(f);
    if(FILE* f = fopen64("/dev/null", "r")) fclose(f);
    slowly = file > 0;
    std::atomic<bool> begun{false}, over{false};
    std::thread t([&]{
        begun = true;
        if(write) writes(dir+"/firstfork_parent.tif");
        else reads();
        over = true;
    });
    while(!begun){}
    const auto at = std::chrono::steady_clock::now()+std::chrono::microseconds(us);
    if(file) while(opened < file && !over){}
    else while(std::chrono::steady_clock::now() < at){}
    if(file && opened < file) _exit(tooFew);
    const pid_t child = fork();
    if(!child){
        slowly = false;
        alarm(15);
        _exit((write ? writes(dir+"/firstfork_child.tif") : reads()) ? 0 : 3);
    }
    const int e = ended(child);
    _exit(e == 1000+SIGALRM ? hung : e ? failed : well);
}

// The locks that a thread takes while it is watched: as it takes the wanted-th that it has not taken before, held is set and it
// keeps the lock for 20 ms
static thread_local bool watched = false;
static std::atomic<int> wanted{0};
static std::atomic<bool> held{false};
typedef int (*Lock)(pthread_mutex_t*);
extern "C" __attribute__((visibility("default"))) int pthread_mutex_lock(pthread_mutex_t* m){
    static const Lock real = (Lock)dlsym(RTLD_NEXT, "pthread_mutex_lock");
    const int r = real(m);
    if(watched){
        watched = false;
        static std::set<pthread_mutex_t*> &seen = *new std::set<pthread_mutex_t*>;
        if(seen.insert(m).second && (int)seen.size() == wanted){
            held = true;
            usleep(20000);
        }
        watched = true;
    }
    return r;
}

// A process that forks as another thread, in a write, holds its lock-th lock (tooFew if it takes fewer)
static int tryLock(const char* compression, const int lock){
    const pid_t p = fork();
    if(p) return ended(p);
    alarm(60);
    wanted = lock;
    const auto write = [compression](const char* name){
        return !writeTiffParallelWrapper(X, Y, Z, (dir+name).c_str(), data.data(), 16, 0, 128, "w", false, compression, 1);
    };
    std::atomic<bool> over{false};
    std::thread t([&]{
        setCallThreads(1);
        watched = true;
        write("/firstfork_parent.tif");
        watched = false;
        over = true;
    });
    while(!held && !over) usleep(50);
    if(!held) _exit(tooFew);
    const pid_t child = fork();
    if(!child){
        alarm(15);
        setCallThreads(2);
        _exit(write("/firstfork_child.tif") && reads() ? 0 : 3);
    }
    const int e = ended(child);
    _exit(e == 1000+SIGALRM ? hung : e ? failed : well);
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    dir = argv[1];
    const int runs = argc > 2 ? std::atoi(argv[2]) : 100;
    uint32_t x = 1;
    for(uint16_t &v : data) v = (uint16_t)((x = x*1664525u + 1013904223u) >> 16);
    struct stat st;
    char inMemory[] = "/dev/shm/firstforkXXXXXX";
    bool onDisk = !stat(dir.c_str(), &st) && major(st.st_dev);
    // (three files of 24 MB at a time)
    struct statvfs room;
    if(onDisk && !statvfs("/dev/shm", &room) && (uint64_t)room.f_bavail*room.f_frsize >= 100000000 && mkdtemp(inMemory)){
        dir = inMemory;
        onDisk = false;
    }
    const pid_t first = fork();
    if(!first) _exit(writes(dir+"/firstfork.tif") ? 0 : 1);
    if(const int e = ended(first)){
        std::printf("FAIL  could not write %s/firstfork.tif (%d)\n", dir.c_str(), e);
        return 1;
    }
    bool ok = true;
    for(const bool write : {false, true}){
        int files = 0, times = 0, stuck = 0, bad = 0;
        // (the first child that hangs ends the test: it takes 15 s)
        for(int e = well; files < 200 && !stuck && (e = tryOne(write, files+1, 0)) != tooFew; files++){
            stuck += e == hung;
            bad += e != well && e != hung;
        }
        for(; times < runs && !stuck; times++){
            const int e = tryOne(write, 0, times*20000/runs);
            stuck += e == hung;
            bad += e != well && e != hung;
        }
        std::printf("children forked during a process's first %s, %d as it opened a file of /proc or /sys and %d at other times: %d hung, %d failed\n",
                    write ? "write" : "read", files, times, stuck, bad);
        // (a write opens one at least, in a folder that is on no disk: else fopen is not counted)
        ok = ok && !stuck && !bad && (!write || onDisk || files > 0);
        if(stuck) break;
    }
    for(const char* compression : {"lzw", "zstd"}){
        int locks = 0, stuck = 0, bad = 0;
        for(int e; locks < 60 && !stuck && (e = tryLock(compression, locks+1)) != tooFew; locks++){
            stuck += e == hung;
            bad += e != well && e != hung;
        }
        std::printf("children forked as another thread held a lock in a write (%s), each of %d locks: %d hung, %d failed\n", compression, locks, stuck, bad);
        // (a write takes one at least: else pthread_mutex_lock is not counted)
        ok = ok && locks && !stuck && !bad;
    }
    for(const char* name : {"/firstfork.tif", "/firstfork_parent.tif", "/firstfork_child.tif"}) std::remove((dir+name).c_str());
    if(dir == inMemory) rmdir(inMemory);
    std::printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
