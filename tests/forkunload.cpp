// The library registers handlers that run around fork() (src/forksafety.h). A program that loads it and unloads
// it again must still fork cleanly: the handlers go with the library (glibc ties them to it), or the library
// stays loaded. Loads the library given, calls into it, forks while it is loaded, unloads it and forks again,
// three times over; a child that does not end with status 0, or a crash here, fails the test.
// Usage: forkUnloadTest <path of the library>      (Linux and macOS)
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/wait.h>

static bool forksCleanly(){
    std::fflush(stdout);
    const pid_t pid = fork();
    if(pid == 0) _exit(0);
    int status = 1;
    return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int main(int argc, char** argv){
    if(argc < 2){ std::printf("usage: forkUnloadTest <library>\n"); return 2; }
    for(int round = 0; round < 3; round++){
        void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if(!lib){ std::printf("FAIL  could not load %s: %s\n", argv[1], dlerror()); return 1; }
        // (callThreads(), by its mangled name: the library's functions are C++)
        int (*threads)() = reinterpret_cast<int (*)()>(dlsym(lib, "_Z11callThreadsv"));
        if(!threads || threads() < 1){ std::printf("FAIL  callThreads() not found or wrong\n"); return 1; }
        if(!forksCleanly()){ std::printf("FAIL  round %d: a fork with the library loaded\n", round); return 1; }
        dlclose(lib);
        if(!forksCleanly()){ std::printf("FAIL  round %d: a fork after the library was unloaded\n", round); return 1; }
    }
    std::printf("PASS  forks with the library loaded, and after it was unloaded, three times over\n");
    return 0;
}
