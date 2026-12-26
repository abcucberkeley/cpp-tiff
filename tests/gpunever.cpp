// With the library's switch for borrowing at never (CPPTIFF_GPU_TEST_FAIL=borrow:0) a read borrows nothing, and whatever its caller says of borrowing it is in every
// step the read of a caller that says nothing (GpuTiffScratch's points 13 and 15). Usage: gpuNeverTest <folder> [<steps> [<seed>] | standins]; on a GPU, or
// with no GPU with tests/fakecuda.cpp in the driver's place (the environment that CMakeLists.txt gives its test). Without either it is skipped; with standins, as CMakeLists.txt
// runs it there, it fails where tests/fakecuda.cpp's library is not the driver it finds.
//   E1 a program of 200 steps made at random (reads of zstd, LZW and uncompressed strips and tiles at ease and short of memory, down to none free,
//      some that fail; memory taken and given back between; writes; releases), run by a process for each way to call:
//        none      no scratch, as with CPPTIFF_GPU_LEND=0                    always    a scratch that lends nothing or a block, as with 1
//        ask       askShort, as a wrapper before this switch                 alwaysby  the same with a lender whose when is AskAlways
//        forecast, elsefails   a lender whose when is one of these
//        small, tiny, nolend, noback, kind4   a lender that counts as none (too small, without a function, of an unknown kind), its when AskAlways
//        kept      a scratch that lends nothing, on the library's kept buffers, its caller's allocators holding nothing
//        kepttold  the same, but they may hold something: a read that is refused for that, or for want of memory, is made once more with no scratch,
//                  none of theirs having come back, which the scratch says that its caller tells
//      kept and kepttold leave what none leaves but for the number of driver calls, of looks at the free memory, and what is needed. Three kinds of
//      step of kepttold may also say otherwise whether the free memory was asked and how often the parts were planned, each once in a program at most
//      and all counted: a read made again, whose second try finds what its first one left (it makes no more calls and looks than none's read;
//      where both fail it may not even say that it is short),
//      the read in which nvCOMP starts, whose one look at whether the start fits spares it a plan (at most 3 calls and 1 look more than none's), and
//      a read with CPPTIFF_GPU_STRICT with room, which may still ask for memory given back and so does not say what it wants (as many calls and looks)
//      ask, forecast, elsefails and those that count as none leave after every step what none leaves, and alwaysby what always does: the same result and error text, values, GPU memory
//      free, pinned bytes, host threads and line of CPPTIFF_GPU_PROFILE (but for its times), with the stand-in the same number of driver calls (one
//      more for the context of a read with a lender), and no lender is ever asked. told: the program of ask with
//      the question on (borrow:3): it is told that reads are short, so that this program has reads that would borrow.
//      With the stand-in one difference fails. On a GPU two runs of one program do not always have the same memory: the driver can hold 64 or 128 KiB
//      more from some step on, or refuse a buffer at the very edge in one process and not in the next, and the program goes on in other parts. (On an A100
//      it had one whole page of 2 MiB less to give in about 1 process of 25, with as many bytes named as free, before the library's first call.) There one
//      that differs from none and from none2, none's second run (or from always and always2), is run 5 times more, each time beside both of those. It
//      fails where a value or a kind of error differs in any run, or where it differs from the first of them in at least 2 runs more than the second
//      does. Left out are calls before which the two runs had another amount free and of which one or both failed, for want of memory alone: each is
//      told with both amounts, and more than 5 % of the calls compared fail. Where the second run of none (or always) differs from the first in 4 or 5 of the 5, no
//      way can differ in 2 more: its values and kinds of error are compared, the rest is not judged, which its line and the last of these say
//   E2 what a lender's fields say after each kind of call, one used for many calls: the parts planned, and those begun; one bigger than this library
//      knows is used, and one too small, without a function or of an unknown kind is not touched; a scratch used again says only what the last read did
//   E3 the words of the profile's line on memory, one line a call, also for calls that fail or go by the CPU, and none for a call with no reads; "borrowed: yes"
//      where the call queued work in a block lent to it, whatever became of it, and only there
//   E4 in a child made by fork(), on one, two and four threads: the context and the thread noted are those of the program's thread
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <omp.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "gpureadtiff.h"
#include "gpuwritetiff.h"
#include "parallelwritetiff.h"
#include "helperfunctions.h"
typedef unsigned long long Ptr;
typedef GpuTiffScratch S;
static const uint64_t MiB = 1 << 20, X = 1024, Y = 512, most = 130;    // (a slice: 1 MiB)
static int total_ = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total_++;
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}
// (the library's clock: each step begins so long after the one before, however long that took, since what a call does can depend on whether
// a second has passed. Not with a GPU, whose driver uses it too: there each begins 10 s later)
static int64_t clockShift = 0, stepAt = 0;
static int64_t realNow(){
    struct timespec t;
    syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec*1000000000 + t.tv_nsec;
}
extern "C" int clock_gettime(clockid_t which, struct timespec* t) noexcept {
    if(which != CLOCK_MONOTONIC) return (int)syscall(SYS_clock_gettime, which, t);
    const int64_t now = realNow() + clockShift;
    t->tv_sec = now/1000000000;
    t->tv_nsec = now%1000000000;
    return 0;
}
// (a thread that has been joined can still be listed for a moment, as it leaves: one more than after the last step is counted once it has had 0.2 s)
static int threadsNow(){
    static int last = 0;
    int n = 0;
    for(int k = 0; k < 200; k++){
        n = 0;
        if(DIR* d = opendir("/proc/self/task")){ while(const dirent* e = readdir(d)) n += e->d_name[0] != '.'; closedir(d); }
        if(n <= last) break;
        usleep(1000);
    }
    return last = n;
}
static int asked = 0;
static uint64_t lend(void*, const S::Need*, S::Piece*){ asked++; return 0; }
static void back(void*, uint64_t, uint64_t){ asked++; }
struct LenderFor : S::Lender { explicit LenderFor(const uint64_t w){ lend = ::lend; back = ::back; when = w; } };

struct Driver {
    void* lib = dlopen("libcuda.so.1", RTLD_NOW);
    void* f(const char* n) const { return lib ? dlsym(lib, n) : nullptr; }
    bool fake = f("fake_free") != nullptr;
    int (*init)(unsigned) = (int(*)(unsigned))f("cuInit");
    int (*retain)(void**, int) = (int(*)(void**, int))f("cuDevicePrimaryCtxRetain");
    int (*setCtx)(void*) = (int(*)(void*))f("cuCtxSetCurrent");
    int (*take)(Ptr*, size_t) = (int(*)(Ptr*, size_t))f("cuMemAlloc_v2");
    int (*give)(Ptr) = (int(*)(Ptr))f("cuMemFree_v2");
    int (*info)(size_t*, size_t*) = (int(*)(size_t*, size_t*))f("cuMemGetInfo_v2");
    int (*fromGpu)(void*, Ptr, size_t, void*) = (int(*)(void*, Ptr, size_t, void*))f("cuMemcpyDtoHAsync_v2");
    int (*fill)(Ptr, unsigned char, size_t, void*) = (int(*)(Ptr, unsigned char, size_t, void*))f("cuMemsetD8Async");
    int (*wait)(void*) = (int(*)(void*))f("cuStreamSynchronize");
    long (*calls)() = (long(*)())f("fake_calls");
    long (*looks)() = (long(*)())f("fake_queries");
    uint64_t (*pinned)() = (uint64_t(*)())f("fake_pinnedheld");
    // (whether the stand-in's nvCOMP has started; on a GPU nothing says so, and no step may say other words)
    int (*started)() = nullptr;
    void findStarted(){
        const char* const at = std::getenv("CPPTIFF_NVCOMP_LIBRARY");
        void* const l = fake && at ? dlopen(at, RTLD_NOW) : nullptr;
        if(l) started = (int(*)())dlsym(l, "fake_started");
    }
    uint64_t freeNow() const { size_t a = 0, b = 0; info(&a, &b); return a; }
    // Leaves so much memory free, if there is more or the last hold can be given back: a block holds the rest. The stand-in is
    // told how much it has, since it fills each block it gives and takes back
    void leave(Ptr &hold, const uint64_t cap){
        if(fake){ ((void(*)(uint64_t))f("fake_free"))(cap); return; }
        if(hold) give(hold);
        hold = 0;
        const uint64_t is = freeNow();
        // (a GPU's driver can refuse for a moment what it has just said is free: up to a second)
        if(is > cap + 2*MiB) for(int k = 0; take(&hold, (is - cap)/(2*MiB)*(2*MiB)); k++){ hold = 0; if(k == 50) break; usleep(20000); }
    }
};
// (stderr to a file, and what came since the last look)
struct Said {
    std::string path;
    int was, to;
    long at = 0;
    explicit Said(const std::string &p) : path(p), was(dup(2)), to(open(p.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0600)) { std::fflush(stderr); dup2(to, 2); }
    ~Said(){ std::fflush(stderr); dup2(was, 2); close(was); close(to); unlink(path.c_str()); }
    std::string now(){
        std::fflush(stderr);
        std::string t;
        if(FILE* q = std::fopen(path.c_str(), "r")){
            std::fseek(q, at, SEEK_SET);
            char b[4096];
            size_t n;
            while((n = std::fread(b, 1, sizeof b, q))) t.append(b, n);
            at += (long)t.size();
            std::fclose(q);
        }
        return t;
    }
};
struct File { const char* codec; uint64_t z, tile; const char* kind; };
static const std::vector<File> files{{"zstd", 6, 0, ""}, {"zstd", 40, 0, ""}, {"zstd", 130, 0, ""}, {"zstd", 40, 512, ""}, {"lzw", 6, 0, ""}, {"lzw", 40, 0, ""},
                                     {"lzw", 130, 0, ""}, {"none", 40, 0, ""}, {"none", 130, 512, ""}};
static std::string pathOf(const std::string &dir, const File &f){ return dir+"/never_"+f.codec+std::to_string(f.z)+"_"+std::to_string(f.tile)+".tif"; }

// One program, called one way: a line of what each step left, to stdout
static int program(const std::string &dir, const std::string &way, const int steps, const unsigned seed){
    Driver d;
    void* ctx = nullptr;
    Ptr out = 0, block = 0, filler = 0, hold = 0;
    if(!d.lib || d.init(0) || d.retain(&ctx, 0) || d.setCtx(ctx)){ std::printf("no driver\n"); return 1; }
    if(d.fake){
        ((void(*)(uint64_t))d.f("fake_free"))(2200*MiB);
        if(void* nv = dlopen(std::getenv("CPPTIFF_NVCOMP_LIBRARY"), RTLD_NOW)) if(void* s = dlsym(nv, "fake_start")) ((void(*)(size_t))s)(40*MiB);
    }
    // (its output, the memory its blocks are of, and all but 1.5 GiB of the rest)
    std::vector<uint16_t> got(X*Y*most);
    if(d.take(&out, most*MiB) || d.take(&block, 300*MiB)){ std::printf("no memory\n"); return 1; }
    if(!d.fake && d.freeNow() > 1600*MiB && d.take(&filler, (d.freeNow() - 1536*MiB)/(2*MiB)*(2*MiB))){ std::printf("no filler\n"); return 1; }
    Said said(dir+"/never_"+way+".txt");
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    if(way == "told") setenv("CPPTIFF_GPU_TEST_FAIL", "borrow:3,countcold:1", 1);
    std::mt19937 g(seed);
    LenderFor lender(way == "forecast" ? S::ByForecast : way == "elsefails" ? S::ElseFails : S::AskAlways);
    const bool lends = way == "forecast" || way == "elsefails" || way == "alwaysby",
               isNone = way == "small" || way == "tiny" || way == "nolend" || way == "noback" || way == "kind4", always = way.rfind("always", 0) == 0;
    const bool kept = way.rfind("kept", 0) == 0;
    if(way == "kepttold" && d.f("fake_late")) ((void(*)(int))d.f("fake_late"))(1);
    int again = 0;
    if(way == "small") lender.size = S::LenderLeast - 8;
    if(way == "tiny") lender.size = 40;
    if(way == "nolend") lender.lend = nullptr;
    if(way == "noback") lender.back = nullptr;
    if(way == "kind4") lender.kind = 4;
    int told = 0;
    d.findStarted();
    for(int i = 0; i < steps; i++){
        uint32_t r[8];
        const bool before = d.started && d.started();
        for(uint32_t &q : r) q = (uint32_t)g();
        const int64_t later = !d.fake || r[0] % 3 ? (int64_t)10000000000 : 0;
        stepAt = d.fake ? (stepAt ? stepAt : realNow()) + later : realNow() + clockShift + later;
        clockShift = stepAt - realNow();
        // (memory given back, and taken but for so much)
        const uint64_t leave[] = {0, 2, 6, 14, 24, 40, 70, 100, 160, 250, 400, 1500, 1500, 1500};
        if(r[1] % 4) d.leave(hold, leave[r[2] % 14]*MiB);
        std::string err, what;
        const File &f = files[r[3] % files.size()];
        int bad = 0;
        uint64_t sum = 0;
        long calls = 0, tried = 0, looks = 0, triedLooks = 0;
        S s;
        const uint64_t had = d.freeNow();
        if(d.calls) d.calls();
        if(d.looks) d.looks();
        if(r[4] % 16 == 0){ gpuReleaseTiffBuffers(); what = "release"; if(d.calls) calls = d.calls(); }
        else if(r[4] % 16 == 1){
            what = "write";
            d.fill(out, 7, 6*MiB, nullptr);
            d.wait(nullptr);
            bad = gpuWriteTiff((dir+"/never_"+way+"_w.tif").c_str(), (void*)(uintptr_t)out, X, Y, 6, 16, 1, 1, r[5] % 2 ? "zstd" : "none", "w", false, 0, nullptr, 2, err);
            if(d.calls) calls = d.calls();
        }
        else{
            const bool gone = r[4] % 16 == 2, flip = r[5] % 3 == 0, strict = r[5] % 5 == 0;
            what = std::string("read ")+(gone ? "of a file that is not there" : f.codec+std::to_string(f.z)+(f.tile ? " tiles" : ""))+(flip ? " flipped" : "")+(strict ? " strict" : "");
            setenv("CPPTIFF_GPU_STRICT", strict ? "1" : "0", 1);
            d.fill(out, 1, f.z*MiB, nullptr);
            d.wait(nullptr);
            if(way == "ask" || way == "told") s.askShort = true;
            if(always){
                s.keep = r[6] % 2;
                s.nothingCached = r[6] % 3 != 0;
                if(r[6] % 4 == 0){ s.base = (void*)(uintptr_t)block; s.bytes = (20 + r[6] % 280)*MiB; }
            }
            if(kept){ s.keep = true; s.nothingCached = way == "kept"; s.tellsGivenBack = 1; }
            if(lends || isNone) s.lender = &lender;
            // (what an earlier call, or nobody, wrote there)
            lender.state = lender.reason = lender.ownBatches = lender.batches = 77;
            lender.askMs = lender.backMs = 77;
            if(d.calls) d.calls();
            bad = gpuReadTiff({GpuTiffRead{gone ? dir+"/never_gone.tif" : pathOf(dir, f), {}, (void*)(uintptr_t)out}}, flip, nullptr, 1 + (int)(r[7] % 2), err, way == "none" || way == "none2" ? nullptr : &s);
            if(way == "kepttold" && bad && (err.find("Not enough GPU memory for this read") != std::string::npos || err.find("for nvCOMP's start on this GPU") != std::string::npos)){
                again++;
                if(d.calls) tried = d.calls();
                if(d.looks) triedLooks = d.looks();
                // (no work of the refused call left on the device: the copies it queued wait there until something waits for their stream)
                if(d.f("fake_waiting") && ((long(*)())d.f("fake_waiting"))()) what += " WORK LEFT";
                said.now();
                err.clear();
                bad = gpuReadTiff({GpuTiffRead{gone ? dir+"/never_gone.tif" : pathOf(dir, f), {}, (void*)(uintptr_t)out}}, flip, nullptr, 1 + (int)(r[7] % 2), err, nullptr);
            }
            // (a read with a lender asks for its thread's context first: one call more)
            if(d.calls) calls = d.calls() - lends;
            if(d.looks) looks = d.looks();
            told += s.isShort;
            if(lends && (lender.state != S::NotAsked || lender.reason != S::Off || lender.ownBatches > 1000 || lender.batches > 1000 || lender.askMs || lender.backMs ||
                         (!bad && !lender.ownBatches))) what += " LENDER "+std::to_string(lender.state)+" "+std::to_string(lender.reason)+" "+std::to_string(lender.ownBatches);
            if(isNone && (lender.state != 77 || lender.reason != 77 || lender.ownBatches != 77 || lender.batches != 77 || lender.askMs != 77 || lender.backMs != 77)) what += " WRITTEN TO";
            if(!always && !kept && way != "told" && (s.isShort || s.needed || s.used || s.least)) what += " TOLD";
            if(!bad){
                d.fromGpu(got.data(), out, f.z*MiB, nullptr);
                d.wait(nullptr);
                for(size_t k = 0; k < f.z*MiB/8; k++){ uint64_t w; std::memcpy(&w, (const char*)got.data() + 8*k, 8); sum = (sum ^ w)*1099511628211ull; sum ^= sum >> 32; }
            }
        }
        if(asked) what += " ASKED";
        // (the profile's lines without their times and the thread, whose number is another in each process)
        std::string line = std::regex_replace(said.now(), std::regex("[0-9.]+ s\\b|, thread [0-9]+"), "");
        // (and the name of what each process writes, which is in lines and errors)
        for(std::string* t : {&line, &err}) for(size_t k; (k = t->find("never_"+way+"_w")) != std::string::npos;) t->replace(k, way.size() + 8, "never__w");
        for(char &c : line) if(c == '\n') c = '~';
        for(char &c : err) if(c == '\n') c = '~';
        std::printf("%d %s: %d '%s' values %llx, of %llu bytes %llu bytes free, %llu pinned, %d threads, %ld driver calls, needed %llu used %llu startShort %d | %s%s\n", i, what.c_str(), bad, err.c_str(), (unsigned long long)sum,
                    (unsigned long long)had, (unsigned long long)d.freeNow(), (unsigned long long)(d.pinned ? d.pinned() : 0), threadsNow(), calls, (unsigned long long)s.needed, (unsigned long long)s.used, (int)s.startShort, line.c_str(),
                    (" | "+std::to_string(calls)+" calls and "+std::to_string(looks)+" looks, a try before "+std::to_string(tried)+" and "+std::to_string(triedLooks)+(!before && d.started && d.started() ? ", nvCOMP started" : "")).c_str());
    }
    std::printf("told %d\n", kept ? again : told);
    std::fflush(stdout);
    _exit(0);
}

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    if(argc > 5 && !std::strcmp(argv[2], "way")) return program(dir, argv[3], std::atoi(argv[4]), (unsigned)std::atoi(argv[5]));
    const bool standins = argc > 2 && !std::strcmp(argv[2], "standins");
    const int steps = argc > 2 && !standins ? std::atoi(argv[2]) : 200;
    // (2: its steps notice more planted faults than 1's, such as an "again" that forgets to look at the last part's work)
    const unsigned seed = argc > 3 ? (unsigned)std::atoi(argv[3]) : 2;
    // (countcold: the files taken as in memory, as they are, whatever a look at them takes: held up for 0.3 ms on a busy machine it has a read short of memory planned as one
    // of a cold file, in more parts, and a strict one fail for want of room, in one program and not in the other)
    setenv("CPPTIFF_GPU_TEST_FAIL", "borrow:0,countcold:1", 1);
    unsetenv("CPPTIFF_GPU_PROFILE");
    omp_set_num_threads(2);
    {
        std::vector<uint16_t> v(X*Y*most);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)(i%X < 300 ? (i/4 + i%13)*2654435761u >> (20 + (i >> 24)%3) : i/X);
        for(const File &f : files) if(writeTiffParallelHelper(pathOf(dir, f).c_str(), v.data(), 16, "w", X, Y, f.z, 0, false, f.codec, 1, f.tile, 1)){ std::printf("FAIL no file\n"); return 1; }
    }
    // E4, before this process uses the driver: with it used, a child could not
    {
        std::fflush(stdout);
        const pid_t c = fork();
        if(!c){
            alarm(120);
            std::string why;
            if(!gpuReadTiffAvailable(why)) _exit(77);
            Driver d;
            // (a context of the program's own, another than the outputs' would be, current on its thread alone. The stand-in takes any)
            void* own = &d;
            if(!d.fake){
                const auto make = (int(*)(void**, unsigned, int))d.f("cuCtxCreate_v2");
                if(d.init(0) || !make || make(&own, 0, 0)) _exit(78);
            }
            d.setCtx(own);
            setenv("CPPTIFF_GPU_TEST_FAIL", "callerfacts:0,borrow:0", 1);
            setenv("CPPTIFF_GPU_PROFILE", "1", 1);
            Said said(dir+"/never_fork.txt");
            const std::string me = std::to_string((long)syscall(SYS_gettid));
            int bad = 0;
            for(const int threads : {1, 2, 4}) for(const bool lends : {true, false}){
                S s;
                LenderFor l(S::ByForecast);
                if(lends) s.lender = &l;
                std::string err;
                const uint8_t r = gpuReadTiff({GpuTiffRead{pathOf(dir, files[0]), {}, (void*)4096}}, false, nullptr, threads, err, &s);
                const std::string want = "the caller's context "+std::to_string(lends ? (unsigned long long)(uintptr_t)own : 0)+", thread "+me, line = said.now(), end = ", thread "+me+"\n";
                const bool right = r && err == want && line.size() > end.size() && line.compare(line.size() - end.size(), end.size(), end) == 0 && line.find('\n') == line.size() - 1 &&
                                   (!lends || (l.state == S::NotAsked && l.reason == S::Off));
                bad += !right;
                if(!right) std::printf("     %d threads%s: \"%s\", want \"%s\"; the line: %s\n", threads, lends ? ", a lender" : "", err.c_str(), want.c_str(), line.c_str());
            }
            std::fflush(stdout);
            _exit(bad ? 1 : 0);
        }
        int st = 0;
        waitpid(c, &st, 0);
        if(WIFEXITED(st) && WEXITSTATUS(st) == 77){
            std::printf(standins ? "FAIL the stand-in for the driver does not load\n" : "GPU never-borrows tests skipped: no NVIDIA GPU or driver here\n");
            for(const File &f : files) unlink(pathOf(dir, f).c_str());
            return standins ? 1 : 77;
        }
        check(WIFEXITED(st) && !WEXITSTATUS(st), "E4 a child made by fork(), 1, 2 and 4 threads: the context and the thread of the program's thread (wait status "+std::to_string(st)+")");
    }
    // The program called in each of these ways, by processes of their own: side by side with the stand-ins, one after another on a GPU
    void* const cuda = dlopen("libcuda.so.1", RTLD_NOW);
    const bool sideBySide = cuda && dlsym(cuda, "fake_free");
    if(standins && !sideBySide){
        std::printf("FAIL the driver found is not the stand-in\n");
        for(const File &f : files) unlink(pathOf(dir, f).c_str());
        return 1;
    }
    std::map<std::string, std::vector<std::string>> said;
    char self[4096];
    const ssize_t selfSize = readlink("/proc/self/exe", self, sizeof self - 1);
    self[selfSize > 0 ? selfSize : 0] = 0;
    const auto run = [&](const std::string &way){
        const std::string cmd = "'"+std::string(self)+"' '"+dir+"' way "+way+" "+std::to_string(steps)+" "+std::to_string(seed);
        FILE* p = popen(cmd.c_str(), "r");
        std::vector<std::string> lines;
        std::string t;
        char b[65536];
        while(p && std::fgets(b, sizeof b, p)){ t += b; if(t.back() == '\n'){ t.pop_back(); lines.push_back(t); t.clear(); } }
        const int st = p ? pclose(p) : -1;
        if(st || (int)lines.size() != steps + 1) lines.push_back("ended with "+std::to_string(st)+" after "+std::to_string(lines.size())+" lines");
        return lines;
    };
    {
        const std::vector<std::string> ways{"none", "none2", "ask", "forecast", "elsefails", "always", "always2", "alwaysby", "kept", "kepttold", "told", "small", "tiny", "nolend", "noback", "kind4"};
        std::vector<std::thread> runs;
        std::mutex m;
        for(const std::string &way : ways){
            runs.emplace_back([&, way]{
                const std::vector<std::string> lines = run(way);
                std::lock_guard<std::mutex> l(m);
                said[way] = lines;
            });
            if(!sideBySide || runs.size() % 3 == 0) for(std::thread &r : runs) if(r.joinable()) r.join();
        }
        for(std::thread &r : runs) if(r.joinable()) r.join();
    }
    const std::vector<std::string> none = said["none"];
    auto count = [&](const std::vector<std::string> &l, const char* w){ int n = 0; for(const auto &s : l) n += s.find(w) != std::string::npos; return n; };
    const int failed = (int)std::count_if(none.begin(), none.end(), [](const std::string &l){ return l.find(" read ") != std::string::npos && l.find(": 1 '") != std::string::npos; });
    // (whether the program met enough of each kind of read: with fewer steps than the 200 of the tests that is chance, and says nothing about the
    // library; a run that did not come to its end fails here as well)
    auto met = [&](const bool ended, const bool ok, const std::string &what){
        if(!ended || steps >= 200 || ok) check(ended && ok, what);
        else std::printf("note %s: too few reads to judge with %d steps\n", what.c_str(), steps);
    };
    met(none.size() == (size_t)steps + 1, count(none, "short: yes") >= steps/10 && count(none, "short: no (wants") >= steps/20 && count(none, "short: no (not asked), ") >= steps/20 && failed >= steps/20,
          "E1 the program: "+std::to_string(count(none, "short: yes"))+" reads short, "+std::to_string(count(none, "short: no (wants"))+" with room, "+std::to_string(count(none, "short: no (not asked)"))+
          " that did not ask, "+std::to_string(failed)+" failed");
    // (where the two part first, "" where nowhere, and at how many steps)
    using Lines = std::vector<std::string>;
    const auto apart = [](const Lines &a, const Lines &b, int &off){
        std::string first;
        off = 0;
        for(size_t i = 0; i < std::max(a.size(), b.size()); i++){
            const std::string p = i < a.size() ? a[i] : "nothing", q = i < b.size() ? b[i] : "nothing";
            if(p != q && !off++) first = "\n       "+p+"\n       "+q;
        }
        return first;
    };
    // (what a line says of its call: its step and name, whether it failed, the error without its numbers and what stands in brackets, the values, and what was free before)
    struct Did { std::string what, kind, values, had; bool whole = false, fails = false, noMemory = false; };
    const auto did = [](const std::string &l){
        Did d;
        d.what = l;
        const size_t text = l.find(" '"), after = l.find("' values ", text), of = l.find(", of ", after), bytes = l.find(" bytes ", of);
        if(text == std::string::npos || text < 3 || after == std::string::npos || of == std::string::npos || bytes == std::string::npos) return d;
        d.whole = true;
        d.what = l.substr(0, text - 3);
        d.fails = l[text - 1] != '0';
        d.kind = l.substr(text + 2, after - text - 2);
        d.noMemory = d.kind.find("Not enough GPU memory") != std::string::npos;
        for(std::string was; was != d.kind;){ was = d.kind; d.kind = std::regex_replace(d.kind, std::regex("[(][^()]*[)]|[0-9]+"), ""); }
        d.values = l.substr(after + 9, of - after - 9);
        d.had = l.substr(of + 5, bytes - of - 5);
        return d;
    };
    // (two runs call by call, on a GPU only: the first of which a value or a kind of error differs, "" where none does. Left out, told and counted: a call before
    // which the two had another amount free and of which at least one failed, for want of memory alone)
    int compared = 0, leftOut = 0, judged = 0, notJudged = 0;
    std::string unjudged;
    const auto otherData = [&](const std::string &way, const Lines &a, const std::string &like, const Lines &b){
        for(size_t i = 0; i < std::max(a.size(), b.size()); i++){
            // (the last line is no call: it counts the reads told that they are short, or made again, which goes by what was free. apart compares it)
            if(i < a.size() && i < b.size() && !a[i].rfind("told ", 0) && !b[i].rfind("told ", 0)) continue;
            const Did p = did(i < a.size() ? a[i] : "nothing"), q = did(i < b.size() ? b[i] : "nothing");
            compared++;
            if(p.what == q.what && p.fails == q.fails && p.kind == q.kind && p.values == q.values) continue;
            if(p.whole && q.whole && p.what == q.what && p.had != q.had && (p.fails || q.fails) && (!p.fails || p.noMemory) && (!q.fails || q.noMemory)){
                leftOut++;
                std::printf("note E1 left out: %s: with %s bytes free before it in a run of %s %s, with %s in one of %s %s\n", p.what.c_str(), p.had.c_str(), way.c_str(), p.fails ? "it found too little" : "it worked",
                            q.had.c_str(), like.c_str(), q.fails ? "it found too little" : "it worked");
                continue;
            }
            return "\n       "+(i < a.size() ? a[i] : "nothing")+"\n       "+(i < b.size() ? b[i] : "nothing");
        }
        return std::string();
    };
    // (a way against its like, whose second run is twin, by apart: the head's rule)
    std::map<std::string, std::vector<Lines>> more;
    const auto again = [&](const std::string &way, const size_t k){ while(more[way].size() <= k) more[way].push_back(run(way)); };
    const auto judge = [&](const std::string &way, const std::string &like, const std::string &twin, const std::function<std::string(const Lines &, const Lines &, int &)> &apart, const std::string &also = ""){
        const Lines &l = said[way], &of = said[like];
        const bool whole = l.size() == (size_t)steps + 1 && of.size() == (size_t)steps + 1, itsTwin = way == twin;
        int off = 0, ofTwin = 0;
        const std::string first = apart(l, of, off), start = "E1 "+way+": "+std::to_string(steps)+" steps, "+std::to_string(off)+" that leave something else than with "+like+also;
        if(sideBySide || !off || !whole){ judged += !itsTwin; check(!off && whole, start+first); return; }
        if(!itsTwin) apart(l, said[twin], ofTwin);
        std::string data = otherData(way, l, like, of);
        int others = 0, twins = 0;
        for(size_t k = 0; k < 5 && (itsTwin || ofTwin) && data.empty(); k++){
            for(const std::string &w : {like, twin, way}) again(w, k);
            int n = 0;
            apart(more[twin][k], more[like][k], n);
            twins += n > 0;
            data = otherData(twin, more[twin][k], like, more[like][k]);
            apart(more[way][k], more[like][k], n);
            others += n > 0;
            if(data.empty() && !itsTwin) data = otherData(way, more[way][k], like, more[like][k]);
        }
        const std::string runs = !itsTwin && !ofTwin ? ", nothing else than with "+twin : ". In 5 runs more "+std::to_string(others)+" differ from "+like+(itsTwin ? "" : ", "+std::to_string(twins)+" of "+twin+" do");
        // (of 5 runs none can be 2 more than 4)
        const bool cannot = !itsTwin && data.empty() && twins > 3;
        judged += !itsTwin && !cannot;
        notJudged += cannot;
        if(cannot) unjudged += (unjudged.empty() ? ": " : ", ")+way;
        check(data.empty() && (cannot || others < twins + 2), start+(data.empty() ? runs+(cannot ? ": NOT JUDGED but for the values and kinds of error, which are the same" : "")+first.substr(0, 1500) : ", A VALUE OR A KIND OF ERROR"+data));
    };
    for(const char* way : {"none2", "ask", "forecast", "elsefails", "small", "tiny", "nolend", "noback", "kind4"}) judge(way, "none", "none2", apart);
    for(const char* way : {"always2", "alwaysby"}) judge(way, "always", "always2", apart);
    // (what is compared of a read whose caller is lent nothing: not what it is told of what it needs and of a short start, nor how often the driver was asked)
    const auto left = [](const std::string &l){
        return std::regex_replace(l, std::regex(", -?[0-9]+ driver calls, needed [0-9]+ used [0-9]+ startShort [01]| [|] lent 0 MiB[^~]*| [|] nvCOMP's start short of GPU memory: its strips decoded on the host|[0-9]+ free-memory queries so far(, )?| [|] -?[0-9]+ calls and [0-9]+ looks, a try before [0-9]+ and [0-9]+(, nvCOMP started)?$"), "");
    };
    // (the kinds of step named above: 1 made again, 2 nvCOMP's start, 3 strict with room, 0 none)
    const auto named = [&](const std::string &l, const std::string &of){
        const std::regex end("[|] (-?[0-9]+) calls and ([0-9]+) looks, a try before ([0-9]+) and [0-9]+(, nvCOMP started)?$"), plans("parts planned ([0-9]+) times"), asked("short: no \\([^)]*\\)");
        std::smatch a, b, pa, pb;
        if(!std::regex_search(l, a, end) || !std::regex_search(of, b, end)) return 0;
        const std::string x = left(l), y = left(of);
        const auto without = [&](const std::string &t, const bool both){ const std::string u = std::regex_replace(t, plans, ""); return both ? std::regex_replace(u, y.find(": 1 '") == std::string::npos ? asked : std::regex("short: (no|yes) \\([^)]*\\)"), "") : u; };
        const int more = std::stoi(a[1]) - std::stoi(b[1]), looks = std::stoi(a[2]) - std::stoi(b[2]);
        if(std::stoi(a[3]) > 0) return without(x, true) == without(y, true) && more <= 0 && looks <= 0 ? 1 : 0;
        std::smatch room;
        if(x.find(" strict: ") != std::string::npos && !more && !looks && x.find("short: no (not asked)") != std::string::npos &&
           std::regex_search(y, room, std::regex("short: no \\(wants ([0-9]+) MiB, ([0-9]+) MiB free\\)")) && std::stoi(room[1]) < std::stoi(room[2]) &&
           std::regex_replace(x, asked, "") == std::regex_replace(y, asked, "")) return 3;
        const bool fewer = std::regex_search(x, pa, plans) && std::regex_search(y, pb, plans) && std::stoi(pa[1]) + 1 == std::stoi(pb[1]);
        return without(x, false) == without(y, false) && fewer && a[4].matched && b[4].matched && more <= 3 && looks <= 1 ? 2 : 0;
    };
    // (kept and kepttold against none: the first three steps where they part, and how many; kinds: the steps named above, only for one that tells)
    int kinds[4];
    const auto apartKept = [&](const bool tells){
        return [&, tells](const Lines &a, const Lines &b, int &off){
            std::string first;
            off = 0;
            std::fill(kinds, kinds + 4, 0);
            for(size_t i = 0; i < (size_t)steps; i++){
                const std::string p = i < a.size() ? left(a[i]) : "nothing", q = i < b.size() ? left(b[i]) : "nothing";
                const int kind = p != q && tells && i < a.size() && i < b.size() ? named(a[i], b[i]) : 0;
                if(kind && !kinds[kind]++) continue;
                if(p != q && off++ < 3) first += "\n       "+p+"\n       "+q;
            }
            if(a.size() != (size_t)steps + 1 || a.back().rfind("told ", 0)){ off++; first += "\n       "+(a.empty() ? "nothing" : a.back()); }
            return first;
        };
    };
    for(const char* way : {"kept", "kepttold"}){
        const auto rule = apartKept(!std::strcmp(way, "kepttold"));
        const Lines &l = said[way];
        int off = 0;
        rule(l, none, off);
        judge(way, "none", "none2", rule, ", "+std::string(l.empty() ? "nothing" : l.back().rfind("told ", 0) ? l.back() : l.back().substr(5))+" reads made again; in other words: "+std::to_string(kinds[1])+" made again, "+
              std::to_string(kinds[2])+" that starts nvCOMP, "+std::to_string(kinds[3])+" strict with room");
    }
    if(!sideBySide) check(20*leftOut <= compared, "E1 of "+std::to_string(compared)+" calls compared one by one "+std::to_string(leftOut)+" left out"+(20*leftOut <= compared ? "" : ": MORE THAN 5 %, NOT JUDGED")+"; "+std::to_string(judged)+" ways to call judged, "+
                          std::to_string(notJudged)+" not, but for values and kinds of error"+unjudged+(judged < notJudged ? ". FEWER THAN HALF: THIS RUN SHOWS NOTHING OF THE REST" : ""));
    const std::vector<std::string> told = said["told"];
    const bool toldAll = !told.empty() && !told.back().rfind("told ", 0);
    const int shorts = toldAll ? std::atoi(told.back().c_str() + 5) : 0;
    met(toldAll, shorts >= 3, "E1 with the question on, "+std::to_string(shorts)+" reads are told that they are short, each of which would borrow");

    // E2, E3
    Driver d;
    void* ctx = nullptr;
    Ptr out = 0, hold = 0;
    if(d.init(0) || d.retain(&ctx, 0) || d.setCtx(ctx)){ std::printf("FAIL no driver\n"); return 1; }
    if(d.fake) ((void(*)(uint64_t))d.f("fake_free"))(2200*MiB);
    if(d.take(&out, most*MiB)){ std::printf("FAIL no output\n"); return 1; }
    setenv("CPPTIFF_GPU_PROFILE", "1", 1);
    setenv("CPPTIFF_GPU_STRICT", "0", 1);
    const std::string end = ", thread "+std::to_string((long)syscall(SYS_gettid))+"\n";
    LenderFor one(S::ByForecast);
    std::string e2;
    {
        Said said(dir+"/never_words.txt");
        std::map<std::string, uint64_t> plans;
        bool many = false;
        auto words = [&](const char* what, const File &f, const char* hook, const uint64_t left, const bool works, const char* like, const char* path = nullptr,
                         const S &as = S(), const char* borrowed = "no", const long begun = -1){
            // (begun: the parts whose GPU work a read that fails had begun, the last of them not sent whole)
            if(left) d.leave(hold, left);
            else if(d.fake) d.leave(hold, 1500*MiB);
            else if(hold){ d.give(hold); hold = 0; }
            setenv("CPPTIFF_GPU_TEST_FAIL", (std::string(hook)+(*hook ? "," : "")+"borrow:0,countcold:1").c_str(), 1);
            said.now();
            S s = as;
            s.lender = &one;
            one.state = one.reason = one.ownBatches = one.batches = 77;
            std::string err;
            const bool ok = !gpuReadTiff({GpuTiffRead{path ? path : pathOf(dir, f), {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, &s);
            const std::string line = said.now();
            std::string own, tail;
            size_t lines = 0, owns = 0;
            for(size_t a = 0, b; (b = line.find('\n', a)) != std::string::npos; a = b + 1){
                if(!line.compare(a, 18, "cpp-tiff GPU read:")){ owns++; own = line.substr(a, b + 1 - a); }
                if(!line.compare(a, 20, "cpptiff GPU memory: ")){ lines++; tail = line.substr(a + 20, b + 1 - a - 20); }
            }
            const size_t at = tail.find("batches: ");
            const uint64_t batches = at == std::string::npos ? 77 : std::strtoull(tail.c_str() + at + 9, nullptr, 10);
            // (a read that works sends the parts it went in, which where it is short of memory are more than it planned)
            std::smatch in;
            const uint64_t went = !works ? (uint64_t)begun : std::regex_search(own, in, std::regex(" in ([0-9]+) parts;")) ? std::strtoull(in[1].str().c_str(), nullptr, 10) : 77;
            const bool good = ok == works && lines == 1 && owns == works && std::regex_match(tail, std::regex(std::string(like)+", borrowed: "+borrowed+", batches: [0-9]+"+end)) && batches == (works ? went : went ? went - 1 : 0);
            // (what the same read planned when it worked)
            uint64_t &plan = plans[pathOf(dir, f)+(std::getenv("CPPTIFF_GPU_PART_MAX_MB") ? " cut" : "")];
            const bool isShort = !tail.rfind("short: yes", 0);
            if(works && !isShort) plan = went;
            const bool planned = works && isShort ? one.ownBatches > 0 && one.ownBatches <= went : one.ownBatches == (went ? plan : 0);
            if(one.state != S::NotAsked || one.reason != S::Off || !planned || one.batches != went || (many && one.ownBatches < 10))
                e2 += std::string(" ")+what+": state "+std::to_string(one.state)+", reason "+std::to_string(one.reason)+", "+std::to_string(one.ownBatches)+" batches, "+std::to_string(one.batches)+" begun;";
            check(good, std::string("E3 ")+what+": "+(lines == 1 ? tail.substr(0, tail.size() - 1) : std::to_string(lines)+" lines")+(good ? "" : std::string(", borrowed: ")+borrowed+", want "+std::string(like)+(ok ? "" : "; "+err)+"; "+line));
        };
        const File &lzw = files[5];
        words("a first read", lzw, "", 0, true, "short: no \\(wants [0-9]+ MiB, [0-9]+ MiB free\\)");
        words("the same once more, which its kept buffers hold", lzw, "", 0, true, "short: no \\(not asked\\)");
        gpuReleaseTiffBuffers();
        words("one short of memory", files[6], "", 24*MiB, true, "short: yes \\(wants [1-9][0-9]+ MiB, [0-9]+ MiB free\\)");
        words("one that fails with its parts under way", lzw, "part:0", 0, false, "short: (no|yes) \\(.*\\)", nullptr, S(), "no", 1);
        setenv("CPPTIFF_GPU_PART_MAX_MB", "8", 1);
        many = true;
        words("one of many parts", files[6], "", 0, true, "short: (no|yes) \\(.*\\)");
        words("one of many parts that fails with its second under way", files[6], "part:1", 0, false, "short: (no|yes) \\(.*\\)", nullptr, S(), "no", 2);
        unsetenv("CPPTIFF_GPU_PART_MAX_MB");
        many = false;
        words("one by the CPU", lzw, "cpuread:0", 0, true, "short: no \\(not asked\\)");
        words("a file that is not there", lzw, "", 0, false, "short: no \\(not asked\\)", "/nowhere/never.tif", S(), "no", 0);
        // (as with CPPTIFF_GPU_LEND=1)
        Ptr block = 0;
        if(hold){ d.give(hold); hold = 0; }
        d.leave(hold, 1500*MiB);
        if(d.take(&block, 200*MiB)) e2 += " no memory for a block;";
        S none, lent;
        none.nothingCached = true;
        lent.base = (void*)(uintptr_t)block;
        lent.bytes = 200*MiB;
        const char* const not_ = "short: no \\(not asked\\)";
        words("one lent a block", lzw, "", 0, true, not_, nullptr, lent, "yes");
        words("one lent a block that fails with its parts under way", lzw, "part:0", 0, false, not_, nullptr, lent, "yes", 1);
        S asks = lent;
        asks.askShort = true;
        words("one lent a block that asks to be told as well: as with no scratch", lzw, "", 0, true, "short: (no|yes) \\(.*\\)", nullptr, asks);
        // (one scratch for a read in the block, for one that is told it is short and then for one with room. The first is of LZW: a GPU's
        // nvCOMP needs far more memory of its own than the stand-in's, so that the zstd read of the other two does not fit the block there)
        {
            std::string err;
            S again = lent;
            const GpuTiffRead r{pathOf(dir, files[2]), {}, (void*)(uintptr_t)out};
            // (nvCOMP started first: a read that would start it is not told)
            gpuReadTiff({r}, false, nullptr, 2, err, nullptr);
            const bool a = !gpuReadTiff({GpuTiffRead{pathOf(dir, lzw), {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, &again) && again.used && again.needed;
            again.base = nullptr;
            again.bytes = 0;
            again.askShort = true;
            setenv("CPPTIFF_GPU_TEST_FAIL", "borrow:3,countcold:1", 1);
            gpuReleaseTiffBuffers();
            d.leave(hold, 60*MiB);
            gpuReadTiff({r}, false, nullptr, 2, err, &again);
            const bool b = again.isShort && again.needed && again.used && again.least;
            d.leave(hold, 1500*MiB);
            const bool c = !gpuReadTiff({r}, false, nullptr, 2, err, &again) && !again.isShort && !again.needed && !again.used && !again.least && again.pinning == 0;
            setenv("CPPTIFF_GPU_TEST_FAIL", "borrow:0,countcold:1", 1);
            check(a && b && c, std::string("E2 one scratch used again: in a block ")+(a ? "right" : "WRONG")+", told that it is short "+(b ? "right" : "WRONG")+", with room "+(c ? "right" : "WRONG"));
        }
        words("one lent a block of a file that is not there", lzw, "", 0, false, "short: no \\(not asked\\)", "/nowhere/never.tif", lent, "no", 0);
        words("one lent a block by the CPU", lzw, "cpuread:0", 0, true, "short: no \\(not asked\\)", nullptr, lent);
        lent.bytes = 4096;
        words("one lent a block too small for any part", lzw, "", 0, true, not_, nullptr, lent);
        one.when = S::AskAlways;
        words("one whose lender has nothing idle", lzw, "", 0, true, not_, nullptr, none);
        one.when = S::ByForecast;
        d.give(block);
        S s;
        s.lender = &one;
        std::string err;
        one.state = one.reason = 77;
        const bool none_ = !gpuReadTiff({}, false, nullptr, 2, err, &s);
        check(none_ && said.now().empty(), "E3 a call with no reads: right, and no line");
        if(one.state != S::NotAsked || one.reason != S::Off) e2 += " no reads: not set;";
        // (a lender of a caller's older and smaller struct, without a function or of a kind unknown here: as none, and not written to; one of a
        // later and bigger struct is used)
        struct Later : LenderFor { uint64_t more = 5; Later() : LenderFor(S::ByForecast){ size = sizeof(Later); } } later;
        for(const char* c : {"too small", "far too small", "no lend", "no back", "kind 4", "bigger"}){
            const std::string is = c;
            LenderFor l(S::ByForecast);
            if(is == "too small") l.size = S::LenderLeast - 8;
            if(is == "far too small") l.size = 40;
            if(is == "no lend") l.lend = nullptr;
            if(is == "no back") l.back = nullptr;
            if(is == "kind 4") l.kind = 4;
            const bool used = is == "bigger";
            S::Lender &q = used ? later : (S::Lender&)l;
            q.state = q.reason = q.ownBatches = q.batches = 77;
            q.askMs = q.backMs = 77;
            S t;
            t.lender = &q;
            said.now();
            const bool ran = !gpuReadTiff({GpuTiffRead{pathOf(dir, lzw), {}, (void*)(uintptr_t)out}}, false, nullptr, 2, err, &t);
            const std::string line = said.now();
            const bool left = q.state == 77 && q.reason == 77 && q.ownBatches == 77 && q.batches == 77 && q.askMs == 77 && q.backMs == 77;
            const bool right = q.state == S::NotAsked && q.reason == S::Off && q.ownBatches && q.batches == q.ownBatches && !q.askMs && !q.backMs && later.more == 5;
            check(ran && (used ? right : left) && line.find(", borrowed: no") != std::string::npos, "E2 a lender "+is+": "+(used ? "used" : "as none, not written to")+(ran ? "" : "; "+err));
        }
        for(const char* hook : {"borrow:1", "borrow:2", "borrow:3"}){
            setenv("CPPTIFF_GPU_TEST_FAIL", hook, 1);
            gpuReadTiff({}, false, nullptr, 2, err, &s);
            if(one.reason != S::NoReason) e2 += std::string(" ")+hook+": reason "+std::to_string(one.reason)+";";
        }
        unsetenv("CPPTIFF_GPU_TEST_FAIL");
    }
    check(e2.empty() && !asked, "E2 one lender for all these calls: not asked, for the switch is off, with the plan's parts after each"+(e2.empty() ? std::string() : ": WRONG"+e2));
    for(const File &f : files) unlink(pathOf(dir, f).c_str());
    for(const char* w : {"none", "none2", "ask", "forecast", "elsefails", "always", "always2", "alwaysby", "kept", "kepttold", "told", "small", "tiny", "nolend", "noback", "kind4"}) unlink((dir+"/never_"+w+"_w.tif").c_str());
    std::printf("%d of %d GPU never-borrows checks passed\n", total_ - failures, total_);
    return failures ? 1 : 0;
}
